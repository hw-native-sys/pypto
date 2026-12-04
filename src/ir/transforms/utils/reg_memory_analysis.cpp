/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include "pypto/ir/transforms/utils/reg_memory_analysis.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"

namespace pypto::ir {
namespace {
// Half-open [begin, end) byte intervals relative to one MemRef base. Add()
// coalesces adjacent intervals as well as overlaps, so each range is maximal.
using Intervals = std::map<int64_t, int64_t>;

std::optional<int64_t> TileByteOrigin(const TileTypePtr& tile) {
  if (!tile || !tile->memref_) return std::nullopt;
  auto offset = As<ConstInt>((*tile->memref_)->byte_offset_);
  if (!offset || offset->value_ < 0) return std::nullopt;
  const int64_t bytes = static_cast<int64_t>(tile->dtype_.GetByte());
  if (bytes <= 0) return std::nullopt;
  if (!tile->tile_view_ || !tile->tile_view_->start_offset) return offset->value_;
  auto start = As<ConstInt>(tile->tile_view_->start_offset);
  if (!start || start->value_ < 0 ||
      start->value_ > (std::numeric_limits<int64_t>::max() - offset->value_) / bytes) {
    return std::nullopt;
  }
  return offset->value_ + start->value_ * bytes;
}

// A join can translate contiguous byte ranges between origins only when both
// value layouts are dense row-major. Use the Tile extent to bound a view of a
// larger allocation.
int64_t DenseTileBytes(const TileTypePtr& tile) {
  if (tile->tile_view_) {
    const auto& view = *tile->tile_view_;
    if (view.blayout != TileLayout::row_major || view.slayout != TileLayout::none_box ||
        view.compact != CompactMode::null ||
        (!view.stride.empty() && view.stride.size() != tile->shape_.size())) {
      return 0;
    }
  }
  const int64_t bytes = static_cast<int64_t>(tile->dtype_.GetByte());
  if (bytes <= 0) return 0;
  int64_t elements = 1;
  for (size_t i = tile->shape_.size(); i > 0; --i) {
    auto extent = As<ConstInt>(tile->shape_[i - 1]);
    if (!extent || extent->value_ <= 0 || elements > std::numeric_limits<int64_t>::max() / extent->value_) {
      return 0;
    }
    if (tile->tile_view_ && !tile->tile_view_->stride.empty()) {
      auto stride = As<ConstInt>(tile->tile_view_->stride[i - 1]);
      if (!stride || stride->value_ != elements) return 0;
    }
    elements *= extent->value_;
  }
  return elements <= std::numeric_limits<int64_t>::max() / bytes ? elements * bytes : 0;
}

// Track register accesses and the incoming allocations of Tile-valued if
// results. An incoming allocation may only be read through the selected value.
class RegisterRoots : public IRVisitor {
 public:
  ProgramPtr program;
  std::set<const Var*> roots;
  std::set<const Var*> yielded_roots;
  // A dynamic write makes the allocation user-managed. Excluding the
  // whole alias group avoids rejecting a static read after a dynamic write.
  std::set<const Var*> dynamic_roots;

 protected:
  void VisitStmt_(const IfStmtPtr& stmt) override {
    if (!stmt->return_vars_.empty()) {
      RecordYields(stmt->then_body_);
      RecordYields(stmt->else_body_);
    }
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitExpr_(const CallPtr& call) override {
    if (auto helper = ResolveVFCall(call, program)) {
      VisitStmt(BindVFRegion(helper, call));
      return;
    }
    if (IsOp(call, "reg.load") || IsOp(call, "reg.store") || IsOp(call, "reg.gather") ||
        IsOp(call, "reg.scatter") || IsOp(call, "reg.squeeze_store_step") ||
        IsOp(call, "reg.squeeze_store_flush")) {
      auto effect = GetRegMemoryEffect(call);
      auto tile = As<TileType>(effect.target->GetType());
      if (effect.root) {
        roots.insert(effect.root.get());
        auto is_static = [](const std::vector<ExprPtr>& shape) {
          return std::all_of(shape.begin(), shape.end(),
                             [](const ExprPtr& dim) { return As<ConstInt>(dim) != nullptr; });
        };
        // Unknown reads establish no initialization facts and must not hide
        // known uninitialized reads elsewhere on the same allocation.
        const bool dynamic_write = effect.access != ArgEffect::Read && (!effect.begin || !effect.end);
        if (dynamic_write || !is_static(tile->shape_) ||
            (tile->tile_view_ && !is_static(tile->tile_view_->valid_shape))) {
          dynamic_roots.insert(effect.root.get());
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  void RecordYields(const ControlFlowBodyPtr& body) {
    for (const auto& value : body->yield_values_) {
      auto tile = As<TileType>(value->GetType());
      if (tile && tile->memref_) yielded_roots.insert((*tile->memref_)->base_.get());
    }
  }
};

// Disjoint initialized byte intervals, with an undo journal for conditional
// execution. Each insertion/deletion costs O(log N); the journal visits only
// changed intervals instead of copying the whole function's state per branch.
// An exhaustive conditional retains only facts proved on both paths; a
// possibly-empty loop establishes no new definite initialization.
class InitializationChecker : public IRVisitor {
 public:
  explicit InitializationChecker(const RegisterRoots& roots, ProgramPtr program)
      : roots_(roots), program_(std::move(program)) {}
  // Credit an input parameter or data-producing Tile result's valid region.
  // Unknown geometry contributes no proof; this never changes Tile metadata.
  void Initialize(const ExprPtr& expr) {
    auto tile = As<TileType>(expr->GetType());
    auto root = Root(expr);
    if (!TracksWrites(root)) return;
    auto begin = TileByteOrigin(tile);
    if (!begin) return;
    const int64_t bytes = static_cast<int64_t>(tile->dtype_.GetByte());
    int64_t count = 1;
    const auto& valid_shape = tile->tile_view_ ? tile->tile_view_->valid_shape : tile->shape_;
    if (!valid_shape.empty() && valid_shape.size() != tile->shape_.size()) return;
    // Validate every dimension first: a zero outer valid extent means no bytes
    // are initialized, even if a partial inner extent would stop prefix growth.
    for (size_t i = 0; i < tile->shape_.size(); ++i) {
      auto shape = As<ConstInt>(tile->shape_[i]);
      auto valid = valid_shape.empty() ? shape : As<ConstInt>(valid_shape[i]);
      if (!shape || !valid || valid->value_ <= 0 || shape->value_ < valid->value_) return;
    }
    // Credit the contiguous initialized prefix. A partial innermost dimension
    // still initializes its first row (e.g. [1,128] valid [1,64] initializes 64
    // elements). Stop extending at the first physical gap, rather than losing
    // that prefix or claiming the padding between rows as initialized.
    // TODO(reg-vmi-generalize): represent rectangular strided initialization
    // symbolically so later valid rows can be proved without enumerating rows.
    for (size_t i = tile->shape_.size(); i > 0; --i) {
      auto shape = As<ConstInt>(tile->shape_[i - 1]);
      auto valid = tile->tile_view_ && !tile->tile_view_->valid_shape.empty()
                       ? As<ConstInt>(tile->tile_view_->valid_shape[i - 1])
                       : shape;
      if (!shape || !valid || valid->value_ < 0 || shape->value_ < valid->value_) return;
      if (valid->value_ && count > std::numeric_limits<int64_t>::max() / valid->value_) return;
      count *= valid->value_;
      if (valid->value_ != shape->value_) break;
    }
    if (count > (std::numeric_limits<int64_t>::max() - *begin) / bytes) return;
    Add(root, *begin, *begin + count * bytes);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    // Check RHS reads before crediting the assignment's produced output.
    IRVisitor::VisitStmt_(stmt);
    auto call = As<Call>(stmt->value_);
    if (!call) {
      BindSelectionAlias(stmt->var_, stmt->value_);
      return;
    }
    if (auto helper = ResolveVFCall(call, program_)) {
      if (As<TileType>(stmt->var_->GetType())) {
        auto returned = VFReturnedArguments(helper, call);
        if (returned.size() == 1) BindSelectionAlias(stmt->var_, returned.front());
      }
      return;
    }
    if (IsOp(call, "reg.full_mask")) {
      masks_[stmt->var_.get()] = As<RegType>(stmt->var_->GetType())->GetShape();
    } else if (IsOp(call, "reg.active_mask")) {
      // Runtime counts may be zero, so they establish no definite initialized
      // prefix. Keep them unknown instead of assuming a constant operand.
      if (auto active = As<ConstInt>(call->args_[0])) {
        masks_[stmt->var_.get()] = active->value_;
      }
    }
    if (IsOp(call, "tile.create") || op_predicates::IsMxScaleGather(call) || IsOp(call, "reg.store") ||
        IsOp(call, "reg.scatter") || IsOp(call, "reg.squeeze_store_flush") ||
        op_predicates::IsBufferAliasingViewOp(call->op_->name_)) {
      if (!call->args_.empty() && !IsOp(call, "tile.create")) {
        const size_t source = IsOp(call, "reg.squeeze_store_flush") ? 1 : 0;
        BindSelectionAlias(stmt->var_, call->args_[source]);
      }
      return;
    }
    // An actual Tile-producing operation initializes its valid output region.
    // A bare create/allocation and a view are not data-producing operations.
    Initialize(stmt->var_);
  }
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "tile.mark_remote_written")) {
      // Record exactly the externally initialized view, not its backing pool.
      Initialize(call->args_[0]);
      return;
    }
    if (auto helper = ResolveVFCall(call, program_)) {
      // Borrow the caller's current initialized intervals. InOut denotes a
      // memory effect, not proof that the entire argument was initialized.
      // Mask facts are keyed by local Var identity, so keep instantiated
      // regions alive until this analysis ends to prevent pointer reuse.
      std::vector<std::pair<VarPtr, ExprPtr>> borrowed;
      bound_regions_.push_back(BindVFRegion(helper, call, &borrowed));
      for (const auto& [parameter, argument] : borrowed) {
        BindSelectionAlias(parameter, argument);
        // Simplification can drop a capture from the bound region. Keep its
        // identity live while it can still be a key in selection_roots_.
        bound_parameters_.push_back(parameter);
      }
      VisitStmt(bound_regions_.back());
      return;
    }
    if (IsOp(call, "reg.load") || IsOp(call, "reg.store") || IsOp(call, "reg.gather") ||
        IsOp(call, "reg.scatter") || IsOp(call, "reg.squeeze_store_step") ||
        IsOp(call, "reg.squeeze_store_flush")) {
      auto effect = GetRegMemoryEffect(call);
      if (!effect.root) {
        IRVisitor::VisitExpr_(call);
        return;
      }
      if (!effect.begin || !effect.end) {
        // Unknown addresses establish no definite writes.
        IRVisitor::VisitExpr_(call);
        return;
      }
      auto tile = As<TileType>(effect.target->GetType());
      const int64_t bytes = static_cast<int64_t>(tile->dtype_.GetByte());
      INTERNAL_CHECK_SPAN(bytes > 0, call->span_) << "Register element must occupy at least one byte";
      CHECK_SPAN(*effect.end <= std::numeric_limits<int64_t>::max() / bytes, call->span_)
          << "Register byte interval overflows";
      int64_t begin = *effect.begin * bytes, end = *effect.end * bytes;
      auto root = Root(effect.target);
      if (effect.access == ArgEffect::Read) {
        CHECK_SPAN(!roots_.roots.count(effect.root.get()) || Contains(root, begin, end), call->span_)
            << "reg.load reads an uninitialized interval";
      } else if (root != effect.root.get() || TracksWrites(root)) {
        const auto reg = As<RegType>(call->args_[2]->GetType());
        int64_t active = reg->GetShape();
        if (effect.mask) {
          auto mask = AsVarLike(effect.mask);
          auto it = masks_.find(mask.get());
          // An unknown mask never initializes its false lanes. Known mask
          // generators prove only a prefix, not the entire register width.
          active = it == masks_.end() ? 0 : it->second;
        }
        const int64_t stride = GetKwargOr<int>(call->kwargs_, "block_stride", 1);
        const int64_t block = 32 / bytes;
        // Credit only written blocks; the enclosing interval contains gaps.
        // Bounds inference has already checked this arithmetic for all lanes.
        if (stride == 1) {
          Add(root, begin, begin + active * bytes);
        } else {
          // Lane counts are numeric IR attributes, not IR nodes. Expanding an
          // arbitrary count would violate the pass's O(N log N) budget. Keep
          // a fixed-size prefix proof; omitted blocks remain unproved, never
          // initialized gaps or a reason to disable checking this allocation.
          const int64_t tracked_lanes = std::min(active, kMaxTrackedStoreBlocks * block);
          for (int64_t lane = 0; lane < tracked_lanes; lane += block) {
            const int64_t start = begin + (lane / block) * stride * 32;
            Add(root, start, start + std::min(block, active - lane) * bytes);
          }
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }
  void VisitStmt_(const IfStmtPtr& stmt) override {
    VisitExpr(stmt->condition_);
    if (auto condition = As<ConstBool>(stmt->condition_)) {
      auto body = condition->value_ ? stmt->then_body_ : stmt->else_body_;
      if (!body->IsEmpty()) {
        VisitControlFlowBody(body);
        auto exits = ReadYields(stmt, body);
        MergeYields(stmt, exits, exits);
