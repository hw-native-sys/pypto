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

// A VF carry can have only a logical Tile type before physical allocation.
std::optional<int64_t> TileByteOrigin(const TileTypePtr& tile, bool logical = false) {
  if (!tile || (!logical && !tile->memref_)) return std::nullopt;
  int64_t offset = 0;
  if (tile->memref_) {
    auto physical = As<ConstInt>((*tile->memref_)->byte_offset_);
    if (!physical || physical->value_ < 0) return std::nullopt;
    offset = physical->value_;
  }
  const int64_t bytes = static_cast<int64_t>(tile->dtype_.GetByte());
  if (bytes <= 0) return std::nullopt;
  if (!tile->tile_view_ || !tile->tile_view_->start_offset) return offset;
  auto start = As<ConstInt>(tile->tile_view_->start_offset);
  if (!start || start->value_ < 0 || start->value_ > (std::numeric_limits<int64_t>::max() - offset) / bytes) {
    return std::nullopt;
  }
  return offset + start->value_ * bytes;
}

// A join can translate contiguous byte ranges between origins only when both
// value layouts are dense row-major. Use the Tile extent to bound a view of a
// larger allocation.
int64_t DenseTileBytes(const TileTypePtr& tile) {
  if (!tile) return 0;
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

// A producer initializes the contiguous prefix of its valid region.
int64_t InitializedTilePrefix(const TileTypePtr& tile) {
  const int64_t bytes = static_cast<int64_t>(tile->dtype_.GetByte());
  int64_t count = 1;
  const auto& valid_shape = tile->tile_view_ ? tile->tile_view_->valid_shape : tile->shape_;
  if (!valid_shape.empty() && valid_shape.size() != tile->shape_.size()) return 0;
  // Validate every dimension first: a zero outer valid extent means no bytes
  // are initialized, even if a partial inner extent would stop prefix growth.
  for (size_t i = 0; i < tile->shape_.size(); ++i) {
    auto shape = As<ConstInt>(tile->shape_[i]);
    auto valid = valid_shape.empty() ? shape : As<ConstInt>(valid_shape[i]);
    if (!shape || !valid || valid->value_ <= 0 || shape->value_ < valid->value_) return 0;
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
    if (!shape || !valid || valid->value_ < 0 || shape->value_ < valid->value_) return 0;
    if (valid->value_ && count > std::numeric_limits<int64_t>::max() / valid->value_) return 0;
    count *= valid->value_;
    if (valid->value_ != shape->value_) break;
  }
  return bytes > 0 && count <= std::numeric_limits<int64_t>::max() / bytes ? count * bytes : 0;
}

bool HasDynamicExtents(const TileTypePtr& tile) {
  if (!tile) return false;
  auto is_dynamic = [](const std::vector<ExprPtr>& shape) {
    return std::any_of(shape.begin(), shape.end(),
                       [](const ExprPtr& dim) { return As<ConstInt>(dim) == nullptr; });
  };
  return is_dynamic(tile->shape_) || (tile->tile_view_ && is_dynamic(tile->tile_view_->valid_shape));
}

// Track register accesses and the incoming allocations of Tile-valued if
// results. An incoming allocation may only be read through the selected value.
class RegisterRoots : public IRVisitor {
 public:
  struct BoundVF {
    RegScopeStmtPtr region;
    std::vector<std::pair<VarPtr, ExprPtr>> borrowed;
  };

  ProgramPtr program;
  bool has_accesses = false;
  // Keep the indexed Var identities and their borrowed arguments alive for checking.
  std::map<const Call*, BoundVF> bound_calls;
  std::set<const Var*> roots;
  std::set<const Var*> yielded_roots;
  std::set<const Var*> move_sources;
  [[nodiscard]] const Var* StorageSource(const ExprPtr& value) const {
    auto var = AsVarLike(value);
    auto found = aliases_.find(var.get());
    return found == aliases_.end() ? var.get() : found->second;
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (auto call = As<Call>(stmt->value_); IsOp(call, "tile.move")) {
      auto tile = As<TileType>(call->args_[0]->GetType());
      if (tile && tile->memref_) move_sources.insert((*tile->memref_)->base_.get());
    }
    auto source = op_predicates::GetBufferAliasSource(stmt->value_);
    if (auto var = AsVarLike(source)) {
      auto from = TileByteOrigin(As<TileType>(var->GetType()), /*logical=*/true);
      auto to = TileByteOrigin(As<TileType>(stmt->var_->GetType()), /*logical=*/true);
      if (AsVarLike(stmt->value_) || (from && from == to)) {
        aliases_.emplace(stmt->var_.get(), StorageSource(var));
      }
    }
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitStmt_(const IfStmtPtr& stmt) override {
    RecordYields(stmt->then_body_);
    RecordYields(stmt->else_body_);
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitExpr_(const CallPtr& call) override {
    if (auto helper = ResolveVFCall(call, program)) {
      auto [bound, inserted] = bound_calls.try_emplace(call.get());
      auto& vf = bound->second;
      if (inserted) vf.region = BindVFRegion(helper, call, &vf.borrowed);
      VisitStmt(vf.region);
      return;
    }
    if (IsOp(call, "reg.load") || IsOp(call, "reg.store") || IsOp(call, "reg.gather") ||
        IsOp(call, "reg.scatter") || IsOp(call, "reg.squeeze_store_step") ||
        IsOp(call, "reg.squeeze_store_flush")) {
      has_accesses = true;
      auto effect = GetRegMemoryEffect(call);
      if (effect.root) roots.insert(effect.root.get());
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  std::map<const Var*, const Var*> aliases_;

  void RecordYields(const ControlFlowBodyPtr& body) {
    for (const auto& value : body->yield_values_) {
      auto tile = As<TileType>(value->GetType());
      if (tile && tile->memref_) yielded_roots.insert((*tile->memref_)->base_.get());
    }
  }
};

// Disjoint byte intervals a write can initialize on the current path, with an undo journal for conditional
// execution. Each insertion/deletion costs O(log N); the journal visits only
// changed intervals instead of copying the whole function's state per branch.
// An exhaustive conditional retains only coverage supported on both paths; a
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
    if (!TracksWrites(expr, root)) return;
    auto begin = TileByteOrigin(tile, SelectionRoot(expr) != nullptr);
    if (!begin || HasDynamicExtents(tile)) {
      MarkCallerManaged(root);
      return;
    }
    const auto prefix = InitializedTilePrefix(tile);
    if (prefix <= std::numeric_limits<int64_t>::max() - *begin) Add(root, *begin, *begin + prefix);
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
      auto returned = VFReturnedArguments(helper, call);
      if (As<TileType>(stmt->var_->GetType())) {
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
    auto tile = As<TileType>(stmt->var_->GetType());
    if (!tile) return;
    if (auto source = op_predicates::GetBufferAliasSource(call)) {
      BindSelectionAlias(stmt->var_, source);
      return;
    }
    if (IsOp(call, "tile.create") || IsOp(call, "tile.alloc")) return;
    if (IsOp(call, "tile.full") || IsOp(call, "tile.load")) {
      Initialize(stmt->var_);
    } else if (IsOp(call, "tile.move")) {
      CopyInitialization(call->args_[0], stmt->var_);
    } else if (auto root = Root(stmt->var_); TracksWrites(stmt->var_, root)) {
      // Transfer semantics for other producers are outside this analysis.
      MarkCallerManaged(root);
    }
  }
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "tile.mark_remote_written")) {
      // Record exactly the externally initialized view, not its backing pool.
      Initialize(call->args_[0]);
      return;
    }
    if (auto bound = roots_.bound_calls.find(call.get()); bound != roots_.bound_calls.end()) {
      // Borrow the caller's current initialized intervals. InOut denotes a
      // memory effect, so binding alone establishes no initialized bytes.
      for (const auto& [parameter, argument] : bound->second.borrowed) {
        BindSelectionAlias(parameter, argument);
      }
      VisitStmt(bound->second.region);
      return;
    }
    if (IsOp(call, "reg.load") || IsOp(call, "reg.store") || IsOp(call, "reg.gather") ||
        IsOp(call, "reg.scatter") || IsOp(call, "reg.squeeze_store_step") ||
        IsOp(call, "reg.squeeze_store_flush")) {
      auto effect = GetRegMemoryEffect(call);
      const auto* selection = SelectionRoot(effect.target);
      if (!effect.root && !selection) {
        IRVisitor::VisitExpr_(call);
        return;
      }
      if (!effect.begin || !effect.end) {
        // Unknown writes delegate initialization to the caller on this path.
        if (effect.access != ArgEffect::Read) MarkCallerManaged(Root(effect.target));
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
        const bool tracked = selection || roots_.roots.count(effect.root.get());
        CHECK_SPAN(!tracked || IsCallerManaged(root) || (!selection && HasDynamicExtents(tile)) ||
                       Contains(root, begin, end),
                   call->span_)
            << "reg.load reads an uninitialized interval";
      } else if (TracksWrites(effect.target, root)) {
        const auto reg = As<RegType>(call->args_[2]->GetType());
        int64_t active = reg->GetShape();
        if (effect.mask) {
          auto mask = AsVarLike(effect.mask);
          auto it = masks_.find(mask.get());
          // A runtime mask may enable any lane in the store footprint.
          // Only a known mask can rule out writes to its inactive lanes.
          if (it != masks_.end()) active = it->second;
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
      }
      return;
    }
    const auto checkpoint = journal_.size();
    const auto managed_checkpoint = caller_managed_journal_.size();
    VisitControlFlowBody(stmt->then_body_);
    auto then_exits = ReadYields(stmt, stmt->then_body_);
    // Snapshot only final intervals changed by this arm, not the entire state.
    // Merged-away insertions need no entry: their surviving interval covers
    // them. Incoming facts already survive Undo without being intersected.
    std::map<const Var*, Intervals> then_changes;
    if (stmt->HasElse()) {
      for (size_t i = checkpoint; i < journal_.size(); ++i) {
        const auto& change = journal_[i];
        if (!change.inserted) continue;
        const auto& state = initialized_.at(change.root);
        auto it = state.find(change.begin);
        if (it != state.end()) then_changes[change.root].emplace(*it);
      }
    }
    auto then_managed = RollbackCallerManaged(managed_checkpoint);
    Undo(checkpoint);
    if (stmt->HasElse()) {
      VisitControlFlowBody(stmt->else_body_);
      auto else_exits = ReadYields(stmt, stmt->else_body_);
      // Ordered disjoint intervals allow a linear overlap walk per changed
      // range, with logarithmic entry lookup. Include partial overlaps, not
      // just identical store boundaries, and leave else-only bytes unproved.
      std::vector<Change> common;
      for (const auto& [root, ranges] : then_changes) {
        auto state = initialized_.find(root);
        if (state == initialized_.end()) continue;
        for (const auto& [begin, end] : ranges) {
          auto it = state->second.lower_bound(begin);
          if (it != state->second.begin() && std::prev(it)->second > begin) --it;
          for (; it != state->second.end() && it->first < end; ++it) {
            auto overlap_begin = std::max(begin, it->first);
            auto overlap_end = std::min(end, it->second);
            if (overlap_begin < overlap_end) common.push_back({root, overlap_begin, overlap_end, true});
          }
        }
      }
      std::vector<const Var*> common_managed;
      for (const auto* root : then_managed) {
        if (caller_managed_.count(root)) common_managed.push_back(root);
      }
      RollbackCallerManaged(managed_checkpoint);
      for (const auto* root : common_managed) MarkCallerManaged(root);
      Undo(checkpoint);
      for (const auto& change : common) Add(change.root, change.begin, change.end);
      MergeYields(stmt, then_exits, else_exits);
    }
  }
  void VisitStmt_(const ForStmtPtr& stmt) override {
    auto start = As<ConstInt>(stmt->start_), stop = As<ConstInt>(stmt->stop_),
         step = As<ConstInt>(stmt->step_);
    if (start && stop && step &&
        ((step->value_ > 0 && start->value_ >= stop->value_) ||
         (step->value_ < 0 && start->value_ <= stop->value_))) {
      BindLoopAliases(stmt->iter_args_, stmt->return_vars_, stmt->body_, /*zero_trips=*/true);
      return;
    }
    BindLoopAliases(stmt->iter_args_, stmt->return_vars_, stmt->body_);
    auto checkpoint = journal_.size();
    auto managed_checkpoint = caller_managed_journal_.size();
    // Static nonempty loops execute the body at least once; one traversal is
    // sufficient for the currently supported static access intervals. Unknown
    // trip counts may be zero, so their writes cannot establish outgoing facts.
    IRVisitor::VisitStmt_(stmt);
    if (!(start && stop && step && step->value_ != 0)) {
      Undo(checkpoint);
      RollbackCallerManaged(managed_checkpoint);
    }
  }
  void VisitStmt_(const WhileStmtPtr& stmt) override {
    // Validate reads inside the body, but assume no guaranteed iteration.
    BindLoopAliases(stmt->iter_args_, stmt->return_vars_, stmt->body_);
    auto checkpoint = journal_.size();
    auto managed_checkpoint = caller_managed_journal_.size();
    IRVisitor::VisitStmt_(stmt);
    Undo(checkpoint);
    RollbackCallerManaged(managed_checkpoint);
  }

 private:
  // Analysis budget only, not a hardware/API lane limit. Large stores remain
  // legal; preinitialized destinations retain their complete incoming proof.
  static constexpr int64_t kMaxTrackedStoreBlocks = 256;

  // A selection between distinct allocations has its own analysis key.
  // Its MemRef is provisional and cannot prove writes to either source.
  std::map<const Var*, const Var*> selection_roots_;
  std::set<const Var*> caller_managed_;
  std::vector<const Var*> caller_managed_journal_;

  [[nodiscard]] bool IsCallerManaged(const Var* root) const { return caller_managed_.count(root) != 0; }

  void MarkCallerManaged(const Var* root) {
    if (caller_managed_.insert(root).second) caller_managed_journal_.push_back(root);
  }

  std::vector<const Var*> RollbackCallerManaged(size_t checkpoint) {
    auto begin = std::next(caller_managed_journal_.begin(), static_cast<std::ptrdiff_t>(checkpoint));
    std::vector<const Var*> removed(begin, caller_managed_journal_.end());
    for (const auto* root : removed) caller_managed_.erase(root);
    caller_managed_journal_.erase(begin, caller_managed_journal_.end());
    return removed;
  }

  [[nodiscard]] bool TracksWrites(const ExprPtr& expr, const Var* root) const {
    return root && (SelectionRoot(expr) || roots_.roots.count(root) || roots_.yielded_roots.count(root) ||
                    roots_.move_sources.count(root));
  }

  struct YieldRegion {
    const Var* root = nullptr;
    std::optional<int64_t> origin;
    int64_t prefix = 0;
    bool caller_managed = false;
  };

  [[nodiscard]] const Var* SelectionRoot(const ExprPtr& expr) const {
    if (auto var = AsVarLike(expr)) {
      auto found = selection_roots_.find(var.get());
      if (found != selection_roots_.end()) return found->second;
    }
    return nullptr;
  }

  [[nodiscard]] const Var* Root(const ExprPtr& expr) const {
    if (auto root = SelectionRoot(expr)) return root;
    auto tile = As<TileType>(expr->GetType());
    return tile && tile->memref_ ? (*tile->memref_)->base_.get() : nullptr;
  }

  void BindSelectionAlias(const VarPtr& result, const ExprPtr& source) {
    if (auto root = SelectionRoot(source)) selection_roots_[result.get()] = root;
  }

  void BindLoopAliases(const std::vector<IterArgPtr>& carries, const std::vector<VarPtr>& results,
                       const ControlFlowBodyPtr& body, bool zero_trips = false) {
    for (size_t i = 0; i < results.size(); ++i) {
      // Reuse the selection only for a storage-preserving backedge.
      if (zero_trips || roots_.StorageSource(body->yield_values_[i]) == carries[i].get()) {
        BindSelectionAlias(carries[i], carries[i]->initValue_);
        BindSelectionAlias(results[i], carries[i]);
      }
    }
  }

  void CopyInitialization(const ExprPtr& source, const VarPtr& result) {
    auto dst_root = Root(result);
    if (!TracksWrites(result, dst_root)) return;
    auto src_root = Root(source);
    auto src_tile = As<TileType>(source->GetType());
    auto dst_tile = As<TileType>(result->GetType());
    auto src_origin = TileByteOrigin(src_tile, SelectionRoot(source) != nullptr);
    auto dst_origin = TileByteOrigin(dst_tile);
    const auto bytes = DenseTileBytes(dst_tile);
    // Dense moves of the same dtype preserve byte positions within the Tile.
    // Nonlinear layouts, conversions and partial rectangles need a different transfer.
    if (!src_root || !src_origin || !dst_origin || IsCallerManaged(src_root) || HasDynamicExtents(src_tile) ||
        HasDynamicExtents(dst_tile) || src_tile->dtype_ != dst_tile->dtype_ || bytes <= 0 ||
        DenseTileBytes(src_tile) != bytes || InitializedTilePrefix(src_tile) != bytes ||
        InitializedTilePrefix(dst_tile) != bytes ||
        bytes > std::numeric_limits<int64_t>::max() - std::max(*src_origin, *dst_origin)) {
      MarkCallerManaged(dst_root);
      return;
    }
    if (src_root == dst_root) {
      if (src_origin != dst_origin) MarkCallerManaged(dst_root);
      return;
    }
    auto state = initialized_.find(src_root);
    if (state == initialized_.end()) return;
    const auto src_end = *src_origin + bytes;
    const auto& intervals = state->second;
    auto it = intervals.upper_bound(*src_origin);
    if (it != intervals.begin()) --it;
    // Bound range translation as with strided register stores.
    size_t copied = 0;
    for (; it != intervals.end() && it->first < src_end; ++it) {
      const auto begin = std::max(it->first, *src_origin);
      const auto end = std::min(it->second, src_end);
      if (begin >= end) continue;
      if (++copied > kMaxTrackedStoreBlocks) {
        MarkCallerManaged(dst_root);
        break;
      }
      Add(dst_root, *dst_origin + (begin - *src_origin), *dst_origin + (end - *src_origin));
    }
  }

  [[nodiscard]] std::vector<YieldRegion> ReadYields(const IfStmtPtr& stmt,
                                                    const ControlFlowBodyPtr& body) const {
    std::vector<YieldRegion> regions(stmt->return_vars_.size());
    if (regions.empty()) return regions;
    for (size_t i = 0; i < regions.size(); ++i) {
      regions[i] = ReadRegion(body->yield_values_[i]);
    }
    return regions;
  }

  [[nodiscard]] YieldRegion ReadRegion(const ExprPtr& value) const {
    if (!value) return {};
    auto tile = As<TileType>(value->GetType());
    auto root = Root(value);
    YieldRegion region{root, TileByteOrigin(tile, SelectionRoot(value) != nullptr), 0,
                       IsCallerManaged(root) || (!SelectionRoot(value) && HasDynamicExtents(tile))};
    if (!region.root || !region.origin) return region;
    region.prefix = InitializedPrefix(region.root, *region.origin, tile);
    return region;
  }

  [[nodiscard]] int64_t InitializedPrefix(const Var* root, int64_t origin, const TileTypePtr& tile) const {
    auto state = initialized_.find(root);
    if (state == initialized_.end()) return 0;
    auto it = state->second.upper_bound(origin);
    if (it == state->second.begin()) return 0;
    return std::min(DenseTileBytes(tile), std::max(int64_t{0}, std::prev(it)->second - origin));
  }

  // A caller-managed path imposes no static limit. Statically checked
  // paths still constrain the common prefix, including an unwritten path.
  static int64_t CommonPrefix(const YieldRegion& left, const YieldRegion& right) {
    if (left.caller_managed) return right.prefix;
    if (right.caller_managed) return left.prefix;
    return std::min(left.prefix, right.prefix);
  }

  void RecordJoinedSelection(const VarPtr& result, const YieldRegion& left, const YieldRegion& right) {
    RecordSelection(result, CommonPrefix(left, right), left.caller_managed && right.caller_managed);
  }

  void RecordSelection(const VarPtr& result, int64_t prefix, bool caller_managed) {
    selection_roots_[result.get()] = result.get();
    if (caller_managed) MarkCallerManaged(result.get());
    auto tile = As<TileType>(result->GetType());
    auto begin = TileByteOrigin(tile, /*logical=*/true);
    if (!begin) return;
    prefix = std::min(prefix, DenseTileBytes(tile));
    if (prefix <= std::numeric_limits<int64_t>::max() - *begin) {
      Add(result.get(), *begin, *begin + prefix);
    }
  }

  void MergeYields(const IfStmtPtr& stmt, const std::vector<YieldRegion>& then_exits,
                   const std::vector<YieldRegion>& else_exits) {
    for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
      const auto& result = stmt->return_vars_[i];
      auto tile = As<TileType>(result->GetType());
      if (!tile) continue;
      const auto& then_exit = then_exits[i];
      const auto& else_exit = else_exits[i];
      auto begin = TileByteOrigin(tile, /*logical=*/true);
      if ((!then_exit.caller_managed || IsCallerManaged(then_exit.root)) && then_exit.root &&
          then_exit.root == else_exit.root && then_exit.origin == begin && else_exit.origin == begin &&
          begin && then_exit.caller_managed == else_exit.caller_managed) {
        if (!tile->memref_ || then_exit.root != (*tile->memref_)->base_.get()) {
          selection_roots_[result.get()] = then_exit.root;
        }
        continue;
      }
      RecordJoinedSelection(result, then_exit, else_exit);
    }
  }

  struct Change {
    const Var* root;
    int64_t begin, end;
    // Undo erases inserted intervals and restores deleted intervals.
    bool inserted;
  };
  // Borrowed from the collector, which outlives this function-local checker.
  const RegisterRoots& roots_;
  ProgramPtr program_;
  // Bytes that may be initialized on each reaching path, shared by Tile aliases of a MemRef base.
  std::map<const Var*, Intervals> initialized_;
  // Known true-prefix lane counts for direct full_mask/active_mask results.
  // Not rolled back: SSA identity and scope/dominance validation prevent a
  // branch-local definition from being used outside its legal scope. Carries
  // and mask expressions are not propagated and remain unknown here.
  std::map<const Var*, int64_t> masks_;
  // Reversible interval edits; checkpoints avoid copying the entire state.
  std::vector<Change> journal_;

  // Maximal disjoint intervals make the predecessor of begin the only range
  // that could contain the entire requested access.
  bool Contains(const Var* root, int64_t begin, int64_t end) const {
    auto state = initialized_.find(root);
    if (state == initialized_.end()) return false;
    auto it = state->second.upper_bound(begin);
    return it != state->second.begin() && std::prev(it)->second >= end;
  }
  // Union a write's possible coverage into the state, recording inverse edits.
  // Empty writes establish no new facts.
  void Add(const Var* root, int64_t begin, int64_t end) {
    if (begin >= end) return;
    auto& intervals = initialized_[root];
    auto it = intervals.lower_bound(begin);
    if (it != intervals.begin() && std::prev(it)->second >= begin) --it;
    while (it != intervals.end() && it->first <= end) {
      begin = std::min(begin, it->first);
      end = std::max(end, it->second);
      journal_.push_back({root, it->first, it->second, false});
      it = intervals.erase(it);
    }
    intervals.emplace(begin, end);
    journal_.push_back({root, begin, end, true});
  }
  // Reverse edits in LIFO order, including merges that removed old intervals.
  void Undo(size_t checkpoint) {
    while (journal_.size() > checkpoint) {
      auto change = journal_.back();
      journal_.pop_back();
      auto& intervals = initialized_[change.root];
      if (change.inserted) {
        intervals.erase(change.begin);
      } else {
        intervals.emplace(change.begin, change.end);
      }
    }
  }
};
}  // namespace

void VerifyRegMemoryInitialization(const FunctionPtr& function, const ProgramPtr& program) {
  // Runtime-bound declarations have no body to analyze.
  if (!function || !function->body_ || function->func_type_ == FunctionType::VF) return;
  RegisterRoots collector;
  collector.program = program;
  collector.VisitStmt(function->body_);
  if (!collector.has_accesses) return;
  InitializationChecker checker(collector, program);
  // In/InOut contents come from the caller. Out parameters supply storage only
  // and must be written before a Reg load can consume their contents.
  for (size_t i = 0; i < function->params_.size(); ++i) {
    if (function->param_directions_[i] != ParamDirection::Out) checker.Initialize(function->params_[i]);
  }
  checker.VisitStmt(function->body_);
}
}  // namespace pypto::ir
