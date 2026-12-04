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
#include <tuple>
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

// Identify a dense rectangular proof by allocation, origin, row pitch and
// initialized bytes per row. The map value is the number of initialized rows.
using Rectangle = std::tuple<const Var*, int64_t, int64_t, int64_t>;

std::optional<Rectangle> GetRectangle(const TileTypePtr& tile) {
  if (!tile->memref_ || !tile->tile_view_ || tile->shape_.size() != 2) return std::nullopt;
  const auto& view = *tile->tile_view_;
  if (view.valid_shape.size() != 2 || view.blayout != TileLayout::row_major ||
      view.slayout != TileLayout::none_box || view.compact != CompactMode::null) {
    return std::nullopt;
  }
  auto cols = As<ConstInt>(tile->shape_[1]);
  auto valid_cols = As<ConstInt>(view.valid_shape[1]);
  const int64_t bytes = static_cast<int64_t>(tile->dtype_.GetByte());
  const auto& memref = *tile->memref_;
  auto offset = As<ConstInt>(memref->byte_offset_);
  if (!cols || !valid_cols || valid_cols->value_ <= 0 || valid_cols->value_ >= cols->value_ || bytes <= 0 ||
      cols->value_ > std::numeric_limits<int64_t>::max() / bytes || !offset || offset->value_ < 0) {
    return std::nullopt;
  }
  if (!view.stride.empty()) {
    if (view.stride.size() != 2) return std::nullopt;
    auto row_stride = As<ConstInt>(view.stride[0]);
    auto col_stride = As<ConstInt>(view.stride[1]);
    if (!row_stride || !col_stride || row_stride->value_ != cols->value_ || col_stride->value_ != 1) {
      return std::nullopt;
    }
  }
  int64_t origin = offset->value_;
  if (view.start_offset) {
    auto start = As<ConstInt>(view.start_offset);
    if (!start || start->value_ < 0 ||
        start->value_ > (std::numeric_limits<int64_t>::max() - origin) / bytes) {
      return std::nullopt;
    }
    origin += start->value_ * bytes;
  }
  return Rectangle{memref->base_.get(), origin, cols->value_ * bytes, valid_cols->value_ * bytes};
}

// Restrict state tracking to allocations touched by Reg memory operations.
// Views and store-result versions meet at their shared MemRef base identity.
class RegisterRoots : public IRVisitor {
 public:
  ProgramPtr program;
  std::set<const Var*> roots;
  // A dynamic write makes the allocation user-managed. Excluding the
  // whole alias group avoids rejecting a static read after a dynamic write.
  std::set<const Var*> dynamic_roots;

 protected:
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
};

// Disjoint initialized byte intervals, with an undo journal for conditional
// execution. Each insertion/deletion costs O(log N); the journal visits only
// changed intervals instead of copying the whole function's state per branch.
// An exhaustive conditional retains only facts proved on both paths; a
// possibly-empty loop establishes no new definite initialization.
class InitializationChecker : public IRVisitor {
 public:
  explicit InitializationChecker(const std::set<const Var*>& roots, ProgramPtr program)
      : roots_(roots), program_(std::move(program)) {}
  // Credit an input parameter or data-producing Tile result's valid region.
  // Unknown geometry contributes no proof; this never changes Tile metadata.
  void Initialize(const ExprPtr& expr) {
    auto tile = As<TileType>(expr->GetType());
    if (!tile || !tile->memref_.has_value()) return;
    const auto memref = tile->memref_.value();
    if (!roots_.count(memref->base_.get())) return;
    auto offset = As<ConstInt>(memref->byte_offset_);
    if (!offset || offset->value_ < 0) return;
    const int64_t bytes = static_cast<int64_t>(tile->dtype_.GetByte());
    if (bytes <= 0) return;
    int64_t begin = offset->value_, count = 1;
    // A missing start_offset is the canonical zero origin, not an unknown address.
    if (tile->tile_view_ && tile->tile_view_->start_offset) {
      auto start = As<ConstInt>(tile->tile_view_->start_offset);
      if (!start || start->value_ < 0 ||
          start->value_ > (std::numeric_limits<int64_t>::max() - begin) / bytes) {
        return;
      }
      begin += start->value_ * bytes;
    }
    const auto& valid_shape = tile->tile_view_ ? tile->tile_view_->valid_shape : tile->shape_;
    if (!valid_shape.empty() && valid_shape.size() != tile->shape_.size()) return;
    // Validate every dimension first: a zero outer valid extent means no bytes
    // are initialized, even if a partial inner extent would stop prefix growth.
    for (size_t i = 0; i < tile->shape_.size(); ++i) {
      auto shape = As<ConstInt>(tile->shape_[i]);
      auto valid = valid_shape.empty() ? shape : As<ConstInt>(valid_shape[i]);
      if (!shape || !valid || valid->value_ <= 0 || shape->value_ < valid->value_) return;
    }
    // Credit the contiguous initialized prefix up to the first physical gap.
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
    if (count > (std::numeric_limits<int64_t>::max() - begin) / bytes) return;
    const auto* root = memref->base_.get();
    Add(root, begin, begin + count * bytes);

    // Preserve the entire rectangle without expanding its row count. Keep
    // bounded interval proofs for combining writes and differently shaped aliases.
    auto rectangle = GetRectangle(tile);
    if (!rectangle) return;
    const auto [base, origin, pitch, width] = *rectangle;
    const auto valid_rows = As<ConstInt>(valid_shape[0])->value_;
    const auto rows =
        1 + std::min(valid_rows - 1, (std::numeric_limits<int64_t>::max() - origin - width) / pitch);
    AddRectangle(*rectangle, rows);
    if (auto var = AsVarLike(expr)) rectangle_sources_.insert_or_assign(var.get(), *rectangle);
    for (int64_t row = 1; row < std::min(rows, kMaxTrackedRegStrideBlocks); ++row) {
      const int64_t row_begin = origin + row * pitch;
      Add(base, row_begin, row_begin + width);
    }
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    // Check RHS reads before crediting the assignment's produced output.
    IRVisitor::VisitStmt_(stmt);
    // Track the producer through SSA aliases. The proof still lives in
    // rectangles_ and must be active on the path where the alias is read.
    if (auto source = AsVarLike(op_predicates::GetBufferAliasSource(stmt->value_))) {
      auto proof = rectangle_sources_.find(source.get());
      if (proof != rectangle_sources_.end()) rectangle_sources_.emplace(stmt->var_.get(), proof->second);
    }
    auto call = As<Call>(stmt->value_);
    if (!call || ResolveVFCall(call, program_)) return;  // Alias returns establish no new initialization.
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
      bound_regions_.push_back(BindVFRegion(helper, call));
      VisitStmt(bound_regions_.back());
      return;
    }
    if (IsOp(call, "reg.load") || IsOp(call, "reg.store") || IsOp(call, "reg.gather") ||
        IsOp(call, "reg.scatter") || IsOp(call, "reg.squeeze_store_step") ||
        IsOp(call, "reg.squeeze_store_flush")) {
      auto effect = GetRegMemoryEffect(call);
      if (!effect.root || !roots_.count(effect.root.get())) {
        IRVisitor::VisitExpr_(call);
        return;
      }
      if (effect.access == ArgEffect::Read && (!effect.begin || !effect.end)) {
        // The caller owns indexed/dynamic read safety; keep checking all other
        // accesses on this root, without crediting the read as a write.
        IRVisitor::VisitExpr_(call);
        return;
      }
      INTERNAL_CHECK_SPAN(effect.begin && effect.end, call->span_)
          << "Static register analysis requires known endpoints";
      auto tile = As<TileType>(effect.target->GetType());
      const int64_t bytes = static_cast<int64_t>(tile->dtype_.GetByte());
      INTERNAL_CHECK_SPAN(bytes > 0, call->span_) << "Register element must occupy at least one byte";
      CHECK_SPAN(*effect.end <= std::numeric_limits<int64_t>::max() / bytes, call->span_)
          << "Register byte interval overflows";
      int64_t begin = *effect.begin * bytes, end = *effect.end * bytes;
      const int64_t stride = GetKwargOr<int>(call->kwargs_, "block_stride", 1);
      if (effect.access == ArgEffect::Read) {
        CHECK_SPAN(Contains(effect.root.get(), effect.target, tile, begin, end, stride), call->span_)
            << "reg.load reads an uninitialized interval";
      } else {
        const auto reg = As<RegType>(call->args_[2]->GetType());
        int64_t active = reg->GetShape();
        if (effect.mask) {
          auto mask = AsVarLike(effect.mask);
          auto it = masks_.find(mask.get());
          // An unknown mask never initializes its false lanes. Known mask
          // generators prove only a prefix, not the entire register width.
          active = it == masks_.end() ? 0 : it->second;
        }
        const int64_t block = 32 / bytes;
        // Credit only written blocks; the enclosing interval contains gaps.
        // Bounds inference has already checked this arithmetic for all lanes.
        if (stride == 1) {
          Add(effect.root.get(), begin, begin + active * bytes);
        } else {
          // Lane counts are numeric IR attributes, not IR nodes. Expanding an
          // arbitrary count would violate the pass's O(N log N) budget. Keep
          // a fixed-size prefix proof; omitted blocks remain unproved, never
          // initialized gaps or a reason to disable checking this allocation.
          const int64_t tracked_lanes = std::min(active, kMaxTrackedRegStrideBlocks * block);
          for (int64_t lane = 0; lane < tracked_lanes; lane += block) {
            const int64_t start = begin + (lane / block) * stride * 32;
            Add(effect.root.get(), start, start + std::min(block, active - lane) * bytes);
          }
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }
  void VisitStmt_(const IfStmtPtr& stmt) override {
    VisitExpr(stmt->condition_);
    if (auto condition = As<ConstBool>(stmt->condition_)) {
      if (condition->value_) {
        VisitControlFlowBody(stmt->then_body_);
      } else if (stmt->HasElse()) {
        VisitControlFlowBody(stmt->else_body_);
      }
      return;
    }
    const auto checkpoint = journal_.size();
    const auto rectangle_checkpoint = rectangle_journal_.size();
    VisitControlFlowBody(stmt->then_body_);
    // Snapshot only final intervals changed by this arm, not the entire state.
    // Merged-away insertions need no entry: their surviving interval covers
    // them. Incoming facts already survive Undo without being intersected.
    std::map<const Var*, Intervals> then_changes;
    std::map<Rectangle, int64_t> then_rectangles;
    if (stmt->HasElse()) {
      for (size_t i = checkpoint; i < journal_.size(); ++i) {
        const auto& change = journal_[i];
        if (!change.inserted) continue;
        const auto& state = initialized_.at(change.root);
        auto it = state.find(change.begin);
        if (it != state.end()) then_changes[change.root].emplace(*it);
      }
      for (size_t i = rectangle_checkpoint; i < rectangle_journal_.size(); ++i) {
        const auto& rectangle = rectangle_journal_[i].first;
        then_rectangles.emplace(rectangle, rectangles_.at(rectangle));
      }
    }
    Undo(checkpoint, rectangle_checkpoint);
    if (stmt->HasElse()) {
      VisitControlFlowBody(stmt->else_body_);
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
      for (auto& [rectangle, rows] : then_rectangles) {
        auto other = rectangles_.find(rectangle);
        rows = other == rectangles_.end() ? 0 : std::min(rows, other->second);
      }
      Undo(checkpoint, rectangle_checkpoint);
      for (const auto& [rectangle, rows] : then_rectangles) AddRectangle(rectangle, rows);
      for (const auto& change : common) Add(change.root, change.begin, change.end);
    }
  }
  void VisitStmt_(const ForStmtPtr& stmt) override {
    auto start = As<ConstInt>(stmt->start_), stop = As<ConstInt>(stmt->stop_),
         step = As<ConstInt>(stmt->step_);
    if (start && stop && step &&
        ((step->value_ > 0 && start->value_ >= stop->value_) ||
         (step->value_ < 0 && start->value_ <= stop->value_))) {
      return;
    }
    const auto checkpoint = journal_.size();
    const auto rectangle_checkpoint = rectangle_journal_.size();
    // Static nonempty loops execute the body at least once; one traversal is
    // sufficient for the currently supported static access intervals. Unknown
    // trip counts may be zero, so their writes cannot establish outgoing facts.
    IRVisitor::VisitStmt_(stmt);
    if (!(start && stop && step && step->value_ != 0)) Undo(checkpoint, rectangle_checkpoint);
  }
  void VisitStmt_(const WhileStmtPtr& stmt) override {
    // Validate reads inside the body, but assume no guaranteed iteration.
    const auto checkpoint = journal_.size();
    const auto rectangle_checkpoint = rectangle_journal_.size();
    IRVisitor::VisitStmt_(stmt);
    Undo(checkpoint, rectangle_checkpoint);
  }

 private:
  struct Change {
    const Var* root;
    int64_t begin, end;
    // Undo erases inserted intervals and restores deleted intervals.
    bool inserted;
  };
  // Borrowed from the collector, which outlives this function-local checker.
  const std::set<const Var*>& roots_;
  ProgramPtr program_;
  std::vector<RegScopeStmtPtr> bound_regions_;
  // Definite initialization, shared by all Tile aliases of a MemRef base.
  std::map<const Var*, Intervals> initialized_;
  // Known true-prefix lane counts for direct full_mask/active_mask results.
  // Not rolled back: SSA identity and scope/dominance validation prevent a
  // branch-local definition from being used outside its legal scope. Carries
  // and mask expressions are not propagated and remain unknown here.
  std::map<const Var*, int64_t> masks_;
  // Reversible interval edits; checkpoints avoid copying the entire state.
  std::vector<Change> journal_;
  std::map<Rectangle, int64_t> rectangles_;
  // SSA alias provenance carries geometry only, independent of path-local facts.
  std::map<const Var*, Rectangle> rectangle_sources_;
  std::vector<std::pair<Rectangle, int64_t>> rectangle_journal_;

  void AddRectangle(const Rectangle& rectangle, int64_t rows) {
    if (rows == 0) return;
    auto& current = rectangles_[rectangle];
    if (rows <= current) return;
    rectangle_journal_.emplace_back(rectangle, current);
    current = rows;
  }

  // A contiguous load needs one initialized interval. A strided load may skip
  // gaps. Advance across all whole blocks covered by each initialized interval
  // so checking a large load costs work per interval, not per lane or block.
  bool Contains(const Var* root, const ExprPtr& target, const TileTypePtr& tile, int64_t begin, int64_t end,
                int64_t stride) const {
    auto state = initialized_.find(root);
    if (state == initialized_.end()) return false;
    auto rectangle = GetRectangle(tile);
    if (auto var = AsVarLike(target)) {
      auto source = rectangle_sources_.find(var.get());
      if (source != rectangle_sources_.end() && std::get<0>(source->second) == root) {
        rectangle = source->second;
      }
    }
    const auto proof = rectangle ? rectangles_.find(*rectangle) : rectangles_.end();
    const int64_t block_bytes = 32;
    const int64_t step = stride * block_bytes;
    for (int64_t checked = 0; checked < kMaxTrackedRegStrideBlocks; ++checked) {
      auto it = state->second.upper_bound(begin);
      int64_t initialized_end = it == state->second.begin() ? begin : std::prev(it)->second;
      if (proof != rectangles_.end()) {
        const auto [base, origin, pitch, width] = proof->first;
        if (begin >= origin && (begin - origin) / pitch < proof->second) {
          const int64_t column = (begin - origin) % pitch;
          if (column < width) {
            initialized_end = std::max(initialized_end, begin + (width - column));
            // A whole number of rows between blocks preserves the column.
            // Check the last block at once when the rectangle covers it.
            if (stride > 1 && step % pitch == 0 && width - column >= block_bytes &&
                (end - block_bytes - origin) / pitch < proof->second) {
              return true;
            }
          }
        }
      }
      if (initialized_end >= end) return true;
      if (stride == 1 || initialized_end - begin < block_bytes) return false;
      const int64_t advance = ((initialized_end - begin - block_bytes) / step + 1) * step;
      // A further block exists and its start is bounded by end.
      begin += advance;
    }
    return false;
  }
  // Union a proven write/output region into the state, recording inverse edits.
  // Empty writes (including unknown/empty masks) establish no new facts.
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
  void Undo(size_t checkpoint, size_t rectangle_checkpoint) {
    while (rectangle_journal_.size() > rectangle_checkpoint) {
      const auto& [rectangle, previous_rows] = rectangle_journal_.back();
      if (previous_rows > 0) {
        rectangles_.at(rectangle) = previous_rows;
      } else {
        rectangles_.erase(rectangle);
      }
      rectangle_journal_.pop_back();
    }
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
  for (auto root : collector.dynamic_roots) collector.roots.erase(root);
  if (collector.roots.empty()) return;
  InitializationChecker checker(collector.roots, program);
  // In/InOut contents come from the caller. Out parameters supply storage only
  // and must be written before a Reg load can consume their contents.
  for (size_t i = 0; i < function->params_.size(); ++i) {
    if (function->param_directions_[i] != ParamDirection::Out) checker.Initialize(function->params_[i]);
  }
  checker.VisitStmt(function->body_);
}
}  // namespace pypto::ir
