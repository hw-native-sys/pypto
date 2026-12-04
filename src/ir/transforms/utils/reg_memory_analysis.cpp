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
#include <memory>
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
#include "pypto/ir/transforms/utils/transform_utils.h"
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

bool WritesTileResult(const CallPtr& call) {
  return !IsOp(call, "tile.create") && !op_predicates::IsMxScaleGather(call) && !IsOp(call, "reg.store") &&
         !IsOp(call, "reg.scatter") && !IsOp(call, "reg.squeeze_store_flush") &&
         !op_predicates::IsBufferAliasingViewOp(call->op_->name_);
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
  // A dynamic write makes the allocation user-managed. Excluding the
  // whole alias group avoids rejecting a static read after a dynamic write.
  std::set<const Var*> dynamic_roots;
  std::map<const Var*, VarPtr> storage_aliases;
  std::map<const Var*, ExprPtr> definitions;
  std::map<const Var*, std::pair<ExprPtr, ExprPtr>> branch_inputs;
  struct LoopInput {
    IterArgPtr carry;
    ExprPtr backedge;
    std::optional<int64_t> trips;
  };
  std::map<const Var*, LoopInput> loop_results;
  std::set<const Var*> loop_carries;
  std::map<const Var*, std::vector<ExprPtr>> tuple_fields;

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    auto result = stmt->var_.get();
    definitions.emplace(result, stmt->value_);
    ExprPtr source = op_predicates::GetBufferAliasSource(stmt->value_);
    if (auto tuple = As<MakeTuple>(stmt->value_)) {
      RecordYields(tuple->elements_);
      tuple_fields.emplace(result, tuple->elements_);
    }
    if (auto call = As<Call>(stmt->value_)) {
      if (auto helper = ResolveVFCall(call, program)) {
        auto returned = VFReturnedArguments(helper, call);
        if (As<TupleType>(stmt->var_->GetType())) {
          RecordYields(returned);
          tuple_fields.emplace(result, std::move(returned));
        } else if (returned.size() == 1 && As<TileType>(stmt->var_->GetType())) {
          source = returned.front();
        }
      }
    }
    if (auto var = AsVarLike(source)) {
      const auto from = TileByteOrigin(As<TileType>(var->GetType()), /*logical=*/true);
      const auto to = TileByteOrigin(As<TileType>(stmt->var_->GetType()), /*logical=*/true);
      // Writebacks and views preserve the carry's identity only at the
      // same byte origin. Plain SSA copies preserve it by construction.
      if (AsVarLike(stmt->value_) || (from.has_value() && from == to)) {
        storage_aliases.emplace(stmt->var_.get(), StorageSource(var));
      }
    }
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitStmt_(const IfStmtPtr& stmt) override {
    if (!stmt->return_vars_.empty()) {
      RecordYields(stmt->then_body_->yield_values_);
      RecordYields(stmt->else_body_->yield_values_);
    }
    IRVisitor::VisitStmt_(stmt);
    for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
      auto then_value = stmt->then_body_->yield_values_[i];
      auto else_value = stmt->else_body_->yield_values_[i];
      if (auto condition = As<ConstBool>(stmt->condition_)) {
        then_value = else_value = condition->value_ ? then_value : else_value;
      }
      auto left = StorageSource(then_value);
      auto right = StorageSource(else_value);
      auto result = stmt->return_vars_[i].get();
      branch_inputs.emplace(result, std::make_pair(then_value, else_value));
      if (left && left == right) storage_aliases.emplace(result, left);
    }
  }

 public:
  [[nodiscard]] VarPtr StorageSource(const ExprPtr& value) const {
    auto var = AsVarLike(value);
    auto alias = storage_aliases.find(var.get());
    return alias == storage_aliases.end() ? var : alias->second;
  }

 protected:
  void VisitStmt_(const ForStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    RecordLoopInputs(stmt, transform_utils::EvalConstTripCount(stmt));
  }

  void VisitStmt_(const WhileStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    RecordLoopInputs(stmt, std::nullopt);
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
      auto tile = As<TileType>(effect.target->GetType());
      if (effect.root) {
        roots.insert(effect.root.get());
        // Unknown reads establish no initialization facts and must not hide
        // known uninitialized reads elsewhere on the same allocation.
        const bool dynamic_write = effect.access != ArgEffect::Read && (!effect.begin || !effect.end);
        if (dynamic_write || HasDynamicExtents(tile)) {
          dynamic_roots.insert(effect.root.get());
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  template <typename LoopPtr>
  void RecordLoopInputs(const LoopPtr& stmt, std::optional<int64_t> trips) {
    RecordYields(stmt->body_->yield_values_);
    for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
      const auto& carry = stmt->iter_args_[i];
      loop_carries.insert(carry.get());
      auto tile = As<TileType>(carry->initValue_->GetType());
      if (tile && tile->memref_) yielded_roots.insert((*tile->memref_)->base_.get());
      const auto& backedge = stmt->body_->yield_values_[i];
      const auto& result = stmt->return_vars_[i];
      loop_results.emplace(result.get(), LoopInput{carry, backedge, trips});
      const auto initializer = StorageSource(carry->initValue_);
      const auto source = StorageSource(backedge);
      if (initializer && (trips == 0 || source == carry || source == initializer)) {
        storage_aliases.emplace(result.get(), initializer);
      }
    }
  }

  void RecordYields(const std::vector<ExprPtr>& values) {
    for (const auto& value : values) {
      if (!value) continue;
      if (auto tuple = As<MakeTuple>(value)) RecordYields(tuple->elements_);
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
    if (!TracksWrites(expr, root)) return;
    auto begin = TileByteOrigin(tile, SelectionRoot(expr) != nullptr);
    if (!begin) return;
    const auto prefix = InitializedTilePrefix(tile);
    if (prefix <= std::numeric_limits<int64_t>::max() - *begin) Add(root, *begin, *begin + prefix);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    // Check RHS reads before crediting the assignment's produced output.
    IRVisitor::VisitStmt_(stmt);
    visited_values_.insert(stmt->var_.get());
    auto call = As<Call>(stmt->value_);
    if (!call) {
      BindSelectionAlias(stmt->var_, stmt->value_);
      if (auto tuple = As<MakeTuple>(stmt->value_)) {
        BindTupleSelectionAliases(stmt->var_, tuple->elements_);
      }
      return;
    }
    if (auto helper = ResolveVFCall(call, program_)) {
      auto returned = VFReturnedArguments(helper, call);
      if (As<TileType>(stmt->var_->GetType())) {
        if (returned.size() == 1) BindSelectionAlias(stmt->var_, returned.front());
      } else if (As<TupleType>(stmt->var_->GetType())) {
        BindTupleSelectionAliases(stmt->var_, returned);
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
    if (!WritesTileResult(call)) {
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
      const auto& view = call->args_[0];
      if (auto root = SelectionRoot(view); root && ExplicitDynamicView(view)) {
        MarkDynamicWrite(root);
      }
      Initialize(view);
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
        if (selection && effect.access != ArgEffect::Read) MarkDynamicWrite(selection);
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
        CHECK_SPAN(!tracked || IsCallerManaged(root) || Contains(root, begin, end), call->span_)
            << "reg.load reads an uninitialized interval";
      } else if (TracksWrites(effect.target, root)) {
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
        auto tuples = ReadTupleYields(body);
        MergeTupleYields(stmt, tuples, tuples);
      }
      return;
    }
    const auto checkpoint = journal_.size();
    const auto dynamic_checkpoint = dynamic_writes_.size();
    VisitControlFlowBody(stmt->then_body_);
    auto then_exits = ReadYields(stmt, stmt->then_body_);
    auto then_tuples = ReadTupleYields(stmt->then_body_);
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
    auto then_dynamic = RollbackDynamicWrites(dynamic_checkpoint);
    Undo(checkpoint);
    if (stmt->HasElse()) {
      VisitControlFlowBody(stmt->else_body_);
      auto else_exits = ReadYields(stmt, stmt->else_body_);
      auto else_tuples = ReadTupleYields(stmt->else_body_);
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
      std::vector<const Var*> common_dynamic;
      for (const auto* root : then_dynamic) {
        if (dynamic_selection_roots_.count(root)) common_dynamic.push_back(root);
      }
      RollbackDynamicWrites(dynamic_checkpoint);
      for (const auto* root : common_dynamic) MarkDynamicWrite(root);
      Undo(checkpoint);
      for (const auto& change : common) Add(change.root, change.begin, change.end);
      MergeYields(stmt, then_exits, else_exits);
      MergeTupleYields(stmt, then_tuples, else_tuples);
    }
  }
  void VisitStmt_(const ForStmtPtr& stmt) override {
    auto start = As<ConstInt>(stmt->start_), stop = As<ConstInt>(stmt->stop_),
         step = As<ConstInt>(stmt->step_);
    if (start && stop && step &&
        ((step->value_ > 0 && start->value_ >= stop->value_) ||
         (step->value_ < 0 && start->value_ <= stop->value_))) {
      BindLoopSelections(stmt, int64_t{0});
      return;
    }
    auto checkpoint = journal_.size();
    auto dynamic_checkpoint = dynamic_writes_.size();
    // Static nonempty loops execute the body at least once; one traversal is
    // sufficient for the currently supported static access intervals. Unknown
    // trip counts may be zero, so their writes cannot establish outgoing facts.
    auto trips = transform_utils::EvalConstTripCount(stmt);
    auto changed = BindLoopSelections(stmt, trips);
    IRVisitor::VisitStmt_(stmt);
    auto exits = ReadLoopExits(stmt, changed);
    auto tuples = ReadTupleYields(stmt->body_);
    if (!trips || *trips == 0) {
      Undo(checkpoint);
      RollbackDynamicWrites(dynamic_checkpoint);
    }
    PublishLoopExits(stmt->iter_args_, stmt->return_vars_, exits, trips.value_or(0) > 0);
    PublishLoopTuples(stmt, tuples, trips.value_or(0) > 0);
  }
  void VisitStmt_(const WhileStmtPtr& stmt) override {
    // Validate reads inside the body, but assume no guaranteed iteration.
    auto checkpoint = journal_.size();
    auto dynamic_checkpoint = dynamic_writes_.size();
    auto changed = BindLoopSelections(stmt, std::nullopt);
    IRVisitor::VisitStmt_(stmt);
    auto exits = ReadLoopExits(stmt, changed);
    auto tuples = ReadTupleYields(stmt->body_);
    Undo(checkpoint);
    RollbackDynamicWrites(dynamic_checkpoint);
    PublishLoopExits(stmt->iter_args_, stmt->return_vars_, exits, false);
    PublishLoopTuples(stmt, tuples, false);
  }

 private:
  // Analysis budget only, not a hardware/API lane limit. Large stores remain
  // legal; preinitialized destinations retain their complete incoming proof.
  static constexpr int64_t kMaxTrackedStoreBlocks = 256;

  // A selection between distinct allocations has its own analysis key.
  // Its MemRef is provisional and cannot prove writes to either source.
  std::map<const Var*, const Var*> selection_roots_;
  std::set<const Var*> caller_managed_;
  std::set<const Var*> dynamic_selection_roots_;
  std::vector<const Var*> dynamic_writes_;

  [[nodiscard]] bool IsCallerManaged(const Var* root) const {
    return caller_managed_.count(root) || roots_.dynamic_roots.count(root) ||
           dynamic_selection_roots_.count(root);
  }

  void MarkDynamicWrite(const Var* root) {
    if (dynamic_selection_roots_.insert(root).second) dynamic_writes_.push_back(root);
  }

  std::vector<const Var*> RollbackDynamicWrites(size_t checkpoint) {
    auto begin = std::next(dynamic_writes_.begin(), static_cast<std::ptrdiff_t>(checkpoint));
    std::vector<const Var*> removed(begin, dynamic_writes_.end());
    for (const auto* root : removed) dynamic_selection_roots_.erase(root);
    dynamic_writes_.erase(begin, dynamic_writes_.end());
    return removed;
  }

  std::set<const Var*> visited_values_;
  // Tuple copies share the per-field lookup table.
  using TupleFields = std::shared_ptr<const std::vector<ExprPtr>>;
  std::map<const Var*, TupleFields> tuple_fields_;
  std::vector<VarPtr> tuple_field_keys_;

  [[nodiscard]] bool TracksWrites(const ExprPtr& expr, const Var* root) const {
    return SelectionRoot(expr) || roots_.roots.count(root) || roots_.yielded_roots.count(root);
  }

  struct YieldRegion {
    const Var* root = nullptr;
    std::optional<int64_t> origin;
    int64_t prefix = 0;
    bool caller_managed = false;
    TileTypePtr tile;
    std::vector<YieldRegion> fields;
  };

  [[nodiscard]] const Var* SelectionRoot(const ExprPtr& expr) const {
    if (auto var = AsVarLike(expr)) {
      auto found = selection_roots_.find(var.get());
      if (found != selection_roots_.end()) return found->second;
    }
    if (auto field = ProjectedField(expr)) return Root(field);
    return nullptr;
  }

  [[nodiscard]] ExprPtr ProjectedField(const ExprPtr& expr) const {
    auto item = As<TupleGetItemExpr>(expr);
    if (!item) return nullptr;
    auto fields = LookupTupleFields(item->tuple_);
    auto index = static_cast<size_t>(item->index_);
    return fields && index < fields->size() ? (*fields)[index] : nullptr;
  }

  [[nodiscard]] TupleFields LookupTupleFields(const ExprPtr& value) const {
    if (auto tuple = As<MakeTuple>(value)) {
      return TupleFields(tuple, &tuple->elements_);
    }
    auto var = AsVarLike(value);
    auto found = tuple_fields_.find(var.get());
    if (found != tuple_fields_.end()) return found->second;
    if (auto field = ProjectedField(value)) return LookupTupleFields(field);
    return nullptr;
  }

  [[nodiscard]] const Var* Root(const ExprPtr& expr) const {
    if (auto root = SelectionRoot(expr)) return root;
    auto tile = As<TileType>(expr->GetType());
    return tile && tile->memref_ ? (*tile->memref_)->base_.get() : nullptr;
  }

  void BindSelectionAlias(const VarPtr& result, const ExprPtr& source) {
    if (auto root = SelectionRoot(source)) selection_roots_[result.get()] = root;
    if (As<TupleType>(result->GetType())) {
      if (auto fields = LookupTupleFields(source)) tuple_fields_[result.get()] = std::move(fields);
    }
  }

  void BindTupleSelectionAliases(const VarPtr& result, const std::vector<ExprPtr>& elements) {
    tuple_fields_[result.get()] = std::make_shared<const std::vector<ExprPtr>>(elements);
  }

  void BindLoopInitializer(const IterArgPtr& carry) {
    BindSelectionAlias(carry, carry->initValue_);
    auto tile = As<TileType>(carry->GetType());
    if (tile && !tile->memref_) {
      auto seed = ReadRegion(carry->initValue_);
      if (seed.root && seed.origin && seed.origin == TileByteOrigin(tile, /*logical=*/true)) {
        selection_roots_[carry.get()] = seed.root;
      } else {
        RecordSelection(carry, seed.prefix, seed.caller_managed);
      }
    }
  }

  template <typename LoopPtr>
  std::vector<bool> BindLoopSelections(const LoopPtr& stmt, std::optional<int64_t> trips) {
    std::vector<bool> changed(stmt->return_vars_.size());
    for (size_t i = 0; i < changed.size(); ++i) {
      const auto& carry = stmt->iter_args_[i];
      const auto& backedge = stmt->body_->yield_values_[i];
      const auto source = roots_.StorageSource(backedge);
      if (trips == 0 || source == carry || backedge == carry->initValue_) {
        BindLoopInitializer(carry);
        BindSelectionAlias(stmt->return_vars_[i], carry);
        continue;
      }
      if (As<TupleType>(carry->GetType())) {
        // A backedge projection of carry refers to the corresponding
        // incoming field when forming the loop-header meet.
        BindSelectionAlias(carry, carry->initValue_);
        if (trips != 1) {
          MergeTupleFields(carry, ReadTupleFields(carry->initValue_),
                           ReadTupleFields(backedge, /*before_loop=*/true));
        }
        continue;
      }
      if (!As<TileType>(carry->GetType())) continue;
      // A plain Tile with the same address can still be a conditional result.
      // Only a proven identity backedge can reuse the initializer's facts.
      changed[i] = true;
      // Meet the initializer with the bytes guaranteed on the backedge.
      if (trips == 1) {
        BindLoopInitializer(carry);
      } else {
        auto seed = ReadRegion(carry->initValue_);
        size_t budget = kMaxBackedgeLookups;
        auto next = ReadBackedge(backedge, budget);
        if (auto target = roots_.StorageSource(backedge); target && target != carry) {
          ApplyBackedgeWrites(stmt->body_->stmts_, target, next, budget);
        }
        RecordJoinedSelection(carry, seed, next);
      }
    }
    return changed;
  }

  template <typename LoopPtr>
  [[nodiscard]] std::vector<std::optional<YieldRegion>> ReadLoopExits(
      const LoopPtr& stmt, const std::vector<bool>& changed) const {
    std::vector<std::optional<YieldRegion>> exits(changed.size());
    for (size_t i = 0; i < changed.size(); ++i) {
      if (changed[i]) exits[i] = ReadRegion(stmt->body_->yield_values_[i]);
    }
    return exits;
  }

  void PublishLoopExits(const std::vector<IterArgPtr>& carries, const std::vector<VarPtr>& results,
                        const std::vector<std::optional<YieldRegion>>& exits, bool nonempty) {
    for (size_t i = 0; i < results.size(); ++i) {
      visited_values_.insert(results[i].get());
      const auto& exit = exits[i];
      if (!exit.has_value()) continue;
      // After rollback, the seed represents the zero-trip path.
      auto seed = nonempty ? *exit : ReadRegion(carries[i]->initValue_);
      RecordJoinedSelection(results[i], *exit, seed);
    }
  }

  using TupleRegions = std::vector<YieldRegion>;

  [[nodiscard]] TupleRegions ReadTupleFields(const ExprPtr& value, bool before_loop = false) const {
    size_t budget = kMaxBackedgeLookups;
    return ReadTupleFields(value, before_loop, budget);
  }

  [[nodiscard]] TupleRegions ReadTupleFields(const ExprPtr& value, bool before_loop, size_t& budget) const {
    if (!value || !As<TupleType>(value->GetType())) return {};
    auto known = LookupTupleFields(value);
    const std::vector<ExprPtr>* fields = known.get();
    if (before_loop && !fields) {
      if (budget == 0) return {};
      --budget;
      auto source = roots_.StorageSource(value);
      auto branch = roots_.branch_inputs.find(source.get());
      if (branch != roots_.branch_inputs.end()) {
        auto left = ReadTupleFields(branch->second.first, true, budget);
        auto right = ReadTupleFields(branch->second.second, true, budget);
        return MeetTupleRegions(left, right);
      }
      auto indexed = roots_.tuple_fields.find(source.get());
      if (indexed != roots_.tuple_fields.end()) fields = &indexed->second;
    }
    TupleRegions regions;
    if (!fields) return regions;
    regions.reserve(fields->size());
    for (const auto& field : *fields) {
      auto region = before_loop ? ReadBackedge(field, budget) : ReadRegion(field);
      region.fields = ReadTupleFields(field, before_loop, budget);
      regions.push_back(std::move(region));
    }
    return regions;
  }

  static TupleRegions MeetTupleRegions(const TupleRegions& left, const TupleRegions& right) {
    if (left.size() != right.size()) return {};
    TupleRegions common(left.size());
    for (size_t i = 0; i < common.size(); ++i) {
      auto& region = common[i];
      region.prefix = CommonPrefix(left[i], right[i]);
      region.caller_managed = left[i].caller_managed && right[i].caller_managed;
      if (left[i].root == right[i].root && left[i].origin == right[i].origin &&
          left[i].caller_managed == right[i].caller_managed) {
        region.root = left[i].root;
        region.origin = left[i].origin;
      }
      if (left[i].tile == right[i].tile) region.tile = left[i].tile;
      region.fields = MeetTupleRegions(left[i].fields, right[i].fields);
    }
    return common;
  }

  [[nodiscard]] std::vector<TupleRegions> ReadTupleYields(const ControlFlowBodyPtr& body) const {
    std::vector<TupleRegions> regions;
    regions.reserve(body->yield_values_.size());
    for (const auto& value : body->yield_values_) regions.push_back(ReadTupleFields(value));
    return regions;
  }

  void MergeTupleYields(const IfStmtPtr& stmt, const std::vector<TupleRegions>& left,
                        const std::vector<TupleRegions>& right) {
    for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
      MergeTupleFields(stmt->return_vars_[i], left[i], right[i]);
    }
  }

  template <typename LoopPtr>
  void PublishLoopTuples(const LoopPtr& stmt, const std::vector<TupleRegions>& exits, bool nonempty) {
    for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
      const auto& exit = exits[i];
      const auto seed = nonempty ? exit : ReadTupleFields(stmt->iter_args_[i]->initValue_);
      MergeTupleFields(stmt->return_vars_[i], exit, seed);
    }
  }

  void MergeTupleFields(const VarPtr& result, const TupleRegions& left, const TupleRegions& right) {
    auto tuple = As<TupleType>(result->GetType());
    if (!tuple || (left.empty() && right.empty())) return;
    std::vector<ExprPtr> fields(tuple->types_.size());
    for (size_t i = 0; i < fields.size(); ++i) {
      const YieldRegion unknown;
      const auto& left_field = i < left.size() ? left[i] : unknown;
      const auto& right_field = i < right.size() ? right[i] : unknown;
      const auto& type = tuple->types_[i];
      if (As<TupleType>(type)) {
        auto field = std::make_shared<Var>(result->name_hint_, type, result->span_);
        MergeTupleFields(field, left_field.fields, right_field.fields);
        fields[i] = field;
        tuple_field_keys_.push_back(std::move(field));
        continue;
      }
      auto tile = As<TileType>(type);
      if (!tile) continue;
      // InitMemRef retains a common VF return type for the projection even
      // when the tuple's declared element type has a different view.
      if (left_field.tile && left_field.tile == right_field.tile) tile = left_field.tile;
      auto field = std::make_shared<Var>(result->name_hint_, tile, result->span_);
      auto origin = TileByteOrigin(tile, /*logical=*/true);
      // A root can be reused only when both views address the same bytes.
      if (left_field.root && left_field.root == right_field.root && origin && left_field.origin == origin &&
          right_field.origin == origin && left_field.caller_managed == right_field.caller_managed) {
        selection_roots_[field.get()] = left_field.root;
      } else {
        RecordJoinedSelection(field, left_field, right_field);
      }
      fields[i] = field;
      // Rebinding a carry can replace its table before the analysis ends.
      tuple_field_keys_.push_back(std::move(field));
    }
    BindTupleSelectionAliases(result, fields);
  }

  // Use facts available at entry and the guarantees of value producers.
  // Bound the search for aliases and branch operands per carry.
  static constexpr size_t kMaxBackedgeLookups = 64;

  [[nodiscard]] bool ExplicitDynamicView(const ExprPtr& value) const {
    if (!HasDynamicExtents(As<TileType>(value->GetType()))) return false;
    auto operand = value;
    for (size_t i = 0; operand && i < kMaxBackedgeLookups; ++i) {
      if (auto field = ProjectedField(operand)) {
        operand = std::move(field);
        continue;
      }
      auto definition = roots_.definitions.find(AsVarLike(operand).get());
      if (definition == roots_.definitions.end()) break;
      if (IsOp(As<Call>(definition->second), "tile.set_validshape")) return true;
      if (As<TupleGetItemExpr>(definition->second)) {
        operand = definition->second;
      } else {
        operand = op_predicates::GetBufferAliasSource(definition->second);
      }
    }
    return false;
  }

  // Follow writes to a stable yielded destination along each path to the
  // backedge, including stores whose SSA result is discarded.
  void ApplyBackedgeWrites(const StmtPtr& stmt, const VarPtr& target, YieldRegion& region,
                           size_t& budget) const {
    if (budget == 0) return;
    --budget;
    if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) ApplyBackedgeWrites(child, target, region, budget);
      return;
    }
    if (auto scope = As<RegScopeStmt>(stmt)) {
      ApplyBackedgeWrites(scope->body_, target, region, budget);
      return;
    }
    if (auto branch = As<IfStmt>(stmt)) {
      if (auto condition = As<ConstBool>(branch->condition_)) {
        ApplyBackedgeWrites((condition->value_ ? branch->then_body_ : branch->else_body_)->stmts_, target,
                            region, budget);
      } else {
        auto left = region;
        auto right = region;
        ApplyBackedgeWrites(branch->then_body_->stmts_, target, left, budget);
        ApplyBackedgeWrites(branch->else_body_->stmts_, target, right, budget);
        region.prefix = CommonPrefix(left, right);
        region.caller_managed = left.caller_managed && right.caller_managed;
      }
      return;
    }
    CallPtr call;
    if (auto assigned = As<AssignStmt>(stmt)) call = As<Call>(assigned->value_);
    if (auto eval = As<EvalStmt>(stmt)) call = As<Call>(eval->expr_);
    if (IsOp(call, "reg.store") && roots_.StorageSource(call->args_[0]) == target) {
      auto tile = As<TileType>(target->GetType());
      if (TileByteOrigin(tile, /*logical=*/true) ==
          TileByteOrigin(As<TileType>(call->args_[0]->GetType()), /*logical=*/true)) {
        ApplyBackedgeStore(call, GetRegMemoryEffect(call), tile, region);
      }
    }
  }

  [[nodiscard]] YieldRegion ReadBackedgeStore(const CallPtr& call, const TileTypePtr& tile,
                                              size_t& budget) const {
    auto effect = GetRegMemoryEffect(call);
    auto region = ReadBackedge(effect.target, budget);
    ApplyBackedgeStore(call, effect, tile, region);
    return region;
  }

  void ApplyBackedgeStore(const CallPtr& call, const RegMemoryEffect& effect, const TileTypePtr& tile,
                          YieldRegion& region) const {
    region.tile = tile;
    auto origin = TileByteOrigin(tile, /*logical=*/true);
    if (!effect.begin || !effect.end) {
      region.caller_managed = true;
      return;
    }
    if (!origin || GetKwargOr<int>(call->kwargs_, "block_stride", 1) != 1) return;
    const auto bytes = static_cast<int64_t>(tile->dtype_.GetByte());
    if (bytes <= 0 || *effect.end > std::numeric_limits<int64_t>::max() / bytes) return;
    if (!region.origin) region.origin = origin;
    if (region.origin != origin) return;
    auto active = As<RegType>(call->args_[2]->GetType())->GetShape();
    if (effect.mask) {
      active = 0;
      auto mask = roots_.definitions.find(AsVarLike(effect.mask).get());
      if (mask != roots_.definitions.end()) {
        auto mask_call = As<Call>(mask->second);
        if (IsOp(mask_call, "reg.full_mask")) {
          active = As<RegType>(effect.mask->GetType())->GetShape();
        } else if (IsOp(mask_call, "reg.active_mask")) {
          if (auto count = As<ConstInt>(mask_call->args_[0])) active = count->value_;
        }
      }
    }
    const auto begin = *effect.begin * bytes;
    if (begin >= *origin && begin - *origin <= region.prefix) {
      const auto end = (std::min(*effect.end - *effect.begin, active) + *effect.begin) * bytes;
      region.prefix = std::min(DenseTileBytes(tile), std::max(region.prefix, end - *origin));
    }
    return;
  }

  [[nodiscard]] YieldRegion ReadBackedge(const ExprPtr& value, size_t& budget) const {
    if (!value || budget == 0) return {};
    --budget;
    if (auto field = ProjectedField(value)) return ReadBackedge(field, budget);
    auto var = AsVarLike(value);
    if (!var) return {};
    if (SelectionRoot(value) || visited_values_.count(var.get())) return ReadRegion(value);
    auto tile = As<TileType>(var->GetType());
    auto branch = roots_.branch_inputs.find(var.get());
    if (branch != roots_.branch_inputs.end()) {
      auto left = ReadBackedge(branch->second.first, budget);
      auto right = ReadBackedge(branch->second.second, budget);
      YieldRegion result;
      result.prefix = CommonPrefix(left, right);
      result.caller_managed = left.caller_managed && right.caller_managed;
      result.tile = tile;
      result.origin = TileByteOrigin(tile, /*logical=*/true);
      return result;
    }
    auto loop = roots_.loop_results.find(var.get());
    if (loop != roots_.loop_results.end()) {
      const auto& [carry, backedge, trips] = loop->second;
      if (auto source = roots_.StorageSource(value); source != var) {
        return ReadBackedge(source, budget);
      }
      if (trips == 0) return ReadBackedge(carry->initValue_, budget);
      auto exit = ReadBackedge(backedge, budget);
      if (!trips) {
        auto seed = ReadBackedge(carry->initValue_, budget);
        exit.prefix = CommonPrefix(seed, exit);
        exit.caller_managed = seed.caller_managed && exit.caller_managed;
      }
      exit.root = nullptr;
      exit.origin = TileByteOrigin(tile, /*logical=*/true);
      exit.tile = tile;
      return exit;
    }
    if (roots_.loop_carries.count(var.get())) return {};
    auto assigned = roots_.definitions.find(var.get());
    if (assigned == roots_.definitions.end()) return ReadRegion(value);
    auto call = As<Call>(assigned->second);
    if (tile && IsOp(call, "reg.store")) return ReadBackedgeStore(call, tile, budget);
    if (AsVarLike(assigned->second)) return ReadBackedge(assigned->second, budget);
    if (auto source = roots_.StorageSource(value); source != var) {
      auto region = ReadBackedge(source, budget);
      region.prefix = std::min(region.prefix, DenseTileBytes(tile));
      region.tile = tile;
      return region;
    }
    if (As<TupleGetItemExpr>(assigned->second)) return ReadBackedge(assigned->second, budget);
    if (call && tile && op_predicates::IsBufferAliasingViewOp(call->op_->name_)) {
      auto origin = TileByteOrigin(tile, /*logical=*/true);
      auto source = ReadBackedge(op_predicates::GetBufferAliasSource(call), budget);
      YieldRegion view;
      view.tile = tile;
      view.origin = origin;
      view.caller_managed = source.caller_managed;
      if (origin && source.origin && *origin >= *source.origin) {
        const auto delta = *origin - *source.origin;
        view.prefix = std::min(DenseTileBytes(tile), std::max(int64_t{0}, source.prefix - delta));
        if (source.root) {
          const auto available = std::max(int64_t{0}, DenseTileBytes(source.tile) - delta);
          view.prefix =
              std::max(view.prefix, std::min(available, InitializedPrefix(source.root, *origin, tile)));
          view.root = source.root;
        }
      }
      return view;
    }
    // A fresh data-producing result guarantees its own valid prefix. Never
    // borrow intervals from the provisional MemRef of an unvisited value.
    if (call && tile && !As<GlobalVar>(call->op_) && WritesTileResult(call)) {
      YieldRegion result;
      result.prefix = std::min(DenseTileBytes(tile), InitializedTilePrefix(tile));
      result.caller_managed = HasDynamicExtents(tile);
      result.origin = TileByteOrigin(tile, /*logical=*/true);
      result.tile = tile;
      return result;
    }
    return {};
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
    YieldRegion region{root, TileByteOrigin(tile, SelectionRoot(value) != nullptr),
                       0,    IsCallerManaged(root) || (!SelectionRoot(value) && HasDynamicExtents(tile)),
                       tile, {}};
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
    if (caller_managed) caller_managed_.insert(result.get());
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
      visited_values_.insert(result.get());
      auto tile = As<TileType>(result->GetType());
      if (!tile) continue;
      const auto& then_exit = then_exits[i];
      const auto& else_exit = else_exits[i];
      auto begin = TileByteOrigin(tile, /*logical=*/true);
      if (then_exit.root && then_exit.root == else_exit.root && then_exit.origin == begin &&
          else_exit.origin == begin && begin && then_exit.caller_managed == else_exit.caller_managed) {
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
  // Definite initialization, shared by all Tile aliases of a MemRef base.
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
  for (auto root : collector.dynamic_roots) collector.roots.erase(root);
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
