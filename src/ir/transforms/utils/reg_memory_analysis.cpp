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
  std::map<const Var*, ExprPtr> definitions;
  struct BranchExit {
    ExprPtr left;
    ExprPtr right;
    IfStmtPtr branch;
  };
  std::map<const Var*, BranchExit> branches;
  std::set<const Var*> sources;
  struct LoopInputs {
    std::vector<IterArgPtr> carries;
    ControlFlowBodyPtr body;
    std::optional<int64_t> trips;
  };
  std::map<const Var*, std::pair<std::shared_ptr<const LoopInputs>, size_t>> loop_results;
  std::map<const Var*, std::pair<ExprPtr, ExprPtr>> mask_loops;
  [[nodiscard]] const Var* StorageSource(const ExprPtr& value) const {
    auto var = AsVarLike(value);
    auto found = aliases_.find(var.get());
    return found == aliases_.end() ? var.get() : found->second;
  }

  [[nodiscard]] const Var* StorageOwner(const Var* var) const {
    auto found = storage_owners_.find(var);
    return found == storage_owners_.end() ? var : found->second;
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    definitions.emplace(stmt->var_.get(), stmt->value_);
    if (auto tuple = As<MakeTuple>(stmt->value_)) {
      for (const auto& field : tuple->elements_) TrackSource(field);
    }
    if (auto call = As<Call>(stmt->value_)) {
      if (IsOp(call, "tile.move")) TrackSource(call->args_[0]);
      if (auto helper = ResolveVFCall(call, program)) {
        for (const auto& argument : VFReturnedArguments(helper, call)) TrackSource(argument);
      }
    }
    auto source = op_predicates::GetBufferAliasSource(stmt->value_);
    if (auto var = AsVarLike(source)) {
      storage_owners_.emplace(stmt->var_.get(), StorageOwner(var.get()));
      auto from = TileByteOrigin(As<TileType>(var->GetType()), /*logical=*/true);
      auto to = TileByteOrigin(As<TileType>(stmt->var_->GetType()), /*logical=*/true);
      if (AsVarLike(stmt->value_) || (from && from == to)) {
        aliases_.emplace(stmt->var_.get(), StorageSource(var));
      }
    }
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitStmt_(const IfStmtPtr& stmt) override {
    for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
      auto left = stmt->then_body_->yield_values_[i];
      auto right = stmt->else_body_->yield_values_[i];
      if (auto condition = As<ConstBool>(stmt->condition_)) left = right = condition->value_ ? left : right;
      TrackSource(left);
      TrackSource(right);
      branches.emplace(stmt->return_vars_[i].get(), BranchExit{left, right, stmt});
    }
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitStmt_(const ForStmtPtr& stmt) override {
    TrackLoop(stmt->iter_args_, stmt->return_vars_, stmt->body_, transform_utils::EvalConstTripCount(stmt));
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitStmt_(const WhileStmtPtr& stmt) override {
    TrackLoop(stmt->iter_args_, stmt->return_vars_, stmt->body_, std::nullopt);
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
  std::map<const Var*, const Var*> storage_owners_;

  void TrackSource(const ExprPtr& value) {
    if (auto tuple = As<MakeTuple>(value)) {
      for (const auto& field : tuple->elements_) TrackSource(field);
    }
    auto tile = As<TileType>(value->GetType());
    if (tile && tile->memref_) sources.insert((*tile->memref_)->base_.get());
  }

  void TrackLoop(const std::vector<IterArgPtr>& carries, const std::vector<VarPtr>& results,
                 const ControlFlowBodyPtr& body, std::optional<int64_t> trips) {
    auto inputs = std::make_shared<LoopInputs>(LoopInputs{carries, body, trips});
    for (size_t i = 0; i < results.size(); ++i) {
      loop_results.emplace(results[i].get(), std::make_pair(inputs, i));
      if (!As<RegType>(carries[i]->GetType())) continue;
      auto backedge = body->yield_values_[i];
      auto seed = carries[i]->initValue_;
      if (backedge == carries[i]) backedge = seed;
      mask_loops.emplace(carries[i].get(), std::make_pair(seed, trips && *trips <= 1 ? seed : backedge));
      mask_loops.emplace(results[i].get(),
                         std::make_pair(trips && *trips > 0 ? backedge : seed, trips == 0 ? seed : backedge));
    }
    for (const auto& carry : carries) TrackSource(carry->initValue_);
    for (const auto& value : body->yield_values_) TrackSource(value);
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
  void Initialize(const ExprPtr& expr, bool caller_managed = true) {
    auto tile = As<TileType>(expr->GetType());
    auto root = Root(expr);
    if (!TracksWrites(expr, root)) return;
    auto begin = TileByteOrigin(tile, SelectionRoot(expr) != nullptr);
    if (!begin || HasDynamicExtents(tile)) {
      if (caller_managed) {
        MarkViewManaged(expr);
      } else {
        MarkCallerManaged(ViewIdentity(expr));
      }
      return;
    }
    const auto prefix = InitializedTilePrefix(tile);
    if (prefix <= std::numeric_limits<int64_t>::max() - *begin) Add(root, *begin, *begin + prefix);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    // Check RHS reads before crediting the assignment's produced output.
    IRVisitor::VisitStmt_(stmt);
    visited_.insert(stmt->var_.get());
    auto call = As<Call>(stmt->value_);
    if (!call) {
      BindSelectionAlias(stmt->var_, stmt->value_);
      if (auto key = ViewIdentity(stmt->value_)) view_aliases_[stmt->var_.get()] = key;
      return;
    }
    if (auto helper = ResolveVFCall(call, program_)) {
      auto returned = VFReturnedArguments(helper, call);
      if (As<TileType>(stmt->var_->GetType())) {
        if (returned.size() == 1) BindSelectionAlias(stmt->var_, returned.front());
      } else if (As<TupleType>(stmt->var_->GetType())) {
        tuple_fields_[stmt->var_.get()] = std::move(returned);
      }
      return;
    }
    auto tile = As<TileType>(stmt->var_->GetType());
    if (!tile) return;
    if (auto source = op_predicates::GetBufferAliasSource(call)) {
      BindSelectionAlias(stmt->var_, source);
      if (IsCallerManaged(ViewIdentity(source)) &&
          ViewContains(As<TileType>(source->GetType()), As<TileType>(stmt->var_->GetType()))) {
        MarkCallerManaged(stmt->var_.get());
      }
      return;
    }
    if (IsOp(call, "tile.create") || IsOp(call, "tile.alloc")) return;
    if (IsOp(call, "tile.full") || IsOp(call, "tile.load")) {
      Initialize(stmt->var_);
    } else if (IsOp(call, "tile.move")) {
      CopyInitialization(call->args_[0], stmt->var_);
    } else if (auto root = Root(stmt->var_); TracksWrites(stmt->var_, root)) {
      // Transfer semantics for other producers are outside this analysis.
      MarkViewManaged(stmt->var_);
    }
  }
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "tile.mark_remote_written")) {
      // Record exactly the externally initialized view, not its backing pool.
      Initialize(call->args_[0], /*caller_managed=*/false);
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
        if (effect.access != ArgEffect::Read) MarkViewManaged(effect.target);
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
        CHECK_SPAN(!tracked || IsCallerManaged(root) || IsCallerManaged(ViewIdentity(effect.target)) ||
                       (!selection && HasDynamicExtents(tile)) || Contains(root, begin, end),
                   call->span_)
            << "reg.load reads an uninitialized interval";
      } else if (TracksWrites(effect.target, root)) {
        const auto reg = As<RegType>(call->args_[2]->GetType());
        const auto patterns = StoreMasks(effect.mask, reg->GetShape());
        const int64_t stride = GetKwargOr<int>(call->kwargs_, "block_stride", 1);
        const int64_t block = 32 / bytes;
        // Credit only written blocks; the enclosing interval contains gaps.
        // Bounds inference has already checked this arithmetic for all lanes.
        for (const auto& mask : patterns) {
          if (mask.active == 0) continue;
          const auto group_size = mask.group ? mask.group : reg->GetShape();
          const auto groups = reg->GetShape() / group_size;
          int64_t ranges = 0;
          for (int64_t group = 0; group < groups && ranges < kMaxTrackedStoreBlocks; ++group) {
            auto lane = group * group_size;
            const auto end_lane = lane + mask.active;
            while (lane < end_lane && ranges < kMaxTrackedStoreBlocks) {
              const auto count =
                  stride == 1 ? end_lane - lane : std::min(block - lane % block, end_lane - lane);
              const auto start = stride == 1 ? begin + lane * bytes
                                             : begin + (lane / block) * stride * 32 + lane % block * bytes;
              Add(root, start, start + count * bytes);
              lane += count;
              ++ranges;
            }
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
        auto exits = ReadYields(body);
        MergeYields(stmt, exits, exits);
      }
      return;
    }
    const auto checkpoint = journal_.size();
    const auto managed_checkpoint = caller_managed_journal_.size();
    VisitControlFlowBody(stmt->then_body_);
    auto then_exits = ReadYields(stmt->then_body_);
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
      auto else_exits = ReadYields(stmt->else_body_);
      // Ordered disjoint intervals allow a linear overlap walk per changed
      // range, with logarithmic entry lookup. Include partial overlaps, not
      // just identical store boundaries, and leave else-only bytes unproved.
      std::vector<Change> common;
      for (const auto& [root, ranges] : then_changes) {
        if (IsCallerManaged(root)) {
          for (const auto& [begin, end] : ranges) common.push_back({root, begin, end, true});
          continue;
        }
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
      const std::set<const Var*> managed_in_then(then_managed.begin(), then_managed.end());
      for (size_t i = checkpoint; i < journal_.size(); ++i) {
        const auto& change = journal_[i];
        if (change.inserted && managed_in_then.count(change.root)) common.push_back(change);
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
    auto trips = transform_utils::EvalConstTripCount(stmt);
    CheckLoop(stmt, trips);
  }

  void VisitStmt_(const WhileStmtPtr& stmt) override { CheckLoop(stmt, std::nullopt); }

 private:
  // Analysis budget only, not a hardware/API lane limit. Large stores remain
  // legal; preinitialized destinations retain their complete incoming proof.
  static constexpr int64_t kMaxTrackedStoreBlocks = 256;

  // A selection between distinct allocations has its own analysis key.
  // Its MemRef is provisional and cannot prove writes to either source.
  std::map<const Var*, const Var*> selection_roots_;
  std::set<const Var*> caller_managed_;
  std::vector<const Var*> caller_managed_journal_;
  std::map<const Var*, const Var*> view_aliases_;

  [[nodiscard]] bool IsCallerManaged(const Var* root) const { return caller_managed_.count(root) != 0; }

  [[nodiscard]] const Var* ViewIdentity(const ExprPtr& value) const {
    if (auto field = ProjectField(value)) return ViewIdentity(field);
    auto var = AsVarLike(value);
    auto it = view_aliases_.find(var.get());
    return it == view_aliases_.end() ? var.get() : it->second;
  }

  [[nodiscard]] static bool ViewContains(const TileTypePtr& outer_tile, const TileTypePtr& inner_tile) {
    if (outer_tile && outer_tile == inner_tile) return true;
    auto outer_origin = TileByteOrigin(outer_tile, /*logical=*/true);
    auto inner_origin = TileByteOrigin(inner_tile, /*logical=*/true);
    auto inner_bytes = DenseTileBytes(inner_tile);
    return outer_origin && inner_origin && *inner_origin >= *outer_origin && inner_bytes > 0 &&
           inner_bytes <= DenseTileBytes(outer_tile) - (*inner_origin - *outer_origin);
  }

  void MarkCallerManaged(const Var* root) {
    if (root && caller_managed_.insert(root).second) caller_managed_journal_.push_back(root);
  }

  void MarkViewManaged(const ExprPtr& view) {
    auto tile = As<TileType>(view->GetType());
    auto root = Root(view);
    auto origin = TileByteOrigin(tile, SelectionRoot(view) != nullptr);
    const auto bytes = DenseTileBytes(tile);
    if (root && origin && bytes > 0 && bytes <= std::numeric_limits<int64_t>::max() - *origin) {
      Add(root, *origin, *origin + bytes);
    } else {
      MarkCallerManaged(ViewIdentity(view));
    }
  }

  std::vector<const Var*> RollbackCallerManaged(size_t checkpoint) {
    auto begin = std::next(caller_managed_journal_.begin(), static_cast<std::ptrdiff_t>(checkpoint));
    std::vector<const Var*> removed(begin, caller_managed_journal_.end());
    for (const auto* root : removed) caller_managed_.erase(root);
    caller_managed_journal_.erase(begin, caller_managed_journal_.end());
    return removed;
  }

  [[nodiscard]] bool TracksWrites(const ExprPtr& expr, const Var* root) const {
    return root && (SelectionRoot(expr) || roots_.roots.count(root) || roots_.sources.count(root));
  }

  struct YieldRegion {
    const Var* root = nullptr;
    std::optional<int64_t> origin;
    int64_t prefix = 0;
    bool caller_managed = false;
    TileTypePtr tile;
    std::vector<YieldRegion> fields;
  };

  std::set<const Var*> visited_;
  std::map<const Var*, std::vector<ExprPtr>> tuple_fields_;
  std::vector<VarPtr> field_keys_;
  static constexpr size_t kMaxValueLookups = 64;

  [[nodiscard]] const Var* SelectionRoot(const ExprPtr& expr) const {
    if (auto var = AsVarLike(expr)) {
      auto found = selection_roots_.find(var.get());
      if (found != selection_roots_.end()) return found->second;
    }
    if (auto field = ProjectField(expr)) return Root(field);
    return nullptr;
  }

  [[nodiscard]] const Var* Root(const ExprPtr& expr) const {
    if (auto root = SelectionRoot(expr)) return root;
    auto tile = As<TileType>(expr->GetType());
    return tile && tile->memref_ ? (*tile->memref_)->base_.get() : nullptr;
  }

  [[nodiscard]] const std::vector<ExprPtr>* TupleFields(const ExprPtr& value) const {
    if (auto tuple = As<MakeTuple>(value)) return &tuple->elements_;
    auto found = tuple_fields_.find(AsVarLike(value).get());
    if (found != tuple_fields_.end()) return &found->second;
    if (auto field = ProjectField(value)) return TupleFields(field);
    return nullptr;
  }

  [[nodiscard]] ExprPtr ProjectField(const ExprPtr& value) const {
    auto item = As<TupleGetItemExpr>(value);
    if (!item) return nullptr;
    auto fields = TupleFields(item->tuple_);
    const auto index = static_cast<size_t>(item->index_);
    return fields && index < fields->size() ? (*fields)[index] : nullptr;
  }

  void BindSelectionAlias(const VarPtr& result, const ExprPtr& source) {
    if (auto root = SelectionRoot(source)) selection_roots_[result.get()] = root;
    if (auto fields = TupleFields(source)) {
      tuple_fields_[result.get()] = *fields;
    }
  }

  template <typename LoopPtr>
  void CheckLoop(const LoopPtr& stmt, std::optional<int64_t> trips) {
    const auto checkpoint = journal_.size();
    const auto managed_checkpoint = caller_managed_journal_.size();
    std::vector<bool> rebound(stmt->return_vars_.size());
    std::map<const Var*, YieldRegion> seeds;
    for (const auto& carry : stmt->iter_args_) seeds.emplace(carry.get(), ReadRegion(carry->initValue_));
    auto headers = seeds;
    // Each sweep performs a bounded query per carry. Cap the sweeps independently
    // of both the carry count and trip count, discarding unproved facts at the cap.
    constexpr auto max_sweeps = static_cast<int64_t>(kMaxValueLookups);
    const auto iterations =
        std::min(trips ? std::max(int64_t{0}, *trips - 1) : max_sweeps + 1, max_sweeps + 1);
    for (int64_t step = 0; step < iterations; ++step) {
      std::map<const Var*, YieldRegion> next;
      bool stable = true;
      for (size_t i = 0; i < rebound.size(); ++i) {
        const auto& carry = stmt->iter_args_[i];
        const auto& backedge = stmt->body_->yield_values_[i];
        size_t budget = kMaxValueLookups;
        auto incoming = step < max_sweeps ? ReadIncoming(backedge, budget, headers) : YieldRegion{};
        const auto* target = roots_.StorageSource(backedge);
        if (target && step < max_sweeps) {
          ApplyBodyStores(stmt->body_->stmts_, target, incoming, budget);
        }
        auto header = Meet(seeds.at(carry.get()), incoming);
        stable = stable && SameCoverage(header, headers.at(carry.get()));
        next.emplace(carry.get(), std::move(header));
      }
      headers = std::move(next);
      if (stable) break;
    }
    for (size_t i = 0; i < rebound.size(); ++i) {
      const auto& carry = stmt->iter_args_[i];
      const auto& backedge = stmt->body_->yield_values_[i];
      if (trips == 0 || roots_.StorageSource(backedge) == carry.get()) {
        BindSelectionAlias(carry, carry->initValue_);
        BindSelectionAlias(stmt->return_vars_[i], carry);
      } else {
        rebound[i] = true;
        BindRegion(carry, headers.at(carry.get()), /*reuse_root=*/false);
      }
    }
    if (trips == 0) return;
    IRVisitor::VisitStmt_(stmt);
    auto exits = ReadYields(stmt->body_);
    if (!trips) {
      Undo(checkpoint);
      RollbackCallerManaged(managed_checkpoint);
    }
    for (size_t i = 0; i < rebound.size(); ++i) {
      const auto& result = stmt->return_vars_[i];
      visited_.insert(result.get());
      if (!rebound[i]) continue;
      if (!trips) exits[i] = Meet(ReadRegion(stmt->iter_args_[i]->initValue_), exits[i]);
      BindRegion(result, exits[i], /*reuse_root=*/false);
    }
  }

  [[nodiscard]] YieldRegion ReadIncoming(const ExprPtr& value, size_t& budget,
                                         std::map<const Var*, YieldRegion>& carries) const {
    if (!value || budget == 0) return {};
    --budget;
    if (auto field = ProjectField(value)) return ReadIncoming(field, budget, carries);
    if (auto fields = TupleFields(value)) {
      YieldRegion region;
      for (const auto& field : *fields) {
        if (budget == 0) break;
        region.fields.push_back(ReadIncoming(field, budget, carries));
      }
      return region;
    }
    auto var = AsVarLike(value);
    if (!var) return {};
    if (auto carry = carries.find(var.get()); carry != carries.end()) {
      return carry->second;
    }
    if (visited_.count(var.get()) || SelectionRoot(value)) return ReadRegion(value);
    if (auto branch = roots_.branches.find(var.get()); branch != roots_.branches.end()) {
      const auto& [left_value, right_value, stmt] = branch->second;
      auto read_arm = [&](const ExprPtr& source, const ControlFlowBodyPtr& arm) {
        auto incoming = ReadIncoming(source, budget, carries);
        if (auto target = roots_.StorageSource(source)) {
          ApplyBodyStores(arm->stmts_, target, incoming, budget);
        }
        return incoming;
      };
      if (auto condition = As<ConstBool>(stmt->condition_)) {
        return read_arm(left_value, condition->value_ ? stmt->then_body_ : stmt->else_body_);
      }
      auto left = read_arm(left_value, stmt->then_body_);
      auto right = read_arm(right_value, stmt->else_body_);
      auto joined = Meet(left, right);
      if (auto tile = As<TileType>(value->GetType())) {
        joined.tile = tile;
        joined.origin = TileByteOrigin(tile, /*logical=*/true);
      }
      return joined;
    }
    if (auto loop = roots_.loop_results.find(var.get()); loop != roots_.loop_results.end()) {
      const auto& [inputs, index] = loop->second;
      return ReadLoopExit(*inputs, index, budget, carries);
    }
    auto def = roots_.definitions.find(var.get());
    if (def == roots_.definitions.end()) {
      // Parameters and earlier allocations can have recorded interval facts.
      // An unbound iter arg has only a provisional MemRef.
      return As<IterArg>(value) ? YieldRegion{} : ReadRegion(value);
    }
    if (AsVarLike(def->second) || As<MakeTuple>(def->second)) {
      return ReadIncoming(def->second, budget, carries);
    }
    if (auto item = As<TupleGetItemExpr>(def->second)) {
      auto tuple = ReadIncoming(item->tuple_, budget, carries);
      auto index = static_cast<size_t>(item->index_);
      return index < tuple.fields.size() ? std::move(tuple.fields[index]) : YieldRegion{};
    }
    auto call = As<Call>(def->second);
    if (auto bound = roots_.bound_calls.find(call.get()); bound != roots_.bound_calls.end()) {
      auto returned = VFReturnedArguments(ResolveVFCall(call, program_), call);
      YieldRegion region;
      for (const auto& argument : returned) {
        if (budget == 0) break;
        region.fields.push_back(ReadVFIncoming(bound->second, argument, budget, carries));
      }
      if (As<TupleType>(value->GetType())) return region;
      return region.fields.size() == 1 ? std::move(region.fields.front()) : YieldRegion{};
    }
    auto tile = As<TileType>(value->GetType());
    if (!call || !tile) return {};
    if (IsOp(call, "reg.store")) {
      auto incoming = ReadIncoming(call->args_[0], budget, carries);
      AddIncomingStore(call, incoming);
      return incoming;
    }
    if (IsOp(call, "tile.move")) {
      const auto& source = call->args_[0];
      const auto bytes = DenseMoveBytes(As<TileType>(source->GetType()), tile);
      auto incoming = ReadIncoming(source, budget, carries);
      return {nullptr,
              TileByteOrigin(tile, /*logical=*/true),
              std::min(incoming.prefix, bytes),
              incoming.caller_managed || bytes <= 0,
              tile,
              {}};
    }
    if (IsOp(call, "tile.create") || IsOp(call, "tile.alloc")) {
      return {nullptr, TileByteOrigin(tile, /*logical=*/true), 0, false, tile, {}};
    }
    if (IsOp(call, "tile.full") || IsOp(call, "tile.load")) {
      return {nullptr,
              TileByteOrigin(tile, /*logical=*/true),
              std::min(InitializedTilePrefix(tile), DenseTileBytes(tile)),
              HasDynamicExtents(tile),
              tile,
              {}};
    }
    if (auto source = op_predicates::GetBufferAliasSource(call)) {
      auto incoming = ReadIncoming(source, budget, carries);
      auto origin = TileByteOrigin(tile, /*logical=*/true);
      if (incoming.origin && origin && *origin >= *incoming.origin) {
        const auto shift = *origin - *incoming.origin;
        incoming.prefix = std::max(int64_t{0}, incoming.prefix - shift);
        if (incoming.root) {
          const auto extent = std::max(int64_t{0}, DenseTileBytes(incoming.tile) - shift);
          incoming.prefix =
              std::max(incoming.prefix, std::min(extent, InitializedPrefix(incoming.root, *origin, tile)));
        }
        incoming.prefix = std::min(incoming.prefix, DenseTileBytes(tile));
      } else {
        incoming.prefix = 0;
        incoming.root = nullptr;
      }
      incoming.tile = tile;
      incoming.origin = origin;
      return incoming;
    }
    // Match VisitStmt_ for Tile producers with no modeled write effect.
    return {nullptr, TileByteOrigin(tile, /*logical=*/true), 0, true, tile, {}};
  }

  [[nodiscard]] YieldRegion ReadLoopExit(const RegisterRoots::LoopInputs& inputs, size_t index,
                                         size_t& budget, std::map<const Var*, YieldRegion>& carries) const {
    if (inputs.trips == 0) return ReadIncoming(inputs.carries[index]->initValue_, budget, carries);
    if (inputs.carries.size() > budget) return {};
    std::vector<YieldRegion> seeds;
    for (const auto& carry : inputs.carries) {
      if (carries.count(carry.get())) return {};
      seeds.push_back(ReadIncoming(carry->initValue_, budget, carries));
    }
    for (size_t i = 0; i < seeds.size(); ++i) carries.emplace(inputs.carries[i].get(), seeds[i]);
    YieldRegion result;
    for (int64_t iteration = 0; inputs.carries.size() <= budget; ++iteration) {
      std::vector<YieldRegion> next;
      bool stable = true;
      for (size_t i = 0; i < seeds.size(); ++i) {
        const auto& backedge = inputs.body->yield_values_[i];
        auto exit = ReadIncoming(backedge, budget, carries);
        if (auto target = roots_.StorageSource(backedge)) {
          ApplyBodyStores(inputs.body->stmts_, target, exit, budget);
        }
        if (!inputs.trips) exit = Meet(seeds[i], exit);
        stable = stable && SameCoverage(carries.at(inputs.carries[i].get()), exit);
        next.push_back(std::move(exit));
      }
      if (stable || (inputs.trips && iteration + 1 == *inputs.trips)) {
        result = std::move(next[index]);
        break;
      }
      for (size_t i = 0; i < next.size(); ++i) carries.at(inputs.carries[i].get()) = std::move(next[i]);
    }
    for (const auto& carry : inputs.carries) carries.erase(carry.get());
    return result;
  }

  struct StoreMask {
    int64_t active;
    int64_t group = 0;
  };

  [[nodiscard]] std::vector<StoreMask> StoreMasks(const ExprPtr& mask, int64_t lanes) const {
    size_t budget = kMaxValueLookups;
    std::map<int64_t, int64_t> active_by_group;
    std::set<const Expr*> visited;
    if (!CollectStoreMasks(mask, lanes, budget, visited, active_by_group)) return {};
    std::vector<StoreMask> patterns;
    if (active_by_group[0] == lanes) return {{lanes}};
    for (const auto& [group, active] : active_by_group) {
      if (active > 0) patterns.push_back({active, group});
    }
    return patterns;
  }

  bool CollectStoreMasks(const ExprPtr& mask, int64_t lanes, size_t& budget, std::set<const Expr*>& visited,
                         std::map<int64_t, int64_t>& active_by_group) const {
    if (!visited.insert(mask.get()).second) return true;
    if (budget == 0) return false;
    --budget;
    if (auto field = ProjectField(mask)) {
      return CollectStoreMasks(field, lanes, budget, visited, active_by_group);
    }
    if (auto item = As<TupleGetItemExpr>(mask)) {
      auto tuple = item->tuple_;
      while (auto var = AsVarLike(tuple)) {
        if (budget == 0) return false;
        --budget;
        auto definition = roots_.definitions.find(var.get());
        if (definition == roots_.definitions.end()) break;
        tuple = definition->second;
      }
      if (auto fields = As<MakeTuple>(tuple)) {
        return CollectStoreMasks(fields->elements_.at(static_cast<size_t>(item->index_)), lanes, budget,
                                 visited, active_by_group);
      }
    }
    if (auto var = AsVarLike(mask)) {
      auto branch = roots_.branches.find(var.get());
      auto loop = roots_.mask_loops.find(var.get());
      if (branch != roots_.branches.end()) {
        return CollectStoreMasks(branch->second.left, lanes, budget, visited, active_by_group) &&
               CollectStoreMasks(branch->second.right, lanes, budget, visited, active_by_group);
      }
      if (loop != roots_.mask_loops.end()) {
        const auto& inputs = loop->second;
        return CollectStoreMasks(inputs.first, lanes, budget, visited, active_by_group) &&
               CollectStoreMasks(inputs.second, lanes, budget, visited, active_by_group);
      }
      auto definition = roots_.definitions.find(var.get());
      if (definition != roots_.definitions.end()) {
        return CollectStoreMasks(definition->second, lanes, budget, visited, active_by_group);
      }
    }
    auto call = As<Call>(mask);
    if (IsOp(call, "reg.active_mask") || IsOp(call, "reg.create_group_mask")) {
      if (auto active = As<ConstInt>(call->args_[0])) {
        auto group = IsOp(call, "reg.active_mask") ? 0 : GetKwargOr<int>(call->kwargs_, "group_size", 1);
        if (group == active->value_ && group > 0) {
          active_by_group[0] = lanes;
        } else {
          auto& largest = active_by_group[group];
          largest = std::max(largest, active->value_);
        }
        return true;
      }
    }
    active_by_group[0] = lanes;
    return true;
  }

  void AddIncomingStore(const CallPtr& call, YieldRegion& incoming) const {
    const auto tile = As<TileType>(call->args_[0]->GetType());
    auto effect = GetRegMemoryEffect(call);
    if (!effect.begin || !effect.end) {
      if (!incoming.tile || ViewContains(tile, incoming.tile)) incoming.caller_managed = true;
      return;
    }
    const auto origin = incoming.origin ? incoming.origin : TileByteOrigin(tile, /*logical=*/true);
    const auto bytes = static_cast<int64_t>(tile->dtype_.GetByte());
    if (!origin || bytes <= 0 || *effect.end > std::numeric_limits<int64_t>::max() / bytes ||
        GetKwargOr<int>(call->kwargs_, "block_stride", 1) != 1) {
      return;
    }
    const auto begin = *effect.begin * bytes;
    if (begin - *origin > incoming.prefix) return;
    const auto patterns = StoreMasks(effect.mask, As<RegType>(call->args_[2]->GetType())->GetShape());
    for (const auto& mask : patterns) {
      auto active = mask.active;
      if (mask.group) {
        const auto contiguous = incoming.prefix - (begin - *origin);
        active += contiguous / bytes / mask.group * mask.group;
      }
      const auto end = (*effect.begin + std::min(active, *effect.end - *effect.begin)) * bytes;
      const auto extent = DenseTileBytes(incoming.tile ? incoming.tile : tile);
      incoming.prefix = std::min(extent, std::max(incoming.prefix, end - *origin));
    }
    incoming.origin = origin;
    if (!incoming.tile) incoming.tile = tile;
  }

  void ApplyBodyStores(const StmtPtr& stmt, const Var* target, YieldRegion& incoming, size_t& budget) const {
    if (budget == 0) return;
    --budget;
    if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        if (budget == 0) break;
        ApplyBodyStores(child, target, incoming, budget);
      }
    } else if (auto scope = As<RegScopeStmt>(stmt)) {
      ApplyBodyStores(scope->body_, target, incoming, budget);
    } else if (auto branch = As<IfStmt>(stmt)) {
      if (auto condition = As<ConstBool>(branch->condition_)) {
        const auto& arm = condition->value_ ? branch->then_body_ : branch->else_body_;
        ApplyBodyStores(arm->stmts_, target, incoming, budget);
        return;
      }
      auto left = incoming;
      auto right = incoming;
      ApplyBodyStores(branch->then_body_->stmts_, target, left, budget);
      ApplyBodyStores(branch->else_body_->stmts_, target, right, budget);
      incoming.prefix = CommonPrefix(left, right);
      incoming.caller_managed = left.caller_managed && right.caller_managed;
    } else if (auto loop = As<ForStmt>(stmt)) {
      if (transform_utils::EvalConstTripCount(loop).value_or(0) > 0) {
        ApplyBodyStores(loop->body_->stmts_, target, incoming, budget);
      }
    } else {
      CallPtr store;
      if (auto assign = As<AssignStmt>(stmt)) store = As<Call>(assign->value_);
      if (auto eval = As<EvalStmt>(stmt)) store = As<Call>(eval->expr_);
      if (IsOp(store, "reg.store") || IsOp(store, "tile.mark_remote_written")) {
        auto destination = AsVarLike(store->args_[0]);
        if (destination && roots_.StorageOwner(destination.get()) == roots_.StorageOwner(target) &&
            (incoming.origin || roots_.StorageSource(destination) == target)) {
          if (IsOp(store, "reg.store")) {
            AddIncomingStore(store, incoming);
          } else {
            auto tile = As<TileType>(destination->GetType());
            auto origin = TileByteOrigin(tile, /*logical=*/true);
            if (!origin || HasDynamicExtents(tile)) {
              if (ViewContains(tile, incoming.tile)) incoming.caller_managed = true;
            } else if (incoming.origin && *origin - *incoming.origin <= incoming.prefix) {
              const auto prefix = InitializedTilePrefix(tile);
              if (prefix <= std::numeric_limits<int64_t>::max() - *origin) {
                auto end = *origin + prefix - *incoming.origin;
                incoming.prefix = std::min(DenseTileBytes(incoming.tile), std::max(incoming.prefix, end));
              }
            }
          }
        }
      }
    }
  }

  [[nodiscard]] static bool SameCoverage(const YieldRegion& left, const YieldRegion& right) {
    return left.root == right.root && left.origin == right.origin && left.prefix == right.prefix &&
           left.tile == right.tile && left.caller_managed == right.caller_managed &&
           left.fields.size() == right.fields.size() &&
           std::equal(left.fields.begin(), left.fields.end(), right.fields.begin(), SameCoverage);
  }

  [[nodiscard]] YieldRegion ReadVFIncoming(const RegisterRoots::BoundVF& vf, const ExprPtr& argument,
                                           size_t& budget, std::map<const Var*, YieldRegion>& carries) const {
    auto incoming = ReadIncoming(argument, budget, carries);
    for (const auto& [parameter, original] : vf.borrowed) {
      if (budget == 0) break;
      --budget;
      if (original == argument) ApplyBodyStores(vf.region->body_, parameter.get(), incoming, budget);
    }
    return incoming;
  }

  [[nodiscard]] static int64_t DenseMoveBytes(const TileTypePtr& source, const TileTypePtr& dest) {
    if (!source || !dest || source->dtype_ != dest->dtype_ || HasDynamicExtents(source) ||
        HasDynamicExtents(dest)) {
      return 0;
    }
    const auto bytes = DenseTileBytes(dest);
    return DenseTileBytes(source) == bytes && InitializedTilePrefix(source) == bytes &&
                   InitializedTilePrefix(dest) == bytes
               ? bytes
               : 0;
  }

  void CopyInitialization(const ExprPtr& source, const VarPtr& result) {
    auto dst_root = Root(result);
    if (!TracksWrites(result, dst_root)) return;
    auto src_root = Root(source);
    auto src_tile = As<TileType>(source->GetType());
    auto dst_tile = As<TileType>(result->GetType());
    auto src_origin = TileByteOrigin(src_tile, SelectionRoot(source) != nullptr);
    auto dst_origin = TileByteOrigin(dst_tile);
    const auto bytes = DenseMoveBytes(src_tile, dst_tile);
    // A dense move with equal dtype preserves positions relative to the Tile origin.
    if (!src_root || !src_origin || !dst_origin || IsCallerManaged(src_root) ||
        IsCallerManaged(ViewIdentity(source)) || bytes <= 0 ||
        bytes > std::numeric_limits<int64_t>::max() - std::max(*src_origin, *dst_origin)) {
      MarkViewManaged(result);
      return;
    }
    if (src_root == dst_root && src_origin == dst_origin) return;
    auto state = initialized_.find(src_root);
    if (state == initialized_.end()) return;
    const auto src_end = *src_origin + bytes;
    const auto& intervals = state->second;
    auto it = intervals.upper_bound(*src_origin);
    if (it != intervals.begin()) --it;
    // Bound range translation as with strided register stores.
    std::vector<std::pair<int64_t, int64_t>> copied;
    for (; it != intervals.end() && it->first < src_end; ++it) {
      const auto begin = std::max(it->first, *src_origin);
      const auto end = std::min(it->second, src_end);
      if (begin >= end) continue;
      if (copied.size() >= kMaxTrackedStoreBlocks) break;
      copied.emplace_back(begin, end);
    }
    for (const auto& [begin, end] : copied) {
      Add(dst_root, *dst_origin + (begin - *src_origin), *dst_origin + (end - *src_origin));
    }
  }

  [[nodiscard]] std::vector<YieldRegion> ReadYields(const ControlFlowBodyPtr& body) const {
    std::vector<YieldRegion> regions;
    regions.reserve(body->yield_values_.size());
    for (const auto& value : body->yield_values_) regions.push_back(ReadRegion(value));
    return regions;
  }

  [[nodiscard]] YieldRegion ReadRegion(const ExprPtr& value) const {
    if (!value) return {};
    if (auto fields = TupleFields(value)) {
      YieldRegion region;
      for (const auto& field : *fields) region.fields.push_back(ReadRegion(field));
      return region;
    }
    auto tile = As<TileType>(value->GetType());
    auto root = Root(value);
    auto origin = TileByteOrigin(tile, SelectionRoot(value) != nullptr);
    YieldRegion region{root,
                       origin,
                       0,
                       !root || !origin || IsCallerManaged(root) || IsCallerManaged(ViewIdentity(value)) ||
                           (!SelectionRoot(value) && HasDynamicExtents(tile)),
                       tile,
                       {}};
    if (root && origin) region.prefix = InitializedPrefix(root, *origin, tile);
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

  [[nodiscard]] static YieldRegion Meet(const YieldRegion& left, const YieldRegion& right) {
    YieldRegion result;
    result.prefix = CommonPrefix(left, right);
    result.caller_managed = left.caller_managed && right.caller_managed;
    if (left.root == right.root && left.origin == right.origin &&
        left.caller_managed == right.caller_managed) {
      result.root = left.root;
      result.origin = left.origin;
    }
    if (left.tile == right.tile) result.tile = left.tile;
    const YieldRegion unknown;
    auto count = std::max(left.fields.size(), right.fields.size());
    result.fields.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      result.fields.push_back(Meet(i < left.fields.size() ? left.fields[i] : unknown,
                                   i < right.fields.size() ? right.fields[i] : unknown));
    }
    return result;
  }

  void BindRegion(const VarPtr& result, const YieldRegion& region, bool reuse_root) {
    if (auto tuple = As<TupleType>(result->GetType())) {
      std::vector<ExprPtr> fields;
      fields.reserve(tuple->types_.size());
      const YieldRegion unknown;
      for (size_t i = 0; i < tuple->types_.size(); ++i) {
        const auto& incoming = i < region.fields.size() ? region.fields[i] : unknown;
        auto type = incoming.tile ? TypePtr(incoming.tile) : tuple->types_[i];
        auto field = std::make_shared<Var>(result->name_hint_, type, result->span_);
        BindRegion(field, incoming, reuse_root);
        fields.push_back(field);
        field_keys_.push_back(std::move(field));
      }
      tuple_fields_[result.get()] = std::move(fields);
      return;
    }
    auto tile = As<TileType>(result->GetType());
    if (!tile) return;
    auto origin = TileByteOrigin(tile, /*logical=*/true);
    if (reuse_root && region.root && origin && origin == region.origin &&
        (!region.caller_managed || IsCallerManaged(region.root))) {
      if (!tile->memref_ || region.root != (*tile->memref_)->base_.get()) {
        selection_roots_[result.get()] = region.root;
      }
      return;
    }
    selection_roots_[result.get()] = result.get();
    const auto bytes = DenseTileBytes(tile);
    if (region.caller_managed || !origin) MarkCallerManaged(result.get());
    if (origin && bytes > 0) {
      const auto prefix = std::min(region.prefix, bytes);
      if (prefix <= std::numeric_limits<int64_t>::max() - *origin) {
        Add(result.get(), *origin, *origin + prefix);
      }
    }
  }

  void MergeYields(const IfStmtPtr& stmt, const std::vector<YieldRegion>& then_exits,
                   const std::vector<YieldRegion>& else_exits) {
    for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
      const auto& result = stmt->return_vars_[i];
      visited_.insert(result.get());
      BindRegion(result, Meet(then_exits[i], else_exits[i]), /*reuse_root=*/true);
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
