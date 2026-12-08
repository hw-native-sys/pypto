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

// Disjoint initialized byte intervals, with an undo journal for conditional
// execution. Each insertion/deletion costs O(log N); the journal visits only
// changed intervals instead of copying the whole function's state per branch.
// An exhaustive conditional retains only facts proved on both paths; a
// possibly-empty loop establishes no new definite initialization.
class InitializationChecker : public IRVisitor {
 public:
  explicit InitializationChecker(ProgramPtr program) : program_(std::move(program)) {}

  void Initialize(const ExprPtr& value) {
    auto tile = As<TileType>(value->GetType());
    auto root = Root(value);
    auto origin = TileByteOrigin(tile, /*logical=*/true);
    if (!root || !origin) return;
    if (HasDynamicExtents(tile)) {
      CoverView(value);
      return;
    }
    if (const auto bytes = InitializedTilePrefix(tile);
        bytes <= std::numeric_limits<int64_t>::max() - *origin) {
      Add(root, *origin, *origin + bytes);
    }
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    if (auto tuple = As<MakeTuple>(stmt->value_)) {
      tuples_[stmt->var_.get()] = TupleFields(tuple);
      return;
    }
    if (auto item = As<TupleGetItemExpr>(stmt->value_)) {
      auto fields = TupleFields(item->tuple_);
      const auto index = static_cast<size_t>(item->index_);
      if (fields && index < fields->size()) {
        BindAlias(stmt->var_, (*fields)[index]);
      } else if (As<TileType>(stmt->var_->GetType())) {
        aliases_[stmt->var_.get()] = fields ? stmt->var_.get() : nullptr;
      } else if (fields && As<TupleType>(stmt->var_->GetType())) {
        tuples_[stmt->var_.get()] = std::make_shared<const std::vector<ExprPtr>>();
      }
      return;
    }
    if (auto source = op_predicates::GetBufferAliasSource(stmt->value_)) {
      BindAlias(stmt->var_, source);
      const auto view_call = As<Call>(stmt->value_);
      const bool source_dynamic = HasDynamicExtents(As<TileType>(source->GetType()));
      if (view_call && op_predicates::IsBufferAliasingViewOp(view_call->op_->name_) &&
          IsSelected(Root(source)) &&
          (source_dynamic || HasDynamicExtents(As<TileType>(stmt->var_->GetType())))) {
        const auto coverage = source_dynamic ? YieldCoverage{} : ReadCoverage(stmt->var_);
        aliases_[stmt->var_.get()] = stmt->var_.get();
        if (coverage.ranges) AddCoverage(stmt->var_, *coverage.ranges);
      }
      return;
    }
    auto call = As<Call>(stmt->value_);
    if (!call) return;
    if (auto helper = ResolveVFCall(call, program_)) {
      auto returned = VFReturnedArguments(helper, call);
      if (As<TileType>(stmt->var_->GetType())) {
        if (returned.size() == 1) BindAlias(stmt->var_, returned.front());
      } else if (As<TupleType>(stmt->var_->GetType())) {
        tuples_[stmt->var_.get()] = std::make_shared<const std::vector<ExprPtr>>(std::move(returned));
      }
      return;
    }
    if (IsOp(call, "reg.full_mask")) {
      masks_[stmt->var_.get()] = {{0, As<RegType>(stmt->var_->GetType())->GetShape()}};
    } else if (IsOp(call, "reg.active_mask") || IsOp(call, "reg.create_group_mask")) {
      if (auto active = As<ConstInt>(call->args_[0])) {
        const auto group =
            IsOp(call, "reg.active_mask") ? 0 : GetKwargOr<int>(call->kwargs_, "group_size", 1);
        masks_[stmt->var_.get()] = {{group, active->value_}};
      }
    } else if (IsOp(call, "tile.move")) {
      CopyMove(stmt->var_, call->args_[0]);
    } else if (!IsOp(call, "tile.create") && !IsOp(call, "tile.alloc") &&
               !op_predicates::IsMxScaleGather(call)) {
      Initialize(stmt->var_);
    }
  }

  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "tile.mark_remote_written")) {
      const auto& view = call->args_[0];
      if (IsSelected(Root(view)) || !HasDynamicExtents(As<TileType>(view->GetType()))) {
        Initialize(view);
      }
      return;
    }
    if (auto helper = ResolveVFCall(call, program_)) {
      std::vector<std::pair<VarPtr, ExprPtr>> borrowed;
      bound_regions_.push_back(BindVFRegion(helper, call, &borrowed));
      for (const auto& [parameter, argument] : borrowed) {
        BindAlias(parameter, argument);
        bound_parameters_.push_back(parameter);
      }
      VisitStmt(bound_regions_.back());
      return;
    }
    if (IsOp(call, "reg.load") || IsOp(call, "reg.store") || IsOp(call, "reg.gather") ||
        IsOp(call, "reg.scatter") || IsOp(call, "reg.squeeze_store_step") ||
        IsOp(call, "reg.squeeze_store_flush")) {
      CheckAccess(call);
    }
    IRVisitor::VisitExpr_(call);
  }

  void VisitStmt_(const IfStmtPtr& stmt) override {
    VisitExpr(stmt->condition_);
    if (auto condition = As<ConstBool>(stmt->condition_)) {
      const auto& body = condition->value_ ? stmt->then_body_ : stmt->else_body_;
      VisitControlFlowBody(body);
      for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
        const auto& result = stmt->return_vars_[i];
        const auto& value = body->yield_values_[i];
        BindAlias(result, value);
        if (As<TileType>(result->GetType())) {
          auto coverage = ReadCoverage(value);
          BindYield(result, coverage, coverage);
        }
      }
      return;
    }
    const auto checkpoint = journal_.size();
    VisitControlFlowBody(stmt->then_body_);
    auto then_yields = ReadYields(stmt->then_body_);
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
    Undo(checkpoint);
    if (stmt->HasElse()) {
      VisitControlFlowBody(stmt->else_body_);
      auto else_yields = ReadYields(stmt->else_body_);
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
      Undo(checkpoint);
      for (const auto& change : common) Add(change.root, change.begin, change.end);
      for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
        BindYield(stmt->return_vars_[i], then_yields[i], else_yields[i]);
      }
    }
  }
  void VisitStmt_(const ForStmtPtr& stmt) override {
    auto trips = transform_utils::EvalConstTripCount(stmt);
    BindLoop(stmt->iter_args_, stmt->return_vars_, stmt->body_, trips);
    if (trips == 0) return;
    auto checkpoint = journal_.size();
    IRVisitor::VisitStmt_(stmt);
    if (trips == 1) {
      for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
        const auto& value = stmt->body_->yield_values_[i];
        BindAlias(stmt->return_vars_[i], value);
        auto coverage = ReadCoverage(value);
        BindYield(stmt->return_vars_[i], coverage, coverage);
      }
    }
    if (!trips) Undo(checkpoint);
  }

  void VisitStmt_(const WhileStmtPtr& stmt) override {
    BindLoop(stmt->iter_args_, stmt->return_vars_, stmt->body_, std::nullopt);
    auto checkpoint = journal_.size();
    IRVisitor::VisitStmt_(stmt);
    Undo(checkpoint);
  }

 private:
  // Analysis budget only, not a hardware/API lane limit. Large stores remain
  // legal; preinitialized destinations retain their complete incoming proof.
  static constexpr int64_t kMaxTrackedStoreBlocks = 256;
  static constexpr size_t kMaxMaskPatterns = 64;
  static constexpr size_t kMaxYieldFields = 256;

  struct Change {
    const Var* root;
    int64_t begin, end;
    // Undo erases inserted intervals and restores deleted intervals.
    bool inserted;
  };
  ProgramPtr program_;
  std::vector<RegScopeStmtPtr> bound_regions_;
  std::vector<VarPtr> bound_parameters_;
  // Synthetic if results have their own storage key. A null key denotes
  // a value whose storage identity could not be established statically.
  std::map<const Var*, const Var*> aliases_;
  std::map<const Var*, std::shared_ptr<const std::vector<ExprPtr>>> tuples_;
  // Definite initialization, shared by all Tile aliases of a MemRef base.
  std::map<const Var*, Intervals> initialized_;
  // Static prefix and group masks. SSA identities keep arm-local facts scoped.
  using MaskPatterns = std::map<int64_t, int64_t>;
  std::map<const Var*, MaskPatterns> masks_;
  // Reversible interval edits; checkpoints avoid copying the entire state.
  std::vector<Change> journal_;

  [[nodiscard]] const Var* Root(const ExprPtr& value) const {
    if (auto it = aliases_.find(AsVarLike(value).get()); it != aliases_.end()) {
      return it->second;
    }
    auto tile = As<TileType>(value->GetType());
    return tile && tile->memref_ ? (*tile->memref_)->base_.get() : nullptr;
  }

  [[nodiscard]] bool IsSelected(const Var* root) const {
    auto it = aliases_.find(root);
    return it != aliases_.end() && it->second == root;
  }

  void BindAlias(const VarPtr& result, const ExprPtr& source) {
    if (As<TileType>(result->GetType())) aliases_[result.get()] = Root(source);
    if (auto fields = TupleFields(source)) tuples_[result.get()] = std::move(fields);
    if (auto it = masks_.find(AsVarLike(source).get()); it != masks_.end()) {
      masks_[result.get()] = it->second;
    }
  }

  [[nodiscard]] std::shared_ptr<const std::vector<ExprPtr>> TupleFields(const ExprPtr& value) const {
    if (auto tuple = As<MakeTuple>(value)) return {tuple, &tuple->elements_};
    auto it = tuples_.find(AsVarLike(value).get());
    return it == tuples_.end() ? nullptr : it->second;
  }

  void BindLoop(const std::vector<IterArgPtr>& carries, const std::vector<VarPtr>& results,
                const ControlFlowBodyPtr& body, std::optional<int64_t> trips) {
    for (size_t i = 0; i < carries.size(); ++i) {
      if (trips == 0 || body->yield_values_[i] == carries[i]) {
        BindAlias(carries[i], carries[i]->initValue_);
        BindAlias(results[i], carries[i]);
      } else if (trips == 1 || As<RegType>(carries[i]->GetType())) {
        BindAlias(carries[i], carries[i]->initValue_);
      } else if (As<TileType>(carries[i]->GetType())) {
        // Rebinding may select different storage on each iteration.
        aliases_[carries[i].get()] = nullptr;
        aliases_[results[i].get()] = nullptr;
      }
    }
  }

  void CoverView(const ExprPtr& value) {
    auto tile = As<TileType>(value->GetType());
    auto root = Root(value);
    auto origin = TileByteOrigin(tile, /*logical=*/true);
    const auto bytes = DenseTileBytes(tile);
    if (root && origin && bytes <= std::numeric_limits<int64_t>::max() - *origin) {
      Add(root, *origin, *origin + bytes);
    }
  }

  void CheckAccess(const CallPtr& call) {
    const auto effect = GetRegMemoryEffect(call);
    const auto* root = Root(effect.target);
    if (!root) return;
    auto tile = As<TileType>(effect.target->GetType());
    if (!effect.begin || !effect.end || (!IsSelected(root) && HasDynamicExtents(tile))) {
      // A runtime write may cover bytes only inside its destination view.
      if (effect.access != ArgEffect::Read) CoverView(effect.target);
      return;
    }
    const int64_t bytes = static_cast<int64_t>(tile->dtype_.GetByte());
    INTERNAL_CHECK_SPAN(bytes > 0, call->span_) << "Register element must occupy at least one byte";
    CHECK_SPAN(*effect.end <= std::numeric_limits<int64_t>::max() / bytes, call->span_)
        << "Register byte interval overflows";
    const auto begin = *effect.begin * bytes;
    if (effect.access == ArgEffect::Read) {
      CHECK_SPAN(Contains(root, begin, *effect.end * bytes), call->span_)
          << "reg.load reads an uninitialized interval";
      return;
    }
    const auto reg = As<RegType>(call->args_[2]->GetType());
    const auto it = masks_.find(AsVarLike(effect.mask).get());
    const int64_t stride = GetKwargOr<int>(call->kwargs_, "block_stride", 1);
    if (it == masks_.end()) {
      AddStore(root, begin, bytes, stride, reg->GetShape(), 0, reg->GetShape());
    } else {
      for (const auto& [group, active] : it->second) {
        AddStore(root, begin, bytes, stride, reg->GetShape(), group, active);
      }
    }
  }

  void AddStore(const Var* root, int64_t begin, int64_t bytes, int64_t stride, int64_t lanes, int64_t group,
                int64_t active) {
    if (active == 0) return;
    if (group == active) {
      active = lanes;
      group = 0;
    }
    if (stride == 1 && group == 0) {
      Add(root, begin, begin + active * bytes);
      return;
    }
    const int64_t block = 32 / bytes;
    if (group > 0) {
      for (int64_t lane = 0; lane < std::min(lanes, kMaxTrackedStoreBlocks * block); ++lane) {
        if (lane % group >= active) continue;
        const auto start = begin + (lane / block) * stride * 32 + (lane % block) * bytes;
        Add(root, start, start + bytes);
      }
      return;
    }
    for (int64_t lane = 0; lane < std::min(active, kMaxTrackedStoreBlocks * block); lane += block) {
      const int64_t start = begin + (lane / block) * stride * 32;
      Add(root, start, start + std::min(block, active - lane) * bytes);
    }
  }

  struct YieldCoverage {
    const Var* root = nullptr;
    std::optional<int64_t> origin;
    std::optional<Intervals> ranges;
    std::vector<YieldCoverage> fields;
    const MaskPatterns* masks = nullptr;
  };

  [[nodiscard]] YieldCoverage ReadCoverage(const ExprPtr& value) const {
    size_t budget = kMaxYieldFields;
    return ReadCoverage(value, budget);
  }

  [[nodiscard]] YieldCoverage ReadCoverage(const ExprPtr& value, size_t& budget) const {
    if (auto fields = TupleFields(value)) {
      YieldCoverage result;
      for (const auto& field : *fields) {
        if (budget == 0) break;
        --budget;
        result.fields.push_back(ReadCoverage(field, budget));
      }
      return result;
    }
    auto tile = As<TileType>(value->GetType());
    auto root = Root(value);
    auto origin = TileByteOrigin(tile, /*logical=*/true);
    const auto bytes = DenseTileBytes(tile);
    YieldCoverage result{root, origin, std::nullopt, {}, nullptr};
    if (auto it = masks_.find(AsVarLike(value).get()); it != masks_.end()) {
      result.masks = &it->second;
    }
    if (!root || !origin || (!IsSelected(root) && HasDynamicExtents(tile)) ||
        bytes > std::numeric_limits<int64_t>::max() - *origin) {
      return result;
    }
    auto state = initialized_.find(root);
    result.ranges.emplace();
    if (state == initialized_.end() || bytes <= 0) return result;
    auto it = state->second.upper_bound(*origin);
    if (it != state->second.begin()) --it;
    for (; it != state->second.end() && it->first < *origin + bytes; ++it) {
      const auto begin = std::max(it->first - *origin, int64_t{0});
      const auto end = std::min(it->second - *origin, bytes);
      if (end <= begin) continue;
      if (result.ranges->size() >= kMaxTrackedStoreBlocks) {
        break;
      }
      result.ranges->emplace(begin, end);
    }
    return result;
  }

  void CopyMove(const VarPtr& result, const ExprPtr& source) {
    auto tile = As<TileType>(result->GetType());
    auto input = As<TileType>(source->GetType());
    const auto bytes = DenseTileBytes(tile);
    if (tile->dtype_ != input->dtype_ || bytes != DenseTileBytes(input) || HasDynamicExtents(tile) ||
        HasDynamicExtents(input) || InitializedTilePrefix(tile) != bytes ||
        InitializedTilePrefix(input) != bytes) {
      CoverView(result);
      return;
    }
    auto coverage = ReadCoverage(source);
    if (coverage.ranges) {
      AddCoverage(result, *coverage.ranges);
    } else {
      CoverView(result);
    }
  }

  [[nodiscard]] std::vector<YieldCoverage> ReadYields(const ControlFlowBodyPtr& body) const {
    std::vector<YieldCoverage> yields;
    for (const auto& value : body->yield_values_) yields.push_back(ReadCoverage(value));
    return yields;
  }

  void BindYield(const VarPtr& result, const YieldCoverage& left, const YieldCoverage& right) {
    if (left.masks && right.masks) {
      auto& joined = masks_[result.get()] = *left.masks;
      for (const auto& [group, active] : *right.masks) {
        if (joined.size() >= kMaxMaskPatterns && !joined.count(group)) continue;
        joined[group] = std::max(joined[group], active);
      }
      return;
    }
    if (auto tuple = As<TupleType>(result->GetType())) {
      const auto count = std::min(left.fields.size(), right.fields.size());
      auto fields = std::make_shared<std::vector<ExprPtr>>();
      for (size_t i = 0; i < count; ++i) {
        auto field = std::make_shared<Var>(result->name_hint_, tuple->types_[i], result->span_);
        BindYield(field, left.fields[i], right.fields[i]);
        fields->push_back(std::move(field));
      }
      tuples_[result.get()] = std::move(fields);
      return;
    }
    auto tile = As<TileType>(result->GetType());
    if (!tile) return;
    auto origin = TileByteOrigin(tile, /*logical=*/true);
    if (left.root == right.root && origin == left.origin && origin == right.origin &&
        left.ranges.has_value() == right.ranges.has_value()) {
      aliases_[result.get()] = left.root;
      return;
    }
    if (!origin || (!left.ranges && !right.ranges)) {
      aliases_[result.get()] = nullptr;
      return;
    }
    aliases_[result.get()] = result.get();
    if (!left.ranges || !right.ranges) {
      AddCoverage(result, left.ranges ? *left.ranges : *right.ranges);
      return;
    }
    Intervals common;
    auto a = left.ranges->begin();
    auto b = right.ranges->begin();
    while (a != left.ranges->end() && b != right.ranges->end()) {
      const auto begin = std::max(a->first, b->first);
      const auto end = std::min(a->second, b->second);
      if (begin < end) common.emplace(begin, end);
      if (a->second <= b->second) {
        ++a;
      } else {
        ++b;
      }
    }
    AddCoverage(result, common);
  }

  void AddCoverage(const ExprPtr& value, const Intervals& ranges) {
    auto tile = As<TileType>(value->GetType());
    auto origin = TileByteOrigin(tile, /*logical=*/true);
    auto root = Root(value);
    const auto bytes = DenseTileBytes(tile);
    if (!root || !origin || bytes > std::numeric_limits<int64_t>::max() - *origin) return;
    for (const auto& [begin, end] : ranges) {
      Add(root, *origin + std::min(begin, bytes), *origin + std::min(end, bytes));
    }
  }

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
  InitializationChecker checker(program);
  // In/InOut contents come from the caller. Out parameters supply storage only
  // and must be written before a Reg load can consume their contents.
  for (size_t i = 0; i < function->params_.size(); ++i) {
    if (function->param_directions_[i] != ParamDirection::Out) checker.Initialize(function->params_[i]);
  }
  checker.VisitStmt(function->body_);
}
}  // namespace pypto::ir
