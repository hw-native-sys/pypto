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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/buffer_transpose_recipe.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/buffer_indexed_analysis.h"
#include "pypto/ir/transforms/utils/buffer_tuple_results.h"
#include "pypto/ir/transforms/utils/buffer_valid_analysis.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/multi_buffer_geometry.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/slot_index_qualification.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {
namespace {

bool HasSlotStorage(const ExprPtr& expr) {
  const auto tile = As<TileType>(expr->GetType());
  const auto memory = tile ? tile->memref_.value_or(nullptr) : nullptr;
  return memory && (memory->slot_count_ > 1 || memory->slot_index_);
}

bool HasDynamicSlot(const ExprPtr& expr) {
  const auto tile = As<TileType>(expr->GetType());
  const auto memory = tile ? tile->memref_.value_or(nullptr) : nullptr;
  return memory && memory->slot_index_ && !As<ConstInt>(*memory->slot_index_);
}

// Capability is decided before any Buffer-specific storage mutation. This is
// deliberately narrower than the explicit low-level lowering API. No exception
// is interpreted as an unsupported capability: malformed selected IR must fail.
class BufferKernelSupport : public IRVisitor {
 public:
  explicit BufferKernelSupport(const FunctionPtr& function)
      : addressed_(GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS),
        core_(function->func_type_),
        lane_returns_(cross_core_pipe::TerminalPeerLaneReturns(function)),
        return_types_(function->return_types_),
        views_(function->body_),
        indexed_(function->body_),
        tuples_(function->body_) {
    for (const auto& root : memref_collectors::CollectLiveAllocRoots(function->body_)) {
      if (root.used_by_pipe && root.call) pipe_alloc_calls_.insert(root.call);
    }
    for (size_t i = 0; i < function->params_.size(); ++i) {
      const auto& param = function->params_[i];
      if (As<TensorType>(param->GetType())) {
        tensor_aliases_.emplace(param.get(), param);
        directions_.emplace(param.get(), function->param_directions_[i]);
      }
    }
  }

  bool supported = true;
  bool has_load = false;
  bool has_fill = false;
  bool has_peer = false;
  const Var* workspace = nullptr;
  bool has_flag = false;
  bool has_lane_return = false;
  bool has_pop = false;
  bool has_push = false;
  bool has_store = false;
  bool HasOutstandingPops() const { return !outstanding_pops_.empty(); }
  bool HasSlotFamilies() const { return !slot_descriptors_.empty(); }

  // Both addressed planners can start a ring at the end of another allocation
  // in its pool. Selection precedes placement, so require the pool's allocation
  // sizes to preserve the native alignment in every placement order.
  bool HasAlignedSlotBases() const {
    return std::all_of(slot_alignments_.begin(), slot_alignments_.end(), [&](const auto& requirement) {
      const auto sizes = allocation_granularity_.find(requirement.first);
      return sizes != allocation_granularity_.end() && sizes->second % requirement.second == 0;
    });
  }

  static bool ConstantEquals(const ExprPtr& value, int64_t expected) {
    const auto constant = As<ConstInt>(value);
    return constant && constant->value_ == expected;
  }

  static bool SameShape(const std::vector<ExprPtr>& lhs, const std::vector<ExprPtr>& rhs) {
    return lhs.size() == rhs.size() &&
           std::equal(lhs.begin(), lhs.end(), rhs.begin(),
                      [](const ExprPtr& a, const ExprPtr& b) { return structural_equal(a, b); });
  }

  static bool StaticShape(const std::vector<ExprPtr>& shape) {
    return shape.size() == 2 && As<ConstInt>(shape[0]) && As<ConstInt>(shape[1]) &&
           As<ConstInt>(shape[0])->value_ > 0 && As<ConstInt>(shape[1])->value_ > 1;
  }

  void CheckType(const TypePtr& type) {
    if (!checked_types_.insert(type.get()).second) return;
    if (auto tile = As<TileType>(type)) {
      const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
      const bool column = backend::IsColumnVectorBufferTile(tile, view);
      if (!column && !StaticShape(tile->shape_)) {
        supported = false;
        return;
      }
      const auto cols = As<ConstInt>(tile->shape_[1])->value_;
      const auto space = tile->GetMemorySpace();
      if (space && backend::IsMatrixBufferSpace(*space)) {
        const auto box = tile_view_semantics::GetBoxedTileAlignment(view, tile->dtype_);
        supported &= backend::IsMatrixBufferDtype(*space, tile->dtype_) && box &&
                     (view.fractal == (*space == MemorySpace::Acc ? 1024 : 512)) &&
                     (view.blayout == TileLayout::row_major || view.blayout == TileLayout::col_major) &&
                     view.pad == PadValue::null && view.compact == CompactMode::null && view.stride.empty();
        if (box) supported &= As<ConstInt>(tile->shape_[0])->value_ % box->rows == 0 && cols % box->cols == 0;
      } else if (column) {
        const auto rows = As<ConstInt>(tile->shape_[0])->value_;
        supported &= view.stride.empty() || (view.stride.size() == 2 && ConstantEquals(view.stride[0], 1) &&
                                             ConstantEquals(view.stride[1], rows));
      } else {
        supported &= backend::IsDenseVecBufferTile(tile, view) && cols % (256 / tile->dtype_.GetBit()) == 0;
        supported &=
            view.stride.empty() || (view.stride.size() == 2 && ConstantEquals(view.stride[0], cols) &&
                                    ConstantEquals(view.stride[1], 1));
      }
      supported &= !view.start_offset || ConstantEquals(view.start_offset, 0);
      if (!view.valid_shape.empty()) {
        supported &= view.valid_shape.size() == tile->shape_.size();
        for (size_t i = 0; supported && i < view.valid_shape.size(); ++i) {
          const auto valid = As<ConstInt>(view.valid_shape[i]);
          const auto scalar = As<ScalarType>(view.valid_shape[i]->GetType());
          supported &= valid ? valid->value_ >= 0 && valid->value_ <= As<ConstInt>(tile->shape_[i])->value_
                             : space == MemorySpace::Vec && scalar &&
                                   (scalar->dtype_ == DataType::INDEX || scalar->dtype_.IsSignedInt());
          if (space != MemorySpace::Vec || column) supported &= valid && valid->value_ > 0;
        }
      }
      if (const auto memory = tile->memref_.value_or(nullptr)) {
        supported &= !memory->is_pinned_;
        if (supported && (memory->slot_count_ > 1 || memory->slot_index_)) {
          supported = QualifySlot(tile, memory);
        }
      }
    } else if (auto tensor = As<TensorType>(type)) {
      supported &= StaticShape(tensor->shape_) &&
                   (backend::IsDenseBufferTransferDtype(tensor->dtype_) || tensor->dtype_ == DataType::INT8);
      if (supported && tensor->tensor_view_) {
        const auto& view = *tensor->tensor_view_;
        supported &= view.layout == TensorLayout::ND && view.pad == PadValue::null;
        supported &= view.valid_shape.empty() || SameShape(view.valid_shape, tensor->shape_);
        supported &=
            view.stride.empty() || (view.stride.size() == 2 &&
                                    ConstantEquals(view.stride[0], As<ConstInt>(tensor->shape_[1])->value_) &&
                                    ConstantEquals(view.stride[1], 1));
      }
    } else if (!As<ScalarType>(type) && !As<PtrType>(type) && !As<VoidType>(type) && !As<TupleType>(type)) {
      supported = false;
    }
  }

  void VisitExpr(const ExprPtr& expr) override {
    if (!supported || !expr) return;
    // Lowering guards data operations with runtime-valid extents even in authored
    // straight-line code. A live FIFO borrow cannot cross those generated branches.
    if (const auto tile = As<TileType>(expr->GetType()); !outstanding_pops_.empty() && tile) {
      const auto valid = ValidShape(tile);
      if (std::any_of(valid.begin(), valid.end(),
                      [](const ExprPtr& extent) { return !As<ConstInt>(extent); })) {
        supported = false;
        return;
      }
    }
    if (As<TupleGetItemExpr>(expr) || As<Submit>(expr) || As<Pow>(expr)) {
      supported = false;
      return;
    }
    const auto call = As<Call>(expr);
    const bool peer_effect = op_predicates::IsInitializePipe(call) || op_predicates::IsTPush(call) ||
                             op_predicates::IsTFree(call) || IsOp(call, "system.set_flag") ||
                             IsOp(call, "system.wait_flag");
    if (!peer_effect || !As<UnknownType>(expr->GetType())) {
      const auto physical_result = assigned_slot_types_.find(expr.get());
      CheckType(physical_result == assigned_slot_types_.end() ? expr->GetType() : physical_result->second);
    }
    if (const auto var = AsVarLike(expr)) {
      if (As<TupleType>(var->GetType())) supported = false;
      if (const auto tile = As<TileType>(var->GetType())) {
        if (const auto memory = tile->memref_.value_or(nullptr)) {
          const auto offset = As<ConstInt>(memory->byte_offset_);
          const auto view = views_.Get(var);
          // Only a slice with a known typed parent can carry a symbolic
          // member offset. Allocation origins themselves remain static.
          if (memory->slot_count_ > 1 || memory->slot_index_) {
            const auto index = memory->slot_index_.value_or(nullptr);
            supported &= index && !view.window;
            if (supported) {
              supported = loop_slots_.Allows(memory->base_.get(), index);
            }
          } else {
            supported &= offset ? offset->value_ >= 0 && offset->value_ % 32 == 0
                                : view.window && view.root && view.row_bytes.has_value();
          }
        }
      }
    }
    IRVisitor::VisitExpr(expr);
  }

  void VisitStmt(const StmtPtr& stmt) override {
    if (!supported) return;
    if (!As<SeqStmts>(stmt) && !As<AssignStmt>(stmt) && !As<EvalStmt>(stmt) && !As<ReturnStmt>(stmt) &&
        !As<ControlFlowStmt>(stmt)) {
      supported = false;
      return;
    }
    const auto call = transform_utils::GetCallFromStmt(stmt);
    if (cross_core_pipe::IsNativePeerSetup(call) || (call && pipe_alloc_calls_.count(call.get()) != 0)) {
      supported &= !region_ && CheckPeerSetup(stmt, call);
      if (!supported) {
        return;
      }
    }
    IRVisitor::VisitStmt(stmt);
  }

 protected:
  void VisitVarLike_(const VarPtr&) override {}

  void VisitBinaryExpr_(const BinaryExprPtr& expr) override {
    supported &= !GetScalarDtype(expr).IsUnsignedInt() && !GetScalarDtype(expr->left_).IsUnsignedInt() &&
                 !GetScalarDtype(expr->right_).IsUnsignedInt();
    IRVisitor::VisitBinaryExpr_(expr);
  }

  void VisitUnaryExpr_(const UnaryExprPtr& expr) override {
    const auto source = GetScalarDtype(expr->operand_);
    const auto target = GetScalarDtype(expr);
    if (As<Cast>(expr)) {
      supported &= (!source.IsUnsignedInt() && !target.IsUnsignedInt()) || source == DataType::INDEX ||
                   source == target ||
                   (!source.IsFloat() && target != DataType::INDEX && !target.IsFloat() &&
                    source.GetBit() == target.GetBit());
    } else {
      supported &= !source.IsUnsignedInt() && !target.IsUnsignedInt();
    }
    IRVisitor::VisitUnaryExpr_(expr);
  }

  void VisitStmt_(const AssignStmtPtr& assign) override {
    const auto definition = As<Call>(assign->value_);
    const auto alias_source = AsVarLike(op_predicates::GetBufferAliasSource(assign->value_));
    if (op_predicates::IsTPop(definition)) {
      peer_views_.insert(assign->var_.get());
      outstanding_pops_.push_back(assign->var_.get());
      supported &= outstanding_pops_.size() <= peer_depth_;
    } else if (peer_views_.count(alias_source.get())) {
      peer_views_.insert(assign->var_.get());
    }
    if (As<TupleType>(assign->var_->GetType())) {
      const auto result = tuples_.Get(assign->var_);
      supported &= result && result->call == assign->value_;
      if (result) {
        for (const auto& output : result->outputs) {
          CheckType(output->GetType());
          supported &= !addressed_ || !HasDynamicSlot(output);
        }
        VisitExpr(result->call);
      }
      return;
    }
    if (tuples_.IsProjection(assign)) {
      VisitExpr(assign->var_);
      return;
    }
    if (const auto call = As<Call>(assign->value_)) {
      const auto source = As<TileType>(call->GetType());
      const auto result = As<TileType>(assign->var_->GetType());
      const auto source_memory = source ? source->memref_.value_or(nullptr) : nullptr;
      const auto result_memory = result ? result->memref_.value_or(nullptr) : nullptr;
      if (source_memory && source_memory->slot_index_ && source_memory->size_ == 0) {
        // InitMemRef resolves assignment destinations, while operation result
        // types may retain their frontend slot template. Lowering obtains the
        // physical descriptor from that destination. Accept only an identical
        // logical template bound to the same resolved family and selector.
        // The template may remain pinned: InitMemRef clears that declaration
        // marker only on the destination and preserves isolation on tile.alloc.
        if (!ConstantEquals(source_memory->byte_offset_, 0) || !result_memory ||
            !result_memory->slot_index_ || source_memory->base_ != result_memory->base_ ||
            source_memory->slot_count_ != result_memory->slot_count_ ||
            !structural_equal(*source_memory->slot_index_, *result_memory->slot_index_) ||
            !structural_equal(CloneTypeWithoutMemRef(source), CloneTypeWithoutMemRef(result))) {
          supported = false;
          return;
        }
        assigned_slot_types_.emplace(call.get(), result);
      }
    }
    if (auto call = As<Call>(assign->value_); IsOp(call, "tile.matmul_acc") && call->args_.size() >= 3) {
      const auto output = As<TileType>(assign->var_->GetType());
      const auto memory = output ? output->memref_.value_or(nullptr) : nullptr;
      if (memory && (memory->slot_count_ > 1 || memory->slot_index_)) {
        const auto lhs = As<TileType>(call->args_[1]->GetType());
        const auto rhs = As<TileType>(call->args_[2]->GetType());
        if (!lhs || !rhs) {
          supported = false;
          return;
        }
        const auto output_valid = ValidShape(output);
        const auto lhs_valid = ValidShape(lhs);
        const auto rhs_valid = ValidShape(rhs);
        // A narrowed product needs a write view; the initial slot adapter keeps
        // one complete descriptor rather than manufacturing partial slot aliases.
        supported &= output_valid.size() == 2 && lhs_valid.size() == 2 && rhs_valid.size() == 2 &&
                     structural_equal(output_valid[0], lhs_valid[0]) &&
                     structural_equal(output_valid[1], rhs_valid[1]);
      }
    }
    if (auto call = As<Call>(assign->value_);
        IsOp(call, "tile.alloc") && call->args_.size() == 2 && pipe_alloc_calls_.count(call.get()) == 0) {
      if (auto capacity = As<ConstInt>(call->args_[1]); capacity && capacity->value_ > 0) {
        const auto bytes = static_cast<uint64_t>(capacity->value_);
        allocation_capacities_.emplace(assign->var_.get(), bytes);
        if (const auto space = As<ConstInt>(call->args_[0])) {
          auto& granularity = allocation_granularity_[static_cast<MemorySpace>(space->value_)];
          granularity = std::gcd(granularity, bytes);
        }
      }
    }
    IRVisitor::VisitStmt_(assign);
    if (!supported) return;
    if (As<ScalarType>(assign->var_->GetType())) {
      scalar_multiples_.emplace(assign->var_.get(), KnownAlignmentMultiple(assign->value_));
    }
    if (IsMatrixType(assign->var_->GetType())) {
      ExprPtr source = assign->value_;
      if (auto call = As<Call>(source);
          call && (IsOp(call, "tile.matmul_acc") || IsOp(call, "tile.transpose_view"))) {
        source = call->args_[0];
      }
      const auto alias = StableAlias(source);
      matrix_aliases_.emplace(assign->var_.get(), alias ? alias : assign->var_);
      return;
    }
    if (!As<TensorType>(assign->var_->GetType())) return;
    ExprPtr source = assign->value_;
    if (auto call = As<Call>(source); call && IsOp(call, "tile.store") && call->args_.size() == 3) {
      source = call->args_[2];
    }
    auto var = AsVarLike(source);
    auto alias = tensor_aliases_.find(var.get());
    if (alias != tensor_aliases_.end()) tensor_aliases_.emplace(assign->var_.get(), alias->second);
  }

  void VisitStmt_(const EvalStmtPtr& eval) override {
    if (auto call = As<Call>(eval->expr_); call && IsOp(call, "tile.set_validshape")) {
      // Conversion needs an explicit SSA result carrying the new logical valid shape.
      supported = false;
      return;
    }
    IRVisitor::VisitStmt_(eval);
  }

  void VisitStmt_(const ReturnStmtPtr& ret) override {
    // Buffer lowering erases store-result and plain GM aliases. Its codegen ABI
    // requires the resulting parameter type to match the declared result,
    // including TensorView metadata introduced by earlier frontend passes.
    has_lane_return |= region_ != nullptr;
    if ((region_ && ret != lane_returns_.first && ret != lane_returns_.second) ||
        ret->value_.size() != return_types_.size()) {
      supported = false;
      return;
    }
    for (size_t i = 0; i < ret->value_.size(); ++i) {
      auto value = AsVarLike(ret->value_[i]);
      auto alias = tensor_aliases_.find(value.get());
      if (alias == tensor_aliases_.end() ||
          !structural_equal(CloneTypeWithoutMemRef(alias->second->GetType()),
                            CloneTypeWithoutMemRef(return_types_[i]))) {
        supported = false;
        return;
      }
      // The pipe address has no tensor view. Check its identity and result
      // type above, but do not apply the rank-two transfer rules to it.
      if (value.get() != workspace) {
        CheckType(return_types_[i]);
        VisitExpr(value);
      }
    }
  }

  void VisitStmt_(const IfStmtPtr& branch) override {
    VisitExpr(branch->condition_);
    Region then_region(branch->return_vars_);
    CheckRegion(branch->then_body_, then_region);
    Region else_region(branch->return_vars_);
    if (branch->HasElse()) CheckRegion(branch->else_body_, else_region);
    for (size_t i = 0; supported && i < branch->return_vars_.size(); ++i) {
      const auto& result = branch->return_vars_[i];
      CheckRegionType(result->GetType());
      if (NeedsStableAlias(result->GetType())) {
        const auto& alias = then_region.aliases[i];
        if (!alias || alias != else_region.aliases[i]) {
          supported = false;
          return;
        }
        AliasMap(result->GetType()).emplace(result.get(), alias);
      }
    }
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& yield) override {
    VisitStmt(yield->stmts_);
    if (yield->yield_values_.empty()) return;
    if (!region_ || yield->yield_values_.size() != region_->results.size()) {
      supported = false;
      return;
    }
    region_->yielded = true;
    for (size_t i = 0; supported && i < yield->yield_values_.size(); ++i) {
      CheckRegionType(region_->results[i]->GetType());
      VisitExpr(yield->yield_values_[i]);
      CheckRegionValid(yield->yield_values_[i]->GetType(), region_->results[i]->GetType());
      // A region result cannot export a branch-local window handle. Window
      // carries require scalar metadata and explicit reconstruction first.
      supported &= !views_.IsWindow(yield->yield_values_[i]);
      if (NeedsStableAlias(region_->results[i]->GetType())) {
        region_->aliases[i] = StableAlias(yield->yield_values_[i]);
        supported &= region_->aliases[i] != nullptr;
      }
    }
  }

  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    if (auto for_stmt = As<ForStmt>(loop)) {
      supported &= GetScalarDtype(for_stmt->loop_var_) == DataType::INDEX;
      for (const auto& bound : {for_stmt->start_, for_stmt->stop_, for_stmt->step_}) {
        VisitExpr(bound);
        const auto dtype = GetScalarDtype(bound);
        supported &= dtype == DataType::INDEX || dtype.IsSignedInt();
      }
      const auto step = transform_utils::EvalConstInt(for_stmt->step_);
      supported &= step && *step > 0;
    }
    loop_slots_.EnterLoop();
    CheckLoop(loop);
    loop_slots_.ExitLoop();
  }

  void VisitExpr_(const SubmitPtr&) override { supported = false; }
  void VisitExpr_(const CallPtr& call) override {
    if (As<GlobalVar>(call->op_)) {
      supported = false;
      return;
    }
    const bool view_operation = IsOp(call, "tile.slice") || IsOp(call, "tile.assemble") ||
                                IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view") ||
                                IsOp(call, "tile.transpose_view") || IsOp(call, "tile.set_validshape");
    if (view_operation && std::any_of(call->args_.begin(), call->args_.end(), HasSlotStorage)) {
      supported = false;
      return;
    }
    // Storage membership and diagnostic origins do not affect Buffer IR eligibility.
    // Selection must reject other metadata that the final lowering cannot carry.
    if (!StripAttr(StripAttr(call->attrs_, kPipelineMembershipAttr), kPipelineOriginsAttr).empty()) {
      supported = false;
      return;
    }
    if (cross_core_pipe::IsNativePeerSetup(call) || pipe_alloc_calls_.count(call.get()) != 0) {
      has_peer = true;
    } else if (IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag")) {
      has_flag = true;
    } else if (op_predicates::IsTPush(call) || op_predicates::IsTPop(call) || op_predicates::IsTFree(call)) {
      has_peer = true;
      const bool push = IsOp(call, "tile.tpush_to_aiv") && core_ == FunctionType::AIC;
      const bool pop = IsOp(call, "tile.tpop_from_aic") && core_ == FunctionType::AIV;
      const bool free = IsOp(call, "system.tfree_to_aic") && core_ == FunctionType::AIV;
      supported &= peer_id_ && *peer_id_ == GetIntKwarg(call->kwargs_, "id", 0);
      supported &= (push || pop || free) && call->args_.size() == (pop ? 0u : 1u) &&
                   GetIntKwarg(call->kwargs_, "split", free ? -1 : 0) == 0 &&
                   std::all_of(call->kwargs_.begin(), call->kwargs_.end(), [](const auto& option) {
                     return option.first == "split" || option.first == "id";
                   });
      if (supported && !free) {
        const auto tile = As<TileType>(pop ? call->GetType() : call->args_[0]->GetType());
        supported &= tile && tile->shape_.size() == 2 &&
                     tile->GetMemorySpace() == (pop ? MemorySpace::Vec : MemorySpace::Acc);
        if (supported) {
          const auto bytes = cross_core_pipe::TryGetTileSlotSizeBytes(tile);
          supported &= bytes && *bytes <= peer_slot_bytes_;
          const auto valid = ValidShape(tile);
          const bool empty_lane =
              pop && valid.size() == 2 && std::all_of(valid.begin(), valid.end(), [](const auto& n) {
                const auto v = As<ConstInt>(n);
                return v && v->value_ == 0;
              });
          supported &= empty_lane || SameShape(valid, tile->shape_);
        }
      }
      has_push |= push;
      has_pop |= pop;
      if (free && supported) {
        supported =
            !outstanding_pops_.empty() && outstanding_pops_.front() == AsVarLike(call->args_[0]).get();
        if (supported) outstanding_pops_.pop_front();
      }
    } else if (IsOp(call, "tile.load")) {
      has_load = true;
      CheckTransferParameter(call, 0, true);
      CheckTransferTypes(call, true);
      supported &= GetIntKwarg(call->kwargs_, "cache", 0) == 0;
    } else if (IsOp(call, "tile.store")) {
      has_store = true;
      // The Buffer store recipe accepts only the three-operand form. Keep
      // explicit partition shapes and packed FIXPIPE scales on Tile IR.
      supported &= call->args_.size() == 3;
      CheckTransferParameter(call, 2, false);
      CheckTransferTypes(call, false);
      supported &=
          GetIntKwarg(call->kwargs_, "atomic", 0) == 0 && GetIntKwarg(call->kwargs_, "st_phase", 0) == 0 &&
          !GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") &&
          !GetKwargOr<bool>(call->kwargs_, "pre_relu", false) && GetIntKwarg(call->kwargs_, "cache", 0) == 0;
    } else if (IsOp(call, "tile.set_validshape")) {
      supported &= call->args_.size() == 3 && call->kwargs_.empty() &&
                   As<TileType>(call->GetType())->GetMemorySpace() == MemorySpace::Vec;
      if (supported) {
        const auto source = views_.Get(call->args_[0]);
        // A setter reconstructs the original slice. Relabelled windows have no
        // such coordinate recipe and need a separate typed-parent conversion.
        supported &= !peer_views_.count(AsVarLike(call->args_[0]).get()) &&
                     (!source.window || (source.root && source.slice));
      }
    } else if (IsOp(call, "tile.slice") || IsOp(call, "tile.assemble")) {
      if (IsOp(call, "tile.assemble") && !call->args_.empty()) {
        supported &= !peer_views_.count(AsVarLike(call->args_[0]).get());
      }
      CheckWindowCall(call);
    } else if (IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view")) {
      const auto source = call->args_.empty() ? nullptr : As<TileType>(call->args_[0]->GetType());
      const auto destination = As<TileType>(call->GetType());
      const auto source_bytes = TileBytes(source);
      supported &= source && destination && source->GetMemorySpace() == MemorySpace::Vec &&
                   destination->GetMemorySpace() == MemorySpace::Vec && source_bytes &&
                   source_bytes == TileBytes(destination) && views_.HasDenseRowPitch(call->args_[0]) &&
                   (!views_.IsWindow(call->args_[0]) || views_.Get(call->args_[0]).offsets.has_value());
      if (IsOp(call, "tile.reshape")) {
        supported &= call->args_.size() == 2 && call->kwargs_.empty() && source && destination &&
                     source->dtype_ == destination->dtype_;
      } else {
        supported &= (call->args_.size() == 1 || call->args_.size() == 2) && call->kwargs_.size() == 1 &&
                     call->kwargs_[0].first == "dtype";
      }
    } else if (IsOp(call, "tile.move") || IsOp(call, "tile.extract") || IsOp(call, "tile.transpose_view") ||
               IsOp(call, "tile.matmul") || IsOp(call, "tile.matmul_acc")) {
      CheckMatrixCall(call);
    } else if (IsOp(call, "tile.create")) {
      supported &= As<TileType>(call->GetType()) != nullptr;
    } else if (IsOp(call, "tile.get_block_idx") || IsOp(call, "tile.get_block_num") ||
               IsOp(call, "tile.get_subblock_idx")) {
      supported &= call->args_.empty() && call->kwargs_.empty();
    } else if (const auto* indexed = backend::FindLogicalBufferIndexedRecipe(call->op_->name_)) {
      supported &= backend::SupportsLogicalBufferIndexed(*indexed, call) &&
                   (!indexed->scatter || indexed_.HasExclusiveZeroBase(call)) &&
                   (!indexed->compare ||
                    (!HasSlotStorage(call->args_[2]) && (!addressed_ || !HasDynamicSlot(call->args_[0]))));
      for (const auto& arg : call->args_) supported &= !views_.IsWindow(arg);
    } else if (const auto* conversion = backend::FindLogicalBufferConversionRecipe(call->op_->name_)) {
      supported &= backend::SupportsLogicalBufferConversion(*conversion, call);
      for (const auto& arg : call->args_) supported &= !views_.IsWindow(arg);
    } else if (IsOp(call, "tile.transpose")) {
      supported &= backend::SupportsLogicalBufferTranspose(call);
      // A logical window can retain a wider physical pitch than its descriptor.
      for (const auto& arg : call->args_) supported &= !views_.IsWindow(arg);
    } else if (const auto* axis_recipe = backend::FindLogicalBufferAxisRecipe(call->op_->name_)) {
      supported &= backend::SupportsLogicalBufferAxis(*axis_recipe, call);
      // Native axis recipes below are dense allocations. A slice retains a
      // different physical pitch and needs its own reduction/broadcast recipe.
      for (const auto& arg : call->args_) supported &= !views_.IsWindow(arg);
    } else if (!IsOp(call, "tile.alloc")) {
      const auto* recipe = backend::FindLogicalBufferElementwiseRecipe(call->op_->name_);
      supported &=
          recipe && recipe->default_enabled && backend::SupportsLogicalBufferElementwise(*recipe, call);
      if (IsOp(call, "tile.full")) has_fill = true;
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  static constexpr int64_t kWindowAlignmentBytes = 32;

  // Cache scalar SSA facts and expression nodes once. Unknown values have no
  // guaranteed factor beyond one; arithmetic preserves only proven multiples.
  int64_t KnownAlignmentMultiple(const ExprPtr& expr) {
    const auto cached = expression_multiples_.find(expr.get());
    if (cached != expression_multiples_.end()) return cached->second;
    int64_t multiple = 1;
    if (const auto constant = As<ConstInt>(expr)) {
      multiple = std::gcd(constant->value_ % kWindowAlignmentBytes, kWindowAlignmentBytes);
    } else if (const auto var = AsVarLike(expr)) {
      const auto found = scalar_multiples_.find(var.get());
      if (found != scalar_multiples_.end()) multiple = found->second;
    } else if (const auto cast = As<Cast>(expr)) {
      const auto source = GetScalarDtype(cast->operand_);
      const auto target = GetScalarDtype(cast);
      const auto integer = [](DataType dtype) {
        return dtype == DataType::INDEX || dtype.IsSignedInt() || dtype.IsUnsignedInt();
      };
      if (integer(source) && integer(target) && source.GetBit() >= 5 && target.GetBit() >= 5) {
        multiple = KnownAlignmentMultiple(cast->operand_);
      }
    } else if (const auto binary = As<BinaryExpr>(expr);
               binary && (As<Add>(expr) || As<Sub>(expr) || As<Mul>(expr))) {
      const auto lhs = KnownAlignmentMultiple(binary->left_);
      const auto rhs = KnownAlignmentMultiple(binary->right_);
      multiple = As<Mul>(expr) ? std::gcd(lhs * rhs, kWindowAlignmentBytes) : std::gcd(lhs, rhs);
    }
    expression_multiples_.emplace(expr.get(), multiple);
    return multiple;
  }

  std::optional<int64_t> WindowOffsetResidue(const ExprPtr& offset, int64_t stride_bytes) {
    const auto stride = stride_bytes % kWindowAlignmentBytes;
    if (const auto constant = As<ConstInt>(offset)) {
      const auto residue =
          (constant->value_ % kWindowAlignmentBytes + kWindowAlignmentBytes) % kWindowAlignmentBytes;
      return residue * stride % kWindowAlignmentBytes;
    }
    if (KnownAlignmentMultiple(offset) * stride % kWindowAlignmentBytes == 0) return 0;
    return std::nullopt;
  }

  void CheckWindowCall(const CallPtr& call) {
    const bool slice = IsOp(call, "tile.slice");
    if (call->args_.size() < 3) {
      supported = false;
      return;
    }
    const auto parent = As<TileType>(call->args_[0]->GetType());
    const auto window = As<TileType>(slice ? call->GetType() : call->args_[1]->GetType());
    const auto offsets = As<MakeTuple>(call->args_[2]);
    if (!parent || !window || parent->GetMemorySpace() != MemorySpace::Vec ||
        window->GetMemorySpace() != MemorySpace::Vec || parent->dtype_ != window->dtype_ ||
        !StaticShape(parent->shape_) || !StaticShape(window->shape_) || !offsets ||
        offsets->elements_.size() != 2) {
      supported = false;
      return;
    }
    // Explicit-valid slices and assemble destinations bypass slice
    // canonicalization. Prove their byte address alignment independently,
    // using the inherited parent pitch rather than the window's own width.
    const auto row_bytes = views_.Get(call->args_[0]).row_bytes;
    const auto row_residue =
        row_bytes ? WindowOffsetResidue(offsets->elements_[0], *row_bytes) : std::nullopt;
    const auto col_residue =
        WindowOffsetResidue(offsets->elements_[1], static_cast<int64_t>(window->dtype_.GetBit() / 8));
    supported &= row_residue && col_residue && (*row_residue + *col_residue) % kWindowAlignmentBytes == 0;
    for (size_t i = 0; i < 2; ++i) {
      const auto offset = As<ConstInt>(offsets->elements_[i]);
      const auto scalar = As<ScalarType>(offsets->elements_[i]->GetType());
      const auto limit = As<ConstInt>(parent->shape_[i])->value_ - As<ConstInt>(window->shape_[i])->value_;
      // Dynamic bounds remain the slice/assemble caller's precondition. They
      // never establish a precise range for alias analysis.
      supported &= limit >= 0 && scalar &&
                   (scalar->dtype_ == DataType::INDEX || scalar->dtype_.IsSignedInt()) &&
                   (!offset || (offset->value_ >= 0 && offset->value_ <= limit));
    }
    if (slice) {
      supported &= call->kwargs_.empty() && call->args_.size() <= 5;
      const auto parent_view = views_.Get(call->args_[0]);
      supported &= !parent_view.window || parent_view.root != nullptr;
      if (call->args_.size() == 5) {
        const auto dropped = As<MakeTuple>(call->args_[4]);
        supported &= dropped && dropped->elements_.empty();
      }
    } else {
      supported &= call->args_.size() == 3 && !views_.IsWindow(call->args_[0]) &&
                   !GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") &&
                   !GetKwargOr<bool>(call->kwargs_, "pre_relu", false) &&
                   GetIntKwarg(call->kwargs_, "cache", 0) == 0;
      // Native Vec TMOV preserves row stride; copying a strided window into
      // a destination with a different pitch needs a separate transfer recipe.
      const auto source_view = views_.Get(call->args_[1]);
      supported &= source_view.row_bytes && source_view.row_bytes == views_.Get(call->args_[0]).row_bytes &&
                   (!source_view.window || (source_view.root && source_view.slice));
    }
    if (!views_.IsWindow(call->args_[0])) {
      const auto memory = parent->memref_.value_or(nullptr);
      if (memory) {
        const auto [entry, inserted] = window_parents_.emplace(memory->base_.get(), parent);
        // One symbolic allocation can have only one native typed parent.
        // Conflicting parent interpretations need additional legalization.
        supported &= inserted || (entry->second->dtype_ == parent->dtype_ &&
                                  SameShape(entry->second->shape_, parent->shape_));
      }
    }
  }

  // The supported endpoint owns one ordinary C2V ring. Its setup must
  // dominate payload uses and bind the actual reserve/import SSA result.
  bool CheckPeerSetup(const StmtPtr& stmt, const CallPtr& call) {
    if (IsOp(call, "tile.alloc")) {
      const auto assign = As<AssignStmt>(stmt);
      const bool is_remote = call->GetKwarg<bool>("is_remote", false);
      const bool receive = !is_remote;
      const auto shared_id = call->GetKwarg<std::string>("shared_id", "");
      const auto peer_func = call->GetKwarg<std::string>("peer_func", "");
      const auto space = call->args_.size() == 2 ? As<ConstInt>(call->args_[0]) : nullptr;
      const auto size = call->args_.size() == 2 ? As<ConstInt>(call->args_[1]) : nullptr;
      if (!assign || peer_address_ || shared_id.empty() || !space ||
          static_cast<MemorySpace>(space->value_) != MemorySpace::Vec || !size || size->value_ <= 0 ||
          receive != (core_ == FunctionType::AIV) || (is_remote && peer_func.empty())) {
        return false;
      }
      peer_address_ = assign->var_.get();
      if (receive) {
        peer_reserve_bytes_ = static_cast<int>(size->value_);
      }
      return true;
    }
    if (IsOp(call, "system.reserve_buffer") || IsOp(call, "system.import_peer_buffer")) {
      const auto assign = As<AssignStmt>(stmt);
      const bool receive = IsOp(call, "system.reserve_buffer");
      if (!assign || peer_address_ || !call->args_.empty() || receive != (core_ == FunctionType::AIV)) {
        return false;
      }
      peer_address_ = assign->var_.get();
      if (receive) {
        peer_reserve_bytes_ = GetIntKwarg(call->kwargs_, "size", 0);
      }
      return !receive || peer_reserve_bytes_ > 0;
    }
    if (!As<EvalStmt>(stmt) || peer_id_ || !peer_address_ || call->args_.size() != 2 ||
        AsVarLike(call->args_[0]).get() != peer_address_ ||
        transform_utils::EvalConstInt(call->args_[1]) != 0 ||
        GetIntKwarg(call->kwargs_, "dir_mask", 0) != core_affinity::kDirMaskC2V ||
        ((core_ == FunctionType::AIC) != IsOp(call, "system.aic_initialize_pipe"))) {
      return false;
    }
    // Preserve all authored initializer options on Tile until each has a Buffer encoding.
    for (const auto& [key, value] : call->kwargs_) {
      if (key != "dir_mask" && key != "slot_num" && key != "slot_size" && key != "local_slot_num" &&
          key != "id") {
        return false;
      }
    }
    peer_id_ = GetIntKwarg(call->kwargs_, "id", 0);
    peer_slot_bytes_ = GetIntKwarg(call->kwargs_, "slot_size", 0);
    if (*peer_id_ < 0 || peer_slot_bytes_ <= 0) {
      return false;
    }
    if (core_ == FunctionType::AIV) {
      const auto ring = cross_core_pipe::GetReceiveRing(call);
      if (ring) peer_depth_ = ring->local_slots;
      return ring && ring->StorageBytes() <= peer_reserve_bytes_;
    }
    return true;
  }

  bool QualifySlot(const TileTypePtr& tile, const MemRefPtr& memory) {
    const auto space = tile->GetMemorySpace();
    if (!space || !IsMultiBufferSpace(space) || !memory->base_ || !memory->slot_index_ ||
        !*memory->slot_index_ || memory->slot_count_ == 0 || memory->slot_count_ > kMaxRotatingSlots) {
      return false;
    }
    const auto capacity = allocation_capacities_.find(memory->base_.get());
    const auto bytes = TileBytes(tile);
    const auto origin = FixedMultiBufferBase(memory);
    const auto* context = PassContext::Current();
    const auto* target = context ? context->GetBackend() : backend::GetBackend();
    const auto alignment = target->GetMemAlignment(*space);
    if (!bytes || !origin || *origin != 0 || !alignment || *bytes % alignment != 0 ||
        memory->size_ != *bytes || capacity == allocation_capacities_.end() ||
        capacity->second / memory->slot_count_ != *bytes || capacity->second % memory->slot_count_ != 0) {
      return false;
    }
    const auto valid = StaticSlotValidExtents(tile);
    if (!valid || valid->first <= 0 || valid->second <= 0) return false;
    if (addressed_ && memory->slot_count_ > 1) slot_alignments_[*space] = alignment;
    // Earlier shape qualification proves whole dense/fractal boxes. Their
    // physical bytes equal this dense byte count. Keep every layout/valid field
    // identical across the family; later lowering rechecks final placement.
    auto descriptor = CloneTypeWithoutMemRef(tile);
    auto [entry, inserted] = slot_descriptors_.emplace(memory->base_.get(), descriptor);
    return inserted || structural_equal(entry->second, descriptor);
  }

  static std::optional<uint64_t> TileBytes(const TileTypePtr& tile) {
    if (!tile || !StaticShape(tile->shape_)) return std::nullopt;
    const std::vector<int64_t> shape{As<ConstInt>(tile->shape_[0])->value_,
                                     As<ConstInt>(tile->shape_[1])->value_};
    return backend::PhysicalBufferBytes(std::make_shared<BufferType>(shape, tile->dtype_, MemorySpace::Vec));
  }

  static std::vector<ExprPtr> ValidShape(const TileTypePtr& tile) {
    const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
    return view.valid_shape.empty() ? tile->shape_ : view.valid_shape;
  }

  void CheckTransferTypes(const CallPtr& call, bool load) {
    if (call->args_.size() < 3) {
      supported = false;
      return;
    }
    const auto tile = As<TileType>(load ? call->GetType() : call->args_[0]->GetType());
    const auto tensor = As<TensorType>(call->args_[load ? 0 : 2]->GetType());
    if (!tile || !tensor) {
      supported = false;
      return;
    }
    const auto space = tile->GetMemorySpace();
    // Reduction columns are on-chip operands only. The ordinary GM recipe
    // cannot transfer a contiguous column into a strided row-major tensor.
    supported &= !backend::IsColumnVectorBufferTile(tile, tile_view_semantics::GetEffectiveTileView(*tile));
    if (space == MemorySpace::Vec || (load && space == MemorySpace::Mat)) {
      supported &= tile->dtype_ == tensor->dtype_;
    } else {
      supported &=
          !load && space == MemorySpace::Acc && CubeWritebackSupportsDataType(tile->dtype_, tensor->dtype_);
    }
  }

  void CheckMatrixCall(const CallPtr& call) {
    const auto destination = As<TileType>(call->GetType());
    const auto source = call->args_.empty() ? nullptr : As<TileType>(call->args_[0]->GetType());
    if (!source || !destination) {
      supported = false;
      return;
    }
    if (IsOp(call, "tile.move") || IsOp(call, "tile.extract")) {
      supported &= source->GetMemorySpace() == MemorySpace::Mat &&
                   (destination->GetMemorySpace() == MemorySpace::Left ||
                    destination->GetMemorySpace() == MemorySpace::Right) &&
                   source->dtype_ == destination->dtype_;
      if (IsOp(call, "tile.move")) {
        supported &= SameShape(source->shape_, destination->shape_) &&
                     SameShape(ValidShape(source), ValidShape(destination));
      } else {
        supported &= call->args_.size() == 4;
      }
    } else if (IsOp(call, "tile.transpose_view")) {
      supported &=
          call->args_.size() == 1 && call->kwargs_.empty() && source->GetMemorySpace() == MemorySpace::Mat &&
          destination->GetMemorySpace() == MemorySpace::Mat && source->dtype_ == destination->dtype_ &&
          TileBytes(source) && TileBytes(source) == TileBytes(destination);
    } else {
      const bool accumulate = IsOp(call, "tile.matmul_acc");
      const size_t lhs_index = accumulate ? 1 : 0;
      if (call->args_.size() < lhs_index + 2) {
        supported = false;
        return;
      }
      const auto lhs = As<TileType>(call->args_[lhs_index]->GetType());
      const auto rhs = As<TileType>(call->args_[lhs_index + 1]->GetType());
      supported &= lhs && rhs && call->kwargs_.empty() && call->args_.size() <= (accumulate ? 4 : 2) &&
                   destination->GetMemorySpace() == MemorySpace::Acc;
      if (!supported) return;
      supported &= lhs->GetMemorySpace() == MemorySpace::Left &&
                   rhs->GetMemorySpace() == MemorySpace::Right && lhs->dtype_ == rhs->dtype_ &&
                   backend::IsCubeOperandDtype(lhs->dtype_) &&
                   destination->dtype_ == MatmulAccumulatorDataType(lhs->dtype_, rhs->dtype_);
      if (accumulate) supported &= source->GetMemorySpace() == MemorySpace::Acc;
    }
  }

  void CheckRegionType(const TypePtr& type) {
    supported &= As<TileType>(type) || As<TensorType>(type) || As<ScalarType>(type);
    CheckType(type);
    if (auto tile = As<TileType>(type)) {
      const auto memory = tile->memref_.value_or(nullptr);
      supported &= !memory || (memory->slot_count_ == 1 && !memory->slot_index_);
    }
  }

  void CheckRegionValid(const TypePtr& source, const TypePtr& destination) {
    const auto from = As<TileType>(source);
    const auto to = As<TileType>(destination);
    if (!from || !to || !(NeedsRuntimeBufferValid(from) || NeedsRuntimeBufferValid(to))) return;
    // Canonical storage carries bytes, not a choice of valid expressions.
    // Changing valid state must be carried explicitly as scalar SSA and used
    // to reconstruct a view; silently inheriting either arm's metadata is wrong.
    supported &= SameShape(ValidShape(from), ValidShape(to));
  }

  struct Region {
    explicit Region(const std::vector<VarPtr>& results) : results(results), aliases(results.size()) {}
    const std::vector<VarPtr>& results;
    std::vector<VarPtr> aliases;
    bool yielded = false;
  };

  static bool IsMatrixType(const TypePtr& type) {
    const auto tile = As<TileType>(type);
    return tile && tile->GetMemorySpace() && backend::IsMatrixBufferSpace(*tile->GetMemorySpace());
  }

  static bool NeedsStableAlias(const TypePtr& type) { return As<TensorType>(type) || IsMatrixType(type); }

  std::unordered_map<const Var*, VarPtr>& AliasMap(const TypePtr& type) {
    return IsMatrixType(type) ? matrix_aliases_ : tensor_aliases_;
  }

  VarPtr StableAlias(const ExprPtr& value) {
    const auto var = AsVarLike(value);
    auto& aliases = AliasMap(value->GetType());
    const auto alias = aliases.find(var.get());
    return alias == aliases.end() ? nullptr : alias->second;
  }

  void CheckRegion(const ControlFlowBodyPtr& body, Region& region) {
    supported &= outstanding_pops_.empty();
    auto* outer = region_;
    region_ = &region;
    VisitControlFlowBody(body);
    supported &= region.results.empty() || region.yielded;
    supported &= outstanding_pops_.empty();
    region_ = outer;
  }

  void CheckLoop(const LoopStmtPtr& loop) {
    if (!supported || loop->iter_args_.size() != loop->return_vars_.size()) {
      supported = false;
      return;
    }
    // SSA identities are unique across regions. Retaining each normalized alias
    // once avoids copying an ever-growing map at nested branches and loops.
    for (size_t i = 0; supported && i < loop->iter_args_.size(); ++i) {
      const auto& argument = loop->iter_args_[i];
      CheckRegionType(argument->GetType());
      CheckRegionType(loop->return_vars_[i]->GetType());
      VisitExpr(argument->initValue_);
      CheckRegionValid(argument->initValue_->GetType(), argument->GetType());
      CheckRegionValid(argument->GetType(), loop->return_vars_[i]->GetType());
      supported &= !views_.IsWindow(argument->initValue_);
      if (NeedsStableAlias(argument->GetType())) {
        const auto alias = StableAlias(argument->initValue_);
        if (!alias) {
          supported = false;
          return;
        }
        AliasMap(argument->GetType()).emplace(argument.get(), alias);
      }
    }
    if (auto while_stmt = As<WhileStmt>(loop)) VisitExpr(while_stmt->condition_);
    Region region(loop->return_vars_);
    CheckRegion(loop->body_, region);
    for (size_t i = 0; supported && i < loop->iter_args_.size(); ++i) {
      const auto& argument = loop->iter_args_[i];
      if (NeedsStableAlias(argument->GetType())) {
        const auto initial = StableAlias(argument->initValue_);
        if (region.aliases[i] != initial) {
          supported = false;
          return;
        }
        AliasMap(argument->GetType()).emplace(loop->return_vars_[i].get(), initial);
      }
    }
  }

  void CheckTransferParameter(const CallPtr& call, size_t index, bool load) {
    if (index >= call->args_.size()) {
      supported = false;
      return;
    }
    const auto value = AsVarLike(call->args_[index]);
    const auto alias = tensor_aliases_.find(value.get());
    if (alias == tensor_aliases_.end()) {
      supported = false;
      return;
    }
    const auto direction = directions_.at(alias->second.get());
    supported &= load ? direction != ParamDirection::Out : direction != ParamDirection::In;
  }

  std::unordered_map<const Var*, uint64_t> allocation_capacities_;
  std::unordered_map<const Var*, TypePtr> slot_descriptors_;
  BufferLoopSlotUses loop_slots_;
  // Greatest common divisor of allocation sizes (bytes) per memory space.
  std::unordered_map<MemorySpace, uint64_t> allocation_granularity_;
  std::unordered_map<MemorySpace, uint64_t> slot_alignments_;
  bool addressed_;
  Region* region_ = nullptr;
  const Var* peer_address_ = nullptr;
  std::optional<int> peer_id_;
  std::unordered_set<const Var*> peer_views_;
  std::deque<const Var*> outstanding_pops_;
  size_t peer_depth_ = 0;
  int peer_slot_bytes_ = 0;
  std::unordered_set<const Call*> pipe_alloc_calls_;
  int peer_reserve_bytes_ = 0;
  FunctionType core_;
  std::pair<ReturnStmtPtr, ReturnStmtPtr> lane_returns_;
  const std::vector<TypePtr>& return_types_;
  BufferViewAnalysis views_;
  BufferIndexedAnalysis indexed_;
  BufferTupleResults tuples_;
  std::unordered_map<const Var*, int64_t> scalar_multiples_;
  std::unordered_map<const Expr*, int64_t> expression_multiples_;
  std::unordered_map<const Var*, TileTypePtr> window_parents_;
  std::unordered_map<const Var*, ParamDirection> directions_;
  std::unordered_map<const Var*, VarPtr> tensor_aliases_;
  std::unordered_map<const Var*, VarPtr> matrix_aliases_;
  std::unordered_set<const Type*> checked_types_;
  std::unordered_map<const Expr*, TypePtr> assigned_slot_types_;
};

FunctionPtr SelectBufferFunction(const FunctionPtr& function, bool device_helper) {
  if (!IsInCoreType(function->func_type_) || function->ir_stage_ == FunctionIRStage::Buffer ||
      function->HasAttr(kAttrBufferIrSelected)) {
    return function;
  }
  BufferKernelSupport support(function);
  const auto* context = PassContext::Current();
  const auto* backend =
      context ? context->TryGetBackend()
              : (backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr);
  const auto* buffer_ir = backend ? backend->GetExtension<backend::AscendBufferIrSpec>() : nullptr;
  support.supported = !device_helper && (!context || context->GetEnableBufferIR()) && buffer_ir != nullptr &&
                      buffer_ir->supports_selection;
  for (size_t i = 0; i < function->params_.size(); ++i) {
    const auto& param = function->params_[i];
    if (cross_core_pipe::IsGMPipeWorkspaceParameter(*function, i)) {
      support.workspace = param.get();
      continue;
    }
    // Device Tile parameters still require a separate helper ABI.
    if (!As<TensorType>(param->GetType()) && !As<ScalarType>(param->GetType())) support.supported = false;
    support.CheckType(param->GetType());
  }
  for (const auto& type : function->return_types_) {
    if (!As<TensorType>(type)) support.supported = false;
  }
  support.VisitStmt(function->body_);
  if (support.supported && support.HasSlotFamilies()) {
    // The selected kernel must have a native representation for every slot.
    CanonicalSlotCollector slots;
    slots.VisitStmt(function->body_);
    support.supported = slots.unsupported_bases.empty() && support.HasAlignedSlotBases();
  }
  if (support.supported) support.supported = BufferValidAnalysis(function->body_).supported();
  support.supported &= !support.HasOutstandingPops() && (support.workspace != nullptr) == support.has_peer &&
                       (!(support.has_flag || support.has_lane_return) || support.has_peer);
  if (support.has_peer) {
    const auto* cross_core = backend ? backend->GetExtension<backend::AscendCrossCoreSpec>() : nullptr;
    support.supported &= cross_core && cross_core->supports_local_pipe_depth &&
                         (support.has_pop || support.has_push) &&
                         GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS;
  }
  auto selected = std::make_shared<Function>(*function);
  selected->attrs_.emplace_back(
      kAttrBufferIrSelected, support.supported && (support.has_load || support.has_fill || support.has_pop) &&
                                 (support.has_store || support.has_push));
  return selected;
}

// A GM-shaped function called from device code is still a helper, not a
// separately dispatched kernel. Keep both caller and callee out of this rollout.
class DeviceHelperCollector : public IRVisitor {
 public:
  std::unordered_set<std::string> callees;

  std::unordered_set<std::string> imports;
  bool peer = false;

 protected:
  void VisitVarLike_(const VarPtr&) override {}
  void VisitExpr_(const CallPtr& call) override {
    peer |= cross_core_pipe::IsNativePeerSetup(call) || op_predicates::IsTPush(call) ||
            op_predicates::IsTPop(call) || op_predicates::IsTFree(call);
    if (IsOp(call, "system.import_peer_buffer")) {
      imports.insert(call->GetKwarg<std::string>("peer_func", ""));
    } else if (IsOp(call, "tile.alloc") && call->GetKwarg<bool>("is_remote", false)) {
      const auto peer_func = call->GetKwarg<std::string>("peer_func", "");
      if (!peer_func.empty()) {
        peer = true;
        imports.insert(peer_func);
      }
    }
    Collect(call);
  }
  void VisitExpr_(const SubmitPtr& submit) override {
    Collect(submit);
    for (const auto& dep : submit->deps_) VisitExpr(dep);
    for (const auto& dep : submit->resource_deps_) VisitExpr(dep);
  }

 private:
  template <typename CallLike>
  void Collect(const CallLike& call) {
    if (auto global = As<GlobalVar>(call->op_)) callees.insert(global->name_);
    for (const auto& arg : call->args_) VisitExpr(arg);
  }
};

ProgramPtr SelectBufferFunctions(const ProgramPtr& program) {
  std::map<std::string, DeviceHelperCollector> inventories;
  std::unordered_set<std::string> helpers;
  for (const auto& [global, function] : program->functions_) {
    if (IsInCoreType(function->func_type_) || function->func_type_ == FunctionType::Group) {
      auto& inventory = inventories[function->name_];
      inventory.VisitStmt(function->body_);
      if (IsInCoreType(function->func_type_)) {
        helpers.insert(inventory.callees.begin(), inventory.callees.end());
      }
    }
  }
  std::map<std::string, FunctionPtr> selected;
  std::map<std::string, std::vector<std::string>> neighbors;
  std::unordered_set<std::string> refused;
  const auto link = [&](const auto& a, const auto& b) {
    neighbors[a].push_back(b);
    neighbors[b].push_back(a);
  };
  for (const auto& [global, function] : program->functions_) {
    const auto& name = function->name_;
    selected[name] = SelectBufferFunction(function, helpers.count(name) != 0);
    const auto found = inventories.find(name);
    if (found == inventories.end()) {
      continue;
    }
    const auto& unit = found->second;
    if (unit.peer) {
      if (!selected[name]->GetAttr<bool>(kAttrBufferIrSelected, false)) {
        refused.insert(name);
      }
      for (const auto& peer : unit.imports) {
        if (!inventories.count(peer) || !inventories.at(peer).peer) {
          refused.insert(name);
        } else {
          link(name, peer);
        }
      }
    }
    if (function->func_type_ == FunctionType::Group &&
        std::any_of(unit.callees.begin(), unit.callees.end(), [&](const auto& member) {
          const auto it = inventories.find(member);
          return it != inventories.end() && it->second.peer;
        })) {
      for (const auto& member : unit.callees) {
        link(name, member);
      }
    }
  }
  // PTO emits a Group and all its device members as one module. A fallback
  // must reach every connected member, including an endpoint shared by groups.
  for (const auto& [name, edges] : neighbors) {
    const auto it = selected.find(name);
    if (it == selected.end() ||
        (IsInCoreType(it->second->func_type_) && it->second->ir_stage_ != FunctionIRStage::Buffer &&
         !it->second->GetAttr<bool>(kAttrBufferIrSelected, false))) {
      refused.insert(name);
    }
  }
  std::vector<std::string> pending(refused.begin(), refused.end());
  while (!pending.empty()) {
    const auto name = pending.back();
    pending.pop_back();
    for (const auto& peer : neighbors[name]) {
      if (refused.insert(peer).second) {
        pending.push_back(peer);
      }
    }
  }
  std::vector<FunctionPtr> functions;
  for (const auto& [global, original] : program->functions_) {
    auto function = selected.at(original->name_);
    if (refused.count(original->name_) && function != original &&
        function->GetAttr<bool>(kAttrBufferIrSelected, false)) {
      auto fallback = std::make_shared<Function>(*original);
      fallback->attrs_.emplace_back(kAttrBufferIrSelected, false);
      function = fallback;
    }
    functions.push_back(function);
  }
  return std::make_shared<Program>(functions, program->name_, program->span_);
}

}  // namespace

namespace pass {

Pass SelectBufferIRFunctions() {
  return CreateProgramPass(SelectBufferFunctions, "SelectBufferIRFunctions",
                           kSelectBufferIRFunctionsProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
