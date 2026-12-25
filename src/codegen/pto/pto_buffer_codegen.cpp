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

#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_kernel_abi.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/backend/common/pto_native_ops.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/multi_buffer_geometry.h"
#include "pypto/ir/transforms/utils/slot_index_qualification.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/backend/ascend/pto_ops_internal.h"
#include "src/codegen/pto/buffer_emitter.h"
#include "src/codegen/pto/pto_function_state.h"
#include "src/codegen/pto/pto_scalar_floor_div_mod_plan.h"
#include "src/codegen/pto/pto_tensor_view_plan.h"

namespace pypto {
namespace codegen {
namespace {

using ir::As;

// BufferType is already a physical descriptor; no logical shape, layout, or
// packing is inferred. Vec descriptors are dense row-major or FP32 reduction
// column vectors; Mat/Left/Right/Acc
// descriptors carry their resolved fractal layout and must be whole boxes.
std::string BufferTypeString(const ir::BufferTypePtr& type, const ir::Span& span) {
  CHECK_SPAN(type->shape_.size() == 1 || type->shape_.size() == 2, span)
      << "Direct Buffer IR codegen supports only rank-1 or rank-2 buffers";
  const auto space = type->memory_space_;
  if (backend::IsMatrixBufferSpace(space)) {
    CHECK_SPAN(type->shape_.size() == 2 && backend::IsMatrixBufferDtype(space, type->dtype_) &&
                   type->pad_ == ir::PadValue::null,
               span)
        << "Direct Buffer IR codegen requires unpadded rank-2 FP16/BF16/FP32/INT8 cube operands or "
           "FP32/INT32 "
           "accumulators in "
        << ir::MemorySpaceToString(space);
  } else if (!backend::IsColumnVectorBuffer(type)) {
    CHECK_SPAN(space == ir::MemorySpace::Vec &&
                   (backend::IsDenseBufferTransferDtype(type->dtype_) || type->dtype_ == DataType::UINT8 ||
                    type->dtype_ == DataType::INT16 || type->dtype_ == DataType::UINT32) &&
                   type->blayout_ == ir::TileLayout::row_major &&
                   type->slayout_ == ir::TileLayout::none_box && type->fractal_ == 512 &&
                   type->pad_ == ir::PadValue::null && type->compact_ == ir::CompactMode::null,
               span)
        << "Direct Buffer IR codegen currently requires dense row-major Vec "
           "FP16/BF16/FP32/INT32/INT16/UINT8/UINT32 "
           "buffers "
           "with fractal=512, no padding, and no compact mode";
  }
  const bool vector = type->shape_.size() == 1;
  const int64_t rows = vector ? 1 : type->shape_[0];
  const int64_t cols = type->shape_.back();
  const int64_t valid_rows = vector ? 1 : type->valid_shape_[0];
  const int64_t valid_cols = type->valid_shape_.back();
  TileTypeComponents components;
  components.rows = rows;
  components.cols = cols;
  components.slayout = type->slayout_;
  components.fractal = type->fractal_;
  CheckBoxedTileExtents(type->dtype_, space, components, &span);
  return FormatTileBufTypeString(MemorySpaceToMLIR(space), DataTypeToMLIR(type->dtype_), rows, cols,
                                 type->blayout_, type->slayout_, type->fractal_, type->pad_, type->compact_,
                                 valid_rows, valid_cols, valid_rows == -1, valid_cols == -1);
}

void CheckBufferTensorParameter(const ir::TensorTypePtr& tensor, const ir::Span& span) {
  CHECK_SPAN(tensor->shape_.size() == 2 && (backend::IsDenseBufferTransferDtype(tensor->dtype_) ||
                                            backend::IsCubeOperandDtype(tensor->dtype_)),
             span)
      << "Direct Buffer IR GM parameters currently require rank-2 FP16/BF16/FP32/INT32/INT8 tensors";
  auto rows = As<ir::ConstInt>(tensor->shape_[0]);
  auto cols = As<ir::ConstInt>(tensor->shape_[1]);
  CHECK_SPAN(rows && cols && rows->value_ > 0 && cols->value_ > 1, span)
      << "Direct Buffer IR GM parameters currently require static physical shapes with columns > 1";
  if (tensor->tensor_view_) {
    const auto& view = *tensor->tensor_view_;
    CHECK_SPAN(view.layout == ir::TensorLayout::ND && view.pad == ir::PadValue::null, span)
        << "Direct Buffer IR GM parameters currently require unpadded ND layout";
    if (!view.stride.empty()) {
      CHECK_SPAN(view.stride.size() == 2, span)
          << "Direct Buffer IR GM parameters require rank-2 packed strides";
      auto row_stride = As<ir::ConstInt>(view.stride[0]);
      auto col_stride = As<ir::ConstInt>(view.stride[1]);
      CHECK_SPAN(row_stride && col_stride && row_stride->value_ == cols->value_ && col_stride->value_ == 1,
                 span)
          << "Direct Buffer IR GM parameters currently require packed row-major strides";
    }
  }
}

class BufferFunctionDetector : public ir::IRVisitor {
 public:
  bool found = false;

  void VisitFunction(const ir::FunctionPtr& function) override {
    for (const auto& type : function->return_types_) VisitType(type);
    IRVisitor::VisitFunction(function);
  }

  void VisitExpr(const ir::ExprPtr& expr) override {
    if (!expr) return;
    VisitType(expr->GetType());
    IRVisitor::VisitExpr(expr);
  }

  void VisitStmt(const ir::StmtPtr& stmt) override {
    // The default visitor omits For attrs and some scope kinds' attrs. A
    // buffer referenced only there must still select representation validation
    // rather than silently disappearing through the legacy emitter.
    if (auto scope = As<ir::ScopeStmt>(stmt)) VisitAttrs(scope->attrs_);
    if (auto loop = As<ir::ForStmt>(stmt)) VisitAttrs(loop->attrs_);
    IRVisitor::VisitStmt(stmt);
  }

 protected:
  void VisitVarLike_(const ir::VarPtr&) override {}

  [[nodiscard]] bool ShouldVisitScopeAttr(const std::string&) const override { return false; }

  void VisitExpr_(const ir::CallPtr& call) override {
    VisitAttrs(call->kwargs_);
    if (!call->op_) {
      found = true;
      IRVisitor::VisitExpr_(call);
      return;
    }
    const auto& registry = ir::OpRegistry::GetInstance();
    const auto& name = call->op_->name_;
    if (!As<ir::GlobalVar>(call->op_)) {
      // Include malformed buffer-family calls so the representation verifier
      // diagnoses them instead of falling through the legacy Tile emitter.
      found |= name.rfind("buffer.", 0) == 0 ||
               (registry.IsRegistered(name) && registry.GetEntry(name).GetIRStage() == ir::OpIRStage::Buffer);
    }
    IRVisitor::VisitExpr_(call);
  }

  void VisitExpr_(const ir::SubmitPtr& submit) override {
    VisitAttrs(submit->kwargs_);
    IRVisitor::VisitExpr_(submit);
  }

 private:
  void VisitType(const ir::TypePtr& type) {
    if (!type || !visited_types_.insert(type.get()).second) return;
    found |= As<ir::BufferType>(type) != nullptr || As<ir::MultiBufferType>(type) != nullptr;
    if (auto tuple = As<ir::TupleType>(type)) {
      for (const auto& element : tuple->types_) VisitType(element);
    } else {
      ir::var_collectors::VisitTypeExprFields(*this, type);
      if (auto tensor = ir::AsTensorTypeLike(type); tensor && tensor->memref_ && *tensor->memref_) {
        const auto& memref = *tensor->memref_;
        if (visited_memrefs_.insert(memref.get()).second) {
          VisitExpr(memref->base_);
          VisitExpr(memref->byte_offset_);
        }
      }
    }
  }

  void VisitAttrs(const std::vector<std::pair<std::string, std::any>>& attrs) {
    for (const auto& [key, value] : attrs) {
      ir::ForEachAttrExpr(value, [this](const ir::ExprPtr& expr) { VisitExpr(expr); });
    }
  }

  std::unordered_set<const ir::Type*> visited_types_;
  std::unordered_set<const ir::MemRef*> visited_memrefs_;
};

// One additional walk rejects unsupported native recipes before emission. The
// representation verifier separately owns SSA, dominance, and op contracts.
class BufferEmissionPreflight : public ir::IRVisitor {
 public:
  bool has_slots = false;
  bool has_peer = false;
  bool has_flags = false;
  const ir::Var* workspace = nullptr;
  explicit BufferEmissionPreflight(ir::FunctionPtr function, bool conversion_supported,
                                   const backend::Backend* backend)
      : function_(std::move(function)),
        lane_returns_(ir::cross_core_pipe::TerminalPeerLaneReturns(function_)),
        conversion_supported_(conversion_supported),
        backend_(backend) {
    for (size_t i = 0; i < function_->params_.size(); ++i) {
      if (auto tensor = As<ir::TensorType>(function_->params_[i]->GetType())) {
        if (ir::cross_core_pipe::IsGMPipeWorkspaceParameter(*function_, i)) {
          workspace = function_->params_[i].get();
          continue;
        }
        CheckBufferTensorParameter(tensor, function_->params_[i]->span_);
        tensor_parameters_.emplace(function_->params_[i].get(), function_->param_directions_[i]);
      }
    }
    for (const auto& result_type : function_->return_types_) {
      CHECK_SPAN(As<ir::TensorType>(result_type), function_->span_)
          << "Direct Buffer IR codegen supports only normalized GM tensor parameter returns";
    }
  }

  void CheckReturns() const {
    CHECK_SPAN((!workspace && !has_flags) || has_peer, function_->span_)
        << "Buffer GM pipe workspace requires peer transport";
    CHECK_SPAN(function_->return_types_.empty() || returned_ || lane_returns_.first, function_->span_)
        << "Direct Buffer IR function results require a final normalized GM tensor return";
  }

  void VisitExpr(const ir::ExprPtr& expr) override {
    if (!expr) return;
    // The inherited visitor has default traversal-only handlers as well as
    // native scalar emitters. Reject those traversal-only kinds explicitly.
    using ir::ObjectKind;
    switch (expr->GetKind()) {
      case ObjectKind::Var:
      case ObjectKind::IterArg:
      case ObjectKind::ConstInt:
      case ObjectKind::ConstFloat:
      case ObjectKind::ConstBool:
      case ObjectKind::Call:
      case ObjectKind::MakeTuple:
      case ObjectKind::Add:
      case ObjectKind::Sub:
      case ObjectKind::Mul:
      case ObjectKind::FloorDiv:
      case ObjectKind::FloorMod:
      case ObjectKind::FloatDiv:
      case ObjectKind::Min:
      case ObjectKind::Max:
      case ObjectKind::Eq:
      case ObjectKind::Ne:
      case ObjectKind::Lt:
      case ObjectKind::Le:
      case ObjectKind::Gt:
      case ObjectKind::Ge:
      case ObjectKind::Cast:
      case ObjectKind::And:
      case ObjectKind::Or:
      case ObjectKind::Xor:
      case ObjectKind::BitAnd:
      case ObjectKind::BitOr:
      case ObjectKind::BitXor:
      case ObjectKind::BitShiftLeft:
      case ObjectKind::BitShiftRight:
      case ObjectKind::Not:
      case ObjectKind::Neg:
      case ObjectKind::Abs:
      case ObjectKind::BitNot:
        break;
      default:
        CHECK_SPAN(false, expr->span_)
            << "Expression '" << expr->TypeName() << "' is not supported by direct Buffer IR codegen";
    }
    if (auto type = As<ir::BufferType>(expr->GetType())) {
      if (!ir::IsOp(As<ir::Call>(expr), "buffer.peer_reserve") &&
          !peer_reserves_.count(ir::AsVarLike(expr).get()) && descriptors_.insert(type.get()).second) {
        BufferTypeString(type, expr->span_);
      }
    }
    if (auto multi = As<ir::MultiBufferType>(expr->GetType())) {
      has_slots = true;
      const auto space = multi->element_type_->memory_space_;
      CHECK_SPAN(multi->slot_count_ <= ir::kMaxRotatingSlots && ir::IsMultiBufferSpace(space), expr->span_)
          << "Direct Buffer multi-buffer emission requires at most 16 slots in Vec, Mat or Acc";
      BufferTypeString(multi->element_type_, expr->span_);
      const auto bytes = backend::PhysicalBufferBytes(multi->element_type_);
      const auto alignment = backend_->GetMemAlignment(space);
      CHECK_SPAN(multi->slot_count_ == 1 || (bytes && alignment > 0 && *bytes % alignment == 0), expr->span_)
          << "Direct Buffer multi-buffer requires native-aligned physical slot stride";
    }
    CHECK_SPAN(!As<ir::Submit>(expr) && !As<ir::TupleGetItemExpr>(expr), expr->span_)
        << "Direct Buffer IR codegen does not yet support task submissions or tuple projections";
    IRVisitor::VisitExpr(expr);
  }

  void VisitControlFlowBody(const ir::ControlFlowBodyPtr& body) override {
    CheckScalarRegionValues(body->yield_values_, body->yield_span_);
    IRVisitor::VisitControlFlowBody(body);
  }

  void VisitStmt(const ir::StmtPtr& stmt) override {
    if (!stmt) return;
    CHECK_SPAN(!returned_, stmt->span_) << "Direct Buffer IR codegen requires return to end the function";
    const bool region = As<ir::IfStmt>(stmt) || As<ir::ForStmt>(stmt) || As<ir::WhileStmt>(stmt);
    CHECK_SPAN(region || As<ir::SeqStmts>(stmt) || As<ir::AssignStmt>(stmt) || As<ir::EvalStmt>(stmt) ||
                   As<ir::ReturnStmt>(stmt),
               stmt->span_)
        << "Statement '" << stmt->TypeName() << "' is not supported by direct Buffer IR codegen";
    if (auto ret = As<ir::ReturnStmt>(stmt)) {
      CHECK_SPAN(depth_ == 0 || ret == lane_returns_.first || ret == lane_returns_.second, ret->span_)
          << "Direct Buffer IR codegen supports only a final function return";
      CHECK_SPAN(ret->value_.size() == function_->return_types_.size(), ret->span_)
          << "Direct Buffer IR return values must match the declared GM tensor results";
      for (size_t i = 0; i < ret->value_.size(); ++i) {
        auto value = ir::AsVarLike(ret->value_[i]);
        // A pipe workspace is a raw pointer for transport, but it is still a
        // writable tensor parameter in the function's return contract.
        CHECK_SPAN(value && (value.get() == workspace || tensor_parameters_.count(value.get()) != 0) &&
                       ir::structural_equal(ir::CloneTypeWithoutMemRef(value->GetType()),
                                            ir::CloneTypeWithoutMemRef(function_->return_types_[i])),
                   ret->span_)
            << "Direct Buffer IR returns must be normalized GM tensor parameters";
      }
      returned_ = depth_ == 0;
    }
    if (auto assign = As<ir::AssignStmt>(stmt)) {
      if (ir::IsOp(As<ir::Call>(assign->value_), "buffer.peer_reserve")) {
        peer_reserves_.insert(assign->var_.get());
      }
      CHECK_SPAN(As<ir::BufferType>(assign->var_->GetType()) ||
                     As<ir::MultiBufferType>(assign->var_->GetType()) ||
                     As<ir::ScalarType>(assign->var_->GetType()),
                 assign->span_)
          << "Direct Buffer IR codegen supports only scalar or buffer assignments";
    }
    if (auto branch = As<ir::IfStmt>(stmt)) CheckScalarRegionValues(branch->return_vars_, stmt->span_);
    if (auto loop = As<ir::WhileStmt>(stmt)) {
      CheckScalarRegionValues(loop->iter_args_, stmt->span_);
      CheckScalarRegionValues(loop->return_vars_, stmt->span_);
    }
    if (auto loop = As<ir::ForStmt>(stmt)) {
      CheckScalarRegionValues(loop->iter_args_, stmt->span_);
      CheckScalarRegionValues(loop->return_vars_, stmt->span_);
      CHECK_SPAN(ir::GetScalarDtype(loop->loop_var_) == DataType::INDEX, loop->span_)
          << "Direct Buffer IR codegen requires an INDEX for-loop induction variable";
      for (const auto& bound : {loop->start_, loop->stop_, loop->step_}) {
        const auto dtype = ir::GetScalarDtype(bound);
        CHECK_SPAN(dtype == DataType::INDEX || dtype.IsSignedInt(), bound->span_)
            << "Direct Buffer IR codegen requires INDEX or signed integer for-loop bounds";
      }
      const auto step = ir::transform_utils::EvalConstInt(loop->step_);
      CHECK_SPAN(step && *step > 0, loop->step_->span_)
          << "Direct Buffer IR codegen requires a provably positive constant for-loop step; "
             "rewrite the loop with a positive constant step before emission";
    }
    const bool loop_scope = As<ir::ForStmt>(stmt) || As<ir::WhileStmt>(stmt);
    if (loop_scope) {
      loop_slots_.EnterLoop();
    }
    if (region) ++depth_;
    IRVisitor::VisitStmt(stmt);
    if (region) --depth_;
    if (loop_scope) {
      loop_slots_.ExitLoop();
    }
  }

 protected:
  void VisitBinaryExpr_(const ir::BinaryExprPtr& expr) override {
    CheckSignedArithmetic(expr);
    CheckSignedArithmetic(expr->left_);
    CheckSignedArithmetic(expr->right_);
    IRVisitor::VisitBinaryExpr_(expr);
  }

  void VisitUnaryExpr_(const ir::UnaryExprPtr& expr) override {
    if (As<ir::Cast>(expr)) {
      const auto source = ir::GetScalarDtype(expr->operand_);
      const auto target = ir::GetScalarDtype(expr);
      // The inherited emitter supports BOOL/index -> unsigned and same-width
      // integer bitcasts. Other unsigned casts need a separate native recipe.
      CHECK_SPAN((!source.IsUnsignedInt() && !target.IsUnsignedInt()) || source == DataType::INDEX ||
                     source == DataType::BOOL || source == target ||
                     (!source.IsFloat() && target != DataType::INDEX && !target.IsFloat() &&
                      source.GetBit() == target.GetBit()),
                 expr->span_)
          << "Unsigned scalar cast is not supported by direct Buffer IR codegen; "
             "pass unsigned address/valid operands directly to buffer operations";
    } else {
      CheckSignedArithmetic(expr);
      CheckSignedArithmetic(expr->operand_);
    }
    IRVisitor::VisitUnaryExpr_(expr);
  }

  void VisitExpr_(const ir::CallPtr& call) override {
    if (ir::IsOp(call, "system.set_flag") || ir::IsOp(call, "system.wait_flag")) {
      has_flags = true;
      IRVisitor::VisitExpr_(call);
      return;
    }
    if (ir::cross_core_pipe::IsBufferPeerOperation(call) || ir::cross_core_pipe::IsNativePeerSetup(call)) {
      has_peer = true;
      CHECK_SPAN(backend_->RequireExtension<backend::AscendCrossCoreSpec>().supports_local_pipe_depth,
                 call->span_)
          << "Buffer peer transport requires local pipe support";
      const bool push = ir::IsOp(call, "buffer.peer_push");
      if (push || ir::IsOp(call, "buffer.peer_pop")) {
        const auto type = As<ir::BufferType>(push ? call->args_[0]->GetType() : call->GetType());
        const auto valid = As<ir::MakeTuple>(call->args_[1]);
        const auto row = ir::transform_utils::EvalConstInt(valid->elements_[0]);
        const auto col = ir::transform_utils::EvalConstInt(valid->elements_[1]);
        CHECK_SPAN(
            type->shape_.size() == 2 &&
                type->memory_space_ == (push ? ir::MemorySpace::Acc : ir::MemorySpace::Vec) &&
                ((row == type->shape_[0] && col == type->shape_[1]) || (!push && row == 0 && col == 0)),
            call->span_)
            << "Direct Buffer FIFO supports full C2V payloads and empty vector replay lanes";
      }
      IRVisitor::VisitExpr_(call);
      return;
    }
    if (backend::FindBufferConversionRecipe(call->op_->name_) ||
        backend::FindBufferIndexedRecipe(call->op_->name_)) {
      CHECK_SPAN(conversion_supported_, call->span_)
          << "Direct Buffer cast/compare/select and indexed operations currently supports A2/A3 only";
    }
    const auto* recipe = backend::FindBufferElementwiseRecipe(call->op_->name_);
    CHECK_SPAN(recipe || backend::FindBufferAxisRecipe(call->op_->name_) ||
                   backend::FindBufferConversionRecipe(call->op_->name_) ||
                   backend::FindBufferIndexedRecipe(call->op_->name_) || ir::IsOp(call, "buffer.alloc") ||
                   ir::IsOp(call, "buffer.alloc_multi") || ir::IsOp(call, "buffer.slot") ||
                   ir::IsOp(call, "buffer.copy") || ir::IsOp(call, "buffer.subview") ||
                   ir::IsOp(call, "buffer.reshape") || ir::IsOp(call, "buffer.load") ||
                   ir::IsOp(call, "buffer.store") || ir::IsOp(call, "buffer.set_validshape") ||
                   ir::IsOp(call, "buffer.get_block_idx") || ir::IsOp(call, "buffer.get_block_num") ||
                   ir::IsOp(call, "buffer.get_subblock_idx") || ir::IsOp(call, "buffer.matmul") ||
                   ir::IsOp(call, "buffer.matmul_acc") || ir::IsOp(call, "buffer.extract") ||
                   ir::IsOp(call, "buffer.transpose"),
               call->span_)
        << "Operation '" << call->op_->name_ << "' is not supported by direct Buffer IR codegen";
    if (ir::IsOp(call, "buffer.alloc_multi") && call->args_.size() == 2) {
      const auto multi = As<ir::MultiBufferType>(call->GetType());
      const auto alignment = backend_->GetMemAlignment(multi->element_type_->memory_space_);
      const auto address = As<ir::ConstInt>(call->args_[1]);
      CHECK_SPAN(multi->slot_count_ == 1 ||
                     (address && alignment > 0 && static_cast<uint64_t>(address->value_) % alignment == 0),
                 call->span_)
          << "Direct Buffer multi-buffer requires a proved native-aligned allocation base";
    }
    if (ir::IsOp(call, "buffer.slot")) {
      const auto group = ir::AsVarLike(call->args_[0]);
      CHECK_SPAN(loop_slots_.Allows(group.get(), call->args_[1]), call->span_)
          << "Direct Buffer multi-buffer cannot represent distinct co-live loop slots";
    }
    if (ir::IsOp(call, "buffer.load") || ir::IsOp(call, "buffer.store")) {
      const bool load = ir::IsOp(call, "buffer.load");
      const auto buffer = As<ir::BufferType>(call->args_[load ? 3 : 0]->GetType());
      CHECK_SPAN(!backend::IsColumnVectorBuffer(buffer), call->span_)
          << "Direct Buffer IR GM transfers do not support reduction column vectors";
      auto tensor = ir::AsVarLike(call->args_[load ? 0 : 3]);
      auto parameter = tensor_parameters_.find(tensor.get());
      CHECK_SPAN(parameter != tensor_parameters_.end(), call->span_)
          << "Direct Buffer IR GM transfers currently require a tensor parameter operand";
      CHECK_SPAN(
          load ? parameter->second != ir::ParamDirection::Out : parameter->second != ir::ParamDirection::In,
          call->span_)
          << "Direct Buffer IR GM transfer conflicts with the tensor parameter direction";
    }
    if (ir::IsOp(call, "buffer.set_validshape")) {
      const auto type = As<ir::BufferType>(call->args_[0]->GetType());
      // PTOAS mutates both native valid fields. A fixed field, including the
      // implicit row of rank-1 buffers, has no mutable runtime counterpart.
      CHECK_SPAN(type->valid_shape_.size() == 2 && type->valid_shape_[0] == -1 && type->valid_shape_[1] == -1,
                 call->span_)
          << "Direct Buffer IR set_validshape requires a rank-2 buffer with both valid dimensions dynamic";
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  template <typename T>
  static void CheckScalarRegionValues(const std::vector<T>& values, const ir::Span& span) {
    for (const auto& value : values) {
      CHECK_SPAN(As<ir::ScalarType>(value->GetType()), span)
          << "Direct Buffer IR codegen currently supports only scalar region results and carries";
    }
  }

  static void CheckSignedArithmetic(const ir::ExprPtr& expr) {
    CHECK_SPAN(!ir::GetScalarDtype(expr).IsUnsignedInt(), expr->span_)
        << "Unsigned scalar arithmetic is not supported by direct Buffer IR codegen; "
           "use INDEX or signed integer arithmetic";
  }

  bool returned_ = false;
  size_t depth_ = 0;
  ir::BufferLoopSlotUses loop_slots_;
  ir::FunctionPtr function_;
  std::pair<ir::ReturnStmtPtr, ir::ReturnStmtPtr> lane_returns_;
  bool conversion_supported_;
  const backend::Backend* backend_;
  std::unordered_map<const ir::Var*, ir::ParamDirection> tensor_parameters_;
  std::unordered_set<const ir::Var*> peer_reserves_;
  std::unordered_set<const ir::BufferType*> descriptors_;
};

}  // namespace

BufferIREmitter::BufferIREmitter(PTOCodegen& cg) : cg_(cg) {}

void BufferIREmitter::Reset() { active_ = false; }

bool BufferIREmitter::UsesBufferIR(const ir::FunctionPtr& func) {
  if (func->ir_stage_ == ir::FunctionIRStage::Buffer) {
    return true;
  }
  // Transitional compatibility for manually constructed, unmarked Buffer IR.
  BufferFunctionDetector detector;
  detector.VisitFunction(func);
  return detector.found;
}

void BufferIREmitter::GenerateFunction(const ir::FunctionPtr& func) {
  struct ActiveScope {
    bool& active;
    const bool previous;
    ~ActiveScope() { active = previous; }
  } active_scope{active_, std::exchange(active_, true)};

  auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{func}, "BufferCodegen", func->span_);
  std::vector<Diagnostic> diagnostics;
  ir::CreateBufferIRPropertyVerifier()->Verify(program, diagnostics);
  for (const auto& diagnostic : diagnostics) {
    CHECK_SPAN(diagnostic.severity != DiagnosticSeverity::Error, diagnostic.span)
        << "Invalid Buffer IR (" << diagnostic.rule_name << "): " << diagnostic.message;
  }
  for (const auto& param : func->params_) {
    CHECK_SPAN(As<ir::ScalarType>(param->GetType()) || As<ir::TensorType>(param->GetType()), param->span_)
        << "Direct Buffer IR codegen currently supports only scalar and ordinary GM tensor parameters; "
           "the device buffer-parameter ABI is not yet implemented";
  }
  const auto& target = cg_.GetBackend();
  const auto* buffer_ir = target.GetExtension<backend::AscendBufferIrSpec>();
  BufferEmissionPreflight preflight(
      func, buffer_ir != nullptr && buffer_ir->supports_conversion_and_indexed_ops, &target);
  preflight.VisitFunction(func);
  preflight.CheckReturns();
  std::set<const ir::Var*> raw_parameters;
  if (preflight.workspace) {
    raw_parameters.insert(preflight.workspace);
  }
  const auto parameters = PrepareEntryParameters(*func, /*buffer_ir=*/true, raw_parameters);

  auto& state = *cg_.fs_;
  state.Reset();
  auto& core = state.core;
  auto& stream = cg_.stream_;
  if (preflight.has_slots) {
    ir::CanonicalSlotCollector slots;
    slots.VisitFunction(func);
    CHECK_SPAN(slots.unsupported_bases.empty(), func->span_)
        << "Direct Buffer slot selection requires a bounded constant or a canonical nonnegative loop index";
    core.unsigned_slot_remainders = std::move(slots.remainders);
  }
  core.current_function = func;
  core.truncating_floor_div_mod = PrepareScalarFloorDivMod(func->body_, func->params_);
  cg_.PrepareProvenNonEmptyAccesses(func);
  stream << "  func.func @" << func->name_ << "(";
  for (size_t i = 0; i < parameters.abi_order.size(); ++i) {
    const auto& param = parameters.abi_order[i];
    const std::string name = "%arg" + std::to_string(i);
    core.used_ssa_names.insert(name.substr(1));
    cg_.BindVarToMlir(param, name);
    if (i != 0) {
      stream << ", ";
    }
    stream << name << ": ";
    if (auto tensor = As<ir::TensorType>(param->GetType())) {
      stream << "!pto.ptr<" << cg_.GetTypeString(tensor->dtype_) << ">";
      cg_.RegisterBasePtr(param, name);
      if (param.get() == preflight.workspace) {
        cg_.RecordGMSlotBufferSSA(name, tensor->dtype_);
      }
    } else {
      stream << cg_.GetTypeString(As<ir::ScalarType>(param->GetType())->dtype_);
    }
  }
  // The wrapper supplies SPMD identities after all user parameters.
  const auto abi = backend::AnalyzeAscendKernelAbi(func, target);
  bool has_parameters = !parameters.abi_order.empty();
  const auto append_identity = [&](std::string& binding, const char* name) {
    binding = std::string("%") + name;
    core.used_ssa_names.insert(name);
    if (has_parameters) {
      stream << ", ";
    }
    stream << binding << ": i32";
    has_parameters = true;
  };
  if (abi.uses_spmd_block_ops) {
    append_identity(state.abi.spmd_block_idx_arg, "__pypto_spmd_block_idx");
    append_identity(state.abi.spmd_block_num_arg, "__pypto_spmd_block_num");
  }
  if (abi.uses_subblock_param) {
    append_identity(state.abi.spmd_subblock_idx_arg, "__pypto_spmd_subblock_idx");
  }
  // Reserve every ABI name before assigning view names.
  for (const auto& view : parameters.views) {
    cg_.BindTensorView(view.parameter, cg_.NewNamedTemp(view.parameter->name_hint_ + "_view"));
  }
  stream << ")";
  if (func->func_type_ == ir::FunctionType::AIC) {
    stream << " attributes {pto.kernel_kind = #pto.kernel_kind<cube>}";
  } else if (func->func_type_ == ir::FunctionType::AIV) {
    stream << " attributes {pto.kernel_kind = #pto.kernel_kind<vector>}";
  }
  stream << " {\n";
  ++cg_.indent_level_;
  core.constants_indent = cg_.GetIndent();
  auto saved_stream = std::move(stream);
  stream = std::move(core.body_section);
  cg_.EmitMakeTensorViews(parameters.views);
  if (func->body_) {
    cg_.VisitStmt(func->body_);
  }
  const std::string body = stream.str();
  stream = std::move(saved_stream);
  stream << core.constants_section.str() << body << cg_.GetIndent() << "return\n";
  --cg_.indent_level_;
  stream << "  }\n";
}

std::string BufferIREmitter::BufferInsOutsClause(const std::vector<ir::ExprPtr>& inputs,
                                                 const ir::ExprPtr& destination,
                                                 const std::string& attributes) {
  return BufferInsOutsClause(inputs, std::vector<ir::ExprPtr>{destination}, attributes);
}

std::string BufferIREmitter::BufferInsOutsClause(const std::vector<ir::ExprPtr>& inputs,
                                                 const std::vector<ir::ExprPtr>& destinations,
                                                 const std::string& attributes) {
  const auto resolve = [this](const std::vector<ir::ExprPtr>& operands) {
    std::vector<std::pair<std::string, std::string>> values;
    values.reserve(operands.size());
    for (const auto& operand : operands) {
      values.emplace_back(cg_.GetExprAsCode(operand), "");
    }
    for (size_t i = 0; i < operands.size(); ++i) {
      values[i].second = cg_.GetExprTypeAnnotation(operands[i]);
    }
    return values;
  };
  // Resolve the two lists in order; formatting cannot discover or repair storage.
  const auto ins = resolve(inputs);
  const auto outs = resolve(destinations);
  return backend::pto_ops_detail::FormatInsOutsClause(ins, outs, attributes);
}

bool BufferIREmitter::TryEmitCall(const ir::CallPtr& call, const ir::VarPtr& result) {
  if (!active_ || !call) {
    return false;
  }
  const auto& registry = ir::OpRegistry::GetInstance();
  if (As<ir::GlobalVar>(call->op_) || !registry.IsRegistered(call->op_->name_) ||
      registry.GetEntry(call->op_->name_).GetIRStage() != ir::OpIRStage::Buffer) {
    return false;
  }
  PTOCodegen::SpanScope call_loc(&cg_, &call->span_);
  if (ir::IsOp(call, "buffer.peer_reserve") || ir::IsOp(call, "buffer.peer_pop")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Buffer receive storage requires an SSA result";
    const auto name = cg_.NewNamedTemp(result->name_hint_);
    cg_.BindVarToMlir(result, name);
    cg_.SetCurrentResultBuf(name);
    if (ir::IsOp(call, "buffer.peer_reserve")) {
      backend::pto_ops_detail::EmitPeerReserve(call, cg_);
    } else {
      const auto type = As<ir::BufferType>(result->GetType());
      cg_.RegisterTileBufType(name, BufferTypeString(type, call->span_));
      std::pair<std::string, std::string> valid;
      if (type->valid_shape_ != type->shape_) {
        const auto extents = As<ir::MakeTuple>(call->args_[1]);
        valid.first = cg_.EmitArithOperand(extents->elements_[0], "index");
        valid.second = cg_.EmitArithOperand(extents->elements_[1], "index");
      }
      backend::pto_ops_detail::EmitBufferPeerTransport(call, cg_, valid);
    }
    cg_.SetCurrentResultBuf("");
  } else if (ir::IsOp(call, "buffer.peer_reserve_addr")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Buffer reserve address requires an SSA result";
    cg_.BindVarToMlir(result, cg_.GetExprAsCode(call->args_[0]));
  } else if (ir::IsOp(call, "buffer.peer_push") || ir::IsOp(call, "buffer.peer_free")) {
    backend::pto_ops_detail::EmitBufferPeerTransport(call, cg_);
  } else if (ir::IsOp(call, "buffer.get_block_idx") || ir::IsOp(call, "buffer.get_block_num") ||
             ir::IsOp(call, "buffer.get_subblock_idx")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: Buffer SPMD query needs an SSA result";
    const std::string argument = ir::IsOp(call, "buffer.get_block_idx")   ? cg_.GetSpmdBlockIdxArgSSA()
                                 : ir::IsOp(call, "buffer.get_block_num") ? cg_.GetSpmdBlockNumArgSSA()
                                                                          : cg_.GetSpmdSubblockIdxArgSSA();
    INTERNAL_CHECK_SPAN(!argument.empty(), call->span_)
        << "Internal error: Buffer SPMD query requires a kernel ABI parameter";
    const auto name = cg_.NewNamedTemp(result->name_hint_);
    cg_.Emit(name + " = arith.index_cast " + argument + " : i32 to index");
    cg_.BindVarToMlir(result, name);
  } else if (ir::IsOp(call, "buffer.alloc_multi")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: multi-buffer allocation needs an SSA result";
    const auto multi = As<ir::MultiBufferType>(result->GetType());
    INTERNAL_CHECK_SPAN(multi, call->span_) << "Internal error: multi-buffer allocation has wrong result";
    const std::string address = call->args_.size() == 2 ? cg_.EmitArithOperand(call->args_[1], "i64") : "";
    const std::string name = cg_.NewNamedTemp(result->name_hint_);
    const std::string element = BufferTypeString(multi->element_type_, call->span_);
    // A one-slot family is still useful to the analysis, but PTOAS's multi
    // descriptor requires count >= 2. Its unique slot is the ordinary allocation.
    const std::string descriptor =
        multi->slot_count_ == 1
            ? element
            : FormatMultiTileBufTypeString(element, static_cast<uint64_t>(multi->slot_count_));
    cg_.Emit(name + (multi->slot_count_ == 1 ? " = pto.alloc_tile" : " = pto.alloc_multi_tile") +
             (address.empty() ? "" : " addr = " + address) + " : " + descriptor);
    cg_.BindVarToMlir(result, name);
    cg_.RegisterTileBufType(name, descriptor);
  } else if (ir::IsOp(call, "buffer.slot")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: slot selection needs an SSA result";
    const auto multi = As<ir::MultiBufferType>(call->args_[0]->GetType());
    INTERNAL_CHECK_SPAN(multi, call->span_) << "Internal error: slot selection requires a multi-buffer";
    const std::string source = cg_.GetExprAsCode(call->args_[0]);
    const std::string element = BufferTypeString(multi->element_type_, call->span_);
    if (multi->slot_count_ == 1) {
      cg_.BindVarToMlir(result, source);
    } else {
      const std::string index = cg_.EmitArithOperand(call->args_[1], "index");
      const std::string name = cg_.NewNamedTemp(result->name_hint_);
      cg_.Emit(name + " = pto.multi_tile_get " + source + "[" + index +
               "] : " + FormatMultiTileBufTypeString(element, static_cast<uint64_t>(multi->slot_count_)) +
               " -> " + element);
      cg_.BindVarToMlir(result, name);
      cg_.RegisterTileBufType(name, element);
    }
  } else if (ir::IsOp(call, "buffer.alloc")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: buffer.alloc needs its explicit SSA result";
    const auto type = As<ir::BufferType>(result->GetType());
    INTERNAL_CHECK_SPAN(type, call->span_) << "Internal error: buffer.alloc result must be BufferType";
    const auto valid = As<ir::MakeTuple>(call->args_[0]);
    // Native allocation operands are present only for dynamic type dimensions.
    // Static extents (including the implicit row of a rank-1 buffer) live in
    // the immutable descriptor; supplying both representations is invalid PTO.
    std::vector<std::string> dimensions(2);
    size_t dynamic = 0;
    const size_t first_native_axis = 2 - type->shape_.size();
    for (size_t axis = 0; axis < type->valid_shape_.size(); ++axis) {
      if (type->valid_shape_[axis] == -1) {
        dimensions[first_native_axis + axis] = cg_.EmitArithOperand(valid->elements_[dynamic++], "index");
      }
    }
    const std::string address = call->args_.size() == 2 ? cg_.EmitArithOperand(call->args_[1], "i64") : "";
    const std::string name = cg_.NewNamedTemp(result->name_hint_);
    const std::string descriptor = BufferTypeString(type, call->span_);
    cg_.Emit(name + " = pto.alloc_tile" + (address.empty() ? "" : " addr = " + address) +
             (dimensions[0].empty() ? "" : " valid_row = " + dimensions[0]) +
             (dimensions[1].empty() ? "" : " valid_col = " + dimensions[1]) + " : " + descriptor);
    cg_.BindVarToMlir(result, name);
    cg_.RegisterTileBufType(name, descriptor);
  } else if (ir::IsOp(call, "buffer.subview") || ir::IsOp(call, "buffer.reshape")) {
    const auto type = As<ir::BufferType>(call->GetType());
    const std::string descriptor = BufferTypeString(type, call->span_);
    const std::string name = cg_.NewNamedTemp(result->name_hint_);
    const std::string source = cg_.GetExprAsCode(call->args_[0]);
    const std::string source_type = cg_.GetExprTypeAnnotation(call->args_[0]);
    if (ir::IsOp(call, "buffer.subview")) {
      const auto offsets = As<ir::MakeTuple>(call->args_[1]);
      const auto row = cg_.EmitArithOperand(offsets->elements_[0], "index");
      const auto col = cg_.EmitArithOperand(offsets->elements_[1], "index");
      // PTOAS types each result valid dimension from the explicit clause:
      // a constant operand for a static dimension, an SSA value for `?`.
      std::string valid;
      if (call->args_.size() == 3) {
        const auto extents = As<ir::MakeTuple>(call->args_[2]);
        valid = " valid [" + cg_.EmitArithOperand(extents->elements_[0], "index") + ", " +
                cg_.EmitArithOperand(extents->elements_[1], "index") + "]";
      }
      cg_.Emit(name + " = pto.subview " + source + "[" + row + ", " + col + "] sizes [" +
               std::to_string(type->shape_[0]) + ", " + std::to_string(type->shape_[1]) + "]" + valid +
               " : " + source_type + " -> " + descriptor);
    } else {
      cg_.Emit(name + " = pto.treshape " + source + " : " + source_type + " -> " + descriptor);
    }
    cg_.BindVarToMlir(result, name);
    cg_.RegisterTileBufType(name, descriptor);
  } else if (ir::IsOp(call, "buffer.set_validshape")) {
    const auto shape = As<ir::MakeTuple>(call->args_[1]);
    std::vector<std::string> dimensions;
    if (shape->elements_.size() == 1) {
      dimensions.push_back(cg_.GetOrEmitConstant(int64_t{1}, DataType::INDEX));
    }
    for (const auto& extent : shape->elements_) {
      dimensions.push_back(cg_.EmitArithOperand(extent, "index"));
    }
    cg_.Emit("pto.set_validshape " + cg_.GetExprAsCode(call->args_[0]) + ", " + dimensions[0] + ", " +
             dimensions[1] + " : " + cg_.GetExprTypeAnnotation(call->args_[0]));
  } else if (ir::IsOp(call, "buffer.load") || ir::IsOp(call, "buffer.store")) {
    const bool load = ir::IsOp(call, "buffer.load");
    const auto tensor = ir::AsVarLike(call->args_[load ? 0 : 3]);
    const auto buffer = call->args_[load ? 3 : 0];
    const auto offsets = As<ir::MakeTuple>(call->args_[1]);
    const auto extents = As<ir::MakeTuple>(call->args_[2]);
    if (ir::tile_view_semantics::HasZeroValidExtent(extents->elements_)) {
      return true;
    }
    std::vector<std::string> offset_values;
    std::vector<std::string> extent_values;
    for (const auto& offset : offsets->elements_) {
      offset_values.push_back(cg_.EmitArithOperand(offset, "index"));
    }
    for (const auto& extent : extents->elements_) {
      extent_values.push_back(cg_.EmitArithOperand(extent, "index"));
    }
    const auto type = As<ir::TensorType>(tensor->GetType());
    const std::string partition_type = backend::pto_ops_detail::MakePartitionTensorViewType(
        backend::pto_ops_detail::GetDimStrings(extents->elements_), cg_.GetTypeString(type->dtype_));
    // Cache the shared tensor view outside the guard so later accesses can
    // reuse it without referring to a value defined only in this branch.
    const auto tensor_view = cg_.GetOrCreateTensorView(tensor);
    const bool guarded =
        backend::pto_ops_detail::BeginNonEmptyRegion(call, extents->elements_, cg_, extent_values);
    const std::string partition = backend::pto_ops_detail::EmitPartitionViewPTO(
        tensor->name_hint_, tensor_view, cg_.GetTensorViewTypeString(type.get(), tensor_view), partition_type,
        offset_values, extent_values, cg_);
    const std::string buffer_operand = cg_.GetExprAsCode(buffer) + " : " + cg_.GetExprTypeAnnotation(buffer);
    const std::string tensor_operand = partition + " : " + partition_type;
    cg_.Emit(load ? "pto.tload ins(" + tensor_operand + ") outs(" + buffer_operand + ")"
                  : "pto.tstore ins(" + buffer_operand + ") outs(" + tensor_operand + ")");
    backend::pto_ops_detail::EndNonEmptyRegion(guarded, cg_);
  } else if (const auto* indexed = backend::FindBufferIndexedRecipe(call->op_->name_)) {
    if (indexed->compare) {
      // The complete scratch backing is an explicit effect operand. Native
      // TGATHER receives its mask view; the remaining scratch regions follow
      // that view in the same allocation, as checked by the Buffer verifier.
      const std::string mode = call->GetKwarg<int>("cmp_mode") == 0 ? "eq" : "gt";
      cg_.Emit(std::string(indexed->native_op) + " " +
               BufferInsOutsClause({call->args_[0], call->args_[1], call->args_[2]},
                                   std::vector<ir::ExprPtr>{call->args_[4], call->args_[5]}) +
               " {cmpMode = #pto<cmp " + mode +
               ">, offset = " + std::to_string(call->GetKwarg<int>("offset", 0)) + " : i32}");
    } else {
      cg_.Emit(std::string(indexed->native_op) + " " +
               BufferInsOutsClause({call->args_.begin(), call->args_.end() - 1}, call->args_.back()));
    }
  } else if (const auto* conversion = backend::FindBufferConversionRecipe(call->op_->name_)) {
    std::string attributes;
    using K = backend::BufferConversionKind;
    if (conversion->kind == K::Cast) {
      const auto mode = call->GetKwarg<int>("mode", 0);
      attributes = "{rmode = #pto<round_mode " + backend::pto_ops_detail::round_modes.at(mode) +
                   ">, satmode = #pto<saturation_mode OFF>}";
    } else if (conversion->kind == K::Compare || conversion->kind == K::CompareScalar) {
      attributes = "{cmpMode = #pto<cmp " +
                   backend::pto_ops_detail::cmp_modes.at(call->GetKwarg<int>("cmp_type")) + ">}";
    }
    cg_.Emit(
        std::string(conversion->native_op) + " " +
        BufferInsOutsClause({call->args_.begin(), call->args_.end() - 1}, call->args_.back(), attributes));
  } else if (ir::IsOp(call, "buffer.matmul") || ir::IsOp(call, "buffer.matmul_acc")) {
    cg_.CheckCubeInstruction(call, 0, 1);
    // The accumulating form names its destination as the running-sum input:
    // PTOAS requires ins(acc) and outs to be the same tile.
    const bool accumulate = ir::IsOp(call, "buffer.matmul_acc");
    std::vector<ir::ExprPtr> inputs{call->args_[0], call->args_[1]};
    if (accumulate) {
      inputs.insert(inputs.begin(), call->args_[2]);
    }
    cg_.Emit(std::string(accumulate ? "pto.tmatmul.acc " : "pto.tmatmul ") +
             BufferInsOutsClause(inputs, call->args_[2]) +
             FormatMatmulTf32Attr(
                 call, cg_.GetBackend().RequireExtension<backend::AscendTargetSpec>().supports_matmul_tf32));
  } else if (ir::IsOp(call, "buffer.extract")) {
    const std::string row = cg_.EmitArithOperand(call->args_[1], "index");
    const std::string col = cg_.EmitArithOperand(call->args_[2], "index");
    cg_.Emit("pto.textract ins(" + cg_.GetExprAsCode(call->args_[0]) + ", " + row + ", " + col + " : " +
             cg_.GetExprTypeAnnotation(call->args_[0]) + ", index, index) outs(" +
             cg_.GetExprAsCode(call->args_[3]) + " : " + cg_.GetExprTypeAnnotation(call->args_[3]) + ")");
  } else if (ir::IsOp(call, "buffer.transpose")) {
    cg_.Emit(std::string(backend::GetPtoNativeOpSpec("tile.transpose").native_op) + " " +
             BufferInsOutsClause({call->args_[0], call->args_[1]}, call->args_[2]));
  } else {
    const auto* recipe = backend::FindBufferElementwiseRecipe(call->op_->name_);
    const auto* axis_recipe = backend::FindBufferAxisRecipe(call->op_->name_);
    INTERNAL_CHECK_SPAN(recipe || axis_recipe || ir::IsOp(call, "buffer.copy"), call->span_)
        << "Internal error: missing preflighted buffer emitter for " << call->op_->name_;
    const size_t input_count = recipe ? recipe->inputs.size() : axis_recipe ? axis_recipe->InputCount() : 1;
    std::ostringstream line;
    line << (recipe        ? recipe->native_op
             : axis_recipe ? axis_recipe->native_op
                           : "pto.tmov")
         << " "
         << BufferInsOutsClause(
                {call->args_.begin(), call->args_.begin() + static_cast<std::ptrdiff_t>(input_count)},
                call->args_.back());
    if (recipe && recipe->precision != backend::BufferPrecisionKind::None &&
        call->GetKwarg<bool>("high_precision", false)) {
      line << backend::pto_ops_detail::FormatPrecisionAttribute(
          backend::BufferPrecisionAttributeName(recipe->precision));
      // Report the logical op, not `recipe->buffer_op`: the user wrote
      // `tile.div`, and lowering it through Buffer IR must not change what the
      // diagnostic names.
      cg_.WarnIfHighPrecisionIgnored(recipe->logical_op, recipe->native_op, call->span_);
    }
    cg_.Emit(line.str());
  }
  cg_.fs_->core.current_expr_value.clear();
  return true;
}

}  // namespace codegen
}  // namespace pypto
