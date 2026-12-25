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

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/normalize_stmt_structure.h"
#include "pypto/ir/transforms/utils/packed_fp4_cast.h"
#include "pypto/ir/transforms/utils/tile_conversion_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/utils/tile_layout.h"

namespace pypto {
namespace ir {

using tile_view_semantics::TileLayoutSpec;

namespace {

bool IsColumnVector(const TileTypePtr& tile) {
  return tile->shape_.size() == 2 && IsConstValue(tile->shape_[1], 1);
}

std::vector<ExprPtr> MakeRowVectorShape(const TileTypePtr& tile) {
  return {std::make_shared<ConstInt>(1, DataType::INDEX, Span::unknown()), tile->shape_[0]};
}

CallPtr Reshape(const ExprPtr& input, const std::vector<ExprPtr>& shape, const Span& span) {
  return OpRegistry::GetInstance().Create(
      "tile.reshape", {input, tile_conversion_utils::MakeShapeTuple(shape, span)}, {}, span);
}

CallPtr MoveWithinSpace(const ExprPtr& input, const TileTypePtr& tile, const TileLayoutSpec& layout,
                        const Span& span) {
  INTERNAL_CHECK_SPAN(tile->memory_space_.has_value(), span)
      << "ResolveBackendOpLayouts expects synthesized tile.move repairs to preserve memory space";
  return tile_layout::CreateMove(input, *tile->memory_space_, span, tile_layout::MoveOrder::From(layout));
}

struct InputRepair {
  size_t index;
  TileTypePtr tile;
  bool can_reshape;
};

struct LayoutRepairs {
  std::vector<InputRepair> inputs;
  bool restore_output = false;

  [[nodiscard]] bool Empty() const { return inputs.empty() && !restore_output; }
};

// Classify each constrained operand once. A direct FP4 widening cast can
// produce NZ itself, so even its output must bypass generic repair.
LayoutRepairs PlanRepairs(const backend::Backend* backend, const CallPtr& call, const TileTypePtr& result) {
  const auto* spec = tile_layout::GetConsumerSpec(backend, call);
  if (!spec || (IsDirectFp4E2M1ToFp8Cast(call) &&
                HasDirectFp4ToFp8SourceGeometry(As<TileType>(call->args_[0]->GetType())))) {
    return {};
  }
  LayoutRepairs repairs;
  for (size_t i = 0; i < call->args_.size() && i < spec->input_layouts.size(); ++i) {
    if (tile_layout::InputOrder(spec, i) != TileLayout::row_major) continue;
    auto tile = As<TileType>(call->args_[i]->GetType());
    if (!tile) continue;
    const auto layout = tile_view_semantics::GetEffectiveTileLayout(*tile);
    if (!layout.IsRowMajor()) {
      repairs.inputs.push_back({i, tile, layout.blayout == TileLayout::col_major && IsColumnVector(tile)});
    }
  }
  repairs.restore_output = result && spec->output_layout == TileLayout::row_major &&
                           !tile_view_semantics::GetEffectiveTileLayout(*result).IsRowMajor();
  return repairs;
}

class BackendLayoutRepairMutator : public IRMutator {
 public:
  explicit BackendLayoutRepairMutator(const backend::Backend* backend) : backend_(backend) {}

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto call = As<Call>(op->value_);
    if (!call) return IRMutator::VisitStmt_(op);

    auto result = As<TileType>(op->var_->GetType());
    const auto repairs = PlanRepairs(backend_, call, result);
    if (repairs.Empty()) return IRMutator::VisitStmt_(op);
    INTERNAL_CHECK_SPAN(result, op->span_)
        << "ResolveBackendOpLayouts expects constrained op assignment targets to be TileType";

    const bool reshape_result = repairs.restore_output && IsColumnVector(result);
    const auto expected_shape = reshape_result ? MakeRowVectorShape(result) : result->shape_;
    std::vector<StmtPtr> rewritten;
    auto repaired = RepairInputs(call, repairs.inputs, op->var_, op->span_, rewritten);

    // A column reshape is cheap, but can change the result shape of a packed
    // mask (cmp/cmps derive its width from the input column count). Retry
    // with shape-preserving moves before restoring the declared result.
    auto actual = As<TileType>(repaired->GetType());
    if (actual && !tile_view_semantics::ShapeExprListsEquivalent(actual->shape_, expected_shape)) {
      rewritten.clear();
      repaired = RepairInputs(call, repairs.inputs, op->var_, op->span_, rewritten,
                              /*allow_reshape=*/false);
      actual = As<TileType>(repaired->GetType());
      INTERNAL_CHECK_SPAN(
          !actual || tile_view_semantics::ShapeExprListsEquivalent(actual->shape_, expected_shape),
          call->span_)
          << "Internal error: ResolveBackendOpLayouts repaired " << call->op_->name_
          << " into a call whose result shape " << FormatShape(actual->shape_)
          << " does not match the assignment target's " << FormatShape(expected_shape)
          << " even with every operand kept at its original extent. The operator's row_major "
             "declaration and its type deduction disagree.";
    }

    if (repairs.restore_output) {
      auto row_major = std::make_shared<Var>(NextTempName(op->var_->name_hint_, {"row_major"}),
                                             repaired->GetType(), call->span_);
      rewritten.push_back(std::make_shared<AssignStmt>(row_major, repaired, op->span_));
      repaired = reshape_result
                     ? Reshape(row_major, result->shape_, call->span_)
                     : MoveWithinSpace(row_major, result,
                                       tile_view_semantics::GetEffectiveTileLayout(*result), call->span_);
    }
    auto replacement = MutableCopy(op);
    replacement->value_ = repaired;
    rewritten.push_back(std::move(replacement));
    return std::make_shared<SeqStmts>(std::move(rewritten), op->span_);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    auto call = As<Call>(op->expr_);
    if (!call) return IRMutator::VisitStmt_(op);
    const auto repairs = PlanRepairs(backend_, call, nullptr);
    if (repairs.Empty()) return IRMutator::VisitStmt_(op);

    std::vector<StmtPtr> rewritten;
    auto replacement = MutableCopy(op);
    replacement->expr_ = RepairInputs(call, repairs.inputs, nullptr, op->span_, rewritten);
    rewritten.push_back(std::move(replacement));
    return std::make_shared<SeqStmts>(std::move(rewritten), op->span_);
  }

 private:
  std::string NextTempName(const std::string& base, const std::vector<std::string>& qualifiers) {
    return auto_name::BuildName(auto_name::GetBaseName(base), qualifiers, "tmp",
                                static_cast<int>(temp_var_id_++));
  }

  CallPtr RepairInputs(const CallPtr& call, const std::vector<InputRepair>& repairs, const VarPtr& result,
                       const Span& span, std::vector<StmtPtr>& rewritten, bool allow_reshape = true) {
    auto args = call->args_;
    for (const auto& [i, tile, can_reshape] : repairs) {
      auto name = result ? NextTempName(result->name_hint_,
                                        {auto_name::RowMajorQualifier(), auto_name::ArgQualifier(i)})
                         : NextTempName("layout_fix", {"row_major", "arg" + std::to_string(i)});
      auto fix = allow_reshape && can_reshape
                     ? Reshape(args[i], MakeRowVectorShape(tile), call->span_)
                     : MoveWithinSpace(args[i], tile, TileLayoutSpec::ND(), call->span_);
      auto var = std::make_shared<Var>(name, fix->GetType(), call->span_);
      rewritten.push_back(std::make_shared<AssignStmt>(var, fix, span));
      args[i] = var;
    }
    return OpRegistry::GetInstance().Create(call->op_->name_, args, call->kwargs_, call->span_);
  }

  const backend::Backend* backend_;
  size_t temp_var_id_ = 0;
};

FunctionPtr RewriteFunction(const FunctionPtr& func) {
  if (!IsInCoreType(func->func_type_)) {
    return func;
  }
  const auto* backend = tile_layout::TryGetBackend();
  if (!backend) return func;

  BackendLayoutRepairMutator mutator(backend);
  auto new_body = mutator.VisitStmt(func->body_);
  if (new_body.get() == func->body_.get()) {
    return func;
  }

  auto new_func = MutableCopy(func);
  new_func->body_ = new_body;
  // Every repair introduces a sequence. Flatten it back into its parent.
  return ::pypto::ir::NormalizeStmtStructure(new_func);
}

}  // namespace

namespace pass {

Pass ResolveBackendOpLayouts() {
  return CreateFunctionPass(RewriteFunction, "ResolveBackendOpLayouts", kResolveBackendOpLayoutsProperties);
}

}  // namespace pass

}  // namespace ir
}  // namespace pypto
