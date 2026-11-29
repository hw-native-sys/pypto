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
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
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
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {

namespace {

StmtPtr MakeSeqOrSingle(std::vector<StmtPtr> stmts, const Span& span) {
  if (stmts.empty()) {
    return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, span);
  }
  if (stmts.size() == 1) {
    return stmts.front();
  }
  return std::make_shared<SeqStmts>(std::move(stmts), span);
}

TileLayout GetTileLayout(const TileTypePtr& tile_type) {
  if (!tile_type) {
    return TileLayout::row_major;
  }
  return tile_view_semantics::GetEffectiveTileView(*tile_type).blayout;
}

bool IsConstOne(const ExprPtr& expr) { return IsConstValue(expr, 1); }

bool IsColumnVectorColMajor(const TileTypePtr& tile_type) {
  return tile_type && tile_type->shape_.size() == 2 && IsConstOne(tile_type->shape_[1]) &&
         GetTileLayout(tile_type) == TileLayout::col_major;
}

bool IsColumnVector(const TileTypePtr& tile_type) {
  return tile_type && tile_type->shape_.size() == 2 && IsConstOne(tile_type->shape_[1]);
}

bool RequiresRowMajor(const std::optional<TileLayout>& required_layout) {
  return required_layout.has_value() && required_layout.value() == TileLayout::row_major;
}

bool IsRowMajor(const TileTypePtr& tile_type) { return GetTileLayout(tile_type) == TileLayout::row_major; }

ExprPtr MakeShapeTuple(const std::vector<ExprPtr>& dims, const Span& span) {
  return std::make_shared<MakeTuple>(dims, span);
}

CallPtr CreateReshapeCall(const ExprPtr& input, const std::vector<ExprPtr>& shape, const Span& span) {
  auto expr =
      OpRegistry::GetInstance().Create("tile.reshape", {input, MakeShapeTuple(shape, span)}, {}, span);
  auto call = As<Call>(expr);
  INTERNAL_CHECK_SPAN(call, span) << "ResolveBackendOpLayouts: tile.reshape must produce a Call";
  return call;
}

std::vector<ExprPtr> MakeRowVectorShape(const TileTypePtr& tile_type) {
  INTERNAL_CHECK(IsColumnVector(tile_type))
      << "ResolveBackendOpLayouts expects a [N,1] tile for vector repair";
  return {std::make_shared<ConstInt>(1, DataType::INDEX, Span::unknown()), tile_type->shape_[0]};
}

MemorySpace GetRepairTargetMemory(const TileTypePtr& tile_type) {
  INTERNAL_CHECK(tile_type)
      << "ResolveBackendOpLayouts expects synthesized tile.move repairs to use tile inputs";
  const auto& memory_space = tile_type->memory_space_;
  INTERNAL_CHECK(memory_space.has_value())
      << "ResolveBackendOpLayouts expects synthesized tile.move repairs to preserve memory space";
  return *memory_space;
}

std::vector<std::pair<std::string, std::any>> MakeLayoutMoveKwargs(MemorySpace target_memory,
                                                                   TileLayout blayout, TileLayout slayout) {
  return {
      {"target_memory", std::any(target_memory)},
      {"blayout", std::any(blayout)},
      {"slayout", std::any(slayout)},
  };
}

CallPtr CreateLayoutMoveCall(const ExprPtr& input, MemorySpace target_memory, TileLayout blayout,
                             TileLayout slayout, const Span& span) {
  auto expr = OpRegistry::GetInstance().Create("tile.move", {input},
                                               MakeLayoutMoveKwargs(target_memory, blayout, slayout), span);
  auto call = As<Call>(expr);
  INTERNAL_CHECK_SPAN(call, span) << "ResolveBackendOpLayouts: tile.move must produce a Call";
  return call;
}

bool NeedsInputRepair(const CallPtr& call, const backend::BackendTileLayoutSpec& spec) {
  if (IsDensePackedFp4DnCast(call) ||
      (IsDirectFp4E2M1ToFp8Cast(call) &&
       HasDirectFp4ToFp8SourceGeometry(As<TileType>(call->args_[0]->GetType())))) {
    return false;
  }
  for (size_t i = 0; i < spec.input_layouts.size() && i < call->args_.size(); ++i) {
    const auto& required_layout = spec.input_layouts[i];
    if (!RequiresRowMajor(required_layout)) {
      continue;
    }
    auto tile_type = As<TileType>(call->args_[i]->GetType());
    if (!tile_type) {
      continue;  // Non-tile inputs (scalars, shapes) are not subject to layout repair
    }
    if (!IsRowMajor(tile_type)) {
      return true;
    }
  }
  return false;
}

bool NeedsOutputRepair(const TileTypePtr& result_tile_type, const backend::BackendTileLayoutSpec& spec) {
  return RequiresRowMajor(spec.output_layout) && result_tile_type && !IsRowMajor(result_tile_type);
}

bool NeedsRepair(const CallPtr& call, const TileTypePtr& result_tile_type,
                 const backend::BackendTileLayoutSpec& spec) {
  if (IsDensePackedFp4DnCast(call) ||
      (IsDirectFp4E2M1ToFp8Cast(call) &&
       HasDirectFp4ToFp8SourceGeometry(As<TileType>(call->args_[0]->GetType())))) {
    return false;
  }
  return NeedsInputRepair(call, spec) || NeedsOutputRepair(result_tile_type, spec);
}

/// Shape the repaired call must still produce for the restoration below to be
/// able to hand @p result_tile_type back to the assignment target.
///
/// The `[M, 1]` -> `[1, M]` operand reshape is a shortcut over `tile.move`,
/// and it silently assumes the operator's result shape is *transparent* to it:
/// true for the elementwise families, whose result shape is their operand
/// shape, and false for an operator that derives its result extent from the
/// operand's column count. `tile.cmp` / `tile.cmps` are the latter -- their
/// packed predicate mask is `[M, round_up(ceil(N/8), 32)]`, so reshaping a
/// `[16, 1]` operand to `[1, 16]` turns a `[16, 32]` mask into a `[1, 32]` one,
/// and neither restoration path can put that back: the reshape arm is only
/// reached for a column-vector result, and the `tile.move` arm preserves the
/// shape it is given. The caller compares against this and retries without the
/// shortcut, which keeps every operand at its original extent.
std::vector<ExprPtr> ExpectedRepairedResultShape(const TileTypePtr& result_tile_type,
                                                 bool restoration_reshapes_result) {
  if (restoration_reshapes_result) {
    return MakeRowVectorShape(result_tile_type);
  }
  return result_tile_type->shape_;
}

class BackendLayoutRepairMutator : public IRMutator {
 public:
  std::string NextTempName(const std::string& base, const std::vector<std::string>& qualifiers) {
    return auto_name::BuildName(auto_name::GetBaseName(base), qualifiers, "tmp",
                                static_cast<int>(temp_var_id_++));
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto call = As<Call>(op->value_);
    if (!call) {
      return IRMutator::VisitStmt_(op);
    }

    if (auto rewritten = RewriteDnVecLoad(op, call)) {
      return rewritten;
    }

    auto* layout_spec = backend::GetBackend()->GetTileLayoutSpec(call->op_->name_);
    auto result_tile_type = As<TileType>(op->var_->GetType());
    if (!layout_spec || !NeedsRepair(call, result_tile_type, *layout_spec)) {
      return IRMutator::VisitStmt_(op);
    }

    INTERNAL_CHECK_SPAN(result_tile_type, op->span_)
        << "ResolveBackendOpLayouts expects constrained op assignment targets to be TileType";

    const bool restoration_reshapes_result =
        NeedsOutputRepair(result_tile_type, *layout_spec) && IsColumnVector(result_tile_type);
    const std::vector<ExprPtr> expected_result_shape =
        ExpectedRepairedResultShape(result_tile_type, restoration_reshapes_result);

    std::vector<StmtPtr> rewritten;
    std::vector<ExprPtr> new_args;
    CallPtr repaired_call;

    // Try the cheap column-vector reshape first, then fall back to a
    // shape-preserving tile.move when the operator's result shape did not
    // survive it (see ExpectedRepairedResultShape).
    for (const bool allow_vector_reshape : {true, false}) {
      rewritten.clear();
      new_args = call->args_;

      for (size_t i = 0; i < layout_spec->input_layouts.size() && i < call->args_.size(); ++i) {
        const auto& required_layout = layout_spec->input_layouts[i];
        if (!RequiresRowMajor(required_layout)) {
          continue;
        }

        auto tile_type = As<TileType>(call->args_[i]->GetType());
        if (!tile_type || IsRowMajor(tile_type)) {
          continue;
        }

        auto repair_var_name =
            NextTempName(op->var_->name_hint_, {auto_name::RowMajorQualifier(), auto_name::ArgQualifier(i)});
        if (allow_vector_reshape && IsColumnVectorColMajor(tile_type)) {
          auto reshape_call = CreateReshapeCall(call->args_[i], MakeRowVectorShape(tile_type), call->span_);
          auto reshape_var = std::make_shared<Var>(repair_var_name, reshape_call->GetType(), call->span_);
          rewritten.push_back(std::make_shared<AssignStmt>(reshape_var, reshape_call, op->span_));
          new_args[i] = reshape_var;
          continue;
        }

        auto move_call = CreateLayoutMoveCall(call->args_[i], GetRepairTargetMemory(tile_type),
                                              TileLayout::row_major, TileLayout::none_box, call->span_);
        auto move_var = std::make_shared<Var>(repair_var_name, move_call->GetType(), call->span_);
        rewritten.push_back(std::make_shared<AssignStmt>(move_var, move_call, op->span_));
        new_args[i] = move_var;
      }

      auto repaired_expr =
          OpRegistry::GetInstance().Create(call->op_->name_, new_args, call->kwargs_, call->span_);
      repaired_call = As<Call>(repaired_expr);
      INTERNAL_CHECK_SPAN(repaired_call, call->span_)
          << "ResolveBackendOpLayouts: repaired consumer must remain a Call";

      auto repaired_result = As<TileType>(repaired_call->GetType());
      if (!repaired_result ||
          tile_view_semantics::ShapeExprListsEquivalent(repaired_result->shape_, expected_result_shape)) {
        break;
      }
      // The tile.move round has no shortcut left to drop, so a mismatch there
      // is the operator disagreeing with its own declared result -- a bug in
      // the layout declaration, not something the pass can repair.
      INTERNAL_CHECK_SPAN(allow_vector_reshape, call->span_)
          << "Internal error: ResolveBackendOpLayouts repaired " << call->op_->name_
          << " into a call whose result shape " << FormatShape(repaired_result->shape_)
          << " does not match the assignment target's " << FormatShape(expected_result_shape)
          << " even with every operand kept at its original extent. The operator's row_major "
             "declaration and its type deduction disagree.";
    }

    if (NeedsOutputRepair(result_tile_type, *layout_spec)) {
      auto row_major_var = std::make_shared<Var>(NextTempName(op->var_->name_hint_, {"row_major"}),
                                                 repaired_call->GetType(), call->span_);
      rewritten.push_back(std::make_shared<AssignStmt>(row_major_var, repaired_call, op->span_));

      CallPtr restore_call;
      if (IsColumnVector(result_tile_type)) {
        restore_call = CreateReshapeCall(row_major_var, result_tile_type->shape_, call->span_);
      } else {
        auto target_view = tile_view_semantics::GetEffectiveTileView(*result_tile_type);
        restore_call = CreateLayoutMoveCall(row_major_var, GetRepairTargetMemory(result_tile_type),
                                            target_view.blayout, target_view.slayout, call->span_);
      }
      auto replacement = MutableCopy(op);
      replacement->value_ = restore_call;
      rewritten.push_back(std::move(replacement));
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }

    auto replacement = MutableCopy(op);
    replacement->value_ = repaired_call;
    rewritten.push_back(std::move(replacement));
    return MakeSeqOrSingle(std::move(rewritten), op->span_);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    auto call = As<Call>(op->expr_);
    if (!call) {
      return IRMutator::VisitStmt_(op);
    }

    auto* layout_spec = backend::GetBackend()->GetTileLayoutSpec(call->op_->name_);
    if (!layout_spec || !NeedsInputRepair(call, *layout_spec)) {
      return IRMutator::VisitStmt_(op);
    }

    std::vector<StmtPtr> rewritten;
    std::vector<ExprPtr> new_args = call->args_;

    for (size_t i = 0; i < layout_spec->input_layouts.size() && i < call->args_.size(); ++i) {
      const auto& required_layout = layout_spec->input_layouts[i];
      if (!RequiresRowMajor(required_layout)) {
        continue;
      }
      auto tile_type = As<TileType>(call->args_[i]->GetType());
      if (!tile_type || IsRowMajor(tile_type)) {
        continue;
      }
      auto repair_var_name = NextTempName("layout_fix", {"row_major", "arg" + std::to_string(i)});
      if (IsColumnVectorColMajor(tile_type)) {
        auto reshape_call = CreateReshapeCall(call->args_[i], MakeRowVectorShape(tile_type), call->span_);
        auto reshape_var = std::make_shared<Var>(repair_var_name, reshape_call->GetType(), call->span_);
        rewritten.push_back(std::make_shared<AssignStmt>(reshape_var, reshape_call, op->span_));
        new_args[i] = reshape_var;
        continue;
      }

      auto move_call = CreateLayoutMoveCall(call->args_[i], GetRepairTargetMemory(tile_type),
                                            TileLayout::row_major, TileLayout::none_box, call->span_);
      auto move_var = std::make_shared<Var>(repair_var_name, move_call->GetType(), call->span_);
      rewritten.push_back(std::make_shared<AssignStmt>(move_var, move_call, op->span_));
      new_args[i] = move_var;
    }

    auto repaired_expr =
        OpRegistry::GetInstance().Create(call->op_->name_, new_args, call->kwargs_, call->span_);
    auto replacement = MutableCopy(op);
    replacement->expr_ = repaired_expr;
    rewritten.push_back(std::move(replacement));
    return MakeSeqOrSingle(std::move(rewritten), op->span_);
  }

 private:
  StmtPtr RewriteDnVecLoad(const AssignStmtPtr& assign, const CallPtr& call) {
    if (!IsOp(call, "tile.load") || call->args_.size() != 4) {
      return nullptr;
    }
    auto source = AsTensorTypeLike(call->args_[0]->GetType());
    auto result = As<TileType>(assign->var_->GetType());
    if (!source || source->shape_.size() != 2 || !result || result->shape_.size() != 2 ||
        result->memory_space_ != MemorySpace::Vec || result->dtype_ != DataType::FP32) {
      return nullptr;
    }
    const auto source_view = source->tensor_view_.value_or(TensorView{});
    if (source_view.layout != TensorLayout::DN) {
      return nullptr;
    }

    // TLOAD cannot convert DN GM into an ordinary ND Vec tile. Keep this
    // repair to packed 2D, full-valid FP32 windows whose two axes satisfy
    // TTRANS alignment; partial/padded and explicit non-dense tiles retain
    // their existing lowering.
    const auto& source_stride = source_view.stride;
    if (!source_stride.empty() && !tile_view_semantics::ShapeExprListsEquivalent(
                                      source_stride, tensor_view_semantics::BuildLogicalStridesFromLayout(
                                                         source->shape_, TensorLayout::DN))) {
      return nullptr;
    }
    auto view = tile_view_semantics::GetEffectiveTileView(*result);
    if (view.blayout != TileLayout::row_major || view.slayout != TileLayout::none_box ||
        view.fractal != TileView{}.fractal || view.compact != CompactMode::null ||
        view.pad != PadValue::null || (view.start_offset && !IsConstValue(view.start_offset, 0)) ||
        !tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, result->shape_) ||
        (!view.stride.empty() && !tile_view_semantics::ShapeExprListsEquivalent(
                                     view.stride, tensor_view_semantics::BuildLogicalStridesFromLayout(
                                                      result->shape_, TensorLayout::ND)))) {
      return nullptr;
    }
    for (const auto& dim : result->shape_) {
      auto extent = As<ConstInt>(dim);
      if (!extent || extent->value_ <= 0 || extent->value_ % 8 != 0) {
        return nullptr;
      }
    }
    auto window = ExtractTupleElements(call->args_[2], 2);
    auto valid = ExtractTupleElements(call->args_[3], 2);
    if (!tile_view_semantics::ShapeExprListsEquivalent(window, result->shape_) ||
        !tile_view_semantics::ShapeExprListsEquivalent(valid, window)) {
      return nullptr;
    }

    const auto& span = call->span_;
    auto& registry = OpRegistry::GetInstance();
    std::vector<StmtPtr> rewritten;
    auto bind = [&](const ExprPtr& value, const std::string& qualifier) {
      auto var =
          std::make_shared<Var>(NextTempName(assign->var_->name_hint_, {qualifier}), value->GetType(), span);
      rewritten.push_back(std::make_shared<AssignStmt>(var, value, assign->span_));
      return var;
    };

    // The canonical-pair ND view aliases the same bytes with exchanged axes.
    // Exchange the window coordinates too, load naturally, then transpose
    // the actual Vec data back to the original logical shape.
    auto nd_source = bind(
        registry.Create("tensor.view", {call->args_[0]}, {{"layout", TensorLayout::ND}}, span), "nd_source");
    auto args = call->args_;
    args[0] = nd_source;
    for (size_t i = 1; i < args.size(); ++i) {
      auto dims = ExtractTupleElements(args[i], 2);
      std::swap(dims[0], dims[1]);
      args[i] = MakeShapeTuple(dims, span);
    }
    auto load_kwargs = call->kwargs_;
    bool has_target_memory = false;
    for (const auto& kwarg : load_kwargs) {
      if (kwarg.first == "target_memory") {
        has_target_memory = true;
        break;
      }
    }
    // Memory-space inference has already run; an inferred Vec load need not
    // carry a target_memory keyword, but the new temporary must be resolved.
    if (!has_target_memory) {
      load_kwargs.emplace_back("target_memory", MemorySpace::Vec);
    }
    auto inferred_load = As<Call>(registry.Create("tile.load", args, load_kwargs, span));
    INTERNAL_CHECK_SPAN(inferred_load, span) << "tile.load must produce a Call";
    auto natural_load =
        std::make_shared<Call>(inferred_load->op_, inferred_load->args_, inferred_load->kwargs_, call->attrs_,
                               inferred_load->GetType(), span);
    auto loaded = bind(natural_load, "nd_load");
    std::swap(window[0], window[1]);
    auto scratch =
        bind(registry.Create("tile.create", {MakeShapeTuple(window, span)},
                             {{"dtype", result->dtype_}, {"target_memory", MemorySpace::Vec}}, span),
             "transpose_scratch");
    auto transpose = As<Call>(registry.Create("tile.transpose",
                                              {loaded, std::make_shared<ConstInt>(0, DataType::INDEX, span),
                                               std::make_shared<ConstInt>(1, DataType::INDEX, span), scratch},
                                              span));
    INTERNAL_CHECK_SPAN(transpose, span) << "tile.transpose must produce a Call";

    // The logical result is unchanged. Retain its declared dense descriptor
    // and allocation identity rather than leaking temporary load metadata.
    auto replacement = MutableCopy(assign);
    replacement->value_ = std::make_shared<Call>(transpose->op_, transpose->args_, transpose->kwargs_,
                                                 transpose->attrs_, assign->var_->GetType(), span);
    rewritten.push_back(std::move(replacement));
    return MakeSeqOrSingle(std::move(rewritten), assign->span_);
  }

  size_t temp_var_id_ = 0;
};

FunctionPtr RewriteFunction(const FunctionPtr& func) {
  if (!IsInCoreType(func->func_type_)) {
    return func;
  }
  if (!backend::BackendConfig::IsConfigured()) {
    return func;
  }

  BackendLayoutRepairMutator mutator;
  auto new_body = mutator.VisitStmt(func->body_);
  if (new_body.get() == func->body_.get()) {
    return func;
  }

  auto new_func = MutableCopy(func);
  new_func->body_ = new_body;
  // Re-flatten nested SeqStmts emitted by MakeSeqOrSingle so the pass
  // preserves NormalizedStmtStructure.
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
