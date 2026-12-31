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

/**
 * @file pto_ops_elementwise.cpp
 * @brief PTO codegen registration for elementwise / compute tile ops.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_capabilities.h"
#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/cube_operand_types.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/backend/common/pto_native_ops.h"
#include "pypto/codegen/codegen_base.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/phase.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/backend/ascend/pto_ops_internal.h"

namespace pypto {
namespace backend {

using ir::As;
using ir::AsTensorTypeLike;
using ir::AsVarLike;
using ir::CallPtr;
using ir::ExprPtr;
using ir::ScalarType;
using ir::TensorType;
using ir::Var;

using pto_ops_detail::AsPto;
using pto_ops_detail::CheckArity;
using pto_ops_detail::cmp_modes;
using pto_ops_detail::EmitInsOuts;
using pto_ops_detail::EmitInsOutsWithViewTypes;
using pto_ops_detail::EnsureStaticViewTileSsa;
using pto_ops_detail::EnsureTileViewSsa;
using pto_ops_detail::GenerateInsOutsClause;
using pto_ops_detail::GetTileViewTypeAnnotation;
using pto_ops_detail::HasStaticValidShape;
using pto_ops_detail::MaterializeSubviewOperandIfNeeded;
using pto_ops_detail::MutableTileViewShape;
using pto_ops_detail::RequireStaticValidShapeForPtoas;

/// Operators whose PTOAS lowering walks every operand and the result as one flat
/// run of elements. A `col_major` operand reaching such an op is read with the
/// wrong address arithmetic and silently computes garbage, so
/// `ResolveBackendOpLayouts` must repair it first (an `[M, 1]` operand through a
/// `[1, M] row_major` reshape, anything else through a `tile.move`).
///
/// Membership is decided per operator family, not per operator: an operator and
/// its scalar / carry variants address memory identically, so `tile.maximum`,
/// `tile.maximums`, `tile.minimum` and `tile.minimums` all belong here.
/// `kLayoutAwareOps` below holds the complement, and
/// `CheckSimpleOpLayoutClassified` makes every `kSimpleOps` entry name itself in
/// exactly one of the two -- a new operator cannot join the table unclassified.
static const std::unordered_set<std::string_view>& RowMajorOps() {
  static const std::unordered_set<std::string_view> kRowMajorOps = {
      // Tile x Tile binary ops
      "tile.add",
      "tile.and",
      "tile.fmod",
      "tile.maximum",
      "tile.minimum",
      "tile.mul",
      "tile.or",
      "tile.part_add",
      "tile.part_max",
      "tile.part_min",
      "tile.part_mul",
      "tile.partadd",
      "tile.partmax",
      "tile.partmin",
      "tile.rem",
      "tile.shl",
      "tile.shr",
      "tile.sub",
      "tile.xor",
      // Ternary tile ops
      "tile.addc",
      "tile.subc",
      // Unary ops
      "tile.abs",
      "tile.exp",
      "tile.neg",
      "tile.sqrt",
      "tile.not",
      "tile.prelu",
      "tile.relu",
      // Ternary ops (Tile x Tile x Tile)
      "tile.addc",
      "tile.subc",
      // Tile x Scalar ops
      "tile.adds",
      "tile.ands",
      "tile.subs",
      "tile.muls",
      "tile.divs",
      "tile.fmods",
      "tile.maximums",
      "tile.minimums",
      "tile.lrelu",
      "tile.ors",
      "tile.sels",
      "tile.shls",
      "tile.shrs",
      "tile.xors",
      // Gather operands and result are linearly addressed.
      "tile.gatherb",
      "tile.rems",
      "tile.ands",
      "tile.ors",
      "tile.xors",
      // Ternary scalar ops (Tile x Scalar x Tile)
      "tile.addsc",
      "tile.selc",
      "tile.subsc",
  };
  return kRowMajorOps;
}

/// The complement of `RowMajorOps()`: operators whose own lowering reads the
/// operand layout, so rewriting it would change what the operator means.
///
/// * the `row_expand` / `col_expand` families broadcast a `[M, 1]` / `[1, N]`
///   carrier, and a `row_major` carrier instead selects the packed 32-byte
///   lane-block reading (see `tile.row_expand_add`'s contract);
/// * the axis reductions and argmin/argmax produce a `col_major` column result;
/// * matmul / concat / fillpad / move_fp / gather address fractals, windows or
///   indices rather than a flat run.
static const std::unordered_set<std::string_view>& LayoutAwareOps() {
  static const std::unordered_set<std::string_view> kLayoutAwareOps = {
      // Axis reductions: [M, N] -> [M, 1] / [1, N] column or row results.
      "tile.row_sum",
      "tile.row_max",
      "tile.row_min",
      "tile.row_prod",
      "tile.col_max",
      "tile.col_min",
      "tile.col_prod",
      "tile.row_argmax",
      "tile.row_argmin",
      "tile.col_argmax",
      "tile.col_argmin",
      // Broadcast families: the carrier's layout selects the broadcast rule.
      "tile.col_expand_mul",
      "tile.col_expand_add",
      "tile.col_expand_div",
      "tile.col_expand_sub",
      "tile.col_expand_max",
      "tile.col_expand_min",
      "tile.col_expand_expdif",
      "tile.row_expand_div",
      "tile.row_expand_mul",
      "tile.row_expand_sub",
      "tile.row_expand_max",
      "tile.row_expand_min",
      "tile.row_expand_expdif",
      // Padding writes the tile's physical edge.
      "tile.fillpad",
      // Fractal / window / index addressed.
      "tile.concat",
      "tile.move_fp",
      "tile.gather",
  };
  return kLayoutAwareOps;
}

/// Fail registration when a `kSimpleOps` entry names neither set. Both readings
/// of an operand are silent at runtime -- a mis-read `col_major` tile computes
/// wrong numbers rather than faulting -- so an unclassified operator must not
/// reach codegen.
static void CheckSimpleOpLayoutClassified(std::string_view op_name) {
  const bool row_major = RowMajorOps().count(op_name) > 0;
  const bool layout_aware = LayoutAwareOps().count(op_name) > 0;
  INTERNAL_CHECK(row_major != layout_aware)
      << "Internal error: backend operator '" << op_name << "' is "
      << (row_major ? "in both RowMajorOps() and LayoutAwareOps()"
                    : "in neither RowMajorOps() nor LayoutAwareOps()")
      << ". Every kSimpleOps entry must declare whether its PTOAS lowering addresses its operands "
         "linearly (RowMajorOps, so ResolveBackendOpLayouts repairs a col_major operand) or reads "
         "their layout itself (LayoutAwareOps, so the layout is left alone).";
}

static bool RequiresRowMajorLayout(std::string_view op_name) {
  CheckSimpleOpLayoutClassified(op_name);
  return RowMajorOps().count(op_name) > 0;
}

// Helper function for N-ary operations (unary, binary, ternary, etc.)
static std::string MakeNaryCodegenPTO(const std::string& pto_op_name, size_t arity, const CallPtr& op,
                                      codegen::CodegenBase& codegen_base,
                                      std::optional<size_t> i32_operand_idx = std::nullopt) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, pto_op_name, arity);
  if (ir::IsOp(op, "tile.gather") && op->GetKwarg<bool>("column_result", false)) {
    // TGATHER writes contiguous rows. Reinterpret only its output operand
    // so subsequent users keep the original mutable [N, 1] allocation.
    const auto indices = As<ir::TileType>(op->args_[1]->GetType());
    const auto column = codegen.GetCurrentResultTileType();
    INTERNAL_CHECK_SPAN(indices && column, op->span_) << "Expected tile indices and column destination";
    const auto row = std::make_shared<ir::TileType>(indices->shape_, column->dtype_, std::nullopt,
                                                    std::nullopt, ir::MemorySpace::Vec);
    const auto packed = codegen.EnsureTileView(
        codegen.GetCurrentResultTarget(), codegen.GetCurrentResultTileBufTypeString(), row, "gather_row");
    std::vector<std::pair<std::string, std::string>> inputs;
    inputs.reserve(arity);
    for (const auto& arg : op->args_) {
      const auto value = codegen.GetExprAsCode(arg);
      inputs.emplace_back(value, codegen.GetExprTypeAnnotation(arg));
    }
    EmitInsOutsWithViewTypes(codegen, pto_op_name, inputs, packed, row);
    return "";
  }
  if (i32_operand_idx.has_value()) {
    INTERNAL_CHECK_SPAN(*i32_operand_idx < op->args_.size(), op->span_)
        << "Internal error: " << pto_op_name << " i32 operand index " << *i32_operand_idx
        << " is outside the " << op->args_.size() << " input operands";
    std::vector<std::pair<std::string, std::string>> ins;
    ins.reserve(op->args_.size());
    for (size_t i = 0; i < op->args_.size(); ++i) {
      const ExprPtr& arg = op->args_[i];
      std::string operand = codegen.GetExprAsCode(arg);
      std::string type = codegen.GetExprTypeAnnotation(arg);
      if (i == *i32_operand_idx) {
        operand = codegen.EmitCastToI32(arg, operand);
        type = codegen.GetTypeString(DataType::INT32);
      }
      ins.emplace_back(std::move(operand), std::move(type));
    }
    EmitInsOuts(codegen, pto_op_name, ins);
    return "";
  }
  // The pto.tcolexpand* family requires materialized tile data — their hardware
  // lowering reads physical tile rows/cols from the operand type, which is
  // incorrect for a pto.subview alias.  Other tile ops (tmov, tfillpad, tadd,
  // ...) accept subview SSAs natively, so only the tcolexpand family needs
  // eager materialization.
  if (pto_op_name == "pto.tcolexpandmul" || pto_op_name == "pto.tcolexpandadd" ||
      pto_op_name == "pto.tcolexpanddiv" || pto_op_name == "pto.tcolexpandsub" ||
      pto_op_name == "pto.tcolexpandmax" || pto_op_name == "pto.tcolexpandmin" ||
      pto_op_name == "pto.tcolexpandexpdif") {
    // Derive a debug hint from the op name (e.g. "pto.tcolexpandmul" -> "colexpandmul").
    const std::string mat_tag = pto_op_name.substr(std::string("pto.t").size());
    auto lhs_operand = MaterializeSubviewOperandIfNeeded(op->args_[0], codegen, mat_tag + "_mat");
    auto rhs_operand = MaterializeSubviewOperandIfNeeded(op->args_[1], codegen, mat_tag + "_vec");
    std::string lhs_orig = codegen.GetExprAsCode(op->args_[0]);
    std::string rhs_orig = codegen.GetExprAsCode(op->args_[1]);
    if (lhs_operand != lhs_orig || rhs_operand != rhs_orig) {
      // Resolve type annotations: use the materialized target type when
      // the operand was a subview, otherwise use the original annotation.
      std::string lhs_type = codegen.GetExprTypeAnnotation(op->args_[0]);
      auto* lhs_mat = codegen.GetSubviewMaterialization(lhs_orig);
      if (lhs_mat) lhs_type = lhs_mat->materialize_target_type;

      std::string rhs_type = codegen.GetExprTypeAnnotation(op->args_[1]);
      auto* rhs_mat = codegen.GetSubviewMaterialization(rhs_orig);
      if (rhs_mat) rhs_type = rhs_mat->materialize_target_type;

      std::ostringstream oss;
      oss << pto_op_name << " ins(" << lhs_operand << ", " << rhs_operand;
      if (!lhs_type.empty() && !rhs_type.empty()) {
        oss << " : " << lhs_type << ", " << rhs_type;
      }
      std::string result_target = codegen.GetCurrentResultTarget();
      std::string result_type = codegen.GetCurrentResultTileBufTypeString();
      oss << ") outs(" << result_target;
      if (!result_type.empty()) oss << " : " << result_type;
      oss << ")";
      codegen.Emit(oss.str());
      return "";
    }
  }
  codegen.Emit(pto_op_name + " " + GenerateInsOutsClause(op, codegen));
  return "";
}

static std::string AccPhaseAttr(const CallPtr& op) {
  const int acc_phase = op->GetKwarg<int>("acc_phase", static_cast<int>(ir::AccPhase::kUnspecified));
  INTERNAL_CHECK_SPAN(ir::IsValidAccPhase(acc_phase), op->span_)
      << op->op_->name_ << " acc_phase must encode AccPhase::kUnspecified, kPartial, or kFinal, got "
      << acc_phase;
  if (acc_phase == static_cast<int>(ir::AccPhase::kUnspecified)) return "";
  return " {accPhase = #pto<acc_phase " + ir::AccPhaseToPTOString(static_cast<ir::AccPhase>(acc_phase)) +
         ">}";
}

static std::string MatmulAttrs(const CallPtr& op, codegen::PTOCodegen& codegen) {
  auto attrs =
      (ir::IsOp(op, "tile.matmul") || ir::IsOp(op, "tile.matmul_acc") || ir::IsOp(op, "tile.matmul_bias"))
          ? codegen::FormatMatmulTf32Attr(
                op, codegen.GetBackend().RequireExtension<AscendTargetSpec>().supports_matmul_tf32)
          : "";
  auto phase = AccPhaseAttr(op);
  if (attrs.empty()) return phase;
  if (phase.empty()) return attrs;
  // Both formatters return one attribute dictionary; combine their entries.
  attrs.pop_back();
  return attrs + ", " + phase.substr(2);
}

/// Is @p op one of the three ordinary GEMV operators?
static bool IsOrdinaryGemv(const CallPtr& op) {
  return ir::IsOp(op, "tile.gemv") || ir::IsOp(op, "tile.gemv_acc") || ir::IsOp(op, "tile.gemv_bias");
}

/// Reject a Cube operand pair the configured target cannot multiply.
///
/// Which (lhs, rhs) element types `pto.tmatmul*` / `pto.tgemv*` accept is an
/// architecture fact: A5 multiplies any FP8 (E4M3FN / E5M2) pair and HF8 x HF8,
/// A2/A3 neither (PTOAS `verifyMatmulTypeTriple`; pto-isa `npu/a5/TMatmul.hpp`).
/// Type inference checks the target-independent list. Check the architecture at emission.
static void CheckMatmulOperandArch(const CallPtr& op, size_t lhs_index, size_t rhs_index,
                                   codegen::PTOCodegen& codegen) {
  const auto family = IsOrdinaryGemv(op) ? CubeOpFamily::kGemv : CubeOpFamily::kMatmul;
  const auto support = CheckAscendMatmulSupport(codegen.GetBackend(), family, op, lhs_index, rhs_index);
  CHECK_SPAN(support.status != OpSupportStatus::Unsupported, op->span_) << support.reason;
}

using TileOperand = std::pair<std::string, std::string>;

// A5 GEMV compares valid extents from operand types. Use a local descriptor
// for each narrowed input, including K-packed FP4, and for its one-row result.
static TileOperand GemvInput(const ExprPtr& arg, codegen::PTOCodegen& codegen) {
  const auto tile = codegen.GetStaticCubeOperandType(arg);
  // Scaling descriptors already carry runtime validity and paired L0 addresses.
  // Never overwrite live validity from an old alias's TileType.
  if (tile && tile->dtype_ != DataType::FP8E8M0 &&
      !ir::tile_view_semantics::ShapeExprListsEquivalent(ir::GetValidShape(tile), tile->shape_)) {
    auto name = codegen.EnsureTileView(codegen.GetExprAsCode(arg), codegen.GetExprTypeAnnotation(arg), tile,
                                       "gemv_operand_view");
    return {name, codegen.GetSSATileBufType(name)};
  }
  return {codegen.GetExprAsCode(arg), codegen.GetExprTypeAnnotation(arg)};
}

static TileOperand GemvResult(codegen::PTOCodegen& codegen) {
  const auto type = codegen.GetCurrentResultTileType();
  if (!HasStaticValidShape(type)) {
    return {codegen.GetCurrentResultTarget(), codegen.GetCurrentResultTileBufTypeString()};
  }
  auto name = codegen.EnsureTileView(codegen.GetCurrentResultTarget(),
                                     codegen.GetCurrentResultTileBufTypeString(), type, "gemv_acc_static");
  return {name, codegen.GetSSATileBufType(name)};
}

// PTOAS requires MX GEMV's Bias and Acc descriptors to have identical column
// geometry. Both are zero-origin windows of their owning allocations.
static TileOperand GemvColumnWindow(const TileOperand& operand,
                                    const std::shared_ptr<const ir::TileType>& tile, int64_t columns,
                                    const std::vector<ir::ExprPtr>& valid, const std::string& name_hint,
                                    codegen::PTOCodegen& codegen,
                                    const std::optional<TileOperand>& dynamic_valid) {
  auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
  view.valid_shape = valid;
  auto shape = tile->shape_;
  shape[1] = std::make_shared<ir::ConstInt>(columns, DataType::INDEX, shape[1]->span_);
  auto window = std::make_shared<ir::TileType>(shape, tile->dtype_, tile->memref_, view, tile->memory_space_);
  const auto name = codegen.NewNamedTemp(name_hint);
  const auto type = codegen.GetViewTileBufTypeStringFromTileType(window);
  const auto zero = codegen.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
  const auto rows = ir::GetConstantDimension(shape[0]);
  INTERNAL_CHECK(rows) << "Internal error: GEMV window requires a static row count";
  const auto valid_clause =
      dynamic_valid ? " valid [" + dynamic_valid->first + ", " + dynamic_valid->second + "]" : "";
  codegen.Emit(name + " = pto.subview " + operand.first + "[" + zero + ", " + zero + "] sizes [" +
               std::to_string(*rows) + ", " + std::to_string(columns) + "]" + valid_clause + " : " +
               operand.second + " -> " + type);
  codegen.RegisterTileBufType(name, type, window);
  codegen.RegisterTileViewName(name);
  return {name, type};
}

// Narrow the instruction-local Acc box when the Bias backing allocation is
// smaller. The 16-row Acc pitch is unchanged, so the original result remains
// usable for later operations; no Bias descriptor extends beyond its source.
static TileOperand MxGemvBias(const ExprPtr& arg, TileOperand& result_operand, codegen::PTOCodegen& codegen) {
  const auto bias = As<ir::TileType>(arg->GetType());
  const auto result = codegen.GetCurrentResultTileType();
  const auto valid = ir::GetValidShape(result);
  const auto bias_n = ir::GetConstantDimension(bias->shape_[1]);
  const auto result_n = ir::GetConstantDimension(result->shape_[1]);
  INTERNAL_CHECK(bias_n && result_n) << "Internal error: MX GEMV requires static physical columns";
  constexpr int64_t kAccColumns = 16;
  const int64_t columns = std::min(*bias_n, *result_n) / kAccColumns * kAccColumns;
  const auto valid_n = ir::GetConstantDimension(valid[1]);
  CHECK_SPAN(columns > 0 && (!valid_n || *valid_n <= columns), arg->span_)
      << "MX GEMV bias storage must cover the active output rounded to a 64-byte Bias block";
  std::optional<TileOperand> dynamic_valid;
  if (!HasStaticValidShape(result)) {
    // Dynamic subview result types must carry explicit live validity operands.
    // This also keeps the windows consistent with the original Acc handle.
    dynamic_valid = TileOperand{codegen.NewTemp(), codegen.NewTemp()};
    codegen.Emit(dynamic_valid->first + ", " + dynamic_valid->second + " = pto.get_validshape " +
                 result_operand.first + " : " + result_operand.second);
    const auto ok = codegen.NewTemp();
    codegen.Emit(ok + " = arith.cmpi sle, " + dynamic_valid->second + ", " +
                 codegen.GetOrEmitConstant(columns, DataType::INDEX) + " : index");
    codegen.EmitCubeGuard(ok, "MX GEMV Bias window must cover active N");
  }
  if (columns != *result_n) {
    result_operand =
        GemvColumnWindow(result_operand, result, columns, valid, "gemv_acc_window", codegen, dynamic_valid);
  }
  const auto live_bias = codegen.GetStaticCubeOperandType(arg);
  if (columns == *bias_n && live_bias &&
      ir::tile_view_semantics::ShapeExprListsEquivalent(ir::GetValidShape(live_bias), valid)) {
    return GemvInput(arg, codegen);
  }
  return GemvColumnWindow({codegen.GetExprAsCode(arg), codegen.GetExprTypeAnnotation(arg)}, bias, columns,
                          valid, "gemv_bias_window", codegen, dynamic_valid);
}

static std::string MakePhasedMatmulCodegenPTO(AscendPtoTarget pto_target, const std::string& pto_op_name,
                                              size_t arity, const CallPtr& op,
                                              codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, pto_op_name, arity);
  CheckMatmulOperandArch(op, /*lhs_index=*/0, /*rhs_index=*/1, codegen);
  codegen.CheckCubeInstruction(op, 0, 1);
  if (pto_target == AscendPtoTarget::kA5 && IsOrdinaryGemv(op)) {
    std::vector<TileOperand> inputs;
    for (const auto& arg : op->args_) inputs.push_back(GemvInput(arg, codegen));
    codegen.Emit(pto_op_name + " " + pto_ops_detail::FormatInsOutsClause(inputs, {GemvResult(codegen)}) +
                 MatmulAttrs(op, codegen));
  } else {
    codegen.Emit(pto_op_name + " " + GenerateInsOutsClause(op, codegen) + MatmulAttrs(op, codegen));
  }
  return "";
}

// pto.ttrans ins(%src, %tmp : tile_type, tile_type). IR form: tile.transpose(src, axis0, axis1, tmp).
// tmp is pre-allocated by an IR-level tile.create so the memory allocator gives it a real UB
// address before codegen (required at --pto-level=level3).
static std::string MakeTileTransposeCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 4, op->span_)
      << "tile.transpose requires 4 arguments (src, axis0, axis1, tmp), got " << op->args_.size();

  std::string src_ssa = codegen.GetExprAsCode(op->args_[0]);
  std::string src_type = codegen.GetExprTypeAnnotation(op->args_[0]);
  std::string tmp_ssa = codegen.GetExprAsCode(op->args_[3]);
  std::string tmp_type = codegen.GetExprTypeAnnotation(op->args_[3]);
  if (src_type.empty()) src_type = tmp_type;
  if (tmp_type.empty()) tmp_type = src_type;
  EmitInsOuts(codegen, GetPtoNativeOpSpec("tile.transpose").native_op,
              {{src_ssa, src_type}, {tmp_ssa, tmp_type}});
  return std::string("");
}

// Single-operand tile ops whose output shape/type come from the AssignStmt
// context, so exactly one args_ entry is emitted as the ins() operand:
//   tile.col_expand -> pto.tcolexpand: emits the column vector (args_[1]); args_[0]
//                      (target) is kept only for shape/type inference.
//   tile.row_expand -> pto.trowexpand: emits the row vector (args_[1]); ditto.
//   tile.fillpad_expand -> pto.tfillpad: emits the source tile (args_[0]); PTOAS 0.58
//                      infers expand lowering when dst tile_buf is larger than src.
//                      args_[1] (shape tuple) is type-deduction only. The pad value
//                      and dst extents ride on the result tile-buf type.
struct SingleOperandOp {
  const char* ir_name;   // IR op name, for the arity CHECK message
  const char* pto_op;    // emitted pto op name
  size_t operand_idx;    // which args_ entry becomes the ins() operand
  const char* arg_desc;  // extra description in the arity message (e.g. " (src, shape)")
};

static std::string MakeSingleOperandCodegenPTO(const SingleOperandOp& spec, const CallPtr& op,
                                               codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_)
      << spec.ir_name << " requires 2 arguments" << spec.arg_desc << ", got " << op->args_.size();
  const ir::ExprPtr& operand = op->args_[spec.operand_idx];
  EmitInsOuts(codegen, spec.pto_op,
              {{codegen.GetExprAsCode(operand), codegen.GetExprTypeAnnotation(operand)}});
  return "";
}

// Shared driver for tile ops that carry an integer `mode` kwarg selecting an
// enum name, emitted as a `{<attr_key> = #pto<<attr_kind> NAME>}` config:
//   tile.cmp / tile.cmps -> {cmpMode = #pto<cmp NAME>}       (cmp_modes,   arity 2)
//   tile.cvt             -> {rmode   = #pto<round_mode NAME>} (round_modes, arity 1)
static std::string MakeModalCodegenPTO(const std::string& pto_op_name, size_t arity, const char* kwarg,
                                       const std::vector<std::string>& modes, const char* range_label,
                                       const char* attr_key, const char* attr_kind, const CallPtr& op,
                                       codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, pto_op_name, arity);
  int mode = op->GetKwarg<int>(kwarg);
  CHECK(mode >= 0 && mode < static_cast<int>(modes.size())) << range_label << " mode out of range: " << mode;
  std::string config_attr =
      std::string("{") + attr_key + " = #pto<" + attr_kind + " " + modes.at(mode) + ">}";
  codegen.Emit(pto_op_name + " " + GenerateInsOutsClause(op, codegen, config_attr));
  return "";
}

// Shared gate for tile.cmp / tile.cmps. Both lower onto pto-isa's `GenCmpCall`,
// which on A2/A3 short-circuits an int32 source onto `vcmpvs_eq` / `vcmpv_eq`
// and DISCARDS the requested mode -- an ordering compare then returns an
// equality mask with no diagnostic anywhere (pto-isa issue #321). Reject the
// pairing here so the user gets an error instead of wrong data.
bool SupportsAscendOrderingCompare(AscendPtoTarget target, const DataType& dtype) {
  return target == AscendPtoTarget::kA5 || dtype != DataType::INT32;
}

static OpSupportResult CheckDequantSupport(AscendPtoTarget target, const CallPtr& call) {
  if (target != AscendPtoTarget::kA5) return {OpSupportStatus::Supported, ""};
  const auto src = call->args_.empty() ? nullptr : As<ir::TileType>(call->args_[0]->GetType());
  if (!src || src->shape_.size() != 2) return {OpSupportStatus::Unknown, "dequant requires a 2D source tile"};
  const auto cols = As<ir::ConstInt>(src->shape_[1]);
  if (!cols) return {OpSupportStatus::Unknown, "dequant requires a static physical source width"};
  const auto valid = ir::GetValidShape(src);
  if (valid.size() != 2) return {OpSupportStatus::Unknown, "dequant requires 2D valid extents"};
  const auto valid_cols = As<ir::ConstInt>(valid[1]);
  // A5 reads 64 source values even for a masked tail. On a short row the last
  // read may continue into unused rows in the same allocation.
  constexpr int64_t kVectorLanes = 64;
  const auto rows = As<ir::ConstInt>(src->shape_[0]);
  const auto valid_rows = As<ir::ConstInt>(valid[0]);
  const int64_t width = valid_cols ? valid_cols->value_ : cols->value_;
  const int64_t last_load_end = (width + kVectorLanes - 1) / kVectorLanes * kVectorLanes;
  const int64_t spare_rows = rows && valid_rows ? rows->value_ - valid_rows->value_ : 0;
  if ((!valid_rows || valid_rows->value_ > 0) && last_load_end > cols->value_ &&
      spare_rows < (last_load_end - 1) / cols->value_) {
    return {OpSupportStatus::Unsupported,
            "A5 tile.dequant requires source storage to cover every 64-element vector through the final "
            "valid row. Pad the physical width or reserve unused rows"};
  }
  return {OpSupportStatus::Supported, ""};
}

static OpSupportResult CheckCompareSupport(AscendPtoTarget target, const CallPtr& call) {
  if (!call->HasKwarg("cmp_type")) {
    return {OpSupportStatus::Unknown, "comparison requires cmp_type"};
  }
  if (call->args_.empty() || !call->args_[0]) {
    return {OpSupportStatus::Unknown, "comparison requires a source tile"};
  }
  const auto src = As<ir::TileType>(call->args_[0]->GetType());
  if (!src) return {OpSupportStatus::Unknown, "comparison requires a source tile"};
  const int mode = call->GetKwarg<int>("cmp_type");
  if (mode >= 2 && mode <= 5 && !SupportsAscendOrderingCompare(target, src->dtype_)) {
    const std::string name = ir::IsOp(call, "tile.cmp") ? "pto.tcmp" : "pto.tcmps";
    return {OpSupportStatus::Unsupported,
            name + " cannot evaluate an ordering comparison (cmp_type 2-5: lt/le/gt/ge) on " +
                src->dtype_.ToString() +
                " values for target arch 'a2a3', which has no ordering compare for that element type and "
                "would silently produce an "
                "EQUALITY mask instead. Use cmp_type=0 (eq) or cmp_type=1 (ne), or cast the source to "
                "FP32 with tile.cast first (exact for |value| < 2^24)"};
  }
  return {OpSupportStatus::Supported, ""};
}

static std::string MakeCmpCodegenPTO(const std::string& pto_op_name, const CallPtr& op,
                                     codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, pto_op_name, 2);
  if (op->GetKwarg<int>("cmp_type") >= 2) {
    INTERNAL_CHECK_SPAN(As<ir::TileType>(op->args_[0]->GetType()), op->span_)
        << "Internal error: " << pto_op_name << " requires a TileType first operand";
  }
  const auto support = codegen.GetBackend().CheckOpSupport(op);
  CHECK_SPAN(support.status != OpSupportStatus::Unsupported, op->span_) << support.reason;
  return MakeModalCodegenPTO(pto_op_name, 2, "cmp_type", cmp_modes, "Tile cmp", "cmpMode", "cmp", op,
                             codegen_base);
}

// Emit the default PTO form without an explicit precision attribute, or append
// the exact PTOAS enum attribute after outs(...) for high-precision mode.
// Unlike cmp/cvt attributes, precision-op assembly formats place their
// attr-dict after the complete ins()/outs() clause.
static std::string MakePrecisionCodegenPTO(const std::string& pto_op_name, size_t arity,
                                           const char* attr_kind, const CallPtr& op,
                                           codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, pto_op_name, arity);
  const bool high_precision = op->GetKwarg<bool>("high_precision", false);
  std::string code = pto_op_name + " " + GenerateInsOutsClause(op, codegen);
  if (high_precision) {
    code += pto_ops_detail::FormatPrecisionAttribute(attr_kind);
    codegen.WarnIfHighPrecisionIgnored(op->op_->name_, pto_op_name, op->span_);
  }
  codegen.Emit(code);
  return "";
}

// PTO-ISA 83b1b2b52 uses one scratch row: candidate values, a 32-byte-aligned
// comparison mask, and a 32-byte address buffer. INT32 keeps the FP32 dividend,
// divisor and quotient chain in tmp so the sources stay read-only: three data
// areas for TREM, two for TREMS. HpScratchRequiredColsV in PTO-ISA reserves
// ten 64-float compensation vectors for each of up to eight batched vectors.
static int64_t GetA2A3RemainderScratchColumns(const std::shared_ptr<const ir::TileType>& src, bool is_trem,
                                              bool high_precision, const ir::Span& span) {
  const auto columns = As<ir::ConstInt>(src->shape_[1]);
  CHECK_SPAN(columns && columns->value_ > 0 && columns->value_ <= std::numeric_limits<int64_t>::max() / 4,
             span)
      << "A2/A3 remainder requires bounded positive static physical columns";
  const int64_t row_stride = ((columns->value_ + 7) / 8) * 8;
  const int64_t data_areas = src->dtype_ == DataType::INT32 ? (is_trem ? 3 : 2) : 1;
  int64_t required = data_areas * row_stride + ((row_stride + 255) / 256) * 8 + 8;
  if (high_precision) {
    constexpr int64_t kFp32LanesPerVector = 64;
    const auto valid_columns = As<ir::ConstInt>(ir::GetValidShape(src)[1]);
    const int64_t width = valid_columns ? valid_columns->value_ : columns->value_;
    const int64_t vectors = std::max<int64_t>(width / kFp32LanesPerVector, 1);
    const int64_t compensation = 10 * kFp32LanesPerVector * std::min<int64_t>(vectors, 8);
    const int64_t staged =
        192 * vectors + ((vectors + 3) / 4) * 8 + 8 + (vectors == 1 ? kFp32LanesPerVector : 0) + compensation;
    required = std::max(required, staged);
  }
  return required;
}

static std::string MakeRemainderCodegenPTO(AscendPtoTarget pto_target, const std::string& pto_op_name,
                                           size_t arity, const char* precision_attr_kind, const CallPtr& op,
                                           codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, pto_op_name, arity);
  auto src_type = As<ir::TileType>(op->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(src_type, op->span_)
      << "Internal error: " << op->op_->name_ << " first argument must be a TileType";

  const bool is_a5 = pto_target == AscendPtoTarget::kA5;
  if (!is_a5) {
    const bool is_floor_remainder = pto_op_name == "pto.trem" || pto_op_name == "pto.trems";
    const bool is_scalar_remainder = pto_op_name == "pto.trems" || pto_op_name == "pto.tfmods";
    const bool supported = is_floor_remainder
                               ? (src_type->dtype_ == DataType::INT32 || src_type->dtype_ == DataType::FP32)
                               : src_type->dtype_ == DataType::FP32;
    CHECK_SPAN(supported, op->span_)
        << op->op_->name_ << " with dtype " << src_type->dtype_.ToString()
        << " is not supported on A2/A3; tile.rem/tile.rems support INT32 or FP32, while "
           "tile.fmod/tile.fmods support FP32 only";

    const auto src_valid_shape = ir::GetValidShape(src_type);
    if (is_scalar_remainder) {
      const auto one = std::make_shared<ir::ConstInt>(1, DataType::INDEX, op->span_);
      for (size_t i = 0; i < src_valid_shape.size(); ++i) {
        CHECK_SPAN(ir::ProveValidExtentLessEqual(one, src_valid_shape[i]) == ir::ProofResult::kTrue,
                   op->span_)
            << op->op_->name_
            << " on A2/A3 requires every source valid_shape extent to be provably positive, but got "
            << ir::FormatShape(src_valid_shape);
      }
    }

    if (pto_op_name == "pto.trems" && src_type->dtype_ == DataType::INT32) {
      constexpr int64_t kA2A3Int32RemainderLimit = int64_t{1} << 24;
      if (auto scalar = As<ir::ConstInt>(op->args_[1])) {
        CHECK_SPAN(scalar->value_ >= -kA2A3Int32RemainderLimit && scalar->value_ <= kA2A3Int32RemainderLimit,
                   op->args_[1]->span_)
            << "tile.rems on A2/A3 requires an INT32 scalar in [-2^24, 2^24], but got " << scalar->value_;
      }
    }

    if (is_floor_remainder) {
      const auto& tmp = op->args_.back();
      auto tmp_type = As<ir::TileType>(tmp->GetType());
      INTERNAL_CHECK_SPAN(tmp_type, op->span_)
          << "Internal error: " << op->op_->name_ << " tmp argument must be a TileType";
      const auto tmp_valid_shape = ir::GetValidShape(tmp_type);
      INTERNAL_CHECK_SPAN(src_type->shape_.size() == 2 && src_valid_shape.size() == 2 &&
                              tmp_type->shape_.size() == 2 && tmp_valid_shape.size() == 2,
                          op->span_)
          << "Internal error: A2/A3 remainder source and tmp must be 2D";

      const auto tmp_memref = tmp_type->memref_.value_or(nullptr);
      INTERNAL_CHECK_SPAN(tmp_memref, op->span_)
          << "Internal error: " << op->op_->name_ << " tmp must carry a MemRef before PTO codegen";
      const size_t source_count = pto_op_name == "pto.trem" ? 2 : 1;
      for (size_t i = 0; i < source_count; ++i) {
        auto source_type = As<ir::TileType>(op->args_[i]->GetType());
        const auto source_memref = source_type ? source_type->memref_.value_or(nullptr) : nullptr;
        INTERNAL_CHECK_SPAN(source_memref, op->span_)
            << "Internal error: " << op->op_->name_ << " source must carry a MemRef before PTO codegen";
        CHECK_SPAN(!ir::MemRef::MayAlias(tmp_memref, source_memref), op->span_)
            << op->op_->name_ << " on A2/A3 requires tmp not to overlap source operand " << i;
      }

      const int64_t required_rows = pto_op_name == "pto.trem" ? 2 : 1;
      const int64_t required_columns = GetA2A3RemainderScratchColumns(
          src_type, pto_op_name == "pto.trem", op->GetKwarg<bool>("high_precision", false), op->span_);
      const auto required_col_expr =
          std::make_shared<ir::ConstInt>(required_columns, DataType::INDEX, op->span_);
      const auto required_row_expr =
          std::make_shared<ir::ConstInt>(required_rows, DataType::INDEX, op->span_);
      CHECK_SPAN(
          ir::ProveValidExtentLessEqual(required_row_expr, tmp_type->shape_[0]) == ir::ProofResult::kTrue,
          tmp->span_)
          << op->op_->name_ << " on A2/A3 requires tmp physical rows >= " << required_rows;
      CHECK_SPAN(
          ir::ProveValidExtentLessEqual(required_col_expr, tmp_type->shape_[1]) == ir::ProofResult::kTrue,
          tmp->span_)
          << op->op_->name_ << " on A2/A3 requires tmp physical columns >= " << required_columns;
      CHECK_SPAN(
          ir::ProveValidExtentLessEqual(required_row_expr, tmp_valid_shape[0]) == ir::ProofResult::kTrue,
          tmp->span_)
          << op->op_->name_ << " on A2/A3 requires tmp valid rows >= " << required_rows;
      CHECK_SPAN(
          ir::ProveValidExtentLessEqual(required_col_expr, tmp_valid_shape[1]) == ir::ProofResult::kTrue,
          tmp->span_)
          << op->op_->name_ << " on A2/A3 requires tmp valid columns >= " << required_columns;
    }
  }

  std::string result;
  if (precision_attr_kind != nullptr) {
    result = MakePrecisionCodegenPTO(pto_op_name, arity, precision_attr_kind, op, codegen_base);
  } else {
    result = MakeNaryCodegenPTO(pto_op_name, arity, op, codegen_base);
  }

  return result;
}

// Helper function for full op
static std::string MakeFullCodegenPTO(AscendPtoTarget pto_target, const std::string& pto_op_name,
                                      const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, pto_op_name, 2);
  const ir::ExprPtr& scalar = op->args_[1];
  auto tile = As<ir::TileType>(op->GetType());
  if (tile && (tile->dtype_ == DataType::INT64 || tile->dtype_ == DataType::UINT64) &&
      pto_target == AscendPtoTarget::kA5) {
    // A5 TEXPANDS has no 64-bit integer lane. TSETVAL takes an element
    // offset and preserves all 64 bits of the scalar without narrowing.
    int64_t count = 1;
    for (const auto& dim : tile->shape_) {
      const auto extent = codegen.GetConstIntValue(dim);
      INTERNAL_CHECK_SPAN(extent > 0 && count <= std::numeric_limits<int64_t>::max() / extent, op->span_)
          << "tile.full requires a representable static element count";
      count *= extent;
    }
    const auto end = codegen.GetOrEmitConstant(count, DataType::INDEX);
    const auto zero = codegen.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
    const auto one = codegen.GetOrEmitConstant(int64_t{1}, DataType::INDEX);
    const auto index = codegen.NewNamedTemp("fill_index");
    const auto fill =
        ir::GetScalarDtype(scalar) == tile->dtype_ ? scalar : ir::MakeCast(scalar, tile->dtype_, op->span_);
    const auto value = codegen.GetExprAsCode(fill);
    codegen.EmitStructural("scf.for " + index + " = " + zero + " to " + end + " step " + one + " {");
    codegen.IncreaseIndent();
    EmitInsOuts(codegen, "pto.tsetval", {{index, "index"}, {value, codegen.GetTypeString(tile->dtype_)}});
    codegen.DecreaseIndent();
    codegen.EmitStructural("}");
    return "";
  }
  EmitInsOuts(codegen, pto_op_name, {{codegen.GetExprAsCode(scalar), codegen.GetExprTypeAnnotation(scalar)}});
  return "";
}

// Helper function for Assign
static std::string MakeAssignCodegenPTO(const std::string& pto_op_name, const CallPtr& op,
                                        codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, pto_op_name, 2);
  std::string tile = codegen.GetExprAsCode(op->args_[0]);
  std::string addr = codegen.GetExprAsCode(op->args_[1]);
  codegen.Emit(pto_op_name + " ins(" + tile + ", " + addr + ")");
  return "";
}

// Helper function for Ci
static std::string MakeCiCodegenPTO(const std::string& pto_op_name, const CallPtr& op,
                                    codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2 || op->args_.size() == 3, op->span_)
      << "Operation:[" << pto_op_name << "] requires 2 or 3 arguments (start, shape[, tmp]), but got "
      << op->args_.size();
  const bool level3 =
      codegen.GetBackend().RequireExtension<AscendTargetSpec>().toolchain.requires_level3_tmp_scratch;
  bool descending = op->GetKwarg<bool>("descending");
  std::string src = codegen.GetExprAsCode(op->args_[0]);
  std::string src_type = codegen.GetExprTypeAnnotation(op->args_[0]);
  std::string tmp;
  std::string tmp_type;
  if (op->args_.size() == 3 && level3) {
    // A2/A3 level3 TCI verifies tmp/dst static valid_shape; bridge alloc_tile views.
    tmp = EnsureStaticViewTileSsa(op->args_[2], codegen, "ci_tmp_view");
    tmp_type = codegen.GetViewTileBufTypeStringFromTileType(As<ir::TileType>(op->args_[2]->GetType()));
  } else if (op->args_.size() == 3) {
    tmp = codegen.GetExprAsCode(op->args_[2]);
    tmp_type = codegen.GetExprTypeAnnotation(op->args_[2]);
  }
  std::string config_attr = descending ? "{descending = true}" : "{descending = false}";
  auto dst_var = codegen.GetCurrentResultVar();
  INTERNAL_CHECK_SPAN(dst_var, op->span_) << "Internal error: tile.ci requires an assignment target";
  auto dst_type = As<ir::TileType>(dst_var->GetType());
  INTERNAL_CHECK_SPAN(dst_type, op->span_) << "Internal error: tile.ci result must be a TileType";
  const std::string dst = (op->args_.size() == 3 && level3)
                              ? EnsureStaticViewTileSsa(dst_var, codegen, "ci_dst_view")
                              : codegen.GetCurrentResultTarget();
  const std::string dst_type_str = (op->args_.size() == 3 && level3)
                                       ? codegen.GetViewTileBufTypeStringFromTileType(dst_type)
                                       : codegen.GetCurrentResultTileBufTypeString();
  std::ostringstream oss;
  oss << pto_op_name << " ins(" << src;
  if (!tmp.empty()) {
    oss << ", " << tmp;
  }
  if (!src_type.empty() || !tmp_type.empty()) {
    oss << " : " << src_type;
    if (!tmp.empty()) oss << ", " << tmp_type;
  }
  oss << ") outs(" << dst;
  if (!dst_type_str.empty()) {
    oss << " : " << dst_type_str;
  }
  oss << ") " << config_attr;
  codegen.Emit(oss.str());
  return "";
}

// TTRI's upper/lower selector is only accepted through the generic MLIR form.
// Shape and optional valid_shape operands are type-only and are not emitted.
static std::string MakeTriCodegenPTO(AscendPtoTarget pto_target, const CallPtr& op,
                                     codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2 || op->args_.size() == 3, op->span_)
      << "Operation:[pto.ttri] requires 2 or 3 arguments (diagonal, shape, [valid_shape]), but got "
      << op->args_.size();
  auto result_type = As<ir::TileType>(op->GetType());
  INTERNAL_CHECK(result_type) << "tile.tri result must be a TileType";
  if (pto_target == AscendPtoTarget::kA2A3) {
    CHECK_SPAN(result_type->dtype_ != DataType::INT8 && result_type->dtype_ != DataType::UINT8 &&
                   result_type->dtype_ != DataType::BF16,
               op->span_)
        << "tile.tri dtype " << result_type->dtype_.ToString()
        << " is not supported on the 'a2a3' backend; use the A5 backend";
  }
  const bool upper = op->GetKwarg<bool>("upper", false);
  const std::string diagonal = codegen.GetExprAsCode(op->args_[0]);
  const std::string diagonal_type = codegen.GetExprTypeAnnotation(op->args_[0]);
  const std::string dst = codegen.GetCurrentResultTarget();
  const std::string dst_type = codegen.GetCurrentResultTileBufTypeString();

  std::ostringstream oss;
  oss << "\"pto.ttri\"(" << diagonal << ", " << dst << ") {upperOrLower = " << (upper ? 1 : 0)
      << " : i32} : (" << diagonal_type << ", " << dst_type << ") -> ()";
  codegen.Emit(oss.str());
  return "";
}

static std::string MakeGatherbCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, "pto.tgatherb", 2);
  auto src = AsVarLike(op->args_[0]);
  INTERNAL_CHECK(src) << "tile.gatherb src must be a Var or IterArg";
  auto src_type = As<ir::TileType>(src->GetType());
  INTERNAL_CHECK(src_type) << "tile.gatherb src must be a TileType";
  const std::string src_ssa = codegen.GetExprAsCode(op->args_[0]);
  if (const auto* subview = codegen.GetSubviewMaterialization(src_ssa)) {
    // Covers the whole address: the source's placed base plus the slice offset.
    // The view's own MemRef address may be symbolic (a runtime row), so it is not
    // re-checked below.
    CHECK_SPAN(subview->byte_offset_mod_32 == 0, op->span_)
        << "tile.gatherb source subview byte offset must be provably 32-byte aligned";
  } else if (src_type->memref_.has_value()) {
    auto byte_offset = As<ir::ConstInt>((*src_type->memref_)->byte_offset_);
    CHECK_SPAN(byte_offset, op->span_)
        << "tile.gatherb source base byte offset must be statically known and 32-byte aligned";
    // PtoAS memory planning deliberately keeps root-allocation offsets at the -1
    // sentinel. Concrete offsets are assigned by the conventional planner.
    if (byte_offset->value_ >= 0) {
      CHECK_SPAN(byte_offset->value_ % 32 == 0, op->span_)
          << "tile.gatherb source base byte offset must be 32-byte aligned";
    }
  }
  codegen.Emit("pto.tgatherb " + GenerateInsOutsClause(op, codegen));
  return "";
}

// Helper function for Random: emits pto.trandom.
// IR tile.random(key0, key1, counter0..3, shape) carries the shape tuple as the
// last arg for type deduction only; the hardware reads the destination extent
// from the result type, so only the 6 seed scalars are emitted as operands.
//
// The `rounds` attribute is special: ptoas' custom assembly format for
// pto.trandom has no trailing attr-dict slot (a `... {rounds = N}` suffix fails
// to parse). The PTOAS template defaults rounds to 10 when the attribute is
// absent, so the common rounds==10 case is emitted as the clean DPS custom form
//   pto.trandom ins(k0..c3 : i32 x6) outs(dst : dst_type)
// and a non-default rounds is attached via the MLIR generic op form, the only
// spelling ptoas accepts the attribute in:
//   "pto.trandom"(k0..c3, dst) {rounds = N : i32} : (i32 x6, dst_type) -> ()
static std::string MakeRandomCodegenPTO(const std::string& pto_op_name, const CallPtr& op,
                                        codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 7 || op->args_.size() == 8, op->span_)
      << "Operation:[" << pto_op_name
      << "] requires 7 or 8 arguments (key0, key1, counter0, counter1, counter2, "
         "counter3, shape, [valid_shape]), but got "
      << op->args_.size();
  int rounds = op->GetKwarg<int>("rounds", 10);
  std::vector<std::string> seeds;
  std::vector<std::string> seed_types;
  seeds.reserve(6);
  seed_types.reserve(6);
  for (size_t i = 0; i < 6; ++i) {
    seeds.push_back(codegen.GetExprAsCode(op->args_[i]));
    seed_types.push_back(codegen.GetExprTypeAnnotation(op->args_[i]));
  }
  const std::string dst = codegen.GetCurrentResultTarget();
  const std::string dst_type = codegen.GetCurrentResultTileBufTypeString();

  std::ostringstream oss;
  if (rounds == 10) {
    oss << pto_op_name << " ins(";
    for (size_t i = 0; i < 6; ++i) oss << (i ? ", " : "") << seeds[i];
    oss << " : ";
    for (size_t i = 0; i < 6; ++i) oss << (i ? ", " : "") << seed_types[i];
    oss << ") outs(" << dst;
    if (!dst_type.empty()) oss << " : " << dst_type;
    oss << ")";
  } else {
    oss << "\"" << pto_op_name << "\"(";
    for (size_t i = 0; i < 6; ++i) oss << seeds[i] << ", ";
    oss << dst << ") {rounds = " << rounds << " : i32} : (";
    for (size_t i = 0; i < 6; ++i) oss << seed_types[i] << ", ";
    oss << dst_type << ") -> ()";
  }
  codegen.Emit(oss.str());
  return "";
}

// Helper function for Print
static std::string MakePrintCodegenPTO(const std::string& pto_op_name, const CallPtr& op,
                                       codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_)
      << "Operation:" << pto_op_name << "] requires 1 argument, but got " << op->args_.size();
  std::string src = codegen.GetExprAsCode(op->args_[0]);
  codegen.Emit(pto_op_name + " ins(" + src + " | !pto.partition_tensor_view<MxNxdtype>)");
  return "";
}

static std::string MakePreluCodegenPTO(AscendPtoTarget pto_target, const CallPtr& op,
                                       codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, "pto.tprelu", 3);
  auto src_type = As<ir::TileType>(op->args_[0]->GetType());
  auto slope_type = As<ir::TileType>(op->args_[1]->GetType());
  auto tmp_type = As<ir::TileType>(op->args_[2]->GetType());
  INTERNAL_CHECK(src_type && slope_type && tmp_type);

  auto dst_var = codegen.GetCurrentResultVar();
  INTERNAL_CHECK_SPAN(dst_var, op->span_) << "Internal error: tile.prelu requires an assignment target";
  auto dst_type = As<ir::TileType>(dst_var->GetType());
  INTERNAL_CHECK_SPAN(dst_type, op->span_) << "Internal error: tile.prelu result must be a TileType";

  if (pto_target == AscendPtoTarget::kA5) {
    INTERNAL_CHECK_SPAN(src_type->memref_.has_value(), op->span_)
        << "Internal error: tile.prelu src must carry a MemRef before PTO codegen";
    INTERNAL_CHECK_SPAN(slope_type->memref_.has_value(), op->span_)
        << "Internal error: tile.prelu slope must carry a MemRef before PTO codegen";
    INTERNAL_CHECK_SPAN(tmp_type->memref_.has_value(), op->span_)
        << "Internal error: tile.prelu tmp must carry a MemRef before PTO codegen";
    INTERNAL_CHECK_SPAN(dst_type->memref_.has_value(), op->span_)
        << "Internal error: tile.prelu dst must carry a MemRef before PTO codegen";
    CHECK_SPAN(!ir::MemRef::MayAlias(*src_type->memref_, *dst_type->memref_), op->span_)
        << "tile.prelu on A5 requires dst not to overlap src";
    CHECK_SPAN(!ir::MemRef::MayAlias(*slope_type->memref_, *dst_type->memref_), op->span_)
        << "tile.prelu on A5 requires dst not to overlap slope";
    EmitInsOuts(codegen, "pto.tprelu",
                {{codegen.GetExprAsCode(op->args_[0]), codegen.GetExprTypeAnnotation(op->args_[0])},
                 {codegen.GetExprAsCode(op->args_[1]), codegen.GetExprTypeAnnotation(op->args_[1])},
                 {codegen.GetExprAsCode(op->args_[2]), codegen.GetExprTypeAnnotation(op->args_[2])}});
    return "";
  }

  CHECK_SPAN(tmp_type->dtype_ == DataType::UINT8, op->args_[2]->span_)
      << "tile.prelu on A2/A3 requires UINT8 tmp scratch, but got " << tmp_type->dtype_.ToString();
  const auto src_valid_shape = ir::GetValidShape(src_type);
  const auto tmp_valid_shape = ir::GetValidShape(tmp_type);
  const auto required_rows = ir::MakeAdd(
      src_valid_shape[0], std::make_shared<ir::ConstInt>(1, DataType::INDEX, op->span_), op->span_);
  ir::ExprPtr required_cols;
  if (auto const_cols = As<ir::ConstInt>(src_valid_shape[1])) {
    required_cols =
        std::make_shared<ir::ConstInt>((const_cols->value_ + 7) / 8, DataType::INDEX, const_cols->span_);
  } else {
    required_cols = ir::MakeFloorDiv(
        ir::MakeAdd(src_valid_shape[1],
                    std::make_shared<ir::ConstInt>(7, DataType::INDEX, src_valid_shape[1]->span_),
                    src_valid_shape[1]->span_),
        std::make_shared<ir::ConstInt>(8, DataType::INDEX, src_valid_shape[1]->span_),
        src_valid_shape[1]->span_);
  }
  CHECK_SPAN(ir::ProveValidExtentLessEqual(required_rows, tmp_type->shape_[0]) == ir::ProofResult::kTrue,
             op->args_[2]->span_)
      << "tile.prelu on A2/A3 requires UINT8 tmp physical rows >= src valid rows + 1";
  CHECK_SPAN(ir::ProveValidExtentLessEqual(required_cols, tmp_valid_shape[1]) == ir::ProofResult::kTrue,
             op->args_[2]->span_)
      << "tile.prelu on A2/A3 requires UINT8 tmp valid columns >= ceil(src valid columns / 8)";

  std::vector<std::pair<std::string_view, std::shared_ptr<const ir::TileType>>> operands = {
      {"src", src_type}, {"slope", slope_type}, {"tmp", tmp_type}, {"dst", dst_type}};
  std::vector<std::pair<std::string_view, ir::MemRefPtr>> regions;
  regions.reserve(operands.size());
  for (const auto& [name, type] : operands) {
    INTERNAL_CHECK_SPAN(type->memref_.has_value(), op->span_)
        << "Internal error: tile.prelu " << name << " must carry a MemRef before PTO codegen";
    regions.emplace_back(name, *type->memref_);
  }
  for (size_t i = 0; i < regions.size(); ++i) {
    for (size_t j = i + 1; j < regions.size(); ++j) {
      CHECK_SPAN(!ir::MemRef::MayAlias(regions[i].second, regions[j].second), op->span_)
          << "tile.prelu on A2/A3 requires src, slope, tmp, and dst to use pairwise non-overlapping "
             "memory regions, but "
          << regions[i].first << " overlaps " << regions[j].first;
    }
  }

  RequireStaticValidShapeForPtoas(src_type, "tile.prelu", "src", op->span_);
  RequireStaticValidShapeForPtoas(slope_type, "tile.prelu", "slope", op->span_);
  RequireStaticValidShapeForPtoas(tmp_type, "tile.prelu", "tmp", op->args_[2]->span_);
  RequireStaticValidShapeForPtoas(dst_type, "tile.prelu", "dst", op->span_);

  const std::string src_ssa = EnsureStaticViewTileSsa(op->args_[0], codegen, "prelu_src_view");
  const std::string slope_ssa = EnsureStaticViewTileSsa(op->args_[1], codegen, "prelu_slope_view");
  const std::string tmp_ssa = EnsureStaticViewTileSsa(op->args_[2], codegen, "prelu_tmp_view");
  const std::string dst_ssa = EnsureStaticViewTileSsa(dst_var, codegen, "prelu_dst_view");

  EmitInsOutsWithViewTypes(codegen, "pto.tprelu",
                           {{src_ssa, GetTileViewTypeAnnotation(op->args_[0], codegen)},
                            {slope_ssa, GetTileViewTypeAnnotation(op->args_[1], codegen)},
                            {tmp_ssa, GetTileViewTypeAnnotation(op->args_[2], codegen)}},
                           dst_ssa, dst_type);
  return "";
}

struct SimpleOpEntry {
  const char* op_name;
  const char* pto_op_name;  ///< nullptr uses the shared native specification.
  size_t arity;
  std::optional<size_t> i32_operand_idx = std::nullopt;
};

// clang-format off
static const SimpleOpEntry kSimpleOps[] = {
    // Tile x Tile arithmetic operations
    {"tile.add",             nullptr,                  2},
    {"tile.sub",             nullptr,                  2},
    {"tile.mul",             nullptr,                  2},
    // Tile x Tile partial-combine operations
    {"tile.part_add",        "pto.tpartadd",         2},
    {"tile.part_mul",        "pto.tpartmul",         2},
    {"tile.part_max",        "pto.tpartmax",         2},
    {"tile.part_min",        "pto.tpartmin",         2},
    // Tile x Tile bitwise operations
    {"tile.and",             "pto.tand",             2},
    {"tile.or",              "pto.tor",              2},
    {"tile.xor",             "pto.txor",             3},  // src0, src1, tmp
    {"tile.shl",             "pto.tshl",             2},
    {"tile.shr",             "pto.tshr",             2},
    // Tile x Tile comparison/selection operations
    {"tile.maximum",         nullptr,                  2},
    {"tile.minimum",         nullptr,                  2},
    // Unary operations
    {"tile.abs",             nullptr,                  1},
    {"tile.exp",             nullptr,                  1},
    {"tile.sqrt",            nullptr,                  1},
    // tile.rsqrt is registered with a custom codegen handler below (supports 1 or 2 args).
    {"tile.neg",             nullptr,                  1},
    {"tile.not",             "pto.tnot",             1},
    {"tile.relu",            nullptr,                  1},
    // Ternary operations (tile x tile + carry/select)
    {"tile.addc",            "pto.taddc",            3},
    {"tile.subc",            "pto.tsubc",            3},
    // Tile x Scalar operations
    {"tile.adds",            nullptr,                  2},
    {"tile.subs",            nullptr,                  2},
    {"tile.muls",            nullptr,                  2},
    {"tile.divs",            nullptr,                  2},
    {"tile.ands",            "pto.tands",            2},
    {"tile.ors",             "pto.tors",             2},
    {"tile.xors",            "pto.txors",            3},  // src0, scalar, tmp
    {"tile.shls",            "pto.tshls",            2, 1},
    {"tile.shrs",            "pto.tshrs",            2, 1},
    {"tile.maximums",        nullptr,                  2},
    {"tile.minimums",        nullptr,                  2},
    {"tile.lrelu",           nullptr,                  2},
    // Ternary scalar operations (tile x scalar + carry/select)
    {"tile.addsc",           "pto.taddsc",           3},
    {"tile.subsc",           "pto.tsubsc",           3},
    {"tile.selc",            "pto.tselc",            3},
    // Axis reduction/expansion operations
    {"tile.row_sum",        nullptr,                2},
    {"tile.row_max",        nullptr,                2},
    {"tile.row_min",        nullptr,                2},
    {"tile.row_prod",       nullptr,                2},
    {"tile.col_max",         nullptr,                1},
    {"tile.col_min",         nullptr,                1},
    {"tile.col_prod",        nullptr,                1},
    // Argmax/argmin reductions — int32 index output, require a tmp scratch tile.
    {"tile.row_argmax",      "pto.trowargmax",       2},
    {"tile.row_argmin",      "pto.trowargmin",       2},
    {"tile.col_argmax",      "pto.tcolargmax",       2},
    {"tile.col_argmin",      "pto.tcolargmin",       2},
    {"tile.col_expand_mul",  nullptr,                2},
    {"tile.col_expand_add",  nullptr,                2},
    {"tile.col_expand_div",  nullptr,                2},
    {"tile.col_expand_sub",  nullptr,                2},
    {"tile.col_expand_max",  nullptr,                2},
    {"tile.col_expand_min",  nullptr,                2},
    {"tile.col_expand_expdif", "pto.tcolexpandexpdif", 2},
    {"tile.row_expand_div", nullptr,                2},
    {"tile.row_expand_mul", nullptr,                2},
    {"tile.row_expand_sub", nullptr,                2},
    {"tile.row_expand_max", nullptr,                2},
    {"tile.row_expand_min", nullptr,                2},
    {"tile.row_expand_expdif", "pto.trowexpandexpdif", 2},
    // Padding operations
    {"tile.fillpad",         "pto.tfillpad",         1},
    // Data movement/layout operations
    {"tile.concat",          "pto.tconcat",          2},
    // tile.move has custom codegen (PTOAS same-handle elision and baked-address validation)
    {"tile.move_fp",         "pto.tmov.fp",          2},
    // tile.transpose has custom codegen (MakeTileTransposeCodegenPTO): pto.ttrans needs
    // ins(%src, %tmp : tile_type, tile_type) where %tmp is a scratch workspace tile, NOT
    // the axis-index integers that tile.transpose(src, axis0, axis1) carries in the IR.
    // tile.extract has custom codegen (see reg("tile.extract") below): the IR carries the
    // shape tuple as args_[3] purely for type deduction, so the generic N-ary lowering
    // would emit the tuple as a PTO operand — not what pto.textract expects.
    // Gather/scatter operations
    {"tile.gather",          "pto.tgather",          3},
    // tile.scatter and tile.scatter_mask are registered with custom codegen
    // handlers below (DPS — dst is `args_[0]`, aliased to the result via
    // set_output_reuses_input(0)).
    // Partial reduction operations
    {"tile.partadd",         "pto.tpartadd",         2},
    {"tile.partmax",         "pto.tpartmax",         2},
    {"tile.partmin",         "pto.tpartmin",         2},
};
// clang-format on

void RegisterElementwiseOps(Backend& backend, AscendPtoTarget pto_target,
                            const std::unordered_set<std::string>& exclude_ops) {
  // Register simple N-ary ops
  for (const auto& entry : kSimpleOps) {
    if (!ShouldRegister(exclude_ops, entry.op_name)) continue;
    std::string pto_op = entry.pto_op_name ? entry.pto_op_name : GetPtoNativeOpSpec(entry.op_name).native_op;
    size_t arity = entry.arity;
    std::optional<size_t> i32_operand_idx = entry.i32_operand_idx;
    auto reg_entry = backend.RegisterOp(entry.op_name);
    reg_entry.f_codegen([pto_op, arity, i32_operand_idx](const CallPtr& op, codegen::CodegenBase& codegen) {
      return MakeNaryCodegenPTO(pto_op, arity, op, codegen, i32_operand_idx);
    });
    if (std::string_view(entry.op_name) == "tile.gather") {
      reg_entry.f_check_support([&backend](const CallPtr& call) {
        for (const auto& arg : call->args_) {
          if (!arg) return OpSupportResult{OpSupportStatus::Unknown, "missing gather operand"};
          const auto result = backend.CheckTypeSupport(arg->GetType(), false);
          if (result.status != OpSupportStatus::Supported) return result;
        }
        return OpSupportResult{OpSupportStatus::Supported, ""};
      });
    }
    if (RequiresRowMajorLayout(entry.op_name)) {
      for (size_t i = 0; i < arity; ++i) {
        reg_entry.set_input_layout(i, ir::TileLayout::row_major);
      }
      reg_entry.set_output_layout(ir::TileLayout::row_major);
    }
  }

  struct RemainderOpEntry {
    const char* op_name;
    const char* pto_op_name;
    size_t arity;
    const char* precision_attr_kind;
  };
  static constexpr RemainderOpEntry kRemainderOps[] = {
      {"tile.rem", "pto.trem", 3, "rem_precision"},
      {"tile.rems", "pto.trems", 3, nullptr},
      {"tile.fmod", "pto.tfmod", 2, "fmod_precision"},
      {"tile.fmods", "pto.tfmods", 2, nullptr},
  };
  for (const auto& entry : kRemainderOps) {
    if (!ShouldRegister(exclude_ops, entry.op_name)) continue;
    auto reg_entry = backend.RegisterOp(entry.op_name);
    reg_entry.f_codegen([pto_target, entry](const CallPtr& op, codegen::CodegenBase& codegen) {
      return MakeRemainderCodegenPTO(pto_target, entry.pto_op_name, entry.arity, entry.precision_attr_kind,
                                     op, codegen);
    });
    for (size_t i = 0; i < entry.arity; ++i) {
      reg_entry.set_input_layout(i, ir::TileLayout::row_major);
    }
    reg_entry.set_output_layout(ir::TileLayout::row_major);
  }

  if (ShouldRegister(exclude_ops, "tile.prelu")) {
    auto entry = backend.RegisterOp("tile.prelu");
    if (pto_target == AscendPtoTarget::kA5) {
      // A5 TPRELU keeps the scratch operand in its ABI but never reads it.
      entry.f_alias_rule([](const CallPtr&) { return OpAliasRule{std::vector<size_t>{0, 1}}; });
    }
    entry.f_codegen([pto_target](const CallPtr& op, codegen::CodegenBase& codegen) {
      return MakePreluCodegenPTO(pto_target, op, codegen);
    });
    for (size_t i = 0; i < 3; ++i) {
      entry.set_input_layout(i, ir::TileLayout::row_major);
    }
    entry.set_output_layout(ir::TileLayout::row_major);
  }

  // Register ops with custom codegen logic
  auto reg = [&](const char* op_name, BackendCodegenFunc fn) {
    if (!ShouldRegister(exclude_ops, op_name)) return;
    backend.RegisterOp(op_name).f_codegen(std::move(fn));
  };

  if (ShouldRegister(exclude_ops, "tile.dequant")) {
    backend.RegisterOp("tile.dequant")
        .f_check_support([pto_target](const CallPtr& op) { return CheckDequantSupport(pto_target, op); })
        .f_codegen([](const CallPtr& op, codegen::CodegenBase& codegen) {
          const auto support = AsPto(codegen).GetBackend().CheckOpSupport(op);
          CHECK_SPAN(support.status != OpSupportStatus::Unsupported, op->span_) << support.reason;
          return MakeNaryCodegenPTO("pto.tdequant", 3, op, codegen);
        });
  }

  reg("tile.fillpad_inplace", [](const CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    CheckArity(op, "pto.tfillpad", 1);
    const auto& result_var = codegen.GetCurrentResultVar();
    INTERNAL_CHECK_SPAN(result_var, op->span_)
        << "Internal error: tile.fillpad_inplace requires a result variable";
    auto result_type = As<ir::TileType>(result_var->GetType());
    INTERNAL_CHECK_SPAN(result_type, op->span_)
        << "Internal error: tile.fillpad_inplace requires a TileType result";
    // MemRef-less writebacks already have an input-derived destination view
    // prepared by assignment codegen, regardless of the selected planner.
    if (!codegen.EmitTileAddr() && result_type->memref_) {
      // Filling reads the source's original extent and makes the entire result
      // valid. Preserve that distinction even when both use the same pad mode.
      // Local allocations support later validity updates; subviews and loop-
      // carried values keep their existing static-valid view lowering.
      const std::string src = codegen.GetExprAsCode(op->args_[0]);
      std::optional<MutableTileViewShape> valid_shape;
      if (codegen.IsMutableTileName(src)) {
        const auto dims =
            codegen::ExtractTileTypeInfo(*result_type, codegen.GetTypeString(result_type->dtype_));
        valid_shape = MutableTileViewShape{codegen.GetOrEmitConstant(dims.rows, DataType::INDEX),
                                           codegen.GetOrEmitConstant(dims.cols, DataType::INDEX)};
      }
      codegen.SetCurrentResultBuf(
          EnsureTileViewSsa(op->args_[0], result_type, codegen, "fillpad_dst_view", valid_shape));
    }
    codegen.Emit("pto.tfillpad " + GenerateInsOutsClause(op, codegen));
    return std::string("");
  });

  for (const char* op_name : {"tile.div", "tile.log", "tile.recip"}) {
    if (!ShouldRegister(exclude_ops, op_name)) continue;
    const auto spec = GetPtoNativeOpSpec(op_name);
    const size_t arity = std::string_view(op_name) == "tile.div" ? 2 : 1;
    auto reg_entry = backend.RegisterOp(op_name);
    reg_entry.f_codegen([spec, arity](const CallPtr& op, codegen::CodegenBase& codegen) {
      return MakePrecisionCodegenPTO(spec.native_op, arity, spec.precision_attribute, op, codegen);
    });
    for (size_t i = 0; i < arity; ++i) {
      reg_entry.set_input_layout(i, ir::TileLayout::row_major);
    }
    reg_entry.set_output_layout(ir::TileLayout::row_major);
  }

  // tile.row_expand_add follows the PTOAS overloads with and without tmp.
  // Its row-sensitive layout contract is validated by the IR op: the generic
  // backend layout repair may reshape [M, 1] to [1, M], which changes semantics.
  if (ShouldRegister(exclude_ops, "tile.row_expand_add")) {
    auto reg_entry = backend.RegisterOp("tile.row_expand_add");
    reg_entry.f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
      const size_t arity = op->args_.size();
      INTERNAL_CHECK_SPAN(arity == 2 || arity == 3, op->span_)
          << "tile.row_expand_add requires 2 or 3 arguments, but got " << arity;
      return MakeNaryCodegenPTO(GetPtoNativeOpSpec("tile.row_expand_add").native_op, arity, op, codegen);
    });
  }

  reg("tile.quant", [](const CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.size() == 2 || op->args_.size() == 3, op->span_)
        << "Internal error: tile.quant requires src, scale, and an optional offset";
    const char* quant_type = op->args_.size() == 2 ? "INT8_SYM" : "INT8_ASYM";
    codegen.Emit("pto.tquant " + GenerateInsOutsClause(op, codegen) + " {quant_type = #pto<quant_type " +
                 quant_type + ">}");
    return std::string("");
  });

  reg("tile.transpose", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTileTransposeCodegenPTO(op, codegen);
  });

  reg("tile.col_expand", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeSingleOperandCodegenPTO({"tile.col_expand", "pto.tcolexpand", 1, ""}, op, codegen);
  });
  reg("tile.row_expand", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeSingleOperandCodegenPTO({"tile.row_expand", "pto.trowexpand", 1, ""}, op, codegen);
  });
  reg("tile.fillpad_expand", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeSingleOperandCodegenPTO({"tile.fillpad_expand", "pto.tfillpad", 0, " (src, shape)"}, op,
                                       codegen);
  });

  // tile.cmp (TCMP): tile inputs and output must be row_major per ISA, exactly
  // as for its scalar sibling tile.cmps below. Both walk their operands as one
  // flat run of elements, so a col_major operand is read at the wrong addresses
  // and silently yields a wrong mask.
  if (ShouldRegister(exclude_ops, "tile.cmp")) {
    backend.RegisterOp("tile.cmp")
        .f_check_support([pto_target](const CallPtr& call) { return CheckCompareSupport(pto_target, call); })
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeCmpCodegenPTO("pto.tcmp", op, codegen);
        })
        .set_input_layout(0, ir::TileLayout::row_major)
        .set_input_layout(1, ir::TileLayout::row_major)
        .set_output_layout(ir::TileLayout::row_major);
  }

  // tile.rsqrt accepts 1 arg (basic) or 2 args (high-precision with tmp workspace).
  // The explicit high_precision attribute selects the algorithm; tmp only supplies
  // workspace. A5 needs the selector even when its scratch overload is used.
  // Per ISA, both inputs (when present) and the output must be row_major.
  if (ShouldRegister(exclude_ops, "tile.rsqrt")) {
    backend.RegisterOp("tile.rsqrt")
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          size_t arity = op->args_.size();
          INTERNAL_CHECK_SPAN(arity == 1 || arity == 2, op->span_)
              << "tile.rsqrt requires 1 or 2 arguments, but got " << arity;
          auto& pto_codegen = AsPto(codegen);
          std::string code = "pto.trsqrt " + GenerateInsOutsClause(op, pto_codegen);
          if (op->GetKwarg<bool>("high_precision", false)) {
            code += " {precisionType = #pto<rsqrt_precision high_precision>}";
          }
          pto_codegen.Emit(code);
          return std::string{};
        })
        .set_input_layout(0, ir::TileLayout::row_major)
        .set_input_layout(1, ir::TileLayout::row_major)
        .set_output_layout(ir::TileLayout::row_major);
  }

  // tile.col_sum (TCOLSUM): accepts 1 arg (sequential) or 2 args (tile + tmp for binary-tree).
  // PTOAS pairs tmp operand with isBinary attribute; both present or both absent.
  if (ShouldRegister(exclude_ops, "tile.col_sum")) {
    backend.RegisterOp("tile.col_sum")
        .f_alias_rule([pto_target](const CallPtr& call) {
          // A5 binary TCOLSUM reuses the same scratch rows for each vector of columns.
          // If dst overlaps scratch, later vectors can overwrite completed column sums.
          if (pto_target == AscendPtoTarget::kA5 && call->args_.size() == 2) {
            return OpAliasRule{std::vector<size_t>{1}};
          }
          return OpAliasRule{};
        })
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
          auto& codegen = AsPto(codegen_base);
          INTERNAL_CHECK_SPAN(op->args_.size() == 1 || op->args_.size() == 2, op->span_)
              << "tile.col_sum requires 1 or 2 arguments, but got " << op->args_.size();
          std::string config_attr = op->args_.size() == 2 ? " {isBinary = true}" : "";
          // PTOAS TColSumOp::verify() requires static src valid_shape to verify binary tmp before
          // PlanMemory runs. Bridge on A2/A3 and A5 at both level 2 and level 3, regardless of
          // RequiresLevel3TmpScratch() or EmitTileAddr().
          const bool needs_static_view = op->args_.size() == 2;
          if (needs_static_view) {
            auto src_type = ir::As<ir::TileType>(op->args_[0]->GetType());
            auto tmp_type = ir::As<ir::TileType>(op->args_[1]->GetType());
            auto dst_var = codegen.GetCurrentResultVar();
            auto dst_type = dst_var ? ir::As<ir::TileType>(dst_var->GetType()) : nullptr;
            INTERNAL_CHECK(src_type && tmp_type && dst_type);
            RequireStaticValidShapeForPtoas(src_type, "tile.col_sum", "src", op->span_);
            RequireStaticValidShapeForPtoas(tmp_type, "tile.col_sum", "tmp", op->args_[1]->span_);
            RequireStaticValidShapeForPtoas(dst_type, "tile.col_sum", "dst", op->span_);
            const std::string src_ssa = EnsureStaticViewTileSsa(op->args_[0], codegen, "colsum_src_view");
            const std::string tmp_ssa = EnsureStaticViewTileSsa(op->args_[1], codegen, "colsum_tmp_view");
            const std::string dst_ssa = EnsureStaticViewTileSsa(dst_var, codegen, "colsum_dst_view");
            EmitInsOutsWithViewTypes(codegen, GetPtoNativeOpSpec("tile.col_sum").native_op,
                                     {{src_ssa, GetTileViewTypeAnnotation(op->args_[0], codegen)},
                                      {tmp_ssa, GetTileViewTypeAnnotation(op->args_[1], codegen)}},
                                     dst_ssa, dst_type, config_attr);
          } else {
            codegen.Emit(std::string(GetPtoNativeOpSpec("tile.col_sum").native_op) + " " +
                         GenerateInsOutsClause(op, codegen, config_attr));
          }
          return std::string("");
        });
  }

  // tile.full (TEXPANDS): output is row_major per ISA
  if (ShouldRegister(exclude_ops, "tile.full")) {
    backend.RegisterOp("tile.full")
        .f_codegen([pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeFullCodegenPTO(pto_target, GetPtoNativeOpSpec("tile.full").native_op, op, codegen);
        })
        .set_output_layout(ir::TileLayout::row_major);
  }

  // tile.cmps (TCMPS): tile input and output must be row_major per ISA
  if (ShouldRegister(exclude_ops, "tile.cmps")) {
    backend.RegisterOp("tile.cmps")
        .f_check_support([pto_target](const CallPtr& call) { return CheckCompareSupport(pto_target, call); })
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeCmpCodegenPTO("pto.tcmps", op, codegen);
        })
        .set_input_layout(0, ir::TileLayout::row_major)
        .set_output_layout(ir::TileLayout::row_major);
  }

  reg("tile.assign", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeAssignCodegenPTO("pto.tassign", op, codegen);
  });
  if (ShouldRegister(exclude_ops, "tile.gatherb")) {
    backend.RegisterOp("tile.gatherb")
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeGatherbCodegenPTO(op, codegen);
        })
        .set_input_layout(0, ir::TileLayout::row_major)
        .set_input_layout(1, ir::TileLayout::row_major)
        .set_output_layout(ir::TileLayout::row_major);
  }

  reg("tile.ci", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeCiCodegenPTO("pto.tci", op, codegen);
  });

  if (ShouldRegister(exclude_ops, "tile.tri")) {
    backend.RegisterOp("tile.tri")
        .f_codegen([pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeTriCodegenPTO(pto_target, op, codegen);
        })
        .set_output_layout(ir::TileLayout::row_major);
  }

  // tile.random (TRANDOM): output must be row_major per ISA
  if (ShouldRegister(exclude_ops, "tile.random")) {
    backend.RegisterOp("tile.random")
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeRandomCodegenPTO("pto.trandom", op, codegen);
        })
        .set_output_layout(ir::TileLayout::row_major);
  }

  reg("tile.print", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakePrintCodegenPTO("pto.tprint", op, codegen);
  });

  // In-place accumulation ops (matmul_acc, gemv_acc): ptoas expects the
  // accumulator in ins() to be the same SSA value as outs().  InitMemRef
  // guarantees that the output shares the MemRef of the accumulator input
  // (via set_output_reuses_input), so we use the result buffer (dst) as the
  // accumulator operand instead of the IR-level input arg.
  //
  // The optional `init_cond` operand (args_[3]) makes the accumulator's initial
  // value conditional: where it holds, `dst` is overwritten with `lhs @ rhs`
  // rather than accumulated into.  The ISA carries this as one bit of the MAD's
  // Xt register, but the `pto.*` tile ops expose it only as the choice between
  // the accumulating and the non-accumulating op, so a runtime predicate lowers
  // to a branch over the two.  No phi is needed: both arms write `dst` in place.
  // Both ops reaching here accept the predicate: GEMV is a matmul whose M is 1,
  // run on the same cube MAD, so it carries the same `cmatrixInit` bit.
  auto make_acc_codegen = [pto_target](const std::string& pto_op, const std::string& init_pto_op) {
    return [pto_target, pto_op, init_pto_op](const ir::CallPtr& op,
                                             codegen::CodegenBase& codegen_base) -> std::string {
      auto& codegen = AsPto(codegen_base);
      INTERNAL_CHECK_SPAN(op->args_.size() == 3 || op->args_.size() == 4, op->span_)
          << pto_op << " requires 3 arguments (acc, lhs, rhs) or 4 with init_cond, but got "
          << op->args_.size();

      std::string dst = codegen.GetCurrentResultTarget();
      std::string lhs = codegen.GetExprAsCode(op->args_[1]);
      std::string rhs = codegen.GetExprAsCode(op->args_[2]);
      std::string dst_type = codegen.GetCurrentResultTileBufTypeString();
      std::string lhs_type = codegen.GetExprTypeAnnotation(op->args_[1]);
      std::string rhs_type = codegen.GetExprTypeAnnotation(op->args_[2]);
      CheckMatmulOperandArch(op, /*lhs_index=*/1, /*rhs_index=*/2, codegen);
      codegen.CheckCubeInstruction(op, 1, 2);
      if (pto_target == AscendPtoTarget::kA5 && IsOrdinaryGemv(op)) {
        std::tie(dst, dst_type) = GemvResult(codegen);
        std::tie(lhs, lhs_type) = GemvInput(op->args_[1], codegen);
        std::tie(rhs, rhs_type) = GemvInput(op->args_[2], codegen);
      }
      const std::string attrs = MatmulAttrs(op, codegen);

      // ins() carries the accumulator only on the accumulating form; the
      // initializing form reads lhs/rhs alone and writes dst from scratch.
      auto build = [&](bool initializing) {
        std::vector<std::string> operands = {lhs, rhs};
        std::vector<std::string> types = {lhs_type, rhs_type};
        if (!initializing) {
          operands.insert(operands.begin(), dst);
          types.insert(types.begin(), dst_type);
        }
        std::ostringstream inst;
        inst << (initializing ? init_pto_op : pto_op) << " ins(";
        for (size_t i = 0; i < operands.size(); ++i) {
          if (i > 0) inst << ", ";
          inst << operands[i];
        }
        // Type annotations must be all present or all absent: the `: t0, t1, ...`
        // clause is positional, so emitting a filtered subset would bind the
        // remaining types to the wrong operands. Mirrors make_mx_acc_codegen.
        const bool any_type_present =
            std::any_of(types.begin(), types.end(), [](const std::string& t) { return !t.empty(); });
        const bool all_types_present =
            std::all_of(types.begin(), types.end(), [](const std::string& t) { return !t.empty(); });
        INTERNAL_CHECK(!any_type_present || all_types_present)
            << "Internal error: " << (initializing ? init_pto_op : pto_op)
            << " operand type annotations must all be present or all absent, got a partial set";
        if (all_types_present) {
          inst << " : ";
          for (size_t i = 0; i < types.size(); ++i) {
            if (i > 0) inst << ", ";
            inst << types[i];
          }
        }
        inst << ") outs(" << dst;
        if (!dst_type.empty()) inst << " : " << dst_type;
        inst << ")" << attrs;
        return inst.str();
      };

      if (op->args_.size() == 3) {
        codegen.Emit(build(/*initializing=*/false));
        return "";
      }

      // A literal predicate picks one arm outright; only a runtime one branches.
      // A DSL `init_cond=True/False` and a predicate Simplify decided (e.g. a
      // replica's `ko + k*step == 0` after LowerPipelineLoops) both arrive as a
      // ConstBool; a BOOL-typed ConstInt is still accepted for IR built directly
      // through the bindings.  Missing either one leaves an `scf.if` on a
      // compile-time constant, doubling the emitted MADs.
      if (auto init_const = As<ir::ConstInt>(op->args_[3])) {
        codegen.Emit(build(/*initializing=*/init_const->value_ != 0));
        return "";
      }
      if (auto init_bool = As<ir::ConstBool>(op->args_[3])) {
        codegen.Emit(build(/*initializing=*/init_bool->value_));
        return "";
      }

      // Resolve the condition before opening the region so any instruction its
      // evaluation emits lands outside (and so dominates) both arms.
      std::string cond = codegen.GetExprAsCode(op->args_[3]);
      codegen.EmitStructural("scf.if " + cond + " {");
      codegen.IncreaseIndent();
      codegen.Emit(build(/*initializing=*/true));
      codegen.DecreaseIndent();
      codegen.EmitStructural("} else {");
      codegen.IncreaseIndent();
      codegen.Emit(build(/*initializing=*/false));
      codegen.DecreaseIndent();
      codegen.EmitStructural("}");
      return "";
    };
  };

  auto make_mx_codegen = [](const std::string& pto_op, size_t arity) {
    return [pto_op, arity](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) -> std::string {
      auto& codegen = AsPto(codegen_base);
      CheckArity(op, pto_op, arity);
      codegen.CheckCubeInstruction(op, 0, 2, codegen::PTOCodegen::MxMode::kGemm);
      codegen.Emit(pto_op + " " + GenerateInsOutsClause(op, codegen) + AccPhaseAttr(op));
      return "";
    };
  };

  // MX in-place acc (5 operands): same c_in==dst contract as make_acc_codegen,
  // kept separate so the non-MX 3-arg helper stays untouched.
  auto make_mx_acc_codegen = [](const std::string& pto_op) {
    return [pto_op](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) -> std::string {
      auto& codegen = AsPto(codegen_base);
      INTERNAL_CHECK_SPAN(op->args_.size() == 5, op->span_)
          << pto_op << " requires 5 arguments: acc, lhs, lhs_scale, rhs, rhs_scale, but got "
          << op->args_.size();

      codegen.CheckCubeInstruction(op, 1, 3, codegen::PTOCodegen::MxMode::kGemm);
      std::string dst = codegen.GetCurrentResultTarget();
      INTERNAL_CHECK(!dst.empty()) << "Internal error: " << pto_op
                                   << " Acc SSA must resolve (in-place c_in==dst)";
      std::string dst_type = codegen.GetCurrentResultTileBufTypeString();

      std::ostringstream acc_inst;
      acc_inst << pto_op << " ins(" << dst;
      std::vector<std::string> operand_types = {dst_type};
      for (size_t i = 1; i < op->args_.size(); ++i) {
        acc_inst << ", " << codegen.GetExprAsCode(op->args_[i]);
        operand_types.push_back(codegen.GetExprTypeAnnotation(op->args_[i]));
      }
      // Type annotations must be all present or all absent; a partial set
      // would desync the `: t0, t1, ...` clause from operand positions.
      const bool any_type_present = std::any_of(operand_types.begin(), operand_types.end(),
                                                [](const std::string& t) { return !t.empty(); });
      const bool all_types_present = std::all_of(operand_types.begin(), operand_types.end(),
                                                 [](const std::string& t) { return !t.empty(); });
      INTERNAL_CHECK(!any_type_present || all_types_present)
          << "Internal error: " << pto_op
          << " operand type annotations must all be present or all absent, got a partial set";
      if (all_types_present) {
        acc_inst << " : ";
        for (size_t i = 0; i < operand_types.size(); ++i) {
          if (i > 0) acc_inst << ", ";
          acc_inst << operand_types[i];
        }
      }
      acc_inst << ") outs(" << dst;
      if (!dst_type.empty()) acc_inst << " : " << dst_type;
      acc_inst << ")" << AccPhaseAttr(op);
      codegen.Emit(acc_inst.str());
      return "";
    };
  };

  auto make_mx_gemv_codegen = [](const std::string& pto_op, size_t arity, bool accumulates = false) {
    return [pto_op, arity, accumulates](const ir::CallPtr& op,
                                        codegen::CodegenBase& codegen_base) -> std::string {
      auto& codegen = AsPto(codegen_base);
      CheckArity(op, pto_op, arity);

      const size_t lhs = accumulates ? 1 : 0;
      codegen.CheckCubeInstruction(op, lhs, lhs + 2, codegen::PTOCodegen::MxMode::kGemv);
      auto result = GemvResult(codegen);
      std::vector<TileOperand> ins;
      if (accumulates) ins.push_back(result);
      for (size_t i = lhs; i < arity; ++i) {
        ins.push_back(i == lhs + 4 ? MxGemvBias(op->args_[i], result, codegen)
                                   : GemvInput(op->args_[i], codegen));
      }
      codegen.Emit(pto_op + " " + pto_ops_detail::FormatInsOutsClause(ins, {result}) + AccPhaseAttr(op));
      return "";
    };
  };

  auto reg_matrix = [&](const char* name, CubeOpFamily family, size_t lhs, BackendCodegenFunc emit) {
    if (!ShouldRegister(exclude_ops, name)) return;
    backend.RegisterOp(name)
        .f_check_support([&backend, family, lhs](const CallPtr& call) {
          return CheckAscendMatmulSupport(backend, family, call, lhs, lhs + 1);
        })
        .f_codegen(std::move(emit));
  };
  reg_matrix("tile.matmul", CubeOpFamily::kMatmul, 0,
             [pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
               return MakePhasedMatmulCodegenPTO(pto_target, "pto.tmatmul", 2, op, codegen);
             });
  reg_matrix("tile.matmul_acc", CubeOpFamily::kMatmul, 1, make_acc_codegen("pto.tmatmul.acc", "pto.tmatmul"));
  reg_matrix("tile.matmul_bias", CubeOpFamily::kMatmul, 0,
             [pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
               return MakePhasedMatmulCodegenPTO(pto_target, "pto.tmatmul.bias", 3, op, codegen);
             });
  reg_matrix("tile.gemv", CubeOpFamily::kGemv, 0,
             [pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
               return MakePhasedMatmulCodegenPTO(pto_target, "pto.tgemv", 2, op, codegen);
             });
  reg_matrix("tile.gemv_acc", CubeOpFamily::kGemv, 1, make_acc_codegen("pto.tgemv.acc", "pto.tgemv"));
  reg("tile.matmul_mx", make_mx_codegen("pto.tmatmul.mx", 4));
  reg("tile.matmul_mx_acc", make_mx_acc_codegen("pto.tmatmul.mx.acc"));
  reg("tile.matmul_mx_bias", make_mx_codegen("pto.tmatmul.mx.bias", 5));
  reg("tile.gemv_mx", make_mx_gemv_codegen("pto.tgemv.mx", 4));
  reg("tile.gemv_mx_acc", make_mx_gemv_codegen("pto.tgemv.mx.acc", 5, /*accumulates=*/true));
  reg("tile.gemv_mx_bias", make_mx_gemv_codegen("pto.tgemv.mx.bias", 5));
  reg_matrix("tile.gemv_bias", CubeOpFamily::kGemv, 0,
             [pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
               return MakePhasedMatmulCodegenPTO(pto_target, "pto.tgemv.bias", 3, op, codegen);
             });
}
}  // namespace backend
}  // namespace pypto
