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
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/layout_contract.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/codegen/codegen_base.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/packed_fp4_cast.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/backend/ascend/pto_ops_internal.h"

namespace pypto::backend {

using ir::tile_view_semantics::TileLayoutSpec;

namespace {

using ir::As;
using ir::CallPtr;
using pto_ops_detail::AsPto;
using pto_ops_detail::EmitInsOutsWithViewTypes;
using pto_ops_detail::EnsureStaticViewTileSsa;
using pto_ops_detail::GenerateInsOutsClause;
using pto_ops_detail::GetTileViewTypeAnnotation;
using pto_ops_detail::RequireStaticValidShapeForPtoas;
using pto_ops_detail::round_modes;

// Target differences belong to this operator and are captured at registration.

std::string EnsurePackedFp4DnStaticView(const ir::ExprPtr& expr, codegen::PTOCodegen& codegen,
                                        const std::string& name_hint) {
  const auto tile_type = As<ir::TileType>(expr->GetType());
  INTERNAL_CHECK_SPAN(tile_type, expr->span_) << "Internal error: dense DN cast view requires a TileType";
  if (!tile_type->dtype_.IsPackedFp4()) {
    return EnsureStaticViewTileSsa(expr, codegen, name_hint);
  }
  // PTOAS treshape does not accept custom FP4 types. Bind a descriptor with
  // static valid dimensions to the existing planned address instead: TCVT's
  // contiguous DN implementation is selected by the descriptor's static type.
  const auto memref = ir::GetDefinedMemRef(tile_type);
  const auto offset = memref ? As<ir::ConstInt>(memref->byte_offset_) : nullptr;
  CHECK_SPAN(codegen.EmitTileAddr() && offset, expr->span_)
      << "Packed FP4 DN cast requires static PYPTO or DSA_RP memory allocation; "
         "use ND storage with the PTOAS memory planner";
  const std::string view = codegen.NewNamedTemp(name_hint);
  const std::string view_type = codegen.GetViewTileBufTypeStringFromTileType(tile_type);
  const std::string address = codegen.GetOrEmitConstant(offset->value_, DataType::INT64);
  codegen.RegisterTileBufType(view, view_type, tile_type);
  codegen.Emit(view + " = pto.alloc_tile addr = " + address + " : " + view_type);
  return view;
}

// PTOAS v0.74 verifies the direct decoder's packed-axis valid columns from
// descriptor types, not alloc operands. Rebind the already-planned address
// with static columns while retaining runtime valid rows and slot addresses.
// No data is moved and the ordinary mutable allocation remains the owner.
std::string EnsureDirectFp4CastView(const ir::ExprPtr& expr, codegen::PTOCodegen& codegen,
                                    const std::string& name_hint) {
  const auto tile = As<ir::TileType>(expr->GetType());
  INTERNAL_CHECK_SPAN(tile, expr->span_) << "Internal error: direct FP4 cast view requires a TileType";
  const auto memref = tile->memref_.value_or(nullptr);
  CHECK_SPAN(codegen.EmitTileAddr() && memref && memref->byte_offset_, expr->span_)
      << "Direct FP4 to FP8 casts require addressed PYPTO or DSA_RP tiles for static-column descriptors";
  const auto valid = ir::GetValidShape(tile);
  INTERNAL_CHECK_SPAN(valid.size() == 1 || valid.size() == 2, expr->span_)
      << "Internal error: direct FP4 cast view must have rank one or two";
  const auto columns = As<ir::ConstInt>(valid.back());
  CHECK_SPAN(columns, expr->span_) << "Direct FP4 to FP8 casts require static valid columns; use the BF16 "
                                      "cast explicitly for dynamic columns";
  auto components = codegen::ExtractTileTypeInfo(*tile, codegen.GetTypeString(tile->dtype_));
  components.v_col = columns->value_;
  components.v_col_dynamic = false;
  const auto rows = valid.size() == 1 ? std::make_shared<ir::ConstInt>(1, DataType::INDEX, expr->span_)
                                      : As<ir::ConstInt>(valid[0]);
  const bool static_rows = rows && rows->value_ > 0;
  if (static_rows) {
    components.v_row = rows->value_;
    components.v_row_dynamic = false;
  }
  const auto type = codegen::FormatTileBufTypeString(
      "vec", components.dtype_str, components.rows, components.cols, components.blayout, components.slayout,
      components.fractal, components.pad, components.compact, components.v_row, components.v_col,
      components.v_row_dynamic, components.v_col_dynamic);
  const auto view = codegen.NewNamedTemp(name_hint);
  const auto operand = codegen.GetExprAsCode(expr);
  if (const auto* subview = codegen.GetSubviewMaterialization(operand)) {
    if (tile->dtype_ == DataType::FP4E2M1X2) {
      CHECK_SPAN(subview->byte_offset_mod_32 == 0, expr->span_)
          << "Direct FP4 to FP8 conversion requires a provably 32-byte-aligned source subview; "
             "use packed column offsets divisible by 32, or load the window into its own aligned tile";
    }
    // A slice's SSA preserves its parent pitch and runtime byte offset; its
    // inherited MemRef can lose both. Keep that provenance through a zero-offset
    // view while spelling the static valid columns required by the decoder.
    const auto zero = codegen.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
    const auto row_value = static_rows ? codegen.GetOrEmitConstant(rows->value_, DataType::INDEX)
                                       : codegen.EmitCastToIndex(valid[0], codegen.GetExprAsCode(valid[0]));
    const auto col_value = codegen.GetOrEmitConstant(columns->value_, DataType::INDEX);
    codegen.RegisterTileBufType(view, type, tile);
    codegen.Emit(view + " = pto.subview " + operand + "[" + zero + ", " + zero + "] sizes [" +
                 std::to_string(components.rows) + ", " + std::to_string(components.cols) + "] valid [" +
                 row_value + ", " + col_value + "] : " + codegen.GetSSATileBufType(operand) + " -> " + type);
    return view;
  }
  const auto address =
      codegen.EmitCastToI64(memref->byte_offset_, codegen.GetExprAsCode(memref->byte_offset_));
  std::string allocation = view + " = pto.alloc_tile addr = " + address;
  if (!static_rows) {
    const auto row_value = codegen.EmitCastToIndex(valid[0], codegen.GetExprAsCode(valid[0]));
    allocation += " valid_row = " + row_value;
  }
  codegen.RegisterTileBufType(view, type, tile);
  codegen.Emit(allocation + " : " + type);
  return view;
}

// PTOAS v0.60 makeTCvtTmpType head block: 4 bytes * 64 cols * min(cols/64, 255).
constexpr int64_t kTcvtHeadBlockCols = 64;
constexpr int64_t kTcvtHeadBlockBytes = 4;
constexpr int64_t kTcvtHeadMaxBlocks = 255;
constexpr int64_t kTcvtTailRowBytes = 32;
constexpr int64_t kTcvtFp16HalfToI8Base = 128;
constexpr int64_t kTcvtMinScratchBytes = 32;
constexpr int64_t kTcvtScratchAlignBytes = 32;

int64_t CeilDivI64(int64_t num, int64_t den) { return (num + den - 1) / den; }

OpScratchPlan PlanCastScratch(AscendPtoTarget target, const OpScratchRequest& request) {
  const auto& src_tile = request.source_tile;
  if (src_tile && request.source_dtype && src_tile->dtype_ != *request.source_dtype) {
    return {OpScratchStatus::Unsupported, std::nullopt, "TCVT source dtype disagrees with source tile"};
  }
  if (target == AscendPtoTarget::kA5 || request.saturating.value_or(false)) {
    return {OpScratchStatus::NotRequired, std::nullopt, ""};
  }
  const auto source_dtype = src_tile ? std::optional<DataType>(src_tile->dtype_) : request.source_dtype;
  if (!source_dtype || !request.target_dtype) {
    return {OpScratchStatus::Unknown, std::nullopt, "TCVT source and target dtypes are required"};
  }
  const DataType dst = *request.target_dtype;
  // A2/A3 emulates these OFF conversions with a vector helper. INT4 uses a
  // native saturating vconv; the other pairs do not need compiler scratch.
  const bool helper_pair = (*source_dtype == DataType::FP32 && dst == DataType::INT16) ||
                           (*source_dtype == DataType::FP16 &&
                            (dst == DataType::INT16 || dst == DataType::INT8 || dst == DataType::UINT8));
  if (!helper_pair) return {OpScratchStatus::NotRequired, std::nullopt, ""};
  if (!request.saturating) {
    return {OpScratchStatus::Unknown, std::nullopt, "TCVT effective saturation mode is required"};
  }
  if (!src_tile) {
    return {OpScratchStatus::Unknown, std::nullopt, "TCVT scratch sizing requires source tile geometry"};
  }
  const auto& src_shape = src_tile->shape_;
  const auto valid_shape = ir::GetValidShape(src_tile);
  if (src_shape.size() != 2 || valid_shape.size() != 2) {
    return {OpScratchStatus::Unsupported, std::nullopt,
            "A2/A3 narrowing tile.cast scratch requires a 2D source tile"};
  }
  const auto rows_ci = ir::As<ir::ConstInt>(valid_shape[0]);
  const auto cols_ci = ir::As<ir::ConstInt>(valid_shape[1]);
  const auto src_cols_ci = ir::As<ir::ConstInt>(src_shape[1]);
  if (!rows_ci || !cols_ci || !src_cols_ci) {
    return {OpScratchStatus::Unknown, std::nullopt,
            "A2/A3 non-saturating narrowing tile.cast requires static source shape "
            "and valid_shape to size its scratch tile"};
  }
  // Match PTOAS makeTCvtTmpType. INT8 [1, bytes] expresses the byte capacity
  // as element geometry; it does not constrain a caller-provided tmp tile.
  const int64_t rows = rows_ci->value_;
  const int64_t cols = cols_ci->value_;
  const int64_t src_cols = src_cols_ci->value_;
  int64_t bytes = 0;
  if (*source_dtype == DataType::FP32) {
    if (rows > 0 && cols > 0) {
      const int64_t head = kTcvtHeadBlockBytes * kTcvtHeadBlockCols *
                           std::min<int64_t>(cols / kTcvtHeadBlockCols, kTcvtHeadMaxBlocks);
      const int64_t remainder = cols % kTcvtHeadBlockCols;
      const int64_t tail =
          remainder == 0
              ? 0
              : kTcvtTailRowBytes * ((std::min<int64_t>(rows, kTcvtHeadMaxBlocks) - 1) * (src_cols / 8) +
                                     CeilDivI64(remainder, 8));
      bytes = std::max(head, tail);
    }
  } else if (*source_dtype == DataType::FP16 && cols > 0) {
    const int64_t width = std::min<int64_t>(cols, kTcvtHeadBlockCols);
    const int64_t half_to_i16 = kTcvtTailRowBytes * CeilDivI64(width, 8);
    const int64_t half_to_i8 =
        std::max(half_to_i16, kTcvtFp16HalfToI8Base + kTcvtTailRowBytes * CeilDivI64(width, 16));
    bytes = (dst == DataType::INT8 || dst == DataType::UINT8) ? half_to_i8 : half_to_i16;
  }
  bytes = std::max<int64_t>(kTcvtMinScratchBytes,
                            CeilDivI64(bytes, kTcvtScratchAlignBytes) * kTcvtScratchAlignBytes);
  return {OpScratchStatus::Required, TileScratchSpec{DataType::INT8, 1, bytes}, ""};
}
// A2/A3 scratch-backed tcvt requires static validity in both forms: level3
// verifies an explicit tmp, while level2 sizes an implicit tmp in PlanMemory.
// alloc_tile types keep v_row=?, v_col=?, so bridge src/dst without changing
// their allocation handles or allocating scratch on behalf of level2.
//
// Both forms carry the same config attr-dict, so the rounding mode and the
// destination saturation are rendered once, before the form splits. `satmode` is
// always stamped: the IR records only a deviation from the destination's default,
// and `GetEmittedSaturationMode` resolves both the default and the "whatever the
// target does" case a float destination leaves open. Omitting the attribute
// instead would hand the decision to the assembler, whose own default for an
// omitted `satmode` flipped OFF -> ON in PTOAS v0.63.
std::string MakeTcvtCodegenPTO(const Backend& backend, AscendPtoTarget target, const CallPtr& op,
                               codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 1 || op->args_.size() == 2, op->span_)
      << "tile.cast requires 1 or 2 arguments (src[, tmp]), but got " << op->args_.size();

  if (codegen.EmitTileAddr() &&
      ir::op_predicates::CastRequiresDisjointSource(op, target == AscendPtoTarget::kA2A3)) {
    const auto source_type = As<ir::TileType>(op->args_[0]->GetType());
    const auto result = codegen.GetCurrentResultVar();
    const auto result_type = result ? As<ir::TileType>(result->GetType()) : nullptr;
    INTERNAL_CHECK_SPAN(source_type && result_type, op->span_)
        << "Internal error: tile.cast requires source and result TileTypes before PTO codegen";
    const auto source_memref = source_type->memref_.value_or(nullptr);
    const auto result_memref = result_type->memref_.value_or(nullptr);
    INTERNAL_CHECK_SPAN(result_memref, op->span_)
        << "Internal error: tile.cast requires a result MemRef before PTO codegen";
    // TPOP tiles and their views are backed by reserved pipe storage, not a
    // general-pool MemRef. Their runtime-owned address cannot be compared here.
    if (source_memref) {
      // At level3 offsets are physical addresses, even for distinct allocation
      // bases. Compare complete byte windows, not just base or pointer equality.
      ir::arith::Analyzer analyzer;
      const auto distance = As<ir::ConstInt>(analyzer.Simplify(std::make_shared<ir::Sub>(
          result_memref->byte_offset_, source_memref->byte_offset_, DataType::INT64, op->span_)));
      bool overlaps = ir::MemRef::MayAlias(source_memref, result_memref);
      if (distance) {
        // Subtracting a shared symbolic address also exposes a constant distance.
        overlaps = distance->value_ >= 0
                       ? static_cast<uint64_t>(distance->value_) < source_memref->size_
                       : static_cast<uint64_t>(-(distance->value_ + 1)) + 1 < result_memref->size_;
      }
      CHECK_SPAN(!overlaps, op->span_)
          << "tile.cast from " << source_type->dtype_.ToString() << " to " << result_type->dtype_.ToString()
          << " requires non-overlapping source and destination memory on "
          << backend.RequireExtension<AscendTargetSpec>().toolchain.pto_target_arch;
    }
  }

  const int mode = op->GetKwarg<int>("mode");
  INTERNAL_CHECK_SPAN(mode >= 0 && mode < static_cast<int>(round_modes.size()), op->span_)
      << "Internal error: tile.cast round mode out of range: " << mode;
  std::string config_attr = "{rmode = #pto<round_mode " + round_modes.at(mode) + ">";
  const int saturation_mode = ir::GetEmittedSaturationMode(op);
  INTERNAL_CHECK_SPAN(ir::IsValidSaturationMode(saturation_mode), op->span_)
      << "Internal error: tile.cast saturation_mode out of range: " << saturation_mode;
  config_attr += ", satmode = #pto<saturation_mode " + ir::SaturationModeToPTOString(saturation_mode) + ">";
  config_attr += "}";

  auto src_type = ir::As<ir::TileType>(op->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(src_type, op->span_) << "Internal error: tile.cast source must be TileType";
  const bool dense_fp4_dn = ir::IsDensePackedFp4DnCast(op);
  const auto src_view = ir::tile_view_semantics::GetEffectiveTileView(*src_type);
  if (ir::IsDirectFp4E2M1ToFp8Cast(op)) {
    CHECK_SPAN(target == AscendPtoTarget::kA5, op->span_)
        << "Direct FP4E2M1X2 to FP8E4M3FN conversion requires the A5 target";
    const auto result = codegen.GetCurrentResultVar();
    const auto dst_type = result ? As<ir::TileType>(result->GetType()) : nullptr;
    INTERNAL_CHECK_SPAN(dst_type, op->span_) << "Internal error: FP4 to FP8 cast requires a result TileType";
    const auto dst_view = ir::tile_view_semantics::GetEffectiveTileView(*dst_type);
    const auto dst_layout = TileLayoutSpec::From(dst_view);
    const bool dst_nz = dst_layout == TileLayoutSpec::NZ();
    const bool dst_nd = dst_layout.IsND();
    CHECK_SPAN((src_type->shape_.size() == 1 || src_type->shape_.size() == 2) &&
                   TileLayoutSpec::From(src_view).IsND() && src_view.compact == ir::CompactMode::null,
               op->span_)
        << "Direct FP4E2M1X2 to FP8E4M3FN conversion requires a non-compact rank-one or rank-two ND source";
    if (!src_view.stride.empty()) {
      const auto column_stride = As<ir::ConstInt>(src_view.stride.back());
      const auto columns = As<ir::ConstInt>(src_type->shape_.back());
      const auto row_stride = src_view.stride.size() == 2 ? As<ir::ConstInt>(src_view.stride[0]) : nullptr;
      const bool dense_row =
          src_type->shape_.size() == 1 || (row_stride && columns && row_stride->value_ == columns->value_);
      CHECK_SPAN(src_view.stride.size() == src_type->shape_.size() && dense_row && column_stride &&
                     column_stride->value_ == 1,
                 op->span_)
          << "Direct FP4E2M1X2 to FP8E4M3FN conversion requires contiguous ND source strides";
    }
    const auto carrier_cols = As<ir::ConstInt>(src_type->shape_.back());
    CHECK_SPAN(carrier_cols && carrier_cols->value_ >= 32 && carrier_cols->value_ % 32 == 0, op->span_)
        << "Direct FP4E2M1X2 to FP8E4M3FN conversion requires physical carrier columns divisible by 32; "
           "pad the source tile and use valid_shape for a narrower window";
    CHECK_SPAN(dst_nd || dst_nz, op->span_)
        << "Direct FP4E2M1X2 to FP8E4M3FN conversion supports ND or standard 512-byte NZ output";
    CHECK_SPAN(dst_nz || dst_view.compact == ir::CompactMode::null, op->span_)
        << "Direct FP4E2M1X2 to FP8E4M3FN ND output requires compact=null";
    CHECK_SPAN(dst_view.compact != ir::CompactMode::row_plus_one ||
                   ir::tile_view_semantics::ShapeExprListsEquivalent(src_view.valid_shape, src_type->shape_),
               op->span_)
        << "RowPlusOne FP4 to FP8 conversion requires the full source tile to be valid";
    if (dst_nz) {
      const auto rows = As<ir::ConstInt>(dst_type->shape_[0]);
      CHECK_SPAN(rows && rows->value_ % 16 == 0, op->span_)
          << "Direct FP4E2M1X2 to FP8E4M3FN NZ output requires physical rows divisible by 16; use "
             "valid_shape for row tails";
    }
  }
  CHECK_SPAN(!(src_type->dtype_.IsPackedFp4() || op->GetKwarg<DataType>("target_type").IsPackedFp4()) ||
                 src_view.blayout != ir::TileLayout::col_major || dense_fp4_dn,
             op->span_)
      << "Packed FP4 DN casts require full static dense tiles with zero start_offset; "
         "use ND storage for partial or padded views";
  if (dense_fp4_dn) {
    CHECK_SPAN(target == AscendPtoTarget::kA5, op->span_) << "Packed FP4 DN casts require the A5 target";
    const auto dst_var = codegen.GetCurrentResultVar();
    const auto dst_type = dst_var ? As<ir::TileType>(dst_var->GetType()) : nullptr;
    INTERNAL_CHECK_SPAN(dst_type, op->span_) << "Internal error: dense DN cast requires a result TileType";
    const std::string src_ssa = EnsurePackedFp4DnStaticView(op->args_[0], codegen, "tcvt_dn_src");
    const std::string dst_ssa = EnsurePackedFp4DnStaticView(dst_var, codegen, "tcvt_dn_dst");
    EmitInsOutsWithViewTypes(codegen, "pto.tcvt",
                             {{src_ssa, codegen.GetViewTileBufTypeStringFromTileType(src_type)}}, dst_ssa,
                             dst_type, config_attr);
    return "";
  }
  if (ir::IsDirectFp4E2M1ToFp8Cast(op)) {
    const auto result = codegen.GetCurrentResultVar();
    INTERNAL_CHECK_SPAN(result, op->span_) << "Internal error: direct FP4 cast requires a result variable";
    const auto source_view = EnsureDirectFp4CastView(op->args_[0], codegen, "tcvt_fp4_src");
    const auto result_view = EnsureDirectFp4CastView(result, codegen, "tcvt_fp8_dst");
    codegen.Emit("pto.tcvt ins(" + source_view + " " + config_attr + " : " +
                 codegen.GetSSATileBufType(source_view) + ") outs(" + result_view + " : " +
                 codegen.GetSSATileBufType(result_view) + ")");
    return "";
  }
  const bool explicit_tmp = op->args_.size() == 2;
  const OpScratchRequest request{src_type->dtype_, std::nullopt, op->GetKwarg<DataType>("target_type"),
                                 saturation_mode == static_cast<int>(ir::SaturationMode::kOn), src_type};
  // Synthesis geometry does not constrain caller-owned scratch. In particular,
  // rank-one sources with explicit tmp are emitted as PTO [1, N] tiles.
  const auto plan = explicit_tmp ? std::nullopt : backend.PlanOpScratch("tile.cast", request);
  if (!explicit_tmp) {
    INTERNAL_CHECK_SPAN(plan, op->span_) << "Internal error: tile.cast scratch rule is not registered";
    CHECK_SPAN(plan->status != OpScratchStatus::Unsupported, op->span_) << plan->reason;
  }
  // Unknown is never a no-scratch verdict. The static-view checks below retain
  // source-located diagnostics for runtime validity; explicit tmp remains caller-owned.
  const bool needs_static_views =
      explicit_tmp ? target == AscendPtoTarget::kA2A3 : plan->status != OpScratchStatus::NotRequired;
  if (needs_static_views) {
    auto dst_var = codegen.GetCurrentResultVar();
    auto dst_type = dst_var ? ir::As<ir::TileType>(dst_var->GetType()) : nullptr;
    INTERNAL_CHECK_SPAN(dst_type, op->span_) << "Internal error: tile.cast result must be TileType";
    RequireStaticValidShapeForPtoas(src_type, "tile.cast", "src", op->span_);
    RequireStaticValidShapeForPtoas(dst_type, "tile.cast", "dst", op->span_);
    if (!explicit_tmp) {
      CHECK_SPAN(plan->status == OpScratchStatus::Required, op->span_) << plan->reason;
    }

    const std::string src_ssa = EnsureStaticViewTileSsa(op->args_[0], codegen, "tcvt_src_view");
    std::vector<std::pair<std::string, std::string>> ins = {
        {src_ssa, GetTileViewTypeAnnotation(op->args_[0], codegen)}};
    if (explicit_tmp) {
      auto tmp_type = ir::As<ir::TileType>(op->args_[1]->GetType());
      INTERNAL_CHECK_SPAN(tmp_type, op->span_) << "Internal error: tile.cast tmp must be TileType";
      RequireStaticValidShapeForPtoas(tmp_type, "tile.cast", "tmp", op->args_[1]->span_);
      const std::string tmp_ssa = EnsureStaticViewTileSsa(op->args_[1], codegen, "tcvt_tmp_view");
      ins.emplace_back(tmp_ssa, GetTileViewTypeAnnotation(op->args_[1], codegen));
    }
    const std::string dst_ssa = EnsureStaticViewTileSsa(dst_var, codegen, "tcvt_dst_view");
    EmitInsOutsWithViewTypes(codegen, "pto.tcvt", ins, dst_ssa, dst_type, config_attr);
    return "";
  }
  codegen.Emit("pto.tcvt " + GenerateInsOutsClause(op, codegen, config_attr));
  return "";
}

}  // namespace

void RegisterCastOps(Backend& backend, AscendPtoTarget target) {
  // Ordinary TCVT needs ND. Layout resolution preserves dense packed FP4 DN
  // casts and the A5 register decoder's direct E2M1-to-E4M3 NZ output.
  backend.RegisterOp("tile.cast")
      .f_alias_rule([target](const ir::CallPtr& call) {
        return OpAliasRule{
            ir::op_predicates::CastRequiresDisjointSource(call, target == AscendPtoTarget::kA2A3)
                ? std::vector<size_t>{0}
                : std::vector<size_t>{}};
      })
      .f_plan_scratch([target](const OpScratchRequest& request) { return PlanCastScratch(target, request); })
      .f_codegen([&backend, target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeTcvtCodegenPTO(backend, target, op, codegen);
      })
      .set_layout_contract([target](const LayoutContext& ctx) -> LayoutContract {
        // With only an input index, A5 cannot rule out a dense DN FP4 cast.
        if (!ctx.call && target == AscendPtoTarget::kA5) return {{{VecIn(0), OneOf{ND(), DN()}}}};
        const Any scratch{"TCVT scratch is checked by capacity when used"};
        if (target == AscendPtoTarget::kA5 && ir::IsDensePackedFp4DnCast(ctx.call)) {
          return {{{VecIn(0), DN()}, {VecIn(1), scratch}, {VecOut(), DN()}}};
        }
        if (target == AscendPtoTarget::kA5 && ir::IsDirectFp4E2M1ToFp8Cast(ctx.call) &&
            ir::HasDirectFp4ToFp8SourceGeometry(ctx.GetTile(VecIn(0)))) {
          return {{{VecIn(0), ND()},
                   {VecIn(1), scratch},
                   {VecOut(), OneOf{{LayoutPattern::Order(TileLayoutSpec::ND()),
                                     LayoutPattern::Exact(TileLayoutSpec::NZ())}}}}};
        }
        return {{{VecIn(0), ND()}, {VecIn(1), scratch}, {VecOut(), ND()}}};
      });
}

}  // namespace pypto::backend
