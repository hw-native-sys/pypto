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
 * @file pto_ops_datamove.cpp
 * @brief PTO codegen registration for data-movement / tile-view / shuffle ops.
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_capabilities.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_fixpipe_spec.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/gather_compare_scratch.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/codegen/codegen_base.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/phase.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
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
using pto_ops_detail::CheckSubviewTileCompat;
using pto_ops_detail::EmitPartitionViewPTO;
using pto_ops_detail::EnsureStaticViewTileSsa;
using pto_ops_detail::EnsureTileViewSsa;
using pto_ops_detail::GenerateInsOutsClause;
using pto_ops_detail::GetDimStrings;
using pto_ops_detail::GetIndexOffsetCodes;
using pto_ops_detail::GetSizeCodes;
using pto_ops_detail::InferSubviewTileTypeComponents;
using pto_ops_detail::MakePartitionTensorViewType;
using pto_ops_detail::mask_patterns;
using pto_ops_detail::MaterializeSubviewOperandIfNeeded;

static bool FitsTInsertOffset(const ExprPtr& offset, const ExprPtr& target_extent,
                              const ExprPtr& source_extent) {
  constexpr int64_t kMaxOffset = std::numeric_limits<uint16_t>::max();
  if (const auto value = As<ir::ConstInt>(offset)) {
    return value->value_ >= 0 && value->value_ <= kMaxOffset;
  }
  // Usually every in-bounds window fits the native field, even for a runtime
  // offset. A single-row NZ Mat can be wide enough to require a separate proof.
  const auto target = As<ir::ConstInt>(target_extent);
  const auto source = As<ir::ConstInt>(source_extent);
  if (target && source && target->value_ - source->value_ <= kMaxOffset) return true;
  const auto limit = std::make_shared<ir::ConstInt>(kMaxOffset, ir::GetScalarDtype(offset), offset->span_);
  return ir::ProveValidExtentLessEqual(offset, limit) == ir::ProofResult::kTrue;
}

// Helper function for tile.assemble → pto.tinsert or pto.subview + pto.tmov.
// Writes source tile into target tile at a given row/col offset.  Lowering:
//   1. (optional) pto.tmov target → dst when buffer reuse did not merge them
//      (preserves any data outside the insertion window).
//   2. pto.tinsert for supported ND Vec copies, A5 NZ Vec->Mat inserts,
//      and FIXPIPE Acc->Mat writebacks;
//      otherwise pto.subview + pto.tmov into the destination window.
// Arguments: args[0] = target (destination base), args[1] = source, args[2] = offset MakeTuple
static std::string MakeTileAssembleCodegenPTO(AscendPtoTarget pto_target, const CallPtr& op,
                                              codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 3 || op->args_.size() == 4, op->span_)
      << "tile.assemble requires target, source, offset and an optional scale, got " << op->args_.size();

  auto target_tile_type = ir::As<ir::TileType>(op->args_[0]->GetType());
  auto source_tile_type = ir::As<ir::TileType>(op->args_[1]->GetType());
  INTERNAL_CHECK_SPAN(target_tile_type && source_tile_type, op->span_)
      << "tile.assemble target and source must both be TileType";
  // The result tile is the actual base that pto.subview views (the dst %r); its
  // tile config — not the target arg's — is what the subview must match.
  auto result_tile_type = ir::As<ir::TileType>(op->GetType());
  INTERNAL_CHECK_SPAN(result_tile_type, op->span_) << "tile.assemble result must be a TileType";

  // An Acc->Mat assemble is a *converting* move, not a pure same-config view: the
  // Mat destination uses a different tile config than the Acc source (Mat fractal
  // 512 vs Acc fractal 1024). PTOAS supports this as an MTE1 `pto.tmov` (its TMovOp
  // verifier handles isAccToMat and only requires the Mat *result* fractal to be
  // 512 — no element-type constraint). The subview is typed entirely from the Mat
  // result below, so we skip CheckSubviewTileCompat (which enforces identical
  // source/result config and must stay strict for every other, pure subview).
  // Gate on the *result* space — that is the tile pto.subview is actually OF, and
  // what every downstream decision (view config + space) reads.
  const bool cross_space_acc_to_mat = source_tile_type->memory_space_ == ir::MemorySpace::Acc &&
                                      result_tile_type->memory_space_ == ir::MemorySpace::Mat;
  const auto source_view = ir::tile_view_semantics::GetEffectiveTileView(*source_tile_type);
  const auto target_view = ir::tile_view_semantics::GetEffectiveTileView(*target_tile_type);
  const auto* cross_core = codegen.GetBackend().GetExtension<AscendCrossCoreSpec>();
  const bool a5_nz_mat_insert = source_tile_type->memory_space_ == ir::MemorySpace::Vec &&
                                result_tile_type->memory_space_ == ir::MemorySpace::Mat && cross_core &&
                                cross_core->RequiresAIVNZMatInsert(source_tile_type->dtype_, source_view);
  const bool padded_mat_insert =
      a5_nz_mat_insert && target_tile_type->dtype_ == source_tile_type->dtype_ &&
      source_view.compact == ir::CompactMode::row_plus_one && target_view.compact == ir::CompactMode::null &&
      target_view.blayout == source_view.blayout && target_view.slayout == source_view.slayout &&
      target_view.fractal == source_view.fractal && target_view.pad == ir::PadValue::null &&
      source_view.pad == ir::PadValue::null;
  // TINSERT copies NZ panels with independent source/destination pitches.
  // Unlike a subview, the padded Vec source need not share Mat's compact mode.
  if (!cross_space_acc_to_mat && !padded_mat_insert) {
    CheckSubviewTileCompat(*target_tile_type, *source_tile_type, "tile.assemble");
  } else if (cross_space_acc_to_mat) {
    // Element-type, address-space, and full-config equality with the base are
    // guaranteed by construction (the view is built from the result tile below, and
    // the IR already requires source.dtype == result.dtype — see
    // DeduceTileAssembleType). The one invariant the bypass must still enforce is
    // CheckSubviewTileCompat's pad rule: pto.subview cannot carry a pad_value.
    const auto src_v = ir::tile_view_semantics::GetEffectiveTileView(*source_tile_type);
    const auto res_v = ir::tile_view_semantics::GetEffectiveTileView(*result_tile_type);
    CHECK_SPAN(src_v.pad == ir::PadValue::null && res_v.pad == ir::PadValue::null, op->span_)
        << "tile.assemble: Acc->Mat pto.subview does not support pad_value; apply "
           "tile.fillpad on the result tile instead of carrying a pad on the window";
  }

  std::string target = codegen.GetExprAsCode(op->args_[0]);
  std::string src = codegen.GetExprAsCode(op->args_[1]);
  std::string src_type = codegen.GetExprTypeAnnotation(op->args_[1]);
  std::string dst = codegen.GetCurrentResultTarget();
  std::string dst_type = codegen.GetCurrentResultTileBufTypeString();

  auto offset_tuple = ir::As<ir::MakeTuple>(op->args_[2]);
  INTERNAL_CHECK_SPAN(offset_tuple, op->span_) << "tile.assemble third argument must be a tuple (offset)";
  INTERNAL_CHECK_SPAN(offset_tuple->elements_.size() >= 2, op->span_)
      << "tile.assemble offset tuple must have at least 2 elements (row, col), got "
      << offset_tuple->elements_.size();
  std::string row_off = codegen.GetExprAsCode(offset_tuple->elements_[0]);
  std::string col_off = codegen.GetExprAsCode(offset_tuple->elements_[1]);

  // The FIXPIPE epilogue rides `pto.tinsert` and nothing else, so read it here —
  // ahead of every path that returns without emitting one. `FixpipeEpilogueValid`
  // has already rejected an epilogue this writeback cannot carry, so reaching any
  // of them with one set means that verifier was disabled or a pass attached the
  // kwargs to the wrong move; dropping them silently would leave a kernel that
  // runs and returns unscaled numbers.
  const auto pre_quant = ir::GetOptionalDoubleKwarg(op->kwargs_, "pre_quant");
  const bool pre_relu = op->GetKwarg<bool>("pre_relu", false);
  const auto scale_tile = ir::GetFixpipeScaleOperand(op);
  const auto scalar_operand = ir::GetFixpipeScalarOperand(op);
  if (scale_tile) pto_ops_detail::ValidateVectorFixpipeCodegen(op, scale_tile, codegen);
  const bool has_scale = pre_quant.has_value() || scalar_operand || scale_tile;
  const bool has_epilogue = has_scale || pre_relu;
  const bool fixpipe_insert =
      cross_space_acc_to_mat &&
      (ir::CubeMatWritebackUsesFixpipe(source_tile_type->dtype_, result_tile_type->dtype_, has_scale) ||
       (pre_relu && codegen.GetBackend().RequireExtension<AscendFixpipeSpec>().SupportsUnscaledMatWriteback(
                        source_tile_type->dtype_, result_tile_type->dtype_, true)));
  INTERNAL_CHECK_SPAN(fixpipe_insert || !has_epilogue, op->span_)
      << "Internal error: tile.assemble carries a FIXPIPE epilogue (pre_quant / pre_relu) but does not "
         "lower to pto.tinsert; the epilogue would be dropped";

  bool guard_nz_insert = false;
  if (a5_nz_mat_insert) {
    const auto diagnostic = "tile.assemble: A5 " + DataTypeToString(source_tile_type->dtype_) +
                            " NZ Vec->Mat insertion requires ";
    // MTE3 inserts into the parent Mat handle at an offset. Keeping that handle
    // preserves the destination rows and columns outside the insertion window.
    CHECK_SPAN(target == dst, op->span_) << diagnostic << "the result to reuse the Mat target in-place";
    // An empty window leaves the reused Mat tile intact and needs no MTE3 transfer.
    const auto empty =
        codegen.GetStaticTileWindowEmptiness(src, source_tile_type->dtype_, source_view.valid_shape);
    if (empty == true) return "";
    guard_nz_insert = !empty.has_value();
    CHECK_SPAN(codegen.IsAIVFunction(), op->span_) << diagnostic << "an explicit FunctionType.AIV function";
    CHECK_SPAN(source_tile_type->shape_.size() == 2 && source_view.valid_shape.size() == 2 &&
                   target_tile_type->shape_.size() == 2,
               op->span_)
        << diagnostic << "two-dimensional tiles";
    // Each DMA burst covers a whole 32-byte NZ column block.
    const int64_t block_cols = ir::tensor_view_semantics::NzC0Elems(source_tile_type->dtype_);
    const auto col_offset = ir::As<ir::ConstInt>(offset_tuple->elements_[1]);
    CHECK_SPAN(IsValidA5NZInsertWindow(source_view.valid_shape, block_cols) && col_offset &&
                   col_offset->value_ % block_cols == 0,
               op->span_)
        << diagnostic << "a compile-time valid column count and column offset that are each a multiple of "
        << block_cols << ", spanning at most " << kMaxA5NZInsertPanels << " NZ panels per transfer";
    codegen.RequireNZInsertSourceAlignment(src, op->span_, block_cols);
  }

  if (source_tile_type->dtype_.IsPackedFp4()) {
    // The type deducer admits native FP4 insertion only for matching NZ views.
    // Its dedicated TINSERT path converts logical columns into carrier bytes;
    // generic TMOV and the ND insert path do not, including preservation copies.
    auto emit_insert = [&](const std::string& input, const std::string& input_type, const std::string& row,
                           const std::string& col) {
      codegen.Emit("pto.tinsert ins(" + input + ", " + row + ", " + col + " : " + input_type +
                   ", index, index) outs(" + dst + " : " + dst_type + ")");
    };
    if (target != dst) {
      CHECK_SPAN(target_tile_type->memory_space_ == ir::MemorySpace::Vec, op->span_)
          << "tile.assemble: packed FP4 Mat insertion requires the result to reuse the Mat target; "
             "a preservation copy from Mat is unsupported";
      const std::string zero = codegen.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
      emit_insert(target, codegen.GetExprTypeAnnotation(op->args_[0]), zero, zero);
    }
    emit_insert(src, src_type, row_off, col_off);
    return "";
  }

  // Self-copy: the source *is* the destination window. `tile.slice` lowers to a
  // `pto.subview` and registers its (base, row, col) SSAs, so when the source
  // resolves to a subview of this very `dst` at this very offset, the data is
  // already in place and the `pto.tmov` below would copy a buffer onto itself.
  //
  // This is what an accumulate-into-a-sub-slice becomes once the accumulator
  // shares the destination's memory space: `tile.matmul_acc` reuses its
  // accumulator operand's buffer (`set_output_reuses_input(0)`), so the MAD has
  // already written the window. For an Acc destination the move is not merely
  // redundant but *illegal* — the ISA has no L0C->L0C `tmov`.
  //
  // Matched on the emitted SSA rather than on MemRefs because AllocateMemoryAddr
  // has already folded a slice's dynamic byte offset down to the bare base by
  // this point (a dynamic address is not renderable at `pto.alloc_tile addr`);
  // the subview op is where that offset still lives. Detecting it here rather
  // than folding the assemble away in the IR also keeps the source's def-use
  // edge intact — `tile.matmul_acc` is not on dead_code_elimination's
  // side-effect list, so dropping the use would let DCE delete the very
  // computation that filled the window.
  if (const auto* src_view = codegen.GetSubviewMaterialization(src)) {
    // Guard the rank before indexing: this runs ahead of the 2-D check further
    // down, so a rank-0 source would otherwise index an empty shape vector.
    const bool src_is_2d = source_tile_type->shape_.size() >= 2;
    auto src_rows = src_is_2d ? ir::As<ir::ConstInt>(source_tile_type->shape_[0]) : nullptr;
    auto src_cols = src_is_2d ? ir::As<ir::ConstInt>(source_tile_type->shape_[1]) : nullptr;
    const bool same_row =
        src_view->row_off_ssa == row_off ||
        (src_view->row_offset && ir::AreExprsEqual(src_view->row_offset, offset_tuple->elements_[0]));
    const bool same_col =
        src_view->col_off_ssa == col_off ||
        (src_view->col_offset && ir::AreExprsEqual(src_view->col_offset, offset_tuple->elements_[1]));
    const bool same_window = src_view->source_ssa == dst && same_row && same_col;
    // The subview must cover the whole window the assemble writes, not part of
    // it — otherwise the bytes outside the source's extent still need the move.
    const bool covers_window = src_rows && src_cols && src_view->view_rows == src_rows->value_ &&
                               src_view->view_cols == src_cols->value_;
    // An already-materialized subview no longer denotes the window: its data was
    // repacked into a separate buffer, so the move back is real.
    if (same_window && covers_window && !src_view->emitted) {
      return "";
    }
  }

  // pto.subview is a view, so writing into the dst_view only affects the
  // [row, col]+sizes window.  Data outside that window must already be present
  // in dst — when target and dst are different buffers (memory reuse did not
  // merge them), copy target → dst first to preserve target's outer data.
  //
  // For a full-window cross-space Acc->Mat insert (offset 0 and source physical
  // shape == result physical shape) the source tmov below overwrites the entire
  // result tile, so this preservation copy is a dead write that is immediately
  // overwritten — and it would otherwise be an unsupported Mat->Mat tmov. Skip it.
  // Scoped to the Acc->Mat path so same-config assemble codegen is untouched.
  // Physical shapes are the right test: a full-window tmov rewrites the whole
  // window, so source valid_shape < physical does not retain target data (plain
  // replace — DeduceTileAssembleType sets the result valid to the target's full
  // shape). Dynamic dims fall through to the guard below.
  auto off_row_c = ir::As<ir::ConstInt>(offset_tuple->elements_[0]);
  auto off_col_c = ir::As<ir::ConstInt>(offset_tuple->elements_[1]);
  bool full_window_acc_to_mat = cross_space_acc_to_mat && off_row_c && off_col_c && off_row_c->value_ == 0 &&
                                off_col_c->value_ == 0 &&
                                source_tile_type->shape_.size() == result_tile_type->shape_.size();
  for (size_t i = 0; full_window_acc_to_mat && i < source_tile_type->shape_.size(); ++i) {
    auto s = ir::As<ir::ConstInt>(source_tile_type->shape_[i]);
    auto r = ir::As<ir::ConstInt>(result_tile_type->shape_[i]);
    full_window_acc_to_mat = s && r && s->value_ == r->value_;
  }
  if (fixpipe_insert && has_epilogue) {
    // Both architectures write the physical Acc rows and a whole number of
    // 32-byte NZ channel blocks. A partial block could overwrite neighboring
    // values in the destination even when the logical window fits.
    CHECK_SPAN(target_view.blayout == ir::TileLayout::col_major &&
                   target_view.slayout == ir::TileLayout::row_major &&
                   target_view.fractal == ir::tile_view_semantics::GetImplicitFractal(ir::MemorySpace::Mat) &&
                   target_view.compact == ir::CompactMode::null && source_view.valid_shape.size() == 2,
               op->span_)
        << "tile.assemble with pre_quant requires a noncompact, 512-byte NZ Mat target and a 2D Acc";
    const int64_t block_cols = result_tile_type->dtype_.GetBit() == 8 ? 32 : 16;
    const auto valid_cols = ir::As<ir::ConstInt>(source_view.valid_shape[1]);
    CHECK_SPAN(ir::AreExprsEqual(source_tile_type->shape_[0], source_view.valid_shape[0]) && valid_cols &&
                   valid_cols->value_ % block_cols == 0 &&
                   (!off_col_c || off_col_c->value_ % block_cols == 0),
               op->span_)
        << "tile.assemble with pre_quant requires fully valid Acc rows and a valid width and column "
           "offset aligned to "
        << block_cols << " elements";
    full_window_acc_to_mat =
        full_window_acc_to_mat && ir::AreExprsEqual(source_tile_type->shape_[1], source_view.valid_shape[1]);
    codegen.RequireNZInsertShape(src, {op->span_, block_cols, source_tile_type->shape_[0], valid_cols->value_,
                                       target != dst && full_window_acc_to_mat});
  }
  if (a5_nz_mat_insert || (fixpipe_insert && has_epilogue)) {
    // PTOAS narrows both TINSERT offsets to uint16_t in EmitC.
    for (size_t axis = 0; axis < 2; ++axis) {
      CHECK_SPAN(FitsTInsertOffset(offset_tuple->elements_[axis], target_tile_type->shape_[axis],
                                   source_tile_type->shape_[axis]),
                 op->span_)
          << "tile.assemble requires TINSERT offset " << axis
          << " to fit uint16 (at most 65535); bound the offset or use a smaller Mat window";
    }
  }
  if (target != dst && !full_window_acc_to_mat) {
    // A partial, non-merged insert needs target's out-of-window data copied into
    // dst. For a cross-space Acc->Mat assemble that copy is an unsupported Mat->Mat
    // tmov; it is only reachable when the Mat target is not reused in-place as the
    // result (PR3's iter-arg merging makes target == dst, dissolving this path).
    // Fail loud rather than emit invalid IR.
    CHECK_SPAN(!cross_space_acc_to_mat, op->span_)
        << "tile.assemble: a partial Acc->Mat insert whose Mat target is not reused "
           "in-place as the result is not yet supported — the out-of-window "
           "preservation copy would be an unsupported Mat->Mat move; assemble into a "
           "result tile that reuses the Mat target in place";
    std::string target_type = codegen.GetExprTypeAnnotation(op->args_[0]);
    std::ostringstream mov;
    mov << "pto.tmov ins(" << target;
    if (!target_type.empty()) mov << " : " << target_type;
    mov << ") outs(" << dst;
    if (!dst_type.empty()) mov << " : " << dst_type;
    mov << ")";
    codegen.Emit(mov.str());
  }

  // An empty Vec insertion retains the entire target, including the preservation copy above.
  if (source_tile_type->memory_space_ == ir::MemorySpace::Vec &&
      result_tile_type->memory_space_ == ir::MemorySpace::Vec &&
      ir::tile_view_semantics::HasZeroValidExtent(source_view.valid_shape)) {
    return "";
  }

  // An Acc(L0C, f32) -> Mat(L1, bf16/f16) write at an (row, col) offset is the
  // cube's FIXPIPE writeback (pto-isa `mte_l0c_l1`): the only offset Acc->Mat
  // path on A2/A3, and it intrinsically downcasts the f32 accumulator to the Mat
  // tile's low-precision dtype. Lower it to `pto.tinsert` (the documented offset
  // Acc->Mat op) rather than `pto.subview` + a converting `pto.tmov`: ptoas
  // rejects the latter for a partial window (its tmov shape check reads the
  // subview's *base* [M, N], not the [m, n] window — verified against ptoas
  // v0.45), and the f32->bf16 cast has no MTE1 `tmov` form. A same-dtype (f32)
  // full-window cross-space assemble keeps the subview/tmov path below.
  //
  // A `pre_quant` scale selects the same instruction's *quantizing* form, which
  // reaches destinations the unscaled narrowing cannot (INT32 -> FP16 dequant,
  // FP32 -> INT8 quant). It is therefore part of the condition, not only of the
  // payload: an INT32 accumulator draining into an FP16 Mat scratch is a
  // `pto.tinsert` precisely because it carries a scale. `fixpipe_insert` is
  // computed above, before the early returns that would drop an epilogue.
  //
  // A Vec subview retains its base tile's physical row pitch. PTOAS restores
  // that physical shape before verifying TMOV, so a [16,128] source cannot be
  // moved into a window of a [16,512] destination even though the printed view
  // types agree (#2717). TINSERT carries both pitches and the insertion offset
  // explicitly and copies only the source's valid region. The existing target
  // preservation copy above still protects the rest of a non-reused destination.
  //
  // Keep this path within the common A2/A3 + A5 PTOAS contract (verified on
  // 0.65 and 0.68). A2/A3 TINSERT rejects i16/i32; the pinned ISA also rejects
  // i8/u8 tiles with dynamic ValidCol (-1) at its two-byte alignment assertion.
  // Keep integer copies on their existing path rather than regressing working
  // whole-tile TMOVs.
  const auto dtype = source_tile_type->dtype_;
  const bool vec_insert = source_tile_type->memory_space_ == ir::MemorySpace::Vec &&
                          result_tile_type->memory_space_ == ir::MemorySpace::Vec &&
                          source_view.blayout == ir::TileLayout::row_major &&
                          source_view.slayout == ir::TileLayout::none_box &&
                          (dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16);
  if (vec_insert && pto_target == AscendPtoTarget::kA2A3) {
    // The A2/A3 ISA checks this at runtime. Reject a known-invalid offset here
    // instead of turning an assembler failure into a device-side assertion.
    // Dynamic offsets retain the same alignment precondition.
    CHECK_SPAN(!off_col_c || off_col_c->value_ % (32 / dtype.GetByte()) == 0, op->span_)
        << "tile.assemble: A2/A3 ND Vec insertion requires a 32-byte-aligned column offset (a multiple of "
        << 32 / dtype.GetByte() << " elements for " << dtype.ToString() << ")";
  }
  if (fixpipe_insert || vec_insert || a5_nz_mat_insert) {
    std::ostringstream tins;
    tins << "pto.tinsert ins(" << src << ", " << row_off << ", " << col_off;
    if (!src_type.empty()) tins << " : " << src_type << ", index, index";
    // PTOAS spells the scalar pre-quant operand as a `pre_quant <ssa> : i64`
    // clause *inside* `ins(...)`, after the type list (verified against ptoas
    // v0.61 by round-tripping the op through `--emit-pto-ir`). `pto.tstore`
    // spells the same operand differently — see MakeTileStoreCodegenPTO.
    if (scale_tile) {
      tins << " fp " << codegen.GetExprAsCode(scale_tile) << " : "
           << codegen.GetExprTypeAnnotation(scale_tile);
    } else if (has_scale) {
      CHECK_SPAN(codegen.GetBackend().RequireExtension<AscendFixpipeSpec>().SupportsFixpipePreQuant(
                     source_tile_type->dtype_, result_tile_type->dtype_, FixpipeDest::kMat,
                     ir::HasPackedFixpipeControl(op)),
                 op->span_)
          << "tile.assemble has no scalar FIXPIPE mode for this conversion";
      const auto word =
          pto_ops_detail::EmitFixpipeScalarWord(codegen, result_tile_type->dtype_, pre_quant, scalar_operand);
      tins << " pre_quant " << word << " : i64";
    }
    tins << ") outs(" << dst;
    if (!dst_type.empty()) tins << " : " << dst_type;
    tins << ")";
    if (pre_relu) tins << " {reluPreMode = #pto<relu_pre_mode normal_relu>}";
    if (guard_nz_insert) {
      // TINSERT consumes the live descriptor, which set_validshape can mutate
      // through an older alias after its IR type was established.
      const auto rows = codegen.NewTemp();
      const auto cols = codegen.NewTemp();
      codegen.Emit(rows + ", " + cols + " = pto.get_validshape " + src + " : " + src_type);
      pto_ops_detail::BeginNonEmptyRegion({}, codegen, {rows, cols});
    }
    codegen.Emit(tins.str());
    pto_ops_detail::EndNonEmptyRegion(guard_nz_insert, codegen);
    return "";
  }

  // Build %dst_view = pto.subview %dst[%row, %col] sizes [R, C] valid [Vr, Vc] : <dst_type> -> <view_type>
  // The subview "sizes" attribute is the source tile's physical shape, while
  // the explicit `valid [...]` operands must match the source tile's logical
  // valid_shape. PTOAS v0.32 validates that the result tile_buf type's
  // v_row/v_col agree with those explicit valid operands, so the result type
  // must be static when source valid_shape is static, and dynamic only when the
  // source valid_shape itself is dynamic.
  const auto& src_shape = source_tile_type->shape_;
  INTERNAL_CHECK_SPAN(src_shape.size() >= 2, op->span_)
      << "tile.assemble source must have at least 2 dimensions for pto.subview";
  auto rows_const = ir::As<ir::ConstInt>(src_shape[0]);
  auto cols_const = ir::As<ir::ConstInt>(src_shape[1]);
  INTERNAL_CHECK_SPAN(rows_const && cols_const, op->span_)
      << "tile.assemble source shape must be compile-time constant for pto.subview sizes attribute";

  ir::ExprPtr valid_row_expr = src_shape[0];
  ir::ExprPtr valid_col_expr = src_shape[1];
  const auto& src_valid = source_view.valid_shape;
  if (src_valid.size() >= 1 && src_valid[0]) valid_row_expr = src_valid[0];
  if (src_valid.size() >= 2 && src_valid[1]) valid_col_expr = src_valid[1];

  auto valid_row_const = ir::As<ir::ConstInt>(valid_row_expr);
  auto valid_col_const = ir::As<ir::ConstInt>(valid_col_expr);
  std::string valid_rows = valid_row_const
                               ? codegen.GetOrEmitConstant(valid_row_const->value_, DataType::INDEX)
                               : codegen.GetExprAsCode(valid_row_expr);
  std::string valid_cols = valid_col_const
                               ? codegen.GetOrEmitConstant(valid_col_const->value_, DataType::INDEX)
                               : codegen.GetExprAsCode(valid_col_expr);

  INTERNAL_CHECK_SPAN(source_tile_type->memory_space_.has_value(), op->span_)
      << "tile.assemble source must carry a memory space for pto.subview result typing";
  // The pto.subview is a window OF the assemble's RESULT tile (the dst %r), and
  // SubViewOp::verify requires the view to match its base in element type, address
  // space, AND the whole tile config (it compares TileBufConfigAttr as one attr).
  // For a same-config assemble the source equals the result (guaranteed by
  // CheckSubviewTileCompat above), so seeding from the source is unchanged behavior.
  // For a cross-space Acc->Mat assemble the Acc source and Mat result differ, so
  // build the view from the *result* and keep only the source's physical window
  // size (rows/cols; valid extents are applied below). Every dtype/layout/fractal/
  // pad/space field then comes from the base by construction — no field-by-field
  // patch to keep in sync, and it stays correct if a future IR change permits a
  // requantising Acc->Mat (TMovOp::isAccToMat imposes no element-type constraint).
  auto view_type_info =
      codegen::ExtractTileTypeInfo(*source_tile_type, codegen.GetTypeString(source_tile_type->dtype_));
  auto view_memory_space = source_tile_type->memory_space_.value();
  if (ir::tile_view_semantics::DenseVectorPitch(*source_tile_type)) {
    // TMOV reads the source with its own pitch. The destination window only needs
    // the blocks covering the logical vector, even when a cast over-aligned its source.
    const bool column = source_view.blayout == ir::TileLayout::col_major;
    const int64_t length = (column ? rows_const : cols_const)->value_;
    const auto block = static_cast<int64_t>(256 / ir::storage_size::GetStorageBitWidth(dtype));
    auto& extent = column ? view_type_info.rows : view_type_info.cols;
    extent = ((length - 1) / block + 1) * block;
    const auto dst_info =
        codegen::ExtractTileTypeInfo(*result_tile_type, codegen.GetTypeString(result_tile_type->dtype_));
    const auto capacity = column ? dst_info.rows : dst_info.cols;
    const auto offset = column ? off_row_c : off_col_c;
    CHECK_SPAN(
        capacity >= extent && (!offset || (offset->value_ >= 0 && offset->value_ <= capacity - extent)),
        op->span_)
        << "tile.assemble: the 32-byte-aligned Vec window exceeds the destination tile";
    if (!offset && extent > length) {
      // For an in-bounds logical window, aligned origin and capacity leave a
      // whole number of blocks available. Padding then cannot cross the end.
      const auto& origin = offset_tuple->elements_[column ? 0 : 1];
      int budget = ir::scalar_offset_facts::kScalarOffsetProofStepBudget;
      CHECK_SPAN(
          capacity % block == 0 && ir::scalar_offset_facts::IsProvableMultipleOf(origin, block, {}, &budget),
          op->span_)
          << "tile.assemble: a partial-block Vec window requires a provably 32-byte-aligned dynamic offset";
    }
  }
  if (cross_space_acc_to_mat) {
    INTERNAL_CHECK_SPAN(result_tile_type->memory_space_.has_value(), op->span_)
        << "tile.assemble cross-space Acc->Mat result must carry a memory space for pto.subview result "
           "typing";
    const int64_t window_rows = view_type_info.rows;
    const int64_t window_cols = view_type_info.cols;
    view_type_info =
        codegen::ExtractTileTypeInfo(*result_tile_type, codegen.GetTypeString(result_tile_type->dtype_));
    view_type_info.rows = window_rows;
    view_type_info.cols = window_cols;
    view_memory_space = result_tile_type->memory_space_.value();
  }
  if (valid_row_const) {
    view_type_info.v_row = valid_row_const->value_;
    view_type_info.v_row_dynamic = false;
  }
  if (valid_col_const) {
    view_type_info.v_col = valid_col_const->value_;
    view_type_info.v_col_dynamic = false;
  }
  std::string view_type = codegen::FormatTileBufTypeString(
      codegen::MemorySpaceToMLIR(view_memory_space), view_type_info.dtype_str, view_type_info.rows,
      view_type_info.cols, view_type_info.blayout, view_type_info.slayout, view_type_info.fractal,
      view_type_info.pad, view_type_info.compact, view_type_info.v_row, view_type_info.v_col,
      view_type_info.v_row_dynamic, view_type_info.v_col_dynamic);

  std::string dst_view = codegen.NewNamedTemp("assemble_view");
  std::ostringstream sv;
  sv << dst_view << " = pto.subview " << dst << "[" << row_off << ", " << col_off << "] sizes ["
     << view_type_info.rows << ", " << view_type_info.cols << "]";
  sv << " valid [" << valid_rows << ", " << valid_cols << "]";
  if (!dst_type.empty() && !view_type.empty()) {
    sv << " : " << dst_type << " -> " << view_type;
  }
  codegen.Emit(sv.str());
  if (!view_type.empty()) {
    codegen.RegisterTileBufType(dst_view, view_type);
  }

  // Emit pto.tmov ins(%src) outs(%dst_view) — the actual data transfer.
  std::ostringstream tmov;
  tmov << "pto.tmov ins(" << src;
  if (!src_type.empty()) tmov << " : " << src_type;
  tmov << ") outs(" << dst_view;
  if (!view_type.empty()) tmov << " : " << view_type;
  tmov << ")";
  codegen.Emit(tmov.str());
  return "";
}

// tile.gather_row: load one GM row directly into a sub-region of the destination
// (Mat/Vec) accumulator. Lowering (no pto.tmov):
//   1. %dst_view = pto.subview %dst[row, col] sizes [R, C] valid [vr, vc] : ... -> ...
//   2. %src_pview = pto.partition_view %src_view, offsets = [...], sizes = [vr, vc] : ... -> ...
//   3. pto.tload ins(%src_pview) outs(%dst_view)
// Filling an L1 (Mat) tile is only valid via GM->Mat tload (MAT->MAT tmov is
// unsupported on a2a3), so the row is written straight into the accumulator
// sub-region. DPS: %dst is the in-place result target. ``transpose`` swaps the
// destination subview dims (GM row [r, c] -> L1 column [c, r]) for the matmul
// B-operand layout.
//
// The optional 6th operand ``valid_shape`` carries the *runtime* transfer extent
// [vr, vc]; without it the transfer covers the whole [R, C] window and the emitted
// text is byte-identical to the pre-valid_shape lowering. The split matters
// because ptoas types pto.subview's `sizes` as a static I64ArrayAttr while
// `valid_row`/`valid_col` are Optional<Index> SSA operands (PTOOps.td SubViewOp) —
// so only the valid side, and the GM partition_view sizes, can be dynamic.
static std::string MakeGatherRowCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 5 || op->args_.size() == 6, op->span_)
      << "tile.gather_row requires 5-6 arguments "
         "(dst, src, dst_offset, src_offset, shapes[, valid_shape]), got "
      << op->args_.size();

  auto dst_tile_type = ir::As<ir::TileType>(op->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(dst_tile_type, op->span_) << "tile.gather_row dst must be a TileType";
  auto src = ir::AsVarLike(op->args_[1]);
  INTERNAL_CHECK_SPAN(src, op->span_) << "tile.gather_row src must be a Var or IterArg";
  auto src_tensor_type = ir::AsTensorTypeLike(src->GetType());
  INTERNAL_CHECK_SPAN(src_tensor_type, op->span_) << "tile.gather_row src must have TensorType";

  auto dst_off = ir::As<ir::MakeTuple>(op->args_[2]);
  auto src_off = ir::As<ir::MakeTuple>(op->args_[3]);
  auto shapes = ir::As<ir::MakeTuple>(op->args_[4]);
  INTERNAL_CHECK_SPAN(dst_off && src_off && shapes, op->span_)
      << "tile.gather_row offsets and shapes must be literal tuples";
  INTERNAL_CHECK_SPAN(
      dst_off->elements_.size() >= 2 && src_off->elements_.size() >= 2 && shapes->elements_.size() >= 2,
      op->span_)
      << "tile.gather_row offsets and shapes must have at least 2 elements";

  // Optional valid_shape: the runtime transfer extent inside the static window.
  // Absent => the whole window, which reproduces the original 5-arg lowering.
  auto valid = shapes;
  if (op->args_.size() == 6) {
    valid = ir::As<ir::MakeTuple>(op->args_[5]);
    INTERNAL_CHECK_SPAN(valid && valid->elements_.size() >= 2, op->span_)
        << "tile.gather_row valid_shape must be a literal tuple with at least 2 elements";
  }

  const auto& source_view = src_tensor_type->tensor_view_;
  const bool mx_scale = source_view.has_value() && source_view->layout == ir::TensorLayout::MX_A_ND;
  const auto attributes = pto_ops_detail::GetLoadAttributes(op, mx_scale ? "mx_a_nd" : "", codegen);
  // gather_row updates its destination in place. An empty window needs no subview or GM read.
  if (ir::tile_view_semantics::HasZeroValidExtent(valid->elements_)) return "";

  bool transpose = false;
  for (const auto& [k, v] : op->kwargs_) {
    if (k == "transpose") transpose = AnyCast<bool>(v, "transpose");
  }

  // Constant `shapes`, and static valid under transpose, are op preconditions the
  // deducer already rejected with a user-facing message (DeduceTileGatherRowType).
  // Reaching codegen without them means a pass built the call, i.e. a compiler bug.
  auto r_const = ir::As<ir::ConstInt>(shapes->elements_[0]);
  auto c_const = ir::As<ir::ConstInt>(shapes->elements_[1]);
  INTERNAL_CHECK_SPAN(r_const && c_const, op->span_)
      << "Internal error: tile.gather_row shapes must be compile-time constants for pto.subview sizes";
  // Destination subview shape: transpose maps a GM row [r, c] to an L1 column [c, r].
  const int64_t sv_rows = transpose ? c_const->value_ : r_const->value_;
  const int64_t sv_cols = transpose ? r_const->value_ : c_const->value_;

  // Transfer extent in *GM partition* order. transpose presents the GM row [r, c]
  // as a DN column, so the source order is swapped there — and that swap makes
  // the first two entries the destination subview's [valid_row, valid_col] in
  // both cases (same rule as sv_rows/sv_cols above).
  const std::vector<ExprPtr> xfer_elems =
      transpose ? std::vector<ExprPtr>{valid->elements_[1], valid->elements_[0]} : valid->elements_;
  auto vr_const = ir::As<ir::ConstInt>(xfer_elems[0]);
  auto vc_const = ir::As<ir::ConstInt>(xfer_elems[1]);
  INTERNAL_CHECK_SPAN(!transpose || (vr_const && vc_const), op->span_)
      << "Internal error: tile.gather_row transpose=True requires a static valid_shape";

  // An EvalStmt has no result target. Its write still goes to the buffer
  // bound to the first operand, whose emitted type may differ from the IR type.
  const auto dst_var = ir::AsVarLike(op->args_[0]);
  INTERNAL_CHECK_SPAN(dst_var, op->span_) << "tile.gather_row dst must be a Var or IterArg";
  const auto input_dst = codegen.LookupVarName(dst_var);
  const auto input_dst_type = codegen.GetSSATileBufType(input_dst);
  INTERNAL_CHECK_SPAN(!input_dst.empty() && !input_dst_type.empty(), op->span_)
      << "Internal error: tile.gather_row dst '" << dst_var->name_hint_ << "' has no bound tile_buf";
  // Only an assignment owns a result target. An earlier side-effecting
  // EvalStmt can leave a buffer name in the emitter's result state.
  const auto result_dst = codegen.GetCurrentResultVar() ? codegen.GetCurrentResultTarget() : std::string{};
  const auto& dst = result_dst.empty() ? input_dst : result_dst;
  const auto dst_type = codegen.GetSSATileBufType(dst);
  INTERNAL_CHECK_SPAN(!dst_type.empty(), op->span_)
      << "Internal error: tile.gather_row result target '" << dst << "' has no bound tile_buf";
  const auto pto_dst_offset = codegen::GetPtoTileCoordinates(*dst_tile_type, dst_off->elements_);
  std::string row_off = codegen.GetExprAsCode(pto_dst_offset[0]);
  std::string col_off = codegen.GetExprAsCode(pto_dst_offset[1]);

  // Build the destination subview type from the accumulator's tile type, with the
  // per-row shape/valid.
  const auto dst_space = dst_tile_type->memory_space_.value_or(ir::MemorySpace::Mat);
  auto view_info = codegen::ExtractTileTypeInfo(*dst_tile_type, codegen.GetTypeString(dst_tile_type->dtype_));
  if (mx_scale) {
    const auto support = codegen.GetBackend().CheckTypeSupport(src_tensor_type, true);
    CHECK_SPAN(support.status == OpSupportStatus::Supported, op->span_) << support.reason;
    CHECK_SPAN(!codegen.IsTileViewName(input_dst) && !codegen.IsTileViewName(dst), op->span_)
        << "MX_A_ND gather destination must be a packed local Mat allocation";
  }

  // In a boxed (NZ/fractal) layout — i.e. an L1/Mat matmul operand — the inner
  // box has a fixed granularity, and pto.subview requires the *physical* size to
  // be a whole number of boxes per dim (ptoas: "boxed layout subview sizes must
  // be multiples of inner shape"). A per-row gather writes a single row, so we
  // carve a box-aligned physical sub-region (size = phys_rows x phys_cols) but
  // mark only the real extent valid; the tload then fills just that row. ND tiles
  // (Vec, slayout=none_box) have no inner box and use the exact per-row size.
  // Alignment is computed from the *static* window (sv_rows/sv_cols), never from
  // valid_shape, so a dynamic transfer extent leaves the physical carve-out — and
  // hence this box-multiple invariant — untouched.
  const bool boxed = view_info.slayout != ir::TileLayout::none_box;
  const auto box_alignment = ir::tile_view_semantics::GetBoxedTileAlignment(*dst_tile_type);
  INTERNAL_CHECK_SPAN(!boxed || box_alignment.has_value(), op->span_)
      << "Internal error: tile.gather_row destination uses an unsupported boxed layout";
  auto round_up = [](int64_t n, int64_t mult) { return ((n + mult - 1) / mult) * mult; };
  const int64_t phys_rows = boxed ? round_up(sv_rows, box_alignment->rows) : sv_rows;
  const int64_t phys_cols = boxed ? round_up(sv_cols, box_alignment->cols) : sv_cols;

  view_info.rows = phys_rows;
  view_info.cols = phys_cols;
  // Per-dim static/dynamic, deliberately NOT promoted together — see the same
  // handling in tile.slice below for why PTOAS requires this.
  view_info.v_row_dynamic = vr_const == nullptr;
  view_info.v_col_dynamic = vc_const == nullptr;
  if (vr_const) view_info.v_row = vr_const->value_;
  if (vc_const) view_info.v_col = vc_const->value_;
  std::string view_type = codegen::FormatTileBufTypeString(
      codegen::MemorySpaceToMLIR(dst_space), view_info.dtype_str, view_info.rows, view_info.cols,
      view_info.blayout, view_info.slayout, view_info.fractal, view_info.pad, view_info.compact,
      view_info.v_row, view_info.v_col, view_info.v_row_dynamic, view_info.v_col_dynamic);

  // Coerce the extent to `index` once, then feed both consumers from it:
  // pto.subview's valid_row/valid_col are Optional<Index> and partition_view sizes
  // are index-typed, and EmitCastToIndex is not memoized — computing these twice
  // would emit a second, identical arith.index_cast into the kernel body for a
  // runtime extent.
  const std::vector<std::string> xfer_codes = GetSizeCodes(xfer_elems, codegen);
  // Cube FP4 subview operands must use the same logical units as its type.
  // Keep the GM partition in carrier units; non-FP4/Vec paths reuse the
  // original SSA extents and avoid redundant casts.
  const auto pto_valid = codegen::GetPtoTileCoordinates(*dst_tile_type, xfer_elems);
  const auto dst_valid_codes = pto_valid == xfer_elems ? xfer_codes : GetSizeCodes(pto_valid, codegen);
  const auto pto_shape = codegen::GetPtoTileCoordinates(
      *dst_tile_type, {std::make_shared<ir::ConstInt>(phys_rows, DataType::INDEX, op->span_),
                       std::make_shared<ir::ConstInt>(phys_cols, DataType::INDEX, op->span_)});
  // Shared descriptors must dominate later uses even when this window is
  // empty at runtime. Guard both the destination subview and the source DMA.
  const auto src_view = transpose ? std::string{} : codegen.GetOrCreateTensorView(src);
  const bool guarded = pto_ops_detail::BeginNonEmptyRegion(xfer_elems, codegen, xfer_codes);
  std::string dst_view = codegen.NewNamedTemp("gather_row_view");
  std::ostringstream sv;
  sv << dst_view << " = pto.subview " << dst << "[" << row_off << ", " << col_off << "] sizes ["
     << ir::As<ir::ConstInt>(pto_shape[0])->value_ << ", " << ir::As<ir::ConstInt>(pto_shape[1])->value_
     << "] valid [" << dst_valid_codes[0] << ", " << dst_valid_codes[1] << "] : " << dst_type << " -> "
     << view_type;
  codegen.Emit(sv.str());
  codegen.RegisterTileBufType(dst_view, view_type);

  // GM source window -> partition_view, then tload into the subview. The
  // partition carries the *transfer extent*, not the static window — same as
  // tile.load, which likewise builds its partition type and sizes from
  // valid_shape. GetDimStrings renders a non-ConstInt extent as `?`, which
  // TLoadOp::verify accepts on the src partition shape.
  //
  // Narrowing the partition is LOAD-BEARING, not tidiness: on a2a3 the GM->L1
  // fractal path `TLoadGm2L1Nd2nz` takes `validRow`/`validCol` and never reads
  // them, deriving the DMA extent solely from the GlobalTensor shape — and unlike
  // its non-fractal `TLoadGm2L1Nd2nd` sibling it has no PTO_ASSERT cross-checking
  // the two. Setting only the subview's `valid [...]` would move the whole window
  // with no error anywhere. (a5 mirrors this: its tilelang tload template reads
  // `dst.valid_shape` instead.) Feeding both is what makes a dynamic extent
  // correct on either arch; tests/st/runtime/ops/test_gather_row_dynamic_valid_shape.py
  // is the on-device sentinel guarding it.
  std::string dtype_str = codegen.GetTypeString(src_tensor_type->dtype_);
  std::string src_view_type = codegen.GetTensorViewTypeString(src_tensor_type.get(), src_view);
  std::string partition_type = MakePartitionTensorViewType(GetDimStrings(xfer_elems), dtype_str);
  const auto& soff_elems = src_off->elements_;

  std::string src_pview;
  if (transpose) {
    // Transposing per-row gather: the GM row [r=1, c] must land as the L1 column
    // [c, 1]. pto.tload itself does NOT transpose, so we feed it a DN-strided
    // source (a [c, 1] DN partition) -> pto.tload runs DN2NZ, which IS the
    // transpose. Build a DN make_tensor_view of the GM source (shape/strides
    // swapped vs the canonical ND view, same base ptr) and partition the row as
    // a column, mirroring the matmul b_trans load (which loads a DN view into an
    // NZ tile). Without this the straight ND2NZ tload scrambles in the fractal
    // layout (wrong results / AICore 507018 at scale).
    CHECK_SPAN(!codegen.IsFifoEntry(src), op->span_)
        << "tile.gather_row with transpose=True cannot read a GM FIFO entry; use transpose=False";
    INTERNAL_CHECK_SPAN(src_tensor_type->shape_.size() == 2, op->span_)
        << "tile.gather_row transpose requires a 2D src";
    const auto& view = src_tensor_type->tensor_view_;
    const auto strides = view && !view->stride.empty()
                             ? view->stride
                             : ir::tensor_view_semantics::BuildLogicalStridesFromLayout(
                                   src_tensor_type->shape_, view ? view->layout : ir::TensorLayout::ND);
    INTERNAL_CHECK_SPAN(strides.size() == 2, op->span_) << "tile.gather_row transpose requires two strides";
    const auto shape_codes = GetSizeCodes(src_tensor_type->shape_, codegen);
    const auto stride_codes = GetSizeCodes(strides, codegen);
    std::string dn_view = codegen.NewNamedTemp(src->name_hint_ + "_dn_view");
    std::ostringstream mv;
    // Swapping the physical strides preserves DN[i, j] = src[j, i] even when
    // sampling leaves a gap between source rows.
    mv << dn_view << " = pto.make_tensor_view " << codegen.GetTensorBasePtr(src) << ", shape = ["
       << shape_codes[1] << ", " << shape_codes[0] << "], strides = [" << stride_codes[1] << ", "
       << stride_codes[0] << "] {layout = #pto.layout<dn>} : " << src_view_type;
    codegen.Emit(mv.str());
    // Read src[phys, col_off : col_off + c] presented as the DN column [c, 1]:
    // offsets [col_off, phys] (swapped). xfer_elems/xfer_codes are already in
    // this swapped source order.
    std::vector<ExprPtr> tr_off = {soff_elems[1], soff_elems[0]};
    src_pview = EmitPartitionViewPTO(src->name_hint_, dn_view, src_view_type, partition_type,
                                     GetIndexOffsetCodes(tr_off, codegen), xfer_codes, codegen);
  } else {
    src_pview = EmitPartitionViewPTO(src->name_hint_, src_view, src_view_type, partition_type,
                                     GetIndexOffsetCodes(soff_elems, codegen), xfer_codes, codegen);
  }

  std::ostringstream tload_line;
  tload_line << "pto.tload ins(" << src_pview << " : " << partition_type << ") outs(" << dst_view << " : "
             << view_type << ")" << attributes;
  codegen.Emit(tload_line.str());
  pto_ops_detail::EndNonEmptyRegion(guarded, codegen);
  return "";
}

// Helper function for Sort32: emits pto.tsort32
// PTOAS expects: ins(src, idx[, tmp] : src_type, idx_type[, tmp_type]) outs(dst : dst_type)
static std::string MakeSort32CodegenPTO(const std::string& pto_op_name, const CallPtr& op,
                                        codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2 || op->args_.size() == 3, op->span_)
      << "Operation:[" << pto_op_name << "] requires 2 or 3 arguments (src, idx[, tmp]), but got "
      << op->args_.size();

  // Preserve the existing A2/A3 bridge for every planner. A5 additionally
  // needs it only when PyPTO/DSA-RP emits fixed addresses and invokes level3.
  const bool level3 =
      codegen.GetBackend().RequireExtension<AscendTargetSpec>().toolchain.requires_level3_tmp_scratch ||
      codegen.EmitTileAddr();
  std::string src = codegen.GetExprAsCode(op->args_[0]);
  std::string idx = codegen.GetExprAsCode(op->args_[1]);
  std::string src_type = codegen.GetExprTypeAnnotation(op->args_[0]);
  std::string idx_type = codegen.GetExprTypeAnnotation(op->args_[1]);
  std::string tmp;
  std::string tmp_type;
  bool use_static_views = false;
  if (level3 && op->args_.size() == 3) {
    // PTOAS level3 TSORT32 verifies explicit tmp against static valid_shape.
    tmp = EnsureStaticViewTileSsa(op->args_[2], codegen, "sort32_tmp_view");
    tmp_type = codegen.GetViewTileBufTypeStringFromTileType(As<ir::TileType>(op->args_[2]->GetType()));
  } else if (level3) {
    // alloc_tile carries valid extents as operands, so its SSA type remains
    // dynamic even when the IR valid_shape is fully static. PTOAS uses the
    // source *type* to decide whether an aligned tsort32 can skip implicit
    // scratch. Rebind static inputs to zero-copy views so a 32-aligned width
    // is recognized instead of being rejected as a dynamic level3 form.
    auto src_tile = As<ir::TileType>(op->args_[0]->GetType());
    auto idx_tile = As<ir::TileType>(op->args_[1]->GetType());
    INTERNAL_CHECK_SPAN(src_tile && idx_tile, op->span_)
        << "Internal error: tile.sort32 inputs must be TileType";
    const auto src_valid = ir::tile_view_semantics::GetEffectiveTileView(*src_tile).valid_shape;
    const bool has_static_valid =
        src_valid.size() == 2 && As<ir::ConstInt>(src_valid[0]) && As<ir::ConstInt>(src_valid[1]);
    if (has_static_valid) {
      use_static_views = true;
      src = EnsureStaticViewTileSsa(op->args_[0], codegen, "sort32_src_view");
      idx = EnsureStaticViewTileSsa(op->args_[1], codegen, "sort32_idx_view");
      src_type = codegen.GetViewTileBufTypeStringFromTileType(src_tile);
      idx_type = codegen.GetViewTileBufTypeStringFromTileType(idx_tile);
    }
  } else if (op->args_.size() == 3) {
    tmp = codegen.GetExprAsCode(op->args_[2]);
    tmp_type = codegen.GetExprTypeAnnotation(op->args_[2]);
  }

  auto dst_var = codegen.GetCurrentResultVar();
  INTERNAL_CHECK_SPAN(dst_var, op->span_) << "Internal error: tile.sort32 requires an assignment target";
  auto dst_tile = As<ir::TileType>(dst_var->GetType());
  INTERNAL_CHECK_SPAN(dst_tile, op->span_) << "Internal error: tile.sort32 result must be a TileType";
  const bool use_static_dst = level3 && (op->args_.size() == 3 || use_static_views);
  auto sort_dst_tile = dst_tile;
  if (use_static_dst && !pto_ops_detail::HasStaticValidShape(dst_tile)) {
    // Keep the result allocation's runtime logical valid_shape for downstream
    // stores, but present TSORT32 with a static view of that allocation's full
    // physical capacity. PTOAS level3 rejects a dynamic destination view even
    // though the source valid width determines how many tuples are produced.
    auto physical_view = ir::tile_view_semantics::GetEffectiveTileView(*dst_tile);
    physical_view.valid_shape = dst_tile->shape_;
    sort_dst_tile = std::make_shared<ir::TileType>(dst_tile->shape_, dst_tile->dtype_, dst_tile->memref_,
                                                   physical_view, dst_tile->memory_space_);
  }
  const std::string dst = use_static_dst
                              ? EnsureTileViewSsa(dst_var, sort_dst_tile, codegen, "sort32_dst_view")
                              : codegen.GetCurrentResultTarget();
  const std::string dst_type = use_static_dst ? codegen.GetViewTileBufTypeStringFromTileType(sort_dst_tile)
                                              : codegen.GetCurrentResultTileBufTypeString();

  std::ostringstream oss;
  oss << pto_op_name;
  // ins clause: src, idx[, tmp]
  oss << " ins(" << src << ", " << idx;
  if (!tmp.empty()) {
    oss << ", " << tmp;
  }
  if (!src_type.empty() || !idx_type.empty() || !tmp_type.empty()) {
    oss << " : " << src_type << ", " << idx_type;
    if (!tmp.empty()) {
      oss << ", " << tmp_type;
    }
  }
  // outs clause: dst only (idx is modified in-place by hardware)
  oss << ") outs(" << dst;
  if (!dst_type.empty()) {
    oss << " : " << dst_type;
  }
  oss << ")";

  codegen.Emit(oss.str());
  return "";
}

// Helper function for GatherMask: emits row-axis pto.tgather with maskPattern attribute.
// PTOAS expects:
//   ins(src, {maskPattern = #pto.mask_pattern<Pxxxx>} : src_type, "row") outs(dst : dst_type)
static std::string MakeGatherMaskCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_)
      << "tile.gather_mask requires 1 argument (src), but got " << op->args_.size();

  int pattern = op->GetKwarg<int>("mask_pattern");
  CHECK(pattern >= 1 && pattern < static_cast<int>(mask_patterns.size()))
      << "mask_pattern out of range: " << pattern;

  std::string src = codegen.GetExprAsCode(op->args_[0]);
  std::string src_type = codegen.GetExprTypeAnnotation(op->args_[0]);
  std::string dst = codegen.GetCurrentResultTarget();
  std::string dst_type = codegen.GetCurrentResultTileBufTypeString();

  std::ostringstream oss;
  oss << "pto.tgather ins(" << src << ", {maskPattern = #pto.mask_pattern<" << mask_patterns.at(pattern)
      << ">}";
  if (!src_type.empty()) {
    oss << " : " << src_type;
  }
  oss << ", \"row\") outs(" << dst;
  if (!dst_type.empty()) {
    oss << " : " << dst_type;
  }
  oss << ")";

  codegen.Emit(oss.str());
  return "";
}

// Helper for tile.gather_compare (TGATHER compare-form, two outputs):
//   pto.tgather ins(src, kvalue, tmp {cmpMode = #pto<cmp eq>, offset = N : i32}
//                   : src_ty, kv_ty, tmp_ty)
//               outs(dst, cdst : dst_ty, cdst_ty)
//
// Op surface: 3 inputs / TupleType{dst_TileType, cdst_TileType} output. The DPS
// dst/cdst buffers are bound by downstream `<element> = tuple_var[i]`
// AssignStmts (parser desugaring of `dst, cdst = ...`) rather than named in
// args_, so PrepareTupleOutputs recovers and allocates them.
static std::string MakeGatherCompareCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
      << "tile.gather_compare requires 3 arguments (src, kvalue, tmp), but got " << op->args_.size();

  const auto outs = codegen.PrepareTupleOutputs(op);

  int cmp_mode = op->GetKwarg<int>("cmp_mode");
  CHECK(cmp_mode >= 0 && cmp_mode < 6) << "tile.gather_compare cmp_mode out of range: " << cmp_mode;
  static constexpr const char* kCmpNames[] = {"eq", "ne", "lt", "le", "gt", "ge"};
  int offset = op->GetKwarg<int>("offset", 0);

  std::string src = codegen.GetExprAsCode(op->args_[0]);
  std::string kvalue = codegen.GetExprAsCode(op->args_[1]);
  std::string tmp = codegen.GetExprAsCode(op->args_[2]);
  std::string src_ty = codegen.GetExprTypeAnnotation(op->args_[0]);
  std::string kv_ty = codegen.GetExprTypeAnnotation(op->args_[1]);
  std::string tmp_ty = codegen.GetExprTypeAnnotation(op->args_[2]);

  if (codegen.GetBackend().RequireExtension<AscendTargetSpec>().toolchain.requires_level3_tmp_scratch) {
    const auto scratch = StaticLogicalBufferDescriptor(op->args_[2]->GetType());
    // Runtime valid extents do not change the physical workspace layout.
    const auto source_tile = As<ir::TileType>(op->args_[0]->GetType());
    const auto rows = As<ir::ConstInt>(source_tile->shape_[0]);
    const auto cols = As<ir::ConstInt>(source_tile->shape_[1]);
    const auto plan =
        rows && cols ? PlanGatherCompareScratch(rows->value_, cols->value_, source_tile->dtype_.GetByte())
                     : std::nullopt;
    CHECK_SPAN(plan && scratch && scratch->dtype_ == DataType::UINT8 && scratch->shape_[0] == 1 &&
                   IsAlignedDenseVecBuffer(scratch) && scratch->valid_shape_ == scratch->shape_,
               op->span_)
        << "gather_compare requires a full-valid dense UINT8 workspace";
    const auto capacity = ir::storage_size::StaticStorageBytes(
        static_cast<uint64_t>(scratch->shape_[0]) * scratch->shape_[1], DataType::UINT8);
    CHECK_SPAN(
        capacity && *capacity >= static_cast<uint64_t>(plan->bytes) && *capacity % plan->mask_cols == 0,
        op->span_)
        << "gather_compare workspace must reserve mask, indices and thresholds: requires at least "
        << plan->bytes << " bytes, aligned to " << plan->mask_cols << " bytes";
    auto type_string = [&](int64_t r, int64_t c) {
      return codegen::FormatTileBufTypeString("vec", "ui8", r, c, ir::TileLayout::row_major,
                                              ir::TileLayout::none_box, 512, ir::PadValue::null,
                                              ir::CompactMode::null, r, c);
    };
    // These are descriptor-only views of the already planned workspace. Passing
    // the full backing descriptor to TGATHER would place its private tables
    // beyond the allocation and use the backing width as the mask row pitch.
    const int64_t mask_bytes = plan->rows * plan->mask_cols;
    const auto prefix_type = type_string(1, mask_bytes);
    const auto prefix = codegen.NewNamedTemp("gather_workspace_prefix");
    const auto zero = codegen.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
    codegen.Emit(prefix + " = pto.subview " + tmp + "[" + zero + ", " + zero + "] sizes [1, " +
                 std::to_string(mask_bytes) + "] : " + tmp_ty + " -> " + prefix_type);
    const auto mask = codegen.NewNamedTemp("gather_mask");
    const auto mask_type = type_string(plan->rows, plan->mask_cols);
    codegen.Emit(mask + " = pto.treshape " + prefix + " : " + prefix_type + " -> " + mask_type);
    tmp = mask;
    tmp_ty = mask_type;
  }

  std::ostringstream oss;
  oss << "pto.tgather ins(" << src << ", " << kvalue << ", " << tmp;
  if (!src_ty.empty() || !kv_ty.empty() || !tmp_ty.empty()) {
    oss << " : " << src_ty << ", " << kv_ty << ", " << tmp_ty;
  }
  oss << ") outs(" << outs[0].name << ", " << outs[1].name;
  if (!outs[0].type_str.empty() || !outs[1].type_str.empty()) {
    oss << " : " << outs[0].type_str << ", " << outs[1].type_str;
  }
  oss << ") {cmpMode = #pto<cmp " << kCmpNames[cmp_mode] << ">, offset = " << offset << " : i32}";

  codegen.Emit(oss.str());
  return "";
}

// Helper for tile.scatter (TSCATTER index form, DPS):
//   pto.tscatter ins(%src, %indexes : src_ty, idx_ty) outs(%dst : dst_ty)
//
// IR surface: 3-input op (dst, src, indexes) marked
// set_output_reuses_input(0) — the AssignStmt LHS aliases `dst` so
// GetCurrentResultTarget() returns the same SSA as args_[0].
static std::string MakeScatterCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
      << "tile.scatter requires 3 arguments (dst, src, indexes), but got " << op->args_.size();

  std::string src = codegen.GetExprAsCode(op->args_[1]);
  std::string idx = codegen.GetExprAsCode(op->args_[2]);
  std::string src_type = codegen.GetExprTypeAnnotation(op->args_[1]);
  std::string idx_type = codegen.GetExprTypeAnnotation(op->args_[2]);

  std::string dst = codegen.GetCurrentResultTarget();
  std::string dst_type = codegen.GetCurrentResultTileBufTypeString();

  // DPS in-place contract: tile.scatter is set_output_reuses_input(0), so the
  // result buffer must alias the `dst` input tile (args_[0]). Otherwise the
  // tscatter writes a freshly-allocated tile and the rows it does not touch are
  // never initialized with `dst`'s values. PTOCodegen guarantees this by
  // binding the result var to the input SSA (ShouldAliasScatterResultToInput).
  std::string input_ssa = codegen.GetExprAsCode(op->args_[0]);
  INTERNAL_CHECK(!dst.empty() && dst == input_ssa)
      << "Internal error: tile.scatter result SSA must alias the dst input tile SSA, got dst=" << dst
      << ", input=" << input_ssa;

  std::ostringstream oss;
  oss << "pto.tscatter ins(" << src << ", " << idx;
  // Emit the type clause only when both annotations are present; printing one
  // alone would produce malformed PTOAS (": , idx" or ": src, "). The two
  // operands are typed tiles produced by the same lowering, so they should
  // either both carry an annotation or (in untyped contexts) both lack one — a
  // one-sided annotation signals a real codegen bug, not a valid input.
  INTERNAL_CHECK_SPAN(src_type.empty() == idx_type.empty(), op->span_)
      << "Internal error: tile.scatter src/indexes type annotations must both be present or both "
         "absent, got src_type='"
      << src_type << "', idx_type='" << idx_type << "'";
  if (!src_type.empty() && !idx_type.empty()) {
    oss << " : " << src_type << ", " << idx_type;
  }
  oss << ") outs(" << dst;
  if (!dst_type.empty()) {
    oss << " : " << dst_type;
  }
  oss << ")";

  codegen.Emit(oss.str());
  return "";
}

// Helper for tile.scatter_mask (DPS; row-direction mask form):
//   pto.tscatter ins(%src, {maskPattern = #pto.mask_pattern<Pxxxx>} : src_ty, "row")
//                outs(%dst : dst_ty)
//
// The maskPattern rides *inside* ins() right after the src operand, exactly
// like pto.tgather's mask form — PTOAS parses ins() as "src, attr-dict :
// type" and rejects a bare ins(%src ...) ("expected ',' after src operand").
// The type annotation follows the attr dict, still inside ins().
//
// IR surface: 2-input op (dst, src) + mask_pattern attr; dst aliased via
// set_output_reuses_input(0). PyPTO's mask-scatter semantics expand columns
// within each row, which PTOAS v0.55 names the "row" axis.
static std::string MakeScatterMaskCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_)
      << "tile.scatter_mask requires 2 arguments (dst, src), but got " << op->args_.size();

  int pattern = op->GetKwarg<int>("mask_pattern");
  CHECK(pattern >= 1 && pattern < static_cast<int>(mask_patterns.size()))
      << "tile.scatter_mask mask_pattern out of range: " << pattern;

  std::string src = codegen.GetExprAsCode(op->args_[1]);
  std::string src_type = codegen.GetExprTypeAnnotation(op->args_[1]);
  std::string dst = codegen.GetCurrentResultTarget();
  std::string dst_type = codegen.GetCurrentResultTileBufTypeString();

  // DPS in-place contract (mirror of tile.scatter): the result must alias the
  // `dst` input tile (args_[0]). NOTE: the mask-form emission zero-fills dst and
  // writes only the mask-marked columns, so it does NOT itself preserve dst's
  // unselected columns — DPS preserve is reconstructed upstream by the
  // tensor.scatter_mask lowering (sel-blend); see op_conversion_registry.cpp.
  std::string input_ssa = codegen.GetExprAsCode(op->args_[0]);
  INTERNAL_CHECK(!dst.empty() && dst == input_ssa)
      << "Internal error: tile.scatter_mask result SSA must alias the dst input tile SSA, got dst=" << dst
      << ", input=" << input_ssa;

  std::ostringstream oss;
  // maskPattern rides inside ins() after src, followed by the type annotation
  // and the mandatory PTOAS v0.55 row axis:
  //   pto.tscatter ins(%src, {maskPattern = #pto.mask_pattern<Pxxxx>} : src_ty, "row")
  //                outs(%dst : dst_ty)
  oss << "pto.tscatter ins(" << src << ", {maskPattern = #pto.mask_pattern<" << mask_patterns.at(pattern)
      << ">}";
  if (!src_type.empty()) {
    oss << " : " << src_type;
  }
  oss << ", \"row\") outs(" << dst;
  if (!dst_type.empty()) {
    oss << " : " << dst_type;
  }
  oss << ")";

  codegen.Emit(oss.str());
  return "";
}

// Helper function for MrgSort format2: emits pto.tmrgsort
// Supports 2-4 way merge. tmp is the last ins operand and carries the
// {exhausted} attribute; outs holds dst plus a synthesized executed vector
// (vector<4xi16>) — the executed status is not an IR-level tile operand:
//   2-way: ins(src0, src1, tmp {exhausted} : src_types..., tmp_type)
//          outs(dst, executed : dst_type, vector<4xi16>)
//   3-way: ins(src0, src1, src2, tmp {exhausted} : ...) outs(dst, executed : ...)
//   4-way: ins(src0, src1, src2, src3, tmp {exhausted} : ...) outs(dst, executed : ...)
static std::string MakeMrgSortCodegenPTO(const std::string& pto_op_name, const CallPtr& op,
                                         codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() >= 3 && op->args_.size() <= 5, op->span_)
      << "Operation:[" << pto_op_name << "] requires 3-5 arguments (2-4 srcs + tmp), but got "
      << op->args_.size();

  size_t n_srcs = op->args_.size() - 1;

  std::vector<std::string> srcs, src_types;
  for (size_t i = 0; i < n_srcs; ++i) {
    srcs.push_back(codegen.GetExprAsCode(op->args_[i]));
    src_types.push_back(codegen.GetExprTypeAnnotation(op->args_[i]));
  }

  std::string dst = codegen.GetCurrentResultTarget();
  std::string dst_type = codegen.GetCurrentResultTileBufTypeString();
  std::string tmp = codegen.GetExprAsCode(op->args_[n_srcs]);
  std::string tmp_type = codegen.GetExprTypeAnnotation(op->args_[n_srcs]);
  std::string executed_vec = codegen.NewNamedTemp("executed_vec");
  codegen.Emit(executed_vec + " = arith.constant dense<0> : vector<4xi16>");

  bool exhausted = op->GetKwarg<bool>("exhausted", false);
  std::string exhausted_attr = exhausted ? "{exhausted = true}" : "{exhausted = false}";

  std::ostringstream oss;
  oss << pto_op_name << " ins(";
  for (size_t i = 0; i < n_srcs; ++i) {
    oss << srcs[i] << ", ";
  }
  oss << tmp << " " << exhausted_attr;

  bool has_types = !tmp_type.empty();
  for (const auto& t : src_types) {
    if (!t.empty()) {
      has_types = true;
      break;
    }
  }
  if (has_types) {
    oss << " : ";
    for (size_t i = 0; i < n_srcs; ++i) {
      oss << src_types[i] << ", ";
    }
    oss << tmp_type;
  }

  oss << ") outs(" << dst << ", " << executed_vec;
  if (!dst_type.empty()) {
    oss << " : " << dst_type << ", vector<4xi16>";
  }
  oss << ")";

  codegen.Emit(oss.str());
  return "";
}

// Helper function for MrgSort1 format1: emits pto.tmrgsort
// format1: ins(src, blockLen : src_type, i32) outs(dst : dst_type)
static std::string MakeMrgSort1CodegenPTO(const std::string& pto_op_name, const CallPtr& op,
                                          codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_)
      << "Operation:[" << pto_op_name << "] requires 2 arguments (src, block_len), but got "
      << op->args_.size();

  std::string src = codegen.GetExprAsCode(op->args_[0]);
  std::string src_type = codegen.GetExprTypeAnnotation(op->args_[0]);

  // blockLen must be i32 per PTO ISA. Constants use the optimized dedup path;
  // runtime variables (e.g., loop-carried block_len) go through GetExprAsCode + cast.
  std::string block_len;
  if (auto const_int = ir::As<ir::ConstInt>(op->args_[1])) {
    block_len = codegen.GetOrEmitConstant(static_cast<int64_t>(static_cast<int32_t>(const_int->value_)),
                                          DataType::INT32);
  } else {
    block_len = codegen.GetExprAsCode(op->args_[1]);
    block_len = codegen.EmitCastToI32(op->args_[1], block_len);
  }

  std::string dst = codegen.GetCurrentResultTarget();
  std::string dst_type = codegen.GetCurrentResultTileBufTypeString();

  std::ostringstream oss;
  oss << pto_op_name << " ins(" << src << ", " << block_len;
  if (!src_type.empty()) {
    oss << " : " << src_type << ", i32";
  }
  oss << ") outs(" << dst;
  if (!dst_type.empty()) {
    oss << " : " << dst_type;
  }
  oss << ")";

  codegen.Emit(oss.str());
  return "";
}

// Resolve the exact tile_buf type carried by a view source's emitted SSA.
static std::string GetViewSourceType(codegen::PTOCodegen& codegen, const ir::ExprPtr& src_arg) {
  std::string src_type = codegen.GetExprTypeAnnotation(src_arg);
  if (src_type.empty()) {
    // MemRef-less source (a view over a cross-core tpop slot): no SSA type was
    // registered and GetExprTypeAnnotation's TileType arm requires a MemRef.
    if (auto src_var = AsVarLike(src_arg)) {
      if (auto tile_type = As<ir::TileType>(src_var->GetType())) {
        src_type = codegen.GetTileBufTypeStringFromTileType(tile_type);
      }
    }
  }
  return src_type;
}

// Extract addresses from the actual tile descriptors, including subviews and
// multi-buffer slots. Do this after each result allocation: caching pointers
// across instructions ends the source tile's lifetime too soon in level2.
static std::string SortPointer(codegen::PTOCodegen& cg, const ExprPtr& tile, const std::string& ptr_type,
                               int64_t alignment, bool destination = false) {
  const auto ssa = destination ? cg.GetCurrentResultTarget() : cg.GetExprAsCode(tile);
  const auto type = destination ? cg.GetCurrentResultTileBufTypeString() : GetViewSourceType(cg, tile);
  const auto tile_type = As<ir::TileType>(tile->GetType());
  INTERNAL_CHECK_SPAN(tile_type && !type.empty(), tile->span_) << "Expected a sort tile descriptor";
  if (const auto* view = cg.FindSubviewAncestor(ssa)) {
    CHECK_SPAN(view->byte_offset_mod_32 >= 0 && view->byte_offset_mod_32 % alignment == 0, tile->span_)
        << "Sort subview must be provably " << alignment << "-byte aligned";
    // A reshape can hide the row gaps of a partial-width slice.
    for (; view; view = cg.FindSubviewAncestor(view->source_ssa)) {
      CHECK_SPAN(view->view_rows == 1 || (view->source_cols > 0 && view->view_cols == view->source_cols),
                 tile->span_)
          << "Sort inputs must occupy contiguous storage in the source tile";
    }
  } else if (tile_type->memref_) {
    // A negative offset denotes a root allocation placed later by PTOAS.
    const auto base = As<ir::ConstInt>((*tile_type->memref_)->byte_offset_);
    CHECK_SPAN(!base || base->value_ < 0 || base->value_ % alignment == 0, tile->span_)
        << "Sort tile base must be " << alignment << "-byte aligned";
  }
  auto ptr = cg.NewNamedTemp("sort_ptr");
  cg.Emit(ptr + " = pto.tile_buf_addr " + ssa + " : " + type + " -> " + ptr_type);
  return ptr;
}

static std::string SortPointerType(codegen::PTOCodegen& cg, const CallPtr& op) {
  CHECK_SPAN(cg.IsAIVFunction(), op->span_) << op->op_->name_ << " requires an A5 vector kernel";
  const auto tile = cg.GetCurrentResultTileType();
  INTERNAL_CHECK_SPAN(tile && cg.GetCurrentResultVar(), op->span_) << "Expected a sort assignment target";
  return "!pto.ptr<" + cg.GetTypeString(tile->dtype_) + ", ub>";
}

static std::string MakeBitSortCodegenPTO(const CallPtr& op, codegen::CodegenBase& base) {
  auto& cg = AsPto(base);
  const auto ptr = SortPointerType(cg, op);
  const std::string idx_ptr = "!pto.ptr<ui32, ub>";
  const auto dst = SortPointer(cg, cg.GetCurrentResultVar(), ptr, 32, true);
  const auto src = SortPointer(cg, op->args_[0], ptr, 32);
  const auto idx = SortPointer(cg, op->args_[1], idx_ptr, 32);
  const auto repeats = cg.EmitCastToIndex(op->args_[2], cg.GetExprAsCode(op->args_[2]));
  return "pto.vbitsort " + dst + ", " + src + ", " + idx + ", " + repeats + " : " + ptr + ", " + ptr + ", " +
         idx_ptr + ", index";
}

// Each length occupies its own 16-bit lane. The config holds the repeat
// count in bits 0..7, enabled sources in 8..11 and suspension in bit 12.
// Fold constant fields together and widen runtime scalars before shifting.
static std::string PackSortFields(codegen::PTOCodegen& cg, const std::vector<ExprPtr>& fields,
                                  int64_t fixed) {
  std::string packed;
  auto combine = [&](const std::string& value) {
    if (packed.empty()) {
      packed = value;
    } else {
      const auto next = cg.NewTemp();
      cg.Emit(next + " = arith.ori " + packed + ", " + value + " : i64");
      packed = next;
    }
  };
  for (size_t i = 0; i < fields.size(); ++i) {
    const auto& field = fields[i];
    const int64_t shift = 16 * static_cast<int64_t>(i);
    if (auto n = ir::arith::TryEvaluateIntConstant(field)) {
      fixed |= *n << shift;
      continue;
    }
    auto value = cg.EmitCastToI64(field, cg.GetExprAsCode(field));
    if (shift != 0) {
      const auto shifted = cg.NewTemp();
      cg.Emit(shifted + " = arith.shli " + value + ", " + cg.GetOrEmitConstant(shift, DataType::INT64) +
              " : i64");
      value = shifted;
    }
    combine(value);
  }
  if (fixed != 0 || packed.empty()) combine(cg.GetOrEmitConstant(fixed, DataType::INT64));
  return packed;
}

static std::string MakeMergeSortCodegenPTO(const CallPtr& op, codegen::CodegenBase& base) {
  auto& cg = AsPto(base);
  const auto ptr = SortPointerType(cg, op);
  const auto dst = SortPointer(cg, cg.GetCurrentResultVar(), ptr, 32, true);
  const auto lengths = As<ir::MakeTuple>(op->args_[4]);
  const auto offsets = As<ir::MakeTuple>(op->args_[5]);
  INTERNAL_CHECK_SPAN(lengths && offsets, op->span_) << "Expected merge_sort lengths and offsets tuples";
  std::array<std::string, 4> sources;
  const auto first = SortPointer(cg, op->args_[0], ptr, 8);
  int64_t mask = 0;
  for (size_t i = 0; i < sources.size(); ++i) {
    const auto length = As<ir::ConstInt>(lengths->elements_[i]);
    if (length && length->value_ == 0) {
      // The instruction still takes four pointers. Never form an address
      // into a disabled source, even when its allocation differs.
      sources[i] = sources[0];
      continue;
    }
    mask |= int64_t{1} << i;
    const auto source = op->args_[i] == op->args_[0] ? first : SortPointer(cg, op->args_[i], ptr, 8);
    const auto& offset = offsets->elements_[i];
    if (ir::arith::TryEvaluateIntConstant(offset) == 0) {
      sources[i] = source;
    } else {
      const auto index = cg.EmitCastToIndex(offset, cg.GetExprAsCode(offset));
      sources[i] = cg.NewNamedTemp("sort_run");
      cg.Emit(sources[i] + " = pto.addptr " + source + ", " + index + " : " + ptr + ", index -> " + ptr);
    }
  }
  const auto counts = PackSortFields(cg, lengths->elements_, 0);
  const int64_t config = (mask << 8) | (op->GetKwarg<bool>("exhausted", false) ? 1 << 12 : 0);
  const auto control = PackSortFields(cg, {op->args_[6]}, config);
  std::ostringstream instruction;
  instruction << "pto.vmrgsort4 " << dst;
  for (const auto& source : sources) instruction << ", " << source;
  instruction << ", " << counts << ", " << control << " : " << ptr;
  for (size_t i = 0; i < sources.size(); ++i) instruction << ", " << ptr;
  return instruction.str() + ", i64, i64";
}

// Emit a metadata-only `pto.treshape` reinterpret of `src_arg` into the current
// result. Shared by tile reshape/view codegen lambdas:
// both lower a MemRef-less view (e.g. over a cross-core tpop slot) to a
// pto.treshape that READS the source SSA — no data movement. `result_type` is the
// result var's TileType buf-type (empty if none); when present a fresh temp
// buffer is bound so the view gets its own SSA name and `: src -> dst` annotation
// (the MemRef-less source's type comes from the TileType, not a MemRef).
static void EmitTreshapeViewFromSsa(codegen::PTOCodegen& codegen, const std::string& src,
                                    const std::string& src_type, std::string result_target,
                                    const std::string& result_type, const std::string& temp_prefix) {
  const bool needs_valid_init = result_type.find("v_row=?, v_col=?") != std::string::npos;
  if (needs_valid_init) {
    const auto result = codegen.GetCurrentResultVar();
    INTERNAL_CHECK(result) << "Internal error: reshape result must have an IR variable";
    // A MemRef on the result does not prove that the emitted source is locally
    // bound: control-flow results may still inherit that MemRef. Follow the
    // actual SSA origin through reshape and subview definitions; PTOAS retains
    // the subview offset when binding the new descriptor.
    CHECK_SPAN(codegen.IsLocallyBoundTileName(src), result->span_)
        << "A dynamic-valid tile view requires a local allocation or TPOP source with contiguous slice "
           "ancestry; "
           "PTOAS cannot initialize strided subview-derived descriptors or views of unknown/control-flow "
           "handles. "
           "Materialize the source into a local tile before taking the view.";
  }
  if (!result_type.empty()) {
    result_target = codegen.NewNamedTemp(temp_prefix);
    codegen.SetCurrentResultBuf(result_target);
    codegen.RegisterTileBufType(result_target, result_type, codegen.GetCurrentResultTileType());
    codegen.RegisterTileViewName(result_target, src);
  }
  std::ostringstream oss;
  oss << result_target << " = pto.treshape " << src;
  if (!src_type.empty() && !result_type.empty()) {
    oss << " : " << src_type << " -> " << result_type;
  }
  codegen.Emit(oss.str());
  // TRESHAPE aliases storage only. Initialize the newly bound descriptor,
  // without mutating the source handle or exposing mutable-view DSL semantics.
  if (needs_valid_init) {
    const auto tile = codegen.GetCurrentResultTileType();
    INTERNAL_CHECK(tile) << "Internal error: reshape result must have a tile type";
    auto valid = ir::tile_view_semantics::GetEffectiveTileView(*tile).valid_shape;
    if (valid.size() == 1) {
      valid.insert(valid.begin(), std::make_shared<ir::ConstInt>(1, DataType::INDEX, ir::Span::unknown()));
    }
    const auto dims = GetSizeCodes(valid, codegen);
    INTERNAL_CHECK(dims.size() == 2) << "Internal error: reshape valid shape must be 2D";
    codegen.Emit("pto.set_validshape " + result_target + ", " + dims[0] + ", " + dims[1] + " : " +
                 result_type);
  }
}

// A fixed-address result declaration already carries the view over the inherited
// storage. Without addresses, only the actual source handle can stand in for it:
// a same-typed MemRef representative may have become stale after an if-phi rebind.
static bool TryReuseViewTarget(codegen::PTOCodegen& codegen, const std::string& source,
                               const std::string& target, const std::string& result_type,
                               bool result_has_memref, bool parameter_backed) {
  const auto existing_type = codegen.GetSSATileBufType(target);
  // Distinct handles alias only when compiler-owned addresses were emitted.
  // PTOAS-planned and caller-backed views must follow the actual source SSA.
  const bool reuse = result_has_memref && !existing_type.empty() && existing_type == result_type &&
                     ((codegen.EmitTileAddr() && !parameter_backed) || source == target);
  // An addressed declaration still represents a view even when no treshape
  // is emitted. Preserve that provenance for consumers such as SIMT, which
  // cannot reconstruct a sliced parent's physical pitch from the result type.
  // An identical source handle is an identity view and needs no new marker.
  if (reuse && source != target) codegen.RegisterTileViewName(target, source);
  return reuse;
}

// Same, resolving the source SSA and its type from the IR operand.
static void EmitTreshapeView(codegen::PTOCodegen& codegen, const ir::ExprPtr& src_arg,
                             std::string result_target, const std::string& result_type,
                             const std::string& temp_prefix) {
  // Annotate the operand with the type its SSA value was DEFINED with, which
  // GetExprTypeAnnotation resolves through the SSA → tile_buf-type map. Deriving
  // it from the IR TileType instead breaks whenever the def carries static valid
  // dims that `ExtractTileTypeInfo` renders as `v_row=?, v_col=?`: a `pto.subview`
  // def infers its valid from the slice `sizes`, so a reshape of a slice would
  // print `valid=?x?` at the use and MLIR rejects the def/use type mismatch.
  EmitTreshapeViewFromSsa(codegen, codegen.GetExprAsCode(src_arg), GetViewSourceType(codegen, src_arg),
                          std::move(result_target), result_type, temp_prefix);
}

struct StaticValidTileView {
  std::string ssa;
  std::string type;
};

// PTOAS special requirement (static valid_shape bridge):
//   pto.tquant.mx and the X-to-ZZ form of pto.tmov verify every operand tile_buf
//   with requireStaticShape: both physical dims and the type's v_row/v_col must
//   be compile-time constants. A dynamic valid leaves the tile's effective
//   extent at zero and the op becomes a silent no-op or fails verification.
//
// PyPTO's generic alloc_tile path deliberately emits v_row=?, v_col=? and
// conveys the live extent through separate valid_row/valid_col operands (so
// pl.set_validshape / runtime ctx_len work for ordinary Vec ops). That ABI
// cannot satisfy TQUANT/X2ZZ, so at these instruction sites only we insert a
// zero-copy pto.treshape whose *result type* carries the static valid extents
// from GetViewTileBufTypeStringFromTileType. Do not drop this bridge without a
// matching PTOAS change that accepts dynamic-valid tile_bufs on those ops.
static StaticValidTileView EmitStaticValidTileView(codegen::PTOCodegen& codegen, const ir::ExprPtr& arg,
                                                   const std::string& name_hint) {
  auto tile_type = As<ir::TileType>(arg->GetType());
  INTERNAL_CHECK_SPAN(tile_type, arg->span_) << "Internal error: grouped MX operand must be a TileType";
  const std::string source = codegen.GetExprAsCode(arg);
  const std::string source_type = GetViewSourceType(codegen, arg);
  const std::string static_type = codegen.GetViewTileBufTypeStringFromTileType(tile_type);
  INTERNAL_CHECK_SPAN(!source_type.empty() && !static_type.empty(), arg->span_)
      << "Internal error: grouped MX operand has no PTO type annotation";
  INTERNAL_CHECK_SPAN(
      static_type.find("v_row=?") == std::string::npos && static_type.find("v_col=?") == std::string::npos,
      arg->span_)
      << "Internal error: grouped MX operand must carry static valid dimensions";
  const std::string view = codegen.NewNamedTemp(name_hint);
  codegen.RegisterTileBufType(view, static_type, tile_type);
  if (tile_type->dtype_.IsPackedFp4()) {
    // PTOAS cannot treshape a custom packed FP4 type. Quantization's fresh
    // destination can instead carry static valid extents at its planned UB
    // address, preserving both the packed carrier shape and allocation.
    const auto memref = ir::GetDefinedMemRef(tile_type);
    const auto offset = memref ? As<ir::ConstInt>(memref->byte_offset_) : nullptr;
    CHECK_SPAN(codegen.EmitTileAddr() && offset, arg->span_)
        << "MXFP4 quantization requires a static PYPTO or DSA_RP memory allocation; "
           "PTOAS does not support packed FP4 treshape";
    const std::string address = codegen.GetOrEmitConstant(offset->value_, DataType::INT64);
    codegen.Emit(view + " = pto.alloc_tile addr = " + address + " : " + static_type);
  } else {
    codegen.Emit(view + " = pto.treshape " + source + " : " + source_type + " -> " + static_type);
  }
  return {view, static_type};
}

// TQUANT addresses its write-only scratch by a flat group index (axis1) or
// by the source row pitch (axis0). Describe those same bytes to PTOAS.
static StaticValidTileView EmitMxWorkspaceView(codegen::PTOCodegen& codegen, const ir::ExprPtr& operand,
                                               int64_t pitch, int64_t valid_rows, int64_t valid_cols,
                                               const std::string& name) {
  const auto tile = As<ir::TileType>(operand->GetType());
  const auto rows = As<ir::ConstInt>(tile->shape_[0])->value_;
  const auto cols = As<ir::ConstInt>(tile->shape_[1])->value_;
  const int64_t elements = rows * cols;
  if (pitch == 0) pitch = elements;
  auto dim = [&](int64_t value) -> ExprPtr {
    return std::make_shared<ir::ConstInt>(value, DataType::INDEX, operand->span_);
  };
  ir::TileView view;
  view.valid_shape = {dim(valid_rows), dim(valid_cols)};
  auto descriptor = [&](int64_t r, int64_t c, const ir::TileView& valid) {
    return codegen.GetViewTileBufTypeStringFromTileType(std::make_shared<ir::TileType>(
        std::vector<ExprPtr>{dim(r), dim(c)}, tile->dtype_, std::nullopt, valid, ir::MemorySpace::Vec));
  };
  const auto target_type = descriptor(elements / pitch, pitch, view);
  auto value = codegen.GetExprAsCode(operand);
  auto type = GetViewSourceType(codegen, operand);
  for (const auto* window = codegen.FindSubviewAncestor(value); window;
       window = codegen.FindSubviewAncestor(window->source_ssa)) {
    const bool column_major = window->source_type.find("blayout=col_major") != std::string::npos;
    const bool boxed = window->source_type.find("slayout=none_box") == std::string::npos;
    // Subviews use whole fractals when boxed. One outer group of rows (or
    // columns in DN) occupies consecutive bytes even for a partial-width cut.
    const auto box = ir::tile_view_semantics::GetBoxedTileAlignment(*tile);
    const int64_t inner_rows = boxed && box ? box->rows : 1;
    const int64_t inner_cols = boxed && box ? box->cols : 1;
    const bool contiguous = column_major
                                ? window->view_rows == window->source_rows || window->view_cols == inner_cols
                                : window->view_cols == window->source_cols || window->view_rows == inner_rows;
    CHECK_SPAN(contiguous, operand->span_)
        << "TQUANT scratch must occupy contiguous storage within its parent tile";
  }
  if (type == target_type) return {value, type};
  const auto target = codegen.NewNamedTemp(name);
  if (ir::tile_view_semantics::GetEffectiveTileView(*tile).slayout == ir::TileLayout::none_box) {
    if (elements % pitch != 0) {
      const auto flat_type = descriptor(1, elements, {});
      const auto flat = codegen.NewNamedTemp(name + "_flat");
      codegen.Emit(flat + " = pto.treshape " + value + " : " + type + " -> " + flat_type);
      const int64_t prefix = (elements / pitch) * pitch;
      type = descriptor(1, prefix, {});
      value = codegen.NewNamedTemp(name + "_prefix");
      const auto zero = codegen.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
      codegen.Emit(value + " = pto.subview " + flat + "[" + zero + ", " + zero + "] sizes [1, " +
                   std::to_string(prefix) + "] : " + flat_type + " -> " + type);
    }
    codegen.Emit(target + " = pto.treshape " + value + " : " + type + " -> " + target_type);
  } else {
    // PTOAS cannot reshape a boxed tile to ND. The actual tile handle includes
    // any subview offset and selected buffer slot.
    CHECK_SPAN(codegen.EmitTileAddr(), operand->span_)
        << "PTOAS v0.79 level2 cannot rebind boxed TQUANT scratch; use unboxed scratch or the PYPTO or "
           "DSA_RP planner";
    const auto pointer_type = "!pto.ptr<" + codegen.GetTypeString(tile->dtype_) + ", ub>";
    const auto pointer = codegen.NewNamedTemp(name + "_ptr");
    const auto address = codegen.NewNamedTemp(name + "_addr");
    codegen.Emit(pointer + " = pto.tile_buf_addr " + value + " : " + type + " -> " + pointer_type);
    codegen.Emit(address + " = pto.castptr " + pointer + " : " + pointer_type + " -> i64");
    codegen.Emit(target + " = pto.alloc_tile addr = " + address + " : " + target_type);
  }
  return {target, target_type};
}

// Helper for tile.tquant_mx_raw (value-returning MX block-32 quant) → pto.tquant.mx:
//   pto.tquant.mx ins(src : src_ty)
//                 outs(dst, scale, max, scaling : dst_ty, scale_ty, max_ty, scaling_ty)
//                 {quant_type = #pto<quant_type MXFP8>, grpAxis = ...}
//
// Op surface: 3 inputs (src, max_ws, scaling_ws) / TupleType{INT8 dst, UINT8 exp}.
// DPS dst/exp buffers are bound by downstream `tq_dst = raw[0]` / `tq_exp = raw[1]`
// AssignStmts from LowerCompositeOps (same pattern as tile.gather_compare).
static std::string MakeTQuantMxCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
      << "tile.tquant_mx_raw requires src, max, and scaling workspaces, but got " << op->args_.size();

  const DataType dtype = op->GetKwarg<DataType>("dtype", DataType::FP8E4M3FN);
  INTERNAL_CHECK_SPAN(dtype == DataType::FP8E4M3FN || dtype == DataType::FP4E2M1X2, op->span_)
      << "Internal error: tile.tquant_mx_raw reached codegen with unsupported dtype " << dtype.ToString();

  const auto outs = codegen.PrepareTupleOutputs(op);

  // Every TQUANT operand must take the static-valid bridge (see EmitStaticValidTileView).
  auto src_view = EmitStaticValidTileView(codegen, op->args_[0], "tquant_src_static");
  const int group_axis = op->GetKwarg<int>("group_axis", 1);
  const auto source = As<ir::TileType>(op->args_[0]->GetType());
  const auto valid = ir::GetValidShape(source);
  const int64_t rows = As<ir::ConstInt>(valid[0])->value_;
  const int64_t cols = As<ir::ConstInt>(valid[1])->value_;
  const int64_t pitch = group_axis == 0 ? As<ir::ConstInt>(source->shape_[1])->value_ : 0;
  const int64_t scratch_rows = group_axis == 0 ? rows / 32 : 1;
  const int64_t scratch_cols = group_axis == 0 ? cols : rows * (cols / 32);
  auto max_view =
      EmitMxWorkspaceView(codegen, op->args_[1], pitch, scratch_rows, scratch_cols, "tquant_max_static");
  auto scaling_view =
      EmitMxWorkspaceView(codegen, op->args_[2], pitch, scratch_rows, scratch_cols, "tquant_scaling_static");
  auto dst_view = EmitStaticValidTileView(codegen, outs[0].var, "tquant_dst_static");
  auto scale_view = EmitStaticValidTileView(codegen, outs[1].var, "tquant_exp_static");

  std::ostringstream oss;
  oss << "pto.tquant.mx ins(" << src_view.ssa << " : " << src_view.type;
  INTERNAL_CHECK_SPAN(group_axis == 0 || group_axis == 1, op->span_)
      << "Internal error: tile.tquant_mx_raw group_axis must be 0 or 1";
  oss << ") outs(" << dst_view.ssa << ", " << scale_view.ssa << ", " << max_view.ssa << ", "
      << scaling_view.ssa << " : " << dst_view.type << ", " << scale_view.type << ", " << max_view.type
      << ", " << scaling_view.type << ") {quant_type = #pto<quant_type "
      << (dtype == DataType::FP4E2M1X2 ? "MXFP4_E2M1" : "MXFP8") << ">, grpAxis = #pto<mx_group_axis axis"
      << group_axis << ">";
  if (op->GetKwarg<std::string>("quant_scale_alg", "ocp") == "nv") {
    oss << ", quantScaleAlg = #pto<quant_scale_alg nv>";
  }
  if (op->GetKwarg<bool>("interleave", false)) oss << ", interleave = true";
  oss << "}";
  codegen.Emit(oss.str());
  return "";
}

// tile.tmov_x2zz(src, tmp) → value-returning ZZ UINT8 tile. Codegen emits the
// PTOAS PR 1197 non-scaling third-operand form of pto.tmov. Same
// requireStaticShape rule as tquant.mx: every operand goes through
// EmitStaticValidTileView.
static std::string MakeTMovX2ZzCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_) << "tile.tmov_x2zz requires src and tmp operands";
  auto src_view = EmitStaticValidTileView(codegen, op->args_[0], "x2zz_src_static");
  auto tmp_view = EmitStaticValidTileView(codegen, op->args_[1], "x2zz_tmp_static");
  // Single-tile value return: InitMemRef already allocated the ZZ destination.
  auto dst_view = EmitStaticValidTileView(codegen, codegen.GetCurrentResultVar(), "x2zz_dst_static");
  const int group_axis = op->GetKwarg<int>("group_axis", 1);
  INTERNAL_CHECK_SPAN(group_axis == 0 || group_axis == 1, op->span_)
      << "Internal error: tile.tmov_x2zz group_axis must be 0 or 1";

  std::ostringstream oss;
  oss << "pto.tmov ins(" << src_view.ssa << " : " << src_view.type << ", " << tmp_view.ssa << " : "
      << tmp_view.type << ") outs(" << dst_view.ssa << " : " << dst_view.type
      << ") {grpAxis = #pto<mx_group_axis axis" << group_axis << ">}";
  codegen.Emit(oss.str());
  return "";
}

static OpSupportResult CheckMatScaleSupport(const Backend& backend, const CallPtr& call,
                                            const ir::TileTypePtr& src, const ir::TileTypePtr& dst) {
  const auto& fixpipe = backend.RequireExtension<AscendFixpipeSpec>();
  constexpr auto dest = FixpipeDest::kMat;
  const bool packed = ir::HasPackedFixpipeControl(call);
  if (fixpipe.SupportsFixpipePreQuant(src->dtype_, dst->dtype_, dest, packed)) {
    return {OpSupportStatus::Supported, ""};
  }
  return {OpSupportStatus::Unsupported,
          "the fix-pipe has no scale-bearing " + src->dtype_.ToString() + " -> " + dst->dtype_.ToString() +
              " mode. Supported Mat targets from a '" + src->dtype_.ToString() + "' accumulator here are " +
              fixpipe.DescribeFixpipePreQuantTargets(src->dtype_, dest, packed) +
              ". Scale in the vector unit instead -- pl.mul(pl.cast(result, ...), scale) -- and move that to "
              "Mat."};
}

static OpSupportResult CheckAssembleSupport(const Backend& backend, const CallPtr& call) {
  if (!ir::HasFixpipeScale(call)) return {OpSupportStatus::Supported, ""};
  if (call->args_.size() < 2 || !call->args_[0] || !call->args_[1]) {
    return {OpSupportStatus::Unknown, "tile.assemble requires target and source tiles"};
  }
  const auto dst = As<ir::TileType>(call->args_[0]->GetType());
  const auto src = As<ir::TileType>(call->args_[1]->GetType());
  if (!src || !dst || !src->GetMemorySpace() || !dst->GetMemorySpace()) {
    return {OpSupportStatus::Unknown, "tile.assemble requires resolved tile memory spaces"};
  }
  if (src->GetMemorySpace() != ir::MemorySpace::Acc || dst->GetMemorySpace() != ir::MemorySpace::Mat) {
    return {OpSupportStatus::Unsupported, "pre_quant requires an Acc-to-Mat writeback"};
  }
  return CheckMatScaleSupport(backend, call, src, dst);
}

static OpSupportResult CheckExtractSupport(const Backend& backend, const ir::CallPtr& call) {
  if (call->args_.empty() || !call->args_[0]) return {OpSupportStatus::Supported, ""};
  const auto source = ir::As<ir::TileType>(call->args_[0]->GetType());
  const auto target = ir::As<ir::TileType>(call->GetType());
  if (!source || !target) return {OpSupportStatus::Supported, ""};
  const auto channels = ir::GetFixpipeScaleOperand(call);
  const bool scaled = ir::HasFixpipeScale(call);
  if (!scaled && !call->GetKwarg<bool>("pre_relu", false) && source->dtype_ == target->dtype_) {
    return {OpSupportStatus::Supported, ""};
  }
  if ((source->memory_space_ && source->memory_space_ != ir::MemorySpace::Acc) ||
      (target->memory_space_ && target->memory_space_ != ir::MemorySpace::Mat)) {
    return {OpSupportStatus::Unsupported, "tile.extract FIXPIPE requires an Acc source and Mat destination"};
  }
  if (channels && backend.GetMemSize(ir::MemorySpace::Scaling) == 0) {
    return {OpSupportStatus::Unsupported, "tile.extract with a FIXPIPE scale tile requires Scaling memory"};
  }
  if (!ir::CubeMatWritebackUsesFixpipe(source->dtype_, target->dtype_, scaled)) {
    return {OpSupportStatus::Unsupported,
            "tile.extract unscaled FIXPIPE conversion requires FP32 to FP16 or BF16"};
  }
  if (scaled &&
      !backend.RequireExtension<AscendFixpipeSpec>().SupportsFixpipePreQuant(
          source->dtype_, target->dtype_, FixpipeDest::kExtractMat, ir::HasPackedFixpipeControl(call))) {
    return {OpSupportStatus::Unsupported,
            "tile.extract pre_quant does not support " + source->dtype_.ToString() + " -> " +
                target->dtype_.ToString() + " on the '" +
                backend.RequireExtension<AscendTargetSpec>().toolchain.pto_target_arch + "' backend"};
  }
  return {OpSupportStatus::Supported, ""};
}

void RegisterDataMoveOps(Backend& backend, AscendPtoTarget pto_target,
                         const std::unordered_set<std::string>& exclude_ops) {
  // Register ops with custom codegen logic
  auto reg = [&](const char* op_name, BackendCodegenFunc fn) {
    if (!ShouldRegister(exclude_ops, op_name)) return;
    backend.RegisterOp(op_name).f_codegen(std::move(fn));
  };

  if (pto_target == AscendPtoTarget::kA5 && ShouldRegister(exclude_ops, "tile.bitsort")) {
    backend.RegisterOp("tile.bitsort")
        .f_codegen(MakeBitSortCodegenPTO)
        .set_input_layout(0, ir::TileLayout::row_major)
        .set_input_layout(1, ir::TileLayout::row_major)
        .set_output_layout(ir::TileLayout::row_major);
  }
  if (pto_target == AscendPtoTarget::kA5 && ShouldRegister(exclude_ops, "tile.merge_sort")) {
    backend.RegisterOp("tile.merge_sort")
        .f_codegen(MakeMergeSortCodegenPTO)
        .set_input_layout(0, ir::TileLayout::row_major)
        .set_input_layout(1, ir::TileLayout::row_major)
        .set_input_layout(2, ir::TileLayout::row_major)
        .set_input_layout(3, ir::TileLayout::row_major)
        .set_output_layout(ir::TileLayout::row_major);
  }

  // tile.sort32 (TSORT32): all inputs and output must be row_major per ISA
  if (ShouldRegister(exclude_ops, "tile.sort32")) {
    backend.RegisterOp("tile.sort32")
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeSort32CodegenPTO("pto.tsort32", op, codegen);
        })
        .set_input_layout(0, ir::TileLayout::row_major)
        .set_input_layout(1, ir::TileLayout::row_major)
        .set_output_layout(ir::TileLayout::row_major);
  }

  // tile.gather_mask (TGATHER mask form): only src operand + maskPattern attribute
  reg("tile.gather_mask", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeGatherMaskCodegenPTO(op, codegen);
  });
  // tile.gather_compare (TGATHER compare form, two outputs):
  // 3-input op returning TupleType{dst, cdst}; outs() bound to downstream
  // TupleGetItemExpr consumers (parser desugars `dst, cdst = ...`).
  reg("tile.gather_compare", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeGatherCompareCodegenPTO(op, codegen);
  });
  // The paired scale address is emitted on alloc_tile.
  for (const auto* name : {"tile.bind_scale_addr", "tile.tget_scale_addr"}) {
    reg(name, [](const ir::CallPtr&, codegen::CodegenBase&) -> std::string { return {}; });
  }
  // tile.scatter (TSCATTER index form, DPS): 3-input op (dst, src, indexes).
  reg("tile.scatter", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeScatterCodegenPTO(op, codegen);
  });
  // tile.scatter_mask (DPS): 2-input op (dst, src) + maskPattern attr. PyPTO
  // codegen form lowered to a pto.tscatter mask emission — not a distinct ISA
  // instruction (see MakeScatterMaskCodegenPTO).
  reg("tile.scatter_mask", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeScatterMaskCodegenPTO(op, codegen);
  });

  // tile.mrgsort_format2 (TMRGSORT format2): all inputs and output must be row_major per ISA
  if (ShouldRegister(exclude_ops, "tile.mrgsort_format2")) {
    backend.RegisterOp("tile.mrgsort_format2")
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeMrgSortCodegenPTO("pto.tmrgsort", op, codegen);
        })
        .set_input_layout(0, ir::TileLayout::row_major)
        .set_input_layout(1, ir::TileLayout::row_major)
        .set_input_layout(2, ir::TileLayout::row_major)
        .set_input_layout(3, ir::TileLayout::row_major)
        .set_output_layout(ir::TileLayout::row_major);
  }
  // tile.mrgsort_format1 (TMRGSORT format1): src and output must be row_major per ISA
  if (ShouldRegister(exclude_ops, "tile.mrgsort_format1")) {
    backend.RegisterOp("tile.mrgsort_format1")
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeMrgSort1CodegenPTO("pto.tmrgsort", op, codegen);
        })
        .set_input_layout(0, ir::TileLayout::row_major)
        .set_output_layout(ir::TileLayout::row_major);
  }

  reg("tile.slice", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    // 3-5 args: (tile, shape, offset[, valid_shape[, drop_dims]]). The optional
    // 5th `drop_dims` operand only affects the result type's rank (already
    // reflected in the result tile-buf type) — the pto.subview sizes/offset come
    // from the full-rank shape/offset tuples, so codegen ignores it. An empty
    // 4th MakeTuple is the "no valid_shape" sentinel that pairs with drop_dims.
    INTERNAL_CHECK_SPAN(op->args_.size() >= 3 && op->args_.size() <= 5, op->span_)
        << "Operation:[tile.slice] requires 3-5 arguments (tile, shape, offset[, valid_shape[, "
           "drop_dims]]), but got "
        << op->args_.size();

    auto source_tile_type = ir::As<ir::TileType>(op->args_[0]->GetType());
    INTERNAL_CHECK_SPAN(source_tile_type, op->span_) << "tile.slice source must be TileType";

    std::string src = codegen.GetExprAsCode(op->args_[0]);
    std::string src_type = codegen.GetExprTypeAnnotation(op->args_[0]);

    auto offset_tuple = ir::As<ir::MakeTuple>(op->args_[2]);
    INTERNAL_CHECK_SPAN(offset_tuple, op->span_) << "tile.slice third argument must be a tuple (offset)";
    INTERNAL_CHECK_SPAN(offset_tuple->elements_.size() >= 2, op->span_)
        << "tile.slice offset tuple must have at least 2 elements (row, col), got "
        << offset_tuple->elements_.size();
    const auto pto_offsets = codegen::GetPtoTileCoordinates(*source_tile_type, offset_tuple->elements_);
    const auto offset_codes = GetSizeCodes({pto_offsets[0], pto_offsets[1]}, codegen);

    auto shape_tuple = ir::As<ir::MakeTuple>(op->args_[1]);
    INTERNAL_CHECK_SPAN(shape_tuple, op->span_) << "tile.slice shape must be a literal tuple";
    INTERNAL_CHECK_SPAN(shape_tuple->elements_.size() >= 2, op->span_)
        << "tile.slice shape must have at least 2 elements (rows, cols)";
    auto rows_const = ir::As<ir::ConstInt>(shape_tuple->elements_[0]);
    auto cols_const = ir::As<ir::ConstInt>(shape_tuple->elements_[1]);
    INTERNAL_CHECK_SPAN(rows_const && cols_const, op->span_)
        << "tile.slice shape must be compile-time constant for pto.subview sizes attribute";
    auto pto_shape = codegen::GetPtoTileCoordinates(*source_tile_type, shape_tuple->elements_);

    std::vector<std::string> valid_codes;
    // valid_shape is the optional 4th operand; an empty MakeTuple means "none"
    // (the form used when only drop_dims is supplied).
    auto valid_tuple = op->args_.size() >= 4 ? ir::As<ir::MakeTuple>(op->args_[3]) : nullptr;
    bool has_explicit_valid_shape = valid_tuple != nullptr && !valid_tuple->elements_.empty();
    if (has_explicit_valid_shape) {
      INTERNAL_CHECK_SPAN(valid_tuple, op->span_) << "tile.slice valid_shape must be a literal tuple";
      INTERNAL_CHECK_SPAN(valid_tuple->elements_.size() >= 2, op->span_)
          << "tile.slice valid_shape must have at least 2 elements";
    }

    std::string result_target = codegen.GetCurrentResultTarget();
    std::string result_type = codegen.GetCurrentResultTileBufTypeString();
    INTERNAL_CHECK_SPAN(!result_target.empty(), op->span_) << "tile.slice requires assignment target";

    // tile.slice shares its source storage through pto.subview. Nonempty
    // explicit validity goes into the `valid [...]` clause; static empty
    // validity is initialized on a dynamic descriptor below. Neither path
    // moves data, preserving the set_output_memory_inherit_input
    // contract (the result MemRef shares the source base by design) and
    // avoids the alias corruption seen in #1622 where the previous
    // materializing path's pto.tmov destination overlapped the source
    // allocation when the slice offset was dynamic.
    auto view_type_info = InferSubviewTileTypeComponents(*source_tile_type, *shape_tuple, *offset_tuple,
                                                         codegen.GetTypeString(source_tile_type->dtype_));
    const auto slice_type = codegen.GetCurrentResultTileType();
    INTERNAL_CHECK_SPAN(slice_type, op->span_) << "tile.slice result must be TileType";
    const auto pitch = ir::tile_view_semantics::DenseVectorPitch(*slice_type);
    const bool padded_prefix =
        pitch && slice_type->memref_ &&
        static_cast<uint64_t>(*pitch) <= (*slice_type->memref_)->size_ / slice_type->dtype_.GetByte() &&
        ir::IsConstValue(pto_offsets[0], 0) && ir::IsConstValue(pto_offsets[1], 0);
    if (padded_prefix) {
      // The backed prefix and its descriptor cover a full physical block. The
      // logical window still bounds the validity of every consumer, including TSTORE.
      const bool column = view_type_info.blayout == ir::TileLayout::col_major;
      pto_shape[column ? 0 : 1] = std::make_shared<ir::ConstInt>(*pitch, DataType::INDEX, op->span_);
      (column ? view_type_info.rows : view_type_info.cols) = *pitch;
    }
    if (!has_explicit_valid_shape &&
        (padded_prefix || view_type_info.v_row_dynamic || view_type_info.v_col_dynamic)) {
      // PTOAS cannot infer runtime clipping from a parent's dynamic type alone.
      // Carry PyPTO's window intersection explicitly, before drop_dims changes
      // the logical rank, so slice -> reinterpret retains empty/partial extents.
      auto inferred_valid = ir::InferWindowReadValidShape({
          /*source_physical=*/source_tile_type->shape_,
          /*source_valid=*/ir::GetValidShape(source_tile_type),
          /*offsets=*/offset_tuple->elements_,
          /*window=*/shape_tuple->elements_,
          /*requested_valid=*/{},
          /*kind=*/ir::WindowReadKind::kExactWindow,
          /*clamp=*/false,
          /*op_name=*/"tile.slice",
          /*bounds_remedy=*/"Keep the slice inside the source allocation",
          /*span=*/op->span_,
      });
      valid_tuple = std::make_shared<ir::MakeTuple>(inferred_valid, op->span_);
      has_explicit_valid_shape = true;
    }
    if (has_explicit_valid_shape) {
      const auto pto_valid = codegen::GetPtoTileCoordinates(*source_tile_type, valid_tuple->elements_);
      valid_codes = GetSizeCodes({pto_valid[0], pto_valid[1]}, codegen);
      // Explicit valid operands take precedence over PTOAS type inference. Each dim is
      // honored independently: a ConstInt valid operand yields a static result
      // dim, a dynamic operand yields a dynamic one. Do NOT promote both dims
      // to dynamic when one is — for the explicit `valid [...]` form PTOAS
      // reads each valid operand directly and requires the result tile_buf
      // type's v_row/v_col to match per-dim (a static `valid_col` operand with
      // a `v_col=?` result type is rejected: 'pto.subview' op expects result
      // valid_shape[1] to match inferred/explicit valid_col). This mirrors
      // tile.assemble's per-dim handling.
      auto valid_row_const = ir::As<ir::ConstInt>(valid_tuple->elements_[0]);
      auto valid_col_const = ir::As<ir::ConstInt>(valid_tuple->elements_[1]);
      view_type_info.v_row_dynamic = valid_row_const == nullptr;
      view_type_info.v_col_dynamic = valid_col_const == nullptr;
      if (valid_row_const) view_type_info.v_row = valid_row_const->value_;
      if (valid_col_const) view_type_info.v_col = valid_col_const->value_;
    }

    const bool empty_slice = ir::tile_view_semantics::HasZeroValidExtent(ir::GetValidShape(slice_type));
    if (empty_slice) {
      // Constant subview valid operands require matching static type dimensions
      // in PTOAS, but a static zero mask has no PTO-ISA valid-shape accessor.
      // Bind a full-window address carrier, then initialize a dynamic reshape
      // below. The carrier is never read or written as data; both descriptors
      // retain the slice offset without allocating another payload buffer.
      valid_codes = GetSizeCodes({pto_shape[0], pto_shape[1]}, codegen);
      has_explicit_valid_shape = true;
      view_type_info.v_row = view_type_info.rows;
      view_type_info.v_col = view_type_info.cols;
      view_type_info.v_row_dynamic = false;
      view_type_info.v_col_dynamic = false;
    }

    INTERNAL_CHECK_SPAN(source_tile_type->memory_space_.has_value(), op->span_)
        << "tile.slice source must carry a memory space for pto.subview result typing";
    std::string view_type = codegen::FormatTileBufTypeString(
        codegen::MemorySpaceToMLIR(*source_tile_type->memory_space_), view_type_info.dtype_str,
        view_type_info.rows, view_type_info.cols, view_type_info.blayout, view_type_info.slayout,
        view_type_info.fractal, view_type_info.pad, view_type_info.compact, view_type_info.v_row,
        view_type_info.v_col, view_type_info.v_row_dynamic, view_type_info.v_col_dynamic);

    std::string view_ssa = codegen.NewNamedTemp("slice_view");
    std::ostringstream oss;
    oss << view_ssa << " = pto.subview " << src << "[" << offset_codes[0] << ", " << offset_codes[1]
        << "] sizes [" << ir::As<ir::ConstInt>(pto_shape[0])->value_ << ", "
        << ir::As<ir::ConstInt>(pto_shape[1])->value_ << "]";
    if (has_explicit_valid_shape) {
      oss << " valid [" << valid_codes[0] << ", " << valid_codes[1] << "]";
    }
    if (!src_type.empty() && !view_type.empty()) {
      oss << " : " << src_type << " -> " << view_type;
    }
    codegen.Emit(oss.str());
    codegen.RegisterTileBufType(view_ssa, view_type, codegen.GetCurrentResultTileType());
    codegen.RegisterTileViewName(view_ssa);

    // Lazy materialization fallback: a few downstream ops (e.g. pto.tcolexpandmul)
    // cannot consume a subview SSA directly because their hardware lowering
    // reads physical tile dims from the operand type. MaterializeSubviewOperandIfNeeded
    // will emit pto.textract on demand into result_target if such a consumer appears.
    codegen::PTOCodegen::SubviewMaterializationInfo mat_info;
    mat_info.source_ssa = src;
    mat_info.source_type = src_type;
    mat_info.row_off_ssa = offset_codes[0];
    mat_info.col_off_ssa = offset_codes[1];
    mat_info.row_offset = offset_tuple->elements_[0];
    mat_info.col_offset = offset_tuple->elements_[1];
    mat_info.materialize_target_ssa = result_target;
    mat_info.materialize_target_type = result_type;
    mat_info.source_memory_space = source_tile_type->memory_space_;
    // Shapes and offset kind the materialization guard needs: the target buffer
    // aliases the source, so the lazy pto.textract may only run when its repack
    // is an identity copy — right destination address (const offset, #1640) and
    // right destination layout (contiguous window, #2010).  source_cols stays 0
    // ("unknown") if the source rank or column count is not statically known,
    // which makes the shape half of the guard stand down rather than reject a
    // shape it cannot reason about.
    auto source_rows_const =
        source_tile_type->shape_.size() == 2 ? ir::As<ir::ConstInt>(source_tile_type->shape_[0]) : nullptr;
    auto source_cols_const =
        source_tile_type->shape_.size() == 2 ? ir::As<ir::ConstInt>(source_tile_type->shape_[1]) : nullptr;
    mat_info.source_rows = source_rows_const ? source_rows_const->value_ : 0;
    mat_info.source_cols = source_cols_const ? source_cols_const->value_ : 0;
    mat_info.view_rows = rows_const->value_;
    mat_info.view_cols = cols_const->value_;
    auto row_offset_const = ir::As<ir::ConstInt>(offset_tuple->elements_[0]);
    auto col_offset_const = ir::As<ir::ConstInt>(offset_tuple->elements_[1]);
    mat_info.const_offset = row_offset_const != nullptr && col_offset_const != nullptr;

    // A subview's address is base + (row * source_cols + col) * storage_bits / 8.
    // Record whether that address is provably 32-byte aligned for every runtime
    // offset. A dynamic row remains safe when the physical row stride is a
    // multiple of 32 bytes; a dynamic column is conservatively unknown.
    int64_t source_base_mod_32 = 0;
    if (const auto* parent = codegen.GetSubviewMaterialization(src)) {
      source_base_mod_32 = parent->byte_offset_mod_32;
    } else if (source_tile_type->memref_.has_value()) {
      auto source_byte_offset = ir::As<ir::ConstInt>((*source_tile_type->memref_)->byte_offset_);
      if (source_byte_offset == nullptr) {
        source_base_mod_32 = -1;
      } else if (source_byte_offset->value_ >= 0) {
        source_base_mod_32 = source_byte_offset->value_ % 32;
      }
    }
    const int64_t storage_bits =
        static_cast<int64_t>(ir::storage_size::GetStorageBitWidth(source_tile_type->dtype_));
    int64_t local_offset_mod_32 = -1;
    if (col_offset_const != nullptr && storage_bits > 0) {
      auto mod_256 = [](int64_t value) {
        const int64_t result = value % 256;
        return result < 0 ? result + 256 : result;
      };
      auto logical_to_byte_mod_32 = [&](int64_t logical_mod_256) {
        const int64_t bit_offset_mod_256 = (mod_256(logical_mod_256) * mod_256(storage_bits)) % 256;
        return bit_offset_mod_256 % 8 == 0 ? bit_offset_mod_256 / 8 : int64_t{-1};
      };
      if (row_offset_const != nullptr) {
        if (mat_info.source_cols > 0 || row_offset_const->value_ == 0) {
          const int64_t linear_mod_256 = (mod_256(row_offset_const->value_) * mod_256(mat_info.source_cols) +
                                          mod_256(col_offset_const->value_)) %
                                         256;
          local_offset_mod_32 = logical_to_byte_mod_32(linear_mod_256);
        }
      } else if (mat_info.source_cols > 0) {
        const int64_t row_stride_bit_mod_256 = (mod_256(mat_info.source_cols) * mod_256(storage_bits)) % 256;
        if (row_stride_bit_mod_256 == 0) {
          local_offset_mod_32 = logical_to_byte_mod_32(mod_256(col_offset_const->value_));
        }
      }
    }
    if (source_base_mod_32 >= 0 && local_offset_mod_32 >= 0) {
      mat_info.byte_offset_mod_32 = (source_base_mod_32 + local_offset_mod_32) % 32;
    }
    codegen.RegisterSubviewMaterialization(view_ssa, mat_info);

    // Bind the result to the subview by default. Its pre-emitted alloc_tile
    // becomes dead unless the empty packed-FP4 path below reuses it.
    codegen.SetCurrentResultBuf(view_ssa);
    if (empty_slice) {
      const auto empty_type = codegen.GetViewTileBufTypeStringFromTileType(slice_type);
      if (slice_type->dtype_.IsPackedFp4()) {
        // Packed FP4 aliases use the result's initialized fixed-address descriptor.
        // A subview may regain its parent's pitch in PTOAS, making a reshape to
        // the window's physical size illegal. Reusing the declaration is safe
        // only when its address and dense row pitch exactly represent the slice.
        const auto memref = ir::GetDefinedMemRef(slice_type);
        const auto address = memref ? ir::As<ir::ConstInt>(memref->byte_offset_) : nullptr;
        CHECK_SPAN(codegen.EmitTileAddr() && address && !codegen.IsParameterBackedTile(slice_type) &&
                       codegen.IsLocallyBoundTileName(src),
                   op->span_)
            << "Empty packed FP4 tile.slice requires a static PYPTO or DSA_RP address; "
               "PTOAS-planned and addressless slices are unsupported. Slice the GM tensor and load "
               "the window instead";
        // A nested view can hide an offset in its inherited MemRef. Require a
        // direct local source rather than treating that MemRef as address proof.
        CHECK_SPAN(mat_info.const_offset && !codegen.IsTileViewName(src) &&
                       slice_type->memory_space_ == ir::MemorySpace::Vec &&
                       view_type_info.blayout == ir::TileLayout::row_major &&
                       view_type_info.slayout == ir::TileLayout::none_box &&
                       (mat_info.view_rows == 1 || mat_info.view_cols == mat_info.source_cols) &&
                       memref->size_ == static_cast<uint64_t>(mat_info.view_rows * mat_info.view_cols),
                   op->span_)
            << "Empty packed FP4 tile.slice requires a contiguous Vec window with a static offset; "
               "dynamic offsets, nested views, and strided/fractal views are unsupported. "
               "Slice the GM tensor and load the window instead";
        INTERNAL_CHECK_SPAN(codegen.GetSSATileBufType(result_target) == empty_type, op->span_)
            << "Internal error: empty FP4 slice must have an initialized address-backed descriptor";
        codegen.SetCurrentResultBuf(result_target);
        codegen.RegisterTileViewName(result_target, view_ssa);
      } else {
        EmitTreshapeViewFromSsa(codegen, view_ssa, view_type, result_target, empty_type, "slice_empty");
      }
      // Lazy consumers must still see the original source and window geometry
      // through the initialized descriptor rather than the full-valid carrier.
      codegen.RegisterSubviewMaterialization(codegen.GetCurrentResultTarget(), mat_info);
    }
    return std::string("");
  });

  reg("tile.tpush_to_aiv_direct", [pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    CHECK_SPAN(pto_target == AscendPtoTarget::kA5 && codegen.IsAICFunction(), op->span_)
        << "Direct tpush_to_aiv requires an explicit A5 AIC function";
    const auto& acc = op->args_[0];
    codegen.RequireFixpipeMoveShape(acc, op->span_);
    const auto& dst = op->args_[1];
    const auto offset = As<ir::MakeTuple>(op->args_[2]);
    auto dst_code = codegen.GetExprAsCode(dst);
    auto acc_code = codegen.GetExprAsCode(acc);
    auto dst_type = codegen.GetExprTypeAnnotation(dst);
    auto acc_type = codegen.GetExprTypeAnnotation(acc);
    const bool single_lane = op->GetKwarg<int>("split", 0) == 0;
    const auto phase = static_cast<ir::STPhase>(op->GetKwarg<int>("st_phase", 0));
    const char* acc_to_vec_mode =
        op->GetKwarg<int>("split", 0) == 2 ? "dual_mode_split_n" : "dual_mode_split_m";
    if (single_lane) {
      const int lane = op->GetKwarg<int>("aiv_subblockid");
      INTERNAL_CHECK_SPAN(lane == 0 || lane == 1, op->span_) << "Invalid direct FixPipe destination lane";
      acc_to_vec_mode = lane == 0 ? "single_mode_vec0" : "single_mode_vec1";
    }
    std::string attrs = std::string("accToVecMode = #pto.acc_to_vec_mode<") + acc_to_vec_mode + ">";
    if (phase != ir::STPhase::kUnspecified) {
      attrs += ", stPhase = #pto<st_phase " + ir::STPhaseToPTOString(phase) + ">";
    }
    if (op->GetKwarg<bool>("pre_relu", false)) attrs += ", reluPreMode = #pto<relu_pre_mode normal_relu>";

    const auto src_offset = op->args_.size() > 3 ? As<ir::MakeTuple>(op->args_[3]) : nullptr;
    const auto scale = ir::GetFixpipeScaleOperand(op);
    const auto constant = ir::GetOptionalDoubleKwarg(op->kwargs_, "pre_quant");
    const auto operand = ir::GetFixpipeScalarOperand(op);
    const bool scalar = constant || operand;
    const auto dst_tile = As<ir::TileType>(dst->GetType());
    const auto acc_tile = As<ir::TileType>(acc->GetType());
    std::string control, control_type;
    if (scale) {
      pto_ops_detail::ValidateVectorFixpipeCodegen(op, scale, codegen);
      control = codegen.GetExprAsCode(scale);
      control_type = codegen.GetExprTypeAnnotation(scale);
    } else if (scalar) {
      control = pto_ops_detail::EmitFixpipeScalarWord(codegen, dst_tile->dtype_, constant, operand);
      control_type = "i64";
    }
    const auto active = ir::tile_view_semantics::GetEffectiveTileView(*acc_tile).valid_shape;
    bool whole = !src_offset;
    for (size_t axis = 0; axis < 2; ++axis) {
      const auto start = As<ir::ConstInt>(offset->elements_[axis]);
      const auto src_extent = As<ir::ConstInt>(active[axis]);
      const auto dst_extent = As<ir::ConstInt>(dst_tile->shape_[axis]);
      const int divisor = op->GetKwarg<int>("split", 0) == static_cast<int>(axis + 1) ? 2 : 1;
      whole &= start && start->value_ == 0 && src_extent && dst_extent &&
               src_extent->value_ / divisor == dst_extent->value_;
    }
    if (whole) {
      // PTO-ISA selects the L0C N-panel pitch from the template's ValidRow.
      // A dynamically typed descriptor would use round_up(live rows, 16)
      // instead of the wider physical pitch of this non-compact accumulator.
      if (!ir::AreExprsEqual(active[0], acc_tile->shape_[0]) &&
          ir::tile_view_semantics::GetEffectiveTileView(*acc_tile).compact != ir::CompactMode::normal) {
        const auto window = EmitStaticValidTileView(codegen, acc, "peer_acc_window");
        acc_code = window.ssa;
        acc_type = window.type;
      }
      if (scalar) {
        // PTOAS 0.79's optional fp and scalar operands have identical delimiters.
        // Its custom parser treats a lone scalar as fp. Spell the two segments explicitly.
        codegen.Emit("\"pto.tmov\"(" + acc_code + ", " + dst_code + ", " + control +
                     ") <{operandSegmentSizes = array<i32: 1, 1, 0, 1>, " + attrs + "}> : (" + acc_type +
                     ", " + dst_type + ", i64) -> ()");
      } else {
        const std::string fp = scale ? ", " + control + " : " + control_type : "";
        codegen.Emit("pto.tmov ins(" + acc_code + " : " + acc_type + fp + ") outs(" + dst_code + " : " +
                     dst_type + ") {" + attrs + "}");
      }
    } else {
      // Cast to index without clamping the caller's explicitly addressed window.
      const auto index_code = [&](const ExprPtr& expr) {
        if (auto value = As<ir::ConstInt>(expr)) {
          return codegen.GetOrEmitConstant(value->value_, DataType::INDEX);
        }
        return codegen.EmitCastToIndex(expr, codegen.GetExprAsCode(expr));
      };
      const auto window = src_offset ? src_offset : offset;
      std::string inputs =
          acc_code + ", " + index_code(window->elements_[0]) + ", " + index_code(window->elements_[1]);
      std::string types = acc_type + ", index, index";
      if (scale) {
        types += " fp " + control + " : " + control_type;
      } else if (scalar && src_offset) {
        inputs += ", " + control;
        types += ", i64";
      } else if (scalar) {
        types += " pre_quant " + control + " : i64";
      }
      const std::string instruction = src_offset ? "pto.textract" : "pto.tinsert";
      codegen.Emit(instruction + " ins(" + inputs + " : " + types + ") outs(" + dst_code + " : " + dst_type +
                   ") {" + attrs + "}");
    }
    return std::string("");
  });

  reg("tile.mark_remote_written", [pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    CHECK_SPAN(pto_target == AscendPtoTarget::kA5 && codegen.IsAIVFunction(), op->span_)
        << "tile.mark_remote_written requires an explicit A5 AIV function";
    // The peer write has already happened; this is an IR memory effect only.
    return std::string("");
  });

  // tile.move → pto.tmov.
  //
  // tile.move is registered not_inplace_safe(), so the PyPTO and DSA-RP
  // planners must assign distinct source and destination addresses. Validate
  // that invariant here as well: explicit MemRef bindings and hand-built IR can
  // bypass planner-created no-alias constraints, and TMOV does not support an
  // in-place same-address instruction.
  if (ShouldRegister(exclude_ops, "tile.move")) {
    backend.RegisterOp("tile.move")
        .f_check_support([&backend](const CallPtr& call) -> OpSupportResult {
          if (ir::GetFixpipeScaleOperand(call) && backend.GetMemSize(ir::MemorySpace::Scaling) == 0) {
            return {OpSupportStatus::Unsupported,
                    "tile.move with a FIXPIPE scale tile requires Scaling memory"};
          }
          if (call->args_.empty() || !call->args_[0]) {
            return {OpSupportStatus::Unknown, "tile.move requires source and result tile types"};
          }
          const auto src = As<ir::TileType>(call->args_[0]->GetType());
          const auto dst = As<ir::TileType>(call->GetType());
          if (!src || !dst) {
            return {OpSupportStatus::Unknown, "tile.move requires source and result tile types"};
          }
          if (!src->GetMemorySpace() || !dst->GetMemorySpace()) {
            return {OpSupportStatus::Unknown, "tile.move requires resolved tile memory spaces"};
          }
          if (src->GetMemorySpace() == ir::MemorySpace::Mat &&
              dst->GetMemorySpace() == ir::MemorySpace::Bias &&
              !backend.RequireExtension<AscendL0Spec>().SupportsMatToBiasMove(src->dtype_, dst->dtype_)) {
            return {OpSupportStatus::Unsupported, "cannot move a " + src->dtype_.ToString() +
                                                      " Mat bias into a " + dst->dtype_.ToString() +
                                                      " Bias tile"};
          }
          if (ir::HasFixpipeScale(call) && src->GetMemorySpace() == ir::MemorySpace::Acc &&
              dst->GetMemorySpace() == ir::MemorySpace::Mat) {
            return CheckMatScaleSupport(backend, call, src, dst);
          }
          return {OpSupportStatus::Supported, ""};
        })
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
          auto& codegen = AsPto(codegen_base);
          const auto scale = ir::GetFixpipeScaleOperand(op);
          const auto scalar = ir::GetFixpipeScalarOperand(op);
          const auto constant = ir::GetOptionalDoubleKwarg(op->kwargs_, "pre_quant");
          const auto phase = static_cast<ir::STPhase>(op->GetKwarg<int>("st_phase", 0));
          const bool relu = op->GetKwarg<bool>("pre_relu", false);
          const auto dst = codegen.GetCurrentResultTileType();
          const auto& src = op->args_[0];
          if (scale || scalar || constant || relu || phase != ir::STPhase::kUnspecified ||
              op->HasKwarg("dtype")) {
            const auto& entry = ir::OpRegistry::GetInstance().GetEntry(op->op_->name_);
            const auto expected = scale ? pto_ops_detail::ValidateVectorFixpipeCodegen(op, scale, codegen)
                                        : entry.GetDeduceType()(op->args_, op->kwargs_);
            const auto acc = As<ir::TileType>(src->GetType());
            codegen.RequireFixpipeMoveShape(src, op->span_);
            CHECK_SPAN(dst && ir::structural_equal(ir::CloneTypeWithoutMemRef(dst), expected), op->span_)
                << "tile.move with FIXPIPE requires the deduced Mat destination";
            const auto& fixpipe = codegen.GetBackend().RequireExtension<AscendFixpipeSpec>();
            const auto view = ir::tile_view_semantics::GetEffectiveTileView(*dst);
            CHECK_SPAN(view.slayout != ir::TileLayout::none_box || fixpipe.unboxed_layout, op->span_)
                << "tile.move unboxed Acc-to-Mat writeback requires target support for ND/DN";
            std::string attrs;
            auto add_attr = [&](const std::string& attr) {
              if (!attrs.empty()) attrs += ", ";
              attrs += attr;
            };
            if (phase != ir::STPhase::kUnspecified) {
              add_attr("stPhase = #pto<st_phase " + ir::STPhaseToPTOString(phase) + ">");
            }
            if (relu) add_attr("reluPreMode = #pto<relu_pre_mode normal_relu>");
            if (scalar || constant) {
              CHECK_SPAN(fixpipe.SupportsFixpipePreQuant(acc->dtype_, dst->dtype_, FixpipeDest::kMat,
                                                         ir::HasPackedFixpipeControl(op)),
                         op->span_)
                  << "tile.move has no scalar FIXPIPE mode for " << acc->dtype_.ToString() << " -> "
                  << dst->dtype_.ToString() << " on "
                  << codegen.GetBackend().RequireExtension<AscendTargetSpec>().toolchain.pto_target_arch;
              const auto word = pto_ops_detail::EmitFixpipeScalarWord(codegen, dst->dtype_, constant, scalar);
              // The custom assembly parses a third operand as a tile; select the scalar segment explicitly.
              add_attr("operandSegmentSizes = array<i32: 1, 1, 0, 1>");
              codegen.Emit("\"pto.tmov\"(" + codegen.GetExprAsCode(src) + ", " +
                           codegen.GetCurrentResultTarget() + ", " + word + ") <{" + attrs + "}> : (" +
                           codegen.GetExprTypeAnnotation(src) + ", " +
                           codegen.GetCurrentResultTileBufTypeString() + ", i64) -> ()");
            } else {
              CHECK_SPAN(scale || fixpipe.SupportsUnscaledMatWriteback(
                                      acc->dtype_, dst->dtype_, relu || phase != ir::STPhase::kUnspecified),
                         op->span_)
                  << "tile.move has no native unscaled Acc-to-Mat conversion on this target";
              std::string ins = codegen.GetExprAsCode(src) + " : " + codegen.GetExprTypeAnnotation(src);
              if (scale) {
                ins += ", " + codegen.GetExprAsCode(scale) + " : " + codegen.GetExprTypeAnnotation(scale);
              }
              codegen.Emit("pto.tmov ins(" + ins + ") outs(" + codegen.GetCurrentResultTarget() + " : " +
                           codegen.GetCurrentResultTileBufTypeString() + ")" +
                           (attrs.empty() ? "" : " {" + attrs + "}"));
            }
            return std::string("");
          }
          if (dst && dst->memory_space_ == ir::MemorySpace::Scaling) {
            pto_ops_detail::ValidateFixpipeBuffer(op, dst, codegen);
          }

          // Under memory_planner=PtoAS there is no baked address (AllocateMemoryAddr
          // and the reuse-packer's not_inplace_safe gate are both skipped). A
          // redundant loop-carry write-back that YieldFixupMutator inserts collapses
          // onto a single tile_buf handle, and PTO codegen re-points the producer at
          // the phi handle (#1956/#1985). Elide only that exact case — src and dst
          // denote one handle — so we never emit an illegal same-handle pto.tmov.
          if (!codegen.EmitTileAddr()) {
            std::string src_ssa = codegen.GetExprAsCode(op->args_[0]);
            if (!src_ssa.empty() && src_ssa == codegen.GetCurrentResultTarget()) {
              return std::string("");  // no-op: one handle, the op already wrote in place
            }
            codegen.Emit("pto.tmov " + GenerateInsOutsClause(op, codegen));
            return std::string("");
          }

          const auto src_var = AsVarLike(op->args_[0]);
          const auto dst_var = codegen.GetCurrentResultVar();
          if (src_var && dst_var) {
            const auto src_tile = As<ir::TileType>(src_var->GetType());
            const auto dst_tile = As<ir::TileType>(dst_var->GetType());
            if (src_tile && dst_tile && src_tile->memref_.has_value() && dst_tile->memref_.has_value()) {
              const auto src_space = src_tile->GetMemorySpace();
              const auto dst_space = dst_tile->GetMemorySpace();
              if (src_space.has_value() && dst_space.has_value() && *src_space == *dst_space) {
                const ir::MemRefPtr& src_memref = *src_tile->memref_;
                const ir::MemRefPtr& dst_memref = *dst_tile->memref_;
                if (src_memref && dst_memref && src_memref->byte_offset_ && dst_memref->byte_offset_ &&
                    ir::AreExprsEqual(src_memref->byte_offset_, dst_memref->byte_offset_)) {
                  const auto const_offset = As<ir::ConstInt>(src_memref->byte_offset_);
                  const std::string address = const_offset
                                                  ? "byte offset " + std::to_string(const_offset->value_)
                                                  : "the same symbolic byte offset";
                  CHECK_SPAN(false, op->span_)
                      << "tile.move requires distinct source and destination addresses in "
                      << ir::MemorySpaceToString(*src_space) << ", but both resolve to " << address;
                }
              }
            }
          }

          codegen.Emit("pto.tmov " + GenerateInsOutsClause(op, codegen));
          return std::string("");
        });
  }

  if (ShouldRegister(exclude_ops, "tile.assemble")) {
    backend.RegisterOp("tile.assemble")
        .f_check_support([&backend](const CallPtr& call) { return CheckAssembleSupport(backend, call); })
        .f_codegen([pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeTileAssembleCodegenPTO(pto_target, op, codegen);
        });
  }

  reg("tile.tquant_mx_raw", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTQuantMxCodegenPTO(op, codegen);
  });

  reg("tile.tmov_x2zz", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTMovX2ZzCodegenPTO(op, codegen);
  });

  if (ShouldRegister(exclude_ops, "tile.gather_row")) {
    backend.RegisterOp("tile.gather_row")
        .f_check_support([&backend](const CallPtr& call) {
          auto cache = CheckAscendCachePolicySupport(
              backend, static_cast<ir::CachePolicy>(call->GetKwarg<int>("cache", 0)), false);
          if (cache.status != OpSupportStatus::Supported) return cache;
          return call->args_.size() > 1 && call->args_[1]
                     ? backend.CheckTypeSupport(call->args_[1]->GetType(), true)
                     : OpSupportResult{OpSupportStatus::Unknown, "missing gather source"};
        })
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeGatherRowCodegenPTO(op, codegen);
        });
  }

  auto emit_extract = [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    const auto channel_scale = ir::GetFixpipeScaleOperand(op);
    const auto runtime_scale = ir::GetFixpipeScalarOperand(op);
    INTERNAL_CHECK_SPAN(op->args_.size() == 4 || channel_scale || runtime_scale, op->span_)
        << op->op_->name_ << " requires four arguments and an optional scale tile";

    const bool explicit_destination = ir::IsOp(op, "tile.extract_into");
    const size_t source_index = explicit_destination ? 1 : 0;
    std::string src = codegen.GetExprAsCode(op->args_[source_index]);
    std::string src_type = codegen.GetExprTypeAnnotation(op->args_[source_index]);
    const auto offsets = GetSizeCodes({op->args_[source_index + 1], op->args_[source_index + 2]}, codegen);

    std::string result_target = codegen.GetCurrentResultTarget();
    std::string result_type = codegen.GetCurrentResultTileBufTypeStringFromTileType();

    auto existing_type = codegen.GetSSATileBufType(result_target);
    if (explicit_destination) {
      const auto dst_tile = ir::As<ir::TileType>(op->args_[0]->GetType());
      INTERNAL_CHECK_SPAN(dst_tile, op->span_) << "tile.extract_into destination must be a TileType";
      if (dst_tile->memory_space_ == ir::MemorySpace::Left ||
          dst_tile->memory_space_ == ir::MemorySpace::Right) {
        // A subview's actual PTO descriptor can differ from the planned
        // result type (notably dynamic validity). Use the existing handle,
        // never an independently allocated descriptor for the SSA result.
        result_target = codegen.GetExprAsCode(op->args_[0]);
        result_type = codegen.GetExprTypeAnnotation(op->args_[0]);
        codegen.SetCurrentResultBuf(result_target);
        // Native TEXTRACT has no destination pitch argument. A boxed Left window
        // must span its parent's row extent and a Right window its column extent;
        // otherwise the compact write would clobber neighboring slot data.
        for (const auto* window = codegen.FindSubviewAncestor(result_target); window;
             window = codegen.FindSubviewAncestor(window->source_ssa)) {
          const bool dense = dst_tile->memory_space_ == ir::MemorySpace::Left
                                 ? window->view_rows == window->source_rows
                                 : window->view_cols == window->source_cols;
          CHECK_SPAN(dense, op->span_)
              << "tile.extract_into destination must be a dense L0 slot: Left must span all parent "
                 "rows, Right must span all parent columns";
        }
      } else {
        // Preserve the compiler-bound MX scale handle and its exact type.
        INTERNAL_CHECK_SPAN(
            result_target == codegen.GetExprAsCode(op->args_[0]) && existing_type == result_type, op->span_)
            << "tile.extract_into must write the bound scale destination handle";
      }
    } else if (!result_type.empty() && existing_type != result_type) {
      result_target = codegen.AllocNewTileBuf(result_type, "extract_buf");
      codegen.SetCurrentResultBuf(result_target);
    }
    if (!result_type.empty() && !explicit_destination) {
      codegen.RegisterTileBufType(result_target, result_type, codegen.GetCurrentResultTileType());
    }

    const auto scale = ir::GetOptionalDoubleKwarg(op->kwargs_, "pre_quant");
    const bool relu = op->GetKwarg<bool>("pre_relu", false);
    const auto result_tile = codegen.GetCurrentResultTileType();
    const auto source_tile = ir::As<ir::TileType>(op->args_[source_index]->GetType());
    if (scale || runtime_scale || channel_scale || relu ||
        (result_tile && source_tile && result_tile->dtype_ != source_tile->dtype_)) {
      CHECK_SPAN(source_tile && source_tile->memory_space_ == ir::MemorySpace::Acc && result_tile &&
                     result_tile->memory_space_ == ir::MemorySpace::Mat,
                 op->span_)
          << "tile.extract FIXPIPE requires an Acc source and Mat destination";
    }
    std::ostringstream oss;
    oss << "pto.textract ins(" << src << ", " << offsets[0] << ", " << offsets[1];
    if (scale || runtime_scale) {
      CHECK_SPAN(codegen.GetBackend().RequireExtension<AscendFixpipeSpec>().SupportsFixpipePreQuant(
                     source_tile->dtype_, result_tile->dtype_, FixpipeDest::kExtractMat,
                     ir::HasPackedFixpipeControl(op)),
                 op->span_)
          << "tile.extract pre_quant does not support " << source_tile->dtype_.ToString() << " -> "
          << result_tile->dtype_.ToString() << " on this backend";
      oss << ", "
          << pto_ops_detail::EmitFixpipeScalarWord(codegen, result_tile->dtype_, scale, runtime_scale);
    }
    if (!src_type.empty()) {
      oss << " : " << src_type << ", index, index";
      if (scale || runtime_scale) oss << ", i64";
    }
    if (channel_scale) {
      const auto expected = pto_ops_detail::ValidateVectorFixpipeCodegen(op, channel_scale, codegen);
      CHECK_SPAN(result_tile && ir::structural_equal(ir::CloneTypeWithoutMemRef(result_tile), expected),
                 op->span_)
          << "tile.extract per-column scale requires a supported NZ Mat destination";
      oss << " fp " << codegen.GetExprAsCode(channel_scale) << " : "
          << codegen.GetExprTypeAnnotation(channel_scale);
    }
    oss << ") outs(" << result_target;
    if (!result_type.empty()) {
      oss << " : " << result_type;
    }
    oss << ")";
    if (relu) oss << " {reluPreMode = #pto<relu_pre_mode normal_relu>}";
    codegen.Emit(oss.str());
    return std::string("");
  };
  if (ShouldRegister(exclude_ops, "tile.extract")) {
    backend.RegisterOp("tile.extract")
        .f_codegen(emit_extract)
        .f_check_support([&backend](const ir::CallPtr& call) { return CheckExtractSupport(backend, call); });
  }
  reg("tile.extract_into", emit_extract);

  reg("tile.reshape", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_)
        << "Operation:[tile.reshape] requires 2 arguments (tile, shape), but got " << op->args_.size();
    std::string result_target = codegen.GetCurrentResultTarget();

    // Derive the result type from the result var's TileType so a MemRef-less
    // result (a zero-copy view over a tpop slot) still gets a type — the shared
    // helper only returns one for alloc-backed results. Also note whether the
    // result is alloc-backed: the reshape is a PTO-level no-op only then (the
    // per-var alloc model pre-declared it with the reshaped type at a shared
    // addr); a MemRef-less result has no alloc, so it must emit pto.treshape.
    std::string result_type;
    // Positive constant validity is encoded statically. Dynamic/empty validity
    // requires explicit descriptor initialization on a locally allocated source.
    std::string view_type;
    bool result_has_memref = false;
    bool parameter_backed = false;
    if (auto result_var = codegen.GetCurrentResultVar()) {
      if (auto result_tile = ir::As<ir::TileType>(result_var->GetType())) {
        result_type = codegen.GetTileBufTypeStringFromTileType(result_tile);
        view_type = codegen.GetViewTileBufTypeStringFromTileType(result_tile);
        result_has_memref = result_tile->memref_.has_value();
        parameter_backed = codegen.IsParameterBackedTile(result_tile);
      }
    }
    // The no-op check compares against the pre-declared alloc_tile, whose type is
    // always the dynamic-valid form — so it must use `result_type`, not `view_type`.
    const std::string src_ssa = codegen.GetExprAsCode(op->args_[0]);
    if (TryReuseViewTarget(codegen, src_ssa, result_target, result_type, result_has_memref,
                           parameter_backed)) {
      return std::string("");
    }

    // Fallback: emit pto.treshape reading the actual source SSA, including if-phi results.
    EmitTreshapeViewFromSsa(codegen, src_ssa, GetViewSourceType(codegen, op->args_[0]), result_target,
                            view_type, "reshape_buf");
    return std::string("");
  });

  reg("tile.reinterpret_view", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    INTERNAL_CHECK_SPAN(op->args_.size() == 1 || op->args_.size() == 2, op->span_)
        << "Internal error: tile.reinterpret_view requires 1 or 2 arguments (data[, shape]), but got "
        << op->args_.size();
    auto& codegen = AsPto(codegen_base);
    const std::string result_target = codegen.GetCurrentResultTarget();

    auto source_tile = ir::As<ir::TileType>(op->args_[0]->GetType());
    auto result_var = codegen.GetCurrentResultVar();
    auto result_tile = result_var ? ir::As<ir::TileType>(result_var->GetType()) : nullptr;
    INTERNAL_CHECK_SPAN(source_tile && result_tile, op->span_)
        << "Internal error: tile.reinterpret_view requires TileType source and result";

    const bool fp4_alias = source_tile->dtype_.IsPackedFp4() || result_tile->dtype_.IsPackedFp4();
    const std::string result_type = codegen.GetTileBufTypeStringFromTileType(result_tile);
    const bool result_has_memref = result_tile->memref_.has_value();
    const std::string existing_type = codegen.GetSSATileBufType(result_target);

    if (fp4_alias) {
      CHECK_SPAN(source_tile->memref_.has_value() && result_has_memref &&
                     (!codegen.EmitTileAddr() || (!existing_type.empty() && existing_type == result_type)),
                 op->span_)
          << "FP4E2M1X2 UB alias requires a planned tile; MemRef-less inputs such as "
             "tile.tpop_from_aic are unsupported. Load a dense byte-carrier tile from GM before aliasing";

      // Slice types omit the parent pitch. InitMemRef retains the touched byte
      // envelope, including inter-row gaps, through aliases and reshapes. Only
      // a tight carrier span can be relabeled in either direction without losing pitch.
      const auto rows = ir::As<ir::ConstInt>(source_tile->shape_[0]);
      const auto cols = ir::As<ir::ConstInt>(source_tile->shape_[1]);
      const uint64_t span_bytes = (*source_tile->memref_)->size_;
      CHECK_SPAN(
          rows && cols && rows->value_ > 0 && cols->value_ > 0 &&
              span_bytes / static_cast<uint64_t>(rows->value_) == static_cast<uint64_t>(cols->value_) &&
              span_bytes % static_cast<uint64_t>(rows->value_) == 0,
          op->span_)
          << "FP4E2M1X2 UB alias requires a contiguous byte-carrier tile with a tight byte span; "
             "noncontiguous UB slices are unsupported. Slice the GM tensor and load the window instead";
      if (const auto* window = codegen.GetSubviewMaterialization(codegen.GetExprAsCode(op->args_[0]))) {
        CHECK_SPAN(
            window->const_offset && (window->view_rows == 1 ||
                                     (window->source_cols > 0 && window->view_cols == window->source_cols)),
            op->span_)
            << "FP4E2M1X2 UB alias requires a contiguous byte-carrier tile with a static UB offset; "
               "slice the GM tensor and load the window instead";
      }
    }

    // With baked addresses, the result's own alloc_tile at the inherited
    // address is already the typed alias. PTOAS-planner mode shares one handle,
    // so it must materialize a typed SSA view below.
    if (codegen.EmitTileAddr() && result_has_memref && !existing_type.empty() &&
        existing_type == result_type) {
      // This is a typed view even though the inherited address avoids emitting
      // treshape. Keep the same provenance as the SSA-view fallback below.
      const auto source = codegen.GetExprAsCode(op->args_[0]);
      if (source != result_target) codegen.RegisterTileViewName(result_target, source);
      return std::string("");
    }

    // PTOAS treshape is the byte-preserving dtype/shape reinterpret primitive.
    // Use it even when the shape is unchanged: pto.bitcast does not preserve the
    // source tile payload on current A2/A3 runtimes.
    const std::string view_type = codegen.GetViewTileBufTypeStringFromTileType(result_tile);
    EmitTreshapeView(codegen, op->args_[0], result_target, view_type, "reinterpret_view_buf");
    return std::string("");
  });

  reg("tile.transpose_view", [pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    // Zero-copy fractal-layout reinterpretation (NZ<->ZN).
    //  - The result var owns a pre-declared pto.alloc_tile already carrying the
    //    transposed (ZN) type, aliased to the source buffer's address through the
    //    shared MemRef (the #1776 case, PyPTO planner). The two alloc_tile decls
    //    at the same addr ARE the whole mechanism — emit nothing.
    //  - Otherwise there is no declaration carrying the transposed type, so
    //    reinterpret the source in place with pto.treshape reading its SSA (a
    //    metadata-only op — no data movement), exactly like tile.reshape. This
    //    covers both a MemRef-less result (a view over a cross-core tpop slot,
    //    which owns no buffer) and the PTOAS planner, where addr-less aliased
    //    vars collapse onto ONE tile_buf handle: the second alloc_tile that
    //    would have carried the transposed layout is never emitted.
    INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_)
        << "Operation:[tile.transpose_view] requires 1 argument (tile), but got " << op->args_.size();
    auto& codegen = AsPto(codegen_base);
    std::string result_target = codegen.GetCurrentResultTarget();

    std::string result_type;
    std::string view_type;  // static valid dims — see tile.reshape above
    bool result_has_memref = false;
    bool parameter_backed = false;
    const auto result_tile = codegen.GetCurrentResultTileType();
    if (result_tile) {
      result_type = codegen.GetTileBufTypeStringFromTileType(result_tile);
      view_type = codegen.GetViewTileBufTypeStringFromTileType(result_tile);
      result_has_memref = result_tile->memref_.has_value();
      parameter_backed = codegen.IsParameterBackedTile(result_tile);
    }
    // A `pto.subview` source is a *strided window*, and a strided window has no
    // transposed form on A2/A3 -- so neither path below can express it. A Mat
    // window is readable only by `pto.textract`: `pto.tmov` refuses a mat-source
    // view ("expects mat-source tmov to use matching src/dst shapes") and
    // `pto.treshape` refuses it at every destination size ("expects src and dst
    // to have the same total byte size").
    //
    // The no-op branch is the dangerous one. A dynamic slice offset cannot fold
    // into a constant `pto.alloc_tile addr` (see AllocateMemoryAddr), and the
    // parent's row pitch is absent from the alloc's type as well, so the result's
    // own alloc_tile sits at the *parent's base with the window's extent*.
    // Emitting nothing therefore aliases the wrong bytes silently -- on every
    // iteration, not only the ones with a non-zero offset. Reject here instead;
    // a diagnostic is all PyPTO can offer until ptoas grows a transposing
    // Mat-window read.
    //
    // Provenance, not the rendered type, is the question: only `tile.slice`
    // registers a subview materialization, so a transpose of a whole Mat load
    // (the zero-copy #1776 case this op exists for) never reaches here.
    std::string src_ssa = codegen.GetExprAsCode(op->args_[0]);
    std::string src_type = GetViewSourceType(codegen, op->args_[0]);
    if (const auto* window = codegen.GetSubviewMaterialization(src_ssa)) {
      // An *identity* window -- full extent at a zero constant offset -- is the
      // one subview that loses nothing: it names exactly its source's bytes, with
      // the source's own pitch. `FlattenTileNdTo2D` emits one per page for a
      // leading-dim-1 batch, so this is ordinary input, not a degenerate case.
      // Fold it back to the parent and carry on; the guard below then only sees
      // windows that really do drop an offset or a stride.
      //
      // Folding (rather than merely exempting) also fixes the PTOAS planner,
      // where no address is baked and the fallback would otherwise emit
      // `pto.treshape` against the subview SSA -- rejected however identity the
      // window is. Reading the parent makes it a dense source, which is accepted.
      // A 0 extent means "not statically known" and fails the test, as it must.
      auto is_zero = [](const ir::ExprPtr& e) {
        auto c = ir::As<ir::ConstInt>(e);
        return c != nullptr && c->value_ == 0;
      };
      const bool identity_window = window->const_offset && is_zero(window->row_offset) &&
                                   is_zero(window->col_offset) && window->source_rows > 0 &&
                                   window->source_cols > 0 && window->view_rows == window->source_rows &&
                                   window->view_cols == window->source_cols;
      CHECK_SPAN(identity_window, op->span_)
          << "a transposed matmul operand (a_trans / b_trans) cannot be taken from a slice of an "
             "on-chip Mat tile: the transpose is a zero-copy relabel of a whole buffer, and a slice "
             "is a strided window, so the parent's row stride and the slice offset have nowhere to "
             "go. Slice the GM tensor instead and load each window on its own -- pl.matmul(..., "
             "b_trans=True) on a tile loaded directly from GM is still lowered zero-copy -- or "
             "pre-transpose the data in GM and drop the flag";
      src_ssa = window->source_ssa;
      src_type = window->source_type;
    }

    // A matching declaration is sufficient only at a fixed inherited address
    // or when it is the actual source handle. Mirrors tile.reshape's no-op check.
    if (TryReuseViewTarget(codegen, src_ssa, result_target, result_type, result_has_memref,
                           parameter_backed)) {
      return std::string("");
    }

    const auto src_tile = ir::As<ir::TileType>(op->args_[0]->GetType());
    const auto is_vec_scale = [](const ir::TileTypePtr& tile) {
      return tile && tile->GetMemorySpace() == ir::MemorySpace::Vec &&
             ir::tile_view_semantics::IsMxScaleView(*tile);
    };
    // PTOAS v0.80 accepts a direct Vec E8M0 reshape with positive static valid
    // extents. Empty extents also use dynamic descriptors in PTO-ISA. Keep the
    // byte-view path for descriptors that need their validity set at runtime.
    if (pto_target == AscendPtoTarget::kA5 && is_vec_scale(src_tile) && is_vec_scale(result_tile) &&
        view_type.find('?') != std::string::npos) {
      for (const auto& scale : {src_tile, result_tile}) {
        auto bytes = std::make_shared<ir::TileType>(scale->shape_, DataType::UINT8, scale->memref_,
                                                    scale->tile_view_, scale->memory_space_);
        src_ssa = codegen.EnsureTileView(src_ssa, src_type, bytes, "mx_scale_bytes");
        src_type = codegen.GetSSATileBufType(src_ssa);
      }
    }
    EmitTreshapeViewFromSsa(codegen, src_ssa, src_type, result_target, view_type, "transpose_view_buf");
    return std::string("");
  });

  reg("tile.set_validshape", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
        << "tile.set_validshape requires 3 arguments (tile, valid_rows, valid_cols), but got "
        << op->args_.size();

    auto tile_type = ir::As<ir::TileType>(op->args_[0]->GetType());
    INTERNAL_CHECK_SPAN(tile_type, op->span_)
        << "Internal error: tile.set_validshape input must be a TileType";
    std::string tile_buf = codegen.GetExprAsCode(op->args_[0]);
    std::string tile_buf_type = codegen.GetExprTypeAnnotation(op->args_[0]);
    if (tile_buf.empty()) {
      tile_buf = codegen.GetCurrentResultTarget();
    }
    if (tile_buf_type.empty()) {
      tile_buf_type = codegen.GetCurrentResultTileBufTypeStringFromTileType();
    }

    // `pto.set_validshape` mutates runtime validity. Most views — the
    // `pto.subview` a tile.slice lowers to, or a static-valid `pto.treshape` —
    // cannot support that: they carry their valid extent in their own type, so
    // ptoas rejects the runtime op against one ("expects source tile_buf to have
    // dynamic validShape (?, ?)" / "requires a locally bound tile source"). Every
    // other handle takes the runtime op unchanged. A fillpad destination rooted
    // in a local allocation is an explicit exception: its dynamic-valid reshape
    // is initialized at creation, and all holders share the same mutable handle.
    //
    // Ask whether the operand IS a view, tracked where each view is emitted.
    // The rendered valid dims cannot answer it in either direction: a tile.slice
    // given a runtime `valid_shape` renders `v_row=?, v_col=?` just as an
    // alloc-backed handle does.
    //
    // Reject rather than re-view. A narrowing could be re-expressed as another
    // `pto.treshape`, but only for a compile-time constant extent, and it would
    // give this one operation two different aliasing semantics: mutating the
    // shared handle for an alloc (every holder observes the narrowing) versus
    // binding a fresh view for a slice (only later uses do). Diverging on operand
    // provenance is exactly the trap that silently shifted DeepSeek-V4-Flash
    // decode_csa numerics while this path was being developed. A view's extent is
    // already first-class at the slice, so point there instead.
    CHECK_SPAN(!codegen.IsTileViewName(tile_buf) || codegen.IsMutableTileName(tile_buf), op->span_)
        << "pl.set_validshape cannot narrow a tile view (a slice or reshape result): a view carries "
           "its valid extent in its type, not in the runtime operands this lowers to. Narrow at the "
           "slice itself -- pl.tile.slice(tile, shape, offset, valid_shape=[...]), which also accepts "
           "runtime extents -- or call pl.set_validshape on the source tile before taking the view";

    auto emit_index_arg = [&](const ir::ExprPtr& arg) -> std::string {
      if (auto var = ir::AsVarLike(arg)) {
        std::string mlir_name = codegen.GetVarName(var);
        return codegen.EmitCastToIndex(var, mlir_name);
      }
      if (auto c = ir::As<ir::ConstInt>(arg)) {
        return codegen.GetOrEmitConstant(c->value_, DataType::INDEX);
      }
      std::string ssa = codegen.GetExprAsCode(arg);
      if (auto st = ir::As<ir::ScalarType>(arg->GetType())) {
        if (st->dtype_ != DataType::INDEX) {
          std::string src_type = codegen.GetTypeString(st->dtype_);
          std::string idx = codegen.NewTemp();
          codegen.Emit(idx + " = arith.index_cast " + ssa + " : " + src_type + " to index");
          return idx;
        }
      }
      return ssa;
    };

    const auto valid_dims = codegen::GetPtoTileCoordinates(*tile_type, {op->args_[1], op->args_[2]});
    std::string vr = emit_index_arg(valid_dims[0]);
    std::string vc = emit_index_arg(valid_dims[1]);

    codegen.RegisterTileBufType(tile_buf, tile_buf_type);
    codegen.SetCurrentResultBuf(tile_buf);
    // Every alias observes this descriptor mutation. Record it by emitted SSA
    // in IR coordinates, consistent with allocation-time validity. Packed FP4
    // expands its carrier axis only when the live descriptor is emitted.
    codegen.RecordTileValidShapeUpdate(tile_buf, op->args_[1], op->args_[2]);
    codegen.Emit("pto.set_validshape " + tile_buf + ", " + vr + ", " + vc + " : " + tile_buf_type);
    return std::string("");
  });
}
}  // namespace backend
}  // namespace pypto
