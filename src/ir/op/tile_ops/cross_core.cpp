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
#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/any_cast.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/phase.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {

namespace {

TypePtr DeduceUnknownType(const std::vector<ExprPtr>& args,
                          const std::vector<std::pair<std::string, std::any>>& kwargs) {
  return GetUnknownType();
}

// Lane is a scalar SSA operand, not a compile-time pipe attribute. The pop's
// entry type may still be supplied by an annotation; codegen validates it once
// memory inference has resolved the final Vec Tile entry.
TypePtr DeduceAivTransferType(const std::vector<ExprPtr>& args,
                              const std::vector<std::pair<std::string, std::any>>& kwargs, bool push) {
  const size_t base_args = push ? 1 : 0;
  CHECK(args.size() == base_args || args.size() == base_args + 1)
      << "AIV transfer expects " << base_args << " operands plus optional aiv_subblockid";
  if (args.size() == base_args) return GetUnknownType();
  const auto& lane = args.back();
  auto scalar = As<ScalarType>(lane->GetType());
  CHECK_SPAN(scalar && scalar->dtype_ == DataType::INT64, lane->span_)
      << "aiv_subblockid requires an INT64 scalar; explicitly cast other scalar dtypes";
  if (auto value = As<ConstInt>(lane)) {
    CHECK_SPAN(value->value_ == 0 || value->value_ == 1, lane->span_)
        << "aiv_subblockid must be 0 or 1, got " << value->value_;
  }
  const int split = GetKwargOr<int>(kwargs, "split", 0);
  CHECK_SPAN(split >= 1 && split <= 4, lane->span_) << "aiv_subblockid requires split=1, 2, 3, or 4";
  if (push) {
    auto tile = As<TileType>(args.front()->GetType());
    CHECK_SPAN(tile && (!tile->memory_space_ || tile->GetMemorySpace() == MemorySpace::Vec),
               args.front()->span_)
        << "aiv_subblockid requires an AIV-side Vec Tile entry; GlobalTensor is unsupported";
  }
  return GetUnknownType();
}

// Read the required "split" int attr shared by the split-axis reshape ops
// (0 = NONE/no split axis, 1 = UP_DOWN/axis0, 2 = LEFT_RIGHT/axis1).
//
// These two ops carry the AUTHORED MODE, not the pto-isa split code: the odd
// codes (kSplitUpDownOdd / kSplitLeftRightOdd, see include/pypto/ir/stmt.h)
// describe how the two lanes' RUNTIME extents relate, which is a property of
// the transport rather than of the author's choice of axis. ExpandMixedKernel
// derives the code from this mode plus the boundary tile's extents when it
// mints the tpush / tpop pair (split_axis::ShardSplitCode).
//
// 0 is the task-parallel (``mode=pl.SplitMode.NONE``) region: both AIV lanes run
// the full body, so there is no axis to halve — the op still marks the AIC/AIV
// boundary crossing, but shape-preservingly. See the deducers below.
int ReadSplitAttr(const std::vector<std::pair<std::string, std::any>>& kwargs, const std::string& op_name,
                  const Span& span) {
  std::optional<int> split_opt;
  for (const auto& [key, value] : kwargs) {
    if (key == "split") {
      split_opt = AnyCast<int>(value, "kwarg key: split");
      break;
    }
  }
  CHECK_SPAN(split_opt.has_value(), span)
      << op_name << " requires a 'split' attr (0 = NONE/no split axis, 1 = UP_DOWN/axis0, "
      << "2 = LEFT_RIGHT/axis1)";
  const int split = *split_opt;
  CHECK_SPAN(split == kSplitNone || split == kSplitUpDown || split == kSplitLeftRight, span)
      << op_name << " split must be 0 (NONE/no split axis), 1 (UP_DOWN/axis0) or 2 (LEFT_RIGHT/axis1), "
      << "but got " << split;
  return split;
}

// The optional "lane_stride" attr: how far apart the two AIV lanes' data sits on
// the split axis. Absent (the common case) means the default box partition,
// where the stride is the tile's own physical half. LowerAutoVectorSplit stamps
// it when it rebalances a ragged boundary across the lanes, and ExpandMixedKernel
// reads it back to pick the transport's pto-isa split code — so it is the
// compiler's own bookkeeping, never something an author writes.
void CheckLaneStrideAttr(const std::vector<std::pair<std::string, std::any>>& kwargs,
                         const ExprPtr& split_axis_extent, const std::string& op_name, const Span& span) {
  for (const auto& [key, value] : kwargs) {
    if (key != "lane_stride") continue;
    const int stride = AnyCast<int>(value, "kwarg key: lane_stride");
    CHECK_SPAN(stride > 0, span) << op_name << ": 'lane_stride' must be a positive partition stride, but got "
                                 << stride;
    if (auto extent = As<ConstInt>(split_axis_extent)) {
      const int64_t box_half = (extent->value_ + 1) / 2;
      CHECK_SPAN(stride <= box_half, span)
          << op_name << ": 'lane_stride' " << stride << " exceeds the per-lane physical half " << box_half
          << " of a " << extent->value_ << "-wide split axis";
    }
    return;
  }
}

// Shared split-axis reshape core for both the tile ops (tile.aiv_shard /
// tile.aic_gather) and the tensor ops (tensor.aiv_shard / tensor.aic_gather).
// Halves (shard, `halve` = true) or doubles (gather, `halve` = false) the
// split-axis extent of `shape` and `valid`.
//
// The physical half is the CEIL half, which is what makes an ODD split axis
// representable: 2k+1 gives BOTH lanes a (k+1)-cell box, and the raggedness is
// carried by the per-lane valid extent that LowerAutoVectorSplit materializes
// once the lane index is in scope (lane 0 fills k+1, lane 1 fills k). That is
// pto-isa's TILE_UP_DOWN_ODD / TILE_LEFT_RIGHT_ODD contract, which
// ExpandMixedKernel selects when it mints the transport ops
// (split_axis::ShardSplitCode). An even extent is unaffected: ceil(2k/2) == k.
//
// Dynamic (non-ConstInt) extents are reshaped symbolically (floordiv(dim, 2) on
// shard, dim * 2 on gather) so the result type reflects the shard/gather along
// the split axis rather than an identity reshape.
//
// The per-lane valid_shape is reshaped with ceil-div on halve (floordiv(dim + 1,
// 2), keeping valid <= physical), since the true per-lane valid region is
// localized later at lowering time.
struct SplitReshaped {
  std::vector<ExprPtr> shape;
  std::vector<ExprPtr> valid;
};

SplitReshaped ReshapeSplitAxis(std::vector<ExprPtr> shape, std::vector<ExprPtr> valid, size_t axis,
                               bool halve, const std::string& op_name, const Span& span) {
  if (auto c = As<ConstInt>(shape[axis])) {
    // Ceil half: exact for an even extent, lane 1's spare cell for an odd one.
    const int64_t reshaped = halve ? (c->value_ + 1) / 2 : c->value_ * 2;
    shape[axis] = std::make_shared<ConstInt>(reshaped, c->dtype(), shape[axis]->span_);
  } else {
    // Dynamic split-axis extent: symbolic half / double. The per-lane extents
    // are resolved at lowering time, which knows the subblock index.
    auto two = std::make_shared<ConstInt>(2, GetScalarDtype(shape[axis]), shape[axis]->span_);
    shape[axis] = halve ? MakeFloorDiv(shape[axis], two, shape[axis]->span_)
                        : MakeMul(shape[axis], two, shape[axis]->span_);
  }
  if (axis < valid.size()) {
    if (auto vc = As<ConstInt>(valid[axis])) {
      const auto new_extent = halve ? (vc->value_ + 1) / 2 : vc->value_ * 2;
      valid[axis] = std::make_shared<ConstInt>(new_extent, vc->dtype(), valid[axis]->span_);
    } else {
      // Dynamic valid extent: ceil-div on halve (floordiv(dim + 1, 2)), double on
      // gather — mirroring the physical reshape; the exact per-lane valid region
      // is re-derived at lowering time.
      auto vspan = valid[axis]->span_;
      auto dt = GetScalarDtype(valid[axis]);
      auto two = std::make_shared<ConstInt>(2, dt, vspan);
      if (halve) {
        auto one = std::make_shared<ConstInt>(1, dt, vspan);
        valid[axis] = MakeFloorDiv(MakeAdd(valid[axis], one, vspan), two, vspan);
      } else {
        valid[axis] = MakeMul(valid[axis], two, vspan);
      }
    }
  }
  return {std::move(shape), std::move(valid)};
}

// ============================================================================
// Which partial valid_shapes the AIC/AIV boundary can actually carry
// ============================================================================
//
// THE SHARD (Cube -> Vector). The C2V FIFO transports a physically box-strided
// slot. pto-isa builds the GM slot view from the popped tile's COMPILE-TIME
// rows/cols and the producer's box row pitch, then strides that view with the
// tile's RUNTIME validCol (a2a3 tload_common.hpp TLoadGm2ubNd2nd:
// lenBurst = validCol, but gmGap = gStride3 - gShape4). Requiring
// "GM advance per burst == one producer-box row" gives
//
//     validCol * s + (ProdN - ConsN) * s == ProdN * s   =>   validCol == ConsN
//
// where ProdN cancels -- so the requirement is the SAME for UP_DOWN and
// LEFT_RIGHT. The row field is free in both: the DMA always moves
// nBurst == gShape3 == the physical row count, whatever validRow says.
//
// This derivation is the Vec/UB pop's, and does NOT carry over to the gather:
// a V2C pop lands in an NZ Mat tile through TLoadGm2L1Nd2nz, which takes its
// nValue/dValue from the GM tensor shape and reads neither validRow nor
// validCol. The gather is constrained by geometry instead (see below).
//
// That leaves exactly one carrier for a narrowed COLUMN extent: transport the
// full box and rebuild the logical extents afterwards with pto.treshape
// (MakeTpopCodegenPTO in src/backend/ascend/pto_ops_crosscore.cpp). treshape
// takes no operands, so it can only restore COMPILE-TIME STATIC extents, and it
// rebuilds BOTH axes from one target type. Hence, per axis of the popped tile:
//
//   column full              -> rides the transport unchanged; the row field is
//                               then free (static OR per-lane)
//   column static narrowing  -> full-box transport + treshape, but only if the
//                               row extent is static too
//   column per-lane          -> no carrier  (LEFT_RIGHT narrows the split axis)
//   column runtime-valued    -> no carrier
//
// A split-axis narrowing is what makes an extent per-lane: lane L holds
// clamp(V - L*half, 0, half), so the two lanes differ whenever V < the physical
// extent. On the shard (AIC -> AIV) that per-lane value is legal on the row
// field and is materialized by LowerAutoVectorSplit.
//
// THE GATHER (Vector -> Cube) is limited by geometry, not by the DMA. Every V2C
// transport places lane l at offset l*half, never compacted, so the gathered
// real data is [0, v0) union [half, half + v1) -- a rectangle only when the two
// bands abut (v0 == half) or lane 1 is empty (v1 == 0). Under the correct
// per-lane extents that always holds and the gathered extent is v0 + v1 == V,
// which is exactly what a shard-then-gather round trip must report. What has no
// rectangle is a HAND-AUTHORED partial that both lanes share (v < half on each):
// the deducer's 2*v would then claim the hole between the bands as real data.
// Only that provable case is rejected here; a lane-dependent extent is the
// compiler's own localized clamp and is left alone.
//
// Docs: docs/en/dev/codegen/00-pto_codegen.md,
//       docs/en/dev/passes/24-lower_auto_vector_split.md
bool IsFullExtent(const ExprPtr& valid_dim, const ExprPtr& dim) {
  return ProveValidExtentEqual(valid_dim, dim) == ProofResult::kTrue;
}

std::string DescribeExtent(const ExprPtr& valid_dim, const ExprPtr& dim) {
  return PythonPrint(valid_dim) + " of " + PythonPrint(dim);
}

// Deducer for the tile-level split-axis reshape ops tile.aiv_shard (full ->
// half) and tile.aic_gather (half -> full). The single positional tile argument
// is reshaped along the split axis selected by the "split" int attr.
//
// SHAPE-PRESERVING AT split=0. A task-parallel (``mode=pl.SplitMode.NONE``)
// region has no split axis: both AIV lanes run the full body, so nothing is
// halved and nothing is re-joined. There the op still means "this value crosses
// the AIC/AIV boundary" — that is the whole of its meaning in manual mode — and
// the crossing does not change the value's shape. So split=0 reshapes nothing
// and the rank-2 requirement is dropped with it: rank 2 exists only to make
// UP_DOWN / LEFT_RIGHT unambiguous, and neither applies.
TypePtr DeduceSplitReshape(const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs,
                           const std::string& op_name, bool halve) {
  CHECK(args.size() == 1) << "The operator " << op_name << " requires exactly 1 tile argument, but got "
                          << args.size();

  auto tile_type = As<TileType>(args[0]->GetType());
  CHECK(tile_type) << "The operator " << op_name << " requires argument to be a TileType, but got "
                   << args[0]->GetType()->TypeName();

  const int split = ReadSplitAttr(kwargs, op_name, args[0]->span_);
  // MX scales carry a semantic 32-byte box layout through the V2C boundary.
  // Ordinary tiles still get a fresh view: inheriting an Acc layout on a
  // shard would disagree with its Vec consumers and print/parse deduction.
  TileView tile_view;
  if (!halve && tile_view_semantics::IsMxScaleView(*tile_type)) {
    const auto source_view = tile_view_semantics::GetEffectiveTileView(*tile_type);
    tile_view.blayout = source_view.blayout;
    tile_view.slayout = source_view.slayout;
    tile_view.fractal = source_view.fractal;
  }
  if (split == 0) {
    // No split axis: preserve shape and valid_shape, but never alias the
    // producer's memref. set_output_memory supplies the destination space.
    tile_view.valid_shape = GetValidShape(tile_type);
    // No split axis, but the column field is still pinned by the FIFO transport.
    CheckSplitBoundaryCarriesValid(op_name, tile_type->shape_, tile_view.valid_shape,
                                   /*split_axis=*/-1, halve, args[0]->span_);
    return std::make_shared<TileType>(tile_type->shape_, tile_type->dtype_, std::nullopt,
                                      std::move(tile_view));
  }

  CHECK_SPAN(tile_type->shape_.size() == 2, args[0]->span_)
      << op_name << " requires a 2D tile, but got rank " << tile_type->shape_.size();

  const size_t axis = static_cast<size_t>(SplitAxisFromSplitCode(split));
  CheckLaneStrideAttr(kwargs, tile_type->shape_[axis], op_name, args[0]->span_);
  CheckSplitBoundaryCarriesValid(op_name, tile_type->shape_, GetValidShape(tile_type), static_cast<int>(axis),
                                 halve, args[0]->span_);
  auto reshaped =
      ReshapeSplitAxis(tile_type->shape_, GetValidShape(tile_type), axis, halve, op_name, args[0]->span_);

  // Shape changes do not change an MX scale's boxing or orientation.
  tile_view.valid_shape = std::move(reshaped.valid);
  return std::make_shared<TileType>(std::move(reshaped.shape), tile_type->dtype_, std::nullopt,
                                    std::move(tile_view));
}

// Tensor-level counterpart of DeduceSplitReshape for tensor.aiv_shard /
// tensor.aic_gather — the @pl.jit / pl.spmd author-facing form, where producers
// (pl.matmul, elementwise) return Tensor. Mirrors the tile deducer exactly but
// over a TensorType, and enforces rank-2: UP_DOWN / LEFT_RIGHT are only
// well-defined on the 2D physical tile view. An N-D tensor flattens to
// [product(leading), last] (FlattenTileNdTo2D), so a pre-flatten row-axis split
// would not match the contiguous half the lowering physically takes — reject
// with a reshape hint rather than silently miscompiling.
TypePtr DeduceSplitReshapeTensor(const std::vector<ExprPtr>& args,
                                 const std::vector<std::pair<std::string, std::any>>& kwargs,
                                 const std::string& op_name, bool halve) {
  CHECK(args.size() == 1) << "The operator " << op_name << " requires exactly 1 tensor argument, but got "
                          << args.size();

  // Exact TensorType match: rejects TileType (the tile op's domain) AND
  // DistributedTensorType (out of scope for AIV/AIC split).
  auto tensor_type = As<TensorType>(args[0]->GetType());
  CHECK(tensor_type) << "The operator " << op_name
                     << " requires argument to be a (non-distributed) TensorType, but got "
                     << args[0]->GetType()->TypeName();

  const int split = ReadSplitAttr(kwargs, op_name, args[0]->span_);
  if (split == 0) {
    // Task-parallel (NONE) region: the op marks the crossing and preserves the
    // shape (see DeduceSplitReshape). The operand's type is returned unchanged
    // rather than rebuilt: a TensorType carries no memory space or tile layout
    // to strip (which is why the tile deducer rebuilds and this one does not),
    // and its view was already canonicalized at construction, so a rebuild
    // would yield a structurally identical type.
    return args[0]->GetType();
  }

  CHECK_SPAN(tensor_type->shape_.size() == 2, args[0]->span_)
      << op_name << " requires a 2D tensor, but got rank " << tensor_type->shape_.size()
      << ". Reshape the operand to 2D (pl.reshape) before the shard / gather so the "
         "UP_DOWN / LEFT_RIGHT split axis is unambiguous.";

  const size_t axis = static_cast<size_t>(SplitAxisFromSplitCode(split));

  // Valid shape: TensorView::valid_shape if set, otherwise the static shape
  // (mirrors GetValidShape for tiles).
  std::vector<ExprPtr> valid = (tensor_type->tensor_view_ && !tensor_type->tensor_view_->valid_shape.empty())
                                   ? tensor_type->tensor_view_->valid_shape
                                   : tensor_type->shape_;
  // Same boundary contract as the tile form this lowers to (pass 10), checked
  // here so the diagnostic carries the author's own @pl.jit span.
  CheckSplitBoundaryCarriesValid(op_name, tensor_type->shape_, valid, static_cast<int>(axis), halve,
                                 args[0]->span_);
  auto reshaped =
      ReshapeSplitAxis(tensor_type->shape_, std::move(valid), axis, halve, op_name, args[0]->span_);

  // Fresh tensor storage with reshaped valid extents. MX gather layout is
  // semantic (scale orientation), so retain it just as the tile deducer does;
  // ordinary tensors keep the existing ND boundary contract.
  //
  // A redundant view needs no guard here: TensorType's constructor canonicalizes
  // it away, clearing a valid_shape equal to the shape and then resetting the
  // otherwise-default view to nullopt (CanonicalizeTensorViewInPlace). Same as
  // the tile deducer above, which hands TileType an unconditional TileView.
  TensorLayout layout = TensorLayout::ND;
  if (!halve && tensor_type->tensor_view_ && IsMxTensorLayout(tensor_type->tensor_view_->layout)) {
    layout = tensor_type->tensor_view_->layout;
  }
  TensorView tensor_view({}, layout, std::move(reshaped.valid));
  return std::make_shared<TensorType>(std::move(reshaped.shape), tensor_type->dtype_, std::nullopt,
                                      std::make_optional(std::move(tensor_view)));
}

}  // namespace

// `split_axis` is 0 (UP_DOWN), 1 (LEFT_RIGHT), or -1 for the shape-preserving
// split=0 crossing, which has no split axis and therefore no per-lane extent.
void CheckSplitBoundaryCarriesValid(const std::string& op_name, const std::vector<ExprPtr>& shape,
                                    const std::vector<ExprPtr>& valid, int split_axis, bool halve,
                                    const Span& span) {
  if (shape.size() != 2 || valid.size() != 2) {
    return;
  }
  // (1) The gather is exempt from the column contract at EVERY split, including
  // the shape-preserving split=0 crossing: a V2C pop lands in an NZ Mat tile
  // through TLoadGm2L1Nd2nz, which reads neither validRow nor validCol, and it
  // never takes the pto.treshape path (use_full_box is gated on the C2V pop).
  //
  // Its own rule — that the two lanes' bands must abut — is NOT checked here.
  // This deducer runs before the per-lane extents exist, so the only extent it
  // can see is its own lane-agnostic ceil-div guess; judging the join on that
  // both misreports the extents and rejects shapes that are representable once
  // the lanes are localized. LowerAutoVectorSplit owns that rule instead, where
  // the true extents are known (split_axis_utils.cpp).
  if (!halve) {
    return;
  }

  // (2) The column field is the contested one. A full column extent needs no
  // restore at all, which also leaves the row field free.
  if (IsFullExtent(valid[1], shape[1])) {
    return;
  }

  // (3) LEFT_RIGHT narrows the split axis, so the column extent is per-lane.
  const bool column_is_per_lane = (split_axis == 1);
  CHECK_SPAN(!column_is_per_lane, span)
      << op_name << ": LEFT_RIGHT splits the column axis, but this tile's valid column extent ("
      << DescribeExtent(valid[1], shape[1])
      << ") does not cover the full box, so the two AIV lanes would hold different amounts of real "
         "data. A per-lane column extent cannot cross this boundary: the Cube<->Vector FIFO pins the "
         "transported column extent to the physical one, and the only way to restore a narrower "
         "extent afterwards (pto.treshape) is compile-time static and so cannot express a per-lane "
         "value.\n"
      << "Author one of these instead:\n"
      << "  * split the row axis: mode=pl.SplitMode.UP_DOWN (a per-lane ROW extent IS carried)\n"
      << "  * make the columns fully valid before the crossing and let the padding be don't-care at "
         "the store:\n"
      << "        acc = pl.set_validshape(acc, <valid_rows>, " << PythonPrint(shape[1]) << ")\n"
      << "        out[..., c0 : c0 + <half>] = shard   # c0 = aiv_id * <half>\n"
      << "  * keep the ragged column tail in its own matmul outside the pl.split_aiv region";

  // (4) The narrowed column extent must be rebuilt after the full-box transport,
  // and pto.treshape can only rebuild static extents -- on BOTH axes at once.
  const bool column_is_static = static_cast<bool>(As<ConstInt>(valid[1]));
  CHECK_SPAN(column_is_static, span)
      << op_name << ": this tile's valid column extent (" << DescribeExtent(valid[1], shape[1])
      << ") is a runtime value narrower than the physical box. A narrowed column extent has to be "
         "rebuilt after the boundary's full-box transport, and the only rebuild available "
         "(pto.treshape) is compile-time static.\n"
      << "Fix: make the columns fully valid before the crossing --\n"
      << "        acc = pl.set_validshape(acc, <valid_rows>, " << PythonPrint(shape[1]) << ")\n"
      << "    and store the full column box; the padded columns are don't-care.";

  // A row extent that is per-lane (split-axis narrowing on an UP_DOWN shard) or
  // runtime-valued cannot survive the static treshape that the narrowed column
  // extent forces, because treshape rewrites both axes from one target type.
  const bool row_is_per_lane = (split_axis == 0) && !IsFullExtent(valid[0], shape[0]);
  const bool row_is_static = static_cast<bool>(As<ConstInt>(valid[0]));
  CHECK_SPAN(!row_is_per_lane, span)
      << op_name << ": UP_DOWN split with BOTH a per-lane row extent (" << DescribeExtent(valid[0], shape[0])
      << ", so the lanes hold different row counts) and a "
      << "narrowed column extent (" << DescribeExtent(valid[1], shape[1]) << ") is not supported. "
      << "The per-lane row extent rides on the TPOP valid_row operand, but the narrowed column "
         "extent can only be restored by pto.treshape, which rebuilds BOTH axes from one static "
         "type and would overwrite that per-lane row.\n"
      << "Fix: widen the columns before the crossing and store the full column box --\n"
      << "        acc = pl.set_validshape(acc, " << PythonPrint(valid[0]) << ", " << PythonPrint(shape[1])
      << ")\n"
      << "        out[r0 : r0 + <half>, 0 : " << PythonPrint(shape[1]) << "] = shard";
  CHECK_SPAN(row_is_static, span)
      << op_name << ": this tile's valid row extent (" << DescribeExtent(valid[0], shape[0])
      << ") is a runtime value and its valid column extent (" << DescribeExtent(valid[1], shape[1])
      << ") is narrower than the physical box. The narrowed column extent forces a full-box "
         "transport whose logical extents are rebuilt by the static pto.treshape, which cannot "
         "express a runtime row extent.\n"
      << "Fix: make the columns fully valid before the crossing --\n"
      << "        acc = pl.set_validshape(acc, <valid_rows>, " << PythonPrint(shape[1]) << ")\n"
      << "    and store the full column box; the padded columns are don't-care.";
}

// ============================================================================
// Cross-Core Tile Transfer Operations (tpush / tpop)
// ============================================================================

// Direct FIXPIPE uses the caller's explicitly addressed remote UB storage,
// not the TPipe slot/credit protocol. The public tpush_to_aiv wrapper selects
// this operation when the author supplies dst. Split-M addresses one local
// half per lane. A single-lane epilogue writes one selected peer.
namespace {

bool IsZeroOffset(const MakeTuplePtr& offset) {
  return std::all_of(offset->elements_.begin(), offset->elements_.end(), [](const ExprPtr& expr) {
    const auto value = As<ConstInt>(expr);
    return value && value->value_ == 0;
  });
}

void CheckPeerOffset(const MakeTuplePtr& offset, size_t axis, int64_t available, int64_t width,
                     int64_t alignment) {
  const auto& expr = offset->elements_[axis];
  const auto index = As<ScalarType>(expr->GetType());
  CHECK_SPAN(index && (index->dtype_ == DataType::INDEX || index->dtype_ == DataType::INT64 ||
                       index->dtype_ == DataType::INT32),
             expr->span_)
      << "Direct tpush_to_aiv offsets must be integer scalars";
  CHECK_SPAN(width <= available, expr->span_) << "Direct tpush_to_aiv window exceeds tile capacity";
  const auto max_start = available - width;
  constexpr int64_t kMaxWindowOffset = std::numeric_limits<uint16_t>::max();
  if (const auto immediate = As<ConstInt>(expr)) {
    CHECK_SPAN(immediate->value_ >= 0 && immediate->value_ <= max_start, expr->span_)
        << "Direct tpush_to_aiv offset exceeds tile capacity";
    CHECK_SPAN(immediate->value_ <= kMaxWindowOffset, expr->span_)
        << "Direct tpush_to_aiv window offset must fit in uint16";
    CHECK_SPAN(immediate->value_ % alignment == 0, expr->span_)
        << "Direct tpush_to_aiv column offset must be a multiple of " << alignment;
  } else if (max_start > kMaxWindowOffset) {
    // The caller supplies an in-bounds, aligned position. If the tile permits
    // positions beyond the ISA's uint16 coordinate, the expression itself
    // must bound the offset before TINSERT/TEXTRACT narrows it.
    const arith::ConstIntBoundAnalyzer bounds;
    CHECK_SPAN(bounds(expr).max_value <= kMaxWindowOffset, expr->span_)
        << "Direct tpush_to_aiv dynamic window offset must be provably within uint16";
  }
}

// FIXPIPE gets its pitch from the destination Tile template. Both peers must
// describe the same contiguous bytes; NZ has no affine element stride.
void CheckPeerMailboxLayout(const TileType& tile, const TileView& view) {
  const bool dn = view.blayout == TileLayout::col_major && view.slayout == TileLayout::none_box;
  const bool nz = view.blayout == TileLayout::col_major && view.slayout == TileLayout::row_major;
  CHECK(dn || nz || (view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box))
      << "Peer mailbox requires an ND, DN or NZ Vec layout";
  CHECK(view.compact != CompactMode::row_plus_one) << "Peer FIXPIPE does not address padded NZ panel pitches";
  if (nz || dn) {
    CHECK(tile.shape_.size() == 2 && view.valid_shape.size() == 2 &&
          AreExprsEqual(tile.shape_[0], view.valid_shape[0]) &&
          AreExprsEqual(tile.shape_[1], view.valid_shape[1]))
        << "DN and NZ peer mailboxes require a fully valid physical tile";
  }
  if (nz) {
    const auto box = tile_view_semantics::GetBoxedTileAlignment(view, tile.dtype_);
    const auto rows = As<ConstInt>(tile.shape_[0]);
    const auto cols = As<ConstInt>(tile.shape_[1]);
    CHECK((view.fractal == 512 || (view.fractal == 1024 && tile.dtype_.GetBit() == 32)) && box && rows &&
          cols && rows->value_ > 0 && cols->value_ > 0 && rows->value_ % box->rows == 0 &&
          cols->value_ % box->cols == 0 && view.stride.empty())
        << "NZ peer mailbox needs a contiguous grid of whole FIXPIPE panels";
  } else if (!view.stride.empty()) {
    CHECK(view.stride.size() == tile.shape_.size()) << "Invalid peer mailbox stride rank";
    const size_t inner = dn ? 0 : tile.shape_.size() - 1;
    const auto pitch = As<ConstInt>(view.stride[inner]);
    CHECK(pitch && pitch->value_ == 1) << "Peer mailbox requires contiguous elements";
    if (tile.shape_.size() == 2) {
      const auto outer = As<ConstInt>(tile.shape_[1 - inner]);
      CHECK((outer && outer->value_ == 1) || AreExprsEqual(view.stride[1 - inner], tile.shape_[inner]))
          << "Peer FIXPIPE requires the contiguous destination parent, not a strided subview";
    }
  }
}

TypePtr DeduceDirectAivPush(const std::vector<ExprPtr>& args,
                            const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() >= 3 && args.size() <= 5) << "Direct tpush_to_aiv requires tile, dst and offset";
  const auto acc = As<TileType>(args[0]->GetType());
  const auto dst = As<TileType>(args[1]->GetType());
  const auto offset = As<MakeTuple>(args[2]);
  const auto src_offset = args.size() > 3 ? As<MakeTuple>(args[3]) : nullptr;
  const auto scale = args.size() > 3 ? As<TileType>(args.back()->GetType()) : nullptr;
  const auto scalar_control = args.size() > 3 ? As<ScalarType>(args.back()->GetType()) : nullptr;
  CHECK(args.size() ==
        3 + static_cast<size_t>(src_offset != nullptr) + static_cast<size_t>(scale || scalar_control))
      << "Direct tpush_to_aiv expects an optional source origin followed by an optional FIXPIPE control";
  CHECK(!scalar_control || scalar_control->dtype_ == DataType::FP32 ||
        scalar_control->dtype_ == DataType::INT64 || scalar_control->dtype_ == DataType::UINT64)
      << "Direct tpush_to_aiv requires an FP32 coefficient or an INT64/UINT64 packed scalar control";
  CHECK(dst && acc && dst->shape_.size() == 2 && acc->shape_.size() == 2)
      << "Direct tpush_to_aiv requires a 2D Acc source and a 2D Vec destination";
  CHECK(dst->memory_space_ == MemorySpace::Vec && acc->memory_space_ == MemorySpace::Acc)
      << "Direct tpush_to_aiv requires explicit Vec destination and Acc source";
  const auto dst_view = tile_view_semantics::GetEffectiveTileView(*dst);
  CheckPeerMailboxLayout(*dst, dst_view);
  const bool dn = dst_view.blayout == TileLayout::col_major && dst_view.slayout == TileLayout::none_box;
  const bool nz = dst_view.slayout == TileLayout::row_major;
  // The A5 channel-split converter produces 512-byte NZ from FP32. INT32
  // keeps the 16-column L0C packing even when a 512-byte view is declared.
  CHECK(!nz || dst->dtype_ != DataType::INT32 || dst_view.fractal == tile_view_semantics::kAccFractal)
      << "INT32 peer writeback requires 1024-byte NZ panels or an unboxed mailbox";
  CHECK(offset && offset->elements_.size() == 2 && (!src_offset || src_offset->elements_.size() == 2))
      << "Direct tpush_to_aiv requires two index offsets";
  const int split = GetKwargOr<int>(kwargs, "split", 0);
  const int phase = GetKwargOr<int>(kwargs, "st_phase", static_cast<int>(STPhase::kUnspecified));
  CHECK(split >= 0 && split <= 2) << "Direct tpush_to_aiv requires split=0, 1 or 2";
  CHECK(IsValidSTPhase(phase)) << "Direct tpush_to_aiv has invalid st_phase";
  const bool phased = phase != static_cast<int>(STPhase::kUnspecified);
  const bool single_lane = split == 0;
  const bool constant = GetOptionalDoubleKwarg(kwargs, "pre_quant").has_value();
  const bool scalar = constant || scalar_control;
  const bool relu = GetKwargOr<bool>(kwargs, "pre_relu", false);
  const bool epilogue = scale || scalar || relu;
  CHECK(!constant || (!scale && !scalar_control)) << "Direct tpush_to_aiv accepts one pre_quant scale";
  if (single_lane) {
    const int lane = GetKwargOr<int>(kwargs, "aiv_subblockid", -1);
    CHECK(lane == 0 || lane == 1) << "Direct tpush_to_aiv split=0 requires aiv_subblockid 0 or 1";
    if (scale || scalar) {
      CHECK(SupportsA5FixpipeScale(acc->dtype_, dst->dtype_, /*to_gm=*/false))
          << "Unsupported direct FIXPIPE scale from " << acc->dtype_.ToString() << " to "
          << dst->dtype_.ToString() << (src_offset ? " for a source window" : "");
    }
  } else {
    CHECK(std::none_of(kwargs.begin(), kwargs.end(), [](const auto& kwarg) {
      return kwarg.first == "aiv_subblockid";
    })) << "Direct tpush_to_aiv aiv_subblockid requires split=0";
    CHECK(!scale && !scalar) << "Direct tpush_to_aiv quantization controls require split=0";
    // The A5 dual-destination FIXPIPE faults with NormalRelu. With 32-bit
    // outputs only 1024-byte NZ panels preserve the native 16-element C0.
    CHECK(!relu) << "Dual-lane FIXPIPE requires pre_relu=False";
    CHECK(!nz || dst_view.fractal == tile_view_semantics::kAccFractal)
        << "Dual-lane FIXPIPE needs 1024-byte NZ panels or ND";

    CHECK(!dn && acc->dtype_ == dst->dtype_)
        << "Dual-lane FIXPIPE requires equal source/destination dtype and an ND or NZ mailbox";
  }
  if (!scale && !scalar) {
    CHECK((acc->dtype_ == DataType::FP32 || acc->dtype_ == DataType::INT32) &&
          CubeWritebackSupportsDataType(acc->dtype_, dst->dtype_) &&
          !(src_offset && dst->dtype_ == DataType::INT32))
        << "Unsupported unscaled direct FIXPIPE conversion from " << acc->dtype_.ToString() << " to "
        << dst->dtype_.ToString() << (src_offset ? " for a source window" : "");
  }
  const auto acc_view = tile_view_semantics::GetEffectiveTileView(*acc);
  CHECK(acc_view.valid_shape.size() == 2 && acc_view.blayout == TileLayout::col_major &&
        acc_view.slayout == TileLayout::row_major && acc_view.fractal == tile_view_semantics::kAccFractal)
      << "Direct tpush_to_aiv requires the standard Acc layout";
  const int64_t block_cols = 256 / static_cast<int64_t>(dst->dtype_.GetBit());
  const int64_t panel_cols = nz && dst_view.fractal == tile_view_semantics::kAccFractal ? 16 : block_cols;
  int64_t acc_dims[2], dst_dims[2];
  const auto physical_rows = As<ConstInt>(acc->shape_[0]);
  bool complete = IsZeroOffset(offset);
  for (size_t i = 0; i < 2; ++i) {
    const auto d = As<ConstInt>(dst->shape_[i]);
    const auto a = As<ConstInt>(acc->shape_[i]);
    const auto valid = As<ConstInt>(acc_view.valid_shape[i]);
    CHECK(d && a && valid && d->value_ > 0 && valid->value_ > 0 && valid->value_ <= a->value_)
        << "Direct tpush_to_aiv requires static positive source extents within its physical dimensions";
    dst_dims[i] = d->value_;
    acc_dims[i] = valid->value_;
    const int divisor = split == static_cast<int>(i + 1) ? 2 : 1;
    CHECK(valid->value_ % divisor == 0) << "Direct split writeback requires two equal lane extents";
    const int64_t extent = valid->value_ / divisor;
    complete &= extent == d->value_;
    if (epilogue || src_offset) {
      CHECK(dst_view.valid_shape.size() == 2) << "Direct FIXPIPE epilogue requires rank-2 valid extents";
      const auto dst_valid = As<ConstInt>(dst_view.valid_shape[i]);
      CHECK(dst_valid && dst_valid->value_ == d->value_)
          << "Direct FIXPIPE epilogue requires a fully valid mailbox";
    }
    if (src_offset) {
      CheckPeerOffset(src_offset, i, valid->value_, d->value_ * divisor, i == 1 ? 16 : 1);
    } else {
      const int64_t alignment = i == 1 && !dn ? panel_cols : 1;
      CheckPeerOffset(offset, i, d->value_, extent, alignment);
    }
  }
  CHECK(dst_dims[dn ? 0 : 1] % block_cols == 0)
      << "Direct tpush_to_aiv requires a 32-byte-aligned destination pitch";
  if (nz) {
    // The NZ converter overrides validRow with SrcTile::Rows and, in dual
    // mode, rounds columns before distributing them between the lanes.
    CHECK(acc_dims[0] == physical_rows->value_) << "NZ peer writeback transfers every physical Acc row";
    CHECK(single_lane || acc_dims[1] % (split == 1 ? 16 : 32) == 0)
        << "Dual NZ writeback requires complete source column blocks";
  }
  if (complete && !src_offset && acc_view.compact == CompactMode::normal) {
    // TMOV uses the declared physical M pitch for a statically narrowed source.
    CHECK((acc_dims[0] + 15) / 16 == (physical_rows->value_ + 15) / 16)
        << "TMOV requires the physical and compact Acc row pitches to agree";
  }
  if (src_offset) {
    CHECK(!nz && !dn) << "TEXTRACT requires an ND peer mailbox";
    CHECK(IsZeroOffset(offset)) << "Direct tpush_to_aiv cannot combine source and destination windows";
    CHECK(!phased) << "Phased writeback requires a whole-tile transfer";
    CHECK(single_lane || (complete && IsZeroOffset(src_offset)))
        << "Dual-lane TEXTRACT transfers the complete source valid shape";
  } else if (phased) {
    CHECK(complete) << "Phased writeback requires the complete destination at offset [0, 0]";
  } else if (!complete) {
    CHECK(!dn) << "TINSERT requires an ND or NZ peer mailbox";
    // TINSERT rounds the write to a whole destination block. A partial
    // column block would overwrite its neighbor even at an aligned origin.
    const int64_t lane_cols = acc_dims[1] / (split == 2 ? 2 : 1);
    CHECK(lane_cols % panel_cols == 0) << "Peer destination windows must write whole column blocks";
    CHECK((acc_dims[0] + 15) / 16 * 16 == physical_rows->value_ || acc_view.compact == CompactMode::normal)
        << "TINSERT requires compact Acc storage or a physical row pitch equal to the rounded valid rows";
  }
  if (scale) {
    CHECK(scale->GetMemorySpace() == MemorySpace::Scaling)
        << "Direct tpush_to_aiv requires pre_quant in Mem.Scaling";
    ValidateFixpipeScaleTile(scale, args.back()->span_, "Direct tpush_to_aiv");
    // TEXTRACT offsets FPC by the source column. A runtime origin can select
    // any in-bounds window, so its table must cover the full source.
    int64_t read_cols = acc_dims[1];
    if (src_offset) {
      if (const auto start = As<ConstInt>(src_offset->elements_[1])) read_cols = start->value_ + dst_dims[1];
    }
    const auto scale_view = tile_view_semantics::GetEffectiveTileView(*scale);
    const auto scale_cols = As<ConstInt>(scale_view.valid_shape[1]);
    CHECK(scale_cols && scale_cols->value_ >= read_cols &&
          As<ConstInt>(scale->shape_[1])->value_ >= read_cols)
        << "Direct tpush_to_aiv needs a scale word for every source column in the transfer";
  }
  return GetUnknownType();
}

}  // namespace

// The named reservation owns the L1 bytes. Either member of the group can
// construct a descriptor for them without acquiring a second Mat allocation.
REGISTER_OP("tile.bind_reserved_mat")
    .set_description("Bind a Mat descriptor to the base of a group L1 reservation")
    .set_op_category("CrossCoreOp")
    .add_argument("address", "Base returned by reserve_buffer or import_peer_buffer")
    .add_argument("shape", "Physical Mat shape")
    .set_attr<DataType>("dtype")
    .set_output_memory(MemorySpace::Mat)
    .no_execution_memory_access()
    .f_deduce_type([](const auto& args, const auto& kwargs) -> TypePtr {
      CHECK(args.size() == 2) << "tile.bind_reserved_mat requires a reservation address and shape";
      const auto addr = As<ScalarType>(args[0]->GetType());
      const auto shape = As<MakeTuple>(args[1]);
      CHECK(addr && addr->dtype_ == DataType::INT32 && shape && shape->elements_.size() == 2)
          << "tile.bind_reserved_mat requires an i32 address and a rank-2 shape";
      const auto dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", "tile.bind_reserved_mat");
      return std::make_shared<TileType>(shape->elements_, dtype, std::nullopt, std::nullopt,
                                        MemorySpace::Mat);
    });

REGISTER_OP("tile.bind_cluster_buffer")
    .set_description("Bind fixed Mat or Vec bytes reserved by each stage of a cluster lease")
    .set_op_category("CrossCoreOp")
    .add_argument("address", "Address returned by a local fixed reserve_buffer")
    .add_argument("shape", "Full static physical tile shape in the lease")
    .set_attr<DataType>("dtype")
    .set_attr<MemorySpace>("target_memory")
    .no_memory_spec()
    .no_execution_memory_access()
    .f_deduce_type([](const auto& args, const auto& kwargs) -> TypePtr {
      CHECK(args.size() == 2) << "tile.bind_cluster_buffer requires an address and shape";
      const auto addr = As<ScalarType>(args[0]->GetType());
      const auto shape = As<MakeTuple>(args[1]);
      CHECK_SPAN(addr && addr->dtype_ == DataType::INT32 && shape && shape->elements_.size() == 2,
                 args[0]->span_)
          << "tile.bind_cluster_buffer requires an i32 address and a rank-2 shape";
      const auto rows = As<ConstInt>(shape->elements_[0]);
      const auto cols = As<ConstInt>(shape->elements_[1]);
      CHECK_SPAN(rows && cols && rows->value_ > 0 && cols->value_ > 0, args[0]->span_)
          << "tile.bind_cluster_buffer requires a positive static physical shape";
      const auto dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", "tile.bind_cluster_buffer");
      const auto space = GetRequiredKwarg<MemorySpace>(kwargs, "target_memory", "tile.bind_cluster_buffer");
      CHECK_SPAN(space == MemorySpace::Mat || space == MemorySpace::Vec, args[0]->span_)
          << "Cluster buffer storage must be Mat (L1) or Vec (UB)";
      return std::make_shared<TileType>(shape->elements_, dtype, std::nullopt, std::nullopt, space);
    });

REGISTER_OP("tile.tpush_to_aiv_direct")
    .set_description("Drain an Acc tile directly to peer AIV UB with FIXPIPE")
    .set_op_category("CrossCoreOp")
    .set_core_affinity(core_affinity::CoreAffinity::CUBE)
    .add_argument("tile", "Acc source tile")
    .add_argument("dst", "Destination contiguous ND, DN or NZ Vec mailbox")
    .add_argument("offset", "Destination row and column offsets")
    .add_argument("src_offset_or_scale", "Optional source window origin or packed scale tile")
    .add_argument("scale", "Optional packed scale tile when a source origin is present")
    .set_arg_effect(1, ArgEffect::Write)
    .set_attr<int>("split")
    .set_attr<int>("st_phase")
    .set_attr<int>("aiv_subblockid")
    .set_attr<double>("pre_quant")
    .set_attr<bool>("pre_relu")
    .no_memory_spec()
    .f_deduce_type(DeduceDirectAivPush);

// Explicit author assertion at the peer synchronization boundary. It writes
// no local bytes, but records the externally produced region as initialized.
REGISTER_OP("tile.mark_remote_written")
    .set_description("Mark a Vec view written by a synchronized peer")
    .set_op_category("CrossCoreOp")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .add_argument("tile", "Destination Vec view initialized by peer")
    .set_arg_effect(0, ArgEffect::Write)
    .no_memory_spec()
    .f_deduce_type([](const auto& args, const auto&) -> TypePtr {
      CHECK(args.size() == 1) << "tile.mark_remote_written requires a tile";
      auto tile = As<TileType>(args[0]->GetType());
      CHECK(tile && tile->memory_space_ == MemorySpace::Vec && !tile->shape_.empty() &&
            tile->shape_.size() <= 2)
          << "tile.mark_remote_written requires explicit 1D or 2D Vec storage";
      const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
      CheckPeerMailboxLayout(*tile, view);
      return GetUnknownType();
    });

// Push tile data to AIV (from AIC)
REGISTER_OP("tile.tpush_to_aiv")
    .set_description("Push tile data from AIC to AIV via cross-core pipe")
    .set_op_category("CrossCoreOp")
    .set_core_affinity(core_affinity::CoreAffinity::CUBE)
    .set_cross_core_role(core_affinity::CrossCoreRole::TPush)
    .add_argument("tile", "Tile data to transfer")
    .set_attr<int>("split")
    // Explicit partition stride used by Torch. On A5 it also preserves the
    // box transport chosen by the split passes.
    .set_attr<int>("lane_stride")
    .set_attr<int>("id")
    .no_memory_spec()
    .f_deduce_type(DeduceUnknownType);

// Push tile data to AIC (from AIV)
REGISTER_OP("tile.tpush_to_aic")
    .set_description("Push tile data from AIV to AIC via cross-core pipe")
    .set_op_category("CrossCoreOp")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .set_cross_core_role(core_affinity::CrossCoreRole::TPush)
    .add_argument("tile", "Tile data to transfer")
    .add_argument("aiv_subblockid", "Optional INT64 logical AIV lane operand (0 or 1)")
    .set_attr<int>("split")
    .set_attr<int>("id")
    .no_memory_spec()
    .f_deduce_type([](const auto& args, const auto& kwargs) {
      return DeduceAivTransferType(args, kwargs, true);
    });

// Pop tile data from AIC (into AIV)
REGISTER_OP("tile.tpop_from_aic")
    .set_description("Pop tile data from AIC cross-core pipe into AIV")
    .set_op_category("CrossCoreOp")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .set_cross_core_role(core_affinity::CrossCoreRole::TPop)
    .add_argument("aiv_subblockid", "Optional INT64 logical AIV lane operand (0 or 1)")
    .set_attr<int>("split")
    // Optional partition stride (see tile.aiv_shard); consumed by the torch
    // reference runtime, ignored by PTO codegen.
    .set_attr<int>("lane_stride")
    .set_attr<int>("id")
    .no_memory_spec()
    .f_deduce_type([](const auto& args, const auto& kwargs) {
      return DeduceAivTransferType(args, kwargs, false);
    });

// Pop tile data from AIV (into AIC)
REGISTER_OP("tile.tpop_from_aiv")
    .set_description("Pop tile data from AIV cross-core pipe into AIC")
    .set_op_category("CrossCoreOp")
    .set_core_affinity(core_affinity::CoreAffinity::CUBE)
    .set_cross_core_role(core_affinity::CrossCoreRole::TPop)
    .no_argument()
    .set_attr<int>("split")
    .set_attr<int>("id")
    .no_memory_spec()
    .f_deduce_type(DeduceUnknownType);

// ============================================================================
// Split-axis reshape ops (aiv_shard / aic_gather)
// ============================================================================

// Boundary memory contract (see AivSplitValidPropertyVerifier check (d)).
//
// Both ops ARE the cross-core transfer, so the value has two memory spaces: one
// on the producing lane and one on the consuming lane. The declared type
// describes the CONSUMING side — that is the lane the result Var is read on, and
// it is what ExpandMixedKernel materializes as the boundary tpop:
//
//   tile.aiv_shard : Acc (cube produces into L0C) -> Vec (AIV pops into UB)
//   tile.aic_gather: Vec (vector produces into UB) -> Mat (AIC pops into L1)
//
// The operand side is NOT declared via set_input_memory: a violated input
// constraint makes InferTileMemorySpace *insert a tile.move* to the required
// space (infer_tile_memory_space_pass.cpp MoveCollector), which for a Vec
// operand would synthesize a physically impossible UB -> L0C move instead of
// reporting the authoring error. The operand contract is enforced by the
// AivSplitValid verifier, which reports it as a user diagnostic with a span.
//
// Acc (not Mat) is the cube side of aiv_shard: the shard's operand is pushed
// across the c2v pipe, and only an L0C tile is a supported tpush producer — a
// Mat/L1 tile is rejected by ptoas ("'pto.tpush' op tile type must map to a
// supported producer pipe"). aic_gather is the mirror image but its cube side is
// the tpop DESTINATION, which is Mat (GetBoundaryTpopMemory(CoreSide::AIC)).
//
// The memory contract is MODE-INDEPENDENT: it describes which lane produces the
// value and which consumes it, and a task-parallel (split=0) region crosses the
// same two lanes as a data-parallel one. Only the SHAPE differs — at split=0 the
// crossing preserves it (see DeduceSplitReshape).

// Shard a full tile into half along the split axis (cube -> vector vocabulary).
REGISTER_OP("tile.aiv_shard")
    .set_op_category("CrossCoreOp")
    .set_description(
        "Cross the AIC->AIV boundary; halve the 2D tile along the split axis (split=1/2), or preserve its "
        "shape (split=0)")
    .add_argument("tile", "Tile data to shard (TileType, 2D)")
    .set_attr<int>("split")
    // Optional; stamped by LowerAutoVectorSplit when it balances a ragged
    // boundary across the two lanes (see CheckLaneStrideAttr).
    .set_attr<int>("lane_stride")
    .set_output_memory(MemorySpace::Vec)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceSplitReshape(args, kwargs, "tile.aiv_shard", /*halve=*/true);
    });

// Gather two half tiles back into a full tile along the split axis (inverse of aiv_shard).
REGISTER_OP("tile.aic_gather")
    .set_op_category("CrossCoreOp")
    .set_description(
        "Cross the AIV->AIC boundary; rejoin the 2D tile along the split axis (split=1/2), or preserve its "
        "shape (split=0)")
    .add_argument("tile", "Tile data to gather (TileType, 2D)")
    .set_attr<int>("split")
    .set_output_memory(MemorySpace::Mat)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceSplitReshape(args, kwargs, "tile.aic_gather", /*halve=*/false);
    });

// ============================================================================
// Tensor-level split-axis reshape ops (tensor.aiv_shard / tensor.aic_gather)
// ============================================================================
// High-level (@pl.jit / pl.spmd) author-facing form: producers such as
// pl.matmul and elementwise ops return Tensor, so an explicit shard / gather
// inside a ``for aiv_id in pl.split_aiv(...)`` region takes a TensorType. These
// are lowered 1:1 to tile.aiv_shard / tile.aic_gather in ConvertTensorToTileOps
// (pass 10), where the boundary memory space is re-attached.

// Shard a full 2D tensor into half along the split axis (cube -> vector vocabulary).
REGISTER_OP("tensor.aiv_shard")
    .set_op_category("CrossCoreOp")
    .set_description(
        "Cross the AIC->AIV boundary; halve the 2D tensor along the split axis (split=1/2), or preserve its "
        "shape (split=0)")
    .add_argument("tensor", "Tensor data to shard (TensorType, 2D)")
    .set_attr<int>("split")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceSplitReshapeTensor(args, kwargs, "tensor.aiv_shard", /*halve=*/true);
    });

// Gather a half 2D tensor back into full along the split axis (inverse of aiv_shard).
REGISTER_OP("tensor.aic_gather")
    .set_op_category("CrossCoreOp")
    .set_description(
        "Cross the AIV->AIC boundary; rejoin the 2D tensor along the split axis (split=1/2), or preserve its "
        "shape (split=0)")
    .add_argument("tensor", "Tensor data to gather (TensorType, 2D)")
    .set_attr<int>("split")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceSplitReshapeTensor(args, kwargs, "tensor.aic_gather", /*halve=*/false);
    });

}  // namespace ir
}  // namespace pypto
