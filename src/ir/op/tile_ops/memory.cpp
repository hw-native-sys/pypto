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
 * @file memory.cpp
 * @brief Memory tile operations (get_block_idx, load, store)
 *
 * This file implements memory operations for tile-level programming.
 * These operations handle data movement between tensors and unified buffers (tiles).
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
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/phase.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {

// Helper to get kwargs value with default (uses vector to preserve order)
template <typename T>
T GetKwarg(const std::vector<std::pair<std::string, std::any>>& kwargs, const std::string& key,
           const std::optional<T>& default_value = std::nullopt) {
  for (const auto& [k, v] : kwargs) {
    if (k == key) {
      return AnyCast<T>(v, "kwarg key: " + key);
    }
  }
  if (default_value) {
    return *default_value;
  }
  throw ValueError("Missing kwarg: " + key);
}

namespace {

/// Validate that every element of a window-geometry tuple is an integer scalar.
///
/// ``tile.load`` / ``tile.store`` declare each of offsets, shapes and valid_shape
/// as "TupleType of integer ScalarType", and nothing downstream re-derives that:
/// the window-read proofs in ``InferWindowReadValidShape`` are defined only over
/// integer scalars, so a non-scalar element makes every bounds obligation
/// *undecidable* rather than false — the negative-offset, valid-region-fits and
/// reads-past-the-end checks then pass silently and codegen lowers whatever the
/// element happens to reduce to (its last leaf, for a nested tuple). Reject it
/// here, at the operator boundary, on the same terms ``tensor.slice`` uses for
/// its own shape and offset tuples.
///
/// ``IsInt()`` (not ``IsIndexLike()``) is the bar because every integer width is
/// legitimate all the way down: ``EmitCastToIndex`` exists precisely to widen a
/// non-INDEX integer offset at the partition_view site.
///
/// ``role`` names the operand in the diagnostic using the spelling the DSL
/// exposes (``offset`` / ``shapes`` / ``valid_shape``), so the message points at
/// the argument the author actually wrote.
void ValidateIntScalarTupleElements(const MakeTuplePtr& tuple, const std::string& op_name, const char* role) {
  for (size_t i = 0; i < tuple->elements_.size(); ++i) {
    const ExprPtr& elem = tuple->elements_[i];
    CHECK(elem) << op_name << " " << role << " tuple element " << i << " must not be null";
    auto scalar_type = As<ScalarType>(elem->GetType());
    CHECK_SPAN(scalar_type, elem->span_) << op_name << " " << role << " tuple element " << i
                                         << " must be ScalarType, but got " << elem->GetType()->TypeName();
    CHECK_SPAN(scalar_type->dtype_.IsInt(), elem->span_)
        << op_name << " " << role << " tuple element " << i << " must have integer dtype, but got "
        << scalar_type->dtype_.ToString();
  }
}

// A packed tile counts byte carriers along BLayout's contiguous axis. Changing
// that axis must preserve logical rows/columns, not the raw carrier shape:
// row-major [M,K/2] becomes column-major [M/2,K]. PTOAS expands only the
// destination's packing axis when declaring the ISA tile.
void RetargetPackedFp4Geometry(DataType dtype, TileLayout source_layout, TileLayout target_layout,
                               std::vector<ExprPtr>& shape, TileView& view, const Span& span,
                               const std::string& op_name) {
  if (!dtype.IsPackedFp4() || source_layout == target_layout) return;
  CHECK_SPAN(shape.size() >= 2, span)
      << op_name << ": changing a packed FP4 packing axis requires at least two dimensions";
  const size_t old_axis = source_layout == TileLayout::col_major ? shape.size() - 2 : shape.size() - 1;
  const size_t new_axis = target_layout == TileLayout::col_major ? shape.size() - 2 : shape.size() - 1;
  auto convert = [&](std::vector<ExprPtr>& dims) {
    if (dims.empty()) return;
    auto two = std::make_shared<ConstInt>(2, DataType::INDEX, span);
    auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, span);
    CHECK_SPAN(DimensionsEqual(MakeFloorMod(dims[new_axis], two, span), zero), span)
        << op_name << ": packed FP4 layout conversion requires an even extent on the new packing axis";
    if (auto extent = As<ConstInt>(dims[new_axis])) {
      dims[new_axis] = std::make_shared<ConstInt>(extent->value_ / 2, extent->dtype(), span);
    } else {
      dims[new_axis] = MakeFloorDiv(dims[new_axis], two, span);
    }
    if (auto extent = As<ConstInt>(dims[old_axis])) {
      CHECK_SPAN(extent->value_ <= std::numeric_limits<int64_t>::max() / 2, span)
          << op_name << ": packed FP4 layout conversion extent overflows int64";
      dims[old_axis] = std::make_shared<ConstInt>(extent->value_ * 2, extent->dtype(), span);
    } else {
      dims[old_axis] = MakeMul(dims[old_axis], two, span);
    }
  };
  convert(shape);
  convert(view.valid_shape);
}

}  // namespace

TypePtr DeduceTileGetBlockIdxType(const std::vector<ExprPtr>& args,
                                  const std::vector<std::pair<std::string, std::any>>& kwargs,
                                  const std::string& op_name) {
  CHECK(args.size() == 0) << "The operator " << op_name << " requires no arguments, but got " << args.size();

  // get_block_idx returns INDEX scalar (maps to index type in PTO codegen,
  // consistent with offset arithmetic used in tile.load/tile.store)
  return std::make_shared<ScalarType>(DataType::INDEX);
}

TypePtr DeduceTileGetBlockNumType(const std::vector<ExprPtr>& args,
                                  const std::vector<std::pair<std::string, std::any>>& kwargs,
                                  const std::string& op_name) {
  CHECK(args.size() == 0) << "The operator " << op_name << " requires no arguments, but got " << args.size();

  // get_block_num returns INDEX scalar (same type as get_block_idx)
  return std::make_shared<ScalarType>(DataType::INDEX);
}

TypePtr DeduceTileGetSubblockIdxType(const std::vector<ExprPtr>& args,
                                     const std::vector<std::pair<std::string, std::any>>& kwargs,
                                     const std::string& op_name) {
  CHECK(args.size() == 0) << "The operator " << op_name << " requires no arguments, but got " << args.size();

  // get_subblock_idx returns INDEX scalar (maps to index type in PTO codegen)
  return std::make_shared<ScalarType>(DataType::INDEX);
}

TypePtr DeduceTileLoadType(const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs,
                           const std::string& op_name) {
  // load signature: (tensor, offsets_tuple, shapes_tuple, valid_shape_tuple)
  CHECK(args.size() == 4) << "The operator " << op_name
                          << " requires 4 arguments (tensor, offsets, shapes, valid_shape), but got "
                          << args.size();

  // First argument must be a tensor-shaped source. AsTensorTypeLike accepts
  // both plain TensorType and DistributedTensorType — the latter lets a kernel
  // locally load its own window slice (e.g. read back a signal cell after a
  // pld.system.wait barrier), mirroring tile.store's DistributedTensor dst.
  auto tensor_type = AsTensorTypeLike(args[0]->GetType());
  CHECK(tensor_type) << "The operator " << op_name
                     << " requires first argument to be a TensorType or DistributedTensorType, but got "
                     << args[0]->GetType()->TypeName();

  CHECK_SPAN(!tensor_type->tensor_view_ || !IsConvTensorLayout(tensor_type->tensor_view_->layout),
             args[0]->span_)
      << "tile.load from convolution GM requires a convolution tile";
  ValidateDmaInnerStride(tensor_type, args[0]->span_, op_name);

  // Second argument must be TupleType (offsets)
  auto offsets_tuple = As<MakeTuple>(args[1]);
  CHECK(offsets_tuple) << "The operator " << op_name
                       << " requires second argument to be a tuple (offsets), but got "
                       << args[1]->GetType()->TypeName();
  ValidateIntScalarTupleElements(offsets_tuple, op_name, "offset");

  // Third argument must be TupleType (shapes)
  auto shapes_tuple = As<MakeTuple>(args[2]);
  CHECK(shapes_tuple) << "The operator " << op_name
                      << " requires third argument to be a tuple (shapes), but got "
                      << args[2]->GetType()->TypeName();
  ValidateIntScalarTupleElements(shapes_tuple, op_name, "shapes");

  // Fourth argument must be TupleType (valid_shape)
  auto valid_shape_tuple = As<MakeTuple>(args[3]);
  CHECK(valid_shape_tuple) << "The operator " << op_name
                           << " requires fourth argument to be a tuple (valid shape), but got "
                           << args[3]->GetType()->TypeName();
  ValidateIntScalarTupleElements(valid_shape_tuple, op_name, "valid_shape");

  // Verify offsets, shapes and valid_shape have same number of dimensions
  CHECK(offsets_tuple->elements_.size() == shapes_tuple->elements_.size())
      << "The operator " << op_name
      << " requires offsets and shapes to have same number of dimensions, but got "
      << offsets_tuple->elements_.size() << " offsets and " << shapes_tuple->elements_.size() << " shapes";
  CHECK(valid_shape_tuple->elements_.size() == shapes_tuple->elements_.size())
      << "The operator " << op_name
      << " requires valid_shape and shapes to have the same number of dimensions, but got "
      << valid_shape_tuple->elements_.size() << " valid_shape and " << shapes_tuple->elements_.size()
      << " shapes";
  CHECK(shapes_tuple->elements_.size() > 0)
      << "The operator " << op_name << " requires at least one dimension, but got empty shapes tuple";

  // target_memory is optional: when absent, memory_space stays unresolved and
  // InferTileMemorySpace will pick it from consumer demand. Layout is deferred in
  // that case — the pass recomputes TileView via GetImplicitTileView once the
  // space is known.
  std::optional<MemorySpace> target_memory_opt;
  for (const auto& [k, v] : kwargs) {
    if (k == "target_memory") {
      target_memory_opt = AnyCast<MemorySpace>(v, "target_memory");
      break;
    }
  }
  CHECK_SPAN(target_memory_opt != MemorySpace::Scaling, args[0]->span_)
      << "tile.load cannot target Scaling. Load into Mat, then use tile.move to Scaling.";
  const bool is_mx_load =
      tensor_type->tensor_view_.has_value() && IsMxTensorLayout(tensor_type->tensor_view_->layout);
  if (is_mx_load) {
    CHECK(tensor_type->dtype_ == DataType::FP8E8M0 || tensor_type->dtype_ == DataType::UINT8)
        << "The operator " << op_name << " of an MX-layout tensor requires FP8E8M0 or UINT8 dtype, but got "
        << tensor_type->dtype_.ToString();
    if (tensor_type->tensor_view_->layout == TensorLayout::MX_B_DN) {
      CHECK_SPAN(tensor_type->dtype_ == DataType::FP8E8M0 && tensor_type->shape_.size() == 2, args[0]->span_)
          << "MX_B_DN tile.load requires a rank-2 FP8E8M0 source";
    }
    // MX has two valid representations at this boundary. Before pass 16,
    // DSL/type inference sees the logical rank-2 view. After
    // BlockMxScaleTensorViews, verification and printer round-trips see the
    // canonical physical rank-5 view. The pass owns MX blocking and offset
    // proofs; this operator-level code keeps only structural/type safety.
    if (tensor_type->shape_.size() == 2) {
      CHECK(shapes_tuple->elements_.size() == 2)
          << "The operator " << op_name << " of an MX-layout tensor requires a 2D load window, got rank "
          << shapes_tuple->elements_.size();
      CHECK(valid_shape_tuple->elements_.size() == 2)
          << "The operator " << op_name << " of an MX-layout tensor requires 2D valid_shape, got rank "
          << valid_shape_tuple->elements_.size();
      const TensorView& source_view = *tensor_type->tensor_view_;
      const auto packed_stride =
          tensor_view_semantics::BuildLogicalStridesFromLayout(tensor_type->shape_, source_view.layout);
      CHECK(source_view.stride.empty() ||
            tile_view_semantics::ShapeExprListsEquivalent(source_view.stride, packed_stride))
          << "The operator " << op_name
          << " of an MX-layout tensor only supports packed 2D sources; strided sources are not supported";
      // Pass 16 validates static/fractal-aligned extents and proves both
      // constant and symbolic offsets while converting this logical view.
    } else {
      // A rank other than 2 can only be the physical result of pass 16. Keep
      // this validation here because deserialized or hand-built IR may bypass
      // the pass; generic codegen must never receive a malformed rank-5 MX
      // window.
      CHECK_SPAN(tensor_type->shape_.size() == 5, args[0]->span_)
          << "The operator " << op_name
          << " of an MX-layout tensor requires rank 2 before pass 16 or rank 5 after it, got rank "
          << tensor_type->shape_.size();
      CHECK_SPAN(tensor_view_semantics::IsBlockedMxShape(tensor_type->shape_), args[0]->span_)
          << "The operator " << op_name
          << " of a blocked MX-layout tensor requires tensor shape "
             "[1, positive block count, positive group count, 16, 2] with static dimensions";
      CHECK_SPAN(offsets_tuple->elements_.size() == 5 && shapes_tuple->elements_.size() == 5 &&
                     valid_shape_tuple->elements_.size() == 5,
                 args[0]->span_)
          << "The operator " << op_name
          << " of a blocked MX-layout tensor requires rank-5 offsets/shapes/valid_shape, got "
          << offsets_tuple->elements_.size() << "/" << shapes_tuple->elements_.size() << "/"
          << valid_shape_tuple->elements_.size();
      auto is_const_zero = [](const ExprPtr& expr) {
        auto value = As<ConstInt>(expr);
        return value && value->value_ == 0;
      };
      CHECK_SPAN(is_const_zero(offsets_tuple->elements_[0]) && is_const_zero(offsets_tuple->elements_[3]) &&
                     is_const_zero(offsets_tuple->elements_[4]),
                 args[1]->span_)
          << "The operator " << op_name
          << " of a blocked MX-layout tensor requires offsets [0, block offset, group offset, 0, 0]";
      CHECK_SPAN(tensor_view_semantics::IsBlockedMxShape(shapes_tuple->elements_), args[2]->span_)
          << "The operator " << op_name
          << " of a blocked MX-layout tensor requires shapes "
             "[1, positive block count, positive group count, 16, 2] with static dimensions";
      CHECK_SPAN(tile_view_semantics::ShapeExprListsEquivalent(valid_shape_tuple->elements_,
                                                               shapes_tuple->elements_),
                 args[3]->span_)
          << "The operator " << op_name
          << " of a blocked MX-layout tensor requires physical valid_shape to equal shapes";
    }
    // MX cube scale loads are Mat-only (TLoadMxCube*). The public load builder
    // normalizes an omitted target to Mat; raw tile.load IR must carry that
    // explicit Mat target.
    CHECK_SPAN(target_memory_opt.has_value() && *target_memory_opt == MemorySpace::Mat, args[0]->span_)
        << "The operator " << op_name << " of an MX-layout tensor requires target_memory=MemorySpace.Mat";
  }
  // Nz/Zn layout: only chosen when target_memory is known. If it is absent,
  // the default-constructed view is kept and InferTileMemorySpace rebuilds it
  // once the memory space is resolved.
  //
  // Source-DN equivalence (RFC #1300 §3.3 + P6): a DN-tagged source tensor
  // describes the same physical bytes as the canonical-pair ND view, so
  // ``tile.load`` of a DN source produces the transposed (ZN) Mat layout.
  // A transposed matmul operand is realised by a zero-copy ``tile.transpose_view``
  // at the matmul site, not by the load.
  bool source_is_dn = tensor_type->tensor_view_.value_or(TensorView{}).layout == TensorLayout::DN;
  TileView tile_view;
  if (is_mx_load) {
    // A5 TLoadMxCubeCheck: MX_A_* → row-major ZZ (SFractal=32); MX_B_* → col-major NN.
    const bool is_mx_b = tensor_type->tensor_view_->layout == TensorLayout::MX_B_NN ||
                         tensor_type->tensor_view_->layout == TensorLayout::MX_B_DN;
    if (is_mx_b) {
      tile_view.blayout = TileLayout::col_major;
      tile_view.slayout = TileLayout::col_major;
    } else {
      tile_view.blayout = TileLayout::row_major;
      tile_view.slayout = TileLayout::row_major;
    }
    tile_view.fractal = tile_view_semantics::kMXScaleFractal;
  } else if (target_memory_opt.has_value() && *target_memory_opt == MemorySpace::Mat) {
    tile_view.blayout = TileLayout::col_major;
    tile_view.slayout = TileLayout::row_major;
    if (source_is_dn) {
      std::swap(tile_view.blayout, tile_view.slayout);
    }
    // A single-row 2-D Mat operand (cube GEMV lhs / bias) is an ND row
    // vector, not the NZ fractal used by multi-row matmul operands. PTO-ISA
    // declares it as Tile<Mat, 1, K, BLayout::RowMajor, ...,
    // SLayout::NoneBox>; that pair routes the Mat->Left move through the
    // rows==1 vector path instead of the regular extraction path, whose row
    // alignment excludes M=1. In a rank-3+ Mat load, shape[0] is a batch
    // dimension, so keep the canonical NZ view.
    const auto& shape = shapes_tuple->elements_;
    if (shape.size() == 2) {
      const ExprPtr& row_dim = source_is_dn ? shape[1] : shape[0];
      if (auto rows = As<ConstInt>(row_dim); rows && rows->value_ == 1) {
        tile_view.blayout = TileLayout::row_major;
        tile_view.slayout = TileLayout::none_box;
      }
    }
    // Column vector: independent of the destination, and in particular still
    // true when `target_memory` is absent. This arm used to sit inside the
    // `has_value()` branch, so an unset load of an [N, 1] tile kept the default
    // row_major -- an explicit claim contradicting InferImplicitTileLayoutFromShape,
    // which makes it col_major. Because the two disagreed the view could not
    // canonicalize away, and a downstream row_expand_add read the wrong layout.
    //
    // Derive the layout from the shared helper rather than re-deriving it here.
    // A hand-rolled `shape.back() == 1` test agrees with the helper only on a
    // rank-2 shape whose rows exceed one, and diverges on exactly the shapes
    // the helper excludes: a `[1, 1]` tile (the helper needs rows > 1 for a
    // column to mean anything) and any rank != 2 shape ending in 1. On those
    // the stamp was an explicit col_major the helper contradicts, so it could
    // not canonicalize away and rode into codegen, where `pto.alloc_tile`
    // rejects a col-major none_box tile whose column byte size
    // (rows * sizeof(dtype)) is not 32-byte aligned -- 4 bytes for a one-row
    // FP32 carrier. Routing both through one helper is what keeps them from
    // drifting again.
  } else {
    // FP4 pairs are packed along the declared GM contiguous axis. A carrier
    // width of one is still two logical values and must not trigger the
    // ordinary column-vector heuristic. DN explicitly packs the row axis.
    tile_view.blayout = tensor_type->dtype_.IsPackedFp4()
                            ? (source_is_dn ? TileLayout::col_major : TileLayout::row_major)
                            : tile_view_semantics::InferImplicitTileLayoutFromShape(shapes_tuple->elements_);
  }

  // Build tile shape from shapes tuple (always in source-tensor coordinates).
  std::vector<ExprPtr> tile_shape(shapes_tuple->elements_.begin(), shapes_tuple->elements_.end());

  // A load copies the source into a fresh tile, so only the valid extent is read:
  // the destination tile may deliberately overhang the source (that is what makes
  // a ragged tail expressible), but the bytes actually read must exist and must
  // be real data. Intersecting with the source valid region enforces both, and
  // rejects a valid_shape request that provably reads past the source. clamp=True
  // narrows such a request to the source edge instead of rejecting it.
  //
  // As with tensor.slice, the rule needs the window to be a rectangle in source
  // coordinates. A lower-rank window (e.g. a 2D tile out of a 3D tensor) is a
  // reinterpreting read whose dim correspondence is not this rectangle, so it
  // keeps the valid_shape it was given.
  if (tile_shape.size() == tensor_type->shape_.size()) {
    tile_view.valid_shape = InferWindowReadValidShape({
        /*source_physical=*/tensor_type->shape_,
        /*source_valid=*/GetEffectiveTensorValidShape(*tensor_type),
        /*offsets=*/offsets_tuple->elements_,
        /*window=*/tile_shape,
        /*requested_valid=*/valid_shape_tuple->elements_,
        /*kind=*/WindowReadKind::kClampedWindow,
        /*clamp=*/GetKwargOr<bool>(kwargs, "clamp", false),
        /*op_name=*/op_name,
        /*bounds_remedy=*/
        "Pass clamp=True -- pl.load(x, offsets, shapes, clamp=True) -- to narrow the read to the "
        "source edge instead",
        /*span=*/args[0]->span_,
    });
  } else {
    tile_view.valid_shape = valid_shape_tuple->elements_;
  }

  // Optional GM cache-access policy. Absent = the caller stated none; an
  // explicit kDefault is distinct from absence and out-ranks a scope-level
  // declaration downstream. Range-checked here, at the op boundary, for the
  // same reason `atomic` is: the DSL types it as CachePolicy, but the text
  // parser and hand-built or deserialized IR can hand over any int, and an
  // unknown one would otherwise surface at codegen with no context.
  const int cache = GetKwarg<int>(kwargs, "cache", static_cast<int>(CachePolicy::kDefault));
  CHECK(IsValidCachePolicy(cache)) << "The operator " << op_name << " has invalid CachePolicy value "
                                   << cache;

  RetargetPackedFp4Geometry(tensor_type->dtype_, source_is_dn ? TileLayout::col_major : TileLayout::row_major,
                            tile_view.blayout, tile_shape, tile_view, args[0]->span_, op_name);

  // Return TileType with same dtype as tensor and TileView containing valid_shape.
  // When target_memory is specified, write it into memory_space_ so the constructed
  // type is internally coherent (tile_view layout and memory_space agree). This
  // lets CanonicalizeTileViewInPlace collapse the explicit Mat-style view to
  // nullopt against the matching implicit, giving a unique canonical encoding
  // that round-trips through print/parse.
  return std::make_shared<TileType>(tile_shape, tensor_type->dtype_, std::nullopt, tile_view,
                                    target_memory_opt);
}

// TMovToFb copies one row of packed 64-bit channel parameters. FPC
// addresses the buffer in 128-byte units.
void ValidateFixpipeScaleTile(const TileTypePtr& scale, const Span& span, const std::string& op_name) {
  CHECK_SPAN(scale && scale->shape_.size() == 2 &&
                 (scale->dtype_ == DataType::UINT64 || scale->dtype_ == DataType::INT64),
             span)
      << op_name << " requires a 2D UINT64 or INT64 FIXPIPE scale tile";
  const auto rows = As<ConstInt>(scale->shape_[0]);
  const auto cols = As<ConstInt>(scale->shape_[1]);
  CHECK_SPAN(rows && rows->value_ == 1 && cols && cols->value_ >= 16 && cols->value_ <= 512 &&
                 cols->value_ % 16 == 0,
             span)
      << op_name << " requires FIXPIPE scale shape [1, N] with N a multiple of 16 in [16, 512]";
  const auto view = tile_view_semantics::GetEffectiveTileView(*scale);
  const auto valid_rows = As<ConstInt>(view.valid_shape[0]);
  CHECK_SPAN(view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box && valid_rows &&
                 valid_rows->value_ == 1,
             span)
      << op_name << " requires a row-major FIXPIPE scale tile with one valid row";
}

bool SupportsA5FixpipeScale(DataType src, DataType dst, bool to_gm) {
  const bool narrow =
      dst == DataType::INT8 || dst == DataType::UINT8 || dst == DataType::FP16 || dst == DataType::BF16;
  return (src == DataType::INT32 && narrow) ||
         (src == DataType::FP32 &&
          (narrow || dst == DataType::HF8 || dst == DataType::FP8E4M3FN || (to_gm && dst == DataType::FP32)));
}

namespace {

void ValidateFixpipeAcc(const TileTypePtr& acc, const Span& span, const std::string& op_name) {
  CHECK_SPAN(acc && acc->shape_.size() == 2 && acc->GetMemorySpace() == MemorySpace::Acc, span)
      << op_name << " requires a 2D Acc source tile";
  const auto acc_view = tile_view_semantics::GetEffectiveTileView(*acc);
  CHECK_SPAN(acc_view.blayout == TileLayout::col_major && acc_view.slayout == TileLayout::row_major &&
                 acc_view.fractal == tile_view_semantics::kAccFractal,
             span)
      << op_name << " requires the NZ Acc layout";
}

}  // namespace

void ValidateFixpipeVectorWriteback(const TileTypePtr& acc, const TileTypePtr& scale, DataType dtype,
                                    bool to_gm, const Span& span, const std::string& op_name,
                                    std::optional<int64_t> window_end) {
  ValidateFixpipeAcc(acc, span, op_name);
  CHECK_SPAN(scale && scale->GetMemorySpace() == MemorySpace::Scaling, span)
      << op_name << " requires a FIXPIPE scale tile in Mem.Scaling. Move the Mat scale to Mem.Scaling first.";
  ValidateFixpipeScaleTile(scale, span, op_name);
  const auto acc_view = tile_view_semantics::GetEffectiveTileView(*acc);
  const auto scale_view = tile_view_semantics::GetEffectiveTileView(*scale);
  const auto acc_cols = As<ConstInt>(acc->shape_[1]);
  const auto valid_cols = As<ConstInt>(acc_view.valid_shape[1]);
  const auto scale_cols = As<ConstInt>(scale_view.valid_shape[1]);
  if (window_end) {
    CHECK_SPAN(scale_cols && *window_end <= scale_cols->value_, span)
        << op_name << " scale tile must cover the destination window from index_col";
  } else {
    CHECK_SPAN(AreExprsEqual(acc_view.valid_shape[1], scale_view.valid_shape[1]) ||
                   (scale_cols && ((valid_cols && valid_cols->value_ <= scale_cols->value_) ||
                                   (acc_cols && acc_cols->value_ <= scale_cols->value_))),
               span)
        << op_name << " requires at least one valid scale word per valid Acc column";
  }

  // The 910 Mat per-column form also supports a packed INT32-to-INT16 shift.
  const bool packed_mat_shift = !to_gm && acc->dtype_ == DataType::INT32 && dtype == DataType::INT16;
  CHECK_SPAN(SupportsA5FixpipeScale(acc->dtype_, dtype, to_gm) || packed_mat_shift, span)
      << op_name << " does not support FIXPIPE vector pre-quantization from " << acc->dtype_.ToString()
      << " to " << dtype.ToString();
}

void ValidateFixpipeMatWriteback(const TileTypePtr& acc, const ExprPtr& scale_operand, DataType dtype,
                                 const Span& span, const std::string& op_name) {
  if (scale_operand) {
    ValidateFixpipeVectorWriteback(acc, As<TileType>(scale_operand->GetType()), dtype, /*to_gm=*/false, span,
                                   op_name);
  } else {
    ValidateFixpipeAcc(acc, span, op_name);
  }
  const auto rows = As<ConstInt>(acc->shape_[0]);
  const auto cols = As<ConstInt>(acc->shape_[1]);
  const int64_t col_align = dtype.GetBit() == 8 ? 32 : 16;
  CHECK_SPAN(rows && rows->value_ > 0 && rows->value_ % 16 == 0 && cols && cols->value_ > 0 &&
                 cols->value_ % col_align == 0,
             span)
      << op_name << " requires an NZ Mat result with rows aligned to 16 and columns aligned to " << col_align;
  const auto acc_view = tile_view_semantics::GetEffectiveTileView(*acc);
  if (scale_operand) {
    const auto scale = As<TileType>(scale_operand->GetType());
    const auto valid_cols = As<ConstInt>(acc_view.valid_shape[1]);
    const auto scale_cols = As<ConstInt>(scale->shape_[1]);
    const int64_t read_cols =
        valid_cols ? ((valid_cols->value_ + col_align - 1) / col_align) * col_align : cols->value_;
    // NZ writes round the column extent up to a destination fractal and
    // use the physical row pitch when reading the accumulator.
    CHECK_SPAN(scale_cols->value_ >= read_cols, scale_operand->span_)
        << op_name << " requires physical scale capacity for the entire NZ column fractal";
  }
  CHECK_SPAN(acc_view.compact == CompactMode::null || AreExprsEqual(acc_view.valid_shape[0], acc->shape_[0]),
             span)
      << op_name << " requires a noncompact Acc or fully valid Acc rows for an NZ Mat result";
}

namespace {
TypePtr DeduceFixpipeMoveType(const TileTypePtr& acc, const ExprPtr& scale_operand, DataType dtype,
                              TileLayout blayout, TileLayout slayout, const Span& span,
                              const std::string& op_name) {
  if (slayout == TileLayout::none_box) {
    CHECK_SPAN(blayout == TileLayout::row_major || blayout == TileLayout::col_major, span)
        << op_name << " requires a row-major or column-major unboxed Mat layout";
    if (scale_operand) {
      ValidateFixpipeVectorWriteback(acc, As<TileType>(scale_operand->GetType()), dtype, false, span,
                                     op_name);
    } else {
      ValidateFixpipeAcc(acc, span, op_name);
    }
    const auto pitch = As<ConstInt>(acc->shape_[blayout == TileLayout::row_major ? 1 : 0]);
    const auto source_view = tile_view_semantics::GetEffectiveTileView(*acc);
    const bool full_rows = AreExprsEqual(source_view.valid_shape[0], acc->shape_[0]);
    CHECK_SPAN(
        full_rows || (source_view.compact == CompactMode::null && As<ConstInt>(source_view.valid_shape[0])),
        span)
        << op_name << " requires full or statically known noncompact Acc rows for unboxed writeback";
    CHECK_SPAN(
        dtype.GetBit() > 0 && pitch && pitch->value_ > 0 && pitch->value_ % (256 / dtype.GetBit()) == 0, span)
        << op_name << " requires a positive 32-byte-aligned unboxed Mat pitch";
  } else {
    CHECK_SPAN(blayout == TileLayout::col_major && slayout == TileLayout::row_major, span)
        << op_name << " requires NZ, ND, or DN Mat layout";
    ValidateFixpipeMatWriteback(acc, scale_operand, dtype, span, op_name);
  }
  auto view = tile_view_semantics::GetImplicitTileView(acc->shape_, MemorySpace::Mat);
  view.blayout = blayout;
  view.slayout = slayout;
  view.valid_shape = GetValidShape(acc);
  return std::make_shared<TileType>(acc->shape_, dtype, std::nullopt, view, MemorySpace::Mat);
}

}  // namespace

void ValidateConvStore(const Span& span, const TileType& tile, const TensorType& dst, const TensorView& view,
                       const MakeTuple& offsets, const std::vector<ExprPtr>& sizes) {
  const auto layout = view.layout;
  const bool nhwc = layout == TensorLayout::NHWC;
  const bool blocked = layout == TensorLayout::NC1HWC0;
  const bool depth = layout == TensorLayout::NCDHW;
  const size_t rank = blocked || depth ? 5 : 4;
  CHECK_SPAN(tile.GetMemorySpace() == MemorySpace::Acc, span)
      << "Convolution GM writeback requires an Acc source";
  CHECK_SPAN(dst.shape_.size() == rank && sizes.size() == rank && offsets.elements_.size() == rank, span)
      << "Expected rank-" << rank << " shape, partition and offsets for " << TensorLayoutToString(layout);
  const auto strides =
      view.stride.empty() ? tensor_view_semantics::BuildRowMajorStrides(dst.shape_) : view.stride;
  CHECK_SPAN(strides.size() == rank, span) << "Convolution GM tensor stride count must match its rank";
  CHECK_SPAN(IsConstValue(strides.back(), 1) || IsConstValue(sizes.back(), 1), span)
      << "Convolution TSTORE requires unit stride along the transferred inner dimension";
  const auto valid = tile_view_semantics::GetEffectiveTileView(tile).valid_shape;
  CHECK_SPAN(tile.shape_.size() == 2, span) << "Convolution TSTORE requires a matrix Acc source";
  const auto physical_rows = As<ConstInt>(tile.shape_[0]);
  const auto physical_cols = As<ConstInt>(tile.shape_[1]);
  CHECK_SPAN(physical_rows && physical_cols && physical_rows->value_ > 0 && physical_rows->value_ <= 65535 &&
                 physical_cols->value_ > 0 && physical_cols->value_ <= 4095 &&
                 physical_cols->value_ % 16 == 0,
             span)
      << "Convolution TSTORE needs static Acc rows in [1, 65535] and columns divisible by 16 in [16, 4095]";

  for (size_t axis = 0; axis < rank; ++axis) {
    const auto size = As<ConstInt>(sizes[axis]);
    const auto parent = As<ConstInt>(dst.shape_[axis]);
    const auto offset = As<ConstInt>(offsets.elements_[axis]);
    CHECK_SPAN((!size || size->value_ > 0) && (!offset || offset->value_ >= 0) &&
                   (!parent || !size ||
                    (size->value_ <= parent->value_ &&
                     (!offset || offset->value_ <= parent->value_ - size->value_))),
               span)
        << "Convolution TSTORE partition exceeds the GM tensor at axis " << axis;
  }

  const size_t h = depth ? 3 : (nhwc ? 1 : 2);
  const size_t w = h + 1;
  const size_t c = nhwc ? 3 : 1;
  const auto spatial = tensor_view_semantics::MakeIndexMul(sizes[h], sizes[w]);
  const auto rows = tensor_view_semantics::MakeIndexMul(sizes[0], spatial);
  auto cols = sizes[c];
  const bool single_batch = IsConstValue(sizes[0], 1);
  if (nhwc) {
    // FIXPIPE advances one pixel stride per Acc row, including at H and N boundaries.
    CHECK_SPAN(IsConstValue(sizes[h], 1) ||
                   AreExprsEqual(strides[h], tensor_view_semantics::MakeIndexMul(sizes[w], strides[w])),
               span)
        << "Multi-row NHWC stores must span the full GM width at the destination pixel stride";
    CHECK_SPAN(
        single_batch || AreExprsEqual(strides[0], tensor_view_semantics::MakeIndexMul(spatial, strides[w])),
        span)
        << "Multi-batch NHWC stores need contiguous spatial planes at the destination pixel stride";
  } else if (blocked) {
    const auto c0 = As<ConstInt>(sizes[4]);
    const int64_t block = dst.dtype_ == DataType::INT32 ? 16 : tensor_view_semantics::NzC0Elems(dst.dtype_);
    CHECK_SPAN(c0 && (c0->value_ == block || (dst.dtype_ == DataType::FP32 && c0->value_ == 16)) &&
                   AreExprsEqual(sizes[4], dst.shape_[4]) && IsConstValue(offsets.elements_[4], 0),
               span)
        << "NC1HWC0 TSTORE requires complete channel blocks at C0 offset zero";
    CHECK_SPAN(AreExprsEqual(strides[w], sizes[4]) &&
                   (IsConstValue(sizes[h], 1) ||
                    AreExprsEqual(strides[h], tensor_view_semantics::MakeIndexMul(sizes[w], sizes[4]))),
               span)
        << "NC1HWC0 TSTORE writes contiguous spatial positions within each channel block";
    CHECK_SPAN(
        single_batch || (IsConstValue(sizes[c], 1) &&
                         AreExprsEqual(strides[0], tensor_view_semantics::MakeIndexMul(spatial, sizes[4]))),
        span)
        << "Multi-batch NC1HWC0 TSTORE requires contiguous batches of one channel block";
    cols = tensor_view_semantics::MakeIndexMul(cols, sizes[4]);
  } else {
    CHECK_SPAN(!depth || IsConstValue(sizes[2], 1), span)
        << "NCDHW TSTORE selects one depth slice per partition";
    CHECK_SPAN(single_batch || (AreExprsEqual(strides[h], sizes[w]) && AreExprsEqual(strides[0], spatial)),
               span)
        << "Multi-batch channel-first TSTORE needs full-width, contiguous batch rows per channel";
  }
  CHECK_SPAN(valid.size() == 2 && AreExprsEqual(valid[0], rows) && AreExprsEqual(valid[1], cols), span)
      << "Convolution GM partition must match the valid Acc rows and channels";
}

TypePtr DeduceTileStoreType(const std::vector<ExprPtr>& args,
                            const std::vector<std::pair<std::string, std::any>>& kwargs,
                            const std::string& op_name) {
  CHECK(args.size() >= 3 && args.size() <= 5)
      << "The operator " << op_name
      << " requires tile, offsets, output_tensor, an optional partition shape and optional FIXPIPE controls";

  // First argument must be TileType
  auto tile_type = As<TileType>(args[0]->GetType());
  CHECK(tile_type) << "The operator " << op_name << " requires first argument to be a TileType, but got "
                   << args[0]->GetType()->TypeName();

  // Second argument must be TupleType (offsets)
  auto offsets_tuple = As<MakeTuple>(args[1]);
  CHECK(offsets_tuple) << "The operator " << op_name
                       << " requires second argument to be a tuple (offsets), but got "
                       << args[1]->GetType()->TypeName();
  ValidateIntScalarTupleElements(offsets_tuple, op_name, "offset");

  // Third argument must be the output tensor. AsTensorTypeLike accepts both
  // plain TensorType and DistributedTensorType — the latter is needed for the
  // local operation on DistributedTensor.
  auto output_tensor_type = AsTensorTypeLike(args[2]->GetType());
  CHECK(output_tensor_type)
      << "The operator " << op_name
      << " requires third argument to be a TensorType or DistributedTensorType, but got "
      << args[2]->GetType()->TypeName();
  ValidateDmaInnerStride(output_tensor_type, args[2]->span_, op_name);
  const auto& dst_view = output_tensor_type->tensor_view_;
  const bool conv = dst_view && IsConvTensorLayout(dst_view->layout);
  if (conv) {
    const auto sizes = args.size() > 3 ? As<MakeTuple>(args[3]) : nullptr;
    ValidateConvStore(args[2]->span_, *tile_type, *output_tensor_type, *dst_view, *offsets_tuple,
                      sizes ? sizes->elements_ : output_tensor_type->shape_);
  }
  // MX scale tensors are written in their logical 2-D coordinates here. The
  // LegalizeMxScaleTensorViews validates alignment while preserving these
  // coordinates; PTOAS v0.74 constructs the packed physical SFractal descriptor.
  // Validate the hardware-facing source contract here so malformed authored
  // stores remain user errors rather than surfacing as pass/codegen invariants.
  if (output_tensor_type->tensor_view_ && IsMxTensorLayout(output_tensor_type->tensor_view_->layout)) {
    const TensorLayout destination_layout = output_tensor_type->tensor_view_->layout;
    CHECK_SPAN(destination_layout != TensorLayout::MX_B_DN, args[2]->span_)
        << "MX_B_DN is a GM source layout for tile.load";
    CHECK_SPAN(destination_layout != TensorLayout::MX_A_ND, args[2]->span_)
        << "tile.store does not support an MX_A_ND destination: MX_A_ND describes the GM-to-Mat "
           "scale-load conversion only; store row-major scales through an ND tensor instead";
    const TileView source_view = tile_view_semantics::GetEffectiveTileView(*tile_type);
    CHECK_SPAN(tile_type->dtype_ == DataType::FP8E8M0, args[0]->span_)
        << "The operator " << op_name << " into an MX-layout tensor requires an FP8E8M0 source tile, but got "
        << tile_type->dtype_.ToString();
    CHECK_SPAN(source_view.fractal == tile_view_semantics::kMXScaleFractal, args[0]->span_)
        << "The operator " << op_name << " into an MX-layout tensor requires a fractal-32 source tile";

    const bool is_a = destination_layout == TensorLayout::MX_A_ZZ;
    const TileLayout required_layout = is_a ? TileLayout::row_major : TileLayout::col_major;
    CHECK_SPAN(source_view.blayout == required_layout && source_view.slayout == required_layout,
               args[0]->span_)
        << "The operator " << op_name << " requires source "
        << (is_a ? "row_major/row_major/32" : "col_major/col_major/32") << " for "
        << TensorLayoutToString(destination_layout) << " destination";

    CHECK_SPAN(source_view.valid_shape.size() == 2, args[0]->span_)
        << "The operator " << op_name << " into an MX-layout tensor requires a 2D source tile";
    auto rows = As<ConstInt>(source_view.valid_shape[0]);
    auto cols = As<ConstInt>(source_view.valid_shape[1]);
    CHECK_SPAN(rows && cols && rows->value_ > 0 && cols->value_ > 0, args[0]->span_)
        << "The operator " << op_name
        << " into an MX-layout tensor requires static positive source valid dimensions";
    const int64_t row_alignment =
        is_a ? tile_view_semantics::kMXSFractalRows : tile_view_semantics::kMXSFractalCols;
    const int64_t col_alignment =
        is_a ? tile_view_semantics::kMXSFractalCols : tile_view_semantics::kMXSFractalRows;
    CHECK_SPAN(rows->value_ % row_alignment == 0 && cols->value_ % col_alignment == 0, args[0]->span_)
        << "The operator " << op_name << " requires complete " << row_alignment << "x" << col_alignment
        << " MX scale boxes, but got source valid shape [" << rows->value_ << ", " << cols->value_ << "]";
  }

  MakeTuplePtr shapes_tuple;
  const auto runtime_scale = args.size() > 3 ? As<ScalarType>(args.back()->GetType()) : nullptr;
  if (runtime_scale) {
    const auto dtype = runtime_scale->dtype_;
    CHECK_SPAN(dtype == DataType::FP32 || dtype == DataType::INT64 || dtype == DataType::UINT64,
               args.back()->span_)
        << op_name << " requires an FP32 multiplier or an INT64/UINT64 control word";
    CHECK_SPAN(!GetOptionalDoubleKwarg(kwargs, "pre_quant"), args.back()->span_)
        << op_name << " cannot combine literal and runtime scalar scales";
  }
  const auto scale = args.size() > 3 ? As<TileType>(args.back()->GetType()) : nullptr;
  const size_t data_args = args.size() - static_cast<size_t>(runtime_scale || scale);
  CHECK(data_args == 3 || data_args == 4) << op_name << " expects at most one store partition shape";
  if (data_args == 4) {
    shapes_tuple = As<MakeTuple>(args[3]);
    CHECK(shapes_tuple)
        << "The operator " << op_name
        << " requires optional 4th argument to be a shapes tuple (MakeTuple) or a FIXPIPE scale tile";
    CHECK(!shapes_tuple->elements_.empty())
        << "The operator " << op_name << " requires non-empty shapes tuple when provided";
    ValidateIntScalarTupleElements(shapes_tuple, op_name, "shapes");
    CHECK(shapes_tuple->elements_.size() == offsets_tuple->elements_.size())
        << "The operator " << op_name
        << " requires shapes and offsets to have the same number of dimensions, but got "
        << shapes_tuple->elements_.size() << " shapes and " << offsets_tuple->elements_.size() << " offsets";
  }

  if (scale) {
    const auto layout = dst_view ? dst_view->layout : TensorLayout::ND;
    const bool nd = layout == TensorLayout::ND;
    const size_t rank = output_tensor_type->shape_.size();
    CHECK_SPAN(
        (nd || layout == TensorLayout::NZ || conv) && rank >= 2 && offsets_tuple->elements_.size() == rank,
        args[2]->span_)
        << op_name
        << " with a FIXPIPE scale requires an ND matrix window, an NZ destination, or a convolution tensor";
    if (conv) {
      CHECK_SPAN(GetIntKwarg(kwargs, "atomic", 0) == 0 && GetIntKwarg(kwargs, "st_phase", 0) == 0 &&
                     GetIntKwarg(kwargs, "cache", 0) == 0,
                 args.back()->span_)
          << op_name << " cannot combine a convolution FIXPIPE scale tile with atomic, st_phase, or cache";
    }
    if (nd && shapes_tuple) {
      // TStoreAccNz2nd drains exactly one matrix. Leading batch offsets choose
      // its location, while the partition dimensions must match the Acc valid area.
      const auto valid = tile_view_semantics::GetEffectiveTileView(*tile_type).valid_shape;
      for (size_t axis = 0; axis < rank; ++axis) {
        const auto& size = shapes_tuple->elements_[axis];
        const auto count = As<ConstInt>(size);
        CHECK_SPAN(axis + 2 < rank ? count && count->value_ == 1
                                   : valid.size() == 2 && AreExprsEqual(size, valid[axis + 2 - rank]),
                   size->span_)
            << op_name << " FIXPIPE ND partition must describe one matrix matching the Acc valid shape";
      }
    }
    CHECK_SPAN(!GetOptionalDoubleKwarg(kwargs, "pre_quant"), args.back()->span_)
        << op_name << " cannot combine a FIXPIPE scale tile with scalar pre_quant";
    ValidateFixpipeVectorWriteback(tile_type, scale, output_tensor_type->dtype_, /*to_gm=*/true,
                                   args[0]->span_, op_name);
  }
  // Optional atomic-add combine mode (split-K accumulation into GM). Absent =
  // AtomicType::kNone (plain overwrite store).
  int atomic = GetKwarg<int>(kwargs, "atomic", 0);
  CHECK(atomic == static_cast<int>(AtomicType::kNone) || atomic == static_cast<int>(AtomicType::kAdd))
      << "The operator " << op_name
      << " atomic kwarg must be AtomicType.None_ or AtomicType.Add, but got int " << atomic;
  if (atomic == static_cast<int>(AtomicType::kAdd)) {
    const DataType& dt = output_tensor_type->dtype_;
    // Atomic combination occurs in the GM destination dtype after conversion.
    // The architecture-specific BF16 cases are checked by AtomicAddDtypeValid.
    CHECK(IsAtomicAddDtype(dt))
        << "The operator " << op_name
        << " with atomic=AtomicType.Add requires an fp32/bf16/fp16/int32/int16/int8 destination tensor "
           "(hardware atomic-add dtypes), but got "
        << dt.ToString();
  }

  const int cache = GetKwarg<int>(kwargs, "cache", 0);
  CHECK(IsValidCachePolicy(cache)) << "The operator " << op_name << " has invalid CachePolicy value "
                                   << cache;
  CHECK(cache != static_cast<int>(CachePolicy::kNotAllocKeep) &&
        cache != static_cast<int>(CachePolicy::kNotAllocDrop))
      << "tile.store does not support load-only CachePolicy.NOT_ALLOC_KEEP/NOT_ALLOC_DROP";
  const int st_phase = GetKwarg<int>(kwargs, "st_phase", static_cast<int>(STPhase::kUnspecified));
  CHECK(IsValidSTPhase(st_phase))
      << "The operator " << op_name
      << " requires st_phase to be STPhase.Unspecified, STPhase.Partial, or STPhase.Final, but got int "
      << st_phase;

  // ---- Valid-region union -------------------------------------------------
  // A store writes into the destination tensor, so the tensor it returns holds
  // what that tensor already held plus the region just written.
  const std::vector<ExprPtr>& dest_shape = output_tensor_type->shape_;
  const size_t dest_rank = dest_shape.size();

  // The optional ``shapes`` operand carries FlattenTileNdTo2D's ND partition
  // window. It IS a rectangle in destination coordinates: a box the destination
  // contains, anchored at the store's own offsets. It used to be a
  // *collapsed-dims* descriptor instead — leading 1s followed by the pre-flatten
  // tile shape, so a [2, 3, 8] gather stored its collapsed [6, 8] tile as
  // [1, 6, 8], where 6 spanned two axes of a destination whose own axis 1 is
  // only 3. That form was not lowerable: pto.partition_view describes a box and
  // nothing else, and PTOAS >= 0.61 rejects an out-of-bounds size outright. The
  // pass now emits [2, 3, 8] there and refuses the stores that have no box at
  // all. See ComputeStorePartitionShape.
  //
  // Deriving the valid-region union from that rectangle is now possible in
  // principle, but it is a separate change: the union below is written against
  // the tile's own extent, and an ND partition covers a window the 2D tile only
  // describes after the flatten mapping. So the ND form still keeps the
  // destination type it had.
  if (shapes_tuple) {
    return output_tensor_type;
  }
  std::vector<ExprPtr> transfer_physical = tile_type->shape_;
  std::vector<ExprPtr> transfer_valid = GetValidShape(tile_type);

  // As for assemble, the union is derivable only when the transfer, the offsets,
  // and the destination share one rank. A store whose tile addresses the
  // destination through a reinterpreting view — a lower-rank window, or a DN
  // layout that permutes the axes — is not a rectangle on these axes, so it keeps
  // the destination type it returned before this rule existed.
  if (transfer_physical.size() != dest_rank || offsets_tuple->elements_.size() != dest_rank) {
    return output_tensor_type;
  }

  // Only the tile's valid extent is moved by the DMA, so a tile whose physical
  // allocation is larger than its real contents is bounded by what it actually
  // transfers rather than by its allocation.
  std::vector<ExprPtr> dest_valid = GetValidShape(output_tensor_type);
  std::vector<ExprPtr> result_valid = InferWriteValidShapeUnion({
      /*target_physical=*/dest_shape,
      /*target_valid=*/dest_valid,
      /*source_physical=*/std::move(transfer_physical),
      /*source_valid=*/std::move(transfer_valid),
      /*offsets=*/offsets_tuple->elements_,
      /*kind=*/WriteBoundsKind::kValidRegionTransfer,
      /*op_name=*/op_name,
      /*bounds_remedy=*/
      "A store performs no layout conversion (RFC #1300 P7): the offsets and the tile extent must "
      "already be in the destination's coordinate system. If the tile was read through a view whose "
      "layout differs from the destination's -- a DN view transposes it -- take the matching view of "
      "the destination, pl.view(out, layout=...), and store into that",
      /*span=*/args[2]->span_,
  });

  // A store that leaves the destination's valid region exactly as it found it —
  // which every store into a fully valid destination does — returns the
  // destination type itself, so the common case keeps the very type, and the
  // memref and comm-group binding on it, that it carried before this rule existed.
  if (AreExprVectorsEqual(result_valid, dest_valid)) {
    return output_tensor_type;
  }

  TensorView result_view = output_tensor_type->tensor_view_.value_or(TensorView{});
  result_view.valid_shape = std::move(result_valid);
  if (auto dt = As<DistributedTensorType>(args[2]->GetType())) {
    return std::make_shared<DistributedTensorType>(dest_shape, output_tensor_type->dtype_,
                                                   output_tensor_type->memref_,
                                                   std::make_optional(result_view), dt->window_buffer_);
  }
  return std::make_shared<TensorType>(dest_shape, output_tensor_type->dtype_, output_tensor_type->memref_,
                                      std::make_optional(result_view));
}

TypePtr DeduceTileMoveType(const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs,
                           const std::string& op_name) {
  CHECK(args.size() == 1 || args.size() == 2)
      << "The operator " << op_name << " requires a tile and an optional FIXPIPE scale";

  auto tile_type = As<TileType>(args[0]->GetType());
  CHECK(tile_type) << "The operator " << op_name << " requires first argument to be a TileType, but got "
                   << args[0]->GetType()->TypeName();

  // Extract MemorySpace
  MemorySpace space = GetKwarg<MemorySpace>(kwargs, "target_memory");
  const bool scalar_scale = GetOptionalDoubleKwarg(kwargs, "pre_quant").has_value();
  CHECK_SPAN(!scalar_scale || args.size() == 1, args[0]->span_)
      << op_name << " expects either a scalar or a per-column FIXPIPE scale";
  const auto phase = GetKwarg<int>(kwargs, "st_phase", static_cast<int>(STPhase::kUnspecified));
  CHECK_SPAN(IsValidSTPhase(phase), args[0]->span_) << op_name << " requires a valid store phase";
  const bool relu = GetKwarg<bool>(kwargs, "pre_relu", false);
  const bool has_dtype =
      std::any_of(kwargs.begin(), kwargs.end(), [](const auto& kw) { return kw.first == "dtype"; });
  if (args.size() == 2 || scalar_scale || relu || phase != static_cast<int>(STPhase::kUnspecified) ||
      has_dtype) {
    CHECK_SPAN(space == MemorySpace::Mat, args[0]->span_)
        << op_name << " with a FIXPIPE scale requires target_memory=Mat";
    const auto scale = args.size() == 2 ? args[1] : nullptr;
    const auto scalar = scale ? As<ScalarType>(scale->GetType()) : nullptr;
    CHECK_SPAN(!scalar || scalar->dtype_ == DataType::FP32 || scalar->dtype_ == DataType::INT64 ||
                   scalar->dtype_ == DataType::UINT64,
               args[0]->span_)
        << op_name << " expects an FP32 multiplier or an INT64/UINT64 FIXPIPE control word";
    const auto dtype = GetKwarg<DataType>(kwargs, "dtype", tile_type->dtype_);
    CHECK_SPAN((!scale && !scalar_scale) || has_dtype, args[0]->span_)
        << op_name << " requires an explicit destination dtype for pre_quant";
    CHECK_SPAN(tile_type->dtype_ == DataType::FP32 || tile_type->dtype_ == DataType::INT32, args[0]->span_)
        << op_name << " requires an FP32 or INT32 accumulator";
    CHECK_SPAN(scale || scalar_scale || CubeWritebackSupportsDataType(tile_type->dtype_, dtype),
               args[0]->span_)
        << op_name << " has no unscaled FIXPIPE conversion for this dtype pair";
    return DeduceFixpipeMoveType(tile_type, scalar ? nullptr : scale, dtype,
                                 GetKwarg<TileLayout>(kwargs, "blayout", TileLayout::col_major),
                                 GetKwarg<TileLayout>(kwargs, "slayout", TileLayout::row_major),
                                 args[0]->span_, op_name);
  }
  const auto& input_shape = tile_type->shape_;

  const TileView source_view = tile_view_semantics::GetEffectiveTileView(*tile_type);

  // A move retargets the tile, so where the destination has a layout of its own
  // (Mat/Acc/L0/scale are boxed) that layout -- not the source's -- is what the
  // result carries.  Seeding blayout/slayout from the source instead recovered
  // the destination layout only as a side effect of canonicalizing against
  // nullopt here and re-canonicalizing against the real space in
  // OpRegistry::Create, which only fires when the view collapses (valid_shape ==
  // shape and pad null) -- so the result layout silently depended on the tile's
  // valid extent.
  //
  // Where the destination's layout coincides with the space-agnostic one (Vec
  // and the other flat spaces) that double canonicalization was a no-op, so
  // those keep the source's blayout/slayout: a Mat->Vec move deliberately
  // carries the source's layout today.  fractal normally comes from the
  // destination buffer's boxing granularity; the Vec-to-Vec MX-scale reorder
  // below is the one exception because it must keep the 32-byte scale boxes.
  // See
  // docs/en/dev/ir/05-operators.md "Result view of tile.move".
  const auto dst_layout = tile_view_semantics::GetImplicitTileLayout(input_shape, space);
  const bool destination_dictates_layout =
      dst_layout != tile_view_semantics::GetImplicitTileLayout(input_shape, std::nullopt);

  TileView tile_view;
  tile_view_semantics::SetTileLayout(tile_view, dst_layout);
  if (!destination_dictates_layout) {
    tile_view.blayout = source_view.blayout;
    tile_view.slayout = source_view.slayout;
  }

  // Right is the one destination whose ISA layout is not its implicit one: L0B
  // requires a RowMajor block layout for TMATMUL even on an [N,1] shape, whose
  // implicit blayout is col_major.  Left and the scale spaces need no override --
  // GetImplicitTileLayout already returns their ISA layouts.
  if (space == MemorySpace::Right) {
    tile_view.blayout = TileLayout::row_major;
  }

  // Ordinary destinations permit explicit layouts. Scale destinations have
  // hardware-fixed layouts because PTOAS uses them to distinguish ScaleLeft
  // from ScaleRight even though both lower to loc=scaling.
  const TileLayout requested_blayout = GetKwarg<TileLayout>(kwargs, "blayout", tile_view.blayout);
  const TileLayout requested_slayout = GetKwarg<TileLayout>(kwargs, "slayout", tile_view.slayout);
  if (space == MemorySpace::LeftScale || space == MemorySpace::RightScale) {
    CHECK(requested_blayout == tile_view.blayout && requested_slayout == tile_view.slayout)
        << "The operator " << op_name
        << " does not allow blayout/slayout to override the hardware-fixed layout for "
        << MemorySpaceToString(space);
  }
  tile_view.blayout = requested_blayout;
  tile_view.slayout = requested_slayout;

  // TQUANT produces its exponent bytes as row/row/32 and the MX_B_NN path
  // materializes col/col/32 with a Vec-to-Vec TMOV. Preserve that scale boxing
  // while staging a public FP8E8M0 scale through Mat for a cross-core transfer.
  const bool source_is_complete_box =
      source_view.blayout == source_view.slayout && source_view.blayout != TileLayout::none_box;
  const bool destination_is_complete_box =
      requested_blayout == requested_slayout && requested_blayout != TileLayout::none_box;
  const bool is_mx_scale_payload =
      tile_type->dtype_ == DataType::UINT8 || tile_type->dtype_ == DataType::FP8E8M0;
  const bool is_vec_move = space == MemorySpace::Vec;
  const bool is_vec_to_mat_staging =
      space == MemorySpace::Mat &&
      (!tile_type->memory_space_.has_value() || tile_type->memory_space_ == MemorySpace::Vec);
  const bool preserves_mx_scale_boxes = (is_vec_move && is_mx_scale_payload) ||
                                        (is_vec_to_mat_staging && tile_type->dtype_ == DataType::FP8E8M0);
  if (preserves_mx_scale_boxes && source_view.fractal == tile_view_semantics::kMXScaleFractal &&
      source_is_complete_box && destination_is_complete_box) {
    tile_view.fractal = tile_view_semantics::kMXScaleFractal;
  }

  // Keep original shape
  std::vector<ExprPtr> output_shape = input_shape;

  // Preserve input valid_shape (may be narrower than shape_)
  tile_view.valid_shape = source_view.valid_shape.empty() ? input_shape : source_view.valid_shape;

  // Preserve pad value from input tile
  if (source_view.pad != PadValue::null) {
    tile_view.pad = source_view.pad;
  }

  if (space == MemorySpace::Scaling) {
    // Fixpipe indexes packed controls as a flat channel row in 128-byte units.
    // A partial valid extent would leave some of the control words uninitialized.
    CHECK(tile_type->memory_space_ == MemorySpace::Mat && input_shape.size() == 2)
        << "Fixpipe Scaling controls require a 2D Mat source";
    CHECK(tile_type->dtype_ == DataType::INT64 || tile_type->dtype_ == DataType::UINT64)
        << "Fixpipe Scaling controls require packed INT64/UINT64 payloads";
    const auto error = tile_view_semantics::ValidateFixpipeControlRow(input_shape, source_view);
    CHECK(!error) << "Fixpipe Scaling control row " << error;
    CHECK(source_view.blayout == TileLayout::row_major && source_view.slayout == TileLayout::none_box)
        << "Fixpipe Scaling controls require a row-major unboxed Mat source";
    CHECK(requested_blayout == TileLayout::row_major && requested_slayout == TileLayout::none_box)
        << "Fixpipe Scaling controls require a row-major unboxed destination";
  }

  // MX LeftScale/RightScale must be !pto.f8E8M0 so EmitC maps loc=scaling → ScaleLeft
  // (ui8+scaling wrongly becomes Fixpipe TileType::Scaling). Host-prequant may load UINT8.
  DataType out_dtype = tile_type->dtype_;
  if (space == MemorySpace::LeftScale || space == MemorySpace::RightScale) {
    CHECK(input_shape.size() == 2) << "The operator " << op_name
                                   << " into LeftScale/RightScale requires a 2D tile, got rank "
                                   << input_shape.size();
    CHECK(tile_type->memory_space_ == MemorySpace::Mat)
        << "The operator " << op_name
        << " into LeftScale/RightScale requires the input tile to be in Mat memory";
    CHECK(out_dtype == DataType::UINT8 || out_dtype == DataType::FP8E8M0)
        << "The operator " << op_name
        << " into LeftScale/RightScale requires UINT8 or FP8E8M0 dtype, but got " << out_dtype.ToString();
    const TileLayout required_layout =
        space == MemorySpace::LeftScale ? TileLayout::row_major : TileLayout::col_major;
    CHECK(source_view.blayout == required_layout && source_view.slayout == required_layout &&
          source_view.fractal == tile_view_semantics::kMXScaleFractal)
        << "The operator " << op_name << " into " << MemorySpaceToString(space)
        << " requires the source Mat tile to use the matching "
        << (space == MemorySpace::LeftScale ? "row/row/32" : "col/col/32") << " layout";
    if (out_dtype == DataType::UINT8) {
      out_dtype = DataType::FP8E8M0;
    }
  }

  // Vec-to-Mat TMOV copies storage without converting its layout.
  const bool source_is_vec =
      !tile_type->memory_space_.has_value() || tile_type->memory_space_ == MemorySpace::Vec;
  // The native ND-to-NZ kernel explicitly converts FP4 logical columns to
  // packed-byte strides. The generic Vec copy and ND-to-ZN kernel do not:
  // they address byte-sized FP4 carriers with logical element counts.
  const bool is_packed_nd_to_nz =
      source_view.blayout == TileLayout::row_major && source_view.slayout == TileLayout::none_box &&
      tile_view.blayout == TileLayout::col_major && tile_view.slayout == TileLayout::row_major;
  CHECK_SPAN(!out_dtype.IsPackedFp4() || !source_is_vec || space != MemorySpace::Vec || is_packed_nd_to_nz,
             args[0]->span_)
      << op_name
      << ": native packed FP4 Vec-to-Vec moves support only ND-to-NZ layout conversion; "
         "the other PTO-ISA move paths address byte carriers using logical FP4 extents. "
         "Use a UINT8 carrier alias for a byte-preserving copy";
  CHECK_SPAN(!out_dtype.IsPackedFp4() || !source_is_vec || space != MemorySpace::Mat ||
                 (source_view.blayout == tile_view.blayout && source_view.slayout == tile_view.slayout &&
                  source_view.fractal == tile_view.fractal),
             args[0]->span_)
      << op_name
      << ": packed FP4 Vec-to-Mat moves require matching source and destination layouts; "
         "the native move copies storage without ND-to-NZ conversion. Load directly to Mat or "
         "convert the Vec layout before staging";
  // A Mat-to-L0 transfer changes the packing axis while preserving logical
  // extents. Other Mat destinations retain the existing layout restriction.
  CHECK_SPAN(!out_dtype.IsPackedFp4() || tile_type->GetMemorySpace() != MemorySpace::Mat ||
                 source_view.blayout == tile_view.blayout || space == MemorySpace::Left ||
                 space == MemorySpace::Right,
             args[0]->span_)
      << op_name << ": packed FP4 Mat layout conversion requires a Left or Right destination";
  // TMovToLeft's one-row Mat vector path copies packed K bytes directly.
  // Its L0A descriptor still uses ColMajor/RowMajor, as required by TGEMV_MX.
  const auto phys_rows = input_shape.size() == 2 ? As<ConstInt>(input_shape[0]) : nullptr;
  const bool to_left_vector = tile_type->GetMemorySpace() == MemorySpace::Mat && space == MemorySpace::Left &&
                              source_view.blayout == TileLayout::row_major && phys_rows &&
                              phys_rows->value_ == 1;
  const bool packed_left_vector = to_left_vector && out_dtype.IsPackedFp4();
  if (packed_left_vector) {
    const auto cols = As<ConstInt>(input_shape[1]);
    constexpr int64_t kCubeFractalBytes = 512;
    // A5 copies a whole 512-byte L0A vector block even when fewer K values are
    // active. Packed FP4 IR columns already count bytes.
    CHECK_SPAN(!cols || (cols->value_ > 0 && cols->value_ % kCubeFractalBytes == 0), args[0]->span_)
        << op_name
        << " requires an A5 packed FP4 Mat-to-Left row vector to be physically "
           "padded to a multiple of 512 bytes; keep K in valid_shape";
  }
  if (!packed_left_vector) {
    RetargetPackedFp4Geometry(out_dtype, source_view.blayout, tile_view.blayout, output_shape, tile_view,
                              args[0]->span_, op_name);
    if (out_dtype.IsPackedFp4() && space == MemorySpace::Left && output_shape.size() == 2) {
      // Reserve one carrier row for the K-packed L0A vector path. A regular
      // matrix conversion must not produce a descriptor with that geometry.
      auto rows = As<ConstInt>(output_shape[0]);
      CHECK_SPAN(
          !rows || rows->value_ != 1 ||
              (tile_type->GetMemorySpace() == MemorySpace::Left && phys_rows && phys_rows->value_ == 1),
          args[0]->span_)
          << op_name << " cannot produce a one-row packed FP4 Left tile from a matrix; "
          << "use a row-major one-row Mat vector or a larger aligned matrix";
    }
  }

  // Stamp memory_space_ for every destination so the view is canonicalized once,
  // against the space it is actually a view of (same contract as tile.load).
  return std::make_shared<TileType>(output_shape, out_dtype, std::nullopt, tile_view, space);
}

TypePtr DeduceTileAllocType(const std::vector<ExprPtr>& args,
                            const std::vector<std::pair<std::string, std::any>>& kwargs,
                            const std::string& op_name) {
  // alloc signature: (memory_space, size) — returns PtrType (allocation identity)
  CHECK(args.size() == 2) << "The operator " << op_name << " requires exactly 2 arguments, but got "
                          << args.size();

  return GetPtrType();
}

TypePtr DeduceTileCreateTileType(const std::vector<ExprPtr>& args,
                                 const std::vector<std::pair<std::string, std::any>>& kwargs,
                                 const std::string& op_name) {
  // create_tile signature: (shape)
  // TileType requires static compile-time constant shapes
  CHECK(args.size() == 1) << "The operator " << op_name << " requires exactly 1 argument, but got "
                          << args.size();

  // Extract dtype attribute
  DataType dtype = GetKwarg<DataType>(kwargs, "dtype");

  // First argument must be MakeTuple with static ConstInt elements
  auto make_tuple = As<MakeTuple>(args[0]);
  CHECK(make_tuple)
      << "The operator " << op_name
      << " requires first argument to be a MakeTuple expression with static shape values, but got "
      << args[0]->TypeName();

  // Validate all elements are ConstInt (static compile-time constants)
  std::vector<ExprPtr> tile_shape;
  tile_shape.reserve(make_tuple->elements_.size());

  for (size_t i = 0; i < make_tuple->elements_.size(); ++i) {
    auto const_int = As<ConstInt>(make_tuple->elements_[i]);
    CHECK(const_int) << "The operator " << op_name << " shape element " << i
                     << " must be a compile-time constant (ConstInt), but got "
                     << make_tuple->elements_[i]->TypeName();
    CHECK(const_int->value_ > 0) << "The operator " << op_name << " shape element " << i
                                 << " must be positive, got " << const_int->value_;
    tile_shape.push_back(make_tuple->elements_[i]);
  }

  CHECK(!tile_shape.empty()) << "The operator " << op_name << " requires non-empty shape";

  // When target_memory is Acc, deduce the Nz TileView so the result type
  // matches what tile.matmul / tile.matmul_acc produce.  This keeps Acc-typed
  // iter-arg / yield chains structurally consistent in passes such as
  // AutoTileMatmulL0.
  std::optional<MemorySpace> target_memory_opt;
  for (const auto& [k, v] : kwargs) {
    if (k == "target_memory") {
      target_memory_opt = AnyCast<MemorySpace>(v, "target_memory");
      break;
    }
  }
  CHECK(!target_memory_opt.has_value() ||
        (*target_memory_opt != MemorySpace::LeftScale && *target_memory_opt != MemorySpace::RightScale))
      << "The operator " << op_name
      << " does not support target_memory=LeftScale/RightScale; create the scale tile with tile.load "
         "to Mat followed by tile.move";
  TileView tile_view;
  // `transpose=true` requests the transposed Mat (ZN) fractal layout
  // (blayout=row_major, slayout=col_major) — the layout a matmul B-operand
  // carries when loaded with b_trans, and the only Mat layout a DN-source
  // gather_row (DN2ZN tload) can fill. Default false keeps the canonical NZ.
  bool transpose_layout = false;
  // `flat_layout=true` requests a flat (non-fractal, slayout=none_box) L1/cbuf
  // tile: a contiguous byte-staging buffer rather than the boxed NZ layout Mat
  // tiles normally carry.
  bool flat_layout = false;
  // `compact=true` DECLARES that the fresh L0C buffer holds a valid-region-packed
  // product: `mad` lays its result out with an N-fractal stride of
  // `ceil(validRow/16)*16` taken from the L0A operand's valid rows (pto-isa
  // `TMatmul.hpp`), so an accumulator seeded here for a row-narrowed matmul is
  // written at that pitch and every reader must recompute it the same way.
  // Declaring it at creation rather than stamping it later is what makes the mode
  // survive: a pass-applied type refinement is discarded the moment any pass
  // re-deduces the call (InferTileMemorySpace does), whereas a kwarg is re-read.
  // `tile.set_validshape` then inherits the mode onto the narrowed seed without
  // re-interpreting bytes it did not write (the inherit-only contract of #2474).
  bool compact_layout = false;
  for (const auto& [k, v] : kwargs) {
    if (k == "transpose") transpose_layout = AnyCast<bool>(v, "transpose");
    if (k == "flat_layout") flat_layout = AnyCast<bool>(v, "flat_layout");
    if (k == "compact") compact_layout = AnyCast<bool>(v, "compact");
  }
  // The transposed Mat (ZN) layout is a 2D L1 matmul-`b_trans` operand layout; it
  // is meaningless for a non-Mat space or a non-2D shape. Fail fast rather than
  // emit an invalid tile (mirrors tile.load's Mat-only transpose guard).
  CHECK(!transpose_layout || (tile_shape.size() == 2 && target_memory_opt == MemorySpace::Mat))
      << "The operator " << op_name
      << " supports transpose=true only for a 2D tile with target_memory=Mat (L1)";
  // flat_layout is a Mat (L1/cbuf) staging layout and mutually exclusive with the
  // transposed NZ layout.
  CHECK(!flat_layout || (target_memory_opt == MemorySpace::Mat && !transpose_layout))
      << "The operator " << op_name
      << " supports flat_layout=true only for target_memory=Mat (L1) without transpose";
  // Compact is a fractal-pitch property of an accumulator. Left/Right get theirs
  // from the partial `tile.extract` that fills them, so `tile.create` only ever
  // needs to declare it for L0C.
  CHECK(!compact_layout || target_memory_opt == MemorySpace::Acc)
      << "The operator " << op_name
      << " supports compact=true only for target_memory=Acc (L0C), which is the only space whose "
         "fractal pitch a matmul derives from the valid row count";

  // A flat L1 tile keeps the canonical flat view (blayout=row_major,
  // slayout=none_box, fractal default) — it is deliberately NOT boxed. We also
  // stamp memory_space_=Mat at creation so InferTileMemorySpace sees the space
  // is already resolved and preserves the none_box view instead of overwriting
  // it with Mat's implicit boxed layout (see ComputeRewrittenType).
  std::optional<MemorySpace> creation_space = std::nullopt;
  if (flat_layout) {
    creation_space = MemorySpace::Mat;
  } else if (target_memory_opt.has_value() && *target_memory_opt == MemorySpace::Acc) {
    // Acc's boxed NZ layout, stamped so the view is canonicalized against the
    // space it is a view of rather than against nullopt (see 02-types.md).
    tile_view_semantics::SetTileLayout(
        tile_view, tile_view_semantics::GetImplicitTileLayout(tile_shape, MemorySpace::Acc));
    if (compact_layout) {
      tile_view.compact = CompactMode::normal;
    }
    creation_space = MemorySpace::Acc;
  } else if (transpose_layout) {
    tile_view.blayout = TileLayout::row_major;
    tile_view.slayout = TileLayout::col_major;
  } else {
    tile_view.blayout = tile_view_semantics::InferImplicitTileLayoutFromShape(tile_shape);
  }
  tile_view.valid_shape = tile_shape;
  return std::make_shared<TileType>(tile_shape, dtype, std::nullopt, tile_view, creation_space);
}

TypePtr DeduceTileFullType(const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs,
                           const std::string& op_name) {
  // tile.full signature: (shape, value)
  CHECK(args.size() == 2) << "The operator " << op_name << " requires exactly 2 arguments, but got "
                          << args.size();

  // Extract dtype attribute
  DataType dtype = GetKwarg<DataType>(kwargs, "dtype");

  // First argument must be MakeTuple with static ConstInt elements
  auto make_tuple = As<MakeTuple>(args[0]);
  CHECK(make_tuple)
      << "The operator " << op_name
      << " requires first argument to be a MakeTuple expression with static shape values, but got "
      << args[0]->TypeName();

  // Validate all elements are ConstInt (static compile-time constants)
  std::vector<ExprPtr> tile_shape;
  tile_shape.reserve(make_tuple->elements_.size());

  for (size_t i = 0; i < make_tuple->elements_.size(); ++i) {
    auto const_int = As<ConstInt>(make_tuple->elements_[i]);
    CHECK(const_int) << "The operator " << op_name << " shape element " << i
                     << " must be a compile-time constant (ConstInt), but got "
                     << make_tuple->elements_[i]->TypeName();
    CHECK(const_int->value_ > 0) << "The operator " << op_name << " shape element " << i
                                 << " must be positive, got " << const_int->value_;
    tile_shape.push_back(make_tuple->elements_[i]);
  }

  CHECK(!tile_shape.empty()) << "The operator " << op_name << " requires non-empty shape";

  // Second argument must be ConstInt or ConstFloat
  CHECK(As<ConstInt>(args[1]) || As<ConstFloat>(args[1]))
      << "The operator " << op_name
      << " requires second argument to be a constant value (ConstInt or ConstFloat), but got "
      << args[1]->TypeName();

  // Return TileType with the static shape and dtype
  TileView tile_view;
  tile_view.valid_shape = tile_shape;
  return std::make_shared<TileType>(tile_shape, dtype, std::nullopt, tile_view);
}

TypePtr DeduceTileCiType(const std::vector<ExprPtr>& args,
                         const std::vector<std::pair<std::string, std::any>>& kwargs,
                         const std::string& op_name) {
  // tile.ci signature: (start, shape[, tmp]) with attrs {dtype, descending}.
  // A2/A3 requires the optional scratch operand when PTOAS PlanMemory is
  // skipped; InitMemRef materializes the canonical workspace when absent.
  CHECK(args.size() == 2 || args.size() == 3)
      << "The operator " << op_name << " requires 2 or 3 arguments (start, shape[, tmp]), but got "
      << args.size();

  // Extract dtype and validate it is one of the supported integer types.
  DataType dtype = GetKwarg<DataType>(kwargs, "dtype");
  CHECK(dtype == DataType::INT16 || dtype == DataType::INT32 || dtype == DataType::UINT16 ||
        dtype == DataType::UINT32)
      << "The operator " << op_name << " requires dtype to be one of {INT16, INT32, UINT16, UINT32}, but got "
      << dtype.ToString();

  // First argument is the scalar start value; its dtype must match the destination dtype.
  auto start_scalar_type = As<ScalarType>(args[0]->GetType());
  CHECK(start_scalar_type) << "The operator " << op_name
                           << " requires first argument 'start' to be a scalar, but got "
                           << args[0]->GetType()->TypeName();
  CHECK(start_scalar_type->dtype_ == dtype)
      << "The operator " << op_name << " requires 'start' dtype (" << start_scalar_type->dtype_.ToString()
      << ") to match destination dtype (" << dtype.ToString() << ")";

  // Second argument must be a MakeTuple of static ConstInt elements.
  auto make_tuple = As<MakeTuple>(args[1]);
  CHECK(make_tuple)
      << "The operator " << op_name
      << " requires second argument 'shape' to be a MakeTuple of compile-time constants, but got "
      << args[1]->TypeName();

  std::vector<ExprPtr> tile_shape;
  tile_shape.reserve(make_tuple->elements_.size());
  for (size_t i = 0; i < make_tuple->elements_.size(); ++i) {
    auto const_int = As<ConstInt>(make_tuple->elements_[i]);
    CHECK(const_int) << "The operator " << op_name << " shape element " << i
                     << " must be a compile-time constant (ConstInt), but got "
                     << make_tuple->elements_[i]->TypeName();
    CHECK(const_int->value_ > 0) << "The operator " << op_name << " shape element " << i
                                 << " must be positive, got " << const_int->value_;
    tile_shape.push_back(make_tuple->elements_[i]);
  }
  CHECK(!tile_shape.empty()) << "The operator " << op_name << " requires non-empty shape";

  // ISA constraint: destination Cols != 1 (column vectors not supported by pto.tci).
  auto last_dim = As<ConstInt>(tile_shape.back());
  CHECK(last_dim && last_dim->value_ != 1)
      << "The operator " << op_name << " requires the innermost dimension (Cols) to be != 1, got "
      << (last_dim ? last_dim->value_ : -1);

  // ISA constraint: pto.tci only populates the first row and ignores valid rows, so every
  // leading dimension must be 1. Reject multi-row shapes here to keep type metadata truthful.
  for (size_t i = 0; i + 1 < tile_shape.size(); ++i) {
    auto leading_dim = As<ConstInt>(tile_shape[i]);
    CHECK(leading_dim && leading_dim->value_ == 1)
        << "The operator " << op_name << " only populates the first row because pto.tci ignores valid rows; "
        << "leading dimensions must be 1, but got " << (leading_dim ? leading_dim->value_ : -1)
        << " at index " << i;
  }

  // descending kwarg is optional and defaults to false.
  (void)GetKwarg<bool>(kwargs, "descending", false);

  if (args.size() == 3) {
    auto tmp_type = As<TileType>(args[2]->GetType());
    CHECK(tmp_type) << "The operator " << op_name
                    << " requires optional third argument 'tmp' to be a TileType, but got "
                    << args[2]->GetType()->TypeName();
    CHECK(tmp_type->dtype_ == DataType::FP32 || tmp_type->dtype_ == DataType::INT32 ||
          tmp_type->dtype_ == DataType::UINT32)
        << "The operator " << op_name << " requires tmp dtype to be FP32, INT32, or UINT32, but got "
        << tmp_type->dtype_.ToString();
  }

  TileView tile_view;
  tile_view.valid_shape = tile_shape;
  return std::make_shared<TileType>(tile_shape, dtype, std::nullopt, tile_view);
}

TypePtr DeduceTileTriType(const std::vector<ExprPtr>& args,
                          const std::vector<std::pair<std::string, std::any>>& kwargs,
                          const std::string& op_name) {
  CHECK(args.size() == 2 || args.size() == 3)
      << "The operator " << op_name << " requires 2 or 3 arguments (diagonal, shape, [valid_shape]), but got "
      << args.size();

  DataType dtype = GetKwarg<DataType>(kwargs, "dtype");
  CHECK(dtype == DataType::INT8 || dtype == DataType::UINT8 || dtype == DataType::INT16 ||
        dtype == DataType::INT32 || dtype == DataType::UINT16 || dtype == DataType::UINT32 ||
        dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32)
      << "The operator " << op_name
      << " requires dtype to be one of {INT8, UINT8, INT16, INT32, UINT16, UINT32, FP16, BF16, FP32}, "
         "but got "
      << dtype.ToString();

  auto diagonal_type = As<ScalarType>(args[0]->GetType());
  CHECK(diagonal_type) << "The operator " << op_name << " requires diagonal to be a scalar, but got "
                       << args[0]->GetType()->TypeName();
  CHECK(diagonal_type->dtype_ == DataType::INT32)
      << "The operator " << op_name << " requires diagonal to be an INT32 scalar, but got "
      << diagonal_type->dtype_.ToString();

  auto shape_tuple = As<MakeTuple>(args[1]);
  CHECK(shape_tuple) << "The operator " << op_name
                     << " requires shape to be a MakeTuple of compile-time constants, but got "
                     << args[1]->TypeName();
  CHECK(shape_tuple->elements_.size() == 2)
      << "The operator " << op_name << " requires a 2D shape, but got rank " << shape_tuple->elements_.size();

  std::vector<ExprPtr> tile_shape;
  tile_shape.reserve(2);
  for (size_t i = 0; i < shape_tuple->elements_.size(); ++i) {
    auto dim = As<ConstInt>(shape_tuple->elements_[i]);
    CHECK(dim) << "The operator " << op_name << " shape element " << i << " must be a compile-time constant";
    CHECK(dim->value_ > 0) << "The operator " << op_name << " shape element " << i
                           << " must be positive, got " << dim->value_;
    tile_shape.push_back(shape_tuple->elements_[i]);
  }

  std::vector<ExprPtr> valid_shape = tile_shape;
  if (args.size() == 3) {
    auto valid_tuple = As<MakeTuple>(args[2]);
    CHECK(valid_tuple) << "The operator " << op_name
                       << " requires valid_shape to be a MakeTuple of compile-time constants";
    CHECK(valid_tuple->elements_.size() == tile_shape.size())
        << "The operator " << op_name << " requires valid_shape rank " << tile_shape.size() << ", but got "
        << valid_tuple->elements_.size();
    valid_shape.clear();
    for (size_t i = 0; i < valid_tuple->elements_.size(); ++i) {
      auto valid_dim = As<ConstInt>(valid_tuple->elements_[i]);
      auto physical_dim = As<ConstInt>(tile_shape[i]);
      CHECK(valid_dim) << "The operator " << op_name << " valid_shape element " << i
                       << " must be a compile-time constant";
      CHECK(valid_dim->value_ > 0 && valid_dim->value_ <= physical_dim->value_)
          << "The operator " << op_name << " requires 0 < valid_shape[" << i << "] <= shape[" << i
          << "], but got " << valid_dim->value_ << " and " << physical_dim->value_;
      valid_shape.push_back(valid_tuple->elements_[i]);
    }
  }

  (void)GetKwarg<bool>(kwargs, "upper", false);
  TileView tile_view;
  tile_view.valid_shape = valid_shape;
  return std::make_shared<TileType>(tile_shape, dtype, std::nullopt, tile_view);
}

TypePtr DeduceTileRandomType(const std::vector<ExprPtr>& args,
                             const std::vector<std::pair<std::string, std::any>>& kwargs,
                             const std::string& op_name) {
  // tile.random signature: (key0, key1, counter0, counter1, counter2, counter3, shape,
  // [valid_shape]) with attrs {dtype, rounds}. Generates a tile of counter-based
  // (Philox/ChaCha) pseudo-random values; the 6 scalars seed the generator (key +
  // 128-bit counter) and the shape tuple gives the destination extent. There is no
  // source tile. The optional trailing valid_shape tuple narrows the written region:
  // pto.trandom only fills the dst valid rows/cols, leaving the rest untouched.
  CHECK(args.size() == 7 || args.size() == 8)
      << "The operator " << op_name
      << " requires 7 or 8 arguments (key0, key1, counter0, counter1, counter2, counter3, "
         "shape, [valid_shape]), but got "
      << args.size();

  // Destination dtype: pto.trandom emits 32-bit lanes only (INT32 or UINT32).
  DataType dtype = GetKwarg<DataType>(kwargs, "dtype");
  CHECK(dtype == DataType::INT32 || dtype == DataType::UINT32)
      << "The operator " << op_name << " requires dtype to be one of {INT32, UINT32}, but got "
      << dtype.ToString();

  // rounds attr controls the cipher round count; the hardware only accepts 7 or 10.
  int rounds = GetKwarg<int>(kwargs, "rounds", 10);
  CHECK(rounds == 7 || rounds == 10) << "The operator " << op_name
                                     << " requires rounds to be 7 or 10, but got " << rounds;

  // The 6 seed arguments are 32-bit integer scalars (key[0..1], counter[0..3]).
  for (size_t i = 0; i < 6; ++i) {
    auto scalar_type = As<ScalarType>(args[i]->GetType());
    CHECK(scalar_type) << "The operator " << op_name << " requires argument " << i
                       << " (seed scalar) to be a scalar, but got " << args[i]->GetType()->TypeName();
    CHECK(scalar_type->dtype_ == DataType::INT32)
        << "The operator " << op_name << " requires seed argument " << i << " to have INT32 dtype, but got "
        << scalar_type->dtype_.ToString();
  }

  // Shape must be a literal tuple of positive compile-time constants.
  auto make_tuple = As<MakeTuple>(args[6]);
  CHECK(make_tuple) << "The operator " << op_name
                    << " requires the shape argument to be a MakeTuple of compile-time constants, but got "
                    << args[6]->TypeName();

  std::vector<ExprPtr> tile_shape;
  tile_shape.reserve(make_tuple->elements_.size());
  for (size_t i = 0; i < make_tuple->elements_.size(); ++i) {
    auto const_int = As<ConstInt>(make_tuple->elements_[i]);
    CHECK(const_int) << "The operator " << op_name << " shape element " << i
                     << " must be a compile-time constant (ConstInt), but got "
                     << make_tuple->elements_[i]->TypeName();
    CHECK(const_int->value_ > 0) << "The operator " << op_name << " shape element " << i
                                 << " must be positive, got " << const_int->value_;
    tile_shape.push_back(make_tuple->elements_[i]);
  }
  CHECK(!tile_shape.empty()) << "The operator " << op_name << " requires non-empty shape";
  // pto.trandom is a 2D row/col generator and FlattenTileNd does not lower it, so
  // reject N-D shapes here rather than emit a tile the codegen cannot handle.
  CHECK(tile_shape.size() == 2) << "The operator " << op_name
                                << " requires a 2D shape (rows, cols), but got rank " << tile_shape.size();

  // Default: the entire destination is populated (valid == full shape). An optional
  // valid_shape tuple narrows the written region (must match rank and 0 < v <= shape).
  std::vector<ExprPtr> valid_shape = tile_shape;
  if (args.size() == 8) {
    auto valid_tuple = As<MakeTuple>(args[7]);
    CHECK(valid_tuple) << "The operator " << op_name
                       << " requires valid_shape to be a MakeTuple of compile-time constants, but got "
                       << args[7]->TypeName();
    CHECK(valid_tuple->elements_.size() == tile_shape.size())
        << "The operator " << op_name << " valid_shape rank (" << valid_tuple->elements_.size()
        << ") must match shape rank (" << tile_shape.size() << ")";
    valid_shape.clear();
    valid_shape.reserve(valid_tuple->elements_.size());
    for (size_t i = 0; i < valid_tuple->elements_.size(); ++i) {
      auto v = As<ConstInt>(valid_tuple->elements_[i]);
      CHECK(v) << "The operator " << op_name << " valid_shape element " << i
               << " must be a compile-time constant (ConstInt)";
      auto dim = As<ConstInt>(tile_shape[i]);
      CHECK(v->value_ > 0 && (!dim || v->value_ <= dim->value_))
          << "The operator " << op_name << " valid_shape element " << i << " (" << v->value_
          << ") must be in (0, shape dim " << (dim ? dim->value_ : -1) << "]";
      valid_shape.push_back(valid_tuple->elements_[i]);
    }
  }

  TileView tile_view;
  tile_view.valid_shape = valid_shape;
  return std::make_shared<TileType>(tile_shape, dtype, std::nullopt, tile_view);
}

TypePtr DeduceTileReadType(const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs,
                           const std::string& op_name) {
  // tile.read: Read a scalar value from a tile at given indices
  // Args: (tile, indices_tuple)
  // Returns: ScalarType with tile's element dtype
  CHECK(args.size() == 2) << "tile.read requires exactly 2 arguments (tile, indices), but got "
                          << args.size();

  // First argument must be TileType
  auto tile_type = As<TileType>(args[0]->GetType());
  CHECK(tile_type) << "tile.read requires first argument to be a TileType, but got "
                   << args[0]->GetType()->TypeName();

  // Second argument must be TupleType (indices)
  auto indices_type = As<TupleType>(args[1]->GetType());
  CHECK(indices_type) << "tile.read requires indices to be TupleType, but got "
                      << args[1]->GetType()->TypeName();

  // Validate indices count matches tile rank
  CHECK(indices_type->types_.size() == tile_type->shape_.size())
      << "tile.read indices count (" << indices_type->types_.size() << ") must match tile rank ("
      << tile_type->shape_.size() << ")";

  // Validate all index elements are ScalarType with integer dtype
  for (size_t i = 0; i < indices_type->types_.size(); ++i) {
    auto scalar_type = As<ScalarType>(indices_type->types_[i]);
    CHECK(scalar_type) << "tile.read index element " << i << " must be ScalarType, but got "
                       << indices_type->types_[i]->TypeName();
    CHECK(scalar_type->dtype_.IsInt())
        << "tile.read index element " << i << " must have integer dtype, but got "
        << scalar_type->dtype_.ToString();
  }

  return std::make_shared<ScalarType>(tile_type->dtype_);
}

TypePtr DeduceTileWriteType(const std::vector<ExprPtr>& args,
                            const std::vector<std::pair<std::string, std::any>>& kwargs,
                            const std::string& op_name) {
  // tile.write: Write a scalar value into a tile at given indices
  // Args: (tile, indices_tuple, value)
  // Returns: TileType (the destination tile, for chaining)
  CHECK(args.size() == 3) << "tile.write requires exactly 3 arguments (tile, indices, value), but got "
                          << args.size();

  auto tile_type = As<TileType>(args[0]->GetType());
  CHECK(tile_type) << "tile.write requires first argument to be a TileType, but got "
                   << args[0]->GetType()->TypeName();

  auto indices_type = As<TupleType>(args[1]->GetType());
  CHECK(indices_type) << "tile.write requires indices to be TupleType, but got "
                      << args[1]->GetType()->TypeName();

  CHECK(indices_type->types_.size() == tile_type->shape_.size())
      << "tile.write indices count (" << indices_type->types_.size() << ") must match tile rank ("
      << tile_type->shape_.size() << ")";

  for (size_t i = 0; i < indices_type->types_.size(); ++i) {
    auto scalar_type = As<ScalarType>(indices_type->types_[i]);
    CHECK(scalar_type) << "tile.write index element " << i << " must be ScalarType, but got "
                       << indices_type->types_[i]->TypeName();
    CHECK(scalar_type->dtype_.IsInt())
        << "tile.write index element " << i << " must have integer dtype, but got "
        << scalar_type->dtype_.ToString();
  }

  auto value_type = As<ScalarType>(args[2]->GetType());
  CHECK(value_type) << "tile.write requires third argument (value) to be a ScalarType, but got "
                    << args[2]->GetType()->TypeName();

  CHECK(value_type->dtype_ == tile_type->dtype_)
      << "tile.write requires value dtype to match tile dtype, but got value dtype "
      << value_type->dtype_.ToString() << " and tile dtype " << tile_type->dtype_.ToString();

  return args[0]->GetType();
}

REGISTER_OP("tile.write")
    .set_op_category("TileOp")
    .set_description("Write a scalar value into a tile at given indices")
    .add_argument("tile", "Destination tile (TileType)")
    .add_argument("indices", "Index dimensions (TupleType of ScalarType)")
    .add_argument("value", "Scalar value to write (ScalarType)")
    // Rewrites one element and passes every other element of the tile through
    // to the result, so the prior content is read. No write channel: this is a
    // tile-local write, not one of the GM store paths the mixed-store
    // diagnostic orders against each other.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_input_memory(0, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileWriteType(args, kwargs, "tile.write");
    });

// ============================================================================
// Registration Function for Block Memory Operations
// ============================================================================

REGISTER_OP("tile.get_block_idx")
    .set_op_category("TileOp")
    .no_execution_memory_access()
    .set_description("Get the current block index")
    .set_core_affinity(core_affinity::CoreAffinity::SHARED)
    .no_argument()
    .no_memory_spec()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileGetBlockIdxType(args, kwargs, "tile.get_block_idx");
    });

REGISTER_OP("tile.get_subblock_idx")
    .set_op_category("TileOp")
    .no_execution_memory_access()
    .set_description("Get the current sub-block (vector core) index")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .no_argument()
    .no_memory_spec()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileGetSubblockIdxType(args, kwargs, "tile.get_subblock_idx");
    });

REGISTER_OP("tile.get_block_num")
    .set_op_category("TileOp")
    .no_execution_memory_access()
    .set_description("Get the total number of blocks in the current SPMD task")
    .set_core_affinity(core_affinity::CoreAffinity::SHARED)
    .no_argument()
    .no_memory_spec()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileGetBlockNumType(args, kwargs, "tile.get_block_num");
    });

REGISTER_OP("tile.read")
    .set_op_category("TileOp")
    .set_description("Read a scalar value from a tile at given indices")
    .add_argument("tile", "Input tile (TileType)")
    .add_argument("indices", "Index dimensions (TupleType of ScalarType)")
    .set_input_memory(0, MemorySpace::Vec)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileReadType(args, kwargs, "tile.read");
    });

REGISTER_OP("tile.create")
    .set_op_category("TileOp")
    .set_description("Create a tile")
    .set_core_affinity(core_affinity::CoreAffinity::SHARED)
    .add_argument("shape", "Shape dimensions (TupleType of ScalarType(INT64))")
    .set_attr<DataType>("dtype")
    .set_attr<MemorySpace>("target_memory")
    .set_attr<bool>("transpose")
    .set_attr<bool>("flat_layout")
    .set_attr<bool>("compact")
    .no_execution_memory_access()
    // No fallback: when target_memory is absent, memory_space stays unresolved and
    // InferTileMemorySpace picks the space from consumer demand.
    .set_output_memory_from_kwarg("target_memory")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileCreateTileType(args, kwargs, "tile.create");
    });

REGISTER_OP("tile.load")
    .set_op_category("TileOp")
    .functional_execution_memory_access()
    .set_description("Copy data from tensor to unified buffer (tile)")
    .add_argument("tensor", "Source tensor (TensorType)")
    .add_argument("offsets",
                  "Offsets in each dimension, in source tensor coordinates (TupleType of integer ScalarType)")
    .add_argument(
        "shapes",
        "Shape of region to load in each dimension, in source tensor coordinates (TupleType of ScalarType)")
    .add_argument(
        "valid_shape",
        "Valid shape of tile in each dimension, in source tensor coordinates (TupleType of ScalarType). ")
    .set_attr<MemorySpace>("target_memory")
    .set_attr<bool>("clamp")
    // Declared GM cache-access policy, carried as an int (``ir::CachePolicy``)
    // so serialization / structural comparison need no new enum arm.
    .set_attr<int>("cache")
    // No fallback: when target_memory is absent, memory_space stays unresolved and
    // InferTileMemorySpace picks the space from consumer demand.
    .set_output_memory_from_kwarg("target_memory")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileLoadType(args, kwargs, "tile.load");
    });

REGISTER_OP("tile.store")
    .set_op_category("TileOp")
    .set_description("Copy data from an on-chip tile to a tensor")
    .add_argument("tile", "Source tile (TileType)")
    .add_argument("offsets", "Offsets in each dimension (TupleType of integer ScalarType)")
    .add_argument("output_tensor", "Output tensor (TensorType)")
    .add_argument("shapes", "Optional ND partition shape (tuple) or packed per-column FIXPIPE scale (tile)")
    .set_attr<int>("atomic")
    .set_attr<int>("st_phase")
    .set_attr<int>("cache")
    // FIXPIPE pre-ops on an Acc->GM writeback (`pto.tstore`): `pre_quant` is an
    // FP32 scale the accumulator is multiplied by on the way out, `pre_relu` an
    // activation applied before that multiply. The destination clamp comes last. Both are
    // meaningless for a Vec source and rejected there by `AccToGmStoreValid`.
    .set_attr<double>("pre_quant")
    .set_attr<bool>("pre_relu")
    .set_input_memory(0, {MemorySpace::Vec, MemorySpace::Acc, MemorySpace::Mat})
    .set_input_memory(3, MemorySpace::Scaling)
    .set_input_memory(4, MemorySpace::Scaling)
    .set_output_reuses_input(2)
    // A plain store overwrites the region it lands on: the untouched remainder
    // is neither loaded nor re-stored, so nothing moves *into* the kernel and
    // the destination is a pure write. An atomic store is not an overwrite at
    // all — `out += x` reads the accumulator it adds to.
    .set_arg_effect(2,
                    [](const std::vector<std::pair<std::string, std::any>>& kwargs) {
                      return GetIntKwarg(kwargs, "atomic", static_cast<int>(AtomicType::kNone)) ==
                                     static_cast<int>(AtomicType::kNone)
                                 ? ArgEffect::Write
                                 : ArgEffect::ReadWrite;
                    })
    .set_write_channel(WriteChannel::Dma)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileStoreType(args, kwargs, "tile.store");
    });

// ============================================================================
// tile.mscatter: scatter-store tile elements to tensor via per-element indices
// Maps to pto.mscatter: mem[idx[i, j]] = src[i, j]
// ============================================================================

TypePtr DeduceTileMscatterType(const std::vector<ExprPtr>& args,
                               const std::vector<std::pair<std::string, std::any>>& kwargs,
                               const std::string& op_name) {
  CHECK(args.size() == 3) << "The operator " << op_name
                          << " requires 3 arguments (src, idx, output_tensor), but got " << args.size();

  // First arg: src tile (FP16/FP32/INT16/INT32)
  auto src_type = As<TileType>(args[0]->GetType());
  CHECK(src_type) << "The operator " << op_name << " requires first argument to be a TileType, but got "
                  << args[0]->GetType()->TypeName();
  CHECK(src_type->dtype_ == DataType::FP16 || src_type->dtype_ == DataType::FP32 ||
        src_type->dtype_ == DataType::INT16 || src_type->dtype_ == DataType::INT32)
      << "The operator " << op_name << " requires src dtype to be FP16, FP32, INT16, or INT32, but got "
      << src_type->dtype_.ToString();

  // Second arg: idx tile (INT32, same rank as src)
  auto idx_type = As<TileType>(args[1]->GetType());
  CHECK(idx_type) << "The operator " << op_name << " requires second argument to be a TileType, but got "
                  << args[1]->GetType()->TypeName();
  CHECK(idx_type->dtype_ == DataType::INT32)
      << "The operator " << op_name << " requires idx dtype to be INT32, but got "
      << idx_type->dtype_.ToString();
  CHECK(idx_type->shape_.size() == src_type->shape_.size())
      << "The operator " << op_name << " requires idx rank to match src rank (" << src_type->shape_.size()
      << "), but got " << idx_type->shape_.size();
  for (size_t i = 0; i < src_type->shape_.size(); ++i) {
    auto src_dim = As<ConstInt>(src_type->shape_[i]);
    auto idx_dim = As<ConstInt>(idx_type->shape_[i]);
    if (src_dim && idx_dim) {
      CHECK(src_dim->value_ == idx_dim->value_)
          << "The operator " << op_name << " requires idx shape to match src shape at dimension " << i
          << ", but got " << idx_dim->value_ << " vs " << src_dim->value_;
    }
  }

  // Third arg: output tensor (same dtype as src, must not be scalar).
  // AsTensorTypeLike accepts both TensorType and DistributedTensorType — the
  // latter is needed when scattering into a per-rank window-buffer slice.
  auto tensor_type = AsTensorTypeLike(args[2]->GetType());
  CHECK(tensor_type) << "The operator " << op_name
                     << " requires third argument to be a TensorType or DistributedTensorType, but got "
                     << args[2]->GetType()->TypeName();
  CHECK_SPAN(!tensor_type->tensor_view_ || !IsMxTensorLayout(tensor_type->tensor_view_->layout),
             args[2]->span_)
      << "The operator " << op_name << " does not support MX-layout output tensors";
  CHECK(!tensor_type->shape_.empty())
      << "The operator " << op_name
      << " requires output_tensor to have at least 1 dimension (scalar not supported)";
  CHECK(tensor_type->dtype_ == src_type->dtype_)
      << "The operator " << op_name << " requires output_tensor dtype (" << tensor_type->dtype_.ToString()
      << ") to match src dtype (" << src_type->dtype_.ToString() << ")";

  // mscatter returns the output tensor's type unchanged. Returning the original
  // GetType() (rather than the AsTensorTypeLike upcast) keeps the ObjectKind
  // and DistributedTensorType::window_buffer_ intact for downstream passes.
  return args[2]->GetType();
}

REGISTER_OP("tile.mscatter")
    .set_op_category("TileOp")
    .set_description(
        "Scatter-store elements from src tile to tensor at per-element indices "
        "(maps to pto.mscatter)")
    .add_argument("src", "Source tile (FP16, FP32, INT16, or INT32)")
    .add_argument("idx", "Index tile (INT32, same rank as src)")
    .add_argument("output_tensor", "Output tensor (TensorType, same dtype as src)")
    .set_input_memory(0, MemorySpace::Vec)
    .set_input_memory(1, MemorySpace::Vec)
    .set_output_reuses_input(2)
    // Scatters `src` into the indexed cells of `output_tensor` without reading
    // any of it — the same pure-write destination contract as tile.store.
    .set_arg_effect(2, ArgEffect::Write)
    .set_write_channel(WriteChannel::Dma)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileMscatterType(args, kwargs, "tile.mscatter");
    });

namespace {
constexpr int kMgatherGatherOobUndefined = 0;
constexpr int kMgatherGatherOobZero = 3;

bool IsMgatherElementDtype(const DataType& dtype) {
  return dtype == DataType::INT8 || dtype == DataType::UINT8 || dtype == DataType::INT16 ||
         dtype == DataType::UINT16 || dtype == DataType::INT32 || dtype == DataType::UINT32 ||
         dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32 ||
         dtype == DataType::FP8E4M3FN || dtype == DataType::FP8E5M2 || dtype == DataType::HF8;
}

bool IsStaticContiguousTensor(const TensorType& type) {
  if (!type.tensor_view_.has_value()) return true;
  const TensorView& view = *type.tensor_view_;
  if (view.layout != TensorLayout::ND) return false;
  if (view.stride.empty()) return true;
  if (view.stride.size() != type.shape_.size()) return false;

  int64_t expected_stride = 1;
  for (size_t offset = 0; offset < type.shape_.size(); ++offset) {
    const size_t dim_index = type.shape_.size() - 1 - offset;
    auto stride = As<ConstInt>(view.stride[dim_index]);
    auto dim = As<ConstInt>(type.shape_[dim_index]);
    if (!stride || !dim) return false;
    if (dim->value_ != 1 && stride->value_ != expected_stride) return false;
    expected_stride *= dim->value_;
  }
  return true;
}

bool IsNdTensor(const TensorType& type) {
  return !type.tensor_view_.has_value() || type.tensor_view_->layout == TensorLayout::ND;
}
}  // namespace

/// Deduce the result type of `tile.mgather`.
///
/// The output space decides both the index carrier and the shape rule:
/// * `Vec` output: `idx` is an INT32 tile. `coalesce=elem` copies the index
///   tile's shape; `coalesce=row` turns a `[1, R]`/`[R, 1]` index into `[R, C]`
///   using `mem`'s element extent.
/// * `Mat` output: `idx` is an INT32 GM tensor and the result is a col-major L0
///   tile. `coalesce=elem` additionally requires a distinct GM scratch buffer;
///   `coalesce=row` accepts only an optional `valid_shape`.
///
/// Both paths converge on a static output shape and reject an explicit
/// `valid_shape` that exceeds it.
TypePtr DeduceTileMgatherType(const std::vector<ExprPtr>& args,
                              const std::vector<std::pair<std::string, std::any>>& kwargs,
                              const std::string& op_name) {
  CHECK(args.size() >= 2 && args.size() <= 4)
      << "The operator " << op_name
      << " requires (mem, idx), optionally followed by scratch and/or valid_shape, but got " << args.size()
      << " arguments";

  auto mem_type = AsTensorTypeLike(args[0]->GetType());
  CHECK(mem_type) << "The operator " << op_name
                  << " requires mem to be a TensorType or DistributedTensorType, but got "
                  << args[0]->GetType()->TypeName();
  CHECK(IsMgatherElementDtype(mem_type->dtype_))
      << "The operator " << op_name
      << " requires mem dtype in {I8, U8, I16, U16, I32, U32, FP16, BF16, FP32, "
         "FP8E4M3FN, FP8E5M2, HF8}, but got "
      << mem_type->dtype_.ToString();
  CHECK(!mem_type->shape_.empty()) << "The operator " << op_name
                                   << " requires mem to have at least one dimension";

  // Three kwargs select the dispatch: row vs elem coalescing, the out-of-bounds
  // policy, and the output space (Vec tile vs Mat GM).
  int coalesce = GetKwarg<int>(kwargs, "coalesce", static_cast<int>(MgatherCoalesceMode::kRow));
  CHECK(coalesce == static_cast<int>(MgatherCoalesceMode::kRow) ||
        coalesce == static_cast<int>(MgatherCoalesceMode::kElem))
      << "The operator " << op_name << " requires coalesce in {0 (row), 1 (elem)}, but got " << coalesce;
  int gather_oob = GetKwarg<int>(kwargs, "gather_oob", kMgatherGatherOobUndefined);
  CHECK(gather_oob >= kMgatherGatherOobUndefined && gather_oob <= kMgatherGatherOobZero)
      << "The operator " << op_name
      << " requires gather_oob in {0 (undefined), 1 (clamp), 2 (wrap), 3 (zero)}, but got " << gather_oob;
  MemorySpace target_memory = GetKwarg<MemorySpace>(kwargs, "target_memory", MemorySpace::Vec);
  CHECK(target_memory == MemorySpace::Vec || target_memory == MemorySpace::Mat)
      << "The operator " << op_name << " requires target_memory to be Vec or Mat";

  std::vector<ExprPtr> output_shape;
  std::vector<ExprPtr> output_valid_shape;
  TileView tile_view;
  if (target_memory == MemorySpace::Vec) {
    // Vec output: the index is an on-chip tile. Elem mode keeps its layout;
    // row mode expands a vector index along mem's last (element) extent.
    CHECK_SPAN(!mem_type->tensor_view_ || !IsMxTensorLayout(mem_type->tensor_view_->layout), args[0]->span_)
        << "The operator " << op_name << " with Vec output does not support MX-layout source tensors";
    CHECK(args.size() == 2) << "The operator " << op_name << " permits scratch only for Mat elem mode";
    auto idx_type = As<TileType>(args[1]->GetType());
    CHECK(idx_type) << "The operator " << op_name
                    << " with Vec output requires idx to be a TileType, but got "
                    << args[1]->GetType()->TypeName();
    CHECK(idx_type->dtype_ == DataType::INT32)
        << "The operator " << op_name << " requires idx dtype to be INT32, but got "
        << idx_type->dtype_.ToString();
    CHECK(idx_type->shape_.size() == 2)
        << "The operator " << op_name << " requires a 2D idx tile, but got rank " << idx_type->shape_.size();
    const TileView idx_view = tile_view_semantics::GetEffectiveTileView(*idx_type);
    if (coalesce == static_cast<int>(MgatherCoalesceMode::kElem)) {
      output_shape = idx_type->shape_;
      output_valid_shape = idx_view.valid_shape;
    } else {
      CHECK(mem_type->shape_.size() >= 2)
          << "The operator " << op_name
          << " row mode requires mem rank >= 2 so rows have an element dimension, but got rank "
          << mem_type->shape_.size();
      auto first_dim = As<ConstInt>(idx_type->shape_[0]);
      auto second_dim = As<ConstInt>(idx_type->shape_[1]);
      CHECK(first_dim && second_dim) << "The operator " << op_name
                                     << " row mode requires a static [1, R] or [R, 1] idx shape";
      const bool row_vector = first_dim->value_ == 1;
      const bool column_vector = second_dim->value_ == 1;
      CHECK(row_vector || column_vector)
          << "The operator " << op_name << " row mode requires a [1, R] or [R, 1] idx shape, but got ["
          << first_dim->value_ << ", " << second_dim->value_ << "]";
      const size_t row_dim = row_vector ? 1 : 0;
      output_shape = {idx_type->shape_[row_dim], mem_type->shape_.back()};
      CHECK(idx_view.valid_shape.size() == 2)
          << "The operator " << op_name << " requires a 2D idx valid shape";
      output_valid_shape = {idx_view.valid_shape[row_dim], mem_type->shape_.back()};
    }
    tile_view.blayout = TileLayout::row_major;
  } else {
    // Mat output: the index is a GM INT32 tensor and the result is addressed as
    // a col-major L0 tile. Elem mode stages through a caller-provided scratch
    // buffer; row mode has no scratch and only accepts an optional valid_shape.
    CHECK(IsNdTensor(*mem_type)) << "The operator " << op_name
                                 << " with Mat output requires mem to use ND tensor layout";
    auto idx_type = AsTensorTypeLike(args[1]->GetType());
    CHECK(idx_type) << "The operator " << op_name
                    << " with Mat output requires idx to be a GM TensorType, but got "
                    << args[1]->GetType()->TypeName();
    CHECK(IsNdTensor(*idx_type)) << "The operator " << op_name
                                 << " with Mat output requires idx to use ND tensor layout";
    CHECK(idx_type->dtype_ == DataType::INT32)
        << "The operator " << op_name << " requires Mat idx dtype to be INT32, but got "
        << idx_type->dtype_.ToString();
    CHECK(idx_type->shape_.size() == 2)
        << "The operator " << op_name << " requires a 2D Mat idx tensor, but got rank "
        << idx_type->shape_.size();
    if (coalesce == static_cast<int>(MgatherCoalesceMode::kElem)) {
      CHECK(args.size() == 3 || args.size() == 4)
          << "The operator " << op_name
          << " Mat elem mode requires GM scratch and optionally accepts valid_shape";
      CHECK(args[2].get() != args[0].get() && args[2].get() != args[1].get())
          << "The operator " << op_name
          << " Mat elem scratch must not alias mem or idx; use a distinct GM tensor";
      auto scratch_type = AsTensorTypeLike(args[2]->GetType());
      CHECK(scratch_type) << "The operator " << op_name << " Mat elem scratch must be a GM tensor";
      CHECK(scratch_type->dtype_ == mem_type->dtype_)
          << "The operator " << op_name << " Mat elem scratch dtype must match mem dtype";
      CHECK(IsStaticContiguousTensor(*scratch_type))
          << "The operator " << op_name << " Mat elem scratch must be a contiguous ND tensor";
      output_shape = idx_type->shape_;
      int64_t output_elements = 1;
      for (const auto& dim : output_shape) {
        auto constant = As<ConstInt>(dim);
        CHECK(constant) << "The operator " << op_name << " Mat elem output shape must be static";
        output_elements *= constant->value_;
      }
      int64_t scratch_elements = 1;
      for (const auto& dim : scratch_type->shape_) {
        auto constant = As<ConstInt>(dim);
        CHECK(constant) << "The operator " << op_name << " Mat elem scratch shape must be static";
        scratch_elements *= constant->value_;
      }
      CHECK(scratch_elements >= output_elements)
          << "The operator " << op_name << " Mat elem scratch requires at least " << output_elements
          << " elements, but got " << scratch_elements;
    } else {
      CHECK(args.size() == 2 || args.size() == 3)
          << "The operator " << op_name << " Mat row mode accepts only an optional valid_shape";
      CHECK(mem_type->shape_.size() >= 2)
          << "The operator " << op_name << " Mat row mode requires mem rank >= 2";
      auto first_dim = As<ConstInt>(idx_type->shape_[0]);
      CHECK(first_dim && first_dim->value_ == 1)
          << "The operator " << op_name << " Mat row mode requires a [1, R] GM idx tensor";
      output_shape = {idx_type->shape_[1], mem_type->shape_.back()};
    }
    // Both Mat paths converge on a static, fractal-aligned physical shape.
    auto output_rows = As<ConstInt>(output_shape[0]);
    auto output_cols = As<ConstInt>(output_shape[1]);
    CHECK(output_rows && output_cols) << "The operator " << op_name << " Mat output shape must be static";
    const int64_t element_bytes = static_cast<int64_t>(mem_type->dtype_.GetByte());
    CHECK(element_bytes > 0) << "The operator " << op_name << " requires a byte-addressable mem dtype";
    const int64_t c0 = 32 / element_bytes;
    CHECK(output_rows->value_ % 16 == 0)
        << "The operator " << op_name << " Mat output rows must be a multiple of 16";
    CHECK(output_cols->value_ % c0 == 0)
        << "The operator " << op_name << " Mat output cols must be a multiple of " << c0;
    // An explicit valid_shape, when present, must be constant and fit the
    // physical output; otherwise the full output is valid.
    output_valid_shape = output_shape;
    const size_t valid_shape_index = coalesce == static_cast<int>(MgatherCoalesceMode::kElem) ? 3 : 2;
    if (args.size() > valid_shape_index) {
      auto valid_shape = As<MakeTuple>(args[valid_shape_index]);
      CHECK(valid_shape) << "The operator " << op_name
                         << " Mat valid_shape must be a MakeTuple of compile-time constants";
      CHECK(valid_shape->elements_.size() == output_shape.size())
          << "The operator " << op_name << " Mat valid_shape must have rank " << output_shape.size()
          << ", but got " << valid_shape->elements_.size();
      output_valid_shape.clear();
      for (size_t i = 0; i < valid_shape->elements_.size(); ++i) {
        auto valid_dim = As<ConstInt>(valid_shape->elements_[i]);
        auto physical_dim = As<ConstInt>(output_shape[i]);
        CHECK(valid_dim) << "The operator " << op_name << " Mat valid_shape element " << i
                         << " must be a compile-time constant";
        CHECK(valid_dim->value_ > 0 && valid_dim->value_ <= physical_dim->value_)
            << "The operator " << op_name << " requires 0 < Mat valid_shape[" << i << "] <= output_shape["
            << i << "], but got " << valid_dim->value_ << " and " << physical_dim->value_;
        output_valid_shape.push_back(valid_shape->elements_[i]);
      }
    }
    tile_view.blayout = TileLayout::col_major;
    tile_view.slayout = TileLayout::row_major;
  }

  tile_view.valid_shape = output_valid_shape;
  return std::make_shared<TileType>(output_shape, mem_type->dtype_, std::nullopt, tile_view);
}

REGISTER_OP("tile.mgather")
    .set_op_category("TileOp")
    .set_description(
        "Gather-load rows or elements from a GM tensor into a fresh Vec or Mat tile "
        "(maps to pto.mgather)")
    .add_argument("mem", "GM source table (TensorType or DistributedTensorType)")
    .add_argument("idx", "INT32 2D index tile for Vec, or GM tensor for Mat")
    .add_argument("scratch", "Optional GM scratch tensor for Mat elem mode")
    .add_argument("valid_shape", "Optional 2D written region for Mat output")
    .set_attr<int>("coalesce")
    .set_attr<int>("gather_oob")
    .set_attr<MemorySpace>("target_memory")
    .set_output_memory_from_kwarg("target_memory", MemorySpace::Vec)
    .not_inplace_safe()
    // Argument 2 is the GM `scratch` tensor only in Mat *elem* mode, where the
    // gathered elements are staged through it. In Mat row mode that position
    // holds `valid_shape`, and in Vec mode it is absent — declaring an
    // unconditional write there would claim a tuple operand is a written
    // buffer and could promote a read-only parameter to an output.
    .set_arg_effect(2,
                    [](const std::vector<std::pair<std::string, std::any>>& kwargs) {
                      const bool mat_output =
                          GetMemorySpaceKwarg(kwargs, "target_memory", MemorySpace::Vec) == MemorySpace::Mat;
                      const bool elem_mode =
                          GetIntKwarg(kwargs, "coalesce", static_cast<int>(MgatherCoalesceMode::kRow)) ==
                          static_cast<int>(MgatherCoalesceMode::kElem);
                      return mat_output && elem_mode ? ArgEffect::Write : ArgEffect::Read;
                    })
    .set_write_channel(WriteChannel::Dma)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileMgatherType(args, kwargs, "tile.mgather");
    });

REGISTER_OP("tile.move")
    .set_op_category("TileOp")
    .functional_execution_memory_access()
    .set_description(
        "Move a tile between memory levels, optionally applying a FIXPIPE scale on Acc-to-Mat writeback")
    .add_argument("tile", "Input tile (TileType)")
    .add_argument("scale", "Optional scalar FIXPIPE control or packed per-column tile in Mem.Scaling")
    .set_attr<DataType>("dtype")
    .set_attr<int>("st_phase")
    .set_attr<double>("pre_quant")
    .set_attr<bool>("pre_relu")
    .set_input_memory(1, MemorySpace::Scaling)
    .set_attr<MemorySpace>("target_memory")
    .set_attr<TileLayout>("blayout")
    .set_attr<TileLayout>("slayout")
    // PTO TMOV requires distinct source and destination addresses. Keep memory
    // planners from placing the result on any input buffer; baked-address PTO
    // codegen also validates this invariant for explicit or hand-built aliases.
    .not_inplace_safe()
    .set_output_memory_from_kwarg("target_memory", MemorySpace::Vec)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileMoveType(args, kwargs, "tile.move");
    });

// tile.alloc is emitted by InitMemRef, which runs after ExpandMixedKernel —
// by then the program is already split into AIC/AIV functions and the
// classification is only consulted by the expanded-kernel verifier. VECTOR
// preserves the pre-refactor behavior (tile.* fallback → VECTOR); a future
// refinement could classify by the memory_space arg if a use case arises.
REGISTER_OP("tile.alloc")
    .set_op_category("TileOp")
    .no_execution_memory_access()
    .set_description("Declare on-chip memory allocation, returning a Ptr")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .add_argument("memory_space", "Memory space (int enum value)")
    .add_argument("size", "Size in bytes (scalar)")
    // `pinned` marks an author-declared allocation (one-argument `pl.MemRef`).
    // PyPTO memory planners leave such a buffer's membership exactly as the
    // author wrote it: they neither pack other tiles into it nor move its
    // tiles elsewhere.
    .set_attr<bool>("pinned")
    .no_memory_spec()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileAllocType(args, kwargs, "tile.alloc");
    });

REGISTER_OP("tile.full")
    .set_op_category("TileOp")
    .functional_execution_memory_access()
    .set_description("Create a tile of specified shape and filling value in UB")
    .add_argument("shape", "Shape dimensions (TupleType of ScalarType(INT64))")
    .add_argument("value", "Filling value (ConstInt or ConstFloat)")
    .set_attr<DataType>("dtype")
    .set_output_memory(MemorySpace::Vec)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileFullType(args, kwargs, "tile.full");
    });

REGISTER_OP("tile.ci")
    .set_op_category("TileOp")
    .functional_execution_memory_access()
    .set_description("Generate a contiguous integer sequence into a destination tile (pto.tci)")
    .add_argument("start", "Starting integer scalar (must match dst dtype)")
    .add_argument("shape", "Destination shape (TupleType of ConstInt)")
    .add_argument("tmp", "Optional A2/A3 scratch tile (FP32 Vec)")
    .set_attr<DataType>("dtype")
    .set_attr<bool>("descending")
    .set_input_memory(2, MemorySpace::Vec)
    // The A2/A3 PTOAS level3 TCI form takes tmp as an explicit scratch input
    // and may still read it while producing dst, so MemoryReuse cannot recycle
    // tmp's allocation for the output. A5 normally uses the tmp-free form, and
    // InitMemRef never synthesizes this operand for A5.
    .forbid_output_alias(2)
    .set_output_memory(MemorySpace::Vec)
    // NOT declared lane-invariant, for two independent reasons: automatic AIV
    // splitting refuses tile.ci outright (IsUnsupportedAutoSplitGenerator), and
    // DeduceTileCiType pins the tmp extent anyway, so the type-consistency check
    // decides it without metadata.
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileCiType(args, kwargs, "tile.ci");
    });

REGISTER_OP("tile.tri")
    .set_op_category("TileOp")
    .set_description("Generate a lower/upper triangular mask tile (pto.ttri)")
    .add_argument("diagonal", "Diagonal offset scalar (INT32)")
    .add_argument("shape", "Destination shape (2D TupleType of ConstInt)")
    .add_argument("valid_shape", "Optional written region (2D TupleType of ConstInt, <= shape)")
    .set_attr<DataType>("dtype")
    .set_attr<bool>("upper")
    .set_output_memory(MemorySpace::Vec)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileTriType(args, kwargs, "tile.tri");
    });

REGISTER_OP("tile.random")
    .set_op_category("TileOp")
    .functional_execution_memory_access()
    .set_description("Generate counter-based pseudo-random values into a destination tile (pto.trandom)")
    .add_argument("key0", "First key word (INT32 scalar)")
    .add_argument("key1", "Second key word (INT32 scalar)")
    .add_argument("counter0", "Counter word 0 (INT32 scalar)")
    .add_argument("counter1", "Counter word 1 (INT32 scalar)")
    .add_argument("counter2", "Counter word 2 (INT32 scalar)")
    .add_argument("counter3", "Counter word 3 (INT32 scalar)")
    .add_argument("shape", "Destination shape (TupleType of ConstInt)")
    .add_argument("valid_shape", "Optional written region (TupleType of ConstInt, <= shape)")
    .set_attr<DataType>("dtype")
    .set_attr<int>("rounds")
    .set_output_memory(MemorySpace::Vec)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileRandomType(args, kwargs, "tile.random");
    });

}  // namespace ir
}  // namespace pypto
