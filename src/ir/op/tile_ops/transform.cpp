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
 * @file transform.cpp
 * @brief Shape transformation tile operations (slice, reshape, transpose)
 *
 * This file implements shape transformation operations for tiles including
 * slice, reshape and transpose operations.
 */

#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/reinterpret_view_semantics.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {

namespace {
// ============================================================================
// Helper Functions (file-local)
// ============================================================================

/**
 * @brief Normalize axis index to handle negative indexing
 *
 * @param axis The axis index (can be negative)
 * @param ndim The number of dimensions
 * @return The normalized axis index
 */
int NormalizeAxis(int axis, size_t ndim) {
  if (axis < 0) {
    axis += static_cast<int>(ndim);
  }
  CHECK(axis >= 0 && axis < static_cast<int>(ndim))
      << "Axis " << axis << " is out of range for " << ndim << "D tile";
  return axis;
}

/**
 * @brief Compute the product of shape dimensions (for static shapes)
 *
 * @param shape The shape dimensions
 * @return The product if all dimensions are ConstInt, -1 otherwise
 */
int64_t ComputeShapeProduct(const std::vector<ExprPtr>& shape) {
  int64_t product = 1;
  for (const auto& dim : shape) {
    auto const_dim = As<ConstInt>(dim);
    if (!const_dim) {
      return -1;  // Dynamic shape, cannot compute product
    }
    product *= const_dim->value_;
  }
  return product;
}

/**
 * @brief Validate that all elements of a TupleType are ScalarType with an index-like dtype
 *
 * @param tuple_type The tuple type whose elements to validate
 * @param op_name Name of the operation (for error messages)
 * @param arg_name Name of the argument (for error messages), e.g. "shape" or "offset"
 */
void ValidateIndexTupleElements(const TupleTypePtr& tuple_type, const std::string& op_name,
                                const std::string& arg_name) {
  for (size_t i = 0; i < tuple_type->types_.size(); ++i) {
    auto scalar_type = As<ScalarType>(tuple_type->types_[i]);
    CHECK(scalar_type) << op_name << " " << arg_name << " tuple element " << i
                       << " must be ScalarType, but got " << tuple_type->types_[i]->TypeName();
    CHECK(scalar_type->dtype_.IsIndexLike())
        << op_name << " " << arg_name << " tuple element " << i
        << " must have dtype INT64, UINT64, or INDEX, but got " << scalar_type->dtype_.ToString();
  }
}

}  // anonymous namespace

// ============================================================================
// Type Inference Functions
// ============================================================================

TypePtr DeduceTileSliceType(const std::vector<ExprPtr>& args,
                            const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // tile.slice: (input, shape, offset[, valid_shape[, drop_dims]]).
  //   - valid_shape (4th arg): an empty MakeTuple means "no valid_shape".
  //   - drop_dims (5th arg): a MakeTuple of ConstInt listing axes to erase from
  //     the result type (numpy-style rank reduction); each listed axis must be a
  //     static unit dim of `shape`. An empty / absent operand drops nothing.
  // Tile floor: tiles are physically 2D, so if rank reduction would take the
  // result below 2D it is clamped back to 2D by prepending unit axes.
  CHECK(args.size() >= 3 && args.size() <= 5)
      << "tile.slice requires 3-5 arguments (input, shape, offset[, valid_shape[, drop_dims]]), but got "
      << args.size();

  // First argument must be TileType
  auto tile_type = As<TileType>(args[0]->GetType());
  CHECK(tile_type) << "tile.slice requires first argument to be a TileType, but got "
                   << args[0]->GetType()->TypeName();

  // Second argument must be TupleType (shape)
  auto shape_tuple_type = As<TupleType>(args[1]->GetType());
  CHECK(shape_tuple_type) << "tile.slice requires shape to be TupleType, but got "
                          << args[1]->GetType()->TypeName();

  // Validate all shape elements are ScalarType(INT64, UINT64, or INDEX)
  ValidateIndexTupleElements(shape_tuple_type, "tile.slice", "shape");

  auto shape_tuple = As<MakeTuple>(args[1]);
  CHECK(shape_tuple) << "tile.slice shape must be a MakeTuple with static compile-time dimensions";

  // Third argument must be TupleType (offset)
  auto offset_tuple_type = As<TupleType>(args[2]->GetType());
  CHECK(offset_tuple_type) << "tile.slice requires offset to be TupleType, but got "
                           << args[2]->GetType()->TypeName();

  // Validate all offset elements are ScalarType(INT64, UINT64, or INDEX)
  ValidateIndexTupleElements(offset_tuple_type, "tile.slice", "offset");
  CHECK(offset_tuple_type->types_.size() == shape_tuple_type->types_.size())
      << "tile.slice requires offset and shape to have the same rank, but got offset rank "
      << offset_tuple_type->types_.size() << " and shape rank " << shape_tuple_type->types_.size();

  std::vector<ExprPtr> new_shape;
  new_shape.reserve(shape_tuple->elements_.size());
  for (size_t i = 0; i < shape_tuple->elements_.size(); ++i) {
    auto static_dim = As<ConstInt>(shape_tuple->elements_[i]);
    CHECK(static_dim) << "tile.slice shape element " << i
                      << " must be a compile-time constant so InitMemRef can allocate storage";
    CHECK(static_dim->value_ > 0) << "tile.slice shape element " << i << " must be positive, got "
                                  << static_dim->value_;
    new_shape.push_back(shape_tuple->elements_[i]);
  }

  // valid_shape (4th arg) is a *request*, given at the full pre-reduction rank.
  // An empty tuple is the explicit "no valid_shape" form (so callers can pass
  // drop_dims as the 5th arg without supplying a custom valid_shape).
  std::vector<ExprPtr> requested_valid;
  if (args.size() >= 4) {
    auto valid_shape_tuple_type = As<TupleType>(args[3]->GetType());
    CHECK_SPAN(valid_shape_tuple_type, args[3]->span_)
        << "tile.slice requires valid_shape to be TupleType, but got " << args[3]->GetType()->TypeName();
    if (!valid_shape_tuple_type->types_.empty()) {
      ValidateIndexTupleElements(valid_shape_tuple_type, "tile.slice", "valid_shape");
      requested_valid = ExtractTupleElements(args[3], valid_shape_tuple_type->types_.size());
    }
  }

  const std::vector<ExprPtr> offsets = ExtractTupleElements(args[2], offset_tuple_type->types_.size());

  // A slice is a window into the source tile, so it can never be valid where the
  // source is not, and its window must lie inside the source allocation.
  //
  // There is deliberately no `clamp` escape hatch here, unlike tensor.slice: an
  // on-chip window has nothing that could clamp it. `pto.subview` is a pure view
  // (CheckSubviewTileCompat does no bounds work) and the Mat/Vec fold in
  // CanonicalizeTileSlice turns the window into a `tile.extract`, whose ISA
  // TEXTRACT bounds are hard. A GM window can overhang because the emitted view
  // shape is clamped and the strided-Tensor runtime enforces the bound; a tile
  // window that overhangs is simply unrepresentable, so it stays an error.
  //
  // The window here is always full-rank: offset rank == shape rank is checked
  // above, and a tile shape has the source's rank by construction. tensor.slice
  // additionally guards for a lower-rank reinterpreting window, which tiles have
  // no equivalent of.
  std::vector<ExprPtr> valid_shape = InferWindowReadValidShape({
      /*source_physical=*/tile_type->shape_,
      /*source_valid=*/GetValidShape(tile_type),
      /*offsets=*/offsets,
      /*window=*/new_shape,
      /*requested_valid=*/requested_valid,
      /*kind=*/WindowReadKind::kExactWindow,
      /*clamp=*/false,
      /*op_name=*/"tile.slice",
      /*bounds_remedy=*/
      "An on-chip window has no clamping mechanism, so it must fit: keep offset + shape inside the "
      "source tile, or clamp the read at the tensor boundary with pl.load(..., clamp=True) and slice "
      "the resulting tile in bounds",
      /*span=*/args[0]->span_,
  });

  // Optional drop_dims (5th arg): axes erased from the result type, validated
  // against the full pre-reduction shape. Apply to both the static shape and the
  // valid_shape, then clamp back up to 2D (tiles are physically 2D) by prepending
  // unit axes if the natural result would be < 2D.
  const ExprPtr drop_dims_arg = args.size() == 5 ? args[4] : nullptr;
  const std::vector<int64_t> drop_dims = ParseSliceDropDims(drop_dims_arg, new_shape, "tile.slice");
  if (!drop_dims.empty()) {
    ValidateDropDimsValidExtents(drop_dims, valid_shape, "tile.slice", args[0]->span_);
    new_shape = ApplyDropDims(new_shape, drop_dims);
    valid_shape = ApplyDropDims(valid_shape, drop_dims);
    if (new_shape.size() < 2) {
      // Reuse the dtype of an existing static shape element for the synthetic unit axes.
      auto first_dim = As<ConstInt>(shape_tuple->elements_[0]);
      const DataType dim_dtype = first_dim->dtype();
      const size_t pad = 2 - new_shape.size();
      std::vector<ExprPtr> unit_axes(pad);
      for (size_t i = 0; i < pad; ++i) {
        unit_axes[i] = std::make_shared<ConstInt>(1, dim_dtype, args[1]->span_);
      }
      new_shape.insert(new_shape.begin(), unit_axes.begin(), unit_axes.end());
      valid_shape.insert(valid_shape.begin(), unit_axes.begin(), unit_axes.end());
    }
  }

  if (tile_type->dtype_.IsPackedFp4() && tile_type->GetMemorySpace() == MemorySpace::Left &&
      new_shape.size() == 2) {
    const auto source_rows = As<ConstInt>(tile_type->shape_[0]);
    const auto result_rows = As<ConstInt>(new_shape[0]);
    CHECK_SPAN(!result_rows || result_rows->value_ != 1 || (source_rows && source_rows->value_ == 1),
               args[0]->span_)
        << "tile.slice cannot reduce a packed FP4 Left matrix to one carrier row; "
        << "this geometry is reserved for a K-packed GEMV vector";
  }

  // Slice produces a window over the source tile.  PTO's pto.subview semantics
  // require the result tile_buf to share dtype, memory space, and the five
  // tile-config fields (blayout, slayout, fractal, pad, compact) with the source.
  // Inherit only those fields from the source TileView; recompute the
  // window-specific fields (valid_shape and physical stride/start_offset are
  // inherent to the slice itself, not the parent buffer).  Tiles without an
  // explicit TileView fall back to inferring layout from shape (covers
  // intermediate IR built before backend-level allocation).
  TileView tile_view;
  if (tile_type->tile_view_.has_value()) {
    const auto& src_v = *tile_type->tile_view_;
    tile_view.blayout = src_v.blayout;
    tile_view.slayout = src_v.slayout;
    tile_view.fractal = src_v.fractal;
    tile_view.pad = src_v.pad;
    tile_view.compact = src_v.compact;
  } else if (tile_type->dtype_.IsPackedFp4() || tile_type->memory_space_ == MemorySpace::Left ||
             tile_type->memory_space_ == MemorySpace::Right) {
    // A view preserves its L0 operand's physical layout and the packing axis
    // of a packed column, even when that layout is implicit on the source.
    tile_view_semantics::SetTileLayout(
        tile_view, tile_view_semantics::GetImplicitTileLayout(tile_type->shape_, tile_type->memory_space_));
  } else {
    tile_view.blayout = tile_view_semantics::InferImplicitTileLayoutFromShape(new_shape);
  }
  tile_view.valid_shape = valid_shape;

  // Optional pad_value kwarg overrides the inherited pad mode.  When the user
  // explicitly requests padding on a slice, codegen will reject it via
  // CheckSubviewTileCompat (pto.subview is a pure view and cannot pad) and
  // direct callers to use tile.fillpad on the slice result.
  bool pad_value_specified = false;
  PadValue pad_value = PadValue::null;
  for (const auto& [k, v] : kwargs) {
    if (k != "pad_value") continue;
    CHECK(v.type() == typeid(PadValue))
        << "tile.slice pad_value must be a PadValue enum, got " << v.type().name();
    pad_value = std::any_cast<PadValue>(v);
    CHECK(pad_value == PadValue::null || pad_value == PadValue::zero || pad_value == PadValue::max ||
          pad_value == PadValue::min)
        << "tile.slice pad_value has invalid enum value: " << static_cast<int>(pad_value);
    pad_value_specified = true;
    break;
  }
  if (pad_value_specified) {
    tile_view.pad = pad_value;
  }

  return std::make_shared<TileType>(new_shape, tile_type->dtype_, std::nullopt, tile_view);
}

TypePtr DeduceTileReshapeType(const std::vector<ExprPtr>& args,
                              const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // tile.reshape requires exactly 2 arguments: input tile and shape tuple
  CHECK(args.size() == 2) << "tile.reshape requires exactly 2 arguments (input, shape), but got "
                          << args.size();

  // First argument must be TileType
  auto tile_type = As<TileType>(args[0]->GetType());
  CHECK(tile_type) << "tile.reshape requires first argument to be a TileType, but got "
                   << args[0]->GetType()->TypeName();
  CHECK_SPAN(!tile_type->dtype_.IsPackedFp4(), args[0]->span_)
      << "tile.reshape is not supported for FP4E2M1X2/FP4E1M2X2 (see docs/en/dev/fp4.md)";

  // Second argument must be TupleType (shape)
  auto shape_tuple_type = As<TupleType>(args[1]->GetType());
  CHECK(shape_tuple_type) << "tile.reshape requires shape to be TupleType, but got "
                          << args[1]->GetType()->TypeName();

  // Validate all shape elements are ScalarType(INT64, UINT64, or INDEX)
  ValidateIndexTupleElements(shape_tuple_type, "tile.reshape", "shape");

  // Extract new shape dimensions
  // If args[1] is MakeTuple, extract elements directly to preserve constants
  // Otherwise use TupleGetItemExpr for runtime tuples
  std::vector<ExprPtr> new_shape;
  new_shape.reserve(shape_tuple_type->types_.size());

  if (auto make_tuple = As<MakeTuple>(args[1])) {
    // MakeTuple: extract elements directly to preserve ConstInt
    new_shape = make_tuple->elements_;
  } else {
    // Runtime tuple: use TupleGetItemExpr
    for (size_t i = 0; i < shape_tuple_type->types_.size(); ++i) {
      new_shape.emplace_back(
          std::make_shared<TupleGetItemExpr>(args[1], static_cast<int>(i), args[1]->span_));
    }
  }

  // For static shapes, verify that the total number of elements matches
  int64_t old_product = ComputeShapeProduct(tile_type->shape_);
  int64_t new_product = ComputeShapeProduct(new_shape);

  if (old_product > 0 && new_product > 0) {
    CHECK(old_product == new_product) << "tile.reshape: cannot reshape tile of size " << old_product
                                      << " into shape with size " << new_product;
  }

  // Return new TileType with reshaped dimensions and same dtype. Tensor and tile
  // reshape share one no-widening mapping, so ConvertTensorToTileOps cannot
  // rewrite a tensor.reshape into a tile.reshape that widens the region back.
  TileView tile_view;
  const TileView source_view = tile_view_semantics::GetEffectiveTileView(*tile_type);
  tile_view.valid_shape =
      ComputeReshapeValidShape(GetValidShape(tile_type), tile_type->shape_, new_shape,
                               source_view.blayout == TileLayout::row_major, args[0]->span_, "tile.reshape");
  tile_view.pad = source_view.pad;
  tile_view.compact = source_view.compact;

  if (tile_view_semantics::ShapeExprListsEquivalent(new_shape, tile_type->shape_)) {
    // An identity reshape does not move bytes, so it is a view onto the same address
    // arithmetic: it keeps the WHOLE source view -- layout triple, `stride` and
    // `start_offset` included -- and the source's memory space. Rebuilding the view from
    // the shape instead yields the space-agnostic flat default, which
    // `NormalizeImplicitTileView` rescues only for a view that collapses -- and an Acc box
    // that is narrowed, padded or declared compact never does, so the flat layout would
    // stick and its reader would walk L0C as if it were a plain row-major buffer
    // (issue #2470). Dropping an explicit `stride` / `start_offset` would relocate a
    // strided sub-view outright.
    TileView identity_view = source_view;
    identity_view.valid_shape = tile_view.valid_shape;
    return std::make_shared<TileType>(new_shape, tile_type->dtype_, std::nullopt, identity_view,
                                      tile_type->GetMemorySpace());
  }

  tile_view.blayout = tile_view_semantics::InferImplicitTileLayoutFromShape(new_shape);

  return std::make_shared<TileType>(new_shape, tile_type->dtype_, std::nullopt, tile_view);
}

TypePtr DeduceTileStorageViewType(const std::vector<ExprPtr>& args,
                                  const std::vector<std::pair<std::string, std::any>>& kwargs) {
  constexpr const char* kOpName = "tile.storage_view";
  CHECK(args.size() == 3) << kOpName << " requires a tile, shape, and byte offset";
  const auto source = As<TileType>(args[0]->GetType());
  CHECK_SPAN(source && source->shape_.size() == 2, args[0]->span_) << kOpName << " requires a 2D source tile";
  const auto space = source->GetMemorySpace();
  CHECK_SPAN(!space || *space == MemorySpace::Vec || *space == MemorySpace::Mat || *space == MemorySpace::Acc,
             args[0]->span_)
      << kOpName << " requires Vec (UB), Mat (L1), or Acc (L0C) storage";
  auto shape = reinterpret_view_semantics::ExtractShape(args[1], kOpName);
  CHECK_SPAN(shape.size() == 2, args[1]->span_) << kOpName << " requires a 2D shape";
  const auto offset_type = As<ScalarType>(args[2]->GetType());
  CHECK_SPAN(offset_type && (offset_type->dtype_.IsInt() || offset_type->dtype_ == DataType::INDEX),
             args[2]->span_)
      << kOpName << " requires an integer byte offset";

  auto view = tile_view_semantics::GetEffectiveTileView(*source);
  CHECK_SPAN(view.compact == CompactMode::null, args[0]->span_)
      << kOpName << " cannot respecify storage with a compact layout";
  // This describes raw storage. Its typed window has its own dimensions and
  // valid extent while retaining the source's block and scatter layouts.
  view.valid_shape = shape;
  view.stride.clear();
  view.start_offset.reset();
  view.pad = PadValue::null;
  const auto dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", kOpName);
  return std::make_shared<TileType>(std::move(shape), dtype, std::nullopt, std::move(view), space);
}

TypePtr DeduceTileReinterpretViewType(const std::vector<ExprPtr>& args,
                                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
  constexpr const char* kOpName = "tile.reinterpret_view";
  CHECK(args.size() == 1 || args.size() == 2)
      << kOpName << " requires 1 or 2 arguments (data[, shape]), but got " << args.size();

  auto tile_type = As<TileType>(args[0]->GetType());
  CHECK_SPAN(tile_type, args[0]->span_)
      << kOpName << " requires data to be a TileType, but got " << args[0]->GetType()->TypeName();
  CHECK_SPAN(!tile_type->shape_.empty(), args[0]->span_)
      << kOpName << " requires a tile rank >= 1, but got " << tile_type->shape_.size();

  const DataType target_dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", kOpName);
  const TileView source_view = tile_view_semantics::GetEffectiveTileView(*tile_type);
  const bool complete_mx_scale_layout =
      (source_view.blayout == TileLayout::row_major && source_view.slayout == TileLayout::row_major) ||
      (source_view.blayout == TileLayout::col_major && source_view.slayout == TileLayout::col_major);
  const bool mx_scale_byte_alias =
      source_view.fractal == tile_view_semantics::kMXScaleFractal && complete_mx_scale_layout &&
      ((tile_type->dtype_ == DataType::UINT8 && target_dtype == DataType::FP8E8M0) ||
       (tile_type->dtype_ == DataType::FP8E8M0 && target_dtype == DataType::UINT8));
  CHECK_SPAN(source_view.slayout == TileLayout::none_box || mx_scale_byte_alias, args[0]->span_)
      << kOpName
      << " only supports flat tiles with slayout=none_box, except UINT8/FP8E8M0 MX-scale byte aliases";
  CHECK_SPAN(source_view.blayout == TileLayout::row_major || source_view.blayout == TileLayout::col_major,
             args[0]->span_)
      << kOpName << " requires row_major or col_major blayout";
  CHECK_SPAN(source_view.blayout != TileLayout::col_major || tile_type->shape_.size() >= 2, args[0]->span_)
      << kOpName << " requires rank >= 2 for col_major layout";
  if (!source_view.stride.empty()) {
    // FP4 decoding can leave explicit dense strides on a fresh cast result.
    // They describe the same packed storage as implicit strides, but only for
    // flat tiles and the full physical shape, not a smaller valid region.
    const auto layout = source_view.blayout == TileLayout::col_major ? TensorLayout::DN : TensorLayout::ND;
    const auto expected_stride =
        tensor_view_semantics::BuildLogicalStridesFromLayout(tile_type->shape_, layout);
    CHECK_SPAN(source_view.slayout == TileLayout::none_box &&
                   tile_view_semantics::ShapeExprListsEquivalent(source_view.stride, expected_stride),
               args[0]->span_)
        << kOpName << " only supports packed flat tiles with canonical strides for their layout";
  }
  if (tile_type->tile_view_.has_value()) {
    if (auto offset = As<ConstInt>(tile_type->tile_view_->start_offset)) {
      CHECK_SPAN(offset->value_ == 0, args[0]->span_)
          << kOpName << " only supports tiles with zero start_offset, got " << offset->value_;
    } else {
      CHECK_SPAN(!tile_type->tile_view_->start_offset, args[0]->span_)
          << kOpName << " only supports tiles without a dynamic start_offset";
    }
  }

  std::optional<std::vector<ExprPtr>> requested_shape;
  if (args.size() == 2) {
    requested_shape = reinterpret_view_semantics::ExtractShape(args[1], kOpName);
    CHECK_SPAN(source_view.blayout != TileLayout::col_major || requested_shape->size() >= 2, args[1]->span_)
        << kOpName << " requires target rank >= 2 for col_major layout";
  }

  // Both dtypes name the same bytes. The packed alias may change the label,
  // but it cannot represent a different pitch, layout or on-chip memory space.
  const bool involves_packed_fp4 = tile_type->dtype_.IsPackedFp4() || target_dtype.IsPackedFp4();
  if (involves_packed_fp4) {
    CHECK_SPAN(tile_type->shape_.size() == 2 && source_view.blayout == TileLayout::row_major, args[0]->span_)
        << kOpName << " FP4 byte alias requires a 2D row_major tile with slayout=none_box";
    const auto memory_space = tile_type->GetMemorySpace();
    CHECK_SPAN(!memory_space.has_value() || *memory_space == MemorySpace::Vec, args[0]->span_)
        << kOpName << " FP4 byte alias requires Vec memory (UB)";
    CHECK_SPAN(!requested_shape.has_value() ||
                   tile_view_semantics::ShapeExprListsEquivalent(*requested_shape, tile_type->shape_),
               args[0]->span_)
        << kOpName << " FP4E2M1X2 aliases require the same shape; reshape the UINT8/INT8 byte view instead";
  }

  const size_t contiguous_axis = source_view.blayout == TileLayout::col_major ? tile_type->shape_.size() - 2
                                                                              : tile_type->shape_.size() - 1;
  auto plan = reinterpret_view_semantics::Resolve(tile_type->shape_, source_view.valid_shape,
                                                  tile_type->dtype_, target_dtype, contiguous_axis,
                                                  requested_shape, kOpName, args[0]->span_);

  TileView result_view = source_view;
  result_view.valid_shape = std::move(plan.valid_shape);
  result_view.pad = reinterpret_view_semantics::NormalizePad(source_view.pad);
  result_view.stride.clear();
  result_view.start_offset = nullptr;
  return std::make_shared<TileType>(std::move(plan.shape), target_dtype, std::nullopt,
                                    std::make_optional(std::move(result_view)), tile_type->memory_space_);
}

TypePtr DeduceTileTransposeType(const std::vector<ExprPtr>& args,
                                const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // The optional tail `tmp` is a scratch buffer required by the 2D pto.ttrans codegen
  // (see MakeTileTransposeCodegenPTO). It is NOT a semantic operand: FlattenTileNdTo2D
  // is the sole owner of scratch materialization, emitting the 4-arg codegen-ready form
  // for both 2D and per-page >2D transposes. High-level callers (DSL, tensor.transpose
  // conversion) therefore pass the 3-arg form (input, axis1, axis2) with no scratch.
  CHECK(args.size() == 3 || args.size() == 4)
      << "tile.transpose requires 3 or 4 arguments (input, axis1, axis2[, tmp]), but got " << args.size();

  auto input_type = As<TileType>(args[0]->GetType());
  CHECK(input_type) << "tile.transpose: first argument (input) must be TileType, but got "
                    << args[0]->GetType()->TypeName();

  const auto& input_shape = input_type->shape_;
  size_t ndim = input_shape.size();

  CHECK(ndim >= 2) << "tile.transpose requires at least 2 dimensions, but got " << ndim;

  if (args.size() == 4) {
    auto tmp_type = As<TileType>(args[3]->GetType());
    CHECK(tmp_type) << "tile.transpose: fourth argument (tmp) must be TileType, but got "
                    << args[3]->GetType()->TypeName();

    CHECK(input_type->dtype_ == tmp_type->dtype_)
        << "tile.transpose: tmp dtype must match input dtype, got input=" << input_type->dtype_.ToString()
        << " tmp=" << tmp_type->dtype_.ToString();
    CHECK(input_type->shape_.size() == tmp_type->shape_.size())
        << "tile.transpose: tmp rank must match input rank, got input rank=" << input_type->shape_.size()
        << " tmp rank=" << tmp_type->shape_.size();
  }

  auto axis1_const = As<ConstInt>(args[1]);
  CHECK(axis1_const) << "tile.transpose requires second argument (axis1) to be a ConstInt";

  auto axis2_const = As<ConstInt>(args[2]);
  CHECK(axis2_const) << "tile.transpose requires third argument (axis2) to be a ConstInt";

  int axis1 = NormalizeAxis(static_cast<int>(axis1_const->value_), ndim);
  int axis2 = NormalizeAxis(static_cast<int>(axis2_const->value_), ndim);

  CHECK(axis1 != axis2) << "tile.transpose: axis1 and axis2 must be different, but got axis1=" << axis1
                        << ", axis2=" << axis2;
  CHECK_SPAN(!input_type->dtype_.IsPackedFp4(), args[0]->span_)
      << "tile.transpose does not support FP4E2M1X2/FP4E1M2X2; PTOAS ttrans has no packed FP4 lowering";

  std::vector<ExprPtr> new_shape = input_shape;
  std::swap(new_shape[axis1], new_shape[axis2]);

  TileView tile_view;
  tile_view.valid_shape = GetValidShape(input_type);
  std::swap(tile_view.valid_shape[axis1], tile_view.valid_shape[axis2]);
  return std::make_shared<TileType>(new_shape, input_type->dtype_, std::nullopt, tile_view);
}

TypePtr DeduceTileTransposeViewType(const std::vector<ExprPtr>& args,
                                    const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // tile.transpose_view(input) — zero-copy fractal-layout reinterpretation that swaps
  // the trailing two dims and maps the block/scatter layout to its transpose
  // dual (NZ<->ZN, NN<->ZZ, ND<->DN). A tile and its dual over the same bytes are
  // mutual transposes, so the result aliases the source buffer byte-for-byte —
  // no data movement is emitted in codegen, and
  // InitMemRef shares the source MemRef via set_output_memory_inherit_input.
  CHECK(args.size() == 1) << "tile.transpose_view requires exactly 1 argument (input), but got "
                          << args.size();

  auto tile_type = As<TileType>(args[0]->GetType());
  CHECK(tile_type) << "tile.transpose_view requires input to be a TileType, but got "
                   << args[0]->GetType()->TypeName();
  const size_t ndim = tile_type->shape_.size();
  CHECK(ndim >= 2) << "tile.transpose_view requires at least 2 dimensions, but got " << ndim;

  std::vector<ExprPtr> new_shape = tile_type->shape_;
  std::swap(new_shape[ndim - 2], new_shape[ndim - 1]);

  // The transpose dual flips the major-ness of *each* of blayout and slayout
  // independently (row_major <-> col_major); none_box (the non-fractal ND/DN
  // scatter axis) has no major-ness and is left unchanged. This maps each
  // layout to its transpose dual: NZ<->ZN, NN<->ZZ, ND<->DN. (A plain swap of
  // the two fields would be correct only for NZ/ZN, and would wrongly leave
  // NN/ZZ fixed and produce an illegal none_box blayout for ND/DN.) fractal,
  // pad, and compact mode are byte-level invariants and carry through unchanged.
  auto flip_major = [](TileLayout l) -> TileLayout {
    switch (l) {
      case TileLayout::row_major:
        return TileLayout::col_major;
      case TileLayout::col_major:
        return TileLayout::row_major;
      case TileLayout::none_box:
        return TileLayout::none_box;
    }
    return l;
  };
  const TileView src_v = tile_view_semantics::GetEffectiveTileView(*tile_type);
  TileView tile_view;
  tile_view.blayout = flip_major(src_v.blayout);
  tile_view.slayout = flip_major(src_v.slayout);
  tile_view.fractal = src_v.fractal;
  tile_view.pad = src_v.pad;
  tile_view.compact = src_v.compact;
  std::vector<ExprPtr> valid_shape = src_v.valid_shape.empty() ? tile_type->shape_ : src_v.valid_shape;
  std::swap(valid_shape[ndim - 2], valid_shape[ndim - 1]);
  tile_view.valid_shape = valid_shape;

  return std::make_shared<TileType>(new_shape, tile_type->dtype_, std::nullopt, tile_view,
                                    tile_type->memory_space_);
}

// ============================================================================
// Registration Function for Tile Transform Operations
// ============================================================================

REGISTER_OP("tile.slice")
    .set_op_category("TileOp")
    .set_description("Create a slice of a tile with static shape and optional dynamic valid_shape")
    .add_argument("input", "Input tile (TileType)")
    .add_argument("shape", "Static shape dimensions (TupleType of ScalarType(INT64/UINT64/INDEX))")
    .add_argument("offset", "Offset dimensions (TupleType of ScalarType(INT64/UINT64/INDEX))")
    .add_argument("valid_shape",
                  "Optional logical valid shape (TupleType of ScalarType(INT64/UINT64/INDEX)); "
                  "an empty tuple means none")
    .add_argument("drop_dims",
                  "Optional axes (MakeTuple of ConstInt) erased from the result type; the result is "
                  "clamped to 2D if reduction would take it below 2D")
    .set_output_memory_inherit_input()
    .no_execution_memory_access()
    .set_attr<PadValue>("pad_value")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileSliceType(args, kwargs);
    });

REGISTER_OP("tile.reshape")
    .set_op_category("TileOp")
    .set_description("Reshape tile to new shape")
    .add_argument("input", "Input tile (TileType)")
    .add_argument("shape", "New shape dimensions (TupleType of ScalarType(INT64/UINT64/INDEX))")
    .set_output_memory_inherit_input()
    .no_execution_memory_access()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileReshapeType(args, kwargs);
    });

REGISTER_OP("tile.reinterpret_view")
    .set_op_category("TileOp")
    .set_description("Zero-copy reinterpretation of a flat tile with a different dtype and equal byte size")
    .add_argument("data", "Input tile (packed, flat TileType)")
    .add_argument("shape", "Optional target shape; omitted to scale the physically contiguous dimension")
    .set_attr<DataType>("dtype")
    .set_output_memory_inherit_input()
    .no_execution_memory_access()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileReinterpretViewType(args, kwargs);
    });

REGISTER_OP("tile.storage_view")
    .set_op_category("TileOp")
    .set_description("Describe a typed byte window of an existing on-chip allocation")
    .add_argument("source", "Caller-owned 2D Tile in Vec, Mat, or Acc memory")
    .add_argument("shape", "Static shape of the view")
    .add_argument("byte_offset", "Static byte offset relative to the source")
    .set_attr<DataType>("dtype")
    .set_output_memory_inherit_input()
    .no_execution_memory_access()
    .f_deduce_type(DeduceTileStorageViewType);

REGISTER_OP("tile.transpose")
    .set_op_category("TileOp")
    .set_description("Transpose tile by swapping two axes")
    .add_argument("input", "Input tile (TileType)")
    .add_argument("axis1", "First axis to swap (ConstInt)")
    .add_argument("axis2", "Second axis to swap (ConstInt)")
    .add_argument("tmp",
                  "Optional scratch tile (same shape/dtype as input) required by the 2D pto.ttrans "
                  "codegen; materialized by FlattenTileNdTo2D, absent in the high-level 3-arg form")
    // Transpose inherits the input's memory *space* (Vec/Mat), but its output
    // must NOT reuse the input's buffer.  pto.ttrans is not in-place safe: on
    // the unaligned scalar path the a2a3 backend writes dst directly from src
    // (no tmp staging), so dst == src corrupts the data mid-write.  Mark it
    // not_inplace_safe so MemoryReuse never coalesces the output onto an input
    // buffer, and InitMemRef never inherits the input's buffer for it.
    .set_output_memory_inherit_input()
    .not_inplace_safe()
    // NOT declared lane-invariant. DeduceTileTransposeType validates the tmp's
    // dtype and rank but not its extents, so type deduction is blind here and
    // leaving the argument undeclared is what makes automatic AIV splitting
    // treat a full-width tmp as per-lane data and reject it. That is the right
    // answer: pto.ttrans reads the transposed extents out of this buffer, so a
    // tmp wider than the halved input is out of contract. (A transpose whose
    // axes touch the split axis is refused earlier still, by
    // FindTransposeSplitHazard.)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileTransposeType(args, kwargs);
    });

REGISTER_OP("tile.transpose_view")
    .set_op_category("TileOp")
    .set_description("Zero-copy fractal-layout reinterpretation (NZ<->ZN) that aliases the source buffer")
    .add_argument("input", "Input tile (TileType, >=2D; typically Mat-resident)")
    // Pure view: the result reinterprets the same bytes as the transposed
    // layout, so it inherits the input's memory space and InitMemRef shares the
    // input MemRef (same base_ -> same address). Codegen emits no data movement.
    .set_output_memory_inherit_input()
    .no_execution_memory_access()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileTransposeViewType(args, kwargs);
    });

TypePtr DeduceTileAssembleType(const std::vector<ExprPtr>& args,
                               const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 3 || args.size() == 4)
      << "tile.assemble requires target, source, offset and an optional FIXPIPE scale operand, got "
      << args.size();

  auto target_type = As<TileType>(args[0]->GetType());
  CHECK(target_type) << "tile.assemble requires first argument (target) to be a TileType, but got "
                     << args[0]->GetType()->TypeName();

  auto source_type = As<TileType>(args[1]->GetType());
  CHECK(source_type) << "tile.assemble requires second argument (source) to be a TileType, but got "
                     << args[1]->GetType()->TypeName();

  auto offset_tuple_type = As<TupleType>(args[2]->GetType());
  CHECK(offset_tuple_type) << "tile.assemble requires offset to be TupleType, but got "
                           << args[2]->GetType()->TypeName();

  CHECK(As<MakeTuple>(args[2])) << "tile.assemble offset must be a literal tuple (e.g., (row, col)), "
                                << "not a variable or computed expression";

  ValidateIndexTupleElements(offset_tuple_type, "tile.assemble", "offset");

  // A converting Acc->Mat FIXPIPE downcast is permitted: the cube drains its f32
  // L0C accumulator into an L1/Mat scratch at the cube's low-precision operand
  // dtype (bf16/f16) — the only offset Acc->Mat path on A2/A3 (pto.tinsert /
  // mte_l0c_l1). Memory spaces aren't inferred yet here, so gate on the dtype
  // (f32 source -> bf16/f16 target); every other assemble stays same-dtype.
  const bool fixpipe_downcast =
      source_type->dtype_ == DataType::FP32 &&
      (target_type->dtype_ == DataType::BF16 || target_type->dtype_ == DataType::FP16);
  // A ``pre_quant`` scale turns the writeback into a *scale-bearing* conversion
  // (INT32->FP16 dequant, FP32->INT8 quant, ...), which reaches destinations the
  // unscaled narrowing above cannot. Which pairs are actually legal is a backend
  // property and cannot be decided here — memory spaces are still unresolved at
  // this point, so we cannot even tell an Acc->Mat writeback from a Vec->Vec
  // insert. Accepting the mismatch here and rejecting the illegal pairs in the
  // ``FixpipeEpilogueValid`` verifier (after InferTileMemorySpace) keeps this
  // deducer free of backend knowledge and keeps the error message able to name
  // the memory spaces involved.
  const bool scalar_scale = GetOptionalDoubleKwarg(kwargs, "pre_quant").has_value();
  const bool has_operand = args.size() == 4;
  const auto runtime_scalar = has_operand ? As<ScalarType>(args[3]->GetType()) : nullptr;
  if (has_operand) {
    CHECK_SPAN(!scalar_scale, args[3]->span_) << "tile.assemble expects exactly one pre_quant control";
  }
  if (runtime_scalar) {
    CHECK_SPAN(runtime_scalar->dtype_ == DataType::FP32 || runtime_scalar->dtype_ == DataType::INT64 ||
                   runtime_scalar->dtype_ == DataType::UINT64,
               args[3]->span_)
        << "tile.assemble pre_quant requires an FP32 multiplier or INT64/UINT64 control word";
  } else if (has_operand) {
    const auto& span = args[3]->span_;
    ValidateFixpipeMatWriteback(source_type, args[3], target_type->dtype_, span, "tile.assemble");
    const auto view = tile_view_semantics::GetEffectiveTileView(*target_type);
    CHECK_SPAN(target_type->GetMemorySpace() == MemorySpace::Mat && target_type->shape_.size() == 2 &&
                   view.blayout == TileLayout::col_major && view.slayout == TileLayout::row_major &&
                   view.fractal == tile_view_semantics::GetImplicitFractal(MemorySpace::Mat) &&
                   view.compact == CompactMode::null,
               span)
        << "tile.assemble with a scale tile requires a noncompact, 512-byte NZ Mat target";
    // TINSERT writes the physical Acc rows and rounds its valid columns to an
    // entire NZ channel block. Preserve data outside the logical window.
    const auto valid = GetValidShape(source_type);
    const auto valid_cols = As<ConstInt>(valid[1]);
    const int64_t channels = target_type->dtype_.GetBit() == 8 ? 32 : 16;
    CHECK_SPAN(
        AreExprsEqual(valid[0], source_type->shape_[0]) && valid_cols && valid_cols->value_ % channels == 0,
        span)
        << "tile.assemble with a scale tile requires fully valid Acc rows and a valid width aligned to "
        << channels << " elements";
    auto offsets = As<MakeTuple>(args[2]);
    CHECK_SPAN(offsets->elements_.size() == 2, span)
        << "tile.assemble with a scale tile requires two offsets";
    auto col = As<ConstInt>(offsets->elements_[1]);
    CHECK_SPAN(!col || col->value_ % channels == 0, span)
        << "tile.assemble with a scale tile requires a column offset aligned to " << channels;
  }
  const bool has_pre_quant = scalar_scale || has_operand;
  CHECK(target_type->dtype_ == source_type->dtype_ || fixpipe_downcast || has_pre_quant)
      << "tile.assemble requires target and source to have the same dtype (or an "
         "Acc->Mat FIXPIPE downcast to bf16/f16, or an explicit pre_quant scale), but got "
      << target_type->dtype_.ToString() << " and " << source_type->dtype_.ToString();

  if (source_type->dtype_.IsPackedFp4()) {
    const auto src_view = tile_view_semantics::GetEffectiveTileView(*source_type);
    const auto dst_view = tile_view_semantics::GetEffectiveTileView(*target_type);
    const bool source_vec =
        !source_type->memory_space_.has_value() || source_type->memory_space_ == MemorySpace::Vec;
    const bool target_vec_or_mat = !target_type->memory_space_.has_value() ||
                                   target_type->memory_space_ == MemorySpace::Vec ||
                                   target_type->memory_space_ == MemorySpace::Mat;
    CHECK_SPAN(source_vec && target_vec_or_mat && src_view.blayout == TileLayout::col_major &&
                   src_view.slayout == TileLayout::row_major && dst_view.blayout == TileLayout::col_major &&
                   dst_view.slayout == TileLayout::row_major && src_view.fractal == dst_view.fractal,
               args[0]->span_)
        << "tile.assemble: native packed FP4 insertion requires matching NZ layouts from Vec to Vec/Mat; "
           "the native ND insert uses incorrect packed-byte strides. For ND data, alias to UINT8, "
           "assemble the byte carriers, then alias back using PYPTO or DSA_RP memory planning";
    const auto offset_tuple = As<MakeTuple>(args[2]);
    CHECK_SPAN(offset_tuple->elements_.size() == 2, args[2]->span_)
        << "tile.assemble: packed FP4 insertion requires two offsets";
    const auto packed_offset = As<ConstInt>(offset_tuple->elements_[0]);
    CHECK_SPAN(packed_offset && packed_offset->value_ == 0, args[2]->span_)
        << "tile.assemble: PTOAS v0.67 packed FP4 insertion requires zero offset on the packed axis; "
           "its native offset conversion disagrees with carrier dimensions";
  }

  // The result holds what the target already held plus what was just written.
  // TINSERT transfers the source's valid region. Fallback lowering creates a
  // destination subview with the source's physical shape before moving that
  // region, so the source allocation must still fit inside the target.
  // As for tensor.assemble, the union is derivable only when the source, the
  // offsets, and the target share one rank; a rank-mismatched write is a
  // reinterpreting one whose axes do not correspond, and keeps its previous result.
  std::vector<ExprPtr> offsets = ExtractTupleElements(args[2], offset_tuple_type->types_.size());
  const size_t target_rank = target_type->shape_.size();
  std::vector<ExprPtr> result_valid = target_type->shape_;
  if (source_type->shape_.size() == target_rank && offsets.size() == target_rank) {
    result_valid = InferWriteValidShapeUnion({
        /*target_physical=*/target_type->shape_,
        /*target_valid=*/GetValidShape(target_type),
        /*source_physical=*/source_type->shape_,
        /*source_valid=*/GetValidShape(source_type),
        /*offsets=*/std::move(offsets),
        /*kind=*/WriteBoundsKind::kExactSubview,
        /*op_name=*/"tile.assemble",
        /*bounds_remedy=*/
        "tile.assemble may create a destination subview with the source's physical shape, so that "
        "allocation must fit even though only the source's valid region is transferred",
        /*span=*/args[0]->span_,
    });
  }

  // Seed from the target's EFFECTIVE view so the result keeps the layout the
  // target's shape and memory space imply.  When the target carries an implicit
  // view (``tile_view_ == nullopt`` — e.g. a tile.create'd Mat scratch, whose
  // effective layout is the Mat NZ implicit col_major/row_major), that layout must
  // survive rather than collapsing to the raw struct default (row_major/none_box —
  // the VEC layout, not a Mat operand's).  An in-place Acc->Mat assemble chain then
  // shares one consistent layout (see GetEffectiveTileView, which only honors an
  // *explicit* view).  A fully valid union canonicalizes straight back to an
  // implicit view in the TileType constructor, so a target that was implicit before
  // stays implicit unless the write genuinely leaves the result partially valid.
  TileView tile_view = tile_view_semantics::GetEffectiveTileView(*target_type);
  tile_view.valid_shape = std::move(result_valid);
  return std::make_shared<TileType>(target_type->shape_, target_type->dtype_, std::nullopt, tile_view,
                                    target_type->memory_space_);
}

REGISTER_OP("tile.assemble")
    .set_op_category("TileOp")
    .set_description("Write source tile data into target tile at specified offset")
    .add_argument("target", "Target tile (TileType)")
    .add_argument("source", "Source tile to write (TileType)")
    .add_argument("offset", "Offset dimensions (TupleType of ScalarType(INT64/UINT64/INDEX))")
    .add_argument("scale", "Optional runtime scalar or packed per-column FIXPIPE controls")
    .set_input_memory(3, MemorySpace::Scaling)
    // Acc-to-Mat TINSERT applies pre_relu to the accumulator, then applies
    // either the scalar pre_quant or the per-column controls from Scaling.
    .set_attr<double>("pre_quant")
    .set_attr<bool>("pre_relu")
    // Rewrites the offset sub-region of `target` and passes the rest through to
    // the result, so the prior content is read. Tile-local, hence no channel.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_output_memory_inherit_input()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileAssembleType(args, kwargs);
    });

TypePtr DeduceTileExtractType(const std::vector<ExprPtr>& args,
                              const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // tile.extract(src, index_row, index_col, shape) — ISA TEXTRACT Variant 1.
  // shape carries the static destination shape (2D MakeTuple of ConstInt).
  // target_memory kwarg drives the destination memory space.
  CHECK(args.size() == 4 || args.size() == 5)
      << "tile.extract requires 4 arguments and an optional scale "
      << "(src, index_row, index_col, shape), but got " << args.size();

  auto src_type = As<TileType>(args[0]->GetType());
  CHECK(src_type) << "tile.extract requires src to be a TileType, but got " << args[0]->GetType()->TypeName();
  CHECK(src_type->shape_.size() == 2)
      << "tile.extract requires a 2D source tile, but got rank " << src_type->shape_.size();

  for (size_t i = 1; i <= 2; ++i) {
    auto idx_type = As<ScalarType>(args[i]->GetType());
    const char* name = (i == 1) ? "index_row" : "index_col";
    CHECK(idx_type) << "tile.extract " << name << " must be ScalarType, but got "
                    << args[i]->GetType()->TypeName();
    CHECK(idx_type->dtype_.IsIndexLike())
        << "tile.extract " << name << " must have INT64/UINT64/INDEX dtype, but got "
        << idx_type->dtype_.ToString();
  }

  auto shape_tuple_type = As<TupleType>(args[3]->GetType());
  CHECK(shape_tuple_type) << "tile.extract shape must be TupleType, but got "
                          << args[3]->GetType()->TypeName();
  ValidateIndexTupleElements(shape_tuple_type, "tile.extract", "shape");

  auto shape_tuple = As<MakeTuple>(args[3]);
  CHECK(shape_tuple) << "tile.extract shape must be a literal MakeTuple of ConstInt";
  CHECK(shape_tuple->elements_.size() == 2)
      << "tile.extract shape must be 2D, got rank " << shape_tuple->elements_.size();

  std::vector<ExprPtr> dst_shape;
  dst_shape.reserve(2);
  for (size_t i = 0; i < 2; ++i) {
    auto c = As<ConstInt>(shape_tuple->elements_[i]);
    CHECK(c) << "tile.extract shape[" << i << "] must be a compile-time ConstInt";
    CHECK(c->value_ > 0) << "tile.extract shape[" << i << "] must be positive, got " << c->value_;
    dst_shape.push_back(shape_tuple->elements_[i]);
  }

  // Static-bounds check: when src dim, dst dim, and offset are all constants,
  // verify offset + dst_shape <= src_shape per ISA TEXTRACT bounds rule.
  auto check_axis = [&](size_t axis, const char* axis_name, const ExprPtr& offset_arg) {
    auto src_dim = As<ConstInt>(src_type->shape_[axis]);
    auto dst_dim = As<ConstInt>(dst_shape[axis]);
    if (!src_dim || !dst_dim) return;
    CHECK(dst_dim->value_ <= src_dim->value_) << "tile.extract shape[" << axis << "]=" << dst_dim->value_
                                              << " exceeds src " << axis_name << " " << src_dim->value_;
    auto off = As<ConstInt>(offset_arg);
    if (!off) return;
    CHECK(off->value_ >= 0) << "tile.extract index_" << axis_name << " must be >= 0, got " << off->value_;
    CHECK(off->value_ + dst_dim->value_ <= src_dim->value_)
        << "tile.extract index_" << axis_name << "=" << off->value_ << " + shape[" << axis
        << "]=" << dst_dim->value_ << " exceeds src " << axis_name << " " << src_dim->value_;
  };
  check_axis(0, "row", args[1]);
  check_axis(1, "col", args[2]);

  // TEXTRACT repacks a window of src into a dense dst, so the window can only be
  // valid where src is. A src carrying padding under the window narrows the
  // result; a fully-valid src leaves dst fully valid and the view collapses away.
  TileView tile_view;
  tile_view.valid_shape = InferWindowReadValidShape({
      /*source_physical=*/src_type->shape_,
      /*source_valid=*/GetValidShape(src_type),
      /*offsets=*/{args[1], args[2]},
      /*window=*/dst_shape,
      /*requested_valid=*/{},
      /*kind=*/WindowReadKind::kExactWindow,
      /*clamp=*/false,
      /*op_name=*/"tile.extract",
      /*bounds_remedy=*/
      "ISA TEXTRACT bounds are hard, so the window must fit inside the source tile",
      /*span=*/args[0]->span_,
  });
  // The destination memory dictates the layout, so seed from its implicit view.
  // The default mirrors `set_output_memory_from_kwarg("target_memory", Vec)`
  // registered below; since this deducer now always stamps the space itself,
  // that registry fallback is unreachable for tile.extract and the two only have
  // to agree on the default.
  const MemorySpace target = GetKwargOr<MemorySpace>(kwargs, "target_memory", MemorySpace::Vec);

  const DataType dtype = GetKwargOr<DataType>(kwargs, "dtype", src_type->dtype_);
  const bool scalar_scale = GetOptionalDoubleKwarg(kwargs, "pre_quant").has_value();
  const auto operand_type = args.size() == 5 ? args.back()->GetType() : nullptr;
  const auto runtime_scale = As<ScalarType>(operand_type);
  const auto channel_scale = As<TileType>(operand_type);
  if (operand_type) {
    CHECK_SPAN(!scalar_scale, args[0]->span_) << "tile.extract requires a single pre_quant control";
    CHECK_SPAN(channel_scale || (runtime_scale && (runtime_scale->dtype_ == DataType::FP32 ||
                                                   runtime_scale->dtype_ == DataType::INT64 ||
                                                   runtime_scale->dtype_ == DataType::UINT64)),
               args[4]->span_)
        << "tile.extract requires an FP32 multiplier, INT64/UINT64 word, or Scaling tile";
  }
  if (channel_scale) {
    const auto& scale = channel_scale;
    const auto col = As<ConstInt>(args[2]);
    const auto width = As<ConstInt>(dst_shape[1]);
    // SetFPC discards the low seven bits of the FP-buffer byte address.
    // A packed 64-bit word corresponds to each original accumulator column.
    CHECK_SPAN(col && col->value_ >= 0 && col->value_ % 16 == 0, args[2]->span_)
        << "tile.extract per-column scale requires a static column offset aligned to 16 words";
    CHECK_SPAN(col->value_ <= 512 - width->value_, args[2]->span_)
        << "tile.extract scaled window cannot exceed the 512-word FIXPIPE buffer";
    ValidateFixpipeVectorWriteback(src_type, scale, dtype, /*to_gm=*/false, args[0]->span_, "tile.extract",
                                   col->value_ + width->value_);
  }
  const bool scaled = scalar_scale || runtime_scale || channel_scale;
  if (scaled || GetKwargOr<bool>(kwargs, "pre_relu", false) || dtype != src_type->dtype_) {
    // FIXPIPE reads L0C and writes a compact NZ512 L1 window. Keep the dtype
    // and activation attached to that transfer as its memory space is inferred.
    CHECK_SPAN(target == MemorySpace::Mat &&
                   (!src_type->memory_space_ || src_type->memory_space_ == MemorySpace::Acc),
               args[0]->span_)
        << "tile.extract dtype conversion, pre_quant and pre_relu require an Acc-to-Mat window";
    CHECK_SPAN(src_type->dtype_ == DataType::INT32 || src_type->dtype_ == DataType::FP32, args[0]->span_)
        << "tile.extract FIXPIPE requires an INT32 or FP32 accumulator";
    CHECK_SPAN(CubeMatWritebackUsesFixpipe(src_type->dtype_, dtype, scaled), args[0]->span_)
        << "tile.extract requires pre_quant for this destination dtype; unscaled conversion supports "
           "FP32 to FP16 or BF16";
    // FIXPIPE addresses the 32-bit L0C source in 64-byte units. A dynamic
    // origin carries the same alignment precondition as the ISA window.
    if (const auto col = As<ConstInt>(args[2])) {
      CHECK_SPAN(col->value_ % 16 == 0, args[2]->span_)
          << "tile.extract FIXPIPE source column offset must be a multiple of 16";
    }
    // The NZ write uses physical row counts for both source and destination pitches.
    const auto acc_view = tile_view_semantics::GetEffectiveTileView(*src_type);
    CHECK_SPAN(
        acc_view.compact == CompactMode::null || AreExprsEqual(acc_view.valid_shape[0], src_type->shape_[0]),
        args[0]->span_)
        << "tile.extract FIXPIPE requires noncompact Acc storage or fully valid Acc rows";
    CHECK_SPAN(As<ConstInt>(dst_shape[0])->value_ % 16 == 0, args[0]->span_)
        << "tile.extract FIXPIPE destination rows must be aligned to 16";
    // FIXPIPE rounds the transfer width up to a whole 32-byte block.
    CHECK_SPAN(As<ConstInt>(dst_shape[1])->value_ % (256 / dtype.GetBit()) == 0, args[0]->span_)
        << "tile.extract FIXPIPE destination rows must span whole 32-byte blocks";
  }

  tile_view_semantics::SetTileLayout(tile_view,
                                     tile_view_semantics::GetImplicitTileLayout(dst_shape, target));

  // Override blayout/slayout for L0-resident destinations to match the
  // architectural layouts the A2/A3 `pto.textract` codegen verifier
  // expects.  Mat/other targets keep the destination's implicit layout.  These
  // hardcoded layouts mirror the L0A/L0B formats the hardware imposes on
  // TEXTRACT outputs (and differ from `tile.move`'s TMOV-side L0 formats).
  if (target == MemorySpace::Left) {
    tile_view.blayout = src_type->dtype_.IsPackedFp4() ? TileLayout::col_major : TileLayout::row_major;
    tile_view.slayout = TileLayout::row_major;
  } else if (target == MemorySpace::Right) {
    tile_view.blayout = TileLayout::row_major;
    tile_view.slayout = TileLayout::col_major;
  }

  if (src_type->dtype_.IsPackedFp4()) {
    const auto src_view = tile_view_semantics::GetEffectiveTileView(*src_type);
    const auto source_rows = As<ConstInt>(src_type->shape_[0]);
    const bool source_vec =
        !src_type->memory_space_.has_value() || src_type->memory_space_ == MemorySpace::Vec;
    CHECK_SPAN(!source_vec || target != MemorySpace::Vec, args[0]->span_)
        << "tile.extract: native packed FP4 Vec-to-Vec extraction uses incorrect packed-byte strides; "
           "alias to INT8, extract byte carriers, then alias back using PYPTO or DSA_RP memory planning";
    const bool from_mat = src_type->GetMemorySpace() == MemorySpace::Mat &&
                          (target == MemorySpace::Left || target == MemorySpace::Right);
    const auto row = As<ConstInt>(args[1]), col = As<ConstInt>(args[2]);
    if (from_mat && row && row->value_ == 0 && col && col->value_ == 0) {
      // TEXTRACT at the origin uses the same FP4 repacking primitive as TMOV.
      RetargetPackedFp4Geometry(dtype, src_view.blayout, tile_view.blayout, dst_shape, tile_view,
                                args[0]->span_, "tile.extract");
    } else {
      CHECK_SPAN(
          src_view.blayout == tile_view.blayout && (!source_vec || src_view.slayout == tile_view.slayout),
          args[0]->span_)
          << "tile.extract cannot change the packed FP4 packing axis for this window";
    }
    // The origin conversion can halve the row count. Check the final carrier
    // geometry so a two-row matrix cannot acquire the K-packed vector encoding.
    const auto result_rows = As<ConstInt>(dst_shape[0]);
    CHECK_SPAN(
        target != MemorySpace::Left || !result_rows || result_rows->value_ != 1 ||
            (src_type->GetMemorySpace() == MemorySpace::Left && source_rows && source_rows->value_ == 1),
        args[0]->span_)
        << "tile.extract cannot produce a one-row packed FP4 Left tile from a matrix; "
        << "use a row-major one-row Mat vector with tile.move";
    const size_t packed_axis = src_view.blayout == TileLayout::col_major ? 0 : 1;
    const auto packed_offset = As<ConstInt>(args[packed_axis + 1]);
    CHECK_SPAN(packed_offset && packed_offset->value_ == 0, args[packed_axis + 1]->span_)
        << "tile.extract: PTOAS v0.67 packed FP4 extraction requires zero offset on the packed axis; "
           "its native offset conversion disagrees with carrier dimensions";
  }

  // A partial Mat->L0A/L0B extract is a compact boundary transfer, not a
  // physical-width copy. PTO-ISA's non-compact TEXTRACT path does not receive
  // valid-row/valid-col operands; selecting it for a box-padded tail copies
  // padding as data (issue #2232). Keep this inference at the operation/type
  // boundary so every producer of a partial tile.extract gets the same legal
  // tile config, while full extracts and non-L0 destinations remain byte-
  // identical to their historical non-compact form.
  if ((target == MemorySpace::Left || target == MemorySpace::Right) &&
      !tile_view_semantics::ShapeExprListsEquivalent(tile_view.valid_shape, dst_shape)) {
    tile_view.compact = CompactMode::normal;
  }

  // Canonicalize the view once, against the space it is actually a view of --
  // not against nullopt, which would let OpRegistry::Create re-interpret a
  // collapsed view under a different space's implicit layout.
  return std::make_shared<TileType>(dst_shape, dtype, std::nullopt, tile_view, target);
}

REGISTER_OP("tile.extract")
    .set_op_category("TileOp")
    .set_description("Extract a sub-tile from src at (index_row, index_col) — ISA TEXTRACT Variant 1")
    .add_argument("src", "Source tile (TileType, 2D; typically Mat or Acc memory)")
    .add_argument("index_row", "Starting row offset (ScalarType INT64/UINT64/INDEX)")
    .add_argument("index_col", "Starting col offset (ScalarType INT64/UINT64/INDEX)")
    .add_argument("shape", "Static destination shape (TupleType, 2D MakeTuple of ConstInt)")
    .add_argument("scale", "Optional packed FIXPIPE column parameters (Scaling tile)")
    .set_attr<MemorySpace>("target_memory")
    .set_attr<DataType>("dtype")
    .set_attr<double>("pre_quant")
    .set_attr<bool>("pre_relu")
    .set_input_memory(4, MemorySpace::Scaling)
    .set_output_memory_from_kwarg("target_memory", MemorySpace::Vec)
    // pto.textract repacks a strided window of src (row pitch = src cols) into a
    // dense dst (row pitch = dst cols) while reading src.  With dst on src's
    // buffer that repack runs in place, and whether a row's write clobbers a
    // source row the extract has not read yet depends on the DMA's internal
    // ordering — an assumption the ISA does not give us.  Forbid the aliasing
    // outright so MemoryReuse never places the output on an input buffer (#2010).
    .not_inplace_safe()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileExtractType(args, kwargs);
    });

TypePtr DeduceTileExtractIntoType(const std::vector<ExprPtr>& args,
                                  const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 4 && kwargs.empty()) << "tile.extract_into requires (dst, src, index_row, index_col)";
  auto dst = As<TileType>(args[0]->GetType());
  auto src = As<TileType>(args[1]->GetType());
  CHECK(dst && src && dst->shape_.size() == 2 && src->shape_.size() == 2)
      << "tile.extract_into requires two 2D tiles";
  // The existing MX lowering binds a scale handle to the paired payload
  // before extraction. Preserve its validity and uninitialized MemRef
  // contract; standard L0 data windows require the dense full-valid path.
  if (dst->memory_space_ == MemorySpace::LeftScale || dst->memory_space_ == MemorySpace::RightScale) {
    CHECK(dst->dtype_ == DataType::FP8E8M0 && src->memory_space_ == MemorySpace::Mat &&
          src->dtype_ == dst->dtype_)
        << "tile.extract_into requires a Mat scale panel of the same dtype as the destination";
    auto shape = std::make_shared<MakeTuple>(dst->shape_, args[0]->span_);
    auto extracted = As<TileType>(
        DeduceTileExtractType({args[1], args[2], args[3], shape}, {{"target_memory", *dst->memory_space_}}));
    const auto dst_view = tile_view_semantics::GetEffectiveTileView(*dst);
    const auto extracted_view = tile_view_semantics::GetEffectiveTileView(*extracted);
    CHECK(tile_view_semantics::ShapeExprListsEquivalent(dst_view.valid_shape, extracted_view.valid_shape))
        << "tile.extract_into requires the destination valid shape to match the extracted window";
    return std::make_shared<TileType>(dst->shape_, dst->dtype_, std::nullopt, dst->tile_view_,
                                      dst->memory_space_);
  }
  CHECK(dst->memory_space_ == MemorySpace::Left || dst->memory_space_ == MemorySpace::Right)
      << "tile.extract_into destination must be in Left or Right memory";
  CHECK(!src->memory_space_ || src->memory_space_ == MemorySpace::Mat)
      << "tile.extract_into source must be in Mat memory";
  CHECK(dst->dtype_ == src->dtype_) << "tile.extract_into source and destination dtypes must match";
  CHECK(!src->dtype_.IsPackedFp4()) << "tile.extract_into does not support packed FP4";
  // On A5 the physical L0A format is ColMajor/RowMajor and L0B is
  // RowMajor/ColMajor, with 512-byte boxes. PTOAS also accepts the legacy
  // row_major/row_major L0A spelling from tile.extract and emits the SAME
  // ColMajor/RowMajor native Tile, so an allocating extract result may be
  // reused. Do not force the A2/A3 logical extract spelling onto A5 views:
  // tile.create/tile.move already describe the native L0A layout correctly.
  const auto dst_view = tile_view_semantics::GetEffectiveTileView(*dst);
  const bool left = dst->memory_space_ == MemorySpace::Left;
  const bool layout_matches =
      left ? (dst_view.blayout == TileLayout::col_major || dst_view.blayout == TileLayout::row_major) &&
                 dst_view.slayout == TileLayout::row_major
           : dst_view.blayout == TileLayout::row_major && dst_view.slayout == TileLayout::col_major;
  CHECK(layout_matches && dst_view.fractal == 512)
      << "tile.extract_into destination must have the native A5 boxed Left or Right TEXTRACT layout";
  CHECK(tile_view_semantics::ShapeExprListsEquivalent(GetValidShape(dst), dst->shape_))
      << "tile.extract_into destination must be fully valid";
  // Reuse the allocating extract's static bounds/type checks. In particular,
  // forbid a narrowed read that would require a compact destination.
  const auto span = args[0]->span_;
  auto shape = std::make_shared<MakeTuple>(dst->shape_, span);
  auto extracted = As<TileType>(
      DeduceTileExtractType({args[1], args[2], args[3], shape}, {{"target_memory", *dst->memory_space_}}));
  CHECK(tile_view_semantics::ShapeExprListsEquivalent(GetValidShape(extracted), dst->shape_))
      << "tile.extract_into source window must be fully valid";
  return dst;
}

// Execution-memory access stays Unknown: the Functional evidence model
// cannot describe a destination-passing write into caller-owned dst. The
// DSA reuse-penalty recognizer poisons those allocations unless it proves
// the existing address-bound MX scale case.
REGISTER_OP("tile.extract_into")
    .set_op_category("TileOp")
    .set_description("Extract a Mat window into an existing L0 data or MX scale tile")
    .add_argument("dst", "Existing L0A/L0B data or bound MX scale tile")
    .add_argument("src", "Source tile in L1 (Mat)")
    .add_argument("index_row", "Starting row offset")
    .add_argument("index_col", "Starting column offset")
    .set_input_memory(1, MemorySpace::Mat)
    .set_output_memory_inherit_input()
    .set_output_reuses_input(0)
    .set_arg_effect(0, ArgEffect::Write)
    .set_arg_effect(1, ArgEffect::Read)
    .f_deduce_type(DeduceTileExtractIntoType);

TypePtr DeduceTileScatterUpdateType(const std::vector<ExprPtr>& args,
                                    const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // tile.scatter_update(input, index, src) -> TileType same as input
  // input:   TileType 2D [rows, d] or 4D [blockNum, blockSize, 1, d]
  // index:   TileType 2D [b, s] of integer dtype
  // src:     TileType 2D [b*s, d] or 4D [b, s, 1, d] (same rank as input)
  // Lowered to tile.scatter (pto.tscatter) by ConvertTensorToTileOps; no scratch needed.
  CHECK(args.size() == 3) << "tile.scatter_update requires exactly 3 arguments (input, index, src), got "
                          << args.size();

  auto input_type = As<TileType>(args[0]->GetType());
  CHECK(input_type) << "tile.scatter_update: input must be TileType, got " << args[0]->GetType()->TypeName();
  CHECK(input_type->shape_.size() == 2 || input_type->shape_.size() == 4)
      << "tile.scatter_update: input must be 2D or 4D, got rank " << input_type->shape_.size();

  auto index_type = As<TileType>(args[1]->GetType());
  CHECK(index_type) << "tile.scatter_update: index must be TileType, got " << args[1]->GetType()->TypeName();
  CHECK(index_type->shape_.size() == 2)
      << "tile.scatter_update: index must be 2D [b, s], got rank " << index_type->shape_.size();
  CHECK(index_type->dtype_.IsInt()) << "tile.scatter_update: index dtype must be integer, got "
                                    << index_type->dtype_.ToString();

  auto src_type = As<TileType>(args[2]->GetType());
  CHECK(src_type) << "tile.scatter_update: src must be TileType, got " << args[2]->GetType()->TypeName();
  CHECK(src_type->shape_.size() == input_type->shape_.size())
      << "tile.scatter_update: src rank (" << src_type->shape_.size() << ") must match input rank ("
      << input_type->shape_.size() << ")";
  CHECK(src_type->dtype_ == input_type->dtype_)
      << "tile.scatter_update: src dtype (" << src_type->dtype_.ToString() << ") must match input dtype ("
      << input_type->dtype_.ToString() << ")";

  // The shape relation this op documents, enforced here rather than left to codegen.
  // `index` names b*s rows and `src` supplies their payloads, so a src that does not
  // cover them is a silent wrong answer -- and stating the relation in the type is what
  // lets LowerAutoVectorSplit re-derive both operands' per-lane extents from the
  // operator instead of falling back on a heuristic (gh#2612).
  //
  // Only a PROVABLE mismatch is an error; an undecidable symbolic relation is left to
  // the backend, so dynamic extents keep working exactly as before.
  const auto& idx_shape = index_type->shape_;
  const auto& src_shape = src_type->shape_;
  const auto& in_shape = input_type->shape_;
  CHECK(ProveValidExtentEqual(src_shape.back(), in_shape.back()) != ProofResult::kFalse)
      << "tile.scatter_update: src's last dimension must match input's (the row width d), but got src "
      << FormatShape(src_shape) << " against input " << FormatShape(in_shape);
  if (in_shape.size() == 2) {
    // 2D: src is [b*s, d] -- one flat row per index entry. Prove against the PRODUCT
    // rather than three literals, so a symbolic-but-decidable pair (`[n, 1]` index
    // against an `[n + 1, d]` src) is still caught.
    auto rows_needed = MakeMul(idx_shape[0], idx_shape[1]);
    CHECK(ProveValidExtentEqual(src_shape[0], rows_needed) != ProofResult::kFalse)
        << "tile.scatter_update: 2D src must have b*s rows, one per index entry, but got src "
        << FormatShape(src_shape) << " against index " << FormatShape(idx_shape);
  } else {
    // 4D: src is [b, s, 1, d] -- its leading two axes ARE the index shape.
    for (size_t d = 0; d < 2; ++d) {
      CHECK(ProveValidExtentEqual(src_shape[d], idx_shape[d]) != ProofResult::kFalse)
          << "tile.scatter_update: 4D src's leading dimensions must match index's [b, s], but got src "
          << FormatShape(src_shape) << " against index " << FormatShape(idx_shape);
    }
    // Axis 2 is a structural singleton in BOTH declared 4D layouts -- input
    // [blockNum, blockSize, 1, d] and src [b, s, 1, d]. It is not a data extent, so a
    // non-unit value is not a bigger scatter, it is a shape that means nothing.
    auto one = std::make_shared<ConstInt>(1, DataType::INDEX, args[0]->span_);
    CHECK(ProveValidExtentEqual(src_shape[2], one) != ProofResult::kFalse)
        << "tile.scatter_update: 4D src's axis 2 must be the singleton of [b, s, 1, d], but got src "
        << FormatShape(src_shape);
    CHECK(ProveValidExtentEqual(in_shape[2], one) != ProofResult::kFalse)
        << "tile.scatter_update: 4D input's axis 2 must be the singleton of "
           "[blockNum, blockSize, 1, d], but got input "
        << FormatShape(in_shape);
  }

  for (const auto& [key, val] : kwargs) {
    if (key == "dim") {
      int dim_val = AnyCast<int>(val, "kwarg key: dim");
      CHECK(dim_val == -2) << "tile.scatter_update: only dim=-2 is currently supported, got " << dim_val;
    }
  }

  // Inherit tile_view (with valid_shape = input shape) and memory_space from input,
  // same pattern as tile.assemble — ensures tile.store can read valid_shape downstream.
  // Seed from the EFFECTIVE view so an input that leaves `tile_view_` implicit keeps
  // the layout its shape and memory space imply, rather than acquiring the raw
  // TileView defaults. See DeduceTileSetValidShapeType for the same rule.
  TileView tile_view = tile_view_semantics::GetEffectiveTileView(*input_type);
  if (tile_view.valid_shape.empty()) {
    tile_view.valid_shape = input_type->shape_;
  }
  return std::make_shared<TileType>(input_type->shape_, input_type->dtype_, std::nullopt, tile_view,
                                    input_type->memory_space_);
}

REGISTER_OP("tile.scatter_update")
    .set_op_category("TileOp")
    .set_description(
        "Update input tile rows at positions given by 2D index tile with values from src. "
        "Supports 2D input [rows, d] with 2D src [b*s, d], and 4D input [blockNum, blockSize, 1, d] "
        "with 4D src [b, s, 1, d]. Index is always 2D [b, s] of integer dtype. Lowered to "
        "tile.scatter (pto.tscatter) via per-element flat row indices.")
    .add_argument("input", "Destination tile (2D [rows, d] or 4D [blockNum, blockSize, 1, d])")
    .add_argument("index", "2D index tile [b, s] of integer dtype")
    .add_argument("src", "Source tile (2D [b*s, d] or 4D [b, s, 1, d])")
    .set_attr<int>("dim")
    .set_input_memory(0, MemorySpace::Vec)
    .set_input_memory(1, MemorySpace::Vec)
    .set_input_memory(2, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .set_output_reuses_input(0)
    // DPS: the indexed rows are rewritten, every other row passes through.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    // `index` names rows of the WHOLE input, so a partitioned destination is
    // written at the wrong offsets. Only the destination is declared: `index`
    // and `src` are ordinary per-lane data and must be sharded.
    .set_lane_invariant_arg(0, LaneInvariantArg::AbsoluteIndexedDestination)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileScatterUpdateType(args, kwargs);
    });

TypePtr DeduceTileConcatType(const std::vector<ExprPtr>& args,
                             const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 2) << "tile.concat requires 2 arguments (src0, src1), got " << args.size();

  auto t0 = As<TileType>(args[0]->GetType());
  auto t1 = As<TileType>(args[1]->GetType());
  CHECK(t0) << "tile.concat: src0 must be TileType, got " << args[0]->GetType()->TypeName();
  CHECK(t1) << "tile.concat: src1 must be TileType, got " << args[1]->GetType()->TypeName();
  CHECK(t0->dtype_ == t1->dtype_) << "tile.concat: src0 and src1 must have same dtype, got "
                                  << t0->dtype_.ToString() << " and " << t1->dtype_.ToString();
  CHECK(t0->shape_.size() == 2 && t1->shape_.size() == 2) << "tile.concat requires 2D tiles";

  auto r0 = As<ConstInt>(t0->shape_[0]);
  auto r1 = As<ConstInt>(t1->shape_[0]);
  if (r0 && r1) {
    CHECK(r0->value_ == r1->value_) << "tile.concat: row count must match, got " << r0->value_ << " vs "
                                    << r1->value_;
  }

  std::vector<ExprPtr> out_shape = {t0->shape_[0]};
  auto c0 = As<ConstInt>(t0->shape_[1]);
  auto c1 = As<ConstInt>(t1->shape_[1]);
  if (c0 && c1) {
    out_shape.push_back(std::make_shared<ConstInt>(c0->value_ + c1->value_, c0->dtype(), args[0]->span_));
  } else {
    out_shape.push_back(std::make_shared<Add>(t0->shape_[1], t1->shape_[1], DataType::INDEX, args[0]->span_));
  }

  TileView tile_view;
  tile_view.valid_shape = out_shape;
  return std::make_shared<TileType>(out_shape, t0->dtype_, std::nullopt, tile_view);
}

REGISTER_OP("tile.concat")
    .set_op_category("TileOp")
    .functional_execution_memory_access()
    .set_description("Concatenate two tiles along column dimension")
    .add_argument("src0", "First source tile (TileType)")
    .add_argument("src1", "Second source tile (TileType)")
    .set_input_memory(0, MemorySpace::Vec)
    .set_input_memory(1, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    // pto.tconcat is not in-place safe: dst's row stride (validCol0 + validCol1)
    // differs from each src's, so if dst shares a base address with a src, the
    // row-by-row forward copy overwrites source rows before they are read.  Mark
    // it not_inplace_safe so MemoryReuse never coalesces the output onto a src
    // buffer (same rationale as tile.transpose above).
    .not_inplace_safe()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileConcatType(args, kwargs);
    });

TypePtr DeduceTileSetValidShapeType(const std::vector<ExprPtr>& args,
                                    const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 3)
      << "tile.set_validshape requires exactly 3 arguments (tile, valid_rows, valid_cols), but got "
      << args.size();

  auto tile_type = As<TileType>(args[0]->GetType());
  CHECK(tile_type) << "tile.set_validshape requires first argument to be a TileType, but got "
                   << args[0]->GetType()->TypeName();
  CHECK(tile_type->shape_.size() == 2)
      << "tile.set_validshape requires a 2D tile, but got rank " << tile_type->shape_.size();

  auto vr_type = As<ScalarType>(args[1]->GetType());
  CHECK(vr_type) << "tile.set_validshape valid_rows must be ScalarType, but got "
                 << args[1]->GetType()->TypeName();
  CHECK(vr_type->dtype_.IsIndexLike())
      << "tile.set_validshape valid_rows must have dtype INT64, UINT64, or INDEX, but got "
      << vr_type->dtype_.ToString();

  auto vc_type = As<ScalarType>(args[2]->GetType());
  CHECK(vc_type) << "tile.set_validshape valid_cols must be ScalarType, but got "
                 << args[2]->GetType()->TypeName();
  CHECK(vc_type->dtype_.IsIndexLike())
      << "tile.set_validshape valid_cols must have dtype INT64, UINT64, or INDEX, but got "
      << vc_type->dtype_.ToString();

  auto check_const_bound = [&](const char* name, const ExprPtr& valid, const ExprPtr& bound) {
    if (auto c = As<ConstInt>(valid)) {
      CHECK(c->value_ >= 0) << "tile.set_validshape " << name << " must be >= 0, got " << c->value_;
      if (auto b = As<ConstInt>(bound)) {
        CHECK(c->value_ <= b->value_)
            << "tile.set_validshape " << name << " (" << c->value_ << ") exceeds tile bound " << b->value_;
      }
    }
  };
  check_const_bound("valid_rows", args[1], tile_type->shape_[0]);
  check_const_bound("valid_cols", args[2], tile_type->shape_[1]);

  // The result aliases the source buffer, so it must carry the source's layout.
  // Seed from the EFFECTIVE view: when the source leaves `tile_view_` implicit,
  // its layout is the one its memory space implies (an Acc tile is col_major /
  // row_major / fractal=1024, a [M, 1] Vec tile is col_major, ...). Default-
  // constructing a TileView here would pin the raw row_major / none_box /
  // fractal=512 defaults onto an alias of, e.g., an Acc accumulator.
  // The inherited `compact` is deliberately kept as-is, including for an Acc
  // alias. This op is metadata-only and may run *after* the buffer was written,
  // so the stride its readers must use is the one the producing `mad` already
  // laid the bytes out at — not one derived from the new valid rows. Narrowing
  // a fully-written accumulator here must therefore leave its non-compact
  // reading pitch alone.
  TileView tile_view = tile_view_semantics::GetEffectiveTileView(*tile_type);
  tile_view.valid_shape = {args[1], args[2]};

  return std::make_shared<TileType>(tile_type->shape_, tile_type->dtype_, std::nullopt, tile_view);
}

// Public: reachable from the DSL as `pl.set_validshape` / `pl.tile.set_validshape`, and used
// directly by kernels to pin a valid extent the type deducer cannot infer.
REGISTER_OP("tile.set_validshape")
    .set_op_category("TileOp")
    .set_description("Update valid-shape metadata of a tile without data movement")
    .add_argument("tile", "Input tile (TileType, 2D)")
    .add_argument("valid_rows", "Number of valid rows (ScalarType INDEX/INT64/UINT64)")
    .add_argument("valid_cols", "Number of valid columns (ScalarType INDEX/INT64/UINT64)")
    .set_output_memory_inherit_input()
    // Refining metadata preserves the input buffer, just as for tensor.set_validshape.
    .set_output_reuses_input(0)
    .no_arg_writes()
    .no_execution_memory_access()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileSetValidShapeType(args, kwargs);
    });

}  // namespace ir
}  // namespace pypto
