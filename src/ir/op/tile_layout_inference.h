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

#ifndef SRC_IR_OP_TILE_LAYOUT_INFERENCE_H_
#define SRC_IR_OP_TILE_LAYOUT_INFERENCE_H_

#include <optional>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/flat_vec_layout.h"
#include "pypto/ir/type.h"

// Operator-specific layout rules. Callers validate operands and build the
// result view, including its geometry, valid extents, padding and compact mode.
namespace pypto::ir::tile_layout_inference {

using tile_view_semantics::GetImplicitTileLayout;
using tile_view_semantics::kMXScaleFractal;
using tile_view_semantics::TileLayoutSpec;

inline TileLayoutSpec InferLoadLayout(const std::vector<ExprPtr>& shape, TensorLayout source, DataType dtype,
                                      std::optional<MemorySpace> target) {
  if (IsMxTensorLayout(source)) {
    const bool is_b = source == TensorLayout::MX_B_NN || source == TensorLayout::MX_B_DN;
    return is_b ? TileLayoutSpec::NN(kMXScaleFractal) : TileLayoutSpec::ZZ(kMXScaleFractal);
  }

  const bool dn = source == TensorLayout::DN;
  if (target == MemorySpace::Mat) {
    // A single logical row selects the unboxed GEMV/bias path. For rank 3+
    // the leading dimension is a batch, even when its extent is one.
    if (shape.size() == 2) {
      const auto rows = As<ConstInt>(shape[dn ? 1 : 0]);
      if (rows && rows->value_ == 1) return TileLayoutSpec::ND();
    }
    return dn ? TileLayoutSpec::ZN() : TileLayoutSpec::NZ();
  }

  // Even a single FP4 carrier keeps the GM packing axis.
  if (dtype.IsPackedFp4()) return dn ? TileLayoutSpec::DN() : TileLayoutSpec::ND();
  // Vec matrix loads preserve the GM byte order. Physical vectors and
  // unresolved destinations retain the shape default until placement.
  if (dn && target == MemorySpace::Vec && IsMatrixTransferShape(shape)) return TileLayoutSpec::DN();
  return GetImplicitTileLayout(shape);
}

// Both TMOV and TEXTRACT produce ZN for L0B, even for an [N, 1] column.
inline TileLayoutSpec TransferLayout(const std::vector<ExprPtr>& shape, MemorySpace target) {
  return target == MemorySpace::Right ? TileLayoutSpec::ZN() : GetImplicitTileLayout(shape, target);
}

inline TileLayoutSpec InferMoveLayout(const TileType& source, MemorySpace target,
                                      std::optional<TileLayout> blayout, std::optional<TileLayout> slayout) {
  const auto input = tile_view_semantics::GetEffectiveTileLayout(source);
  auto layout = TransferLayout(source.shape_, target);
  // A shape-default destination inherits the source order but keeps its own box size.
  if (layout == GetImplicitTileLayout(source.shape_)) {
    layout.blayout = input.blayout;
    layout.slayout = input.slayout;
  }
  if (blayout) layout.blayout = *blayout;
  if (slayout) layout.slayout = *slayout;

  // Preserve TQUANT scale boxes in Vec and when staging FP8E8M0 through Mat.
  const bool fp8_scale = source.dtype_ == DataType::FP8E8M0;
  const bool vec_scale = target == MemorySpace::Vec && (fp8_scale || source.dtype_ == DataType::UINT8);
  const bool stage_scale = target == MemorySpace::Mat && fp8_scale &&
                           source.memory_space_.value_or(MemorySpace::Vec) == MemorySpace::Vec;
  if ((vec_scale || stage_scale) && input.IsMxScale() && (layout.IsZZ() || layout.IsNN())) {
    layout.fractal = kMXScaleFractal;
  }
  return layout;
}

inline TileLayoutSpec InferExtractLayout(const std::vector<ExprPtr>& shape, MemorySpace target,
                                         DataType source_dtype) {
  // TEXTRACT uses ZZ for L0A except for packed FP4, which keeps the usual NZ.
  if (target == MemorySpace::Left && !source_dtype.IsPackedFp4()) return TileLayoutSpec::ZZ();
  return TransferLayout(shape, target);
}

inline TileLayoutSpec InferSliceLayout(const TileType& source, const std::vector<ExprPtr>& shape) {
  // Flat vector consumers use the dense order of the result shape.
  // Scalar accesses still use the parent matrix's pitch.
  if (IsFlatVecMatrix(source) && !source.dtype_.IsPackedFp4() && shape.size() == 2 &&
      !IsMatrixTransferShape(shape)) {
    return GetImplicitTileLayout(shape);
  }
  // A subview preserves explicit layouts, the FP4 packing axis and L0 operand
  // order. Other implicit layouts follow the shape of the new window.
  if (source.tile_view_ || source.dtype_.IsPackedFp4() || source.memory_space_ == MemorySpace::Left ||
      source.memory_space_ == MemorySpace::Right) {
    return tile_view_semantics::GetEffectiveTileLayout(source);
  }
  return GetImplicitTileLayout(shape);
}

inline TileLayoutSpec InferCreateLayout(const std::vector<ExprPtr>& shape, std::optional<MemorySpace> target,
                                        bool flat, bool transpose) {
  if (flat) return TileLayoutSpec::ND();
  if (transpose) return TileLayoutSpec::ZN();
  if (target == MemorySpace::Acc) return GetImplicitTileLayout(shape, target);
  return GetImplicitTileLayout(shape);
}

}  // namespace pypto::ir::tile_layout_inference

#endif  // SRC_IR_OP_TILE_LAYOUT_INFERENCE_H_
