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
#ifndef PYPTO_IR_TRANSFORMS_UTILS_FLAT_VEC_LAYOUT_H_
#define PYPTO_IR_TRANSFORMS_UTILS_FLAT_VEC_LAYOUT_H_

#include <optional>
#include <vector>

#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

// ND and DN have identical byte order on a physical vector. A full-size
// matrix with only one valid row or column still has its original pitch.
inline bool IsMatrixTransferShape(const std::vector<ExprPtr>& shape) {
  return shape.size() == 2 && !IsConstValue(shape[0], 1) && !IsConstValue(shape[1], 1);
}

inline bool IsFlatVecMatrix(const TileType& tile) {
  return tile.GetMemorySpace() == MemorySpace::Vec && IsMatrixTransferShape(tile.shape_) &&
         tile_view_semantics::GetEffectiveTileView(tile).slayout == TileLayout::none_box;
}

// Return the layout needed by a direct store, only when a conversion is
// required. Boxed tiles, Mat DMA and accumulator writeback have separate rules.
inline std::optional<TileLayout> FlatVecStoreRepair(const TileType& src, const TensorType& dst) {
  if (src.GetMemorySpace() != MemorySpace::Vec || src.shape_.size() != 2) return std::nullopt;
  const auto layout = tensor_view_semantics::GetTensorLayout(dst);
  if (layout != TensorLayout::ND && layout != TensorLayout::DN) return std::nullopt;
  const auto view = tile_view_semantics::GetEffectiveTileView(src);
  const auto required = layout == TensorLayout::ND ? TileLayout::row_major : TileLayout::col_major;
  if (view.slayout != TileLayout::none_box || view.blayout == required) return std::nullopt;
  // TSTORE's vector exception excludes 64-bit elements. A singleton
  // can still use a transfer-only alias in either layout.
  if (!IsMatrixTransferShape(src.shape_) &&
      (src.dtype_.GetBit() != 64 || (IsConstValue(src.shape_[0], 1) && IsConstValue(src.shape_[1], 1)))) {
    return std::nullopt;
  }
  return required;
}

inline bool CanTransposeFlatVec(DataType dtype) {
  const auto bits = dtype.GetBit();
  return !dtype.IsPackedFp4() && (bits == 8 || bits == 16 || bits == 32);
}

}  // namespace pypto::ir

#endif  // PYPTO_IR_TRANSFORMS_UTILS_FLAT_VEC_LAYOUT_H_
