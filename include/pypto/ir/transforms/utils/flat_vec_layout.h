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

#include <cstdint>
#include <optional>
#include <vector>

#include "pypto/ir/memory_space.h"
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
         tile_view_semantics::GetEffectiveTileLayout(tile).slayout == TileLayout::none_box;
}

// Type deduction can accept a DN matrix when the backend pass can
// materialize ND without changing its logical axes. Boxed and vector
// operands keep their instruction-specific contracts.
inline bool IsFlatDnVecMatrix(const TileType& tile) {
  return IsFlatVecMatrix(tile) && tile_view_semantics::GetEffectiveTileLayout(tile).IsDN();
}

inline bool CanResolveToND(const TileType& tile) {
  return tile_view_semantics::GetEffectiveTileLayout(tile).IsND() || IsFlatDnVecMatrix(tile);
}

// A flat DN load advances one column at a time in 32-byte units. The
// row count here is physical. The GM window can have fewer valid rows.
inline int64_t DnVecLoadRowAlignment(const TensorType& src, const std::vector<ExprPtr>& shape,
                                     bool preserve_column_pitch = false) {
  // A row taken from a DN matrix still has its parent's GM column pitch.
  const bool row_window = preserve_column_pitch && shape.size() == 2 && !IsConstValue(shape[1], 1);
  if (tensor_view_semantics::GetTensorLayout(src) != TensorLayout::DN ||
      (!row_window && !IsMatrixTransferShape(shape)) || src.dtype_.IsPackedFp4()) {
    return 1;
  }
  const auto bytes = static_cast<int64_t>(src.dtype_.GetByte());
  return bytes > 0 && 32 % bytes == 0 ? 32 / bytes : 1;
}

// Boxed tiles, Mat DMA and accumulator writeback have separate rules.
inline std::optional<TileLayout> FlatVecStoreLayout(const TileType& src, const TensorType& dst) {
  if (src.GetMemorySpace() != MemorySpace::Vec || src.shape_.size() != 2) return std::nullopt;
  const auto layout = tensor_view_semantics::UsesImplicitColumnTensorLayout(dst)
                          ? TensorLayout::DN
                          : tensor_view_semantics::GetTensorLayout(dst);
  if (layout != TensorLayout::ND && layout != TensorLayout::DN) return std::nullopt;
  const auto view = tile_view_semantics::GetEffectiveTileView(src);
  const auto required = layout == TensorLayout::ND ? TileLayout::row_major : TileLayout::col_major;
  if (view.slayout != TileLayout::none_box) return std::nullopt;
  // TSTORE's vector exception excludes 64-bit elements. A singleton
  // can still use a transfer-only alias in either layout.
  if (!IsMatrixTransferShape(src.shape_) &&
      (src.dtype_.GetBit() != 64 || (IsConstValue(src.shape_[0], 1) && IsConstValue(src.shape_[1], 1)))) {
    return std::nullopt;
  }
  return required;
}

inline std::optional<TileLayout> FlatVecStoreRepair(const TileType& src, const TensorType& dst) {
  auto required = FlatVecStoreLayout(src, dst);
  if (tile_view_semantics::GetEffectiveTileLayout(src).blayout == required) return std::nullopt;
  return required;
}

inline bool CanTransposeFlatVec(DataType dtype) {
  const auto bits = dtype.GetBit();
  return !dtype.IsPackedFp4() && (bits == 8 || bits == 16 || bits == 32);
}

}  // namespace pypto::ir

#endif  // PYPTO_IR_TRANSFORMS_UTILS_FLAT_VEC_LAYOUT_H_
