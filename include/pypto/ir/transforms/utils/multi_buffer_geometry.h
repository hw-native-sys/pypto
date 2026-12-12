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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_MULTI_BUFFER_GEOMETRY_H_
#define PYPTO_IR_TRANSFORMS_UTILS_MULTI_BUFFER_GEOMETRY_H_

#include <cstdint>
#include <optional>
#include <utility>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

// A singleton is representable as an ordinary allocation. The native rotating
// representation and the pipeline pass both require between two and sixteen.
inline constexpr int64_t kMinRotatingSlots = 2;
inline constexpr int64_t kMaxRotatingSlots = 16;

inline bool IsMultiBufferSpace(std::optional<MemorySpace> space) {
  return space == MemorySpace::Vec || space == MemorySpace::Mat || space == MemorySpace::Acc;
}

// Region validity is shared by every slot. A rank-one tile has one logical row.
inline std::optional<std::pair<int64_t, int64_t>> StaticSlotValidExtents(const TileTypePtr& tile) {
  const auto& dims = tile->tile_view_ && !tile->tile_view_->valid_shape.empty()
                         ? tile->tile_view_->valid_shape
                         : tile->shape_;
  if (dims.empty()) return std::nullopt;
  const auto first = As<ConstInt>(dims[0]);
  if (!first) return std::nullopt;
  if (dims.size() == 1) return std::make_pair(int64_t{1}, first->value_);
  const auto second = As<ConstInt>(dims[1]);
  if (!second) return std::nullopt;
  return std::make_pair(first->value_, second->value_);
}

}  // namespace pypto::ir
#endif  // PYPTO_IR_TRANSFORMS_UTILS_MULTI_BUFFER_GEOMETRY_H_
