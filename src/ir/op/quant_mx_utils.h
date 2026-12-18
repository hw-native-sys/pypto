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

#ifndef SRC_IR_OP_QUANT_MX_UTILS_H_
#define SRC_IR_OP_QUANT_MX_UTILS_H_

#include <algorithm>
#include <cstdint>
#include <limits>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/span.h"

namespace pypto {
namespace ir {

struct MxWorkspaceElements {
  int64_t maxima;
  int64_t scaling;
};

// Both automatic allocation and raw workspace validation must cover the
// last physical TQUANT load, including lanes outside the valid group count.
inline MxWorkspaceElements GetMxWorkspaceElements(DataType dtype, int axis, int64_t physical_rows,
                                                  int64_t pitch, int64_t rows, int64_t cols, bool canonical,
                                                  bool nv, const Span& span) {
  CHECK_SPAN(physical_rows <= std::numeric_limits<int64_t>::max() / pitch, span)
      << "TQUANT physical element count overflows int64";
  constexpr int64_t kGroupSize = 32;
  const int64_t vector = dtype == DataType::FP32 ? 64 : 128;
  // Both pitched axis0 and flat axis1 load B16 NV maxima half a vector at a time.
  const bool b16_nv = nv && dtype != DataType::FP32;
  const int64_t maxima_per_load = b16_nv ? vector / 2 : vector;
  // A group covers 32 source elements. Even with a doubled FP32 buffer
  // and a final full vector, the element counts below fit in int64.
  auto round_up = [](int64_t count, int64_t width) { return (count + width - 1) / width * width; };
  if (axis == 0) {
    const int64_t last_row = (rows / kGroupSize - 1) * pitch;
    auto extent = [&](int64_t width) { return last_row + std::max(pitch, round_up(cols, width)); };
    return {extent(maxima_per_load), extent(vector)};
  }

  const int64_t groups = rows * (cols / kGroupSize);
  if (canonical) {
    if (dtype != DataType::FP32) {
      // The single-pass B16 reduction pads the last max write to a 32-byte block.
      // Its cutoff depends on the valid source width, even for padded rows.
      constexpr int64_t kSinglePassCols = 256;
      return {cols <= kSinglePassCols ? round_up(groups, 16) : groups, groups};
    }
    // The last pair in a canonical FP32 row may include one extra element.
    const int64_t paired = groups + (cols / kGroupSize) % 2;
    return {paired, paired};
  }
  const int64_t maxima = round_up(groups, maxima_per_load);
  // Flat B16 OCP reads scales in 16-byte groups. NV needs a full vector.
  if (dtype != DataType::FP32) return {maxima, round_up(groups, b16_nv ? vector : 8)};
  const int64_t physical = physical_rows * pitch;
  const bool unroll = physical > 1024 && physical % 256 == 0 && (rows * pitch) % 256 == 0;
  return {maxima, round_up(unroll ? groups * 2 : groups, vector)};
}

}  // namespace ir
}  // namespace pypto

#endif  // SRC_IR_OP_QUANT_MX_UTILS_H_
