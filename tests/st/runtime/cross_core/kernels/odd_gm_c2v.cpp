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

#include <cstdint>
#include <pto/pto-inst.hpp>

#include "tensor.h"

using namespace pto;

namespace {
constexpr int kDim = 16;
constexpr int kElements = kDim * kDim;
constexpr int kSlots = 2;
using Pipe = TPipe<0, Direction::DIR_C2V_GM, kElements * sizeof(float), kSlots, kSlots>;

template <typename T>
AICORE inline __gm__ T* TensorData(int64_t arg) {
  auto tensor = reinterpret_cast<__gm__ Tensor*>(arg);
  return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <TileSplitAxis Split>
AICORE inline void Transfer(__gm__ int64_t* args) {
  constexpr bool by_row = Split == TileSplitAxis::TILE_UP_DOWN_ODD;
  Pipe pipe(TensorData<float>(args[2]), 0, 0);
  const int frames = args[4];
#ifdef __DAV_CUBE__
  using Input = GlobalTensor<half, Shape<1, 1, 1, kDim, kDim>, pto::Stride<1, 1, 1, kDim, 1>>;
  using Mat = Tile<TileType::Mat, half, kDim, kDim, BLayout::ColMajor, kDim, kDim, SLayout::RowMajor, 512>;
  Mat a, b;
  TileLeft<half, kDim, kDim> left;
  TileRight<half, kDim, kDim> right;
  TileAcc<float, kDim, kDim> product;
  // FIX writes a packed 15x16 or 16x15 rectangle from the full matmul accumulator.
  using Payload = TileAcc<float, kDim, kDim, by_row ? kDim - 1 : kDim, by_row ? kDim : kDim - 1>;
  Payload payload;
  TASSIGN(a, 0);
  TASSIGN(b, kElements * sizeof(half));
  TASSIGN(left, 0);
  TASSIGN(right, 0);
  TASSIGN(product, 0);
  TASSIGN(payload, 0);
  Input identity(TensorData<half>(args[1]));
  TLOAD(b, identity);
  pipe_barrier(PIPE_ALL);
  TMOV(right, b);
  for (int frame = 0; frame < frames; ++frame) {
    Input tagged(TensorData<half>(args[0]) + frame * kElements);
    TLOAD(a, tagged);
    pipe_barrier(PIPE_ALL);
    TMOV(left, a);
    pipe_barrier(PIPE_ALL);
    TMATMUL(product, left, right);
    pipe_barrier(PIPE_ALL);
    TPUSH<Pipe, Payload, Split>(pipe, payload);
    pipe_barrier(PIPE_ALL);
  }
#elif defined(__DAV_VEC__)
  const int physical = get_subblockid();
  const int pop_mode = args[6];  // 0 = implicit, 1 = explicit physical, 2 = explicit peer
  const int logical = pop_mode == 2 ? 1 - physical : physical;
  const int rows = by_row ? kDim / 2 - logical : kDim;
  const int cols = by_row ? kDim : kDim / 2 - logical;
  using Band = Tile<TileType::Vec, float, by_row ? kDim / 2 : kDim, by_row ? kDim : kDim / 2,
                    BLayout::RowMajor, -1, -1>;
  using Output = GlobalTensor<float, Shape<1, 1, 1, -1, -1>, pto::Stride<1, 1, 1, kDim, 1>>;
  for (int frame = 0; frame < frames; ++frame) {
    Band band(rows, cols);
    if (pop_mode == 0) {
      TPOP<Pipe, Band, Split>(pipe, band);
    } else {
      TPOP<Pipe, Band, Split>(pipe, band, logical);
    }
    pipe_barrier(PIPE_ALL);
    Output output(TensorData<float>(args[3]) + (2 * frame + physical) * kElements,
                  Shape<1, 1, 1, -1, -1>(rows, cols), pto::Stride<1, 1, 1, kDim, 1>());
    TSTORE(output, band);
    pipe_barrier(PIPE_ALL);
    TFREE<Pipe, Split>(pipe);
  }
#endif
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  if (args[5] == 3) {
    Transfer<TileSplitAxis::TILE_UP_DOWN_ODD>(args);
  } else {
    Transfer<TileSplitAxis::TILE_LEFT_RIGHT_ODD>(args);
  }
}
