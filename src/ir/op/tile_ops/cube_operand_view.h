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

#ifndef SRC_IR_OP_TILE_OPS_CUBE_OPERAND_VIEW_H_
#define SRC_IR_OP_TILE_OPS_CUBE_OPERAND_VIEW_H_

#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

// MAD reads L0 operands packed to their valid extents in whole fractal blocks.
// Both TMOV and TEXTRACT need the compact form to pass those extents to the
// transfer. Otherwise a padded box leaves gaps between the blocks MAD reads.
inline void StampCubeOperandCompact(TileView& view, MemorySpace space, const std::vector<ExprPtr>& shape) {
  if ((space == MemorySpace::Left || space == MemorySpace::Right) &&
      !tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, shape)) {
    view.compact = CompactMode::normal;
  }
}

}  // namespace pypto::ir

#endif  // SRC_IR_OP_TILE_OPS_CUBE_OPERAND_VIEW_H_
