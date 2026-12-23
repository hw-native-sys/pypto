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

#ifndef SRC_IR_OP_QUANT_MX_WORKSPACE_H_
#define SRC_IR_OP_QUANT_MX_WORKSPACE_H_

#include <cstdint>
#include <string>

#include "pypto/ir/span.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

// Dimensions are in source elements. The last vector load can extend past
// the logical group grid without changing the payload or exponent layouts.
struct MxWorkspaceShape {
  int64_t rows;
  int64_t cols;
  int64_t valid_rows;
  int64_t valid_cols;

  // Raw buffers can end after the last load, before the end of the padded row.
  int64_t required_elements;
};

struct MxQuantGeometry {
  int64_t group_rows;
  int64_t group_cols;
  MxWorkspaceShape amax;
  MxWorkspaceShape scaling;
};

// Source is the checked, statically shaped TQUANT operand after any transpose.
MxQuantGeometry GetMxQuantGeometry(const TileTypePtr& src, int group_axis, const std::string& algorithm,
                                   bool canonical_axis1, const Span& span);

}  // namespace pypto::ir

#endif  // SRC_IR_OP_QUANT_MX_WORKSPACE_H_
