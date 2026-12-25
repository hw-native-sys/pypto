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

#ifndef SRC_IR_TRANSFORMS_UTILS_VALID_EXTENT_PROOFS_H_
#define SRC_IR_TRANSFORMS_UTILS_VALID_EXTENT_PROOFS_H_

#include <memory>
#include <unordered_set>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"

namespace pypto::ir {

// Collect Tile and Buffer accesses in `function` whose dynamic valid extents
// are provably strictly positive whenever control reaches them.
// Returned pointers reference the unchanged IR of `function`.
// Lazily builds and reuses `facts` on `program` only when `function` contains
// at least one eligible dynamic access.
[[nodiscard]] std::unordered_set<const Call*> CollectProvenNonEmptyAccesses(
    const FunctionPtr& function, const ProgramPtr& program,
    std::shared_ptr<scalar_offset_facts::ScalarOffsetFactStore>& facts);

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_VALID_EXTENT_PROOFS_H_
