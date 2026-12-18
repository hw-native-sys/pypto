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

#ifndef SRC_IR_TRANSFORMS_UTILS_DIRECTION_ABI_H_
#define SRC_IR_TRANSFORMS_UTILS_DIRECTION_ABI_H_

#include <cstddef>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "pypto/ir/program.h"

namespace pypto {
namespace ir {

// Apply inferred directions atomically to definitions and all their users.
// On entry arguments still follow the order in 'updated'.
// Tensor lowering may recover an incomplete logical signature once all
// computed outputs have caller-visible storage.
ProgramPtr RebuildDirectionABI(const ProgramPtr& original, const ProgramPtr& updated,
                               const std::unordered_set<std::string>& fixed_entries = {},
                               bool materialized = false);

// Definitions and calls already agree on the retained prefix followed by
// hoisted arguments. Only the prefix participates in the old return ABI.
ProgramPtr RebuildHoistedGraphABI(const ProgramPtr& program,
                                  const std::unordered_map<std::string, size_t>& retained_counts);

}  // namespace ir
}  // namespace pypto

#endif  // SRC_IR_TRANSFORMS_UTILS_DIRECTION_ABI_H_
