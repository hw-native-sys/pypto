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

#ifndef SRC_IR_TRANSFORMS_UTILS_SPECIALIZE_URMA_LAYOUTS_H_
#define SRC_IR_TRANSFORMS_UTILS_SPECIALIZE_URMA_LAYOUTS_H_

#include "pypto/ir/program.h"
#include "src/ir/transforms/utils/urma_workspaces.h"

namespace pypto::ir {

/// Separate calls requiring different URMA constructor groupings. The graph
/// must describe the original calls with only HOST origins seeded. Rebuild
/// the identity and context plans if the returned program differs.
[[nodiscard]] ProgramPtr SpecializeUrmaLayouts(const ProgramPtr& program, const UrmaGraph& graph);

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_SPECIALIZE_URMA_LAYOUTS_H_
