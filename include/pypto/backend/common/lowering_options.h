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

#ifndef PYPTO_BACKEND_COMMON_LOWERING_OPTIONS_H_
#define PYPTO_BACKEND_COMMON_LOWERING_OPTIONS_H_

#include <optional>

#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/passes.h"

namespace pypto::backend {

struct BackendLoweringOptions {
  ir::MemoryPlanner memory_planner = ir::MemoryPlanner::PyPTO;
  bool enable_buffer_ir = true;
  bool analyze_auto_scopes_for_deps = false;
  std::optional<ir::Pass> auto_layout = std::nullopt;
  bool reselect_internal_layouts = false;
  bool defer_nz_blocking = false;
};

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_COMMON_LOWERING_OPTIONS_H_
