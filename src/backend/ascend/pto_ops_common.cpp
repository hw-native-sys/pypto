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

/**
 * @file pto_ops_common.cpp
 * @brief Shared PTO op registration for all PTO-based backends.
 *
 * Provides RegisterPTOOps() which registers shared PTO operators except the
 * separately registered select family to any backend instance by delegating to the
 * per-category RegisterXxxOps entry points (declared in pto_ops_internal.h).
 * Backends that need to override specific ops can pass those op names in the
 * exclude_ops set and register their own implementations before calling this
 * function.
 */

#include <string>
#include <unordered_set>

#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/common/backend.h"
#include "src/backend/ascend/pto_ops_internal.h"

namespace pypto {
namespace backend {

void RegisterPTOOps(Backend& backend, AscendPtoTarget target,
                    const std::unordered_set<std::string>& exclude_ops) {
  // Elementwise first to preserve the historical kSimpleOps-first registration
  // order. No op name is registered by more than one category, so the relative
  // order across categories is otherwise immaterial.
  RegisterElementwiseOps(backend, target, exclude_ops);
  RegisterMemoryOps(backend, target, exclude_ops);
  RegisterDataMoveOps(backend, target, exclude_ops);
  RegisterCrossCoreOps(backend, target, exclude_ops);
  RegisterDistributedOps(backend, target, exclude_ops);
  RegisterPrefetchOps(backend, target, exclude_ops);
}

}  // namespace backend
}  // namespace pypto
