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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_GM_ORIGIN_ANALYSIS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_GM_ORIGIN_ANALYSIS_H_

#include <map>
#include <optional>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"

namespace pypto::ir {

/// Includes explicitly designated HOST/CHIP orchestrators whose function type is still opaque.
[[nodiscard]] bool HasOrchestrationBody(const Function* func);

/// Immediate operand of a metadata-only GM view. The caller must still prove the
/// storage of a loop-carried or merged operand. Other producers return null.
[[nodiscard]] ExprPtr GetGmViewStorageSource(const CallPtr& call, bool orchestration);

/// Each InCore function has one entry per original parameter. A missing origin
/// may alias any other entry. Distinct known groups denote disjoint allocations
/// within that invocation; group zero represents all external caller storage.
using GmOriginAnalysisResult = std::map<const Function*, std::vector<std::optional<int>>>;

[[nodiscard]] GmOriginAnalysisResult AnalyzeGmOrigins(const ProgramPtr& program);

}  // namespace pypto::ir

#endif  // PYPTO_IR_TRANSFORMS_UTILS_GM_ORIGIN_ANALYSIS_H_
