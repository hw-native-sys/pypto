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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_HOST_SPMD_H_
#define PYPTO_IR_TRANSFORMS_UTILS_HOST_SPMD_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/collective_operand_utils.h"

namespace pypto::ir {

/// One HOST wrapper is a straight-line parameter template, never a scheduled
/// callable. Preparations stay in SSA order. Source indices refer to the wrapper
/// signature and remain valid when context suffixes are added.
struct HostSpmdPlan {
  CallPtr dispatch;
  // Exactly one target is present. A builtin's CHIP entry comes from a
  // template and has no corresponding CHIP Function in the program.
  FunctionPtr chip;
  std::optional<CollectiveOperandRoles> collective;
  std::vector<AssignStmtPtr> preparation;
  std::unordered_map<const Var*, size_t> sources;

  [[nodiscard]] size_t Source(const ExprPtr& arg) const;
};

HostSpmdPlan InspectHostSpmd(const FunctionPtr& wrapper, const ProgramPtr& program);
void CheckHostWorkers(const std::vector<int32_t>& workers, const Span& span);

}  // namespace pypto::ir

#endif  // PYPTO_IR_TRANSFORMS_UTILS_HOST_SPMD_H_
