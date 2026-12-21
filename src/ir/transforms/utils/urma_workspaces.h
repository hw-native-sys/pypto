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

#ifndef SRC_IR_TRANSFORMS_UTILS_URMA_WORKSPACES_H_
#define SRC_IR_TRANSFORMS_UTILS_URMA_WORKSPACES_H_

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>

#include "pypto/ir/expr.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/utils/dist_tensor_alias_utils.h"

namespace pypto::ir {

/// Must-share classes for URMA workspaces, scoped to one immutable program.
/// Identities come from the consumer's plans (window parameters or their
/// corresponding CommCtx variables). Class numbers are local to a function
/// and never replace a transfer's own context, address or offset.
class UrmaWorkspaces {
 public:
  using Plans = std::unordered_map<std::string, dist_tensor_alias::FunctionCtxPlan>;

  /// The plans must outlive this analysis. Query before rewriting the program.
  UrmaWorkspaces(ProgramPtr program, const Plans& plans) : program_(std::move(program)), plans_(plans) {}

  /// Zero means unproven. Two zeroes never establish equivalence.
  [[nodiscard]] size_t ClassOf(const std::string& function, const Var* window);

  /// Compare only within one function. Unproven windows keep their own
  /// identity, so two unknown classes can never match by accident.
  using Key = std::variant<const Var*, size_t>;
  [[nodiscard]] Key ReuseKey(const std::string& function, const Var* window);
  [[nodiscard]] bool Compatible(const std::string& function, const VarPtr& session, const VarPtr& endpoint);

 private:
  ProgramPtr program_;
  const Plans& plans_;
  // Share one graph walk across all candidate windows of this program.
  std::optional<std::unordered_map<std::string, std::unordered_map<const Var*, size_t>>> classes_;
};

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_URMA_WORKSPACES_H_
