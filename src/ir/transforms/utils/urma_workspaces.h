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
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/utils/dist_tensor_alias_utils.h"

namespace pypto::ir {

/// Each partition is local to one function. The exact partition distinguishes
/// external HOST parameters. The possible partition treats all external domains
/// as one, but never identifies them with a program-owned domain.
struct UrmaDomain {
  size_t exact = 0;
  size_t possible = 0;
  bool internal = false;
};
using UrmaClasses = std::unordered_map<const Var*, UrmaDomain>;

struct UrmaBinding {
  const Var* formal;
  const Var* actual;
};

struct UrmaCallSite {
  const Expr* expr;
  std::string callee;
  std::vector<UrmaBinding> bindings;
};

struct UrmaNode {
  size_t pending = 0;
  UrmaClasses classes;
  std::vector<UrmaCallSite> calls;
  std::vector<const Var*> constructors;
  std::vector<const Var*> endpoints;
};
using UrmaGraph = std::unordered_map<std::string, UrmaNode>;

/// A missing origin (e.g. standalone InCore IR) is not an external L3 argument.
enum class UrmaRelation { Same, Different, External, Unresolved };

/// URMA workspace relationships, scoped to one immutable program.
/// Identities come from the consumer's plans (window parameters or their
/// corresponding CommCtx variables). Class numbers are local to a function
/// and never replace a transfer's own context, address or offset.
class UrmaWorkspaces {
 public:
  using Plans = std::unordered_map<std::string, dist_tensor_alias::FunctionCtxPlan>;

  /// The plans must outlive this analysis. Query before rewriting the program.
  UrmaWorkspaces(ProgramPtr program, const Plans& plans) : program_(std::move(program)), plans_(plans) {}

  /// Split incompatible internal layouts before rewriting session uses.
  [[nodiscard]] ProgramPtr Specialize();
  void WarnExternalBindings();

  /// Zero means no L3 origin. Two zeroes never establish equivalence.
  [[nodiscard]] size_t ClassOf(const std::string& function, const Var* window);
  [[nodiscard]] bool IsInternal(const std::string& function, const Var* window);
  [[nodiscard]] UrmaRelation Compare(const std::string& function, const Var* session, const Var* endpoint);

 private:
  ProgramPtr program_;
  const Plans& plans_;
  [[nodiscard]] UrmaDomain DomainOf(const std::string& function, const Var* window);
  UrmaGraph& Graph();
  const UrmaGraph& Resolve();
  std::optional<UrmaGraph> graph_;
  bool resolved_ = false;
};

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_URMA_WORKSPACES_H_
