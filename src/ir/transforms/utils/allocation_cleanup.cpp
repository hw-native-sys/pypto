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

#include "src/ir/transforms/utils/allocation_cleanup.h"

#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/utils/attrs.h"

namespace pypto::ir::allocation_cleanup {
namespace {

// Only operator calls carry these tags. IRMutator traverses Submit arguments and dependencies.
class StripPipelineMembershipMutator : public IRMutator {
 public:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto visited = IRMutator::VisitExpr_(op);
    auto call = As<Call>(visited);
    if (!call || (!call->HasAttr(kPipelineMembershipAttr) && !call->HasAttr(kPipelineOriginsAttr))) {
      return visited;
    }
    auto attrs = StripAttr(StripAttr(call->attrs_, kPipelineMembershipAttr), kPipelineOriginsAttr);
    return std::make_shared<Call>(call->op_, call->args_, call->kwargs_, std::move(attrs), call->GetType(),
                                  call->span_);
  }
};

bool IsUnusedAllocStmt(const StmtPtr& stmt, const std::set<const Var*>& used_bases) {
  const auto assign = As<AssignStmt>(stmt);
  const auto call = assign ? As<Call>(assign->value_) : nullptr;
  return call && (IsOp(call, "tile.alloc") || IsOp(call, "tensor.alloc")) &&
         used_bases.count(assign->var_.get()) == 0;
}

}  // namespace

StmtPtr StripPipelineMembership(const StmtPtr& body) {
  return StripPipelineMembershipMutator().VisitStmt(body);
}

StmtPtr RemoveUnusedAllocStatements(const StmtPtr& body, const std::set<const Var*>& used_bases) {
  const auto sequence = As<SeqStmts>(body);
  if (!sequence) return body;

  std::vector<StmtPtr> retained;
  retained.reserve(sequence->stmts_.size());
  for (const StmtPtr& statement : sequence->stmts_) {
    if (!IsUnusedAllocStmt(statement, used_bases)) retained.push_back(statement);
  }
  return retained.size() == sequence->stmts_.size() ? body
                                                    : SeqStmts::Flatten(std::move(retained), body->span_);
}

}  // namespace pypto::ir::allocation_cleanup
