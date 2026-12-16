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

#ifndef SRC_IR_TRANSFORMS_LOWER_L2_COLLECTIVE_LOWERER_H_
#define SRC_IR_TRANSFORMS_LOWER_L2_COLLECTIVE_LOWERER_H_

#include <cstddef>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir::lower_l2 {

class CollectiveContext : public IRVisitor {
 public:
  // Last consumer of each tensor, to avoid projecting unused writebacks.
  std::unordered_map<const Var*, const Expr*> last_call;

  std::string Fresh(const std::string& prefix) {
    while (true) {
      auto name = prefix + std::to_string(next_++);
      if (used_.insert(name).second) return name;
    }
  }

 protected:
  void VisitVarLike_(const VarPtr& var) override {
    used_.insert(var->name_hint_);
    used_.insert(auto_name::GetCompatibleBaseName(var->name_hint_));
  }
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "pld.tensor.alloc_window_buffer")) used_.insert(call->GetKwarg<std::string>("name"));
    IRVisitor::VisitExpr_(call);
    RecordUses(call, call->args_);
  }
  void VisitExpr_(const SubmitPtr& submit) override {
    IRVisitor::VisitExpr_(submit);
    RecordUses(submit, submit->args_);
  }

 private:
  void RecordUses(const ExprPtr& consumer, const std::vector<ExprPtr>& args) {
    for (const auto& arg : args) {
      if (auto var = AsVarLike(arg)) last_call[var.get()] = consumer.get();
    }
  }

  std::set<std::string> used_;
  size_t next_ = 0;
};

// Each builtin writes its target first, followed by its auxiliary tensors.
// Bind the complete result once, but expose only the target to the public op's
// consumers. Keep ignored results as effectful calls, with no tuple materialization.
class CollectiveLowerer : public IRMutator {
 public:
  explicit CollectiveLowerer(CollectiveContext& context) : context_(context) {}

 protected:
  virtual CallPtr LowerKernel(const CallPtr& call) = 0;

  ControlFlowBodyPtr VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    // A projection defined inside a branch or loop cannot escape it.
    auto saved = var_remap_;
    auto result = IRMutator::VisitControlFlowBody(body);
    var_remap_ = std::move(saved);
    return result;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto call = As<Call>(op->value_);
    auto kernel = call ? LowerKernel(call) : nullptr;
    if (!kernel) return IRMutator::VisitStmt_(op);
    return BindResults(call, kernel, op);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    auto call = As<Call>(op->expr_);
    auto kernel = call ? LowerKernel(call) : nullptr;
    if (!kernel) return IRMutator::VisitStmt_(op);
    return BindResults(call, kernel, nullptr);
  }

  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override {
    std::vector<StmtPtr> stmts;
    auto values = op->value_;
    for (auto& value : values) {
      auto call = As<Call>(value);
      auto kernel = call ? LowerKernel(call) : nullptr;
      if (!kernel) {
        // A bare return variable is a writeback identity. Calls in the return
        // expression still consume the latest values of their arguments.
        if (!AsVarLike(value)) value = VisitExpr(value);
        continue;
      }
      // Preserve ReturnParamsExplicit. The collective writes its target in
      // place, so a direct return names the original window after the task.
      auto target = ResultAliasedArgIndex(call);
      INTERNAL_CHECK_SPAN(target, call->span_) << "Managed collective must alias its target";
      stmts.push_back(BindResults(call, kernel, nullptr));
      value = call->args_[*target];
    }
    if (stmts.empty() && values == op->value_) return op;
    auto updated = MutableCopy(op);
    updated->value_ = std::move(values);
    stmts.push_back(updated);
    return SeqStmts::Flatten(std::move(stmts), op->span_);
  }

  ExprPtr BindPrefix(const std::string& prefix, const ExprPtr& value, const Span& span) {
    auto var = std::make_shared<Var>(context_.Fresh(prefix), value->GetType(), span);
    kernel_prefix_.push_back(std::make_shared<AssignStmt>(var, VisitExpr(value), span));
    return var;
  }

  CollectiveContext& context_;

 private:
  // Statements emitted while lowering the current kernel, consumed by BindResults.
  std::vector<StmtPtr> kernel_prefix_;

  VarPtr BindTuple(const CallPtr& kernel, std::vector<StmtPtr>& stmts) {
    auto results =
        std::make_shared<Var>(context_.Fresh("_collective_results_"), kernel->GetType(), kernel->span_);
    stmts.push_back(std::make_shared<AssignStmt>(results, VisitExpr(kernel), kernel->span_));
    return results;
  }

  StmtPtr BindResults(const CallPtr& call, const CallPtr& kernel, const AssignStmtPtr& assignment) {
    const auto& span = kernel->span_;
    std::vector<StmtPtr> stmts;
    stmts.swap(kernel_prefix_);
    VarPtr results;
    if (assignment) {
      results = BindTuple(kernel, stmts);
      auto updated = MutableCopy(assignment);
      updated->value_ = std::make_shared<TupleGetItemExpr>(results, 0, span);
      stmts.push_back(updated);
    }
    // An assignment already binds target. Thread any other live writebacks
    // through their tuple slots, including target on a discarded public result.
    auto tuple = As<TupleType>(kernel->GetType());
    INTERNAL_CHECK_SPAN(tuple && tuple->types_.size() <= kernel->args_.size(), span)
        << "Expected one result per writable collective operand";
    const size_t first = kernel->args_.size() - tuple->types_.size();
    for (size_t slot = assignment ? 1 : 0; slot < tuple->types_.size(); ++slot) {
      auto var = AsVarLike(kernel->args_[first + slot]);
      if (!var) continue;
      auto last = context_.last_call.find(var.get());
      if (last == context_.last_call.end() || last->second == call.get()) continue;
      if (!results) results = BindTuple(kernel, stmts);
      auto value = std::make_shared<TupleGetItemExpr>(results, slot, span);
      auto alias = std::make_shared<Var>(context_.Fresh("_collective_writeback_"), value->GetType(), span);
      stmts.push_back(std::make_shared<AssignStmt>(alias, value, span));
      var_remap_[var.get()] = alias;
    }
    if (assignment) var_remap_.erase(assignment->var_.get());
    if (!results) stmts.push_back(std::make_shared<EvalStmt>(VisitExpr(kernel), span));
    return SeqStmts::Flatten(std::move(stmts), span);
  }
};

}  // namespace pypto::ir::lower_l2

#endif  // SRC_IR_TRANSFORMS_LOWER_L2_COLLECTIVE_LOWERER_H_
