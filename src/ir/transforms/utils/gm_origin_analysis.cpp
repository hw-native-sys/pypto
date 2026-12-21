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

#include "pypto/ir/transforms/utils/gm_origin_analysis.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"

namespace pypto::ir {

bool HasOrchestrationBody(const Function* func) {
  // Explicit HOST/CHIP level+role orchestrators can still be Opaque.
  return IsOrchestrationLike(func->func_type_) || func->role_ == Role::Orchestrator;
}

ExprPtr GetGmViewStorageSource(const CallPtr& call, bool orchestration) {
  if (!call || As<GlobalVar>(call->op_) || call->args_.empty()) return nullptr;
  // A device tensor.slice can become a tile.load. Only tensor.view is an
  // explicit GM descriptor in either context; the orchestration emitter
  // implements the other operations on a runtime tensor's geometry.
  if (IsOp(call, "tensor.view") ||
      (orchestration &&
       (IsOp(call, "tensor.slice") || IsOp(call, "tensor.reshape") || IsOp(call, "tensor.reinterpret_view") ||
        IsOp(call, "tensor.transpose") || IsOp(call, "tensor.set_validshape")))) {
    return call->args_.front();
  }
  return nullptr;
}

namespace {

// The graph owns each internal root, including synthetic allocations returned by helpers.
// An engaged null VarPtr is the external pool (group 0); nullopt means unknown.
using Origin = std::optional<VarPtr>;
using Origins = std::vector<Origin>;

bool SameOrigin(const Origin& lhs, const Origin& rhs) {
  if (!lhs || !rhs) return lhs.has_value() == rhs.has_value();
  return lhs->get() == rhs->get();
}

struct CallSite {
  FunctionPtr callee;
  CallPtr call;
};

struct FunctionState {
  std::vector<CallSite> calls;
  size_t remaining = 0;
  bool has_binding = false;
  // A runtime-allocated Out gap in even one Submit rules out that suffix
  // everywhere; never expand it to N placeholder operands at every site.
  size_t common_prefix = 0;
  Origins params;
  bool single_site_leaf = false;
  std::optional<size_t> disjoint_carry;
};

using CallGraph = std::map<const Function*, FunctionState>;

class CallCollector : public IRVisitor {
 public:
  CallCollector(const ProgramPtr& program, CallGraph& graph, FunctionState& caller)
      : program_(program), graph_(graph), caller_(caller) {}

 protected:
  void VisitExpr_(const CallPtr& op) override {
    Record(op);
    IRVisitor::VisitExpr_(op);
  }
  void VisitExpr_(const SubmitPtr& op) override {
    Record(SubmitToCallView(op));
    IRVisitor::VisitExpr_(op);
  }

 private:
  void Record(const CallPtr& call) {
    if (!As<GlobalVar>(call->op_)) return;
    if (const auto callee = program_->GetFunction(call->op_->name_)) {
      caller_.calls.push_back({callee, call});
      auto& target = graph_[callee.get()];
      const size_t supplied = transform_utils::CallerSuppliedArgCount(call, callee);
      target.common_prefix = target.remaining == 0 ? supplied : std::min(target.common_prefix, supplied);
      ++target.remaining;
    }
  }

  const ProgramPtr& program_;
  CallGraph& graph_;
  FunctionState& caller_;
};

// Designate uniquely bound local allocations as roots when tracing outgoing calls.
class LocalAllocations : public IRVisitor {
 public:
  std::vector<VarPtr> allocations;
  std::unordered_map<const Var*, size_t> counts;
  std::unordered_map<const Var*, ExprPtr> backedges;

 protected:
  void VisitStmt_(const ForStmtPtr& loop) override {
    if (loop->body_ && loop->iter_args_.size() == loop->body_->yield_values_.size()) {
      for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
        const auto& carry = loop->iter_args_[i];
        if (As<TensorType>(carry->GetType())) {
          backedges.emplace(carry.get(), loop->body_->yield_values_[i]);
        }
      }
    }
    IRVisitor::VisitStmt_(loop);
  }

  void VisitStmt_(const AssignStmtPtr& assign) override {
    if (AsTensorTypeLike(assign->var_->GetType())) {
      ++counts[assign->var_.get()];
      const auto call = As<Call>(assign->value_);
      if (call && !As<GlobalVar>(call->op_) && IsOp(call, "tensor.create")) {
        allocations.push_back(assign->var_);
      }
    }
    IRVisitor::VisitStmt_(assign);
  }
};

// Return one flat row of actual origins per outgoing site, in callee parameter
// order. The lineage walk indexes the caller body once across all its sites.
Origins TraceActuals(const ProgramPtr& program, const Function* func, CallGraph& graph,
                     return_lineage::StorageTraceSession& session) {
  const auto& state = graph.at(func);
  LocalAllocations locals;
  locals.VisitStmt(func->body_);

  auto designated = func->params_;
  std::unordered_map<const Var*, Origin> roots;
  return_lineage::StorageAliases aliases;
  std::map<const Var*, const Var*> representatives;
  for (size_t i = 0; i < state.params.size(); ++i) {
    const auto* var = designated[i].get();
    const auto& origin = state.params[i];
    roots.emplace(var, origin);
    if (!origin) continue;
    auto [it, inserted] = representatives.emplace(origin->get(), var);
    if (!inserted) aliases.emplace(var, it->second);
  }
  // A formal rebound in pre-SSA IR must still pass the tracer's normal formal
  // validation. Never reintroduce it as a trusted local allocation or view.
  for (const auto& param : func->params_) ++locals.counts[param.get()];
  for (const auto& allocation : locals.allocations) {
    if (locals.counts.at(allocation.get()) == 1) designated.push_back(allocation);
  }

  std::vector<ExprPtr> queries;
  struct CarryCheck {
    FunctionState* leaf;
    size_t begin;
    size_t index;
    IterArgPtr carry;
  };
  std::vector<CarryCheck> checks;
  for (const auto& site : state.calls) {
    auto& target = graph.at(site.callee.get());
    const size_t begin = queries.size();
    for (size_t i = 0; i < target.common_prefix; ++i) {
      queries.push_back(AsTensorTypeLike(site.callee->params_[i]->GetType()) ? site.call->args_[i] : nullptr);
      if (target.single_site_leaf && HasOrchestrationBody(func)) {
        auto carry = As<IterArg>(queries.back());
        if (carry && locals.backedges.count(carry.get()) && !locals.counts.count(carry.get())) {
          checks.push_back({&target, begin, i, carry});
        }
      }
    }
  }
  const size_t actual_count = queries.size();
  for (const auto& check : checks) {
    queries.push_back(check.carry->initValue_);
    queries.push_back(locals.backedges.at(check.carry.get()));
  }
  const auto trace = return_lineage::TraceExprsToStorageRoots(queries, func, designated, program,
                                                              func->params_.size(), aliases, session);
  Origins actuals;
  actuals.reserve(actual_count);
  for (size_t i = 0; i < actual_count; ++i) {
    const auto& root = trace[i];
    if (!root) {
      actuals.emplace_back();
      continue;
    }
    // Any proven non-formal is a local create or a fresh factory call result.
    const auto it = roots.find(root.get());
    actuals.push_back(it == roots.end() ? Origin(root) : it->second);
  }
  if (checks.empty()) return actuals;
  std::unordered_set<const Var*> local_roots;
  for (size_t i = func->params_.size(); i < designated.size(); ++i) local_roots.insert(designated[i].get());
  // A direct carry is either its initializer or the preceding yield. Keep both
  // allocation sites distinct from every other tensor in this invocation.
  // Repeated executions of one allocation site are never assumed disjoint.
  size_t offset = actual_count;
  for (const auto& check : checks) {
    const auto& initial = trace[offset++];
    const auto& next = trace[offset++];
    if (actuals[check.begin + check.index] || initial == next || !local_roots.count(initial.get()) ||
        !local_roots.count(next.get())) {
      continue;
    }
    bool disjoint = true;
    for (size_t i = 0; i < check.leaf->common_prefix; ++i) {
      if (i == check.index || !queries[check.begin + i]) continue;
      const auto& other = actuals[check.begin + i];
      if (!other || *other == initial || *other == next) {
        disjoint = false;
        break;
      }
    }
    if (disjoint) check.leaf->disjoint_carry = check.index;
  }
  return actuals;
}

std::vector<std::optional<int>> NumberGroups(const Origins& roots, std::optional<size_t> disjoint_carry = {}) {
  std::map<const Var*, int> groups{{nullptr, 0}};
  std::vector<std::optional<int>> result(roots.size());
  for (size_t i = 0; i < roots.size(); ++i) {
    const auto& root = roots[i];
    if (root) {
      result[i] = groups.emplace(root->get(), static_cast<int>(groups.size())).first->second;
    }
  }
  // The set of possible roots is only a leaf-local group. Never forward a
  // representative root to the general storage tracer.
  if (disjoint_carry) result[*disjoint_carry] = static_cast<int>(groups.size());
  return result;
}

void PropagateCallOrigins(const ProgramPtr& program, const std::vector<const Function*>& order,
                          CallGraph& graph) {
  return_lineage::StorageTraceSession session(
      std::unordered_set<const Function*>(order.begin(), order.end()));
  for (const auto* func : order) {
    const auto& state = graph.at(func);
    if (state.calls.empty()) continue;
    const auto actuals = TraceActuals(program, func, graph, session);
    size_t offset = 0;
    for (const auto& site : state.calls) {
      auto& callee = graph.at(site.callee.get());
      for (size_t i = 0; i < callee.common_prefix; ++i) {
        auto& param = callee.params[i];
        const auto& actual = actuals[offset++];
        if (!callee.has_binding) {
          param = actual;
        } else if (!SameOrigin(param, actual)) {
          param.reset();
        }
      }
      callee.has_binding = true;
    }
  }
}

}  // namespace

GmOriginAnalysisResult AnalyzeGmOrigins(const ProgramPtr& program) {
  CallGraph graph;
  for (const auto& [_, func] : program->functions_) {
    auto& state = graph[func.get()];
    state.params.resize(func->params_.size());
    if (func->body_) CallCollector(program, graph, state).VisitStmt(func->body_);
  }

  std::vector<const Function*> order;
  for (auto& [func, state] : graph) {
    // Every L2 Orchestration can also be selected directly as a public entry.
    // Include that external call in the consensus even if another body calls
    // it with a fresh allocation. A called Graph, in contrast, is internal.
    const bool standalone = state.remaining == 0;
    state.single_site_leaf = state.remaining == 1 && state.calls.empty() && IsInCoreType(func->func_type_);
    if (func->func_type_ == FunctionType::Orchestration ||
        (standalone && (HasOrchestrationBody(func) || IsInCoreType(func->func_type_)))) {
      state.has_binding = true;  // the implicit external site is already accounted for
      const size_t supplied = standalone ? func->params_.size() : state.common_prefix;
      for (size_t i = 0; i < supplied; ++i) {
        if (AsTensorTypeLike(func->params_[i]->GetType())) state.params[i] = VarPtr{};
      }
    }
    if (standalone) order.push_back(func);
  }

  // Finish the topological order before tracing results: a recursive callee
  // must remain unknown even if its return ignores the recursive call.
  for (size_t i = 0; i < order.size(); ++i) {
    for (const auto& site : graph.at(order[i]).calls) {
      if (--graph.at(site.callee.get()).remaining == 0) order.push_back(site.callee.get());
    }
  }
  PropagateCallOrigins(program, order, graph);

  GmOriginAnalysisResult result;
  for (const auto& [func, state] : graph) {
    if (IsInCoreType(func->func_type_)) {
      result[func] = state.remaining == 0 ? NumberGroups(state.params, state.disjoint_carry)
                                          : NumberGroups(Origins(func->params_.size()));
    }
  }
  return result;
}

}  // namespace pypto::ir
