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

#include "src/ir/transforms/utils/urma_workspaces.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/dist_tensor_alias_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir {
namespace {

using Classes = std::unordered_map<const Var*, size_t>;
using ProgramClasses = std::unordered_map<std::string, Classes>;

size_t Lookup(const Classes& classes, const Var* identity) {
  auto it = classes.find(identity);
  return it == classes.end() ? 0 : it->second;
}

struct Node;

struct CallSite {
  Node* callee;
  // One entry per distributed formal, including unresolved actuals.
  std::vector<std::pair<const Var*, const Var*>> bindings;
};

struct Node {
  size_t pending = 0;
  Classes classes;
  std::vector<CallSite> calls;
  std::vector<const Var*> unresolved_carries;
};

// Refine the callee partition by the caller partition, never by comparing
// domain IDs across different calls. (a,b) and (c,d) can each share a
// workspace even if the two calls use different domains. Linear storage,
// O(N log N) time over actual arguments, without enumerating formal pairs.
void Intersect(const Classes& caller, const CallSite& call) {
  auto& classes = call.callee->classes;
  const bool first = classes.empty();
  std::map<std::pair<size_t, size_t>, size_t> groups;
  for (const auto& [formal, actual] : call.bindings) {
    const size_t previous = first ? 1 : Lookup(classes, formal);
    const size_t incoming = Lookup(caller, actual);
    if (!previous || !incoming) {
      classes[formal] = 0;
      continue;
    }
    auto group = groups.try_emplace({previous, incoming}, groups.size() + 1).first;
    classes[formal] = group->second;
  }
}

using Graph = std::unordered_map<std::string, Node>;

class CollectCalls : public dist_tensor_alias::DistParamAliasCollector {
 public:
  CollectCalls(const ProgramPtr& program, const UrmaWorkspaces::Plans& plans, const FunctionPtr& func,
               Graph* graph)
      : DistParamAliasCollector(program, &plans, plans.count(func->name_) ? &plans.at(func->name_) : nullptr),
        program_(program),
        plans_(plans),
        graph_(graph),
        caller_((*graph)[func->name_]),
        host_(func->level_ == Level::HOST &&
              (func->func_type_ == FunctionType::Orchestration || func->role_ == Role::Orchestrator)) {}

 protected:
  void VisitStmt_(const CommDomainScopeStmtPtr& op) override {
    if (host_) {
      const bool urma = std::find(op->engines_.begin(), op->engines_.end(), "urma") != op->engines_.end();
      const size_t group = urma ? ++domain_ : 0;
      for (const auto& slot : op->slots_) {
        if (!slot || !slot->base_) continue;
        auto [it, unique] = caller_.classes.emplace(slot->base_.get(), group);
        if (!unique) it->second = 0;  // Ambiguous allocation ownership.
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    // Seed only allocation-backed window definitions. A type copied onto a
    // parameter or an ambiguous join is not evidence of a HOST binding.
    auto call = As<Call>(op->value_);
    if (host_ && IsOp(call, "pld.tensor.window") && !call->args_.empty() && op->var_) {
      auto base = AsVarLike(call->args_.front());
      if (base && Lookup(caller_.classes, base.get())) alias_to_ctx[op->var_.get()] = base;
    }
    DistParamAliasCollector::VisitStmt_(op);
  }

  void VisitStmt_(const ForStmtPtr& op) override { VisitLoop(op); }
  void VisitStmt_(const WhileStmtPtr& op) override { VisitLoop(op); }

  void VisitExpr_(const CallPtr& op) override {
    Record(op->op_, op->args_);
    IRVisitor::VisitExpr_(op);
  }
  void VisitExpr_(const SubmitPtr& op) override {
    Record(op->op_, op->args_);
    IRVisitor::VisitExpr_(op);
  }

 private:
  template <typename Loop>
  void VisitLoop(const Loop& op) {
    // The alias collector seeds each carry from its initial value and rejects
    // conflicting backedges. It also tolerates unknown yields. In that case
    // withdraw the seed before propagating any calls, including earlier uses
    // inside the loop that could observe an unknown value on a later iteration.
    DistParamAliasCollector::VisitStmt_(op);
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      const auto& arg = op->iter_args_[i];
      if (!arg || !IsA<DistributedTensorType>(arg->GetType())) continue;
      auto seed = ResolveCtx(arg);
      if (seed && !ResolveCtx(op->body_->yield_values_[i])) caller_.unresolved_carries.push_back(seed.get());
    }
  }

  void Record(const OpPtr& op, const std::vector<ExprPtr>& args) {
    auto global = As<GlobalVar>(op);
    if (!global) return;
    auto it = plans_.find(global->name_);
    if (it == plans_.end() || it->second.dist_param_indices.empty()) return;
    auto callee = program_->GetFunction(global->name_);
    if (!callee || callee->level_ == Level::HOST) return;
    auto& target = (*graph_)[global->name_];
    ++target.pending;
    const auto& plan = it->second;
    // A missing argument blocks the callee just like a recursive dependency.
    // Never infer a class from only the complete subset of its callers.
    if (plan.dist_param_indices.back() >= args.size()) return;
    CallSite call{&target, {}};
    for (size_t i : plan.dist_param_indices) {
      const auto& formal = plan.param_to_ctx.at(callee->params_[i].get());
      call.bindings.emplace_back(formal.get(), ResolveCtx(args[i]).get());
    }
    caller_.calls.push_back(std::move(call));
  }

  const ProgramPtr& program_;
  const UrmaWorkspaces::Plans& plans_;
  Graph* graph_;
  Node& caller_;
  bool host_;
  size_t domain_ = 0;
};

ProgramClasses Analyze(const ProgramPtr& program, const UrmaWorkspaces::Plans& plans) {
  Graph graph;
  try {
    for (const auto& [gv, func] : program->functions_) {
      if (!func || !func->body_) continue;
      CollectCalls collector(program, plans, func, &graph);
      collector.VisitStmt(func->body_);
    }
  } catch (const pypto::ValueError&) {
    // Unsupported alias joins are diagnosed by the owning pass. In particular,
    // never propagate a partial graph or throw from the property verifier.
    return {};
  }

  // Process each call once. External roots have no seed. A cycle (and
  // anything depending on it) never reaches zero and exports no proof.
  std::vector<Node*> ready;
  for (auto& [name, node] : graph) {
    if (!node.pending) ready.push_back(&node);
  }
  while (!ready.empty()) {
    auto* caller = ready.back();
    ready.pop_back();
    for (const auto* seed : caller->unresolved_carries) caller->classes.erase(seed);
    for (const auto& call : caller->calls) {
      Intersect(caller->classes, call);
      if (--call.callee->pending == 0) ready.push_back(call.callee);
    }
  }
  ProgramClasses result;
  for (auto& [name, node] : graph) {
    if (!node.pending) result.emplace(name, std::move(node.classes));
  }
  return result;
}

}  // namespace

size_t UrmaWorkspaces::ClassOf(const std::string& function, const Var* window) {
  if (!classes_) classes_ = Analyze(program_, plans_);
  auto it = classes_->find(function);
  return it == classes_->end() ? 0 : Lookup(it->second, window);
}

UrmaWorkspaces::Key UrmaWorkspaces::ReuseKey(const std::string& function, const Var* window) {
  // A single distributed parameter has no cross-window candidate.
  auto plan = plans_.find(function);
  if (plan != plans_.end() && plan->second.dist_param_indices.size() > 1) {
    if (const size_t group = ClassOf(function, window)) return group;
  }
  return window;
}

bool UrmaWorkspaces::Compatible(const std::string& function, const VarPtr& session, const VarPtr& endpoint) {
  if (!session || !endpoint) return false;
  return session == endpoint || ReuseKey(function, session.get()) == ReuseKey(function, endpoint.get());
}

}  // namespace pypto::ir
