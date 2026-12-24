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
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/dist_tensor_alias_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/op/distributed/async_transfer.h"
#include "src/ir/transforms/utils/async_completion.h"
#include "src/ir/transforms/utils/session_origin.h"
#include "src/ir/transforms/utils/specialize_urma_layouts.h"

namespace pypto::ir {
namespace {

UrmaDomain Lookup(const UrmaClasses& classes, const Var* identity) {
  auto it = classes.find(identity);
  return it == classes.end() ? UrmaDomain{} : it->second;
}

class Partition {
 public:
  size_t Refine(size_t previous, size_t incoming) {
    if (!previous || !incoming) return 0;
    return groups_.try_emplace(std::make_pair(previous, incoming), groups_.size() + 1).first->second;
  }

 private:
  std::map<std::pair<size_t, size_t>, size_t> groups_;
};

// Compare the arguments *within* each call, then intersect the partitions.
// One known mismatch splits even the possible partition and stays split
// through later calls. External uncertainty splits only the exact partition.
// This takes O(N log N) time without enumerating pairs of parameters.
void Intersect(const UrmaClasses& caller, const UrmaCallSite& call, UrmaClasses& classes) {
  const bool first = classes.empty();
  Partition exact;
  Partition possible;
  for (const auto& [formal, actual] : call.bindings) {
    const auto previous = first ? UrmaDomain{1, 1, true} : Lookup(classes, formal);
    const auto incoming = Lookup(caller, actual);
    classes[formal] = {exact.Refine(previous.exact, incoming.exact),
                       possible.Refine(previous.possible, incoming.possible),
                       previous.internal && incoming.internal};
  }
}

class CollectCalls : public dist_tensor_alias::DistParamAliasCollector {
 public:
  CollectCalls(const ProgramPtr& program, const UrmaWorkspaces::Plans& plans, const FunctionPtr& func,
               UrmaGraph* graph)
      : DistParamAliasCollector(program, &plans, plans.count(func->name_) ? &plans.at(func->name_) : nullptr),
        program_(program),
        plans_(plans),
        graph_(graph),
        caller_((*graph)[func->name_]),
        host_(func->level_ == Level::HOST &&
              (func->func_type_ == FunctionType::Orchestration || func->role_ == Role::Orchestrator)),
        definitions_(func->body_) {
    if (!host_ || !plans.count(func->name_)) return;
    const auto& plan = plans.at(func->name_);
    // Repeated uses of one external parameter are aliases. Distinct external
    // parameters can be bound to the same worker domain at submission time.
    for (size_t index : plan.dist_param_indices) {
      const auto& key = plan.param_to_ctx.at(func->params_[index].get());
      caller_.classes[key.get()] = {++domain_, 1, false};
    }
  }

  void Collect(const StmtPtr& body) {
    VisitStmt(body);
    // SessionOrigins caches the origins of all definitions on its first
    // query. Populate even the later window aliases before making that query.
    SessionOrigins origins(&definitions_, [this](const ExprPtr& arg) { return ResolveCtx(arg); });
    for (const auto& ctor : constructors_) {
      if (auto origin = origins.Of(ctor)) caller_.constructors.push_back(origin.get());
    }
    if (!unstable_.empty()) {
      for (auto& call : caller_.calls) {
        for (auto& binding : call.bindings) {
          if (unstable_.count(binding.actual)) binding.actual = nullptr;
        }
      }
    }
  }

 protected:
  void VisitStmt_(const CommDomainScopeStmtPtr& op) override {
    if (host_) {
      const bool urma = std::find(op->engines_.begin(), op->engines_.end(), "urma") != op->engines_.end();
      const size_t group = urma ? ++domain_ : 0;
      for (const auto& slot : op->slots_) {
        if (!slot || !slot->base_) continue;
        auto [it, unique] = caller_.classes.emplace(slot->base_.get(), UrmaDomain{group, group, urma});
        if (!unique) it->second = {};  // Ambiguous allocation ownership.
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
      if (base && Lookup(caller_.classes, base.get()).exact) alias_to_ctx[op->var_.get()] = base;
    }
    if (IsOp(call, "pld.system.make_session") &&
        call->GetKwarg<int>("engine", 0) != static_cast<int>(CommEngine::kRDMA)) {
      constructors_.push_back(call);
    }
    DistParamAliasCollector::VisitStmt_(op);
  }

  void VisitStmt_(const ForStmtPtr& op) override { VisitLoop(op); }
  void VisitStmt_(const WhileStmtPtr& op) override { VisitLoop(op); }

  void VisitExpr_(const CallPtr& op) override {
    if (IsAsyncEventTransfer(op) && op->args_.size() >= 4) {
      const auto builder = As<Call>(definitions_.Resolve(op->args_[3]).value);
      if (IsOp(builder, "pld.system.make_session") &&
          builder->GetKwarg<int>("engine", 0) != static_cast<int>(CommEngine::kRDMA)) {
        if (auto endpoint = ResolveCtx(op->args_[IsAsyncTransferPut(op) ? 0 : 2])) {
          caller_.endpoints.push_back(endpoint.get());
        }
      }
    }
    Record(op.get(), op->op_, op->args_);
    IRVisitor::VisitExpr_(op);
  }
  void VisitExpr_(const SubmitPtr& op) override {
    Record(op.get(), op->op_, op->args_);
    IRVisitor::VisitExpr_(op);
  }

 private:
  template <typename Loop>
  void VisitLoop(const Loop& loop) {
    // The alias collector rejects different backedges, but permits unknown
    // yields. Do not let an unresolved yield justify later-iteration sharing.
    DistParamAliasCollector::VisitStmt_(loop);
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      const auto& arg = loop->iter_args_[i];
      if (!arg || !IsA<DistributedTensorType>(arg->GetType())) continue;
      if (auto seed = ResolveCtx(arg); seed && !ResolveCtx(loop->body_->yield_values_[i])) {
        unstable_.insert(seed.get());
      }
    }
  }

  void Record(const Expr* expr, const OpPtr& op, const std::vector<ExprPtr>& args) {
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
    UrmaCallSite call{expr, global->name_, {}};
    for (size_t i : plan.dist_param_indices) {
      const auto& formal = plan.param_to_ctx.at(callee->params_[i].get());
      call.bindings.push_back({formal.get(), ResolveCtx(args[i]).get()});
    }
    caller_.calls.push_back(std::move(call));
  }

  const ProgramPtr& program_;
  const UrmaWorkspaces::Plans& plans_;
  UrmaGraph* graph_;
  UrmaNode& caller_;
  bool host_;
  size_t domain_ = 1;  // The possible partition reserves 1 for external domains.
  AsyncHandleDefinitions definitions_;
  std::vector<CallPtr> constructors_;
  std::unordered_set<const Var*> unstable_;
};

}  // namespace

UrmaGraph& UrmaWorkspaces::Graph() {
  if (graph_) return *graph_;
  auto& graph = graph_.emplace();
  // Standalone kernels have no L3 bindings. Their window identity checks
  // require neither a whole-program alias walk nor layout specialization.
  if (std::none_of(program_->functions_.begin(), program_->functions_.end(),
                   [](const auto& entry) { return entry.second && entry.second->level_ == Level::HOST; })) {
    return graph;
  }
  try {
    for (const auto& [gv, func] : program_->functions_) {
      if (!func || !func->body_) continue;
      CollectCalls collector(program_, plans_, func, &graph);
      collector.Collect(func->body_);
    }
  } catch (const pypto::ValueError&) {
    // The owning pass diagnoses unsupported alias joins. Never use a partial graph.
    graph.clear();
  }
  return graph;
}

ProgramPtr UrmaWorkspaces::Specialize() {
  auto specialized = SpecializeUrmaLayouts(program_, Graph());
  if (specialized != program_) {
    // The caller refreshes the plans for cloned parameters before querying us.
    graph_.reset();
    resolved_ = false;
    program_ = specialized;
  }
  return specialized;
}

const UrmaGraph& UrmaWorkspaces::Resolve() {
  auto& graph = Graph();
  if (resolved_) return graph;
  std::vector<UrmaNode*> ready;
  for (auto& [name, node] : graph) {
    if (!node.pending) ready.push_back(&node);
  }
  while (!ready.empty()) {
    const auto* caller = ready.back();
    ready.pop_back();
    for (const auto& call : caller->calls) {
      auto& callee = graph.at(call.callee);
      Intersect(caller->classes, call, callee.classes);
      if (--callee.pending == 0) ready.push_back(&callee);
    }
  }
  // A missing argument or cycle leaves the class incomplete.
  for (auto& [name, node] : graph) {
    if (node.pending) node.classes.clear();
  }
  resolved_ = true;
  return graph;
}

UrmaDomain UrmaWorkspaces::DomainOf(const std::string& function, const Var* window) {
  const auto& graph = Resolve();
  auto it = graph.find(function);
  return it == graph.end() ? UrmaDomain{} : Lookup(it->second.classes, window);
}

size_t UrmaWorkspaces::ClassOf(const std::string& function, const Var* window) {
  return DomainOf(function, window).exact;
}

bool UrmaWorkspaces::IsInternal(const std::string& function, const Var* window) {
  return DomainOf(function, window).internal;
}

UrmaRelation UrmaWorkspaces::Compare(const std::string& function, const Var* session, const Var* endpoint) {
  if (!session || !endpoint) return UrmaRelation::Unresolved;
  if (session == endpoint) return UrmaRelation::Same;
  const auto a = DomainOf(function, session);
  const auto b = DomainOf(function, endpoint);
  if (!a.exact || !b.exact) return UrmaRelation::Unresolved;
  if (a.exact == b.exact) return UrmaRelation::Same;
  return a.possible == b.possible ? UrmaRelation::External : UrmaRelation::Different;
}

void UrmaWorkspaces::WarnExternalBindings() {
  const auto& graph = Resolve();
  // Emit once per ambiguous group during materialization. Both the verifier
  // and the context pass can then apply the rule silently, even on replay.
  if (graph.empty()) return;
  for (const auto& [gv, func] : program_->functions_) {
    if (!func) continue;
    const auto& name = func->name_;
    auto entry = graph.find(name);
    if (entry == graph.end() || entry->second.constructors.empty()) continue;
    const auto& node = entry->second;
    std::unordered_map<size_t, const Var*> first;
    auto inspect = [&](const Var* window) {
      const auto domain = Lookup(node.classes, window);
      if (!domain.possible || domain.internal) return;
      auto [it, inserted] = first.emplace(domain.possible, window);
      if (inserted || !it->second || Lookup(node.classes, it->second).exact == domain.exact) return;
      LOG_WARN << "MaterializeAsyncSessions: cannot determine whether external L3 windows '"
               << it->second->name_hint_ << "' and '" << window->name_hint_ << "' in '" << name
               << "' share a URMA domain. For each InCore invocation use one make_session per "
                  "external domain on each AIV. Check the bindings at worker.submit.";
      it->second = nullptr;
    };
    for (auto* window : node.constructors) inspect(window);
    for (auto* window : node.endpoints) inspect(window);
  }
}

}  // namespace pypto::ir
