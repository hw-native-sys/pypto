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

#include "src/ir/transforms/utils/specialize_urma_layouts.h"

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/utils/urma_workspaces.h"

namespace pypto::ir {
namespace {

using Key = std::vector<size_t>;

// A layout records only which windows coincide within a call. The concrete
// HOST domain numbers and the distinction between split and unproven external
// pairs do not affect constructor merging. Zero never proves a match.
struct LayoutKey {
  UrmaDomain Add(const UrmaClasses& classes, const Var* window) {
    const auto it = classes.find(window);
    if (it == classes.end() || !it->second.exact) {
      key.push_back(0);
      return {};
    }
    key.push_back(ids.try_emplace(it->second.exact, ids.size() + 1).first->second);
    return it->second;
  }

  Key key;
  std::unordered_map<size_t, size_t> ids;
};

struct Variant {
  UrmaClasses classes;
  std::vector<std::pair<const Expr*, Variant*>> calls;
  GlobalVarPtr symbol;
  size_t index = 0;
};

struct Plan {
  size_t pending = 0;
  std::unordered_set<const Var*> inputs;
  // Stable addresses for incoming call edges, even when another caller adds
  // a layout. Each distinct projected partition is propagated only once.
  std::map<Key, Variant> variants;
};
using Plans = std::unordered_map<std::string, Plan>;

std::vector<std::string> PlanInputs(const UrmaGraph& graph, Plans& plans) {
  std::vector<std::string> order;
  for (const auto& [name, node] : graph) {
    plans[name].pending = node.pending;
    if (!node.pending) order.push_back(name);
  }
  for (size_t i = 0; i < order.size(); ++i) {
    for (const auto& call : graph.at(order[i]).calls) {
      if (--plans.at(call.callee).pending == 0) order.push_back(call.callee);
    }
  }
  // Cyclic or incomplete bindings stay outside the ordering. Trace only
  // formals feeding at least two independent constructors in one kernel.
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const auto& node = graph.at(*it);
    auto& inputs = plans.at(*it).inputs;
    for (const auto* origin : node.constructors) {
      if (origin) inputs.insert(origin);
    }
    if (inputs.size() < 2) inputs.clear();
    for (const auto& call : node.calls) {
      const auto& needed = plans.at(call.callee).inputs;
      for (const auto& binding : call.bindings) {
        if (binding.actual && needed.count(binding.formal)) inputs.insert(binding.actual);
      }
    }
  }
  return order;
}

void Propagate(const UrmaNode& node, Plan& plan, Plans& plans) {
  if (plan.variants.empty()) plan.variants[{}].classes = node.classes;
  for (auto& [key, caller] : plan.variants) {
    for (const auto& call : node.calls) {
      auto& target = plans.at(call.callee);
      if (target.inputs.empty()) continue;
      LayoutKey layout;
      UrmaClasses classes;
      for (const auto& binding : call.bindings) {
        if (!target.inputs.count(binding.formal)) continue;
        classes.emplace(binding.formal, layout.Add(caller.classes, binding.actual));
      }
      auto [it, inserted] = target.variants.try_emplace(std::move(layout.key));
      if (inserted) it->second.classes = std::move(classes);
      caller.calls.emplace_back(call.expr, &it->second);
    }
  }
}

class Retarget : public IRMutator {
 public:
  FunctionPtr Rewrite(const FunctionPtr& func, const Variant& variant) {
    for (const auto& [site, callee] : variant.calls) {
      targets_.emplace(site, callee->symbol);
    }
    if (variant.symbol->name_ == func->name_) return VisitFunction(func);
    // Remap params through the function visitor so dynamic shapes, attrs and
    // return types follow them. Give local definitions fresh identities too.
    for (const auto& param : func->params_) {
      var_remap_[param.get()] = std::make_shared<Var>(param->name_hint_, param->GetType(), param->span_);
    }
    auto copy = MutableCopy(VisitFunction(func));
    copy->name_ = variant.symbol->name_;
    copy->body_ = DeepClone(copy->body_).cloned_body;
    return copy;
  }

 protected:
  ExprPtr VisitExpr_(const CallPtr& op) override { return RewriteCall(op); }
  ExprPtr VisitExpr_(const SubmitPtr& op) override { return RewriteCall(op); }

 private:
  template <typename T>
  ExprPtr RewriteCall(const std::shared_ptr<const T>& op) {
    auto rewritten = IRMutator::VisitExpr_(op);
    const auto it = targets_.find(op.get());
    if (it == targets_.end() || it->second->name_ == op->op_->name_) return rewritten;
    auto copy = MutableCopy(As<T>(rewritten));
    copy->op_ = it->second;
    return copy;
  }
  std::unordered_map<const Expr*, GlobalVarPtr> targets_;
};

}  // namespace

ProgramPtr SpecializeUrmaLayouts(const ProgramPtr& program, const UrmaGraph& graph) {
  Plans plans;
  const auto order = PlanInputs(graph, plans);
  bool mixed = false;
  for (const auto& name : order) {
    auto& plan = plans.at(name);
    if (plan.inputs.empty()) continue;
    Propagate(graph.at(name), plan, plans);
    if (plan.variants.size() > 1) mixed = true;
  }
  if (!mixed) return program;

  // Emit callees first. Two incoming layouts can differ yet induce the same
  // local constructor partition and the same callees. Share that body. This
  // also avoids cloning a CHIP dispatcher for irrelevant cross-call equality.
  auto result = MutableCopy(program);
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const auto& name = *it;
    std::map<Key, Variant*> bodies;
    size_t suffix = 0;
    for (auto& [key, variant] : plans.at(name).variants) {
      LayoutKey behavior;
      for (const auto* var : graph.at(name).constructors) behavior.Add(variant.classes, var);
      for (const auto& call : variant.calls) behavior.key.push_back(call.second->index);
      auto [entry, inserted] = bodies.try_emplace(std::move(behavior.key), &variant);
      if (!inserted) {
        variant.index = entry->second->index;
        variant.symbol = entry->second->symbol;
        continue;
      }
      variant.index = bodies.size();
      if (variant.index == 1) {
        variant.symbol = program->GetGlobalVar(name);
      } else {
        std::string fresh;
        do {
          fresh = name + "_urma_" + std::to_string(++suffix);
        } while (result->GetFunction(fresh));
        variant.symbol = std::make_shared<GlobalVar>(fresh);
      }
      result->functions_[variant.symbol] = Retarget().Rewrite(program->GetFunction(name), variant);
    }
  }
  return result->functions_.size() == program->functions_.size() ? program : result;
}

}  // namespace pypto::ir
