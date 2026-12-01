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

#ifndef SRC_IR_TRANSFORMS_UTILS_VAR_VALUE_COLLECTOR_H_
#define SRC_IR_TRANSFORMS_UTILS_VAR_VALUE_COLLECTOR_H_

#include <cstddef>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/transform_utils.h"

namespace pypto::ir {

/// Every value each Var can hold in a function body: what an ``AssignStmt``
/// binds it to (several before SSA), an ``IterArg``'s initial value and each
/// value yielded back into it, and each value a loop or ``if`` result variable
/// receives. A Var absent from the map is bound some other way.
class VarValueCollector : public IRVisitor {
 public:
  std::unordered_map<const Var*, std::vector<ExprPtr>> values;

  /// Find the common origin of a selected SSA value on every incoming path.
  /// The classifier returns either a forwarding expression or a terminal origin.
  /// An absent map entry has not been reached yet; Origin{} means unknown or conflicting.
  template <typename Origin, typename Tracks, typename Classify>
  std::unordered_map<const Var*, Origin> CommonOrigins(Tracks tracks, Classify classify) const {
    std::unordered_map<const Var*, Origin> origins;
    std::unordered_map<const Var*, std::vector<const Var*>> users;
    std::vector<const Var*> sources, work;
    auto merge = [&](const Var* var, Origin incoming) {
      auto [it, inserted] = origins.try_emplace(var, incoming);
      if (!inserted) {
        if (it->second == Origin{} || it->second == incoming) return;
        it->second = Origin{};
      }
      work.push_back(var);
    };
    for (const auto& [var, inputs] : values) {
      if (!tracks(var->GetType())) continue;
      for (const auto& input : inputs) {
        auto [source, origin] = classify(input);
        if (source) {
          sources.push_back(source);
          users[source].push_back(var);
        } else {
          merge(var, origin);
        }
      }
    }
    // A value changes at most twice: once on first reaching it, and once if
    // conflicting origins reach it. This also handles loop-carried cycles.
    auto propagate = [&]() {
      while (!work.empty()) {
        auto var = work.back();
        work.pop_back();
        const auto it = users.find(var);
        if (it == users.end()) continue;
        const auto origin = origins.at(var);
        for (const auto* user : it->second) merge(user, origin);
      }
    };
    propagate();
    // Unknown parameters and cycles with no seed must also invalidate downstream joins.
    for (const auto* source : sources) {
      if (!origins.count(source)) merge(source, Origin{});
    }
    propagate();
    return origins;
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (op && op->var_) values[op->var_.get()].push_back(op->value_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    RecordLoop(transform_utils::LoopView(op));
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    RecordLoop(transform_utils::LoopView(op));
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      if (const auto& result = op->return_vars_[i]) {
        auto& incoming = values[result.get()];
        incoming.push_back(op->then_body_->yield_values_[i]);
        incoming.push_back(op->else_body_->yield_values_[i]);
      }
    }
  }

 private:
  void RecordLoop(const transform_utils::LoopView& loop) {
    for (size_t i = 0; i < loop.iter_args_.size(); ++i) {
      const auto& arg = loop.iter_args_[i];
      if (!arg) continue;
      auto& incoming = values[arg.get()];
      incoming.push_back(arg->initValue_);
      incoming.push_back(loop.body_->yield_values_[i]);
      // The exit sees the initializer on zero trips and the backedge otherwise.
      if (const auto& result = loop.return_vars_[i]) values[result.get()].push_back(arg);
    }
  }
};

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_VAR_VALUE_COLLECTOR_H_
