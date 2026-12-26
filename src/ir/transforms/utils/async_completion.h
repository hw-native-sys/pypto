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

#ifndef SRC_IR_TRANSFORMS_UTILS_ASYNC_COMPLETION_H_
#define SRC_IR_TRANSFORMS_UTILS_ASYNC_COMPLETION_H_

#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "src/ir/transforms/utils/var_value_collector.h"

namespace pypto::ir {

/// Trace an event or session to its unique SSA definition within one function.
class AsyncHandleDefinitions {
 public:
  explicit AsyncHandleDefinitions(StmtPtr body) : body_(std::move(body)) {}

  struct Definition {
    ExprPtr identity;  // Identical session constructors can produce distinct mutable sessions.
    ExprPtr value;
  };

  const VarValueCollector& Values() {
    if (!values_) values_.emplace().VisitStmt(body_);
    return *values_;
  }

  Definition Resolve(const ExprPtr& expr) {
    auto var = AsVarLike(expr);
    if (!var) return {expr, expr};
    // Seed the cache before following aliases so loop-carried cycles terminate.
    auto [entry, inserted] = definitions_.try_emplace(var.get());
    auto& definition = entry->second;
    if (!inserted) return definition;
    const auto& values = Values().values;
    auto found = values.find(var.get());
    if (found == values.end() || found->second.size() != 1) return {};
    const auto& rhs = found->second.front();
    definition = AsVarLike(rhs) ? Resolve(rhs) : Definition{var, rhs};
    return definition;
  }

  // Policy and event ownership use the logical identity. Only engine and
  // workspace queries look through a view to its physical constructor.
  Definition PhysicalSession(const ExprPtr& operand) {
    auto session = Resolve(operand);
    auto call = As<Call>(session.value);
    if (IsOp(call, "pld.system.session_view") && !call->args_.empty()) {
      return Resolve(call->args_[0]);
    }
    return session;
  }

  CallPtr SessionBuilder(const ExprPtr& operand) { return As<Call>(PhysicalSession(operand).value); }

  // Diagnostics point through aliases to the constructor, even when two
  // handles have identical contexts. The use site is the diagnostic span.
  std::string DescribeSession(const ExprPtr& operand) {
    const auto session = Resolve(operand);
    auto var = AsVarLike(session.identity);
    std::string description = var ? "'" + var->name_hint_ + "'" : "session";
    if (session.value && session.value->span_.is_valid()) {
      description += " created at " + session.value->span_.to_string();
    }
    return description;
  }

  Definition EventProducer(const ExprPtr& event) {
    auto field = As<TupleGetItemExpr>(Resolve(event).value);
    return field && field->index_ == 1 ? Resolve(field->tuple_) : Definition{};
  }

 private:
  StmtPtr body_;
  std::optional<VarValueCollector> values_;
  std::unordered_map<const Var*, Definition> definitions_;
};

/// Which submissions have their event consumed by `defer_wait_event`, plus whether the
/// body satisfies `AsyncHandleProvenance` at all.
///
/// `provenance_ok == false` means the walk hit a handle defect -- an unconsumed transfer, an
/// event with no traceable producer, a wait naming another submission's session. Those are
/// `AsyncHandleProvenance`'s to report, and the classification is not meaningful once one is
/// present, so a caller must not build further diagnostics on `deferred`.
struct EventTransferClassification {
  std::unordered_set<const Var*> deferred;
  bool provenance_ok = true;
};

// Use the verifier's SSA provenance walk so aliases and nested regions select the same producer in lowering.
EventTransferClassification ClassifyEventTransfers(const StmtPtr& body);

/// As `ClassifyEventTransfers`, but raises on a handle defect.
///
/// The materializer calls this on the original session definitions before any substitution.
/// A verifier must use `ClassifyEventTransfers` instead:
/// raising from one property verifier would hide every diagnostic another one meant to report.
std::unordered_set<const Var*> CollectDeferredEventTransfers(const StmtPtr& body);
}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_ASYNC_COMPLETION_H_
