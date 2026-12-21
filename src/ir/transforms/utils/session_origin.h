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

#ifndef SRC_IR_TRANSFORMS_UTILS_SESSION_ORIGIN_H_
#define SRC_IR_TRANSFORMS_UTILS_SESSION_ORIGIN_H_

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/utils/dist_tensor_alias_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/async_completion.h"

namespace pypto::ir {

/// Index of the session operand a *submission* mutates, or nothing.
///
/// Resolved from the operator registry's `set_mutable_session_arg` declaration -- the IR's own
/// statement that an operand is "opaque queue state shared by submissions on the issuing core",
/// which is exactly the operand a session pass must materialize, key on and bind completions to.
/// Reading it keeps every stage agreeing on what a session operand is, and covers an op that
/// gains one later without an edit here.
/// Configuration writes also mutate the session but never issue a transfer.
/// Returns nothing for a function call (`LookupOpEntry` rejects a `GlobalVar` on kind, before
/// consulting the name), for an op declaring no such operand -- including the completion ops,
/// which reference a session without mutating it -- and for malformed IR whose arity does not
/// reach the declared index.
///
/// `MaterializeAsyncSessions` and `AsyncSessionsChecker` share this one definition on purpose:
/// their comments claim they cannot disagree about which operand is the session, and three
/// separate copies had already drifted over where the arity bound lives.
[[nodiscard]] inline std::optional<size_t> SubmissionSessionIndex(const OpPtr& op, size_t arg_count) {
  const auto* entry = LookupOpEntry(op);
  // A setter mutates the same handle as a transfer but never produces an event.
  if (entry == nullptr || IsOp(op, "pld.system.set_session_config")) return std::nullopt;
  const auto index = entry->GetMutableSessionArg();
  if (!index || *index >= arg_count) return std::nullopt;
  return index;
}

/**
 * @brief Resolve an ``AsyncSession`` or ``CommCtx`` value to the window it came from.
 *
 * A session is built from a communication context, and a context is produced by
 * ``pld.system.get_comm_ctx(w)`` for some distributed tensor ``w``. This walks a session or
 * context value back to that ``w`` — through ``make_session``, through context aliases, and
 * through the ``if``-joins and loop carries ``VarValueCollector::CommonOrigins`` models.
 *
 * **The identity is the caller's.** ``resolve_window`` maps a distributed-tensor expression to
 * whatever the caller uses to name the window behind it: ``MaterializeAsyncSessions`` uses the
 * window parameter's own ``Var``, so two sessions built from two separate ``get_comm_ctx(w)``
 * queries on one window compare equal; ``MaterializeDistTensorCtx`` uses the ``CommCtx`` ``Var``
 * it is about to materialize. Both reach this one walk instead of each keeping its own.
 *
 * **Null means "not determined", never "no window".** It covers both an origin this walk cannot
 * see and an *ambiguous* one — two different windows reaching the value on different paths.
 *
 * What a caller does with null depends on what it is about to decide, and the two callers
 * deliberately differ:
 *
 * - `MaterializeAsyncSessions` and `AsyncSessionsChecker` **decline**: do not merge, do not
 *   report a mismatch. Merging on an undetermined origin would join two sessions that are not
 *   interchangeable, and reporting one would reject a legal program. Under-merging is always
 *   correct, so silence is the safe answer for both.
 * - `MaterializeDistTensorCtx` **rejects** (`CHECK_SPAN` at the `pld.tile.{get,put}_async`
 *   context-identity boundary). It is about to replace the window operand with an explicit
 *   CommCtx SSA value, so it must *prove* the session and the remote endpoint share a
 *   parameter; an unproven pair there would be miscompiled rather than merely left alone.
 *   `tests/ut/ir/parser/test_put_async_op.py::test_session_context_through_loop_and_branch`
 *   pins that a loop-carried ambiguous window is refused with a user-facing diagnostic.
 *
 * So null is "I could not prove it", and each caller supplies the consequence that its own
 * decision warrants. A new caller must choose one explicitly rather than assume silence.
 */
class SessionOrigins {
 public:
  /// Maps a DistributedTensor expression (parameter, alias, view, writeback, tuple element,
  /// callee return) to the caller's identity for its originating window, or null.
  using WindowResolver = std::function<VarPtr(const ExprPtr&)>;

  /// `definitions` must outlive this object and index the same function body.
  SessionOrigins(AsyncHandleDefinitions* definitions, WindowResolver resolve_window)
      : definitions_(definitions), resolve_window_(std::move(resolve_window)) {}

  /// The window identity behind `session_or_ctx`, or null when it is not determined.
  [[nodiscard]] VarPtr Of(const ExprPtr& session_or_ctx) {
    const auto [var, window] = Source(session_or_ctx);
    // An inline `make_session(get_comm_ctx(w))` resolves without any dataflow at all.
    if (var == nullptr) return window;
    if (!origins_) {
      // Built once per function and only when a Var-shaped operand is actually seen: the walk
      // is O(N) over the body, and a body with no session worth resolving should not pay it.
      origins_ = definitions_->Values().CommonOrigins<VarPtr>(
          [](const TypePtr& type) { return IsA<AsyncSessionType>(type) || IsA<CommCtxType>(type); },
          [this](const ExprPtr& expr) { return Source(expr); });
    }
    auto it = origins_->find(var);
    return it == origins_->end() ? nullptr : it->second;
  }

 private:
  /// Classify one value for `CommonOrigins`: either a Var to keep following, or a terminal
  /// window identity. Exactly one of the two is set.
  [[nodiscard]] std::pair<const Var*, VarPtr> Source(const ExprPtr& expr) const {
    auto call = As<Call>(expr);
    // A session forwards to its context operand; anything else is already a context value.
    const auto& ctx =
        IsOp(call, "pld.system.make_session") && !call->args_.empty() ? call->args_.front() : expr;
    auto query = As<Call>(ctx);
    if (IsOp(query, "pld.system.get_comm_ctx") && !query->args_.empty()) {
      return {nullptr, resolve_window_(query->args_.front())};
    }
    return {AsVarLike(ctx).get(), nullptr};
  }

  AsyncHandleDefinitions* definitions_;
  WindowResolver resolve_window_;
  std::optional<std::unordered_map<const Var*, VarPtr>> origins_;
};

/// Window identities for one program: every distributed parameter maps to itself.
///
/// `FunctionCtxPlan`'s identity value is the caller's to choose (see
/// dist_tensor_alias_utils.h). `MaterializeDistTensorCtx` fills it with the `CommCtx` `Var` it
/// synthesizes, because that is what it is about to thread through signatures. Here the window
/// parameter *is* the identity, and that is the whole point of the key: two sessions built from
/// two separate `pld.system.get_comm_ctx(w)` queries on one window are interchangeable, and
/// keying on the context values would see two unrelated `Var`s and keep both sessions.
///
/// A window produced by an allocation rather than taken as a parameter is deliberately not
/// seeded: `MaterializeCommDomainScopes` does that for its own analysis, and an unseeded window
/// simply resolves to null here, which declines the merge. Under-merging is always correct.
///
/// The plan is consumed only *before* `MaterializeDistTensorCtx` appends the CommCtx argument
/// suffix, so a `Submit`'s `args_` is still a plain prefix of its callee's `params_` and the
/// param-indexed lookup in `DistParamAliasCollector` is exact. Moving this analysis after that
/// pass requires re-checking that indexing against `.claude/rules/pass-submit-awareness.md`
/// rule 5, which only holds while the gap or the suffix is empty.
[[nodiscard]] inline std::unordered_map<std::string, dist_tensor_alias::FunctionCtxPlan>
BuildWindowIdentityPlans(const ProgramPtr& program) {
  std::unordered_map<std::string, dist_tensor_alias::FunctionCtxPlan> plans;
  // Share one memoized lineage analysis across every callee query.
  return_lineage::ScopedTraceCache lineage_cache;
  for (const auto& [gv, func] : program->functions_) {
    // SIMT helpers borrow only the rank-local GM pointer and cannot query a context.
    if (!func || func->func_type_ == FunctionType::SIMT) continue;
    // Assigned, not accumulated into: `plans` is keyed by name, and two GlobalVars whose
    // functions share a name_ would otherwise append to one entry's dist_param_indices twice.
    dist_tensor_alias::FunctionCtxPlan plan;
    // The lineage walk, not ExplicitReturnedParamIndices, even though both callers run after
    // NormalizeReturnOrder. return_lineage_utils.h reserves the lineage form for "the property
    // verifier, which must re-derive independently to have anything to check" -- and this helper
    // is shared with the AsyncSessionsMaterialized verifier, which may be asked to verify a
    // program at any point and so must not assume ReturnParamsExplicit holds. Declaring that
    // property required here would push the assumption onto the verifier's callers instead of
    // removing it. The lineage result is a conservative superset of the structural one, so the
    // pass loses nothing: a wider plan can only fail to resolve an origin, never invent one.
    plan.returned_param_indices = return_lineage::ReturnedParamIndices(func, program);
    plan.IndexTupleResult(func, program);
    for (size_t i = 0; i < func->params_.size(); ++i) {
      const auto& param = func->params_[i];
      if (!As<DistributedTensorType>(param->GetType())) continue;
      plan.dist_param_indices.push_back(i);
      plan.param_to_ctx[param.get()] = param;
    }
    plans[func->name_] = std::move(plan);
  }
  return plans;
}

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_SESSION_ORIGIN_H_
