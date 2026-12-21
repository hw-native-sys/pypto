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

#include <algorithm>
#include <any>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/dist_tensor_alias_utils.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/ir/op/distributed/async_transfer.h"
#include "src/ir/transforms/utils/async_completion.h"
#include "src/ir/transforms/utils/session_origin.h"
#include "src/ir/transforms/utils/urma_workspaces.h"

namespace pypto {
namespace ir {
namespace {

// Session-operand position for the completion ops, which take the session as an optional second
// positional argument (args[1]), when the session is specified; see
// async_session.cpp's CheckCompletionOperands. These are listed by name because they *reference*
// a session without mutating it, so the registry's mutable-session declaration does not cover
// them -- a submission's operand is found through that declaration instead, in SessionOperand.
struct SessionConsumer {
  const char* op_name;
  size_t session_arg_index;
};

constexpr SessionConsumer kCompletionConsumers[] = {
    {"pld.system.wait_event", 1},
    {"pld.system.defer_wait_event", 1},
};

/// Index of `op`'s session operand, whether it is a submission or a completion.
///
/// A submission is resolved through `set_mutable_session_arg`, the same registry declaration
/// MaterializeAsyncSessions keys on, so the pass and this verifier cannot disagree about which
/// operand is the session.
[[nodiscard]] std::optional<size_t> SessionOperand(const CallPtr& op) {
  if (auto index = SubmissionSessionIndex(op->op_, op->args_.size())) return index;
  for (const auto& consumer : kCompletionConsumers) {
    if (IsOp(op, consumer.op_name) && consumer.session_arg_index < op->args_.size()) {
      return consumer.session_arg_index;
    }
  }
  return std::nullopt;
}

/// Checks the four things `MaterializeAsyncSessions` guarantees about async sessions:
///
///  1. every session-typed operand of an event-returning transfer or event completion op
///     resolves to a `pld.system.make_session` result defined earlier in the same function,
///     directly or through a chain of `Var`-to-`Var` aliases;
///  2. every event-returning submission carries a completion mode, and it agrees with the consumer of
///     that submission's event;
///  3. a wait on an async transfer names the session that transfer was submitted on;
///  4. a transfer's remote endpoint and its session resolve to the same distributed tensor.
///
/// (2) and (3) only become true once the pass has run, which is why
/// `AsyncSessionsMaterialized` is **not** in `GetDefaultVerifyProperties()`: an explicit
/// pre-lowering `run_verifier()` must keep accepting the authored one-operand
/// `pld.system.wait_event(e)`, which is precisely the form the pass completes. The property
/// stays in `GetVerifiedProperties()`, so the pipeline checks it where the pass declares it
/// produced, and nowhere earlier.
///
/// The event/consumer classification reuses the walk the pass stamps from, so pass and verifier
/// cannot disagree about which consumer owns an event. It is reached through
/// `ClassifyEventTransfers` rather than `CollectDeferredEventTransfers` because the latter
/// *raises* on a handle defect: convenient for the pass, which runs once `AsyncHandleProvenance`
/// has been verified, but wrong here — one property verifier that throws would suppress every
/// diagnostic the others meant to report.
/// Deeper checks — lane duplication across ScopeStmt boundaries — are deferred (see
/// materialize_async_sessions_pass.cpp's file comment for the same staged-scope reasoning).
///
/// `known_sessions_` and `submitting_sessions_` only grow as the function body is visited in
/// textual order, so a session built after a consumer that needs it is correctly rejected
/// rather than silently accepted, and a wait reached before its submission is simply not
/// checked here; neither tries to prove dominance across branches (UseAfterDef already checks
/// general def-before-use independently of this property).
class AsyncSessionsChecker : public IRVisitor {
 public:
  /// `aliases` must outlive this object and have already walked `body`.
  AsyncSessionsChecker(std::vector<Diagnostic>& diagnostics, const std::string& func_name,
                       const StmtPtr& body, const dist_tensor_alias::DistParamAliasCollector& aliases,
                       bool windows_resolved, UrmaWorkspaces* workspaces)
      : windows_resolved_(windows_resolved),
        workspaces_(workspaces),
        diagnostics_(diagnostics),
        func_name_(func_name),
        definitions_(body),
        transfers_(ClassifyEventTransfers(body)),
        aliases_(&aliases),
        origins_(&definitions_, [&aliases](const ExprPtr& arg) { return aliases.ResolveCtx(arg); }) {}

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (op->var_ && DefinesKnownSession(op->value_)) known_sessions_.insert(op->var_.get());
    // A submission's completion mode is keyed on the Var its tuple result binds, so the call
    // has to be visited knowing which definition is being evaluated -- one shared Call node can
    // be reached from several SSA definitions whose consumers differ. Mirrors the pass.
    auto saved = std::exchange(current_lhs_, op->var_.get());
    IRVisitor::VisitStmt_(op);
    current_lhs_ = saved;
  }

  void VisitExpr_(const CallPtr& op) override {
    CheckSessionOperand(op);
    CheckSubmission(op);
    CheckRemoteEndpointMatchesSession(op);
    CheckWaitNamesItsSession(op);
    IRVisitor::VisitExpr_(op);
  }

 private:
  /// A verifier runs on IR that may be malformed in ways other checks have not reached yet, so
  /// the operator name is read defensively even though every caller reached here through IsOp.
  void Report(const CallPtr& op, const std::string& message) {
    const std::string op_name = op->op_ ? op->op_->name_ : std::string("<null op>");
    diagnostics_.emplace_back(DiagnosticSeverity::Error, "AsyncSessionsMaterialized", 0,
                              "'" + op_name + "' in function '" + func_name_ + "' " + message, op->span_);
  }

  /// Name an operand for a diagnostic, so a body with several sessions says which one.
  [[nodiscard]] static std::string Describe(const ExprPtr& expr) {
    if (auto var = AsVarLike(expr)) return "'" + var->name_hint_ + "'";
    return "a value with no name";
  }

  /// Every session operand names a construction this function has already made.
  void CheckSessionOperand(const CallPtr& op) {
    const auto index = SessionOperand(op);
    if (!index || op->args_.size() <= *index) return;
    const auto& session_arg = op->args_[*index];
    if (!session_arg) return;  // optional session omitted on an event consumer
    auto var = AsVarLike(session_arg);
    if (!var || known_sessions_.count(var.get()) == 0) {
      Report(op, "takes a session operand " + Describe(session_arg) +
                     " that does not resolve to a pld.system.make_session result defined earlier "
                     "in this function");
    }
  }

  /// Record which session this submission runs on, and check the completion mode it carries.
  ///
  /// A submission is recognised through `set_mutable_session_arg`, the same registry
  /// declaration the pass keys on, so an op added later is covered without editing this file.
  void CheckSubmission(const CallPtr& op) {
    const auto index = SubmissionSessionIndex(op->op_, op->args_.size());
    if (!index) return;

    if (current_lhs_ != nullptr) submitting_sessions_[current_lhs_] = op->args_[*index];

    // The mode has to agree with the event's consumer, and "which consumer" is only
    // well-defined while AsyncHandleProvenance holds. When it does not, that property reports
    // the defect; repeating it here as a completion-mode complaint would bury the real cause.
    if (!transfers_.provenance_ok) return;

    auto attr = std::find_if(op->attrs_.begin(), op->attrs_.end(), [](const auto& entry) {
      return entry.first == kAttrAsyncTransferCompletionMode;
    });
    if (attr == op->attrs_.end()) {
      Report(op,
             "carries no completion mode; the backend emitter dispatches the native PTOAS and "
             "Simpler adapter routes on it, so MaterializeAsyncSessions must have stamped it");
      return;
    }
    const auto* mode = std::any_cast<std::string>(&attr->second);
    if (mode == nullptr) {
      Report(op, std::string("carries a completion mode of type '") + attr->second.type().name() +
                     "' rather than a string");
      return;
    }
    // A NoCqe submission publishes no completion and is written as a bare expression, so it
    // has no Var to bind and no consumer -- a null `current_lhs_` classifies as "wait", the
    // same lookup the pass uses, which is what keeps that case valid rather than flagged.
    const std::string expected =
        transfers_.deferred.count(current_lhs_) != 0 ? kCompletionModeDefer : kCompletionModeWait;
    if (*mode != expected) {
      Report(op, "is stamped completion mode '" + *mode + "' but its event is consumed by a '" + expected +
                     "' completion");
    }
  }

  /// A URMA transfer's remote endpoint and its session must come from the same window.
  ///
  /// GET reads its remote *source* (arg 2); PUT writes its remote *destination* (arg 0). Either
  /// is addressed through the window's communication domain, so a session built from another
  /// window would describe the wrong peers. Views, writebacks, tuple elements and callee
  /// returns all resolve through the same alias walk, so `pl.tensor.view(w, ...)` agrees with
  /// `w`.
  ///
  /// This is the guard on the reuse key `MaterializeAsyncSessions` now uses. The pass merges
  /// exactly when two sessions resolve to one window, so a merge cannot create a mismatch --
  /// and if it ever did, this reports it immediately, in window terms, instead of surfacing two
  /// passes later as a context-identity failure inside `MaterializeDistTensorCtx`.
  ///
  /// Weaker than that later check by design: an origin this walk cannot determine is skipped
  /// rather than rejected, the same "decline, never assert" rule the key follows.
  void CheckRemoteEndpointMatchesSession(const CallPtr& op) {
    if (!windows_resolved_) return;  // the alias walk bailed; see Verify
    const bool is_put = IsAsyncTransferPut(op);
    if (!is_put && !IsAsyncTransferGet(op)) return;
    // Guard against malformed IR even though the registered ops require four operands.
    if (op->args_.size() < 4) return;
    auto endpoint = aliases_->ResolveCtx(op->args_[is_put ? 0 : 2]);
    if (!endpoint) return;
    // The session operand comes from the registry, not a literal index, so a positional operand
    // added to these ops later cannot silently point this check at the wrong argument. The
    // endpoint index above has no such declaration today and is derived from the direction.
    const auto session_index = SessionOperand(op);
    if (!session_index || op->args_.size() <= *session_index) return;
    auto session = origins_.Of(op->args_[*session_index]);
    if (!session) return;
    if (endpoint.get() != session.get()) {
      // RDMA may use distinct registered windows in one domain. The submission
      // helper checks the actual endpoint contexts against the session domain.
      const auto builder = As<Call>(definitions_.Resolve(op->args_[*session_index]).value);
      if (IsOp(builder, "pld.system.make_session") &&
          builder->GetKwarg<int>("engine", 0) == static_cast<int>(CommEngine::kRDMA)) {
        return;
      }
      Report(op, std::string(is_put ? "writes a remote destination " : "reads a remote source ") +
                     Describe(op->args_[is_put ? 0 : 2]) + ", which belongs to distributed tensor " +
                     Describe(endpoint) + ", but its session was built from " + Describe(session) + " (" +
                     definitions_.DescribeSession(op->args_[*session_index]) + ")" +
                     workspaces_->DescribeMismatch(func_name_, session, endpoint));
    }
  }

  /// A wait on an async transfer must name the session that transfer was submitted on.
  ///
  /// The two halves of this check have different jobs, and only the first is new:
  ///
  ///  - **Missing binding.** The authored form is one-operand, and the pass supplies the
  ///    session by resolving the event to its producer. `AsyncHandleProvenance` deliberately
  ///    accepts the one-operand form -- it is legal input -- so after the pass this is the
  ///    only check that a wait was actually completed.
  ///  - **Wrong session.** `AsyncHandleProvenance` already rejects a two-operand wait naming
  ///    a session other than its submission's ("requires the same session that submitted the
  ///    transfer", type_check_pass.cpp), and it runs before this pass deduplicates, which is
  ///    where that distinction has to be made: merging first would rewrite a wrong session
  ///    onto the right one whenever the two share a reuse key. Repeating the comparison here
  ///    therefore catches a *pass* defect, not an authored one -- a binding that named a
  ///    session the submission does not use.
  ///
  void CheckWaitNamesItsSession(const CallPtr& op) {
    if (!IsOp(op, "pld.system.wait_event") || op->args_.empty()) return;
    auto submission = AsVarLike(definitions_.EventProducer(op->args_[0]).identity);
    if (!submission) return;
    auto submitted_on = submitting_sessions_.find(submission.get());
    if (submitted_on == submitting_sessions_.end()) return;

    if (op->args_.size() < 2 || !op->args_[1]) {
      // Gated: this one blames the pass for not binding an operand. On a body whose handle
      // provenance is already broken the pass would have thrown rather than bound anything, so
      // reporting it here would blame this pass for a defect AsyncHandleProvenance owns.
      if (transfers_.provenance_ok) {
        Report(op,
               "waits on an async transfer without naming the session it was submitted on; "
               "MaterializeAsyncSessions binds that operand");
      }
      return;
    }

    // Ungated, unlike the arm above. It is self-guarding -- it fires only once the event has
    // resolved to a submission this walk recorded -- and it is the one thing that would catch
    // a *merge* that bound the wrong session. AsyncHandleProvenance makes the same comparison
    // on the authored program, but it is verified where MaterializeCommDomainScopes produces
    // it and is not re-checked after this pass, so gating this on provenance_ok would switch
    // it off for exactly the pass defect it exists to catch. A duplicate report on an authored
    // mistake is the acceptable cost.
    // Alias-resolved, not raw Var identity. `session; first = session; second = first` is a
    // legal spelling that AsyncHandleProvenance accepts -- it compares
    // `definitions_.Resolve(...).identity` -- and inlining a helper that returns make_session
    // splices exactly that chain. Comparing the operands themselves would reject it and kill a
    // valid compile, while being no stricter about the case that matters.
    const auto named = definitions_.Resolve(op->args_[1]).identity;
    const auto expected = definitions_.Resolve(submitted_on->second).identity;
    if (!named || !expected || named.get() != expected.get()) {
      Report(op, "names session " + Describe(op->args_[1]) + " but its transfer was submitted on " +
                     Describe(submitted_on->second));
    }
  }

  /// True when `value` yields a session this function has already constructed: either the
  /// `make_session` call itself, or a `Var` naming one already recorded.
  ///
  /// The alias arm matters beyond hand-written `alias = session`: inlining a helper that returns
  /// `make_session` splices exactly that shape, and every other consumer of a session operand
  /// (`AsyncHandleDefinitions::Resolve`, `MaterializeDistTensorCtx`'s session-ctx lookup, PTO
  /// codegen) already follows such aliases. Without it this verifier would be the only layer
  /// rejecting a kernel the rest of the pipeline compiles.
  [[nodiscard]] bool DefinesKnownSession(const ExprPtr& value) const {
    if (auto call = As<Call>(value); call && IsOp(call, "pld.system.make_session")) {
      return true;
    }
    auto alias = AsVarLike(value);
    return alias && known_sessions_.count(alias.get()) != 0;
  }

  /// False when DistParamAliasCollector raised on this body, so no window identity is known.
  bool windows_resolved_;
  UrmaWorkspaces* workspaces_;
  std::vector<Diagnostic>& diagnostics_;
  const std::string& func_name_;
  AsyncHandleDefinitions definitions_;
  EventTransferClassification transfers_;
  std::unordered_set<const Var*> known_sessions_;
  std::unordered_map<const Var*, ExprPtr> submitting_sessions_;
  const dist_tensor_alias::DistParamAliasCollector* aliases_;
  SessionOrigins origins_;
  const Var* current_lhs_ = nullptr;
};

class AsyncSessionsMaterializedPropertyVerifier : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "AsyncSessionsMaterialized"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    // Window identities are program-wide (a callee's return lineage reaches its caller's
    // windows), so the plans are built once and shared with the per-function alias walks. The
    // return-lineage cache that keeps that linear is scoped inside BuildWindowIdentityPlans.
    //
    // Unlike the pass, this verifier does not get to declare NoNestedCalls. The alias walk's
    // per-expression recursion is bounded by nesting depth, which that property pins to one;
    // run standalone on un-flattened IR it is merely deeper, not unbounded.
    const auto plans = BuildWindowIdentityPlans(program);
    UrmaWorkspaces workspaces(program, plans);
    for (const auto& [gv, func] : program->functions_) {
      if (!func || !func->body_) continue;
      auto plan = plans.find(func->name_);
      dist_tensor_alias::DistParamAliasCollector aliases(program, &plans,
                                                         plan == plans.end() ? nullptr : &plan->second);
      // DistParamAliasCollector raises pypto::ValueError on an unsupported window shape -- an
      // `if` whose arms yield different distributed tensors, or a loop carry rebound to another
      // one (GitHub issue #2027). Those are real user errors, but they belong to whoever walks
      // windows, not to this property: PropertyVerifierRegistry does not catch, so letting the
      // throw escape would discard every diagnostic the other verifiers in the same run meant
      // to report. That is the same reasoning that routes the handle walk through the
      // non-throwing ClassifyEventTransfers. The program is still rejected -- the pass runs this
      // walk too, and MaterializeDistTensorCtx checks the same shapes -- so skipping the
      // window-dependent checks for this function loses no coverage.
      bool windows_resolved = true;
      try {
        aliases.VisitStmt(func->body_);
      } catch (const pypto::ValueError&) {
        windows_resolved = false;
      }
      AsyncSessionsChecker checker(diagnostics, func->name_, func->body_, aliases, windows_resolved,
                                   &workspaces);
      checker.VisitStmt(func->body_);
    }
  }
};

}  // namespace

PropertyVerifierPtr CreateAsyncSessionsMaterializedPropertyVerifier() {
  return std::make_shared<AsyncSessionsMaterializedPropertyVerifier>();
}

}  // namespace ir
}  // namespace pypto
