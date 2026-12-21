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

/**
 * @file materialize_async_sessions_pass.cpp
 * @brief Collapse redundant ``pld.system.make_session`` calls so one physical
 *        URMA session serves every submission that reuses the same engine and
 *        communication context.
 *
 * A session is keyed by ``(engine, originating window)`` only — peer, direction,
 * address and size are not part of it, since a session is peer-independent and reused
 * across every submission issued on it. Two ``make_session`` calls with
 * equal keys are reuse candidates: this pass keeps the first (the "anchor")
 * and redirects every use of a later, dominated duplicate's result onto it,
 * dropping the duplicate call where it can (inside a ``SeqStmts``).
 *
 * ## Scope of this first cut
 *
 * This pass performs **redundant-call elimination only** — it never moves a
 * ``make_session`` call's textual position. In particular, a call written
 * inside a loop body is *not* hoisted above the loop even when its key is
 * loop-invariant. Hoisting is permitted in principle, but a follow-up pass would
 * first have to show the construction executes on every path that reaches the
 * loop and that nothing in the body invalidates the key. A duplicate is
 * eliminated only when an
 * anchor is found in the *exact* same straight-line region, or in a strictly
 * enclosing straight-line/branch/loop position that executes unconditionally
 * before it. Declining to merge is always correct — a kept duplicate just
 * means "two sessions where one would do" (RFC: "two sessions is correct,
 * just less optimal"). The converse does not hold unconditionally: a session
 * carries mutable state, so merging is behaviour-preserving only where that
 * state is not observable. See the submission-control carve-out below.
 *
 * ## Where an anchor's visibility ends: the ScopeStmt boundary
 *
 * ``make_session`` is registered ``set_no_duplicate()``: the pass must never
 * *clone* a construction into another lane's code. A ``ScopeStmt`` (InCore,
 * Cluster, RegScope, Graph, Hierarchy, Spmd, SplitAiv, Runtime, CommDomain)
 * can represent a region dispatched on a different physical lane than its
 * surroundings — confirmed for ``SplitAivScopeStmt`` (task-parallel dual-AIV
 * dispatch; erased by ``ExpandMixedKernel`` before this pass runs, so in
 * practice never seen here, but the risk is real for whichever scopes *do*
 * survive this far). This pass does not maintain a closed list of which
 * ``ScopeStmt`` kinds still carry that risk where it runs — treating
 * every one as an opaque reset (no anchor crosses in or out) is the one choice
 * that cannot over-merge regardless of which kinds are actually still alive
 * here. A ``SimtLaunchStmt`` is a different node and needs no such handling: it
 * launches a *separate* ``Function``, and this pass already never merges across
 * functions. A ``SimtScopeStmt`` is *not* a ``ScopeStmt``: it derives from
 * ``Stmt`` directly (``ir/stmt.h``) and is deliberately absent from
 * ``KindTrait<ScopeStmt>`` (``ir/kind_traits.h``), so ``As<ScopeStmt>`` does not
 * match it — see ``.claude/rules/ir-kind-traits.md``. It still carries the same
 * different-lane risk, so it gets its own reset override beside the nine
 * ``ScopeStmt`` kinds rather than inheriting one through them.
 *
 * ## Call vs Submit
 *
 * "A submission" and "a session operand" are Call-only *by construction*, and
 * the gate is the registry rather than the parser: a ``Submit``'s ``op_`` is
 * always a ``GlobalVar``, which ``LookupOpEntry`` rejects on kind, so
 * ``SubmissionSessionIndex`` returns nothing for one. Every analysis below funnels
 * through that lookup or through ``IsOp(CallPtr, ...)``, which is null-false for
 * a non-``Call``. (``pl.submit``'s first argument must also be ``self.<method>``,
 * so these module-level ``Op`` references cannot be a target in the first place
 * — true, but not the property this code leans on.)
 *
 * ``SessionMergeAnalysis`` does route ``Submit`` as well, deliberately: it
 * is the one place where silently skipping a call-like node would *widen* a
 * merge rather than decline one, so it is defensive there and nowhere else.
 * See ``pass-submit-awareness.md``.
 *
 * ## The two stages
 *
 * The pass owns the whole session lifetime, in this order:
 *
 *  1. Classify completion on the original definitions, then let ``SessionMaterializer``
 *     merge equal-keyed constructions. The classification is keyed by transfer result.
 *  2. ``SessionConsumerBinder`` stamps each submission's completion mode and gives an
 *     event-only ``wait_event`` the session its transfer was issued on. It runs last so a
 *     binding names the session that survived stage 1, never one just dropped.
 *
 * Naming an inline ``make_session`` operand is *not* one of those steps. A session is
 * mutable state shared by reference, so an operand that is not a ``Var`` cannot be referred
 * to by a later completion — but ``FlattenCallExpr`` already binds every nested call to a
 * temporary, and this pass declares ``NoNestedCalls`` required rather than re-rolling that
 * extraction. Argument extraction has one owner; the pipeline proves the property holds
 * here instead of this pass assuming it. A standalone caller that starts from nested DSL
 * text runs ``flatten_call_expr()`` first, exactly as the pipeline does.
 *
 * ``MaterializeDistTensorCtx`` keeps the check that a submission's session and its remote
 * window come from the same ``DistributedTensor`` parameter. That check needs the
 * *materialized* ctx plan — the ``CommCtx`` ``Var``s that pass synthesizes — which is why it
 * stays there. This pass builds its own plan, in which a window parameter is its own
 * identity, and the two share only the walk between them.
 *
 * ## What a candidate is keyed by
 *
 * ``(engine, originating window)``. Not the context *value*: ``FlattenCallExpr`` mints a fresh
 * temporary per extracted call and does no CSE, so ``make_session(ctx)`` and
 * ``make_session(get_comm_ctx(w))`` with ``ctx = get_comm_ctx(w)`` arrive on two distinct ctx
 * ``Var``s even though both name one domain — and on Ascend950 that is the difference between
 * one ``pto.comm.build_urma_session`` and two. A session is peer-independent and carries no
 * per-query state, so two sessions on one window are interchangeable by construction.
 *
 * The window behind a session is resolved by ``SessionOrigins`` (session_origin.h), shared
 * with ``MaterializeDistTensorCtx``. What the two share is the walk; they differ in the
 * identity it resolves to — the window parameter here, the materialized ``CommCtx`` ``Var``
 * there — and in how each builds its plan. A null origin means *not determined* — the walk
 * cannot see it, or two windows reach the value on different paths — and is always read as
 * "decline to merge", never as a match.
 *
 * Two things to keep in view when changing any of this:
 *
 * - ``KeyOf`` reads the context operand (through ``SessionOrigins``) and the ``engine`` kwarg
 *   only. Submission controls that arrive as ``Op`` *attributes* cannot shift an operand
 *   index, so they are safe. A new *positional* operand on ``make_session`` would not be: if
 *   it distinguishes two otherwise identical calls, ``KeyOf`` must read it or this pass will
 *   merge sessions that are not interchangeable, and the verifier's per-consumer session
 *   operand index needs revisiting too.
 * - Merging is not unconditionally behaviour-preserving: a session carries mutable
 *   state, so a submission carrying explicit controls excludes its session from merging.
 *   Owning the completion mode does not lift that: the mode says which route a submission
 *   takes, while the carve-out is about the state the controls leave behind on the session
 *   the next submission reuses. The carve-out is computed over the same body the merge
 *   walks, so every candidate's consumer is seen before any construction is dropped.
 *   See ``SessionMergeAnalysis`` for why.
 */

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/dist_tensor_alias_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "src/ir/transforms/utils/async_completion.h"
#include "src/ir/transforms/utils/session_origin.h"
#include "src/ir/transforms/utils/urma_workspaces.h"

namespace pypto {
namespace ir {
namespace pass {

namespace {

// Identifies which (engine, originating window) pair a `pld.system.make_session`
// call constructs. Two calls with equal keys construct semantically interchangeable
// sessions: the key omits peer, direction, address and size entirely, since a
// session is peer-independent and reused across every submission on it.
struct SessionKey {
  int engine;
  const Var* window;  // identity of the originating distributed tensor; see SessionOrigins

  bool operator==(const SessionKey& other) const { return engine == other.engine && window == other.window; }
};

struct SessionKeyHash {
  size_t operator()(const SessionKey& k) const {
    return std::hash<int>()(k.engine) ^ (std::hash<const void*>()(k.window) << 1);
  }
};

// The call-and-defined-Var pair for an AssignStmt binding the result of a
// `pld.system.make_session` call. An EvalStmt form (session discarded) is not
// an anchor candidate and not a mergeable duplicate: with no result Var,
// nothing downstream can reference it either way, so there is nothing to
// redirect and nothing it could be a redundant copy of.
struct SessionCall {
  VarPtr result;
  CallPtr call;
};

std::optional<SessionCall> AsSessionCall(const StmtPtr& stmt) {
  auto assign = As<AssignStmt>(stmt);
  if (!assign) return std::nullopt;
  auto call = As<Call>(assign->value_);
  if (!call || !IsOp(call, "pld.system.make_session")) return std::nullopt;
  return SessionCall{assign->var_, call};
}

/// Validate the scratch binding of every constructor, including discarded
/// sessions, and collect sessions whose submission controls prevent merging.
///
/// The controls are *session state*, not per-call arguments: PTOAS writes them onto the
/// session (`ptoas_urma_prepare`) and never restores them, and codegen binds that session
/// as `pto::comm::AsyncSession&` so every submission shares one instance. `can_submit`,
/// the runtime's guard on the deferred path, admits a session only while `submitMode`,
/// `cfg.urma.cqePolicy` and `rt.urma.batchWqeCount` hold their defaults.
///
/// Two of those three are neutralised downstream, which is why this is a conservative
/// exclusion rather than a fix for a live defect: `pypto_urma_gather_put` resets
/// `cqePolicy`, `submitMode` and `batchSize` before every deferred submission
/// (`pypto_urma_set_deferred_defaults`), and a merged controlled/deferred pair passes on
/// hardware. What it does *not* reset is `rt.urma.batchWqeCount` -- correctly, since
/// dropping a pending batch count would lose submissions -- so that accumulator is the one
/// piece of state a merge can still carry across. Declining to merge keeps this independent
/// of an adapter detail that is not a contract.
///
/// Both halves of the test come from the operator registry rather than a hard-coded name:
///   - `GetMutableSessionArg()` names the operand whose session state a submission may
///     change for both PUT and GET.
///   - a non-empty `kwargs_` is what makes that state non-default. Both Tensor and Tile
///     event transfers register exactly `cqe_policy`, `submit_mode` and
///     `batch_size`, so this is the same notion of "controlled" the async-handle verifier
///     uses to force `wait_event` (`type_check_pass.cpp`), and the two cannot drift apart.
///     Testing a hand-picked subset of the three would miss `cqe_policy`, which alone is
///     enough to make `can_submit` reject the session.
/// A submission op added later is covered without editing this pass, and an op carrying an
/// unrelated kwarg is merely excluded — declining to merge is always correct.
class SessionMergeAnalysis : public IRVisitor {
 public:
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (IsOp(As<Call>(op->value_), "tile.create")) tile_creates_.insert(op->var_.get());

    // A session operand may be an alias rather than the construction's own result:
    // inlining a helper that returns `make_session` splices `s = s_inline`, and a plain
    // `alias = s` survives ConvertToSSA and Simplify (which folds only scalars).
    //
    // Var-to-Var links are enough here, although the rest of the pass resolves sessions
    // through AsyncHandleDefinitions, which also models if-joins and IterArg carries.
    // AsyncHandleChecker::CheckAsyncOperands rejects a submission whose session does not
    // resolve to a single-valued make_session chain, and AsyncHandleProvenance is verified one
    // pipeline slot earlier -- so a multi-valued chain never reaches this collector. Relaxing
    // that property would make this walk miss a controlled session and widen a merge; switch
    // to AsyncHandleDefinitions::Resolve(...).identity if it ever is relaxed.
    if (op->var_) {
      if (auto rhs = AsVarLike(op->value_)) alias_of_[op->var_.get()] = rhs.get();
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallPtr& op) override {
    if (IsOp(op, "pld.system.make_session") && op->args_.size() == 2) {
      // CanonicalizeTileSlice can turn one slice into a separate extract at
      // each use. Only a direct allocation keeps the constructor's UB live
      // through the last submission. Do not follow scratch aliases here.
      const auto scratch = AsVarLike(op->args_[1]);
      CHECK_SPAN(scratch && tile_creates_.count(scratch.get()), op->span_)
          << "pld.system.make_session scratch must come directly from pl.tile.create. "
             "Omit scratch to let the compiler allocate it.";
    }
    Record(op->op_, op->args_, !op->kwargs_.empty());
    IRVisitor::VisitExpr_(op);
  }

  // A Submit calls a function, whose GlobalVar `LookupOpEntry` rejects, so `Record` finds
  // no mutable session arg on one today. It is routed here anyway so this pass does not
  // silently skip a call-like node if a submission op ever becomes launchable
  // (`.claude/rules/pass-submit-awareness.md`).
  void VisitExpr_(const SubmitPtr& op) override {
    Record(op->op_, op->args_, !op->kwargs_.empty());
    IRVisitor::VisitExpr_(op);
  }

  /// Every `Var` on an alias chain from a controlled operand back to its definition.
  ///
  /// `KeyOf` tests the `make_session` result, so excluding only the operand would miss an
  /// aliased session and merge it anyway. Excluding the whole chain makes the two agree
  /// whichever `Var` the binding happens to use.
  [[nodiscard]] std::unordered_set<const Var*> Resolve() const {
    std::unordered_set<const Var*> excluded;
    for (const auto* operand : operands_) {
      // `excluded` doubles as the visited set, so a loop-carried alias cycle terminates
      // and a shared chain prefix is walked once.
      for (const auto* var = operand; var != nullptr && excluded.insert(var).second;) {
        auto next = alias_of_.find(var);
        var = next == alias_of_.end() ? nullptr : next->second;
      }
    }
    return excluded;
  }

 private:
  /// Note the session operand of `op` when it is a submission carrying explicit controls.
  void Record(const OpPtr& op, const std::vector<ExprPtr>& args, bool has_controls) {
    if (!has_controls) return;
    const auto index = SubmissionSessionIndex(op, args.size());
    if (!index) return;
    if (auto session = AsVarLike(args[*index])) operands_.push_back(session.get());
  }

  std::unordered_set<const Var*> tile_creates_;
  std::vector<const Var*> operands_;
  std::unordered_map<const Var*, const Var*> alias_of_;
};

std::optional<SessionKey> KeyOf(const SessionCall& sc, const std::unordered_set<const Var*>& controlled,
                                SessionOrigins* origins) {
  // RDMA constructors bind a per-session UB tile. Each explicit session retains
  // that storage and its own construction site, even for the same window.
  const int engine = sc.call->GetKwarg<int>("engine", -1);
  if (engine == static_cast<int>(CommEngine::kRDMA) || sc.call->args_.empty()) return std::nullopt;
  if (sc.result && controlled.count(sc.result.get()) != 0) return std::nullopt;
  // Null covers both "cannot see the origin" and "two windows reach this on different paths".
  // Either way the two sessions are not proven interchangeable, so no key means no merge.
  auto window = origins->Of(sc.call);
  if (!window) return std::nullopt;
  return SessionKey{engine, window.get()};
}

/**
 * @brief Per-function rewrite: collapses each later same-key
 *        `make_session` call into its dominating anchor.
 *
 * `anchors_` maps a key to the anchor Var chosen for the region currently
 * being visited. Two helpers scope its lifetime around a nested visit:
 *   - `WithIsolatedAnchors`: the nested region (an `if`/`for`/`while` body)
 *     sees every anchor already available, but anything it constructs itself
 *     is discarded when the helper returns — a branch arm or a loop body is
 *     not proven to execute, so a session it builds must not be assumed to
 *     exist afterward or in the sibling arm. An insertion log rolls back only
 *     anchors added in the nested region, avoiding a full map copy per branch.
 *   - `WithResetAnchors`: a `ScopeStmt` body sees no anchors at all and
 *     contributes none back — see the file comment on lane boundaries.
 *
 * `subst_` collects the rename a dropped duplicate's result Var needs. It is
 * applied once, after the whole function body has been visited, via
 * `transform_utils::Substitute` — so a later statement's Var-use visitation
 * does not need the final decision to already be in place while the pass is
 * still walking earlier statements.
 */
class SessionMaterializer : public IRMutator {
 public:
  SessionMaterializer(std::unordered_map<const Var*, VarPtr>* subst,
                      const std::unordered_set<const Var*>* controlled, SessionOrigins* origins)
      : subst_(subst), controlled_(controlled), origins_(origins) {}

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    std::vector<StmtPtr> out;
    out.reserve(op->stmts_.size());
    bool changed = false;
    for (const auto& child : op->stmts_) {
      if (auto sc = AsSessionCall(child)) {
        if (auto key = KeyOf(*sc, *controlled_, origins_)) {
          auto it = anchors_.find(*key);
          if (it != anchors_.end()) {
            (*subst_)[sc->result.get()] = it->second;  // dominated duplicate: drop, redirect
            changed = true;
            continue;
          }
          if (anchors_.emplace(*key, sc->result).second) added_keys_.push_back(*key);
        }
        out.push_back(child);
        continue;
      }
      auto visited = VisitStmt(child);
      if (visited.get() != child.get()) changed = true;
      out.push_back(std::move(visited));
    }
    if (!changed) return op;
    return SeqStmts::Flatten(std::move(out), op->span_);
  }

  // A bare session call not wrapped in a SeqStmts: eligible to be *registered*
  // as an anchor, and nothing more. Unlike the SeqStmts case above, this visitor
  // cannot remove its own statement from its parent, so redirecting a duplicate
  // onto an anchor here is not merely suboptimal but wrong — see the handler
  // below, which enforces that no anchor can be visible at this point rather
  // than narrating it.
  //
  // Only `Function::body_` and `ScopeStmt::body_` can still hold a bare
  // statement. An `if`/`for`/`while` region is a `ControlFlowBody`, whose
  // `stmts_` is always a `SeqStmts` even for one statement, so a duplicate in
  // a branch or loop arm reaches the SeqStmts case above and is removed.
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    if (auto sc = AsSessionCall(op)) {
      if (auto key = KeyOf(*sc, *controlled_, origins_)) {
        auto it = anchors_.find(*key);
        if (it != anchors_.end()) {
          // Unreachable, and enforced rather than narrated. This arm sees only a *bare*
          // AssignStmt -- `Function::body_` or a `ScopeStmt::body_` holding one statement --
          // and neither can have a visible anchor: nothing precedes a function body, and
          // WithResetAnchors has just cleared the map for a scope body. (A branch or loop arm
          // is a ControlFlowBody, whose stmts_ is always a SeqStmts, so it takes the path
          // above.) It matters because recording a substitution here without dropping the
          // statement would be a defect, not a no-op: Substitute rewrites an AssignStmt's
          // *definition* as well as its uses, turning the kept statement into a second
          // construction bound to the anchor's name -- an SSA violation and exactly the clone
          // `make_session`'s set_no_duplicate() forbids.
          INTERNAL_CHECK_SPAN(false, op->span_)
              << "MaterializeAsyncSessions: a dominating anchor reached a bare AssignStmt, where "
                 "no anchor can be visible";
        }
        if (anchors_.emplace(*key, sc->result).second) added_keys_.push_back(*key);
      }
      return op;
    }
    return IRMutator::VisitStmt_(op);
  }

  // Both arms inherit the anchors already in scope: an anchor established
  // before the `if` dominates both arms, and both run on the same lane. An
  // anchor an arm constructs itself is rolled back when that arm's visit ends,
  // so it never escapes into the sibling arm or past the `if`. The rollback is
  // an insertion log, not a per-branch copy of the map (see
  // WithIsolatedAnchors).
  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto new_then = WithIsolatedAnchors([&] { return VisitControlFlowBody(op->then_body_); });
    // An omitted else is an empty ControlFlowBody rather than a missing one, so
    // it is visited unconditionally; visiting it adds no anchor and returns the
    // same node, leaving `else_changed` false.
    auto new_else = WithIsolatedAnchors([&] { return VisitControlFlowBody(op->else_body_); });
    const bool then_changed = new_then.get() != op->then_body_.get();
    const bool else_changed = new_else.get() != op->else_body_.get();
    if (!then_changed && !else_changed) return op;
    auto result = MutableCopy(op);
    result->then_body_ = std::move(new_then);
    result->else_body_ = std::move(new_else);
    return result;
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    return WithIsolatedAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const WhileStmtPtr& op) override {
    return WithIsolatedAnchors([&] { return IRMutator::VisitStmt_(op); });
  }

  // Every ScopeStmt kind resets to no visible anchors — see the file comment.
  StmtPtr VisitStmt_(const InCoreScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const ClusterScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const RegScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const GraphScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const HierarchyScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const SpmdScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const SplitAivScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const RuntimeScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const CommDomainScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }
  StmtPtr VisitStmt_(const SimtScopeStmtPtr& op) override {
    return WithResetAnchors([&] { return IRMutator::VisitStmt_(op); });
  }

 private:
  template <typename Fn>
  auto WithIsolatedAnchors(Fn&& fn) -> std::invoke_result_t<Fn> {
    const auto mark = added_keys_.size();
    auto result = fn();
    while (added_keys_.size() > mark) {
      anchors_.erase(added_keys_.back());
      added_keys_.pop_back();
    }
    return result;
  }

  template <typename Fn>
  auto WithResetAnchors(Fn&& fn) -> std::invoke_result_t<Fn> {
    auto saved = std::move(anchors_);
    auto saved_added_keys = std::move(added_keys_);
    anchors_.clear();
    added_keys_.clear();
    auto result = fn();
    anchors_ = std::move(saved);
    added_keys_ = std::move(saved_added_keys);
    return result;
  }

  std::unordered_map<SessionKey, VarPtr, SessionKeyHash> anchors_;
  std::vector<SessionKey> added_keys_;
  std::unordered_map<const Var*, VarPtr>* subst_;
  const std::unordered_set<const Var*>* controlled_;
  SessionOrigins* origins_;
};

/**
 * @brief Stage 2 — bind each submission and each completion to the session that carries them.
 *
 * Two jobs, both of which answer "which session does this statement act on", and both of which
 * must see the session that *survived* the merge:
 *
 *  - **Completion mode.** `pto_ops_distributed.cpp` picks the native PTOAS route or the Simpler
 *    adapter route from `kAttrAsyncTransferCompletionMode` and `INTERNAL_CHECK`s when it is
 *    absent, so every event-returning transfer in an InCore body must carry it. The mode
 *    records whether the event is consumed by `defer_wait_event` — the adapter accumulates and
 *    registers on the shared `pto::comm::AsyncSession&` — or by `wait_event`, where PTOAS
 *    submits natively and the per-call controls apply.
 *  - **Event-only waits.** `pld.system.wait_event(e)` is written with one operand; the native
 *    wait needs the submitting session too. Resolving the event to its producer gives the
 *    session that transfer was issued on.
 *
 * Both are session state, which is why they belong here rather than in
 * `MaterializeDistTensorCtx`, where they first landed alongside the context-identity check.
 *
 * The classification comes from `CollectDeferredEventTransfers`, which runs the verifier's own
 * `AsyncHandleChecker` — so this pass and `AsyncHandleProvenance` cannot disagree about which
 * consumer owns an event. That property is declared `required` for the same reason.
 */
class SessionConsumerBinder : public IRMutator {
 public:
  SessionConsumerBinder(const StmtPtr& body, const std::unordered_set<const Var*>& deferred)
      : definitions_(body), deferred_(deferred) {}

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    // A submission's mode is keyed on the Var its tuple result binds, so the call has to be
    // visited knowing which definition is being evaluated: one shared Call node can be
    // reached from several SSA definitions whose consumers differ.
    auto saved = std::exchange(current_lhs_, op->var_.get());
    auto stmt = IRMutator::VisitStmt_(op);
    current_lhs_ = saved;
    return stmt;
  }

  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto visited = IRMutator::VisitExpr_(op);
    auto call = As<Call>(visited);
    if (!call) return visited;
    if (auto index = SubmissionSessionIndex(call->op_, call->args_.size())) return Stamp(call, *index);
    return BindWait(op, call);
  }

  // A Submit's callee is a GlobalVar, which LookupOpEntry rejects on kind, so neither Stamp nor
  // BindWait could apply and the base mutator already descends into args_ and deps_. Routed
  // explicitly all the same: SessionMergeAnalysis carries the mirror arm, and a future
  // submission op launchable through Submit must fail loudly here rather than be left
  // unstamped -- an absent completion mode surfaces as an INTERNAL_CHECK in the emitter, two
  // layers away (.claude/rules/pass-submit-awareness.md, rule 1).
  ExprPtr VisitExpr_(const SubmitPtr& op) override { return IRMutator::VisitExpr_(op); }

 private:
  /// Record the session this submission runs on, and stamp the route it lowers through.
  ExprPtr Stamp(const CallPtr& call, size_t session_index) {
    if (current_lhs_) submitting_sessions_[current_lhs_] = call->args_[session_index];

    // Every submission is stamped, including one whose tuple is discarded: a NoCqe GET
    // publishes no completion, so it is written as a bare expression with no Var to bind.
    // Such a transfer is never deferred -- nothing can wait on an event it did not keep --
    // and a null `current_lhs_` classifies as "wait" by the same lookup.
    const std::string mode = deferred_.count(current_lhs_) != 0 ? kCompletionModeDefer : kCompletionModeWait;
    auto attrs = call->attrs_;
    auto entry = std::find_if(attrs.begin(), attrs.end(), [](const auto& attr) {
      return attr.first == kAttrAsyncTransferCompletionMode;
    });
    if (entry != attrs.end()) {
      entry->second = mode;
    } else {
      attrs.emplace_back(kAttrAsyncTransferCompletionMode, mode);
    }
    return std::make_shared<Call>(call->op_, call->args_, call->kwargs_, std::move(attrs), call->GetType(),
                                  call->span_);
  }

  /// Give a one-operand `wait_event` the session its transfer was submitted on.
  ///
  /// `original` is the pre-rewrite node on purpose: `definitions_` indexes the body this
  /// mutator was constructed over, so the event operand must be looked up as it appears there.
  ExprPtr BindWait(const CallPtr& original, const CallPtr& call) {
    if (!IsOp(call, "pld.system.wait_event") || call->args_.size() != 1) return call;
    auto producer = definitions_.EventProducer(original->args_[0]);
    auto submission = AsVarLike(producer.identity);
    if (!submission) return call;
    auto session = submitting_sessions_.find(submission.get());
    if (session == submitting_sessions_.end()) return call;
    return std::make_shared<Call>(call->op_, std::vector<ExprPtr>{call->args_[0], session->second},
                                  call->kwargs_, call->attrs_, call->GetType(), call->span_);
  }

  const Var* current_lhs_ = nullptr;
  AsyncHandleDefinitions definitions_;
  std::unordered_map<const Var*, ExprPtr> submitting_sessions_;
  const std::unordered_set<const Var*>& deferred_;
};

}  // namespace

Pass MaterializeAsyncSessions() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    auto result = MutableCopy(program);
    // Window identities are program-wide (a callee's return lineage reaches its caller's
    // windows), so the plans are built once and the per-function alias walk reuses them.
    //
    // The return-lineage cache that keeps this linear lives inside BuildWindowIdentityPlans,
    // scoped to it. Holding one open across the loop below would be worse than redundant:
    // ScopedTraceCache memoizes on raw `const Function*` and its contract is to end "before
    // changing callee bodies", which is exactly what the loop does when it swaps in
    // MutableCopy'd functions. Nothing here queries lineage after the plans are built, and a
    // freed Function address could be recycled by a later MutableCopy.
    const auto plans = BuildWindowIdentityPlans(result);
    // Trace the proof on the original graph. Keep SessionKey window-specific
    // until the optimizer and both legality checks enable cross-window reuse.
    if (LoggerManager::GetLevel() <= LogLevel::DEBUG) {
      UrmaWorkspaces workspaces(program, plans);
      for (const auto& [gv, func] : program->functions_) {
        if (!func) continue;
        auto plan = plans.find(func->name_);
        if (plan == plans.end()) continue;
        for (size_t index : plan->second.dist_param_indices) {
          const auto& window = func->params_[index];
          LOG_DEBUG << "MaterializeAsyncSessions: " << func->name_ << "." << window->name_hint_
                    << " URMA workspace class " << workspaces.ClassOf(func->name_, window.get());
        }
      }
    }
    for (auto& [gvar, func] : result->functions_) {
      if (!func || !func->body_) continue;
      // Only an InCore body issues explicit-session transfers. An orchestration function can still hold
      // make_session calls to merge, so stage 2 -- which exists for submissions -- is skipped
      // there rather than the whole pass.
      const bool has_submissions = IsInCoreType(func->func_type_);

      // Classify on the authored handles even when pass verification is disabled.
      // Substitution could otherwise turn wait_event(e, wrong) into a valid pair.
      // Only session Vars are replaced, so the result tuple Vars that identify
      // deferred submissions remain valid keys for the binder after the merge.
      std::unordered_set<const Var*> deferred;
      if (has_submissions) deferred = CollectDeferredEventTransfers(func->body_);

      // Stage 1: collapse equal-keyed constructions. The carve-out is computed on the same
      // body, because a session is excluded from merging by what its consumer carries.
      auto body = func->body_;
      SessionMergeAnalysis collector;
      collector.VisitStmt(body);
      const auto controlled = collector.Resolve();

      // Resolve each session to the window it was built from. Aliases, views, writebacks,
      // tuple elements and callee returns are handled by the shared DistParamAliasCollector;
      // the session/context hop on top of it is shared with MaterializeDistTensorCtx.
      auto plan = plans.find(func->name_);
      dist_tensor_alias::DistParamAliasCollector aliases(result, &plans,
                                                         plan == plans.end() ? nullptr : &plan->second);
      aliases.VisitStmt(body);
      AsyncHandleDefinitions definitions(body);
      SessionOrigins origins(&definitions,
                             [&aliases](const ExprPtr& arg) { return aliases.ResolveCtx(arg); });

      std::unordered_map<const Var*, VarPtr> subst;
      SessionMaterializer materializer(&subst, &controlled, &origins);
      body = materializer.VisitStmt(body);
      if (!subst.empty()) body = transform_utils::Substitute(body, subst);

      // Stage 2: bind consumers to the sessions that survived stage 1.
      if (has_submissions) {
        SessionConsumerBinder consumers(body, deferred);
        body = consumers.VisitStmt(body);
      }

      if (body.get() == func->body_.get()) continue;
      auto updated = MutableCopy(func);
      updated->body_ = std::move(body);
      func = updated;
    }
    return result;
  };
  return CreateProgramPass(pass_func, "MaterializeAsyncSessions", kMaterializeAsyncSessionsProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
