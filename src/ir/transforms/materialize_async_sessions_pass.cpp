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
 *        proven workspace.
 *
 * L3 dispatches identify which remote windows share a workspace. Each
 * submission keeps its own address, peer, direction and completion controls.
 * This pass redirects uses of a dominated duplicate to the first constructor
 * (the "anchor") while that constructor still owns the physical queue.
 *
 * ## Constructor lifetime
 *
 * Specialize calls with different internal domain layouts before merging
 * constructors in their respective bodies. Within a body, construction
 * sites stay in place, including inside loops. A second URMA construction
 * on the same AIV and workspace can take ownership of the physical queue
 * and invalidate earlier waits. A duplicate is removed only when the
 * earlier owner dominates it and remains valid along all paths.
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
 * ``MaterializeDistTensorCtx`` checks the workspace relation again with
 * its materialized CommCtx identities. The individual transfers retain
 * each remote window's own context, address and offset.
 *
 * ## What a candidate is keyed by
 *
 * A proven workspace, or the original window for a standalone body.
 * ``FlattenCallExpr`` mints a fresh temporary per extracted call and does
 * no CSE, so ``make_session(ctx)`` and
 * ``make_session(get_comm_ctx(w))`` with ``ctx = get_comm_ctx(w)`` arrive on two distinct ctx
 * ``Var``s even though both name one domain — and on Ascend950 that is the difference between
 * one ``pto.comm.build_urma_session`` and two.
 *
 * The window behind a session is resolved by ``SessionOrigins`` (session_origin.h), shared
 * with ``MaterializeDistTensorCtx``. What the two share is the walk; they differ in the
 * identity it resolves to — the window parameter here, the materialized ``CommCtx`` ``Var``
 * there — and in how each builds its plan. A null origin means *not determined* — the walk
 * cannot see it, or two windows reach the value on different paths — and is always read as
 * "decline to merge", never as a match.
 */

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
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

// Internal classes are disjoint after specialization. Unbound InCore functions
// have no L3 class, so they keep their original window-specific reuse rule.
struct SessionKey {
  size_t epoch;
  size_t group;
  const Var* window;

  bool operator==(const SessionKey& other) const {
    return epoch == other.epoch && group == other.group && window == other.window;
  }
};

struct SessionKeyHash {
  size_t operator()(const SessionKey& key) const {
    return std::hash<size_t>()(key.epoch) ^ (std::hash<size_t>()(key.group) << 1) ^
           (std::hash<const void*>()(key.window) << 2);
  }
};

struct SessionSite {
  VarPtr result;  // A discarded constructor can take ownership without producing an anchor.
  const Var* window;
  size_t group;
  bool external;
};

// Summarize loop effects bottom-up. A late constructor can invalidate the
// first use in the next iteration. Each nested loop contributes once.
struct QueueEffects {
  bool barrier = false;
  size_t external = 0;
  bool different_externals = false;

  void Include(const QueueEffects& other) {
    barrier = barrier || other.barrier;
    different_externals = different_externals || other.different_externals ||
                          (external && other.external && external != other.external);
    if (other.external) external = other.external;
  }
};

/// Validate the scratch binding of every constructor, including discarded
/// sessions. For a standalone InCore body, keep the existing rule that
/// excludes controlled sessions from window-based merging. In L3, merge
/// sessions in a proven common domain even when individual posts have
/// controls. Each post retains its own controls and shares queue progress.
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
class SessionMergeAnalysis : public IRVisitor {
 public:
  SessionMergeAnalysis(SessionOrigins& origins, UrmaWorkspaces& workspaces, const std::string& function)
      : origins_(origins), workspaces_(workspaces), function_(function) {}

  std::unordered_map<const Stmt*, SessionSite> sites;
  std::unordered_map<const Stmt*, QueueEffects> loops;
  bool has_domains = false;

  void VisitStmt(const StmtPtr& stmt) override {
    if (IsA<LoopStmt>(stmt)) {
      auto outer = std::exchange(effects_, QueueEffects{});
      IRVisitor::VisitStmt(stmt);
      loops.emplace(stmt.get(), effects_);
      effects_.Include(outer);
      return;
    }
    if (IsA<ScopeStmt>(stmt) || IsA<SimtScopeStmt>(stmt)) effects_.barrier = true;
    IRVisitor::VisitStmt(stmt);
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    auto call = As<Call>(op->value_);
    RecordConstruction(op.get(), op->var_, call);
    if (IsOp(call, "tile.create")) tile_creates_.insert(op->var_.get());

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

  void VisitStmt_(const EvalStmtPtr& op) override {
    RecordConstruction(op.get(), nullptr, As<Call>(op->expr_));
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
  /// The standalone fallback tests the constructor's result, so the
  /// controlled set must include aliases as well as direct operands.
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

  void RecordConstruction(const Stmt* stmt, const VarPtr& result, const CallPtr& call) {
    // A3 RDMA sessions own separate scratch and never claim an URMA queue.
    constexpr int urma = static_cast<int>(CommEngine::kURMA);
    if (!IsOp(call, "pld.system.make_session") || call->GetKwarg<int>("engine", urma) != urma) {
      return;
    }
    auto window = origins_.Of(call);
    const size_t group = window ? workspaces_.ClassOf(function_, window.get()) : 0;
    const bool external = group && !workspaces_.IsInternal(function_, window.get());
    has_domains = has_domains || group != 0;
    sites.emplace(stmt, SessionSite{result, window.get(), group, external});
    effects_.Include({!result || !group, external ? group : 0, false});
  }

  SessionOrigins& origins_;
  UrmaWorkspaces& workspaces_;
  const std::string& function_;
  QueueEffects effects_;
  std::unordered_set<const Var*> tile_creates_;
  std::vector<const Var*> operands_;
  std::unordered_map<const Var*, const Var*> alias_of_;
};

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
                      const std::unordered_set<const Var*>* controlled, const SessionMergeAnalysis& analysis)
      : subst_(subst), controlled_(controlled), analysis_(analysis) {}

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    std::vector<StmtPtr> out;
    out.reserve(op->stmts_.size());
    bool changed = false;
    for (const auto& child : op->stmts_) {
      auto site = analysis_.sites.find(child.get());
      if (site != analysis_.sites.end() && Merge(site->second)) {
        changed = true;
        continue;
      }
      auto visited = VisitStmt(child);
      if (visited.get() != child.get()) changed = true;
      out.push_back(std::move(visited));
    }
    if (!changed) return op;
    return SeqStmts::Flatten(std::move(out), op->span_);
  }

  // Both arms inherit the anchors already in scope: an anchor established
  // before the `if` dominates both arms, and both run on the same lane. An
  // anchor an arm constructs itself is rolled back when that arm's visit ends,
  // so it never escapes into the sibling arm or past the `if`. The rollback is
  // an insertion log, not a per-branch copy of the map (see
  // WithIsolatedAnchors).
  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    const auto incoming = state_;
    auto new_then = WithIsolatedAnchors([&] { return VisitControlFlowBody(op->then_body_); });
    const auto left = std::exchange(state_, incoming);
    auto new_else = WithIsolatedAnchors([&] { return VisitControlFlowBody(op->else_body_); });
    // A branch-local owner cannot escape its arm. An old owner can survive
    // the join only when neither arm may have taken the queue.
    if (left.epoch != incoming.epoch || state_.epoch != incoming.epoch) {
      state_.Invalidate();
    } else if (left.handle != incoming.handle || state_.handle != incoming.handle) {
      state_.ForgetExternal();
    }
    const bool then_changed = new_then.get() != op->then_body_.get();
    const bool else_changed = new_else.get() != op->else_body_.get();
    if (!then_changed && !else_changed) return op;
    auto result = MutableCopy(op);
    result->then_body_ = std::move(new_then);
    result->else_body_ = std::move(new_else);
    return result;
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override { return VisitLoop(op); }
  StmtPtr VisitStmt_(const WhileStmtPtr& op) override { return VisitLoop(op); }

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

  // Rolling back insertions costs O(number of anchors), including deeply
  // nested control flow. state_.epoch makes invalidation constant time.
  template <typename Fn>
  auto WithResetAnchors(Fn&& fn) -> std::invoke_result_t<Fn> {
    const auto incoming = state_;
    state_.Invalidate();
    auto result = WithIsolatedAnchors(std::forward<Fn>(fn));
    state_ = incoming;
    // A constructor inside the region may have run on this same AIV.
    if (analysis_.has_domains) state_.Invalidate();
    return result;
  }

  template <typename Loop>
  StmtPtr VisitLoop(const Loop& op) {
    const auto& effects = analysis_.loops.at(op.get());
    if (analysis_.has_domains && effects.barrier) {
      state_.Invalidate();
    } else if (effects.different_externals || (effects.external && effects.external != state_.external)) {
      state_.ForgetExternal();
    }
    const auto incoming = state_;
    auto result = WithIsolatedAnchors([&] { return IRMutator::VisitStmt_(op); });
    state_ = incoming;  // A zero-trip loop never creates its local handles.
    return result;
  }

  bool Merge(const SessionSite& site) {
    if (!site.result || !site.window || (!site.group && analysis_.has_domains)) {
      if (analysis_.has_domains) state_.Invalidate();
      return false;
    }
    if (site.external) {
      // Distinct external parameters can bind the same queue at run time.
      // A surviving constructor for either one invalidates the earlier owner.
      if (state_.external == site.group) {
        subst_->emplace(site.result.get(), state_.handle);
        return true;
      }
      state_.external = site.group;
      state_.handle = site.result;
      return false;
    }
    if (!site.group && controlled_->count(site.result.get())) return false;
    SessionKey key{state_.epoch, site.group, site.group ? nullptr : site.window};
    auto [anchor, inserted] = anchors_.emplace(key, site.result);
    if (inserted) {
      added_keys_.push_back(key);
      return false;
    }
    subst_->emplace(site.result.get(), anchor->second);
    return true;
  }

  struct QueueState {
    size_t epoch = 0;
    size_t external = 0;
    VarPtr handle;
    void ForgetExternal() {
      external = 0;
      handle.reset();
    }
    void Invalidate() {
      ++epoch;
      ForgetExternal();
    }
  };
  QueueState state_;
  std::unordered_map<SessionKey, VarPtr, SessionKeyHash> anchors_;
  std::vector<SessionKey> added_keys_;
  std::unordered_map<const Var*, VarPtr>* subst_;
  const std::unordered_set<const Var*>* controlled_;
  const SessionMergeAnalysis& analysis_;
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
    // Specializing a callee changes the parameter identities used by the
    // alias collector. Rebuild the plans before accessing the new graph.
    auto plans = BuildWindowIdentityPlans(program);
    UrmaWorkspaces workspaces(program, plans);
    const auto input = workspaces.Specialize();
    if (input != program) plans = BuildWindowIdentityPlans(input);
    workspaces.WarnExternalBindings();
    auto result = MutableCopy(input);
    if (LoggerManager::GetLevel() <= LogLevel::DEBUG) {
      for (const auto& [gv, func] : input->functions_) {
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

      auto body = func->body_;
      // Resolve each session to the window it was built from. Aliases, views, writebacks,
      // tuple elements and callee returns are handled by the shared DistParamAliasCollector;
      // the session/context hop on top of it is shared with MaterializeDistTensorCtx.
      auto plan = plans.find(func->name_);
      dist_tensor_alias::DistParamAliasCollector aliases(input, &plans,
                                                         plan == plans.end() ? nullptr : &plan->second);
      aliases.VisitStmt(body);
      AsyncHandleDefinitions definitions(body);
      SessionOrigins origins(&definitions,
                             [&aliases](const ExprPtr& arg) { return aliases.ResolveCtx(arg); });

      SessionMergeAnalysis collector(origins, workspaces, func->name_);
      collector.VisitStmt(body);
      const auto controlled = collector.Resolve();
      std::unordered_map<const Var*, VarPtr> subst;
      SessionMaterializer materializer(&subst, &controlled, collector);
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
