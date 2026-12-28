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
 * submission keeps its own address, peer, direction and event.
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
 * earlier owner dominates it and remains valid along all paths. An explicit
 * policy write triggers a warning and keeps each logical configuration
 * separate from the shared queue cursor and pending batch.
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
 * A setter is a standalone intrinsic Call. Coalesce overwritten writes
 * before merging queues. Both a function Call and a Submit can pass an
 * opaque handle to a callee, so neither permits eliminating across it.
 *
 * ## The two stages
 *
 * The pass owns the whole session lifetime, in this order:
 *
 *  1. Classify completion on the original definitions, then let ``SessionMaterializer``
 *     merge equal-keyed constructions. A configured group has one physical constructor
 *     and a policy view at each original site that needs independent settings.
 *  2. ``SessionConsumerBinder`` stamps each submission's completion mode and gives an
 *     event-only ``wait_event`` the session its transfer was issued on. It runs last so a
 *     binding names the session that survived stage 1. RDMA constructors and physical
 *     URMA queues with tile submissions each bind one UB tile through their last post.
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
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/dist_tensor_alias_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/tile_conversion_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/op/distributed/async_transfer.h"
#include "src/ir/transforms/utils/async_completion.h"
#include "src/ir/transforms/utils/session_origin.h"
#include "src/ir/transforms/utils/urma_workspaces.h"

namespace pypto {
namespace ir {
namespace pass {

namespace {

// Keep one anchor per proven L3 group. For distinct external parameters the
// caller must share a handle if worker.submit binds them to the same domain.
// Standalone InCore functions keep their window-specific reuse rule.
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
};

bool IsRdmaSession(const CallPtr& call) {
  return IsOp(call, "pld.system.make_session") &&
         call->GetKwarg<int>("engine", 0) == static_cast<int>(CommEngine::kRDMA);
}

/// Validate constructor scratch and record where a new owner can take the queue.
class SessionMergeAnalysis : public IRVisitor {
 public:
  SessionMergeAnalysis(SessionOrigins& origins, UrmaWorkspaces& workspaces, const Function& function,
                       AsyncHandleDefinitions& definitions)
      : origins_(origins), workspaces_(workspaces), function_(function), definitions_(definitions) {}

  std::unordered_map<const Stmt*, SessionSite> sites;
  std::unordered_set<const Stmt*> loops_with_barriers;
  std::unordered_set<const Stmt*> overwritten_configs;
  bool has_domains = false;
  bool has_implicit_rdma = false;

  bool IsConfigured(const VarPtr& session) const { return configured_.count(session.get()) != 0; }
  const std::string& FunctionName() const { return function_.name_; }

  void VisitStmt(const StmtPtr& stmt) override {
    // A barrier late in a loop can invalidate the first use on its next
    // iteration. Count it once and mark every enclosing loop on return.
    const auto before = barriers_;
    const bool scope = IsA<ScopeStmt>(stmt) || IsA<SimtScopeStmt>(stmt);
    if (scope) ++barriers_;

    // An early exit can bypass the next setter. A loop's last write may
    // also feed a submission at the top of its next iteration.
    const auto reads = policy_reads_;
    if (scope || IsA<BreakStmt>(stmt) || IsA<ContinueStmt>(stmt) || IsA<ReturnStmt>(stmt)) {
      config_barrier_ = next_write_;
    }
    IRVisitor::VisitStmt(stmt);
    if (scope || (IsA<LoopStmt>(stmt) && reads != policy_reads_)) config_barrier_ = next_write_;
    if (barriers_ != before && IsA<LoopStmt>(stmt)) loops_with_barriers.insert(stmt.get());
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    // A conditional write cannot supersede an incoming one. After the
    // join, an unconditional write can supersede both if neither was read.
    const auto outer = std::exchange(region_start_, next_write_);
    IRVisitor::VisitControlFlowBody(body);
    region_start_ = outer;
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    auto call = As<Call>(op->value_);
    RecordConstruction(op.get(), op->var_, call);
    if (IsOp(call, "tile.create")) tile_creates_.insert(op->var_.get());
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    const auto call = As<Call>(op->expr_);
    RecordConstruction(op.get(), nullptr, call);
    if (IsOp(call, "pld.system.set_session_config") && !call->args_.empty()) {
      // Every setter replaces all fields. Resolve the original logical handle
      // before queue sharing so aliases coalesce but separate policies never do.
      if (auto handle = AsVarLike(definitions_.Resolve(call->args_[0]).identity)) {
        configured_.insert(handle.get());
        auto& writes = pending_[handle.get()];
        const auto start = std::max(region_start_, config_barrier_);
        // Each write is pushed and removed at most once, even with nested branches.
        while (!writes.empty() && writes.back().index >= start) {
          overwritten_configs.insert(writes.back().stmt);
          writes.pop_back();
        }
        writes.push_back({next_write_++, op.get()});
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    ObserveOpaqueCall();
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const CallPtr& op) override {
    if (IsA<GlobalVar>(op->op_)) ObserveOpaqueCall();
    if (auto index = SubmissionSessionIndex(op->op_, op->args_.size())) {
      ++policy_reads_;
      // Only a post reads the policy. Waits consume already-issued events.
      if (auto handle = AsVarLike(definitions_.Resolve(op->args_[*index]).identity)) {
        pending_.erase(handle.get());
      }
    }
    if (IsOp(op, "pld.system.make_session")) CheckScratch(op);
    IRVisitor::VisitExpr_(op);
  }

 private:
  void CheckScratch(const CallPtr& op) {
    const bool rdma = IsRdmaSession(op);
    if (rdma) {
      CHECK_SPAN(IsInCoreType(function_.func_type_), op->span_) << "RDMA sessions require InCore execution";
      has_implicit_rdma |= op->args_.size() == 1;
    }
    if (op->args_.size() != 2) return;
    // CanonicalizeTileSlice can turn one slice into a separate extract at
    // each use. Only a direct allocation keeps the constructor's UB live
    // through the last submission. Do not follow scratch aliases here.
    const auto scratch = AsVarLike(op->args_[1]);
    CHECK_SPAN(scratch && tile_creates_.count(scratch.get()), op->span_)
        << "pld.system.make_session scratch must come directly from pl.tile.create. "
           "Omit scratch to let the compiler allocate it.";
    if (rdma) {
      // The normal pipeline has resolved the placement of explicit tiles by now.
      const auto tile = As<TileType>(scratch->GetType());
      CHECK_SPAN(tile && tile->GetMemorySpace() == MemorySpace::Vec, op->span_)
          << "RDMA make_session scratch must be a UINT8 Vec tile [1, 512]";
    }
  }

  void ObserveOpaqueCall() {
    // An unknown callee may read the handle, including on the next iteration.
    ++policy_reads_;
    config_barrier_ = next_write_;
  }

  void RecordConstruction(const Stmt* stmt, const VarPtr& result, const CallPtr& call) {
    // A3 RDMA sessions own separate scratch and never claim an URMA queue.
    if (!IsUrmaSession(call)) return;
    auto window = origins_.Of(call);
    const size_t group = window ? workspaces_.ClassOf(FunctionName(), window.get()) : 0;
    has_domains = has_domains || group != 0;
    sites.emplace(stmt, SessionSite{result, window.get(), group});
    if (!result || !group) ++barriers_;
  }

  SessionOrigins& origins_;
  UrmaWorkspaces& workspaces_;
  const Function& function_;
  AsyncHandleDefinitions& definitions_;
  struct PendingConfig {
    size_t index;
    const EvalStmt* stmt;
  };
  size_t next_write_ = 0;
  size_t region_start_ = 0;
  size_t config_barrier_ = 0;
  size_t policy_reads_ = 0;
  std::unordered_map<const Var*, std::vector<PendingConfig>> pending_;
  std::unordered_set<const Var*> configured_;
  size_t barriers_ = 0;
  std::unordered_set<const Var*> tile_creates_;
};

/// Split the first construction into one queue and a logical policy. Later
/// constructors initialize their own policy at their original control-flow
/// position. A loop-local view therefore starts fresh on each iteration.
class SessionViews : public IRMutator {
 public:
  void Share(const VarPtr& owner, const VarPtr& duplicate, const std::string& function) {
    auto [it, inserted] = queues_.try_emplace(owner.get());
    if (inserted) {
      it->second = std::make_shared<Var>(owner->name_hint_ + "_queue", owner->GetType(), owner->span_);
      LOG_WARN << "MaterializeAsyncSessions: merging configured URMA sessions '" << duplicate->name_hint_
               << "' and '" << owner->name_hint_ << "' in '" << function
               << "'. Each handle keeps its own configuration, but the queue cursor and pending batch "
                  "are shared.";
    }
    duplicates_.emplace(duplicate.get(), it->second);
  }

  StmtPtr Apply(const StmtPtr& body) { return queues_.empty() ? body : VisitStmt(body); }

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto owner = queues_.find(op->var_.get());
    auto duplicate = duplicates_.find(op->var_.get());
    if (owner == queues_.end() && duplicate == duplicates_.end()) return op;
    const auto& queue = owner != queues_.end() ? owner->second : duplicate->second;
    auto view = OpRegistry::GetInstance().CreateInternal("pld.system.session_view", {queue}, op->span_);
    auto bind = std::make_shared<AssignStmt>(op->var_, view, op->span_, op->leading_comments_);
    if (owner == queues_.end()) return bind;
    auto build = std::make_shared<AssignStmt>(queue, op->value_, op->span_);
    return SeqStmts::Flatten({build, bind}, op->span_);
  }

 private:
  std::unordered_map<const Var*, VarPtr> queues_;
  std::unordered_map<const Var*, VarPtr> duplicates_;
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
  SessionMaterializer(std::unordered_map<const Var*, VarPtr>* subst, const SessionMergeAnalysis& analysis)
      : subst_(subst), analysis_(analysis) {}

  StmtPtr Materialize(const StmtPtr& body) { return views_.Apply(VisitStmt(body)); }

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    std::vector<StmtPtr> out;
    out.reserve(op->stmts_.size());
    bool changed = false;
    for (const auto& child : op->stmts_) {
      if (analysis_.overwritten_configs.count(child.get())) {
        changed = true;
        continue;
      }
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
    const auto incoming = epoch_;
    auto new_then = WithIsolatedAnchors([&] { return VisitControlFlowBody(op->then_body_); });
    const auto left = std::exchange(epoch_, incoming);
    auto new_else = WithIsolatedAnchors([&] { return VisitControlFlowBody(op->else_body_); });
    // A branch-local owner cannot escape its arm. An old owner can survive
    // the join only when neither arm may have taken the queue.
    if (left != incoming || epoch_ != incoming) ++epoch_;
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
  // nested control flow. Incrementing epoch_ invalidates all anchors in constant time.
  template <typename Fn>
  auto WithResetAnchors(Fn&& fn) -> std::invoke_result_t<Fn> {
    const auto incoming = epoch_++;
    auto result = WithIsolatedAnchors(std::forward<Fn>(fn));
    // A constructor inside the region may have run on this same AIV.
    if (!analysis_.has_domains) epoch_ = incoming;
    return result;
  }

  template <typename Loop>
  StmtPtr VisitLoop(const Loop& op) {
    if (analysis_.has_domains && analysis_.loops_with_barriers.count(op.get())) ++epoch_;
    return WithIsolatedAnchors([&] { return IRMutator::VisitStmt_(op); });
  }

  bool Merge(const SessionSite& site) {
    if (!site.result || !site.window || (!site.group && analysis_.has_domains)) {
      if (analysis_.has_domains) ++epoch_;
      return false;
    }
    SessionKey key{epoch_, site.group, site.group ? nullptr : site.window};
    auto [anchor, inserted] = anchors_.emplace(key, site.result);
    if (inserted) {
      added_keys_.push_back(key);
      return false;
    }
    const auto& owner = anchor->second;
    if (analysis_.IsConfigured(owner) || analysis_.IsConfigured(site.result)) {
      views_.Share(owner, site.result, analysis_.FunctionName());
      return false;  // Replace both sites with policy views after the full walk.
    }
    subst_->emplace(site.result.get(), owner);
    return true;
  }

  size_t epoch_ = 0;
  std::unordered_map<SessionKey, VarPtr, SessionKeyHash> anchors_;
  std::vector<SessionKey> added_keys_;
  SessionViews views_;
  std::unordered_map<const Var*, VarPtr>* subst_;
  const SessionMergeAnalysis& analysis_;
};

// Resolve scratch on the final physical sessions. A post identifies its
// owner by SSA identity, even through aliases or URMA policy views.
class SessionScratch : public IRMutator {
 public:
  ExprPtr ForSession(const AsyncHandleDefinitions::Definition& physical, const Span& span) {
    const auto builder = As<Call>(physical.value);
    if (!IsOp(builder, "pld.system.make_session")) return nullptr;
    // An explicit RDMA allocation or a previously materialized session.
    if (builder->args_.size() == 2) return builder->args_[1];
    const auto owner = AsVarLike(physical.identity);
    INTERNAL_CHECK_SPAN(owner, span) << "Async submission requires a physical session variable";
    auto [it, inserted] = allocations_.try_emplace(owner.get());
    if (inserted) it->second = Allocate(builder);
    return it->second->var_;
  }

  StmtPtr Bind(const StmtPtr& body, bool has_implicit_rdma) {
    return allocations_.empty() && !has_implicit_rdma ? body : VisitStmt(body);
  }

 private:
  static AssignStmtPtr Allocate(const CallPtr& builder) {
    const auto& loc = builder->span_;
    const bool rdma = IsRdmaSession(builder);
    const auto bytes = rdma ? kRdmaScratchBytes : kUrmaWqeScratchBytes;
    auto dim = [&](int64_t n) { return std::make_shared<ConstInt>(n, DataType::INDEX, loc); };
    auto shape = tile_conversion_utils::MakeShapeTuple({dim(1), dim(bytes)}, loc);
    auto create = OpRegistry::GetInstance().Create(
        "tile.create", {shape}, {{"dtype", DataType::UINT8}, {"target_memory", MemorySpace::Vec}}, loc);
    auto tile = std::make_shared<Var>(rdma ? "rdma_scratch" : "urma_wqe_scratch", create->GetType(), loc);
    return std::make_shared<AssignStmt>(tile, create, loc);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    return BindConstructor(op, As<Call>(op->value_), op->var_.get());
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    return BindConstructor(op, As<Call>(op->expr_), nullptr);
  }

  StmtPtr BindConstructor(const StmtPtr& stmt, const CallPtr& call, const Var* owner) const {
    if (!IsOp(call, "pld.system.make_session") || call->args_.size() != 1) return stmt;
    const auto it = allocations_.find(owner);
    // RDMA reads metadata during construction, even when the handle is
    // discarded. URMA only needs WQE storage when a transfer uses the queue.
    if (it == allocations_.end() && !IsRdmaSession(call)) return stmt;
    auto allocation = it == allocations_.end() ? Allocate(call) : it->second;
    auto builder = MutableCopy(call);
    builder->args_.push_back(allocation->var_);
    // Keep allocation and construction together in the original branch or loop.
    StmtPtr bound;
    if (auto assign = As<AssignStmt>(stmt)) {
      auto updated = MutableCopy(assign);
      updated->value_ = std::move(builder);
      bound = updated;
    } else {
      auto updated = MutableCopy(As<EvalStmt>(stmt));
      updated->expr_ = std::move(builder);
      bound = updated;
    }
    return SeqStmts::Flatten({allocation, bound}, stmt->span_);
  }

  std::unordered_map<const Var*, AssignStmtPtr> allocations_;
};

/**
 * @brief Stage 2 — bind each submission and each completion to the session that carries them.
 *
 * Two jobs, both of which answer "which session does this statement act on", and both of which
 * must see the session that *survived* the merge:
 *
 *  - **Completion mode.** `pto_ops_distributed.cpp` picks the native ISA route or the Simpler
 *    adapter route from `kAttrAsyncTransferCompletionMode` and `INTERNAL_CHECK`s when it is
 *    absent, so every event-returning transfer in an InCore body must carry it. The mode
 *    records whether the event is consumed by `defer_wait_event` — the adapter accumulates and
 *    registers on the shared `pto::comm::AsyncSession&` — or by `wait_event`, where the ISA
 *    submits using the policy on the current session.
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

  StmtPtr Bind(const StmtPtr& body, bool has_implicit_rdma) {
    return scratch_.Bind(VisitStmt(body), has_implicit_rdma);
  }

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
    auto args = call->args_;
    // Tensor form is also accepted by this standalone pass. Only tile posts
    // carry workspace operands for InitMemRef and the downstream planners.
    if (IsTileEventTransfer(call)) {
      const auto physical = definitions_.PhysicalSession(args[session_index]);
      if (auto tile = scratch_.ForSession(physical, call->span_)) {
        INTERNAL_CHECK_SPAN(args.size() == 4 || args.size() == 5, call->span_)
            << "Expected (dst, peer, src, session[, scratch])";
        args.resize(5);
        args[4] = std::move(tile);
      }
    }
    return std::make_shared<Call>(call->op_, std::move(args), call->kwargs_, std::move(attrs),
                                  call->GetType(), call->span_);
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

  SessionScratch scratch_;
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

      // Check the authored handles first, even without pass verification.
      // Substitution could otherwise turn wait_event(e, wrong) into a valid pair.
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

      SessionMergeAnalysis collector(origins, workspaces, *func, definitions);
      collector.VisitStmt(body);
      std::unordered_map<const Var*, VarPtr> subst;
      SessionMaterializer materializer(&subst, collector);
      body = materializer.Materialize(body);
      if (!subst.empty()) body = transform_utils::Substitute(body, subst);

      // Stage 2: bind consumers to the sessions that survived stage 1.
      if (has_submissions) {
        SessionConsumerBinder consumers(body, deferred);
        body = consumers.Bind(body, collector.has_implicit_rdma);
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
