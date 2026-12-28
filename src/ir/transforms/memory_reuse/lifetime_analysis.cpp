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

#include "pypto/ir/transforms/utils/lifetime_analysis.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/buffer_tuple_results.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/reserved_mat.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/memory_reuse/internal.h"
#include "src/ir/transforms/memory_reuse/storage.h"

namespace pypto {
namespace ir {
namespace {

/**
 * @brief Collect all Var nodes referenced in an expression.
 */
class VarUseCollector : public IRVisitor {
 public:
  std::set<VarPtr> used_vars;

  void VisitVarLike_(const VarPtr& var) override {
    used_vars.insert(var);
    IRVisitor::VisitVarLike_(var);
  }
};

// Storage liveness needs every reference. A declared value stays live only
// when its payload is read, including reads in computed operands and attrs.
class DeclaredReadCollector : public VarUseCollector {
 public:
  std::set<VarPtr> updates;
  CallPtr view_definition;

  void VisitExpr_(const IterArgPtr& arg) override { VisitVarLike_(arg); }

  void VisitExpr_(const CallPtr& call) override {
    auto& registry = OpRegistry::GetInstance();
    if (!call->op_ || !registry.IsRegistered(call->op_->name_)) return IRVisitor::VisitExpr_(call);
    const auto& entry = registry.GetEntry(call->op_->name_);
    if (entry.GetIRStage() != OpIRStage::Functional) return IRVisitor::VisitExpr_(call);
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const auto& arg = call->args_[i];
      if (auto var = AsVarLike(arg)) {
        // A named view forwards later reads to its producer. Building it
        // does not read the whole parent. Nested expressions still do.
        if (i == 0 && call == view_definition &&
            entry.GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::NoAccess) {
          continue;
        }
        const auto effect = entry.GetArgEffect(i, call->kwargs_);
        if (!ArgEffectReads(effect)) continue;
        if (ArgEffectWrites(effect)) {
          updates.insert(var);
          continue;
        }
      }
      VisitExpr(arg);
    }
    for (const auto& [key, value] : call->attrs_) {
      ForEachAttrExpr(value, [this](const ExprPtr& expr) { VisitExpr(expr); });
    }
  }
};

// A loop seeded with tile.create may carry a written value on later trips.
// Distinguish carries used only as current-slot destinations from those whose
// payload is observed, including through branch yields or the loop result.
class CarryReadCollector : public DeclaredReadCollector {
 public:
  std::set<VarPtr> Collect(const StmtPtr& body) {
    VisitStmt(body);
    // Loop yields can form cycles. Enqueue each value only on its first read.
    std::vector<VarPtr> pending(used_vars.begin(), used_vars.end());
    while (!pending.empty()) {
      const auto var = pending.back();
      pending.pop_back();
      const auto it = sources_.find(var);
      if (it == sources_.end()) continue;
      for (const auto& source : it->second) {
        if (used_vars.insert(source).second) pending.push_back(source);
      }
    }
    return std::move(used_vars);
  }

 private:
  std::map<VarPtr, std::vector<VarPtr>> sources_;

  // Renaming a value or passing it into a loop only forwards a later read.
  void VisitBinding(const VarPtr& result, const ExprPtr& value) {
    if (const auto source = AsVarLike(value)) {
      sources_[result].push_back(source);
    } else {
      VisitExpr(value);
    }
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    // Defer only a metadata view's source. The other operands and attributes
    // can read data, and a writeback produces a new value in the same slot.
    const auto call = As<Call>(op->value_);
    if (call && call->op_ && !call->args_.empty() &&
        op_predicates::IsBufferAliasingViewOp(call->op_->name_) &&
        OpRegistry::GetInstance().GetEntry(call->op_->name_).GetExecutionMemoryAccessEvidence() ==
            ExecutionMemoryAccessEvidence::NoAccess) {
      if (const auto source = AsVarLike(call->args_.front())) {
        sources_[op->var_].push_back(source);
        view_definition = call;
      }
    }
    VisitBinding(op->var_, op->value_);
    view_definition.reset();
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    VisitArm(op->then_body_, op->return_vars_);
    if (op->HasElse()) VisitArm(op->else_body_, op->return_vars_);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    if (const auto loop = As<WhileStmt>(op)) VisitExpr(loop->condition_);
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      const auto& arg = op->iter_args_[i];
      VisitBinding(arg, arg->initValue_);
      if (i < op->return_vars_.size()) sources_[op->return_vars_[i]].push_back(arg);
    }
    VisitArm(op->body_, op->iter_args_);
  }

  template <typename T>
  void VisitArm(const ControlFlowBodyPtr& body, const std::vector<T>& results) {
    VisitStmt(body->stmts_);
    for (size_t i = 0; i < body->yield_values_.size(); ++i) {
      const auto& value = body->yield_values_[i];
      if (i < results.size()) {
        VisitBinding(results[i], value);
      } else {
        VisitExpr(value);
      }
    }
  }
};

/**
 * @brief Full IR tree walker for lifetime analysis.
 *
 * Walks the entire IR tree (including nested control flow bodies) to
 * assign sequential order to all leaf statements and collect variable
 * definitions and uses.
 *
 * Two-phase design:
 *   Phase 1 (Analyze): Walk tree, assign orders, collect raw var uses, record loop boundaries.
 *   Phase 2 (ComputeEffectiveLastUse): For each var, extend lifetime to the end of any
 *           enclosing loop where the var is defined before the loop.
 */
class LifetimeAnalyzer : public IRVisitor {
 public:
  struct Result {
    std::vector<VarPtr> ordered_defs;        // TileType vars in definition order
    std::map<VarPtr, int> var_def_order;     // var -> def order
    std::map<VarPtr, int> var_last_use;      // var -> effective last use (with loop extension)
    std::map<VarPtr, StmtPtr> var_def_stmt;  // var -> defining AssignStmt (for op name extraction)
    // Phi families, keyed per (scf.if, return-slot): each family id groups one
    // phi return_var with its branch-local yield-sources (the same logical value
    // across mutually-exclusive paths), so they may always share a buffer.  A
    // var may belong to several families (e.g. a source yielded at >1 slot)
    // without those families merging, so we store a *set* of ids per var.
    std::map<const Var*, std::set<int>> phi_family_ids;
    std::vector<int> else_first_offsets;
    std::map<const Var*, LifetimeAnalysisResult::DeclaredValue> declared_uses;
  };

  Result Analyze(const StmtPtr& func_body, const std::vector<VarPtr>& entry_vars = {}) {
    // Function parameters have no defining AssignStmt. Seed Tile parameters at
    // the entry point so function-wide allocation planning includes their
    // MemRefs and body uses extend their lifetimes normally.
    for (const VarPtr& var : entry_vars) {
      const auto tile_type = As<TileType>(var->GetType());
      if (!tile_type || !tile_type->memref_.has_value()) continue;
      ordered_defs_.push_back(var);
      var_def_order_[var] = current_order_;
    }

    tuple_results_ = BufferTupleResults(func_body);
    function_body_ = func_body;
    // Phase 1: Walk IR tree
    if (func_body) {
      VisitStmt(func_body);
    }

    // Functional yield repair writes into the then window, even when it
    // belongs to a tile defined before the branch. Propagate reads back to
    // that owner before expanding branch-local alternatives. Reverse SSA
    // order also handles an earlier conditional result used as a destination.
    for (auto it = inherited_destinations_.rbegin(); it != inherited_destinations_.rend(); ++it) {
      auto read = var_raw_last_use_.find(it->first);
      if (read != var_raw_last_use_.end()) RecordRawUse(it->second, read->second);
    }

    // A phi's last read, including reads through loop carries, keeps each
    // possible branch-local buffer live. Expand the sources once per phi.
    for (const auto& [phi, sources] : phi_local_sources_) {
      const auto last_use = var_raw_last_use_.find(phi);
      if (last_use == var_raw_last_use_.end()) continue;
      for (const auto& source : sources) {
        RecordRawUse(source, last_use->second);
      }
    }

    // Keep Scaling live through function completion for asynchronous TPUSH control reads.
    for (const auto& var : ordered_defs_) {
      auto tile = As<TileType>(var->GetType());
      if (tile && tile->memory_space_ == MemorySpace::Scaling) {
        RecordRawUse(var, current_order_);
        if (!declared_bases_.empty()) RecordDeclaredUse(var, current_order_);
      }
    }

    // Phase 2: Apply loop-aware lifetime extension
    auto effective_last_use = ComputeEffectiveLastUse();

    std::partial_sum(branch_deltas_.begin(), branch_deltas_.end(), branch_deltas_.begin());
    auto declared_uses = FinishDeclaredUses();
    return {std::move(ordered_defs_), std::move(var_def_order_),  std::move(effective_last_use),
            std::move(var_def_stmt_), std::move(var_family_ids_), std::move(branch_deltas_),
            std::move(declared_uses)};
  }

 protected:
  // Container statements: recurse into children
  void VisitStmt_(const SeqStmtsPtr& op) override {
    for (const auto& stmt : op->stmts_) {
      VisitStmt(stmt);
    }
  }

  void VisitStmt_(const InCoreScopeStmtPtr& op) override { VisitStmt(op->body_); }
  void VisitStmt_(const ClusterScopeStmtPtr& op) override { VisitStmt(op->body_); }
  void VisitStmt_(const HierarchyScopeStmtPtr& op) override { VisitStmt(op->body_); }
  void VisitStmt_(const SpmdScopeStmtPtr& op) override { VisitStmt(op->body_); }

  // Leaf statements: assign order + collect defs/uses
  void VisitStmt_(const AssignStmtPtr& op) override {
    int order = current_order_++;
    if (auto base = GetExplicitAllocBase(op)) declared_bases_.insert(base.get());
    if (const auto tuple = tuple_results_.Get(op->var_)) {
      // Native multi-result writes happen together at the call, even when a
      // projection is delayed or unread. Never start a lifetime at projection.
      for (const auto& output : tuple->outputs) {
        ordered_defs_.push_back(output);
        var_def_order_[output] = order;
        var_def_stmt_[output] = op;
      }
    }

    // Record TileType variable definitions
    auto tile_type = As<TileType>(op->var_->GetType());
    if (tile_type && !tuple_results_.IsProjection(op)) {
      ordered_defs_.push_back(op->var_);
      var_def_order_[op->var_] = order;
      var_def_stmt_[op->var_] = op;
    }
    if (tile_type && !declared_bases_.empty()) TrackDeclaredValue(op);

    // Collect variable uses from value expression (for ALL AssignStmt)
    const bool forwards_reads = tile_type && declared_origins_.count(op->var_);
    CollectUsesFromExpr(op->value_, order, forwards_reads);
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    int order = current_order_++;
    CollectUsesFromExpr(op->expr_, order);
  }

  void VisitStmt_(const SimtLaunchStmtPtr& op) override {
    const int order = current_order_++;
    for (const auto& dim : op->block_dims_) CollectUsesFromExpr(dim, order);
    for (const auto& arg : op->args_) CollectUsesFromExpr(arg, order);
    for (const auto& result : op->results_) {
      if (!As<TileType>(result->GetType())) continue;
      // The seed and result share one allocation. Tracking both SSA values
      // extends its lifetime through later consumers and loop backedges.
      ordered_defs_.push_back(result);
      var_def_order_[result] = order;
      var_def_stmt_[result] = op;
    }
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& op) override {
    VisitStmt(op->stmts_);
    if (op->yield_values_.empty()) return;
    CollectUsesFromValues(op->yield_values_);
  }

  void VisitStmt_(const ReturnStmtPtr& op) override { CollectUsesFromValues(op->value_); }

  // Control flow: recurse into bodies with scope tracking
  void VisitStmt_(const IfStmtPtr& op) override {
    // Visit condition uses at the current order point (before branches)
    CollectUsesFromExpr(op->condition_, current_order_);

    // Visit then body first, else body second (sequential ordering), recording
    // each branch's order range so we can tell branch-local yield-sources apart.
    int then_start = current_order_;
    const int initial_shift = BranchDelta(then_start);
    const auto guard = declared_bases_.empty() ? std::nullopt : GetStageGuard(op->condition_);
    if (guard) active_stages_[guard->selector].push_back(guard->stage);
    VisitControlFlowBody(op->then_body_);
    if (guard) active_stages_.at(guard->selector).pop_back();
    ClipBranchTransferReads(op->then_body_);
    int then_end = current_order_ - 1;
    int else_start = -1;
    int else_end = -1;
    if (op->HasElse()) {
      else_start = current_order_;
      VisitControlFlowBody(op->else_body_);
      ClipBranchTransferReads(op->else_body_);
      else_end = current_order_ - 1;
      // Swapping the arms shifts each then point by the else length and each
      // else point back by the then length. Range updates compose for nested
      // branches; the prefix sum in Analyze recovers all offsets in one pass.
      const int then_size = else_start - then_start;
      const int else_size = current_order_ - else_start;
      branch_deltas_.resize(current_order_ + 1);
      branch_deltas_[then_start] += else_size;
      branch_deltas_[else_start] -= then_size + else_size;
      branch_deltas_[current_order_] += then_size;
    }

    // An scf.if return_var (phi) is NOT itself a tracked def -- it is materialized
    // by YieldFixup into a branch yield-source's buffer downstream, and tracking
    // it here would perturb that lowering.  But reads of the phi *after* the if
    // keep that buffer live; if we drop them (RecordRawUse early-returns on
    // untracked vars), the buffer's live range collapses at the yield and a later
    // temporary is packed onto the still-live phi value (merge_norm mi/li/oi,
    // #1821).  So we redirect the phi's reads onto its *branch-local* yield-
    // sources (the tiles actually holding the value), recorded in
    // `phi_local_sources_`. An inherited then destination outside the branch
    // must also stay live, without any exemption for mutually exclusive arms.
    //
    // Extending both branch sources to the phi's last read makes the two
    // mutually-exclusive sources overlap, so we also tag them with a fresh
    // per-slot family id; the reuse packer exempts intra-family pairs from the
    // interference check.  Ids are *per return slot* (not a transitive union): a
    // source shared across slots joins several families without merging them, so
    // two distinct phi results are never exempted.
    auto then_yield = op->then_body_;
    auto else_yield = op->else_body_;
    auto branch_local = [this](const VarPtr& v, int start, int end) {
      if (start < 0) return false;
      auto it = var_def_order_.find(v);
      return it != var_def_order_.end() && it->second >= start && it->second <= end;
    };
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto& rv = op->return_vars_[i];
      auto tile_type = As<TileType>(rv->GetType());
      if (!tile_type || !tile_type->memref_.has_value()) continue;
      auto yield_value = [&](const ControlFlowBodyPtr& yield) -> VarPtr {
        if (!yield || i >= yield->yield_values_.size()) return nullptr;
        return AsVarLike(yield->yield_values_[i]);
      };
      const auto then_value = yield_value(then_yield);
      const auto else_value = yield_value(else_yield);
      TrackDeclaredJoin(rv, then_start, initial_shift);
      // Test the yielded values before resolving storage. A loop result can
      // share its initializer's slot without sharing its handle semantics.
      if (declared_joins_.count(rv) && SharesAddress(then_value, tile_type) &&
          SharesAddress(else_value, tile_type) && IsHandle(else_value)) {
        if (IsHandle(then_value)) {
          handle_joins_.insert(rv);
        } else if (guard) {
          guarded_payloads_.emplace(rv, *guard);
        }
      }
      const auto then_carrier = ResolveStorageCarrier(then_value);
      const auto else_carrier = ResolveStorageCarrier(else_value);
      if (then_carrier && then_carrier == else_carrier) {
        // Both arms forward existing storage. Preserve that owner without
        // granting the outside value a branch-local sharing exemption.
        storage_carriers_[rv] = then_carrier;
        continue;
      }
      if (then_carrier && tile_type->GetMemorySpace() == MemorySpace::Vec &&
          !branch_local(then_carrier, then_start, then_end)) {
        inherited_destinations_.emplace_back(rv, then_carrier);
        // Keep this phi observable by RecordRawUse and loop forwarding even
        // when neither source is local to the branch.
        phi_local_sources_.try_emplace(rv);
      }
      int family_id = next_family_id_++;
      std::vector<VarPtr> local_sources;
      // Flatten a nested-if phi source down to its terminal tracked tiles, and
      // tag THOSE with this (outer) slot's family id -- otherwise the terminals
      // only carry the inner slot's id and `overlap_blocks_sharing` (which sees
      // terminal vars, not the untracked phi wrapper) would reject safe nested
      // mutually-exclusive sharing.
      auto add_source = [&](const VarPtr& carrier, int start, int end) {
        if (!carrier) return;
        auto add_local = [&](const VarPtr& source) {
          if (!branch_local(source, start, end)) return;
          if (var_family_ids_[source.get()].insert(family_id).second) local_sources.push_back(source);
        };
        auto phi = phi_local_sources_.find(carrier);
        if (phi == phi_local_sources_.end()) {
          add_local(carrier);
        } else {
          for (const auto& source : phi->second) add_local(source);
        }
      };
      add_source(then_carrier, then_start, then_end);
      add_source(else_carrier, else_start, else_end);
      if (!local_sources.empty()) {
        var_family_ids_[rv.get()].insert(family_id);
        phi_local_sources_[rv] = std::move(local_sources);
      }
    }
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    const auto while_loop = As<WhileStmt>(op);
    ProcessLoopBody(op->iter_args_, op->return_vars_, op->body_,
                    while_loop ? while_loop->condition_ : nullptr,
                    !declared_bases_.empty() && memory_reuse::LoopMayExecute(op, true));
  }

 private:
  int current_order_ = 0;

  // Loop boundaries recorded during Phase 1
  struct LoopBoundary {
    int start_order;
    int end_order;
  };
  std::vector<LoopBoundary> loop_scopes_;

  // Keep the original value identities for declared writes only. An alias
  // names one writer, never every value sharing that writer's allocation.
  std::set<const Var*> declared_bases_;
  std::map<VarPtr, VarPtr> declared_origins_;
  // A carry observes a fresh value at each loop entry. Its use still checks
  // later writes in that iteration, but cannot extend the initializer through
  // the backedge as an invariant read would.
  struct Carry {
    VarPtr owner;
    size_t first_inner_loop;
  };
  std::map<VarPtr, Carry> declared_carries_;
  StmtPtr function_body_;
  std::optional<std::set<VarPtr>> carry_reads_;
  struct DeclaredUse {
    int point;
    std::optional<size_t> loop;
    VarPtr view;
  };
  struct RepeatingLoop {
    int start;
    int end;
    int local_shift;
  };
  std::map<VarPtr, std::vector<DeclaredUse>> declared_uses_;
  std::map<VarPtr, RepeatingLoop> declared_joins_;
  std::set<VarPtr> handle_joins_;
  // Unrolled stages often test (step // group) % count against distinct
  // constants. Keep the SSA index and both divisors in the selector key.
  using StageSelector = std::tuple<VarPtr, int64_t, int64_t>;
  struct StageGuard {
    StageSelector selector;
    int64_t stage;
  };
  std::map<StageSelector, std::vector<int64_t>> active_stages_;
  std::map<VarPtr, StageGuard> guarded_payloads_;
  std::vector<RepeatingLoop> repeating_loops_;
  std::vector<size_t> active_loops_;

  // Variable tracking (Phase 1)
  std::vector<VarPtr> ordered_defs_;
  BufferTupleResults tuple_results_;
  std::map<VarPtr, int> var_def_order_;
  std::map<VarPtr, int> var_raw_last_use_;  // Raw last use (without loop extension)
  std::map<VarPtr, StmtPtr> var_def_stmt_;

  // An IterArg and its loop return share the initializer's storage, including
  // on zero-trip loops. An if with identical arm carriers likewise forwards
  // storage. Resolve these bindings at registration so a use reaches its
  // tracked tile or divergent phi in one lookup.
  std::map<VarPtr, VarPtr> storage_carriers_;
  std::vector<std::pair<VarPtr, VarPtr>> inherited_destinations_;

  // Per-slot phi families: var -> set of family ids (see VisitStmt_(IfStmtPtr)).
  std::map<const Var*, std::set<int>> var_family_ids_;
  int next_family_id_ = 0;
  std::vector<int> branch_deltas_;

  // scf.if phi return_var -> terminal tracked tiles from its branch-local
  // yields. Phi and carry bindings themselves have no allocation interval.
  std::map<VarPtr, std::vector<VarPtr>> phi_local_sources_;

  void CollectUsesFromExpr(const ExprPtr& expr, int use_order, bool forwards_reads = false) {
    if (!expr) return;
    VarUseCollector collector;
    collector.VisitExpr(expr);
    for (const auto& var : collector.used_vars) {
      RecordRawUse(var, use_order);
    }
    if (!declared_bases_.empty()) {
      // An IterArg read observes the current value. The initializer is read
      // separately at loop entry, not again on every carried use.
      DeclaredReadCollector direct;
      if (forwards_reads) direct.view_definition = As<Call>(expr);
      direct.VisitExpr(expr);
      // A bare assignment, loop initializer or yield forwards a handle.
      for (const auto& var : direct.used_vars) RecordDeclaredUse(var, use_order, var == expr);
      for (const auto& var : direct.updates) RecordDeclaredUse(var, use_order, true);
    }
  }

  void CollectUsesFromValues(const std::vector<ExprPtr>& values) {
    int order = current_order_++;
    for (const auto& val : values) {
      CollectUsesFromExpr(val, order);
    }
  }

  void ProcessLoopBody(const std::vector<IterArgPtr>& iter_args, const std::vector<VarPtr>& return_vars,
                       const ControlFlowBodyPtr& body, const ExprPtr& condition, bool repeats) {
    for (size_t i = 0; i < iter_args.size(); ++i) {
      const auto& iter_arg = iter_args[i];
      if (iter_arg->initValue_) {
        CollectUsesFromExpr(iter_arg->initValue_, current_order_);
      }
      if (!As<TileType>(iter_arg->GetType())) continue;
      auto carrier = ResolveStorageCarrier(AsVarLike(iter_arg->initValue_));
      if (!carrier || (var_def_order_.count(carrier) == 0 && phi_local_sources_.count(carrier) == 0)) {
        continue;
      }
      storage_carriers_[iter_arg] = carrier;
      if (i < return_vars.size()) storage_carriers_[return_vars[i]] = carrier;
      if (!declared_bases_.empty()) {
        auto owner = DeclaredOrigin(AsVarLike(iter_arg->initValue_));
        const auto previous = declared_carries_.find(owner);
        if (previous != declared_carries_.end()) owner = previous->second.owner;
        // Nested loops may begin at the same statement. Distinguish their
        // backedges by lexical scope, not the first statement number.
        declared_carries_[iter_arg] = {owner, repeating_loops_.size() + (repeats ? 1 : 0)};
      }
    }
    int loop_start = current_order_;
    const int initial_shift = BranchDelta(loop_start);
    const size_t loop_index = repeating_loops_.size();
    if (repeats) {
      active_loops_.push_back(loop_index);
      repeating_loops_.push_back({loop_start, 0, 0});
    }
    // A while condition observes the carry at the loop header on each trip.
    CollectUsesFromExpr(condition, loop_start);
    VisitControlFlowBody(body);
    if (repeats) {
      active_loops_.pop_back();
      repeating_loops_[loop_index] = {loop_start, current_order_, BranchDelta(loop_start) - initial_shift};
    }
    if (!declared_bases_.empty()) {
      for (const auto& result : return_vars) TrackDeclaredJoin(result, loop_start, initial_shift);
    }
    int loop_end = current_order_ - 1;
    loop_scopes_.push_back({loop_start, loop_end});
  }

  int BranchDelta(int point) const {
    return static_cast<size_t>(point) < branch_deltas_.size() ? branch_deltas_[point] : 0;
  }

  VarPtr DeclaredOrigin(const VarPtr& var) const {
    const auto it = declared_origins_.find(var);
    return it == declared_origins_.end() ? var : it->second;
  }

  // A yield may still require a transfer into the result's physical slot.
  // Anchor uses at the join and never treat the join itself as a new write.
  // This is independent of whether YieldFixup has already materialized it.
  void TrackDeclaredJoin(const VarPtr& result, int start, int initial_shift) {
    if (declared_bases_.empty()) return;
    const auto tile = GetTileTypeWithMemRef(result->GetType());
    if (!tile || !declared_bases_.count(GetDefinedMemRef(tile)->base_.get())) return;
    declared_joins_[result] = {start, current_order_, BranchDelta(start) - initial_shift};
  }

  // YieldFixup may copy overlapping sibling slices separately. When all
  // copies in a terminal run read unchanged source bytes and agree on every
  // overlapping destination byte, the yield observes the same value as
  // immediately after its own copy. Keep all actual writes and source reads.
  void ClipBranchTransferReads(const ControlFlowBodyPtr& body) {
    if (declared_bases_.empty() || body->yield_values_.empty()) return;
    std::set<VarPtr> yielded;
    for (const auto& value : body->yield_values_) yielded.insert(AsVarLike(value));
    const auto& stmts = body->stmts_->stmts_;
    using Slot = std::pair<const Var*, int64_t>;
    const auto static_slot = [](const MemRefPtr& ref) -> std::optional<Slot> {
      if (ref->slot_count_ == 1) return Slot{ref->base_.get(), 0};
      const auto slot = ref->slot_index_ ? As<ConstInt>(*ref->slot_index_) : nullptr;
      if (!slot) return std::nullopt;
      return Slot{ref->base_.get(), slot->value_};
    };
    std::map<Slot, std::pair<VarPtr, VarPtr>> last_copies;
    std::map<Slot, int> next_write;
    for (auto it = stmts.rbegin(); it != stmts.rend(); ++it) {
      const auto assign = As<AssignStmt>(*it);
      if (!assign || !yielded.count(assign->var_)) break;
      const auto call = As<Call>(assign->value_);
      if (!call || !IsOp(call, "tile.move") || call->args_.size() != 1 || call->kwargs_.size() != 1) break;
      const auto source = AsVarLike(call->args_[0]);
      const auto src = source ? GetTileTypeWithMemRef(source->GetType()) : nullptr;
      const auto dst = GetTileTypeWithMemRef(assign->var_->GetType());
      if (!memory_reuse::SameKnownTileMemorySpace(src, dst) || src->GetMemorySpace() != MemorySpace::Vec ||
          src->dtype_ != dst->dtype_) {
        break;
      }
      const auto before = tile_view_semantics::GetEffectiveTileView(*src);
      const auto after = tile_view_semantics::GetEffectiveTileView(*dst);
      if (before.blayout != TileLayout::row_major || before.slayout != TileLayout::none_box ||
          before.blayout != after.blayout || before.slayout != after.slayout) {
        break;
      }
      const auto from = GetDefinedMemRef(src);
      const auto to = GetDefinedMemRef(dst);
      if (!declared_bases_.count(to->base_.get())) break;
      const auto input = static_slot(from);
      const auto output = static_slot(to);
      if (!input || !output || input == output) break;
      const auto [last, inserted] = last_copies.try_emplace(*output, source, assign->var_);
      next_write[*output] = var_def_order_.at(assign->var_);
      if (inserted) continue;
      const auto& [last_source, last_target] = last->second;
      // Another group may write the source slot after its final reader,
      // as in a swap with one side saved in a scratch allocation.
      const auto clobber = next_write.find(*input);
      if (clobber != next_write.end() && clobber->second < var_def_order_.at(last_target)) break;
      if (!memory_reuse::CopiesAgreeOnOverlap(source, assign->var_, last_source, last_target)) break;
      const auto found = declared_uses_.find(assign->var_);
      if (found == declared_uses_.end() || found->second.empty()) break;
      for (auto use = found->second.rbegin(); use != found->second.rend(); ++use) {
        if (use->point != current_order_ - 1 || use->view != assign->var_) break;
        use->point = var_def_order_.at(assign->var_) + 1;
      }
    }
  }

  void TrackDeclaredValue(const AssignStmtPtr& stmt) {
    const auto tile = GetTileTypeWithMemRef(stmt->var_->GetType());
    if (!tile || !declared_bases_.count(GetDefinedMemRef(tile)->base_.get())) return;
    const auto source = AsVarLike(op_predicates::GetBufferAliasSource(stmt->value_));
    if (!source) {
      declared_uses_.try_emplace(stmt->var_);
      return;
    }
    // A writeback has the source's storage but creates a new logical value.
    // Its subsequent users must not keep the previous write alive.
    if (const auto call = As<Call>(stmt->value_)) {
      const auto index = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size()).value_or(0);
      const auto& entry = OpRegistry::GetInstance().GetEntry(call->op_->name_);
      // Padding a producer preserves its valid data. A narrower view's
      // padding, however, may cover valid elements of the original tile.
      const bool preserves_data = IsOp(call, "tile.fillpad_inplace") && source == DeclaredOrigin(source) &&
                                  !IsOp(DeclaredDefinitionCall(source), "tile.create");
      if (ArgEffectWrites(entry.GetArgEffect(index, call->kwargs_)) && !preserves_data) {
        declared_uses_.try_emplace(stmt->var_);
        return;
      }
    }
    declared_origins_[stmt->var_] = DeclaredOrigin(source);
  }

  void RecordDeclaredUse(const VarPtr& var, int point, bool current_slot = false) {
    const auto origin = DeclaredOrigin(var);
    const auto carry = declared_carries_.find(origin);
    const auto owner = carry == declared_carries_.end() ? origin : carry->second.owner;
    if (!owner) return;
    const auto tile = GetTileTypeWithMemRef(owner->GetType());
    if (!tile || !declared_bases_.count(GetDefinedMemRef(tile)->base_.get())) return;
    // A created handle has no initial payload to preserve when forwarded
    // or updated. A direct consumer of the old destination still needs it.
    if (current_slot && (IsHandle(var) || ForwardsHandleOnThisPath(origin))) return;
    const auto join = declared_joins_.find(owner);
    const auto def = var_def_order_.find(owner);
    if (def == var_def_order_.end() && join == declared_joins_.end()) return;
    // The earliest active repeating loop starting after this write encloses
    // every later active loop. Its post-body boundary is the largest end.
    const int definition = join == declared_joins_.end() ? def->second : join->second.end - 1;
    const auto loop =
        carry == declared_carries_.end()
            ? std::upper_bound(active_loops_.begin(), active_loops_.end(), definition,
                               [&](int point, size_t id) { return point < repeating_loops_[id].start; })
            : std::lower_bound(active_loops_.begin(), active_loops_.end(), carry->second.first_inner_loop);
    const auto index = loop == active_loops_.end() ? std::nullopt : std::make_optional(*loop);
    declared_uses_[owner].push_back({point, index, var});
  }

  static std::optional<StageGuard> GetStageGuard(const ExprPtr& condition) {
    const auto eq = As<Eq>(condition);
    const auto stage = eq ? As<ConstInt>(eq->right_) : nullptr;
    const auto mod = eq ? As<FloorMod>(eq->left_) : nullptr;
    const auto count = mod ? As<ConstInt>(mod->right_) : nullptr;
    if (!stage || !count || count->value_ <= 0 || GetScalarDtype(mod) != DataType::INDEX) {
      return std::nullopt;
    }
    const auto div = As<FloorDiv>(mod->left_);
    const auto group = div ? As<ConstInt>(div->right_) : nullptr;
    if (div && (!group || group->value_ <= 0 || GetScalarDtype(div) != DataType::INDEX)) {
      return std::nullopt;
    }
    const auto index = AsVarLike(div ? div->left_ : mod->left_);
    if (!index || GetScalarDtype(index) != DataType::INDEX) return std::nullopt;
    return StageGuard{{index, group ? group->value_ : 1, count->value_}, stage->value_};
  }

  // Only the then arm wrote a payload. A later, mutually exclusive stage
  // necessarily sees the else arm's handle. Outside that arm the payload
  // remains live through every forwarding use.
  bool ForwardsHandleOnThisPath(const VarPtr& owner) const {
    const auto guard = guarded_payloads_.find(owner);
    if (guard == guarded_payloads_.end()) return false;
    const auto& stages = active_stages_.at(guard->second.selector);
    return !stages.empty() && stages.back() != guard->second.stage;
  }

  bool IsHandle(const VarPtr& source) {
    const auto origin = DeclaredOrigin(source);
    const auto carry = declared_carries_.find(origin);
    const auto owner = carry == declared_carries_.end() ? origin : carry->second.owner;
    if (!handle_joins_.count(owner) && !IsOp(DeclaredDefinitionCall(owner), "tile.create")) return false;
    if (carry == declared_carries_.end()) return true;
    if (!carry_reads_) carry_reads_ = CarryReadCollector().Collect(function_body_);
    return !carry_reads_->count(origin);
  }

  static bool SharesAddress(const VarPtr& source, const TileTypePtr& result) {
    const auto tile = source ? GetTileTypeWithMemRef(source->GetType()) : nullptr;
    return tile &&
           CompareBaseAddress(GetDefinedMemRef(tile), GetDefinedMemRef(result)) == AddressRelation::kSame;
  }

  CallPtr DeclaredDefinitionCall(const VarPtr& var) const {
    const auto def = var_def_stmt_.find(var);
    if (def == var_def_stmt_.end()) return nullptr;
    const auto assign = As<AssignStmt>(def->second);
    return assign ? As<Call>(assign->value_) : nullptr;
  }

  std::map<const Var*, LifetimeAnalysisResult::DeclaredValue> FinishDeclaredUses() const {
    std::map<const Var*, LifetimeAnalysisResult::DeclaredValue> result;
    for (const auto& [writer, uses] : declared_uses_) {
      auto& value = result[writer.get()];
      value.writer = writer;
      const auto join = declared_joins_.find(writer);
      value.is_write = false;
      if (join == declared_joins_.end()) {
        const auto call = DeclaredDefinitionCall(writer);
        value.is_write = !IsOp(call, "tile.create");
        if (IsOp(call, "tile.assemble")) value.assemble = call;
        const int point = var_def_order_.at(writer);
        const auto tile = As<TileType>(writer->GetType());
        const int shift = tile->memory_space_ == MemorySpace::Scaling ? 0 : BranchDelta(point);
        value.definition = {point, point + shift};
      } else {
        const auto& region = join->second;
        const int last = region.end - 1;
        value.definition = {last, last + BranchDelta(region.start) - region.local_shift};
      }
      auto& ends = value.uses;
      for (const auto& use : uses) {
        if (!use.loop) {
          ends.push_back({use.point, use.point + BranchDelta(use.point), use.view});
          continue;
        }
        // The end is exclusive. Remove shifts introduced inside the loop
        // itself, leaving only the enclosing branches' displacement.
        const auto& loop = repeating_loops_[*use.loop];
        ends.push_back({loop.end, loop.end + BranchDelta(loop.start) - loop.local_shift, use.view});
      }
    }
    return result;
  }

  [[nodiscard]] VarPtr ResolveStorageCarrier(const VarPtr& var) const {
    auto carrier = storage_carriers_.find(var);
    return carrier == storage_carriers_.end() ? var : carrier->second;
  }

  void RecordRawUse(const VarPtr& var, int use_order) {
    auto target = ResolveStorageCarrier(var);
    if (var_def_order_.count(target) == 0 && phi_local_sources_.count(target) == 0) {
      return;
    }
    // operator[] default-inserts 0 for missing keys; use_order is always >= 0.
    var_raw_last_use_[target] = std::max(var_raw_last_use_[target], use_order);
  }

  /**
   * @brief Phase 2: Compute effective last use with loop-aware extension.
   *
   * For each variable, if it's used inside a loop body and defined before
   * that loop, extend its lifetime to the end of the loop. This handles
   * the case where the loop re-executes and the variable is needed again.
   */
  [[nodiscard]] std::map<VarPtr, int> ComputeEffectiveLastUse() const {
    std::map<VarPtr, int> effective;

    for (const auto& var : ordered_defs_) {
      int def_order = var_def_order_.at(var);
      int raw_last = var_raw_last_use_.count(var) ? var_raw_last_use_.at(var) : def_order;
      int extended = raw_last;

      // Check all loop scopes: if var is defined before the loop and
      // has any use inside the loop [start, end], extend to loop end.
      for (const auto& loop : loop_scopes_) {
        if (def_order < loop.start_order && raw_last >= loop.start_order) {
          // Variable is defined before loop and used inside it
          extended = std::max(extended, loop.end_order);
        }
      }

      effective[var] = extended;
    }

    return effective;
  }
};

/**
 * @brief Compute lifetime intervals by walking the full IR tree.
 *
 * Walks ALL statements
 * including those inside nested control flow (IfStmt/ForStmt/WhileStmt bodies).
 */
LifetimeAnalysisResult AnalyzeAllocationLifetimesImpl(const StmtPtr& func_body,
                                                      const std::vector<VarPtr>& entry_vars = {}) {
  std::vector<LifetimeInterval> lifetimes;

  // Step 1: Walk full IR tree to collect variable defs, uses, and ordering
  LifetimeAnalyzer analyzer;
  auto result = analyzer.Analyze(func_body, entry_vars);

  if (result.ordered_defs.empty()) {
    return {lifetimes, {}};
  }
  const auto allocation_sizes = memref_collectors::CollectAllocSizes(func_body);
  const auto reserved = cross_core_pipe::CollectReservedMatBases(func_body);
  // Single-slot pinned or cross-core shared allocations may be sized larger than
  // any local member (e.g. from slot_bytes or a peer kernel's tile), so
  // SpaceFootprint must honor their alloc statement capacity just like multi-slot
  // pools. Ordinary single-slot allocations keep member-driven sizing.
  std::set<const Var*> reserved_capacity_bases;
  auto collect_reserved_base = [&](const StmtPtr& stmt) {
    auto [assign, call] = MatchAllocStmt(stmt);
    if (!call || !assign || !assign->var_) return;
    if (call->GetKwarg<bool>("pinned", false) || !call->GetKwarg<std::string>("shared_id", "").empty()) {
      reserved_capacity_bases.insert(assign->var_.get());
    }
  };
  if (const auto top_level = As<SeqStmts>(func_body)) {
    for (const auto& stmt : top_level->stmts_) collect_reserved_base(stmt);
  } else {
    collect_reserved_base(func_body);
  }

  // Step 2: Build MemRef sharing groups (keyed by base_ Ptr identity)
  std::map<const Var*, std::vector<VarPtr>> memref_groups;
  for (const auto& var : result.ordered_defs) {
    auto tile_type = As<TileType>(var->GetType());
    if (tile_type && tile_type->memref_.has_value()) {
      const Var* base_ptr = tile_type->memref_.value()->base_.get();
      memref_groups[base_ptr].push_back(var);
    }
  }

  std::map<VarPtr, std::vector<VarPtr>> var_sharing_groups;
  for (const auto& [base_ptr, vars] : memref_groups) {
    if (vars.size() > 1) {
      for (const auto& var : vars) {
        var_sharing_groups[var] = vars;
      }
      LOG_DEBUG << "MemRef sharing group: " << vars.size() << " variables share same MemRef";
    }
  }

  // Step 3: Compute lifetime intervals (with MemRef sharing group merging)
  std::set<VarPtr> processed_vars;

  // Pipeline-stage membership per interval representative (parsed once from the
  // defining Call's pipeline_membership attr, set by LowerPipelineLoops), plus
  // the subset whose defining op is a load (vs compute).
  std::map<const Var*, std::vector<std::pair<int32_t, int32_t>>> pipeline_membership;
  std::set<const Var*> pipeline_load_tiles;
  std::set<const Var*> subrange_unsafe_groups;

  for (const auto& var : result.ordered_defs) {
    if (processed_vars.count(var)) {
      continue;
    }

    auto tile_type = As<TileType>(var->GetType());
    if (!tile_type || !tile_type->memref_.has_value()) {
      continue;
    }

    if (reserved.count((*tile_type->memref_)->base_.get())) continue;
    std::vector<VarPtr> sharing_group;
    if (var_sharing_groups.count(var)) {
      sharing_group = var_sharing_groups[var];
    } else {
      sharing_group = {var};
    }

    // Compute MERGED lifetime for all variables in the sharing group
    int min_def_point = INT_MAX;
    int max_last_use = INT_MIN;
    bool has_slots = false;

    for (const auto& group_var : sharing_group) {
      int def_point = result.var_def_order.count(group_var) ? result.var_def_order.at(group_var) : 0;
      int last_use = result.var_last_use.count(group_var) ? result.var_last_use.at(group_var) : def_point;

      LOG_DEBUG << "Variable " << group_var->name_hint_ << " def=" << def_point << " last_use=" << last_use;

      min_def_point = std::min(min_def_point, def_point);
      max_last_use = std::max(max_last_use, last_use);
      const auto tile = GetTileTypeWithMemRef(group_var->GetType());
      has_slots |= tile && GetDefinedMemRef(tile)->slot_count_ > 1;
    }

    LifetimeInterval interval;
    interval.variable = sharing_group[0];
    interval.def_point = min_def_point;
    interval.last_use_point = max_last_use;
    auto representative_tile_type = As<TileType>(sharing_group[0]->GetType());
    INTERNAL_CHECK_SPAN(representative_tile_type != nullptr, sharing_group[0]->span_)
        << "Expected TileType for reuse interval";
    auto memory_space = representative_tile_type->GetMemorySpace();
    INTERNAL_CHECK_SPAN(memory_space.has_value(), sharing_group[0]->span_)
        << "TileType with MemRef must have memory_space for reuse analysis";
    interval.memory_space = *memory_space;
    interval.size = GetDefinedMemRef(representative_tile_type)->size_;
    // Reuse moves the complete allocation. Keep its capacity separate from
    // each slot's window size and from the author's pinned ownership contract.
    // Pinned and shared single-slot allocations also carry authoritative alloc
    // sizes that may exceed any single local member window.
    const Var* base = GetDefinedMemRef(representative_tile_type)->base_.get();
    if (has_slots || reserved_capacity_bases.count(base) > 0) {
      const auto capacity = allocation_sizes.find(base);
      if (capacity != allocation_sizes.end()) interval.size = std::max(interval.size, capacity->second);
    }

    // A direct dynamic tile.slice is lowered through pto.subview, which rebuilds
    // its runtime address from the source tile and slice operands. Every other
    // dynamic-offset member is unsafe for capacity-triggered subdivision:
    // reshape/reinterpret/transpose views have no offset operand, and an unknown
    // producer must fail closed. Mark the complete sharing group so the packer
    // can keep its whole memory space on the legacy layout. Restricting only
    // this interval is insufficient — subdividing other roots can make the
    // space fit and let this pre-existing dynamic address loss reach codegen.
    for (const auto& group_var : sharing_group) {
      auto member_memref = GetTypeMemRef(group_var->GetType());
      if (!member_memref.has_value() || !*member_memref || As<ConstInt>((*member_memref)->byte_offset_)) {
        continue;
      }
      auto dit = result.var_def_stmt.find(group_var);
      auto assign = dit != result.var_def_stmt.end() ? As<AssignStmt>(dit->second) : nullptr;
      auto call = assign ? As<Call>(assign->value_) : nullptr;
      if (!call || !IsOp(call, "tile.slice")) {
        subrange_unsafe_groups.insert(interval.variable.get());
        break;
      }
    }

    lifetimes.push_back(interval);

    // Record pipeline-stage membership for this interval's representative so the
    // reuse packer can forbid cross-stage coalescing. Every sharing-group member
    // is a tile of one pipeline clone and carries the same membership; take the
    // first non-empty one (views with no Call def simply contribute nothing).
    for (const auto& group_var : sharing_group) {
      auto dit = result.var_def_stmt.find(group_var);
      if (dit == result.var_def_stmt.end()) continue;
      auto assign = As<AssignStmt>(dit->second);
      if (!assign) continue;
      auto call = As<Call>(assign->value_);
      if (!call) continue;
      auto packed = call->GetAttr<std::string>(kPipelineMembershipAttr, std::string());
      if (!packed.empty()) {
        // Parse the membership string once here; the packer compares pre-parsed
        // vectors so it never re-parses in its O(N²) pairwise loop.
        pipeline_membership[interval.variable.get()] = ParsePipelineMembership(packed);
        if (IsOp(call, "tile.load") || IsOp(call, "tile.read")) {
          pipeline_load_tiles.insert(interval.variable.get());
        }
        break;
      }
    }

    for (const auto& group_var : sharing_group) {
      processed_vars.insert(group_var);
    }

    LOG_DEBUG << "Lifetime for sharing group (representative: " << sharing_group[0]->name_hint_
              << ", size: " << sharing_group.size() << "): [" << min_def_point << ", " << max_last_use << "]"
              << " space=" << static_cast<int>(interval.memory_space) << " size=" << interval.size;
  }

  // Per-var individual liveness (def + effective last use, including phi/loop
  // extension) for the packer's precise pairwise interference check.
  std::map<const Var*, std::pair<int, int>> var_liveness;
  for (const auto& [var, def_point] : result.var_def_order) {
    int last_use = result.var_last_use.count(var) ? result.var_last_use.at(var) : def_point;
    var_liveness[var.get()] = {def_point, last_use};
  }

  return {lifetimes,
          var_sharing_groups,
          std::move(result.phi_family_ids),
          std::move(var_liveness),
          std::move(pipeline_membership),
          std::move(pipeline_load_tiles),
          std::move(subrange_unsafe_groups),
          std::move(result.else_first_offsets),
          std::move(result.declared_uses)};
}

}  // namespace

LifetimeAnalysisResult AnalyzeAllocationLifetimes(const StmtPtr& func_body) {
  return AnalyzeAllocationLifetimesImpl(func_body);
}

LifetimeAnalysisResult AnalyzeAllocationLifetimes(const FunctionPtr& func) {
  INTERNAL_CHECK(func != nullptr) << "Cannot analyze allocation lifetimes for a null function";
  return AnalyzeAllocationLifetimesImpl(func->body_, func->params_);
}

}  // namespace ir
}  // namespace pypto
