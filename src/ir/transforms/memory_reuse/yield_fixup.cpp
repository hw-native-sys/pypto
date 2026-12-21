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
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/memory_reuse/internal.h"
#include "src/ir/transforms/memory_reuse/storage.h"

namespace pypto {
namespace ir {
namespace memory_reuse {

namespace {

// The condition is visited while carry remaps are live. Rebuild it together
// with the carry state if it changed.
StmtPtr WithUpdatedLoopState(const LoopStmtPtr& loop, ExprPtr condition, std::vector<IterArgPtr> iter_args,
                             ControlFlowBodyPtr body, std::vector<VarPtr> return_vars) {
  if (auto while_stmt = As<WhileStmt>(loop); while_stmt && condition != while_stmt->condition_) {
    return std::make_shared<WhileStmt>(std::move(condition), std::move(iter_args), std::move(body),
                                       std::move(return_vars), loop->span_, loop->leading_comments_);
  }
  return loop->WithLoopState(std::move(iter_args), std::move(body), std::move(return_vars));
}

/**
 * @brief Align loop-carried MemRefs to their initValue, top-down (fixes #1352).
 *
 * Greedy reuse (ApplyMemRefSharing) retypes an accumulator's *producer* and
 * *init* AssignStmt vars onto a reused buffer, but the loop-carried iter_arg /
 * return_var nodes never enter the lifetime/reuse maps (AnalyzeAllocationLifetimes
 * deliberately excludes them — see RegisterReturnVars), so they keep their
 * original buffer.  For *nested* pipelined accumulators this splits the chain:
 * an inner K-loop's initValue is the *outer* loop's iter_arg, and
 * YieldFixupMutator runs bottom-up — so it patches the inner carry against the
 * still-stale outer iter_arg and then inserts acc->acc tile.move ops to
 * reconcile the two buffers.  Ascend 910 has no hardware path between disjoint
 * accumulator addresses, so ptoas rejects those moves.
 *
 * This mutator restores the invariant codegen already assumes — "iter_arg /
 * return_var share initValue's buffer" — *before* YieldFixupMutator, and does
 * it top-down: it retypes each ForStmt's iter_args/return_vars to their
 * initValue's MemRef and seeds var_remap_ before recursing, so a nested loop
 * observes the corrected outer iter_arg as its init.  Once producers and
 * carries agree on one buffer, YieldFixupMutator inserts no spurious move.
 *
 * An init can itself be an if result. Refresh Acc results after visiting both
 * arms so later loops see the corrected init. YieldFixupMutator still handles
 * loops that genuinely yield a different buffer than their init.
 */
class AlignLoopCarriesToInitMutator : public IRMutator {
 public:
  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto branch = As<IfStmt>(IRMutator::VisitStmt_(op));
    return RefreshAccumulatorIfResults(
        branch, [&](size_t i, const VarPtr& result) { var_remap_[op->return_vars_[i].get()] = result; });
  }

  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    if (op->iter_args_.empty()) return IRMutator::VisitLoopStmt_(op);

    std::vector<IterArgPtr> new_iter_args = op->iter_args_;
    std::vector<VarPtr> new_return_vars = op->return_vars_;
    bool changed = false;

    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      // Resolve initValue through var_remap_ so an enclosing loop's alignment
      // (which rebuilt the init var this iter_arg carries) is observed here.
      auto init_expr = VisitExpr(op->iter_args_[i]->initValue_);
      bool init_changed = init_expr.get() != op->iter_args_[i]->initValue_.get();

      // MemRef alignment only applies when the init resolves to a tile-typed
      // var/iter_arg with a defined MemRef.  A non-tile or non-var carry (e.g.
      // a scalar, or a non-Var init expression) has no MemRef to align to, but
      // any remapped init_expr must still be propagated to the rebuilt IterArg
      // below — otherwise an enclosing loop's alignment is silently dropped.
      auto init_var = AsVarLike(init_expr);
      auto init_tile = init_var ? GetTileTypeWithMemRef(init_var->GetType()) : nullptr;
      MemRefPtr init_memref = nullptr;
      std::optional<MemorySpace> init_memory = std::nullopt;
      if (init_tile) {
        init_memref = GetDefinedMemRef(init_tile);
        init_memory = init_tile->GetMemorySpace();
      }

      // Re-type a carry's TileType onto init's MemRef, remapping any embedded
      // exprs (shape/strides) through var_remap_.  Only invoked when init_tile
      // is non-null, so init_memref is always defined at the call sites.
      auto retype_to_init = [&](const TileTypePtr& tile) {
        return CloneTypeWithMemRefAndRemapExprs(
            tile, init_memref, [this](const ExprPtr& e) { return VisitExpr(e); }, init_memory);
      };

      // Align the iter_arg's TileType to init's MemRef when both have a defined
      // MemRef, and always rebuild when the carried init reference changed so a
      // remapped init_expr is preserved regardless of the carry's type.
      auto ia_tile = As<TileType>(op->iter_args_[i]->GetType());
      // Addresses, not allocations: an iter_arg left on a sibling slot of one
      // multi-slot allocation names different bytes and still has to be moved to
      // init's. Anything not provably init's address is realigned -- this only
      // retypes a node, so realigning an unprovable pair costs nothing while
      // leaving it keeps a possibly-wrong slot in the metadata.
      bool ia_memref_differs =
          init_tile && ia_tile && ia_tile->memref_.has_value() &&
          CompareBaseAddress(GetDefinedMemRef(ia_tile), init_memref) != AddressRelation::kSame;
      if (ia_memref_differs || init_changed) {
        TypePtr new_ia_type = ia_memref_differs ? retype_to_init(ia_tile) : op->iter_args_[i]->GetType();
        new_iter_args[i] = std::make_shared<IterArg>(op->iter_args_[i]->name_hint_, new_ia_type, init_expr,
                                                     op->iter_args_[i]->span_);
        var_remap_[op->iter_args_[i].get()] = new_iter_args[i];
        changed = true;
      }

      // Align the matching return_var's TileType to init's MemRef (only when
      // init has a tile MemRef to align to).
      if (init_tile && i < new_return_vars.size()) {
        auto rv_tile = As<TileType>(op->return_vars_[i]->GetType());
        if (rv_tile && rv_tile->memref_.has_value() &&
            CompareBaseAddress(GetDefinedMemRef(rv_tile), init_memref) != AddressRelation::kSame) {
          new_return_vars[i] = std::make_shared<Var>(op->return_vars_[i]->name_hint_, retype_to_init(rv_tile),
                                                     op->return_vars_[i]->span_);
          var_remap_[op->return_vars_[i].get()] = new_return_vars[i];
          changed = true;
        }
      }
    }

    // Recurse into the body AFTER seeding var_remap_ so nested loops observe
    // the corrected outer iter_args as their init.
    ExprPtr condition;
    if (auto while_stmt = As<WhileStmt>(op)) {
      condition = VisitExpr(while_stmt->condition_);
      changed |= condition != while_stmt->condition_;
    }
    auto new_body = VisitControlFlowBody(op->body_);

    // iter_arg references are confined to the loop body; drop them so a sibling
    // loop cannot pick up a stale remap.  return_var remaps must persist for
    // post-loop uses, so they are intentionally left in place.
    for (const auto& old_iter_arg : op->iter_args_) {
      var_remap_.erase(old_iter_arg.get());
    }

    if (!changed && new_body == op->body_) return op;
    return WithUpdatedLoopState(op, std::move(condition), std::move(new_iter_args), std::move(new_body),
                                std::move(new_return_vars));
  }
};

/**
 * @brief Fix yield/return_var MemRef mismatch after MemoryReuse.
 *
 * Handles both ForStmt and IfStmt:
 * - ForStmt: MemoryReuse may assign different MemRefs to iter_arg and yield value.
 *   Since yield value becomes the next iteration's iter_arg, they must use the
 *   same buffer. When they differ, insert a tile.move before yield, except that
 *   divergent Acc buffers are rejected because Acc->Acc moves are unsupported.
 * - IfStmt: MemoryReuse may change MemRefs of variables inside branches.
 *   Patch return_vars to match the yield value's MemRef, using the same Acc guard.
 */
class YieldFixupMutator : public StorageBoundaryMutator {
 public:
  YieldFixupMutator() = default;

  StmtPtr Run(const StmtPtr& body, const std::vector<VarPtr>& parameters) {
    if (canonical_branch_storage_ || (branch_plan_ && !branch_plan_->protected_joins.empty())) {
      names_.Collect(body, parameters);
    }
    if (selections_) {
      for (const auto& [old_var, replacement] : selections_->tiles) {
        var_remap_[old_var] = replacement;
      }
    }
    return VisitStmt(body);
  }

  explicit YieldFixupMutator(StorageSelectionPlan selections) : selections_(std::move(selections)) {}

  /// `fixup_if_stmts=false` reconciles ForStmt carries and preserves already
  /// shared tile windows across if results, without inserting branch copies. Used under
  /// memory_planner=PtoAS, where PTO codegen already re-points a branch-local
  /// producer at the phi handle (#1956/#1985) and copies in anything it declines
  /// to re-point — a copy-free path that an IR-level `tile.move` would displace
  /// with an extra buffer plus a `pto.tmov`. Loop carries have no such codegen
  /// path, so they still need the move.
  explicit YieldFixupMutator(bool fixup_if_stmts, bool canonical_branch_storage, BranchPlan* branch_plan)
      : fixup_if_stmts_(fixup_if_stmts),
        canonical_branch_storage_(canonical_branch_storage),
        branch_plan_(branch_plan) {}

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto result = As<AssignStmt>(IRMutator::VisitStmt_(op));
    if (!selections_ && !repaired_tile_aliases_.empty()) {
      result = ReanchorRepairedAlias(op, result);
    }
    if (fixup_if_stmts_ && !canonical_branch_storage_ && !selections_) {
      RecordBranchView(result->var_, result->value_);
    }
    return result;
  }

  AssignStmtPtr ReanchorRepairedAlias(const AssignStmtPtr& op, const AssignStmtPtr& result) {
    // Follow semantic aliases of a repaired phi. Registered views re-derive
    // their relative window; writeback results keep their input's whole window.
    // A new SSA input alone does not refresh either result's stored MemRef.
    VarPtr input = AsVarLike(op->value_);
    bool is_aliasing_view = false;
    if (auto call = As<Call>(op->value_); call && call->op_) {
      is_aliasing_view = op_predicates::IsBufferAliasingViewOp(call->op_->name_);
      auto index = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
      if (!index && !call->args_.empty() && is_aliasing_view) {
        index = 0;
      }
      if (index) input = AsVarLike(call->args_[*index]);
    }
    if (!input) return result;
    auto new_input = AsVarLike(VisitExpr(input));
    if (!new_input || repaired_tile_aliases_.count(new_input.get()) == 0) return result;
    auto output_tile = GetTileTypeWithMemRef(op->var_->GetType());
    auto input_tile = GetTileTypeWithMemRef(input->GetType());
    auto new_input_tile = GetTileTypeWithMemRef(new_input->GetType());
    if (!SameKnownTileMemorySpace(input_tile, output_tile) ||
        !SameKnownTileMemorySpace(input_tile, new_input_tile) ||
        SamePhysicalWindow(GetDefinedMemRef(input_tile), GetDefinedMemRef(new_input_tile))) {
      return result;
    }
    auto target = GetDefinedMemRef(new_input_tile);
    if (is_aliasing_view) {
      // The view's old absolute offset belongs to the abandoned phi allocation.
      // Recompute only its relative offset from the rewritten call, retaining its
      // own extent and inheriting the repaired source's allocation/slot identity.
      auto view_call = As<Call>(result->value_);
      auto relative_offset = ComputeViewByteOffset(view_call, new_input_tile);
      target = MakeAliasingMemRef(target, relative_offset, GetDefinedMemRef(output_tile)->size_, op->span_);
    } else if (!SamePhysicalWindow(GetDefinedMemRef(output_tile), GetDefinedMemRef(input_tile))) {
      return result;
    }
    auto new_type = CloneTypeWithMemRef(result->var_->GetType(), target);
    auto new_var = std::make_shared<Var>(op->var_->name_hint_, new_type, op->var_->span_);
    var_remap_[op->var_.get()] = new_var;
    repaired_tile_aliases_.insert(new_var.get());
    return std::make_shared<AssignStmt>(new_var, result->value_, result->span_);
  }

  ExprPtr VisitVarDefinition(const VarPtr& var) override {
    auto result = IRMutator::VisitVarDefinition(var);
    if (repaired_tile_aliases_.empty()) return result;
    const auto carry = As<IterArg>(result);
    const auto init = carry ? AsVarLike(carry->initValue_) : nullptr;
    if (!init || !repaired_tile_aliases_.count(init.get())) return result;
    const auto tile = GetTileTypeWithMemRef(carry->GetType());
    const auto init_tile = GetTileTypeWithMemRef(init->GetType());
    if (!SameKnownTileMemorySpace(tile, init_tile)) return result;
    // Rebind before visiting the condition and body. Nested loops and renames
    // must already see the initializer's storage when they reconcile their yields.
    const auto target = GetDefinedMemRef(init_tile);
    if (SamePhysicalWindow(GetDefinedMemRef(tile), target)) {
      repaired_tile_aliases_.insert(carry.get());
      return carry;
    }
    auto type = CloneTypeWithMemRef(tile, target);
    auto rebound = std::make_shared<IterArg>(carry->name_hint_, type, init, carry->span_);
    repaired_tile_aliases_.insert(rebound.get());
    return rebound;
  }

  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    if (selections_) return op;  // Loop-touched storage is excluded from the plan.
    if (canonical_branch_storage_ && !LoopMayExecute(op, false)) {
      return IRMutator::VisitLoopStmt_(As<LoopStmt>(FixupCanonicalLoop(op)));
    }
    // First recurse into nested control flow.
    auto result = IRMutator::VisitLoopStmt_(op);
    auto loop = As<LoopStmt>(result);
    if (!loop || loop->iter_args_.empty()) return result;
    if (branch_plan_ && branch_plan_->protect_only) {
      // The carry descriptor already follows the repaired initializer. Its
      // return must follow as well, even before legacy backedge writeback.
      auto outputs = loop->return_vars_;
      for (size_t i = 0; i < outputs.size() && i < loop->iter_args_.size(); ++i) {
        ForwardRepairedResult(loop->iter_args_[i]->initValue_, outputs[i]);
      }
      if (outputs == loop->return_vars_) return result;
      return loop->WithLoopState(loop->iter_args_, loop->body_, std::move(outputs));
    }
    if (canonical_branch_storage_) return FixupCanonicalLoop(loop);

    const auto& body = loop->body_;

    // Equivalent Vec results can seed multiple carries. Forwarding their
    // initializers is as write-free as forwarding the iter_args themselves.
    if (fixup_if_stmts_ && IsEmptyForwardingLoop(loop, [this](const VarPtr& value) {
          return BranchCover(BranchValue(value));
        })) {
      return PatchIterArgsAndReturnVars(loop, body);
    }

    // Check each (iter_arg, yield_value) pair for MemRef mismatch.
    // Use initValue's MemRef as the target because codegen maps iter_arg to initValue's buffer,
    // and MemoryReuse may have updated initValue's MemRef without updating iter_arg's.
    // One index over the carry buffers serves both the overlap rejection below
    // and the conflict graph in OrderCarryCopies.
    const std::vector<MemRefPtr> carry_ranges = CollectCarryRanges(loop);
    const CarryRangeIndex carry_index(carry_ranges);
    RejectOverlappingCarryBuffers(loop, carry_index);

    std::vector<CarryCopy> copies;
    for (size_t i = 0; i < body->yield_values_.size() && i < loop->iter_args_.size(); ++i) {
      // AsVarLike, not As<Var>: a nested loop both yields and seeds carries with
      // the enclosing loop's IterArg, whose own ObjectKind As<Var> does not match.
      // Skipping those left the nested carry with no writeback at all.
      auto yield_var = AsVarLike(body->yield_values_[i]);
      if (!yield_var) continue;

      // Yielding this position's own iter_arg leaves the carry untouched, so
      // there is nothing to write back. Short-circuit before comparing buffers:
      // it is the one case where the two sides are the same storage by
      // construction, whatever their (possibly still stale) types say.
      if (yield_var.get() == static_cast<const Var*>(loop->iter_args_[i].get())) continue;

      auto yield_tile = GetTileTypeWithMemRef(yield_var->GetType());
      if (!yield_tile) continue;
      auto yield_memref = GetDefinedMemRef(yield_tile);

      // Get the initValue's MemRef (the actual buffer used at runtime)
      auto init_var = AsVarLike(loop->iter_args_[i]->initValue_);
      if (!init_var) continue;
      auto init_tile = GetTileTypeWithMemRef(init_var->GetType());
      if (!init_tile) continue;
      auto init_memref = GetDefinedMemRef(init_tile);

      // Compare addresses, not allocations: two slots of one pl.MemRef(slots=N)
      // share a base, so "same allocation" would skip the copy that moves the
      // value from one slot to the other and silently carry the wrong slot.
      const AddressRelation relation = CompareBaseAddress(yield_memref, init_memref);
      if (relation == AddressRelation::kSame) continue;
      // Two symbolic offsets into one allocation may or may not name the same
      // bytes. Copying is wrong if they coincide (a tile.move onto itself, which
      // Acc cannot lower at all) and skipping is wrong if they do not, so say so
      // rather than pick one and hope.
      CHECK_SPAN(relation == AddressRelation::kDifferent, loop->span_)
          << "Loop-carried value '" << loop->iter_args_[i]->name_hint_
          << "' is yielded at a slot of its own allocation that cannot be shown equal to, or "
             "distinct from, the slot it is carried in, so whether the carry needs a copy is "
             "undecidable here. Subscript the declared allocation with the same expression at both "
             "ends, or give the carry its own allocation.";

      // MemRef mismatch — create tile.move to copy yield value into initValue's buffer
      auto target_memory = init_tile->GetMemorySpace();
      auto [moved_var, move_stmt] = CreateTileMove(yield_var, init_memref, target_memory);

      copies.push_back(CarryCopy{i, yield_var, std::move(moved_var), std::move(move_stmt), yield_memref,
                                 init_memref, target_memory});
    }

    if (copies.empty()) {
      // Even without tile.move insertion, iter_arg and return_var may have stale MemRefs
      // (MemoryReuse updates initValue/yield but not iter_arg/return_var types).
      // Ensure all 4 loop-carry variables share the same MemRef (= initValue's).
      return PatchIterArgsAndReturnVars(loop, body);
    }

    std::vector<StmtPtr> moves;
    const auto order = OrderCarryCopies(&copies, carry_index, &moves);
    auto new_body = InsertYieldCopies(loop->body_, copies, order, std::move(moves));

    return PatchIterArgsAndReturnVars(loop, std::move(new_body));
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    // First recurse into nested control flow
    auto result = IRMutator::VisitStmt_(op);
    auto if_stmt = As<IfStmt>(result);
    if (!if_stmt || if_stmt->return_vars_.empty()) return result;
    if (selections_) {
      // A logical if result selects a source window; it does not require either
      // arm to copy its payload onto the other arm. Rewrite the signature and
      // both yields together, retaining the original condition and body order.
      const auto& plan = *selections_;
      auto selected = MutableCopy(if_stmt);
      selected->then_body_ = RewriteSelectionYield(if_stmt->then_body_, op->return_vars_, plan);
      if (if_stmt->HasElse()) {
        selected->else_body_ = RewriteSelectionYield(if_stmt->else_body_, op->return_vars_, plan);
      }
      return FinishSelection(op->return_vars_, selected, plan);
    }
    if (canonical_branch_storage_) return FixupCanonicalIf(if_stmt);
    if (branch_plan_) {
      const auto protected_join = branch_plan_->protected_joins.find(op.get());
      if (protected_join != branch_plan_->protected_joins.end()) {
        if_stmt = FixupProtectedVecIf(if_stmt, protected_join->second);
        result = if_stmt;
      }
      if (branch_plan_->protect_only) {
        auto outputs = if_stmt->return_vars_;
        const auto& values = if_stmt->then_body_->yield_values_;
        for (size_t i = 0; i < outputs.size() && i < values.size(); ++i) {
          ForwardRepairedResult(values[i], outputs[i]);
        }
        if (outputs == if_stmt->return_vars_) return result;
        auto updated = MutableCopy(if_stmt);
        updated->return_vars_ = std::move(outputs);
        return updated;
      }
    }

    auto then_yield = if_stmt->then_body_;
    auto else_yield = if_stmt->else_body_;
    if (!then_yield && !else_yield) return result;

    // For each return_var position, check if the two branches yield tiles
    // with different MemRefs.  When they differ, insert tile.move in the
    // branch whose MemRef ≠ the canonical target (then-branch is canonical).
    bool body_changed = false;
    std::vector<CarryCopy> else_copies;
    std::vector<MemRefPtr> targets(if_stmt->return_vars_.size());
    std::vector<MemRefPtr> aligned_roots(targets.size());
    std::vector<VarPtr> new_return_vars = if_stmt->return_vars_;

    for (size_t i = 0; i < new_return_vars.size(); ++i) {
      // AsVarLike, not As<Var>: a branch may yield the enclosing loop's IterArg
      // unchanged (`if cond: acc = f(acc)` leaves `yield acc_iter` on the other
      // arm).  IterArg has its own ObjectKind, so As<Var> returns null there and
      // the arm would silently skip its reconciling move while the phi's
      // return_var is still patched onto the sibling arm's buffer -- leaving the
      // phi buffer unwritten on that path and feeding garbage into the carry.
      VarPtr then_var = (then_yield && i < then_yield->yield_values_.size())
                            ? BranchValue(then_yield->yield_values_[i])
                            : nullptr;
      VarPtr else_var = (else_yield && i < else_yield->yield_values_.size())
                            ? BranchValue(else_yield->yield_values_[i])
                            : nullptr;

      auto then_tile = then_var ? GetTileTypeWithMemRef(then_var->GetType()) : nullptr;
      auto else_tile = else_var ? GetTileTypeWithMemRef(else_var->GetType()) : nullptr;
      auto rv_tile = As<TileType>(new_return_vars[i]->GetType());
      if (!then_tile && !else_tile) continue;

      // PTOAS owns reconciliation of distinct branch buffers. Only propagate
      // an existing alias here: both arms must denote the exact same byte window,
      // including its extent and pipeline slot, in the result's known memory
      // space. Keep the result's view metadata; no producer is retargeted.
      if (!fixup_if_stmts_ &&
          (!SameKnownTileMemorySpace(then_tile, else_tile) || !SameKnownTileMemorySpace(then_tile, rv_tile) ||
           !SamePhysicalWindow(GetDefinedMemRef(then_tile), GetDefinedMemRef(else_tile)))) {
        continue;
      }

      // Use then-branch MemRef as canonical target (fall back to else if then absent)
      auto target_tile = then_tile ? then_tile : else_tile;
      auto target_memref = GetDefinedMemRef(target_tile);
      auto target_memory = target_tile->GetMemorySpace();
      targets[i] = target_memref;

      // Check else branch: if MemRef differs from target, insert tile.move
      if (fixup_if_stmts_ && then_tile && else_tile) {
        auto else_memref = GetDefinedMemRef(else_tile);
        const auto then_root = GetDefinedMemRef(GetTileTypeWithMemRef(BranchViewRoot(then_var)->GetType()));
        if (SamePhysicalWindow(ProjectBranchWindow(else_var, BranchViewRoot(else_var), then_root),
                               target_memref)) {
          aligned_roots[i] = then_root;
        }
        // Addresses, not allocations: an arm sitting on a sibling slot of the same
        // allocation still has to be copied into the phi's slot.
        const AddressRelation arm = CompareBaseAddress(else_memref, target_memref);
        CHECK_SPAN(arm != AddressRelation::kUnknown, if_stmt->span_)
            << "Branch result '" << if_stmt->return_vars_[i]->name_hint_
            << "' is produced at a slot of its own allocation that cannot be shown equal to, or "
               "distinct from, the slot the other branch produces, so whether this arm needs a copy "
               "is undecidable here. Subscript the declared allocation with the same expression in "
               "both branches, or give the branches separate allocations.";
        if (arm == AddressRelation::kDifferent) {
          auto [moved_var, move_stmt] = CreateTileMove(else_var, target_memref, target_memory);
          else_copies.push_back({i, else_var, std::move(moved_var), std::move(move_stmt), else_memref,
                                 target_memref, target_memory});
          body_changed = true;
        }
      }

      // Patch return_var to share target MemRef
      if (rv_tile && rv_tile->memref_.has_value()) {
        auto rv_memref = GetDefinedMemRef(rv_tile);
        // Metadata only, so realign anything not provably already the target.
        const bool shares_target =
            fixup_if_stmts_ ? CompareBaseAddress(rv_memref, target_memref) == AddressRelation::kSame
                            : SamePhysicalWindow(rv_memref, target_memref);
        if (!shares_target) {
          auto new_rv_type = CloneTypeWithMemRefAndRemapExprs(
              rv_tile, target_memref, [this](const ExprPtr& e) { return VisitExpr(e); }, target_memory);
          new_return_vars[i] =
              std::make_shared<Var>(new_return_vars[i]->name_hint_, new_rv_type, new_return_vars[i]->span_);
          var_remap_[if_stmt->return_vars_[i].get()] = new_return_vars[i];
          body_changed = true;
        }
        // A forwarding phi inherits the canonical arm's repaired storage even
        // if its own descriptor already names that window.
        if ((!fixup_if_stmts_ && !shares_target) ||
            repaired_tile_aliases_.count((then_tile ? then_var : else_var).get())) {
          repaired_tile_aliases_.insert(new_return_vars[i].get());
        }
      }
    }

    if (fixup_if_stmts_ && then_yield && else_yield) {
      RecordJoinedViews(then_yield, else_yield, new_return_vars);
    }
    if (!body_changed) return result;

    // Rebuild else body with tile.move stmts inserted before yield
    auto new_else_body = if_stmt->else_body_;
    if (new_else_body && !else_copies.empty()) {
      const CarryRangeIndex targets_index(targets);
      // A swap has distinct destinations but needs a temporary. Two different
      // results assigned overlapping destinations cannot be preserved by reordering.
      // Visit enclosing windows first, independent of tuple order. A full transfer can
      // supply subviews; a subview transfer alone cannot supply its full tile.
      std::sort(else_copies.begin(), else_copies.end(), [](const CarryCopy& lhs, const CarryCopy& rhs) {
        if (lhs.src_memref->size_ != rhs.src_memref->size_) {
          return lhs.src_memref->size_ > rhs.src_memref->size_;
        }
        return lhs.index < rhs.index;
      });
      const auto overlaps = targets_index.BranchOverlapWitnesses(else_copies, targets.size());
      std::set<size_t> repeated;
      std::map<size_t, BranchTransfer> transfers;
      for (auto& copy : else_copies) {
        const auto root = BranchViewRoot(copy.source);
        const auto cover = BranchCover(copy.source);
        for (size_t other : overlaps[copy.index]) {
          const auto sibling = BranchValue(else_yield->yield_values_.at(other));
          const auto source = GetTypeMemRef(else_yield->yield_values_[other]->GetType());
          const bool same_windows = source && SamePhysicalWindow(*source, copy.src_memref) &&
                                    SamePhysicalWindow(targets[other], copy.dst_memref);
          const bool common_root =
              sibling && root == BranchViewRoot(sibling) &&
              GetTileTypeWithMemRef(root->GetType())->GetMemorySpace() == copy.dst_memory;
          const bool can_rebuild =
              common_root && copy.src_memref->size_ == copy.dst_memref->size_ &&
              SamePhysicalWindow(ProjectBranchWindow(sibling, cover, copy.dst_memref), targets[other]);
          // Even without an enclosing result, partial copies agree on their intersection
          // when both branches place each view at the same offset within the paired roots.
          const bool aligned =
              common_root && SamePhysicalWindow(aligned_roots[copy.index], aligned_roots[other]);
          // Shifted slices returned by a nested join may have no common descriptor
          // to replay. Keep both copies if their physical byte mappings agree.
          CHECK_SPAN(same_windows || can_rebuild || aligned ||
                         (other < then_yield->yield_values_.size() &&
                          CopiesAgreeOnOverlap(copy.source, copy.moved_var, else_yield->yield_values_[other],
                                               then_yield->yield_values_[other])),
                     if_stmt->span_)
              << "Branch results '" << new_return_vars[copy.index]->name_hint_ << "' and '"
              << new_return_vars[other]->name_hint_ << "' require overlapping destination slots";
          if (repeated.count(copy.index) || repeated.count(other)) continue;
          const bool distinct_views = sibling != copy.source;
          CallPtr sibling_slice;
          if (distinct_views && !can_rebuild && aligned &&
              CompareBaseAddress(targets[other], copy.dst_memref) == AddressRelation::kSame) {
            sibling_slice = SliceFromCoveringSibling(cover, sibling);
          }
          if (distinct_views ? (!can_rebuild && !sibling_slice) : !same_windows) continue;
          auto it = transfers.try_emplace(copy.index, BranchTransfer{copy.source, {copy.index}, {}}).first;
          if (distinct_views) it->second.source = cover;
          if (sibling_slice) it->second.sibling_slices.emplace(sibling.get(), sibling_slice);
          it->second.positions.push_back(other);
          repeated.insert(other);
        }
        if (auto it = transfers.find(copy.index); it != transfers.end() && it->second.source != copy.source) {
          // A narrow view may be yielded first. Transfer the full backing tile before rebuilding its views.
          SetCopySource(&copy, it->second.source);
        }
      }
      else_copies.erase(std::remove_if(else_copies.begin(), else_copies.end(),
                                       [&](const CarryCopy& copy) { return repeated.count(copy.index); }),
                        else_copies.end());
      std::vector<StmtPtr> moves;
      const auto order = OrderBranchCopies(&else_copies, targets_index, &moves);
      if (branch_plan_ && targets.size() == 1 && else_copies.size() == 1 && moves.empty() &&
          transfers.empty()) {
        // Only these terminal copies can be folded into a gather producer.
        // Keep their identity so the later proof ignores author-written moves.
        const auto& statements = new_else_body->stmts_->stmts_;
        if (!statements.empty() &&
            IsOp(transform_utils::GetCallFromStmt(statements.back()), "tile.mgather")) {
          branch_plan_->branch_moves.insert(else_copies.front().move_stmt);
        }
      }
      new_else_body = InsertYieldCopies(new_else_body, else_copies, order, std::move(moves), transfers);
    }

    auto new_if = MutableCopy(if_stmt);
    new_if->else_body_ = new_else_body;
    new_if->return_vars_ = std::move(new_return_vars);
    return new_if;
  }

 public:
  /// Allocations this fixup had to create (cycle spills), for the caller to
  /// hoist onto the function-body head. Empty for every loop whose carries do
  /// not form a copy cycle, which is the overwhelmingly common case.
  std::vector<StmtPtr> TakePendingAllocs() { return std::move(pending_allocs_); }

 private:
  std::optional<StorageSelectionPlan> selections_;

  static StmtPtr SelectionBarrier(const Span& span) {
    return std::make_shared<EvalStmt>(OpRegistry::GetInstance().Create("system.bar_all", {}, {}, span), span);
  }

  StmtPtr SelectionDescriptor(const VarPtr& original, const StorageSelectionPlan& plan) {
    const auto& variable = plan.tiles.at(original.get());
    const auto tile = As<TileType>(variable->GetType());
    const auto memory_space = tile->GetMemorySpace();
    INTERNAL_CHECK_SPAN(memory_space.has_value(), original->span_)
        << "Storage selection descriptor must have a memory space";
    const auto create = OpRegistry::GetInstance().Create(
        "tile.create", {std::make_shared<MakeTuple>(tile->shape_, original->span_)},
        {{"dtype", tile->dtype_}, {"target_memory", memory_space.value()}}, original->span_);
    return std::make_shared<AssignStmt>(variable, create, original->span_);
  }

  ControlFlowBodyPtr RewriteSelectionYield(const ControlFlowBodyPtr& yield,
                                           const std::vector<VarPtr>& results,
                                           const StorageSelectionPlan& plan) {
    auto values = yield->yield_values_;
    bool changed = false;
    for (size_t i = 0; i < values.size() && i < results.size(); ++i) {
      if (!plan.tiles.count(results[i].get())) continue;
      const auto source = AsVarLike(values[i]);
      INTERNAL_CHECK_SPAN(source, yield->span_) << "Storage selection must yield a storage variable";
      values[i] = plan.indices.at(source.get());
      changed = true;
    }
    return changed ? yield->WithYieldValues(std::move(values)) : yield;
  }

  static bool CanUseSelectionEvents(const std::vector<VarPtr>& results, const StorageSelectionPlan& plan) {
    if (!plan.allow_static_ub_events) return false;
    MemRefPtr window;
    for (const auto& result : results) {
      if (!As<TileType>(result->GetType())) continue;
      // Use the planned descriptors. Even a coalesced If yields an SSA slot
      // index, but both producers and the rebuilt descriptor use constant offsets.
      const auto found = plan.tiles.find(result.get());
      if (found == plan.tiles.end()) return false;
      const auto tile = GetTileTypeWithMemRef(found->second->GetType());
      if (!tile || tile->GetMemorySpace() != MemorySpace::Vec) return false;
      const auto memory = GetDefinedMemRef(tile);
      if (memory->slot_count_ != 1 || memory->slot_index_ || !As<ConstInt>(memory->byte_offset_) ||
          (window && !SamePhysicalWindow(window, memory))) {
        return false;
      }
      window = memory;
    }
    return window != nullptr;
  }

  StmtPtr FinishSelection(const std::vector<VarPtr>& original, const std::shared_ptr<IfStmt>& rewritten,
                          const StorageSelectionPlan& plan) {
    std::vector<StmtPtr> suffix;
    for (size_t i = 0; i < original.size(); ++i) {
      if (!plan.tiles.count(original[i].get())) continue;
      rewritten->return_vars_[i] = AsVarLike(plan.indices.at(original[i].get()));
      suffix.push_back(SelectionDescriptor(original[i], plan));
    }
    if (suffix.empty()) return rewritten;
    // InsertSync can order either producer against the consumer of a known
    // window. Otherwise the join must still wait for branch-local producers.
    std::vector<StmtPtr> statements{rewritten};
    if (!CanUseSelectionEvents(original, plan)) statements.push_back(SelectionBarrier(rewritten->span_));
    statements.insert(statements.end(), suffix.begin(), suffix.end());
    return SeqStmts::Flatten(statements, rewritten->span_);
  }

  bool fixup_if_stmts_ = true;
  bool canonical_branch_storage_ = false;
  BranchPlan* branch_plan_ = nullptr;
  std::set<const Var*> repaired_tile_aliases_;
  struct BranchView {
    CallPtr call;
    VarPtr root;
    VarPtr cover;    // highest ancestor with the same physical window
    ExprPtr offset;  // relative to the immediate input
  };
  std::map<const Var*, BranchView> branch_views_;
  std::unordered_map<const Var*, VarPtr> branch_aliases_;

  struct BranchTransfer {
    VarPtr source;
    std::vector<size_t> positions;
    std::map<const Var*, CallPtr> sibling_slices;
  };

  // Plain SSA renames preserve the descriptor. Resolve each chain at definition time
  // so a yielded alias and a view taken through that alias use the same transfer.
  VarPtr BranchValue(const ExprPtr& expr) const {
    const auto var = AsVarLike(expr);
    const auto it = branch_aliases_.find(var.get());
    return it == branch_aliases_.end() ? var : it->second;
  }

  void RecordBranchView(const VarPtr& var, const ExprPtr& value) {
    const auto tile = GetTileTypeWithMemRef(var->GetType());
    if (!tile) return;
    if (const auto alias = AsVarLike(value)) {
      const auto parent = GetTileTypeWithMemRef(alias->GetType());
      if (SameKnownTileMemorySpace(tile, parent) &&
          SamePhysicalWindow(GetDefinedMemRef(tile), GetDefinedMemRef(parent)) &&
          structural_equal(tile, parent)) {
        branch_aliases_.emplace(var.get(), BranchValue(alias));
      }
      return;
    }
    const auto call = As<Call>(value);
    if (!call || !call->op_ || call->args_.empty() ||
        !op_predicates::IsBufferAliasingViewOp(call->op_->name_) ||
        OpRegistry::GetInstance().GetEntry(call->op_->name_).GetExecutionMemoryAccessEvidence() !=
            ExecutionMemoryAccessEvidence::NoAccess) {
      return;
    }
    const auto input = BranchValue(call->args_.front());
    const auto parent = input ? GetTileTypeWithMemRef(input->GetType()) : nullptr;
    if (!SameKnownTileMemorySpace(tile, parent)) return;
    const auto window = GetDefinedMemRef(tile);
    const auto offset = ComputeViewByteOffset(call, parent);
    if (!SamePhysicalWindow(window, MakeAliasingMemRef(GetDefinedMemRef(parent), offset, window->size_))) {
      return;
    }

    // A partially valid source can supply a slice only inside its valid region.
    const auto valid = GetValidShape(parent);
    if (!ValidExtentsEqual(valid, parent->shape_)) {
      const auto slice = IsOp(call, "tile.slice");
      if (!slice && !IsOp(call, "tile.set_validshape")) return;
      const auto view_valid = GetValidShape(tile);
      const auto offsets = slice ? As<MakeTuple>(call->args_.at(2)) : nullptr;
      if (view_valid.size() != valid.size() ||
          (slice && (!offsets || offsets->elements_.size() != valid.size()))) {
        return;
      }
      for (size_t i = 0; i < valid.size(); ++i) {
        const auto end = slice ? AddByteOffsets(offsets->elements_[i], view_valid[i]) : view_valid[i];
        if (ProveValidExtentLessEqual(end, valid[i]) != ProofResult::kTrue) return;
      }
    }
    const auto it = branch_views_.find(input.get());
    const auto cover = SamePhysicalWindow(window, GetDefinedMemRef(parent))
                           ? (it == branch_views_.end() ? input : it->second.cover)
                           : var;
    branch_views_.emplace(var.get(), BranchView{call, BranchViewRoot(input), cover, offset});
  }

  using ViewRecipe = std::pair<CallPtr, ExprPtr>;  // View call and its byte offset from the yielded parent.

  // Express each yielded view in terms of an available result. When the
  // original parent stays in the arm, a fully valid sibling slice at the
  // same origin can supply the smaller descriptor instead.
  std::vector<ViewRecipe> YieldedViewRecipes(const ControlFlowBodyPtr& yield) const {
    std::set<VarPtr> yielded;
    for (const auto& expr : yield->yield_values_) yielded.insert(BranchValue(expr));
    using Origin = std::pair<VarPtr, uint64_t>;
    std::map<Origin, VarPtr> covers;
    std::vector<ViewRecipe> recipes(yield->yield_values_.size());
    std::vector<std::pair<size_t, Origin>> siblings;
    for (size_t i = 0; i < recipes.size(); ++i) {
      const auto var = BranchValue(yield->yield_values_[i]);
      const auto view = branch_views_.find(var.get());
      if (view == branch_views_.end()) continue;
      const auto& call = view->second.call;
      const auto parent = BranchValue(call->args_.front());
      if (yielded.count(parent)) {
        recipes[i] = {call, view->second.offset};
      } else if (IsOp(call, "tile.slice")) {
        // The hash indexes candidates. SliceFromCoveringSibling proves the address and shape.
        const Origin origin{parent, structural_hash(view->second.offset)};
        siblings.emplace_back(i, origin);
        const auto tile = GetTileTypeWithMemRef(var->GetType());
        if (!CanCoverSiblingSlices(call, tile)) continue;
        auto& cover = covers[origin];
        if (!cover || GetDefinedMemRef(tile)->size_ >
                          GetDefinedMemRef(GetTileTypeWithMemRef(cover->GetType()))->size_) {
          cover = var;
        }
      }
    }
    for (const auto& [i, origin] : siblings) {
      const auto cover = covers.find(origin);
      const auto var = BranchValue(yield->yield_values_[i]);
      if (cover != covers.end() && cover->second != var) {
        recipes[i] = {SliceFromCoveringSibling(cover->second, var), MakeZeroByteOffset()};
      }
    }
    return recipes;
  }

  // A nested if can return both a tile and a view of that tile. Keep a recipe
  // for the joined view only when both paths apply the same descriptor operation
  // to the corresponding joined parent. An outer transfer can then replay it.
  void RecordJoinedViews(const ControlFlowBodyPtr& left, const ControlFlowBodyPtr& right,
                         const std::vector<VarPtr>& results) {
    if (results.size() < 2 || branch_views_.empty()) return;
    using Sources = std::pair<VarPtr, VarPtr>;
    std::map<Sources, size_t> positions;
    const size_t count = std::min({left->yield_values_.size(), right->yield_values_.size(), results.size()});
    for (size_t i = 0; i < count; ++i) {
      positions.emplace(Sources{BranchValue(left->yield_values_[i]), BranchValue(right->yield_values_[i])},
                        i);
    }

    const auto left_views = YieldedViewRecipes(left);
    const auto right_views = YieldedViewRecipes(right);
    std::vector<bool> visited(count);
    const auto record = [&](const auto& self, size_t i) -> void {
      if (visited[i]) return;
      visited[i] = true;
      const auto& [lhs, left_offset] = left_views[i];
      const auto& [rhs, right_offset] = right_views[i];
      if (!lhs || !rhs || !structural_equal(left_offset, right_offset)) return;
      const auto parents = Sources{BranchValue(lhs->args_.front()), BranchValue(rhs->args_.front())};
      const auto parent = positions.find(parents);
      if (parent == positions.end()) return;
      const auto type = CloneTypeWithoutMemRef(results[i]->GetType());
      if (!structural_equal(CloneTypeWithoutMemRef(lhs->GetType()), type) ||
          !structural_equal(CloneTypeWithoutMemRef(rhs->GetType()), type)) {
        return;
      }
      self(self, parent->second);  // A view may precede its parent in the result tuple.
      const auto rebound = [&](const CallPtr& call) {
        auto args = call->args_;
        args.front() = results[parent->second];
        return std::make_shared<Call>(call->op_, std::move(args), call->kwargs_, call->attrs_,
                                      results[i]->GetType(), call->span_);
      };
      const auto view = rebound(lhs);
      if (structural_equal(view, rebound(rhs))) RecordBranchView(results[i], view);
    };
    for (size_t i = 0; i < count; ++i) record(record, i);
  }

  // Project a descendant's window onto a relocated ancestor. A sibling outside that
  // subtree cannot be reconstructed from this transfer.
  MemRefPtr ProjectBranchWindow(const VarPtr& value, const VarPtr& ancestor, const MemRefPtr& target) const {
    if (value == ancestor) return target;
    const auto it = branch_views_.find(value.get());
    if (it == branch_views_.end()) return nullptr;
    const auto& view = it->second;
    const auto parent = ProjectBranchWindow(BranchValue(view.call->args_.front()), ancestor, target);
    if (!parent) return nullptr;
    return MakeAliasingMemRef(parent, view.offset,
                              GetDefinedMemRef(GetTileTypeWithMemRef(value->GetType()))->size_, value->span_);
  }

  VarPtr BranchCover(const VarPtr& value) const {
    const auto it = branch_views_.find(value.get());
    return it == branch_views_.end() ? value : it->second.cover;
  }

  VarPtr BranchViewRoot(const VarPtr& value) const {
    const auto it = branch_views_.find(value.get());
    return it == branch_views_.end() ? value : it->second.root;
  }

  static bool CanCoverSiblingSlices(const CallPtr& slice, const TileTypePtr& tile) {
    if (slice->args_.size() > 4) {
      const auto dropped = As<MakeTuple>(slice->args_[4]);
      if (!dropped || !dropped->elements_.empty()) return false;
    }
    const auto parent = GetTileTypeWithMemRef(slice->args_.front()->GetType());
    return parent->shape_.size() == tile->shape_.size() &&
           ValidExtentsEqual(GetValidShape(tile), tile->shape_);
  }

  // Two slices at the same origin may be siblings even when one contains all the
  // other's bytes. Recreate the smaller descriptor at offset zero in the moved
  // sibling so both results depend on one write to the declared slot.
  CallPtr SliceFromCoveringSibling(const VarPtr& cover, const VarPtr& value) const {
    const auto large = branch_views_.find(cover.get());
    const auto small = branch_views_.find(value.get());
    if (large == branch_views_.end() || small == branch_views_.end()) return nullptr;
    const auto& outer = large->second.call;
    const auto& inner = small->second.call;
    if (!IsOp(outer, "tile.slice") || !IsOp(inner, "tile.slice") ||
        BranchValue(outer->args_.front()) != BranchValue(inner->args_.front())) {
      return nullptr;
    }
    const auto tile = GetTileTypeWithMemRef(cover->GetType());
    const auto view = GetTileTypeWithMemRef(value->GetType());
    const auto shape = As<MakeTuple>(inner->args_.at(1));
    if (!CanCoverSiblingSlices(outer, tile) || !shape || shape->elements_.size() != tile->shape_.size() ||
        GetDefinedMemRef(view)->size_ > GetDefinedMemRef(tile)->size_ ||
        CompareBaseAddress(GetDefinedMemRef(view), GetDefinedMemRef(tile)) != AddressRelation::kSame) {
      return nullptr;
    }
    for (size_t i = 0; i < tile->shape_.size(); ++i) {
      if (ProveValidExtentLessEqual(shape->elements_[i], tile->shape_[i]) != ProofResult::kTrue) {
        return nullptr;
      }
    }
    auto slice = MutableCopy(inner);
    slice->args_[0] = cover;
    slice->args_[2] = std::make_shared<MakeTuple>(
        std::vector<ExprPtr>(tile->shape_.size(), MakeZeroByteOffset()), inner->span_);
    return slice;
  }

  // Rebuild each original descriptor from the relocated data, retaining view operands
  // such as runtime valid extents. Cache shared prefixes and identical yield positions.
  VarPtr RebuildBranchView(const VarPtr& value, const std::map<const Var*, CallPtr>& sibling_slices,
                           std::map<const Var*, VarPtr>* rebuilt, std::vector<StmtPtr>* statements) const {
    if (auto it = rebuilt->find(value.get()); it != rebuilt->end()) {
      return it->second;
    }
    const auto& original = branch_views_.at(value.get());
    const auto sibling = sibling_slices.find(value.get());
    const auto& call = sibling == sibling_slices.end() ? original.call : sibling->second;
    const auto offset = sibling == sibling_slices.end() ? original.offset : MakeZeroByteOffset();
    auto args = call->args_;
    const auto parent = RebuildBranchView(BranchValue(args.front()), sibling_slices, rebuilt, statements);
    args.front() = parent;
    const auto size = GetDefinedMemRef(GetTileTypeWithMemRef(value->GetType()))->size_;
    const auto window = MakeAliasingMemRef(GetDefinedMemRef(GetTileTypeWithMemRef(parent->GetType())), offset,
                                           size, value->span_);
    const auto type = CloneTypeWithMemRef(value->GetType(), window);
    const auto view = std::make_shared<Var>(value->name_hint_ + "_mv_view", type, value->span_);
    const auto expr =
        std::make_shared<Call>(call->op_, std::move(args), call->kwargs_, call->attrs_, type, call->span_);
    statements->push_back(std::make_shared<AssignStmt>(view, expr, value->span_));
    rebuilt->emplace(value.get(), view);
    return view;
  }

  StorageNameSupply names_;

  // The enabled pipeline establishes each phi's target before planning. Never
  // choose a branch input as a new target here: it may remain independently live
  // after the IfStmt. Both arms must explicitly write the declared destination.
  StmtPtr FixupCanonicalIf(const IfStmtPtr& branch) {
    auto then_body = FixupCanonicalBoundary(branch->then_body_, branch->return_vars_, branch->span_);
    auto else_body = branch->else_body_;
    if (else_body) else_body = FixupCanonicalBoundary(else_body, branch->return_vars_, branch->span_);
    if (then_body == branch->then_body_ && else_body == branch->else_body_) return branch;
    auto result = MutableCopy(branch);
    result->then_body_ = std::move(then_body);
    result->else_body_ = std::move(else_body);
    return result;
  }

  // Before PYPTO packing, propagate only the storage identity of repaired
  // inputs. A view of a forwarded result must already extend its new lifetime.
  // Leave ordinary copies and their ordering to post-packing yield repair.
  void ForwardRepairedResult(const ExprPtr& value, VarPtr& result) {
    const auto source = AsVarLike(value);
    if (!source || !repaired_tile_aliases_.count(source.get())) return;
    const auto input = GetTileTypeWithMemRef(source->GetType());
    const auto output = GetTileTypeWithMemRef(result->GetType());
    if (!SameKnownTileMemorySpace(input, output)) return;
    if (!SamePhysicalWindow(GetDefinedMemRef(input), GetDefinedMemRef(output))) {
      const auto type = CloneTypeWithMemRef(output, GetDefinedMemRef(input));
      auto replacement = std::make_shared<Var>(result->name_hint_, type, result->span_);
      var_remap_[result.get()] = replacement;
      result = replacement;
    }
    repaired_tile_aliases_.insert(result.get());
  }

  // Group by repaired SSA values in both arms (including plain renames),
  // never by shared addresses alone. Preserve each result's storage contract.
  std::vector<size_t> VecJoinGroups(const IfStmtPtr& branch, const BranchPlan::Positions& positions) const {
    std::map<std::tuple<VarPtr, VarPtr, bool>, size_t> groups;
    std::vector<size_t> leader(branch->return_vars_.size());
    std::iota(leader.begin(), leader.end(), size_t{0});
    for (const auto& [i, position] : positions) {
      if (position.reuse_gather) continue;
      const auto key =
          std::make_tuple(BranchValue(branch->then_body_->yield_values_[i]),
                          BranchValue(branch->else_body_->yield_values_[i]), position.preserve_input);
      const auto [it, inserted] = groups.emplace(key, i);
      if (!inserted &&
          structural_equal(branch->return_vars_[i]->GetType(), branch->return_vars_[it->second]->GetType())) {
        leader[i] = it->second;
      }
    }
    return leader;
  }

  // Each connected group of inherited windows can keep one consistent
  // source-to-destination mapping. Prefer stationary results: changing the
  // destination of a sibling must never overwrite a forwarded value. Compare
  // each mapping to one representative, not every pair of tuple positions.
  static std::set<size_t> VecDestinationsToSeparate(const IfStmtPtr& branch,
                                                    const BranchPlan::Positions& positions,
                                                    const std::vector<size_t>& leader) {
    const auto& left = branch->then_body_->yield_values_;
    const auto& right = branch->else_body_->yield_values_;
    const size_t count = branch->return_vars_.size();
    std::set<size_t> separate;
    std::vector<MemRefPtr> targets(count), sources(count);
    for (const auto& [i, position] : positions) {
      if (leader[i] != i) continue;
      auto target = GetDefinedMemRef(GetTileTypeWithMemRef(left[i]->GetType()));
      auto source = GetDefinedMemRef(GetTileTypeWithMemRef(right[i]->GetType()));
      if (position.preserve_input && !SamePhysicalWindow(target, source)) {
        separate.insert(i);
        continue;
      }
      targets[i] = target;
      sources[i] = source;
    }
    if (positions.size() < 2) return separate;
    const auto regions = CarryRangeIndex(targets).OverlapRegions(count);
    // Absent a stationary result, retain the mapping that lets the most
    // siblings keep their original binding (including later carry inputs).
    std::vector<size_t> uses(count), anchor(count, count);
    for (auto first : leader) ++uses[first];
    for (size_t i = 0; i < count; ++i) {
      if (!targets[i]) continue;
      auto& kept = anchor[regions[i]];
      if (kept == count || SamePhysicalWindow(targets[i], sources[i]) ||
          (!SamePhysicalWindow(targets[kept], sources[kept]) && uses[i] > uses[kept])) {
        kept = i;
      }
    }
    for (size_t i = 0; i < count; ++i) {
      if (!targets[i] || SamePhysicalWindow(targets[i], sources[i])) continue;
      const auto kept = anchor[regions[i]];
      if (kept == i ||
          (SamePhysicalWindow(targets[i], targets[kept]) && SamePhysicalWindow(sources[i], sources[kept]))) {
        continue;
      }
      if (!CopiesAgreeOnOverlap(right[i], left[i], right[kept], left[kept])) separate.insert(i);
    }
    for (size_t i = 0; i < count; ++i) {
      if (leader[i] != i && separate.count(leader[i])) separate.insert(i);
    }
    return separate;
  }

  IfStmtPtr FixupProtectedVecIf(const IfStmtPtr& branch, const BranchPlan::Positions& positions) {
    INTERNAL_CHECK_SPAN(branch->HasElse(), branch->span_) << "A protected Vec join requires an else arm";
    // Examine the final windows after nested joins have been repaired. Only
    // selected positions get copies. Read them before any legacy sibling copy
    // can overwrite a source, and leave all other yields to normal fixup.
    const auto leader = VecJoinGroups(branch, positions);
    const auto separate = VecDestinationsToSeparate(branch, positions, leader);
    if (separate.empty()) return branch;
    std::vector<std::pair<size_t, size_t>> duplicates;
    std::vector<VarPtr> destinations(branch->return_vars_.size());
    auto result = MutableCopy(branch);
    for (size_t i : separate) {
      const auto& result_var = branch->return_vars_[i];
      const auto result_tile = GetTileTypeWithMemRef(result_var->GetType());
      const auto then_tile = GetTileTypeWithMemRef(branch->then_body_->yield_values_[i]->GetType());
      const auto else_tile = GetTileTypeWithMemRef(branch->else_body_->yield_values_[i]->GetType());
      auto target = GetDefinedMemRef(else_tile);
      if (leader[i] != i) {
        target = GetDefinedMemRef(GetTileTypeWithMemRef(destinations[leader[i]]->GetType()));
        duplicates.emplace_back(i, leader[i]);
      } else if (!positions.at(i).reuse_gather) {
        const auto size = std::max(
            {target->size_, GetDefinedMemRef(then_tile)->size_, GetDefinedMemRef(result_tile)->size_});
        const auto base =
            std::make_shared<Var>(names_.Fresh("mem_branch_result_"), GetPtrType(), branch->span_);
        target = std::make_shared<MemRef>(base, int64_t{0}, size, branch->span_);
        pending_allocs_.push_back(CreateAllocStatement(target, MemorySpace::Vec));
      }
      const auto type = CloneTypeWithMemRef(result_tile, target, MemorySpace::Vec);
      const auto replacement = std::make_shared<Var>(result_var->name_hint_, type, result_var->span_);
      destinations[i] = replacement;
      result->return_vars_[i] = replacement;
      var_remap_[result_var.get()] = replacement;
      repaired_tile_aliases_.insert(replacement.get());
    }
    // Schedule one transfer per destination. Preserve all result handles and
    // their uses, so the shared allocation stays live through the last use.
    for (const auto& pair : duplicates) destinations[pair.first] = nullptr;
    const auto repair = [&](const ControlFlowBodyPtr& arm) {
      auto body = FixupCanonicalBoundary(arm, destinations, branch->span_);
      if (duplicates.empty()) return body;
      auto values = body->yield_values_;
      for (const auto& [i, first] : duplicates) values[i] = values[first];
      return body->WithYieldValues(std::move(values));
    };
    result->then_body_ = repair(branch->then_body_);
    result->else_body_ = repair(branch->else_body_);
    return result;
  }

  StmtPtr FixupCanonicalLoop(const LoopStmtPtr& loop) {
    // Tensor descriptors are reanchored by their dedicated boundary logic.
    // This fixup only reconciles Tile storage; preserve Tensor-only bodies,
    // including their writeback statements and sequence structure at zero trips.
    if (std::none_of(loop->iter_args_.begin(), loop->iter_args_.end(),
                     [](const IterArgPtr& argument) { return As<TileType>(argument->GetType()); })) {
      return loop;
    }
    if (!LoopMayExecute(loop, false)) {
      // The body cannot run, so no transfer into a carry is needed. Give the
      // unreachable boundary canonical identity yields rather than requesting
      // an unsupported copy solely to reconcile its dead source storage.
      std::vector<ExprPtr> values(loop->iter_args_.begin(), loop->iter_args_.end());
      return loop->WithBody(std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{}, std::move(values),
                                                              loop->span_, loop->body_->yield_span_));
    }
    std::vector<VarPtr> targets(loop->iter_args_.begin(), loop->iter_args_.end());
    auto body = FixupCanonicalBoundary(loop->body_, targets, loop->span_);
    return body == loop->body_ ? loop : loop->WithBody(std::move(body));
  }

  ControlFlowBodyPtr FixupCanonicalBoundary(const ControlFlowBodyPtr& body,
                                            const std::vector<VarPtr>& targets, const Span& span) {
    const auto& yield = body;
    std::vector<ExprPtr> values = yield ? yield->yield_values_ : std::vector<ExprPtr>{};
    std::vector<MemRefPtr> destinations(targets.size());
    std::vector<CarryCopy> copies;
    for (size_t i = 0; i < targets.size(); ++i) {
      if (!targets[i]) continue;  // Unprotected sibling in a functional Vec join.
      auto target_tile = GetTileTypeWithMemRef(targets[i]->GetType());
      if (!target_tile) continue;
      CHECK_SPAN(yield && i < values.size(), span)
          << "Buffer IR storage legalization requires every region to yield every tile result";
      auto source = AsVarLike(values[i]);
      auto source_tile = source ? GetTileTypeWithMemRef(source->GetType()) : nullptr;
      CHECK_SPAN(source_tile, span)
          << "Buffer IR storage legalization requires tile yields to be storage variables";
      auto target = GetDefinedMemRef(target_tile);
      destinations[i] = target;
      auto source_memref = GetDefinedMemRef(source_tile);
      if (SamePhysicalWindow(source_memref, target)) continue;
      CHECK_SPAN(CompareBaseAddress(source_memref, target) == AddressRelation::kDifferent, span)
          << "Buffer IR storage legalization cannot reconcile ambiguous views of one destination";
      const auto source_memory = source_tile->GetMemorySpace();
      const auto target_memory = target_tile->GetMemorySpace();
      CHECK_SPAN(source_memory && target_memory && IsTileMoveEverSupported(*source_memory, *target_memory),
                 span)
          << "Buffer IR cannot reconcile region storage with an unsupported tile.move memory-space pair";
      auto [moved, move] = CreateTileMove(source, target, target_tile->GetMemorySpace(), true);
      copies.push_back({i, source, moved, move, source_memref, target, target_tile->GetMemorySpace()});
    }
    if (copies.empty()) return body;
    const CarryRangeIndex index(destinations);
    CHECK_SPAN(index.OverlappingPairs().empty(), span)
        << "Buffer IR region transfers require independent destination windows";
    // Snapshot each source that another transfer may overwrite. This deliberately
    // uses overlap existence queries, not an O(k^2) graph for broad/fanout views.
    // Every snapshot precedes every destination write: swaps, cycles, partial
    // overlap and fanout therefore share one O(k log k) algorithm.
    std::vector<StmtPtr> moves;
    for (auto& copy : copies) {
      if (index.AnyOverlap(copy.src_memref)) SpillCarrySource(&copy, &moves);
    }
    for (const auto& copy : copies) {
      moves.push_back(copy.move_stmt);
      values[copy.index] = copy.moved_var;
    }
    auto updated = yield->WithYieldValues(std::move(values));
    return transform_utils::AppendInTrailingScope(updated, moves);
  }

  /// One reconciling copy for one loop carry: `dst_memref <- source`.
  struct CarryCopy {
    size_t index;                           ///< iter_arg / yield position
    VarPtr source;                          ///< what the copy reads
    VarPtr moved_var;                       ///< the copy's LHS, replacing the yield value
    StmtPtr move_stmt;                      ///< the `tile.move` itself
    MemRefPtr src_memref;                   ///< byte range the copy reads
    MemRefPtr dst_memref;                   ///< the carry buffer the copy writes
    std::optional<MemorySpace> dst_memory;  ///< memory space of `dst_memref`
  };

  std::vector<StmtPtr> pending_allocs_;
  uint64_t spill_counter_ = 0;

  /// Byte ranges grouped by allocation, so overlap questions are index lookups
  /// rather than all-pairs scans.
  ///
  /// Within an allocation the constant-offset ranges are sorted by start, which
  /// makes both users linear-after-sort: the pairwise-overlap check only has to
  /// compare neighbours (sorted by start, if any two ranges overlap then some
  /// adjacent pair does), and a query binary-searches to its first candidate and
  /// stops at the first range past its end. A range whose offset is not constant
  /// has no position on that axis, so it is kept aside and treated as touching
  /// everything in its allocation — the same conservative answer
  /// `MemRef::MayAlias` gives.
  class CarryRangeIndex {
   public:
    /// `ranges[i]` is the byte range owned by carry `i`; a null entry is skipped.
    explicit CarryRangeIndex(const std::vector<MemRefPtr>& ranges) {
      for (size_t i = 0; i < ranges.size(); ++i) {
        if (!ranges[i]) continue;
        const Var* base = ranges[i]->base_.get();
        auto offset = As<ConstInt>(ranges[i]->byte_offset_);
        if (!offset) {
          unpositioned_[base].push_back(i);
          continue;
        }
        const int64_t begin = offset->value_;
        positioned_[base].push_back(Entry{begin, RangeEnd(begin, ranges[i]->size_, ranges[i]->span_), i});
      }
      for (auto& [base, entries] : positioned_) {
        static_cast<void>(base);
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
          if (a.begin != b.begin) return a.begin < b.begin;
          if (a.end != b.end) return a.end > b.end;
          return a.index < b.index;
        });
        auto& maxima = prefix_end_[base];
        for (const auto& entry : entries) {
          maxima.push_back(maxima.empty() ? entry.end : std::max(maxima.back(), entry.end));
        }
      }
    }

    // Label connected byte ranges by an input index. A symbolic offset can touch
    // any byte of its allocation. Merely adjacent constant windows stay independent.
    [[nodiscard]] std::vector<size_t> OverlapRegions(size_t count) const {
      std::vector<size_t> region(count);
      for (const auto& [base, loose] : unpositioned_) {
        for (size_t i : loose) region[i] = loose.front();
      }
      for (const auto& [base, entries] : positioned_) {
        if (auto loose = unpositioned_.find(base); loose != unpositioned_.end()) {
          for (const auto& entry : entries) region[entry.index] = loose->second.front();
          continue;
        }
        size_t first = entries.front().index;
        int64_t end = entries.front().end;
        for (const auto& entry : entries) {
          if (entry.begin >= end) first = entry.index;
          region[entry.index] = first;
          end = std::max(end, entry.end);
        }
      }
      return region;
    }

    /// Bounded existence query for general overlapping source windows.
    [[nodiscard]] bool AnyOverlap(const MemRefPtr& query) const {
      const auto* base = query->base_.get();
      if (unpositioned_.count(base) != 0) return true;
      auto found = positioned_.find(base);
      if (found == positioned_.end() || found->second.empty()) return false;
      auto offset = As<ConstInt>(query->byte_offset_);
      if (!offset) return true;
      const auto& entries = found->second;
      const auto end = RangeEnd(offset->value_, query->size_, query->span_);
      auto limit = std::lower_bound(entries.begin(), entries.end(), end,
                                    [](const Entry& entry, int64_t value) { return entry.begin < value; });
      if (limit == entries.begin()) return false;
      return prefix_end_.at(base)[static_cast<size_t>(limit - entries.begin() - 1)] > offset->value_;
    }

    /// Call `fn(i)` for every indexed range that may overlap `query`.
    template <typename Fn>
    void ForEachOverlapping(const MemRefPtr& query, const Fn& fn) const {
      const Var* base = query->base_.get();
      if (auto loose = unpositioned_.find(base); loose != unpositioned_.end()) {
        for (size_t i : loose->second) fn(i);
      }
      auto bucket = positioned_.find(base);
      if (bucket == positioned_.end()) return;
      const auto& entries = bucket->second;

      auto offset = As<ConstInt>(query->byte_offset_);
      if (!offset) {  // unknown position — conservatively touches the whole allocation
        for (const Entry& entry : entries) fn(entry.index);
        return;
      }
      const int64_t begin = offset->value_;
      const int64_t end = RangeEnd(begin, query->size_, query->span_);
      // Skip every prefix ending before the queried window.
      const auto& maxima = prefix_end_.at(base);
      auto first = std::upper_bound(maxima.begin(), maxima.end(), begin);
      auto it = entries.begin() + (first - maxima.begin());
      for (; it != entries.end() && it->begin < end; ++it) {
        if (it->end > begin) fn(it->index);
      }
    }

    // In increasing start order, the previous interval ending furthest right covers
    // every byte the next interval shares with earlier results. Checking that witness
    // extends agreement on those bytes to the whole component. Keep the furthest writer
    // as well: two stationary results need no check, but a write must agree with both.
    // At a shared start, the widest result gets the first chance to supply a sibling view.
    [[nodiscard]] std::vector<std::vector<size_t>> BranchOverlapWitnesses(
        const std::vector<CarryCopy>& copies, size_t count) const {
      std::vector<size_t> rank(count, copies.size());
      for (size_t i = 0; i < copies.size(); ++i) rank[copies[i].index] = i;
      std::vector<std::vector<size_t>> overlaps(count);
      auto record = [&](size_t a, size_t b) {
        if (rank[b] < rank[a]) std::swap(a, b);
        if (a != b && rank[a] < copies.size()) overlaps[a].push_back(b);
      };
      for (const auto& [base, entries] : positioned_) {
        const Entry* frontier = nullptr;
        const Entry* writer = nullptr;
        const Entry* same_start = nullptr;
        for (const auto& entry : entries) {
          if (entry.end <= entry.begin) continue;
          if (!same_start || entry.begin != same_start->begin) same_start = &entry;
          if (same_start != &entry) record(same_start->index, entry.index);
          if (frontier && frontier != same_start && frontier->end > entry.begin) {
            record(frontier->index, entry.index);
          }
          if (writer && writer != frontier && writer != same_start && writer->end > entry.begin) {
            record(writer->index, entry.index);
          }
          if (!frontier || entry.end > frontier->end) frontier = &entry;
          if (rank[entry.index] < copies.size() && (!writer || entry.end > writer->end)) writer = &entry;
        }
      }
      // An unknown offset can touch the whole allocation. Anchor its component on a
      // writer when available, and still check the concrete intervals among themselves.
      for (const auto& [base, loose] : unpositioned_) {
        const auto anchor = *std::min_element(loose.begin(), loose.end(),
                                              [&](size_t a, size_t b) { return rank[a] < rank[b]; });
        for (size_t i : loose) record(anchor, i);
        if (auto it = positioned_.find(base); it != positioned_.end()) {
          for (const auto& entry : it->second) record(anchor, entry.index);
        }
      }
      return overlaps;
    }

    /// Every pair of indexed ranges that overlaps, as (lower index, higher index).
    [[nodiscard]] std::vector<std::pair<size_t, size_t>> OverlappingPairs() const {
      std::vector<std::pair<size_t, size_t>> pairs;
      for (const auto& [base, entries] : positioned_) {
        for (size_t n = 1; n < entries.size(); ++n) {
          if (entries[n].begin < entries[n - 1].end) {
            pairs.emplace_back(std::minmax(entries[n - 1].index, entries[n].index));
          }
        }
        // An unpositioned range conservatively covers its whole allocation, so it
        // conflicts with every other range there. One witness is enough to report.
        auto loose = unpositioned_.find(base);
        if (loose != unpositioned_.end() && !entries.empty()) {
          pairs.emplace_back(std::minmax(loose->second.front(), entries.front().index));
        }
      }
      for (const auto& [base, loose] : unpositioned_) {
        static_cast<void>(base);
        if (loose.size() > 1) pairs.emplace_back(std::minmax(loose[0], loose[1]));
      }
      return pairs;
    }

   private:
    struct Entry {
      int64_t begin;
      int64_t end;
      size_t index;
    };

    /// One past the last byte of `[begin, begin + size)`, as a signed offset.
    ///
    /// `MemRef::size_` is unsigned and the interval arithmetic below is signed,
    /// so a size past `INT64_MAX` or a sum that wraps would silently corrupt both
    /// the sort order and every overlap answer derived from it. No on-chip buffer
    /// comes anywhere near that, so a violation is a corrupt MemRef rather than
    /// something to accommodate.
    static int64_t RangeEnd(int64_t begin, uint64_t size, const Span& span) {
      constexpr auto kMax = std::numeric_limits<int64_t>::max();
      INTERNAL_CHECK_SPAN(size <= static_cast<uint64_t>(kMax), span)
          << "Internal error: MemRef size " << size << " does not fit a signed byte offset";
      const auto signed_size = static_cast<int64_t>(size);
      INTERNAL_CHECK_SPAN(begin <= kMax - signed_size, span)
          << "Internal error: MemRef byte range [" << begin << ", +" << size << ") overflows";
      return begin + signed_size;
    }
    std::map<const Var*, std::vector<Entry>> positioned_;
    std::map<const Var*, std::vector<int64_t>> prefix_end_;
    std::map<const Var*, std::vector<size_t>> unpositioned_;
  };

  // Visit source regions in sink-first order so an acyclic transfer chain needs
  // no scratch. Every copy is one edge even if its window meets k other copies.
  std::vector<size_t> OrderBranchCopies(std::vector<CarryCopy>* copies, const CarryRangeIndex& targets,
                                        std::vector<StmtPtr>* moves) {
    const size_t count = copies->size();
    std::vector<size_t> order(count);
    std::iota(order.begin(), order.end(), size_t{0});
    if (std::none_of(copies->begin(), copies->end(),
                     [&](const CarryCopy& copy) { return targets.AnyOverlap(copy.src_memref); })) {
      return order;
    }
    order.clear();
    std::vector<MemRefPtr> windows;
    windows.reserve(2 * count);  // Each copy contributes its source, then its destination.
    for (const auto& copy : *copies) {
      windows.push_back(copy.src_memref);
      windows.push_back(copy.dst_memref);
    }
    const auto region = CarryRangeIndex(windows).OverlapRegions(windows.size());
    std::vector<std::vector<size_t>> edges(windows.size()), readers(windows.size());
    for (size_t i = 0; i < count; ++i) {
      edges[region[2 * i]].push_back(region[2 * i + 1]);
      readers[region[2 * i]].push_back(i);
    }
    std::vector<size_t> nodes(windows.size());
    std::iota(nodes.begin(), nodes.end(), size_t{0});
    const auto components = StronglyConnectedComponents(edges, std::vector<char>(nodes.size(), 1), nodes);
    std::vector<size_t> victims;
    std::vector<std::vector<MemRefPtr>> writes(windows.size());
    for (const auto& component : components) {
      for (size_t source : component) {
        // Writes from earlier regions and intra-region copies may clobber a
        // reader. Check actual byte windows before saving any of its data.
        for (size_t i : readers[source]) writes[region[2 * i + 1]].push_back(windows[2 * i + 1]);
        const CarryRangeIndex clobbers(writes[source]);
        for (size_t i : readers[source]) {
          if (clobbers.AnyOverlap(windows[2 * i])) victims.push_back(i);
          order.push_back(i);
        }
      }
    }
    SnapshotBranchSources(copies, victims, moves);
    return order;
  }

  // Multiple shifted slices can share one backing-tile snapshot. For sparse
  // views of a large parent, saving individual slices can use less scratch.
  void SnapshotBranchSources(std::vector<CarryCopy>* copies, const std::vector<size_t>& victims,
                             std::vector<StmtPtr>* moves) {
    std::map<const Var*, uint64_t> remaining;
    for (size_t i : victims) {
      const auto& copy = (*copies)[i];
      const auto root = BranchViewRoot(copy.source);
      const auto root_memref = GetDefinedMemRef(GetTileTypeWithMemRef(root->GetType()));
      auto& bytes = remaining.try_emplace(root.get(), root_memref->size_).first->second;
      bytes -= std::min(bytes, copy.src_memref->size_);
    }
    std::map<const Var*, VarPtr> snapshots;
    for (size_t i : victims) {
      auto& copy = (*copies)[i];
      const auto root = BranchViewRoot(copy.source);
      if (remaining.at(root.get()) == 0) {
        if (!snapshots.count(root.get())) snapshots.emplace(root.get(), SnapshotTile(root, moves));
        SetCopySource(&copy, RebuildBranchView(copy.source, {}, &snapshots, moves));
      } else {
        SpillCarrySource(&copy, moves);
      }
    }
  }

  ControlFlowBodyPtr InsertYieldCopies(const ControlFlowBodyPtr& body, const std::vector<CarryCopy>& copies,
                                       const std::vector<size_t>& order, std::vector<StmtPtr> moves,
                                       const std::map<size_t, BranchTransfer>& transfers = {}) {
    auto values = body->yield_values_;
    for (size_t idx : order) {
      const auto& copy = copies[idx];
      values[copy.index] = copy.moved_var;
      moves.push_back(copy.move_stmt);
    }
    for (const auto& copy : copies) {
      const auto it = transfers.find(copy.index);
      if (it == transfers.end()) continue;
      std::map<const Var*, VarPtr> rebuilt{{it->second.source.get(), copy.moved_var}};
      for (size_t position : it->second.positions) {
        values[position] = RebuildBranchView(BranchValue(body->yield_values_[position]),
                                             it->second.sibling_slices, &rebuilt, &moves);
      }
    }
    return transform_utils::AppendInTrailingScope(body->WithYieldValues(std::move(values)), moves);
  }

  /// The byte range each carry owns, indexed by iter_arg position (null when the
  /// carry is not a tile with a MemRef).
  static std::vector<MemRefPtr> CollectCarryRanges(const LoopStmtPtr& loop) {
    std::vector<MemRefPtr> ranges(loop->iter_args_.size());
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      // AsVarLike: a nested loop seeds its carries from the enclosing loop's
      // IterArg, which As<Var> would skip -- and skipping it is exactly how two
      // nested carries seeded from one outer carry would slip past the check below.
      auto init_var = AsVarLike(loop->iter_args_[i]->initValue_);
      if (!init_var) continue;
      auto init_tile = GetTileTypeWithMemRef(init_var->GetType());
      if (!init_tile) continue;
      ranges[i] = GetDefinedMemRef(init_tile);
    }
    return ranges;
  }

  /// Reject a loop whose carries do not each own their buffer.
  ///
  /// Two carries whose buffers overlap cannot both survive an iteration: whatever
  /// order the writebacks run in, the second one destroys the first. The usual
  /// source is seeding two `pl.range` carries from one tile (`lag1 = one;
  /// lag2 = one`), which makes both carries that tile's buffer. That is a real
  /// limitation of the carry lowering rather than a compiler invariant, so it is
  /// reported to the author -- and reported here, where the carries are still
  /// named, rather than downstream as a degenerate `tile.move` onto itself.
  ///
  /// Byte ranges, not allocations: disjoint slices of one declared multi-slot
  /// buffer are independent carries and stay legal.
  static void RejectOverlappingCarryBuffers(const LoopStmtPtr& loop, const CarryRangeIndex& index) {
    for (const auto& [lhs, rhs] : index.OverlappingPairs()) {
      CHECK_SPAN(false, loop->span_)
          << "Loop-carried values '" << loop->iter_args_[lhs]->name_hint_ << "' and '"
          << loop->iter_args_[rhs]->name_hint_
          << "' share the same on-chip buffer, so one iteration cannot preserve both. Give each "
             "loop-carried tile its own initial value -- build them with separate ops instead of "
             "seeding both from the same tile.";
    }
  }

  /// Order the carry copies so none overwrites a buffer another still reads.
  ///
  /// `pl.yield_` rebinds every carry at once, but the copies realizing it run in
  /// sequence, so copy A must precede copy B whenever A reads the buffer B
  /// writes. Emitting them in iter_arg order instead collapses a shift register:
  /// for `lag2 = lag1; lag1 = v`, writing lag1's buffer first makes lag2 read the
  /// new lag1 and the loop silently carries `lag2 == lag1` ([#2481]).
  ///
  /// Returns indices into `*copies` in emission order. A copy cycle — the swap
  /// `a, b = b, a`, where each carry's value lives in the other's buffer — has no
  /// valid order, so its members are spilled into scratch buffers first (appended
  /// to `*spills`, which the caller emits ahead of every copy) and their copies
  /// read the spills instead. A spill destination is a fresh allocation nothing
  /// else writes, so spilling removes every outgoing edge of the spilled copy.
  ///
  /// The graph is built once and consumed incrementally: a spill drops only the
  /// spilled copy's own outgoing edges, so the traversal resumes where it stalled
  /// instead of rebuilding anything. Victims come from the residual graph's
  /// strongly connected components, so a node merely downstream of a cycle is
  /// never spilled, and one victim set is enough to leave the residual acyclic —
  /// the traversal stalls at most once.
  ///
  /// Cost is O(k log k + E) in one loop's carry count k: `carry_index` answers each
  /// source with a binary search plus one step per range it actually overlaps, so
  /// k carries on disjoint slots of one allocation cost k lookups rather than k^2
  /// pairwise tests, and every edge is relaxed at most once.
  std::vector<size_t> OrderCarryCopies(std::vector<CarryCopy>* copies, const CarryRangeIndex& carry_index,
                                       std::vector<StmtPtr>* spills) {
    const size_t count = copies->size();

    // A copy writes its carry's byte range, so `carry_index` — built over exactly
    // those ranges — already indexes every destination. Map the carry positions it
    // reports back onto copy positions; a carry with no copy has nothing to order.
    std::map<size_t, size_t> copy_of_carry;
    for (size_t j = 0; j < count; ++j) copy_of_carry.emplace((*copies)[j].index, j);

    // A copy reads its source's byte range and writes its destination's, so two
    // copies conflict exactly when one's source overlaps the other's destination.
    std::vector<std::vector<size_t>> successors(count);
    std::vector<size_t> in_degree(count, 0);
    for (size_t i = 0; i < count; ++i) {
      carry_index.ForEachOverlapping((*copies)[i].src_memref, [&](size_t carry) {
        auto hit = copy_of_carry.find(carry);
        if (hit == copy_of_carry.end() || hit->second == i) return;
        successors[i].push_back(hit->second);  // i reads what hit->second overwrites
        ++in_degree[hit->second];
      });
    }

    std::vector<size_t> order;
    order.reserve(count);
    std::vector<bool> emitted(count, false);
    std::vector<size_t> ready;
    for (size_t i = 0; i < count; ++i) {
      if (in_degree[i] == 0) ready.push_back(i);
    }

    auto release = [&](size_t node) {
      for (size_t next : successors[node]) {
        if (--in_degree[next] == 0 && !emitted[next]) ready.push_back(next);
      }
      successors[node].clear();
    };

    while (order.size() < count) {
      if (!ready.empty()) {
        const size_t node = ready.back();
        ready.pop_back();
        if (emitted[node]) continue;
        // Kahn: every predecessor is already emitted, and an edge means "must run
        // before", so appending here builds the emission order directly.
        emitted[node] = true;
        order.push_back(node);
        release(node);
        continue;
      }

      // Nothing is runnable, so every remaining copy sits on or behind a cycle.
      // Take victims from the strongly connected components rather than from the
      // first node that still has an outgoing edge: such a node need not be on a
      // cycle at all, and spilling one that merely sits downstream of one costs a
      // scratch buffer without unblocking anything. One victim per component, all
      // of them in this round, so k/2 independent two-cycles cost a single pass.
      const std::vector<size_t> victims = CycleVictims(successors, emitted);
      INTERNAL_CHECK_SPAN(!victims.empty(), (*copies)[0].source->span_)
          << "Internal error: loop-carry copy ordering stalled with no cycle to break";
      // CycleVictims returns a set that leaves the residual acyclic, so Kahn
      // drains the rest without stalling again.
      for (size_t victim : victims) {
        SpillCarrySource(&(*copies)[victim], spills);
        release(victim);
        if (in_degree[victim] == 0 && !emitted[victim]) ready.push_back(victim);
      }
    }
    return order;
  }

  /// The strongly connected components of `nodes`, using only edges between
  /// nodes still marked active.
  ///
  /// Tarjan, iteratively so a deep chain cannot overflow the stack. Restricting
  /// to a node subset is what lets the caller re-decompose one component without
  /// walking the whole graph again.
  static std::vector<std::vector<size_t>> StronglyConnectedComponents(
      const std::vector<std::vector<size_t>>& successors, const std::vector<char>& active,
      const std::vector<size_t>& nodes) {
    constexpr size_t kUnvisited = std::numeric_limits<size_t>::max();
    const size_t count = successors.size();
    std::vector<size_t> index(count, kUnvisited);
    std::vector<size_t> lowlink(count, 0);
    std::vector<char> in_subset(count, 0);
    std::vector<char> on_stack(count, 0);
    for (size_t node : nodes) in_subset[node] = 1;

    std::vector<size_t> component_stack;
    std::vector<std::vector<size_t>> components;
    size_t next_index = 0;

    for (size_t root : nodes) {
      if (!active[root] || index[root] != kUnvisited) continue;
      index[root] = lowlink[root] = next_index++;
      component_stack.push_back(root);
      on_stack[root] = 1;
      std::vector<std::pair<size_t, size_t>> frames{{root, size_t{0}}};

      while (!frames.empty()) {
        // Re-read the frame each step: descending can reallocate the vector.
        const size_t node = frames.back().first;
        if (frames.back().second < successors[node].size()) {
          const size_t next = successors[node][frames.back().second++];
          if (!in_subset[next] || !active[next]) continue;
          if (index[next] == kUnvisited) {
            index[next] = lowlink[next] = next_index++;
            component_stack.push_back(next);
            on_stack[next] = 1;
            frames.emplace_back(next, size_t{0});
          } else if (on_stack[next]) {
            lowlink[node] = std::min(lowlink[node], index[next]);
          }
          continue;
        }

        if (lowlink[node] == index[node]) {
          std::vector<size_t> component;
          while (true) {
            const size_t member = component_stack.back();
            component_stack.pop_back();
            on_stack[member] = 0;
            component.push_back(member);
            if (member == node) break;
          }
          components.push_back(std::move(component));
        }

        frames.pop_back();
        if (!frames.empty()) {
          const size_t parent = frames.back().first;
          lowlink[parent] = std::min(lowlink[parent], lowlink[node]);
        }
      }
    }
    return components;
  }

  /// A set of copies whose spilling leaves the residual graph acyclic.
  ///
  /// Every cycle lies inside one strongly connected component, so it is enough
  /// to make each component acyclic. Spilling a node drops all of its outgoing
  /// edges, which breaks every cycle through it -- but a component holding
  /// several cycles that do not all pass through one node stays cyclic after a
  /// single spill, so what is left of that component is decomposed again. The
  /// re-decomposition is confined to the component's own nodes: the caller gets
  /// one acyclic residual from one call and never re-walks the whole graph.
  ///
  /// Victims are always on a cycle at the moment they are chosen, so no scratch
  /// buffer is spent on a copy that merely sits downstream of one. The set is
  /// not guaranteed minimal -- a minimum feedback vertex set is NP-hard, and the
  /// lowest-numbered member is picked instead.
  ///
  /// Cost is O(k + E) for the first decomposition plus, per component that needs
  /// more than one spill, another pass over that component alone.
  static std::vector<size_t> CycleVictims(const std::vector<std::vector<size_t>>& successors,
                                          const std::vector<bool>& emitted) {
    const size_t count = successors.size();
    std::vector<char> active(count, 0);
    std::vector<size_t> all_nodes;
    for (size_t i = 0; i < count; ++i) {
      if (emitted[i]) continue;
      active[i] = 1;
      all_nodes.push_back(i);
    }

    std::vector<size_t> victims;
    std::vector<std::vector<size_t>> pending{std::move(all_nodes)};
    while (!pending.empty()) {
      const std::vector<size_t> subset = std::move(pending.back());
      pending.pop_back();
      for (auto& component : StronglyConnectedComponents(successors, active, subset)) {
        const bool has_self_edge = component.size() == 1 &&
                                   std::find(successors[component[0]].begin(), successors[component[0]].end(),
                                             component[0]) != successors[component[0]].end();
        if (component.size() < 2 && !has_self_edge) continue;

        const size_t victim = *std::min_element(component.begin(), component.end());
        victims.push_back(victim);
        active[victim] = 0;  // its outgoing edges are gone once it reads a spill

        // The rest of this component may still hold a cycle the victim was not on.
        std::vector<size_t> remainder;
        for (size_t member : component) {
          if (member != victim) remainder.push_back(member);
        }
        if (remainder.size() > 1) pending.push_back(std::move(remainder));
      }
    }
    return victims;
  }

  VarPtr SnapshotTile(const VarPtr& source, std::vector<StmtPtr>* spills) {
    auto src_tile = GetTileTypeWithMemRef(source->GetType());
    INTERNAL_CHECK_SPAN(src_tile, source->span_)
        << "Internal error: a loop-carry copy source must be a TileType with a MemRef";
    auto src_memref = GetDefinedMemRef(src_tile);
    auto src_memory = src_tile->GetMemorySpace();
    if (canonical_branch_storage_) {
      CHECK_SPAN(src_memory && IsTileMoveEverSupported(*src_memory, *src_memory), source->span_)
          << "Buffer IR cannot snapshot a transfer source without a supported same-space tile.move";
    }
    INTERNAL_CHECK_SPAN(src_memory.has_value(), source->span_)
        << "Internal error: a loop-carry copy source must carry a memory space to spill";

    // `mem_<space>_carry_spill_N` cannot collide with InitMemRef's
    // `mem_<space>_<N>`, which never has a non-numeric segment before its
    // counter, and the counter is per-function so two spills cannot collide
    // either. The name is cosmetic, but it has to stay unique for the
    // print -> parse roundtrip to rebind the same allocation.
    std::string space_str = MemorySpaceToString(*src_memory);
    std::transform(space_str.begin(), space_str.end(), space_str.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    const std::string base_name =
        canonical_branch_storage_ ? names_.Fresh("mem_" + space_str + "_carry_spill_")
                                  : "mem_" + space_str + "_carry_spill_" + std::to_string(spill_counter_++);
    auto scratch_base = std::make_shared<Var>(base_name, GetPtrType(), source->span_);
    auto scratch_memref =
        std::make_shared<MemRef>(scratch_base, static_cast<int64_t>(0), src_memref->size_, source->span_);
    pending_allocs_.push_back(CreateAllocStatement(scratch_memref, *src_memory));

    auto [spilled_var, spill_stmt] = CreateTileMove(source, scratch_memref, src_memory);
    spills->push_back(std::move(spill_stmt));

    return spilled_var;
  }

  void SetCopySource(CarryCopy* copy, const VarPtr& source) {
    copy->source = source;
    copy->src_memref = GetDefinedMemRef(GetTileTypeWithMemRef(source->GetType()));
    std::tie(copy->moved_var, copy->move_stmt) = CreateTileMove(source, copy->dst_memref, copy->dst_memory);
  }

  void SpillCarrySource(CarryCopy* copy, std::vector<StmtPtr>* spills) {
    SetCopySource(copy, SnapshotTile(copy->source, spills));
  }

  // Create a tile.move operation that copies source into target_memref's buffer.
  // Returns (moved_var, move_assign_stmt).
  std::pair<VarPtr, StmtPtr> CreateTileMove(const VarPtr& source, const MemRefPtr& target_memref,
                                            std::optional<MemorySpace> target_memory,
                                            bool unique_name = false) {
    return CreateStorageMove(
        source, target_memref, target_memory, [this](const ExprPtr& expr) { return VisitExpr(expr); },
        canonical_branch_storage_ || unique_name ? names_.Fresh("storage_transfer_")
                                                 : source->name_hint_ + "_mv");
  }

  // Patch iter_args and return_vars to share initValue's MemRef.
  StmtPtr PatchIterArgsAndReturnVars(const LoopStmtPtr& loop, ControlFlowBodyPtr body) {
    bool changed = false;
    std::vector<IterArgPtr> new_iter_args = loop->iter_args_;
    std::vector<VarPtr> new_return_vars = loop->return_vars_;

    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      auto init_var = AsVarLike(loop->iter_args_[i]->initValue_);
      if (!init_var) continue;
      auto init_tile = GetTileTypeWithMemRef(init_var->GetType());
      if (!init_tile) continue;
      auto init_memref = GetDefinedMemRef(init_tile);

      // Patch iter_arg if its MemRef differs from initValue's. Addresses, not
      // allocations: an iter_arg left on a sibling slot of one multi-slot
      // allocation is a different buffer and still has to be re-pointed. These
      // sites only retype a node, they never move data, so anything not provably
      // init's address is repointed: an unprovable pair costs nothing to realign
      // and would otherwise leave a possibly-wrong slot in the metadata.
      auto ia_tile = As<TileType>(loop->iter_args_[i]->GetType());
      if (ia_tile && ia_tile->memref_.has_value()) {
        auto ia_memref = GetDefinedMemRef(ia_tile);
        if (CompareBaseAddress(ia_memref, init_memref) != AddressRelation::kSame) {
          auto new_ia_type = CloneTypeWithMemRefAndRemapExprs(
              ia_tile, init_memref, [this](const ExprPtr& expr) { return VisitExpr(expr); },
              init_tile->GetMemorySpace());
          new_iter_args[i] =
              std::make_shared<IterArg>(loop->iter_args_[i]->name_hint_, new_ia_type,
                                        loop->iter_args_[i]->initValue_, loop->iter_args_[i]->span_);
          var_remap_[loop->iter_args_[i].get()] = new_iter_args[i];
          changed = true;
        }
      }

      // Patch return_var to share yield value's MemRef (which should == initValue's after fixup)
      if (i >= new_return_vars.size()) continue;
      auto yield_var = AsVarLike(VisitExpr(body->yield_values_[i]));
      if (!yield_var) continue;
      auto yield_tile = GetTileTypeWithMemRef(yield_var->GetType());
      if (!yield_tile) continue;
      auto yield_memref = GetDefinedMemRef(yield_tile);
      auto rv_tile = As<TileType>(new_return_vars[i]->GetType());
      if (!rv_tile || !rv_tile->memref_.has_value()) continue;
      auto rv_memref = GetDefinedMemRef(rv_tile);
      if (CompareBaseAddress(rv_memref, yield_memref) != AddressRelation::kSame) {
        auto new_rv_type = CloneTypeWithMemRefAndRemapExprs(
            rv_tile, yield_memref, [this](const ExprPtr& expr) { return VisitExpr(expr); },
            yield_tile->GetMemorySpace());
        new_return_vars[i] =
            std::make_shared<Var>(new_return_vars[i]->name_hint_, new_rv_type, new_return_vars[i]->span_);
        // Register old→new so downstream references (e.g., ReturnStmt) are updated
        var_remap_[loop->return_vars_[i].get()] = new_return_vars[i];
        changed = true;
      }
      if (repaired_tile_aliases_.count(init_var.get())) {
        repaired_tile_aliases_.insert(new_return_vars[i].get());
      }
    }

    if (!changed) return body == loop->body_ ? loop : loop->WithBody(std::move(body));

    ExprPtr condition;
    if (auto while_stmt = As<WhileStmt>(loop)) condition = VisitExpr(while_stmt->condition_);
    auto patched_body = VisitControlFlowBody(body);

    for (const auto& old_iter_arg : loop->iter_args_) {
      var_remap_.erase(old_iter_arg.get());
    }
    return WithUpdatedLoopState(loop, std::move(condition), std::move(new_iter_args), std::move(patched_body),
                                std::move(new_return_vars));
  }
};

// Check if a statement is a tile.alloc AssignStmt for an unused MemRef
bool IsUnusedAllocStmt(const StmtPtr& stmt, const std::set<const Var*>& used_bases) {
  auto assign = As<AssignStmt>(stmt);
  if (!assign) return false;
  auto call = As<Call>(assign->value_);
  if (!call) return false;
  if (!IsOp(call, "tile.alloc") && !IsOp(call, "tensor.alloc")) return false;
  // Alloc LHS is a Ptr Var — check if any MemRef's base_ still references it
  return used_bases.find(assign->var_.get()) == used_bases.end();
}

/// Strip transient pipeline membership and diagnostic origins once MemoryReuse
/// has consumed them. Neither affects downstream passes or codegen; the origin
/// also appears on software-pipeline calls that carry no membership.
class StripPipelineMembershipMutator : public IRMutator {
 public:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto visited = IRMutator::VisitExpr_(op);
    auto call = As<Call>(visited);
    if (!call || (!call->HasAttr(kPipelineMembershipAttr) && !call->HasAttr(kPipelineOriginsAttr))) {
      return visited;
    }
    auto new_attrs = StripAttr(StripAttr(call->attrs_, kPipelineMembershipAttr), kPipelineOriginsAttr);
    return std::make_shared<Call>(call->op_, call->args_, call->kwargs_, std::move(new_attrs),
                                  call->GetType(), call->span_);
  }
};

/// Reconcile required storage aliases after producer/control-flow retyping.
///
/// An AssignStmt whose value is a bare Var (`x = y`, not a Call) is a pure SSA
/// rename — `x` must alias `y`'s buffer.  CoalesceAccumulatorIfPhis retargets an
/// if-phi's producers + return_var onto the accumulator buffer, which can leave a
/// downstream copy of the (now-moved) return_var still typed on the old buffer:
///   c: Tile[..., mem_acc_17] = c_phi_2   // c_phi_2 was retargeted to mem_acc_5
/// Codegen would then store from the stale buffer.  This single forward pass
/// retypes every such copy's LHS to its RHS's MemRef and substitutes the LHS's
/// downstream uses, so the whole rename chain follows.  A no-op when no identity
/// copy has a buffer mismatch (the common case). Registered writeback results
/// and first-input buffer aliases obey the same forward-propagation rule.
class NormalizeIdentityCopyBuffersMutator : public StorageBoundaryMutator {
 public:
  NormalizeIdentityCopyBuffersMutator() = default;

  /// `unsettled` seeds the IfStmt return_vars whose buffer YieldFixup has not
  /// chosen yet; the traversal grows it with every required alias. See
  /// `ReanchorAliasingOutput` for why anchoring onto one is wrong.
  explicit NormalizeIdentityCopyBuffersMutator(std::set<const Var*> unsettled)
      : unsettled_(std::move(unsettled)) {}

  ExprPtr VisitExpr_(const VarPtr& op) override {
    auto it = subst_.find(op);
    return it != subst_.end() ? it->second : op;
  }

  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    auto found = var_remap_.find(op.get());
    if (found != var_remap_.end()) return found->second;
    auto visited = As<IterArg>(StorageBoundaryMutator::VisitExpr_(op));
    INTERNAL_CHECK_SPAN(visited, op->span_) << "Internal error: IterArg visit must yield an IterArg";
    if (!AsTensorTypeLike(visited->GetType())) return visited;
    // GM loop carries are mutable references: codegen binds their handles to
    // the initializer, including on zero-trip loops. A renamed initializer may
    // have moved even when this carry's own type has not changed.
    if (auto type = TensorBoundaryType(visited->GetType(), visited->initValue_)) {
      visited = std::make_shared<IterArg>(visited->name_hint_, type, visited->initValue_, visited->span_);
    }
    if (IsUnsettled(AsVarLike(op->initValue_)) || IsUnsettled(AsVarLike(visited->initValue_))) {
      unsettled_.insert(op.get());
      unsettled_.insert(visited.get());
    }
    var_remap_[op.get()] = visited;
    return visited;
  }

  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override { return NormalizeTensorLoop(op); }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    // Only bare-Var identity copies are pure renames; Call producers are not.
    auto src_var = AsVarLike(op->value_);
    if (src_var) {
      auto new_src = AsVarLike(VisitExpr(op->value_));  // follow prior substitutions
      // A rename of an unsettled value denotes that same storage, so it is just as
      // unsettled: `tmp = phi` then `t = <in-place>(tmp, ...)` would otherwise walk
      // straight past the guard in ReanchorAliasingOutput and anchor onto the phi's
      // stale buffer through the alias.
      if (IsUnsettled(src_var) || IsUnsettled(new_src)) {
        unsettled_.insert(op->var_.get());
      }
      auto lhs = std::dynamic_pointer_cast<const ShapedType>(op->var_->GetType());
      auto rhs = new_src ? std::dynamic_pointer_cast<const ShapedType>(new_src->GetType()) : nullptr;
      if (lhs && rhs && lhs->memref_ && rhs->memref_ &&
          (!SamePhysicalWindow(*lhs->memref_, *rhs->memref_) ||
           lhs->GetMemorySpace() != rhs->GetMemorySpace())) {
        auto new_lhs = std::make_shared<Var>(op->var_->name_hint_, new_src->GetType(), op->var_->span_);
        if (IsUnsettled(op->var_)) unsettled_.insert(new_lhs.get());
        subst_[op->var_] = new_lhs;
        return std::make_shared<AssignStmt>(new_lhs, new_src, op->span_);
      }
    }
    // Required aliases must follow the current input even when another mutator
    // changed it earlier. Normalize views in this same walk so a writeback
    // repair cannot leave its downstream views on the previous buffer.
    if (auto reanchored = ReanchorAliasingOutput(op)) return reanchored;
    return IRMutator::VisitStmt_(op);
  }

 private:
  TypePtr TensorBoundaryType(const TypePtr& type, const ExprPtr& source) {
    auto target = AsTensorTypeLike(type);
    auto input = source ? AsTensorTypeLike(source->GetType()) : nullptr;
    if (!target || !input || !target->memref_ || !input->memref_ ||
        (SamePhysicalWindow(*target->memref_, *input->memref_) &&
         target->GetMemorySpace() == input->GetMemorySpace())) {
      return nullptr;
    }
    return CloneTypeWithMemRef(type, input->memref_, input->GetMemorySpace());
  }

  StmtPtr NormalizeTensorLoop(const LoopStmtPtr& op) {
    auto visited = As<LoopStmt>(IRMutator::VisitLoopStmt_(op));
    auto return_vars = visited->return_vars_;
    bool changed = false;
    for (size_t i = 0; i < visited->iter_args_.size() && i < visited->return_vars_.size(); ++i) {
      const auto& argument = visited->iter_args_[i];
      const auto& return_var = visited->return_vars_[i];
      if (!AsTensorTypeLike(return_var->GetType())) continue;
      auto replacement = return_var;
      if (auto type = TensorBoundaryType(return_var->GetType(), argument)) {
        replacement = std::make_shared<Var>(return_var->name_hint_, type, return_var->span_);
        subst_[op->return_vars_[i]] = replacement;
        return_vars[i] = replacement;
        changed = true;
      }
      if (IsUnsettled(argument)) {
        unsettled_.insert(op->return_vars_[i].get());
        unsettled_.insert(replacement.get());
      }
    }
    // Only the loop boundary aliases its initializer. Independently produced
    // yielded tensors keep their own storage and are never retargeted here.
    return changed ? visited->WithLoopState(visited->iter_args_, visited->body_, std::move(return_vars))
                   : visited;
  }

  /// True when `var` denotes storage whose buffer YieldFixup has not chosen yet —
  /// an IfStmt return_var seeded into `unsettled_`, or any required alias of one.
  [[nodiscard]] bool IsUnsettled(const VarPtr& var) const {
    return var != nullptr && unsettled_.count(var.get()) != 0;
  }

  /// Skips a reused input listed in `unsettled_` — an IfStmt return_var, or a
  /// alias of one, on the pre-YieldFixup run. A phi is not a tracked def in the
  /// reuse analysis (see
  /// LifetimeAnalyzer's IfStmt handler), so it still carries its pre-reuse buffer
  /// here and YieldFixup chooses the real one in Step 4.  Anchoring onto the
  /// stale buffer pins this producer to storage that is about to be abandoned:
  /// YieldFixup then reads it as the canonical target for the *next* phi in the
  /// chain and reconciles the other arm with a same-space `tile.move` no target
  /// can lower, while the post-fixup run silently re-anchors the producer back —
  /// leaving the phi buffer unwritten on the taken arm.  Two conditionals over
  /// one in-place tile (what `pl.unroll(2)` around an `if` produces) are enough.
  /// Rebuild a registered writeback result or first-input alias from its current
  /// source. Preserve result shape/dtype/view metadata, including TensorType and
  /// DistributedTensorType writebacks. These are required aliases, not reuse
  /// opportunities; allocating transpose/extract operations are excluded.
  StmtPtr ReanchorAliasingOutput(const AssignStmtPtr& op) {
    auto call = As<Call>(op->value_);
    if (!call || !call->op_) return nullptr;
    auto reuse_idx = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
    const bool is_view = op_predicates::IsBufferAliasingViewOp(call->op_->name_);
    if (!reuse_idx && (!is_view || call->args_.empty())) return nullptr;
    // An explicit writeback contract wins over memory-space inheritance.
    auto in_var = AsVarLike(call->args_[reuse_idx ? *reuse_idx : 0]);
    if (!in_var) return nullptr;
    auto new_in = AsVarLike(VisitExpr(in_var));  // follow prior subst_ renames
    if (!new_in) return nullptr;
    if (IsUnsettled(in_var) || IsUnsettled(new_in)) {
      // A view or another writeback cannot hide an unresolved phi from the
      // next writer in the chain. YieldFixup must choose that storage first.
      unsettled_.insert(op->var_.get());
      return nullptr;
    }
    auto lhs = std::dynamic_pointer_cast<const ShapedType>(op->var_->GetType());
    auto input = std::dynamic_pointer_cast<const ShapedType>(new_in->GetType());
    if (!lhs || !input || !lhs->memref_ || !input->memref_) return nullptr;
    auto target = *input->memref_;
    if (!reuse_idx) {
      // Derive only the view-relative offset. A writeback's transfer offset
      // selects what it writes; its result still denotes the whole destination.
      auto relative = ComputeViewByteOffset(call, new_in->GetType());
      target = MakeAliasingMemRef(target, relative, (*lhs->memref_)->size_, (*lhs->memref_)->span_);
    }
    if (SamePhysicalWindow(*lhs->memref_, target) && lhs->GetMemorySpace() == input->GetMemorySpace()) {
      return nullptr;
    }
    auto new_type = CloneTypeWithMemRef(op->var_->GetType(), target, input->GetMemorySpace());
    auto new_lhs = std::make_shared<Var>(op->var_->name_hint_, new_type, op->var_->span_);
    subst_[op->var_] = new_lhs;
    auto recursed = As<AssignStmt>(IRMutator::VisitStmt_(op));
    INTERNAL_CHECK_SPAN(recursed, op->span_) << "Internal error: AssignStmt visit must yield an AssignStmt";
    return std::make_shared<AssignStmt>(new_lhs, recursed->value_, recursed->span_);
  }

  std::map<VarPtr, ExprPtr> subst_;
  std::set<const Var*> unsettled_;
};

/// Every IfStmt return_var (phi) reachable in a body.  These are the vars whose
/// buffer YieldFixup, not the reuse analysis, decides.
class IfPhiReturnVarCollector : public IRVisitor {
 public:
  std::set<const Var*> phis;

  void VisitStmt_(const IfStmtPtr& op) override {
    for (const auto& rv : op->return_vars_) phis.insert(rv.get());
    IRVisitor::VisitStmt_(op);
  }
};

}  // namespace

// Remove unused alloc statements from a SeqStmts body
StmtPtr RemoveUnusedAllocStatements(const StmtPtr& body, const std::set<const Var*>& used_bases) {
  auto seq = As<SeqStmts>(body);
  if (!seq) return body;

  std::vector<StmtPtr> new_seq_stmts;
  bool changed = false;

  for (const auto& child : seq->stmts_) {
    if (IsUnusedAllocStmt(child, used_bases)) {
      changed = true;
      continue;
    }
    new_seq_stmts.push_back(child);
  }

  if (!changed) return body;
  return SeqStmts::Flatten(std::move(new_seq_stmts), body->span_);
}

/// The pre-YieldFixup half of the identity-copy normalization bracket: identical
/// to the plain run except that an in-place producer is never anchored onto a phi
/// whose buffer YieldFixup has yet to choose (`ReanchorAliasingOutput`).
StmtPtr NormalizeIdentityCopyBuffersBeforeYieldFixup(const StmtPtr& body) {
  IfPhiReturnVarCollector collector;
  collector.VisitStmt(body);
  return NormalizeIdentityCopyBuffersMutator(std::move(collector.phis)).VisitStmt(body);
}

StmtPtr AlignLoopCarriesToInit(const StmtPtr& body) {
  return AlignLoopCarriesToInitMutator().VisitStmt(body);
}

StmtPtr NormalizeIdentityCopyBuffers(const StmtPtr& body) {
  return NormalizeIdentityCopyBuffersMutator().VisitStmt(body);
}

StmtPtr FixupYields(const StmtPtr& body, const std::vector<VarPtr>& parameters, bool fixup_if_stmts,
                    bool canonical_branch_storage, BranchPlan* branch_plan) {
  YieldFixupMutator fixup(fixup_if_stmts, canonical_branch_storage, branch_plan);
  auto result = fixup.Run(body, parameters);
  return InsertAllocsIntoBody(result, fixup.TakePendingAllocs());
}

StmtPtr MaterializeStorageSelections(const StmtPtr& body, const std::vector<VarPtr>& parameters,
                                     StorageSelectionPlan selections) {
  if (selections.tiles.empty()) return body;
  auto allocations = std::move(selections.allocations);
  auto rewritten = YieldFixupMutator(std::move(selections)).Run(body, parameters);
  rewritten = InsertAllocsIntoBody(rewritten, allocations);
  return RemoveUnusedAllocStatements(rewritten, memref_collectors::CollectUsedBasePtrs(rewritten));
}

StmtPtr StripPipelineMembership(const StmtPtr& body) {
  return StripPipelineMembershipMutator().VisitStmt(body);
}

}  // namespace memory_reuse
}  // namespace ir
}  // namespace pypto
