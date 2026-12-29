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

#include "pypto/ir/transforms/utils/scope_outline_utils.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/dead_code_elimination.h"
#include "pypto/ir/transforms/utils/deferred_wait_contract.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/scalar_output_hoist.h"
#include "pypto/ir/transforms/utils/signature_symbols.h"
#include "pypto/ir/transforms/utils/tile_conversion_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace outline_utils {

std::vector<CallWriteTarget> CallWriteTargets(const CallPtr& call) {
  std::vector<CallWriteTarget> targets;
  if (!call) return targets;
  const auto* entry = LookupOpEntry(call->op_);
  if (!entry) return targets;
  const bool buffer_stage = entry->GetIRStage() == OpIRStage::Buffer;
  if (!buffer_stage && !entry->WritesAnyArg()) return targets;
  // Tile pipe initialization only reads its two i32 SRAM handles. The
  // single-Tensor overload binds the GM storage accessed by the producer.
  if (!buffer_stage && op_predicates::IsTilePipeInitializer(call)) return targets;
  for (size_t i = 0; i < call->args_.size(); ++i) {
    ArgEffect effect;
    if (buffer_stage) {
      // Direction inference and input-write diagnostics describe data writes.
      // Mutating valid-shape metadata does not overwrite parameter data.
      const auto data = entry->GetBufferArgEffect(i).data;
      if (data != BufferAccess::Write && data != BufferAccess::ReadWrite) continue;
      effect = data == BufferAccess::Write ? ArgEffect::Write : ArgEffect::ReadWrite;
    } else {
      effect = entry->GetArgEffect(i, call->kwargs_);
    }
    if (!ArgEffectWrites(effect)) continue;
    if (auto var = AsVarLike(call->args_[i])) {
      targets.push_back(CallWriteTarget{var, i, effect});
    }
  }
  return targets;
}

namespace {

/**
 * @brief Whether a statement is, or contains, a scope of one particular kind.
 *
 * Answers the one question that decides whether the tail-use set of a block
 * position is worth computing at all (see `ScopeOutliner::VisitStmt_` for
 * `SeqStmts`). Stops at the first match — presence is all the caller needs.
 */
class ScopeKindPresenceChecker : public IRVisitor {
 public:
  explicit ScopeKindPresenceChecker(ScopeKind kind) : kind_(kind) {}

  [[nodiscard]] bool Found() const { return found_; }

  void VisitStmt(const StmtPtr& stmt) override {
    if (found_ || !stmt) return;
    // ``As<ScopeStmt>`` matches every scope kind: ``ScopeStmt`` is one of the
    // base types whose ``KindTrait`` lists a ``kinds[]`` array, so this is not
    // the exact-kind match ``.claude/rules/ir-kind-traits.md`` warns about.
    auto scope = As<ScopeStmt>(stmt);
    if (scope && scope->GetScopeKind() == kind_) {
      found_ = true;
      return;
    }
    IRVisitor::VisitStmt(stmt);
  }

 private:
  ScopeKind kind_;
  bool found_ = false;
};

/**
 * @brief Visitor to collect target tensors of tile.store calls (by pointer identity).
 *
 * These tensors are modified via side-effect inside scopes but are not
 * captured by VarDefUseCollector since they are defined externally.  The third
 * argument of store is the output tensor.
 *
 * Deliberately narrower than `CallWriteTargets`, which answers "what does this
 * call write" for the direction analysis. This set drives the *export*
 * machinery — a store target becomes an extra outlined-function output, and
 * `StoreEvalToAssignMutator` binds a result Var for it — and that mechanism
 * exists for a write whose result the body does not already thread. An SSA-pure
 * writer such as `tensor.assemble` returns the updated tensor and the caller
 * binds it, so exporting it too would add a redundant output.
 */
class StoreTargetCollector : public IRVisitor {
 public:
  std::unordered_set<const Var*> store_targets;

 protected:
  void VisitExpr_(const CallPtr& op) override {
    auto opnode = std::dynamic_pointer_cast<const Op>(op->op_);
    if (opnode && IsOp(opnode, "tile.store") && op->args_.size() >= 3) {
      // A loop-carried destination is an IterArg, with its own ObjectKind.
      // It needs the same post-store return binding as an ordinary Var.
      if (auto var = AsVarLike(op->args_[2])) {
        store_targets.insert(var.get());
      }
    }
    IRVisitor::VisitExpr_(op);
  }
};

/// Combine two direction observations about one parameter, keeping every
/// access either one witnessed: ``In < Out < InOut``.
///
/// Evidence about a parameter arrives from several independent places
/// (``ParamReadCollector``, the store-target set, the assemble scan), and each
/// one is a *lower* bound — none of them can prove the absence of an access the
/// others saw. Merging rather than assigning is what keeps a later observation
/// from erasing an earlier one.
///
/// The inner callees' evidence does **not** arrive through this ordering.
/// ``In`` is the seeded *no evidence yet* floor, so it cannot also stand for
/// "somebody read this" — folding a callee's ``In`` slot against another's
/// ``Out`` slot along the ranks above would yield ``Out`` and lose the read.
/// ``InferParamDirections`` accumulates the callee slots as two independent
/// flags and calls this once, with the verdict already formed.
[[nodiscard]] inline ParamDirection MergeParamDirection(ParamDirection lhs, ParamDirection rhs) {
  auto rank = [](ParamDirection d) {
    switch (d) {
      case ParamDirection::In:
        return 0;
      case ParamDirection::Out:
        return 1;
      case ParamDirection::InOut:
        return 2;
    }
    return 0;
  };
  if (lhs == rhs) return lhs;
  // Out and InOut both write; a read on either side makes the result InOut.
  if ((lhs == ParamDirection::Out && rhs == ParamDirection::InOut) ||
      (lhs == ParamDirection::InOut && rhs == ParamDirection::Out)) {
    return ParamDirection::InOut;
  }
  return rank(lhs) >= rank(rhs) ? lhs : rhs;
}

/**
 * @brief Marks which captured variables a scope body *reads*.
 *
 * A "read" is any use of the variable other than an operand the callee purely
 * overwrites. Two declarations say so, one per kind of callee: a builtin's
 * ``ArgEffect::Write`` slot (``DestinationSlots``, read straight off the
 * argument-effect registry rather than from a hand-kept list of op names) and a
 * user function's ``ParamDirection::Out`` parameter (``CalleeWriteOnlySlots``). Such
 * an operand replaces a sub-region of the destination *in place*: the untouched
 * region is neither loaded nor re-stored, so passing the variable there moves
 * no data into the scope and is not a read. ``tile.store(tile, offsets,
 * target)`` and ``tensor.assemble(dst, src, offsets)`` are the familiar cases,
 * but nothing here names them.
 *
 * The registry already draws the distinction this analysis needs: an *atomic*
 * store or assemble (``atomic=pl.AtomicType.Add``) declares ``ReadWrite``
 * rather than ``Write``, because it accumulates into the destination, so that
 * operand stays on the read path without being special-cased. Every other use
 * is a read, including a use inside the same call's remaining operands
 * (``pl.assemble(dst, pl.slice(dst, ...))`` really does read ``dst``).
 *
 * Definition sites are not reads either, so the stmt hooks below skip the
 * binding fields (an ``AssignStmt`` LHS, a loop's ``loop_var_`` / ``iter_args_``
 * / ``return_vars_``) before recursion reaches ``VisitVarLike_``. This matters
 * for pre-SSA input, where ``c = pl.store(t, off, c)`` binds the *same* Var it
 * stores into: counting that LHS as a read would classify ``c`` ``InOut`` here
 * and ``Out`` on the identical program after ``ConvertToSSA`` renames the LHS.
 *
 * Under SSA the destination's post-write state is bound to a *fresh* Var, and
 * reading that alias reads the same backing buffer — ``v1 = tile.store(t, off,
 * dst); x = tile.load(v1, <a region the scope never wrote>)`` does need ``dst``'s
 * incoming contents. So an ``AssignStmt`` whose value writes a tracked
 * destination registers its LHS as another name for that destination (the same
 * aliasing ``PostStoreAliasCollector`` records for export bookkeeping), and a
 * later read of the alias marks the destination read. Chained writes stay
 * write-only: the alias then appears only in the next write's destination slot,
 * which is skipped.
 *
 * Unrecognised uses count as reads, so ``InferParamDirections`` can only err
 * towards ``InOut``.
 */
class ParamReadCollector : public IRVisitor {
 public:
  /// @param program Resolves a ``GlobalVar`` callee so an argument the callee
  ///                 declares ``Out`` can be skipped, exactly as a builtin's
  ///                 declared ``Write`` slot is. May be null, in which case
  ///                 every call argument stays on the read path — the
  ///                 conservative answer, since an unresolvable callee could
  ///                 read anything.
  ParamReadCollector(const std::unordered_map<const Var*, size_t>& var_to_idx, std::vector<bool>& has_read,
                     ProgramPtr program)
      : aliases_(var_to_idx), has_read_(has_read), program_(std::move(program)) {}

 protected:
  void VisitVarLike_(const VarPtr& op) override {
    auto it = aliases_.find(op.get());
    if (it != aliases_.end()) has_read_[it->second] = true;
    IRVisitor::VisitVarLike_(op);
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    // ``var_`` is the binding, not a use — but when the value writes a tracked
    // destination in place, that binding is another name for the destination,
    // so register it before descending. Registering first is safe: the value's
    // own destination slot is skipped below, so the statement cannot read
    // itself into ``InOut``.
    if (op->var_) {
      if (auto dst = WrittenDestination(op->value_)) {
        auto it = aliases_.find(dst.get());
        if (it != aliases_.end()) aliases_.emplace(op->var_.get(), it->second);
      }
    }
    // A bare tensor alias forwards storage without loading its payload.
    // Scalar assignments and computed tensor values still carry real reads.
    auto source = AsVarLike(op->value_);
    if (source && AsTensorTypeLike(source->GetType()) && aliases_.count(source.get()) != 0) return;
    // Only a named view has an alias whose consumers we can inspect. An
    // inline view in a read operand (e.g. the source of assemble) is consumed here.
    auto call = As<Call>(op->value_);
    if (call && aliases_.count(op->var_.get()) && op_predicates::IsBufferAliasingViewOp(call->op_->name_)) {
      VisitCallOperands(call, true);
      return;
    }
    VisitExpr(op->value_);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    // Bounds and conditions consume their operands regardless of the carries.
    if (auto for_stmt = As<ForStmt>(op)) {
      VisitExpr(for_stmt->start_);
      VisitExpr(for_stmt->stop_);
      VisitExpr(for_stmt->step_);
    } else if (auto while_stmt = As<WhileStmt>(op)) {
      VisitExpr(while_stmt->condition_);
    }
    VisitStmt(op->body_->stmts_);
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      // A tracked loop result forwards the same buffer on entry and on the
      // back edge. Its consumers, not the forwarding itself, determine reads.
      if (aliases_.count(op->return_vars_[i].get())) continue;
      const auto& init = op->iter_args_[i]->initValue_;
      if (init) VisitExpr(init);
      VisitExpr(op->body_->yield_values_[i]);
    }
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    VisitControlFlowBody(op->then_body_);
    // Bound to a local so the optional's engagement is provable at the use:
    // through `op->`, the analysis cannot tie the guard to the access.
    const auto& else_body = op->else_body_;
    if (op->HasElse()) VisitControlFlowBody(else_body);
  }

  /// The operand indices ``op`` overwrites in place. Such an operand replaces a
  /// sub-region of the destination without moving data into the scope, which is
  /// what makes the slot a non-read.
  ///
  /// Read from the operator's registry declaration, which already draws the
  /// distinction this analysis needs: an *atomic* store or assemble declares
  /// ``ReadWrite`` rather than ``Write``, because ``out += x`` reads the value
  /// already there. Such an operand stays on the normal read path, which keeps
  /// an accumulator ``InOut`` — and therefore staged, so it starts from the
  /// caller's zeros rather than allocator garbage. The same rule now covers
  /// every declared writer, so an ``AtomicAdd`` notify keeps its signal
  /// ``InOut`` while a ``Set`` notify does not, without either being named here.
  [[nodiscard]] static std::set<size_t> DestinationSlots(const CallPtr& op) {
    std::set<size_t> slots;
    for (const auto& target : CallWriteTargets(op)) {
      if (target.effect == ArgEffect::Write) slots.insert(target.slot);
    }
    return slots;
  }

  /// The argument indices a call to a *user function* purely overwrites.
  ///
  /// A callee parameter declared ``Out`` is the user-function counterpart of a
  /// builtin's ``ArgEffect::Write`` slot: the callee replaces the buffer's
  /// contents without consulting them, so handing a capture to that slot moves
  /// no data into this scope and is not a read. Without this, *every* argument
  /// of *every* inner call counted as a read, and the later merge had to ignore
  /// the resulting ``has_read`` to keep write-only captures ``Out`` — which is
  /// how a genuine body read next to a write-only call slot got lost.
  ///
  /// Both call-like kinds bind every argument positionally.
  /// Anything that fails those constraints — no program to resolve the callee,
  /// a non-``GlobalVar`` callee, or a size that violates the coverage bound —
  /// yields no skips, leaving every argument on the read path. That
  /// over-approximates reads, which is the safe direction.
  [[nodiscard]] std::set<size_t> CalleeWriteOnlySlots(const OpPtr& callee_op, size_t arg_count) const {
    std::set<size_t> slots;
    if (!program_) return slots;
    auto gv = std::dynamic_pointer_cast<const GlobalVar>(callee_op);
    if (!gv) return slots;
    auto callee = program_->GetFunction(gv->name_);
    if (!callee) return slots;
    const auto& dirs = callee->param_directions_;
    if (arg_count != dirs.size()) return slots;
    for (size_t i = 0; i < arg_count; ++i) {
      if (dirs[i] == ParamDirection::Out) slots.insert(i);
    }
    return slots;
  }

  /// The tensor ``value`` names on the way out, or null when it names none.
  ///
  /// Only the operator's declared result-alias contract answers, which is the
  /// same one ``ConvertTensorToTileOps`` reads. Writing an argument does not
  /// make the result name it: ``tile.mgather`` stages Mat *elem* gathers
  /// through a GM ``scratch`` operand and returns a **fresh** tile, so treating
  /// its lone write slot as the alias would register the gathered tile as
  /// another name for ``scratch``. Reading the tile would then mark a
  /// write-only ``scratch`` read and promote it to ``InOut`` — the false read
  /// that turns disjoint per-rank slices into a cross-rank dependency
  /// (issue #2415). An operator whose result really does name a destination
  /// says so in the contract.
  [[nodiscard]] static VarPtr WrittenDestination(const ExprPtr& value) {
    auto call = As<Call>(value);
    if (!call) return nullptr;
    auto index = ResultAliasedArgIndex(call);
    if (!index) return nullptr;
    return AsVarLike(call->args_[*index]);
  }

  void VisitExpr_(const CallPtr& op) override { VisitCallOperands(op, false); }

  void VisitCallOperands(const CallPtr& op, bool tracked_view) {
    // The operand indices this call purely overwrites; every other operand is
    // walked as a read.
    const auto dst_slots = DestinationSlots(op);
    const auto callee_out_slots = CalleeWriteOnlySlots(op->op_, op->args_.size());
    for (size_t i = 0; i < op->args_.size(); ++i) {
      // Constructing a view computes a descriptor, not a content read. Actual
      // consumers of its tracked alias determine whether the capture is read.
      if (tracked_view && i == 0) continue;
      // Skipping the whole operand, not just a bare Var in it, is deliberate:
      // the destination slot only ever holds the tensor being written, so
      // anything nested there is address computation, not a content read.
      if (dst_slots.count(i) > 0 || callee_out_slots.count(i) > 0) continue;
      INTERNAL_CHECK_SPAN(op->args_[i], op->span_) << "Call has null argument at index " << i;
      VisitExpr(op->args_[i]);
    }
    // Reference-typed attrs name Vars used elsewhere; mirror the base visitor so
    // a var reachable only through an attr is still counted as read — except
    // for the bookkeeping keys, which name a tensor without accessing it.
    for (const auto& [key, value] : op->attrs_) {
      if (!ShouldVisitScopeAttr(key)) continue;
      ForEachAttrExpr(value, [this](const ExprPtr& e) { VisitExpr(e); });
    }
  }

  /// A task launch reads its capture exactly as a plain call does, and the base
  /// visitor's ``Submit`` handler does not forward to the ``Call`` one (see
  /// `.claude/rules/pass-submit-awareness.md`). Without this override every
  /// ``pl.submit`` argument counted as a read, so a capture handed only to a
  /// callee's ``Out`` slot came back ``InOut`` — the false cross-rank
  /// dependency of issue #2415, for exactly the ``manual_scope`` programs that
  /// launch work asynchronously.
  void VisitExpr_(const SubmitPtr& op) override {
    const auto callee_out_slots = CalleeWriteOnlySlots(op->op_, op->args_.size());
    for (size_t i = 0; i < op->args_.size(); ++i) {
      if (callee_out_slots.count(i) > 0) continue;
      INTERNAL_CHECK_SPAN(op->args_[i], op->span_) << "Submit has null argument at index " << i;
      VisitExpr(op->args_[i]);
    }
    // ``deps_`` are TaskId values this launch consumes — real SSA uses, never
    // a write destination, so they are always read.
    for (const auto* deps : {&op->deps_, &op->resource_deps_}) {
      for (const auto& dep : *deps) {
        if (dep) VisitExpr(dep);
      }
    }
    // ``core_num_`` and ``predicate_`` are first-class SSA-bearing operands, not
    // metadata, and this override replaces the base walk rather than extending
    // it — so anything reachable only through them is invisible here unless it
    // is visited explicitly. Both are pure reads: a block count sizes the launch
    // and a predicate decides whether it runs; neither can be a destination.
    //
    // A predicate is `` (t[i] > 0) ``, so it genuinely names a *tensor*. Dropping
    // it costs a real direction: a capture that a callee declares ``Out`` is
    // skipped on the argument path above, so the predicate is its only read, and
    // without it the parameter comes out ``Out`` instead of ``InOut`` — the
    // runtime then has no input edge for the value the predicate must evaluate.
    // The argument skip is what exposes this, so the two are only ever wrong
    // together.
    if (op->core_num_.has_value() && *op->core_num_) VisitExpr(*op->core_num_);
    if (op->predicate_.has_value() && *op->predicate_) VisitExpr(*op->predicate_);
    for (const auto& [key, value] : op->attrs_) {
      if (!ShouldVisitScopeAttr(key)) continue;
      ForEachAttrExpr(value, [this](const ExprPtr& e) { VisitExpr(e); });
    }
  }

  /// ``dump_vars`` marks a tensor for post-hoc dumping and
  /// ``arg_direction_overrides_vars`` marks a slot as ``NoDep``; both name a
  /// tensor as *bookkeeping* rather than accessing its contents, so neither is
  /// a read. Counting them would promote a write-only capture to ``InOut`` and
  /// re-create the false cross-rank dependency this analysis exists to avoid
  /// (issue #2415) — for the very programs that opted their slots out of
  /// dependency tracking. Every other attr stays a read: this walk dispatches
  /// on the stored type, so an attr nobody thought to enumerate is still
  /// treated conservatively.
  ///
  /// Overriding the shared hook covers both surfaces at once — the base
  /// visitor's ``VisitScopeAttrs`` consults it for a ``ScopeStmt``, and the
  /// ``Call`` walk above consults it for a call.
  [[nodiscard]] bool ShouldVisitScopeAttr(const std::string& key) const override {
    return key != kAttrDumpVars && key != kAttrArgDirOverrideVars;
  }

 private:
  /// Every name for a tracked destination: the captured Vars the caller seeded,
  /// plus each SSA binding of a post-write state discovered along the way.
  std::unordered_map<const Var*, size_t> aliases_;
  std::vector<bool>& has_read_;
  ProgramPtr program_;
};

/**
 * @brief Collect SSA post-store aliases: variables bound via
 *        ``AssignStmt(v, Call(tile.store, ..., target))``.
 *
 * Maps ``v`` (the SSA-assignee) to ``target`` (the store's last argument).
 * Both identify the same tensor state (post-store) with different pointer
 * identities — ``v`` lives in ``body_collector.var_defs`` while ``target``
 * shows up as a ``store_targets`` entry.  ScopeOutliner uses this to avoid
 * exporting the same tensor twice when both sets would otherwise contribute
 * outputs.
 */
class PostStoreAliasCollector : public IRVisitor {
 public:
  /// alias var (the SSA assignee of a tile.store call) → original store target
  std::unordered_map<const Var*, const Var*> alias_to_target;

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    auto call = std::dynamic_pointer_cast<const Call>(op->value_);
    auto opnode = call ? std::dynamic_pointer_cast<const Op>(call->op_) : nullptr;
    if (opnode && IsOp(opnode, "tile.store") && call->args_.size() >= 3) {
      if (auto target = AsVarLike(call->args_[2])) {
        alias_to_target.emplace(op->var_.get(), target.get());
      }
    }
    IRVisitor::VisitStmt_(op);
  }
};

/**
 * @brief Summarize the SplitMode of the nested SplitAivScopeStmt regions.
 *
 * The explicit ``pl.split_aiv`` form is a first-class node in the InCore body,
 * not a scope attr (the old ``MarkCurrentScopeSplitAiv`` marker was removed).
 * OutlineIncoreScopes uses this to bridge the node(s) into the function-level
 * ``split_aiv`` marker the downstream contract (passes 11-24) expects.
 *
 * ``found`` is true when the body carries at least one region. ``uniform_mode``
 * is set ONLY when every region shares ONE mode — that single mode is a valid
 * function-level representative ``split``. When sibling regions carry DIFFERING
 * modes there is no representative; ``uniform_mode`` is reset to ``nullopt`` and
 * the outliner stamps ``split_aiv=true`` WITHOUT a function-level ``split`` mode.
 * The authoritative per-region mode is always ``node->split_``, consumed at
 * LowerAutoVectorSplit (20); downstream readers of the function-level mode
 * (ExpandMixedKernel, SplitVectorKernel, MemoryReuse) tolerate the unset mode by
 * keying on the ``split_aiv`` marker / per-op split.
 */
class SplitAivModeSummaryFinder : public IRVisitor {
 public:
  bool found = false;                     ///< at least one SplitAivScopeStmt region
  std::optional<SplitMode> uniform_mode;  ///< set iff ALL regions share one mode

 protected:
  void VisitStmt_(const SplitAivScopeStmtPtr& op) override {
    if (!found) {
      found = true;
      uniform_mode = op->split_;
    } else if (uniform_mode.has_value() && uniform_mode.value() != op->split_) {
      uniform_mode.reset();  // differing sibling modes -> no representative mode
    }
    // No need to descend into the region body for the mode summary.
  }
};

/**
 * @brief Mutator that converts EvalStmt(Call(tile.store, ...)) into
 *        AssignStmt(target_var, Call(tile.store, ...)) for specified
 *        store targets.
 *
 * tile.store returns the output tensor (same type as the 3rd argument).  When
 * the original IR uses EvalStmt (discarding the return value), this mutator
 * re-writes it as an AssignStmt so the return value is captured and can be
 * referenced in a subsequent ReturnStmt.
 *
 * Three input shapes are handled, all producing a single-assignment result:
 *
 * | Input                                    | Output                                     |
 * | ---------------------------------------- | ------------------------------------------ |
 * | ``EvalStmt(store(.., tgt))``             | ``AssignStmt(ret, store(.., tgt))``        |
 * | ``AssignStmt(v, store(.., tgt))``, v≠tgt | keep, plus ``AssignStmt(ret, v)``          |
 * | ``AssignStmt(tgt, store(.., tgt))``      | ``AssignStmt(ret, store(.., tgt))``        |
 *
 * The third row is the read-modify-write shape the parser emits for a captured
 * ``pl.Out`` tensor before ConvertToSSA splits it (``c = pl.store(t, off, c)``).
 * Keeping the original assignment there would rebind the outlined function's
 * own parameter; binding the store result to ``ret`` instead leaves the body
 * single-assignment. Later reads of the pre-store name still resolve to the
 * parameter, which is correct: ``tile.store`` writes through its target in
 * place, so both names denote the same buffer (the same reason OutlineScope
 * returns the *param* rather than the store result — see #1702).
 *
 * When one target is stored to more than once, only the first store binds the
 * declared ``ret`` Var; each subsequent one gets a fresh Var so the result
 * never contains a duplicate definition.
 */
class StoreEvalToAssignMutator : public IRMutator {
 public:
  /// @param target_vars  store target (body pointer) -> declared result Var
  /// @param used_names   names already claimed in the outlined function, used
  ///                     to mint collision-free Vars for repeated stores
  StoreEvalToAssignMutator(const std::unordered_map<const Var*, VarPtr>& target_vars,
                           std::unordered_set<std::string> used_names)
      : target_vars_(target_vars), used_names_(std::move(used_names)) {}

 protected:
  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    auto store = MatchTrackedStore(op->expr_);
    if (!store) return op;
    return std::make_shared<AssignStmt>(NextResultVar(*store), store->call, op->span_);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    // Handle SSA-converted stores: AssignStmt(buf_1, Call(tile.store, ..., buf_0))
    // The _store_ret var needs to be assigned the store result too.
    auto store = MatchTrackedStore(op->value_);
    if (!store) return IRMutator::VisitStmt_(op);
    auto result_var = NextResultVar(*store);
    if (op->var_.get() == store->target) {
      // Read-modify-write under the target's own name: replace the assignment
      // rather than appending to it, so the outlined body never rebinds the
      // parameter this target becomes.
      return std::make_shared<AssignStmt>(result_var, store->call, op->span_);
    }
    // Keep original assignment (buf_1 = store(...)) and add _store_ret = buf_1
    auto store_ret_assign = std::make_shared<AssignStmt>(result_var, op->var_, op->span_);
    return std::make_shared<SeqStmts>(std::vector<StmtPtr>{op, store_ret_assign}, op->span_);
  }

 private:
  /// One ``tile.store`` whose target this mutator was asked to capture.
  struct TrackedStore {
    CallPtr call;            ///< the store call itself
    const Var* target;       ///< store target (un-substituted body pointer)
    VarPtr declared_result;  ///< the result Var declared for `target`
  };

  /// Match `value` against ``Call(tile.store, ..., target)`` for a tracked
  /// `target`; nullopt for anything else. Both statement forms funnel through
  /// here so they cannot drift apart on what counts as a store.
  [[nodiscard]] std::optional<TrackedStore> MatchTrackedStore(const ExprPtr& value) const {
    auto call = std::dynamic_pointer_cast<const Call>(value);
    if (!IsOp(call, "tile.store") || call->args_.size() < 3) return std::nullopt;
    auto target = AsVarLike(call->args_[2]);
    if (!target) return std::nullopt;
    auto it = target_vars_.find(target.get());
    if (it == target_vars_.end()) return std::nullopt;
    return TrackedStore{call, target.get(), it->second};
  }

  /// Result Var for one store: the declared Var for the target's first store,
  /// a fresh same-typed Var for every later one.
  VarPtr NextResultVar(const TrackedStore& store) {
    const VarPtr& declared = store.declared_result;
    if (claimed_.insert(store.target).second) {
      used_names_.insert(declared->name_hint_);
      return declared;
    }
    std::string name = auto_name::GenerateFreshNameLike(declared->name_hint_, used_names_);
    used_names_.insert(name);
    return std::make_shared<Var>(name, declared->GetType(), declared->span_);
  }

  std::unordered_map<const Var*, VarPtr> target_vars_;
  std::unordered_set<std::string> used_names_;
  std::unordered_set<const Var*> claimed_;
};

/// Collect tensor operands in shape expressions without traversing their types.
class TensorTypeDependencyCollector : public IRVisitor {
 public:
  std::vector<const Var*> tensors;

 protected:
  void VisitExpr_(const VarPtr& op) override {
    if (AsTensorTypeLike(op->GetType())) tensors.push_back(op.get());
  }
  void VisitExpr_(const IterArgPtr& op) override {
    if (AsTensorTypeLike(op->GetType())) tensors.push_back(op.get());
  }
};

/// Symbols recoverable from a tensor descriptor without a caller-side value.
/// Keep this restricted to the wrapper's supported inverses: a bare symbol,
/// +/- an integer constant, or multiplication by a nonzero integer constant.
/// Floor division and multi-symbol expressions do not uniquely determine a Var.
VarPtr DescriptorBoundSymbol(const ExprPtr& dim) {
  if (auto symbol = AsVarLike(dim)) return symbol;
  if (!As<Add>(dim) && !As<Sub>(dim) && !As<Mul>(dim)) return nullptr;
  auto binary = As<BinaryExpr>(dim);
  auto symbol = AsVarLike(binary->left_);
  auto constant = As<ConstInt>(binary->right_);
  if (!symbol || !constant) {
    symbol = AsVarLike(binary->right_);
    constant = As<ConstInt>(binary->left_);
  }
  if (!symbol || !constant || (As<Mul>(dim) && constant->value_ == 0)) return nullptr;
  return symbol;
}

/// A tile view and its slot can be the only uses of a runtime scalar.
/// Deliberately skips ``TensorType::shape_`` so bare tensor dimension symbols
/// remain governed by ``CaptureShapeDependencies``.
void VisitRuntimeTypeUses(IRVisitor& visitor, const TypePtr& type) {
  if (!type) return;
  if (auto tuple = As<TupleType>(type)) {
    for (const auto& elem : tuple->types_) VisitRuntimeTypeUses(visitor, elem);
    return;
  }
  if (As<TileType>(type)) {
    var_collectors::VisitTypeExprFields(visitor, type);
    return;
  }
  if (auto shaped = As<ShapedType>(type); shaped && shaped->memref_.has_value()) {
    const auto& memref = *shaped->memref_;
    if (memref && memref->slot_index_.has_value() && *memref->slot_index_) {
      visitor.VisitExpr(*memref->slot_index_);
    }
  }
}

/// Include the same runtime type dependencies in tail liveness and live-in capture.
class RuntimeTypeVarDefUseCollector : public var_collectors::VarDefUseCollector {
 public:
  void VisitExpr(const ExprPtr& expr) override {
    if (expr) VisitRuntimeTypeUses(*this, expr->GetType());
    var_collectors::VarDefUseCollector::VisitExpr(expr);
  }

  void VisitStmt(const StmtPtr& stmt) override {
    if (auto assign = As<AssignStmt>(stmt); assign && assign->var_) {
      VisitRuntimeTypeUses(*this, assign->var_->GetType());
    } else if (auto control = As<ControlFlowStmt>(stmt)) {
      if (auto loop = As<LoopStmt>(control)) {
        for (const auto& ia : loop->iter_args_) {
          if (ia) VisitRuntimeTypeUses(*this, ia->GetType());
        }
      }
      for (const auto& rv : control->return_vars_) {
        if (rv) VisitRuntimeTypeUses(*this, rv->GetType());
      }
    }
    var_collectors::VarDefUseCollector::VisitStmt(stmt);
  }
};

/**
 * @brief Collect the *upward-exposed* uses of a subtree — variables read
 *        before the subtree (re)defines them.
 *
 * This is the scope's live-in set: every such variable's incoming value is
 * produced outside the scope, so it must become a parameter of the outlined
 * function.
 *
 * It is strictly more precise than ``var_uses \ var_defs``, which is
 * flow-insensitive: a tensor that is read *and then rebound under the same
 * name* — the read-modify-write ``c = pl.store(t, off, c)`` the parser emits
 * for a captured ``pl.Out`` param before ConvertToSSA splits it — lands in
 * both sets, so the difference silently drops it from the parameter list and
 * leaves the read dangling in the outlined body.
 *
 * On SSA input the two agree exactly: no Var is defined twice, so a variable
 * defined inside the body can never also be read ahead of that definition.
 * The traversal mirrors ``VarDefUseCollector`` for the initial capture order,
 * with tensors referenced by a captured variable's shape preceding that
 * variable. Definitions are recorded after the assigned value is visited,
 * matching ``SSAVerifier``.
 */
class UpwardExposedUseCollector : public IRVisitor {
 public:
  void VisitExpr(const ExprPtr& expr) override {
    if (!expr) return;
    VisitRuntimeTypeUses(*this, expr->GetType());
    IRVisitor::VisitExpr(expr);
  }
  /// Live-in variables in first-read order. Deliberately the only iterable
  /// view: the membership set behind ``IsExternal`` is unordered, and the
  /// derived parameter list must stay deterministic.
  std::vector<const Var*> ordered;

  /// True when `var`'s value on entry to the visited subtree comes from
  /// outside it — i.e. the subtree captures rather than defines it.
  [[nodiscard]] bool IsExternal(const Var* var) const { return live_in_.count(var) > 0; }

  /// Close the capture set over tensor shape dependencies. Preserve descriptor
  /// extraction for supported invertible dimensions: a shape-only symbol may
  /// have no caller-side scalar to pass. Other expressions (e.g. rows =
  /// ceildiv(B, 16) * 16 + T * 4) need the original symbols passed explicitly.
  void CaptureShapeDependencies(const std::unordered_set<const Var*>& runtime_bindings) {
    std::unordered_set<const Var*> descriptor_bound;
    var_collectors::VarDefUseCollector dependencies;
    for (const Var* var : ordered) {
      if (auto type = CaptureTensorShapeType(var->GetType())) {
        for (const auto& dim : type->shape_) {
          if (auto symbol = DescriptorBoundSymbol(dim)) descriptor_bound.insert(symbol.get());
          dependencies.VisitExpr(dim);
        }
      }
    }
    std::vector<const Var*> shape_params;
    std::unordered_set<const Var*> shape_param_set;
    for (const Var* var : dependencies.var_uses_ordered) {
      if (!As<ScalarType>(var->GetType())) continue;
      if (descriptor_bound.count(var) && !IsExternal(var)) continue;
      RecordUse(var);
      if (IsExternal(var)) {
        CHECK_SPAN(runtime_bindings.count(var) > 0, var->span_)
            << "Cannot capture dynamic shape symbol '" << var->name_hint_
            << "': no caller-side runtime binding is available for this non-invertible shape. "
               "Pass the symbol as an explicit scalar parameter or expose it as a bare tensor "
               "parameter dimension";
        shape_params.push_back(var);
        shape_param_set.insert(var);
      }
    }
    // Explicit scalar parameters must precede annotations that reference them
    // in printable IR. Runtime dispatch still partitions tensors before scalars.
    for (const Var* var : ordered) {
      if (!shape_param_set.count(var)) shape_params.push_back(var);
    }
    ordered = std::move(shape_params);
  }

 protected:
  // Var and IterArg are handled by separate overrides rather than a shared
  // ``VisitVarLike_``, mirroring VarDefUseCollector: neither may descend to the
  // base visitor, because ``IRVisitor::VisitExpr_(IterArgPtr)`` walks the
  // IterArg's ``initValue_``. That init value belongs to the *enclosing* loop
  // header, not to whatever reads the IterArg — descending would capture an
  // outer loop's seed tensor as an extra parameter of the outlined function.
  void VisitExpr_(const VarPtr& op) override { RecordUse(op.get()); }
  void VisitExpr_(const IterArgPtr& op) override { RecordUse(op.get()); }

  void VisitStmt_(const AssignStmtPtr& op) override {
    // The assigned value and target type metadata (e.g. MemRef::slot_index_)
    // are evaluated before the target is bound.
    if (op->value_) VisitExpr(op->value_);
    if (op->var_) VisitRuntimeTypeUses(*this, op->var_->GetType());
    Define(op->var_);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    // Carry initializers and ForStmt bounds are evaluated in the enclosing scope.
    for (const auto& ia : op->iter_args_) {
      if (ia && ia->initValue_) VisitExpr(ia->initValue_);
    }
    auto for_stmt = As<ForStmt>(op);
    if (for_stmt) {
      VisitExpr(for_stmt->start_);
      VisitExpr(for_stmt->stop_);
      VisitExpr(for_stmt->step_);
    }

    // Header binders are in scope for carry type expressions, while conditions,
    // and the loop body (mirroring verify_use_after_def.cpp).
    const size_t loop_mark = journal_.size();
    if (for_stmt) Define(for_stmt->loop_var_);
    for (const auto& ia : op->iter_args_) Define(ia);
    const size_t header_end = journal_.size();
    for (const auto& ia : op->iter_args_) {
      if (ia) VisitRuntimeTypeUses(*this, ia->GetType());
    }
    if (auto while_stmt = As<WhileStmt>(op)) {
      VisitExpr(while_stmt->condition_);
    }
    VisitControlFlowBody(op->body_);

    // Plain loops export their body definitions. SSA loops export only their results.
    ForgetDefinitions(loop_mark, op->return_vars_.empty() ? header_end : journal_.size());
    DefineResults(op->return_vars_);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    // Walk both arms from the same incoming state so a read on one arm is never
    // masked by a write on the other, then join on *must*-definitions: a
    // variable written by only one arm may still carry its incoming value.
    const std::vector<const Var*> then_new = VisitBranchIsolated(op->then_body_);
    // Bound to a local so the optional's engagement is provable at the use:
    // through `op->`, the analysis cannot tie the guard to the access.
    const auto& else_body = op->else_body_;
    if (op->HasElse()) {
      const std::vector<const Var*> else_new = VisitBranchIsolated(else_body);
      const std::unordered_set<const Var*> then_set(then_new.begin(), then_new.end());
      for (const auto* var : else_new) {
        if (then_set.count(var) > 0) Define(var);
      }
    }
    DefineResults(op->return_vars_);
  }

 private:
  void RecordUse(const Var* var) {
    if (var && defined_.count(var) == 0 && live_in_.insert(var).second) {
      // A retained tensor.dim in a captured type names another tensor. Capture
      // that tensor before its dependent parameter so the outlined signature
      // is self-contained. Bare dimension symbols remain signature-bound.
      if (auto type = CaptureTensorShapeType(var->GetType())) {
        TensorTypeDependencyCollector dependencies;
        for (const auto& dim : type->shape_) dependencies.VisitExpr(dim);
        for (const Var* dependency : dependencies.tensors) RecordUse(dependency);
      }
      ordered.push_back(var);
    }
  }

  void Define(const VarPtr& var) { Define(var.get()); }

  void Define(const Var* var) {
    if (var && defined_.insert(var).second) journal_.push_back(var);
  }

  // All sibling results are in scope before evaluating their types, as in VerifyUseAfterDef.
  void DefineResults(const std::vector<VarPtr>& results) {
    for (const auto& result : results) Define(result);
    for (const auto& result : results) {
      if (result) VisitRuntimeTypeUses(*this, result->GetType());
    }
  }

  // Only membership matters within the current scope. Fill holes from the end so
  // removing a loop header never shifts the entire body at each nesting level.
  void ForgetDefinitions(size_t begin, size_t end) {
    while (end > begin) {
      --end;
      defined_.erase(journal_[end]);
      journal_[end] = journal_.back();
      journal_.pop_back();
    }
  }

  /// Visit `body`, then roll back every definition it introduced and return
  /// them. Undoing via the insertion journal (rather than copying ``defined_``
  /// per arm) keeps the walk linear in the branch's own size; total work is
  /// O(N * if-nesting depth), i.e. O(N) for the straight-line bodies that
  /// dominate InCore scopes.
  std::vector<const Var*> VisitBranchIsolated(const ControlFlowBodyPtr& body) {
    const size_t mark = journal_.size();
    VisitControlFlowBody(body);
    std::vector<const Var*> introduced(journal_.begin() + static_cast<std::ptrdiff_t>(mark), journal_.end());
    ForgetDefinitions(mark, journal_.size());
    return introduced;
  }

  std::unordered_set<const Var*> live_in_;  ///< membership view of `ordered`
  std::unordered_set<const Var*> defined_;
  std::vector<const Var*> journal_;  ///< Definitions grouped by active lexical scope.
};

}  // namespace

ScopeOutliner::ScopeOutliner(std::string func_name, const std::unordered_map<const Var*, TypePtr>& var_types,
                             const std::unordered_map<const Var*, VarPtr>& var_objects,
                             const std::unordered_set<std::string>& known_names,
                             const std::unordered_set<const Var*>& runtime_bindings,
                             ScopeKind target_scope_kind, FunctionType outlined_func_type,
                             std::string name_suffix, ProgramPtr program,
                             std::shared_ptr<std::unordered_set<std::string>> reserved_func_names)
    : func_name_(std::move(func_name)),
      var_types_(var_types),
      var_objects_(var_objects),
      runtime_bindings_(runtime_bindings),
      known_names_(known_names),
      target_scope_kind_(target_scope_kind),
      outlined_func_type_(outlined_func_type),
      name_suffix_(std::move(name_suffix)),
      program_(std::move(program)),
      reserved_func_names_(std::move(reserved_func_names)) {}

StmtPtr ScopeOutliner::OutlineBody(const StmtPtr& body) {
  // Reusing a local tile name across kernels can seed an SSA loop carry
  // even when each iteration overwrites it before use. Prune dead slots
  // with whole-function liveness before treating a yield as a real export.
  for (const auto& [var, type] : var_types_) {
    if (var->GetKind() != ObjectKind::IterArg || !As<TileType>(type)) continue;
    ScopeKindPresenceChecker presence(target_scope_kind_);
    presence.VisitStmt(body);
    if (!presence.Found()) break;
    auto stmts = dce::EliminateDeadYieldSlots(transform_utils::FlattenToStmts(body));
    return VisitStmt(SeqStmts::Flatten(std::move(stmts), body->span_));
  }
  return VisitStmt(body);
}

/**
 * @brief Substitute store-target variables that were renamed for SSA compliance.
 *
 * When a store-target output is assigned a fresh SSA name at the call site
 * (e.g., buf_0 -> buf_1), subsequent references must use the new variable.
 *
 * ``store_target_renames_`` is kept flat: every entry maps an original
 * store-target Var directly to its *latest* renamed Var. When N sibling
 * scopes write the same target, each scope's CreateFreshStoreTargetVar
 * overwrites the single entry rather than appending a chain link (see
 * CreateFreshStoreTargetVar). A single lookup therefore always yields the
 * current value — a reference after the last scope (the function's
 * ReturnStmt) resolves to the latest, never a stale intermediate.
 */
ExprPtr ScopeOutliner::VisitExpr_(const VarPtr& op) { return ResolveCallerBinding(op); }

ExprPtr ScopeOutliner::VisitExpr_(const IterArgPtr& op) { return ResolveCallerBinding(op); }

ExprPtr ScopeOutliner::VisitVarDefinition(const VarPtr& var) {
  // A definition can introduce a new identity when its type changes. A loop
  // header also owns its initializer, which may now name an outlined result.
  if (auto iter_arg = As<IterArg>(var)) return IRMutator::VisitExpr_(iter_arg);
  if (auto plain_var = As<Var>(var)) return IRMutator::VisitExpr_(plain_var);
  return IRMutator::VisitVarDefinition(var);
}

VarPtr ScopeOutliner::ResolveCallerBinding(const VarPtr& var) const {
  auto current = var;
  while (true) {
    // Store-target entries already point to the latest value in this body.
    if (auto it = store_target_renames_.find(current.get()); it != store_target_renames_.end()) {
      return it->second;
    }
    auto it = var_remap_.find(current.get());
    if (it == var_remap_.end() || it->second.get() == current.get()) return current;
    // Follow the mutator's existing bindings. Visiting the terminal Var could
    // rewrite its shape or initializer and create a Var with no definition.
    current = AsVarLike(it->second);
    INTERNAL_CHECK_SPAN(current, var->span_) << "Caller binding must resolve to a variable";
  }
}

/**
 * @brief Process SeqStmts to analyze scope outputs using subsequent statements.
 *
 * For each target scope, collects variables referenced in all subsequent statements
 * plus any variables required by a parent scope (propagated via required_outputs_).
 */
ControlFlowBodyPtr ScopeOutliner::VisitControlFlowBody(const ControlFlowBodyPtr& body) {
  // A value computed in an outlined scope can be used only by the enclosing
  // region's yield. Include those operands when deciding what to export.
  var_collectors::VarDefUseCollector collector;
  for (const auto& value : body->yield_values_) collector.VisitExpr(value);
  std::vector<const Var*> added;
  for (auto* var : collector.GetAllVarRefs()) {
    if (required_outputs_.insert(var).second) added.push_back(var);
  }
  auto result = IRMutator::VisitControlFlowBody(body);
  for (auto* var : added) required_outputs_.erase(var);
  return result;
}

StmtPtr ScopeOutliner::VisitStmt_(const SeqStmtsPtr& op) {
  std::vector<StmtPtr> new_stmts;
  bool changed = false;

  // ``with pl.at(...) as tid:`` emits a placeholder
  // ``AssignStmt(tid, system.task_invalid())`` right *before* the scope so
  // ConvertToSSA has a def to rename consistently with the scope's
  // ``task_id_var`` attr reference and subsequent ``deps=[tid]`` uses. The
  // real binding is synthesised by ``OutlineScope`` below (as a
  // TupleGetItem on the outlined Call's tail). When we see such a
  // placeholder, drop it so the synthesised binding is the sole definition.
  // Scalar hoisting can insert assignments between the placeholder and the
  // scope. Match the binding by Var identity; an intervening use makes the
  // placeholder observable and therefore prevents its removal.
  std::unordered_map<const Var*, size_t> placeholders;
  std::unordered_set<size_t> dropped_indices;
  for (size_t i = 0; i < op->stmts_.size(); ++i) {
    auto scope = As<ScopeStmt>(op->stmts_[i]);
    if (scope && scope->GetScopeKind() == target_scope_kind_) {
      auto tid_var = scope->GetAttr<VarPtr>(kAttrTaskIdVar);
      auto found = placeholders.find(tid_var.get());
      if (found != placeholders.end()) dropped_indices.insert(found->second);
    }
    var_collectors::VarDefUseCollector refs;
    refs.VisitStmt(op->stmts_[i]);
    for (const auto* var : refs.GetAllVarRefs()) placeholders.erase(var);
    auto assign = As<AssignStmt>(op->stmts_[i]);
    if (assign && IsOp(As<Call>(assign->value_), "system.task_invalid")) {
      placeholders[assign->var_.get()] = i;
    }
  }

  // Which children are, or contain, a scope of the kind this outliner extracts.
  //
  // The tail-use set below is read by exactly two paths, and both are reached
  // only from a target-kind scope: the ``used_after`` merge in this function,
  // and ``required_outputs_`` in ``VisitScopeKind``. Propagating it into a child
  // with no such scope anywhere inside therefore cannot change the result — the
  // set is written, never read, and restored on the way out.
  //
  // That matters because the scan is a *subtree walk per following statement*,
  // so running it at every position makes a block of M statements quadratic in
  // M, against the O(N log N) bound in `.claude/rules/pass-complexity.md`. One
  // linear presence walk reduces it to the handful of positions that can
  // actually consume the answer, which for the shape that occurs in practice —
  // a few scopes among many plain statements — is linear overall. A block whose
  // every child holds a target scope costs exactly what it did before.
  std::vector<bool> needs_tail_uses(op->stmts_.size(), false);
  for (size_t i = 0; i < op->stmts_.size(); ++i) {
    ScopeKindPresenceChecker presence(target_scope_kind_);
    presence.VisitStmt(op->stmts_[i]);
    needs_tail_uses[i] = presence.Found();
  }

  for (size_t i = 0; i < op->stmts_.size(); ++i) {
    if (dropped_indices.count(i)) {
      // Skip the ``with pl.at(...) as tid:`` placeholder — OutlineScope
      // emits the real ``AssignStmt(tid, TupleGetItem(...))`` in its
      // returned SeqStmts.
      changed = true;
      continue;
    }
    auto scope = std::dynamic_pointer_cast<const ScopeStmt>(op->stmts_[i]);
    // What's used in the tail of this SeqStmts: the "used_after" for a target
    // scope at position i, and the required_outputs_ propagated into a
    // non-target statement so any target-kind scope nested inside knows what
    // needs to leak out. Empty when nothing at this position can read it.
    std::unordered_set<const Var*> after_refs;
    if (needs_tail_uses[i]) {
      RuntimeTypeVarDefUseCollector after_ref_collector;
      for (size_t j = i + 1; j < op->stmts_.size(); ++j) {
        if (dropped_indices.count(j)) continue;
        after_ref_collector.VisitStmt(op->stmts_[j]);
      }
      after_refs = after_ref_collector.GetAllVarRefs();
    }

    if (scope && scope->GetScopeKind() == target_scope_kind_) {
      // Also include variables required by parent scope
      auto used_after = after_refs;
      used_after.insert(required_outputs_.begin(), required_outputs_.end());

      // An empty set is a known absence of value uses, not missing context.
      // External stores are exported independently by OutlineScope.

      // Outline this scope with context about what's used after
      auto outlined_stmt = OutlineScope(scope, used_after);
      new_stmts.push_back(outlined_stmt);
      changed = true;
    } else {
      // Recursively visit non-target statements.  Temporarily extend
      // required_outputs_ with the tail-use set so any target-kind scope
      // nested inside this statement can compute a correct used_after.
      auto saved_required_outputs = required_outputs_;
      required_outputs_.insert(after_refs.begin(), after_refs.end());
      auto visited = VisitStmt(op->stmts_[i]);
      required_outputs_ = saved_required_outputs;
      new_stmts.push_back(visited);
      if (visited != op->stmts_[i]) {
        changed = true;
      }
    }
  }

  if (!changed) {
    return op;
  }
  return SeqStmts::Flatten(std::move(new_stmts), op->span_);
}

template <typename ScopeT>
StmtPtr ScopeOutliner::VisitScopeKind(const std::shared_ptr<const ScopeT>& op) {
  if (op->GetScopeKind() != target_scope_kind_) {
    bool prev = std::exchange(inside_nested_scope_body_, true);
    auto result = IRMutator::VisitStmt_(op);
    inside_nested_scope_body_ = prev;
    return result;
  }
  // A direct child has no local statement tail. Its enclosing node has
  // already supplied all external requirements, possibly an empty set.
  return OutlineScope(op, required_outputs_);
}

StmtPtr ScopeOutliner::VisitStmt_(const InCoreScopeStmtPtr& op) { return VisitScopeKind(op); }

StmtPtr ScopeOutliner::VisitStmt_(const ClusterScopeStmtPtr& op) { return VisitScopeKind(op); }

StmtPtr ScopeOutliner::VisitStmt_(const GraphScopeStmtPtr& op) { return VisitScopeKind(op); }

StmtPtr ScopeOutliner::VisitStmt_(const HierarchyScopeStmtPtr& op) { return VisitScopeKind(op); }

StmtPtr ScopeOutliner::VisitStmt_(const SpmdScopeStmtPtr& op) { return VisitScopeKind(op); }

// SplitAiv is never an outline target (target is always InCore), so this
// descends into the body via VisitScopeKind's non-target branch, preserving
// the nested SplitAivScopeStmt inside the outlined InCore function body.
StmtPtr ScopeOutliner::VisitStmt_(const SplitAivScopeStmtPtr& op) { return VisitScopeKind(op); }

// ============================================================================
// Control flow: threading store-target renames out as real carries
// ============================================================================

namespace {

ControlFlowBodyPtr AppendYieldValues(const ControlFlowBodyPtr& body, const std::vector<ExprPtr>& extra,
                                     const Span& span) {
  if (extra.empty()) return body;
  auto values = body->yield_values_;
  values.insert(values.end(), extra.begin(), extra.end());
  return body->WithYieldValues(std::move(values), body->yield_values_.empty() ? span : body->yield_span_);
}

/// Rebind loop-body references from a carry's seed onto the carry itself.
///
/// Not ``transform_utils::Substitute``: that one re-visits whatever it
/// substitutes in, so a chained map (A->B, B->C) settles. That is exactly wrong
/// here, because the replacement is an ``IterArg`` whose ``initValue_`` *is* the
/// Var being replaced — re-visiting rewrites the seed inside the carry into a
/// self-reference and mints a second, unbound IterArg. The map is built in one
/// step and needs no chain resolution, so a carry is terminal in both
/// directions: substituted in verbatim, and never descended into afterwards
/// (the base visitor would otherwise reach its ``initValue_`` when the carry
/// resurfaces as a nested loop's init value).
class CarryRebindMutator : public IRMutator {
 public:
  explicit CarryRebindMutator(const std::unordered_map<const Var*, VarPtr>& seed_to_carry)
      : seed_to_carry_(seed_to_carry) {
    for (const auto& [seed, carry] : seed_to_carry_) carries_.insert(carry.get());
  }

 protected:
  // Var and IterArg get separate overrides rather than VisitVarLike_: a seed may
  // itself be an enclosing loop's IterArg (see .claude/rules/ir-kind-traits.md),
  // and neither may fall through to the base visitor on a hit.
  ExprPtr VisitExpr_(const VarPtr& op) override {
    auto it = seed_to_carry_.find(op.get());
    return it != seed_to_carry_.end() ? it->second : IRMutator::VisitExpr_(op);
  }
  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    auto it = seed_to_carry_.find(op.get());
    if (it != seed_to_carry_.end()) return it->second;
    if (carries_.count(op.get()) > 0) return op;
    return IRMutator::VisitExpr_(op);
  }

 private:
  const std::unordered_map<const Var*, VarPtr>& seed_to_carry_;
  std::unordered_set<const Var*> carries_;
};

/// Index of @p var among @p iter_args, or ``npos``.
size_t FindIterArgSlot(const std::vector<IterArgPtr>& iter_args, const Var* var) {
  for (size_t i = 0; i < iter_args.size(); ++i) {
    if (iter_args[i].get() == var) return i;
  }
  return std::string::npos;
}

}  // namespace

StmtPtr ScopeOutliner::VisitStmt_(const AssignStmtPtr& op) {
  if (!body_rename_stack_.empty() && op->var_) {
    body_rename_stack_.back().local_defs.insert(op->var_.get());
  }
  return IRMutator::VisitStmt_(op);
}

void ScopeOutliner::NoteLocalDefinitions(const std::vector<VarPtr>& vars) {
  if (body_rename_stack_.empty()) return;
  auto& local_defs = body_rename_stack_.back().local_defs;
  for (const auto& var : vars) {
    if (var) local_defs.insert(var.get());
  }
}

void ScopeOutliner::NoteStoreTargetRename(const VarPtr& original, const VarPtr& seed, const VarPtr& fresh) {
  if (body_rename_stack_.empty()) return;
  auto& frame = body_rename_stack_.back();
  // A target defined in this body is recreated on each execution. Its fresh SSA
  // name remains visible to later statements in the same body through
  // store_target_renames_, but it cannot seed a carry at the body's boundary.
  if (frame.local_defs.count(original.get()) > 0) return;

  auto& renames = frame.renames;
  auto it = std::find_if(renames.begin(), renames.end(), [&](const BodyStoreRename& rename) {
    return rename.original.get() == original.get();
  });
  if (it != renames.end()) {
    // Renamed again by a later scope in the same body: the carry still starts
    // from the value the body was entered with, only the yielded value moves on.
    it->body_values.push_back(fresh);
    return;
  }
  renames.push_back(BodyStoreRename{original, seed, {fresh}});
}

ControlFlowBodyPtr ScopeOutliner::VisitBranchWithRenames(const ControlFlowBodyPtr& body,
                                                         std::vector<BodyStoreRename>* renames) {
  body_rename_stack_.emplace_back();
  auto visited = VisitControlFlowBody(body);
  *renames = std::move(body_rename_stack_.back().renames);
  body_rename_stack_.pop_back();
  return visited;
}

std::vector<IterArgPtr> ScopeOutliner::MakeCarryIterArgs(const std::vector<BodyStoreRename>& renames,
                                                         const Span& span) {
  std::vector<IterArgPtr> iter_args;
  iter_args.reserve(renames.size());
  for (const auto& rename : renames) {
    auto iter_arg = std::make_shared<IterArg>(GenerateFreshSSAName(rename.original->name_hint_, "iter"),
                                              rename.seed->GetType(), rename.seed, span);
    RegisterVar(iter_arg);
    iter_args.push_back(iter_arg);
  }
  return iter_args;
}

std::vector<VarPtr> ScopeOutliner::MakeCarryReturnVars(const std::vector<BodyStoreRename>& renames,
                                                       const Span& span) {
  std::vector<VarPtr> return_vars;
  return_vars.reserve(renames.size());
  for (const auto& rename : renames) {
    auto return_var = std::make_shared<Var>(GenerateFreshSSAName(rename.original->name_hint_, "rv"),
                                            rename.seed->GetType(), span);
    RegisterVar(return_var);
    return_vars.push_back(return_var);
  }
  return return_vars;
}

ControlFlowBodyPtr ScopeOutliner::BuildCarriedLoopBody(const ControlFlowBodyPtr& body,
                                                       const std::vector<BodyStoreRename>& renames,
                                                       const std::vector<IterArgPtr>& carry_iter_args,
                                                       size_t total_carries, const Span& span) const {
  INTERNAL_CHECK_SPAN(renames.size() == carry_iter_args.size(), span)
      << "Internal error: carry iter_arg count does not match the rename count";
  std::unordered_map<const Var*, VarPtr> seed_to_iter_arg;
  std::vector<ExprPtr> yields;
  yields.reserve(renames.size());
  for (size_t i = 0; i < renames.size(); ++i) {
    seed_to_iter_arg[renames[i].seed.get()] = carry_iter_args[i];
    yields.push_back(renames[i].body_values.back());
  }
  // Rebind before appending: the yielded values are bound *inside* the body and
  // so are never seeds, but keeping the order explicit makes that obvious.
  CarryRebindMutator rebinder(seed_to_iter_arg);
  auto result = AppendYieldValues(rebinder.VisitControlFlowBody(body), yields, span);
  auto yield = result;
  INTERNAL_CHECK_SPAN(yield && yield->yield_values_.size() == total_carries, span)
      << "Internal error: loop body yields " << (yield ? yield->yield_values_.size() : 0)
      << " values after threading " << renames.size() << " store-target carries, expected " << total_carries;
  return result;
}

void ScopeOutliner::RetargetBodyValues(const std::vector<BodyStoreRename>& renames,
                                       const std::vector<VarPtr>& visible_values) {
  INTERNAL_CHECK(renames.size() == visible_values.size())
      << "Internal error: carry value count does not match the rename count";
  // Visit only the entries that actually hold one of this body's values, found
  // through the reverse index. Sweeping the whole map instead would cost the
  // pass O(N^2) on a function with N sequential loops writing N distinct
  // tensors, since the map keeps growing (.claude/rules/pass-complexity.md).
  for (size_t i = 0; i < renames.size(); ++i) {
    for (const auto& body_value : renames[i].body_values) {
      auto holders = renamed_by_value_.find(body_value.get());
      if (holders == renamed_by_value_.end()) continue;
      // Move the bucket out: every key in it is about to point at
      // `visible_values[i]` instead, and the entry for `body_value` is dead
      // once they have.
      auto keys = std::move(holders->second);
      renamed_by_value_.erase(holders);
      auto& new_holders = renamed_by_value_[visible_values[i].get()];
      for (const Var* key : keys) {
        auto entry = store_target_renames_.find(key);
        // Stale index entry: the key was retargeted since, so it no longer
        // holds `body_value` and this bucket no longer speaks for it.
        if (entry == store_target_renames_.end() || entry->second.get() != body_value.get()) continue;
        entry->second = visible_values[i];
        new_holders.push_back(key);
      }
    }
  }
}

void ScopeOutliner::SetStoreTargetRename(const VarPtr& original, const VarPtr& fresh) {
  auto [entry, inserted] = store_target_renames_.try_emplace(original.get(), fresh);
  if (!inserted) {
    if (entry->second.get() == fresh.get()) return;
    entry->second = fresh;
  }
  renamed_by_value_[fresh.get()].push_back(original.get());
}

void ScopeOutliner::RewindRenames(const std::vector<BodyStoreRename>& renames) {
  for (const auto& rename : renames) SetStoreTargetRename(rename.original, rename.seed);
}

void ScopeOutliner::RetargetCarries(const std::vector<BodyStoreRename>& renames,
                                    const std::vector<VarPtr>& visible_values) {
  INTERNAL_CHECK(renames.size() == visible_values.size())
      << "Internal error: carry value count does not match the rename count";
  // Post-store aliases first — the sweep consumes each body value's bucket.
  RetargetBodyValues(renames, visible_values);
  // Then the store target itself, authoritatively. The sweep already moved it
  // when it still held a body value (the loop path), but not when the body was
  // an `if` branch that RewindRenames has since rewound to the seed.
  for (size_t i = 0; i < renames.size(); ++i) {
    SetStoreTargetRename(renames[i].original, visible_values[i]);
  }
}

void ScopeOutliner::PublishCarries(const std::vector<BodyStoreRename>& renames,
                                   const std::vector<VarPtr>& return_vars) {
  INTERNAL_CHECK(renames.size() == return_vars.size())
      << "Internal error: carry return_var count does not match the rename count";
  // Tell the enclosing body first: it must be handed the seed *this* body
  // started from, before the retarget below rewrites the map entry.
  for (size_t i = 0; i < renames.size(); ++i) {
    NoteStoreTargetRename(renames[i].original, renames[i].seed, return_vars[i]);
  }
  RetargetCarries(renames, return_vars);
}

/// Split @p renames into the ones this loop must newly carry and the ones it
/// already carries.
///
/// A store target that *is* one of the loop's own iter_args is already threaded
/// through the loop; giving it a second carry seeded with itself would make the
/// loop carry its own carry, and the seed would not even be in scope at the loop
/// header. Its post-loop value is simply the matching return_var, so it needs
/// republishing but no new slot.
void ScopeOutliner::SplitAlreadyCarried(const std::vector<BodyStoreRename>& renames,
                                        const std::vector<IterArgPtr>& iter_args,
                                        const std::vector<IterArgPtr>& visited_iter_args,
                                        const std::vector<VarPtr>& return_vars, const Span& span,
                                        std::vector<BodyStoreRename>* fresh,
                                        std::vector<BodyStoreRename>* carried,
                                        std::vector<VarPtr>* carried_values) const {
  for (const auto& rename : renames) {
    // A loop header's IterArg may have been rebuilt to use a renamed initializer.
    // Compare the seed with both the original and the visited header bindings.
    size_t slot = FindIterArgSlot(iter_args, rename.seed.get());
    if (slot == std::string::npos) slot = FindIterArgSlot(visited_iter_args, rename.seed.get());
    if (slot == std::string::npos) {
      fresh->push_back(rename);
      continue;
    }
    INTERNAL_CHECK_SPAN(slot < return_vars.size(), span)
        << "Internal error: loop carries " << iter_args.size() << " values but declares only "
        << return_vars.size() << " return_vars, so the carry at slot " << slot
        << " has no value visible after the loop";
    carried->push_back(rename);
    carried_values->push_back(return_vars[slot]);
  }
}

StmtPtr ScopeOutliner::VisitStmt_(const ForStmtPtr& op) {
  // A loop's return_vars are definitions in its parent body, not in its own.
  NoteLocalDefinitions(op->return_vars_);
  // Only the body can outline a scope: the bounds, the iter_arg seeds and the
  // return_vars are all expressions. So one frame around the whole node is
  // enough, and IRMutator's own traversal can stay in charge.
  body_rename_stack_.emplace_back();
  auto visited = IRMutator::VisitStmt_(op);
  auto renames = std::move(body_rename_stack_.back().renames);
  body_rename_stack_.pop_back();
  if (renames.empty()) return visited;

  auto loop = As<ForStmt>(visited);
  INTERNAL_CHECK_SPAN(loop, op->span_)
      << "Internal error: ScopeOutliner mutated a ForStmt into " << (visited ? visited->TypeName() : "null");

  std::vector<BodyStoreRename> fresh;
  std::vector<BodyStoreRename> carried;
  std::vector<VarPtr> carried_values;
  SplitAlreadyCarried(renames, op->iter_args_, loop->iter_args_, loop->return_vars_, loop->span_, &fresh,
                      &carried, &carried_values);
  RetargetCarries(carried, carried_values);
  if (fresh.empty()) return visited;

  auto carry_iter_args = MakeCarryIterArgs(fresh, loop->span_);
  auto return_vars = MakeCarryReturnVars(fresh, loop->span_);
  auto result = MutableCopy(loop);
  result->body_ = BuildCarriedLoopBody(loop->body_, fresh, carry_iter_args,
                                       loop->iter_args_.size() + fresh.size(), loop->span_);
  result->iter_args_.insert(result->iter_args_.end(), carry_iter_args.begin(), carry_iter_args.end());
  result->return_vars_.insert(result->return_vars_.end(), return_vars.begin(), return_vars.end());
  PublishCarries(fresh, return_vars);
  return result;
}

StmtPtr ScopeOutliner::VisitStmt_(const WhileStmtPtr& op) {
  NoteLocalDefinitions(op->return_vars_);
  body_rename_stack_.emplace_back();
  auto visited = IRMutator::VisitStmt_(op);
  auto renames = std::move(body_rename_stack_.back().renames);
  body_rename_stack_.pop_back();
  if (renames.empty()) return visited;

  auto loop = As<WhileStmt>(visited);
  INTERNAL_CHECK_SPAN(loop, op->span_) << "Internal error: ScopeOutliner mutated a WhileStmt into "
                                       << (visited ? visited->TypeName() : "null");

  std::vector<BodyStoreRename> fresh;
  std::vector<BodyStoreRename> carried;
  std::vector<VarPtr> carried_values;
  SplitAlreadyCarried(renames, op->iter_args_, loop->iter_args_, loop->return_vars_, loop->span_, &fresh,
                      &carried, &carried_values);
  RetargetCarries(carried, carried_values);
  if (fresh.empty()) return visited;

  auto carry_iter_args = MakeCarryIterArgs(fresh, loop->span_);
  auto return_vars = MakeCarryReturnVars(fresh, loop->span_);
  auto result = MutableCopy(loop);
  result->body_ = BuildCarriedLoopBody(loop->body_, fresh, carry_iter_args,
                                       loop->iter_args_.size() + fresh.size(), loop->span_);
  result->iter_args_.insert(result->iter_args_.end(), carry_iter_args.begin(), carry_iter_args.end());
  result->return_vars_.insert(result->return_vars_.end(), return_vars.begin(), return_vars.end());
  PublishCarries(fresh, return_vars);
  return result;
}

StmtPtr ScopeOutliner::VisitStmt_(const IfStmtPtr& op) {
  NoteLocalDefinitions(op->return_vars_);
  INTERNAL_CHECK_SPAN(op->condition_, op->span_) << "Internal error: IfStmt has null condition";
  auto new_condition = VisitExpr(op->condition_);

  // The branches are alternatives, not a sequence: a rename the then branch made
  // is not visible in the else branch, so the else branch has to start from the
  // same incoming values. Rewinding the store targets the frame recorded is
  // enough, and costs O(renames) instead of a copy of the whole map — the
  // branch-local post-store aliases are keyed on Vars the other branch cannot
  // name, so they are free to stay, and PublishCarries retargets them below.
  std::vector<BodyStoreRename> then_renames;
  auto new_then_body = VisitBranchWithRenames(op->then_body_, &then_renames);
  RewindRenames(then_renames);

  std::vector<BodyStoreRename> else_renames;
  auto new_else_body = op->else_body_;
  if (op->HasElse()) {
    new_else_body = VisitBranchWithRenames(op->else_body_, &else_renames);
    RewindRenames(else_renames);
  }

  // One carry per store target either branch wrote; the branch that did not
  // write it yields the value it came in with.
  std::vector<BodyStoreRename> renames = then_renames;
  std::vector<VarPtr> then_values;
  std::vector<VarPtr> else_values;
  then_values.reserve(renames.size());
  for (const auto& rename : renames) then_values.push_back(rename.body_values.back());
  for (const auto& rename : else_renames) {
    auto it = std::find_if(renames.begin(), renames.end(), [&](const BodyStoreRename& merged) {
      return merged.original.get() == rename.original.get();
    });
    if (it == renames.end()) {
      renames.push_back(rename);
      then_values.push_back(rename.seed);
    } else {
      it->body_values.insert(it->body_values.end(), rename.body_values.begin(), rename.body_values.end());
    }
  }
  else_values.reserve(renames.size());
  for (const auto& rename : renames) {
    auto it = std::find_if(else_renames.begin(), else_renames.end(), [&](const BodyStoreRename& branch) {
      return branch.original.get() == rename.original.get();
    });
    else_values.push_back(it == else_renames.end() ? rename.seed : it->body_values.back());
  }

  auto result_then = new_then_body;
  auto result_else = new_else_body;
  // Existing results are definitions in the parent scope. Remap their types
  // after rewinding branch-local stores, before publishing synthesized carries.
  std::vector<VarPtr> new_return_vars;
  new_return_vars.reserve(op->return_vars_.size() + renames.size());
  for (const auto& return_var : op->return_vars_) {
    INTERNAL_CHECK_SPAN(return_var, op->span_) << "IfStmt has a null return_var";
    auto result_var = As<Var>(VisitVarDefinition(return_var));
    INTERNAL_CHECK_SPAN(result_var, op->span_) << "IfStmt return_var did not resolve to a Var";
    new_return_vars.push_back(std::move(result_var));
  }
  if (!renames.empty()) {
    // An `if` that already returns values must have both branches yielding, so
    // the missing-else shortcut below is only sound when it returned nothing.
    INTERNAL_CHECK_SPAN(op->HasElse() || op->return_vars_.empty(), op->span_)
        << "Internal error: IfStmt declares " << op->return_vars_.size()
        << " return_vars but has no else branch to yield them";
    auto return_vars = MakeCarryReturnVars(renames, op->span_);
    result_then = AppendYieldValues(new_then_body,
                                    std::vector<ExprPtr>(then_values.begin(), then_values.end()), op->span_);
    // An ``if`` with no else still has to produce a value on the untaken path.
    result_else = AppendYieldValues(new_else_body,
                                    std::vector<ExprPtr>(else_values.begin(), else_values.end()), op->span_);
    new_return_vars.insert(new_return_vars.end(), return_vars.begin(), return_vars.end());
    const size_t expected = op->return_vars_.size() + renames.size();
    for (const auto& branch : {result_then, result_else}) {
      auto yield = branch;
      INTERNAL_CHECK_SPAN(yield && yield->yield_values_.size() == expected, op->span_)
          << "Internal error: IfStmt branch yields " << (yield ? yield->yield_values_.size() : 0)
          << " values after threading " << renames.size() << " store-target carries, expected " << expected;
    }
    PublishCarries(renames, return_vars);
  }

  auto result = MutableCopy(op);
  result->condition_ = std::move(new_condition);
  result->then_body_ = std::move(result_then);
  result->else_body_ = std::move(result_else);
  result->return_vars_ = std::move(new_return_vars);
  return result;
}

/// True when `name` is already claimed by this function (`known_names_`) or,
/// when the pass opts in, by any earlier function in the program
/// (`reserved_func_names_`).
bool ScopeOutliner::IsNameTaken(const std::string& name) const {
  return known_names_.count(name) > 0 ||
         (reserved_func_names_ != nullptr && reserved_func_names_->count(name) > 0);
}

/// Append the smallest `_<n>` suffix that makes `base` unique program-wide.
std::string ScopeOutliner::NumericSuffix(const std::string& base) const {
  int dedup_counter = 0;
  std::string disambiguated;
  do {
    disambiguated = base + "_" + std::to_string(dedup_counter++);
  } while (IsNameTaken(disambiguated));
  return disambiguated;
}

/**
 * @brief Resolve an outlined-function name collision.
 *
 * `known_names_` is function-local; `reserved_func_names_` (when the pass
 * provides it) is the program-wide set of outlined names already emitted by
 * earlier functions. Two collision shapes are handled differently:
 *
 * - **Cross-function** (name free locally but already taken by another
 *   function): almost always a reused `@pl.jit.inline` helper outlined from
 *   two sibling child kernels (issue #1711). Namespace under the originating
 *   function for a debuggable, source-derived name (`single_b_dup_scope`)
 *   rather than an opaque numeric suffix.
 * - **In-function** (name taken within this same function, e.g. two scopes
 *   sharing a `name_hint`): preserve the historical numeric-suffix behavior
 *   (`my_kernel` -> `my_kernel_0`).
 */
std::string ScopeOutliner::DisambiguateOutlinedName(const std::string& candidate) const {
  const bool taken_local = known_names_.count(candidate) > 0;
  if (!IsNameTaken(candidate)) {
    return candidate;
  }
  if (!taken_local) {
    // Cross-function collision: namespace under the source function.
    std::string namespaced = func_name_ + "_" + candidate;
    return IsNameTaken(namespaced) ? NumericSuffix(namespaced) : namespaced;
  }
  // In-function collision: numeric suffix, matching long-standing behavior.
  return NumericSuffix(candidate);
}

namespace {

// Keep non-tensor slots fixed and first-use order within each direction. Do
// this before building the callee, call arguments and index-based attributes.
void OrderTensorCaptures(std::vector<VarPtr>& inputs, std::vector<ParamDirection>& directions) {
  std::vector<std::pair<VarPtr, ParamDirection>> ordered;
  ordered.reserve(inputs.size());
  for (auto dir : {ParamDirection::In, ParamDirection::InOut, ParamDirection::Out}) {
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (directions[i] == dir && AsTensorTypeLike(inputs[i]->GetType())) {
        ordered.emplace_back(inputs[i], dir);
      }
    }
  }
  size_t next = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!AsTensorTypeLike(inputs[i]->GetType())) continue;
    inputs[i] = ordered[next].first;
    directions[i] = ordered[next].second;
    ++next;
  }
}

// A captured view can refer to a later writable tensor after sorting. Resolve
// just those forward references to the extent the descriptor would read.
class CaptureTypeResolver : public IRMutator {
 public:
  TypePtr Declare(const VarPtr& input, const VarPtr& binding) {
    // A previous dispatch can materialize a strided view into compact storage.
    // Use its actual type, but keep references in the original body's namespace
    // until all captures are substituted with fresh parameters.
    auto type = RemapTypeViaVisitor(binding->GetType());
    declared_.emplace(input.get(), input);
    declared_.emplace(binding.get(), input);
    return type;
  }

 protected:
  ExprPtr VisitExpr_(const CallPtr& call) override {
    if (auto extent = TensorDimExtent(call)) {
      auto source = AsVarLike(call->args_[0]);
      if (source && !declared_.count(source.get())) return VisitExpr(extent);
    }
    return IRMutator::VisitExpr_(call);
  }
  ExprPtr VisitExpr_(const VarPtr& var) override {
    auto it = declared_.find(var.get());
    return it == declared_.end() ? var : it->second;
  }
  ExprPtr VisitExpr_(const IterArgPtr& var) override {
    return VisitExpr_(std::static_pointer_cast<const Var>(var));
  }

 private:
  std::unordered_map<const Var*, VarPtr> declared_;
};

// Index aliases and writebacks together in SSA order. Two slices of the
// same buffer can hold different values, so sharing a storage root determines
// when to copy, while sharing a producer determines which names can coalesce.
class ScopeStorage : public IRVisitor {
 public:
  explicit ScopeStorage(ProgramPtr program) : program_(std::move(program)) {}

  std::unordered_map<const Var*, const Var*> roots;
  std::vector<AssignStmtPtr> views;

  VarPtr Producer(const VarPtr& var) const {
    auto it = producers_.find(var.get());
    return it == producers_.end() ? var : it->second;
  }

  const Stmt* WriteAfter(const VarPtr& var, bool is_kernel) const {
    auto def = definitions_.find(var.get());
    INTERNAL_CHECK_SPAN(def != definitions_.end(), var->span_) << "Missing definition for outlined output";
    auto write = last_write_.find(Root(var));
    const auto& site =
        write != last_write_.end() && write->second.order > def->second.order ? write->second : def->second;
    // Orchestration tensor.assemble does not copy data. A nested kernel
    // can materialize a result only if the write stays inside that kernel.
    CHECK_SPAN(is_kernel || site.in_kernel, var->span_)
        << "Cannot export '" << var->name_hint_ << "' from an orchestration scope: "
        << "the result needs a kernel copy. Write it to an explicit Out tensor inside a CORE_GROUP scope.";
    return site.stmt;
  }

  void VisitStmt(const StmtPtr& stmt) override {
    auto saved = current_;
    // A conditional write must be observed on both paths, a loop write
    // after the last iteration, and a gathered cube tile outside split AIV.
    if (!barrier_) current_ = {stmt.get(), ++order_, in_kernel_};
    const bool saved_barrier = barrier_;
    barrier_ |= As<ControlFlowStmt>(stmt) || As<SplitAivScopeStmt>(stmt);
    IRVisitor::VisitStmt(stmt);
    barrier_ = saved_barrier;
    current_ = saved;
  }

 protected:
  void VisitStmt_(const InCoreScopeStmtPtr& op) override {
    const bool saved = std::exchange(in_kernel_, true);
    IRVisitor::VisitStmt_(op);
    in_kernel_ = saved;
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    for (const auto& arg : op->iter_args_) {
      if (auto seed = AsVarLike(arg->initValue_)) roots.emplace(arg.get(), Root(seed));
    }
    IRVisitor::VisitLoopStmt_(op);
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto& result = op->return_vars_[i];
      definitions_[result.get()] = current_;
      // Equal seed roots do not imply equal carries on later iterations.
      // Accept only this carry or its invariant seed, including their aliases.
      const auto& arg = op->iter_args_[i];
      auto seed = AsVarLike(arg->initValue_);
      auto yielded = AsVarLike(op->body_->yield_values_[i]);
      if (!seed || !yielded || !AsTensorTypeLike(result->GetType())) continue;
      const auto* origin = CarryOrigin(yielded);
      if (origin == arg.get() || origin == CarryOrigin(seed)) {
        RecordAlias(result, seed);
      }
    }
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    for (const auto& result : op->return_vars_) definitions_[result.get()] = current_;
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (op->var_ && AsTensorTypeLike(op->var_->GetType())) {
      definitions_[op->var_.get()] = current_;
      if (auto source = AliasSource(op->value_)) {
        RecordAlias(op->var_, source);
        auto call = As<Call>(op->value_);
        const bool view = call && op_predicates::IsBufferAliasingViewOp(call->op_->name_);
        if (AsVarLike(op->value_) || (view && (IsOp(call, "tensor.slice") || IsOp(call, "tensor.reshape") ||
                                               IsOp(call, "tensor.view")))) {
          views.push_back(op);
        }
        if (!view && structural_equal(source->GetType(), op->var_->GetType())) {
          producers_.emplace(op->var_.get(), Producer(source));
        }
      }
    }
    if (op->var_ && As<TupleType>(op->var_->GetType())) tuple_defs_.emplace(op->var_.get(), op->value_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallPtr& call) override {
    for (const auto& target : CallWriteTargets(call)) last_write_[Root(target.var)] = current_;
    RecordCalleeWrites(call);
    IRVisitor::VisitExpr_(call);
  }

  void VisitExpr_(const SubmitPtr& submit) override {
    RecordCalleeWrites(SubmitToCallView(submit));
    IRVisitor::VisitExpr_(submit);
  }

 private:
  // Unlike storage roots, alias chains stop at each loop argument. A nested
  // loop that forwards its argument resumes the enclosing chain at its seed.
  std::unordered_map<const Var*, const Var*> carry_origins_;

  const Var* CarryOrigin(const VarPtr& var) const {
    auto it = carry_origins_.find(var.get());
    return it == carry_origins_.end() ? var.get() : it->second;
  }

  void RecordAlias(const VarPtr& var, const VarPtr& source) {
    roots.emplace(var.get(), Root(source));
    carry_origins_.emplace(var.get(), CarryOrigin(source));
  }

  const Var* Root(const VarPtr& var) const {
    auto it = roots.find(var.get());
    return it == roots.end() ? var.get() : it->second;
  }

  void RecordCalleeWrites(const CallPtr& call) {
    if (!program_ || !As<GlobalVar>(call->op_)) return;
    auto callee = program_->GetFunction(call->op_->name_);
    if (!callee) return;
    for (size_t i = 0; i < callee->param_directions_.size(); ++i) {
      if (callee->param_directions_[i] == ParamDirection::In) continue;
      if (auto var = AsVarLike(transform_utils::CallerSuppliedArg(call, callee, i))) {
        last_write_[Root(var)] = current_;
      }
    }
  }

  // Callee maps share a cache for this unchanged Program. Only returned
  // parameters alias caller storage.
  VarPtr ReturnedSource(const ExprPtr& expr, size_t position) {
    auto call = transform_utils::AsCallOrSubmitView(expr);
    if (!call || !program_ || !As<GlobalVar>(call->op_)) return nullptr;
    auto callee = program_->GetFunction(call->op_->name_);
    if (!callee) return nullptr;
    auto param = return_lineage::ReturnedParamIndexAt(callee, program_, position);
    if (!param) return nullptr;
    return AsVarLike(transform_utils::CallerSuppliedArg(call, callee, *param));
  }

  VarPtr AliasSource(const ExprPtr& expr) {
    if (auto projection = As<TupleGetItemExpr>(expr)) {
      ExprPtr tuple = projection->tuple_;
      if (auto var = AsVarLike(tuple)) {
        auto it = tuple_defs_.find(var.get());
        if (it != tuple_defs_.end()) tuple = it->second;
      }
      return ReturnedSource(tuple, projection->index_);
    }
    if (auto source = AsVarLike(op_predicates::GetBufferAliasSource(expr))) return source;
    return ReturnedSource(expr, 0);
  }

  struct Location {
    const Stmt* stmt = nullptr;
    size_t order = 0;
    bool in_kernel = false;
  };
  Location current_;
  bool in_kernel_ = false;
  size_t order_ = 0;
  bool barrier_ = false;
  ProgramPtr program_;
  std::unordered_map<const Var*, Location> definitions_;
  std::unordered_map<const Var*, Location> last_write_;
  std::unordered_map<const Var*, VarPtr> producers_;
  std::unordered_map<const Var*, ExprPtr> tuple_defs_;
};

// Schedule each copy inside the producing region after its final mutation.
class OutputWriter : public IRMutator {
 public:
  std::unordered_map<const Stmt*, std::vector<StmtPtr>> writes;
  void Lift(const VarPtr& allocation, const VarPtr& destination) {
    var_remap_.emplace(allocation.get(), destination);
  }

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    if (var_remap_.count(op->var_.get()) && IsOp(As<Call>(op->value_), "tensor.create")) {
      return SeqStmts::Flatten({}, op->span_);
    }
    return AppendWrites(op, IRMutator::VisitStmt_(op));
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override { return AppendWrites(op, IRMutator::VisitStmt_(op)); }
  StmtPtr VisitStmt_(const IfStmtPtr& op) override { return AppendWrites(op, IRMutator::VisitStmt_(op)); }
  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    return AppendWrites(op, IRMutator::VisitLoopStmt_(op));
  }
  StmtPtr VisitStmt_(const SplitAivScopeStmtPtr& op) override {
    return AppendWrites(op, IRMutator::VisitStmt_(op));
  }

 private:
  StmtPtr AppendWrites(const StmtPtr& stmt, const StmtPtr& rewritten) {
    auto it = writes.find(stmt.get());
    if (it == writes.end()) return rewritten;
    std::vector<StmtPtr> result{rewritten};
    for (const auto& write : it->second) result.push_back(IRMutator::VisitStmt(write));
    writes.erase(it);
    return SeqStmts::Flatten(std::move(result), stmt->span_);
  }
};

struct ScopeResults {
  StmtPtr body;
  std::vector<AssignStmtPtr> allocations;
  std::unordered_set<const Var*> required_outputs;
  std::vector<std::vector<VarPtr>> bindings;
  std::vector<std::pair<VarPtr, VarPtr>> aliases;
  std::vector<AssignStmtPtr> caller_views;
  std::unordered_set<const Var*> view_parents;
};

struct ScopeAllocation {
  AssignStmtPtr assignment;
  bool forward = false;
};

// SPMD regions nested in a cluster share its dispatch. Include their
// allocations, but never move an allocation out of a loop or a branch.
void CollectOutputAllocations(const StmtPtr& body, std::vector<ScopeAllocation>& allocations) {
  for (const auto& stmt : transform_utils::FlattenToStmts(body)) {
    if (auto spmd = As<SpmdScopeStmt>(stmt)) {
      CollectOutputAllocations(spmd->body_, allocations);
    } else if (auto assign = As<AssignStmt>(stmt);
               assign && IsOp(As<Call>(assign->value_), "tensor.create")) {
      allocations.push_back({assign});
    }
  }
}

// Orchestration cannot copy a view with tensor.assemble. Rebuild its
// descriptor on the caller's post-dispatch parent instead. Prove in SSA
// order that the whole chain depends only on captured values, then emit
// just the live chains in definition order. Shared prefixes appear once.
void PlanCallerViews(const ScopeStorage& storage, const std::unordered_set<const Var*>& local_defs,
                     const std::unordered_map<const Var*, size_t>& positions,
                     const std::vector<ParamDirection>& directions, std::vector<std::vector<VarPtr>>& fresh,
                     ScopeResults& plan) {
  std::unordered_map<const Var*, VarPtr> parents;
  for (const auto& def : storage.views) {
    auto call = As<Call>(def->value_);
    auto source = AsVarLike(op_predicates::GetBufferAliasSource(def->value_));
    if (!source) continue;
    auto parent = parents.find(source.get());
    auto root = parent == parents.end() ? source : parent->second;
    if (!positions.count(root.get())) continue;
    var_collectors::VarDefUseCollector refs;
    bool replayable = true;
    for (size_t i = 1; call && i < call->args_.size(); ++i) {
      replayable &= !transform_utils::ExprContainsCallLike(call->args_[i]);
      refs.VisitExpr(call->args_[i]);
    }
    if (!replayable) continue;
    auto deps = var_collectors::CollectTypeVars(def->var_->GetType());
    deps.insert(refs.var_uses.begin(), refs.var_uses.end());
    const auto is_local = [&](const Var* var) { return local_defs.count(var) != 0; };
    if (std::any_of(deps.begin(), deps.end(), is_local)) continue;
    parents.emplace(def->var_.get(), root);
  }
  std::unordered_set<const Var*> live;
  for (auto& group : fresh) {
    auto producer = storage.Producer(group.front());
    auto parent = parents.find(producer.get());
    if (parent == parents.end()) continue;
    if (directions[positions.at(parent->second.get())] != ParamDirection::In) {
      plan.view_parents.insert(parent->second.get());
    }
    live.insert(producer.get());
    for (const auto& name : group) {
      if (name != producer) plan.aliases.emplace_back(name, producer);
    }
    group.clear();
  }
  for (auto it = storage.views.rbegin(); it != storage.views.rend(); ++it) {
    if (!live.count((*it)->var_.get())) continue;
    plan.caller_views.push_back(*it);
    live.insert(AsVarLike(op_predicates::GetBufferAliasSource((*it)->value_)).get());
  }
  std::reverse(plan.caller_views.begin(), plan.caller_views.end());
}

// Trace against the original body while nested scopes and loop carries are
// still visible. Each storage root owns one ABI slot, even when several SSA
// names escape. A value with no such root needs a caller-owned destination.
ScopeResults PlanScopeResults(const StmtPtr& body, const std::vector<VarPtr>& outputs,
                              const ProgramPtr& program, const ScopeStorage& storage, bool is_kernel,
                              const std::vector<ScopeAllocation>& allocations,
                              const std::unordered_set<const Var*>& local_defs, std::vector<VarPtr>& inputs,
                              std::vector<ParamDirection>& directions,
                              std::unordered_set<std::string>& names) {
  ScopeResults plan;
  plan.body = body;
  if (outputs.empty() && allocations.empty()) return plan;

  const size_t captured = inputs.size();
  auto roots = inputs;
  for (const auto& allocation : allocations) roots.push_back(allocation.assignment->var_);
  auto indices = return_lineage::TraceExprsToParamIndices(
      std::vector<ExprPtr>(outputs.begin(), outputs.end()), body, roots, program, captured,
      /*trace_if_merges=*/true);
  std::unordered_map<const Var*, size_t> positions;
  for (size_t i = 0; i < captured; ++i) positions.emplace(inputs[i].get(), i);
  std::vector<std::vector<VarPtr>> by_root(roots.size());
  std::vector<std::vector<VarPtr>> fresh;
  std::unordered_map<const Var*, size_t> fresh_slots;
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto& value = outputs[i];
    CHECK_SPAN(AsTensorTypeLike(value->GetType()), value->span_)
        << "Cannot export '" << value->name_hint_ << "' from an outlined scope: expected a Tensor, got "
        << value->GetType()->TypeName();
    auto index = indices[i];
    // A pre-SSA store may rebind the captured destination more than once.
    if (auto it = positions.find(value.get()); it != positions.end()) {
      index = it->second;
    }
    if (!index || !structural_equal(roots[*index]->GetType(), value->GetType())) {
      auto producer = storage.Producer(value);
      auto [slot, inserted] = fresh_slots.emplace(producer.get(), fresh.size());
      if (inserted) fresh.emplace_back();
      fresh[slot->second].push_back(value);
    } else if (*index < captured && directions[*index] == ParamDirection::In) {
      plan.aliases.emplace_back(value, inputs[*index]);
    } else {
      by_root[*index].push_back(value);
      plan.required_outputs.insert(value.get());
    }
  }

  OutputWriter writer;
  auto make_var = [&](const VarPtr& value, const std::string& role, const TypePtr& type) {
    auto name = auto_name::BuildName(auto_name::GetBaseName(value->name_hint_), "", role);
    if (names.count(name)) name = auto_name::GenerateFreshNameLike(name, names);
    names.insert(name);
    return std::make_shared<Var>(name, type, value->span_);
  };
  auto allocate = [&](const VarPtr& value, const ExprPtr& create) {
    for (const Var* dependency : var_collectors::CollectTypeVars(create->GetType())) {
      CHECK_SPAN(!local_defs.count(dependency), value->span_)
          << "Cannot allocate outlined output '" << value->name_hint_ << "' in the caller: dimension '"
          << dependency->name_hint_ << "' is local to the scope. Pass the extent or an explicit Out tensor.";
    }
    auto buffer = make_var(value, "out", create->GetType());
    plan.allocations.push_back(std::make_shared<AssignStmt>(buffer, create, value->span_));
    inputs.push_back(buffer);
    directions.push_back(ParamDirection::Out);
    return buffer;
  };

  if (!is_kernel && !fresh.empty()) PlanCallerViews(storage, local_defs, positions, directions, fresh, plan);
  const bool nonvoid =
      !plan.view_parents.empty() ||
      std::any_of(by_root.begin(), by_root.end(), [](const auto& group) { return !group.empty(); }) ||
      std::any_of(fresh.begin(), fresh.end(), [](const auto& group) { return !group.empty(); });
  for (size_t i = 0; i < roots.size(); ++i) {
    if (i >= captured) {
      // Group/Spmd have no allocator. Even intermediate kernel outputs
      // consumed only by the next member must be supplied by the caller.
      const auto& allocation = allocations[i - captured];
      if (!allocation.forward && by_root[i].empty()) continue;
      auto buffer = allocate(roots[i], allocation.assignment->value_);
      writer.Lift(roots[i], buffer);
    } else if (directions[i] == ParamDirection::In || !AsTensorTypeLike(roots[i]->GetType())) {
      continue;
    }
    if (plan.view_parents.count(roots[i].get()) &&
        std::find(by_root[i].begin(), by_root[i].end(), roots[i]) == by_root[i].end()) {
      by_root[i].push_back(roots[i]);
    }
    if (nonvoid) plan.bindings.push_back(std::move(by_root[i]));
  }

  auto& registry = OpRegistry::GetInstance();
  for (auto& group : fresh) {
    if (group.empty()) continue;
    auto value = storage.Producer(group.front());
    if (!local_defs.count(value.get())) value = group.front();
    const auto& span = value->span_;
    auto tensor = As<TensorType>(value->GetType());
    CHECK_SPAN(tensor, span) << "Cannot allocate a fresh distributed output '" << value->name_hint_
                             << "' in the caller. Provide an explicit output window.";
    const auto* site = storage.WriteAfter(value, is_kernel);
    auto shape = tile_conversion_utils::MakeShapeTuple(tensor->shape_, span);
    auto layout = tensor->tensor_view_ ? tensor->tensor_view_->layout : TensorLayout::ND;
    auto create =
        registry.Create("tensor.create", {shape}, {{"dtype", tensor->dtype_}, {"layout", layout}}, span);
    if (tensor->tensor_view_) {
      // A new allocation is dense. Preserve the logical extent, padding and
      // layout (including NZ c0), but never reuse the source storage stride.
      auto view = *tensor->tensor_view_;
      view.stride.clear();
      auto dense = std::make_shared<TensorType>(tensor->shape_, tensor->dtype_, std::nullopt, view);
      create =
          std::make_shared<Call>(create->op_, create->args_, create->kwargs_, create->attrs_, dense, span);
    }
    auto buffer = allocate(value, create);
    plan.bindings.push_back(std::move(group));
    auto offsets = tile_conversion_utils::MakeZeroOffsets(tensor->shape_.size(), span);
    auto write = registry.Create("tensor.assemble", {buffer, value, offsets}, span);
    auto stored = make_var(value, "store", write->GetType());
    writer.writes[site].push_back(std::make_shared<AssignStmt>(stored, write, span));
  }
  if (!plan.allocations.empty()) {
    plan.body = writer.VisitStmt(body);
    INTERNAL_CHECK_SPAN(writer.writes.empty(), body->span_) << "Missing definition for outlined output";
  }
  return plan;
}

}  // namespace

/**
 * @brief Outline a single scope into a separate function.
 *
 * @param op The scope statement to outline
 * @param used_after Variables (by pointer) used in subsequent statements (determines outputs)
 */
StmtPtr ScopeOutliner::OutlineScope(const ScopeStmtPtr& op,
                                    const std::unordered_set<const Var*>& used_after) {
  // Generate function name: use user-provided hint when available, otherwise auto-generate.
  std::string outlined_func_name;
  if (!op->name_hint_.empty()) {
    outlined_func_name = op->name_hint_;
    scope_counter_++;  // Keep counter stable for unnamed scopes
  } else {
    std::string suffix = name_suffix_;
    if (auto hier = As<HierarchyScopeStmt>(op)) {
      suffix = GenerateHierarchySuffix(hier->level_, hier->role_);
    }
    std::ostringstream name_stream;
    name_stream << func_name_ << suffix << scope_counter_++;
    outlined_func_name = name_stream.str();
  }
  outlined_func_name = DisambiguateOutlinedName(outlined_func_name);
  known_names_.insert(outlined_func_name);
  if (reserved_func_names_ != nullptr) {
    reserved_func_names_->insert(outlined_func_name);
  }

  // A Graph is an orchestration body. Its nested CORE_GROUP tasks are outlined
  // next and validated individually. ExpandMixedKernel rejects any registration
  // that remains directly in the Graph instead of a marked kernel.
  DeferredWaitContractValidator::Result deferred_wait;
  if (op->GetScopeKind() != ScopeKind::Graph) {
    deferred_wait = DeferredWaitContractValidator::Validate(op->body_, op->span_);
  }
  if (deferred_wait.has_deferred_wait) {
    CHECK_SPAN(op->GetScopeKind() == ScopeKind::InCore, op->span_)
        << "pld.system.defer_wait must be the body of a CORE_GROUP / InCore task";
    CHECK_SPAN(!inside_nested_scope_body_, op->span_)
        << "pld.system.defer_wait must be in a task-level pl.at(CORE_GROUP) scope; nesting the "
           "waiter under pl.spmd or another task-launch scope is unsupported because the outer "
           "launch owns dispatch predicate and early-resolve semantics";
    CHECK_SPAN(!op->GetAttr<ExprPtr>(kAttrPredicate, nullptr), op->span_)
        << "pld.system.defer_wait task cannot use a dispatch predicate; every submitted waiter "
           "must register its completion condition";
  }

  // A Scalar live-out is unrepresentable in a device kernel's return set: the
  // runtime passes scalars in by value and returns only tensors (#631). Move
  // the ones the caller can compute out of the body *before* any of the
  // analysis below runs, so they are simply not defined here any more — the
  // output set then never sees them, and a body that still reads one captures
  // it as an ordinary scalar parameter. Everything downstream analyses
  // ``scope_body``, not ``op->body_``.
  UpwardExposedUseCollector pre_hoist_live_in;
  pre_hoist_live_in.VisitStmt(op->body_);
  auto hoist = PlanScalarOutputHoist(op->body_, pre_hoist_live_in.ordered, used_after);
  // Span source is the blocker itself, which the predicate guarantees non-null
  // in the failure path.
  CHECK_SPAN(hoist.blocker == nullptr, hoist.blocker != nullptr ? hoist.blocker->span_ : op->span_)
      << "scope '" << outlined_func_name << "' computes scalar '"
      << (hoist.blocker != nullptr ? hoist.blocker->name_hint_ : std::string())
      << "' from device-side data and uses it after the scope, so the kernel would have to "
         "return it. A device kernel cannot return a scalar: the runtime passes scalars in by "
         "value and returns only tensors. Write the value into a [1] tensor output and read it "
         "back outside the scope with pl.tensor.read(t, [0]), or move the computation out of the "
         "scope so it depends only on values the caller already has";
  const StmtPtr scope_body = hoist.new_body;

  // Definitions made by the scope body (before recursing) — the basis for the
  // output set below, and for the rebind check that follows the input set.
  var_collectors::VarDefUseCollector body_collector;
  body_collector.VisitStmt(scope_body);

  // Store targets present in the scope body. Needed both for the captured
  // read-modify-write check below and, further down, to decide whether a
  // post-store alias's original target already appears in output_vars.
  StoreTargetCollector store_collector;
  store_collector.VisitStmt(scope_body);

  // Inputs: the scope's live-in set — variables the body reads before it
  // (re)defines them, so their incoming value comes from the caller.
  // Deliberately NOT ``var_uses \ var_defs``; see UpwardExposedUseCollector
  // for why that flow-insensitive difference drops a rebound capture.
  //
  // First-read order breaks ties between captures with the same direction.
  // var_objects_ is a pure identity symbol table (never rewritten with
  // renames), so obj_it->second is the same Var that appears in the body —
  // input_vars[i].get() is the body pointer, the key used for both the body
  // substitution and the call-site lookup below.
  UpwardExposedUseCollector live_in;
  live_in.VisitStmt(scope_body);
  live_in.CaptureShapeDependencies(runtime_bindings_);

  std::vector<VarPtr> input_vars;
  for (const Var* var_ptr : live_in.ordered) {
    auto obj_it = var_objects_.find(var_ptr);
    CHECK(obj_it != var_objects_.end()) << "Variable " << var_ptr->name_hint_ << " not found in var_objects";
    input_vars.push_back(obj_it->second);
  }

  // A captured variable the body also rebinds is only representable in the
  // outlined function when the rebind is a ``tile.store`` — that shape gets
  // an InOut param plus a distinct result Var below (for Hierarchy scopes,
  // only the InOut param: they skip the store-target export, so the body
  // keeps the original rebind. Still correct — the capture is a parameter
  // either way, which is what was broken). Anything else (e.g. a pre-SSA
  // ``out = pl.assemble(out, ...)``) would need real SSA construction, so
  // reject it here rather than emit a function that reassigns a variable it
  // never declared. Unreachable on SSA input, where no live-in variable is
  // ever assigned inside the body.
  for (const Var* var_ptr : live_in.ordered) {
    if (!body_collector.var_defs.count(var_ptr)) continue;
    INTERNAL_CHECK_SPAN(store_collector.store_targets.count(var_ptr) > 0, op->span_)
        << "Internal error: scope '" << outlined_func_name << "' captures '" << var_ptr->name_hint_
        << "' and rebinds it under the same name without a tile.store. The outlining passes "
           "require SSA form (IRProperty::SSAForm) — run ConvertToSSA first.";
  }

  // Outputs: variables defined in the scope AND used after it
  std::vector<VarPtr> output_vars;
  std::unordered_set<const Type*> checked_output_types;
  auto append_output = [&](const VarPtr& output) {
    // Check both liveness and store-target exports, including packed registers.
    // An unused register never reaches this boundary in the first place.
    std::vector<TypePtr> pending{output->GetType()};
    while (!pending.empty()) {
      auto type = pending.back();
      pending.pop_back();
      if (!checked_output_types.insert(type.get()).second) continue;
      CHECK_SPAN(!As<RegType>(type), output->span_)
          << "Cannot export '" << output->name_hint_ << "' from outlined scope '" << outlined_func_name
          << "': a register value must be consumed inside its register scope";
      if (auto tuple = As<TupleType>(type)) {
        pending.insert(pending.end(), tuple->types_.begin(), tuple->types_.end());
      }
    }
    output_vars.push_back(output);
  };
  std::unordered_set<const Var*> store_output_set;

  // Collect type info from scope body for output variables
  VarCollector scope_var_collector;
  scope_var_collector.VisitStmt(scope_body);

  // Map any SSA post-store alias (var_def bound to a tile.store call) back
  // to its store target so we don't export the same tensor twice.
  PostStoreAliasCollector post_store_collector;
  post_store_collector.VisitStmt(scope_body);

  // Aliases deferred to the call-site emission: each pair maps a
  // scope-local SSA post-store alias (pointer identity in the scope body)
  // to the external store target's var_objects_ pointer.  After the fresh
  // store-target Var is created at the call site we rename the alias to
  // it, so subsequent parent-function references resolve correctly.
  std::vector<std::pair<const Var*, const Var*>> deferred_post_store_aliases;
  for (const Var* var_ptr : body_collector.var_defs_ordered) {
    if (!used_after.count(var_ptr)) continue;
    // A loop inside the scope exports values through its return_vars, never
    // through the IterArg binder itself. Exporting a binder would later
    // substitute a plain Var into a loop header.
    if (var_ptr->GetKind() == ObjectKind::IterArg) continue;

    // Skip if this var_def is a post-store alias of an external store
    // target: that same tensor will be exported by the store-target pass
    // below, and we don't want a duplicated output entry.
    auto alias_it = post_store_collector.alias_to_target.find(var_ptr);
    const Var* target_ptr =
        (alias_it != post_store_collector.alias_to_target.end()) ? alias_it->second : nullptr;
    if (target_ptr && store_collector.store_targets.count(target_ptr) && live_in.IsExternal(target_ptr)) {
      auto ext_it = var_objects_.find(target_ptr);
      CHECK(ext_it != var_objects_.end())
          << "Store target " << target_ptr->name_hint_ << " not found in var_objects";
      deferred_post_store_aliases.emplace_back(var_ptr, ext_it->second.get());
      continue;
    }

    auto scope_it = scope_var_collector.var_objects.find(var_ptr);
    CHECK(scope_it != scope_var_collector.var_objects.end())
        << "Variable " << var_ptr->name_hint_ << " not found in scope body";
    append_output(scope_it->second);
  }

  // Also treat store targets as outputs: external tensors modified via
  // tile.store.  These represent side-effect outputs that must be
  // returned regardless of whether they appear in used_after, because the
  // store mutates an externally-visible buffer (e.g. loop-carried state).
  //
  // Skip for Hierarchy scopes: the outlined function receives the buffer
  // as an InOut parameter, so the store side-effect is already visible
  // to the caller without an explicit return.
  //
  // Track two pointer identities per store target:
  //   - var_objects_ pointer (ext_it->second.get()) — goes into output_vars
  //     and store_output_set for consistent classification
  //   - body pointer (var_ptr) — kept in store_body_ptrs for the
  //     StoreEvalToAssignMutator, which matches against the un-substituted
  //     scope body where store targets retain their original pointers
  //
  // "External" is the live-in test, not ``!var_defs.count(...)``: a target
  // the body rebinds under its own name (``c = pl.store(t, off, c)``) is
  // still caller-owned, and dropping it here is what left the read dangling.
  std::unordered_map<const Var*, const Var*> store_body_ptrs;
  if (op->GetScopeKind() != ScopeKind::Hierarchy) {
    for (const Var* var_ptr : store_collector.store_targets) {
      if (live_in.IsExternal(var_ptr)) {
        auto ext_it = var_objects_.find(var_ptr);
        CHECK(ext_it != var_objects_.end())
            << "Variable " << var_ptr->name_hint_ << " not found in var_objects";
        append_output(ext_it->second);
        store_output_set.insert(ext_it->second.get());
        store_body_ptrs[ext_it->second.get()] = var_ptr;
      }
    }
  }

  // Resolve inline callee returns (e.g. return pl.store(...)) without
  // rewriting the callee. Share the proof across direction and result analysis.
  return_lineage::ScopedTraceCache trace_cache(/*require_terminal_returns=*/false,
                                               /*trace_inline_calls=*/true);
  std::vector<ScopeAllocation> allocations;
  if (!output_vars.empty() || IsWrapperType(outlined_func_type_)) {
    CollectOutputAllocations(scope_body, allocations);
  }
  // Include wrapper-local storage in the same effect analysis as captures.
  // Only written buffers can be forwarded as intermediate kernel outputs.
  const size_t captured = input_vars.size();
  if (IsWrapperType(outlined_func_type_)) {
    for (const auto& allocation : allocations) input_vars.push_back(allocation.assignment->var_);
  }
  ScopeStorage storage(program_);
  storage.VisitStmt(scope_body);
  auto input_param_directions = InferParamDirections(input_vars, scope_body, store_output_set, storage.roots);
  for (size_t i = captured; i < input_vars.size(); ++i) {
    allocations[i - captured].forward = input_param_directions[i] != ParamDirection::In;
  }
  input_vars.resize(captured);
  input_param_directions.resize(captured);
  OrderTensorCaptures(input_vars, input_param_directions);
  auto results = PlanScopeResults(scope_body, output_vars, program_, storage,
                                  IsInCoreType(outlined_func_type_), allocations, body_collector.var_defs,
                                  input_vars, input_param_directions, known_names_);
  store_output_set.insert(results.view_parents.begin(), results.view_parents.end());
  for (const auto& allocation : results.allocations) RegisterVar(allocation->var_);

  // Recursively transform the scope body (handles nested scopes).
  // Save/restore state so nested scopes get their own hierarchical names and counters.
  // Also overlay the current scope's symbol table while recursing so nested
  // outlining resolves names to the lexically-nearest Var, not to an unrelated
  // same-named Var elsewhere in the function.
  // store_target_renames_ must be cleared so parent renames don't leak into the scope
  // body — the scope's own parameter substitution handles variable mapping instead.
  std::string saved_func_name = func_name_;
  int saved_scope_counter = scope_counter_;
  auto saved_var_types = var_types_;
  auto saved_var_objects = var_objects_;
  auto saved_known_names = known_names_;
  auto saved_required_outputs = required_outputs_;
  // Outlined parameters bind the original captures. Caller loop bindings must
  // only be resolved when reconstructing the call in the parent.
  auto saved_var_remap = std::exchange(var_remap_, {});
  auto saved_renames = store_target_renames_;
  auto saved_renamed_by_value = renamed_by_value_;
  func_name_ = outlined_func_name;
  scope_counter_ = 0;
  for (const auto& [ptr, type] : scope_var_collector.var_types) {
    var_types_[ptr] = type;
  }
  for (const auto& [ptr, var] : scope_var_collector.var_objects) {
    var_objects_[ptr] = var;
  }
  known_names_.insert(scope_var_collector.known_names.begin(), scope_var_collector.known_names.end());
  store_target_renames_.clear();
  renamed_by_value_.clear();
  // Propagate output requirements so nested scopes know what's needed
  required_outputs_ = std::move(results.required_outputs);
  auto recursed_body = VisitStmt(results.body);
  func_name_ = saved_func_name;
  scope_counter_ = saved_scope_counter;
  var_types_ = saved_var_types;
  var_objects_ = saved_var_objects;
  known_names_ = saved_known_names;
  required_outputs_ = saved_required_outputs;
  store_target_renames_ = saved_renames;
  renamed_by_value_ = saved_renamed_by_value;
  var_remap_ = std::move(saved_var_remap);

  // Create fresh parameters for the outlined function.
  CaptureTypeResolver capture_types;
  std::vector<VarPtr> input_params;
  std::unordered_map<const Var*, VarPtr> var_substitution_map;
  for (const auto& input_var : input_vars) {
    auto param_var = std::make_shared<Var>(
        input_var->name_hint_, capture_types.Declare(input_var, ResolveCallerBinding(input_var)), op->span_);
    input_params.push_back(param_var);
    // input_var.get() is the body pointer (var_objects_ is identity), so the
    // substitution reaches the actual use-site in the scope body.
    var_substitution_map[input_var.get()] = param_var;
  }

  // Build the set of names already used in the outlined function (inputs + scope-body locals)
  // to ensure generated output names don't collide.
  std::unordered_set<std::string> outlined_used_names;
  for (const auto& input_var : input_vars) {
    outlined_used_names.insert(input_var->name_hint_);
  }
  outlined_used_names.insert(scope_var_collector.known_names.begin(), scope_var_collector.known_names.end());

  // Give the definition inside the callee a distinct identity from its
  // caller binding. Store targets keep their input identity until the store.
  std::unordered_map<const Var*, VarPtr> store_target_vars;
  for (const auto& output : output_vars) {
    auto target = store_body_ptrs.find(output.get());
    if (target == store_body_ptrs.end()) {
      var_substitution_map[output.get()] =
          std::make_shared<Var>(output->name_hint_, output->GetType(), op->span_);
      continue;
    }
    auto name = auto_name::BuildName(auto_name::GetBaseName(output->name_hint_), "", "store");
    if (outlined_used_names.count(name)) name = auto_name::GenerateFreshNameLike(name, outlined_used_names);
    outlined_used_names.insert(name);
    store_target_vars[target->second] = std::make_shared<Var>(name, output->GetType(), op->span_);
  }

  auto pre_sub_body = recursed_body;
  if (!store_target_vars.empty()) {
    StoreEvalToAssignMutator store_mutator(store_target_vars, outlined_used_names);
    pre_sub_body = store_mutator.VisitStmt(pre_sub_body);
  }

  // Apply pointer-based substitution after store results are materialized.
  //
  // We can't reuse `Substitute` here because IRMutator::VisitExpr_(VarPtr)
  // mints a *fresh* Var when an old Var's type embeds a remapped shape Var
  // (see mutator.cpp:225-239). For a tensor input whose shape references
  // another input scalar, this means the body ends up referencing a Var
  // that's NOT the one we just pushed into `input_params`; the codegen's
  // param-binding loop then can't find a tensor view for it. We need
  // visibility into the post-substitution remap state to pull out the
  // freshened param Vars and update `input_params` accordingly.
  class TrackingSubstituteMutator : public IRMutator {
   public:
    explicit TrackingSubstituteMutator(const std::unordered_map<const Var*, VarPtr>& var_map) {
      for (const auto& [k, v] : var_map) {
        var_remap_[k] = v;
      }
    }
    [[nodiscard]] const std::unordered_map<const Expr*, ExprPtr>& GetVarRemap() const { return var_remap_; }
    TypePtr RemapType(const TypePtr& type) { return RemapTypeViaVisitor(type); }

   protected:
    ExprPtr VisitExpr_(const CallPtr& op) override {
      auto value = IRMutator::VisitExpr_(op);
      if (!IsOp(op, "tile.store") || op->args_.size() < 3) return value;
      auto store = As<Call>(value);
      if (structural_equal(op->args_[2]->GetType(), store->args_[2]->GetType())) return value;
      // The new destination supplies the stride. The store may also extend
      // its valid region, so copying the destination type is insufficient.
      const auto& deduce = OpRegistry::GetInstance().GetEntry("tile.store").GetDeduceType();
      return std::make_shared<Call>(store->op_, store->args_, store->kwargs_, store->attrs_,
                                    deduce(store->args_, store->kwargs_), store->span_);
    }

    StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
      auto stmt = As<AssignStmt>(IRMutator::VisitStmt_(op));
      // StoreEvalToAssignMutator also binds aliases of explicit store results.
      if ((!IsOp(As<Call>(stmt->value_), "tile.store") && !AsVarLike(stmt->value_)) ||
          !AsTensorTypeLike(stmt->var_->GetType()) ||
          structural_equal(stmt->var_->GetType(), stmt->value_->GetType())) {
        return stmt;
      }
      auto var = std::make_shared<Var>(stmt->var_->name_hint_, stmt->value_->GetType(), stmt->var_->span_);
      var_remap_[op->var_.get()] = var;
      return std::make_shared<AssignStmt>(var, stmt->value_, stmt->span_);
    }
  };
  TrackingSubstituteMutator subst_mutator(var_substitution_map);
  // Remap annotations even for parameters that are only used through types.
  for (const auto& input_var : input_vars) subst_mutator.VisitExpr(input_var);
  auto transformed_body = subst_mutator.VisitStmt(pre_sub_body);

  // A seeded parameter may have been freshened again to remap its shape.
  const auto& post_remap = subst_mutator.GetVarRemap();
  for (size_t i = 0; i < input_vars.size(); ++i) {
    auto it = post_remap.find(input_vars[i].get());
    INTERNAL_CHECK_SPAN(it != post_remap.end(), op->span_) << "Missing outlined parameter";
    input_params[i] = AsVarLike(it->second);
    INTERNAL_CHECK_SPAN(input_params[i], op->span_) << "Outlined parameter must remain a variable";
  }

  // Map each captured input Var to its positional index. The index is exact for
  // BOTH surfaces the translations below need: ``input_params`` is built
  // index-parallel to ``input_vars`` and is what the outlined ``Function`` is
  // constructed from, and ``call_args`` is built from ``input_vars`` in the same
  // order. Reuse the index for every positional attribute translation.
  std::unordered_map<const Var*, int32_t> input_var_to_idx;
  input_var_to_idx.reserve(input_vars.size());
  for (size_t i = 0; i < input_vars.size(); ++i) {
    input_var_to_idx[input_vars[i].get()] = static_cast<int32_t>(i);
  }

  // A non-void boundary always returns its own writable parameters, including
  // slots the caller does not project.
  auto outlined_body = transformed_body;
  std::vector<TypePtr> return_types;
  const auto& result_bindings = results.bindings;
  if (!result_bindings.empty()) {
    std::vector<ExprPtr> values;
    for (size_t i = 0; i < input_params.size(); ++i) {
      if (input_param_directions[i] == ParamDirection::In || !AsTensorTypeLike(input_params[i]->GetType())) {
        continue;
      }
      values.push_back(input_params[i]);
      return_types.push_back(input_params[i]->GetType());
    }
    auto ret = std::make_shared<ReturnStmt>(values, op->span_);
    outlined_body = SeqStmts::Flatten({transformed_body, ret}, op->span_);
  }

  std::vector<std::pair<std::string, std::any>> outlined_attrs;
  auto append_split_attr = [&](SplitMode split) {
    if (split != SplitMode::None) {
      outlined_attrs.emplace_back("split", static_cast<int>(split));
    }
  };
  // Propagate transport and optional local depths from pl.cross_core_slot to
  // the outlined function, where ExpandMixedKernel builds the automatic pipe.
  auto append_slot_num_attr = [&]() {
    if (op->HasAttr("slot_num")) {
      outlined_attrs.emplace_back("slot_num", op->GetAttr<int>("slot_num", 0));
    }
    if (op->HasAttr("local_slot_num")) {
      outlined_attrs.emplace_back("local_slot_num", op->GetAttr<int>("local_slot_num", 0));
    }
  };
  auto append_windowize_attr = [&]() {
    if (op->GetAttr<bool>("windowize", false)) {
      outlined_attrs.emplace_back("windowize", true);
    }
  };
  auto append_deferred_completion_waiter_attr = [&]() {
    if (deferred_wait.has_deferred_wait) {
      outlined_attrs.emplace_back(kAttrDeferredCompletionWaiter, true);
    }
  };
  // Resolve pl.set_cache_policy declarations onto the outlined function's params.
  // The scope attr is consumed here and never propagated: downstream the function
  // attr (param indices) is the single carrier until ConvertTensorToTileOps
  // converts it to per-load kwargs at pass 10.
  auto append_cache_policy_attr = [&]() {
    auto scope_cache_policies = op->GetAttr<std::vector<std::pair<VarPtr, int>>>(kAttrCachePolicyVars);
    if (scope_cache_policies.empty()) return;
    std::vector<std::pair<int32_t, int>> cache_policy_indices;
    cache_policy_indices.reserve(scope_cache_policies.size());
    for (const auto& [v, policy] : scope_cache_policies) {
      INTERNAL_CHECK_SPAN(v, op->span_)
          << "Internal error: null Var in cache_policy_vars on outlined scope '" << outlined_func_name << "'";
      auto it = input_var_to_idx.find(v.get());
      CHECK_SPAN(it != input_var_to_idx.end(), op->span_)
          << "pl.set_cache_policy(...) references tensor '" << v->name_hint_
          << "', which is not captured by the scope body. Only tensors actually read inside the "
             "scope can be declared.";
      // A bypassing read only makes sense on a tensor this kernel does not
      // write: the policy is a promise about the bytes, and the direction
      // inference above already knows whether the scope writes them.
      const ParamDirection dir = input_param_directions[static_cast<size_t>(it->second)];
      CHECK_SPAN(!IsNonAllocatingCachePolicy(static_cast<CachePolicy>(policy)) || dir == ParamDirection::In,
                 op->span_)
          << "pl.set_cache_policy(" << v->name_hint_ << ", "
          << (static_cast<CachePolicy>(policy) == CachePolicy::kBypass
                  ? "CachePolicy.BYPASS"
                  : CachePolicyToString(static_cast<CachePolicy>(policy)))
          << ") is not allowed on a tensor this scope writes (" << ParamDirectionToString(dir)
          << "). A bypassing read of bytes the same kernel writes is a coherency bug.";
      cache_policy_indices.emplace_back(it->second, policy);
    }
    // Sorted by param index for the same reason ``arg_dir_override_indices`` is:
    // the declaration set is order-independent, so two programs that differ only
    // in the order the user wrote the declarations (or in capture order) must
    // produce structurally equal IR, and dumps must stay deterministic.
    std::sort(cache_policy_indices.begin(), cache_policy_indices.end());
    outlined_attrs.emplace_back(kAttrCachePolicyParams, std::move(cache_policy_indices));
  };
  // Bridge the first-class SplitAivScopeStmt region into the function-level
  // AIV-split markers the downstream contract (passes 11-24) expects. The
  // explicit ``pl.split_aiv`` form is a node in the body, not a scope attr
  // (the old MarkCurrentScopeSplitAiv marker was deleted). When the InCore
  // body contains a region, stamp the mode-agnostic ``split_aiv=true`` bool
  // (ExpandMixedKernel copies it to both lanes; SplitVectorKernel reads it to
  // bypass its automatic per-op halving). Also stamp a coarse representative
  // ``split`` mode from the region node — but only when the scope itself
  // carries no legacy function-level split (``incore->split_``), which would
  // conflict with the derived metadata. The authoritative per-region mode is
  // ``node->split_`` and is consumed by ExpandMixedKernel.
  auto append_split_aiv_attr = [&](SplitMode incore_split) {
    SplitAivModeSummaryFinder finder;
    finder.VisitStmt(scope_body);
    if (!finder.found) return;
    // A legacy function-level split (optimizations=[pl.split(mode)], carried as
    // the scope's own split_) cannot coexist with explicit pl.split_aiv regions.
    // Region lowering derives the function metadata and would silently drop the
    // user's function-level split, so reject the
    // combination HERE — the scope's user split (incore_split) and the regions
    // are both visible only at outline time; post-outline they merge
    // indistinguishably into the function's split / split_aiv attrs (a single
    // pl.split_aiv region legitimately yields a derived function-level split).
    //
    // RFC #1820 additionally rejects a literal `pl.split(pl.SplitMode.NONE)`
    // here: it carries no split of its own, but writing it still reads as "auto
    // and manual split mixed on one scope". That spelling is invisible to this
    // pass since #2205 collapsed InCoreScopeStmt's two encodings of "no split"
    // into `SplitMode::None`, so the parser rejects it instead — where the
    // literal is still visible (see `_reject_user_split_with_split_aiv_region`).
    // This check remains the backstop for IR that never went through the parser
    // (deserialized `.pto`, programmatically built scopes).
    CHECK_SPAN(incore_split == SplitMode::None, op->span_)
        << "scope combines a function-level pl.split(...) (optimizations=[pl.split(...)]) with "
           "pl.split_aiv region(s); these are mutually exclusive AIV-split mechanisms. Remove "
           "optimizations=[pl.split(...)] or the pl.split_aiv region(s) — the function-level "
           "split would otherwise be silently dropped (the per-region split governs the lanes). "
           "To pin a custom cross-core slot count, use "
           "optimizations=[pl.cross_core_slot(slot_num=N)], which is orthogonal to splitting.";
    outlined_attrs.emplace_back(kAttrSplitAiv, true);
    // Stamp a function-level representative ``split`` mode ONLY when all regions
    // share one mode (``uniform_mode``) AND that mode is a real split. Differing
    // sibling modes have no single representative: leave the function-level mode
    // unset — the authoritative per-region mode rides ``node->split_`` (consumed
    // at pass 23). No need to re-check incore_split here: the CHECK above
    // guarantees it is None.
    //
    // ``SplitMode::None`` is excluded for the same reason the sibling
    // ``append_split_attr`` excludes it: "no split" has ONE canonical encoding at
    // the function-attr level — an absent key. ``Function::GetSplitMode`` maps a
    // stored 0 to ``nullopt`` exactly as it does an absent key, so the entry is
    // invisible to every consumer, while the parser drops it on the way back in —
    // which made print -> parse lossy (``Kwargs size mismatch``).
    if (finder.uniform_mode.has_value() && finder.uniform_mode.value() != SplitMode::None) {
      outlined_attrs.emplace_back("split", static_cast<int>(finder.uniform_mode.value()));
    }
  };
  // Captured here, attached to the synthesised dispatch below — the launch
  // spec belongs to the launch site, never to the outlined callee (see
  // ``kAttrCoreNum`` for why).
  auto spmd_scope = As<SpmdScopeStmt>(op);
  const bool host_spmd = spmd_scope && spmd_scope->HasAttr(kAttrWorkers);
  if (host_spmd) outlined_attrs.emplace_back(kAttrDispatchLevel, std::string("HOST"));
  if (auto incore = As<InCoreScopeStmt>(op)) {
    append_split_attr(incore->split_);
    append_slot_num_attr();
    append_windowize_attr();
    append_deferred_completion_waiter_attr();
    append_split_aiv_attr(incore->split_);
  }
  // Scope-kind agnostic: a cache-policy declaration reads the same on an InCore
  // task and on the Hierarchy scope that encloses one, and both outline through
  // this helper.
  append_cache_policy_attr();
  std::optional<Level> outlined_level;
  std::optional<Role> outlined_role;
  if (auto hier = As<HierarchyScopeStmt>(op)) {
    outlined_level = hier->level_;
    outlined_role = hier->role_;
  }
  auto outlined_func = std::make_shared<Function>(outlined_func_name, input_params, input_param_directions,
                                                  return_types, outlined_body, op->span_, outlined_func_type_,
                                                  outlined_level, outlined_role, std::move(outlined_attrs));
  outlined_functions_.push_back(outlined_func);

  // Rewrite both the allocation type and its shape expression with the
  // incoming bindings. Creating result projections later renames store
  // targets, which cannot be referenced before this dispatch.
  std::vector<StmtPtr> sequence;
  sequence.reserve(results.allocations.size() + 1 + results.aliases.size());
  for (const auto& allocation : results.allocations) sequence.push_back(VisitStmt(allocation));

  // Build the call site in the parent function
  auto global_var = std::make_shared<GlobalVar>(outlined_func_name);
  std::vector<ExprPtr> call_args;
  call_args.reserve(input_vars.size());
  for (const auto& input_var : input_vars) {
    // Captures must use the current caller binding. A loop carry can have a
    // new header binding when an earlier outlined scope rewrites its seed.
    call_args.push_back(ResolveCallerBinding(input_var));
  }

  // ``with pl.at(..., deps=[...]) as tid:`` attaches metadata to the
  // ScopeStmt via ``attrs_``. The outliner propagates it onto the
  // synthesised call-like expression:
  //   * ``task_id_var`` (a ``Scalar[TASK_ID]`` Var) → emit an ``ir.Submit``
  //     instead of a plain ``ir.Call``. The Submit's return type is the
  //     augmented ``Tuple{*<scope outputs>, Scalar[TASK_ID]}`` so the
  //     trailing TupleGetItem binds the producer TaskId. Mid-pipeline
  //     dumps print the synthesised call as ``pl.submit(self.<outlined>,
  //     ..., deps=[...])`` — visually distinct from a plain function call,
  //     matching the explicit ``pl.submit(...)`` surface.
  //   * ``manual_dep_edges`` → fold into ``Submit::deps_``. A scope with
  //     deps but no ``as tid`` binding gets a synthetic TaskId Var so the
  //     dispatch is still a Submit — a plain GlobalVar Call must never
  //     carry ``manual_dep_edges`` (ManualDepsOnSubmitOnly invariant).
  //   * ``arg_direction_overrides_vars`` (from ``pl.at(no_dep_args=[...])``) →
  //     translate the captured-Var list into positional indices into
  //     ``call_args`` (using the ``input_vars`` order, which call_args
  //     mirrors 1:1) and attach as ``attrs[arg_direction_overrides]``
  //     on whichever node we emit. ``DeriveCallDirections`` then
  //     overwrites those slots to ``ArgDirection::NoDep`` — the same path
  //     as ``pl.no_dep(t)`` wrappers at explicit kernel call sites.
  VarPtr scope_task_id_var = op->GetAttr<VarPtr>(kAttrTaskIdVar);
  std::vector<VarPtr> scope_dep_edges = op->GetAttr<std::vector<VarPtr>>(kAttrManualDepEdges);
  auto resource_deps = op->GetAttr<std::vector<VarPtr>>(kAttrResourceDeps);
  std::vector<VarPtr> scope_no_dep_vars = op->GetAttr<std::vector<VarPtr>>(kAttrArgDirOverrideVars);
  // Scope-level selective-dump carrier (from ``pl.dump_tag`` at parse, an
  // explicit / round-trip ``dumps=`` list, or the inline-call ``dump_vars``
  // transfer). Each entry is an outer-scope tensor Var that should be dumped on
  // this dispatch — translated below into the synthesised Call/Submit's
  // ``kAttrDumpVars`` by Var identity, exactly as ``scope_no_dep_vars`` is
  // translated into ``kAttrArgDirectionOverrides``.
  std::vector<VarPtr> scope_dump_vars = op->GetAttr<std::vector<VarPtr>>(kAttrDumpVars);
  // Speculative early-dispatch opt-in (``pl.at(..., allow_early_resolve=True)``).
  // Threaded onto the synthesised Submit below — same hint as
  // ``pl.submit(..., allow_early_resolve=True)``.
  bool scope_allow_early_resolve = op->GetAttr<bool>("allow_early_resolve", false);
  CHECK_SPAN(!deferred_wait.has_deferred_wait || !scope_allow_early_resolve, op->span_)
      << "pl.at(...) containing pld.system.defer_wait cannot use "
         "allow_early_resolve=True; the waiter's TaskId must remain unresolved until its "
         "registered signal condition is satisfied";
  // Dispatch predicate (``with pl.spmd(..., predicate=(t[i] > 0)):`` or
  // ``with pl.at(level=pl.Level.CORE_GROUP, predicate=...):``). Rides on the
  // scope from parse through SSA (which versions the Vars inside it); moved
  // onto ``Submit::predicate_`` below, after which the attr is gone — the
  // field is the single source of truth, so it is deliberately NOT copied
  // into ``submit_attrs``.
  ExprPtr scope_predicate = op->GetAttr<ExprPtr>(kAttrPredicate, nullptr);
  if (scope_predicate) {
    // Resolve the operand tensor to the value current *as of this scope*,
    // exactly as ``call_args`` are resolved above. A target-kind scope skips
    // the base ``MutateScopeAttrs`` walk (VisitScopeKind goes straight to
    // OutlineScope), so the attr still names the pre-outline SSA version. When
    // an earlier sibling scope wrote that tensor, the version it names is a
    // scope-local post-store alias that no longer exists in the parent
    // function — leaving it would emit a Submit referencing a dangling Var
    // (UseAfterDefCheck). ``VisitExpr_(const VarPtr&)`` applies
    // ``store_target_renames_``, whose entries for such aliases were
    // registered when the earlier scope was outlined.
    scope_predicate = VisitExpr(scope_predicate);
  }
  ExprPtr scope_calendar_hash = op->GetAttr<ExprPtr>(kAttrCalendarHash, nullptr);
  const bool scope_prestage_roots = op->GetAttr<bool>(kAttrPrestageRoots, false);
  CHECK_SPAN(!op->HasAttr(kAttrPrestageRoots) || op->GetScopeKind() == ScopeKind::Graph, op->span_)
      << "prestage_roots is only valid on pl.graph(...) scopes";
  if (scope_calendar_hash) {
    CHECK_SPAN(op->GetScopeKind() == ScopeKind::Graph, op->span_)
        << "calendar_hash is only valid on pl.graph(...) scopes";
    scope_calendar_hash = VisitExpr(scope_calendar_hash);
  }

  // Dependency edges (or an early-resolve flag, or a dispatch predicate)
  // force the Submit shape: deps live in the typed ``Submit::deps_`` field,
  // the flag in ``Submit::allow_early_resolve_`` and the predicate in
  // ``Submit::predicate_`` — none has a plain-Call carrier. A scope written
  // without ``as tid`` gets a synthetic (unused) TaskId Var; DCE keeps the
  // Submit itself alive (task launches are effectful) and codegen skips the
  // unconsumed trailing tuple element.
  if ((!scope_dep_edges.empty() || !resource_deps.empty() || scope_allow_early_resolve || scope_predicate) &&
      !scope_task_id_var) {
    scope_task_id_var = std::make_shared<Var>(GenerateFreshSSAName("tid"),
                                              std::make_shared<ScalarType>(DataType::TASK_ID), op->span_);
    var_types_[scope_task_id_var.get()] = scope_task_id_var->GetType();
    var_objects_[scope_task_id_var.get()] = scope_task_id_var;
    known_names_.insert(scope_task_id_var->name_hint_);
  }

  std::vector<int32_t> arg_dir_override_indices;
  if (!scope_no_dep_vars.empty()) {
    arg_dir_override_indices.reserve(scope_no_dep_vars.size());
    for (const auto& v : scope_no_dep_vars) {
      INTERNAL_CHECK_SPAN(v, op->span_)
          << "Internal error: null Var in arg_direction_overrides_vars on outlined scope '"
          << outlined_func_name << "'";
      auto it = input_var_to_idx.find(v.get());
      CHECK(it != input_var_to_idx.end())
          << "pl.at(no_dep_args=[...]) references tensor '" << v->name_hint_
          << "', which is not captured by the scope body. Only tensors actually "
          << "read or written inside `with pl.at(...):` can appear in no_dep_args=.";
      arg_dir_override_indices.push_back(it->second);
    }
    // Sort so the attr is order-independent: ``DeriveCallDirections``
    // applies overrides as a set (writes to ``dirs[idx]`` are idempotent),
    // so two programs that differ only in user-provided / capture-order
    // ordering describe the same NoDep slot set. Sorted indices make
    // ``structural_equal``'s order-sensitive vector comparison report
    // semantic equality naturally and keep IR dumps deterministic.
    std::sort(arg_dir_override_indices.begin(), arg_dir_override_indices.end());
  }

  // Translate scope dump vars into the dispatch's selective-dump arg list.
  // The dispatch's ``args_`` are exactly ``call_args`` (the captured input
  // Vars), so the entry we record IS the Var object orchestration codegen
  // matches ``args_[i]`` against by identity. A tagged tensor the scope does
  // not capture is skipped (not an error) — it is simply a forward-sticky tag
  // that this particular scope never consumes as a kernel arg. Dedup by
  // identity; preserve arg order via ``input_var_to_idx`` ascending.
  std::vector<VarPtr> dump_call_args;
  if (!scope_dump_vars.empty()) {
    std::vector<int32_t> dump_indices;
    dump_indices.reserve(scope_dump_vars.size());
    std::unordered_set<int32_t> seen_idx;
    for (const auto& v : scope_dump_vars) {
      if (!v) continue;
      auto it = input_var_to_idx.find(v.get());
      if (it == input_var_to_idx.end()) continue;  // tensor not captured here
      if (seen_idx.insert(it->second).second) dump_indices.push_back(it->second);
    }
    std::sort(dump_indices.begin(), dump_indices.end());
    dump_call_args.reserve(dump_indices.size());
    for (int32_t idx : dump_indices) {
      if (auto cav = AsVarLike(call_args[static_cast<size_t>(idx)])) dump_call_args.push_back(cav);
    }
  }

  // Determine call return type. When ``task_id_var`` is set, append the
  // TaskId element at the tail of the (already flat) return-type tuple so
  // the augmentation matches the ``pl.submit(...)`` shape.
  // Callee return types refer to fresh parameter identities. Instantiate them
  // with caller arguments before attaching them to a Call or Submit; otherwise
  // dynamic shapes leak callee-local Vars into caller assignments and uses.
  std::unordered_map<const Var*, VarPtr> caller_var_map;
  for (size_t i = 0; i < input_params.size(); ++i) {
    auto caller_var = AsVarLike(call_args[i]);
    INTERNAL_CHECK_SPAN(caller_var, op->span_) << "Internal error: outlined argument is not a variable";
    caller_var_map.emplace(input_params[i].get(), caller_var);
  }
  TrackingSubstituteMutator caller_type_mutator(caller_var_map);
  std::vector<TypePtr> effective_return_types;
  effective_return_types.reserve(return_types.size());
  for (const auto& return_type : return_types) {
    effective_return_types.push_back(caller_type_mutator.RemapType(return_type));
  }
  // Pack after remapping so result shapes retain caller-local identities.
  // Submit appends TaskId without changing the outlined callee's signature.
  auto call_return_type = MakeCallResultType(effective_return_types, scope_task_id_var != nullptr);

  // Both dispatch forms share the same metadata. The worker selector belongs
  // to the caller, so remap its SSA references without capturing it in the CHIP body.
  std::vector<std::pair<std::string, std::any>> call_attrs;
  if (!dump_call_args.empty()) {
    call_attrs.emplace_back(kAttrDumpVars, std::move(dump_call_args));
  }
  if (!arg_dir_override_indices.empty()) {
    call_attrs.emplace_back(kAttrArgDirectionOverrides, std::move(arg_dir_override_indices));
  }
  if (auto worker = op->GetAttr<ExprPtr>(kAttrWorker, nullptr)) {
    call_attrs.emplace_back(kAttrWorker, VisitExpr(worker));
  }
  if (scope_calendar_hash) {
    call_attrs.emplace_back(kAttrCalendarHash, std::move(scope_calendar_hash));
  }
  if (scope_prestage_roots) call_attrs.emplace_back(kAttrPrestageRoots, true);
  if (host_spmd) call_attrs.emplace_back(kAttrWorkers, op->GetAttr<std::vector<int32_t>>(kAttrWorkers));

  // Explicit task IDs and dependencies require Submit. Otherwise emit a plain Call.
  ExprPtr synthesised_call_expr;
  if (scope_task_id_var) {
    std::vector<ExprPtr> submit_deps(scope_dep_edges.begin(), scope_dep_edges.end());
    // Launch spec in the first-class Submit fields — the same shape
    // ``pl.spmd_submit(..., core_num=N)`` produces, so printing / codegen /
    // verification take one path.
    synthesised_call_expr = std::make_shared<Submit>(
        global_var, call_args, std::move(submit_deps), std::vector<std::pair<std::string, std::any>>{},
        std::move(call_attrs), call_return_type, op->span_,
        /*core_num=*/spmd_scope && !host_spmd ? std::optional<ExprPtr>(spmd_scope->core_num_) : std::nullopt,
        /*sync_start=*/spmd_scope && spmd_scope->sync_start_,
        /*allow_early_resolve=*/scope_allow_early_resolve,
        /*predicate=*/scope_predicate ? std::optional<ExprPtr>(scope_predicate) : std::nullopt,
        std::vector<ExprPtr>(resource_deps.begin(), resource_deps.end()));
  } else {
    // Launch spec last: the printer emits bespoke keys first and the rest in
    // ``attrs_`` order, and a reparse rebuilds them in printed order — so
    // appending keeps the dispatch structurally equal across print -> parse.
    if (spmd_scope && !host_spmd) {
      call_attrs.emplace_back(kAttrCoreNum, ExprPtr(spmd_scope->core_num_));
      if (spmd_scope->sync_start_) {
        call_attrs.emplace_back(kAttrSyncStart, true);
      }
    }
    if (!call_attrs.empty()) {
      synthesised_call_expr =
          std::make_shared<Call>(global_var, call_args, std::vector<std::pair<std::string, std::any>>{},
                                 std::move(call_attrs), call_return_type, op->span_);
    } else {
      synthesised_call_expr = std::make_shared<Call>(global_var, call_args, call_return_type, op->span_);
    }
  }
  // Keep the original name (``call_expr``) for the rest of the function —
  // AssignStmt / EvalStmt accept any ExprPtr, so the type widening from
  // ``shared_ptr<Call>`` to ``ExprPtr`` is transparent at the use sites.
  const ExprPtr& call_expr = synthesised_call_expr;

  // Resolve the call-site Var for an output variable. Scope-defined vars come from
  // scope_var_collector; store targets (external tensors) fall back to the outer symbol table.
  // Store targets get a fresh SSA name to avoid re-assigning the input variable.
  auto resolve_call_site_var = [&](const VarPtr& out_var) -> VarPtr {
    bool is_store = store_output_set.count(out_var.get()) > 0;
    if (!is_store) {
      if (var_remap_.count(out_var.get())) return ResolveCallerBinding(out_var);
      auto var_it = scope_var_collector.var_objects.find(out_var.get());
      if (var_it != scope_var_collector.var_objects.end()) {
        return var_it->second;
      }
      auto ext_it = var_objects_.find(out_var.get());
      CHECK(ext_it != var_objects_.end())
          << "Variable " << out_var->name_hint_ << " not found in var_objects";
      return ext_it->second;
    }
    auto ext_it = var_objects_.find(out_var.get());
    CHECK(ext_it != var_objects_.end()) << "Variable " << out_var->name_hint_ << " not found in var_objects";
    return CreateFreshStoreTargetVar(ext_it->second, op->span_);
  };

  // The caller's result type reflects both compact storage and any earlier
  // dispatch that rebound a shape operand. Redirect subsequent uses of local
  // outputs to that type. Captured store targets get their own SSA rename.
  for (size_t i = 0; i < result_bindings.size(); ++i) {
    for (const auto& value : result_bindings[i]) {
      if (!store_output_set.count(value.get()) &&
          !structural_equal(value->GetType(), effective_return_types[i])) {
        var_remap_[value.get()] =
            std::make_shared<Var>(value->name_hint_, effective_return_types[i], value->span_);
      }
    }
  }

  // Create assignments for output variables in the parent function.
  // We assemble the result first, then register deferred post-store alias
  // renames once — each alias maps to a store target whose fresh var is
  // populated by resolve_call_site_var (via CreateFreshStoreTargetVar) into
  // store_target_renames_, so the registration must happen after all
  // resolve_call_site_var calls.
  StmtPtr result;
  if (!scope_task_id_var && return_types.empty()) {
    result = std::make_shared<EvalStmt>(call_expr, op->span_);
  } else if (!scope_task_id_var && return_types.size() == 1) {
    INTERNAL_CHECK_SPAN(!result_bindings.front().empty(), op->span_) << "Missing single result binding";
    auto output_var = resolve_call_site_var(result_bindings.front().front());
    result = std::make_shared<AssignStmt>(output_var, call_expr, op->span_);
  } else {
    // A single live output can still occupy a nonzero slot. Submit appends
    // the TaskId after the full signature, including unobserved writebacks.
    auto ret_var =
        std::make_shared<Var>(auto_name::BuildName("ret", "", "tmp", 0), call_return_type, op->span_);
    std::vector<StmtPtr> stmts;
    stmts.push_back(std::make_shared<AssignStmt>(ret_var, call_expr, op->span_));
    for (size_t i = 0; i < result_bindings.size(); ++i) {
      if (result_bindings[i].empty()) continue;
      auto tuple_get = std::make_shared<TupleGetItemExpr>(ret_var, static_cast<int>(i), op->span_);
      auto output_var = resolve_call_site_var(result_bindings[i].front());
      stmts.push_back(std::make_shared<AssignStmt>(output_var, tuple_get, op->span_));
    }
    if (scope_task_id_var) {
      auto tid_get =
          std::make_shared<TupleGetItemExpr>(ret_var, static_cast<int>(return_types.size()), op->span_);
      stmts.push_back(std::make_shared<AssignStmt>(scope_task_id_var, tid_get, op->span_));
    }
    result = std::make_shared<SeqStmts>(stmts, op->span_);
  }

  // Bind extra SSA aliases without adding tuple slots or duplicate projections.
  sequence.push_back(result);
  for (const auto& bindings : result_bindings) {
    for (size_t i = 1; i < bindings.size(); ++i) {
      sequence.push_back(std::make_shared<AssignStmt>(resolve_call_site_var(bindings[i]),
                                                      ResolveCallerBinding(bindings.front()), op->span_));
    }
  }
  for (const auto& view : results.caller_views) {
    sequence.push_back(std::make_shared<AssignStmt>(view->var_, VisitExpr(view->value_), view->span_));
  }
  for (const auto& [alias, source] : results.aliases) {
    sequence.push_back(std::make_shared<AssignStmt>(alias, ResolveCallerBinding(source), op->span_));
  }
  if (sequence.size() > 1) result = SeqStmts::Flatten(std::move(sequence), op->span_);

  for (const auto& [alias_ptr, target_ptr] : deferred_post_store_aliases) {
    auto rename_it = store_target_renames_.find(target_ptr);
    if (rename_it != store_target_renames_.end()) {
      // var_objects_ holds the identity Var for the alias; the map itself is
      // keyed by raw pointer, so look it up rather than minting a handle.
      auto alias_it = var_objects_.find(alias_ptr);
      if (alias_it != var_objects_.end()) SetStoreTargetRename(alias_it->second, rename_it->second);
    }
  }

  // The hoisted scalar definitions belong to the caller now, ahead of the call:
  // the body may capture one as a scalar arg, and the parent's later statements
  // reference it directly. Register them in the outer symbol table first — the
  // recursion above restored it, so these Vars are otherwise invisible to a
  // sibling scope that captures one (same reason scope_task_id_var is
  // registered when it is synthesised).
  if (!hoist.hoisted.empty()) {
    for (const auto& stmt : hoist.hoisted) {
      auto assign = As<AssignStmt>(stmt);
      INTERNAL_CHECK(assign) << "Internal error: scalar hoist produced a non-AssignStmt";
      var_types_[assign->var_.get()] = assign->var_->GetType();
      var_objects_[assign->var_.get()] = assign->var_;
      known_names_.insert(assign->var_->name_hint_);
    }
    std::vector<StmtPtr> combined = hoist.hoisted;
    combined.push_back(result);
    result = SeqStmts::Flatten(std::move(combined), op->span_);
  }
  return result;
}

/**
 * @brief Generate a fresh SSA name by incrementing the numeric suffix.
 *
 * E.g. "buf_0" -> "buf_1", "x_2" -> "x_3".  Falls back to appending "_1".
 */
std::string ScopeOutliner::GenerateFreshSSAName(const std::string& original_name,
                                                const std::string& role) const {
  std::unordered_set<std::string> used_names;
  for (const auto& [var, _] : var_types_) {
    used_names.insert(var->name_hint_);
  }
  if (role.empty()) {
    return auto_name::GenerateFreshNameLike(original_name, used_names);
  }
  // Same search as GenerateFreshNameLike, but stamping the requested role rather
  // than inheriting the source name's — a carry derived from ``t__ssa_v0`` must
  // read ``t__iter_v1``, not ``t__ssa_v1``.
  auto parsed = auto_name::Parse(original_name);
  int version = parsed.version.value_or(-1) + 1;
  std::string candidate;
  do {
    candidate = auto_name::BuildName(parsed.base_name, parsed.qualifier, role, version);
    ++version;
  } while (used_names.count(candidate) > 0);
  return candidate;
}

void ScopeOutliner::RegisterVar(const VarPtr& var) {
  var_types_[var.get()] = var->GetType();
  var_objects_[var.get()] = var;
  known_names_.insert(var->name_hint_);
}

/**
 * @brief Create a fresh Var for a store-target output and register the rename.
 *
 * Registers the fresh Var in var_types_/var_objects_ and records the rename
 * in store_target_renames_ so subsequent statements (and the ReturnStmt)
 * resolve the store target to its new value.
 *
 * ``original_var`` is the *original* store-target Var, not a prior rename:
 * var_objects_ is kept as a pure identity symbol table (never rewritten with
 * call-site renames), so when N sibling scopes write the same target every
 * scope resolves it back to the same original and this overwrites the single
 * store_target_renames_ entry. The map therefore stays flat — one key, the
 * latest value — and call-site / ReturnStmt lookups need no chain chasing.
 */
VarPtr ScopeOutliner::CreateFreshStoreTargetVar(const VarPtr& original_var, const Span& span) {
  std::string fresh_name = GenerateFreshSSAName(original_var->name_hint_);
  auto seed = ResolveCallerBinding(original_var);
  auto fresh_var = std::make_shared<Var>(fresh_name, seed->GetType(), span);
  NoteStoreTargetRename(original_var, seed, fresh_var);
  SetStoreTargetRename(original_var, fresh_var);
  RegisterVar(fresh_var);
  return fresh_var;
}

/**
 * @brief Generate a naming suffix from hierarchy level and optional role.
 *
 * Produces lowercase suffixes like "_host_sub_worker_", "_global_orch_", "_chip_".
 */
std::string ScopeOutliner::GenerateHierarchySuffix(Level level, const std::optional<Role>& role) {
  std::string name = "_";
  switch (level) {
    case Level::UNDEFINED:
      name += "undefined";
      break;
    case Level::AIV:
      name += "aiv";
      break;
    case Level::AIC:
      name += "aic";
      break;
    case Level::CORE_GROUP:
      name += "core_group";
      break;
    case Level::CHIP_DIE:
      name += "chip_die";
      break;
    case Level::CHIP:
      name += "chip";
      break;
    case Level::HOST:
      name += "host";
      break;
    case Level::CLUSTER_0:
      name += "cluster0";
      break;
    case Level::CLUSTER_1:
      name += "cluster1";
      break;
    case Level::CLUSTER_2:
      name += "cluster2";
      break;
    case Level::GLOBAL:
      name += "global";
      break;
  }
  if (role.has_value()) {
    name += (role.value() == Role::Orchestrator) ? "_orch" : "_sub_worker";
  }
  return name + "_";
}

/// Infer parameter directions for the outlined function by examining the scope body.
///
/// Strategy:
///   0. Collect which captured vars the body *reads* — every use except an
///      operand the operator declares it purely overwrites. Conservative by
///      construction: an unrecognised use counts as a read, so the
///      classification can only err towards ``InOut``.
///   1. Mark every captured var the body writes. Which argument an operator
///      writes comes from its registry declaration (`set_arg_effect`), so a
///      scope writing through ``tile.mscatter``, ``tensor.write``,
///      ``pld.tile.put`` or any other declared writer is classified the same
///      way as one writing through ``tile.store``. Two sources feed this: the
///      exported ``store_output_set`` (targets that also become outputs) and a
///      scan of the body, which catches an SSA-pure writer such as
///      ``tensor.assemble`` whose result the caller rebinds — without it the
///      spmd wrapper for ``for n0 in pl.spmd(...): out = pl.assemble(out,
///      slice, [...])`` keeps direction In on the shared output and the
///      orchestration codegen drops the SSA-result alias for the call.
///   2. Merge ``Out``/``InOut`` directions from inner GlobalVar calls
///
/// A written param is ``InOut`` only when Step 0 also saw a read; a
/// write-only param is ``Out``. Claiming ``InOut`` for a param the body never
/// reads is not a conservative approximation — it is a false read that
/// survives all the way into ``DistributedCodegen::EmitCallToWorker``, which
/// tags each per-rank chip dispatch from the callee direction and so turns
/// disjoint per-rank slices of one ``pl.Out`` tensor into a cross-rank
/// dependency (issue #2415). Ordering that a write-only param genuinely needs
/// is not lost: ``DeriveCallDirections`` re-derives the *call-site* direction
/// and promotes a callee ``Out`` back to ``InOut`` under a sequential
/// ancestor, behind a prior writer of the same root, or when the root is an
/// enclosing ``InOut`` param.
std::vector<ParamDirection> ScopeOutliner::InferParamDirections(
    const std::vector<VarPtr>& input_vars, const StmtPtr& body,
    const std::unordered_set<const Var*>& store_output_set,
    const std::unordered_map<const Var*, const Var*>& storage_roots) const {
  std::vector<ParamDirection> directions(input_vars.size(), ParamDirection::In);

  // Build input_var pointer → index map (shared by every inference step below).
  std::unordered_map<const Var*, size_t> var_to_idx;
  for (size_t i = 0; i < input_vars.size(); ++i) {
    var_to_idx[input_vars[i].get()] = i;
  }

  // Project the shared storage index onto the captures in this signature.
  for (const auto& [alias, root] : storage_roots) {
    auto it = var_to_idx.find(root);
    if (it != var_to_idx.end()) var_to_idx.emplace(alias, it->second);
  }

  // Step 0: which captured vars does the body read? A written param earns
  // ``InOut`` only when it is also read; write-only earns ``Out``.
  std::vector<bool> has_read(input_vars.size(), false);
  ParamReadCollector(var_to_idx, has_read, program_).VisitStmt(body);
  std::vector<ParamDirection> written_direction(input_vars.size());
  for (size_t i = 0; i < input_vars.size(); ++i) {
    written_direction[i] = has_read[i] ? ParamDirection::InOut : ParamDirection::Out;
  }

  // Step 1a: mark the exported write targets
  for (size_t i = 0; i < input_vars.size(); ++i) {
    if (store_output_set.count(input_vars[i].get())) {
      directions[i] = written_direction[i];
    }
  }

  // Step 1b: scan the body for writes the exported set does not carry. An
  // SSA-pure writer such as ``tensor.assemble`` returns a fresh Tensor, so it
  // never enters ``store_output_set``, yet its destination operand is the
  // caller's backing buffer and the result aliases it in place.
  class WrittenParamUpgrader : public IRVisitor {
   public:
    WrittenParamUpgrader(const std::unordered_map<const Var*, size_t>& var_to_idx,
                         std::vector<ParamDirection>& directions,
                         const std::vector<ParamDirection>& written_direction)
        : var_to_idx_(var_to_idx), directions_(directions), written_direction_(written_direction) {}

   protected:
    void VisitExpr_(const CallPtr& call) override {
      for (const auto& target : CallWriteTargets(call)) {
        auto it = var_to_idx_.find(target.var.get());
        if (it == var_to_idx_.end()) continue;
        directions_[it->second] =
            MergeParamDirection(directions_[it->second], written_direction_[it->second]);
      }
      IRVisitor::VisitExpr_(call);
    }

   private:
    const std::unordered_map<const Var*, size_t>& var_to_idx_;
    std::vector<ParamDirection>& directions_;
    const std::vector<ParamDirection>& written_direction_;
  };
  WrittenParamUpgrader(var_to_idx, directions, written_direction).VisitStmt(body);

  if (!program_) return directions;

  // Step 2: collect all GlobalVar function calls in the body and merge
  // ``Out``/``InOut`` directions from their callees onto our parameters.
  class CallFinder : public IRVisitor {
   public:
    std::vector<CallPtr> found_calls;
    void VisitExpr_(const CallPtr& call) override {
      Record(call);
      IRVisitor::VisitExpr_(call);
    }

    /// A task launch calls its callee just as a plain call does, and the base
    /// visitor's Submit handler does not forward here (see
    /// `.claude/rules/pass-submit-awareness.md`), so a `pl.submit` inside an
    /// outlined scope would otherwise contribute no callee direction at all.
    /// The transient view shares the original positional arguments.
    void VisitExpr_(const SubmitPtr& submit) override {
      Record(SubmitToCallView(submit));
      IRVisitor::VisitExpr_(submit);
    }

   private:
    void Record(const CallPtr& call) {
      if (std::dynamic_pointer_cast<const GlobalVar>(call->op_)) {
        found_calls.push_back(call);
      }
    }
  };

  CallFinder finder;
  finder.VisitStmt(body);
  if (finder.found_calls.empty()) return directions;

  // Accumulate what the callees prove about each capture as two independent
  // observations rather than folding one direction at a time.
  //
  // ``ParamDirection`` is not a lattice this evidence can be merged along.
  // ``In`` is the *no evidence yet* floor — ``directions`` is seeded with it —
  // so ``MergeParamDirection`` cannot read an ``In`` operand as "somebody read
  // this" without also promoting every write-only capture to ``InOut``, which
  // is the false read issue #2415 exists to prevent. Folding per call therefore
  // dropped a real read: a capture handed to one callee's ``In`` slot and
  // another's ``Out`` slot merged to ``In``, then to ``Out``, losing the first
  // observation. Kept apart, the two combine into the ``InOut`` such a capture
  // actually is, and a capture only ever written still comes out ``Out``.
  std::vector<bool> callee_reads(input_vars.size(), false);
  std::vector<bool> callee_writes(input_vars.size(), false);
  for (const auto& call : finder.found_calls) {
    auto gv = std::dynamic_pointer_cast<const GlobalVar>(call->op_);
    if (!gv) continue;
    auto callee = program_->GetFunction(gv->name_);
    if (!callee) continue;
    const auto& call_args = call->args_;
    const auto& callee_dirs = callee->param_directions_;
    for (size_t arg_idx = 0; arg_idx < call_args.size() && arg_idx < callee_dirs.size(); ++arg_idx) {
      // ``AsVarLike``: a loop-carried capture arrives as an ``IterArg``, which
      // has its own ``ObjectKind`` and so never matches ``As<Var>``
      // (`.claude/rules/ir-kind-traits.md`). Missing it pinned the wrapper
      // parameter to the seeded ``In`` no matter what the callee declared.
      auto arg_var = AsVarLike(call_args[arg_idx]);
      if (!arg_var) continue;
      auto it = var_to_idx.find(arg_var.get());
      if (it == var_to_idx.end()) continue;
      const ParamDirection callee_dir = callee_dirs[arg_idx];
      if (callee_dir == ParamDirection::In || callee_dir == ParamDirection::InOut) {
        callee_reads[it->second] = true;
      }
      if (callee_dir == ParamDirection::Out || callee_dir == ParamDirection::InOut) {
        callee_writes[it->second] = true;
      }
    }
  }

  // Only a write is new information here; a callee that merely reads its slot
  // leaves the capture where the body put it. The read half of the verdict
  // combines *both* sources: a slot some callee reads, and a read Step 0 saw in
  // this body. Step 0's answer is now trustworthy for this — it skips the
  // arguments a callee declares ``Out``, so ``has_read`` no longer counts the
  // argument pass itself and means what it says. Consulting only the callees
  // would drop the read in
  //
  //     value = pl.load(shared, ...)   # this body reads it
  //     self.overwrite(shared)         # and a callee overwrites it
  //
  // leaving ``shared`` ``Out`` and telling the wrapper it need not stage the
  // very contents ``pl.load`` consumes.
  for (size_t i = 0; i < input_vars.size(); ++i) {
    if (!callee_writes[i]) continue;
    const bool is_read = callee_reads[i] || has_read[i];
    directions[i] = MergeParamDirection(directions[i], is_read ? ParamDirection::InOut : ParamDirection::Out);
  }

  return directions;
}

}  // namespace outline_utils
}  // namespace ir
}  // namespace pypto
