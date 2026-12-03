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
 * @file insert_comm_fence_pass.cpp
 * @brief Insert the ptoas data-before-signal memory markers around cross-rank
 *        publish (`pld.system.notify`) and consume (`pld.system.wait`) points.
 *
 *   - Publish side: each publishing GM write requires a
 *     `pto.fence.barrier_all #pto.fence_scope<gm>`. Local and opaque writes
 *     also receive cache maintenance before the fence. Any later
 *     `pto.comm.tnotify` that releases that data is satisfied by this fence,
 *     including a notify in a different loop; the fence does *not* need to sit
 *     next to the notify. A pure barrier notify (no data at all) needs nothing.
 *   - Consume side: a cacheable GM load after `pto.comm.twait` / a successful
 *     `pto.comm.ttest` requires a `pto.cmo.cacheinvalid all #pto.address_space<gm>`
 *     first (so the reader sees the peer's fresh write).
 *
 * Both markers are the same `system.cacheinvalid` op: with a (tensor, shapes,
 * offsets) region it invalidates that sub-region; with no argument it
 * invalidates the whole GM address space (`... cacheinvalid all ...`).
 *
 * So a single structural traversal inserts, per op:
 *
 *   - after each **local publishing write** (window-bound `tile.store`, or `get`
 *     into a local destination): a whole-tensor region `system.cacheinvalid` of
 *     the written region followed **immediately** by a GM `system.fence`.
 *   - after each **remote publishing write** (`remote_store` / `put`): only a GM
 *     `system.fence`. Both transfers bypass the producer scalar data cache.
 *   - after each **wait**: a no-arg (whole-GM) `system.cacheinvalid` marked as a
 *     communication acquire. PTOAS may omit a marked CMO if scalar GM cache
 *     maintenance is unnecessary. Batched:
 *     a *pure wait-loop* (a for/while whose body contains only waits through
 *     seq/if nesting, with memory-inert control expressions) and a run of
 *     consecutive waits each share ONE whole-GM cacheinvalid after the loop/run
 *     instead of one after every wait — nothing memory-touching happens between
 *     the waits, so after the last is equivalent to after every wait.
 *   - **notify**: nothing.
 *
 * Example sequences:
 *
 *   remote_store; notify         -> remote_store; fence; notify
 *   put; notify                  -> put; fence; notify
 *   store(win); notify           -> store(win); cacheinvalid(win); fence; notify
 *   wait; read                   -> wait; cacheinvalid(comm_acquire=True); read
 *
 * The region cacheinvalid covers the whole target tensor (full shape at zero
 * offsets), reusing the tensor type's dim exprs; narrowing to the precise written
 * sub-region is a planned follow-up.
 *
 * Idempotent: a write already followed by its region cacheinvalid + fence, and a
 * wait already followed by a whole-GM cacheinvalid, are left alone. Runs last in
 * the Default pipeline (after all statement-reordering passes) so the inserted ops
 * stay adjacent through codegen.
 */

#include <cstddef>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace pass {

namespace {

// The effect a leaf statement has on the inserted markers.
enum class Effect { kWrite, kWait, kNone };

// The call carried by a leaf statement, if any.
CallPtr LeafCall(const StmtPtr& stmt) {
  ExprPtr value;
  if (auto eval = As<EvalStmt>(stmt)) {
    value = eval->expr_;
  } else if (auto assign = As<AssignStmt>(stmt)) {
    value = assign->value_;
  }
  return value ? As<Call>(value) : nullptr;
}

// Classify a call-like statement (EvalStmt / AssignStmt). A submit is treated
// conservatively as a publishing write for ordering; its launched task body is
// not analysed here (and it has no single region to cacheinvalidate). Notifies
// are intentionally *not* classified: ptoas ties the release fence to the write's
// cacheinvalid, not to the notify, so the notify needs no marker of its own.
Effect StmtEffect(const StmtPtr& stmt) {
  ExprPtr value;
  if (auto eval = As<EvalStmt>(stmt)) {
    value = eval->expr_;
  } else if (auto assign = As<AssignStmt>(stmt)) {
    value = assign->value_;
  }
  if (!value) return Effect::kNone;
  if (auto call = As<Call>(value)) {
    if (op_predicates::IsPublishingWrite(call)) return Effect::kWrite;
    if (IsOp(call, "pld.system.wait")) return Effect::kWait;
    return Effect::kNone;
  }
  if (As<Submit>(value)) return Effect::kWrite;
  return Effect::kNone;
}

// The local destination tensor of a publishing write, whose cache lines this pass
// invalidates after it (a region `system.cacheinvalid(target)` addresses `target`'s
// local base). Correct for a local-window store (`tile.store`), a scalar write
// (`tensor.write`), or a peer-read into a local destination (`get`).
// The **remote** writes `remote_store` / `put` land at
// a peer-offset address (`local_ptr + delems(peer)`) that a local-target
// cacheinvalid cannot address, so they return null here — see `IsRemoteWrite`.
ExprPtr PublishingWriteTarget(const CallPtr& call) {
  if (!call || !call->op_) return nullptr;
  if (IsOp(call, "pld.tile.get") || IsOp(call, "pld.tensor.get")) {
    return call->args_.empty() ? nullptr : call->args_[0];  // (dst, ...) — local destination
  }
  if (IsOp(call, "tile.store")) {
    return call->args_.size() > 2 ? call->args_[2] : nullptr;  // (tile, indices, dst)
  }
  if (IsOp(call, "tensor.write")) {
    return call->args_.empty() ? nullptr : call->args_[0];  // (dst, indices, value)
  }
  return nullptr;  // remote_store / put -> remote write, see IsRemoteWrite
}

// Remote writes use a peer-offset GM address. The pass inserts their release fence.
bool IsRemoteWrite(const CallPtr& call) {
  if (!call || !call->op_) return false;
  return IsOp(call, "pld.tile.remote_store") || IsOp(call, "pld.tile.put") || IsOp(call, "pld.tensor.put");
}

// A target tensor usable for cacheinvalid: a `Var`-like with a `TensorType`.
VarPtr AsInvalidatableTarget(const ExprPtr& target) {
  if (!target) return nullptr;
  auto var = AsVarLike(target);
  if (!var || !AsTensorTypeLike(var->GetType())) return nullptr;
  return var;
}

// The invalidatable target of `stmt` if it is a publishing write, else null.
ExprPtr WriteTargetToInvalidate(const StmtPtr& stmt) {
  if (StmtEffect(stmt) != Effect::kWrite) return nullptr;
  auto target = PublishingWriteTarget(LeafCall(stmt));
  return AsInvalidatableTarget(target) ? target : nullptr;
}

bool IsLeafOp(const StmtPtr& stmt, const char* op_name) {
  auto call = LeafCall(stmt);
  return call && IsOp(call, op_name);
}

// True if `stmt` is a region `system.cacheinvalid` whose target Var is `target`.
bool IsCacheInvalidFor(const StmtPtr& stmt, const ExprPtr& target) {
  auto call = LeafCall(stmt);
  if (!call || !IsOp(call, "system.cacheinvalid") || call->args_.empty()) return false;
  auto have = AsVarLike(call->args_[0]);
  auto want = AsVarLike(target);
  return have && want && have.get() == want.get();
}

// True if `stmt` is a whole-GM `system.cacheinvalid` (the no-argument form).
bool IsCacheInvalidAll(const StmtPtr& stmt) {
  auto call = LeafCall(stmt);
  return call && IsOp(call, "system.cacheinvalid") && call->args_.empty();
}

// True if evaluating `expr` can perform a memory read (a cached GM scalar load).
// Control expressions (if conditions, loop bounds/conditions) that read GM
// disqualify a wait-loop from being "pure": the consume-side whole-GM
// cacheinvalid cannot be deferred past a read that could observe stale peer
// data (an InCore `tensor.read` lowers to a cached `pto.load`).
bool ExprMayRead(const ExprPtr& expr) {
  if (!expr) return false;
  if (auto call = As<Call>(expr)) {
    if (IsOp(call, "tensor.read")) return true;
    for (const auto& arg : call->args_) {
      if (ExprMayRead(arg)) return true;
    }
    return false;
  }
  if (auto bin = As<BinaryExpr>(expr)) {
    if (ExprMayRead(bin->left_)) return true;
    return ExprMayRead(bin->right_);
  }
  if (auto un = As<UnaryExpr>(expr)) {
    return ExprMayRead(un->operand_);
  }
  if (auto tuple = As<MakeTuple>(expr)) {
    for (const auto& el : tuple->elements_) {
      if (ExprMayRead(el)) return true;
    }
    return false;
  }
  if (auto get = As<TupleGetItemExpr>(expr)) {
    return ExprMayRead(get->tuple_);
  }
  return false;
}

// Whole-tensor cacheinvalid for `target`: region = the target's full shape at
// all-zero offsets. Reuses the tensor type's dim exprs (in scope — the target
// was just written), so no per-write offset SSA is needed.
StmtPtr MakeCacheInvalid(const ExprPtr& target, const Span& span) {
  auto var = AsInvalidatableTarget(target);
  INTERNAL_CHECK_SPAN(var, span)
      << "Internal error: cacheinvalid target must be a tensor Var (checked before insert)";
  auto tensor_type = AsTensorTypeLike(var->GetType());
  std::vector<ExprPtr> shape_elems = tensor_type->shape_;
  std::vector<ExprPtr> zero_offsets;
  zero_offsets.reserve(shape_elems.size());
  for (size_t i = 0; i < shape_elems.size(); ++i) {
    zero_offsets.push_back(std::make_shared<ConstInt>(0, DataType::INDEX, span));
  }
  auto shapes_tuple = std::make_shared<MakeTuple>(std::move(shape_elems), span);
  auto offsets_tuple = std::make_shared<MakeTuple>(std::move(zero_offsets), span);
  auto call =
      OpRegistry::GetInstance().Create("system.cacheinvalid", {target, shapes_tuple, offsets_tuple}, span);
  return std::make_shared<EvalStmt>(call, span);
}

StmtPtr MakeNoArgOp(const char* op_name, const Span& span) {
  return std::make_shared<EvalStmt>(OpRegistry::GetInstance().Create(op_name, /*args=*/{}, span), span);
}

// Whole-GM cacheinvalid: the no-argument form of `system.cacheinvalid`.
StmtPtr MakeCacheInvalidAll(const Span& span) { return MakeNoArgOp("system.cacheinvalid", span); }

StmtPtr MakeCommAcquire(const Span& span) {
  auto call = OpRegistry::GetInstance().Create("system.cacheinvalid", {}, {{"comm_acquire", true}}, span);
  return std::make_shared<EvalStmt>(call, span);
}

// Structural traversal: emit `cacheinvalid; fence` after every publishing write
// and `cacheinvalid(comm_acquire=True)` after every wait. No control-flow state
// is needed — both rules are purely local — so if/for/while bodies are visited
// normally; the only special handling is wrapping a bare single-statement body
// (a write/wait that is the sole body of an if/for without an enclosing SeqStmts).
class InsertCommMarkers : public IRMutator {
 public:
  explicit InsertCommMarkers(ProgramPtr program) : program_(std::move(program)) {}
  // Entry point: process a function body (delegates to the same bare-body-aware
  // wrapping used for if/for/while bodies).
  StmtPtr MarkTopLevel(const StmtPtr& body) { return MarkBody(body); }

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    std::vector<StmtPtr> out;
    out.reserve(op->stmts_.size());
    bool changed = false;
    const auto& stmts = op->stmts_;
    for (size_t i = 0; i < stmts.size(); ++i) {
      const StmtPtr& child = stmts[i];
      const Effect eff = GetEffect(child);
      // A pure wait-loop (the mesh composite's `for src: if src != me: wait`)
      // performs no memory access between the waits, so ONE whole-GM
      // cacheinvalid after the loop replaces the per-wait invalidates inside
      // it. Suppress the per-wait insertion while visiting such a loop's body.
      const bool pure_wait_loop = IsPureWaitLoop(child);
      const bool saved_pwl = in_pure_wait_loop_;
      if (pure_wait_loop) in_pure_wait_loop_ = true;
      auto new_child = VisitStmt(child);
      in_pure_wait_loop_ = saved_pwl;
      if (new_child.get() != child.get()) changed = true;
      out.push_back(std::move(new_child));
      // Publish side, local write: a region cacheinvalid + fence after it.
      if (auto target = WriteTargetToInvalidate(child)) {
        const bool already = i + 2 < stmts.size() && IsCacheInvalidFor(stmts[i + 1], target) &&
                             IsLeafOp(stmts[i + 2], "system.fence");
        if (!already) {
          out.push_back(MakeCacheInvalid(target, child->span_));
          out.push_back(MakeNoArgOp("system.fence", child->span_));
          changed = true;
        }
      } else if (IsRemoteWrite(LeafCall(child))) {
        if (!(i + 1 < stmts.size() && IsLeafOp(stmts[i + 1], "system.fence"))) {
          out.push_back(MakeNoArgOp("system.fence", child->span_));
          changed = true;
        }
      } else if (eff == Effect::kWrite) {
        // Opaque publishing write with no single addressable region — a `Submit`
        // (async task launch) or a call to an unregistered/un-analysed op. Be
        // conservative: a whole-GM cacheinvalid + GM fence covers whatever it wrote.
        const bool already =
            i + 2 < stmts.size() && IsCacheInvalidAll(stmts[i + 1]) && IsLeafOp(stmts[i + 2], "system.fence");
        if (!already) {
          out.push_back(MakeCacheInvalidAll(child->span_));
          out.push_back(MakeNoArgOp("system.fence", child->span_));
          changed = true;
        }
      }
      // Consume side: a whole-GM cacheinvalid after waits, batched. A pure
      // wait-loop gets one after the loop; a run of consecutive waits shares
      // one after the run (no memory access between the waits in either case).
      if (pure_wait_loop) {
        if (!(i + 1 < stmts.size() && IsCacheInvalidAll(stmts[i + 1]))) {
          out.push_back(MakeCommAcquire(child->span_));
          changed = true;
        }
      } else if (eff == Effect::kWait && !in_pure_wait_loop_) {
        const bool next_is_wait = i + 1 < stmts.size() && GetEffect(stmts[i + 1]) == Effect::kWait;
        const bool already = i + 1 < stmts.size() && IsCacheInvalidAll(stmts[i + 1]);
        if (!next_is_wait && !already) {
          out.push_back(MakeCommAcquire(child->span_));
          changed = true;
        }
      }
    }
    if (!changed) return op;
    return SeqStmts::Flatten(std::move(out), op->span_);
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto new_then = MarkBody(op->then_body_);
    auto new_else = op->else_body_;
    if (op->HasElse()) new_else = MarkBody(op->else_body_);
    const bool then_changed = new_then.get() != op->then_body_.get();
    const bool else_changed = op->HasElse() && new_else.get() != op->else_body_.get();
    if (!then_changed && !else_changed) return op;
    auto result = MutableCopy(op);
    result->then_body_ = std::move(new_then);
    result->else_body_ = std::move(new_else);
    return result;
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override { return VisitLoop(op, op->body_); }
  StmtPtr VisitStmt_(const WhileStmtPtr& op) override { return VisitLoop(op, op->body_); }

 private:
  // Visit a body that may be a bare single statement (an `if`/`for` body without
  // an enclosing SeqStmts, e.g. `if p != me: remote_store(...)`). A SeqStmts body
  // is handled by its own visitor; a bare leaf gets its markers wrapped here.
  // After the first run a wrapped body is a SeqStmts, so the pass stays idempotent.
  ControlFlowBodyPtr MarkBody(const ControlFlowBodyPtr& body) {
    auto stmts = EnsureFlatSeqStmts(MarkBody(body->stmts_), body->stmts_);
    return stmts == body->stmts_ ? body : body->WithStmts(stmts);
  }

  StmtPtr MarkBody(const StmtPtr& body) {
    if (As<SeqStmts>(body)) return VisitStmt(body);
    const Effect eff = GetEffect(body);
    // A bare body that is itself a pure wait-loop (a single-loop function or an
    // if/for body) must suppress the per-wait invalidates while its body is
    // visited — exactly like the SeqStmts path does for a pure loop child — and
    // emit ONE whole-GM cacheinvalid after the loop below. Without the
    // suppression the bare-body shape would keep a per-iteration flush and add
    // a flush after the loop, defeating the batching.
    const bool pure_wait_loop = IsPureWaitLoop(body);
    const bool saved_pwl = in_pure_wait_loop_;
    if (pure_wait_loop) in_pure_wait_loop_ = true;
    auto visited = VisitStmt(body);
    in_pure_wait_loop_ = saved_pwl;
    std::vector<StmtPtr> out{visited};
    if (auto target = WriteTargetToInvalidate(body)) {
      out.push_back(MakeCacheInvalid(target, body->span_));
      out.push_back(MakeNoArgOp("system.fence", body->span_));
    } else if (IsRemoteWrite(LeafCall(body))) {
      out.push_back(MakeNoArgOp("system.fence", body->span_));
    } else if (eff == Effect::kWrite) {
      // Opaque write (Submit / unregistered op): conservative whole-GM ci + fence.
      out.push_back(MakeCacheInvalidAll(body->span_));
      out.push_back(MakeNoArgOp("system.fence", body->span_));
    }
    if (eff == Effect::kWait && !saved_pwl) out.push_back(MakeCommAcquire(body->span_));
    // A bare body that is itself a pure wait-loop (e.g. a single-loop function
    // or if/for body): one whole-GM cacheinvalid after the loop.
    if (!saved_pwl && pure_wait_loop) out.push_back(MakeCommAcquire(body->span_));
    if (out.size() == 1) return visited;
    return SeqStmts::Flatten(std::move(out), body->span_);
  }

  template <typename LoopPtr>
  StmtPtr VisitLoop(const LoopPtr& op, const ControlFlowBodyPtr& body) {
    auto new_body = MarkBody(body);
    if (new_body.get() == body.get()) return op;
    auto result = MutableCopy(op);
    result->body_ = std::move(new_body);
    return result;
  }

  // True if `stmt` is a for/while whose body (through seq/if/for/while nesting)
  // contains only `pld.system.wait` leaves — and at least one — and whose
  // control expressions are memory-inert. No read or write can occur between
  // the waits, so a single consume-side whole-GM cacheinvalid after the loop is
  // equivalent to one after every wait — turning (P-1) whole-cache flushes into
  // 1 per barrier generation in the mesh composite.
  bool IsPureWaitLoop(const StmtPtr& stmt) {
    if (auto for_ = As<ForStmt>(stmt)) {
      return ClassifyWaitPurity(for_->body_->stmts_) == WaitPurity::kPureWithWait;
    }
    if (auto while_ = As<WhileStmt>(stmt)) {
      return ClassifyWaitPurity(while_->body_->stmts_) == WaitPurity::kPureWithWait;
    }
    return false;
  }

  // Wait-only structure, optionally with at least one wait. The third state
  // exists because a wait-free body is NOT a "pure wait-loop" for batching:
  // an empty SeqStmts (or an empty IfStmt branch) is vacuously "wait-only", so
  // a boolean cannot express the distinction — and treating it as pure would
  // make the pass append a whole-GM cacheinvalid after a loop that emitted
  // nothing before, a regression in a pass whose point is removing flushes.
  enum class WaitPurity { kNotPure, kPureNoWait, kPureWithWait };

  // Memoized purity. Without the memo, every enclosing SeqStmts/MarkBody would
  // re-scan the whole descendant subtree of a nested pure wait-loop before the
  // mutator traversal does the same for each inner loop — O(N²) for N nested
  // loops. Each node is classified once per pass.
  WaitPurity ClassifyWaitPurity(const StmtPtr& stmt) {
    if (!stmt) return WaitPurity::kPureNoWait;
    auto it = purity_cache_.find(stmt.get());
    if (it != purity_cache_.end()) return it->second;
    const WaitPurity result = ClassifyWaitPurityImpl(stmt);
    purity_cache_.emplace(stmt.get(), result);
    return result;
  }

  WaitPurity ClassifyWaitPurityImpl(const StmtPtr& stmt) {
    if (auto seq = As<SeqStmts>(stmt)) {
      bool any_wait = false;
      for (const auto& s : seq->stmts_) {
        const WaitPurity c = ClassifyWaitPurity(s);
        if (c == WaitPurity::kNotPure) return WaitPurity::kNotPure;
        if (c == WaitPurity::kPureWithWait) any_wait = true;
      }
      return any_wait ? WaitPurity::kPureWithWait : WaitPurity::kPureNoWait;
    }
    if (auto iff = As<IfStmt>(stmt)) {
      if (ExprMayRead(iff->condition_)) return WaitPurity::kNotPure;
      const WaitPurity then_p = ClassifyWaitPurity(iff->then_body_->stmts_);
      if (then_p == WaitPurity::kNotPure) return WaitPurity::kNotPure;
      // `if c: wait` with no else stays pure: on the fall-through path the body
      // performs no memory access, so the loop may wait on some iterations and
      // skip others without ever touching memory in between.
      if (!iff->HasElse()) return then_p;
      const WaitPurity else_p = ClassifyWaitPurity(iff->else_body_->stmts_);
      if (else_p == WaitPurity::kNotPure) return WaitPurity::kNotPure;
      // Pure in both branches AND at least one branch contains a wait. An empty
      // else (kPureNoWait) must not disqualify an otherwise-waiting if.
      return (then_p == WaitPurity::kPureWithWait || else_p == WaitPurity::kPureWithWait)
                 ? WaitPurity::kPureWithWait
                 : WaitPurity::kPureNoWait;
    }
    if (auto for_ = As<ForStmt>(stmt)) {
      // Loop bounds are control expressions evaluated each iteration; a GM read
      // there must disqualify the loop — the deferred invalidate could otherwise
      // be observed by a stale cached load.
      if (ExprMayRead(for_->start_) || ExprMayRead(for_->stop_) || ExprMayRead(for_->step_)) {
        return WaitPurity::kNotPure;
      }
      return ClassifyWaitPurity(for_->body_->stmts_);
    }
    if (auto while_ = As<WhileStmt>(stmt)) {
      if (ExprMayRead(while_->condition_)) return WaitPurity::kNotPure;
      return ClassifyWaitPurity(while_->body_->stmts_);
    }
    return IsLeafOp(stmt, "pld.system.wait") ? WaitPurity::kPureWithWait : WaitPurity::kNotPure;
  }

  Effect GetEffect(const StmtPtr& stmt) const {
    // VF declarations borrow local Tiles and cannot capture GM tensors. Their
    // memory effects are synchronized by the annotated Tile adapter in PTOAS,
    // so the opaque-call GM publication fallback would add a spurious fence.
    if (ResolveVFCall(LeafCall(stmt), program_)) return Effect::kNone;
    return StmtEffect(stmt);
  }

  ProgramPtr program_;

  /// Set while visiting a pure wait-loop's body: suppresses the per-wait
  /// consume-side cacheinvalid (the loop's containing sequence emits one
  /// whole-GM cacheinvalid after the loop instead).
  bool in_pure_wait_loop_ = false;

  /// Purity memo keyed by original node pointer (see `ClassifyWaitPurity`).
  std::unordered_map<const Stmt*, WaitPurity> purity_cache_;
};

// Order local writes before a Gather PUT gives URMA access to ordinary GM.
// Incoming tensors may alias even when their SSA variables or MemRefs differ.
// Within a straight-line block all potentially aliasing GM stores therefore
// share a release state. A GM fence drains every preceding MTE3 store; keep
// opaque or Scalar writes pending until whole-cache maintenance and a fence.
class InsertGatherPayloadFences : public IRMutator {
 public:
  StmtPtr Run(const StmtPtr& body) { return RewriteBlock(body, PendingWrite::kNone); }

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override { return RewriteBlock(op, PendingWrite::kUnknown); }
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override { return RewriteLeaf(op); }
  StmtPtr VisitStmt_(const EvalStmtPtr& op) override { return RewriteLeaf(op); }

 private:
  enum class PendingWrite { kNone, kMte3, kUnknown };

  struct ReleaseState {
    PendingWrite pending;
    bool previous_whole_cache_clean = false;
  };

  // Only the plain Vec-to-GM tile store follows the MTE3 path for which we
  // can omit Scalar data-cache maintenance. Treat other writes conservatively.
  static bool IsMte3Store(const CallPtr& call) {
    if (!IsOp(call, "tile.store") || call->args_.empty()) return false;
    const auto tile = As<TileType>(call->args_[0]->GetType());
    return tile && tile->memory_space_ == MemorySpace::Vec &&
           GetIntKwarg(call->kwargs_, "atomic", static_cast<int>(AtomicType::kNone)) ==
               static_cast<int>(AtomicType::kNone);
  }

  static bool MayWriteGm(const CallPtr& call) {
    // These operations read user buffers or operate on local session state.
    // A legal Gather writes a peer's window plus private descriptor scratch.
    if (IsOp(call, "tile.load") || IsOp(call, "tile.alloc") || IsOp(call, "pld.system.rank") ||
        IsOp(call, "pld.system.get_comm_ctx") || IsOp(call, "pld.system.make_session") ||
        IsOp(call, "pld.system.defer_wait_event") || IsOp(call, "system.cacheinvalid") ||
        IsOp(call, "pld.tile.put_async")) {
      return false;
    }
    const auto* entry = LookupOpEntry(call->op_);
    if (!entry) return true;
    const auto evidence = entry->GetExecutionMemoryAccessEvidence();
    if (evidence == ExecutionMemoryAccessEvidence::NoAccess) return false;
    // Buffer IR uses a different effect interface. At this point a missing or
    // incomplete functional effect must not hide a possible GM write.
    if (evidence == ExecutionMemoryAccessEvidence::Unknown || entry->GetIRStage() != OpIRStage::Functional) {
      return true;
    }
    // A functional op returning a Tensor can materialize a new GM result.
    if (AsTensorTypeLike(call->GetType())) return true;
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const auto& type = call->args_[i]->GetType();
      if (const auto tile = As<TileType>(type);
          tile && tile->memory_space_ && *tile->memory_space_ != MemorySpace::DDR) {
        continue;
      }
      if ((AsTensorTypeLike(type) && !entry->HasDeclaredArgEffect(i)) ||
          ArgEffectWrites(entry->GetArgEffect(i, call->kwargs_))) {
        return true;
      }
    }
    return false;
  }

  static void AppendLeaf(const StmtPtr& stmt, ReleaseState& state, std::vector<StmtPtr>& output) {
    auto call = LeafCall(stmt);
    if (call && IsOp(call, "pld.tile.put_async") && !IsA<DistributedTensorType>(call->args_[2]->GetType())) {
      if (state.pending == PendingWrite::kUnknown && !state.previous_whole_cache_clean) {
        output.push_back(MakeCacheInvalidAll(stmt->span_));
      }
      if (state.pending != PendingWrite::kNone) {
        output.push_back(MakeNoArgOp("system.fence", stmt->span_));
        state.pending = PendingWrite::kNone;
      }
    } else if (call && IsOp(call, "system.fence")) {
      if (state.previous_whole_cache_clean || state.pending == PendingWrite::kMte3) {
        state.pending = PendingWrite::kNone;
      }
    } else if (call && IsMte3Store(call)) {
      if (state.pending == PendingWrite::kNone) state.pending = PendingWrite::kMte3;
    } else if ((call && MayWriteGm(call)) || (!call && StmtEffect(stmt) == Effect::kWrite)) {
      state.pending = PendingWrite::kUnknown;
    }
    state.previous_whole_cache_clean =
        IsCacheInvalidAll(stmt) && !call->GetKwarg<bool>("comm_acquire", false);
    output.push_back(stmt);
  }

  StmtPtr RewriteLeaf(const StmtPtr& stmt, PendingWrite incoming = PendingWrite::kUnknown) {
    ReleaseState state{incoming};
    std::vector<StmtPtr> output;
    AppendLeaf(stmt, state, output);
    return output.size() == 1 ? stmt : SeqStmts::Flatten(std::move(output), stmt->span_);
  }

  StmtPtr RewriteBlock(const StmtPtr& body, PendingWrite incoming) {
    const auto seq = As<SeqStmts>(body);
    if (!seq) {
      if (!As<AssignStmt>(body) && !As<EvalStmt>(body)) return VisitStmt(body);
      return RewriteLeaf(body, incoming);
    }

    ReleaseState state{incoming};
    std::vector<StmtPtr> output;
    output.reserve(seq->stmts_.size());
    bool changed = false;
    for (const auto& stmt : seq->stmts_) {
      if (As<AssignStmt>(stmt) || As<EvalStmt>(stmt)) {
        const auto size = output.size();
        AppendLeaf(stmt, state, output);
        changed |= output.size() != size + 1;
      } else {
        // A structured statement may contain writes or execute zero times.
        // Start nested blocks and the continuation conservatively instead of
        // assuming that a release on one path dominates a different path.
        auto rewritten = VisitStmt(stmt);
        changed |= rewritten != stmt;
        output.push_back(std::move(rewritten));
        state = {PendingWrite::kUnknown};
      }
    }
    return changed ? SeqStmts::Flatten(std::move(output), body->span_) : body;
  }
};

}  // namespace

Pass InsertCommFence() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    auto result = MutableCopy(program);
    for (auto& [gvar, func] : result->functions_) {
      // Orchestration/HOST calls dispatch tasks, rather than publishing GM
      // data in this kernel. Only InCore variants need communication markers.
      if (!func || !func->body_ || !IsInCoreType(func->func_type_)) continue;
      InsertCommMarkers mutator(program);
      auto body = mutator.MarkTopLevel(func->body_);
      body = InsertGatherPayloadFences().Run(body);
      if (body == func->body_) continue;
      auto updated = MutableCopy(func);
      updated->body_ = body;
      func = updated;
    }
    return result;
  };
  return CreateProgramPass(pass_func, "InsertCommFence", kInsertCommFenceProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
