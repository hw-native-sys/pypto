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
 *   - after a **signal wait**: a no-arg (whole-GM) `system.cacheinvalid` marked as a
 *     communication acquire. In kernels with GET waits or A5 HBG cached GM accesses,
 *     emit a non-elidable invalidate. The latter kernels also invalidate
 *     at task entry after dependency completion and before the first scalar access. PTOAS may omit a tagged
 *     acquire when scalar GM cache maintenance is unnecessary. Batched:
 *     a *pure wait-loop* (a for/while whose body contains only waits through
 *     seq/if nesting, with memory-inert control expressions) and a run of
 *     consecutive waits each share ONE whole-GM cacheinvalid after the loop/run
 *     instead of one after every wait — nothing memory-touching happens between
 *     the waits, so after the last is equivalent to after every wait.
 *   - after a GET event completes, defer its whole-GM invalidate
 *     until the next potentially cached local payload access. Multiple waits
 *     can share it, including across intervening submissions and DMA.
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

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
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
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/async_completion.h"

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

// A PUT writes the peer's GM. Only GET completion can publish a new local
// payload. Keep the acquire if the event's producer cannot be established.
bool EventNeedsLocalAcquire(const CallPtr& call, AsyncHandleDefinitions& definitions) {
  if (!IsOp(call, "pld.system.wait_event")) return false;
  if (call->args_.empty()) return true;
  const auto producer = As<Call>(definitions.EventProducer(call->args_.front()).value);
  return !producer || As<GlobalVar>(producer->op_) || !IsOp(producer, "pld.tile.put_async");
}

bool SupportsScalarBypassLoadDtype(DataType dtype) {
  switch (dtype.Code()) {
    case DataType::kInt8Code:
    case DataType::kUInt8Code:
    case DataType::kInt16Code:
    case DataType::kUInt16Code:
    case DataType::kInt32Code:
    case DataType::kUInt32Code:
    case DataType::kInt64Code:
    case DataType::kUInt64Code:
    case DataType::kFp16Code:
    case DataType::kBf16Code:
    case DataType::kFp32Code:
    case DataType::kFp64Code:
      return true;
    default:
      return false;
  }
}

bool HasKwarg(const CallPtr& call, const char* key) {
  for (const auto& [k, _] : call->kwargs_) {
    if (k == key) return true;
  }
  return false;
}

bool IsPureTensorViewOp(const CallPtr& call) {
  if (!call || !call->op_) return false;
  return IsOp(call, "tensor.slice") || IsOp(call, "tensor.reshape") || IsOp(call, "tensor.view") ||
         IsOp(call, "tensor.reinterpret_view") || IsOp(call, "tensor.set_validshape");
}

bool IsPureGmReadOrViewOp(const CallPtr& call, const OpRegistryEntry* entry) {
  if (!call || !call->op_) return false;
  return IsOp(call, "tensor.read") || IsOp(call, "tensor.dim") || IsPureTensorViewOp(call) ||
         IsOp(call, "tile.load") || IsOp(call, "tile.gather") || IsOp(call, "tile.gather_row") ||
         IsOp(call, "tile.mgather") || IsOp(call, "system.cacheinvalid") ||
         (entry && entry->GetOpCategory() == "PrefetchOp");
}

// Identify read-only GM TensorType input parameters that are provably never
// mutated anywhere inside `func`. Scalar reads from such parameters on A5 HBG
// can safely bypass the per-core L1 D-cache via `ld_dev`, avoiding an entry
// `ENTIRE_DATA_CACHE` flush that evicts scheduler state and prefetched args.
// Maximum number of top-level (non-loop) read-only `tensor.read` sites that
// automatically lower to L1-bypassing `ld_dev` to eliminate an A5 HBG entry
// `ENTIRE_DATA_CACHE` flush. On A5 silicon, each `ld_dev` hits L2 (~88 ns) vs
// ~11.5 ns amortized for cached L1 hits on contiguous lines, so loop-nested or
// bulk scalar reads are faster with the cached path, while 1-4 top-level
// control-flow/routing reads beat an entry `ENTIRE_DATA_CACHE` flush and avoid
// evicting scheduler state and prefetched immutable kernel arguments.
constexpr size_t kMaxAutoBypassScalarReads = 4;

// Identify read-only GM TensorType input parameters that are provably never
// mutated anywhere inside `func`, and check whether converting all of `func`'s
// non-explicit `tensor.read` sites to `bypass_l1=true` (`ld_dev`) is both safe
// and profitable (eliminates the entry `ENTIRE_DATA_CACHE` flush without
// putting `ld_dev` inside loops or kernels that already need an entry flush).
class ReadOnlyScalarLoadAnalyzer : public IRVisitor {
 public:
  ReadOnlyScalarLoadAnalyzer(const FunctionPtr& func, const ProgramPtr& program) : program_(program) {
    for (size_t i = 0; i < func->params_.size(); ++i) {
      if (i < func->param_directions_.size() && func->param_directions_[i] != ParamDirection::In) {
        continue;
      }
      const auto& param = func->params_[i];
      // Strict `As<TensorType>` intentionally excludes `DistributedTensorType`
      // windows so distributed signal/wait semantics stay unchanged.
      auto tensor_type = As<TensorType>(param->GetType());
      if (!tensor_type) continue;
      candidate_roots_.insert(param.get());
      var_to_root_[param.get()] = param.get();
    }
    if (func->body_) {
      VisitStmt(func->body_);
    }
    if (!all_mutated_) {
      for (const Var* root : candidate_roots_) {
        if (mutated_roots_.count(root) == 0) {
          readonly_roots_.insert(root);
        }
      }
    }
  }

  bool IsReadOnly(const ExprPtr& expr) const {
    if (all_mutated_) return false;
    const Var* root = ResolveRoot(expr);
    return root != nullptr && readonly_roots_.count(root) != 0;
  }

  // True iff rewriting eligible top-level read-only `tensor.read` calls in
  // `func` will eliminate the entry `ENTIRE_DATA_CACHE` flush with <=
  // `kMaxAutoBypassScalarReads` non-loop bypass loads.
  bool ShouldAutoBypassFunction() const {
    if (all_mutated_ || has_other_cached_access_ || has_loop_or_nested_scope_read_) return false;
    if (candidate_reads_.empty() || candidate_reads_.size() > kMaxAutoBypassScalarReads) return false;
    for (const Call* read_call : candidate_reads_) {
      if (read_call->args_.empty() || !IsReadOnly(read_call->args_[0])) return false;
      auto tensor_type = As<TensorType>(read_call->args_[0]->GetType());
      if (!tensor_type || !SupportsScalarBypassLoadDtype(tensor_type->dtype_)) return false;
    }
    return true;
  }

 private:
  const Var* ResolveRoot(const ExprPtr& expr) const {
    if (auto var = As<Var>(expr)) {
      auto it = var_to_root_.find(var.get());
      return it == var_to_root_.end() ? nullptr : it->second;
    }
    if (auto call = As<Call>(expr); call && IsPureTensorViewOp(call) && !call->args_.empty()) {
      return ResolveRoot(call->args_[0]);
    }
    return nullptr;
  }

  void MarkAllMutated() { all_mutated_ = true; }

  void MarkExprRootMutated(const ExprPtr& expr) {
    if (const Var* root = ResolveRoot(expr)) {
      mutated_roots_.insert(root);
    }
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (auto src = As<Var>(op->value_)) {
      if (const Var* root = ResolveRoot(src)) {
        var_to_root_[op->var_.get()] = root;
      }
    } else if (auto call = As<Call>(op->value_); call && IsPureTensorViewOp(call) && !call->args_.empty()) {
      if (const Var* root = ResolveRoot(call->args_[0])) {
        var_to_root_[op->var_.get()] = root;
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    VisitExpr(loop->loop_var_);
    VisitExpr(loop->start_);
    VisitExpr(loop->stop_);
    VisitExpr(loop->step_);
    for (const auto& arg : loop->iter_args_) {
      MarkExprRootMutated(arg->initValue_);
      VisitExpr(arg);
    }
    ++loop_depth_;
    VisitControlFlowBody(loop->body_);
    --loop_depth_;
    for (const auto& ret : loop->return_vars_) VisitExpr(ret);
  }

  void VisitStmt_(const WhileStmtPtr& loop) override {
    for (const auto& arg : loop->iter_args_) {
      MarkExprRootMutated(arg->initValue_);
      VisitExpr(arg);
    }
    ++loop_depth_;
    VisitExpr(loop->condition_);
    VisitControlFlowBody(loop->body_);
    --loop_depth_;
    for (const auto& ret : loop->return_vars_) VisitExpr(ret);
  }

  void VisitStmt_(const RegScopeStmtPtr& op) override {
    ++nested_scope_depth_;
    IRVisitor::VisitStmt_(op);
    --nested_scope_depth_;
  }

  void VisitStmt_(const SimtLaunchStmtPtr& op) override {
    ++nested_scope_depth_;
    IRVisitor::VisitStmt_(op);
    --nested_scope_depth_;
  }

  void VisitExpr_(const CallPtr& call) override {
    const auto* entry = LookupOpEntry(call->op_);
    if (!entry) {
      if (!ResolveVFCall(call, program_)) {
        MarkAllMutated();
        has_other_cached_access_ = true;
      } else {
        for (const auto& arg : call->args_) MarkExprRootMutated(arg);
      }
    } else {
      const auto& category = entry->GetOpCategory();
      if (IsOp(call, "tensor.read")) {
        if (HasKwarg(call, "bypass_l1")) {
          if (!call->GetKwarg<bool>("bypass_l1", false)) {
            has_other_cached_access_ = true;
          }
        } else if (loop_depth_ > 0 || nested_scope_depth_ > 0) {
          has_loop_or_nested_scope_read_ = true;
        } else {
          candidate_reads_.push_back(call.get());
        }
      } else {
        if (!IsPureGmReadOrViewOp(call, entry)) {
          for (const auto& arg : call->args_) MarkExprRootMutated(arg);
        }
        const bool distributed = category == "DistributedOp";
        const bool soft_sync = IsOp(call, "system.syncall") && !call->args_.empty();
        if (IsOp(call, "tensor.write") ||
            (distributed && !IsOp(call, "pld.system.get_comm_ctx") &&
             !IsOp(call, "pld.system.defer_wait_event")) ||
            category == "PrefetchOp" || soft_sync) {
          has_other_cached_access_ = true;
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    MarkAllMutated();
    has_other_cached_access_ = true;
    IRVisitor::VisitExpr_(op);
  }

  const ProgramPtr& program_;
  int loop_depth_ = 0;
  int nested_scope_depth_ = 0;
  bool all_mutated_ = false;
  bool has_other_cached_access_ = false;
  bool has_loop_or_nested_scope_read_ = false;
  std::vector<const Call*> candidate_reads_;
  std::unordered_set<const Var*> candidate_roots_;
  std::unordered_map<const Var*, const Var*> var_to_root_;
  std::unordered_set<const Var*> mutated_roots_;
  std::unordered_set<const Var*> readonly_roots_;
};

// Annotate eligible top-level read-only GM `tensor.read` calls with
// `bypass_l1=true` so codegen lowers them to `ld_dev` on A5 HBG. Respects an
// explicit `bypass_l1` kwarg and leaves RegScope/SimtLaunch bodies untouched.
class MarkBypassScalarReads : public IRMutator {
 public:
  explicit MarkBypassScalarReads(const ReadOnlyScalarLoadAnalyzer& analyzer) : analyzer_(analyzer) {}

 protected:
  StmtPtr VisitStmt_(const RegScopeStmtPtr& op) override { return op; }
  StmtPtr VisitStmt_(const SimtLaunchStmtPtr& op) override { return op; }

  ExprPtr VisitExpr_(const CallPtr& call) override {
    auto visited_expr = IRMutator::VisitExpr_(call);
    auto visited = As<Call>(visited_expr);
    if (!visited || !IsOp(visited, "tensor.read") || visited->args_.empty() ||
        HasKwarg(visited, "bypass_l1")) {
      return visited_expr;
    }
    if (!analyzer_.IsReadOnly(visited->args_[0])) {
      return visited_expr;
    }
    auto tensor_type = As<TensorType>(visited->args_[0]->GetType());
    if (!tensor_type || !SupportsScalarBypassLoadDtype(tensor_type->dtype_)) {
      return visited_expr;
    }
    auto updated = MutableCopy(visited);
    updated->kwargs_.emplace_back("bypass_l1", true);
    return updated;
  }

 private:
  const ReadOnlyScalarLoadAnalyzer& analyzer_;
};

// Device scalar LD/ST use the per-core D-cache unless a read explicitly bypasses
// L1 (`bypass_l1=true`). Communication and prefetch helpers may also touch
// cached GM (e.g. descriptor fields and peer offsets). MTE tile transfers and
// register/VF arithmetic do not read GM through it.
class KernelCacheAccess : public IRVisitor {
 public:
  KernelCacheAccess(const ProgramPtr& program, AsyncHandleDefinitions& definitions,
                    bool include_bypass_reads = false)
      : program_(program), definitions_(definitions), include_bypass_reads_(include_bypass_reads) {}
  bool may_access = false;
  bool has_event_acquire = false;
  bool cached_payload = false;

  // Inspect only the current statement's operands. Nested regions execute
  // separately and their consumers are handled on their own control-flow paths.
  void InspectOperands(const StmtPtr& stmt) {
    operands_only_ = true;
    IRVisitor::VisitStmt(stmt);
  }

  void InspectOperand(const ExprPtr& expr) {
    operands_only_ = true;
    VisitExpr(expr);
  }

  void InspectYields(const ControlFlowBodyPtr& body) {
    operands_only_ = true;
    for (const auto& value : body->yield_values_) VisitExpr(value);
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    if (!operands_only_) IRVisitor::VisitControlFlowBody(body);
  }

  void VisitStmt(const StmtPtr& stmt) override {
    if (!operands_only_) IRVisitor::VisitStmt(stmt);
  }

 private:
  // A loop evaluates its initial values at entry. Later uses of a carry read
  // the current SSA value, including when it initializes a nested loop.
  void VisitExpr_(const IterArgPtr& arg) override { VisitVarLike_(arg); }

  void VisitInitialValues(const std::vector<IterArgPtr>& args) {
    for (const auto& arg : args) VisitExpr(arg->initValue_);
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    VisitInitialValues(loop->iter_args_);
    IRVisitor::VisitStmt_(loop);
  }

  void VisitStmt_(const WhileStmtPtr& loop) override {
    VisitInitialValues(loop->iter_args_);
    IRVisitor::VisitStmt_(loop);
  }

  void VisitExpr_(const CallPtr& call) override {
    const auto* entry = LookupOpEntry(call->op_);
    if (!entry) {
      const bool opaque = !ResolveVFCall(call, program_);
      may_access |= opaque;
      cached_payload |= opaque;
    } else {
      has_event_acquire |= EventNeedsLocalAcquire(call, definitions_);
      const auto& category = entry->GetOpCategory();
      const bool scalar_read =
          IsOp(call, "tensor.read") && (include_bypass_reads_ || !call->GetKwarg<bool>("bypass_l1", false));
      const bool scalar = scalar_read || IsOp(call, "tensor.write");
      // Async submissions and waits operate on private descriptors, the CQ,
      // and transport metadata. Their payload moves through DMA. Visit their
      // arguments below: an offset or peer may itself be a cached scalar load.
      const bool distributed = category == "DistributedOp";
      const bool soft_sync = IsOp(call, "system.syncall") && !call->args_.empty();
      if (operands_only_) {
        const bool transport =
            distributed &&
            (IsOp(call, "pld.tile.get_async") || IsOp(call, "pld.tile.put_async") ||
             IsOp(call, "pld.tensor.get_async") || IsOp(call, "pld.tensor.put_async") ||
             IsOp(call, "pld.tensor.get_async_event") || IsOp(call, "pld.system.wait_event") ||
             IsOp(call, "pld.system.defer_wait_event") || IsOp(call, "pld.system.make_session") ||
             IsOp(call, "pld.system.get_comm_ctx") || IsOp(call, "pld.system.rank") ||
             IsOp(call, "pld.system.nranks") || IsOp(call, "pld.system.wait"));
        cached_payload |= scalar || soft_sync || (distributed && !transport);
      }
      may_access |= scalar ||
                    (distributed && !IsOp(call, "pld.system.get_comm_ctx") &&
                     !IsOp(call, "pld.system.defer_wait_event")) ||
                    category == "PrefetchOp" || soft_sync;
    }
    IRVisitor::VisitExpr_(call);
  }
  void VisitExpr_(const SubmitPtr& op) override {
    may_access = cached_payload = true;
    IRVisitor::VisitExpr_(op);
  }
  bool operands_only_ = false;
  const ProgramPtr& program_;
  AsyncHandleDefinitions& definitions_;
  bool include_bypass_reads_ = false;
};

// Classify a call-like statement (EvalStmt / AssignStmt). A submit is treated
// conservatively as a publishing write for ordering; its launched task body is
// not analysed here (and it has no single region to cacheinvalidate). Notifies
// are intentionally *not* classified: ptoas ties the release fence to the write's
// cacheinvalid, not to the notify, so the notify needs no marker of its own.
bool IsPublishingStmt(const StmtPtr& stmt) {
  ExprPtr value;
  if (auto eval = As<EvalStmt>(stmt)) {
    value = eval->expr_;
  } else if (auto assign = As<AssignStmt>(stmt)) {
    value = assign->value_;
  }
  return As<Submit>(value) || op_predicates::IsPublishingWrite(As<Call>(value));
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
  if (!IsPublishingStmt(stmt)) return nullptr;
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

// Reuse a whole-GM invalidate, removing the elidable tag when the kernel
// requires cache maintenance.
bool AppendAcquire(std::vector<StmtPtr>& out, const std::vector<StmtPtr>& following, size_t& next,
                   const Span& span, bool require_invalidate) {
  const bool existing = next < following.size() && IsCacheInvalidAll(following[next]);
  const bool replace =
      existing && require_invalidate && LeafCall(following[next])->GetKwarg<bool>("comm_acquire");
  if (existing && !replace) {
    out.push_back(following[next]);
  } else {
    out.push_back(require_invalidate ? MakeCacheInvalidAll(span) : MakeCommAcquire(span));
  }
  if (existing) ++next;
  return !existing || replace;
}

// A completed GET can leave stale payload in the issuing core's D-cache.
// Track one pending whole-cache acquire, regardless of the number of GETs or
// destination addresses. A cached payload access consumes it. No work is due
// on task return: a later kernel owns its own entry acquire.
class GetPayloadAcquires : public IRMutator {
 public:
  GetPayloadAcquires(const ProgramPtr& program, AsyncHandleDefinitions& definitions,
                     bool include_bypass_reads = false)
      : program_(program), definitions_(definitions), include_bypass_reads_(include_bypass_reads) {}

  StmtPtr Run(const StmtPtr& body) {
    Analyze(body, false, false);
    return before_.empty() && after_.empty() ? body : VisitStmt(body);
  }

 private:
  // A missing fallthrough denotes an unconditional exit. Break and continue
  // only need to report pending acquires to their immediately enclosing loop.
  struct Flow {
    std::optional<bool> next;
    bool on_break = false;
    bool on_continue = false;
  };

  // IRMutator dispatches children directly to typed handlers. Wrap the
  // rewritten statement at that hook, including bare branch/loop bodies.
#define WRAP_ACQUIRE(Node) \
  StmtPtr VisitStmt_(const Node##Ptr& op) override { return Wrap(op, IRMutator::VisitStmt_(op)); }
  WRAP_ACQUIRE(AssignStmt)
  WRAP_ACQUIRE(EvalStmt)
  WRAP_ACQUIRE(ReturnStmt)
  WRAP_ACQUIRE(ContinueStmt)
  WRAP_ACQUIRE(IfStmt)
  WRAP_ACQUIRE(ForStmt)
  WRAP_ACQUIRE(WhileStmt)
  WRAP_ACQUIRE(SeqStmts)
  WRAP_ACQUIRE(InCoreScopeStmt)
  WRAP_ACQUIRE(ClusterScopeStmt)
  WRAP_ACQUIRE(HierarchyScopeStmt)
  WRAP_ACQUIRE(SpmdScopeStmt)
  WRAP_ACQUIRE(SplitAivScopeStmt)
  WRAP_ACQUIRE(RuntimeScopeStmt)
  WRAP_ACQUIRE(CommDomainScopeStmt)
  WRAP_ACQUIRE(GraphScopeStmt)
  WRAP_ACQUIRE(RegScopeStmt)
  WRAP_ACQUIRE(SimtLaunchStmt)
  WRAP_ACQUIRE(SimtScopeStmt)
  WRAP_ACQUIRE(InlineStmt)
#undef WRAP_ACQUIRE

  StmtPtr Wrap(const StmtPtr& stmt, const StmtPtr& body) const {
    const bool before = before_.count(stmt.get()) != 0;
    const bool after = after_.count(stmt.get()) != 0;
    if (!before && !after) return body;
    std::vector<StmtPtr> out;
    if (before) out.push_back(MakeCacheInvalidAll(stmt->span_));
    out.push_back(body);
    if (after) out.push_back(MakeCacheInvalidAll(stmt->span_));
    return SeqStmts::Flatten(std::move(out), stmt->span_);
  }

  Flow Analyze(const ControlFlowBodyPtr& body, bool pending, bool cached_loop_test) {
    auto flow = Analyze(body->stmts_, pending, cached_loop_test);
    if (!flow.next || body->yield_values_.empty()) return flow;

    // Region results are evaluated on fallthrough, after the last statement.
    KernelCacheAccess yields(program_, definitions_, include_bypass_reads_);
    yields.InspectYields(body);
    if (*flow.next && yields.cached_payload) {
      after_.insert(body->stmts_.get());
      flow.next = false;
    }
    flow.next = *flow.next || yields.has_event_acquire;
    return flow;
  }

  // Hoist only when a full first trip must consume the incoming GET. Any new
  // GET wait, explicit acquire or early exit keeps placement path-sensitive.
  enum class LoopUse { kNoRequiredRead, kConsumes, kKeepInside };

  LoopUse ClassifyLoopUse(const ControlFlowBodyPtr& body) {
    const auto use = ClassifyLoopUse(body->stmts_);
    if (use == LoopUse::kKeepInside || body->yield_values_.empty()) return use;
    KernelCacheAccess yields(program_, definitions_, include_bypass_reads_);
    yields.InspectYields(body);
    if (yields.has_event_acquire) return LoopUse::kKeepInside;
    return yields.cached_payload ? LoopUse::kConsumes : use;
  }

  LoopUse ClassifyLoopUse(const StmtPtr& stmt) {
    const auto it = loop_uses_.find(stmt.get());
    if (it != loop_uses_.end()) return it->second;
    const auto use = ClassifyLoopUseImpl(stmt);
    loop_uses_.emplace(stmt.get(), use);
    return use;
  }

  LoopUse ClassifyLoopUseImpl(const StmtPtr& stmt) {
    if (IsCacheInvalidAll(stmt) || IsA<BreakStmt>(stmt) || IsA<ContinueStmt>(stmt) || IsA<ReturnStmt>(stmt)) {
      return LoopUse::kKeepInside;
    }
    KernelCacheAccess access(program_, definitions_, include_bypass_reads_);
    access.InspectOperands(stmt);
    if (access.has_event_acquire) return LoopUse::kKeepInside;
    bool consumes = access.cached_payload || IsA<InlineStmt>(stmt);
    if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        const auto use = ClassifyLoopUse(child);
        if (use == LoopUse::kKeepInside) return use;
        consumes |= use == LoopUse::kConsumes;
      }
    } else if (auto branch = As<IfStmt>(stmt)) {
      const auto left = ClassifyLoopUse(branch->then_body_);
      const auto right = ClassifyLoopUse(branch->else_body_);
      if (left == LoopUse::kKeepInside || right == LoopUse::kKeepInside) return LoopUse::kKeepInside;
      consumes |= left == LoopUse::kConsumes && right == LoopUse::kConsumes;
    } else {
      LoopUse use = LoopUse::kNoRequiredRead;
      bool must_enter = false;
      if (auto loop = As<ForStmt>(stmt)) {
        use = ClassifyLoopUse(loop->body_);
        must_enter = transform_utils::EvalConstTripCount(loop).value_or(0) > 0;
      } else if (auto loop = As<WhileStmt>(stmt)) {
        use = ClassifyLoopUse(loop->body_);
      } else if (auto scope = As<ScopeStmt>(stmt)) {
        use = ClassifyLoopUse(scope->body_);  // A lane-predicated scope may skip the entire body.
      }
      if (use == LoopUse::kKeepInside) return use;
      consumes |= must_enter && use == LoopUse::kConsumes;
    }
    return consumes ? LoopUse::kConsumes : LoopUse::kNoRequiredRead;
  }

  Flow Analyze(const StmtPtr& stmt, bool pending, bool cached_loop_test) {
    // A loop can introduce a pending acquire on its back edge. Memoize the
    // finite input states so revisiting nested loops stays linear in IR size.
    const size_t state = (pending ? 1U : 0U) + (cached_loop_test ? 2U : 0U);
    auto& slot = memo_[stmt.get()][state];
    if (!slot) slot = AnalyzeImpl(stmt, pending, cached_loop_test);
    return *slot;
  }

  Flow AnalyzeImpl(const StmtPtr& stmt, bool pending, bool cached_loop_test) {
    if (IsCacheInvalidAll(stmt) && !LeafCall(stmt)->GetKwarg<bool>("comm_acquire")) return {false};
    if (auto seq = As<SeqStmts>(stmt)) {
      Flow flow{pending};
      for (const auto& child : seq->stmts_) {
        if (!flow.next) break;
        const auto part = Analyze(child, *flow.next, cached_loop_test);
        flow.next = part.next;
        flow.on_break |= part.on_break;
        flow.on_continue |= part.on_continue;
      }
      return flow;
    }

    KernelCacheAccess access(program_, definitions_, include_bypass_reads_);
    access.InspectOperands(stmt);
    const bool consumer = access.cached_payload || IsA<InlineStmt>(stmt);
    if (pending && consumer) {
      before_.insert(stmt.get());
      pending = false;
    }
    if (auto branch = As<IfStmt>(stmt)) {
      auto left = Analyze(branch->then_body_, pending, cached_loop_test);
      auto right = Analyze(branch->else_body_, pending, cached_loop_test);
      if (right.next) left.next = left.next.value_or(false) || *right.next;
      return {left.next, left.on_break || right.on_break, left.on_continue || right.on_continue};
    }
    if (auto loop = As<ForStmt>(stmt)) {
      // scf.for evaluates bounds and initial values before the first trip.
      if (pending && transform_utils::EvalConstTripCount(loop).value_or(0) > 0 &&
          ClassifyLoopUse(loop->body_) == LoopUse::kConsumes) {
        before_.insert(stmt.get());
        pending = false;
      }
      return AnalyzeLoop(loop->body_, pending, false);
    }
    if (auto loop = As<WhileStmt>(stmt)) {
      // Only the condition is re-evaluated on the back edge.
      KernelCacheAccess condition(program_, definitions_, include_bypass_reads_);
      condition.InspectOperand(loop->condition_);
      return AnalyzeLoop(loop->body_, pending, condition.cached_payload);
    }
    if (IsA<BreakStmt>(stmt)) return {std::nullopt, pending, false};
    if (IsA<ContinueStmt>(stmt)) {
      if (pending && cached_loop_test) before_.insert(stmt.get());
      return {std::nullopt, false, pending && !cached_loop_test};
    }
    if (IsA<ReturnStmt>(stmt)) return {std::nullopt};
    if (auto scope = As<ScopeStmt>(stmt)) {
      auto inner = Analyze(scope->body_, pending, cached_loop_test);
      // Some scoped bodies are lane-predicated. Preserve the skip path.
      if (pending) inner.next = true;
      return inner;
    }
    return {pending || access.has_event_acquire};
  }

  Flow AnalyzeLoop(const ControlFlowBodyPtr& body, bool entry, bool cached_test) {
    auto trip = Analyze(body, entry, cached_test);
    if (!entry && !cached_test && (trip.on_continue || trip.next.value_or(false))) {
      trip = Analyze(body, true, cached_test);
    }
    if (cached_test && trip.next.value_or(false)) after_.insert(body->stmts_.get());
    const bool back_edge = !cached_test && (trip.next.value_or(false) || trip.on_continue);
    return {entry || trip.on_break || back_edge};
  }

  const ProgramPtr& program_;
  AsyncHandleDefinitions& definitions_;
  bool include_bypass_reads_ = false;
  std::unordered_map<const Stmt*, std::array<std::optional<Flow>, 4>> memo_;
  std::unordered_map<const Stmt*, LoopUse> loop_uses_;
  std::unordered_set<const Stmt*> before_;
  std::unordered_set<const Stmt*> after_;
};

// Insert release markers at publishing writes and acquire markers at waits.
// Consecutive waits with memory-inert operands can share an acquire.
class InsertCommMarkers : public IRMutator {
 public:
  InsertCommMarkers(ProgramPtr program, AsyncHandleDefinitions& definitions, bool require_invalidate)
      : program_(std::move(program)), definitions_(definitions), require_invalidate_(require_invalidate) {}

  StmtPtr MarkTopLevel(const StmtPtr& body, bool entry_acquire) {
    auto marked = MarkBody(body);
    if (!entry_acquire) return marked;
    auto seq = As<SeqStmts>(marked);
    std::vector<StmtPtr> single;
    if (!seq) single.push_back(marked);
    const auto& stmts = seq ? seq->stmts_ : single;
    std::vector<StmtPtr> out;
    size_t next = 0;
    if (!AppendAcquire(out, stmts, next, body->span_, true)) return marked;
    out.insert(out.end(), stmts.begin() + static_cast<std::ptrdiff_t>(next), stmts.end());
    return SeqStmts::Flatten(std::move(out), body->span_);
  }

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
      // Keep an acquire before any GM read in the next wait's operand expressions.
      const bool next_wait = eff == Effect::kWait && i + 1 < stmts.size() &&
                             ClassifyWaitLeaf(LeafCall(stmts[i + 1])) == WaitPurity::kPureWithAcquire;
      if (!saved_pwl && (pure_wait_loop || (eff == Effect::kWait && !next_wait))) {
        size_t next = i + 1;
        changed |= AppendAcquire(out, stmts, next, child->span_, require_invalidate_);
        i = next - 1;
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
    if (!saved_pwl && (eff == Effect::kWait || pure_wait_loop)) {
      size_t next = 0;
      AppendAcquire(out, {}, next, body->span_, require_invalidate_);
    }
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
  // contains only communication waits, at least one requiring a local acquire, and whose
  // control expressions are memory-inert. No read or write can occur between
  // the waits, so a single consume-side whole-GM cacheinvalid after the loop is
  // equivalent to one after every wait — turning (P-1) whole-cache flushes into
  // 1 per barrier generation in the mesh composite.
  bool IsPureWaitLoop(const StmtPtr& stmt) {
    return (As<ForStmt>(stmt) || As<WhileStmt>(stmt)) &&
           ClassifyWaitPurity(stmt) == WaitPurity::kPureWithAcquire;
  }

  // Empty paths and PUT-only waits can participate in a wait run or loop
  // without introducing a local acquire of their own.
  enum class WaitPurity { kNotPure, kPureWithoutAcquire, kPureWithAcquire };

  // Memoized purity. Without the memo, every enclosing SeqStmts/MarkBody would
  // re-scan the whole descendant subtree of a nested pure wait-loop before the
  // mutator traversal does the same for each inner loop — O(N²) for N nested
  // loops. Each node is classified once per pass.
  WaitPurity ClassifyWaitPurity(const ControlFlowBodyPtr& body) {
    for (const auto& value : body->yield_values_) {
      if (ExprMayRead(value)) return WaitPurity::kNotPure;
    }
    return ClassifyWaitPurity(body->stmts_);
  }

  WaitPurity ClassifyWaitPurity(const StmtPtr& stmt) {
    if (!stmt) return WaitPurity::kPureWithoutAcquire;
    auto it = purity_cache_.find(stmt.get());
    if (it != purity_cache_.end()) return it->second;
    const WaitPurity result = ClassifyWaitPurityImpl(stmt);
    purity_cache_.emplace(stmt.get(), result);
    return result;
  }

  WaitPurity ClassifyWaitPurityImpl(const StmtPtr& stmt) {
    if (auto seq = As<SeqStmts>(stmt)) {
      bool any_acquire = false;
      for (const auto& s : seq->stmts_) {
        const WaitPurity c = ClassifyWaitPurity(s);
        if (c == WaitPurity::kNotPure) return WaitPurity::kNotPure;
        if (c == WaitPurity::kPureWithAcquire) any_acquire = true;
      }
      return any_acquire ? WaitPurity::kPureWithAcquire : WaitPurity::kPureWithoutAcquire;
    }
    if (auto iff = As<IfStmt>(stmt)) {
      if (ExprMayRead(iff->condition_)) return WaitPurity::kNotPure;
      const WaitPurity then_p = ClassifyWaitPurity(iff->then_body_);
      if (then_p == WaitPurity::kNotPure) return WaitPurity::kNotPure;
      // `if c: wait` with no else stays pure: on the fall-through path the body
      // performs no memory access, so the loop may wait on some iterations and
      // skip others without ever touching memory in between.
      if (!iff->HasElse()) return then_p;
      const WaitPurity else_p = ClassifyWaitPurity(iff->else_body_);
      if (else_p == WaitPurity::kNotPure) return WaitPurity::kNotPure;
      // Pure in both branches AND at least one branch contains a wait. An empty
      // else (kPureWithoutAcquire) must not disqualify an otherwise-waiting if.
      return (then_p == WaitPurity::kPureWithAcquire || else_p == WaitPurity::kPureWithAcquire)
                 ? WaitPurity::kPureWithAcquire
                 : WaitPurity::kPureWithoutAcquire;
    }
    if (auto loop = As<ForStmt>(stmt)) return ClassifyWaitLoop(loop);
    if (auto loop = As<WhileStmt>(stmt)) return ClassifyWaitLoop(loop);
    return ClassifyWaitLeaf(LeafCall(stmt));
  }

  template <typename LoopPtr>
  WaitPurity ClassifyWaitLoop(const LoopPtr& loop) {
    KernelCacheAccess header(program_, definitions_, /*include_bypass_reads=*/true);
    header.InspectOperands(loop);
    return header.may_access ? WaitPurity::kNotPure : ClassifyWaitPurity(loop->body_);
  }

  bool ExprMayRead(const ExprPtr& expr) const {
    KernelCacheAccess access(program_, definitions_, /*include_bypass_reads=*/true);
    if (expr) access.VisitExpr(expr);
    return access.may_access;
  }

  bool IsAcquireWait(const CallPtr& call) const {
    return call && !As<GlobalVar>(call->op_) && IsOp(call, "pld.system.wait");
  }

  WaitPurity ClassifyWaitLeaf(const CallPtr& call) const {
    if (!IsAcquireWait(call)) {
      return WaitPurity::kNotPure;
    }
    for (const auto& arg : call->args_) {
      if (ExprMayRead(arg)) return WaitPurity::kNotPure;
    }
    return WaitPurity::kPureWithAcquire;
  }

  Effect GetEffect(const StmtPtr& stmt) const {
    // VF declarations borrow local Tiles and cannot capture GM tensors. Their
    // memory effects are synchronized by the annotated Tile adapter in PTOAS,
    // so the opaque-call GM publication fallback would add a spurious fence.
    auto call = LeafCall(stmt);
    if (IsAcquireWait(call)) return Effect::kWait;
    if (ResolveVFCall(call, program_)) return Effect::kNone;
    return IsPublishingStmt(stmt) ? Effect::kWrite : Effect::kNone;
  }

  ProgramPtr program_;
  AsyncHandleDefinitions& definitions_;
  bool require_invalidate_;

  /// Set while visiting a pure wait-loop's body: suppresses the per-wait
  /// consume-side cacheinvalid (the loop's containing sequence emits one
  /// whole-GM cacheinvalid after the loop instead).
  bool in_pure_wait_loop_ = false;

  /// Purity memo keyed by original node pointer (see `ClassifyWaitPurity`).
  std::unordered_map<const Stmt*, WaitPurity> purity_cache_;
};

}  // namespace

Pass InsertCommFence() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    const auto* ctx = PassContext::Current();
    const auto* backend = ctx && IsHostBuildGraph(ctx->GetRuntime()) ? ctx->TryGetBackend() : nullptr;
    const auto* target = backend ? backend->GetExtension<backend::AscendTargetSpec>() : nullptr;
    const bool hbg_entry = target && target->kernel_abi.requires_hbg_entry_dcache_invalidation;
    const bool supports_bypass_l1 = target && target->kernel_abi.supports_scalar_bypass_l1_load;
    auto result = MutableCopy(program);
    for (auto& [gvar, func] : result->functions_) {
      // Orchestration/HOST calls dispatch tasks, rather than publishing GM
      // data in this kernel. Only InCore variants need communication markers.
      if (!func || !func->body_ || !IsInCoreType(func->func_type_)) continue;
      auto body = func->body_;
      if (hbg_entry && supports_bypass_l1) {
        ReadOnlyScalarLoadAnalyzer ro_analyzer(func, program);
        if (ro_analyzer.ShouldAutoBypassFunction()) {
          body = MarkBypassScalarReads(ro_analyzer).VisitStmt(body);
        }
      }
      AsyncHandleDefinitions definitions(body);
      KernelCacheAccess cache(program, definitions, /*include_bypass_reads=*/!supports_bypass_l1);
      cache.VisitStmt(body);
      const bool entry_acquire = hbg_entry && cache.may_access;
      InsertCommMarkers mutator(program, definitions, entry_acquire || cache.has_event_acquire);
      body = mutator.MarkTopLevel(body, entry_acquire);
      if (cache.has_event_acquire) {
        body =
            GetPayloadAcquires(program, definitions, /*include_bypass_reads=*/!supports_bypass_l1).Run(body);
      }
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
