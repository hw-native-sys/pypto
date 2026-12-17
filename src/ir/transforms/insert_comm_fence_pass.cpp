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
 * The pass inserts these communication markers:
 *
 *   - after each **local publishing write** (window-bound `tile.store`, cached
 *     scalar `tensor.write`, or `get` into a local destination): a region
 *     `system.cacheinvalid` followed **immediately** by a GM `system.fence`
 *     (unit shape `[1, ..., 1]` at the write indices for cached `tensor.write`
 *     with whole-GM fallback for impure indices; full-shape zero-offset base
 *     region for DMA `tile.store` / `get`; and untagged whole-GM fallback for
 *     any local publishing write whose target uses an MX layout, notably
 *     `tile.store` into `MX_A_ZZ` / `MX_B_NN` windows, since region
 *     `system.cacheinvalid` rejects MX layouts).
 *   - after each **bypass / remote publishing write** (`remote_store` / `put` /
 *     `DCACHE_BYPASS` scalar `tensor.write` to a window): only a GM
 *     `system.fence`. These transfers bypass the producer scalar data cache.
 *   - after a **signal wait**: a no-arg (whole-GM) `system.cacheinvalid` marked as a
 *     communication acquire. In kernels with GET waits, A5 HBG cached GM accesses,
 *     or mixed cached reads and `DCACHE_BYPASS` writes, emit a non-elidable
 *     invalidate. A5 HBG kernels with cached GM accesses also invalidate at task
 *     entry after dependency completion and before the first scalar access. PTOAS
 *     may omit a tagged acquire when scalar GM cache maintenance is unnecessary.
 *     Batched: a *pure wait-loop* (a for/while whose body contains only waits
 *     through seq/if nesting, with memory-inert control expressions) and a run of
 *     consecutive waits each share ONE whole-GM cacheinvalid after the loop/run
 *     instead of one after every wait — nothing memory-touching happens between
 *     the waits, so after the last is equivalent to after every wait.
 *   - after a GET event completes, defer its whole-GM invalidate
 *     until the next potentially cached local payload access. Multiple waits
 *     can share it, including across intervening submissions and DMA.
 *   - before a cross-core syncall: release pending GM writes (a fence for DMA
 *     or `DCACHE_BYPASS` scalar writes, a whole-cache clean and fence for cached
 *     scalar/opaque writes). After syncall, defer the acquire to the next cached
 *     payload access.
 *   - **notify**: nothing.
 *
 * Example sequences:
 *
 *   remote_store; notify         -> remote_store; fence; notify
 *   put; notify                  -> put; fence; notify
 *   store(win); notify           -> store(win); cacheinvalid(win); fence; notify
 *   wait; read                   -> wait; cacheinvalid(comm_acquire=True); read
 *
 * PTOAS lowers a region `system.cacheinvalid` to a single-line DCCI at the
 * partition view's starting address, so cached scalar `tensor.write` must pass
 * its actual coordinates (with unit shape `[1, ..., 1]`).
 *
 * Idempotent: a write already followed by a matching untagged cacheinvalid +
 * fence (reusing matching offsets or untagged whole-GM, never `comm_acquire`),
 * and a wait already followed by a whole-GM cacheinvalid, are left alone. Runs last in
 * the Default pipeline (after all statement-reordering passes) so the inserted ops
 * stay adjacent through codegen.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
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
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/scalar_stale_read.h"
#include "src/ir/transforms/utils/async_completion.h"

namespace pypto {
namespace ir {
namespace pass {

namespace {

// The effect a leaf statement has on the inserted markers.
enum class Effect { kWrite, kWait, kNone };

using transform_utils::GetCallFromStmt;

// A PUT writes the peer's GM. Only GET completion can publish a new local
// payload. Keep the acquire if the event's producer cannot be established.
bool EventNeedsLocalAcquire(const CallPtr& call, AsyncHandleDefinitions& definitions) {
  if (!IsOp(call, "pld.system.wait_event")) return false;
  if (call->args_.empty()) return true;
  const auto producer = As<Call>(definitions.EventProducer(call->args_.front()).value);
  return !producer || As<GlobalVar>(producer->op_) || !IsOp(producer, "pld.tile.put_async");
}

class OperandVisitor : public IRVisitor {
 public:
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

  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    for (const auto& arg : loop->iter_args_) VisitExpr(arg->initValue_);
    IRVisitor::VisitLoopStmt_(loop);
  }

 protected:
  bool operands_only_ = false;
};

// Memoize SIMT helper cached-GM summaries across the entire pass invocation so
// repeated launches of a shared helper stay O(N) total.
class SimtCacheSummary {
 public:
  explicit SimtCacheSummary(const ProgramPtr& program) : program_(program) {}

  [[nodiscard]] bool CalleeMayCacheGm(const GlobalVarPtr& callee) {
    if (!callee || !program_) {
      return true;
    }
    return FunctionMayCacheGm(callee->name_);
  }

  [[nodiscard]] bool FunctionMayCacheGm(const std::string& name) {
    if (!program_) {
      return true;
    }
    auto func = program_->GetFunction(name);
    if (!func || !func->body_) {
      return true;
    }
    return FunctionMayCacheGm(func.get());
  }

 private:
  struct LocalSummary {
    bool direct_caches_gm = false;
    std::vector<const Function*> callees;
  };

  // Scan each SIMT function body at most once for direct cached GM accesses
  // (atomics bypass L1, UB tiles are local, l1cache="uncache" bypasses L1)
  // and static callees.
  [[nodiscard]] const LocalSummary& GetLocalSummary(const Function* func) {
    auto [it, inserted] = local_.try_emplace(func);
    if (!inserted) {
      return it->second;
    }
    class BodyScanner : public OperandVisitor {
     public:
      BodyScanner(const ProgramPtr& program, LocalSummary& out) : program_(program), out_(out) {}

     private:
      void VisitStmt_(const InlineStmtPtr&) override { out_.direct_caches_gm = true; }
      void VisitExpr_(const SubmitPtr&) override { out_.direct_caches_gm = true; }
      void VisitStmt_(const SimtLaunchStmtPtr& nested) override {
        RecordCallee(nested->callee_);
        if (!out_.direct_caches_gm) {
          IRVisitor::VisitStmt_(nested);
        }
      }
      void VisitExpr_(const CallPtr& call) override {
        const auto* entry = LookupOpEntry(call->op_);
        if (!entry) {
          if (auto gv = As<GlobalVar>(call->op_)) {
            if (!ResolveVFCall(call, program_)) {
              RecordCallee(gv);
            }
          } else {
            out_.direct_caches_gm = true;
          }
        } else if (IsOp(call, "tensor.read") || IsOp(call, "tensor.write")) {
          out_.direct_caches_gm = true;
        } else if (IsOp(call, "simt.load") || IsOp(call, "simt.store")) {
          if (!call->args_.empty() && AsTensorTypeLike(call->args_[0]->GetType()) &&
              call->GetKwarg<std::string>("l1cache", "") != "uncache") {
            out_.direct_caches_gm = true;
          }
        }
        if (!out_.direct_caches_gm) {
          IRVisitor::VisitExpr_(call);
        }
      }
      void RecordCallee(const GlobalVarPtr& callee) {
        if (!callee || !program_) {
          out_.direct_caches_gm = true;
          return;
        }
        auto target = program_->GetFunction(callee->name_);
        if (!target || !target->body_) {
          out_.direct_caches_gm = true;
          return;
        }
        out_.callees.push_back(target.get());
      }
      const ProgramPtr& program_;
      LocalSummary& out_;
    };
    BodyScanner scanner(program_, it->second);
    scanner.VisitStmt(func->body_);
    return it->second;
  }

  // Tarjan SCC on the lazily populated SIMT call graph: O(V + E) total and
  // exact even across mutually recursive SIMT helpers.
  [[nodiscard]] bool FunctionMayCacheGm(const Function* root) {
    if (auto it = resolved_.find(root); it != resolved_.end()) {
      return it->second;
    }
    struct TarjanState {
      size_t next_index = 0;
      std::unordered_map<const Function*, size_t> index;
      std::unordered_map<const Function*, size_t> lowlink;
      std::unordered_set<const Function*> on_stack;
      std::vector<const Function*> stack;
    } state;

    auto strong_connect = [&](auto&& self, const Function* func) -> void {
      state.index[func] = state.lowlink[func] = state.next_index++;
      state.stack.push_back(func);
      state.on_stack.insert(func);

      const auto& local = GetLocalSummary(func);
      if (!local.direct_caches_gm) {
        for (const Function* callee : local.callees) {
          if (resolved_.find(callee) != resolved_.end()) {
            continue;
          }
          if (state.index.find(callee) == state.index.end()) {
            self(self, callee);
            state.lowlink[func] = std::min(state.lowlink[func], state.lowlink[callee]);
          } else if (state.on_stack.count(callee) > 0) {
            state.lowlink[func] = std::min(state.lowlink[func], state.index[callee]);
          }
        }
      }

      if (state.lowlink[func] == state.index[func]) {
        std::vector<const Function*> component;
        while (true) {
          const Function* member = state.stack.back();
          state.stack.pop_back();
          state.on_stack.erase(member);
          component.push_back(member);
          if (member == func) {
            break;
          }
        }
        bool caches_gm = false;
        for (const Function* member : component) {
          const auto& member_local = GetLocalSummary(member);
          if (member_local.direct_caches_gm) {
            caches_gm = true;
            break;
          }
          for (const Function* callee : member_local.callees) {
            if (auto it = resolved_.find(callee); it != resolved_.end() && it->second) {
              caches_gm = true;
              break;
            }
          }
          if (caches_gm) {
            break;
          }
        }
        for (const Function* member : component) {
          resolved_[member] = caches_gm;
        }
      }
    };

    strong_connect(strong_connect, root);
    return resolved_.at(root);
  }

  const ProgramPtr& program_;
  std::unordered_map<const Function*, LocalSummary> local_;
  std::unordered_map<const Function*, bool> resolved_;
};

// Ordinary device scalar LD/ST use the per-core D-cache (`DCACHE_BYPASS`
// scalar accesses bypass it directly to GM). Communication and prefetch
// helpers may also touch cached GM (e.g. descriptor fields and peer offsets).
// MTE tile transfers and register/VF arithmetic do not read GM through it.
class KernelCacheAccess : public OperandVisitor {
 public:
  KernelCacheAccess(const ProgramPtr& program, AsyncHandleDefinitions& definitions,
                    SimtCacheSummary& simt_summary)
      : program_(program), definitions_(definitions), simt_summary_(simt_summary) {}
  bool may_access = false;
  bool may_access_bypass = false;
  bool has_gather_put = false;
  bool has_event_acquire = false;
  bool has_syncall = false;
  bool has_other_syncall = false;
  bool needs_cached_payload = false;
  bool cached_payload = false;
  bool has_cached_read = false;
  bool has_cached_write = false;
  bool has_bypass_read = false;
  bool has_bypass_write = false;

  [[nodiscard]] bool StartsPayloadAcquire() const { return has_event_acquire || has_syncall; }

 private:
  void VisitStmt_(const InlineStmtPtr&) override {
    may_access = cached_payload = needs_cached_payload = true;
  }

  void VisitStmt_(const SimtLaunchStmtPtr& launch) override {
    if (simt_summary_.CalleeMayCacheGm(launch->callee_)) {
      may_access = cached_payload = needs_cached_payload = true;
    }
    IRVisitor::VisitStmt_(launch);
  }

  void VisitExpr_(const CallPtr& call) override {
    const auto* entry = LookupOpEntry(call->op_);
    if (!entry) {
      const bool opaque = !ResolveVFCall(call, program_);
      may_access |= opaque;
      cached_payload |= opaque;
      needs_cached_payload |= opaque;
    } else {
      has_gather_put |= IsOp(call, "pld.tile.put_async");
      has_event_acquire |= EventNeedsLocalAcquire(call, definitions_);
      const auto& category = entry->GetOpCategory();
      const bool is_read = IsOp(call, "tensor.read");
      const bool is_write = IsOp(call, "tensor.write");
      const bool scalar = is_read || is_write;
      const bool bypass_read = is_read && op_predicates::IsDCacheBypassRead(call);
      const bool bypass_write = is_write && op_predicates::IsDCacheBypassWrite(call);
      const bool bypass_scalar = bypass_read || bypass_write;
      const bool cached_scalar = scalar && !bypass_scalar;
      if (scalar && !operands_only_) {
        has_cached_read |= is_read && !bypass_read;
        has_cached_write |= is_write && !bypass_write;
        has_bypass_read |= bypass_read;
        has_bypass_write |= bypass_write;
      }
      // Async submissions and waits operate on private descriptors, the CQ,
      // and transport metadata. Their payload moves through DMA. Visit their
      // arguments below: an offset or peer may itself be a cached scalar load.
      const bool distributed = category == "DistributedOp";
      // Soft syncall uses atomicAdd on A5. A2/A3 polls with ld_dev and
      // maintains the counter's own cache line. Only operands can read payload.
      if (IsOp(call, "system.syncall")) {
        has_syncall = true;
        const bool hard_aiv = call->GetKwarg<std::string>("mode", "hard") == "hard" &&
                              call->GetKwarg<std::string>("core_type", "mix") == "aiv_only";
        has_other_syncall |= !hard_aiv;
      }
      // These distributed ops only read immutable window/signal contexts or
      // manage their own signal cache line; all payload moves through DMA.
      const bool dma_or_signal = IsOp(call, "pld.tile.put") || IsOp(call, "pld.tensor.put") ||
                                 IsOp(call, "pld.tile.remote_load") || IsOp(call, "pld.tile.remote_store") ||
                                 IsOp(call, "pld.system.notify") || IsOp(call, "pld.system.wait") ||
                                 IsOp(call, "pld.system.rank") || IsOp(call, "pld.system.nranks") ||
                                 IsOp(call, "pld.system.get_comm_ctx");
      needs_cached_payload |=
          (scalar && !op_predicates::IsDCacheBypassRead(call) && !op_predicates::IsDCacheBypassWrite(call)) ||
          (distributed && !dma_or_signal) || category == "PrefetchOp";
      if (operands_only_) {
        const bool transport =
            distributed &&
            (IsOp(call, "pld.tile.get_async") || IsOp(call, "pld.tile.put_async") ||
             IsOp(call, "pld.tensor.get_async") || IsOp(call, "pld.tensor.put_async") ||
             IsOp(call, "pld.tensor.get_async_event") || IsOp(call, "pld.system.wait_event") ||
             IsOp(call, "pld.system.defer_wait_event") || IsOp(call, "pld.system.make_session") ||
             IsOp(call, "pld.system.get_comm_ctx") || IsOp(call, "pld.system.rank") ||
             IsOp(call, "pld.system.nranks") || IsOp(call, "pld.system.wait"));
        cached_payload |= cached_scalar || (distributed && !transport);
      }
      may_access_bypass |= bypass_scalar;
      may_access |= cached_scalar ||
                    (distributed && !IsOp(call, "pld.system.get_comm_ctx") &&
                     !IsOp(call, "pld.system.defer_wait_event")) ||
                    category == "PrefetchOp";
    }
    IRVisitor::VisitExpr_(call);
  }
  void VisitExpr_(const SubmitPtr& op) override {
    may_access = cached_payload = needs_cached_payload = true;
    IRVisitor::VisitExpr_(op);
  }
  const ProgramPtr& program_;
  AsyncHandleDefinitions& definitions_;
  SimtCacheSummary& simt_summary_;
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

// The local destination tensor of a publishing write that requires cache
// maintenance before `system.fence`: a local-window `tile.store`, a cached
// scalar `tensor.write`, or a peer-read into a local destination (`get`).
// Remote writes (`remote_store` / `put`) and `DCACHE_BYPASS` scalar window
// writes bypass the issuing core's scalar D-cache directly to GM, so they
// return null here and take the fence-only path (`IsFenceOnlyPublishWrite`).
ExprPtr PublishingWriteTarget(const CallPtr& call) {
  if (!call || !call->op_) return nullptr;
  if (IsOp(call, "pld.tile.get") || IsOp(call, "pld.tensor.get")) {
    return call->args_.empty() ? nullptr : call->args_[0];  // (dst, ...) — local destination
  }
  if (IsOp(call, "tile.store")) {
    return call->args_.size() > 2 ? call->args_[2] : nullptr;  // (tile, indices, dst)
  }
  if (IsOp(call, "tensor.write") && !op_predicates::IsDCacheBypassWrite(call)) {
    return call->args_.empty() ? nullptr : call->args_[0];  // (dst, indices, value)
  }
  return nullptr;  // remote_store / put / DCACHE_BYPASS tensor.write -> see IsFenceOnlyPublishWrite
}

// Publishing writes that bypass the issuing core's scalar D-cache directly to GM
// (remote transfers and `DCACHE_BYPASS` scalar window writes) need only a GM fence.
bool IsFenceOnlyPublishWrite(const CallPtr& call) {
  if (!call || !call->op_) return false;
  return IsOp(call, "pld.tile.remote_store") || IsOp(call, "pld.tile.put") || IsOp(call, "pld.tensor.put") ||
         (op_predicates::IsPublishingWrite(call) && op_predicates::IsDCacheBypassWrite(call));
}

// A target tensor usable for cacheinvalid: a `Var`-like with a `TensorType`.
VarPtr AsInvalidatableTarget(const ExprPtr& target) {
  if (!target) return nullptr;
  auto var = AsVarLike(target);
  if (!var || !AsTensorTypeLike(var->GetType())) return nullptr;
  return var;
}

// Pure scalar coordinate check: ensures an index expression can be safely
// reused in an emitted `system.cacheinvalid` and compared structurally for
// idempotency without re-evaluating GM loads or side-effecting calls.
class PureCoordinateChecker : public IRVisitor {
 public:
  static bool IsPure(const ExprPtr& expr) {
    if (!expr) return false;
    PureCoordinateChecker checker;
    checker.VisitExpr(expr);
    return checker.pure_;
  }

  static bool AllPure(const std::vector<ExprPtr>& exprs) {
    PureCoordinateChecker checker;
    for (const auto& expr : exprs) {
      if (!expr) return false;
      checker.VisitExpr(expr);
      if (!checker.pure_) return false;
    }
    return true;
  }

  void VisitExpr(const ExprPtr& expr) override {
    if (!pure_ || !expr || !visited_.insert(expr.get()).second) return;
    IRVisitor::VisitExpr(expr);
  }

 protected:
  // SSA Vars and IterArgs are already bound; reusing them never re-evaluates
  // defining expressions or loop initializers (preventing O(2^D) walks).
  void VisitExpr_(const VarPtr&) override {}
  void VisitExpr_(const IterArgPtr&) override {}
  void VisitExpr_(const SubmitPtr&) override { pure_ = false; }

  void VisitExpr_(const CallPtr& op) override {
    if (!op || !op->op_ || As<GlobalVar>(op->op_) || !op->kwargs_.empty() || !op->attrs_.empty() ||
        !IsA<ScalarType>(op->GetType())) {
      pure_ = false;
      return;
    }
    // Only allowlist referentially transparent, side-effect-free scalar queries.
    // Do NOT admit ExecutionMemoryAccessEvidence::NoAccess broadly: SIMT warp
    // collectives (vote/shuffle/redux) are NoAccess yet cannot be safely duplicated.
    const bool pure_call = IsOp(op, "tensor.get_block_idx") || IsOp(op, "tensor.get_block_num") ||
                           IsOp(op, "tensor.get_subblock_idx") || IsOp(op, "tile.get_block_idx") ||
                           IsOp(op, "tile.get_block_num") || IsOp(op, "tile.get_subblock_idx") ||
                           IsOp(op, "tensor.dim") || IsOp(op, "pld.system.rank") ||
                           IsOp(op, "pld.system.nranks");
    if (!pure_call) {
      pure_ = false;
      return;
    }
    IRVisitor::VisitExpr_(op);
  }

 private:
  bool pure_ = true;
  std::unordered_set<const Expr*> visited_;
};

struct LocalRelease {
  ExprPtr target;
  ExprPtr target_alias;         // Direct write-result alias when `stmt` is an AssignStmt.
  MakeTuplePtr scalar_indices;  // Exact written coordinates for `tensor.write` (unit region).
  bool whole_gm_fallback = false;
};

bool SupportsRegionCacheInvalid(const TensorTypePtr& tensor_type) {
  return tensor_type && (!tensor_type->tensor_view_ || !IsMxTensorLayout(tensor_type->tensor_view_->layout));
}

// Describe the local cache maintenance required after a publishing write, or
// nullopt if `stmt` is not a local publishing write with an invalidatable target.
std::optional<LocalRelease> GetLocalRelease(const StmtPtr& stmt) {
  if (!IsPublishingStmt(stmt)) return std::nullopt;
  auto call = GetCallFromStmt(stmt);
  auto target = PublishingWriteTarget(call);
  auto var = AsInvalidatableTarget(target);
  if (!var) return std::nullopt;

  LocalRelease release;
  release.target = target;
  if (auto assign = As<AssignStmt>(stmt); assign && assign->var_) {
    if (auto aliased = ResultAliasedArgIndex(call);
        aliased && *aliased < call->args_.size() && call->args_[*aliased].get() == target.get()) {
      release.target_alias = assign->var_;
    }
  }

  auto tensor_type = AsTensorTypeLike(var->GetType());
  if (!SupportsRegionCacheInvalid(tensor_type)) {
    release.whole_gm_fallback = true;
    return release;
  }

  if (IsOp(call, "tensor.write")) {
    // PTOAS lowers region `system.cacheinvalid` to a single-line DCCI at the
    // partition's starting address, regardless of shape. Scalar stores write an
    // element at `indices`, so we must address that element's cache line rather
    // than the tensor's all-zero base. Fall back to whole-GM maintenance if the
    // coordinates cannot be safely reused without duplicating side effects.
    auto indices = call->args_.size() > 1 ? As<MakeTuple>(call->args_[1]) : nullptr;
    if (indices && indices->elements_.size() == tensor_type->shape_.size() &&
        PureCoordinateChecker::AllPure(indices->elements_)) {
      release.scalar_indices = indices;
    } else {
      release.whole_gm_fallback = true;
    }
  }
  return release;
}

bool IsLeafOp(const StmtPtr& stmt, const char* op_name) {
  auto call = GetCallFromStmt(stmt);
  return call && !As<GlobalVar>(call->op_) && IsOp(call, op_name);
}

// True if `stmt` is a whole-GM `system.cacheinvalid` (the no-argument form).
bool IsCacheInvalidAll(const StmtPtr& stmt) {
  auto call = GetCallFromStmt(stmt);
  return call && !As<GlobalVar>(call->op_) && IsOp(call, "system.cacheinvalid") && call->args_.empty();
}

// True if `stmt` is a non-elidable whole-GM `system.cacheinvalid()` (no `comm_acquire=True`).
bool IsUntaggedCacheInvalidAll(const StmtPtr& stmt) {
  auto call = GetCallFromStmt(stmt);
  return IsCacheInvalidAll(stmt) && call && !call->GetKwarg<bool>("comm_acquire", false);
}

bool MatchesReleaseTarget(const ExprPtr& candidate, const LocalRelease& release) {
  auto have = AsVarLike(candidate);
  if (!have) return false;
  if (auto want = AsVarLike(release.target); want && have.get() == want.get()) {
    return true;
  }
  if (auto alias = AsVarLike(release.target_alias); alias && have.get() == alias.get()) {
    return true;
  }
  return false;
}

bool IsAllZeroOffsets(const std::vector<ExprPtr>& offsets, size_t rank) {
  if (offsets.size() != rank) return false;
  return std::all_of(offsets.begin(), offsets.end(), [](const ExprPtr& expr) {
    auto c = As<ConstInt>(expr);
    return c && c->value_ == 0;
  });
}

// True if `stmt` already supplies the cache maintenance required by `release`.
// Any untagged whole-GM `system.cacheinvalid()` satisfies every local release;
// a tagged `comm_acquire=True` marker is elidable by PTOAS and cannot. For a
// region `system.cacheinvalid(target, shapes, offsets)`, PTOAS lowers it to a
// single-line DCCI at `offsets`, so `offsets` must match the release address
// (regardless of `shapes`).
bool MatchesLocalReleaseMarker(const StmtPtr& stmt, const LocalRelease& release) {
  if (IsUntaggedCacheInvalidAll(stmt)) return true;
  if (release.whole_gm_fallback) return false;
  auto call = GetCallFromStmt(stmt);
  if (!call || As<GlobalVar>(call->op_) || !IsOp(call, "system.cacheinvalid") || call->args_.size() != 3 ||
      call->GetKwarg<bool>("comm_acquire", false)) {
    return false;
  }
  if (!MatchesReleaseTarget(call->args_[0], release)) return false;
  auto have_offsets = As<MakeTuple>(call->args_[2]);
  if (!have_offsets) return false;
  if (release.scalar_indices) {
    return PureCoordinateChecker::AllPure(have_offsets->elements_) &&
           AreExprVectorsEqual(have_offsets->elements_, release.scalar_indices->elements_);
  }
  auto var = AsInvalidatableTarget(release.target);
  auto tensor_type = var ? AsTensorTypeLike(var->GetType()) : nullptr;
  return tensor_type && IsAllZeroOffsets(have_offsets->elements_, tensor_type->shape_.size());
}

StmtPtr MakeNoArgOp(const char* op_name, const Span& span) {
  return std::make_shared<EvalStmt>(OpRegistry::GetInstance().Create(op_name, /*args=*/{}, span), span);
}

// Whole-GM cacheinvalid: the no-argument form of `system.cacheinvalid`.
StmtPtr MakeCacheInvalidAll(const Span& span) { return MakeNoArgOp("system.cacheinvalid", span); }

// Emit the `system.cacheinvalid` marker required by `release`:
// - Cached/window scalar writes emit a unit-shaped `[1, ..., 1]` region at the
//   written element's exact coordinates (so `single_cache_line` cleans the line
//   actually dirtied by the store without exceeding tensor bounds).
// - DMA/GET window writes keep the base-address region (full shape, zero offsets).
// - Unaddressable/impure-index writes fall back to untagged whole-GM maintenance.
StmtPtr MakeCacheInvalid(const LocalRelease& release, const Span& span) {
  if (release.whole_gm_fallback) return MakeCacheInvalidAll(span);
  auto var = AsInvalidatableTarget(release.target);
  INTERNAL_CHECK_SPAN(var, span)
      << "Internal error: cacheinvalid target must be a tensor Var (checked before insert)";
  auto tensor_type = AsTensorTypeLike(var->GetType());
  const size_t rank = tensor_type->shape_.size();
  MakeTuplePtr shapes_tuple;
  MakeTuplePtr offsets_tuple;
  if (release.scalar_indices) {
    std::vector<ExprPtr> unit_shape;
    unit_shape.reserve(rank);
    for (size_t i = 0; i < rank; ++i) {
      unit_shape.push_back(std::make_shared<ConstInt>(1, DataType::INDEX, span));
    }
    shapes_tuple = std::make_shared<MakeTuple>(std::move(unit_shape), span);
    offsets_tuple = std::make_shared<MakeTuple>(release.scalar_indices->elements_, span);
  } else {
    std::vector<ExprPtr> zero_offsets;
    zero_offsets.reserve(rank);
    for (size_t i = 0; i < rank; ++i) {
      zero_offsets.push_back(std::make_shared<ConstInt>(0, DataType::INDEX, span));
    }
    shapes_tuple = std::make_shared<MakeTuple>(tensor_type->shape_, span);
    offsets_tuple = std::make_shared<MakeTuple>(std::move(zero_offsets), span);
  }
  auto call = OpRegistry::GetInstance().Create("system.cacheinvalid",
                                               {release.target, shapes_tuple, offsets_tuple}, span);
  return std::make_shared<EvalStmt>(call, span);
}

StmtPtr MakeCommAcquire(const Span& span) {
  auto call = OpRegistry::GetInstance().Create("system.cacheinvalid", {}, {{"comm_acquire", true}}, span);
  return std::make_shared<EvalStmt>(call, span);
}

// Preserve the binding, span and comments when replacing the call in a leaf.
StmtPtr WithLeafCall(const StmtPtr& stmt, CallPtr call) {
  if (auto assign = As<AssignStmt>(stmt)) {
    auto updated = MutableCopy(assign);
    updated->value_ = std::move(call);
    return updated;
  }
  auto updated = MutableCopy(As<EvalStmt>(stmt));
  updated->expr_ = std::move(call);
  return updated;
}

StmtPtr UntagAcquire(const StmtPtr& stmt) {
  const auto call = GetCallFromStmt(stmt);
  if (!call->GetKwarg<bool>("comm_acquire")) return stmt;
  auto required = MutableCopy(call);
  auto& kwargs = required->kwargs_;
  kwargs.erase(
      std::remove_if(kwargs.begin(), kwargs.end(), [](const auto& kw) { return kw.first == "comm_acquire"; }),
      kwargs.end());
  return WithLeafCall(stmt, std::move(required));
}

// Reuse a whole-GM invalidate, removing the elidable tag when the kernel
// requires cache maintenance.
bool AppendAcquire(std::vector<StmtPtr>& out, const std::vector<StmtPtr>& following, size_t& next,
                   const Span& span, bool require_invalidate) {
  if (next < following.size() && IsCacheInvalidAll(following[next])) {
    const auto& stmt = following[next++];
    out.push_back(require_invalidate ? UntagAcquire(stmt) : stmt);
    return out.back() != stmt;
  }
  out.push_back(require_invalidate ? MakeCacheInvalidAll(span) : MakeCommAcquire(span));
  return true;
}

// Base mutator for passes that only rewrite statements (never expressions,
// loop headers, or types). Skipping expression and IterArg traversal keeps
// every rewrite strictly O(N) even across deeply nested scalar-carried loops.
class StmtOnlyMutator : public IRMutator {
 protected:
  using IRMutator::VisitExpr_;
  using IRMutator::VisitStmt_;
  ExprPtr VisitExpr(const ExprPtr& expr) override { return expr; }
  ExprPtr VisitExpr_(const IterArgPtr& op) override { return op; }
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override { return op; }
  StmtPtr VisitStmt_(const EvalStmtPtr& op) override { return op; }
  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override { return op; }
  StmtPtr VisitStmt_(const SimtLaunchStmtPtr& op) override { return op; }
  StmtPtr VisitStmt_(const InlineStmtPtr& op) override { return op; }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto then_body = VisitControlFlowBody(op->then_body_);
    auto else_body = op->else_body_ ? VisitControlFlowBody(op->else_body_) : op->else_body_;
    if (then_body == op->then_body_ && else_body == op->else_body_) {
      return op;
    }
    auto result = MutableCopy(op);
    result->then_body_ = std::move(then_body);
    result->else_body_ = std::move(else_body);
    return result;
  }

  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    auto body = VisitControlFlowBody(op->body_);
    return body == op->body_ ? op : op->WithBody(std::move(body));
  }

  ControlFlowBodyPtr VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    if (!body) {
      return body;
    }
    auto stmts = EnsureFlatSeqStmts(VisitStmt(body->stmts_), body->stmts_);
    return stmts == body->stmts_ ? body : body->WithStmts(stmts);
  }
};

// A completed GET or cross-core barrier can leave stale payload in the local D-cache.
// Coalesce pending whole-cache acquires across barriers and GET destinations. A cached payload access
// consumes it. No work is due on task return: a later kernel owns its own entry acquire.
class InsertPayloadAcquires : public StmtOnlyMutator {
 public:
  InsertPayloadAcquires(const ProgramPtr& program, AsyncHandleDefinitions& definitions,
                        SimtCacheSummary& simt_summary)
      : program_(program), definitions_(definitions), simt_summary_(simt_summary) {}

  StmtPtr Run(const StmtPtr& body) {
    Analyze(body, false, false);
    if (!candidate_untags_.empty()) {
      MayReachConsumer(body, false, false, false);
    }
    return before_.empty() && after_.empty() && untag_.empty() ? body : VisitStmt(body);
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
  StmtPtr VisitStmt_(const Node##Ptr& op) override { return Wrap(op, StmtOnlyMutator::VisitStmt_(op)); }
  WRAP_ACQUIRE(AssignStmt)
  WRAP_ACQUIRE(EvalStmt)
  WRAP_ACQUIRE(ReturnStmt)
  WRAP_ACQUIRE(ContinueStmt)
  WRAP_ACQUIRE(IfStmt)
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

  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    return Wrap(op, StmtOnlyMutator::VisitLoopStmt_(op));
  }

  StmtPtr Wrap(const StmtPtr& stmt, const StmtPtr& body) const {
    const bool before = before_.count(stmt.get()) != 0;
    const bool after = after_.count(stmt.get()) != 0;
    const bool untag = untag_.count(stmt.get()) != 0;
    if (!before && !after && !untag) {
      return body;
    }
    StmtPtr current = untag ? UntagAcquire(body) : body;
    if (!before && !after) {
      return current;
    }
    std::vector<StmtPtr> out;
    if (before) {
      out.push_back(MakeCacheInvalidAll(stmt->span_));
    }
    out.push_back(std::move(current));
    if (after) {
      out.push_back(MakeCacheInvalidAll(stmt->span_));
    }
    return SeqStmts::Flatten(std::move(out), stmt->span_);
  }

  Flow Analyze(const ControlFlowBodyPtr& body, bool pending, bool cached_loop_test) {
    auto flow = Analyze(body->stmts_, pending, cached_loop_test);
    if (!flow.next || body->yield_values_.empty()) return flow;

    // Region results are evaluated on fallthrough, after the last statement.
    KernelCacheAccess yields(program_, definitions_, simt_summary_);
    yields.InspectYields(body);
    if (*flow.next && yields.cached_payload) {
      after_.insert(body->stmts_.get());
      flow.next = false;
    }
    flow.next = *flow.next || yields.StartsPayloadAcquire();
    return flow;
  }

  // Hoist only when a full first trip must consume the incoming acquire.
  // Another barrier, GET wait, explicit invalidate or early exit keeps it inside.
  enum class LoopUse { kNoRequiredRead, kConsumes, kKeepInside };

  LoopUse ClassifyLoopUse(const ControlFlowBodyPtr& body) {
    const auto use = ClassifyLoopUse(body->stmts_);
    if (use == LoopUse::kKeepInside || body->yield_values_.empty()) return use;
    KernelCacheAccess yields(program_, definitions_, simt_summary_);
    yields.InspectYields(body);
    if (yields.StartsPayloadAcquire()) return LoopUse::kKeepInside;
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
    KernelCacheAccess access(program_, definitions_, simt_summary_);
    access.InspectOperands(stmt);
    if (access.StartsPayloadAcquire()) return LoopUse::kKeepInside;
    bool consumes = access.cached_payload;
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
      if (auto loop = As<LoopStmt>(stmt)) {
        use = ClassifyLoopUse(loop->body_);
        if (auto for_stmt = As<ForStmt>(loop)) {
          must_enter = transform_utils::EvalConstTripCount(for_stmt).value_or(0) > 0;
        }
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
    if (IsCacheInvalidAll(stmt)) {
      if (GetCallFromStmt(stmt)->GetKwarg<bool>("comm_acquire") && pending) {
        candidate_untags_.insert(stmt.get());
      }
      return {false};
    }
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

    KernelCacheAccess access(program_, definitions_, simt_summary_);
    access.InspectOperands(stmt);
    const bool consumer = access.cached_payload;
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
      const auto trips = transform_utils::EvalConstTripCount(loop);
      if (pending && trips.value_or(0) > 0 && ClassifyLoopUse(loop->body_) == LoopUse::kConsumes) {
        before_.insert(stmt.get());
        pending = false;
      }
      return AnalyzeLoop(loop->body_, pending, false, trips);
    }
    if (auto loop = As<WhileStmt>(stmt)) {
      // Only the condition is re-evaluated on the back edge.
      KernelCacheAccess condition(program_, definitions_, simt_summary_);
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
      inner.next = pending || inner.next.value_or(false);
      return inner;
    }
    return {pending || access.StartsPayloadAcquire()};
  }

  Flow AnalyzeLoop(const ControlFlowBodyPtr& body, bool entry, bool cached_test,
                   std::optional<int64_t> trips = std::nullopt) {
    if (trips == 0) {
      if (entry) {
        Analyze(body, entry, cached_test);
      }
      return {entry};
    }
    auto trip = Analyze(body, entry, cached_test);
    if (trips != 1 && !entry && !cached_test && (trip.on_continue || trip.next.value_or(false))) {
      trip = Analyze(body, true, cached_test);
    }
    if (cached_test && trip.next.value_or(false)) after_.insert(body->stmts_.get());
    const bool back_edge = !cached_test && (trip.next.value_or(false) || trip.on_continue);
    return {(trips.value_or(0) == 0 && entry) || trip.on_break || back_edge};
  }

  // Backward reachability for candidate comm_acquire=True markers: only untag
  // a marker when a cached payload consumer is reachable from it before any
  // intervening whole-GM invalidate, inserted acquire, barrier, or kernel exit.
  bool MayReachConsumer(const ControlFlowBodyPtr& body, bool live_after, bool live_break,
                        bool live_continue) {
    bool live = live_after;
    if (!body->yield_values_.empty()) {
      KernelCacheAccess yields(program_, definitions_, simt_summary_);
      yields.InspectYields(body);
      if (yields.StartsPayloadAcquire()) {
        live = false;
      }
      if (after_.count(body->stmts_.get()) != 0) {
        live = false;
      } else if (yields.cached_payload) {
        live = true;
      }
    }
    return MayReachConsumer(body->stmts_, live, live_break, live_continue);
  }

  bool MayReachConsumer(const StmtPtr& stmt, bool live_after, bool live_break, bool live_continue) {
    const size_t state = (live_after ? 1U : 0U) | (live_break ? 2U : 0U) | (live_continue ? 4U : 0U);
    auto& slot = backward_memo_[stmt.get()][state];
    if (!slot) {
      slot = MayReachConsumerImpl(stmt, live_after, live_break, live_continue);
    }
    return *slot;
  }

  bool MayReachConsumerImpl(const StmtPtr& stmt, bool live_after, bool live_break, bool live_continue) {
    if (IsCacheInvalidAll(stmt)) {
      const bool is_comm_acquire = GetCallFromStmt(stmt)->GetKwarg<bool>("comm_acquire");
      if (candidate_untags_.count(stmt.get()) != 0 && live_after) {
        untag_.insert(stmt.get());
        return false;
      }
      return is_comm_acquire ? live_after : false;
    }
    if (auto seq = As<SeqStmts>(stmt)) {
      bool live = live_after;
      for (auto it = seq->stmts_.rbegin(); it != seq->stmts_.rend(); ++it) {
        live = MayReachConsumer(*it, live, live_break, live_continue);
      }
      return live;
    }
    if (IsA<BreakStmt>(stmt)) {
      return live_break;
    }
    if (IsA<ContinueStmt>(stmt)) {
      return before_.count(stmt.get()) != 0 ? false : live_continue;
    }
    if (IsA<ReturnStmt>(stmt)) {
      if (before_.count(stmt.get()) != 0) {
        return false;
      }
      KernelCacheAccess access(program_, definitions_, simt_summary_);
      access.InspectOperands(stmt);
      return access.cached_payload;
    }

    bool live = live_after;
    if (auto branch = As<IfStmt>(stmt)) {
      const bool left = MayReachConsumer(branch->then_body_, live_after, live_break, live_continue);
      const bool right = MayReachConsumer(branch->else_body_, live_after, live_break, live_continue);
      live = left || right;
    } else if (auto loop = As<ForStmt>(stmt)) {
      const auto trips = transform_utils::EvalConstTripCount(loop);
      if (trips == 0) {
        live = live_after;
      } else {
        bool body_live = MayReachConsumer(loop->body_, live_after, live_after, live_after);
        if (trips != 1 && body_live) {
          body_live = MayReachConsumer(loop->body_, true, live_after, true);
        }
        live = trips.value_or(0) > 0 ? body_live : (live_after || body_live);
      }
    } else if (auto loop = As<WhileStmt>(stmt)) {
      KernelCacheAccess condition(program_, definitions_, simt_summary_);
      condition.InspectOperand(loop->condition_);
      auto head_live_for = [&](bool body_live) {
        bool head = live_after || body_live;
        if (condition.StartsPayloadAcquire()) {
          head = false;
        }
        if (condition.cached_payload) {
          head = true;
        }
        return head;
      };
      bool head_live = head_live_for(false);
      bool end_live = after_.count(loop->body_->stmts_.get()) != 0 ? false : head_live;
      bool body_live = MayReachConsumer(loop->body_, end_live, live_after, head_live);
      const bool next_head_live = head_live_for(body_live);
      if (next_head_live != head_live) {
        head_live = next_head_live;
        end_live = after_.count(loop->body_->stmts_.get()) != 0 ? false : head_live;
        (void)MayReachConsumer(loop->body_, end_live, live_after, head_live);
      }
      live = head_live;
    } else if (auto scope = As<ScopeStmt>(stmt)) {
      // Lane-predicated scopes may skip the body.
      live = live_after || MayReachConsumer(scope->body_, live_after, live_break, live_continue);
    }

    if (before_.count(stmt.get()) != 0) {
      return false;
    }
    KernelCacheAccess access(program_, definitions_, simt_summary_);
    access.InspectOperands(stmt);
    if (access.StartsPayloadAcquire()) {
      live = false;
    }
    if (access.cached_payload) {
      live = true;
    }
    return live;
  }

  const ProgramPtr& program_;
  AsyncHandleDefinitions& definitions_;
  SimtCacheSummary& simt_summary_;
  std::unordered_map<const Stmt*, std::array<std::optional<Flow>, 4>> memo_;
  std::unordered_map<const Stmt*, std::array<std::optional<bool>, 8>> backward_memo_;
  std::unordered_map<const Stmt*, LoopUse> loop_uses_;
  std::unordered_set<const Stmt*> before_;
  std::unordered_set<const Stmt*> after_;
  std::unordered_set<const Stmt*> candidate_untags_;
  std::unordered_set<const Stmt*> untag_;
};

enum class PendingPublish { kNone, kLocalMte3, kFenceOnly, kCleanAndFence };

// Inspect local operands independently of nested control flow. The registered
// write channel identifies both MTE and FIXPIPE even before tile space inference.
class GmWrites : public OperandVisitor {
 public:
  GmWrites(const ProgramPtr& program, bool gm_pipe, backend::AscendCommFenceSpec comm_fence = {})
      : program_(program), gm_pipe_(gm_pipe), comm_fence_(comm_fence) {}
  PendingPublish writes = PendingPublish::kNone;

 private:
  void VisitExpr_(const CallPtr& call) override {
    IRVisitor::VisitExpr_(call);
    const auto* entry = LookupOpEntry(call->op_);
    if (!entry) {
      if (!ResolveVFCall(call, program_)) writes = PendingPublish::kCleanAndFence;
      return;
    }
    // syncall's private counter is maintained by the barrier itself.
    // Async distributed transfers complete at wait_event, not at a GM fence.
    if (IsOp(call, "system.syncall") || IsOp(call, "pld.tile.get_async") ||
        IsOp(call, "pld.tensor.get_async") || IsOp(call, "pld.tile.put_async") ||
        IsOp(call, "pld.tensor.put_async")) {
      return;
    }
    // TNOTIFY publishes its own signal line before returning.
    if (comm_fence_.notify_publishes_signal_line && IsOp(call, "pld.system.notify")) return;
    if (comm_fence_.hard_aiv_syncall_drains_local_mte3 && IsOp(call, "tile.store") && !call->args_.empty()) {
      const auto source = As<TileType>(call->args_.front()->GetType());
      if (source && source->memory_space_ == MemorySpace::Vec) {
        writes = std::max(writes, PendingPublish::kLocalMte3);
        return;
      }
    }
    if (IsRemoteWrite(call) || (gm_pipe_ && op_predicates::IsTPush(call)) || IsOp(call, "buffer.store")) {
      writes = std::max(writes, PendingPublish::kFenceOnly);
      return;
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      if (!AsTensorTypeLike(call->args_[i]->GetType())) continue;
      if (entry->GetIRStage() == OpIRStage::Buffer) {
        const auto effect = entry->GetBufferArgEffect(i).data;
        if (effect == BufferAccess::Write || effect == BufferAccess::ReadWrite) {
          writes = PendingPublish::kCleanAndFence;
        }
      } else if (ArgEffectWrites(entry->GetArgEffect(i, call->kwargs_))) {
        const auto write =
            (entry->GetWriteChannel() == WriteChannel::Dma || op_predicates::IsDCacheBypassWrite(call))
                ? PendingPublish::kFenceOnly
                : PendingPublish::kCleanAndFence;
        writes = std::max(writes, write);
      }
    }
  }

  void VisitExpr_(const SubmitPtr&) override { writes = PendingPublish::kCleanAndFence; }
  void VisitStmt_(const InlineStmtPtr&) override { writes = PendingPublish::kCleanAndFence; }
  void VisitStmt_(const SimtLaunchStmtPtr& launch) override {
    IRVisitor::VisitStmt_(launch);
    // The launch defines a result for each writable capture. Tile results
    // are in UB, whereas a writable Tensor may update arbitrary GM lines.
    for (const auto& result : launch->results_) {
      if (AsTensorTypeLike(result->GetType())) writes = PendingPublish::kCleanAndFence;
    }
  }

  const ProgramPtr& program_;
  bool gm_pipe_;
  backend::AscendCommFenceSpec comm_fence_;
};

// The normal pipeline has already flattened nested calls. For standalone IR,
// evaluate writing syncall operands before the release. Preserve evaluation
// order and let the usual communication pass see each newly exposed write.
class MaterializeSyncAllOperands : public StmtOnlyMutator {
 public:
  MaterializeSyncAllOperands(const ProgramPtr& program, bool gm_pipe)
      : program_(program), gm_pipe_(gm_pipe) {}

 private:
  StmtPtr VisitStmt_(const EvalStmtPtr& stmt) override { return Materialize(stmt); }
  StmtPtr VisitStmt_(const AssignStmtPtr& stmt) override { return Materialize(stmt); }

  StmtPtr Materialize(const StmtPtr& stmt) const {
    const auto call = GetCallFromStmt(stmt);
    if (!IsOp(call, "system.syncall") || call->args_.empty() || As<GlobalVar>(call->op_)) return stmt;
    GmWrites operands(program_, gm_pipe_);
    for (const auto& arg : call->args_) operands.InspectOperand(arg);
    if (operands.writes == PendingPublish::kNone) return stmt;

    auto sync = MutableCopy(call);
    std::vector<StmtPtr> seq;
    for (auto& arg : sync->args_) {
      if (AsVarLike(arg) || IsA<ConstInt>(arg)) continue;
      auto var = std::make_shared<Var>("syncall_arg", arg->GetType(), arg->span_);
      seq.push_back(std::make_shared<AssignStmt>(var, arg, arg->span_));
      arg = var;
    }
    seq.push_back(WithLeafCall(stmt, std::move(sync)));
    return SeqStmts::Flatten(std::move(seq), stmt->span_);
  }
  const ProgramPtr& program_;
  bool gm_pipe_;
};

// A syncall publishes all writes reaching it, including via a loop back edge.
// Missing flow denotes an unreachable edge, distinct from a reachable clean edge.
class InsertSyncAllPublishes : public StmtOnlyMutator {
 public:
  InsertSyncAllPublishes(const ProgramPtr& program, bool gm_pipe, backend::AscendCommFenceSpec comm_fence)
      : program_(program), gm_pipe_(gm_pipe), comm_fence_(comm_fence) {}

  StmtPtr Run(const StmtPtr& body) {
    Analyze(body, PendingPublish::kNone);
    return releases_.empty() ? body : VisitStmt(body);
  }

 private:
  using State = PendingPublish;
  using Edge = std::optional<State>;
  struct Flow {
    Edge next;
    Edge on_break{};
    Edge on_continue{};
  };

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override { return Publish(op); }
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override { return Publish(op); }

  StmtPtr Publish(const StmtPtr& stmt) const {
    const auto it = releases_.find(stmt.get());
    if (it == releases_.end()) return stmt;
    std::vector<StmtPtr> out;
    if (it->second == State::kCleanAndFence) out.push_back(MakeCacheInvalidAll(stmt->span_));
    out.push_back(MakeNoArgOp("system.fence", stmt->span_));
    out.push_back(stmt);
    return SeqStmts::Flatten(std::move(out), stmt->span_);
  }

  Flow Analyze(const ControlFlowBodyPtr& body, State state) {
    auto flow = Analyze(body->stmts_, state);
    if (flow.next && !body->yield_values_.empty()) {
      GmWrites yields(program_, gm_pipe_, comm_fence_);
      yields.InspectYields(body);
      flow.next = std::max(*flow.next, yields.writes);
    }
    return flow;
  }

  Flow Analyze(const StmtPtr& stmt, State state) {
    auto& slot = memo_[stmt.get()][static_cast<size_t>(state)];
    if (!slot) slot = AnalyzeImpl(stmt, state);
    return *slot;
  }

  Flow AnalyzeImpl(const StmtPtr& stmt, State state) {
    if (auto seq = As<SeqStmts>(stmt)) {
      Flow flow{state};
      for (const auto& child : seq->stmts_) {
        if (!flow.next) break;
        const auto part = Analyze(child, *flow.next);
        flow.next = part.next;
        flow.on_break = std::max(flow.on_break, part.on_break);
        flow.on_continue = std::max(flow.on_continue, part.on_continue);
      }
      return flow;
    }
    GmWrites operands(program_, gm_pipe_, comm_fence_);
    operands.InspectOperands(stmt);
    state = std::max(state, operands.writes);
    if (auto branch = As<IfStmt>(stmt)) {
      const auto left = Analyze(branch->then_body_, state);
      const auto right = Analyze(branch->else_body_, state);
      return {std::max(left.next, right.next), std::max(left.on_break, right.on_break),
              std::max(left.on_continue, right.on_continue)};
    }
    if (auto loop = As<LoopStmt>(stmt)) return AnalyzeLoop(loop, state);
    if (IsA<ReturnStmt>(stmt)) return {std::nullopt};
    if (IsA<BreakStmt>(stmt)) return {std::nullopt, state};
    if (IsA<ContinueStmt>(stmt)) return {std::nullopt, std::nullopt, state};

    StmtPtr scoped_body;
    if (auto scope = As<ScopeStmt>(stmt)) scoped_body = scope->body_;
    if (auto simt = As<SimtScopeStmt>(stmt)) scoped_body = simt->body_;
    if (scoped_body) {
      auto inner = Analyze(scoped_body, state);
      inner.next = std::max(inner.next, Edge{state});
      return inner;
    }

    if (IsLeafOp(stmt, "system.syncall")) {
      const auto sync = GetCallFromStmt(stmt);
      const bool drains_local_mte3 = comm_fence_.hard_aiv_syncall_drains_local_mte3 &&
                                     sync->GetKwarg<std::string>("mode", "hard") == "hard" &&
                                     sync->GetKwarg<std::string>("core_type", "mix") == "aiv_only";
      if (state != State::kNone && !(state == State::kLocalMte3 && drains_local_mte3)) {
        auto& release = releases_[stmt.get()];
        release = std::max(release, state);
      }
      return {State::kNone};
    }
    if (state == State::kCleanAndFence && IsCacheInvalidAll(stmt) &&
        !GetCallFromStmt(stmt)->GetKwarg<bool>("comm_acquire")) {
      return {State::kFenceOnly};
    }
    if (state <= State::kFenceOnly && IsLeafOp(stmt, "system.fence")) return {State::kNone};
    return {state};
  }

  Flow AnalyzeLoop(const LoopStmtPtr& loop, State entry) {
    auto counted = As<ForStmt>(loop);
    const auto trips = counted ? transform_utils::EvalConstTripCount(counted) : std::nullopt;
    if (trips && *trips == 0) return {entry};
    // A while re-evaluates its condition after fallthrough and continue,
    // whereas for bounds and both kinds of loop initializers execute once.
    GmWrites test(program_, gm_pipe_, comm_fence_);
    if (auto cond = As<WhileStmt>(loop)) test.InspectOperand(cond->condition_);
    State header = entry;
    for (;;) {
      const auto trip = Analyze(loop->body_, header);
      auto back = std::max(trip.next, trip.on_continue);
      if (back) back = std::max(*back, test.writes);
      const auto next_header = std::max(header, back.value_or(State::kNone));
      if (trips == 1 || next_header == header) {
        const Edge skip = trips ? std::nullopt : Edge{entry};
        return {std::max({skip, trip.on_break, back})};
      }
      header = next_header;  // Strictly increases at most three times.
    }
  }

  const ProgramPtr& program_;
  bool gm_pipe_;
  backend::AscendCommFenceSpec comm_fence_;
  std::unordered_map<const Stmt*, std::array<std::optional<Flow>, 4>> memo_;
  std::unordered_map<const Stmt*, State> releases_;
};

// Scalar arithmetic, casts, constants and tuples are native expression nodes.
// For calls require positive evidence: a zero-copy descriptor or a functional
// tile computation whose operands and result are all local. In particular,
// arange is tile.ci, while tile.load takes a GM Tensor even before placement.
bool IsLocalValueType(const TypePtr& type) {
  if (auto tile = As<TileType>(type)) return tile->memory_space_ != MemorySpace::DDR;
  if (auto tuple = As<TupleType>(type)) {
    return std::all_of(tuple->types_.begin(), tuple->types_.end(), IsLocalValueType);
  }
  return IsA<ScalarType>(type);
}

bool IsPurePreambleCall(const CallPtr& call) {
  const auto* entry = LookupOpEntry(call->op_);
  if (!entry) return false;
  const auto& category = entry->GetOpCategory();
  const auto evidence = entry->GetExecutionMemoryAccessEvidence();
  if (category == "TensorOp") {
    return evidence == ExecutionMemoryAccessEvidence::NoAccess || IsOp(call, "tensor.get_block_idx") ||
           IsOp(call, "tensor.get_block_num") || IsOp(call, "tensor.get_subblock_idx") ||
           IsOp(call, "tensor.set_validshape");
  }
  if (category != "TileOp" && category != "BufferOp") return false;
  if (evidence == ExecutionMemoryAccessEvidence::NoAccess) return true;
  return category == "TileOp" && evidence == ExecutionMemoryAccessEvidence::Functional &&
         IsLocalValueType(call->GetType()) &&
         std::all_of(call->args_.begin(), call->args_.end(),
                     [](const ExprPtr& arg) { return IsLocalValueType(arg->GetType()); });
}

class EntryPreamble : public OperandVisitor {
 public:
  static bool IsPureEntryPreambleStmt(const StmtPtr& stmt) {
    if (!IsA<AssignStmt>(stmt) && !IsA<EvalStmt>(stmt)) return false;
    EntryPreamble preamble;
    preamble.InspectOperands(stmt);
    return preamble.pure_;
  }

 private:
  void VisitExpr_(const SubmitPtr&) override { pure_ = false; }
  void VisitExpr_(const CallPtr& call) override {
    pure_ &= IsPurePreambleCall(call);
    if (pure_) IRVisitor::VisitExpr_(call);
  }
  bool pure_ = true;
};

// Insert release markers at publishing writes and acquire markers at waits.
// Consecutive waits with memory-inert operands can share an acquire.
class InsertCommMarkers : public StmtOnlyMutator {
 public:
  InsertCommMarkers(ProgramPtr program, AsyncHandleDefinitions& definitions, SimtCacheSummary& simt_summary,
                    bool require_invalidate, bool needs_signal_acquire)
      : program_(std::move(program)),
        definitions_(definitions),
        simt_summary_(simt_summary),
        require_invalidate_(require_invalidate),
        needs_signal_acquire_(needs_signal_acquire) {}

  StmtPtr MarkTopLevel(const StmtPtr& body, bool entry_acquire) {
    auto marked = MarkBody(body);
    if (!entry_acquire) return marked;
    auto seq = As<SeqStmts>(marked);
    std::vector<StmtPtr> single;
    if (!seq) single.push_back(marked);
    const auto& stmts = seq ? seq->stmts_ : single;
    const auto first = std::find_if_not(stmts.begin(), stmts.end(), EntryPreamble::IsPureEntryPreambleStmt);
    if (first != stmts.end() && IsCacheInvalidAll(*first)) {
      const auto required = UntagAcquire(*first);
      if (required == *first) return marked;
      auto out = stmts;
      out[first - stmts.begin()] = required;
      return SeqStmts::Flatten(std::move(out), body->span_);
    }
    std::vector<StmtPtr> out{MakeCacheInvalidAll(body->span_)};
    out.insert(out.end(), stmts.begin(), stmts.end());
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
      // Publish side, local write: matching cacheinvalid + fence after it.
      if (auto release = GetLocalRelease(child)) {
        changed |= AppendReleasePair(
            out, stmts, i, child->span_,
            [&](const StmtPtr& cand) { return MatchesLocalReleaseMarker(cand, *release); },
            [&]() { return MakeCacheInvalid(*release, child->span_); });
      } else if (IsFenceOnlyPublishWrite(GetCallFromStmt(child))) {
        if (!(i + 1 < stmts.size() && IsLeafOp(stmts[i + 1], "system.fence"))) {
          out.push_back(MakeNoArgOp("system.fence", child->span_));
          changed = true;
        }
      } else if (eff == Effect::kWrite) {
        // Opaque publishing write with no single addressable region — a `Submit`
        // (async task launch) or a call to an unregistered/un-analysed op. Be
        // conservative: an untagged whole-GM cacheinvalid + GM fence covers whatever it wrote.
        changed |= AppendReleasePair(out, stmts, i, child->span_, IsUntaggedCacheInvalidAll,
                                     [&]() { return MakeCacheInvalidAll(child->span_); });
      }
      // Consume side: a whole-GM cacheinvalid after waits, batched. A pure
      // wait-loop gets one after the loop; a run of consecutive waits shares
      // one after the run (no memory access between the waits in either case).
      // Keep an acquire before any GM read in the next wait's operand expressions.
      const bool next_wait = eff == Effect::kWait && i + 1 < stmts.size() &&
                             ClassifyWaitLeaf(GetCallFromStmt(stmts[i + 1])) == WaitPurity::kPureWithAcquire;
      if (needs_signal_acquire_ && !saved_pwl && (pure_wait_loop || (eff == Effect::kWait && !next_wait))) {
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

  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    auto body = MarkBody(op->body_);
    return body == op->body_ ? op : op->WithBody(std::move(body));
  }

 private:
  // Complete a `<cacheinvalid>; <fence>` release pair immediately after `stmts[i]`.
  // Returns true if statements were inserted; advances `i` past a reused marker
  // when appending only its missing trailing fence.
  template <typename Matcher, typename Maker>
  static bool AppendReleasePair(std::vector<StmtPtr>& out, const std::vector<StmtPtr>& stmts, size_t& i,
                                const Span& span, Matcher&& matches_marker, Maker&& make_marker) {
    const bool has_marker = i + 1 < stmts.size() && matches_marker(stmts[i + 1]);
    const bool has_fence = has_marker && i + 2 < stmts.size() && IsLeafOp(stmts[i + 2], "system.fence");
    if (has_marker && !has_fence) {
      out.push_back(stmts[i + 1]);
      out.push_back(MakeNoArgOp("system.fence", span));
      ++i;
      return true;
    }
    if (!has_marker) {
      out.push_back(make_marker());
      if (!(i + 1 < stmts.size() && IsLeafOp(stmts[i + 1], "system.fence"))) {
        out.push_back(MakeNoArgOp("system.fence", span));
      }
      return true;
    }
    return false;
  }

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
    if (auto release = GetLocalRelease(body)) {
      out.push_back(MakeCacheInvalid(*release, body->span_));
      out.push_back(MakeNoArgOp("system.fence", body->span_));
    } else if (IsFenceOnlyPublishWrite(GetCallFromStmt(body))) {
      out.push_back(MakeNoArgOp("system.fence", body->span_));
    } else if (eff == Effect::kWrite) {
      // Opaque write (Submit / unregistered op): conservative whole-GM ci + fence.
      out.push_back(MakeCacheInvalidAll(body->span_));
      out.push_back(MakeNoArgOp("system.fence", body->span_));
    }
    if (needs_signal_acquire_ && !saved_pwl && (eff == Effect::kWait || pure_wait_loop)) {
      size_t next = 0;
      AppendAcquire(out, {}, next, body->span_, require_invalidate_);
    }
    if (out.size() == 1) return visited;
    return SeqStmts::Flatten(std::move(out), body->span_);
  }

  // True if `stmt` is a for/while whose body (through seq/if/for/while nesting)
  // contains only communication waits, at least one requiring a local acquire, and whose
  // control expressions are memory-inert. No read or write can occur between
  // the waits, so a single consume-side whole-GM cacheinvalid after the loop is
  // equivalent to one after every wait — turning (P-1) whole-cache flushes into
  // 1 per barrier generation in the mesh composite.
  bool IsPureWaitLoop(const StmtPtr& stmt) {
    return IsA<LoopStmt>(stmt) && ClassifyWaitPurity(stmt) == WaitPurity::kPureWithAcquire;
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
    if (auto loop = As<LoopStmt>(stmt)) {
      KernelCacheAccess header(program_, definitions_, simt_summary_);
      header.InspectOperands(loop);
      return (header.may_access || header.may_access_bypass) ? WaitPurity::kNotPure
                                                             : ClassifyWaitPurity(loop->body_);
    }
    return ClassifyWaitLeaf(GetCallFromStmt(stmt));
  }

  bool ExprMayRead(const ExprPtr& expr) const {
    KernelCacheAccess access(program_, definitions_, simt_summary_);
    if (expr) access.VisitExpr(expr);
    return access.may_access || access.may_access_bypass;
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
    auto call = GetCallFromStmt(stmt);
    if (IsAcquireWait(call)) return Effect::kWait;
    if (ResolveVFCall(call, program_)) return Effect::kNone;
    if (call && As<GlobalVar>(call->op_)) return Effect::kWrite;
    return IsPublishingStmt(stmt) ? Effect::kWrite : Effect::kNone;
  }

  ProgramPtr program_;
  AsyncHandleDefinitions& definitions_;
  SimtCacheSummary& simt_summary_;
  bool require_invalidate_;
  bool needs_signal_acquire_;

  /// Set while visiting a pure wait-loop's body: suppresses the per-wait
  /// consume-side cacheinvalid (the loop's containing sequence emits one
  /// whole-GM cacheinvalid after the loop instead).
  bool in_pure_wait_loop_ = false;

  /// Purity memo keyed by original node pointer (see `ClassifyWaitPurity`).
  std::unordered_map<const Stmt*, WaitPurity> purity_cache_;
};

// Order writes to local GM before a Gather PUT reads its payload.
//
// A PUT needs a release for any write that may land in its source. Scoping
// that to the source buffer alone would need the two buffers to be provably
// disjoint, and PyPTO has no runtime `noalias` contract: two external tensor
// parameters may name one allocation, so a write to either may be the write
// this PUT has to publish. The pass therefore keeps one release state per
// straight-line block rather than per buffer -- releasing only the written
// name would leave the peer reading a stale or half-written payload.
//
// Reusing the release until the next write still covers what the scoped form
// was for: a read-only source takes no release, the first PUT after a write
// takes one, and a repeated PUT with no intervening write reuses it.
//
// A GM fence drains every preceding MTE3 store and `DCACHE_BYPASS` scalar
// store, so it discharges those for all roots at once; opaque or cached
// Scalar writes stay pending until whole-cache maintenance and a fence.
class InsertGatherPayloadFences : public IRMutator {
 public:
  StmtPtr Run(const StmtPtr& body) { return RewriteBlock(body, PendingWrite::kNone); }

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override { return RewriteBlock(op, PendingWrite::kUnknown); }
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override { return RewriteLeaf(op); }
  StmtPtr VisitStmt_(const EvalStmtPtr& op) override { return RewriteLeaf(op); }

 private:
  enum class PendingWrite { kNone, kFenceOnly, kUnknown };

  // Incoming tensors may alias even when their SSA variables or MemRefs
  // differ: PyPTO has no runtime `noalias` contract, so two external tensor
  // parameters may name one allocation (see
  // docs/en/dev/passes/22-infer_tile_memory_space.md). Within a straight-line
  // block all potentially aliasing GM stores therefore share one release
  // state, keyed by nothing finer than "a write is pending".
  struct ReleaseState {
    PendingWrite pending;
    bool previous_whole_cache_clean = false;
  };

  // Only the plain Vec-to-GM tile store (MTE3) and DCACHE_BYPASS scalar store
  // bypass the issuing core's scalar D-cache so we can omit cache maintenance.
  // Treat other writes — and any store whose operands contain a nested GM write
  // in unflattened IR — conservatively.
  static bool IsMte3Store(const CallPtr& call) {
    if (!IsOp(call, "tile.store") || call->args_.empty()) return false;
    const auto tile = As<TileType>(call->args_[0]->GetType());
    if (!tile || tile->memory_space_ != MemorySpace::Vec) return false;
    auto destination = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
    const auto* entry = LookupOpEntry(call->op_);
    return destination && entry && entry->GetArgEffect(*destination, call->kwargs_) == ArgEffect::Write;
  }

  class NestedGmWriteFinder : public IRVisitor {
   public:
    static bool HasWrite(const CallPtr& call) {
      if (!call) return false;
      NestedGmWriteFinder finder;
      for (const auto& arg : call->args_) {
        finder.VisitExpr(arg);
        if (finder.found_) return true;
      }
      return false;
    }

   private:
    void VisitExpr(const ExprPtr& expr) override {
      if (found_ || !expr || !visited_.insert(expr.get()).second) return;
      IRVisitor::VisitExpr(expr);
    }
    void VisitExpr_(const VarPtr&) override {}
    void VisitExpr_(const IterArgPtr&) override {}
    void VisitExpr_(const SubmitPtr&) override { found_ = true; }
    void VisitExpr_(const CallPtr& op) override {
      if (MayWriteGm(op)) {
        found_ = true;
        return;
      }
      IRVisitor::VisitExpr_(op);
    }

    bool found_ = false;
    std::unordered_set<const Expr*> visited_;
  };

  static bool IsFenceOnlyStore(const CallPtr& call) {
    if (!call) return false;
    if (!IsMte3Store(call) && !op_predicates::IsDCacheBypassWrite(call)) return false;
    return !NestedGmWriteFinder::HasWrite(call);
  }

  static bool MayWriteGm(const CallPtr& call) {
    // tile.load has an implicit read effect. These operations do not write
    // local user payloads; Gather writes a peer's window and descriptor scratch.
    // An async GET lands its payload in GM through the NIC, not through the
    // issuing core's D-cache or MTE3, and `wait_event` only observes that
    // arrival. Neither leaves a local write that a later PUT must release
    // before URMA reads the same buffer. Making a GET payload visible to a
    // *cached read* is the acquire's job (InsertPayloadAcquires), not this
    // release's -- treating them as writers here inserts a spurious
    // whole-cache invalidate that also masks that later acquire.
    if (IsOp(call, "tile.load") || IsOp(call, "pld.system.rank") || IsOp(call, "pld.system.get_comm_ctx") ||
        IsOp(call, "pld.system.make_session") || IsOp(call, "pld.system.defer_wait_event") ||
        IsOp(call, "pld.system.wait_event") || IsOp(call, "pld.tile.get_async") ||
        IsOp(call, "pld.tensor.get_async") || IsOp(call, "system.cacheinvalid") ||
        IsOp(call, "pld.tile.put_async") || IsOp(call, "tensor.read")) {
      return false;
    }
    // `tensor.read` declares no argument effects, so the undeclared-Tensor-arg
    // fallback below would read as a write to the tensor it loads from. A
    // Scalar read leaves no pending write; excluding it here is narrower than
    // declaring a Read effect on the operator, which other passes share.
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
          tile && tile->memory_space_.value_or(MemorySpace::DDR) != MemorySpace::DDR) {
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
    auto call = GetCallFromStmt(stmt);
    if (call && IsOp(call, "pld.tile.put_async")) {
      if (state.pending == PendingWrite::kUnknown && !state.previous_whole_cache_clean) {
        output.push_back(MakeCacheInvalidAll(stmt->span_));
      }
      if (state.pending != PendingWrite::kNone) {
        output.push_back(MakeNoArgOp("system.fence", stmt->span_));
        state.pending = PendingWrite::kNone;
      }
    } else if (call && IsOp(call, "system.fence")) {
      if (state.previous_whole_cache_clean || state.pending == PendingWrite::kFenceOnly) {
        state.pending = PendingWrite::kNone;
      }
    } else if (call && IsFenceOnlyStore(call)) {
      if (state.pending == PendingWrite::kNone) state.pending = PendingWrite::kFenceOnly;
    } else if ((call && MayWriteGm(call)) || (!call && IsPublishingStmt(stmt))) {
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
    const auto* ctx = PassContext::Current();
    const auto* backend = ctx ? ctx->TryGetBackend() : nullptr;
    const auto* target = backend ? backend->GetExtension<backend::AscendTargetSpec>() : nullptr;
    const bool hbg_entry = target && IsHostBuildGraph(ctx->GetRuntime()) &&
                           target->kernel_abi.requires_hbg_entry_dcache_invalidation;
    const auto* cross_core = backend ? backend->GetExtension<backend::AscendCrossCoreSpec>() : nullptr;
    const bool gm_pipe = !cross_core || cross_core->requires_gm_pipe_buffer;
    const auto comm_fence = target ? target->comm_fence : backend::AscendCommFenceSpec{};
    SimtCacheSummary simt_summary(program);
    auto result = MutableCopy(program);
    for (auto& [gvar, func] : result->functions_) {
      // Orchestration/HOST calls dispatch tasks, rather than publishing GM
      // data in this kernel. Only InCore variants need communication markers.
      if (!func || !func->body_ || !IsInCoreType(func->func_type_)) continue;
      AsyncHandleDefinitions definitions(func->body_);
      KernelCacheAccess cache(program, definitions, simt_summary);
      cache.VisitStmt(func->body_);
      // On A5 HBG, kernels whose only GM payload transfers use DMA
      // (TLOAD/TSTORE/TPUT/remote_load/remote_store) and line-scoped signal
      // ops (TNOTIFY/TWAIT) never read dynamic payload through the scalar
      // L1 D-cache. Peer window/signal context tables are immutable per-session
      // metadata and stay cached without whole-cache DCCI or ld_dev stalls.
      const bool dma_only_comm = comm_fence.hbg_dma_only_skips_dcache_invalidation && hbg_entry &&
                                 !cache.has_other_syncall && !cache.has_event_acquire &&
                                 !cache.needs_cached_payload;
      const bool entry_acquire = hbg_entry && cache.may_access && !dma_only_comm;
      InsertCommMarkers mutator(program, definitions, simt_summary, entry_acquire || cache.has_event_acquire || (cache.has_cached_read && cache.has_bypass_write),
                                !dma_only_comm);
      auto body = func->body_;
      if (cache.has_syncall) body = MaterializeSyncAllOperands(program, gm_pipe).VisitStmt(body);
      body = mutator.MarkTopLevel(body, entry_acquire);
      if (cache.has_gather_put) {
        body = InsertGatherPayloadFences().Run(body);
      }
      if (cache.has_syncall) {
        body = InsertSyncAllPublishes(program, gm_pipe, comm_fence).Run(body);
      }
      if (cache.StartsPayloadAcquire()) {
        body = InsertPayloadAcquires(program, definitions, simt_summary).Run(body);
      }
      // Kernel splitting, GM vs. local tile selection and cache maintenance
      // must all be settled before diagnosing scalar cache-policy hazards.
      const bool check_scalar_hazards =
          (cache.has_cached_read && cache.has_bypass_write) ||
          (cache.has_cached_write && (cache.has_bypass_read || cache.has_bypass_write));
      if (check_scalar_hazards && func->ir_stage_ == FunctionIRStage::Functional) {
        auto is_acquire_barrier = [&definitions](const CallPtr& call) {
          return IsOp(call, "pld.system.wait") || EventNeedsLocalAcquire(call, definitions);
        };
        VerifyScalarStaleReads(body, is_acquire_barrier);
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
