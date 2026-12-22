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

#include "pypto/ir/transforms/utils/spmd_launch_utils.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/arith/proven_index_bounds.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

std::vector<FunctionPtr> DirectCallees(const FunctionPtr& fn, const ProgramPtr& program) {
  CallSubmitCollector collector;
  if (fn->body_) collector.VisitStmt(fn->body_);
  std::vector<FunctionPtr> out;
  std::unordered_set<const Function*> seen;
  auto add = [&](const OpPtr& op) {
    if (!op) return;
    auto callee = program->GetFunction(op->name_);
    if (callee && seen.insert(callee.get()).second) out.push_back(callee);
  };
  for (const auto& call : collector.calls) add(call->op_);
  for (const auto& submit : collector.submits) add(submit->op_);
  return out;
}

bool IsLaunchWrapper(const FunctionPtr& fn) {
  if (!fn) return false;
  return fn->func_type_ == FunctionType::Spmd ||
         (fn->func_type_ == FunctionType::Group && fn->GetAttr<bool>(kAttrSpmdUnwrapped, false));
}

namespace {

/// A Call/Submit found in one function body, plus the width of the innermost
/// enclosing ``SpmdScopeStmt`` when that scope has not been outlined yet.
struct ScopedDispatch {
  CallPtr call;
  SubmitPtr submit;
  ExprPtr scope_core_num;  ///< null when the dispatch is not inside a raw scope
  bool scope_sync_start = false;
  /// True when the innermost carrier between the enclosing scope and this
  /// dispatch is an ``InCoreScopeStmt``. ``OutlineIncoreScopes`` moves such a
  /// body into the launched kernel, so a collective dispatched there runs once
  /// per block like any kernel body — not in the launch-wrapper body, which is
  /// what a scope body without that carrier becomes.
  bool in_incore = false;
};

/// ``CallSubmitCollector`` that also remembers the innermost enclosing SPMD
/// scope. Outlining copies that scope's width onto the dispatch's attrs, so on
/// pre-outline IR — a direct pass call, or a pipeline that runs its consumers
/// before ``OutlineClusterScopes`` — the width exists only on the scope.
/// A stack, not a single value: an inner ``pl.spmd(1)`` must not inherit an
/// outer ``pl.spmd(4)``.
class ScopedDispatchCollector : public IRVisitor {
 public:
  std::vector<ScopedDispatch> dispatches;

 protected:
  void VisitStmt_(const SpmdScopeStmtPtr& op) override {
    if (!op) return;
    // Everything outside the body evaluates at the caller's level: a launch
    // shape query inside `core_num_` is not itself a dispatch in this launch.
    VisitExpr(op->core_num_);
    VisitScopeAttrs(op);
    scopes_.push_back({op->core_num_, op->sync_start_});
    VisitStmt(op->body_);
    scopes_.pop_back();
  }

  void VisitStmt_(const InCoreScopeStmtPtr& op) override {
    if (!op) return;
    VisitScopeAttrs(op);
    carriers_.push_back(true);
    VisitStmt(op->body_);
    carriers_.pop_back();
  }

  void VisitStmt_(const ClusterScopeStmtPtr& op) override {
    if (!op) return;
    // A cluster body outlines to a Group wrapper, whose non-launch statements
    // codegen drops, so it is not a kernel carrier.
    VisitScopeAttrs(op);
    carriers_.push_back(false);
    VisitStmt(op->body_);
    carriers_.pop_back();
  }

  void VisitExpr_(const CallPtr& op) override {
    if (op) dispatches.push_back({op, nullptr, ScopeWidth(), ScopeSyncStart(), InInCoreCarrier()});
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    if (op) dispatches.push_back({nullptr, op, ScopeWidth(), ScopeSyncStart(), InInCoreCarrier()});
    IRVisitor::VisitExpr_(op);
  }

 private:
  struct ScopeState {
    ExprPtr core_num;
    bool sync_start;
  };

  [[nodiscard]] ExprPtr ScopeWidth() const { return scopes_.empty() ? nullptr : scopes_.back().core_num; }
  [[nodiscard]] bool ScopeSyncStart() const { return !scopes_.empty() && scopes_.back().sync_start; }
  [[nodiscard]] bool InInCoreCarrier() const { return !carriers_.empty() && carriers_.back(); }

  std::vector<ScopeState> scopes_;
  std::vector<bool> carriers_;
};

}  // namespace

void ForEachSpmdLaunch(const ProgramPtr& program, const std::function<void(const SpmdLaunchSite&)>& visit) {
  if (!program) return;
  // DirectCallees is a full body walk; without the cache, S dispatches to one
  // wrapper would re-walk it S times (pass-complexity.md).
  std::unordered_map<const Function*, std::vector<FunctionPtr>> direct_callee_cache;
  auto direct_callees_cached = [&](const FunctionPtr& f) -> const std::vector<FunctionPtr>& {
    auto [it, inserted] = direct_callee_cache.try_emplace(f.get());
    if (inserted) it->second = DirectCallees(f, program);
    return it->second;
  };
  auto visit_dispatch = [&](const FunctionPtr& caller, const OpPtr& op, const ExprPtr& own_core_num,
                            bool own_sync_start, const ExprPtr& scope_core_num, bool scope_sync_start,
                            bool in_incore_carrier, const CallPtr& dispatch_call) {
    if (!op) return;
    auto callee = program->GetFunction(op->name_);
    // Precedence: the enclosing (not yet outlined) scope first — it is the
    // carrier that outlining turns into the launch, and codegen reads the width
    // it stamps there, so a stale spec already on the child dispatch must not
    // win. Then the dispatch's own spec, then the callee's Function attrs.
    ExprPtr core_num = scope_core_num;
    bool sync_start = scope_sync_start;
    if (!core_num) {
      core_num = own_core_num;
      sync_start = own_sync_start;
    }
    if (!core_num && callee) {
      core_num = callee->GetAttr<ExprPtr>(kAttrCoreNum, nullptr);
      sync_start = callee->GetAttr<bool>(kAttrSyncStart, false);
    }
    if (!core_num) return;
    // A legacy Function-level spec predates kAttrSpmdUnwrapped, so a Spmd
    // wrapper or ANY Group launches its own callees there. Gating on the marker
    // would demote an old cluster-unwrapped Group to a launched kernel. A scope
    // width is a real launch spec, so it is not legacy.
    const bool legacy_spec = !own_core_num && !scope_core_num && callee;
    const bool descend =
        legacy_spec ? (callee->func_type_ == FunctionType::Spmd || callee->func_type_ == FunctionType::Group)
                    : IsLaunchWrapper(callee);
    SpmdLaunchSite site{caller, core_num, sync_start, {}};
    site.unoutlined = scope_core_num != nullptr;
    site.unoutlined_kernel_body = in_incore_carrier;
    site.dispatch_call = dispatch_call;
    if (callee) {
      if (descend) {
        // The wrapper body itself is part of the launch too: a dispatch body
        // may hold a statement (e.g. a collective) that no callee owns.
        site.launch_wrapper = callee;
        site.kernels = direct_callees_cached(callee);
      } else {
        site.kernels = std::vector<FunctionPtr>{callee};
      }
    }
    visit(site);
  };
  for (const auto& [gv, fn] : program->functions_) {
    (void)gv;
    if (!fn || !fn->body_) continue;
    ScopedDispatchCollector collector;
    collector.VisitStmt(fn->body_);
    for (const auto& dispatch : collector.dispatches) {
      if (dispatch.call) {
        // An operator can mirror its own integer core_num kwarg in attrs
        // (for example, a HOST collective). Only launch metadata carries
        // a caller-scoped Expr. The enclosing scope is independent of both.
        const auto& call = dispatch.call;
        const auto width = call->HasKwarg(kAttrCoreNum) ? nullptr : call->GetAttr<ExprPtr>(kAttrCoreNum);
        visit_dispatch(fn, call->op_, width, call->GetAttr<bool>(kAttrSyncStart, false),
                       dispatch.scope_core_num, dispatch.scope_sync_start, dispatch.in_incore, call);
      } else if (dispatch.submit) {
        visit_dispatch(fn, dispatch.submit->op_, dispatch.submit->core_num_.value_or(nullptr),
                       dispatch.submit->sync_start_, dispatch.scope_core_num, dispatch.scope_sync_start,
                       dispatch.in_incore, nullptr);
      }
    }
  }
}

namespace {

class SingleScalarDefCollector : public IRVisitor {
 public:
  std::unordered_map<const Var*, ExprPtr> defs;

  void Collect(const FunctionPtr& fn) {
    if (!fn) return;
    for (const auto& param : fn->params_) {
      if (param) Block(param.get());
    }
    if (fn->body_) VisitStmt(fn->body_);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (op->var_ && As<ScalarType>(op->var_->GetType())) {
      const Var* key = op->var_.get();
      if (blocked_.count(key) == 0) {
        if (defs.find(key) == defs.end()) {
          defs.emplace(key, op->value_);
        } else {
          Block(key);
        }
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    for (const auto& rv : op->return_vars_) {
      if (rv) Block(rv.get());
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    if (const auto loop = As<ForStmt>(op); loop && loop->loop_var_) {
      Block(loop->loop_var_.get());
    }
    for (const auto& ia : op->iter_args_) {
      if (ia) Block(ia.get());
    }
    for (const auto& rv : op->return_vars_) {
      if (rv) Block(rv.get());
    }
    IRVisitor::VisitLoopStmt_(op);
  }

 private:
  void Block(const Var* var) {
    blocked_.insert(var);
    defs.erase(var);
  }

  std::unordered_set<const Var*> blocked_;
};

std::optional<SpmdCoreCountBound> EvalLaunchCoreBound(
    const ExprPtr& expr, const std::unordered_map<const Var*, ExprPtr>& caller_defs,
    const backend::Backend* active_backend, int depth = 0) {
  if (!expr || depth > 16) return std::nullopt;
  if (const auto c = As<ConstInt>(expr)) {
    if (c->value_ >= 1 && arith::detail::ConstIntFitsDtype(c->value_, c->dtype())) {
      return SpmdCoreCountBound{c->value_, c->value_};
    }
    return std::nullopt;
  }
  if (const auto v = As<Var>(expr)) {
    const auto it = caller_defs.find(v.get());
    if (it != caller_defs.end()) {
      return EvalLaunchCoreBound(it->second, caller_defs, active_backend, depth + 1);
    }
    return std::nullopt;
  }
  if (const auto cast = As<Cast>(expr)) {
    const auto dst = As<ScalarType>(cast->GetType());
    const auto src = cast->operand_ ? As<ScalarType>(cast->operand_->GetType()) : nullptr;
    if (dst && src && dst->dtype_.IsInt() && src->dtype_.IsInt() &&
        (dst->dtype_.GetBit() > src->dtype_.GetBit() ||
         (dst->dtype_.GetBit() == src->dtype_.GetBit() &&
          !(src->dtype_.IsUnsignedInt() && dst->dtype_.IsSignedInt())))) {
      return EvalLaunchCoreBound(cast->operand_, caller_defs, active_backend, depth + 1);
    }
    return std::nullopt;
  }
  if (const auto call = As<Call>(expr)) {
    // Matches graph_replay_invariant.cpp: resource-count queries return INT32
    // bounded above by the compiled target SoC's physical core ceiling (runtime
    // SKU partitioning may expose fewer cores, never more than the SoC die).
    if (IsOp(call, "system.available_cluster_count") || IsOp(call, "system.available_aiv_count")) {
      int64_t max_cores = std::numeric_limits<int32_t>::max();
      if (active_backend != nullptr) {
        const auto core_type = IsOp(call, "system.available_aiv_count") ? CoreType::VECTOR : CoreType::CUBE;
        const int n = active_backend->GetCoreCount(core_type);
        if (n >= 1) max_cores = static_cast<int64_t>(n);
      }
      return SpmdCoreCountBound{1, max_cores};
    }
    return std::nullopt;
  }
  if (const auto mn = As<Min>(expr)) {
    const auto bl = EvalLaunchCoreBound(mn->left_, caller_defs, active_backend, depth + 1);
    const auto br = EvalLaunchCoreBound(mn->right_, caller_defs, active_backend, depth + 1);
    if (bl && br) {
      return SpmdCoreCountBound{std::max<int64_t>(1, std::min(bl->min_cores, br->min_cores)),
                                std::min(bl->max_cores, br->max_cores)};
    }
    // Any executing kernel block only runs when the launch count is >= 1, so a
    // finite positive cap on one arm of Min still bounds executing blocks above.
    if (bl && GetScalarDtype(mn) != DataType::UINT64) return SpmdCoreCountBound{1, bl->max_cores};
    if (br && GetScalarDtype(mn) != DataType::UINT64) return SpmdCoreCountBound{1, br->max_cores};
    return std::nullopt;
  }
  if (const auto mx = As<Max>(expr)) {
    const auto bl = EvalLaunchCoreBound(mx->left_, caller_defs, active_backend, depth + 1);
    const auto br = EvalLaunchCoreBound(mx->right_, caller_defs, active_backend, depth + 1);
    if (bl && br) {
      return SpmdCoreCountBound{std::max<int64_t>(1, std::max(bl->min_cores, br->min_cores)),
                                std::max(bl->max_cores, br->max_cores)};
    }
    return std::nullopt;
  }
  return std::nullopt;
}

}  // namespace

std::unordered_map<const Function*, SpmdCoreCountBound> CollectSpmdKernelCoreBounds(
    const ProgramPtr& program, const backend::Backend* active_backend) {
  std::unordered_map<const Function*, SpmdCoreCountBound> out;
  if (!program) return out;

  std::unordered_map<const Function*, std::unordered_map<const Var*, ExprPtr>> defs_by_fn;
  std::unordered_map<const Function*, std::vector<FunctionPtr>> callees_cache;
  auto get_callees = [&](const FunctionPtr& fn) -> const std::vector<FunctionPtr>& {
    auto [it, inserted] = callees_cache.try_emplace(fn.get());
    if (inserted) it->second = DirectCallees(fn, program);
    return it->second;
  };
  auto get_defs = [&](const FunctionPtr& fn) -> const std::unordered_map<const Var*, ExprPtr>& {
    auto [it, inserted] = defs_by_fn.try_emplace(fn.get());
    if (inserted) {
      SingleScalarDefCollector collector;
      collector.Collect(fn);
      it->second = std::move(collector.defs);
    }
    return it->second;
  };

  struct KernelAcc {
    bool has_spmd_site = false;
    bool unbounded = false;
    int64_t min_cores = 0;
    int64_t max_cores = 0;
  };
  std::unordered_map<const Function*, KernelAcc> acc_by_fn;
  std::unordered_set<const Function*> spmd_covered_wrappers;

  auto propagate_bound = [&](const FunctionPtr& root, std::optional<SpmdCoreCountBound> bound) {
    std::vector<FunctionPtr> stack{root};
    std::unordered_set<const Function*> visited;
    while (!stack.empty()) {
      auto fn = std::move(stack.back());
      stack.pop_back();
      if (!fn || !visited.insert(fn.get()).second) continue;
      if (fn->func_type_ == FunctionType::Group || fn->func_type_ == FunctionType::Spmd) {
        spmd_covered_wrappers.insert(fn.get());
      }
      auto& acc = acc_by_fn[fn.get()];
      if (!bound.has_value()) {
        acc.unbounded = true;
      } else {
        if (!acc.has_spmd_site) {
          acc.has_spmd_site = true;
          acc.min_cores = bound->min_cores;
          acc.max_cores = bound->max_cores;
        } else {
          acc.min_cores = std::min(acc.min_cores, bound->min_cores);
          acc.max_cores = std::max(acc.max_cores, bound->max_cores);
        }
      }
      for (const auto& child : get_callees(fn)) {
        if (!child || child->func_type_ == FunctionType::Orchestration) continue;
        stack.push_back(child);
      }
    }
  };

  std::unordered_set<const Expr*> spmd_dispatch_exprs;
  ForEachSpmdLaunch(program, [&](const SpmdLaunchSite& site) {
    if (site.dispatch_call) spmd_dispatch_exprs.insert(site.dispatch_call.get());
    if (site.launch_wrapper) spmd_covered_wrappers.insert(site.launch_wrapper.get());
    const auto bound = site.caller ? EvalLaunchCoreBound(site.core_num, get_defs(site.caller), active_backend)
                                   : std::nullopt;
    for (const auto& kernel : site.kernels) {
      propagate_bound(kernel, bound);
    }
  });

  // Any direct call/submit from a non-SPMD-wrapper caller that targets a
  // non-Orchestration callee without an SPMD core_num launches without a known
  // SPMD bound and invalidates the bound. Skip Orchestration->Orchestration
  // calls because each Orchestration function's own dispatches are inspected
  // directly above and in this loop.
  for (const auto& [gv, fn] : program->functions_) {
    static_cast<void>(gv);
    if (!fn || !fn->body_ || spmd_covered_wrappers.count(fn.get()) != 0) continue;
    ScopedDispatchCollector collector;
    collector.VisitStmt(fn->body_);
    for (const auto& dispatch : collector.dispatches) {
      if (dispatch.scope_core_num) continue;
      if (dispatch.call) {
        if (!dispatch.call->op_ || spmd_dispatch_exprs.count(dispatch.call.get()) != 0) continue;
        if (const auto callee = program->GetFunction(dispatch.call->op_->name_)) {
          if (callee->func_type_ == FunctionType::Orchestration) continue;
          if (callee->GetAttr<ExprPtr>(kAttrCoreNum, nullptr)) continue;
          propagate_bound(callee, std::nullopt);
        }
      } else if (dispatch.submit) {
        if (!dispatch.submit->op_ || dispatch.submit->core_num_.has_value()) continue;
        if (const auto callee = program->GetFunction(dispatch.submit->op_->name_)) {
          if (callee->func_type_ == FunctionType::Orchestration) continue;
          if (callee->GetAttr<ExprPtr>(kAttrCoreNum, nullptr)) continue;
          propagate_bound(callee, std::nullopt);
        }
      }
    }
  }

  for (const auto& [fn, acc] : acc_by_fn) {
    if (acc.has_spmd_site && !acc.unbounded && acc.min_cores >= 1 && acc.max_cores >= acc.min_cores) {
      out.emplace(fn, SpmdCoreCountBound{acc.min_cores, acc.max_cores});
    }
  }
  return out;
}

std::optional<arith::ConstIntBound> TryGetSpmdIntrinsicBound(
    const ExprPtr& expr, const std::optional<SpmdCoreCountBound>& spmd_bound,
    const backend::Backend* active_backend) {
  if (!expr) return std::nullopt;
  ExprPtr inner = expr;
  std::optional<DataType> cast_dst;
  if (const auto cast = As<Cast>(inner)) {
    const auto dst = As<ScalarType>(cast->GetType());
    if (!dst || !dst->dtype_.IsInt()) return std::nullopt;
    cast_dst = dst->dtype_;
    inner = cast->operand_;
  }
  const auto call = As<Call>(inner);
  if (!call) return std::nullopt;

  std::optional<arith::ConstIntBound> bound;
  if (IsOp(call, "tile.get_block_idx") || IsOp(call, "tensor.get_block_idx")) {
    bound = arith::ConstIntBound{
        0, spmd_bound ? std::max<int64_t>(0, spmd_bound->max_cores - 1) : arith::kFullIndexBounds.max_value};
  } else if (IsOp(call, "tile.get_block_num") || IsOp(call, "tensor.get_block_num")) {
    bound = spmd_bound ? arith::ConstIntBound{std::max<int64_t>(1, spmd_bound->min_cores),
                                              std::max<int64_t>(1, spmd_bound->max_cores)}
                       : arith::ConstIntBound{1, arith::kFullIndexBounds.max_value};
  } else if (IsOp(call, "tile.get_subblock_idx") || IsOp(call, "tensor.get_subblock_idx")) {
    int64_t max_subblock = 1;
    if (active_backend != nullptr) {
      const int cube = active_backend->GetCoreCount(CoreType::CUBE);
      const int vec = active_backend->GetCoreCount(CoreType::VECTOR);
      if (cube > 0 && vec >= cube && vec % cube == 0) {
        max_subblock = static_cast<int64_t>(vec / cube) - 1;
      }
    }
    bound = arith::ConstIntBound{0, max_subblock};
  }
  if (!bound) return std::nullopt;
  if (cast_dst && (!arith::detail::ConstIntFitsDtype(bound->min_value, *cast_dst) ||
                   !arith::detail::ConstIntFitsDtype(bound->max_value, *cast_dst))) {
    return std::nullopt;
  }
  return bound;
}

}  // namespace pypto::ir
