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

#include "src/ir/transforms/utils/valid_extent_proofs.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/type.h"

namespace pypto::ir {
namespace {

using scalar_offset_facts::kScalarOffsetProofStepBudget;
using scalar_offset_facts::ScalarOffsetFactStore;
using Bound = arith::ConstIntBound;
using Wide = __int128;

// Inclusive machine values, including INT64_MIN. Arithmetic in the analyzer's
// unbounded integer domain cannot by itself prove positivity after a wrap.
constexpr Bound kUnknown{std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};

Bound Domain(DataType dtype) {
  const auto bits = dtype.GetBit();
  if (!dtype.IsSignedInt() || bits == 0 || bits >= 64) return kUnknown;
  const int64_t half = int64_t{1} << (bits - 1);
  return {-half, half - 1};
}

Bound Checked(DataType dtype, Wide lo, Wide hi) {
  const auto domain = Domain(dtype);
  if (lo < domain.min_value || hi > domain.max_value || lo > hi) return domain;
  return {static_cast<int64_t>(lo), static_cast<int64_t>(hi)};
}

bool IsScalarVar(const VarPtr& var) { return var && As<ScalarType>(var->GetType()) != nullptr; }

bool IsSignedScalar(const ExprPtr& expr) {
  const auto type = expr ? As<ScalarType>(expr->GetType()) : nullptr;
  return type && type->dtype_.IsSignedInt();
}

bool IsBoolScalar(const VarPtr& var) {
  const auto type = var ? As<ScalarType>(var->GetType()) : nullptr;
  return type && type->dtype_ == DataType::BOOL;
}

bool IsPureSpmdQuery(const CallPtr& call) {
  return call && call->args_.empty() && call->kwargs_.empty() &&
         (IsOp(call, "tensor.get_block_idx") || IsOp(call, "tile.get_block_idx") ||
          IsOp(call, "buffer.get_block_idx") || IsOp(call, "tensor.get_subblock_idx") ||
          IsOp(call, "tile.get_subblock_idx") || IsOp(call, "buffer.get_subblock_idx") ||
          IsOp(call, "tensor.get_block_num") || IsOp(call, "tile.get_block_num") ||
          IsOp(call, "buffer.get_block_num"));
}

bool IsPureSignedBinaryKind(ObjectKind kind) {
  switch (kind) {
    case ObjectKind::Add:
    case ObjectKind::Sub:
    case ObjectKind::Mul:
    case ObjectKind::FloorDiv:
    case ObjectKind::FloorMod:
    case ObjectKind::Min:
    case ObjectKind::Max:
      return true;
    default:
      return false;
  }
}

// Strict dtype-exact structural comparison for signed scalar expressions.
// Unlike AreExprsEqual, every node (including ConstInt and BinaryExpr) must
// have matching scalar dtype so wrapping INT32 arithmetic never aliases INDEX.
bool SameTypedScalarExpr(const ExprPtr& lhs, const ExprPtr& rhs, int& budget) {
  if (--budget < 0 || !lhs || !rhs) return false;
  if (!IsSignedScalar(lhs) || !IsSignedScalar(rhs)) return false;
  if (lhs->GetKind() != rhs->GetKind() || GetScalarDtype(lhs) != GetScalarDtype(rhs)) return false;
  if (lhs.get() == rhs.get()) return true;
  if (const auto c1 = As<ConstInt>(lhs)) {
    const auto c2 = As<ConstInt>(rhs);
    return c2 && c1->value_ == c2->value_;
  }
  if (AsVarLike(lhs)) return false;
  if (const auto call1 = As<Call>(lhs)) {
    const auto call2 = As<Call>(rhs);
    return IsPureSpmdQuery(call1) && IsPureSpmdQuery(call2) && call1->op_->name_ == call2->op_->name_;
  }
  if (const auto u1 = As<UnaryExpr>(lhs)) {
    const auto u2 = As<UnaryExpr>(rhs);
    return u2 && (As<Cast>(u1) || As<Neg>(u1)) && SameTypedScalarExpr(u1->operand_, u2->operand_, budget);
  }
  if (const auto b1 = As<BinaryExpr>(lhs)) {
    const auto b2 = As<BinaryExpr>(rhs);
    return b2 && IsPureSignedBinaryKind(b1->GetKind()) && SameTypedScalarExpr(b1->left_, b2->left_, budget) &&
           SameTypedScalarExpr(b1->right_, b2->right_, budget);
  }
  return false;
}

struct AccessExtents {
  std::vector<ExprPtr> primary;
  std::vector<ExprPtr> tile_view;  // Non-empty only for tile.load.
};

// Single source of truth for operations whose dynamic extents are checked by
// LowerTileToBuffer or PTO code generation. Returns std::nullopt when an access
// is ineligible or already has purely constant extents.
std::optional<AccessExtents> DynamicAccessExtents(const CallPtr& call) {
  if (!call || !call->op_ || As<GlobalVar>(call->op_)) return std::nullopt;
  auto has_dynamic = [](const std::vector<ExprPtr>& extents) {
    return !extents.empty() &&
           std::any_of(extents.begin(), extents.end(), [](const ExprPtr& e) { return !As<ConstInt>(e); });
  };
  const bool load = IsOp(call, "tile.load");
  if (load || IsOp(call, "tile.gather_row")) {
    // Only the optional transfer shape needs a dynamic check.
    const size_t valid_index = load ? 3 : 5;
    if (call->args_.size() <= valid_index) return std::nullopt;
    const auto tuple = As<MakeTuple>(call->args_[valid_index]);
    if (!tuple || !has_dynamic(tuple->elements_)) return std::nullopt;
    if (!load) return AccessExtents{tuple->elements_, {}};
    // Buffer lowering reads the extent from the resulting tile view, so both
    // the transfer shape and the result view must be proven positive.
    const auto tile = As<TileType>(call->GetType());
    if (!tile) return std::nullopt;
    const auto view = tile_view_semantics::GetEffectiveTileView(*tile).valid_shape;
    if (view.empty()) return std::nullopt;
    return AccessExtents{tuple->elements_, view};
  }
  if (IsOp(call, "buffer.load") || IsOp(call, "buffer.store")) {
    if (call->args_.size() < 3) return std::nullopt;
    const auto tuple = As<MakeTuple>(call->args_[2]);
    if (!tuple || !has_dynamic(tuple->elements_)) return std::nullopt;
    return AccessExtents{tuple->elements_, {}};
  }
  const bool store = IsOp(call, "tile.store");
  if (store && call->args_.empty()) return std::nullopt;
  if (!store && !IsOp(call, "tile.move") && !backend::FindLogicalBufferElementwiseRecipe(call->op_->name_)) {
    return std::nullopt;
  }
  const auto tile = As<TileType>(store ? call->args_[0]->GetType() : call->GetType());
  if (!tile) return std::nullopt;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile).valid_shape;
  if (!has_dynamic(view)) return std::nullopt;
  return AccessExtents{view, {}};
}

// One-pass pre-scan that serves two purposes:
// 1. Skip building ScalarOffsetFactStore when no eligible dynamic access exists.
// 2. Identify scalar variables bound more than once across any binding site so
//    non-SSA reassignments in standalone Codegen never reuse stale assumptions,
//    definitions, or branch conditions.
class FunctionPreScan : public IRVisitor {
 public:
  bool has_dynamic_access = false;
  std::unordered_set<const Var*> non_ssa_scalars;

  void Scan(const FunctionPtr& function) {
    RecordBindings(function->params_);
    VisitStmt(function->body_);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    RecordBinding(op->var_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const SimtLaunchStmtPtr& op) override {
    RecordBindings(op->results_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const SimtScopeStmtPtr& op) override {
    RecordBindings(op->private_scalars_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    RecordBindings(op->return_vars_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    if (const auto loop = As<ForStmt>(op)) RecordBinding(loop->loop_var_);
    for (const auto& arg : op->iter_args_) RecordBinding(arg);
    RecordBindings(op->return_vars_);
    IRVisitor::VisitLoopStmt_(op);
  }

  void VisitExpr_(const CallPtr& op) override {
    if (!has_dynamic_access && DynamicAccessExtents(op).has_value()) has_dynamic_access = true;
    IRVisitor::VisitExpr_(op);
  }

 private:
  void RecordBinding(const VarPtr& var) {
    if (IsScalarVar(var) && !seen_scalars_.insert(var.get()).second) {
      non_ssa_scalars.insert(var.get());
    }
  }

  void RecordBindings(const std::vector<VarPtr>& vars) {
    for (const auto& var : vars) RecordBinding(var);
  }

  std::unordered_set<const Var*> seen_scalars_;
};

// Resolve through the program's existing SSA, parameter and launch facts.
// Each query shares a bounded walk across all operands and caller paths.
// Branch constraints, expression bounds and recorded conditions are lexical.
// Never use the seed of an IterArg as its value on a backedge, trust a non-SSA
// scalar, or cache a branch's answer for a sibling.
class ExtentProof {
 public:
  ExtentProof(const ScalarOffsetFactStore& store, const std::unordered_set<const Var*>& non_ssa_scalars)
      : store_(store), facts_(store.Facts()), non_ssa_scalars_(non_ssa_scalars) {}

  [[nodiscard]] bool Positive(const std::vector<ExprPtr>& extents) const {
    if (extents.empty()) return false;
    return std::all_of(extents.begin(), extents.end(),
                       [this](const ExprPtr& extent) { return Bounds(extent).is_positive(); });
  }

  // Save only changed entries so nested regions do not copy the environment.
  class Scope {
   public:
    explicit Scope(ExtentProof& proof)
        : proof_(proof),
          condition_mark_(proof.condition_log_.size()),
          expr_bound_mark_(proof.expr_bounds_.size()) {}
    ~Scope() {
      proof_.expr_bounds_.resize(expr_bound_mark_);
      while (proof_.condition_log_.size() > condition_mark_) {
        proof_.conditions_.erase(proof_.condition_log_.back());
        proof_.condition_log_.pop_back();
      }
      for (const auto& [var, previous] : saved_) {
        if (previous) {
          proof_.bounds_[var] = *previous;
        } else {
          proof_.bounds_.erase(var);
        }
      }
      for (const auto& pair : orders_) proof_.less_.erase(pair);
    }

    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    Scope(Scope&&) = delete;
    Scope& operator=(Scope&&) = delete;

    void Order(const ExprPtr& lhs, const ExprPtr& rhs, bool strict) {
      if (!IsSignedScalar(lhs) || !IsSignedScalar(rhs)) return;
      const auto a = AsVarLike(lhs);
      const auto b = AsVarLike(rhs);
      const bool a_ssa = a && proof_.IsSsaScalar(a);
      const bool b_ssa = b && proof_.IsSsaScalar(b);
      const bool a_expr = !a && !As<ConstInt>(lhs) && proof_.IsImmutableScalarExpr(lhs, budget_);
      const bool b_expr = !b && !As<ConstInt>(rhs) && proof_.IsImmutableScalarExpr(rhs, budget_);
      if (!a_ssa && !b_ssa && !a_expr && !b_expr) return;
      const auto left = proof_.Evaluate(lhs, budget_);
      const auto right = proof_.Evaluate(rhs, budget_);
      if (right.max_value > kUnknown.min_value) {
        const Bound narrowed{left.min_value, std::min(left.max_value, right.max_value - strict)};
        if (a_ssa) {
          Narrow(a, narrowed);
        } else if (a_expr && narrowed.min_value <= narrowed.max_value &&
                   narrowed.max_value < left.max_value) {
          proof_.expr_bounds_.emplace_back(lhs, narrowed);
        }
      }
      if (left.min_value < kUnknown.max_value) {
        const Bound narrowed{std::max(right.min_value, left.min_value + strict), right.max_value};
        if (b_ssa) {
          Narrow(b, narrowed);
        } else if (b_expr && narrowed.min_value <= narrowed.max_value &&
                   narrowed.min_value > right.min_value) {
          proof_.expr_bounds_.emplace_back(rhs, narrowed);
        }
      }
      if (strict && a_ssa && b_ssa && proof_.less_.emplace(a, b).second) orders_.emplace_back(a, b);
    }

    void Assume(const ExprPtr& condition, bool truth) {
      if (!condition || --budget_ < 0) return;
      if (auto var = AsVarLike(condition)) {
        const auto it = proof_.conditions_.find(var);
        if (it != proof_.conditions_.end()) Assume(it->second, truth);
        return;
      }
      if (auto negation = As<Not>(condition)) return Assume(negation->operand_, !truth);
      const auto cmp = As<BinaryExpr>(condition);
      if (!cmp) return;
      const auto& lhs = cmp->left_;
      const auto& rhs = cmp->right_;
      if ((truth && As<And>(cmp)) || (!truth && As<Or>(cmp))) {
        Assume(lhs, truth);
        Assume(rhs, truth);
        return;
      }
      if (!IsSignedScalar(lhs) || !IsSignedScalar(rhs)) return;
      // PTO compares at the left operand's width. A narrowing conversion
      // must preserve the right operand before we can constrain its SSA value.
      if (GetScalarDtype(rhs).GetBit() > GetScalarDtype(lhs).GetBit()) {
        const auto domain = Domain(GetScalarDtype(lhs));
        const auto right = proof_.Evaluate(rhs, budget_);
        if (right.min_value < domain.min_value || right.max_value > domain.max_value) return;
      }
      const bool less = As<Lt>(cmp) || As<Le>(cmp);
      if (!less && !As<Gt>(cmp) && !As<Ge>(cmp)) return;
      const bool strict = As<Lt>(cmp) || As<Gt>(cmp);
      if (truth == less) {
        Order(lhs, rhs, truth == strict);
      } else {
        Order(rhs, lhs, truth == strict);
      }
    }

   private:
    void Narrow(const VarPtr& var, Bound bound) {
      if (bound.min_value > bound.max_value) return;
      auto [it, inserted] = proof_.bounds_.try_emplace(var, bound);
      saved_.try_emplace(var, inserted ? std::nullopt : std::optional(it->second));
      it->second = bound;
    }

    ExtentProof& proof_;
    size_t condition_mark_;
    size_t expr_bound_mark_;
    int budget_ = kScalarOffsetProofStepBudget;
    std::map<VarPtr, std::optional<Bound>> saved_;
    std::vector<std::pair<VarPtr, VarPtr>> orders_;
  };

  void RecordCondition(const AssignStmtPtr& op) {
    if (!IsBoolScalar(op->var_) || !IsSsaScalar(op->var_)) return;
    if (conditions_.emplace(op->var_, op->value_).second) condition_log_.push_back(op->var_);
  }

  [[nodiscard]] Bound Bounds(const ExprPtr& expr) const {
    int budget = kScalarOffsetProofStepBudget;
    return Evaluate(expr, budget);
  }

 private:
  [[nodiscard]] bool IsSsaScalar(const VarPtr& var) const {
    return IsScalarVar(var) && non_ssa_scalars_.count(var.get()) == 0;
  }

  bool IsImmutableScalarExpr(const ExprPtr& expr, int& budget) const {
    if (--budget < 0 || !IsSignedScalar(expr)) return false;
    if (As<ConstInt>(expr)) return true;
    if (const auto var = AsVarLike(expr)) return IsSsaScalar(var);
    if (const auto call = As<Call>(expr)) return IsPureSpmdQuery(call);
    if (const auto cast = As<Cast>(expr)) return IsImmutableScalarExpr(cast->operand_, budget);
    if (const auto neg = As<Neg>(expr)) return IsImmutableScalarExpr(neg->operand_, budget);
    const auto bin = As<BinaryExpr>(expr);
    return bin && IsPureSignedBinaryKind(bin->GetKind()) && IsImmutableScalarExpr(bin->left_, budget) &&
           IsImmutableScalarExpr(bin->right_, budget);
  }

  Bound IntersectExprBounds(const ExprPtr& expr, Bound base, int& budget) const {
    if (expr_bounds_.empty() || As<ConstInt>(expr) || AsVarLike(expr)) return base;
    // Order narrows the bound visible at the point of the comparison.
    // Look up the innermost match first and charge every probe to this query.
    for (auto it = expr_bounds_.rbegin(); it != expr_bounds_.rend() && budget > 0; ++it) {
      const auto& [recorded, bound] = *it;
      if (!SameTypedScalarExpr(expr, recorded, budget)) continue;
      const auto lo = std::max(base.min_value, bound.min_value);
      const auto hi = std::min(base.max_value, bound.max_value);
      return lo <= hi ? Bound{lo, hi} : base;
    }
    return base;
  }

  Bound MergeSources(const std::vector<ExprPtr>& sources, int& budget) const {
    Bound merged{kUnknown.max_value, kUnknown.min_value};
    for (const auto& source : sources) {
      const auto range = Evaluate(source, budget);
      if (budget < 0) return kUnknown;
      merged.min_value = std::min(merged.min_value, range.min_value);
      merged.max_value = std::max(merged.max_value, range.max_value);
    }
    return sources.empty() ? kUnknown : merged;
  }

  Bound Variable(const VarPtr& var, int& budget) const {
    if (!IsSsaScalar(var)) return kUnknown;
    const auto it = bounds_.find(var);
    if (it != bounds_.end()) return it->second;
    // A loop carry is fixed within this iteration, but its initializer says
    // nothing about later iterations. Only the scoped bounds above apply.
    if (As<IterArg>(var)) return kUnknown;
    if (const auto value = facts_.definition(var)) return Evaluate(value, budget);
    if (const auto* sources = facts_.parameter_sources(var)) return MergeSources(*sources, budget);
    return kUnknown;
  }

  Bound Evaluate(const ExprPtr& expr, int& budget) const {
    const Bound result = EvaluateExpr(expr, budget);
    return IntersectExprBounds(expr, result, budget);
  }

  Bound EvaluateExpr(const ExprPtr& expr, int& budget) const {
    if (--budget < 0 || !IsSignedScalar(expr)) return kUnknown;
    const DataType dtype = GetScalarDtype(expr);
    if (const auto c = As<ConstInt>(expr)) return Checked(dtype, c->value_, c->value_);
    if (const auto var = AsVarLike(expr)) {
      const auto range = Variable(var, budget);
      return Checked(dtype, range.min_value, range.max_value);
    }
    if (const auto call = As<Call>(expr)) {
      if (const auto* widths = store_.BlockCounts(call)) {
        const auto counts = MergeSources(*widths, budget);
        if (counts.max_value > 0 && counts.max_value < kUnknown.max_value) return {0, counts.max_value - 1};
      }
      const auto bound = builtins_(expr);
      return bound.is_everything() ? Domain(dtype) : bound;
    }
    if (const auto cast = As<Cast>(expr)) {
      const auto range = Evaluate(cast->operand_, budget);
      return Checked(dtype, range.min_value, range.max_value);
    }
    if (const auto neg = As<Neg>(expr)) {
      const auto range = Evaluate(neg->operand_, budget);
      return Checked(dtype, -Wide{range.max_value}, -Wide{range.min_value});
    }
    const auto op = As<BinaryExpr>(expr);
    if (!op || !IsSignedScalar(op->left_) || !IsSignedScalar(op->right_)) return Domain(dtype);
    const auto a = Evaluate(op->left_, budget);
    const auto b = Evaluate(op->right_, budget);
    const auto domain = Domain(dtype);
    if (a.min_value < domain.min_value || a.max_value > domain.max_value || b.min_value < domain.min_value ||
        b.max_value > domain.max_value) {
      return domain;
    }
    const Wide lo = a.min_value;
    const Wide hi = a.max_value;
    switch (op->GetKind()) {
      case ObjectKind::Min:
        return {std::min(a.min_value, b.min_value), std::min(a.max_value, b.max_value)};
      case ObjectKind::Max:
        return {std::max(a.min_value, b.min_value), std::max(a.max_value, b.max_value)};
      case ObjectKind::Add:
        return Checked(dtype, lo + b.min_value, hi + b.max_value);
      case ObjectKind::Sub:
        // Independent intervals lose i < n in n - i. With 0 <= i < n the
        // difference is in [1, n], including when n is a runtime parameter.
        if (b.is_non_negative() && less_.count({AsVarLike(op->right_), AsVarLike(op->left_)})) {
          return Checked(dtype, 1, hi - b.min_value);
        }
        return Checked(dtype, lo - b.max_value, hi - b.min_value);
      case ObjectKind::Mul: {
        const auto [min, max] =
            std::minmax({lo * b.min_value, lo * b.max_value, hi * b.min_value, hi * b.max_value});
        return Checked(dtype, min, max);
      }
      default:
        return domain;
    }
  }

  const ScalarOffsetFactStore& store_;
  const scalar_offset_facts::ScalarOffsetFacts facts_;
  const std::unordered_set<const Var*>& non_ssa_scalars_;
  arith::ConstIntBoundAnalyzer builtins_;
  std::map<VarPtr, ExprPtr> conditions_;
  std::vector<VarPtr> condition_log_;
  std::map<VarPtr, Bound> bounds_;
  std::vector<std::pair<ExprPtr, Bound>> expr_bounds_;
  std::set<std::pair<VarPtr, VarPtr>> less_;
};

class PositiveExtentCollector : public IRVisitor {
 public:
  PositiveExtentCollector(const ScalarOffsetFactStore& store,
                          const std::unordered_set<const Var*>& non_ssa_scalars)
      : proof_(store, non_ssa_scalars) {}

  std::unordered_set<const Call*> Collect(const StmtPtr& body) {
    VisitStmt(body);
    std::unordered_set<const Call*> proven;
    for (const auto& [call, ok] : access_proven_) {
      if (ok) proven.insert(call);
    }
    return proven;
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    proof_.RecordCondition(op);
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    // Bounds and initial carry values execute even when the loop runs zero times,
    // so they must be checked outside the loop-body constraint scope.
    VisitExpr(op->start_);
    VisitExpr(op->stop_);
    VisitExpr(op->step_);
    for (const auto& arg : op->iter_args_) {
      if (arg && arg->initValue_) VisitExpr(arg->initValue_);
    }
    ExtentProof::Scope scope(proof_);
    const auto step = proof_.Bounds(op->step_);
    if (step.is_positive()) {
      scope.Order(op->start_, op->loop_var_, false);
      scope.Order(op->loop_var_, op->stop_, true);
    } else if (step.max_value < 0) {
      scope.Order(op->loop_var_, op->start_, false);
      scope.Order(op->stop_, op->loop_var_, true);
    }
    if (op->body_) VisitControlFlowBody(op->body_);
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    // Initial carry values and the loop condition evaluate before entering the
    // body, so only the body itself may assume `condition_` is true.
    for (const auto& arg : op->iter_args_) {
      if (arg && arg->initValue_) VisitExpr(arg->initValue_);
    }
    VisitExpr(op->condition_);
    ExtentProof::Scope scope(proof_);
    scope.Assume(op->condition_, true);
    if (op->body_) VisitControlFlowBody(op->body_);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    if (op->then_body_) {
      ExtentProof::Scope scope(proof_);
      scope.Assume(op->condition_, true);
      VisitControlFlowBody(op->then_body_);
    }
    if (op->else_body_) {
      ExtentProof::Scope scope(proof_);
      scope.Assume(op->condition_, false);
      VisitControlFlowBody(op->else_body_);
    }
  }

  // Both loop visitors already visit the initializer at loop entry.
  void VisitExpr_(const IterArgPtr&) override {}

  void VisitExpr_(const CallPtr& op) override {
    IRVisitor::VisitExpr_(op);
    const auto extents = DynamicAccessExtents(op);
    if (!extents) return;
    // Require positivity at every visited occurrence so a shared Call node
    // used in both guarded and unguarded sites keeps its guard everywhere.
    const bool ok = ProveExtents(*extents);
    auto [it, inserted] = access_proven_.try_emplace(op.get(), ok);
    if (!inserted && !ok) it->second = false;
  }

 private:
  bool ProveExtents(const AccessExtents& extents) const {
    if (!proof_.Positive(extents.primary)) return false;
    return extents.tile_view.empty() || proof_.Positive(extents.tile_view);
  }

  ExtentProof proof_;
  std::unordered_map<const Call*, bool> access_proven_;
};

}  // namespace

std::unordered_set<const Call*> CollectProvenNonEmptyAccesses(
    const FunctionPtr& function, const ProgramPtr& program,
    std::shared_ptr<scalar_offset_facts::ScalarOffsetFactStore>& facts) {
  if (!function || !function->body_) return {};
  FunctionPreScan scan;
  scan.Scan(function);
  if (!scan.has_dynamic_access) return {};
  if (!facts) facts = std::make_shared<ScalarOffsetFactStore>(program);
  return PositiveExtentCollector(*facts, scan.non_ssa_scalars).Collect(function->body_);
}

}  // namespace pypto::ir
