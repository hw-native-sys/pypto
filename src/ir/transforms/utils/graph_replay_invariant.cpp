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

#include "pypto/ir/transforms/utils/graph_replay_invariant.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/arith/int_operator.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/alloc_batching.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace graph_replay {
namespace {

// This proof cannot succeed with more roots than a Graph can accept as tensor
// arguments. Bound each union to keep the caller scan linear in the IR size.
constexpr size_t kMaxGraphTensorRoots = 128;

void MergeProof(std::optional<std::vector<const Var*>>& lhs,
                const std::optional<std::vector<const Var*>>& rhs) {
  if (!lhs || !rhs) {
    lhs.reset();
    return;
  }
  if (rhs->empty()) return;
  std::vector<const Var*> merged;
  std::set_union(lhs->begin(), lhs->end(), rhs->begin(), rhs->end(), std::back_inserter(merged),
                 std::less<const Var*>{});
  if (merged.size() > kMaxGraphTensorRoots) {
    lhs.reset();
  } else {
    lhs = std::move(merged);
  }
}

}  // namespace

namespace {

/// True when @p op's induction variable takes the same values on every call.
///
/// The same three constants `StaticTripCount` needs, for the same reason: a
/// bound that reads a runtime value makes the sequence — and therefore each
/// iteration's baked-in literal — differ between calls. A zero step is a
/// malformed loop rather than an invariant one, so it is excluded too.
[[nodiscard]] bool HasConstantBounds(const ForStmtPtr& op) {
  auto start = As<ConstInt>(op->start_);
  auto stop = As<ConstInt>(op->stop_);
  auto step = As<ConstInt>(op->step_);
  return start != nullptr && stop != nullptr && step != nullptr && step->value_ != 0;
}

}  // namespace

bool IsTaskIdScalar(const TypePtr& type) {
  auto scalar = As<ScalarType>(type);
  return scalar != nullptr && scalar->dtype_ == DataType::TASK_ID;
}

bool IsResourceCountQuery(const CallPtr& call) {
  return call && call->args_.empty() &&
         (IsOp(call, "system.available_cluster_count") || IsOp(call, "system.available_aiv_count"));
}

namespace {

// Substitution and emission visit the expanded tree even when two uses share
// one SSA binding. Count both uses before substituting so depth cannot turn a
// linear chain of assignments into exponential work.
constexpr size_t kMaxExpandedWidthNodes = 4096;
constexpr size_t kOversizedWidth = kMaxExpandedWidthNodes + 1;

template <typename Visitor>
void VisitBoundaryDimensionBindings(const FunctionPtr& func, Visitor visitor) {
  // Match GenerateDynamicDimDefs: a scalar or local declaration occupies its
  // emitted name before tensor parameter extents are considered in order.
  std::unordered_set<std::string> occupied;
  for (const auto& param : func->params_) {
    if (!AsTensorTypeLike(param->GetType())) {
      occupied.insert(auto_name::GetCompatibleBaseName(param->name_hint_));
    }
  }
  var_collectors::VarDefUseCollector definitions;
  if (func->body_) definitions.VisitStmt(func->body_);
  for (const auto* var : definitions.var_defs) {
    occupied.insert(auto_name::GetCompatibleBaseName(var->name_hint_));
  }
  for (const auto& param : func->params_) {
    const auto tensor = AsTensorTypeLike(param->GetType());
    if (!tensor) continue;
    for (size_t axis = 0; axis < tensor->shape_.size(); ++axis) {
      const auto symbol = As<Var>(tensor->shape_[axis]);
      if (!symbol) continue;
      const auto name = auto_name::GetCompatibleBaseName(symbol->name_hint_);
      // Even an unselected descriptor claims the first binding of this name.
      if (occupied.insert(name).second) visitor(param, symbol, axis);
    }
  }
}

template <typename Evaluate>
std::optional<WidthRange> RangeFromCorners(WidthRange a, WidthRange b, Evaluate evaluate) {
  WidthRange result{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min()};
  for (int64_t lhs : std::array{a.min, a.max}) {
    for (int64_t rhs : std::array{b.min, b.max}) {
      const auto value = evaluate(lhs, rhs);
      if (!value) return std::nullopt;
      result.min = std::min(result.min, *value);
      result.max = std::max(result.max, *value);
    }
  }
  return result;
}

std::optional<WidthRange> GetBinaryWidthRange(ObjectKind kind, WidthRange a, WidthRange b) {
  switch (kind) {
    case ObjectKind::Min:
    case ObjectKind::Max: {
      const bool is_min = kind == ObjectKind::Min;
      // Non-overlapping intervals prove which operand is selected on every run.
      // Equal query identities also prove the result when their intervals overlap.
      if (a.full_count && (a.full_count == b.full_count || (is_min ? a.max <= b.min : a.min >= b.max))) {
        return a;
      }
      if (b.full_count && (is_min ? b.max <= a.min : b.min >= a.max)) return b;
      if (is_min) return WidthRange{std::min(a.min, b.min), std::min(a.max, b.max)};
      return WidthRange{std::max(a.min, b.min), std::max(a.max, b.max)};
    }
    case ObjectKind::Add:
      if (arith::AddWouldOverflow(a.min, b.min) || arith::AddWouldOverflow(a.max, b.max)) return std::nullopt;
      return WidthRange{a.min + b.min, a.max + b.max};
    case ObjectKind::Sub:
      if (arith::SubWouldOverflow(a.min, b.max) || arith::SubWouldOverflow(a.max, b.min)) return std::nullopt;
      return WidthRange{a.min - b.max, a.max - b.min};
    case ObjectKind::Mul:
      return RangeFromCorners(a, b, [](int64_t x, int64_t y) -> std::optional<int64_t> {
        if (arith::MulWouldOverflow(x, y)) return std::nullopt;
        return x * y;
      });
    case ObjectKind::FloorDiv:
    case ObjectKind::FloorMod:
      // Host codegen emits C++ division and remainder. In this domain they
      // agree with floor arithmetic, and division cannot trap.
      if (a.min < 0 || b.min <= 0) return std::nullopt;
      if (kind == ObjectKind::FloorMod) return WidthRange{0, std::min(a.max, b.max - 1)};
      return RangeFromCorners(a, b,
                              [](int64_t x, int64_t y) { return std::optional(arith::floordiv(x, y)); });
    default:
      return std::nullopt;
  }
}

using WidthRangeCache = std::unordered_map<const Expr*, std::optional<WidthRange>>;

std::optional<WidthRange> GetCachedWidthRange(const ExprPtr& expr, WidthRangeCache& ranges);

std::optional<WidthRange> ComputeWidthRange(const ExprPtr& expr, WidthRangeCache& ranges) {
  if (!expr) return std::nullopt;
  const auto scalar = As<ScalarType>(expr->GetType());
  if (!scalar || !(scalar->dtype_.IsInt() || scalar->dtype_ == DataType::INDEX)) return std::nullopt;
  std::optional<WidthRange> range;
  if (auto value = As<ConstInt>(expr)) {
    range = WidthRange{value->value_, value->value_};
  } else if (auto query = As<Call>(expr); IsResourceCountQuery(query)) {
    int64_t max = std::numeric_limits<int32_t>::max();
    const auto core = IsOp(query, "system.available_aiv_count") ? CoreType::VECTOR : CoreType::CUBE;
    if (backend::BackendConfig::IsConfigured()) {
      const auto count = backend::GetBackend()->GetCoreCount(core);
      if (count > 0) max = count;
    }
    range = WidthRange{1, max, core};
  } else if (auto binary = As<BinaryExpr>(expr)) {
    auto left = GetCachedWidthRange(binary->left_, ranges);
    auto right = GetCachedWidthRange(binary->right_, ranges);
    if (!left || !right) return std::nullopt;
    // Host codegen emits std::min<T>/std::max<T>, converting both operands to T
    // before comparing. A conversion that changes either operand invalidates the proof.
    if (As<Min>(expr) || As<Max>(expr)) {
      if (!arith::detail::ConstIntFitsDtype(std::min(left->min, right->min), scalar->dtype_) ||
          !arith::detail::ConstIntFitsDtype(std::max(left->max, right->max), scalar->dtype_)) {
        return std::nullopt;
      }
    }
    range = GetBinaryWidthRange(expr->GetKind(), *left, *right);
  } else if (auto cast = As<Cast>(expr)) {
    range = GetCachedWidthRange(cast->operand_, ranges);
  } else if (auto neg = As<Neg>(expr)) {
    auto operand = GetCachedWidthRange(neg->operand_, ranges);
    if (operand && operand->min != std::numeric_limits<int64_t>::min()) {
      range = WidthRange{-operand->max, -operand->min};
    }
  }
  if (!range || !arith::detail::ConstIntFitsDtype(range->min, scalar->dtype_) ||
      !arith::detail::ConstIntFitsDtype(range->max, scalar->dtype_)) {
    return std::nullopt;
  }
  return range;
}

std::optional<WidthRange> GetCachedWidthRange(const ExprPtr& expr, WidthRangeCache& ranges) {
  if (auto it = ranges.find(expr.get()); it != ranges.end()) {
    return it->second;
  }
  auto range = ComputeWidthRange(expr, ranges);
  ranges.emplace(expr.get(), range);
  return range;
}

}  // namespace

std::optional<WidthRange> GetSafeWidthRange(const ExprPtr& expr) {
  WidthRangeCache ranges;
  return GetCachedWidthRange(expr, ranges);
}

bool IsSafePositiveLaunchWidth(const ExprPtr& width) {
  auto range = GetSafeWidthRange(width);
  return range && range->min > 0 && range->max <= std::numeric_limits<int32_t>::max();
}

std::unordered_set<const Var*> CollectConfigKeyableScalarParams(const FunctionPtr& graph_func) {
  std::unordered_set<const Var*> result;
  if (!graph_func) return result;
  for (const auto& param : graph_func->params_) {
    if (!param) continue;
    const auto scalar = As<ScalarType>(param->GetType());
    if (!scalar || IsTaskIdScalar(param->GetType())) continue;
    const auto dtype = scalar->dtype_;
    if (dtype == DataType::BOOL || dtype.IsInt() || dtype == DataType::INDEX || dtype == DataType::FP32) {
      result.insert(param.get());
    }
  }
  return result;
}

bool IsRenderableGraphCoreNum(const ExprPtr& expr,
                              const std::function<bool(const ExprPtr&)>& is_positive_divisor) {
  WidthRangeCache ranges;
  const auto check = [&](const auto& recurse, const ExprPtr& node) -> bool {
    if (!node) return false;
    const auto scalar = As<ScalarType>(node->GetType());
    if (!scalar || !(scalar->dtype_.IsInt() || scalar->dtype_ == DataType::INDEX)) return false;
    if (As<ConstInt>(node) || AsVarLike(node)) return true;
    if (auto call = As<Call>(node)) {
      if (IsResourceCountQuery(call)) return true;
      return IsOp(call, "tensor.dim") && call->args_.size() == 2 && AsVarLike(call->args_[0]) != nullptr &&
             As<ConstInt>(call->args_[1]) != nullptr;
    }
    // Keep this set aligned with the integer expressions emitted by CodegenBase.
    switch (node->GetKind()) {
      case ObjectKind::Add:
      case ObjectKind::Sub:
      case ObjectKind::Mul:
      case ObjectKind::Min:
      case ObjectKind::Max: {
        auto binary = As<BinaryExpr>(node);
        return recurse(recurse, binary->left_) && recurse(recurse, binary->right_);
      }
      case ObjectKind::FloorDiv:
      case ObjectKind::FloorMod: {
        // A positive divisor rules out division by zero and INT_MIN / -1.
        // Both operands must also be safe to evaluate, even if their result is known positive.
        auto binary = As<BinaryExpr>(node);
        const auto divisor = As<ConstInt>(binary->right_);
        if ((divisor && divisor->value_ > 0) ||
            (is_positive_divisor && is_positive_divisor(binary->right_))) {
          return recurse(recurse, binary->left_) && recurse(recurse, binary->right_);
        }
        return GetCachedWidthRange(node, ranges).has_value();
      }
      case ObjectKind::Neg:
      case ObjectKind::Cast:
        return recurse(recurse, As<UnaryExpr>(node)->operand_);
      default:
        return false;
    }
  };
  return check(check, expr);
}

bool ResourceCountResolver::CollectWidthOperands(const ExprPtr& expr, const WidthBindings& bindings,
                                                 std::unordered_map<const Var*, ExprPtr>& used, size_t& nodes,
                                                 bool allow_boundary_inputs) {
  if (auto var = AsVarLike(expr)) {
    auto it = bindings.find(var.get());
    if (it == bindings.end()) return false;
    nodes = std::min(kOversizedWidth, nodes + it->second.expanded_nodes);
    if (it->second.expr) used.try_emplace(var.get(), it->second.expr);
    return true;
  }
  nodes = std::min(kOversizedWidth, nodes + 1);
  if (As<ConstInt>(expr) || IsResourceCountQuery(As<Call>(expr))) return true;
  if (auto call = As<Call>(expr); allow_boundary_inputs && call && IsOp(call, "tensor.dim")) {
    if (call->args_.size() != 2 || !As<ConstInt>(call->args_[1]) || !AsVarLike(call->args_[0]) ||
        !AsTensorTypeLike(call->args_[0]->GetType())) {
      return false;
    }
    return CollectWidthOperands(call->args_[0], bindings, used, nodes, allow_boundary_inputs);
  }
  // Only arithmetic that Host orchestration can emit may be frozen.
  auto type = As<ScalarType>(expr->GetType());
  if (!type || !(type->dtype_.IsInt() || type->dtype_ == DataType::INDEX)) return false;
  if (As<Add>(expr) || As<Sub>(expr) || As<Mul>(expr) || As<FloorDiv>(expr) || As<FloorMod>(expr) ||
      As<Min>(expr) || As<Max>(expr)) {
    auto binary = As<BinaryExpr>(expr);
    return CollectWidthOperands(binary->left_, bindings, used, nodes, allow_boundary_inputs) &&
           CollectWidthOperands(binary->right_, bindings, used, nodes, allow_boundary_inputs);
  }
  if (As<Cast>(expr) || As<Neg>(expr)) {
    return CollectWidthOperands(As<UnaryExpr>(expr)->operand_, bindings, used, nodes, allow_boundary_inputs);
  }
  return false;
}

ResourceCountResolver::WidthBinding ResourceCountResolver::ExpandWidth(const ExprPtr& expr,
                                                                       const WidthBindings& bindings,
                                                                       bool allow_boundary_inputs) {
  std::unordered_map<const Var*, ExprPtr> used;
  size_t nodes = 0;
  if (!CollectWidthOperands(expr, bindings, used, nodes, allow_boundary_inputs)) return {};
  if (nodes > kMaxExpandedWidthNodes) return {nullptr, nodes};
  if (used.empty()) return {expr, nodes};
  // Each entry in `used` is already expanded in terms of terminal leaves
  // (literals, resource queries, boundary params, or `tensor.dim(tensor, axis)`).
  // Substitute in one non-recursive pass over `expr` without walking into
  // tensor shape types: this stays O(|expr|) (never scanning `bindings`) and
  // avoids recursing back into a boundary tensor's own dynamic-extent symbol.
  class WidthSubstituter : public IRMutator {
   public:
    explicit WidthSubstituter(const std::unordered_map<const Var*, ExprPtr>& used) : used_(used) {}

   protected:
    ExprPtr VisitExpr_(const VarPtr& op) override {
      auto it = used_.find(op.get());
      return it == used_.end() ? op : it->second;
    }

   private:
    const std::unordered_map<const Var*, ExprPtr>& used_;
  };
  WidthSubstituter substituter(used);
  return {substituter.VisitExpr(expr), nodes};
}

ExprPtr ResourceCountResolver::Resolve(const ExprPtr& expr, const FunctionPtr& caller,
                                       const FunctionPtr& callee, bool* too_large) const {
  // An outlined launch wrapper can own the SSA binding instead of the caller.
  auto width = ResolveIn(expr, caller);
  if (width.expanded_nodes == 0 && caller != callee) width = ResolveIn(expr, callee);
  if (too_large) *too_large = width.expanded_nodes > kMaxExpandedWidthNodes;
  return width.expr;
}

ExprPtr ResourceCountResolver::ResolveGraphWidth(const ExprPtr& expr, const FunctionPtr& graph) const {
  auto width = ResolveIn(expr, graph, /*allow_boundary_inputs=*/true);
  return IsRenderableGraphCoreNum(width.expr) ? width.expr : nullptr;
}

ResourceCountResolver::WidthBinding ResourceCountResolver::ResolveIn(const ExprPtr& expr,
                                                                     const FunctionPtr& func,
                                                                     bool allow_boundary_inputs) const {
  if (!expr) return {};
  if (IsResourceCountQuery(As<Call>(expr)) || As<ConstInt>(expr)) return {expr, 1};
  if (!func || !func->body_) return {};
  auto& cache = allow_boundary_inputs ? graph_widths_ : widths_;
  auto found = cache.find(func.get());
  if (found == cache.end()) {
    class Collector : public IRVisitor {
     public:
      explicit Collector(bool allow_boundary_inputs) : allow_boundary_inputs_(allow_boundary_inputs) {}

      WidthBindings widths;

     protected:
      void VisitStmt_(const AssignStmtPtr& op) override {
        if (auto closed = ExpandWidth(op->value_, widths, allow_boundary_inputs_);
            closed.expanded_nodes != 0) {
          widths.emplace(op->var_.get(), std::move(closed));
        }
        IRVisitor::VisitStmt_(op);
      }

     private:
      bool allow_boundary_inputs_;
    } collector(allow_boundary_inputs);
    if (allow_boundary_inputs) {
      auto keyable = CollectConfigKeyableScalarParams(func);
      for (const auto& param : func->params_) {
        if (keyable.count(param.get()) != 0 || AsTensorTypeLike(param->GetType())) {
          collector.widths.emplace(param.get(), WidthBinding{param, 1});
        }
      }
      auto dim_op = OpRegistry::GetInstance().GetOp("tensor.dim");
      VisitBoundaryDimensionBindings(func, [&](const VarPtr& tensor, const VarPtr& symbol, size_t axis) {
        auto index = std::make_shared<ConstInt>(static_cast<int64_t>(axis), DataType::INDEX, symbol->span_);
        auto dim = std::make_shared<Call>(dim_op, std::vector<ExprPtr>{tensor, index}, symbol->GetType(),
                                          symbol->span_);
        collector.widths.emplace(symbol.get(), WidthBinding{dim, 3});
      });
    }
    collector.VisitStmt(func->body_);
    found = cache.emplace(func.get(), std::move(collector.widths)).first;
  }
  return ExpandWidth(expr, found->second, allow_boundary_inputs);
}

ReplayInvariantSet::ReplayInvariantSet(const FunctionPtr& graph_func,
                                       const std::unordered_set<const Var*>& proven_fixed_scalar_params) {
  if (!graph_func) return;
  for (const auto& param : graph_func->params_) {
    // A parameter is its own boundary root. Scalar parameters are deliberately
    // *not* seeded into `invariant_` — see the class comment.
    if (param && AsTensorTypeLike(param->GetType())) boundary_tensors_.try_emplace(param.get());
    if (param && As<ScalarType>(param->GetType()) != nullptr && !IsTaskIdScalar(param->GetType()) &&
        proven_fixed_scalar_params.count(param.get()) != 0) {
      invariant_.try_emplace(param.get());
    }
  }
}

void ReplayInvariantSet::SeedBoundaryDimensionSymbols(const FunctionPtr& func) {
  if (!func) return;
  VisitBoundaryDimensionBindings(func, [this](const VarPtr& tensor, const VarPtr& symbol, size_t) {
    auto root = boundary_tensors_.find(tensor.get());
    if (root != boundary_tensors_.end()) invariant_.try_emplace(symbol.get(), root->second);
  });
}

void ReplayInvariantSet::TrackTensorAlias(const AssignStmtPtr& op, const ProgramPtr& program,
                                          std::unordered_map<const Var*, CallPtr>& tuple_results,
                                          ReturnMaps& return_maps) {
  auto var = AsVarLike(op->var_);
  if (!var) return;
  if (program && As<TupleType>(op->value_->GetType()) != nullptr) {
    if (auto call_like = transform_utils::AsCallOrSubmitView(op->value_)) {
      tuple_results[var.get()] = call_like;
      return;
    }
  }
  if (!AsTensorTypeLike(var->GetType())) return;
  auto aliased = AsVarLike(op->value_);
  if (aliased) {
    auto it = fixed_local_axes_.find(aliased.get());
    const auto source_type = AsTensorTypeLike(aliased->GetType());
    const auto target_type = AsTensorTypeLike(var->GetType());
    if (it != fixed_local_axes_.end() && source_type && target_type &&
        source_type->shape_.size() == target_type->shape_.size()) {
      std::vector<Proof> axes(it->second.size());
      for (size_t i = 0; i < axes.size(); ++i) {
        if (structural_equal(source_type->shape_[i], target_type->shape_[i])) axes[i] = it->second[i];
      }
      fixed_local_axes_[var.get()] = std::move(axes);
    }
  }
  auto create = As<Call>(op->value_);
  if (create && IsOp(create, "tensor.create") && !alloc_batching::IsInjectedGMPipeCreateVar(var)) {
    const auto type = As<TensorType>(create->GetType());
    // Normalized zero-argument creates allocate from TensorType::shape_ (the
    // orchestration emitter's source of truth). Frontend tuple-shaped creates
    // must agree with that same shape; a forged result type cannot hide data.
    const auto assigned_type = As<TensorType>(var->GetType());
    bool consistent = type && assigned_type && type->shape_.size() == assigned_type->shape_.size();
    if (consistent) {
      for (size_t i = 0; i < type->shape_.size(); ++i) {
        consistent = consistent && structural_equal(type->shape_[i], assigned_type->shape_[i]);
      }
    }
    if (!create->args_.empty()) {
      const auto shape = create->args_.size() == 1 ? As<MakeTuple>(create->args_[0]) : nullptr;
      consistent = consistent && shape && shape->elements_.size() == type->shape_.size();
      if (consistent) {
        for (size_t i = 0; i < type->shape_.size(); ++i) {
          consistent = consistent && structural_equal(shape->elements_[i], type->shape_[i]);
        }
      }
    }
    if (consistent) {
      std::vector<Proof> axes;
      for (const auto& extent : type->shape_) axes.push_back(ProveExpr(extent));
      fixed_local_axes_[var.get()] = std::move(axes);
    }
  }
  if (aliased) {
    auto root = boundary_tensors_.find(aliased.get());
    const auto source_type = AsTensorTypeLike(aliased->GetType());
    const auto target_type = AsTensorTypeLike(var->GetType());
    if (root != boundary_tensors_.end() && source_type && target_type &&
        source_type->shape_.size() == target_type->shape_.size() &&
        std::equal(source_type->shape_.begin(), source_type->shape_.end(), target_type->shape_.begin(),
                   [](const auto& lhs, const auto& rhs) {
                     return structural_equal(lhs, rhs, /*enable_auto_mapping=*/false);
                   })) {
      boundary_tensors_.try_emplace(var.get(), root->second);
      return;
    }
  }

  // An in-place kernel writeback rebinds the same boundary tensor to a fresh
  // SSA name with identical shape; inherit its boundary dim proof.
  if (program) {
    auto inherit_from_call = [&](const CallPtr& wb_call, size_t return_pos) -> bool {
      auto gv = As<GlobalVar>(wb_call->op_);
      if (!gv) return false;
      auto callee = program->GetFunction(gv->name_);
      if (!callee) return false;
      auto [it, inserted] = return_maps.try_emplace(callee.get());
      if (inserted) it->second = return_lineage::ExplicitReturnedParamIndices(callee);
      const auto& ret_map = it->second;
      if (return_pos >= ret_map.size() || !ret_map[return_pos].has_value()) return false;
      auto source = AsVarLike(transform_utils::CallerSuppliedArg(wb_call, callee, *ret_map[return_pos]));
      if (!source) return false;
      const auto source_type = AsTensorTypeLike(source->GetType());
      const auto target_type = AsTensorTypeLike(var->GetType());
      if (!source_type || !target_type || source_type->shape_.size() != target_type->shape_.size() ||
          !std::equal(source_type->shape_.begin(), source_type->shape_.end(), target_type->shape_.begin(),
                      [](const auto& lhs, const auto& rhs) {
                        return structural_equal(lhs, rhs, /*enable_auto_mapping=*/false);
                      })) {
        return false;
      }
      bool inherited = false;
      if (auto root = boundary_tensors_.find(source.get()); root != boundary_tensors_.end()) {
        boundary_tensors_.try_emplace(var.get(), root->second);
        inherited = true;
      }
      if (auto axes_it = fixed_local_axes_.find(source.get()); axes_it != fixed_local_axes_.end()) {
        fixed_local_axes_.try_emplace(var.get(), axes_it->second);
        inherited = true;
      }
      return inherited;
    };
    if (auto call_like = transform_utils::AsCallOrSubmitView(op->value_)) {
      if (inherit_from_call(call_like, 0)) return;
    } else if (auto element = As<TupleGetItemExpr>(op->value_)) {
      auto tuple_var = AsVarLike(element->tuple_);
      auto it = tuple_var ? tuple_results.find(tuple_var.get()) : tuple_results.end();
      if (it != tuple_results.end() && element->index_ >= 0 &&
          inherit_from_call(it->second, static_cast<size_t>(element->index_))) {
        return;
      }
    }
  }

  // A metadata-only view does not read tensor contents. Its dimensions can be
  // recorded only after its boundary source, every shape/offset operand and
  // every resulting extent are proved invariant in SSA definition order.
  // In particular a fixed shape does not bless a data-dependent offset.
  auto call = As<Call>(op->value_);
  if (!call || !(IsOp(call, "tensor.slice") || IsOp(call, "tensor.reshape") || IsOp(call, "tensor.view")) ||
      call->args_.empty()) {
    return;
  }
  auto source = AsVarLike(call->args_.front());
  auto root = boundary_tensors_.find(source.get());
  if (root == boundary_tensors_.end()) return;
  Proof proof = root->second;
  for (size_t i = 1; i < call->args_.size(); ++i) MergeProof(proof, ProveExpr(call->args_[i]));
  const auto tensor = AsTensorTypeLike(var->GetType());
  for (const auto& extent : tensor->shape_) MergeProof(proof, ProveExpr(extent));
  // A view proof describes shape, not address, contents or descriptor equality.
  if (proof) boundary_tensors_.try_emplace(var.get(), std::move(*proof));
}

void ReplayInvariantSet::Collect(const StmtPtr& body, bool include_constant_trip_indices,
                                 const ProgramPtr& program) {
  if (!body) return;

  class Collector : public IRVisitor {
   public:
    Collector(ReplayInvariantSet* owner, bool include_indices, const ProgramPtr& program)
        : owner_(owner), include_indices_(include_indices), program_(program) {}

   protected:
    void VisitStmt_(const ForStmtPtr& op) override {
      // Recorded *before* descending, so the body sees its own induction
      // variable as invariant.
      if (include_indices_ && HasConstantBounds(op) && op->loop_var_) {
        owner_->invariant_.try_emplace(op->loop_var_.get());
      }
      IRVisitor::VisitStmt_(op);
    }

    void VisitStmt_(const IfStmtPtr& op) override {
      IRVisitor::VisitStmt_(op);
      // A fixed metadata decision and fixed incoming scalar values select the
      // same value on replay. Runtime scalars and tensor contents stay excluded.
      auto condition = owner_->ProveExpr(op->condition_);
      if (!condition || !op->HasElse()) return;
      auto then_yield = op->then_body_;
      auto else_yield = op->else_body_;
      if (!then_yield || !else_yield || then_yield->yield_values_.size() != op->return_vars_.size() ||
          else_yield->yield_values_.size() != op->return_vars_.size()) {
        return;
      }
      for (size_t i = 0; i < op->return_vars_.size(); ++i) {
        auto var = AsVarLike(op->return_vars_[i]);
        if (!var) continue;
        if (As<ScalarType>(var->GetType()) && !IsTaskIdScalar(var->GetType())) {
          auto proof = condition;
          MergeProof(proof, owner_->ProveExpr(then_yield->yield_values_[i]));
          MergeProof(proof, owner_->ProveExpr(else_yield->yield_values_[i]));
          if (proof) owner_->invariant_.try_emplace(var.get(), std::move(*proof));
          continue;
        }
        const auto target_type = AsTensorTypeLike(var->GetType());
        if (!target_type) continue;
        auto then_var = AsVarLike(then_yield->yield_values_[i]);
        auto else_var = AsVarLike(else_yield->yield_values_[i]);
        if (!then_var || !else_var) continue;
        const auto then_type = AsTensorTypeLike(then_var->GetType());
        const auto else_type = AsTensorTypeLike(else_var->GetType());
        if (!then_type || !else_type || then_type->shape_.size() != target_type->shape_.size() ||
            else_type->shape_.size() != target_type->shape_.size()) {
          continue;
        }
        auto shapes_match = [&](const auto& branch_type) {
          return std::equal(branch_type->shape_.begin(), branch_type->shape_.end(),
                            target_type->shape_.begin(), [](const auto& lhs, const auto& rhs) {
                              return structural_equal(lhs, rhs, /*enable_auto_mapping=*/false);
                            });
        };
        if (!shapes_match(then_type) || !shapes_match(else_type)) continue;
        auto then_bt = owner_->boundary_tensors_.find(then_var.get());
        auto else_bt = owner_->boundary_tensors_.find(else_var.get());
        if (then_bt != owner_->boundary_tensors_.end() && else_bt != owner_->boundary_tensors_.end()) {
          Proof proof = condition;
          MergeProof(proof, Proof{then_bt->second});
          MergeProof(proof, Proof{else_bt->second});
          if (proof) owner_->boundary_tensors_.try_emplace(var.get(), std::move(*proof));
        }
        auto then_la = owner_->fixed_local_axes_.find(then_var.get());
        auto else_la = owner_->fixed_local_axes_.find(else_var.get());
        if (then_la != owner_->fixed_local_axes_.end() && else_la != owner_->fixed_local_axes_.end() &&
            then_la->second.size() == target_type->shape_.size() &&
            else_la->second.size() == target_type->shape_.size()) {
          std::vector<Proof> axes(target_type->shape_.size());
          for (size_t a = 0; a < axes.size(); ++a) {
            Proof proof = condition;
            MergeProof(proof, then_la->second[a]);
            MergeProof(proof, else_la->second[a]);
            axes[a] = std::move(proof);
          }
          owner_->fixed_local_axes_[var.get()] = std::move(axes);
        }
      }
    }

    void VisitStmt_(const AssignStmtPtr& op) override {
      IRVisitor::VisitStmt_(op);
      owner_->TrackTensorAlias(op, program_, tuple_results_, return_maps_);
      auto var = AsVarLike(op->var_);
      if (!var || As<ScalarType>(var->GetType()) == nullptr) return;
      if (auto proof = owner_->ProveExpr(op->value_)) {
        owner_->invariant_.try_emplace(var.get(), std::move(*proof));
      }
    }

   private:
    ReplayInvariantSet* owner_;
    bool include_indices_;
    const ProgramPtr& program_;
    std::unordered_map<const Var*, CallPtr> tuple_results_;
    // The program is fixed for this collection. Each callee body is scanned at most once.
    ReturnMaps return_maps_;
  };

  Collector collector(this, include_constant_trip_indices, program);
  collector.VisitStmt(body);
}

ReplayInvariantSet::FixedScalarIndex ReplayInvariantSet::IndexFixedScalarsFromCallSites(
    const ProgramPtr& program) {
  if (!program) return {};
  std::unordered_map<std::string, FunctionPtr> graphs;
  for (const auto& [name, func] : program->functions_) {
    if (func && func->func_type_ == FunctionType::Graph) graphs.emplace(func->name_, func);
  }
  if (graphs.empty()) return {};

  // Index sites once, then walk each caller once in SSA definition order.
  // Candidate roots can come from different sites. Every root in a proof must
  // still be present in the actual tensor arguments of the current site.
  struct Site {
    FunctionPtr graph;
    const std::vector<ExprPtr>* args;
  };
  class Calls : public IRVisitor {
   public:
    explicit Calls(const std::unordered_map<std::string, FunctionPtr>& graphs) : graphs_(graphs) {}
    std::vector<Site> sites;

   protected:
    void VisitExpr_(const CallPtr& call) override {
      Record(call->op_, call->args_);
      IRVisitor::VisitExpr_(call);
    }
    void VisitExpr_(const SubmitPtr& submit) override {
      Record(submit->op_, submit->args_);
      IRVisitor::VisitExpr_(submit);
    }

   private:
    void Record(const OpPtr& op, const std::vector<ExprPtr>& args) {
      auto name = As<GlobalVar>(op);
      if (!name) return;
      auto it = graphs_.find(name->name_);
      if (it != graphs_.end()) sites.push_back({it->second, &args});
    }
    const std::unordered_map<std::string, FunctionPtr>& graphs_;
  };

  auto tensor_args = [](const Site& site, const auto& visit) {
    for (size_t i = 0; i < site.args->size() && i < site.graph->params_.size(); ++i) {
      if (!AsTensorTypeLike(site.graph->params_[i]->GetType())) continue;
      auto tensor = AsVarLike((*site.args)[i]);
      if (tensor && AsTensorTypeLike(tensor->GetType())) visit(tensor.get());
    }
  };

  std::unordered_map<const Function*, std::unordered_map<const Var*, bool>> fixed;
  std::unordered_set<const Function*> invalid_arity;
  for (const auto& [name, caller] : program->functions_) {
    if (!caller || !caller->body_) continue;
    Calls calls(graphs);
    calls.VisitStmt(caller->body_);
    if (calls.sites.empty()) continue;

    ReplayInvariantSet proof(nullptr);
    for (const auto& site : calls.sites) {
      tensor_args(site,
                  [&](const Var* tensor) { proof.boundary_tensors_.try_emplace(tensor, Roots{tensor}); });
    }
    proof.SeedBoundaryDimensionSymbols(caller);
    // An induction variable in the caller may change between Graph calls.
    proof.Collect(caller->body_, /*include_constant_trip_indices=*/false, program);

    for (const auto& site : calls.sites) {
      const auto* graph = site.graph.get();
      if (site.args->size() != graph->params_.size()) {
        invalid_arity.insert(graph);
        continue;
      }
      std::unordered_set<const Var*> actual_tensors;
      tensor_args(site, [&](const Var* tensor) { actual_tensors.insert(tensor); });
      for (size_t i = 0; i < site.graph->params_.size(); ++i) {
        const auto& param = site.graph->params_[i];
        if (!As<ScalarType>(param->GetType()) || IsTaskIdScalar(param->GetType())) continue;
        auto& all_sites = fixed[graph].try_emplace(param.get(), true).first->second;
        if (!all_sites) continue;
        auto roots = proof.ProveExpr((*site.args)[i]);
        all_sites = roots && std::all_of(roots->begin(), roots->end(),
                                         [&](const Var* root) { return actual_tensors.count(root) != 0; });
      }
    }
  }
  FixedScalarIndex result;
  // Keep traversal in program and signature order. Pointer identity is
  // only used for lookup, never to decide which function or parameter is next.
  for (const auto& [gvar, graph] : program->functions_) {
    if (invalid_arity.count(graph.get()) != 0) continue;
    const auto params = fixed.find(graph.get());
    if (params == fixed.end()) continue;
    for (const auto& param : graph->params_) {
      const auto all_sites = params->second.find(param.get());
      if (all_sites != params->second.end() && all_sites->second) result[graph.get()].insert(param.get());
    }
  }
  return result;
}

const std::unordered_set<const Var*>& ReplayInvariantSet::FixedScalarsForGraph(const FixedScalarIndex& index,
                                                                               const FunctionPtr& graph) {
  static const std::unordered_set<const Var*> empty;
  auto it = index.find(graph.get());
  return it == index.end() ? empty : it->second;
}

bool ReplayInvariantSet::IsBoundaryDimRead(const CallPtr& call) const {
  return ProveDimRead(call).has_value();
}

ReplayInvariantSet::Proof ReplayInvariantSet::ProveDimRead(const CallPtr& call) const {
  if (!call || !IsOp(call, "tensor.dim") || call->args_.size() != 2) return std::nullopt;
  auto source = AsVarLike(call->args_[0]);
  // Only a literal axis selects the same extent at every replay.
  const auto axis_expr = As<ConstInt>(call->args_[1]);
  const auto type = source ? AsTensorTypeLike(source->GetType()) : nullptr;
  if (!source || !axis_expr || !type) return std::nullopt;
  const auto rank = static_cast<int64_t>(type->shape_.size());
  const int64_t axis = axis_expr->value_ < 0 ? axis_expr->value_ + rank : axis_expr->value_;
  if (axis < 0 || axis >= rank) return std::nullopt;
  auto root = boundary_tensors_.find(source.get());
  if (root != boundary_tensors_.end()) return root->second;
  auto local = fixed_local_axes_.find(source.get());
  return local == fixed_local_axes_.end() ? std::nullopt : local->second[axis];
}

bool ReplayInvariantSet::IsInvariant(const ExprPtr& expr) const { return ProveExpr(expr).has_value(); }

ReplayInvariantSet::Proof ReplayInvariantSet::ProveExpr(const ExprPtr& expr) const {
  if (!expr) return std::nullopt;

  // Visit all scalar/tuple operands. Calls are opaque except for proved
  // descriptor reads, whose tensor operand is not itself a scalar fact.
  class Checker : public IRVisitor {
   public:
    explicit Checker(const ReplayInvariantSet& owner) : owner_(owner) {}
    Proof proof = Roots{};

   protected:
    void VisitExpr_(const CallPtr& op) override {
      if (IsResourceCountQuery(op)) return;
      MergeProof(proof, owner_.ProveDimRead(op));
    }
    void VisitExpr_(const SubmitPtr& op) override { proof.reset(); }
    void VisitVarLike_(const VarPtr& op) override {
      auto fact = owner_.invariant_.find(op.get());
      if (fact == owner_.invariant_.end()) {
        proof.reset();
      } else if (proof) {
        MergeProof(proof, fact->second);
      }
    }

   private:
    const ReplayInvariantSet& owner_;
  };
  Checker checker(*this);
  checker.VisitExpr(expr);
  return checker.proof;
}

std::vector<BoundaryDimensionBinding> CollectBoundaryDimensionBindings(const FunctionPtr& func) {
  std::vector<BoundaryDimensionBinding> bindings;
  if (!func) return bindings;
  VisitBoundaryDimensionBindings(func, [&bindings](const VarPtr& tensor, const VarPtr& symbol, size_t axis) {
    bindings.push_back(BoundaryDimensionBinding{tensor, symbol, axis});
  });
  return bindings;
}

}  // namespace graph_replay
}  // namespace ir
}  // namespace pypto
