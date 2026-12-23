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
 * @file legalize_graph_boundary_pass.cpp
 * @brief Make every FunctionType::Graph function legal to record and replay.
 *
 * The host_build_graph runtime records a Graph function's task topology on the
 * first call and replays it afterwards, patching only buffer addresses and
 * boundary scalars. Three classes of problem follow from that, and this pass
 * exists to catch all three at compile time:
 *
 * **Step A — derived boundary scalars (silent wrong answers).** A boundary
 * scalar carries its parameter origin in the runtime's InheritableScalar wrapper.
 * A value the body *derives* from a scalar parameter (`base = layer * 5120`) loses
 * that origin, so it is classified as static data and frozen at its first-call value —
 * with no warning on any later replay. Step A hoists those computations to the
 * call sites, where they become ordinary pass-through scalars.
 *
 * Being frozen is only a *problem* when the value can differ between calls, so
 * what Step A cannot hoist is not automatically illegal. A value that is the
 * same on every replay — a constant-trip loop's induction variable, a boundary
 * tensor's own extent — is left where it is and accepted, because the frozen
 * copy is the correct one. `graph_replay::ReplayInvariantSet` draws that line;
 * the class comment there explains why it is strictly weaker than hoistability.
 *
 * **Step C — region allocations (unbounded memory).** A `tensor.create` inside
 * the region records a kernel-less `alloc_tensors` node, so it replays
 * correctly — but the buffer comes off the graph heap, which `task_allocator.h`
 * never reclaims mid-run. The live set then grows with the number of
 * submissions rather than staying flat: a decoder layer holding 14 intermediates
 * costs 14 x N over N recorded layers. Step C moves each one to the call site as
 * an `InOut` boundary tensor, which is what simpler's hand-written
 * `qwen3_14b_decode` scene does by hand and for the same stated reason.
 *
 * **Step D — boundary legality (silent fallback).** Almost every other runtime
 * constraint degrades to a silent non-graph fallback in a release build: the
 * program is correct but the feature does nothing, which no numerical test can
 * detect. Step D checks the statically decidable ones and fails loudly instead.
 *
 * Runs after DeriveCallDirections and AutoDeriveTaskDependencies (so argument
 * directions and cross-task edges are known) and before MaterializeRuntimeScopes
 * (so scopes are not yet materialised around the statements it moves).
 */

#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/const_fold.h"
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
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/utils/alloc_batching.h"
#include "pypto/ir/transforms/utils/graph_replay_invariant.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/direction_abi.h"

namespace pypto {
namespace ir {

namespace {

/// Runtime hard limits, from runtime/src/common/host_build_graph/.
/// A violation of either is a compile-time error here, because at runtime it
/// only makes the recording non-cacheable and the graph silently falls back.
constexpr size_t kMaxBoundaryTensors = 128;  ///< GRAPH_MAX_TENSOR_ARGS, host_build_graph/runtime/types.h
constexpr size_t kMaxBoundaryScalars = 64;   ///< GRAPH_MAX_SCALAR_ARGS, host_build_graph/runtime/types.h
constexpr size_t kMaxGraphNodes = 1024;      ///< GRAPH_MAX_NODES, common/host_build_graph/graph_execution.h

/// True when `type` is a scalar, i.e. a candidate boundary scalar.
[[nodiscard]] bool IsScalarType(const TypePtr& type) { return As<ScalarType>(type) != nullptr; }

[[nodiscard]] bool IsBoundaryScalarType(const TypePtr& type) {
  return IsScalarType(type) || As<CommCtxType>(type) != nullptr;
}

// ---------------------------------------------------------------------------
// Step A — hoisting derived boundary scalars
// ---------------------------------------------------------------------------

/// One value the body computes that the call sites must supply instead.
///
/// The same record serves all three hoisting steps, because they differ only in
/// what is being moved and how the resulting parameter is declared:
///
/// | Step | What moves | Parameter direction |
/// | ---- | ---------- | ------------------- |
/// | A | a scalar derived from scalar params | In |
/// | B | a slice/view of a boundary tensor | In |
/// | C | a `tensor.create` the region allocates | InOut |
struct HoistedValue {
  VarPtr param;              ///< Fresh parameter appended to the Graph signature (when exposed).
  VarPtr original;           ///< Body variable it replaces.
  ExprPtr value;             ///< Defining expression, in terms of the Graph's own params.
  ParamDirection direction;  ///< How the new parameter is declared.
  bool is_tensor;            ///< Tensor params must precede scalar ones.
  bool expose_param = true;  ///< False for intermediate hoists unused by the surviving body.
  /// A view replacing a dead parent occupies its existing parameter and return slots.
  bool replaces_parent = false;
};

/// A pure, side-effect-free scalar conditional hoisted to the call site so
/// downstream allocations, launch specs, or topology conditionals can consume
/// its result via `<GraphName>Config`.
struct HoistedScalarIf {
  IfStmtPtr stmt;
  std::vector<VarPtr> originals;
  std::vector<VarPtr> params;
  std::vector<bool> expose_param;
};

/// What the hoisting steps decided for one Graph function.
struct GraphPlan {
  std::string name;
  std::vector<HoistedValue> hoisted;
  std::vector<HoistedScalarIf> hoisted_scalar_ifs;
  std::unordered_set<const IfStmt*> hoisted_scalar_if_stmts;
  /// Closed integer bindings stay in the Graph. Hoisted expressions can
  /// still refer to their folded values at the call site.
  std::unordered_map<const Var*, ExprPtr> constant_scalars;
  /// Replay-invariant local scalars (e.g., resource queries or boundary dims)
  /// kept inside the Graph body, recorded in definition order so hoisted
  /// expressions that reference them can reconstruct them at the call site.
  std::vector<std::pair<VarPtr, ExprPtr>> local_invariants;
  /// `alias = <var>` bindings, in definition order, alias -> what it names.
  std::vector<std::pair<const Var*, VarPtr>> passthrough;
  /// Position in the body of every hoisted and aliased variable, so the
  /// streams can be merged back into definition order.
  std::unordered_map<const Var*, size_t> definition_index;
  /// Scalar aliases the body rewrite deletes, in SSA definition order.
  std::vector<std::pair<const Var*, VarPtr>> scalar_aliases;
  /// Pure bare tensor aliases (`alias = target`) made dead by hoisting, erased
  /// by `HoistedValueRewriter` so they do not pin dead parent tensor params.
  std::unordered_set<const Var*> dead_tensor_aliases;
  /// Original Graph parameters before dead-boundary pruning (indexed by
  /// original call-site argument position so `CallSiteExtender` can bind all
  /// hoisted expressions against the caller's original arguments).
  std::vector<VarPtr> original_params;
  /// Parallel to `original_params`: false for original parameters made dead by
  /// hoisting and pruned from both the Graph signature and every call site.
  std::vector<bool> keep_original_param;
  /// Original index -> retained index for positional metadata, or -1 if pruned.
  std::vector<int32_t> retained_indices;
  size_t retained_count = 0;
  /// Both indices are required when an original parameter is replaced.
  struct WritebackView {
    size_t hoist_index;
    size_t return_slot;
  };
  std::unordered_map<size_t, WritebackView> writeback_views;
};

/// Collects scalar variables a Graph body derives from its own scalar params.
///
/// A value is *derivable* when its whole expression tree bottoms out in scalar
/// parameters and constants: that is exactly the set a call site can recompute,
/// because it already supplies those parameters. Anything reaching a task output
/// or a tensor read is not, and is reported rather than silently frozen.
class DerivedScalarCollector : public IRVisitor {
 public:
  DerivedScalarCollector(const FunctionPtr& func, ProgramPtr program,
                         const std::unordered_set<const Var*>& width_locals)
      : func_(func),
        program_(std::move(program)),
        invariant_(func),
        config_invariant_(func, graph_replay::CollectConfigKeyableScalarParams(func)),
        width_locals_(width_locals) {
    for (const auto& param : func->params_) {
      if (IsBoundaryScalarType(param->GetType())) {
        scalar_params_.insert(param.get());
      } else {
        tensor_params_.insert(param.get());
        same_buffer_var_[param.get()] = param;
      }
    }
    // Collected up front, in its own walk: the three-way view decision below
    // needs the whole body's invariant names available at every statement, and
    // the two analyses classify different things (`IsDerivable` asks what the
    // *call site* can rebuild, `IsInvariant` what *replay* can freeze).
    invariant_.SeedBoundaryDimensionSymbols(func);
    invariant_.Collect(func->body_, /*include_constant_trip_indices=*/true, program_);
    config_invariant_.SeedBoundaryDimensionSymbols(func);
    config_invariant_.Collect(func->body_, /*include_constant_trip_indices=*/true, program_);
    // Boundary tensor dimension symbols (folded from `tensor.dim(param, axis)`)
    // are replay-invariant and reconstructible at any call site via
    // `tensor.dim(actual_param, axis)`. Seeding them as local invariants lets
    // hoisted scalars and allocations reference them without introducing extra
    // boundary parameters; unused symbols are pruned in BuildPlan.
    auto dim_op = OpRegistry::GetInstance().GetOp("tensor.dim");
    for (const auto& binding : graph_replay::CollectBoundaryDimensionBindings(func)) {
      if (scalar_params_.count(binding.symbol.get()) != 0) continue;
      if (local_invariant_vars_.insert(binding.symbol.get()).second) {
        auto index = std::make_shared<ConstInt>(static_cast<int64_t>(binding.axis), DataType::INDEX,
                                                binding.symbol->span_);
        auto dim = std::make_shared<Call>(dim_op, std::vector<ExprPtr>{binding.tensor, index},
                                          binding.symbol->GetType(), binding.symbol->span_);
        definition_index_[binding.symbol.get()] = next_definition_++;
        local_invariants_.emplace_back(binding.symbol, std::move(dim));
      }
    }
  }

  /// Body variables bound to a derivable expression, in definition order.
  [[nodiscard]] const std::vector<std::pair<VarPtr, ExprPtr>>& derived() const { return derived_; }

  [[nodiscard]] const std::vector<IfStmtPtr>& hoisted_scalar_ifs() const { return hoisted_scalar_ifs_; }

  [[nodiscard]] const std::vector<std::pair<VarPtr, ExprPtr>>& local_invariants() const {
    return local_invariants_;
  }

  [[nodiscard]] const std::unordered_map<const Var*, ExprPtr>& constant_scalars() const {
    return constant_scalars_;
  }

  /// `alias = <var>` bindings in definition order, alias -> what it names.
  [[nodiscard]] const std::vector<std::pair<const Var*, VarPtr>>& passthrough() const {
    return passthrough_order_;
  }

  /// Pure bare tensor alias assignments (`alias = target`) in definition order.
  [[nodiscard]] const std::vector<std::pair<VarPtr, VarPtr>>& tensor_aliases() const {
    return tensor_aliases_;
  }

  /// Position in the body of every hoisted and aliased variable.
  [[nodiscard]] const std::unordered_map<const Var*, size_t>& definition_index() const {
    return definition_index_;
  }

  /// Step B: slices/views of a boundary tensor, in definition order.
  [[nodiscard]] const std::vector<std::pair<VarPtr, ExprPtr>>& slices() const { return slices_; }

  /// Boundary tensor parameter each hoisted view ultimately derives from.
  ///
  /// A view can never carry wider access than the tensor it views, so the root's
  /// direction is what the hoisted parameter must be declared with — see
  /// `BuildPlan`.
  [[nodiscard]] const std::unordered_map<const Var*, const Var*>& tensor_root() const { return tensor_root_; }

  /// Step C: tensors the region allocates for itself, in definition order.
  ///
  /// Only the ones the call site can take over: a `tensor.create` at the top
  /// level of the body. See `VisitStmt_(AssignStmtPtr)` for what is left behind
  /// and why.
  [[nodiscard]] const std::vector<std::pair<VarPtr, ExprPtr>>& creates() const { return creates_; }

  /// The vars in `creates()`, for direction lookup.
  ///
  /// A hoisted allocation is `InOut`, and so is any view of it — but it is not a
  /// parameter of the *original* signature, so `BuildPlan`'s parameter-direction
  /// map cannot answer for it.
  [[nodiscard]] const std::unordered_set<const Var*>& created_vars() const { return created_vars_; }

  /// Scalar `alias = <name>` bindings, alias -> the name it copies.
  ///
  /// Distinct from `passthrough()`, which also carries tensor aliases and exists
  /// to rebuild hoisted expressions at the call site. This one drives the body
  /// rewrite that deletes the copy.
  [[nodiscard]] const std::vector<std::pair<const Var*, VarPtr>>& scalar_aliases() const {
    return scalar_aliases_;
  }

 private:
  // The lower bound must hold even before the original guard. Use the literal
  // in the actual max, never a branch predicate or a bound before a cast.
  [[nodiscard]] bool IsPositiveClamp(const ExprPtr& expr, DataType dtype) const {
    const auto type = As<ScalarType>(expr->GetType());
    if (!type || type->dtype_ != dtype || !(dtype.IsInt() || dtype == DataType::INDEX)) return false;
    if (auto var = AsVarLike(expr)) return positive_clamps_.count(var.get()) != 0;
    auto clamp = As<Max>(expr);
    if (!clamp) return false;
    // Host std::max<T> converts both operands to T before comparing.
    const auto positive = [dtype](const ExprPtr& operand) {
      auto bound = As<ConstInt>(operand);
      return bound && bound->value_ > 0 && arith::detail::ConstIntFitsDtype(bound->value_, bound->dtype()) &&
             arith::detail::ConstIntFitsDtype(bound->value_, dtype);
    };
    return positive(clamp->left_) || positive(clamp->right_);
  }

  [[nodiscard]] bool MayTrapWhenSpeculated(const ExprPtr& expr) const {
    if (auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expr)) {
      if (As<FloorDiv>(expr) || As<FloorMod>(expr)) {
        auto divisor = As<ConstInt>(binary->right_);
        if (divisor) {
          if (divisor->value_ == 0 || divisor->value_ == -1) return true;
        } else if (!IsPositiveClamp(binary->right_, GetScalarDtype(expr))) {
          return true;
        }
      }
      // A positive max can still contain a trapping operand, e.g. max(1, n // d).
      return MayTrapWhenSpeculated(binary->left_) || MayTrapWhenSpeculated(binary->right_);
    }
    if (auto unary = std::dynamic_pointer_cast<const UnaryExpr>(expr)) {
      return MayTrapWhenSpeculated(unary->operand_);
    }
    if (auto tuple = As<MakeTuple>(expr)) {
      return AnyMayTrapWhenSpeculated(tuple->elements_);
    }
    return false;
  }

  [[nodiscard]] bool AnyMayTrapWhenSpeculated(const std::vector<ExprPtr>& values) const {
    return std::any_of(values.begin(), values.end(),
                       [this](const ExprPtr& value) { return MayTrapWhenSpeculated(value); });
  }

  void CheckConditionalHoist(bool may_trap, const Span& span) const {
    CHECK_SPAN(!in_conditional_ || !may_trap, span)
        << "Graph hoist would evaluate a guarded integer division or remainder "
           "before the Graph conditional. Keep the division and its guard together outside the Graph.";
  }

  [[nodiscard]] bool KeepConstantLocal(const VarPtr& var, const ExprPtr& value);

  struct ScalarBranchLocals {
    void Bind(const Var* var) {
      if (values.insert(var).second) introduced.push_back(var);
    }

    void Rollback(size_t checkpoint) {
      while (introduced.size() > checkpoint) {
        values.erase(introduced.back());
        introduced.pop_back();
      }
    }

    std::unordered_set<const Var*> values;
    std::vector<const Var*> introduced;
  };

  [[nodiscard]] bool IsPureDerivableScopedBranch(const ControlFlowBodyPtr& body,
                                                 ScalarBranchLocals& locals) const {
    // Check the yields before rolling back the definitions from this branch.
    // Each definition is inserted and removed once even in nested conditionals.
    const size_t checkpoint = locals.introduced.size();
    const bool derivable = [&] {
      for (const auto& stmt : body->stmts_->stmts_) {
        if (!IsPureDerivableBranchStmt(stmt, locals)) return false;
      }
      for (const auto& value : body->yield_values_) {
        if (!IsDerivable(value, locals.values)) return false;
      }
      return true;
    }();
    locals.Rollback(checkpoint);
    return derivable;
  }

  [[nodiscard]] bool IsPureDerivableBranchStmt(const StmtPtr& stmt, ScalarBranchLocals& branch_locals) const {
    if (auto assign = As<AssignStmt>(stmt)) {
      auto v = AsVarLike(assign->var_);
      if (!v || !IsScalarType(v->GetType()) || graph_replay::IsTaskIdScalar(v->GetType())) return false;
      if (!IsDerivable(assign->value_, branch_locals.values)) return false;
      branch_locals.Bind(v.get());
      return true;
    }
    if (auto nested = As<IfStmt>(stmt)) {
      if (nested->return_vars_.empty() || !nested->HasElse()) return false;
      for (const auto& rv : nested->return_vars_) {
        if (!rv || !IsScalarType(rv->GetType()) || graph_replay::IsTaskIdScalar(rv->GetType())) return false;
      }
      if (!IsDerivable(nested->condition_, branch_locals.values)) return false;
      if (!IsPureDerivableScopedBranch(nested->then_body_, branch_locals) ||
          !IsPureDerivableScopedBranch(nested->else_body_, branch_locals)) {
        return false;
      }
      for (const auto& rv : nested->return_vars_) branch_locals.Bind(rv.get());
      return true;
    }
    return false;
  }

  [[nodiscard]] bool IsPureDerivableScalarIf(const IfStmtPtr& op) const {
    if (!op || op->return_vars_.empty() || !op->HasElse()) return false;
    bool has_non_invariant_return = false;
    for (const auto& rv : op->return_vars_) {
      if (!rv || !IsScalarType(rv->GetType()) || graph_replay::IsTaskIdScalar(rv->GetType())) return false;
      if (!invariant_.IsInvariant(rv)) has_non_invariant_return = true;
    }
    if (!has_non_invariant_return) return false;
    if (!IsDerivable(op->condition_)) return false;
    ScalarBranchLocals locals;
    return IsPureDerivableScopedBranch(op->then_body_, locals) &&
           IsPureDerivableScopedBranch(op->else_body_, locals);
  }

  bool in_conditional_ = false;

 protected:
  void VisitStmt_(const EvalStmtPtr& op) override {
    // A caller-side allocation would execute before any assertion in the
    // Graph. Conservatively retain later creates even after a nested guard.
    if (IsOp(As<Call>(op->expr_), "system.assert")) saw_assert_ = true;
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    if (loop_depth_ == 0 && !in_conditional_ && IsPureDerivableScalarIf(op)) {
      hoisted_scalar_ifs_.push_back(op);
      const size_t def_idx = next_definition_++;
      for (const auto& rv : op->return_vars_) {
        derived_vars_.insert(rv.get());
        definition_index_[rv.get()] = def_idx;
      }
      return;
    }
    const bool was_conditional = std::exchange(in_conditional_, true);
    IRVisitor::VisitStmt_(op);
    in_conditional_ = was_conditional;
    if (!op->HasElse() || op->return_vars_.empty()) return;
    const auto& then_values = op->then_body_->yield_values_;
    const auto& else_values = op->else_body_->yield_values_;
    if (then_values.size() != op->return_vars_.size() || else_values.size() != op->return_vars_.size()) {
      return;
    }
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      auto rv = AsVarLike(op->return_vars_[i]);
      if (!rv || !AsTensorTypeLike(rv->GetType())) continue;
      auto then_var = AsVarLike(then_values[i]);
      auto else_var = AsVarLike(else_values[i]);
      if (!then_var || !else_var) continue;
      auto then_buf = same_buffer_var_.find(then_var.get());
      auto else_buf = same_buffer_var_.find(else_var.get());
      if (then_buf == same_buffer_var_.end() || else_buf == same_buffer_var_.end() ||
          then_buf->second.get() != else_buf->second.get()) {
        continue;
      }
      const VarPtr& buf = then_buf->second;
      const Var* root = RootBoundaryTensor(buf);
      if (root == nullptr) continue;
      tensor_root_[rv.get()] = root;
      same_buffer_var_[rv.get()] = buf;
      if (in_place_views_.count(buf.get()) != 0) in_place_views_.insert(rv.get());
      definition_index_[rv.get()] = next_definition_++;
      passthrough_order_.emplace_back(rv.get(), buf);
    }
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    auto var = AsVarLike(op->var_);
    if (!var) return;

    if (IsBoundaryScalarType(var->GetType())) {
      if (!IsDerivable(op->value_)) return;
      if (auto type = As<ScalarType>(var->GetType()); type && IsPositiveClamp(op->value_, type->dtype_)) {
        positive_clamps_.insert(var.get());
      }
      if (width_locals_.count(var.get()) != 0 && KeepConstantLocal(var, op->value_)) return;
      // A bare parameter reference is already a pass-through; only a *computed*
      // value needs hoisting.
      if (auto aliased = AsVarLike(op->value_)) {
        if (local_invariant_vars_.count(aliased.get()) != 0) {
          local_invariant_vars_.insert(var.get());
          definition_index_[var.get()] = next_definition_++;
          local_invariants_.emplace_back(var, op->value_);
          return;
        }
        if (in_conditional_) CheckConditionalHoist(MayTrapWhenSpeculated(op->value_), op->span_);
        passthrough_.insert(var.get());
        definition_index_[var.get()] = next_definition_++;
        passthrough_order_.emplace_back(var.get(), aliased);
        scalar_aliases_.emplace_back(var.get(), aliased);
        return;
      }
      // Context handles are opaque. Only a rename of an existing handle
      // has a replay origin that Step A can preserve.
      if (!IsScalarType(var->GetType())) return;
      // Keep replay-invariant computations (literals, resource queries, boundary
      // dims) inside the Graph body so they do not add boundary parameters or
      // perturb hard-sync occupancy proofs, while still recording how callers
      // can rebuild them when a downstream hoisted expression references them.
      if (invariant_.IsInvariant(op->value_) &&
          ContainsCallOrLocalInvariant(op->value_, local_invariant_vars_)) {
        if (loop_depth_ == 0 && (!in_conditional_ || !MayTrapWhenSpeculated(op->value_))) {
          local_invariant_vars_.insert(var.get());
          definition_index_[var.get()] = next_definition_++;
          local_invariants_.emplace_back(var, op->value_);
        }
        return;
      }
      if (in_conditional_) CheckConditionalHoist(MayTrapWhenSpeculated(op->value_), op->span_);
      derived_vars_.insert(var.get());
      definition_index_[var.get()] = next_definition_++;
      derived_.emplace_back(var, op->value_);
      return;
    }

    // A bare tensor alias inherits its source's provenance. Without this,
    // `alias = w; wl = slice(alias, ...)` leaves `wl` in the region: its source
    // is neither an original parameter nor a collected view, so Step B skips it
    // and the recording freezes the first call's offset.
    if (auto aliased = AsVarLike(op->value_)) {
      auto root = RootBoundaryTensor(aliased);
      if (root != nullptr) {
        tensor_root_[var.get()] = root;
        if (auto buf = same_buffer_var_.find(aliased.get()); buf != same_buffer_var_.end()) {
          same_buffer_var_[var.get()] = buf->second;
        }
        // An alias of a view that stayed in the region is itself unresolvable at
        // the call site, so a view *of the alias* must not be hoisted either.
        if (in_place_views_.count(aliased.get()) != 0) in_place_views_.insert(var.get());
        // Recorded like a scalar pass-through: the call site has no name for a
        // Graph-local alias, so a hoisted view written in terms of one must be
        // able to resolve it back to whatever the caller passed. Definition order
        // matters because the alias may name an earlier hoisted view.
        definition_index_[var.get()] = next_definition_++;
        passthrough_order_.emplace_back(var.get(), aliased);
        tensor_aliases_.emplace_back(var, aliased);
      }
      return;
    }

    // A tuple result, remembered so the `TupleGetItemExpr` that unpacks it can
    // resolve element `i` back to the argument the callee writes through.
    // `pl.submit` / `pl.spmd_submit` bind their results this way.
    if (auto call_like = transform_utils::AsCallOrSubmitView(op->value_)) {
      if (As<TupleType>(op->value_->GetType()) != nullptr) {
        tuple_result_[var.get()] = call_like;
        return;
      }
    }

    if (auto element = As<TupleGetItemExpr>(op->value_)) {
      auto tuple_var = AsVarLike(element->tuple_);
      auto it = tuple_var ? tuple_result_.find(tuple_var.get()) : tuple_result_.end();
      if (it != tuple_result_.end() && element->index_ >= 0) {
        PropagateRootThroughCallResult(var, it->second, static_cast<size_t>(element->index_));
      }
      return;
    }

    auto call = As<Call>(op->value_);
    if (!call) return;

    // Step C: an allocation inside the region, hoisted to the call site.
    //
    // Codegen lowers `tensor.create` into a batched `alloc_tensors`, which the
    // runtime records as a kernel-less node — so it does not poison the
    // recording, but the buffer comes off the *graph* heap, and
    // `task_allocator.h` reclaims nothing there until the run ends. A region
    // that allocates for itself therefore holds one buffer per submission
    // instead of one per program: a decoder layer with 14 intermediates recorded
    // over N layers holds 14 x N. Hoisting the create to the call site moves it
    // back onto the ordinary reclaimable heap and empties the region of
    // allocation nodes.
    //
    // These allocations are deliberately left where they are:
    //
    // * a create after an assertion must remain guarded inside the region.
    // * `tensor.full` — orchestration codegen has no lowering for it at the call
    //   site either, so hoisting would only move the failure.
    //   `RegionAllocationChecker` has already rejected it before `BuildPlan`
    //   runs, which is why this branch never reaches a live one.
    // * one under a loop — it is a *fresh* buffer per iteration. Collapsing N
    //   buffers into one parameter would make iterations alias, and the
    //   cross-task edges that would have to re-serialise them were derived by
    //   `AutoDeriveTaskDependencies`, well upstream of here.
    if (IsOp(call, "tensor.create") || IsOp(call, "tensor.full")) {
      if (!saw_assert_ && loop_depth_ == 0 && IsOp(call, "tensor.create")) {
        const auto created_type = AsTensorTypeLike(call->GetType());
        const bool shape_hoistable =
            created_type && std::all_of(created_type->shape_.begin(), created_type->shape_.end(),
                                        [this](const ExprPtr& extent) {
                                          if (!in_conditional_) return IsDerivable(extent);
                                          // A conditional runtime extent must only be evaluated under its
                                          // guard.
                                          auto literal = As<ConstInt>(extent);
                                          return literal && literal->value_ >= 0;
                                        });
        if (shape_hoistable) {
          tensor_root_[var.get()] = var.get();
          same_buffer_var_[var.get()] = var;
          created_vars_.insert(var.get());
          definition_index_[var.get()] = next_definition_++;
          creates_.emplace_back(var, op->value_);
        }
      }
      return;
    }

    // An in-place call rebinds the buffer to a fresh SSA name — `tmp =
    // kernel(a, tmp)` — and the result still *is* the boundary tensor the
    // callee wrote through. Provenance has to follow, or `RootBoundaryTensor`
    // answers null for the new name, Step B skips a view of it outright, and a
    // call-varying offset stays in the region with its first call's window
    // frozen. That is the exact failure Step B exists to prevent, reached by a
    // name it could not see through.
    if (As<GlobalVar>(call->op_) != nullptr) {
      PropagateRootThroughCallResult(var, call, /*return_position=*/0);
      return;
    }

    // Step B: a slice or view of a boundary tensor. Replay patches a boundary
    // tensor's address, but a view taken *inside* the region is re-derived from
    // whatever the recording froze, so it must be taken at the call site.
    if (!IsOp(call, "tensor.slice") && !IsOp(call, "tensor.view")) return;
    if (call->args_.empty()) return;
    auto source = AsVarLike(call->args_[0]);
    // A view of a hoisted view is a boundary view too. Once `s1 = slice(w, ...)`
    // moves out, `s1` is a boundary parameter, so `s2 = slice(s1, ...)` is in
    // exactly the position `s1` was and has to move out with it. The body is SSA
    // in definition order, so one forward pass reaches the whole chain — a view
    // can only name a source defined before it.
    const Var* root = source ? RootBoundaryTensor(source) : nullptr;
    if (root == nullptr) return;
    // Three outcomes, not two. Replay reads a `BOUNDARY_VIEW` back as
    // `start_offset = boundary.start_offset + packed_offset`, where
    // `packed_offset` is the delta *recorded on the first call*; only the buffer
    // address, size, owner and version are patched. So the offset is frozen —
    // which is wrong exactly when it can differ between calls:
    //
    // | Every non-source operand is | Outcome | Why |
    // | --------------------------- | ------- | --- |
    // | derivable | hoist to the call site | the caller can rebuild the view |
    // | replay-invariant only | leave in place | frozen == correct, and the call site has no name for it |
    // | neither, or a mix | reject | the frozen delta would be call one's |
    //
    // The mixed case is the one that matters: `off = layer_idx + i * TILE` can
    // neither be hoisted (`i` does not exist at the call site) nor frozen
    // (`layer_idx` is patched per call), and it is the shape a tiled decoder
    // layer produces if the region indexes weights by both.
    bool all_derivable = true;
    bool all_invariant = true;
    for (size_t i = 1; i < call->args_.size(); ++i) {
      if (!IsDerivable(call->args_[i])) all_derivable = false;
      if (!invariant_.IsInvariant(call->args_[i])) all_invariant = false;
    }
    // A view *of* an in-place view cannot be hoisted however derivable its own
    // operands are: its source has no name at the call site either.
    // A shaped tensor.view lowers to reshape, which checks the source
    // element count. Keep that check inside its guard, even for literal shapes.
    const bool guarded_reshape = in_conditional_ && IsOp(call, "tensor.view") && call->args_.size() > 1;
    const bool hoistable = all_derivable && !guarded_reshape && in_place_views_.count(source.get()) == 0;
    CHECK_SPAN(hoistable || all_invariant, call->span_)
        << "Graph function '" << func_->name_ << "' derives '" << var->name_hint_
        << "' from boundary tensor '" << source->name_hint_
        << "' using a value that is neither reconstructible at the call site nor the same on every "
           "replay. Replay patches the boundary tensor's address but keeps the offset recorded on the "
           "first call, so the view would silently address the first call's window. Take the view at "
           "the call site and pass it in, or index it only by constant-trip loop variables and "
           "constants.";
    // The recording stores a view's shape and strides in the node template and
    // patches only the buffer address and start offset (`graph_rebind_tensor`).
    // A shape that can differ between calls is therefore frozen at the first
    // call's value and replayed against a later call's buffer. An invariant
    // extent cannot differ, so freezing it is harmless.
    if (auto viewed = As<TensorType>(call->GetType())) {
      for (const auto& extent : viewed->shape_) {
        const bool extent_ok = invariant_.IsInvariant(extent) || (hoistable && IsDerivable(extent));
        CHECK_SPAN(extent_ok, call->span_)
            << "Graph function '" << func_->name_ << "' takes a view '" << var->name_hint_
            << "' of boundary tensor '" << source->name_hint_
            << "' whose shape is not a compile-time constant. Recording freezes a view's shape and "
               "strides into the node and replay patches only its address, so a later call with a "
               "different extent would replay the first call's shape. Give the view a fixed shape — "
               "a constant, or an extent of a boundary tensor, and a varying offset is fine — or "
               "take it at the call site.";
      }
    }
    if (!hoistable) {
      // Deliberately left in the region: an invariant offset makes the frozen
      // `packed_offset` the right one on every replay, and there is nothing to
      // hoist it *to*. Still recorded as a boundary root so a view of it is held
      // to the same rule rather than escaping the check entirely.
      tensor_root_[var.get()] = root;
      in_place_views_.insert(var.get());
      return;
    }
    if (in_conditional_) {
      CheckConditionalHoist(AnyMayTrapWhenSpeculated(call->args_), call->span_);
    }
    slice_vars_.insert(var.get());
    tensor_root_[var.get()] = root;
    same_buffer_var_[var.get()] = var;
    definition_index_[var.get()] = next_definition_++;
    slices_.emplace_back(var, op->value_);
  }

  // Step C hoists only what the call site can bind once per launch, so it needs
  // to know whether the statement it is looking at runs once. Tracked over both
  // loop kinds rather than `ForStmt` alone: a `while` around an allocation is
  // rejected further on, and depending on that rejection to keep this collector
  // correct would couple two checks that read independently today.
  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    ++loop_depth_;
    IRVisitor::VisitLoopStmt_(op);
    --loop_depth_;
  }

 private:
  /// Carry boundary provenance across a call that writes through an argument.
  ///
  /// @p return_position selects which returned value @p var binds — 0 for a
  /// single result, the `TupleGetItemExpr` index for an unpacked one.
  ///
  /// The return-position -> parameter map is the one orchestration codegen
  /// aliases on (`ExplicitReturnedParamIndices`, a pointer-identity read of the
  /// callee's `ReturnStmt` that `NormalizeReturnOrder` establishes), so
  /// provenance follows exactly the edge the emitted C++ follows. Deriving it
  /// some other way here would let the two disagree about which buffer a result
  /// names.
  void PropagateRootThroughCallResult(const VarPtr& var, const CallPtr& call, size_t return_position) {
    auto gvar = As<GlobalVar>(call->op_);
    if (!gvar || !program_) return;
    auto callee = program_->GetFunction(gvar->name_);
    if (!callee) return;

    const auto& ret_map = ReturnedParamsFor(gvar->name_, callee);
    if (return_position >= ret_map.size()) return;
    // Bound to a name before the guard: the optional-access analysis does not
    // track a value through a subscript, so testing `ret_map[i].has_value()`
    // and then dereferencing `ret_map[i]` reads to it as an unchecked access.
    const auto& returned_param = ret_map[return_position];
    if (!returned_param.has_value()) return;

    auto source = AsVarLike(transform_utils::CallerSuppliedArg(call, callee, *returned_param));
    const Var* root = source ? RootBoundaryTensor(source) : nullptr;
    if (root == nullptr) return;

    tensor_root_[var.get()] = root;
    if (auto buf = same_buffer_var_.find(source.get()); buf != same_buffer_var_.end()) {
      same_buffer_var_[var.get()] = buf->second;
    }
    // Whatever the argument could not offer, the rebind cannot either.
    if (in_place_views_.count(source.get()) != 0) in_place_views_.insert(var.get());
    // Bound like a bare alias: the rebound name denotes the same buffer as the
    // argument, so a hoisted view written in terms of it resolves at the call
    // site to whatever the caller passed. Without this the call site would keep
    // a name only the region has, and the printer would mark it `__FREE_VAR`.
    definition_index_[var.get()] = next_definition_++;
    passthrough_order_.emplace_back(var.get(), source);
  }

  /// `ExplicitReturnedParamIndices(callee)`, memoized by callee name.
  ///
  /// The collector visits each statement once, so an un-memoized lookup would
  /// re-read a callee's `ReturnStmt` per call site and make the walk quadratic
  /// in a body that launches the same kernel repeatedly.
  [[nodiscard]] const std::vector<std::optional<size_t>>& ReturnedParamsFor(const std::string& name,
                                                                            const FunctionPtr& callee) {
    auto it = returned_params_.find(name);
    if (it != returned_params_.end()) return it->second;
    return returned_params_.emplace(name, return_lineage::ExplicitReturnedParamIndices(callee)).first->second;
  }

  /// The boundary tensor parameter @p var derives from, or null.
  ///
  /// A parameter is its own root; an alias, a rebind or a collected view
  /// inherits one.
  [[nodiscard]] const Var* RootBoundaryTensor(const VarPtr& var) const {
    if (!var) return nullptr;
    if (tensor_params_.count(var.get()) != 0) return var.get();
    auto it = tensor_root_.find(var.get());
    return it == tensor_root_.end() ? nullptr : it->second;
  }

  /// A boundary dimension read is reproducible if its tensor is available at
  /// the caller. In-place views stay inside the Graph.
  [[nodiscard]] bool IsCallSiteBoundaryDimRead(const CallPtr& op) const {
    if (!config_invariant_.IsBoundaryDimRead(op)) return false;
    auto source = AsVarLike(op->args_[0]);
    if (!source) return false;
    return RootBoundaryTensor(source) != nullptr && in_place_views_.count(source.get()) == 0;
  }

  [[nodiscard]] static bool ContainsCallOrLocalInvariant(
      const ExprPtr& expr, const std::unordered_set<const Var*>& local_invariants) {
    class Finder : public IRVisitor {
     public:
      explicit Finder(const std::unordered_set<const Var*>& locals) : locals_(locals) {}
      bool found = false;

     protected:
      void VisitExpr_(const CallPtr& op) override {
        found = true;
        IRVisitor::VisitExpr_(op);
      }
      void VisitVarLike_(const VarPtr& op) override {
        if (locals_.count(op.get()) != 0) found = true;
      }

     private:
      const std::unordered_set<const Var*>& locals_;
    };
    Finder finder(local_invariants);
    finder.VisitExpr(expr);
    return finder.found;
  }

  /// True when `expr` can be recomputed at a call site.
  ///
  /// The caller can query run-local resource counts and read dimensions of
  /// tensors available at the boundary. Other calls and submits are rejected.
  /// Scalar references must have an available or planned caller binding.
  ///
  /// The visitor also checks operands in containers such as slice shapes and
  /// offsets, which are represented as tuples.
  [[nodiscard]] bool IsDerivable(const ExprPtr& expr,
                                 const std::unordered_set<const Var*>& extra_locals = {}) const {
    if (!expr) return false;

    class Checker : public IRVisitor {
     public:
      Checker(const DerivedScalarCollector& owner, const std::unordered_set<const Var*>& extra)
          : owner_(owner), extra_(extra) {}
      bool derivable = true;

     protected:
      void VisitExpr_(const CallPtr& op) override {
        if (graph_replay::IsResourceCountQuery(op)) return;
        if (owner_.IsCallSiteBoundaryDimRead(op)) return;
        derivable = false;
      }
      void VisitExpr_(const SubmitPtr& op) override { derivable = false; }
      void VisitVarLike_(const VarPtr& op) override {
        if (owner_.scalar_params_.count(op.get()) == 0 && owner_.derived_vars_.count(op.get()) == 0 &&
            owner_.passthrough_.count(op.get()) == 0 && owner_.local_invariant_vars_.count(op.get()) == 0 &&
            extra_.count(op.get()) == 0) {
          derivable = false;
        }
      }

     private:
      const DerivedScalarCollector& owner_;
      const std::unordered_set<const Var*>& extra_;
    };

    Checker checker(*this, extra_locals);
    checker.VisitExpr(expr);
    return checker.derivable;
  }

  FunctionPtr func_;
  ProgramPtr program_;
  graph_replay::ReplayInvariantSet invariant_;
  graph_replay::ReplayInvariantSet config_invariant_;
  const std::unordered_set<const Var*>& width_locals_;
  /// Tuple-valued call/submit results, so `TupleGetItemExpr` can resolve back
  /// to the callee argument each element writes through.
  std::unordered_map<const Var*, CallPtr> tuple_result_;
  /// `ExplicitReturnedParamIndices` per callee name; see `ReturnedParamsFor`.
  std::unordered_map<std::string, std::vector<std::optional<size_t>>> returned_params_;
  std::unordered_set<const Var*> scalar_params_;
  std::unordered_set<const Var*> tensor_params_;
  std::unordered_set<const Var*> derived_vars_;
  // SSA definitions precede uses. Record unconditional bounds once per Graph
  // so repeated divisors and aliases need only a set lookup.
  std::unordered_set<const Var*> positive_clamps_;
  std::unordered_set<const Var*> local_invariant_vars_;
  std::vector<std::pair<VarPtr, ExprPtr>> local_invariants_;
  std::vector<IfStmtPtr> hoisted_scalar_ifs_;
  std::unordered_map<const Var*, ExprPtr> constant_scalars_;
  std::unordered_set<const Var*> passthrough_;
  std::vector<std::pair<const Var*, VarPtr>> passthrough_order_;
  std::vector<std::pair<const Var*, VarPtr>> scalar_aliases_;
  std::vector<std::pair<VarPtr, VarPtr>> tensor_aliases_;
  std::unordered_map<const Var*, size_t> definition_index_;
  size_t next_definition_ = 0;
  std::vector<std::pair<VarPtr, ExprPtr>> derived_;
  /// Vars already collected as boundary views, so a view *of* one is collected too.
  std::unordered_set<const Var*> slice_vars_;
  /// Boundary views left in the region because their offsets are only
  /// replay-invariant, plus the aliases that name one. Nothing built on top of
  /// these can be hoisted: the call site has no name for any of them.
  std::unordered_set<const Var*> in_place_views_;
  /// Body tensor var -> the boundary parameter it derives from (alias or view).
  ///
  /// A hoisted region allocation is its own root: it becomes a boundary tensor.
  std::unordered_map<const Var*, const Var*> tensor_root_;
  /// Exact underlying buffer identity (preserved across bare aliases, in-place
  /// writebacks, and IfStmt phis whose branches yield the same buffer; reset on
  /// views/slices so two different slices of one root are never equated).
  std::unordered_map<const Var*, VarPtr> same_buffer_var_;
  std::vector<std::pair<VarPtr, ExprPtr>> slices_;
  std::vector<std::pair<VarPtr, ExprPtr>> creates_;
  /// The vars in `creates_`, for the direction lookup `BuildPlan` cannot make
  /// from the original signature.
  std::unordered_set<const Var*> created_vars_;
  bool saw_assert_ = false;
  /// How many loops enclose the statement being visited.
  size_t loop_depth_ = 0;
};

/// True when @p expr is built only from literals.
///
/// The strictest replay-invariance test, used for allocation shapes and launch
/// widths. Launch widths additionally accept local resource-cohort queries;
/// other scalar and metadata proofs do not relax the allocation-shape rule.
[[nodiscard]] bool IsLiteralScalarExpr(const ExprPtr& expr) {
  if (!expr) return false;
  if (As<ConstInt>(expr) || As<ConstFloat>(expr) || As<ConstBool>(expr)) return true;
  if (auto bin = std::dynamic_pointer_cast<const BinaryExpr>(expr)) {
    return IsLiteralScalarExpr(bin->left_) && IsLiteralScalarExpr(bin->right_);
  }
  if (auto un = std::dynamic_pointer_cast<const UnaryExpr>(expr)) {
    return IsLiteralScalarExpr(un->operand_);
  }
  return false;
}

/// Rejects scalars a task consumes whose value replay cannot reproduce.
///
/// Reaching a task with a value the runtime cannot anchor is the C4 failure:
/// the value is silently frozen into the recorded Definition and every later
/// replay reuses the first call's number.
///
/// Being frozen is only a *failure* when the value can differ between calls, so
/// the test is replay-invariance, not hoistability. Step A's hoists and the
/// boundary parameters are accepted because they have a real argument slot; a
/// replay-invariant value is accepted because freezing it changes nothing.
///
/// A bare rename of a parameter is *not* on that list, even though the value is
/// trivially reconstructible. Codegen emits a surviving alias as a value copy,
/// which has no slot of its own — so the alias has to be gone by the time this
/// runs, and `HoistedValueRewriter` deletes it. Reaching here with one left is a
/// rewrite that did not happen, which this must report rather than wave through.
class UnhoistableScalarChecker : public IRVisitor {
 public:
  UnhoistableScalarChecker(const FunctionPtr& func, const ProgramPtr& program,
                           const std::unordered_set<const Var*>& hoistable,
                           const std::unordered_set<const Var*>& proven_fixed_scalar_params)
      : func_(func), hoistable_(hoistable), invariant_(func, proven_fixed_scalar_params) {
    for (const auto& param : func->params_) {
      if (IsScalarType(param->GetType())) scalar_params_.insert(param.get());
    }
    invariant_.SeedBoundaryDimensionSymbols(func);
    invariant_.Collect(func->body_, /*include_constant_trip_indices=*/true, program);
  }

 protected:
  void VisitExpr_(const CallPtr& op) override {
    IRVisitor::VisitExpr_(op);
    CheckArgs(op->args_, op->span_);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    IRVisitor::VisitExpr_(op);
    CheckArgs(op->args_, op->span_);
  }

 private:
  void CheckArgs(const std::vector<ExprPtr>& args, const Span& span) const {  // NOLINT(readability-*)
    for (const auto& arg : args) {
      if (!arg || !IsScalarType(arg->GetType())) continue;
      // A TaskId is never a boundary scalar — see `graph_replay::IsTaskIdScalar`.
      // It reaches here because the check runs over every Call's arguments, so
      // an `array.update_element` storing an id into a `pl.array` of TASK_ID
      // looks like a task consuming a boundary scalar. The same id written
      // straight into `deps=[...]` was always accepted, which is what makes this
      // a misclassification rather than a rule.
      if (graph_replay::IsTaskIdScalar(arg->GetType())) continue;
      auto var = AsVarLike(arg);
      if (!var) {
        // Not a bare name but an expression written inline at the call, e.g.
        // `self.kernel(a, c, idx * 128)`. Step A only hoists *named* bindings,
        // so nothing rewrites this one and the task receives a computed value
        // with no boundary slot — the same silent freeze as the named case, and
        // previously waved through because the arg is not a Var.
        CHECK_SPAN(invariant_.IsInvariant(arg), span)
            << "Graph function '" << func_->name_
            << "' computes a scalar inline in a task argument. Under host_build_graph a boundary "
               "scalar carries its parameter origin; a value computed inside the "
               "region loses that origin, so the runtime would freeze the first call's value into the "
               "recorded graph and silently reuse it on every replay. Bind it to a name first — a "
               "named value derived from this function's scalar parameters and constants is hoisted "
               "to the call site automatically.";
        continue;
      }
      if (scalar_params_.count(var.get()) != 0 || hoistable_.count(var.get()) != 0) continue;
      // Frozen, but frozen at a value every replay would recompute identically:
      // a constant-trip loop's induction variable, a boundary tensor's own
      // extent, or scalar arithmetic over those.
      if (invariant_.IsInvariant(arg)) continue;
      CHECK_SPAN(false, span)
          << "Graph function '" << func_->name_ << "' passes scalar '" << var->name_hint_
          << "' to a task, but its value can differ between calls and has nowhere to be patched. "
             "Under host_build_graph a boundary scalar carries its parameter origin; "
             "a value computed inside the region loses that origin, so the runtime would freeze the "
             "first call's value into the recorded graph and silently reuse it on every replay. "
             "Compute '"
          << var->name_hint_
          << "' at the call site and pass it in, or derive it only from this function's scalar "
             "parameters, constant-trip loop variables and constants.";
    }
  }

  FunctionPtr func_;
  const std::unordered_set<const Var*>& hoistable_;
  graph_replay::ReplayInvariantSet invariant_;
  std::unordered_set<const Var*> scalar_params_;
};

/// Replaces hoisted body variables with their new parameters and erases the
/// assignments that used to compute them — the value now arrives as an argument.
///
/// Erases scalar aliases so readers forward the boundary's InheritableScalar.
/// A surviving `int64_t n = batch;` would fail to compile; explicitly extracting
/// its value with `to<int64_t>()` would instead lose the parameter origin.
class HoistedValueRewriter : public IRMutator {
 public:
  explicit HoistedValueRewriter(const GraphPlan& plan) : erased_ifs_(plan.hoisted_scalar_if_stmts) {
    for (const auto& [index, view] : plan.writeback_views) {
      replacement_[plan.original_params[index].get()] = plan.hoisted[view.hoist_index].param;
    }
    for (const auto& h : plan.hoisted) {
      erased_assigns_.insert(h.original.get());
      if (h.expose_param) replacement_[h.original.get()] = h.param;
    }
    for (const auto& hif : plan.hoisted_scalar_ifs) {
      for (size_t i = 0; i < hif.originals.size(); ++i) {
        if (hif.expose_param[i]) replacement_[hif.originals[i].get()] = hif.params[i];
      }
    }
    // Resolve aliases in definition order after installing every hoist.
    for (const auto& [alias, target] : plan.scalar_aliases) {
      erased_assigns_.insert(alias);
      auto replacement = replacement_.find(target.get());
      replacement_.emplace(alias, replacement == replacement_.end() ? target : replacement->second);
    }
    for (const auto* alias : plan.dead_tensor_aliases) {
      erased_assigns_.insert(alias);
    }
  }

  TypePtr RewriteType(const TypePtr& type) { return RemapTypeViaVisitor(type); }

 protected:
  ExprPtr VisitExpr_(const VarPtr& op) override {
    auto it = replacement_.find(op.get());
    return it == replacement_.end() ? IRMutator::VisitExpr_(op) : it->second;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto var = AsVarLike(op->var_);
    if (var && erased_assigns_.count(var.get()) != 0) {
      return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, op->span_);
    }
    return IRMutator::VisitStmt_(op);
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    if (erased_ifs_.count(op.get()) != 0) {
      return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, op->span_);
    }
    return IRMutator::VisitStmt_(op);
  }

 private:
  std::unordered_map<const Var*, VarPtr> replacement_;
  std::unordered_set<const Var*> erased_assigns_;
  std::unordered_set<const IfStmt*> erased_ifs_;
};

/// Rebuilds one hoisted expression in terms of a call site's actual arguments.
///
/// Uses the generic mutator rather than reconstructing each operator node by
/// hand: the arithmetic family has ~28 concrete kinds, and the mutator already
/// knows how to rebuild every one of them from its reflected fields.
class ExprSubstituter : public IRMutator {
 public:
  explicit ExprSubstituter(const std::unordered_map<const Var*, ExprPtr>& binding) : binding_(binding) {}

 protected:
  ExprPtr VisitExpr_(const VarPtr& op) override {
    if (auto it = binding_.find(op.get()); it != binding_.end()) {
      return it->second;
    }
    return IRMutator::VisitExpr_(op);
  }

 private:
  const std::unordered_map<const Var*, ExprPtr>& binding_;
};

bool DerivedScalarCollector::KeepConstantLocal(const VarPtr& var, const ExprPtr& value) {
  auto type = As<ScalarType>(var->GetType());
  if (!type || !(type->dtype_.IsInt() || type->dtype_ == DataType::INDEX)) return false;
  ExprSubstituter fold_bindings(constant_scalars_);
  auto folded = arith::TryEvaluateIntConstant(fold_bindings.VisitExpr(value));
  if (!folded) return false;
  constant_scalars_.emplace(var.get(), std::make_shared<ConstInt>(*folded, type->dtype_, value->span_));
  // A derived argument or view may still use this constant. The caller can
  // rebuild that expression without adding a boundary argument for the constant.
  passthrough_.insert(var.get());
  return true;
}

/// Rewrites a Graph function's signature: drops original parameters made dead
/// by hoisting and appends the exposed hoisted tensor and scalar parameters.
[[nodiscard]] FunctionPtr ExtendGraphSignature(const FunctionPtr& func, const GraphPlan& plan,
                                               const StmtPtr& new_body) {
  std::vector<VarPtr> params;
  std::vector<ParamDirection> dirs;
  params.reserve(func->params_.size() + plan.hoisted.size());
  dirs.reserve(func->param_directions_.size() + plan.hoisted.size());
  auto returns = func->return_types_;
  for (size_t i = 0; i < func->params_.size(); ++i) {
    if (i < plan.keep_original_param.size() && !plan.keep_original_param[i]) continue;
    if (auto it = plan.writeback_views.find(i); it != plan.writeback_views.end()) {
      const auto& view = plan.hoisted[it->second.hoist_index];
      params.push_back(view.param);
      returns[it->second.return_slot] = view.param->GetType();
    } else {
      params.push_back(func->params_[i]);
    }
    if (i < func->param_directions_.size()) {
      dirs.push_back(func->param_directions_[i]);
    } else if (!func->param_directions_.empty()) {
      dirs.push_back(ParamDirection::In);
    }
  }
  // Keep the retained prefix intact until call sites have materialized
  // hoists in definition order. RebuildHoistedGraphABI orders both sides.
  for (const auto& h : plan.hoisted) {
    if (!h.expose_param || h.replaces_parent) continue;
    params.push_back(h.param);
    dirs.push_back(h.direction);
  }
  for (const auto& hif : plan.hoisted_scalar_ifs) {
    for (size_t i = 0; i < hif.params.size(); ++i) {
      if (!hif.expose_param[i]) continue;
      params.push_back(hif.params[i]);
      dirs.push_back(ParamDirection::In);
    }
  }
  auto attrs = func->attrs_;
  for (auto& [key, value] : attrs) {
    if (key != kAttrCachePolicyParams) continue;
    auto& policies = std::any_cast<std::vector<std::pair<int32_t, int>>&>(value);
    for (auto& policy : policies) policy.first = plan.retained_indices.at(policy.first);
    policies.erase(
        std::remove_if(policies.begin(), policies.end(), [](const auto& policy) { return policy.first < 0; }),
        policies.end());
  }
  return std::make_shared<Function>(func->name_, std::move(params), std::move(dirs), std::move(returns),
                                    new_body, func->span_, func->func_type_, func->level_, func->role_,
                                    std::move(attrs), func->requires_runtime_binding_, func->ir_stage_);
}

// ---------------------------------------------------------------------------
// Step D — boundary legality
// ---------------------------------------------------------------------------

/// Static trip count of @p op, or nullopt when it is not provable here.
///
/// Computed in unsigned arithmetic. `stop - start`, `-step` and the round-up
/// `distance + stride - 1` all overflow int64_t on extreme bounds — `start =
/// INT64_MIN, stop = 0, step = 1` wraps to a negative span and reports a
/// zero-trip loop, which would silently drop every launch inside it from the
/// node count.
[[nodiscard]] std::optional<size_t> StaticTripCount(const ForStmtPtr& op) {
  auto start_c = As<ConstInt>(op->start_);
  auto stop_c = As<ConstInt>(op->stop_);
  auto step_c = As<ConstInt>(op->step_);
  if (!start_c || !stop_c || !step_c || step_c->value_ == 0) return std::nullopt;
  const int64_t start = start_c->value_;
  const int64_t stop = stop_c->value_;
  const int64_t step = step_c->value_;
  if (step > 0 ? stop <= start : stop >= start) return 0;
  const auto u_start = static_cast<uint64_t>(start);
  const auto u_stop = static_cast<uint64_t>(stop);
  const auto u_step = static_cast<uint64_t>(step);
  const uint64_t distance = step > 0 ? u_stop - u_start : u_start - u_stop;
  const uint64_t stride = step > 0 ? u_step : uint64_t{0} - u_step;
  return static_cast<size_t>(distance / stride + (distance % stride != 0 ? 1 : 0));
}

/// True when @p call becomes a submitted task, in the sense codegen means it.
///
/// Matching codegen rather than "is this a call to a function": `system.task_dummy`
/// is an *operator*, and codegen emits `rt_submit_dummy_task` for it — a real
/// node in the recording. `ExpandManualPhaseFence` inserts those automatically,
/// so a Graph body carries nodes its author never wrote, and counting only
/// GlobalVar calls under-reports the topology.
[[nodiscard]] bool IsTaskLaunch(const CallPtr& call) {
  // Matching codegen rather than "is this a call to a function":
  // `system.task_dummy` is an *operator*, and codegen emits
  // `rt_submit_dummy_task` for it — a real node in the recording.
  // `ExpandManualPhaseFence` inserts those automatically, so a Graph body
  // carries nodes its author never wrote.
  return As<GlobalVar>(call->op_) != nullptr || IsOp(call, "system.task_dummy");
}

/// True when @p call is an allocation codegen batches into an `alloc_tensors`.
///
/// Counted separately from a launch because the mapping is not one-to-one: the
/// runtime records each `alloc_tensors` as one kernel-less node, and codegen
/// packs up to `kAllocTensorsArgs` adjacent creates into one call. `tensor.full`
/// is deliberately absent — orchestration codegen has no lowering for it and
/// rejects it as a misplaced tensor op, so calling it an allocation node here
/// would let a Graph past this pass and fail later inside codegen.
[[nodiscard]] bool IsAllocation(const CallPtr& call) { return IsOp(call, "tensor.create"); }

/// Saturating add/multiply, so a nested-loop product cannot wrap into a small
/// number and report a limit violation as a passing count.
[[nodiscard]] size_t SatAdd(size_t a, size_t b) {
  return a > std::numeric_limits<size_t>::max() - b ? std::numeric_limits<size_t>::max() : a + b;
}
[[nodiscard]] size_t SatMul(size_t a, size_t b) {
  if (a == 0 || b == 0) return 0;
  return a > std::numeric_limits<size_t>::max() / b ? std::numeric_limits<size_t>::max() : a * b;
}

/// Counts the tasks a Graph body launches, which become the recorded nodes.
///
/// A launch inside a loop is counted once per iteration, not once per call site:
/// `for i in pl.range(2000): self.kernel(...)` records two thousand nodes, and a
/// lexical count would wave it past the runtime's limit and produce a recording
/// the runtime then refuses to cache.
///
/// That forces the harder question the count alone hides. A recording is made on
/// the first call and replayed unchanged, so the topology must be the same on
/// every call — which it is not when the number of launches depends on a value
/// that changes between calls. A loop whose bounds are not compile-time
/// constants, a `while`, and a runtime `if` around a launch are therefore all
/// rejected rather than counted: the alternative is a graph recorded from call
/// one and silently replayed for call two, which is a wrong answer with no
/// diagnostic anywhere.
///
/// One post-order walk answers all of it. Each control-flow node runs its
/// subtree with a fresh accumulator and reads the result back, so "does this
/// contain a launch" is just "did the subtree count anything" — no separate
/// scan, and every node is visited exactly once. A loop's bounds are counted
/// inside its own scale, which over-counts a launch in a loop bound; that shape
/// does not survive the earlier passes, and over-counting can only make the
/// limit stricter, never miss a violation.
class GraphNodeCounter : public IRVisitor {
 public:
  GraphNodeCounter(FunctionPtr func, ProgramPtr program, const std::unordered_set<const Var*>& fixed_scalars)
      : func_(std::move(func)), program_(std::move(program)), invariant_(func_, fixed_scalars) {
    invariant_.SeedBoundaryDimensionSymbols(func_);
    invariant_.Collect(func_->body_, /*include_constant_trip_indices=*/true, program_);
  }

  [[nodiscard]] size_t min_count() const { return counts_.first; }
  [[nodiscard]] size_t count() const { return counts_.second; }

 protected:
  void VisitExpr_(const CallPtr& op) override {
    IRVisitor::VisitExpr_(op);
    if (IsTaskLaunch(op)) AddNodes(1, 1);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    IRVisitor::VisitExpr_(op);
    AddNodes(1, 1);
  }

  /// Charges the allocations in a statement list the nodes codegen will emit.
  ///
  /// Exact, not an estimate. Codegen collects every eligible `tensor.create` in
  /// the list — an intervening launch does not close the batch — and packs them
  /// `kAllocTensorsArgs` to an `alloc_tensors`, one recorded node each.
  /// Creates after a possible assertion and those depending on local values
  /// stay in statement order and each count as one node.
  void VisitStmt_(const SeqStmtsPtr& op) override {
    size_t batchable = 0;
    const size_t batch_limit = allocation_barriers_.BatchLimit(op->stmts_);
    std::unordered_set<const Var*> locally_defined;
    for (size_t i = 0; i < op->stmts_.size(); ++i) {
      const auto& stmt = op->stmts_[i];
      auto assign = As<AssignStmt>(stmt);
      auto call = assign ? As<Call>(assign->value_) : nullptr;
      if (call && IsAllocation(call)) {
        batched_.insert(stmt.get());
        const bool joins_batch =
            i < batch_limit && !alloc_batching::CreateShapeRefsAnyOf(call, locally_defined) &&
            (!alloc_batching::IsInjectedGMPipeCreateVar(assign->var_) ||
             alloc_batching::GMPipeCreateJoinsBatch(op->stmts_, i, assign->var_, program_, locally_defined,
                                                    gm_pipe_consumers_));
        if (joins_batch) {
          ++batchable;
        } else {
          AddNodes(1, 1);
          locally_defined.insert(assign->var_.get());
        }
      } else if (assign && assign->var_) {
        locally_defined.insert(assign->var_.get());
      }
      VisitStmt(stmt);
    }
    const size_t nodes = alloc_batching::BatchedAllocationNodes(batchable);
    AddNodes(nodes, nodes);
  }

  /// An allocation outside any statement list — a loop body that is a single
  /// assign, say — is a batch of one.
  void VisitStmt_(const AssignStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    auto call = As<Call>(op->value_);
    if (call && IsAllocation(call) && batched_.count(op.get()) == 0) AddNodes(1, 1);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    const auto launched = CountSubtree([&] { IRVisitor::VisitLoopStmt_(op); });
    auto for_stmt = As<ForStmt>(op);
    if (!for_stmt) {
      CHECK_SPAN(launched.second == 0, op->span_)
          << "Graph function '" << func_->name_
          << "' launches tasks inside a while loop. Its iteration count is a runtime value, so the "
             "recorded topology would be whatever the first call happened to produce. Move the loop "
             "outside the Graph function.";
      return;
    }
    const auto [minimum, maximum] = launched;
    if (maximum == 0) return;
    auto trips = StaticTripCount(for_stmt);
    CHECK_SPAN(trips.has_value(), op->span_)
        << "Graph function '" << func_->name_
        << "' launches tasks inside a loop whose trip count is not a compile-time constant. The "
           "recorded graph fixes the task topology on the first call and replays it unchanged, so a "
           "launch count that can differ between calls would silently replay the first call's "
           "topology. Give the loop constant bounds, or move it outside the Graph function.";
    AddNodes(SatMul(minimum, *trips), SatMul(maximum, *trips));
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    const auto then_nodes = CountSubtree([&] { VisitControlFlowBody(op->then_body_); });
    const auto else_nodes = op->else_body_ ? CountSubtree([&] { VisitControlFlowBody(op->else_body_); })
                                           : std::pair<size_t, size_t>{};
    const size_t maximum = std::max(then_nodes.second, else_nodes.second);
    for (const auto& var : op->return_vars_) VisitExpr(var);
    CHECK_SPAN(maximum == 0 || invariant_.IsInvariant(op->condition_), op->span_)
        << "Graph function '" << func_->name_
        << "' launches tasks inside a conditional. Which branch ran on the first call is baked into "
           "the recording and replayed for every later call, so the condition would stop having any "
           "effect. Hoist the branch to the call site and give each arm its own Graph function.";
    AddNodes(std::min(then_nodes.first, else_nodes.first), maximum);
  }

 private:
  void AddNodes(size_t minimum, size_t maximum) {
    counts_.first = SatAdd(counts_.first, minimum);
    counts_.second = SatAdd(counts_.second, maximum);
  }

  /// Run @p walk with a fresh accumulator and return its node bounds.
  template <typename F>
  std::pair<size_t, size_t> CountSubtree(F&& walk) {
    const auto saved = std::exchange(counts_, {});
    walk();
    return std::exchange(counts_, saved);
  }

  FunctionPtr func_;
  ProgramPtr program_;
  graph_replay::ReplayInvariantSet invariant_;
  std::pair<size_t, size_t> counts_{};
  alloc_batching::GMPipeConsumerIndex gm_pipe_consumers_;
  alloc_batching::AllocationBarriers allocation_barriers_;
  std::unordered_set<const Stmt*> batched_;
};

/// Rejects allocations a recording cannot reproduce.
///
/// Two separate problems, both silent:
///
/// * `tensor.full` has no orchestration lowering at all — codegen rejects it as
///   a misplaced tensor op. Left unchecked, a Graph carrying one passes every
///   check here and fails inside codegen as an internal error.
/// * `tensor.create` is supported, but recording copies the `TensorCreateInfo`
///   shape into the node and derives the output's address from it; replay never
///   re-runs the body. GraphConfig selects a recording by its structural inputs,
///   so a different keyed extent selects a recording with its own buffer layout.
///   An extent that cannot be derived from recording-time inputs is rejected.
class TensorFullChecker : public IRVisitor {
 public:
  explicit TensorFullChecker(FunctionPtr func) : func_(std::move(func)) {}

 protected:
  void VisitExpr_(const CallPtr& op) override {
    IRVisitor::VisitExpr_(op);
    CHECK_SPAN(!IsOp(op, "tensor.full"), op->span_)
        << "Graph function '" << func_->name_
        << "' calls tensor.full inside the region. Orchestration codegen has no lowering for it and "
           "rejects it as a misplaced tensor op, so the Graph would fail in codegen rather than here. "
           "Allocate in the caller and pass the tensor in as a pl.InOut parameter.";
  }

 private:
  FunctionPtr func_;
};

class RegionAllocationChecker : public IRVisitor {
 public:
  RegionAllocationChecker(FunctionPtr func, const ProgramPtr& program,
                          const std::unordered_set<const Var*>& config_scalars)
      : func_(std::move(func)), config_invariant_(func_, config_scalars) {
    config_invariant_.SeedBoundaryDimensionSymbols(func_);
    config_invariant_.Collect(func_->body_, /*include_constant_trip_indices=*/true, program);
  }

 protected:
  void VisitExpr_(const CallPtr& op) override {
    IRVisitor::VisitExpr_(op);
    CHECK_SPAN(!IsOp(op, "tensor.full"), op->span_)
        << "Graph function '" << func_->name_
        << "' calls tensor.full inside the region. Orchestration codegen has no lowering for it and "
           "rejects it as a misplaced tensor op, so the Graph would fail in codegen rather than here. "
           "Allocate in the caller and pass the tensor in as a pl.InOut parameter.";
    if (!IsOp(op, "tensor.create")) return;
    auto tensor = AsTensorTypeLike(op->GetType());
    if (!tensor) return;
    for (const auto& extent : tensor->shape_) {
      CHECK_SPAN(IsLiteralScalarExpr(extent) || config_invariant_.IsInvariant(extent), op->span_)
          << "Graph function '" << func_->name_
          << "' allocates a tensor whose shape cannot be keyed in GraphConfig (it depends on "
             "in-graph task outputs or tensor data). Compute the shape before the Graph or "
             "allocate it in the caller and pass it in as a pl.InOut parameter.";
    }
  }

 private:
  FunctionPtr func_;
  graph_replay::ReplayInvariantSet config_invariant_;
};

/// Rejects a launch whose core count replay cannot reproduce.
///
/// Recording stores the launch spec into the node — `logical_block_num =
/// block_num` — and replay copies it straight back (`slot.logical_block_num =
/// source.logical_block_num`). Only boundary tensors and boundary *scalar slots*
/// are refreshed; the block count is not. A `core_num` read from a boundary
/// scalar is frozen within one recording. GraphConfig uses the structural
/// input to select the recording, so a changed value can select another width.
///
/// The effective core count is resolved the way codegen resolves it — the launch
/// carries it for a direct `pl.spmd_submit`, the callee for a scope-based
/// `pl.spmd` or Group wrapper — so the two agree on what is being checked.
class LaunchSpecChecker : public IRVisitor {
 public:
  LaunchSpecChecker(FunctionPtr func, ProgramPtr program,
                    std::unordered_set<const Var*>* width_locals = nullptr,
                    const std::unordered_set<const Var*>& config_scalars = {}, bool collect_only = false)
      : func_(std::move(func)),
        program_(std::move(program)),
        width_locals_(width_locals),
        config_invariant_(func_, config_scalars),
        collect_only_(collect_only) {
    if (!collect_only_) {
      config_invariant_.SeedBoundaryDimensionSymbols(func_);
      config_invariant_.Collect(func_->body_, /*include_constant_trip_indices=*/true, program_);
    }
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (width_locals_) definitions_.try_emplace(op->var_.get(), WidthSources{op->value_, nullptr});
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    if (!width_locals_ || op->return_vars_.empty() || !op->HasElse()) return;
    const auto& then_values = op->then_body_->yield_values_;
    const auto& else_values = op->else_body_->yield_values_;
    const size_t count = std::min({op->return_vars_.size(), then_values.size(), else_values.size()});
    for (size_t i = 0; i < count; ++i) {
      definitions_.try_emplace(op->return_vars_[i].get(), WidthSources{then_values[i], else_values[i]});
    }
  }

  void VisitStmt_(const SpmdScopeStmtPtr& op) override {
    Check(op->core_num_, nullptr, op->span_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallPtr& op) override {
    IRVisitor::VisitExpr_(op);
    auto callee = Callee(op->op_);
    Check(alloc_batching::EffectiveCoreNum(op, callee), callee, op->span_);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    IRVisitor::VisitExpr_(op);
    // `core_num_` is the Submit's own field; the wrapper attr is the fallback,
    // matching SubmitToCallView's surfacing of kAttrCoreNum.
    ExprPtr core_num = op->core_num_.value_or(nullptr);
    auto callee = Callee(op->op_);
    if (!core_num && callee) core_num = callee->GetAttr<ExprPtr>(kAttrCoreNum, nullptr);
    Check(core_num, callee, op->span_);
  }

 private:
  [[nodiscard]] FunctionPtr Callee(const OpPtr& callee_op) const {
    auto gvar = As<GlobalVar>(callee_op);
    if (!gvar || !program_) return nullptr;
    return program_->GetFunction(gvar->name_);
  }

  [[nodiscard]] bool IsProvablyPositiveDivisor(const ExprPtr& expr, std::unordered_set<const Var*>& active) {
    if (!expr) return false;
    if (auto ci = As<ConstInt>(expr)) return ci->value_ > 0;
    if (auto call = As<Call>(expr); graph_replay::IsResourceCountQuery(call)) {
      return true;
    }
    if (auto max_e = As<Max>(expr)) {
      return IsProvablyPositiveDivisor(max_e->left_, active) ||
             IsProvablyPositiveDivisor(max_e->right_, active);
    }
    if (auto min_e = As<Min>(expr)) {
      return IsProvablyPositiveDivisor(min_e->left_, active) &&
             IsProvablyPositiveDivisor(min_e->right_, active);
    }
    if (auto cast = As<Cast>(expr)) {
      const auto from = As<ScalarType>(cast->operand_->GetType());
      const auto to = As<ScalarType>(cast->GetType());
      const auto positive_bits = [](DataType dtype) -> size_t {
        if (dtype.IsUnsignedInt()) return dtype.GetBit();
        if (dtype.IsSignedInt() || dtype == DataType::INDEX) return dtype.GetBit() - 1;
        return 0;
      };
      if (!from || !to) return false;
      const auto source_bits = positive_bits(from->dtype_);
      if (source_bits != 0 && positive_bits(to->dtype_) >= source_bits) {
        return IsProvablyPositiveDivisor(cast->operand_, active);
      }
      // A narrowing cast can turn a positive operand into zero or a negative value.
      // Permit it only when the range proof includes the conversion itself.
      const auto range = graph_replay::GetSafeWidthRange(cast);
      return range && range->min > 0;
    }
    if (auto var = AsVarLike(expr)) {
      if (const auto proof = positive_divisor_proofs_.find(var.get());
          proof != positive_divisor_proofs_.end()) {
        return proof->second;
      }
      auto it = definitions_.find(var.get());
      if (it == definitions_.end() || !active.insert(var.get()).second) return false;
      bool any = false;
      bool all_pos = true;
      for (const auto& src : it->second) {
        if (!src) continue;
        any = true;
        if (!IsProvablyPositiveDivisor(src, active)) {
          all_pos = false;
          break;
        }
      }
      active.erase(var.get());
      const bool positive = any && all_pos;
      // SSA definitions dominate their uses. Cache each completed proof so shared
      // predecessors are visited once, even across multiple launch widths.
      positive_divisor_proofs_.emplace(var.get(), positive);
      return positive;
    }
    return false;
  }

  [[nodiscard]] bool IsRenderableConfigWidthSource(const ExprPtr& expr) {
    std::unordered_set<const Var*> active;
    return graph_replay::IsRenderableGraphCoreNum(
        expr, [&](const ExprPtr& divisor) { return IsProvablyPositiveDivisor(divisor, active); });
  }

  // Follow each source SSA binding at most once, even when a launch or two
  // different widths reuse the same constant.
  void RecordWidthLocals(const ExprPtr& width, const Span& span, bool check_config_width = false) {
    var_collectors::VarDefUseCollector uses;
    uses.VisitExpr(width);
    std::vector<const Var*> pending = std::move(uses.var_uses_ordered);
    while (!pending.empty()) {
      const auto* var = pending.back();
      pending.pop_back();
      if (!As<ScalarType>(var->GetType())) continue;
      auto definition = definitions_.find(var);
      if (definition == definitions_.end() || !width_locals_->insert(var).second) continue;
      for (const auto& source : definition->second) {
        if (!source) continue;
        if (check_config_width && !IsRenderableConfigWidthSource(source)) {
          // Step A can replace an SSA assignment or a scalar If result with a
          // parameter. Validate both branches before that hides their arithmetic.
          auto closed = resource_counts_.Resolve(source, func_, nullptr);
          CHECK_SPAN(graph_replay::GetSafeWidthRange(closed).has_value(), span)
              << "Graph function '" << func_->name_
              << "' launches a task whose core_num uses unsupported "
                 "GraphConfig-keyable arithmetic in a local binding ("
              << pypto::ir::PythonPrint(source) << "). Pass a precomputed integer width to the Graph.";
        }
        var_collectors::VarDefUseCollector inputs;
        inputs.VisitExpr(source);
        pending.insert(pending.end(), inputs.var_uses_ordered.begin(), inputs.var_uses_ordered.end());
      }
    }
  }

  void Check(const ExprPtr& core_num, const FunctionPtr& callee, const Span& span) {
    if (!core_num) return;
    bool too_large = false;
    auto width = resource_counts_.Resolve(core_num, func_, callee, &too_large);
    if (!width && IsLiteralScalarExpr(core_num)) width = core_num;
    if (width) {
      CHECK_SPAN(graph_replay::IsSafePositiveLaunchWidth(width), span)
          << "Graph function '" << func_->name_
          << "' launches a task whose core_num cannot be proven safe and strictly positive for every "
             "available resource count. Use a positive literal or bound the resource expression "
             "without relying on a Graph conditional.";
      if (width_locals_) RecordWidthLocals(core_num, span);
      return;
    }
    CHECK_SPAN(!too_large, span)
        << "Graph function '" << func_->name_
        << "' has a resource-width expression that is too large after expanding local bindings. "
           "Use a simpler core_num expression.";
    if (collect_only_) {
      if (width_locals_) RecordWidthLocals(core_num, span, /*check_config_width=*/true);
      return;
    }
    if (config_invariant_.IsInvariant(core_num) && graph_replay::IsRenderableGraphCoreNum(core_num)) {
      return;
    }
    CHECK_SPAN(false, span)
        << "Graph function '" << func_->name_
        << "' launches a task whose core_num is neither a safe resource-width expression nor a "
           "GraphConfig-keyable integer scalar (it depends on in-graph task outputs or tensor data). "
           "Compute core_num before the Graph, or move the launch to the call site.";
  }

  FunctionPtr func_;
  ProgramPtr program_;
  std::unordered_set<const Var*>* width_locals_;
  graph_replay::ReplayInvariantSet config_invariant_;
  bool collect_only_ = false;
  // An assignment has one source. A scalar If result has one per branch.
  using WidthSources = std::array<ExprPtr, 2>;
  std::unordered_map<const Var*, WidthSources> definitions_;
  std::unordered_map<const Var*, bool> positive_divisor_proofs_;
  graph_replay::ResourceCountResolver resource_counts_;
};

/// Rejects a Graph calling another Graph.
class NestedGraphChecker : public IRVisitor {
 public:
  NestedGraphChecker(FunctionPtr func, ProgramPtr program)
      : func_(std::move(func)), program_(std::move(program)) {}

 protected:
  void VisitExpr_(const CallPtr& op) override {
    IRVisitor::VisitExpr_(op);
    Check(op->op_, op->span_);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    IRVisitor::VisitExpr_(op);
    Check(op->op_, op->span_);
  }

 private:
  void Check(const OpPtr& callee_op, const Span& span) const {
    auto gvar = As<GlobalVar>(callee_op);
    if (!gvar || !program_) return;
    auto callee = program_->GetFunction(gvar->name_);
    if (!callee || callee->func_type_ != FunctionType::Graph) return;
    CHECK_SPAN(false, span) << "Graph function '" << func_->name_ << "' calls Graph function '"
                            << callee->name_
                            << "'. Nested graphs are not supported: the runtime cannot record a graph "
                               "from inside one it is already recording, so the inner call would make "
                               "the whole region uncacheable. Inline one of them, or call both from the "
                               "orchestration entry.";
  }

  FunctionPtr func_;
  ProgramPtr program_;
};

/// Validates a Graph function's signature against the runtime's boundary rules.
void CheckGraphSignature(const FunctionPtr& func) {
  size_t tensor_params = 0;
  size_t scalar_params = 0;
  // `param_directions_` is not guaranteed to be as long as `params_` at every
  // point in the pipeline — `window_externalization` guards the same access —
  // and a Graph reaches this check before the pass that would normalise it. A
  // missing entry is not a legality violation to report, so treat it as the
  // default `In` rather than reading out of bounds.
  for (size_t i = 0; i < func->params_.size(); ++i) {
    const auto& param = func->params_[i];
    const auto dir = i < func->param_directions_.size() ? func->param_directions_[i] : ParamDirection::In;
    // A tensor-only return list cannot expose writes to an external TaskId
    // array. Those ids belong to the recording and are invalid on replay.
    if (auto array = As<ArrayType>(param->GetType()); array && array->dtype_ == DataType::TASK_ID) {
      CHECK_SPAN(dir == ParamDirection::In, param->span_)
          << "Graph function '" << func->name_
          << "' writes an external TaskId array. Use explicit graph dependencies and its completion ID "
             "instead.";
    }
    if (IsBoundaryScalarType(param->GetType())) {
      CHECK_SPAN(dir == ParamDirection::In, param->span_)
          << "Graph function '" << func->name_ << "' declares scalar parameter '" << param->name_hint_
          << "' as " << (dir == ParamDirection::Out ? "Out" : "InOut")
          << ". A boundary scalar is passed by value and replayed from the call site, so it can only "
             "be an input.";
      ++scalar_params;
      continue;
    }
    ++tensor_params;
    // ParamDirection describes access, not allocation. An Out parameter may
    // receive an existing tensor; call-site directions distinguish that from
    // runtime-allocated Output, which a Graph boundary cannot represent.
  }

  CHECK_SPAN(tensor_params >= 1, func->span_)
      << "Graph function '" << func->name_
      << "' takes no tensor parameters. A graph with an empty boundary has nothing to patch on "
         "replay and the runtime refuses to cache it.";
  CHECK_SPAN(tensor_params <= kMaxBoundaryTensors, func->span_)
      << "Graph function '" << func->name_ << "' takes " << tensor_params
      << " tensor parameters, over the runtime's boundary limit of " << kMaxBoundaryTensors
      << ". Pack several of them into one larger tensor and slice it inside the region.";
  // The boundary is a fixed-size `GraphTaskArgs = Arg<GRAPH_MAX_TENSOR_ARGS,
  // GRAPH_MAX_SCALAR_ARGS>`, and Step A *adds* scalar parameters, so a signature
  // that fit before hoisting can stop fitting after. Checked after Step A has
  // run for that reason.
  CHECK_SPAN(scalar_params <= kMaxBoundaryScalars, func->span_)
      << "Graph function '" << func->name_ << "' takes " << scalar_params
      << " scalar parameters, over the runtime's boundary limit of " << kMaxBoundaryScalars
      << ". Some of these may have been added by hoisting values the body derived; compute them at "
         "the call site and pass fewer, or split the region.";
}

/// Rejects a Graph that returns a value the caller could consume.
///
/// `return c` where `c` is an InOut parameter is the DSL's spelling for writing
/// in place, and lowers to an alias rather than a value — that is fine. A
/// genuinely new body value is not: the body is skipped on a cache hit, so no
/// scalar or recorded-local TaskId it computes exists at the replay call site.
/// A submit's outer completion id is separate from these function returns.
///
/// The parameter is matched by *lineage*, not by pointer identity. By the time
/// this pass runs, `OutlineIncoreScopes` has rewritten an in-place body into a
/// call, so the returned value is a rebind of the parameter rather than the
/// parameter node:
///
///     c_1 = layer_incore_0(a, c)
///     return c_1
///
/// That is the shape *every* Graph body with a device scope has here, so an
/// identity match would reject the whole feature while still passing a unit
/// test that stops before the outliner. `ReturnedParamIndices` follows SSA
/// rebinds and recurses through the callee, and yields nullopt for a genuinely
/// computed value — including a scalar, which it resolves only when the return
/// literally is a scalar param.
void CheckGraphReturns(const FunctionPtr& func, const ProgramPtr& program) {
  auto return_stmt = return_lineage::FindFirstReturn(func->body_);
  if (!return_stmt || return_stmt->value_.empty()) return;

  const auto returned_params = return_lineage::ReturnedParamIndices(func, program);
  for (size_t i = 0; i < return_stmt->value_.size(); ++i) {
    const bool writes_back_a_param = i < returned_params.size() && returned_params[i].has_value();
    CHECK_SPAN(writes_back_a_param, return_stmt->span_)
        << "Graph function '" << func->name_ << "' returns a value it computed rather than one of its "
        << "own parameters. The Graph body is skipped on a cache hit, so its computed return values are "
           "unavailable. "
           "Write the result "
           "into an InOut parameter and return that parameter instead.";
  }
}

/// Validates a Graph call site.
class GraphCallSiteChecker : public IRVisitor {
 public:
  GraphCallSiteChecker(FunctionPtr caller, ProgramPtr program)
      : caller_(std::move(caller)), program_(std::move(program)) {}

 protected:
  void VisitExpr_(const CallPtr& op) override {
    IRVisitor::VisitExpr_(op);
    auto callee = LookupGraph(op->op_);
    if (!callee) {
      CHECK_SPAN(!op->HasAttr(kAttrCalendarHash), op->span_)
          << "Call to non-Graph target '" << (op->op_ ? op->op_->name_ : "<null>")
          << "' carries calendar_hash. calendar_hash is only valid on FunctionType.Graph calls/submits.";
      CHECK_SPAN(!op->HasAttr(kAttrPrestageRoots), op->span_)
          << "prestage_roots is only valid on FunctionType.Graph calls/submits.";
      return;
    }
    CheckArity(op->args_, callee, op->span_);
    CheckDirections(op->GetArgDirections(), callee, op->span_);
    CheckGraphHints(op, callee);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    IRVisitor::VisitExpr_(op);
    auto callee = LookupGraph(op->op_);
    if (!callee) {
      CHECK_SPAN(!op->HasAttr(kAttrCalendarHash), op->span_)
          << "Submit to non-Graph target '" << (op->op_ ? op->op_->name_ : "<null>")
          << "' carries calendar_hash. calendar_hash is only valid on FunctionType.Graph calls/submits.";
      CHECK_SPAN(!op->HasAttr(kAttrPrestageRoots), op->span_)
          << "prestage_roots is only valid on FunctionType.Graph calls/submits.";
      return;
    }
    CheckArity(op->args_, callee, op->span_);
    CheckDirections(op->GetArgDirections(), callee, op->span_);
    CheckGraphHints(op, callee);

    // Explicit predecessors order the outer shell. SPMD metadata instead
    // changes a kernel launch and has no meaning for this composite Graph.
    CHECK_SPAN(!op->core_num_.has_value() && !op->sync_start_, op->span_)
        << "Graph function '" << callee->name_ << "' is submitted from '" << caller_->name_
        << "' with an SPMD launch specification. Graph dispatch does not support core_num or sync_start; "
           "specify them on the kernels recorded inside the Graph instead.";
    CHECK_SPAN(!op->HasPredicate(), op->span_)
        << "Graph function '" << callee->name_ << "' is submitted from '" << caller_->name_
        << "' with a dispatch predicate. A predicate on a graph launch is neither honoured nor "
           "rejected by the runtime — it is silently zeroed — so the region would run "
           "unconditionally.";
  }

 private:
  template <typename CallT>
  void CheckGraphHints(const std::shared_ptr<const CallT>& op, const FunctionPtr& callee) const {
    for (const auto& [key, value] : op->attrs_) {
      if (key == kAttrPrestageRoots) {
        CHECK_SPAN(std::any_cast<bool>(&value) != nullptr, op->span_)
            << "Graph function '" << callee->name_ << "' has invalid prestage_roots; expected bool.";
      }
    }
    if (!op->HasAttr(kAttrCalendarHash)) return;
    auto expr = op->template GetAttr<ExprPtr>(kAttrCalendarHash, nullptr);
    CHECK_SPAN(IsValidCalendarHashExpr(expr), op->span_)
        << "Graph function '" << callee->name_ << "' called from '" << caller_->name_
        << "' has invalid calendar_hash; expected an integer scalar expression.";
  }
  [[nodiscard]] FunctionPtr LookupGraph(const OpPtr& callee_op) const {
    auto gvar = As<GlobalVar>(callee_op);
    if (!gvar || !program_) return nullptr;
    auto callee = program_->GetFunction(gvar->name_);
    if (!callee || callee->func_type_ != FunctionType::Graph) return nullptr;
    return callee;
  }

  void CheckArity(const std::vector<ExprPtr>& args, const FunctionPtr& callee, const Span& span) const {
    CHECK_SPAN(args.size() == callee->params_.size(), span)
        << "Graph function '" << callee->name_ << "' is called from '" << caller_->name_ << "' with "
        << args.size() << " argument(s) but declares " << callee->params_.size()
        << " parameter(s). A graph cannot leave outputs for the runtime to allocate, so every "
           "parameter must be passed at the call site.";
  }

  void CheckDirections(const std::vector<ArgDirection>& directions, const FunctionPtr& callee,
                       const Span& span) const {
    for (const auto direction : directions) {
      CHECK_SPAN(direction != ArgDirection::Output, span)
          << "Graph function '" << callee->name_
          << "' is called with a runtime-allocated Output argument. Allocate the tensor before "
             "the Graph and pass the existing tensor instead.";
    }
  }

  FunctionPtr caller_;
  ProgramPtr program_;
};

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

/// A Graph signature is shared across launches. A writeback is unobserved
/// only if every caller uses the SSA result through other tuple projections.
class GraphResultUses : public IRVisitor {
 public:
  explicit GraphResultUses(ProgramPtr program) : program_(std::move(program)) {}

  [[nodiscard]] bool CanReplace(const std::string& name, size_t slot) const {
    auto it = projected_.find(name);
    return it != projected_.end() && !escaped_.count(name) && !it->second.count(slot);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    auto saved = std::exchange(assignment_, op.get());
    IRVisitor::VisitStmt_(op);
    assignment_ = saved;
  }

  void VisitExpr_(const CallPtr& op) override {
    Record(op);
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    Record(op);
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const TupleGetItemExprPtr& op) override {
    auto it = results_.find(op->tuple_.get());
    if (it == results_.end()) return IRVisitor::VisitExpr_(op);
    projected_[it->second].insert(op->index_);
  }

  void VisitVarLike_(const VarPtr& op) override {
    if (auto it = results_.find(op.get()); it != results_.end()) {
      escaped_.insert(it->second);
    }
  }

 private:
  template <typename T>
  void Record(const T& op) {
    auto global = As<GlobalVar>(op->op_);
    if (!global) return;
    const auto it = program_->functions_.find(global);
    if (it == program_->functions_.end() || !it->second || it->second->func_type_ != FunctionType::Graph) {
      return;
    }
    if (!assignment_ || assignment_->value_ != op || !As<TupleType>(op->GetType())) {
      escaped_.insert(global->name_);
      return;
    }
    projected_.try_emplace(global->name_);
    results_[assignment_->var_.get()] = global->name_;
  }

  ProgramPtr program_;
  const AssignStmt* assignment_ = nullptr;
  std::unordered_map<const Expr*, std::string> results_;
  std::unordered_map<std::string, std::unordered_set<size_t>> projected_;
  std::unordered_set<std::string> escaped_;
};

/// Builds the hoisting plan for one Graph function, or an empty plan.
///
/// Append tensors before scalars in the intermediate plan. The ABI rewrite
/// orders IR arguments separately from the runtime's packed CoreTaskArgs.
[[nodiscard]] GraphPlan BuildPlan(const FunctionPtr& func, const ProgramPtr& program,
                                  const std::unordered_set<const Var*>& width_locals,
                                  const GraphResultUses& result_uses) {
  GraphPlan plan;
  plan.name = func->name_;
  if (!func->body_) return plan;

  DerivedScalarCollector collector(func, program, width_locals);
  collector.VisitStmt(func->body_);

  auto add = [&plan](const VarPtr& var, const ExprPtr& value, ParamDirection dir, bool is_tensor) {
    auto param = std::make_shared<Var>(var->name_hint_, var->GetType(), var->span_);
    plan.hoisted.push_back(HoistedValue{param, var, value, dir, is_tensor});
  };

  // Step B: a hoisted view takes the direction of the boundary tensor it views.
  //
  // Not unconditionally `In`: a region may store *through* a view back into the
  // parameter it came from. Declared `In`, codegen emits `add_input(view)`, the
  // graph launch is never registered as a writer of that buffer, and a consumer
  // downstream can be scheduled against the pre-write contents. A view cannot
  // carry wider access than the tensor it views, so the root's own direction is
  // both sufficient and never an under-declaration.
  const auto& roots = collector.tensor_root();
  const auto& created = collector.created_vars();
  std::unordered_map<const Var*, ParamDirection> param_direction;
  for (size_t i = 0; i < func->params_.size(); ++i) {
    param_direction[func->params_[i].get()] =
        i < func->param_directions_.size() ? func->param_directions_[i] : ParamDirection::In;
  }
  // Step C: a region allocation becomes an `InOut` boundary tensor.
  //
  // These parameters are introduced after direction/dependency derivation,
  // so retain conservative InOut ordering when callers reuse the allocation.
  // Existing write-only parameters remain Out; DeriveCallDirections has already
  // selected OutputExisting or promoted InOut for each original call argument.
  // `In` would under-declare: codegen would emit
  // `add_input`, the launch would never register as a writer, and a caller that
  // hoisted the create out of its own loop would get no ordering between
  // successive launches over the same buffer.
  //
  // Ahead of Step B so that a view of a hoisted allocation is appended after the
  // allocation it views. Parameter order is otherwise free — the call site binds
  // in definition order, not parameter order — but keeping the two consistent
  // makes a printed signature readable.
  for (const auto& [var, value] : collector.creates()) {
    add(var, value, ParamDirection::InOut, /*is_tensor=*/true);
  }
  for (const auto& [var, value] : collector.slices()) {
    ParamDirection dir = ParamDirection::In;
    auto root = roots.find(var.get());
    if (root != roots.end()) {
      // A view rooted at a hoisted allocation, whose direction is not in the
      // original signature to look up. It is `InOut` for the same reason the
      // allocation is: the region writes through it.
      if (created.count(root->second) != 0) {
        dir = ParamDirection::InOut;
      } else if (auto it = param_direction.find(root->second); it != param_direction.end()) {
        dir = it->second;
      }
    }
    add(var, value, dir, /*is_tensor=*/true);
  }
  // Step A: scalars last, after every tensor.
  for (const auto& [var, value] : collector.derived()) {
    add(var, value, ParamDirection::In, /*is_tensor=*/false);
  }
  for (const auto& if_stmt : collector.hoisted_scalar_ifs()) {
    HoistedScalarIf hif;
    hif.stmt = if_stmt;
    hif.originals = if_stmt->return_vars_;
    for (const auto& rv : if_stmt->return_vars_) {
      hif.params.push_back(std::make_shared<Var>(rv->name_hint_, rv->GetType(), rv->span_));
      hif.expose_param.push_back(true);
    }
    plan.hoisted_scalar_if_stmts.insert(if_stmt.get());
    plan.hoisted_scalar_ifs.push_back(std::move(hif));
  }
  plan.constant_scalars = collector.constant_scalars();
  plan.passthrough = collector.passthrough();
  // Only retain local invariants that are transitively referenced by hoisted
  // expressions/statements so call sites do not gain dead prefix bindings.
  {
    var_collectors::VarDefUseCollector hoist_uses;
    for (const auto& h : plan.hoisted) hoist_uses.VisitExpr(h.value);
    for (const auto& hif : plan.hoisted_scalar_ifs) hoist_uses.VisitStmt(hif.stmt);
    std::unordered_set<const Var*> needed(hoist_uses.var_uses.begin(), hoist_uses.var_uses.end());
    for (auto it = plan.passthrough.rbegin(); it != plan.passthrough.rend(); ++it) {
      if (needed.count(it->first) != 0) needed.insert(it->second.get());
    }
    const auto& all_invs = collector.local_invariants();
    for (auto it = all_invs.rbegin(); it != all_invs.rend(); ++it) {
      if (needed.count(it->first.get()) != 0) {
        var_collectors::VarDefUseCollector inv_uses;
        inv_uses.VisitExpr(it->second);
        needed.insert(inv_uses.var_uses.begin(), inv_uses.var_uses.end());
      }
    }
    for (const auto& inv : all_invs) {
      if (needed.count(inv.first.get()) != 0) plan.local_invariants.push_back(inv);
    }
  }
  plan.definition_index = collector.definition_index();
  plan.scalar_aliases = collector.scalar_aliases();
  plan.original_params = func->params_;
  plan.keep_original_param.assign(func->params_.size(), true);

  // Track which variables were transitively consumed by hoisted computations.
  // Only original parameters in this set become candidates for dead-boundary
  // pruning, so pre-existing unused parameters on hand-written Graph functions
  // are left untouched while parent tensors/indices made dead by hoisting are
  // removed. Keeping a dead parent tensor alongside its per-layer hoisted slice
  // causes `pypto_graph_boundary_layout` to record a varying intra-partition
  // offset between the dead parent and live slice, splitting Graph cache keys
  // across iterations and defeating replay.
  var_collectors::VarDefUseCollector hoist_refs;
  for (const auto& h : plan.hoisted) hoist_refs.VisitExpr(h.value);
  for (const auto& hif : plan.hoisted_scalar_ifs) hoist_refs.VisitStmt(hif.stmt);
  for (const auto& inv : plan.local_invariants) hoist_refs.VisitExpr(inv.second);
  std::unordered_set<const Var*> hoist_consumed(hoist_refs.var_uses.begin(), hoist_refs.var_uses.end());
  for (auto it = plan.passthrough.rbegin(); it != plan.passthrough.rend(); ++it) {
    if (hoist_consumed.count(it->first) != 0) hoist_consumed.insert(it->second.get());
  }
  for (auto it = plan.scalar_aliases.rbegin(); it != plan.scalar_aliases.rend(); ++it) {
    if (hoist_consumed.count(it->first) != 0) hoist_consumed.insert(it->second.get());
  }

  // Prune intermediate hoisted values (tensors and scalars) and original
  // parameters made dead by hoisting. Pruned intermediate hoists are still
  // computed at the call site in `CallSiteExtender` so downstream hoists can
  // read them, without occupying GraphTaskArgs slots or polluting boundary
  // alias partitions.
  const auto& tensor_aliases = collector.tensor_aliases();
  std::unordered_set<const Var*> skipped_assigns;
  for (const auto& h : plan.hoisted) skipped_assigns.insert(h.original.get());
  for (const auto& [alias, target] : plan.scalar_aliases) skipped_assigns.insert(alias);
  for (const auto& [alias, target] : tensor_aliases) skipped_assigns.insert(alias.get());

  class SurvivingUseCollector : public IRVisitor {
   public:
    SurvivingUseCollector(const std::unordered_set<const Var*>& skipped_assigns,
                          const std::unordered_set<const IfStmt*>& erased_ifs)
        : skipped_assigns_(skipped_assigns), erased_ifs_(erased_ifs) {}
    std::unordered_set<const Var*> used;
    ReturnStmtPtr returned;

    void VisitTypeExtents(const TypePtr& type) {
      if (auto tuple = As<TupleType>(type)) {
        for (const auto& element : tuple->types_) VisitTypeExtents(element);
        return;
      }
      if (auto t = AsTensorTypeLike(type)) {
        for (const auto& ext : t->shape_) VisitExpr(ext);
      }
    }

   protected:
    // Delay the terminal return until we know which of its slots escape.
    void VisitStmt_(const ReturnStmtPtr& op) override {
      if (returned) IRVisitor::VisitStmt_(returned);
      returned = op;
    }

    void VisitStmt_(const AssignStmtPtr& op) override {
      auto v = AsVarLike(op->var_);
      if (v && skipped_assigns_.count(v.get()) != 0) return;
      if (v) VisitTypeExtents(v->GetType());
      IRVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const IfStmtPtr& op) override {
      if (erased_ifs_.count(op.get()) != 0) return;
      IRVisitor::VisitStmt_(op);
    }
    void VisitExpr_(const CallPtr& op) override {
      VisitTypeExtents(op->GetType());
      IRVisitor::VisitExpr_(op);
    }
    void VisitExpr_(const SubmitPtr& op) override {
      VisitTypeExtents(op->GetType());
      IRVisitor::VisitExpr_(op);
    }
    void VisitVarLike_(const VarPtr& op) override { used.insert(op.get()); }

   private:
    const std::unordered_set<const Var*>& skipped_assigns_;
    const std::unordered_set<const IfStmt*>& erased_ifs_;
  };

  SurvivingUseCollector surviving(skipped_assigns, plan.hoisted_scalar_if_stmts);
  surviving.VisitStmt(func->body_);
  // A direct parameter return may just fill an unused ABI slot. Keep all
  // other returns live, including any whole-tuple use by another caller.
  std::unordered_map<const Var*, size_t> unused_slots;
  if (auto ret = surviving.returned; ret && ret->value_.size() == func->return_types_.size()) {
    for (size_t i = 0; i < ret->value_.size(); ++i) {
      const auto& value = ret->value_[i];
      auto var = AsVarLike(value);
      auto dir = param_direction.find(var.get());
      if (dir != param_direction.end() && dir->second != ParamDirection::In &&
          result_uses.CanReplace(func->name_, i) && unused_slots.emplace(var.get(), i).second) {
        // A discarded parent type must not make its own dynamic extents
        // live. Kept parameters and hoisted views contribute their types below.
        continue;
      }
      surviving.VisitExpr(value);
      surviving.VisitTypeExtents(func->return_types_[i]);
    }
  } else {
    // A packed return has no direct correspondence with signature slots.
    if (ret) {
      for (const auto& value : ret->value_) surviving.VisitExpr(value);
    }
    for (const auto& type : func->return_types_) surviving.VisitTypeExtents(type);
  }
  // Resolve pure bare tensor aliases backwards: keep live aliases (and mark
  // their targets and type extents used), and erase dead ones so they do not
  // keep dead parent tensors alive.
  for (auto it = tensor_aliases.rbegin(); it != tensor_aliases.rend(); ++it) {
    if (surviving.used.count(it->first.get()) != 0) {
      surviving.used.insert(it->second.get());
      surviving.VisitTypeExtents(it->first->GetType());
    } else {
      plan.dead_tensor_aliases.insert(it->first.get());
    }
  }

  // Decide surviving tensor parameters first (both hoisted and original).
  std::unordered_map<const Var*, size_t> live_views;
  for (size_t i = 0; i < plan.hoisted.size(); ++i) {
    auto& h = plan.hoisted[i];
    if (!h.is_tensor) continue;
    h.expose_param = surviving.used.count(h.original.get()) != 0;
    auto root = roots.find(h.original.get());
    if (h.expose_param && root != roots.end() && unused_slots.count(root->second)) {
      // In definition order, the first exposed view inherits the parent
      // slot. Any additional views use the usual appended arguments.
      live_views.emplace(root->second, i);
    }
  }
  for (size_t i = 0; i < func->params_.size(); ++i) {
    const auto& param = func->params_[i];
    if (IsBoundaryScalarType(param->GetType())) continue;
    if (unused_slots.count(param.get()) && !live_views.count(param.get())) continue;
    if (hoist_consumed.count(param.get()) != 0 && surviving.used.count(param.get()) == 0) {
      plan.keep_original_param[i] = false;
    }
  }

  // Preserve any pruned original tensor parameter that is the sole provider of
  // a dynamic-dimension symbol referenced directly in the surviving Graph body
  // (needed by `GenerateDynamicDimDefs` during orchestration codegen).
  {
    var_collectors::VarDefUseCollector body_defs;
    body_defs.VisitStmt(func->body_);
    std::unordered_set<const Var*> orig_param_set;
    std::unordered_set<std::string> provided_dim_names;
    for (size_t i = 0; i < func->params_.size(); ++i) {
      orig_param_set.insert(func->params_[i].get());
      if (!plan.keep_original_param[i]) continue;
      if (IsBoundaryScalarType(func->params_[i]->GetType())) {
        provided_dim_names.insert(func->params_[i]->name_hint_);
      } else if (auto t = AsTensorTypeLike(func->params_[i]->GetType())) {
        for (const auto& ext : t->shape_) {
          if (auto v = As<Var>(ext)) provided_dim_names.insert(v->name_hint_);
        }
      }
    }
    for (const auto& h : plan.hoisted) {
      if (!h.is_tensor || !h.expose_param) continue;
      if (auto t = AsTensorTypeLike(h.param->GetType())) {
        for (const auto& ext : t->shape_) {
          if (auto v = As<Var>(ext)) provided_dim_names.insert(v->name_hint_);
        }
      }
    }
    std::unordered_set<std::string> needed_free_dims;
    for (const auto* u : surviving.used) {
      if (body_defs.var_defs.count(u) != 0 || orig_param_set.count(u) != 0) continue;
      if (provided_dim_names.count(u->name_hint_) == 0) needed_free_dims.insert(u->name_hint_);
    }
    if (!needed_free_dims.empty()) {
      for (size_t i = 0; i < func->params_.size(); ++i) {
        if (plan.keep_original_param[i] || IsBoundaryScalarType(func->params_[i]->GetType())) continue;
        auto t = AsTensorTypeLike(func->params_[i]->GetType());
        if (!t) continue;
        bool provides_needed = false;
        for (const auto& ext : t->shape_) {
          if (auto v = As<Var>(ext); v && needed_free_dims.count(v->name_hint_) != 0) {
            provides_needed = true;
            break;
          }
        }
        if (provides_needed) {
          plan.keep_original_param[i] = true;
          for (const auto& ext : t->shape_) {
            if (auto v = As<Var>(ext)) needed_free_dims.erase(v->name_hint_);
          }
          if (needed_free_dims.empty()) break;
        }
      }
    }
  }

  // The live view inherits the parent's direction. Reuse both slots so that
  // other projections and the trailing Submit task ID retain their indices.
  for (size_t i = 0; i < func->params_.size(); ++i) {
    if (plan.keep_original_param[i]) continue;
    const auto* param = func->params_[i].get();
    if (auto it = live_views.find(param); it != live_views.end()) {
      plan.keep_original_param[i] = true;
      plan.writeback_views.emplace(i, GraphPlan::WritebackView{it->second, unused_slots.at(param)});
      plan.hoisted[it->second].replaces_parent = true;
    }
  }

  // `CheckGraphSignature` requires at least one tensor parameter on the boundary.
  {
    size_t kept_tensors = 0;
    for (size_t i = 0; i < func->params_.size(); ++i) {
      if (plan.keep_original_param[i] && !IsBoundaryScalarType(func->params_[i]->GetType())) {
        ++kept_tensors;
      }
    }
    for (const auto& h : plan.hoisted) {
      if (h.is_tensor && h.expose_param) ++kept_tensors;
    }
    if (kept_tensors == 0) {
      for (size_t i = 0; i < func->params_.size(); ++i) {
        if (!IsBoundaryScalarType(func->params_[i]->GetType())) {
          plan.keep_original_param[i] = true;
          break;
        }
      }
    }
  }

  // Collect scalar uses from the types of all kept tensor parameters before
  // deciding scalar liveness.
  for (size_t i = 0; i < func->params_.size(); ++i) {
    if (plan.keep_original_param[i] && !plan.writeback_views.count(i) &&
        !IsBoundaryScalarType(func->params_[i]->GetType())) {
      surviving.VisitTypeExtents(func->params_[i]->GetType());
    }
  }
  for (const auto& h : plan.hoisted) {
    if (h.is_tensor && h.expose_param) surviving.VisitTypeExtents(h.param->GetType());
  }
  // Propagate liveness backwards through scalar aliases.
  for (auto it = plan.scalar_aliases.rbegin(); it != plan.scalar_aliases.rend(); ++it) {
    if (surviving.used.count(it->first) != 0) surviving.used.insert(it->second.get());
  }
  for (auto& h : plan.hoisted) {
    if (!h.is_tensor) h.expose_param = surviving.used.count(h.original.get()) != 0;
  }
  for (auto& hif : plan.hoisted_scalar_ifs) {
    for (size_t i = 0; i < hif.originals.size(); ++i) {
      hif.expose_param[i] = surviving.used.count(hif.originals[i].get()) != 0;
    }
  }

  // Rewrite exposed hoisted tensor parameter types so any shape extent
  // referencing a hoisted scalar points to the new scalar parameter rather than
  // the erased local.
  HoistedValueRewriter param_type_rewriter(plan);
  for (auto& h : plan.hoisted) {
    if (!h.is_tensor || !h.expose_param) continue;
    auto new_type = param_type_rewriter.RewriteType(h.param->GetType());
    if (new_type.get() != h.param->GetType().get()) {
      h.param = std::make_shared<Var>(h.param->name_hint_, std::move(new_type), h.param->span_);
    }
  }

  plan.retained_indices.reserve(plan.keep_original_param.size());
  for (bool keep : plan.keep_original_param) {
    plan.retained_indices.push_back(keep ? static_cast<int32_t>(plan.retained_count++) : -1);
  }
  return plan;
}

/// Rewrites every call site of a planned Graph to supply the hoisted scalars.
class CallSiteExtender : public IRMutator {
 public:
  CallSiteExtender(ProgramPtr program, const std::unordered_map<std::string, GraphPlan>& plans)
      : program_(std::move(program)), plans_(plans) {}

 protected:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto base = IRMutator::VisitExpr_(op);
    auto call = As<Call>(base);
    if (!call) return base;
    const auto* plan = LookupPlan(call->op_);
    if (plan == nullptr) return call;

    auto type = call->GetType();
    auto new_args = AppendHoistedArgs(*plan, call->op_, call->args_, type);
    auto attrs = ExtendCallAttrs(call->attrs_, *plan);
    return std::make_shared<Call>(call->op_, std::move(new_args), call->kwargs_, std::move(attrs), type,
                                  call->span_);
  }

  ExprPtr VisitExpr_(const SubmitPtr& op) override {
    auto base = IRMutator::VisitExpr_(op);
    auto submit = As<Submit>(base);
    if (!submit) return base;
    const auto* plan = LookupPlan(submit->op_);
    if (plan == nullptr) return submit;

    auto type = submit->GetType();
    auto new_args = AppendHoistedArgs(*plan, submit->op_, submit->args_, type);
    auto attrs = ExtendCallAttrs(submit->attrs_, *plan);
    return std::make_shared<Submit>(submit->op_, std::move(new_args), submit->deps_, submit->kwargs_,
                                    std::move(attrs), type, submit->span_, submit->core_num_,
                                    submit->sync_start_, submit->allow_early_resolve_, submit->predicate_);
  }

  ExprPtr VisitExpr_(const TupleGetItemExprPtr& op) override {
    auto tuple = BindInlineLaunch(VisitExpr(op->tuple_));
    if (tuple == op->tuple_) return op;
    return std::make_shared<TupleGetItemExpr>(tuple, op->index_, op->span_);
  }

  /// Splice any bindings synthesised while rewriting this statement's
  /// expression in ahead of it.
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    pending_prefix_.clear();
    auto stmt = IRMutator::VisitStmt_(op);
    auto assign = As<AssignStmt>(stmt);
    // A replacement changes the physical tuple type, even though no user
    // reads that slot. Rebind projections to the new SSA definition.
    if (assign && assign->value_->GetType() != op->value_->GetType() &&
        As<TupleType>(assign->value_->GetType()) && transform_utils::AsCallOrSubmitView(op->value_)) {
      auto result = std::make_shared<Var>(op->var_->name_hint_, assign->value_->GetType(), op->var_->span_);
      var_remap_[op->var_.get()] = result;
      stmt = std::make_shared<AssignStmt>(result, assign->value_, op->span_);
    }
    return WithPrefix(std::move(stmt), op->span_);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    pending_prefix_.clear();
    auto stmt = IRMutator::VisitStmt_(op);
    return WithPrefix(std::move(stmt), op->span_);
  }

  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override {
    pending_prefix_.clear();
    auto stmt = IRMutator::VisitStmt_(op);
    return WithPrefix(std::move(stmt), op->span_);
  }

  ControlFlowBodyPtr VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    auto stmts = EnsureFlatSeqStmts(VisitStmt(body->stmts_), body->stmts_);
    pending_prefix_.clear();
    std::vector<ExprPtr> values;
    values.reserve(body->yield_values_.size());
    for (const auto& value : body->yield_values_) values.push_back(BindInlineLaunch(VisitExpr(value)));

    if (stmts == body->stmts_ && values == body->yield_values_ && pending_prefix_.empty()) return body;
    auto updated = std::make_shared<ControlFlowBody>(std::move(stmts), std::move(values), body->span_,
                                                     body->yield_span_);
    auto result = transform_utils::AppendInTrailingScope(updated, pending_prefix_);
    pending_prefix_.clear();
    return result;
  }

 private:
  // Bind before widening so the ordinary SSA rewrite can project the
  // logical result, including Submit's task ID, from a single launch.
  ExprPtr BindInlineLaunch(const ExprPtr& value) {
    auto call = transform_utils::AsCallOrSubmitView(value);
    if (!call || !LookupPlan(call->op_)) return value;
    auto var = std::make_shared<Var>("graph_result_" + std::to_string(next_local_++), value->GetType(),
                                     value->span_);
    pending_prefix_.push_back(std::make_shared<AssignStmt>(var, value, value->span_));
    return var;
  }

  [[nodiscard]] StmtPtr WithPrefix(StmtPtr stmt, const Span& span) {
    if (pending_prefix_.empty()) return stmt;
    std::vector<StmtPtr> stmts = std::move(pending_prefix_);
    pending_prefix_.clear();
    stmts.push_back(std::move(stmt));
    return SeqStmts::Flatten(std::move(stmts), span);
  }

  [[nodiscard]] const GraphPlan* LookupPlan(const OpPtr& op) const {
    auto gvar = As<GlobalVar>(op);
    if (!gvar || !program_) return nullptr;
    auto it = plans_.find(gvar->name_);
    return it == plans_.end() ? nullptr : &it->second;
  }

  /// Rebuild each hoisted expression against this call site's actual arguments.
  ///
  /// Each rebuilt value is bound to a fresh local rather than inlined into the
  /// argument list: orchestration codegen accepts only a Var or a literal as an
  /// argument, so an inline `i * 5120` would fail there. The binding statements
  /// accumulate in `pending_prefix_` and the statement overrides splice them in
  /// immediately before the call.
  [[nodiscard]] std::vector<ExprPtr> AppendHoistedArgs(const GraphPlan& plan, const OpPtr& callee_op,
                                                       const std::vector<ExprPtr>& old_args, TypePtr& type) {
    auto gvar = As<GlobalVar>(callee_op);
    auto callee = program_->GetFunction(gvar->name_);
    INTERNAL_CHECK(callee) << "Internal error: planned Graph '" << plan.name << "' not found in program";

    // Hoists and their intervening aliases can both depend on Graph-local constants.
    auto binding = plan.constant_scalars;
    const size_t bound = std::min(old_args.size(), plan.original_params.size());
    for (size_t i = 0; i < bound; ++i) binding[plan.original_params[i].get()] = old_args[i];

    // Replay every hoist and every alias in **definition order**.
    //
    // The body is SSA, so definition order is dependency order: a slice's offset
    // scalar is defined before the slice, an alias before whatever reads it.
    // Binding in that one order therefore satisfies every cross-reference —
    // scalar naming an earlier alias, tensor alias naming an earlier hoisted
    // view, hoisted view whose offset is an earlier hoisted scalar:
    //
    //     base  = idx * 128        // hoisted scalar
    //     alias = w                // alias of a tensor *parameter*
    //     wl    = slice(alias, base)   // hoisted view, reads both
    //
    // Splitting this into "scalars, then tensors" left `alias` unbound when the
    // tensor phase substituted `wl`, so the caller kept a name only the Graph
    // has and the printer marked it `__FREE_VAR`.
    //
    // Parameter order is unaffected: `plan.hoisted` still lists tensors before
    // scalars, and the argument append below walks that list, not this one.
    // Clone a hoisted pure scalar IfStmt into the caller with fresh SSA locals
    // so multiple call sites never collide on Var identities.
    class CallerScalarIfCloner : public IRMutator {
     public:
      CallerScalarIfCloner(const std::unordered_map<const Var*, ExprPtr>& env, int* next_local)
          : env_(env), next_local_(next_local) {}

      IfStmtPtr Clone(const IfStmtPtr& op) {
        auto cloned = As<IfStmt>(VisitStmt_(op));
        INTERNAL_CHECK(cloned != nullptr) << "Internal error: cloned HoistedScalarIf must be IfStmt";
        return cloned;
      }

     protected:
      ExprPtr VisitExpr_(const VarPtr& op) override {
        if (auto it = locals_.find(op.get()); it != locals_.end()) {
          return it->second;
        }
        if (auto it = env_.find(op.get()); it != env_.end()) {
          return it->second;
        }
        return IRMutator::VisitExpr_(op);
      }

      StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
        auto val = VisitExpr(op->value_);
        auto orig = AsVarLike(op->var_);
        auto fresh = std::make_shared<Var>(
            orig->name_hint_ + "__graph_arg" + std::to_string((*next_local_)++), val->GetType(), orig->span_);
        locals_.emplace(orig.get(), fresh);
        return std::make_shared<AssignStmt>(fresh, val, op->span_);
      }

      StmtPtr VisitStmt_(const IfStmtPtr& op) override {
        auto cond = VisitExpr(op->condition_);
        // Each branch defines distinct SSA variables. Only the IfStmt results
        // may be referenced after it, so the clone can share its local map.
        auto then_body = VisitControlFlowBody(op->then_body_);
        auto else_body = VisitControlFlowBody(op->else_body_);
        std::vector<VarPtr> new_returns;
        new_returns.reserve(op->return_vars_.size());
        for (const auto& rv : op->return_vars_) {
          auto fresh = std::make_shared<Var>(
              rv->name_hint_ + "__graph_arg" + std::to_string((*next_local_)++), rv->GetType(), rv->span_);
          locals_.emplace(rv.get(), fresh);
          new_returns.push_back(fresh);
        }
        return std::make_shared<IfStmt>(std::move(cond), std::move(then_body), std::move(else_body),
                                        std::move(new_returns), op->span_);
      }

     private:
      const std::unordered_map<const Var*, ExprPtr>& env_;
      std::unordered_map<const Var*, ExprPtr> locals_;
      int* next_local_;
    };

    std::unordered_map<const Var*, ExprPtr> local_for;
    auto bind = [&](const HoistedValue& h) {
      ExprSubstituter substitute(binding);
      auto value = substitute.VisitExpr(h.value);
      auto local = std::make_shared<Var>(h.param->name_hint_ + "__graph_arg" + std::to_string(next_local_++),
                                         value->GetType(), h.param->span_);
      pending_prefix_.push_back(std::make_shared<AssignStmt>(local, value, h.param->span_));
      if (h.expose_param) local_for[h.param.get()] = local;
      binding[h.original.get()] = local;
    };
    auto bind_local_invariant = [&](const std::pair<VarPtr, ExprPtr>& inv) {
      ExprSubstituter substitute(binding);
      auto value = substitute.VisitExpr(inv.second);
      auto local =
          std::make_shared<Var>(inv.first->name_hint_ + "__graph_inv" + std::to_string(next_local_++),
                                value->GetType(), inv.first->span_);
      pending_prefix_.push_back(std::make_shared<AssignStmt>(local, value, inv.first->span_));
      binding[inv.first.get()] = local;
    };
    auto bind_scalar_if = [&](const HoistedScalarIf& hif) {
      CallerScalarIfCloner cloner(binding, &next_local_);
      auto cloned = cloner.Clone(hif.stmt);
      pending_prefix_.push_back(cloned);
      for (size_t i = 0; i < hif.originals.size(); ++i) {
        binding[hif.originals[i].get()] = cloned->return_vars_[i];
        if (hif.expose_param[i]) local_for[hif.params[i].get()] = cloned->return_vars_[i];
      }
    };
    auto bind_alias = [&](const std::pair<const Var*, VarPtr>& a) {
      auto it = binding.find(a.second.get());
      if (it != binding.end()) binding[a.first] = it->second;
    };

    auto position = [&plan](const Var* var) {
      auto it = plan.definition_index.find(var);
      return it == plan.definition_index.end() ? std::numeric_limits<size_t>::max() : it->second;
    };

    enum class StepKind { kHoist, kLocalInvariant, kScalarIf, kAlias };
    struct ReplayItem {
      size_t pos;
      StepKind kind;
      size_t index;
    };
    std::vector<ReplayItem> items;
    items.reserve(plan.hoisted.size() + plan.local_invariants.size() + plan.hoisted_scalar_ifs.size() +
                  plan.passthrough.size());
    for (size_t i = 0; i < plan.hoisted.size(); ++i) {
      items.push_back({position(plan.hoisted[i].original.get()), StepKind::kHoist, i});
    }
    for (size_t i = 0; i < plan.local_invariants.size(); ++i) {
      items.push_back({position(plan.local_invariants[i].first.get()), StepKind::kLocalInvariant, i});
    }
    for (size_t i = 0; i < plan.hoisted_scalar_ifs.size(); ++i) {
      const size_t pos = plan.hoisted_scalar_ifs[i].originals.empty()
                             ? std::numeric_limits<size_t>::max()
                             : position(plan.hoisted_scalar_ifs[i].originals[0].get());
      items.push_back({pos, StepKind::kScalarIf, i});
    }
    for (size_t i = 0; i < plan.passthrough.size(); ++i) {
      items.push_back({position(plan.passthrough[i].first), StepKind::kAlias, i});
    }
    // Equal positions retain the insertion order of the four streams,
    // independently of the final argument order.
    std::sort(items.begin(), items.end(), [](const ReplayItem& a, const ReplayItem& b) {
      return std::tie(a.pos, a.kind, a.index) < std::tie(b.pos, b.kind, b.index);
    });

    for (const auto& item : items) {
      switch (item.kind) {
        case StepKind::kHoist:
          bind(plan.hoisted[item.index]);
          break;
        case StepKind::kLocalInvariant:
          bind_local_invariant(plan.local_invariants[item.index]);
          break;
        case StepKind::kScalarIf:
          bind_scalar_if(plan.hoisted_scalar_ifs[item.index]);
          break;
        case StepKind::kAlias:
          bind_alias(plan.passthrough[item.index]);
          break;
      }
    }

    std::vector<ExprPtr> args;
    args.reserve(old_args.size() + plan.hoisted.size());
    std::vector<TypePtr> result_types;
    if (!plan.writeback_views.empty()) {
      auto tuple = As<TupleType>(type);
      INTERNAL_CHECK(tuple) << "Expected a tuple result for Graph writeback substitution";
      result_types = tuple->types_;
    }
    for (size_t i = 0; i < old_args.size(); ++i) {
      if (i < plan.keep_original_param.size() && !plan.keep_original_param[i]) continue;
      if (auto it = plan.writeback_views.find(i); it != plan.writeback_views.end()) {
        const auto& view = plan.hoisted[it->second.hoist_index];
        auto local = local_for.at(view.param.get());
        args.push_back(local);
        // Use the caller's shape symbols and keep Submit's trailing task ID.
        INTERNAL_CHECK(it->second.return_slot < result_types.size()) << "Missing Graph writeback slot";
        result_types[it->second.return_slot] = local->GetType();
      } else {
        args.push_back(old_args[i]);
      }
    }
    if (!result_types.empty()) type = std::make_shared<TupleType>(std::move(result_types));
    for (const auto& h : plan.hoisted) {
      if (!h.expose_param || h.replaces_parent) continue;
      args.push_back(local_for.at(h.param.get()));
    }
    for (const auto& hif : plan.hoisted_scalar_ifs) {
      for (size_t i = 0; i < hif.params.size(); ++i) {
        if (!hif.expose_param[i]) continue;
        args.push_back(local_for.at(hif.params[i].get()));
      }
    }
    return args;
  }

  static std::vector<std::pair<std::string, std::any>> ExtendCallAttrs(
      std::vector<std::pair<std::string, std::any>> attrs, const GraphPlan& plan) {
    for (auto& [key, value] : attrs) {
      if (key == kAttrArgDirections) {
        auto& dirs = std::any_cast<std::vector<ArgDirection>&>(value);
        if (!dirs.empty()) dirs = AppendHoistedDirections(dirs, plan);
      } else if (key == kAttrArgDirectionOverrides) {
        // Pruning precedes tensor reordering. A removed argument's NoDep
        // must not attach to the next surviving argument.
        auto& indices = std::any_cast<std::vector<int32_t>&>(value);
        for (auto& index : indices) index = plan.retained_indices.at(index);
        indices.erase(std::remove(indices.begin(), indices.end(), -1), indices.end());
      }
    }
    return attrs;
  }

  /// Mirror the hoisted parameters' directions onto the call's direction attr,
  /// in the same order `AppendHoistedArgs` appends the arguments.
  [[nodiscard]] static std::vector<ArgDirection> AppendHoistedDirections(
      const std::vector<ArgDirection>& old_dirs, const GraphPlan& plan) {
    std::vector<ArgDirection> dirs;
    dirs.reserve(old_dirs.size() + plan.hoisted.size());
    for (size_t i = 0; i < old_dirs.size(); ++i) {
      if (i < plan.keep_original_param.size() && !plan.keep_original_param[i]) continue;
      dirs.push_back(old_dirs[i]);
    }
    for (const auto& h : plan.hoisted) {
      if (!h.expose_param || h.replaces_parent) continue;
      if (!h.is_tensor) {
        dirs.push_back(ArgDirection::Scalar);
      } else if (h.direction == ParamDirection::InOut) {
        dirs.push_back(ArgDirection::InOut);
      } else if (h.direction == ParamDirection::Out) {
        dirs.push_back(ArgDirection::OutputExisting);
      } else {
        dirs.push_back(ArgDirection::Input);
      }
    }
    for (const auto& hif : plan.hoisted_scalar_ifs) {
      for (size_t i = 0; i < hif.params.size(); ++i) {
        if (!hif.expose_param[i]) continue;
        dirs.push_back(ArgDirection::Scalar);
      }
    }
    return dirs;
  }

  ProgramPtr program_;
  const std::unordered_map<std::string, GraphPlan>& plans_;
  std::vector<StmtPtr> pending_prefix_;
  int next_local_ = 0;
};

// Only return-only If results are admitted here. Giving a merged name general
// boundary provenance would also admit views of it; DerivedScalarCollector does
// not yet prove those views' offsets. Non-return uses deliberately keep the old
// rejection until that separate proof exists.
class ReturnOnlyPhiCollector : public IRVisitor {
 public:
  std::vector<VarPtr> candidates;
  std::unordered_set<const Var*> non_return_uses;

 protected:
  void VisitStmt_(const ReturnStmtPtr&) override {}

  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    VisitControlFlowBody(op->then_body_);
    if (op->HasElse()) VisitControlFlowBody(op->else_body_);
    for (const auto& var : op->return_vars_) {
      if (var && AsTensorTypeLike(var->GetType())) candidates.push_back(var);
    }
    // return_vars are definitions, not reads of their result.
  }

  void VisitExpr_(const VarPtr& op) override { non_return_uses.insert(op.get()); }
};

class ReturnOnlyPhiRewriter : public IRMutator {
 public:
  explicit ReturnOnlyPhiRewriter(std::unordered_map<const Var*, VarPtr> aliases)
      : aliases_(std::move(aliases)) {}

 protected:
  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto rewritten = As<IfStmt>(IRMutator::VisitStmt_(op));
    std::vector<VarPtr> live_results;
    std::vector<size_t> live_slots;
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      if (aliases_.count(op->return_vars_[i].get()) != 0) continue;
      live_slots.push_back(i);
      live_results.push_back(rewritten->return_vars_[i]);
    }
    if (live_slots.size() == op->return_vars_.size()) return rewritten;

    // The return now uses the caller's descriptor. Remove the dead phi
    // positions as well, leaving the branch calls and other results intact.
    auto prune_yield = [&](const ControlFlowBodyPtr& yield) {
      auto statements = yield->stmts_->stmts_;
      std::vector<ExprPtr> values;
      size_t live_index = 0;
      for (size_t i = 0; i < yield->yield_values_.size(); ++i) {
        if (live_index < live_slots.size() && live_slots[live_index] == i) {
          values.push_back(yield->yield_values_[i]);
          ++live_index;
        } else if (As<Call>(yield->yield_values_[i]) || As<Submit>(yield->yield_values_[i])) {
          statements.push_back(std::make_shared<EvalStmt>(yield->yield_values_[i], yield->span_));
        }
      }
      return yield->WithStmts(std::move(statements))->WithYieldValues(std::move(values));
    };
    auto result = MutableCopy(rewritten);
    result->return_vars_ = std::move(live_results);
    result->then_body_ = prune_yield(rewritten->then_body_);
    if (rewritten->HasElse()) result->else_body_ = prune_yield(rewritten->else_body_);
    return result;
  }

  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override {
    std::vector<ExprPtr> values = op->value_;
    bool changed = false;
    for (auto& value : values) {
      if (auto var = AsVarLike(value)) {
        auto it = aliases_.find(var.get());
        if (it != aliases_.end()) {
          value = it->second;
          changed = true;
        }
      }
    }
    return changed ? std::make_shared<ReturnStmt>(values, op->span_) : op;
  }

 private:
  std::unordered_map<const Var*, VarPtr> aliases_;
};

[[nodiscard]] ProgramPtr CanonicalizeReturnOnlyGraphPhis(const ProgramPtr& program) {
  // The input program stays unchanged while every Graph queries return
  // lineage. Share callee summaries across those queries.
  return_lineage::ScopedTraceCache trace_cache;
  std::map<GlobalVarPtr, FunctionPtr, GlobalVarPtrLess> functions;
  bool changed = false;
  for (const auto& [gvar, func] : program->functions_) {
    functions[gvar] = func;
    if (!func || !func->body_ || func->func_type_ != FunctionType::Graph) continue;
    ReturnOnlyPhiCollector collector;
    collector.VisitStmt(func->body_);
    if (collector.candidates.empty()) continue;
    // This API requires both branches to resolve to the same complete parameter
    // descriptor. Views, fresh buffers and conflicting captures remain unknown;
    // do not substitute the weaker backing-buffer identity analysis here.
    const auto roots = return_lineage::TraceToParamIndicesForOutlining(
        collector.candidates, func->body_, func->params_, program, /*trace_if_merges=*/true);
    std::unordered_map<const Var*, VarPtr> aliases;
    for (size_t i = 0; i < collector.candidates.size() && i < roots.size(); ++i) {
      const auto& candidate = collector.candidates[i];
      if (collector.non_return_uses.count(candidate.get()) != 0 || !roots[i].has_value()) continue;
      const size_t index = roots[i].value();  // NOLINT(bugprone-unchecked-optional-access)
      if (index >= func->param_directions_.size() || func->param_directions_[index] == ParamDirection::In) {
        continue;
      }
      aliases.emplace(candidate.get(), func->params_[index]);
    }
    if (aliases.empty()) continue;
    ReturnOnlyPhiRewriter rewriter(std::move(aliases));
    auto body = rewriter.VisitStmt(func->body_);
    if (body == func->body_) continue;
    auto updated = MutableCopy(func);
    updated->body_ = std::move(body);
    functions[gvar] = updated;
    changed = true;
  }
  if (!changed) return program;
  auto updated_program = MutableCopy(program);
  updated_program->functions_ = std::move(functions);
  return updated_program;
}

[[nodiscard]] ProgramPtr TransformProgram(const ProgramPtr& input_program) {
  if (!input_program) return input_program;
  ProgramPtr program = input_program;

  bool has_graph = false;
  for (const auto& [gvar, func] : program->functions_) {
    if (func && func->func_type_ == FunctionType::Graph) {
      has_graph = true;
      break;
    }
  }
  if (!has_graph) {
    for (const auto& [gvar, func] : program->functions_) {
      if (func && func->body_) GraphCallSiteChecker(func, program).VisitStmt(func->body_);
    }
    return program;
  }

  program = CanonicalizeReturnOnlyGraphPhis(program);

  // A Graph only exists under host_build_graph. Codegen emits `GraphTaskArgs`
  // and `rt_submit_graph` unconditionally, and the tensormap_and_ringbuffer
  // `orchestration_api.h` declares neither — so compiling a Graph against the
  // default runtime produces orchestration C++ that names undeclared symbols and
  // fails in the C++ compiler, pointing at generated code rather than at the
  // cause. Reported here instead, where the function the user wrote can be named.
  const auto* ctx = PassContext::Current();
  const RuntimeKind runtime = ctx != nullptr ? ctx->GetRuntime() : kDefaultRuntimeKind;
  if (!IsHostBuildGraph(runtime)) {
    for (const auto& [gvar, func] : program->functions_) {
      if (!func || func->func_type_ != FunctionType::Graph) continue;
      CHECK_SPAN(false, func->span_)
          << "Graph function '" << func->name_ << "' requires the host_build_graph runtime, but this "
          << "compilation targets '" << RuntimeKindToName(runtime)
          << "'. `rt_submit_graph` and `GraphTaskArgs` exist only in that runtime's "
             "orchestration API, so the generated orchestration would not compile. Pass "
             "`runtime=RuntimeKind.HOST_BUILD_GRAPH` to `ir.compile` (or set it on the enclosing "
             "`PassContext`), or drop `type=pl.FunctionType.Graph` from the function.";
    }
  }

  // Step D, part 1: whole-function properties that do not depend on Step A/C
  // hoisting, checked before rewriting so diagnostics name the user's own code.
  std::unordered_map<const Function*, std::unordered_set<const Var*>> width_locals;
  for (const auto& [gvar, func] : program->functions_) {
    if (!func || func->func_type_ != FunctionType::Graph) continue;
    CheckGraphSignature(func);
    if (!func->body_) continue;

    TensorFullChecker full_checker(func);
    full_checker.VisitStmt(func->body_);

    LaunchSpecChecker launch_spec(func, program, &width_locals[func.get()], {}, /*collect_only=*/true);
    launch_spec.VisitStmt(func->body_);

    NestedGraphChecker nested(func, program);
    nested.VisitStmt(func->body_);

    CheckGraphReturns(func, program);
  }

  // Step A/B/C: plan, then rewrite bodies and call sites together.
  GraphResultUses result_uses(program);
  for (const auto& [_, func] : program->functions_) {
    if (func && func->body_ && func->func_type_ != FunctionType::Graph) result_uses.VisitStmt(func->body_);
  }
  std::unordered_map<std::string, GraphPlan> plans;
  for (const auto& [gvar, func] : program->functions_) {
    if (!func || !func->body_ || func->func_type_ != FunctionType::Graph) continue;
    auto plan = BuildPlan(func, program, width_locals.at(func.get()), result_uses);
    if (!plan.hoisted.empty() || !plan.hoisted_scalar_ifs.empty() || !plan.scalar_aliases.empty()) {
      plans.emplace(func->name_, std::move(plan));
    }
  }

  std::unordered_map<std::string, size_t> retained_counts;
  std::map<GlobalVarPtr, FunctionPtr, GlobalVarPtrLess> rewritten;
  for (const auto& [gvar, func] : program->functions_) {
    auto it = (func == nullptr) ? plans.end() : plans.find(func->name_);
    if (it == plans.end() || func->func_type_ != FunctionType::Graph) {
      rewritten[gvar] = func;
      continue;
    }
    const auto& plan = it->second;
    if (std::any_of(plan.hoisted.begin(), plan.hoisted.end(),
                    [](const HoistedValue& h) { return h.is_tensor && h.expose_param; })) {
      retained_counts.emplace(func->name_, plan.retained_count);
    }
    HoistedValueRewriter rewriter(plan);
    rewritten[gvar] = ExtendGraphSignature(func, plan, rewriter.VisitStmt(func->body_));
  }
  auto with_signatures = std::make_shared<Program>(std::move(rewritten), program->name_, program->span_);

  CallSiteExtender extender(with_signatures, plans);
  auto result = RebuildHoistedGraphABI(extender.VisitProgram(with_signatures), retained_counts);
  const auto fixed_topology_scalars =
      graph_replay::ReplayInvariantSet::IndexFixedScalarsFromCallSites(result);

  // Step A, part 2 and Step D, part 2: run on the *rewritten* program, so what
  // is checked is what codegen will see.
  for (const auto& [gvar, func] : result->functions_) {
    if (!func || !func->body_) continue;
    if (func->func_type_ == FunctionType::Graph) {
      // Step A *adds* parameters, so the boundary capacity has to be re-checked
      // against the signature codegen will actually see: a Graph at exactly the
      // scalar limit before hoisting is over it afterwards. Part 1 runs the same
      // check first only so a signature the user wrote is reported against the
      // user's own line.
      CheckGraphSignature(func);
      std::unordered_set<const Var*> hoistable;  // all hoistable values are now params
      // Use facts from the rewritten call sites, which the independent
      // verifier can also recover after the original bindings are gone.
      const auto& fixed =
          graph_replay::ReplayInvariantSet::FixedScalarsForGraph(fixed_topology_scalars, func);
      const auto config_scalars = graph_replay::CollectConfigKeyableScalarParams(func);
      UnhoistableScalarChecker checker(func, result, hoistable, fixed);
      checker.VisitStmt(func->body_);

      RegionAllocationChecker alloc_checker(func, result, config_scalars);
      alloc_checker.VisitStmt(func->body_);

      LaunchSpecChecker launch_spec(func, result, /*width_locals=*/nullptr, config_scalars);
      launch_spec.VisitStmt(func->body_);

      GraphNodeCounter counter(func, result, config_scalars);
      counter.VisitStmt(func->body_);
      CHECK_SPAN(counter.min_count() >= 1, func->span_)
          << "Graph function '" << func->name_
          << "' launches no tasks on at least one path. `graph_execution_storage_layout` refuses a node "
             "count of zero, so "
             "the region would never be cached; call it directly instead of marking it a Graph.";
      CHECK_SPAN(counter.count() <= kMaxGraphNodes, func->span_)
          << "Graph function '" << func->name_ << "' launches " << counter.count()
          << " tasks, over the runtime's per-graph limit of " << kMaxGraphNodes
          << ". Split the region into several graphs.";
    }
    GraphCallSiteChecker call_checker(func, result);
    call_checker.VisitStmt(func->body_);
  }

  return result;
}

}  // namespace

namespace pass {

Pass LegalizeGraphBoundary() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr { return TransformProgram(program); };
  return CreateProgramPass(pass_func, "LegalizeGraphBoundary", kLegalizeGraphBoundaryProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
