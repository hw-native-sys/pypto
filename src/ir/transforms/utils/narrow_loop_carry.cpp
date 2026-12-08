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

/// Loop-carry valid-shape repair. See ``narrow_loop_carry.h`` for the contract and the
/// reasoning behind the scope limits; this file is the mechanism.
///
/// Three linear sweeps, each visiting every node once:
///
///   1. ``ScopeIndex``    -- definition scopes, matmul provenance, and tile/carry use counts.
///                           Scope membership and exclusive uses can be checked without
///                           scanning the loop body for each carry.
///   2. ``CarryAnalyzer`` -- decides, per carry, the valid shape to declare. Reads types
///                           only; rewrites nothing.
///   3. ``CarryRewriter`` -- applies the decisions top-down. A loop's seed is re-declared
///                           and its ``IterArg`` re-minted *before* its body is visited,
///                           so one visit types the whole body against the narrowed carry.
///
/// Total cost is O(N log N) in the size of the function: three O(N) traversals over
/// ordered-map lookups. The ordering in (3) is what keeps it there -- deciding after the
/// body was already visited would mean re-typing it a second time, and a nested carry
/// would compound that per level.

#include "pypto/ir/transforms/utils/narrow_loop_carry.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/acc_init_builder.h"
#include "pypto/ir/transforms/utils/loop_state_repair.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {
namespace narrow_loop_carry {

namespace {

bool HasPositiveTripCount(const ForStmtPtr& loop) {
  auto start = As<ConstInt>(loop->start_);
  auto stop = As<ConstInt>(loop->stop_);
  auto step = As<ConstInt>(loop->step_);
  return start && stop && step && step->value_ > 0 && start->value_ < stop->value_;
}

/// Recognize a split-K update that runs directly before the loop's yield and
/// overwrites its input on the first iteration of a statically nonempty loop.
AssignStmtPtr FindPredicatedInitUpdate(const ForStmtPtr& loop) {
  if (loop->kind_ != ForKind::Sequential && loop->kind_ != ForKind::Pipeline) return nullptr;
  const auto& stmts = loop->body_->stmts_->stmts_;
  if (stmts.empty()) return nullptr;
  auto update = As<AssignStmt>(stmts.back());
  auto call = update ? As<Call>(update->value_) : nullptr;
  if (!IsOp(call, "tile.matmul_acc") || call->args_.size() != 4) return nullptr;

  if (!HasPositiveTripCount(loop)) return nullptr;
  auto start = As<ConstInt>(loop->start_);
  // Simplify may already have folded the first-iteration test for a one-trip loop.
  if (auto constant = As<ConstBool>(call->args_[3])) return constant->value_ ? update : nullptr;
  auto eq = As<Eq>(call->args_[3]);
  if (!eq) return nullptr;

  const auto matches_start = [&](const ExprPtr& index, const ExprPtr& value) {
    auto constant = As<ConstInt>(value);
    return index.get() == loop->loop_var_.get() && constant && constant->value_ == start->value_;
  };
  return matches_start(eq->left_, eq->right_) || matches_start(eq->right_, eq->left_) ? update : nullptr;
}

/// The valid extents a carry should be declared at: per axis, the yield's extent when it
/// is adoptable (see the comment on the loop below), else the init's. ``std::nullopt``
/// when no axis narrows.
std::optional<std::vector<ExprPtr>> NarrowedValidShape(const TileTypePtr& init_type,
                                                       const TileTypePtr& yield_type) {
  if (!init_type || !yield_type) return std::nullopt;
  if (init_type->shape_.size() != yield_type->shape_.size()) return std::nullopt;

  const auto init_valid = GetValidShape(init_type);
  const auto yield_valid = GetValidShape(yield_type);
  if (init_valid.size() != yield_valid.size()) return std::nullopt;

  std::vector<ExprPtr> narrowed = init_valid;
  bool any = false;
  for (size_t i = 0; i < init_valid.size(); ++i) {
    if (ProveValidExtentEqual(yield_valid[i], init_valid[i]) == ProofResult::kTrue) continue;
    // A yield extent is adoptable when it is provably no wider than the one declared --
    // or when the declared one is the whole box, because every valid_shape is bounded by
    // its physical shape (`ValidateValidShapeBounds`), so a dynamic yield extent is
    // already trusted to fit. Without the second case an unconstrained runtime row count
    // (`v` rather than `min(v, rows)`) would never be adoptable, which is precisely the
    // shape that reaches a matmul from `pl.slice(..., valid_shape=[v, ...])`.
    const bool init_fills_the_box =
        ProveValidExtentEqual(init_valid[i], init_type->shape_[i]) == ProofResult::kTrue;
    if (!init_fills_the_box &&
        ProveValidExtentLessEqual(yield_valid[i], init_valid[i]) != ProofResult::kTrue) {
      continue;
    }
    narrowed[i] = yield_valid[i];
    any = true;
  }
  return any ? std::optional<std::vector<ExprPtr>>{std::move(narrowed)} : std::nullopt;
}

std::optional<std::vector<ExprPtr>> NarrowedTensorValidShape(const TensorTypePtr& init_type,
                                                             const TensorTypePtr& yield_type) {
  if (!init_type || !yield_type || init_type->shape_.size() != 2 ||
      !AreExprVectorsEqual(init_type->shape_, yield_type->shape_)) {
    return std::nullopt;
  }
  // Only a fresh, full-box seed can adopt a product's valid region. Existing
  // partial accumulators may contain data outside that region.
  if (!AreExprVectorsEqual(GetEffectiveTensorValidShape(*init_type), init_type->shape_)) {
    return std::nullopt;
  }
  const auto& valid = GetEffectiveTensorValidShape(*yield_type);
  if (AreExprVectorsEqual(valid, init_type->shape_)) return std::nullopt;
  return valid;
}

/// Where each Var is defined, and which half-open clock range each loop spans.
///
/// One pre-order sweep. It answers the only structural question this repair asks -- "is
/// this extent visible at the point the seed is declared?" -- without re-walking the
/// body per carry, which is what would make the pass quadratic on a function with many
/// carries or deeply nested loops.
class ScopeIndex : public IRVisitor {
 public:
  void Build(const StmtPtr& body) { VisitStmt(body); }

  /// The call that defines @p var, or null when it is not an operator result.
  [[nodiscard]] CallPtr DefiningCall(const Var* var) const {
    auto it = defining_call_.find(var);
    return it == defining_call_.end() ? nullptr : it->second;
  }

  [[nodiscard]] bool IsUnread(const Var* var) const { return !uses_.count(var); }

  [[nodiscard]] bool HasOneTileUse(const Var* var) const {
    auto it = uses_.find(var);
    return it != uses_.end() && it->second == 1;
  }

  [[nodiscard]] bool IsMatmulResult(const ExprPtr& expr) const {
    auto var = AsVarLike(expr);
    return var && matmul_results_.count(var.get());
  }

  [[nodiscard]] TypePtr MatmulProductType(const ExprPtr& expr) const {
    auto var = AsVarLike(expr);
    auto it = var ? matmul_results_.find(var.get()) : matmul_results_.end();
    return it == matmul_results_.end() ? nullptr : it->second;
  }

  [[nodiscard]] bool IsFreshTileSeed(const Var* var) const {
    auto call = DefiningCall(var);
    if (IsOp(call, "tile.create")) return true;
    if (!IsOp(call, "tile.set_validshape") || call->args_.empty()) return false;
    auto storage = AsVarLike(call->args_[0]);
    return storage && IsOp(DefiningCall(storage.get()), "tile.create");
  }

  /// Whether @p var is defined inside @p loop -- an interval test, O(log N).
  ///
  /// A var this index never saw (a function parameter, or one defined in an outer
  /// function) is by construction not inside the loop.
  [[nodiscard]] bool IsDefinedInside(const Var* var, const Stmt* loop) const {
    auto def = def_clock_.find(var);
    auto span = loop_span_.find(loop);
    if (def == def_clock_.end() || span == loop_span_.end()) return false;
    return def->second >= span->second.first && def->second < span->second.second;
  }

 protected:
  void VisitVarLike_(const VarPtr& op) override {
    if (As<TileType>(op->GetType()) || As<IterArg>(op)) ++uses_[op.get()];
  }

  // References to an IterArg read the carry. Only its loop header reads the seed.
  void VisitExpr_(const IterArgPtr& op) override { VisitVarLike_(op); }

  void VisitStmt_(const AssignStmtPtr& op) override {
    Define(op->var_.get());
    if (auto call = As<Call>(op->value_)) {
      defining_call_[op->var_.get()] = call;
      if (IsOp(call, "tensor.matmul") || IsOp(call, "tile.matmul")) {
        // The fresh product supplies valid extents and, after lowering, the
        // compact layout. An accumulating branch still inherits the old seed.
        matmul_results_[op->var_.get()] = call->GetType();
      } else if (IsOp(call, "tensor.matmul_acc") || IsOp(call, "tile.matmul_acc")) {
        matmul_results_[op->var_.get()] = nullptr;
      } else if (IsOp(call, "tile.set_validshape") && !call->args_.empty() &&
                 IsMatmulResult(call->args_[0])) {
        // Lowering retains the explicit narrowing of an accumulating branch.
        // Keep its provenance without treating the stale Acc layout as a product.
        matmul_results_[op->var_.get()] = MatmulProductType(call->args_[0]) ? call->GetType() : nullptr;
      }
    } else if (IsMatmulResult(op->value_)) {
      matmul_results_[op->var_.get()] = MatmulProductType(op->value_);
    }
    VisitExpr(op->value_);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    for (const auto& rv : op->return_vars_) Define(rv.get());
    VisitExpr(op->condition_);
    VisitControlFlowBody(op->then_body_);
    if (!op->HasElse()) return;
    VisitControlFlowBody(op->else_body_);
    const auto& then_values = op->then_body_->yield_values_;
    const auto& else_values = op->else_body_->yield_values_;
    if (then_values.size() != op->return_vars_.size() || else_values.size() != then_values.size()) return;
    for (size_t i = 0; i < then_values.size(); ++i) {
      if (IsMatmulResult(then_values[i]) && IsMatmulResult(else_values[i])) {
        auto then_product = MatmulProductType(then_values[i]);
        auto else_product = MatmulProductType(else_values[i]);
        // Do not merge distinct product regions or choose one by branch order.
        if (then_product && else_product && !structural_equal(then_product, else_product)) continue;
        matmul_results_[op->return_vars_[i].get()] = then_product ? then_product : else_product;
      }
    }
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    for (const auto& rv : op->return_vars_) Define(rv.get());
    VisitExpr(op->start_);
    VisitExpr(op->stop_);
    VisitExpr(op->step_);
    EnterLoop(op, [&] {
      Define(op->loop_var_.get());
      VisitControlFlowBody(op->body_);
    });
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    for (const auto& rv : op->return_vars_) Define(rv.get());
    EnterLoop(op, [&] {
      VisitExpr(op->condition_);
      VisitControlFlowBody(op->body_);
    });
  }

 private:
  void Define(const Var* var) { def_clock_.emplace(var, ++clock_); }

  /// Record the clock range @p loop spans. The loop variable and the carries are
  /// defined *inside* it, so an extent naming one of them is correctly refused.
  template <typename LoopPtr, typename Fn>
  void EnterLoop(const LoopPtr& loop, Fn&& visit_children) {
    for (const auto& iter_arg : loop->iter_args_) VisitExpr(iter_arg->initValue_);
    const size_t enter = ++clock_;
    for (const auto& iter_arg : loop->iter_args_) Define(static_cast<const Var*>(iter_arg.get()));
    visit_children();
    loop_span_[loop.get()] = {enter, ++clock_};
  }

  size_t clock_ = 0;
  std::map<const Var*, size_t> def_clock_;
  std::map<const Stmt*, std::pair<size_t, size_t>> loop_span_;
  std::map<const Var*, CallPtr> defining_call_;
  std::map<const Var*, TypePtr> matmul_results_;
  std::map<const Var*, size_t> uses_;
};

struct CarryDecision {
  std::vector<ExprPtr> valid_shape;
  std::optional<bool> compact;
};

using CarryDecisions = std::map<const Var*, CarryDecision>;

/// Decides which carries to re-declare. Reads types; rewrites nothing.
class CarryAnalyzer : public IRVisitor {
 public:
  explicit CarryAnalyzer(const ScopeIndex& index, bool tensor_mode = false)
      : index_(index), tensor_mode_(tensor_mode) {}

  [[nodiscard]] CarryDecisions Take() { return std::move(decisions_); }

 protected:
  void VisitStmt_(const ForStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    // A straight-line, nonempty loop whose carry is never read overwrites
    // its seed before it is observable, even when the seed aliases an input.
    bool overwrites_seed = tensor_mode_ && HasPositiveTripCount(op) &&
                           std::all_of(op->body_->stmts_->stmts_.begin(), op->body_->stmts_->stmts_.end(),
                                       [](const StmtPtr& stmt) { return As<AssignStmt>(stmt) != nullptr; });
    Decide(op, tensor_mode_ ? nullptr : FindPredicatedInitUpdate(op), overwrites_seed);
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    Decide(op);
  }

 private:
  [[nodiscard]] TileTypePtr PredicatedProductType(const AssignStmtPtr& update, const IterArgPtr& iter_arg,
                                                  const ExprPtr& yielded, const VarPtr& result) const {
    if (!update || yielded.get() != update->var_.get()) return nullptr;
    auto call = As<Call>(update->value_);
    if (call->args_[0].get() != iter_arg.get() || !index_.HasOneTileUse(iter_arg.get())) return nullptr;

    // A separate compact allocation is safe only when the original seed is an
    // unbound, private create and the update is the carry's only consumer.
    auto seed = AsVarLike(iter_arg->initValue_);
    auto create = seed ? index_.DefiningCall(seed.get()) : nullptr;
    if (!IsOp(create, "tile.create") || !index_.HasOneTileUse(seed.get())) return nullptr;
    auto seed_type = As<TileType>(seed->GetType());
    auto carry_type = As<TileType>(iter_arg->GetType());
    auto result_type = As<TileType>(result->GetType());
    auto yield_type = As<TileType>(yielded->GetType());
    if (!seed_type || !carry_type || !result_type || !yield_type || seed_type->memref_ ||
        carry_type->memref_ || yield_type->memref_ || result_type->memref_ ||
        (seed_type->memory_space_ && seed_type->memory_space_ != MemorySpace::Acc) ||
        GetKwargOr<bool>(create->kwargs_, "flat_layout", false) ||
        GetKwargOr<bool>(create->kwargs_, "transpose", false)) {
      return nullptr;
    }

    // Query the fresh product's geometry with the same deducer as tile.matmul.
    // The accumulating call itself must still inherit its destination's layout.
    auto product =
        OpRegistry::GetInstance().Create("tile.matmul", {call->args_[1], call->args_[2]}, call->span_);
    auto product_type = As<TileType>(product->GetType());
    return AreExprVectorsEqual(carry_type->shape_, product_type->shape_) ? product_type : nullptr;
  }

  template <typename LoopPtr>
  void Decide(const LoopPtr& loop, const AssignStmtPtr& predicated_update = nullptr,
              bool overwrites_seed = false) {
    const auto& iter_args = loop->iter_args_;
    if (iter_args.empty()) return;
    const auto yields = loop->body_->yield_values_;
    if (yields.size() != iter_args.size()) return;

    for (size_t i = 0; i < iter_args.size(); ++i) {
      if (tensor_mode_) {
        auto seed = AsVarLike(iter_args[i]->initValue_);
        if (!seed) continue;
        TypePtr result_type;
        if (overwrites_seed && index_.IsUnread(iter_args[i].get())) {
          result_type = yields[i]->GetType();
        } else if (IsOp(index_.DefiningCall(seed.get()), "tensor.create")) {
          result_type = index_.MatmulProductType(yields[i]);
        }
        auto narrowed =
            NarrowedTensorValidShape(As<TensorType>(iter_args[i]->GetType()), As<TensorType>(result_type));
        if (narrowed && ExtentsAreVisibleBefore(*narrowed, loop)) {
          decisions_[static_cast<const Var*>(iter_args[i].get())] = {std::move(*narrowed), std::nullopt};
        }
        continue;
      }
      auto init_tile = As<TileType>(iter_args[i]->GetType());
      // A conditional is typed from its then branch, which may still inherit
      // the seed's non-compact layout. Inspect the fresh product in either arm.
      auto product_tile = As<TileType>(index_.MatmulProductType(yields[i]));
      bool predicated_product = false;
      if (!product_tile && predicated_update) {
        product_tile =
            PredicatedProductType(predicated_update, iter_args[i], yields[i], loop->return_vars_[i]);
        predicated_product = product_tile != nullptr;
      }
      auto yield_tile = product_tile ? product_tile : As<TileType>(yields[i]->GetType());
      auto narrowed = NarrowedValidShape(init_tile, yield_tile);
      bool needs_compact_repair = false;
      // SSA may already have narrowed a tensor seed. Once lowered, its fresh
      // tile.create -> set_validshape still needs the product's compact layout.
      if (!narrowed && init_tile && yield_tile &&
          AreExprVectorsEqual(GetValidShape(init_tile), GetValidShape(yield_tile)) &&
          tile_view_semantics::GetEffectiveTileView(*init_tile).compact !=
              tile_view_semantics::GetEffectiveTileView(*yield_tile).compact) {
        narrowed = GetValidShape(yield_tile);
        needs_compact_repair = true;
      }
      if (!narrowed) continue;
      // Only an L0C carry is re-declared, and `tile.set_validshape` is 2D.
      if (narrowed->size() != 2) continue;
      if (yield_tile->GetMemorySpace() != MemorySpace::Acc) continue;
      const bool pitches_coincide = AccPitchesCoincide(narrowed->at(0), init_tile->shape_[0]);
      if (!needs_compact_repair && !predicated_product && pitches_coincide) continue;
      if (!ExtentsAreVisibleBefore(*narrowed, loop)) continue;
      // Only a `tile.create` seed can be re-declared as a narrowed box.
      auto seed = AsVarLike(iter_args[i]->initValue_);
      if (!seed || !index_.IsFreshTileSeed(seed.get())) continue;

      // The predicate proves the fresh carry's valid rectangle. Even with an
      // unchanged row pitch, the store needs that rectangle on both axes.
      std::optional<bool> compact;
      if (predicated_product && pitches_coincide) {
        compact = tile_view_semantics::GetEffectiveTileView(*init_tile).compact == CompactMode::normal;
      }
      decisions_[static_cast<const Var*>(iter_args[i].get())] = {std::move(*narrowed), compact};
    }
  }

  /// Whether every var the extents name is defined outside @p loop.
  ///
  /// The re-declared seed sits *before* the loop, so an extent computed inside the body
  /// cannot be named there. `pl.min(M_TILE, t_dim - t0)` written next to the slice it
  /// bounds is the common spelling of exactly that, and hoisting it would leave codegen
  /// with a symbol it cannot bind to a dimension, a scalar parameter, or a loop variable.
  /// The narrowing is declined instead of moving the computation, which would need the
  /// extent to be loop-invariant and is a larger change than this repair.
  template <typename LoopPtr>
  [[nodiscard]] bool ExtentsAreVisibleBefore(const std::vector<ExprPtr>& extents, const LoopPtr& loop) const {
    for (const auto& extent : extents) {
      if (!extent) continue;
      ExtentVarCollector used;
      used.VisitExpr(extent);
      for (const auto* var : used.vars) {
        if (index_.IsDefinedInside(var, loop.get())) return false;
      }
    }
    return true;
  }

  /// The vars an extent expression names. Extents are small arithmetic on scalars, so
  /// this walks a handful of nodes -- unlike a sweep of the loop body it replaces.
  class ExtentVarCollector : public IRVisitor {
   public:
    std::vector<const Var*> vars;

   protected:
    void VisitExpr_(const VarPtr& op) override { vars.push_back(op.get()); }
    void VisitExpr_(const IterArgPtr& op) override { vars.push_back(static_cast<const Var*>(op.get())); }
  };

  const ScopeIndex& index_;
  bool tensor_mode_;
  CarryDecisions decisions_;
};

/// Applies the decisions, and re-types everything downstream of a carry it moved.
///
/// Top-down: a loop's seed is re-declared and its ``IterArg`` re-minted before the body
/// is visited, so a single visit types the body against the narrowed carry. Every rebuilt
/// ``Call`` goes back through ``OpRegistry::Create``, so the operator's own deducer
/// supplies the new result type -- this repair never invents one -- with the original
/// call's attributes carried across. A result whose re-deduced type is unchanged stops the
/// propagation there.
///
/// A ``Submit`` value is substituted like any other expression but never re-deduced: it
/// launches a user function rather than an operator, and it lives in a ``manual_scope`` at
/// orchestration level, where no Acc tile carry can reach it.
class CarryRewriter : public IRMutator {
 public:
  CarryRewriter(const ScopeIndex& index, CarryDecisions decisions, bool tensor_mode = false)
      : index_(index), decisions_(std::move(decisions)), tensor_mode_(tensor_mode) {}

 protected:
  ExprPtr VisitExpr_(const VarPtr& op) override {
    auto it = replaced_.find(op.get());
    return it == replaced_.end() ? IRMutator::VisitExpr_(op) : it->second;
  }

  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    auto it = replaced_.find(static_cast<const Var*>(op.get()));
    return it == replaced_.end() ? IRMutator::VisitExpr_(op) : it->second;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto rebuilt = IRMutator::VisitStmt_(op);
    auto assign = As<AssignStmt>(rebuilt);
    if (!assign) return rebuilt;
    auto value = RededuceIfOperandsMoved(op, assign);
    auto call = As<Call>(value);
    if (!tensor_mode_ && IsOp(call, "tile.set_validshape") && OperandsMoved(op->value_, value) &&
        structural_equal(call->GetType(), call->args_[0]->GetType())) {
      // Once the repaired tile accumulator already carries these extents, the
      // tensor-stage narrowing is an identity. A plain SSA alias also lets
      // MemoryReuse follow the in-place producer when reconciling branch storage.
      return BindResult(op, assign, call->args_[0]);
    }
    if (tensor_mode_ && IsOp(call, "tensor.matmul_acc") && OperandsMoved(op->value_, value)) {
      auto acc_type = As<TensorType>(call->args_[0]->GetType());
      if (!acc_type || acc_type->shape_.size() != 2) return BindResult(op, assign, value);
      if (const auto& view = acc_type->tensor_view_; view && !view->valid_shape.empty()) {
        // Keep matmul_acc's public deducer unchanged. Narrow its fresh SSA
        // result explicitly to the repaired carry's region before yielding it.
        auto raw = std::make_shared<Var>(op->var_->name_hint_ + "_full", value->GetType(), op->span_);
        const auto& valid = GetEffectiveTensorValidShape(*acc_type);
        auto narrowed =
            OpRegistry::GetInstance().Create("tensor.set_validshape", {raw, valid[0], valid[1]}, op->span_);
        return SeqStmts::Flatten(
            {std::make_shared<AssignStmt>(raw, value, op->span_), BindResult(op, assign, narrowed)},
            op->span_);
      }
    }
    return BindResult(op, assign, value);
  }

  /// The value to bind, re-deduced when this visit moved one of a call's operands.
  ///
  /// Re-deduce ONLY then. A freshly deduced type is not interchangeable with the stored
  /// one -- it carries no MemRef and no resolved memory space -- so re-deducing calls this
  /// pass did not disturb would silently strip both from every tile in the program.
  ExprPtr RededuceIfOperandsMoved(const AssignStmtPtr& original, const AssignStmtPtr& rebuilt) {
    auto call = As<Call>(rebuilt->value_);
    if (!call || !call->op_) return rebuilt->value_;
    if (!OperandsMoved(original->value_, rebuilt->value_)) return rebuilt->value_;
    // A call to a user function carries a GlobalVar, not a registered operator --
    // `OpRegistry::Create` rejects those by name, so screen them out first.
    auto& registry = OpRegistry::GetInstance();
    if (!registry.IsRegistered(call->op_->name_)) return rebuilt->value_;
    auto deduced = registry.Create(call->op_->name_, call->args_, call->kwargs_, call->span_);
    if (!deduced) return rebuilt->value_;
    // Attributes come from the *rebuilt* call, whose contents this visit already remapped.
    return transform_utils::PreserveCallAttrs(call, deduced);
  }

  /// Bind an assignment's result at the type its value now carries.
  ///
  /// Every value shape reaches here, not only an operator call: ``alias = acc`` is a legal
  /// SSA copy, and a mutator that rewrote only its right-hand side would leave the bound
  /// Var at the width the carry used to have -- an asymmetry ``AssignTypeSymmetry`` and the
  /// ``TypeCheck`` diagnostic both reject, and a dead end for the propagation, since every
  /// later use still reads the old type through the alias.
  ///
  /// An assignment this visit did not touch keeps its Var, so a program the repair has no
  /// business in comes through byte-identical.
  StmtPtr BindResult(const AssignStmtPtr& original, const AssignStmtPtr& rebuilt, const ExprPtr& value) {
    if (value.get() == original->value_.get()) return rebuilt;

    const auto& old_type = rebuilt->var_->GetType();
    const auto& new_type = value->GetType();
    const bool retype = new_type && (!old_type || !structural_equal(old_type, new_type));
    if (!retype && value.get() == rebuilt->value_.get()) return rebuilt;

    auto result = MutableCopy(rebuilt);  // MutableCopy so leading comments survive
    result->value_ = value;
    if (retype) {
      auto new_var = std::make_shared<Var>(rebuilt->var_->name_hint_, new_type, rebuilt->var_->span_);
      replaced_[original->var_.get()] = new_var;
      result->var_ = new_var;
    }
    return result;
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto rebuilt = IRMutator::VisitStmt_(op);
    auto if_stmt = As<IfStmt>(rebuilt);
    if (!if_stmt || if_stmt->return_vars_.empty()) return rebuilt;

    // A phi is typed from the then branch (ConvertTensorToTileOps and the DSL parser
    // agree on that), so follow it there rather than inventing a merge.
    const auto then_yield = if_stmt->then_body_->yield_values_;
    if (then_yield.size() != if_stmt->return_vars_.size()) return rebuilt;

    std::vector<VarPtr> new_return_vars;
    new_return_vars.reserve(if_stmt->return_vars_.size());
    bool changed = false;
    for (size_t i = 0; i < if_stmt->return_vars_.size(); ++i) {
      const auto& rv = if_stmt->return_vars_[i];
      const auto& yield_type = then_yield[i]->GetType();
      if (!yield_type || (rv->GetType() && structural_equal(rv->GetType(), yield_type))) {
        new_return_vars.push_back(rv);
        continue;
      }
      auto new_rv = std::make_shared<Var>(rv->name_hint_, yield_type, rv->span_);
      replaced_[op->return_vars_[i].get()] = new_rv;
      new_return_vars.push_back(new_rv);
      changed = true;
    }
    if (!changed) return rebuilt;
    return std::make_shared<IfStmt>(if_stmt->condition_, if_stmt->then_body_, if_stmt->else_body_,
                                    new_return_vars, if_stmt->span_);
  }

  /// Splice a rewritten loop's prologue into the enclosing statement list, so the
  /// re-declared seed is a sibling of the loop rather than a nested ``SeqStmts``.
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    std::vector<StmtPtr> out;
    out.reserve(op->stmts_.size());
    bool changed = false;
    for (const auto& stmt : op->stmts_) {
      auto visited = VisitStmt(stmt);
      if (!visited) {
        changed = true;
        continue;
      }
      auto expanded = As<SeqStmts>(visited);
      if (expanded && !As<SeqStmts>(stmt)) {
        out.insert(out.end(), expanded->stmts_.begin(), expanded->stmts_.end());
        changed = true;
        continue;
      }
      if (visited.get() != stmt.get()) changed = true;
      out.push_back(visited);
    }
    if (!changed) return op;
    return std::make_shared<SeqStmts>(out, op->span_);
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override { return VisitLoop(op); }

  StmtPtr VisitStmt_(const WhileStmtPtr& op) override { return VisitLoop(op); }

 private:
  /// Whether visiting rewrote any operand of this call -- i.e. whether the value is
  /// downstream of a var this pass re-typed.
  static bool OperandsMoved(const ExprPtr& before, const ExprPtr& after) {
    auto old_call = As<Call>(before);
    auto new_call = As<Call>(after);
    if (!old_call || !new_call) return false;
    if (old_call->args_.size() != new_call->args_.size()) return true;
    for (size_t i = 0; i < old_call->args_.size(); ++i) {
      if (old_call->args_[i].get() != new_call->args_[i].get()) return true;
    }
    return false;
  }

  static StmtPtr RebuildLoopLike(const ForStmtPtr& loop, const std::vector<IterArgPtr>& iter_args,
                                 const ControlFlowBodyPtr& body, const std::vector<VarPtr>& return_vars) {
    return loop_repair::RebuildForStmt(loop, iter_args, body, return_vars);
  }
  static StmtPtr RebuildLoopLike(const WhileStmtPtr& loop, const std::vector<IterArgPtr>& iter_args,
                                 const ControlFlowBodyPtr& body, const std::vector<VarPtr>& return_vars) {
    return loop_repair::RebuildWhileStmt(loop, iter_args, body, return_vars);
  }

  /// Settle a loop's carries, then visit its body exactly once.
  ///
  /// Two things can move a carry: this loop has a decision of its own, or its init value
  /// was re-typed by an enclosing rewrite. Both are resolved here, before the body is
  /// visited, so the body's deducers see the final carry type on their first and only
  /// pass. Substituting the init alone would leave the ``IterArg`` -- and everything the
  /// body deduced from it -- at the old type.
  template <typename LoopPtr>
  StmtPtr VisitLoop(const LoopPtr& op) {
    std::vector<StmtPtr> prologue;
    std::vector<IterArgPtr> new_iter_args = op->iter_args_;
    bool carries_moved = false;

    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      const auto& iter_arg = op->iter_args_[i];
      if (!iter_arg->initValue_) continue;
      ExprPtr init = VisitExpr(iter_arg->initValue_);

      auto decision = decisions_.find(static_cast<const Var*>(iter_arg.get()));
      if (decision != decisions_.end()) {
        if (auto seed = BuildNarrowedInit(iter_arg, decision->second, &prologue)) init = seed;
      }
      if (!init || !init->GetType()) continue;
      if (iter_arg->GetType() && structural_equal(iter_arg->GetType(), init->GetType())) continue;

      auto new_iter_arg =
          std::make_shared<IterArg>(iter_arg->name_hint_, init->GetType(), init, iter_arg->span_);
      new_iter_args[i] = new_iter_arg;
      replaced_[static_cast<const Var*>(iter_arg.get())] = new_iter_arg;
      carries_moved = true;
    }

    auto new_body = VisitControlFlowBody(op->body_);
    auto new_return_vars = RetypeReturnVars(new_body, op->return_vars_);
    if (!carries_moved && new_body.get() == op->body_.get() && new_return_vars == op->return_vars_ &&
        prologue.empty()) {
      return op;
    }

    auto new_loop = RebuildLoopLike(op, new_iter_args, new_body, new_return_vars);
    if (prologue.empty()) return new_loop;
    prologue.push_back(new_loop);
    return std::make_shared<SeqStmts>(prologue, new_loop->span_);
  }

  /// Re-type a loop's ``return_vars`` from its (re-typed) yields, and record each
  /// replacement so later statements re-deduce through the new type rather than merely
  /// substituting the var.
  std::vector<VarPtr> RetypeReturnVars(const ControlFlowBodyPtr& new_body,
                                       const std::vector<VarPtr>& return_vars) {
    const auto new_yields = new_body->yield_values_;
    std::vector<VarPtr> new_return_vars = return_vars;
    if (new_yields.size() != return_vars.size()) return new_return_vars;
    for (size_t i = 0; i < return_vars.size(); ++i) {
      const auto& rv = return_vars[i];
      const auto& yield_type = new_yields[i]->GetType();
      if (!yield_type || (rv->GetType() && structural_equal(rv->GetType(), yield_type))) continue;
      auto new_rv = std::make_shared<Var>(rv->name_hint_, yield_type, rv->span_);
      new_return_vars[i] = new_rv;
      replaced_[rv.get()] = new_rv;
    }
    return new_return_vars;
  }

  /// Re-declare a ``tile.create`` seed with the narrowed valid shape.
  ///
  /// The seed is rebuilt at its *declaration* rather than aliased through
  /// ``tile.set_validshape`` alone: that op inherits its source's compact mode, which is
  /// right for a tile whose bytes may already be written but would leave a fresh
  /// accumulator advertising the physical row pitch. Declaring the box lets
  /// ``tile.create``'s own deducer derive the Acc layout for the box it declares.
  /// Returns null when the seed is not one this repair can re-declare.
  ExprPtr BuildNarrowedInit(const IterArgPtr& iter_arg, const CarryDecision& decision,
                            std::vector<StmtPtr>* prologue) {
    auto seed = AsVarLike(iter_arg->initValue_);
    if (!seed) return nullptr;

    // The extents were chosen against the types as the analyzer found them; an enclosing
    // rewrite may since have replaced the vars they name.
    std::vector<ExprPtr> visited_valid;
    visited_valid.reserve(decision.valid_shape.size());
    for (const auto& extent : decision.valid_shape) visited_valid.push_back(VisitExpr(extent));

    if (tensor_mode_) {
      auto narrowed = OpRegistry::GetInstance().Create(
          "tensor.set_validshape", {VisitExpr(seed), visited_valid[0], visited_valid[1]}, iter_arg->span_);
      auto narrowed_var =
          std::make_shared<Var>(seed->name_hint_ + "_narrowed", narrowed->GetType(), iter_arg->span_);
      prologue->push_back(std::make_shared<AssignStmt>(narrowed_var, narrowed, iter_arg->span_));
      return narrowed_var;
    }

    auto init_tile = As<TileType>(iter_arg->GetType());
    if (!init_tile || !index_.IsFreshTileSeed(seed.get())) return nullptr;

    auto narrowed =
        acc_init::BuildNarrowedAccInit(init_tile->shape_, visited_valid, init_tile->dtype_,
                                       seed->name_hint_ + "_narrowed", iter_arg->span_, decision.compact);
    for (auto& stmt : narrowed.stmts) prologue->push_back(std::move(stmt));
    return narrowed.value;
  }

  const ScopeIndex& index_;
  CarryDecisions decisions_;
  bool tensor_mode_;
  std::map<const Var*, VarPtr> replaced_;
};

FunctionPtr NarrowCarries(const FunctionPtr& func, bool tensor_mode) {
  if (!func || !func->body_) return func;

  ScopeIndex index;
  index.Build(func->body_);

  CarryAnalyzer analyzer(index, tensor_mode);
  analyzer.VisitStmt(func->body_);
  auto decisions = analyzer.Take();
  if (decisions.empty()) return func;

  CarryRewriter rewriter(index, std::move(decisions), tensor_mode);
  auto new_body = rewriter.VisitStmt(func->body_);
  if (new_body.get() == func->body_.get()) return func;
  auto new_func = MutableCopy(func);
  new_func->body_ = new_body;
  return new_func;
}

}  // namespace

FunctionPtr NarrowAccCarries(const FunctionPtr& func) { return NarrowCarries(func, false); }

FunctionPtr NarrowTensorMatmulCarries(const FunctionPtr& func) { return NarrowCarries(func, true); }

}  // namespace narrow_loop_carry
}  // namespace ir
}  // namespace pypto
