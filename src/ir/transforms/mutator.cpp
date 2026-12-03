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

#include "pypto/ir/transforms/base/mutator.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <optional>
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
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/functor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

namespace {

// A substitution can follow both replacement expressions (`remap_resolving_`)
// and the type/operands of an unmapped variable (`vars_rebuilding_`). Tracking
// a shared Tarjan lowlink stack determines exactly which active frames lie on
// a cycle: a closed alias swap (a->b, b->a) inside a tensor shape closes below
// the enclosing variable rebuild, whereas any cycle traversing a rebuilding
// variable propagates back through it regardless of whether entry began at a
// mapped or unmapped node.
class ActiveVarRemap {
 public:
  ActiveVarRemap(std::unordered_map<const Expr*, size_t>& active, std::vector<size_t>& lowlinks,
                 size_t& cycles, const Expr* key)
      : active_(active), lowlinks_(lowlinks), cycles_(cycles), initial_cycles_(cycles), key_(key) {
    auto it = active.find(key);
    if (it != active.end()) {
      ++cycles;
      if (!lowlinks.empty()) {
        lowlinks.back() = std::min(lowlinks.back(), it->second);
      }
      return;
    }
    entered_ = true;
    entry_depth_ = lowlinks.size() + 1;
    lowlinks.push_back(std::numeric_limits<size_t>::max());
    active.emplace(key, entry_depth_);
  }
  ~ActiveVarRemap() {
    if (!entered_) return;
    const size_t lowlink = lowlinks_.back();
    lowlinks_.pop_back();
    active_.erase(key_);
    if (!lowlinks_.empty() && lowlink < entry_depth_) {
      lowlinks_.back() = std::min(lowlinks_.back(), lowlink);
    }
  }
  [[nodiscard]] bool Entered() const { return entered_; }
  [[nodiscard]] bool OnCycle() const { return entered_ && lowlinks_.back() <= entry_depth_; }
  [[nodiscard]] bool SawAnyCycle() const { return cycles_ != initial_cycles_; }

  ExprPtr RecordFresh(std::unordered_map<const Expr*, ExprPtr>& remap,
                      std::unordered_set<const Expr*>& rebuilt_vars, const VarPtr& fresh) const {
    CHECK_SPAN(!OnCycle(), key_->span_)
        << "Cyclic substitution while rebuilding variable '" << fresh->name_hint_
        << "': its type or operands depend on the variable being replaced";
    remap[key_] = fresh;
    rebuilt_vars.insert(fresh.get());
    return fresh;
  }

 private:
  std::unordered_map<const Expr*, size_t>& active_;
  std::vector<size_t>& lowlinks_;
  const size_t& cycles_;
  size_t initial_cycles_;
  const Expr* key_;
  size_t entry_depth_ = 0;
  bool entered_ = false;
};

/// Reconstruct a binary expression with new children, preserving the concrete type.
/// All binary ops share the constructor signature (ExprPtr, ExprPtr, DataType, Span).
ExprPtr ReconstructBinaryExpr(ObjectKind kind, ExprPtr left, ExprPtr right, DataType dtype,
                              const Span& span) {
  switch (kind) {
    case ObjectKind::Add:
      return std::make_shared<const Add>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Sub:
      return std::make_shared<const Sub>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Mul:
      return std::make_shared<const Mul>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::FloorDiv:
      return std::make_shared<const FloorDiv>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::FloorMod:
      return std::make_shared<const FloorMod>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::FloatDiv:
      return std::make_shared<const FloatDiv>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Min:
      return std::make_shared<const Min>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Max:
      return std::make_shared<const Max>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Pow:
      return std::make_shared<const Pow>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Eq:
      return std::make_shared<const Eq>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Ne:
      return std::make_shared<const Ne>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Lt:
      return std::make_shared<const Lt>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Le:
      return std::make_shared<const Le>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Gt:
      return std::make_shared<const Gt>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Ge:
      return std::make_shared<const Ge>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::And:
      return std::make_shared<const And>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Or:
      return std::make_shared<const Or>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::Xor:
      return std::make_shared<const Xor>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::BitAnd:
      return std::make_shared<const BitAnd>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::BitOr:
      return std::make_shared<const BitOr>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::BitXor:
      return std::make_shared<const BitXor>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::BitShiftLeft:
      return std::make_shared<const BitShiftLeft>(std::move(left), std::move(right), dtype, span);
    case ObjectKind::BitShiftRight:
      return std::make_shared<const BitShiftRight>(std::move(left), std::move(right), dtype, span);
    default:
      INTERNAL_CHECK_SPAN(false, span) << "Unknown binary expression kind in ReconstructBinaryExpr";
  }
}

/// Reconstruct a unary expression with a new operand, preserving the concrete type.
/// All unary ops share the constructor signature (ExprPtr, DataType, Span).
ExprPtr ReconstructUnaryExpr(ObjectKind kind, ExprPtr operand, DataType dtype, const Span& span) {
  switch (kind) {
    case ObjectKind::Abs:
      return std::make_shared<const Abs>(std::move(operand), dtype, span);
    case ObjectKind::Neg:
      return std::make_shared<const Neg>(std::move(operand), dtype, span);
    case ObjectKind::Not:
      return std::make_shared<const Not>(std::move(operand), dtype, span);
    case ObjectKind::BitNot:
      return std::make_shared<const BitNot>(std::move(operand), dtype, span);
    case ObjectKind::Cast:
      return std::make_shared<const Cast>(std::move(operand), dtype, span);
    default:
      INTERNAL_CHECK_SPAN(false, span) << "Unknown unary expression kind in ReconstructUnaryExpr";
  }
}

}  // namespace

// Top-level entry points
ProgramPtr IRMutator::VisitProgram(const ProgramPtr& program) {
  std::map<GlobalVarPtr, FunctionPtr, GlobalVarPtrLess> new_functions;
  bool changed = false;
  for (auto& [gv, func] : program->functions_) {
    auto new_func = VisitFunction(func);
    new_functions.emplace(gv, new_func);
    if (new_func.get() != func.get()) {
      changed = true;
    }
  }
  if (!changed) {
    return program;
  }
  return std::make_shared<const Program>(std::move(new_functions), program->name_, program->span_);
}

FunctionPtr IRMutator::VisitFunction(const FunctionPtr& func) {
  // Visit params first so var_remap_ is primed with old→fresh entries before
  // the body walk dereferences param uses; sibling params whose types embed
  // earlier params resolve through the cache.
  std::vector<VarPtr> new_params;
  new_params.reserve(func->params_.size());
  bool params_changed = false;
  for (size_t i = 0; i < func->params_.size(); ++i) {
    INTERNAL_CHECK_SPAN(func->params_[i], func->span_) << "Function has null param at index " << i;
    auto new_param_expr = VisitVarDefinition(func->params_[i]);
    INTERNAL_CHECK_SPAN(new_param_expr, func->span_) << "Function param at index " << i << " mutated to null";
    auto new_param = As<Var>(new_param_expr);
    INTERNAL_CHECK_SPAN(new_param, func->span_)
        << "Function param at index " << i << " mutated to non-Var (substitution map mapped a "
        << "function parameter to a non-Var expression — not supported)";
    if (new_param.get() != func->params_[i].get()) params_changed = true;
    new_params.push_back(std::move(new_param));
  }

  std::vector<TypePtr> new_return_types;
  new_return_types.reserve(func->return_types_.size());
  bool return_types_changed = false;
  for (const auto& rt : func->return_types_) {
    auto new_rt = RemapTypeViaVisitor(rt);
    if (new_rt.get() != rt.get()) return_types_changed = true;
    new_return_types.push_back(std::move(new_rt));
  }

  auto new_body = VisitStmt(func->body_);
  bool body_changed = (new_body.get() != func->body_.get());

  // A reference-valued function attr names a param, so remapping a param must
  // rewrite the attr too — otherwise it dangles to the pre-substitution Var,
  // which is the failure mode that made the Function-carried SPMD launch spec
  // untenable. Runs after the param walk has primed var_remap_.
  std::vector<std::pair<std::string, std::any>> new_attrs;
  bool attrs_changed = false;
  new_attrs.reserve(func->attrs_.size());
  for (const auto& [k, v] : func->attrs_) {
    auto remapped = MapAttrExprs(v, [this](const ExprPtr& e) { return ExprFunctor<ExprPtr>::VisitExpr(e); });
    if (remapped.has_value()) {
      attrs_changed = true;
      new_attrs.emplace_back(k, std::move(*remapped));
    } else {
      new_attrs.emplace_back(k, v);
    }
  }

  if (!params_changed && !return_types_changed && !body_changed && !attrs_changed) return func;
  // ``new_attrs`` carries every key — remapped entries and untouched copies
  // alike — so it can be moved unconditionally. A ternary against
  // ``func->attrs_`` would deduce a const reference and silently copy instead.
  return std::make_shared<const Function>(func->name_, std::move(new_params), func->param_directions_,
                                          std::move(new_return_types), std::move(new_body), func->span_,
                                          func->func_type_, func->level_, func->role_, std::move(new_attrs),
                                          func->requires_runtime_binding_, func->ir_stage_);
}

ExprPtr IRMutator::VisitVarDefinition(const VarPtr& var) { return ExprFunctor<ExprPtr>::VisitExpr(var); }

ExprPtr IRMutator::VisitExpr(const ExprPtr& expr) { return ExprFunctor<ExprPtr>::VisitExpr(expr); }

StmtPtr IRMutator::VisitStmt(const StmtPtr& stmt) { return StmtFunctor<StmtPtr>::VisitStmt(stmt); }

TypePtr IRMutator::RemapTypeViaVisitor(const TypePtr& type) {
  if (!type) return type;
  // No early-out on var_remap_.empty(): subclasses (e.g. DeepCloneMutator)
  // drive substitution through their own state and override VisitExpr_(VarPtr)
  // accordingly. Copy-on-write inside CloneTypeWithMemRefAndRemapExprs is the
  // load-bearing no-op short-circuit — it returns the original type when no
  // embedded expression actually changes.
  if (auto tuple_type = As<TupleType>(type)) {
    std::vector<TypePtr> new_types;
    new_types.reserve(tuple_type->types_.size());
    bool changed = false;
    for (const auto& elem : tuple_type->types_) {
      auto new_elem = RemapTypeViaVisitor(elem);
      if (new_elem.get() != elem.get()) changed = true;
      new_types.push_back(std::move(new_elem));
    }
    if (!changed) return type;
    return std::make_shared<TupleType>(std::move(new_types));
  }
  auto original_memref_opt = GetTypeMemRef(type);
  std::optional<MemRefPtr> new_memref_opt = original_memref_opt;
  if (original_memref_opt.has_value()) {
    auto remapped = ExprFunctor<ExprPtr>::VisitExpr(*original_memref_opt);
    auto as_memref = As<MemRef>(remapped);
    INTERNAL_CHECK_SPAN(as_memref, (*original_memref_opt)->span_)
        << "MemRef embedded in a type mutated to non-MemRef (substitution map mapped a "
        << "MemRef to a non-MemRef expression — not supported)";
    new_memref_opt = as_memref;
  }
  auto new_type = CloneTypeWithMemRefAndRemapExprs(
      type, new_memref_opt, [this](const ExprPtr& e) { return ExprFunctor<ExprPtr>::VisitExpr(e); });
  // A distributed view carries a pointer-identity link to its domain's window
  // slot. Follow the same visitor used for slots, including when only that
  // link changes. The shared shape/MemRef helper preserves this field verbatim.
  if (auto distributed = As<DistributedTensorType>(new_type);
      distributed && distributed->window_buffer_.has_value()) {
    auto window = As<WindowBuffer>(ExprFunctor<ExprPtr>::VisitExpr(*distributed->window_buffer_));
    INTERNAL_CHECK_SPAN(window, (*distributed->window_buffer_)->span_)
        << "DistributedTensorType window buffer mutated to non-WindowBuffer";
    if (window != *distributed->window_buffer_) {
      return std::make_shared<DistributedTensorType>(distributed->shape_, distributed->dtype_,
                                                     distributed->memref_, distributed->tensor_view_, window);
    }
  }
  return new_type;
}

ExprPtr IRMutator::ResolveVarRemapHit(const Expr* key, ExprPtr remapped) {
  if (!remapped || remapped.get() == key || rebuilt_vars_.count(remapped.get()) != 0) return remapped;
  // Cycle guard: if `key` is already being resolved on the stack, the user's
  // substitution map has a cycle (e.g. A→B, B→A). Return the unresolved value
  // rather than recursing forever.
  ActiveVarRemap visit(remap_resolving_, active_lowlink_, remap_cycles_, key);
  if (!visit.Entered()) return remapped;
  auto resolved = ExprFunctor<ExprPtr>::VisitExpr(remapped);
  if (visit.OnCycle()) return remapped;
  if (!visit.SawAnyCycle() && resolved.get() != remapped.get()) {
    var_remap_[key] = resolved;
  }
  return resolved;
}

ExprPtr IRMutator::VisitExpr_(const VarPtr& op) {
  auto it = var_remap_.find(op.get());
  if (it != var_remap_.end()) {
    return ResolveVarRemapHit(op.get(), it->second);
  }
  if (As<ScalarType>(op->GetType())) return op;
  if (rebuilt_vars_.count(op.get()) != 0) return op;
  ActiveVarRemap visit(vars_rebuilding_, active_lowlink_, remap_cycles_, op.get());
  if (!visit.Entered()) return op;
  // Walk the type because shape dims, TileView/TensorView fields, and any
  // embedded MemRef may embed Vars in var_remap_. Identity-bearing — must
  // mint via the proper Var constructor (MutableCopy is forbidden).
  auto new_type = RemapTypeViaVisitor(op->GetType());
  if (new_type.get() == op->GetType().get()) {
    return op;
  }
  auto fresh = std::make_shared<const Var>(op->name_hint_, std::move(new_type), op->span_);
  return visit.RecordFresh(var_remap_, rebuilt_vars_, fresh);
}

ExprPtr IRMutator::VisitExpr_(const IterArgPtr& op) {
  auto it = var_remap_.find(op.get());
  if (it != var_remap_.end()) {
    return ResolveVarRemapHit(op.get(), it->second);
  }
  if (rebuilt_vars_.count(op.get()) != 0) return op;
  ActiveVarRemap visit(vars_rebuilding_, active_lowlink_, remap_cycles_, op.get());
  if (!visit.Entered()) return op;
  INTERNAL_CHECK_SPAN(op->initValue_, op->span_) << "IterArg has null initValue";
  auto new_init_value = ExprFunctor<ExprPtr>::VisitExpr(op->initValue_);
  INTERNAL_CHECK_SPAN(new_init_value, op->span_) << "IterArg initValue mutated to null";
  auto new_type = RemapTypeViaVisitor(op->GetType());
  if (new_init_value.get() == op->initValue_.get() && new_type.get() == op->GetType().get()) {
    return op;
  }
  auto fresh = std::make_shared<const IterArg>(op->name_hint_, std::move(new_type), std::move(new_init_value),
                                               op->span_);
  return visit.RecordFresh(var_remap_, rebuilt_vars_, fresh);
}

ExprPtr IRMutator::VisitExpr_(const MemRefPtr& op) {
  auto it = var_remap_.find(op.get());
  if (it != var_remap_.end()) {
    return ResolveVarRemapHit(op.get(), it->second);
  }
  if (rebuilt_vars_.count(op.get()) != 0) return op;
  ActiveVarRemap visit(vars_rebuilding_, active_lowlink_, remap_cycles_, op.get());
  if (!visit.Entered()) return op;
  // MemRef's own type_ is the singleton MemRefType (no embedded exprs); only
  // base_/byte_offset_ need remapping.
  VarPtr new_base = op->base_;
  if (op->base_) {
    auto remapped_base = ExprFunctor<ExprPtr>::VisitExpr(op->base_);
    new_base = As<Var>(remapped_base);
    INTERNAL_CHECK_SPAN(new_base, op->span_)
        << "MemRef base_ mutated to non-Var (substitution map mapped a MemRef base "
        << "to a non-Var expression — not supported)";
  }
  ExprPtr new_offset = op->byte_offset_;
  if (op->byte_offset_) {
    new_offset = ExprFunctor<ExprPtr>::VisitExpr(op->byte_offset_);
  }
  // A declared allocation's slot index is an ordinary expression over SSA values,
  // so substitution has to follow it — otherwise a renamed loop variable leaves the
  // index pointing at the old Var.
  std::optional<ExprPtr> new_slot_index = op->slot_index_;
  if (op->slot_index_.has_value() && *op->slot_index_) {
    new_slot_index = ExprFunctor<ExprPtr>::VisitExpr(*op->slot_index_);
  }
  const bool slot_index_changed =
      new_slot_index.has_value() != op->slot_index_.has_value() ||
      (new_slot_index.has_value() && new_slot_index->get() != op->slot_index_->get());
  if (new_base.get() == op->base_.get() && new_offset.get() == op->byte_offset_.get() &&
      !slot_index_changed) {
    return op;
  }
  // Carry is_pinned_ / slot_count_ / slot_index_ through: a substituted MemRef
  // denotes the same storage as its source, and dropping them would silently turn
  // an author's declaration into a compiler allocation mid-pipeline.
  auto fresh =
      std::make_shared<const MemRef>(op->name_hint_, std::move(new_base), std::move(new_offset), op->size_,
                                     op->span_, op->is_pinned_, op->slot_count_, std::move(new_slot_index));
  return visit.RecordFresh(var_remap_, rebuilt_vars_, fresh);
}

ExprPtr IRMutator::VisitExpr_(const WindowBufferPtr& op) {
  auto it = var_remap_.find(op.get());
  if (it != var_remap_.end()) {
    return ResolveVarRemapHit(op.get(), it->second);
  }
  if (rebuilt_vars_.count(op.get()) != 0) return op;
  ActiveVarRemap visit(vars_rebuilding_, active_lowlink_, remap_cycles_, op.get());
  if (!visit.Entered()) return op;
  // WindowBuffer's own type_ is the singleton WindowBufferType (no embedded
  // exprs); only base_/size_ need remapping. Mirror MemRef's pattern.
  VarPtr new_base = op->base_;
  if (op->base_) {
    auto remapped_base = ExprFunctor<ExprPtr>::VisitExpr(op->base_);
    new_base = As<Var>(remapped_base);
    INTERNAL_CHECK_SPAN(new_base, op->span_)
        << "WindowBuffer base_ mutated to non-Var (substitution map mapped a WindowBuffer base "
        << "to a non-Var expression — not supported)";
  }
  ExprPtr new_size = op->size_;
  if (op->size_) {
    new_size = ExprFunctor<ExprPtr>::VisitExpr(op->size_);
  }
  if (new_base.get() == op->base_.get() && new_size.get() == op->size_.get()) {
    return op;
  }
  auto fresh =
      std::make_shared<const WindowBuffer>(std::move(new_base), std::move(new_size), op->load_from_host_,
                                           op->store_to_host_, op->span_, op->memory_source_, op->init_);
  return visit.RecordFresh(var_remap_, rebuilt_vars_, fresh);
}

ExprPtr IRMutator::VisitExpr_(const ConstIntPtr& op) { return op; }

ExprPtr IRMutator::VisitExpr_(const ConstFloatPtr& op) { return op; }

ExprPtr IRMutator::VisitExpr_(const ConstBoolPtr& op) { return op; }

ExprPtr IRMutator::VisitExpr_(const CallPtr& op) {
  std::vector<ExprPtr> new_args;
  bool args_changed = false;
  new_args.reserve(op->args_.size());

  for (size_t i = 0; i < op->args_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->args_[i], op->span_) << "Call has null argument at index " << i;
    auto new_arg = ExprFunctor<ExprPtr>::VisitExpr(op->args_[i]);
    INTERNAL_CHECK_SPAN(new_arg, op->span_) << "Call argument at index " << i << " mutated to null";
    new_args.push_back(new_arg);
    if (new_arg.get() != op->args_[i].get()) {
      args_changed = true;
    }
  }

  // Call's type_ is set by the deducer at construction and isn't auto-derived
  // from args, so the args walk alone won't propagate substitutions into a
  // returned TileType/TensorType's shape/view fields.
  auto new_type = RemapTypeViaVisitor(op->GetType());
  auto& registry = OpRegistry::GetInstance();
  if (args_changed && registry.IsRegistered(op->op_->name_)) {
    const auto& entry = registry.GetEntry(op->op_->name_);
    if (const auto reuse = entry.GetOutputReusesInputArg(); entry.GetRegSpec() && reuse) {
      // Register writes return their destination type, including rewritten
      // storage metadata. A stream flush names its destination at slot 1.
      new_type = new_args[*reuse]->GetType();
    }
  }
  bool type_changed = (new_type.get() != op->GetType().get());

  // Var-typed dependency attrs reference Vars defined elsewhere
  // in the IR; if those Vars get remapped (e.g. a fresh Var minted by the base
  // ``VisitExpr_(VarPtr)`` because a type field embedded another Var), the
  // attr entries must be rewritten too — otherwise they dangle to the
  // pre-mutation Var pointer and downstream codegen / lookup fails.
  std::vector<std::pair<std::string, std::any>> new_attrs;
  bool attrs_changed = false;
  new_attrs.reserve(op->attrs_.size());
  // Remap by stored type, matching ``IRVisitor::VisitExpr_(CallPtr)``. The two
  // must agree: anything the visitor reports as a live reference has to be
  // rewritten here, or substitution leaves the attr pointing at the pre-mutation
  // Var — e.g. the P==1 unroll folding ``r`` -> ``0`` rewrites the slice
  // subscripts but leaves ``worker=r`` dangling to the now-undefined loop var,
  // and codegen emits an unbound index. A key-gated remap could not keep that
  // promise for an attr key nobody thought to enumerate.
  for (const auto& [k, v] : op->attrs_) {
    auto remapped = MapAttrExprs(v, [this](const ExprPtr& e) { return ExprFunctor<ExprPtr>::VisitExpr(e); });
    if (remapped.has_value()) {
      attrs_changed = true;
      new_attrs.emplace_back(k, std::move(*remapped));
    } else {
      new_attrs.emplace_back(k, v);
    }
  }

  if (!args_changed && !type_changed && !attrs_changed) return op;
  std::vector<std::pair<std::string, std::any>> attrs_to_use;
  if (attrs_changed) {
    attrs_to_use = std::move(new_attrs);
  } else {
    attrs_to_use = op->attrs_;
  }
  return std::make_shared<const Call>(op->op_, std::move(new_args), op->kwargs_, std::move(attrs_to_use),
                                      std::move(new_type), op->span_);
}

ExprPtr IRMutator::VisitExpr_(const SubmitPtr& op) {
  std::vector<ExprPtr> new_args;
  bool args_changed = false;
  new_args.reserve(op->args_.size());

  for (size_t i = 0; i < op->args_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->args_[i], op->span_) << "Submit has null argument at index " << i;
    auto new_arg = ExprFunctor<ExprPtr>::VisitExpr(op->args_[i]);
    INTERNAL_CHECK_SPAN(new_arg, op->span_) << "Submit argument at index " << i << " mutated to null";
    new_args.push_back(new_arg);
    if (new_arg.get() != op->args_[i].get()) {
      args_changed = true;
    }
  }

  // Mutate deps_ — first-class field, distinct from attrs.
  std::vector<ExprPtr> new_deps;
  bool deps_changed = false;
  new_deps.reserve(op->deps_.size());
  for (size_t i = 0; i < op->deps_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->deps_[i], op->span_) << "Submit has null dep at index " << i;
    auto new_dep = ExprFunctor<ExprPtr>::VisitExpr(op->deps_[i]);
    INTERNAL_CHECK_SPAN(new_dep, op->span_) << "Submit dep at index " << i << " mutated to null";
    new_deps.push_back(new_dep);
    if (new_dep.get() != op->deps_[i].get()) {
      deps_changed = true;
    }
  }

  // Mutate core_num_ — an SPMD launch-spec Expr (pl.spmd_submit). It is a
  // first-class field carrying an SSA value (ConstInt or closure Var), so
  // substitution must rewrite it just like args_/deps_ (see
  // .claude/rules/pass-submit-awareness.md, rule 2: deps_ / launch operands
  // are part of the use-def chain).
  std::optional<ExprPtr> new_core_num = op->core_num_;
  bool core_num_changed = false;
  if (op->core_num_.has_value()) {
    INTERNAL_CHECK_SPAN(*op->core_num_, op->span_) << "Submit core_num is null";
    auto remapped = ExprFunctor<ExprPtr>::VisitExpr(*op->core_num_);
    INTERNAL_CHECK_SPAN(remapped, op->span_) << "Submit core_num mutated to null";
    if (remapped.get() != op->core_num_->get()) {
      new_core_num = remapped;
      core_num_changed = true;
    }
  }

  // Mutate the dispatch predicate (pl.spmd_submit(..., predicate=(t[i] > 0))) —
  // a first-class SSA-bearing Expr, so substitution must rewrite it like
  // args_/deps_/core_num_ (pass-submit-awareness.md rule 2).
  std::optional<ExprPtr> new_predicate = op->predicate_;
  bool predicate_changed = false;
  if (op->predicate_.has_value()) {
    INTERNAL_CHECK_SPAN(*op->predicate_, op->span_) << "Submit predicate is null";
    auto remapped = ExprFunctor<ExprPtr>::VisitExpr(*op->predicate_);
    INTERNAL_CHECK_SPAN(remapped, op->span_) << "Submit predicate mutated to null";
    if (remapped.get() != op->predicate_->get()) {
      new_predicate = remapped;
      predicate_changed = true;
    }
  }

  auto new_type = RemapTypeViaVisitor(op->GetType());
  bool type_changed = (new_type.get() != op->GetType().get());

  // Mutate Var-typed attrs (arg_direction_overrides_vars / dump_vars on Submit
  // args). Note: kAttrManualDepEdges is intentionally NOT consulted on Submit —
  // deps_ is the source of truth (see .claude/rules/pass-submit-awareness.md).
  std::vector<std::pair<std::string, std::any>> new_attrs;
  bool attrs_changed = false;
  new_attrs.reserve(op->attrs_.size());
  // Remapped by stored type, matching ``IRVisitor::VisitExpr_(SubmitPtr)``.
  // Previously this arm listed three keys while the Call arm listed a different
  // set plus ``IsExprValuedCallAttr``, so an Expr-valued attr such as
  // the legacy device-placement attr was rewritten on a Call but left stale on a Submit.
  for (const auto& [k, v] : op->attrs_) {
    auto remapped = MapAttrExprs(v, [this](const ExprPtr& e) { return ExprFunctor<ExprPtr>::VisitExpr(e); });
    if (remapped.has_value()) {
      attrs_changed = true;
      new_attrs.emplace_back(k, std::move(*remapped));
      continue;
    }
    new_attrs.emplace_back(k, v);
  }

  if (!args_changed && !deps_changed && !type_changed && !attrs_changed && !core_num_changed &&
      !predicate_changed) {
    return op;
  }
  std::vector<std::pair<std::string, std::any>> attrs_to_use;
  if (attrs_changed) {
    attrs_to_use = std::move(new_attrs);
  } else {
    attrs_to_use = op->attrs_;
  }
  return std::make_shared<const Submit>(op->op_, std::move(new_args), std::move(new_deps), op->kwargs_,
                                        std::move(attrs_to_use), std::move(new_type), op->span_,
                                        std::move(new_core_num), op->sync_start_, op->allow_early_resolve_,
                                        std::move(new_predicate));
}

ExprPtr IRMutator::VisitExpr_(const MakeTuplePtr& op) {
  std::vector<ExprPtr> new_elements;
  new_elements.reserve(op->elements_.size());
  bool changed = false;

  for (const auto& elem : op->elements_) {
    INTERNAL_CHECK_SPAN(elem, op->span_) << "MakeTuple has null element";
    auto new_elem = ExprFunctor<ExprPtr>::VisitExpr(elem);
    INTERNAL_CHECK_SPAN(new_elem, op->span_) << "MakeTuple element mutated to null";
    new_elements.push_back(new_elem);
    if (new_elem.get() != elem.get()) {
      changed = true;
    }
  }

  if (changed) {
    return std::make_shared<const MakeTuple>(std::move(new_elements), op->span_);
  }
  return op;
}

ExprPtr IRMutator::VisitExpr_(const TupleGetItemExprPtr& op) {
  INTERNAL_CHECK_SPAN(op->tuple_, op->span_) << "TupleGetItemExpr has null tuple";
  auto new_tuple = ExprFunctor<ExprPtr>::VisitExpr(op->tuple_);
  INTERNAL_CHECK_SPAN(new_tuple, op->span_) << "TupleGetItemExpr tuple mutated to null";

  if (new_tuple.get() != op->tuple_.get()) {
    return std::make_shared<const TupleGetItemExpr>(new_tuple, op->index_, op->span_);
  }
  return op;
}

ExprPtr IRMutator::VisitBinaryExpr_(const BinaryExprPtr& op) {
  INTERNAL_CHECK_SPAN(op->left_, op->span_) << "BinaryExpr has null left operand";
  INTERNAL_CHECK_SPAN(op->right_, op->span_) << "BinaryExpr has null right operand";
  auto new_left = ExprFunctor<ExprPtr>::VisitExpr(op->left_);
  auto new_right = ExprFunctor<ExprPtr>::VisitExpr(op->right_);
  INTERNAL_CHECK_SPAN(new_left, op->span_) << "BinaryExpr left operand mutated to null";
  INTERNAL_CHECK_SPAN(new_right, op->span_) << "BinaryExpr right operand mutated to null";
  if (new_left.get() != op->left_.get() || new_right.get() != op->right_.get()) {
    auto scalar_type = As<ScalarType>(op->GetType());
    INTERNAL_CHECK_SPAN(scalar_type, op->span_) << "BinaryExpr has null type";
    return ReconstructBinaryExpr(op->GetKind(), std::move(new_left), std::move(new_right),
                                 scalar_type->dtype_, op->span_);
  }
  return op;
}

ExprPtr IRMutator::VisitUnaryExpr_(const UnaryExprPtr& op) {
  INTERNAL_CHECK_SPAN(op->operand_, op->span_) << "UnaryExpr has null operand";
  auto new_operand = ExprFunctor<ExprPtr>::VisitExpr(op->operand_);
  INTERNAL_CHECK_SPAN(new_operand, op->span_) << "UnaryExpr operand mutated to null";
  if (new_operand.get() != op->operand_.get()) {
    auto scalar_type = As<ScalarType>(op->GetType());
    INTERNAL_CHECK_SPAN(scalar_type, op->span_) << "UnaryExpr has null type";
    return ReconstructUnaryExpr(op->GetKind(), std::move(new_operand), scalar_type->dtype_, op->span_);
  }
  return op;
}

#define DEFINE_BINARY_MUTATOR(OpType) \
  ExprPtr IRMutator::VisitExpr_(const OpType##Ptr& op) { return VisitBinaryExpr_(op); }

DEFINE_BINARY_MUTATOR(Add)
DEFINE_BINARY_MUTATOR(Sub)
DEFINE_BINARY_MUTATOR(Mul)
DEFINE_BINARY_MUTATOR(FloorDiv)
DEFINE_BINARY_MUTATOR(FloorMod)
DEFINE_BINARY_MUTATOR(FloatDiv)
DEFINE_BINARY_MUTATOR(Min)
DEFINE_BINARY_MUTATOR(Max)
DEFINE_BINARY_MUTATOR(Pow)
DEFINE_BINARY_MUTATOR(Eq)
DEFINE_BINARY_MUTATOR(Ne)
DEFINE_BINARY_MUTATOR(Lt)
DEFINE_BINARY_MUTATOR(Le)
DEFINE_BINARY_MUTATOR(Gt)
DEFINE_BINARY_MUTATOR(Ge)
DEFINE_BINARY_MUTATOR(And)
DEFINE_BINARY_MUTATOR(Or)
DEFINE_BINARY_MUTATOR(Xor)
DEFINE_BINARY_MUTATOR(BitAnd)
DEFINE_BINARY_MUTATOR(BitOr)
DEFINE_BINARY_MUTATOR(BitXor)
DEFINE_BINARY_MUTATOR(BitShiftLeft)
DEFINE_BINARY_MUTATOR(BitShiftRight)

#undef DEFINE_BINARY_MUTATOR

#define DEFINE_UNARY_MUTATOR(OpType) \
  ExprPtr IRMutator::VisitExpr_(const OpType##Ptr& op) { return VisitUnaryExpr_(op); }

DEFINE_UNARY_MUTATOR(Abs)
DEFINE_UNARY_MUTATOR(Neg)
DEFINE_UNARY_MUTATOR(Not)
DEFINE_UNARY_MUTATOR(BitNot)
DEFINE_UNARY_MUTATOR(Cast)

#undef DEFINE_UNARY_MUTATOR

StmtPtr IRMutator::VisitStmt_(const AssignStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->var_, op->span_) << "AssignStmt has null var";
  INTERNAL_CHECK_SPAN(op->value_, op->span_) << "AssignStmt has null value";
  auto new_var_expr = VisitVarDefinition(op->var_);
  auto new_value = ExprFunctor<ExprPtr>::VisitExpr(op->value_);
  INTERNAL_CHECK_SPAN(new_var_expr, op->span_) << "AssignStmt var mutated to null";
  INTERNAL_CHECK_SPAN(new_value, op->span_) << "AssignStmt value mutated to null";
  // As<Var> uses exact kind match, so also try As<MemRef> (MemRef inherits from Var)
  auto new_var = As<Var>(new_var_expr);
  if (!new_var) {
    auto memref = As<MemRef>(new_var_expr);
    if (memref) {
      new_var = std::static_pointer_cast<const Var>(memref);
    }
  }
  INTERNAL_CHECK_SPAN(new_var, op->span_) << "AssignStmt var is not a Var after mutation";
  if (new_var.get() != op->var_.get() || new_value.get() != op->value_.get()) {
    auto result = MutableCopy(op);
    result->var_ = std::move(new_var);
    result->value_ = std::move(new_value);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const IfStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->condition_, op->span_) << "IfStmt has null condition";
  auto new_condition = ExprFunctor<ExprPtr>::VisitExpr(op->condition_);
  INTERNAL_CHECK_SPAN(new_condition, op->span_) << "IfStmt condition mutated to null";

  INTERNAL_CHECK_SPAN(op->then_body_, op->span_) << "IfStmt has null then_body";
  auto new_then_body = StmtFunctor<StmtPtr>::VisitStmt(op->then_body_);
  INTERNAL_CHECK_SPAN(new_then_body, op->span_) << "IfStmt then_body mutated to null";
  bool then_changed = (new_then_body.get() != op->then_body_.get());

  std::optional<StmtPtr> new_else_body;
  bool else_changed = false;
  if (op->else_body_.has_value()) {
    INTERNAL_CHECK_SPAN(*op->else_body_, op->span_) << "IfStmt has null else_body";
    auto new_stmt = StmtFunctor<StmtPtr>::VisitStmt(*op->else_body_);
    INTERNAL_CHECK_SPAN(new_stmt, op->span_) << "IfStmt else_body mutated to null";
    new_else_body = new_stmt;
    if (new_stmt.get() != op->else_body_->get()) {
      else_changed = true;
    }
  }

  std::vector<VarPtr> new_return_vars;
  bool return_vars_changed = false;
  new_return_vars.reserve(op->return_vars_.size());
  for (size_t i = 0; i < op->return_vars_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->return_vars_[i], op->span_) << "IfStmt has null return_vars at index " << i;
    auto new_var_expr = VisitVarDefinition(op->return_vars_[i]);
    INTERNAL_CHECK_SPAN(new_var_expr, op->span_) << "IfStmt return_vars at index " << i << " mutated to null";
    auto new_var = As<Var>(new_var_expr);
    INTERNAL_CHECK_SPAN(new_var, op->span_)
        << "IfStmt return_vars at index " << i << " is not a Var after mutation";
    new_return_vars.push_back(new_var);
    if (new_var.get() != op->return_vars_[i].get()) {
      return_vars_changed = true;
    }
  }

  if (new_condition.get() != op->condition_.get() || then_changed || else_changed || return_vars_changed) {
    auto result = MutableCopy(op);
    result->condition_ = std::move(new_condition);
    result->then_body_ = std::move(new_then_body);
    result->else_body_ = new_else_body;
    result->return_vars_ = std::move(new_return_vars);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const YieldStmtPtr& op) {
  std::vector<ExprPtr> new_value;
  bool changed = false;
  new_value.reserve(op->value_.size());

  for (size_t i = 0; i < op->value_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->value_[i], op->span_) << "YieldStmt has null value at index " << i;
    auto new_expr = ExprFunctor<ExprPtr>::VisitExpr(op->value_[i]);
    INTERNAL_CHECK_SPAN(new_expr, op->span_) << "YieldStmt value at index " << i << " mutated to null";
    new_value.push_back(new_expr);
    if (new_expr.get() != op->value_[i].get()) {
      changed = true;
    }
  }

  if (changed) {
    auto result = MutableCopy(op);
    result->value_ = std::move(new_value);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const ReturnStmtPtr& op) {
  std::vector<ExprPtr> new_value;
  bool changed = false;
  new_value.reserve(op->value_.size());

  for (size_t i = 0; i < op->value_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->value_[i], op->span_) << "ReturnStmt has null value at index " << i;
    auto new_expr = ExprFunctor<ExprPtr>::VisitExpr(op->value_[i]);
    INTERNAL_CHECK_SPAN(new_expr, op->span_) << "ReturnStmt value at index " << i << " mutated to null";
    new_value.push_back(new_expr);
    if (new_expr.get() != op->value_[i].get()) {
      changed = true;
    }
  }

  if (changed) {
    auto result = MutableCopy(op);
    result->value_ = std::move(new_value);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const ForStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->loop_var_, op->span_) << "ForStmt has null loop_var";
  INTERNAL_CHECK_SPAN(op->start_, op->span_) << "ForStmt has null start";
  INTERNAL_CHECK_SPAN(op->stop_, op->span_) << "ForStmt has null stop";
  INTERNAL_CHECK_SPAN(op->step_, op->span_) << "ForStmt has null step";
  auto new_loop_var_expr = VisitVarDefinition(op->loop_var_);
  INTERNAL_CHECK_SPAN(new_loop_var_expr, op->span_) << "ForStmt loop_var mutated to null";
  auto new_loop_var = As<Var>(new_loop_var_expr);
  INTERNAL_CHECK_SPAN(new_loop_var, op->span_) << "ForStmt loop_var is not a Var after mutation";

  auto new_start = ExprFunctor<ExprPtr>::VisitExpr(op->start_);
  INTERNAL_CHECK_SPAN(new_start, op->span_) << "ForStmt start mutated to null";

  auto new_stop = ExprFunctor<ExprPtr>::VisitExpr(op->stop_);
  INTERNAL_CHECK_SPAN(new_stop, op->span_) << "ForStmt stop mutated to null";

  auto new_step = ExprFunctor<ExprPtr>::VisitExpr(op->step_);
  INTERNAL_CHECK_SPAN(new_step, op->span_) << "ForStmt step mutated to null";

  std::vector<IterArgPtr> new_iter_args;
  bool iter_args_changed = false;
  new_iter_args.reserve(op->iter_args_.size());
  for (size_t i = 0; i < op->iter_args_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->iter_args_[i], op->span_) << "ForStmt has null iter_args at index " << i;
    auto new_iter_arg_expr = VisitVarDefinition(op->iter_args_[i]);
    INTERNAL_CHECK_SPAN(new_iter_arg_expr, op->span_)
        << "ForStmt iter_args at index " << i << " mutated to null";
    auto new_iter_arg = As<IterArg>(std::static_pointer_cast<const IRNode>(new_iter_arg_expr));
    INTERNAL_CHECK_SPAN(new_iter_arg, op->span_)
        << "ForStmt iter_args at index " << i << " is not an IterArg after mutation";
    new_iter_args.push_back(new_iter_arg);
    if (new_iter_arg.get() != op->iter_args_[i].get()) {
      iter_args_changed = true;
    }
  }

  // Register old→new IterArg mappings so body references are substituted
  for (size_t i = 0; i < op->iter_args_.size(); ++i) {
    if (new_iter_args[i].get() != op->iter_args_[i].get()) {
      var_remap_[op->iter_args_[i].get()] = new_iter_args[i];
    }
  }

  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "ForStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "ForStmt body mutated to null";
  bool body_changed = (new_body.get() != op->body_.get());

  // Clean up IterArg remappings.
  // Safe to clean before visiting return_vars: return_vars are separate Var objects,
  // not references to IterArgs, so they don't need the remapping.
  for (const auto& old_iter_arg : op->iter_args_) {
    var_remap_.erase(old_iter_arg.get());
  }

  std::vector<VarPtr> new_return_vars;
  bool return_vars_changed = false;
  new_return_vars.reserve(op->return_vars_.size());
  for (size_t i = 0; i < op->return_vars_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->return_vars_[i], op->span_) << "ForStmt has null return_vars at index " << i;
    auto new_var_expr = VisitVarDefinition(op->return_vars_[i]);
    INTERNAL_CHECK_SPAN(new_var_expr, op->span_)
        << "ForStmt return_vars at index " << i << " mutated to null";
    auto new_var = As<Var>(new_var_expr);
    INTERNAL_CHECK_SPAN(new_var, op->span_)
        << "ForStmt return_vars at index " << i << " is not a Var after mutation";
    new_return_vars.push_back(new_var);
    if (new_var.get() != op->return_vars_[i].get()) {
      return_vars_changed = true;
    }
  }

  if (new_loop_var.get() != op->loop_var_.get() || new_start.get() != op->start_.get() ||
      new_stop.get() != op->stop_.get() || new_step.get() != op->step_.get() || iter_args_changed ||
      body_changed || return_vars_changed) {
    auto result = MutableCopy(op);
    result->loop_var_ = std::move(new_loop_var);
    result->start_ = std::move(new_start);
    result->stop_ = std::move(new_stop);
    result->step_ = std::move(new_step);
    result->iter_args_ = std::move(new_iter_args);
    result->body_ = std::move(new_body);
    result->return_vars_ = std::move(new_return_vars);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const WhileStmtPtr& op) {
  // Visit iter_args first (definitions), before condition and body (uses).
  std::vector<IterArgPtr> new_iter_args;
  bool iter_args_changed = false;
  new_iter_args.reserve(op->iter_args_.size());
  for (size_t i = 0; i < op->iter_args_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->iter_args_[i], op->span_) << "WhileStmt has null iter_args at index " << i;
    auto new_iter_arg_expr = VisitVarDefinition(op->iter_args_[i]);
    INTERNAL_CHECK_SPAN(new_iter_arg_expr, op->span_)
        << "WhileStmt iter_args at index " << i << " mutated to null";
    auto new_iter_arg = As<IterArg>(std::static_pointer_cast<const IRNode>(new_iter_arg_expr));
    INTERNAL_CHECK_SPAN(new_iter_arg, op->span_)
        << "WhileStmt iter_args at index " << i << " is not an IterArg after mutation";
    new_iter_args.push_back(new_iter_arg);
    if (new_iter_arg.get() != op->iter_args_[i].get()) {
      iter_args_changed = true;
    }
  }

  // Register old→new IterArg mappings so condition and body references are substituted
  for (size_t i = 0; i < op->iter_args_.size(); ++i) {
    if (new_iter_args[i].get() != op->iter_args_[i].get()) {
      var_remap_[op->iter_args_[i].get()] = new_iter_args[i];
    }
  }

  INTERNAL_CHECK_SPAN(op->condition_, op->span_) << "WhileStmt has null condition";
  auto new_condition = ExprFunctor<ExprPtr>::VisitExpr(op->condition_);
  INTERNAL_CHECK_SPAN(new_condition, op->span_) << "WhileStmt condition mutated to null";
  bool condition_changed = (new_condition.get() != op->condition_.get());

  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "WhileStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "WhileStmt body mutated to null";
  bool body_changed = (new_body.get() != op->body_.get());

  // Clean up IterArg remappings.
  // Safe to clean before visiting return_vars: return_vars are separate Var objects,
  // not references to IterArgs, so they don't need the remapping.
  for (const auto& old_iter_arg : op->iter_args_) {
    var_remap_.erase(old_iter_arg.get());
  }

  std::vector<VarPtr> new_return_vars;
  bool return_vars_changed = false;
  new_return_vars.reserve(op->return_vars_.size());
  for (size_t i = 0; i < op->return_vars_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->return_vars_[i], op->span_) << "WhileStmt has null return_vars at index " << i;
    auto new_var_expr = VisitVarDefinition(op->return_vars_[i]);
    INTERNAL_CHECK_SPAN(new_var_expr, op->span_)
        << "WhileStmt return_vars at index " << i << " mutated to null";
    auto new_var = As<Var>(new_var_expr);
    INTERNAL_CHECK_SPAN(new_var, op->span_)
        << "WhileStmt return_vars at index " << i << " is not a Var after mutation";
    new_return_vars.push_back(new_var);
    if (new_var.get() != op->return_vars_[i].get()) {
      return_vars_changed = true;
    }
  }

  if (condition_changed || iter_args_changed || body_changed || return_vars_changed) {
    auto result = MutableCopy(op);
    result->condition_ = std::move(new_condition);
    result->iter_args_ = std::move(new_iter_args);
    result->body_ = std::move(new_body);
    result->return_vars_ = std::move(new_return_vars);
    return result;
  }
  return op;
}

std::pair<std::vector<std::pair<std::string, std::any>>, bool> IRMutator::MutateScopeAttrs(
    const std::vector<std::pair<std::string, std::any>>& attrs) {
  std::vector<std::pair<std::string, std::any>> new_attrs;
  new_attrs.reserve(attrs.size());
  bool any_changed = false;
  // Remapped by stored type, matching ``IRVisitor::VisitScopeAttrs``. The old
  // key list covered manual_dep_edges / compiler_manual_dep_edges /
  // arg_direction_overrides_vars / dump_vars / task_id_var / predicate; any
  // other reference-valued scope attr was walked by the visitor but never
  // rewritten here.
  for (const auto& [k, v] : attrs) {
    auto remapped = MapAttrExprs(v, [this](const ExprPtr& e) { return ExprFunctor<ExprPtr>::VisitExpr(e); });
    if (remapped.has_value()) {
      any_changed = true;
      new_attrs.emplace_back(k, std::move(*remapped));
      continue;
    }
    new_attrs.emplace_back(k, v);
  }
  return {std::move(new_attrs), any_changed};
}

StmtPtr IRMutator::VisitStmt_(const InCoreScopeStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "InCoreScopeStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "InCoreScopeStmt body mutated to null";
  auto [new_attrs, attrs_changed] = MutateScopeAttrs(op->attrs_);
  if (new_body.get() != op->body_.get() || attrs_changed) {
    auto result = MutableCopy(op);
    result->body_ = std::move(new_body);
    if (attrs_changed) result->attrs_ = std::move(new_attrs);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const ClusterScopeStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "ClusterScopeStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "ClusterScopeStmt body mutated to null";
  // ``kAttrDumpVars`` (``pl.dump_tag`` / ``dumps=``) names Vars, so a
  // Var-substituting pass must rewrite it like the InCore / Spmd handlers do.
  auto [new_attrs, attrs_changed] = MutateScopeAttrs(op->attrs_);
  if (new_body.get() != op->body_.get() || attrs_changed) {
    auto result = MutableCopy(op);
    result->body_ = std::move(new_body);
    if (attrs_changed) result->attrs_ = std::move(new_attrs);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const GraphScopeStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "GraphScopeStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "GraphScopeStmt body mutated to null";
  // ``kAttrDumpVars`` (``pl.dump_tag`` / ``dumps=``) names Vars, so a
  // Var-substituting pass must rewrite it like the InCore / Spmd handlers do.
  auto [new_attrs, attrs_changed] = MutateScopeAttrs(op->attrs_);
  if (new_body.get() != op->body_.get() || attrs_changed) {
    auto result = MutableCopy(op);
    result->body_ = std::move(new_body);
    if (attrs_changed) result->attrs_ = std::move(new_attrs);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const RegScopeStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "RegScopeStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "RegScopeStmt body mutated to null";
  // ``kAttrDumpVars`` (``pl.dump_tag`` / ``dumps=``) names Vars, so a
  // Var-substituting pass must rewrite it like the InCore / Spmd handlers do.
  auto [new_attrs, attrs_changed] = MutateScopeAttrs(op->attrs_);
  if (new_body.get() != op->body_.get() || attrs_changed) {
    auto result = MutableCopy(op);
    result->body_ = std::move(new_body);
    if (attrs_changed) result->attrs_ = std::move(new_attrs);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const HierarchyScopeStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "HierarchyScopeStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "HierarchyScopeStmt body mutated to null";
  auto [new_attrs, attrs_changed] = MutateScopeAttrs(op->attrs_);
  if (new_body.get() != op->body_.get() || attrs_changed) {
    auto result = MutableCopy(op);
    result->body_ = std::move(new_body);
    if (attrs_changed) result->attrs_ = std::move(new_attrs);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const SpmdScopeStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->core_num_, op->span_) << "SpmdScopeStmt has null core_num";
  auto new_core_num = ExprFunctor<ExprPtr>::VisitExpr(op->core_num_);
  INTERNAL_CHECK_SPAN(new_core_num, op->span_) << "SpmdScopeStmt core_num mutated to null";

  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "SpmdScopeStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "SpmdScopeStmt body mutated to null";

  // Spmd scopes can carry kAttrTaskIdVar / kAttrManualDepEdges (the
  // `with pl.spmd(...) as tid:` capture form), so substitute over the attr Vars
  // just like the InCore / Hierarchy handlers — otherwise a
  // Var-substituting pass would leave the tid / dep edges pointing at stale Vars.
  auto [new_attrs, attrs_changed] = MutateScopeAttrs(op->attrs_);
  if (new_core_num.get() != op->core_num_.get() || new_body.get() != op->body_.get() || attrs_changed) {
    auto result = MutableCopy(op);
    result->core_num_ = std::move(new_core_num);
    result->body_ = std::move(new_body);
    if (attrs_changed) result->attrs_ = std::move(new_attrs);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const SplitAivScopeStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "SplitAivScopeStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "SplitAivScopeStmt body mutated to null";
  auto [new_attrs, attrs_changed] = MutateScopeAttrs(op->attrs_);
  if (new_body.get() != op->body_.get() || attrs_changed) {
    auto result = MutableCopy(op);  // split_/count_ copied automatically
    result->body_ = std::move(new_body);
    if (attrs_changed) result->attrs_ = std::move(new_attrs);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const RuntimeScopeStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "RuntimeScopeStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "RuntimeScopeStmt body mutated to null";

  if (new_body.get() != op->body_.get()) {
    auto result = MutableCopy(op);
    result->body_ = std::move(new_body);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const CommDomainScopeStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->body_, op->span_) << "CommDomainScopeStmt has null body";
  auto new_body = StmtFunctor<StmtPtr>::VisitStmt(op->body_);
  INTERNAL_CHECK_SPAN(new_body, op->span_) << "CommDomainScopeStmt body mutated to null";

  std::vector<WindowBufferPtr> new_slots;
  new_slots.reserve(op->slots_.size());
  bool slots_changed = false;
  for (size_t i = 0; i < op->slots_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->slots_[i], op->span_) << "CommDomainScopeStmt has null slot at index " << i;
    auto remapped = ExprFunctor<ExprPtr>::VisitExpr(op->slots_[i]);
    auto new_slot = As<WindowBuffer>(remapped);
    INTERNAL_CHECK_SPAN(new_slot, op->span_)
        << "CommDomainScopeStmt slot at index " << i << " mutated to non-WindowBuffer";
    if (new_slot.get() != op->slots_[i].get()) slots_changed = true;
    new_slots.push_back(std::move(new_slot));
  }
  auto [new_attrs, attrs_changed] = MutateScopeAttrs(op->attrs_);

  if (new_body.get() != op->body_.get() || slots_changed || attrs_changed) {
    auto result = MutableCopy(op);
    result->body_ = std::move(new_body);
    if (slots_changed) result->slots_ = std::move(new_slots);
    if (attrs_changed) result->attrs_ = std::move(new_attrs);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const SeqStmtsPtr& op) {
  std::vector<StmtPtr> new_stmts;
  bool changed = false;
  new_stmts.reserve(op->stmts_.size());
  for (size_t i = 0; i < op->stmts_.size(); ++i) {
    INTERNAL_CHECK_SPAN(op->stmts_[i], op->span_) << "SeqStmts has null statement at index " << i;
    auto new_stmt = StmtFunctor<StmtPtr>::VisitStmt(op->stmts_[i]);
    INTERNAL_CHECK_SPAN(new_stmt, op->span_) << "SeqStmts statement at index " << i << " mutated to null";
    new_stmts.push_back(new_stmt);
    if (new_stmt.get() != op->stmts_[i].get()) {
      changed = true;
    }
  }

  if (changed) {
    return SeqStmts::Flatten(std::move(new_stmts), op->span_);
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const EvalStmtPtr& op) {
  INTERNAL_CHECK_SPAN(op->expr_, op->span_) << "EvalStmt has null expr";
  auto new_expr = ExprFunctor<ExprPtr>::VisitExpr(op->expr_);
  INTERNAL_CHECK_SPAN(new_expr, op->span_) << "EvalStmt expr mutated to null";

  if (new_expr.get() != op->expr_.get()) {
    auto result = MutableCopy(op);
    result->expr_ = std::move(new_expr);
    return result;
  }
  return op;
}

StmtPtr IRMutator::VisitStmt_(const BreakStmtPtr& op) { return op; }

StmtPtr IRMutator::VisitStmt_(const ContinueStmtPtr& op) { return op; }

StmtPtr IRMutator::VisitStmt_(const InlineStmtPtr& op) { return op; }

StmtPtr IRMutator::VisitStmt_(const SimtScopeStmtPtr& op) {
  auto result = MutableCopy(op);
  bool changed = false;
  for (auto& dim : result->block_dims_) {
    auto mapped = VisitExpr(dim);
    changed |= mapped != dim;
    dim = std::move(mapped);
  }
  std::vector<std::pair<const Expr*, ExprPtr>> saved;
  for (size_t i = 0; i < op->private_scalars_.size(); ++i) {
    const auto& var = op->private_scalars_[i];
    auto mapped = AsVarLike(VisitExpr(var));
    CHECK(mapped) << "SIMT private scalar binding must remain a variable";
    changed |= mapped != var;
    result->private_scalars_[i] = mapped;
    auto it = var_remap_.find(var.get());
    saved.emplace_back(var.get(), it == var_remap_.end() ? nullptr : it->second);
  }
  result->body_ = VisitStmt(op->body_);
  for (const auto& [var, prior] : saved) {
    if (prior) {
      var_remap_[var] = prior;
    } else {
      var_remap_.erase(var);
    }
  }
  changed |= result->body_ != op->body_;
  return changed ? result : op;
}

StmtPtr IRMutator::VisitStmt_(const SimtLaunchStmtPtr& op) {
  auto result = MutableCopy(op);
  bool changed = false;
  for (auto& dim : result->block_dims_) {
    auto mapped = VisitExpr(dim);
    changed |= mapped != dim;
    dim = std::move(mapped);
  }
  for (auto& arg : result->args_) {
    auto mapped = VisitExpr(arg);
    changed |= mapped != arg;
    arg = std::move(mapped);
  }
  for (size_t i = 0; i < result->results_.size(); ++i) {
    auto& var = result->results_[i];
    auto mapped = AsVarLike(VisitExpr(var));
    INTERNAL_CHECK_SPAN(mapped, op->span_) << "SIMT result mutated to a non-variable";
    const auto& arg_type = result->args_[result->result_param_indices_[i]]->GetType();
    if (!structural_equal(mapped->GetType(), arg_type)) {
      // A rewritten storage argument (e.g. an identity tensor.view fold) may
      // acquire different metadata. The launch defines that same storage type;
      // record its new identity so all later uses observe the corrected type.
      if (auto iter_arg = As<IterArg>(mapped)) {
        mapped =
            std::make_shared<IterArg>(iter_arg->name_hint_, arg_type, iter_arg->initValue_, iter_arg->span_);
      } else {
        mapped = std::make_shared<Var>(mapped->name_hint_, arg_type, mapped->span_);
      }
      var_remap_[var.get()] = mapped;
    }
    changed |= mapped != var;
    var = std::move(mapped);
  }
  return changed ? result : op;
}

StmtPtr IRMutator::VisitStmt_(const StmtPtr& op) { return op; }

}  // namespace ir
}  // namespace pypto
