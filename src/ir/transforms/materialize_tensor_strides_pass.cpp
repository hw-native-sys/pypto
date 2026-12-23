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
 * @file materialize_tensor_strides_pass.cpp
 * @brief MaterializeTensorStrides pass — RFC #1300 §2.4.
 *
 * Walks every TensorType reachable from a Program (function params, return
 * types, body Vars, IterArgs, Call return types, recursively into TupleType)
 * and rewrites any ``view.has_value() && view.stride.empty()`` slot to its
 * packed canonical form per ``BuildLogicalStridesFromLayout``. This is the
 * "codegen entry contract" preparation step: after this pass runs, every
 * TensorType that carries a TensorView has explicit stride matching the
 * layout / shape, which the strict-mode ``TensorViewCanonical`` verifier
 * (also produced by this pass) then enforces.
 *
 * Bare TensorTypes (``!view.has_value()``) are left untouched — they are
 * implicitly ND-packed and the verifier accepts them in both modes.
 *
 * The pass is idempotent: re-running it on already-canonical IR is a no-op.
 */

#include <any>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"  // CHECK_SPAN / INTERNAL_CHECK; transitively pulls in error.h
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

namespace {

/// Assert that an NZ view has already been rewritten into its blocked form.
///
/// ``BlockNzTensorViews`` turns every logical ``pl.Tensor[..., pl.NZ]``
/// annotation into the blocked rank-5 shape whose trailing dims are
/// ``[16, c0]`` (see ``BlockNzShape``). Only in that form does NZ have a
/// canonical stride — the plain row-major one this pass is about to build.
///
/// Checking here rather than leaving it to the verifier keeps the pass honest
/// about the ``TensorViewCanonical`` property it declares as produced:
/// delegating the check means a malformed slot survives whenever verification
/// is disabled (``PYPTO_VERIFY_LEVEL=none``), only to resurface much later as
/// an opaque backend layout mismatch.
///
/// This is a pass invariant, not a user error — the user-facing alignment
/// diagnostics live in ``BlockNzShape``, which runs far earlier. An unblocked
/// NZ view reaching here means pass ``BlockNzTensorViews`` did not run or
/// missed a slot.
void CheckNzViewIsBlocked(const TensorView& view, const std::vector<ExprPtr>& shape, DataType dtype,
                          const Span& span) {
  if (view.layout != TensorLayout::NZ) return;
  INTERNAL_CHECK_SPAN(tensor_view_semantics::IsBlockedNzShape(shape, dtype, view.c0), span)
      << "Internal error: MaterializeTensorStrides found an NZ tensor whose shape is not blocked "
      << "(expected rank " << tensor_view_semantics::kNzBlockedRank << " with trailing dims ["
      << tensor_view_semantics::kNzFractalRow << ", " << tensor_view_semantics::NzC0Elems(dtype, view.c0)
      << "]), got rank " << shape.size() << " — BlockNzTensorViews did not run or missed it";
}

/// Accept logical MX views for PTOAS v0.74 and explicit legacy blocked views.
void CheckMxViewIsCanonical(const TensorView& view, const std::vector<ExprPtr>& shape, const Span& span,
                            bool mx_legalized) {
  if (!IsMxTensorLayout(view.layout)) return;
  // An aligned logical shape alone does not prove load offsets are aligned or
  // non-negative. Require the legalization pass even with explicit strides or
  // verification disabled, before claiming TensorViewCanonical.
  INTERNAL_CHECK_SPAN(shape.size() != 2 || mx_legalized, span)
      << "Internal error: MaterializeTensorStrides requires LegalizeMxScaleTensorViews "
         "(or legacy BlockMxScaleTensorViews) before accepting logical MX tensor views";
  INTERNAL_CHECK_SPAN(tensor_view_semantics::IsCanonicalMxShape(shape, view.layout), span)
      << "Internal error: MaterializeTensorStrides found an MX tensor whose shape is not canonical "
      << "(expected an aligned logical rank-2 shape or static [1, positive block count, positive group "
         "count, "
      << tile_view_semantics::kMXSFractalRows << ", " << tile_view_semantics::kMXSFractalCols
      << "]; MX_A_ND requires row-major [rows, positive even groups]) — "
      << "LegalizeMxScaleTensorViews did not run or missed it";
}

/// Rewrite a TensorType (including elements of tuples and HOST tensor arrays)
/// so that any ``view.has_value() && view.stride.empty()`` slot is filled
/// with a packed canonical stride per ``BuildLogicalStridesFromLayout``.
///
/// Returns the input TypePtr unchanged when no rewrite is needed (so callers
/// can identity-compare to skip downstream Var/Call rebuilds).
///
/// ``span`` locates the IR node carrying the type (Var / IterArg / Call /
/// Submit / function param / function return) and is only read when the type
/// is rejected.
TypePtr MaterializeType(const TypePtr& type, const Span& span, bool mx_legalized) {
  if (!type) return type;

  if (auto array = As<TensorArrayType>(type)) {
    auto element = MaterializeType(array->element_type_, span, mx_legalized);
    if (element == array->element_type_) return type;
    return std::make_shared<TensorArrayType>(array->extent_, As<TensorType>(element));
  }

  if (auto dist_type = As<DistributedTensorType>(type)) {
    if (!dist_type->tensor_view_.has_value()) {
      return type;
    }
    const TensorView& view = *dist_type->tensor_view_;
    // Checked before the stride short-circuit below, mirroring the verifier's
    // ordering: an unblocked NZ view is invalid whether or not its stride is
    // explicit.
    CheckNzViewIsBlocked(view, dist_type->shape_, dist_type->dtype_, span);
    CheckMxViewIsCanonical(view, dist_type->shape_, span, mx_legalized);
    if (!view.stride.empty()) {
      return type;
    }
    auto materialized_stride =
        tensor_view_semantics::BuildLogicalStridesFromLayout(dist_type->shape_, view.layout);
    TensorView new_view(std::move(materialized_stride), view.layout, view.valid_shape, view.pad, view.c0);
    return std::make_shared<DistributedTensorType>(dist_type->shape_, dist_type->dtype_, dist_type->memref_,
                                                   std::make_optional(std::move(new_view)),
                                                   dist_type->window_buffer_);
  }

  if (auto tensor_type = As<TensorType>(type)) {
    if (!tensor_type->tensor_view_.has_value()) {
      // Bare tensor — no view to materialize.
      return type;
    }
    const TensorView& view = *tensor_type->tensor_view_;
    CheckNzViewIsBlocked(view, tensor_type->shape_, tensor_type->dtype_, span);
    CheckMxViewIsCanonical(view, tensor_type->shape_, span, mx_legalized);
    if (!view.stride.empty()) {
      // Already explicit.
      return type;
    }
    auto materialized_stride =
        tensor_view_semantics::BuildLogicalStridesFromLayout(tensor_type->shape_, view.layout);
    TensorView new_view(std::move(materialized_stride), view.layout, view.valid_shape, view.pad, view.c0);
    return std::make_shared<TensorType>(tensor_type->shape_, tensor_type->dtype_, tensor_type->memref_,
                                        std::make_optional(std::move(new_view)));
  }

  if (auto tuple_type = As<TupleType>(type)) {
    std::vector<TypePtr> new_elems;
    new_elems.reserve(tuple_type->types_.size());
    bool changed = false;
    for (const auto& sub : tuple_type->types_) {
      auto new_sub = MaterializeType(sub, span, mx_legalized);
      if (new_sub.get() != sub.get()) changed = true;
      new_elems.push_back(std::move(new_sub));
    }
    if (!changed) return type;
    return std::make_shared<TupleType>(std::move(new_elems));
  }

  return type;
}

/// Mutator that swaps Vars / Calls whose carried TypePtr changes after
/// ``MaterializeType``. Uses a Var-substitution cache so every reference to
/// a rebuilt Var resolves to the same new Var (consistent with how
/// TileMemorySpaceMutator handles its ``var_cache_``).
class MaterializeTensorStridesMutator : public IRMutator {
 public:
  explicit MaterializeTensorStridesMutator(bool mx_legalized) : mx_legalized_(mx_legalized) {}

  /// Pre-populate the substitution cache with param/iter-arg Vars whose
  /// types were rebuilt at the function boundary. This way the body's
  /// references to those Vars resolve to the new Vars instead of the old.
  void AddSubstitution(const VarPtr& old_var, const VarPtr& new_var) { var_cache_[old_var] = new_var; }

 protected:
  ExprPtr VisitExpr_(const VarPtr& op) override {
    auto it = var_cache_.find(op);
    if (it != var_cache_.end()) {
      return it->second;
    }
    auto new_type = MaterializeType(op->GetType(), op->span_, mx_legalized_);
    if (new_type.get() == op->GetType().get()) {
      var_cache_[op] = op;
      return op;
    }
    auto new_var = std::make_shared<Var>(op->name_hint_, std::move(new_type), op->span_);
    var_cache_[op] = new_var;
    return new_var;
  }

  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    auto it = var_cache_.find(op);
    if (it != var_cache_.end()) {
      return it->second;
    }
    auto new_init = IRMutator::VisitExpr(op->initValue_);
    auto new_type = MaterializeType(op->GetType(), op->span_, mx_legalized_);
    bool init_changed = new_init.get() != op->initValue_.get();
    bool type_changed = new_type.get() != op->GetType().get();
    if (!init_changed && !type_changed) {
      var_cache_[op] = op;
      return op;
    }
    auto new_iter_arg = std::make_shared<IterArg>(op->name_hint_, std::move(new_type), new_init, op->span_);
    var_cache_[op] = new_iter_arg;
    return new_iter_arg;
  }

  ExprPtr VisitExpr_(const CallPtr& op) override {
    // First recurse into args / kwargs via the default IRMutator path, then
    // patch the return type if needed. Rebuild via OpRegistry when possible
    // so deduce-type stays authoritative; fall back to a direct Call ctor
    // for unregistered ops / GlobalVar calls (mirrors TileMemorySpaceMutator).
    std::vector<ExprPtr> new_args;
    new_args.reserve(op->args_.size());
    bool args_changed = false;
    for (const auto& arg : op->args_) {
      auto new_arg = IRMutator::VisitExpr(arg);
      if (new_arg.get() != arg.get()) args_changed = true;
      new_args.push_back(std::move(new_arg));
    }

    auto new_return_type = MaterializeType(op->GetType(), op->span_, mx_legalized_);
    bool type_changed = new_return_type.get() != op->GetType().get();

    // ``manual_dep_edges`` / ``compiler_manual_dep_edges`` carry VarPtrs that
    // reference Vars defined elsewhere in the IR. When this pass mints a
    // fresh Var for a Tensor whose view stride is being materialized, the
    // attr entries must follow — otherwise they dangle to the pre-pass
    // pointer and SSAVerify / orchestration codegen fail.
    std::vector<std::pair<std::string, std::any>> new_attrs;
    new_attrs.reserve(op->attrs_.size());
    bool attrs_changed = false;
    for (const auto& [k, v] : op->attrs_) {
      if (k == kAttrManualDepEdges || k == kAttrResourceDeps || k == kAttrCompilerManualDepEdges ||
          k == kAttrDumpVars) {
        if (const auto* edges = std::any_cast<std::vector<VarPtr>>(&v)) {
          std::vector<VarPtr> new_edges;
          new_edges.reserve(edges->size());
          bool any_changed = false;
          for (const auto& e : *edges) {
            if (!e) {
              new_edges.push_back(e);
              continue;
            }
            auto remapped_var = AsVarLike(IRMutator::VisitExpr(e));
            if (!remapped_var) {
              new_edges.push_back(e);
              continue;
            }
            if (remapped_var.get() != e.get()) any_changed = true;
            new_edges.push_back(std::move(remapped_var));
          }
          if (any_changed) {
            attrs_changed = true;
            new_attrs.emplace_back(k, std::any(std::move(new_edges)));
            continue;
          }
        }
      }
      new_attrs.emplace_back(k, v);
    }

    if (!args_changed && !type_changed && !attrs_changed) return op;

    // Direct ctor — preserve the (materialized) original type and ``attrs_``
    // rather than re-deducing via OpRegistry.
    //
    // Re-deducing would discard intentional type overrides that earlier passes
    // applied. Concrete case: FlattenTileNdTo2D rewrites a rank-3 ``tile.load``
    // result to a rank-2 ``TileType`` while keeping the load's offsets/shapes
    // args at rank 3 (the source-window expressions). If we routed back
    // through ``OpRegistry::Create`` here, ``DeduceTileLoadType`` would see
    // the rank-3 shape args and synthesize a fresh rank-3 ``TileType``,
    // silently undoing the 2D flattening. Forwarding ``op->attrs_`` likewise
    // preserves call metadata that earlier passes wrote (e.g. arg directions,
    // manual-dep edges) — re-deduction would drop those.
    std::vector<std::pair<std::string, std::any>> attrs_to_use;
    if (attrs_changed) {
      attrs_to_use = std::move(new_attrs);
    } else {
      attrs_to_use = op->attrs_;
    }
    return std::make_shared<Call>(op->op_, std::move(new_args), op->kwargs_, std::move(attrs_to_use),
                                  std::move(new_return_type), op->span_);
  }

  // Submit (pl.submit inside pl.manual_scope) is a sibling ObjectKind of Call,
  // so VisitExpr_(CallPtr) never sees it. Without this override the Submit
  // node's own ``Tuple[<returns>..., Scalar[TASK_ID]]`` return type keeps an
  // unmaterialized (empty-stride) TensorView while every other reachable
  // TensorType is materialized, silently violating the pass's contract
  // (see .claude/rules/pass-submit-awareness.md). The base IRMutator override
  // already recurses args_/deps_/Var-typed attrs; we only patch the return
  // type and rebuild, preserving Submit-ness (and deps_/attrs_/kwargs_).
  ExprPtr VisitExpr_(const SubmitPtr& op) override {
    auto base = IRMutator::VisitExpr_(op);
    auto submit = As<Submit>(base);
    if (!submit) return base;
    auto new_return_type = MaterializeType(submit->GetType(), submit->span_, mx_legalized_);
    if (new_return_type.get() == submit->GetType().get()) return submit;
    // MaterializeType recurses the TupleType, materializing each leading
    // return TensorType and leaving the trailing Scalar[TASK_ID] untouched.
    // Note the 7-arg Submit ctor order is (op, args, deps, kwargs, attrs, ...).
    return std::make_shared<Submit>(submit->op_, submit->args_, submit->deps_, submit->kwargs_,
                                    submit->attrs_, std::move(new_return_type), submit->span_,
                                    submit->core_num_, submit->sync_start_, submit->allow_early_resolve_,
                                    submit->predicate_);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    // Mirror TileMemorySpaceMutator's pattern: rebuild RHS first, then
    // ensure the LHS Var carries a matching type. If the RHS Call's
    // return type is more specific (materialized) than the LHS Var's
    // current type, sync the Var.
    auto new_var_expr = IRMutator::VisitExpr(op->var_);
    auto new_value = IRMutator::VisitExpr(op->value_);
    auto new_var = As<Var>(new_var_expr);
    // AssignStmt LHS is always a Var by construction; visiting it through the
    // mutator must yield a Var (or a substituted Var via var_cache_). If we
    // ever hit a non-Var here, that's a mutator-correctness bug — surface it
    // immediately rather than passing nullptr to the AssignStmt constructor.
    INTERNAL_CHECK(new_var) << "MaterializeTensorStrides: AssignStmt LHS visited to non-Var "
                            << "expression";

    if (auto new_call = As<Call>(new_value)) {
      auto rhs_type = new_call->GetType();
      if (rhs_type && rhs_type.get() != new_var->GetType().get()) {
        if (auto rhs_tensor = As<TensorType>(rhs_type)) {
          auto lhs_tensor = As<TensorType>(new_var->GetType());
          if (lhs_tensor && rhs_tensor.get() != lhs_tensor.get()) {
            auto synced_var = std::make_shared<Var>(new_var->name_hint_, rhs_type, new_var->span_);
            var_cache_[op->var_] = synced_var;
            new_var = synced_var;
          }
        }
      }
    }

    if (new_var.get() == op->var_.get() && new_value.get() == op->value_.get()) return op;
    return std::make_shared<AssignStmt>(new_var, new_value, op->span_);
  }

 private:
  bool mx_legalized_;
  std::unordered_map<VarPtr, VarPtr> var_cache_;
};

/// Materialize a single function: rebuild params / return_types / body.
/// Returns the input function unchanged when no rewrite is needed.
FunctionPtr TransformFunction(const FunctionPtr& func) {
  // The legacy pass also validates every MX access. It leaves MX_A_ND rank 2
  // because that source is already physical row-major, while blocking ZZ/NN.
  const bool mx_legalized =
      func->HasAttr("mx_tensor_views_legalized") || func->HasAttr("mx_tensor_views_blocked");
  // 1) Rewrite param types. New params get fresh Var objects; record old→new
  //    so body references resolve to the rewritten Var.
  bool params_changed = false;
  std::vector<VarPtr> new_params;
  new_params.reserve(func->params_.size());
  std::unordered_map<VarPtr, VarPtr> param_substitutions;
  for (const auto& old_param : func->params_) {
    auto new_type = MaterializeType(old_param->GetType(), old_param->span_, mx_legalized);
    if (new_type.get() == old_param->GetType().get()) {
      new_params.push_back(old_param);
      continue;
    }
    auto new_param = std::make_shared<Var>(old_param->name_hint_, std::move(new_type), old_param->span_);
    new_params.push_back(new_param);
    param_substitutions.emplace(old_param, new_param);
    params_changed = true;
  }

  // 2) Rewrite return_types in place (no Var indirection needed here).
  bool returns_changed = false;
  std::vector<TypePtr> new_return_types;
  new_return_types.reserve(func->return_types_.size());
  for (const auto& rt : func->return_types_) {
    auto new_rt = MaterializeType(rt, func->span_, mx_legalized);
    if (new_rt.get() != rt.get()) returns_changed = true;
    new_return_types.push_back(std::move(new_rt));
  }

  // 3) Walk body. Pre-populate the Var cache with param substitutions so
  //    body references to params resolve to the new Vars.
  MaterializeTensorStridesMutator mutator(mx_legalized);
  for (const auto& [old_var, new_var] : param_substitutions) {
    mutator.AddSubstitution(old_var, new_var);
  }
  StmtPtr new_body = func->body_;
  if (func->body_) {
    new_body = mutator.VisitStmt(func->body_);
  }

  bool body_changed = new_body.get() != func->body_.get();
  if (!params_changed && !returns_changed && !body_changed) {
    return func;
  }

  auto new_func = MutableCopy(func);
  if (params_changed) new_func->params_ = std::move(new_params);
  if (returns_changed) new_func->return_types_ = std::move(new_return_types);
  if (body_changed) new_func->body_ = std::move(new_body);
  // Function attrs share the body's Var identities (e.g. extern return
  // parameters), so they must follow the same cached substitutions.
  for (auto& [key, value] : new_func->attrs_) {
    if (auto remapped =
            MapAttrExprs(value, [&mutator](const ExprPtr& expr) { return mutator.VisitExpr(expr); })) {
      value = std::move(*remapped);
    }
  }
  return new_func;
}

}  // namespace

namespace pass {

Pass MaterializeTensorStrides() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    bool modified = false;
    std::map<GlobalVarPtr, FunctionPtr, GlobalVarPtrLess> new_functions;
    for (const auto& [gvar, func] : program->functions_) {
      auto new_func = TransformFunction(func);
      if (new_func.get() != func.get()) modified = true;
      new_functions[gvar] = std::move(new_func);
    }
    if (!modified) return program;
    return std::make_shared<Program>(std::move(new_functions), program->name_, program->span_);
  };
  return CreateProgramPass(pass_func, "MaterializeTensorStrides", kMaterializeTensorStridesProperties);
}

}  // namespace pass

}  // namespace ir
}  // namespace pypto
