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

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/narrow_loop_carry.h"
#include "pypto/ir/transforms/utils/ssa_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {

namespace {

struct AutoNameSeed {
  std::string base_name;
  std::string qualifier;
};

static AutoNameSeed GetAutoNameSeed(const std::string& name) {
  auto parsed = auto_name::Parse(name);
  if (parsed.has_auto_suffix && (parsed.role.has_value() || parsed.version.has_value())) {
    return AutoNameSeed{parsed.base_name, parsed.qualifier};
  }
  return AutoNameSeed{name, ""};
}

static std::string BuildAutoNamedVersion(const std::string& name, const std::string& role, int version) {
  auto seed = GetAutoNameSeed(name);
  return auto_name::BuildName(seed.base_name, seed.qualifier, role, version);
}

// ═══════════════════════════════════════════════════════════════════════════
// Collectors — Pre-analysis visitors for loop variable classification
//
// All collectors use raw Var pointer identity.  After the parser/frontend
// reuses Var pointers for same-variable reassignment (#647), every
// occurrence of the same source-level variable already carries the same
// Var*, so no name-based canonicalization is needed.
// ═══════════════════════════════════════════════════════════════════════════

class TypeCollector : public IRVisitor {
 public:
  std::unordered_map<const Var*, TypePtr> types;
  void Collect(const StmtPtr& stmt) {
    if (stmt) VisitStmt(stmt);
  }

 protected:
  void VisitStmt_(const SimtLaunchStmtPtr& op) override {
    for (const auto& result : op->results_) types[result.get()] = result->GetType();
  }
  void VisitStmt_(const AssignStmtPtr& op) override {
    auto lhs_type = op->var_->GetType();
    if (types.count(op->var_.get()) && GetTypeMemRef(lhs_type)) {
      lhs_type = CloneTypeWithMemRef(lhs_type, std::nullopt);
    }
    types[op->var_.get()] = GetAuthoritativeAssignmentType(lhs_type, op->value_);
  }
  void VisitStmt_(const ForStmtPtr& op) override { VisitControlFlowBody(op->body_); }
  void VisitStmt_(const WhileStmtPtr& op) override { VisitControlFlowBody(op->body_); }
  void VisitStmt_(const IfStmtPtr& op) override {
    VisitControlFlowBody(op->then_body_);
    if (op->HasElse()) VisitControlFlowBody(op->else_body_);
  }
  void VisitStmt_(const SeqStmtsPtr& op) override {
    for (const auto& s : op->stmts_) VisitStmt(s);
  }
};

class UseCollector : public IRVisitor {
 public:
  std::unordered_set<const Var*> used;
  void Collect(const StmtPtr& stmt) {
    if (stmt) VisitStmt(stmt);
  }
  void CollectExpr(const ExprPtr& expr) {
    if (expr) VisitExpr(expr);
  }
  void CollectScopeAttrs(const ScopeStmtPtr& scope) { VisitScopeAttrs(scope); }

 protected:
  void VisitVarLike_(const VarPtr& op) override {
    if (op) used.insert(op.get());
    IRVisitor::VisitVarLike_(op);
  }
};

// ═══════════════════════════════════════════════════════════════════════════
// Live-in analysis — computes variables needed from the outer scope
//
// Order-aware: a variable defined before use within a compound statement
// is NOT counted as live-in. This prevents false escaping-var promotion
// for loop-local temporaries (issue #592) while correctly detecting
// variables used before reassignment (CodeRabbit review concern).
//
// Returns raw Var* pointers (pointer identity = variable identity).
// ═══════════════════════════════════════════════════════════════════════════

// Only assignments guaranteed to execute can kill a later use. In particular,
// a loop's explicit results are defined even when its body runs zero times.
// Accumulate straight-line regions into one set: copying each nested region's
// definitions into its parent would repeatedly walk the same descendants.
static void CollectDefiniteDefs(const StmtPtr& stmt, std::unordered_set<const Var*>& defs) {
  if (auto op = As<SeqStmts>(stmt)) {
    for (const auto& child : op->stmts_) CollectDefiniteDefs(child, defs);
    return;
  }
  if (auto op = As<ScopeStmt>(stmt)) {
    CollectDefiniteDefs(op->body_, defs);
    return;
  }

  defs.merge(var_collectors::CollectStmtDefinedVars(stmt));
  if (auto op = As<IfStmt>(stmt); op && op->HasElse()) {
    // Implicit rebindings are definite only when both branches define them.
    // Intersect by scanning the smaller summary; union-only regions above
    // never materialize or copy a separate set.
    std::unordered_set<const Var*> then_defs;
    std::unordered_set<const Var*> else_defs;
    CollectDefiniteDefs(op->then_body_->stmts_, then_defs);
    CollectDefiniteDefs(op->else_body_->stmts_, else_defs);
    if (then_defs.size() > else_defs.size()) then_defs.swap(else_defs);
    std::copy_if(then_defs.begin(), then_defs.end(), std::inserter(defs, defs.end()),
                 [&else_defs](const Var* var) { return else_defs.count(var) != 0; });
  }
}

// Forward declaration for mutual recursion
static std::unordered_set<const Var*> ComputeSeqLiveIn(const std::vector<StmtPtr>& stmts,
                                                       const std::vector<ExprPtr>& yields = {});

static std::unordered_set<const Var*> ComputeStmtLiveIn(const StmtPtr& stmt) {
  if (!stmt) return {};

  if (auto op = As<SimtLaunchStmt>(stmt)) {
    UseCollector uc;
    for (const auto& dim : op->block_dims_) uc.CollectExpr(dim);
    for (const auto& arg : op->args_) uc.CollectExpr(arg);
    return uc.used;
  }

  if (auto op = As<AssignStmt>(stmt)) {
    UseCollector uc;
    uc.CollectExpr(op->value_);
    return uc.used;
  }
  if (auto op = As<EvalStmt>(stmt)) {
    UseCollector uc;
    uc.CollectExpr(op->expr_);
    return uc.used;
  }
  if (auto op = As<ReturnStmt>(stmt)) {
    UseCollector uc;
    for (const auto& v : op->value_) uc.CollectExpr(v);
    return uc.used;
  }

  if (auto op = As<SeqStmts>(stmt)) {
    return ComputeSeqLiveIn(op->stmts_);
  }
  if (auto op = As<ForStmt>(stmt)) {
    UseCollector uc;
    uc.CollectExpr(op->start_);
    uc.CollectExpr(op->stop_);
    uc.CollectExpr(op->step_);
    for (const auto& ia : op->iter_args_) uc.CollectExpr(ia->initValue_);
    auto body_li = ComputeSeqLiveIn(op->body_->stmts_->stmts_, op->body_->yield_values_);
    body_li.erase(op->loop_var_.get());
    for (const auto& ia : op->iter_args_) body_li.erase(ia.get());
    uc.used.insert(body_li.begin(), body_li.end());
    return uc.used;
  }
  if (auto op = As<WhileStmt>(stmt)) {
    UseCollector uc;
    uc.CollectExpr(op->condition_);
    for (const auto& ia : op->iter_args_) uc.CollectExpr(ia->initValue_);
    auto body_li = ComputeSeqLiveIn(op->body_->stmts_->stmts_, op->body_->yield_values_);
    for (const auto& ia : op->iter_args_) body_li.erase(ia.get());
    uc.used.insert(body_li.begin(), body_li.end());
    return uc.used;
  }
  if (auto op = As<IfStmt>(stmt)) {
    UseCollector uc;
    uc.CollectExpr(op->condition_);
    auto then_li = ComputeSeqLiveIn(op->then_body_->stmts_->stmts_, op->then_body_->yield_values_);
    uc.used.insert(then_li.begin(), then_li.end());
    if (op->HasElse()) {
      auto else_li = ComputeSeqLiveIn(op->else_body_->stmts_->stmts_, op->else_body_->yield_values_);
      uc.used.insert(else_li.begin(), else_li.end());
    }
    return uc.used;
  }
  if (auto op = As<ScopeStmt>(stmt)) {
    auto body_li = ComputeStmtLiveIn(op->body_);
    // Scope attrs are resolved at entry, before any writes in the body.
    UseCollector uc;
    uc.CollectScopeAttrs(op);
    // SpmdScopeStmt::core_num_ is likewise evaluated in the enclosing scope.
    if (auto spmd = As<SpmdScopeStmt>(stmt)) uc.CollectExpr(spmd->core_num_);
    body_li.insert(uc.used.begin(), uc.used.end());
    return body_li;
  }
  return {};
}

static std::unordered_set<const Var*> ComputeSeqLiveIn(const std::vector<StmtPtr>& stmts,
                                                       const std::vector<ExprPtr>& yields) {
  std::unordered_set<const Var*> defined;
  std::unordered_set<const Var*> live_in;
  for (const auto& s : stmts) {
    auto stmt_li = ComputeStmtLiveIn(s);
    for (const auto& v : stmt_li) {  // NOLINT: set insertion is order-independent
      if (!defined.count(v)) live_in.insert(v);
    }
    CollectDefiniteDefs(s, defined);
  }
  UseCollector uc;
  for (const auto& value : yields) uc.CollectExpr(value);
  for (const auto* var : uc.used) {
    if (!defined.count(var)) live_in.insert(var);
  }
  return live_in;
}

// ═══════════════════════════════════════════════════════════════════════════
// SSA Converter — Transforms non-SSA IR to SSA form
//
// Algorithm:
//   1. Version each variable on every assignment (x → x_0, x_1, …)
//   2. Insert IterArg/yield operand/return_var for loop-carried values
//   3. Insert return_vars and branch yield operands for IfStmt merges
//   4. Promote escaping variables (defined inside loops, used after)
//
// Variable identity uses raw Var pointers.  The parser/frontend guarantees
// that reassignments of the same source-level variable share the same Var
// pointer (#647), so no name-based canonicalization is needed.
// ═══════════════════════════════════════════════════════════════════════════

class SSAConverter {
 public:
  FunctionPtr ConvertFunction(const FunctionPtr& func) {
    INTERNAL_CHECK(func) << "ConvertToSSA cannot run on null function";
    orig_params_ = func->params_;
    orig_param_directions_ = func->param_directions_;

    // Create versioned parameters
    std::vector<VarPtr> new_params;
    std::vector<ParamDirection> new_dirs;
    for (size_t i = 0; i < func->params_.size(); ++i) {
      auto key = func->params_[i].get();
      new_params.push_back(AllocVersion(key, func->params_[i]->GetType(), func->params_[i]->span_));
      new_dirs.push_back(func->param_directions_[i]);
    }

    StmtPtr new_body = func->body_ ? ConvertStmt(func->body_) : nullptr;

    auto result = MutableCopy(func);
    result->params_ = std::move(new_params);
    result->param_directions_ = std::move(new_dirs);
    result->body_ = std::move(new_body);
    // A function attr may legally reference a parameter, and the parameters
    // above were just re-versioned. Without this the attr keeps pointing at the
    // pre-SSA Var and the UseAfterDef function-attr walk reports it undefined.
    auto new_attrs = SubstCallAttrs(result->attrs_);
    if (new_attrs.has_value()) result->attrs_ = std::move(*new_attrs);
    return result;
  }

 private:
  // ── Expression substitution via lightweight IRMutator ──────────────

  class ExprSubstituter : public IRMutator {
   public:
    explicit ExprSubstituter(SSAConverter& converter, bool* retyped = nullptr)
        : converter_(converter), versions_(converter.cur_), retyped_(retyped) {}

   protected:
    ExprPtr VisitExpr_(const VarPtr& op) override {
      auto it = versions_.find(op.get());
      return it != versions_.end() ? it->second : op;
    }
    ExprPtr VisitExpr_(const IterArgPtr& op) override {
      auto it = versions_.find(op.get());
      return it != versions_.end() ? it->second : op;
    }
    // Substituting a newer tensor version can change its valid region. Propagate
    // that refinement through nested tensor ops whose result type was inferred.
    TypePtr SubstCallType(const CallPtr& original, const CallPtr& rewritten) {
      const auto type = original->GetType();
      if (As<TensorType>(type) && original->op_->name_.rfind("tensor.", 0) == 0) {
        for (size_t i = 0; i < original->args_.size(); ++i) {
          const auto old_type = original->args_[i]->GetType();
          const auto new_type = rewritten->args_[i]->GetType();
          if (old_type == new_type || !As<TensorType>(old_type) ||
              structural_equal(converter_.SubstType(old_type), new_type)) {
            continue;
          }
          const auto* entry = LookupOpEntry(original->op_);
          if (entry && !entry->RequiresExplicitType()) {
            const auto& infer = entry->GetDeduceType();
            if (structural_equal(type, infer(original->args_, original->kwargs_))) {
              auto inferred = infer(rewritten->args_, rewritten->kwargs_);
              if (retyped_ && !structural_equal(converter_.SubstType(type), inferred)) {
                *retyped_ = true;
              }
              return inferred;
            }
          }
          break;
        }
      }
      return converter_.SubstType(type);
    }

    ExprPtr VisitExpr_(const CallPtr& op) override {
      // Substitute arguments first (base class recurses into nested Calls)
      auto result = IRMutator::VisitExpr_(op);
      // Then substitute within the Call's return type (e.g., TensorView.valid_shape)
      auto call = std::static_pointer_cast<const Call>(result);
      auto new_type = SubstCallType(op, call);
      auto new_attrs = converter_.SubstCallAttrs(call->attrs_);
      bool type_changed = new_type.get() != call->GetType().get();
      bool attrs_changed = new_attrs.has_value();
      if (type_changed || attrs_changed) {
        std::vector<std::pair<std::string, std::any>> attrs_to_use;
        if (attrs_changed) {
          attrs_to_use = std::move(*new_attrs);
        } else {
          attrs_to_use = call->attrs_;
        }
        return std::make_shared<const Call>(call->op_, call->args_, call->kwargs_, std::move(attrs_to_use),
                                            type_changed ? new_type : call->GetType(), call->span_);
      }
      return result;
    }

    ExprPtr VisitExpr_(const SubmitPtr& op) override {
      // The base IRMutator already SSA-renames args_ and deps_ (both
      // first-class fields on Submit), so we only need to also rewrite the
      // return type and surface any kAttrArgDirOverrideVars Var renames
      // that the base did. Call's manual_dep_edges branch in SubstCallAttrs
      // does not apply on Submit — deps live in deps_ now.
      auto result = IRMutator::VisitExpr_(op);
      auto submit = std::static_pointer_cast<const Submit>(result);
      auto new_type = converter_.SubstType(submit->GetType());
      if (new_type.get() != submit->GetType().get()) {
        return std::make_shared<const Submit>(submit->op_, submit->args_, submit->deps_, submit->kwargs_,
                                              submit->attrs_, new_type, submit->span_, submit->core_num_,
                                              submit->sync_start_, submit->allow_early_resolve_,
                                              submit->predicate_);
      }
      return result;
    }

   private:
    SSAConverter& converter_;
    const std::unordered_map<const Var*, VarPtr>& versions_;
    bool* retyped_;
  };

  ExprPtr SubstExpr(const ExprPtr& e, bool* retyped = nullptr) {
    return e ? ExprSubstituter(*this, retyped).VisitExpr(e) : e;
  }

  /// Substitute reference-typed attrs on Call and Submit using MapAttrExprs.
  /// ExprPtr placement/launch attrs (worker, core_num), VarPtr and Var lists
  /// all retain the current SSA definitions. Dispatching by stored type keeps
  /// newly introduced expression attrs visible without adding a key allowlist.
  /// Returns a rebuilt attrs vector when any Var was rewritten, otherwise
  /// std::nullopt so the caller can keep the existing attrs vector verbatim.
  std::optional<std::vector<std::pair<std::string, std::any>>> SubstCallAttrs(
      const std::vector<std::pair<std::string, std::any>>& attrs) {
    bool changed = false;
    std::vector<std::pair<std::string, std::any>> out;
    out.reserve(attrs.size());
    // Substitute by stored type, matching ``ForEachAttrExpr`` on the visitor
    // side and ``MapAttrExprs`` in IRMutator. A key-gated version left any attr
    // key nobody enumerated pointing at its pre-SSA Var.
    for (const auto& [k, v] : attrs) {
      auto remapped = MapAttrExprs(v, [this](const ExprPtr& e) { return SubstExpr(e); });
      if (remapped.has_value()) {
        changed = true;
        out.emplace_back(k, std::move(*remapped));
        continue;
      }
      out.emplace_back(k, v);
    }
    if (!changed) return std::nullopt;
    return out;
  }

  TypePtr SubstType(const TypePtr& type) {
    if (!type) return type;
    if (auto tuple = As<TupleType>(type)) {
      std::vector<TypePtr> elements;
      elements.reserve(tuple->types_.size());
      bool changed = false;
      for (const auto& element : tuple->types_) {
        auto new_element = SubstType(element);
        if (new_element.get() != element.get()) changed = true;
        elements.push_back(std::move(new_element));
      }
      if (!changed) return type;
      return std::make_shared<TupleType>(std::move(elements));
    }

    return CloneTypeWithMemRefAndRemapExprs(type, GetTypeMemRef(type),
                                            [this](const ExprPtr& expr) { return SubstExpr(expr); });
  }

  // ── Version management ─────────────────────────────────────────────

  int NextVersion(const Var* key) { return ver_[key]++; }

  VarPtr AllocVersion(const Var* key, const TypePtr& type, const Span& span) {
    int v = NextVersion(key);
    auto var = std::make_shared<Var>(BuildAutoNamedVersion(key->name_hint_, "ssa", v), SubstType(type), span);
    cur_[key] = var;
    return var;
  }

  /// Register pre-existing iter_args from the original loop into cur_.
  /// Each iter_arg needs to update cur_ for its source variable so that
  /// uses inside the loop body get substituted correctly.
  ///
  /// For pre-existing iter_args (from a prior SSA pass / roundtrip), the
  /// original Var pointer is not directly available.  We store a mapping
  /// from iter_arg pointer → source Var pointer when we first process the
  /// loop's existing iter_args (see ConvertFor/ConvertWhile), so we can
  /// look them up here.
  void RegisterIterArgs(const std::vector<IterArgPtr>& ias,
                        const std::unordered_map<const Var*, const Var*>& ia_to_source) {
    for (const auto& ia : ias) {
      auto it = ia_to_source.find(ia.get());
      if (it != ia_to_source.end()) {
        cur_[it->second] = ia;
      }
      // Also register under the iter_arg's own pointer for self-reference
      cur_[ia.get()] = ia;
    }
  }

  /// Register pre-existing return_vars from the original loop into cur_.
  void RegisterExistingReturnVars(const std::vector<IterArgPtr>& ias, const std::vector<VarPtr>& rvs,
                                  const std::unordered_map<const Var*, const Var*>& ia_to_source) {
    for (size_t i = 0; i < ias.size() && i < rvs.size(); ++i) {
      auto it = ia_to_source.find(ias[i].get());
      if (it != ia_to_source.end()) {
        cur_[it->second] = rvs[i];
      }
    }
  }

  std::vector<VarPtr> RebuildExistingReturnVars(const std::vector<VarPtr>& rvs) {
    std::vector<VarPtr> rebuilt;
    rebuilt.reserve(rvs.size());
    for (const auto& rv : rvs) {
      if (!rv) {
        rebuilt.push_back(rv);
        continue;
      }
      auto new_rv = std::make_shared<Var>(rv->name_hint_, SubstType(rv->GetType()), rv->span_);
      cur_[rv.get()] = new_rv;
      rebuilt.push_back(std::move(new_rv));
    }
    return rebuilt;
  }

  // ── Statement dispatch ─────────────────────────────────────────────

  StmtPtr ConvertStmt(const StmtPtr& s) {
    if (!s) return s;
    auto kind = s->GetKind();
    CHECK_SPAN(kind != ObjectKind::SimtScopeStmt, s->span_) << "Run OutlineSimtScopes before ConvertToSSA";
    if (kind == ObjectKind::AssignStmt) return ConvertAssign(As<AssignStmt>(s));
    if (kind == ObjectKind::SeqStmts) return ConvertSeq(As<SeqStmts>(s), future_needs_);
    if (kind == ObjectKind::ForStmt) return ConvertFor(As<ForStmt>(s));
    if (kind == ObjectKind::WhileStmt) return ConvertWhile(As<WhileStmt>(s));
    if (kind == ObjectKind::IfStmt) return ConvertIf(As<IfStmt>(s));
    if (kind == ObjectKind::ReturnStmt) return ConvertReturn(As<ReturnStmt>(s));
    if (kind == ObjectKind::EvalStmt) return ConvertEval(As<EvalStmt>(s));
    if (kind == ObjectKind::SimtLaunchStmt) return ConvertSimtLaunch(As<SimtLaunchStmt>(s));
    if (kind == ObjectKind::InCoreScopeStmt || kind == ObjectKind::ClusterScopeStmt ||
        kind == ObjectKind::HierarchyScopeStmt || kind == ObjectKind::SpmdScopeStmt ||
        kind == ObjectKind::RuntimeScopeStmt || kind == ObjectKind::SplitAivScopeStmt ||
        kind == ObjectKind::CommDomainScopeStmt || kind == ObjectKind::GraphScopeStmt ||
        kind == ObjectKind::RegScopeStmt) {
      return ConvertScope(As<ScopeStmt>(s));
    }
    return s;
  }

  // ── AssignStmt ─────────────────────────────────────────────────────

  StmtPtr ConvertAssign(const AssignStmtPtr& op) {
    bool retyped = false;
    auto val = SubstExpr(op->value_, &retyped);
    auto key = op->var_.get();
    // A reused Var still has its first definition's type. Missing storage on
    // the new RHS is not a request to reuse that old binding (views commonly
    // omit MemRefs). Explicit annotations travel on the RHS Call instead.
    auto lhs_type = op->var_->GetType();
    // Exiting a loop or switching arms restores cur_, but a parser Var that
    // already received a version is still a reassignment at its next definition.
    if ((cur_.count(key) || ver_.count(key)) && GetTypeMemRef(lhs_type)) {
      lhs_type = CloneTypeWithMemRef(lhs_type, std::nullopt);
    }
    auto authoritative_type = GetAuthoritativeAssignmentType(lhs_type, val);
    auto var = AllocVersion(key, authoritative_type, op->var_->span_);
    if (retyped || (As<Var>(val) && retyped_by_subst_.count(As<Var>(val).get()))) {
      retyped_by_subst_.insert(var.get());
    }
    auto result = MutableCopy(op);
    result->var_ = var;
    result->value_ = val;
    return result;
  }

  // ── SeqStmts — computes future uses per-statement for escaping detection

  StmtPtr ConvertSeq(const SeqStmtsPtr& op, std::unordered_set<const Var*> live_out) {
    size_t n = op->stmts_.size();

    // Precompute suffix_needs[i] = variables needed from the outer scope by stmts[i..N-1].
    // Uses order-aware live-in analysis: a variable defined before use within a compound
    // statement is NOT counted as needed. Single backward pass, O(N * stmt_size).
    std::vector<std::unordered_set<const Var*>> suffix_needs(n + 1);
    suffix_needs[n] = std::move(live_out);
    for (size_t j = n; j > 0; --j) {
      auto live_in = ComputeStmtLiveIn(op->stmts_[j - 1]);
      std::unordered_set<const Var*> stmt_defs;
      CollectDefiniteDefs(op->stmts_[j - 1], stmt_defs);
      suffix_needs[j - 1] = live_in;
      for (const auto& v : suffix_needs[j]) {
        if (!stmt_defs.count(v)) {
          suffix_needs[j - 1].insert(v);
        }
      }
    }

    // Each child sees the live-out of its statement. Restore the enclosing
    // live-out when returning from a nested sequence.
    auto saved_future_needs = std::move(future_needs_);
    std::vector<StmtPtr> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      future_needs_ = std::move(suffix_needs[i + 1]);
      out.push_back(ConvertStmt(op->stmts_[i]));
    }
    future_needs_ = std::move(saved_future_needs);
    return SeqStmts::Flatten(std::move(out), op->span_);
  }

  // ── ForStmt ────────────────────────────────────────────────────────

  StmtPtr ConvertFor(const ForStmtPtr& op) {
    auto saved_future_needs = future_needs_;

    // Substitute range in outer scope
    auto new_start = SubstExpr(op->start_);
    auto new_stop = SubstExpr(op->stop_);
    auto new_step = SubstExpr(op->step_);
    auto before = cur_;

    // Process existing iter_args (substitute init values in outer scope)
    // and build ia_to_source mapping for RegisterIterArgs.
    std::vector<IterArgPtr> ias;
    std::unordered_map<const Var*, const Var*> ia_to_source;
    for (const auto& ia : op->iter_args_) {
      auto new_ia = std::make_shared<IterArg>(ia->name_hint_, SubstType(ia->GetType()),
                                              SubstExpr(ia->initValue_), ia->span_);
      ias.push_back(new_ia);
      // The original iter_arg IS the source variable for cur_ mapping
      ia_to_source[new_ia.get()] = ia.get();
    }

    // Pre-analysis: classify assigned variables
    var_collectors::VarDefUseCollector body_collector;
    body_collector.VisitControlFlowBody(op->body_);
    const auto& assigned = body_collector.var_assign_defs;
    auto lv_key = op->loop_var_.get();

    // Loop-carried: assigned in body AND existed before AND not loop_var/existing iter_arg
    std::vector<const Var*> carried;
    for (const auto& assigned_var : assigned) {  // NOLINT: result is sorted below
      if (assigned_var == lv_key) continue;
      bool is_existing_ia = false;
      for (const auto& ia : op->iter_args_) {
        if (ia.get() == assigned_var) {
          is_existing_ia = true;
          break;
        }
      }
      if (is_existing_ia) continue;
      if (before.count(assigned_var)) carried.push_back(assigned_var);
    }
    std::sort(carried.begin(), carried.end(),
              [](const Var* a, const Var* b) { return a->name_hint_ < b->name_hint_; });

    // Pre-detect escaping vars: assigned in body AND NOT existed before AND needed
    // by future code (order-aware: used before redefined in the future sequence).
    // Must be detected BEFORE body conversion so the IfStmt handler can see them
    // in current_version_ (needed for single-branch phi creation, issue #600).
    TypeCollector tc;
    tc.Collect(op->body_->stmts_);
    std::vector<const Var*> escaping;
    for (const auto& assigned_var : assigned) {  // NOLINT: result is sorted below
      if (assigned_var == lv_key) continue;
      if (before.count(assigned_var)) continue;
      if (!saved_future_needs.count(assigned_var)) continue;
      bool is_existing_ia = false;
      for (const auto& ia : op->iter_args_) {
        if (ia.get() == assigned_var) {
          is_existing_ia = true;
          break;
        }
      }
      if (is_existing_ia) continue;
      escaping.push_back(assigned_var);
    }
    std::sort(escaping.begin(), escaping.end(),
              [](const Var* a, const Var* b) { return a->name_hint_ < b->name_hint_; });

    // Create iter_args + return_vars for carried variables
    std::vector<VarPtr> carried_rvs;
    for (const auto& key : carried) {
      auto init = before.at(key);
      int iv = NextVersion(key);
      auto new_ia = std::make_shared<IterArg>(BuildAutoNamedVersion(key->name_hint_, "iter", iv),
                                              init->GetType(), init, op->span_);
      ias.push_back(new_ia);
      ia_to_source[new_ia.get()] = key;
      int rv = NextVersion(key);
      carried_rvs.push_back(std::make_shared<Var>(BuildAutoNamedVersion(key->name_hint_, "rv", rv),
                                                  init->GetType(), op->span_));
    }

    // Create iter_args + return_vars for escaping variables (pre-registered)
    std::vector<VarPtr> esc_rvs;
    for (const auto& key : escaping) {
      auto type_it = tc.types.find(key);
      if (type_it == tc.types.end()) continue;
      auto type = SubstType(type_it->second);
      auto init = FindInitValue(type, before);
      if (!init) {
        // Last resort: create a placeholder using any variable with matching type
        // This covers zero-trip loop cases
        init = std::make_shared<Var>(key->name_hint_, type, op->span_);
      }
      int iv = NextVersion(key);
      auto new_ia = std::make_shared<IterArg>(BuildAutoNamedVersion(key->name_hint_, "iter", iv), type, init,
                                              op->span_);
      ias.push_back(new_ia);
      ia_to_source[new_ia.get()] = key;
      int rv = NextVersion(key);
      auto rv_var = std::make_shared<Var>(BuildAutoNamedVersion(key->name_hint_, "rv", rv), type, op->span_);
      esc_rvs.push_back(rv_var);
    }

    // Version loop variable and register iter_args (including escaping)
    int lvv = NextVersion(lv_key);
    auto new_lv = std::make_shared<Var>(BuildAutoNamedVersion(lv_key->name_hint_, "idx", lvv),
                                        op->loop_var_->GetType(), op->loop_var_->span_);
    cur_[lv_key] = new_lv;
    RegisterIterArgs(ias, ia_to_source);
    for (size_t i = 0; i < carried.size(); ++i) cur_[carried[i]] = ias[op->iter_args_.size() + i];
    for (size_t i = 0; i < escaping.size(); ++i) {
      cur_[escaping[i]] = ias[op->iter_args_.size() + carried.size() + i];
    }

    // Convert body — IfStmt handler now sees escaping vars in cur_ via iter_args
    auto new_body = ConvertBody(op->body_);
    auto after = cur_;

    // Restore outer scope, register return_vars
    cur_ = before;
    for (size_t i = 0; i < carried.size(); ++i) cur_[carried[i]] = carried_rvs[i];
    for (size_t i = 0; i < escaping.size() && i < esc_rvs.size(); ++i) cur_[escaping[i]] = esc_rvs[i];
    auto existing_rvs = RebuildExistingReturnVars(op->return_vars_);
    RegisterExistingReturnVars(ias, existing_rvs, ia_to_source);

    // Build return_vars in iter_arg order: existing + carried + escaping
    std::vector<VarPtr> all_rvs;
    all_rvs.reserve(existing_rvs.size() + carried_rvs.size() + esc_rvs.size());
    for (const auto& rv : existing_rvs) all_rvs.push_back(rv);
    for (const auto& rv : carried_rvs) all_rvs.push_back(rv);
    for (const auto& rv : esc_rvs) all_rvs.push_back(rv);

    // Build yields in matching order
    auto yields = new_body->yield_values_;
    for (const auto& key : carried) yields.push_back(after.at(key));
    for (const auto& key : escaping) {
      auto it = after.find(key);
      if (it != after.end()) {
        yields.push_back(it->second);
      }
    }

    auto body = new_body->WithYieldValues(std::move(yields));

    auto result = MutableCopy(op);
    result->loop_var_ = std::move(new_lv);
    result->start_ = std::move(new_start);
    result->stop_ = std::move(new_stop);
    result->step_ = std::move(new_step);
    result->iter_args_ = std::move(ias);
    result->body_ = std::move(body);
    result->return_vars_ = std::move(all_rvs);
    return result;
  }

  // ── WhileStmt ──────────────────────────────────────────────────────

  StmtPtr ConvertWhile(const WhileStmtPtr& op) {
    auto saved_future_needs = future_needs_;
    auto before = cur_;

    // Process existing iter_args
    std::vector<IterArgPtr> ias;
    std::unordered_map<const Var*, const Var*> ia_to_source;
    for (const auto& ia : op->iter_args_) {
      auto new_ia = std::make_shared<IterArg>(ia->name_hint_, SubstType(ia->GetType()),
                                              SubstExpr(ia->initValue_), ia->span_);
      ias.push_back(new_ia);
      ia_to_source[new_ia.get()] = ia.get();
    }

    // Pre-analysis
    var_collectors::VarDefUseCollector body_collector;
    body_collector.VisitControlFlowBody(op->body_);
    const auto& assigned = body_collector.var_assign_defs;

    // Loop-carried classification
    std::vector<const Var*> carried;
    for (const auto& assigned_var : assigned) {  // NOLINT: result is sorted below
      bool is_existing_ia = false;
      for (const auto& ia : op->iter_args_) {
        if (ia.get() == assigned_var) {
          is_existing_ia = true;
          break;
        }
      }
      if (is_existing_ia) continue;
      if (before.count(assigned_var)) carried.push_back(assigned_var);
    }
    std::sort(carried.begin(), carried.end(),
              [](const Var* a, const Var* b) { return a->name_hint_ < b->name_hint_; });

    // Pre-detect escaping vars (same logic as ForStmt — see issue #600 comment there)
    TypeCollector tc;
    tc.Collect(op->body_->stmts_);
    std::vector<const Var*> escaping;
    for (const auto& assigned_var : assigned) {  // NOLINT: result is sorted below
      if (before.count(assigned_var)) continue;
      if (!saved_future_needs.count(assigned_var)) continue;
      bool is_existing_ia = false;
      for (const auto& ia : op->iter_args_) {
        if (ia.get() == assigned_var) {
          is_existing_ia = true;
          break;
        }
      }
      if (is_existing_ia) continue;
      escaping.push_back(assigned_var);
    }
    std::sort(escaping.begin(), escaping.end(),
              [](const Var* a, const Var* b) { return a->name_hint_ < b->name_hint_; });

    // Create iter_args + return_vars for carried
    std::vector<VarPtr> carried_rvs;
    for (const auto& key : carried) {
      auto init = before.at(key);
      int iv = NextVersion(key);
      auto new_ia = std::make_shared<IterArg>(BuildAutoNamedVersion(key->name_hint_, "iter", iv),
                                              init->GetType(), init, op->span_);
      ias.push_back(new_ia);
      ia_to_source[new_ia.get()] = key;
      int rv = NextVersion(key);
      carried_rvs.push_back(std::make_shared<Var>(BuildAutoNamedVersion(key->name_hint_, "rv", rv),
                                                  init->GetType(), op->span_));
    }

    // Create iter_args + return_vars for escaping variables (pre-registered)
    std::vector<VarPtr> esc_rvs;
    for (const auto& key : escaping) {
      auto type_it = tc.types.find(key);
      if (type_it == tc.types.end()) continue;
      auto type = SubstType(type_it->second);
      auto init = FindInitValue(type, before);
      if (!init) init = std::make_shared<Var>(key->name_hint_, type, op->span_);
      int iv = NextVersion(key);
      auto new_ia = std::make_shared<IterArg>(BuildAutoNamedVersion(key->name_hint_, "iter", iv), type, init,
                                              op->span_);
      ias.push_back(new_ia);
      ia_to_source[new_ia.get()] = key;
      int rv = NextVersion(key);
      esc_rvs.push_back(
          std::make_shared<Var>(BuildAutoNamedVersion(key->name_hint_, "rv", rv), type, op->span_));
    }

    // Register iter_args (including escaping), substitute condition, convert body
    RegisterIterArgs(ias, ia_to_source);
    for (size_t i = 0; i < carried.size(); ++i) cur_[carried[i]] = ias[op->iter_args_.size() + i];
    for (size_t i = 0; i < escaping.size(); ++i) {
      cur_[escaping[i]] = ias[op->iter_args_.size() + carried.size() + i];
    }
    auto new_cond = SubstExpr(op->condition_);
    auto new_body = ConvertBody(op->body_);
    auto after = cur_;

    // Restore outer scope
    cur_ = before;
    for (size_t i = 0; i < carried.size(); ++i) cur_[carried[i]] = carried_rvs[i];
    for (size_t i = 0; i < escaping.size() && i < esc_rvs.size(); ++i) cur_[escaping[i]] = esc_rvs[i];
    auto existing_rvs = RebuildExistingReturnVars(op->return_vars_);
    RegisterExistingReturnVars(ias, existing_rvs, ia_to_source);

    // Build return_vars: existing + carried + escaping
    std::vector<VarPtr> all_rvs;
    all_rvs.reserve(existing_rvs.size() + carried_rvs.size() + esc_rvs.size());
    for (const auto& rv : existing_rvs) all_rvs.push_back(rv);
    for (const auto& rv : carried_rvs) all_rvs.push_back(rv);
    for (const auto& rv : esc_rvs) all_rvs.push_back(rv);

    // Build yields
    auto yields = new_body->yield_values_;
    for (const auto& key : carried) yields.push_back(after.at(key));
    for (const auto& key : escaping) {
      auto it = after.find(key);
      if (it != after.end()) yields.push_back(it->second);
    }

    auto body = new_body->WithYieldValues(std::move(yields));

    auto result = MutableCopy(op);
    result->condition_ = std::move(new_cond);
    result->iter_args_ = std::move(ias);
    result->body_ = std::move(body);
    result->return_vars_ = std::move(all_rvs);
    return result;
  }

  // ── IfStmt — phi node synthesis ────────────────────────────────────

  StmtPtr ConvertIf(const IfStmtPtr& op) {
    auto cond = SubstExpr(op->condition_);
    auto before = cur_;

    // A use after the if can require an implicit phi, so each arm needs
    // the enclosing live-out in addition to its explicit yield operands.
    auto new_then = ConvertBody(op->then_body_, future_needs_);
    auto then_ver = cur_;

    // Restore and convert else branch
    cur_ = before;
    auto new_else = ConvertBody(op->else_body_, future_needs_);
    auto else_ver = cur_;

    // Find variables that diverged between branches
    std::vector<const Var*> phis;
    std::unordered_set<const Var*> seen;
    // NOLINT next two loops: phis is sorted afterward, so iteration order is irrelevant
    for (const auto& [key, v] : then_ver) {  // NOLINT(bugprone-nondeterministic-pointer-iteration-order)
      seen.insert(key);
      auto bi = before.find(key);
      if (bi != before.end()) {
        bool then_changed = (bi->second != v);
        auto ei = else_ver.find(key);
        bool else_changed = (ei != else_ver.end() && bi->second != ei->second);
        if (then_changed || else_changed) phis.push_back(key);
      } else if (else_ver.count(key)) {
        // New variable defined in BOTH branches needs a phi
        phis.push_back(key);
      }
    }
    for (const auto& [key, v] : else_ver) {  // NOLINT(bugprone-nondeterministic-pointer-iteration-order)
      if (seen.count(key)) continue;
      auto bi = before.find(key);
      if (bi != before.end() && bi->second != v) phis.push_back(key);
    }
    std::sort(phis.begin(), phis.end(),
              [](const Var* a, const Var* b) { return a->name_hint_ < b->name_hint_; });

    // No divergence — return simple IfStmt
    if (phis.empty() && op->return_vars_.empty()) {
      cur_ = before;
      auto result = MutableCopy(op);
      result->condition_ = std::move(cond);
      result->then_body_ = std::move(new_then);
      result->else_body_ = std::move(new_else);
      result->return_vars_ = {};
      return result;
    }

    // No new phis but existing return_vars (explicit SSA) — version return_vars, keep branch yields
    if (phis.empty()) {
      cur_ = before;
      std::vector<VarPtr> return_vars;
      for (const auto& rv : op->return_vars_) {
        auto rv_key = rv.get();
        int v = NextVersion(rv_key);
        auto nrv = std::make_shared<Var>(BuildAutoNamedVersion(rv_key->name_hint_, "rv", v),
                                         SubstType(rv->GetType()), rv->span_);
        return_vars.push_back(nrv);
        cur_[rv_key] = nrv;
      }
      auto result = MutableCopy(op);
      result->condition_ = std::move(cond);
      result->then_body_ = std::move(new_then);
      result->else_body_ = std::move(new_else);
      result->return_vars_ = std::move(return_vars);
      return result;
    }

    // Create phi outputs
    cur_ = before;
    std::vector<VarPtr> return_vars;
    std::vector<ExprPtr> then_yields, else_yields;

    for (const auto& key : phis) {
      VarPtr tv = then_ver.count(key) ? then_ver.at(key) : before.at(key);
      VarPtr ev = else_ver.count(key) ? else_ver.at(key) : before.at(key);
      int pv = NextVersion(key);
      auto phi =
          std::make_shared<Var>(BuildAutoNamedVersion(key->name_hint_, "phi", pv), tv->GetType(), op->span_);
      return_vars.push_back(phi);
      then_yields.push_back(tv);
      else_yields.push_back(ev);
      cur_[key] = phi;
    }

    // Preserve any existing return_vars not already handled as phis
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto& rv = op->return_vars_[i];
      auto rv_key = rv.get();
      bool handled = false;
      for (const auto& p : phis) {
        if (p == rv_key) {
          handled = true;
          break;
        }
      }
      if (!handled) {
        then_yields.push_back(new_then->yield_values_[i]);
        else_yields.push_back(new_else->yield_values_[i]);
        int v = NextVersion(rv_key);
        auto nrv = std::make_shared<Var>(BuildAutoNamedVersion(rv_key->name_hint_, "rv", v),
                                         SubstType(rv->GetType()), rv->span_);
        return_vars.push_back(nrv);
        cur_[rv_key] = nrv;
      }
    }

    auto result = MutableCopy(op);
    result->condition_ = std::move(cond);
    result->then_body_ = new_then->WithYieldValues(std::move(then_yields));
    result->else_body_ = new_else->WithYieldValues(std::move(else_yields));
    result->return_vars_ = std::move(return_vars);
    return result;
  }

  // ── Simple statements ──────────────────────────────────────────────

  StmtPtr ConvertReturn(const ReturnStmtPtr& op) {
    std::vector<ExprPtr> vals;
    for (const auto& v : op->value_) vals.push_back(SubstExpr(v));
    auto result = MutableCopy(op);
    result->value_ = std::move(vals);
    return result;
  }

  // Loops register their carried and escaping variables before converting
  // the body, so only explicit yields add live-out requirements there.
  ControlFlowBodyPtr ConvertBody(const ControlFlowBodyPtr& body,
                                 const std::unordered_set<const Var*>& live_out = {}) {
    UseCollector uses;
    uses.used.insert(live_out.begin(), live_out.end());
    for (const auto& value : body->yield_values_) uses.CollectExpr(value);
    auto stmts = EnsureFlatSeqStmts(ConvertSeq(body->stmts_, std::move(uses.used)), body->stmts_);
    auto values = body->yield_values_;
    for (auto& value : values) value = SubstExpr(value);
    return std::make_shared<ControlFlowBody>(stmts, std::move(values), body->span_, body->yield_span_);
  }

  StmtPtr ConvertEval(const EvalStmtPtr& op) {
    auto e = SubstExpr(op->expr_);
    if (e == op->expr_) return op;
    auto result = MutableCopy(op);
    result->expr_ = e;
    return result;
  }

  StmtPtr ConvertSimtLaunch(const SimtLaunchStmtPtr& op) {
    auto result = MutableCopy(op);
    // Resolve every input against the pre-launch environment before defining
    // any output, including a non-SSA storage variable updated in place.
    for (auto& dim : result->block_dims_) dim = SubstExpr(dim);
    for (auto& arg : result->args_) arg = SubstExpr(arg);
    for (auto& var : result->results_) {
      var = AllocVersion(var.get(), SubstType(var->GetType()), var->span_);
    }
    return result;
  }

  /// Substitute Var-typed entries in a ScopeStmt's ``attrs_``
  /// (``manual_dep_edges`` / ``task_id_var`` / ``arg_direction_overrides_vars`` /
  /// ``dump_vars``), plus the Expr-valued ``predicate`` attr (the
  /// ``with pl.spmd(..., predicate=(t[i] > 0)):`` dispatch predicate, whose
  /// operand tensor and index Vars must be versioned like any other use).
  /// Returns the rebuilt attrs and a flag indicating whether any
  /// entry was rewritten — mirrors the per-Call ``SubstCallAttrs`` so SSA
  /// renaming propagates into scope-level attrs the same way it does for Call
  /// attrs. ``dump_vars`` rides here as the carrier from ``pl.dump_tag`` /
  /// ``dumps=`` to the outliner: substituting BEFORE the body (see
  /// ``ConvertScope``) resolves each tagged tensor to the SSA version visible at
  /// scope entry — exactly the value the synthesised dispatch receives as an arg.
  std::pair<std::vector<std::pair<std::string, std::any>>, bool> SubstScopeAttrs(
      const std::vector<std::pair<std::string, std::any>>& attrs) {
    bool changed = false;
    std::vector<std::pair<std::string, std::any>> out;
    out.reserve(attrs.size());
    // Substitute by stored type. ``SubstScopeAttrs`` runs before the body is
    // converted (see ConvertScope), so attr references resolve to the SSA
    // versions visible at scope entry — the type dispatch changes which attrs
    // are covered, not when.
    for (const auto& [k, v] : attrs) {
      auto remapped = MapAttrExprs(v, [this](const ExprPtr& e) { return SubstExpr(e); });
      if (remapped.has_value()) {
        changed = true;
        out.emplace_back(k, std::move(*remapped));
        continue;
      }
      out.emplace_back(k, v);
    }
    return {std::move(out), changed};
  }

  StmtPtr ConvertScope(const ScopeStmtPtr& op) {
    // Substitute attrs (manual_dep_edges / task_id_var /
    // arg_direction_overrides_vars) BEFORE converting the body. Body
    // conversion advances ``cur_`` past any writes performed inside the
    // scope, so substituting after would resolve attr Var references to
    // post-body yield-result versions rather than to the SSA versions
    // visible at scope entry. The latter is what the user wrote — e.g.
    // ``with pl.at(..., no_dep_args=[k_cache])`` where ``k_cache`` names
    // an outer loop iter_arg, the body then reassigns ``k_cache`` via
    // ``pl.assemble``. The attr must point at the iter_arg, not the rebuilt
    // ``k_cache__rv_*`` from the yielded body.
    auto subst = SubstScopeAttrs(op->attrs_);
    // SpmdScopeStmt::core_num_ is evaluated in the OUTER scope — substitute
    // it BEFORE converting the body so it picks up the pre-body ``cur_``
    // versions (mirrors ConvertFor's handling of start_/stop_/step_).
    // Other ScopeStmt subclasses have no Var-bearing direct fields.
    ExprPtr new_core_num;
    bool core_num_changed = false;
    if (auto spmd = As<SpmdScopeStmt>(op)) {
      new_core_num = SubstExpr(spmd->core_num_);
      core_num_changed = (new_core_num.get() != spmd->core_num_.get());
    }

    // Block escaping-var promotion across non-Runtime scope boundaries (#1351).
    //
    // ``HierarchyScopeStmt`` / ``InCoreScopeStmt`` / ``ClusterScopeStmt`` /
    // ``SpmdScopeStmt`` / ``GraphScopeStmt`` separate the loops *inside*
    // their body from the use-site of any variable defined further down the
    // *outer* sequence. The inner loops cannot manufacture a working init
    // value for such a use (FindInitValue typically falls back to an
    // unversioned ``foo__FREE_VAR`` placeholder, which the SSA verifier
    // rejects) and would carry a value that is never threaded back to the
    // outer use site anyway. Trim ``future_needs_`` to variables already
    // visible in ``cur_`` at scope entry so the inner-loop escaping
    // detection (see ConvertFor::escaping above) ignores scope-local vars.
    //
    // ``cur_`` is intentionally NOT restored after the body — variables
    // first-defined inside the body and referenced after the scope must
    // still substitute to their in-body SSA version (relied on by passes
    // that emit ``out = pl.assemble(...)`` inside ``pl.at`` and return
    // ``out`` outside). Whether such a leak is user-legal is enforced by
    // other property verifiers, not by SSA.
    //
    // ``RuntimeScopeStmt`` is a thin ``pl.scope()`` codegen wrapper, not a
    // boundary — its body shares SSA state with the enclosing function and
    // stays fully transparent. ``SplitAivScopeStmt`` is likewise transparent:
    // it is never outlined and is lowered in place by LowerAutoVectorSplit
    // (pass 23), so its body shares SSA state with the enclosing function.
    const bool is_outline_boundary =
        !As<RuntimeScopeStmt>(op) && !As<SplitAivScopeStmt>(op) && !As<RegScopeStmt>(op);
    std::unordered_set<const Var*> saved_future_needs;
    if (is_outline_boundary) {
      saved_future_needs = future_needs_;
      std::unordered_set<const Var*> restricted;
      restricted.reserve(future_needs_.size());
      for (const auto* v : future_needs_) {
        if (cur_.count(v)) restricted.insert(v);
      }
      future_needs_ = std::move(restricted);
    }

    auto body = ConvertStmt(op->body_);

    if (is_outline_boundary) {
      future_needs_ = std::move(saved_future_needs);
    }
    auto& new_attrs = subst.first;
    const bool attrs_changed = subst.second;
    if (body == op->body_ && !attrs_changed && !core_num_changed) return op;
    // ScopeStmt is abstract; dispatch on the concrete derived class so MutableCopy
    // can construct the right subclass. Structured bindings are intentionally
    // avoided above — capturing them in this lambda is non-portable C++17
    // (clang-tidy rejects it as clang-diagnostic-error).
    auto rewrite = [&](auto&& concrete) -> StmtPtr {
      auto result = MutableCopy(concrete);
      result->body_ = body;
      if (attrs_changed) result->attrs_ = std::move(new_attrs);
      return result;
    };
    if (auto in_core = As<InCoreScopeStmt>(op)) return rewrite(in_core);
    if (auto cluster = As<ClusterScopeStmt>(op)) return rewrite(cluster);
    if (auto hier = As<HierarchyScopeStmt>(op)) return rewrite(hier);
    if (auto spmd = As<SpmdScopeStmt>(op)) {
      auto result = MutableCopy(spmd);
      result->body_ = body;
      if (attrs_changed) result->attrs_ = std::move(new_attrs);
      if (core_num_changed) result->core_num_ = std::move(new_core_num);
      return result;
    }
    if (auto runtime_scope = As<RuntimeScopeStmt>(op)) return rewrite(runtime_scope);
    if (auto split_aiv = As<SplitAivScopeStmt>(op)) return rewrite(split_aiv);
    if (auto comm_domain = As<CommDomainScopeStmt>(op)) return rewrite(comm_domain);
    if (auto graph = As<GraphScopeStmt>(op)) return rewrite(graph);
    if (auto reg = As<RegScopeStmt>(op)) return rewrite(reg);
    INTERNAL_UNREACHABLE_SPAN(op->span_) << "Unknown ScopeStmt subclass: " << op->TypeName();
    return op;
  }

  // ── Helpers ────────────────────────────────────────────────────────

  VarPtr FindInitValue(const TypePtr& type, const std::unordered_map<const Var*, VarPtr>& pre) {
    // Scalar expressions can produce distinct type objects for the same dtype.
    auto scalar = As<ScalarType>(type);
    auto matches_type = [&type, &scalar](const TypePtr& candidate) {
      if (candidate == type) return true;
      auto candidate_scalar = As<ScalarType>(candidate);
      return scalar && candidate_scalar && scalar->dtype_ == candidate_scalar->dtype_;
    };
    // Prefer Out/InOut parameter with matching type
    for (size_t i = 0; i < orig_params_.size(); ++i) {
      if (orig_param_directions_[i] == ParamDirection::Out ||
          orig_param_directions_[i] == ParamDirection::InOut) {
        auto key = orig_params_[i].get();
        auto it = pre.find(key);
        if (it != pre.end() && matches_type(it->second->GetType())) return it->second;
      }
    }
    // Fall back to any pre-loop variable with matching type (deterministic ordering by UniqueId)
    std::vector<std::pair<uint64_t, VarPtr>> candidates;
    for (const auto& [key, v] : pre) {
      if (matches_type(v->GetType())) {
        candidates.emplace_back(key->UniqueId(), v);
      }
    }
    if (!candidates.empty()) {
      std::sort(candidates.begin(), candidates.end());
      return candidates.front().second;
    }
    return nullptr;
  }

 public:
  const std::unordered_set<const Var*>& RetypedBySubst() const { return retyped_by_subst_; }

 private:
  // ── State ──────────────────────────────────────────────────────────

  std::unordered_map<const Var*, VarPtr> cur_;   // var pointer → latest version
  std::unordered_map<const Var*, int> ver_;      // var pointer → next version number
  std::unordered_set<const Var*> future_needs_;  // vars needed in subsequent stmts
  std::unordered_set<const Var*> retyped_by_subst_;
  std::vector<VarPtr> orig_params_;  // original function params
  std::vector<ParamDirection> orig_param_directions_;
};

// Check final SSA types for values re-inferred by SubstCallType after carry
// narrowing has had a chance to reconcile eligible loop carries.
class ControlFlowTensorValidShapeChecker : public IRVisitor {
 public:
  explicit ControlFlowTensorValidShapeChecker(const std::unordered_set<const Var*>& retyped)
      : retyped_(retyped) {}

 private:
  [[nodiscard]] bool IsRetyped(const ExprPtr& expr) const {
    const auto var = As<Var>(expr);
    return var && retyped_.count(var.get()) != 0;
  }

  static bool ValidShapesMatch(const ExprPtr& lhs, const ExprPtr& rhs) {
    if (lhs->GetType() == rhs->GetType()) return true;
    const auto left = As<TensorType>(lhs->GetType());
    const auto right = As<TensorType>(rhs->GetType());
    if (!left || !right) return true;
    const auto& a = GetEffectiveTensorValidShape(*left);
    const auto& b = GetEffectiveTensorValidShape(*right);
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](const ExprPtr& x, const ExprPtr& y) { return structural_equal(x, y); });
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    if (op->HasElse()) {
      const auto& then_values = op->then_body_->yield_values_;
      const auto& else_values = op->else_body_->yield_values_;
      for (size_t i = 0; i < std::min({op->return_vars_.size(), then_values.size(), else_values.size()});
           ++i) {
        if (!IsRetyped(then_values[i]) && !IsRetyped(else_values[i])) continue;
        const auto& result = op->return_vars_[i];
        CHECK_SPAN(ValidShapesMatch(result, then_values[i]) && ValidShapesMatch(result, else_values[i]),
                   op->span_)
            << "Incompatible tensor valid_shape across IfStmt branches for " << result->name_hint_;
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  template <typename LoopPtr>
  void CheckLoop(const LoopPtr& op) {
    const auto& yields = op->body_->yield_values_;
    for (size_t i = 0; i < std::min({op->iter_args_.size(), op->return_vars_.size(), yields.size()}); ++i) {
      if (!IsRetyped(yields[i])) continue;
      const auto& arg = op->iter_args_[i];
      CHECK_SPAN(ValidShapesMatch(arg, yields[i]) && ValidShapesMatch(arg, op->return_vars_[i]), op->span_)
          << "Incompatible tensor valid_shape for loop carry " << arg->name_hint_;
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForStmtPtr& op) override { CheckLoop(op); }
  void VisitStmt_(const WhileStmtPtr& op) override { CheckLoop(op); }

  const std::unordered_set<const Var*>& retyped_;
};

FunctionPtr TransformConvertToSSA(const FunctionPtr& func) {
  // HOST-level (Linqu >= 3) SubWorker functions carry their pure-Python body
  // as an opaque InlineStmt. Their parameters are not used by IR statements,
  // and SubWorker code generation references the user's original parameter
  // names verbatim from the captured source — so SSA renaming would only
  // desync the params from the body. Skip them.
  if (func->role_.has_value() && *func->role_ == Role::SubWorker && func->level_.has_value() &&
      LevelToLinquLevel(*func->level_) >= 3) {
    return func;
  }
  SSAConverter converter;
  auto result = narrow_loop_carry::NarrowTensorMatmulCarries(converter.ConvertFunction(func));
  if (!converter.RetypedBySubst().empty()) {
    ControlFlowTensorValidShapeChecker(converter.RetypedBySubst()).VisitStmt(result->body_);
  }
  return result;
}

}  // namespace

FunctionPtr ConvertFunctionToSSA(const FunctionPtr& function) { return TransformConvertToSSA(function); }

namespace pass {
Pass ConvertToSSA() {
  return CreateFunctionPass(TransformConvertToSSA, "ConvertToSSA", kConvertToSSAProperties);
}
}  // namespace pass

}  // namespace ir
}  // namespace pypto
