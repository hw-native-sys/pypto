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

#include "pypto/ir/transforms/utils/transform_utils.h"

#include <functional>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"

namespace pypto::ir::transform_utils {

namespace {

StmtPtr AppendInScope(const StmtPtr& body, const std::vector<StmtPtr>& stmts) {
  auto children = FlattenToStmts(body);
  if (!children.empty()) {
    auto& last = children.back();
    if (auto scope = As<RuntimeScopeStmt>(last)) {
      auto copy = MutableCopy(scope);
      copy->body_ = AppendInScope(scope->body_, stmts);
      last = copy;
      return SeqStmts::Flatten(children, body->span_);
    }
    if (auto scope = As<SplitAivScopeStmt>(last)) {
      auto copy = MutableCopy(scope);
      copy->body_ = AppendInScope(scope->body_, stmts);
      last = copy;
      return SeqStmts::Flatten(children, body->span_);
    }
  }
  children.insert(children.end(), stmts.begin(), stmts.end());
  return SeqStmts::Flatten(children, body->span_);
}

/// Seeds IRMutator::var_remap_ from the user-supplied substitution map; the
/// base mutator's type-aware visitors do the rest.
template <typename ValueT>
class SubstituteMutator : public IRMutator {
 public:
  explicit SubstituteMutator(const std::unordered_map<const Var*, ValueT>& var_map) {
    for (const auto& [k, v] : var_map) {
      var_remap_[k] = v;
    }
  }

 protected:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto rewritten = As<Call>(IRMutator::VisitExpr_(op));
    auto kwargs = rewritten->kwargs_;
    bool changed = false;
    for (auto& [key, value] : kwargs) {
      auto mapped = MapAttrExprs(value, [this](const ExprPtr& expr) { return VisitExpr(expr); });
      if (mapped) {
        value = std::move(*mapped);
        changed = true;
      }
    }
    if (!changed) return rewritten;
    auto result = MutableCopy(rewritten);
    result->kwargs_ = std::move(kwargs);
    return result;
  }
};

class CallLikeFinder : public IRVisitor {
 public:
  bool found = false;

 private:
  // Finding the outer call is sufficient; its arguments cannot change the answer.
  void VisitExpr_(const CallPtr&) override { found = true; }
  void VisitExpr_(const SubmitPtr&) override { found = true; }
};

}  // namespace

ControlFlowBodyPtr AppendInTrailingScope(const ControlFlowBodyPtr& body, const std::vector<StmtPtr>& stmts) {
  if (stmts.empty()) return body;
  return body->WithStmts(EnsureFlatSeqStmts(AppendInScope(body->stmts_, stmts)));
}

bool ExprContainsCallLike(const ExprPtr& expr) {
  if (!expr) return false;
  CallLikeFinder finder;
  finder.VisitExpr(expr);
  return finder.found;
}

// Var* → VarPtr
ExprPtr Substitute(const ExprPtr& expr, const std::unordered_map<const Var*, VarPtr>& var_map) {
  SubstituteMutator<VarPtr> mutator(var_map);
  return mutator.VisitExpr(expr);
}
StmtPtr Substitute(const StmtPtr& body, const std::unordered_map<const Var*, VarPtr>& var_map) {
  SubstituteMutator<VarPtr> mutator(var_map);
  return mutator.VisitStmt(body);
}
ControlFlowBodyPtr Substitute(const ControlFlowBodyPtr& body,
                              const std::unordered_map<const Var*, VarPtr>& var_map) {
  SubstituteMutator<VarPtr> mutator(var_map);
  return mutator.VisitControlFlowBody(body);
}

// Var* → ExprPtr
ExprPtr Substitute(const ExprPtr& expr, const std::unordered_map<const Var*, ExprPtr>& var_map) {
  SubstituteMutator<ExprPtr> mutator(var_map);
  return mutator.VisitExpr(expr);
}
StmtPtr Substitute(const StmtPtr& body, const std::unordered_map<const Var*, ExprPtr>& var_map) {
  SubstituteMutator<ExprPtr> mutator(var_map);
  return mutator.VisitStmt(body);
}
ControlFlowBodyPtr Substitute(const ControlFlowBodyPtr& body,
                              const std::unordered_map<const Var*, ExprPtr>& var_map) {
  SubstituteMutator<ExprPtr> mutator(var_map);
  return mutator.VisitControlFlowBody(body);
}

CallPtr RebuildRegisteredCall(const CallPtr& original, const std::vector<ExprPtr>& rewritten_args,
                              const std::function<ExprPtr(const ExprPtr&)>& remap_expr) {
  INTERNAL_CHECK(original) << "Internal error: rebuilding an operator requires an original Call";
  auto& registry = OpRegistry::GetInstance();
  INTERNAL_CHECK_SPAN(original->op_ && !As<GlobalVar>(original->op_) &&
                          registry.IsRegistered(original->op_->name_) &&
                          !registry.GetEntry(original->op_->name_).RequiresExplicitType() && remap_expr,
                      original->span_)
      << "Internal error: registered-call rebuilding requires a type-deducible operator and remapper";
  auto remap_fields = [&](const auto& fields) {
    auto updated = fields;
    for (auto& [key, value] : updated) {
      if (auto mapped = MapAttrExprs(value, remap_expr)) value = std::move(*mapped);
    }
    return updated;
  };
  auto kwargs = remap_fields(original->kwargs_);
  auto attrs = remap_fields(original->attrs_);
  auto deduced = registry.Create(original->op_->name_, rewritten_args, kwargs, original->span_);
  return PreserveCallAttrs(attrs, deduced);
}

// ---------------------------------------------------------------------------
// CollectDefVars
// ---------------------------------------------------------------------------

void CollectDefVars(const StmtPtr& stmt, std::vector<VarPtr>& result) {
  if (!stmt) return;

  auto kind = stmt->GetKind();
  switch (kind) {
    case ObjectKind::AssignStmt: {
      auto assign = std::static_pointer_cast<const AssignStmt>(stmt);
      result.push_back(assign->var_);
      break;
    }
    case ObjectKind::SeqStmts: {
      auto seq = std::static_pointer_cast<const SeqStmts>(stmt);
      for (const auto& s : seq->stmts_) {
        CollectDefVars(s, result);
      }
      break;
    }
    case ObjectKind::ForStmt: {
      auto for_stmt = std::static_pointer_cast<const ForStmt>(stmt);
      CollectDefVars(for_stmt->body_->stmts_, result);
      break;
    }
    case ObjectKind::WhileStmt: {
      auto while_stmt = std::static_pointer_cast<const WhileStmt>(stmt);
      CollectDefVars(while_stmt->body_->stmts_, result);
      break;
    }
    case ObjectKind::IfStmt: {
      auto if_stmt = std::static_pointer_cast<const IfStmt>(stmt);
      CollectDefVars(if_stmt->then_body_->stmts_, result);
      if (if_stmt->HasElse()) {
        CollectDefVars(if_stmt->else_body_->stmts_, result);
      }
      break;
    }
    case ObjectKind::InCoreScopeStmt:
    case ObjectKind::ClusterScopeStmt:
    case ObjectKind::HierarchyScopeStmt:
    case ObjectKind::SpmdScopeStmt:
    case ObjectKind::SplitAivScopeStmt:
    case ObjectKind::RegScopeStmt:
    case ObjectKind::GraphScopeStmt: {
      auto scope = std::static_pointer_cast<const ScopeStmt>(stmt);
      CollectDefVars(scope->body_, result);
      break;
    }
    default:
      // ReturnStmt, EvalStmt, BreakStmt, ContinueStmt — no DEFs
      break;
  }
}

}  // namespace pypto::ir::transform_utils
