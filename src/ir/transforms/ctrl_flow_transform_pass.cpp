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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

namespace {

// ============================================================================
// Helpers
// ============================================================================

static ExprPtr MakeConstBool(bool value, const Span& span) {
  return std::make_shared<ConstBool>(value, span);
}

static ExprPtr MakeAndExpr(const ExprPtr& left, const ExprPtr& right, const Span& span) {
  return std::make_shared<And>(left, right, DataType::BOOL, span);
}

static std::vector<StmtPtr> FlattenToVec(const StmtPtr& stmt) {
  if (auto seq = std::dynamic_pointer_cast<const SeqStmts>(stmt)) {
    return seq->stmts_;
  }
  return {stmt};
}

static std::string GetAutoNamingBase(const std::string& name) {
  auto parsed = auto_name::Parse(name);
  if (parsed.has_auto_suffix && (parsed.role.has_value() || parsed.version.has_value())) {
    return parsed.base_name;
  }
  return auto_name::GetCompatibleBaseName(name);
}

static std::string GetExprAutoNamingBase(const ExprPtr& expr) {
  if (auto var = std::dynamic_pointer_cast<const Var>(expr)) {
    return GetAutoNamingBase(var->name_hint_);
  }
  if (auto iter_arg = std::dynamic_pointer_cast<const IterArg>(expr)) {
    return GetAutoNamingBase(iter_arg->name_hint_);
  }
  return "phi";
}

/// Simple mutator that substitutes one Var (or IterArg) for another by unique_id.
class VarSubstituter : public IRMutator {
 public:
  VarSubstituter(uint64_t old_id, ExprPtr replacement)
      : old_id_(old_id), replacement_(std::move(replacement)) {}

  ExprPtr VisitExpr_(const VarPtr& op) override { return MaybeReplace(op); }
  ExprPtr VisitExpr_(const IterArgPtr& op) override { return MaybeReplace(op); }

 private:
  uint64_t old_id_;
  ExprPtr replacement_;

  template <typename T>
  ExprPtr MaybeReplace(const T& op) {
    return op->UniqueId() == old_id_ ? replacement_ : static_cast<ExprPtr>(op);
  }
};

// ============================================================================
// Scanner: detect break/continue without entering nested loops
// ============================================================================

struct ScanResult {
  bool has_break = false;
  bool has_continue = false;
};

class BreakContinueScanner : public IRVisitor {
 public:
  ScanResult Scan(const StmtPtr& stmt) {
    result_ = {};
    VisitStmt(stmt);
    return result_;
  }

 protected:
  void VisitStmt_(const BreakStmtPtr& /*op*/) override { result_.has_break = true; }
  void VisitStmt_(const ContinueStmtPtr& /*op*/) override { result_.has_continue = true; }
  void VisitLoopStmt_(const LoopStmtPtr& /*op*/) override {}

 private:
  ScanResult result_;
};

// ============================================================================
// Backward Resolution: compute yield values at escape point
// ============================================================================

/// Collect variables assigned by statements in a scope.
static void CollectAssignedVars(const std::vector<StmtPtr>& stmts,
                                std::unordered_set<uint64_t>& available_vars) {
  for (const auto& stmt : stmts) {
    auto flat = FlattenToVec(stmt);
    for (const auto& s : flat) {
      if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(s)) {
        available_vars.insert(assign->var_->UniqueId());
      }
    }
  }
}

/// Given the original yield values and the statements that precede the escape
/// point, compute what values to yield. For each yield value, if the variable
/// is defined before the escape point, use it; otherwise use the iter_arg.
static std::vector<ExprPtr> ResolveYieldAtEscape(const std::vector<ExprPtr>& original_yield_values,
                                                 const std::vector<StmtPtr>& pre_escape_stmts,
                                                 const std::vector<IterArgPtr>& iter_args) {
  std::unordered_set<uint64_t> available_vars;
  CollectAssignedVars(pre_escape_stmts, available_vars);

  for (const auto& ia : iter_args) {
    available_vars.insert(ia->UniqueId());
  }

  std::vector<ExprPtr> resolved;
  resolved.reserve(original_yield_values.size());

  for (size_t j = 0; j < original_yield_values.size(); ++j) {
    const auto& val = original_yield_values[j];
    auto var = std::dynamic_pointer_cast<const Var>(val);
    if (!var) {
      resolved.push_back(val);
      continue;
    }

    if (available_vars.count(var->UniqueId())) {
      resolved.push_back(val);
      continue;
    }

    if (j < iter_args.size()) {
      resolved.push_back(iter_args[j]);
    } else {
      resolved.push_back(val);
    }
  }

  return resolved;
}

// ============================================================================
// Body processing with phi-node approach
// ============================================================================

struct BodyResult {
  std::vector<StmtPtr> stmts;
  std::vector<ExprPtr> yield_values;

  ControlFlowBodyPtr ToBody(const Span& span) && {
    return std::make_shared<ControlFlowBody>(std::move(stmts), std::move(yield_values), span);
  }
};

struct SplitAt {
  std::vector<StmtPtr> pre;
  std::vector<StmtPtr> post;

  SplitAt(const std::vector<StmtPtr>& stmts, size_t i)
      : pre(stmts.begin(), stmts.begin() + static_cast<ptrdiff_t>(i)),
        post(stmts.begin() + static_cast<ptrdiff_t>(i) + 1, stmts.end()) {}
};

/// Check if a branch ends directly with the given target kind (break or continue).
static bool BranchEndsWith(const ControlFlowBodyPtr& branch, ObjectKind target) {
  const auto& flat = branch->stmts_->stmts_;
  return !flat.empty() && flat.back()->GetKind() == target;
}

/// Statements preceding the trailing break/continue of an escaping branch.
/// They must run before the escape and cannot be dropped.
static std::vector<StmtPtr> BranchPrefixStmts(const ControlFlowBodyPtr& branch) {
  const auto& flat = branch->stmts_->stmts_;
  if (flat.empty()) {
    return {};
  }
  return std::vector<StmtPtr>(flat.begin(), flat.end() - 1);
}

static std::vector<VarPtr> CreatePhiVars(const std::vector<ExprPtr>& values, int& counter, const Span& span) {
  std::vector<VarPtr> phis;
  phis.reserve(values.size());
  for (const auto& val : values) {
    auto type = val->GetType();
    auto name = auto_name::BuildName(GetExprAutoNamingBase(val), "", "phi", counter++);
    phis.push_back(std::make_shared<Var>(name, type, span));
  }
  return phis;
}

static std::vector<ExprPtr> VarsToExprs(const std::vector<VarPtr>& vars) {
  std::vector<ExprPtr> exprs;
  exprs.reserve(vars.size());
  for (const auto& v : vars) {
    exprs.push_back(v);
  }
  return exprs;
}

/// Collect the statements from the "normal" (non-escape) branch of an IfStmt,
/// followed by the statements after the IfStmt.
static std::vector<StmtPtr> CollectNormalPath(const std::shared_ptr<const IfStmt>& if_stmt,
                                              bool escape_in_then, const std::vector<StmtPtr>& post) {
  std::vector<StmtPtr> normal_stmts;
  if (escape_in_then) {
    if (if_stmt->HasElse()) {
      auto flat = if_stmt->else_body_->stmts_->stmts_;
      normal_stmts.insert(normal_stmts.end(), flat.begin(), flat.end());
    }
  } else {
    auto flat = if_stmt->then_body_->stmts_->stmts_;
    normal_stmts.insert(normal_stmts.end(), flat.begin(), flat.end());
  }
  normal_stmts.insert(normal_stmts.end(), post.begin(), post.end());
  return normal_stmts;
}

/// Build an IfStmt that routes the escape branch to its pre-lowered result,
/// and the normal branch to yield normal_result values.
static BodyResult BuildEscapeIfStmt(const std::shared_ptr<const IfStmt>& if_stmt, bool escape_in_then,
                                    const std::vector<StmtPtr>& pre, BodyResult escape_result,
                                    BodyResult normal_result, int& name_counter, const Span& span) {
  auto phi_vars = CreatePhiVars(escape_result.yield_values, name_counter, span);
  auto phi_exprs = VarsToExprs(phi_vars);

  auto escape_body = std::move(escape_result).ToBody(if_stmt->span_);
  auto normal_body = std::move(normal_result).ToBody(if_stmt->span_);
  auto then_body = escape_in_then ? escape_body : normal_body;
  auto else_body = escape_in_then ? normal_body : escape_body;

  auto new_if = std::make_shared<IfStmt>(if_stmt->condition_, then_body, else_body, phi_vars, if_stmt->span_);

  std::vector<StmtPtr> result(pre.begin(), pre.end());
  result.push_back(new_if);
  return BodyResult{std::move(result), std::move(phi_exprs)};
}

// ============================================================================
// ProcessBodyForContinue
// ============================================================================

static BodyResult ProcessBodyForContinue(const std::vector<StmtPtr>& stmts,
                                         const std::vector<IterArgPtr>& iter_args,
                                         const std::vector<ExprPtr>& original_yield_values, int& name_counter,
                                         const Span& span) {
  BreakContinueScanner scanner;

  for (size_t i = 0; i < stmts.size(); ++i) {
    const auto& stmt = stmts[i];

    // Case 1: bare ContinueStmt
    if (std::dynamic_pointer_cast<const ContinueStmt>(stmt)) {
      std::vector<StmtPtr> pre(stmts.begin(), stmts.begin() + static_cast<ptrdiff_t>(i));
      auto continue_values = ResolveYieldAtEscape(original_yield_values, pre, iter_args);
      return BodyResult{std::move(pre), std::move(continue_values)};
    }

    // Case 2: IfStmt containing continue
    auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt);
    if (!if_stmt) continue;

    auto then_scan = scanner.Scan(if_stmt->then_body_->stmts_);
    bool else_has_continue = false;
    if (if_stmt->HasElse()) {
      else_has_continue = scanner.Scan(if_stmt->else_body_->stmts_).has_continue;
    }

    if (!then_scan.has_continue && !else_has_continue) continue;

    bool then_ends = BranchEndsWith(if_stmt->then_body_, ObjectKind::ContinueStmt);
    bool else_ends = if_stmt->HasElse() && BranchEndsWith(if_stmt->else_body_, ObjectKind::ContinueStmt);

    SplitAt split(stmts, i);

    // CASE A: continue at end of a branch → use CollectNormalPath
    if (then_ends || else_ends) {
      bool escape_in_then = then_ends;
      auto escape_prefix_stmts =
          BranchPrefixStmts(escape_in_then ? if_stmt->then_body_ : if_stmt->else_body_);
      std::vector<StmtPtr> escape_scope(split.pre.begin(), split.pre.end());
      escape_scope.insert(escape_scope.end(), escape_prefix_stmts.begin(), escape_prefix_stmts.end());
      auto continue_values = ResolveYieldAtEscape(original_yield_values, escape_scope, iter_args);
      // Lower nested continues inside the escape prefix before emitting it.
      auto escape_result =
          ProcessBodyForContinue(escape_prefix_stmts, iter_args, continue_values, name_counter, span);
      auto normal_stmts = CollectNormalPath(if_stmt, escape_in_then, split.post);
      // Resolve yield values considering the full normal-path scope (split.pre +
      // normal_stmts). Variables defined in split.post (now part of normal_stmts)
      // are kept; variables not available at this scope fall back to iter_args.
      // This avoids the old bug where premature resolution at split.pre discarded
      // vars from split.post, producing dead code.
      std::vector<StmtPtr> normal_scope(split.pre.begin(), split.pre.end());
      normal_scope.insert(normal_scope.end(), normal_stmts.begin(), normal_stmts.end());
      auto normal_yield_values = ResolveYieldAtEscape(original_yield_values, normal_scope, iter_args);
      auto normal_result =
          ProcessBodyForContinue(normal_stmts, iter_args, normal_yield_values, name_counter, span);

      if (original_yield_values.empty()) {
        auto escape_body = std::move(escape_result).ToBody(if_stmt->span_);
        auto filled_body = std::move(normal_result).ToBody(if_stmt->span_);
        ControlFlowBodyPtr then_body = escape_in_then ? escape_body : filled_body;
        ControlFlowBodyPtr else_body = escape_in_then ? filled_body : escape_body;
        auto new_if = std::make_shared<IfStmt>(if_stmt->condition_, then_body, else_body,
                                               std::vector<VarPtr>{}, if_stmt->span_);
        split.pre.push_back(new_if);
        return BodyResult{std::move(split.pre), {}};
      }

      return BuildEscapeIfStmt(if_stmt, escape_in_then, split.pre, std::move(escape_result),
                               std::move(normal_result), name_counter, span);
    }

    // CASE B: continue nested inside a branch (not at end)
    {
      auto process_branch = [&](const ControlFlowBodyPtr& branch, bool has_target) -> BodyResult {
        auto& vals = branch->yield_values_.empty() ? original_yield_values : branch->yield_values_;
        if (!has_target) {
          // No continue in this branch: yield values must only reference vars
          // available at the escape point (split.pre), not vars defined in
          // split.post (which come after the IfStmt).
          auto resolved = ResolveYieldAtEscape(vals, split.pre, iter_args);
          return {branch->stmts_->stmts_, std::move(resolved)};
        }
        return ProcessBodyForContinue(branch->stmts_->stmts_, iter_args, vals, name_counter, span);
      };

      auto then_result = process_branch(if_stmt->then_body_, then_scan.has_continue);

      BodyResult else_result;
      if (if_stmt->HasElse()) {
        else_result = process_branch(if_stmt->else_body_, else_has_continue);
      } else {
        auto resolved = ResolveYieldAtEscape(original_yield_values, split.pre, iter_args);
        else_result = {{}, std::move(resolved)};
      }

      // Rebuild IfStmt with phi nodes
      if (!then_result.yield_values.empty() || !else_result.yield_values.empty()) {
        auto& ref_values =
            then_result.yield_values.empty() ? else_result.yield_values : then_result.yield_values;
        auto phi_vars = CreatePhiVars(ref_values, name_counter, span);
        auto phi_exprs = VarsToExprs(phi_vars);

        auto new_then = std::move(then_result).ToBody(span);

        auto new_else = std::move(else_result).ToBody(span);

        auto new_if =
            std::make_shared<IfStmt>(if_stmt->condition_, new_then, new_else, phi_vars, if_stmt->span_);
        split.pre.push_back(new_if);

        if (!split.post.empty()) {
          auto post_result = ProcessBodyForContinue(split.post, iter_args, phi_exprs, name_counter, span);
          split.pre.insert(split.pre.end(), post_result.stmts.begin(), post_result.stmts.end());
          return BodyResult{std::move(split.pre), std::move(post_result.yield_values)};
        }
        return BodyResult{std::move(split.pre), std::move(phi_exprs)};
      }

      // No yield values — just restructure
      auto new_then = std::move(then_result).ToBody(span);
      auto new_else = std::move(else_result).ToBody(span);
      auto new_if = std::make_shared<IfStmt>(if_stmt->condition_, new_then, new_else, std::vector<VarPtr>{},
                                             if_stmt->span_);
      split.pre.push_back(new_if);
      if (!split.post.empty()) {
        auto post_result =
            ProcessBodyForContinue(split.post, iter_args, original_yield_values, name_counter, span);
        split.pre.insert(split.pre.end(), post_result.stmts.begin(), post_result.stmts.end());
        return BodyResult{std::move(split.pre), std::move(post_result.yield_values)};
      }
      return BodyResult{std::move(split.pre), original_yield_values};
    }
  }

  return BodyResult{std::vector<StmtPtr>(stmts.begin(), stmts.end()), original_yield_values};
}

// ============================================================================
// ProcessBodyForBreak
// ============================================================================

static BodyResult ProcessBodyForBreak(const std::vector<StmtPtr>& stmts, const VarPtr& break_var,
                                      const std::vector<IterArgPtr>& iter_args,
                                      const std::vector<ExprPtr>& original_yield_values, int& name_counter,
                                      const Span& span) {
  BreakContinueScanner scanner;

  // Helper: build the break escape values (current iter_arg values at break point)
  auto build_break_values = [&](const std::vector<StmtPtr>& pre_stmts) -> std::vector<ExprPtr> {
    auto resolved = ResolveYieldAtEscape(original_yield_values, pre_stmts, iter_args);
    // For break: non-Var expressions (e.g. i+1) are "next-iteration" computations
    // that should not execute at break. Fall back to current iter_arg value.
    for (size_t j = 0; j < resolved.size() && j < iter_args.size(); ++j) {
      if (!std::dynamic_pointer_cast<const Var>(resolved[j])) {
        resolved[j] = iter_args[j];
      }
    }
    return resolved;
  };

  // Helper: build break escape prefix stmts (AssignStmt setting break flag)
  auto break_prefix = [&]() -> std::vector<StmtPtr> {
    return {std::make_shared<AssignStmt>(break_var, MakeConstBool(true, span), span)};
  };

  for (size_t i = 0; i < stmts.size(); ++i) {
    const auto& stmt = stmts[i];

    // Case 1: bare BreakStmt
    if (std::dynamic_pointer_cast<const BreakStmt>(stmt)) {
      std::vector<StmtPtr> pre(stmts.begin(), stmts.begin() + static_cast<ptrdiff_t>(i));
      pre.push_back(std::make_shared<AssignStmt>(break_var, MakeConstBool(true, span), span));
      auto break_values = build_break_values(pre);
      return BodyResult{std::move(pre), std::move(break_values)};
    }

    // Case 2: IfStmt containing break
    auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt);
    if (!if_stmt) continue;

    auto then_scan = scanner.Scan(if_stmt->then_body_->stmts_);
    bool else_has_break = false;
    if (if_stmt->HasElse()) {
      else_has_break = scanner.Scan(if_stmt->else_body_->stmts_).has_break;
    }

    if (!then_scan.has_break && !else_has_break) continue;

    bool then_ends = BranchEndsWith(if_stmt->then_body_, ObjectKind::BreakStmt);
    bool else_ends = if_stmt->HasElse() && BranchEndsWith(if_stmt->else_body_, ObjectKind::BreakStmt);

    // CASE A: break at end of a branch → use CollectNormalPath
    if (then_ends || else_ends) {
      bool escape_in_then = then_ends;
      SplitAt split(stmts, i);

      auto escape_prefix_stmts =
          BranchPrefixStmts(escape_in_then ? if_stmt->then_body_ : if_stmt->else_body_);
      std::vector<StmtPtr> escape_scope(split.pre.begin(), split.pre.end());
      escape_scope.insert(escape_scope.end(), escape_prefix_stmts.begin(), escape_prefix_stmts.end());
      auto break_values = build_break_values(escape_scope);
      // Lower nested breaks inside the escape prefix before emitting it.
      auto escape_result =
          ProcessBodyForBreak(escape_prefix_stmts, break_var, iter_args, break_values, name_counter, span);
      auto normal_stmts = CollectNormalPath(if_stmt, escape_in_then, split.post);
      // Resolve yield values considering the full normal-path scope so that
      // variables defined in split.post (now part of normal_stmts) are kept.
      std::vector<StmtPtr> normal_scope(split.pre.begin(), split.pre.end());
      normal_scope.insert(normal_scope.end(), normal_stmts.begin(), normal_stmts.end());
      auto normal_yield_values = ResolveYieldAtEscape(original_yield_values, normal_scope, iter_args);
      auto normal_result =
          ProcessBodyForBreak(normal_stmts, break_var, iter_args, normal_yield_values, name_counter, span);

      auto prefix = break_prefix();
      escape_result.stmts.insert(escape_result.stmts.end(), prefix.begin(), prefix.end());
      return BuildEscapeIfStmt(if_stmt, escape_in_then, split.pre, std::move(escape_result),
                               std::move(normal_result), name_counter, span);
    }

    // CASE B: break nested inside a branch (not at end)
    {
      SplitAt split(stmts, i);

      auto process_branch = [&](const ControlFlowBodyPtr& branch, bool has_target) -> BodyResult {
        auto& vals = branch->yield_values_.empty() ? original_yield_values : branch->yield_values_;
        if (!has_target) {
          auto resolved = ResolveYieldAtEscape(vals, split.pre, iter_args);
          return {branch->stmts_->stmts_, std::move(resolved)};
        }
        return ProcessBodyForBreak(branch->stmts_->stmts_, break_var, iter_args, vals, name_counter, span);
      };

      auto then_result = process_branch(if_stmt->then_body_, then_scan.has_break);

      BodyResult else_result;
      if (if_stmt->HasElse()) {
        else_result = process_branch(if_stmt->else_body_, else_has_break);
      } else {
        auto resolved = ResolveYieldAtEscape(original_yield_values, split.pre, iter_args);
        else_result = {{}, std::move(resolved)};
      }

      // Rebuild IfStmt with phi nodes
      auto& ref_values =
          then_result.yield_values.empty() ? else_result.yield_values : then_result.yield_values;
      auto phi_vars = CreatePhiVars(ref_values, name_counter, span);
      auto phi_exprs = VarsToExprs(phi_vars);

      auto new_then = std::move(then_result).ToBody(span);

      auto new_else = std::move(else_result).ToBody(span);

      auto new_if =
          std::make_shared<IfStmt>(if_stmt->condition_, new_then, new_else, phi_vars, if_stmt->span_);

      split.pre.push_back(new_if);

      // Guard remaining stmts with if (!__break)
      if (!split.post.empty()) {
        auto post_result =
            ProcessBodyForBreak(split.post, break_var, iter_args, phi_exprs, name_counter, span);
        auto guarded_body = std::move(post_result).ToBody(span);

        auto guard_else = std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{}, phi_exprs, span);

        auto guard_phi_vars = CreatePhiVars(phi_exprs, name_counter, span);
        auto guard_phi_exprs = VarsToExprs(guard_phi_vars);

        auto guard_if = std::make_shared<IfStmt>(MakeNot(break_var, span), guarded_body, guard_else,
                                                 guard_phi_vars, span);
        split.pre.push_back(guard_if);
        return BodyResult{std::move(split.pre), std::move(guard_phi_exprs)};
      }

      return BodyResult{std::move(split.pre), std::move(phi_exprs)};
    }
  }

  return BodyResult{std::vector<StmtPtr>(stmts.begin(), stmts.end()), original_yield_values};
}

// ============================================================================
// Main Mutator
// ============================================================================

class CtrlFlowTransformMutator : public IRMutator {
 public:
  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    auto new_body = VisitControlFlowBody(op->body_);
    auto for_stmt = As<ForStmt>(op);

    // Only lower breaks and continues in sequential for loops and while loops.
    if (!for_stmt || for_stmt->kind_ == ForKind::Sequential) {
      auto scan = BreakContinueScanner{}.Scan(new_body->stmts_);
      if (scan.has_break || scan.has_continue) {
        if (for_stmt) {
          return scan.has_break ? LowerForWithBreak(for_stmt, new_body, scan.has_continue)
                                : LowerForWithContinue(for_stmt, new_body);
        }
        auto while_stmt = As<WhileStmt>(op);
        return scan.has_break ? LowerWhileWithBreak(while_stmt, new_body, scan.has_continue)
                              : LowerWhileWithContinue(while_stmt, new_body);
      }
    }
    return new_body == op->body_ ? op : op->WithBody(std::move(new_body));
  }

 private:
  int name_counter_ = 0;

  std::string FreshInternalName(const std::string& base_name, const std::string& role) {
    return auto_name::BuildName(base_name, "", role, name_counter_++);
  }

  BodyResult ProcessBodyForBreakAndContinue(const ControlFlowBodyPtr& body,
                                            const std::vector<IterArgPtr>& iter_args, const VarPtr& break_var,
                                            bool also_has_continue, const Span& span) {
    if (also_has_continue) {
      auto continue_result =
          ProcessBodyForContinue(body->stmts_->stmts_, iter_args, body->yield_values_, name_counter_, span);
      return ProcessBodyForBreak(continue_result.stmts, break_var, iter_args, continue_result.yield_values,
                                 name_counter_, span);
    }
    return ProcessBodyForBreak(body->stmts_->stmts_, break_var, iter_args, body->yield_values_, name_counter_,
                               span);
  }

  // --------------------------------------------------------------------------
  // ForStmt with only continue
  // --------------------------------------------------------------------------
  StmtPtr LowerForWithContinue(const ForStmtPtr& op, const ControlFlowBodyPtr& body) {
    auto result = ProcessBodyForContinue(body->stmts_->stmts_, op->iter_args_, body->yield_values_,
                                         name_counter_, op->span_);
    auto final_body = std::move(result).ToBody(op->span_);

    auto new_for = MutableCopy(op);
    new_for->body_ = final_body;
    return new_for;
  }

  // --------------------------------------------------------------------------
  // ForStmt with break (and possibly continue)
  // --------------------------------------------------------------------------
  StmtPtr LowerForWithBreak(const ForStmtPtr& op, const ControlFlowBodyPtr& body, bool also_has_continue) {
    Span span = op->span_;

    auto bool_type = std::make_shared<ScalarType>(DataType::BOOL);
    auto break_var = std::make_shared<Var>(FreshInternalName("break", "tmp"), bool_type, span);

    auto loop_var_type = op->loop_var_->GetType();
    auto loop_var = std::make_shared<Var>(
        FreshInternalName(GetAutoNamingBase(op->loop_var_->name_hint_), "idx"), loop_var_type, span);

    VarSubstituter sub(op->loop_var_->UniqueId(), loop_var);
    auto substituted_body = sub.VisitControlFlowBody(body);

    // Choose comparison based on step sign: Lt for positive step, Gt for negative step.
    // Non-const steps (rare in practice) default to Lt (positive direction).
    auto const_step = std::dynamic_pointer_cast<const ConstInt>(op->step_);
    ExprPtr loop_bound_cond = (const_step && const_step->value_ < 0) ? MakeGt(loop_var, op->stop_, span)
                                                                     : MakeLt(loop_var, op->stop_, span);
    ExprPtr while_cond = MakeAndExpr(loop_bound_cond, MakeNot(break_var, span), span);

    auto processed =
        ProcessBodyForBreakAndContinue(substituted_body, op->iter_args_, break_var, also_has_continue, span);

    // Preserve the
    // pre-increment values regardless of whether yielded expressions reference
    // the loop counter (e.g. `pl.yield_(acc + i)` where `i` is the loop var),
    // we materialize any non-Var yielded expression into a temp BEFORE the
    // increment, then yield the temp. Already-bound Var/IterArg references
    // need no materialization — their value is fixed at the binding site.
    std::vector<ExprPtr> trailing_yield_values;
    if (!processed.yield_values.empty()) {
      trailing_yield_values.reserve(processed.yield_values.size());
      for (auto& yield_value : processed.yield_values) {
        // AsVarLike (not As<Var>) so IterArg — a Var subclass — also
        // short-circuits: its value is fixed at the binding site.
        if (AsVarLike(yield_value)) {
          trailing_yield_values.push_back(yield_value);
          continue;
        }
        auto yield_tmp =
            std::make_shared<Var>(FreshInternalName("yield", "tmp"), yield_value->GetType(), span);
        processed.stmts.push_back(std::make_shared<AssignStmt>(yield_tmp, yield_value, span));
        trailing_yield_values.push_back(yield_tmp);
      }
    }

    auto iter_adv = std::make_shared<AssignStmt>(loop_var, MakeAdd(loop_var, op->step_, span), span);
    auto guarded_adv = std::make_shared<IfStmt>(
        MakeNot(break_var, span),
        std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{iter_adv}, std::vector<ExprPtr>{}, span),
        std::make_shared<ControlFlowBody>(span), std::vector<VarPtr>{}, span);
    processed.stmts.push_back(guarded_adv);

    auto final_body =
        std::make_shared<ControlFlowBody>(std::move(processed.stmts), std::move(trailing_yield_values), span);

    std::vector<StmtPtr> init_stmts;
    init_stmts.push_back(std::make_shared<AssignStmt>(loop_var, op->start_, span));
    init_stmts.push_back(std::make_shared<AssignStmt>(break_var, MakeConstBool(false, span), span));
    init_stmts.push_back(
        std::make_shared<WhileStmt>(while_cond, op->iter_args_, final_body, op->return_vars_, span));

    return std::make_shared<SeqStmts>(init_stmts, span);
  }

  // --------------------------------------------------------------------------
  // WhileStmt with only continue
  // --------------------------------------------------------------------------
  StmtPtr LowerWhileWithContinue(const WhileStmtPtr& op, const ControlFlowBodyPtr& body) {
    auto result = ProcessBodyForContinue(body->stmts_->stmts_, op->iter_args_, body->yield_values_,
                                         name_counter_, op->span_);
    auto final_body = std::move(result).ToBody(op->span_);

    auto new_while = MutableCopy(op);
    new_while->body_ = final_body;
    return new_while;
  }

  // --------------------------------------------------------------------------
  // WhileStmt with break (and possibly continue)
  // --------------------------------------------------------------------------
  StmtPtr LowerWhileWithBreak(const WhileStmtPtr& op, const ControlFlowBodyPtr& body,
                              bool also_has_continue) {
    Span span = op->span_;

    auto bool_type = std::make_shared<ScalarType>(DataType::BOOL);
    auto break_var = std::make_shared<Var>(FreshInternalName("break", "tmp"), bool_type, span);

    auto active_body = body;
    ExprPtr new_condition = MakeNot(break_var, span);
    if (transform_utils::ExprContainsCallLike(op->condition_)) {
      // A break must leave before the next condition call (e.g. a GM read at
      // an index which has just reached its upper bound). An eager And cannot
      // express this. Test the original condition only after entering.
      auto exit = std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{std::make_shared<BreakStmt>(span)},
                                                    std::vector<ExprPtr>{}, span);
      active_body = body->PrependStmt(std::make_shared<IfStmt>(MakeNot(op->condition_, span), exit,
                                                               std::make_shared<ControlFlowBody>(span),
                                                               std::vector<VarPtr>{}, span));
    } else {
      new_condition = MakeAndExpr(op->condition_, new_condition, span);
    }

    auto processed =
        ProcessBodyForBreakAndContinue(active_body, op->iter_args_, break_var, also_has_continue, span);
    auto final_body = std::move(processed).ToBody(span);

    std::vector<StmtPtr> init_stmts;
    init_stmts.push_back(std::make_shared<AssignStmt>(break_var, MakeConstBool(false, span), span));
    init_stmts.push_back(
        std::make_shared<WhileStmt>(new_condition, op->iter_args_, final_body, op->return_vars_, span));
    return std::make_shared<SeqStmts>(init_stmts, span);
  }
};

// ============================================================================
// Pass entry point
// ============================================================================

FunctionPtr TransformCtrlFlow(const FunctionPtr& func) {
  INTERNAL_CHECK(func) << "CtrlFlowTransform cannot run on null function";

  if (!IsInCoreType(func->func_type_)) {
    return func;
  }

  CtrlFlowTransformMutator mutator;
  auto new_body = mutator.VisitStmt(func->body_);

  if (new_body.get() == func->body_.get()) {
    return func;
  }

  auto result = MutableCopy(func);
  result->body_ = new_body;
  return result;
}

}  // namespace

namespace pass {
Pass CtrlFlowTransform() {
  return CreateFunctionPass(TransformCtrlFlow, "CtrlFlowTransform", kCtrlFlowTransformProperties);
}
}  // namespace pass

}  // namespace ir
}  // namespace pypto
