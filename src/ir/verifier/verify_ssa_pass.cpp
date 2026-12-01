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
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verification_error.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

namespace ssa {
std::string ErrorTypeToString(ErrorType type) {
  switch (type) {
    case ErrorType::MULTIPLE_ASSIGNMENT:
      return "MULTIPLE_ASSIGNMENT";
    case ErrorType::NAME_SHADOWING:
      return "NAME_SHADOWING";
    case ErrorType::ITER_ARGS_RETURN_VARS_MISMATCH:
      return "ITER_ARGS_RETURN_VARS_MISMATCH";
    case ErrorType::SCOPE_VIOLATION:
      return "SCOPE_VIOLATION";
    default:
      return "UNKNOWN";
  }
}
}  // namespace ssa

namespace {
/**
 * @brief Helper visitor class for SSA verification
 *
 * Traverses the IR tree and collects SSA violations including:
 * - Multiple assignments to the same Var pointer
 * - Scope violations (variable used outside defining scope)
 * - Cardinality mismatches (iter_args vs return_vars, yield counts)
 * - Missing yield statements
 */
class SSAVerifier : public IRVisitor {
 public:
  SSAVerifier(std::vector<Diagnostic>& diagnostics, std::string func_name, FunctionPtr func)
      : diagnostics_(diagnostics), func_name_(std::move(func_name)), func_(std::move(func)) {}

  void VisitVarLike_(const VarPtr& op) override;
  void VisitStmt_(const AssignStmtPtr& op) override;
  void VisitStmt_(const SimtLaunchStmtPtr& op) override;
  void VisitStmt_(const ForStmtPtr& op) override;
  void VisitStmt_(const WhileStmtPtr& op) override;
  void VisitStmt_(const IfStmtPtr& op) override;

  /**
   * @brief Register function parameters and their type-embedded vars in the outermost scope
   *
   * This includes dynamic shape variables referenced in parameter TensorType shapes
   * (e.g., pl.Tensor[[M, N], pl.FP32] where M, N are pl.dynamic vars).
   */
  void RegisterParams(const std::vector<VarPtr>& params) {
    for (const auto& param : params) {
      if (param) {
        DefineVar(param);
        // Also register any Var references embedded in the parameter type
        // (e.g., dynamic shape variables in TensorType shapes)
        RegisterTypeVars(param->GetType());
      }
    }
  }

  /**
   * @brief Register Var references from return types (dynamic shape vars)
   */
  void RegisterReturnTypeVars(const std::vector<TypePtr>& types) {
    for (const auto& type : types) {
      RegisterTypeVars(type);
    }
  }

  [[nodiscard]] const std::vector<Diagnostic>& GetDiagnostics() const { return diagnostics_; }

 private:
  std::vector<Diagnostic>& diagnostics_;
  std::string func_name_;
  FunctionPtr func_;
  mutable std::string cached_func_str_;
  std::unordered_map<const Var*, int> var_assignment_count_;

  struct ScopeDefinition {
    const Var* var;
    std::optional<size_t> previous_level;
  };

  // A use is one indexed lookup, independent of lexical depth. Each scope
  // records only definitions it changes; exiting restores those entries once.
  // Rebinding the same Var pointer in malformed IR still restores an outer
  // definition, preserving the diagnostics of the original scope-set stack.
  std::unordered_map<const Var*, size_t> active_definition_levels_;
  std::vector<std::vector<ScopeDefinition>> scope_stack_ = {{}};

  /// Register Var references found in all shaped and tuple type metadata.
  void RegisterTypeVars(const TypePtr& type) {
    if (!type || scope_stack_.empty()) return;
    for (const auto* var : var_collectors::CollectTypeVars(type)) {
      DefineVarPointer(var);
    }
  }

  /**
   * @brief Define a variable in the current (innermost) scope
   */
  void DefineVar(const VarPtr& var) { DefineVarPointer(var.get()); }

  void DefineVarPointer(const Var* var) {
    if (!var || scope_stack_.empty()) return;
    const size_t level = scope_stack_.size() - 1;
    auto found = active_definition_levels_.find(var);
    if (found != active_definition_levels_.end() && found->second == level) return;
    const std::optional<size_t> previous_level =
        found == active_definition_levels_.end() ? std::nullopt : std::make_optional(found->second);
    scope_stack_.back().push_back({var, previous_level});
    active_definition_levels_[var] = level;
  }

  /**
   * @brief Check if a variable is visible in the current scope stack
   */
  bool IsVarInScope(const Var* var_ptr) const { return active_definition_levels_.count(var_ptr) != 0; }

  /**
   * @brief Push a new scope
   */
  void EnterScope() { scope_stack_.emplace_back(); }

  /**
   * @brief Pop the current scope
   */
  void ExitScope() {
    if (scope_stack_.size() > 1) {
      for (auto it = scope_stack_.back().rbegin(); it != scope_stack_.back().rend(); ++it) {
        if (it->previous_level.has_value()) {
          active_definition_levels_[it->var] = *it->previous_level;
        } else {
          active_definition_levels_.erase(it->var);
        }
      }
      scope_stack_.pop_back();
    }
  }

  /**
   * @brief Check if a variable has been assigned multiple times
   */
  void CheckVariableAssignment(const VarPtr& var);

  /**
   * @brief Record an error
   */
  void RecordError(ssa::ErrorType type, const std::string& message, const Span& span);

};

void SSAVerifier::VisitVarLike_(const VarPtr& op) {
  if (!op) return;
  // Check that the variable is visible in the current scope
  if (!IsVarInScope(op.get())) {
    std::ostringstream msg;
    msg << "Variable '" << op->name_hint_ << "' used outside its defining scope";
    RecordError(ssa::ErrorType::SCOPE_VIOLATION, msg.str(), op->span_);
  }
  // Call base implementation to visit type shape expressions
  IRVisitor::VisitVarLike_(op);
}

void SSAVerifier::CheckVariableAssignment(const VarPtr& var) {
  if (!var) return;

  const Var* key = var.get();
  var_assignment_count_[key]++;

  if (var_assignment_count_[key] > 1) {
    std::ostringstream msg;
    msg << "Variable '" << var->name_hint_ << "' is assigned more than once (" << var_assignment_count_[key]
        << " times), violating SSA form";
    RecordError(ssa::ErrorType::MULTIPLE_ASSIGNMENT, msg.str(), var->span_);
  }
}

void SSAVerifier::RecordError(ssa::ErrorType type, const std::string& message, const Span& span) {
  std::ostringstream full_msg;
  full_msg << message << "\n  In function '" << func_name_ << "'";
  if (func_) {
    if (cached_func_str_.empty()) {
      cached_func_str_ = PythonPrint(func_);
    }
    full_msg << ":\n" << cached_func_str_;
  }
  diagnostics_.emplace_back(DiagnosticSeverity::Error, "SSAVerify", static_cast<int>(type), full_msg.str(),
                            span);
}

void SSAVerifier::VisitStmt_(const SimtLaunchStmtPtr& op) {
  for (const auto& dim : op->block_dims_) VisitExpr(dim);
  for (const auto& arg : op->args_) VisitExpr(arg);
  for (const auto& result : op->results_) {
    CheckVariableAssignment(result);
    DefineVar(result);
    RegisterTypeVars(result->GetType());
  }
}

void SSAVerifier::VisitStmt_(const AssignStmtPtr& op) {
  if (!op || !op->var_) return;

  // Visit RHS first (uses current scope)
  if (op->value_) VisitExpr(op->value_);

  // Check for multiple assignments
  CheckVariableAssignment(op->var_);

  // Define the LHS variable in current scope
  DefineVar(op->var_);

  // Register type-embedded Var references (e.g., dynamic shape vars in TensorType)
  // as defined in the current scope. These are external/global references (like
  // pl.dynamic vars) that may not be function parameters but appear in types
  // propagated from other functions (e.g., InCore return types used in Orchestration).
  RegisterTypeVars(op->var_->GetType());
}

void SSAVerifier::VisitStmt_(const ForStmtPtr& op) {
  if (!op) return;

  // return_vars are visible after the loop, but not while evaluating the loop
  // header or body.
  for (const auto& return_var : op->return_vars_) {
    if (return_var) {
      CheckVariableAssignment(return_var);
    }
  }

  // Visit start, stop, step, and iter_args' initValue in current (outer) scope
  if (op->start_) VisitExpr(op->start_);
  if (op->stop_) VisitExpr(op->stop_);
  if (op->step_) VisitExpr(op->step_);

  for (const auto& iter_arg : op->iter_args_) {
    if (iter_arg && iter_arg->initValue_) {
      VisitExpr(iter_arg->initValue_);
    }
  }

  // Enter body scope for loop_var and iter_args
  EnterScope();

  // Define loop_var in body scope
  DefineVar(op->loop_var_);

  // Define iter_args in body scope
  for (const auto& iter_arg : op->iter_args_) {
    if (iter_arg) {
      DefineVar(iter_arg);
    }
  }

  // Visit loop body
  if (op->body_) {
    VisitControlFlowBody(op->body_);
  }

  ExitScope();

  // return_vars become visible only after the loop exits
  for (const auto& return_var : op->return_vars_) {
    DefineVar(return_var);
  }
}

void SSAVerifier::VisitStmt_(const WhileStmtPtr& op) {
  if (!op) return;

  // return_vars are visible after the loop, but not while evaluating the loop
  // header, condition, or body.
  for (const auto& return_var : op->return_vars_) {
    if (return_var) {
      CheckVariableAssignment(return_var);
    }
  }

  // Visit iter_args' initValue in current (outer) scope
  for (const auto& iter_arg : op->iter_args_) {
    if (iter_arg && iter_arg->initValue_) {
      VisitExpr(iter_arg->initValue_);
    }
  }

  // Enter body scope
  EnterScope();

  // Define iter_args in body scope
  for (const auto& iter_arg : op->iter_args_) {
    if (iter_arg) {
      DefineVar(iter_arg);
    }
  }

  // Visit condition in body scope (it references iter_args)
  if (op->condition_) {
    VisitExpr(op->condition_);
  }

  // Visit loop body
  if (op->body_) {
    VisitControlFlowBody(op->body_);
  }

  ExitScope();

  // return_vars become visible only after the loop exits
  for (const auto& return_var : op->return_vars_) {
    DefineVar(return_var);
  }
}

void SSAVerifier::VisitStmt_(const IfStmtPtr& op) {
  if (!op) return;

  // return_vars are visible after the if, but not in the condition or branches.
  for (const auto& return_var : op->return_vars_) {
    if (return_var) {
      CheckVariableAssignment(return_var);
    }
  }

  // Visit condition in current scope
  if (op->condition_) {
    VisitExpr(op->condition_);
  }

  // Visit then branch in its own scope
  EnterScope();
  if (op->then_body_) {
    VisitControlFlowBody(op->then_body_);
  }
  ExitScope();

  // Visit else branch in its own scope (if exists)
  if (op->HasElse()) {
    EnterScope();
    VisitControlFlowBody(op->else_body_);
    ExitScope();
  }

  // Verify IfStmt specific constraints

  // return_vars become visible only after the if exits
  for (const auto& return_var : op->return_vars_) {
    DefineVar(return_var);
  }
}

}  // namespace

/**
 * @brief SSA property verifier for use with PropertyVerifierRegistry
 */
class SSAPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "SSAVerify"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) {
      return;
    }

    for (const auto& [global_var, func] : program->functions_) {
      if (!func) {
        continue;
      }

      // Create verifier and run verification per function
      SSAVerifier verifier(diagnostics, func->name_, func);

      // Register function parameters (and their type-embedded vars) in the outermost scope
      verifier.RegisterParams(func->params_);

      // Register Var references from return types (dynamic shape vars)
      verifier.RegisterReturnTypeVars(func->return_types_);

      if (func->body_) {
        verifier.VisitStmt(func->body_);
      }
    }
  }
};

PropertyVerifierPtr CreateSSAPropertyVerifier() { return std::make_shared<SSAPropertyVerifierImpl>(); }

}  // namespace ir
}  // namespace pypto
