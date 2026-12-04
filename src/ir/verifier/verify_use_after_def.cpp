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
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/verifier/verification_error.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

namespace use_after_def {
std::string ErrorTypeToString(ErrorType type) {
  switch (type) {
    case ErrorType::USE_BEFORE_DEF:
      return "USE_BEFORE_DEF";
    default:
      return "UNKNOWN";
  }
}
}  // namespace use_after_def

namespace {

/**
 * @brief Visitor that checks every Var use is preceded by a definition.
 *
 * Scoping rules:
 * - Function params: in scope for entire function body
 * - AssignStmt::var_: defined after the RHS is evaluated
 * - ForStmt::loop_var_ and iter_args_: in scope only inside the loop body
 * - ForStmt::return_vars_: defined in the enclosing scope after the loop
 * - WhileStmt::iter_args_: in scope inside the loop body (including condition)
 * - WhileStmt::return_vars_: defined in the enclosing scope after the loop
 * - IfStmt::return_vars_: defined in the enclosing scope after the if
 * - Legacy IfStmt without return_vars_ ("leak" mode): definitions inside then/else branches are
 *   merged (unioned) back into the outer scope; otherwise, branch-local definitions
 *   do NOT propagate to the outer scope
 *
 * The final BufferIR boundary uses strict lexical scopes instead: every branch
 * and loop restores only its newly introduced definitions. That mode performs
 * one indexed lookup per use and adds/removes each definition once, independent
 * of lexical depth. Legacy leak-mode set unions remain unchanged for existing
 * users; their whole-set copies are never executed by the strict mode.
 */
class UseAfterDefChecker : public IRVisitor {
 public:
  UseAfterDefChecker(std::vector<Diagnostic>& diagnostics, std::string func_name, bool lexical_scopes)
      : diagnostics_(diagnostics), func_name_(std::move(func_name)), lexical_scopes_(lexical_scopes) {}

  void AddDefinition(const Var* var) {
    if (!var) return;
    const bool inserted = in_scope_.insert(var).second;
    if (inserted && lexical_scopes_) introduced_definitions_.push_back(var);
  }

 protected:
  void VisitExpr_(const WindowBufferPtr& op) override {
    // Window sizes are uses at each lexical site, even for shared windows.
    // The allocation's pointer carrier is not a lexical variable binding.
    if (lexical_scopes_) VisitExpr(op->size_);
  }

  void VisitVarLike_(const VarPtr& op) override {
    if (!op) return;
    if (!in_scope_.count(op.get())) {
      std::ostringstream msg;
      msg << "Variable '" << op->name_hint_ << "' used before definition"
          << " in function '" << func_name_ << "'";
      diagnostics_.emplace_back(DiagnosticSeverity::Error, "UseAfterDefCheck",
                                static_cast<int>(use_after_def::ErrorType::USE_BEFORE_DEF), msg.str(),
                                op->span_);
    }
    // Visit variable references in type expressions (valid_shape, stride, etc.)
    // to detect undefined vars in type metadata.  Guard against recursion:
    // vars found inside type expressions are typically scalars whose types
    // don't contain further view expressions, but the flag ensures safety.
    if (!visiting_type_) {
      visiting_type_ = true;
      var_collectors::VisitTypeExprFields(*this, op->GetType());
      visiting_type_ = false;
    }
  }

  void VisitStmt_(const SimtLaunchStmtPtr& op) override {
    for (const auto& dim : op->block_dims_) VisitExpr(dim);
    for (const auto& arg : op->args_) VisitExpr(arg);
    for (const auto& result : op->results_) AddDefinition(result.get());
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (!op) return;
    // Evaluate RHS first (use site), then define LHS.
    if (op->value_) VisitExpr(op->value_);
    AddDefinition(op->var_.get());
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    if (!op) return;

    // Bounds are evaluated in the outer scope.
    if (op->start_) VisitExpr(op->start_);
    if (op->stop_) VisitExpr(op->stop_);
    if (op->step_) VisitExpr(op->step_);

    // IterArg initial values are evaluated in the outer scope.
    for (const auto& iter_arg : op->iter_args_) {
      if (iter_arg && iter_arg->initValue_) {
        VisitExpr(iter_arg->initValue_);
      }
    }

    if (lexical_scopes_) {
      const size_t checkpoint = introduced_definitions_.size();
      AddDefinition(op->loop_var_.get());
      for (const auto& iter_arg : op->iter_args_) AddDefinition(iter_arg.get());
      if (op->body_) VisitControlFlowBody(op->body_);
      RestoreLexicalScope(checkpoint);
      for (const auto& result : op->return_vars_) AddDefinition(result.get());
      return;
    }

    auto saved_scope = in_scope_;

    // loop_var and iter_args are in scope only inside the body.
    if (op->loop_var_) in_scope_.insert(op->loop_var_.get());
    for (const auto& iter_arg : op->iter_args_) {
      if (iter_arg) in_scope_.insert(iter_arg.get());
    }

    if (op->body_) VisitControlFlowBody(op->body_);

    // Remove loop-scoped variables.
    if (op->loop_var_) in_scope_.erase(op->loop_var_.get());
    for (const auto& iter_arg : op->iter_args_) {
      if (iter_arg) in_scope_.erase(iter_arg.get());
    }

    if (!op->return_vars_.empty()) {
      // SSA mode: only return_vars are visible after the loop.
      in_scope_ = saved_scope;
      for (const auto& rv : op->return_vars_) {
        if (rv) in_scope_.insert(rv.get());
      }
    } else {
      // Leak mode: body-local definitions (excluding loop_var and iter_args)
      // are visible after the loop. loop_var and iter_args were already removed
      // above. in_scope_ now contains saved_scope + body-leaked vars.
      // UseAfterDef does not check leak validity — that is SSAVerify's job.
    }
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    if (!op) return;

    // IterArg initial values are evaluated in the outer scope.
    for (const auto& iter_arg : op->iter_args_) {
      if (iter_arg && iter_arg->initValue_) {
        VisitExpr(iter_arg->initValue_);
      }
    }

    if (lexical_scopes_) {
      const size_t checkpoint = introduced_definitions_.size();
      for (const auto& iter_arg : op->iter_args_) AddDefinition(iter_arg.get());
      if (op->condition_) VisitExpr(op->condition_);
      if (op->body_) VisitControlFlowBody(op->body_);
      RestoreLexicalScope(checkpoint);
      for (const auto& result : op->return_vars_) AddDefinition(result.get());
      return;
    }

    auto saved_scope = in_scope_;

    // iter_args are in scope for condition and body.
    for (const auto& iter_arg : op->iter_args_) {
      if (iter_arg) in_scope_.insert(iter_arg.get());
    }

    if (op->condition_) VisitExpr(op->condition_);
    if (op->body_) VisitControlFlowBody(op->body_);

    for (const auto& iter_arg : op->iter_args_) {
      if (iter_arg) in_scope_.erase(iter_arg.get());
    }

    if (!op->return_vars_.empty()) {
      // SSA mode: only return_vars are visible after the loop.
      in_scope_ = saved_scope;
      for (const auto& rv : op->return_vars_) {
        if (rv) in_scope_.insert(rv.get());
      }
    }
    // Leak mode: body-local definitions remain visible after the loop.
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    if (!op) return;

    if (op->condition_) VisitExpr(op->condition_);

    if (lexical_scopes_) {
      const size_t checkpoint = introduced_definitions_.size();
      if (op->then_body_) VisitControlFlowBody(op->then_body_);
      RestoreLexicalScope(checkpoint);
      if (op->HasElse() && op->else_body_) VisitControlFlowBody(op->else_body_);
      RestoreLexicalScope(checkpoint);
      for (const auto& result : op->return_vars_) AddDefinition(result.get());
      return;
    }

    auto saved_scope = in_scope_;

    if (op->then_body_) VisitControlFlowBody(op->then_body_);
    auto then_scope = in_scope_;

    in_scope_ = saved_scope;
    if (op->HasElse() && op->else_body_) {
      VisitControlFlowBody(op->else_body_);
    }
    auto else_scope = in_scope_;

    if (!op->return_vars_.empty()) {
      // SSA phi-node mode: only return_vars are visible after the if.
      in_scope_ = saved_scope;
      for (const auto& rv : op->return_vars_) {
        if (rv) in_scope_.insert(rv.get());
      }
    } else {
      // Leak mode: branch-local definitions are visible after the if.
      // UseAfterDef does not check leak validity — that is SSAVerify's job.
      in_scope_ = saved_scope;
      in_scope_.insert(then_scope.begin(), then_scope.end());
      in_scope_.insert(else_scope.begin(), else_scope.end());
    }
  }

 private:
  void RestoreLexicalScope(size_t checkpoint) {
    // Existing outer bindings never enter this log, so removing a local
    // redefinition cannot accidentally hide a parameter or enclosing binding.
    while (introduced_definitions_.size() > checkpoint) {
      in_scope_.erase(introduced_definitions_.back());
      introduced_definitions_.pop_back();
    }
  }

  std::unordered_set<const Var*> in_scope_;
  std::vector<const Var*> introduced_definitions_;
  std::vector<Diagnostic>& diagnostics_;
  std::string func_name_;
  bool lexical_scopes_;
  bool visiting_type_ = false;
};

class UseAfterDefPropertyVerifierImpl : public PropertyVerifier {
 public:
  explicit UseAfterDefPropertyVerifierImpl(bool lexical_scopes = false) : lexical_scopes_(lexical_scopes) {}

  [[nodiscard]] std::string GetName() const override { return "UseAfterDefCheck"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;

    for (const auto& [global_var, func] : program->functions_) {
      if (!func) continue;

      UseAfterDefChecker checker(diagnostics, func->name_, lexical_scopes_);

      // Function parameters are definitions visible throughout the body.
      for (const auto& param : func->params_) {
        if (param) checker.AddDefinition(param.get());
      }

      // Type-dynamic vars in this function's parameter and return types are
      // implicitly in scope.  E.g., Tensor[[N, M], FP32] where N, M are
      // dynamic shape vars that exist only in the function signature.
      for (const auto& param : func->params_) {
        if (param) {
          for (const auto* v : var_collectors::CollectTypeVars(param->GetType())) {
            checker.AddDefinition(v);
          }
        }
      }
      for (const auto& ret_type : func->return_types_) {
        for (const auto* v : var_collectors::CollectTypeVars(ret_type)) {
          checker.AddDefinition(v);
        }
      }

      // Function attrs are evaluated where the parameters bind: a reference to
      // a param is legal, a reference to anything else (a caller-local, as the
      // old Function-carried SPMD launch spec did) is a use with no definition
      // in this function and is reported here. This is why no separate
      // "attrs must be static" property is needed.
      for (const auto& [k, v] : func->attrs_) {
        ForEachAttrExpr(v, [&checker](const ExprPtr& e) { checker.VisitExpr(e); });
      }

      if (func->body_) checker.VisitStmt(func->body_);
    }
  }

 private:
  bool lexical_scopes_;
};

}  // namespace

PropertyVerifierPtr CreateUseAfterDefPropertyVerifier() {
  return std::make_shared<UseAfterDefPropertyVerifierImpl>();
}

PropertyVerifierPtr CreateLexicalUseAfterDefPropertyVerifier() {
  return std::make_shared<UseAfterDefPropertyVerifierImpl>(/*lexical_scopes=*/true);
}

}  // namespace ir
}  // namespace pypto
