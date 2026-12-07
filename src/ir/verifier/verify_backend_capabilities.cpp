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
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/error.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/verifier/backend_capabilities.h"
#include "pypto/ir/verifier/property_verifier_registry.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto::ir {
namespace {

class CapabilityVisitor : public IRVisitor {
 public:
  CapabilityVisitor(const Program& program, const backend::Backend& target,
                    std::vector<Diagnostic>& diagnostics, bool check_atomic_dtype)
      : program_(program),
        target_(target),
        diagnostics_(diagnostics),
        check_atomic_dtype_(check_atomic_dtype) {}

  void Run() {
    // Inline bodies inherit the context of each call. Start at functions with a
    // fixed execution context, then check unreachable helpers as host code.
    for (const auto& [_, func] : program_.functions_) {
      if (func->func_type_ != FunctionType::Inline) {
        VisitInContext(func, IsDeviceFunctionType(func->func_type_), func->func_type_ == FunctionType::VF);
      }
    }
    for (const auto& [_, func] : program_.functions_) {
      if (func->func_type_ == FunctionType::Inline && !visited_contexts_.count(func.get())) {
        VisitInContext(func, false, false);
      }
    }
  }

  void VisitExpr(const ExprPtr& expr) override {
    // Var and IterArg share a type check in VisitVarLike_. All other
    // expressions, including inline casts and literals, have their own type.
    if (expr && !AsVarLike(expr)) Check(target_.CheckTypeSupport(expr->GetType(), device_), *expr);
    IRVisitor::VisitExpr(expr);
  }

  void VisitStmt(const StmtPtr& stmt) override {
    Check(target_.CheckStmtSupport(stmt, in_reg_scope_), *stmt);
    const bool outer_device = device_;
    const bool outer_reg_scope = in_reg_scope_;
    device_ = device_ || As<InCoreScopeStmt>(stmt);
    in_reg_scope_ = in_reg_scope_ || As<RegScopeStmt>(stmt);
    IRVisitor::VisitStmt(stmt);
    device_ = outer_device;
    in_reg_scope_ = outer_reg_scope;
  }

  void VisitVarLike_(const VarPtr& var) override {
    // A variable can be referenced many times, and cross a device boundary.
    auto& seen = device_ ? device_vars_ : host_vars_;
    if (seen.insert(var.get()).second) {
      Check(target_.CheckTypeSupport(var->GetType(), device_), *var);
      IRVisitor::VisitVarLike_(var);
    }
  }

  void VisitExpr_(const CallPtr& call) override {
    CheckCall(call, *call);
    IRVisitor::VisitExpr_(call);
  }

  void VisitExpr_(const SubmitPtr& submit) override {
    CheckCall(SubmitToCallView(submit), *submit);
    IRVisitor::VisitExpr_(submit);
  }

 private:
  void VisitInContext(const FunctionPtr& func, bool device, bool in_reg_scope) {
    const unsigned context_bit = 1u << ((device ? 1u : 0u) | (in_reg_scope ? 2u : 0u));
    auto& seen = visited_contexts_[func.get()];
    if ((seen & context_bit) != 0) return;
    seen |= context_bit;
    const bool outer_device = device_;
    const bool outer_reg_scope = in_reg_scope_;
    device_ = device;
    in_reg_scope_ = in_reg_scope;
    Check(target_.CheckFunctionSupport(func), *func);
    for (const auto& type : func->return_types_) {
      Check(target_.CheckTypeSupport(type, device_), *func);
    }
    IRVisitor::VisitFunction(func);
    device_ = outer_device;
    in_reg_scope_ = outer_reg_scope;
  }

  void Check(const backend::OpSupportResult& result, const IRNode& site) {
    // A shared inline body can fail the same check in both caller contexts.
    // Key by the original node so distinct occurrences keep their diagnostics,
    // even when they have identical (or unknown) source spans.
    if (result.status != backend::OpSupportStatus::Unsupported ||
        !reported_[&site].insert(result.reason).second) {
      return;
    }
    diagnostics_.emplace_back(
        DiagnosticSeverity::Error, "BackendCapabilitiesValid", 1,
        "Backend '" + target_.GetTypeName() + "' (" + target_.GetTargetName() + "): " + result.reason,
        site.span_);
  }

  void CheckCall(const CallPtr& call, const Expr& site) {
    if (auto callee = As<GlobalVar>(call->op_)) {
      auto func = program_.GetFunction(callee->name_);
      if (func && func->func_type_ == FunctionType::Inline) VisitInContext(func, device_, in_reg_scope_);
      return;
    }
    const auto result = target_.CheckOpSupport(call);
    // AtomicAddDtypeValid owns these errors in structural verification.
    // Explicit backend queries include them alongside all other failures.
    if (check_atomic_dtype_ || result.issue != backend::OpSupportIssue::AtomicAddDtype) {
      Check(result, site);
    }
  }

  const Program& program_;
  const backend::Backend& target_;
  std::vector<Diagnostic>& diagnostics_;
  bool check_atomic_dtype_;
  std::unordered_map<const Function*, unsigned> visited_contexts_;
  std::unordered_map<const IRNode*, std::unordered_set<std::string>> reported_;
  bool device_ = false;
  bool in_reg_scope_ = false;
  std::unordered_set<const Var*> host_vars_, device_vars_;
};

const backend::Backend* ResolveTargetBackend(const backend::Backend* explicit_target) {
  if (explicit_target != nullptr) return explicit_target;
  const auto* ctx = PassContext::Current();
  return ctx ? ctx->TryGetBackend()
             : (backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr);
}

class CapabilityVerifier : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "BackendCapabilitiesValid"; }
  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    const auto* target = ResolveTargetBackend(nullptr);
    if (target && program) {
      CapabilityVisitor(*program, *target, diagnostics, /*check_atomic_dtype=*/false).Run();
    }
  }
};
}  // namespace

std::vector<Diagnostic> VerifyBackendCapabilities(const ProgramPtr& program, const backend::Backend& target) {
  std::vector<Diagnostic> diagnostics;
  if (program) CapabilityVisitor(*program, target, diagnostics, /*check_atomic_dtype=*/true).Run();
  return diagnostics;
}

PropertyVerifierPtr CreateBackendCapabilitiesValidPropertyVerifier() {
  return std::make_shared<CapabilityVerifier>();
}

Pass CreateVerifyBackendCapabilitiesPass(const backend::Backend* target) {
  return pass::CreateProgramPass(
      [target](const ProgramPtr& program) -> ProgramPtr {
        const auto* selected = ResolveTargetBackend(target);
        if (!selected || !program) {
          return program;
        }
        std::vector<Diagnostic> diagnostics;
        CapabilityVisitor(*program, *selected, diagnostics, /*check_atomic_dtype=*/false).Run();
        const bool has_errors = std::any_of(diagnostics.begin(), diagnostics.end(), [](const Diagnostic& d) {
          return d.severity == DiagnosticSeverity::Error;
        });
        if (has_errors) {
          std::string report = PropertyVerifierRegistry::GenerateReport(diagnostics);
          throw VerificationError("Verification failed in pass 'VerifyBackendCapabilities':\n" + report,
                                  std::move(diagnostics));
        }
        return program;
      },
      "VerifyBackendCapabilities");
}
}  // namespace pypto::ir
