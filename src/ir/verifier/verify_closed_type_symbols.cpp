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
#include <string>
#include <unordered_set>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/signature_symbols.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto::ir {
namespace {

// A Var in a signature expression is a reference. Following its definition
// (in particular an IterArg initializer) would cross the boundary being checked.
class SignatureChecker : public IRVisitor {
 public:
  SignatureChecker(const FunctionPtr& func, std::vector<Diagnostic>& diagnostics)
      : func_(func), diagnostics_(diagnostics) {
    for (const auto& param : func->params_) params_.insert(param.get());
    auto symbols = ClassifySignatureSymbols(func);
    for (const auto& var : symbols.bound) {
      if (As<ScalarType>(var->GetType())) scalars_.insert(var.get());
    }
    for (const auto& source : symbols.valid_shape) {
      if (As<ScalarType>(source.symbol->GetType())) scalars_.insert(source.symbol.get());
    }
  }

  void Check() {
    for (size_t i = 0; i < func_->params_.size(); ++i) {
      position_ = "parameter " + std::to_string(i);
      var_collectors::VisitTypeExprFields(*this, func_->params_[i]->GetType());
    }
    // Compound valid shapes on inputs are resolved by MaterializeValidShapeSymbols.
    // They cannot introduce symbols for a return type. Revisit shared expressions
    // here because returns have the stronger scalar closure requirement.
    checking_returns_ = true;
    seen_.clear();
    for (size_t i = 0; i < func_->return_types_.size(); ++i) {
      position_ = "return " + std::to_string(i);
      var_collectors::VisitTypeExprFields(*this, func_->return_types_[i]);
    }
  }

  void VisitExpr(const ExprPtr& expr) override {
    if (!expr || !seen_.insert(expr.get()).second) return;
    if (auto var = AsVarLike(expr)) {
      auto type = var->GetType();
      if ((AsTensorTypeLike(type) && !params_.count(var.get())) ||
          (checking_returns_ && As<ScalarType>(type) && !scalars_.count(var.get()))) {
        diagnostics_.emplace_back(DiagnosticSeverity::Error, "ClosedTypeSymbols", 0,
                                  "Function '" + func_->name_ + "' " + position_ +
                                      " type references unbound variable '" + var->name_hint_ + "'",
                                  var->span_);
      }
    } else {
      IRVisitor::VisitExpr(expr);
    }
  }

 private:
  FunctionPtr func_;
  std::vector<Diagnostic>& diagnostics_;
  std::unordered_set<const Var*> params_, scalars_;
  std::unordered_set<const Expr*> seen_;
  std::string position_;
  bool checking_returns_ = false;
};

class ClosedTypeSymbolsVerifier : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "ClosedTypeSymbols"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    for (const auto& [gv, func] : program->functions_) {
      if (func) SignatureChecker(func, diagnostics).Check();
    }
  }
};

}  // namespace

PropertyVerifierPtr CreateClosedTypeSymbolsPropertyVerifier() {
  return std::make_shared<ClosedTypeSymbolsVerifier>();
}

}  // namespace pypto::ir
