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

#include <cassert>
#include <memory>
#include <string>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/ir_property.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/property_verifier_registry.h"

int main() {
  namespace ir = pypto::ir;
  const auto property = ir::IRProperty::SignatureContractValid;
  const auto& registry = ir::PropertyVerifierRegistry::GetInstance();
  const auto verifier = registry.GetVerifier(property);
  assert(verifier && verifier->GetName() == "SignatureContractValid");
  std::vector<pypto::Diagnostic> empty;
  verifier->Verify(nullptr, empty);
  assert(empty.empty());

  // Python constructs external declarations with an empty SeqStmts. Native
  // declarations can have a null body, and their signatures still participate.
  const auto span = ir::Span::unknown();
  const auto tensor = std::make_shared<ir::TensorType>(std::vector<ir::ExprPtr>{}, pypto::DataType::FP32);
  const auto scalar = std::make_shared<ir::ScalarType>(pypto::DataType::INT32);
  // A missing parameter between two tensors must not hide the order violation.
  const std::vector<ir::VarPtr> params{std::make_shared<ir::Var>("dst", tensor, span), nullptr,
                                       std::make_shared<ir::Var>("src", tensor, span)};
  const auto decl = std::make_shared<ir::Function>(
      "external", params,
      std::vector<ir::ParamDirection>{ir::ParamDirection::Out, ir::ParamDirection::InOut,
                                      ir::ParamDirection::In},
      std::vector<ir::TypePtr>{scalar}, nullptr, span, ir::FunctionType::AIV);
  // A null formal has no name. A submit omitting it must identify it by index.
  const auto result = std::make_shared<ir::TupleType>(
      std::vector<ir::TypePtr>{scalar, std::make_shared<ir::ScalarType>(pypto::DataType::TASK_ID)});
  const auto submit = std::make_shared<ir::Submit>(std::make_shared<ir::GlobalVar>("external"),
                                                   std::vector<ir::ExprPtr>{params[0]},
                                                   std::vector<ir::ExprPtr>{}, result, span);
  const auto caller = std::make_shared<ir::Function>(
      "main", std::vector<ir::VarPtr>{params[0]}, std::vector<ir::ParamDirection>{ir::ParamDirection::Out},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::EvalStmt>(submit, span), span,
      ir::FunctionType::Orchestration);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{decl, caller}, "prog", span);
  const auto diagnostics = registry.VerifyProperties({property}, program);
  assert(diagnostics.size() == 3);
  for (const auto& diagnostic : diagnostics) {
    assert(diagnostic.severity == pypto::DiagnosticSeverity::Error);
  }
  assert(diagnostics[0].error_code == 1005);
  assert(diagnostics[1].error_code == 1006);
  assert(diagnostics[2].error_code == 1007);
  assert(diagnostics[2].message.find("omitting parameter at index 1, 'src'.") != std::string::npos);
}
