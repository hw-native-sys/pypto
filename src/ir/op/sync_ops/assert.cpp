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

// system.assert — side-effecting runtime assertion emitted into the orchestration.
// If the boolean predicate operand is false at runtime, the backend emits a
// rt_report_fatal(code, "%s", message) call. See issue #3296.

#include <any>
#include <cctype>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

namespace {

bool IsValidCIdentifier(const std::string& s) {
  if (s.empty()) return false;
  const auto head = static_cast<unsigned char>(s[0]);
  if (!(std::isalpha(head) || head == '_')) return false;
  for (size_t i = 1; i < s.size(); ++i) {
    const auto ch = static_cast<unsigned char>(s[i]);
    if (!(std::isalnum(ch) || ch == '_')) return false;
  }
  return true;
}

TypePtr DeduceAssertType(const std::vector<ExprPtr>& args,
                         const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 1) << "system.assert takes exactly one predicate operand";
  auto scalar = As<ScalarType>(args[0]->GetType());
  CHECK(scalar && scalar->dtype_ == DataType::BOOL)
      << "system.assert predicate must be Scalar[BOOL], got " << args[0]->GetType()->TypeName();
  // Both kwargs are required; a missing one would otherwise mean codegen reads a
  // silent default and the printer emits different text than the parser accepts.
  (void)GetRequiredKwarg<std::string>(kwargs, "message", "system.assert");
  const std::string code = GetRequiredKwarg<std::string>(kwargs, "code", "system.assert");
  // The code is interpolated verbatim into the generated C++ as a
  // ``rt_report_fatal(code, ...)`` first argument, so it must name an
  // identifier (typically a ``SIMPLER_ERROR_*`` macro). Reject anything else
  // instead of letting a hostile string reach the compiler.
  CHECK(IsValidCIdentifier(code)) << "system.assert code must be a C identifier, got '" << code << "'";
  return GetUnknownType();
}

}  // namespace

REGISTER_OP("system.assert")
    .set_description("Runtime assertion: on a false predicate, call rt_report_fatal and latch the error")
    .set_op_category("SystemOp")
    .add_argument("predicate", "Scalar[BOOL] runtime predicate; the fatal is raised when false")
    .set_attr<std::string>("message")
    .set_attr<std::string>("code")
    .f_deduce_type(DeduceAssertType);

}  // namespace ir
}  // namespace pypto
