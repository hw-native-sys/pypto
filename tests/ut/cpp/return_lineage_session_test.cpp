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
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"

int main() {
  namespace ir = pypto::ir;
  namespace lineage = ir::return_lineage;
  const auto span = ir::Span::unknown();
  const auto type = std::make_shared<ir::TensorType>(std::vector<ir::ExprPtr>{}, pypto::DataType::FP32);
  auto make_function = [&](const std::string& name, const ir::VarPtr& param, const ir::ExprPtr& result) {
    return std::make_shared<ir::Function>(
        name, std::vector<ir::VarPtr>{param}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
        std::vector<ir::TypePtr>{type},
        std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{result}, span), span,
        ir::FunctionType::Orchestration);
  };
  auto call = [&](const ir::FunctionPtr& callee, const ir::VarPtr& arg) {
    return std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(callee->name_),
                                      std::vector<ir::ExprPtr>{arg}, type, span);
  };
  const auto leaf_arg = std::make_shared<ir::Var>("x", type, span);
  const auto leaf = make_function("leaf", leaf_arg, leaf_arg);
  const auto wrapper_arg = std::make_shared<ir::Var>("x", type, span);
  const auto wrapper = make_function("wrapper", wrapper_arg, call(leaf, wrapper_arg));
  const auto arg = std::make_shared<ir::Var>("x", type, span);
  const auto result = call(wrapper, arg);
  const auto caller = make_function("caller", arg, result);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{leaf, wrapper, caller}, "provenance", span);

  // Both queries may summarize the identical wrapper. Only the first may follow
  // its call to leaf. A function-only cache shared across sessions would leak that proof.
  lineage::ScopedTraceCache outer;
  lineage::StorageTraceSession full({wrapper.get(), leaf.get()});
  lineage::StorageTraceSession restricted({wrapper.get()});
  auto trace = [&](lineage::StorageTraceSession& session) {
    return lineage::TraceExprsToStorageRoots({result}, caller.get(), caller->params_, program, 1, {},
                                             session);
  };
  assert(trace(full) == std::vector<ir::VarPtr>{arg});
  assert(trace(restricted) == std::vector<ir::VarPtr>{nullptr});
  assert(trace(full) == std::vector<ir::VarPtr>{arg});
}
