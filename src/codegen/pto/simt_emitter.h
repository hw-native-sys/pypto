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

#ifndef SRC_CODEGEN_PTO_SIMT_EMITTER_H_
#define SRC_CODEGEN_PTO_SIMT_EMITTER_H_

#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {

class PTOCodegen;

class SimtEmitter {
 public:
  explicit SimtEmitter(PTOCodegen& cg);

  void Reset();
  [[nodiscard]] bool InsideSimtFunction() const { return inside_simt_function_; }
  void RegisterFunction(const ir::FunctionPtr& function);
  [[nodiscard]] bool HasFunctions() const { return !simt_functions_.empty(); }

  void EmitInlineFunctions();
  void EmitScope(const ir::SimtScopeStmtPtr& scope);
  void EmitLaunch(const ir::SimtLaunchStmtPtr& launch);
  bool TryEmitCall(const ir::CallPtr& call);
  bool TryEmitTupleGetItem(const ir::TupleGetItemExprPtr& op);

 private:
  [[nodiscard]] std::string GenerateSimtFunction(const ir::FunctionPtr& function);
  [[nodiscard]] std::string SimtParameterType(const ir::TypePtr& type);
  std::string SimtElementOffset(const ir::ExprPtr& storage, const ir::MakeTuplePtr& indices);

  PTOCodegen& cg_;
  /// SIMT functions borrow storage through a pointer ABI.
  bool inside_simt_function_ = false;
  std::map<std::string, ir::FunctionPtr> simt_functions_;
  std::map<std::string, std::vector<std::string>> simt_effects_;
  std::map<std::pair<std::string, std::vector<std::string>>, size_t> simt_artifacts_;
  std::set<std::string> used_simt_functions_;
};

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_SIMT_EMITTER_H_
