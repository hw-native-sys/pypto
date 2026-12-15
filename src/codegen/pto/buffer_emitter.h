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

#ifndef SRC_CODEGEN_PTO_BUFFER_EMITTER_H_
#define SRC_CODEGEN_PTO_BUFFER_EMITTER_H_

#include <string>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"

namespace pypto::codegen {

class PTOCodegen;

// Direct emission for Buffer IR bypasses Tile/MemRef allocation and handle discovery.
class BufferIREmitter {
 public:
  explicit BufferIREmitter(PTOCodegen& cg);

  void Reset();
  [[nodiscard]] bool IsActive() const { return active_; }
  [[nodiscard]] static bool UsesBufferIR(const ir::FunctionPtr& func);
  void GenerateFunction(const ir::FunctionPtr& func);
  bool TryEmitCall(const ir::CallPtr& call, const ir::VarPtr& result = nullptr);

 private:
  [[nodiscard]] std::string BufferInsOutsClause(const std::vector<ir::ExprPtr>& inputs,
                                                const ir::ExprPtr& destination,
                                                const std::string& attributes = "");
  [[nodiscard]] std::string BufferInsOutsClause(const std::vector<ir::ExprPtr>& inputs,
                                                const std::vector<ir::ExprPtr>& destinations,
                                                const std::string& attributes = "");

  PTOCodegen& cg_;
  bool active_ = false;
};

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_BUFFER_EMITTER_H_
