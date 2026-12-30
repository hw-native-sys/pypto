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

#ifndef SRC_CODEGEN_DISTRIBUTED_HOST_TENSOR_CODEGEN_H_
#define SRC_CODEGEN_DISTRIBUTED_HOST_TENSOR_CODEGEN_H_

#include <cstddef>
#include <string>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"

namespace pypto::codegen {

class CodeEmitter;
class DistributedCodegen;

namespace host_tensor {

// Scratch allocation and HOST data conversion must agree on the Torch dtype.
[[nodiscard]] std::string TorchDType(const DataType& dtype);

// The regular op receives a dictionary lookup, while SPMD passes a wrapper parameter.
[[nodiscard]] std::string ReadElement(DistributedCodegen& cg, const std::string& tensor,
                                      const DataType& dtype, const std::vector<ir::ExprPtr>& indices);
void EmitReadPrefix(DistributedCodegen& cg, CodeEmitter& body, const std::string& tensor,
                    const DataType& dtype, size_t count, const std::string& result);

}  // namespace host_tensor
}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_DISTRIBUTED_HOST_TENSOR_CODEGEN_H_
