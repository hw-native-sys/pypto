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

#ifndef PYPTO_IR_CALL_TENSOR_SHAPE_H_
#define PYPTO_IR_CALL_TENSOR_SHAPE_H_

#include <optional>
#include <string>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/verifier/verification_error.h"

namespace pypto {
namespace ir {

struct CallTensorShapeError {
  typecheck::ErrorType kind;
  std::string message;
};

/// Check positional tensor shapes, including tuple leaves. The parser checks ranks
/// and fixed extents. The verifier also supplies the caller's scalar definitions to
/// bind runtime symbols across operands. Inline expansion specializes generic types.
std::optional<CallTensorShapeError> FindCallTensorShapeError(const std::vector<VarPtr>& params,
                                                             const std::vector<ExprPtr>& args,
                                                             const Function& callee, bool worker_dispatch,
                                                             IRMutator* caller_extents = nullptr);

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_CALL_TENSOR_SHAPE_H_
