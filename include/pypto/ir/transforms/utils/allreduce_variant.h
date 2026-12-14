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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_ALLREDUCE_VARIANT_H_
#define PYPTO_IR_TRANSFORMS_UTILS_ALLREDUCE_VARIANT_H_

#include <string>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/comm.h"

namespace pypto::ir {

/// A dynamic CHIP AllReduce launch must use 1..limit blocks. The int limit
/// combines the signal capacity at this call site with the backend AIV bound.
inline constexpr const char* kAttrAllReduceCoreLimit = "allreduce_core_limit";

// HOST dispatch and CHIP task synthesis must specialize the same kernel
// template with identical element types and reduction instructions.
struct AllReduceOpVariant {
  const char* suffix;
  const char* cpp;
  const char* instruction;
};

[[nodiscard]] inline AllReduceOpVariant GetAllReduceOpVariant(int reduce_op) {
  switch (static_cast<ReduceOp>(reduce_op)) {
    case ReduceOp::kSum:
      return {"sum", "ReduceOp::kSum", "TADD"};
    case ReduceOp::kMax:
      return {"max", "ReduceOp::kMax", "TMAX"};
    case ReduceOp::kMin:
      return {"min", "ReduceOp::kMin", "TMIN"};
    case ReduceOp::kProd:
      return {"prod", "ReduceOp::kProd", "TMUL"};
    default:
      throw pypto::ValueError("unsupported builtin.tensor.allreduce ReduceOp " + std::to_string(reduce_op));
  }
}

struct AllReduceDTypeVariant {
  const char* suffix;
  const char* cpp;
};

[[nodiscard]] inline AllReduceDTypeVariant GetAllReduceDTypeVariant(const DataType& dtype) {
  if (dtype == DataType::FP16) return {"fp16", "half"};
  if (dtype == DataType::FP32) return {"fp32", "float"};
  throw pypto::ValueError("unsupported builtin.tensor.allreduce dtype " + dtype.ToString());
}

}  // namespace pypto::ir

#endif  // PYPTO_IR_TRANSFORMS_UTILS_ALLREDUCE_VARIANT_H_
