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

#ifndef SRC_IR_TRANSFORMS_UTILS_COLLECTIVE_LAUNCH_H_
#define SRC_IR_TRANSFORMS_UTILS_COLLECTIVE_LAUNCH_H_

#include <cstddef>
#include <cstdint>
#include <string>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

// The mesh template has both HOST and CHIP producers. Keep one portable
// default so the two generate identical kernels in the absence of tuning.
inline constexpr int64_t kDefaultCollectiveTileElements = 256;

// HOST dispatch and CHIP task synthesis must specialize the same kernel
// template with the same reduction names and instructions.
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

[[nodiscard]] inline std::string GetAllReduceMode(const CallPtr& call) {
  if (call->HasKwarg("mode")) {
    return call->GetKwarg<std::string>("mode");
  }
  if (call->HasAttr("mode")) {
    return call->GetAttr<std::string>("mode");
  }
  return "mesh";
}

[[nodiscard]] inline bool ShouldLowerAllReduceAsRing(const CallPtr& call) {
  // An absent mode kwarg means the default mesh schedule. Never infer the
  // schedule from the signal shape.
  const std::string mode = GetAllReduceMode(call);
  CHECK_SPAN(mode == "ring" || mode == "mesh", call->span_)
      << R"(pld.tensor.allreduce mode must be "ring" or "mesh", got ")" << mode << "\"";
  return mode == "ring";
}

/// Packed signals have one row per participating rank and one lane per
/// synchronized block. With a runtime domain, only the lane count is known.
inline void CheckStaticSignalCapacity(const CallPtr& call, const ExprPtr& signal_expr, size_t required_slots,
                                      int64_t required_lanes = 1, bool allow_wider_lanes = false) {
  auto signal_type = As<DistributedTensorType>(signal_expr->GetType());
  INTERNAL_CHECK_SPAN(signal_type, call->span_)
      << call->op_->name_ << ": collective signal must be DistributedTensorType";
  CHECK_SPAN(signal_type->shape_.size() == 1 || signal_type->shape_.size() == 2, call->span_)
      << call->op_->name_
      << ": collective signal must be rank-1 [world_size] "
         "or rank-2 [world_size, signal_stride]";
  CHECK_SPAN(signal_type->shape_.size() == 2 || required_lanes == 1, call->span_)
      << call->op_->name_ << ": rank-1 signal is valid only when one signal lane is required";
  if (signal_type->shape_.size() == 2) {
    auto second_extent = As<ConstInt>(signal_type->shape_[1]);
    CHECK_SPAN(second_extent, call->span_)
        << call->op_->name_ << ": collective rank-2 signal shape[1] must be constant";
    if (allow_wider_lanes) {
      CHECK_SPAN(second_extent->value_ >= required_lanes, call->span_)
          << call->op_->name_ << ": collective rank-2 signal shape[1] (" << second_extent->value_
          << ") must be at least the required lane count (" << required_lanes << ")";
    } else {
      CHECK_SPAN(second_extent->value_ == required_lanes, call->span_)
          << call->op_->name_ << ": collective rank-2 signal shape[1] (" << second_extent->value_
          << ") must equal the required lane count (" << required_lanes << ")";
    }
  }
  auto extent = As<ConstInt>(signal_type->shape_[0]);
  if (!extent) return;
  CHECK_SPAN(extent->value_ >= static_cast<int64_t>(required_slots), call->span_)
      << call->op_->name_ << ": collective signal shape[0] (" << extent->value_
      << ") must be at least the participating device count (" << required_slots << ")";
}

/// A standalone AIV task using sync_start must admit all blocks at once.
/// Pure-IR tests may run without a configured backend.
inline void CheckCollectiveCoreCapacity(const CallPtr& call, int64_t core_num, const char* op_name) {
  if (!backend::BackendConfig::IsConfigured()) return;
  const auto* be = backend::GetBackend();
  const auto max_blocks = static_cast<int64_t>(be->GetCoreCount(CoreType::VECTOR));
  CHECK_SPAN(core_num <= max_blocks, call->span_)
      << op_name << " core_num (" << core_num << ") exceeds the backend AIV core count (" << max_blocks
      << ")";
}

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_COLLECTIVE_LAUNCH_H_
