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

#ifndef PYPTO_BACKEND_COMMON_OP_COST_H_
#define PYPTO_BACKEND_COMMON_OP_COST_H_

#include <optional>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/pipe.h"

namespace pypto::backend {

/// A stateless estimate of local work, in core cycles. No estimate is
/// distinct from zero work. A caller can still use a known execution pipe
/// when the backend cannot price an operation.
struct OpCostEstimate {
  std::optional<ir::PipeType> pipe;
  std::optional<double> cycles;
  // Part of cycles attributable to a separately removable copy, if any.
  double copy_cycles = 0;
};

/// Optional backend extension. The caller owns scheduling, wait times and
/// the proof that an in-place realization is legal.
struct OpCostModel {
  OpCostEstimate (*estimate_op)(const ir::CallPtr&, const Backend&, std::optional<bool>);
  OpCostEstimate (*estimate_function)(const ir::CallPtr&, const ir::FunctionPtr&, const Backend&);
};

/// A known instruction predicate takes precedence over init_product.
/// The optional override describes the execution of a dynamic predicate.
[[nodiscard]] inline OpCostEstimate EstimateOpCost(const ir::CallPtr& call, const Backend& backend,
                                                   std::optional<bool> init_product = std::nullopt) {
  const auto* model = backend.GetExtension<OpCostModel>();
  return model ? model->estimate_op(call, backend, init_product) : OpCostEstimate{};
}

/// A synchronous helper call with its resolved callee. No program lookup is performed.
[[nodiscard]] inline OpCostEstimate EstimateFunctionCallCost(const ir::CallPtr& call,
                                                             const ir::FunctionPtr& callee,
                                                             const Backend& backend) {
  const auto* model = backend.GetExtension<OpCostModel>();
  return model ? model->estimate_function(call, callee, backend) : OpCostEstimate{};
}

/// Only the copy eliminated by in-place execution can be credited as savings.
[[nodiscard]] inline std::optional<double> EstimateInPlaceCopySavings(const ir::CallPtr& call,
                                                                      const Backend& backend) {
  const auto work = EstimateOpCost(call, backend);
  if (!work.cycles) return std::nullopt;
  return work.copy_cycles;
}

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_COMMON_OP_COST_H_
