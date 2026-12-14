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

/**
 * @file allreduce.cpp
 * @brief Distributed tensor-level allreduce — pld.tensor.allreduce.
 *
 * Composite collective op: in-place allreduce of a window-bound
 * :class:`DistributedTensorType` across every rank of its comm group, using a
 * window-bound INT32 ``signal`` matrix for the cross-rank barrier. Sibling of
 * ``pld.system.notify`` / ``pld.system.wait`` / ``pld.tile.remote_load``.
 * LowerCompositeOps expands InCore calls into cross-rank primitives.
 * LowerL2TensorCollectives submits one AIV task in a CHIP pipeline.
 * LowerHostTensorCollectives dispatches a builtin per rank from HOST.
 * The kernels retire their own signal credits, allowing ordered reuse in loops.
 *
 * IR signature:
 *
 *     pld.tensor.allreduce(target[, signal], *, op: int, mode: str, core_num: int)
 *
 * A dynamic CHIP core_num is an INT16 third operand. Python integers use the core_num kwarg.
 * Mesh and InCore ring support FP16 and FP32 Sum, Max, Min and Prod.
 * HOST and CHIP ring support FP32 Sum only. Both reserve one group of
 * P signal columns per block in each of 2*(P-1)+1 rows for P ranks.
 *
 * Result type: same as ``target`` (the call is in-place — semantically the
 * returned :class:`DistributedTensor` *is* ``target``, post-reduce). User code
 * therefore writes ``pub = pld.tensor.allreduce(pub, sig, op=...)``, matching
 * the established :func:`pl.store` rebind idiom.
 *
 * Verifier (strict per kind-trait rules — ``As<DistributedTensorType>`` does
 * NOT match a plain :class:`TensorType`):
 *
 * * ``target`` must have :class:`DistributedTensorType`. The actual
 *   window-buffer binding (``window_buffer_``) is supplied by the host
 *   orchestrator's ``pld.window(...)`` call and may be ``nullopt`` on
 *   InCore parameters that flow through; matching the sibling
 *   ``pld.system.notify`` / ``pld.tile.remote_load`` deducers, this op
 *   relies on the kind check alone here. Its element type must be FP16 or
 *   FP32.
 * * ``signal`` must have :class:`DistributedTensorType` with element type
 *   INT32 — the lowering uses ``pld.system.notify`` / ``pld.system.wait``
 *   against this slot.
 * * ``op`` kwarg must be a known :enum:`ReduceOp` value.
 */

#include <any>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

namespace {

TypePtr DeduceTensorAllReduceType(const std::vector<ExprPtr>& args,
                                  const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(!args.empty() && args.size() <= 3)
      << "pld.tensor.allreduce expects target[, signal[, runtime core_num]], got " << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << "pld.tensor.allreduce positional argument #" << i << " must not be null";
  }

  auto target_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(target_type) << "pld.tensor.allreduce target must be a DistributedTensor (window-bound), "
                        "got "
                     << args[0]->GetType()->TypeName();
  CHECK(target_type->dtype_ == DataType::FP16 || target_type->dtype_ == DataType::FP32)
      << "pld.tensor.allreduce target dtype must be FP16 or FP32, got " << target_type->dtype_.ToString();

  if (args.size() >= 2) {
    auto signal_type = As<DistributedTensorType>(args[1]->GetType());
    CHECK(signal_type) << "pld.tensor.allreduce signal must be a DistributedTensor (window-bound), "
                          "got "
                       << args[1]->GetType()->TypeName();
    CHECK(signal_type->dtype_ == DataType::INT32)
        << "pld.tensor.allreduce signal must have INT32 element type "
           "(the barrier slot is an int counter), got dtype "
        << signal_type->dtype_.ToString();
  }

  // Validate `op` kwarg falls in the ReduceOp range.
  auto op_value = GetRequiredKwarg<int>(kwargs, "op", "pld.tensor.allreduce");
  CHECK(op_value >= static_cast<int>(ReduceOp::kSum) && op_value <= static_cast<int>(ReduceOp::kProd))
      << "pld.tensor.allreduce op must be ReduceOp.Sum, Max, Min, or Prod (got int " << op_value << ")";

  if (args.size() == 3) {
    // A scalar used by CHIP orchestration must participate in SSA rewriting.
    // Do not allow two competing sources of the same launch width.
    for (const auto& kwarg : kwargs) {
      CHECK(kwarg.first != "core_num") << "pld.tensor.allreduce received core_num twice";
    }
    const auto width = As<ScalarType>(args[2]->GetType());
    // The launch ABI consumes int16_t. Make any narrowing an explicit
    // caller decision before the empty-launch predicate is evaluated.
    CHECK(width && width->dtype_ == DataType::INT16)
        << "pld.tensor.allreduce runtime core_num must be Scalar[INT16]";
    if (auto count = As<ConstInt>(args[2])) {
      CHECK(count->value_ > 0) << "pld.tensor.allreduce core_num must be positive, got " << count->value_;
    }
  } else {
    const auto width = GetRequiredKwarg<int>(kwargs, "core_num", "pld.tensor.allreduce");
    CHECK(width > 0) << "pld.tensor.allreduce core_num must be positive, got " << width;
  }

  // Result type: same DistributedTensorType as the input target (in-place
  // reduce — the same view holds the reduced value on every rank). Preserve
  // the window_buffer_ back-reference so downstream passes still see the
  // comm-domain binding.
  return args[0]->GetType();
}

}  // namespace

// ============================================================================
// pld.tensor.allreduce — in-place all-reduce of a window-bound DistributedTensor
// ============================================================================

REGISTER_OP("pld.tensor.allreduce")
    .set_description(
        "In-place all-reduce of a window-bound DistributedTensor across every rank of its comm "
        "group. After the call, every rank's slice of `target` holds the reduced value. "
        "HOST and CHIP mesh or ring launch `core_num` AIV blocks per rank. "
        "Only HOST mesh may omit the INT32 signal. InCore requires `core_num=1`. "
        "HOST and CHIP ring support FP32 Sum only.")
    .set_op_category("DistributedOp")
    .add_argument("target", "Window-bound DistributedTensor (InOut)")
    .add_argument("signal", "Window-bound INT32 barrier (InOut), optional for HOST mesh only")
    .add_argument("runtime_core_num", "Optional INT16 scalar launch width for CHIP orchestration")
    .set_attr<int>("op")
    .set_attr<std::string>("mode")
    .set_attr<int>("core_num")
    .no_memory_spec()
    // Composite collective — target is reduced in place per chunk; signal is written by notify and read by
    // wait.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_arg_effect(1, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceTensorAllReduceType);

}  // namespace ir
}  // namespace pypto
