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

#include <any>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

namespace {

TypePtr DeduceTaskIdScalarType(const std::vector<ExprPtr>& args,
                               const std::vector<std::pair<std::string, std::any>>& kwargs) {
  (void)args;
  (void)kwargs;
  return std::make_shared<ScalarType>(DataType::TASK_ID);
}

TypePtr DeduceBoolScalarType(const std::vector<ExprPtr>& args,
                             const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // ``system.task_is_valid`` is synthesized only by manual_scope lowering
  // (no user-facing surface), so a malformed Call here is a pass bug —
  // INTERNAL_CHECK is the right tool. Span comes from args[0] which is
  // guaranteed non-null by the size check that runs first.
  INTERNAL_CHECK(args.size() == 1) << "Internal error: system.task_is_valid expects 1 argument, got "
                                   << args.size();
  auto arg_type = As<ScalarType>(args[0]->GetType());
  INTERNAL_CHECK_SPAN(arg_type, args[0]->span_)
      << "Internal error: system.task_is_valid argument must be a Scalar, got "
      << args[0]->GetType()->TypeName();
  INTERNAL_CHECK_SPAN(arg_type->dtype_ == DataType::TASK_ID, args[0]->span_)
      << "Internal error: system.task_is_valid argument must be Scalar[TASK_ID], got "
      << arg_type->dtype_.ToString();
  (void)kwargs;
  return std::make_shared<ScalarType>(DataType::BOOL);
}

void CheckPlacementTaskId(const ExprPtr& arg) {
  const auto scalar = As<ScalarType>(arg->GetType());
  CHECK_SPAN(scalar && scalar->dtype_ == DataType::TASK_ID, arg->span_)
      << "Cluster placement requires an original Scalar[TASK_ID] from a dispatch";
  CHECK_SPAN(!IsOp(As<Call>(arg), "system.task_invalid"), arg->span_)
      << "Cluster placement requires a valid dispatched TaskId, not None";
}

}  // namespace

// system.task_invalid — produces an invalid TaskId sentinel.
//
// Surfaced as the Python literal ``None`` in TaskId-typed positions: a
// ``prev_tid = None`` loop-carry seed or a ``deps=[None]`` entry. At codegen
// time it lowers to ``TaskId::invalid()``; downstream
// ``set_dependencies`` calls skip invalid entries via an ``is_valid()``
// guard so the runtime sees no edge on the first iteration.
REGISTER_OP("system.task_invalid")
    .set_description("Construct an invalid TaskId sentinel for manual_scope dep carries")
    .set_op_category("TaskOp")
    .no_argument()
    .f_deduce_type(DeduceTaskIdScalarType);

// system.task_dummy — internal dependency-only task placeholder.
//
// ExpandManualPhaseFence synthesizes this op with attrs["dummy_task"] = true
// and attrs["manual_dep_edges"] = {source_array}. Orchestration codegen lowers
// it to rt_submit_dummy_task(...), returning the dummy task's producer TaskId.
REGISTER_OP("system.task_dummy")
    .set_description("Internal dependency-only TaskId barrier for manual_scope phase fences")
    .set_op_category("TaskOp")
    .no_argument()
    .f_deduce_type(DeduceTaskIdScalarType);

// system.task_is_valid — boolean predicate over a Scalar[TASK_ID]. Returns
// true when the task id refers to a real dispatched task and false for the
// sentinel produced by ``system.task_invalid()``.
//
// Used by manual_scope phase-fence lowering to guard each ``add_dep`` on an
// array-carry slot: a first-iteration init slot still holds the invalid
// sentinel, and the runtime must not see an edge to it. The IR-explicit
// guard makes the codegen a thin emitter — see ``ExpandManualPhaseFence``.
//
// Codegen lowers ``b = task_is_valid(t)`` to ``bool b = t.is_valid();``.
REGISTER_OP("system.task_is_valid")
    .set_description("Predicate: returns true when the Scalar[TASK_ID] refers to a real task")
    .set_op_category("TaskOp")
    .add_argument("task_id", "Scalar[TASK_ID] to test")
    .f_deduce_type(DeduceBoolScalarType);

REGISTER_OP("system.set_task_cluster_pin")
    .set_description("Pin an original HBG task's first logical block to a physical cluster")
    .set_op_category("TaskOp")
    .add_argument("task_id", "Original producer or consumer dispatch TaskId")
    .set_attr<int>("cluster_base")
    .no_memory_spec()
    .f_deduce_type([](const auto& args, const auto& kwargs) -> TypePtr {
      CHECK(args.size() == 1) << "set_task_cluster_pin requires one TaskId";
      CheckPlacementTaskId(args[0]);
      const int base = GetRequiredKwarg<int>(kwargs, "cluster_base", "system.set_task_cluster_pin");
      CHECK_SPAN(base >= 0 && base <= std::numeric_limits<uint16_t>::max(), args[0]->span_)
          << "cluster_base must fit a uint16_t physical cluster ordinal";
      return GetUnknownType();
    });

REGISTER_OP("system.set_task_cluster_lease")
    .set_description("Attach a local-memory placement lease between two existing HBG tasks")
    .set_op_category("TaskOp")
    .add_argument("consumer_task_id", "Original consumer dispatch TaskId")
    .add_argument("producer_task_id", "Original producer dispatch TaskId")
    .set_attr<int>("space_mask")
    .no_memory_spec()
    .f_deduce_type([](const auto& args, const auto& kwargs) -> TypePtr {
      CHECK(args.size() == 2) << "set_task_cluster_lease requires consumer and producer TaskIds";
      CheckPlacementTaskId(args[0]);
      CheckPlacementTaskId(args[1]);
      CHECK_SPAN(args[0] != args[1], args[0]->span_) << "A cluster lease must join distinct tasks";
      const int mask = GetRequiredKwarg<int>(kwargs, "space_mask", "system.set_task_cluster_lease");
      CHECK_SPAN((mask & 3) != 0 && (mask & ~7) == 0, args[0]->span_)
          << "space_mask must select L1 (1) or UB (2), with optional block-local dependency (4)";
      return GetUnknownType();
    });

}  // namespace ir
}  // namespace pypto
