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

#ifndef PYPTO_IR_ASSERT_CODE_H_
#define PYPTO_IR_ASSERT_CODE_H_

#include <string>
#include <utility>

#include "pypto/core/error.h"

namespace pypto::ir {

inline constexpr char kAssertPlacementError[] =
    "system.assert is only supported in CHIP orchestration or Graph functions";

// Stored as an int in op kwargs. Match the orchestration errors in Simpler's
// runtime_status/error_codes.h. Zero means success and code 6 is retired.
enum class AssertCode : int {
  kScopeDeadlock = 1,
  kHeapRingDeadlock = 2,
  kFlowControlDeadlock = 3,
  kFaninCapacityExceeded = 4,
  kInvalidArgs = 5,
  kRequireSyncStartInvalid = 7,
  kTensorWaitTimeout = 8,
  kExplicitOrchFatal = 9,
  kScopeTasksOverflow = 10,
  kTensormapOverflow = 11,
  kSubmitCapacityExceeded = 12,
};

// The DSL member and the SIMPLER_ERROR_ suffix share one spelling.
inline constexpr std::pair<AssertCode, const char*> kAssertCodes[] = {
    {AssertCode::kScopeDeadlock, "SCOPE_DEADLOCK"},
    {AssertCode::kHeapRingDeadlock, "HEAP_RING_DEADLOCK"},
    {AssertCode::kFlowControlDeadlock, "FLOW_CONTROL_DEADLOCK"},
    {AssertCode::kFaninCapacityExceeded, "FANIN_CAPACITY_EXCEEDED"},
    {AssertCode::kInvalidArgs, "INVALID_ARGS"},
    {AssertCode::kRequireSyncStartInvalid, "REQUIRE_SYNC_START_INVALID"},
    {AssertCode::kTensorWaitTimeout, "TENSOR_WAIT_TIMEOUT"},
    {AssertCode::kExplicitOrchFatal, "EXPLICIT_ORCH_FATAL"},
    {AssertCode::kScopeTasksOverflow, "SCOPE_TASKS_OVERFLOW"},
    {AssertCode::kTensormapOverflow, "TENSORMAP_OVERFLOW"},
    {AssertCode::kSubmitCapacityExceeded, "SUBMIT_CAPACITY_EXCEEDED"},
};

inline const char* AssertCodeName(int value) {
  for (const auto& [code, name] : kAssertCodes) {
    if (static_cast<int>(code) == value) return name;
  }
  throw ValueError("system.assert code must be a supported AssertCode, got " + std::to_string(value));
}

}  // namespace pypto::ir

#endif  // PYPTO_IR_ASSERT_CODE_H_
