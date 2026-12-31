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

#ifndef SRC_IR_TRANSFORMS_UTILS_CONTROL_PIPE_H_
#define SRC_IR_TRANSFORMS_UTILS_CONTROL_PIPE_H_

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"

namespace pypto::ir {

inline bool IsControlPipeInit(const OpPtr& op) {
  return IsOp(op, "system.aic_initialize_ctrl_pipe") || IsOp(op, "system.aiv_initialize_ctrl_pipe");
}

inline bool IsPeerReference(const OpPtr& op) {
  return As<Op>(op) && (IsOp(op, "system.import_peer_buffer") || IsControlPipeInit(op));
}

inline bool IsControlPop(const CallPtr& call) {
  return IsOp(call, "system.tpop_ctrl_from_aic") || IsOp(call, "system.tpop_ctrl_from_aiv");
}

// Control words carry ordering even when the scalar result is unused.
inline bool IsControlPipeOp(const CallPtr& call) {
  return IsControlPipeInit(call->op_) || IsControlPop(call) || IsOp(call, "system.tpush_ctrl_to_aic") ||
         IsOp(call, "system.tpush_ctrl_to_aiv") || IsOp(call, "system.tfree_ctrl_to_aic") ||
         IsOp(call, "system.tfree_ctrl_to_aiv");
}

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_CONTROL_PIPE_H_
