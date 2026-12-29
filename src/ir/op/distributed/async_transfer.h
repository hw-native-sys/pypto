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

#ifndef SRC_IR_OP_DISTRIBUTED_ASYNC_TRANSFER_H_
#define SRC_IR_OP_DISTRIBUTED_ASYNC_TRANSFER_H_

#include <cstdint>

#include "pypto/ir/comm.h"
#include "pypto/ir/op_registry.h"

namespace pypto::ir {

inline constexpr int64_t kRdmaScratchBytes = 512;
// A physical URMA session can stage 32 single-SGE WQEs of 64 bytes each.
// This also meets PTOAS's 1184-byte minimum for build_urma_session.
inline constexpr int64_t kUrmaWqeScratchBytes = 2048;

inline bool IsUrmaSession(const CallPtr& call) {
  constexpr int urma = static_cast<int>(CommEngine::kURMA);
  return IsOp(call, "pld.system.make_session") && call->GetKwarg<int>("engine", urma) == urma;
}

template <typename Op>
inline bool IsTensorEventTransfer(const Op& op) {
  return IsOp(op, "pld.tensor.put_async_event") || IsOp(op, "pld.tensor.get_async_event");
}

template <typename Op>
inline bool IsTileEventTransfer(const Op& op) {
  return IsOp(op, "pld.tile.put_async") || IsOp(op, "pld.tile.get_async");
}

template <typename Op>
inline bool IsAsyncTransferPut(const Op& op) {
  return IsOp(op, "pld.tensor.put_async_event") || IsOp(op, "pld.tile.put_async");
}

template <typename Op>
inline bool IsAsyncTransferGet(const Op& op) {
  return IsOp(op, "pld.tensor.get_async_event") || IsOp(op, "pld.tile.get_async");
}

template <typename Op>
inline bool IsAsyncEventTransfer(const Op& call) {
  return IsAsyncTransferPut(call) || IsAsyncTransferGet(call);
}

}  // namespace pypto::ir

#endif  // SRC_IR_OP_DISTRIBUTED_ASYNC_TRANSFER_H_
