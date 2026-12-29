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

#ifndef PYPTO_IR_COMM_H_
#define PYPTO_IR_COMM_H_

#include <cstdint>
#include <string>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"

namespace pypto {
namespace ir {

// Cross-rank synchronisation primitives consumed by the pld.system.* ops.
//
// NotifyOp selects the device-side semantics of pld.system.notify (TNOTIFY):
// - kAtomicAdd : atomically add `value` to the peer rank's signal slot.
// - kSet       : non-atomic store of `value` to the peer rank's signal slot.
//
// WaitCmp selects the wait predicate of pld.system.wait (TWAIT):
// - kEq : block until *signal_slot == expected.
// - kGe : block until *signal_slot >= expected.
//
// AtomicType selects the device-side combine mode of pld.tensor.put (TPUT):
// - kNone : plain remote store — overwrite the peer's destination slice.
// - kAdd  : atomically add the source data into the peer's destination slice.
//
// CommEngine selects the implementation of communication operations. Async
// sessions select URMA or RDMA. Allgather supports its default lowering and CCU.
//
// ReduceOp selects the reduction operator of pld.tensor.allreduce (and
// future collective reductions):
// - kSum  : element-wise sum across ranks.
// - kMax  : element-wise maximum across ranks.
// - kMin  : element-wise minimum across ranks.
// - kProd : element-wise product across ranks.
//
// Underlying integer values are part of the IR ABI: they are stored as the
// `int` kwarg payload of the corresponding ops (`op` for notify, `cmp` for
// wait, `atomic` for put, `op` for allreduce) and cast back to the enum at
// codegen time. Insert new variants only at the end so existing IR / cached
// programs keep their meaning.
enum class NotifyOp : int {
  kAtomicAdd = 0,
  kSet = 1,
};

enum class WaitCmp : int {
  kEq = 0,
  kGe = 1,
};

enum class AtomicType : int {
  kNone = 0,
  kAdd = 1,
};

inline bool IsAtomicAddDtype(DataType dtype) {
  return dtype == DataType::FP32 || dtype == DataType::BF16 || dtype == DataType::FP16 ||
         dtype == DataType::INT32 || dtype == DataType::INT16 || dtype == DataType::INT8;
}

// Shared PyPTO IR tags. Each operation validates its supported engines.
enum class CommEngine : int {
  kDefault = 0,
  kURMA = 1,
  kCCU_SCHED = 2,  // Also the stored value of the original direct-HBM CCU engine.
  kCCU_MS = 3,
  kRDMA = 4,
};

inline bool IsCcuEngine(CommEngine engine) {
  return engine == CommEngine::kCCU_SCHED || engine == CommEngine::kCCU_MS;
}

// Passed directly to PTO-ISA. Zero means NoCqe, not the session default.
enum class UrmaCqePolicy { NoCqe = 0, OneCqe = 1, Final = 2 };
inline constexpr int kDefaultUrmaCqePolicy = static_cast<int>(UrmaCqePolicy::OneCqe);

enum class AsyncSubmitMode { Immediate = 0, Defer = 1, DeferAndSubmit = 2 };

// Lowering records the unique completion mode of each event-returning transfer after SSA verification.
inline constexpr char kAttrAsyncTransferCompletionMode[] = "completion_mode";
// Its only two values. Named because the attribute is written by MaterializeAsyncSessions,
// re-derived by the AsyncSessionsMaterialized verifier and read by the Ascend emitter to pick
// the native versus adapter route: a typo in any one of them is a silent `false` that sends a
// deferred transfer down the native path, which the compiler cannot catch.
inline constexpr char kCompletionModeWait[] = "wait";
inline constexpr char kCompletionModeDefer[] = "defer";

// Underlying values are stored in tile.mgather's integer `coalesce` kwarg.
enum class MgatherCoalesceMode : int {
  kRow = 0,
  kElem = 1,
};

enum class ReduceOp : int {
  kSum = 0,
  kMax = 1,
  kMin = 2,
  kProd = 3,
};

/// Extra trailing FP16 elements an internal `pld.tile.remote_load` may read
/// past a window's logical width when `allow_physical_tail_padding` is set.
///
/// FP16 peer MTE transfers need a 32-byte-aligned final span on A2/A3, so
/// `LowerCompositeOps` rounds the remote read up to a 16-element boundary —
/// at most 15 elements beyond the logical tail. The comm domain reserves one
/// extra 32-byte block to cover it.
///
/// Two places must agree on this number: `pld.tile.remote_load`'s type
/// deducer, which widens the source's physical width so the result tile's
/// valid_shape is legal, and PTO codegen, which must emit a peer
/// `make_tensor_view` wide enough to contain the `partition_view` it then
/// slices. They diverged once already: codegen kept the logical width, so the
/// emitted view was narrower than its own slice, which PTOAS >= 0.61 rejects.
inline constexpr int64_t kRemoteLoadFp16TailPaddingElements = 15;

// Convert AtomicType to the matching Python enum member name. The Python
// member is `None_` (trailing underscore) because `None` is a reserved word —
// keep this in sync with the `nb::enum_<AtomicType>` binding in
// `python/bindings/modules/ir.cpp`.
inline std::string AtomicTypeToString(AtomicType atomic) {
  switch (atomic) {
    case AtomicType::kNone:
      return "None_";
    case AtomicType::kAdd:
      return "Add";
    default:
      throw pypto::TypeError("Unknown AtomicType: " + std::to_string(static_cast<int>(atomic)));
  }
}

// Convert CommEngine to the matching Python enum member name. Keep this in
// sync with the `nb::enum_<CommEngine>` binding in
// `python/bindings/modules/ir.cpp`.
inline std::string CommEngineToString(CommEngine engine) {
  switch (engine) {
    case CommEngine::kDefault:
      return "Default";
    case CommEngine::kURMA:
      return "URMA";
    case CommEngine::kCCU_SCHED:
      return "CCU_SCHED";
    case CommEngine::kCCU_MS:
      return "CCU_MS";
    case CommEngine::kRDMA:
      return "RDMA";
    default:
      throw pypto::TypeError("Unknown CommEngine: " + std::to_string(static_cast<int>(engine)));
  }
}

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_COMM_H_
