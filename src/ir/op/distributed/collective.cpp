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
 * @file collective.cpp
 * @brief Distributed tensor-level collective ops — pld.tensor.* composites and builtin.tensor.* host
 * dispatches.
 *
 * Composite collective ops that lower through LowerCompositeOps (pass 13)
 * into notify/wait/remote_load/store primitives (InCore path), or through
 * LowerHostTensorCollectives into builtin.tensor.* chip dispatches (HOST path).
 * Each op registers a type deducer and an op description; the actual IR
 * expansion lives in the respective lowering pass.
 *
 *   - pld.tensor.barrier(signal)                                  -> DistributedTensorType
 *   - pld.tensor.broadcast(target, signal, root)                   -> DistributedTensorType
 *   - pld.tensor.allgather(local_data, target, signal) (unified 3-arg)  -> DistributedTensorType
 *   - pld.tensor.reduce_scatter(target, signal, op)                -> DistributedTensorType
 *   - pld.tensor.all_to_all(input, target, signal)                 -> DistributedTensorType
 *   - pld.tensor.all_to_all_v(input, target, signal, send_counts, recv_counts)  -> DistributedTensorType
 *
 * The seven builtin.tensor.* ops are internal chip-dispatch targets emitted by the
 * host-orchestrator lowering pass (LowerHostTensorCollectives):
 * builtin.tensor.{allreduce,allreduce_ring,barrier,broadcast,reduce_scatter,allgather,all_to_all}.
 * builtin.tensor.{allreduce,barrier,broadcast,reduce_scatter,allgather,all_to_all,all_to_all_v}.
 */

#include <any>
#include <cstddef>
#include <cstdint>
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

void CheckSumReduceOp(int op_value, const std::string& op_name) {
  CHECK(op_value == static_cast<int>(ReduceOp::kSum))
      << op_name << " op must be ReduceOp.Sum (got int " << op_value << ")";
}

void CheckSupportedSumFp32BuiltinVariant(int op_value, DataType dtype, const std::string& op_name) {
  CheckSumReduceOp(op_value, op_name);
  CHECK(dtype == DataType::FP32) << op_name << " currently supports only (op=ReduceOp.Sum, dtype=FP32); got "
                                 << "(op=ReduceOp.Sum, dtype=" << dtype.ToString() << ")";
}

void CheckSupportedAllReduceBuiltinVariant(int op_value, DataType dtype, const std::string& op_name) {
  CHECK(op_value >= static_cast<int>(ReduceOp::kSum) && op_value <= static_cast<int>(ReduceOp::kProd))
      << op_name << " op must be ReduceOp.Sum, Max, Min, or Prod (got int " << op_value << ")";
  CHECK(dtype == DataType::FP16 || dtype == DataType::FP32)
      << op_name << " currently supports only FP16 or FP32, got " << dtype.ToString();
}

void CheckSupportedFp32BuiltinVariant(DataType dtype, const std::string& op_name) {
  CHECK(dtype == DataType::FP32) << op_name << " currently supports only dtype=FP32; got "
                                 << dtype.ToString();
}

void CheckSupportedAllToAllVBuiltinVariant(DataType dtype, const std::string& op_name) {
  CHECK(dtype == DataType::FP32 || dtype == DataType::INT8)
      << op_name << " currently supports only dtype=FP32 or INT8; got " << dtype.ToString();
}

void CheckSignalDistributedTensor(const DistributedTensorTypePtr& signal_type, const std::string& op_name) {
  CHECK(signal_type) << op_name << " signal must be a DistributedTensor";
  CHECK(signal_type->dtype_ == DataType::INT32)
      << op_name << " signal dtype must be INT32, got " << signal_type->dtype_.ToString();
  CHECK(signal_type->shape_.size() == 1)
      << op_name << " signal must be a rank-1 DistributedTensor, got rank " << signal_type->shape_.size();
}

/// Signal + `core_num` contract shared by every HOST builtin whose kernel
/// partitions work across `block_idx`/`block_num` the way `#2160`'s mesh
/// AllReduce does (RFC #2521 lane K's block-indexed signal-lane pattern,
/// generalized beyond allreduce by plan 85/B6b): signal is INT32, rank-1
/// `[world_size]` (only valid when `core_num == 1`, one shared lane) or
/// rank-2 `[world_size, signal_stride]` with `signal_stride >= core_num` (one
/// lane per block). Originally inlined in `DeduceBuiltinTensorAllReduceType`;
/// factored out so a collective gaining multicore reuses it instead of
/// re-deriving it (`core-development.md` DRY).
void CheckMulticoreCollectiveSignal(const DistributedTensorTypePtr& signal_type, int64_t core_num,
                                    const std::string& op_name) {
  CHECK(signal_type) << op_name << " signal must be a DistributedTensor";
  CHECK(signal_type->dtype_ == DataType::INT32)
      << op_name << " signal dtype must be INT32, got " << signal_type->dtype_.ToString();
  CHECK(signal_type->shape_.size() == 1 || signal_type->shape_.size() == 2)
      << op_name << " signal must be rank-1 [world_size] or rank-2 [world_size, signal_stride], got rank "
      << signal_type->shape_.size();
  CHECK(signal_type->shape_.size() == 2 || core_num == 1)
      << op_name << " rank-1 signal is valid only when core_num=1, got core_num=" << core_num;
  if (signal_type->shape_.size() == 2) {
    auto second_extent = As<ConstInt>(signal_type->shape_[1]);
    CHECK(second_extent) << op_name << " rank-2 signal shape[1] must be a compile-time constant";
    CHECK(second_extent->value_ >= core_num)
        << op_name << " rank-2 signal shape[1] (" << second_extent->value_ << ") must be at least core_num ("
        << core_num << ")";
  }
}

// ============================================================================
// builtin.tensor.allreduce
// ============================================================================

TypePtr DeduceBuiltinTensorAllReduceType(const std::vector<ExprPtr>& args,
                                         const std::vector<std::pair<std::string, std::any>>& kwargs) {
  constexpr const char* kOpName = "builtin.tensor.allreduce";
  CHECK(args.size() == 2) << kOpName << " requires exactly 2 positional arguments (src, signal), but got "
                          << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << kOpName << " positional argument #" << i << " must not be null";
  }

  auto src_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(src_type) << kOpName << " src must be a DistributedTensor, got " << args[0]->GetType()->TypeName();
  auto signal_type = As<DistributedTensorType>(args[1]->GetType());
  auto core_num = GetRequiredKwarg<int>(kwargs, "core_num", kOpName);
  CHECK(core_num > 0) << kOpName << " core_num must be positive, got " << core_num;
  CheckMulticoreCollectiveSignal(signal_type, core_num, kOpName);

  auto op_value = GetRequiredKwarg<int>(kwargs, "op", kOpName);
  auto dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", kOpName);
  CHECK(dtype == src_type->dtype_) << kOpName << " dtype kwarg (" << dtype.ToString()
                                   << ") must match src dtype (" << src_type->dtype_.ToString() << ")";
  CheckSupportedAllReduceBuiltinVariant(op_value, dtype, kOpName);
  return args[0]->GetType();
}

// The ring kernel services at most 16 ranks (same limit as
// lower_host_tensor_collectives_pass.cpp's kMaxSupportedRanks).  Enforcing it
// here also covers loop-based host collectives, which have no static device
// list and therefore skip the pass-level check.
static constexpr int64_t kMaxSupportedRingRanks = 16;

TypePtr DeduceBuiltinTensorAllReduceRingType(const std::vector<ExprPtr>& args,
                                             const std::vector<std::pair<std::string, std::any>>& kwargs) {
  constexpr const char* kOpName = "builtin.tensor.allreduce_ring";
  CHECK(args.size() == 2) << kOpName << " requires exactly 2 positional arguments (src, signal), but got "
                          << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << kOpName << " positional argument #" << i << " must not be null";
  }

  auto src_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(src_type) << kOpName << " src must be a DistributedTensor, got " << args[0]->GetType()->TypeName();
  auto signal_type = As<DistributedTensorType>(args[1]->GetType());
  CHECK(signal_type) << kOpName << " signal must be a DistributedTensor, got "
                     << args[1]->GetType()->TypeName();
  CHECK(signal_type->dtype_ == DataType::INT32)
      << kOpName << " signal dtype must be INT32, got " << signal_type->dtype_.ToString();
  CHECK(signal_type->shape_.size() == 2)
      << kOpName << " signal must be rank-2 [2*(NR-1) + 1, NR], got rank " << signal_type->shape_.size();

  auto sig_shape0_const = As<ConstInt>(signal_type->shape_[0]);
  auto sig_shape1_const = As<ConstInt>(signal_type->shape_[1]);
  if (sig_shape1_const && sig_shape1_const->value_ > 0) {
    CHECK(sig_shape1_const->value_ <= kMaxSupportedRingRanks)
        << kOpName << " requires " << kMaxSupportedRingRanks
        << " or fewer ranks (signal shape[1] = " << sig_shape1_const->value_ << ")";
  }
  if (sig_shape0_const && sig_shape1_const && sig_shape1_const->value_ > 0) {
    CHECK(sig_shape0_const->value_ == 2 * (sig_shape1_const->value_ - 1) + 1)
        << kOpName << " signal shape[0] (" << sig_shape0_const->value_
        << ") must equal 2*(NR-1) + 1 = " << 2 * (sig_shape1_const->value_ - 1) + 1
        << " for NR = " << sig_shape1_const->value_;
  }

  // The host builtin ring kernel partitions src into NR balanced, potentially
  // ragged chunks at runtime (chunk r spans [floor(numel*r/NR), floor(numel*(r+1)/NR)))
  // and narrows every TPUT transfer to the chunk's exact extent via the staging
  // tile's valid_shape — no compile-time static-shape or divisibility
  // requirement remains (issue #2242).

  auto op_value = GetRequiredKwarg<int>(kwargs, "op", kOpName);
  auto dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", kOpName);
  CHECK(dtype == src_type->dtype_) << kOpName << " dtype kwarg (" << dtype.ToString()
                                   << ") must match src dtype (" << src_type->dtype_.ToString() << ")";
  CheckSupportedSumFp32BuiltinVariant(op_value, dtype, kOpName);
  return args[0]->GetType();
}

}  // namespace

REGISTER_OP("builtin.tensor.allreduce")
    .set_op_category("DistributedOp")
    .set_description("Internal chip-dispatch builtin for pld.tensor.allreduce.")
    .add_argument("src", "Window-bound DistributedTensor to reduce in place")
    .add_argument("signal", "Window-bound INT32 DistributedTensor signal buffer")
    .set_attr<int>("op")
    .set_attr<DataType>("dtype")
    .set_attr<int>("core_num")
    .no_memory_spec()
    .set_internal_only(true)
    .set_template_dir(":pypto.runtime.builtins.collectives.allreduce")
    // Host-level collective: same read/write shape as the pld.tensor.* form
    // it lowers from — the data window is updated in place and the signal is
    // written by the notify phase and read by the wait phase.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_arg_effect(1, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceBuiltinTensorAllReduceType);

REGISTER_OP("builtin.tensor.allreduce_ring")
    .set_op_category("DistributedOp")
    .set_description("Internal chip-dispatch builtin for pld.tensor.allreduce(mode=\"ring\").")
    .add_argument("src", "Window-bound DistributedTensor to reduce in place")
    .add_argument("signal", "Window-bound INT32 ring signal matrix [2*(NR-1) + 1, NR]")
    .set_attr<int>("op")
    .set_attr<DataType>("dtype")
    .no_memory_spec()
    .set_internal_only(true)
    .set_template_dir(":pypto.runtime.builtins.collectives.allreduce_ring")
    // Host-level collective: same read/write shape as the pld.tensor.* form
    // it lowers from — the data window is updated in place and the signal is
    // written by the notify phase and read by the wait phase.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_arg_effect(1, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceBuiltinTensorAllReduceRingType);

// ============================================================================
// pld.tensor.barrier — cross-rank barrier (notify-all + wait-all)
// ============================================================================

namespace {

TypePtr DeduceTensorBarrierType(const std::vector<ExprPtr>& args,
                                const std::vector<std::pair<std::string, std::any>>& kwargs) {
  (void)kwargs;
  CHECK(args.size() == 1) << "pld.tensor.barrier requires exactly 1 positional argument (signal), but got "
                          << args.size();
  CHECK(args[0]) << "pld.tensor.barrier positional argument #0 must not be null";

  auto signal_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(signal_type) << "pld.tensor.barrier signal must be a DistributedTensor (window-bound), got "
                     << args[0]->GetType()->TypeName();
  CHECK(signal_type->dtype_ == DataType::INT32)
      << "pld.tensor.barrier signal must have INT32 element type (the barrier slot is an int counter), "
         "got dtype "
      << signal_type->dtype_.ToString();

  // Return signal's type — the rebind idiom lets users write
  // ``sig = pld.tensor.barrier(sig)``, matching allreduce.
  return args[0]->GetType();
}

}  // namespace

REGISTER_OP("pld.tensor.barrier")
    .set_description(
        "`signal` is a window-bound INT32 matrix used as the cross-rank synchronisation (one slot "
        "per rank). InCore path: lowered to notify-all/wait-all by LowerCompositeOps. "
        "HOST builtin path: lowered to builtin.tensor.barrier per chip by LowerHostTensorCollectives.")
    .set_op_category("DistributedOp")
    .add_argument("signal", "Window-bound INT32 DistributedTensor used as cross-rank barrier (InOut)")
    .no_memory_spec()
    // Composite collective — signal is written by the notify phase and read by the wait phase.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceTensorBarrierType);

// ============================================================================
// pld.tensor.broadcast — broadcast root rank's data to all ranks
// ============================================================================

namespace {

TypePtr DeduceTensorBroadcastType(const std::vector<ExprPtr>& args,
                                  const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 2) << "pld.tensor.broadcast requires exactly 2 positional arguments "
                             "(target, signal), but got "
                          << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << "pld.tensor.broadcast positional argument #" << i << " must not be null";
  }

  auto target_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(target_type) << "pld.tensor.broadcast target must be a DistributedTensor (window-bound), got "
                     << args[0]->GetType()->TypeName();

  auto signal_type = As<DistributedTensorType>(args[1]->GetType());
  CHECK(signal_type) << "pld.tensor.broadcast signal must be a DistributedTensor (window-bound), got "
                     << args[1]->GetType()->TypeName();
  CHECK(signal_type->dtype_ == DataType::INT32)
      << "pld.tensor.broadcast signal must have INT32 element type, got dtype "
      << signal_type->dtype_.ToString();

  // Validate root kwarg.
  auto root_value = GetRequiredKwarg<int>(kwargs, "root", "pld.tensor.broadcast");
  CHECK(root_value >= 0) << "pld.tensor.broadcast root rank must be non-negative, got " << root_value;

  auto core_num = GetKwargOr<int>(kwargs, "core_num", 1);
  CHECK(core_num > 0) << "pld.tensor.broadcast core_num must be positive, got " << core_num;

  // Result type: same as target (in-place rebind — every rank's slot now
  // holds root's data).
  return args[0]->GetType();
}

}  // namespace

REGISTER_OP("pld.tensor.broadcast")
    .set_description(
        "Broadcast: replicate root rank's window-bound data to every rank in the comm group. "
        "`target` is a window-bound DistributedTensor (each rank writes its own data before the "
        "call; root's data is read and replicated by all non-root ranks). `signal` is a "
        "window-bound INT32 matrix used as the cross-rank barrier. `root` (int kwarg) selects "
        "the source rank. `core_num` (int kwarg, default 1) is the number of AIV blocks used by "
        "a HOST builtin broadcast (RFC #2521 plan 85/B6b, mirroring allreduce's #2160 multicore); "
        "InCore calls must keep this at 1. InCore path: lowered to notify-all/wait-all + "
        "remote_load from root by LowerCompositeOps. HOST builtin path: lowered to "
        "builtin.tensor.broadcast per chip by LowerHostTensorCollectives.")
    .set_op_category("DistributedOp")
    .add_argument("target", "Window-bound DistributedTensor (InOut)")
    .add_argument("signal", "Window-bound INT32 DistributedTensor used as cross-rank barrier (InOut)")
    .set_attr<int>("root")
    .set_attr<int>("core_num")
    .no_memory_spec()
    // Composite collective — target is read on the root and written on every rank; signal is notify+wait.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_arg_effect(1, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceTensorBroadcastType);

// ============================================================================
// pld.tensor.allgather — gather data from all ranks (unified 3-arg: HOST builtin or InCore composite)
// ============================================================================

namespace {

// Dimension pairs that must agree at runtime (e.g. two windows' NR extents)
// may be two structurally distinct IR nodes for the same value — each
// commonly sourced from its own pld.world_size() call in the HOST builtin
// path. Enforce equality only when both are statically known (ConstInt);
// otherwise trust the runtime rather than comparing structurally.
void CheckDimAgreesIfStatic(const ExprPtr& lhs, const ExprPtr& rhs, const std::string& op_name,
                            const char* lhs_desc, const char* rhs_desc) {
  auto lhs_const = As<ConstInt>(lhs);
  auto rhs_const = As<ConstInt>(rhs);
  if (lhs_const && rhs_const) {
    CHECK(lhs_const->value_ == rhs_const->value_)
        << op_name << " " << lhs_desc << " first dimension (" << lhs_const->value_ << ") must equal "
        << rhs_desc << " first dimension (" << rhs_const->value_ << ")";
  }
}

TypePtr DeduceTensorAllGatherType(const std::vector<ExprPtr>& args,
                                  const std::vector<std::pair<std::string, std::any>>& kwargs) {
  const auto engine =
      static_cast<CommEngine>(GetKwargOr<int>(kwargs, "engine", static_cast<int>(CommEngine::kDefault)));
  CHECK(engine == CommEngine::kDefault || engine == CommEngine::kCCU)
      << "pld.tensor.allgather engine must be CommEngine.Default or CommEngine.CCU, got "
      << static_cast<int>(engine);
  CHECK(args.size() == 3) << "pld.tensor.allgather requires exactly 3 args (input, target, signal), but got "
                          << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << "pld.tensor.allgather positional argument #" << i << " must not be null";
  }

  // Unified 3-arg contract for both paths: allgather(input, target, signal).
  //   arg[0] input  — this rank's single chunk, always [1, SIZE]. InCore: plain
  //                   Tensor. HOST: a [1, SIZE] DistributedTensor staging window.
  //                   HOST vs InCore is a function-context property, not an
  //                   arg[0]-type property, so the deducer accepts either kind
  //                   and defers path-specific validation to the lowering passes.
  //   arg[1] target — DistributedTensor [NR, SIZE] window (push target + result).
  //   arg[2] signal — DistributedTensor INT32 cross-rank barrier.
  // input and target must be different buffers — aliasing them is a
  // cross-process data race (same constraint as all_to_all).
  CHECK(args[0].get() != args[1].get())
      << "pld.tensor.allgather input and target must be different buffers, but the same "
         "expression was passed for both";

  auto input_type = AsTensorTypeLike(args[0]->GetType());
  CHECK(input_type) << "pld.tensor.allgather input must be a Tensor or DistributedTensor, got "
                    << args[0]->GetType()->TypeName();
  CHECK(input_type->shape_.size() == 2)
      << "pld.tensor.allgather input must be 2D [1, SIZE] (this rank's single chunk), got "
      << input_type->shape_.size() << " dims";
  if (auto input_rows = As<ConstInt>(input_type->shape_[0])) {
    CHECK(input_rows->value_ == 1)
        << "pld.tensor.allgather input must be [1, SIZE] (this rank's single chunk), got first dim "
        << input_rows->value_;
  }

  auto target_type = As<DistributedTensorType>(args[1]->GetType());
  CHECK(target_type) << "pld.tensor.allgather target must be a DistributedTensor (window-bound), got "
                     << args[1]->GetType()->TypeName();
  CHECK(target_type->shape_.size() == 2)
      << "pld.tensor.allgather target must be 2D [NR, SIZE], got " << target_type->shape_.size() << " dims";
  CHECK(target_type->dtype_ == input_type->dtype_)
      << "pld.tensor.allgather target dtype " << target_type->dtype_.ToString() << " must match input dtype "
      << input_type->dtype_.ToString();
  // Dim 1 (SIZE) is always a plain literal shared by input and target.
  CHECK(AreExprsEqual(target_type->shape_[1], input_type->shape_[1]))
      << "pld.tensor.allgather target SIZE must equal input SIZE";

  auto signal_type = As<DistributedTensorType>(args[2]->GetType());
  CHECK(signal_type) << "pld.tensor.allgather signal must be a DistributedTensor (window-bound), got "
                     << args[2]->GetType()->TypeName();
  CHECK(signal_type->dtype_ == DataType::INT32)
      << "pld.tensor.allgather signal must have INT32 element type, got dtype "
      << signal_type->dtype_.ToString();
  // accept rank-1 [NR] or rank-2 [NR, signal_stride] with
  // signal_stride >= 1. The lowering's validate hook enforces
  // signal_stride >= core_num via CheckMulticoreHostCollectiveCapacity.
  CHECK(signal_type->shape_.size() == 1 || signal_type->shape_.size() == 2)
      << "pld.tensor.allgather signal must be 1D [NR] or 2D [NR, signal_stride], got "
      << signal_type->shape_.size() << " dims";
  if (signal_type->shape_.size() == 2) {
    auto signal_dim1 = As<ConstInt>(signal_type->shape_[1]);
    CHECK(signal_dim1 && signal_dim1->value_ >= 1)
        << "pld.tensor.allgather signal second dimension must be a positive constant, got "
        << (signal_dim1 ? std::to_string(signal_dim1->value_) : "<dynamic>");
  }
  // The notify/wait barrier indexes `signal` per rank (0..NR-1), so its first
  // dimension must equal target's NR.  Two windows commonly source NR from
  // separate pld.world_size() nodes, so only enforce when both are static.
  CheckDimAgreesIfStatic(signal_type->shape_[0], target_type->shape_[0], "pld.tensor.allgather", "signal",
                         "target");

  // optional core_num attr (HOST builtin AIV block count).
  // Default 1 for direct-IR callers who don't pass it (same convention as
  // broadcast / reduce_scatter).
  auto core_num = GetKwargOr<int>(kwargs, "core_num", 1);
  CHECK(core_num > 0) << "pld.tensor.allgather core_num must be positive, got " << core_num;

  // Return target in-place (window-as-result).
  return target_type;
}

}  // namespace

REGISTER_OP("pld.tensor.allgather")
    .set_description(
        "All-gather: gather data from all ranks.  Unified 3-arg push-based API "
        "`pld.tensor.allgather(input, target, signal)`.  `input` is this rank's "
        "single [1, SIZE] chunk (plain Tensor on the InCore path, a [1, SIZE] "
        "staging window on the HOST path); `target` is a window-bound "
        "DistributedTensor[NR, SIZE] that receives the gathered result in-place "
        "— after the barrier `target[src, :]` holds the chunk from rank `src`; "
        "`signal` is a window-bound INT32 barrier tensor.  `core_num` (int "
        "kwarg, default 1) is the number of AIV blocks used by a HOST builtin "
        "allgather (with per-destination-slice "
        "partition instead of tile-range partition); InCore calls must keep "
        "this at 1.  "
        "InCore is lowered by LowerCompositeOps into a push decomposition "
        "(pld.tile.put this rank's chunk into every peer's `target` + "
        "notify-all/wait-all); HOST is lowered by LowerHostTensorCollectives to "
        "builtin.tensor.allgather per chip (in-kernel TPUT push + barrier).  "
        "Returns `target` in-place; the composite Call never survives lowering.")
    .set_op_category("DistributedOp")
    .add_argument("input",
                  "This rank's single chunk — [1, SIZE] Tensor (InCore) or [1, SIZE] staging "
                  "window (HOST) (Input)")
    .add_argument("target", "Window-bound DistributedTensor[NR, SIZE] — gathered result in-place (InOut)")
    .add_argument("signal", "Window-bound INT32 DistributedTensor used as cross-rank barrier (InOut)")
    .set_attr<int>("engine")
    .set_attr<int>("core_num")
    .no_memory_spec()
    // notify+wait.
    // Composite collective — the data destination is overwritten, not updated:
    // the lowering only pushes into it (`pld.tile.put`) and never loads from it,
    // so nothing moves into the kernel through it. Declaring `ReadWrite` here
    // would make the enclosing parameter `InOut`, stage the buffer host->device
    // and invent a dependency on its incoming content. The signal is genuinely
    // both: written by the notify phase and read by the wait phase.
    .set_arg_effect(1, ArgEffect::Write)
    .set_arg_effect(2, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceTensorAllGatherType);

// ============================================================================
// pld.tensor.all_to_all — symmetric all-to-all (3-arg push-based InCore composite)
// ============================================================================

namespace {

TypePtr DeduceTensorAllToAllType(const std::vector<ExprPtr>& args,
                                 const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 3)
      << "pld.tensor.all_to_all requires 3 args (input, target, signal) for InCore composite, but got "
      << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << "pld.tensor.all_to_all positional argument #" << i << " must not be null";
  }
  // input and target must be different windows — aliasing them is a
  // cross-process data race (see kernel.cpp.in for the full explanation).
  // This catches the same-expression case; two distinct pld.window(...)
  // calls over the same underlying alloc aren't detectable here (window
  // identity isn't materialized until MaterializeCommDomainScopes).
  CHECK(args[0].get() != args[1].get())
      << "pld.tensor.all_to_all input and target must be different windows, but the same "
         "expression was passed for both";

  // 3-arg push-based composite or HOST builtin path.
  // input may be plain Tensor (InCore) or DistributedTensor (HOST window-sourced).
  auto input_type = AsTensorTypeLike(args[0]->GetType());
  CHECK(input_type) << "pld.tensor.all_to_all input must be a Tensor or DistributedTensor, got "
                    << args[0]->GetType()->TypeName();
  CHECK(input_type->shape_.size() == 2)
      << "pld.tensor.all_to_all input must be 2D [NR, SIZE], got " << input_type->shape_.size() << " dims";

  auto target_type = As<DistributedTensorType>(args[1]->GetType());
  CHECK(target_type) << "pld.tensor.all_to_all target must be a DistributedTensor (window-bound), got "
                     << args[1]->GetType()->TypeName();
  CHECK(target_type->shape_.size() == 2)
      << "pld.tensor.all_to_all target must be 2D [NR, SIZE], got " << target_type->shape_.size() << " dims";
  CHECK(target_type->shape_.size() == input_type->shape_.size())
      << "pld.tensor.all_to_all target rank must match input rank, got " << target_type->shape_.size()
      << " vs " << input_type->shape_.size();
  // Dim 0 (NR): input and target are two separate windows (the HOST builtin
  // path requires different buffers — see kernel.cpp.in), so their NR extent
  // is commonly two distinct pld.world_size() IR nodes. Dim 1 (SIZE) is
  // always a plain literal, so keep it a strict structural check.
  CheckDimAgreesIfStatic(target_type->shape_[0], input_type->shape_[0], "pld.tensor.all_to_all", "target",
                         "input");
  CHECK(AreExprsEqual(target_type->shape_[1], input_type->shape_[1]))
      << "pld.tensor.all_to_all target shape must equal input shape";
  CHECK(target_type->dtype_ == input_type->dtype_)
      << "pld.tensor.all_to_all target dtype " << target_type->dtype_.ToString() << " must match input dtype "
      << input_type->dtype_.ToString();

  auto signal_type = As<DistributedTensorType>(args[2]->GetType());
  CHECK(signal_type) << "pld.tensor.all_to_all signal must be a DistributedTensor (window-bound), got "
                     << args[2]->GetType()->TypeName();
  CHECK(signal_type->dtype_ == DataType::INT32)
      << "pld.tensor.all_to_all signal must have INT32 element type, got dtype "
      << signal_type->dtype_.ToString();
  // same signal shape contract as allgather above.
  CHECK(signal_type->shape_.size() == 1 || signal_type->shape_.size() == 2)
      << "pld.tensor.all_to_all signal must be 1D [NR] or 2D [NR, signal_stride], got "
      << signal_type->shape_.size() << " dims";
  if (signal_type->shape_.size() == 2) {
    auto signal_dim1 = As<ConstInt>(signal_type->shape_[1]);
    CHECK(signal_dim1 && signal_dim1->value_ >= 1)
        << "pld.tensor.all_to_all signal second dimension must be a positive constant, got "
        << (signal_dim1 ? std::to_string(signal_dim1->value_) : "<dynamic>");
  }
  CheckDimAgreesIfStatic(signal_type->shape_[0], input_type->shape_[0], "pld.tensor.all_to_all", "signal",
                         "input");

  // optional core_num attr (HOST builtin AIV block count).
  // Default 1 for direct-IR callers who don't pass it (same convention as
  // broadcast / reduce_scatter).
  auto core_num = GetKwargOr<int>(kwargs, "core_num", 1);
  CHECK(core_num > 0) << "pld.tensor.all_to_all core_num must be positive, got " << core_num;

  // Return target in-place (window-as-result, same idiom as reduce_scatter / broadcast).
  return target_type;
}

}  // namespace

REGISTER_OP("pld.tensor.all_to_all")
    .set_description(
        "All-to-all: symmetric personalized exchange.  Every rank pushes its "
        "per-destination chunks directly to every peer's window via "
        "``pld.tensor.put`` (TPUT), then synchronises with a notify/wait "
        "barrier.  ``input`` is a Tensor [NR, SIZE] where ``input[dest, :]`` "
        "is the chunk destined for rank ``dest``.  ``target`` is a "
        "window-bound DistributedTensor [NR, SIZE] that receives the result "
        "in-place — after the barrier ``target[src, :]`` holds the chunk "
        "received from rank ``src``.  ``signal`` is a window-bound INT32 "
        "barrier tensor.  ``core_num`` (int kwarg, default 1) is the number of "
        "AIV blocks used by a HOST builtin all_to_all (with "
        "per-destination-slice partition); InCore calls must keep this at 1.  "
        "Lowered by LowerCompositeOps into a 2-phase push "
        "decomposition (push → barrier → return target).")
    .set_op_category("DistributedOp")
    .add_argument("input", "Plain Tensor [NR, SIZE] with per-destination chunks (Input)")
    .add_argument("target",
                  "Window-bound DistributedTensor [NR, SIZE] — receives the result in-place (InOut)")
    .add_argument("signal", "Window-bound INT32 DistributedTensor used as cross-rank barrier (InOut)")
    .set_attr<int>("core_num")
    .no_memory_spec()
    // is notify+wait.
    // Composite collective — the data destination is overwritten, not updated:
    // the lowering only pushes into it (`pld.tile.put`) and never loads from it,
    // so nothing moves into the kernel through it. Declaring `ReadWrite` here
    // would make the enclosing parameter `InOut`, stage the buffer host->device
    // and invent a dependency on its incoming content. The signal is genuinely
    // both: written by the notify phase and read by the wait phase.
    .set_arg_effect(1, ArgEffect::Write)
    .set_arg_effect(2, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceTensorAllToAllType);

// ============================================================================
// pld.tensor.all_to_all_v — variable-size all-to-all (5-arg InCore composite)
// ============================================================================

namespace {

/// Reject an `all_to_all_v` operand view that is *provably* not a packed
/// row-major buffer.
///
/// Every operand is addressed with flat element arithmetic, not through its
/// declared strides: the payload as `dest * MAX_RECV * SIZE + ...`, and the
/// control operands as `send_counts_base[dest]`, `signal_base + peer` and
/// `recv_counts_base + my_rank`. A strided, transposed or partial view would
/// therefore silently read the wrong count or wait on the wrong signal cell —
/// so all five are checked, not just the two payload buffers. A view is
/// rejected only when the mismatch is decidable at compile time: a non-ND
/// layout, a `valid_shape` statically smaller than the shape, or a static
/// stride vector that differs from the packed row-major one. Dynamic extents
/// are left to the runtime contract.
void CheckStaticContiguousPayload(const TensorTypePtr& type, const char* role) {
  if (!type->tensor_view_.has_value()) return;  // no view => packed by construction
  const auto& view = *type->tensor_view_;
  CHECK(view.layout == TensorLayout::ND)
      << "pld.tensor.all_to_all_v " << role
      << " must be a packed row-major (ND) view; a blocked/NZ layout cannot be addressed with the "
         "flat element arithmetic both lowering rails use";
  for (size_t i = 0; i < view.valid_shape.size() && i < type->shape_.size(); ++i) {
    auto valid = As<ConstInt>(view.valid_shape[i]);
    auto extent = As<ConstInt>(type->shape_[i]);
    if (!valid || !extent) continue;
    CHECK(valid->value_ == extent->value_)
        << "pld.tensor.all_to_all_v " << role << " must be a full, packed view; dim " << i
        << " has valid_shape " << valid->value_ << " < shape " << extent->value_
        << ", so the payload is not contiguous";
  }
  if (view.stride.empty()) return;
  if (view.stride.size() != type->shape_.size()) return;
  // Packed row-major strides, computed right to left. Bail out (rather than
  // reject) as soon as a dynamic extent makes the expected stride unknown.
  int64_t expected = 1;
  for (size_t i = type->shape_.size(); i-- > 0;) {
    auto actual = As<ConstInt>(view.stride[i]);
    if (!actual) return;
    CHECK(actual->value_ == expected)
        << "pld.tensor.all_to_all_v " << role << " must be a packed row-major contiguous view; dim " << i
        << " has stride " << actual->value_ << ", expected " << expected;
    auto extent = As<ConstInt>(type->shape_[i]);
    if (!extent) return;
    expected *= extent->value_;
  }
}

// The documented all_to_all_v contract for core_num is `int | Scalar[INDEX]`:
// the argument's type must be an integer Scalar. A float-typed scalar would
// otherwise be forwarded verbatim to the entry by the builtin dispatch, and a
// tensor-typed one would surface only as an INTERNAL_CHECK deep inside codegen
// rather than as a user-facing diagnostic. Both the public op and the builtin
// share this check so the two rails cannot drift apart.
//
// The predicate is IsInt() rather than IsIndexLike(): an INT32 Scalar handle is
// accepted today and narrowing to INDEX-only would reject working programs.
// Compare pld.*.remote_store, whose `peer` deliberately takes the looser
// IsA<ScalarType> because dtype narrowing is codegen's job.
void CheckAllToAllVCoreNumType(const ExprPtr& core_num, const char* op_name) {
  auto core_num_scalar = As<ScalarType>(core_num->GetType());
  CHECK(core_num_scalar && core_num_scalar->dtype_.IsInt())
      << op_name << " core_num must be an integer Scalar, got " << core_num->GetType()->TypeName();
  if (auto core_num_const = As<ConstInt>(core_num)) {
    CHECK(core_num_const->value_ > 0)
        << op_name << " core_num must be positive, got " << core_num_const->value_;
  }
}

TypePtr DeduceTensorAllToAllVTypeImpl(const std::vector<ExprPtr>& args,
                                      const std::vector<std::pair<std::string, std::any>>& kwargs,
                                      bool indexed) {
  // core_num is the 6th *operand*, never a kwarg. The op used to declare it as
  // `.set_attr<int>("core_num")`; a caller passing it that way would be silently
  // ignored here while lowering read the operand, and the printer would emit
  // `core_num=` twice (once for the operand, once for the attr) producing IR that
  // cannot be re-parsed. Rejecting the schema alone is not enough: ValidateKwargs
  // is skipped for an op with no declared attrs, so the check belongs here.
  for (const auto& [key, value] : kwargs) {
    (void)value;
    CHECK(key != "core_num") << "pld.tensor.all_to_all_v does not accept a 'core_num' keyword "
                                "argument; pass it as the 6th positional operand "
                                "(int | Scalar[INDEX])";
  }
  CHECK(args.size() == (indexed ? 7 : 6))
      << (indexed ? "indexed_all_to_all_v requires 7 operands, got " : "all_to_all_v requires 6 args, got ")
      << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << "pld.tensor.all_to_all_v positional argument #" << i << " must not be null";
  }

  // core_num is the requested AIV block *limit* L for the managed CHIP/L2 or
  // HOST rail — a maximum, not a promise; the admitted block count B is
  // computed at the entry (CalAllToAllVBlocks). It is now a genuine argument
  // (a Scalar[INDEX] Expr), not a compile-time-only kwarg, so a fully dynamic
  // request can flow through IR: only a statically-known ConstInt is
  // range-checked here, exactly as no other dynamic scalar argument in this
  // op (e.g. send_counts' runtime values) is compile-time-checked either. A
  // dynamic core_num's positivity is validated at the runtime entry instead.
  // The InCore composite rail requires a compile-time core_num == 1;
  // LowerCompositeOps enforces that, so this deducer only rejects a
  // statically-provable non-positive value no rail could ever honour.
  CheckAllToAllVCoreNumType(args.back(), "pld.tensor.all_to_all_v");

  // input: flattened send buffer [NR*MAX_RECV, SIZE] — Tensor or DistributedTensor
  // (same Tensor-like contract as symmetric all_to_all / send_counts).
  auto input_type = AsTensorTypeLike(args[0]->GetType());
  CHECK(input_type) << "pld.tensor.all_to_all_v input must be a Tensor or DistributedTensor, got "
                    << args[0]->GetType()->TypeName();
  CHECK(input_type->shape_.size() == 2)
      << "pld.tensor.all_to_all_v input must be 2D [NR*MAX_RECV, SIZE], got " << input_type->shape_.size()
      << " dims";

  // target: DistributedTensor [NR*MAX_RECV, SIZE] — flat 2D for pld.tile.put compatibility
  auto target_type = As<DistributedTensorType>(args[1]->GetType());
  CHECK(target_type) << "pld.tensor.all_to_all_v target must be a DistributedTensor (window-bound), got "
                     << args[1]->GetType()->TypeName();
  CHECK(target_type->shape_.size() == 2)
      << "pld.tensor.all_to_all_v target must be 2D [NR*MAX_RECV, SIZE], got " << target_type->shape_.size()
      << " dims";
  // Dim 0 (NR*MAX_RECV): must agree when both are static; dim 1 (SIZE) is a
  // literal, so use a strict structural check (same pattern as symmetric all_to_all).
  if (!indexed) {
    CheckDimAgreesIfStatic(target_type->shape_[0], input_type->shape_[0], "pld.tensor.all_to_all_v", "target",
                           "input");
  }
  CHECK(AreExprsEqual(target_type->shape_[1], input_type->shape_[1]))
      << "pld.tensor.all_to_all_v target SIZE must equal input SIZE";
  CHECK(target_type->dtype_ == input_type->dtype_)
      << "pld.tensor.all_to_all_v target dtype " << target_type->dtype_.ToString()
      << " must match input dtype " << input_type->dtype_.ToString();

  // Buffer contract: both payload buffers are addressed by flat element
  // arithmetic, and `input` is read while `target` is written by incoming
  // pushes, so a provably strided view is rejected here rather than silently
  // moving the wrong bytes at runtime.
  //
  // The aliasing guard below is deliberately narrow. Deduction runs when the
  // Call is built, long before MaterializeCommDomainScopes (pass 45) binds
  // `DistributedTensorType::window_buffer_`, so for a DSL program only the
  // operand-identity test can fire: it catches `input` and `target` being the
  // *same expression*, not two `pld.window()` views of one allocation. The
  // window-buffer comparison after it is a defence for IR whose back-reference
  // is already bound (hand-built, or rebuilt after that pass).
  //
  // Whole-allocation distinctness is a HOST-rail guarantee only:
  // LowerHostTensorCollectives resolves every operand back to its WindowBuffer
  // — it can, because the `pld.window(...)` calls live in the same host_orch
  // body — and runs CheckPairwiseDistinctWindows over all five. The InCore and
  // CHIP/L2 rails receive the operands as enclosing-function parameters and
  // have no such provenance, so there the contract is the caller's to keep.
  CheckStaticContiguousPayload(input_type, "input");
  CheckStaticContiguousPayload(target_type, "target");
  CHECK(args[0].get() != args[1].get())
      << "pld.tensor.all_to_all_v input and target must be two distinct buffers; in-place reuse races "
         "this rank's outgoing reads against incoming peer pushes";
  auto input_dist_type = As<DistributedTensorType>(args[0]->GetType());
  if (input_dist_type && input_dist_type->window_buffer_.has_value() &&
      target_type->window_buffer_.has_value()) {
    CHECK(input_dist_type->window_buffer_->get() != target_type->window_buffer_->get())
        << "pld.tensor.all_to_all_v input and target must be views of two distinct window buffers, got "
           "two views of '"
        << (*target_type->window_buffer_)->name_hint_ << "'";
  }

  // signal: DistributedTensor INT32 [NR, S] — barrier only (S is the
  // block-aware barrier's per-block lane count K2; any positive
  // compile-time constant is accepted, same as builtin.tensor.allreduce's own
  // already-general check). Counts never ride this signal: each rank pulls a
  // scalar word per peer from those peers' send_counts windows (see the
  // send_counts comment below).
  auto signal_type = As<DistributedTensorType>(args[2]->GetType());
  CHECK(signal_type) << "pld.tensor.all_to_all_v signal must be a DistributedTensor (window-bound), got "
                     << args[2]->GetType()->TypeName();
  CHECK(signal_type->dtype_ == DataType::INT32)
      << "pld.tensor.all_to_all_v signal must have INT32 element type, got dtype "
      << signal_type->dtype_.ToString();
  CHECK(signal_type->shape_.size() == 2)
      << "pld.tensor.all_to_all_v signal must be 2D [NR, S], got " << signal_type->shape_.size() << " dims";
  {
    auto signal_dim1 = As<ConstInt>(signal_type->shape_[1]);
    CHECK(signal_dim1 && signal_dim1->value_ > 0)
        << "pld.tensor.all_to_all_v signal second dimension (S, signal stride) must be a positive "
           "compile-time constant, got "
        << (signal_dim1 ? std::to_string(signal_dim1->value_) : "<dynamic>");
  }

  // MAX_RECV = target[0] / signal[0] (deducer-enforced compile-time
  // constants; both dims must be static).
  auto target_dim0 = As<ConstInt>(target_type->shape_[0]);
  CHECK(target_dim0) << "pld.tensor.all_to_all_v target dim 0 (NR*MAX_RECV) must be a compile-time constant";
  auto signal_dim0 = As<ConstInt>(signal_type->shape_[0]);
  CHECK(signal_dim0) << "pld.tensor.all_to_all_v signal dim 0 (NR) must be a compile-time constant";
  CHECK(signal_dim0->value_ > 0) << "pld.tensor.all_to_all_v signal dim 0 (NR) must be positive, got "
                                 << signal_dim0->value_;
  CHECK(target_dim0->value_ % signal_dim0->value_ == 0)
      << "pld.tensor.all_to_all_v signal dim 0 (" << signal_dim0->value_ << ") must divide target dim 0 ("
      << target_dim0->value_ << ")";

  if (indexed) {
    CheckSupportedAllToAllVBuiltinVariant(input_type->dtype_, "indexed_all_to_all_v");
    auto index_type = AsTensorTypeLike(args[5]->GetType());
    CHECK(index_type && index_type->dtype_ == DataType::INT32 && index_type->shape_.size() == 2)
        << "indexed_all_to_all_v index must be INT32 [P, C]";
    auto p = As<ConstInt>(index_type->shape_[0]);
    auto c = As<ConstInt>(index_type->shape_[1]);
    auto n = As<ConstInt>(input_type->shape_[0]);
    auto h = As<ConstInt>(input_type->shape_[1]);
    CHECK(p && c && p->value_ == signal_dim0->value_ && c->value_ > 0 && c->value_ <= INT32_MAX &&
          c->value_ == target_dim0->value_ / signal_dim0->value_)
        << "indexed_all_to_all_v index must have static shape [P, target.rows / P], C in [1, INT32_MAX]";
    CHECK(n && n->value_ > 0 && n->value_ <= INT32_MAX && h && h->value_ > 0 &&
          h->value_ <= static_cast<int64_t>(UINT32_MAX / input_type->dtype_.GetByte()))
        << "indexed_all_to_all_v requires static positive input [Nmax, H], Nmax <= INT32_MAX and row bytes "
           "<= UINT32_MAX";
    CheckStaticContiguousPayload(index_type, "index");
    for (size_t i = 0; i < 5; ++i) {
      CHECK(args[5].get() != args[i].get()) << "indexed_all_to_all_v index must not alias another operand";
    }
    // Barrier updates and receive-count stores must not overwrite send counts
    // or each other. Provenance of distinct L2 parameters remains caller-owned.
    constexpr const char* kControlNames[] = {"signal", "send_counts", "recv_counts"};
    for (size_t i = 2; i < 5; ++i) {
      for (size_t j = i + 1; j < 5; ++j) {
        CHECK_SPAN(args[i].get() != args[j].get(), args[j]->span_)
            << "indexed_all_to_all_v " << kControlNames[i - 2] << " and " << kControlNames[j - 2]
            << " must be distinct buffers";
      }
    }
  }

  // send_counts: per-destination row counts, read at runtime by the lowering
  // (``tensor.read``) and used for two distinct things — it sizes the TPUT
  // transfer extent (so only the payload crosses the wire, not the full
  // MAX_RECV capacity) and it is published to the peer as recv_counts (so the
  // receiver knows which rows are valid).  Tensor-like so counts that live in a
  // window (e.g. published by a preceding exchange) are accepted too.
  auto counts_type = AsTensorTypeLike(args[3]->GetType());
  CHECK(counts_type) << "pld.tensor.all_to_all_v send_counts must be a Tensor or DistributedTensor, got "
                     << args[3]->GetType()->TypeName();
  CHECK(counts_type->dtype_ == DataType::INT32)
      << "pld.tensor.all_to_all_v send_counts must have INT32 element type, got dtype "
      << counts_type->dtype_.ToString();
  CHECK(counts_type->shape_.size() == 1 || counts_type->shape_.size() == 2)
      << "pld.tensor.all_to_all_v send_counts must be 1D [NR] or 2D [NR, 1], got "
      << counts_type->shape_.size() << " dims";
  if (counts_type->shape_.size() == 2) {
    auto counts_dim1 = As<ConstInt>(counts_type->shape_[1]);
    CHECK(counts_dim1 && counts_dim1->value_ == 1)
        << "pld.tensor.all_to_all_v send_counts second dimension must be 1, got "
        << (counts_dim1 ? std::to_string(counts_dim1->value_) : "<dynamic>");
  }
  auto counts_dim0 = As<ConstInt>(counts_type->shape_[0]);
  CHECK(counts_dim0) << "pld.tensor.all_to_all_v send_counts dim 0 (NR) must be a compile-time constant";
  CHECK(counts_dim0->value_ == signal_dim0->value_)
      << "pld.tensor.all_to_all_v send_counts dim 0 (" << counts_dim0->value_
      << ") must equal signal dim 0 (NR = " << signal_dim0->value_ << ")";

  // recv_counts: window where this rank stores how many rows each source sent
  // to it (MPI_Alltoallv recvcounts).  Same 2D [NR, 1] INT32 layout as
  // ``signal``.  After Barrier A ``recv_counts[src, 0]`` lets the receiver
  // skip the unwritten holes at the tail of each source's MAX_RECV slot.  The
  // hand-written builtin kernel fills it by pulling ONE scalar word per peer
  // from that peer's own ``send_counts`` window (non-cacheable ld_dev read,
  // clamped reader-side). The InCore composite rail atomically resets each
  // receiver's own counts, rendezvous-barriers, then publishes the clamped
  // count with AtomicAdd into every peer's recv_counts[my_rank, 0]. A second
  // barrier completes the exchange. Using atomics for both phases prevents
  // cache-line write-back from clobbering adjacent count or signal cells.
  // The indexed L2 kernel only writes receive counts locally, so it can
  // accept an ordinary Tensor.
  auto recv_type = AsTensorTypeLike(args[4]->GetType());
  CHECK(recv_type && (indexed || As<DistributedTensorType>(args[4]->GetType())))
      << (indexed ? "indexed_all_to_all_v recv_counts must be a Tensor or DistributedTensor, got "
                  : "pld.tensor.all_to_all_v recv_counts must be a DistributedTensor (window-bound), got ")
      << args[4]->GetType()->TypeName();
  CHECK(recv_type->dtype_ == DataType::INT32)
      << "pld.tensor.all_to_all_v recv_counts must have INT32 element type, got dtype "
      << recv_type->dtype_.ToString();
  CHECK(recv_type->shape_.size() == 2) << "pld.tensor.all_to_all_v recv_counts must be 2D [NR, 1], got "
                                       << recv_type->shape_.size() << " dims";
  {
    auto recv_dim1 = As<ConstInt>(recv_type->shape_[1]);
    CHECK(recv_dim1 && recv_dim1->value_ == 1)
        << "pld.tensor.all_to_all_v recv_counts second dimension must be 1, got "
        << (recv_dim1 ? std::to_string(recv_dim1->value_) : "<dynamic>");
  }
  auto recv_dim0 = As<ConstInt>(recv_type->shape_[0]);
  CHECK(recv_dim0) << "pld.tensor.all_to_all_v recv_counts dim 0 (NR) must be a compile-time constant";
  CHECK(recv_dim0->value_ == signal_dim0->value_)
      << "pld.tensor.all_to_all_v recv_counts dim 0 (" << recv_dim0->value_
      << ") must equal signal dim 0 (NR = " << signal_dim0->value_ << ")";

  // The control operands are indexed just as flatly as the payload, so they
  // are held to the same packed-view contract.
  CheckStaticContiguousPayload(signal_type, "signal");
  CheckStaticContiguousPayload(counts_type, "send_counts");
  CheckStaticContiguousPayload(recv_type, "recv_counts");

  // Window-as-result: return target
  return target_type;
}

TypePtr DeduceTensorAllToAllVType(const std::vector<ExprPtr>& args,
                                  const std::vector<std::pair<std::string, std::any>>& kwargs) {
  return DeduceTensorAllToAllVTypeImpl(args, kwargs, false);
}

TypePtr DeduceIndexedAllToAllVType(const std::vector<ExprPtr>& args,
                                   const std::vector<std::pair<std::string, std::any>>& kwargs) {
  return DeduceTensorAllToAllVTypeImpl(args, kwargs, true);
}

}  // namespace

REGISTER_OP("pld.tensor.all_to_all_v")
    .set_description(
        "All-to-all: variable-size personalized exchange (push-based, "
        "window-as-result).  Each rank pushes ``rows = clamp(send_counts[dest], "
        "0, MAX_RECV)`` rows to each peer via ``pld.tile.put``, into a 2D "
        "staging window [NR*MAX_RECV, SIZE] addressed with flat row-index "
        "arithmetic ``dest*MAX_RECV+r``; MAX_RECV is the compile-time per-peer "
        "capacity.  The transfer extent is the runtime count ``[rows, SIZE]``, "
        "so only the payload crosses the wire — rows past the transfer extent "
        "in the receiver's capacity slot are left unwritten, never filled with "
        "the sender's surplus.  Those bytes are UNINITIALISED and may decode as "
        "NaN/Inf, unlike the finite FP32 surplus the old full-capacity push left "
        "there: trim to ``recv_counts`` BEFORE computing over the capacity "
        "block, or NaN propagates into otherwise-valid rows.  The receive-side count "
        "vector (MPI_Alltoallv recvcounts) lands in ``recv_counts[src, 0]``, "
        "identifying how many rows are logically valid, so the receiver skips the "
        "rest: the hand-written builtin kernel pulls ONE scalar word per peer from "
        "that peer's own ``send_counts`` window after BARRIER A (a non-cacheable "
        "read) and clamps the value reader-side, while the InCore composite rail "
        "atomically resets receiver-owned counts, rendezvous-barriers, then publishes "
        "the clamped count into peer ``dest``'s ``recv_counts[my_rank, 0]`` via "
        "``pld.system.notify`` (AtomicAdd) before a completion barrier.  "
        "Returns the target window so the caller can read back via "
        "``tile.load`` — same pattern as the symmetric "
        "``pld.tensor.all_to_all`` intrinsic.")
    .set_op_category("DistributedOp")
    .add_argument("input",
                  "Tensor or DistributedTensor [NR*MAX_RECV, SIZE] with per-destination chunks (Input)")
    .add_argument("target",
                  "Window-bound DistributedTensor [NR*MAX_RECV, SIZE] — staging area for exchange (InOut)")
    .add_argument("signal",
                  "Window-bound INT32 DistributedTensor [NR, 1] used as a credit-based cross-rank "
                  "barrier (InOut); reusable across sequential calls and rank-uniform InCore "
                  "for/while loops (zero-initialise once; do not reset). HOST orchestrators reject "
                  "such loops because loop-carried comm-domain window lifetime management is not modeled")
    .add_argument("send_counts",
                  "INT32 Tensor [NR] or [NR, 1] — rows to send to each destination, read at "
                  "runtime and clamped to MAX_RECV (Input). On the HOST/CHIP builtin rails it "
                  "must be a window-bound DistributedTensor (peers read this rank's entry "
                  "through CommRemotePtr); a plain Tensor is accepted only on the InCore "
                  "composite rail")
    .add_argument("recv_counts",
                  "Window-bound INT32 DistributedTensor [NR, 1] — after the barrier, "
                  "recv_counts[src, 0] holds how many rows src sent to this rank (InOut)")
    .add_argument("core_num",
                  "Scalar[INDEX] requested AIV block limit L (a maximum, not a promise — the "
                  "admitted block count B is computed at the entry from L)")
    .no_memory_spec()
    // stays read-only.
    // Composite collective — the data destination is overwritten, not updated:
    // the lowering only pushes into it (`pld.tile.put`) and never loads from it,
    // so nothing moves into the kernel through it. Declaring `ReadWrite` here
    // would make the enclosing parameter `InOut`, stage the buffer host->device
    // and invent a dependency on its incoming content. The signal is genuinely
    // both: written by the notify phase and read by the wait phase.
    .set_arg_effect(1, ArgEffect::Write)
    .set_arg_effect(2, ArgEffect::ReadWrite)
    // The InCore reset reads and atomically updates each receive count before
    // publication, even though the final value overwrites its incoming value.
    .set_arg_effect(4, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceTensorAllToAllVType);

// ============================================================================
// pld.tensor.reduce_scatter — reduce + scatter chunks across ranks
// ============================================================================

namespace {

TypePtr DeduceTensorReduceScatterType(const std::vector<ExprPtr>& args,
                                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 2) << "pld.tensor.reduce_scatter requires exactly 2 positional arguments "
                             "(target, signal), but got "
                          << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << "pld.tensor.reduce_scatter positional argument #" << i << " must not be null";
  }

  auto target_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(target_type) << "pld.tensor.reduce_scatter target must be a DistributedTensor (window-bound), got "
                     << args[0]->GetType()->TypeName();
  CHECK(target_type->shape_.size() == 2) << "pld.tensor.reduce_scatter target must be 2D [NR, SIZE], got "
                                         << target_type->shape_.size() << " dims";

  auto signal_type = As<DistributedTensorType>(args[1]->GetType());
  CHECK(signal_type) << "pld.tensor.reduce_scatter signal must be a DistributedTensor (window-bound), got "
                     << args[1]->GetType()->TypeName();
  CHECK(signal_type->dtype_ == DataType::INT32)
      << "pld.tensor.reduce_scatter signal must have INT32 element type, got dtype "
      << signal_type->dtype_.ToString();

  // Validate op kwarg — all four reduce ops supported (mirror allreduce).
  auto op_value = GetRequiredKwarg<int>(kwargs, "op", "pld.tensor.reduce_scatter");
  CHECK(op_value >= static_cast<int>(ReduceOp::kSum) && op_value <= static_cast<int>(ReduceOp::kProd))
      << "pld.tensor.reduce_scatter op must be ReduceOp.Sum, Max, Min, or Prod (got int " << op_value << ")";

  auto core_num = GetKwargOr<int>(kwargs, "core_num", 1);
  CHECK(core_num > 0) << "pld.tensor.reduce_scatter core_num must be positive, got " << core_num;

  // Result type: same as target (in-place rebind — rank r's row now holds
  // the reduced chunk r).
  return args[0]->GetType();
}

}  // namespace

REGISTER_OP("pld.tensor.reduce_scatter")
    .set_description(
        "Reduce-scatter: element-wise reduce chunks across all ranks, then scatter so each "
        "rank receives one reduced chunk. `target` has shape [NR, SIZE] — each rank stages "
        "all NR chunks before the call. After the call, rank r's row [r, 0:SIZE] holds the "
        "reduced value of chunk r. `signal` is a window-bound INT32 matrix for the cross-rank "
        "barrier. `op` selects the reduction operator (Sum, Max, Min, Prod). `core_num` (int "
        "kwarg, default 1) is the number of AIV blocks used by a HOST builtin reduce_scatter "
        "(RFC #2521 plan 85/B6b, mirroring allreduce's #2160 multicore); InCore calls must keep "
        "this at 1. InCore path: lowered to a 5-phase decomposition by LowerCompositeOps. "
        "HOST builtin path: lowered to builtin.tensor.reduce_scatter per chip by "
        "LowerHostTensorCollectives.")
    .set_op_category("DistributedOp")
    .add_argument("target", "Window-bound DistributedTensor[NR, SIZE] (InOut)")
    .add_argument("signal", "Window-bound INT32 DistributedTensor used as cross-rank barrier (InOut)")
    .set_attr<int>("op")
    .set_attr<int>("core_num")
    .no_memory_spec()
    // Composite collective — same five-phase shape as allreduce.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_arg_effect(1, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceTensorReduceScatterType);

// ============================================================================
// builtin.tensor.barrier — host dispatch for pld.tensor.barrier
// ============================================================================

namespace {

TypePtr DeduceBuiltinTensorBarrierType(const std::vector<ExprPtr>& args,
                                       const std::vector<std::pair<std::string, std::any>>& kwargs) {
  (void)kwargs;
  constexpr const char* kOpName = "builtin.tensor.barrier";
  CHECK(args.size() == 1) << kOpName << " requires exactly 1 positional argument (signal), but got "
                          << args.size();
  CHECK(args[0]) << kOpName << " positional argument #0 must not be null";
  CheckSignalDistributedTensor(As<DistributedTensorType>(args[0]->GetType()), kOpName);
  return args[0]->GetType();
}

}  // namespace

REGISTER_OP("builtin.tensor.barrier")
    .set_description("Internal chip-dispatch builtin for pld.tensor.barrier.")
    .set_op_category("DistributedOp")
    .add_argument("signal", "Window-bound INT32 DistributedTensor signal buffer")
    .no_memory_spec()
    .set_internal_only(true)
    .set_template_dir(":pypto.runtime.builtins.collectives.barrier")
    // Host-level collective: same read/write shape as the pld.tensor.* form
    // it lowers from — the data window is updated in place and the signal is
    // written by the notify phase and read by the wait phase.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceBuiltinTensorBarrierType);

// ============================================================================
// builtin.tensor.broadcast — host dispatch for pld.tensor.broadcast
// ============================================================================

namespace {

TypePtr DeduceBuiltinTensorBroadcastType(const std::vector<ExprPtr>& args,
                                         const std::vector<std::pair<std::string, std::any>>& kwargs) {
  constexpr const char* kOpName = "builtin.tensor.broadcast";
  CHECK(args.size() == 2) << kOpName << " requires exactly 2 positional arguments (target, signal), but got "
                          << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << kOpName << " positional argument #" << i << " must not be null";
  }
  auto target_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(target_type) << kOpName << " target must be a DistributedTensor, got "
                     << args[0]->GetType()->TypeName();
  auto core_num = GetRequiredKwarg<int>(kwargs, "core_num", kOpName);
  CHECK(core_num > 0) << kOpName << " core_num must be positive, got " << core_num;
  CheckMulticoreCollectiveSignal(As<DistributedTensorType>(args[1]->GetType()), core_num, kOpName);
  auto root_value = GetRequiredKwarg<int>(kwargs, "root", kOpName);
  CHECK(root_value >= 0) << kOpName << " root rank must be non-negative, got " << root_value;
  auto dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", kOpName);
  CHECK(dtype == target_type->dtype_)
      << kOpName << " dtype kwarg (" << dtype.ToString() << ") must match target dtype ("
      << target_type->dtype_.ToString() << ")";
  CheckSupportedFp32BuiltinVariant(dtype, kOpName);
  return args[0]->GetType();
}

}  // namespace

REGISTER_OP("builtin.tensor.broadcast")
    .set_description("Internal chip-dispatch builtin for pld.tensor.broadcast.")
    .set_op_category("DistributedOp")
    .add_argument("target", "Window-bound DistributedTensor to broadcast in place")
    .add_argument("signal", "Window-bound INT32 DistributedTensor signal buffer")
    .set_attr<int>("root")
    .set_attr<DataType>("dtype")
    .set_attr<int>("core_num")
    .no_memory_spec()
    .set_internal_only(true)
    .set_template_dir(":pypto.runtime.builtins.collectives.broadcast")
    // Host-level collective: same read/write shape as the pld.tensor.* form
    // it lowers from — the data window is updated in place and the signal is
    // written by the notify phase and read by the wait phase.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_arg_effect(1, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceBuiltinTensorBroadcastType);

// ============================================================================
// builtin.tensor.reduce_scatter — host dispatch for pld.tensor.reduce_scatter
// ============================================================================

namespace {

TypePtr DeduceBuiltinTensorReduceScatterType(const std::vector<ExprPtr>& args,
                                             const std::vector<std::pair<std::string, std::any>>& kwargs) {
  constexpr const char* kOpName = "builtin.tensor.reduce_scatter";
  CHECK(args.size() == 2) << kOpName << " requires exactly 2 positional arguments (target, signal), but got "
                          << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << kOpName << " positional argument #" << i << " must not be null";
  }
  auto target_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(target_type) << kOpName << " target must be a DistributedTensor, got "
                     << args[0]->GetType()->TypeName();
  CHECK(target_type->shape_.size() == 2)
      << kOpName << " target must be 2D [NR, SIZE], got " << target_type->shape_.size() << " dims";
  auto core_num = GetRequiredKwarg<int>(kwargs, "core_num", kOpName);
  CHECK(core_num > 0) << kOpName << " core_num must be positive, got " << core_num;
  CheckMulticoreCollectiveSignal(As<DistributedTensorType>(args[1]->GetType()), core_num, kOpName);
  auto op_value = GetRequiredKwarg<int>(kwargs, "op", kOpName);
  auto dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", kOpName);
  CHECK(dtype == target_type->dtype_)
      << kOpName << " dtype kwarg (" << dtype.ToString() << ") must match target dtype ("
      << target_type->dtype_.ToString() << ")";
  CheckSupportedSumFp32BuiltinVariant(op_value, dtype, kOpName);
  return args[0]->GetType();
}

}  // namespace

REGISTER_OP("builtin.tensor.reduce_scatter")
    .set_description("Internal chip-dispatch builtin for pld.tensor.reduce_scatter.")
    .set_op_category("DistributedOp")
    .add_argument("target", "Window-bound DistributedTensor to reduce-scatter in place")
    .add_argument("signal", "Window-bound INT32 DistributedTensor signal buffer")
    .set_attr<int>("op")
    .set_attr<DataType>("dtype")
    .set_attr<int>("core_num")
    .no_memory_spec()
    .set_internal_only(true)
    .set_template_dir(":pypto.runtime.builtins.collectives.reduce_scatter")
    // Host-level collective: same read/write shape as the pld.tensor.* form
    // it lowers from — the data window is updated in place and the signal is
    // written by the notify phase and read by the wait phase.
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_arg_effect(1, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceBuiltinTensorReduceScatterType);

// ============================================================================
// builtin.tensor.allgather — host dispatch for pld.tensor.allgather
// ============================================================================

namespace {

TypePtr DeduceBuiltinTensorAllGatherType(const std::vector<ExprPtr>& args,
                                         const std::vector<std::pair<std::string, std::any>>& kwargs) {
  constexpr const char* kOpName = "builtin.tensor.allgather";
  CHECK(args.size() == 3) << kOpName << " requires 3 args (input, target, signal), but got " << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << kOpName << " positional argument #" << i << " must not be null";
  }
  CHECK(args[0].get() != args[1].get())
      << kOpName
      << " input and target must be different windows, but the same expression was passed for both";
  auto input_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(input_type) << kOpName << " input must be a DistributedTensor (window-bound), got "
                    << args[0]->GetType()->TypeName();
  CHECK(input_type->shape_.size() == 2)
      << kOpName << " input must be 2D [1, SIZE] (this rank's single chunk), got "
      << input_type->shape_.size() << " dims";
  if (auto input_rows = As<ConstInt>(input_type->shape_[0])) {
    CHECK(input_rows->value_ == 1) << kOpName
                                   << " input must be [1, SIZE] (this rank's single chunk), got first dim "
                                   << input_rows->value_;
  }
  auto target_type = As<DistributedTensorType>(args[1]->GetType());
  CHECK(target_type) << kOpName << " target must be a DistributedTensor, got "
                     << args[1]->GetType()->TypeName();
  CHECK(target_type->shape_.size() == 2)
      << kOpName << " target must be 2D [NR, SIZE], got " << target_type->shape_.size() << " dims";
  CHECK(target_type->dtype_ == input_type->dtype_)
      << kOpName << " target dtype " << target_type->dtype_.ToString() << " must match input dtype "
      << input_type->dtype_.ToString();
  // input is [1, SIZE]; only the SIZE dimension (dim 1) must match target.
  CHECK(AreExprsEqual(target_type->shape_[1], input_type->shape_[1]))
      << kOpName << " input SIZE must equal target SIZE";
  // multi-core signal check mirrors broadcast / reduce_scatter.
  // Accepts rank-1 [world_size] (core_num=1 only) or rank-2
  // [world_size, signal_stride] with signal_stride >= core_num.
  auto core_num = GetRequiredKwarg<int>(kwargs, "core_num", kOpName);
  CHECK(core_num > 0) << kOpName << " core_num must be positive, got " << core_num;
  CheckMulticoreCollectiveSignal(As<DistributedTensorType>(args[2]->GetType()), core_num, kOpName);
  auto dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", kOpName);
  CHECK(dtype == target_type->dtype_)
      << kOpName << " dtype kwarg (" << dtype.ToString() << ") must match target dtype ("
      << target_type->dtype_.ToString() << ")";
  CheckSupportedFp32BuiltinVariant(dtype, kOpName);
  // 3-arg HOST builtin (input, target, signal): return target in-place.
  return args[1]->GetType();
}

}  // namespace

REGISTER_OP("builtin.tensor.allgather")
    .set_description("Internal chip-dispatch builtin for pld.tensor.allgather.")
    .set_op_category("DistributedOp")
    .add_argument("input",
                  "Window-bound DistributedTensor[1, SIZE] — this rank's staging window (TPUT source)")
    .add_argument("target", "Window-bound DistributedTensor[NR, SIZE] result window (TPUT destination)")
    .add_argument("signal", "Window-bound INT32 DistributedTensor signal buffer")
    .set_attr<DataType>("dtype")
    .set_attr<int>("core_num")
    .no_memory_spec()
    .set_internal_only(true)
    .set_template_dir(":pypto.runtime.builtins.collectives.allgather")
    // Composite collective — the data destination is overwritten, not updated:
    // the lowering only pushes into it (`pld.tile.put`) and never loads from it,
    // so nothing moves into the kernel through it. Declaring `ReadWrite` here
    // would make the enclosing parameter `InOut`, stage the buffer host->device
    // and invent a dependency on its incoming content. The signal is genuinely
    // both: written by the notify phase and read by the wait phase.
    .set_arg_effect(1, ArgEffect::Write)
    .set_arg_effect(2, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceBuiltinTensorAllGatherType);

// ============================================================================
// builtin.tensor.all_to_all — host dispatch for pld.tensor.all_to_all
// ============================================================================

namespace {

TypePtr DeduceBuiltinTensorAllToAllType(const std::vector<ExprPtr>& args,
                                        const std::vector<std::pair<std::string, std::any>>& kwargs) {
  constexpr const char* kOpName = "builtin.tensor.all_to_all";
  CHECK(args.size() == 3) << kOpName
                          << " requires exactly 3 positional arguments (input, target, signal), but got "
                          << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << kOpName << " positional argument #" << i << " must not be null";
  }
  // input: a SEPARATE window, distinct from target, holding this rank's
  // per-destination outgoing chunks. Never a destination for any incoming
  // TPUT. This catches the same-expression case; two distinct windows over
  // the same underlying alloc aren't detectable here.
  CHECK(args[0].get() != args[1].get())
      << kOpName
      << " input and target must be different windows, but the same expression was "
         "passed for both";
  auto input_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(input_type) << kOpName << " input must be a DistributedTensor (window-bound), got "
                    << args[0]->GetType()->TypeName();
  CHECK(input_type->shape_.size() == 2)
      << kOpName << " input must be 2D [NR, SIZE], got " << input_type->shape_.size() << " dims";

  auto target_type = As<DistributedTensorType>(args[1]->GetType());
  CHECK(target_type) << kOpName << " target must be a DistributedTensor, got "
                     << args[1]->GetType()->TypeName();
  CHECK(target_type->shape_.size() == 2)
      << kOpName << " target must be 2D [NR, SIZE], got " << target_type->shape_.size() << " dims";
  // Dim 0 (NR): input and target are two separate windows, each typically
  // sourced from its own pld.world_size() call. Dim 1 (SIZE) is always a
  // plain literal, so keep it a strict structural check.
  CheckDimAgreesIfStatic(target_type->shape_[0], input_type->shape_[0], kOpName, "target", "input");
  CHECK(AreExprsEqual(target_type->shape_[1], input_type->shape_[1]))
      << kOpName << " target shape must equal input shape";
  CHECK(target_type->dtype_ == input_type->dtype_)
      << kOpName << " target dtype " << target_type->dtype_.ToString() << " must match input dtype "
      << input_type->dtype_.ToString();
  // multi-core signal check mirrors broadcast / reduce_scatter.
  // Accepts rank-1 [world_size] (core_num=1 only) or rank-2
  // [world_size, signal_stride] with signal_stride >= core_num.
  auto core_num = GetRequiredKwarg<int>(kwargs, "core_num", kOpName);
  CHECK(core_num > 0) << kOpName << " core_num must be positive, got " << core_num;
  CheckMulticoreCollectiveSignal(As<DistributedTensorType>(args[2]->GetType()), core_num, kOpName);
  auto dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", kOpName);
  CHECK(dtype == target_type->dtype_)
      << kOpName << " dtype kwarg (" << dtype.ToString() << ") must match target dtype ("
      << target_type->dtype_.ToString() << ")";
  CheckSupportedFp32BuiltinVariant(dtype, kOpName);
  return args[1]->GetType();
}

}  // namespace

REGISTER_OP("builtin.tensor.all_to_all")
    .set_description("Internal chip-dispatch builtin for pld.tensor.all_to_all.")
    .set_op_category("DistributedOp")
    .add_argument("input",
                  "Window-bound DistributedTensor[NR, SIZE] — this rank's outgoing staging window "
                  "(TPUT source only, never an incoming-push destination)")
    .add_argument("target", "Window-bound DistributedTensor[NR, SIZE] result window (TPUT destination)")
    .add_argument("signal", "Window-bound INT32 DistributedTensor signal buffer")
    .set_attr<DataType>("dtype")
    .set_attr<int>("core_num")
    .no_memory_spec()
    .set_internal_only(true)
    .set_template_dir(":pypto.runtime.builtins.collectives.all_to_all")
    // Composite collective — the data destination is overwritten, not updated:
    // the lowering only pushes into it (`pld.tile.put`) and never loads from it,
    // so nothing moves into the kernel through it. Declaring `ReadWrite` here
    // would make the enclosing parameter `InOut`, stage the buffer host->device
    // and invent a dependency on its incoming content. The signal is genuinely
    // both: written by the notify phase and read by the wait phase.
    .set_arg_effect(1, ArgEffect::Write)
    .set_arg_effect(2, ArgEffect::ReadWrite)
    .f_deduce_type(DeduceBuiltinTensorAllToAllType);

// ============================================================================
// builtin.tensor.all_to_all_v — host dispatch for pld.tensor.all_to_all_v
// ============================================================================

namespace {

TypePtr DeduceBuiltinTensorAllToAllVType(const std::vector<ExprPtr>& args,
                                         const std::vector<std::pair<std::string, std::any>>& kwargs) {
  constexpr const char* kOpName = "builtin.tensor.all_to_all_v";
  CHECK(args.size() == 6) << kOpName
                          << " requires exactly 6 positional arguments "
                             "(input, target, signal, send_counts, recv_counts, core_num), but got "
                          << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << kOpName << " positional argument #" << i << " must not be null";
  }
  CheckAllToAllVCoreNumType(args[5], kOpName);
  // input and target must be different windows (same-expression guard; two
  // distinct pld.window(...) views over one alloc are caught later, at
  // lowering time, by CheckDistinctInputTargetWindows against the
  // materialized WindowBuffer — same discipline as builtin.tensor.all_to_all).
  CHECK(args[0].get() != args[1].get())
      << kOpName
      << " input and target must be different windows, but the same expression was "
         "passed for both";

  // input: narrowed from the composite's AsTensorTypeLike (Tensor OR window)
  // down to a STRICT window-bound DistributedTensor. EmitBuiltinWindowCollectiveDispatch
  // only knows how to emit dispatch code for DistributedTensorType or TileType
  // args — there is no supported arg kind for a plain TensorType at this
  // layer. Mirrors the identical narrowing builtin.tensor.all_to_all already
  // applies to its own `input`.
  auto input_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK(input_type) << kOpName << " input must be a DistributedTensor (window-bound), got "
                    << args[0]->GetType()->TypeName();
  CHECK(input_type->shape_.size() == 2)
      << kOpName << " input must be 2D [NR*MAX_RECV, SIZE], got " << input_type->shape_.size() << " dims";

  auto target_type = As<DistributedTensorType>(args[1]->GetType());
  CHECK(target_type) << kOpName << " target must be a DistributedTensor (window-bound), got "
                     << args[1]->GetType()->TypeName();
  CHECK(target_type->shape_.size() == 2)
      << kOpName << " target must be 2D [NR*MAX_RECV, SIZE], got " << target_type->shape_.size() << " dims";
  CheckDimAgreesIfStatic(target_type->shape_[0], input_type->shape_[0], kOpName, "target", "input");
  CHECK(AreExprsEqual(target_type->shape_[1], input_type->shape_[1]))
      << kOpName << " target SIZE must equal input SIZE";
  CHECK(target_type->dtype_ == input_type->dtype_)
      << kOpName << " target dtype " << target_type->dtype_.ToString() << " must match input dtype "
      << input_type->dtype_.ToString();

  // signal: 2D [NR, S] barrier only — the composite's own deducer already
  // enforces this exact shape on the call this builtin is constructed from,
  // so there is no 1D case to additionally support here, unlike
  // builtin.tensor.all_to_all which pre-dates that constraint. S (the
  // per-rank signal stride) is the block-aware barrier's per-block lane count
  // (RFC #2521 K2) — any positive compile-time constant is accepted,
  // mirroring the composite deducer's own relaxation above. Counts never ride
  // this signal: each rank pulls a scalar word per peer from those peers'
  // send_counts windows.
  auto signal_type = As<DistributedTensorType>(args[2]->GetType());
  CHECK(signal_type) << kOpName << " signal must be a DistributedTensor (window-bound), got "
                     << args[2]->GetType()->TypeName();
  CHECK(signal_type->dtype_ == DataType::INT32)
      << kOpName << " signal must have INT32 element type, got dtype " << signal_type->dtype_.ToString();
  CHECK(signal_type->shape_.size() == 2)
      << kOpName << " signal must be 2D [NR, S], got " << signal_type->shape_.size() << " dims";
  {
    auto signal_dim1 = As<ConstInt>(signal_type->shape_[1]);
    CHECK(signal_dim1 && signal_dim1->value_ > 0)
        << kOpName << " signal second dimension (S, signal stride) must be a positive compile-time constant, "
        << "got " << (signal_dim1 ? std::to_string(signal_dim1->value_) : "<dynamic>");
  }

  auto target_dim0 = As<ConstInt>(target_type->shape_[0]);
  CHECK(target_dim0) << kOpName << " target dim 0 (NR*MAX_RECV) must be a compile-time constant";
  auto signal_dim0 = As<ConstInt>(signal_type->shape_[0]);
  CHECK(signal_dim0) << kOpName << " signal dim 0 (NR) must be a compile-time constant";
  CHECK(signal_dim0->value_ > 0) << kOpName << " signal dim 0 (NR) must be positive, got "
                                 << signal_dim0->value_;
  CHECK(target_dim0->value_ % signal_dim0->value_ == 0)
      << kOpName << " signal dim 0 (" << signal_dim0->value_ << ") must divide target dim 0 ("
      << target_dim0->value_ << ")";

  // send_counts: STRICT window-bound DistributedTensor — beyond the
  // codegen-forced rationale shared with `input` above, the builtin kernel
  // resolves each peer's copy through CommRemotePtr (the counts pull), so a
  // non-window address would be garbage.  Written only by this rank; peers
  // only READ it remotely — no rank ever writes another rank's send_counts.
  auto counts_type = As<DistributedTensorType>(args[3]->GetType());
  CHECK(counts_type) << kOpName << " send_counts must be a DistributedTensor (window-bound), got "
                     << args[3]->GetType()->TypeName();
  CHECK(counts_type->dtype_ == DataType::INT32)
      << kOpName << " send_counts must have INT32 element type, got dtype " << counts_type->dtype_.ToString();
  CHECK(counts_type->shape_.size() == 1 || counts_type->shape_.size() == 2)
      << kOpName << " send_counts must be 1D [NR] or 2D [NR, 1], got " << counts_type->shape_.size()
      << " dims";
  if (counts_type->shape_.size() == 2) {
    auto counts_dim1 = As<ConstInt>(counts_type->shape_[1]);
    CHECK(counts_dim1 && counts_dim1->value_ == 1)
        << kOpName << " send_counts second dimension must be 1, got "
        << (counts_dim1 ? std::to_string(counts_dim1->value_) : "<dynamic>");
  }
  auto counts_dim0 = As<ConstInt>(counts_type->shape_[0]);
  CHECK(counts_dim0) << kOpName << " send_counts dim 0 (NR) must be a compile-time constant";
  CHECK(counts_dim0->value_ == signal_dim0->value_)
      << kOpName << " send_counts dim 0 (" << counts_dim0->value_
      << ") must equal signal dim 0 (NR = " << signal_dim0->value_ << ")";

  auto recv_type = As<DistributedTensorType>(args[4]->GetType());
  CHECK(recv_type) << kOpName << " recv_counts must be a DistributedTensor (window-bound), got "
                   << args[4]->GetType()->TypeName();
  CHECK(recv_type->dtype_ == DataType::INT32)
      << kOpName << " recv_counts must have INT32 element type, got dtype " << recv_type->dtype_.ToString();
  CHECK(recv_type->shape_.size() == 2)
      << kOpName << " recv_counts must be 2D [NR, 1], got " << recv_type->shape_.size() << " dims";
  {
    auto recv_dim1 = As<ConstInt>(recv_type->shape_[1]);
    CHECK(recv_dim1 && recv_dim1->value_ == 1)
        << kOpName << " recv_counts second dimension must be 1, got "
        << (recv_dim1 ? std::to_string(recv_dim1->value_) : "<dynamic>");
  }
  auto recv_dim0 = As<ConstInt>(recv_type->shape_[0]);
  CHECK(recv_dim0) << kOpName << " recv_counts dim 0 (NR) must be a compile-time constant";
  CHECK(recv_dim0->value_ == signal_dim0->value_)
      << kOpName << " recv_counts dim 0 (" << recv_dim0->value_
      << ") must equal signal dim 0 (NR = " << signal_dim0->value_ << ")";

  auto dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", kOpName);
  CHECK(dtype == target_type->dtype_)
      << kOpName << " dtype kwarg (" << dtype.ToString() << ") must match target dtype ("
      << target_type->dtype_.ToString() << ")";
  CheckSupportedAllToAllVBuiltinVariant(dtype, kOpName);

  return args[1]->GetType();
}

}  // namespace

REGISTER_OP("builtin.tensor.all_to_all_v")
    .set_description("Internal chip-dispatch builtin for pld.tensor.all_to_all_v.")
    .set_op_category("DistributedOp")
    .add_argument("input",
                  "Window-bound DistributedTensor [NR*MAX_RECV, SIZE] — this rank's outgoing "
                  "per-destination staging window (TPUT source only, never an incoming-push "
                  "destination)")
    .add_argument("target",
                  "Window-bound DistributedTensor [NR*MAX_RECV, SIZE] result window (TPUT destination)")
    .add_argument("signal",
                  "Window-bound INT32 DistributedTensor [NR, 1] credit-based barrier — +1/+1 rounds "
                  "with wait thresholds 1 and 2, then AtomicAdd(-2) per slot; zero-init once, never reset")
    .add_argument("send_counts",
                  "Window-bound INT32 DistributedTensor [NR] or [NR, 1] — rows to send to each "
                  "destination, read at runtime and clamped to MAX_RECV (Input; written only by this "
                  "rank, READ by peers via the counts pull, never cross-rank-published)")
    .add_argument("recv_counts",
                  "Window-bound INT32 DistributedTensor [NR, 1] — after the barrier, "
                  "recv_counts[src, 0] holds how many rows src sent to this rank (InOut)")
    .add_argument("core_num",
                  "Scalar[INDEX] requested AIV block limit L (a maximum, not a promise — the "
                  "admitted block count B is computed at the entry from L)")
    .set_attr<DataType>("dtype")
    .no_memory_spec()
    .set_internal_only(true)
    .set_template_dir(":pypto.runtime.builtins.collectives.all_to_all_v")
    // Composite collective — the data destination is overwritten, not updated:
    // the lowering only pushes into it (`pld.tile.put`) and never loads from it,
    // so nothing moves into the kernel through it. Declaring `ReadWrite` here
    // would make the enclosing parameter `InOut`, stage the buffer host->device
    // and invent a dependency on its incoming content. The signal is genuinely
    // both: written by the notify phase and read by the wait phase.
    .set_arg_effect(1, ArgEffect::Write)
    .set_arg_effect(2, ArgEffect::ReadWrite)
    .set_arg_effect(4, ArgEffect::Write)
    .f_deduce_type(DeduceBuiltinTensorAllToAllVType);

REGISTER_OP("pld.tensor.indexed_all_to_all_v")
    .set_description("A5 URMA indexed row exchange, L2 only; valid counts and indices required.")
    .set_op_category("DistributedOp")
    .add_argument("input", "Original packed rows [Nmax,H]")
    .add_argument("target", "Receive window [P*C,H], partitioned by source")
    .add_argument("signal", "INT32 barrier window [P,S], zero-initialize once")
    .add_argument("send_counts", "INT32 window [P] or [P,1], counts in [0,C]")
    .add_argument("recv_counts", "INT32 local receive counts [P,1]")
    .add_argument("index", "Local INT32 [P,C], valid prefixes select input rows")
    .add_argument("core_num", "Requested positive AIV count; AIVs beyond P help self copies")
    .set_template_dir(":pypto.runtime.builtins.collectives.indexed_all_to_all_v")
    .no_memory_spec()
    .set_arg_effect(1, ArgEffect::Write)
    .set_arg_effect(2, ArgEffect::ReadWrite)
    .set_arg_effect(4, ArgEffect::Write)
    .f_deduce_type(DeduceIndexedAllToAllVType);

}  // namespace ir
}  // namespace pypto
