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
 * @file async_session.cpp
 * @brief Peer-independent URMA sessions, explicit PUT, and event completion.
 *
 * Sessions carry mutable AIV-local state. Each submission supplies the peer
 * for its remote view and produces one event. Waiting observes completion on
 * the issuing core; deferring hands the completion condition to the task.
 */

#include <any>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"
#include "src/ir/op/distributed/comm_op_utils.h"

namespace pypto {
namespace ir {

namespace {

constexpr const char* kMakeSessionOp = "pld.system.make_session";
constexpr const char* kWaitEventOp = "pld.system.wait_event";

/// Validate positional arity and null operands for a V2 session/event op.
void CheckArity(const char* op_name, const char* arg_roles, size_t expected, const std::vector<ExprPtr>& args,
                bool compiler_scratch = false) {
  CHECK(args.size() == expected || (compiler_scratch && args.size() == expected + 1))
      << op_name << " requires exactly " << expected << " public positional argument(s) (" << arg_roles
      << "), but got " << args.size();
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << op_name << " positional argument #" << i << " must not be null";
  }
  if (args.size() > expected) {
    CHECK(IsA<TileType>(args.back()->GetType()))
        << op_name << " requires exactly " << expected
        << " public positional argument(s); only compiler-materialized UB scratch may follow";
  }
}

/// Validate that `arg` carries the singleton handle type `HandleType`.
template <typename HandleType>
void CheckHandle(const char* op_name, const char* arg_role, const ExprPtr& arg, const char* producer) {
  CHECK_SPAN(IsA<HandleType>(arg->GetType()), arg->span_)
      << op_name << " expects " << arg_role << " (output of " << producer << "), got "
      << arg->GetType()->TypeName();
}

// --------------------------------------------------------------------------
// pld.system.make_session
// --------------------------------------------------------------------------

TypePtr DeduceMakeSessionType(const std::vector<ExprPtr>& args,
                              const std::vector<std::pair<std::string, std::any>>& kwargs) {
  comm_op::ValidateAsyncEngine(kwargs, kMakeSessionOp, /*allow_rdma=*/true);
  const bool rdma = GetKwargOr<int>(kwargs, "engine", 0) == static_cast<int>(CommEngine::kRDMA);
  CHECK(args.size() == (rdma ? 2 : 1))
      << kMakeSessionOp
      << (rdma ? " RDMA requires explicit scratch: UINT8 Vec tile [1, 512]"
               : " requires exactly 1 public positional argument (comm_ctx) for URMA");
  CHECK(args[0]) << kMakeSessionOp << " requires a communication context";
  if (rdma) {
    const auto scratch = args[1] ? As<TileType>(args[1]->GetType()) : nullptr;
    CHECK(scratch && scratch->dtype_ == DataType::UINT8 && scratch->shape_.size() == 2 &&
          (!scratch->GetMemorySpace() || scratch->GetMemorySpace() == MemorySpace::Vec))
        << kMakeSessionOp << " RDMA scratch must be a UINT8 Vec tile [1, 512]";
    for (size_t i = 0; i < 2; ++i) {
      const auto dim = As<ConstInt>(scratch->shape_[i]);
      CHECK(dim && dim->value_ == (i == 0 ? 1 : 512))
          << kMakeSessionOp << " RDMA scratch must have static shape [1, 512]";
    }
    // A parsed tile.create may still have unresolved memory space; the scratch
    // binder rechecks its Vec placement after InferTileMemorySpace.
    CHECK(!scratch->tile_view_ || (scratch->tile_view_->blayout == TileLayout::row_major &&
                                   scratch->tile_view_->slayout == TileLayout::none_box &&
                                   scratch->tile_view_->compact == CompactMode::null))
        << kMakeSessionOp << " RDMA scratch requires flat row-major layout";
  }
  CheckHandle<CommCtxType>(kMakeSessionOp, "a CommCtx", args[0], "pld.system.get_comm_ctx");
  return GetAsyncSessionType();
}

// --------------------------------------------------------------------------
// Gather PUT with an explicit session
// --------------------------------------------------------------------------

TypePtr DeducePutAsyncType(const char* name, const std::vector<ExprPtr>& args, const comm_op::Kwargs& kwargs,
                           bool compiler_scratch) {
  CheckArity(name, "dst, peer, src, session", 4, args, compiler_scratch);
  comm_op::ValidateSubmissionControls(kwargs, name);
  comm_op::ValidateAsyncPeer(args[1], name);
  auto dst_type = As<DistributedTensorType>(args[0]->GetType());
  CHECK_SPAN(dst_type, args[0]->span_)
      << name << " dst must be a window-bound DistributedTensor, got " << args[0]->GetType()->TypeName();
  auto src_type = AsTensorTypeLike(args[2]->GetType());
  CHECK_SPAN(src_type, args[2]->span_)
      << name << " src must be a local GM tensor, got " << args[2]->GetType()->TypeName();
  CHECK_SPAN(dst_type->dtype_ == src_type->dtype_, args[0]->span_)
      << name << " dst and src must have the same element type, got dst " << args[0]->GetType()->TypeName()
      << " vs src " << args[2]->GetType()->TypeName();

  CheckHandle<AsyncSessionType>(name, "session to be an AsyncSession", args[3], "pld.system.make_session");

  // No packing or staging is provided, so both physical views must be dense
  // row-major - the Gather descriptor describes one contiguous byte range per
  // segment.
  comm_op::ValidateAsyncEndpointView(dst_type, name, "dst");
  comm_op::ValidateAsyncEndpointView(src_type, name, "src");
  comm_op::ValidateTransferShapeContract(dst_type->shape_, src_type->shape_, name,
                                         /*require_same_shape=*/true);

  // One submission yields exactly one event covering the whole logical
  // transfer; PyPTO never splits or aggregates.
  return std::make_shared<TupleType>(std::vector<TypePtr>{args[0]->GetType(), GetAsyncEventType()});
}

// --------------------------------------------------------------------------
// pld.system.wait_event
// --------------------------------------------------------------------------

// The verifier traces each event back to its submitting session after SSA conversion.
void CheckCompletionOperands(const char* name, const std::vector<ExprPtr>& args,
                             const comm_op::Kwargs& kwargs) {
  CHECK(args.size() >= 1 && args.size() <= 2) << name << " requires (event[, session])";
  CHECK(kwargs.empty()) << name << " takes no kwargs";
  CHECK(args[0] && IsA<AsyncEventType>(args[0]->GetType())) << name << " expects an AsyncEvent";
  if (args.size() >= 2) {
    CHECK(args[1] && IsA<AsyncSessionType>(args[1]->GetType())) << name << " expects an AsyncSession";
  }
}

}  // namespace

// ============================================================================
// pld.system.make_session — build an async submission session
// ============================================================================
//
// VECTOR, matching the transfer ops it feeds: the session is constructed and
// posted to from the AIV task that owns the transfer.
//
// `set_no_duplicate()` is load-bearing, not stylistic. Copying the construction
// onto another lane would give two lanes what looks like one queue but is two,
// so an event posted on one would be waited on the other.

REGISTER_OP("pld.system.make_session")
    .set_description("Construct a mutable AIV-local URMA or RDMA session for a communication workspace.")
    .set_op_category("DistributedOp")
    .add_argument("comm_ctx", "Communication domain context from pld.system.get_comm_ctx")
    .add_argument("scratch", "Required explicit UINT8 Vec tile [1, 512] for RDMA; absent for URMA")
    .set_attr<int>("engine")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .set_no_duplicate()
    .no_memory_spec()
    // Reads the context; native RDMA metadata loads write only planned scratch.
    .set_arg_effect(0, ArgEffect::Read)
    .set_arg_effect(1, ArgEffect::ReadWrite)
    .set_workspace_arg(1)
    .f_deduce_type(DeduceMakeSessionType);

REGISTER_OP("pld.system.set_session_config")
    .set_description("Replace the persistent URMA submission policy without posting or flushing work.")
    .set_op_category("DistributedOp")
    .add_argument("session", "AIV-local URMA session")
    .set_attr<int>("cqe_policy")
    .set_attr<int>("submit_mode")
    .set_attr<int>("batch_size")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .set_no_duplicate()
    .no_memory_spec()
    .set_mutable_session_arg(0)
    .f_deduce_type([](const std::vector<ExprPtr>& args, const comm_op::Kwargs& kwargs) -> TypePtr {
      constexpr const char* name = "pld.system.set_session_config";
      CheckArity(name, "session", 1, args);
      CheckHandle<AsyncSessionType>(name, "an AsyncSession", args[0], kMakeSessionOp);
      comm_op::ValidateSubmissionControls(kwargs, name);
      return GetUnknownType();
    });

// ============================================================================
// pld.tile.put_async — submit one URMA write, return the destination alias and event
// ============================================================================

REGISTER_OP("pld.tile.put_async")
    .set_description(
        "Submit one session-bound write and return (destination, completion event). "
        "URMA permits ordinary local GM sources; RDMA requires both endpoints in one registered domain.")
    .set_op_category("DistributedOp")
    .add_argument("dst", "Remote window-bound GM destination")
    .add_argument("peer", "Remote rank for this submission")
    .add_argument("src", "Local GM source with the destination's shape and dtype")
    .add_argument("session", "Async session for the destination communication domain")
    .add_argument("scratch", "Optional compiler-owned RDMA UB scratch, absent from the public API")
    .set_attr<int>("cqe_policy")
    .set_attr<int>("submit_mode")
    .set_attr<int>("batch_size")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .no_memory_spec()
    .set_output_arity(2)
    .set_tuple_result_alias(0, 0)
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_arg_effect(1, ArgEffect::Read)
    .set_arg_effect(2, ArgEffect::Read)
    .set_mutable_session_arg(3)
    .set_arg_effect(4, ArgEffect::ReadWrite)
    .set_workspace_arg(4)
    .set_write_channel(WriteChannel::Dma)
    .f_deduce_type([](const std::vector<ExprPtr>& args, const comm_op::Kwargs& kwargs) -> TypePtr {
      return DeducePutAsyncType("pld.tile.put_async", args, kwargs, /*compiler_scratch=*/true);
    });

REGISTER_OP("pld.tensor.put_async_event")
    .set_description(
        "Submit one URMA write to the given peer and return (destination, completion event). "
        "The local source may be ordinary device GM or a locally readable window in any communication "
        "domain.")
    .set_op_category("DistributedOp")
    .add_argument("dst", "Remote window-bound GM destination")
    .add_argument("peer", "Remote rank for this submission")
    .add_argument("src", "Local GM source with the destination's shape and dtype")
    .add_argument("session", "URMA session for the destination communication domain")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .no_memory_spec()
    .set_output_arity(2)
    .set_tuple_result_alias(0, 0)
    .set_arg_effect(0, ArgEffect::ReadWrite)
    .set_arg_effect(1, ArgEffect::Read)
    .set_arg_effect(2, ArgEffect::Read)
    .set_mutable_session_arg(3)
    .set_write_channel(WriteChannel::Dma)
    .f_deduce_type([](const std::vector<ExprPtr>& args, const comm_op::Kwargs& kwargs) -> TypePtr {
      CHECK(kwargs.empty()) << "pld.tensor.put_async_event takes no per-transfer controls";
      return DeducePutAsyncType("pld.tensor.put_async_event", args, kwargs, /*compiler_scratch=*/false);
    });

// ============================================================================
// pld.system.wait_event — block until one async transfer completes
// ============================================================================

REGISTER_OP("pld.system.wait_event")
    .set_description(
        "Block until an asynchronous transfer event completes within its producing session "
        "and yield a BOOL success flag. On A5 the issuing AIV polls the completion queue "
        "through Simpler without registering a task-completion condition.")
    .set_op_category("DistributedOp")
    .add_argument("event", "Distributed PUT or GET completion event")
    .add_argument("session", "Optional session that submitted the transfer")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .no_memory_spec()
    .no_arg_writes()
    .f_deduce_type([](const std::vector<ExprPtr>& args, const comm_op::Kwargs& kwargs) -> TypePtr {
      CheckCompletionOperands(kWaitEventOp, args, kwargs);
      return std::make_shared<ScalarType>(DataType::BOOL);
    });

REGISTER_OP("pld.system.defer_wait_event")
    .set_description("Hand completion of a distributed transfer to the issuing task.")
    .set_op_category("DistributedOp")
    .add_argument("event", "Distributed PUT or GET completion event")
    .add_argument("session", "Optional session that submitted the transfer")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .no_memory_spec()
    .no_arg_writes()
    .f_deduce_type([](const std::vector<ExprPtr>& args, const comm_op::Kwargs& kwargs) -> TypePtr {
      CheckCompletionOperands("pld.system.defer_wait_event", args, kwargs);
      return GetUnknownType();
    });

}  // namespace ir
}  // namespace pypto
