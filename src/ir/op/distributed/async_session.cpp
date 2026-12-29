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
 * @brief Peer-independent URMA and RDMA sessions, event transfers and completion.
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
#include "src/ir/op/distributed/async_transfer.h"
#include "src/ir/op/distributed/comm_op_utils.h"

namespace pypto {
namespace ir {

namespace {

constexpr const char* kMakeSessionOp = "pld.system.make_session";
constexpr const char* kWaitEventOp = "pld.system.wait_event";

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
  const int engine = GetRequiredKwarg<int>(kwargs, "engine", kMakeSessionOp);
  const bool rdma = engine == static_cast<int>(CommEngine::kRDMA);
  CHECK(rdma || engine == static_cast<int>(CommEngine::kURMA))
      << kMakeSessionOp << " supports engine=CommEngine.URMA or CommEngine.RDMA, got " << engine;
  // Only the materialization pass supplies URMA storage, after queue merging.
  CHECK(args.size() == 1 || (rdma && args.size() == 2))
      << kMakeSessionOp
      << (rdma ? " RDMA requires (comm_ctx[, scratch])"
               : " requires exactly 1 public positional argument (comm_ctx). URMA scratch is "
                 "compiler-managed.");
  CHECK(args[0]) << kMakeSessionOp << " requires a communication context";
  if (args.size() == 2) {
    const auto scratch = args[1] ? As<TileType>(args[1]->GetType()) : nullptr;
    CHECK(scratch && scratch->dtype_ == DataType::UINT8 && scratch->shape_.size() == 2 &&
          (!scratch->GetMemorySpace() || scratch->GetMemorySpace() == MemorySpace::Vec))
        << kMakeSessionOp << " RDMA scratch must be a UINT8 Vec tile [1, 512]";
    for (size_t i = 0; i < 2; ++i) {
      const auto dim = As<ConstInt>(scratch->shape_[i]);
      CHECK(dim && dim->value_ == (i == 0 ? 1 : kRdmaScratchBytes))
          << kMakeSessionOp << " RDMA scratch must have static shape [1, 512]";
    }
    // An explicit RDMA tile.create may still have unresolved memory space.
    // MaterializeAsyncSessions checks its placement after InferTileMemorySpace.
    CHECK(!scratch->tile_view_ || (scratch->tile_view_->blayout == TileLayout::row_major &&
                                   scratch->tile_view_->slayout == TileLayout::none_box &&
                                   scratch->tile_view_->compact == CompactMode::null))
        << kMakeSessionOp << " RDMA scratch requires flat row-major layout";
  }
  CheckHandle<CommCtxType>(kMakeSessionOp, "a CommCtx", args[0], "pld.system.get_comm_ctx");
  return GetAsyncSessionType();
}

void ValidateTransferEndpoints(const std::vector<ExprPtr>& args, const std::string& name, bool put) {
  comm_op::ValidateAsyncPeer(args[1], name);
  // Only the remote address requires a window. The local endpoint may also be ordinary GM.
  const auto& remote = args[put ? 0 : 2];
  CHECK_SPAN(IsA<DistributedTensorType>(remote->GetType()), remote->span_)
      << name << (put ? " dst" : " src") << " must be a window-bound DistributedTensor, got "
      << remote->GetType()->TypeName();
  auto dst_type = AsTensorTypeLike(args[0]->GetType());
  auto src_type = AsTensorTypeLike(args[2]->GetType());
  const auto& local = args[put ? 2 : 0];
  CHECK_SPAN(dst_type && src_type, local->span_)
      << name << (put ? " src" : " dst") << " must be a local GM tensor, got "
      << local->GetType()->TypeName();
  CHECK_SPAN(dst_type->dtype_ == src_type->dtype_, args[0]->span_)
      << name << " dst and src must have the same element type, got dst " << args[0]->GetType()->TypeName()
      << " vs src " << args[2]->GetType()->TypeName();

  // One contiguous transfer covers both dense physical views without packing.
  comm_op::ValidateAsyncEndpointView(dst_type, name, "dst");
  comm_op::ValidateAsyncEndpointView(src_type, name, "src");
  comm_op::ValidateTransferShapeContract(dst_type->shape_, src_type->shape_, name,
                                         /*require_same_shape=*/true);
}

TypePtr DeduceEventTransferType(const char* name, bool put, bool tile, const std::vector<ExprPtr>& args,
                                const comm_op::Kwargs& kwargs) {
  CHECK(args.size() == 4 || (tile && args.size() == 5))
      << name << " requires (dst, peer, src, session" << (tile ? "[, scratch])" : ")");
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << name << " positional argument #" << i << " must not be null";
  }
  if (args.size() == 5) CHECK(IsA<TileType>(args[4]->GetType())) << name << " expects UB scratch";
  // The registry skips validation for ops without declared attributes. Reject
  // old per-transfer controls here so a caller cannot silently lose batching.
  if (!kwargs.empty()) ValidateKwargs(kwargs, {}, name);
  ValidateTransferEndpoints(args, name, put);
  CheckHandle<AsyncSessionType>(name, "session to be an AsyncSession", args[3], "pld.system.make_session");
  return std::make_shared<TupleType>(std::vector<TypePtr>{args[0]->GetType(), GetAsyncEventType()});
}

// Both layers use GM endpoints and the same destination/event tuple. Only the
// physical Tile op may carry the session's UB workspace as an additional use.
OpRegistryEntry& RegisterEventTransfer(const char* name, bool put, bool tile) {
  auto& entry = OpRegistry::GetInstance().Register(name);
  entry
      .set_description(put ? "Submit a session-bound PUT and return (destination, event)."
                           : "Submit a session-bound GET and return (destination, event).")
      .set_op_category("DistributedOp")
      .add_argument("dst", put ? "Remote window-bound destination" : "Local GM destination")
      .add_argument("peer", "Remote rank")
      .add_argument("src", put ? "Local GM source" : "Remote window-bound source")
      .add_argument("session", "Async session for the remote window");
  if (tile) {
    entry.set_internal_only()
        .add_argument("scratch", "Session UB workspace when required by the engine")
        .set_arg_effect(4, ArgEffect::ReadWrite)
        .set_workspace_arg(4);
  }
  return entry.set_core_affinity(core_affinity::CoreAffinity::VECTOR)
      .no_memory_spec()
      .set_output_arity(2)
      .set_tuple_result_alias(0, 0)
      .set_arg_effect(0, ArgEffect::ReadWrite)
      .set_arg_effect(1, ArgEffect::Read)
      .set_arg_effect(2, ArgEffect::Read)
      .set_mutable_session_arg(3)
      .set_write_channel(WriteChannel::Dma)
      .f_deduce_type(
          [name, put, tile](const std::vector<ExprPtr>& args, const comm_op::Kwargs& kwargs) -> TypePtr {
            return DeduceEventTransferType(name, put, tile, args, kwargs);
          });
}

const auto& tensor_put = RegisterEventTransfer("pld.tensor.put_async", /*put=*/true, /*tile=*/false);
const auto& tensor_get = RegisterEventTransfer("pld.tensor.get_async", /*put=*/false, /*tile=*/false);
const auto& tile_put = RegisterEventTransfer("pld.tile.put_async", /*put=*/true, /*tile=*/true);
const auto& tile_get = RegisterEventTransfer("pld.tile.get_async", /*put=*/false, /*tile=*/true);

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
    .add_argument("scratch", "UINT8 Vec tile for RDMA metadata or compiler-managed URMA WQEs")
    .set_attr<int>("engine")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .set_no_duplicate()
    .no_memory_spec()
    // A session borrows its planned workspace through the last submission.
    .set_arg_effect(0, ArgEffect::Read)
    .set_arg_effect(1, ArgEffect::ReadWrite)
    .set_workspace_arg(1)
    .f_deduce_type(DeduceMakeSessionType);

// Internal to MaterializeAsyncSessions. A view owns a mutable policy and
// references an existing URMA queue. It never constructs another queue.
REGISTER_OP("pld.system.session_view")
    .set_internal_only()
    .set_description("Initialize a logical policy for a shared URMA queue.")
    .set_op_category("DistributedOp")
    .add_argument("queue", "Physical URMA session")
    .set_core_affinity(core_affinity::CoreAffinity::VECTOR)
    .set_no_duplicate()
    .no_memory_spec()
    .set_arg_effect(0, ArgEffect::Read)
    .f_deduce_type([](const std::vector<ExprPtr>& args, const comm_op::Kwargs& kwargs) -> TypePtr {
      CHECK(args.size() == 1 && args[0] && kwargs.empty()) << "pld.system.session_view requires one session";
      CheckHandle<AsyncSessionType>("pld.system.session_view", "a queue", args[0], kMakeSessionOp);
      return GetAsyncSessionType();
    });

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
      CHECK(args.size() == 1 && args[0]) << name << " requires (session)";
      CheckHandle<AsyncSessionType>(name, "an AsyncSession", args[0], kMakeSessionOp);
      const int policy = GetKwargOr<int>(kwargs, "cqe_policy", kDefaultUrmaCqePolicy);
      const int mode = GetKwargOr<int>(kwargs, "submit_mode", 0);
      CHECK(policy >= 0 && policy <= static_cast<int>(UrmaCqePolicy::Final)) << name << " invalid cqe_policy";
      CHECK(mode >= 0 && mode <= static_cast<int>(AsyncSubmitMode::DeferAndSubmit))
          << name << " invalid submit_mode";
      // An omitted threshold uses the backend default, which is positive in every mode.
      const int batch_size = GetKwargOr<int>(kwargs, "batch_size", 1);
      CHECK(batch_size >= 0 && (mode == 0 || batch_size > 0))
          << name << " batch_size must be nonnegative and nonzero for deferred submission";
      return GetUnknownType();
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
