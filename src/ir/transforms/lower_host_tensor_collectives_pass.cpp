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
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/ccu_collective_utils.h"
#include "pypto/ir/transforms/utils/collective_operand_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/window_alias_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/op/distributed/comm_op_utils.h"
#include "src/ir/transforms/utils/collective_launch.h"

namespace pypto {
namespace ir {

namespace {

[[nodiscard]] bool IsHostOrch(const FunctionPtr& func) {
  if (!func || !func->level_.has_value() || *func->level_ != Level::HOST) return false;
  return func->func_type_ == FunctionType::Orchestration ||
         (func->role_.has_value() && *func->role_ == Role::Orchestrator);
}

[[nodiscard]] WindowBufferPtr GetWindowBuffer(const ExprPtr& expr, const char* context) {
  auto dist_type = As<DistributedTensorType>(expr->GetType());
  INTERNAL_CHECK_SPAN(dist_type, expr->span_)
      << "LowerHostTensorCollectives: " << context << " must be DistributedTensorType";
  CHECK_SPAN(dist_type->window_buffer_.has_value(), expr->span_)
      << "LowerHostTensorCollectives: " << context
      << " requires a locally allocated window; external windows are unsupported";
  return *dist_type->window_buffer_;
}

[[nodiscard]] VarPtr MintDistributedResultVar(const VarPtr& old_var, const ExprPtr& src) {
  auto lhs_type = As<DistributedTensorType>(old_var->GetType());
  INTERNAL_CHECK_SPAN(lhs_type, old_var->span_)
      << "LowerHostTensorCollectives: collective result Var should have DistributedTensorType";
  auto src_type = As<DistributedTensorType>(src->GetType());
  INTERNAL_CHECK_SPAN(src_type && src_type->window_buffer_.has_value(), old_var->span_)
      << "LowerHostTensorCollectives: collective alias source must carry a materialized WindowBuffer";
  auto new_type =
      std::make_shared<const DistributedTensorType>(lhs_type->shape_, lhs_type->dtype_, lhs_type->memref_,
                                                    lhs_type->tensor_view_, src_type->window_buffer_);
  return std::make_shared<Var>(old_var->name_hint_, new_type, old_var->span_);
}

// broadcast's `root` kwarg selects a specific rank; the type deducer only
// validates `root >= 0` (the participating device count isn't known there).
// On an explicit static device subset, an out-of-range root would remote-load
// from a rank outside the subset — check the upper bound here, where the
// subset size is known. The fully-dynamic "all device" domain is left
// unchecked (no compile-time device count to check against), same documented
// limitation as CheckStaticSignalCapacity's dynamic-domain gap.
void CheckBroadcastRootInRange(const CallPtr& call, size_t participating_devices) {
  auto root_value = call->GetKwarg<int>("root");
  CHECK_SPAN(root_value >= 0 && static_cast<size_t>(root_value) < participating_devices, call->span_)
      << "pld.tensor.broadcast root (" << root_value << ") must be a valid rank in [0, "
      << participating_devices << ") for this explicit device subset";
}

// HOST knows the participant count for explicit subsets. For a dynamic
// domain the entry checks the actual domain before submitting the AIV task.
void CheckAllReduceSignalCapacity(const CallPtr& call, const ExprPtr& signal_expr, size_t world_size,
                                  bool world_size_known) {
  const auto core_num = static_cast<int64_t>(call->GetKwarg<int>("core_num"));
  CheckCollectiveCoreCapacity(call, core_num, "pld.tensor.allreduce");
  if (ShouldLowerAllReduceAsRing(call)) {
    if (world_size_known) {
      comm_op::CheckRingAllReduceSignal(As<DistributedTensorType>(signal_expr->GetType()), core_num,
                                        call->span_, static_cast<int64_t>(world_size));
    }
    return;
  }
  CHECK_SPAN(world_size <= comm_op::kMaxAllReduceRanks, call->span_)
      << "Mesh allreduce requires 16 or fewer participating devices, got " << world_size;
  CheckStaticSignalCapacity(call, signal_expr, world_size, core_num, /*allow_wider_lanes=*/true);
}

/// Validate any other multicore-capable HOST collective (plan 85/B6b:
/// reduce_scatter, broadcast — same block-indexed signal-lane contract as
/// allreduce's mesh branch, just without allreduce's ring/mesh mode split).
/// ``world_size_known`` is accepted for signature parity with
/// ``HostCollectiveRule::ValidateFn`` but unused: passing ``world_size=0`` for
/// the dynamic-domain case already makes the shape[0] bound vacuous (see
/// ``CheckAllReduceSignalCapacity`` above, which this mirrors).
void CheckMulticoreHostCollectiveCapacity(const CallPtr& call, const ExprPtr& signal_expr, size_t world_size,
                                          bool /*world_size_known*/, const char* op_name) {
  const auto core_num = static_cast<int64_t>(call->GetKwarg<int>("core_num"));
  CheckCollectiveCoreCapacity(call, core_num, op_name);
  CheckStaticSignalCapacity(call, signal_expr, world_size, core_num, /*allow_wider_lanes=*/true);
}

/// Factor out the kwargs+attrs pair every multicore builtin repeats, so a
/// collective gaining `core_num` adds one line instead of two parallel ones
/// that can drift (plan 85/B6a).
void AppendCoreNum(std::vector<std::pair<std::string, std::any>>& kwargs,
                   std::vector<std::pair<std::string, std::any>>& attrs, int core_num) {
  kwargs.emplace_back("core_num", core_num);
  attrs.emplace_back("core_num", core_num);
}

[[nodiscard]] CallPtr MakeBuiltinCallWithAttrs(const std::string& builtin_name, const CallPtr& call,
                                               const std::vector<ExprPtr>& args,
                                               const std::vector<std::pair<std::string, std::any>>& kwargs,
                                               std::vector<std::pair<std::string, std::any>> attrs,
                                               std::vector<ArgDirection> arg_directions) {
  auto builtin = OpRegistry::GetInstance().CreateInternal(builtin_name, args, kwargs, call->span_);
  attrs = WithArgDirectionsAttr(std::move(attrs), std::move(arg_directions));
  return std::make_shared<Call>(builtin->op_, builtin->args_, builtin->kwargs_, std::move(attrs),
                                builtin->GetType(), builtin->span_);
}

[[nodiscard]] CallPtr MakeBuiltinAllReduce(const CallPtr& call) {
  auto src_type = As<DistributedTensorType>(call->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(src_type, call->span_)
      << "LowerHostTensorCollectives: pld.tensor.allreduce src must be DistributedTensorType";
  auto op_value = call->GetKwarg<int>("op");
  // The host builtin ring kernel partitions src into NR balanced, potentially
  // ragged chunks at runtime — chunk r spans [floor(numel*r/NR), floor(numel*(r+1)/NR))
  // — and narrows every TPUT transfer to the chunk's exact extent via the staging
  // tile's valid_shape (ColMaskInternal). No compile-time static-shape or
  // divisibility requirement remains: dynamic extents and a non-divisible numel
  // are handled by the kernel (issue #2242).
  const bool as_ring = ShouldLowerAllReduceAsRing(call);
  std::vector<std::pair<std::string, std::any>> kwargs = {
      {"op", op_value},
      {"dtype", src_type->dtype_},
  };
  std::vector<std::pair<std::string, std::any>> attrs = {
      {"op", op_value},
      {"dtype", src_type->dtype_},
  };
  AppendCoreNum(kwargs, attrs, call->GetKwarg<int>("core_num"));
  INTERNAL_CHECK_SPAN(call->args_.size() >= 2, call->span_)
      << "LowerHostTensorCollectives: expected pld.tensor.allreduce to have an explicit signal by the time "
         "this pass runs";
  const char* builtin_name = as_ring ? "builtin.tensor.allreduce_ring" : "builtin.tensor.allreduce";
  return MakeBuiltinCallWithAttrs(builtin_name, call, call->args_, kwargs, std::move(attrs),
                                  {ArgDirection::InOut, ArgDirection::InOut});
}

[[nodiscard]] CallPtr MakeBuiltinBarrier(const CallPtr& call) {
  return MakeBuiltinCallWithAttrs("builtin.tensor.barrier", call, call->args_, {}, {}, {ArgDirection::InOut});
}

[[nodiscard]] CallPtr MakeBuiltinBroadcast(const CallPtr& call) {
  auto target_type = As<DistributedTensorType>(call->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(target_type, call->span_)
      << "LowerHostTensorCollectives: pld.tensor.broadcast target must be DistributedTensorType";
  auto root_value = call->GetKwarg<int>("root");
  std::vector<std::pair<std::string, std::any>> kwargs = {{"root", root_value},
                                                          {"dtype", target_type->dtype_}};
  std::vector<std::pair<std::string, std::any>> attrs = {
      {"root", root_value},
      {"dtype", target_type->dtype_},
  };
  AppendCoreNum(kwargs, attrs, call->GetKwarg<int>("core_num", 1));
  return MakeBuiltinCallWithAttrs("builtin.tensor.broadcast", call, call->args_, kwargs, std::move(attrs),
                                  {ArgDirection::InOut, ArgDirection::InOut});
}

[[nodiscard]] CallPtr MakeBuiltinReduceScatter(const CallPtr& call) {
  auto target_type = As<DistributedTensorType>(call->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(target_type, call->span_)
      << "LowerHostTensorCollectives: pld.tensor.reduce_scatter target must be DistributedTensorType";
  auto op_value = call->GetKwarg<int>("op");
  std::vector<std::pair<std::string, std::any>> kwargs = {
      {"op", op_value},
      {"dtype", target_type->dtype_},
  };
  std::vector<std::pair<std::string, std::any>> attrs = {
      {"op", op_value},
      {"dtype", target_type->dtype_},
  };
  AppendCoreNum(kwargs, attrs, call->GetKwarg<int>("core_num", 1));
  return MakeBuiltinCallWithAttrs("builtin.tensor.reduce_scatter", call, call->args_, kwargs,
                                  std::move(attrs), {ArgDirection::InOut, ArgDirection::InOut});
}

// pld.tensor.all_to_all_v's public deducer accepts a plain Tensor for `input`
// and `send_counts` (AsTensorTypeLike) — legitimate on the InCore composite
// path, where LowerCompositeOps consumes them directly. The HOST builtin path
// requires both to be window-bound, so a plain-Tensor value reaching here is
// user-reachable HOST-specific input, not a compiler invariant violation.
// A user-declared pld.DistributedTensor parameter is equally user-reachable
// (window_buffer_ == nullopt until pld.tensor.window binds it) and must be
// rejected the same way — reject both with a CHECK_SPAN (not GetWindowBuffer's
// INTERNAL_CHECK_SPAN) before any window-buffer lookup is attempted.
void CheckHostWindowBoundArg(const ExprPtr& expr, const char* op_name, const char* role) {
  auto dist_type = As<DistributedTensorType>(expr->GetType());
  CHECK_SPAN(dist_type != nullptr && dist_type->window_buffer_.has_value(), expr->span_)
      << op_name << " " << role
      << " must be a window-bound DistributedTensor (a view of an alloc_window_buffer) when "
         "called from a HOST orchestrator; a plain Tensor or an unbound DistributedTensor "
         "parameter is only supported on the InCore composite path";
}
[[nodiscard]] CallPtr MakeBuiltinAllGather(const CallPtr& call) {
  // Emit namesake builtin: in-kernel TPUT push (this rank's chunk from the
  // `input` staging window into every peer's `target` window) + barrier
  // (TNOTIFY / TWAIT), all in a single AIV kernel. All window operands must
  // be pairwise distinct (checked generically in LowerCollective via
  // scope_buffers). All chips must run concurrently — the host orchestrator
  // submits asynchronously.
  auto target_type = As<DistributedTensorType>(call->args_[1]->GetType());
  return MakeBuiltinCallWithAttrs(
      "builtin.tensor.allgather", call,
      {call->args_[0], call->args_[1], call->args_[2]},  // (input, target, signal)
      {{"dtype", target_type->dtype_}}, {{"dtype", target_type->dtype_}},
      {ArgDirection::Input, ArgDirection::InOut, ArgDirection::InOut});
}

[[nodiscard]] CallPtr MakeBuiltinAllToAll(const CallPtr& call) {
  // Emit namesake builtin: in-kernel TPUT push (this rank's chunks from the
  // `input` staging window into every peer's `target` window) + barrier
  // (TNOTIFY / TWAIT), all in a single AIV kernel. All window operands must
  // be pairwise distinct (checked generically in LowerCollective via
  // scope_buffers). All chips must run concurrently — the host orchestrator
  // submits asynchronously.
  auto target_type = As<DistributedTensorType>(call->args_[1]->GetType());
  return MakeBuiltinCallWithAttrs(
      "builtin.tensor.all_to_all", call,
      {call->args_[0], call->args_[1], call->args_[2]},  // (input, target, signal)
      {{"dtype", target_type->dtype_}}, {{"dtype", target_type->dtype_}},
      {ArgDirection::Input, ArgDirection::InOut, ArgDirection::InOut});
}

[[nodiscard]] CallPtr MakeBuiltinAllToAllV(const CallPtr& call) {
  // Emit namesake builtin: in-kernel TPUT push of the full per-destination
  // MAX_RECV block (this rank's chunks from `input` into every peer's
  // `target` window) + an inline cross-rank publish of the runtime-clamped
  // send_counts[dest] into peer `recv_counts[my_rank, 0]` + one barrier
  // (TNOTIFY / TWAIT), all in a single AIV kernel. All five operands (input,
  // target, signal, send_counts, recv_counts) must be pairwise-distinct
  // windows (checked generically in LowerCollective via scope_buffers). All
  // chips must run concurrently — the host orchestrator submits asynchronously.
  auto target_type = As<DistributedTensorType>(call->args_[1]->GetType());
  INTERNAL_CHECK_SPAN(target_type, call->span_)
      << "LowerHostTensorCollectives: pld.tensor.all_to_all_v target must be DistributedTensorType";

  // core_num (args_[5]) is the requested block limit L, carried as a
  // Scalar[INDEX] argument. Any positive value is admitted on this rail
  // (RFC #2521 K2): entry.cpp.in computes the admitted block count
  // B = CalAllToAllVBlocks(nranks, L) and rejects an insufficient signal
  // stride at the runtime entry, before submitting the AIV task.
  auto core_num_const = As<ConstInt>(call->args_[5]);
  CHECK_SPAN(!core_num_const || core_num_const->value_ > 0, call->span_)
      << "HOST pld.tensor.all_to_all_v core_num must be positive, got " << core_num_const->value_;

  return MakeBuiltinCallWithAttrs(
      "builtin.tensor.all_to_all_v", call,
      {call->args_[0], call->args_[1], call->args_[2], call->args_[3], call->args_[4], call->args_[5]},
      {{"dtype", target_type->dtype_}}, {{"dtype", target_type->dtype_}},
      {ArgDirection::Input, ArgDirection::InOut, ArgDirection::InOut, ArgDirection::Input,
       ArgDirection::InOut, ArgDirection::Input});
}

struct HostCollectiveRule {
  const char* pld_name;
  using MakeBuiltinFn = std::function<CallPtr(const CallPtr&)>;
  using ScopeBuffersFn = std::function<std::vector<NamedWindowBuffer>(const CallPtr&)>;
  using SignalExprFn = std::function<ExprPtr(const CallPtr&)>;
  using AliasSourceFn = std::function<std::optional<ExprPtr>(const CallPtr&)>;
  // Optional extra static-domain check beyond the generic signal-capacity
  // bound (CheckStaticSignalCapacity) — e.g. broadcast's root-in-range check.
  // Empty for rules that don't need one.
  using ExtraStaticCheckFn = std::function<void(const CallPtr&, size_t)>;
  MakeBuiltinFn make_builtin;
  ScopeBuffersFn scope_buffers;
  SignalExprFn signal_expr;
  AliasSourceFn alias_source;
  ExtraStaticCheckFn extra_static_check;
  // Args whose public deducer accepts a plain Tensor (the InCore composite
  // path) but which the HOST builtin requires window-bound. Checked with
  // CHECK_SPAN before GetWindowBuffer, so a plain Tensor reaching HOST
  // lowering is a user error, not an INTERNAL_CHECK. (arg index, role)
  std::vector<std::pair<size_t, const char*>> host_bound_args;
  // Optional full replacement for the generic signal-capacity check, for a
  // collective whose validation can't be expressed as "required_lanes=1,
  // exact match" (allreduce: ring/mesh mode split + core_num; all_to_all_v:
  // accepts any S and lets the runtime entry reject an insufficient one;
  // broadcast/reduce_scatter: core_num-wide lanes). Other collectives use
  // the default signal-capacity check.
  std::function<void(const CallPtr&, const ExprPtr& signal_expr, size_t world_size, bool world_size_known)>
      validate;
};

[[nodiscard]] const HostCollectiveRule* LookupHostCollectiveRule(const std::string& op_name) {
  static const HostCollectiveRule kRules[] = {
      {
          "pld.tensor.allreduce",
          &MakeBuiltinAllReduce,
          [](const CallPtr& call) {
            return std::vector<NamedWindowBuffer>{
                {GetWindowBuffer(call->args_[0], "allreduce src"), "src"},
                {GetWindowBuffer(call->args_[1], "allreduce signal"), "signal"},
            };
          },
          [](const CallPtr& call) { return call->args_[1]; },
          [](const CallPtr& call) -> std::optional<ExprPtr> { return call->args_[0]; },
          {},  // extra_static_check: none (folded into validate below)
          {},  // host_bound_args: none
          &CheckAllReduceSignalCapacity,
      },
      {
          "pld.tensor.barrier",
          &MakeBuiltinBarrier,
          [](const CallPtr& call) {
            return std::vector<NamedWindowBuffer>{
                {GetWindowBuffer(call->args_[0], "barrier signal"), "signal"},
            };
          },
          [](const CallPtr& call) { return call->args_[0]; },
          [](const CallPtr& call) -> std::optional<ExprPtr> { return call->args_[0]; },
      },
      {
          "pld.tensor.broadcast",
          &MakeBuiltinBroadcast,
          [](const CallPtr& call) {
            return std::vector<NamedWindowBuffer>{
                {GetWindowBuffer(call->args_[0], "broadcast target"), "target"},
                {GetWindowBuffer(call->args_[1], "broadcast signal"), "signal"},
            };
          },
          [](const CallPtr& call) { return call->args_[1]; },
          [](const CallPtr& call) -> std::optional<ExprPtr> { return call->args_[0]; },
          &CheckBroadcastRootInRange,
          {},  // host_bound_args: none
          [](const CallPtr& call, const ExprPtr& signal_expr, size_t world_size, bool world_size_known) {
            CheckMulticoreHostCollectiveCapacity(call, signal_expr, world_size, world_size_known,
                                                 "pld.tensor.broadcast");
          },
      },
      {
          "pld.tensor.reduce_scatter",
          &MakeBuiltinReduceScatter,
          [](const CallPtr& call) {
            return std::vector<NamedWindowBuffer>{
                {GetWindowBuffer(call->args_[0], "reduce_scatter target"), "target"},
                {GetWindowBuffer(call->args_[1], "reduce_scatter signal"), "signal"},
            };
          },
          [](const CallPtr& call) { return call->args_[1]; },
          [](const CallPtr& call) -> std::optional<ExprPtr> { return call->args_[0]; },
          {},  // extra_static_check: none
          {},  // host_bound_args: none
          [](const CallPtr& call, const ExprPtr& signal_expr, size_t world_size, bool world_size_known) {
            CheckMulticoreHostCollectiveCapacity(call, signal_expr, world_size, world_size_known,
                                                 "pld.tensor.reduce_scatter");
          },
      },
      {
          "pld.tensor.allgather",
          &MakeBuiltinAllGather,
          [](const CallPtr& call) {
            return std::vector<NamedWindowBuffer>{
                {GetWindowBuffer(call->args_[0], "allgather input"), "input"},
                {GetWindowBuffer(call->args_[1], "allgather target"), "target"},
                {GetWindowBuffer(call->args_[2], "allgather signal"), "signal"},
            };
          },
          [](const CallPtr& call) { return call->args_[2]; },
          [](const CallPtr& call) -> std::optional<ExprPtr> { return call->args_[1]; },
          {},              // extra_static_check: none
          {{0, "input"}},  // host_bound_args: local_data must be window-bound on HOST
      },
      {
          "pld.tensor.all_to_all",
          &MakeBuiltinAllToAll,
          [](const CallPtr& call) {
            return std::vector<NamedWindowBuffer>{
                {GetWindowBuffer(call->args_[0], "all_to_all input"), "input"},
                {GetWindowBuffer(call->args_[1], "all_to_all target"), "target"},
                {GetWindowBuffer(call->args_[2], "all_to_all signal"), "signal"},
            };
          },
          [](const CallPtr& call) { return call->args_[2]; },
          [](const CallPtr& call) -> std::optional<ExprPtr> { return call->args_[1]; },
          {},              // extra_static_check: none
          {{0, "input"}},  // host_bound_args: input must be window-bound on HOST
      },
      {
          "pld.tensor.all_to_all_v",
          &MakeBuiltinAllToAllV,
          [](const CallPtr& call) {
            return std::vector<NamedWindowBuffer>{
                {GetWindowBuffer(call->args_[0], "all_to_all_v input"), "input"},
                {GetWindowBuffer(call->args_[1], "all_to_all_v target"), "target"},
                {GetWindowBuffer(call->args_[2], "all_to_all_v signal"), "signal"},
                {GetWindowBuffer(call->args_[3], "all_to_all_v send_counts"), "send_counts"},
                {GetWindowBuffer(call->args_[4], "all_to_all_v recv_counts"), "recv_counts"},
            };
          },
          [](const CallPtr& call) { return call->args_[2]; },
          [](const CallPtr& call) -> std::optional<ExprPtr> { return call->args_[1]; },
          {},                                  // extra_static_check: none
          {{0, "input"}, {3, "send_counts"}},  // host_bound_args
          [](const CallPtr& call, const ExprPtr& signal_expr, size_t world_size, bool /*world_size_known*/) {
            // Signal is [NR, S] for any positive compile-time S (the op
            // deducer enforces positivity). S must cover this op's admitted
            // block count B, and B depends on the runtime rank count, so it
            // is not knowable here — accept any S and let the runtime entry
            // reject an S smaller than the B it actually admits (RFC #2521
            // K2/O2).
            CheckStaticSignalCapacity(call, signal_expr, world_size, /*required_lanes=*/1,
                                      /*allow_wider_lanes=*/true);
          },
      },
  };
  for (const auto& rule : kRules) {
    if (op_name == rule.pld_name) return &rule;
  }
  return nullptr;
}

[[nodiscard]] bool IsHostTensorCollective(const CallPtr& call) {
  return call && call->op_ && LookupHostCollectiveRule(call->op_->name_) != nullptr;
}

CallPtr MakeMemberCall(const CallPtr& call, const HostCollectiveRule& rule, const std::string& name) {
  auto member = MutableCopy(call);
  std::vector<std::pair<ExprPtr, VarPtr>> dimensions;
  auto find_or_insert_dim = [&](const ExprPtr& dim) -> VarPtr {
    for (const auto& [existing, var] : dimensions) {
      if (AreExprsEqual(existing, dim)) return var;
    }
    auto var = std::make_shared<Var>(name + "_dim" + std::to_string(dimensions.size()),
                                     std::make_shared<ScalarType>(DataType::INDEX), dim->span_);
    dimensions.emplace_back(dim, var);
    return var;
  };
  for (size_t i = 0; i < member->args_.size(); ++i) {
    auto& arg = member->args_[i];
    // AllToAllV's trailing block limit can be a literal or a HOST scalar.
    if (IsA<ConstInt>(arg)) continue;
    auto type = arg->GetType();
    if (auto window = As<DistributedTensorType>(type)) {
      // A runtime extent can be a HOST-local SSA expression, e.g. the
      // synthesized signal's world_size or a composite dynamic dimension. Bind
      // structurally equal extents to the same parameter symbol so builtin
      // type deduction preserves shape-equality checks across separate windows.
      auto shape = window->shape_;
      for (auto& dim : shape) {
        if (IsA<ConstInt>(dim)) continue;
        dim = find_or_insert_dim(dim);
      }
      type = std::make_shared<DistributedTensorType>(std::move(shape), window->dtype_);
    }
    arg = std::make_shared<Var>("arg" + std::to_string(i), type, arg->span_);
  }
  return rule.make_builtin(member);
}

// The HOST SPMD outliner has already run. A collective has no rank-dependent
// preparation or escaping result, so build its parameter template directly.
// Keep the window bindings in the caller, exactly as for an outlined pld.spmd.
struct CollectiveWrappers {
  std::map<GlobalVarPtr, FunctionPtr, GlobalVarPtrLess> functions;
  size_t next_id = 0;

  CallPtr MakeGroup(const CallPtr& call, const HostCollectiveRule& rule,
                    const CommDomainScopeStmtPtr& domain) {
    GlobalVarPtr callee;
    do {
      callee = std::make_shared<GlobalVar>("host_collective_spmd_" + std::to_string(next_id++));
    } while (functions.count(callee));

    const auto builtin = MakeMemberCall(call, rule, callee->name_);
    // Tensor formals are ordered In before InOut. The builtin keeps its
    // original ABI (e.g. AllToAllV reads send_counts after target and signal).
    const auto inner_dirs = builtin->GetArgDirections();
    std::vector<VarPtr> params;
    std::vector<ExprPtr> actuals;
    std::vector<ParamDirection> param_dirs;
    std::vector<ArgDirection> dirs;
    for (auto dir : {ArgDirection::Input, ArgDirection::InOut}) {
      for (size_t i = 0; i < inner_dirs.size(); ++i) {
        if (inner_dirs[i] != dir || IsA<ConstInt>(builtin->args_[i])) continue;
        const auto param = As<Var>(builtin->args_[i]);
        params.push_back(param);
        actuals.push_back(call->args_[i]);
        param_dirs.push_back(dir == ArgDirection::InOut ? ParamDirection::InOut : ParamDirection::In);
        dirs.push_back(IsA<ScalarType>(param->GetType()) ? ArgDirection::Scalar : dir);
      }
    }
    using Attrs = std::vector<std::pair<std::string, std::any>>;
    auto body = std::make_shared<EvalStmt>(builtin, call->span_);
    functions.emplace(callee, std::make_shared<Function>(
                                  callee->name_, std::move(params), std::move(param_dirs),
                                  std::vector<TypePtr>{}, body, call->span_, FunctionType::Spmd, std::nullopt,
                                  std::nullopt, Attrs{{kAttrDispatchLevel, std::string("HOST")}}));

    // An empty domain descriptor denotes all workers at runtime. Only these
    // compiler-generated groups can carry the empty mapping.
    std::vector<int32_t> workers;
    for (auto id : domain->devices_) {
      CHECK_SPAN(id >= 0 && id <= std::numeric_limits<int32_t>::max(), call->span_)
          << "Collective worker ID is outside the HOST SPMD range: " << id;
      workers.push_back(static_cast<int32_t>(id));
    }
    auto attrs = WithArgDirectionsAttr({{kAttrWorkers, std::move(workers)}}, std::move(dirs));
    return std::make_shared<Call>(callee, std::move(actuals), Attrs{}, std::move(attrs), GetUnknownType(),
                                  call->span_);
  }
};

class LowerHostTensorCollectivesMutator : public IRMutator {
 public:
  explicit LowerHostTensorCollectivesMutator(CollectiveWrappers& wrappers) : wrappers_(wrappers) {}

  StmtPtr VisitStmt_(const CommDomainScopeStmtPtr& op) override {
    for (const auto& slot : op->slots_) buffer_scopes_[slot.get()] = op;
    auto new_body = VisitStmt(op->body_);
    for (const auto& slot : op->slots_) buffer_scopes_.erase(slot.get());
    if (new_body.get() == op->body_.get()) return op;
    auto result = MutableCopy(op);
    result->body_ = new_body;
    return result;
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    auto call = As<Call>(op->expr_);
    if (IsHostTensorCollective(call)) {
      auto visited_call = As<Call>(VisitExpr(op->expr_));
      INTERNAL_CHECK_SPAN(IsHostTensorCollective(visited_call), op->span_)
          << "LowerHostTensorCollectives: collective EvalStmt rewrote to a non-collective expression";
      return LowerCollective(visited_call, op->span_, op->leading_comments_);
    }
    return IRMutator::VisitStmt_(op);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto call = As<Call>(op->value_);
    if (!IsHostTensorCollective(call)) {
      return IRMutator::VisitStmt_(op);
    }
    auto visited_call = As<Call>(VisitExpr(op->value_));
    INTERNAL_CHECK_SPAN(IsHostTensorCollective(visited_call), op->span_)
        << "LowerHostTensorCollectives: collective AssignStmt rewrote to a non-collective expression";
    std::vector<StmtPtr> stmts;
    stmts.push_back(LowerCollective(visited_call, op->span_, op->leading_comments_));
    const auto* rule = LookupHostCollectiveRule(visited_call->op_->name_);
    INTERNAL_CHECK(rule) << "LowerHostTensorCollectives: missing rule for " << visited_call->op_->name_;
    if (auto alias_src = rule->alias_source(visited_call)) {
      auto result_var = MintDistributedResultVar(op->var_, *alias_src);
      var_remap_[op->var_.get()] = result_var;
      stmts.push_back(std::make_shared<AssignStmt>(result_var, *alias_src, op->span_));
    }
    return std::make_shared<SeqStmts>(std::move(stmts), op->span_);
  }

 private:
  StmtPtr LowerCollective(const CallPtr& call, const Span& span,
                          const std::vector<std::string>& leading_comments) {
    CHECK_SPAN(!IsCcuAllGather(call), call->span_)
        << "CCU collective is supported only in CHIP orchestration, not HOST";
    const auto* rule = LookupHostCollectiveRule(call->op_->name_);
    INTERNAL_CHECK(rule) << "LowerHostTensorCollectives: missing rule for " << call->op_->name_;
    for (const auto& [arg_idx, role] : rule->host_bound_args) {
      CheckHostWindowBoundArg(call->args_[arg_idx], call->op_->name_.c_str(), role);
    }
    auto buffers = rule->scope_buffers(call);
    INTERNAL_CHECK_SPAN(!buffer_scopes_.empty(), call->span_)
        << "LowerHostTensorCollectives: " << call->op_->name_ << " must appear inside a CommDomainScopeStmt";
    CheckPairwiseDistinctWindows(buffers, call->span_, call->op_->name_.c_str());
    // Schedule on the data/target domain (signal for a pure barrier).
    // Every remote operand carries its own context; domain compatibility is
    // the caller's responsibility, not a same-scope compiler restriction.
    auto roles = GetCollectiveOperandRoles(call->op_);
    INTERNAL_CHECK_SPAN(roles.has_value(), call->span_) << "Missing collective operand roles";
    const auto launch_buffer = GetWindowBuffer(call->args_[roles->context_args.front()], "launch operand");
    const auto scope = buffer_scopes_.find(launch_buffer.get());
    INTERNAL_CHECK_SPAN(scope != buffer_scopes_.end(), call->span_)
        << "LowerHostTensorCollectives: launch operand must resolve to a comm-domain scope";
    // Empty devices means all workers. Only world-size-independent checks
    // apply until the launch domain is bound.
    const auto count = scope->second->devices_.size();
    if (rule->validate) {
      rule->validate(call, rule->signal_expr(call), count, /*world_size_known=*/count != 0);
    } else {
      CheckStaticSignalCapacity(call, rule->signal_expr(call), count);
    }
    if (count && rule->extra_static_check) rule->extra_static_check(call, count);

    // Keep the call intact so all ranks share one readiness decision. Separate
    // worker dispatches could strand peers in different blocking collectives.
    return std::make_shared<EvalStmt>(wrappers_.MakeGroup(call, *rule, scope->second), span,
                                      leading_comments);
  }

  CollectiveWrappers& wrappers_;
  // Index enclosing slots once, avoiding a scan of all scopes per collective.
  std::unordered_map<const WindowBuffer*, CommDomainScopeStmtPtr> buffer_scopes_;
};

ProgramPtr TransformProgram(const ProgramPtr& program) {
  CollectiveWrappers wrappers{program->functions_};
  for (const auto& [gvar, func] : program->functions_) {
    if (!IsHostOrch(func)) continue;
    LowerHostTensorCollectivesMutator mutator(wrappers);
    wrappers.functions[gvar] = mutator.VisitFunction(func);
  }
  if (wrappers.next_id == 0) return program;
  return std::make_shared<Program>(std::move(wrappers.functions), program->name_, program->span_);
}

}  // namespace

namespace pass {

Pass LowerHostTensorCollectives() {
  return CreateProgramPass(TransformProgram, "LowerHostTensorCollectives",
                           kLowerHostTensorCollectivesProperties);
}

}  // namespace pass

}  // namespace ir
}  // namespace pypto
