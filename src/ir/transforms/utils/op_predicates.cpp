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

#include "pypto/ir/transforms/utils/op_predicates.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace op_predicates {

using core_affinity::CrossCoreRole;

bool IsDCacheBypassRead(const CallPtr& call) {
  return IsOp(call, "tensor.read") &&
         call->GetKwarg<int>("cache") == static_cast<int>(CachePolicy::kDCacheBypass);
}

bool IsDCacheBypassWrite(const CallPtr& call) {
  return IsOp(call, "tensor.write") &&
         call->GetKwarg<int>("cache") == static_cast<int>(CachePolicy::kDCacheBypass);
}

std::vector<std::pair<size_t, size_t>> GetMxDataScalePairs(const CallPtr& call) {
  if (IsOp(call, "tile.matmul_mx") || IsOp(call, "tile.matmul_mx_bias") || IsOp(call, "tile.gemv_mx") ||
      IsOp(call, "tile.gemv_mx_bias")) {
    return {{0, 1}, {2, 3}};
  }
  if (IsOp(call, "tile.matmul_mx_acc") || IsOp(call, "tile.gemv_mx_acc")) {
    return {{1, 2}, {3, 4}};
  }
  return {};
}

bool IsMxScaleGather(const CallPtr& call) {
  if (!IsOp(call, "tile.gather_row") || call->args_.size() < 2) return false;
  const auto src = AsTensorTypeLike(call->args_[1]->GetType());
  return src && src->tensor_view_ && src->tensor_view_->layout == TensorLayout::MX_A_ND;
}

bool CastRequiresDisjointSource(const CallPtr& call, bool is_a2a3) {
  if (!IsOp(call, "tile.cast") || call->args_.empty() || !call->args_[0]) return false;
  const auto source = As<TileType>(call->args_[0]->GetType());
  const auto result = As<TileType>(call->GetType());
  if (!source || !result) return false;
  // A5 TCVT zero-fills the packed FP4 destination before loading BF16 values.
  // Reusing the source can therefore erase unread input even for this narrowing cast.
  if (source->dtype_ == DataType::BF16 && result->dtype_.IsPackedFp4()) return true;

  // Packed FP4 reports eight storage bits per two-value carrier. A numerical
  // cast to FP8 doubles its element count, so equal storage widths do not make
  // that widening safe in place: early stores can overwrite unread carriers.
  const auto source_bits = source->dtype_.IsPackedFp4() ? 4 : source->dtype_.GetBit();
  const auto result_bits = result->dtype_.IsPackedFp4() ? 4 : result->dtype_.GetBit();
  return result_bits > source_bits || (is_a2a3 && result_bits < source_bits);
}

namespace {

bool HasRole(const CallPtr& call, CrossCoreRole expected) {
  if (!call || !call->op_) return false;
  auto op = std::dynamic_pointer_cast<const Op>(call->op_);
  if (!op) return false;
  auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(op->name_)) return false;
  auto role = registry.GetEntry(op->name_).GetCrossCoreRole();
  return role.has_value() && *role == expected;
}

}  // namespace

bool IsTPop(const CallPtr& call) { return HasRole(call, CrossCoreRole::TPop); }
bool IsTPush(const CallPtr& call) { return HasRole(call, CrossCoreRole::TPush); }
bool IsTFree(const CallPtr& call) { return HasRole(call, CrossCoreRole::TFree); }
bool IsInitializePipe(const CallPtr& call) { return HasRole(call, CrossCoreRole::InitializePipe); }

bool IsGmFifoEntryOp(const CallPtr& call) {
  if (!call) return false;
  if (AsTensorTypeLike(call->GetType())) {
    return IsOp(call, "system.talloc_to_aic") || IsOp(call, "system.talloc_to_aiv") || IsTPop(call);
  }
  return !call->args_.empty() && AsTensorTypeLike(call->args_.front()->GetType()) &&
         (IsTPush(call) || IsTFree(call));
}

bool IsTilePipeInitializer(const CallPtr& call) {
  return IsInitializePipe(call) &&
         !(call->args_.size() == 1 && AsTensorTypeLike(call->args_.front()->GetType()));
}

bool IsBufferAliasingViewOp(const std::string& op_name) {
  auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(op_name)) return false;
  const auto& entry = registry.GetEntry(op_name);
  // An inherit-input op aliases its input buffer only if it is also in-place
  // safe. tile.transpose inherits input memory but PERMUTES data into a fresh
  // buffer (pto.ttrans, registered not_inplace_safe()), so its output does NOT
  // alias the input — IsInplaceSafe() excludes it without hardcoding op names.
  return entry.OutputMemoryInheritsInput() && entry.IsInplaceSafe();
}

bool OutputInheritsSourceBuffer(const std::string& op_name) {
  auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(op_name)) return false;
  const auto& entry = registry.GetEntry(op_name);
  // Inheriting the input's memory *space* is not the same as landing in its
  // buffer: tile.transpose inherits the space but permutes into a fresh one
  // (pto.ttrans, registered not_inplace_safe()). IsBufferAliasingViewOp already
  // draws that line, so reuse it rather than testing OutputMemoryInheritsInput()
  // directly — otherwise a transpose output, which does own its buffer, could
  // not be bound to a declared allocation.
  return IsBufferAliasingViewOp(op_name) || entry.GetOutputReusesInputArg().has_value();
}

std::optional<size_t> BuiltinWritebackArgIndex(const OpPtr& op, size_t arg_count) {
  if (!op) return std::nullopt;
  auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(op->name_)) return std::nullopt;
  auto aliased_idx = registry.GetEntry(op->name_).GetOutputReusesInputArg();
  if (!aliased_idx || *aliased_idx >= arg_count) return std::nullopt;
  return aliased_idx;
}

ExprPtr GetBufferAliasSource(const ExprPtr& value) {
  if (auto var = AsVarLike(value)) return var;
  auto call = As<Call>(value);
  if (!call || !call->op_) return nullptr;
  if (auto index = BuiltinWritebackArgIndex(call->op_, call->args_.size())) {
    return call->args_[*index];
  }
  if (!call->args_.empty() && IsBufferAliasingViewOp(call->op_->name_)) return call->args_[0];
  return nullptr;
}

bool IsBuiltinOp(const std::string& op_name) {
  return op_name.rfind("tile.", 0) == 0 || op_name.rfind("tensor.", 0) == 0 ||
         op_name.rfind("system.", 0) == 0 || op_name.rfind("array.", 0) == 0 ||
         op_name.rfind("tensor_array.", 0) == 0 || op_name.rfind("dist.", 0) == 0 ||
         op_name.rfind("reg.", 0) == 0 || op_name == "pld.system.get_comm_ctx";
}

bool IsManagedTensorCollective(const OpPtr& op) {
  if (!op) return false;
  return IsOp(op, "pld.tensor.allgather") || IsOp(op, "pld.tensor.allreduce") ||
         IsOp(op, "pld.tensor.barrier") || IsOp(op, "pld.tensor.broadcast") ||
         IsOp(op, "pld.tensor.reduce_scatter") || IsOp(op, "pld.tensor.all_to_all") ||
         (IsOp(op, "pld.tensor.all_to_all_v") || IsOp(op, "pld.tensor.indexed_all_to_all_v"));
}

bool IsPublishingWrite(const CallPtr& call) {
  if (!call || !call->op_) return false;
  // Remote writes always publish into a peer's window.
  if (IsOp(call, "pld.tile.remote_store") || IsOp(call, "pld.tile.put") || IsOp(call, "pld.tensor.put")) {
    return true;
  }
  // A local store whose destination tensor is window-bound: a peer can
  // remote_load it, so it carries the same data-before-signal obligation.
  if (IsOp(call, "tile.store") && call->args_.size() > 2 && call->args_[2] &&
      As<DistributedTensorType>(call->args_[2]->GetType())) {
    return true;
  }
  // A scalar write into a window-bound tensor publishes for the same reason.
  // ConvertTensorToTileOps deliberately leaves `tensor.write` unconverted when
  // its destination is a DistributedTensor (PTO codegen lowers it to
  // `pto.store`), so it reaches this pass as a registered builtin and
  // would otherwise fall through to the `IsRegistered` guard below as false.
  if (IsOp(call, "tensor.write") && !call->args_.empty() && call->args_[0] &&
      As<DistributedTensorType>(call->args_[0]->GetType())) {
    return true;
  }
  // A get into a window-bound local destination publishes for the same reason.
  if ((IsOp(call, "pld.tile.get") || IsOp(call, "pld.tensor.get")) && !call->args_.empty() &&
      call->args_[0] && As<DistributedTensorType>(call->args_[0]->GetType())) {
    return true;
  }
  // Async transfers (`pld.tensor.put_async` / `get_async`) are deliberately
  // absent: their issue point is not the publication point. Completion is
  // owned by the enclosing task, so ordering is established when that task
  // completes, not by a fence at submission. Listing them here would fence
  // while the transfer is still in flight.
  // Conservative: an unregistered op name is a call to a user function whose body
  // is not analysed interprocedurally — assume it may publish. Registered builtin
  // and distributed ops fall through to false (handled above or non-publishing).
  return !OpRegistry::GetInstance().IsRegistered(call->op_->name_);
}

}  // namespace op_predicates
}  // namespace ir
}  // namespace pypto
