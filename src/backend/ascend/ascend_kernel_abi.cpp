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

#include "pypto/backend/ascend/ascend_kernel_abi.h"

#include <any>
#include <cstddef>
#include <string>
#include <utility>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/codegen/orchestration/orchestration_codegen.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/transforms/base/visitor.h"

namespace pypto::backend {
namespace {

class KernelAbiVisitor : public ir::IRVisitor {
 public:
  KernelAbiVisitor(AscendKernelAbi& abi, const std::string& function_name, bool count_runtime_fifo)
      : abi_(abi), function_name_(function_name), count_runtime_fifo_(count_runtime_fifo) {}

  void VisitExpr_(const ir::CallPtr& call) override {
    // These are InCore operators. Submit nodes launch tasks and are traversed
    // by the base visitor, which still visits any nested expressions.
    abi_.uses_sdma_workspace |= ir::IsOp(call, "prefetch.make_context");
    abi_.uses_deferred_completion |= ir::IsOp(call, "pld.system.defer_wait");
    abi_.uses_urma_transfer |= ir::IsOp(call, "pld.tensor.put_async") ||
                               ir::IsOp(call, "pld.tensor.get_async") ||
                               ir::IsOp(call, "pld.system.make_session") ||
                               ir::IsOp(call, "pld.tile.get_async") || ir::IsOp(call, "pld.tile.put_async");
    abi_.uses_spmd_block_ops |=
        ir::IsOp(call, "tile.get_block_idx") || ir::IsOp(call, "tile.get_block_num") ||
        ir::IsOp(call, "buffer.get_block_idx") || ir::IsOp(call, "buffer.get_block_num");
    abi_.uses_subblock_param |=
        ir::IsOp(call, "tile.get_subblock_idx") || ir::IsOp(call, "buffer.get_subblock_idx");
    if (!abi_.uses_l2_bypass_load && (ir::IsOp(call, "tile.load") || ir::IsOp(call, "tile.gather_row"))) {
      abi_.uses_l2_bypass_load =
          static_cast<ir::CachePolicy>(call->GetKwarg<int>("cache", 0)) == ir::CachePolicy::kBypass;
    }
    if (count_runtime_fifo_) {
      if (ir::IsOp(call, "tile.tpush_to_aic")) {
        abi_.runtime_split_fifo_push_count += IsSplitEndpoint(call);
      } else if (ir::IsOp(call, "tile.tpop_from_aic")) {
        abi_.runtime_split_fifo_pop_count += IsSplitEndpoint(call);
      } else if (ir::IsOp(call, "system.talloc_to_aic")) {
        abi_.needs_runtime_split_fifo_bridge |= IsSplitEndpoint(call);
      }
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  [[nodiscard]] bool IsSplitEndpoint(const ir::CallPtr& call) const {
    for (const auto& [key, value] : call->kwargs_) {
      if (key != "split") continue;
      // A bool is stored separately from an integer by the IR bindings.
      const auto* split = std::any_cast<int>(&value);
      if (split == nullptr) throw InvalidRuntimeSplitAttribute(function_name_, call);
      return *split != 0;
    }
    return false;
  }

  AscendKernelAbi& abi_;
  const std::string& function_name_;
  bool count_runtime_fifo_;
};

}  // namespace

InvalidRuntimeSplitAttribute::InvalidRuntimeSplitAttribute(const std::string& function_name, ir::CallPtr call)
    : RuntimeError(function_name + ": cross-core split attribute must be an integer"),
      call_(std::move(call)) {}

AscendKernelAbi AnalyzeAscendKernelAbi(const ir::FunctionPtr& func, const Backend& backend) {
  CHECK(func != nullptr) << "Cannot analyze the Ascend kernel ABI of a null function";
  const auto& spec = backend.RequireExtension<AscendTargetSpec>().kernel_abi;

  AscendKernelAbi abi;
  const bool is_split = func->GetSplitMode().has_value();
  abi.requires_dual_aiv_dispatch = is_split || func->GetAttr<bool>(ir::kAttrDualAivDispatch, false);

  // Core inference only accepts functions that have been lowered to AIC or AIV.
  const bool is_vector =
      (func->func_type_ == ir::FunctionType::AIC || func->func_type_ == ir::FunctionType::AIV) &&
      codegen::InferFunctionCoreType(func) == ir::CoreType::VECTOR;
  const std::string& name = func->name_;
  constexpr char kSecondLaneSuffix[] = "__aiv1";
  constexpr size_t kSuffixLength = sizeof(kSecondLaneSuffix) - 1;
  if (is_split && is_vector && name.size() >= kSuffixLength &&
      name.compare(name.size() - kSuffixLength, kSuffixLength, kSecondLaneSuffix) == 0) {
    abi.fixed_subblock_id = 1;
  }

  const bool count_runtime_fifo = abi.requires_dual_aiv_dispatch && is_vector &&
                                  !abi.fixed_subblock_id.has_value() && spec.requires_runtime_subblock_bridge;
  if (func->body_) {
    KernelAbiVisitor visitor(abi, name, count_runtime_fifo);
    visitor.VisitStmt(func->body_);
  }
  abi.uses_raw_dispatch_args = abi.uses_deferred_completion || abi.uses_urma_transfer;
  // 910's runtime supplies the distance to the uncached GM alias. 950
  // expresses the bypass policy in the load instruction.
  abi.uses_l2_cache_offset = abi.uses_l2_bypass_load && spec.uses_l2_bypass_alias_offset;
  abi.needs_runtime_split_fifo_bridge |=
      abi.runtime_split_fifo_push_count != 0 || abi.runtime_split_fifo_pop_count != 0;
  abi.needs_runtime_aiv_lane_prologue_strip = func->func_type_ == ir::FunctionType::AIV &&
                                              abi.requires_dual_aiv_dispatch && abi.uses_subblock_param &&
                                              spec.strips_no_split_single_lane_prologue_guard;
  return abi;
}

}  // namespace pypto::backend
