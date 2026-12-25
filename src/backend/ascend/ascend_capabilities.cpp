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

#include "pypto/backend/ascend/ascend_capabilities.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_mx_spec.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/ascend/ascend_simt_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/ascend/ccu_collective_support.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/capability.h"
#include "pypto/backend/common/cube_operand_types.h"
#include "pypto/backend/common/hardware_loop_capability.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace pypto::backend {
namespace {

OpSupportResult Supported() { return {OpSupportStatus::Supported, ""}; }

OpSupportResult Unsupported(const Backend& backend, const std::string& what) {
  return {OpSupportStatus::Unsupported,
          what + " is not supported on backend '" + backend.GetTypeName() + "'"};
}

template <typename Extension>
OpSupportResult Require(const Backend& backend, const std::string& what) {
  return backend.GetExtension<Extension>() ? Supported() : Unsupported(backend, what);
}

bool HasGenericHardwareLoop(const Backend& backend) {
  const auto* cap = backend.GetExtension<HardwareLoopCapability>();
  return cap && cap->profile.supported;
}

bool HasHardwareLoop(const Backend& backend) {
  // Register scopes lower required loops directly through the VPTO VF path.
  return backend.GetExtension<AscendRegSpec>() != nullptr || HasGenericHardwareLoop(backend);
}

template <typename Key>
OpSupportResult CheckPolicyAttrs(const Backend& backend, const std::vector<std::pair<Key, int>>& attrs) {
  // These annotations select the policy for loads from the named tensor.
  for (const auto& attr : attrs) {
    auto support = CheckAscendCachePolicySupport(backend, static_cast<ir::CachePolicy>(attr.second), false);
    if (support.status == OpSupportStatus::Unsupported) return support;
  }
  return Supported();
}

}  // namespace

std::vector<BackendCapability> GetAscendCapabilities(const Backend& backend) {
  const auto& spec = backend.RequireExtension<AscendTargetSpec>();
  std::vector<BackendCapability> result;
  auto add = [&](bool available, std::string_view id, const char* summary, const char* note = "") {
    if (available) result.push_back({std::string(id), summary, note});
  };
  add(backend.GetExtension<AscendRegSpec>(), ir_capabilities::kRegScope,
      "Register operations and VF functions");
  add(backend.GetExtension<AscendSimtSpec>(), ir_capabilities::kSimtScope, "SIMT scopes and kernels");
  add(backend.GetExtension<AscendMxSpec>(), ir_capabilities::kMxQuant, "MX quantization and scale layouts");
  add(spec.toolchain.supports_packed_fp4_incore, ir_capabilities::kPackedFp4Incore,
      "Packed FP4 in device code");
  add(spec.supports_matmul_tf32, ir_capabilities::kMatmulTf32, "Explicit TF32 matrix rounding modes");
  const auto* fp8 = FindCubeOperandPair(CubeOpFamily::kMatmul, DataType::FP8E4M3FN, DataType::FP8E4M3FN);
  add(fp8 && fp8->SupportsArch(backend.GetTargetName()), ir_capabilities::kMatmulFp8, "FP8 matrix operands");
  add(backend.GetOpInfo("tile.quant"), ir_capabilities::kRowQuant, "Row-wise quantization");
  add(HasHardwareLoop(backend), ir_capabilities::kHardwareLoop, "Required hardware loops");
  add(backend.GetExtension<AscendUrmaSpec>(), ascend_capabilities::kUrmaAsync, "Asynchronous URMA transfers");
  add(backend.GetExtension<CcuCollectiveSupport>(), ascend_capabilities::kCcuCollective,
      "CCU collective execution");
  add(backend.GetOpInfo("system.get_buf"), ascend_capabilities::kManualBufferToken, "Manual buffer tokens");
  add(backend.GetOpInfo("tile.tpush_to_aiv_direct"), ascend_capabilities::kDirectPeerPush,
      "Direct push to a peer tile");
  add(spec.supports_scalar_dcache_bypass, ascend_capabilities::kScalarDCacheBypass,
      "Scalar GM DCache bypass");
  add(spec.supports_extended_cache_policy, ascend_capabilities::kExtendedCachePolicy,
      "Extended GM cache policies");
  add(spec.supports_atomic_add_bf16, ascend_capabilities::kAtomicAddBf16,
      "Distributed BF16 atomic addition in GM");
  add(spec.toolchain.honors_high_precision_algorithm, ascend_capabilities::kHighPrecisionAlgorithm,
      "High-precision algorithm selection", "Other profiles may ignore high_precision with a warning.");
  add(spec.supports_intra_block_pipe_s, ascend_capabilities::kIntraBlockPipeS,
      "Named intra-block PIPE_S events");
  add(spec.max_intra_block_static_event_id >= 31, ascend_capabilities::kExtendedIntraBlockEventIds,
      "Static intra-block event IDs 16 through 31");
  return result;
}

OpSupportResult CheckAscendLoweredOpSupport(const Backend& backend, const std::string& name,
                                            const ir::CallPtr&) {
  const auto& registry = ir::OpRegistry::GetInstance();
  if (registry.IsRegistered(name)) {
    const auto& category = registry.GetEntry(name).GetOpCategory();
    if (category == "RegOp") return Require<AscendRegSpec>(backend, name);
    if (category == "SimtOp") return Require<AscendSimtSpec>(backend, name);
    if (category == "BufferOp" && (FindBufferConversionRecipe(name) || FindBufferIndexedRecipe(name))) {
      const auto* spec = backend.GetExtension<AscendBufferIrSpec>();
      return spec && spec->supports_conversion_and_indexed_ops ? Supported() : Unsupported(backend, name);
    }
    if (category == "TensorOp" || category == "ArrayOp" || category == "PrefetchOp" ||
        category == "DistributedOp" || category == "SystemOp" || category == "TaskOp" ||
        category == "BufferOp") {
      return Supported();
    }
  }
  return Unsupported(backend, name);
}

OpSupportResult CheckAscendTypeSupport(const Backend& backend, const ir::TypePtr& type, bool device) {
  if (auto multi = ir::As<ir::MultiBufferType>(type)) {
    return CheckAscendTypeSupport(backend, multi->element_type_, device);
  }
  if (auto tuple = ir::As<ir::TupleType>(type)) {
    for (const auto& element : tuple->types_) {
      auto result = CheckAscendTypeSupport(backend, element, device);
      if (result.status != OpSupportStatus::Supported) return result;
    }
  }
  if (auto tensor = ir::AsTensorTypeLike(type); tensor && tensor->tensor_view_ &&
                                                ir::IsMxTensorLayout(tensor->tensor_view_->layout) &&
                                                !backend.GetExtension<AscendMxSpec>()) {
    return Unsupported(backend, ir::TensorLayoutToString(tensor->tensor_view_->layout));
  }
  std::optional<DataType> dtype;
  if (auto reg = ir::As<ir::RegType>(type)) {
    const auto* spec = backend.GetExtension<AscendRegSpec>();
    if (!spec || !spec->SupportsRegType(*reg)) return Unsupported(backend, "RegType");
    if (!ir::IsURegType(type)) dtype = reg->GetDType();
  } else if (auto shaped = ir::As<ir::ShapedType>(type)) {
    dtype = shaped->dtype_;
  } else if (auto scalar = ir::As<ir::ScalarType>(type)) {
    dtype = scalar->dtype_;
  } else if (auto buffer = ir::As<ir::BufferType>(type)) {
    dtype = buffer->dtype_;
  }
  return device && dtype
             ? CheckAscendIncoreDataTypeSupport(backend.RequireExtension<AscendTargetSpec>(), *dtype)
             : Supported();
}

OpSupportResult CheckAscendStmtSupport(const Backend& backend, const ir::StmtPtr& stmt, bool in_reg_scope) {
  if (ir::As<ir::RegScopeStmt>(stmt) && !backend.GetExtension<AscendRegSpec>()) {
    return Unsupported(backend, "reg_scope");
  }
  if (ir::As<ir::SimtLaunchStmt>(stmt)) return Require<AscendSimtSpec>(backend, "simt.launch");
  if (ir::As<ir::SimtScopeStmt>(stmt)) return Require<AscendSimtSpec>(backend, "simt_scope");
  if (auto loop = ir::As<ir::ForStmt>(stmt);
      loop && loop->hardware_loop_policy_ == ir::HardwareLoopPolicy::Require) {
    if (HasGenericHardwareLoop(backend) ||
        (in_reg_scope && backend.GetExtension<AscendRegSpec>() != nullptr)) {
      return Supported();
    }
    return Unsupported(backend, backend.GetExtension<AscendRegSpec>() != nullptr
                                    ? "hardware_loop outside reg_scope"
                                    : "hardware_loop");
  }
  if (auto scope = ir::As<ir::ScopeStmt>(stmt)) {
    return CheckPolicyAttrs(
        backend, scope->GetAttr<std::vector<std::pair<ir::VarPtr, int>>>(ir::kAttrCachePolicyVars));
  }
  return Supported();
}

OpSupportResult CheckAscendFunctionSupport(const Backend& backend, const ir::FunctionPtr& func) {
  if (func->func_type_ == ir::FunctionType::VF && !backend.GetExtension<AscendRegSpec>()) {
    return Unsupported(backend, "VF function");
  }
  if (func->func_type_ == ir::FunctionType::SIMT && !backend.GetExtension<AscendSimtSpec>()) {
    return Unsupported(backend, "SIMT function");
  }
  return CheckPolicyAttrs(backend,
                          func->GetAttr<std::vector<std::pair<int32_t, int>>>(ir::kAttrCachePolicyParams));
}

OpSupportResult CheckAscendCachePolicySupport(const Backend& backend, ir::CachePolicy policy, bool store) {
  using Policy = ir::CachePolicy;
  if (policy == Policy::kDCacheBypass) {
    return Unsupported(backend, "CachePolicy.DCACHE_BYPASS requires a scalar tensor.read or tensor.write");
  }
  if (!ir::IsValidCachePolicy(static_cast<int>(policy))) {
    return Unsupported(backend, "unknown cache policy " + std::to_string(static_cast<unsigned>(policy)));
  }
  if (policy == Policy::kDefault || (!store && policy == Policy::kBypass)) return Supported();
  if (!backend.RequireExtension<AscendTargetSpec>().supports_extended_cache_policy) {
    return {OpSupportStatus::Unsupported,
            std::string(store ? "store" : "load") + " cache policy " + ir::CachePolicyToString(policy) +
                " is only supported on A5; A2/A3 supports load DEFAULT/BYPASS and store DEFAULT"};
  }
  if (store &&
      (policy == Policy::kBypass || policy == Policy::kNotAllocKeep || policy == Policy::kNotAllocDrop)) {
    return Unsupported(backend, "store cache policy " + ir::CachePolicyToString(policy));
  }
  return Supported();
}

static std::optional<DataType> MatrixOperandDtype(const ir::TypePtr& type) {
  if (auto shaped = ir::As<ir::ShapedType>(type)) return shaped->dtype_;
  if (auto buffer = ir::As<ir::BufferType>(type)) return buffer->dtype_;
  return std::nullopt;
}

OpSupportResult CheckAscendMatmulSupport(const Backend& backend, CubeOpFamily family, const ir::CallPtr& call,
                                         size_t lhs_index, size_t rhs_index) {
  if (!call) return Supported();
  if (!call->GetKwarg<std::string>("tf32_mode", "").empty() &&
      !backend.RequireExtension<AscendTargetSpec>().supports_matmul_tf32) {
    return {OpSupportStatus::Unsupported, call->op_->name_ + " tf32_mode requires the Ascend950 PTO backend"};
  }
  if (call->args_.size() <= std::max(lhs_index, rhs_index) || !call->args_[lhs_index] ||
      !call->args_[rhs_index]) {
    return {OpSupportStatus::Unknown, "missing matrix operands"};
  }
  const auto lhs = MatrixOperandDtype(call->args_[lhs_index]->GetType());
  const auto rhs = MatrixOperandDtype(call->args_[rhs_index]->GetType());
  if (lhs && rhs) {
    const auto* pair = FindCubeOperandPair(family, *lhs, *rhs);
    const auto arch = backend.GetTargetName();
    if (!pair) {
      return {OpSupportStatus::Unsupported, call->op_->name_ +
                                                " requires a supported Cube operand pair, got " +
                                                lhs->ToString() + " x " + rhs->ToString()};
    }
    if (!pair->SupportsArch(arch)) {
      return {OpSupportStatus::Unsupported,
              call->op_->name_ + " operand dtypes " + lhs->ToString() + " x " + rhs->ToString() +
                  " are not supported on the '" + arch + "' backend; it multiplies " +
                  DescribeCubeOperandPairs(family, arch) +
                  ". Mixed and 1-byte float operand pairs require the Ascend950 ('a5') backend."};
    }
  }
  return Supported();
}

OpSupportResult CheckAscendAtomicSupport(const Backend& backend, const ir::CallPtr& call, size_t dest_index) {
  if (!call || call->GetKwarg<int>("atomic", 0) != static_cast<int>(ir::AtomicType::kAdd)) return Supported();
  if (call->args_.size() <= dest_index || !call->args_[dest_index]) {
    return {OpSupportStatus::Unknown, "missing atomic destination"};
  }
  const auto dst = ir::AsTensorTypeLike(call->args_[dest_index]->GetType());
  if (!dst || dst->dtype_ != DataType::BF16) return Supported();
  const bool local_write = ir::IsOp(call, "tile.store") || ir::IsOp(call, "tensor.assemble");
  const bool supported =
      backend.RequireExtension<AscendTargetSpec>().supports_atomic_add_bf16 ||
      (local_write && backend.RequireExtension<AscendL0Spec>().supports_bf16_tstore_atomic);
  if (!supported) {
    return {OpSupportStatus::Unsupported,
            call->op_->name_ +
                " bf16 atomic-add requires the Ascend910 (A2/A3) profile. "
                "Accumulate into an fp32 tensor and cast to bf16 after the reduction instead.",
            OpSupportIssue::AtomicAddDtype};
  }
  return Supported();
}

OpSupportResult CheckAscendIntraBlockSupport(const Backend& backend, const ir::CallPtr& call) {
  if (!call) return Supported();
  const auto& spec = backend.RequireExtension<AscendTargetSpec>();
  if (!spec.supports_intra_block_pipe_s &&
      call->GetKwarg<int>("pipe", -1) == static_cast<int>(ir::PipeType::S)) {
    return {OpSupportStatus::Unsupported,
            "Named intra-block PIPE_S requires A5; A2/A3 supports FIX, MTE1, MTE2, MTE3, or V"};
  }
  const int event = call->GetKwarg<int>("event_id", 0);
  if (event < 0 || event > spec.max_intra_block_static_event_id) {
    const auto& target = backend.GetTargetName();
    const auto label = target == "a2a3" ? "A2/A3" : target;
    return {OpSupportStatus::Unsupported, "Named intra-block static event_id on " + label +
                                              " must be in [0, " +
                                              std::to_string(spec.max_intra_block_static_event_id) + "]"};
  }
  return Supported();
}

void RegisterAscendFrontendOpSupport(Backend& backend) {
  for (const auto* name : {"buffer.matmul", "buffer.matmul_acc"}) {
    backend.RegisterOpSupportRule(name, [&backend](const auto& call) {
      return CheckAscendMatmulSupport(backend, CubeOpFamily::kMatmul, call, 0, 1);
    });
  }
  for (const auto* name : {"tensor.matmul", "tensor.matmul_acc", "tensor.matmul_bias", "tile.batch_matmul",
                           "tile.batch_matmul_acc"}) {
    size_t lhs =
        (std::string_view(name) == "tensor.matmul_acc" || std::string_view(name) == "tile.batch_matmul_acc")
            ? 1
            : 0;
    backend.RegisterOpSupportRule(name, [&backend, lhs, name](const auto& call) {
      if (!ir::OpRegistry::GetInstance().IsRegistered(name)) return Unsupported(backend, name);
      return CheckAscendMatmulSupport(backend, CubeOpFamily::kMatmul, call, lhs, lhs + 1);
    });
  }
  for (const auto* name : {"tensor.quant_mx", "tensor.matmul_mx", "tile.tquant_mx"}) {
    backend.RegisterOpSupportRule(
        name, [&backend, name](const auto&) { return Require<AscendMxSpec>(backend, name); });
  }
  backend.RegisterOpSupportRule("tensor.expands",
                                [&backend](const auto&) { return backend.CheckOpSupport("tile.expands"); });
  backend.RegisterOpSupportRule("tensor.quant",
                                [&backend](const auto&) { return backend.CheckOpSupport("tile.quant"); });
  for (const auto* name : {"tensor.assemble", "pld.tensor.put", "pld.tensor.remote_store"}) {
    size_t dst = std::string_view(name) == "pld.tensor.remote_store" ? 1 : 0;
    backend.RegisterOpSupportRule(
        name, [&backend, dst](const auto& call) { return CheckAscendAtomicSupport(backend, call, dst); });
  }
  backend.RegisterOpSupportRule("pld.tensor.allgather", [&backend](const ir::CallPtr& call) {
    return call && ir::IsCcuEngine(static_cast<ir::CommEngine>(call->GetKwarg<int>("engine", 0)))
               ? Require<CcuCollectiveSupport>(backend, "allgather engine CCU")
               : Supported();
  });
  backend.RegisterOpSupportRule("pld.system.register_ccu", [&backend](const auto&) {
    return Require<CcuCollectiveSupport>(backend, "register_ccu");
  });
  // Indexed all-to-all has an orchestration lowering. The remaining transfer and
  // event primitives need an emitter; a session extension alone cannot emit them.
  backend.RegisterOpSupportRule("pld.tensor.indexed_all_to_all_v", [&backend](const auto&) {
    return Require<AscendUrmaSpec>(backend, "pld.tensor.indexed_all_to_all_v");
  });
  // These fallback rules run only when the target has no emitter. Keep the
  // hardware requirement available to both frontend checks and direct codegen.
  for (const auto* name : {"system.get_buf", "system.rls_buf"}) {
    backend.RegisterOpSupportRule(name, [&backend, name](const auto&) {
      auto result = Unsupported(backend, name);
      result.reason += " (requires A5 manual buffer tokens)";
      return result;
    });
  }
  backend.RegisterOpSupportRule("pld.tensor.put_async_event", [&backend](const auto&) {
    return backend.CheckOpSupport("pld.tile.put_async");
  });
  backend.RegisterOpSupportRule("pld.tensor.get_async_event", [&backend](const auto&) {
    return backend.CheckOpSupport("pld.tile.get_async");
  });
  for (const auto* name :
       {"pld.tensor.put_async", "pld.tensor.get_async", "pld.tile.put_async", "pld.tile.get_async"}) {
    backend.RegisterOpSupportRule(name, [&backend, name](const auto&) {
      auto result = Unsupported(backend, name);
      if (!backend.GetExtension<AscendUrmaSpec>()) {
        result.reason += " (URMA transfer requires the A5 backend)";
      }
      return result;
    });
  }
  for (const auto* name :
       {"pld.system.make_session", "pld.system.session_view", "pld.system.set_session_config",
        "pld.system.wait_event", "pld.system.defer_wait_event"}) {
    backend.RegisterOpSupportRule(name, [&backend, name](const auto&) { return Unsupported(backend, name); });
  }
  for (const auto* name : {"system.set_task_cluster_pin", "system.set_task_cluster_lease"}) {
    backend.RegisterOpSupportRule(name, [&backend, name](const auto&) {
      return backend.RequireExtension<AscendTargetSpec>().supports_task_cluster_placement
                 ? Supported()
                 : Unsupported(backend, name);
    });
  }
  for (const auto* name : {"tile.sin", "tile.cos", "tile.select", "tile.scatter_update", "tile.aiv_shard",
                           "tile.aic_gather", "tensor.aiv_shard", "tensor.aic_gather"}) {
    backend.RegisterOpSupportRule(name, [](const auto&) { return Supported(); });
  }
}

}  // namespace pypto::backend
