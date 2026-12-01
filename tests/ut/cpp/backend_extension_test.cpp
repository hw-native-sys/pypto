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

#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "pypto/backend/910/backend_910.h"
#include "pypto/backend/950/backend_950.h"
#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_local_software_pipeline_spec.h"
#include "pypto/backend/ascend/ascend_mx_spec.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/ascend/ascend_simt_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_handler.h"
#include "pypto/backend/common/hardware_loop_capability.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/type.h"
#include "pypto/sync/resource_catalog.h"

namespace {

struct TestExtension {
  int value;
};

struct MissingExtension {};

class TestBackend : public pypto::backend::Backend {
 public:
  using Backend::RegisterExtension;

  std::string GetTypeName() const override { return "test-target"; }
  std::string GetArchFamily() const override { return "test-family"; }
  const pypto::backend::BackendHandler* GetHandler() const override { return nullptr; }
};

template <typename Func>
std::string ExpectValueError(Func func) {
  try {
    func();
  } catch (const pypto::ValueError& error) {
    return error.what();
  }
  assert(false && "Expected pypto::ValueError");
  return {};
}

void TestExtensionRegistration() {
  const TestExtension first{17};
  const TestExtension duplicate{42};
  pypto::backend::HardwareLoopCapability loop{};
  loop.profile.supported = true;
  loop.profile.counter_bits = 24;
  TestBackend backend;
  backend.RegisterExtension(&loop);
  const auto* cap = backend.GetExtension<pypto::backend::HardwareLoopCapability>();
  assert(cap == &loop);
  assert(cap->profile.supported && cap->profile.counter_bits == 24);

  assert(backend.GetExtension<TestExtension>() == nullptr);
  const auto missing = ExpectValueError([&] { (void)backend.RequireExtension<MissingExtension>(); });
  assert(missing.find("test-target") != std::string::npos);
  assert(missing.find("test-family") != std::string::npos);
  assert(missing.find("MissingExtension") != std::string::npos);

  const auto null_error = ExpectValueError([&] { backend.RegisterExtension<TestExtension>(nullptr); });
  assert(null_error.find("null") != std::string::npos);
  assert(null_error.find("TestExtension") != std::string::npos);
  assert(backend.GetExtension<TestExtension>() == nullptr);

  backend.RegisterExtension(&first);
  assert(backend.GetExtension<TestExtension>() == &first);
  assert(&backend.RequireExtension<TestExtension>() == &first);
  const auto duplicate_error = ExpectValueError([&] { backend.RegisterExtension(&duplicate); });
  assert(duplicate_error.find("already registered") != std::string::npos);
  assert(duplicate_error.find("TestExtension") != std::string::npos);
  assert(backend.RequireExtension<TestExtension>().value == 17);
}

void TestTargetSpec(const pypto::backend::Backend& backend, const pypto::backend::AscendTargetSpec& expected,
                    const std::string& type_name, const std::string& target_arch,
                    const std::string& ptoas_arch, const std::string& sim_platform, bool is_910) {
  using pypto::backend::AscendTargetSpec;
  assert(backend.GetExtension<pypto::backend::HardwareLoopCapability>() == nullptr);
  assert(backend.GetArchFamily() == "ascend");
  assert(backend.GetTypeName() == type_name);
  const auto& spec = backend.RequireExtension<AscendTargetSpec>();
  assert(&spec == &expected);
  const std::vector<std::string> flags{"--pto-arch", ptoas_arch};
  assert(spec.toolchain.pto_target_arch == target_arch);
  assert(spec.toolchain.extra_ptoas_flags == flags);
  assert(spec.toolchain.default_sim_platform == sim_platform);
  assert(spec.toolchain.launch_spec_core_count_method == "set_block_num");
  assert(spec.kernel_abi.uses_l2_bypass_alias_offset == is_910);
  assert(spec.kernel_abi.requires_runtime_subblock_bridge == is_910);
  assert(spec.kernel_abi.requires_no_split_dual_aiv_dispatch == is_910);
  assert(spec.kernel_abi.strips_no_split_single_lane_prologue_guard == !is_910);

  const auto* handler = backend.GetHandler();
  assert(spec.toolchain.requires_level3_tmp_scratch == is_910);
  assert(spec.toolchain.honors_high_precision_algorithm == !is_910);
  assert(spec.memory.gm_access_granularity_bytes == (is_910 ? 512U : 128U));
  assert(spec.memory.l2_cache_line_bytes == 512U);
  assert(spec.memory.recommended_innermost_dim_bytes == (is_910 ? 512U : 128U));
  assert(handler->RequiresLevel3TmpScratch() == spec.toolchain.requires_level3_tmp_scratch);
  assert(handler->HonorsHighPrecisionAlgorithm() == spec.toolchain.honors_high_precision_algorithm);
  assert(handler->GetGmAccessGranularityBytes() == spec.memory.gm_access_granularity_bytes);
  assert(handler->GetL2CacheLineBytes() == spec.memory.l2_cache_line_bytes);
  assert(handler->GetRecommendedInnermostDimBytes() == spec.memory.recommended_innermost_dim_bytes);
  assert(handler->GetPtoTargetArch() == spec.toolchain.pto_target_arch);
  assert(handler->GetExtraPtoasFlags() == spec.toolchain.extra_ptoas_flags);
  assert(handler->GetDefaultSimPlatform() == spec.toolchain.default_sim_platform);
  assert(handler->GetLaunchSpecCoreCountMethod() == spec.toolchain.launch_spec_core_count_method);
  assert(handler->RequiresRuntimeSubblockBridge() == spec.kernel_abi.requires_runtime_subblock_bridge);
  assert(handler->RequiresNoSplitDualAivDispatch() == spec.kernel_abi.requires_no_split_dual_aiv_dispatch);
}

void TestL0Spec(const pypto::backend::Backend& backend, bool is_910) {
  using pypto::DataType;
  const auto& l0 = backend.RequireExtension<pypto::backend::AscendL0Spec>();
  const auto& handler = *backend.GetHandler();
  assert(l0.fractal_alignment == 16 && l0.min_l0_tile_dim == 16);
  assert(l0.GetL0cMAlignment(DataType::INT32) == (is_910 ? 32 : 16));
  assert(l0.GetL0cMAlignment(DataType::FP32) == 16);
  assert(l0.requires_low_precision_mat_scratch == is_910);
  assert(handler.GetL0FractalAlignment() == l0.fractal_alignment);
  assert(handler.GetMinL0TileDim() == l0.min_l0_tile_dim);
  assert(handler.GetL0cMAlignment(DataType::INT32) == l0.GetL0cMAlignment(DataType::INT32));
  assert(handler.RequiresLowPrecisionMatScratch() == l0.requires_low_precision_mat_scratch);
  const auto tile = std::make_shared<pypto::ir::TileType>(std::vector<int64_t>{16, 16}, DataType::INT32);
  using pypto::ir::MemorySpace;
  using pypto::ir::utils::StaticPhysicalAllocationBytes;
  assert(StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, backend) == (is_910 ? 2048U : 1024U));
  assert(StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, &handler) ==
         StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, backend));
  assert(StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, nullptr) == 2048U);
  const auto& model = l0.cost_model;
  const auto legacy = handler.GetL0CostModel();
  assert(model.bw_l0a == (is_910 ? 129.7 : 206.3));
  assert(legacy.bw_l0a == model.bw_l0a);
  assert(model.bw_l0b == (is_910 ? 85.4 : 223.8));
  assert(legacy.bw_l0b == model.bw_l0b);
  assert(model.bw_drain == (is_910 ? 118.0 : 30.0));
  assert(legacy.bw_drain == model.bw_drain);
  assert(model.drain_fixed_cycles == (is_910 ? 164.0 : 343.4));
  assert(legacy.drain_fixed_cycles == model.drain_fixed_cycles);
  assert(model.drain_row_cycles == (is_910 ? 4.45 : 4.59));
  assert(legacy.drain_row_cycles == model.drain_row_cycles);
  assert(model.drain_penalty_cycles == (is_910 ? 2.6 : 0.26));
  assert(legacy.drain_penalty_cycles == model.drain_penalty_cycles);
  assert(model.drain_c0_bytes == 32);
  assert(legacy.drain_c0_bytes == model.drain_c0_bytes);
  assert(model.mad_head_cycles == (is_910 ? 21 : 25));
  assert(legacy.mad_head_cycles == model.mad_head_cycles);
  assert(model.mad_k_fractal_bytes == 32);
  assert(legacy.mad_k_fractal_bytes == model.mad_k_fractal_bytes);
  assert(model.mad_fp32_passes == (is_910 ? 2 : 8));
  assert(legacy.mad_fp32_passes == model.mad_fp32_passes);
}

void TestCrossCore(const pypto::backend::Backend& backend, bool is_910) {
  using pypto::ir::MemorySpace;
  using pypto::ir::TileLayout;
  using pypto::ir::TileView;
  const auto& cc = backend.RequireExtension<pypto::backend::AscendCrossCoreSpec>();
  const auto& handler = *backend.GetHandler();
  assert(cc.requires_gm_pipe_buffer == is_910);
  assert(handler.RequiresGMPipeBuffer() == cc.requires_gm_pipe_buffer);
  assert(cc.requires_vto_c_fractal_adapt == !is_910);
  assert(handler.RequiresVtoCFractalAdapt() == cc.requires_vto_c_fractal_adapt);
  assert(cc.splits_cube_to_vector_transport_in_hardware == !is_910);
  assert(handler.SplitsCubeToVectorTransportInHardware() == cc.splits_cube_to_vector_transport_in_hardware);
  assert(cc.supports_c2v_fixpipe_epilogue == !is_910);
  assert(handler.SupportsC2VFixpipeEpilogue() == cc.supports_c2v_fixpipe_epilogue);
  assert(cc.supports_local_pipe_depth == is_910);
  assert(handler.SupportsLocalPipeDepth() == cc.supports_local_pipe_depth);
  assert(cc.requires_split_load_tpop_workaround == is_910);
  assert(handler.RequiresSplitLoadTpopWorkaround() == cc.requires_split_load_tpop_workaround);
  assert(cc.rejects_mixed_bf16_nz_vec_to_mat_assemble == !is_910);
  assert(cc.c2v_consumer_ring_uses_transport_slots == !is_910);

  const int slots = pypto::backend::GetAscendC2VConsumerRingSlotCount(cc, 7, 3);
  assert(slots == (is_910 ? 3 : 7));
  assert(handler.GetC2VConsumerRingSlotCount(7, 3) == slots);
  TileView original;
  original.fractal = 1024;
  for (const auto space : {MemorySpace::Vec, MemorySpace::Mat, MemorySpace::Left, MemorySpace::Right}) {
    const auto view = pypto::backend::BuildAscendCrossCoreTransferView(cc, space, original);
    assert(view.blayout == (space == MemorySpace::Vec ? original.blayout : TileLayout::col_major));
    assert(view.slayout == (space == MemorySpace::Vec ? original.slayout : TileLayout::row_major));
    assert(view.fractal == original.fractal);
    const auto legacy = handler.BuildCrossCoreTransferView(space, original);
    assert(legacy.blayout == view.blayout && legacy.slayout == view.slayout);
  }
}

void TestOptionalExtensions(const pypto::backend::Backend& backend, bool is_910) {
  namespace b = pypto::backend;
  const auto* buffer = backend.GetExtension<b::AscendBufferIrSpec>();
  const auto* pipeline = backend.GetExtension<b::AscendLocalSoftwarePipelineSpec>();
  const auto* simt = backend.GetExtension<b::AscendSimtSpec>();
  const auto* reg = backend.GetExtension<b::AscendRegSpec>();
  const auto* urma = backend.GetExtension<b::AscendUrmaSpec>();
  const auto* mx = backend.GetExtension<b::AscendMxSpec>();
  const auto& handler = *backend.GetHandler();
  assert((buffer != nullptr) == is_910);
  assert((pipeline != nullptr) == is_910);
  assert((simt != nullptr) == !is_910);
  assert((reg != nullptr) == !is_910);
  assert((urma != nullptr) == !is_910);
  assert((mx != nullptr) == !is_910);
  const auto limits = handler.GetSimtLimits();
  assert(limits.has_value() == !is_910);
  assert(handler.SupportsRuntimeBoundLocalSoftwarePipeline() ==
         (pipeline && pipeline->supports_runtime_bound));
  assert(handler.GetUrmaScatterScratchBytes() == (urma ? urma->scatter_scratch_bytes : 0));
  using pypto::DataType;
  using pypto::ir::RegKind;
  using pypto::ir::RegType;
  const RegType fp32(64, DataType::FP32, RegKind::VecReg);
  assert(handler.SupportsRegType(fp32) == !is_910);
  if (is_910) {
    assert(buffer->supports_selection && buffer->supports_conversion_and_indexed_ops);
    assert(pipeline->supports_runtime_bound);
    return;
  }
  assert(mx->scale_addr_ratio == 16);
  assert(urma->scatter_scratch_bytes == 4608);
  assert(simt->max_threads == 2048 && simt->max_block_dims == limits->max_block_dims);
  assert(simt->max_threads == limits->max_threads && simt->register_tiers == limits->register_tiers);
  assert(reg->SupportsRegType(fp32));
  assert(reg->SupportsRegType(RegType(64, DataType::BOOL, RegKind::MaskReg)));
  assert(reg->SupportsRegType(*RegType::GetUReg()));
  const RegType i64(32, DataType::INT64, RegKind::VecReg);
  assert(!reg->SupportsRegType(i64) && !handler.SupportsRegType(i64));
}

void TestBuiltInBackends() {
  namespace b = pypto::backend;
  const auto& backends = b::GetBuiltInBackends();
  assert(backends.size() == 2);
  assert(backends[0] == &b::Backend910::Instance());
  assert(backends[1] == &b::Backend950::Instance());
  for (const auto* backend : backends) {
    const bool is_910 = backend == &b::Backend910::Instance();
    TestL0Spec(*backend, is_910);
    TestCrossCore(*backend, is_910);
    TestOptionalExtensions(*backend, is_910);
    const auto* catalog = backend->GetExtension<pypto::sync::ResourceCatalog>();
    assert(catalog && catalog == &backend->GetHandler()->GetSyncResourceCatalog());
    assert(catalog == pypto::sync::FindResourceCatalog(is_910 ? "a2a3" : "a5"));
  }
  assert(pypto::sync::FindResourceCatalog("unknown") == nullptr);
}

}  // namespace

int main() {
  TestBuiltInBackends();
  TestExtensionRegistration();
  using pypto::backend::Backend910;
  using pypto::backend::Backend950;
  using pypto::backend::GetAscend910TargetSpec;
  using pypto::backend::GetAscend950TargetSpec;
  TestTargetSpec(Backend910::Instance(), GetAscend910TargetSpec(), "910", "a2a3", "a3", "a2a3sim", true);
  TestTargetSpec(Backend950::Instance(), GetAscend950TargetSpec(), "950", "a5", "a5", "a5sim", false);
}
