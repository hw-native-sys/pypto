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

#include <algorithm>
#include <any>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/backend/ascend/950/backend_950.h"
#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_cast_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_fixpipe_spec.h"
#include "pypto/backend/ascend/ascend_flat_gather_spec.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_local_software_pipeline_spec.h"
#include "pypto/backend/ascend/ascend_mx_spec.h"
#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/ascend/ascend_simt_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/ascend/ccu_collective_support.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_registry.h"
#include "pypto/backend/common/backend_type.h"
#include "pypto/backend/common/capability.h"
#include "pypto/backend/common/hardware_loop_capability.h"
#include "pypto/backend/common/layout_contract.h"
#include "pypto/backend/common/lowering_options.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/l0_tile_chooser.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/backend_capabilities.h"
#include "pypto/ir/verifier/verifier.h"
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
  pypto::ir::PassPipeline frontend_only;
  backend.PopulateLoweringPasses(frontend_only, {});
  assert(frontend_only.GetPassNames().empty());
  assert(backend.GetTargetName() == backend.GetTypeName());
  assert(backend.GetDefaultSimPlatform().empty());
  assert(backend.GetIsaMacroNames().empty());
  assert(!backend.FindIsaMacroResources("pto::comm::TPUT"));
  assert(!backend.GetSyncResourceCatalog());
  backend.RegisterExtension(&loop);
  assert(backend.GetCapabilities().empty() && !backend.HasCapability("other.extension"));
  const auto composite = [](const auto&) {
    return pypto::backend::OpSupportResult{pypto::backend::OpSupportStatus::Supported, ""};
  };
  backend.RegisterOpSupportRule("test.composite", composite);
  assert(ExpectValueError([&] {
           backend.RegisterOpSupportRule("test.composite", composite);
         }).find("test.composite") != std::string::npos);
  const auto unknown_op = backend.CheckOpSupport("test.absent");
  assert(unknown_op.status == pypto::backend::OpSupportStatus::Unsupported);
  assert(unknown_op.reason == "test.absent is not supported on backend 'test-target'");
  assert(backend.CheckOpSupport("test.composite").status == pypto::backend::OpSupportStatus::Supported);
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
  assert(backend.GetTargetName() == target_arch);
  assert(backend.GetDefaultSimPlatform() == sim_platform);
  const std::vector<std::string> flags{"--pto-arch", ptoas_arch};
  assert(spec.toolchain.pto_target_arch == target_arch);
  assert(spec.toolchain.extra_ptoas_flags == flags);
  assert(spec.toolchain.default_sim_platform == sim_platform);
  assert(spec.toolchain.launch_spec_core_count_method == "set_block_num");
  assert(spec.kernel_abi.uses_l2_bypass_alias_offset == is_910);
  assert(spec.kernel_abi.requires_runtime_subblock_bridge == is_910);
  assert(spec.kernel_abi.requires_no_split_dual_aiv_dispatch == is_910);
  assert(spec.kernel_abi.strips_no_split_single_lane_prologue_guard == !is_910);

  assert(spec.toolchain.requires_level3_tmp_scratch == is_910);
  assert(spec.toolchain.honors_high_precision_algorithm == !is_910);
  assert(spec.memory.gm_access_granularity_bytes == (is_910 ? 512U : 128U));
  assert(spec.memory.l2_cache_line_bytes == 512U);
  assert(spec.memory.recommended_innermost_dim_bytes == (is_910 ? 512U : 128U));
}

void TestL0Spec(const pypto::backend::Backend& backend, bool is_910) {
  using pypto::DataType;
  const auto& l0 = backend.RequireExtension<pypto::backend::AscendL0Spec>();
  assert(l0.fractal_alignment == 16 && l0.min_l0_tile_dim == 16);
  assert(l0.GetL0cMAlignment(DataType::INT32) == (is_910 ? 32 : 16));
  assert(l0.GetL0cMAlignment(DataType::FP32) == 16);
  assert(l0.requires_low_precision_mat_scratch == is_910);
  const auto tile = std::make_shared<pypto::ir::TileType>(std::vector<int64_t>{16, 16}, DataType::INT32);
  using pypto::ir::MemorySpace;
  using pypto::ir::utils::StaticPhysicalAllocationBytes;
  assert(StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, backend) == (is_910 ? 2048U : 1024U));
  assert(StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, &backend) ==
         StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, backend));
  assert(StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, nullptr) == 2048U);
  const auto& model = l0.cost_model;
  using Costs = pypto::backend::AscendL0CostModel;
  using Target = Costs::DrainTarget;
  using pypto::ir::utils::ChooseL0Tile;
  using pypto::ir::utils::L0TileConfig;
  using Op = Costs::VectorOp;
  const auto load = model.GmTransferCycles(MemorySpace::DDR, MemorySpace::Mat, 4096, 32);
  const auto large = model.GmTransferCycles(MemorySpace::DDR, MemorySpace::Mat, 65536, 128);
  assert(load && large && *load > 0 && *load < *large);
  assert(model.GmTransferCycles(MemorySpace::DDR, MemorySpace::Mat, 0, 0) == 0.0);
  assert(!model.GmTransferCycles(MemorySpace::DDR, MemorySpace::Left, 0, 0));
  assert(!model.GmTransferCycles(MemorySpace::Acc, MemorySpace::DDR, 4096, 32));
  assert(model.GmTransferCycles(MemorySpace::Mat, MemorySpace::DDR, 4096, 32).has_value() == is_910);
  const auto narrow = model.GmTransferCycles(MemorySpace::DDR, MemorySpace::Vec, 4096, 64);
  const auto wide = model.GmTransferCycles(MemorySpace::DDR, MemorySpace::Vec, 4096, 8);
  assert(narrow && wide && (is_910 ? *narrow > *wide : *narrow == *wide));
  assert(model.GmTransferCycles(MemorySpace::Vec, MemorySpace::DDR, 4096, 32).value() > 0);
  assert(model.VectorCycles(Op::Elementwise, 16, 128, DataType::FP16) == (is_910 ? 43 : 81));
  assert(model.VectorCycles(Op::Special, 16, 128, DataType::FP32) == (is_910 ? 96 : 136));
  assert(model.VectorCycles(Op::Reduction, 16, 128, DataType::FP16) == (is_910 ? 172 : 205));
  assert(model.VectorCycles(Op::Special, 0, 64, DataType::FP32) == 0);
  assert(!model.VectorCycles(Op::Special, 16, 64, DataType::INT8));
  assert(model.bw_l0a == (is_910 ? 129.7 : 256));
  assert(model.bw_l0b == (is_910 ? 85.4 : 256));
  assert(model.bw_drain == (is_910 ? 118.0 : 128.0));
  assert(model.drain_fixed_cycles == (is_910 ? 164.0 : 200.0));
  assert(model.drain_row_cycles == (is_910 ? 4.45 : 0.0));
  assert(model.drain_penalty_cycles == (is_910 ? 2.6 : 0.0));
  assert(model.drain_c0_bytes == 32);
  assert(model.mad_head_cycles == (is_910 ? 21 : 97));
  assert(model.mad_k_fractal_bytes == 32);
  assert(model.mad_fp32_passes == (is_910 ? 2 : 8));
  assert(model.MadCycles(16, 64, 32, 16) == (is_910 ? 29 : 109));
  assert(model.MadCycles(64, 64, 64, 32) == (is_910 ? 277 : 1121));
  const double nd = model.DrainCycles(48, 80, 4, Target::Nd);
  const double nz = model.DrainCycles(48, 80, 4, Target::Nz);
  assert(nz == model.DrainCycles(80, 48, 4, Target::Nz));
  assert(nd != model.DrainCycles(80, 48, 4, Target::Nd));
  assert(std::abs(nz - (is_910 ? 382.2 : 298.0)) < 0.05 * nz);
  if (is_910) {
    assert(std::abs(nd - 876.8) < 1e-9);
    assert(model.DrainCycles(48, 80, 4, Target::Mat) == nd);
  } else {
    // Held-out 950DT ND window (599 cycles observed) and on-chip writeback.
    assert(std::abs(nd - 599.0) < 0.1 * 599.0);
    assert(model.DrainCycles(48, 80, 4, Target::Mat) == 99);
    assert(model.MoveCycles(MemorySpace::Right, 8192) == 60);
  }

  // Force one output window. Only the chooser should account for overlap.
  // Cover the same K peel when the last MAD is smaller than its predecessors.
  L0TileConfig cfg;
  cfg.cost_model = model;
  cfg.M = cfg.min_m = 48;
  cfg.N = cfg.min_n = 80;
  cfg.min_k = 32;
  cfg.l0a_bytes = 2 * 2 * 48 * 32;
  cfg.l0b_bytes = 2 * 2 * 80 * 32;
  cfg.l0c_bytes = 48 * 80 * 4;
  cfg.allow_k_boundary = true;
  cfg.price_direct_store_edges = true;
  for (const auto target : {Target::Nd, Target::Nz, Target::Mat}) {
    cfg.drain_target = target;
    for (int k : {32, 80}) {
      cfg.K = k;
      const auto result = ChooseL0Tile(cfg);
      assert(result.m == 48 && result.n == 80 && result.k == 32);
      double moves = 0;
      int64_t mad = 0;
      for (int offset = 0; offset < k; offset += 32) {
        const int depth = std::min(32, k - offset);
        moves += model.MoveCycles(MemorySpace::Left, 2 * 48 * depth);
        moves += model.MoveCycles(MemorySpace::Right, 2 * 80 * depth);
        mad += model.MadCycles(48, depth, 80, 16);
      }
      const double cycles = std::max(moves, static_cast<double>(mad)) + model.DrainCycles(48, 80, 4, target);
      assert(result.estimated_cost_cycles == std::llround(cycles));
    }
  }
}

void TestCrossCore(const pypto::backend::Backend& backend, bool is_910) {
  using pypto::ir::MemorySpace;
  using pypto::ir::TileLayout;
  using pypto::ir::TileView;
  const auto& cc = backend.RequireExtension<pypto::backend::AscendCrossCoreSpec>();
  assert(cc.requires_gm_pipe_buffer == is_910);
  assert(cc.requires_vto_c_fractal_adapt == !is_910);
  assert(cc.splits_cube_to_vector_transport_in_hardware == !is_910);
  assert(cc.supports_c2v_fixpipe_epilogue == !is_910);
  assert(cc.supports_local_pipe_depth == is_910);
  assert(cc.requires_split_load_tpop_workaround == is_910);
  assert(cc.rejects_mixed_bf16_nz_vec_to_mat_assemble == !is_910);
  assert(cc.supports_fp32_nz_vec_to_mat_insert == !is_910);
  assert(cc.c2v_consumer_ring_uses_transport_slots == !is_910);

  const int slots = pypto::backend::GetAscendC2VConsumerRingSlotCount(cc, 7, 3);
  assert(slots == (is_910 ? 3 : 7));
  TileView original;
  original.fractal = 1024;
  for (const auto space : {MemorySpace::Vec, MemorySpace::Mat, MemorySpace::Left, MemorySpace::Right}) {
    const auto view = pypto::backend::BuildAscendCrossCoreTransferView(cc, space, original);
    assert(view.blayout == (space == MemorySpace::Vec ? original.blayout : TileLayout::col_major));
    assert(view.slayout == (space == MemorySpace::Vec ? original.slayout : TileLayout::row_major));
    assert(view.fractal == original.fractal);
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
  assert((buffer != nullptr) == is_910);
  assert((pipeline != nullptr) == is_910);
  assert((simt != nullptr) == !is_910);
  assert((reg != nullptr) == !is_910);
  assert((urma != nullptr) == !is_910);
  assert((mx != nullptr) == !is_910);

  assert((backend.GetExtension<b::CcuCollectiveSupport>() != nullptr) == !is_910);
  using pypto::DataType;
  using pypto::ir::RegKind;
  using pypto::ir::RegType;
  const RegType fp32(64, DataType::FP32, RegKind::VecReg);
  if (is_910) {
    assert(buffer->supports_selection && buffer->supports_conversion_and_indexed_ops);
    assert(pipeline->supports_runtime_bound);
    return;
  }
  assert(mx->scale_addr_shift == 4);
  assert(urma->scatter_scratch_bytes == 4608);
  assert(simt->max_threads == 2048 && (simt->max_block_dims == std::array<int, 3>{2048, 2048, 2048}));
  assert((simt->register_tiers ==
          std::vector<std::pair<int, int>>{{256, 128}, {512, 64}, {1024, 32}, {2048, 16}}));
  assert(reg->SupportsRegType(fp32));
  assert(reg->SupportsRegType(RegType(64, DataType::BOOL, RegKind::MaskReg)));
  assert(reg->SupportsRegType(*RegType::GetUReg()));
  const RegType i64(64, DataType::INT64, RegKind::VecReg);
  assert(!reg->SupportsRegType(i64));
}

using pypto::DataType;
namespace ir = pypto::ir;
namespace b = pypto::backend;
using Kwargs = std::vector<std::pair<std::string, std::any>>;

ir::VarPtr Tile(DataType dtype, ir::MemorySpace space) {
  auto type =
      std::make_shared<ir::TileType>(std::vector<int64_t>{16, 32}, dtype, std::nullopt, std::nullopt, space);
  return std::make_shared<ir::Var>("tile", type, ir::Span::unknown());
}

ir::CallPtr Call(const std::string& op, std::vector<ir::ExprPtr> args, Kwargs kwargs = {},
                 ir::TypePtr result = ir::GetUnknownType()) {
  return std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp(op), std::move(args),
                                    std::move(kwargs), std::move(result), ir::Span::unknown());
}

void TestVecLayoutContracts() {
  using b::LayoutContract;
  using b::LayoutPattern;
  using b::LayoutSlot;
  using b::TileLayoutSpec;
  constexpr auto vec = ir::MemorySpace::Vec;
  constexpr LayoutSlot src{LayoutSlot::Kind::Input, 0, vec};
  constexpr LayoutSlot dst{LayoutSlot::Kind::Output, 0, vec};
  const auto nd = b::ND();
  const auto dn = b::DN();
  const auto tile = Tile(DataType::FP32, vec);
  const auto call = Call("tile.exp", {tile}, {}, tile->GetType());

  // Missing contracts must also be caught for an emitter outside tile.*.
  TestBackend backend;
  backend.FinalizeOpRegistration("custom.missing", {});
  assert(ExpectValueError([&] { b::ValidateAscendVecLayouts(backend); }).find("custom.missing") !=
         std::string::npos);
  const auto reject = [&](const LayoutContract& contract) {
    assert(ExpectValueError([&] {
             backend.RegisterOp("custom.invalid").f_codegen({}).set_layout_contract(contract);
           }).find("custom.invalid") != std::string::npos);
    assert(!backend.GetOpInfo("custom.invalid"));
  };
  reject({});
  reject({{}});
  reject({{{src, b::OneOf{}}}});
  reject({{{src, b::Any{" \t\n"}}}});
  reject({{{src, nd}, {src, dn}}});
  reject({{{dst, b::SameAs{src}}}});
  reject({{{dst, b::TransposeOf{src}}, {src, b::SameAs{dst}}}});
  assert(ExpectValueError([&] {
           backend.RegisterOp("custom.empty").set_layout_contract(b::LayoutContractFunc{});
         }).find("custom.empty") != std::string::npos);
  auto invalid = [](const b::LayoutContext&) { return LayoutContract{{}}; };
  const LayoutContract alternatives{{{src, nd}, {dst, dn}}, {{src, dn}, {dst, nd}}};
  assert(ExpectValueError([&] {
           backend.RegisterOp("custom.mixed").set_layout_contract(alternatives).set_layout_contract(invalid);
         }).find("custom.mixed") != std::string::npos);
  backend.RegisterOp("tile.exp").set_layout_contract(invalid).f_codegen({});
  assert(ExpectValueError([&] { (void)backend.GetLayoutContract(call); }).find("tile.exp") !=
         std::string::npos);
  TestBackend incomplete;
  incomplete.RegisterOp("tile.exp").set_layout_contract(LayoutContract{{{src, nd}}}).f_codegen({});
  assert(ExpectValueError([&] { (void)incomplete.GetLayoutContract(call); }).find("result 0") !=
         std::string::npos);

  TestBackend fixed;
  fixed.RegisterOp("tile.exp").set_layout_contract(alternatives).f_codegen({});
  assert(fixed.GetLayoutContract(call).size() == 2);
  assert(!fixed.GetInputTileLayout("tile.exp", 0));
  constexpr LayoutSlot other{LayoutSlot::Kind::Input, 1, vec};
  const LayoutContract related{{{src, nd}, {other, b::SameAs{src}}, {dst, b::TransposeOf{other}}}};
  assert(b::RequiredFlatOrder(related, other) == ir::TileLayout::row_major);
  assert(b::RequiredFlatOrder(related, dst) == ir::TileLayout::col_major);
  const b::OneOf boxed{{LayoutPattern::Exact(TileLayoutSpec::ZZ(32))}};
  // Combining alternatives preserves each pattern's fractal matching rule.
  const b::LayoutExpr mixed = b::OneOf{nd, boxed};
  assert(b::MatchesLayout(mixed, TileLayoutSpec::ND(), {}));
  assert(b::MatchesLayout(mixed, TileLayoutSpec::ZZ(32), {}));
  assert(!b::MatchesLayout(mixed, TileLayoutSpec::ZZ(512), {}));
  assert(!b::MatchesLayout(mixed, TileLayoutSpec::DN(), {}));
  fixed.RegisterOp("custom.boxed").set_layout_contract(LayoutContract{{{src, boxed}}}).f_codegen({});
  assert(!fixed.GetInputTileLayout("custom.boxed", 0));
  assert(LayoutPattern::Order(TileLayoutSpec::NZ()).Matches(TileLayoutSpec::NZ(1024)));
  assert(!LayoutPattern::Exact(TileLayoutSpec::NZ()).Matches(TileLayoutSpec::NZ(1024)));
  assert(!LayoutPattern::Order(TileLayoutSpec::ND()).Matches(TileLayoutSpec::ZZ(32)));
  assert(b::MatchesLayout(b::TransposeOf{src}, TileLayoutSpec::DN(), {call, nullptr}));
  assert(!b::MatchesLayout(b::SameAs{src}, TileLayoutSpec::DN(), {call, nullptr}));

  for (const b::Backend* target :
       std::array<const b::Backend*, 2>{&b::Backend910::Instance(), &b::Backend950::Instance()}) {
    b::ValidateAscendVecLayouts(*target);
    // Cross-check exemptions once the IR registry is fully initialized.
    const auto& registry = ir::OpRegistry::GetInstance();
    for (const auto& name : target->GetRegisteredOpNames()) {
      if (!registry.IsRegistered(name)) continue;
      const auto& entry = registry.GetEntry(name);
      const auto& memory = entry.GetMemorySpec();
      if (target->HasLayoutContract(name)) {
        // Include optional Vec scratch even when the common overload omits it.
        if (!memory) continue;
        const auto& spec = *memory;
        std::vector<ir::ExprPtr> args(entry.GetArgumentCount(), std::make_shared<ir::ConstInt>(
                                                                    0, DataType::INDEX, ir::Span::unknown()));
        for (size_t i = 0; i < spec.input_constraints.size(); ++i) {
          const auto& spaces = spec.input_constraints[i];
          if (std::find(spaces.begin(), spaces.end(), vec) != spaces.end()) args.at(i) = tile;
        }
        // When the IR declares input spaces, fixed layouts are only meaningful
        // on the Vec positions. A scalar between a source and a workspace
        // still counts towards arity but has no tile order of its own.
        if (!spec.input_constraints.empty()) {
          for (size_t i = 0; i < args.size(); ++i) {
            if (args[i] != tile) assert(!target->GetInputTileLayout(name, i));
          }
        }
        ir::TypePtr result = ir::GetUnknownType();
        if (spec.deduce_output_memory && spec.deduce_output_memory({}) == vec) {
          result = tile->GetType();
          if (entry.GetOutputArity() > 1) {
            result =
                std::make_shared<ir::TupleType>(std::vector<ir::TypePtr>(entry.GetOutputArity(), result));
          }
        }
        (void)target->GetLayoutContract(Call(name, std::move(args), {}, result));
        continue;
      }
      if (entry.HasRetargetableMemoryKwarg()) {
        // This address-only binding accepts a target_memory kwarg but
        // type deduction limits it to the two MX scale memories.
        assert(name == "tile.bind_scale_addr");
        assert(entry.GetExecutionMemoryAccessEvidence() == ir::ExecutionMemoryAccessEvidence::NoAccess);
        const auto span = ir::Span::unknown();
        auto shape = std::make_shared<ir::MakeTuple>(ir::As<ir::TileType>(tile->GetType())->shape_, span);
        assert(ExpectValueError([&] {
                 (void)registry.Create(name, {tile, shape, shape}, {{"target_memory", vec}}, span);
               }).find("LeftScale or RightScale") != std::string::npos);
      }
      if (entry.OutputMemoryInheritsInput()) {
        // GM tensor views and explicit L0 / MX destinations cannot inherit Vec.
        assert(name == "tensor.view" || name == "tile.tget_scale_addr" || name == "tile.extract_into");
      }
      assert(entry.GetWorkspaceArgs().empty());
      if (!memory) continue;
      const auto& spec = *memory;
      for (const auto& slots : spec.input_constraints) {
        assert(std::find(slots.begin(), slots.end(), vec) == slots.end());
      }
      assert(!spec.deduce_output_memory || spec.deduce_output_memory({}) != vec);
    }
    assert(target->GetInputTileLayout("tile.gather", 1) == ir::TileLayout::row_major);
    const auto gather = Call("tile.gather", {tile, tile, tile}, {}, tile->GetType());
    const auto layouts = target->GetLayoutContract(gather);
    const auto* tmp = b::FindLayoutExpr(layouts.at(0), {LayoutSlot::Kind::Input, 2, vec});
    assert(tmp && (std::holds_alternative<b::Any>(*tmp) == (target == &b::Backend950::Instance())));
    assert(b::RequiredFlatOrder(layouts, src) == ir::TileLayout::row_major);
    assert(!target->GetInputTileLayout("tile.gather", 0));
  }
}

void ExpectSupport(const b::Backend& backend, const ir::CallPtr& call, bool supported) {
  const auto result = backend.CheckOpSupport(call);
  assert(result.status == (supported ? b::OpSupportStatus::Supported : b::OpSupportStatus::Unsupported));
  assert(result.reason.empty() == supported);
}

void TestStorageRules(const b::Backend& backend, bool is_910) {
  using ir::MemorySpace;
  const auto& l0 = backend.RequireExtension<b::AscendL0Spec>();
  assert(l0.acc_to_nz_gm_store_max_cols == 4095);
  const Kwargs atomic{{"atomic", static_cast<int>(ir::AtomicType::kAdd)}};
  const Kwargs scaled{{"pre_quant", 0.5}};
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{}, ir::Span::unknown());
  auto store = [&](DataType src, MemorySpace space, DataType dst, const Kwargs& kwargs, bool nz = false) {
    ir::TensorView view;
    if (nz) view.layout = ir::TensorLayout::NZ;
    auto type = std::make_shared<ir::TensorType>(std::vector<int64_t>{16, 32}, dst, std::nullopt, view);
    auto out = std::make_shared<ir::Var>("out", type, ir::Span::unknown());
    return Call("tile.store", {Tile(src, space), offsets, out}, kwargs);
  };
  auto atomic_store = store(DataType::BF16, MemorySpace::Vec, DataType::BF16, atomic);
  ExpectSupport(backend, atomic_store, true);
  ExpectSupport(backend,
                Call("pld.tile.remote_store", {atomic_store->args_[0], atomic_store->args_[2]}, atomic),
                is_910);

  for (DataType dst : {DataType::INT8, DataType::INT32, DataType::FP32, DataType::FP16, DataType::BF16}) {
    // Pick a reachable source to isolate the destination whitelist.
    const bool allowed = dst != DataType::INT8;
    const auto src = dst == DataType::INT32 ? DataType::INT32 : DataType::FP32;
    ExpectSupport(backend, store(src, MemorySpace::Acc, dst, {}), allowed);
  }
  ExpectSupport(backend, store(DataType::INT32, MemorySpace::Acc, DataType::FP16, {}), false);
  ExpectSupport(backend, store(DataType::INT32, MemorySpace::Acc, DataType::FP16, scaled), true);
  ExpectSupport(backend, store(DataType::FP32, MemorySpace::Acc, DataType::FP16, scaled), !is_910);
  const auto& fixpipe = backend.RequireExtension<b::AscendFixpipeSpec>();
  using Dest = b::FixpipeDest;
  assert(fixpipe.SupportsFixpipePreQuant(DataType::FP32, DataType::FP16, Dest::kGm, false) == !is_910);
  ExpectSupport(backend, store(DataType::FP32, MemorySpace::Acc, DataType::FP32, scaled), !is_910);
  assert(fixpipe.SupportsFixpipePreQuant(DataType::FP32, DataType::FP32, Dest::kGm, false) == !is_910);
  assert(!fixpipe.SupportsFixpipePreQuant(DataType::FP32, DataType::FP32, Dest::kMat, false));
  assert(!fixpipe.SupportsFixpipePreQuant(DataType::FP32, DataType::FP32, Dest::kExtractMat, false));
  ExpectSupport(backend, store(DataType::FP8E4M3FN, MemorySpace::Vec, DataType::FP8E4M3FN, {}, true),
                !is_910);
  ExpectSupport(backend, store(DataType::FP32, MemorySpace::Acc, DataType::FP32, {}, true), true);

  for (DataType src : {DataType::INT32, DataType::FP32}) {
    auto mat = Tile(DataType::FP16, MemorySpace::Mat);
    // Both targets dequantize INT32 to FP16, and A5 also scales FP32 to FP16.
    const bool supported = src == DataType::INT32 || !is_910;
    ExpectSupport(backend, Call("tile.assemble", {mat, Tile(src, MemorySpace::Acc), offsets}, scaled),
                  supported);
    assert(fixpipe.SupportsFixpipePreQuant(src, DataType::FP16, Dest::kMat, false) == supported);
  }
  for (DataType src : {DataType::FP16, DataType::BF16, DataType::INT32}) {
    const bool allowed = src == DataType::FP16 || (src == DataType::BF16 && !is_910);
    const auto bias = Tile(DataType::FP32, MemorySpace::Bias);
    ExpectSupport(backend, Call("tile.move", {Tile(src, MemorySpace::Mat)}, {}, bias->GetType()), allowed);
    assert(l0.SupportsMatToBiasMove(src, DataType::FP32) == allowed);
  }
  const auto unresolved_src = std::make_shared<ir::Var>(
      "src", std::make_shared<ir::TileType>(std::vector<int64_t>{16, 32}, DataType::BF16),
      ir::Span::unknown());
  const auto unresolved_dst = std::make_shared<ir::TileType>(std::vector<int64_t>{16, 32}, DataType::FP32);
  const auto unresolved_move =
      backend.CheckOpSupport(Call("tile.move", {unresolved_src}, {}, unresolved_dst));
  assert(unresolved_move.status == b::OpSupportStatus::Unknown && !unresolved_move.reason.empty());
  const auto unresolved_src_only = backend.CheckOpSupport(
      Call("tile.move", {unresolved_src}, {}, Tile(DataType::FP32, MemorySpace::Bias)->GetType()));
  assert(unresolved_src_only.status == b::OpSupportStatus::Unknown && !unresolved_src_only.reason.empty());
}

void TestSupportAndAliasRules(const b::Backend& backend, bool is_910) {
  const auto supported = b::OpSupportStatus::Supported;
  const auto unsupported = b::OpSupportStatus::Unsupported;
  auto unknown = backend.CheckOpSupport(ir::CallPtr{});
  assert(unknown.status == b::OpSupportStatus::Unknown && unknown.reason == "call has no operator");
  assert(!backend.GetOpAliasRule(nullptr));
  const auto no_op = std::make_shared<ir::Call>(nullptr, std::vector<ir::ExprPtr>{}, ir::Span::unknown());
  assert(backend.CheckOpSupport(no_op).status == b::OpSupportStatus::Unknown);
  assert(!backend.GetOpAliasRule(no_op));
  const std::string missing = "unregistered.op";
  const auto missing_call = std::make_shared<ir::Call>(std::make_shared<ir::Op>(missing),
                                                       std::vector<ir::ExprPtr>{}, ir::Span::unknown());
  assert(backend.CheckOpSupport(missing).reason ==
         missing + " is not supported on backend '" + backend.GetTypeName() + "'");
  assert(backend.CheckOpSupport(missing_call).status == unsupported);
  assert(backend.CheckOpSupport(missing_call).reason == backend.CheckOpSupport(missing).reason);
  assert(!backend.GetOpAliasRule(missing_call));
  assert(backend.CheckOpSupport("tile.matmul_mx").status == (is_910 ? unsupported : supported));
  ExpectSupport(backend, Call("tile.matmul_mx", {}), !is_910);
  assert(backend.CheckOpSupport("tile.cmp").status == supported);
  for (const auto* op : {"buffer.cast", "buffer.gather"}) {
    assert(backend.CheckOpSupport(op).status == (is_910 ? supported : unsupported));
  }
  assert(backend.CheckOpSupport("buffer.copy").status == supported);

  const auto src = Tile(DataType::INT32, ir::MemorySpace::Vec);
  const auto scalar = std::make_shared<ir::ConstInt>(0, DataType::INT32, ir::Span::unknown());
  for (int mode = 0; mode < 6; ++mode) {
    ExpectSupport(backend, Call("tile.cmp", {src, src}, {{"cmp_type", mode}}), mode < 2 || !is_910);
    ExpectSupport(backend, Call("tile.cmps", {src, scalar}, {{"cmp_type", mode}}), mode < 2 || !is_910);
  }
  const auto missing_cmp_type = backend.CheckOpSupport(Call("tile.cmp", {src, src}));
  assert(missing_cmp_type.status == b::OpSupportStatus::Unknown && !missing_cmp_type.reason.empty());
  const auto missing_cmps_type = backend.CheckOpSupport(Call("tile.cmps", {src, scalar}));
  assert(missing_cmps_type.status == b::OpSupportStatus::Unknown && !missing_cmps_type.reason.empty());
  auto prelu = backend.GetOpAliasRule(Call("tile.prelu", {src, src, src}));
  if (is_910) {
    assert(!prelu);
  } else {
    assert(prelu && prelu->forbidden_output_alias_args == std::vector<size_t>({0, 1}));
  }
  auto cast_aliases = [&](DataType from, DataType to) {
    auto call =
        Call("tile.cast", {Tile(from, ir::MemorySpace::Vec)}, {}, Tile(to, ir::MemorySpace::Vec)->GetType());
    return backend.GetOpAliasRule(call).value().forbidden_output_alias_args.value();
  };
  assert(cast_aliases(DataType::FP32, DataType::FP16) ==
         (is_910 ? std::vector<size_t>{0} : std::vector<size_t>{}));
  assert(cast_aliases(DataType::FP16, DataType::FP32) == std::vector<size_t>{0});
  // The packed FP4 encoder clears its output before loading the BF16 input.
  assert(cast_aliases(DataType::BF16, DataType::FP4E1M2X2) == std::vector<size_t>{0});
  assert(cast_aliases(DataType::BF16, DataType::FP4E2M1X2) == std::vector<size_t>{0});
  assert(cast_aliases(DataType::FP32, DataType::INT32).empty());
  const auto incomplete = backend.GetOpAliasRule(Call("tile.cast", {nullptr}));
  assert(incomplete && incomplete->forbidden_output_alias_args &&
         incomplete->forbidden_output_alias_args->empty());

  const auto& casts = backend.RequireExtension<b::AscendCastSpec>();
  assert(&casts == (is_910 ? &b::GetAscend910CastSpec() : &b::GetAscend950CastSpec()));
  assert(!casts.edges.empty());
  assert(backend.GetExtension<b::AscendFlatGatherSpec>() ==
         (is_910 ? nullptr : &b::GetAscend950FlatGatherSpec()));
  const auto& spec = backend.RequireExtension<b::AscendTargetSpec>();
  for (DataType dtype : {DataType::FP32, DataType::FP4E2M1X2, DataType::FP4E1M2X2, DataType::INT4,
                         DataType::UINT4, DataType::HF4}) {
    const bool allowed = dtype == DataType::FP32 || (!is_910 && dtype.IsPackedFp4());
    const auto result = b::CheckAscendIncoreDataTypeSupport(spec, dtype);
    assert(result.status == (allowed ? supported : unsupported));
    assert(result.reason.empty() == allowed);
  }
}

void TestBuiltInBackends() {
  namespace b = pypto::backend;
  const auto& backends = b::GetBuiltInBackends();
  assert(backends.size() == 2);
  // This negative test needs an unregistered value of the scoped enum's underlying int type.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  constexpr b::BackendType unknown{-1};
  assert(b::BackendTypeToString(unknown) == "Unknown");
  assert(ExpectValueError([] { (void)b::GetBackendInstance(unknown); }).find("unexpected BackendType") !=
         std::string::npos);
  assert(backends[0] == &b::Backend910::Instance());
  assert(backends[1] == &b::Backend950::Instance());
  for (const auto* backend : backends) {
    const bool is_910 = backend == &b::Backend910::Instance();
    const auto type = is_910 ? b::BackendType::Ascend910 : b::BackendType::Ascend950;
    assert(b::BackendRegistry::Instance().IsRegistered(backend->GetTypeName()));
    assert(b::GetBackendInstance(type) == backend);
    assert(b::BackendTypeToString(type) == (is_910 ? "Ascend910" : "Ascend950"));
    ir::PassPipeline pipeline;
    backend->PopulateLoweringPasses(pipeline, b::BackendLoweringOptions{});
    const auto names = pipeline.GetPassNames();
    assert(!names.empty() && names.front() == "LowerCompositeOps" && names.back() == "LowerTileToBuffer");
    assert(!backend->GetIsaMacroNames().empty());
    assert(backend->FindIsaMacroResources("pto::comm::TPUT"));
    const auto source = Tile(DataType::FP32, ir::MemorySpace::Vec);
    auto extract = Call("tile.extract", {source}, {}, source->GetType());
    assert(ir::GetFixpipeExtractError(*backend, extract).empty());
    extract = Call("tile.extract", {source}, {{"pre_relu", true}}, source->GetType());
    assert(ir::GetFixpipeExtractError(*backend, extract) ==
           "tile.extract FIXPIPE requires an Acc source and Mat destination");
    TestSupportAndAliasRules(*backend, is_910);
    assert(backend->HasCapability(b::ir_capabilities::kHardwareLoop) == !is_910);
    assert(!backend->HasCapability("unknown.feature"));
    for (const auto& cap : backend->GetCapabilities()) {
      assert(!cap.summary.empty() && backend->HasCapability(cap.id));
    }
    for (const char* name : {"reg.add", "simt.thread_idx", "tensor.quant", "tile.tquant_mx"}) {
      assert((backend->CheckOpSupport(name).status == b::OpSupportStatus::Supported) != is_910);
    }
    auto span = ir::Span::unknown();
    auto empty = std::make_shared<ir::SeqStmts>(std::vector<ir::StmtPtr>{}, span);
    auto region = std::make_shared<ir::RegScopeStmt>("regs", empty, span);
    auto vf =
        std::make_shared<ir::Function>("vf", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{},
                                       std::vector<ir::TypePtr>{}, region, span, ir::FunctionType::VF);
    auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{vf}, "P", span);
    assert((backend->CheckStmtSupport(region, false).status == b::OpSupportStatus::Unsupported) == is_910);
    auto iv = std::make_shared<ir::Var>("i", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
    auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, span);
    auto two = std::make_shared<ir::ConstInt>(2, DataType::INDEX, span);
    auto one = std::make_shared<ir::ConstInt>(1, DataType::INDEX, span);
    auto loop_body = std::make_shared<ir::ControlFlowBody>(empty, std::vector<ir::ExprPtr>{}, span);
    auto hw_loop = std::make_shared<ir::ForStmt>(iv, zero, two, one, std::vector<ir::IterArgPtr>{}, loop_body,
                                                 std::vector<ir::VarPtr>{}, span, ir::ForKind::Sequential,
                                                 std::vector<std::pair<std::string, std::any>>{},
                                                 std::vector<std::string>{}, ir::HardwareLoopPolicy::Require);
    assert(backend->CheckStmtSupport(hw_loop, /*in_reg_scope=*/false).status ==
           b::OpSupportStatus::Unsupported);
    assert((backend->CheckStmtSupport(hw_loop, /*in_reg_scope=*/true).status ==
            b::OpSupportStatus::Unsupported) == is_910);
    assert((backend->CheckFunctionSupport(vf).status == b::OpSupportStatus::Unsupported) == is_910);
    assert((backend->CheckTypeSupport(ir::RegType::GetUReg(), true).status ==
            b::OpSupportStatus::Unsupported) == is_910);
    assert(ir::VerifyBackendCapabilities(program, *backend).size() == (is_910 ? 2 : 0));
    TestStorageRules(*backend, is_910);
    TestL0Spec(*backend, is_910);
    TestCrossCore(*backend, is_910);
    TestOptionalExtensions(*backend, is_910);
    const auto* catalog = backend->GetExtension<pypto::sync::ResourceCatalog>();
    assert(catalog && catalog == backend->GetSyncResourceCatalog());
    assert(catalog == pypto::sync::FindResourceCatalog(is_910 ? "a2a3" : "a5"));
  }
  assert(pypto::sync::FindResourceCatalog("unknown") == nullptr);
}

}  // namespace

int main() {
  try {
    TestBuiltInBackends();
    TestExtensionRegistration();
    TestVecLayoutContracts();
    using pypto::backend::Backend910;
    using pypto::backend::Backend950;
    using pypto::backend::GetAscend910TargetSpec;
    using pypto::backend::GetAscend950TargetSpec;
    TestTargetSpec(Backend910::Instance(), GetAscend910TargetSpec(), "910", "a2a3", "a3", "a2a3sim", true);
    TestTargetSpec(Backend950::Instance(), GetAscend950TargetSpec(), "950", "a5", "a5", "a5sim", false);
  } catch (const std::exception& error) {
    std::cerr << "Backend extension test failed: " << error.what() << '\n';
    return 1;
  }
}
