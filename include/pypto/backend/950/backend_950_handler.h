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

#ifndef PYPTO_BACKEND_950_BACKEND_950_HANDLER_H_
#define PYPTO_BACKEND_950_BACKEND_950_HANDLER_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend_handler.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace backend {

/**
 * @brief BackendHandler implementation for Ascend950 (a5).
 *
 * Hardware cross-core pipe carries fractal-layout data directly, so the AIV
 * producer must materialise an adapter `tile.move` before tpush, but no GM
 * slot buffer is needed and the split-load tpop hazard does not apply.
 * Ptoas needs an extra `--pto-arch a5` selector.
 */
class Ascend950Handler : public BackendHandler {
 public:
  static const Ascend950Handler& Instance();

  [[nodiscard]] std::optional<SimtLimits> GetSimtLimits() const override;

  [[nodiscard]] std::string GetPtoTargetArch() const override {
    return GetAscend950TargetSpec().toolchain.pto_target_arch;
  }
  [[nodiscard]] const sync::ResourceCatalog& GetSyncResourceCatalog() const override;
  [[nodiscard]] bool SupportsRegType(const ir::RegType& type) const override;
  [[nodiscard]] std::string GetLaunchSpecCoreCountMethod() const override {
    return GetAscend950TargetSpec().toolchain.launch_spec_core_count_method;
  }
  [[nodiscard]] std::string GetDefaultSimPlatform() const override {
    return GetAscend950TargetSpec().toolchain.default_sim_platform;
  }
  [[nodiscard]] std::vector<std::string> GetExtraPtoasFlags() const override {
    return GetAscend950TargetSpec().toolchain.extra_ptoas_flags;
  }
  // A5 supports both packed FP4 formats; INT4/UINT4/HF4 stay rejected.
  [[nodiscard]] bool SupportsIncoreDataType(const DataType& dtype) const override {
    return dtype.GetBit() != 4;
  }
  [[nodiscard]] bool HonorsHighPrecisionAlgorithm() const override {
    return GetAscend950TargetSpec().toolchain.honors_high_precision_algorithm;
  }

  [[nodiscard]] int64_t GetUrmaScatterScratchBytes() const override;
  [[nodiscard]] bool RequiresGMPipeBuffer() const override {
    return GetAscend950CrossCoreSpec().requires_gm_pipe_buffer;
  }
  [[nodiscard]] bool SupportsLocalPipeDepth() const override {
    return GetAscend950CrossCoreSpec().supports_local_pipe_depth;
  }
  [[nodiscard]] bool SupportsC2VFixpipeEpilogue() const override {
    return GetAscend950CrossCoreSpec().supports_c2v_fixpipe_epilogue;
  }
  // Each A5 transport slot has a corresponding local consumer slot.
  [[nodiscard]] int GetC2VConsumerRingSlotCount(int slot_num, int local_slot_num) const override {
    return GetAscendC2VConsumerRingSlotCount(GetAscend950CrossCoreSpec(), slot_num, local_slot_num);
  }
  [[nodiscard]] bool RequiresSplitLoadTpopWorkaround() const override {
    return GetAscend950CrossCoreSpec().requires_split_load_tpop_workaround;
  }

  // A5 dispatches all six compare modes generically over the element type.
  [[nodiscard]] bool SupportsOrderingCompareDataType(const DataType& /*src_dtype*/) const override {
    return true;
  }
  [[nodiscard]] bool RequiresLevel3TmpScratch() const override {
    return GetAscend950TargetSpec().toolchain.requires_level3_tmp_scratch;
  }

  [[nodiscard]] bool RequiresVtoCFractalAdapt() const override {
    return GetAscend950CrossCoreSpec().requires_vto_c_fractal_adapt;
  }
  [[nodiscard]] bool RequiresRuntimeSubblockBridge() const override {
    return GetAscend950TargetSpec().kernel_abi.requires_runtime_subblock_bridge;
  }
  [[nodiscard]] bool RequiresNoSplitDualAivDispatch() const override {
    return GetAscend950TargetSpec().kernel_abi.requires_no_split_dual_aiv_dispatch;
  }
  [[nodiscard]] bool SplitsCubeToVectorTransportInHardware() const override {
    return GetAscend950CrossCoreSpec().splits_cube_to_vector_transport_in_hardware;
  }
  // A5 acc->mat tinsert accepts dst=f32, so the Mat scratch may stay f32.
  [[nodiscard]] bool RequiresLowPrecisionMatScratch() const override {
    return GetAscend950L0Spec().requires_low_precision_mat_scratch;
  }

  // A5 store pipe does NOT support bf16 atomic-add; require an fp32
  // accumulator + cast. Note the a5 `SetAtomicAdd<T>` static_assert *does*
  // list bfloat16_t, so the dispatch helper alone is not evidence either way.
  // What settles it is the pinned ST suite: a2a3 covers atomic-add into a bf16
  // destination (tstore_acc2gm case 60, `<1, float, bfloat16_t, bfloat16_t>`)
  // while the a5 port of that same case runs it with atomicType `<0, ...>`.
  [[nodiscard]] bool SupportsBf16AtomicAdd() const override { return false; }
  [[nodiscard]] bool SupportsVecFp8NzGmStore() const override { return true; }

  // A5 fix-pipe Acc->GM destination whitelist, non-quant branch: same set as
  // a2a3. ptoas rejects anything else at `pto.tstore` ("expects A5 acc tstore
  // dst element type to be i32/f32/f16/bf16") and pto-isa's a5 CheckStaticAcc
  // static_asserts the identical four.
  [[nodiscard]] bool SupportsAccToGmDtype(const DataType& dtype) const override {
    return dtype == DataType::INT32 || dtype == DataType::FP32 || dtype == DataType::FP16 ||
           dtype == DataType::BF16;
  }

  // A5 scale-bearing fix-pipe writeback, transcribed from pto-isa
  // `include/pto/npu/a5/common.hpp` `GetScalarPreQuantMode`:
  //   f32 -> i8/u8 (QF322B8_PRE), hf8 (QF322HIF8_PRE), f16 (QF322F16_PRE),
  //          bf16 (QF322BF16_PRE), fp8e4m3 (QF322FP8_PRE)
  //   i32 -> i8/u8 (REQ8), f16 (DEQF16), bf16 (QS322BF16_PRE)
  // The assembler is NOT the authority here: ptoas v0.61 verifies no dtype pair
  // for an a5 quantized tinsert (a measured `f32 -> f32` assembles cleanly) and
  // its tstore message even lists f32, yet pto-isa's table has no `f32 -> f32`
  // entry and returns `QuantMode_t::NoQuant` for it -- silently dropping the
  // scale on device. Keep this in step with pto-isa, not with ptoas.
  //
  // PTOAS 0.65 also emits the typed scaled `TINSERT` call on A5, fixing the
  // arch-independent overload ambiguity tracked by PTOAS#1570. Enable only the
  // INT32 -> FP16 Mat path validated for this feature; the wider A5 table below
  // remains available to Acc->GM without claiming untested Mat combinations.
  [[nodiscard]] bool SupportsFixpipePreQuant(const DataType& src, const DataType& dst,
                                             FixpipeDest dest) const override {
    if (dest == FixpipeDest::kMat) return src == DataType::INT32 && dst == DataType::FP16;
    // PTOAS 0.79 TEXTRACT accepts builtin FP8 formats but rejects !pto.hif8.
    if (dest == FixpipeDest::kExtractMat && dst == DataType::HF8) return false;
    const bool dst_is_byte = dst == DataType::INT8 || dst == DataType::UINT8;
    if (src == DataType::FP32) {
      return dst_is_byte || dst == DataType::HF8 || dst == DataType::FP16 || dst == DataType::BF16 ||
             dst == DataType::FP8E4M3FN;
    }
    if (src == DataType::INT32) {
      return dst_is_byte || dst == DataType::FP16 || dst == DataType::BF16;
    }
    return false;
  }

  [[nodiscard]] ir::TileView BuildCrossCoreTransferView(ir::MemorySpace dest_ms,
                                                        const ir::TileView& original_view) const override;

  /// Native single-instruction `pto.tcvt` pairs for this architecture
  /// (ISA Supported Conversions, pto-isa tcvt docs).
  [[nodiscard]] const TcvtAdjacency& GetTcvtAdjacency() const override;

  [[nodiscard]] uint32_t GetGmAccessGranularityBytes() const override {
    return GetAscend950TargetSpec().memory.gm_access_granularity_bytes;
  }
  [[nodiscard]] uint32_t GetL2CacheLineBytes() const override {
    return GetAscend950TargetSpec().memory.l2_cache_line_bytes;
  }
  [[nodiscard]] uint32_t GetRecommendedInnermostDimBytes() const override {
    return GetAscend950TargetSpec().memory.recommended_innermost_dim_bytes;
  }

  [[nodiscard]] bool SupportsMatToBiasMove(const DataType& source_dtype,
                                           const DataType& bias_dtype) const override {
    return (source_dtype == DataType::INT32 && bias_dtype == DataType::INT32) ||
           (bias_dtype == DataType::FP32 &&
            (source_dtype == DataType::FP32 || source_dtype == DataType::FP16 ||
             source_dtype == DataType::BF16));
  }

  [[nodiscard]] int GetL0FractalAlignment() const override { return GetAscend950L0Spec().fractal_alignment; }
  [[nodiscard]] int GetL0cMAlignment(const DataType& accumulator_dtype) const override {
    return GetAscend950L0Spec().GetL0cMAlignment(accumulator_dtype);
  }
  [[nodiscard]] int GetMinL0TileDim() const override { return GetAscend950L0Spec().min_l0_tile_dim; }
  [[nodiscard]] L0CostModel GetL0CostModel() const override;

 private:
  Ascend950Handler();
};

}  // namespace backend
}  // namespace pypto

#endif  // PYPTO_BACKEND_950_BACKEND_950_HANDLER_H_
