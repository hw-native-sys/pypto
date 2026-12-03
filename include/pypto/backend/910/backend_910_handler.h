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

#ifndef PYPTO_BACKEND_910_BACKEND_910_HANDLER_H_
#define PYPTO_BACKEND_910_BACKEND_910_HANDLER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_local_software_pipeline_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend_handler.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace backend {

/**
 * @brief BackendHandler implementation for Ascend910 (a2a3).
 *
 * Cross-core data is routed via GM, so the AIV side does not need a fractal
 * adapter; the GM-backed slot buffer must be injected by ExpandMixedKernel;
 * the AIV split-load tpop hazard workaround applies on this backend only.
 */
class Ascend910Handler : public BackendHandler {
 public:
  static const Ascend910Handler& Instance();

  [[nodiscard]] std::string GetPtoTargetArch() const override {
    return GetAscend910TargetSpec().toolchain.pto_target_arch;
  }
  [[nodiscard]] const sync::ResourceCatalog& GetSyncResourceCatalog() const override;
  [[nodiscard]] std::string GetLaunchSpecCoreCountMethod() const override {
    return GetAscend910TargetSpec().toolchain.launch_spec_core_count_method;
  }
  [[nodiscard]] std::string GetDefaultSimPlatform() const override {
    return GetAscend910TargetSpec().toolchain.default_sim_platform;
  }
  [[nodiscard]] std::vector<std::string> GetExtraPtoasFlags() const override {
    return GetAscend910TargetSpec().toolchain.extra_ptoas_flags;
  }
  [[nodiscard]] bool HonorsHighPrecisionAlgorithm() const override {
    return GetAscend910TargetSpec().toolchain.honors_high_precision_algorithm;
  }

  [[nodiscard]] bool RequiresGMPipeBuffer() const override {
    return GetAscend910CrossCoreSpec().requires_gm_pipe_buffer;
  }
  [[nodiscard]] bool SupportsRuntimeBoundLocalSoftwarePipeline() const override {
    return GetAscend910LocalSoftwarePipelineSpec().supports_runtime_bound;
  }
  [[nodiscard]] bool SupportsC2VFixpipeEpilogue() const override {
    return GetAscend910CrossCoreSpec().supports_c2v_fixpipe_epilogue;
  }
  [[nodiscard]] int GetC2VConsumerRingSlotCount(int slot_num, int local_slot_num) const override {
    return GetAscendC2VConsumerRingSlotCount(GetAscend910CrossCoreSpec(), slot_num, local_slot_num);
  }
  [[nodiscard]] bool SupportsLocalPipeDepth() const override {
    return GetAscend910CrossCoreSpec().supports_local_pipe_depth;
  }
  [[nodiscard]] bool RequiresSplitLoadTpopWorkaround() const override {
    return GetAscend910CrossCoreSpec().requires_split_load_tpop_workaround;
  }

  // A2/A3 has no int32 ordering compare; pto-isa substitutes an equality
  // mask instead of failing (pto-isa issue #321).
  [[nodiscard]] bool SupportsOrderingCompareDataType(const DataType& src_dtype) const override {
    return src_dtype != DataType::INT32;
  }
  [[nodiscard]] bool RequiresLevel3TmpScratch() const override {
    return GetAscend910TargetSpec().toolchain.requires_level3_tmp_scratch;
  }

  [[nodiscard]] bool RequiresVtoCFractalAdapt() const override {
    return GetAscend910CrossCoreSpec().requires_vto_c_fractal_adapt;
  }
  [[nodiscard]] bool RequiresRuntimeSubblockBridge() const override {
    return GetAscend910TargetSpec().kernel_abi.requires_runtime_subblock_bridge;
  }
  [[nodiscard]] bool RequiresNoSplitDualAivDispatch() const override {
    return GetAscend910TargetSpec().kernel_abi.requires_no_split_dual_aiv_dispatch;
  }
  [[nodiscard]] bool SplitsCubeToVectorTransportInHardware() const override {
    return GetAscend910CrossCoreSpec().splits_cube_to_vector_transport_in_hardware;
  }
  // A2/A3 offset Acc->Mat tinsert requires f32->bf16/f16 (cannot keep f32).
  [[nodiscard]] bool RequiresLowPrecisionMatScratch() const override {
    return GetAscend910L0Spec().requires_low_precision_mat_scratch;
  }
  // A2/A3 has no packed fp4 load/store ABI; reject the whole FP4 family.
  [[nodiscard]] bool SupportsIncoreDataType(const DataType& dtype) const override {
    return dtype.GetBit() != 4 && !dtype.IsPackedFp4();
  }

  // A2/A3 store pipe supports bf16 atomic-add (pto-isa set_atomic_bf16).
  [[nodiscard]] bool SupportsBf16AtomicAdd() const override { return true; }

  // TStoreAccNz2nz uses a 12-bit nSize field and channel split for FP32 C0=8.
  [[nodiscard]] int GetAccToNzGmStoreMaxCols() const override { return (1 << 12) - 1; }

  // A2/A3 fix-pipe Acc->GM destination whitelist (pto-isa a2a3 CheckAcc2gm,
  // non-quant branch; ptoas rejects anything else at pto.tstore verification).
  [[nodiscard]] bool SupportsAccToGmDtype(const DataType& dtype) const override {
    return dtype == DataType::INT32 || dtype == DataType::FP32 || dtype == DataType::FP16 ||
           dtype == DataType::BF16;
  }

  // A2/A3 scale-bearing fix-pipe writeback. Measured against ptoas v0.61, which
  // verifies these pairs explicitly:
  //   tinsert: "(src=f32,dst=i8) or (src=i32,dst=i8/f16/i16)"
  //   tstore : "i8/ui8"  from an f32 accumulator, "i8/ui8/f16" from an i32 one
  // pto-isa a2a3 `GetScalarPreQuantMode` agrees (QF322B8_PRE / REQ8 / DEQF16).
  // INT16 (SHIFTS322S16) is excluded per the base-class contract: its payload
  // is a shift count, not a scale. Notably there is NO scaled f32 -> f16/bf16
  // here -- that narrowing exists only in the *unscaled* writeback.
  //
  // PTOAS 0.65 emits typed scale and index operands for `pto.tinsert`, fixing
  // the overload ambiguity tracked by PTOAS#1570. Enable the device-supported
  // DEQF16 path used by the Cube score-reduction chain; keep the Mat contract
  // narrow until the other dtype pairs have matching compiler/device coverage.
  [[nodiscard]] bool SupportsFixpipePreQuant(const DataType& src, const DataType& dst,
                                             FixpipeDest dest) const override {
    if (dest == FixpipeDest::kMat) return src == DataType::INT32 && dst == DataType::FP16;
    // CheckTMovAccToMat on A2/A3 accepts only signed INT8 from an FP32 Acc.
    if (dest == FixpipeDest::kExtractMat && src == DataType::FP32) return dst == DataType::INT8;
    const bool dst_is_byte = dst == DataType::INT8 || dst == DataType::UINT8;
    if (src == DataType::INT32) return dst_is_byte || dst == DataType::FP16;
    if (src == DataType::FP32) return dst_is_byte;
    return false;
  }

  [[nodiscard]] ir::TileView BuildCrossCoreTransferView(ir::MemorySpace dest_ms,
                                                        const ir::TileView& original_view) const override;

  /// Native single-instruction `pto.tcvt` pairs for this architecture
  /// (ISA Supported Conversions, pto-isa tcvt docs).
  [[nodiscard]] const TcvtAdjacency& GetTcvtAdjacency() const override;

  [[nodiscard]] uint32_t GetGmAccessGranularityBytes() const override {
    return GetAscend910TargetSpec().memory.gm_access_granularity_bytes;
  }
  [[nodiscard]] uint32_t GetL2CacheLineBytes() const override {
    return GetAscend910TargetSpec().memory.l2_cache_line_bytes;
  }
  [[nodiscard]] uint32_t GetRecommendedInnermostDimBytes() const override {
    return GetAscend910TargetSpec().memory.recommended_innermost_dim_bytes;
  }

  [[nodiscard]] bool SupportsMatToBiasMove(const DataType& source_dtype,
                                           const DataType& bias_dtype) const override {
    return (source_dtype == DataType::INT32 && bias_dtype == DataType::INT32) ||
           (bias_dtype == DataType::FP32 &&
            (source_dtype == DataType::FP32 || source_dtype == DataType::FP16));
  }

  [[nodiscard]] int GetL0FractalAlignment() const override { return GetAscend910L0Spec().fractal_alignment; }
  [[nodiscard]] int GetL0cMAlignment(const DataType& accumulator_dtype) const override {
    return GetAscend910L0Spec().GetL0cMAlignment(accumulator_dtype);
  }
  [[nodiscard]] int GetMinL0TileDim() const override { return GetAscend910L0Spec().min_l0_tile_dim; }
  [[nodiscard]] L0CostModel GetL0CostModel() const override;

 private:
  Ascend910Handler();
};

}  // namespace backend
}  // namespace pypto

#endif  // PYPTO_BACKEND_910_BACKEND_910_HANDLER_H_
