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

#include "pypto/backend/ascend/ascend_target_spec.h"

#include <string>

#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"

namespace pypto::backend {

OpSupportResult CheckAscendIncoreDataTypeSupport(const AscendTargetSpec& spec, const DataType& dtype) {
  if (dtype.GetBit() != 4 && (!dtype.IsPackedFp4() || spec.toolchain.supports_packed_fp4_incore)) {
    return {OpSupportStatus::Supported, ""};
  }
  const std::string prefix = (dtype.GetBit() == 4 ? "The 4-bit dtype " : "The dtype ") + dtype.ToString() +
                             " is not supported for end-to-end in-core codegen on backend '" +
                             spec.toolchain.pto_target_arch + "'. ";
  return {OpSupportStatus::Unsupported,
          prefix + (spec.toolchain.supports_packed_fp4_incore
                        ? "A5 supports packed FP4E2M1X2 and FP4E1M2X2; INT4 / UINT4 / HF4 are rejected (see "
                          "docs/en/dev/fp4.md)"
                        : "A2/A3 exposes only an isolated FP16<->INT4 conversion, while direct packed "
                          "4-bit load/store and carrier ABI are unavailable")};
}

bool AscendMemorySpec::SupportsNzDmaDataType(DataType dtype) const {
  if (dtype.IsInt()) {
    return dtype.GetBit() >= 8 && (dtype.GetBit() <= 32 || supports_extended_nz_dma_types);
  }
  if (dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16) return true;
  return supports_extended_nz_dma_types && (dtype == DataType::FP8E4M3FN || dtype == DataType::FP8E5M2 ||
                                            dtype == DataType::FP8E8M0 || dtype == DataType::HF8);
}

bool AscendMemorySpec::SupportsVecTextractDataType(DataType dtype) const {
  if (supports_extended_vec_textract_types) return true;
  return dtype == DataType::INT8 || dtype == DataType::FP16 || dtype == DataType::BF16 ||
         dtype == DataType::FP32;
}

// Function-local statics let backend registration query the specs during
// static initialization in any translation unit.
const AscendTargetSpec& GetAscend910TargetSpec() {
  // 910 (a2a3) uses a runtime L2-bypass alias offset, requires both AIV lanes
  // for no-split mixed handshakes, and forwards runtime lane ids to split FIFOs.
  static const AscendTargetSpec spec{
      {/*pto_target_arch=*/"a2a3",
       /*extra_ptoas_flags=*/{"--pto-arch", "a3"},
       /*default_sim_platform=*/"a2a3sim",
       /*launch_spec_core_count_method=*/"set_block_num",
       /*requires_level3_tmp_scratch=*/true,
       /*honors_high_precision_algorithm=*/false,
       /*supports_packed_fp4_incore=*/false,
       /*requires_graph_submit_options=*/false,
       /*supports_resource_deps=*/false},
      {
          /*uses_l2_bypass_alias_offset=*/true,
          /*requires_runtime_subblock_bridge=*/true,
          /*requires_no_split_dual_aiv_dispatch=*/true,
          /*strips_no_split_single_lane_prologue_guard=*/false,
          /*requires_hbg_entry_dcache_invalidation=*/false,
      },
      {/*gm_access_granularity_bytes=*/512,
       /*l2_cache_line_bytes=*/512,
       /*recommended_innermost_dim_bytes=*/512,
       /*supports_extended_nz_dma_types=*/false,
       /*requires_sdma_for_host_peers=*/true,
       // FP32 HOST sweeps on 910B2. Small messages lost parallelism with
       // a 16 KiB stripe.
       {/*min_payload_bytes=*/64 * 1024, /*striped_tile_bytes=*/16 * 1024},
       /*supports_extended_vec_textract_types=*/false},
      /*supports_matmul_tf32=*/false,
      /*supports_extended_cache_policy=*/false,
      /*supports_scalar_dcache_bypass=*/false,
      /*supports_atomic_add_bf16=*/true,
      /*supports_intra_block_pipe_s=*/false,
      /*max_intra_block_static_event_id=*/15,
  };
  return spec;
}

const AscendTargetSpec& GetAscend950TargetSpec() {
  // 950 (a5) encodes cache bypass on the load instruction, has hardware
  // cross-core pipes without A2/A3 dual-AIV/subblock workarounds, and strips
  // PTOAS's no-split single-lane prologue guard when runtime lane control runs.
  static const AscendTargetSpec spec{
      {/*pto_target_arch=*/"a5",
       /*extra_ptoas_flags=*/{"--pto-arch", "a5"},
       /*default_sim_platform=*/"a5sim",
       /*launch_spec_core_count_method=*/"set_block_num",
       /*requires_level3_tmp_scratch=*/false,
       /*honors_high_precision_algorithm=*/true,
       /*supports_packed_fp4_incore=*/true,
       /*requires_graph_submit_options=*/true,
       /*supports_resource_deps=*/true},
      {
          /*uses_l2_bypass_alias_offset=*/false,
          /*requires_runtime_subblock_bridge=*/false,
          /*requires_no_split_dual_aiv_dispatch=*/false,
          /*strips_no_split_single_lane_prologue_guard=*/true,
          /*requires_hbg_entry_dcache_invalidation=*/true,
      },
      {/*gm_access_granularity_bytes=*/128, /*l2_cache_line_bytes=*/512,
       /*recommended_innermost_dim_bytes=*/128, /*supports_extended_nz_dma_types=*/true,
       /*requires_sdma_for_host_peers=*/false,
       /*host_collectives=*/{},
       /*supports_extended_vec_textract_types=*/true},
      /*supports_matmul_tf32=*/true,
      /*supports_extended_cache_policy=*/true,
      /*supports_scalar_dcache_bypass=*/true,
      /*supports_atomic_add_bf16=*/false,
      /*supports_intra_block_pipe_s=*/true,
      /*max_intra_block_static_event_id=*/31,
  };
  return spec;
}

}  // namespace pypto::backend
