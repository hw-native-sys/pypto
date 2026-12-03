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

namespace pypto::backend {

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
       /*honors_high_precision_algorithm=*/false},
      {
          /*uses_l2_bypass_alias_offset=*/true,
          /*requires_runtime_subblock_bridge=*/true,
          /*requires_no_split_dual_aiv_dispatch=*/true,
          /*strips_no_split_single_lane_prologue_guard=*/false,
          /*requires_hbg_entry_dcache_invalidation=*/false,
      },
      {/*gm_access_granularity_bytes=*/512, /*l2_cache_line_bytes=*/512,
       /*recommended_innermost_dim_bytes=*/512},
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
       /*honors_high_precision_algorithm=*/true},
      {
          /*uses_l2_bypass_alias_offset=*/false,
          /*requires_runtime_subblock_bridge=*/false,
          /*requires_no_split_dual_aiv_dispatch=*/false,
          /*strips_no_split_single_lane_prologue_guard=*/true,
          /*requires_hbg_entry_dcache_invalidation=*/true,
      },
      {/*gm_access_granularity_bytes=*/128, /*l2_cache_line_bytes=*/512,
       /*recommended_innermost_dim_bytes=*/128},
  };
  return spec;
}

}  // namespace pypto::backend
