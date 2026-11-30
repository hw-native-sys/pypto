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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_TARGET_SPEC_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_TARGET_SPEC_H_

#include <string>
#include <vector>

namespace pypto::backend {

struct AscendToolchainSpec {
  std::string pto_target_arch;
  std::vector<std::string> extra_ptoas_flags;
  std::string default_sim_platform;
  std::string launch_spec_core_count_method;
};

struct AscendKernelAbiSpec {
  bool uses_l2_bypass_alias_offset = false;
  bool requires_runtime_subblock_bridge = false;
  bool requires_no_split_dual_aiv_dispatch = false;
  bool strips_no_split_single_lane_prologue_guard = false;
};

struct AscendTargetSpec {
  AscendToolchainSpec toolchain;
  AscendKernelAbiSpec kernel_abi;
};

const AscendTargetSpec& GetAscend910TargetSpec();
const AscendTargetSpec& GetAscend950TargetSpec();

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_TARGET_SPEC_H_
