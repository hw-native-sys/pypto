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
  /// Consumed by `AnalyzeAscendKernelAbi` / `PTOCodegen` / `pto_backend.py`:
  /// Ascend 910 reaches uncached GM through a runtime-supplied address alias
  /// offset; Ascend 950 encodes cache bypass on the load instruction instead.
  bool uses_l2_bypass_alias_offset = false;
  /// Consumed by `AnalyzeAscendKernelAbi` and `pto_backend.py` wrapper
  /// generation: Ascend 910 split AIV FIFO endpoints must receive the runtime
  /// lane id explicitly because hardware `get_subblockid()` can stay zero.
  bool requires_runtime_subblock_bridge = false;
  /// Consumed by passes (`ExpandMixedKernel`, `SplitVectorKernel`) via
  /// `BackendHandler`: Ascend 910 AIC cross-core handshakes require both AIV
  /// lanes to be dispatched even for no-split mixed kernels to avoid deadlock.
  bool requires_no_split_dual_aiv_dispatch = false;
  /// Consumed by `AnalyzeAscendKernelAbi` and `pto_backend.py` wrapper
  /// post-processing: Ascend 950 no-split AIV kernels with explicit runtime
  /// lane parameters strip the extra PTOAS `get_subblockid() == 0` guard.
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
