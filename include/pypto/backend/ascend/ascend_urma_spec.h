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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_URMA_SPEC_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_URMA_SPEC_H_

#include <cstdint>

namespace pypto::backend {

/// Legacy descriptor parameter retained for backends consuming older IR.
inline constexpr char kUrmaScatterScratchParam[] = "__urma_scatter_scratch";

struct AscendUrmaSpec {
  /// Legacy GM descriptor capacity. Contiguous transfers do not allocate it.
  int64_t scatter_scratch_bytes = 0;
  /// Vec storage in bytes per physical session for ISA WQE staging.
  int64_t wqe_scratch_bytes = 0;
};

[[nodiscard]] const AscendUrmaSpec& GetAscend950UrmaSpec();

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_URMA_SPEC_H_
