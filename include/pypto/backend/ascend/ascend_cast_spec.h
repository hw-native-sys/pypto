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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_CAST_SPEC_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_CAST_SPEC_H_

#include <utility>
#include <vector>

#include "pypto/core/dtype.h"

namespace pypto::backend {

/// Directed single-instruction TCVT conversions, grouped by source dtype.
struct AscendCastSpec {
  std::vector<std::pair<DataType, DataType>> edges;
};

[[nodiscard]] const AscendCastSpec& GetAscend910CastSpec();
[[nodiscard]] const AscendCastSpec& GetAscend950CastSpec();

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_CAST_SPEC_H_
