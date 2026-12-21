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

#include "pypto/backend/ascend/ascend_local_software_pipeline_spec.h"

namespace pypto::backend {

const AscendLocalSoftwarePipelineSpec& GetAscend910LocalSoftwarePipelineSpec() {
  static const AscendLocalSoftwarePipelineSpec spec{
      /*supports_runtime_bound=*/true,
      /*supports_continuous_ring=*/PYPTO_PTOAS_CONTINUOUS_RING};
  return spec;
}

}  // namespace pypto::backend
