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

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"

namespace pypto::backend {

const AscendBufferIrSpec& GetAscend910BufferIrSpec() {
  static const AscendBufferIrSpec spec{/*supports_selection=*/true,
                                       /*supports_conversion_and_indexed_ops=*/true};
  return spec;
}

}  // namespace pypto::backend
