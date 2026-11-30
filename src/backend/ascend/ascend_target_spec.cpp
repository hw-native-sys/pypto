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
  static const AscendTargetSpec spec{{"a2a3", {"--pto-arch", "a3"}, "a2a3sim", "set_block_num"},
                                     {true, true, true, false}};
  return spec;
}

const AscendTargetSpec& GetAscend950TargetSpec() {
  static const AscendTargetSpec spec{{"a5", {"--pto-arch", "a5"}, "a5sim", "set_block_num"},
                                     {false, false, false, true}};
  return spec;
}

}  // namespace pypto::backend
