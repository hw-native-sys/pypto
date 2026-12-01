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

#ifndef SRC_BACKEND_ASCEND_LEGACY_L0_COST_MODEL_H_
#define SRC_BACKEND_ASCEND_LEGACY_L0_COST_MODEL_H_

#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/common/backend_handler.h"

namespace pypto::backend {

[[nodiscard]] inline L0CostModel ToLegacyCostModel(const AscendL0CostModel& model) {
  return {model.bw_l0a,
          model.bw_l0b,
          model.bw_drain,
          model.drain_fixed_cycles,
          model.drain_row_cycles,
          model.drain_penalty_cycles,
          model.drain_c0_bytes,
          model.mad_head_cycles,
          model.mad_k_fractal_bytes,
          model.mad_fp32_passes};
}

}  // namespace pypto::backend

#endif  // SRC_BACKEND_ASCEND_LEGACY_L0_COST_MODEL_H_
