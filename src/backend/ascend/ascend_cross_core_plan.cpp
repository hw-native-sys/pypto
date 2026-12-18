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

#include "pypto/backend/ascend/ascend_cross_core_plan.h"

#include <cstdint>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

const AscendCrossCoreSpec& GetAscend910CrossCoreSpec() {
  static const AscendCrossCoreSpec spec{
      /*requires_gm_pipe_buffer=*/true,
      /*requires_vto_c_fractal_adapt=*/false,
      /*splits_cube_to_vector_transport_in_hardware=*/false,
      /*supports_c2v_fixpipe_epilogue=*/false,
      /*supports_local_pipe_depth=*/true,
      /*c2v_consumer_ring_uses_transport_slots=*/false,
      /*requires_split_load_tpop_workaround=*/true,
      /*rejects_mixed_bf16_nz_vec_to_mat_assemble=*/false,
      /*supports_fp32_nz_vec_to_mat_insert=*/false,
      /*requires_row_split_v2c_gm_entry=*/false,
      /*rejects_l1_fifo_tile_assemble=*/true,
  };
  return spec;
}

const AscendCrossCoreSpec& GetAscend950CrossCoreSpec() {
  static const AscendCrossCoreSpec spec{
      /*requires_gm_pipe_buffer=*/false,
      /*requires_vto_c_fractal_adapt=*/true,
      /*splits_cube_to_vector_transport_in_hardware=*/true,
      /*supports_c2v_fixpipe_epilogue=*/true,
      /*supports_local_pipe_depth=*/false,
      /*c2v_consumer_ring_uses_transport_slots=*/true,
      /*requires_split_load_tpop_workaround=*/false,
      /*rejects_mixed_bf16_nz_vec_to_mat_assemble=*/true,
      /*supports_fp32_nz_vec_to_mat_insert=*/true,
      /*requires_row_split_v2c_gm_entry=*/true,
      /*rejects_l1_fifo_tile_assemble=*/false,
  };
  return spec;
}

bool AscendCrossCoreSpec::SupportsAIVNZMatInsert(DataType dtype) const {
  return (dtype == DataType::BF16 && rejects_mixed_bf16_nz_vec_to_mat_assemble) ||
         (dtype == DataType::FP32 && supports_fp32_nz_vec_to_mat_insert);
}

bool AscendCrossCoreSpec::RequiresAIVNZMatInsert(DataType dtype, const ir::TileView& view) const {
  return SupportsAIVNZMatInsert(dtype) && view.blayout == ir::TileLayout::col_major &&
         view.slayout == ir::TileLayout::row_major && view.fractal == 512 &&
         (view.compact == ir::CompactMode::null || view.compact == ir::CompactMode::row_plus_one);
}

bool IsValidA5NZInsertWindow(const std::vector<ir::ExprPtr>& valid_shape, int64_t block_cols) {
  if (valid_shape.size() != 2) return false;
  // A zero extent skips MTE3, so even a dynamic or partial-panel width is safe.
  if (ir::tile_view_semantics::HasZeroValidExtent(valid_shape)) return true;
  const auto cols = ir::As<ir::ConstInt>(valid_shape[1]);
  return cols && cols->value_ >= 0 && cols->value_ % block_cols == 0 &&
         cols->value_ / block_cols <= kMaxA5NZInsertPanels;
}

int GetAscendC2VConsumerRingSlotCount(const AscendCrossCoreSpec& spec, int slot_num, int local_slot_num) {
  return spec.c2v_consumer_ring_uses_transport_slots ? slot_num : local_slot_num;
}

ir::TileView BuildAscendCrossCoreTransferView(const AscendCrossCoreSpec& /*spec*/, ir::MemorySpace dest_ms,
                                              const ir::TileView& original_view) {
  // Both transports use NZ at the Mat boundary and preserve the requested Vec view.
  ir::TileView result = original_view;
  switch (dest_ms) {
    case ir::MemorySpace::Left:
    case ir::MemorySpace::Right:
    case ir::MemorySpace::Mat:
      // A2/A3 GM->Mat loads require NZ. A5 V2C inserts Vec tiles into the Mat FIFO with
      // TINSERT_IMPL<TInsertMode::NZ>; Mat->Right converts to ZN later on the AIC.
      // Compact L0 pitch belongs to the final Mat -> Left/Right move. The
      // intermediate Vec carrier and Mat FIFO use the full physical box.
      if (result.compact == ir::CompactMode::normal) result.compact = ir::CompactMode::null;
      result.blayout = ir::TileLayout::col_major;
      result.slayout = ir::TileLayout::row_major;
      return result;
    case ir::MemorySpace::Vec:
      // A2/A3 GM-backed C2V pops materialize through an ND GlobalTensor. PTO-ISA Vec loads
      // require matching ND/DN/NZ layouts, so an NZ bridge would generate an invalid load.
      // The A5 hardware pipe preserves the final Vec view requested by the caller.
      return original_view;
    default:
      INTERNAL_UNREACHABLE << "cross-core move destination must be Vec, Mat, Left, or Right, got "
                           << static_cast<int>(dest_ms);
  }
}

}  // namespace pypto::backend
