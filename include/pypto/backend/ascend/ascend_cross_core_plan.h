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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_CROSS_CORE_PLAN_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_CROSS_CORE_PLAN_H_

#include <cstdint>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

struct AscendCrossCoreSpec {
  /// Reserve GM storage for cross-core transport slots.
  bool requires_gm_pipe_buffer = false;
  /// Adapt the Vec producer to the fractal layout expected by the Mat FIFO.
  bool requires_vto_c_fractal_adapt = false;
  /// A split Cube-to-Vec push delivers a lane-sized partition to each AIV.
  bool splits_cube_to_vector_transport_in_hardware = false;
  /// Allow Fixpipe writeback directly into the Cube-to-Vec transport.
  bool supports_c2v_fixpipe_epilogue = false;
  /// Allow the local consumer depth to differ from the transport depth.
  bool supports_local_pipe_depth = false;
  /// Size the local Cube-to-Vec consumer ring from the transport slot count.
  bool c2v_consumer_ring_uses_transport_slots = false;
  /// Keep split AIV loads and tpop destinations from aliasing in-place.
  bool requires_split_load_tpop_workaround = false;
  /// Native BF16 NZ inserts require both handles on the AIV that issues TINSERT.
  bool rejects_mixed_bf16_nz_vec_to_mat_assemble = false;
  /// FP32 NZ TINSERT accepts an AIV writer and a group-local L1 destination.
  bool supports_fp32_nz_vec_to_mat_insert = false;
  /// A V2C GM FIFO entry needs a row split for the AIV lanes to address their bands.
  bool requires_row_split_v2c_gm_entry = false;
  /// A popped L1 tile cannot be assembled into a different L1 allocation.
  bool rejects_l1_fifo_tile_assemble = false;
  /// Placement queries the dtype before the source has its final tile layout.
  [[nodiscard]] bool SupportsAIVNZMatInsert(DataType dtype) const;
  [[nodiscard]] bool RequiresAIVNZMatInsert(DataType dtype, const ir::TileView& view) const;
};

[[nodiscard]] const AscendCrossCoreSpec& GetAscend910CrossCoreSpec();
[[nodiscard]] const AscendCrossCoreSpec& GetAscend950CrossCoreSpec();

/// MTE3 encodes the number of 32-byte-wide NZ panels in a 12-bit burst count.
inline constexpr int kMaxA5NZInsertPanels = 4095;
[[nodiscard]] bool IsValidA5NZInsertWindow(const std::vector<ir::ExprPtr>& valid_shape, int64_t block_cols);

[[nodiscard]] int GetAscendC2VConsumerRingSlotCount(const AscendCrossCoreSpec& spec, int slot_num,
                                                    int local_slot_num);
[[nodiscard]] ir::TileView BuildAscendCrossCoreTransferView(const AscendCrossCoreSpec& spec,
                                                            ir::MemorySpace dest_ms,
                                                            const ir::TileView& original_view);

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_CROSS_CORE_PLAN_H_
