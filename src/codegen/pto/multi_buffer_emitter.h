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

#ifndef SRC_CODEGEN_PTO_MULTI_BUFFER_EMITTER_H_
#define SRC_CODEGEN_PTO_MULTI_BUFFER_EMITTER_H_

#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {

class PTOCodegen;
struct TileTypeComponents;

// View and region types use the same static validity rules for addressed slots.
[[nodiscard]] TileTypeComponents SlotTileComponents(const ir::TileTypePtr& tile_type,
                                                    const std::string& dtype, bool addressed);

/// One author-declared multi-slot allocation (`pl.MemRef(slots=N)`), lowered to
/// a ptoas `pto.alloc_multi_tile` region whose slots are selected per use by
/// `pto.multi_tile_get`. Also used with fixed addresses by software pipelines.
struct MultiBufferRegion {
  std::string region_ssa;       ///< The `%mb` handle the slots are taken from
  std::string mtb_type_str;     ///< `!pto.multi_tile_buf<<slot>, count=N>`
  std::string slot_type_str;    ///< The single-slot `!pto.tile_buf<...>` type
  std::string parent_type_str;  ///< Optional flat parent for ordinary slot subviews
  std::string flat_slot_type_str;
  int64_t slot_elements = 0;
  std::string addr_ssa;       ///< Constant base address under the PyPTO planner
  std::string valid_row_ssa;  ///< valid_row operand (shared by every slot)
  std::string valid_col_ssa;  ///< valid_col operand (shared by every slot)
  uint64_t count = 1;         ///< Slots per backend region, in [2, 16]
};

class MultiBufferEmitter {
 public:
  explicit MultiBufferEmitter(PTOCodegen& cg);

  void Reset();
  void ClearRegionSlotCache();

  /**
   * @brief Decide which author-declared multi-slot allocations become ptoas
   *        multi-buffer regions, and reserve their `%mb` handles.
   *
   * `pl.MemRef(slots=N)` says "one allocation, N uniform slots, this use takes
   * slot k" — exactly what ptoas `pto.alloc_multi_tile` + `pto.multi_tile_get`
   * describe, and describing it that way is what lets ptoas plan the slots as one
   * region and derive per-slot (dynamic event id) synchronization from the slot
   * expression. Emitting N unrelated `alloc_tile`s instead throws that away.
   *
   * Runs under the PTOAS planner or, when software pipelining is enabled, with
   * a constant region base assigned by the PyPTO planner.
   *
   * Every tile must select a slot in a supported local memory space (vec / mat / acc),
   * and each backend region must have 2..16 slots. Under PTOAS, slots share one
   * tile_buf type and one static valid extent. Normally only one slot is live per
   * loop iteration. Two complementary slots may be live together if unconditional
   * loads or fresh matmuls fully write both before either is read in that iteration.
   *
   * PyPTO addressed planning accepts full-slot aliases (`TileBufSignature::IsFullSlotAlias`)
   * whose logical shapes or static valid extents differ from the reference tile's.
   * It supports canonical co-live slots through addressed parent buffers and subviews,
   * avoiding multi-tile startup and drain synchronization regressions in the assembler.
   *
   * Under PyPTO, blocked candidates fall back to per-tile addressed `alloc_tile`
   * lowering unless the base belongs to a verified software pipeline (`verified_bases`).
   * In that case, planning raises `ValueError` because asynchronous synchronization
   * requires slot identity. Under PTOAS, blocked candidates raise `ValueError` because
   * separate unaddressed `alloc_tile` ops would not preserve the declared slot separation.
   *
   * @param func The function being generated (scanned for tile phis, which take a
   *             head-declared handle a per-use slot cannot provide)
   */
  void PlanRegions(const ir::FunctionPtr& func);

  /**
   * @brief The multi-buffer region `memref` takes a slot of, or null.
   */
  [[nodiscard]] const MultiBufferRegion* GetRegion(const ir::MemRefPtr& memref) const;

  /**
   * @brief Emit `%slot = pto.multi_tile_get %mb[%k]` for a slot of a region.
   *
   * Emitted where the ordinary `alloc_tile` would be — at the tile's definition —
   * so a runtime slot index (`l0c[i % 2]`) is read inside the loop that names it.
   *
   * @return false when no region was planned, including addressed declarations
   *         that keep ordinary alloc_tile lowering. Unsupported declarations
   *         under the PTOAS planner have already raised in PlanRegions.
   */
  bool TryEmitMultiTileGet(const ir::TileTypePtr& type, const std::string& tile_buf, const ir::Span& span);

  /// Existing operand whose region slot is also the in-place compute result.
  [[nodiscard]] ir::VarPtr FindMultiTileInputAlias(const ir::AssignStmtPtr& stmt) const;

  /**
   * @brief Emit the `pto.alloc_multi_tile` declarations in the function head.
   */
  void EmitRegionAllocs();

 private:
  PTOCodegen& cg_;
  /// Eligible multi-buffer regions, keyed by the allocation's base Ptr.
  std::map<const ir::Var*, MultiBufferRegion> multi_buffer_regions_;
  /// The same regions in discovery order — the map is keyed by pointer, which
  /// is not a stable order to emit declarations in.
  std::vector<const ir::Var*> multi_buffer_region_order_;
  /// Canonical (induction, offset, count) remainders in one statement region.
  std::map<std::tuple<const ir::Expr*, int64_t, int64_t>, std::string> slot_index_ssa_;
};

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_MULTI_BUFFER_EMITTER_H_
