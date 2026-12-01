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

#include "pypto/backend/950/backend_950_handler.h"

#include <cstdint>
#include <initializer_list>
#include <optional>

#include "pypto/backend/950/backend_950.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/ascend/ascend_simt_spec.h"
#include "pypto/backend/ascend/ascend_sync_resources.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/common/backend_handler.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/type.h"
#include "pypto/sync/resource_catalog.h"
#include "src/backend/ascend/legacy_l0_cost_model.h"

namespace pypto {
namespace backend {

std::optional<SimtLimits> Ascend950Handler::GetSimtLimits() const {
  const auto& spec = GetAscend950SimtSpec();
  return SimtLimits{spec.max_block_dims, spec.max_threads, spec.register_tiers};
}

int64_t Ascend950Handler::GetUrmaScatterScratchBytes() const {
  return GetAscend950UrmaSpec().scatter_scratch_bytes;
}

Ascend950Handler::Ascend950Handler() : BackendHandler(Backend950::Instance()) {}

bool Ascend950Handler::SupportsRegType(const ir::RegType& type) const {
  return GetAscend950RegSpec().SupportsRegType(type);
}

const Ascend950Handler& Ascend950Handler::Instance() {
  static const Ascend950Handler instance;
  return instance;
}

const sync::ResourceCatalog& Ascend950Handler::GetSyncResourceCatalog() const {
  return GetAscend950SyncResourceCatalog();
}

ir::TileView Ascend950Handler::BuildCrossCoreTransferView(ir::MemorySpace dest_ms,
                                                          const ir::TileView& original_view) const {
  return BuildAscendCrossCoreTransferView(GetAscend950CrossCoreSpec(), dest_ms, original_view);
}

L0CostModel Ascend950Handler::GetL0CostModel() const {
  return ToLegacyCostModel(GetAscend950L0Spec().cost_model);
}

// ISA Supported Conversions (pto-isa tcvt docs, a5 column). a5 adds the FP8 /
// HF8 / FP4 formats and the unsigned integer widths, but drops a2a3's
// INT32 -> FP16 deq and every INT4 pair -- which is why pl.cast(x_i32, pl.FP16)
// has to be legalized here. Grouped by source, mirroring the ISA table.
const TcvtAdjacency& Ascend950Handler::GetTcvtAdjacency() const {
  static const TcvtAdjacency kTable = [] {
    TcvtAdjacency t;
    auto add = [&t](DataType from, std::initializer_list<DataType> tos) {
      for (DataType to : tos) {
        t.edges.emplace_back(from, to);
      }
    };
    add(DataType::FP32, {DataType::FP16, DataType::BF16, DataType::INT16, DataType::INT32, DataType::INT64});
    add(DataType::FP32, {DataType::FP8E4M3FN, DataType::FP8E5M2, DataType::HF8});
    add(DataType::FP16, {DataType::FP32, DataType::INT32, DataType::INT16, DataType::INT8, DataType::UINT8});
    add(DataType::FP16, {DataType::HF8});
    add(DataType::BF16,
        {DataType::FP32, DataType::INT32, DataType::FP16, DataType::FP4E2M1X2, DataType::FP4E1M2X2});
    add(DataType::INT16, {DataType::FP16, DataType::FP32, DataType::UINT8, DataType::UINT32});
    add(DataType::INT16, {DataType::INT32});
    add(DataType::INT32, {DataType::FP32, DataType::INT16, DataType::INT64, DataType::UINT16});
    add(DataType::INT32, {DataType::UINT8});
    add(DataType::INT64, {DataType::FP32, DataType::INT32});
    add(DataType::UINT8, {DataType::FP16, DataType::UINT16});
    add(DataType::INT8, {DataType::FP16, DataType::INT16, DataType::INT32});
    add(DataType::UINT32, {DataType::UINT8, DataType::UINT16, DataType::INT16});
    add(DataType::FP8E4M3FN, {DataType::FP32});
    add(DataType::FP8E5M2, {DataType::FP32});
    add(DataType::HF8, {DataType::FP32});
    // E2M1 widens exactly using the pinned A5 register decoder, including
    // direct NZ stores. E1M2 and E5M2 still use the ordinary BF16 bridge.
    add(DataType::FP4E2M1X2, {DataType::BF16, DataType::FP8E4M3FN});
    add(DataType::FP4E1M2X2, {DataType::BF16});
    return t;
  }();
  return kTable;
}

}  // namespace backend
}  // namespace pypto
