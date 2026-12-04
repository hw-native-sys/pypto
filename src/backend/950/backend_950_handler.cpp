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
#include <optional>

#include "pypto/backend/950/backend_950.h"
#include "pypto/backend/ascend/ascend_cast_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/ascend/ascend_simt_spec.h"
#include "pypto/backend/ascend/ascend_sync_resources.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/common/backend_handler.h"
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

const TcvtAdjacency& Ascend950Handler::GetTcvtAdjacency() const {
  static const TcvtAdjacency table{GetAscend950CastSpec().edges};
  return table;
}

}  // namespace backend
}  // namespace pypto
