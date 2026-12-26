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

/**
 * @file pto_ops_common.cpp
 * @brief Shared PTO op registration for all PTO-based backends.
 *
 * Provides RegisterPTOOps() which registers shared PTO operators except the
 * separately registered select family to any backend instance by delegating to the
 * per-category RegisterXxxOps entry points (declared in pto_ops_internal.h).
 * Backends that need to override specific ops can pass those op names in the
 * exclude_ops set and register their own implementations before calling this
 * function.
 */

#include <cstddef>
#include <string>
#include <unordered_set>
#include <utility>

#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/layout_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/transforms/utils/flat_vec_layout.h"
#include "src/backend/ascend/pto_ops_internal.h"

namespace pypto {
namespace backend {

void RegisterPTOOps(Backend& backend, AscendPtoTarget target,
                    const std::unordered_set<std::string>& exclude_ops) {
  // Elementwise first to preserve the historical kSimpleOps-first registration
  // order. No op name is registered by more than one category, so the relative
  // order across categories is otherwise immaterial.
  RegisterElementwiseOps(backend, target, exclude_ops);
  RegisterMemoryOps(backend, target, exclude_ops);
  RegisterDataMoveOps(backend, target, exclude_ops);
  RegisterCrossCoreOps(backend, target, exclude_ops);
  RegisterDistributedOps(backend, target, exclude_ops);
  RegisterPrefetchOps(backend, target, exclude_ops);
  ValidateAscendVecLayouts(backend);
}

void ValidateAscendVecLayouts(const Backend& backend) {
  // IR registrations live in other translation units and may not exist yet.
  // Keep the exemptions closed: a new emitter (even outside tile.* or with
  // dynamic memory routing) has to declare its contract or justify exclusion.
  static const std::unordered_set<std::string> kNoVecTiles = {
      // Scalar, GM and local array access.
      "array.create",
      "array.get_element",
      "array.update_element",
      "tensor.dim",
      "tensor.read",
      "tensor.view",
      "tensor.write",
      "tile.get_block_idx",
      "tile.get_block_num",
      "tile.get_subblock_idx",
      // Cube, L0 and scaling-only instructions and bindings.
      "tile.matmul",
      "tile.matmul_acc",
      "tile.matmul_bias",
      "tile.gemv",
      "tile.gemv_acc",
      "tile.gemv_bias",
      "tile.matmul_mx",
      "tile.matmul_mx_acc",
      "tile.matmul_mx_bias",
      "tile.gemv_mx",
      "tile.gemv_mx_acc",
      "tile.gemv_mx_bias",
      "tile.bind_reserved_mat",
      "tile.bind_scale_addr",
      "tile.tget_scale_addr",
      "tile.extract_into",
      "tile.store_fp",
      "system.set_quant_scalar",
      "system.set_quant_vector",
      // Control, address, event and synchronization operations.
      "system.aic_initialize_pipe",
      "system.aiv_initialize_pipe",
      "system.bar_all",
      "system.bar_fix",
      "system.bar_m",
      "system.bar_mte1",
      "system.bar_mte2",
      "system.bar_mte3",
      "system.bar_s",
      "system.bar_v",
      "system.cacheinvalid",
      "system.fence",
      "system.import_peer_buffer",
      "system.reserve_buffer",
      "system.set_ffts",
      "system.set_flag",
      "system.set_intra_block",
      "system.sync_set",
      "system.sync_wait",
      "system.syncall",
      "system.talloc_to_aic",
      "system.talloc_to_aiv",
      "system.tfree_to_aic",
      "system.tfree_to_aiv",
      "system.wait_flag",
      "system.wait_intra_block",
      "system.get_buf",
      "system.rls_buf",
      // These operate on GM, ranks and opaque handles. Explicit staging and
      // session scratch operands are classified at their own registrations.
      "prefetch.async_prefetch",
      "prefetch.make_context",
      "prefetch.session",
      "prefetch.wait",
      "pld.system.defer_wait",
      "pld.system.defer_wait_event",
      "pld.system.get_comm_ctx",
      "pld.system.notify",
      "pld.system.nranks",
      "pld.system.rank",
      "pld.system.wait",
      "pld.system.session_view",
      "pld.system.set_session_config",
      "pld.system.wait_event",
      "pld.tensor.get_async",
      "pld.tensor.put_async",
  };
  for (const auto& name : backend.GetRegisteredOpNames()) {
    const bool declared = backend.HasLayoutContract(name);
    if (kNoVecTiles.count(name)) {
      CHECK(!declared) << "Both a Vec contract and a non-Vec exemption for '" << name << "'";
    } else {
      CHECK(declared) << "Missing Vec layout contract for Ascend operator '" << name << "'";
    }
  }
}

LayoutContract VecSlots(size_t inputs, const LayoutExpr& expr, size_t outputs) {
  LayoutSignature signature;
  for (size_t i = 0; i < inputs; ++i) signature.emplace_back(VecIn(i), expr);
  for (size_t i = 0; i < outputs; ++i) signature.emplace_back(VecOut(i), expr);
  return {std::move(signature)};
}

LayoutExpr MatrixOrder(const LayoutContext& ctx, LayoutSlot slot) {
  auto tile = ctx.GetTile(slot);
  if (tile && ir::IsMatrixTransferShape(tile->shape_)) return ND();
  return OneOf{ND(), DN()};
}

}  // namespace backend
}  // namespace pypto
