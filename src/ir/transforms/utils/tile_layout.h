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

#ifndef SRC_IR_TRANSFORMS_UTILS_TILE_LAYOUT_H_
#define SRC_IR_TRANSFORMS_UTILS_TILE_LAYOUT_H_

#include <any>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/span.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/packed_fp4_cast.h"
#include "pypto/ir/type.h"

namespace pypto::ir::tile_layout {

// Resolve once per function, including when a pass runs outside a pipeline.
inline const backend::Backend* TryGetBackend() {
  if (const auto* ctx = PassContext::Current()) return ctx->TryGetBackend();
  return backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr;
}

// Placement and repair must agree on which consumers impose a layout.
// A dense DN FP4 cast operates directly on its input order.
inline const backend::BackendTileLayoutSpec* GetConsumerSpec(const backend::Backend* target,
                                                             const CallPtr& call) {
  if (!target) return nullptr;
  const auto* spec = target->GetTileLayoutSpec(call->op_->name_);
  return spec && !IsDensePackedFp4DnCast(call) ? spec : nullptr;
}

inline std::optional<TileLayout> InputOrder(const backend::BackendTileLayoutSpec* spec, size_t index) {
  if (!spec || index >= spec->input_layouts.size()) return std::nullopt;
  return spec->input_layouts[index];
}

// A move can constrain either order independently. Only tile.move's deducer
// knows the destination box size and the geometry of packed carriers.
struct MoveOrder {
  std::optional<TileLayout> block;
  std::optional<TileLayout> scatter;

  static MoveOrder ForTransfer(MemorySpace source, MemorySpace target, std::optional<TileLayout> block) {
    // Acc -> Vec unboxes to ND in hardware even for unconstrained consumers.
    // A block constraint on Vec also requests unboxed storage. Other spaces
    // keep the scatter order chosen by the operator.
    if (target == MemorySpace::Vec) {
      if (source == MemorySpace::Acc) return From(tile_view_semantics::TileLayoutSpec::ND());
      if (block) return {block, TileLayout::none_box};
    }
    return {block, std::nullopt};
  }

  static MoveOrder From(const tile_view_semantics::TileLayoutSpec& layout) {
    return {layout.blayout, layout.slayout};
  }
};

inline CallPtr CreateMove(const ExprPtr& input, MemorySpace target, const Span& span, MoveOrder order = {}) {
  std::vector<std::pair<std::string, std::any>> kwargs = {{"target_memory", target}};
  if (order.block) kwargs.emplace_back("blayout", *order.block);
  if (order.scatter) kwargs.emplace_back("slayout", *order.scatter);
  return OpRegistry::GetInstance().Create("tile.move", {input}, kwargs, span);
}

}  // namespace pypto::ir::tile_layout

#endif  // SRC_IR_TRANSFORMS_UTILS_TILE_LAYOUT_H_
