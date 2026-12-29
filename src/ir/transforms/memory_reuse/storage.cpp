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

#include "src/ir/transforms/memory_reuse/storage.h"

#include <any>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace memory_reuse {

namespace {
bool SameAllocationSlot(const MemRefPtr& lhs, const MemRefPtr& rhs) {
  if (!lhs || !rhs || !MemRef::SameAllocation(lhs, rhs) || lhs->slot_count_ != rhs->slot_count_) return false;
  const bool lhs_has_slot = lhs->slot_index_.has_value() && *lhs->slot_index_;
  const bool rhs_has_slot = rhs->slot_index_.has_value() && *rhs->slot_index_;
  if (lhs_has_slot != rhs_has_slot) return false;
  return !lhs_has_slot || structural_equal(*lhs->slot_index_, *rhs->slot_index_);
}

// Subtracting two nonnegative signed offsets preserves direction without overflow.
std::optional<int64_t> ByteDistance(const MemRefPtr& first, const MemRefPtr& second) {
  if (!SameAllocationSlot(first, second) || !first->base_) return std::nullopt;
  const auto a = As<ConstInt>(first->byte_offset_);
  const auto b = As<ConstInt>(second->byte_offset_);
  if (!a || !b || a->value_ < 0 || b->value_ < 0) return std::nullopt;
  return b->value_ - a->value_;
}
}  // namespace

bool SamePhysicalWindow(const MemRefPtr& lhs, const MemRefPtr& rhs) {
  return SameAllocationSlot(lhs, rhs) && lhs->size_ == rhs->size_ &&
         structural_equal(lhs->byte_offset_, rhs->byte_offset_);
}

bool CopiesAgreeOnOverlap(const ExprPtr& first_src, const ExprPtr& first_dst, const ExprPtr& second_src,
                          const ExprPtr& second_dst) {
  const auto src_a = GetTileTypeWithMemRef(first_src->GetType());
  const auto dst_a = GetTileTypeWithMemRef(first_dst->GetType());
  const auto src_b = GetTileTypeWithMemRef(second_src->GetType());
  const auto dst_b = GetTileTypeWithMemRef(second_dst->GetType());
  if (!SameKnownTileMemorySpace(src_a, dst_a) || !SameKnownTileMemorySpace(src_a, src_b) ||
      !SameKnownTileMemorySpace(src_a, dst_b)) {
    return false;
  }
  const auto a = GetDefinedMemRef(src_a);
  const auto b = GetDefinedMemRef(src_b);
  const auto to_a = GetDefinedMemRef(dst_a);
  const auto to_b = GetDefinedMemRef(dst_b);
  if (a->size_ != to_a->size_ || b->size_ != to_b->size_) return false;
  const auto delta = ByteDistance(a, b);
  return delta && delta == ByteDistance(to_a, to_b);
}

// Equal unresolved annotations cannot prove that two tiles occupy the same
// hardware memory space, even when their MemRef windows match.
bool SameKnownTileMemorySpace(const TileTypePtr& lhs, const TileTypePtr& rhs) {
  return lhs && rhs && lhs->GetMemorySpace().has_value() && lhs->GetMemorySpace() == rhs->GetMemorySpace();
}

IfStmtPtr RefreshAccumulatorIfResults(const IfStmtPtr& branch,
                                      const std::function<void(size_t, const VarPtr&)>& remap) {
  // Packing retypes producers but skips if results. Waiting for YieldFixup lets
  // a later matmul_acc or loop initializer re-anchor to the old buffer (#3877).
  // A divergent pair still needs the coalescer's liveness checks.
  std::shared_ptr<IfStmt> updated;
  for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
    const auto& result = branch->return_vars_[i];
    auto tile = GetTileTypeWithMemRef(result->GetType());
    if (!tile || tile->GetMemorySpace() != MemorySpace::Acc) continue;
    auto then_tile = GetTileTypeWithMemRef(branch->then_body_->yield_values_[i]->GetType());
    auto else_tile = GetTileTypeWithMemRef(branch->else_body_->yield_values_[i]->GetType());
    if (!SameKnownTileMemorySpace(tile, then_tile) || !SameKnownTileMemorySpace(tile, else_tile)) continue;
    const auto target = GetDefinedMemRef(then_tile);
    if (!SamePhysicalWindow(target, GetDefinedMemRef(else_tile)) ||
        SamePhysicalWindow(target, GetDefinedMemRef(tile))) {
      continue;
    }
    if (!updated) updated = MutableCopy(branch);
    auto type = CloneTypeWithMemRef(tile, target);
    updated->return_vars_[i] = std::make_shared<Var>(result->name_hint_, type, result->span_);
    remap(i, updated->return_vars_[i]);
  }
  return updated ? updated : branch;
}

std::pair<VarPtr, StmtPtr> CreateStorageMove(const VarPtr& source, const MemRefPtr& target_memref,
                                             std::optional<MemorySpace> target_memory,
                                             const std::function<ExprPtr(const ExprPtr&)>& visit_expr,
                                             const std::string& name) {
  INTERNAL_CHECK_SPAN(target_memory.has_value(), source->span_)
      << "Internal error: target TileType must have memory_space for tile.move";
  auto source_tile = GetTileTypeWithMemRef(source->GetType());
  INTERNAL_CHECK_SPAN(source_tile, source->span_)
      << "Internal error: YieldFixup tile.move source must be a TileType with MemRef";
  const auto source_memory = source_tile->GetMemorySpace();
  INTERNAL_CHECK_SPAN(source_memory.has_value(), source->span_)
      << "Internal error: source TileType must have memory_space for tile.move";
  INTERNAL_CHECK_SPAN(!(*source_memory == MemorySpace::Acc && *target_memory == MemorySpace::Acc),
                      source->span_)
      << "Internal error: MemoryReuse cannot reconcile divergent L0C accumulator buffers with "
         "tile.move; accumulator control-flow values must be coalesced before YieldFixup.";
  CHECK_SPAN(IsTileMoveEverSupported(*source_memory, *target_memory), source->span_)
      << "Cannot copy '" << source->name_hint_ << "' between distinct buffers: unsupported tile.move "
      << "memory-space pair " << MemorySpaceToString(*source_memory) << " -> "
      << MemorySpaceToString(*target_memory) << ". Produce the value in the destination buffer instead.";
  auto& op_reg = OpRegistry::GetInstance();
  std::vector<std::pair<std::string, std::any>> kwargs = {{"target_memory", std::any(target_memory.value())}};
  auto move_call = op_reg.Create("tile.move", {source}, kwargs, source->span_);
  auto moved_type =
      CloneTypeWithMemRefAndRemapExprs(source->GetType(), target_memref, visit_expr, target_memory);
  if (const auto tile = As<TileType>(moved_type); tile && tile_view_semantics::DenseVectorPitch(*tile)) {
    // A carry move writes the destination's pitched tile. The variable owns
    // the chosen slot; the call records only the descriptor of its result.
    const auto result_type = CloneTypeWithMemRef(moved_type, std::nullopt);
    move_call = std::make_shared<Call>(move_call->op_, move_call->args_, move_call->kwargs_,
                                       move_call->attrs_, result_type, move_call->span_);
  }
  auto moved_var = std::make_shared<Var>(name, moved_type, source->span_);
  auto move_stmt = std::make_shared<AssignStmt>(moved_var, move_call, source->span_);
  return {moved_var, move_stmt};
}

std::optional<backend::OpAliasRule> GetOutputAliasRule(const CallPtr& call) {
  const auto* ctx = PassContext::Current();
  const auto* backend =
      ctx ? ctx->TryGetBackend()
          : (backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr);
  if (backend) return backend->GetOpAliasRule(call);
  // Isolated passes historically use A2/A3 TCVT alias constraints before target selection.
  if (op_predicates::CastRequiresDisjointSource(call, /*is_a2a3=*/true)) {
    return backend::OpAliasRule{std::vector<size_t>{0}};
  }
  return std::nullopt;
}

// Resolve a tile Var to its MemRef base pointer (nullptr if it is not a tile or
// has no MemRef yet).  View ops share their source's base, so a view and its
// source resolve to the same pointer here.
const Var* TileMemRefBase(const VarPtr& v) {
  auto t = As<TileType>(v->GetType());
  if (t && t->memref_.has_value() && t->memref_.value()->base_) return t->memref_.value()->base_.get();
  return nullptr;
}

}  // namespace memory_reuse
}  // namespace ir
}  // namespace pypto
