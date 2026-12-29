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

#include "pypto/ir/transforms/utils/core_affinity.h"

#include <memory>
#include <optional>
#include <string>

#include "pypto/core/any_cast.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/expand_mixed_kernel/resident_mat.h"

namespace pypto {
namespace ir {
namespace core_affinity {

bool IsCubeMemorySpace(MemorySpace ms) { return ms != MemorySpace::DDR && ms != MemorySpace::Vec; }

// The memory space of the first tile-typed argument, whatever expression carries it.
//
// Matching only Var was wrong: a tuple projection consumed inline --
// `pl.tile.store(pair[0], [0, 0], out)`, which the DSL produces verbatim because
// neither the parser nor FlattenCallExpr hoists a projection into its own binding --
// is a TupleGetItemExpr, so the whole call fell through to SHARED. That is not a
// missing optimization: a vector store classified SHARED is replicated onto BOTH
// lanes by ExpandMixedKernel and never reaches the split pass's offset localization,
// so the two AIV lanes write the same rows. The question here is what the argument's
// TYPE says, and every expression has one.
std::optional<MemorySpace> GetFirstTileArgMemory(const CallPtr& call) {
  for (const auto& arg : call->args_) {
    if (!arg) continue;
    if (auto tile_type = std::dynamic_pointer_cast<const TileType>(arg->GetType())) {
      return tile_type->memory_space_;
    }
  }
  return std::nullopt;
}

CVDirection ClassifyMoveDirection(const CallPtr& call) {
  if (!call || !call->op_) return CVDirection::NONE;

  if (!IsOp(call, "tile.move")) return CVDirection::NONE;

  auto src_memory = GetFirstTileArgMemory(call);
  if (!src_memory.has_value()) return CVDirection::NONE;

  std::optional<MemorySpace> target_memory;
  for (const auto& [key, value] : call->kwargs_) {
    if (key == "target_memory") {
      target_memory = AnyCast<MemorySpace>(value, "target_memory");
      break;
    }
  }
  INTERNAL_CHECK_SPAN(target_memory.has_value(), call->span_)
      << "Internal error: tile.move missing target_memory kwarg";

  bool src_cube = core_affinity::IsCubeMemorySpace(src_memory.value());
  bool tgt_cube = core_affinity::IsCubeMemorySpace(target_memory.value());
  if (src_cube && !tgt_cube) return CVDirection::CUBE_TO_VECTOR;
  if (!src_cube && tgt_cube) return CVDirection::VECTOR_TO_CUBE;
  return CVDirection::NONE;
}

bool IsNoDuplicateCall(const CallPtr& call) {
  if (!call) return false;
  auto opnode = std::dynamic_pointer_cast<const Op>(call->op_);
  if (!opnode) return false;
  auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(opnode->name_)) return false;
  return registry.GetEntry(opnode->name_).IsNoDuplicate() || op_predicates::IsDCacheBypassWrite(call);
}

/// True when `call` is one of the zero-operand pipe barriers (`system.bar_*`).
///
/// They share a lane rule: each drains ONE hardware pipeline, and the two lanes
/// of a mixed kernel own different pipelines, so an author may pin one with
/// `core_type`. Listed by name because they carry no operand or memory spec to
/// infer a lane from.
bool IsPipeBarrier(const CallPtr& call) {
  return IsOp(call, "system.bar_mte1") || IsOp(call, "system.bar_mte2") || IsOp(call, "system.bar_mte3") ||
         IsOp(call, "system.bar_m") || IsOp(call, "system.bar_v") || IsOp(call, "system.bar_s") ||
         IsOp(call, "system.bar_fix") || IsOp(call, "system.bar_all");
}

bool IsHardVectorBarrier(const CallPtr& call) {
  return IsOp(call, "system.syncall") && call->GetKwarg<std::string>("mode", "hard") == "hard" &&
         ClassifyCallAffinity(call) != CoreAffinity::CUBE;
}

bool IsBufferToken(const CallPtr& call) {
  return IsOp(call, "system.get_buf") || IsOp(call, "system.rls_buf");
}

bool HasStatedLane(const CallPtr& call) {
  if (!call || !call->op_) return false;
  auto op = std::dynamic_pointer_cast<const Op>(call->op_);
  if (!op) return false;
  auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(op->name_)) return false;
  if (registry.GetEntry(op->name_).GetCoreAffinity().has_value()) return true;
  // The core_type-dispatched control ops (rules 2a / 2b below). Their lane is
  // author-written, so it is as explicit as a registry declaration even though
  // it is decided per call rather than per op.
  // A pipe barrier states its lane only when the author actually wrote
  // `core_type`. Without it the barrier is SHARED, and that IS the unstated
  // default -- reporting it as stated would exempt every existing barrier from
  // the split_aiv placement override and the AivSplitValid verifier.
  if (IsPipeBarrier(call)) return call->HasKwarg("core_type");
  // MTE2 exists on both cores. Every other accepted token pipe names its owner.
  if (IsBufferToken(call)) return call->GetKwarg<int>("pipe") != static_cast<int>(PipeType::MTE2);
  return IsOp(call, "system.syncall") || IsOp(call, "system.sync_set") || IsOp(call, "system.sync_wait") ||
         IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag") ||
         IsOp(call, "system.set_intra_block") || IsOp(call, "system.wait_intra_block");
}

CoreAffinity ClassifyCallAffinity(const CallPtr& call) {
  if (!call || !call->op_) return CoreAffinity::SHARED;
  if (std::dynamic_pointer_cast<const GlobalVar>(call->op_)) {
    return CoreAffinity::SHARED;
  }
  auto op = std::dynamic_pointer_cast<const Op>(call->op_);
  if (!op) return CoreAffinity::SHARED;

  auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(op->name_)) return CoreAffinity::SHARED;
  const auto& entry = registry.GetEntry(op->name_);

  if (call->HasAttr(resident_mat::kVectorPeer) &&
      (IsOp(op, "system.import_peer_buffer") || IsOp(op, "tile.bind_reserved_mat") ||
       IsOp(op, "tile.assemble"))) {
    return CoreAffinity::VECTOR;
  }
  if (call->HasAttr(resident_mat::kCubeOwner) &&
      (IsOp(op, "system.reserve_buffer") || IsOp(op, "tile.bind_reserved_mat"))) {
    return CoreAffinity::CUBE;
  }
  if (IsOp(op, "tile.assemble") && call->args_.size() >= 2) {
    if (call->HasAttr(resident_mat::kReservation)) return CoreAffinity::MIXED;
    const auto target = std::dynamic_pointer_cast<const TileType>(call->args_[0]->GetType());
    const auto source = std::dynamic_pointer_cast<const TileType>(call->args_[1]->GetType());
    const MemRef* binding = target && target->memref_ ? target->memref_->get() : nullptr;
    if (binding && binding->is_pinned_ && source && source->GetMemorySpace() == MemorySpace::Vec &&
        target->GetMemorySpace() == MemorySpace::Mat) {
      return CoreAffinity::VECTOR;
    }
  }

  // 1. Explicit override — cross-core ops, SPMD shared ops, tile.create/alloc.
  if (auto fixed = entry.GetCoreAffinity()) return *fixed;

  if (IsBufferToken(call)) {
    const auto pipe = static_cast<PipeType>(call->GetKwarg<int>("pipe"));
    if (pipe == PipeType::MTE2) return CoreAffinity::SHARED;
    return (pipe == PipeType::V || pipe == PipeType::MTE3) ? CoreAffinity::VECTOR : CoreAffinity::CUBE;
  }

  // 2. tile.move is MIXED when the move
  // crosses the C/V divide (the stmt logically runs on both sides — a tpush
  // on the producer plus a tpop on the consumer), otherwise inherits from
  // the src memory. The per-stmt "is this a boundary" decision lives in
  // boundary_moves; MIXED here is just the affinity label so CombineAffinity
  // rolls up correctly through compound stmts.
  if (IsOp(op, "tile.move")) {
    if (ClassifyMoveDirection(call) != CVDirection::NONE) return CoreAffinity::MIXED;
    auto ms = GetFirstTileArgMemory(call);
    return (ms && core_affinity::IsCubeMemorySpace(*ms)) ? CoreAffinity::CUBE : CoreAffinity::VECTOR;
  }

  // 2a. system.syncall is dynamically classified by its `core_type` (for both
  // the hard and soft forms): a "mix" barrier rendezvouses both cube and vector
  // cores, so it is SHARED (duplicated onto both lanes by ExpandMixedKernel);
  // "aic_only" runs on cube, "aiv_only" on vector. The hard form has no operands
  // and the soft form starts with a GM tensor, so either would otherwise
  // fall through to SHARED for every core_type. Classifying by core_type keeps
  // aiv_only/aic_only on their own lane in a mixed kernel.
  if (IsOp(op, "system.syncall")) {
    std::string core_type = "mix";
    for (const auto& [key, value] : call->kwargs_) {
      if (key == "core_type") {
        core_type = AnyCast<std::string>(value, "core_type");
        break;
      }
    }
    if (core_type == "aic_only") return CoreAffinity::CUBE;
    if (core_type == "aiv_only") return CoreAffinity::VECTOR;
    return CoreAffinity::SHARED;  // mix
  }

  // 2b. Explicit cross-core events are shared when authored inside an already
  // typed AIC/AIV function. A mixed InCore kernel, however, needs an explicit
  // target so ExpandMixedKernel retains the set/wait on only that lane.
  if (IsOp(op, "system.sync_set") || IsOp(op, "system.sync_wait") || IsOp(op, "system.set_flag") ||
      IsOp(op, "system.wait_flag") || IsOp(op, "system.set_intra_block") ||
      IsOp(op, "system.wait_intra_block")) {
    for (const auto& [key, value] : call->kwargs_) {
      if (key != "core_type") continue;
      const auto core_type = AnyCast<std::string>(value, "core_type");
      if (core_type == "aic") return CoreAffinity::CUBE;
      if (core_type == "aiv") return CoreAffinity::VECTOR;
    }
    return CoreAffinity::SHARED;
  }

  // 2b-bis. Pipe barriers (system.bar_*) drain ONE hardware pipeline, and the
  // two lanes of a mixed kernel own different pipelines -- FIX and MTE1 are
  // cube-side, V is vector-side. Without a stated lane a barrier falls through
  // to SHARED below (no operands, no memory spec), so ExpandMixedKernel
  // duplicates it onto both kernels and the lane that does not own the pipe
  // executes a barrier for it. `core_type` lets the author pin it, exactly as
  // rule 2b does for the event ops. Omitting it stays SHARED, which is what an
  // already typed AIC/AIV function wants: there is only one kernel to land in.
  if (IsPipeBarrier(call)) {
    for (const auto& [key, value] : call->kwargs_) {
      if (key != "core_type") continue;
      const auto core_type = AnyCast<std::string>(value, "core_type");
      if (core_type == "aic") return CoreAffinity::CUBE;
      if (core_type == "aiv") return CoreAffinity::VECTOR;
    }
    return CoreAffinity::SHARED;
  }

  // 2c. Explicit split-reshape ops are cross-C/V boundaries (the data crosses
  // the cube/vector divide as a tpush on the producer plus a tpop on the
  // consumer), so they roll up as MIXED exactly like a boundary tile.move.
  // ExpandMixedKernel's boundary arm folds them into tpush/tpop with the
  // op-driven fractal/post-move rules. aiv_shard = C->V, aic_gather = V->C.
  // The author-facing tensor.aiv_shard / tensor.aic_gather (pl.aiv_shard(tensor)
  // inside a pl.split_aiv region) are still tensor.* in the OutlineIncoreScopes
  // .. ConvertTensorToTileOps window, so recognize them here too — they mark the
  // same C/V boundary and must roll up as MIXED for cube/vector outlining.
  if (IsOp(op, "tile.aiv_shard") || IsOp(op, "tile.aic_gather") || IsOp(op, "tensor.aiv_shard") ||
      IsOp(op, "tensor.aic_gather")) {
    return CoreAffinity::MIXED;
  }

  // 3. Output memory — set_output_memory(...) / set_output_memory_from_kwarg(...).
  // Covers matmul family (Acc -> CUBE), vector elementwise (Vec -> VECTOR),
  // tile.load / tile.full / tile.create target_memory dispatch, and so on.
  const auto& spec = entry.GetMemorySpec();
  if (spec && spec->deduce_output_memory) {
    auto out = spec->deduce_output_memory(call->kwargs_);
    if (out.has_value()) {
      return core_affinity::IsCubeMemorySpace(*out) ? CoreAffinity::CUBE : CoreAffinity::VECTOR;
    }
    // nullopt means "inherit from first tile input" (set_output_memory_inherit_input)
    // — fall through to the first-tile-input branch below.
  }

  // 4. First tile input — covers view ops (slice/reshape/transpose/extract)
  // and non-tile-output ops that still run on the side of their input tile
  // (tile.store, tile.mscatter).
  auto in_ms = GetFirstTileArgMemory(call);
  if (in_ms.has_value()) {
    return core_affinity::IsCubeMemorySpace(*in_ms) ? CoreAffinity::CUBE : CoreAffinity::VECTOR;
  }

  return CoreAffinity::SHARED;
}

}  // namespace core_affinity
}  // namespace ir
}  // namespace pypto
