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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_TILE_SLOT_SCHEDULE_H_
#define PYPTO_IR_TRANSFORMS_UTILS_TILE_SLOT_SCHEDULE_H_

#include <optional>
#include <set>
#include <utility>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir {

enum class SoftwareSlotBinding { None, Load, Create, Invalid };

inline SoftwareSlotBinding GetSoftwareSlotBinding(const CallPtr& call) {
  if (!call || !call->GetAttr<bool>(kSoftwarePipelineSlotsAttr, false)) return SoftwareSlotBinding::None;
  if (IsOp(call, "tile.load")) return SoftwareSlotBinding::Load;
  if (IsOp(call, "tile.create")) return SoftwareSlotBinding::Create;
  return SoftwareSlotBinding::Invalid;
}

// Allocations with two or more slots selected inside one loop body.
//
// ptoas synchronizes such a body from the slot expressions, and has gotten two
// forms of it wrong:
//
// - Two slots filled and read in the same iteration. ptoas <= 0.55 guarded only
//   the FIRST `multi_tile_get` of an iteration, leaving the other load unguarded
//   against the next iteration's write — measured silently wrong on device with
//   ptoas 0.54 (hw-native-sys/PTOAS#1118). Fixed in 0.56, which guards the body
//   with one static event for the whole region: correct, but with none of the
//   per-slot overlap the region form exists for.
// - The prefetch: slot 0 filled before the loop, then each iteration fills slot
//   (i+1)%2 while reading slot i%2. ptoas <= 0.62 primes and drains both slots'
//   events as for a one-slot rotation, which is off by one here — wrong data for
//   an even trip count, a device hang for an odd one (hw-native-sys/PTOAS#1519).
//   0.63 fixed it; 0.64 and 0.65 prime both slots again and fail on device the
//   same two ways.
//
// Two unconditional full writes to complementary slots have no loop-carried
// payload when each loop fills its own slots before use and neither escapes
// through a phi. Keep read-only bindings, preloads and predication guarded.
class TileSlotSchedule : public IRVisitor {
 public:
  std::set<const Var*> bases;  ///< Allocations with >= 2 slots live in one loop body
  std::set<const Var*> may_read_previous_iteration;

  // Tile chooses one representation for every addressed slot region in a
  // function. Buffer preload lowering uses the same decision.
  [[nodiscard]] bool RequiresAddressedSubviews() const { return has_runtime_control_ || !bases.empty(); }
  [[nodiscard]] bool HasMarkedLoop() const { return has_marked_loop_; }

  void VisitStmt_(const ForStmtPtr& op) override {
    has_marked_loop_ |= op->HasAttr(kSoftwarePipelineSlotsAttr);
    has_runtime_control_ |= !transform_utils::EvalConstInt(op->start_) ||
                            !transform_utils::EvalConstInt(op->stop_) ||
                            !transform_utils::EvalConstInt(op->step_);
    VisitLoop(op, op.get());
  }
  void VisitStmt_(const WhileStmtPtr& op) override {
    has_runtime_control_ = true;
    VisitLoop(op, nullptr);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    has_runtime_control_ = true;
    ++branch_depth_;
    IRVisitor::VisitStmt_(op);
    --branch_depth_;
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (auto tile_type = GetTileTypeWithMemRef(op->var_->GetType())) {
      const auto memref = GetDefinedMemRef(tile_type);
      if (memref->slot_count_ > 1 && memref->slot_index_.value_or(nullptr)) {
        const auto* base = memref->base_.get();
        if (loop_depth_ > 0 && !per_loop_seen_.insert(base).second) bases.insert(base);
        const auto call = As<Call>(op->value_);
        const auto phase = FreshWritePhase(tile_type, *memref, call);
        if (!phase || !per_loop_writes_.emplace(base, *phase).second) {
          may_read_previous_iteration.insert(base);
        }
      }
    }
    IRVisitor::VisitStmt_(op);
  }

 private:
  [[nodiscard]] std::optional<unsigned> FreshWritePhase(const TileTypePtr& tile, const MemRef& memref,
                                                        const CallPtr& call) const {
    if (!loop_ || loop_depth_ != 1 || branch_depth_ || memref.slot_count_ != 2 || !call ||
        !(IsOp(call, "tile.load") || IsOp(call, "tile.matmul")) ||
        !PhysicalShapesEqual(tile->shape_, GetValidShape(tile))) {
      return std::nullopt;
    }
    const auto index = memref.slot_index_.value_or(nullptr);
    // The simplifier drops i % 2 when the loop bounds already imply it.
    // CanonicalSlotCollector checks those bounds before the region is emitted.
    if (index.get() == loop_->loop_var_.get()) return 0;
    const auto mod = As<FloorMod>(index);
    if (!mod || transform_utils::EvalConstInt(mod->right_) != 2) return std::nullopt;
    if (mod->left_.get() == loop_->loop_var_.get()) return 0;
    const auto add = As<Add>(mod->left_);
    if (add && add->left_.get() == loop_->loop_var_.get() &&
        transform_utils::EvalConstInt(add->right_) == 1) {
      return 1;
    }
    return std::nullopt;
  }

  template <typename LoopPtr>
  void VisitLoop(const LoopPtr& op, const ForStmt* loop) {
    // Each loop body counts on its own: two slots in *sibling* loops are never
    // live together, and a nested loop's own body is the iteration that matters.
    auto saved = std::exchange(per_loop_seen_, {});
    auto saved_writes = std::exchange(per_loop_writes_, {});
    const auto* previous = loop_;
    loop_ = loop;
    ++loop_depth_;
    IRVisitor::VisitStmt_(op);
    --loop_depth_;
    loop_ = previous;
    per_loop_seen_ = std::move(saved);
    per_loop_writes_ = std::move(saved_writes);
  }

  bool has_runtime_control_ = false;
  bool has_marked_loop_ = false;
  int loop_depth_ = 0;
  int branch_depth_ = 0;
  const ForStmt* loop_ = nullptr;
  std::set<std::pair<const Var*, unsigned>> per_loop_writes_;
  std::set<const Var*> per_loop_seen_;
};

}  // namespace pypto::ir

#endif  // PYPTO_IR_TRANSFORMS_UTILS_TILE_SLOT_SCHEDULE_H_
