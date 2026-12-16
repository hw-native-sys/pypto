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

#include "src/codegen/pto/multi_buffer_emitter.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/multi_buffer_geometry.h"
#include "pypto/ir/transforms/utils/slot_index_qualification.h"
#include "pypto/ir/transforms/utils/tile_buf_signature.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/codegen/pto/pto_function_state.h"
#include "src/codegen/pto/pto_tile_storage_plan.h"

namespace pypto::codegen {

using ir::As;
using ir::AssignStmtPtr;
using ir::ExprPtr;
using ir::FunctionPtr;
using ir::ScalarType;
using ir::TileType;

TileTypeComponents SlotTileComponents(const ir::TileTypePtr& tile_type, const std::string& dtype,
                                      bool addressed) {
  auto c = ExtractTileTypeInfo(*tile_type, dtype);

  if (!addressed) {
    return c;
  }
  // Static zero has no PTO-ISA GetValidRow/GetValidCol overload. A dynamic
  // view is initialized explicitly by its emitter, including the all-zero
  // replay marker; a default-constructed reshape alone does not initialize it.
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile_type);
  const auto& valid = view.valid_shape;
  const bool empty = ir::tile_view_semantics::HasZeroValidExtent(valid);
  if (!empty) {
    if (valid.size() == 1) {
      // Match ComputeAllocTileFields / ExtractTileTypeInfo: a 1-D valid_shape
      // maps to rows=1, cols=shape[0]. Keep positive constant views static,
      // including the implicit row, without a runtime metadata update.
      if (auto v_col = As<ir::ConstInt>(valid[0])) {
        c.v_row = 1;
        c.v_col = v_col->value_;
        c.v_row_dynamic = false;
        c.v_col_dynamic = false;
      }
    } else if (valid.size() >= 2) {
      auto v_row = As<ir::ConstInt>(valid[0]);
      auto v_col = As<ir::ConstInt>(valid[1]);
      if (v_row && v_col) {
        c.v_row = v_row->value_;
        c.v_col = v_col->value_;
        c.v_row_dynamic = false;
        c.v_col_dynamic = false;
      }
    }
  }
  return c;
}

namespace {

// Base Ptrs of tile phis — an `IfStmt` / `ForStmt` / `WhileStmt` return var, or a
// loop-carried iter_arg. Under the PTOAS planner those take a handle declared in
// the function head (see pto_control_flow_codegen.cpp), which a per-use
// `pto.multi_tile_get` cannot supply: a runtime slot index is not in scope there.
// An allocation whose slots feed one is therefore rejected, not degraded.
class TilePhiBaseCollector : public ir::IRVisitor {
 public:
  std::set<const ir::Var*> bases;

  void VisitStmt_(const ir::IfStmtPtr& op) override {
    Record(op->return_vars_);
    ir::IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ir::ForStmtPtr& op) override {
    Record(op->return_vars_);
    Record(op->iter_args_);
    ir::IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ir::WhileStmtPtr& op) override {
    Record(op->return_vars_);
    Record(op->iter_args_);
    ir::IRVisitor::VisitStmt_(op);
  }

 private:
  template <typename VarLikePtr>
  void Record(const std::vector<VarLikePtr>& vars) {
    for (const auto& var : vars) {
      if (!var) {
        continue;
      }
      auto tile_type = ir::GetTileTypeWithMemRef(var->GetType());
      if (!tile_type) {
        continue;
      }
      bases.insert(ir::GetDefinedMemRef(tile_type)->base_.get());
    }
  }
};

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
class CoLiveSlotCollector : public ir::IRVisitor {
 public:
  std::set<const ir::Var*> bases;  ///< Allocations with >= 2 slots live in one loop body
  std::set<const ir::Var*> may_read_previous_iteration;

  void VisitStmt_(const ir::ForStmtPtr& op) override { VisitLoop(op, op.get()); }
  void VisitStmt_(const ir::WhileStmtPtr& op) override { VisitLoop(op, nullptr); }

  void VisitStmt_(const ir::IfStmtPtr& op) override {
    ++branch_depth_;
    ir::IRVisitor::VisitStmt_(op);
    --branch_depth_;
  }

  void VisitStmt_(const ir::AssignStmtPtr& op) override {
    if (auto tile_type = ir::GetTileTypeWithMemRef(op->var_->GetType())) {
      const auto memref = ir::GetDefinedMemRef(tile_type);
      if (memref->slot_count_ > 1 && memref->slot_index_.value_or(nullptr)) {
        const auto* base = memref->base_.get();
        if (loop_depth_ > 0 && !per_loop_seen_.insert(base).second) {
          bases.insert(base);
        }
        const auto call = As<ir::Call>(op->value_);
        const auto phase = FreshWritePhase(tile_type, *memref, call);
        if (!phase || !per_loop_writes_.emplace(base, *phase).second) {
          may_read_previous_iteration.insert(base);
        }
      }
    }
    ir::IRVisitor::VisitStmt_(op);
  }

 private:
  [[nodiscard]] std::optional<unsigned> FreshWritePhase(const ir::TileTypePtr& tile, const ir::MemRef& memref,
                                                        const ir::CallPtr& call) const {
    if (!loop_ || loop_depth_ != 1 || branch_depth_ || memref.slot_count_ != 2 || !call ||
        !(ir::IsOp(call, "tile.load") || ir::IsOp(call, "tile.matmul")) ||
        !ir::PhysicalShapesEqual(tile->shape_, ir::GetValidShape(tile))) {
      return std::nullopt;
    }
    const auto index = memref.slot_index_.value_or(nullptr);
    // The simplifier drops i % 2 when the loop bounds already imply it.
    // CanonicalSlotCollector checks those bounds before the region is emitted.
    if (index.get() == loop_->loop_var_.get()) {
      return 0;
    }
    const auto mod = As<ir::FloorMod>(index);
    if (!mod || ir::transform_utils::EvalConstInt(mod->right_) != 2) {
      return std::nullopt;
    }
    if (mod->left_.get() == loop_->loop_var_.get()) {
      return 0;
    }
    const auto add = As<ir::Add>(mod->left_);
    if (add && add->left_.get() == loop_->loop_var_.get() &&
        ir::transform_utils::EvalConstInt(add->right_) == 1) {
      return 1;
    }
    return std::nullopt;
  }

  template <typename LoopPtr>
  void VisitLoop(const LoopPtr& op, const ir::ForStmt* loop) {
    // Each loop body counts on its own: two slots in *sibling* loops are never
    // live together, and a nested loop's own body is the iteration that matters.
    auto saved = std::exchange(per_loop_seen_, {});
    auto saved_writes = std::exchange(per_loop_writes_, {});
    const auto* previous = loop_;
    loop_ = loop;
    ++loop_depth_;
    ir::IRVisitor::VisitStmt_(op);
    --loop_depth_;
    loop_ = previous;
    per_loop_seen_ = std::move(saved);
    per_loop_writes_ = std::move(saved_writes);
  }

  int loop_depth_ = 0;
  int branch_depth_ = 0;
  const ir::ForStmt* loop_ = nullptr;
  std::set<std::pair<const ir::Var*, unsigned>> per_loop_writes_;
  std::set<const ir::Var*> per_loop_seen_;
};

// Compare what the backend can represent without rendering PTO types. The
// payload of a dynamic valid dimension is supplied by a constructor operand.
auto SlotLayoutKey(const TileTypeComponents& c) {
  return std::make_tuple(c.dtype_str, c.rows, c.cols, c.blayout, c.slayout, c.fractal, c.pad, c.compact,
                         c.v_row_dynamic, c.v_row_dynamic ? 0 : c.v_row, c.v_col_dynamic,
                         c.v_col_dynamic ? 0 : c.v_col);
}

/// One allocation's slots, accumulated over every tile bound to it. `blocker`
/// is empty while the allocation can still become a region, and otherwise says
/// what stopped it — the author has to hear that, because under this planner a
/// slotted declaration has no fallback that keeps its slots apart.
struct SlotRegionPlan {
  uint64_t count = 1;
  TileTypeComponents components;
  /// The valid extent every slot must share, taken from the reference tile.
  /// Held as plain values plus a flag rather than an optional: `blocker` is what
  /// decides whether they are usable, and an optional here reads as if a null
  /// extent were a state the emission below has to handle.
  bool has_extents = false;
  int64_t valid_row = 0;
  int64_t valid_col = 0;
  ir::VarPtr first_tile;      ///< Diagnostic anchor: the first tile seen
  ir::VarPtr reference_tile;  ///< The first slot-selecting tile: geometry
  std::string blocker;
  std::optional<int64_t> base_address;
};

struct MultiBufferPlan {
  std::vector<std::pair<const ir::Var*, SlotRegionPlan>> regions;
  std::set<const ir::Expr*> unsigned_remainders;
  bool addressed_subviews = false;
};

MultiBufferPlan BuildMultiBufferPlan(const FunctionPtr& func, const TileStoragePlan& storage,
                                     const backend::Backend& backend, bool addressed) {
  MultiBufferPlan plan;
  bool use_addressed_slots = false;
  if (addressed) {
    // Runtime/predicated schedules use the ordinary shared-parent/subview
    // API; co-live static slots select the same safe representation below.
    // Do not encode a stronger event contract using private backend attributes.
    class SlotSyncScope : public ir::IRVisitor {
     public:
      bool addressed = false;
      void VisitStmt_(const ir::IfStmtPtr&) override { addressed = true; }
      void VisitStmt_(const ir::WhileStmtPtr&) override { addressed = true; }
      void VisitStmt_(const ir::ForStmtPtr& loop) override {
        if (!ir::transform_utils::EvalConstInt(loop->start_) ||
            !ir::transform_utils::EvalConstInt(loop->stop_) ||
            !ir::transform_utils::EvalConstInt(loop->step_)) {
          addressed = true;
        }
        ir::IRVisitor::VisitStmt_(loop);
      }
    } scope;
    scope.VisitStmt(func->body_);
    use_addressed_slots = scope.addressed;
  }

  TilePhiBaseCollector phi_collector;
  CoLiveSlotCollector colive_collector;
  ir::CanonicalSlotCollector canonical_collector;
  if (func->body_) {
    phi_collector.VisitStmt(func->body_);
    colive_collector.VisitStmt(func->body_);
    if (addressed || !colive_collector.bases.empty()) {
      canonical_collector.VisitStmt(func->body_);
    }
  }
  // PTOAS 0.64/0.65 mis-synchronize co-live prefetch slots even with static
  // trip counts (#1519). Parent subviews keep alias identity without relying
  // on the affected multi-tile startup/drain event calculation.
  if (addressed && !colive_collector.bases.empty()) {
    use_addressed_slots = true;
  }
  if (addressed) {
    plan.unsigned_remainders = std::move(canonical_collector.remainders);
  }

  std::map<const ir::Var*, SlotRegionPlan> candidates;
  std::vector<const ir::Var*> discovery_order;

  // Pass 1: find the slotted allocations, and take each one's geometry from the
  // first tile that actually *selects* a slot. A tile that binds the allocation
  // whole is still recorded (pass 2 rejects the allocation for it) but must not
  // supply the baseline — it names no slot, so its type says nothing about what
  // the slots hold. Reading geometry from whichever tile came first would also
  // make the outcome depend on discovery order.
  for (const auto& entry : storage.tile_var_allocs) {
    const auto& tile_var = entry.var;
    const auto& tile_type = entry.tile_type;
    auto memref = ir::GetDefinedMemRef(tile_type);
    if (memref->slot_count_ <= 1) {
      continue;
    }
    const ir::Var* base = memref->base_.get();
    auto [it, fresh] = candidates.try_emplace(base);
    SlotRegionPlan& candidate = it->second;
    if (fresh) {
      discovery_order.push_back(base);
      candidate.first_tile = tile_var;
      // Count comes from any binding — they all read it off one declaration, and
      // InitMemRef has already rejected a disagreement — so the diagnostic below
      // states the declared count even when no tile selects a slot.
      candidate.count = memref->slot_count_;
    }
    if (candidate.reference_tile || !memref->slot_index_.value_or(nullptr)) {
      continue;
    }
    // A multi-buffer region's slots bypass ordinary alloc_tile validation:
    // the whole region is emitted as one `pto.alloc_multi_tile` by
    // EmitRegionAllocs, which takes only the rendered strings. Run
    // the flat-extent check on the reference tile, which describes every slot,
    // so a slotted tile gets the same PyPTO diagnostic as a plain one instead
    // of reaching PTOAS. (The boxed-extent rule has the same gap here, but it
    // predates this check and widening it is not this change's business.)
    CheckFlatTileExtents(*tile_type, ExtractTileTypeInfo(*tile_type, DataTypeToMLIR(tile_type->dtype_)),
                         &tile_var->span_);
    candidate.components = SlotTileComponents(tile_type, DataTypeToMLIR(tile_type->dtype_), addressed);
    const auto reference_extents = ir::StaticSlotValidExtents(tile_type);
    candidate.has_extents = reference_extents.has_value();
    candidate.valid_row = candidate.has_extents ? reference_extents->first : 0;
    candidate.valid_col = candidate.has_extents ? reference_extents->second : 0;
    candidate.reference_tile = tile_var;
  }
  if (candidates.empty()) {
    return plan;
  }

  // Pass 2: every tile on a slotted allocation has to select a slot of the same
  // type — ptoas requires `multi_tile_get`'s result to equal the region's slot
  // type, and a user that selects no slot (a view of the region, an unsubscripted
  // binding) wants an address the region hands out to nobody.
  for (const auto& entry : storage.tile_var_allocs) {
    const auto& tile_var = entry.var;
    const auto& tile_type = entry.tile_type;
    auto memref = ir::GetDefinedMemRef(tile_type);
    auto it = candidates.find(memref->base_.get());
    if (it == candidates.end()) {
      continue;
    }
    SlotRegionPlan& candidate = it->second;
    if (!candidate.blocker.empty()) {
      continue;  // first reason wins
    }
    const auto support = backend::CheckAscendIncoreDataTypeSupport(
        backend.RequireExtension<backend::AscendTargetSpec>(), tile_type->dtype_);
    CHECK(support.status == backend::OpSupportStatus::Supported) << support.reason;
    const auto components = SlotTileComponents(tile_type, DataTypeToMLIR(tile_type->dtype_), addressed);
    const auto extents = ir::StaticSlotValidExtents(tile_type);
    const bool static_extents = extents.has_value();
    const int64_t tile_valid_row = static_extents ? extents->first : 0;
    const int64_t tile_valid_col = static_extents ? extents->second : 0;

    const auto space = tile_type->memory_space_;
    if (!memref->slot_index_.value_or(nullptr)) {
      candidate.blocker = "tile '" + tile_var->name_hint_ + "' binds it without selecting a slot";
    } else if (memref->slot_count_ != candidate.count) {
      candidate.blocker = "its tiles disagree on how many slots it has";
    } else if (candidate.count > ir::kMaxRotatingSlots) {
      candidate.blocker = "ptoas supports " + std::to_string(ir::kMinRotatingSlots) + " to " +
                          std::to_string(ir::kMaxRotatingSlots) + " slots, and it declares " +
                          std::to_string(candidate.count);
    } else if ((tile_type->memory_space_ !=
                    As<TileType>(candidate.reference_tile->GetType())->memory_space_ ||
                SlotLayoutKey(components) != SlotLayoutKey(candidate.components)) &&
               !(addressed && candidate.reference_tile &&
                 ir::TileBufSignature::FromTileType(*tile_type)
                     .IsFullSlotAlias(ir::TileBufSignature::FromTileType(
                         *As<TileType>(candidate.reference_tile->GetType()))))) {
      candidate.blocker = "its slots hold differently shaped tiles, and ptoas slots are uniform";
    } else if (!static_extents || !candidate.has_extents) {
      // Either this tile or the reference slot has a runtime extent; name the one
      // that does, since that is the annotation to change.
      const auto& offender = static_extents ? candidate.reference_tile : tile_var;
      candidate.blocker = "tile '" + offender->name_hint_ +
                          "' has a runtime valid shape, and a region declares one static extent for "
                          "all its slots";
    } else if ((tile_valid_row != candidate.valid_row || tile_valid_col != candidate.valid_col) &&
               !(addressed && ir::TileBufSignature::FromTileType(*tile_type)
                                  .IsFullSlotAlias(ir::TileBufSignature::FromTileType(
                                      *As<TileType>(candidate.reference_tile->GetType()))))) {
      candidate.blocker = "its slots declare different valid shapes (" + std::to_string(candidate.valid_row) +
                          "x" + std::to_string(candidate.valid_col) + " and " +
                          std::to_string(tile_valid_row) + "x" + std::to_string(tile_valid_col) +
                          "), and a region declares one valid extent for all of them";
    } else if (!space || !ir::IsMultiBufferSpace(space)) {
      candidate.blocker = "ptoas multi-buffer covers the Vec, Mat and Acc memory spaces only";
    } else if (phi_collector.bases.count(memref->base_.get()) != 0) {
      candidate.blocker = "one of its slots is carried out of an if or a loop as a phi";
    } else if (colive_collector.bases.count(memref->base_.get()) != 0 &&
               ((addressed ? !use_addressed_slots
                           : colive_collector.may_read_previous_iteration.count(memref->base_.get()) != 0) ||
                canonical_collector.unsupported_bases.count(memref->base_.get()) != 0)) {
      candidate.blocker =
          "two of its slots are live at once inside a loop, and ptoas mis-synchronizes one form of "
          "that — a slot filled an iteration ahead of its read — into wrong data or a device hang "
          "(hw-native-sys/PTOAS#1519). Use one slot per iteration or fill both complementary "
          "slots with unconditional loads or fresh matmuls before consuming them in that iteration";
    } else if (addressed) {
      const auto size = ir::utils::StaticPhysicalAllocationBytes(tile_type, *space, backend);
      const auto alignment = backend.GetMemAlignment(*space);
      const auto base = FixedMultiBufferBase(memref);
      // Start with the flat Vec representation used by the software-pipeline
      // lowering. Packed carriers and matrix padding need a separate stride proof.
      const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile_type);
      if (space != ir::MemorySpace::Vec || tile_type->dtype_.GetBit() < 8 ||
          view.slayout != ir::TileLayout::none_box || !size || *size != memref->size_ || !base ||
          (alignment > 0 &&
           (static_cast<uint64_t>(*base) % alignment != 0 || memref->size_ % alignment != 0))) {
        candidate.blocker = "its addressed slot stride or region base cannot be represented exactly";
      } else if (candidate.base_address && *candidate.base_address != *base) {
        candidate.blocker = "its slots do not share one fixed region base";
      } else {
        candidate.base_address = base;
      }
    }
  }

  for (const ir::Var* base : discovery_order) {
    SlotRegionPlan& candidate = candidates.at(base);
    // Ordinary addressed regions retain their per-tile representation. A verified
    // software schedule also requires slot identity for asynchronous dependencies.
    if (addressed && !candidate.blocker.empty()) {
      CHECK_SPAN(!canonical_collector.verified_bases.count(base), candidate.first_tile->span_)
          << "Software pipeline slot representation is unsupported for region '" << base->name_hint_
          << "': " << candidate.blocker << ". Slot identity is required for asynchronous synchronization.";
      LOG_DEBUG << "Addressed multi-buffer '" << base->name_hint_
                << "' retained individual tiles: " << candidate.blocker;
      continue;
    }
    // Degrading to one alloc_tile per slot would silently undo the separation the
    // author declared — ptoas would be free to plan the slots on top of each
    // other. Say what is unsupported instead.
    CHECK_SPAN(candidate.blocker.empty(), candidate.first_tile->span_)
        << "The declared allocation 'pl.MemRef(\"" << base->name_hint_ << "\", slots=" << candidate.count
        << ")' cannot be lowered to a ptoas multi-buffer region because " << candidate.blocker
        << ". Under memory_planner=PTOAS the slots have no other way to stay apart — adjust the "
           "declaration, or compile with the default PyPTO memory planner.";

    plan.regions.emplace_back(base, std::move(candidate));
  }
  plan.addressed_subviews = use_addressed_slots;
  return plan;
}
}  // namespace

MultiBufferEmitter::MultiBufferEmitter(PTOCodegen& cg) : cg_(cg) {}

void MultiBufferEmitter::Reset() {
  multi_buffer_regions_.clear();
  multi_buffer_region_order_.clear();
  ClearRegionSlotCache();
}

void MultiBufferEmitter::ClearRegionSlotCache() { slot_index_ssa_.clear(); }

void MultiBufferEmitter::PlanRegions(const FunctionPtr& func) {
  multi_buffer_regions_.clear();
  multi_buffer_region_order_.clear();

  INTERNAL_CHECK_SPAN(cg_.fs_->tile.tile_storage_plan, func->span_)
      << "Internal error: multi-buffer planning requires a tile storage plan";
  const auto& storage = *cg_.fs_->tile.tile_storage_plan;
  if (cg_.emit_tile_addr_ && !storage.has_software_pipeline_slots) {
    return;
  }

  auto plan = BuildMultiBufferPlan(func, storage, *cg_.backend_, cg_.emit_tile_addr_);
  if (cg_.emit_tile_addr_) {
    cg_.fs_->core.unsigned_slot_remainders = std::move(plan.unsigned_remainders);
  }
  for (const auto& [base, candidate] : plan.regions) {
    // The region uses the reference tile's static valid extent because runtime
    // extents are out of scope at the function head. Addressed full-slot aliases
    // may declare different logical shapes or valid extents for the same physical slot.
    MultiBufferRegion region;
    if (candidate.base_address) {
      region.addr_ssa = cg_.GetOrEmitConstant(*candidate.base_address, DataType::INT64);
    }
    const auto region_valid = GetPtoTileCoordinates(
        *As<TileType>(candidate.reference_tile->GetType()),
        {std::make_shared<ir::ConstInt>(candidate.valid_row, DataType::INDEX, ir::Span::unknown()),
         std::make_shared<ir::ConstInt>(candidate.valid_col, DataType::INDEX, ir::Span::unknown())});
    region.valid_row_ssa = cg_.GetOrEmitConstant(As<ir::ConstInt>(region_valid[0])->value_, DataType::INDEX);
    region.valid_col_ssa = cg_.GetOrEmitConstant(As<ir::ConstInt>(region_valid[1])->value_, DataType::INDEX);
    region.count = candidate.count;
    const auto slot_type = As<TileType>(candidate.reference_tile->GetType());
    region.slot_type_str = cg_.emit_tile_addr_ ? cg_.GetViewTileBufTypeStringFromTileType(slot_type)
                                               : cg_.GetTileBufTypeStringFromTileType(slot_type);
    region.mtb_type_str = FormatMultiTileBufTypeString(region.slot_type_str, region.count);
    region.region_ssa = cg_.NewNamedTemp(base->name_hint_ + "_mb");
    if (plan.addressed_subviews) {
      const auto type = As<TileType>(candidate.reference_tile->GetType());
      const auto c = ExtractTileTypeInfo(*type, cg_.GetTypeString(type->dtype_));
      region.slot_elements = static_cast<int64_t>(ir::GetDefinedMemRef(type)->size_) /
                             static_cast<int64_t>(type->dtype_.GetBit() / 8);
      auto flat_type = [&](int64_t rows, int64_t columns) {
        return FormatTileBufTypeString("vec", c.dtype_str, rows, columns, ir::TileLayout::row_major,
                                       ir::TileLayout::none_box, 512, c.pad, c.compact, rows, columns);
      };
      // Full rows are contiguous subviews. Cropping columns would retain the
      // parent's pitch in PTOAS and prevent reshaping back to the tile.
      region.flat_slot_type_str = flat_type(1, region.slot_elements);
      region.parent_type_str = flat_type(static_cast<int64_t>(region.count), region.slot_elements);
    }

    multi_buffer_regions_.emplace(base, std::move(region));
    multi_buffer_region_order_.push_back(base);
  }
}

const MultiBufferRegion* MultiBufferEmitter::GetRegion(const ir::MemRefPtr& memref) const {
  if (!memref || multi_buffer_regions_.empty()) {
    return nullptr;
  }
  auto it = multi_buffer_regions_.find(memref->base_.get());
  return it != multi_buffer_regions_.end() ? &it->second : nullptr;
}

bool MultiBufferEmitter::TryEmitMultiTileGet(const ir::TileTypePtr& type, const std::string& tile_buf,
                                             const ir::Span& span) {
  const auto memref = ir::GetDefinedMemRef(type);
  const MultiBufferRegion* region = GetRegion(memref);
  if (region == nullptr) {
    return false;
  }

  // Eligibility already established that every tile on this allocation selects a
  // slot, so a missing index here is a planning bug, not an unsupported program.
  const ExprPtr slot_index = memref->slot_index_.value_or(nullptr);
  INTERNAL_CHECK_SPAN(slot_index, span) << "Internal error: MemRef on multi-buffer region '"
                                        << memref->base_->name_hint_ << "' carries no slot index";
  std::string region_ssa = region->region_ssa;
  // ptoas reads the slot as an `index` SSA and matches its affine form (`iv % N`,
  // `(iv ± c) % N`, a constant) to decide whether two accesses can touch the same
  // slot. Passing the index itself — not the byte offset InitMemRef derived from
  // it — is what keeps that analysis, and with it the per-slot event ids.
  std::string slot_ssa;
  if (auto const_index = As<ir::ConstInt>(slot_index)) {
    slot_ssa = cg_.GetOrEmitConstant(const_index->value_, DataType::INDEX);
  } else {
    // Check the type before lowering: GetExprAsCode already writes the expression
    // out, so a rejection after it would leave dead code in the stream.
    auto scalar_type = As<ScalarType>(slot_index->GetType());
    CHECK_SPAN(scalar_type && (scalar_type->dtype_.IsInt() || scalar_type->dtype_ == DataType::INDEX), span)
        << "A slot index must be an integer or index expression, got "
        << (scalar_type ? cg_.GetTypeString(scalar_type->dtype_) : std::string("a non-scalar"));
    if (cg_.fs_->core.unsigned_slot_remainders.count(slot_index.get()) != 0) {
      auto mod = As<ir::FloorMod>(slot_index);
      ExprPtr induction = mod->left_;
      int64_t offset = 0;
      if (auto add = As<ir::Add>(induction)) {
        offset = As<ir::ConstInt>(add->right_)->value_;
        induction = add->left_;
      }
      const auto key = std::make_tuple(induction.get(), offset, As<ir::ConstInt>(mod->right_)->value_);
      auto found = slot_index_ssa_.find(key);
      if (found != slot_index_ssa_.end()) {
        slot_ssa = found->second;
      } else {
        // The scalar emitter owns operand conversion and the proven unsigned
        // spelling; keep only slot-expression deduplication here.
        slot_ssa = cg_.GetExprAsCode(slot_index);
        slot_index_ssa_.emplace(key, slot_ssa);
      }
    } else {
      slot_ssa = cg_.GetExprAsCode(slot_index);
    }
    if (scalar_type->dtype_ != DataType::INDEX) {
      std::string idx = cg_.NewTemp();
      cg_.Emit(idx + " = arith.index_cast " + slot_ssa + " : " + cg_.GetTypeString(scalar_type->dtype_) +
               " to index");
      slot_ssa = idx;
    }
  }

  const auto result_type = cg_.GetTileBufTypeStringFromTileType(type);
  const auto& carrier_type =
      region->parent_type_str.empty() ? region->slot_type_str : region->flat_slot_type_str;
  const auto carrier = result_type == carrier_type ? tile_buf : cg_.NewNamedTemp("slot_carrier");
  if (region->parent_type_str.empty()) {
    cg_.Emit(carrier + " = pto.multi_tile_get " + region_ssa + "[" + slot_ssa +
             "] : " + region->mtb_type_str + " -> " + carrier_type);
  } else {
    const auto zero = cg_.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
    cg_.Emit(carrier + " = pto.subview " + region_ssa + "[" + slot_ssa + ", " + zero + "] sizes [1, " +
             std::to_string(region->slot_elements) + "] : " + region->parent_type_str + " -> " +
             carrier_type);
    // A direct slot handle can retain the parent tile's native dimensions.
    if (carrier == tile_buf) {
      cg_.fs_->tile.subview_ssas.insert(tile_buf);
    }
  }
  if (carrier != tile_buf) {
    cg_.Emit(tile_buf + " = pto.treshape " + carrier + " : " + carrier_type + " -> " + result_type);
  }
  cg_.fs_->tile.ssa_to_tile_buf_type[tile_buf] = result_type;
  return true;
}

void MultiBufferEmitter::EmitRegionAllocs() {
  for (const ir::Var* base : multi_buffer_region_order_) {
    const MultiBufferRegion& region = multi_buffer_regions_.at(base);
    // PyPTO owns a fixed region base; PTOAS planner mode omits the address.
    // Both extents are static and shared by every slot.
    // Region declarations are synthesized from the whole allocation rather than
    // one statement, so the base variable's span is the closest true source.
    PTOCodegen::SpanScope base_loc(&cg_, &base->span_);
    if (!region.parent_type_str.empty()) {
      cg_.Emit(region.region_ssa + " = pto.alloc_tile addr = " + region.addr_ssa + " : " +
               region.parent_type_str);
      continue;
    }
    const std::string address = region.addr_ssa.empty() ? "" : " addr = " + region.addr_ssa;
    const auto valid_row = region.slot_type_str.find("v_row=?") != std::string::npos
                               ? " valid_row = " + region.valid_row_ssa
                               : "";
    const auto valid_col = region.slot_type_str.find("v_col=?") != std::string::npos
                               ? " valid_col = " + region.valid_col_ssa
                               : "";
    cg_.Emit(region.region_ssa + " = pto.alloc_multi_tile" + address + valid_row + valid_col + " : " +
             region.mtb_type_str);
  }
}

ir::VarPtr MultiBufferEmitter::FindMultiTileInputAlias(const AssignStmtPtr& stmt) const {
  if (!cg_.emit_tile_addr_ || !cg_.fs_->tile.tile_storage_plan ||
      !cg_.fs_->tile.tile_storage_plan->has_software_pipeline_slots) {
    return nullptr;
  }
  auto result_type = ir::GetTileTypeWithMemRef(stmt->var_->GetType());
  auto call = As<ir::Call>(stmt->value_);
  if (!result_type || !call || !call->op_ || !ir::OpRegistry::GetInstance().IsRegistered(call->op_->name_)) {
    return nullptr;
  }
  auto result_memref = ir::GetDefinedMemRef(result_type);
  if (result_memref->slot_count_ <= 1) {
    return nullptr;
  }
  const auto& entry = ir::OpRegistry::GetInstance().GetEntry(call->op_->name_);
  if (!entry.IsInplaceSafe()) {
    return nullptr;
  }
  for (const auto index : entry.ForbidOutputAliasArgs()) {
    if (index >= call->args_.size()) {
      continue;
    }
    auto forbidden_type = ir::GetTileTypeWithMemRef(call->args_[index]->GetType());
    if (forbidden_type && ir::CompareBaseAddress(ir::GetDefinedMemRef(forbidden_type), result_memref) !=
                              ir::AddressRelation::kDifferent) {
      return nullptr;
    }
  }
  const auto result_signature = ir::TileBufSignature::FromTileType(*result_type);
  for (size_t i = 0; i < call->args_.size(); ++i) {
    if (entry.ForbidOutputAliasArgs().count(i)) {
      continue;
    }
    auto input = ir::AsVarLike(call->args_[i]);
    auto input_type = input ? ir::GetTileTypeWithMemRef(input->GetType()) : nullptr;
    if (!input_type || !ir::TileBufSignature::FromTileType(*input_type).IsFullSlotAlias(result_signature)) {
      continue;
    }
    auto input_memref = ir::GetDefinedMemRef(input_type);
    if (input_memref->size_ == result_memref->size_ &&
        ir::CompareBaseAddress(input_memref, result_memref) == ir::AddressRelation::kSame) {
      return input;
    }
  }
  return nullptr;
}

}  // namespace pypto::codegen
