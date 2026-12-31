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

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_local_software_pipeline_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/buffer_transpose_recipe.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/backend/common/gather_compare_scratch.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/phase.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/ir_property.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/buffer_indexed_analysis.h"
#include "pypto/ir/transforms/utils/buffer_ir_selection.h"
#include "pypto/ir/transforms/utils/buffer_tuple_results.h"
#include "pypto/ir/transforms/utils/buffer_valid_analysis.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/multi_buffer_geometry.h"
#include "pypto/ir/transforms/utils/normalize_stmt_structure.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/transforms/utils/slot_index_qualification.h"
#include "pypto/ir/transforms/utils/tile_slot_schedule.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "pypto/ir/verifier/property_verifier_registry.h"
#include "src/ir/transforms/utils/valid_extent_proofs.h"

namespace pypto {
namespace ir {
namespace {

std::vector<int64_t> StaticExtents(const std::vector<ExprPtr>& extents, const Span& span) {
  std::vector<int64_t> result;
  result.reserve(extents.size());
  for (const auto& extent : extents) {
    auto value = As<ConstInt>(extent);
    CHECK_SPAN(value, span) << "LowerTileToBuffer: this recipe requires static physical and valid extents";
    result.push_back(value->value_);
  }
  return result;
}

// Valid extents of a Vec descriptor. A runtime extent makes both dimensions
// dynamic: the native metadata update always writes both. The lane-1 [0, 0]
// sentinel means "no data on this lane", not a static empty window, so it is a
// runtime value too.
std::vector<int64_t> DescriptorValid(const std::vector<ExprPtr>& valid, const std::vector<int64_t>& shape) {
  std::vector<int64_t> result;
  for (const auto& extent : valid) {
    auto constant = As<ConstInt>(extent);
    if (!constant || constant->value_ == 0) return std::vector<int64_t>(shape.size(), -1);
    result.push_back(constant->value_);
  }
  return result;
}

void CheckDenseVecTile(const TileTypePtr& tile, const TileView& view, const Span& span) {
  CHECK_SPAN(backend::IsDenseVecBufferTile(tile, view), span)
      << "LowerTileToBuffer: this recipe requires dense rank-2 Vec tiles with a supported storage dtype";
}

BufferTypePtr DenseDescriptor(const TileTypePtr& tile, const Span& span) {
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  const bool column = backend::IsColumnVectorBufferTile(tile, view);
  if (!column) CheckDenseVecTile(tile, view, span);
  const auto view_offset = As<ConstInt>(view.start_offset);
  CHECK_SPAN(!view.start_offset || (view_offset && view_offset->value_ == 0), span)
      << "LowerTileToBuffer: nonzero tile view offsets require an explicit Buffer view recipe";
  const auto shape = StaticExtents(tile->shape_, span);
  if (!view.stride.empty()) {
    const auto strides = StaticExtents(view.stride, span);
    const std::vector<int64_t> expected =
        column ? std::vector<int64_t>{1, shape[0]} : std::vector<int64_t>{shape[1], 1};
    CHECK_SPAN(strides == expected, span)
        << "LowerTileToBuffer: strided tiles require an explicit Buffer view recipe";
  }
  const auto valid = DescriptorValid(view.valid_shape.empty() ? tile->shape_ : view.valid_shape, shape);
  CHECK_SPAN(!column || (valid[0] > 0 && valid[1] == 1), span)
      << "LowerTileToBuffer: column vectors require positive static valid extents";
  return std::make_shared<BufferType>(shape, tile->dtype_, MemorySpace::Vec, valid, view.blayout);
}

// A use-site window of another handle. Its row pitch and offset belong to the
// explicit buffer.subview, so the Tile's own stride/offset view is not checked.
// A window never takes a metadata update, so each valid dimension is static or
// dynamic on its own, as the subview's explicit valid clause types it.
BufferTypePtr WindowDescriptor(const TileTypePtr& tile, const Span& span) {
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  CheckDenseVecTile(tile, view, span);
  const auto shape = StaticExtents(tile->shape_, span);
  std::vector<int64_t> valid;
  for (const auto& extent : view.valid_shape.empty() ? tile->shape_ : view.valid_shape) {
    auto constant = As<ConstInt>(extent);
    valid.push_back(constant && constant->value_ != 0 ? constant->value_ : -1);
  }
  return std::make_shared<BufferType>(shape, tile->dtype_, MemorySpace::Vec, valid);
}

bool HasDynamicValid(const BufferTypePtr& type) {
  return std::any_of(type->valid_shape_.begin(), type->valid_shape_.end(), [](int64_t v) { return v < 0; });
}

// A cube-space tile keeps its resolved fractal layout. Its physical extents
// are already whole boxes, so the descriptor is exact without a byte view.
BufferTypePtr MatrixDescriptor(const TileTypePtr& tile, MemorySpace space, const Span& span) {
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  CHECK_SPAN(tile->shape_.size() == 2 && backend::IsMatrixBufferDtype(space, tile->dtype_) &&
                 view.pad == PadValue::null && view.stride.empty(),
             span)
      << "LowerTileToBuffer: " << MemorySpaceToString(space)
      << " recipes require unpadded rank-2 FP16/BF16/FP32/INT8 cube operands or FP32/INT32 accumulators, got "
      << tile->dtype_.ToString() << " rank " << tile->shape_.size();
  const auto view_offset = As<ConstInt>(view.start_offset);
  CHECK_SPAN(!view.start_offset || (view_offset && view_offset->value_ == 0), span)
      << "LowerTileToBuffer: nonzero tile view offsets require an explicit Buffer view recipe";
  const auto shape = StaticExtents(tile->shape_, span);
  const auto valid = StaticExtents(view.valid_shape.empty() ? tile->shape_ : view.valid_shape, span);
  return std::make_shared<BufferType>(shape, tile->dtype_, space, valid, view.blayout, view.slayout,
                                      view.fractal, view.pad, view.compact);
}

BufferTypePtr StorageDescriptor(const TileTypePtr& tile, const Span& span) {
  const auto space = tile->GetMemorySpace();
  if (space && backend::IsMatrixBufferSpace(*space)) return MatrixDescriptor(tile, *space, span);
  return DenseDescriptor(tile, span);
}

/// Planned members retain their descriptors; storage is represented once.
struct StorageMember {
  TileTypePtr tile;  // Null for a write view that no Tile variable names.
  MemRefPtr memory;
  BufferTypePtr descriptor;
  Span span;
  const Call* write_view = nullptr;  // The call writing through that view.
};

struct BufferStorage {
  VarPtr handle;
  std::vector<StorageMember> members;
  std::vector<StmtPtr> definitions;
};

// Scan only marked functions. The phase counters prove that every use of a
// software slot is dominated by both its preload and its drain binding.
class StaticPreloadIndex : public IRVisitor {
 public:
  explicit StaticPreloadIndex(const std::unordered_set<const Var*>& bases) {
    for (const auto* base : bases) families_.try_emplace(base);
  }

  void VisitStmt(const StmtPtr& stmt) override {
    const bool region = As<ControlFlowStmt>(stmt) || As<ScopeStmt>(stmt);
    region_depth_ += region;
    IRVisitor::VisitStmt(stmt);
    region_depth_ -= region;
  }

  void CheckComplete() const {
    for (const auto& [base, family] : families_) {
      CHECK_SPAN(family.preloads == family.used_slots && family.drains == family.used_slots, base->span_)
          << "LowerTileToBuffer: software pipeline allocation requires a marked load and tile.create "
             "for each preloaded slot";
    }
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& assign) override {
    // The left-hand side defines a version. Check its inputs before advancing
    // the family's phase, so an assignment cannot initialize its own source.
    VisitExpr(assign->value_);
    const auto memory = TileMemory(assign->var_);
    auto family_it = families_.find(memory ? memory->base_.get() : nullptr);
    if (family_it == families_.end()) return;
    auto& family = family_it->second;
    const auto index = SlotIndex(memory, assign->span_);
    // The scheduler prefetches slot_count - 1 tiles. Without a steady iteration
    // the last slot stays allocated but has no preload or drain binding.
    family.used_slots = static_cast<int64_t>(memory->slot_count_) - 1;
    const auto call = As<Call>(assign->value_);
    const auto binding = GetSoftwareSlotBinding(call);
    if (binding == SoftwareSlotBinding::None) {
      CHECK_SPAN(index < family.drains && IsSlotAlias(assign, memory), assign->span_)
          << "LowerTileToBuffer: a software pipeline slot can only be forwarded from its drained binding";
      return;
    }
    // The scheduler leaves a pinned, zero-offset template on the call. An
    // already-resolved annotation must instead match the assigned window.
    const auto annotation = TileMemory(call);
    const auto offset = annotation ? As<ConstInt>(annotation->byte_offset_) : nullptr;
    const bool unresolved =
        annotation && annotation->is_pinned_ && annotation->size_ == 0 && offset && offset->value_ == 0;
    CHECK_SPAN(annotation && annotation->base_ == memory->base_ &&
                   annotation->slot_count_ == memory->slot_count_ && annotation->slot_index_ &&
                   memory->slot_index_ && structural_equal(*annotation->slot_index_, *memory->slot_index_) &&
                   (unresolved || structural_equal(annotation, memory)),
               call->span_)
        << "LowerTileToBuffer: software pipeline marker template must match the assigned allocation and slot";
    if (binding == SoftwareSlotBinding::Load) {
      CHECK_SPAN(family.drains == 0 && index == family.preloads, assign->span_)
          << "LowerTileToBuffer: software pipeline loads must preload each slot once in order";
      ++family.preloads;
    } else {
      CHECK_SPAN(family.preloads == family.used_slots && index == family.drains, assign->span_)
          << "LowerTileToBuffer: software pipeline tile.create must name a slot preloaded by the same "
             "allocation in drain order";
      ++family.drains;
    }
  }

  void VisitVarLike_(const VarPtr& var) override {
    const auto memory = TileMemory(var);
    auto family = families_.find(memory ? memory->base_.get() : nullptr);
    if (family == families_.end()) return;
    const auto index = SlotIndex(memory, var->span_);
    CHECK_SPAN(index < family->second.drains, var->span_)
        << "LowerTileToBuffer: software pipeline slot used before its drain binding";
  }

  void VisitExpr_(const IterArgPtr& op) override { VisitVarLike_(op); }
  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    for (const auto& arg : op->iter_args_) VisitExpr(arg->initValue_);
    IRVisitor::VisitLoopStmt_(op);
  }

 private:
  struct Family {
    int64_t used_slots = 0;
    int64_t preloads = 0;
    int64_t drains = 0;
  };

  static MemRefPtr TileMemory(const ExprPtr& value) {
    const auto tile = GetTileTypeWithMemRef(value->GetType());
    return tile ? GetDefinedMemRef(tile) : nullptr;
  }

  int64_t SlotIndex(const MemRefPtr& memory, const Span& span) const {
    CHECK_SPAN(region_depth_ == 0, span)
        << "LowerTileToBuffer: software pipeline slots require straight-line preload and drain";
    CHECK_SPAN(memory->slot_count_ >= kMinRotatingSlots && memory->slot_count_ <= kMaxRotatingSlots, span)
        << "LowerTileToBuffer: software pipeline slot count is outside the native range";
    const auto index = As<ConstInt>(memory->slot_index_.value_or(nullptr));
    CHECK_SPAN(index && GetScalarDtype(index) == DataType::INDEX && index->value_ >= 0 &&
                   static_cast<uint64_t>(index->value_) < memory->slot_count_ - 1,
               span)
        << "LowerTileToBuffer: software pipeline slots require a constant index in the preload range";
    return index->value_;
  }

  static bool IsSlotAlias(const AssignStmtPtr& assign, const MemRefPtr& memory) {
    const auto same_slot = [&](const ExprPtr& expr) {
      const auto tile = GetTileTypeWithMemRef(expr->GetType());
      return tile && structural_equal(GetDefinedMemRef(tile), memory);
    };
    if (AsVarLike(assign->value_)) return same_slot(assign->value_);
    const auto call = As<Call>(assign->value_);
    const auto& registry = OpRegistry::GetInstance();
    if (!call || !registry.IsRegistered(call->op_->name_)) return false;
    const auto& entry = registry.GetEntry(call->op_->name_);
    if (!entry.IsInplaceSafe() || entry.GetCrossCoreRole()) return false;
    for (const auto i : entry.ForbidOutputAliasArgs()) {
      if (i >= call->args_.size()) continue;
      const auto tile = GetTileTypeWithMemRef(call->args_[i]->GetType());
      if (tile && GetDefinedMemRef(tile)->base_ == memory->base_) return false;
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      if (entry.GetArgEffect(i, call->kwargs_) == ArgEffect::Read && !entry.IsWorkspaceArg(i) &&
          same_slot(call->args_[i])) {
        return true;
      }
    }
    return false;
  }

  std::unordered_map<const Var*, Family> families_;
  unsigned region_depth_ = 0;
};

class StorageIndex : public IRVisitor {
 public:
  explicit StorageIndex(MemoryPlanner planner)
      : planner_(planner), addressed_(planner != MemoryPlanner::PtoAS) {}

  void VisitExpr(const ExprPtr& expr) override {
    if (!expr) return;
    // Allocation passes attach planned storage to SSA variables. A producer
    // Call retains its logical deduced type and is not an allocation identity.
    auto variable = AsVarLike(expr);
    if (auto tile = variable ? As<TileType>(variable->GetType()) : nullptr;
        tile && !windows.count(tile.get()) && types_.insert(tile.get()).second) {
      auto memory = GetDefinedMemRef(tile);
      CHECK_SPAN(memory && memory->base_ && !memory->is_pinned_, expr->span_)
          << "LowerTileToBuffer: tile storage must be planned";
      auto offset = As<ConstInt>(memory->byte_offset_);
      CHECK_SPAN(memory->slot_index_ || (offset && offset->value_ >= 0), expr->span_)
          << "LowerTileToBuffer: expected a static nonnegative storage window address";
      roots[memory->base_.get()].members.push_back(
          {tile, memory, StorageDescriptor(tile, expr->span_), expr->span_});
    }
    IRVisitor::VisitExpr(expr);
  }

  // Each member participates in a fixed number of indexed scans, O(N log N).
  // The resulting aliases are ordinary SSA definitions, not an IR side table.
  void Finalize(const FunctionPtr& function) {
    if (has_marked_loop_ || !software_bases_.empty()) {
      TileSlotSchedule schedule;
      schedule.VisitStmt(function->body_);
      CHECK_SPAN(!schedule.HasMarkedLoop() && !schedule.RequiresAddressedSubviews(), function->span_)
          << "LowerTileToBuffer: software pipeline slots require static preload and drain without "
             "a steady loop or co-live loop slots. The function cannot contain if or while statements. "
             "Every for loop must have constant bounds and step";
      CHECK_SPAN(planner_ == MemoryPlanner::PyPTO &&
                     PassContext::CurrentBackend()->GetExtension<backend::AscendLocalSoftwarePipelineSpec>(),
                 function->span_)
          << "LowerTileToBuffer: software pipeline slots require PYPTO placement on A2/A3";
      StaticPreloadIndex preloads(software_bases_);
      preloads.VisitStmt(function->body_);
      preloads.CheckComplete();
    }
    for (auto& [base, storage] : roots) FinalizeRoot(base, storage);
  }

  std::unordered_map<const Var*, BufferStorage> roots;
  std::unordered_map<const TileType*, VarPtr> handles;
  struct SlotSelection {
    VarPtr group;
    ExprPtr index;
    bool preloaded = false;
  };
  std::unordered_map<const TileType*, SlotSelection> slots;
  std::unordered_map<const Call*, VarPtr> write_views;
  // Tiles that are use-site windows of another handle (slices, relabels and
  // aliases). Their storage is the source's; lowering defines them in place.
  std::unordered_set<const TileType*> windows;

 protected:
  void VisitStmt_(const AssignStmtPtr& assign) override {
    const auto call = As<Call>(assign->value_);
    if (call && call->HasAttr(kSoftwarePipelineSlotsAttr)) {
      const auto binding = GetSoftwareSlotBinding(call);
      const auto tile = GetTileTypeWithMemRef(assign->var_->GetType());
      const auto memory = tile ? GetDefinedMemRef(tile) : nullptr;
      if (binding != SoftwareSlotBinding::None) {
        CHECK_SPAN(binding != SoftwareSlotBinding::Invalid && memory && memory->base_ &&
                       memory->slot_count_ > 1 && memory->slot_index_.value_or(nullptr),
                   assign->span_)
            << "LowerTileToBuffer: software pipeline markers must bind a slot through tile.load or "
               "tile.create";
        software_bases_.insert(memory->base_.get());
      }
    }
    if (IsOp(call, "tile.alloc")) {
      INTERNAL_CHECK_SPAN(declarations_.emplace(assign->var_.get(), call).second, assign->span_)
          << "Internal error: duplicate planned allocation definition";
    }
    if (IsOp(call, "tile.matmul_acc")) {
      IndexProductView(call, assign->var_);
    }
    if (IsWindowDefinition(assign->value_)) {
      if (auto tile = As<TileType>(assign->var_->GetType())) windows.insert(tile.get());
    }
    if (IsOp(call, "tile.slice") || IsOp(call, "tile.assemble")) {
      const auto& source = IsOp(call, "tile.slice") ? call->args_[0] : ExprPtr(assign->var_);
      if (auto tile = As<TileType>(source->GetType())) window_sources_.insert(tile.get());
    }
    if (IsOp(call, "tile.gather_compare")) {
      if (const auto scratch = As<TileType>(call->args_[2]->GetType())) {
        gather_workspaces_.insert(scratch.get());
      }
    }
    IRVisitor::VisitStmt_(assign);
  }

  void VisitStmt_(const EvalStmtPtr& stmt) override {
    const auto call = As<Call>(stmt->expr_);
    CHECK_SPAN(GetSoftwareSlotBinding(call) == SoftwareSlotBinding::None, stmt->span_)
        << "LowerTileToBuffer: software pipeline markers must bind a slot through tile.load or tile.create";
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    has_marked_loop_ |= loop->HasAttr(kSoftwarePipelineSlotsAttr);
    IRVisitor::VisitStmt_(loop);
  }

  // A slice is a window at its (possibly runtime) offset; its relabels and
  // aliases remain windows. Allocation-backed definitions stay storage members.
  bool IsWindowDefinition(const ExprPtr& value) const {
    auto source = AsVarLike(value);
    if (auto call = As<Call>(value)) {
      if (IsOp(call, "tile.slice") || op_predicates::IsTPop(call)) {
        return true;
      }
      if (!IsOp(call, "tile.reshape") && !IsOp(call, "tile.reinterpret_view") &&
          !IsOp(call, "tile.set_validshape")) {
        return false;
      }
      source = call->args_.empty() ? nullptr : AsVarLike(call->args_[0]);
    }
    auto tile = source ? As<TileType>(source->GetType()) : nullptr;
    return tile && windows.count(tile.get());
  }

  // tile.matmul_acc may accumulate into a wider valid rectangle than its
  // product. Both native forms write only the product rectangle, and PTOAS
  // requires a static pto.tmatmul[.acc] destination to equal it, so such an
  // accumulator gets a same-storage view with the product's valid extents,
  // matching the legacy emitter's native write.
  void IndexProductView(const CallPtr& call, const VarPtr& result) {
    const auto accumulator = As<TileType>(result->GetType());
    const auto lhs = As<TileType>(call->args_[1]->GetType());
    const auto rhs = As<TileType>(call->args_[2]->GetType());
    INTERNAL_CHECK_SPAN(accumulator && lhs && rhs, call->span_)
        << "Internal error: tile.matmul_acc requires Tile accumulator and operands";
    const auto descriptor = StorageDescriptor(accumulator, call->span_);
    const std::vector<int64_t> product{StorageDescriptor(lhs, call->span_)->valid_shape_[0],
                                       StorageDescriptor(rhs, call->span_)->valid_shape_[1]};
    if (product == descriptor->valid_shape_) return;
    auto view = std::make_shared<BufferType>(
        descriptor->shape_, descriptor->dtype_, descriptor->memory_space_, product, descriptor->blayout_,
        descriptor->slayout_, descriptor->fractal_, descriptor->pad_, descriptor->compact_);
    auto memory = GetDefinedMemRef(accumulator);
    INTERNAL_CHECK_SPAN(memory && memory->base_, call->span_)
        << "Internal error: tile.matmul_acc accumulator storage must be planned";
    roots[memory->base_.get()].members.push_back({nullptr, memory, view, call->span_, call.get()});
  }

  // Initializers are visited once at their lexical binding. Body references
  // must not expand the initializer chains of enclosing loops.
  void VisitExpr_(const IterArgPtr& argument) override { VisitVarLike_(argument); }
  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    for (const auto& argument : loop->iter_args_) VisitExpr(argument->initValue_);
    IRVisitor::VisitLoopStmt_(loop);
  }

 private:
  using ViewKey = std::tuple<uint64_t, std::string, std::vector<int64_t>, std::vector<int64_t>>;

  static VarPtr Define(BufferStorage& storage, const std::string& suffix, const std::string& op,
                       const std::vector<ExprPtr>& args, const BufferTypePtr& descriptor, const Span& span) {
    auto handle = std::make_shared<Var>(storage.handle->name_hint_ + suffix, descriptor, span);
    auto call = OpRegistry::GetInstance().CreateInternal(op, args, {}, descriptor, span);
    storage.definitions.push_back(std::make_shared<AssignStmt>(handle, call, span));
    return handle;
  }

  void FinalizeRoot(const Var* base, BufferStorage& storage) {
    auto declaration = declarations_.find(base);
    CHECK_SPAN(declaration != declarations_.end(), base->span_)
        << "LowerTileToBuffer: storage root requires a planned tile.alloc capacity";
    const auto& call = declaration->second;
    const auto& span =
        call->span_.is_valid() && !call->span_.filename_.empty() ? call->span_ : storage.members.front().span;
    INTERNAL_CHECK_SPAN(call->args_.size() == 2, span) << "Internal error: malformed planned tile.alloc";
    auto size = As<ConstInt>(call->args_[1]);
    auto space = As<ConstInt>(call->args_[0]);
    std::optional<MemorySpace> memory_space;
    for (const auto candidate :
         {MemorySpace::Vec, MemorySpace::Mat, MemorySpace::Left, MemorySpace::Right, MemorySpace::Acc}) {
      if (space && space->value_ == static_cast<int64_t>(candidate)) memory_space = candidate;
    }
    CHECK_SPAN(size && size->value_ > 0 && memory_space, span)
        << "LowerTileToBuffer: storage root requires a static positive Vec, Mat, Left, Right or Acc "
           "allocation capacity";
    for (const auto& member : storage.members) {
      INTERNAL_CHECK_SPAN(member.descriptor->memory_space_ == *memory_space, member.span)
          << "Internal error: a planned tile's memory space differs from its allocation";
    }
    const auto capacity = static_cast<uint64_t>(size->value_);
    if (std::any_of(storage.members.begin(), storage.members.end(), [](const auto& member) {
          return member.memory->slot_count_ > 1 || member.memory->slot_index_.has_value();
        })) {
      FinalizeSlots(base, storage, capacity, span);
      return;
    }
    // Address placement rebases each member. Only a full-capacity member can
    // establish the origin; guessing the minimum interior address loses bytes.
    std::optional<int64_t> origin = addressed_ ? std::nullopt : std::optional<int64_t>(0);
    for (const auto& member : storage.members) {
      if (member.memory->size_ != capacity) continue;
      const auto address = As<ConstInt>(member.memory->byte_offset_)->value_;
      CHECK_SPAN(!origin || *origin == address, span)
          << "LowerTileToBuffer: full-capacity storage members disagree on the allocation origin";
      origin = address;
    }
    const bool has_column =
        std::any_of(storage.members.begin(), storage.members.end(),
                    [](const auto& member) { return backend::IsColumnVectorBuffer(member.descriptor); });
    const auto gather_workspace =
        std::find_if(storage.members.begin(), storage.members.end(),
                     [&](const auto& member) { return gather_workspaces_.count(member.tile.get()) != 0; });
    // Aliases and reuse can give scratch different descriptors over one allocation.
    // The native mask prefix must view the workspace directly, never a reshape.
    if (backend::IsMatrixBufferSpace(*memory_space) || has_column ||
        gather_workspace != storage.members.end()) {
      // Addressless typed storage allocates its first member and reshapes other
      // interpretations. A backing tile may precede its workspace reshape, so
      // explicitly choose the workspace as the native subview's allocation root.
      const size_t root_index = !addressed_ && gather_workspace != storage.members.end()
                                    ? static_cast<size_t>(gather_workspace - storage.members.begin())
                                    : 0;
      FinalizeTypedRoot(base, storage, capacity, origin, span, root_index);
      return;
    }
    CHECK_SPAN(origin, span) << "LowerTileToBuffer: addressed storage needs a full-capacity MemRef anchor; "
                                "interior windows alone do not determine the planned allocation origin";

    // Valid extents are handle metadata. Members naming one window that
    // disagree only in valid extents, one of them runtime, share one dynamic
    // handle whose metadata each definition updates.
    std::set<std::tuple<int64_t, std::string, std::vector<int64_t>>> dynamic_windows;
    for (const auto& member : storage.members) {
      if (HasDynamicValid(member.descriptor)) {
        dynamic_windows.emplace(As<ConstInt>(member.memory->byte_offset_)->value_,
                                member.descriptor->dtype_.ToString(), member.descriptor->shape_);
      }
    }
    for (auto& member : storage.members) {
      const auto& d = member.descriptor;
      if (!HasDynamicValid(d) && dynamic_windows.count({As<ConstInt>(member.memory->byte_offset_)->value_,
                                                        d->dtype_.ToString(), d->shape_})) {
        member.descriptor = std::make_shared<BufferType>(d->shape_, d->dtype_, d->memory_space_,
                                                         std::vector<int64_t>(d->shape_.size(), -1));
      }
    }
    std::map<ViewKey, BufferTypePtr> descriptors;
    std::vector<ViewKey> member_keys;
    for (const auto& member : storage.members) {
      const auto address = As<ConstInt>(member.memory->byte_offset_)->value_;
      const auto bytes = backend::DenseBufferBytes(member.descriptor);
      CHECK_SPAN(address >= *origin && bytes, span)
          << "LowerTileToBuffer: dense storage window must begin within its allocation";
      const auto offset = static_cast<uint64_t>(address - *origin);
      CHECK_SPAN(offset <= capacity && *bytes <= capacity - offset, span)
          << "LowerTileToBuffer: descriptor window exceeds the planned allocation capacity";
      ViewKey key{offset, member.descriptor->dtype_.ToString(), member.descriptor->shape_,
                  member.descriptor->valid_shape_};
      descriptors.emplace(key, member.descriptor);
      member_keys.push_back(std::move(key));
    }
    std::set<ViewKey> source_keys;
    for (size_t i = 0; i < storage.members.size(); ++i) {
      if (window_sources_.count(storage.members[i].tile.get())) source_keys.insert(member_keys[i]);
    }
    const auto& first = *descriptors.begin();
    const auto preferred = source_keys.empty() ? first.second : descriptors.at(*source_keys.begin());
    const bool direct = descriptors.size() == 1 && std::get<0>(first.first) == 0 &&
                        backend::DenseBufferBytes(first.second) == capacity;
    // Static valid extents belong to descriptors, not storage. Keep one typed
    // allocation when its full-capacity members need a native window parent.
    // Other interpretations reshape that root, without making the parent of
    // a subview itself a byte-root relabel (unsupported by PTOAS).
    const bool typed_root =
        !direct && std::all_of(descriptors.begin(), descriptors.end(), [&](const auto& entry) {
          return std::get<0>(entry.first) == 0 &&
                 (!source_keys.empty() || (entry.second->dtype_ == first.second->dtype_ &&
                                           entry.second->shape_ == first.second->shape_)) &&
                 backend::DenseBufferBytes(entry.second) == capacity && !HasDynamicValid(entry.second);
        });
    CHECK_SPAN(direct || capacity % 32 == 0, span)
        << "LowerTileToBuffer: byte storage views require allocation capacity aligned to 32 bytes";
    for (const auto& [key, descriptor] : descriptors) {
      CHECK_SPAN(direct || !HasDynamicValid(descriptor), span)
          << "LowerTileToBuffer: a tile with runtime valid extents needs its own allocation; it cannot share "
             "a byte-view storage root";
    }
    auto root_type =
        direct ? first.second
        : typed_root
            ? std::make_shared<BufferType>(preferred->shape_, preferred->dtype_, MemorySpace::Vec)
            : std::make_shared<BufferType>(std::vector<int64_t>{static_cast<int64_t>(capacity / 32), 32},
                                           DataType::UINT8, MemorySpace::Vec);
    storage.handle = std::make_shared<Var>(base->name_hint_ + "_buffer", root_type, span);
    // A runtime valid dimension starts as its physical extent; each defining
    // operation then states the valid extents it produces.
    std::vector<ExprPtr> initial_valid;
    for (size_t axis = 0; axis < root_type->valid_shape_.size(); ++axis) {
      if (root_type->valid_shape_[axis] < 0) {
        initial_valid.push_back(std::make_shared<ConstInt>(root_type->shape_[axis], DataType::INDEX, span));
      }
    }
    std::vector<ExprPtr> args{std::make_shared<MakeTuple>(initial_valid, span)};
    if (addressed_) args.push_back(std::make_shared<ConstInt>(*origin, DataType::INDEX, span));
    auto allocation = OpRegistry::GetInstance().CreateInternal("buffer.alloc", args, {}, root_type, span);
    storage.definitions.push_back(std::make_shared<AssignStmt>(storage.handle, allocation, span));

    std::map<ViewKey, VarPtr> views;
    std::map<std::pair<uint64_t, uint64_t>, VarPtr> byte_windows;
    for (const auto& [key, descriptor] : descriptors) {
      if (direct) {
        views.emplace(key, storage.handle);
        continue;
      }
      if (typed_root && descriptor->shape_ == root_type->shape_ && descriptor->dtype_ == root_type->dtype_) {
        if (descriptor->valid_shape_ == root_type->valid_shape_) {
          views.emplace(key, storage.handle);
        } else {
          std::vector<ExprPtr> zeros(2, std::make_shared<ConstInt>(0, DataType::INDEX, span));
          std::vector<ExprPtr> valid;
          for (const auto extent : descriptor->valid_shape_) {
            valid.push_back(std::make_shared<ConstInt>(extent, DataType::INDEX, span));
          }
          views.emplace(key, Define(storage, "_valid", "buffer.subview",
                                    {storage.handle, std::make_shared<MakeTuple>(zeros, span),
                                     std::make_shared<MakeTuple>(valid, span)},
                                    descriptor, span));
        }
        continue;
      }
      if (typed_root && !source_keys.count(key)) {
        views.emplace(key, Define(storage, "_view", "buffer.reshape", {storage.handle}, descriptor, span));
        continue;
      }
      if (source_keys.count(key)) {
        // An addressed allocation at the window's planned address aliases the
        // same bytes the byte view would; addressless storage has no address.
        CHECK_SPAN(addressed_, span)
            << "LowerTileToBuffer: a tile sliced or assembled into cannot share an addressless storage root";
        std::vector<ExprPtr> args{std::make_shared<MakeTuple>(std::vector<ExprPtr>{}, span),
                                  std::make_shared<ConstInt>(*origin + static_cast<int64_t>(std::get<0>(key)),
                                                             DataType::INDEX, span)};
        CHECK_SPAN(!HasDynamicValid(descriptor), span) << "LowerTileToBuffer: a tile with runtime valid "
                                                          "extents needs its own allocation; it cannot share "
                                                          "a byte-view storage root";
        auto handle = std::make_shared<Var>(base->name_hint_ + "_window_source", descriptor, span);
        storage.definitions.push_back(std::make_shared<AssignStmt>(
            handle, OpRegistry::GetInstance().CreateInternal("buffer.alloc", args, {}, descriptor, span),
            span));
        views.emplace(key, handle);
        continue;
      }
      const auto offset = std::get<0>(key);
      const auto dense_bytes = backend::DenseBufferBytes(descriptor);
      INTERNAL_CHECK_SPAN(dense_bytes.has_value(), span)
          << "Internal error: storage view descriptor must have a dense byte extent";
      const auto bytes = *dense_bytes;
      CHECK_SPAN(offset % 32 == 0 && bytes % 32 == 0, span)
          << "LowerTileToBuffer: static byte views require offsets and windows aligned to 32 bytes";
      auto window = storage.handle;
      if (offset != 0 || bytes != capacity) {
        auto [entry, inserted] = byte_windows.emplace(std::make_pair(offset, bytes), nullptr);
        if (inserted) {
          auto type = std::make_shared<BufferType>(std::vector<int64_t>{static_cast<int64_t>(bytes / 32), 32},
                                                   DataType::UINT8, MemorySpace::Vec);
          std::vector<ExprPtr> indices{
              std::make_shared<ConstInt>(static_cast<int64_t>(offset / 32), DataType::INDEX, span),
              std::make_shared<ConstInt>(0, DataType::INDEX, span)};
          entry->second = Define(storage, "_bytes", "buffer.subview",
                                 {window, std::make_shared<MakeTuple>(indices, span)}, type, span);
        }
        window = entry->second;
      }
      views.emplace(key, Define(storage, "_view", "buffer.reshape", {window}, descriptor, span));
    }
    for (size_t i = 0; i < storage.members.size(); ++i) {
      INTERNAL_CHECK_SPAN(storage.members[i].tile, storage.members[i].span)
          << "Internal error: only matrix storage carries untyped write views";
      handles.emplace(storage.members[i].tile.get(), views.at(member_keys[i]));
    }
  }

  // Keep the allocation and its selectors explicit. A containing reservation
  // alone does not prove slot stride: compare each member's resolved address
  // against exactly base + index * physical-slot-bytes.
  void FinalizeSlots(const Var* base, BufferStorage& storage, uint64_t capacity, const Span& span) {
    const auto& first = storage.members.front();
    const auto descriptor = first.descriptor;
    const auto bytes = backend::PhysicalBufferBytes(descriptor);
    const auto geometry = GetTileSlotGeometry(first.tile, first.memory);
    const auto count = geometry.count;
    CHECK_SPAN(bytes && count > 0 && count <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
                   *bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / count &&
                   *bytes * count == capacity,
               span)
        << "LowerTileToBuffer: uniform slots must exactly fill their planned allocation";
    CHECK_SPAN(!HasDynamicValid(descriptor), span)
        << "LowerTileToBuffer: slot metadata must have static valid extents";
    const auto& origin = geometry.origin;
    CHECK_SPAN(origin && (addressed_ || *origin == 0), first.span)
        << "LowerTileToBuffer: slot offset must equal allocation base plus index times slot stride";
    const int64_t base_address = *origin;
    const bool preloaded = software_bases_.count(base) != 0;
    if (preloaded) {
      CHECK_SPAN(descriptor->memory_space_ == MemorySpace::Vec && geometry.valid_extents &&
                     capacity <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - base_address),
                 span)
          << "LowerTileToBuffer: software pipeline slots need a fixed Vec allocation with static extents";
      CHECK_SPAN(declarations_.at(base)->GetKwarg<bool>("pinned", false), span)
          << "LowerTileToBuffer: software pipeline slots require a pinned allocation";
    }
    auto multi = std::make_shared<MultiBufferType>(descriptor, static_cast<int64_t>(count));
    storage.handle = std::make_shared<Var>(base->name_hint_ + "_slots", multi, span);
    for (const auto& member : storage.members) {
      const auto index = member.memory->slot_index_.value_or(nullptr);
      const auto member_geometry = GetTileSlotGeometry(member.tile, member.memory);
      CHECK_SPAN(member.tile && index && member_geometry.count == count && member_geometry.stride == *bytes &&
                     structural_equal(member.descriptor, descriptor) &&
                     !window_sources_.count(member.tile.get()) &&
                     !gather_workspaces_.count(member.tile.get()),
                 member.span)
          << "LowerTileToBuffer: slots require identical whole-slot descriptors without partial write views "
             "or gather workspaces";
      CHECK_SPAN(member_geometry.origin == origin, member.span)
          << "LowerTileToBuffer: slot offset must equal allocation base plus index times slot stride";
      slots.emplace(member.tile.get(), SlotSelection{storage.handle, index, preloaded});
    }
    const auto* context = PassContext::Current();
    const auto* target = context ? context->GetBackend() : backend::GetBackend();
    const auto alignment = target->GetMemAlignment(descriptor->memory_space_);
    CHECK_SPAN(count == 1 || (alignment > 0 && *bytes % alignment == 0 &&
                              static_cast<uint64_t>(base_address) % alignment == 0),
               span)
        << "LowerTileToBuffer: uniform slots require native-aligned stride and allocation base";
    std::vector<ExprPtr> args{std::make_shared<MakeTuple>(std::vector<ExprPtr>{}, span)};
    if (addressed_) args.push_back(std::make_shared<ConstInt>(base_address, DataType::INDEX, span));
    storage.definitions.push_back(std::make_shared<AssignStmt>(
        storage.handle, OpRegistry::GetInstance().CreateInternal("buffer.alloc_multi", args, {}, multi, span),
        span));
  }

  // Every descriptor field except the root's shared memory space.
  using TypedKey = std::tuple<uint64_t, std::string, std::vector<int64_t>, std::vector<int64_t>, int, int,
                              uint64_t, int, int>;

  static TypedKey MakeTypedKey(uint64_t address, const BufferTypePtr& type) {
    return {address,
            type->dtype_.ToString(),
            type->shape_,
            type->valid_shape_,
            static_cast<int>(type->blayout_),
            static_cast<int>(type->slayout_),
            type->fractal_,
            static_cast<int>(type->pad_),
            static_cast<int>(type->compact_)};
  }

  // Fractal descriptors and reduction column vectors have no row-major
  // byte-view form. Addressed planners already
  // placed every window, so each distinct window is its own allocation at its
  // final effective address; windows sharing an address alias exactly as the
  // planner decided. Without addresses, one allocation can carry only one
  // window, relabelled in place by same-size reshapes (NZ <-> ZN).
  void FinalizeTypedRoot(const Var* base, BufferStorage& storage, uint64_t capacity,
                         std::optional<int64_t> origin, const Span& span, size_t root_index) {
    std::map<TypedKey, VarPtr> handles_by_window;
    std::vector<std::pair<TypedKey, BufferTypePtr>> member_keys;
    for (const auto& member : storage.members) {
      const auto address = As<ConstInt>(member.memory->byte_offset_)->value_;
      const auto bytes = backend::PhysicalBufferBytes(member.descriptor);
      INTERNAL_CHECK_SPAN(bytes.has_value(), member.span)
          << "Internal error: matrix storage descriptor must have a physical byte extent";
      CHECK_SPAN(*bytes <= capacity, member.span)
          << "LowerTileToBuffer: descriptor window exceeds the planned allocation capacity";
      if (origin) {
        CHECK_SPAN(address >= *origin && static_cast<uint64_t>(address - *origin) <= capacity - *bytes,
                   member.span)
            << "LowerTileToBuffer: descriptor window exceeds the planned allocation capacity";
      }
      member_keys.emplace_back(MakeTypedKey(static_cast<uint64_t>(address), member.descriptor),
                               member.descriptor);
    }
    VarPtr root;
    uint64_t root_offset = 0;
    // Start with the selected allocation descriptor without moving storage members.
    for (size_t step = 0; step < storage.members.size(); ++step) {
      const size_t i = (root_index + step) % storage.members.size();
      const auto& [key, descriptor] = member_keys[i];
      auto [entry, inserted] = handles_by_window.emplace(key, nullptr);
      if (inserted) {
        CHECK_SPAN(!HasDynamicValid(descriptor), storage.members[i].span)
            << "LowerTileToBuffer: typed storage windows require static valid extents";
        if (addressed_ || !root) {
          std::vector<ExprPtr> args{std::make_shared<MakeTuple>(std::vector<ExprPtr>{}, span)};
          if (addressed_) {
            args.push_back(
                std::make_shared<ConstInt>(static_cast<int64_t>(std::get<0>(key)), DataType::INDEX, span));
          }
          auto handle = std::make_shared<Var>(base->name_hint_ + "_buffer", descriptor, span);
          auto allocation =
              OpRegistry::GetInstance().CreateInternal("buffer.alloc", args, {}, descriptor, span);
          storage.definitions.push_back(std::make_shared<AssignStmt>(handle, allocation, span));
          entry->second = handle;
          if (!root) {
            root = handle;
            root_offset = std::get<0>(key);
            storage.handle = root;
          }
        } else {
          CHECK_SPAN(std::get<0>(key) == root_offset &&
                         backend::PhysicalBufferBytes(descriptor) ==
                             backend::PhysicalBufferBytes(As<BufferType>(root->GetType())),
                     storage.members[i].span)
              << "LowerTileToBuffer: an addressless " << MemorySpaceToString(descriptor->memory_space_)
              << " allocation can hold only one window; distinct windows require separate allocations";
          entry->second = Define(storage, "_view", "buffer.reshape", {root}, descriptor, span);
        }
      }
      if (storage.members[i].tile) {
        handles.emplace(storage.members[i].tile.get(), entry->second);
      } else {
        write_views.emplace(storage.members[i].write_view, entry->second);
      }
    }
  }

  MemoryPlanner planner_;
  bool addressed_;
  bool has_marked_loop_ = false;
  std::unordered_set<const Var*> software_bases_;
  // Tiles that windows are cut from. PTOAS cannot legalize a subview of a
  // byte-root relabel, so in addressed storage they get their own allocation.
  std::unordered_set<const TileType*> window_sources_;
  std::unordered_set<const TileType*> gather_workspaces_;
  std::unordered_set<const TileType*> types_;
  std::unordered_map<const Var*, CallPtr> declarations_;
};

// Addressless accumulator declarations must retain the lexical lifetime of
// their producers. Hoisting every descriptor to the byte-root declaration can
// make PTOAS reserve several full-L0C accumulators across a loop backedge even
// though each is drained before the next MAD. Only sink a root when *all* its
// references belong to one region; carries and cross-region aliases stay at
// their original dominating declaration. This indexed traversal is O(N).
class LocalAccumulatorIndex : public IRVisitor {
 public:
  explicit LocalAccumulatorIndex(const StmtPtr& body) : region_(body.get()) {}

  const Stmt* DefinitionSite(const Var* root) const {
    auto found = uses_.find(root);
    return found != uses_.end() && found->second.region ? found->second.first : nullptr;
  }

  void VisitStmt(const StmtPtr& stmt) override {
    const auto* outer_region = region_;
    const auto* outer_statement = statement_;
    if (regions_.count(stmt.get())) region_ = stmt.get();
    statement_ = stmt.get();
    IRVisitor::VisitStmt(stmt);
    statement_ = outer_statement;
    region_ = outer_region;
  }

 protected:
  void VisitVarLike_(const VarPtr& var) override {
    auto tile = As<TileType>(var->GetType());
    if (!tile || tile->GetMemorySpace() != MemorySpace::Acc) return;
    auto memory = GetDefinedMemRef(tile);
    // The ring spans iterations even when all of its selections are inside the loop.
    if (!memory || !memory->base_ || memory->slot_count_ > 1 || memory->slot_index_) return;
    auto [entry, inserted] = uses_.try_emplace(memory->base_.get(), Use{region_, statement_});
    if (!inserted && entry->second.region != region_) entry->second.region = nullptr;
  }

  void VisitExpr_(const IterArgPtr& argument) override { VisitVarLike_(argument); }
  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    regions_.insert(loop->body_->stmts_.get());
    for (const auto& argument : loop->iter_args_) VisitExpr(argument->initValue_);
    IRVisitor::VisitLoopStmt_(loop);
  }
  void VisitStmt_(const IfStmtPtr& branch) override {
    regions_.insert(branch->then_body_->stmts_.get());
    if (branch->HasElse()) regions_.insert(branch->else_body_->stmts_.get());
    IRVisitor::VisitStmt_(branch);
  }

 private:
  struct Use {
    const Stmt* region;
    const Stmt* first;
  };
  const Stmt* region_;
  const Stmt* statement_ = nullptr;
  std::unordered_set<const Stmt*> regions_;
  std::unordered_map<const Var*, Use> uses_;
};

class TileToBufferMutator : public IRMutator {
 public:
  TileToBufferMutator(const StorageIndex& storage, bool guarded_valid,
                      const LocalAccumulatorIndex* local_accumulators, const StmtPtr& body,
                      const std::unordered_set<const Call*>& proven_non_empty)
      : storage_(storage),
        guarded_valid_(guarded_valid),
        local_accumulators_(local_accumulators),
        indexed_(body),
        tuples_(body),
        proven_non_empty_(proven_non_empty) {
    for (const auto& root : memref_collectors::CollectLiveAllocRoots(body)) {
      if (root.used_by_pipe && root.call) pipe_alloc_calls_.insert(root.call);
    }
  }

  StmtPtr VisitStmt(const StmtPtr& stmt) override {
    auto previous_slots = std::move(slot_handles_);
    auto previous_definitions = std::move(slot_definitions_);
    slot_handles_.clear();
    slot_definitions_.clear();
    auto lowered = IRMutator::VisitStmt(stmt);
    if (!slot_definitions_.empty()) {
      slot_definitions_.push_back(lowered);
      lowered = std::make_shared<SeqStmts>(std::move(slot_definitions_), stmt->span_);
    }
    slot_handles_ = std::move(previous_slots);
    slot_definitions_ = std::move(previous_definitions);
    auto prefix = local_definitions_.find(stmt.get());
    if (prefix == local_definitions_.end()) return lowered;
    auto definitions = std::move(prefix->second);
    local_definitions_.erase(prefix);
    definitions.push_back(lowered);
    return std::make_shared<SeqStmts>(std::move(definitions), stmt->span_);
  }

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& sequence) override {
    // The base mutator dispatches children directly, bypassing VisitStmt's
    // insertion hook. Route each child through it before flattening prefixes.
    std::vector<StmtPtr> statements;
    statements.reserve(sequence->stmts_.size());
    for (const auto& statement : sequence->stmts_) statements.push_back(VisitStmt(statement));
    return SeqStmts::Flatten(std::move(statements), sequence->span_);
  }

  ExprPtr VisitExpr_(const VarPtr& var) override {
    if (As<TileType>(var->GetType())) return Handle(var);
    if (auto peer_addr = peer_addr_vars_.find(var.get()); peer_addr != peer_addr_vars_.end()) {
      return peer_addr->second;
    }
    auto alias = tensor_aliases_.find(var.get());
    return alias == tensor_aliases_.end() ? IRMutator::VisitExpr_(var) : alias->second;
  }

  ExprPtr VisitExpr_(const IterArgPtr& var) override {
    if (As<TileType>(var->GetType())) return Handle(var);
    if (auto alias = tensor_aliases_.find(var.get()); alias != tensor_aliases_.end()) {
      return alias->second;
    }
    auto found = var_remap_.find(var.get());
    INTERNAL_CHECK_SPAN(found != var_remap_.end(), var->span_)
        << "Internal error: Buffer conversion encountered an unbound scalar carry";
    return found->second;
  }

  ExprPtr VisitExpr_(const CallPtr& call) override {
    INTERNAL_CHECK_SPAN(call->op_, call->span_) << "Internal error: device call has no operator";
    CHECK_SPAN(false, call->span_) << "LowerTileToBuffer: no scalar or nested-call recipe for '"
                                   << call->op_->name_ << "'";
    return call;
  }

  ExprPtr VisitExpr_(const SubmitPtr& submit) override {
    CHECK_SPAN(false, submit->span_) << "LowerTileToBuffer: a device function cannot submit tasks";
    return submit;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& assign) override {
    // Destinations are emitted at the producer; projections are only logical
    // names for those same planned storage windows.
    if (tuples_.IsProjection(assign)) return Empty(assign->span_);
    if (auto call = As<Call>(assign->value_)) {
      return LowerDefinition(call, assign->var_);
    }
    if (As<TileType>(assign->var_->GetType())) {
      auto source = AsVarLike(assign->value_);
      if (source) {
        if (auto borrow = peer_borrows_.find(source.get()); borrow != peer_borrows_.end()) {
          peer_borrows_.emplace(assign->var_.get(), borrow->second);
          return Empty(assign->span_);
        }
        const auto recipe = window_recipes_.find(source.get());
        if (recipe != window_recipes_.end()) {
          window_recipes_[assign->var_.get()] = recipe->second;
        }
        const auto deferred = deferred_windows_.find(source.get());
        if (deferred != deferred_windows_.end()) {
          deferred_windows_[assign->var_.get()] = deferred->second;
          return Empty(assign->span_);
        }
        const auto window = window_handles_.find(source.get());
        if (window != window_handles_.end()) {
          window_handles_[assign->var_.get()] = window->second;
          return Empty(assign->span_);
        }
      }
      INTERNAL_CHECK_SPAN(source && Handle(source) == Handle(assign->var_), assign->span_)
          << "Internal error: Tile storage legalization left an implicit alias transfer";
      return Empty(assign->span_);
    }
    if (As<TensorType>(assign->var_->GetType())) {
      auto source = AsVarLike(VisitExpr(assign->value_));
      CHECK_SPAN(source, assign->span_)
          << "LowerTileToBuffer: GM assignments require a normalized tensor parameter alias";
      tensor_aliases_[assign->var_.get()] = source;
      return Empty(assign->span_);
    }
    return IRMutator::VisitStmt_(assign);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& eval) override {
    if (auto call = As<Call>(eval->expr_)) return LowerDefinition(call, nullptr);
    return IRMutator::VisitStmt_(eval);
  }

  StmtPtr VisitStmt_(const IfStmtPtr& branch) override {
    // Distributed GM windows need a separate region-result and device ABI recipe.
    for (const auto& result : branch->return_vars_) {
      CHECK_SPAN(!As<DistributedTensorType>(result->GetType()), result->span_)
          << "LowerTileToBuffer: distributed tensor branch results require a separate conversion recipe";
    }
    auto condition = VisitExpr(branch->condition_);
    YieldContext then_context(branch->return_vars_);
    auto then_body = LowerRegion(branch->then_body_, then_context);
    YieldContext else_context(branch->return_vars_);
    auto else_body = branch->else_body_;
    if (branch->HasElse()) else_body = LowerRegion(branch->else_body_, else_context);
    std::vector<VarPtr> results;
    for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
      const auto& result = branch->return_vars_[i];
      if (As<TileType>(result->GetType())) continue;
      if (As<TensorType>(result->GetType())) {
        CHECK_SPAN(
            then_context.tensor_values[i] && then_context.tensor_values[i] == else_context.tensor_values[i],
            branch->span_)
            << "LowerTileToBuffer: GM branch results must alias the same parameter in both arms";
        tensor_aliases_[result.get()] = then_context.tensor_values[i];
      } else {
        results.push_back(result);
      }
    }
    return std::make_shared<IfStmt>(condition, then_body, else_body, results, branch->span_,
                                    branch->leading_comments_);
  }

  ControlFlowBodyPtr VisitControlFlowBody(const ControlFlowBodyPtr& yield) override {
    if (!yield_context_) return IRMutator::VisitControlFlowBody(yield);
    auto stmts = EnsureFlatSeqStmts(VisitStmt(yield->stmts_), yield->stmts_);
    INTERNAL_CHECK_SPAN(yield->yield_values_.size() == yield_context_->results.size(), yield->span_)
        << "Internal error: device region yield/result arity mismatch";
    std::vector<ExprPtr> values;
    for (size_t i = 0; i < yield->yield_values_.size(); ++i) {
      const auto& result = yield_context_->results[i];
      const auto& value = yield->yield_values_[i];
      if (As<TileType>(result->GetType())) {
        INTERNAL_CHECK_SPAN(Handle(value) == Handle(result), yield->span_)
            << "Internal error: Tile storage legalization left an implicit region transfer";
      } else if (As<TensorType>(result->GetType())) {
        yield_context_->tensor_values[i] = VisitExpr(value);
      } else {
        values.push_back(VisitExpr(value));
      }
    }
    return std::make_shared<ControlFlowBody>(stmts, std::move(values), yield->span_, yield->yield_span_);
  }

 private:
  struct YieldContext {
    explicit YieldContext(const std::vector<VarPtr>& results)
        : results(results), tensor_values(results.size()) {}
    const std::vector<VarPtr>& results;
    std::vector<ExprPtr> tensor_values;
  };

  ControlFlowBodyPtr LowerRegion(const ControlFlowBodyPtr& body, YieldContext& context) {
    auto* outer = yield_context_;
    yield_context_ = &context;
    auto lowered = VisitControlFlowBody(body);
    yield_context_ = outer;
    return lowered;
  }

  StmtPtr VisitLoopStmt_(const LoopStmtPtr& loop) override {
    INTERNAL_CHECK_SPAN(loop->iter_args_.size() == loop->return_vars_.size(), loop->span_)
        << "Internal error: device loop carry/result arity mismatch";
    const auto for_stmt = As<ForStmt>(loop);
    auto lowered_for = for_stmt ? std::make_shared<ForStmt>(*for_stmt) : nullptr;
    auto lowered_while = for_stmt ? nullptr : std::make_shared<WhileStmt>(*As<WhileStmt>(loop));
    std::shared_ptr<LoopStmt> lowered = lowered_for;
    if (lowered_for) {
      lowered_for->start_ = VisitExpr(for_stmt->start_);
      lowered_for->stop_ = VisitExpr(for_stmt->stop_);
      lowered_for->step_ = VisitExpr(for_stmt->step_);
    } else {
      lowered = lowered_while;
    }
    lowered->iter_args_.clear();
    lowered->return_vars_.clear();
    std::vector<ExprPtr> initial_values(loop->iter_args_.size());
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      const auto& argument = loop->iter_args_[i];
      const auto& result = loop->return_vars_[i];
      // Distributed GM windows need a separate region-result and device ABI recipe.
      CHECK_SPAN(
          !As<DistributedTensorType>(argument->GetType()) && !As<DistributedTensorType>(result->GetType()),
          loop->span_)
          << "LowerTileToBuffer: distributed tensor loop carries require a separate conversion recipe";
      auto initial = VisitExpr(argument->initValue_);
      initial_values[i] = initial;
      if (As<TileType>(argument->GetType())) {
        CHECK_SPAN(!storage_.slots.count(As<TileType>(argument->GetType()).get()) &&
                       !storage_.slots.count(As<TileType>(result->GetType()).get()),
                   loop->span_)
            << "LowerTileToBuffer: slot handles cannot be carried across loop visits";
        INTERNAL_CHECK_SPAN(initial == Handle(argument) && initial == Handle(result), loop->span_)
            << "Internal error: Tile storage legalization left an implicit loop entry transfer";
      } else if (As<TensorType>(argument->GetType())) {
        tensor_aliases_[argument.get()] = initial;
      } else {
        CHECK_SPAN(As<ScalarType>(argument->GetType()), argument->span_)
            << "LowerTileToBuffer: loop carries require scalar, Tile, or normalized GM values";
        auto scalar =
            std::make_shared<IterArg>(argument->name_hint_, argument->GetType(), initial, argument->span_);
        var_remap_[argument.get()] = scalar;
        lowered->iter_args_.push_back(std::move(scalar));
        lowered->return_vars_.push_back(result);
      }
    }
    if (lowered_for) {
      lowered_for->attrs_ = MutateScopeAttrs(for_stmt->attrs_).first;
    } else {
      lowered_while->condition_ = VisitExpr(lowered_while->condition_);
    }
    YieldContext context(loop->return_vars_);
    lowered->body_ = LowerRegion(loop->body_, context);
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      const auto& argument = loop->iter_args_[i];
      if (As<TensorType>(argument->GetType())) {
        CHECK_SPAN(context.tensor_values[i] == initial_values[i], loop->span_)
            << "LowerTileToBuffer: GM loop results must retain their initial parameter alias";
        tensor_aliases_[loop->return_vars_[i].get()] = initial_values[i];
      }
      var_remap_.erase(argument.get());
    }
    return lowered;
  }

  static StmtPtr Empty(const Span& span) { return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, span); }

  VarPtr DefineSlot(const VarPtr& group, const ExprPtr& index, const Span& span) {
    auto element = As<MultiBufferType>(group->GetType())->element_type_;
    auto handle = std::make_shared<Var>(group->name_hint_ + "_slot", element, span);
    auto call = OpRegistry::GetInstance().CreateInternal("buffer.slot", {group, index}, {}, element, span);
    slot_definitions_.push_back(std::make_shared<AssignStmt>(handle, call, span));
    return handle;
  }

  VarPtr Handle(const ExprPtr& value) {
    if (const auto it = peer_borrows_.find(AsVarLike(value).get()); it != peer_borrows_.end()) {
      return it->second;
    }
    auto tile = As<TileType>(value->GetType());
    INTERNAL_CHECK_SPAN(tile, value->span_) << "Internal error: Buffer conversion expected a Tile operand";
    if (auto slot = storage_.slots.find(tile.get()); slot != storage_.slots.end()) {
      const auto& selection = slot->second;
      // A verified preload dominates every use of its constant slot.
      // Preserve that handle across the drain and in-place result. Ordinary
      // rotation is selected per statement, within the index's lexical scope.
      if (selection.preloaded) {
        const auto index = As<ConstInt>(selection.index);
        INTERNAL_CHECK_SPAN(index, value->span_) << "Internal error: verified preload slot must be constant";
        auto& handle = preloaded_slot_handles_[{selection.group.get(), index->value_}];
        if (!handle) handle = DefineSlot(selection.group, index, value->span_);
        return handle;
      }
      auto index = VisitExpr(selection.index);
      const auto key = std::make_pair(selection.group.get(), structural_hash(index));
      auto& candidates = slot_handles_[key];
      for (const auto& [existing, handle] : candidates) {
        if (structural_equal(existing, index)) return handle;
      }
      auto handle = DefineSlot(selection.group, index, value->span_);
      candidates.emplace_back(index, handle);
      return handle;
    }
    if (auto deferred = deferred_windows_.find(AsVarLike(value).get()); deferred != deferred_windows_.end()) {
      auto found = use_windows_.find(AsVarLike(value).get());
      if (found != use_windows_.end()) return found->second;
      const auto& [call, result] = deferred->second;
      auto handle =
          DefineWindow(result->name_hint_, Handle(call->args_[0]), Offsets(call->args_[2]),
                       WindowDescriptor(tile, call->span_), Valid(result), use_definitions_, call->span_);
      use_windows_.emplace(AsVarLike(value).get(), handle);
      return handle;
    }
    if (auto window = window_handles_.find(AsVarLike(value).get()); window != window_handles_.end()) {
      return window->second;
    }
    auto found = storage_.handles.find(tile.get());
    INTERNAL_CHECK_SPAN(found != storage_.handles.end(), value->span_)
        << "Internal error: missing indexed storage view for a Tile operand";
    return found->second;
  }

  // The logical Tile's valid extents, independent of the shared handle's
  // current metadata. Data consumers restore this state before using its bytes.
  MakeTuplePtr Valid(const ExprPtr& tile) {
    const auto type = As<TileType>(tile->GetType());
    INTERNAL_CHECK_SPAN(type, tile->span_) << "Internal error: valid extents require a Tile operand";
    const auto view = tile_view_semantics::GetEffectiveTileView(*type);
    std::vector<ExprPtr> extents;
    for (const auto& extent : view.valid_shape.empty() ? type->shape_ : view.valid_shape) {
      if (auto constant = As<ConstInt>(extent)) {
        extents.push_back(std::make_shared<ConstInt>(constant->value_, DataType::INDEX, tile->span_));
      } else {
        extents.push_back(VisitExpr(extent));
      }
    }
    return std::make_shared<MakeTuple>(std::move(extents), tile->span_);
  }

  StmtPtr LowerDefinition(const CallPtr& call, const VarPtr& result) {
    // Preserve authored flags and remap their scalar operands. PTOAS inserts intra-core synchronization.
    if (IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag")) {
      return std::make_shared<EvalStmt>(IRMutator::VisitExpr_(call), call->span_);
    }
    if (cross_core_pipe::IsNativePeerSetup(call) || pipe_alloc_calls_.count(call.get()) != 0 ||
        op_predicates::IsTPop(call) || op_predicates::IsTFree(call) || op_predicates::IsTPush(call)) {
      return LowerPeerDefinition(call, result);
    }
    if (!guarded_valid_) return WithValidState(call, result, LowerCall(call, result));
    const auto result_type = result ? As<TileType>(result->GetType()) : nullptr;
    if (result && IsOp(call, "tile.slice")) {
      window_recipes_[result.get()] = call;
      if (NeedsRuntimeBufferValid(result_type)) {
        // Keep scalar operands, never a handle that could escape its guard.
        deferred_windows_[result.get()] = {call, result};
        return Empty(call->span_);
      }
    }
    if (result && IsOp(call, "tile.set_validshape") && storage_.windows.count(result_type.get())) {
      const auto recipe = window_recipes_.find(AsVarLike(call->args_[0]).get());
      CHECK_SPAN(recipe != window_recipes_.end(), call->span_)
          << "LowerTileToBuffer: window setter requires an unrelabelled slice source";
      // Rebuild from the original parent and offsets, not from the narrowed
      // view. Widening valid metadata must not accumulate its offset twice.
      const auto original_slice = recipe->second;
      window_recipes_[result.get()] = original_slice;
      if (!NeedsRuntimeBufferValid(result_type)) {
        // Static windows must also dominate slice, relabel and assemble uses.
        return LowerCall(original_slice, result);
      }
      deferred_windows_[result.get()] = {original_slice, result};
      return Empty(call->span_);
    }
    const bool store = IsOp(call, "tile.store");
    const bool data_operation = store || IsOp(call, "tile.load") || IsOp(call, "tile.move") ||
                                backend::FindLogicalBufferElementwiseRecipe(call->op_->name_);
    if (!data_operation || (!store && !result)) {
      return WithValidState(call, result, LowerCall(call, result));
    }

    // Restore metadata at every data use, including statically valid old aliases
    // sharing a dynamic allocation. There is deliberately no cross-region cache:
    // a branch or loop may have left that allocation in a different state.
    std::vector<StmtPtr> states;
    for (const auto& arg : call->args_) {
      const auto tile = As<TileType>(arg->GetType());
      if (!tile || storage_.windows.count(tile.get())) continue;
      const auto handle = Handle(arg);
      if (HasDynamicValid(As<BufferType>(handle->GetType()))) {
        states.push_back(Operation("buffer.set_validshape", {handle, Valid(arg)}, call->span_));
      }
    }
    ExprPtr value = store ? call->args_[0] : ExprPtr(result);
    const auto valid = Valid(value);
    ExprPtr condition;
    bool empty = false;
    const bool proven = proven_non_empty_.count(call.get()) != 0;
    for (const auto& extent : valid->elements_) {
      if (auto constant = As<ConstInt>(extent)) {
        empty |= constant->value_ == 0;
      } else if (!proven) {
        auto positive = MakeGt(extent, std::make_shared<ConstInt>(0, GetScalarDtype(extent), call->span_));
        condition = condition ? MakeAnd(condition, positive, call->span_) : positive;
      }
    }
    if (store && result) tensor_aliases_[result.get()] = VisitExpr(call->args_[2]);
    StmtPtr body = Empty(call->span_);
    if (!empty) {
      use_windows_.clear();
      use_definitions_.clear();
      body = LowerCall(call, result);
      if (!use_definitions_.empty()) {
        use_definitions_.push_back(body);
        body = std::make_shared<SeqStmts>(use_definitions_, call->span_);
      }
      if (condition) {
        body = std::make_shared<IfStmt>(condition,
                                        std::make_shared<ControlFlowBody>(
                                            std::vector<StmtPtr>{body}, std::vector<ExprPtr>{}, call->span_),
                                        std::make_shared<ControlFlowBody>(call->span_), std::vector<VarPtr>{},
                                        call->span_);
      }
    }
    // Matching-valid elementwise recipes permit in-place input/output handles.
    // Establish output state even on an empty path, without touching its bytes.
    states.push_back(WithValidState(call, result, body));
    return std::make_shared<SeqStmts>(states, call->span_);
  }

  // A definition of a dynamic handle first states the valid extents it
  // produces. Windows carry theirs in their own buffer.subview instead.
  StmtPtr WithValidState(const CallPtr& call, const VarPtr& result, const StmtPtr& lowered) {
    if (!result || !As<TileType>(result->GetType()) || window_handles_.count(result.get()) ||
        IsOp(call, "tile.alloc") || IsOp(call, "tile.set_validshape") || IsOp(call, "tile.reshape") ||
        IsOp(call, "tile.reinterpret_view") || IsOp(call, "tile.transpose_view")) {
      return lowered;
    }
    const auto handle = Handle(result);
    const auto type = As<BufferType>(handle->GetType());
    if (!type || !HasDynamicValid(type)) return lowered;
    return std::make_shared<SeqStmts>(
        std::vector<StmtPtr>{Operation("buffer.set_validshape", {handle, Valid(result)}, call->span_),
                             lowered},
        call->span_);
  }

  // Define a use-site window of `source` at `offsets`, typed by `descriptor`.
  VarPtr DefineWindow(const std::string& name, const VarPtr& source, const MakeTuplePtr& offsets,
                      const BufferTypePtr& descriptor, const MakeTuplePtr& valid, std::vector<StmtPtr>& out,
                      const Span& span) {
    // The explicit valid clause types each native result dimension.
    std::vector<ExprPtr> args{source, offsets, valid};
    auto handle = std::make_shared<Var>(name, descriptor, span);
    out.push_back(std::make_shared<AssignStmt>(
        handle, OpRegistry::GetInstance().CreateInternal("buffer.subview", args, {}, descriptor, span),
        span));
    window_origins_[handle.get()] = {source, offsets};
    return handle;
  }

  MakeTuplePtr Offsets(const ExprPtr& tuple) {
    auto offsets = As<MakeTuple>(tuple);
    INTERNAL_CHECK_SPAN(offsets && offsets->elements_.size() == 2, tuple->span_)
        << "Internal error: rank-2 window offsets must be a MakeTuple";
    return std::make_shared<MakeTuple>(
        std::vector<ExprPtr>{VisitExpr(offsets->elements_[0]), VisitExpr(offsets->elements_[1])},
        tuple->span_);
  }

  static MakeTuplePtr ZeroOffsets(const Span& span) {
    auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, span);
    return std::make_shared<MakeTuple>(std::vector<ExprPtr>{zero, zero}, span);
  }

  // Allocation metadata updates make both dimensions dynamic. A use-site
  // subview instead types each dimension from its explicit valid operand.
  // Bridge those representations without changing storage or copying data.
  VarPtr WindowHandle(const ExprPtr& tile, std::vector<StmtPtr>& out) {
    auto handle = Handle(tile);
    const auto descriptor = WindowDescriptor(As<TileType>(tile->GetType()), tile->span_);
    if (structural_equal(handle->GetType(), descriptor)) return handle;
    return DefineWindow(handle->name_hint_ + "_valid_window", handle, ZeroOffsets(tile->span_), descriptor,
                        Valid(tile), out, tile->span_);
  }

  StmtPtr Operation(const std::string& name, const std::vector<ExprPtr>& args, const Span& span,
                    const std::vector<std::pair<std::string, std::any>>& kwargs = {}) const {
    return std::make_shared<EvalStmt>(OpRegistry::GetInstance().CreateInternal(name, args, kwargs, span),
                                      span);
  }

  StmtPtr LowerPeerDefinition(const CallPtr& call, const VarPtr& result) {
    if (IsOp(call, "tile.alloc")) {
      CHECK_SPAN(result, call->span_) << "LowerTileToBuffer: pipe tile.alloc must bind its address";
      INTERNAL_CHECK_SPAN(call->args_.size() == 2, call->span_)
          << "LowerTileToBuffer: pipe tile.alloc requires (memory_space, size)";
      const auto space_c = As<ConstInt>(call->args_[0]);
      const auto size_c = As<ConstInt>(call->args_[1]);
      INTERNAL_CHECK_SPAN(
          space_c && size_c && size_c->value_ > 0 && size_c->value_ <= std::numeric_limits<int>::max(),
          call->span_)
          << "LowerTileToBuffer: invalid pipe tile.alloc geometry";
      const auto name = cross_core_pipe::SanitizePtoIdentifier(
          call->GetKwarg<std::string>("shared_id", result->name_hint_));
      const auto addr_var = std::make_shared<Var>(
          result->name_hint_, std::make_shared<ScalarType>(DataType::INT32), result->span_);
      peer_addr_vars_.emplace(result.get(), addr_var);
      if (call->GetKwarg<bool>("is_remote", false)) {
        const auto peer_func = call->GetKwarg<std::string>("peer_func", "");
        CHECK_SPAN(!peer_func.empty(), call->span_)
            << "LowerTileToBuffer: remote pipe tile.alloc requires peer_func";
        auto import_call = cross_core_pipe::CreateImportPeerBuffer(name, peer_func, call->span_);
        return std::make_shared<AssignStmt>(addr_var, import_call, call->span_);
      }
      const auto space = static_cast<MemorySpace>(space_c->value_);
      const int bytes = static_cast<int>(size_c->value_);
      const int base =
          call->GetKwarg<int>("fixed_base", call->GetKwarg<int>("addr", cross_core_pipe::kAutoBufferBase));
      const auto type = std::make_shared<BufferType>(std::vector<int64_t>{bytes}, DataType::UINT8, space,
                                                     std::vector<int64_t>{bytes}, TileLayout::row_major,
                                                     TileLayout::none_box, 1);
      const auto reserve = std::make_shared<Var>(result->name_hint_, type, result->span_);
      peer_reserves_.emplace(result.get(), reserve);
      peer_reserves_.emplace(addr_var.get(), reserve);
      const auto& registry = OpRegistry::GetInstance();
      std::vector<std::pair<std::string, std::any>> reserve_kwargs = {
          {"name", std::any(name)}, {"size", std::any(bytes)}, {"base", std::any(base)}};
      auto declaration =
          registry.CreateInternal("buffer.peer_reserve", {}, reserve_kwargs, type, call->span_);
      auto address = registry.CreateInternal("buffer.peer_reserve_addr", {reserve}, {}, call->span_);
      return SeqStmts::Flatten({std::make_shared<AssignStmt>(reserve, declaration, call->span_),
                                std::make_shared<AssignStmt>(addr_var, address, call->span_)},
                               call->span_);
    }
    if (IsOp(call, "system.reserve_buffer")) {
      CHECK_SPAN(result, call->span_) << "LowerTileToBuffer: reserve_buffer must bind its address";
      const auto space = MemorySpace::Vec;
      const auto bytes = call->GetKwarg<int>("size");
      const auto type = std::make_shared<BufferType>(std::vector<int64_t>{bytes}, DataType::UINT8, space,
                                                     std::vector<int64_t>{bytes}, TileLayout::row_major,
                                                     TileLayout::none_box, 1);
      const auto reserve = std::make_shared<Var>(result->name_hint_, type, result->span_);
      peer_reserves_.emplace(result.get(), reserve);
      const auto& registry = OpRegistry::GetInstance();
      auto declaration = registry.CreateInternal("buffer.peer_reserve", {}, call->kwargs_, type, call->span_);
      auto address = registry.CreateInternal("buffer.peer_reserve_addr", {reserve}, {}, call->span_);
      return SeqStmts::Flatten({std::make_shared<AssignStmt>(reserve, declaration, call->span_),
                                std::make_shared<AssignStmt>(result, address, call->span_)},
                               call->span_);
    }
    if (IsOp(call, "system.import_peer_buffer") || op_predicates::IsInitializePipe(call)) {
      if (const auto ring = cross_core_pipe::GetReceiveRing(call)) {
        const auto reserve = peer_reserves_.find(ring->address);
        CHECK_SPAN(reserve != peer_reserves_.end(), call->span_)
            << "Buffer FIFO receive initializer lost its reserve";
        receive_reserves_.emplace(ring->pipe_id, reserve->second);
      }
      auto rewritten = IRMutator::VisitExpr_(call);
      // The address above has the same i32 identity at the authored ABI cut.
      return result ? StmtPtr(std::make_shared<AssignStmt>(result, rewritten, call->span_))
                    : StmtPtr(std::make_shared<EvalStmt>(rewritten, call->span_));
    }
    if (op_predicates::IsTPop(call)) {
      CHECK_SPAN(result, call->span_) << "LowerTileToBuffer: FIFO pop must bind its borrowed tile";
      const auto pipe = receive_reserves_.find(call->GetKwarg<int>("id", 0));
      CHECK_SPAN(pipe != receive_reserves_.end(), call->span_)
          << "Buffer FIFO pop requires a dominating local receive ring";
      const auto& reserve = pipe->second;
      const auto type = StorageDescriptor(As<TileType>(result->GetType()), result->span_);
      const auto borrowed = std::make_shared<Var>(result->name_hint_, type, result->span_);
      peer_borrows_.emplace(result.get(), borrowed);
      const auto pop = OpRegistry::GetInstance().CreateInternal("buffer.peer_pop", {reserve, Valid(result)},
                                                                call->kwargs_, type, call->span_);
      return std::make_shared<AssignStmt>(borrowed, pop, call->span_);
    }
    const auto payload = Handle(call->args_.front());
    if (op_predicates::IsTFree(call)) {
      return Operation("buffer.peer_free", {payload}, call->span_, call->kwargs_);
    }
    return Operation("buffer.peer_push", {payload, Valid(call->args_[0])}, call->span_, call->kwargs_);
  }

  StmtPtr LowerCall(const CallPtr& call, const VarPtr& result) {
    CHECK_SPAN(!GetFixpipeScaleOperand(call) && !GetFixpipeScalarOperand(call), call->span_)
        << "LowerTileToBuffer: packed FIXPIPE scales require a Buffer transfer recipe";
    INTERNAL_CHECK_SPAN(call->op_, call->span_) << "Internal error: device call has no operator";
    // Pipeline membership only constrains storage planning, whose result is
    // already fixed in the MemRefs (AllocateMemoryAddr strips it; PTOAS keeps
    // it). Pipeline origins only support diagnostics. Verified preload
    // bindings become explicit Buffer allocations and slot handles.
    auto attrs = StripAttr(StripAttr(call->attrs_, kPipelineMembershipAttr), kPipelineOriginsAttr);
    if (GetSoftwareSlotBinding(call) != SoftwareSlotBinding::None && result) {
      const auto tile = As<TileType>(result->GetType());
      const auto slot = storage_.slots.find(tile.get());
      if (slot != storage_.slots.end() && slot->second.preloaded) {
        attrs = StripAttr(attrs, kSoftwarePipelineSlotsAttr);
      }
    }
    CHECK_SPAN(attrs.empty(), call->span_)
        << "LowerTileToBuffer: device-call attributes require an explicit conversion contract";
    if (const auto* indexed = backend::FindLogicalBufferIndexedRecipe(call->op_->name_)) {
      CHECK_SPAN(result && backend::SupportsLogicalBufferIndexed(*indexed, call), call->span_)
          << "LowerTileToBuffer: unsupported indexed operands";
      if (indexed->compare) {
        const auto outputs = tuples_.Get(result);
        CHECK_SPAN(outputs, call->span_)
            << "LowerTileToBuffer: gather_compare requires every ordered output binding";
        auto workspace = Handle(call->args_[2]);
        const auto source = backend::StaticLogicalBufferDescriptor(call->args_[0]->GetType());
        const auto plan =
            backend::PlanGatherCompareScratch(source->shape_[0], source->shape_[1], source->dtype_.GetByte());
        INTERNAL_CHECK_SPAN(plan.has_value(), call->span_)
            << "Internal error: validated gather scratch plan is unavailable";
        std::vector<StmtPtr> out;
        const int64_t mask_bytes = plan->rows * plan->mask_cols;
        const auto prefix_type =
            std::make_shared<BufferType>(std::vector<int64_t>{1, mask_bytes}, DataType::UINT8,
                                         MemorySpace::Vec, std::vector<int64_t>{1, mask_bytes});
        // Slice the contiguous byte prefix before reshaping it. The native
        // manual pipeline cannot lower a subview whose parent is a reshape.
        const auto prefix = DefineWindow(
            workspace->name_hint_ + "_gather_prefix", workspace, ZeroOffsets(call->span_), prefix_type,
            std::make_shared<MakeTuple>(
                std::vector<ExprPtr>{std::make_shared<ConstInt>(1, DataType::INDEX, call->span_),
                                     std::make_shared<ConstInt>(mask_bytes, DataType::INDEX, call->span_)},
                call->span_),
            out, call->span_);
        const auto mask_type =
            std::make_shared<BufferType>(std::vector<int64_t>{plan->rows, plan->mask_cols}, DataType::UINT8,
                                         MemorySpace::Vec, std::vector<int64_t>{plan->rows, plan->mask_cols});
        const auto mask =
            std::make_shared<Var>(workspace->name_hint_ + "_gather_mask", mask_type, call->span_);
        out.push_back(std::make_shared<AssignStmt>(
            mask,
            OpRegistry::GetInstance().CreateInternal("buffer.reshape", {prefix}, {}, mask_type, call->span_),
            call->span_));
        out.push_back(Operation(
            indexed->buffer_op,
            {Handle(call->args_[0]), VisitExpr(call->args_[1]), mask, workspace, Handle(outputs->outputs[0]),
             Handle(outputs->outputs[1])},
            call->span_,
            {{"cmp_mode", call->GetKwarg<int>("cmp_mode")}, {"offset", call->GetKwarg<int>("offset", 0)}}));
        return std::make_shared<SeqStmts>(out, call->span_);
      }
      CHECK_SPAN(!indexed->scatter || indexed_.HasExclusiveZeroBase(call), call->span_)
          << "LowerTileToBuffer: scatter requires an exclusively consumed zero destination";
      std::vector<ExprPtr> args;
      // The zero base is already materialized and planned. Native scatter
      // overwrites that result storage; it has no preserve input operand.
      for (size_t i = indexed->scatter ? 1 : 0; i < call->args_.size(); ++i) {
        args.push_back(Handle(call->args_[i]));
      }
      args.push_back(Handle(result));
      return Operation(indexed->buffer_op, args, call->span_);
    }
    if (const auto* conversion = backend::FindLogicalBufferConversionRecipe(call->op_->name_)) {
      CHECK_SPAN(result && backend::SupportsLogicalBufferConversion(*conversion, call), call->span_)
          << "LowerTileToBuffer: unsupported cast, comparison or selection operands";
      std::vector<ExprPtr> args;
      for (size_t i = 0; i < call->args_.size(); ++i) {
        if (static_cast<int>(i) == conversion->scalar_index) {
          auto scalar = VisitExpr(call->args_[i]);
          if (GetScalarDtype(scalar) == DataType::INDEX) {
            scalar = MakeCast(scalar, DataType::INT64, call->span_);
          }
          args.push_back(GetScalarDtype(scalar) == DataType::FP32
                             ? scalar
                             : MakeCast(scalar, DataType::FP32, call->span_));
        } else {
          args.push_back(Handle(call->args_[i]));
        }
      }
      args.push_back(Handle(result));
      auto kwargs = call->kwargs_;
      if (conversion->kind == backend::BufferConversionKind::Cast) {
        // Destination dtype is already in its descriptor. Resolve saturation
        // here so PTOAS defaults cannot change a logical float conversion.
        kwargs = {{"mode", call->GetKwarg<int>("mode", 0)}, {"saturation_mode", 0}};
      }
      return Operation(conversion->buffer_op, args, call->span_, kwargs);
    }
    if (IsOp(call, "tile.transpose")) {
      CHECK_SPAN(result && backend::SupportsLogicalBufferTranspose(call), call->span_)
          << "LowerTileToBuffer: transpose requires full-valid dense FP32 operands and matching scratch";
      return Operation("buffer.transpose", {Handle(call->args_[0]), Handle(call->args_[3]), Handle(result)},
                       call->span_);
    }
    if (const auto* axis_recipe = backend::FindLogicalBufferAxisRecipe(call->op_->name_)) {
      CHECK_SPAN(result && backend::SupportsLogicalBufferAxis(*axis_recipe, call), call->span_)
          << "LowerTileToBuffer: axis recipes require supported static FP32 operands";
      std::vector<ExprPtr> arguments;
      for (const auto& arg : call->args_) arguments.push_back(Handle(arg));
      arguments.push_back(Handle(result));
      return Operation(axis_recipe->buffer_op, arguments, call->span_);
    }
    for (const auto& [logical, physical] : {std::pair{"tile.get_block_idx", "buffer.get_block_idx"},
                                            std::pair{"tile.get_block_num", "buffer.get_block_num"},
                                            std::pair{"tile.get_subblock_idx", "buffer.get_subblock_idx"}}) {
      if (!IsOp(call, logical)) continue;
      CHECK_SPAN(result && call->args_.empty() && call->kwargs_.empty(), call->span_)
          << "LowerTileToBuffer: SPMD queries require an SSA result and no operands or kwargs";
      auto query = OpRegistry::GetInstance().CreateInternal(physical, {}, {}, call->span_);
      return std::make_shared<AssignStmt>(result, query, call->span_);
    }
    if (IsOp(call, "tile.alloc")) {
      INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: allocation has no pointer definition";
      auto found = storage_.roots.find(result.get());
      if (found == storage_.roots.end()) return Empty(call->span_);
      if (local_accumulators_) {
        if (const auto* site = local_accumulators_->DefinitionSite(result.get())) {
          auto& definitions = local_definitions_[site];
          definitions.insert(definitions.end(), found->second.definitions.begin(),
                             found->second.definitions.end());
          return Empty(call->span_);
        }
      }
      return std::make_shared<SeqStmts>(found->second.definitions, call->span_);
    }
    if (IsOp(call, "tile.create")) {
      INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: tile.create has no result";
      (void)Handle(result);
      return Empty(call->span_);
    }
    if (IsOp(call, "tile.slice")) {
      // A slice aliases its source at (possibly runtime) offsets, keeping the
      // source's row pitch. It is defined here, where its offsets are in scope.
      INTERNAL_CHECK_SPAN(result && call->args_.size() >= 3, call->span_)
          << "Internal error: tile.slice requires a source, shape, offsets and a result";
      const auto tile = As<TileType>(result->GetType());
      const auto drop_dims = call->args_.size() == 5 ? As<MakeTuple>(call->args_[4]) : nullptr;
      CHECK_SPAN((!drop_dims || drop_dims->elements_.empty()) && tile->shape_.size() == 2 &&
                     As<TileType>(call->args_[0]->GetType())->shape_.size() == 2,
                 call->span_)
          << "LowerTileToBuffer: rank-reducing tile.slice requires a Buffer view recipe";
      std::vector<StmtPtr> out;
      window_handles_[result.get()] =
          DefineWindow(result->name_hint_, Handle(call->args_[0]), Offsets(call->args_[2]),
                       WindowDescriptor(tile, call->span_), Valid(result), out, call->span_);
      return std::make_shared<SeqStmts>(out, call->span_);
    }
    if ((IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view")) && result &&
        storage_.windows.count(As<TileType>(result->GetType()).get())) {
      // A relabel of a window cannot be declared at the allocation: it
      // reinterprets the window handle where that handle is defined.
      const auto tile = As<TileType>(result->GetType());
      const auto descriptor = WindowDescriptor(tile, call->span_);
      CHECK_SPAN(!HasDynamicValid(descriptor), call->span_)
          << "LowerTileToBuffer: relabelling a window with runtime valid extents requires a Buffer view "
             "recipe";
      auto handle = std::make_shared<Var>(result->name_hint_, descriptor, call->span_);
      window_handles_[result.get()] = handle;
      return std::make_shared<AssignStmt>(
          handle,
          OpRegistry::GetInstance().CreateInternal("buffer.reshape", {Handle(call->args_[0])}, {}, descriptor,
                                                   call->span_),
          call->span_);
    }
    if (IsOp(call, "tile.set_validshape")) {
      // The result shares the input's storage. A static result is already the
      // indexed static alias; a runtime result updates the shared handle.
      INTERNAL_CHECK_SPAN(result && call->args_.size() == 3, call->span_)
          << "Internal error: tile.set_validshape requires a tile, two extents and a result";
      const auto handle = Handle(result);
      if (!HasDynamicValid(As<BufferType>(handle->GetType()))) return Empty(call->span_);
      CHECK_SPAN(!window_handles_.count(result.get()), call->span_)
          << "LowerTileToBuffer: tile.set_validshape cannot change a window's static view metadata";
      return Operation("buffer.set_validshape",
                       {handle, std::make_shared<MakeTuple>(std::vector<ExprPtr>{VisitExpr(call->args_[1]),
                                                                                 VisitExpr(call->args_[2])},
                                                            call->span_)},
                       call->span_);
    }
    if (IsOp(call, "tile.assemble")) {
      INTERNAL_CHECK_SPAN(result && (call->args_.size() == 3 || call->args_.size() == 4), call->span_)
          << "Internal error: tile.assemble requires a target, a source, offsets and a result";
      CHECK_SPAN(!GetFixpipeScaleOperand(call) && !GetFixpipeScalarOperand(call) &&
                     !GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") &&
                     !GetKwargOr<bool>(call->kwargs_, "pre_relu", false),
                 call->span_)
          << "LowerTileToBuffer: fix-pipe pre_quant/pre_relu assembles require a Buffer transfer recipe";
      const auto source_tile = As<TileType>(call->args_[1]->GetType());
      const auto result_space = As<TileType>(result->GetType())->GetMemorySpace();
      CHECK_SPAN(source_tile->GetMemorySpace() == MemorySpace::Vec && result_space == MemorySpace::Vec,
                 call->span_)
          << "LowerTileToBuffer: tile.assemble into "
          << (result_space ? MemorySpaceToString(*result_space) : std::string("an unresolved space"))
          << " requires a Buffer transfer recipe (only Vec -> Vec is supported)";
      // The result owns the target's storage. Data outside the window is the
      // target's, copied first when the planner gave the result new storage.
      std::vector<StmtPtr> out;
      const auto destination = Handle(result);
      const auto target = Handle(call->args_[0]);
      if (target != destination) {
        auto copy_target = target;
        auto copy_destination = destination;
        if (!structural_equal(target->GetType(), destination->GetType())) {
          // Assemble can enlarge the valid region. Preserve only the old
          // target rectangle through a destination view with its descriptor.
          copy_target = WindowHandle(call->args_[0], out);
          copy_destination =
              DefineWindow(result->name_hint_ + "_preserved_window", destination, ZeroOffsets(call->span_),
                           As<BufferType>(copy_target->GetType()), Valid(call->args_[0]), out, call->span_);
        }
        out.push_back(Operation("buffer.copy", {copy_target, copy_destination}, call->span_));
      }
      const auto source = Handle(call->args_[1]);
      const auto offsets = Offsets(call->args_[2]);
      // A source that already is this window was written in place.
      if (auto origin = window_origins_.find(source.get());
          origin != window_origins_.end() && origin->second.first == destination &&
          structural_equal(origin->second.second, offsets)) {
        return std::make_shared<SeqStmts>(out, call->span_);
      }
      const auto copy_source = WindowHandle(call->args_[1], out);
      const auto source_type = As<BufferType>(copy_source->GetType());
      auto window = DefineWindow(result->name_hint_ + "_window", destination, offsets, source_type,
                                 Valid(call->args_[1]), out, call->span_);
      out.push_back(Operation("buffer.copy", {copy_source, window}, call->span_));
      return std::make_shared<SeqStmts>(out, call->span_);
    }
    if (IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view")) {
      INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: tile relabel has no result";
      const auto& entry = OpRegistry::GetInstance().GetEntry(call->op_->name_);
      ValidateKwargs(call->kwargs_, entry.GetOp()->GetAttrs(), call->op_->name_);
      const auto expected = As<TileType>(entry.GetDeduceType()(call->args_, call->kwargs_));
      const auto source = As<TileType>(call->args_[0]->GetType());
      const auto destination = As<TileType>(result->GetType());
      const auto source_memory = GetDefinedMemRef(source);
      const auto destination_memory = GetDefinedMemRef(destination);
      const auto descriptor = As<BufferType>(Handle(result)->GetType());
      INTERNAL_CHECK_SPAN(
          expected && expected->dtype_ == descriptor->dtype_ &&
              StaticExtents(expected->shape_, call->span_) == descriptor->shape_ &&
              (HasDynamicValid(descriptor) ||
               DescriptorValid(tile_view_semantics::GetEffectiveTileView(*expected).valid_shape,
                               descriptor->shape_) == descriptor->valid_shape_) &&
              source_memory->base_ == destination_memory->base_ &&
              structural_equal(source_memory->byte_offset_, destination_memory->byte_offset_),
          call->span_)
          << "Internal error: planned " << call->op_->name_ << " must preserve its validated storage window";
      // StorageIndex already materialized this typed alias at the allocation.
      // Logical reshape has no data transfer and needs no second alias handle.
      return Empty(call->span_);
    }
    if (IsOp(call, "tile.load")) {
      INTERNAL_CHECK_SPAN(result && call->args_.size() >= 3, call->span_)
          << "Internal error: malformed tile.load";
      CHECK_SPAN(GetIntKwarg(call->kwargs_, "cache", 0) == 0, call->span_)
          << "LowerTileToBuffer: non-default cache requires a Buffer transfer recipe";
      return Operation("buffer.load",
                       {VisitExpr(call->args_[0]), VisitExpr(call->args_[1]), Valid(result), Handle(result)},
                       call->span_);
    }
    if (IsOp(call, "tile.store")) {
      CHECK_SPAN(GetIntKwarg(call->kwargs_, "cache", 0) == 0, call->span_)
          << "LowerTileToBuffer: non-default cache requires a Buffer transfer recipe";
      INTERNAL_CHECK_SPAN(call->args_.size() == 3, call->span_)
          << "Internal error: dense rank-2 tile.store requires three operands";
      CHECK_SPAN(
          GetIntKwarg(call->kwargs_, "atomic", 0) == 0 && GetIntKwarg(call->kwargs_, "st_phase", 0) == 0,
          call->span_)
          << "LowerTileToBuffer: atomic and phased stores require a Buffer transfer recipe";
      CHECK_SPAN(!GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") &&
                     !GetKwargOr<bool>(call->kwargs_, "pre_relu", false),
                 call->span_)
          << "LowerTileToBuffer: fix-pipe pre_quant/pre_relu stores require a Buffer transfer recipe";
      auto output = VisitExpr(call->args_[2]);
      if (result) tensor_aliases_[result.get()] = output;
      return Operation("buffer.store",
                       {Handle(call->args_[0]), VisitExpr(call->args_[1]), Valid(call->args_[0]), output},
                       call->span_);
    }
    if (const auto* recipe = As<GlobalVar>(call->op_)
                                 ? nullptr
                                 : backend::FindLogicalBufferElementwiseRecipe(call->op_->name_)) {
      INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: Tile elementwise recipe has no result";
      const auto& entry = OpRegistry::GetInstance().GetEntry(call->op_->name_);
      INTERNAL_CHECK_SPAN(call->args_.size() == entry.GetArgumentCount(), call->span_)
          << "Internal error: malformed Tile elementwise recipe operand count";
      ValidateKwargs(call->kwargs_, entry.GetOp()->GetAttrs(), call->op_->name_);
      auto destination = Handle(result);
      const auto dtype = As<BufferType>(destination->GetType())->dtype_;
      bool needs_windows = false;
      for (const auto& input : recipe->inputs) {
        INTERNAL_CHECK_SPAN(input.logical_index < call->args_.size(), call->span_)
            << "Internal error: malformed Tile elementwise recipe operands";
        if (input.kind == backend::BufferElementwiseOperandKind::Buffer &&
            !structural_equal(Handle(call->args_[input.logical_index])->GetType(), destination->GetType())) {
          needs_windows = true;
        }
      }
      std::vector<StmtPtr> out;
      if (needs_windows) destination = WindowHandle(result, out);
      std::vector<ExprPtr> args;
      for (const auto& input : recipe->inputs) {
        const auto& source = call->args_[input.logical_index];
        if (input.kind == backend::BufferElementwiseOperandKind::Buffer) {
          args.push_back(needs_windows ? WindowHandle(source, out) : Handle(source));
        } else {
          // Scalar representation belongs to the lowering contract. The emitter
          // consumes the resulting type and never repairs element operands.
          auto value = VisitExpr(source);
          const auto source_dtype = GetScalarDtype(value);
          CHECK_SPAN(source_dtype.IsSignedInt() || source_dtype == DataType::INDEX ||
                         source_dtype == DataType::FP16 || source_dtype == DataType::BF16 ||
                         source_dtype == DataType::FP32,
                     source->span_)
              << "LowerTileToBuffer: element scalar conversion requires a signed integer, INDEX, "
                 "FP16, BF16 or FP32 value";
          if (source_dtype == DataType::INDEX) value = MakeCast(value, DataType::INT64, source->span_);
          args.push_back(GetScalarDtype(value) == dtype ? value : MakeCast(value, dtype, source->span_));
        }
      }
      args.push_back(destination);
      // Shape and dtype of tile.full have already selected the physical
      // destination; they are not instruction attributes. Other registered
      // kwargs retain their typed schema and are checked during construction.
      const auto kwargs = IsOp(call, "tile.full") ? decltype(call->kwargs_){} : call->kwargs_;
      auto lowered = OpRegistry::GetInstance().CreateInternal(recipe->buffer_op, args, kwargs, call->span_);
      out.push_back(std::make_shared<EvalStmt>(lowered, call->span_));
      return std::make_shared<SeqStmts>(out, call->span_);
    }
    if (IsOp(call, "tile.transpose_view")) {
      // StorageIndex already declared the relabelled window at the source's
      // storage: an addressed alias allocation, or an addressless reshape.
      INTERNAL_CHECK_SPAN(result && call->args_.size() == 1, call->span_)
          << "Internal error: tile.transpose_view requires a source and a result";
      const auto source = GetDefinedMemRef(As<TileType>(call->args_[0]->GetType()));
      const auto destination = GetDefinedMemRef(As<TileType>(result->GetType()));
      INTERNAL_CHECK_SPAN(
          source->base_ == destination->base_ &&
              structural_equal(source->byte_offset_, destination->byte_offset_) &&
              backend::PhysicalBufferBytes(As<BufferType>(Handle(call->args_[0])->GetType())) ==
                  backend::PhysicalBufferBytes(As<BufferType>(Handle(result)->GetType())),
          call->span_)
          << "Internal error: planned tile.transpose_view must relabel its source storage window";
      return Empty(call->span_);
    }
    if (IsOp(call, "tile.extract")) {
      CHECK_SPAN(!GetFixpipeScaleOperand(call) && !GetFixpipeScalarOperand(call), call->span_)
          << "LowerTileToBuffer: tile.extract FIXPIPE scale operand requires TileIR";
      INTERNAL_CHECK_SPAN(result && call->args_.size() == 4, call->span_)
          << "Internal error: tile.extract requires source, offsets, shape and a result";
      const auto& entry = OpRegistry::GetInstance().GetEntry(call->op_->name_);
      ValidateKwargs(call->kwargs_, entry.GetOp()->GetAttrs(), call->op_->name_);
      CHECK_SPAN(
          !GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") && !call->GetKwarg<bool>("pre_relu", false) &&
              As<TileType>(call->args_[0]->GetType())->dtype_ == As<TileType>(result->GetType())->dtype_,
          call->span_)
          << "LowerTileToBuffer: tile.extract FIXPIPE conversion requires TileIR";
      // The static window shape already selected the destination descriptor.
      return Operation(
          "buffer.extract",
          {Handle(call->args_[0]), VisitExpr(call->args_[1]), VisitExpr(call->args_[2]), Handle(result)},
          call->span_);
    }
    std::vector<std::pair<std::string, std::any>> matrix_kwargs;
    if (IsOp(call, "tile.matmul") || IsOp(call, "tile.matmul_acc")) {
      // Keep the lowering contract closed while native Matmul kwargs remain
      // open for compiler metadata. Only the no-op phase may be discarded.
      using AccPhaseValue = std::underlying_type_t<AccPhase>;
      ValidateKwargs(call->kwargs_,
                     {{"tf32_mode", typeid(std::string)}, {"acc_phase", typeid(AccPhaseValue)}},
                     call->op_->name_);
      CHECK_SPAN(call->GetKwarg<int>("acc_phase", static_cast<int>(AccPhase::kUnspecified)) ==
                     static_cast<int>(AccPhase::kUnspecified),
                 call->span_)
          << "LowerTileToBuffer: " << call->op_->name_
          << " with nondefault acc_phase is not supported by BufferIR; keep this kernel on TileIR "
             "to preserve its producer/store unit-flag protocol";
      for (const auto& kwarg : call->kwargs_) {
        if (kwarg.first != "acc_phase") matrix_kwargs.push_back(kwarg);
      }
    }
    if (IsOp(call, "tile.matmul")) {
      INTERNAL_CHECK_SPAN(result && call->args_.size() == 2, call->span_)
          << "Internal error: tile.matmul requires lhs, rhs and a result";
      return Operation("buffer.matmul", {Handle(call->args_[0]), Handle(call->args_[1]), Handle(result)},
                       call->span_, matrix_kwargs);
    }
    if (IsOp(call, "tile.matmul_acc")) {
      INTERNAL_CHECK_SPAN(result && (call->args_.size() == 3 || call->args_.size() == 4), call->span_)
          << "Internal error: tile.matmul_acc requires acc, lhs, rhs, an optional init_cond and a result";
      const auto destination = Handle(result);
      // MaterializeSemanticAliases binds the reused accumulator to its result.
      INTERNAL_CHECK_SPAN(Handle(call->args_[0]) == destination, call->span_)
          << "Internal error: tile.matmul_acc must accumulate in place; its accumulator and result need the "
             "same planned storage";
      // A wider accumulator is written through its product-shaped view.
      const auto view = storage_.write_views.find(call.get());
      const std::vector<ExprPtr> operands{Handle(call->args_[1]), Handle(call->args_[2]),
                                          view == storage_.write_views.end() ? destination : view->second};
      if (call->args_.size() == 3) {
        return Operation("buffer.matmul_acc", operands, call->span_, matrix_kwargs);
      }
      // init_cond overwrites instead of accumulating. A literal selects one
      // form; a runtime predicate selects between both explicit writes.
      const auto& init = call->args_[3];
      std::optional<bool> literal;
      if (auto value = As<ConstInt>(init)) literal = value->value_ != 0;
      if (auto value = As<ConstBool>(init)) literal = value->value_;
      if (literal) {
        return Operation(*literal ? "buffer.matmul" : "buffer.matmul_acc", operands, call->span_,
                         matrix_kwargs);
      }
      auto branch = [&](const std::string& op_name) {
        return std::make_shared<ControlFlowBody>(
            std::vector<StmtPtr>{Operation(op_name, operands, call->span_, matrix_kwargs)},
            std::vector<ExprPtr>{}, call->span_);
      };
      return std::make_shared<IfStmt>(VisitExpr(init), branch("buffer.matmul"), branch("buffer.matmul_acc"),
                                      std::vector<VarPtr>{}, call->span_);
    }
    if (IsOp(call, "tile.move")) {
      CHECK_SPAN(!call->HasKwarg("pre_quant") && !GetFixpipeScalarOperand(call), call->span_)
          << "LowerTileToBuffer: scalar FIXPIPE moves require a Buffer transfer recipe";
      INTERNAL_CHECK_SPAN(result && !call->args_.empty(), call->span_)
          << "Internal error: tile.move requires a source and a result";
      auto source = Handle(call->args_[0]);
      auto target = Handle(result);
      return source == target ? Empty(call->span_) : Operation("buffer.copy", {source, target}, call->span_);
    }
    CHECK_SPAN(false, call->span_) << "LowerTileToBuffer: no conversion recipe for '" << call->op_->name_
                                   << "'";
    return Empty(call->span_);
  }

  std::unordered_set<const Call*> pipe_alloc_calls_;
  std::unordered_map<const Var*, VarPtr> peer_addr_vars_;
  std::unordered_map<const Var*, VarPtr> peer_reserves_;
  std::unordered_map<const Var*, VarPtr> peer_borrows_;
  std::map<int, VarPtr> receive_reserves_;
  const StorageIndex& storage_;
  bool guarded_valid_;
  std::unordered_map<const Var*, CallPtr> window_recipes_;
  std::unordered_map<const Var*, std::pair<CallPtr, VarPtr>> deferred_windows_;
  std::map<std::pair<const Var*, uint64_t>, std::vector<std::pair<ExprPtr, VarPtr>>> slot_handles_;
  std::map<std::pair<const Var*, int64_t>, VarPtr> preloaded_slot_handles_;
  std::vector<StmtPtr> slot_definitions_;
  std::unordered_map<const Var*, VarPtr> use_windows_;
  std::vector<StmtPtr> use_definitions_;
  const LocalAccumulatorIndex* local_accumulators_;
  BufferIndexedAnalysis indexed_;
  BufferTupleResults tuples_;
  std::unordered_map<const Stmt*, std::vector<StmtPtr>> local_definitions_;
  std::unordered_map<const Var*, VarPtr> window_handles_;
  std::unordered_map<const Var*, std::pair<VarPtr, MakeTuplePtr>> window_origins_;
  YieldContext* yield_context_ = nullptr;
  // Input SSA uses distinct identities for branch-local definitions. Retaining
  // their mappings is linear and avoids copying the outer map at each region.
  std::unordered_map<const Var*, ExprPtr> tensor_aliases_;
  const std::unordered_set<const Call*>& proven_non_empty_;
};

ProgramPtr TransformProgram(const ProgramPtr& program) {
  const auto* context = PassContext::Current();
  auto& verifiers = PropertyVerifierRegistry::GetInstance();
  std::vector<FunctionPtr> selected;
  for (const auto& [global, function] : program->functions_) {
    if (IsInCoreType(function->func_type_) && IsBufferIRSelected(function)) selected.push_back(function);
  }
  if (selected.empty()) return program;
  verifiers.VerifyOrThrow({IRProperty::NoNestedCalls},
                          std::make_shared<Program>(selected, program->name_, program->span_));
  verifiers.VerifyOrThrow({IRProperty::TileStorageLegalized}, program);
  if (!context || context->GetMemoryPlanner() != MemoryPlanner::PtoAS) {
    verifiers.VerifyOrThrow({IRProperty::TileStorageAllocated}, program);
  }
  std::vector<FunctionPtr> functions;
  functions.reserve(program->functions_.size());
  std::shared_ptr<scalar_offset_facts::ScalarOffsetFactStore> facts;
  for (const auto& [global, function] : program->functions_) {
    if (!IsInCoreType(function->func_type_) || function->ir_stage_ == FunctionIRStage::Buffer ||
        !IsBufferIRSelected(function)) {
      functions.push_back(function);
      continue;
    }
    const auto proven_non_empty = CollectProvenNonEmptyAccesses(function, program, facts);
    for (const auto& param : function->params_) {
      CHECK_SPAN(!As<TileType>(param->GetType()), param->span_)
          << "LowerTileToBuffer: device Tile parameters require the Buffer helper ABI recipe";
    }
    const auto planner = GetFunctionMemoryPlanner(function);
    StorageIndex storage(planner);
    storage.VisitStmt(function->body_);
    storage.Finalize(function);
    std::optional<LocalAccumulatorIndex> local_accumulators;
    if (planner == MemoryPlanner::PtoAS) {
      local_accumulators.emplace(function->body_);
      local_accumulators->VisitStmt(function->body_);
    }
    TileToBufferMutator mutator(storage, function->GetAttr<bool>(kAttrBufferIrSelected, false),
                                local_accumulators ? &*local_accumulators : nullptr, function->body_,
                                proven_non_empty);
    auto lowered = std::make_shared<Function>(*function);
    lowered->body_ = mutator.VisitStmt(function->body_);
    lowered->ir_stage_ = FunctionIRStage::Buffer;
    // Guard bodies are newly constructed and are not revisited by the mutator.
    functions.push_back(NormalizeStmtStructure(lowered));
  }
  auto result = std::make_shared<Program>(functions, program->name_, program->span_);
  verifiers.VerifyOrThrow({IRProperty::BufferIR}, result);
  return result;
}

}  // namespace

namespace pass {

Pass LowerTileToBuffer() {
  return CreateProgramPass(TransformProgram, "LowerTileToBuffer", kLowerTileToBufferProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
