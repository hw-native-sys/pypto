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
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/buffer_ir_selection.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_memref_utils.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/transforms/utils/memory_footprint.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/reserve_buffer_utils.h"
#include "pypto/ir/transforms/utils/reserved_mat.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

namespace {

using MemRefWithSpace = std::pair<MemRefPtr, MemorySpace>;
// ReserveBufferBaseMap / ReservedEndBySpace / ResolveReserveBufferBases now live in the shared
// reserve_buffer_utils.h so AllocateMemoryAddr and MemoryReuse resolve the reserved region identically.

/// Whether `resolution` holds one of the automatic cross-core pipe rings, i.e.
/// whether `pl.cross_core_slot(slot_num=N)` can actually move these bytes.
///
/// Matched EXACTLY, not by suffix. BuildAutomaticPipeSetup mints the ring's name as
/// BuildPipeBufferName(<mixed kernel name>, dir) while ExpandMixedKernel names the
/// halves "<mixed kernel name>_aic" / "_aiv", so the expected names are
/// reconstructible from this function's own name. That precision matters because
/// `pl.reserve_buffer` takes an arbitrary name: a hand-authored
/// "scratch_v2c_slot_buffer" would pass a suffix test and then be pointed at a knob
/// that cannot resize it.
bool HasCrossCorePipeRing(const ReserveBufferResolution& resolution, const std::string& func_name) {
  auto strip_suffix = [&func_name](const std::string& suffix) -> std::string {
    if (func_name.size() <= suffix.size()) return "";
    if (func_name.compare(func_name.size() - suffix.size(), suffix.size(), suffix) != 0) return "";
    return func_name.substr(0, func_name.size() - suffix.size());
  };
  std::vector<std::string> expected;
  for (const auto& kernel : {strip_suffix("_aic"), strip_suffix("_aiv")}) {
    if (kernel.empty()) continue;
    expected.push_back(cross_core_pipe::BuildPipeBufferName(kernel, core_affinity::PipeDirection::C2V));
    expected.push_back(cross_core_pipe::BuildPipeBufferName(kernel, core_affinity::PipeDirection::V2C));
  }
  if (expected.empty()) return false;
  for (const auto& [call, base] : resolution.resolved_bases) {
    if (!call) continue;
    const auto name = call->GetKwarg<std::string>("name", "");
    if (std::find(expected.begin(), expected.end(), name) != expected.end()) return true;
  }
  return false;
}

/// The "the first N bytes ... are reserved" clause appended to a capacity-overflow
/// message, or empty when `space` pays for no reserve buffer.
///
/// A reserve_buffer is NOT a MemRef: every tile is allocated *above* it, so it is
/// counted in the footprint yet is invisible in the per-tile accounting an author can
/// inspect. On a cube/vector boundary carrying a large tile the automatic pipe ring is
/// routinely most of the overflow, so name those bytes — and the knob for them, but
/// only when the buffer really is a pipe ring.
///
/// The figure is `reserved_end_by_space`: the aligned max-END that tiles are placed
/// above, which is exactly the quantity charged to this overflow. It is deliberately
/// NOT worded as "bytes the buffers occupy" — an explicitly based buffer
/// (`base=0x1000, size=4096`) or an alignment gap makes the floor exceed the summed
/// buffer sizes, so the wording states the floor.
///
/// Shared by the in-pass capacity CHECK and the AllocatedMemoryAddr verifier so the two
/// explain the same overflow identically. Which of them a given compile hits depends on
/// configuration (the pass CHECK is skipped under memory_planner=PTOAS, which skips the
/// pass), so the wording must not live in only one of them.
std::string ReservedBytesNote(const ReserveBufferResolution& resolution, MemorySpace space,
                              const std::string& func_name) {
  const auto& ends = resolution.reserved_end_by_space;
  auto it = ends.find(space);
  if (it == ends.end() || it->second == 0) return "";
  std::string note = ". The first " + std::to_string(it->second) +
                     " bytes of that space are reserved by system.reserve_buffer, so tiles are "
                     "allocated above them";
  if (HasCrossCorePipeRing(resolution, func_name)) {
    note +=
        " — this is the cross-core pipe ring. Lower its depth with "
        "optimizations=[pl.cross_core_slot(slot_num=N)] on the enclosing pl.at(...), or shrink the "
        "tile that crosses the cube/vector boundary";
  }
  return note;
}

void CheckSpaceCapacity(const FunctionPtr& func, const ReserveBufferResolution& resolution, MemorySpace space,
                        uint64_t used) {
  if (!backend::BackendConfig::IsConfigured()) return;
  const auto limit = backend::GetBackend()->GetMemSize(space);
  CHECK_SPAN(limit == 0 || used <= limit, func->span_)
      << MemorySpaceToString(space) << " buffer usage (" << used << " bytes) exceeds platform limit ("
      << limit << " bytes)" << ReservedBytesNote(resolution, space, func->name_);
}

class StripPipelineMembershipMutator : public IRMutator {
 public:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto visited = IRMutator::VisitExpr_(op);
    auto call = As<Call>(visited);
    if (!call || (!call->HasAttr(kPipelineMembershipAttr) && !call->HasAttr(kPipelineOriginsAttr))) {
      return visited;
    }
    auto attrs = StripAttr(StripAttr(call->attrs_, kPipelineMembershipAttr), kPipelineOriginsAttr);
    return std::make_shared<Call>(call->op_, call->args_, call->kwargs_, std::move(attrs), call->GetType(),
                                  call->span_);
  }
};

bool IsUnusedAllocStmt(const StmtPtr& stmt, const std::set<const Var*>& used_bases) {
  const auto assign = As<AssignStmt>(stmt);
  const auto call = assign ? As<Call>(assign->value_) : nullptr;
  return call && (IsOp(call, "tile.alloc") || IsOp(call, "tensor.alloc")) &&
         used_bases.count(assign->var_.get()) == 0;
}

StmtPtr RemoveUnusedAllocStatements(const StmtPtr& body) {
  const auto used_bases = memref_collectors::CollectUsedBasePtrs(body);
  const auto sequence = As<SeqStmts>(body);
  if (!sequence) return body;

  std::vector<StmtPtr> retained;
  retained.reserve(sequence->stmts_.size());
  for (const StmtPtr& statement : sequence->stmts_) {
    if (!IsUnusedAllocStmt(statement, used_bases)) retained.push_back(statement);
  }
  return retained.size() == sequence->stmts_.size() ? body
                                                    : SeqStmts::Flatten(std::move(retained), body->span_);
}

// Mutator to update MemRef addresses in IR (both variable types and alloc statements)
class MemRefUpdateMutator : public IRMutator {
 public:
  explicit MemRefUpdateMutator(const std::vector<std::pair<const MemRef*, MemRefPtr>>& memref_pairs,
                               ReserveBufferBaseMap reserve_buffer_bases)
      : reserve_buffer_bases_(std::move(reserve_buffer_bases)) {
    for (const auto& [old_ptr, new_memref] : memref_pairs) {
      memref_map_[old_ptr] = new_memref;
    }
  }

  ExprPtr VisitExpr_(const VarPtr& op) override {
    // Check if already remapped (same old pointer seen again).
    auto it = var_remap_.find(op.get());
    if (it != var_remap_.end()) {
      return it->second;
    }
    TypePtr new_type = UpdateTypeMemRef(op->GetType());
    if (new_type != op->GetType()) {
      auto new_var = std::make_shared<Var>(op->name_hint_, new_type, op->span_);
      var_remap_[op.get()] = new_var;
      return new_var;
    }
    return op;
  }

  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    // Check if already remapped.
    auto it = var_remap_.find(op.get());
    if (it != var_remap_.end()) {
      return it->second;
    }
    auto new_init = VisitExpr(op->initValue_);
    TypePtr new_type = UpdateTypeMemRef(op->GetType());

    if (new_init != op->initValue_ || new_type != op->GetType()) {
      auto new_iter_arg = std::make_shared<IterArg>(op->name_hint_, new_type, new_init, op->span_);
      var_remap_[op.get()] = new_iter_arg;
      return new_iter_arg;
    }
    return op;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    // tile.alloc statements now have Ptr LHS (not MemRef), so no special handling needed.
    // Just fall through to the default mutator which updates types via UpdateTypeMemRef.
    return IRMutator::VisitStmt_(op);
  }

 private:
  std::unordered_map<const MemRef*, MemRefPtr> memref_map_;
  std::unordered_map<const Expr*, ExprPtr> var_remap_;
  ReserveBufferBaseMap reserve_buffer_bases_;

  ExprPtr VisitExpr_(const CallPtr& op) override {
    // The shared rewriter preserves completion_mode when scratch addresses
    // change, remaps Var-valued attributes and updates register writebacks.
    auto call = As<Call>(IRMutator::VisitExpr_(op));
    auto base_it = reserve_buffer_bases_.find(op.get());
    if (base_it == reserve_buffer_bases_.end()) return call;

    const int resolved_base = static_cast<int>(base_it->second);
    if (call->GetKwarg<int>("base", -1) == resolved_base) return call;
    auto updated = MutableCopy(call);
    for (auto& [key, value] : updated->kwargs_) {
      if (key == "base") {
        value = resolved_base;
        return updated;
      }
    }
    updated->kwargs_.emplace_back("base", resolved_base);
    return updated;
  }

  TypePtr UpdateTypeMemRef(const TypePtr& type) {
    auto memref = GetTypeMemRef(type);
    auto new_memref = memref;
    if (memref.has_value()) {
      auto it = memref_map_.find(memref.value().get());
      if (it != memref_map_.end()) {
        new_memref = it->second;
      }
    }
    return CloneTypeWithMemRefAndRemapExprs(type, new_memref,
                                            [this](const ExprPtr& expr) { return VisitExpr(expr); });
  }
};

/// Allocation statement metadata gathered across a function body.
///
/// InitMemRef clears `is_pinned_` on resolved MemRefs and may size multi-slot
/// or cross-core shared allocations larger than any single local member MemRef.
/// The alloc statement is therefore the single record of total capacity, memory
/// space, cross-core `shared_id`, and `is_remote` proxy ownership.
struct AllocMetadata {
  std::map<const Var*, uint64_t> pinned_sizes;
  std::map<const Var*, uint64_t> alloc_sizes;
  std::map<const Var*, MemorySpace> alloc_spaces;
  std::map<const Var*, Span> alloc_spans;
  std::map<const Var*, std::string> shared_ids;
  std::set<const Var*> remote_bases;
};

class AllocMetadataCollector : public IRVisitor {
 public:
  AllocMetadata metadata;

  void VisitStmt_(const AssignStmtPtr& op) override {
    auto [assign, call] = MatchAllocStmt(op);
    if (call && assign && assign->var_) {
      const Var* base = assign->var_.get();
      metadata.alloc_spans.emplace(base, op->span_);

      // CreateAllocStatement builds `alloc(memory_space, size)`.
      if (!call->args_.empty()) {
        if (auto const_space = As<ConstInt>(call->args_[0]); const_space && const_space->value_ >= 0) {
          metadata.alloc_spaces.emplace(base, static_cast<MemorySpace>(const_space->value_));
        }
      }

      uint64_t size = 0;
      if (call->args_.size() >= 2) {
        if (auto const_size = As<ConstInt>(call->args_[1]); const_size && const_size->value_ > 0) {
          size = static_cast<uint64_t>(const_size->value_);
          metadata.alloc_sizes.emplace(base, size);
        }
      }

      if (GetPinnedAllocBase(op)) {
        // Absent or non-constant pinned size falls back to member sizes (0 = no floor).
        metadata.pinned_sizes.emplace(base, size);
      }
      if (auto shared_id = GetSharedAllocId(op)) {
        metadata.shared_ids.emplace(base, std::move(*shared_id));
      }
      if (GetRemoteAllocBase(op)) {
        metadata.remote_bases.insert(base);
      }
    }
    IRVisitor::VisitStmt_(op);
  }
};

/// Scalar Vars assigned exactly once, and to a constant, anywhere in a body.
///
/// InitMemRef normalizes constant origins before creating new MemRefs. Explicitly
/// initialized or imported IR may still carry named constants in view offsets
/// (`r0 * 4`), so address assignment also folds those relative offsets defensively.
class ConstantScalarCollector : public IRVisitor {
 public:
  std::unordered_map<const Var*, ExprPtr> constants;

  void VisitStmt_(const AssignStmtPtr& op) override {
    const Var* var = op->var_.get();
    if (++assignment_counts_[var] > 1) {
      constants.erase(var);  // not single-assignment: no one value to fold
    } else if (As<ScalarType>(op->var_->GetType()) && As<ConstInt>(op->value_)) {
      constants.emplace(var, op->value_);
    }
    IRVisitor::VisitStmt_(op);
  }

 private:
  std::unordered_map<const Var*, size_t> assignment_counts_;
};

/// Every MemRef's offset relative to its buffer, with the body's scalar constants folded in.
///
/// Resolve compile-time address dependencies even for explicitly initialized or
/// imported IR that did not pass through InitMemRef's constant normalization.
/// The lookup table preserves MemRef identity while turning a named constant
/// offset into a concrete address. An offset that still names a runtime value
/// (a loop variable or scalar parameter) stays symbolic.
RelativeMemRefOffsets FoldRelativeMemRefOffsets(const std::vector<MemRefWithSpace>& memrefs,
                                                const StmtPtr& body) {
  ConstantScalarCollector collector;
  collector.VisitStmt(body);
  arith::Analyzer analyzer;
  RelativeMemRefOffsets relative_offsets;
  for (const auto& [memref, memory_space] : memrefs) {
    static_cast<void>(memory_space);
    ExprPtr offset = memref->byte_offset_;
    if (offset && !As<ConstInt>(offset) && !collector.constants.empty()) {
      offset = transform_utils::Substitute(offset, collector.constants);
      if (auto folded = As<ConstInt>(analyzer.Simplify(offset))) offset = folded;
    }
    relative_offsets.emplace(memref.get(), std::move(offset));
  }
  return relative_offsets;
}

/// Sort by byte_offset (ascending order) so alloc statements are in address order.
///
/// Comparing by offset only when *both* sides are constant, and by name
/// otherwise, is not a strict weak ordering once dynamic offsets are reachable:
/// with A=(name "z", offset 0), B=(name "a", offset 1) and C=(name "m", dynamic),
/// A < B by offset and B < C by name, yet A < C is false — and a non-transitive
/// comparator makes std::sort undefined behaviour. A declared allocation's
/// runtime slot index, or a view's symbolic slice offset, makes that case reachable.
///
/// Ordering on one total key instead: constants first in address order, then
/// dynamic addresses by name. `name_hint_` breaks ties among equal offsets so
/// the result is deterministic (two MemRefs of one base group can share an
/// offset, e.g. a view over its parent).
void SortMemRefPairs(std::vector<std::pair<const MemRef*, MemRefPtr>>& memref_pairs) {
  std::sort(memref_pairs.begin(), memref_pairs.end(),
            [](const std::pair<const MemRef*, MemRefPtr>& a, const std::pair<const MemRef*, MemRefPtr>& b) {
              auto off_a = std::dynamic_pointer_cast<const ConstInt>(a.second->byte_offset_);
              auto off_b = std::dynamic_pointer_cast<const ConstInt>(b.second->byte_offset_);
              if (static_cast<bool>(off_a) != static_cast<bool>(off_b)) {
                return static_cast<bool>(off_a);  // constants before dynamic
              }
              if (off_a && off_b && off_a->value_ != off_b->value_) {
                return off_a->value_ < off_b->value_;
              }
              return a.second->name_hint_ < b.second->name_hint_;
            });
}

/**
 * @brief Allocate memory addresses using the given allocation policy
 *
 * MemRefs sharing the same ``base_`` Ptr are co-located in a single bumped
 * slot sized by the largest member.size_ in the group.  This handles view
 * MemRefs (e.g. produced by ``tile.slice``) — every view physically aliases
 * its parent allocation, so they should share one address slot rather than
 * each consuming size_ bytes of fresh L1.
 *
 * ``reserved_alloc_sizes`` retains the full capacity of author-declared and
 * compiler-created multi-slot allocations. Individual member MemRefs only name
 * one window; retaining capacity does not pin a compiler-created allocation.
 *
 * ``relative_offsets`` holds each MemRef's offset within its buffer; see
 * FoldRelativeMemRefOffsets.
 *
 * When ``out_base_addrs`` is non-null, it records the assigned physical base
 * address for each placed ``base_`` Ptr — including buffers whose members only
 * carry dynamic offsets and therefore have no constant ``byte_offset_`` after
 * rebasing.
 */
std::vector<std::pair<const MemRef*, MemRefPtr>> AllocateMemoryAddresses(
    const std::vector<MemRefWithSpace>& memrefs, const ReserveBufferResolution& reserve_resolution,
    const MemoryAllocatorPolicy& policy, const std::map<const Var*, uint64_t>& reserved_alloc_sizes,
    const RelativeMemRefOffsets& relative_offsets, const std::set<const Var*>& mx_bases,
    const FunctionPtr& func, std::map<const Var*, uint64_t>* out_base_addrs = nullptr,
    const std::set<const Var*>& shared_mat_owner_bases = {}) {
  const ReservedEndBySpace& reserved_end_by_space = reserve_resolution.reserved_end_by_space;
  // A reservation contributes to the footprint even when no private MemRef
  // follows it. In that case the initial cursor is already the high-water mark.
  std::unordered_map<MemorySpace, std::vector<MemRefPtr>> space_to_memrefs;
  for (const auto& entry : reserved_end_by_space) {
    space_to_memrefs.try_emplace(entry.first);
  }
  for (const auto& [memref, memory_space] : memrefs) {
    space_to_memrefs[memory_space].push_back(memref);
  }

  // Create new MemRefs with allocated addresses for each memory space
  std::vector<std::pair<const MemRef*, MemRefPtr>> memref_pairs;

  for (auto& [space, refs] : space_to_memrefs) {
    if (!policy.ShouldAllocate(space)) {
      continue;
    }

    policy.OrderMemRefs(refs);

    // Group MemRefs by base_ Ptr identity.  base_order preserves the policy's
    // sort order via the first MemRef that introduces each base.
    std::map<const Var*, std::vector<MemRefPtr>> base_groups;
    std::vector<const Var*> base_order;
    for (const auto& ref : refs) {
      const Var* base_key = ref->base_.get();
      auto inserted = base_groups.try_emplace(base_key);
      if (inserted.second) base_order.push_back(base_key);
      inserted.first->second.push_back(ref);
    }

    // The ordering + alignment bump walk lives in SpaceFootprint, shared with MemoryReuse's
    // capacity fit check so the two footprints are identical by construction (#1475).
    uint64_t reserved_start = 0;
    auto reserved_it = reserved_end_by_space.find(space);
    if (reserved_it != reserved_end_by_space.end()) {
      reserved_start = reserved_it->second;
    }
    SpaceFootprint footprint(space, policy, reserved_start);
    auto buffer_capacity = [&](const Var* base_key) {
      const auto& group = base_groups.at(base_key);
      // Slot size = max member.size_. The root MemRef (byte_offset == 0) is
      // sized to the full alloc; views are sub-regions and never exceed it.
      uint64_t slot_size = 0;
      for (const auto& ref : group) {
        INTERNAL_CHECK_SPAN(ref->size_ > 0, ref->span_)
            << "AllocateMemoryAddr encountered zero-sized MemRef '" << ref->name_hint_
            << "'. InitMemRef should reject dynamic or invalid allocation shapes before address assignment.";
        slot_size = std::max(slot_size, static_cast<uint64_t>(ref->size_));
      }
      // Preserve the full multi-slot capacity even for reusable compiler pools.
      // Ordinary single-slot allocations retain their existing sizing behavior.
      uint64_t buffer_size = slot_size;
      auto declared_size = reserved_alloc_sizes.find(base_key);
      if (declared_size != reserved_alloc_sizes.end()) {
        buffer_size = std::max(buffer_size, declared_size->second);
      }
      return buffer_size;
    };
    auto allocation_key = [&](const Var* key) {
      uint64_t align = mx_bases.count(key) ? kMxFp8OperandAlignment : uint64_t{1};
      if (shared_mat_owner_bases.count(key) != 0) {
        align = std::max(align, CrossCoreBaseAlignment(MemorySpace::Mat));
      }
      return std::make_pair(align, buffer_capacity(key));
    };
    for (const auto& placement : SpaceFootprint::OrderBuffers(base_order, allocation_key)) {
      const Var* base_key = base_order[placement.index];
      const auto& group = base_groups.at(base_key);
      // Reserve this base-group's physical buffer; base_addr is where its members land.
      const uint64_t base_addr = footprint.OpenBuffer(placement.size, placement.alignment);
      if (out_base_addrs != nullptr) {
        (*out_base_addrs)[base_key] = base_addr;
      }

      // Bump the whole group to `current_addr`, then preserve each member's
      // own offset within the slot: new byte_offset = base_addr + old offset.
      //
      // InitMemRef already records each view's relative offset (parent offset +
      // the view op's byte offset, see ShareMemRefFrom).  The root MemRef has
      // offset 0, so it lands on base_addr; a ``tile.slice`` view at row k lands
      // on base_addr + k*row_stride.  Codegen reads ``pto.alloc_tile`` addr 1:1
      // from this address, so a reshape-of-slice chain — whose result inherits
      // the slice's offset but does NOT go through ``pto.subview`` — gets the
      // correct per-view address instead of collapsing onto the parent base
      // (issue #1510).  Pure ``tile.slice`` codegen is unaffected: it still
      // derives the offset from the slice op's own operands off the root base.
      //
      // The offset is kept even when it is symbolic, for every base — see
      // MakeAbsoluteMemRefAddress.
      for (const auto& old_memref : group) {
        // NOTE: MemRef is identity-bearing — each result must get a fresh
        // unique_id_, so build it via the explicit constructor (MutableCopy is
        // static_assert-forbidden for Var/MemRef).
        auto new_memref = std::make_shared<MemRef>(
            old_memref->name_hint_, old_memref->base_,
            MakeAbsoluteMemRefAddress(base_addr, old_memref, relative_offsets), old_memref->size_,
            old_memref->span_, old_memref->is_pinned_, old_memref->slot_count_, old_memref->slot_index_,
            old_memref->declared_space_, old_memref->scope_, old_memref->slot_bytes_);
        memref_pairs.emplace_back(old_memref.get(), new_memref);
      }
    }

    // Capacity is checked HERE because this is the only place the number is exact.
    // The footprint is built from each buffer's true reserved size, so it counts a
    // declared allocation's unbound slots and does not depend on any tile's address
    // being constant. Reconstructing it downstream from the addressed tiles cannot
    // do either: a slot nobody binds leaves no MemRef to see, and a runtime slot
    // index leaves no constant to add up.
    CheckSpaceCapacity(func, reserve_resolution, space, footprint.HighWater());
  }

  SortMemRefPairs(memref_pairs);
  return memref_pairs;
}

std::vector<std::pair<const MemRef*, MemRefPtr>> PlanWithDsaRP(
    const FunctionPtr& func, const MemoryAllocatorPolicy& policy,
    const ReserveBufferResolution& reserve_resolution, const std::vector<MemRefWithSpace>& memrefs,
    const RelativeMemRefOffsets& relative_offsets, std::map<const Var*, uint64_t>* out_base_addrs) {
  // DSA-RP requires valid reserved ranges as input and only builds pools for
  // live intervals. Validate every reservation before the empty-plan return.
  const auto& reserved_end_by_space = reserve_resolution.reserved_end_by_space;
  for (const auto& [space, end] : reserved_end_by_space) {
    CheckSpaceCapacity(func, reserve_resolution, space, end);
  }
  const dsa_adapter::AllocationPlan allocation_plan = dsa_adapter::BuildDsaAllocationPlan(func);
  if (allocation_plan.intervals.empty()) return {};

  std::unordered_map<MemorySpace, uint64_t> pool_caps;
  const backend::Backend* active_backend =
      backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr;
  if (active_backend != nullptr) {
    for (const LifetimeInterval& lifetime : allocation_plan.intervals) {
      if (pool_caps.count(lifetime.memory_space) != 0) continue;
      const uint64_t capacity = active_backend->GetMemSize(lifetime.memory_space);
      if (capacity > 0) pool_caps[lifetime.memory_space] = capacity;
    }
  }

  const dsa_adapter::PreparedProblem prepared = dsa_adapter::BuildProblem(
      func, allocation_plan, policy, reserved_end_by_space, pool_caps, active_backend);
  if (prepared.strict_problem.buffers.empty()) return {};

  const dsa::CanonicalGreedySolver solver;
  dsa::DsaProblem solved_problem = prepared.strict_problem;
  dsa::DsaResult result = solver.Solve(solved_problem);
  if ((result.status == dsa::SolveStatus::kNoFit || result.status == dsa::SolveStatus::kSearchExhausted) &&
      !prepared.pipeline_pairs.empty()) {
    solved_problem = dsa_adapter::RelaxPipelineIntent(prepared);
    result = solver.Solve(solved_problem);
  }

  INTERNAL_CHECK_SPAN(result.status != dsa::SolveStatus::kInvalidProblem, func->span_)
      << "DSA-RP constructed or produced invalid state for '" << func->name_ << "'"
      << (result.diagnostics.empty() ? std::string() : ": " + result.diagnostics.front());
  CHECK_SPAN(result.status == dsa::SolveStatus::kFeasible, func->span_)
      << "DSA-RP could not find a placement for '" << func->name_ << "' within the on-chip memory capacities"
      << (result.diagnostics.empty() ? std::string() : ": " + result.diagnostics.front());
  INTERNAL_CHECK_SPAN(result.solution.has_value(), func->span_)
      << "DSA-RP reported a feasible result without a placement";

  // Revalidate at the compiler boundary even though the in-tree solver
  // validates its own incumbent. This keeps writeback independent of solver
  // bookkeeping and catches future solver implementations that violate the
  // shared solution contract.
  const std::vector<std::string> validation = dsa::ValidateSolution(solved_problem, *result.solution);
  INTERNAL_CHECK_SPAN(validation.empty(), func->span_)
      << "Independent validation rejected DSA-RP placement for '" << func->name_
      << "': " << validation.front();

  const size_t active_pipeline_pairs =
      dsa::CountOverlappingPairs(prepared.strict_problem, *result.solution, prepared.pipeline_pairs);
  if (active_pipeline_pairs != 0) {
    std::ostringstream message;
    message << "DSA-RP's bounded strict search did not retain all software-pipeline buffer "
               "separations for '"
            << func->name_ << "'; " << active_pipeline_pairs << " of " << prepared.pipeline_pairs.size()
            << " relaxed pair(s) reuse physical storage. Pipeline overlap may be reduced.";
    EmitDiagnostics({Diagnostic(DiagnosticSeverity::PerfHint, "AllocateMemoryAddr", 0, "PH-DSA-001",
                                message.str(), func->span_)},
                    "AllocateMemoryAddr");
  }

  return dsa_adapter::BuildMemRefReplacements(prepared, *result.solution, memrefs, policy, relative_offsets,
                                              out_base_addrs);
}

std::map<const Var*, uint64_t> BuildReservedSizes(const std::vector<MemRefWithSpace>& memrefs,
                                                  const AllocMetadata& alloc_meta) {
  auto reserved_sizes = alloc_meta.pinned_sizes;
  // Multi-slot compiler pools also reserve more than a single member window;
  // their full capacity survives reuse without acquiring pinned ownership.
  for (const auto& [memory, space] : memrefs) {
    static_cast<void>(space);
    if (memory->slot_count_ <= 1) continue;
    const auto capacity = alloc_meta.alloc_sizes.find(memory->base_.get());
    if (capacity != alloc_meta.alloc_sizes.end()) {
      reserved_sizes[memory->base_.get()] = capacity->second;
    }
  }
  // Single-slot cross-core owner allocations may be sized larger than any
  // local member (e.g. from a peer kernel or slot_bytes), so honor their
  // alloc statement capacity even if pinned metadata were absent.
  for (const auto& [base, shared_id] : alloc_meta.shared_ids) {
    static_cast<void>(shared_id);
    if (alloc_meta.remote_bases.count(base) > 0) continue;
    const auto capacity = alloc_meta.alloc_sizes.find(base);
    if (capacity != alloc_meta.alloc_sizes.end()) {
      auto& reserved = reserved_sizes[base];
      reserved = std::max(reserved, capacity->second);
    }
  }
  return reserved_sizes;
}

struct SharedOwnerInfo {
  uint64_t base_addr = 0;
  uint64_t total_size = 0;
  uint64_t slot_size = 0;
  uint64_t slot_count = 1;
  MemorySpace space = MemorySpace::DDR;
  std::string owner_func;
};

struct PreparedFunctionAllocation {
  GlobalVarPtr gv;
  FunctionPtr func;
  MemoryPlanner planner = MemoryPlanner::PyPTO;
  ReserveBufferResolution reserve_resolution;
  RelativeMemRefOffsets relative_offsets;
  AllocMetadata alloc_meta;
  std::vector<std::pair<const MemRef*, MemRefPtr>> local_memref_pairs;
  std::vector<MemRefWithSpace> remote_memrefs;
};

Span AllocSpanOr(const AllocMetadata& alloc_meta, const Var* base, const Span& fallback) {
  auto it = alloc_meta.alloc_spans.find(base);
  return it != alloc_meta.alloc_spans.end() ? it->second : fallback;
}

/**
 * @brief Allocate real memory addresses across the program in two phases.
 *
 * Phase 1 (independent owner solving): solve each eligible InCore-variant
 * function's local allocations in isolation — excluding `is_remote=True` proxy
 * MemRefs so they are neither placed in nor charged to the remote core's SRAM —
 * and publish every non-remote `shared_id` owner's physical base address.
 *
 * Phase 2 (one-way group backfill): rebase each remote proxy MemRef onto its
 * resolved owner's physical base address plus its own relative offset, mutate
 * every modified function once, and preserve deterministic address ordering.
 */
ProgramPtr TransformAllocateMemoryAddrProgram(const ProgramPtr& program) {
  if (!program) return program;

  std::map<std::string, SharedOwnerInfo> resolved_shared;
  std::vector<PreparedFunctionAllocation> prepared;
  prepared.reserve(program->functions_.size());

  // Phase 1: independent per-function placement and owner publication.
  // `program->functions_` is ordered by GlobalVar name for determinism.
  for (const auto& [gv, func] : program->functions_) {
    // Only InCore-variant functions use reserve_buffer / tile memory allocation.
    // Spmd, Group, Orchestration, and Opaque functions do not have on-chip tile buffers.
    if (!func || !IsInCoreType(func->func_type_)) continue;

    BufferIRFunctionScope buffer_scope(func);
    const auto planner = GetFunctionMemoryPlanner(func);
    if (planner == MemoryPlanner::PtoAS) continue;

    // Obtain the allocation policy from the backend (or fall back to the default).
    auto policy = backend::BackendConfig::IsConfigured()
                      ? backend::GetBackend()->CreateMemoryAllocatorPolicy()
                      : std::make_unique<DefaultMemoryAllocatorPolicy>();
    INTERNAL_CHECK_SPAN(policy, func->span_) << "Backend::CreateMemoryAllocatorPolicy() returned null";

    auto reserve_resolution = ResolveReserveBufferBases(func, *policy);
    auto memrefs = memref_collectors::CollectMemRefsWithSpace(func->body_);
    const auto reserved = cross_core_pipe::CollectReservedMatBases(func->body_);
    memrefs.erase(std::remove_if(memrefs.begin(), memrefs.end(),
                                 [&](const auto& entry) { return reserved.count(entry.first->base_.get()); }),
                  memrefs.end());
    RelativeMemRefOffsets relative_offsets = FoldRelativeMemRefOffsets(memrefs, func->body_);

    AllocMetadataCollector meta_collector;
    meta_collector.VisitStmt(func->body_);
    AllocMetadata alloc_meta = std::move(meta_collector.metadata);

    std::vector<MemRefWithSpace> local_memrefs;
    std::vector<MemRefWithSpace> remote_memrefs;
    local_memrefs.reserve(memrefs.size());
    for (const auto& entry : memrefs) {
      if (alloc_meta.remote_bases.count(entry.first->base_.get()) > 0) {
        remote_memrefs.push_back(entry);
      } else {
        local_memrefs.push_back(entry);
      }
    }

    std::vector<std::pair<const MemRef*, MemRefPtr>> local_memref_pairs;
    std::map<const Var*, uint64_t> owner_base_addrs;
    if (planner == MemoryPlanner::DsaRP) {
      local_memref_pairs = PlanWithDsaRP(func, *policy, reserve_resolution, local_memrefs, relative_offsets,
                                         &owner_base_addrs);
    } else {
      const auto shared_mat_owner_bases = CollectSharedMatOwnerBases(func->body_);
      const auto reserved_sizes = BuildReservedSizes(local_memrefs, alloc_meta);
      local_memref_pairs = AllocateMemoryAddresses(
          local_memrefs, reserve_resolution, *policy, reserved_sizes, relative_offsets,
          memref_collectors::CollectMxFp8Bases(func->body_), func, &owner_base_addrs, shared_mat_owner_bases);
    }

    // Index local member slot counts by base only when this function owns shared allocs.
    std::map<const Var*, std::pair<uint64_t, MemorySpace>> owner_member_info;
    if (!alloc_meta.shared_ids.empty()) {
      for (const auto& [memref, space] : local_memrefs) {
        const Var* base = memref->base_.get();
        if (alloc_meta.shared_ids.count(base) == 0 || alloc_meta.remote_bases.count(base) > 0) continue;
        auto [it, inserted] = owner_member_info.emplace(base, std::make_pair(memref->slot_count_, space));
        if (!inserted) {
          INTERNAL_CHECK_SPAN(it->second.first == memref->slot_count_, memref->span_)
              << "Internal error: inconsistent slot_count across owner MemRefs for '" << memref->name_hint_
              << "' in function '" << func->name_ << "'";
          INTERNAL_CHECK_SPAN(it->second.second == space, memref->span_)
              << "Internal error: inconsistent memory space across owner MemRefs for '" << memref->name_hint_
              << "' in function '" << func->name_ << "'";
        }
      }
    }

    for (const auto& [base, shared_id] : alloc_meta.shared_ids) {
      if (alloc_meta.remote_bases.count(base) > 0) continue;
      const Span alloc_span = AllocSpanOr(alloc_meta, base, func->span_);

      const auto addr_it = owner_base_addrs.find(base);
      CHECK_SPAN(addr_it != owner_base_addrs.end(), alloc_span)
          << "Shared owner allocation for shared_id '" << shared_id << "' in function '" << func->name_
          << "' has no local MemRef references and was not assigned a physical base address";

      const auto size_it = alloc_meta.alloc_sizes.find(base);
      INTERNAL_CHECK_SPAN(size_it != alloc_meta.alloc_sizes.end() && size_it->second > 0, alloc_span)
          << "Internal error: shared owner allocation for shared_id '" << shared_id << "' in function '"
          << func->name_ << "' is missing a positive constant byte size";

      const auto space_it = alloc_meta.alloc_spaces.find(base);
      INTERNAL_CHECK_SPAN(space_it != alloc_meta.alloc_spaces.end(), alloc_span)
          << "Internal error: shared owner allocation for shared_id '" << shared_id << "' in function '"
          << func->name_ << "' is missing a constant memory space";

      uint64_t slot_count = 1;
      auto member_it = owner_member_info.find(base);
      if (member_it != owner_member_info.end()) {
        slot_count = member_it->second.first;
        INTERNAL_CHECK_SPAN(member_it->second.second == space_it->second, alloc_span)
            << "Internal error: shared owner allocation for shared_id '" << shared_id << "' in function '"
            << func->name_ << "' has conflicting alloc and MemRef memory spaces";
      }
      INTERNAL_CHECK_SPAN(slot_count > 0 && size_it->second % slot_count == 0, alloc_span)
          << "Internal error: shared owner allocation for shared_id '" << shared_id << "' in function '"
          << func->name_ << "' has total_size " << size_it->second << " not evenly divisible by slot_count "
          << slot_count;

      SharedOwnerInfo info;
      info.base_addr = addr_it->second;
      info.total_size = size_it->second;
      info.slot_count = slot_count;
      info.slot_size = size_it->second / slot_count;
      info.space = space_it->second;
      info.owner_func = func->name_;

      auto [inserted_it, inserted] = resolved_shared.emplace(shared_id, std::move(info));
      INTERNAL_CHECK_SPAN(inserted, alloc_span)
          << "Internal error: duplicate owner allocations for shared_id '" << shared_id << "' in functions '"
          << inserted_it->second.owner_func << "' and '" << func->name_ << "'";
    }

    prepared.push_back(PreparedFunctionAllocation{gv, func, planner, std::move(reserve_resolution),
                                                  std::move(relative_offsets), std::move(alloc_meta),
                                                  std::move(local_memref_pairs), std::move(remote_memrefs)});
  }

  // Phase 2: backfill remote proxy MemRefs from resolved owner base addresses.
  auto result = MutableCopy(program);
  bool program_changed = false;
  for (auto& state : prepared) {
    auto memref_pairs = std::move(state.local_memref_pairs);

    for (const auto& [old_memref, space] : state.remote_memrefs) {
      const Var* base = old_memref->base_.get();
      const Span alloc_span = AllocSpanOr(state.alloc_meta, base, old_memref->span_);

      const auto id_it = state.alloc_meta.shared_ids.find(base);
      INTERNAL_CHECK_SPAN(id_it != state.alloc_meta.shared_ids.end() && !id_it->second.empty(), alloc_span)
          << "Internal error: remote MemRef '" << old_memref->name_hint_ << "' in function '"
          << state.func->name_ << "' is missing a non-empty shared_id";

      const auto owner_it = resolved_shared.find(id_it->second);
      INTERNAL_CHECK_SPAN(owner_it != resolved_shared.end(), alloc_span)
          << "Internal error: remote MemRef '" << old_memref->name_hint_ << "' in function '"
          << state.func->name_ << "' references unresolved shared_id '" << id_it->second
          << "' (missing owner or mixed memory planner)";
      const SharedOwnerInfo& owner = owner_it->second;

      INTERNAL_CHECK_SPAN(owner.space == space, old_memref->span_)
          << "Internal error: remote MemRef '" << old_memref->name_hint_ << "' (shared_id='" << id_it->second
          << "') has space " << MemorySpaceToString(space) << " but owner in '" << owner.owner_func
          << "' has space " << MemorySpaceToString(owner.space);

      const auto size_it = state.alloc_meta.alloc_sizes.find(base);
      INTERNAL_CHECK_SPAN(
          size_it != state.alloc_meta.alloc_sizes.end() && size_it->second == owner.total_size,
          old_memref->span_)
          << "Internal error: remote alloc for shared_id '" << id_it->second << "' in function '"
          << state.func->name_ << "' has total_size mismatch with owner in '" << owner.owner_func << "'";

      INTERNAL_CHECK_SPAN(old_memref->slot_count_ == owner.slot_count, old_memref->span_)
          << "Internal error: remote MemRef '" << old_memref->name_hint_ << "' (shared_id='" << id_it->second
          << "') has slot_count " << old_memref->slot_count_ << " but owner in '" << owner.owner_func
          << "' has slot_count " << owner.slot_count;

      INTERNAL_CHECK_SPAN(old_memref->size_ <= owner.slot_size, old_memref->span_)
          << "Internal error: remote MemRef '" << old_memref->name_hint_ << "' (shared_id='" << id_it->second
          << "') size " << old_memref->size_ << " exceeds owner slot_size " << owner.slot_size;

      auto new_memref = std::make_shared<MemRef>(
          old_memref->name_hint_, old_memref->base_,
          MakeAbsoluteMemRefAddress(owner.base_addr, old_memref, state.relative_offsets), old_memref->size_,
          old_memref->span_, old_memref->is_pinned_, old_memref->slot_count_, old_memref->slot_index_,
          old_memref->declared_space_, old_memref->scope_, old_memref->slot_bytes_);
      memref_pairs.emplace_back(old_memref.get(), std::move(new_memref));
    }

    if (!state.remote_memrefs.empty()) {
      SortMemRefPairs(memref_pairs);
    }

    if (memref_pairs.empty() && state.reserve_resolution.resolved_bases.empty()) {
      continue;
    }

    // Update all MemRef references, alloc statements, and reserve_buffer bases in the IR.
    MemRefUpdateMutator mutator(memref_pairs, std::move(state.reserve_resolution.resolved_bases));

    std::vector<VarPtr> new_params;
    for (const auto& param : state.func->params_) {
      auto new_param_expr = mutator.VisitExpr(param);
      auto new_param = std::dynamic_pointer_cast<const Var>(new_param_expr);
      INTERNAL_CHECK_SPAN(new_param, param->span_) << "Failed to cast mutated param to Var";
      new_params.push_back(new_param);
    }

    auto new_body = mutator.VisitStmt(state.func->body_);
    if (state.planner == MemoryPlanner::DsaRP) {
      // DSA-RP consumed the transient stage provenance while constructing its
      // strict pipeline separations. The legacy planner strips the same
      // attribute at the end of MemoryReuse.
      new_body = StripPipelineMembershipMutator().VisitStmt(new_body);
      // MaterializeSemanticAliases can make the producer's original allocation
      // unreachable. MemoryReuse normally removes those declarations, but
      // DSA-RP deliberately skips that pass.
      new_body = RemoveUnusedAllocStatements(new_body);
    }

    auto new_func = MutableCopy(state.func);
    new_func->params_ = std::move(new_params);
    new_func->body_ = std::move(new_body);
    result->functions_[state.gv] = std::move(new_func);
    program_changed = true;
  }

  return program_changed ? result : program;
}

}  // namespace

// Factory function
namespace pass {
Pass AllocateMemoryAddr() {
  return CreateProgramPass(TransformAllocateMemoryAddrProgram, "AllocateMemoryAddr",
                           kAllocateMemoryAddrProperties);
}
}  // namespace pass

// ============================================================================
// AllocatedMemoryAddr property verifier
// ============================================================================

namespace {

/**
 * @brief Collects non-DDR MemRefs and checks address validity.
 *
 * Records diagnostics for MemRefs whose address is still -1 (unallocated).
 * Also tracks the high-water mark (addr + size) per memory space so the
 * caller can compare against platform buffer limits.
 */
class AllocatedMemoryAddrVerifier : public IRVisitor {
 public:
  AllocatedMemoryAddrVerifier(std::vector<Diagnostic>& diagnostics, const StmtPtr& body,
                              const std::set<const Var*>& remote_bases)
      : diagnostics_(diagnostics),
        reserved_(cross_core_pipe::CollectReservedMatBases(body)),
        remote_bases_(remote_bases) {}

  void VisitVarLike_(const VarPtr& op) override {
    if (!op || !op->GetType()) return;
    auto tile_type = As<TileType>(op->GetType());
    if (tile_type && tile_type->memref_.has_value()) {
      auto memory_space = tile_type->GetMemorySpace();
      INTERNAL_CHECK_SPAN(memory_space.has_value(), op->span_)
          << "TileType with MemRef must have memory_space for address verification";
      if (reserved_.count((*tile_type->memref_)->base_.get())) return;
      CheckMemRefAddr(tile_type->memref_.value(), *memory_space, op->name_hint_, op->span_);
    }
  }

  [[nodiscard]] const std::unordered_map<MemorySpace, uint64_t>& GetHighWaterMarks() const {
    return high_water_;
  }

 private:
  std::vector<Diagnostic>& diagnostics_;
  std::set<const Var*> reserved_;
  const std::set<const Var*>& remote_bases_;
  std::set<const MemRef*> seen_;
  std::unordered_map<MemorySpace, uint64_t> high_water_;

  void CheckMemRefAddr(const MemRefPtr& memref, MemorySpace memory_space, const std::string& var_name,
                       const Span& span) {
    if (memory_space == MemorySpace::DDR) return;
    if (!seen_.insert(memref.get()).second) return;

    // An address may legitimately be an expression: a declared allocation's runtime
    // slot index becomes `base_addr + index * slot_size`, and a view whose slice
    // offset is a scalar Var becomes `base_addr + offset`; codegen lowers either into
    // the tile's address assignment. What the property requires is that an address
    // was *assigned* — a null offset, or a negative constant, means it was not.
    if (!memref->byte_offset_) {
      diagnostics_.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 0,
                                "MemRef for variable '" + var_name + "' in " +
                                    MemorySpaceToString(memory_space) + " has no address allocated",
                                span);
      return;
    }
    auto const_offset = std::dynamic_pointer_cast<const ConstInt>(memref->byte_offset_);
    if (const_offset && const_offset->value_ < 0) {
      diagnostics_.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 0,
                                "MemRef for variable '" + var_name + "' in " +
                                    MemorySpaceToString(memory_space) + " has a negative address (" +
                                    std::to_string(const_offset->value_) + ")",
                                span);
      return;
    }
    if (memref->slot_index_.has_value() && *memref->slot_index_) {
      if (auto const_idx = transform_utils::EvalConstInt(*memref->slot_index_)) {
        if (*const_idx < 0 || static_cast<uint64_t>(*const_idx) >= memref->slot_count_) {
          diagnostics_.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 0,
                                    "MemRef for variable '" + var_name + "' has out-of-range slot index " +
                                        std::to_string(*const_idx) + " for " +
                                        std::to_string(memref->slot_count_) + " slot(s)",
                                    span);
          return;
        }
      }
    }
    // High-water tracking needs a concrete address. A dynamic one is bounded by
    // the whole allocation it points into — a declared allocation, or the parent a
    // view slices — which its own root MemRef already accounts for, so skipping it
    // here cannot under-report the space's footprint.
    if (!const_offset) return;
    // Remote cross-core proxy MemRefs alias the peer core's physical SRAM; still
    // validate that they received a non-negative address above, but do not charge
    // them against this core's local space limit.
    if (memref->base_ && remote_bases_.count(memref->base_.get()) > 0) return;

    uint64_t end = static_cast<uint64_t>(const_offset->value_) + memref->size_;
    auto& hw = high_water_[memory_space];
    if (end > hw) hw = end;
  }
};

struct CrossCoreAllocEntry {
  FunctionPtr func;
  const Var* base = nullptr;
  MemorySpace space = MemorySpace::DDR;
  bool has_space = false;
  uint64_t total_size = 0;
  bool has_size = false;
  Span span = Span::unknown();
};

struct BaseMemRefRecord {
  MemRefPtr memref;
  Span span;
};

/// Collect unique MemRefs bound to a targeted set of allocation bases.
/// Invoked only when the program actually contains cross-core alloc metadata.
class SharedMemRefCollector : public IRVisitor {
 public:
  explicit SharedMemRefCollector(const std::set<const Var*>& target_bases) : target_bases_(target_bases) {}

  std::map<const Var*, std::vector<BaseMemRefRecord>> by_base;

  void VisitVarLike_(const VarPtr& op) override {
    if (!op || !op->GetType()) return;
    auto tile_type = As<TileType>(op->GetType());
    if (!tile_type || !tile_type->memref_.has_value() || !*tile_type->memref_) return;
    const MemRefPtr& memref = *tile_type->memref_;
    if (!memref->base_ || target_bases_.count(memref->base_.get()) == 0) return;
    if (!seen_.insert(memref.get()).second) return;
    by_base[memref->base_.get()].push_back({memref, op->span_});
  }

 private:
  const std::set<const Var*>& target_bases_;
  std::set<const MemRef*> seen_;
};

/// Recover a buffer's exact physical base address from a resolved MemRef only
/// when no unknown sub-offset can be folded into `byte_offset_`:
///   - `Add(ConstInt(base), rel)` produced by MakeAbsoluteMemRefAddress.
///   - `ConstInt(addr)` covering a whole single-slot allocation.
///   - `ConstInt(addr)` covering a whole static slot `k` (`addr - k * slot_size`).
/// Partial views return nullopt with an empty error string so callers never emit
/// false positives on valid sub-slot slices.
std::optional<uint64_t> TryRecoverExactBaseAddr(const MemRefPtr& memref, uint64_t total_size,
                                                std::string* out_error = nullptr) {
  if (!memref || !memref->byte_offset_) return std::nullopt;
  if (auto add = As<Add>(memref->byte_offset_)) {
    if (auto lhs = As<ConstInt>(add->left_); lhs && lhs->value_ >= 0) {
      return static_cast<uint64_t>(lhs->value_);
    }
    return std::nullopt;
  }
  auto const_addr = As<ConstInt>(memref->byte_offset_);
  if (!const_addr || const_addr->value_ < 0) return std::nullopt;
  const uint64_t addr = static_cast<uint64_t>(const_addr->value_);
  if (memref->slot_count_ == 1 && memref->size_ == total_size) {
    return addr;
  }
  if (memref->slot_count_ == 0 || total_size % memref->slot_count_ != 0) {
    return std::nullopt;
  }
  const uint64_t slot_size = total_size / memref->slot_count_;
  if (memref->size_ != slot_size || !memref->slot_index_.has_value()) {
    return std::nullopt;
  }
  auto const_idx = transform_utils::EvalConstInt(*memref->slot_index_);
  if (!const_idx) return std::nullopt;
  if (*const_idx < 0 || static_cast<uint64_t>(*const_idx) >= memref->slot_count_) {
    if (out_error != nullptr) {
      *out_error = "slot index " + std::to_string(*const_idx) + " is out of range for " +
                   std::to_string(memref->slot_count_) + " slot(s)";
    }
    return std::nullopt;
  }
  const uint64_t slot_offset = static_cast<uint64_t>(*const_idx) * slot_size;
  if (addr < slot_offset) {
    if (out_error != nullptr) {
      *out_error = "resolved address " + std::to_string(addr) + " is smaller than slot " +
                   std::to_string(*const_idx) + " offset " + std::to_string(slot_offset);
    }
    return std::nullopt;
  }
  return addr - slot_offset;
}

void CheckMemRefWithinBounds(const MemRefPtr& memref, const Span& span, uint64_t owner_base,
                             uint64_t total_size, const std::string& shared_id, const std::string& role,
                             std::vector<Diagnostic>& diagnostics) {
  auto const_addr = As<ConstInt>(memref->byte_offset_);
  if (!const_addr || const_addr->value_ < 0) return;
  const uint64_t addr = static_cast<uint64_t>(const_addr->value_);
  const bool in_whole = addr >= owner_base && (addr - owner_base) <= total_size &&
                        memref->size_ <= total_size - (addr - owner_base);
  if (!in_whole) {
    diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                             "Cross-core " + role + " MemRef '" + memref->name_hint_ + "' (shared_id='" +
                                 shared_id + "') range [" + std::to_string(addr) + ", " +
                                 std::to_string(addr) + "+" + std::to_string(memref->size_) +
                                 ") escapes owner allocation [" + std::to_string(owner_base) + ", " +
                                 std::to_string(owner_base) + "+" + std::to_string(total_size) + ")",
                             span);
    return;
  }
  if (!memref->slot_index_.has_value() || memref->slot_count_ == 0 || total_size % memref->slot_count_ != 0) {
    return;
  }
  auto const_idx = transform_utils::EvalConstInt(*memref->slot_index_);
  if (!const_idx || *const_idx < 0 || static_cast<uint64_t>(*const_idx) >= memref->slot_count_) return;
  const uint64_t slot_size = total_size / memref->slot_count_;
  const uint64_t slot_offset = static_cast<uint64_t>(*const_idx) * slot_size;
  const uint64_t rel = addr - owner_base;
  const bool in_slot = rel >= slot_offset && (rel - slot_offset) <= slot_size &&
                       memref->size_ <= slot_size - (rel - slot_offset);
  if (!in_slot) {
    diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                             "Cross-core " + role + " MemRef '" + memref->name_hint_ + "' (shared_id='" +
                                 shared_id + "') escapes slot " + std::to_string(*const_idx) +
                                 " relative bounds [" + std::to_string(slot_offset) + ", " +
                                 std::to_string(slot_offset) + "+" + std::to_string(slot_size) +
                                 ") from owner base " + std::to_string(owner_base),
                             span);
  }
}

// Both planners start after the highest aligned reservation, including gaps.
// Use the same boundary for verification and resolve it once per owner kernel.
using ReserveEndCache = std::unordered_map<const Function*, ReservedEndBySpace>;

void CheckOwnerReservation(const CrossCoreAllocEntry& owner, const std::string& shared_id, uint64_t base,
                           const backend::Backend* backend, ReserveEndCache& cache,
                           std::vector<Diagnostic>& diagnostics) {
  if (!IsInCoreType(owner.func->func_type_)) return;
  auto [it, inserted] = cache.try_emplace(owner.func.get());
  if (inserted) {
    auto policy =
        backend ? backend->CreateMemoryAllocatorPolicy() : std::make_unique<DefaultMemoryAllocatorPolicy>();
    INTERNAL_CHECK_SPAN(policy, owner.func->span_) << "Backend::CreateMemoryAllocatorPolicy() returned null";
    it->second = ResolveReserveBufferBases(owner.func, *policy).reserved_end_by_space;
  }
  auto end = it->second.find(owner.space);
  if (end != it->second.end() && base < end->second) {
    diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                             "Cross-core owner allocation '" + shared_id + "' in '" + owner.func->name_ +
                                 "' starts at " + std::to_string(base) + " before the reserved end " +
                                 std::to_string(end->second),
                             owner.span);
  }
}

void VerifyCrossCoreAllocations(const ProgramPtr& program,
                                const std::unordered_map<const Function*, AllocMetadata>& func_alloc_meta,
                                const backend::Backend* be, std::vector<Diagnostic>& diagnostics) {
  std::map<std::string, std::vector<CrossCoreAllocEntry>> owners_by_id;
  std::map<std::string, std::vector<CrossCoreAllocEntry>> remotes_by_id;
  std::set<std::string> all_shared_ids;
  std::unordered_map<const Function*, std::map<const Var*, std::vector<BaseMemRefRecord>>>
      func_shared_memrefs;

  for (const auto& [gv, func] : program->functions_) {
    static_cast<void>(gv);
    if (!func || !func->body_) continue;
    auto meta_it = func_alloc_meta.find(func.get());
    if (meta_it == func_alloc_meta.end()) continue;
    const AllocMetadata& meta = meta_it->second;

    std::set<const Var*> target_bases;
    for (const Var* base : meta.remote_bases) {
      if (meta.shared_ids.count(base) == 0) {
        diagnostics.emplace_back(
            DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
            "Function '" + func->name_ + "': remote allocation is missing a non-empty shared_id",
            AllocSpanOr(meta, base, func->span_));
      }
    }
    for (const auto& [base, shared_id] : meta.shared_ids) {
      target_bases.insert(base);
      all_shared_ids.insert(shared_id);

      auto space_it = meta.alloc_spaces.find(base);
      auto size_it = meta.alloc_sizes.find(base);
      CrossCoreAllocEntry entry{
          func,
          base,
          space_it != meta.alloc_spaces.end() ? space_it->second : MemorySpace::DDR,
          space_it != meta.alloc_spaces.end(),
          size_it != meta.alloc_sizes.end() ? size_it->second : 0,
          size_it != meta.alloc_sizes.end(),
          AllocSpanOr(meta, base, func->span_),
      };
      if (meta.remote_bases.count(base) > 0) {
        remotes_by_id[shared_id].push_back(std::move(entry));
      } else {
        owners_by_id[shared_id].push_back(std::move(entry));
      }
    }

    if (!target_bases.empty()) {
      SharedMemRefCollector collector(target_bases);
      collector.VisitStmt(func->body_);
      func_shared_memrefs.emplace(func.get(), std::move(collector.by_base));
    }
  }

  ReserveEndCache reserve_cache;
  const std::vector<BaseMemRefRecord> empty_records;
  auto records_for = [&](const CrossCoreAllocEntry& entry) -> const std::vector<BaseMemRefRecord>& {
    auto fit = func_shared_memrefs.find(entry.func.get());
    if (fit == func_shared_memrefs.end()) return empty_records;
    auto bit = fit->second.find(entry.base);
    return bit == fit->second.end() ? empty_records : bit->second;
  };

  for (const std::string& shared_id : all_shared_ids) {
    const auto owners_it = owners_by_id.find(shared_id);
    const auto remotes_it = remotes_by_id.find(shared_id);
    const size_t owner_count = owners_it != owners_by_id.end() ? owners_it->second.size() : 0;
    if (owner_count == 0) {
      const Span span = (remotes_it != remotes_by_id.end() && !remotes_it->second.empty())
                            ? remotes_it->second.front().span
                            : Span::unknown();
      diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                               "Cross-core shared_id '" + shared_id + "' has no owner allocation", span);
      continue;
    }
    if (owner_count > 1) {
      std::string funcs;
      for (size_t i = 0; i < owners_it->second.size(); ++i) {
        if (i > 0) funcs += ", ";
        funcs += "'" + owners_it->second[i].func->name_ + "'";
      }
      diagnostics.emplace_back(
          DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
          "Cross-core shared_id '" + shared_id + "' has multiple owner allocations in " + funcs,
          owners_it->second.front().span);
      continue;
    }

    const CrossCoreAllocEntry& owner = owners_it->second.front();
    if (!owner.has_space || !owner.has_size) {
      diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                               "Cross-core owner allocation (shared_id='" + shared_id + "') in '" +
                                   owner.func->name_ + "' is missing constant space or positive size",
                               owner.span);
      continue;
    }

    const auto& owner_records = records_for(owner);
    std::optional<uint64_t> owner_base;
    bool owner_base_ambiguous = false;
    std::optional<uint64_t> owner_slot_count;
    for (const auto& rec : owner_records) {
      if (!owner_slot_count.has_value()) owner_slot_count = rec.memref->slot_count_;
      std::string err;
      auto recovered = TryRecoverExactBaseAddr(rec.memref, owner.total_size, &err);
      if (!err.empty()) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                 "Cross-core owner MemRef '" + rec.memref->name_hint_ + "' (shared_id='" +
                                     shared_id + "') has invalid offset: " + err,
                                 rec.span);
        owner_base_ambiguous = true;
        continue;
      }
      if (!recovered.has_value()) continue;
      if (!owner_base.has_value()) {
        owner_base = recovered;
      } else if (*owner_base != *recovered) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                 "Cross-core owner MemRefs for shared_id '" + shared_id +
                                     "' disagree on base address (" + std::to_string(*owner_base) + " vs " +
                                     std::to_string(*recovered) + ")",
                                 rec.span);
        owner_base_ambiguous = true;
      }
    }

    if (owner_base.has_value() && !owner_base_ambiguous) {
      if (owner.space == MemorySpace::Mat && *owner_base % CrossCoreBaseAlignment(MemorySpace::Mat) != 0) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                 "Cross-core Mat owner allocation (shared_id='" + shared_id + "') in '" +
                                     owner.func->name_ + "' has base address " + std::to_string(*owner_base) +
                                     ", which is not aligned to " +
                                     std::to_string(CrossCoreBaseAlignment(MemorySpace::Mat)) + " bytes",
                                 owner.span);
      }
      for (const auto& rec : owner_records) {
        CheckMemRefWithinBounds(rec.memref, rec.span, *owner_base, owner.total_size, shared_id, "owner",
                                diagnostics);
      }
      CheckOwnerReservation(owner, shared_id, *owner_base, be, reserve_cache, diagnostics);
    }
    // Note: when every owner MemRef is a partial sub-offset view, owner_base
    // cannot be recovered without original relative offsets, so owner/peer
    // base-equality and reserve-overlap checks are conservatively skipped.

    if (remotes_it == remotes_by_id.end() || remotes_it->second.empty()) {
      diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                               "Cross-core shared_id '" + shared_id + "' in owner '" + owner.func->name_ +
                                   "' has no matching remote allocation",
                               owner.span);
      continue;
    }
    for (const CrossCoreAllocEntry& remote : remotes_it->second) {
      bool metadata_ok = true;
      if (!remote.has_space || remote.space != owner.space) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                 "Cross-core remote allocation (shared_id='" + shared_id + "') in '" +
                                     remote.func->name_ + "' has memory space mismatch with owner in '" +
                                     owner.func->name_ + "'",
                                 remote.span);
        metadata_ok = false;
      }
      if (!remote.has_size || remote.total_size != owner.total_size) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                 "Cross-core remote allocation (shared_id='" + shared_id + "') in '" +
                                     remote.func->name_ + "' has total_size mismatch with owner in '" +
                                     owner.func->name_ + "'",
                                 remote.span);
        metadata_ok = false;
      }
      if (!metadata_ok) continue;

      for (const auto& rec : records_for(remote)) {
        if (owner_slot_count.has_value() && rec.memref->slot_count_ != *owner_slot_count) {
          diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                   "Cross-core remote MemRef '" + rec.memref->name_hint_ + "' (shared_id='" +
                                       shared_id + "') has slot_count " +
                                       std::to_string(rec.memref->slot_count_) + " but owner has " +
                                       std::to_string(*owner_slot_count),
                                   rec.span);
          continue;
        }
        if (!owner_base.has_value() || owner_base_ambiguous) continue;
        std::string err;
        auto remote_base = TryRecoverExactBaseAddr(rec.memref, owner.total_size, &err);
        if (!err.empty()) {
          diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                   "Cross-core remote MemRef '" + rec.memref->name_hint_ + "' (shared_id='" +
                                       shared_id + "') has invalid offset: " + err,
                                   rec.span);
          continue;
        }
        if (remote_base.has_value() && *remote_base != *owner_base) {
          diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                   "Cross-core remote MemRef '" + rec.memref->name_hint_ + "' (shared_id='" +
                                       shared_id + "') resolved base " + std::to_string(*remote_base) +
                                       " does not match owner base " + std::to_string(*owner_base),
                                   rec.span);
        }
        CheckMemRefWithinBounds(rec.memref, rec.span, *owner_base, owner.total_size, shared_id, "remote",
                                diagnostics);
      }
    }
  }
}

void VerifyGroupUnownedSpaces(const ProgramPtr& program,
                              const std::unordered_map<const Function*, AllocMetadata>& func_alloc_meta,
                              std::vector<Diagnostic>& diagnostics) {
  auto check_callee = [&](const FunctionPtr& group_func, const std::string& callee_name) {
    const FunctionPtr callee = program->GetFunction(callee_name);
    if (!callee) return;
    auto meta_it = func_alloc_meta.find(callee.get());
    if (meta_it == func_alloc_meta.end()) return;
    const AllocMetadata& meta = meta_it->second;
    for (const auto& [base, space] : meta.alloc_spaces) {
      if (!IsUnownedOnChipSpace(callee->func_type_, space) || meta.remote_bases.count(base) > 0) continue;
      diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                               "Group '" + group_func->name_ + "' callee '" + callee->name_ + "' (" +
                                   FunctionTypeToString(callee->func_type_) + ") contains non-remote " +
                                   MemorySpaceToString(space) +
                                   " tile.alloc; unowned SRAM must be marked is_remote=True",
                               AllocSpanOr(meta, base, callee->span_));
    }
  };

  for (const auto& [gv, func] : program->functions_) {
    static_cast<void>(gv);
    if (!func || func->func_type_ != FunctionType::Group || !func->body_) continue;
    const GroupCalleeInfo callees = FindGroupCallees(func, program);
    if (callees.aic_name.empty() || callees.aiv_name.empty()) continue;
    check_callee(func, callees.aic_name);
    check_callee(func, callees.aiv_name);
  }
}

}  // namespace

class AllocatedMemoryAddrPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "AllocatedMemoryAddr"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;

    const backend::Backend* be = backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr;
    std::unordered_map<const Function*, AllocMetadata> func_alloc_meta;
    bool has_cross_core_alloc = false;

    for (const auto& [gv, func] : program->functions_) {
      static_cast<void>(gv);
      if (!func || !func->body_) continue;

      AllocMetadataCollector meta_collector;
      meta_collector.VisitStmt(func->body_);
      if (!meta_collector.metadata.shared_ids.empty() || !meta_collector.metadata.remote_bases.empty()) {
        has_cross_core_alloc = true;
      }

      std::set<const Var*> param_bases;
      for (const auto& param : func->params_) {
        if (auto mr = GetTypeMemRef(param->GetType()); mr && *mr && (*mr)->base_) {
          param_bases.insert((*mr)->base_.get());
        }
      }
      for (const auto& [base, space] : meta_collector.metadata.alloc_spaces) {
        const auto owner = ForeignPrivateOwner(func->func_type_, space);
        if (param_bases.count(base) > 0 || !owner) continue;
        diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                 "Kernel '" + func->name_ + "' (" + FunctionTypeToString(func->func_type_) +
                                     ") contains " + MemorySpaceToString(space) + " tile.alloc; " +
                                     MemorySpaceToString(space) + " is private to " +
                                     FunctionTypeToString(*owner) + " kernels",
                                 AllocSpanOr(meta_collector.metadata, base, func->span_));
      }

      AllocatedMemoryAddrVerifier verifier(diagnostics, func->body_, meta_collector.metadata.remote_bases);
      verifier.VisitStmt(func->body_);
      func_alloc_meta.emplace(func.get(), std::move(meta_collector.metadata));

      if (!be) continue;

      // Resolved lazily and reused across spaces: only an overflow reads it, and that
      // path aborts the compile — so on every green build this costs nothing. Shares
      // ResolveReserveBufferBases with the transform half of this pass (see
      // reserve_buffer_utils.h, "the SINGLE source of truth"), so the attributed
      // bytes ARE the floor tiles were placed above, not an independent re-sum.
      std::optional<ReserveBufferResolution> reserved;

      for (const auto& [space, used] : verifier.GetHighWaterMarks()) {
        uint64_t limit = be->GetMemSize(space);
        if (limit == 0 || used <= limit) continue;
        std::string message = "Function '" + func->name_ + "': " + MemorySpaceToString(space) +
                              " buffer usage (" + std::to_string(used) + " bytes) exceeds platform limit (" +
                              std::to_string(limit) + " bytes)";
        if (!reserved.has_value()) {
          reserved.emplace();
          // Only InCore-variant functions carry reserve_buffer; the space resolution
          // inside is unreachable for the others (Group / Orchestration / Opaque).
          if (IsInCoreType(func->func_type_)) {
            auto policy = be->CreateMemoryAllocatorPolicy();
            INTERNAL_CHECK_SPAN(policy, func->span_)
                << "Internal error: Backend::CreateMemoryAllocatorPolicy() returned null";
            *reserved = ResolveReserveBufferBases(func, *policy);
          }
        }
        message += ReservedBytesNote(*reserved, space, func->name_);
        diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 1, message, func->span_);
      }
    }

    if (has_cross_core_alloc) {
      VerifyCrossCoreAllocations(program, func_alloc_meta, be, diagnostics);
    }
    VerifyGroupUnownedSpaces(program, func_alloc_meta, diagnostics);
  }
};

PropertyVerifierPtr CreateAllocatedMemoryAddrPropertyVerifier() {
  return std::make_shared<AllocatedMemoryAddrPropertyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
