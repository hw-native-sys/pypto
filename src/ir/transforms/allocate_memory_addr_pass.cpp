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
#include <limits>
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
#include "pypto/ir/transforms/utils/buffer_ir_selection.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_memref_utils.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/memory_footprint.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/reserved_mat.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/ir/transforms/utils/allocation_cleanup.h"

namespace pypto {
namespace ir {

namespace {

using MemRefWithSpace = std::pair<MemRefPtr, MemorySpace>;
// Each physical allocation has one byte address, shared by all MemRefs with its base Var.
using AllocationAddresses = std::unordered_map<const Var*, uint64_t>;
// Match IRMutator's substitution map so it can take ownership of the replacements.
using MemRefReplacements = std::unordered_map<const Expr*, ExprPtr>;
// Resolved physical byte addresses written back to owner FIFO/reserved-Mat tile.alloc `addr` kwargs.
using AllocAddrWritebacks = std::unordered_map<const Call*, uint64_t>;

/// Whether `live_roots` holds one of the automatic cross-core pipe rings, i.e.
/// whether `pl.cross_core_slot(slot_num=N)` can actually resize these bytes.
bool HasCrossCorePipeRing(const std::vector<memref_collectors::LiveAllocRoot>& live_roots, MemorySpace space,
                          const std::string& func_name) {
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
  for (const auto& root : live_roots) {
    if (root.is_remote || root.space != space || root.shared_id.empty()) continue;
    if (std::find(expected.begin(), expected.end(), root.shared_id) != expected.end()) return true;
  }
  return false;
}

/// Explain reserved cross-core FIFO / fixed-base bytes contributing to a capacity overflow.
std::string ReservedBytesNote(const std::vector<memref_collectors::LiveAllocRoot>& live_roots,
                              MemorySpace space, const FunctionPtr& func) {
  uint64_t reserved_bytes = 0;
  for (const auto& root : live_roots) {
    if (root.is_remote || root.space != space) continue;
    if (root.NeedsExplicitAddr() || root.fixed_base.has_value()) reserved_bytes += root.size;
  }
  if (reserved_bytes == 0) return "";
  std::string note = ". " + std::to_string(reserved_bytes) +
                     " bytes of that space are reserved by cross-core FIFO/pinned tile.alloc buffers";
  if (HasCrossCorePipeRing(live_roots, space, func->name_)) {
    note += " — this includes the cross-core pipe ring. Lower its depth with optimizations=[";
    note += func->HasAttr("local_slot_num") ? "pl.cross_core_slot(slot_num=M, local_slot_num=N)"
                                            : "pl.cross_core_slot(slot_num=N)";
    note += "] on the enclosing pl.at(...), or shrink the tile that crosses the cube/vector boundary";
  }
  return note;
}

std::string CapacityMessage(const FunctionPtr& func, MemorySpace space, uint64_t used, uint64_t limit,
                            const std::vector<memref_collectors::LiveAllocRoot>& live_roots) {
  return "Function '" + func->name_ + "': " + MemorySpaceToString(space) + " buffer usage (" +
         std::to_string(used) + " bytes) exceeds platform limit (" + std::to_string(limit) + " bytes)" +
         ReservedBytesNote(live_roots, space, func);
}

// Rewrite IR references to addressed MemRefs and stamp solved `addr` on owner FIFO/Mat tile.allocs.
class MemRefUpdateMutator : public IRMutator {
 public:
  explicit MemRefUpdateMutator(MemRefReplacements replacements, AllocAddrWritebacks alloc_addrs)
      : alloc_addrs_(std::move(alloc_addrs)) {
    var_remap_ = std::move(replacements);
  }

 private:
  AllocAddrWritebacks alloc_addrs_;

  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto visited = IRMutator::VisitExpr_(op);
    const auto it = alloc_addrs_.find(op.get());
    if (it == alloc_addrs_.end()) return visited;
    const auto call = As<Call>(visited);
    INTERNAL_CHECK_SPAN(call, op->span_) << "tile.alloc mutation must preserve the Call";
    INTERNAL_CHECK_SPAN(it->second <= static_cast<uint64_t>(std::numeric_limits<int>::max()), op->span_)
        << "Resolved tile.alloc addr out of int range: " << it->second;
    const int resolved_addr = static_cast<int>(it->second);
    if (call->HasKwarg("addr") && call->GetKwarg<int>("addr", -1) == resolved_addr) return visited;

    auto updated = MutableCopy(call);
    for (auto& [key, value] : updated->kwargs_) {
      if (key == "addr") {
        value = resolved_addr;
        return updated;
      }
    }
    updated->kwargs_.emplace_back("addr", resolved_addr);
    return updated;
  }
};

/// Allocation statement metadata gathered across a function body.
///
/// InitMemRef clears `is_pinned_` on resolved MemRefs and may size multi-slot
/// or cross-core shared allocations larger than any single local member MemRef.
/// The alloc statement is therefore the single record of total capacity, memory
/// space, cross-core `shared_id`, and `is_remote` proxy ownership.
struct AllocMetadata {
  std::set<const Var*> pinned_bases;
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

      if (call->args_.size() >= 2) {
        if (auto size = As<ConstInt>(call->args_[1]); size && size->value_ > 0) {
          metadata.alloc_sizes.emplace(base, static_cast<uint64_t>(size->value_));
        }
      }
      if (GetPinnedAllocBase(op)) metadata.pinned_bases.insert(base);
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

/**
 * @brief Plan PyPTO buffer addresses using the given allocation policy
 *
 * MemRefs sharing the same ``base_`` Ptr are co-located in a single bumped
 * slot sized by the largest member.size_ in the group.  This handles view
 * MemRefs (e.g. produced by ``tile.slice``) — every view physically aliases
 * its parent allocation, so they should share one address slot rather than
 * each consuming size_ bytes of fresh L1.
 *
 * The alloc statement retains the full capacity of author-declared and
 * compiler-created multi-slot allocations. Individual member MemRefs only
 * name one window. Retaining capacity does not pin a compiler-created allocation.
 */
AllocationAddresses PlanWithPyPTO(const FunctionPtr& func, const std::vector<MemRefWithSpace>& memrefs,
                                  const std::vector<memref_collectors::LiveAllocRoot>& live_roots,
                                  const MemoryAllocatorPolicy& policy, const AllocMetadata& meta) {
  const memref_collectors::BaseAlignment base_alignment(func->body_);

  std::unordered_map<MemorySpace, std::vector<memref_collectors::LiveAllocRoot>> fixed_roots_by_space;
  std::unordered_map<MemorySpace, std::vector<memref_collectors::LiveAllocRoot>> standalone_roots_by_space;
  std::unordered_map<MemorySpace, std::vector<MemRefPtr>> space_to_memrefs;
  for (const auto& root : live_roots) {
    if (root.is_remote || root.space == MemorySpace::DDR || !policy.ShouldAllocate(root.space) ||
        root.size == 0) {
      continue;
    }
    if (root.fixed_base.has_value()) {
      fixed_roots_by_space[root.space].push_back(root);
      space_to_memrefs.try_emplace(root.space);
    } else if (root.NeedsExplicitAddr() || root.pinned) {
      standalone_roots_by_space[root.space].push_back(root);
      space_to_memrefs.try_emplace(root.space);
    }
  }
  for (const auto& [memref, memory_space] : memrefs) {
    // Peer views participate in writeback only. Their owner pays for the allocation.
    if (!meta.remote_bases.count(memref->base_.get())) space_to_memrefs[memory_space].push_back(memref);
  }

  AllocationAddresses addresses;
  for (auto& [space, refs] : space_to_memrefs) {
    // The ordering + alignment + free-interval placement walk lives in SpaceFootprint,
    // shared with MemoryReuse's capacity fit check so both footprints match by construction.
    SpaceFootprint footprint(space, policy);
    std::set<const Var*> fixed_bases;
    if (const auto fit = fixed_roots_by_space.find(space); fit != fixed_roots_by_space.end()) {
      for (const auto& root : fit->second) {
        if (!root.fixed_base.has_value()) continue;
        const uint64_t base = *root.fixed_base;
        CHECK_SPAN(policy.AlignAddress(base, space) == base, root.span)
            << "Fixed allocation '" << root.base->name_hint_ << "' in " << MemorySpaceToString(space)
            << " has misaligned fixed_base=" << base;
        CHECK_SPAN(footprint.ReserveFixed(base, root.size), root.span)
            << "Overlapping fixed_base allocations in function '" << func->name_ << "' ("
            << MemorySpaceToString(space) << "): [" << base << ", "
            << policy.AlignAddress(base + root.size, space) << ")";
        const auto inserted = addresses.emplace(root.base, base);
        INTERNAL_CHECK_SPAN(inserted.second, root.span)
            << "PyPTO produced duplicate fixed placement for allocation base '" << root.base->name_hint_
            << "'";
        fixed_bases.insert(root.base);
      }
    }

    policy.OrderMemRefs(refs);

    // Keep the largest member of each base. Movable standalone owner roots (e.g.
    // FIFO rings / reserved Mat) appear first so deterministic low-address order
    // matches MemoryReuse's SpaceFootprint walk.
    std::unordered_map<const Var*, uint64_t> buffer_sizes;
    std::vector<const Var*> base_order;
    std::set<const Var*> ref_bases;
    for (const auto& ref : refs) ref_bases.insert(ref->base_.get());
    if (const auto sit = standalone_roots_by_space.find(space); sit != standalone_roots_by_space.end()) {
      for (const auto& root : sit->second) {
        if (ref_bases.count(root.base) != 0) continue;
        if (buffer_sizes.try_emplace(root.base, root.size).second) {
          base_order.push_back(root.base);
        }
      }
    }
    for (const auto& ref : refs) {
      INTERNAL_CHECK_SPAN(ref->size_ > 0, ref->span_)
          << "AllocateMemoryAddr encountered zero-sized MemRef '" << ref->name_hint_
          << "'. InitMemRef should reject dynamic or invalid allocation shapes before address assignment.";
      const auto* base = ref->base_.get();
      if (fixed_bases.count(base) != 0) continue;
      uint64_t size = ref->size_;
      // A peer may have a larger view, and unused slots still occupy their full extent.
      if (ref->slot_count_ > 1 || meta.pinned_bases.count(base) || meta.shared_ids.count(base)) {
        const auto capacity = meta.alloc_sizes.find(base);
        if (capacity != meta.alloc_sizes.end()) size = std::max(size, capacity->second);
      }
      auto [entry, inserted] = buffer_sizes.try_emplace(base, size);
      if (inserted) {
        base_order.push_back(base);
      } else {
        entry->second = std::max(entry->second, size);
      }
    }

    auto allocation_key = [&](const Var* base) {
      return std::make_pair(base_alignment(base), buffer_sizes.at(base));
    };
    for (const auto& placement : SpaceFootprint::OrderBuffers(base_order, allocation_key)) {
      const auto* base = base_order[placement.index];
      const uint64_t base_addr = footprint.OpenBuffer(placement.size, placement.alignment);
      const auto inserted = addresses.emplace(base, base_addr);
      INTERNAL_CHECK_SPAN(inserted.second, base->span_)
          << "PyPTO produced duplicate placement for allocation base '" << base->name_hint_ << "'";
    }

    // Capacity is checked HERE because this is the only place the number is exact.
    // The footprint is built from each buffer's full reserved size, so it counts a
    // declared allocation's unbound slots and does not depend on any tile's address
    // being constant. Reconstructing it downstream from the addressed tiles cannot
    // do either: a slot nobody binds leaves no MemRef to see, and a runtime slot
    // index leaves no constant to add up.
    if (backend::BackendConfig::IsConfigured()) {
      const uint64_t limit = backend::GetBackend()->GetMemSize(space);
      const uint64_t used = footprint.HighWater();
      CHECK_SPAN(limit == 0 || used <= limit, func->span_)
          << CapacityMessage(func, space, used, limit, live_roots);
    }
  }

  return addresses;
}

// Keep strict search and any pipeline relaxation local to this memory space.
// A tight Right allocation must never relax affordable Left stage pairs.
dsa::DsaSolution SolveDsaSpace(const FunctionPtr& func, MemorySpace space,
                               const dsa_adapter::PreparedProblem& prepared,
                               const std::vector<memref_collectors::LiveAllocRoot>& live_roots) {
  auto [result, relaxed, strict_status] = dsa_adapter::SolveWithPipelineIntent(prepared);

  CHECK_SPAN(result.status == dsa::SolveStatus::kFeasible, func->span_)
      << "DSA-RP could not find a placement for '" << func->name_ << "' within the "
      << MemorySpaceToString(space) << " capacity"
      << (result.diagnostics.empty() ? std::string() : ": " + result.diagnostics.front())
      << ReservedBytesNote(live_roots, space, func);
  INTERNAL_CHECK_SPAN(result.solution.has_value(), func->span_)
      << "DSA-RP reported a feasible result without a placement";

  // Revalidate at the compiler boundary even though the in-tree solver
  // validates its own incumbent. This keeps writeback independent of solver
  // bookkeeping and catches future solver implementations that violate the
  // shared solution contract.
  const auto& solved_problem = relaxed ? *relaxed : prepared.strict_problem;
  const std::vector<std::string> validation = dsa::ValidateSolution(solved_problem, *result.solution);
  INTERNAL_CHECK_SPAN(validation.empty(), func->span_)
      << "Independent validation rejected DSA-RP placement for '" << func->name_
      << "': " << validation.front();

  const size_t active_pipeline_pairs =
      relaxed ? dsa::CountOverlappingPairs(solved_problem, *result.solution, prepared.pipeline_pairs) : 0;
  if (active_pipeline_pairs != 0) {
    const size_t active_hazards =
        dsa::CountOverlappingPairs(solved_problem, *result.solution, prepared.pipeline_hazard_pairs);
    std::ostringstream message;
    message << (strict_status == dsa::SolveStatus::kNoFit
                    ? "DSA-RP proved that the requested pipeline separations cannot fit for '"
                    : "DSA-RP strict heuristics found no placement for '")
            << func->name_ << "' in " << MemorySpaceToString(space) << ". " << active_pipeline_pairs << " of "
            << prepared.pipeline_pairs.size() << " relaxed pair(s) reuse physical storage ("
            << prepared.pipeline_pairs.size() << " eligible, " << active_hazards
            << " overlaps with independent reuse-hazard evidence";
    message << ", relaxed pipeline groups ";
    const char* delimiter = "";
    for (int32_t group : prepared.pipeline_groups) {
      message << delimiter << group;
      delimiter = ", ";
    }
    message << "). Pipeline overlap may be reduced.";
    EmitDiagnostics({Diagnostic(DiagnosticSeverity::PerfHint, "AllocateMemoryAddr", 0, "PH-DSA-001",
                                message.str(), func->span_)},
                    "AllocateMemoryAddr");
  }

  return std::move(*result.solution);
}

AllocationAddresses PlanWithDsaRP(const FunctionPtr& func,
                                  const std::vector<memref_collectors::LiveAllocRoot>& live_roots,
                                  const MemoryAllocatorPolicy& policy) {
  const dsa_adapter::AllocationPlan allocation_plan = dsa_adapter::BuildDsaAllocationPlan(func);
  const bool has_fixed_root = std::any_of(live_roots.begin(), live_roots.end(), [&](const auto& root) {
    return !root.is_remote && root.fixed_base.has_value() && root.space != MemorySpace::DDR &&
           policy.ShouldAllocate(root.space) && root.size > 0;
  });
  if (allocation_plan.intervals.empty() && !has_fixed_root) return {};

  const backend::Backend* active_backend =
      backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr;
  const auto problems = dsa_adapter::BuildProblems(func, allocation_plan, policy, active_backend);
  AllocationAddresses addresses;
  for (const auto& root : live_roots) {
    if (root.is_remote || !root.fixed_base.has_value() || root.space == MemorySpace::DDR ||
        !policy.ShouldAllocate(root.space) || root.size == 0) {
      continue;
    }
    const auto inserted = addresses.emplace(root.base, *root.fixed_base);
    INTERNAL_CHECK_SPAN(inserted.second, root.span)
        << "DSA-RP produced duplicate fixed placement for allocation base '" << root.base->name_hint_ << "'";
  }
  for (const auto& [space, prepared] : problems) {
    if (prepared.strict_problem.Buffers().empty()) continue;
    const auto solution = SolveDsaSpace(func, space, prepared, live_roots);
    // Buffer IDs are local to the space. Translate each validated solution
    // before proceeding to the next space so writeback uses only IR identities.
    for (const auto& [base, id] : prepared.buffer_id_by_base) {
      const auto* address = solution.Find(id);
      INTERNAL_CHECK_SPAN(address != nullptr, base->span_)
          << "DSA-RP has no placement for buffer " << id << " in " << MemorySpaceToString(space);
      const auto inserted = addresses.emplace(base, *address);
      INTERNAL_CHECK_SPAN(inserted.second, base->span_)
          << "DSA-RP produced duplicate placement for allocation base '" << base->name_hint_ << "'";
    }
  }

  return addresses;
}

MemRefReplacements BuildMemRefReplacements(const AllocationAddresses& addresses,
                                           const std::vector<MemRefWithSpace>& memrefs,
                                           const RelativeMemRefOffsets& relative_offsets) {
  MemRefReplacements replacements;
  replacements.reserve(memrefs.size());
  for (const auto& [old_memref, memory_space] : memrefs) {
    const auto address = addresses.find(old_memref->base_.get());
    INTERNAL_CHECK_SPAN(address != addresses.end(), old_memref->span_)
        << "Missing placement for allocation base '" << old_memref->base_->name_hint_ << "' in "
        << MemorySpaceToString(memory_space);

    // Keep each view or slot's relative offset (including symbolic offsets)
    // and metadata while giving the replacement MemRef a fresh identity.
    auto new_memref = std::make_shared<MemRef>(
        old_memref->name_hint_, old_memref->base_,
        MakeAbsoluteMemRefAddress(address->second, old_memref, relative_offsets), old_memref->size_,
        old_memref->span_, old_memref->is_pinned_, old_memref->slot_count_, old_memref->slot_index_,
        old_memref->declared_space_, old_memref->scope_, old_memref->slot_bytes_);
    replacements.emplace(old_memref.get(), std::move(new_memref));
  }
  return replacements;
}

Span AllocSpanOr(const AllocMetadata& alloc_meta, const Var* base, const Span& fallback) {
  auto it = alloc_meta.alloc_spans.find(base);
  return it != alloc_meta.alloc_spans.end() ? it->second : fallback;
}

// Owner and peer views may have different shapes. They must describe the same
// physical allocation, including the number of equal-sized slots.
struct SharedLayout {
  MemorySpace space;
  uint64_t total_size;
  uint64_t slot_count;
};

struct SharedOwner {
  SharedLayout layout;
  uint64_t address;
  std::string function;
};

struct RemoteBinding {
  const Var* base;
  std::string shared_id;
  SharedLayout layout;
  bool needs_address_writeback = true;
};

struct FunctionPlacement {
  GlobalVarPtr gv;
  FunctionPtr func;
  MemoryPlanner planner;
  AllocAddrWritebacks alloc_addrs;
  std::vector<MemRefWithSpace> memrefs;
  AllocationAddresses addresses;
  std::vector<RemoteBinding> remotes;
};

// Validate each view once and keep only one binding per shared base, even
// when the kernel uses many slices or dynamic indices into the same ring.
void RecordSharedAllocations(FunctionPlacement& placement,
                             const std::vector<memref_collectors::LiveAllocRoot>& live_roots,
                             const AllocMetadata& meta, std::map<std::string, SharedOwner>& owners) {
  const auto& func = placement.func;
  std::unordered_map<const Var*, const memref_collectors::LiveAllocRoot*> root_by_base;
  root_by_base.reserve(live_roots.size());
  for (const auto& root : live_roots) {
    root_by_base.emplace(root.base, &root);
    if (root.NeedsExplicitAddr()) {
      const auto addr_it = placement.addresses.find(root.base);
      INTERNAL_CHECK_SPAN(addr_it != placement.addresses.end(), root.span)
          << "Missing physical address for owner tile.alloc '" << root.base->name_hint_ << "' in '"
          << func->name_ << "'";
      placement.alloc_addrs[root.call] = addr_it->second;
    }
  }

  if (meta.shared_ids.empty() && meta.remote_bases.empty()) return;
  std::map<const Var*, SharedLayout> layouts;
  for (const auto& [ref, space] : placement.memrefs) {
    const auto* base = ref->base_.get();
    const auto id = meta.shared_ids.find(base);
    if (id == meta.shared_ids.end()) {
      INTERNAL_CHECK_SPAN(!meta.remote_bases.count(base), ref->span_)
          << "Remote MemRef '" << ref->name_hint_ << "' in '" << func->name_ << "' is missing a shared_id";
      continue;
    }
    const auto declared_space = meta.alloc_spaces.find(base);
    const auto size = meta.alloc_sizes.find(base);
    INTERNAL_CHECK_SPAN(declared_space != meta.alloc_spaces.end() && declared_space->second == space,
                        ref->span_)
        << "Inconsistent memory space for shared allocation '" << id->second << "'";
    INTERNAL_CHECK_SPAN(size != meta.alloc_sizes.end() && ref->slot_count_ > 0 &&
                            size->second % ref->slot_count_ == 0 &&
                            ref->size_ <= size->second / ref->slot_count_,
                        ref->span_)
        << "Invalid slot capacity for shared allocation '" << id->second << "'";
    const auto [it, inserted] = layouts.emplace(base, SharedLayout{space, size->second, ref->slot_count_});
    INTERNAL_CHECK_SPAN(inserted || it->second.slot_count == ref->slot_count_, ref->span_)
        << "Inconsistent slot_count for shared allocation '" << id->second << "'";
  }

  for (const auto& [base, id] : meta.shared_ids) {
    const auto layout = layouts.find(base);
    const auto root_it = root_by_base.find(base);
    const auto* root = root_it != root_by_base.end() ? root_it->second : nullptr;
    if (meta.remote_bases.count(base)) {
      if (layout != layouts.end()) {
        placement.remotes.push_back({base, id, layout->second, /*needs_address_writeback=*/true});
      } else if (root != nullptr) {
        placement.remotes.push_back(
            {base, id, SharedLayout{root->space, root->size, 1}, /*needs_address_writeback=*/false});
      }
      continue;
    }
    const auto span = AllocSpanOr(meta, base, func->span_);
    const auto address = placement.addresses.find(base);
    std::optional<SharedLayout> owner_layout;
    if (layout != layouts.end()) {
      owner_layout = layout->second;
    } else if (root != nullptr && root->size > 0) {
      owner_layout = SharedLayout{root->space, root->size, 1};
    }
    CHECK_SPAN(owner_layout.has_value() && address != placement.addresses.end(), span)
        << "Shared owner allocation for shared_id '" << id << "' in function '" << func->name_
        << "' has no local MemRef references and was not assigned a physical base address";
    const auto [it, inserted] = owners.emplace(id, SharedOwner{*owner_layout, address->second, func->name_});
    INTERNAL_CHECK_SPAN(inserted, span)
        << "Duplicate owner allocations for shared_id '" << id << "' in functions '" << it->second.function
        << "' and '" << func->name_ << "'";
  }
}

FunctionPtr WriteBackPlacement(FunctionPlacement& placement,
                               const std::map<std::string, SharedOwner>& owners) {
  const auto& func = placement.func;
  BufferIRFunctionScope buffer_scope(func);
  for (const auto& remote : placement.remotes) {
    const auto owner = owners.find(remote.shared_id);
    INTERNAL_CHECK_SPAN(owner != owners.end(), remote.base->span_)
        << "Remote allocation in '" << func->name_ << "' references unresolved shared_id '"
        << remote.shared_id << "' (missing owner or mixed memory planner)";
    const auto& layout = owner->second.layout;
    INTERNAL_CHECK_SPAN(
        layout.space == remote.layout.space && layout.total_size == remote.layout.total_size &&
            (!remote.needs_address_writeback || layout.slot_count == remote.layout.slot_count),
        remote.base->span_)
        << "Remote allocation '" << remote.shared_id << "' in '" << func->name_
        << "' disagrees with owner in '" << owner->second.function << "' on space, size or slot count";
    if (remote.needs_address_writeback) {
      const auto inserted = placement.addresses.emplace(remote.base, owner->second.address);
      INTERNAL_CHECK_SPAN(inserted.second, remote.base->span_)
          << "Remote allocation '" << remote.shared_id << "' was placed locally";
    }
  }

  const auto relative_offsets = FoldRelativeMemRefOffsets(placement.memrefs, func->body_);
  auto replacements = BuildMemRefReplacements(placement.addresses, placement.memrefs, relative_offsets);
  if (replacements.empty() && placement.alloc_addrs.empty()) return func;

  MemRefUpdateMutator mutator(std::move(replacements), std::move(placement.alloc_addrs));
  auto updated = mutator.VisitFunction(func);
  if (placement.planner != MemoryPlanner::DsaRP) return updated;

  // DSA-RP consumed this provenance while constructing strict pipeline
  // separations. It also skips MemoryReuse, which normally removes original
  // allocations that MaterializeSemanticAliases made unreachable.
  auto new_body = allocation_cleanup::StripPipelineMembership(updated->body_);
  new_body = allocation_cleanup::RemoveUnusedAllocStatements(
      new_body, memref_collectors::CollectUsedBasePtrs(new_body));
  if (new_body == updated->body_) return updated;
  auto result = MutableCopy(updated);
  result->body_ = std::move(new_body);
  return result;
}

// Place local allocations before resolving any peer. Either kernel may come
// first, and a pair of kernels can own storage for each other in both directions.
ProgramPtr TransformAllocateMemoryAddrProgram(const ProgramPtr& program) {
  std::map<std::string, SharedOwner> owners;
  std::vector<FunctionPlacement> placements;
  for (const auto& [gv, func] : program->functions_) {
    if (!IsInCoreType(func->func_type_)) continue;
    BufferIRFunctionScope buffer_scope(func);
    const auto planner = GetFunctionMemoryPlanner(func);
    if (planner == MemoryPlanner::PtoAS) continue;

    const auto* be = backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr;
    auto policy = be ? be->CreateMemoryAllocatorPolicy() : std::make_unique<DefaultMemoryAllocatorPolicy>();
    INTERNAL_CHECK_SPAN(policy, func->span_) << "Backend::CreateMemoryAllocatorPolicy() returned null";

    const auto live_roots = memref_collectors::CollectLiveAllocRoots(func->body_);
    AllocMetadataCollector collector;
    collector.VisitStmt(func->body_);
    auto memrefs = memref_collectors::CollectMemRefsWithSpace(func->body_);
    const auto reserved = cross_core_pipe::CollectReservedMatBases(func->body_);
    const auto skipped = std::remove_if(memrefs.begin(), memrefs.end(), [&](const MemRefWithSpace& entry) {
      const auto space = entry.second;
      return reserved.count(entry.first->base_.get()) ||
             (planner == MemoryPlanner::DsaRP && space == MemorySpace::DDR) || !policy->ShouldAllocate(space);
    });
    memrefs.erase(skipped, memrefs.end());

    auto addresses = planner == MemoryPlanner::DsaRP
                         ? PlanWithDsaRP(func, live_roots, *policy)
                         : PlanWithPyPTO(func, memrefs, live_roots, *policy, collector.metadata);
    placements.push_back({gv, func, planner, {}, std::move(memrefs), std::move(addresses), {}});
    RecordSharedAllocations(placements.back(), live_roots, collector.metadata, owners);
  }

  auto result = MutableCopy(program);
  bool changed = false;
  for (auto& placement : placements) {
    auto updated = WriteBackPlacement(placement, owners);
    if (updated == placement.func) continue;
    result->functions_[placement.gv] = std::move(updated);
    changed = true;
  }
  return changed ? result : program;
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

  void VisitExpr_(const CallPtr& op) override {
    if (op && (IsOp(op, "system.reserve_buffer") || IsOp(op, "system.import_peer_buffer"))) {
      diagnostics_.emplace_back(
          DiagnosticSeverity::Error, "AllocatedMemoryAddr", 0,
          "Un-normalized '" + op->op_->name_ + "' reached AllocatedMemoryAddr; normalize to tile.alloc first",
          op->span_);
    }
    IRVisitor::VisitExpr_(op);
  }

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

  void VerifyAllocRootsAndCapacity(const FunctionPtr& func, const backend::Backend* be,
                                   const std::vector<memref_collectors::LiveAllocRoot>& live_roots) {
    struct ExplicitRange {
      const Var* base = nullptr;
      uint64_t start = 0;
      uint64_t end = 0;
      std::string name;
      const Span* span = nullptr;
    };
    const auto planner = GetFunctionMemoryPlanner(func);
    auto policy = be ? be->CreateMemoryAllocatorPolicy() : std::make_unique<DefaultMemoryAllocatorPolicy>();
    INTERNAL_CHECK_SPAN(policy, func->span_)
        << "Internal error: Backend::CreateMemoryAllocatorPolicy() returned null";

    if (IsInCoreType(func->func_type_) && planner != MemoryPlanner::PtoAS) {
      std::map<MemorySpace, std::vector<ExplicitRange>> explicit_ranges;
      for (const auto& root : live_roots) {
        if (!root.NeedsExplicitAddr() || root.space == MemorySpace::DDR ||
            !policy->ShouldAllocate(root.space) || root.size == 0) {
          continue;
        }
        if (!root.addr.has_value()) {
          diagnostics_.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 0,
                                    "tile.alloc '" + root.base->name_hint_ + "' in '" + func->name_ +
                                        "' is missing resolved 'addr'",
                                    root.span);
          continue;
        }
        const uint64_t addr = *root.addr;
        if (root.fixed_base.has_value() && addr != *root.fixed_base) {
          diagnostics_.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 0,
                                    "tile.alloc '" + root.base->name_hint_ + "' in '" + func->name_ +
                                        "' has addr=" + std::to_string(addr) +
                                        " disagreeing with fixed_base=" + std::to_string(*root.fixed_base),
                                    root.span);
        }
        if (policy->AlignAddress(addr, root.space) != addr ||
            (root.space == MemorySpace::Vec && !root.fixed_base.has_value() &&
             addr % memref_collectors::kPeerReserveVecAlignment != 0)) {
          diagnostics_.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 0,
                                    "tile.alloc '" + root.base->name_hint_ + "' in '" + func->name_ +
                                        "' has misaligned addr=" + std::to_string(addr),
                                    root.span);
        }
        if (root.size > std::numeric_limits<uint64_t>::max() - addr) {
          diagnostics_.emplace_back(
              DiagnosticSeverity::Error, "AllocatedMemoryAddr", 0,
              "tile.alloc '" + root.base->name_hint_ + "' in '" + func->name_ + "' address overflows uint64",
              root.span);
          continue;
        }
        const uint64_t aligned_end = policy->AlignAddress(addr + root.size, root.space);
        high_water_[root.space] = std::max(high_water_[root.space], aligned_end);
        explicit_ranges[root.space].push_back(
            {root.base, addr, aligned_end, root.base->name_hint_, &root.span});
      }

      for (auto& [space, ranges] : explicit_ranges) {
        std::sort(ranges.begin(), ranges.end(), [](const ExplicitRange& a, const ExplicitRange& b) {
          return a.start != b.start ? a.start < b.start : a.end < b.end;
        });
        for (size_t i = 1; i < ranges.size(); ++i) {
          if (ranges[i - 1].end > ranges[i].start) {
            diagnostics_.emplace_back(
                DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                "Overlapping tile.alloc ranges in '" + func->name_ + "' (" + MemorySpaceToString(space) +
                    "): '" + ranges[i - 1].name + "' [" + std::to_string(ranges[i - 1].start) + ", " +
                    std::to_string(ranges[i - 1].end) + ") overlaps '" + ranges[i].name + "' [" +
                    std::to_string(ranges[i].start) + ", " + std::to_string(ranges[i].end) + ")",
                ranges[i].span ? *ranges[i].span : func->span_);
          }
        }
        auto mit = local_memref_ranges_.find(space);
        if (mit == local_memref_ranges_.end()) continue;
        for (const auto& mem : mit->second) {
          auto it = std::upper_bound(ranges.begin(), ranges.end(), mem.start,
                                     [](uint64_t val, const ExplicitRange& r) { return val < r.end; });
          for (; it != ranges.end() && it->start < mem.end; ++it) {
            if (it->base == mem.base) continue;
            diagnostics_.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                      "MemRef for variable '" + mem.name + "' in '" + func->name_ + "' (" +
                                          MemorySpaceToString(space) + ") [" + std::to_string(mem.start) +
                                          ", " + std::to_string(mem.end) + ") overlaps tile.alloc '" +
                                          it->name + "' [" + std::to_string(it->start) + ", " +
                                          std::to_string(it->end) + ")",
                                      mem.span);
            break;
          }
        }
      }
    }

    if (!be) return;
    for (const auto& [space, used] : high_water_) {
      const uint64_t limit = be->GetMemSize(space);
      if (limit == 0 || used <= limit) continue;
      diagnostics_.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 1,
                                CapacityMessage(func, space, used, limit, live_roots), func->span_);
    }
  }

 private:
  struct LocalMemRefRange {
    const Var* base = nullptr;
    uint64_t start = 0;
    uint64_t end = 0;
    std::string name;
    Span span = Span::unknown();
  };

  std::vector<Diagnostic>& diagnostics_;
  std::set<const Var*> reserved_;
  const std::set<const Var*>& remote_bases_;
  std::set<const MemRef*> seen_;
  std::unordered_map<MemorySpace, uint64_t> high_water_;
  std::unordered_map<MemorySpace, std::vector<LocalMemRefRange>> local_memref_ranges_;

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

    const uint64_t start = static_cast<uint64_t>(const_offset->value_);
    const uint64_t end = start + memref->size_;
    auto& hw = high_water_[memory_space];
    if (end > hw) hw = end;
    if (memref->size_ > 0) {
      local_memref_ranges_[memory_space].push_back({memref->base_.get(), start, end, var_name, span});
    }
  }
};

struct CrossCoreAllocEntry {
  FunctionPtr func;
  const Var* base = nullptr;
  MemorySpace space = MemorySpace::DDR;
  bool has_space = false;
  uint64_t total_size = 0;
  bool has_size = false;
  std::optional<uint64_t> addr;
  std::optional<uint64_t> fixed_base;
  bool needs_explicit_addr = false;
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

void VerifyCrossCoreAllocations(
    const ProgramPtr& program, const std::unordered_map<const Function*, AllocMetadata>& func_alloc_meta,
    const std::unordered_map<const Function*, std::vector<memref_collectors::LiveAllocRoot>>& func_live_roots,
    std::vector<Diagnostic>& diagnostics) {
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
    std::unordered_map<const Var*, const memref_collectors::LiveAllocRoot*> root_by_base;
    if (auto rit = func_live_roots.find(func.get()); rit != func_live_roots.end()) {
      for (const auto& root : rit->second) root_by_base.emplace(root.base, &root);
    }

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
      auto root_it = root_by_base.find(base);
      const auto* root = root_it != root_by_base.end() ? root_it->second : nullptr;
      CrossCoreAllocEntry entry{
          func,
          base,
          space_it != meta.alloc_spaces.end() ? space_it->second : MemorySpace::DDR,
          space_it != meta.alloc_spaces.end(),
          size_it != meta.alloc_sizes.end() ? size_it->second : 0,
          size_it != meta.alloc_sizes.end(),
          root ? root->addr : std::nullopt,
          root ? root->fixed_base : std::nullopt,
          root && root->NeedsExplicitAddr(),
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
    std::optional<uint64_t> owner_base = owner.addr;
    bool owner_base_ambiguous = false;
    std::optional<uint64_t> owner_slot_count;
    for (const auto& rec : owner_records) {
      if (!owner_slot_count.has_value()) owner_slot_count = rec.memref->slot_count_;
      if (owner.needs_explicit_addr) continue;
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
      if (owner.space == MemorySpace::Mat && !owner.fixed_base.has_value() &&
          *owner_base % CrossCoreBaseAlignment(MemorySpace::Mat) != 0) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                 "Cross-core Mat owner allocation (shared_id='" + shared_id + "') in '" +
                                     owner.func->name_ + "' has base address " + std::to_string(*owner_base) +
                                     ", which is not aligned to " +
                                     std::to_string(CrossCoreBaseAlignment(MemorySpace::Mat)) + " bytes",
                                 owner.span);
      }
      if (!owner.needs_explicit_addr) {
        for (const auto& rec : owner_records) {
          CheckMemRefWithinBounds(rec.memref, rec.span, *owner_base, owner.total_size, shared_id, "owner",
                                  diagnostics);
        }
      }
    }

    if (remotes_it == remotes_by_id.end() || remotes_it->second.empty()) {
      if (!owner.needs_explicit_addr) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "AllocatedMemoryAddr", 2,
                                 "Cross-core shared_id '" + shared_id + "' in owner '" + owner.func->name_ +
                                     "' has no matching remote allocation",
                                 owner.span);
      }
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
      if (!metadata_ok || owner.needs_explicit_addr) continue;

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
    std::unordered_map<const Function*, std::vector<memref_collectors::LiveAllocRoot>> func_live_roots;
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

      auto live_roots = memref_collectors::CollectLiveAllocRoots(func->body_);
      AllocatedMemoryAddrVerifier verifier(diagnostics, func->body_, meta_collector.metadata.remote_bases);
      verifier.VisitStmt(func->body_);
      verifier.VerifyAllocRootsAndCapacity(func, be, live_roots);
      func_alloc_meta.emplace(func.get(), std::move(meta_collector.metadata));
      func_live_roots.emplace(func.get(), std::move(live_roots));
    }

    if (has_cross_core_alloc) {
      VerifyCrossCoreAllocations(program, func_alloc_meta, func_live_roots, diagnostics);
    }
    VerifyGroupUnownedSpaces(program, func_alloc_meta, diagnostics);
  }
};

PropertyVerifierPtr CreateAllocatedMemoryAddrPropertyVerifier() {
  return std::make_shared<AllocatedMemoryAddrPropertyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
