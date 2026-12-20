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
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/memory_footprint.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/reserve_buffer_utils.h"
#include "pypto/ir/transforms/utils/reserved_mat.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

namespace {

using MemRefWithSpace = std::pair<MemRefPtr, MemorySpace>;
// Each physical allocation has one byte address, shared by all MemRefs with its base Var.
using AllocationAddresses = std::unordered_map<const Var*, uint64_t>;
// Match IRMutator's substitution map so it can take ownership of the replacements.
using MemRefReplacements = std::unordered_map<const Expr*, ExprPtr>;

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

// Rewrite IR references to addressed MemRefs and resolve reserve_buffer bases.
class MemRefUpdateMutator : public IRMutator {
 public:
  explicit MemRefUpdateMutator(MemRefReplacements replacements, ReserveBufferBaseMap reserve_buffer_bases)
      : reserve_buffer_bases_(std::move(reserve_buffer_bases)) {
    var_remap_ = std::move(replacements);
  }

 private:
  ReserveBufferBaseMap reserve_buffer_bases_;

  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto visited = IRMutator::VisitExpr_(op);
    // Resolution is keyed by the original Call. Patch the visited Call so any
    // changes to arguments, result type, or SSA references in attrs survive.
    const auto base = reserve_buffer_bases_.find(op.get());
    if (base == reserve_buffer_bases_.end()) return visited;
    const auto call = As<Call>(visited);
    INTERNAL_CHECK_SPAN(call, op->span_) << "reserve_buffer mutation must preserve the Call";
    const int resolved_base = static_cast<int>(base->second);
    if (call->GetKwarg<int>("base", -1) == resolved_base) return visited;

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
};

/// Author-declared (`pinned=True`) allocations in a body: base Ptr -> reserved bytes.
///
/// InitMemRef clears `is_pinned_` on the MemRefs it resolves — the declaration is
/// resolved, and the flag is what confines MemRef rebuilds to the window before
/// this pass. It keeps `slot_count_` / `slot_index_`, but those describe one slot,
/// not the declaration: no resolved MemRef states the reserved size. So by this
/// pass the only record of the allocation *as a whole* is its alloc statement.
/// It is the one place the allocation is deliberately **larger than any single
/// MemRef in it**. A multi-slot declaration reserves `slots x slot_size` while
/// each slot MemRef is sized to its own slot, so sizing the buffer from the
/// largest member — as every other base can be — would reserve one slot and let
/// the next allocation land on top of slot 1.
///
/// The size therefore has to come from the alloc statement, which InitMemRef
/// already sized to the whole slot set.
class PinnedAllocCollector : public IRVisitor {
 public:
  std::map<const Var*, uint64_t> alloc_sizes;

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (auto base = GetPinnedAllocBase(op)) {
      // CreateAllocStatement builds `alloc(memory_space, size)`, so the size is
      // args_[1]. Absent or non-constant, fall back to the members (0 = no floor).
      uint64_t size = 0;
      if (auto call = As<Call>(op->value_); call && call->args_.size() >= 2) {
        if (auto const_size = As<ConstInt>(call->args_[1]); const_size && const_size->value_ > 0) {
          size = static_cast<uint64_t>(const_size->value_);
        }
      }
      alloc_sizes.emplace(base.get(), size);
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
                                  const ReserveBufferResolution& reserve_resolution,
                                  const MemoryAllocatorPolicy& policy) {
  PinnedAllocCollector pinned_collector;
  pinned_collector.VisitStmt(func->body_);
  auto reserved_alloc_sizes = std::move(pinned_collector.alloc_sizes);
  const auto allocation_sizes = memref_collectors::CollectAllocSizes(func->body_);
  for (const auto& entry : memrefs) {
    const auto& ref = entry.first;
    if (ref->slot_count_ <= 1) continue;
    const auto* base = ref->base_.get();
    const auto capacity = allocation_sizes.find(base);
    if (capacity != allocation_sizes.end()) reserved_alloc_sizes[base] = capacity->second;
  }
  const auto mx_bases = memref_collectors::CollectMxFp8Bases(func->body_);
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

  AllocationAddresses addresses;
  for (auto& [space, refs] : space_to_memrefs) {
    policy.OrderMemRefs(refs);

    // Keep the largest member of each base. The first MemRef that introduces
    // a base fixes its position in the policy's order.
    std::unordered_map<const Var*, uint64_t> buffer_sizes;
    std::vector<const Var*> base_order;
    for (const auto& ref : refs) {
      INTERNAL_CHECK_SPAN(ref->size_ > 0, ref->span_)
          << "AllocateMemoryAddr encountered zero-sized MemRef '" << ref->name_hint_
          << "'. InitMemRef should reject dynamic or invalid allocation shapes before address assignment.";
      const auto* base = ref->base_.get();
      const auto size = static_cast<uint64_t>(ref->size_);
      auto [entry, inserted] = buffer_sizes.try_emplace(base, size);
      if (inserted) {
        base_order.push_back(base);
      } else {
        entry->second = std::max(entry->second, size);
      }
    }

    // The ordering + alignment bump walk lives in SpaceFootprint, shared with MemoryReuse's
    // capacity fit check so the two footprints are identical by construction (#1475).
    uint64_t reserved_start = 0;
    auto reserved_it = reserved_end_by_space.find(space);
    if (reserved_it != reserved_end_by_space.end()) {
      reserved_start = reserved_it->second;
    }
    SpaceFootprint footprint(space, policy, reserved_start);
    auto allocation_key = [&](const Var* base) {
      uint64_t buffer_size = buffer_sizes.at(base);
      // Preserve the full multi-slot capacity even for reusable compiler pools.
      const auto declared_size = reserved_alloc_sizes.find(base);
      if (declared_size != reserved_alloc_sizes.end()) {
        buffer_size = std::max(buffer_size, declared_size->second);
      }
      return std::make_pair(mx_bases.count(base) ? kMxFp8OperandAlignment : uint64_t{1}, buffer_size);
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
    CheckSpaceCapacity(func, reserve_resolution, space, footprint.HighWater());
  }

  return addresses;
}

// Keep strict search and any pipeline relaxation local to this memory space.
// A tight Right allocation must never relax affordable Left stage pairs.
dsa::DsaSolution SolveDsaSpace(const FunctionPtr& func, MemorySpace space,
                               const dsa_adapter::PreparedProblem& prepared) {
  const dsa::CanonicalGreedySolver solver;
  std::optional<dsa::DsaProblem> relaxed;
  dsa::DsaResult result = solver.Solve(prepared.strict_problem);
  if ((result.status == dsa::SolveStatus::kNoFit || result.status == dsa::SolveStatus::kSearchExhausted) &&
      !prepared.pipeline_pairs.empty()) {
    relaxed = dsa_adapter::RelaxPipelineIntent(prepared);
    result = solver.Solve(*relaxed);
  }

  INTERNAL_CHECK_SPAN(result.status != dsa::SolveStatus::kInvalidSolution, func->span_)
      << "DSA-RP produced an invalid solution for '" << func->name_ << "' in " << MemorySpaceToString(space)
      << (result.diagnostics.empty() ? std::string() : ": " + result.diagnostics.front());
  CHECK_SPAN(result.status == dsa::SolveStatus::kFeasible, func->span_)
      << "DSA-RP could not find a placement for '" << func->name_ << "' within the "
      << MemorySpaceToString(space) << " capacity"
      << (result.diagnostics.empty() ? std::string() : ": " + result.diagnostics.front());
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
      dsa::CountOverlappingPairs(prepared.strict_problem, *result.solution, prepared.pipeline_pairs);
  if (active_pipeline_pairs != 0) {
    std::ostringstream message;
    message << "DSA-RP's bounded strict search did not retain all software-pipeline buffer "
               "separations for '"
            << func->name_ << "' in " << MemorySpaceToString(space) << ". " << active_pipeline_pairs << " of "
            << prepared.pipeline_pairs.size()
            << " relaxed pair(s) reuse physical storage. Pipeline overlap may be reduced.";
    EmitDiagnostics({Diagnostic(DiagnosticSeverity::PerfHint, "AllocateMemoryAddr", 0, "PH-DSA-001",
                                message.str(), func->span_)},
                    "AllocateMemoryAddr");
  }

  return std::move(*result.solution);
}

AllocationAddresses PlanWithDsaRP(const FunctionPtr& func, const MemoryAllocatorPolicy& policy,
                                  const ReserveBufferResolution& reserve_resolution) {
  // DSA-RP requires valid reserved ranges as input and only builds pools for
  // live intervals. Validate every reservation before the empty-plan return.
  const auto& reserved_end_by_space = reserve_resolution.reserved_end_by_space;
  for (const auto& [space, end] : reserved_end_by_space) {
    CheckSpaceCapacity(func, reserve_resolution, space, end);
  }
  const dsa_adapter::AllocationPlan allocation_plan = dsa_adapter::BuildDsaAllocationPlan(func);
  if (allocation_plan.intervals.empty()) return {};

  const backend::Backend* active_backend =
      backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr;
  const auto problems =
      dsa_adapter::BuildProblems(func, allocation_plan, policy, reserved_end_by_space, active_backend);
  AllocationAddresses addresses;
  for (const auto& [space, prepared] : problems) {
    const auto solution = SolveDsaSpace(func, space, prepared);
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
        old_memref->span_, old_memref->is_pinned_, old_memref->slot_count_, old_memref->slot_index_);
    replacements.emplace(old_memref.get(), std::move(new_memref));
  }
  return replacements;
}

/**
 * @brief Allocate real memory addresses for existing alloc operations
 *
 * InitMemRef creates the allocation declarations. This pass places their
 * buffers and returns IR with addressed MemRefs and resolved reserve_buffer bases.
 */
FunctionPtr TransformAllocateMemoryAddr(const FunctionPtr& func) {
  BufferIRFunctionScope buffer_scope(func);
  // Only InCore-variant functions use reserve_buffer / tile memory allocation.
  // Spmd, Group, Orchestration, and Opaque functions do not have on-chip tile buffers.
  if (!IsInCoreType(func->func_type_)) {
    return func;
  }

  const auto planner = GetFunctionMemoryPlanner(func);
  if (planner == MemoryPlanner::PtoAS) return func;

  // Obtain the allocation policy from the backend (or fall back to the default).
  auto policy = backend::BackendConfig::IsConfigured() ? backend::GetBackend()->CreateMemoryAllocatorPolicy()
                                                       : std::make_unique<DefaultMemoryAllocatorPolicy>();
  INTERNAL_CHECK_SPAN(policy, func->span_) << "Backend::CreateMemoryAllocatorPolicy() returned null";

  // Step 1: Resolve reserve_buffer bases before assigning tile addresses.
  auto reserve_resolution = ResolveReserveBufferBases(func, *policy);

  // Step 2: Collect the unique TileType MemRefs that the selected planner places.
  // DSA-RP only builds problems for on-chip spaces, even if a policy allocates DDR.
  auto memrefs = memref_collectors::CollectMemRefsWithSpace(func->body_);
  const auto reserved = cross_core_pipe::CollectReservedMatBases(func->body_);
  const auto skipped = std::remove_if(memrefs.begin(), memrefs.end(), [&](const MemRefWithSpace& entry) {
    const auto space = entry.second;
    return reserved.count(entry.first->base_.get()) ||
           (planner == MemoryPlanner::DsaRP && space == MemorySpace::DDR) || !policy->ShouldAllocate(space);
  });
  memrefs.erase(skipped, memrefs.end());
  const RelativeMemRefOffsets relative_offsets = FoldRelativeMemRefOffsets(memrefs, func->body_);

  // Step 3: use the selected in-tree allocator. PTOAS never reaches this pass.
  const auto addresses = planner == MemoryPlanner::DsaRP
                             ? PlanWithDsaRP(func, *policy, reserve_resolution)
                             : PlanWithPyPTO(func, memrefs, reserve_resolution, *policy);
  auto replacements = BuildMemRefReplacements(addresses, memrefs, relative_offsets);
  if (replacements.empty() && reserve_resolution.resolved_bases.empty()) {
    return func;
  }

  // Step 4: Rewrite MemRef references and reserve_buffer bases in the IR.
  MemRefUpdateMutator mutator(std::move(replacements), std::move(reserve_resolution.resolved_bases));
  auto updated = mutator.VisitFunction(func);
  if (planner != MemoryPlanner::DsaRP) return updated;

  // DSA-RP consumed this provenance while constructing strict pipeline
  // separations. It also skips MemoryReuse, which normally removes original
  // allocations that MaterializeSemanticAliases made unreachable.
  auto new_body = StripPipelineMembershipMutator().VisitStmt(updated->body_);
  new_body = RemoveUnusedAllocStatements(new_body);
  if (new_body == updated->body_) return updated;
  auto result = MutableCopy(updated);
  result->body_ = std::move(new_body);
  return result;
}

}  // namespace

// Factory function
namespace pass {
Pass AllocateMemoryAddr() {
  return CreateFunctionPass(TransformAllocateMemoryAddr, "AllocateMemoryAddr", kAllocateMemoryAddrProperties);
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
  AllocatedMemoryAddrVerifier(std::vector<Diagnostic>& diagnostics, const StmtPtr& body)
      : diagnostics_(diagnostics), reserved_(cross_core_pipe::CollectReservedMatBases(body)) {}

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
    // High-water tracking needs a concrete address. A dynamic one is bounded by
    // the whole allocation it points into — a declared allocation, or the parent a
    // view slices — which its own root MemRef already accounts for, so skipping it
    // here cannot under-report the space's footprint.
    if (!const_offset) return;

    uint64_t end = static_cast<uint64_t>(const_offset->value_) + memref->size_;
    auto& hw = high_water_[memory_space];
    if (end > hw) hw = end;
  }
};

}  // namespace

class AllocatedMemoryAddrPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "AllocatedMemoryAddr"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;

    const backend::Backend* be = backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr;

    for (const auto& [gv, func] : program->functions_) {
      if (!func || !func->body_) continue;

      AllocatedMemoryAddrVerifier verifier(diagnostics, func->body_);
      verifier.VisitStmt(func->body_);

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
  }
};

PropertyVerifierPtr CreateAllocatedMemoryAddrPropertyVerifier() {
  return std::make_shared<AllocatedMemoryAddrPropertyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
