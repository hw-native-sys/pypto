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

#include "pypto/ir/transforms/dsa/allocation_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/transforms/utils/allocation_constraint_analysis.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace dsa_adapter {

AllocationPlan BuildDsaAllocationPlan(const FunctionPtr& func) {
  LifetimeAnalysisResult analysis = AnalyzeAllocationLifetimes(func);
  const AllocationConstraintAnalysis constraints = AnalyzeAllocationConstraints(func, analysis, "DSA-RP");
  const auto live_roots = memref_collectors::CollectLiveAllocRoots(func->body_);

  std::set<const Var*> fixed_bases;
  for (const auto& root : live_roots) {
    if (!root.is_remote && root.fixed_base.has_value()) {
      fixed_bases.insert(root.base);
    }
  }

  AllocationPlan plan;
  plan.intervals.reserve(analysis.lifetimes.size() + live_roots.size());
  for (LifetimeInterval& lifetime : analysis.lifetimes) {
    const auto memref = GetTypeMemRef(lifetime.variable->GetType());
    if (memref.has_value() && memref.value()) {
      const Var* base = memref.value()->base_.get();
      if (constraints.remote_allocation_bases.count(base) != 0 || fixed_bases.count(base) != 0) {
        continue;
      }
    }
    plan.intervals.push_back(std::move(lifetime));
  }

  // DSA places a physical allocation identity. Its extent must cover every
  // mandatory alias/view and the full author-declared allocation, not merely
  // the representative tile.
  int max_point = 0;
  for (LifetimeInterval& interval : plan.intervals) {
    max_point = std::max(max_point, interval.last_use_point);
    uint64_t allocation_size = interval.size;
    const auto sharing = analysis.var_sharing_groups.find(interval.variable);
    if (sharing != analysis.var_sharing_groups.end()) {
      for (const VarPtr& member : sharing->second) {
        const auto tile_type = As<TileType>(member->GetType());
        INTERNAL_CHECK_SPAN(tile_type != nullptr && tile_type->memref_.has_value(), member->span_)
            << "Expected every allocation sharing-group member to carry a MemRef";
        allocation_size = std::max(allocation_size, GetDefinedMemRef(tile_type)->size_);
      }
    }
    const auto representative_memref = GetTypeMemRef(interval.variable->GetType());
    if (representative_memref.has_value() && representative_memref.value()) {
      const auto declared =
          constraints.declared_allocation_sizes.find(representative_memref.value()->base_.get());
      if (declared != constraints.declared_allocation_sizes.end()) {
        allocation_size = std::max(allocation_size, declared->second);
      }
    }
    interval.size = allocation_size;
  }

  // Pair-producing analyses are indexed by pipeline group, statement point,
  // or MemRef base. Their cost is O(N log N + E log E), where E counts
  // candidate relation occurrences, including the products of stage buckets
  // for every owner of a nested pipeline pair.
  struct SeparationFacts {
    std::set<AllocationSeparationReason> reasons;
    std::set<int32_t> owners;
  };
  std::map<std::pair<size_t, size_t>, SeparationFacts> separations;
  auto add_separation = [&separations](size_t first, size_t second, AllocationSeparationReason reason) {
    if (first == second) return;
    separations[std::minmax(first, second)].reasons.insert(reason);
  };

  std::unordered_map<const Var*, size_t> base_to_index;
  std::vector<size_t> pinned_intervals;
  for (size_t index = 0; index < plan.intervals.size(); ++index) {
    const auto memref = GetTypeMemRef(plan.intervals[index].variable->GetType());
    if (!memref.has_value() || !memref.value()) continue;
    base_to_index[memref.value()->base_.get()] = index;
    if (constraints.declared_allocation_bases.count(memref.value()->base_.get()) != 0) {
      pinned_intervals.push_back(index);
    }
  }

  // Add full-function-lifetime pinned intervals for movable owner tile.alloc roots
  // without static TileType members (e.g. pure-FIFO rings). Fixed-base roots are
  // reserved directly in DsaProblem::Reserve, and remote proxies cost 0 B locally.
  for (const auto& root : live_roots) {
    if (root.is_remote || root.fixed_base.has_value() || root.space == MemorySpace::DDR || root.size == 0) {
      continue;
    }
    if (!root.pinned && root.shared_id.empty()) continue;
    if (base_to_index.count(root.base) != 0) continue;
    const size_t new_index = plan.intervals.size();
    LifetimeInterval root_interval;
    root_interval.variable = root.base_var;
    root_interval.def_point = 0;
    root_interval.last_use_point = max_point;
    root_interval.memory_space = root.space;
    root_interval.size = root.size;
    plan.intervals.push_back(std::move(root_interval));
    base_to_index[root.base] = new_index;
    pinned_intervals.push_back(new_index);
  }
  const auto& intervals = plan.intervals;

  // An author-declared allocation is closed: only values explicitly bound to
  // its base may occupy it. This explicit-pair model is output-sensitive.
  for (size_t pinned : pinned_intervals) {
    for (size_t other = 0; other < intervals.size(); ++other) {
      if (other != pinned && intervals[other].memory_space == intervals[pinned].memory_space) {
        add_separation(pinned, other, AllocationSeparationReason::DeclaredAllocation);
      }
    }
  }

  // Separate distinct stages of each group within one space. Nested groups
  // can claim the same pair, so record each group once for diagnostics.
  using GroupKey = std::pair<MemorySpace, int32_t>;
  std::map<GroupKey, std::map<int32_t, std::vector<size_t>>> group_members;
  for (size_t index = 0; index < intervals.size(); ++index) {
    const LifetimeInterval& interval = intervals[index];
    const auto membership = analysis.pipeline_membership.find(interval.variable.get());
    if (membership == analysis.pipeline_membership.end()) continue;
    for (const auto& [group, stage] : membership->second) {
      group_members[{interval.memory_space, group}][stage].push_back(index);
    }
  }
  for (const auto& [key, members_by_stage] : group_members) {
    for (auto first_bucket = members_by_stage.begin(); first_bucket != members_by_stage.end();
         ++first_bucket) {
      for (auto second_bucket = std::next(first_bucket); second_bucket != members_by_stage.end();
           ++second_bucket) {
        for (size_t first : first_bucket->second) {
          for (size_t second : second_bucket->second) {
            if (first == second) continue;
            auto& separation = separations[std::minmax(first, second)];
            separation.reasons.insert(AllocationSeparationReason::PipelineStage);
            separation.owners.insert(key.second);
          }
        }
      }
    }
  }

  // Backend-specific split-AIV load+tpop correctness hazard, bucketed by the
  // one statement boundary at which illegal in-place reuse can occur.
  if (constraints.needs_load_tpop_hazard_guard) {
    std::map<int, std::vector<size_t>> writers_by_def;
    std::map<int, std::vector<size_t>> inputs_by_last_use;
    for (size_t index = 0; index < intervals.size(); ++index) {
      const LifetimeInterval& interval = intervals[index];
      if (constraints.target_hazard_inputs.reads_tpop.count(interval.variable.get()) != 0) {
        writers_by_def[interval.def_point].push_back(index);
      }
      if (constraints.target_hazard_inputs.load_derived.count(interval.variable.get()) != 0) {
        inputs_by_last_use[interval.last_use_point].push_back(index);
      }
    }
    for (const auto& [point, writers] : writers_by_def) {
      const auto inputs = inputs_by_last_use.find(point);
      if (inputs == inputs_by_last_use.end()) continue;
      for (size_t writer : writers) {
        for (size_t input : inputs->second) {
          add_separation(writer, input, AllocationSeparationReason::TargetHazard);
        }
      }
    }
  }

  // An operand declared a written workspace is written by the intrinsic itself,
  // on a pipe PyPTO cannot see, with nothing ordering that write against a read
  // of the same buffer still in flight. It must not inherit storage from a value
  // that dies before it is defined. Directional, like the legacy-reuse guard: a
  // LATER value joining the workspace's buffer stays legal, since it has long
  // retired.
  if (!constraints.target_hazard_inputs.written_workspaces.empty()) {
    std::vector<size_t> workspace_indices;
    std::vector<size_t> looping_indices;
    for (size_t index = 0; index < intervals.size(); ++index) {
      const VarPtr& var = intervals[index].variable;
      bool is_workspace = constraints.target_hazard_inputs.written_workspaces.count(var.get()) != 0;
      if (!is_workspace) {
        // A lifetime interval is keyed on one representative of its sharing
        // group, and an IterArg gets no interval of its own, so Var identity
        // alone misses a loop-carried workspace. Fall back to the allocation
        // base, which the carry chain shares.
        const auto memref = GetTypeMemRef(var->GetType());
        if (memref.has_value() && memref.value() && memref.value()->base_) {
          is_workspace = constraints.target_hazard_inputs.written_workspace_bases.count(
                             memref.value()->base_.get()) != 0;
        }
      }
      if (is_workspace) workspace_indices.push_back(index);
      bool is_looping = constraints.target_hazard_inputs.looping_written_workspaces.count(var.get()) != 0;
      if (!is_looping) {
        const auto memref = GetTypeMemRef(var->GetType());
        if (memref.has_value() && memref.value() && memref.value()->base_) {
          is_looping = constraints.target_hazard_inputs.looping_written_workspace_bases.count(
                           memref.value()->base_.get()) != 0;
        }
      }
      if (is_looping) looping_indices.push_back(index);
    }
    for (const size_t workspace : workspace_indices) {
      for (size_t other = 0; other < intervals.size(); ++other) {
        if (other == workspace) continue;
        if (intervals[other].last_use_point <= intervals[workspace].def_point) {
          add_separation(workspace, other, AllocationSeparationReason::TargetHazard);
        }
      }
    }
    // A workspace inside a loop needs an exclusive buffer: the back edge
    // re-writes it from the scalar pipe while iteration i's vector reads of a
    // co-resident value can still be in flight, so lifetime order within one
    // iteration proves nothing.
    for (const size_t workspace : looping_indices) {
      for (size_t other = 0; other < intervals.size(); ++other) {
        if (other == workspace) continue;
        add_separation(workspace, other, AllocationSeparationReason::TargetHazard);
      }
    }
  }

  // Op-semantic no-alias constraints resolve operands through allocation-base identity.
  for (size_t index = 0; index < intervals.size(); ++index) {
    const auto forbidden = constraints.forbid_alias.find(intervals[index].variable.get());
    if (forbidden == constraints.forbid_alias.end()) continue;
    for (const VarPtr& operand : forbidden->second) {
      const auto memref = GetTypeMemRef(operand->GetType());
      if (!memref.has_value() || !memref.value()) continue;
      const auto found = base_to_index.find(memref.value()->base_.get());
      if (found != base_to_index.end()) {
        add_separation(index, found->second, AllocationSeparationReason::SemanticNoAlias);
      }
    }
  }

  plan.separations.reserve(separations.size());
  for (const auto& [indices, facts] : separations) {
    plan.separations.push_back({indices.first,
                                indices.second,
                                {facts.reasons.begin(), facts.reasons.end()},
                                {facts.owners.begin(), facts.owners.end()}});
  }
  return plan;
}

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto
