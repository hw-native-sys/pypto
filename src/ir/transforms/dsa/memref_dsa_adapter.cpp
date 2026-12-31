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

#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/span.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/transforms/utils/memory_footprint.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace dsa_adapter {
namespace {

uint64_t SaturatingAdd(uint64_t first, uint64_t second) {
  return first > std::numeric_limits<uint64_t>::max() - second ? std::numeric_limits<uint64_t>::max()
                                                               : first + second;
}

dsa::Interval ConvertLifetime(const LifetimeInterval& lifetime) {
  INTERNAL_CHECK(lifetime.def_point >= 0 && lifetime.last_use_point >= lifetime.def_point)
      << "Invalid allocation lifetime [" << lifetime.def_point << ", " << lifetime.last_use_point << "]";

  // Reads happen at 2*p and writes at 2*p+1. Thus an input whose final read is
  // at statement p may share storage with an output written by that statement.
  const int64_t begin = 2 * static_cast<int64_t>(lifetime.def_point) + 1;
  const int64_t final_read_end = 2 * static_cast<int64_t>(lifetime.last_use_point) + 1;
  return {begin, std::max(begin + 1, final_read_end)};
}

const Var* IntervalBase(const VarPtr& variable) {
  if (const auto type = As<TileType>(variable->GetType()); type && type->memref_.has_value()) {
    return GetDefinedMemRef(type)->base_.get();
  }
  INTERNAL_CHECK_SPAN(As<PtrType>(variable->GetType()), variable->span_)
      << "DSA-RP expected a TileType with MemRef or a PtrType allocation base";
  return variable.get();
}

}  // namespace

PreparedProblems BuildProblems(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                               const MemoryAllocatorPolicy& policy, const backend::Backend* backend) {
  INTERNAL_CHECK(func != nullptr) << "DSA-RP cannot analyze a null function";

  const memref_collectors::BaseAlignment base_alignment(func->body_);
  const auto live_roots = memref_collectors::CollectLiveAllocRoots(func->body_);
  std::map<MemorySpace, std::vector<memref_collectors::LiveAllocRoot>> fixed_by_space;
  for (const auto& root : live_roots) {
    if (!root.is_remote && root.fixed_base.has_value() && root.space != MemorySpace::DDR &&
        policy.ShouldAllocate(root.space) && root.size > 0) {
      fixed_by_space[root.space].push_back(root);
    }
  }

  PreparedProblems problems;
  std::vector<std::optional<dsa::BufferId>> buffer_by_interval(allocation_plan.intervals.size());
  std::map<MemorySpace, std::vector<size_t>> by_space;
  for (const auto& [space, _] : fixed_by_space) by_space.try_emplace(space);
  for (size_t i = 0; i < allocation_plan.intervals.size(); ++i) {
    const auto space = allocation_plan.intervals[i].memory_space;
    if (space != MemorySpace::DDR && policy.ShouldAllocate(space)) by_space[space].push_back(i);
  }
  for (const auto& [space, indices] : by_space) {
    const auto alignment = [&](const LifetimeInterval& lifetime) {
      return std::max(base_alignment(IntervalBase(lifetime.variable)),
                      policy.AlignAddress(1, lifetime.memory_space));
    };
    uint64_t max_fixed_end = 0;
    const auto fixed_it = fixed_by_space.find(space);
    if (fixed_it != fixed_by_space.end()) {
      for (const auto& root : fixed_it->second) {
        const uint64_t base = *root.fixed_base;
        CHECK_SPAN(policy.AlignAddress(base, space) == base, root.span)
            << "Fixed allocation '" << root.base->name_hint_ << "' in " << MemorySpaceToString(space)
            << " has misaligned fixed_base=" << base;
        CHECK_SPAN(root.size <= std::numeric_limits<uint64_t>::max() - base, root.span)
            << "Fixed allocation '" << root.base->name_hint_ << "' address overflows";
        const uint64_t aligned_end = policy.AlignAddress(base + root.size, space);
        max_fixed_end = std::max(max_fixed_end, aligned_end);
      }
    }
    uint64_t capacity = backend ? backend->GetMemSize(space) : 0;
    if (!capacity) {
      // Allow the largest possible padding gap before each movable buffer in any order.
      capacity = max_fixed_end;
      for (size_t index : indices) {
        const auto& lifetime = allocation_plan.intervals[index];
        const auto max_padding = alignment(lifetime) - 1;
        capacity = SaturatingAdd(capacity, SaturatingAdd(lifetime.size, max_padding));
      }
    }

    auto problem = dsa::DsaProblem::Create(capacity);
    INTERNAL_CHECK_SPAN(problem.has_value(), func->span_)
        << "Invalid DSA-RP capacity in " << MemorySpaceToString(space);
    if (fixed_it != fixed_by_space.end()) {
      SpaceFootprint fixed_validator(space, policy);
      for (const auto& root : fixed_it->second) {
        const uint64_t base = *root.fixed_base;
        const uint64_t aligned_end = policy.AlignAddress(base + root.size, space);
        CHECK_SPAN(aligned_end <= capacity, root.span)
            << "Function '" << func->name_ << "': " << MemorySpaceToString(space) << " buffer usage ("
            << aligned_end << " bytes) exceeds platform limit (" << capacity << " bytes)";
        CHECK_SPAN(fixed_validator.ReserveFixed(base, root.size), root.span)
            << "Overlapping fixed_base allocations in function '" << func->name_ << "' ("
            << MemorySpaceToString(space) << "): [" << base << ", " << aligned_end << ")";
        INTERNAL_CHECK_SPAN(problem->Reserve({base, aligned_end}), root.span)
            << "DSA-RP rejected validated fixed_base range [" << base << ", " << aligned_end << ")";
      }
    }
    PreparedProblem prepared{std::move(*problem), {}, {}, {}, {}};
    for (size_t index : indices) {
      const auto& lifetime = allocation_plan.intervals[index];
      const size_t local = prepared.strict_problem.Buffers().size();
      INTERNAL_CHECK_SPAN(local <= std::numeric_limits<dsa::BufferId>::max(), func->span_)
          << "Too many allocation identities for DSA-RP";
      const auto id = static_cast<dsa::BufferId>(local);
      const auto align = alignment(lifetime);
      const Var* base = IntervalBase(lifetime.variable);
      INTERNAL_CHECK_SPAN(
          prepared.strict_problem.AddBuffer({id, lifetime.size, align, ConvertLifetime(lifetime)}),
          lifetime.variable->span_)
          << "Invalid DSA-RP buffer " << id;
      buffer_by_interval[index] = id;
      const auto inserted = prepared.buffer_id_by_base.emplace(base, id);
      INTERNAL_CHECK_SPAN(inserted.second, lifetime.variable->span_)
          << "DSA-RP produced duplicate allocation identity for base '" << base->name_hint_ << "'";
    }
    problems.emplace(space, std::move(prepared));
  }

  // Qualify both endpoints before using local IDs. Equal numeric IDs in
  // different spaces have no relationship, even for the same statement.
  using BufferPair = std::pair<dsa::BufferId, dsa::BufferId>;
  using SpacePair = std::pair<MemorySpace, BufferPair>;
  const auto local_pair = [&](size_t i, size_t j) -> std::optional<SpacePair> {
    INTERNAL_CHECK(i < buffer_by_interval.size() && j < buffer_by_interval.size())
        << "DSA-RP relation references an out-of-range interval";
    const auto space = allocation_plan.intervals[i].memory_space;
    if (space != allocation_plan.intervals[j].memory_space || !buffer_by_interval[i] ||
        !buffer_by_interval[j]) {
      return std::nullopt;
    }
    return SpacePair{space, std::minmax(*buffer_by_interval[i], *buffer_by_interval[j])};
  };

  std::vector<std::pair<size_t, size_t>> pipeline_hazards;
  const std::vector<RecognizedReusePenalty> recognized =
      backend != nullptr ? RecognizeReusePenalties(func, allocation_plan, *backend, &pipeline_hazards)
                         : std::vector<RecognizedReusePenalty>{};
  std::sort(pipeline_hazards.begin(), pipeline_hazards.end());

  // The plan lists each interval pair once in canonical order, and local
  // numbering preserves interval order within each memory space.
  for (const AllocationSeparation& separation : allocation_plan.separations) {
    const auto local = local_pair(separation.first, separation.second);
    if (!local) continue;
    const auto& [space, pair] = *local;
    auto& prepared = problems.at(space);
    INTERNAL_CHECK(!separation.reasons.empty()) << "DSA-RP separation must carry at least one typed reason";
    INTERNAL_CHECK_SPAN(prepared.strict_problem.AddSeparation({pair.first, pair.second}), func->span_)
        << "Invalid DSA-RP separation in " << MemorySpaceToString(space);
    const dsa::Buffer& first = prepared.strict_problem.Buffers()[pair.first];
    const dsa::Buffer& second = prepared.strict_problem.Buffers()[pair.second];
    // A pipeline relation between co-live buffers is redundant with ordinary
    // DSA interference. It can never become legal physical reuse, so do not
    // turn it into a soft edge during relaxation.
    if (separation.IsPipelineOnly() && !first.lifetime.Overlaps(second.lifetime)) {
      INTERNAL_CHECK(!separation.pipeline_owners.empty()) << "DSA-RP pipeline separation has no stage owner";
      const bool has_hazard = std::binary_search(pipeline_hazards.begin(), pipeline_hazards.end(),
                                                 std::pair{separation.first, separation.second});
      const dsa::Separation eligible{pair.first, pair.second};
      prepared.pipeline_pairs.push_back(eligible);
      if (has_hazard) prepared.pipeline_hazard_pairs.push_back(eligible);
      prepared.pipeline_groups.insert(separation.pipeline_owners.begin(), separation.pipeline_owners.end());
    }
  }

  std::map<SpacePair, uint64_t> penalty_weights;
  for (const RecognizedReusePenalty& penalty : recognized) {
    const auto pair = local_pair(penalty.first_interval, penalty.second_interval);
    if (!pair) continue;
    auto& weight = penalty_weights[*pair];
    weight = SaturatingAdd(weight, penalty.cost);
  }
  for (const auto& [key, weight] : penalty_weights) {
    const auto& [space, pair] = key;
    if (weight != 0) {
      INTERNAL_CHECK_SPAN(
          problems.at(space).strict_problem.AddReusePenalty({pair.first, pair.second, weight}), func->span_)
          << "Invalid DSA-RP penalty in " << MemorySpaceToString(space) << " between buffers " << pair.first
          << " and " << pair.second;
    }
  }

  return problems;
}

PipelineSolveResult SolveWithPipelineIntent(const PreparedProblem& prepared,
                                            uint64_t relaxed_pipeline_weight) {
  const dsa::CanonicalGreedySolver solver;
  // Only the final problem gets penalty-free retries and bounded backtracking.
  auto strict = prepared.pipeline_pairs.empty() ? solver.Solve(prepared.strict_problem)
                                                : solver.SolveHeuristics(prepared.strict_problem);
  const auto strict_status = strict.status;
  if (prepared.pipeline_pairs.empty() ||
      (strict_status != dsa::SolveStatus::kNoFit && strict_status != dsa::SolveStatus::kHeuristicMiss)) {
    return {std::move(strict), std::nullopt, strict_status};
  }

  // Each eligible pair appears once, even when several pipeline groups own it.
  auto relaxed =
      prepared.strict_problem.RelaxSeparationsToPenalties(prepared.pipeline_pairs, relaxed_pipeline_weight);
  INTERNAL_CHECK(relaxed) << "DSA-RP pipeline relaxation failed for " << prepared.pipeline_pairs.size()
                          << " pairs at weight " << relaxed_pipeline_weight
                          << ": invalid separation or total penalty weight overflow";
  auto result = solver.Solve(*relaxed);
  return {std::move(result), std::move(relaxed), strict_status};
}

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto
