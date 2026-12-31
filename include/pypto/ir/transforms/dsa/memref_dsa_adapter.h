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

#ifndef PYPTO_IR_TRANSFORMS_DSA_MEMREF_DSA_ADAPTER_H_
#define PYPTO_IR_TRANSFORMS_DSA_MEMREF_DSA_ADAPTER_H_

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"

namespace pypto {
namespace backend {
class Backend;
}
namespace ir {

class MemoryAllocatorPolicy;

namespace dsa_adapter {

/**
 * @brief One memory space and its transient IR correspondence.
 *
 * No schema or filesystem representation is involved. ``pipeline_pairs`` are
 * exactly the hard separations that become legal if pipeline intent must be
 * relaxed; target and semantic separations never appear in this list.
 */
struct PreparedProblem {
  dsa::DsaProblem strict_problem;
  std::unordered_map<const Var*, dsa::BufferId> buffer_id_by_base;
  std::vector<dsa::Separation> pipeline_pairs;
  std::vector<dsa::Separation> pipeline_hazard_pairs;  // Eligible pairs with independent reuse hazards.
  std::set<int32_t> pipeline_groups;  // Owners of all eligible pairs, including disjoint placements.
};

using PreparedProblems = std::map<MemorySpace, PreparedProblem>;

/// Analyze the function once and partition its allocation facts by physical memory space.
[[nodiscard]] PreparedProblems BuildProblems(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                                             const MemoryAllocatorPolicy& policy,
                                             const backend::Backend* backend);

struct PipelineSolveResult {
  dsa::DsaResult result;
  std::optional<dsa::DsaProblem> relaxed_problem;  // Present exactly when all eligible pairs were relaxed.
  dsa::SolveStatus strict_status;
};

/// Prefer strict placement. On a capacity proof or heuristic miss, relax all
/// eligible pipeline pairs together before allowing recovery on the final problem.
/// Each overlapping released pair adds relaxed_pipeline_weight once, regardless
/// of how many groups own it, in addition to any ordinary reuse penalties.
[[nodiscard]] PipelineSolveResult SolveWithPipelineIntent(const PreparedProblem& prepared,
                                                          uint64_t relaxed_pipeline_weight = 10);

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_DSA_MEMREF_DSA_ADAPTER_H_
