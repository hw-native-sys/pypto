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

#include <cassert>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"

namespace {

namespace adapter = pypto::ir::dsa_adapter;
namespace dsa = pypto::ir::dsa;

adapter::PreparedProblem MakeProblem() {
  adapter::PreparedProblem prepared{dsa::DsaProblem::Create(4).value(), {}, {{0, 1}, {0, 2}}, {}, {0, 1}};
  auto& strict = prepared.strict_problem;
  for (dsa::BufferId id = 0; id < 4; ++id) {
    assert(strict.AddBuffer({id, 2, 2, {id, id + 1}}));
  }
  for (const auto& pair : prepared.pipeline_pairs) assert(strict.AddSeparation(pair));
  // Only two slots fit. The mandatory separations force 0 and 1 into one
  // slot and 2 and 3 into the other, so just one released pair overlaps.
  assert(strict.AddSeparation({0, 3}));
  assert(strict.AddSeparation({1, 3}));
  assert(strict.AddSeparation({1, 2}));
  assert(strict.AddReusePenalty({0, 1, 1}));
  assert(strict.AddReusePenalty({2, 3, 1, {{{0, 1}, {0, 1}}}}));
  return prepared;
}

void TestPipelineWeight() {
  const auto prepared = MakeProblem();
  const auto result = adapter::SolveWithPipelineIntent(prepared);
  assert(result.strict_status == dsa::SolveStatus::kNoFit);
  assert(result.result.status == dsa::SolveStatus::kFeasible);
  assert(result.relaxed_problem.has_value());
  assert(prepared.pipeline_pairs.size() == 2);
  const auto& relaxed = result.relaxed_problem.value();
  const auto& solution = result.result.solution.value();
  assert(relaxed.Separations().size() == 3);
  std::set<std::pair<dsa::BufferId, dsa::BufferId>> hard;
  for (const auto& pair : relaxed.Separations()) hard.emplace(pair.first, pair.second);
  assert(hard.size() == 3 && hard.count({0, 3}) && hard.count({1, 3}) && hard.count({1, 2}));
  assert(dsa::CountOverlappingPairs(relaxed, solution, prepared.pipeline_pairs) == 1);
  // The shared pair adds 10 to its ordinary unit penalty once. The window
  // on 2/3 still costs one and the disjoint pair 0/2 costs zero.
  assert(relaxed.ReusePenalties().at(1).windows.size() == 1);
  assert(dsa::EvaluateReusePenaltyContributions(relaxed, solution) == std::vector<uint64_t>({11, 1, 0}));
  assert(result.result.reuse_cost == 12);
  assert(adapter::SolveWithPipelineIntent(prepared, 7).result.reuse_cost == 9);
}

void TestStrictHeuristicMiss() {
  adapter::PreparedProblem prepared{dsa::DsaProblem::Create(2).value(), {}, {}, {}, {0}};
  auto& strict = prepared.strict_problem;
  for (dsa::BufferId id = 0; id < 5; ++id) {
    assert(strict.AddBuffer({id, 1, 1, {id, id + 1}}));
  }
  // Every clique of the five-cycle fits in two bytes, but alternating the
  // two addresses must leave one edge overlapping. Strict backtracking
  // would prove infeasibility before the adapter could report a miss.
  for (dsa::BufferId id = 0; id < 5; ++id) {
    const dsa::Separation edge{id, (id + 1) % 5};
    assert(strict.AddSeparation(edge));
    prepared.pipeline_pairs.push_back(edge);
  }

  const auto result = adapter::SolveWithPipelineIntent(prepared);
  assert(result.strict_status == dsa::SolveStatus::kHeuristicMiss);
  assert(result.result.status == dsa::SolveStatus::kFeasible);
  assert(result.relaxed_problem.has_value());
  assert(prepared.pipeline_pairs.size() == 5);
  const auto& relaxed = result.relaxed_problem.value();
  assert(relaxed.Separations().empty());
  assert(dsa::CountOverlappingPairs(relaxed, result.result.solution.value(), prepared.pipeline_pairs) == 1);
  assert(result.result.reuse_cost == 10);
}

void TestWeightOverflow() {
  const auto prepared = MakeProblem();
  // The first conversion fits exactly. The second would overflow the total
  // even though that pair would be disjoint in the final placement.
  try {
    (void)adapter::SolveWithPipelineIntent(prepared, std::numeric_limits<uint64_t>::max() - 2);
    assert(false && "expected pipeline penalty weight overflow");
  } catch (const pypto::InternalError& error) {
    assert(std::string(error.what()).find("weight overflow") != std::string::npos);
  }
  const auto& strict = prepared.strict_problem;
  assert(strict.Separations().size() == 5);
  assert(strict.ReusePenalties().size() == 2);
  assert(strict.ReusePenalties().front().weight == 1);
  assert(adapter::SolveWithPipelineIntent(prepared).result.reuse_cost == 12);
}

}  // namespace

int main() {
  TestPipelineWeight();
  TestStrictHeuristicMiss();
  TestWeightOverflow();
}
