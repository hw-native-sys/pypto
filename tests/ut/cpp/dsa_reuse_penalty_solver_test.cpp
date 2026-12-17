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

#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace dsa = pypto::ir::dsa;

void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

const dsa::DsaSolution& RequireSolution(const dsa::DsaResult& result, const std::string& message) {
  if (!result.solution.has_value()) throw std::runtime_error(message);
  return result.solution.value();
}

uint64_t OffsetOf(const dsa::DsaSolution& solution, dsa::BufferId id) {
  const uint64_t* offset = solution.Find(id);
  Require(offset != nullptr, "expected buffer " + std::to_string(id) + " to be placed");
  return *offset;
}

void TestFeasiblePackingAndTemporalConflict() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 128, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 4}},
      {1, 64, 32, 0, {2, 6}},
      {2, 64, 32, 0, {6, 8}},
  };

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "expected a feasible temporal packing");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) !=
              OffsetOf(RequireSolution(result, "expected solution"), 1),
          "lifetime-overlapping buffers must be disjoint");
  Require(result.objective.max_peak <= 128, "feasible placement must respect capacity");
  Require(dsa::ValidateSolution(problem, RequireSolution(result, "expected solution")).empty(),
          "solver result must pass independent validation");
}

// The deterministic greedy orders miss this placement. Disable shuffled
// restarts in both tests so the standard library cannot bypass exact search.
dsa::DsaProblem GreedyMissProblem() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 16, {}}};
  problem.buffers = {
      {0, 6, 2, 0, {3, 5}}, {1, 6, 2, 0, {2, 7}}, {2, 4, 4, 0, {4, 5}},
      {3, 8, 4, 0, {0, 3}}, {4, 2, 2, 0, {5, 7}}, {5, 1, 1, 0, {5, 10}},
  };

  return problem;
}

void TestExactFallbackRecoversGreedyMiss() {
  const auto problem = GreedyMissProblem();
  dsa::DsaSolution witness;
  witness.offsets = {{0, 4}, {1, 10}, {2, 0}, {3, 0}, {4, 0}, {5, 2}};
  Require(dsa::ValidateSolution(problem, witness).empty(),
          "strict witness must prove that the characterization instance fits");

  const dsa::DsaResult result = dsa::CanonicalGreedySolver({0, 0}).Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "exact fallback must recover a witness missed by canonical greedy");
  Require(result.statistics.exact_fallback_used && result.statistics.exact_search_complete,
          "the characterization instance must exercise a complete exact fallback");
  Require(dsa::ValidateSolution(problem, RequireSolution(result, "expected exact solution")).empty(),
          "exact fallback witness must pass independent validation");
}

void TestExactFallbackReportsBudgetExhaustion() {
  const auto problem = GreedyMissProblem();
  const dsa::CanonicalGreedyOptions options{0, 0, 1};
  const dsa::DsaResult result = dsa::CanonicalGreedySolver(options).Solve(problem);
  Require(result.status == dsa::SolveStatus::kSearchExhausted && !result.solution.has_value(),
          "a truncated exact fallback must not report a false capacity failure");
  Require(result.statistics.exact_fallback_used && !result.statistics.exact_search_complete &&
              result.statistics.exact_candidates_evaluated == 1,
          "search-exhaustion statistics must expose the bounded fallback");
}

void TestExplicitHardSeparation() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 128, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 2}},
      {1, 64, 32, 0, {2, 4}},
  };
  problem.separations = {{0, 1}};

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "expected separated lifetime-disjoint buffers to fit");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) !=
              OffsetOf(RequireSolution(result, "expected solution"), 1),
          "explicit separation must prevent address reuse");
}

void TestSameBaseOrDisjointPlacement() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 96, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 2}},
      {1, 48, 32, 0, {2, 4}},
  };
  problem.same_base_or_disjoint = {{0, 1}};

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "same-base in-place reuse must fit when unequal extents cannot fit disjointly");
  const dsa::DsaSolution& solution = RequireSolution(result, "expected solution");
  Require(OffsetOf(solution, 0) == OffsetOf(solution, 1),
          "same-base-or-disjoint relation must permit unequal extents at one base");
  Require(dsa::ValidateSolution(problem, solution).empty(),
          "same-base in-place placement must pass independent validation");

  dsa::DsaSolution corrupted = solution;
  corrupted.offsets[1] = 32;
  Require(!dsa::ValidateSolution(problem, corrupted).empty(),
          "independent validation must reject staggered overlap");
}

void TestSameBaseHoleInBlockedRange() {
  // A larger buffer lands at 4. The smaller one can fit only at exactly
  // that base, even though 2 is aligned and outside the reserved prefix.
  dsa::DsaProblem problem;
  problem.pools = {{0, 12, {{0, 2}}}};
  problem.buffers = {{0, 8, 4, 0, {0, 1}}, {1, 6, 2, 0, {1, 2}}};
  problem.same_base_or_disjoint = {{0, 1}};
  const dsa::CanonicalGreedySolver solver;
  const auto shared = solver.Solve(problem);
  Require(shared.statistics.first_fit_seed_feasible && !shared.statistics.exact_fallback_used,
          "first fit must preserve the single legal base");
  const auto& solution = RequireSolution(shared, "expected a shared base");
  Require(OffsetOf(solution, 0) == 4 && OffsetOf(solution, 1) == 4, "expected equal nonzero bases");

  problem.separations = {{1, 0}};
  Require(solver.Solve(problem).status == dsa::SolveStatus::kNoFit,
          "a mandatory separation must block even the equal base");
}

void TestWeightedPenaltyAvoidance() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 128, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 2}},
      {1, 64, 32, 0, {2, 4}},
      {2, 64, 32, 0, {4, 6}},
  };
  problem.reuse_penalties = {
      {0, 1, 10},
      {0, 2, 1},
      {1, 2, 1},
  };

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "expected weighted instance to fit");
  Require(result.objective.reuse_cost == 1, "canonical greedy must avoid the weight-10 overlap");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) !=
              OffsetOf(RequireSolution(result, "expected solution"), 1),
          "the highest-weight pair should be separated");
  Require(dsa::EvaluateObjective(problem, RequireSolution(result, "expected solution")).reuse_cost == 1,
          "independent objective evaluation must match the solver result");
}

void TestReusePenaltyContributions() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 64, {}}};
  problem.buffers = {{9, 32, 8, 0, {0, 1}}, {3, 32, 8, 0, {1, 2}}, {17, 16, 8, 0, {2, 3}}};
  problem.reuse_penalties = {{9, 3, 2},
                             {9, 3, 7, {{{0, 8}, {0, 8}}, {{4, 12}, {4, 12}}}},
                             {9, 3, 11, {{{16, 24}, {0, 8}}}},
                             {3, 17, 5}};
  Require(dsa::ValidateProblem(problem).empty(), "the weighted whole and window records must be valid");

  // At a shared base both seven-weight alternatives overlap and charge once. The
  // eleven-weight window stays inactive even though its allocation roots overlap.
  const dsa::DsaSolution shared{{{9, 0}, {3, 0}, {17, 32}}};
  Require(dsa::ValidateSolution(problem, shared).empty(), "the shared-base placement must be valid");
  Require(dsa::EvaluateReusePenaltyContributions(problem, shared) == std::vector<uint64_t>{2, 7, 0, 0} &&
              dsa::EvaluateObjective(problem, shared).reuse_cost == 9,
          "per-record contributions must agree with the objective and exclude touching ranges");

  // Shifting buffer 3 turns off both seven-weight alternatives and activates
  // the differently oriented eleven-weight window and the last whole edge.
  const dsa::DsaSolution shifted{{{9, 0}, {3, 16}, {17, 32}}};
  Require(dsa::ValidateSolution(problem, shifted).empty(), "the shifted placement must be valid");
  Require(dsa::EvaluateReusePenaltyContributions(problem, shifted) == std::vector<uint64_t>{2, 0, 11, 5} &&
              dsa::EvaluateObjective(problem, shifted).reuse_cost == 18,
          "contributions must preserve record order and paired window orientation");
}

void TestPenaltyFreeRetryPreservesGeometryOrders() {
  // Replaying the priced orders without costs still fails. Regenerating
  // the incident-weight order with zero weights puts buffer 1 before 2.
  dsa::DsaProblem problem;
  problem.pools = {{0, 7, {}}};
  problem.buffers = {{0, 2, 1, 0, {4, 8}}, {1, 3, 1, 0, {3, 7}}, {2, 3, 1, 0, {2, 4}}, {3, 2, 1, 0, {6, 9}}};
  const dsa::CanonicalGreedySolver solver({0, 0, 0});
  const auto baseline = solver.Solve(problem);
  // Full-span windows use a different soft-neighbor representation.
  const dsa::ReusePenalty whole{2, 3, 1};
  const dsa::ReusePenalty windowed{2, 3, 7, {{{0, 3}, {0, 2}}}};
  for (const auto& penalty : {whole, windowed}) {
    problem.reuse_penalties = {penalty};
    Require(dsa::ValidateSolution(problem, RequireSolution(baseline, "geometry alone must fit")).empty(),
            "the new preference must leave the baseline placement feasible");
    const auto priced = solver.Solve(problem);
    const auto& solution = RequireSolution(priced, "geometry-only orders must recover feasible placement");
    Require(!priced.statistics.exact_fallback_used && dsa::ValidateSolution(problem, solution).empty(),
            "constructive retry must succeed with a valid placement");
    Require(priced.objective.reuse_cost == dsa::EvaluateObjective(problem, solution).reuse_cost &&
                priced.objective.reuse_cost == penalty.weight,
            "retry must still charge the original penalty");
  }
}

void TestPenaltyFreeRetryRanksAllRecoveredPlacements() {
  // The first feasible retry puts buffers 0 and 4 together, and 1 and 3
  // together (cost 4). A later retry overlaps only the penalized pair 0,3.
  dsa::DsaProblem problem;
  problem.pools = {{0, 7, {}}};
  problem.buffers = {{0, 2, 1, 0, {4, 8}},
                     {1, 2, 1, 0, {3, 6}},
                     {2, 3, 1, 0, {5, 9}},
                     {3, 2, 1, 0, {0, 3}},
                     {4, 2, 1, 0, {0, 4}}};
  problem.reuse_penalties = {{0, 3, 1}, {0, 4, 2}, {1, 3, 2}};
  const auto result = dsa::CanonicalGreedySolver({0, 0, 0}).Solve(problem);
  const auto& solution = RequireSolution(result, "expected a constructive retry");
  Require(dsa::ValidateSolution(problem, solution).empty() && !result.statistics.exact_fallback_used,
          "the selected retry must be feasible without exact search");
  Require(result.objective.reuse_cost == 1 && result.objective.max_peak == 7 &&
              dsa::EvaluateReusePenaltyContributions(problem, solution) == std::vector<uint64_t>{1, 0, 0},
          "all feasible retries must compete under the original weights");
  Require(result.diagnostics.size() == 1, "report the retry once even when a later order improves it");
}

void TestCapacityNoFit() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 128, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 4}},
      {1, 64, 32, 0, {0, 4}},
      {2, 64, 32, 0, {0, 4}},
  };

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kNoFit && !result.solution.has_value(),
          "three co-live 64-byte buffers cannot fit in 128 bytes");
  Require(result.statistics.exact_fallback_used && result.statistics.exact_search_complete,
          "kNoFit must be backed by a complete exact search");
}

void TestAlignmentAndReservedRanges() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 256, {{0, 32}, {96, 128}}}};
  problem.buffers = {
      {0, 48, 32, 0, {0, 2}},
      {1, 64, 64, 0, {0, 2}},
  };

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "expected aligned placement around reserved ranges");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) % 32 == 0,
          "buffer 0 must satisfy 32-byte alignment");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 1) % 64 == 0,
          "buffer 1 must satisfy 64-byte alignment");
  Require(dsa::ValidateSolution(problem, RequireSolution(result, "expected solution")).empty(),
          "aligned placement must avoid both reserved ranges");
}

void TestDeterministicResult() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 192, {}}};
  problem.buffers = {
      {7, 64, 32, 0, {0, 2}},
      {3, 64, 32, 0, {2, 4}},
      {9, 64, 32, 0, {4, 6}},
      {1, 64, 32, 0, {6, 8}},
  };
  problem.reuse_penalties = {
      {7, 3, 5},
      {7, 9, 2},
      {3, 1, 4},
      {9, 1, 1},
  };
  const dsa::CanonicalGreedyOptions options{17, 5};

  const dsa::DsaResult first = dsa::CanonicalGreedySolver(options).Solve(problem);
  const dsa::DsaResult second = dsa::CanonicalGreedySolver(options).Solve(problem);
  Require(first.status == dsa::SolveStatus::kFeasible && first.solution.has_value(),
          "first deterministic solve must be feasible");
  Require(second.status == dsa::SolveStatus::kFeasible && second.solution.has_value(),
          "second deterministic solve must be feasible");
  Require(RequireSolution(first, "expected first solution").offsets ==
              RequireSolution(second, "expected second solution").offsets,
          "same seed and problem must produce identical offsets");
  Require(first.objective.reuse_cost == second.objective.reuse_cost,
          "same seed and problem must produce identical objective");
  Require(first.statistics.candidate_offsets_evaluated == second.statistics.candidate_offsets_evaluated,
          "deterministic solve must evaluate the same number of candidates");
}

void TestSecondaryPeakObjective() {
  // Size order peaks at 13. Birth order places buffer 0 before buffer 3
  // and reaches 12 without relying on a shuffled restart.
  dsa::DsaProblem problem;
  problem.pools = {{0, 13, {}}};
  problem.buffers = {
      {0, 5, 1, 0, {2, 8}},
      {1, 5, 1, 0, {5, 8}},
      {2, 2, 1, 0, {5, 8}},
      {3, 6, 1, 0, {3, 5}},
  };

  const dsa::DsaResult result = dsa::CanonicalGreedySolver({0, 0}).Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "secondary-objective instance must fit");
  Require(result.objective.reuse_cost == 0, "instance has no reuse penalties");
  Require(result.objective.total_peak == 12 && result.objective.max_peak == 12,
          "canonical greedy must retain the lowest peak found on a reuse-cost tie");
}

void TestRejectsPenaltyOnLifetimeConflict() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 128, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 4}},
      {1, 64, 32, 0, {2, 6}},
  };
  problem.reuse_penalties = {{0, 1, 1}};

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kInvalidProblem && !result.solution.has_value(),
          "soft edges on lifetime-conflicting buffers must be rejected");
}

void TestPipelineOnlyRelaxation() {
  dsa::DsaProblem strict;
  strict.pools = {{0, 128, {}}};
  strict.buffers = {
      {0, 64, 32, 0, {0, 2}},
      {1, 64, 32, 0, {2, 4}},
      {2, 64, 32, 0, {3, 5}},
  };
  strict.separations = {{0, 1}, {0, 2}};

  const dsa::DsaResult strict_result = dsa::CanonicalGreedySolver().Solve(strict);
  Require(strict_result.status == dsa::SolveStatus::kNoFit,
          "three pairwise-separated buffers cannot fit in two slots");

  const dsa::DsaProblem relaxed = dsa::RelaxSeparationsToPenalties(strict, {{0, 1}}, 1);
  Require(relaxed.separations.size() == 1 && relaxed.separations[0].first == 0 &&
              relaxed.separations[0].second == 2,
          "only the selected pipeline relation may be relaxed");
  Require(relaxed.reuse_penalties.size() == 1 && relaxed.reuse_penalties[0].first == 0 &&
              relaxed.reuse_penalties[0].second == 1 && relaxed.reuse_penalties[0].weight == 1,
          "the relaxed pipeline relation must become a unit penalty");

  const dsa::DsaResult relaxed_result = dsa::CanonicalGreedySolver().Solve(relaxed);
  Require(relaxed_result.status == dsa::SolveStatus::kFeasible && relaxed_result.solution.has_value(),
          "pipeline-only relaxation must recover a capacity-fitting placement");
  Require(
      dsa::CountOverlappingPairs(strict, RequireSolution(relaxed_result, "expected solution"), {{0, 1}}) == 1,
      "the selected fallback activates exactly the relaxed pair");
  Require(dsa::ValidateSolution(relaxed, RequireSolution(relaxed_result, "expected solution")).empty(),
          "the relaxed placement must retain every non-pipeline hard constraint");
}

void TestRelaxedPairCanRemainInactive() {
  dsa::DsaProblem strict;
  strict.pools = {{0, 128, {}}};
  strict.buffers = {
      {0, 64, 32, 0, {0, 2}},
      {1, 64, 32, 0, {2, 4}},
  };
  strict.separations = {{0, 1}};
  const dsa::DsaProblem relaxed = dsa::RelaxSeparationsToPenalties(strict, {{0, 1}}, 1);
  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(relaxed);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "relaxed two-buffer problem must fit");
  Require(result.objective.reuse_cost == 0 &&
              dsa::CountOverlappingPairs(strict, RequireSolution(result, "expected solution"), {{0, 1}}) == 0,
          "a relaxed relation emits no warning when the selected placement still separates it");
}

void TestPipelineRelaxationIgnoresLifetimeConflict() {
  dsa::DsaProblem strict;
  strict.pools = {{0, 192, {}}};
  strict.buffers = {
      {0, 64, 32, 0, {0, 4}},
      {1, 64, 32, 0, {2, 6}},
      {2, 64, 32, 0, {6, 8}},
  };
  strict.separations = {{0, 1}, {1, 2}};

  const dsa::DsaProblem relaxed = dsa::RelaxSeparationsToPenalties(strict, {{0, 1}, {1, 2}}, 1);
  Require(relaxed.separations.empty(), "selected typed separations must be removed");
  Require(relaxed.reuse_penalties.size() == 1 && relaxed.reuse_penalties[0].first == 1 &&
              relaxed.reuse_penalties[0].second == 2,
          "only the lifetime-compatible pipeline relation may become a soft edge");
  Require(dsa::ValidateProblem(relaxed).empty(),
          "mixed co-live/disjoint pipeline fallback must remain a valid DSA-RP problem");

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(relaxed);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "mixed pipeline fallback must remain solvable");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) !=
              OffsetOf(RequireSolution(result, "expected solution"), 1),
          "ordinary lifetime interference must remain hard after typed relaxation");
}

void TestIndependentValidationRejectsCorruption() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 128, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 4}},
      {1, 64, 32, 0, {0, 4}},
  };

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "expected a valid baseline placement");

  dsa::DsaSolution corrupted = RequireSolution(result, "expected solution");
  corrupted.offsets[1] = corrupted.offsets[0];
  Require(!dsa::ValidateSolution(problem, corrupted).empty(),
          "independent validation must reject an overlapping hard conflict");

  corrupted = RequireSolution(result, "expected solution");
  corrupted.offsets[0] = 1;
  Require(!dsa::ValidateSolution(problem, corrupted).empty(),
          "independent validation must reject misalignment");
}

void TestPairedWindowsFollowTheirBuffers() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 64, {}}};
  problem.buffers = {{3, 32, 4, 0, {2, 4}}, {9, 32, 4, 0, {0, 2}}};
  problem.reuse_penalties = {{9, 3, 1, {{{0, 4}, {16, 20}}}}};
  // Brute force every feasible pair of aligned placements, independently
  // translating both stored windows. The roots overlap at all three sample
  // placements (0,0), (16,0), (20,0), but only the middle one is charged.
  for (uint64_t old_base = 0; old_base <= 32; old_base += 4) {
    for (uint64_t next_base = 0; next_base <= 32; next_base += 4) {
      const uint64_t wanted = old_base < next_base + 20 && next_base + 16 < old_base + 4;
      const dsa::DsaSolution solution{{{9, old_base}, {3, next_base}}};
      Require(dsa::EvaluateObjective(problem, solution).reuse_cost == wanted,
              "window geometry must agree with independent translation");
    }
  }
}

void TestWindowAlternativesKeepPathEndpointsPaired() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 320, {}}};
  problem.buffers = {{0, 160, 32, 0, {0, 1}}, {1, 96, 32, 0, {1, 2}}};
  problem.reuse_penalties = {{0, 1, 1, {{{0, 32}, {0, 32}}, {{128, 160}, {64, 96}}}}};
  Require(dsa::ValidateProblem(problem).empty(), "paired path windows must form a valid problem");
  for (uint64_t base = 0; base <= 128; base += 32) {
    const uint64_t expected = (base == 0 || base == 64) ? 1 : 0;
    Require(dsa::EvaluateObjective(problem, {{{0, 0}, {1, base}}}).reuse_cost == expected,
            "only endpoints from the same path may activate a charge");
  }
}

void TestAlignedWindowBoundaryCanAvoidCostInsideAnotherBuffer() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 40, {{0, 8}}}};
  problem.buffers = {{11, 32, 4, 0, {0, 1}}, {3, 16, 4, 0, {1, 2}}};
  problem.reuse_penalties = {{11, 3, 1, {{{0, 7}, {0, 4}}}}};
  const auto result = dsa::CanonicalGreedySolver().Solve(problem);
  const auto& solution = RequireSolution(result, "paired windows fit next to the reserved address range");
  Require(dsa::ValidateSolution(problem, solution).empty(), "placement must respect the reservation");
  Require(OffsetOf(solution, 11) == 8 && OffsetOf(solution, 3) == 16 && result.objective.reuse_cost == 0,
          "solver must align the window exit at 15 rather than use the full root end at 40");
  Require(result.objective.total_peak == 40 && result.objective.max_peak == 40,
          "cost avoidance inside the larger allocation must preserve its peak");
}

void TestWindowAlternativesChargeOnceAndAvoidCounterOverflow() {
  const uint64_t max = std::numeric_limits<uint64_t>::max();
  dsa::DsaProblem problem;
  problem.pools = {{0, 40, {{0, 8}}}};
  problem.buffers = {{11, 32, 4, 0, {0, 1}}, {3, 16, 4, 0, {1, 2}}};
  problem.reuse_penalties = {{11, 3, max, {{{0, 4}, {0, 4}}, {{0, 4}, {0, 4}}, {{16, 20}, {0, 4}}}}};
  Require(dsa::ValidateProblem(problem).empty(), "one group may have the maximum representable weight");
  for (uint64_t position = 8; position <= 24; position += 4) {
    const dsa::DsaSolution sample{{{11, 8}, {3, position}}};
    Require(
        dsa::EvaluateObjective(problem, sample).reuse_cost == ((position == 8 || position == 24) ? max : 0),
        "a repeated view activates one charge and disjoint activation domains have a zero-cost gap");
  }
  const auto result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.objective.reuse_cost == 0 &&
              OffsetOf(RequireSolution(result, "maximum-weight group must preserve feasible placements"),
                       3) == 12,
          "scanning two domains of one large group must not overflow");
}

void TestWindowValidationAndRelaxationPreserveGeometry() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 64, {}}};
  problem.buffers = {{0, 32, 4, 0, {0, 1}}, {1, 32, 4, 0, {1, 2}}, {2, 32, 4, 0, {2, 3}}};
  problem.separations = {{0, 1}, {1, 2}};
  problem.reuse_penalties = {{1, 0, 4, {{{16, 20}, {0, 4}}}}, {0, 1, 2}};
  const auto relaxed = dsa::RelaxSeparationsToPenalties(problem, {{1, 2}, {1, 0}, {0, 1}}, 1);
  Require(relaxed.separations.empty() && relaxed.reuse_penalties.size() == 3 &&
              dsa::ValidateProblem(relaxed).empty(),
          "relaxing the same pair and an unrelated pair preserves the window group and combines only whole "
          "records");
  Require(dsa::EvaluateObjective(relaxed, {{{0, 0}, {1, 0}, {2, 0}}}).reuse_cost == 4,
          "both pipeline penalties and the original whole record activate without window overlap");
  Require(dsa::EvaluateObjective(relaxed, {{{0, 16}, {1, 0}, {2, 0}}}).reuse_cost == 8,
          "shifting one root additionally activates its preserved, independently oriented window group");

  problem.reuse_penalties.front().windows.front().first = {1, 33};
  Require(!dsa::ValidateProblem(problem).empty(), "a window cannot extend beyond its allocation");
  problem.reuse_penalties.front().windows.front().first = {4, 4};
  Require(!dsa::ValidateProblem(problem).empty(), "an empty half-open window is invalid");
}

bool SharesByte(const dsa::DsaSolution& placement, const dsa::ReusePenalty& penalty) {
  const auto first = OffsetOf(placement, penalty.first);
  const auto second = OffsetOf(placement, penalty.second);
  for (const auto& window : penalty.windows) {
    for (uint64_t x = window.first.begin; x < window.first.end; ++x) {
      for (uint64_t y = window.second.begin; y < window.second.end; ++y) {
        if (first + x == second + y) return true;
      }
    }
  }
  return false;
}

void TestPairedWindowByteOracle() {
  // Enumerate individual byte addresses independently of the solver's
  // translated boundary arithmetic, including reversed operand order.
  dsa::DsaProblem problem;
  problem.pools = {{0, 16, {}}};
  problem.buffers = {{0, 6, 1, 0, {0, 1}}, {1, 4, 1, 0, {1, 2}}};
  problem.reuse_penalties = {{0, 1, 3, {{{0, 2}, {1, 4}}, {{3, 6}, {0, 3}}}}, {1, 0, 5, {{{1, 2}, {2, 6}}}}};
  for (uint64_t a = 0; a <= 10; ++a) {
    for (uint64_t b = 0; b <= 12; ++b) {
      const dsa::DsaSolution placement{{{0, a}, {1, b}}};
      std::vector<uint64_t> expected;
      uint64_t total = 0;
      for (const auto& penalty : problem.reuse_penalties) {
        expected.push_back(SharesByte(placement, penalty) ? penalty.weight : 0);
        total += expected.back();
      }
      Require(dsa::EvaluateReusePenaltyContributions(problem, placement) == expected,
              "paired contributions must match the shared bytes");
      Require(dsa::EvaluateObjective(problem, placement).reuse_cost == total,
              "independent records must add exactly once per active record");
    }
  }
}

void TestWindowTranslationAtMaximumAddress() {
  const auto max = std::numeric_limits<uint64_t>::max();
  dsa::DsaProblem problem;
  problem.pools = {{0, max, {{0, max - 63}}}};
  problem.buffers = {{0, 63, 1, 0, {0, 1}}, {1, 32, 16, 0, {1, 2}}};
  problem.reuse_penalties = {{0, 1, 1, {{{0, 63}, {0, 1}}}}};
  const auto result = dsa::CanonicalGreedySolver().Solve(problem);
  const auto& solution = RequireSolution(result, "the aligned candidate past UINT64_MAX is discarded");
  Require(OffsetOf(solution, 0) == max - 63 && OffsetOf(solution, 1) == max - 63,
          "the shared near-maximum base still fits");
  Require(result.objective.reuse_cost == 1 && result.objective.max_peak == max,
          "a valid translated endpoint at UINT64_MAX must not be lost to overflow");
}

}  // namespace

int main() {
  try {
    TestFeasiblePackingAndTemporalConflict();
    TestExactFallbackRecoversGreedyMiss();
    TestExactFallbackReportsBudgetExhaustion();
    TestExplicitHardSeparation();
    TestSameBaseOrDisjointPlacement();
    TestSameBaseHoleInBlockedRange();
    TestWeightedPenaltyAvoidance();
    TestReusePenaltyContributions();
    TestCapacityNoFit();
    TestPenaltyFreeRetryPreservesGeometryOrders();
    TestPenaltyFreeRetryRanksAllRecoveredPlacements();
    TestAlignmentAndReservedRanges();
    TestDeterministicResult();
    TestSecondaryPeakObjective();
    TestRejectsPenaltyOnLifetimeConflict();
    TestPipelineOnlyRelaxation();
    TestRelaxedPairCanRemainInactive();
    TestPipelineRelaxationIgnoresLifetimeConflict();
    TestIndependentValidationRejectsCorruption();
    TestPairedWindowsFollowTheirBuffers();
    TestWindowAlternativesKeepPathEndpointsPaired();
    TestAlignedWindowBoundaryCanAvoidCostInsideAnotherBuffer();
    TestWindowAlternativesChargeOnceAndAvoidCounterOverflow();
    TestWindowValidationAndRelaxationPreserveGeometry();
    TestPairedWindowByteOracle();
    TestWindowTranslationAtMaximumAddress();
  } catch (const std::exception& error) {
    std::cerr << "DSA-RP solver test failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
