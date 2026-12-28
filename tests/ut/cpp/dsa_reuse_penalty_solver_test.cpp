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
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace dsa = pypto::ir::dsa;

void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

dsa::DsaProblem MakeProblem(uint64_t capacity, std::initializer_list<dsa::Buffer> buffers,
                            std::initializer_list<dsa::AddressRange> reserved = {}) {
  auto problem = dsa::DsaProblem::Create(capacity);
  Require(problem.has_value(), "valid capacity");
  for (const auto& range : reserved) Require(problem->Reserve(range), "valid reserved range");
  for (const auto& buffer : buffers) Require(problem->AddBuffer(buffer), "valid buffer");
  return std::move(*problem);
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
  auto problem = MakeProblem(128, {{0, 64, 32, {0, 4}}, {1, 64, 32, {2, 6}}, {2, 64, 32, {6, 8}}});

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "expected a feasible temporal packing");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) !=
              OffsetOf(RequireSolution(result, "expected solution"), 1),
          "lifetime-overlapping buffers must be disjoint");
  Require(dsa::PeakUsage(problem, RequireSolution(result, "expected solution")) <= 128,
          "feasible placement must respect capacity");
  Require(dsa::ValidateSolution(problem, RequireSolution(result, "expected solution")).empty(),
          "solver result must pass independent validation");
}

// The deterministic greedy orders miss this placement. Disable shuffled
// restarts so the standard library cannot bypass exact search.
dsa::DsaProblem GreedyMissProblem() {
  auto problem = MakeProblem(16, {{0, 6, 2, {3, 5}},
                                  {1, 6, 2, {2, 7}},
                                  {2, 4, 4, {4, 5}},
                                  {3, 8, 4, {0, 3}},
                                  {4, 2, 2, {5, 7}},
                                  {5, 1, 1, {5, 10}}});

  return problem;
}

void RequireHeuristicMiss(const dsa::DsaResult& result) {
  Require(result.status == dsa::SolveStatus::kHeuristicMiss && !result.solution && !result.capacity_conflict,
          "a greedy miss must leave feasibility undecided");
  Require(!result.statistics.first_fit_seed_feasible && result.statistics.orders_evaluated > 0 &&
              !result.statistics.exact_fallback_used && !result.statistics.exact_search_complete &&
              result.statistics.exact_candidates_evaluated == 0,
          "a heuristic miss must stop after the initial placement attempts");
}

void TestExactFallbackRecoversGreedyMiss() {
  const auto problem = GreedyMissProblem();
  dsa::DsaSolution witness;
  witness.offsets = {{0, 4}, {1, 10}, {2, 0}, {3, 0}, {4, 0}, {5, 2}};
  Require(dsa::ValidateSolution(problem, witness).empty(),
          "strict witness must prove that the characterization instance fits");

  const dsa::CanonicalGreedySolver solver({0, 0});
  const auto initial = solver.SolveHeuristics(problem);
  RequireHeuristicMiss(initial);
  const auto result = solver.Solve(problem);
  Require(initial.statistics.orders_evaluated == result.statistics.orders_evaluated,
          "without penalties the full solve must go directly from the initial orders to exact search");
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
  auto problem = MakeProblem(128, {{0, 64, 32, {0, 2}}, {1, 64, 32, {2, 4}}});
  Require(problem.AddSeparation({0, 1}), "valid separations");

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "expected separated lifetime-disjoint buffers to fit");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) !=
              OffsetOf(RequireSolution(result, "expected solution"), 1),
          "explicit separation must prevent address reuse");
}

void TestSameBaseOrDisjointPlacement() {
  auto problem = MakeProblem(96, {{0, 64, 32, {0, 2}}, {1, 48, 32, {2, 4}}});
  Require(problem.AddSameBaseOrDisjoint({0, 1}), "valid same base or disjoint");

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
  auto problem = MakeProblem(12, {{0, 8, 4, {0, 1}}, {1, 6, 2, {1, 2}}}, {{0, 2}});
  Require(problem.AddSameBaseOrDisjoint({0, 1}), "valid same base or disjoint");
  const dsa::CanonicalGreedySolver solver;
  const auto shared = solver.Solve(problem);
  Require(shared.statistics.first_fit_seed_feasible && shared.statistics.selected_first_fit_seed &&
              !shared.statistics.exact_fallback_used,
          "first fit must preserve the single legal base");
  const auto& solution = RequireSolution(shared, "expected a shared base");
  Require(OffsetOf(solution, 0) == 4 && OffsetOf(solution, 1) == 4, "expected equal nonzero bases");

  Require(problem.AddSeparation({1, 0}), "valid separations");
  Require(solver.Solve(problem).status == dsa::SolveStatus::kNoFit,
          "a mandatory separation must block even the equal base");
}

void TestWeightedPenaltyAvoidance() {
  auto problem = MakeProblem(128, {{0, 64, 32, {0, 2}}, {1, 64, 32, {2, 4}}, {2, 64, 32, {4, 6}}});
  Require(problem.AddReusePenalty({0, 1, 10}), "valid reuse penalties");
  Require(problem.AddReusePenalty({0, 2, 1}), "valid reuse penalties");
  Require(problem.AddReusePenalty({1, 2, 1}), "valid reuse penalties");

  const dsa::CanonicalGreedySolver solver;
  const auto initial = solver.SolveHeuristics(problem);
  const auto result = solver.Solve(problem);
  Require(initial.status == dsa::SolveStatus::kFeasible && initial.solution &&
              initial.solution->offsets == RequireSolution(result, "expected weighted placement").offsets &&
              initial.reuse_cost == result.reuse_cost && initial.statistics.orders_evaluated <= 7 &&
              !initial.statistics.exact_fallback_used,
          "both entry points must select the same placement from first fit and the initial priced orders");
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "expected weighted instance to fit");
  Require(result.statistics.first_fit_seed_feasible && !result.statistics.selected_first_fit_seed,
          "a cheaper priced placement must beat a feasible first-fit attempt");
  Require(result.reuse_cost == 1, "canonical greedy must avoid the weight-10 overlap");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) !=
              OffsetOf(RequireSolution(result, "expected solution"), 1),
          "the highest-weight pair should be separated");
  Require(dsa::EvaluateReuseCost(problem, RequireSolution(result, "expected solution")) == 1,
          "independent objective evaluation must match the solver result");
}

void TestOnlyReuseEdgesRankLayouts() {
  // The two live inputs must be disjoint. A later refill can reuse either
  // address, but only the first input has a potentially outstanding read.
  auto problem = MakeProblem(256, {{0, 64, 32, {0, 2}}, {1, 64, 32, {1, 3}}, {2, 64, 32, {3, 4}}});
  const dsa::CanonicalGreedySolver solver;
  const auto baseline = solver.Solve(problem);
  const auto& initial = RequireSolution(baseline, "the baseline must fit");
  Require(OffsetOf(initial, 0) == OffsetOf(initial, 2), "first fit reuses the first input");
  Require(problem.AddReusePenalty({0, 2, 1}), "valid refill edge");
  Require(dsa::EvaluateReuseCost(problem, initial) == 1, "the original placement activates one edge");

  const auto priced = solver.Solve(problem);
  const auto& selected = RequireSolution(priced, "the priced problem must fit");
  Require(priced.reuse_cost == 0 && OffsetOf(selected, 1) == OffsetOf(selected, 2),
          "the refill can use the second input's storage");
  const dsa::DsaSolution shifted{{{0, 0}, {1, 128}, {2, 128}}};
  Require(dsa::ValidateSolution(problem, shifted).empty() &&
              dsa::EvaluateReuseCost(problem, shifted) == priced.reuse_cost,
          "moving a disjoint pair across a midpoint must not change its cost");
}

void TestReusePenaltyContributions() {
  auto problem = MakeProblem(64, {{9, 32, 8, {0, 1}}, {3, 32, 8, {1, 2}}, {17, 16, 8, {2, 3}}});
  Require(problem.AddReusePenalty({9, 3, 2}), "valid reuse penalties");
  Require(problem.AddReusePenalty({9, 3, 7, {{{0, 8}, {0, 8}}, {{4, 12}, {4, 12}}}}),
          "valid reuse penalties");
  Require(problem.AddReusePenalty({9, 3, 11, {{{16, 24}, {0, 8}}}}), "valid reuse penalties");
  Require(problem.AddReusePenalty({3, 17, 5}), "valid reuse penalties");

  // At a shared base both seven-weight alternatives overlap and charge once. The
  // eleven-weight window stays inactive even though its allocation roots overlap.
  const dsa::DsaSolution shared{{{9, 0}, {3, 0}, {17, 32}}};
  Require(dsa::ValidateSolution(problem, shared).empty(), "the shared-base placement must be valid");
  Require(dsa::EvaluateReusePenaltyContributions(problem, shared) == std::vector<uint64_t>{2, 7, 0, 0} &&
              dsa::EvaluateReuseCost(problem, shared) == 9,
          "per-record contributions must agree with the objective and exclude touching ranges");

  // Shifting buffer 3 turns off both seven-weight alternatives and activates
  // the differently oriented eleven-weight window and the last whole edge.
  const dsa::DsaSolution shifted{{{9, 0}, {3, 16}, {17, 32}}};
  Require(dsa::ValidateSolution(problem, shifted).empty(), "the shifted placement must be valid");
  Require(dsa::EvaluateReusePenaltyContributions(problem, shifted) == std::vector<uint64_t>{2, 0, 11, 5} &&
              dsa::EvaluateReuseCost(problem, shifted) == 18,
          "contributions must preserve record order and paired window orientation");
}

void TestPenaltyFreeRetryPreservesGeometryOrders() {
  // Replaying the priced orders without costs still fails. Regenerating
  // the incident-weight order with zero weights puts buffer 1 before 2.
  auto geometry =
      MakeProblem(7, {{0, 2, 1, {4, 8}}, {1, 3, 1, {3, 7}}, {2, 3, 1, {2, 4}}, {3, 2, 1, {6, 9}}});
  const dsa::CanonicalGreedySolver solver({0, 0, 0});
  const auto baseline = solver.Solve(geometry);
  // Full-span windows use a different soft-neighbor representation.
  const dsa::ReusePenalty whole{2, 3, 1};
  const dsa::ReusePenalty windowed{2, 3, 7, {{{0, 3}, {0, 2}}}};
  for (const auto& penalty : {whole, windowed}) {
    auto problem = geometry;
    Require(problem.AddReusePenalty(penalty), "valid retry edge");
    Require(dsa::ValidateSolution(problem, RequireSolution(baseline, "geometry alone must fit")).empty(),
            "the new preference must leave the baseline placement feasible");
    // A zero exact budget still permits penalty-free recovery in the full solver.
    const auto initial = solver.SolveHeuristics(problem);
    RequireHeuristicMiss(initial);
    const auto priced = solver.Solve(problem);
    Require(priced.statistics.orders_evaluated > initial.statistics.orders_evaluated,
            "only the full solver should retry orders without penalty guidance");
    const auto& solution = RequireSolution(priced, "geometry-only orders must recover feasible placement");
    Require(!priced.statistics.exact_fallback_used && dsa::ValidateSolution(problem, solution).empty(),
            "constructive retry must succeed with a valid placement");
    Require(
        priced.reuse_cost == dsa::EvaluateReuseCost(problem, solution) && priced.reuse_cost == penalty.weight,
        "retry must still charge the original penalty");
  }
}

void TestPenaltyFreeRetryRanksAllRecoveredPlacements() {
  // The first feasible retry puts buffers 0 and 4 together, and 1 and 3
  // together (cost 4). A later retry overlaps only the penalized pair 0,3.
  auto problem = MakeProblem(
      7, {{0, 2, 1, {4, 8}}, {1, 2, 1, {3, 6}}, {2, 3, 1, {5, 9}}, {3, 2, 1, {0, 3}}, {4, 2, 1, {0, 4}}});
  Require(problem.AddReusePenalty({0, 3, 1}), "valid reuse penalties");
  Require(problem.AddReusePenalty({0, 4, 2}), "valid reuse penalties");
  Require(problem.AddReusePenalty({1, 3, 2}), "valid reuse penalties");
  const auto result = dsa::CanonicalGreedySolver({0, 0, 0}).Solve(problem);
  const auto& solution = RequireSolution(result, "expected a constructive retry");
  Require(dsa::ValidateSolution(problem, solution).empty() && !result.statistics.exact_fallback_used,
          "the selected retry must be feasible without exact search");
  Require(result.reuse_cost == 1 &&
              dsa::PeakUsage(problem, RequireSolution(result, "expected solution")) == 7 &&
              dsa::EvaluateReusePenaltyContributions(problem, solution) == std::vector<uint64_t>{1, 0, 0},
          "all feasible retries must compete under the original weights");
  Require(result.diagnostics.size() == 1, "report the retry once even when a later order improves it");
}

dsa::DsaResult RequireCapacityProof(const dsa::DsaProblem& problem) {
  const dsa::CanonicalGreedySolver solver({0, 0, 0});
  const auto result = solver.Solve(problem);
  const auto initial = solver.SolveHeuristics(problem);
  Require(initial.status == dsa::SolveStatus::kNoFit && !initial.solution &&
              initial.capacity_conflict == result.capacity_conflict &&
              initial.statistics.orders_evaluated == 0 &&
              initial.statistics.candidate_offsets_evaluated == 0 && !initial.statistics.exact_fallback_used,
          "the heuristic entry point must return the same capacity proof before placement");
  Require(result.status == dsa::SolveStatus::kNoFit && !result.solution && result.capacity_conflict,
          "the capacity bound must prove infeasibility with no backtracking budget");
  Require(result.statistics.orders_evaluated == 0 && result.statistics.candidate_offsets_evaluated == 0 &&
              !result.statistics.exact_fallback_used && result.statistics.exact_candidates_evaluated == 0,
          "a capacity proof must bypass placement search");
  return result;
}

void TestCapacityNoFit() {
  RequireCapacityProof(MakeProblem(128, {{0, 64, 32, {0, 4}}, {1, 64, 32, {0, 4}}, {2, 64, 32, {0, 4}}}));
  const auto max = std::numeric_limits<uint64_t>::max();
  const auto overflow = RequireCapacityProof(MakeProblem(max, {{0, max, 1, {0, 1}}, {1, 1, 1, {0, 1}}}));
  Require(*overflow.capacity_conflict == std::vector<dsa::BufferId>{0, 1},
          "the witness includes the vertex that would overflow an unsigned size sum");

  // The reservations consume six bytes in total. Soft and in-place pairs
  // may still share all four remaining bytes.
  auto fits = MakeProblem(10, {{0, 4, 1, {0, 1}}, {1, 4, 1, {1, 2}}}, {{0, 4}, {2, 6}});
  Require(fits.AddReusePenalty({0, 1, 1}) && fits.AddSameBaseOrDisjoint({0, 1}), "valid relations");
  Require(dsa::CanonicalGreedySolver().Solve(fits).status == dsa::SolveStatus::kFeasible,
          "the lower bound must count reserved bytes only once and allow equality");
  RequireCapacityProof(MakeProblem(10, {{0, 5, 1, {0, 1}}}, {{0, 4}, {2, 6}}));

  // Shuffled sparse IDs and duplicate hard relations must not create extra
  // neighbor counts or leak internal node indices into the witness.
  auto sparse = MakeProblem(7, {{35, 2, 1, {0, 1}}, {91, 4, 1, {1, 2}}, {8, 3, 1, {2, 3}}});
  Require(sparse.AddSeparation({91, 8}) && sparse.AddSeparation({91, 35}) && sparse.AddSeparation({35, 91}),
          "valid sparse-ID relations");
  const auto feasible = dsa::CanonicalGreedySolver().Solve(sparse);
  Require(feasible.status == dsa::SolveStatus::kFeasible && !feasible.capacity_conflict,
          "two leaves may share storage");
  Require(sparse.AddSeparation({8, 35}), "valid final clique edge");
  Require(*RequireCapacityProof(sparse).capacity_conflict == std::vector<dsa::BufferId>{91, 8, 35},
          "the witness returns stable buffer identities including the final vertex");
}

void TestInconclusiveCapacityBound() {
  // Every clique of this odd cycle fits, but two addresses cannot color the cycle.
  auto problem = MakeProblem(
      2, {{0, 1, 1, {0, 1}}, {1, 1, 1, {1, 2}}, {2, 1, 1, {2, 3}}, {3, 1, 1, {3, 4}}, {4, 1, 1, {4, 5}}});
  for (dsa::BufferId i = 0; i < 5; ++i) {
    Require(problem.AddSeparation({i, (i + 1) % 5}), "valid cycle edge");
  }
  RequireHeuristicMiss(dsa::CanonicalGreedySolver().SolveHeuristics(problem));
  const auto bounded = dsa::CanonicalGreedySolver({0, 0, 0}).Solve(problem);
  Require(bounded.status == dsa::SolveStatus::kSearchExhausted && !bounded.capacity_conflict &&
              bounded.statistics.exact_candidates_evaluated == 0,
          "an inconclusive bound cannot prove no fit");
  const auto result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.status == dsa::SolveStatus::kNoFit && !result.solution && !result.capacity_conflict &&
              result.statistics.exact_fallback_used && result.statistics.exact_search_complete,
          "exact search must still prove infeasibility when the clique bound is inconclusive");
}

void TestAlignmentAndReservedRanges() {
  auto problem = MakeProblem(256, {{0, 48, 32, {0, 2}}, {1, 64, 64, {0, 2}}}, {{0, 32}, {96, 128}});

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
  auto problem =
      MakeProblem(192, {{7, 64, 32, {0, 2}}, {3, 64, 32, {2, 4}}, {9, 64, 32, {4, 6}}, {1, 64, 32, {6, 8}}});
  Require(problem.AddReusePenalty({7, 3, 5}), "valid reuse penalties");
  Require(problem.AddReusePenalty({7, 9, 2}), "valid reuse penalties");
  Require(problem.AddReusePenalty({3, 1, 4}), "valid reuse penalties");
  Require(problem.AddReusePenalty({9, 1, 1}), "valid reuse penalties");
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
  Require(first.reuse_cost == second.reuse_cost, "same seed and problem must produce identical objective");
  Require(first.statistics.candidate_offsets_evaluated == second.statistics.candidate_offsets_evaluated,
          "deterministic solve must evaluate the same number of candidates");
}

void TestEqualCostKeepsFirstFit() {
  // Size order peaks at 13. Birth order places buffer 0 before buffer 3
  // and reaches 12 without relying on a shuffled restart.
  auto problem =
      MakeProblem(13, {{0, 5, 1, {2, 8}}, {1, 5, 1, {5, 8}}, {2, 2, 1, {5, 8}}, {3, 6, 1, {3, 5}}});

  const dsa::CanonicalGreedySolver solver({0, 0});
  const auto initial = solver.SolveHeuristics(problem);
  Require(initial.status == dsa::SolveStatus::kFeasible && initial.statistics.selected_first_fit_seed,
          "the heuristic entry point must keep first fit on an exact penalty tie");
  const auto result = solver.Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(), "tie case must fit");
  Require(result.reuse_cost == 0, "instance has no reuse penalties");
  const dsa::DsaSolution compact{{{0, 0}, {1, 5}, {2, 10}, {3, 5}}};
  Require(dsa::ValidateSolution(problem, compact).empty() && dsa::PeakUsage(problem, compact) == 12,
          "the lower-peak alternative must be feasible");
  Require(result.statistics.selected_first_fit_seed && dsa::PeakUsage(problem, *result.solution) == 13,
          "a smaller peak cannot replace first fit on an exact penalty tie");
}

void TestRejectsPenaltyOnLifetimeConflict() {
  auto problem = MakeProblem(128, {{0, 64, 32, {0, 4}}, {1, 64, 32, {2, 6}}});
  Require(!problem.AddReusePenalty({0, 1, 1}) && problem.ReusePenalties().empty(),
          "a lifetime conflict cannot be inserted as a soft edge");
}

void TestConstructionRejectsInvalidInputs() {
  Require(!dsa::DsaProblem::Create(0), "capacity must be positive");
  auto problem = MakeProblem(64, {{0, 32, 4, {0, 1}}, {1, 32, 4, {1, 2}}});
  Require(!problem.Reserve({8, 8}) && !problem.Reserve({32, 65}), "invalid reservation");
  Require(!problem.AddBuffer({0, 8, 4, {2, 3}}), "duplicate ID");
  Require(!problem.AddBuffer({2, 0, 4, {2, 3}}) && !problem.AddBuffer({2, 8, 0, {2, 3}}),
          "zero size or alignment");
  Require(!problem.AddBuffer({2, 8, 4, {-1, 1}}) && !problem.AddBuffer({2, 8, 4, {2, 2}}),
          "negative or empty lifetime");
  Require(!problem.AddSeparation({0, 0}) && !problem.AddSeparation({0, 2}) &&
              !problem.AddSameBaseOrDisjoint({0, 0}) && !problem.AddSameBaseOrDisjoint({0, 2}) &&
              !problem.AddReusePenalty({0, 2, 1}),
          "unknown or identical endpoints");
  Require(problem.ReservedRanges().empty() && problem.Buffers().size() == 2 &&
              problem.Separations().empty() && problem.SameBaseOrDisjointPairs().empty() &&
              problem.ReusePenalties().empty(),
          "rejected insertions must leave no partial records");
  Require(problem.AddBuffer({2, 128, 4, {2, 3}}), "oversized buffers are well formed");
  Require(dsa::CanonicalGreedySolver().Solve(problem).status == dsa::SolveStatus::kNoFit,
          "capacity infeasibility belongs to the solver");
}

void TestPenaltyOverflowAtConstruction() {
  auto problem = MakeProblem(64, {{0, 32, 4, {0, 1}}, {1, 32, 4, {1, 2}}, {2, 32, 4, {2, 3}}});
  const auto max = std::numeric_limits<uint64_t>::max();
  Require(problem.AddReusePenalty({0, 1, max}), "maximum weight must fit");
  Require(!problem.AddReusePenalty({1, 2, 1}), "the total weight must be representable");
  Require(problem.AddSeparation({0, 1}) && problem.AddSeparation({1, 2}), "valid hard edges");
  Require(
      !problem.RelaxSeparationsToPenalties({{0, 1}}, 1) && !problem.RelaxSeparationsToPenalties({{1, 2}}, 1),
      "relaxation must not overflow either");
  Require(!problem.RelaxSeparationsToPenalties({{0, 2}}, 1), "only existing separations may be relaxed");
  Require(problem.Separations().size() == 2 && problem.ReusePenalties().size() == 1 &&
              problem.ReusePenalties().front().weight == max,
          "failed relaxation leaves the strict model intact");
}

void TestPipelineOnlyRelaxation() {
  auto strict = MakeProblem(128, {{0, 64, 32, {0, 2}}, {1, 64, 32, {2, 4}}, {2, 64, 32, {3, 5}}});
  Require(strict.AddSeparation({0, 1}), "valid separations");
  Require(strict.AddSeparation({0, 2}), "valid separations");

  RequireCapacityProof(strict);

  const dsa::DsaProblem relaxed = strict.RelaxSeparationsToPenalties({{0, 1}}, 1).value();
  Require(relaxed.Separations().size() == 1 && relaxed.Separations()[0].first == 0 &&
              relaxed.Separations()[0].second == 2,
          "only the selected pipeline relation may be relaxed");
  Require(relaxed.ReusePenalties().size() == 1 && relaxed.ReusePenalties()[0].first == 0 &&
              relaxed.ReusePenalties()[0].second == 1 && relaxed.ReusePenalties()[0].weight == 1,
          "the relaxed pipeline relation must become a unit penalty");

  const dsa::DsaResult relaxed_result = dsa::CanonicalGreedySolver().Solve(relaxed);
  Require(relaxed_result.status == dsa::SolveStatus::kFeasible && relaxed_result.solution.has_value(),
          "pipeline-only relaxation must recover a capacity-fitting placement");
  Require(
      dsa::CountOverlappingPairs(strict, RequireSolution(relaxed_result, "expected solution"), {{0, 1}}) == 1,
      "the selected fallback activates exactly the relaxed pair");
  Require(dsa::ValidateSolution(relaxed, RequireSolution(relaxed_result, "expected solution")).empty(),
          "the relaxed placement must retain every non-pipeline hard constraint");

  // A third co-live buffer leaves the space infeasible even after relaxation.
  Require(strict.AddBuffer({3, 64, 32, {0, 5}}), "valid co-live buffer");
  RequireCapacityProof(strict);
  RequireCapacityProof(strict.RelaxSeparationsToPenalties({{0, 1}}, 1).value());
}

void TestRelaxedPairCanRemainInactive() {
  auto strict = MakeProblem(128, {{0, 64, 32, {0, 2}}, {1, 64, 32, {2, 4}}});
  Require(strict.AddSeparation({0, 1}), "valid separations");
  const dsa::DsaProblem relaxed = strict.RelaxSeparationsToPenalties({{0, 1}}, 1).value();
  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(relaxed);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "relaxed two-buffer problem must fit");
  Require(result.reuse_cost == 0 &&
              dsa::CountOverlappingPairs(strict, RequireSolution(result, "expected solution"), {{0, 1}}) == 0,
          "a relaxed relation emits no warning when the selected placement still separates it");
}

void TestPipelineRelaxationIgnoresLifetimeConflict() {
  auto strict = MakeProblem(192, {{0, 64, 32, {0, 4}}, {1, 64, 32, {2, 6}}, {2, 64, 32, {6, 8}}});
  Require(strict.AddSeparation({0, 1}), "valid separations");
  Require(strict.AddSeparation({1, 2}), "valid separations");

  const dsa::DsaProblem relaxed = strict.RelaxSeparationsToPenalties({{0, 1}, {1, 2}}, 1).value();
  Require(relaxed.Separations().empty(), "selected typed separations must be removed");
  Require(relaxed.ReusePenalties().size() == 1 && relaxed.ReusePenalties()[0].first == 1 &&
              relaxed.ReusePenalties()[0].second == 2,
          "only the lifetime-compatible pipeline relation may become a soft edge");

  const dsa::DsaResult result = dsa::CanonicalGreedySolver().Solve(relaxed);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "mixed pipeline fallback must remain solvable");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) !=
              OffsetOf(RequireSolution(result, "expected solution"), 1),
          "ordinary lifetime interference must remain hard after typed relaxation");
}

void TestIndependentValidationRejectsCorruption() {
  auto problem = MakeProblem(128, {{0, 64, 32, {0, 4}}, {1, 64, 32, {0, 4}}});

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
  auto problem = MakeProblem(64, {{3, 32, 4, {2, 4}}, {9, 32, 4, {0, 2}}});
  Require(problem.AddReusePenalty({9, 3, 1, {{{0, 4}, {16, 20}}}}), "valid reuse penalties");
  // Brute force every feasible pair of aligned placements, independently
  // translating both stored windows. The roots overlap at all three sample
  // placements (0,0), (16,0), (20,0), but only the middle one is charged.
  for (uint64_t old_base = 0; old_base <= 32; old_base += 4) {
    for (uint64_t next_base = 0; next_base <= 32; next_base += 4) {
      const uint64_t wanted = old_base < next_base + 20 && next_base + 16 < old_base + 4;
      const dsa::DsaSolution solution{{{9, old_base}, {3, next_base}}};
      Require(dsa::EvaluateReuseCost(problem, solution) == wanted,
              "window geometry must agree with independent translation");
    }
  }
}

void TestWindowAlternativesKeepPathEndpointsPaired() {
  auto problem = MakeProblem(320, {{0, 160, 32, {0, 1}}, {1, 96, 32, {1, 2}}});
  Require(problem.AddReusePenalty({0, 1, 1, {{{0, 32}, {0, 32}}, {{128, 160}, {64, 96}}}}),
          "valid reuse penalties");
  for (uint64_t base = 0; base <= 128; base += 32) {
    const uint64_t expected = (base == 0 || base == 64) ? 1 : 0;
    Require(dsa::EvaluateReuseCost(problem, {{{0, 0}, {1, base}}}) == expected,
            "only endpoints from the same path may activate a charge");
  }
}

void TestAlignedWindowBoundaryCanAvoidCostInsideAnotherBuffer() {
  auto problem = MakeProblem(40, {{11, 32, 4, {0, 1}}, {3, 16, 4, {1, 2}}}, {{0, 8}});
  Require(problem.AddReusePenalty({11, 3, 1, {{{0, 7}, {0, 4}}}}), "valid reuse penalties");
  const auto result = dsa::CanonicalGreedySolver().Solve(problem);
  const auto& solution = RequireSolution(result, "paired windows fit next to the reserved address range");
  Require(dsa::ValidateSolution(problem, solution).empty(), "placement must respect the reservation");
  Require(OffsetOf(solution, 11) == 8 && OffsetOf(solution, 3) == 16 && result.reuse_cost == 0,
          "solver must align the window exit at 15 rather than use the full root end at 40");
  Require(dsa::PeakUsage(problem, RequireSolution(result, "expected solution")) == 40,
          "cost avoidance inside the larger allocation must preserve its peak");
}

void TestWindowAlternativesChargeOnceAndAvoidCounterOverflow() {
  const uint64_t max = std::numeric_limits<uint64_t>::max();
  auto problem = MakeProblem(40, {{11, 32, 4, {0, 1}}, {3, 16, 4, {1, 2}}}, {{0, 8}});
  Require(problem.AddReusePenalty({11, 3, max, {{{0, 4}, {0, 4}}, {{0, 4}, {0, 4}}, {{16, 20}, {0, 4}}}}),
          "valid reuse penalties");
  for (uint64_t position = 8; position <= 24; position += 4) {
    const dsa::DsaSolution sample{{{11, 8}, {3, position}}};
    Require(dsa::EvaluateReuseCost(problem, sample) == ((position == 8 || position == 24) ? max : 0),
            "a repeated view activates one charge and disjoint activation domains have a zero-cost gap");
  }
  const auto result = dsa::CanonicalGreedySolver().Solve(problem);
  Require(result.reuse_cost == 0 &&
              OffsetOf(RequireSolution(result, "maximum-weight group must preserve feasible placements"),
                       3) == 12,
          "scanning two domains of one large group must not overflow");
}

void TestProblemOwnsValidatedWindows() {
  auto problem = MakeProblem(8, {{0, 8, 1, {0, 1}}, {1, 8, 1, {1, 2}}});
  dsa::ReusePenalty penalty{0, 1, 7, {{{0, 8}, {0, 8}}}};
  auto& window = penalty.windows.front();
  Require(problem.AddReusePenalty(std::move(penalty)), "valid window");
  window.first = {8, 9};
  Require(dsa::EvaluateReuseCost(problem, {{{0, 0}, {1, 0}}}) == 7,
          "caller references must not change validated windows");
}

void TestWindowValidationAndRelaxationPreserveGeometry() {
  auto problem = MakeProblem(64, {{0, 32, 4, {0, 1}}, {1, 32, 4, {1, 2}}, {2, 32, 4, {2, 3}}});
  Require(problem.AddSeparation({0, 1}), "valid separations");
  Require(problem.AddSeparation({1, 2}), "valid separations");
  Require(problem.AddReusePenalty({1, 0, 4, {{{16, 20}, {0, 4}}}}), "valid reuse penalties");
  Require(problem.AddReusePenalty({0, 1, 2}), "valid reuse penalties");
  const auto relaxed = problem.RelaxSeparationsToPenalties({{1, 2}, {1, 0}, {0, 1}}, 1).value();
  Require(relaxed.Separations().empty() && relaxed.ReusePenalties().size() == 3,
          "relaxing the same pair and an unrelated pair preserves the window group and combines only whole "
          "records");
  Require(dsa::EvaluateReuseCost(relaxed, {{{0, 0}, {1, 0}, {2, 0}}}) == 4,
          "both pipeline penalties and the original whole record activate without window overlap");
  Require(dsa::EvaluateReuseCost(relaxed, {{{0, 16}, {1, 0}, {2, 0}}}) == 8,
          "shifting one root additionally activates its preserved, independently oriented window group");

  Require(!problem.AddReusePenalty({0, 1, 1, {{{1, 33}, {0, 4}}}}), "window extends past its root");
  Require(!problem.AddReusePenalty({0, 1, 1, {{{0, 4}, {4, 4}}}}), "empty window");
  Require(problem.ReusePenalties().size() == 2, "invalid windows must leave prior penalties intact");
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
  auto problem = MakeProblem(16, {{0, 6, 1, {0, 1}}, {1, 4, 1, {1, 2}}});
  Require(problem.AddReusePenalty({0, 1, 3, {{{0, 2}, {1, 4}}, {{3, 6}, {0, 3}}}}), "valid reuse penalties");
  Require(problem.AddReusePenalty({1, 0, 5, {{{1, 2}, {2, 6}}}}), "valid reuse penalties");
  for (uint64_t a = 0; a <= 10; ++a) {
    for (uint64_t b = 0; b <= 12; ++b) {
      const dsa::DsaSolution placement{{{0, a}, {1, b}}};
      std::vector<uint64_t> expected;
      uint64_t total = 0;
      for (const auto& penalty : problem.ReusePenalties()) {
        expected.push_back(SharesByte(placement, penalty) ? penalty.weight : 0);
        total += expected.back();
      }
      Require(dsa::EvaluateReusePenaltyContributions(problem, placement) == expected,
              "paired contributions must match the shared bytes");
      Require(dsa::EvaluateReuseCost(problem, placement) == total,
              "independent records must add exactly once per active record");
    }
  }
}

void TestWindowTranslationAtMaximumAddress() {
  const auto max = std::numeric_limits<uint64_t>::max();
  auto problem = MakeProblem(max, {{0, 63, 1, {0, 1}}, {1, 32, 16, {1, 2}}}, {{0, max - 63}});
  Require(problem.AddReusePenalty({0, 1, 1, {{{0, 63}, {0, 1}}}}), "valid reuse penalties");
  const auto result = dsa::CanonicalGreedySolver().Solve(problem);
  const auto& solution = RequireSolution(result, "the aligned candidate past UINT64_MAX is discarded");
  Require(OffsetOf(solution, 0) == max - 63 && OffsetOf(solution, 1) == max - 63,
          "the shared near-maximum base still fits");
  Require(
      result.reuse_cost == 1 && dsa::PeakUsage(problem, RequireSolution(result, "expected solution")) == max,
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
    TestOnlyReuseEdgesRankLayouts();
    TestReusePenaltyContributions();
    TestCapacityNoFit();
    TestInconclusiveCapacityBound();
    TestPenaltyFreeRetryPreservesGeometryOrders();
    TestPenaltyFreeRetryRanksAllRecoveredPlacements();
    TestAlignmentAndReservedRanges();
    TestDeterministicResult();
    TestEqualCostKeepsFirstFit();
    TestRejectsPenaltyOnLifetimeConflict();
    TestConstructionRejectsInvalidInputs();
    TestPenaltyOverflowAtConstruction();
    TestPipelineOnlyRelaxation();
    TestRelaxedPairCanRemainInactive();
    TestPipelineRelaxationIgnoresLifetimeConflict();
    TestIndependentValidationRejectsCorruption();
    TestPairedWindowsFollowTheirBuffers();
    TestWindowAlternativesKeepPathEndpointsPaired();
    TestAlignedWindowBoundaryCanAvoidCostInsideAnotherBuffer();
    TestWindowAlternativesChargeOnceAndAvoidCounterOverflow();
    TestProblemOwnsValidatedWindows();
    TestWindowValidationAndRelaxationPreserveGeometry();
    TestPairedWindowByteOracle();
    TestWindowTranslationAtMaximumAddress();
  } catch (const std::exception& error) {
    std::cerr << "DSA-RP solver test failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
