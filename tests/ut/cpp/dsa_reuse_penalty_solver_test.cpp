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

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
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

  const dsa::DsaResult result = dsa::Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "expected a feasible temporal packing");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) !=
              OffsetOf(RequireSolution(result, "expected solution"), 1),
          "lifetime-overlapping buffers must be disjoint");
  Require(result.objective.max_peak <= 128, "feasible placement must respect capacity");
  Require(dsa::ValidateSolution(problem, RequireSolution(result, "expected solution")).empty(),
          "solver result must pass independent validation");
}

void TestTightAlignedPacking() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 16, {}}};
  problem.buffers = {
      {0, 6, 2, 0, {3, 5}}, {1, 6, 2, 0, {2, 7}}, {2, 4, 4, 0, {4, 5}},
      {3, 8, 4, 0, {0, 3}}, {4, 2, 2, 0, {5, 7}}, {5, 1, 1, 0, {5, 10}},
  };

  // The three roots live at 4 exactly cover the pool. Earlier overlapping
  // roots constrain the order in which those three can be packed.
  dsa::DsaSolution witness;
  witness.offsets = {{0, 4}, {1, 10}, {2, 0}, {3, 0}, {4, 0}, {5, 2}};
  Require(dsa::ValidateSolution(problem, witness).empty(),
          "strict witness must prove that the characterization instance fits");

  const dsa::CapacityCheckResult capacity = dsa::CheckCapacity(problem);
  Require(!capacity.has_violation() && capacity.diagnostics.empty(),
          "strict witness proves no capacity lower bound can be violated");

  const dsa::DsaResult result = dsa::Solve(problem);
  Require(result.stop_reason == dsa::StopReason::kOptimal && result.objective.max_peak == 16 &&
              result.solution && dsa::ValidateSolution(problem, *result.solution).empty(),
          "the search must recover an aligned packing at the capacity lower bound");
}

void TestExplicitHardSeparation() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 128, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 2}},
      {1, 64, 32, 0, {2, 4}},
  };
  problem.separations = {{0, 1}};

  const dsa::DsaResult result = dsa::Solve(problem);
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

  const dsa::DsaResult result = dsa::Solve(problem);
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
  const auto shared = dsa::Solve(problem);
  Require(shared.stop_reason == dsa::StopReason::kOptimal, "the search must preserve the single legal base");
  const auto& solution = RequireSolution(shared, "expected a shared base");
  Require(OffsetOf(solution, 0) == 4 && OffsetOf(solution, 1) == 4, "expected equal nonzero bases");

  problem.separations = {{1, 0}};
  Require(dsa::Solve(problem).status == dsa::SolveStatus::kNoFit,
          "a mandatory separation must block even the equal base");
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

void TestPricesPreserveFeasibleGeometry() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 7, {}}};
  problem.buffers = {{0, 2, 1, 0, {4, 8}}, {1, 3, 1, 0, {3, 7}}, {2, 3, 1, 0, {2, 4}}, {3, 2, 1, 0, {6, 9}}};
  const auto baseline = dsa::Solve(problem);
  // Full-span windows use a different soft-neighbor representation.
  const dsa::ReusePenalty whole{2, 3, 1};
  const dsa::ReusePenalty windowed{2, 3, 7, {{{0, 3}, {0, 2}}}};
  for (const auto& penalty : {whole, windowed}) {
    problem.reuse_penalties = {penalty};
    Require(dsa::ValidateSolution(problem, RequireSolution(baseline, "geometry alone must fit")).empty(),
            "the new preference must leave the baseline placement feasible");
    const auto priced = dsa::Solve(problem);
    const auto& solution = RequireSolution(priced, "priced geometry must fit");
    Require(dsa::ValidateSolution(problem, solution).empty(),
            "the search must succeed with a valid placement");
    Require(priced.objective.reuse_cost == dsa::EvaluateObjective(problem, solution).reuse_cost &&
                priced.objective.reuse_cost == penalty.weight,
            "the layout must still charge the original penalty");
  }
}

void TestRankFeasiblePlacements() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 7, {}}};
  problem.buffers = {{0, 2, 1, 0, {4, 8}},
                     {1, 2, 1, 0, {3, 6}},
                     {2, 3, 1, 0, {5, 9}},
                     {3, 2, 1, 0, {0, 3}},
                     {4, 2, 1, 0, {0, 4}}};
  problem.reuse_penalties = {{0, 3, 1}, {0, 4, 2}, {1, 3, 2}};
  const auto result = dsa::Solve(problem);
  const auto& solution = RequireSolution(result, "expected a feasible placement");
  Require(dsa::ValidateSolution(problem, solution).empty(), "the selected placement must be feasible");
  Require(result.objective.reuse_cost == 1 && result.objective.max_peak == 7 &&
              dsa::EvaluateReusePenaltyContributions(problem, solution) == std::vector<uint64_t>{1, 0, 0},
          "all feasible layouts must compete under the original weights");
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
  const auto result = dsa::Solve(problem);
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
  const auto result = dsa::Solve(problem);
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

  // Duplicate and reversed records retain their order for contribution diagnostics.
  problem.reuse_penalties.push_back({1, 0, 3});
  const auto repeated = dsa::RelaxSeparationsToPenalties(problem, {{0, 1}, {1, 0}}, 5);
  Require(dsa::EvaluateReusePenaltyContributions(repeated, {{{0, 16}, {1, 0}, {2, 32}}}) ==
              std::vector<uint64_t>{4, 7, 3},
          "only the first flat record receives the charge for a relaxed pair");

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
  for (uint64_t capacity = 6; capacity <= 16; ++capacity) {
    problem.pools[0].capacity = capacity;
    auto best = std::make_pair(UINT64_MAX, UINT64_MAX);
    for (uint64_t a = 0; a + 6 <= capacity; ++a) {
      for (uint64_t b = 0; b + 4 <= capacity; ++b) {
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
        best = std::min(best, std::make_pair(total, std::max(a + 6, b + 4)));
      }
    }
    const auto result = dsa::Solve(problem);
    Require(result.stop_reason == dsa::StopReason::kOptimal &&
                std::make_pair(result.objective.reuse_cost, result.objective.max_peak) == best,
            "window search and independent byte enumeration must agree on cost and peak");
  }
}

void TestWindowTranslationAtMaximumAddress() {
  const auto max = std::numeric_limits<uint64_t>::max();
  dsa::DsaProblem problem;
  problem.pools = {{0, max, {{0, max - 63}}}};
  problem.buffers = {{0, 63, 1, 0, {0, 1}}, {1, 32, 16, 0, {1, 2}}};
  problem.reuse_penalties = {{0, 1, 1, {{{0, 63}, {0, 1}}}}};
  const auto result = dsa::Solve(problem);
  const auto& solution = RequireSolution(result, "the aligned candidate past UINT64_MAX is discarded");
  Require(OffsetOf(solution, 0) == max - 63 && OffsetOf(solution, 1) == max - 63,
          "the shared near-maximum base still fits");
  Require(result.objective.reuse_cost == 1 && result.objective.max_peak == max,
          "a valid translated endpoint at UINT64_MAX must not be lost to overflow");
}

void TestExactOrDisjointWholeBuffers() {
  // Two FP32[128,128] inputs are read before the output is written at point 3.
  // Only two complete tiles fit, so the output must exactly reuse one input.
  constexpr uint64_t bytes = 128 * 128 * 4;
  dsa::DsaProblem problem;
  problem.pools = {{0, 2 * bytes, {}}};
  problem.buffers = {{7, bytes, 32, 0, {0, 3}}, {11, bytes, 32, 0, {1, 3}}, {42, bytes, 32, 0, {3, 5}}};
  problem.exact_or_disjoint = {{7, 42}, {42, 11}};
  const auto result = dsa::Solve(problem);
  const auto& solution = RequireSolution(result, "expected two-tile placement");
  Require(result.objective.max_peak == 2 * bytes, "two tiles must suffice at the read/write boundary");
  Require(OffsetOf(solution, 42) == OffsetOf(solution, 7) || OffsetOf(solution, 42) == OffsetOf(solution, 11),
          "output must share one complete input");

  problem.separations = {{42, 7}, {11, 42}};
  Require(!dsa::ValidateSolution(problem, solution).empty() &&
              dsa::Solve(problem).status == dsa::SolveStatus::kNoFit,
          "hard separations must override exact reuse");
  problem.separations.clear();
  problem.buffers.back().lifetime.begin = 2;
  Require(!dsa::ValidateSolution(problem, solution).empty() &&
              dsa::Solve(problem).status == dsa::SolveStatus::kNoFit,
          "co-live buffers must remain disjoint");
}

void TestPenaltyFreeExactBase() {
  // Two 12-byte roots are co-live. The third must exactly reuse root 1
  // to avoid a penalty, even when its alignment differs from root 1's.
  dsa::DsaProblem problem;
  problem.pools = {{0, 28, {}}};
  problem.buffers = {{0, 12, 4, 0, {0, 3}}, {1, 12, 16, 0, {1, 3}}, {2, 12, 4, 0, {3, 5}}};
  problem.exact_or_disjoint = {{2, 1}};
  problem.reuse_penalties = {{0, 2, 10}};
  const auto result = dsa::Solve(problem);
  const auto& solution = RequireSolution(result, "expected exact reuse");
  Require(result.objective.reuse_cost == 0 && result.objective.max_peak == 24 &&
              OffsetOf(solution, 1) == OffsetOf(solution, 2),
          "the lowest peak among penalty-free placements is two complete roots");

  problem.pools[0].reserved_ranges = {{0, 4}};
  const auto shifted = dsa::Solve(problem);
  Require(shifted.solution && shifted.objective.reuse_cost == 0 && OffsetOf(*shifted.solution, 1) == 16 &&
              OffsetOf(*shifted.solution, 2) == 16,
          "after the reserved prefix the only penalty-free alias is at 16");
}

void TestExactOrDisjointAlignmentAndPeak() {
  // Rounding only the second base to 4 would partially overlap the first at 2.
  // Both roots can move to 4, giving a lower peak than separating them.
  dsa::DsaProblem problem;
  problem.pools = {{0, 12, {{0, 2}}}};
  problem.buffers = {{0, 4, 2, 0, {0, 1}}, {1, 4, 4, 0, {1, 2}}};
  problem.exact_or_disjoint = {{0, 1}};
  const auto result = dsa::Solve(problem);
  const auto& solution = RequireSolution(result, "expected exact reuse after the reserved prefix");
  Require(OffsetOf(solution, 0) == 4 && OffsetOf(solution, 1) == 4 && result.objective.max_peak == 8,
          "both aligned bases must move together for exact reuse");
  Require(!dsa::ValidateSolution(problem, {{{0, 2}, {1, 4}}}).empty(),
          "alignment cannot turn exact reuse into partial overlap");
  const auto peaks = dsa::EstimateUnboundedPoolPeaks(problem);
  Require(peaks && peaks->at(0) == 8, "peak estimation must obey the same whole-buffer restriction");
}

void TestExactOrDisjointValidation() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 16, {}}, {1, 16, {}}};
  problem.buffers = {{0, 8, 1, 0, {0, 1}}, {1, 8, 1, 0, {1, 2}}};
  dsa::DsaSolution solution;
  solution.offsets = {{0, 0}, {1, 7}};
  Require(dsa::ValidateSolution(problem, solution).empty(), "ordinary reuse still allows partial overlap");
  problem.exact_or_disjoint = {{0, 1}};
  for (uint64_t a = 0; a <= 8; ++a) {
    for (uint64_t b = 0; b <= 8; ++b) {
      solution.offsets = {{0, a}, {1, b}};
      const bool allowed = a == b || a + 8 <= b || b + 8 <= a;
      Require(dsa::ValidateSolution(problem, solution).empty() == allowed,
              "exact or disjoint must reject partial overlap in both directions");
    }
  }
  problem.buffers[1].size = 4;
  Require(dsa::Solve(problem).status == dsa::SolveStatus::kInvalidProblem,
          "whole-buffer reuse requires equal sizes");
  problem.buffers[1].size = 8;
  problem.buffers[1].pool = 1;
  Require(!dsa::ValidateProblem(problem).empty(), "whole-buffer reuse requires one pool");
  problem.exact_or_disjoint = {{0, 0}};
  Require(!dsa::ValidateProblem(problem).empty(), "exact reuse requires distinct endpoints");
  problem.exact_or_disjoint = {{0, 3}};
  Require(!dsa::ValidateProblem(problem).empty(), "exact reuse requires known endpoints");
}

void TestOperandWindowIntersections() {
  // The 112 KiB root can overlap X but must leave a complete 64 KiB for Y.
  // Placing X at 96 and both long roots at 0 leaves no legal start for Y.
  constexpr uint64_t k = 1024;
  dsa::DsaProblem p;
  p.pools = {{0, 184 * k, {}}};
  p.buffers = {{0, 96 * k, 128, 0, {1, 5}},
               {1, 64 * k, 128, 0, {3, 7}},
               {2, 64 * k, 128, 0, {7, 11}},
               {3, 112 * k, 128, 0, {9, 13}}};
  p.window_constraints = {{1, 2, {0, 64 * k}, {0, 64 * k}, dsa::WindowRule::kExactOrDisjoint}};
  const auto legal = [&](uint64_t x, uint64_t y, uint64_t b) {
    return dsa::ValidateSolution(p, {{{0, 0}, {1, x * k}, {2, y * k}, {3, b * k}}}).empty();
  };
  Require(legal(96, 0, 64) && legal(112, 112, 0) && !legal(96, 112, 0),
          "two complete layouts must pass but a 48 KiB partial overlap must fail");
  const auto result = dsa::Solve(p);
  Require(result.solution && result.blocked_buffers.empty() && result.objective.max_peak == 176 * k &&
              dsa::ValidateSolution(p, *result.solution).empty(),
          "the search can meet the peak lower bound from the two co-live final roots");

  p.buffers.pop_back();
  p.buffers[0].lifetime.end = 13;
  const auto exact = dsa::Solve(p);
  Require(exact.solution && exact.objective.max_peak == 160 * k &&
              OffsetOf(*exact.solution, 1) == OffsetOf(*exact.solution, 2),
          "the two 64 KiB operands must exactly alias alongside the 96 KiB live root");
}

void CheckTranslatedWindow(dsa::DsaProblem& p, dsa::WindowRule rule, uint64_t width, uint64_t x, uint64_t y) {
  for (uint64_t alignment = 1; alignment <= 4; ++alignment) {
    p.buffers[1].alignment = alignment;
    p.window_constraints = {{7, 5, {y, width}, {x, width}, rule}};
    std::vector<uint64_t> allowed;
    for (uint64_t base = 0; base <= 4; base += alignment) {
      const bool valid = base + y + width <= x || x + width <= base + y ||
                         (rule == dsa::WindowRule::kExactOrDisjoint && base + y == x);
      if (valid) allowed.push_back(base);
      Require(dsa::ValidateSolution(p, {{{5, 0}, {7, base}}}).empty() == valid,
              "validator must compare absolute operand windows");
    }
    const auto result = dsa::Solve(p);
    if (allowed.empty()) {
      Require(result.stop_reason == dsa::StopReason::kProvenInfeasible, "all aligned starts are illegal");
    } else {
      const auto base = OffsetOf(RequireSolution(result, "a legal translated base exists"), 7);
      Require(std::find(allowed.begin(), allowed.end(), base) != allowed.end(),
              "translated operand must use one of the independently enumerated aligned starts");
    }
  }
}

void TestTranslatedWindowStarts() {
  // X fills the pool, so its base is zero. Exhaust the legal starts for
  // Y and compare both search and validation to direct byte inequalities.
  dsa::DsaProblem p;
  p.pools = {{0, 8, {}}};
  p.buffers = {{5, 8, 1, 0, {0, 1}}, {7, 4, 1, 0, {1, 2}}};
  for (const auto rule : {dsa::WindowRule::kDisjoint, dsa::WindowRule::kExactOrDisjoint}) {
    for (uint64_t width = 1; width <= 4; ++width) {
      for (uint64_t x = 0; x + width <= 8; ++x) {
        for (uint64_t y = 0; y + width <= 4; ++y) {
          CheckTranslatedWindow(p, rule, width, x, y);
        }
      }
    }
  }
  // Y+2 must equal X+8. A second input forbids precisely that choice.
  p.pools[0].capacity = 24;
  p.buffers = {{5, 24, 1, 0, {0, 1}}, {6, 24, 1, 0, {1, 2}}, {7, 12, 2, 0, {2, 3}}};
  p.window_constraints = {{5, 7, {8, 8}, {2, 8}, dsa::WindowRule::kExactOrDisjoint}};
  const auto accepted = dsa::Solve(p);
  Require(accepted.solution && OffsetOf(*accepted.solution, 7) == 6,
          "the only fit uses a translated exact alias");
  p.window_constraints.push_back({6, 7, {6, 2}, {0, 2}, dsa::WindowRule::kDisjoint});
  Require(!dsa::CheckCapacity(p).has_violation() && !dsa::ValidateSolution(p, *accepted.solution).empty() &&
              dsa::Solve(p).status == dsa::SolveStatus::kNoFit,
          "window intersection can block every placement without a whole-root capacity proof");
}

void TestWindowArithmetic() {
  constexpr auto max = std::numeric_limits<uint64_t>::max();
  dsa::DsaProblem p;
  p.pools = {{0, max, {{0, max - 8}}}};
  p.buffers = {{0, 8, 1, 0, {0, 1}}, {1, 5, 1, 0, {1, 2}}};
  p.window_constraints = {{0, 1, {3, 5}, {0, 5}, dsa::WindowRule::kExactOrDisjoint}};
  const auto edge = dsa::Solve(p);
  Require(edge.solution && OffsetOf(*edge.solution, 1) == max - 5,
          "a legal exact alias ending at UINT64_MAX must remain representable");
  for (const auto window : {dsa::ByteWindow{0, 0}, {2, 4}, {4, 5}, {max, 5}}) {
    p.window_constraints[0].first_window = window;
    Require(dsa::Solve(p).status == dsa::SolveStatus::kInvalidProblem &&
                !dsa::CheckCapacity(p).diagnostics.empty(),
            "zero width, mismatched exact widths and out-of-root windows must fail before search");
  }
  p.window_constraints.clear();
  p.reuse_penalties = {{0, 1, max, {}, true}};
  Require(!dsa::ValidateProblem(p).empty(), "the maximum byte charge must fit uint64");
  p.reuse_penalties.clear();
  p.pools[0].reserved_ranges.clear();
  p.buffers[0].size = max;
  p.buffers[1].lifetime = {0, 1};
  Require(!dsa::CheckCapacity(p).diagnostics.empty(),
          "a sum exceeding UINT64_MAX must not turn into a zero-excess capacity violation");
}

void TestWeightedRootBytes() {
  dsa::DsaProblem p;
  p.pools = {{0, 12, {}}};
  p.buffers = {{0, 8, 2, 0, {0, 2}}, {1, 8, 2, 0, {2, 4}}};
  p.window_constraints = {{0, 1, {0, 2}, {6, 2}, dsa::WindowRule::kDisjoint}};
  p.reuse_penalties = {{0, 1, 3, {}, true}, {1, 0, 5}};
  // Even disjoint operand windows can overlap dead slices of their roots.
  // The cheapest placement minimizes that overlap at the end of the pool.
  const auto result = dsa::Solve(p);
  Require(result.solution && result.objective.reuse_cost == 4 * 3 + 5 && result.objective.max_peak == 12 &&
              dsa::ValidateSolution(p, *result.solution).empty(),
          "either orientation at opposite ends minimizes the root overlap");
  Require(dsa::EvaluateObjective(p, {{{0, 0}, {1, 2}}}).reuse_cost == 6 * 3 + 5,
          "objective must charge overlapping roots and retain flat charges");
  const auto relaxed = dsa::RelaxSeparationsToPenalties(p, {{0, 1}}, 7);
  Require(dsa::EvaluateObjective(relaxed, *result.solution).reuse_cost == result.objective.reuse_cost + 7,
          "adding a flat reuse penalty must preserve the existing per-byte rate");

  // The live 12-byte roots occupy [0,12) and [12,24). At base 8 the
  // successor overlaps 4 expensive and 6 cheap bytes. Higher bases are
  // even cheaper, but its one-byte operand would conflict with root 1.
  p.pools[0].capacity = 24;
  p.buffers = {{0, 12, 24, 0, {0, 2}}, {1, 12, 1, 0, {0, 2}}, {2, 10, 2, 0, {2, 3}}};
  p.window_constraints = {{1, 2, {0, 12}, {3, 1}, dsa::WindowRule::kDisjoint}};
  p.reuse_penalties = {{0, 2, 4, {}, true}, {1, 2, 1, {}, true}, {1, 2, 3}};
  const auto left_limit = dsa::Solve(p);
  Require(left_limit.solution && left_limit.objective.reuse_cost == 4 * 4 + 6 + 3 &&
              OffsetOf(*left_limit.solution, 2) == 8,
          "the cheapest legal aligned start may immediately precede a forbidden interval");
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

  const dsa::DsaResult result = dsa::Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "expected weighted instance to fit");
  Require(result.objective.reuse_cost == 1, "the minimum cost must avoid the weight-10 overlap");
  Require(OffsetOf(RequireSolution(result, "expected solution"), 0) !=
              OffsetOf(RequireSolution(result, "expected solution"), 1),
          "the highest-weight pair should be separated");
  Require(dsa::EvaluateObjective(problem, RequireSolution(result, "expected solution")).reuse_cost == 1,
          "independent objective evaluation must match the solver result");
}

void TestCapacityNoFit() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 128, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 4}},
      {1, 64, 32, 0, {0, 4}},
      {2, 64, 32, 0, {0, 4}},
  };

  const dsa::DsaResult result = dsa::Solve(problem);
  Require(result.status == dsa::SolveStatus::kNoFit && !result.solution.has_value(),
          "three co-live 64-byte buffers cannot fit in 128 bytes");
}

void TestAlignmentAndReservedRanges() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 256, {{0, 32}, {96, 128}}}};
  problem.buffers = {
      {0, 48, 32, 0, {0, 2}},
      {1, 64, 64, 0, {0, 2}},
  };

  const dsa::DsaResult result = dsa::Solve(problem);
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
  const dsa::SolverOptions options{17, 64};

  const auto first = dsa::Solve(problem, options);
  const auto second = dsa::Solve(problem, options);
  Require(first.status == dsa::SolveStatus::kFeasible && first.solution.has_value(),
          "first deterministic solve must be feasible");
  Require(second.status == dsa::SolveStatus::kFeasible && second.solution.has_value(),
          "second deterministic solve must be feasible");
  Require(RequireSolution(first, "expected first solution").offsets ==
              RequireSolution(second, "expected second solution").offsets,
          "same budget and problem must produce identical offsets");
  Require(first.objective.reuse_cost == second.objective.reuse_cost,
          "same budget and problem must produce identical objective");
  Require(first.stop_reason == second.stop_reason && first.statistics.nodes == second.statistics.nodes &&
              first.statistics.propagations == second.statistics.propagations,
          "same budget and problem must produce identical work and termination");
}

void TestSecondaryPeakObjective() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 13, {}}};
  problem.buffers = {
      {0, 5, 1, 0, {4, 8}},
      {1, 5, 1, 0, {5, 8}},
      {2, 2, 1, 0, {5, 8}},
      {3, 6, 1, 0, {3, 5}},
  };

  const dsa::DsaResult result = dsa::Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "secondary-objective instance must fit");
  Require(result.objective.reuse_cost == 0, "instance has no reuse penalties");
  Require(result.objective.total_peak == 12 && result.objective.max_peak == 12,
          "the solver must retain the lowest peak found on a reuse-cost tie");
}

void TestRejectsPenaltyOnLifetimeConflict() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 128, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 4}},
      {1, 64, 32, 0, {2, 6}},
  };
  problem.reuse_penalties = {{0, 1, 1}};

  const dsa::DsaResult result = dsa::Solve(problem);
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

  const dsa::DsaResult strict_result = dsa::Solve(strict);
  Require(strict_result.status == dsa::SolveStatus::kNoFit,
          "three pairwise-separated buffers cannot fit in two slots");

  const dsa::DsaProblem relaxed = dsa::RelaxSeparationsToPenalties(strict, {{0, 1}}, 1);
  Require(relaxed.separations.size() == 1 && relaxed.separations[0].first == 0 &&
              relaxed.separations[0].second == 2,
          "only the selected pipeline relation may be relaxed");
  Require(relaxed.reuse_penalties.size() == 1 && relaxed.reuse_penalties[0].first == 0 &&
              relaxed.reuse_penalties[0].second == 1 && relaxed.reuse_penalties[0].weight == 1,
          "the relaxed pipeline relation must become a unit penalty");

  const dsa::DsaResult relaxed_result = dsa::Solve(relaxed);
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
  const dsa::DsaResult result = dsa::Solve(relaxed);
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

  const dsa::DsaResult result = dsa::Solve(relaxed);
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

  const dsa::DsaResult result = dsa::Solve(problem);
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

void TestNonInterferingPairAllowsReuseDespiteCoarseOverlap() {
  dsa::DsaProblem problem;
  problem.pools = {{0, 64, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 6}},
      {1, 64, 32, 0, {2, 6}},
  };
  problem.non_interfering = {{0, 1}};

  Require(dsa::ValidateProblem(problem).empty(), "non-interfering phi pair problem must be valid");
  const dsa::DsaResult result = dsa::Solve(problem);
  Require(result.status == dsa::SolveStatus::kFeasible && result.solution.has_value(),
          "mutually exclusive phi pair must share storage under tight capacity");
  const dsa::DsaSolution& solution = RequireSolution(result, "expected phi-sharing solution");
  Require(OffsetOf(solution, 0) == 0 && OffsetOf(solution, 1) == 0,
          "mutually exclusive buffers must both pack at offset 0");
  Require(dsa::ValidateSolution(problem, solution).empty(),
          "independent validation must accept shared placement for a non-interfering pair");
}

void TestExplicitSeparationOverridesNonInterferingPair() {
  dsa::DsaProblem tight;
  tight.pools = {{0, 64, {}}};
  tight.buffers = {
      {0, 64, 32, 0, {0, 6}},
      {1, 64, 32, 0, {2, 6}},
  };
  tight.non_interfering = {{0, 1}};
  tight.separations = {{0, 1}};

  const dsa::DsaResult tight_result = dsa::Solve(tight);
  Require(tight_result.status == dsa::SolveStatus::kNoFit,
          "explicit separation must override non_interfering under tight capacity");

  dsa::DsaProblem roomy = tight;
  roomy.pools = {{0, 128, {}}};
  const dsa::DsaResult roomy_result = dsa::Solve(roomy);
  Require(roomy_result.status == dsa::SolveStatus::kFeasible && roomy_result.solution.has_value(),
          "explicit separation must still fit when pool has room for both buffers");
  const dsa::DsaSolution& solution = RequireSolution(roomy_result, "expected separated solution");
  Require(OffsetOf(solution, 0) != OffsetOf(solution, 1),
          "explicit separation must keep buffers at disjoint offsets");
}

void TestNonInterferingPairValidationRejectsInvalidEndpoints() {
  dsa::DsaProblem self_pair;
  self_pair.pools = {{0, 64, {}}};
  self_pair.buffers = {{0, 32, 32, 0, {0, 4}}};
  self_pair.non_interfering = {{0, 0}};
  Require(!dsa::ValidateProblem(self_pair).empty(), "self non_interfering pair must be rejected");

  dsa::DsaProblem cross_pool;
  cross_pool.pools = {{0, 64, {}}, {1, 64, {}}};
  cross_pool.buffers = {{0, 32, 32, 0, {0, 4}}, {1, 32, 32, 1, {0, 4}}};
  cross_pool.non_interfering = {{0, 1}};
  Require(!dsa::ValidateProblem(cross_pool).empty(), "cross-pool non_interfering pair must be rejected");
}

void TestEstimateUnboundedPoolPeaksAttributesOverflow() {
  dsa::DsaProblem problem;
  // Pool 0 fits (64 <= 128); pool 1 overflows by 96 bytes (192 > 96).
  problem.pools = {{0, 128, {}}, {1, 96, {}}};
  problem.buffers = {
      {0, 64, 32, 0, {0, 4}},
      {1, 128, 32, 1, {0, 4}},
      {2, 64, 32, 1, {0, 4}},
  };
  const dsa::DsaResult result = dsa::Solve(problem);
  Require(result.status == dsa::SolveStatus::kNoFit, "pool 1 must fail capacity fit");
  const auto peaks = dsa::EstimateUnboundedPoolPeaks(problem);
  Require(peaks && peaks->at(0) == 64, "fitting pool 0 must report peak 64");
  Require(peaks->at(1) == 192, "overflowing pool 1 must report exact unbounded peak 192");

  problem.buffers[0].alignment = 0;
  const auto invalid = dsa::Solve(problem);
  Require(invalid.status == dsa::SolveStatus::kInvalidProblem &&
              invalid.stop_reason == dsa::StopReason::kInvalidProblem &&
              !dsa::EstimateUnboundedPoolPeaks(problem).has_value(),
          "an invalid numerical problem cannot supply a peak estimate");
}

void TestConservativeCapacityAndFragmentation() {
  dsa::DsaProblem p;
  p.pools = {{0, 64, {}}};
  p.buffers = {{0, 48, 1, 0, {0, 4}}, {1, 32, 1, 0, {2, 4}}};
  p.buffers[0].capacity_lifetimes = std::vector<dsa::Interval>{{0, 2}};
  Require(!dsa::CheckCapacity(p).has_violation() && dsa::Solve(p).status == dsa::SolveStatus::kNoFit,
          "a conservative extension remains hard for placement alone");
  p.buffers[0].capacity_lifetimes = std::vector<dsa::Interval>{{0, 3}};
  const auto known = dsa::CheckCapacity(p);
  Require(known.violations.size() == 1 && known.violations[0].window.begin == 2 &&
              known.violations[0].window.end == 3,
          "capacity witnesses use only the proven subinterval");
  p.buffers[0].capacity_lifetimes = std::vector<dsa::Interval>{{0, 1}, {3, 4}};
  const auto multi = dsa::CheckCapacity(p);
  Require(multi.violations.size() == 1 && multi.violations[0].window.begin == 3 &&
              multi.violations[0].window.end == 4,
          "multiple disjoint capacity subintervals detect later co-reachable overlaps without bridging gaps");
  p.buffers[0].capacity_lifetimes = std::vector<dsa::Interval>{{0, 3}, {2, 4}};
  Require(!dsa::ValidateProblem(p).empty(), "overlapping capacity witness intervals must be rejected");
  p.buffers[0].capacity_lifetimes = std::vector<dsa::Interval>{{0, 5}};
  Require(!dsa::ValidateProblem(p).empty(), "proof cannot extend beyond the placement lifetime");
  p.buffers[0].capacity_lifetimes = std::vector<dsa::Interval>{};
  Require(!dsa::CheckCapacity(p).has_violation(), "an empty proof contributes no active demand");
  p.separations = {{0, 1}};
  Require(dsa::CheckCapacity(p).has_violation(), "whole-root separations need no lifetime proof");

  // A and B both conflict with C, but can share the same 32 bytes.
  p.buffers = {{0, 32, 1, 0, {0, 1}}, {1, 32, 1, 0, {1, 2}}, {2, 32, 1, 0, {2, 3}}};
  p.separations = {{0, 2}, {1, 2}};
  Require(!dsa::CheckCapacity(p).has_violation() && dsa::Solve(p).solution,
          "the neighbors of a root need not be pairwise separated");

  p.separations.clear();
  p.pools[0].reserved_ranges = {{24, 40}};
  p.buffers = {{17, 32, 1, 0, {0, 1}}};
  const auto miss = dsa::Solve(p);
  Require(!dsa::CheckCapacity(p).has_violation() && miss.status == dsa::SolveStatus::kNoFit &&
              miss.blocked_buffers == std::vector<dsa::BufferId>{17},
          "a reserved hole can block placement despite sufficient total free bytes");
}

void TestCheckCapacityTwoIndependentWindows() {
  constexpr uint64_t kKiB = 1024;
  dsa::DsaProblem problem;
  problem.pools = {{0, 512 * kKiB, {}}};
  // W=416 KiB [0,4), X=64 KiB [0,4), Y=64 KiB [0,2), Z=64 KiB [2,4).
  problem.buffers = {
      {10, 416 * kKiB, 128, 0, {0, 4}},
      {20, 64 * kKiB, 128, 0, {0, 4}},
      {30, 64 * kKiB, 128, 0, {0, 2}},
      {40, 64 * kKiB, 128, 0, {2, 4}},
  };

  const dsa::CapacityCheckResult check = dsa::CheckCapacity(problem);
  Require(check.diagnostics.empty() && check.violations.size() == 2,
          "expected two independent capacity violations for windows [0,2) and [2,4)");
  const auto& first = check.violations[0];
  const auto& second = check.violations[1];
  Require(first.kind == dsa::CapacityWitnessKind::kActiveWindow && first.window.begin == 0 &&
              first.window.end == 2 && first.required_bytes == 544 * kKiB &&
              first.available_bytes == 512 * kKiB &&
              first.buffers == std::vector<dsa::BufferId>({10, 20, 30}),
          "first violation must identify {W, X, Y} on [0, 2)");
  Require(second.kind == dsa::CapacityWitnessKind::kActiveWindow && second.window.begin == 2 &&
              second.window.end == 4 && second.required_bytes == 544 * kKiB &&
              second.available_bytes == 512 * kKiB &&
              second.buffers == std::vector<dsa::BufferId>({10, 20, 40}),
          "second violation must identify {W, X, Z} on [2, 4)");

  // A third X slot adds exactly its own stride to both windows.
  problem.buffers[1].size = 96 * kKiB;
  const auto wider = dsa::CheckCapacity(problem);
  Require(wider.violations.size() == 2 && wider.violations[0].required_bytes == 576 * kKiB &&
              wider.violations[1].required_bytes == 576 * kKiB,
          "an expanded X root must be counted just once in each window");

  // Shrinking X to 1 slot (32 KiB) satisfies both windows simultaneously.
  problem.buffers[1].size = 32 * kKiB;
  Require(!dsa::CheckCapacity(problem).has_violation(), "shrinking X to 32 KiB must clear both windows");
  const dsa::DsaResult solved = dsa::Solve(problem);
  Require(solved.status == dsa::SolveStatus::kFeasible && solved.objective.max_peak == 512 * kKiB,
          "feasible (1,2,2) configuration must pack into 512 KiB");

  // Enumerate every topology-preserving depth assignment. Y ends exactly
  // where Z begins, so only the two pairwise sums constrain the three rings.
  for (unsigned bits = 0; bits < 8; ++bits) {
    for (unsigned i = 0; i < 3; ++i) {
      problem.buffers[i + 1].size = (1 + ((bits >> i) & 1)) * 32 * kKiB;
    }
    const size_t violations = ((bits & 3) == 3) + ((bits & 5) == 5);
    const auto proof = dsa::CheckCapacity(problem);
    Require(proof.diagnostics.empty() && proof.violations.size() == violations,
            "both independent pressure windows must be checked for each assignment");
    const auto placement = dsa::Solve(problem);
    if (violations) {
      Require(placement.status == dsa::SolveStatus::kNoFit &&
                  placement.stop_reason == dsa::StopReason::kProvenInfeasible && !placement.solution,
              "the violating assignment exceeds a known clique lower bound");
    } else {
      // Only Y and Z can share storage. The peak is W + X + max(Y, Z).
      const auto peak = problem.buffers[0].size + problem.buffers[1].size +
                        std::max(problem.buffers[2].size, problem.buffers[3].size);
      Require(placement.stop_reason == dsa::StopReason::kOptimal && placement.solution &&
                  dsa::ValidateSolution(problem, *placement.solution).empty() &&
                  placement.objective.max_peak == peak,
              "the feasible assignment must permit tight packing across both windows");
    }
  }
}

void TestCheckCapacityReservedUnionAndSingleRoot() {
  dsa::DsaProblem problem;
  // Overlapping reserved ranges [0, 128) U [64, 192) = [0, 192) -> 320 bytes available.
  problem.pools = {{0, 512, {{0, 128}, {64, 192}}}};
  problem.buffers = {{0, 320, 32, 0, {0, 2}}};
  Require(!dsa::CheckCapacity(problem).has_violation(),
          "overlapping reserved ranges must be deducted once by union");

  problem.buffers.push_back({1, 321, 32, 0, {4, 6}});
  const dsa::CapacityCheckResult check = dsa::CheckCapacity(problem);
  Require(check.violations.size() == 1 && check.violations[0].kind == dsa::CapacityWitnessKind::kSingleRoot &&
              check.violations[0].buffers == std::vector<dsa::BufferId>({1}) &&
              check.violations[0].required_bytes == 321 && check.violations[0].available_bytes == 320,
          "single buffer exceeding capacity minus reserved union must report kSingleRoot");
}

void TestCheckCapacityNonInterferingExactAndHardSeparations() {
  // Branch clique: A=100 is mutually exclusive with B=90 and C=90, while B and C conflict.
  dsa::DsaProblem branched;
  branched.pools = {{0, 150, {}}};
  branched.buffers = {
      {0, 100, 1, 0, {0, 4}},
      {1, 90, 1, 0, {0, 4}},
      {2, 90, 1, 0, {0, 4}},
  };
  branched.non_interfering = {{0, 1}, {0, 2}, {1, 2}};
  Require(!dsa::CheckCapacity(branched).has_violation(),
          "mutually non-interfering buffers must not be summed");

  branched.non_interfering = {{0, 1}, {0, 2}};
  const dsa::CapacityCheckResult branch_check = dsa::CheckCapacity(branched);
  Require(branch_check.violations.size() == 1 &&
              branch_check.violations[0].buffers == std::vector<dsa::BufferId>({1, 2}) &&
              branch_check.violations[0].required_bytes == 180,
          "clique check must catch overflowing {B, C} even though A is the largest single buffer");

  // Explicit separation overrides non_interfering.
  branched.non_interfering = {{0, 1}, {0, 2}, {1, 2}};
  branched.separations = {{0, 1}};
  const dsa::CapacityCheckResult override_check = dsa::CheckCapacity(branched);
  Require(override_check.violations.size() == 1 &&
              override_check.violations[0].buffers == std::vector<dsa::BufferId>({0, 1}) &&
              override_check.violations[0].required_bytes == 190,
          "explicit separation must override non_interfering in CheckCapacity");

  // Boundary exact_or_disjoint (end == begin) must NOT be summed.
  dsa::DsaProblem boundary;
  boundary.pools = {{0, 64, {}}};
  boundary.buffers = {{0, 64, 32, 0, {0, 2}}, {1, 64, 32, 0, {2, 4}}};
  boundary.exact_or_disjoint = {{0, 1}};
  Require(!dsa::CheckCapacity(boundary).has_violation(),
          "boundary exact_or_disjoint buffers do not overlap and must pass CheckCapacity");

  // Three lifetime-disjoint buffers forced pairwise separate via explicit separations.
  dsa::DsaProblem sep_clique;
  sep_clique.pools = {{0, 512, {}}};
  sep_clique.buffers = {
      {0, 200, 1, 0, {0, 2}},
      {1, 200, 1, 0, {2, 4}},
      {2, 200, 1, 0, {4, 6}},
  };
  sep_clique.separations = {{0, 1}, {1, 2}, {0, 2}};
  const dsa::CapacityCheckResult sep_check = dsa::CheckCapacity(sep_clique);
  Require(sep_check.violations.size() == 1 &&
              sep_check.violations[0].kind == dsa::CapacityWitnessKind::kHardSeparation &&
              sep_check.violations[0].buffers == std::vector<dsa::BufferId>({0, 1, 2}) &&
              sep_check.violations[0].required_bytes == 600,
          "disjoint hard-separation clique must report kHardSeparation");
}

void RequireOptimal(const dsa::DsaProblem& p, const dsa::DsaResult& result, uint64_t cost, uint64_t peak) {
  Require(result.status == dsa::SolveStatus::kFeasible && result.stop_reason == dsa::StopReason::kOptimal &&
              result.solution && dsa::ValidateSolution(p, *result.solution).empty(),
          "expected a validated layout and a completed optimality proof");
  const auto actual = dsa::EvaluateObjective(p, *result.solution);
  Require(result.objective.reuse_cost == cost && result.objective.total_peak == peak &&
              result.objective.max_peak == peak && actual.reuse_cost == cost && actual.max_peak == peak,
          "incorrect optimal cost or peak for a single pool");
}

void TestDefaultBudgetOnDenseAndSparseConflicts() {
  // Every pair interferes. A chain of relative orders suffices to place
  // the entire clique without separately deciding all pair directions.
  constexpr dsa::BufferId count = 128;
  dsa::DsaProblem p;
  p.pools = {{0, count * 32, {}}};
  for (dsa::BufferId id = 0; id < count; ++id) {
    p.buffers.push_back({id, 32, 32, 0, {0, 1}});
  }
  const auto result = dsa::Solve(p);
  Require(result.solution && result.objective.reuse_cost == 0 && result.objective.max_peak == count * 32 &&
              dsa::ValidateSolution(p, *result.solution).empty(),
          "a densely interfering but exactly fitting pool must produce a valid layout under default limits");

  // Staggered lifetimes leave only three neighboring roots live. The
  // minimum peak requires recovering each expired slot for its successor.
  for (auto& b : p.buffers) b.lifetime = {b.id, b.id + 3};
  p.pools[0].capacity = 3 * 32;
  RequireOptimal(p, dsa::Solve(p), 0, 3 * 32);
}

void TestFourRootPacking() {
  constexpr uint64_t k = 1024;
  dsa::DsaProblem p;
  p.pools = {{0, 184 * k, {}}};
  p.buffers = {{0, 64 * k, 128, 0, {1, 5}},
               {1, 64 * k, 128, 0, {3, 9}},
               {2, 88 * k, 128, 0, {7, 15}},
               {3, 96 * k, 128, 0, {11, 13}}};
  // The last two roots exactly cover the pool. The first two must leave
  // room for the third, which can overlap the first but not the second.
  RequireOptimal(p, dsa::Solve(p), 0, 184 * k);
}

void TestShiftedExactAlias() {
  dsa::DsaProblem p;
  p.pools = {{0, 12, {}}};
  p.buffers = {{8, 10, 2, 0, {0, 1}}, {3, 8, 4, 0, {1, 2}}};
  p.window_constraints = {{8, 3, {2, 8}, {0, 8}, dsa::WindowRule::kExactOrDisjoint}};
  // The starts are in {0,2} and {0,4}. The windows cannot separate,
  // so both must advance to achieve an aligned exact alias.
  const auto result = dsa::Solve(p);
  RequireOptimal(p, result, 0, 12);
  Require(OffsetOf(*result.solution, 8) == 2 && OffsetOf(*result.solution, 3) == 4,
          "both domains must be propagated when the exact delta is negative in ID order");
  p.window_constraints[0].rule = dsa::WindowRule::kDisjoint;
  const auto miss = dsa::Solve(p);
  Require(!dsa::CheckCapacity(p).has_violation() && miss.status == dsa::SolveStatus::kNoFit &&
              miss.stop_reason == dsa::StopReason::kProvenInfeasible && !miss.solution,
          "an impossible window separation is a placement proof only");
}

void TestPropagationAndContradictoryCycle() {
  dsa::DsaProblem p;
  p.pools = {{0, 11, {}}};
  p.buffers = {{0, 9, 1, 0, {0, 1}}, {1, 9, 1, 0, {1, 2}}, {2, 9, 1, 0, {2, 3}}};
  // No two 8-byte windows can be disjoint. Each successive root must
  // advance one byte. With an 11-byte pool this fixes every base.
  p.window_constraints = {{0, 1, {1, 8}, {0, 8}, dsa::WindowRule::kExactOrDisjoint},
                          {1, 2, {1, 8}, {0, 8}, dsa::WindowRule::kExactOrDisjoint}};
  const auto limited = dsa::Solve(p, {32, 1});
  Require(limited.status == dsa::SolveStatus::kNoFit &&
              limited.stop_reason == dsa::StopReason::kSearchExhausted &&
              limited.statistics.propagations == 1 && !limited.solution,
          "interruption during propagation must leave the problem undecided");
  const auto result = dsa::Solve(p);
  RequireOptimal(p, result, 0, 11);
  Require(result.solution->offsets == dsa::DsaSolution{{{0, 0}, {1, 1}, {2, 2}}}.offsets,
          "an exact chain must propagate through both neighbors");

  // Close the same chain in a domain wide enough that advancing one
  // byte at a time would exhaust the propagation budget.
  constexpr uint64_t kUnit = uint64_t{1} << 40;
  p.pools[0].capacity = 3 * kUnit;
  for (auto& b : p.buffers) b.size = 2 * kUnit + 1;
  p.window_constraints.push_back({2, 0, {1, 8}, {0, 8}, dsa::WindowRule::kExactOrDisjoint});
  for (auto& c : p.window_constraints) c.first_window.size = c.second_window.size = 2 * kUnit;
  Require(dsa::Solve(p).stop_reason == dsa::StopReason::kProvenInfeasible,
          "the closed chain would advance the same root by three bytes");

  // Attach a dependent to the cycle. The last bound update may occur on
  // a root outside the cycle, but its predecessor chain still reaches it.
  constexpr auto width = 2 * kUnit;
  p.buffers.push_back({3, width + 1, 1, 0, {3, 4}});
  p.window_constraints[1].second = 3;
  p.window_constraints[2].first = 3;
  p.window_constraints.push_back({1, 2, {0, width}, {1, width}, dsa::WindowRule::kExactOrDisjoint});
  Require(dsa::Solve(p, {512, 256}).stop_reason == dsa::StopReason::kProvenInfeasible,
          "a dependent root must not mask the positive cycle");
}

void TestWideSignedDifferences() {
  constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
  dsa::DsaProblem p;
  p.pools = {{0, max, {}}};
  p.buffers = {{7, max, 1, 0, {0, 1}}, {0, 3, 1, 0, {1, 2}}};
  p.window_constraints = {{7, 0, {0, max - 3}, {0, 3}, dsa::WindowRule::kDisjoint}};
  const auto result = dsa::Solve(p);
  RequireOptimal(p, result, 0, max);
  Require(OffsetOf(*result.solution, 0) == max - 3, "a negative delta beyond INT64_MIN must not wrap");
  p.buffers[1].alignment = 8;
  Require(dsa::Solve(p).stop_reason == dsa::StopReason::kProvenInfeasible,
          "aligning above UINT64_MAX cannot produce a legal address");

  p.buffers[1].alignment = 1;
  p.reuse_penalties = {{0, 7, max / 3, {}, true}};
  RequireOptimal(p, dsa::Solve(p), max, max);
  p.reuse_penalties.push_back({7, 0, 1});
  Require(dsa::Solve(p).status == dsa::SolveStatus::kInvalidProblem,
          "a sum of individually representable charges can overflow");

  p.reuse_penalties = {{0, 7, max}};
  p.separations = {{7, 0}};
  const auto relaxed = dsa::RelaxSeparationsToPenalties(p, p.separations, 1);
  Require(dsa::Solve(relaxed).status == dsa::SolveStatus::kInvalidProblem,
          "relaxing a hard edge cannot silently saturate an existing flat fee");
}

void TestWeightedMinimumAndZeroWeight() {
  constexpr uint64_t k = 1024;
  dsa::DsaProblem p;
  p.pools = {{0, 128 * k, {}}};
  p.buffers = {{0, 64 * k, k, 0, {0, 4}}, {1, 64 * k, k, 0, {1, 4}}, {2, 96 * k, k, 0, {4, 8}}};
  p.reuse_penalties = {{0, 2, 10, {}, true}, {1, 2, 1, {}, true}};
  // The first two roots exactly partition the pool, so 96 KiB incur
  // a charge and at least 32 KiB must pay the higher price.
  RequireOptimal(p, dsa::Solve(p), (96 + 9 * 32) * k, 128 * k);
  p.reuse_penalties = {{0, 2, 10}, {1, 2, 1}};
  RequireOptimal(p, dsa::Solve(p), 11, 128 * k);
  p.reuse_penalties = {{0, 2, 0, {}, true}, {1, 2, 0}};
  RequireOptimal(p, dsa::Solve(p), 0, 128 * k);
}

void TestSoftOverlapCanBeOptimal() {
  dsa::DsaProblem p;
  p.pools = {{0, 4, {}}};
  p.buffers = {{0, 2, 2, 0, {0, 1}}, {1, 2, 2, 0, {1, 2}}, {2, 2, 2, 0, {2, 3}}, {3, 2, 2, 0, {3, 4}}};
  for (bool per_byte : {false, true}) {
    // Splitting the heaviest pair forces both remaining roots to overlap
    // one of its members, costing at least 6+6. The middle branch pays 10
    // and lets both remaining roots share the other slot for free.
    p.reuse_penalties = {{0, 1, 10, {}, per_byte},
                         {0, 2, 6, {}, per_byte},
                         {1, 2, 6, {}, per_byte},
                         {0, 3, 6, {}, per_byte},
                         {1, 3, 6, {}, per_byte}};
    RequireOptimal(p, dsa::Solve(p), per_byte ? 20 : 10, 4);
  }
}

void TestReservationPosition() {
  constexpr uint64_t k = 1024;
  dsa::DsaProblem p;
  p.buffers = {{17, 128 * k, 128, 0, {0, 1}}};
  for (uint64_t start : {0, 92, 182}) {
    p.pools = {{0, 184 * k, {{start * k, (start + 2) * k}}}};
    Require(!dsa::CheckCapacity(p).has_violation(), "each pool has 182 KiB of free space");
    const auto result = dsa::Solve(p);
    if (start == 92) {
      Require(result.stop_reason == dsa::StopReason::kProvenInfeasible && !result.solution,
              "two small holes cannot hold a contiguous root");
    } else {
      // The peak includes a reserved suffix even if all roots are below it.
      RequireOptimal(p, result, 0, (start == 0 ? 130 : 184) * k);
    }
  }
}

void TestSharedBudgetAndCompleteLayouts() {
  dsa::DsaProblem p;
  p.pools = {{19, 12, {}}, {2, 8, {}}, {9, 5, {{2, 3}}}};
  p.buffers = {{0, 7, 1, 19, {0, 1}}, {23, 4, 4, 2, {0, 1}}, {11, 4, 4, 2, {1, 2}}};
  p.reuse_penalties = {{23, 11, 5}};
  for (uint64_t nodes : {0, 1}) {
    const auto incomplete = dsa::Solve(p, {nodes, 64});
    Require(incomplete.status == dsa::SolveStatus::kNoFit && !incomplete.solution &&
                incomplete.stop_reason == dsa::StopReason::kSearchExhausted &&
                incomplete.statistics.nodes == nodes && incomplete.statistics.first_solution_nodes == 0 &&
                !incomplete.blocked_buffers.empty(),
            "a partial layout must not escape or be reported as proven infeasible");
  }
  // Two nonempty pools, one node each. The first pool can improve its
  // cost, but it must let the second pool find a layout before optimizing.
  const auto initial = dsa::Solve(p, {2, 64});
  Require(initial.status == dsa::SolveStatus::kFeasible && initial.solution &&
              dsa::ValidateSolution(p, *initial.solution).empty() &&
              initial.stop_reason == dsa::StopReason::kSearchExhausted && initial.objective.reuse_cost == 5 &&
              initial.objective.total_peak == 14 && initial.statistics.first_solution_nodes == 2,
          "budget exhaustion must retain the complete incumbent");
  const auto full = dsa::Solve(p);
  Require(full.stop_reason == dsa::StopReason::kOptimal && full.solution &&
              dsa::ValidateSolution(p, *full.solution).empty() && full.objective.reuse_cost == 0 &&
              full.objective.total_peak == 18 && full.objective.max_peak == 8 &&
              full.objective.peak_by_pool.at(9) == 3 && full.statistics.first_solution_nodes == 2 &&
              full.statistics.first_solution_propagations == 0,
          "resuming optimization must merge every pool including reservations by original ID");
  p.pools.front().capacity = 6;
  const auto miss = dsa::Solve(p);
  Require(miss.stop_reason == dsa::StopReason::kProvenInfeasible && !miss.solution,
          "one impossible pool rules out the entire layout");
}

// Independent oracle for tiny single-pool problems with dense IDs, lifetime
// conflicts and operand windows. Each bit represents one byte. This avoids
// using the solver's relative intervals or objective evaluation to judge it.
using Score = std::pair<uint64_t, uint64_t>;  // Reuse cost, peak.
std::optional<Score> EnumerateLayouts(const dsa::DsaProblem& p) {
  using Bytes = std::bitset<16>;
  const auto bytes = [](uint64_t start, uint64_t size) { return Bytes(((1u << size) - 1) << start); };
  const auto& pool = p.pools.front();
  Require(pool.capacity <= Bytes().size(), "enumeration is limited to 16 bytes");
  Bytes reserved;
  uint64_t initial_peak = 0;
  for (auto range : pool.reserved_ranges) {
    reserved |= bytes(range.begin, range.end - range.begin);
    initial_peak = std::max(initial_peak, range.end);
  }
  std::optional<Score> best;
  std::vector<uint64_t> base(p.buffers.size());
  std::vector<Bytes> occupied(p.buffers.size());
  auto visit = [&](auto&& self, size_t i, uint64_t peak) -> void {
    if (i < p.buffers.size()) {
      const auto& b = p.buffers[i];
      for (uint64_t x = 0; x + b.size <= pool.capacity; x += b.alignment) {
        base[i] = x;
        occupied[i] = bytes(x, b.size);
        if ((occupied[i] & reserved).none()) self(self, i + 1, std::max(peak, x + b.size));
      }
      return;
    }
    for (const auto& a : p.buffers) {
      for (const auto& b : p.buffers) {
        if (a.id < b.id && a.lifetime.begin < b.lifetime.end && b.lifetime.begin < a.lifetime.end &&
            (occupied[a.id] & occupied[b.id]).any())
          return;
      }
    }
    for (const auto& c : p.window_constraints) {
      const auto a = bytes(base[c.first] + c.first_window.offset, c.first_window.size);
      const auto b = bytes(base[c.second] + c.second_window.offset, c.second_window.size);
      if ((a & b).any() && !(c.rule == dsa::WindowRule::kExactOrDisjoint && a == b)) return;
    }
    uint64_t cost = 0;
    for (const auto& edge : p.reuse_penalties) {
      const auto overlap = occupied[edge.first] & occupied[edge.second];
      cost += edge.weight * (edge.per_byte ? overlap.count() : overlap.any());
    }
    if (!best || Score{cost, peak} < *best) best = Score{cost, peak};
  };
  visit(visit, 0, initial_peak);
  return best;
}

void TestAlignedCliqueFloors() {
  // Three 3-byte roots need two padding bytes. The reservation fills
  // one of them, and the final root needs no trailing padding.
  dsa::DsaProblem p;
  p.pools = {{0, 11, {{3, 4}}}};
  p.buffers = {{0, 3, 4, 0, {0, 1}}, {1, 3, 4, 0, {0, 1}}, {2, 3, 4, 0, {0, 1}}};
  RequireOptimal(p, dsa::Solve(p, {3, 32}), 0, 11);
  p.pools[0].capacity = 10;
  const auto miss = dsa::Solve(p);
  Require(miss.stop_reason == dsa::StopReason::kProvenInfeasible && miss.statistics.nodes == 0 &&
              !dsa::CheckCapacity(p).has_violation(),
          "aligned placement can fail at the root even when all raw bytes fit");

  // The same triangle now bounds only zero-cost layouts. The tight pool
  // can still reuse a slot by paying the flat fee instead of a byte price.
  p.buffers[2].lifetime = {1, 2};
  p.reuse_penalties = {{0, 2, 2}, {1, 2, 1, {}, true}};
  RequireOptimal(p, dsa::Solve(p), 2, 7);
  p.pools[0].capacity = 11;
  RequireOptimal(p, dsa::Solve(p, {3, 32}), 0, 11);

  // Even when the sum of rounded widths overflows, omitting the last
  // root's padding can leave a representable peak exactly at UINT64_MAX.
  constexpr auto max = std::numeric_limits<uint64_t>::max();
  p.pools = {{0, max, {}}};
  p.buffers = {{0, max - 1, max - 1, 0, {0, 1}}, {1, 1, max - 1, 0, {0, 1}}};
  p.reuse_penalties.clear();
  RequireOptimal(p, dsa::Solve(p), 0, max);
  for (auto& root : p.buffers) root.alignment = max;
  Require(dsa::Solve(p).stop_reason == dsa::StopReason::kProvenInfeasible,
          "an aligned peak above UINT64_MAX must not wrap");
}

void TestZeroCostPeakLimit() {
  dsa::DsaProblem p;
  p.pools = {{0, 16, {}}};
  p.buffers = {{0, 3, 2, 0, {0, 1}}, {1, 3, 4, 0, {1, 2}}, {2, 3, 6, 0, {2, 3}}};
  p.reuse_penalties = {{0, 1, 5}, {1, 2, 4, {}, true}, {0, 2, 3}};

  // The first zero-cost chain starts at (0, 4, 12). Improving its peak
  // forces root 2 down to at most 6. Interrupt propagation through the
  // earlier decision and retain the incumbent without claiming a proof.
  const auto first = dsa::Solve(p, {3, 64});
  Require(first.stop_reason == dsa::StopReason::kSearchExhausted && first.solution &&
              first.objective.reuse_cost == 0 && first.objective.max_peak == 15,
          "a cheaper placement may have to increase the initial peak");
  const auto cutoff = first.statistics.propagations + 1;
  const auto interrupted = dsa::Solve(p, {64, cutoff});
  Require(interrupted.stop_reason == dsa::StopReason::kSearchExhausted && interrupted.solution &&
              interrupted.solution->offsets == first.solution->offsets &&
              interrupted.statistics.propagations == cutoff,
          "a partial peak-bound propagation must preserve the complete incumbent");
  RequireOptimal(p, dsa::Solve(p, {9, 64}), 0, 11);

  // Vary both domain endpoints and interior gaps. Enumerate all legal
  // byte layouts independently, including cases with unavoidable charges.
  for (uint64_t capacity = 7; capacity <= 16; ++capacity) {
    for (uint64_t hole = 0; hole <= capacity; ++hole) {
      p.pools = {{0, capacity, {}}};
      if (hole) p.pools[0].reserved_ranges = {{hole - 1, hole}};
      const auto expected = EnumerateLayouts(p);
      const auto result = dsa::Solve(p);
      if (expected) {
        RequireOptimal(p, result, expected->first, expected->second);
      } else {
        Require(result.stop_reason == dsa::StopReason::kProvenInfeasible && !result.solution,
                "no aligned root may straddle a reserved byte");
      }
    }
  }
}

void TestCommonGridAndTranslatedMidpoint() {
  dsa::DsaProblem p;
  p.pools = {{0, 16, {{0, 4}}}};
  p.buffers = {{0, 8, 1, 0, {0, 2}}, {1, 4, 2, 0, {0, 2}}, {2, 8, 4, 0, {2, 3}}};
  p.window_constraints = {{0, 2, {0, 4}, {4, 4}, dsa::WindowRule::kDisjoint}};
  p.reuse_penalties = {{0, 2, 1, {}, true}, {1, 2, 3}};
  // The first two roots fill the 12 free bytes. Paying a flat 3 to
  // avoid four charged bytes is worthwhile, even on a four-byte grid.
  const auto expected = EnumerateLayouts(p);
  Require(expected == Score{7, 16}, "byte enumeration must favor partial overlap");
  RequireOptimal(p, dsa::Solve(p), expected->first, expected->second);

  // The forbidden interval has boundaries -4 and 8. Its allowed midpoint
  // is +2, the only possible translation. A grid chosen solely from the
  // two separation boundaries would silently remove this exact alias.
  p.pools = {{0, 12, {}}};
  p.buffers = {{0, 12, 4, 0, {0, 1}}, {1, 8, 2, 0, {1, 2}}};
  p.window_constraints = {{0, 1, {2, 6}, {0, 6}, dsa::WindowRule::kExactOrDisjoint}};
  p.reuse_penalties.clear();
  const auto translated = dsa::Solve(p);
  Require(
      EnumerateLayouts(p) == Score(0, 12) && translated.solution && OffsetOf(*translated.solution, 1) == 2,
      "a legal exact midpoint must survive coarsening");

  // The reservation and size define a four-byte grid, but [4, 8]
  // contains just one multiple of three and it lies off that grid.
  p.pools = {{0, 12, {{0, 4}}}};
  p.buffers = {{0, 4, 3, 0, {0, 1}}};
  p.window_constraints.clear();
  const auto unaligned = dsa::Solve(p);
  Require(EnumerateLayouts(p) == Score{0, 10}, "only base 6 is legal");
  RequireOptimal(p, unaligned, 0, 10);
}

void TestExhaustiveSmallPlacements() {
  // Vary the hole, alignment and alias permission independently. Multiple
  // windows restrict the same pair in both directions, mixed per-byte and
  // flat charges force tradeoffs after rolling back an explored branch.
  dsa::DsaProblem p;
  p.buffers = {{0, 3, 1, 0, {0, 3}}, {1, 2, 2, 0, {1, 4}}, {2, 4, 1, 0, {3, 5}}, {3, 3, 1, 0, {5, 6}}};
  p.reuse_penalties = {{2, 0, 7, {}, true}, {0, 2, 3}, {0, 3, 5}, {3, 1, 2, {}, true}, {2, 3, 1, {}, true}};
  for (const auto rule : {dsa::WindowRule::kDisjoint, dsa::WindowRule::kExactOrDisjoint}) {
    p.window_constraints = {{2, 0, {2, 2}, {1, 2}, rule},
                            {0, 2, {0, 1}, {1, 2}, dsa::WindowRule::kDisjoint},
                            {2, 3, {0, 2}, {1, 2}, rule}};
    for (uint64_t capacity = 6; capacity <= 10; ++capacity) {
      for (uint64_t hole = 0; hole <= capacity; ++hole) {
        p.pools = {{0, capacity, {}}};
        if (hole) p.pools[0].reserved_ranges = {{hole - 1, hole}};
        for (uint64_t alignment : {1, 2, 3}) {
          p.buffers[2].alignment = alignment;
          const auto expected = EnumerateLayouts(p);
          const auto result = dsa::Solve(p);
          if (expected) {
            RequireOptimal(p, result, expected->first, expected->second);
          } else {
            Require(result.stop_reason == dsa::StopReason::kProvenInfeasible && !result.solution,
                    "search must agree with exhaustive byte enumeration on infeasibility");
          }

          dsa::SolverOptions anti;
          anti.goal = dsa::PlacementGoal::kAntiAliasing;
          const auto placed = dsa::Solve(p, anti);
          if (expected) {
            Require(placed.stop_reason == dsa::StopReason::kOptimal && placed.solution &&
                        dsa::ValidateSolution(p, *placed.solution).empty() &&
                        dsa::EvaluateObjective(p, *placed.solution).reuse_cost == expected->first,
                    "anti-aliasing must reach the enumerated minimum cost regardless of peak");
          } else {
            Require(placed.stop_reason == dsa::StopReason::kProvenInfeasible && !placed.solution,
                    "anti-aliasing must agree with exhaustive enumeration on infeasibility");
          }
        }
      }
    }
  }
}

void TestConflictBackjumpingAndTightCliqueFirst() {
  // Early pair traps a long-lived root `e2`, followed by 20 unrelated middle
  // pairs, then a full-capacity late 4-clique `{e2, p, q, r}`. Chronological
  // DFS in lifetime order thrashes 2^20 branches; tightness-first + CBJ solves
  // linearly.
  constexpr uint64_t k = 1024;
  dsa::DsaProblem p;
  p.pools = {{0, 184 * k, {}}};
  p.buffers.push_back({0, 60 * k, 128, 0, {1, 5}});    // e0
  p.buffers.push_back({1, 40 * k, 128, 0, {3, 200}});  // e2 (long-lived)
  p.buffers.push_back({2, 64 * k, 128, 0, {7, 9}});    // e1
  dsa::BufferId next_id = 3;
  for (int m = 0; m < 20; ++m) {
    const int64_t t = 12 + m * 6;
    p.buffers.push_back({next_id++, 24 * k, 128, 0, {t, t + 4}});
    p.buffers.push_back({next_id++, 24 * k, 128, 0, {t + 1, t + 5}});
  }
  p.buffers.push_back({next_id++, 48 * k, 128, 0, {190, 202}});  // p
  p.buffers.push_back({next_id++, 48 * k, 128, 0, {191, 203}});  // q
  p.buffers.push_back({next_id++, 48 * k, 128, 0, {192, 204}});  // r

  const auto solved = dsa::Solve(p);
  Require(solved.status == dsa::SolveStatus::kFeasible && solved.solution &&
              dsa::ValidateSolution(p, *solved.solution).empty(),
          "20 unrelated middle pairs must not cause SearchExhausted on a feasible tight clique");
  Require(solved.statistics.first_solution_nodes < 128,
          "tightness-first + CBJ must find the first layout linearly");

  // Shifted-window infeasibility preceded by 18 unrelated non-interfering
  // middle pairs: CBJ + tightness-first must prove ProvenInfeasible directly
  // without thrashing 2^18 unrelated middle choices.
  dsa::DsaProblem unsat;
  unsat.pools = {{0, 12, {}}};
  unsat.buffers = {{0, 10, 2, 0, {0, 200}}, {1, 8, 4, 0, {180, 200}}};
  unsat.window_constraints = {{0, 1, {2, 8}, {0, 8}, dsa::WindowRule::kDisjoint}};
  dsa::BufferId uid = 2;
  for (int m = 0; m < 18; ++m) {
    const int64_t t = 10 + m * 6;
    const auto u = uid++;
    const auto v = uid++;
    unsat.buffers.push_back({u, 1, 1, 0, {t, t + 4}});
    unsat.buffers.push_back({v, 1, 1, 0, {t + 1, t + 5}});
    unsat.non_interfering.push_back({0, u});
    unsat.non_interfering.push_back({0, v});
  }
  const auto unsat_res = dsa::Solve(unsat);
  Require(unsat_res.status == dsa::SolveStatus::kNoFit &&
              unsat_res.stop_reason == dsa::StopReason::kProvenInfeasible && unsat_res.statistics.nodes < 64,
          "CBJ + tightness-first must prove infeasibility without thrashing unrelated middle pairs");
}

void TestConnectedComponentsAndRoundRobinFairness() {
  // 1. Single pool with one unavoidable-cost component and 8 independent
  // zero-cost-capable components: component decomposition must solve all 9
  // optimally without Cartesian blowup or intra-pool starvation.
  constexpr uint64_t k = 1024;
  dsa::DsaProblem p;
  p.pools = {{0, 64 * k, {}}};
  // Component 0: A(32K), B(32K) live [0,2) fill pool; C(48K) live [2,4) must
  // overlap at least 16K of A (weight 10) and 32K of B (weight 1) -> cost > 0.
  p.buffers = {{0, 32 * k, 128, 0, {0, 2}}, {1, 32 * k, 128, 0, {0, 2}}, {2, 48 * k, 128, 0, {2, 4}}};
  p.reuse_penalties = {{0, 2, 10, {}, true}, {1, 2, 1, {}, true}};
  dsa::BufferId id = 3;
  for (int c = 0; c < 8; ++c) {
    const int64_t t = 10 + c * 6;
    const auto a = id++;
    const auto b = id++;
    p.buffers.push_back({a, 32 * k, 128, 0, {t, t + 2}});
    p.buffers.push_back({b, 32 * k, 128, 0, {t + 2, t + 4}});
    p.reuse_penalties.push_back({a, b, 5, {}, true});
  }
  // Also add an isolated 128B root to verify per-component CommonGrid does not
  // degrade the 32 KiB components.
  p.buffers.push_back({id++, 128, 128, 0, {100, 102}});

  const auto single_pool = dsa::Solve(p);
  RequireOptimal(p, single_pool, (16 * 10 + 32 * 1) * k, 64 * k);
  Require(single_pool.statistics.nodes < 128,
          "disconnected components inside one pool must solve additively, not multiplicatively");

  // 2. Multi-pool round-robin fairness: Pool 0 has a dense unavoidable-cost
  // clique that consumes budget; Pools 1 and 2 each have a simple separable
  // reuse pair. Under a tight node budget (300 nodes), Pools 1 and 2 must
  // still reach zero overlap instead of being starved by Pool 0.
  dsa::DsaProblem mp;
  mp.pools = {{0, 20, {}}, {1, 8, {}}, {2, 8, {}}};
  // Pool 0: 8 sequential 6B roots with pairwise soft penalties (unavoidable
  // positive cost in 20B since 8*6=48 > 20, forcing > 300 nodes to prove optimal).
  for (dsa::BufferId i = 0; i < 8; ++i) {
    mp.buffers.push_back({i, 6, 1, 0, {static_cast<int64_t>(i * 2), static_cast<int64_t>(i * 2 + 2)}});
  }
  for (dsa::BufferId i = 0; i < 8; ++i) {
    for (dsa::BufferId j = i + 1; j < 8; ++j) {
      mp.reuse_penalties.push_back({i, j, static_cast<uint64_t>((i + j) % 5 + 1), {}, true});
    }
  }
  // Pool 1 & Pool 2: two 4B sequential roots each, easily separated to 0 cost.
  mp.buffers.push_back({100, 4, 4, 1, {0, 2}});
  mp.buffers.push_back({101, 4, 4, 1, {2, 4}});
  mp.reuse_penalties.push_back({100, 101, 1000, {}, true});
  mp.buffers.push_back({200, 4, 4, 2, {0, 2}});
  mp.buffers.push_back({201, 4, 4, 2, {2, 4}});
  mp.reuse_penalties.push_back({200, 201, 1000, {}, true});

  const auto fair = dsa::Solve(mp, {300, 16384});
  Require(fair.status == dsa::SolveStatus::kFeasible && fair.solution &&
              dsa::ValidateSolution(mp, *fair.solution).empty(),
          "multi-pool problem must remain feasible under tight budget");
  Require(OffsetOf(*fair.solution, 100) != OffsetOf(*fair.solution, 101),
          "Pool 0 must not starve Pool 1 reuse optimization");
  Require(OffsetOf(*fair.solution, 200) != OffsetOf(*fair.solution, 201),
          "Pool 0 must not starve Pool 2 reuse optimization");
}

void TestCliqueZeroCostFloorTerminatesEarly() {
  // 14 sequential stages of (u_k, v_k, w_k), each 32 KiB, where u_k and v_k
  // conflict, ExactOrDisjoint(u_k, w_k) holds, and w_k has reuse penalties to
  // u_{k+1} and v_{k+1}. The triangle {w_k, u_{k+1}, v_{k+1}} forces any
  // zero-cost layout to have peak >= 96 KiB, so search must prove Optimal as
  // soon as (0, 96 KiB) is found instead of exhausting 4096 nodes.
  constexpr uint64_t k = 1024;
  dsa::DsaProblem p;
  p.pools = {{0, 184 * k, {}}};
  dsa::BufferId id = 0;
  std::optional<dsa::BufferId> prev_w;
  for (int s = 0; s < 14; ++s) {
    const int64_t t = s * 10;
    const auto u = id++;
    const auto v = id++;
    const auto w = id++;
    p.buffers.push_back({u, 32 * k, 128, 0, {t + 1, t + 5}});
    p.buffers.push_back({v, 32 * k, 128, 0, {t + 3, t + 5}});
    p.buffers.push_back({w, 32 * k, 128, 0, {t + 5, t + 7}});
    p.exact_or_disjoint.push_back({u, w});
    p.exact_or_disjoint.push_back({v, w});
    if (prev_w) {
      p.reuse_penalties.push_back({*prev_w, u, 1, {}, true});
      p.reuse_penalties.push_back({*prev_w, v, 1, {}, true});
    }
    prev_w = w;
  }
  const auto res = dsa::Solve(p);
  RequireOptimal(p, res, 0, 96 * k);
  Require(res.statistics.nodes < 64,
          "clique zero-cost peak floor must certify (0, 96 KiB) without spinning 4096 nodes");
}

void TestAntiAliasingDisjointAndReservedHoles() {
  constexpr uint64_t k = 1024;
  dsa::DsaProblem p;
  // 240 KiB bank with a 16 KiB reserved hole at [64K, 80K). Four sequential
  // 32 KiB roots (sum = 128 KiB <= 224 KiB free) have no hard overlap.
  p.pools = {{0, 240 * k, {{64 * k, 80 * k}}}};
  for (dsa::BufferId i = 0; i < 4; ++i) {
    p.buffers.push_back({i, 32 * k, 128, 0, {static_cast<int64_t>(i * 2), static_cast<int64_t>(i * 2 + 2)}});
  }
  // Default kMinimizePeak packs all four at 0 (peak = 80 KiB due to reserved range).
  const auto min_peak = dsa::Solve(p);
  RequireOptimal(p, min_peak, 0, 80 * k);

  // kAntiAliasing places every root pairwise disjointly around the reserved hole in 1 node.
  dsa::SolverOptions aa;
  aa.goal = dsa::PlacementGoal::kAntiAliasing;
  const auto disjoint = dsa::Solve(p, aa);
  Require(disjoint.status == dsa::SolveStatus::kFeasible &&
              disjoint.stop_reason == dsa::StopReason::kOptimal && disjoint.solution &&
              dsa::ValidateSolution(p, *disjoint.solution).empty(),
          "kAntiAliasing must place non-conflicting roots disjointly around reserved holes");
  Require(disjoint.statistics.nodes == 1, "Phase 0 disjoint placement must take 1 node");
  for (dsa::BufferId i = 0; i < 4; ++i) {
    for (dsa::BufferId j = i + 1; j < 4; ++j) {
      const auto a = OffsetOf(*disjoint.solution, i);
      const auto b = OffsetOf(*disjoint.solution, j);
      Require(a + 32 * k <= b || b + 32 * k <= a, "Phase 0 roots must be pairwise disjoint");
    }
  }

  // Respect max_nodes == 0 (used by force_no_fit paths).
  aa.max_nodes = 0;
  const auto zero_budget = dsa::Solve(p, aa);
  Require(zero_budget.status == dsa::SolveStatus::kNoFit &&
              zero_budget.stop_reason == dsa::StopReason::kSearchExhausted,
          "kAntiAliasing Phase 0 must honor max_nodes == 0");
}

void TestAntiAliasingHeadroomLruAndPingPong() {
  constexpr uint64_t k = 1024;
  dsa::SolverOptions aa;
  aa.goal = dsa::PlacementGoal::kAntiAliasing;

  // 1. dcr_xgamma-shaped workload: 292 KiB total in 240 KiB UB.
  // r0(64K), r1(64K) co-live -> r2(64K) exact-or-disjoint in-place with r0/r1 ->
  // r3(4K), r4(64K), r5(64K) with cross-pipe penalties from r2.
  // Must fill UB up to 228 KiB with reuse_cost == 0 and keep r2 disjoint from r3, r4, r5.
  {
    dsa::DsaProblem p;
    p.pools = {{0, 240 * k, {}}};
    p.buffers = {
        {0, 64 * k, 128, 0, {1, 5}},    // x
        {1, 64 * k, 128, 0, {3, 5}},    // res
        {2, 64 * k, 128, 0, {5, 9}},    // add = x + res (in-place allowed with 0 or 1)
        {3, 4 * k, 128, 0, {9, 13}},    // rsqrt (co-live with gamma)
        {4, 64 * k, 128, 0, {11, 13}},  // gamma
        {5, 64 * k, 128, 0, {13, 15}},  // out
    };
    p.exact_or_disjoint = {{0, 2}, {1, 2}};
    p.reuse_penalties = {{2, 3, 16384}, {2, 4, 16384}, {2, 5, 16384}};
    const auto res = dsa::Solve(p, aa);
    Require(res.status == dsa::SolveStatus::kFeasible && res.stop_reason == dsa::StopReason::kOptimal &&
                res.solution && dsa::ValidateSolution(p, *res.solution).empty(),
            "dcr_xgamma workload must solve Optimal under kAntiAliasing");
    Require(res.objective.reuse_cost == 0, "dcr_xgamma workload must achieve zero cross-pipe reuse cost");
    Require(res.objective.max_peak <= 240 * k && res.objective.max_peak >= 196 * k,
            "kAntiAliasing must utilize UB headroom instead of collapsing to min-peak");
    const auto r2 = OffsetOf(*res.solution, 2);
    for (dsa::BufferId later : {3u, 4u, 5u}) {
      const auto off = OffsetOf(*res.solution, later);
      const auto sz = p.buffers[later].size;
      Require(r2 + 64 * k <= off || off + sz <= r2, "r2 must not alias any later cross-pipe consumer");
    }
  }

  // 2. 4 x 32 KiB sequential tiles in 64 KiB L0B with strictly convex recency
  // weights must select alternating ping-pong (0, 32K, 0, 32K), not (0, 32K, 32K, 0).
  {
    dsa::DsaProblem p;
    p.pools = {{0, 64 * k, {}}};
    for (dsa::BufferId i = 0; i < 4; ++i) {
      p.buffers.push_back(
          {i, 32 * k, 512, 0, {static_cast<int64_t>(i * 2), static_cast<int64_t>(i * 2 + 2)}});
    }
    p.reuse_penalties = {
        {0, 1, 16384}, {1, 2, 16384}, {2, 3, 16384},  // rank 0
        {0, 2, 4096},  {1, 3, 4096},                  // rank 1
        {0, 3, 2048},                                 // rank 2
    };
    const auto res = dsa::Solve(p, aa);
    Require(res.status == dsa::SolveStatus::kFeasible && res.stop_reason == dsa::StopReason::kOptimal &&
                res.solution && dsa::ValidateSolution(p, *res.solution).empty(),
            "4x32KiB L0B ping-pong must solve Optimal");
    Require(OffsetOf(*res.solution, 0) != OffsetOf(*res.solution, 1) &&
                OffsetOf(*res.solution, 1) != OffsetOf(*res.solution, 2) &&
                OffsetOf(*res.solution, 2) != OffsetOf(*res.solution, 3),
            "convex recency penalties must enforce alternating ping-pong layout");
  }
}

}  // namespace

int main() {
  try {
    TestFeasiblePackingAndTemporalConflict();
    TestTightAlignedPacking();
    TestExplicitHardSeparation();
    TestSameBaseOrDisjointPlacement();
    TestSameBaseHoleInBlockedRange();
    TestReusePenaltyContributions();
    TestPricesPreserveFeasibleGeometry();
    TestRankFeasiblePlacements();
    TestPairedWindowsFollowTheirBuffers();
    TestWindowAlternativesKeepPathEndpointsPaired();
    TestAlignedWindowBoundaryCanAvoidCostInsideAnotherBuffer();
    TestWindowAlternativesChargeOnceAndAvoidCounterOverflow();
    TestWindowValidationAndRelaxationPreserveGeometry();
    TestPairedWindowByteOracle();
    TestWindowTranslationAtMaximumAddress();
    TestExactOrDisjointWholeBuffers();
    TestPenaltyFreeExactBase();
    TestExactOrDisjointAlignmentAndPeak();
    TestExactOrDisjointValidation();
    TestOperandWindowIntersections();
    TestTranslatedWindowStarts();
    TestWindowArithmetic();
    TestWeightedRootBytes();
    TestWeightedPenaltyAvoidance();
    TestCapacityNoFit();
    TestAlignmentAndReservedRanges();
    TestDeterministicResult();
    TestSecondaryPeakObjective();
    TestRejectsPenaltyOnLifetimeConflict();
    TestPipelineOnlyRelaxation();
    TestRelaxedPairCanRemainInactive();
    TestPipelineRelaxationIgnoresLifetimeConflict();
    TestIndependentValidationRejectsCorruption();
    TestNonInterferingPairAllowsReuseDespiteCoarseOverlap();
    TestExplicitSeparationOverridesNonInterferingPair();
    TestNonInterferingPairValidationRejectsInvalidEndpoints();
    TestEstimateUnboundedPoolPeaksAttributesOverflow();
    TestConservativeCapacityAndFragmentation();
    TestCheckCapacityTwoIndependentWindows();
    TestCheckCapacityReservedUnionAndSingleRoot();
    TestCheckCapacityNonInterferingExactAndHardSeparations();
    TestDefaultBudgetOnDenseAndSparseConflicts();
    TestFourRootPacking();
    TestShiftedExactAlias();
    TestPropagationAndContradictoryCycle();
    TestWideSignedDifferences();
    TestWeightedMinimumAndZeroWeight();
    TestSoftOverlapCanBeOptimal();
    TestReservationPosition();
    TestSharedBudgetAndCompleteLayouts();
    TestAlignedCliqueFloors();
    TestZeroCostPeakLimit();
    TestCommonGridAndTranslatedMidpoint();
    TestExhaustiveSmallPlacements();
    TestConflictBackjumpingAndTightCliqueFirst();
    TestConnectedComponentsAndRoundRobinFairness();
    TestCliqueZeroCostFloorTerminatesEarly();
    TestAntiAliasingDisjointAndReservedHoles();
    TestAntiAliasingHeadroomLruAndPingPong();
  } catch (const std::exception& error) {
    std::cerr << "DSA-RP solver test failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
