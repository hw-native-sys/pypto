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

#ifndef PYPTO_IR_TRANSFORMS_DSA_DSA_REUSE_PENALTY_SOLVER_H_
#define PYPTO_IR_TRANSFORMS_DSA_DSA_REUSE_PENALTY_SOLVER_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pypto {
namespace ir {
namespace dsa {

/**
 * @file
 * @brief IR-independent capacity-constrained DSA with weighted reuse penalties.
 *
 * The model is deliberately limited to the structure produced by PyPTO after
 * semantic aliases have been materialized. Each problem covers a single
 * address space. Buffers have conservative half-open lifetimes. Correctness
 * constraints are hard. A reuse penalty is activated when two lifetime-
 * compatible buffers occupy overlapping byte ranges.
 *
 * For n buffers, R configured orders, W paired windows and a bounded
 * number of reserved ranges, constructive search takes
 * O(R * (n^2 + W) log(n + W)). Each order sweeps sorted hard and soft
 * boundaries. The explicit conflict graph can itself have O(n^2) edges.
 * If every constructive order fails, a feasibility-only fallback tests at
 * most the configured number of aligned candidates per solve.
 */

using BufferId = uint32_t;

struct Interval {
  int64_t begin = 0;
  int64_t end = 0;

  [[nodiscard]] bool Overlaps(const Interval& other) const noexcept {
    return begin < other.end && other.begin < end;
  }
};

struct AddressRange {
  uint64_t begin = 0;
  uint64_t end = 0;
};

struct Buffer {
  BufferId id = 0;
  uint64_t size = 0;
  uint64_t alignment = 1;
  Interval lifetime;
};

struct Separation {
  BufferId first = 0;
  BufferId second = 0;
};

/**
 * @brief Allow two buffers to use the same base address or disjoint ranges.
 *
 * This represents an operation-supported in-place choice. Same-base reuse can
 * have unequal extents, as for a safe narrowing cast. Staggered overlap is
 * forbidden because it can overwrite an unread part of an operand.
 */
struct SameBaseOrDisjoint {
  BufferId first = 0;
  BufferId second = 0;
};

/// One pair of half-open byte ranges in the two allocation coordinate systems.
struct PairedReuseWindow {
  AddressRange first;
  AddressRange second;
};

struct ReusePenalty {
  BufferId first = 0;
  BufferId second = 0;
  uint64_t weight = 0;
  /// Empty uses both whole allocations. Otherwise this record charges its
  /// weight once if any of the paired windows overlaps after translation.
  std::vector<PairedReuseWindow> windows{};
};

/// One address space. A failed insertion leaves the instance unchanged.
/// Buffers precede their edges and their geometry cannot change afterwards.
/// Capacity constrains solutions, so an oversized buffer is a valid input.
class DsaProblem {
 public:
  [[nodiscard]] static std::optional<DsaProblem> Create(uint64_t capacity);
  [[nodiscard]] bool Reserve(AddressRange range);
  [[nodiscard]] bool AddBuffer(Buffer buffer);
  [[nodiscard]] bool AddSeparation(Separation pair);
  [[nodiscard]] bool AddSameBaseOrDisjoint(SameBaseOrDisjoint pair);
  [[nodiscard]] bool AddReusePenalty(const ReusePenalty& penalty);

  [[nodiscard]] uint64_t Capacity() const { return capacity_; }
  [[nodiscard]] const auto& ReservedRanges() const { return reserved_ranges_; }
  [[nodiscard]] const auto& Buffers() const { return buffers_; }
  [[nodiscard]] const auto& Separations() const { return separations_; }
  [[nodiscard]] const auto& SameBaseOrDisjointPairs() const { return same_base_or_disjoint_; }
  [[nodiscard]] const auto& ReusePenalties() const { return reuse_penalties_; }
  [[nodiscard]] const Buffer* Find(BufferId id) const;
  /// For endpoints of edges already admitted to this problem.
  [[nodiscard]] size_t IndexOf(BufferId id) const { return index_.at(id); }

  /// Only the caller knows which hard constraints are policy-relaxable.
  [[nodiscard]] std::optional<DsaProblem> RelaxSeparationsToPenalties(
      const std::vector<Separation>& relaxable, uint64_t weight) const;

 private:
  explicit DsaProblem(uint64_t capacity) : capacity_(capacity) {}
  uint64_t capacity_;
  uint64_t total_weight_ = 0;
  std::unordered_map<BufferId, size_t> index_;
  std::vector<AddressRange> reserved_ranges_;
  std::vector<Buffer> buffers_;
  std::vector<Separation> separations_;
  std::vector<ReusePenalty> reuse_penalties_;
  std::vector<SameBaseOrDisjoint> same_base_or_disjoint_;
};

struct DsaSolution {
  std::map<BufferId, uint64_t> offsets;

  [[nodiscard]] const uint64_t* Find(BufferId id) const noexcept {
    const auto found = offsets.find(id);
    return found == offsets.end() ? nullptr : &found->second;
  }
};

enum class SolveStatus {
  kFeasible,
  // A capacity lower bound or exhaustive search proved that no placement fits.
  kNoFit,
  // The initial heuristics found no placement and the capacity bound was inconclusive.
  kHeuristicMiss,
  // The constructive search failed and the exact fallback reached its fixed
  // work budget before proving feasibility or infeasibility.
  kSearchExhausted,
};

struct SolverStatistics {
  uint64_t candidate_offsets_evaluated = 0;
  size_t orders_evaluated = 0;
  bool first_fit_seed_feasible = false;
  bool selected_first_fit_seed = false;
  uint64_t exact_candidates_evaluated = 0;
  bool exact_fallback_used = false;
  bool exact_search_complete = false;
};

struct DsaResult {
  SolveStatus status = SolveStatus::kHeuristicMiss;
  std::optional<DsaSolution> solution;
  uint64_t reuse_cost = 0;
  SolverStatistics statistics;
  std::vector<std::string> diagnostics;
  /// Mutually disjoint buffers exceeding unreserved capacity, in deterministic
  /// clique construction order. Other kNoFit results may have no witness.
  std::optional<std::vector<BufferId>> capacity_conflict;
};

struct CanonicalGreedyOptions {
  uint64_t seed = 0;
  size_t random_restarts = 4;
  uint64_t exact_search_candidate_budget = 100000;
};

/**
 * @brief Deterministic canonical greedy solver for the PyPTO DSA-RP model.
 *
 * Before placement, a greedy clique of mandatory conflicts gives a lower
 * bound on required bytes. Exceeding unreserved capacity proves infeasibility.
 *
 * For each buffer, the solver tests offset zero, aligned ends of forbidden
 * base ranges and soft overlap boundaries. It rejects candidates
 * that violate hard constraints or capacity, then chooses the minimum
 * incremental reuse cost and lowest offset. It evaluates size-, birth-, and
 * incident-weight orders plus deterministic seeded restarts.
 *
 * Size-ordered first fit is another heuristic attempt. It ignores penalties
 * when choosing addresses, then competes under the same objective as every
 * other attempt. Only a strictly lower reuse cost replaces the incumbent.
 * If first fit and all priced orders fail, Solve retries
 * without soft costs, including orders generated independently of those costs.
 * If no feasible placement has been found, backtracking
 * explores every aligned address up to a fixed candidate budget. It either
 * returns a witness, proves no fit, or reports search exhaustion explicitly.
 */
class CanonicalGreedySolver {
 public:
  explicit CanonicalGreedySolver(CanonicalGreedyOptions options = {});

  /// Check the capacity bound and run first fit and the initial priced orders.
  /// A miss leaves feasibility unresolved. Invalid placements raise InternalError.
  [[nodiscard]] DsaResult SolveHeuristics(const DsaProblem& problem) const;

  /// On a heuristic miss, also try penalty-free orders and bounded backtracking.
  [[nodiscard]] DsaResult Solve(const DsaProblem& problem) const;

 private:
  [[nodiscard]] DsaResult SolveImpl(const DsaProblem& problem, bool allow_recovery) const;

  CanonicalGreedyOptions options_;
};

/**
 * @brief Recompute every structural and capacity invariant for a solution.
 *
 * An empty result means the solution is valid.
 */
[[nodiscard]] std::vector<std::string> ValidateSolution(const DsaProblem& problem,
                                                        const DsaSolution& solution);

/// Sum the weights of active reuse edges, charging each record once.
[[nodiscard]] uint64_t EvaluateReuseCost(const DsaProblem& problem, const DsaSolution& solution);

/// High-water mark in bytes for diagnostics only.
[[nodiscard]] uint64_t PeakUsage(const DsaProblem& problem, const DsaSolution& solution);

/// Return the weight charged by each reuse penalty, in problem order.
[[nodiscard]] std::vector<uint64_t> EvaluateReusePenaltyContributions(const DsaProblem& problem,
                                                                      const DsaSolution& solution);

/**
 * @brief Count selected pairs whose placed byte ranges overlap.
 */
[[nodiscard]] size_t CountOverlappingPairs(const DsaProblem& problem, const DsaSolution& solution,
                                           const std::vector<Separation>& pairs);

}  // namespace dsa
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_DSA_DSA_REUSE_PENALTY_SOLVER_H_
