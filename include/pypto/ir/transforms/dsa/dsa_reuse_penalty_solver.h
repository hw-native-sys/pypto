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
 * semantic aliases have been materialized: each buffer belongs to one fixed
 * memory pool and has one conservative half-open lifetime. Correctness
 * constraints are hard. A reuse penalty is activated when two lifetime-
 * compatible buffers occupy overlapping byte ranges. The weight may be per
 * pair or per byte of intersection.
 *
 * Solve uses deterministic branch and bound on signed differences of base
 * addresses. All pools share one budget. Search can stop before optimality,
 * in which case only independently validated, complete layouts are returned.
 */

using BufferId = uint32_t;
using PoolId = int32_t;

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

struct Pool {
  PoolId id = 0;
  uint64_t capacity = 0;
  std::vector<AddressRange> reserved_ranges;
};

struct Buffer {
  BufferId id = 0;
  uint64_t size = 0;
  uint64_t alignment = 1;
  PoolId pool = 0;
  Interval lifetime;
  // Proven co-reachable subintervals for the capacity sweep, sorted and
  // disjoint within `lifetime`. Null uses the full lifetime; an empty vector
  // excludes conservative liveness from the proof. Placement always enforces
  // the full lifetime and all explicit separations.
  std::optional<std::vector<Interval>> capacity_lifetimes = std::nullopt;
};

struct Separation {
  BufferId first = 0;
  BufferId second = 0;
};

/// Equal-size buffers in one pool may reuse the entire byte range or be
/// disjoint. This never overrides a lifetime conflict or a hard separation.
struct ExactOrDisjoint {
  BufferId first = 0;
  BufferId second = 0;
};

/// A non-empty byte range relative to a root's base address.
struct ByteWindow {
  uint64_t offset = 0;
  uint64_t size = 0;
};

enum class WindowRule : uint8_t { kDisjoint, kExactOrDisjoint };

/// The adapter proves layout and row-stride compatibility before allowing
/// exact aliasing. All rules on a pair apply together, including whole-root
/// exclusions. Overlap outside these operand windows is otherwise allowed.
/// Windows can be conservative bounds. To certify whole-root exclusion
/// for capacity proofs the adapter must emit an explicit Separation.
struct WindowConstraint {
  BufferId first = 0;
  BufferId second = 0;
  ByteWindow first_window;
  ByteWindow second_window;
  WindowRule rule = WindowRule::kDisjoint;
};

/// Buffers whose coarse linear lifetimes overlap solely because they live on
/// mutually exclusive control-flow arms (e.g. opposite arms of an scf.if
/// yielding to the same phi slot). Explicit `separations` always take
/// precedence over `non_interfering`.
struct NonInterferingPair {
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
  bool per_byte = false;  ///< Charge per overlapping root byte, otherwise once per overlap.
};

struct DsaProblem {
  std::vector<Pool> pools;
  std::vector<Buffer> buffers;
  std::vector<Separation> separations;
  std::vector<ReusePenalty> reuse_penalties;
  std::vector<SameBaseOrDisjoint> same_base_or_disjoint{};
  std::vector<NonInterferingPair> non_interfering;
  std::vector<ExactOrDisjoint> exact_or_disjoint;
  std::vector<WindowConstraint> window_constraints;
};

struct DsaSolution {
  std::map<BufferId, uint64_t> offsets;

  [[nodiscard]] const uint64_t* Find(BufferId id) const noexcept {
    const auto found = offsets.find(id);
    return found == offsets.end() ? nullptr : &found->second;
  }
};

struct ObjectiveValue {
  uint64_t reuse_cost = 0;
  uint64_t total_peak = 0;
  uint64_t max_peak = 0;
  std::map<PoolId, uint64_t> peak_by_pool;
};

enum class SolveStatus { kFeasible, kNoFit, kInvalidProblem };

// SearchExhausted can accompany either Feasible (incumbent available) or
// NoFit (no complete layout yet). Only ProvenInfeasible rules out this problem.
enum class StopReason { kOptimal, kProvenInfeasible, kSearchExhausted, kInvalidProblem };

[[nodiscard]] const char* StopReasonName(StopReason reason);

enum class PlacementGoal : uint8_t {
  /// Minimize (reuse_cost, total_peak, max_peak). Preserves compact packing for
  /// peak estimation and synthetic solver benchmarks.
  kMinimizePeak,
  /// Use spare SRAM to avoid unnecessary reuse. Try disjoint placement first,
  /// then favor least-recently-used slots and minimize cost without peak tie-breaks.
  kAntiAliasing,
};

struct SolverOptions {
  // Hard limits across all pools. Zero grants no work of that kind.
  uint64_t max_nodes = 4096;
  uint64_t max_propagations = 65536;
  PlacementGoal goal = PlacementGoal::kMinimizePeak;
};

/// Select cost-only optimality while keeping the standard search budgets.
[[nodiscard]] constexpr SolverOptions DefaultPlacementOptions() {
  SolverOptions options;
  options.goal = PlacementGoal::kAntiAliasing;
  return options;
}

struct SolverStatistics {
  // Zero if no complete multi-pool incumbent was obtained.
  uint64_t first_solution_nodes = 0;
  uint64_t first_solution_propagations = 0;
  uint64_t nodes = 0;         ///< Search nodes entered, including each nonempty pool's root.
  uint64_t propagations = 0;  ///< Selected pair constraints processed by the propagation queue.
};

struct DsaResult {
  SolveStatus status = SolveStatus::kInvalidProblem;
  StopReason stop_reason = StopReason::kInvalidProblem;
  std::optional<DsaSolution> solution;
  ObjectiveValue objective;
  SolverStatistics statistics;
  std::vector<std::string> diagnostics;
  // Roots implicated in the unsuccessful pool. Hints for the scheduler
  // only, never a capacity certificate.
  std::vector<BufferId> blocked_buffers;
};

/// Proven reason why every member of a CapacityViolation must be pairwise disjoint.
enum class CapacityWitnessKind : uint8_t {
  kSingleRoot,      ///< One root exceeds pool.capacity - reserved_bytes.
  kActiveWindow,    ///< Pairwise lifetime-interfering clique active on [window.begin, window.end).
  kHardSeparation,  ///< Clique of buffers forced pairwise separate by explicit separations.
};

/// Necessary capacity condition proved violated on a single pool:
///   sum(buffer.size for id in buffers) > available_bytes
/// where available_bytes = pool.capacity - bytes(union(pool.reserved_ranges)).
struct CapacityViolation {
  PoolId pool = 0;
  CapacityWitnessKind kind = CapacityWitnessKind::kActiveWindow;
  Interval window;
  std::vector<BufferId> buffers;
  uint64_t required_bytes = 0;
  uint64_t available_bytes = 0;
};

struct CapacityCheckResult {
  std::vector<CapacityViolation> violations;
  std::vector<std::string> diagnostics;

  [[nodiscard]] bool has_violation() const noexcept { return !violations.empty(); }
};

/**
 * @brief Minimize reuse cost within a deterministic budget. Only kMinimizePeak uses peaks as tie-breakers.
 *
 * Hard disjunctions and soft overlap thresholds partition the same search
 * tree. A NoFit result applies only to this numeric instance. Consult
 * stop_reason to distinguish exhaustion from an infeasibility proof.
 */
[[nodiscard]] DsaResult Solve(const DsaProblem& problem, SolverOptions options = {});

/**
 * @brief Validate the model independently of the placement algorithm.
 *
 * An empty result means the problem is well formed.
 */
[[nodiscard]] std::vector<std::string> ValidateProblem(const DsaProblem& problem);

/**
 * @brief Check provable per-pool capacity lower bounds before address search.
 *
 * Reports only pairwise-separated witness sets whose total bytes exceed
 * `pool.capacity - bytes(union(reserved_ranges))`. Passing this check does not
 * prove feasibility: fragmentation, reservation placement, or alignment can
 * still prevent a layout.
 */
[[nodiscard]] CapacityCheckResult CheckCapacity(const DsaProblem& problem);

/**
 * @brief Recompute every structural and capacity invariant for a solution.
 *
 * An empty result means the solution is valid.
 */
[[nodiscard]] std::vector<std::string> ValidateSolution(const DsaProblem& problem,
                                                        const DsaSolution& solution);

/**
 * @brief Recompute activated reuse cost and per-pool peaks from geometry.
 */
[[nodiscard]] ObjectiveValue EvaluateObjective(const DsaProblem& problem, const DsaSolution& solution);

/// Return the weight charged by each reuse penalty, in problem order.
[[nodiscard]] std::vector<uint64_t> EvaluateReusePenaltyContributions(const DsaProblem& problem,
                                                                      const DsaSolution& solution);

/**
 * @brief Replace selected hard separations with weighted soft penalties.
 *
 * The caller is responsible for selecting only policy-relaxable relations.
 * All other hard separations remain unchanged.
 */
[[nodiscard]] DsaProblem RelaxSeparationsToPenalties(const DsaProblem& problem,
                                                     const std::vector<Separation>& relaxable,
                                                     uint64_t weight);

/**
 * @brief Estimate peaks with relaxed capacities and no reuse prices.
 *
 * Unavailability is reported as nullopt. A peak is a ranking hint only and can
 * exceed capacity even when another bounded placement exists.
 */
[[nodiscard]] std::optional<std::map<PoolId, uint64_t>> EstimateUnboundedPoolPeaks(const DsaProblem& problem);

/**
 * @brief Count selected pairs whose placed byte ranges overlap.
 */
[[nodiscard]] size_t CountOverlappingPairs(const DsaProblem& problem, const DsaSolution& solution,
                                           const std::vector<Separation>& pairs);

}  // namespace dsa
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_DSA_DSA_REUSE_PENALTY_SOLVER_H_
