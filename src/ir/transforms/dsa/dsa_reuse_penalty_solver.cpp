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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"

namespace pypto {
namespace ir {
namespace dsa {
namespace {

// The opt-in DSA-RP solver works on one address space's buffer graph.
// Lifetime conflicts can contribute Theta(B^2) edges for B buffers. The
// constructive search sweeps boundaries rather than testing every address.

using NodePair = std::pair<size_t, size_t>;

struct SoftNeighbor {
  size_t other;
  uint64_t weight;
  const std::vector<PairedReuseWindow>* windows = nullptr;
  bool current_is_first = false;
};

struct PairWeights {
  uint64_t total = 0;
  uint64_t whole = 0;
};

struct SearchSpace {
  explicit SearchSpace(const std::vector<Buffer>& buffers) : nodes(buffers) {}
  const std::vector<Buffer>& nodes;
  std::vector<std::set<size_t>> hard_neighbors;
  std::vector<std::set<size_t>> same_base_or_disjoint_neighbors;
  std::map<NodePair, PairWeights> soft_weights;
  std::vector<std::vector<SoftNeighbor>> soft_neighbors;
};

struct WeightedBoundary {
  uint64_t position = 0;
  uint64_t weight = 0;
};

struct SoftBoundaries {
  std::vector<WeightedBoundary> starts;
  std::vector<WeightedBoundary> ends;
  std::vector<uint64_t> candidate_breakpoints;
};

[[nodiscard]] bool AddOverflows(uint64_t first, uint64_t second) noexcept {
  return first > std::numeric_limits<uint64_t>::max() - second;
}

[[nodiscard]] uint64_t SaturatingAdd(uint64_t first, uint64_t second) noexcept {
  return AddOverflows(first, second) ? std::numeric_limits<uint64_t>::max() : first + second;
}

[[nodiscard]] std::optional<uint64_t> AlignUp(uint64_t value, uint64_t alignment) noexcept {
  if (alignment <= 1) return value;
  const uint64_t remainder = value % alignment;
  if (remainder == 0) return value;
  const uint64_t delta = alignment - remainder;
  if (AddOverflows(value, delta)) return std::nullopt;
  return value + delta;
}

[[nodiscard]] bool RangesOverlap(uint64_t first_offset, uint64_t first_size, uint64_t second_offset,
                                 uint64_t second_size) noexcept {
  if (first_size == 0 || second_size == 0 || AddOverflows(first_offset, first_size) ||
      AddOverflows(second_offset, second_size)) {
    return false;
  }
  return first_offset < second_offset + second_size && second_offset < first_offset + first_size;
}

[[nodiscard]] bool ValidWindow(AddressRange window, uint64_t size) {
  return window.begin < window.end && window.end <= size;
}

/// Integer bases x for which x + moving intersects fixed_base + fixed. Compute
/// the half-open domain directly so high offsets never require signed math or
/// adding the moving window to a candidate that has not passed capacity checks.
[[nodiscard]] std::optional<AddressRange> OverlappingBases(AddressRange moving, AddressRange fixed,
                                                           uint64_t fixed_base) {
  if (moving.begin >= moving.end || fixed.begin >= fixed.end || AddOverflows(fixed_base, fixed.end)) {
    return std::nullopt;
  }
  const uint64_t fixed_begin = fixed_base + fixed.begin;
  const uint64_t fixed_end = fixed_base + fixed.end;
  if (fixed_end <= moving.begin) return std::nullopt;
  const uint64_t begin = fixed_begin >= moving.end ? fixed_begin - moving.end + 1 : 0;
  return AddressRange{begin, fixed_end - moving.begin};
}

[[nodiscard]] NodePair CanonicalPair(size_t first, size_t second) noexcept {
  return first < second ? NodePair{first, second} : NodePair{second, first};
}

[[nodiscard]] std::pair<BufferId, BufferId> CanonicalBufferPair(BufferId first, BufferId second) noexcept {
  return first < second ? std::pair{first, second} : std::pair{second, first};
}

// Use the same geometry for the solver objective and the selected-placement diagnostic.
template <typename Visitor>
void ForEachActiveReusePenalty(const DsaProblem& problem, const DsaSolution& solution, Visitor visit) {
  for (size_t index = 0; index < problem.ReusePenalties().size(); ++index) {
    const ReusePenalty& penalty = problem.ReusePenalties()[index];
    const auto* first_offset = solution.Find(penalty.first);
    const auto* second_offset = solution.Find(penalty.second);
    if (!first_offset || !second_offset) continue;
    const auto* first = problem.Find(penalty.first);
    const auto* second = problem.Find(penalty.second);
    if (AddOverflows(*first_offset, first->size) || AddOverflows(*second_offset, second->size)) continue;
    // Check the translated bytes directly, independently of the greedy
    // sweep's projection into candidate bases.
    const auto overlaps = [&](AddressRange a, AddressRange b) {
      return RangesOverlap(*first_offset + a.begin, a.end - a.begin, *second_offset + b.begin,
                           b.end - b.begin);
    };
    const bool active =
        penalty.windows.empty()
            ? overlaps({0, first->size}, {0, second->size})
            : std::any_of(penalty.windows.begin(), penalty.windows.end(),
                          [&](const auto& window) { return overlaps(window.first, window.second); });
    if (active) visit(index, penalty.weight);
  }
}

[[nodiscard]] SearchSpace BuildSearchSpace(const DsaProblem& problem) {
  SearchSpace search(problem.Buffers());
  const size_t count = search.nodes.size();
  search.hard_neighbors.resize(count);
  search.same_base_or_disjoint_neighbors.resize(count);
  search.soft_neighbors.resize(count);

  for (size_t first = 0; first < count; ++first) {
    for (size_t second = first + 1; second < count; ++second) {
      if (search.nodes[first].lifetime.Overlaps(search.nodes[second].lifetime)) {
        search.hard_neighbors[first].insert(second);
        search.hard_neighbors[second].insert(first);
      }
    }
  }

  for (const Separation& separation : problem.Separations()) {
    const size_t first = problem.IndexOf(separation.first);
    const size_t second = problem.IndexOf(separation.second);
    search.hard_neighbors[first].insert(second);
    search.hard_neighbors[second].insert(first);
  }

  for (const SameBaseOrDisjoint& relation : problem.SameBaseOrDisjointPairs()) {
    const size_t first = problem.IndexOf(relation.first);
    const size_t second = problem.IndexOf(relation.second);
    search.same_base_or_disjoint_neighbors[first].insert(second);
    search.same_base_or_disjoint_neighbors[second].insert(first);
  }

  for (const ReusePenalty& penalty : problem.ReusePenalties()) {
    const size_t first = problem.IndexOf(penalty.first);
    const size_t second = problem.IndexOf(penalty.second);
    if (penalty.weight == 0 || search.hard_neighbors[first].count(second) != 0) continue;
    const NodePair pair = CanonicalPair(first, second);
    auto& weights = search.soft_weights[pair];
    weights.total = SaturatingAdd(weights.total, penalty.weight);
    if (penalty.windows.empty()) {
      weights.whole = SaturatingAdd(weights.whole, penalty.weight);
    } else {
      search.soft_neighbors[first].push_back({second, penalty.weight, &penalty.windows, true});
      search.soft_neighbors[second].push_back({first, penalty.weight, &penalty.windows, false});
    }
  }
  for (const auto& [pair, weights] : search.soft_weights) {
    if (weights.whole == 0) continue;
    search.soft_neighbors[pair.first].push_back({pair.second, weights.whole});
    search.soft_neighbors[pair.second].push_back({pair.first, weights.whole});
  }
  return search;
}

[[nodiscard]] std::vector<size_t> SizeOrder(const SearchSpace& search) {
  std::vector<size_t> order(search.nodes.size());
  for (size_t index = 0; index < order.size(); ++index) order[index] = index;
  std::sort(order.begin(), order.end(), [&](size_t first, size_t second) {
    const Buffer& first_node = search.nodes[first];
    const Buffer& second_node = search.nodes[second];
    return std::make_tuple(std::numeric_limits<uint64_t>::max() - first_node.size, first_node.lifetime.begin,
                           first_node.id) <
           std::make_tuple(std::numeric_limits<uint64_t>::max() - second_node.size,
                           second_node.lifetime.begin, second_node.id);
  });
  return order;
}

[[nodiscard]] std::vector<std::vector<size_t>> CanonicalOrders(const SearchSpace& search,
                                                               const CanonicalGreedyOptions& options) {
  std::vector<std::vector<size_t>> orders;
  std::vector<size_t> nodes = SizeOrder(search);
  orders.push_back(nodes);

  std::sort(nodes.begin(), nodes.end(), [&](size_t first, size_t second) {
    return std::tie(search.nodes[first].lifetime.begin, search.nodes[first].id) <
           std::tie(search.nodes[second].lifetime.begin, search.nodes[second].id);
  });
  orders.push_back(nodes);

  std::vector<uint64_t> incident_weight(nodes.size(), 0);
  for (const auto& [pair, weights] : search.soft_weights) {
    incident_weight[pair.first] = SaturatingAdd(incident_weight[pair.first], weights.total);
    incident_weight[pair.second] = SaturatingAdd(incident_weight[pair.second], weights.total);
  }
  std::sort(nodes.begin(), nodes.end(), [&](size_t first, size_t second) {
    return std::make_tuple(std::numeric_limits<uint64_t>::max() - incident_weight[first],
                           std::numeric_limits<uint64_t>::max() - search.nodes[first].size,
                           search.nodes[first].id) <
           std::make_tuple(std::numeric_limits<uint64_t>::max() - incident_weight[second],
                           std::numeric_limits<uint64_t>::max() - search.nodes[second].size,
                           search.nodes[second].id);
  });
  orders.push_back(nodes);

  std::mt19937_64 random(options.seed);
  for (size_t restart = 0; restart < options.random_restarts; ++restart) {
    std::shuffle(nodes.begin(), nodes.end(), random);
    orders.push_back(nodes);
  }

  std::vector<std::vector<size_t>> unique_orders;
  std::set<std::vector<size_t>> seen;
  for (std::vector<size_t>& order : orders) {
    if (seen.insert(order).second) {
      unique_orders.push_back(std::move(order));
    }
  }
  return unique_orders;
}

[[nodiscard]] std::vector<AddressRange> MergeBlockingRanges(std::vector<AddressRange> ranges) {
  std::sort(ranges.begin(), ranges.end(), [](const AddressRange& first, const AddressRange& second) {
    return std::tie(first.begin, first.end) < std::tie(second.begin, second.end);
  });
  std::vector<AddressRange> merged;
  merged.reserve(ranges.size());
  for (const AddressRange& range : ranges) {
    if (merged.empty() || merged.back().end < range.begin) {
      merged.push_back(range);
    } else {
      merged.back().end = std::max(merged.back().end, range.end);
    }
  }
  return merged;
}

// A clique of hard conflicts needs disjoint bytes even when its lifetimes
// do not all intersect. Grow one clique, preferring large, highly connected
// buffers. Failure to find an overweight clique says nothing about feasibility.
[[nodiscard]] std::optional<std::vector<BufferId>> FindCapacityConflict(const DsaProblem& problem,
                                                                        const SearchSpace& search) {
  uint64_t remaining = problem.Capacity();
  for (const auto& range : MergeBlockingRanges(problem.ReservedRanges())) {
    remaining -= range.end - range.begin;
  }

  std::vector<size_t> order(search.nodes.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (search.nodes[a].size != search.nodes[b].size) return search.nodes[a].size > search.nodes[b].size;
    if (search.hard_neighbors[a].size() != search.hard_neighbors[b].size()) {
      return search.hard_neighbors[a].size() > search.hard_neighbors[b].size();
    }
    return search.nodes[a].id < search.nodes[b].id;
  });

  // Each selected vertex contributes once to each neighbor's count. Equality
  // means the candidate conflicts with every vertex already selected.
  std::vector<size_t> neighbors_in_clique(order.size(), 0);
  std::vector<BufferId> clique;
  for (size_t node : order) {
    if (neighbors_in_clique[node] != clique.size()) continue;
    clique.push_back(search.nodes[node].id);
    // Include the buffer that exceeds the bound, and subtract only while the
    // result stays representable even when the clique's full size would wrap.
    if (search.nodes[node].size > remaining) return clique;
    remaining -= search.nodes[node].size;
    for (size_t other : search.hard_neighbors[node]) ++neighbors_in_clique[other];
  }
  return std::nullopt;
}

// Project hard constraints into integer bases for the moving buffer. An
// in-place relation leaves a single legal base inside the overlap domain.
// Split before merging so any other constraint can still block that base.
[[nodiscard]] std::vector<AddressRange> BlockedBases(const DsaProblem& problem, const SearchSpace& search,
                                                     const std::vector<bool>& placed,
                                                     const std::vector<uint64_t>& offsets, size_t current) {
  const AddressRange moving{0, search.nodes[current].size};
  std::vector<AddressRange> blocked;
  for (const auto& reserved : problem.ReservedRanges()) {
    if (auto domain = OverlappingBases(moving, reserved, 0)) blocked.push_back(*domain);
  }
  for (size_t other : search.hard_neighbors[current]) {
    if (!placed[other]) continue;
    if (auto domain = OverlappingBases(moving, {0, search.nodes[other].size}, offsets[other])) {
      blocked.push_back(*domain);
    }
  }
  for (size_t other : search.same_base_or_disjoint_neighbors[current]) {
    if (!placed[other]) continue;
    const uint64_t base = offsets[other];
    const auto domain = OverlappingBases(moving, {0, search.nodes[other].size}, base);
    if (!domain) continue;
    if (domain->begin < base) blocked.push_back({domain->begin, base});
    if (base + 1 < domain->end) blocked.push_back({base + 1, domain->end});
  }
  return MergeBlockingRanges(std::move(blocked));
}

[[nodiscard]] SoftBoundaries BuildSoftBoundaries(const SearchSpace& search, const std::vector<bool>& placed,
                                                 const std::vector<uint64_t>& offsets, size_t current) {
  SoftBoundaries boundaries;
  boundaries.starts.reserve(search.soft_neighbors[current].size());
  boundaries.ends.reserve(search.soft_neighbors[current].size());
  const auto add_score = [&](AddressRange domain, uint64_t weight) {
    boundaries.starts.push_back({domain.begin, weight});
    boundaries.ends.push_back({domain.end, weight});
  };
  for (const auto& neighbor : search.soft_neighbors[current]) {
    const size_t other = neighbor.other;
    if (!placed[other]) continue;
    if (!neighbor.windows) {
      const auto domain =
          OverlappingBases({0, search.nodes[current].size}, {0, search.nodes[other].size}, offsets[other]);
      if (!domain) continue;
      add_score(*domain, neighbor.weight);
      // The legacy nonnegative whole-root score cannot improve on entry.
      // Preserve its original candidate set, including the aligned end.
      boundaries.candidate_breakpoints.push_back(domain->end);
      continue;
    }
    std::vector<AddressRange> domains;
    domains.reserve(neighbor.windows->size());
    for (const auto& window : *neighbor.windows) {
      const auto moving = neighbor.current_is_first ? window.first : window.second;
      const auto fixed = neighbor.current_is_first ? window.second : window.first;
      if (const auto domain = OverlappingBases(moving, fixed, offsets[other])) domains.push_back(*domain);
    }
    // Alternatives for one charged event can overlap or touch in current-base
    // space. Their union charges the weight once at a candidate.
    for (const auto& domain : MergeBlockingRanges(std::move(domains))) {
      add_score(domain, neighbor.weight);
      boundaries.candidate_breakpoints.push_back(domain.begin);
      boundaries.candidate_breakpoints.push_back(domain.end);
    }
  }
  const auto by_position = [](const WeightedBoundary& first, const WeightedBoundary& second) {
    return std::tie(first.position, first.weight) < std::tie(second.position, second.weight);
  };
  std::sort(boundaries.starts.begin(), boundaries.starts.end(), by_position);
  std::sort(boundaries.ends.begin(), boundaries.ends.end(), by_position);
  return boundaries;
}

[[nodiscard]] std::set<uint64_t> CandidateOffsets(uint64_t alignment,
                                                  const std::vector<AddressRange>& blocked,
                                                  const std::vector<uint64_t>& soft_breakpoints) {
  std::set<uint64_t> candidates{0};
  for (const auto& range : blocked) {
    if (auto offset = AlignUp(range.end, alignment)) candidates.insert(*offset);
  }
  for (uint64_t boundary : soft_breakpoints) {
    if (auto offset = AlignUp(boundary, alignment)) candidates.insert(*offset);
  }
  return candidates;
}

[[nodiscard]] bool RespectsSameBaseOrDisjoint(const SearchSpace& search, const std::vector<bool>& placed,
                                              const std::vector<uint64_t>& offsets, size_t current,
                                              uint64_t offset) {
  const Buffer& node = search.nodes[current];
  for (size_t other : search.same_base_or_disjoint_neighbors[current]) {
    if (!placed[other]) continue;
    const Buffer& other_node = search.nodes[other];
    if (!RangesOverlap(offset, node.size, offsets[other], other_node.size)) continue;
    if (offset != offsets[other]) return false;
  }
  return true;
}

[[nodiscard]] DsaSolution BuildSolution(const SearchSpace& search, const std::vector<uint64_t>& offsets) {
  DsaSolution solution;
  for (size_t index = 0; index < search.nodes.size(); ++index) {
    solution.offsets.emplace(search.nodes[index].id, offsets[index]);
  }
  return solution;
}

[[nodiscard]] std::optional<DsaSolution> PlaceFirstFit(const DsaProblem& problem, const SearchSpace& search) {
  const std::vector<size_t> order = SizeOrder(search);
  std::vector<bool> placed(search.nodes.size(), false);
  std::vector<uint64_t> offsets(search.nodes.size(), 0);

  for (size_t current : order) {
    const Buffer& node = search.nodes[current];
    uint64_t candidate = 0;
    for (const auto& range : BlockedBases(problem, search, placed, offsets, current)) {
      if (candidate < range.begin) break;
      if (candidate >= range.end) continue;
      const auto next = AlignUp(range.end, node.alignment);
      if (!next) return std::nullopt;
      candidate = *next;
    }
    if (node.size > problem.Capacity() || candidate > problem.Capacity() - node.size) return std::nullopt;
    offsets[current] = candidate;
    placed[current] = true;
  }
  return BuildSolution(search, offsets);
}

[[nodiscard]] std::optional<DsaSolution> PlaceCanonicalOrder(const DsaProblem& problem,
                                                             const SearchSpace& search,
                                                             const std::vector<size_t>& order,
                                                             uint64_t* evaluated) {
  std::vector<bool> placed(search.nodes.size(), false);
  std::vector<uint64_t> offsets(search.nodes.size(), 0);

  for (size_t current : order) {
    const Buffer& node = search.nodes[current];
    const auto blocked = BlockedBases(problem, search, placed, offsets, current);
    const auto soft = BuildSoftBoundaries(search, placed, offsets, current);
    const auto candidates = CandidateOffsets(node.alignment, blocked, soft.candidate_breakpoints);

    size_t blocked_index = 0;
    size_t start_index = 0;
    size_t end_index = 0;
    uint64_t active_weight = 0;
    std::optional<std::tuple<uint64_t, uint64_t>> best;
    for (uint64_t offset : candidates) {
      ++(*evaluated);
      if (AddOverflows(offset, node.size) || offset + node.size > problem.Capacity()) continue;

      while (blocked_index < blocked.size() && blocked[blocked_index].end <= offset) {
        ++blocked_index;
      }
      if (blocked_index < blocked.size() && blocked[blocked_index].begin <= offset) continue;

      while (start_index < soft.starts.size() || end_index < soft.ends.size()) {
        const bool end_next = end_index < soft.ends.size() &&
                              (start_index == soft.starts.size() ||
                               soft.ends[end_index].position <= soft.starts[start_index].position);
        const auto& boundary = end_next ? soft.ends[end_index] : soft.starts[start_index];
        if (boundary.position > offset) break;
        // End before start at a shared boundary. Each event's merged domains
        // are disjoint, so active weight is bounded by the construction-time sum of
        // record weights even when a group re-enters at a later offset.
        if (end_next) {
          active_weight -= boundary.weight;
          ++end_index;
        } else {
          active_weight += boundary.weight;
          ++start_index;
        }
      }
      const auto score = std::make_tuple(active_weight, offset);
      if (!best || score < *best) best = score;
    }
    if (!best) return std::nullopt;
    offsets[current] = std::get<1>(*best);
    placed[current] = true;
  }
  return BuildSolution(search, offsets);
}

enum class ExactSearchStatus : uint8_t { kFound, kNoFit, kExhausted };

[[nodiscard]] bool IsExactCandidateFeasible(const DsaProblem& problem, const SearchSpace& search,
                                            const std::vector<bool>& placed,
                                            const std::vector<uint64_t>& offsets, size_t current,
                                            uint64_t offset) {
  const Buffer& node = search.nodes[current];
  for (const AddressRange& reserved : problem.ReservedRanges()) {
    if (RangesOverlap(offset, node.size, reserved.begin, reserved.end - reserved.begin)) return false;
  }
  for (size_t other : search.hard_neighbors[current]) {
    if (placed[other] && RangesOverlap(offset, node.size, offsets[other], search.nodes[other].size)) {
      return false;
    }
  }
  return RespectsSameBaseOrDisjoint(search, placed, offsets, current, offset);
}

[[nodiscard]] uint64_t ExactDomainSize(const Buffer& node, const DsaProblem& problem) {
  if (node.size > problem.Capacity()) return 0;
  const uint64_t last = problem.Capacity() - node.size;
  return last / node.alignment + 1;
}

ExactSearchStatus SearchExact(const DsaProblem& problem, const SearchSpace& search,
                              const std::vector<size_t>& order, size_t position, uint64_t candidate_budget,
                              uint64_t* candidates_evaluated, std::vector<bool>* placed,
                              std::vector<uint64_t>* offsets) {
  if (position == order.size()) return ExactSearchStatus::kFound;

  const size_t current = order[position];
  const Buffer& node = search.nodes[current];
  if (node.size > problem.Capacity()) return ExactSearchStatus::kNoFit;
  const uint64_t last = problem.Capacity() - node.size;
  for (uint64_t offset = 0;;) {
    if (*candidates_evaluated >= candidate_budget) return ExactSearchStatus::kExhausted;
    ++(*candidates_evaluated);
    if (IsExactCandidateFeasible(problem, search, *placed, *offsets, current, offset)) {
      (*offsets)[current] = offset;
      (*placed)[current] = true;
      const ExactSearchStatus nested = SearchExact(problem, search, order, position + 1, candidate_budget,
                                                   candidates_evaluated, placed, offsets);
      if (nested != ExactSearchStatus::kNoFit) return nested;
      (*placed)[current] = false;
    }
    if (last - offset < node.alignment) break;
    offset += node.alignment;
  }
  return ExactSearchStatus::kNoFit;
}

[[nodiscard]] ExactSearchStatus ExactFeasibilityFallback(const DsaProblem& problem, const SearchSpace& search,
                                                         uint64_t candidate_budget,
                                                         uint64_t* candidates_evaluated,
                                                         DsaSolution* solution) {
  std::vector<bool> placed(search.nodes.size(), false);
  std::vector<uint64_t> offsets(search.nodes.size(), 0);

  std::vector<size_t> order(search.nodes.size());
  for (size_t index = 0; index < order.size(); ++index) order[index] = index;
  std::sort(order.begin(), order.end(), [&](size_t first, size_t second) {
    const Buffer& first_node = search.nodes[first];
    const Buffer& second_node = search.nodes[second];
    return std::make_tuple(ExactDomainSize(first_node, problem),
                           std::numeric_limits<size_t>::max() - search.hard_neighbors[first].size(),
                           std::numeric_limits<uint64_t>::max() - first_node.size, first_node.id) <
           std::make_tuple(ExactDomainSize(second_node, problem),
                           std::numeric_limits<size_t>::max() - search.hard_neighbors[second].size(),
                           std::numeric_limits<uint64_t>::max() - second_node.size, second_node.id);
  });
  const ExactSearchStatus status =
      SearchExact(problem, search, order, 0, candidate_budget, candidates_evaluated, &placed, &offsets);
  if (status != ExactSearchStatus::kFound) return status;

  *solution = BuildSolution(search, offsets);
  return ExactSearchStatus::kFound;
}

}  // namespace

std::optional<DsaProblem> DsaProblem::Create(uint64_t capacity) {
  if (capacity == 0) return std::nullopt;
  return DsaProblem(capacity);
}

bool DsaProblem::Reserve(AddressRange range) {
  if (!ValidWindow(range, capacity_)) return false;
  reserved_ranges_.push_back(range);
  return true;
}

const Buffer* DsaProblem::Find(BufferId id) const {
  const auto it = index_.find(id);
  return it == index_.end() ? nullptr : &buffers_[it->second];
}

bool DsaProblem::AddBuffer(Buffer buffer) {
  if (!buffer.size || !buffer.alignment || buffer.lifetime.begin < 0 ||
      buffer.lifetime.begin >= buffer.lifetime.end) {
    return false;
  }
  if (!index_.emplace(buffer.id, buffers_.size()).second) return false;
  buffers_.push_back(buffer);
  return true;
}

bool DsaProblem::AddSeparation(Separation pair) {
  if (pair.first == pair.second || !Find(pair.first) || !Find(pair.second)) return false;
  separations_.push_back(pair);
  return true;
}

bool DsaProblem::AddSameBaseOrDisjoint(SameBaseOrDisjoint pair) {
  if (pair.first == pair.second || !Find(pair.first) || !Find(pair.second)) return false;
  same_base_or_disjoint_.push_back(pair);
  return true;
}

bool DsaProblem::AddReusePenalty(const ReusePenalty& penalty) {
  const auto* first = Find(penalty.first);
  const auto* second = Find(penalty.second);
  if (!first || !second || first->lifetime.Overlaps(second->lifetime)) return false;
  for (const auto& window : penalty.windows) {
    if (!ValidWindow(window.first, first->size) || !ValidWindow(window.second, second->size)) return false;
  }
  // The boundary sweep adds and subtracts active weights. Saturating its
  // running total would lose information when an overlap ends.
  if (AddOverflows(total_weight_, penalty.weight)) return false;
  // Moving the window vector would preserve mutable references held by the caller.
  reuse_penalties_.push_back(penalty);
  total_weight_ += reuse_penalties_.back().weight;
  return true;
}

std::vector<std::string> ValidateSolution(const DsaProblem& problem, const DsaSolution& solution) {
  std::vector<std::string> errors;

  for (const auto& [id, offset] : solution.offsets) {
    static_cast<void>(offset);
    if (!problem.Find(id)) {
      errors.push_back("solution contains unknown buffer " + std::to_string(id));
    }
  }

  for (const Buffer& buffer : problem.Buffers()) {
    const uint64_t* offset = solution.Find(buffer.id);
    if (offset == nullptr) {
      errors.push_back("buffer " + std::to_string(buffer.id) + " has no offset");
      continue;
    }
    if (*offset % buffer.alignment != 0) {
      errors.push_back("buffer " + std::to_string(buffer.id) + " violates alignment");
    }
    if (AddOverflows(*offset, buffer.size)) {
      errors.push_back("buffer " + std::to_string(buffer.id) + " address range overflows uint64");
      continue;
    }
    if (*offset + buffer.size > problem.Capacity()) {
      errors.push_back("buffer " + std::to_string(buffer.id) + " exceeds capacity");
    }
    for (const AddressRange& reserved : problem.ReservedRanges()) {
      if (RangesOverlap(*offset, buffer.size, reserved.begin, reserved.end - reserved.begin)) {
        errors.push_back("buffer " + std::to_string(buffer.id) + " overlaps a reserved range");
      }
    }
  }

  std::set<std::pair<BufferId, BufferId>> separations;
  for (const Separation& separation : problem.Separations()) {
    separations.insert(CanonicalBufferPair(separation.first, separation.second));
  }
  std::set<std::pair<BufferId, BufferId>> same_base_or_disjoint;
  for (const SameBaseOrDisjoint& relation : problem.SameBaseOrDisjointPairs()) {
    same_base_or_disjoint.insert(CanonicalBufferPair(relation.first, relation.second));
  }
  for (size_t first = 0; first < problem.Buffers().size(); ++first) {
    for (size_t second = first + 1; second < problem.Buffers().size(); ++second) {
      const Buffer& first_buffer = problem.Buffers()[first];
      const Buffer& second_buffer = problem.Buffers()[second];
      const bool conflict = first_buffer.lifetime.Overlaps(second_buffer.lifetime) ||
                            separations.count(CanonicalBufferPair(first_buffer.id, second_buffer.id)) != 0;
      if (!conflict) continue;
      const uint64_t* first_offset = solution.Find(first_buffer.id);
      const uint64_t* second_offset = solution.Find(second_buffer.id);
      if (first_offset != nullptr && second_offset != nullptr &&
          RangesOverlap(*first_offset, first_buffer.size, *second_offset, second_buffer.size)) {
        errors.push_back("hard-conflicting buffers " + std::to_string(first_buffer.id) + "," +
                         std::to_string(second_buffer.id) + " overlap in address");
      }
    }
  }
  for (const auto& pair : same_base_or_disjoint) {
    const Buffer* first = problem.Find(pair.first);
    const Buffer* second = problem.Find(pair.second);
    const uint64_t* first_offset = solution.Find(pair.first);
    const uint64_t* second_offset = solution.Find(pair.second);
    if (first_offset == nullptr || second_offset == nullptr ||
        !RangesOverlap(*first_offset, first->size, *second_offset, second->size)) {
      continue;
    }
    if (*first_offset != *second_offset) {
      errors.push_back("same-base-or-disjoint buffers " + std::to_string(pair.first) + "," +
                       std::to_string(pair.second) + " overlap at different base addresses");
    }
  }
  return errors;
}

uint64_t PeakUsage(const DsaProblem& problem, const DsaSolution& solution) {
  uint64_t peak = 0;
  for (const AddressRange& reserved : problem.ReservedRanges()) {
    peak = std::max(peak, reserved.end);
  }
  for (const Buffer& buffer : problem.Buffers()) {
    const uint64_t* offset = solution.Find(buffer.id);
    if (offset == nullptr || AddOverflows(*offset, buffer.size)) continue;
    peak = std::max(peak, *offset + buffer.size);
  }

  return peak;
}

uint64_t EvaluateReuseCost(const DsaProblem& problem, const DsaSolution& solution) {
  uint64_t cost = 0;
  ForEachActiveReusePenalty(problem, solution, [&](size_t, uint64_t weight) { cost += weight; });
  return cost;
}

std::vector<uint64_t> EvaluateReusePenaltyContributions(const DsaProblem& problem,
                                                        const DsaSolution& solution) {
  std::vector<uint64_t> contributions(problem.ReusePenalties().size());
  ForEachActiveReusePenalty(problem, solution,
                            [&](size_t index, uint64_t weight) { contributions[index] = weight; });
  return contributions;
}

std::optional<DsaProblem> DsaProblem::RelaxSeparationsToPenalties(const std::vector<Separation>& relaxable,
                                                                  uint64_t weight) const {
  std::set<std::pair<BufferId, BufferId>> selected;
  for (const auto& pair : relaxable) selected.insert(CanonicalBufferPair(pair.first, pair.second));

  DsaProblem relaxed = *this;
  relaxed.separations_.clear();
  std::set<std::pair<BufferId, BufferId>> removed;
  for (const auto& separation : separations_) {
    const auto pair = CanonicalBufferPair(separation.first, separation.second);
    if (selected.count(pair)) {
      removed.insert(pair);
    } else {
      relaxed.separations_.push_back(separation);
    }
  }
  if (removed.size() != selected.size()) return std::nullopt;

  // Preserve directed byte windows. Only whole-buffer records can be
  // combined with a newly relaxed separation.
  std::map<std::pair<BufferId, BufferId>, size_t> whole;
  for (size_t i = 0; i < relaxed.reuse_penalties_.size(); ++i) {
    const auto& edge = relaxed.reuse_penalties_[i];
    if (edge.windows.empty()) whole.emplace(CanonicalBufferPair(edge.first, edge.second), i);
  }
  for (const auto& pair : removed) {
    if (Find(pair.first)->lifetime.Overlaps(Find(pair.second)->lifetime)) continue;
    auto it = whole.find(pair);
    if (it == whole.end()) {
      if (!relaxed.AddReusePenalty({pair.first, pair.second, weight})) return std::nullopt;
    } else {
      if (AddOverflows(relaxed.total_weight_, weight)) return std::nullopt;
      relaxed.reuse_penalties_[it->second].weight += weight;
      relaxed.total_weight_ += weight;
    }
  }
  return relaxed;
}

size_t CountOverlappingPairs(const DsaProblem& problem, const DsaSolution& solution,
                             const std::vector<Separation>& pairs) {
  size_t count = 0;
  for (const Separation& pair : pairs) {
    const auto first = problem.Find(pair.first);
    const auto second = problem.Find(pair.second);
    const uint64_t* first_offset = solution.Find(pair.first);
    const uint64_t* second_offset = solution.Find(pair.second);
    if (!first || !second || first_offset == nullptr || second_offset == nullptr) {
      continue;
    }
    if (RangesOverlap(*first_offset, first->size, *second_offset, second->size)) {
      ++count;
    }
  }
  return count;
}

CanonicalGreedySolver::CanonicalGreedySolver(CanonicalGreedyOptions options) : options_(options) {}

DsaResult CanonicalGreedySolver::SolveHeuristics(const DsaProblem& problem) const {
  return SolveImpl(problem, /*allow_recovery=*/false);
}

DsaResult CanonicalGreedySolver::Solve(const DsaProblem& problem) const {
  return SolveImpl(problem, /*allow_recovery=*/true);
}

DsaResult CanonicalGreedySolver::SolveImpl(const DsaProblem& problem, bool allow_recovery) const {
  DsaResult result;
  SearchSpace search = BuildSearchSpace(problem);
  result.capacity_conflict = FindCapacityConflict(problem, search);
  if (result.capacity_conflict) {
    result.status = SolveStatus::kNoFit;
    result.diagnostics.emplace_back("mutually disjoint buffers require more than the unreserved capacity");
    return result;
  }

  // All heuristic attempts, including geometry retries, compete under the
  // original reuse penalties. The first placement wins ties.
  const auto consider =
      [&](std::optional<DsaSolution> placement, bool first_fit) {
        if (!placement) return;
        const auto errors = ValidateSolution(problem, *placement);
        INTERNAL_CHECK(errors.empty())
            << "Internal error: DSA-RP heuristic placement failed independent validation: " << errors.front();
        if (first_fit) result.statistics.first_fit_seed_feasible = true;
        const auto cost = EvaluateReuseCost(problem, *placement);
        if (!result.solution || cost < result.reuse_cost) {
          result.status = SolveStatus::kFeasible;
          result.solution = std::move(placement);
          result.reuse_cost = cost;
          result.statistics.selected_first_fit_seed = first_fit;
        }
      };

  consider(PlaceFirstFit(problem, search), /*first_fit=*/true);
  auto orders = CanonicalOrders(search, options_);
  const auto run_orders = [&] {
    for (const auto& order : orders) {
      ++result.statistics.orders_evaluated;
      auto placement =
          PlaceCanonicalOrder(problem, search, order, &result.statistics.candidate_offsets_evaluated);
      consider(std::move(placement), /*first_fit=*/false);
    }
  };
  run_orders();
  if (result.solution || !allow_recovery) return result;

  if (!search.soft_weights.empty()) {
    // Soft weights influence both the chosen offsets and the seeded order
    // of buffers. Preserve the existing retry orders and also try every
    // order that a solve without penalties would have used.
    search.soft_weights.clear();
    for (auto& neighbors : search.soft_neighbors) neighbors.clear();
    std::set<std::vector<size_t>> seen(orders.begin(), orders.end());
    for (auto& order : CanonicalOrders(search, options_)) {
      if (seen.insert(order).second) orders.push_back(std::move(order));
    }
    run_orders();
    if (result.solution) {
      result.diagnostics.emplace_back(
          "canonical greedy fell back to a penalty-free order to stay within capacity");
      return result;
    }
  }

  result.statistics.exact_fallback_used = true;
  DsaSolution exact_solution;
  const ExactSearchStatus exact_status =
      ExactFeasibilityFallback(problem, search, options_.exact_search_candidate_budget,
                               &result.statistics.exact_candidates_evaluated, &exact_solution);
  result.statistics.exact_search_complete = exact_status != ExactSearchStatus::kExhausted;
  if (exact_status == ExactSearchStatus::kFound) {
    const auto errors = ValidateSolution(problem, exact_solution);
    INTERNAL_CHECK(errors.empty()) << "Internal error: DSA-RP exact fallback failed independent validation: "
                                   << errors.front();
    result.status = SolveStatus::kFeasible;
    result.solution = std::move(exact_solution);
    result.reuse_cost = EvaluateReuseCost(problem, *result.solution);
  } else if (exact_status == ExactSearchStatus::kNoFit) {
    result.status = SolveStatus::kNoFit;
    result.diagnostics.emplace_back("exact fallback proved that no capacity-fitting placement exists");
  } else {
    result.status = SolveStatus::kSearchExhausted;
    result.diagnostics.emplace_back("exact fallback reached its candidate budget before resolving fit");
  }
  return result;
}

}  // namespace dsa
}  // namespace ir
}  // namespace pypto
