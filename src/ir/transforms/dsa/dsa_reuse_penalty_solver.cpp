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
#include <unordered_map>
#include <utility>
#include <vector>

namespace pypto {
namespace ir {
namespace dsa {
namespace {

// The opt-in DSA-RP solver works on one function's explicit buffer graph.
// Lifetime conflicts can contribute Theta(B^2) edges for B buffers. The
// constructive search sweeps boundaries rather than testing every address.

using NodePair = std::pair<size_t, size_t>;

struct SearchNode {
  BufferId id = 0;
  uint64_t size = 0;
  uint64_t alignment = 1;
  PoolId pool = 0;
  Interval lifetime;
};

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
  std::vector<SearchNode> nodes;
  std::unordered_map<BufferId, size_t> node_by_buffer;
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

[[nodiscard]] std::unordered_map<PoolId, const Pool*> PoolsById(const DsaProblem& problem) {
  std::unordered_map<PoolId, const Pool*> result;
  result.reserve(problem.pools.size());
  for (const Pool& pool : problem.pools) result.emplace(pool.id, &pool);
  return result;
}

[[nodiscard]] std::unordered_map<BufferId, const Buffer*> BuffersById(const DsaProblem& problem) {
  std::unordered_map<BufferId, const Buffer*> result;
  result.reserve(problem.buffers.size());
  for (const Buffer& buffer : problem.buffers) result.emplace(buffer.id, &buffer);
  return result;
}

// Use the same geometry for the solver objective and the selected-placement diagnostic.
template <typename Visitor>
void ForEachActiveReusePenalty(const DsaProblem& problem, const DsaSolution& solution, Visitor visit) {
  const auto buffers = BuffersById(problem);
  for (size_t index = 0; index < problem.reuse_penalties.size(); ++index) {
    const ReusePenalty& penalty = problem.reuse_penalties[index];
    const auto first_buffer = buffers.find(penalty.first);
    const auto second_buffer = buffers.find(penalty.second);
    const uint64_t* first_offset = solution.Find(penalty.first);
    const uint64_t* second_offset = solution.Find(penalty.second);
    if (first_buffer == buffers.end() || second_buffer == buffers.end() || first_offset == nullptr ||
        second_offset == nullptr) {
      continue;
    }
    const Buffer* first = first_buffer->second;
    const Buffer* second = second_buffer->second;
    if (first->pool != second->pool || first->lifetime.Overlaps(second->lifetime)) continue;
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
            : std::any_of(penalty.windows.begin(), penalty.windows.end(), [&](const auto& window) {
                return ValidWindow(window.first, first->size) && ValidWindow(window.second, second->size) &&
                       overlaps(window.first, window.second);
              });
    if (active) visit(index, penalty.weight);
  }
}

[[nodiscard]] SearchSpace BuildSearchSpace(const DsaProblem& problem) {
  SearchSpace search;
  search.nodes.reserve(problem.buffers.size());
  search.node_by_buffer.reserve(problem.buffers.size());

  for (const Buffer& buffer : problem.buffers) {
    const size_t index = search.nodes.size();
    search.nodes.push_back({buffer.id, buffer.size, buffer.alignment, buffer.pool, buffer.lifetime});
    search.node_by_buffer.emplace(buffer.id, index);
  }

  const size_t count = search.nodes.size();
  search.hard_neighbors.resize(count);
  search.same_base_or_disjoint_neighbors.resize(count);
  search.soft_neighbors.resize(count);

  for (size_t first = 0; first < count; ++first) {
    for (size_t second = first + 1; second < count; ++second) {
      if (search.nodes[first].pool == search.nodes[second].pool &&
          search.nodes[first].lifetime.Overlaps(search.nodes[second].lifetime)) {
        search.hard_neighbors[first].insert(second);
        search.hard_neighbors[second].insert(first);
      }
    }
  }

  for (const Separation& separation : problem.separations) {
    const size_t first = search.node_by_buffer.at(separation.first);
    const size_t second = search.node_by_buffer.at(separation.second);
    search.hard_neighbors[first].insert(second);
    search.hard_neighbors[second].insert(first);
  }

  for (const SameBaseOrDisjoint& relation : problem.same_base_or_disjoint) {
    const size_t first = search.node_by_buffer.at(relation.first);
    const size_t second = search.node_by_buffer.at(relation.second);
    search.same_base_or_disjoint_neighbors[first].insert(second);
    search.same_base_or_disjoint_neighbors[second].insert(first);
  }

  for (const ReusePenalty& penalty : problem.reuse_penalties) {
    const size_t first = search.node_by_buffer.at(penalty.first);
    const size_t second = search.node_by_buffer.at(penalty.second);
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
    const SearchNode& first_node = search.nodes[first];
    const SearchNode& second_node = search.nodes[second];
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

// Project hard constraints into integer bases for the moving buffer. An
// in-place relation leaves a single legal base inside the overlap domain.
// Split before merging so any other constraint can still block that base.
[[nodiscard]] std::vector<AddressRange> BlockedBases(const Pool& pool, const SearchSpace& search,
                                                     const std::vector<bool>& placed,
                                                     const std::vector<uint64_t>& offsets, size_t current) {
  const AddressRange moving{0, search.nodes[current].size};
  std::vector<AddressRange> blocked;
  for (const auto& reserved : pool.reserved_ranges) {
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
  const SearchNode& node = search.nodes[current];
  for (size_t other : search.same_base_or_disjoint_neighbors[current]) {
    if (!placed[other] || search.nodes[other].pool != node.pool) continue;
    const SearchNode& other_node = search.nodes[other];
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

[[nodiscard]] bool IsBetterObjective(const ObjectiveValue& candidate,
                                     const ObjectiveValue& incumbent) noexcept {
  return std::tie(candidate.reuse_cost, candidate.total_peak, candidate.max_peak) <
         std::tie(incumbent.reuse_cost, incumbent.total_peak, incumbent.max_peak);
}

[[nodiscard]] std::optional<DsaSolution> FirstFitIncumbent(const DsaProblem& problem,
                                                           const SearchSpace& search) {
  const std::vector<size_t> order = SizeOrder(search);
  std::vector<bool> placed(search.nodes.size(), false);
  std::vector<uint64_t> offsets(search.nodes.size(), 0);
  const auto pools = PoolsById(problem);

  for (size_t current : order) {
    const SearchNode& node = search.nodes[current];
    const Pool* pool = pools.at(node.pool);
    uint64_t candidate = 0;
    for (const auto& range : BlockedBases(*pool, search, placed, offsets, current)) {
      if (candidate < range.begin) break;
      if (candidate >= range.end) continue;
      const auto next = AlignUp(range.end, node.alignment);
      if (!next) return std::nullopt;
      candidate = *next;
    }
    if (node.size > pool->capacity || candidate > pool->capacity - node.size) return std::nullopt;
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
  const auto pools = PoolsById(problem);

  for (size_t current : order) {
    const SearchNode& node = search.nodes[current];
    const Pool* pool = pools.at(node.pool);
    const auto blocked = BlockedBases(*pool, search, placed, offsets, current);
    const auto soft = BuildSoftBoundaries(search, placed, offsets, current);
    const auto candidates = CandidateOffsets(node.alignment, blocked, soft.candidate_breakpoints);

    size_t blocked_index = 0;
    size_t start_index = 0;
    size_t end_index = 0;
    uint64_t active_weight = 0;
    std::optional<std::tuple<uint64_t, uint64_t>> best;
    for (uint64_t offset : candidates) {
      ++(*evaluated);
      if (AddOverflows(offset, node.size) || offset + node.size > pool->capacity) continue;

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
        // are disjoint, so active weight is bounded by the validated sum of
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
  const SearchNode& node = search.nodes[current];
  for (const Pool& pool : problem.pools) {
    if (pool.id != node.pool) continue;
    for (const AddressRange& reserved : pool.reserved_ranges) {
      if (RangesOverlap(offset, node.size, reserved.begin, reserved.end - reserved.begin)) return false;
    }
    break;
  }
  for (size_t other : search.hard_neighbors[current]) {
    if (placed[other] && search.nodes[other].pool == node.pool &&
        RangesOverlap(offset, node.size, offsets[other], search.nodes[other].size)) {
      return false;
    }
  }
  return RespectsSameBaseOrDisjoint(search, placed, offsets, current, offset);
}

[[nodiscard]] uint64_t ExactDomainSize(const SearchNode& node, const Pool& pool) {
  if (node.size > pool.capacity) return 0;
  const uint64_t last = pool.capacity - node.size;
  return last / node.alignment + 1;
}

ExactSearchStatus SearchExactPool(const DsaProblem& problem, const SearchSpace& search,
                                  const std::unordered_map<PoolId, const Pool*>& pools,
                                  const std::vector<size_t>& order, size_t position,
                                  uint64_t candidate_budget, uint64_t* candidates_evaluated,
                                  std::vector<bool>* placed, std::vector<uint64_t>* offsets) {
  if (position == order.size()) return ExactSearchStatus::kFound;

  const size_t current = order[position];
  const SearchNode& node = search.nodes[current];
  const Pool* pool = pools.at(node.pool);
  if (node.size > pool->capacity) return ExactSearchStatus::kNoFit;
  const uint64_t last = pool->capacity - node.size;
  for (uint64_t offset = 0;;) {
    if (*candidates_evaluated >= candidate_budget) return ExactSearchStatus::kExhausted;
    ++(*candidates_evaluated);
    if (IsExactCandidateFeasible(problem, search, *placed, *offsets, current, offset)) {
      (*offsets)[current] = offset;
      (*placed)[current] = true;
      const ExactSearchStatus nested =
          SearchExactPool(problem, search, pools, order, position + 1, candidate_budget, candidates_evaluated,
                          placed, offsets);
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
  const auto pools = PoolsById(problem);
  std::vector<bool> placed(search.nodes.size(), false);
  std::vector<uint64_t> offsets(search.nodes.size(), 0);

  std::map<PoolId, std::vector<size_t>> nodes_by_pool;
  for (size_t index = 0; index < search.nodes.size(); ++index) {
    nodes_by_pool[search.nodes[index].pool].push_back(index);
  }
  for (auto& [pool_id, order] : nodes_by_pool) {
    const Pool* pool = pools.at(pool_id);
    std::sort(order.begin(), order.end(), [&](size_t first, size_t second) {
      const SearchNode& first_node = search.nodes[first];
      const SearchNode& second_node = search.nodes[second];
      return std::make_tuple(ExactDomainSize(first_node, *pool),
                             std::numeric_limits<size_t>::max() - search.hard_neighbors[first].size(),
                             std::numeric_limits<uint64_t>::max() - first_node.size, first_node.id) <
             std::make_tuple(ExactDomainSize(second_node, *pool),
                             std::numeric_limits<size_t>::max() - search.hard_neighbors[second].size(),
                             std::numeric_limits<uint64_t>::max() - second_node.size, second_node.id);
    });
    const ExactSearchStatus status = SearchExactPool(problem, search, pools, order, 0, candidate_budget,
                                                     candidates_evaluated, &placed, &offsets);
    if (status != ExactSearchStatus::kFound) return status;
  }

  *solution = BuildSolution(search, offsets);
  return ExactSearchStatus::kFound;
}

}  // namespace

std::vector<std::string> ValidateProblem(const DsaProblem& problem) {
  std::vector<std::string> errors;
  std::unordered_map<PoolId, const Pool*> pools;
  pools.reserve(problem.pools.size());
  for (const Pool& pool : problem.pools) {
    if (!pools.emplace(pool.id, &pool).second) {
      errors.push_back("duplicate pool id " + std::to_string(pool.id));
    }
    if (pool.capacity == 0) {
      errors.push_back("pool " + std::to_string(pool.id) + " must have a positive fixed capacity");
    }
    for (const AddressRange& reserved : pool.reserved_ranges) {
      if (reserved.begin >= reserved.end) {
        errors.push_back("pool " + std::to_string(pool.id) + " has an empty or reversed reserved range");
      } else if (reserved.end > pool.capacity) {
        errors.push_back("pool " + std::to_string(pool.id) + " has a reserved range beyond capacity");
      }
    }
  }

  std::unordered_map<BufferId, const Buffer*> buffers;
  buffers.reserve(problem.buffers.size());
  for (const Buffer& buffer : problem.buffers) {
    if (!buffers.emplace(buffer.id, &buffer).second) {
      errors.push_back("duplicate buffer id " + std::to_string(buffer.id));
    }
    if (buffer.size == 0) {
      errors.push_back("buffer " + std::to_string(buffer.id) + " has zero size");
    }
    if (buffer.alignment == 0) {
      errors.push_back("buffer " + std::to_string(buffer.id) + " has zero alignment");
    }
    if (buffer.lifetime.begin < 0 || buffer.lifetime.begin >= buffer.lifetime.end) {
      errors.push_back("buffer " + std::to_string(buffer.id) + " has an invalid half-open lifetime");
    }
    if (pools.count(buffer.pool) == 0) {
      errors.push_back("buffer " + std::to_string(buffer.id) + " references unknown pool " +
                       std::to_string(buffer.pool));
    }
  }

  const auto validate_pair = [&](BufferId first, BufferId second, const std::string& kind) {
    const auto first_buffer = buffers.find(first);
    const auto second_buffer = buffers.find(second);
    if (first == second) {
      errors.push_back(kind + " has identical endpoints " + std::to_string(first));
    }
    if (first_buffer == buffers.end() || second_buffer == buffers.end()) {
      errors.push_back(kind + " references an unknown buffer");
    } else if (first_buffer->second->pool != second_buffer->second->pool) {
      errors.push_back(kind + " spans different fixed pools");
    }
  };
  for (const Separation& separation : problem.separations) {
    validate_pair(separation.first, separation.second, "separation");
  }
  for (const SameBaseOrDisjoint& relation : problem.same_base_or_disjoint) {
    validate_pair(relation.first, relation.second, "same-base-or-disjoint relation");
  }
  uint64_t total_penalty_weight = 0;
  for (const ReusePenalty& penalty : problem.reuse_penalties) {
    validate_pair(penalty.first, penalty.second, "reuse penalty");
    const auto first = buffers.find(penalty.first);
    const auto second = buffers.find(penalty.second);
    if (first != buffers.end() && second != buffers.end() && first->second->pool == second->second->pool &&
        first->second->lifetime.Overlaps(second->second->lifetime)) {
      errors.emplace_back("reuse penalty endpoints must have lifetime-compatible buffers");
    }
    if (first != buffers.end() && second != buffers.end()) {
      for (const auto& window : penalty.windows) {
        if (!ValidWindow(window.first, first->second->size) ||
            !ValidWindow(window.second, second->second->size)) {
          errors.emplace_back("reuse penalty window is empty or outside its allocation");
        }
      }
    }
    if (AddOverflows(total_penalty_weight, penalty.weight)) {
      errors.emplace_back("total reuse-penalty weight exceeds uint64");
    } else {
      total_penalty_weight += penalty.weight;
    }
  }
  return errors;
}

std::vector<std::string> ValidateSolution(const DsaProblem& problem, const DsaSolution& solution) {
  std::vector<std::string> errors = ValidateProblem(problem);
  if (!errors.empty()) return errors;

  const auto pools = PoolsById(problem);
  const auto buffers = BuffersById(problem);
  for (const auto& [id, offset] : solution.offsets) {
    static_cast<void>(offset);
    if (buffers.count(id) == 0) {
      errors.push_back("solution contains unknown buffer " + std::to_string(id));
    }
  }

  for (const Buffer& buffer : problem.buffers) {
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
    const Pool* pool = pools.at(buffer.pool);
    if (*offset + buffer.size > pool->capacity) {
      errors.push_back("buffer " + std::to_string(buffer.id) + " exceeds pool capacity");
    }
    for (const AddressRange& reserved : pool->reserved_ranges) {
      if (RangesOverlap(*offset, buffer.size, reserved.begin, reserved.end - reserved.begin)) {
        errors.push_back("buffer " + std::to_string(buffer.id) + " overlaps a reserved range");
      }
    }
  }

  std::set<std::pair<BufferId, BufferId>> separations;
  for (const Separation& separation : problem.separations) {
    separations.insert(CanonicalBufferPair(separation.first, separation.second));
  }
  std::set<std::pair<BufferId, BufferId>> same_base_or_disjoint;
  for (const SameBaseOrDisjoint& relation : problem.same_base_or_disjoint) {
    same_base_or_disjoint.insert(CanonicalBufferPair(relation.first, relation.second));
  }
  for (size_t first = 0; first < problem.buffers.size(); ++first) {
    for (size_t second = first + 1; second < problem.buffers.size(); ++second) {
      const Buffer& first_buffer = problem.buffers[first];
      const Buffer& second_buffer = problem.buffers[second];
      if (first_buffer.pool != second_buffer.pool) continue;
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
    const Buffer* first = buffers.at(pair.first);
    const Buffer* second = buffers.at(pair.second);
    const uint64_t* first_offset = solution.Find(pair.first);
    const uint64_t* second_offset = solution.Find(pair.second);
    if (first_offset == nullptr || second_offset == nullptr || first->pool != second->pool ||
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

ObjectiveValue EvaluateObjective(const DsaProblem& problem, const DsaSolution& solution) {
  ObjectiveValue objective;
  for (const Pool& pool : problem.pools) {
    uint64_t& peak = objective.peak_by_pool[pool.id];
    for (const AddressRange& reserved : pool.reserved_ranges) {
      peak = std::max(peak, reserved.end);
    }
  }
  for (const Buffer& buffer : problem.buffers) {
    const uint64_t* offset = solution.Find(buffer.id);
    if (offset == nullptr || AddOverflows(*offset, buffer.size)) continue;
    uint64_t& peak = objective.peak_by_pool[buffer.pool];
    peak = std::max(peak, *offset + buffer.size);
  }
  for (const auto& [pool, peak] : objective.peak_by_pool) {
    static_cast<void>(pool);
    objective.total_peak = SaturatingAdd(objective.total_peak, peak);
    objective.max_peak = std::max(objective.max_peak, peak);
  }

  ForEachActiveReusePenalty(problem, solution, [&](size_t, uint64_t weight) {
    objective.reuse_cost = SaturatingAdd(objective.reuse_cost, weight);
  });
  return objective;
}

std::vector<uint64_t> EvaluateReusePenaltyContributions(const DsaProblem& problem,
                                                        const DsaSolution& solution) {
  std::vector<uint64_t> contributions(problem.reuse_penalties.size());
  ForEachActiveReusePenalty(problem, solution,
                            [&](size_t index, uint64_t weight) { contributions[index] = weight; });
  return contributions;
}

DsaProblem RelaxSeparationsToPenalties(const DsaProblem& problem, const std::vector<Separation>& relaxable,
                                       uint64_t weight) {
  DsaProblem relaxed = problem;
  const auto buffers = BuffersById(problem);
  std::set<std::pair<BufferId, BufferId>> selected;
  for (const Separation& separation : relaxable) {
    selected.insert(CanonicalBufferPair(separation.first, separation.second));
  }
  relaxed.separations.erase(
      std::remove_if(relaxed.separations.begin(), relaxed.separations.end(),
                     [&selected](const Separation& separation) {
                       return selected.count(CanonicalBufferPair(separation.first, separation.second)) != 0;
                     }),
      relaxed.separations.end());

  std::map<std::pair<BufferId, BufferId>, uint64_t> weights;
  std::vector<ReusePenalty> windows;
  for (ReusePenalty& penalty : relaxed.reuse_penalties) {
    if (penalty.windows.empty()) {
      const auto pair = CanonicalBufferPair(penalty.first, penalty.second);
      weights[pair] = SaturatingAdd(weights[pair], penalty.weight);
    } else {
      windows.push_back(std::move(penalty));
    }
  }
  for (const auto& pair : selected) {
    const auto first = buffers.find(pair.first);
    const auto second = buffers.find(pair.second);
    // Lifetime-conflicting buffers remain hard through ordinary DSA
    // interference even after a redundant typed separation is removed. They
    // cannot activate a legal-reuse penalty.
    if (first == buffers.end() || second == buffers.end() ||
        first->second->lifetime.Overlaps(second->second->lifetime)) {
      continue;
    }
    weights[pair] = SaturatingAdd(weights[pair], weight);
  }
  relaxed.reuse_penalties.clear();
  for (const auto& [pair, combined_weight] : weights) {
    if (combined_weight != 0) {
      relaxed.reuse_penalties.push_back({pair.first, pair.second, combined_weight});
    }
  }
  for (auto& penalty : windows) relaxed.reuse_penalties.push_back(std::move(penalty));
  return relaxed;
}

size_t CountOverlappingPairs(const DsaProblem& problem, const DsaSolution& solution,
                             const std::vector<Separation>& pairs) {
  const auto buffers = BuffersById(problem);
  size_t count = 0;
  for (const Separation& pair : pairs) {
    const auto first = buffers.find(pair.first);
    const auto second = buffers.find(pair.second);
    const uint64_t* first_offset = solution.Find(pair.first);
    const uint64_t* second_offset = solution.Find(pair.second);
    if (first == buffers.end() || second == buffers.end() || first_offset == nullptr ||
        second_offset == nullptr || first->second->pool != second->second->pool) {
      continue;
    }
    if (RangesOverlap(*first_offset, first->second->size, *second_offset, second->second->size)) {
      ++count;
    }
  }
  return count;
}

CanonicalGreedySolver::CanonicalGreedySolver(CanonicalGreedyOptions options) : options_(options) {}

DsaResult CanonicalGreedySolver::Solve(const DsaProblem& problem) const {
  DsaResult result;
  result.diagnostics = ValidateProblem(problem);
  if (!result.diagnostics.empty()) {
    result.status = SolveStatus::kInvalidProblem;
    return result;
  }

  SearchSpace search = BuildSearchSpace(problem);
  const std::optional<DsaSolution> first_fit = FirstFitIncumbent(problem, search);
  if (first_fit) {
    const std::vector<std::string> errors = ValidateSolution(problem, *first_fit);
    if (!errors.empty()) {
      result.status = SolveStatus::kInvalidProblem;
      result.diagnostics.emplace_back("internal first-fit incumbent failed independent validation");
      result.diagnostics.insert(result.diagnostics.end(), errors.begin(), errors.end());
      return result;
    }
    result.status = SolveStatus::kFeasible;
    result.solution = *first_fit;
    result.objective = EvaluateObjective(problem, *first_fit);
    result.statistics.first_fit_seed_feasible = true;
    result.statistics.selected_first_fit_seed = true;
  }

  auto orders = CanonicalOrders(search, options_);
  for (bool geometry_pass : {false, true}) {
    if (geometry_pass) {
      if (result.solution || search.soft_weights.empty()) break;
      // Soft weights influence both the chosen offsets and the seeded order
      // of buffers. Preserve the existing retry orders and also try every
      // order that a solve without penalties would have used.
      search.soft_weights.clear();
      for (auto& neighbors : search.soft_neighbors) neighbors.clear();
      std::set<std::vector<size_t>> seen(orders.begin(), orders.end());
      for (auto& order : CanonicalOrders(search, options_)) {
        if (seen.insert(order).second) orders.push_back(std::move(order));
      }
    }
    for (size_t order_index = 0; order_index < orders.size(); ++order_index) {
      ++result.statistics.orders_evaluated;
      const std::optional<DsaSolution> placement = PlaceCanonicalOrder(
          problem, search, orders[order_index], &result.statistics.candidate_offsets_evaluated);
      if (!placement) continue;

      const std::vector<std::string> errors = ValidateSolution(problem, *placement);
      if (!errors.empty()) {
        result.status = SolveStatus::kInvalidProblem;
        result.solution.reset();
        result.diagnostics.emplace_back(
            "canonical greedy produced a placement that failed independent validation");
        result.diagnostics.insert(result.diagnostics.end(), errors.begin(), errors.end());
        return result;
      }
      const ObjectiveValue objective = EvaluateObjective(problem, *placement);
      const bool replace = !result.solution || IsBetterObjective(objective, result.objective);
      if (replace) {
        result.status = SolveStatus::kFeasible;
        result.solution = *placement;
        result.objective = objective;
        result.statistics.selected_order = order_index;
        result.statistics.selected_first_fit_seed = false;
        if (geometry_pass) {
          result.diagnostics.emplace_back(
              "canonical greedy fell back to a penalty-free order to stay within capacity");
        }
      }
      if (geometry_pass && result.solution) break;
    }
  }

  if (!result.solution) {
    result.statistics.exact_fallback_used = true;
    DsaSolution exact_solution;
    const ExactSearchStatus exact_status =
        ExactFeasibilityFallback(problem, search, options_.exact_search_candidate_budget,
                                 &result.statistics.exact_candidates_evaluated, &exact_solution);
    result.statistics.exact_search_complete = exact_status != ExactSearchStatus::kExhausted;
    if (exact_status == ExactSearchStatus::kFound) {
      const std::vector<std::string> errors = ValidateSolution(problem, exact_solution);
      if (!errors.empty()) {
        result.status = SolveStatus::kInvalidProblem;
        result.diagnostics.emplace_back("exact fallback produced a placement that failed validation");
        result.diagnostics.insert(result.diagnostics.end(), errors.begin(), errors.end());
        return result;
      }
      result.status = SolveStatus::kFeasible;
      result.solution = std::move(exact_solution);
      result.objective = EvaluateObjective(problem, *result.solution);
    } else if (exact_status == ExactSearchStatus::kNoFit) {
      result.status = SolveStatus::kNoFit;
      result.diagnostics.emplace_back("exact fallback proved that no capacity-fitting placement exists");
    } else {
      result.status = SolveStatus::kSearchExhausted;
      result.diagnostics.emplace_back("exact fallback reached its candidate budget before resolving fit");
    }
  }
  return result;
}

}  // namespace dsa
}  // namespace ir
}  // namespace pypto
