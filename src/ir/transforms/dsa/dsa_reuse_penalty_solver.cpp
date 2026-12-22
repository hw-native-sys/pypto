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
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pypto {
namespace ir {
namespace dsa {
namespace {

using NodePair = std::pair<size_t, size_t>;
using Wide = unsigned __int128;

[[nodiscard]] bool AddOverflows(uint64_t first, uint64_t second) noexcept {
  return first > std::numeric_limits<uint64_t>::max() - second;
}

[[nodiscard]] uint64_t SaturatingAdd(uint64_t first, Wide second) noexcept {
  const auto max = std::numeric_limits<uint64_t>::max();
  return second > max - first ? max : first + static_cast<uint64_t>(second);
}

[[nodiscard]] uint64_t AlignmentPadding(uint64_t value, uint64_t alignment) noexcept {
  if (alignment <= 1) return 0;
  const uint64_t remainder = value % alignment;
  return remainder == 0 ? 0 : alignment - remainder;
}

[[nodiscard]] std::optional<uint64_t> AlignUp(uint64_t value, uint64_t alignment) noexcept {
  const uint64_t delta = AlignmentPadding(value, alignment);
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

[[nodiscard]] uint64_t OverlapBytes(uint64_t a, uint64_t width_a, uint64_t b, uint64_t width_b) noexcept {
  if (!RangesOverlap(a, width_a, b, width_b)) return 0;
  return std::min(a + width_a, b + width_b) - std::max(a, b);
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

[[nodiscard]] std::set<std::pair<BufferId, BufferId>> BuildNonInterferingSet(const DsaProblem& problem) {
  std::set<std::pair<BufferId, BufferId>> non_interfering;
  for (const NonInterferingPair& pair : problem.non_interfering) {
    non_interfering.insert(CanonicalBufferPair(pair.first, pair.second));
  }
  return non_interfering;
}

[[nodiscard]] bool BuffersLifetimeConflict(
    const Buffer& first, const Buffer& second,
    const std::set<std::pair<BufferId, BufferId>>& non_interfering) noexcept {
  return first.pool == second.pool && first.lifetime.Overlaps(second.lifetime) &&
         non_interfering.count(CanonicalBufferPair(first.id, second.id)) == 0;
}

[[nodiscard]] std::unordered_map<BufferId, size_t> BufferIndices(const DsaProblem& problem) {
  std::unordered_map<BufferId, size_t> indices;
  indices.reserve(problem.buffers.size());
  for (size_t i = 0; i < problem.buffers.size(); ++i) indices.emplace(problem.buffers[i].id, i);
  return indices;
}

[[nodiscard]] uint64_t ReservedUnionBytes(const Pool& pool) {
  if (pool.reserved_ranges.empty()) return 0;
  std::vector<AddressRange> ranges = pool.reserved_ranges;
  std::sort(ranges.begin(), ranges.end(), [](const AddressRange& lhs, const AddressRange& rhs) {
    return std::tie(lhs.begin, lhs.end) < std::tie(rhs.begin, rhs.end);
  });
  uint64_t total = 0;
  uint64_t begin = ranges.front().begin;
  uint64_t end = ranges.front().end;
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].begin <= end) {
      end = std::max(end, ranges[i].end);
    } else {
      total += end - begin;
      begin = ranges[i].begin;
      end = ranges[i].end;
    }
  }
  return total + (end - begin);
}

// Differences of arbitrary uint64 addresses (including negative window
// translations) and the sum of one such difference and one address fit in
// signed 128 bits. Narrow a propagated bound only after clipping it to an
// existing address domain.
using Delta = __int128;
constexpr Delta kLimit = std::numeric_limits<uint64_t>::max();

struct Bounds {
  uint64_t lo;
  uint64_t hi;
};

// Each closed interval has legal, aligned endpoints. Computing these once
// avoids walking a reserved hole byte by byte during propagation.
class AddressDomain {
 public:
  AddressDomain(const Buffer& root, const Pool& pool, uint64_t grid)
      : alignment_(std::max(root.alignment, grid)) {
    uint64_t cursor = 0;
    const auto add_gap = [&](uint64_t end) {
      if (end - cursor < root.size) return;
      const uint64_t last = end - root.size;
      const auto first = AlignUp(cursor, alignment_);
      if (first && *first <= last) ranges_.push_back({*first, last - last % alignment_});
    };
    for (const auto& reserved : pool.reserved_ranges) {
      if (reserved.begin > cursor) add_gap(reserved.begin);
      cursor = std::max(cursor, reserved.end);
    }
    add_gap(pool.capacity);
  }

  [[nodiscard]] Bounds Initial() const {
    return ranges_.empty() ? Bounds{1, 0} : Bounds{ranges_.front().lo, ranges_.back().hi};
  }

  [[nodiscard]] const std::vector<Bounds>& Ranges() const { return ranges_; }

  // The caller intersects with the previous legal bounds first. A gap
  // between the results is detected by comparing the rounded endpoints.
  [[nodiscard]] uint64_t NextLegal(uint64_t bound) const {
    const auto it = std::lower_bound(ranges_.begin(), ranges_.end(), bound,
                                     [](Bounds b, uint64_t x) { return b.hi < x; });
    // The aligned endpoint it->hi bounds the rounded value, so addition cannot overflow.
    return std::max(it->lo, bound + AlignmentPadding(bound, alignment_));
  }

  [[nodiscard]] uint64_t PrevLegal(uint64_t bound) const {
    const auto it = std::upper_bound(ranges_.begin(), ranges_.end(), bound,
                                     [](uint64_t x, Bounds b) { return x < b.lo; });
    return std::min(std::prev(it)->hi, bound - bound % alignment_);
  }

  [[nodiscard]] std::optional<uint64_t> ClampNextLegal(Delta bound) const {
    if (ranges_.empty() || bound > ranges_.back().hi) return std::nullopt;
    if (bound <= ranges_.front().lo) return ranges_.front().lo;
    return NextLegal(static_cast<uint64_t>(bound));
  }

  [[nodiscard]] std::optional<uint64_t> ClampPrevLegal(Delta bound) const {
    if (ranges_.empty() || bound < ranges_.front().lo) return std::nullopt;
    if (bound >= ranges_.back().hi) return ranges_.back().hi;
    return PrevLegal(static_cast<uint64_t>(bound));
  }

  [[nodiscard]] bool Contains(Delta value) const {
    if (ranges_.empty() || value < ranges_.front().lo || value > ranges_.back().hi) return false;
    const auto x = static_cast<uint64_t>(value);
    if (x % alignment_ != 0) return false;
    const auto it =
        std::lower_bound(ranges_.begin(), ranges_.end(), x, [](Bounds b, uint64_t v) { return b.hi < v; });
    return it != ranges_.end() && it->lo <= x;
  }

 private:
  uint64_t alignment_;
  std::vector<Bounds> ranges_;
};

// Each relation refers to the same canonical signed difference x_j - x_i.
// A window forbids the open interval (left,right), with at most one legal
// interior point, the exact match of two equal-length operands.
struct Window {
  Delta left;
  Delta right;
  bool exact;

  [[nodiscard]] bool Satisfied(Delta diff) const noexcept {
    if (diff <= left || diff >= right) return true;
    return exact && diff == (left + right) / 2;
  }
};

struct Price {
  uint64_t flat = 0;
  uint64_t rate = 0;
  Delta left = 0;
  Delta right = 0;

  // Positive on the open interval (left, right). Only full roots can
  // charge by byte, with widths right and -left in canonical order.
  [[nodiscard]] uint64_t Units(Delta diff) const {
    if (diff <= left || diff >= right) return 0;
    if (!rate) return 1;
    return static_cast<uint64_t>(std::min({right, -left, diff - left, right - diff}));
  }

  [[nodiscard]] Price Reversed() const { return {flat, rate, -right, -left}; }

  [[nodiscard]] uint64_t Cost(uint64_t bytes) const {
    // ValidateProblem checks the sum of the maximum charges on all pairs.
    return bytes == 0 ? 0 : flat + rate * bytes;
  }
};

struct PairRules {
  bool separate = false;
  std::vector<Window> windows;
  Price price;
  std::vector<Price> window_prices;

  void AddPenalty(const ReusePenalty& penalty, Delta a, Delta b) {
    if (penalty.windows.empty()) {
      price.left = -b;
      price.right = a;
      (penalty.per_byte ? price.rate : price.flat) += penalty.weight;
      return;
    }
    // A record is an OR of paired overlaps. Union its open intervals
    // before summing records. Touching endpoints remain a zero-cost gap.
    std::vector<std::pair<Delta, Delta>> intervals;
    for (auto [x, y] : penalty.windows) {
      if (penalty.first > penalty.second) std::swap(x, y);
      intervals.emplace_back(static_cast<Delta>(x.begin) - y.end, static_cast<Delta>(x.end) - y.begin);
    }
    std::sort(intervals.begin(), intervals.end());
    const size_t start = window_prices.size();
    for (auto [left, right] : intervals) {
      if (window_prices.size() == start || left >= window_prices.back().right) {
        window_prices.push_back({penalty.weight, 0, left, right});
      } else {
        window_prices.back().right = std::max(window_prices.back().right, right);
      }
    }
  }
};

struct ComponentInput {
  Pool pool;
  std::vector<const Buffer*> roots;
  std::map<NodePair, PairRules> rules;
  bool has_exclusions = false;
};

std::vector<AddressRange> FreeGaps(const Pool& pool) {
  std::vector<AddressRange> reserved = pool.reserved_ranges;
  std::sort(reserved.begin(), reserved.end(), [](AddressRange a, AddressRange b) {
    return std::tie(a.begin, a.end) < std::tie(b.begin, b.end);
  });
  std::vector<AddressRange> gaps;
  uint64_t cursor = 0;
  for (const auto& r : reserved) {
    if (r.begin > cursor) gaps.push_back({cursor, r.begin});
    cursor = std::max(cursor, r.end);
  }
  if (cursor < pool.capacity) gaps.push_back({cursor, pool.capacity});
  return gaps;
}

// Attempt to place every root in `pool` at pairwise-disjoint aligned addresses
// inside FreeGaps(pool). A pairwise-disjoint placement satisfies every hard
// separation, lifetime conflict, ExactOrDisjoint, and WindowConstraint with
// provably zero reuse cost.
bool TryDisjointPoolPlacement(const Pool& pool, const std::vector<const Buffer*>& roots,
                              std::vector<uint64_t>& offsets) {
  if (roots.empty()) return true;
  const uint64_t reserved = ReservedUnionBytes(pool);
  const uint64_t available = pool.capacity > reserved ? pool.capacity - reserved : 0;
  Wide raw_sum = 0;
  for (const Buffer* root : roots) raw_sum += root->size;
  if (raw_sum > available) return false;

  const auto base_gaps = FreeGaps(pool);
  if (base_gaps.empty()) return false;

  const auto try_order = [&](const std::vector<size_t>& order) {
    auto gaps = base_gaps;
    offsets.assign(roots.size(), 0);
    for (const size_t idx : order) {
      const Buffer& buf = *roots[idx];
      bool placed = false;
      for (size_t g = 0; g < gaps.size(); ++g) {
        const auto gap = gaps[g];
        const auto aligned = AlignUp(gap.begin, buf.alignment);
        if (!aligned || *aligned > gap.end || buf.size > gap.end - *aligned) continue;
        offsets[idx] = *aligned;
        const uint64_t tail_begin = *aligned + buf.size;
        if (*aligned > gap.begin && tail_begin < gap.end) {
          gaps[g] = {gap.begin, *aligned};
          gaps.insert(gaps.begin() + static_cast<std::ptrdiff_t>(g + 1), {tail_begin, gap.end});
        } else if (*aligned > gap.begin) {
          gaps[g] = {gap.begin, *aligned};
        } else if (tail_begin < gap.end) {
          gaps[g] = {tail_begin, gap.end};
        } else {
          gaps.erase(gaps.begin() + static_cast<std::ptrdiff_t>(g));
        }
        placed = true;
        break;
      }
      if (!placed) return false;
    }
    return true;
  };

  std::vector<size_t> by_time(roots.size());
  std::iota(by_time.begin(), by_time.end(), 0);
  std::sort(by_time.begin(), by_time.end(), [&](size_t a, size_t b) {
    return std::tie(roots[a]->lifetime.begin, roots[a]->id) <
           std::tie(roots[b]->lifetime.begin, roots[b]->id);
  });
  if (try_order(by_time)) return true;

  std::vector<size_t> by_align_size = by_time;
  std::sort(by_align_size.begin(), by_align_size.end(), [&](size_t a, size_t b) {
    if (roots[a]->alignment != roots[b]->alignment) return roots[a]->alignment > roots[b]->alignment;
    if (roots[a]->size != roots[b]->size) return roots[a]->size > roots[b]->size;
    return roots[a]->id < roots[b]->id;
  });
  return by_align_size != by_time && try_order(by_align_size);
}

// Under kAntiAliasing, if a solved pool still has unused headroom and some root
// overlaps another root, relocate it into a completely unoccupied aligned slot
// within [0, pool.capacity). Because the target range is disjoint from every
// other root and every reservation, all hard constraints remain satisfied and
// reuse_cost can only stay equal or decrease.
void SpreadPoolsIntoHeadroom(const DsaProblem& problem, DsaSolution& layout,
                             const std::unordered_set<PoolId>& skip_pools) {
  std::unordered_map<PoolId, std::vector<const Buffer*>> by_pool;
  for (const Buffer& buffer : problem.buffers) {
    if (skip_pools.count(buffer.pool) == 0) by_pool[buffer.pool].push_back(&buffer);
  }
  for (const Pool& pool : problem.pools) {
    const auto it = by_pool.find(pool.id);
    if (it == by_pool.end() || it->second.size() < 2) continue;
    auto& roots = it->second;
    std::sort(roots.begin(), roots.end(), [](const Buffer* a, const Buffer* b) {
      return std::tie(a->lifetime.begin, a->id) < std::tie(b->lifetime.begin, b->id);
    });
    for (const Buffer* root : roots) {
      const uint64_t cur_off = layout.offsets.at(root->id);
      bool has_overlap = false;
      for (const Buffer* other : roots) {
        if (other->id == root->id) continue;
        if (RangesOverlap(cur_off, root->size, layout.offsets.at(other->id), other->size)) {
          has_overlap = true;
          break;
        }
      }
      if (!has_overlap) continue;

      std::vector<AddressRange> occupied = pool.reserved_ranges;
      occupied.reserve(occupied.size() + roots.size());
      for (const Buffer* other : roots) {
        if (other->id == root->id) continue;
        const uint64_t off = layout.offsets.at(other->id);
        occupied.push_back({off, off + other->size});
      }
      std::sort(occupied.begin(), occupied.end(), [](AddressRange a, AddressRange b) {
        return std::tie(a.begin, a.end) < std::tie(b.begin, b.end);
      });
      uint64_t cursor = 0;
      std::optional<uint64_t> clean_slot;
      const auto try_gap = [&](uint64_t begin, uint64_t end) {
        if (clean_slot || end <= begin) return;
        const auto aligned = AlignUp(begin, root->alignment);
        if (aligned && *aligned <= end && root->size <= end - *aligned) clean_slot = aligned;
      };
      for (const auto& r : occupied) {
        if (r.begin > cursor) try_gap(cursor, r.begin);
        cursor = std::max(cursor, r.end);
        if (clean_slot) break;
      }
      if (!clean_slot && cursor < pool.capacity) try_gap(cursor, pool.capacity);
      if (clean_slot) layout.offsets[root->id] = *clean_slot;
    }
  }
}

// Partition by pool and then by connected component of (hard U positive-soft)
// relations. Disjoint components inside one pool share no constraints or reuse
// costs, so solving them independently preserves exactness while avoiding
// Cartesian products, keeping each component's CommonGrid as coarse as
// possible, and isolating failure attribution.
std::vector<ComponentInput> Partition(const DsaProblem& problem,
                                      const std::unordered_set<PoolId>& skip_pools = {}) {
  struct PoolGraph {
    Pool pool;
    std::vector<const Buffer*> roots;
    std::map<NodePair, PairRules> rules;
    std::set<NodePair> excluded_overlaps;
  };
  std::map<PoolId, PoolGraph> pools;
  for (const auto& pool : problem.pools) {
    if (skip_pools.count(pool.id) != 0) continue;
    auto& stored = pools[pool.id].pool;
    stored = pool;
    std::sort(stored.reserved_ranges.begin(), stored.reserved_ranges.end(),
              [](AddressRange a, AddressRange b) { return a.begin < b.begin; });
  }
  for (const auto& root : problem.buffers) {
    if (skip_pools.count(root.pool) == 0) pools.at(root.pool).roots.push_back(&root);
  }

  std::unordered_map<BufferId, size_t> indices;
  const auto non_interfering = BuildNonInterferingSet(problem);
  for (auto& [id, input] : pools) {
    auto& roots = input.roots;
    std::sort(roots.begin(), roots.end(), [](const Buffer* a, const Buffer* b) { return a->id < b->id; });
    for (size_t j = 0; j < roots.size(); ++j) {
      indices.emplace(roots[j]->id, j);
      for (size_t i = 0; i < j; ++i) {
        if (!roots[i]->lifetime.Overlaps(roots[j]->lifetime)) continue;
        if (non_interfering.count({roots[i]->id, roots[j]->id})) {
          input.excluded_overlaps.insert({i, j});
        } else {
          input.rules[{i, j}].separate = true;
        }
      }
    }
  }

  const auto buffers = BuffersById(problem);
  const auto in_active_pool = [&](BufferId id) { return skip_pools.count(buffers.at(id)->pool) == 0; };
  const auto pair = [&](BufferId a, BufferId b) -> PairRules& {
    return pools.at(buffers.at(a)->pool).rules[CanonicalPair(indices.at(a), indices.at(b))];
  };
  for (const auto& sep : problem.separations) {
    if (in_active_pool(sep.first)) pair(sep.first, sep.second).separate = true;
  }
  for (const auto& rule : problem.exact_or_disjoint) {
    if (!in_active_pool(rule.first)) continue;
    const Delta width = buffers.at(rule.first)->size;
    pair(rule.first, rule.second).windows.push_back({-width, width, true});
  }
  for (const auto& rule : problem.same_base_or_disjoint) {
    if (!in_active_pool(rule.first)) continue;
    const auto [a, b] = CanonicalBufferPair(rule.first, rule.second);
    auto& windows = pair(a, b).windows;
    // Split around the one legal shared origin, even for unequal widths.
    windows.push_back({-static_cast<Delta>(buffers.at(b)->size), 0, false});
    windows.push_back({0, static_cast<Delta>(buffers.at(a)->size), false});
  }
  for (const auto& rule : problem.window_constraints) {
    if (!in_active_pool(rule.first)) continue;
    auto a = rule.first_window;
    auto b = rule.second_window;
    if (rule.first > rule.second) std::swap(a, b);
    const Delta match = static_cast<Delta>(a.offset) - b.offset;
    pair(rule.first, rule.second)
        .windows.push_back({match - b.size, match + a.size, rule.rule == WindowRule::kExactOrDisjoint});
  }
  for (const auto& price : problem.reuse_penalties) {
    if (price.weight == 0 || !in_active_pool(price.first)) continue;
    const auto [a, b] = CanonicalBufferPair(price.first, price.second);
    pair(a, b).AddPenalty(price, buffers.at(a)->size, buffers.at(b)->size);
  }

  std::vector<ComponentInput> components;
  for (const auto& [id, pool_graph] : pools) {
    const size_t n = pool_graph.roots.size();
    if (n == 0) continue;
    std::vector<std::vector<size_t>> adj(n);
    for (const auto& [edge, _] : pool_graph.rules) {
      adj[edge.first].push_back(edge.second);
      adj[edge.second].push_back(edge.first);
    }
    std::vector<size_t> comp_of(n, n);
    std::vector<size_t> local_of(n, 0);
    size_t comp_count = 0;
    std::vector<size_t> queue;
    for (size_t seed = 0; seed < n; ++seed) {
      if (comp_of[seed] != n) continue;
      const size_t cid = comp_count++;
      queue.clear();
      queue.push_back(seed);
      comp_of[seed] = cid;
      for (size_t head = 0; head < queue.size(); ++head) {
        for (size_t next : adj[queue[head]]) {
          if (comp_of[next] != n) continue;
          comp_of[next] = cid;
          queue.push_back(next);
        }
      }
      std::sort(queue.begin(), queue.end());
      auto& comp = components.emplace_back();
      comp.pool = pool_graph.pool;
      comp.roots.reserve(queue.size());
      for (size_t idx = 0; idx < queue.size(); ++idx) {
        local_of[queue[idx]] = idx;
        comp.roots.push_back(pool_graph.roots[queue[idx]]);
      }
    }
    const size_t base = components.size() - comp_count;
    for (const auto& [edge, rules] : pool_graph.rules) {
      const size_t cid = comp_of[edge.first];
      components[base + cid].rules.emplace(CanonicalPair(local_of[edge.first], local_of[edge.second]), rules);
    }
    for (const auto& edge : pool_graph.excluded_overlaps) {
      if (comp_of[edge.first] == comp_of[edge.second]) {
        components[base + comp_of[edge.first]].has_exclusions = true;
      }
    }
  }
  return components;
}

// Shared threshold rounding to multiples of g commutes with translation
// by any multiple of g. Thus every hard inequality and exact alias survives
// when their breakpoints are on that grid. Rounding every base with the
// same uniform threshold preserves each mean difference. Between adjacent
// grid points byte overlap is affine, flat charges can only drop, and
// rounding commutes with the maximum end address. Starting from an
// optimum, no rounding can reduce the primary cost, so all preserve it
// and some also preserve the optimal peak. Every alignment must divide g.
uint64_t CommonGrid(const ComponentInput& input) {
  uint64_t grid = input.pool.capacity;
  for (const auto& range : input.pool.reserved_ranges) {
    grid = std::gcd(grid, std::gcd(range.begin, range.end));
  }
  for (const auto* root : input.roots) grid = std::gcd(grid, root->size);
  const auto include = [&](Delta bound) {
    grid = std::gcd(grid, static_cast<uint64_t>(bound < 0 ? -bound : bound));
  };
  for (const auto& [pair, rules] : input.rules) {
    for (const auto& window : rules.windows) {
      // For a <= b or a >= c both bounds matter. An exact option
      // additionally requires its center, which may lie off their grid.
      include(window.left);
      include(window.right);
      if (window.exact) include((window.left + window.right) / 2);
    }
    for (const auto& price : rules.window_prices) {
      include(price.left);
      include(price.right);
    }
  }
  for (const auto* root : input.roots) {
    if (grid % root->alignment) return 1;
  }
  return grid;
}

// Compact causal decision-level bitset for conflict-directed backjumping.
// Covers stack depths up to 256 without heap allocation; deeper conflicts or
// optimization prunes safely set `all = true` to fall back to chronological
// backtracking without ever dropping feasible or optimal branches.
struct ConflictSet {
  static constexpr size_t kWords = 4;
  static constexpr size_t kMaxDepth = kWords * 64;
  std::array<uint64_t, kWords> bits{};
  bool all = false;

  [[nodiscard]] static ConflictSet All() noexcept {
    ConflictSet set;
    set.all = true;
    return set;
  }

  void Add(size_t level) noexcept {
    if (level >= kMaxDepth) {
      all = true;
    } else if (!all) {
      bits[level / 64] |= uint64_t{1} << (level % 64);
    }
  }

  void Erase(size_t level) noexcept {
    if (!all && level < kMaxDepth) bits[level / 64] &= ~(uint64_t{1} << (level % 64));
  }

  [[nodiscard]] bool Contains(size_t level) const noexcept {
    if (all || level >= kMaxDepth) return true;
    return (bits[level / 64] & (uint64_t{1} << (level % 64))) != 0;
  }

  void Merge(const ConflictSet& other) noexcept {
    all |= other.all;
    if (all) return;
    for (size_t i = 0; i < kWords; ++i) bits[i] |= other.bits[i];
  }
};

struct RelativeRange {
  Delta lo = -kLimit;
  Delta hi = kLimit;

  [[nodiscard]] bool Selected() const { return lo != -kLimit || hi != kLimit; }
};

struct Edge {
  size_t i;
  size_t j;
  RelativeRange range;
  uint64_t stride;
  ConflictSet deps;
  bool queued = false;
};

struct Branches {
  size_t edge = 0;
  size_t count = 0;
  std::array<RelativeRange, 3> ranges{};

  void Add(Delta lo, Delta hi) {
    if (lo <= hi) ranges[count++] = {lo, hi};
  }
};

struct Budget {
  SolverOptions limits;
  SolverStatistics& used;
};

enum class Propagation { kStable, kConflict, kExhausted };

// At a fixed point all lower endpoints simultaneously satisfy the selected
// difference constraints. Every update is necessary in every descendant.
// Save only changed roots and the one chosen interval per search level.
class Propagator {
 public:
  explicit Propagator(const ComponentInput& input) : blocked_(input.roots.size()) {
    const uint64_t grid = CommonGrid(input);
    roots_.reserve(input.roots.size());
    for (const auto* buffer : input.roots) {
      roots_.emplace_back(*buffer, input.pool, grid);
      const auto b = roots_.back().state.bounds;
      if (b.lo > b.hi) {
        blocked_[roots_.size() - 1] = true;
        viable_ = false;
      }
    }
    edges_.reserve(input.rules.size());
    for (const auto& [pair, rules] : input.rules) {
      const auto stride =
          std::max(grid, std::gcd(input.roots[pair.first]->alignment, input.roots[pair.second]->alignment));
      edges_.push_back({pair.first, pair.second, {}, stride, {}, false});
    }
  }

  [[nodiscard]] bool Viable() const { return viable_; }
  [[nodiscard]] const Edge& Get(size_t edge) const { return edges_[edge]; }
  [[nodiscard]] const AddressDomain& Domain(size_t root) const { return roots_[root].domain; }
  [[nodiscard]] uint64_t Base(size_t root) const { return roots_[root].state.bounds.lo; }

  // Measure space needed above this base by selected relations only.
  // A feasible state has a legal start under the current peak limit.
  [[nodiscard]] uint64_t Suffix(size_t root) const {
    const auto& r = roots_[root];
    const auto upper = peak_limit_ - r.size;
    const auto initial = r.domain.Initial().hi;
    const auto last = upper < initial ? r.domain.PrevLegal(upper) : initial;
    return last - r.state.bounds.hi;
  }

  [[nodiscard]] RelativeRange Allowed(const Edge& e) const {
    const auto a = roots_[e.i].state.bounds;
    const auto b = roots_[e.j].state.bounds;
    return {std::max(e.range.lo, static_cast<Delta>(b.lo) - a.hi),
            std::min(e.range.hi, static_cast<Delta>(b.hi) - a.lo)};
  }

  [[nodiscard]] ConflictSet EdgeDeps(size_t edge) const {
    const auto& e = edges_[edge];
    ConflictSet deps = e.deps;
    deps.Merge(roots_[e.i].state.deps);
    deps.Merge(roots_[e.j].state.deps);
    return deps;
  }

  struct Checkpoint {
    size_t trail_size;
    RelativeRange previous;
    ConflictSet previous_deps;
    uint64_t peak_limit;
  };

  [[nodiscard]] Checkpoint Mark(size_t edge) const {
    return {trail_.size(), edges_[edge].range, edges_[edge].deps, peak_limit_};
  }

  void Undo(size_t edge, const Checkpoint& mark) {
    peak_limit_ = mark.peak_limit;
    while (trail_.size() > mark.trail_size) {
      const auto& saved = trail_.back();
      roots_[saved.first].state = saved.second;
      trail_.pop_back();
    }
    auto& e = edges_[edge];
    if (!mark.previous.Selected()) {
      roots_[e.i].incident.pop_back();
      roots_[e.j].incident.pop_back();
    }
    e.range = mark.previous;
    e.deps = mark.previous_deps;
  }

  void Block(size_t edge) {
    blocked_[edges_[edge].i] = true;
    blocked_[edges_[edge].j] = true;
  }

  [[nodiscard]] bool Blocked(size_t root) const { return blocked_[root]; }

  Propagation Select(size_t edge, RelativeRange range, const ConflictSet& base_deps, size_t level,
                     uint64_t peak_limit, Budget& budget, ConflictSet& conflict) {
    auto& e = edges_[edge];
    if (!e.range.Selected()) {
      roots_[e.i].incident.push_back(edge);
      roots_[e.j].incident.push_back(edge);
    }
    e.deps = base_deps;
    e.deps.Add(level);
    // Every legal base difference is a multiple of the pair stride.
    // The lower limit rounds up, the upper limit down, even for negative values.
    const auto floor = [&](Delta value) -> Delta {
      const Delta rem = value % e.stride;
      return value - rem - (rem < 0 ? e.stride : 0);
    };
    e.range = {-floor(-range.lo), floor(range.hi)};
    if (e.range.lo > e.range.hi) {
      Block(edge);
      conflict = e.deps;
      return Propagation::kConflict;
    }
    if (peak_limit < peak_limit_ && !TightenPeak(peak_limit, conflict)) return Propagation::kConflict;
    Enqueue(edge);
    while (!queue_.empty()) {
      if (budget.used.propagations == budget.limits.max_propagations) {
        Block(queue_.front());
        ClearQueue();
        return Propagation::kExhausted;
      }
      ++budget.used.propagations;
      const size_t current = Pop();
      const auto& link = edges_[current];
      // x_j - x_i in [l,u] is equivalent to two one-sided constraints.
      if (!Tighten(link.i, link.j, link.range.lo, link.range.hi, link.deps, conflict) ||
          !Tighten(link.j, link.i, -link.range.hi, -link.range.lo, link.deps, conflict)) {
        Block(current);
        ClearQueue();
        return Propagation::kConflict;
      }
    }
    return Propagation::kStable;
  }

 private:
  struct State {
    Bounds bounds;
    // The most recent *raw* lower-bound implication. Rounding to an aligned
    // start or jumping over reservations cannot prove a positive cycle.
    size_t source;
    Delta distance;
    ConflictSet deps;
  };

  struct Root {
    Root(const Buffer& buffer, const Pool& pool, uint64_t grid)
        : size(buffer.size), domain(buffer, pool, grid), state{domain.Initial(), kNoSource, 0, {}} {}

    uint64_t size;
    AddressDomain domain;
    State state;
    std::vector<size_t> incident;
  };

  // The incumbent only improves. Undo restores which limit the current
  // domains already reflect, so a resumed sibling reapplies any tighter
  // limit. This global restriction depends on no particular DFS decision.
  bool TightenPeak(uint64_t limit, ConflictSet& conflict) {
    peak_limit_ = limit;
    const size_t start = trail_.size();
    for (size_t i = 0; i < roots_.size(); ++i) {
      auto& root = roots_[i];
      auto& state = root.state;
      const Delta upper = static_cast<Delta>(limit) - root.size;
      if (upper >= state.bounds.hi) continue;
      if (upper < state.bounds.lo) {
        conflict = state.deps;
        return false;
      }
      trail_.emplace_back(i, state);
      state.bounds.hi = root.domain.PrevLegal(static_cast<uint64_t>(upper));
    }
    // Test both updated endpoints before charging any pair propagation.
    for (size_t i = start; i < trail_.size(); ++i) {
      for (size_t edge : roots_[trail_[i].first].incident) Enqueue(edge);
    }
    return true;
  }

  void Enqueue(size_t edge) {
    auto& e = edges_[edge];
    if (e.queued) return;
    // The pair is at a fixed point iff the lower and upper vectors
    // both obey its interval. Skip notifications that cannot tighten it.
    const auto a = roots_[e.i].state.bounds;
    const auto b = roots_[e.j].state.bounds;
    const auto inside = [&](Delta d) { return e.range.lo <= d && d <= e.range.hi; };
    if (inside(static_cast<Delta>(b.lo) - a.lo) && inside(static_cast<Delta>(b.hi) - a.hi)) return;
    e.queued = true;
    queue_.push_back(edge);
  }

  size_t Pop() {
    const size_t edge = queue_.front();
    queue_.pop_front();
    edges_[edge].queued = false;
    return edge;
  }

  void ClearQueue() {
    while (!queue_.empty()) Pop();
  }

  // A positive cycle can otherwise advance a base one byte at a time in a
  // huge pool. Follow the implication chain only on repeated relaxations.
  // A nonpositive sum is inconclusive, e.g. when rounding causes progress.
  [[nodiscard]] bool PositiveCycle(size_t root, ConflictSet& conflict) const {
    // The last update may belong to a dependent outside the cycle.
    // After |roots| predecessor steps an unbroken chain is on a cycle.
    for (size_t n = 0; n < roots_.size(); ++n) {
      root = roots_[root].state.source;
      if (root == kNoSource) return false;
    }
    size_t current = root;
    Delta sum = 0;
    ConflictSet cycle_deps;
    do {
      const auto& state = roots_[current].state;
      sum += state.distance;
      cycle_deps.Merge(state.deps);
      current = state.source;
    } while (current != root);
    if (sum > 0) {
      conflict = cycle_deps;
      return true;
    }
    return false;
  }

  bool Tighten(size_t from, size_t to, Delta lo, Delta hi, const ConflictSet& edge_deps,
               ConflictSet& conflict) {
    const auto& source_state = roots_[from].state;
    const auto source = source_state.bounds;
    auto& root = roots_[to];
    auto& state = root.state;
    const Delta lower = static_cast<Delta>(source.lo) + lo;
    const Delta upper = static_cast<Delta>(source.hi) + hi;
    if (lower <= state.bounds.lo && upper >= state.bounds.hi) return true;
    const auto record_conflict = [&] {
      conflict = source_state.deps;
      conflict.Merge(state.deps);
      conflict.Merge(edge_deps);
    };
    if (lower > state.bounds.hi || upper < state.bounds.lo) {
      record_conflict();
      return false;
    }
    trail_.emplace_back(to, state);
    state.deps.Merge(source_state.deps);
    state.deps.Merge(edge_deps);
    if (lower > state.bounds.lo) {
      state.bounds.lo = root.domain.NextLegal(static_cast<uint64_t>(lower));
      state.source = from;
      state.distance = lo;
      if (++lower_updates_ == roots_.size()) {
        lower_updates_ = 0;
        if (PositiveCycle(to, conflict)) return false;
      }
    }
    if (upper < state.bounds.hi) state.bounds.hi = root.domain.PrevLegal(static_cast<uint64_t>(upper));
    if (state.bounds.lo > state.bounds.hi) {
      record_conflict();
      return false;
    }
    for (size_t edge : root.incident) Enqueue(edge);
    return true;
  }

  static constexpr size_t kNoSource = std::numeric_limits<size_t>::max();
  std::vector<Root> roots_;
  std::vector<Edge> edges_;
  std::vector<std::pair<size_t, State>> trail_;
  std::deque<size_t> queue_;
  std::vector<bool> blocked_;
  bool viable_ = true;
  uint64_t peak_limit_ = std::numeric_limits<uint64_t>::max();
  uint64_t lower_updates_ = 0;
};

// Segment-tree summary of live bytes across a component's elementary time
// intervals, used both for exact peak floors and for tightness-first ordering.
struct LiveProfile {
  std::vector<int64_t> ticks;
  std::vector<Delta> tree;
  size_t leaves = 0;

  void Build(const ComponentInput& input, Delta reserved) {
    ticks.reserve(input.roots.size() * 2);
    for (const auto* root : input.roots) {
      ticks.push_back(root->lifetime.begin);
      ticks.push_back(root->lifetime.end);
    }
    std::sort(ticks.begin(), ticks.end());
    ticks.erase(std::unique(ticks.begin(), ticks.end()), ticks.end());
    if (ticks.size() < 2) return;
    leaves = ticks.size() - 1;
    std::vector<Delta> diff(ticks.size(), 0);
    for (const auto* root : input.roots) {
      const auto b = static_cast<size_t>(std::lower_bound(ticks.begin(), ticks.end(), root->lifetime.begin) -
                                         ticks.begin());
      const auto e = static_cast<size_t>(std::lower_bound(ticks.begin(), ticks.end(), root->lifetime.end) -
                                         ticks.begin());
      diff[b] += root->size;
      diff[e] -= root->size;
    }
    tree.assign(2 * leaves, reserved);
    Delta bytes = reserved;
    for (size_t i = 0; i < leaves; ++i) {
      bytes += diff[i];
      tree[leaves + i] = bytes;
    }
    for (size_t i = leaves - 1; i > 0; --i) tree[i] = std::max(tree[2 * i], tree[2 * i + 1]);
  }

  [[nodiscard]] Delta QueryRange(int64_t begin, int64_t end) const {
    if (leaves == 0 || begin >= end) return 0;
    size_t l =
        static_cast<size_t>(std::lower_bound(ticks.begin(), ticks.end(), begin) - ticks.begin()) + leaves;
    size_t r =
        static_cast<size_t>(std::lower_bound(ticks.begin(), ticks.end(), end) - ticks.begin()) + leaves;
    Delta best = 0;
    while (l < r) {
      if (l & 1) best = std::max(best, tree[l++]);
      if (r & 1) best = std::max(best, tree[--r]);
      l >>= 1;
      r >>= 1;
    }
    return best;
  }
};

// Each greedy clique consists of pairwise-disjoint whole roots. All their
// bases are multiples of the gcd of their alignments, even for mixed layouts.
Delta GreedyCliquePeak(const std::vector<const Buffer*>& roots,
                       const std::vector<std::unordered_set<size_t>>& adj, Delta reserved) {
  const size_t n = roots.size();
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (roots[a]->size != roots[b]->size) return roots[a]->size > roots[b]->size;
    if (adj[a].size() != adj[b].size()) return adj[a].size() > adj[b].size();
    return a < b;
  });
  constexpr size_t kMaxSeeds = 32;
  const size_t seeds = std::min(n, kMaxSeeds);
  // Bound the gain from a seed before expanding its neighborhood. Each
  // root's own alignment requires at least as much rounding as the gcd.
  const auto padded = [&](size_t i) {
    const auto& root = *roots[i];
    return static_cast<Delta>(root.size) + AlignmentPadding(root.size, root.alignment);
  };
  Delta best = 0;
  std::vector<size_t> candidates;
  std::vector<size_t> clique;
  for (size_t s = 0; s < seeds; ++s) {
    const size_t seed = order[s];
    if (adj[seed].empty()) continue;
    Delta bound = reserved + padded(seed);
    for (size_t other : adj[seed]) bound += padded(other);
    if (bound <= best) continue;
    candidates.assign(adj[seed].begin(), adj[seed].end());
    std::sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
      return roots[a]->size != roots[b]->size ? roots[a]->size > roots[b]->size : a < b;
    });
    clique.clear();
    clique.push_back(seed);
    Delta total = roots[seed]->size;
    uint64_t grid = roots[seed]->alignment;
    for (size_t cand : candidates) {
      const auto separated = [&](size_t m) { return adj[cand].count(m) != 0; };
      if (!std::all_of(clique.begin(), clique.end(), separated)) continue;
      clique.push_back(cand);
      total += roots[cand]->size;
      grid = std::gcd(grid, roots[cand]->alignment);
    }
    // In address order every root except the last needs padding to the
    // next grid point. Forgive the largest padding since the last root is
    // unknown. Reserved bytes may fill those gaps, so count only the larger
    // of the two lower bounds. Keep the sum wide even for UINT64_MAX sizes.
    Delta padding = 0;
    uint64_t largest = 0;
    for (size_t i : clique) {
      const auto pad = AlignmentPadding(roots[i]->size, grid);
      padding += pad;
      largest = std::max(largest, pad);
    }
    best = std::max(best, total + std::max(reserved, padding - largest));
    if (clique.size() == n) break;
  }
  return best;
}

// Peaks always include all reservations. A simultaneous live set adds
// disjoint bytes unless control-flow exclusions invalidate that bound.
// Additionally, any clique of hard-separated pairs bounds every feasible
// layout, and any clique of (hard U positive-soft) pairs bounds every
// zero-cost layout. Neither bound is a scheduling certificate.
struct PeakBounds {
  Delta mandatory;
  Delta zero_cost;
  LiveProfile profile;
};

PeakBounds PeakFloors(const ComponentInput& input) {
  const Delta reserved = ReservedUnionBytes(input.pool);
  Delta peak = reserved;
  for (const auto& range : input.pool.reserved_ranges) peak = std::max<Delta>(peak, range.end);
  for (const auto* root : input.roots) peak = std::max<Delta>(peak, reserved + root->size);

  LiveProfile profile;
  profile.Build(input, reserved);
  if (!input.has_exclusions && profile.leaves > 0) {
    peak = std::max(peak, profile.tree[1]);
  }

  const size_t n = input.roots.size();
  std::vector<std::unordered_set<size_t>> hard_adj(n);
  std::vector<std::unordered_set<size_t>> zero_adj(n);
  bool has_soft = false;
  for (const auto& [pair, rules] : input.rules) {
    if (rules.separate) {
      hard_adj[pair.first].insert(pair.second);
      hard_adj[pair.second].insert(pair.first);
      zero_adj[pair.first].insert(pair.second);
      zero_adj[pair.second].insert(pair.first);
    } else if (rules.price.flat || rules.price.rate) {
      has_soft = true;
      zero_adj[pair.first].insert(pair.second);
      zero_adj[pair.second].insert(pair.first);
    }
  }
  peak = std::max(peak, GreedyCliquePeak(input.roots, hard_adj, reserved));
  Delta zero_peak = peak;
  if (has_soft) {
    zero_peak = std::max(zero_peak, GreedyCliquePeak(input.roots, zero_adj, reserved));
  }
  return {peak, zero_peak, std::move(profile)};
}

enum class SearchGoal { kFeasible, kZeroCost, kOptimal };

// Per-component DFS with conflict-directed backjumping and optional on-demand
// constructive warm-start. The explicit stack retains unexplored alternatives
// across staged round-robin slices without replaying work.
class ComponentSearch {
 public:
  explicit ComponentSearch(const ComponentInput& input, PlacementGoal goal = PlacementGoal::kMinimizePeak)
      : pool_id_(input.pool.id), goal_(goal), roots_(input.roots), state_(input) {
    const auto peak = PeakFloors(input);
    if (peak.mandatory > input.pool.capacity || !state_.Viable()) {
      complete_ = true;
      return;
    }
    peak_floor_ = static_cast<uint64_t>(peak.mandatory);
    zero_floor_ = static_cast<uint64_t>(std::min(peak.zero_cost, kLimit));
    root_pressure_.resize(roots_.size(), 0);
    for (size_t i = 0; i < roots_.size(); ++i) {
      root_pressure_[i] = peak.profile.QueryRange(roots_[i]->lifetime.begin, roots_[i]->lifetime.end);
    }
    size_t index = 0;
    for (const auto& [pair, rules] : input.rules) {
      const auto* a = roots_[pair.first];
      const auto* b = roots_[pair.second];
      if (rules.separate) {
        hard_.push_back({index, {-static_cast<Delta>(b->size), static_cast<Delta>(a->size), false}});
      } else {
        for (const auto& window : rules.windows) hard_.push_back({index, window});
        if (rules.price.flat || rules.price.rate) soft_.push_back({index, rules.price});
        for (const auto& price : rules.window_prices) soft_.push_back({index, price});
      }
      ++index;
    }
    // Resolve the tightest concurrent bottleneck first so crowded cliques
    // anchor long-lived roots before loose middle intervals branch. Tie-break
    // deterministically by combined size, then lifetime order and root ID.
    std::vector<Delta> hard_pressure(hard_.size());
    for (size_t k = 0; k < hard_.size(); ++k) {
      const auto& edge = state_.Get(hard_[k].edge);
      const auto* a = roots_[edge.i];
      const auto* b = roots_[edge.j];
      const int64_t ov_begin = std::max(a->lifetime.begin, b->lifetime.begin);
      const int64_t ov_end = std::min(a->lifetime.end, b->lifetime.end);
      hard_pressure[k] = ov_begin < ov_end ? peak.profile.QueryRange(ov_begin, ov_end)
                                           : static_cast<Delta>(a->size) + b->size;
    }
    std::vector<size_t> order(hard_.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) {
      if (hard_pressure[lhs] != hard_pressure[rhs]) return hard_pressure[lhs] > hard_pressure[rhs];
      const auto& ea = state_.Get(hard_[lhs].edge);
      const auto& eb = state_.Get(hard_[rhs].edge);
      const Delta sa = static_cast<Delta>(roots_[ea.i]->size) + roots_[ea.j]->size;
      const Delta sb = static_cast<Delta>(roots_[eb.i]->size) + roots_[eb.j]->size;
      if (sa != sb) return sa > sb;
      // Preserve input order among constraints with equal priorities.
      return std::pair{std::max(Priority(ea.i), Priority(ea.j)), lhs} <
             std::pair{std::max(Priority(eb.i), Priority(eb.j)), rhs};
    });
    std::vector<Hard> sorted_hard;
    sorted_hard.reserve(hard_.size());
    for (size_t idx : order) sorted_hard.push_back(hard_[idx]);
    hard_ = std::move(sorted_hard);
  }

  [[nodiscard]] PoolId PoolIdOf() const { return pool_id_; }
  [[nodiscard]] size_t RootCount() const { return roots_.size(); }
  [[nodiscard]] bool HasLayout() const { return best_.has_value(); }
  [[nodiscard]] bool Complete() const { return complete_; }
  [[nodiscard]] bool HasZeroCost() const { return best_ && best_->first == 0; }
  [[nodiscard]] bool NeedsCostWork() const {
    return !complete_ && !soft_.empty() && (!best_ || best_->first > 0);
  }

  void Append(DsaSolution& solution) const {
    for (size_t i = 0; i < roots_.size(); ++i) solution.offsets.emplace(roots_[i]->id, offsets_[i]);
  }

  [[nodiscard]] std::vector<BufferId> Blocked() const {
    std::vector<BufferId> ids;
    for (size_t i = 0; i < roots_.size(); ++i) {
      if (state_.Blocked(i)) ids.push_back(roots_[i]->id);
    }
    // No first decision was affordable. The failing component is the narrowest fact.
    if (ids.empty()) {
      for (const auto* root : roots_) ids.push_back(root->id);
    }
    return ids;
  }

  // Deterministic penalty-aware multi-order constructive placement over the
  // exact same AddressDomain, Window, and Price relations. Used on demand to
  // rescue coupled 2D strip-packing feasibility or warm-start large soft graphs.
  bool TryConstructiveWarmStart(Budget& budget) {
    if (complete_ || constructive_tried_ || budget.used.nodes == budget.limits.max_nodes) return false;
    constructive_tried_ = true;
    ++budget.used.nodes;

    const size_t n = roots_.size();
    struct HardAdj {
      size_t other;
      bool i_is_self;
      Window window;
    };
    struct SoftAdj {
      size_t other;
      Price price;
    };
    std::vector<std::vector<HardAdj>> hard_adj(n);
    for (const auto& h : hard_) {
      const auto& e = state_.Get(h.edge);
      hard_adj[e.i].push_back({e.j, true, h.window});
      hard_adj[e.j].push_back({e.i, false, h.window});
    }
    std::vector<std::vector<SoftAdj>> soft_adj(n);
    for (const auto& s : soft_) {
      const auto& e = state_.Get(s.edge);
      soft_adj[e.i].push_back({e.j, s.price});
      soft_adj[e.j].push_back({e.i, s.price.Reversed()});
    }

    auto span = [&](size_t i) { return roots_[i]->lifetime.end - roots_[i]->lifetime.begin; };
    std::vector<size_t> base(n);
    std::iota(base.begin(), base.end(), 0);
    const bool anti_aliasing = goal_ == PlacementGoal::kAntiAliasing;
    std::vector<std::vector<size_t>> orders;
    orders.reserve(4);
    if (anti_aliasing) {
      // Order 0 (anti-aliasing): chronological LRU sweep across full pool capacity.
      auto chrono = base;
      std::sort(chrono.begin(), chrono.end(), [&](size_t a, size_t b) {
        if (roots_[a]->lifetime.begin != roots_[b]->lifetime.begin) {
          return roots_[a]->lifetime.begin < roots_[b]->lifetime.begin;
        }
        if (roots_[a]->size != roots_[b]->size) return roots_[a]->size > roots_[b]->size;
        return a < b;
      });
      orders.push_back(std::move(chrono));
    }
    // Tightest peak pressure first, then largest, then longest span.
    {
      auto pressure = base;
      std::sort(pressure.begin(), pressure.end(), [&](size_t a, size_t b) {
        if (root_pressure_[a] != root_pressure_[b]) return root_pressure_[a] > root_pressure_[b];
        if (roots_[a]->size != roots_[b]->size) return roots_[a]->size > roots_[b]->size;
        if (span(a) != span(b)) return span(a) > span(b);
        return a < b;
      });
      orders.push_back(std::move(pressure));
    }
    // Largest first (FFD).
    {
      auto ffd = base;
      std::sort(ffd.begin(), ffd.end(), [&](size_t a, size_t b) {
        if (roots_[a]->size != roots_[b]->size) return roots_[a]->size > roots_[b]->size;
        if (span(a) != span(b)) return span(a) > span(b);
        return a < b;
      });
      orders.push_back(std::move(ffd));
    }
    // Longest lifetime first (anchors long-lived roots at arena edges).
    {
      auto longest = base;
      std::sort(longest.begin(), longest.end(), [&](size_t a, size_t b) {
        if (span(a) != span(b)) return span(a) > span(b);
        if (roots_[a]->size != roots_[b]->size) return roots_[a]->size > roots_[b]->size;
        return a < b;
      });
      orders.push_back(std::move(longest));
    }

    bool improved = false;
    std::vector<uint64_t> placed_off(n, 0);
    std::vector<bool> placed(n, false);
    std::vector<size_t> placed_list;
    placed_list.reserve(n);
    std::vector<uint64_t> candidates;
    for (size_t o = 0; o < orders.size(); ++o) {
      if (o > 0 && std::any_of(orders.begin(), orders.begin() + static_cast<std::ptrdiff_t>(o),
                               [&](const auto& prev) { return prev == orders[o]; })) {
        continue;
      }
      std::fill(placed.begin(), placed.end(), false);
      placed_list.clear();
      uint64_t cur_peak = peak_floor_;
      bool ok = true;
      for (size_t u : orders[o]) {
        const auto& domain = state_.Domain(u);
        candidates.clear();
        const auto add_next = [&](Delta v) {
          if (auto x = domain.ClampNextLegal(v)) candidates.push_back(*x);
        };
        const auto add_prev = [&](Delta v) {
          if (auto x = domain.ClampPrevLegal(v)) candidates.push_back(*x);
        };
        for (const auto& r : domain.Ranges()) {
          candidates.push_back(r.lo);
          candidates.push_back(r.hi);
        }
        if (anti_aliasing) {
          // Expose fresh headroom above everything placed so far plus placed
          // starts/ends so LRU reuse can cleanly pick the oldest dead slot.
          add_next(cur_peak);
          constexpr size_t kMaxFullScan = 256;
          const size_t stride = placed_list.size() > kMaxFullScan ? placed_list.size() / 64 : 1;
          for (size_t k = 0; k < placed_list.size(); k += stride) {
            const size_t v = placed_list[k];
            const Delta v_off = placed_off[v];
            if (domain.Contains(v_off)) candidates.push_back(static_cast<uint64_t>(v_off));
            add_next(v_off + roots_[v]->size);
          }
        }
        for (const auto& adj : hard_adj[u]) {
          if (!placed[adj.other]) continue;
          const Delta v_off = placed_off[adj.other];
          if (adj.i_is_self) {
            // diff = x_v - x_u <= left  => x_u >= x_v - left
            // diff = x_v - x_u >= right => x_u <= x_v - right
            add_next(v_off - adj.window.left);
            add_prev(v_off - adj.window.right);
            if (adj.window.exact) {
              const Delta match = v_off - (adj.window.left + adj.window.right) / 2;
              if (domain.Contains(match)) candidates.push_back(static_cast<uint64_t>(match));
            }
          } else {
            // diff = x_u - x_v <= left  => x_u <= x_v + left
            // diff = x_u - x_v >= right => x_u >= x_v + right
            add_prev(v_off + adj.window.left);
            add_next(v_off + adj.window.right);
            if (adj.window.exact) {
              const Delta match = v_off + (adj.window.left + adj.window.right) / 2;
              if (domain.Contains(match)) candidates.push_back(static_cast<uint64_t>(match));
            }
          }
        }
        for (const auto& adj : soft_adj[u]) {
          if (!placed[adj.other]) continue;
          const Delta v_off = placed_off[adj.other];
          add_next(v_off - adj.price.left);
          add_prev(v_off - adj.price.right);
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

        std::optional<uint64_t> chosen_cand;
        uint64_t chosen_peak = 0;
        std::tuple<uint64_t, uint64_t, uint64_t> best_min_peak{};
        std::tuple<uint64_t, int64_t, size_t, uint64_t> best_anti_alias{};
        for (uint64_t cand : candidates) {
          bool legal = true;
          for (const auto& adj : hard_adj[u]) {
            if (!placed[adj.other]) continue;
            const Delta other = placed_off[adj.other];
            const Delta diff = adj.i_is_self ? other - cand : cand - other;
            if (!adj.window.Satisfied(diff)) {
              legal = false;
              break;
            }
          }
          if (!legal) continue;
          uint64_t inc_cost = 0;
          for (const auto& adj : soft_adj[u]) {
            if (!placed[adj.other]) continue;
            const auto ov = adj.price.Units(static_cast<Delta>(placed_off[adj.other]) - cand);
            inc_cost += adj.price.Cost(ov);
          }
          const uint64_t next_peak = std::max(cur_peak, cand + roots_[u]->size);
          if (anti_aliasing) {
            // Prefer zero overlap first (INT64_MIN), then LRU (smallest
            // max lifetime.end among overlapped placed buffers), then fewest
            // overlapped buffers, then lowest address.
            if (chosen_cand && inc_cost > std::get<0>(best_anti_alias)) continue;
            int64_t max_ov_end = std::numeric_limits<int64_t>::min();
            size_t ov_count = 0;
            const bool tied_cost = chosen_cand && inc_cost == std::get<0>(best_anti_alias);
            for (size_t v : placed_list) {
              if (RangesOverlap(cand, roots_[u]->size, placed_off[v], roots_[v]->size)) {
                max_ov_end = std::max(max_ov_end, roots_[v]->lifetime.end);
                ++ov_count;
                if (tied_cost && max_ov_end > std::get<1>(best_anti_alias)) break;
              }
            }
            const std::tuple<uint64_t, int64_t, size_t, uint64_t> key{inc_cost, max_ov_end, ov_count, cand};
            if (!chosen_cand || key < best_anti_alias) {
              best_anti_alias = key;
              chosen_cand = cand;
              chosen_peak = next_peak;
              // Candidates are sorted ascending: a zero-cost, zero-overlap
              // address is globally optimal for this step.
              if (inc_cost == 0 && ov_count == 0) break;
            }
          } else {
            const std::tuple<uint64_t, uint64_t, uint64_t> key{inc_cost, next_peak, cand};
            if (!chosen_cand || key < best_min_peak) {
              best_min_peak = key;
              chosen_cand = cand;
              chosen_peak = next_peak;
            }
          }
        }
        if (!chosen_cand) {
          ok = false;
          break;
        }
        placed_off[u] = *chosen_cand;
        cur_peak = chosen_peak;
        placed[u] = true;
        placed_list.push_back(u);
      }
      if (!ok) continue;
      uint64_t total_cost = 0;
      for (const auto& [idx, price] : soft_) {
        const auto& e = state_.Get(idx);
        const auto ov = price.Units(static_cast<Delta>(placed_off[e.j]) - placed_off[e.i]);
        total_cost += price.Cost(ov);
      }
      const Score score{total_cost, cur_peak};
      const bool better = !best_ || (anti_aliasing ? score.first < best_->first : score < *best_);
      if (better) {
        best_ = score;
        offsets_ = placed_off;
        improved = true;
        if (anti_aliasing ? (best_->first == 0) : (*best_ == Score{0, zero_floor_})) {
          complete_ = true;
          break;
        }
      }
    }
    return improved;
  }

  // Advance this component up to the slice/global budget or goal condition.
  // Round-robin slices stop strictly at node boundaries so no propagation work
  // is discarded across slices; only global propagation exhaustion interrupts
  // mid-propagation.
  bool RunSlice(Budget& budget, SearchGoal goal, uint64_t node_slice, uint64_t prop_slice) {
    const uint64_t start_nodes = budget.used.nodes;
    const uint64_t start_props = budget.used.propagations;
    const bool anti_aliasing = goal_ == PlacementGoal::kAntiAliasing;
    constexpr uint64_t kFeasibleRescueThreshold = 128;
    while (!complete_) {
      if (goal == SearchGoal::kFeasible && best_) break;
      if (goal == SearchGoal::kZeroCost && best_ && (best_->first == 0 || soft_.empty())) break;
      if (budget.used.nodes == budget.limits.max_nodes ||
          budget.used.propagations == budget.limits.max_propagations) {
        if (!stack_.empty()) state_.Block(stack_.back().branches.edge);
        return false;
      }
      if (budget.used.nodes - start_nodes >= node_slice ||
          budget.used.propagations - start_props >= prop_slice) {
        break;
      }
      if (goal == SearchGoal::kFeasible && !best_ && !constructive_tried_ &&
          budget.used.nodes - start_nodes >= kFeasibleRescueThreshold) {
        if (TryConstructiveWarmStart(budget) && best_) break;
        continue;
      }
      ++budget.used.nodes;
      if (!stack_.empty()) {
        const size_t level = stack_.size() - 1;
        auto& frame = stack_.back();
        const auto range = frame.branches.ranges[frame.next++];
        ConflictSet conflict;
        // Only a zero-cost incumbent under kMinimizePeak makes a smaller peak
        // mandatory. A cheaper layout can otherwise require more space.
        const auto limit = (!anti_aliasing && best_ && best_->first == 0)
                               ? best_->second - 1
                               : std::numeric_limits<uint64_t>::max();
        const auto status =
            state_.Select(frame.branches.edge, range, frame.base_deps, level, limit, budget, conflict);
        if (status == Propagation::kExhausted) {
          state_.Undo(frame.branches.edge, frame.mark);
          return false;
        }
        if (status == Propagation::kConflict) {
          Backtrack(conflict);
          continue;
        }
      }
      ConflictSet leaf_conflict;
      const auto next = Inspect(leaf_conflict);
      if (best_ && (anti_aliasing ? best_->first == 0 : *best_ == Score{0, zero_floor_})) {
        complete_ = true;
        break;
      }
      if (next.count) {
        const auto base_deps = state_.EdgeDeps(next.edge);
        stack_.push_back({next, state_.Mark(next.edge), 0, base_deps, {}});
      } else {
        Backtrack(leaf_conflict);
      }
      if (goal == SearchGoal::kFeasible && best_) break;
      if (goal == SearchGoal::kZeroCost && best_ && (best_->first == 0 || soft_.empty())) break;
    }
    return complete_;
  }

 private:
  struct Frame {
    Branches branches;
    Propagator::Checkpoint mark;
    size_t next;
    ConflictSet base_deps;
    ConflictSet conflict_deps;
  };
  struct Hard {
    size_t edge;
    Window window;
  };
  struct Soft {
    size_t edge;
    Price price;
  };
  using Score = std::pair<uint64_t, uint64_t>;  // (reuse cost, peak)

  void Backtrack(ConflictSet conflict) {
    while (!stack_.empty()) {
      const size_t level = stack_.size() - 1;
      auto& frame = stack_.back();
      state_.Undo(frame.branches.edge, frame.mark);
      if (!conflict.Contains(level)) {
        stack_.pop_back();
        continue;
      }
      conflict.Erase(level);
      frame.conflict_deps.Merge(conflict);
      if (frame.next < frame.branches.count) return;
      conflict = frame.conflict_deps;
      conflict.Merge(frame.base_deps);
      conflict.Erase(level);
      stack_.pop_back();
    }
    complete_ = true;
  }

  [[nodiscard]] Delta Difference(const Edge& edge) const {
    return static_cast<Delta>(state_.Base(edge.j)) - state_.Base(edge.i);
  }

  [[nodiscard]] std::pair<int64_t, BufferId> Priority(size_t i) const {
    return {roots_[i]->lifetime.begin, roots_[i]->id};
  }

  // In dense graphs, extending a chain from below moves its successors
  // together, resolving many conflicts through one decision. Favor that
  // direction when the projected ends stay within the zero-cost peak
  // floor. Otherwise preserve the earlier root at its current base to
  // expose holes for later reuse. Both directions remain searchable.
  void Outside(Branches& choice, RelativeRange allowed, Delta left, Delta right) const {
    const auto& edge = state_.Get(choice.edge);
    const auto i_first = [&] { choice.Add(std::max(allowed.lo, right), allowed.hi); };
    const auto j_first = [&] { choice.Add(allowed.lo, std::min(allowed.hi, left)); };
    const auto i_suffix = state_.Suffix(edge.i);
    const auto j_suffix = state_.Suffix(edge.j);
    const Delta i_peak = static_cast<Delta>(state_.Base(edge.i)) + right + roots_[edge.j]->size + j_suffix;
    const Delta j_peak = static_cast<Delta>(state_.Base(edge.j)) - left + roots_[edge.i]->size + i_suffix;
    const bool extend = i_suffix != j_suffix && std::max(i_peak, j_peak) <= zero_floor_;
    if (extend ? i_suffix < j_suffix : Priority(edge.i) < Priority(edge.j)) {
      i_first();
      j_first();
    } else {
      j_first();
      i_first();
    }
  }

  [[nodiscard]] std::optional<Branches> Violation() const {
    std::optional<Branches> selected;
    for (const auto& [idx, window] : hard_) {
      const auto& edge = state_.Get(idx);
      const Delta diff = Difference(edge);
      if (window.Satisfied(diff)) continue;
      const Delta match = (window.left + window.right) / 2;
      const auto allowed = state_.Allowed(edge);
      const bool exact =
          window.exact && allowed.lo <= match && match <= allowed.hi && match % edge.stride == 0;
      const size_t count = exact + (allowed.lo <= window.left) + (allowed.hi >= window.right);
      if (selected && selected->count <= count) continue;
      Branches choice{idx};
      if (exact) choice.Add(match, match);
      Outside(choice, allowed, window.left, window.right);
      selected = choice;
      if (choice.count == 0) break;
    }
    return selected;
  }

  // Overlap is unimodal on the line of relative starts. The minimum over
  // the enclosing interval occurs at an endpoint, even if there are holes
  // inside. The bound is conservative when the endpoint itself is a hole.
  [[nodiscard]] Branches Inspect(ConflictSet& leaf_conflict) {
    leaf_conflict = ConflictSet::All();
    const bool anti_aliasing = goal_ == PlacementGoal::kAntiAliasing;
    uint64_t peak = peak_floor_;
    for (size_t i = 0; i < roots_.size(); ++i) peak = std::max(peak, state_.Base(i) + roots_[i]->size);
    if (best_ && (anti_aliasing ? best_->first == 0 : *best_ <= Score{0, std::max(peak, zero_floor_)})) {
      return {};
    }

    const auto hard = Violation();
    if (hard && !hard->count) {
      state_.Block(hard->edge);
      leaf_conflict = state_.EdgeDeps(hard->edge);
      return {};
    }
    if (hard && !best_) return *hard;

    // Prices are derived from the current fixed point, so undoing a
    // branch cannot leave stale costs. Pricing before the first feasible
    // node is unnecessary, as no incumbent can prune those nodes.
    uint64_t cost = 0;
    uint64_t lower = 0;
    uint64_t largest_gap = 0;
    Branches soft;
    for (const auto& [idx, price] : soft_) {
      const auto& edge = state_.Get(idx);
      const auto allowed = state_.Allowed(edge);
      const auto minimum = std::min(price.Units(allowed.lo), price.Units(allowed.hi));
      // After a zero-cost incumbent, even one priced byte rules out
      // improvement. This includes paid branches queued before that layout.
      if (HasZeroCost() && minimum > 0) {
        leaf_conflict = state_.EdgeDeps(idx);
        return {};
      }
      const auto floor = price.Cost(minimum);
      lower += floor;
      if (best_ && (anti_aliasing ? lower >= best_->first : *best_ <= Score{lower, peak})) return {};
      if (hard) continue;
      const auto actual = price.Units(Difference(edge));
      const auto charge = price.Cost(actual);
      cost += charge;
      if (charge - floor <= largest_gap) continue;
      largest_gap = charge - floor;

      // Split integer overlap at t. First try zero whenever achievable,
      // then bisect positive byte charges. Paying this edge can reduce
      // more expensive overlap elsewhere until the incumbent costs zero.
      const uint64_t t = minimum == 0 ? 0 : minimum + (actual - minimum) / 2;
      const Delta left = price.left + t;
      const Delta right = price.right - t;
      soft = Branches{idx};
      Outside(soft, allowed, left, right);
      if (!HasZeroCost()) soft.Add(std::max(allowed.lo, left + 1), std::min(allowed.hi, right - 1));
    }
    if (hard) return *hard;
    const Score score{cost, peak};
    if (!best_ || (anti_aliasing ? cost < best_->first : score < *best_)) {
      best_ = score;
      offsets_.resize(roots_.size());
      for (size_t i = 0; i < roots_.size(); ++i) offsets_[i] = state_.Base(i);
    }
    return soft;
  }

  PoolId pool_id_;
  PlacementGoal goal_;
  const std::vector<const Buffer*>& roots_;
  Propagator state_;
  uint64_t peak_floor_ = 0;
  uint64_t zero_floor_ = 0;
  std::vector<Delta> root_pressure_;
  std::vector<Hard> hard_;
  std::vector<Soft> soft_;
  std::vector<Frame> stack_;
  std::optional<Score> best_;
  std::vector<uint64_t> offsets_;
  bool complete_ = false;
  bool constructive_tried_ = false;
};

[[nodiscard]] bool LargerRoot(const DsaProblem& problem, size_t a, size_t b) {
  const auto& first = problem.buffers[a];
  const auto& second = problem.buffers[b];
  return first.size != second.size ? first.size > second.size : first.id < second.id;
}

// Seek a large pairwise-separated clique inside `active` when some
// active pairs are marked non_interfering. Buffers with zero active
// non_interfering neighbors belong to every maximal clique.
[[nodiscard]] std::pair<std::vector<BufferId>, Wide> FindActiveCapacityClique(
    const DsaProblem& problem, const std::set<size_t>& active,
    const std::vector<std::unordered_set<size_t>>& ni_adj) {
  std::vector<size_t> mandatory;
  std::vector<size_t> branched;
  Wide base_bytes = 0;
  for (const size_t node : active) {
    bool has_active_ni = false;
    for (const size_t other : ni_adj[node]) {
      if (active.count(other) != 0) {
        has_active_ni = true;
        break;
      }
    }
    if (has_active_ni) {
      branched.push_back(node);
    } else {
      mandatory.push_back(node);
      base_bytes += problem.buffers[node].size;
    }
  }

  std::sort(branched.begin(), branched.end(),
            [&](size_t lhs, size_t rhs) { return LargerRoot(problem, lhs, rhs); });

  constexpr size_t kMaxSeeds = 32;
  const size_t seed_limit = std::min(branched.size(), kMaxSeeds);
  std::vector<size_t> best_nodes = mandatory;
  Wide best_bytes = base_bytes;
  for (size_t seed_idx = 0; seed_idx < seed_limit; ++seed_idx) {
    std::vector<size_t> clique;
    clique.reserve(mandatory.size() + branched.size());
    clique.push_back(branched[seed_idx]);
    Wide total = base_bytes;
    total += problem.buffers[branched[seed_idx]].size;

    for (const size_t candidate : branched) {
      if (candidate == branched[seed_idx]) continue;
      bool compatible = true;
      for (const size_t member : clique) {
        if (ni_adj[candidate].count(member) != 0) {
          compatible = false;
          break;
        }
      }
      if (!compatible) continue;
      clique.push_back(candidate);
      total += problem.buffers[candidate].size;
    }
    if (total > best_bytes) {
      best_bytes = total;
      best_nodes = mandatory;
      best_nodes.insert(best_nodes.end(), clique.begin(), clique.end());
    }
  }

  std::vector<BufferId> witness;
  witness.reserve(best_nodes.size());
  for (const size_t node : best_nodes) witness.push_back(problem.buffers[node].id);
  std::sort(witness.begin(), witness.end());
  return {std::move(witness), best_bytes};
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
    if (buffer.capacity_lifetimes) {
      const auto& intervals = *buffer.capacity_lifetimes;
      for (size_t i = 0; i < intervals.size(); ++i) {
        const auto& proof = intervals[i];
        if (proof.begin < buffer.lifetime.begin || proof.begin >= proof.end ||
            proof.end > buffer.lifetime.end) {
          errors.push_back("buffer " + std::to_string(buffer.id) +
                           " has a capacity witness outside its placement lifetime");
          break;
        }
        if (i > 0 && intervals[i - 1].end > proof.begin) {
          errors.push_back("buffer " + std::to_string(buffer.id) +
                           " has unsorted or overlapping capacity witness intervals");
          break;
        }
      }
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
  const auto non_interfering = BuildNonInterferingSet(problem);
  for (const NonInterferingPair& pair : problem.non_interfering) {
    validate_pair(pair.first, pair.second, "non-interfering pair");
  }
  for (const ExactOrDisjoint& pair : problem.exact_or_disjoint) {
    validate_pair(pair.first, pair.second, "exact-or-disjoint pair");
    const auto first = buffers.find(pair.first);
    const auto second = buffers.find(pair.second);
    if (first != buffers.end() && second != buffers.end() && first->second->size != second->second->size) {
      errors.emplace_back("exact-or-disjoint buffers must have equal size");
    }
  }
  for (const auto& pair : problem.same_base_or_disjoint) {
    validate_pair(pair.first, pair.second, "same-base-or-disjoint pair");
  }
  const auto validate_window = [&](BufferId id, ByteWindow window) {
    const auto buffer = buffers.find(id);
    if (buffer == buffers.end()) return;  // Reported by validate_pair.
    const uint64_t size = buffer->second->size;
    if (window.size == 0 || window.offset > size || window.size > size - window.offset) {
      errors.push_back("buffer " + std::to_string(id) + " has an empty or out-of-range operand window");
    }
  };
  for (const auto& pair : problem.window_constraints) {
    validate_pair(pair.first, pair.second, "window constraint");
    validate_window(pair.first, pair.first_window);
    validate_window(pair.second, pair.second_window);
    if (pair.rule == WindowRule::kExactOrDisjoint) {
      if (pair.first_window.size != pair.second_window.size) {
        errors.emplace_back("exact-or-disjoint windows must have equal size");
      }
    } else if (pair.rule != WindowRule::kDisjoint) {
      errors.emplace_back("unknown window constraint rule");
    }
  }
  uint64_t total_penalty_weight = 0;
  for (const ReusePenalty& penalty : problem.reuse_penalties) {
    validate_pair(penalty.first, penalty.second, "reuse penalty");
    const auto first = buffers.find(penalty.first);
    const auto second = buffers.find(penalty.second);
    if (first == buffers.end() || second == buffers.end()) continue;
    if (BuffersLifetimeConflict(*first->second, *second->second, non_interfering)) {
      errors.emplace_back("reuse penalty endpoints must have lifetime-compatible buffers");
    }
    if (penalty.per_byte && !penalty.windows.empty()) {
      errors.emplace_back("per-byte reuse penalties require whole buffers");
    }
    for (const auto& window : penalty.windows) {
      if (window.first.begin >= window.first.end || window.first.end > first->second->size ||
          window.second.begin >= window.second.end || window.second.end > second->second->size) {
        errors.emplace_back("reuse penalty has an empty or out-of-range window");
      }
    }
    // Bound the entire objective before multiplying a byte price. A window
    // constraint can permit overlap outside the operation's own slice.
    const auto units = penalty.per_byte ? std::min(first->second->size, second->second->size) : 1;
    const auto charge = static_cast<Wide>(units) * penalty.weight;
    if (charge > std::numeric_limits<uint64_t>::max() - total_penalty_weight) {
      errors.emplace_back("total reuse-penalty weight exceeds uint64");
    } else {
      total_penalty_weight += static_cast<uint64_t>(charge);
    }
  }
  return errors;
}

CapacityCheckResult CheckCapacity(const DsaProblem& problem) {
  CapacityCheckResult result;
  result.diagnostics = ValidateProblem(problem);
  if (!result.diagnostics.empty()) return result;

  const size_t count = problem.buffers.size();
  const auto node_by_buffer = BufferIndices(problem);

  std::unordered_map<PoolId, uint64_t> available_by_pool;
  available_by_pool.reserve(problem.pools.size());
  for (const Pool& pool : problem.pools) {
    const uint64_t reserved = ReservedUnionBytes(pool);
    available_by_pool.emplace(pool.id, pool.capacity > reserved ? pool.capacity - reserved : 0);
  }

  std::set<NodePair> separation_pairs;
  for (const Separation& sep : problem.separations) {
    separation_pairs.insert(CanonicalPair(node_by_buffer.at(sep.first), node_by_buffer.at(sep.second)));
  }

  // Explicit separations always take precedence over non_interfering.
  std::vector<std::unordered_set<size_t>> ni_adj(count);
  for (const NonInterferingPair& pair : problem.non_interfering) {
    const size_t first = node_by_buffer.at(pair.first);
    const size_t second = node_by_buffer.at(pair.second);
    if (separation_pairs.count(CanonicalPair(first, second)) != 0) continue;
    ni_adj[first].insert(second);
    ni_adj[second].insert(first);
  }

  std::map<std::pair<PoolId, std::vector<BufferId>>, size_t> seen;
  const auto record = [&](PoolId pool, CapacityWitnessKind kind, Interval window, std::vector<BufferId> ids,
                          Wide required, uint64_t available) {
    if (required > std::numeric_limits<uint64_t>::max()) {
      result.diagnostics.push_back("pool " + std::to_string(pool) + " capacity witness exceeds uint64");
      return;
    }
    auto [it, inserted] = seen.try_emplace({pool, ids}, result.violations.size());
    if (inserted) {
      result.violations.push_back(
          {pool, kind, window, std::move(ids), static_cast<uint64_t>(required), available});
      return;
    }
    auto& existing = result.violations[it->second];
    if (existing.kind == CapacityWitnessKind::kActiveWindow && kind == CapacityWitnessKind::kActiveWindow &&
        existing.window.end == window.begin) {
      existing.window.end = window.end;
    }
  };

  std::vector<uint8_t> single_overflow(count, 0);
  std::map<PoolId, std::vector<size_t>> nodes_by_pool;
  for (size_t i = 0; i < count; ++i) {
    const Buffer& buffer = problem.buffers[i];
    const uint64_t available = available_by_pool.at(buffer.pool);
    if (buffer.size > available) {
      single_overflow[i] = 1;
      record(buffer.pool, CapacityWitnessKind::kSingleRoot, buffer.lifetime, {buffer.id}, buffer.size,
             available);
    } else {
      nodes_by_pool[buffer.pool].push_back(i);
    }
  }

  // Sweep active intervals per pool, processing ends before starts at equal ticks.
  struct Event {
    int64_t tick = 0;
    bool is_start = false;
    size_t node = 0;
  };
  for (const Pool& pool : problem.pools) {
    const auto pool_nodes = nodes_by_pool.find(pool.id);
    if (pool_nodes == nodes_by_pool.end() || pool_nodes->second.empty()) continue;
    const uint64_t available = available_by_pool.at(pool.id);

    std::vector<Event> events;
    events.reserve(pool_nodes->second.size() * 2);
    for (const size_t node : pool_nodes->second) {
      const auto& root = problem.buffers[node];
      if (root.capacity_lifetimes) {
        for (const auto& life : *root.capacity_lifetimes) {
          events.push_back({life.begin, true, node});
          events.push_back({life.end, false, node});
        }
      } else {
        events.push_back({root.lifetime.begin, true, node});
        events.push_back({root.lifetime.end, false, node});
      }
    }
    std::sort(events.begin(), events.end(), [&](const Event& lhs, const Event& rhs) {
      return std::tie(lhs.tick, lhs.is_start, problem.buffers[lhs.node].id) <
             std::tie(rhs.tick, rhs.is_start, problem.buffers[rhs.node].id);
    });

    std::set<size_t> active;
    // At most UINT32_MAX+1 roots. Wide sums stay exact across removals.
    Wide active_bytes = 0;
    size_t active_ni_edges = 0;
    size_t cursor = 0;
    while (cursor < events.size()) {
      const int64_t tick = events[cursor].tick;
      while (cursor < events.size() && events[cursor].tick == tick) {
        const Event& event = events[cursor++];
        if (event.is_start) {
          for (const size_t other : ni_adj[event.node]) {
            if (active.count(other) != 0) ++active_ni_edges;
          }
          active.insert(event.node);
          active_bytes += problem.buffers[event.node].size;
        } else {
          active.erase(event.node);
          active_bytes -= problem.buffers[event.node].size;
          for (const size_t other : ni_adj[event.node]) {
            if (active.count(other) != 0) --active_ni_edges;
          }
        }
      }
      if (cursor >= events.size() || active_bytes <= available) continue;
      const int64_t next_tick = events[cursor].tick;
      if (next_tick <= tick) continue;

      if (active_ni_edges == 0) {
        std::vector<BufferId> witness;
        witness.reserve(active.size());
        for (const size_t node : active) witness.push_back(problem.buffers[node].id);
        std::sort(witness.begin(), witness.end());
        record(pool.id, CapacityWitnessKind::kActiveWindow, {tick, next_tick}, std::move(witness),
               active_bytes, available);
      } else {
        auto [witness, required] = FindActiveCapacityClique(problem, active, ni_adj);
        if (required > available) {
          record(pool.id, CapacityWitnessKind::kActiveWindow, {tick, next_tick}, std::move(witness), required,
                 available);
        }
      }
    }
  }

  // Check cliques forced pairwise separate solely by explicit separations
  // (including buffers whose lifetimes do not overlap).
  if (!separation_pairs.empty()) {
    std::vector<std::unordered_set<size_t>> sep_adj(count);
    for (const auto& [first, second] : separation_pairs) {
      if (single_overflow[first] || single_overflow[second]) continue;
      sep_adj[first].insert(second);
      sep_adj[second].insert(first);
    }
    // Seed once per root, rather than re-sorting and expanding its
    // entire neighborhood for each incident edge. Worst-case work is
    // O(sum(degree^2)), and sparse neighborhoods usually pass the bound.
    for (size_t seed = 0; seed < count; ++seed) {
      const auto& neighbors = sep_adj[seed];
      if (neighbors.empty()) continue;
      const PoolId pool = problem.buffers[seed].pool;
      const uint64_t available = available_by_pool.at(pool);
      Wide bound = problem.buffers[seed].size;
      for (const auto other : neighbors) bound += problem.buffers[other].size;
      if (bound <= available) continue;

      std::vector<size_t> candidates(neighbors.begin(), neighbors.end());
      std::sort(candidates.begin(), candidates.end(),
                [&](size_t a, size_t b) { return LargerRoot(problem, a, b); });
      std::vector<size_t> clique{seed};
      Wide total = problem.buffers[seed].size;
      for (const auto candidate : candidates) {
        // Common neighbors do not imply a clique. Require every edge.
        const auto separated = [&](size_t member) { return sep_adj[candidate].count(member) != 0; };
        if (!std::all_of(clique.begin(), clique.end(), separated)) continue;
        clique.push_back(candidate);
        total += problem.buffers[candidate].size;
      }
      if (total <= available) continue;
      std::vector<BufferId> witness;
      witness.reserve(clique.size());
      for (const size_t node : clique) witness.push_back(problem.buffers[node].id);
      std::sort(witness.begin(), witness.end());
      record(pool, CapacityWitnessKind::kHardSeparation, {}, std::move(witness), total, available);
    }
  }

  return result;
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

  const auto non_interfering = BuildNonInterferingSet(problem);
  std::set<std::pair<BufferId, BufferId>> separations;
  for (const Separation& separation : problem.separations) {
    separations.insert(CanonicalBufferPair(separation.first, separation.second));
  }
  for (size_t first = 0; first < problem.buffers.size(); ++first) {
    for (size_t second = first + 1; second < problem.buffers.size(); ++second) {
      const Buffer& first_buffer = problem.buffers[first];
      const Buffer& second_buffer = problem.buffers[second];
      if (first_buffer.pool != second_buffer.pool) continue;
      const bool conflict = BuffersLifetimeConflict(first_buffer, second_buffer, non_interfering) ||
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
  // Check the actual byte ranges independently of the search's difference constraints.
  const auto check_overlap = [&](const auto& pair, const std::string& kind) {
    const auto* first = solution.Find(pair.first);
    const auto* second = solution.Find(pair.second);
    if (first && second && *first != *second &&
        RangesOverlap(*first, buffers.at(pair.first)->size, *second, buffers.at(pair.second)->size)) {
      errors.push_back(kind + " buffers " + std::to_string(pair.first) + "," + std::to_string(pair.second) +
                       " partially overlap in address");
    }
  };
  for (const auto& pair : problem.exact_or_disjoint) check_overlap(pair, "exact-or-disjoint");
  for (const auto& pair : problem.same_base_or_disjoint) check_overlap(pair, "same-base-or-disjoint");
  for (const auto& pair : problem.window_constraints) {
    const auto* first = solution.Find(pair.first);
    const auto* second = solution.Find(pair.second);
    if (!first || !second || AddOverflows(*first, pair.first_window.offset) ||
        AddOverflows(*second, pair.second_window.offset)) {
      continue;  // Missing or overflowing roots were diagnosed above.
    }
    const auto a = *first + pair.first_window.offset;
    const auto b = *second + pair.second_window.offset;
    if (pair.rule == WindowRule::kExactOrDisjoint && a == b) continue;
    if (RangesOverlap(a, pair.first_window.size, b, pair.second_window.size)) {
      errors.push_back("operand windows of buffers " + std::to_string(pair.first) + "," +
                       std::to_string(pair.second) + " overlap in address");
    }
  }
  return errors;
}

std::vector<uint64_t> EvaluateReusePenaltyContributions(const DsaProblem& problem,
                                                        const DsaSolution& solution) {
  const auto buffers = BuffersById(problem);
  const auto non_interfering = BuildNonInterferingSet(problem);
  std::vector<uint64_t> charges(problem.reuse_penalties.size());
  for (size_t i = 0; i < charges.size(); ++i) {
    const auto& penalty = problem.reuse_penalties[i];
    const Buffer* first = buffers.count(penalty.first) ? buffers.at(penalty.first) : nullptr;
    const Buffer* second = buffers.count(penalty.second) ? buffers.at(penalty.second) : nullptr;
    const uint64_t* first_offset = solution.Find(penalty.first);
    const uint64_t* second_offset = solution.Find(penalty.second);
    if (first == nullptr || second == nullptr || first_offset == nullptr || second_offset == nullptr ||
        first->pool != second->pool || BuffersLifetimeConflict(*first, *second, non_interfering)) {
      continue;
    }
    const auto overlap = OverlapBytes(*first_offset, first->size, *second_offset, second->size);
    if (!overlap) continue;
    // Verify using translated byte ranges independently of the search.
    if (!penalty.windows.empty() &&
        !std::any_of(penalty.windows.begin(), penalty.windows.end(), [&](const PairedReuseWindow& window) {
          return *first_offset + window.first.begin < *second_offset + window.second.end &&
                 *second_offset + window.second.begin < *first_offset + window.first.end;
        })) {
      continue;
    }
    const auto units = penalty.per_byte ? overlap : 1;
    charges[i] = SaturatingAdd(0, static_cast<Wide>(units) * penalty.weight);
  }
  return charges;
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

  for (const auto charge : EvaluateReusePenaltyContributions(problem, solution)) {
    objective.reuse_cost = SaturatingAdd(objective.reuse_cost, charge);
  }
  return objective;
}

DsaProblem RelaxSeparationsToPenalties(const DsaProblem& problem, const std::vector<Separation>& relaxable,
                                       uint64_t weight) {
  DsaProblem relaxed = problem;
  const auto buffers = BuffersById(problem);
  const auto non_interfering = BuildNonInterferingSet(problem);
  std::map<std::pair<BufferId, BufferId>, std::optional<size_t>> selected;
  for (const Separation& separation : relaxable) {
    selected.try_emplace(CanonicalBufferPair(separation.first, separation.second));
  }
  relaxed.separations.erase(
      std::remove_if(relaxed.separations.begin(), relaxed.separations.end(),
                     [&selected](const Separation& separation) {
                       return selected.count(CanonicalBufferPair(separation.first, separation.second)) != 0;
                     }),
      relaxed.separations.end());

  if (weight == 0 || selected.empty()) return relaxed;
  // Keep the first matching flat charge for each pair in one scan. Its index
  // preserves contribution order even when appending new records reallocates the vector.
  auto& prices = relaxed.reuse_penalties;
  for (size_t i = 0; i < prices.size(); ++i) {
    const auto& price = prices[i];
    if (price.per_byte || !price.windows.empty()) continue;
    auto it = selected.find(CanonicalBufferPair(price.first, price.second));
    if (it != selected.end() && !it->second) it->second = i;
  }
  for (const auto& [pair, index] : selected) {
    const auto first = buffers.find(pair.first);
    const auto second = buffers.find(pair.second);
    // Lifetime-conflicting buffers remain hard through ordinary DSA
    // interference even after a redundant typed separation is removed. They
    // cannot activate a legal-reuse penalty.
    if (first == buffers.end() || second == buffers.end() ||
        BuffersLifetimeConflict(*first->second, *second->second, non_interfering)) {
      continue;
    }
    if (index && !AddOverflows(prices[*index].weight, weight)) {
      prices[*index].weight += weight;
    } else {
      prices.push_back({pair.first, pair.second, weight});
    }
  }
  return relaxed;
}

std::optional<std::map<PoolId, uint64_t>> EstimateUnboundedPoolPeaks(const DsaProblem& problem) {
  if (!ValidateProblem(problem).empty()) return std::nullopt;
  DsaProblem unbounded = problem;
  for (Pool& pool : unbounded.pools) pool.capacity = std::numeric_limits<uint64_t>::max();
  // Ranking overflow is a peak-only question. Charging for overlap here
  // would encourage spreading buffers arbitrarily far apart.
  unbounded.reuse_penalties.clear();
  auto result = Solve(unbounded, {512, 8192});
  if (!result.solution) return std::nullopt;
  return std::move(result.objective.peak_by_pool);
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

const char* StopReasonName(StopReason reason) {
  switch (reason) {
    case StopReason::kOptimal:
      return "Optimal";
    case StopReason::kProvenInfeasible:
      return "ProvenInfeasible";
    case StopReason::kSearchExhausted:
      return "SearchExhausted";
    case StopReason::kInvalidProblem:
      return "InvalidProblem";
  }
  return "Unknown";
}

DsaResult Solve(const DsaProblem& problem, SolverOptions options) {
  DsaResult result;
  result.diagnostics = ValidateProblem(problem);
  if (!result.diagnostics.empty()) return result;

  Budget budget{options, result.statistics};
  const bool anti_aliasing = options.goal == PlacementGoal::kAntiAliasing;

  // A successful disjoint placement proves zero reuse cost for this pool.
  // After sorting, N roots may scan O(N + R) gaps each, including alignment
  // holes and gaps between the R reserved ranges.
  DsaSolution layout;
  std::unordered_set<PoolId> disjoint_pools;
  if (anti_aliasing) {
    std::map<PoolId, std::vector<const Buffer*>> roots_by_pool;
    for (const Buffer& buffer : problem.buffers) roots_by_pool[buffer.pool].push_back(&buffer);
    std::unordered_map<PoolId, const Pool*> pool_by_id = PoolsById(problem);
    std::vector<uint64_t> offsets;
    for (const auto& [pool_id, pool_roots] : roots_by_pool) {
      if (pool_roots.empty()) continue;
      if (budget.used.nodes == budget.limits.max_nodes) {
        result.status = SolveStatus::kNoFit;
        result.stop_reason = StopReason::kSearchExhausted;
        for (const Buffer* root : pool_roots) result.blocked_buffers.push_back(root->id);
        result.diagnostics.push_back("pool " + std::to_string(pool_id) + ": " +
                                     StopReasonName(result.stop_reason));
        return result;
      }
      if (TryDisjointPoolPlacement(*pool_by_id.at(pool_id), pool_roots, offsets)) {
        ++budget.used.nodes;
        disjoint_pools.insert(pool_id);
        for (size_t i = 0; i < pool_roots.size(); ++i) {
          layout.offsets.emplace(pool_roots[i]->id, offsets[i]);
        }
      }
    }
  }

  const auto components = Partition(problem, disjoint_pools);
  std::vector<ComponentSearch> searches;
  searches.reserve(components.size());
  constexpr uint64_t kUnlimited = std::numeric_limits<uint64_t>::max();
  constexpr uint64_t kQuantumNodes = 128;
  constexpr uint64_t kQuantumProps = 2048;

  // Stage 1: obtain one legal layout for every independent component before
  // spending optimization budget on any component.
  for (const auto& input : components) {
    auto& search = searches.emplace_back(input, options.goal);
    bool complete = search.Complete();
    if (anti_aliasing && !complete) {
      search.TryConstructiveWarmStart(budget);
      complete = search.Complete();
    }
    if (!search.HasLayout() && !complete) {
      complete = search.RunSlice(budget, SearchGoal::kFeasible, kUnlimited, kUnlimited);
    }
    if (!search.HasLayout()) {
      result.status = SolveStatus::kNoFit;
      result.stop_reason = complete ? StopReason::kProvenInfeasible : StopReason::kSearchExhausted;
      result.blocked_buffers = search.Blocked();
      result.diagnostics.push_back("pool " + std::to_string(search.PoolIdOf()) + ": " +
                                   StopReasonName(result.stop_reason));
      return result;
    }
  }

  result.statistics.first_solution_nodes = result.statistics.nodes;
  result.statistics.first_solution_propagations = result.statistics.propagations;

  // Every component now has a legal incumbent. Minimizing each component's
  // cost (and peak under kMinimizePeak) independently minimizes the global objective.
  const auto has_budget = [&] {
    return budget.used.nodes < budget.limits.max_nodes &&
           budget.used.propagations < budget.limits.max_propagations;
  };

  // Stage 2: prioritize primary reuse_cost reduction across all components
  // via fair round-robin slices so one noisy pool/component never starves
  // another component's ring or stage separation.
  constexpr size_t kWarmStartMinRoots = 7;
  bool any_cost_work = true;
  while (any_cost_work && has_budget()) {
    any_cost_work = false;
    for (auto& search : searches) {
      if (!search.NeedsCostWork()) continue;
      any_cost_work = true;
      if (search.RootCount() >= kWarmStartMinRoots) {
        search.TryConstructiveWarmStart(budget);
        if (!search.NeedsCostWork() || !has_budget()) {
          if (!has_budget()) break;
          continue;
        }
      }
      search.RunSlice(budget, SearchGoal::kZeroCost, kQuantumNodes, kQuantumProps);
      if (!has_budget()) break;
    }
  }

  // Stage 3: spend remaining budget optimizing secondary peak and proving
  // global optimality across all still-open components in round-robin order.
  // Skipped under kAntiAliasing so unused SRAM is never collapsed down to min-peak.
  if (!anti_aliasing) {
    bool any_open = true;
    while (any_open && has_budget()) {
      any_open = false;
      for (auto& search : searches) {
        if (search.Complete()) continue;
        any_open = true;
        search.RunSlice(budget, SearchGoal::kOptimal, kQuantumNodes, kQuantumProps);
        if (!has_budget()) break;
      }
    }
  }

  bool optimal = true;
  for (const auto& search : searches) {
    optimal &= search.Complete();
    search.Append(layout);
  }
  if (anti_aliasing) SpreadPoolsIntoHeadroom(problem, layout, disjoint_pools);
  result.diagnostics = ValidateSolution(problem, layout);
  if (!result.diagnostics.empty()) return result;
  result.status = SolveStatus::kFeasible;
  result.stop_reason = optimal ? StopReason::kOptimal : StopReason::kSearchExhausted;
  result.objective = EvaluateObjective(problem, layout);
  result.solution = std::move(layout);
  return result;
}

}  // namespace dsa
}  // namespace ir
}  // namespace pypto
