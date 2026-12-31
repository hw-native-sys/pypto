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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_MEMORY_FOOTPRINT_H_
#define PYPTO_IR_TRANSFORMS_UTILS_MEMORY_FOOTPRINT_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"

namespace pypto {
namespace ir {

/// The ordering + alignment placement model shared by AllocateMemoryAddr (to emit each physical
/// buffer's base address) and MemoryReuse (to track the per-space high-water mark). Driving both
/// from one model guarantees the packer's fit check equals the allocator's realized footprint — the
/// "footprint = allocator" invariant (#1475).
///
/// Reserve fixed intervals first, then open movable buffers in OrderBuffers order. Without
/// reservations this is a bump cursor. With reservations, use the first aligned gap that fits.
class SpaceFootprint {
 public:
  SpaceFootprint(MemorySpace space, const MemoryAllocatorPolicy& policy) : space_(space), policy_(&policy) {}

  struct BufferPlacement {
    size_t index;
    uint64_t alignment;
    uint64_t size;
  };

  /// When a space contains over-aligned buffers, visit them first. Within
  /// each alignment, place whole blocks before partial blocks to avoid
  /// padding the final buffer. Size breaks further ties. The same key order
  /// yields the same high-water mark even if buffer names differ.
  /// Preserve the original deterministic order in spaces with no such buffers.
  template <typename Buffer, typename Key>
  static std::vector<BufferPlacement> OrderBuffers(const std::vector<Buffer>& buffers, Key key) {
    std::vector<BufferPlacement> ordered;
    ordered.reserve(buffers.size());
    bool over_aligned = false;
    for (size_t i = 0; i < buffers.size(); ++i) {
      // Computing the key can scan every member of a shared physical buffer.
      const auto [alignment, size] = key(buffers[i]);
      ordered.push_back({i, alignment, size});
      over_aligned |= alignment > 1;
    }
    if (over_aligned) {
      std::sort(ordered.begin(), ordered.end(), [](const BufferPlacement& lhs, const BufferPlacement& rhs) {
        if (lhs.alignment != rhs.alignment) return lhs.alignment > rhs.alignment;
        const auto lhs_tail = lhs.size % lhs.alignment;
        const auto rhs_tail = rhs.size % rhs.alignment;
        if (lhs_tail != rhs_tail) return lhs_tail < rhs_tail;
        if (lhs.size != rhs.size) return lhs.size > rhs.size;
        return lhs.index < rhs.index;
      });
    }
    return ordered;
  }

  /// Reserve a fixed aligned half-open interval `[base, AlignAddress(base + size, space))`.
  /// Returns false if `base` is misaligned, overflows, or overlaps a previous reservation.
  [[nodiscard]] bool ReserveFixed(uint64_t base, uint64_t size) {
    if (policy_->AlignAddress(base, space_) != base) return false;
    if (size > std::numeric_limits<uint64_t>::max() - base) return false;
    const uint64_t end = policy_->AlignAddress(base + size, space_);
    if (end < base + size) return false;
    if (end == base) return true;

    if (free_.empty()) free_.emplace(std::numeric_limits<uint64_t>::max(), high_water_);
    auto gap = free_.upper_bound(base);
    if (gap == free_.end() || gap->second > base || end > gap->first) return false;
    Take(gap, base, end);
    fixed_bytes_ += end - base;
    indexed_alignment_ = 0;
    return true;
  }

  /// Place one movable physical buffer and return its aligned base.
  [[nodiscard]] uint64_t OpenBuffer(uint64_t slot_size, uint64_t alignment = 1) {
    const uint64_t align = std::max<uint64_t>(1, alignment);
    const uint64_t bytes = policy_->AlignAddress(slot_size, space_);
    CHECK(bytes >= slot_size) << "Aligned buffer size overflow";
    if (free_.empty()) {
      const uint64_t base = Align(high_water_, align);
      CHECK(bytes <= std::numeric_limits<uint64_t>::max() - base) << "Buffer address overflow";
      high_water_ = base + bytes;
      return base;
    }

    if (align != indexed_alignment_) IndexGaps(align);
    CHECK(max_free_[1] >= bytes) << "Buffer address overflow";
    const size_t leaves = max_free_.size() / 2;
    size_t node = 1;
    while (node < leaves) {
      node *= 2;
      if (max_free_[node] < bytes) ++node;
    }
    auto gap = free_.find(ends_[node - leaves]);
    const uint64_t base = Align(gap->second, align);
    Take(gap, base, base + bytes);
    max_free_[node] = Available(*gap);
    while ((node /= 2) != 0) Update(node);
    return base;
  }

  /// The realized footprint so far — identical to the highest aligned end address reached.
  [[nodiscard]] uint64_t HighWater() const { return high_water_; }

  /// Sum of aligned bytes consumed by `ReserveFixed` calls in this space.
  [[nodiscard]] uint64_t FixedBytes() const { return fixed_bytes_; }

 private:
  // Key a gap [lo, hi) by hi so taking its aligned front leaves the suffix in place.
  using Gaps = std::map<uint64_t, uint64_t>;

  static uint64_t Align(uint64_t value, uint64_t alignment) {
    CHECK(alignment - 1 <= std::numeric_limits<uint64_t>::max() - value) << "Buffer alignment overflow";
    return (value + alignment - 1) & ~(alignment - 1);
  }

  void Take(Gaps::iterator gap, uint64_t base, uint64_t end) {
    if (gap->second < base) free_.emplace_hint(gap, base, gap->second);
    gap->second = end;
    high_water_ = std::max(high_water_, end);
  }

  [[nodiscard]] uint64_t Available(const Gaps::value_type& gap) const {
    const auto base = Align(gap.second, indexed_alignment_);
    return gap.first > base ? gap.first - base : 0;
  }

  void Update(size_t node) { max_free_[node] = std::max(max_free_[2 * node], max_free_[2 * node + 1]); }

  // A skipped prefix cannot fit another buffer of this alignment. Include it on the
  // next (smaller) power-of-two alignment. Each phase builds a linear-size max tree
  // once, then finds and updates the leftmost fitting gap in logarithmic time.
  void IndexGaps(uint64_t alignment) {
    indexed_alignment_ = alignment;
    size_t leaves = 1;
    while (leaves < free_.size()) leaves *= 2;
    max_free_.assign(leaves * 2, 0);
    ends_.clear();
    for (const auto& gap : free_) {
      max_free_[leaves + ends_.size()] = Available(gap);
      ends_.push_back(gap.first);
    }
    for (size_t i = leaves - 1; i > 0; --i) Update(i);
  }

  MemorySpace space_;
  const MemoryAllocatorPolicy* policy_;
  Gaps free_;
  uint64_t indexed_alignment_ = 0;
  std::vector<uint64_t> ends_;
  std::vector<uint64_t> max_free_;
  uint64_t high_water_ = 0;
  uint64_t fixed_bytes_ = 0;
};

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_UTILS_MEMORY_FOOTPRINT_H_
