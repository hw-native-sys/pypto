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
#include <utility>
#include <vector>

#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"

namespace pypto {
namespace ir {

/// The ordering + alignment bump walk shared by AllocateMemoryAddr (to emit each physical buffer's
/// base address) and MemoryReuse (to track the per-space high-water mark). Driving both from one
/// walk guarantees the packer's fit check equals the allocator's realized footprint — the
/// "footprint = allocator" invariant that keeps a capacity-gated reuse decision from separating
/// operands the allocator can't actually place (#1475).
///
/// A space's physical buffers are placed sequentially starting at `reserved_start` (the end of any
/// reserved region). Each buffer of `slot_size` bytes — a base-group sized to its largest member —
/// lands at the current bump position, then the cursor advances to
/// `policy.AlignAddress(base + slot_size, space)`. The high-water mark is the final cursor.
class SpaceFootprint {
 public:
  SpaceFootprint(MemorySpace space, const MemoryAllocatorPolicy& policy, uint64_t reserved_start = 0)
      : space_(space), policy_(&policy), current_addr_(reserved_start) {}

  /// When a space contains over-aligned buffers, visit them first. Within
  /// each alignment, place whole blocks before partial blocks to avoid
  /// padding the final buffer. Size breaks further ties. The same key order
  /// yields the same high-water mark even if buffer names differ.
  /// Preserve the original deterministic order in spaces with no such buffers.
  template <typename Buffer, typename Key>
  static void OrderBuffers(std::vector<Buffer>& buffers, Key key) {
    const bool over_aligned =
        std::any_of(buffers.begin(), buffers.end(), [&](const Buffer& b) { return key(b).first > 1; });
    if (over_aligned) {
      // Preserve the caller's deterministic order for equal placement keys.
      std::vector<std::pair<Buffer, size_t>> ordered;
      ordered.reserve(buffers.size());
      for (size_t i = 0; i < buffers.size(); ++i) ordered.emplace_back(buffers[i], i);
      std::sort(ordered.begin(), ordered.end(), [&](const auto& lhs, const auto& rhs) {
        const auto [lhs_alignment, lhs_size] = key(lhs.first);
        const auto [rhs_alignment, rhs_size] = key(rhs.first);
        if (lhs_alignment != rhs_alignment) return lhs_alignment > rhs_alignment;
        const auto lhs_tail = lhs_size % lhs_alignment;
        const auto rhs_tail = rhs_size % rhs_alignment;
        if (lhs_tail != rhs_tail) return lhs_tail < rhs_tail;
        if (lhs_size != rhs_size) return lhs_size > rhs_size;
        return lhs.second < rhs.second;
      });
      for (size_t i = 0; i < buffers.size(); ++i) buffers[i] = ordered[i].first;
    }
  }

  /// Reserve one physical buffer of `slot_size` bytes. Returns its base address and advances the
  /// high-water mark past it. `slot_size` is the buffer's largest member (a base-group's slot size).
  [[nodiscard]] uint64_t OpenBuffer(uint64_t slot_size, uint64_t alignment = 1) {
    const uint64_t base = (current_addr_ + alignment - 1) & ~(alignment - 1);
    current_addr_ = policy_->AlignAddress(base + slot_size, space_);
    return base;
  }

  /// The realized footprint so far — identical to the address AllocateMemoryAddr bumps to after the
  /// same sequence of buffers. Compare against the space capacity for the reuse fit check.
  [[nodiscard]] uint64_t HighWater() const { return current_addr_; }

 private:
  MemorySpace space_;
  const MemoryAllocatorPolicy* policy_;
  uint64_t current_addr_;
};

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_UTILS_MEMORY_FOOTPRINT_H_
