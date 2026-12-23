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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_RESERVE_BUFFER_UTILS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_RESERVE_BUFFER_UTILS_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/base/visitor.h"

namespace pypto {
namespace ir {

/// Shared `system.reserve_buffer` resolution — the SINGLE source of truth for both AllocateMemoryAddr
/// (which needs each reserve op's resolved base AND the per-space reserved end for address emission) and
/// MemoryReuse (which needs the per-space reserved end as `SpaceFootprint`'s `reserved_start`). Because
/// `reserved_start` is a direct input to the shared `SpaceFootprint` walk, resolving it here — rather than
/// re-deriving it in each pass — keeps the reserved base parity-by-construction, closing the last drift gap.
using ReserveBufferBaseMap = std::unordered_map<const Call*, int64_t>;
using ReservedEndBySpace = std::unordered_map<MemorySpace, uint64_t>;

/// `system.reserve_buffer` lives in the function's cross-core space: Mat for AIC, Vec for AIV/InCore.
inline MemorySpace GetReserveBufferMemorySpace(const FunctionPtr& func) {
  INTERNAL_CHECK(func) << "reserve_buffer resolution requires a valid function";
  switch (func->func_type_) {
    case FunctionType::AIC:
      return MemorySpace::Mat;
    case FunctionType::AIV:
    case FunctionType::InCore:
      return MemorySpace::Vec;
    default:
      INTERNAL_UNREACHABLE_SPAN(func->span_)
          << "cannot resolve reserve_buffer memory space for function '" << func->name_ << "' with type "
          << FunctionTypeToString(func->func_type_);
  }
  return MemorySpace::DDR;
}

struct ReserveBufferInfo {
  const Call* call = nullptr;
  int64_t size = 0;
  int64_t base = -1;
};

class ReserveBufferCollector : public IRVisitor {
 public:
  [[nodiscard]] const std::vector<ReserveBufferInfo>& GetReserveBuffers() const { return reserve_buffers_; }

  void VisitExpr_(const CallPtr& op) override {
    if (IsOp(op, "system.reserve_buffer")) {
      const int size = op->GetKwarg<int>("size", -1);
      const int base = op->GetKwarg<int>("base", -1);
      INTERNAL_CHECK_SPAN(size > 0, op->span_) << "reserve_buffer requires size > 0, got " << size;
      reserve_buffers_.push_back(
          ReserveBufferInfo{op.get(), static_cast<int64_t>(size), static_cast<int64_t>(base)});
    }
    IRVisitor::VisitExpr_(op);
  }

 private:
  std::vector<ReserveBufferInfo> reserve_buffers_;
};

struct ReserveBufferResolution {
  ReserveBufferBaseMap resolved_bases;
  ReservedEndBySpace reserved_end_by_space;
};

/// Resolve reserve_buffer bases (auto-placed ones bump sequentially) and the per-space reserved end.
/// Validates that resolved ranges do not overlap.
inline ReserveBufferResolution ResolveReserveBufferBases(const FunctionPtr& func,
                                                         const MemoryAllocatorPolicy& policy) {
  ReserveBufferResolution resolution;
  if (!func || !func->body_) return resolution;

  ReserveBufferCollector collector;
  collector.VisitStmt(func->body_);
  if (collector.GetReserveBuffers().empty()) return resolution;

  const MemorySpace reserve_space = GetReserveBufferMemorySpace(func);

  // A generated AUTO reservation may precede a user-specified fixed range. Collect all fixed
  // ranges first so placement can skip them without moving any explicit base.
  std::vector<std::pair<uint64_t, uint64_t>> fixed_ranges;
  for (const auto& reserve : collector.GetReserveBuffers()) {
    if (reserve.base < 0) continue;
    const auto base = static_cast<uint64_t>(reserve.base);
    fixed_ranges.emplace_back(base,
                              policy.AlignAddress(base + static_cast<uint64_t>(reserve.size), reserve_space));
  }
  std::sort(fixed_ranges.begin(), fixed_ranges.end());
  for (std::size_t i = 1; i < fixed_ranges.size(); ++i) {
    const auto& prev = fixed_ranges[i - 1];
    const auto& curr = fixed_ranges[i];
    INTERNAL_CHECK_SPAN(prev.second <= curr.first, func->span_)
        << "overlapping reserve_buffer ranges in function '" << func->name_ << "': [" << prev.first << ", "
        << prev.second << ") overlaps with [" << curr.first << ", " << curr.second << ")";
  }

  // Keep the declaration-order cursor so existing placements (including gaps before later fixed
  // ranges) stay unchanged. Each fixed range can be passed at most once as the cursor advances.
  uint64_t next_base = 0;
  auto fixed = fixed_ranges.begin();
  for (const auto& reserve : collector.GetReserveBuffers()) {
    uint64_t base = reserve.base < 0 ? next_base : static_cast<uint64_t>(reserve.base);
    const auto size = static_cast<uint64_t>(reserve.size);
    uint64_t end = policy.AlignAddress(base + size, reserve_space);
    if (reserve.base < 0) {
      while (fixed != fixed_ranges.end() && fixed->first < end) {
        base = std::max(base, fixed->second);
        end = policy.AlignAddress(base + size, reserve_space);
        ++fixed;
      }
    }
    INTERNAL_CHECK_SPAN(base <= static_cast<uint64_t>(std::numeric_limits<int>::max()), func->span_)
        << "resolved reserve_buffer base out of int range in function '" << func->name_ << "': " << base;
    resolution.resolved_bases[reserve.call] = static_cast<int64_t>(base);
    next_base = std::max(next_base, end);
  }

  // MemoryReuse and AllocateMemoryAddr both start normal allocations above the highest reserved end.
  resolution.reserved_end_by_space[reserve_space] = next_base;

  return resolution;
}

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_UTILS_RESERVE_BUFFER_UTILS_H_
