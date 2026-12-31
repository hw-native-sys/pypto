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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_CROSS_CORE_MEMREF_UTILS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_CROSS_CORE_MEMREF_UTILS_H_

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <utility>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/memref_utils.h"

namespace pypto::ir {

/// Single source of truth for A5 physical SRAM ownership of on-chip spaces.
///
/// Returns the kernel type that physically owns and allocates @p space, or
/// `std::nullopt` for spaces that do not belong to either core's SRAM pool
/// (`DDR`, `ScalarLocal`, or unknown values).
[[nodiscard]] inline std::optional<FunctionType> OwnerKernelType(MemorySpace space) {
  switch (space) {
    case MemorySpace::Mat:
    case MemorySpace::Left:
    case MemorySpace::Right:
    case MemorySpace::Acc:
    case MemorySpace::Bias:
    case MemorySpace::LeftScale:
    case MemorySpace::RightScale:
    case MemorySpace::Scaling:
      return FunctionType::AIC;
    case MemorySpace::Vec:
      return FunctionType::AIV;
    case MemorySpace::DDR:
    case MemorySpace::ScalarLocal:
    default:
      return std::nullopt;
  }
}

/// Whether @p space may be shared across sibling AIC/AIV kernels via a
/// `pl.MemRef(..., scope=MemRefScope.Group)` declaration on A5.
/// Only L1 (`Mat`) and UB (`Vec`) support cross-core visibility.
[[nodiscard]] inline bool IsCrossCoreShareableSpace(MemorySpace space) {
  return space == MemorySpace::Mat || space == MemorySpace::Vec;
}

/// Minimum base-address / slot-stride alignment required for a cross-core
/// allocation in @p space.
///
/// L1 (`Mat`) cross-core accesses require 512 B fractal/FIXPIPE alignment
/// (`kCubeOperandAlignment`), even though `DefaultMemoryAllocatorPolicy` only
/// aligns ordinary `Mat` buffers to 32 B. UB (`Vec`) stays at policy alignment
/// (32 B) so tight UB budgets (e.g. `o_proj`) do not OOM.
[[nodiscard]] inline uint64_t CrossCoreBaseAlignment(MemorySpace space) {
  return space == MemorySpace::Mat ? kCubeOperandAlignment : uint64_t{1};
}

/// Whether @p func_type references @p space remotely (i.e. across the AIC/AIV
/// boundary rather than in its own physical SRAM).
///
/// Explicitly false for `FunctionType::InCore`: an unsplit mixed kernel has no
/// peer-core boundary yet, so neither `Mat` nor `Vec` is unowned there.
[[nodiscard]] inline bool IsUnownedOnChipSpace(FunctionType func_type, MemorySpace space) {
  return (func_type == FunctionType::AIV && space == MemorySpace::Mat) ||
         (func_type == FunctionType::AIC && space == MemorySpace::Vec);
}

/// Return the required owner when this kernel attempts to allocate a private
/// space on the other core. Shared Mat and Vec are checked at Group resolution.
[[nodiscard]] inline std::optional<FunctionType> ForeignPrivateOwner(FunctionType kernel, MemorySpace space) {
  if (kernel != FunctionType::AIC && kernel != FunctionType::AIV) return std::nullopt;
  if (IsCrossCoreShareableSpace(space)) return std::nullopt;
  auto owner = OwnerKernelType(space);
  return owner == kernel ? std::nullopt : owner;
}

/// Build the canonical cross-core allocation identifier shared by matching
/// owner and remote `tile.alloc` statements in a `pl.group`.
[[nodiscard]] inline std::string BuildSharedMemRefId(const std::string& group_name,
                                                     const std::string& base_name) {
  return group_name + "::" + base_name;
}

/// Collect base Ptrs of non-remote cross-core `Mat` (L1) allocations.
/// Shared by `MemoryReuse` (capacity fitting) and `AllocateMemoryAddr`
/// (placement) so both assign the exact same 512 B base alignment.
[[nodiscard]] inline std::set<const Var*> CollectSharedMatOwnerBases(const StmtPtr& body) {
  class Collector : public IRVisitor {
   public:
    std::set<const Var*> bases;
    void VisitStmt_(const AssignStmtPtr& stmt) override {
      if (GetSharedAllocId(stmt) && !IsRemoteAllocStmt(stmt)) {
        auto [assign, call] = MatchAllocStmt(stmt);
        if (call && !call->args_.empty() && assign && assign->var_) {
          if (auto space = As<ConstInt>(call->args_[0]);
              space && static_cast<MemorySpace>(space->value_) == MemorySpace::Mat) {
            bases.insert(assign->var_.get());
          }
        }
      }
      IRVisitor::VisitStmt_(stmt);
    }
  } collector;
  if (body) collector.VisitStmt(body);
  return std::move(collector.bases);
}

}  // namespace pypto::ir

#endif  // PYPTO_IR_TRANSFORMS_UTILS_CROSS_CORE_MEMREF_UTILS_H_
