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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_DECLARED_ALLOCATION_H_
#define PYPTO_IR_TRANSFORMS_UTILS_DECLARED_ALLOCATION_H_

#include <cstdint>

#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/type.h"

namespace pypto::backend {
class BackendHandler;
}

namespace pypto::ir {
/// The declared-allocation MemRef `type` carries, or null when it carries none.
///
/// `MemRef::is_pinned_` is what tells an author's declaration apart from a
/// compiler allocation: re-parsing a post-allocation dump also puts MemRefs on
/// TileTypes, and those are the compiler's. Keying on an explicit field rather
/// than on "we are standing before InitMemRef" keeps the classification a
/// property of the data, so a dump can be reparsed and re-run without its
/// allocations turning into declared ones.
///
/// Returning the MemRef (not just its base) spares every caller a second,
/// unchecked unwrap of the same optional.
inline MemRefPtr GetDeclaredAlloc(const TypePtr& type) {
  auto tile_type = As<TileType>(type);
  if (!tile_type || !tile_type->memref_.has_value()) return nullptr;
  const auto& memref = *tile_type->memref_;
  if (!memref->base_ || !memref->is_pinned_) return nullptr;
  return memref;
}

/// Total non-shareable Vec storage reserved by declared allocations in this function.
uint64_t DeclaredVecAllocationBytes(const FunctionPtr& func, const backend::BackendHandler* handler);

}  // namespace pypto::ir

#endif  // PYPTO_IR_TRANSFORMS_UTILS_DECLARED_ALLOCATION_H_
