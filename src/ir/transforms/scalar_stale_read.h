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

#ifndef SRC_IR_TRANSFORMS_SCALAR_STALE_READ_H_
#define SRC_IR_TRANSFORMS_SCALAR_STALE_READ_H_

#include <functional>

#include "pypto/ir/expr.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir::pass {

using AcquireBarrierPredicate = std::function<bool(const CallPtr&)>;

// Check mixed cached / DCACHE_BYPASS scalar GM accesses of one lowered kernel.
// `is_acquire_barrier` identifies communication acquire boundaries (such as
// `system.syncall`, `pld.system.wait`, or GET `pld.system.wait_event`) whose
// subsequent untagged whole-GM acquire `system.cacheinvalid()` clears a
// previously fenced `DCACHE_BYPASS` write.
void VerifyScalarStaleReads(const StmtPtr& body, const AcquireBarrierPredicate& is_acquire_barrier = {});

}  // namespace pypto::ir::pass

#endif  // SRC_IR_TRANSFORMS_SCALAR_STALE_READ_H_
