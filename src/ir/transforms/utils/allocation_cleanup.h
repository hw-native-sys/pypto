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

#ifndef SRC_IR_TRANSFORMS_UTILS_ALLOCATION_CLEANUP_H_
#define SRC_IR_TRANSFORMS_UTILS_ALLOCATION_CLEANUP_H_

#include <set>

#include "pypto/ir/expr.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir::allocation_cleanup {

/// Strip transient pipeline membership and diagnostic origins after planning.
StmtPtr StripPipelineMembership(const StmtPtr& body);

/// Filter unused tile and tensor allocations from the top-level statement sequence.
StmtPtr RemoveUnusedAllocStatements(const StmtPtr& body, const std::set<const Var*>& used_bases);

}  // namespace pypto::ir::allocation_cleanup
#endif  // SRC_IR_TRANSFORMS_UTILS_ALLOCATION_CLEANUP_H_
