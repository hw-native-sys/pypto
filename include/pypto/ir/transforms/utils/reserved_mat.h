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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_RESERVED_MAT_H_
#define PYPTO_IR_TRANSFORMS_UTILS_RESERVED_MAT_H_

#include <map>
#include <set>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir::cross_core_pipe {

// ExpandMixedKernel's resident_mat rewrite synthesizes a reservation for a
// recognized load/update pattern. These checks also cover explicit reservations
// and are shared by the verifier, memory planners and PTO codegen.

/// Ptr results supplied by the Group, excluded from private allocation plans.
std::set<const Var*> CollectReservedMatBases(const StmtPtr& body);

/// Each used declaration counts once, regardless of descriptor count or SSA copies.
/// Keys and values borrow the input Program's immutable nodes.
using ReservedMatUses = std::map<const Function*, std::set<const Call*>>;
ReservedMatUses ValidateReservedMatBindings(const ProgramPtr& program);

}  // namespace pypto::ir::cross_core_pipe

#endif  // PYPTO_IR_TRANSFORMS_UTILS_RESERVED_MAT_H_
