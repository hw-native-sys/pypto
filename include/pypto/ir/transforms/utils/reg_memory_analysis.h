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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_REG_MEMORY_ANALYSIS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_REG_MEMORY_ANALYSIS_H_

#include <set>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"

namespace pypto::ir {
/// Verify register reads after resolving remote writes to their owning kernels.
/// A shared allocation is the unit of cross-core initialization. Instruction
/// ordering and the coverage of individual writes remain the kernel's responsibility.
void VerifyProgramRegMemoryInitialization(const ProgramPtr& program);

/// Check initialized byte intervals after MemRef alias resolution, only for
/// allocations whose Reg accesses and geometry are entirely static. Dynamic
/// allocations pass through without a proof; no Tile valid_shape is modified.
/// Visits the function in execution order and rejects uninitialized static reads.
/// This is a conservative verifier, not an SSA rewrite or runtime bounds check;
/// exhaustive branches retain their common facts; unknown loops add no facts.
/// Allocation roots listed in @p remote_written_bases are written by a peer
/// kernel (e.g. cross-core MemRef targets) and treated as initialized at entry.
void VerifyRegMemoryInitialization(const FunctionPtr& function, const ProgramPtr& program = nullptr,
                                   const std::set<const Var*>& remote_written_bases = {});
}  // namespace pypto::ir
#endif  // PYPTO_IR_TRANSFORMS_UTILS_REG_MEMORY_ANALYSIS_H_
