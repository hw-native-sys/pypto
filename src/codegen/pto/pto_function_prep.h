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

#ifndef SRC_CODEGEN_PTO_PTO_FUNCTION_PREP_H_
#define SRC_CODEGEN_PTO_PTO_FUNCTION_PREP_H_

#include <map>
#include <set>
#include <string>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"

namespace pypto::codegen {

// Check SIMT arguments and peer writebacks before allocation erases Tile view provenance.
void CheckTileProvenance(const ir::StmtPtr& body);

// Keys refer to Vars in the function being emitted.
struct MxScaleBindingPlan {
  std::map<const ir::Var*, ir::VarPtr> scale_payloads;
  std::set<const ir::Var*> scale_subview_data;
};

// Resolve MX consumer pairs and validate their storage before emitting scale writes.
MxScaleBindingPlan PrepareMxScaleBindings(const ir::FunctionPtr& func, bool emit_tile_addr);

// Index hardware destinations by tuple Var and element position.
std::map<const ir::Var*, std::vector<ir::VarPtr>> CollectTupleConsumers(const ir::StmtPtr& body,
                                                                        const ir::ProgramPtr& program);

// Attribute valid_shape symbols without a trailing shape argument to their declaring parameter.
std::map<const ir::Var*, std::string> CollectUnboundValidShapeSymbols(
    const ir::FunctionPtr& func, const std::vector<ir::VarPtr>& dyn_vars);

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_PTO_FUNCTION_PREP_H_
