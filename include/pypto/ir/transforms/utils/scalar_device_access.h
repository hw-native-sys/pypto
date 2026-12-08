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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_SCALAR_DEVICE_ACCESS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_SCALAR_DEVICE_ACCESS_H_

#include "pypto/ir/expr.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/base/visitor.h"

namespace pypto::ir::transform_utils {

// Polling must re-evaluate the condition's load in the scf.while before region.
inline bool ContainsScalarDeviceLoad(const ExprPtr& expr) {
  class Finder : public IRVisitor {
   public:
    void VisitExpr_(const CallPtr& call) override {
      if (IsOp(call, "scalar.ld_dev")) {
        found = true;
      } else {
        IRVisitor::VisitExpr_(call);
      }
    }
    bool found = false;
  };
  Finder finder;
  finder.VisitExpr(expr);
  return finder.found;
}

}  // namespace pypto::ir::transform_utils

#endif  // PYPTO_IR_TRANSFORMS_UTILS_SCALAR_DEVICE_ACCESS_H_
