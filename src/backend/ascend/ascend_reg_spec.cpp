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

#include "pypto/backend/ascend/ascend_reg_spec.h"

#include "pypto/core/dtype.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

bool AscendRegSpec::SupportsRegType(const ir::RegType& type) const {
  if (type.GetRegKind() == ir::RegKind::UReg) return true;
  if (type.GetShape() <= 0) return false;
  const auto dtype = type.GetDType();
  if (type.GetRegKind() == ir::RegKind::MaskReg) return dtype == DataType::BOOL;
  return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32 ||
         dtype.IsPackedFp4() || dtype == DataType::FP8E4M3FN || dtype == DataType::FP8E5M2 ||
         dtype == DataType::FP8E8M0 || dtype == DataType::HF8 || dtype == DataType::INT8 ||
         dtype == DataType::UINT8 || dtype == DataType::INT16 || dtype == DataType::UINT16 ||
         dtype == DataType::INT32 || dtype == DataType::UINT32;
}

const AscendRegSpec& GetAscend950RegSpec() {
  static const AscendRegSpec spec{};
  return spec;
}

}  // namespace pypto::backend
