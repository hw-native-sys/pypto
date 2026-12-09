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

#ifndef PYPTO_BACKEND_COMMON_CAPABILITY_H_
#define PYPTO_BACKEND_COMMON_CAPABILITY_H_

#include <string>
#include <string_view>

namespace pypto::backend {

/// An open identifier owned by the IR dialect or a backend family.
struct BackendCapability {
  std::string id;
  std::string summary;
  std::string note;
};

namespace ir_capabilities {
inline constexpr std::string_view kRegScope = "ir.reg_scope";
inline constexpr std::string_view kSimtScope = "ir.simt_scope";
inline constexpr std::string_view kMxQuant = "ir.mx_quant";
inline constexpr std::string_view kPackedFp4Incore = "ir.packed_fp4";
inline constexpr std::string_view kMatmulTf32 = "ir.matmul_tf32";
inline constexpr std::string_view kMatmulFp8 = "ir.matmul_fp8";
inline constexpr std::string_view kRowQuant = "ir.row_quant";
inline constexpr std::string_view kHardwareLoop = "ir.hardware_loop";
}  // namespace ir_capabilities
}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_COMMON_CAPABILITY_H_
