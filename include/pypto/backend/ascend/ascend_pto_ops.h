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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_PTO_OPS_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_PTO_OPS_H_

#include <string>
#include <unordered_set>

#include "pypto/core/dtype.h"

namespace pypto {
namespace backend {

class Backend;

enum class AscendPtoTarget { kA2A3, kA5 };

// The legacy handlers forward to the same predicates as the registered op rules.
[[nodiscard]] bool SupportsAscendOrderingCompare(AscendPtoTarget target, const DataType& dtype);
[[nodiscard]] bool SupportsAscendBf16AtomicAdd(AscendPtoTarget target);
[[nodiscard]] bool SupportsAscendVecFp8NzStore(AscendPtoTarget target);
[[nodiscard]] bool SupportsAscendAccToGmDtype(const DataType& dtype);
[[nodiscard]] bool SupportsAscendGmPreQuant(AscendPtoTarget target, const DataType& src, const DataType& dst);
[[nodiscard]] bool SupportsAscendExtractPreQuant(AscendPtoTarget target, const DataType& src,
                                                 const DataType& dst);
[[nodiscard]] bool SupportsAscendMatPreQuant(const DataType& src, const DataType& dst);

/**
 * @brief Register shared PTO ops other than the target-specific select and cast families
 *
 * RegisterSelectOps and RegisterCastOps register their families separately. Registers the remaining
 * PTO operator codegen functions to the specified
 * backend. Ops listed in exclude_ops are skipped, allowing a backend to
 * override specific ops with its own REGISTER_BACKEND_OP calls before
 * invoking this function.
 *
 * Typical usage in a backend's ops file:
 * @code
 * // Override a specific op first
 * REGISTER_BACKEND_OP(MyBackend, "tile.matmul")
 *     .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
 *       // custom implementation
 *     });
 *
 * // Then register all remaining standard ops
 * static bool kOpsRegistered = [] {
 *   RegisterSelectOps(MyBackend::Instance(), AscendPtoTarget::kA5);
 *   RegisterCastOps(MyBackend::Instance(), AscendPtoTarget::kA5);
 *   RegisterPTOOps(MyBackend::Instance(), AscendPtoTarget::kA5, {"tile.matmul"});
 *   return true;
 * }();
 * @endcode
 *
 * @param backend Backend instance to register ops to
 * @param target Instruction target captured by the registered callbacks
 * @param exclude_ops Set of op names to skip (already registered by the backend)
 */
void RegisterPTOOps(Backend& backend, AscendPtoTarget target,
                    const std::unordered_set<std::string>& exclude_ops = {});

/// Register sel/sels with explicit target rules before registering other PTO ops.
/// Target selection occurs only here; queries never consult BackendConfig.
void RegisterSelectOps(Backend& backend, AscendPtoTarget target);

/// Register cast scratch planning and codegen for an explicit target.
void RegisterCastOps(Backend& backend, AscendPtoTarget target);

}  // namespace backend
}  // namespace pypto

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_PTO_OPS_H_
