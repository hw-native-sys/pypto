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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_CAPABILITIES_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_CAPABILITIES_H_

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/capability.h"
#include "pypto/backend/common/cube_operand_types.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace pypto::backend {
namespace ascend_capabilities {
inline constexpr std::string_view kUrmaAsync = "ascend.urma_async";
inline constexpr std::string_view kRdmaAsync = "ascend.rdma_async";
inline constexpr std::string_view kCcuCollective = "ascend.ccu_collective";
inline constexpr std::string_view kManualBufferToken = "ascend.manual_buffer_token";
inline constexpr std::string_view kDirectPeerPush = "ascend.direct_peer_push";
inline constexpr std::string_view kDirectTileSort = "ascend.direct_tile_sort";
inline constexpr std::string_view kScalarDCacheBypass = "ascend.scalar_dcache_bypass";
inline constexpr std::string_view kExtendedCachePolicy = "ascend.extended_cache_policy";
inline constexpr std::string_view kAtomicAddBf16 = "ascend.atomic_add_bf16";
inline constexpr std::string_view kHighPrecisionAlgorithm = "ascend.high_precision_algorithm";
inline constexpr std::string_view kIntraBlockPipeS = "ascend.intra_block_pipe_s";
inline constexpr std::string_view kExtendedIntraBlockEventIds = "ascend.extended_intra_block_event_ids";
}  // namespace ascend_capabilities

std::vector<BackendCapability> GetAscendCapabilities(const Backend& backend);
OpSupportResult CheckAscendLoweredOpSupport(const Backend& backend, const std::string& name,
                                            const ir::CallPtr& call);
OpSupportResult CheckAscendTypeSupport(const Backend& backend, const ir::TypePtr& type, bool device);
OpSupportResult CheckAscendStmtSupport(const Backend& backend, const ir::StmtPtr& stmt,
                                       bool in_reg_scope = false);
OpSupportResult CheckAscendFunctionSupport(const Backend& backend, const ir::FunctionPtr& func);
OpSupportResult CheckAscendCachePolicySupport(const Backend& backend, ir::CachePolicy policy, bool store);
OpSupportResult CheckAscendMatmulSupport(const Backend& backend, CubeOpFamily family, const ir::CallPtr& call,
                                         size_t lhs_index, size_t rhs_index);
OpSupportResult CheckAscendAtomicSupport(const Backend& backend, const ir::CallPtr& call, size_t dest_index);
OpSupportResult CheckAscendIntraBlockSupport(const Backend& backend, const ir::CallPtr& call);
void RegisterAscendFrontendOpSupport(Backend& backend);

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_CAPABILITIES_H_
