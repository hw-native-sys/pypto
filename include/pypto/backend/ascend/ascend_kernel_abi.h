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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_KERNEL_ABI_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_KERNEL_ABI_H_

#include <cstddef>
#include <map>
#include <optional>
#include <string>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"

namespace pypto::backend {

class Backend;

/// Hidden parameters and wrapper adjustments for the selected target and function body.
struct AscendKernelAbi {
  struct DeferredGmAddress {
    DataType dtype;
    ir::StmtPtr before;  ///< Emit the pointer and view immediately before this statement.
  };
  /// Keyed by the original tensors-first dispatch slot, including all eager parameters.
  std::map<size_t, DeferredGmAddress> deferred_gm_slots;
  bool uses_sdma_workspace = false;
  bool uses_deferred_completion = false;
  bool uses_urma_transfer = false;
  bool uses_raw_dispatch_args = false;
  bool uses_spmd_block_ops = false;
  bool uses_subblock_param = false;
  bool uses_l2_bypass_load = false;
  bool uses_l2_cache_offset = false;
  bool requires_dual_aiv_dispatch = false;
  std::optional<int> fixed_subblock_id;  ///< Fixed lane id (1 for legacy `__aiv1` split kernels); empty
                                         ///< for non-split, non-vector, or dynamically dispatched kernels.
  /// Syntactic split `tile.tpush_to_aic` / `tile.tpop_from_aic` endpoint counts
  /// collected only when the runtime-subblock bridge gate applies (910 dynamic
  /// dual-AIV kernels). Zero does not prove the body has no split FIFO ops:
  /// Ascend 950 and fixed-lane kernels also report zero.
  int runtime_split_fifo_push_count = 0;
  int runtime_split_fifo_pop_count = 0;
  bool needs_runtime_split_fifo_bridge = false;
  bool needs_runtime_aiv_lane_prologue_strip = false;
};

/// Carries the offending call so Python can preserve its split value's repr in diagnostics.
class InvalidRuntimeSplitAttribute : public RuntimeError {
 public:
  InvalidRuntimeSplitAttribute(const std::string& function_name, ir::CallPtr call);

  [[nodiscard]] const ir::CallPtr& GetCall() const { return call_; }

 private:
  ir::CallPtr call_;
};

[[nodiscard]] AscendKernelAbi AnalyzeAscendKernelAbi(const ir::FunctionPtr& func, const Backend& backend,
                                                     bool emit_c = true);

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_KERNEL_ABI_H_
