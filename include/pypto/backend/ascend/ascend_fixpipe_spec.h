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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_FIXPIPE_SPEC_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_FIXPIPE_SPEC_H_

#include <cstdint>
#include <string>

#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/core/dtype.h"

namespace pypto::backend {

// TEXTRACT has a different destination type table from TMOV and TINSERT.
enum class FixpipeDest { kGm, kMat, kExtractMat };

struct AscendFixpipeSpec {
  AscendPtoTarget target;
  bool unboxed_layout;   // Acc-to-Mat TMOV can write ND/DN layouts.
  bool plain_tmov_cast;  // TMOV can narrow without an explicit epilogue.
  bool same_dtype_relu;  // Unscaled writeback supports activation without narrowing.

  // One physical Acc tile after tiling. The ND destination stride is in elements.
  [[nodiscard]] bool SupportsNdStoreShape(int64_t rows, int64_t cols, int64_t row_stride) const;
  [[nodiscard]] bool SupportsUnscaledMatWriteback(DataType src, DataType dst, bool explicit_mode) const;
  // Packed control words can select ISA modes unavailable to floating-point scales.
  [[nodiscard]] bool SupportsFixpipePreQuant(DataType src, DataType dst, FixpipeDest dest,
                                             bool packed_control) const;
  [[nodiscard]] std::string DescribeFixpipePreQuantTargets(DataType src, FixpipeDest dest,
                                                           bool packed_control) const;
};

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_FIXPIPE_SPEC_H_
