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

#include "pypto/backend/ascend/ascend_fixpipe_spec.h"

#include <cstdint>
#include <limits>
#include <string>

#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/core/dtype.h"

namespace pypto::backend {

bool AscendFixpipeSpec::SupportsNdStoreShape(int64_t rows, int64_t cols, int64_t row_stride) const {
  // PTO-ISA CheckStaticAcc constrains the physical tile. TStoreAccND takes
  // the GM row stride as an int. CheckStaticVec's 32-byte alignment is
  // specific to vector stores.
  return rows >= 1 && rows <= 8192 && cols >= 1 && cols <= 4095 && row_stride > 0 &&
         row_stride <= std::numeric_limits<int32_t>::max();
}

bool AscendFixpipeSpec::SupportsUnscaledMatWriteback(DataType src, DataType dst, bool explicit_mode) const {
  if (!explicit_mode && !plain_tmov_cast) return false;
  if (src == dst) return same_dtype_relu && (src == DataType::FP32 || src == DataType::INT32);
  return src == DataType::FP32 && (dst == DataType::FP16 || dst == DataType::BF16);
}

bool AscendFixpipeSpec::SupportsFixpipePreQuant(DataType src, DataType dst, FixpipeDest dest,
                                                bool packed_control) const {
  if (target == AscendPtoTarget::kA2A3 && dest != FixpipeDest::kGm) {
    if (packed_control && src == DataType::INT32 && dst == DataType::INT16) return true;
    if (src == DataType::FP32) return dst == DataType::INT8;
  }
  // A5 admits scaled FP32-to-FP32 only on GM writeback.
  if (target == AscendPtoTarget::kA5 && dst == DataType::FP32 && dest != FixpipeDest::kGm) return false;
  return SupportsAscendGmPreQuant(target, src, dst);
}

std::string AscendFixpipeSpec::DescribeFixpipePreQuantTargets(DataType src, FixpipeDest dest,
                                                              bool packed_control) const {
  // Probe the same conversion table used for acceptance so diagnostics reflect the selected mode.
  static const DataType kCandidates[] = {DataType::INT8,      DataType::UINT8, DataType::FP16,
                                         DataType::BF16,      DataType::FP32,  DataType::HF8,
                                         DataType::FP8E4M3FN, DataType::INT16};
  std::string listed;
  for (const auto& dst : kCandidates) {
    if (!SupportsFixpipePreQuant(src, dst, dest, packed_control)) continue;
    if (!listed.empty()) listed += "/";
    listed += dst.ToString();
  }
  return listed.empty() ? "none" : listed;
}

}  // namespace pypto::backend
