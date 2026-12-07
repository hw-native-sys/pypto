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

#include <string>

#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/core/dtype.h"

namespace pypto::backend {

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
  if (target == AscendPtoTarget::kA5) {
    // A5 scale-bearing writeback follows pto-isa GetScalarPreQuantMode.
    // TSTORE additionally supports scaled FP32-to-FP32; other destinations do not.
    if (dst == DataType::FP32 && dest != FixpipeDest::kGm) return false;
    if (dest == FixpipeDest::kExtractMat && dst == DataType::HF8) return false;
  }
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
