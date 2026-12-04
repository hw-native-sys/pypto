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

#include "pypto/backend/ascend/ascend_cast_spec.h"

#include <initializer_list>

#include "pypto/core/dtype.h"

namespace pypto::backend {

// ISA Supported Conversions (pto-isa tcvt docs, a2a3 column). a2a3 uniquely
// provides INT32 -> FP16 as a deq instruction and the INT4 pair; it has no
// FP8 / HF8 / FP4 support at all. Grouped by source, mirroring the ISA table.
const AscendCastSpec& GetAscend910CastSpec() {
  static const AscendCastSpec kTable = [] {
    AscendCastSpec t;
    auto add = [&t](DataType from, std::initializer_list<DataType> tos) {
      for (DataType to : tos) {
        t.edges.emplace_back(from, to);
      }
    };
    add(DataType::FP32, {DataType::FP16, DataType::BF16, DataType::INT16, DataType::INT32, DataType::INT64});
    add(DataType::FP16, {DataType::FP32, DataType::INT32, DataType::INT16, DataType::INT8, DataType::UINT8});
    add(DataType::FP16, {DataType::INT4});
    add(DataType::BF16, {DataType::FP32, DataType::INT32});
    add(DataType::INT16, {DataType::FP16, DataType::FP32});
    add(DataType::INT32, {DataType::FP32, DataType::INT16, DataType::INT64, DataType::FP16});
    add(DataType::INT64, {DataType::FP32, DataType::INT32});
    add(DataType::UINT8, {DataType::FP16});
    add(DataType::INT8, {DataType::FP16});
    add(DataType::INT4, {DataType::FP16});
    return t;
  }();
  return kTable;
}

// ISA Supported Conversions (pto-isa tcvt docs, a5 column). a5 adds the FP8 /
// HF8 / FP4 formats and the unsigned integer widths, but drops a2a3's
// INT32 -> FP16 deq and every INT4 pair -- which is why pl.cast(x_i32, pl.FP16)
// has to be legalized here. Grouped by source, mirroring the ISA table.
const AscendCastSpec& GetAscend950CastSpec() {
  static const AscendCastSpec kTable = [] {
    AscendCastSpec t;
    auto add = [&t](DataType from, std::initializer_list<DataType> tos) {
      for (DataType to : tos) {
        t.edges.emplace_back(from, to);
      }
    };
    add(DataType::FP32, {DataType::FP16, DataType::BF16, DataType::INT16, DataType::INT32, DataType::INT64});
    add(DataType::FP32, {DataType::FP8E4M3FN, DataType::FP8E5M2, DataType::HF8});
    add(DataType::FP16, {DataType::FP32, DataType::INT32, DataType::INT16, DataType::INT8, DataType::UINT8});
    add(DataType::FP16, {DataType::HF8});
    add(DataType::BF16,
        {DataType::FP32, DataType::INT32, DataType::FP16, DataType::FP4E2M1X2, DataType::FP4E1M2X2});
    add(DataType::INT16, {DataType::FP16, DataType::FP32, DataType::UINT8, DataType::UINT32});
    add(DataType::INT16, {DataType::INT32});
    add(DataType::INT32, {DataType::FP32, DataType::INT16, DataType::INT64, DataType::UINT16});
    add(DataType::INT32, {DataType::UINT8});
    add(DataType::INT64, {DataType::FP32, DataType::INT32});
    add(DataType::UINT8, {DataType::FP16, DataType::UINT16});
    add(DataType::INT8, {DataType::FP16, DataType::INT16, DataType::INT32});
    add(DataType::UINT32, {DataType::UINT8, DataType::UINT16, DataType::INT16});
    add(DataType::FP8E4M3FN, {DataType::FP32});
    add(DataType::FP8E5M2, {DataType::FP32});
    add(DataType::HF8, {DataType::FP32});
    // E2M1 widens exactly using the pinned A5 register decoder, including
    // direct NZ stores. E1M2 and E5M2 still use the ordinary BF16 bridge.
    add(DataType::FP4E2M1X2, {DataType::BF16, DataType::FP8E4M3FN});
    add(DataType::FP4E1M2X2, {DataType::BF16});
    return t;
  }();
  return kTable;
}

}  // namespace pypto::backend
