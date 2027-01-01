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

#ifndef SRC_IR_OP_GATHER_COMPARE_OPTIONS_H_
#define SRC_IR_OP_GATHER_COMPARE_OPTIONS_H_

#include <any>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"

namespace pypto {
namespace ir {

struct GatherCompareOptions {
  int cmp_mode;
  int out_cols;
  DataType count_dtype;
};

// Parse in argument order, then check required options and ranges in diagnostic order.
inline GatherCompareOptions ParseGatherCompareOptions(
    const std::vector<std::pair<std::string, std::any>>& kwargs, const std::string& op_name) {
  int cmp_mode = -1;
  bool cmp_mode_seen = false;
  int out_cols = -1;
  bool out_cols_seen = false;
  int count_dtype_code = DataType::INT32.Code();
  for (const auto& [key, value] : kwargs) {
    if (key == "cmp_mode") {
      cmp_mode = AnyCast<int>(value, "kwarg key: cmp_mode");
      cmp_mode_seen = true;
    } else if (key == "out_cols") {
      out_cols = AnyCast<int>(value, "kwarg key: out_cols");
      out_cols_seen = true;
    } else if (key == "count_dtype") {
      if (value.type() == typeid(DataType)) {
        count_dtype_code = AnyCast<DataType>(value, "kwarg key: count_dtype").Code();
      } else {
        count_dtype_code = AnyCast<int>(value, "kwarg key: count_dtype");
      }
    }
  }
  CHECK(cmp_mode_seen) << "The operator " << op_name << " requires a 'cmp_mode' keyword argument";
  CHECK(cmp_mode >= 0 && cmp_mode <= 5)
      << "The operator " << op_name << " requires cmp_mode in [0, 5] (eq/ne/lt/le/gt/ge), but got "
      << cmp_mode;
  CHECK(out_cols_seen) << "The operator " << op_name << " requires an 'out_cols' keyword argument";
  CHECK(out_cols > 0) << "The operator " << op_name << " requires out_cols > 0, but got " << out_cols;
  CHECK(count_dtype_code >= 0 && count_dtype_code <= std::numeric_limits<uint8_t>::max())
      << "The operator " << op_name << " requires count_dtype to be INT32 or UINT32, but got "
      << count_dtype_code;
  const DataType count_dtype(static_cast<uint8_t>(count_dtype_code));
  CHECK(count_dtype == DataType::INT32 || count_dtype == DataType::UINT32)
      << "The operator " << op_name << " requires count_dtype to be INT32 or UINT32, but got "
      << count_dtype.ToString();
  return {cmp_mode, out_cols, count_dtype};
}

}  // namespace ir
}  // namespace pypto

#endif  // SRC_IR_OP_GATHER_COMPARE_OPTIONS_H_
