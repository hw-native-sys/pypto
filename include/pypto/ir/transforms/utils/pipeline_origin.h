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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_PIPELINE_ORIGIN_H_
#define PYPTO_IR_TRANSFORMS_UTILS_PIPELINE_ORIGIN_H_

#include <any>
#include <cstdint>
#include <iomanip>
#include <istream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/span.h"
#include "pypto/ir/transforms/utils/attrs.h"

namespace pypto {
namespace ir {

/// Source configuration of one function-local lowered region, used only by diagnostics.
/// A remainder or skewed region can have fewer clones than requested_stage.
/// Every view Call carrying a given membership group receives the same origin.
/// Thus equivalent view recipes with equal memberships keep equal diagnostics.
struct PipelineOrigin {
  int32_t group;
  int requested_stage;
  Span span;
};

/// Read optional diagnostic metadata without making malformed imported attrs fatal.
inline std::string GetPipelineOriginsAttr(const std::vector<std::pair<std::string, std::any>>& attrs) {
  for (const auto& [key, value] : attrs) {
    if (key != kPipelineOriginsAttr) continue;
    const auto* packed = std::any_cast<std::string>(&value);
    return packed ? *packed : std::string();
  }
  return {};
}

/// Append an origin without replacing those of nested pipelines. String attrs
/// round-trip through the existing printer/parser; quoted filenames may contain
/// whitespace, quotes or backslashes without changing the record boundaries.
/// Each record is: group stage begin_line begin_column end_line end_column "filename".
inline std::string AppendPipelineOrigin(const std::string& packed, int32_t group, int requested_stage,
                                        const Span& span) {
  std::ostringstream out;
  out << packed << group << ' ' << requested_stage << ' ' << span.begin_line_ << ' ' << span.begin_column_
      << ' ' << span.end_line_ << ' ' << span.end_column_ << ' ' << std::quoted(span.filename_) << '\n';
  return out.str();
}

/// Decode diagnostic origins without throwing on hand-written or truncated attrs.
/// A malformed suffix is ignored, preserving any complete preceding records.
inline std::vector<PipelineOrigin> ParsePipelineOrigins(const std::string& packed) {
  std::vector<PipelineOrigin> origins;
  std::istringstream in(packed);
  int32_t group;
  int requested_stage;
  int begin_line;
  int begin_column;
  int end_line;
  int end_column;
  std::string filename;
  while (in >> group >> requested_stage >> begin_line >> begin_column >> end_line >> end_column) {
    in >> std::ws;
    if (in.peek() != '"' || !(in >> std::quoted(filename))) break;
    if (group < 0 || requested_stage < 1 || filename.empty()) continue;
    // A positive source line is required. Columns and end positions may be
    // unknown (-1), but zero/other negative values and reversed ranges cannot
    // identify a source loop. Span::is_valid alone accepts some partial bad ends.
    const bool begin_valid = begin_line > 0 && (begin_column > 0 || begin_column == -1);
    const bool end_valid =
        (end_line > 0 || end_line == -1) && (end_column > 0 || end_column == -1) &&
        (end_line == -1 || end_line >= begin_line) &&
        (end_line != begin_line || begin_column == -1 || end_column == -1 || end_column >= begin_column);
    if (!begin_valid || !end_valid) continue;
    origins.push_back(
        {group, requested_stage, Span(filename, begin_line, begin_column, end_line, end_column)});
  }
  return origins;
}

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_UTILS_PIPELINE_ORIGIN_H_
