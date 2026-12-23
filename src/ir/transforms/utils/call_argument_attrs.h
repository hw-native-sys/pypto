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

#ifndef SRC_IR_TRANSFORMS_UTILS_CALL_ARGUMENT_ATTRS_H_
#define SRC_IR_TRANSFORMS_UTILS_CALL_ARGUMENT_ATTRS_H_

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/span.h"

namespace pypto::ir::call_attrs {

using Attributes = std::vector<std::pair<std::string, std::any>>;

/// Rewrite every occurrence in place. Ordered attributes can repeat a key,
/// and DeriveCallDirections reads the first entry even when it is empty.
template <typename MapIndex>
void RemapOverrides(Attributes& attrs, size_t old_size, const Span& span, MapIndex map_index) {
  for (auto& [key, value] : attrs) {
    if (key != kAttrArgDirectionOverrides) continue;
    auto* indices = std::any_cast<std::vector<int32_t>>(&value);
    INTERNAL_CHECK_SPAN(indices, span) << "Internal error: malformed " << kAttrArgDirectionOverrides;
    for (auto& index : *indices) {
      INTERNAL_CHECK_SPAN(index >= 0 && static_cast<size_t>(index) < old_size, span)
          << "Internal error: " << kAttrArgDirectionOverrides << " index " << index << " is out of range";
      const size_t mapped = map_index(static_cast<size_t>(index));
      INTERNAL_CHECK_SPAN(mapped <= std::numeric_limits<int32_t>::max(), span)
          << "Internal error: argument override index overflow";
      index = static_cast<int32_t>(mapped);
    }
  }
}

/// A pure insertion preserves all old directions. Mirror it on both the
/// dense directions (if already derived) and sparse source-level overrides.
inline void InsertArguments(Attributes& attrs, size_t old_size, size_t at, size_t count,
                            ArgDirection direction, const Span& span) {
  INTERNAL_CHECK_SPAN(at <= old_size, span) << "Internal error: argument insertion out of range";
  // Empty direction lists request inference. Remove those placeholders
  // before shifting all explicit lists, including repeated entries.
  const auto placeholder = [](const auto& attr) {
    if (attr.first != kAttrArgDirections) return false;
    const auto* dirs = std::any_cast<std::vector<ArgDirection>>(&attr.second);
    return dirs && dirs->empty();
  };
  attrs.erase(std::remove_if(attrs.begin(), attrs.end(), placeholder), attrs.end());
  for (auto& [key, value] : attrs) {
    if (key != kAttrArgDirections) continue;
    auto* dirs = std::any_cast<std::vector<ArgDirection>>(&value);
    INTERNAL_CHECK_SPAN(dirs && dirs->size() == old_size, span)
        << "Internal error: malformed " << kAttrArgDirections;
    dirs->insert(dirs->begin() + static_cast<std::ptrdiff_t>(at), count, direction);
  }
  RemapOverrides(attrs, old_size, span, [at, count](size_t i) { return i < at ? i : i + count; });
}

}  // namespace pypto::ir::call_attrs
#endif  // SRC_IR_TRANSFORMS_UTILS_CALL_ARGUMENT_ATTRS_H_
