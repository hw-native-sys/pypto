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

#include <algorithm>
#include <any>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/gm_origin_analysis.h"

namespace pypto {
namespace ir {
namespace {

FunctionPtr WithGmOrigins(const FunctionPtr& func, const std::vector<std::optional<int>>& groups) {
  std::vector<std::pair<std::string, int>> expected;
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto& group = groups[i];
    if (group) expected.emplace_back(MakeGmOriginAttrKey(i), *group);
  }

  // Compare only compiler-owned attrs. This also catches obsolete indices,
  // duplicate keys, and functions whose previously proven groups all disappeared.
  size_t seen = 0;
  bool matches = true;
  for (const auto& [key, value] : func->attrs_) {
    if (key.rfind(kAttrGmOriginPrefix, 0) != 0) continue;
    const int* group = std::any_cast<int>(&value);
    if (seen >= expected.size() || key != expected[seen].first || !group || *group != expected[seen].second) {
      matches = false;
      break;
    }
    ++seen;
  }
  if (matches && seen == expected.size()) return func;

  auto updated = std::make_shared<Function>(*func);
  auto& attrs = updated->attrs_;
  attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                             [](const auto& attr) { return attr.first.rfind(kAttrGmOriginPrefix, 0) == 0; }),
              attrs.end());
  attrs.insert(attrs.end(), expected.begin(), expected.end());
  return updated;
}

ProgramPtr TransformProgram(const ProgramPtr& program) {
  const auto groups = AnalyzeGmOrigins(program);
  auto functions = program->functions_;
  bool changed = false;
  for (auto& [global, func] : functions) {
    auto it = groups.find(func.get());
    if (it == groups.end()) continue;
    auto updated = WithGmOrigins(func, it->second);
    changed |= updated != func;
    func = std::move(updated);
  }
  if (!changed) return program;
  return std::make_shared<Program>(std::move(functions), program->name_, program->span_);
}

}  // namespace

namespace pass {

Pass AnnotateGmOrigins() {
  return CreateProgramPass(TransformProgram, "AnnotateGmOrigins", kAnnotateGmOriginsProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
