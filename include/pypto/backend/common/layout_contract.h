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

#ifndef PYPTO_BACKEND_COMMON_LAYOUT_CONTRACT_H_
#define PYPTO_BACKEND_COMMON_LAYOUT_CONTRACT_H_

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

using ir::tile_view_semantics::TileLayoutSpec;

/// Input indices count all positional arguments. Result indices count tuple
/// elements, with index zero for a single tile. Memory routes are independent.
struct LayoutSlot {
  enum class Kind { Input, Output };
  Kind kind;
  size_t index;
  ir::MemorySpace space;

  bool operator==(const LayoutSlot& other) const {
    return kind == other.kind && index == other.index && space == other.space;
  }
};

struct LayoutPattern {
  TileLayoutSpec layout;
  bool match_fractal;

  static LayoutPattern Order(TileLayoutSpec spec) { return {spec, false}; }
  static LayoutPattern Exact(TileLayoutSpec spec) { return {spec, true}; }
  [[nodiscard]] bool Matches(const TileLayoutSpec& actual) const {
    return match_fractal ? layout == actual : layout.SameOrder(actual);
  }
};

struct OneOf {
  OneOf() = default;
  explicit OneOf(std::vector<LayoutPattern> patterns) : layouts(std::move(patterns)) {}

  // Combine constraints such as OneOf{ND(), DN()} into one flat list.
  // Each alternative keeps its own order-only or exact fractal match.
  OneOf(std::initializer_list<OneOf> alternatives) {
    layouts.reserve(alternatives.size());
    for (const auto& choice : alternatives) {
      layouts.insert(layouts.end(), choice.layouts.begin(), choice.layouts.end());
    }
  }

  std::vector<LayoutPattern> layouts;
};

inline OneOf ND() { return OneOf{{LayoutPattern::Order(TileLayoutSpec::ND())}}; }
inline OneOf DN() { return OneOf{{LayoutPattern::Order(TileLayoutSpec::DN())}}; }

struct SameAs {
  LayoutSlot slot;
};
struct TransposeOf {
  LayoutSlot slot;
};
struct Any {
  std::string reason;
};

using LayoutExpr = std::variant<OneOf, SameAs, TransposeOf, Any>;
using LayoutSignature = std::vector<std::pair<LayoutSlot, LayoutExpr>>;
using LayoutContract = std::vector<LayoutSignature>;

struct LayoutContext {
  ir::CallPtr call;
  ir::TypePtr assigned_result;

  /// A missing call denotes the unconditional input query. In that case
  /// resolvers must admit all shape, dtype and attribute alternatives.
  [[nodiscard]] ir::TileTypePtr GetTile(LayoutSlot slot) const;
  [[nodiscard]] std::vector<LayoutSlot> GetSlots(ir::MemorySpace space) const;
};

using LayoutContractFunc = std::function<LayoutContract(const LayoutContext&)>;
using LayoutContractRule = std::variant<LayoutContract, LayoutContractFunc>;

void ValidateLayoutContract(const std::string& op_name, const LayoutContract& contract);
[[nodiscard]] const LayoutExpr* FindLayoutExpr(const LayoutSignature& signature, LayoutSlot slot);
/// Project only an unconditional ND/DN order. A single block order cannot
/// describe a boxed transfer or its fractal size.
[[nodiscard]] std::optional<ir::TileLayout> RequiredFlatOrder(const LayoutContract& contract,
                                                              LayoutSlot slot);
[[nodiscard]] bool MatchesLayout(const LayoutExpr& expr, const TileLayoutSpec& actual,
                                 const LayoutContext& context);

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_COMMON_LAYOUT_CONTRACT_H_
