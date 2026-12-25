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

#include "pypto/backend/common/layout_contract.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

ir::TileTypePtr LayoutContext::GetTile(LayoutSlot slot) const {
  if (!call) return nullptr;
  ir::TypePtr type;
  if (slot.kind == LayoutSlot::Kind::Input) {
    if (slot.index >= call->args_.size() || !call->args_[slot.index]) return nullptr;
    type = call->args_[slot.index]->GetType();
  } else {
    type = assigned_result ? assigned_result : call->GetType();
    if (auto tuple = ir::As<ir::TupleType>(type)) {
      if (slot.index >= tuple->types_.size()) return nullptr;
      type = tuple->types_[slot.index];
    } else if (slot.index != 0) {
      return nullptr;
    }
  }
  auto tile = ir::As<ir::TileType>(type);
  if (tile && tile->GetMemorySpace() && tile->GetMemorySpace() != slot.space) return nullptr;
  return tile;
}

std::vector<LayoutSlot> LayoutContext::GetSlots(ir::MemorySpace space) const {
  std::vector<LayoutSlot> slots;
  if (!call) return slots;
  auto collect = [&](LayoutSlot::Kind kind, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      LayoutSlot slot{kind, i, space};
      if (GetTile(slot)) slots.push_back(slot);
    }
  };
  collect(LayoutSlot::Kind::Input, call->args_.size());
  const auto tuple = ir::As<ir::TupleType>(assigned_result ? assigned_result : call->GetType());
  collect(LayoutSlot::Kind::Output, tuple ? tuple->types_.size() : 1);
  return slots;
}

const LayoutExpr* FindLayoutExpr(const LayoutSignature& signature, LayoutSlot slot) {
  for (const auto& [key, expr] : signature) {
    if (key == slot) return &expr;
  }
  return nullptr;
}

namespace {

const LayoutSlot* Reference(const LayoutExpr& expr) {
  if (const auto* same = std::get_if<SameAs>(&expr)) return &same->slot;
  if (const auto* transpose = std::get_if<TransposeOf>(&expr)) return &transpose->slot;
  return nullptr;
}

}  // namespace

void ValidateLayoutContract(const std::string& op_name, const LayoutContract& contract) {
  CHECK(!contract.empty()) << "Empty layout contract for '" << op_name << "'";
  for (const auto& signature : contract) {
    CHECK(!signature.empty()) << "Empty layout signature for '" << op_name << "'";
    for (const auto& [slot, expr] : signature) {
      CHECK(FindLayoutExpr(signature, slot) == &expr) << "Duplicate layout slot for '" << op_name << "'";
      if (const auto* any = std::get_if<Any>(&expr)) {
        CHECK(any->reason.find_first_not_of(" \t\r\n\f\v") != std::string::npos)
            << "Any requires a reason for '" << op_name << "'";
      } else if (const auto* choices = std::get_if<OneOf>(&expr)) {
        CHECK(!choices->layouts.empty()) << "Empty OneOf for '" << op_name << "'";
        for (const auto& pattern : choices->layouts) {
          CHECK((pattern.layout.IsND() || pattern.layout.IsDN() || pattern.layout.IsNZ() ||
                 pattern.layout.IsZN() || pattern.layout.IsZZ() || pattern.layout.IsNN()) &&
                (!pattern.match_fractal || pattern.layout.fractal != 0))
              << "Invalid layout pattern for '" << op_name << "'";
        }
      } else {
        // Every chain of relations must end at a concrete choice or a reasoned Any.
        const LayoutExpr* current = &expr;
        size_t remaining = signature.size();
        while (const auto* ref = Reference(*current)) {
          CHECK(remaining-- > 0) << "Cyclic layout reference for '" << op_name << "'";
          current = FindLayoutExpr(signature, *ref);
          CHECK(current) << "Unknown layout slot reference for '" << op_name << "'";
        }
      }
    }
  }
}

std::optional<ir::TileLayout> RequiredFlatOrder(const LayoutContract& contract, LayoutSlot slot) {
  std::optional<ir::TileLayout> required;
  for (const auto& signature : contract) {
    // Follow the declared relation, independent of the current operand.
    // For example, quant's offset inherits its scale's fixed DN order.
    const auto* expr = FindLayoutExpr(signature, slot);
    bool transpose = false;
    for (size_t depth = 0; expr && depth < signature.size(); ++depth) {
      const auto* ref = Reference(*expr);
      if (!ref) break;
      if (std::holds_alternative<TransposeOf>(*expr)) transpose = !transpose;
      expr = FindLayoutExpr(signature, *ref);
    }
    const auto* choices = std::get_if<OneOf>(expr);
    if (!choices || choices->layouts.empty()) return std::nullopt;
    for (const auto& pattern : choices->layouts) {
      const auto layout = transpose ? pattern.layout.Transpose() : pattern.layout;
      if (!layout.IsND() && !layout.IsDN()) return std::nullopt;
      if (required && *required != layout.blayout) return std::nullopt;
      required = layout.blayout;
    }
  }
  return required;
}

bool MatchesLayout(const LayoutExpr& expr, const TileLayoutSpec& actual, const LayoutContext& context) {
  if (std::holds_alternative<Any>(expr)) return true;
  if (const auto* choices = std::get_if<OneOf>(&expr)) {
    return std::any_of(choices->layouts.begin(), choices->layouts.end(),
                       [&](const auto& pattern) { return pattern.Matches(actual); });
  }
  auto tile = context.GetTile(*Reference(expr));
  if (!tile) return false;
  auto expected = ir::tile_view_semantics::GetEffectiveTileLayout(*tile);
  if (std::holds_alternative<TransposeOf>(expr)) expected = expected.Transpose();
  return actual == expected;
}

}  // namespace pypto::backend
