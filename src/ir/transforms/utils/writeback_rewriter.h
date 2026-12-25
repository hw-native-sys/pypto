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

#ifndef SRC_IR_TRANSFORMS_UTILS_WRITEBACK_REWRITER_H_
#define SRC_IR_TRANSFORMS_UTILS_WRITEBACK_REWRITER_H_

#include <cstddef>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

// SSA callers keep their logical results when a pass inserts or reorders
// writebacks. Only a whole-tuple use needs to reconstruct the old tuple.
class WritebackRewriter : public IRMutator {
 protected:
  // slots maps old flat data results to new results. Submit's task ID
  // follows the data even when the old payload was a single packed tuple.
  // A negative slot forwards a read-only argument supplied by the caller.
  ExprPtr BindResult(const VarPtr& var, const ExprPtr& value, std::vector<int> slots,
                     std::vector<StmtPtr>& prefix, std::vector<ExprPtr> forwarded = {}) {
    auto result = std::make_shared<Var>(var->name_hint_ + "_results", value->GetType(), var->span_);
    prefix.push_back(std::make_shared<AssignStmt>(result, value, value->span_));
    auto tuple = As<TupleType>(var->GetType());
    if (!tuple) {
      // Data users keep the original single-result binding. Dependency
      // edges must still identify the assignment that performs the launch.
      widened_[var.get()] = {result, {}, false, var};
      if (slots.at(0) < 0) return forwarded.at(0);
      return std::make_shared<TupleGetItemExpr>(result, slots.at(0), var->span_);
    }
    const auto packed = As<Submit>(value) && !tuple->types_.empty() && As<TupleType>(tuple->types_.front());
    widened_[var.get()] = {result, std::move(slots), packed, nullptr, nullptr, std::move(forwarded)};
    return nullptr;
  }

  // An inline launch has no existing SSA receiver. Reconstruct its logical
  // value immediately and release the temporary key before it goes out of scope.
  ExprPtr BindInlineResult(const VarPtr& var, const ExprPtr& value, const std::vector<int>& slots,
                           std::vector<StmtPtr>& prefix) {
    auto projected = BindResult(var, value, slots, prefix);
    if (!projected) projected = VisitExpr_(var);
    widened_.erase(var.get());
    return projected;
  }

  [[nodiscard]] VarPtr LaunchBinding(const VarPtr& var) const {
    auto it = widened_.find(var.get());
    return it == widened_.end() ? var : it->second.result;
  }

  static void FlattenResults(std::vector<ExprPtr>& values, const Span& span) {
    if (values.size() != 1) return;
    if (auto tuple = As<MakeTuple>(values.front())) {
      values = tuple->elements_;
    } else if (auto type = As<TupleType>(values.front()->GetType())) {
      auto packed = values.front();
      values.clear();
      values.reserve(type->types_.size() + 1);
      for (size_t i = 0; i < type->types_.size(); ++i) {
        values.push_back(std::make_shared<TupleGetItemExpr>(packed, static_cast<int>(i), span));
      }
    }
  }

  ExprPtr VisitExpr_(const TupleGetItemExprPtr& op) override {
    auto it = widened_.find(op->tuple_.get());
    if (it == widened_.end()) return IRMutator::VisitExpr_(op);
    return it->second.Project(op->index_, op->span_);
  }

  ExprPtr VisitExpr_(const VarPtr& op) override {
    auto it = widened_.find(op.get());
    // A single logical receiver can be retyped after specializing a dynamic extent.
    if (it == widened_.end() || it->second.logical == op) return IRMutator::VisitExpr_(op);
    // An alias or whole-tuple consumer must still see the old result shape.
    auto& binding = it->second;
    if (!binding.logical) {
      std::vector<ExprPtr> fields;
      const auto tuple = As<TupleType>(op->GetType());
      fields.reserve(tuple->types_.size());
      for (size_t i = 0; i < tuple->types_.size(); ++i) {
        fields.push_back(binding.Project(static_cast<int>(i), op->span_));
      }
      binding.logical = std::make_shared<MakeTuple>(fields, op->span_);
    }
    return binding.logical;
  }

 private:
  struct WidenedResult {
    VarPtr result;
    std::vector<int> slots;
    bool packed_submit;
    ExprPtr logical = nullptr;
    ExprPtr payload = nullptr;
    std::vector<ExprPtr> forwarded = {};

    [[nodiscard]] ExprPtr Data(size_t index, const Span& span) const {
      auto slot = slots.at(index);
      if (slot < 0) return forwarded.at(index);
      // Multiple logical aliases can collapse to a single physical tensor.
      if (!As<TupleType>(result->GetType())) return result;
      return std::make_shared<TupleGetItemExpr>(result, slot, span);
    }

    [[nodiscard]] ExprPtr Project(int index, const Span& span) {
      if (packed_submit && index == 0) {
        if (payload) return payload;
        std::vector<ExprPtr> fields;
        fields.reserve(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) fields.push_back(Data(i, span));
        payload = std::make_shared<MakeTuple>(fields, span);
        return payload;
      }
      const bool task = packed_submit || static_cast<size_t>(index) == slots.size();
      if (!task) return Data(index, span);
      const int physical = static_cast<int>(As<TupleType>(result->GetType())->types_.size()) - 1;
      return std::make_shared<TupleGetItemExpr>(result, physical, span);
    }
  };

  std::unordered_map<const Expr*, WidenedResult> widened_;
};

}  // namespace ir
}  // namespace pypto

#endif  // SRC_IR_TRANSFORMS_UTILS_WRITEBACK_REWRITER_H_
