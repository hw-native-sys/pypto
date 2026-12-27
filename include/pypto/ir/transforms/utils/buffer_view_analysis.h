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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_BUFFER_VIEW_ANALYSIS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_BUFFER_VIEW_ANALYSIS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

/// Lexical SSA provenance for Vec windows. Inherited pitch is not recoverable
/// from a slice's TileType: its physical shape describes only the window.
/// Index each definition once; references never recursively visit initializers.
class BufferViewAnalysis : public IRVisitor {
 public:
  struct View {
    bool window = false;
    std::optional<int64_t> row_bytes;
    CallPtr slice;
    VarPtr root;
    std::optional<std::array<int64_t, 2>> offsets = std::array<int64_t, 2>{0, 0};
  };

  explicit BufferViewAnalysis(const StmtPtr& body, bool follow_joins = false) : follow_joins_(follow_joins) {
    VisitStmt(body);
  }

  View Get(const ExprPtr& value) const {
    const auto var = AsVarLike(value);
    const auto found = views_.find(var.get());
    if (found != views_.end()) return found->second;
    View view;
    view.root = var;
    view.row_bytes = PhysicalRowBytes(As<TileType>(value->GetType()));
    return view;
  }

  bool IsWindow(const ExprPtr& value) const { return Get(value).window; }

  bool HasDenseRowPitch(const ExprPtr& value) const {
    const auto tile = As<TileType>(value->GetType());
    if (!tile || tile->shape_.size() != 2) return false;
    const auto view = Get(value);
    // Native relabels count the inherited physical pitch even for one row.
    return view.row_bytes && view.row_bytes == PhysicalRowBytes(tile);
  }

 protected:
  void VisitVarLike_(const VarPtr&) override {}
  void VisitExpr_(const IterArgPtr&) override {}

  // Declared alias checking needs the inherited pitch when both paths
  // forward the same view. A join that copies into a different buffer has
  // its own layout, so do not infer a view from just one of its inputs.
  void VisitStmt_(const IfStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    if (!follow_joins_ || !op->then_body_ || !op->else_body_ ||
        op->then_body_->yield_values_.size() < op->return_vars_.size() ||
        op->else_body_->yield_values_.size() < op->return_vars_.size()) {
      return;
    }
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto& left = op->then_body_->yield_values_[i];
      const auto& right = op->else_body_->yield_values_[i];
      const auto& result = op->return_vars_[i];
      if (!SameWindowStorage(left, result) || !SameWindowStorage(right, result)) continue;
      auto a = Get(left);
      const auto b = Get(right);
      if (!a.window || !b.window || a.row_bytes != b.row_bytes) continue;
      // The physical address and pitch agree even if the two arms loaded
      // independent roots. Do not retain one arm's source provenance.
      if (left != right && (!a.root || a.root != b.root || !a.offsets || a.offsets != b.offsets)) {
        a.root.reset();
        a.slice.reset();
        a.offsets.reset();
      }
      views_[result.get()] = a;
    }
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    if (follow_joins_ && op->body_ && op->body_->yield_values_.size() >= op->iter_args_.size() &&
        op->return_vars_.size() >= op->iter_args_.size()) {
      for (size_t i = 0; i < op->iter_args_.size(); ++i) {
        const auto& arg = op->iter_args_[i];
        const auto& yielded = op->body_->yield_values_[i];
        if (!arg || !arg->initValue_ || (yielded != arg && yielded != arg->initValue_) ||
            !SameWindowStorage(arg->initValue_, arg) ||
            !SameWindowStorage(arg->initValue_, op->return_vars_[i]) || !IsWindow(arg->initValue_)) {
          continue;
        }
        const auto view = Get(arg->initValue_);
        views_[arg.get()] = view;
        views_[op->return_vars_[i].get()] = view;
      }
    }
    IRVisitor::VisitLoopStmt_(op);
  }

  void VisitStmt_(const AssignStmtPtr& assign) override {
    if (!As<TileType>(assign->var_->GetType())) return;
    auto view = Get(assign->var_);
    if (AsVarLike(assign->value_)) {
      view = Get(assign->value_);
    } else if (const auto call = As<Call>(assign->value_); call && !call->args_.empty()) {
      if (IsOp(call, "tile.slice")) {
        view = Get(call->args_[0]);
        view.window = true;
        view.slice = call;
        const auto offsets = As<MakeTuple>(call->args_[2]);
        if (!offsets || offsets->elements_.size() != 2) view.offsets = std::nullopt;
        if (view.offsets) {
          for (size_t i = 0; i < 2; ++i) {
            const auto offset = As<ConstInt>(offsets->elements_[i]);
            if (!offset || offset->value_ < 0 ||
                offset->value_ > std::numeric_limits<int64_t>::max() - (*view.offsets)[i]) {
              view.offsets = std::nullopt;
              break;
            }
            (*view.offsets)[i] += offset->value_;
          }
        }
      } else if (IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view")) {
        view.window = IsWindow(call->args_[0]);
        if (view.window) view.root = nullptr;
        if (!HasDenseRowPitch(call->args_[0])) view.row_bytes = std::nullopt;
      } else if (IsOp(call, "tile.set_validshape")) {
        view = Get(call->args_[0]);
      } else if (follow_joins_) {
        const auto source = op_predicates::GetBufferAliasSource(call);
        if (SameWindowStorage(source, assign->var_)) view = Get(source);
      }
    }
    views_.emplace(assign->var_.get(), view);
  }

 private:
  static bool SameWindowStorage(const ExprPtr& first, const ExprPtr& second) {
    if (!first || !second) return false;
    const auto a = As<TileType>(first->GetType());
    const auto b = As<TileType>(second->GetType());
    if (!a || !b || a->dtype_ != b->dtype_ || a->shape_.size() != b->shape_.size()) return false;
    for (size_t i = 0; i < a->shape_.size(); ++i) {
      if (!AreExprsEqual(a->shape_[i], b->shape_[i])) return false;
    }
    const auto x = GetTypeMemRef(a).value_or(nullptr);
    const auto y = GetTypeMemRef(b).value_or(nullptr);
    return x && y && CompareBaseAddress(x, y) == AddressRelation::kSame;
  }

  static std::optional<int64_t> PhysicalRowBytes(const TileTypePtr& tile) {
    if (!tile || tile->shape_.size() != 2) return std::nullopt;
    const auto cols = As<ConstInt>(tile->shape_[1]);
    const auto bytes = tile->dtype_.GetBit() / 8;
    if (!cols || cols->value_ <= 0 || bytes <= 0 ||
        cols->value_ > std::numeric_limits<int64_t>::max() / bytes) {
      return std::nullopt;
    }
    return cols->value_ * bytes;
  }

  bool follow_joins_;
  std::unordered_map<const Var*, View> views_;
};

}  // namespace pypto::ir
#endif  // PYPTO_IR_TRANSFORMS_UTILS_BUFFER_VIEW_ANALYSIS_H_
