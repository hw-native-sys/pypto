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

#ifndef PYPTO_IR_ARITH_PROVEN_INDEX_BOUNDS_H_
#define PYPTO_IR_ARITH_PROVEN_INDEX_BOUNDS_H_

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>

#include "pypto/core/dtype.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/arith/int_operator.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"

namespace pypto::ir::arith {

/// Actual representable INDEX values. The endpoints here are numbers, not
/// ConstIntBound's unbounded sentinels.
inline constexpr ConstIntBound kFullIndexBounds{std::numeric_limits<int64_t>::min(),
                                                std::numeric_limits<int64_t>::max()};

/// Bound the emitted signed 64-bit INDEX value, using only local SSA facts
/// supplied by resolve_var. The resolver must return inclusive machine bounds
/// on that binding, or kFullIndexBounds. In particular, it must not supply bounds
/// inferred by evaluating unchecked arithmetic over mathematical integers.
inline ConstIntBound ProvenIndexBounds(const ExprPtr& expr,
                                       const std::function<ConstIntBound(const VarPtr&)>& resolve_var) {
  const auto is_index = [](const ExprPtr& value) {
    const auto type = value ? As<ScalarType>(value->GetType()) : nullptr;
    return type && type->dtype_ == DataType::INDEX;
  };
  if (!is_index(expr)) return kFullIndexBounds;
  if (const auto literal = As<ConstInt>(expr)) return {literal->value_, literal->value_};
  if (const auto cast = As<Cast>(expr)) {
    const auto source = As<ScalarType>(cast->operand_->GetType());
    if (source) {
      // Lossless conversions from narrower integer/boolean widths have exact
      // machine-width bounds independent of how the operand was computed.
      ConstIntBound bound = kFullIndexBounds;
      if (source->dtype_ == DataType::BOOL) {
        bound = {0, 1};
      } else if (const auto lit = As<ConstInt>(cast->operand_);
                 lit && (source->dtype_ == DataType::INT64 ||
                         detail::ConstIntFitsDtype(lit->value_, source->dtype_))) {
        return {lit->value_, lit->value_};
      } else {
        const size_t bits = source->dtype_.GetBit();
        if (bits > 0 && bits < 64) {
          if (source->dtype_.IsUnsignedInt()) {
            bound = {0, static_cast<int64_t>((uint64_t{1} << bits) - 1)};
          } else if (source->dtype_.IsSignedInt()) {
            const int64_t half = static_cast<int64_t>(uint64_t{1} << (bits - 1));
            bound = {-half, half - 1};
          }
        }
      }
      if (source->dtype_ != DataType::UINT64 &&
          (source->dtype_.IsInt() || source->dtype_ == DataType::BOOL)) {
        if (const auto op_var = AsVarLike(cast->operand_)) {
          const auto var_bound = resolve_var(op_var);
          if (var_bound.min_value <= var_bound.max_value) {
            bound.min_value = std::max(bound.min_value, var_bound.min_value);
            bound.max_value = std::min(bound.max_value, var_bound.max_value);
          }
        }
      }
      return bound.min_value <= bound.max_value ? bound : kFullIndexBounds;
    }
  }
  if (const auto var = AsVarLike(expr)) {
    const auto bound = resolve_var(var);
    return bound.min_value <= bound.max_value ? bound : kFullIndexBounds;
  }
  const auto binary = As<BinaryExpr>(expr);
  if (!binary || !is_index(binary->left_) || !is_index(binary->right_)) return kFullIndexBounds;

  const auto lhs = ProvenIndexBounds(binary->left_, resolve_var);
  const auto rhs = ProvenIndexBounds(binary->right_, resolve_var);
  if (As<Min>(expr)) return {std::min(lhs.min_value, rhs.min_value), std::min(lhs.max_value, rhs.max_value)};
  if (As<Max>(expr)) return {std::max(lhs.min_value, rhs.min_value), std::max(lhs.max_value, rhs.max_value)};

  // If either extreme can wrap, the mathematical interval does not bound the
  // machine result. Keep the full signed domain for the parent expression.
  if (As<Add>(expr) && !AddWouldOverflow(lhs.min_value, rhs.min_value) &&
      !AddWouldOverflow(lhs.max_value, rhs.max_value))
    return {lhs.min_value + rhs.min_value, lhs.max_value + rhs.max_value};
  if (As<Sub>(expr) && !SubWouldOverflow(lhs.min_value, rhs.max_value) &&
      !SubWouldOverflow(lhs.max_value, rhs.min_value))
    return {lhs.min_value - rhs.max_value, lhs.max_value - rhs.min_value};
  if (As<Mul>(expr) && !MulWouldOverflow(lhs.min_value, rhs.min_value) &&
      !MulWouldOverflow(lhs.min_value, rhs.max_value) && !MulWouldOverflow(lhs.max_value, rhs.min_value) &&
      !MulWouldOverflow(lhs.max_value, rhs.max_value)) {
    const int64_t p0 = lhs.min_value * rhs.min_value;
    const int64_t p1 = lhs.min_value * rhs.max_value;
    const int64_t p2 = lhs.max_value * rhs.min_value;
    const int64_t p3 = lhs.max_value * rhs.max_value;
    return {std::min({p0, p1, p2, p3}), std::max({p0, p1, p2, p3})};
  }

  if (rhs.is_const() && rhs.min_value > 0) {
    // A positive divisor preserves signed floor-division order, including at
    // INT64_MIN. The matching floor remainder is nonnegative for either sign.
    const auto divisor = rhs.min_value;
    if (As<FloorDiv>(expr)) return {floordiv(lhs.min_value, divisor), floordiv(lhs.max_value, divisor)};
    if (As<FloorMod>(expr)) return {0, divisor - 1};
  }
  return kFullIndexBounds;
}

}  // namespace pypto::ir::arith

#endif  // PYPTO_IR_ARITH_PROVEN_INDEX_BOUNDS_H_
