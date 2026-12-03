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

#include "pypto/codegen/codegen_base.h"

#include <string>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace codegen {

using namespace pypto::ir;  // NOLINT(build/namespaces)

std::string CodegenBase::TryGetVarName(const ir::ExprPtr& expr) const {
  if (auto var = As<Var>(expr)) {
    return var->name_hint_;
  }
  if (auto iter_arg = As<IterArg>(expr)) {
    return iter_arg->name_hint_;
  }
  return "";
}

std::string CodegenBase::GenerateExprString(const ir::ExprPtr& expr) const {
  std::string var_name = TryGetVarName(expr);
  if (!var_name.empty()) {
    return var_name;
  }
  if (auto const_int = As<ConstInt>(expr)) {
    return std::to_string(const_int->value_);
  }
  if (auto add = As<Add>(expr)) {
    return "(" + GenerateExprString(add->left_) + " + " + GenerateExprString(add->right_) + ")";
  }
  if (auto sub = As<Sub>(expr)) {
    return "(" + GenerateExprString(sub->left_) + " - " + GenerateExprString(sub->right_) + ")";
  }
  if (auto mul = As<Mul>(expr)) {
    return "(" + GenerateExprString(mul->left_) + " * " + GenerateExprString(mul->right_) + ")";
  }
  if (auto floor_div = As<FloorDiv>(expr)) {
    auto scalar_type = As<ScalarType>(floor_div->GetType());
    const std::string lhs = GenerateExprString(floor_div->left_);
    const std::string rhs = GenerateExprString(floor_div->right_);
    if (scalar_type && (scalar_type->dtype_.IsSignedInt() || scalar_type->dtype_ == DataType::INDEX)) {
      if (auto divisor = As<ConstInt>(floor_div->right_); divisor && divisor->value_ > 0) {
        return "((" + lhs + " / " + rhs + ") - (((" + lhs + " % " + rhs + ") < 0) ? 1 : 0))";
      }
      return "((((" + lhs + " % " + rhs + ") != 0) && (((" + lhs + " % " + rhs + ") < 0) != ((" + rhs +
             ") < 0))) ? ((" + lhs + " / " + rhs + ") - 1) : (" + lhs + " / " + rhs + "))";
    }
    return "(" + lhs + " / " + rhs + ")";
  }
  if (auto floor_mod = As<FloorMod>(expr)) {
    auto scalar_type = As<ScalarType>(floor_mod->GetType());
    const std::string lhs = GenerateExprString(floor_mod->left_);
    const std::string rhs = GenerateExprString(floor_mod->right_);
    if (scalar_type && (scalar_type->dtype_.IsSignedInt() || scalar_type->dtype_ == DataType::INDEX)) {
      if (auto divisor = As<ConstInt>(floor_mod->right_); divisor && divisor->value_ > 0) {
        return "(((" + lhs + " % " + rhs + ") < 0) ? ((" + lhs + " % " + rhs + ") + " + rhs + ") : (" + lhs +
               " % " + rhs + "))";
      }
      return "((((" + lhs + " % " + rhs + ") != 0) && (((" + lhs + " % " + rhs + ") < 0) != ((" + rhs +
             ") < 0))) ? ((" + lhs + " % " + rhs + ") + " + rhs + ") : (" + lhs + " % " + rhs + "))";
    }
    return "(" + lhs + " % " + rhs + ")";
  }
  if (auto min_expr = As<Min>(expr)) {
    auto scalar_type = As<ScalarType>(min_expr->GetType());
    INTERNAL_CHECK_SPAN(scalar_type, expr->span_)
        << "Internal error: Min expression should have ScalarType, got " << min_expr->GetType()->TypeName();
    std::string cpp_type = scalar_type->dtype_.ToCTypeString();
    return "std::min<" + cpp_type + ">(" + GenerateExprString(min_expr->left_) + ", " +
           GenerateExprString(min_expr->right_) + ")";
  }
  if (auto max_expr = As<Max>(expr)) {
    auto scalar_type = As<ScalarType>(max_expr->GetType());
    INTERNAL_CHECK_SPAN(scalar_type, expr->span_)
        << "Internal error: Max expression should have ScalarType, got " << max_expr->GetType()->TypeName();
    std::string cpp_type = scalar_type->dtype_.ToCTypeString();
    return "std::max<" + cpp_type + ">(" + GenerateExprString(max_expr->left_) + ", " +
           GenerateExprString(max_expr->right_) + ")";
  }
  if (auto eq = As<Eq>(expr)) {
    return "(" + GenerateExprString(eq->left_) + " == " + GenerateExprString(eq->right_) + ")";
  }
  if (auto ne = As<Ne>(expr)) {
    return "(" + GenerateExprString(ne->left_) + " != " + GenerateExprString(ne->right_) + ")";
  }
  if (auto lt = As<Lt>(expr)) {
    return "(" + GenerateExprString(lt->left_) + " < " + GenerateExprString(lt->right_) + ")";
  }
  if (auto le = As<Le>(expr)) {
    return "(" + GenerateExprString(le->left_) + " <= " + GenerateExprString(le->right_) + ")";
  }
  if (auto gt = As<Gt>(expr)) {
    return "(" + GenerateExprString(gt->left_) + " > " + GenerateExprString(gt->right_) + ")";
  }
  if (auto ge = As<Ge>(expr)) {
    return "(" + GenerateExprString(ge->left_) + " >= " + GenerateExprString(ge->right_) + ")";
  }
  // IR logical operators evaluate both operands. Normalize to bool before
  // applying bitwise operators so C++ preserves eager evaluation and truth values.
  if (auto logical_and = As<And>(expr)) {
    return "static_cast<bool>(static_cast<bool>(" + GenerateExprString(logical_and->left_) +
           ") & static_cast<bool>(" + GenerateExprString(logical_and->right_) + "))";
  }
  if (auto logical_or = As<Or>(expr)) {
    return "static_cast<bool>(static_cast<bool>(" + GenerateExprString(logical_or->left_) +
           ") | static_cast<bool>(" + GenerateExprString(logical_or->right_) + "))";
  }
  if (auto logical_xor = As<Xor>(expr)) {
    return "(static_cast<bool>(" + GenerateExprString(logical_xor->left_) + ") != static_cast<bool>(" +
           GenerateExprString(logical_xor->right_) + "))";
  }
  if (auto logical_not = As<Not>(expr)) {
    return "(!" + GenerateExprString(logical_not->operand_) + ")";
  }
  if (auto const_float = As<ConstFloat>(expr)) {
    return std::to_string(const_float->value_);
  }
  if (auto const_bool = As<ConstBool>(expr)) {
    return const_bool->value_ ? "1" : "0";
  }
  if (auto neg = As<Neg>(expr)) {
    return "(-" + GenerateExprString(neg->operand_) + ")";
  }
  if (auto cast_expr = As<Cast>(expr)) {
    auto scalar_type = As<ScalarType>(cast_expr->GetType());
    INTERNAL_CHECK_SPAN(scalar_type, expr->span_)
        << "Internal error: Cast expression should have ScalarType, got " << cast_expr->GetType()->TypeName();
    std::string cpp_type = scalar_type->dtype_.ToCTypeString();
    return "static_cast<" + cpp_type + ">(" + GenerateExprString(cast_expr->operand_) + ")";
  }
  if (auto tuple_get = As<TupleGetItemExpr>(expr)) {
    return GenerateExprString(tuple_get->tuple_) + "_" + std::to_string(tuple_get->index_);
  }
  throw pypto::NotImplementedError("GenerateExprString not implemented for expression type: " +
                                   expr->TypeName());
}

std::string CodegenBase::GetRuntimeDataTypeString(const DataType& dtype) const {
  if (dtype == DataType::FP16) return "DataType::FLOAT16";
  if (dtype == DataType::FP32) return "DataType::FLOAT32";
  if (dtype == DataType::INT32) return "DataType::INT32";
  if (dtype == DataType::INT16) return "DataType::INT16";
  if (dtype == DataType::INT8) return "DataType::INT8";
  if (dtype == DataType::UINT8) return "DataType::UINT8";
  if (dtype == DataType::UINT16) return "DataType::UINT16";
  if (dtype == DataType::UINT32) return "DataType::UINT32";
  if (dtype == DataType::BF16) return "DataType::BFLOAT16";
  if (dtype == DataType::FP8E4M3FN) return "DataType::FP8E4M3FN";
  if (dtype == DataType::FP8E5M2) return "DataType::FP8E5M2";
  if (dtype == DataType::FP8E8M0) return "DataType::FP8E8M0";
  if (dtype == DataType::FP4E2M1X2) return "DataType::FP4E2M1";
  // The runtime lacks E1M2 and HiF8 enums. Their descriptors carry bytes
  // while in-core pointers preserve the element types used by the Cube.
  if (dtype == DataType::FP4E1M2X2 || dtype == DataType::HF8) return "DataType::UINT8";
  // INDEX is a semantic type in the IR; the runtime represents it as INT64
  if (dtype == DataType::INDEX) return "DataType::INT64";
  if (dtype == DataType::INT64) return "DataType::INT64";
  if (dtype == DataType::UINT64) return "DataType::UINT64";
  return "DataType::UNKNOWN";
}

}  // namespace codegen
}  // namespace pypto
