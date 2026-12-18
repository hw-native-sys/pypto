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

#include <cstdint>
#include <map>
#include <memory>
#include <string>

#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"
#include "src/codegen/pto/pto_function_state.h"
#include "src/codegen/pto/simt_emitter.h"

namespace pypto {
namespace codegen {

using ir::As;
using ir::BinaryExprPtr;
using ir::ScalarType;

// ========================================================================
// Expression visitor helpers - arithmetic and comparison
// ========================================================================

std::string PTOCodegen::EmitArithBinaryOp(const std::string& mlir_op, const std::string& lhs,
                                          const std::string& rhs, const std::string& result_type) {
  std::string result = NewTemp();
  Emit(result + " = " + mlir_op + " " + lhs + ", " + rhs + " : " + result_type);
  return result;
}

std::string PTOCodegen::EmitArithCmpi(const std::string& predicate, const std::string& lhs,
                                      const std::string& rhs, const std::string& operand_type) {
  std::string result = NewTemp();
  Emit(result + " = arith.cmpi " + predicate + ", " + lhs + ", " + rhs + " : " + operand_type);
  return result;
}

std::string PTOCodegen::EmitArithOperand(const ir::ExprPtr& expr, const std::string& wanted_mlir_type) {
  CHECK(!wanted_mlir_type.empty()) << "EmitArithOperand: empty wanted_mlir_type";

  if (auto ci = As<ir::ConstInt>(expr)) {
    if (wanted_mlir_type == "index") return GetOrEmitConstant(ci->value_, DataType::INDEX);
    if (wanted_mlir_type == "i64") return GetOrEmitConstant(ci->value_, DataType::INT64);
    if (wanted_mlir_type == "i32") {
      return GetOrEmitConstant(static_cast<int64_t>(static_cast<int32_t>(ci->value_)), DataType::INT32);
    }
  }

  std::string ssa = GetExprAsCode(expr);
  const ::pypto::DataType dt = ir::GetScalarDtype(expr);
  if (dt.IsFloat()) {
    CHECK(wanted_mlir_type == GetTypeString(dt)) << "EmitArithOperand: float type mismatch (want "
                                                 << wanted_mlir_type << ", have " << dt.ToString() << ")";
    return ssa;
  }

  const std::string have_mlir = GetTypeString(dt);
  if (have_mlir == wanted_mlir_type) {
    return ssa;
  }
  if (wanted_mlir_type == "index") return EmitCastToIndex(expr, ssa);
  if (wanted_mlir_type == "i64") return EmitCastToI64(expr, ssa);
  if (wanted_mlir_type == "i32") return EmitCastToI32(expr, ssa);
  if (dt.IsUnsignedInt() && wanted_mlir_type == have_mlir.substr(1)) {
    const auto signless = NewTemp();
    Emit(signless + " = builtin.unrealized_conversion_cast " + ssa + " : " + have_mlir + " to " +
         wanted_mlir_type);
    return signless;
  }
  if (have_mlir == "index") {
    const auto casted = NewTemp();
    Emit(casted + " = arith.index_cast " + ssa + " : index to " + wanted_mlir_type);
    return casted;
  }
  CHECK(false) << "EmitArithOperand: unsupported cast from " << have_mlir << " to " << wanted_mlir_type;
  return ssa;
}

void PTOCodegen::VisitBinaryArithExpr(const BinaryExprPtr& op, const std::string& int_op,
                                      const std::string& float_op) {
  std::string result_type = "index";
  std::string mlir_op = int_op;
  if (auto scalar_type = As<ScalarType>(op->GetType())) {
    if (scalar_type->dtype_.IsFloat()) {
      result_type = GetTypeString(scalar_type->dtype_);
      mlir_op = float_op;
    } else if (scalar_type->dtype_ != ::pypto::DataType::INDEX) {
      result_type = GetTypeString(scalar_type->dtype_);
    }
  }

  if (ir::GetScalarDtype(op).IsUnsignedInt()) {
    // MLIR arithmetic uses signless integers; bridge back afterward so the
    // expression retains its unsigned type for captures and index casts.
    const auto signless_type = result_type.substr(1);
    auto operand = [&](const ir::ExprPtr& expr) {
      VisitExpr(expr);
      const auto source = fs_->core.current_expr_value;
      const auto converted = NewTemp();
      Emit(converted + " = builtin.unrealized_conversion_cast " + source + " : " + result_type + " to " +
           signless_type);
      return converted;
    };
    const auto lhs = operand(op->left_);
    const auto rhs = operand(op->right_);
    if (mlir_op == "arith.divsi") mlir_op = "arith.divui";
    if (mlir_op == "arith.remsi") mlir_op = "arith.remui";
    const auto value = EmitArithBinaryOp(mlir_op, lhs, rhs, signless_type);
    const auto result = NewTemp();
    Emit(result + " = builtin.unrealized_conversion_cast " + value + " : " + signless_type + " to " +
         result_type);
    fs_->core.current_expr_value = result;
    return;
  }

  if (mlir_op == float_op) {
    VisitExpr(op->left_);
    std::string lhs = fs_->core.current_expr_value;
    VisitExpr(op->right_);
    std::string rhs = fs_->core.current_expr_value;
    fs_->core.current_expr_value = EmitArithBinaryOp(mlir_op, lhs, rhs, result_type);
    return;
  }

  std::string lhs = EmitArithOperand(op->left_, result_type);
  std::string rhs = EmitArithOperand(op->right_, result_type);
  fs_->core.current_expr_value = EmitArithBinaryOp(mlir_op, lhs, rhs, result_type);
}

void PTOCodegen::VisitCmpExpr(const BinaryExprPtr& op, const std::string& predicate) {
  std::string operand_type = "index";
  bool is_float = false;
  if (auto scalar_type = As<ScalarType>(op->left_->GetType())) {
    if (scalar_type->dtype_.IsFloat()) {
      operand_type = GetTypeString(scalar_type->dtype_);
      is_float = true;
    } else if (scalar_type->dtype_ != ::pypto::DataType::INDEX) {
      operand_type = GetTypeString(scalar_type->dtype_);
    }
  }

  if (is_float) {
    VisitExpr(op->left_);
    std::string lhs = fs_->core.current_expr_value;
    VisitExpr(op->right_);
    std::string rhs = fs_->core.current_expr_value;
    static const std::map<std::string, std::string> pred_map = {
        {"eq", "oeq"}, {"ne", "one"}, {"slt", "olt"}, {"sle", "ole"}, {"sgt", "ogt"}, {"sge", "oge"}};
    auto it = pred_map.find(predicate);
    INTERNAL_CHECK_SPAN(it != pred_map.end(), op->span_) << "Unsupported float predicate for " << predicate;
    std::string float_pred = it->second;
    // SIMT scalar comparison follows the IR's IEEE/Python inequality contract:
    // a NaN is unequal, so the ordered predicate would silently lose a lane.
    if (simt_emitter_->InsideSimtFunction() && predicate == "ne") {
      float_pred = "une";
    }

    std::string result = NewTemp();
    Emit(result + " = arith.cmpf " + float_pred + ", " + lhs + ", " + rhs + " : " + operand_type);
    fs_->core.current_expr_value = result;
  } else {
    const auto unsigned_operands = ir::GetScalarDtype(op->left_).IsUnsignedInt();
    if (unsigned_operands) operand_type = operand_type.substr(1);
    std::string lhs = EmitArithOperand(op->left_, operand_type);
    std::string rhs = EmitArithOperand(op->right_, operand_type);
    auto unsigned_predicate = predicate;
    if (unsigned_operands && unsigned_predicate[0] == 's') unsigned_predicate[0] = 'u';
    fs_->core.current_expr_value = EmitArithCmpi(unsigned_predicate, lhs, rhs, operand_type);
  }
}

// ========================================================================
// Expression visitors - Leaf nodes
// ========================================================================

void PTOCodegen::VisitExpr_(const ir::VarPtr& op) { fs_->core.current_expr_value = GetVarName(op); }

void PTOCodegen::VisitExpr_(const ir::IterArgPtr& op) {
  fs_->core.current_expr_value = GetVarName(std::dynamic_pointer_cast<const ir::Var>(op));
}

void PTOCodegen::VisitExpr_(const ir::ConstIntPtr& op) {
  fs_->core.current_expr_value = GetOrEmitConstant(op->value_, op->dtype());
}

void PTOCodegen::VisitExpr_(const ir::ConstFloatPtr& op) {
  fs_->core.current_expr_value = GetOrEmitConstant(op->value_, op->dtype());
}

void PTOCodegen::VisitExpr_(const ir::ConstBoolPtr& op) {
  std::string result = NewTemp();
  std::string val = op->value_ ? "1" : "0";
  Emit(result + " = arith.constant " + val + " : i1");
  fs_->core.current_expr_value = result;
}

// ========================================================================
// Expression visitors - Binary arithmetic
// ========================================================================

void PTOCodegen::VisitExpr_(const ir::AddPtr& op) { VisitBinaryArithExpr(op, "arith.addi", "arith.addf"); }
void PTOCodegen::VisitExpr_(const ir::SubPtr& op) { VisitBinaryArithExpr(op, "arith.subi", "arith.subf"); }
void PTOCodegen::VisitExpr_(const ir::MulPtr& op) { VisitBinaryArithExpr(op, "arith.muli", "arith.mulf"); }

void PTOCodegen::VisitExpr_(const ir::FloorDivPtr& op) {
  // Match FloorMod's floor semantics so q * divisor + remainder reconstructs
  // the dividend even when either operand is negative. PTOAS expands the native
  // floor operation into truncating division plus a conditional correction.
  const auto dtype = ir::GetScalarDtype(op);
  const bool signed_integer = dtype == DataType::INDEX || dtype.IsSignedInt();
  const bool truncation_is_exact = fs_->core.truncating_floor_div_mod.count(op.get()) != 0;
  VisitBinaryArithExpr(op, (signed_integer && !truncation_is_exact) ? "arith.floordivsi" : "arith.divsi",
                       "arith.divf");
}

void PTOCodegen::VisitExpr_(const ir::FloorModPtr& op) {
  // CanonicalSlotCollector proves these INDEX operands nonnegative. Preserve
  // the unsigned remainder PTOAS uses for slot synchronization, while ordinary
  // FloorMod expressions keep the signed floor correction below.
  if (fs_->core.unsigned_slot_remainders.count(op.get())) {
    VisitBinaryArithExpr(op, "arith.remui", "arith.remf");
    return;
  }
  const auto dtype = ir::GetScalarDtype(op);
  if ((dtype != DataType::INDEX && !dtype.IsSignedInt()) ||
      fs_->core.truncating_floor_div_mod.count(op.get())) {
    VisitBinaryArithExpr(op, "arith.remsi", "arith.remf");
    return;
  }

  const std::string type = GetTypeString(dtype);
  const std::string lhs = EmitArithOperand(op->left_, type);
  const std::string rhs = EmitArithOperand(op->right_, type);
  const std::string remainder = EmitArithBinaryOp("arith.remsi", lhs, rhs, type);
  const std::string zero = GetOrEmitConstant(int64_t{0}, dtype);

  // FloorMod follows the divisor's sign, whereas remsi follows the dividend's.
  // Correct only nonzero remainders with the opposite sign. A constant divisor
  // needs just one comparison; for example, -97 % 24 must be 23, not -1.
  const auto divisor = As<ir::ConstInt>(op->right_);
  int64_t divisor_value = divisor ? divisor->value_ : 0;
  // Interpret signless MLIR literals at their emitted signed width, including
  // EmitArithOperand's i32 narrowing (for example, 253 : i8 represents -3).
  if (dtype == DataType::INT8) {
    divisor_value = static_cast<uint8_t>(divisor_value);
    if (divisor_value >= 128) divisor_value -= 256;
  } else if (dtype == DataType::INT16) {
    divisor_value = static_cast<int16_t>(divisor_value);
  } else if (dtype == DataType::INT32) {
    divisor_value = static_cast<int32_t>(divisor_value);
  }
  std::string needs_correction;
  if (divisor && divisor_value != 0) {
    needs_correction = EmitArithCmpi(divisor_value > 0 ? "slt" : "sgt", remainder, zero, type);
  } else {
    const std::string remainder_negative = EmitArithCmpi("slt", remainder, zero, type);
    const std::string divisor_negative = EmitArithCmpi("slt", rhs, zero, type);
    const std::string signs_differ =
        EmitArithBinaryOp("arith.xori", remainder_negative, divisor_negative, "i1");
    const std::string nonzero = EmitArithCmpi("ne", remainder, zero, type);
    needs_correction = EmitArithBinaryOp("arith.andi", nonzero, signs_differ, "i1");
  }
  const std::string corrected = EmitArithBinaryOp("arith.addi", remainder, rhs, type);
  const std::string result = NewTemp();
  Emit(result + " = arith.select " + needs_correction + ", " + corrected + ", " + remainder + " : " + type);
  fs_->core.current_expr_value = result;
}

// ========================================================================
// Expression visitors - Comparisons
// ========================================================================

void PTOCodegen::VisitExpr_(const ir::EqPtr& op) { VisitCmpExpr(op, "eq"); }
void PTOCodegen::VisitExpr_(const ir::NePtr& op) { VisitCmpExpr(op, "ne"); }
void PTOCodegen::VisitExpr_(const ir::LtPtr& op) { VisitCmpExpr(op, "slt"); }
void PTOCodegen::VisitExpr_(const ir::LePtr& op) { VisitCmpExpr(op, "sle"); }
void PTOCodegen::VisitExpr_(const ir::GtPtr& op) { VisitCmpExpr(op, "sgt"); }
void PTOCodegen::VisitExpr_(const ir::GePtr& op) { VisitCmpExpr(op, "sge"); }

void PTOCodegen::VisitExpr_(const ir::CastPtr& op) {
  VisitExpr(op->operand_);
  std::string src = fs_->core.current_expr_value;

  ::pypto::DataType src_dtype = ir::GetScalarDtype(op->operand_);
  ::pypto::DataType dst_dtype = ir::GetScalarDtype(op);
  std::string src_type = GetTypeString(src_dtype);
  std::string dst_type = GetTypeString(dst_dtype);

  std::string result = NewTemp();
  bool src_is_index = (src_dtype == ::pypto::DataType::INDEX);
  bool dst_is_index = (dst_dtype == ::pypto::DataType::INDEX);
  bool src_is_float = src_dtype.IsFloat();
  bool dst_is_float = dst_dtype.IsFloat();

  bool src_is_uint = src_dtype.IsUnsignedInt();
  bool dst_is_uint = dst_dtype.IsUnsignedInt();

  std::string mlir_op;
  if (src_dtype == dst_dtype) {
    fs_->core.current_expr_value = src;
    return;
  } else if (simt_emitter_->InsideSimtFunction() && dst_dtype == DataType::BOOL) {
    // Numeric truth is nonzero (including NaN), not the low bit of an integer
    // or an fptosi conversion into i1. Keep Python scalar semantics in SIMT.
    std::string zero;
    if (src_is_uint) {
      const auto signless = NewTemp();
      const auto type = src_type.substr(1);
      Emit(signless + " = builtin.unrealized_conversion_cast " + src + " : " + src_type + " to " + type);
      src = signless;
      src_type = type;
      zero = NewTemp();
      Emit(zero + " = arith.constant 0 : " + type);
    } else {
      zero = src_is_float ? GetOrEmitConstant(0.0, src_dtype) : GetOrEmitConstant(int64_t{0}, src_dtype);
    }
    Emit(result + (src_is_float ? " = arith.cmpf une, " : " = arith.cmpi ne, ") + src + ", " + zero + " : " +
         src_type);
    fs_->core.current_expr_value = result;
    return;
  } else if (src_dtype == DataType::BOOL && (dst_dtype.IsInt() || dst_is_index || dst_is_float)) {
    // A logical BOOL is 0/1, whereas interpreting its i1 representation as
    // signed would make true equal -1. Normalize before numeric conversion.
    if (dst_is_index) {
      mlir_op = "arith.index_castui";
    } else if (dst_is_float) {
      // PTOAS can lower a direct i1-to-float cast to (float)bool, which A3
      // rejects. An i32 carrier preserves 0/1 and avoids that device cast.
      src = EmitCastToI32(op->operand_, src);
      src_type = "i32";
      mlir_op = "arith.sitofp";
    } else if (dst_is_uint) {
      // Arithmetic extensions require signless result types. Bridge to uiN
      // only after zero-extending the logical value to the matching iN.
      const std::string signless_dst = dst_type.substr(1);
      const std::string extended = NewTemp();
      Emit(extended + " = arith.extui " + src + " : i1 to " + signless_dst);
      Emit(result + " = builtin.unrealized_conversion_cast " + extended + " : " + signless_dst + " to " +
           dst_type);
      fs_->core.current_expr_value = result;
      return;
    } else {
      mlir_op = "arith.extui";
    }
  } else if (src_is_index || dst_is_index) {
    CHECK(!src_is_float && !dst_is_float) << "Cast between float and index types is not supported";
    // arith.index_cast requires signless integer types. For unsigned source/destination,
    // bridge via builtin.unrealized_conversion_cast (mirrors GetOrEmitConstant in pto_codegen.cpp).
    if (dst_is_uint) {
      // index -> uiN : arith.index_cast index -> iN, then bridge iN -> uiN
      std::string signless_dst = dst_type.substr(1);  // "ui32" -> "i32"
      std::string signless_tmp = NewTemp();
      Emit(signless_tmp + " = arith.index_cast " + src + " : " + src_type + " to " + signless_dst);
      Emit(result + " = builtin.unrealized_conversion_cast " + signless_tmp + " : " + signless_dst + " to " +
           dst_type);
      fs_->core.current_expr_value = result;
      return;
    }
    if (src_is_uint) {
      fs_->core.current_expr_value = EmitCastToIndex(op->operand_, src);
      return;
    }
    mlir_op = "arith.index_cast";
  } else if (src_is_float && dst_is_float) {
    if (simt_emitter_->InsideSimtFunction() && src_dtype.GetBit() == dst_dtype.GetBit()) {
      // FP16 and BF16 have equal width but different exponent/significand
      // layouts. arith.truncf cannot express this conversion directly.
      const auto wide = NewTemp();
      Emit(wide + " = arith.extf " + src + " : " + src_type + " to f32");
      src = wide;
      src_type = "f32";
      mlir_op = "arith.truncf";
    } else {
      mlir_op = (dst_dtype.GetBit() > src_dtype.GetBit()) ? "arith.extf" : "arith.truncf";
    }
  } else if (!src_is_float && !dst_is_float) {
    if (dst_dtype.GetBit() == src_dtype.GetBit()) {
      // MLIR arithmetic casts only change integer width and require signless
      // operands. Preserve the bits when crossing between uiN and iN.
      mlir_op = "builtin.unrealized_conversion_cast";
    } else if (dst_dtype.GetBit() > src_dtype.GetBit()) {
      mlir_op = src_is_uint ? "arith.extui" : "arith.extsi";
    } else {
      mlir_op = "arith.trunci";
    }
  } else if (!src_is_float && dst_is_float) {
    mlir_op = src_is_uint ? "arith.uitofp" : "arith.sitofp";
  } else {
    mlir_op = dst_is_uint ? "arith.fptoui" : "arith.fptosi";
  }

  // All arithmetic conversion operations require signless integer types.
  // Preserve the public unsigned ABI with bit-preserving bridges at the edges.
  if (mlir_op != "builtin.unrealized_conversion_cast") {
    if (src_is_uint) {
      const auto converted = NewTemp();
      Emit(converted + " = builtin.unrealized_conversion_cast " + src + " : " + src_type + " to " +
           src_type.substr(1));
      src = converted;
      src_type = src_type.substr(1);
    }
    if (dst_is_uint) {
      const auto converted = NewTemp();
      Emit(converted + " = " + mlir_op + " " + src + " : " + src_type + " to " + dst_type.substr(1));
      Emit(result + " = builtin.unrealized_conversion_cast " + converted + " : " + dst_type.substr(1) +
           " to " + dst_type);
      fs_->core.current_expr_value = result;
      return;
    }
  }
  Emit(result + " = " + mlir_op + " " + src + " : " + src_type + " to " + dst_type);
  fs_->core.current_expr_value = result;
}

std::string PTOCodegen::EmitCastToIndex(const ir::VarPtr& var, const std::string& mlir_name) {
  return EmitCastToIndex(std::static_pointer_cast<const ir::Expr>(var), mlir_name);
}

std::string PTOCodegen::EmitCastToIndex(const ir::ExprPtr& expr, const std::string& mlir_name) {
  if (auto scalar_type = As<ScalarType>(expr->GetType())) {
    CHECK(!scalar_type->dtype_.IsFloat()) << "EmitCastToIndex does not support floating-point types (got "
                                          << GetTypeString(scalar_type->dtype_) << ")";
    if (scalar_type->dtype_ != DataType::INDEX) {
      auto var = As<ir::Var>(expr);
      const std::string idx_name = var ? NewNamedTemp(var->name_hint_ + "_idx") : NewTemp();
      std::string src_type = GetTypeString(scalar_type->dtype_);
      std::string source = mlir_name;
      const bool is_unsigned = scalar_type->dtype_.IsUnsignedInt();
      if (is_unsigned) {
        // Arithmetic index casts require signless integer operands. Preserve
        // unsigned values with a bit-preserving bridge and zero extension.
        const std::string signless = src_type.substr(1);
        source = NewTemp();
        Emit(source + " = builtin.unrealized_conversion_cast " + mlir_name + " : " + src_type + " to " +
             signless);
        src_type = signless;
      }
      const std::string opcode = is_unsigned ? "arith.index_castui" : "arith.index_cast";
      Emit(idx_name + " = " + opcode + " " + source + " : " + src_type + " to index");
      return idx_name;
    }
  }
  return mlir_name;
}

std::string PTOCodegen::EmitCastToInt(const ir::ExprPtr& expr, const std::string& mlir_name,
                                      unsigned target_bits, const char* api_name) {
  const DataType target_dtype = target_bits == 64 ? DataType::INT64 : DataType::INT32;
  const std::string target_type = target_bits == 64 ? "i64" : "i32";
  if (auto scalar_type = As<ScalarType>(expr->GetType())) {
    CHECK(!scalar_type->dtype_.IsFloat()) << api_name << " does not support floating-point types (got "
                                          << GetTypeString(scalar_type->dtype_) << ")";
    if (scalar_type->dtype_ != target_dtype) {
      const bool is_unsigned = scalar_type->dtype_.IsUnsignedInt();
      std::string source_name = mlir_name;
      std::string src_type = GetTypeString(scalar_type->dtype_);
      if (is_unsigned) {
        std::string signless_name = NewTemp();
        std::string signless_type = src_type.substr(1);  // "uiN" -> "iN"
        Emit(signless_name + " = builtin.unrealized_conversion_cast " + source_name + " : " + src_type +
             " to " + signless_type);
        if (scalar_type->dtype_.GetBit() == target_bits) {
          return signless_name;
        }
        source_name = signless_name;
        src_type = signless_type;
      }

      std::string result_name = NewTemp();
      // Use arith.index_cast for index→iN, arith.trunci/extsi/extui for int→int.
      // MLIR arithmetic casts require signless integer operands, so unsigned
      // inputs are bridged to iN above before any width conversion.
      std::string mlir_op;
      if (scalar_type->dtype_ == DataType::INDEX) {
        mlir_op = "arith.index_cast";
      } else if (scalar_type->dtype_.GetBit() > target_bits) {
        mlir_op = "arith.trunci";
      } else {
        // BOOL is not an unsigned integer dtype, but still represents 0/1.
        mlir_op = (is_unsigned || scalar_type->dtype_ == DataType::BOOL) ? "arith.extui" : "arith.extsi";
      }
      Emit(result_name + " = " + mlir_op + " " + source_name + " : " + src_type + " to " + target_type);
      return result_name;
    }
  }
  return mlir_name;
}

std::string PTOCodegen::EmitCastToI32(const ir::ExprPtr& expr, const std::string& mlir_name) {
  return EmitCastToInt(expr, mlir_name, /*target_bits=*/32, "EmitCastToI32");
}

std::string PTOCodegen::EmitCastToI64(const ir::ExprPtr& expr, const std::string& mlir_name) {
  return EmitCastToInt(expr, mlir_name, /*target_bits=*/64, "EmitCastToI64");
}

// ========================================================================
// Expression visitors - Logical & Bitwise
// ========================================================================

void PTOCodegen::VisitExpr_(const ir::AndPtr& op) { VisitBinaryArithExpr(op, "arith.andi", "arith.andi"); }
void PTOCodegen::VisitExpr_(const ir::OrPtr& op) { VisitBinaryArithExpr(op, "arith.ori", "arith.ori"); }
void PTOCodegen::VisitExpr_(const ir::XorPtr& op) { VisitBinaryArithExpr(op, "arith.xori", "arith.xori"); }
void PTOCodegen::VisitExpr_(const ir::BitAndPtr& op) { VisitBinaryArithExpr(op, "arith.andi", "arith.andi"); }
void PTOCodegen::VisitExpr_(const ir::BitOrPtr& op) { VisitBinaryArithExpr(op, "arith.ori", "arith.ori"); }
void PTOCodegen::VisitExpr_(const ir::BitXorPtr& op) { VisitBinaryArithExpr(op, "arith.xori", "arith.xori"); }
void PTOCodegen::VisitExpr_(const ir::BitShiftLeftPtr& op) {
  VisitBinaryArithExpr(op, "arith.shli", "arith.shli");
}
void PTOCodegen::VisitExpr_(const ir::BitShiftRightPtr& op) {
  ::pypto::DataType dtype = ir::GetScalarDtype(op);
  std::string int_op = dtype.IsUnsignedInt() ? "arith.shrui" : "arith.shrsi";
  VisitBinaryArithExpr(op, int_op, int_op);
}

// ========================================================================
// Expression visitors - Other binary
// ========================================================================

void PTOCodegen::VisitExpr_(const ir::FloatDivPtr& op) {
  ::pypto::DataType dtype = ir::GetScalarDtype(op);
  std::string int_op = dtype.IsUnsignedInt() ? "arith.divui" : "arith.divsi";
  VisitBinaryArithExpr(op, int_op, "arith.divf");
}
void PTOCodegen::VisitExpr_(const ir::MinPtr& op) {
  ::pypto::DataType dtype = ir::GetScalarDtype(op);
  std::string int_op = dtype.IsUnsignedInt() ? "arith.minui" : "arith.minsi";
  VisitBinaryArithExpr(op, int_op, "arith.minimumf");
}
void PTOCodegen::VisitExpr_(const ir::MaxPtr& op) {
  ::pypto::DataType dtype = ir::GetScalarDtype(op);
  std::string int_op = dtype.IsUnsignedInt() ? "arith.maxui" : "arith.maxsi";
  VisitBinaryArithExpr(op, int_op, "arith.maximumf");
}

void PTOCodegen::VisitExpr_(const ir::PowPtr& op) {
  const auto exponent = As<ir::ConstInt>(op->right_);
  const auto dtype = ir::GetScalarDtype(op);
  CHECK_SPAN(exponent && exponent->value_ >= 0 && (dtype.IsInt() || dtype == DataType::INDEX), op->span_)
      << "PTO integer power requires a nonnegative constant integer exponent";
  const auto result_type = GetTypeString(dtype);
  const auto arithmetic_type = dtype.IsUnsignedInt() ? result_type.substr(1) : result_type;
  auto base = EmitArithOperand(op->left_, arithmetic_type);
  auto value = NewTemp();
  Emit(value + " = arith.constant 1 : " + arithmetic_type);
  auto remaining = static_cast<uint64_t>(exponent->value_);
  // Exponentiation by squaring emits O(log exponent) scalar operations without
  // adding a loop or changing hardware-loop nesting.
  while (remaining != 0) {
    if ((remaining & 1U) != 0) value = EmitArithBinaryOp("arith.muli", value, base, arithmetic_type);
    remaining >>= 1;
    if (remaining != 0) base = EmitArithBinaryOp("arith.muli", base, base, arithmetic_type);
  }
  if (dtype.IsUnsignedInt()) {
    const auto converted = NewTemp();
    Emit(converted + " = builtin.unrealized_conversion_cast " + value + " : " + arithmetic_type + " to " +
         result_type);
    value = converted;
  }
  fs_->core.current_expr_value = value;
}

// ========================================================================
// Expression visitors - Unary
// ========================================================================

void PTOCodegen::VisitExpr_(const ir::NotPtr& op) {
  VisitExpr(op->operand_);
  std::string src = fs_->core.current_expr_value;
  ::pypto::DataType src_dtype = ir::GetScalarDtype(op->operand_);
  std::string src_type = GetTypeString(src_dtype);
  if (src_dtype.IsUnsignedInt()) {
    const auto converted = NewTemp();
    Emit(converted + " = builtin.unrealized_conversion_cast " + src + " : " + src_type + " to " +
         src_type.substr(1));
    src = converted;
    src_type = src_type.substr(1);
  }
  std::string zero = NewTemp();
  std::string result = NewTemp();
  if (src_dtype.IsFloat()) {
    Emit(zero + " = arith.constant 0.0 : " + src_type);
    Emit(result + " = arith.cmpf oeq, " + src + ", " + zero + " : " + src_type);
  } else {
    Emit(zero + " = arith.constant 0 : " + src_type);
    Emit(result + " = arith.cmpi eq, " + src + ", " + zero + " : " + src_type);
  }
  fs_->core.current_expr_value = result;
}

void PTOCodegen::VisitExpr_(const ir::NegPtr& op) {
  VisitExpr(op->operand_);
  std::string src = fs_->core.current_expr_value;
  ::pypto::DataType dtype = ir::GetScalarDtype(op);
  std::string type_str = GetTypeString(dtype);
  std::string result = NewTemp();
  if (dtype.IsUnsignedInt()) {
    const auto converted = NewTemp();
    Emit(converted + " = builtin.unrealized_conversion_cast " + src + " : " + type_str + " to " +
         type_str.substr(1));
    const auto zero = NewTemp();
    const auto negated = NewTemp();
    Emit(zero + " = arith.constant 0 : " + type_str.substr(1));
    Emit(negated + " = arith.subi " + zero + ", " + converted + " : " + type_str.substr(1));
    Emit(result + " = builtin.unrealized_conversion_cast " + negated + " : " + type_str.substr(1) + " to " +
         type_str);
    fs_->core.current_expr_value = result;
    return;
  }
  if (dtype.IsFloat()) {
    Emit(result + " = arith.negf " + src + " : " + type_str);
  } else {
    std::string zero = NewTemp();
    Emit(zero + " = arith.constant 0 : " + type_str);
    Emit(result + " = arith.subi " + zero + ", " + src + " : " + type_str);
  }
  fs_->core.current_expr_value = result;
}

void PTOCodegen::VisitExpr_(const ir::AbsPtr& op) {
  VisitExpr(op->operand_);
  std::string src = fs_->core.current_expr_value;
  ::pypto::DataType dtype = ir::GetScalarDtype(op);
  if (dtype.IsUnsignedInt()) return;
  std::string type_str = GetTypeString(dtype);
  std::string result = NewTemp();
  if (dtype.IsFloat()) {
    Emit(result + " = math.absf " + src + " : " + type_str);
  } else {
    Emit(result + " = math.absi " + src + " : " + type_str);
  }
  fs_->core.current_expr_value = result;
}

void PTOCodegen::VisitExpr_(const ir::BitNotPtr& op) {
  VisitExpr(op->operand_);
  std::string src = fs_->core.current_expr_value;
  ::pypto::DataType dtype = ir::GetScalarDtype(op);
  std::string type_str = GetTypeString(dtype);
  const bool unsigned_value = dtype.IsUnsignedInt();
  const auto arithmetic_type = unsigned_value ? type_str.substr(1) : type_str;
  if (unsigned_value) {
    const auto signless = NewTemp();
    Emit(signless + " = builtin.unrealized_conversion_cast " + src + " : " + type_str + " to " +
         arithmetic_type);
    src = signless;
  }
  std::string all_ones = NewTemp();
  Emit(all_ones + " = arith.constant -1 : " + arithmetic_type);
  std::string result = NewTemp();
  Emit(result + " = arith.xori " + src + ", " + all_ones + " : " + arithmetic_type);
  if (unsigned_value) {
    const auto converted = NewTemp();
    Emit(converted + " = builtin.unrealized_conversion_cast " + result + " : " + arithmetic_type + " to " +
         type_str);
    result = converted;
  }
  fs_->core.current_expr_value = result;
}

}  // namespace codegen
}  // namespace pypto
