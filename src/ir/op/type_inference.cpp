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

#include "pypto/ir/type_inference.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/cube_operand_types.h"
#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/call_tensor_shape.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verification_error.h"

namespace pypto {
namespace ir {

namespace {

/// The per-thread analyzer this file proves and folds with.
///
/// One analyzer is shared rather than one per helper, so repeated calls on the
/// slow path (e.g. per-dim inside BroadcastShapes) reuse sub-analyzer state
/// instead of paying full setup per call.
arith::Analyzer& GeneralAnalyzer() {
  thread_local arith::Analyzer analyzer;
  return analyzer;
}

/// Bind, for as long as it is in scope, every *whole dimension* that is a bare
/// symbol to `[0, +inf)`.
///
/// A shape or valid_shape dimension is a count of elements, so a Var standing
/// alone as one cannot be negative. The rule deliberately stops there and does
/// not descend: being an extent is a property of the dimension, not of every
/// variable that helps compute it. `valid = max(-x, 0)` is a legal dynamic
/// extent over a signed runtime scalar, and assuming `x >= 0` would fold it to
/// a constant `0` — silently shrinking the region (issue #2500).
///
/// Offsets are never bound here. An offset is ordinary signed index arithmetic,
/// and `max(x, 0)` there is a deliberate clamp whose whole point is that `x` can
/// be negative.
class DimensionSymbolScope {
 public:
  DimensionSymbolScope(arith::Analyzer* analyzer,
                       std::initializer_list<const std::vector<ExprPtr>*> dimension_vectors)
      : analyzer_(analyzer) {
    for (const auto* dims : dimension_vectors) {
      if (dims == nullptr) continue;
      for (const auto& dim : *dims) {
        auto var = AsVarLike(dim);
        if (!var) continue;
        auto scalar_type = As<ScalarType>(var->GetType());
        if (!scalar_type || !scalar_type->dtype_.IsInt()) continue;
        if (analyzer_->const_int_bound(dim).is_non_negative()) continue;
        analyzer_->const_int_bound.Update(var, {0, arith::ConstIntBound::kPosInf});
        bound_.push_back(var);
      }
    }
  }

  ~DimensionSymbolScope() {
    for (auto it = bound_.rbegin(); it != bound_.rend(); ++it) {
      analyzer_->const_int_bound.Unbind(*it);
    }
  }

  DimensionSymbolScope(const DimensionSymbolScope&) = delete;
  DimensionSymbolScope& operator=(const DimensionSymbolScope&) = delete;

 private:
  arith::Analyzer* analyzer_;
  std::vector<VarPtr> bound_;
};

}  // namespace

BroadcastResult BroadcastShapes(const std::vector<ExprPtr>& shape1, const std::vector<ExprPtr>& shape2) {
  // Handle empty shapes
  if (shape1.empty() && shape2.empty()) {
    return BroadcastResult::Success({});
  }
  if (shape1.empty()) {
    return BroadcastResult::Success(shape2);
  }
  if (shape2.empty()) {
    return BroadcastResult::Success(shape1);
  }

  // Broadcast from right to left
  size_t max_ndim = std::max(shape1.size(), shape2.size());
  std::vector<ExprPtr> result_shape;
  result_shape.reserve(max_ndim);

  for (size_t i = 0; i < max_ndim; ++i) {
    // Get dimensions from right to left
    int64_t idx1 = static_cast<int64_t>(shape1.size()) - 1 - i;  // NOLINT
    int64_t idx2 = static_cast<int64_t>(shape2.size()) - 1 - i;  // NOLINT

    ExprPtr dim1 = (idx1 >= 0) ? shape1[idx1] : nullptr;
    ExprPtr dim2 = (idx2 >= 0) ? shape2[idx2] : nullptr;

    // If one dimension is missing, use the other
    if (!dim1) {
      result_shape.push_back(dim2);
      continue;
    }
    if (!dim2) {
      result_shape.push_back(dim1);
      continue;
    }

    // Check if dimensions are equal
    if (DimensionsEqual(dim1, dim2)) {
      result_shape.push_back(dim1);
      continue;
    }

    // Check if either dimension is 1 (broadcastable)
    auto const_dim1 = GetConstantDimension(dim1);
    auto const_dim2 = GetConstantDimension(dim2);

    if (const_dim1 && *const_dim1 == 1) {
      result_shape.push_back(dim2);
      continue;
    }
    if (const_dim2 && *const_dim2 == 1) {
      result_shape.push_back(dim1);
      continue;
    }

    // Dimensions are incompatible for broadcasting
    std::ostringstream oss;
    oss << "Cannot broadcast shapes: dimension " << i << " mismatch";
    return BroadcastResult::Failure(oss.str());
  }

  // Reverse result since we built it from right to left
  std::reverse(result_shape.begin(), result_shape.end());
  return BroadcastResult::Success(std::move(result_shape));
}

std::optional<DataType> PromoteDataTypes(DataType dtype1, DataType dtype2) {
  // If types are the same, return that type
  if (dtype1 == dtype2) {
    return dtype1;
  }

  // Float types take precedence
  bool is_float1 = dtype1.IsFloat();
  bool is_float2 = dtype2.IsFloat();

  if (is_float1 && !is_float2) {
    return dtype1;
  }
  if (is_float2 && !is_float1) {
    return dtype2;
  }

  // Both are floats or both are integers
  // Return the larger type
  size_t bits1 = dtype1.GetBit();
  size_t bits2 = dtype2.GetBit();

  if (bits1 > bits2) {
    return dtype1;
  }
  if (bits2 > bits1) {
    return dtype2;
  }

  // Same size - prefer signed over unsigned for integers
  if (!is_float1 && dtype1.IsSignedInt()) {
    return dtype1;
  }
  if (!is_float2 && dtype2.IsSignedInt()) {
    return dtype2;
  }

  // Default to first type
  return dtype1;
}

bool CheckTypeCompatibility(const TypePtr& type1, const TypePtr& type2) {
  // Check if both are scalar types
  auto scalar1 = As<ScalarType>(type1);
  auto scalar2 = As<ScalarType>(type2);
  if (scalar1 && scalar2) {
    return true;
  }

  // Check if both are tensor types
  auto tensor1 = As<TensorType>(type1);
  auto tensor2 = As<TensorType>(type2);
  if (tensor1 && tensor2) {
    return true;
  }

  // Check if both are tile types
  auto tile1 = As<TileType>(type1);
  auto tile2 = As<TileType>(type2);
  if (tile1 && tile2) {
    return true;
  }

  // Types are not compatible
  return false;
}

std::optional<DataType> ExtractDataType(const TypePtr& type) {
  // Try ScalarType
  if (auto scalar = As<ScalarType>(type)) {
    return scalar->dtype_;
  }

  // Try TensorType
  if (auto tensor = As<TensorType>(type)) {
    return tensor->dtype_;
  }

  // Try TileType
  if (auto tile = As<TileType>(type)) {
    return tile->dtype_;
  }

  return std::nullopt;
}

std::vector<ExprPtr> ExtractShape(const TypePtr& type) {
  // Try TensorType
  if (auto tensor = As<TensorType>(type)) {
    return tensor->shape_;
  }

  // Try TileType
  if (auto tile = As<TileType>(type)) {
    return tile->shape_;
  }

  // Not a shaped type
  return {};
}

std::optional<int64_t> GetConstantDimension(const ExprPtr& dim) {
  // Try to cast to ConstInt
  if (auto const_int = As<ConstInt>(dim)) {
    return const_int->value_;
  }

  // Not a constant
  return std::nullopt;
}

bool DimensionsEqual(const ExprPtr& dim1, const ExprPtr& dim2) {
  // Pointer equality (same object)
  if (dim1 == dim2) {
    return true;
  }

  // Try constant comparison
  auto const1 = GetConstantDimension(dim1);
  auto const2 = GetConstantDimension(dim2);

  if (const1 && const2) {
    return *const1 == *const2;
  }

  // For symbolic dimensions, prove equality via expression simplification.
  // Handles cases like `(x + 64) - x` vs `(x + 128) - (x + 64)` which both
  // reduce to 64 but are not structurally identical.
  arith::Analyzer& analyzer = GeneralAnalyzer();
  return analyzer.CanProveEqual(dim1, dim2);
}

namespace {
bool AreComparableIntegerScalarExprs(const ExprPtr& lhs, const ExprPtr& rhs) {
  if (!lhs || !rhs) {
    return false;
  }
  auto lhs_type = As<ScalarType>(lhs->GetType());
  auto rhs_type = As<ScalarType>(rhs->GetType());
  if (!lhs_type || !rhs_type || !lhs_type->dtype_.IsInt() || !rhs_type->dtype_.IsInt()) {
    return false;
  }
  return lhs_type->dtype_.IsSignedInt() == rhs_type->dtype_.IsSignedInt();
}

// The zero extent every valid-shape bound is compared against. Cached because it is otherwise
// rebuilt per dimension on a hot construction path; ConstInt is immutable, so sharing it is safe.
const ExprPtr& ZeroExtent() {
  static const ExprPtr zero = std::make_shared<ConstInt>(0, DataType::INDEX, Span::unknown());
  return zero;
}

// True when `extent` is provably zero, i.e. the region it bounds is empty.
//
// A constant is compared by value rather than routed through ProveValidExtentEqual. That helper
// only decides extents of matching signedness, so an *unsigned* zero -- e.g. a UINT64 valid_rows
// from set_validshape -- against the signed INDEX zero comes back kUnknown, which would let exactly
// the empty region this predicate exists to catch through. Symbolic extents are compared against a
// zero of their own dtype so the analyzer can decide them at all.
bool IsProvablyEmptyExtent(const ExprPtr& extent) {
  if (!extent) {
    return false;
  }
  if (const auto constant = GetConstantDimension(extent)) {
    return *constant == 0;
  }
  auto scalar_type = As<ScalarType>(extent->GetType());
  if (!scalar_type || !scalar_type->dtype_.IsInt()) {
    return false;
  }
  const auto zero = std::make_shared<ConstInt>(0, scalar_type->dtype_, Span::unknown());
  return ProveValidExtentEqual(extent, zero) == ProofResult::kTrue;
}
}  // namespace

ProofResult ProveValidExtentEqual(const ExprPtr& lhs, const ExprPtr& rhs) {
  if (!AreComparableIntegerScalarExprs(lhs, rhs)) {
    return ProofResult::kUnknown;
  }
  if (AreExprsEqual(lhs, rhs)) {
    return ProofResult::kTrue;
  }

  arith::Analyzer& analyzer = GeneralAnalyzer();
  if (analyzer.CanProveEqual(lhs, rhs)) {
    return ProofResult::kTrue;
  }
  if (analyzer.CanProve(MakeNe(lhs, rhs))) {
    return ProofResult::kFalse;
  }
  return ProofResult::kUnknown;
}

bool BroadcastValidRegionsAgree(const TileType& lhs, const TileType& rhs) {
  const auto left = tile_view_semantics::GetEffectiveTileView(lhs).valid_shape;
  const auto right = tile_view_semantics::GetEffectiveTileView(rhs).valid_shape;
  if (left.size() != lhs.shape_.size() || right.size() != rhs.shape_.size()) return false;
  const auto rank = std::max(left.size(), right.size());
  for (size_t offset = 0; offset < rank; ++offset) {
    if (offset >= left.size() || offset >= right.size()) continue;
    const auto l = left.size() - 1 - offset;
    const auto r = right.size() - 1 - offset;
    const auto left_dim = As<ConstInt>(lhs.shape_[l]);
    const auto right_dim = As<ConstInt>(rhs.shape_[r]);
    const bool left_singleton = left_dim && left_dim->value_ == 1;
    const bool right_singleton = right_dim && right_dim->value_ == 1;
    if (left_singleton && ProveValidExtentEqual(left[l], lhs.shape_[l]) != ProofResult::kTrue) return false;
    if (right_singleton && ProveValidExtentEqual(right[r], rhs.shape_[r]) != ProofResult::kTrue) return false;
    if (left_singleton || right_singleton) continue;
    // Use the same proof as operator valid-shape checks. Equivalent expressions
    // such as n and n + 0 need not have identical IR structure.
    if (ProveValidExtentEqual(left[l], right[r]) != ProofResult::kTrue) return false;
  }
  return true;
}

ProofResult ProveValidExtentLessEqual(const ExprPtr& lhs, const ExprPtr& rhs) {
  if (!AreComparableIntegerScalarExprs(lhs, rhs)) {
    return ProofResult::kUnknown;
  }
  if (AreExprsEqual(lhs, rhs)) {
    return ProofResult::kTrue;
  }

  arith::Analyzer& analyzer = GeneralAnalyzer();
  if (analyzer.CanProve(MakeLe(lhs, rhs))) {
    return ProofResult::kTrue;
  }
  if (analyzer.CanProve(MakeGt(lhs, rhs))) {
    return ProofResult::kFalse;
  }
  return ProofResult::kUnknown;
}

bool IsBroadcastable(const ExprPtr& source_dim, const ExprPtr& target_dim) {
  // If dimensions are equal, they're broadcastable
  if (DimensionsEqual(source_dim, target_dim)) {
    return true;
  }

  // Check if source is constant 1
  auto const_source = GetConstantDimension(source_dim);
  if (const_source && *const_source == 1) {
    return true;
  }

  // Check if target is constant 1
  auto const_target = GetConstantDimension(target_dim);
  if (const_target && *const_target == 1) {
    return true;
  }

  return false;
}

std::string FormatShape(const std::vector<ExprPtr>& shape) {
  if (shape.empty()) {
    return "[]";
  }

  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      oss << ", ";
    }
    oss << PythonPrint(shape[i]);
  }
  oss << "]";
  return oss.str();
}

std::vector<ValidShapeBoundsError> ValidateValidShapeBounds(const std::vector<ExprPtr>& valid,
                                                            const std::vector<ExprPtr>& physical,
                                                            const std::string& type_kind) {
  if (valid.empty()) {
    return {};
  }

  if (valid.size() != physical.size()) {
    std::ostringstream msg;
    msg << type_kind << " valid_shape rank mismatch: got rank " << valid.size() << " " << FormatShape(valid)
        << ", but physical shape has rank " << physical.size() << " " << FormatShape(physical);
    return {{ValidShapeBoundsViolation::kRankMismatch, std::nullopt, msg.str()}};
  }

  std::vector<ValidShapeBoundsError> errors;
  const ExprPtr& zero = ZeroExtent();
  for (size_t i = 0; i < valid.size(); ++i) {
    if (ProveValidExtentLessEqual(zero, valid[i]) == ProofResult::kFalse) {
      std::ostringstream msg;
      msg << type_kind << " valid_shape dimension " << i << " has provably negative extent "
          << PythonPrint(valid[i]) << "; expected 0 <= valid_shape[" << i << "] <= shape[" << i << "] ("
          << PythonPrint(physical[i]) << ")";
      errors.push_back({ValidShapeBoundsViolation::kNegativeExtent, i, msg.str()});
    }
    if (ProveValidExtentLessEqual(valid[i], physical[i]) == ProofResult::kFalse) {
      std::ostringstream msg;
      msg << type_kind << " valid_shape dimension " << i << " extent " << PythonPrint(valid[i])
          << " provably exceeds physical shape extent " << PythonPrint(physical[i]);
      errors.push_back({ValidShapeBoundsViolation::kExceedsPhysicalExtent, i, msg.str()});
    }
  }
  return errors;
}

void ValidateDmaInnerStride(const TensorTypePtr& tensor, const Span& span, const std::string& op_name,
                            bool transpose) {
  if (!tensor->tensor_view_) return;
  const auto& view = *tensor->tensor_view_;
  if (!transpose &&
      (view.stride.empty() || (view.layout != TensorLayout::ND && view.layout != TensorLayout::DN))) {
    return;
  }
  const auto strides = view.stride.empty()
                           ? tensor_view_semantics::BuildLogicalStridesFromLayout(tensor->shape_, view.layout)
                           : view.stride;
  const size_t trailing_axes = !transpose && view.layout == TensorLayout::DN ? 2 : 1;
  CHECK_SPAN(strides.size() == tensor->shape_.size() && strides.size() >= trailing_axes, span)
      << op_name << ": invalid tensor stride rank";
  const auto& stride = strides[strides.size() - trailing_axes];
  auto one = std::make_shared<ConstInt>(1, DataType::INDEX, span);
  CHECK_SPAN(arith::Analyzer().CanProveEqual(stride, one), span)
      << op_name
      << ": PTO-ISA native tile DMA does not support a non-unit physical inner stride; "
         "the inner stride must be provably 1";
}

void CheckGatherRowOperands(const std::vector<ExprPtr>& args,
                            const std::vector<std::pair<std::string, std::any>>& kwargs,
                            const std::string& op_name) {
  const auto cache = GetKwargOr<int>(kwargs, "cache", 0);
  CHECK_SPAN(IsTileCachePolicy(cache), args[1]->span_)
      << op_name << " requires a tile load CachePolicy, got " << cache
      << ". DCACHE_BYPASS applies only to scalar tensor.read/write";
  auto shapes = As<MakeTuple>(args[4]);
  CHECK(shapes) << "The operator " << op_name << " requires shapes to be a literal tuple, but got "
                << args[4]->TypeName();
  for (size_t i = 0; i < shapes->elements_.size(); ++i) {
    CHECK(As<ConstInt>(shapes->elements_[i]))
        << "The operator " << op_name << " requires shapes[" << i
        << "] to be a compile-time constant (it sizes pto.subview, whose sizes is a static attribute), "
           "but got a runtime value. Pass a dynamic row count through valid_shape instead — it keeps "
           "the window (and so the tile allocation and box alignment) static while varying only the "
           "transfer length.";
  }
  if (args.size() < 6) return;

  auto valid = As<MakeTuple>(args[5]);
  CHECK(valid) << "The operator " << op_name << " requires valid_shape to be a literal tuple, but got "
               << args[5]->TypeName();
  // Rank must be checked here, not left to ValidateValidShapeBounds: that helper
  // reads an *empty* valid shape as "implicitly fully valid" and accepts it, which
  // is right for a type's valid_shape but wrong for an explicit operand — an empty
  // one would sail past deduction and trip an INTERNAL_CHECK in the backend.
  CHECK(valid->elements_.size() == shapes->elements_.size())
      << "The operator " << op_name << " requires valid_shape to have the same rank as shapes ("
      << shapes->elements_.size() << "), but got rank " << valid->elements_.size();
  // The bounds proofs below return "unknown" for a non-integer scalar rather than
  // rejecting it, so a literal like [1.5, 128] would otherwise reach lowering as a
  // fractional transfer extent.
  for (size_t i = 0; i < valid->elements_.size(); ++i) {
    auto dtype = ExtractDataType(valid->elements_[i]->GetType());
    CHECK(dtype.has_value() && !dtype->IsFloat())
        << "The operator " << op_name << " requires valid_shape[" << i
        << "] to be an integer extent, but got "
        << (dtype.has_value() ? dtype->ToString() : valid->elements_[i]->GetType()->TypeName());
  }

  bool transpose = false;
  for (const auto& [k, v] : kwargs) {
    if (k == "transpose") transpose = AnyCast<bool>(v, "transpose");
  }
  if (transpose) {
    for (const auto& elem : valid->elements_) {
      CHECK(As<ConstInt>(elem))
          << "The operator " << op_name
          << " does not support a dynamic valid_shape together with transpose=True (the DN2NZ per-row "
             "path would need a runtime column extent on a boxed NZ tile). Use a static valid_shape "
             "with transpose=True, or gather without transpose and read the operand with "
             "matmul(b_trans=True).";
    }
  }

  // Report every violation at once rather than only the first — the messages
  // already carry the op name and dimension index.
  const auto errors = ValidateValidShapeBounds(valid->elements_, shapes->elements_, op_name);
  if (errors.empty()) return;
  std::ostringstream msg;
  for (size_t i = 0; i < errors.size(); ++i) {
    if (i > 0) msg << "; ";
    msg << errors[i].message;
  }
  throw ValueError(msg.str());
}

void CheckMatmulInitCond(const std::vector<ExprPtr>& args, size_t index, const std::string& op_name) {
  if (args.size() <= index) return;
  const auto& cond = args[index];
  auto scalar_type = As<ScalarType>(cond->GetType());
  CHECK(scalar_type) << "The operator " << op_name << " requires init_cond to be a boolean scalar, but got "
                     << cond->GetType()->TypeName();
  CHECK(scalar_type->dtype_ == DataType::BOOL)
      << "The operator " << op_name << " requires init_cond to have dtype BOOL, but got "
      << scalar_type->dtype_.ToString()
      << ". Write a comparison such as `k == 0` rather than passing the index itself.";
}

void CheckMatmulTf32Mode(const std::vector<std::pair<std::string, std::any>>& kwargs, DataType lhs,
                         DataType rhs, size_t lhs_rank, size_t rhs_rank, const Span& span,
                         const std::string& op_name) {
  for (const auto& [key, value] : kwargs) {
    if (key != "tf32_mode") continue;
    const auto mode = AnyCast<std::string>(value, "tf32_mode");
    CHECK_SPAN(mode == "round_even" || mode == "round_away", span)
        << op_name << " tf32_mode must be 'round_even' or 'round_away', got '" << mode << "'";
    CHECK_SPAN(lhs == DataType::FP32 && rhs == DataType::FP32, span)
        << op_name << " tf32_mode requires FP32 lhs and rhs operands";
    CHECK_SPAN(lhs_rank == 2 && rhs_rank == 2, span)
        << op_name << " tf32_mode currently requires 2D operands";
  }
}

DataType MatmulAccumulatorDataType(DataType lhs, DataType rhs) {
  if (const auto* pair = backend::FindCubeOperandPair(backend::CubeOpFamily::kMatmul, lhs, rhs)) {
    return pair->accumulator;
  }
  return (lhs.IsFloat() && rhs.IsFloat()) ? DataType::FP32 : DataType::INT32;
}

DataType ValidateMatmulOperandDataTypes(DataType lhs, DataType rhs, const std::string& op_name) {
  const auto* pair = backend::FindCubeOperandPair(backend::CubeOpFamily::kMatmul, lhs, rhs);
  CHECK(pair) << "The operator " << op_name << " requires a supported Cube operand pair ("
              << backend::DescribeCubeOperandPairs(backend::CubeOpFamily::kMatmul) << "), but got "
              << lhs.ToString() << " x " << rhs.ToString();
  return pair->accumulator;
}

bool CubeWritebackSupportsDataType(DataType accumulator, DataType out) {
  if (out == accumulator) return true;
  // The one no-scale FIXPIPE conversion: the f32 accumulator narrowed on the way
  // out. An INT32 accumulator has no unscaled target but INT32 itself.
  return accumulator == DataType::FP32 && (out == DataType::FP16 || out == DataType::BF16);
}

static ExprPtr GetFixpipeOperand(const CallPtr& call) {
  if (!call) return nullptr;
  const size_t n = call->args_.size();
  const bool has_operand = (n >= 4 && (IsOp(call, "tile.store") || IsOp(call, "tile.tpush_to_aiv_direct"))) ||
                           (n == 4 && IsOp(call, "tile.assemble")) ||
                           (n == 5 && IsOp(call, "tile.extract")) || (n == 2 && IsOp(call, "tile.move"));
  return has_operand ? call->args_.back() : nullptr;
}

ExprPtr GetFixpipeScaleOperand(const CallPtr& call) {
  const auto operand = GetFixpipeOperand(call);
  return operand && As<TileType>(operand->GetType()) ? operand : nullptr;
}

ExprPtr GetFixpipeScalarOperand(const CallPtr& call) {
  const auto operand = GetFixpipeOperand(call);
  return operand && As<ScalarType>(operand->GetType()) ? operand : nullptr;
}

bool HasFixpipeScale(const CallPtr& call) {
  return call && (GetFixpipeScaleOperand(call) || GetFixpipeScalarOperand(call) ||
                  GetOptionalDoubleKwarg(call->kwargs_, "pre_quant").has_value());
}

bool HasPackedFixpipeControl(const CallPtr& call) {
  if (GetFixpipeScaleOperand(call)) return true;
  const auto word = GetFixpipeScalarOperand(call);
  const auto type = word ? As<ScalarType>(word->GetType()) : nullptr;
  return type && (type->dtype_ == DataType::INT64 || type->dtype_ == DataType::UINT64);
}

bool CubeMatWritebackUsesFixpipe(DataType accumulator, DataType target, bool has_pre_quant) {
  // A scale has no other instruction to ride: it selects the quantizing form of
  // `pto.tinsert` whatever the dtypes are.
  if (has_pre_quant) return true;
  // Otherwise only a *conversion* engages the fix-pipe. A same-dtype Acc->Mat
  // move is a plain MTE1 copy, so it is excluded even though the unscaled
  // conversion table (which also serves the Acc->GM store, where an unconverted
  // write is still a fix-pipe drain) reports the identity pair as supported.
  return target != accumulator && CubeWritebackSupportsDataType(accumulator, target);
}

const char* DescribeCubeWritebackScaledConversion(DataType accumulator, DataType out) {
  if (accumulator.IsFloat()) return "a quantization";
  return out.IsFloat() ? "a dequantization" : "a requantization";
}

void CheckReductionInputNonEmpty(const std::vector<ExprPtr>& valid, const std::string& op_name,
                                 const Span& span) {
  for (size_t i = 0; i < valid.size(); ++i) {
    // Only a *provable* zero rejects; an unproved symbolic extent is accepted.
    CHECK_SPAN(!IsProvablyEmptyExtent(valid[i]), span)
        << op_name << ": input valid extent on axis " << i << " is 0 (valid_shape " << FormatShape(valid)
        << "), so the reduction has no real data to consume. The backend reduction kernels require a "
           "non-empty valid region on every axis and assert on an empty one, and an empty region also "
           "leaves max/min with no value to return. Widen the valid region, or guard the reduction so "
           "it does not run when the axis can be empty.";
  }
}

// ============================================================================
// Tuple operand decoding
// ============================================================================

std::vector<ExprPtr> ExtractTupleElements(const ExprPtr& tuple_expr, size_t rank) {
  if (auto make_tuple = As<MakeTuple>(tuple_expr)) {
    return make_tuple->elements_;
  }
  std::vector<ExprPtr> elements;
  elements.reserve(rank);
  for (size_t i = 0; i < rank; ++i) {
    elements.emplace_back(
        std::make_shared<TupleGetItemExpr>(tuple_expr, static_cast<int>(i), tuple_expr->span_));
  }
  return elements;
}

// ============================================================================
// Window-read valid-region intersection
// ============================================================================

const std::vector<ExprPtr>& GetEffectiveTensorValidShape(const TensorType& type) {
  if (type.tensor_view_ && !type.tensor_view_->valid_shape.empty()) {
    return type.tensor_view_->valid_shape;
  }
  return type.shape_;
}

namespace {

/// Zero, in the dtype the analyzer compares extents in.
ExprPtr IndexZero() {
  static const ExprPtr zero = std::make_shared<ConstInt>(0, DataType::INDEX, Span::unknown());
  return zero;
}

/// Fold an expression through the arithmetic analyzer so constants collapse.
///
/// Deliberately the *general* analyzer despite the name: callers fold sums that
/// carry an offset -- `WriteFarEdge` returns `offset + extent`, and the reach
/// helpers fold `offset + reach` -- and an offset's variables are signed.
ExprPtr FoldExtent(const ExprPtr& expr) {
  arith::Analyzer& analyzer = GeneralAnalyzer();
  return analyzer.Simplify(expr);
}

/// Return `lhs` when it is provably the smaller of the two, `rhs` when it is
/// provably the smaller, and a folded `min` only when neither is settled.
ExprPtr MinExtent(const ExprPtr& lhs, const ExprPtr& rhs, const Span& span) {
  if (ProveValidExtentLessEqual(lhs, rhs) == ProofResult::kTrue) {
    return lhs;
  }
  if (ProveValidExtentLessEqual(rhs, lhs) == ProofResult::kTrue) {
    return rhs;
  }
  return FoldExtent(MakeMin(lhs, rhs, span));
}

/// The extent of dimension `i` that a read must keep inside its source.
///
/// Under kExactWindow nothing trims the window, so all of it has to fit,
/// however small an explicit valid_shape may be.
///
/// Under kClampedWindow the window is trimmed for us — codegen clamps a
/// tensor.slice view to the parent, and a tile.load DMA fetches only the valid
/// extent — so the window may deliberately overhang and what has to fit is the
/// extent actually read: the explicit request when the caller made one (a padded
/// fixed-width window with a declared valid_shape is the standard idiom), and the
/// window itself when they did not, since then the read implicitly claims all of it.
const ExprPtr& BoundsReach(const WindowReadValidShapeParams& p, size_t i) {
  if (p.kind == WindowReadKind::kExactWindow || p.requested_valid.empty()) {
    return p.window[i];
  }
  return p.requested_valid[i];
}

/// Whether the analyzer can do integer arithmetic on this expression at all.
/// Extents reaching an operator are normally integer scalars, but an operand may
/// be an arbitrary expression (a tuple, say) that no proof obligation is defined
/// over; such a dimension is simply undecidable rather than a bounds violation.
bool IsIntegerScalarExpr(const ExprPtr& expr) {
  if (!expr) {
    return false;
  }
  auto scalar_type = As<ScalarType>(expr->GetType());
  return scalar_type && scalar_type->dtype_.IsInt();
}

void CheckWindowReadRanks(const WindowReadValidShapeParams& p) {
  const size_t rank = p.window.size();
  CHECK_SPAN(p.source_physical.size() == rank, p.span)
      << p.op_name << " requires the window and the source to have the same rank, but got window rank "
      << rank << " " << FormatShape(p.window) << " and source rank " << p.source_physical.size() << " "
      << FormatShape(p.source_physical);
  CHECK_SPAN(p.offsets.size() == rank, p.span)
      << p.op_name << " requires one offset per window dimension, but got " << p.offsets.size()
      << " offsets for window rank " << rank;
  CHECK_SPAN(p.source_valid.size() == rank, p.span)
      << p.op_name << " source valid_shape rank " << p.source_valid.size()
      << " does not match its shape rank " << rank;
  CHECK_SPAN(p.requested_valid.empty() || p.requested_valid.size() == rank, p.span)
      << p.op_name << " requires valid_shape to have the same rank as the window, but got valid_shape rank "
      << p.requested_valid.size() << " " << FormatShape(p.requested_valid) << " and window rank " << rank;
}

/// Enforce what a window read promises about dimension `i` before its valid
/// region is derived: the window starts inside the source, the request fits in
/// the window that holds it, and — unless the read clamps — the extent it touches
/// also ends inside the source.
void CheckWindowReadDimBounds(const WindowReadValidShapeParams& p, size_t i) {
  const ExprPtr& offset = p.offsets[i];
  const ExprPtr& source = p.source_physical[i];

  CHECK_SPAN(ProveValidExtentLessEqual(IndexZero(), offset) != ProofResult::kFalse, p.span)
      << p.op_name << " offset " << i << " is provably negative (" << PythonPrint(offset)
      << "); a window must start inside its source";

  // An explicit request also has to fit the window that holds it: `valid <= shape`
  // is the standing bounds invariant of the type this read produces. The request
  // is returned as the result whenever the source cannot be proven narrower, so
  // an oversized one would otherwise walk straight into the result type. Reject
  // what we can disprove and trust the rest, as everywhere else here. Operators
  // that require stricter scalar-kind validation enforce it in their deducers.
  if (!p.requested_valid.empty()) {
    const ExprPtr& requested = p.requested_valid[i];
    CHECK_SPAN(ProveValidExtentLessEqual(requested, p.window[i]) != ProofResult::kFalse, p.span)
        << p.op_name << " valid_shape " << i << " is " << PythonPrint(requested)
        << ", which exceeds the window extent " << PythonPrint(p.window[i])
        << "; a valid region cannot be larger than the shape that holds it";
  }

  // A non-clamping read asserts that the extent it touches stays inside the
  // source. Reject what we can disprove; trust what stays symbolic, because
  // that inequality is the operator's precondition, not a guess.
  const ExprPtr& reach = BoundsReach(p, i);
  if (!p.clamp && IsIntegerScalarExpr(offset) && IsIntegerScalarExpr(reach) && IsIntegerScalarExpr(source)) {
    const ExprPtr end = FoldExtent(MakeAdd(offset, reach, p.span));
    CHECK_SPAN(ProveValidExtentLessEqual(end, source) != ProofResult::kFalse, p.span)
        << p.op_name << " reads past the end of dimension " << i << ": offset " << PythonPrint(offset)
        << " + extent " << PythonPrint(reach) << " exceeds the source extent " << PythonPrint(source) << ". "
        << p.bounds_remedy;
  }
}

}  // namespace

std::vector<ExprPtr> InferWindowReadValidShape(const WindowReadValidShapeParams& params) {
  CheckWindowReadRanks(params);

  const size_t rank = params.window.size();
  std::vector<ExprPtr> result;
  result.reserve(rank);

  for (size_t i = 0; i < rank; ++i) {
    CheckWindowReadDimBounds(params, i);

    const ExprPtr& offset = params.offsets[i];
    const ExprPtr& window = params.window[i];
    const ExprPtr& src_valid = params.source_valid[i];
    const bool source_fully_valid = AreExprsEqual(src_valid, params.source_physical[i]);

    // available = clamp(source_valid - offset, 0, window).
    //
    // When the source is fully valid and the read is non-clamping, proof-only
    // callers may trust the precondition checked above and avoid building a
    // guard expression. Runtime-intersection callers must retain a symbolic
    // source bound: an unknown `window <= source_valid - offset` relation is
    // accepted by the verifier, but the emitted read still has to stay in-bounds.
    // Static source bounds keep the historical proof-only path so bounded
    // dynamic offsets produced by collective schedules remain codegen-friendly.
    ExprPtr available;
    const bool source_bound_is_static = As<ConstInt>(src_valid) != nullptr;
    if (source_fully_valid && !params.clamp &&
        (!params.materialize_symbolic_intersection || source_bound_is_static)) {
      available = window;
    } else {
      CHECK_SPAN(IsIntegerScalarExpr(offset), params.span)
          << params.op_name << " offset " << i << " must be an integer scalar to narrow dimension " << i
          << " against a partial source, but got " << offset->GetType()->TypeName();
      // max(src_valid, offset) - offset is equivalent to
      // max(src_valid - offset, 0), but cannot underflow when src_valid is a
      // UINT64 symbolic extent smaller than the offset.
      const ExprPtr remaining =
          ProveValidExtentEqual(offset, IndexZero()) == ProofResult::kTrue
              ? src_valid
              : FoldExtent(MakeSub(MakeMax(src_valid, offset, params.span), offset, params.span));
      available = MinExtent(remaining, window, params.span);
    }

    // result = min(requested, available).
    //
    // With no explicit request, the source's extent under the window *is* the
    // answer, guard expression and all.
    //
    // With one, proof-only callers narrow to the source's extent only when that
    // is provably the smaller of the two. An undecidable relation is otherwise
    // taken on trust because a source-valid type expression can mention a symbol
    // that is not bound in the reading function. Callers that know those symbols
    // are available at runtime may opt into materializing the exact min instead.
    if (params.requested_valid.empty()) {
      result.push_back(available);
      continue;
    }
    const ExprPtr& requested = params.requested_valid[i];
    // Most window readers preserve the historical proof-only narrowing below:
    // when ordering is unknown, keep the caller's requested extent. Remote
    // loads opt into an exact runtime min because their partition must never
    // include invalid peer-buffer elements.
    if (params.materialize_symbolic_intersection) {
      result.push_back(MinExtent(requested, available, params.span));
      continue;
    }
    const bool source_is_narrower = !AreExprsEqual(available, window) &&
                                    ProveValidExtentLessEqual(available, requested) == ProofResult::kTrue;
    result.push_back(source_is_narrower ? available : requested);
  }

  return result;
}

bool HasRectangularSliceStrides(const TensorTypePtr& parent, size_t window_rank, size_t offset_rank) {
  if (!parent || !parent->tensor_view_ || window_rank == 0 || parent->shape_.size() != window_rank ||
      offset_rank != window_rank) {
    return false;
  }
  const auto& view = *parent->tensor_view_;
  return (view.layout == TensorLayout::ND || view.layout == TensorLayout::DN) &&
         view.stride.size() == window_rank;
}

std::vector<ExprPtr> InferTensorSliceFullValidShape(const TensorType& source_type,
                                                    const std::vector<ExprPtr>& full_shape,
                                                    const std::vector<ExprPtr>& offsets,
                                                    const std::vector<ExprPtr>& requested_valid, bool clamp,
                                                    const Span& span) {
  if (full_shape.size() == source_type.shape_.size() && offsets.size() == full_shape.size()) {
    return InferWindowReadValidShape({
        /*source_physical=*/source_type.shape_,
        /*source_valid=*/GetEffectiveTensorValidShape(source_type),
        /*offsets=*/offsets,
        /*window=*/full_shape,
        /*requested_valid=*/requested_valid,
        /*kind=*/WindowReadKind::kClampedWindow,
        /*clamp=*/clamp,
        /*op_name=*/"tensor.slice",
        /*bounds_remedy=*/
        "Pass clamp=True -- pl.slice(x, shape, offset, clamp=True) -- to narrow the valid region to "
        "the source edge instead",
        /*span=*/span,
    });
  }

  CHECK_SPAN(requested_valid.empty() || requested_valid.size() == full_shape.size(), span)
      << "tensor.slice requires valid_shape to have the same rank as shape, but got valid_shape rank "
      << requested_valid.size() << " and shape rank " << full_shape.size();
  return requested_valid.empty() ? full_shape : requested_valid;
}

void ValidateDropDimsValidExtents(const std::vector<int64_t>& drop_dims,
                                  const std::vector<ExprPtr>& valid_shape, const std::string& op_name,
                                  const Span& span) {
  static const auto one = std::make_shared<ConstInt>(1, DataType::INDEX, Span::unknown());
  for (int64_t axis : drop_dims) {
    const auto index = static_cast<size_t>(axis);
    INTERNAL_CHECK_SPAN(index < valid_shape.size(), span)
        << "Internal error: " << op_name << " drop_dims axis " << axis
        << " is out of range for valid_shape rank " << valid_shape.size();
    const ExprPtr& extent = valid_shape[index];
    CHECK_SPAN(ProveValidExtentEqual(extent, one) == ProofResult::kTrue, span)
        << op_name << " cannot drop dimension " << axis << ": its valid extent is " << PythonPrint(extent)
        << ", which is not provably 1. Rank reduction erases an axis, so the axis must be fully valid; "
           "keep the dimension instead of dropping it";
  }
}

namespace {

// Whether two extents are provably the same. Constants decide by value first:
// ProveValidExtentEqual only compares extents of matching signedness, so a
// UINT64 valid extent (what tile.set_validshape emits) against an INDEX
// physical extent comes back kUnknown even when both are the same literal.
// Reading a full axis as partial that way rejects reshapes that map exactly --
// the same signedness caveat IsProvablyEmptyExtent documents above.
bool ExtentsProvablyEqual(const ExprPtr& lhs, const ExprPtr& rhs) {
  const auto lhs_const = GetConstantDimension(lhs);
  const auto rhs_const = GetConstantDimension(rhs);
  if (lhs_const.has_value() && rhs_const.has_value()) {
    return *lhs_const == *rhs_const;
  }
  return ProveValidExtentEqual(lhs, rhs) == ProofResult::kTrue;
}

// Align the input and target axes of a reshape that only inserts or erases
// provably-full physical unit axes, returning the mapped valid shape.
//
// Such a reshape is a coordinate-only rank change -- rows stay rows, columns
// stay columns -- so it preserves an arbitrary origin-anchored rectangle
// exactly, which the flat-prefix rule below could not. Ambiguous runs of unit
// axes are resolved by a small sequence alignment: matching equal axes is tried
// first so a partial or empty unit axis is preserved rather than erased and
// recreated as fully valid. An input unit axis may be erased only when its sole
// coordinate is provably valid; an output unit axis is inserted fully valid.
//
// `failed` memoizes the states already proven unmappable, indexed
// `input_dim * (out_rank + 1) + output_dim`. Without it the three moves make
// this a backtracking search over monotone lattice paths -- Delannoy-many,
// ~5.83^rank -- and the miss path is not rare: it is the ordinary fall-through
// to the flat-prefix rule. Since the answer at a state depends only on that
// state, caching failures bounds the walk at one visit per state.
std::optional<std::vector<ExprPtr>> MapUnitAxisRankChange(const std::vector<ExprPtr>& src_valid,
                                                          const std::vector<ExprPtr>& in_shape,
                                                          const std::vector<ExprPtr>& new_shape,
                                                          size_t input_dim, size_t output_dim,
                                                          std::vector<char>* failed) {
  const size_t state = input_dim * (new_shape.size() + 1) + output_dim;
  INTERNAL_CHECK(state < failed->size())
      << "Internal error: reshape unit-axis memo table is sized " << failed->size() << ", need > " << state;
  if ((*failed)[state]) return std::nullopt;

  if (input_dim == in_shape.size() && output_dim == new_shape.size()) {
    return std::vector<ExprPtr>{};
  }

  // Match two axes carrying the same extent. Tried first so an axis that is
  // only partially valid keeps its own extent instead of being erased and
  // recreated as fully valid.
  if (input_dim < in_shape.size() && output_dim < new_shape.size() &&
      ProveValidExtentEqual(in_shape[input_dim], new_shape[output_dim]) == ProofResult::kTrue) {
    if (auto tail =
            MapUnitAxisRankChange(src_valid, in_shape, new_shape, input_dim + 1, output_dim + 1, failed)) {
      tail->insert(tail->begin(), src_valid[input_dim]);
      return tail;
    }
  }
  // Erase an input unit axis -- lossless only when its sole coordinate is valid.
  if (input_dim < in_shape.size() && IsConstValue(in_shape[input_dim], 1) &&
      ExtentsProvablyEqual(src_valid[input_dim], in_shape[input_dim])) {
    if (auto tail =
            MapUnitAxisRankChange(src_valid, in_shape, new_shape, input_dim + 1, output_dim, failed)) {
      return tail;
    }
  }
  // Insert a target unit axis -- one coordinate, and it holds real data.
  if (output_dim < new_shape.size() && IsConstValue(new_shape[output_dim], 1)) {
    if (auto tail =
            MapUnitAxisRankChange(src_valid, in_shape, new_shape, input_dim, output_dim + 1, failed)) {
      tail->insert(tail->begin(), new_shape[output_dim]);
      return tail;
    }
  }
  (*failed)[state] = 1;
  return std::nullopt;
}

// Spell one flat prefix of `free_valid * trailing_volume` elements as a box over
// the target axes `[begin, end)`, whose own volume the prefix is measured
// against.
//
// The box is pinned to a single coordinate above its free axis and full below
// it -- the target-shape spelling of "a flat prefix". A static prefix lands on
// the outermost axis whose step divides it, so that the prefix is a whole number
// of that axis's steps. A dynamic prefix cannot be divided, so it survives only
// on an axis whose step is exactly the source's trailing volume: the free extent
// then carries over unchanged. That axis has to have room for the whole free
// dimension, which is knowable only if the free dimension is itself static -- a
// requirement of the dynamic case alone.
//
// Writes the block's extents into `out[begin, end)` and reports whether the
// prefix maps. An empty run of axes spans exactly one element, so it can only
// carry a prefix of one.
bool MapPrefixOntoAxes(const std::vector<ExprPtr>& new_shape, const std::vector<int64_t>& target,
                       size_t begin, size_t end, const ExprPtr& free_valid, int64_t trailing_volume,
                       const std::optional<int64_t>& free_physical, const Span& span,
                       std::vector<ExprPtr>* out) {
  const size_t width = end - begin;
  const auto free_extent = GetConstantDimension(free_valid);
  if (width == 0) {
    return free_extent.has_value() && *free_extent * trailing_volume == 1;
  }

  // Row-major volume below each target axis of the block: the number of elements
  // one step along that axis advances by.
  std::vector<int64_t> suffix(width, 1);
  for (size_t i = width; i-- > 0;) {
    suffix[i] = i + 1 < width ? suffix[i + 1] * target[begin + i + 1] : 1;
  }

  const ExprPtr pinned = std::make_shared<ConstInt>(1, DataType::INDEX, span);
  auto build_box = [&](size_t free_axis, const ExprPtr& extent) {
    for (size_t i = 0; i < width; ++i) {
      (*out)[begin + i] = i < free_axis ? pinned : (i == free_axis ? extent : new_shape[begin + i]);
    }
  };

  if (free_extent.has_value()) {
    const int64_t prefix_elements = *free_extent * trailing_volume;
    for (size_t i = 0; i < width; ++i) {
      if (suffix[i] == 0 || prefix_elements % suffix[i] != 0) continue;
      const int64_t axis_extent = prefix_elements / suffix[i];
      if (axis_extent <= target[begin + i]) {
        build_box(i, std::make_shared<ConstInt>(axis_extent, DataType::INDEX, span));
        return true;
      }
    }
    return false;
  }
  if (free_physical.has_value()) {
    for (size_t i = 0; i < width; ++i) {
      if (suffix[i] == trailing_volume && *free_physical <= target[begin + i]) {
        build_box(i, free_valid);
        return true;
      }
    }
  }
  return false;
}

// One run of source axes that holds a flat prefix of its own volume: pinned to a
// single coordinate above `free_dim`, free at it, and provably full below.
struct SourceRun {
  size_t lo;                // first axis of the run
  size_t hi;                // last axis of the run, inclusive
  size_t free_dim;          // the one axis carrying the run's free extent
  int64_t trailing_volume;  // elements spanned by the axes below `free_dim`
};

// Format an element-count list the way FormatShape formats extents.
std::string FormatVolumes(const std::vector<int64_t>& volumes) {
  std::string out = "[";
  for (size_t i = 0; i < volumes.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(volumes[i]);
  }
  return out + "]";
}

}  // namespace

std::vector<ExprPtr> ComputeReshapeValidShape(const std::vector<ExprPtr>& src_valid,
                                              const std::vector<ExprPtr>& in_shape,
                                              const std::vector<ExprPtr>& new_shape,
                                              bool row_major_contiguous, const Span& span,
                                              const std::string& op_name) {
  INTERNAL_CHECK_SPAN(src_valid.size() == in_shape.size(), span)
      << "Internal error: " << op_name << " source valid_shape rank (" << src_valid.size()
      << ") must match the source shape rank (" << in_shape.size()
      << "); callers resolve the valid shape through GetValidShape";
  CHECK_SPAN(!src_valid.empty() && !new_shape.empty(), span)
      << op_name << ": reshape validity mapping requires non-empty input and output ranks";

  // (1) A fully valid source stays fully valid. Returning the target shape
  // verbatim keeps an unpadded program byte-identical to what it deduced before
  // this rule existed -- the type constructor canonicalizes the redundant full
  // valid_shape away, so no view survives.
  bool fully_valid = true;
  for (size_t i = 0; i < src_valid.size(); ++i) {
    if (!ExtentsProvablyEqual(src_valid[i], in_shape[i])) {
      fully_valid = false;
      break;
    }
  }
  if (fully_valid) {
    return new_shape;
  }

  // (2) The empty set stays empty under every reshape. This is settled before
  // the run proof below because a box such as [1, 0, N] fills no run of the
  // buffer by that syntactic form, yet it denotes no cells at all and so has an
  // exact representation in every target shape.
  if (std::any_of(src_valid.begin(), src_valid.end(), IsProvablyEmptyExtent)) {
    return std::vector<ExprPtr>(new_shape.size(), IndexZero());
  }

  // (3) A pure rank change over provably-full unit axes preserves an arbitrary
  // rectangle without measuring flat positions, so it holds under any storage
  // order -- which the run rule below, reading row-major offsets, cannot.
  std::vector<char> unit_axis_failed((in_shape.size() + 1) * (new_shape.size() + 1), 0);
  if (auto unit_mapped = MapUnitAxisRankChange(src_valid, in_shape, new_shape, 0, 0, &unit_axis_failed)) {
    return *unit_mapped;
  }

  // (4) Otherwise the source region has to cut the buffer into runs of elements
  // that the target shape cuts the same way, so that a box under the target
  // shape spans exactly the same cells. Everything below walks flat positions in
  // row-major order, so a source stored any other way would be measured against
  // the wrong offsets: a col_major [2, 3] valid [1, 3] really occupies flat
  // {0, 2, 4}, and the row-major reading would hand back a box covering
  // {0, 1, 2} -- marking two padding elements as real. Reject instead of
  // guessing.
  CHECK_SPAN(row_major_contiguous, span)
      << op_name << ": cannot reshape " << FormatShape(in_shape) << " to " << FormatShape(new_shape)
      << " because only part of it holds real data (valid_shape " << FormatShape(src_valid)
      << ") and its elements are not stored row-major, so the real data does not occupy a contiguous "
         "run that the new shape can describe. Reshape the full extent and narrow afterwards, or copy "
         "the real data out first (pl.slice / pl.store).";

  // Drop provably-full unit physical axes first. They hold no data of their own
  // and separate nothing, yet they read as both "full" and "pinned to a single
  // coordinate", which would hide a cut below: [2, 1, 4] valid [2, 1, 2] denotes
  // the very same cells as [2, 4] valid [2, 2]. Erasing them is the move case
  // (3) already makes, so the region is unchanged.
  std::vector<ExprPtr> shape;
  std::vector<ExprPtr> valid;
  std::vector<size_t> source_axis;  // back into `in_shape`, for diagnostics
  for (size_t i = 0; i < in_shape.size(); ++i) {
    if (IsConstValue(in_shape[i], 1) && ExtentsProvablyEqual(src_valid[i], in_shape[i])) continue;
    shape.push_back(in_shape[i]);
    valid.push_back(src_valid[i]);
    source_axis.push_back(i);
  }
  INTERNAL_CHECK_SPAN(!shape.empty(), span)
      << "Internal error: " << op_name << " dropped every axis of " << FormatShape(in_shape)
      << " as a provably-full unit axis, which case (1) already returned on";

  // Cut the remaining axes into the coarsest runs that each hold a flat prefix
  // of their own volume. Two neighbours stay in one run when the lower axis is
  // fully valid (the upper extent then scales cleanly by the lower volume) or
  // the upper axis is pinned to a single coordinate (its stride then drops out
  // of the region); otherwise the upper axis's stride survives into the region
  // and forces a cut. [8, 16] valid [8, 5] cuts into 8 | 16 -- five real cells
  // out of every sixteen, eight times over -- while [2, 2, 2] valid [2, 1, 2]
  // cuts into 2 | 4, a full outer axis over a half-full run of four, which is a
  // box again under [2, 4].
  std::vector<SourceRun> runs;
  size_t run_lo = 0;
  for (size_t d = 0; d + 1 < shape.size(); ++d) {
    if (!ExtentsProvablyEqual(valid[d + 1], shape[d + 1]) && !IsConstValue(valid[d], 1)) {
      runs.push_back({run_lo, d, run_lo, 1});
      run_lo = d + 1;
    }
  }
  runs.push_back({run_lo, shape.size() - 1, run_lo, 1});

  for (auto& run : runs) {
    // Leading axes pinned to a single valid coordinate contribute nothing to the
    // extent; the first remaining axis carries the run's one free extent, and
    // every axis below it must be full. The cut rule above already implies that,
    // except where a symbolic extent is provably one without being spelled as a
    // constant -- so prove it rather than assume it.
    while (run.free_dim < run.hi && IsConstValue(valid[run.free_dim], 1)) {
      ++run.free_dim;
    }
    for (size_t i = run.free_dim + 1; i <= run.hi; ++i) {
      const ProofResult full = ProveValidExtentEqual(valid[i], shape[i]);
      CHECK_SPAN(ExtentsProvablyEqual(valid[i], shape[i]), span)
          << op_name << ": cannot reshape " << FormatShape(in_shape) << " to " << FormatShape(new_shape)
          << " because only part of it holds real data (valid_shape " << FormatShape(src_valid)
          << "). Dimension " << source_axis[i] << " is valid for " << PythonPrint(valid[i]) << " of "
          << PythonPrint(shape[i])
          << (full == ProofResult::kUnknown ? " (a runtime extent that cannot be proven equal)" : "")
          << ", so the real data is scattered across the buffer rather than filling it from the start, "
             "and no region of the new shape describes the same cells. Reshape the full extent and "
             "narrow afterwards, or copy the real data out first (pl.slice / pl.store).";
    }

    // A run's prefix is measured in elements, so every extent it spans has to be
    // a compile-time constant.
    for (size_t i = run.free_dim + 1; i <= run.hi; ++i) {
      const auto extent = GetConstantDimension(shape[i]);
      CHECK_SPAN(extent.has_value(), span)
          << op_name << ": cannot reshape a partially-valid " << FormatShape(in_shape)
          << " because dimension " << source_axis[i] << " has the runtime extent " << PythonPrint(shape[i])
          << ". Mapping the real data into " << FormatShape(new_shape)
          << " needs its size at compile time; use a static shape, or reshape before narrowing.";
      run.trailing_volume *= *extent;
    }
  }

  // The region is measured against the target extents, so those have to be
  // compile-time constants too.
  std::vector<int64_t> target(new_shape.size());
  for (size_t i = 0; i < new_shape.size(); ++i) {
    const auto extent = GetConstantDimension(new_shape[i]);
    CHECK_SPAN(extent.has_value(), span)
        << op_name << ": cannot reshape a partially-valid " << FormatShape(in_shape) << " into "
        << FormatShape(new_shape) << " because target dimension " << i << " has the runtime extent "
        << PythonPrint(new_shape[i])
        << ". Mapping the real data needs the target size at compile time; use a static shape, or "
           "reshape before narrowing.";
    target[i] = *extent;
  }

  // Match each source run to the target axes covering the same elements. Both
  // shapes describe one buffer in one order, so the match is the greedy one: a
  // target axis that straddles a cut cannot be split, and the region dies with
  // it. A single run needs no matching at all -- it is the whole buffer, and so
  // is the whole target shape.
  std::vector<std::pair<size_t, size_t>> blocks;
  std::vector<int64_t> run_volumes;
  blocks.reserve(runs.size());
  if (runs.size() == 1) {
    blocks.emplace_back(0, new_shape.size());
  } else {
    run_volumes.reserve(runs.size());
    for (const auto& run : runs) {
      int64_t volume = 1;
      for (size_t i = run.lo; i <= run.hi; ++i) {
        const auto extent = GetConstantDimension(shape[i]);
        CHECK_SPAN(extent.has_value(), span)
            << op_name << ": cannot reshape a partially-valid " << FormatShape(in_shape)
            << " because dimension " << source_axis[i] << " has the runtime extent " << PythonPrint(shape[i])
            << ". Its real data is scattered across the buffer, and mapping "
            << "the runs into " << FormatShape(new_shape)
            << " needs their sizes at compile time; use a static shape, or reshape before narrowing.";
        volume *= *extent;
      }
      run_volumes.push_back(volume);
    }
    size_t cursor = 0;
    for (const int64_t volume : run_volumes) {
      const size_t begin = cursor;
      int64_t covered = 1;
      while (cursor < target.size() && covered < volume) {
        covered *= target[cursor];
        ++cursor;
      }
      CHECK_SPAN(covered == volume, span)
          << op_name << ": cannot reshape " << FormatShape(in_shape) << " to " << FormatShape(new_shape)
          << " because only part of it holds real data (valid_shape " << FormatShape(src_valid)
          << "), so the real data is scattered across the buffer rather than filling it from the "
             "start, and "
          << FormatShape(new_shape) << " does not divide it the same way: its dimensions would have "
          << "to group into runs of " << FormatVolumes(run_volumes)
          << " elements. Reshape the full extent and narrow afterwards, or copy the real data out "
             "first (pl.slice / pl.store).";
      blocks.emplace_back(begin, cursor);
    }
    // Whatever target axes are left once every run is matched have to multiply
    // to one -- both shapes span the same buffer. A degenerate target extent is
    // the one way they do not, and the op-level volume check waves it through
    // (its product is not positive), so report it here rather than trusting it.
    // The unit axes that do remain go to the last block, which spells them full,
    // i.e. one.
    for (size_t i = cursor; i < target.size(); ++i) {
      CHECK_SPAN(target[i] == 1, span)
          << op_name << ": cannot reshape " << FormatShape(in_shape) << " to " << FormatShape(new_shape)
          << " because only part of it holds real data (valid_shape " << FormatShape(src_valid) << "), and "
          << FormatShape(new_shape)
          << " does not span the same buffer: its dimensions cover the source runs of "
          << FormatVolumes(run_volumes) << " elements already at dimension " << i << ", which spans "
          << target[i] << " elements rather than 1.";
    }
    blocks.back().second = new_shape.size();
  }

  // Spell each run's prefix as a box over its own target axes. The runs tile the
  // buffer in order and the blocks tile the target shape in the same order, so
  // the per-run boxes concatenate into one box under the target shape.
  std::vector<ExprPtr> output(new_shape.size());
  for (size_t r = 0; r < runs.size(); ++r) {
    const SourceRun& run = runs[r];
    const ExprPtr& free_valid = valid[run.free_dim];
    if (MapPrefixOntoAxes(new_shape, target, blocks[r].first, blocks[r].second, free_valid,
                          run.trailing_volume, GetConstantDimension(shape[run.free_dim]), span, &output)) {
      continue;
    }

    const auto free_extent = GetConstantDimension(free_valid);
    if (free_extent.has_value()) {
      const int64_t prefix_elements = *free_extent * run.trailing_volume;
      if (runs.size() == 1) {
        CHECK_SPAN(false, span)
            << op_name << ": cannot reshape " << FormatShape(in_shape) << " to " << FormatShape(new_shape)
            << " because only " << prefix_elements << " of its "
            << (prefix_elements == 1 ? "element" : "elements") << " hold real data (valid_shape "
            << FormatShape(src_valid) << "), and no region of " << FormatShape(new_shape)
            << " covers exactly those " << prefix_elements
            << " elements -- they do not fill a whole number of rows there. Pick a target shape "
               "whose trailing dimensions divide it, or copy the real data out first (pl.slice / "
               "pl.store).";
      }
      CHECK_SPAN(false, span)
          << op_name << ": cannot reshape " << FormatShape(in_shape) << " to " << FormatShape(new_shape)
          << " because only part of it holds real data (valid_shape " << FormatShape(src_valid)
          << "): the real cells fill the first " << prefix_elements << " of every " << run_volumes[r]
          << " elements, and dimensions " << blocks[r].first << ".." << (blocks[r].second - 1) << " of "
          << FormatShape(new_shape)
          << " cover exactly that run but they do not fill a whole number of rows there. Pick a "
             "target shape whose trailing dimensions divide it, or copy the real data out first "
             "(pl.slice / pl.store).";
    }
    if (runs.size() == 1) {
      CHECK_SPAN(false, span)
          << op_name << ": cannot reshape " << FormatShape(in_shape) << " to " << FormatShape(new_shape)
          << " because its real data extends a runtime number of rows (" << PythonPrint(free_valid)
          << ") and no dimension of " << FormatShape(new_shape) << " has the matching row size of "
          << run.trailing_volume
          << " elements. Keep that dimension intact in the target shape, or copy the real data out "
             "first (pl.slice / pl.store).";
    }
    CHECK_SPAN(false, span)
        << op_name << ": cannot reshape " << FormatShape(in_shape) << " to " << FormatShape(new_shape)
        << " because its real data extends a runtime number of rows (" << PythonPrint(free_valid)
        << ") and no dimension " << blocks[r].first << ".." << (blocks[r].second - 1) << " of "
        << FormatShape(new_shape) << " has the matching row size of " << run.trailing_volume
        << " elements. Keep that dimension intact in the target shape, or copy the real data out first "
           "(pl.slice / pl.store).";
  }
  return output;
}

// ============================================================================
// Write valid-region unions (assemble / store)
// ============================================================================

namespace {

/// Dual of `MinExtent`: the provably larger operand when the ordering is settled,
/// and a folded `max` only when it is not.
ExprPtr MaxExtent(const ExprPtr& lhs, const ExprPtr& rhs, const Span& span) {
  if (ProveValidExtentLessEqual(lhs, rhs) == ProofResult::kTrue) {
    return rhs;
  }
  if (ProveValidExtentLessEqual(rhs, lhs) == ProofResult::kTrue) {
    return lhs;
  }
  return FoldExtent(MakeMax(lhs, rhs, span));
}

/// Whether `valid` names the whole of `physical`, dimension by dimension.
///
/// Canonicalization stores redundant full validity as an absent view, so this is
/// usually the identity `GetValidShape` returned; an explicit spelling that the
/// analyzer can still settle is accepted too.
bool IsFullyValid(const std::vector<ExprPtr>& valid, const std::vector<ExprPtr>& physical) {
  for (size_t i = 0; i < valid.size(); ++i) {
    if (!AreExprsEqual(valid[i], physical[i]) &&
        ProveValidExtentEqual(valid[i], physical[i]) != ProofResult::kTrue) {
      return false;
    }
  }
  return true;
}

/// Whether every offset is provably zero, i.e. the written region is itself
/// origin-anchored and can stand alone as a valid shape.
bool IsOriginAnchored(const std::vector<ExprPtr>& offsets) {
  for (const auto& offset : offsets) {
    if (!IsProvablyEmptyExtent(offset)) {
      return false;
    }
  }
  return true;
}

std::string FormatDimensionList(const std::vector<size_t>& dims) {
  std::string out;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i != 0) {
      out += i + 1 == dims.size() ? " and " : ", ";
    }
    out += std::to_string(dims[i]);
  }
  return out;
}

void CheckWriteUnionRanks(const WriteValidShapeUnionParams& p) {
  const size_t rank = p.target_physical.size();
  CHECK_SPAN(p.source_physical.size() == rank, p.span)
      << p.op_name << " requires the source and the target to have the same rank, but got source rank "
      << p.source_physical.size() << " " << FormatShape(p.source_physical) << " and target rank " << rank
      << " " << FormatShape(p.target_physical);
  CHECK_SPAN(p.offsets.size() == rank, p.span)
      << p.op_name << " requires one offset per target dimension, but got " << p.offsets.size()
      << " offsets for target rank " << rank;
  CHECK_SPAN(p.target_valid.size() == rank, p.span)
      << p.op_name << " target valid_shape rank " << p.target_valid.size()
      << " does not match its shape rank " << rank;
  CHECK_SPAN(p.source_valid.size() == rank, p.span)
      << p.op_name << " source valid_shape rank " << p.source_valid.size()
      << " does not match its shape rank " << rank;
}

/// The extent of dimension `i` the write must keep inside the target.
///
/// Under `kExactSubview` the whole physical source lands, so all of it has to fit,
/// however small its valid region. Under `kValidRegionTransfer` only the valid
/// region moves, so a larger physical source allocation is free.
const ExprPtr& WriteReach(const WriteValidShapeUnionParams& p, size_t i) {
  return p.kind == WriteBoundsKind::kExactSubview ? p.source_physical[i] : p.source_valid[i];
}

/// Enforce what a write promises about dimension `i` before its union is derived:
/// it starts inside the target, and the extent it touches also ends inside it.
///
/// Provable violations reject; relations that stay symbolic are taken on trust,
/// exactly as for a non-clamping window read, because that inequality is the
/// operator's precondition rather than a guess.
void CheckWriteDimBounds(const WriteValidShapeUnionParams& p, size_t i) {
  const ExprPtr& offset = p.offsets[i];
  const ExprPtr& target = p.target_physical[i];

  CHECK_SPAN(ProveValidExtentLessEqual(IndexZero(), offset) != ProofResult::kFalse, p.span)
      << p.op_name << " offset " << i << " is provably negative (" << PythonPrint(offset)
      << "); a write must start inside its target";

  const ExprPtr& reach = WriteReach(p, i);
  if (IsIntegerScalarExpr(offset) && IsIntegerScalarExpr(reach) && IsIntegerScalarExpr(target)) {
    const ExprPtr end = FoldExtent(MakeAdd(offset, reach, p.span));
    CHECK_SPAN(ProveValidExtentLessEqual(end, target) != ProofResult::kFalse, p.span)
        << p.op_name << " writes past the end of dimension " << i << ": offset " << PythonPrint(offset)
        << " + extent " << PythonPrint(reach) << " exceeds the target extent " << PythonPrint(target)
        << (p.bounds_remedy.empty() ? "" : ". ") << p.bounds_remedy;
  }
}

/// The far edge `offset[i] + source_valid[i]` of the written region.
ExprPtr WriteFarEdge(const WriteValidShapeUnionParams& p, size_t i) {
  const ExprPtr& offset = p.offsets[i];
  const ExprPtr& extent = p.source_valid[i];
  if (IsProvablyEmptyExtent(offset)) {
    return extent;
  }
  CHECK_SPAN(IsIntegerScalarExpr(offset) && IsIntegerScalarExpr(extent), p.span)
      << p.op_name << " needs an integer scalar offset and valid extent to place dimension " << i
      << " against a partially valid target, but got offset " << offset->GetType()->TypeName()
      << " and extent " << extent->GetType()->TypeName();
  return FoldExtent(MakeAdd(offset, extent, p.span));
}

}  // namespace

std::vector<ExprPtr> InferWriteValidShapeUnion(const WriteValidShapeUnionParams& params) {
  CheckWriteUnionRanks(params);
  // The target's and source's own dimensions are extents; the offsets are not.
  DimensionSymbolScope dimension_symbols(&GeneralAnalyzer(), {&params.target_valid, &params.source_valid});
  const size_t rank = params.target_physical.size();
  for (size_t i = 0; i < rank; ++i) {
    CheckWriteDimBounds(params, i);
  }

  const std::vector<ExprPtr>& target_valid = params.target_valid;
  const std::vector<ExprPtr>& source_valid = params.source_valid;

  // An empty written region leaves the target exactly as it was.
  for (size_t i = 0; i < rank; ++i) {
    if (IsProvablyEmptyExtent(source_valid[i])) {
      return target_valid;
    }
  }

  // An empty target holds nothing to union with, so the result is the written
  // region alone — which is a valid shape only if it starts at the origin.
  for (size_t i = 0; i < rank; ++i) {
    if (IsProvablyEmptyExtent(target_valid[i])) {
      CHECK_SPAN(IsOriginAnchored(params.offsets), params.span)
          << params.op_name << " writes at offset " << FormatShape(params.offsets)
          << " into a target whose valid region is empty (dimension " << i
          << " has extent 0), which would leave a region that does not start at the origin. A valid "
             "shape names one origin-anchored rectangle, so initialize an empty target at offset 0";
      return source_valid;
    }
  }

  // A fully valid target stays fully valid: the physical bounds asserted above
  // are exactly the containment proof, including for the symbolic offsets that
  // dominate real code, so this must not be re-derived from the weaker
  // per-dimension proofs below.
  if (IsFullyValid(target_valid, params.target_physical)) {
    return target_valid;
  }

  // Dimensions the write may push past the target's valid region. Everything it
  // cannot reach is already covered, so an empty set means the write lands inside.
  std::vector<ExprPtr> far_edge;
  std::vector<size_t> growing;
  far_edge.reserve(rank);
  for (size_t i = 0; i < rank; ++i) {
    far_edge.push_back(WriteFarEdge(params, i));
    if (ProveValidExtentLessEqual(far_edge[i], target_valid[i]) != ProofResult::kTrue) {
      growing.push_back(i);
    }
  }
  if (growing.empty()) {
    return target_valid;
  }

  // The written region swallows the target whole, and starts at the origin, so it
  // stands alone. This is the multi-dimensional overwrite the single-axis rule
  // below cannot express.
  if (IsOriginAnchored(params.offsets)) {
    bool covers_target = true;
    for (size_t i = 0; i < rank && covers_target; ++i) {
      covers_target = ProveValidExtentLessEqual(target_valid[i], source_valid[i]) == ProofResult::kTrue;
    }
    if (covers_target) {
      return source_valid;
    }
  }

  // Otherwise the only representable growth is along a single axis: the new slab
  // must abut what is already there, and must span every other axis exactly, or
  // the union is an L-shape that no valid shape can name.
  CHECK_SPAN(growing.size() == 1, params.span)
      << params.op_name << " grows the valid region along dimensions " << FormatDimensionList(growing)
      << " at once, whose union with the target is an L-shape rather than one origin-anchored "
         "rectangle. Target valid "
      << FormatShape(target_valid) << ", writing " << FormatShape(source_valid) << " at offset "
      << FormatShape(params.offsets);

  const size_t axis = growing.front();
  CHECK_SPAN(ProveValidExtentLessEqual(params.offsets[axis], target_valid[axis]) == ProofResult::kTrue,
             params.span)
      << params.op_name << " leaves a gap in dimension " << axis << ": the write starts at "
      << PythonPrint(params.offsets[axis]) << ", which is not provably at or before the target valid extent "
      << PythonPrint(target_valid[axis])
      << ". A valid shape names one contiguous origin-anchored rectangle, so a write that grows it must "
         "abut the region already there";

  for (size_t i = 0; i < rank; ++i) {
    if (i == axis) {
      continue;
    }
    CHECK_SPAN(IsProvablyEmptyExtent(params.offsets[i]), params.span)
        << params.op_name << " grows dimension " << axis << ", so it must span dimension " << i
        << " from the origin, but it starts at " << PythonPrint(params.offsets[i])
        << ". The added region would be narrower than the region it extends, making the union an L-shape";
    CHECK_SPAN(ProveValidExtentEqual(source_valid[i], target_valid[i]) == ProofResult::kTrue, params.span)
        << params.op_name << " grows dimension " << axis << ", so its extent in dimension " << i << " ("
        << PythonPrint(source_valid[i]) << ") must provably equal the target valid extent ("
        << PythonPrint(target_valid[i])
        << "). The added region would otherwise not line up with the region it extends, making the union "
           "an L-shape";
  }

  std::vector<ExprPtr> result = target_valid;
  result[axis] = MinExtent(MaxExtent(target_valid[axis], far_edge[axis], params.span),
                           params.target_physical[axis], params.span);
  return result;
}

// ============================================================================
// Slice rank-reduction (drop_dims) helpers
// ============================================================================

std::vector<int64_t> ParseSliceDropDims(const ExprPtr& drop_dims_arg, const std::vector<ExprPtr>& full_shape,
                                        const std::string& op_name) {
  if (!drop_dims_arg) {
    return {};
  }
  auto tuple = As<MakeTuple>(drop_dims_arg);
  CHECK(tuple) << op_name << " drop_dims must be a MakeTuple of compile-time int constants";

  std::vector<int64_t> axes;
  axes.reserve(tuple->elements_.size());
  std::vector<bool> seen(full_shape.size(), false);
  for (size_t i = 0; i < tuple->elements_.size(); ++i) {
    auto const_int = As<ConstInt>(tuple->elements_[i]);
    CHECK(const_int) << op_name << " drop_dims element " << i << " must be a compile-time int constant";
    int64_t axis = const_int->value_;
    CHECK(axis >= 0 && axis < static_cast<int64_t>(full_shape.size()))
        << op_name << " drop_dims index " << axis << " out of range for rank " << full_shape.size();
    CHECK(!seen[static_cast<size_t>(axis)]) << op_name << " drop_dims index " << axis << " is repeated";
    seen[static_cast<size_t>(axis)] = true;
    auto dim = GetConstantDimension(full_shape[static_cast<size_t>(axis)]);
    CHECK(dim.has_value() && *dim == 1)
        << op_name << " drop_dims index " << axis
        << " must select a static unit dimension (rank reduction only erases size-1 dims), but dim " << axis
        << " is " << (dim.has_value() ? std::to_string(*dim) : std::string("dynamic"));
    axes.push_back(axis);
  }
  std::sort(axes.begin(), axes.end());
  return axes;
}

std::vector<ExprPtr> ApplyDropDims(const std::vector<ExprPtr>& shape, const std::vector<int64_t>& drop_dims) {
  if (drop_dims.empty()) {
    return shape;
  }
  std::vector<bool> drop(shape.size(), false);
  for (int64_t d : drop_dims) {
    if (d >= 0 && d < static_cast<int64_t>(shape.size())) {
      drop[static_cast<size_t>(d)] = true;
    }
  }
  std::vector<ExprPtr> result;
  result.reserve(shape.size() - drop_dims.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    if (!drop[i]) {
      result.push_back(shape[i]);
    }
  }
  return result;
}

// ============================================================================
// Cross-function call return type deduction
// ============================================================================

namespace {

using TypeVarMap = std::unordered_map<const Var*, ExprPtr>;

// Return expressions start in the callee. A tensor operand (e.g. the source
// of tensor.dim) denotes the exact actual, including when it is a nested Call.
// Scalar shape bindings can depend on one another, but any tensor *inside* a
// binding is already in caller scope. Visiting its type could capture a shared
// dimension again and manufacture a fresh tensor with no defining statement.
class CallTypeSubstitution : public IRMutator {
 public:
  explicit CallTypeSubstitution(const TypeVarMap& bindings, const TypeVarMap* tensor_args = nullptr)
      : tensor_args_(tensor_args) {
    var_remap_.insert(bindings.begin(), bindings.end());
  }

 protected:
  ExprPtr VisitExpr_(const VarPtr& var) override {
    if (!InCallerScope()) {
      if (auto actual = tensor_args_->find(var.get()); actual != tensor_args_->end()) {
        return actual->second;
      }
    }
    const auto binding = var_remap_.find(var.get());
    if (binding == var_remap_.end()) return var;
    return ResolveVarRemapHit(var.get(), binding->second);
  }
  ExprPtr VisitExpr_(const IterArgPtr& var) override {
    return VisitExpr_(std::static_pointer_cast<const Var>(var));
  }

  ExprPtr VisitExpr_(const TupleGetItemExprPtr& op) override {
    if (InCallerScope() && AsTensorTypeLike(op->GetType())) return op;
    return IRMutator::VisitExpr_(op);
  }

  ExprPtr VisitExpr_(const CallPtr& op) override {
    if (InCallerScope() && AsTensorTypeLike(op->GetType())) return op;
    auto call = As<Call>(IRMutator::VisitExpr_(op));
    // Expression-valued kwargs are uses too, as in transform_utils::Substitute.
    std::shared_ptr<Call> updated;
    for (size_t i = 0; i < call->kwargs_.size(); ++i) {
      if (auto value =
              MapAttrExprs(call->kwargs_[i].second, [this](const ExprPtr& e) { return VisitExpr(e); })) {
        if (!updated) updated = MutableCopy(call);
        updated->kwargs_[i].second = std::move(*value);
      }
    }
    return updated ? updated : call;
  }

 private:
  // Proofs compare caller expressions. Only a declared return expression may
  // replace tensor formals, until a scalar binding leads back into the caller.
  [[nodiscard]] bool InCallerScope() const { return !tensor_args_ || !remap_resolving_.empty(); }
  const TypeVarMap* tensor_args_;
};

struct CallTypeBindingConstraint {
  VarPtr var;
  ExprPtr existing;
  ExprPtr candidate;
  std::string context;
  bool tile_physical = false;
  ExprPtr scalar_source = nullptr;  // Original expression before known dimensions were substituted.
};

struct CallPhysicalBindings {
  TypeVarMap constants;
  std::vector<const Var*> discovered;

  void Record(const VarPtr& var, const ExprPtr& value) {
    if (auto constant = As<ConstInt>(GeneralAnalyzer().Simplify(value))) {
      if (constants.emplace(var.get(), constant).second) discovered.push_back(var.get());
    }
  }
};

struct CallAffineExpr {
  VarPtr var;
  int64_t scale;
  int64_t offset;
};

// Recognize a single-variable integer affine expression without evaluating
// unsupported operators or overflowing coefficient arithmetic. Distinct free
// variables and nonlinear expressions do not determine a unique binding.
std::optional<CallAffineExpr> ParseCallAffineExpr(const ExprPtr& expr) {
  if (auto constant = As<ConstInt>(expr)) {
    if (!arith::detail::ConstIntFitsDtype(constant->value_, constant->dtype())) return std::nullopt;
    return CallAffineExpr{nullptr, 0, constant->value_};
  }
  if (auto var = As<Var>(expr)) {
    auto type = As<ScalarType>(var->GetType());
    if (!type || (!type->dtype_.IsInt() && type->dtype_ != DataType::INDEX)) return std::nullopt;
    return CallAffineExpr{var, 1, 0};
  }
  if (auto neg = As<Neg>(expr)) {
    auto operand = ParseCallAffineExpr(neg->operand_);
    if (!operand || arith::NegWouldOverflow(operand->scale) || arith::NegWouldOverflow(operand->offset)) {
      return std::nullopt;
    }
    return CallAffineExpr{operand->var, -operand->scale, -operand->offset};
  }
  auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expr);
  if (!binary || (!As<Add>(expr) && !As<Sub>(expr) && !As<Mul>(expr))) return std::nullopt;
  auto lhs = ParseCallAffineExpr(binary->left_);
  auto rhs = ParseCallAffineExpr(binary->right_);
  if (!lhs || !rhs || (lhs->var && rhs->var && lhs->var.get() != rhs->var.get())) return std::nullopt;

  VarPtr var = lhs->var ? lhs->var : rhs->var;
  int64_t scale = 0;
  int64_t offset = 0;
  if (As<Add>(expr)) {
    if (arith::AddWouldOverflow(lhs->scale, rhs->scale) ||
        arith::AddWouldOverflow(lhs->offset, rhs->offset)) {
      return std::nullopt;
    }
    scale = lhs->scale + rhs->scale;
    offset = lhs->offset + rhs->offset;
  } else if (As<Sub>(expr)) {
    if (arith::SubWouldOverflow(lhs->scale, rhs->scale) ||
        arith::SubWouldOverflow(lhs->offset, rhs->offset)) {
      return std::nullopt;
    }
    scale = lhs->scale - rhs->scale;
    offset = lhs->offset - rhs->offset;
  } else {
    if ((lhs->var && rhs->var) || arith::MulWouldOverflow(lhs->offset, rhs->offset)) return std::nullopt;
    const int64_t coefficient = lhs->var ? lhs->scale : rhs->scale;
    const int64_t factor = lhs->var ? rhs->offset : lhs->offset;
    if (arith::MulWouldOverflow(coefficient, factor)) return std::nullopt;
    scale = coefficient * factor;
    offset = lhs->offset * rhs->offset;
  }
  return CallAffineExpr{scale == 0 ? nullptr : var, scale, offset};
}

void BindCallTypeVar(const VarPtr& var, const ExprPtr& value, const std::string& context, TypeVarMap& var_map,
                     std::vector<CallTypeBindingConstraint>& constraints,
                     CallPhysicalBindings* physical_bindings = nullptr) {
  // A callee placeholder can also appear verbatim in the caller's annotation.
  // Treat that as an uninformative unification constraint so a later concrete
  // actual can refine the placeholder.
  if (var.get() == value.get()) {
    constraints.push_back({var, value, value, context});
    return;
  }

  if (physical_bindings) physical_bindings->Record(var, value);
  auto [it, inserted] = var_map.emplace(var.get(), value);
  if (inserted) return;

  constraints.push_back({var, it->second, value, context});
}

bool BindConstantCallAffineExpr(const ExprPtr& pattern, const ExprPtr& value, const std::string& context,
                                TypeVarMap& var_map, std::vector<CallTypeBindingConstraint>& constraints,
                                const ExprPtr& scalar_source = nullptr,
                                CallPhysicalBindings* physical_bindings = nullptr) {
  auto constant = As<ConstInt>(value);
  if (!constant) constant = As<ConstInt>(GeneralAnalyzer().Simplify(value));
  if (!constant || !arith::detail::ConstIntFitsDtype(constant->value_, constant->dtype())) return false;
  auto affine = ParseCallAffineExpr(pattern);
  if (!affine || !affine->var || affine->scale == 0 ||
      arith::SubWouldOverflow(constant->value_, affine->offset)) {
    return false;
  }
  const int64_t numerator = constant->value_ - affine->offset;
  // Exact integer inversion only: truncating 15 / 2 would invent M = 7.
  // Guard the signed division overflow before either remainder or division.
  if ((numerator == std::numeric_limits<int64_t>::min() && affine->scale == -1) ||
      numerator % affine->scale != 0) {
    return false;
  }
  const int64_t candidate = numerator / affine->scale;
  const DataType dtype = GetScalarDtype(affine->var);
  if (!arith::detail::ConstIntFitsDtype(candidate, dtype)) return false;
  auto bound_value = std::make_shared<ConstInt>(candidate, dtype, value->span_);
  BindCallTypeVar(affine->var, bound_value, context, var_map, constraints, physical_bindings);
  if (scalar_source) {
    // Preserve substitution provenance after constant folding without introducing an
    // unevaluated competing value into numeric conflict checks.
    constraints.push_back({affine->var, bound_value, bound_value, context, false, scalar_source});
  }
  return true;
}

ExprPtr SubstituteKnownCallScalars(const ExprPtr& expr, const TypeVarMap& scalar_args) {
  TypeVarMap constants;
  var_collectors::VarDefUseCollector uses;
  uses.VisitExpr(expr);
  for (const auto* var : uses.var_uses_ordered) {
    if (const auto actual = scalar_args.find(var); actual != scalar_args.end()) {
      if (auto constant = As<ConstInt>(GeneralAnalyzer().Simplify(actual->second))) {
        constants.emplace(var, constant);
      }
    }
  }
  // Unknown caller dimensions remain Scalar anchors, not new free variables
  // for the affine solver to infer from a concrete physical extent.
  return CallTypeSubstitution(constants).VisitExpr(expr);
}

ExprPtr ResolveCallExpr(const ExprPtr& expr, const TypeVarMap& scalar_args, const TypeVarMap& var_map) {
  return CallTypeSubstitution(var_map).VisitExpr(CallTypeSubstitution(scalar_args).VisitExpr(expr));
}

bool ReferencesCallScalar(const ExprPtr& expr, const TypeVarMap& scalar_args) {
  var_collectors::VarDefUseCollector uses;
  uses.VisitExpr(expr);
  for (const auto* var : uses.var_uses_ordered) {
    if (scalar_args.count(var)) return true;
  }
  return false;
}

bool CanDecomposeCallExprPattern(const ExprPtr& pattern, const ExprPtr& value,
                                 const TypeVarMap* scalar_args = nullptr,
                                 const TypeVarMap* var_map = nullptr) {
  if (!pattern || !value) return false;
  if (auto var = As<Var>(pattern)) {
    if (scalar_args) {
      const auto actual = scalar_args->find(var.get());
      if (actual != scalar_args->end()) {
        auto anchor = var_map ? ResolveCallExpr(actual->second, *scalar_args, *var_map) : actual->second;
        auto observed = var_map ? ResolveCallExpr(value, *scalar_args, *var_map) : value;
        return structural_equal(anchor, observed) ||
               ProveValidExtentEqual(anchor, observed) == ProofResult::kTrue;
      }
    }
    return true;
  }
  if (structural_equal(pattern, value) || ProveValidExtentEqual(pattern, value) == ProofResult::kTrue) {
    return true;
  }
  if (pattern->GetKind() != value->GetKind()) return false;

  auto pattern_binary = std::dynamic_pointer_cast<const BinaryExpr>(pattern);
  auto value_binary = std::dynamic_pointer_cast<const BinaryExpr>(value);
  if (pattern_binary && value_binary) {
    return CanDecomposeCallExprPattern(pattern_binary->left_, value_binary->left_, scalar_args, var_map) &&
           CanDecomposeCallExprPattern(pattern_binary->right_, value_binary->right_, scalar_args, var_map);
  }

  auto pattern_unary = std::dynamic_pointer_cast<const UnaryExpr>(pattern);
  auto value_unary = std::dynamic_pointer_cast<const UnaryExpr>(value);
  return pattern_unary && value_unary &&
         CanDecomposeCallExprPattern(pattern_unary->operand_, value_unary->operand_, scalar_args, var_map);
}

void CollectCallExprBindings(const ExprPtr& pattern, const ExprPtr& value, const std::string& context,
                             TypeVarMap& var_map, std::vector<CallTypeBindingConstraint>& constraints,
                             bool allow_affine = false, const TypeVarMap* scalar_args = nullptr,
                             CallPhysicalBindings* physical_bindings = nullptr) {
  if (!pattern || !value) return;
  if (scalar_args && ReferencesCallScalar(pattern, *scalar_args)) {
    const auto& known = physical_bindings ? physical_bindings->constants : var_map;
    auto expected = ResolveCallExpr(pattern, *scalar_args, known);
    auto observed = ResolveCallExpr(value, *scalar_args, known);
    if (structural_equal(expected, observed) ||
        ProveValidExtentEqual(expected, observed) == ProofResult::kTrue) {
      return;
    }
  }
  if (auto var = As<Var>(pattern)) {
    BindCallTypeVar(var, value, context, var_map, constraints, physical_bindings);
    return;
  }

  // A static actual has no expression tree to decompose: infer M = 8 from
  // 2*M = 16 first. Feed the existing constraint collector so repeated axes,
  // parser return types, and inline-local metadata all share the same binding.
  // Infer affine bindings from physical extents only. A formal's implicit
  // valid shape repeats its physical shape, while an actual's valid extent
  // can be smaller and must not solve the same physical symbol again.
  if (allow_affine) {
    auto affine_pattern = scalar_args ? SubstituteKnownCallScalars(pattern, *scalar_args) : pattern;
    auto scalar_source = affine_pattern.get() != pattern.get() ? pattern : nullptr;
    if (BindConstantCallAffineExpr(affine_pattern, value, context, var_map, constraints, scalar_source,
                                   physical_bindings)) {
      return;
    }
    if (physical_bindings) {
      auto refined = SubstituteKnownCallScalars(affine_pattern, physical_bindings->constants);
      if (refined.get() != affine_pattern.get() &&
          BindConstantCallAffineExpr(refined, value, context, var_map, constraints, pattern,
                                     physical_bindings)) {
        return;
      }
    }
  }

  // Composite parameter metadata can bind variables when the actual metadata
  // has a compatible expression structure. Check the whole pattern before
  // recording any bindings so a mismatch in a non-variable operand cannot
  // leave behind a partial, incorrect binding. A direct binding discovered
  // elsewhere still substitutes through differently-shaped return metadata.
  // A bound Scalar is an anchor, not a positional wildcard. Equivalent
  // reordered expressions are checked as a whole after all bindings exist.
  const auto& known = physical_bindings ? physical_bindings->constants : var_map;
  if (!CanDecomposeCallExprPattern(pattern, value, scalar_args, &known)) return;
  auto pattern_binary = std::dynamic_pointer_cast<const BinaryExpr>(pattern);
  auto value_binary = std::dynamic_pointer_cast<const BinaryExpr>(value);
  if (pattern_binary && value_binary) {
    CollectCallExprBindings(pattern_binary->left_, value_binary->left_, context + " left operand", var_map,
                            constraints, allow_affine, scalar_args, physical_bindings);
    CollectCallExprBindings(pattern_binary->right_, value_binary->right_, context + " right operand", var_map,
                            constraints, allow_affine, scalar_args, physical_bindings);
    return;
  }
  auto pattern_unary = std::dynamic_pointer_cast<const UnaryExpr>(pattern);
  auto value_unary = std::dynamic_pointer_cast<const UnaryExpr>(value);
  if (pattern_unary && value_unary) {
    CollectCallExprBindings(pattern_unary->operand_, value_unary->operand_, context + " operand", var_map,
                            constraints, allow_affine, scalar_args, physical_bindings);
  }
}

void CollectCallExprVectorBindings(const std::vector<ExprPtr>& patterns, const std::vector<ExprPtr>& values,
                                   const std::string& context, TypeVarMap& var_map,
                                   std::vector<CallTypeBindingConstraint>& constraints,
                                   bool allow_affine = false, const TypeVarMap* scalar_args = nullptr) {
  const size_t count = std::min(patterns.size(), values.size());
  if (allow_affine) {
    // Keep constants local to this shaped argument: separate inline Tiles
    // may bind the same physical placeholder to different actual extents.
    CallPhysicalBindings bindings;
    std::vector<size_t> pending;
    std::vector<bool> queued(count, true);
    std::vector<std::unordered_set<const Var*>> missing(count);
    std::unordered_map<const Var*, std::vector<size_t>> dependents;
    for (size_t i = 0; i < count; ++i) {
      pending.push_back(i);
      var_collectors::VarDefUseCollector uses;
      uses.VisitExpr(scalar_args ? SubstituteKnownCallScalars(patterns[i], *scalar_args) : patterns[i]);
      missing[i] = std::move(uses.var_uses);
      for (const auto* var : missing[i]) dependents[var].push_back(i);
    }
    size_t next = 0;
    size_t notified = 0;
    while (next < pending.size()) {
      const size_t index = pending[next++];
      queued[index] = false;
      CollectCallExprBindings(patterns[index], values[index], context + "[" + std::to_string(index) + "]",
                              var_map, constraints, true, scalar_args, &bindings);
      while (notified < bindings.discovered.size()) {
        const auto* var = bindings.discovered[notified++];
        for (const size_t dependent : dependents[var]) {
          missing[dependent].erase(var);
          // Affine inversion needs at most one unknown. Each axis is visited
          // initially, then at most when its missing count reaches one/zero.
          if (dependent != index && missing[dependent].size() <= 1 && !queued[dependent]) {
            queued[dependent] = true;
            pending.push_back(dependent);
          }
        }
      }
    }
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    CollectCallExprBindings(patterns[i], values[i], context + "[" + std::to_string(i) + "]", var_map,
                            constraints, allow_affine, scalar_args);
  }
}

const std::vector<ExprPtr>& GetEffectiveTileValidShape(const TileType& type) {
  if (type.tile_view_ && !type.tile_view_->valid_shape.empty()) {
    return type.tile_view_->valid_shape;
  }
  return type.shape_;
}

void CheckCallPackedFp4Format(DataType expected, DataType actual, const std::string& context) {
  // Typed calls cannot create a byte alias just by changing the callee annotation.
  CHECK(!(expected.IsPackedFp4() || actual.IsPackedFp4()) || expected == actual)
      << context << ": packed FP4 formats must match; expected " << expected.ToString() << " but got "
      << actual.ToString()
      << "; use an explicit numerical cast, or reinterpret_view for supported byte aliases";
}

void CollectCallTypeBindings(const TypePtr& pattern, const TypePtr& value, const std::string& context,
                             TypeVarMap& var_map, std::vector<CallTypeBindingConstraint>& constraints,
                             const TypeVarMap* scalar_args = nullptr) {
  if (!pattern || !value) return;

  if (auto pattern_tuple = As<TupleType>(pattern)) {
    auto value_tuple = As<TupleType>(value);
    if (!value_tuple) return;
    const size_t count = std::min(pattern_tuple->types_.size(), value_tuple->types_.size());
    for (size_t i = 0; i < count; ++i) {
      CollectCallTypeBindings(pattern_tuple->types_[i], value_tuple->types_[i],
                              context + " tuple element[" + std::to_string(i) + "]", var_map, constraints,
                              scalar_args);
    }
    return;
  }

  if (auto pattern_tensor = AsTensorTypeLike(pattern)) {
    auto value_tensor = AsTensorTypeLike(value);
    if (!value_tensor) return;
    CheckCallPackedFp4Format(pattern_tensor->dtype_, value_tensor->dtype_, context);
    CollectCallExprVectorBindings(pattern_tensor->shape_, value_tensor->shape_, context + " physical shape",
                                  var_map, constraints, true);
    CollectCallExprVectorBindings(GetEffectiveTensorValidShape(*pattern_tensor),
                                  GetEffectiveTensorValidShape(*value_tensor), context + " valid shape",
                                  var_map, constraints);
    if (pattern_tensor->tensor_view_ && value_tensor->tensor_view_) {
      CollectCallExprVectorBindings(pattern_tensor->tensor_view_->stride, value_tensor->tensor_view_->stride,
                                    context + " tensor stride", var_map, constraints);
    }
    return;
  }

  auto pattern_tile = As<TileType>(pattern);
  auto value_tile = As<TileType>(value);
  if (!pattern_tile || !value_tile) return;
  CheckCallPackedFp4Format(pattern_tile->dtype_, value_tile->dtype_, context);
  const size_t physical_constraints_begin = constraints.size();
  CollectCallExprVectorBindings(pattern_tile->shape_, value_tile->shape_, context + " physical shape",
                                var_map, constraints, true, scalar_args);
  for (size_t i = physical_constraints_begin; i < constraints.size(); ++i) {
    constraints[i].tile_physical = true;
  }
  // An omitted valid shape imposes no view contract on the actual Tile.
  // Reusing the formal's physical extents here would bind the same symbol
  // to both the allocation size and a legitimately smaller valid extent.
  if (pattern_tile->tile_view_ && !pattern_tile->tile_view_->valid_shape.empty()) {
    CollectCallExprVectorBindings(pattern_tile->tile_view_->valid_shape,
                                  GetEffectiveTileValidShape(*value_tile), context + " valid shape", var_map,
                                  constraints, false, scalar_args);
  }
  if (pattern_tile->tile_view_ && value_tile->tile_view_) {
    CollectCallExprVectorBindings(pattern_tile->tile_view_->stride, value_tile->tile_view_->stride,
                                  context + " tile stride", var_map, constraints, false, scalar_args);
    CollectCallExprBindings(pattern_tile->tile_view_->start_offset, value_tile->tile_view_->start_offset,
                            context + " tile start_offset", var_map, constraints, false, scalar_args);
  }
}

TypePtr SubstituteCallReturnType(const TypePtr& type, CallTypeSubstitution& substitution) {
  if (!type) return type;
  if (auto tuple = As<TupleType>(type)) {
    std::vector<TypePtr> elements;
    elements.reserve(tuple->types_.size());
    bool changed = false;
    for (const auto& element : tuple->types_) {
      auto new_element = SubstituteCallReturnType(element, substitution);
      if (new_element.get() != element.get()) changed = true;
      elements.push_back(std::move(new_element));
    }
    if (!changed) return type;
    return std::make_shared<TupleType>(std::move(elements));
  }

  const auto memref = GetTypeMemRef(type);
  return CloneTypeWithMemRefAndRemapExprs(
      type, memref, [&substitution](const ExprPtr& expr) { return substitution.VisitExpr(expr); });
}

std::vector<TypePtr> InstantiateCallReturnTypes(const std::vector<VarPtr>& callee_params,
                                                const std::vector<ExprPtr>& args,
                                                const std::vector<TypePtr>& return_types,
                                                const TypeVarMap& shape_bindings) {
  if (return_types.empty()) return return_types;
  // Even a call with identical physical shapes must bind tensor.dim's operand.
  TypeVarMap tensor_args;
  for (size_t i = 0; i < callee_params.size(); ++i) {
    if (callee_params[i] && args[i] && AsTensorTypeLike(callee_params[i]->GetType())) {
      tensor_args.emplace(callee_params[i].get(), args[i]);
    }
  }
  if (shape_bindings.empty() && tensor_args.empty()) return return_types;
  CallTypeSubstitution substitution(shape_bindings, &tensor_args);
  std::vector<TypePtr> result;
  result.reserve(return_types.size());
  for (const auto& rt : return_types) {
    result.push_back(SubstituteCallReturnType(rt, substitution));
  }
  return result;
}

void CollectCallTypeBindings(const std::vector<VarPtr>& callee_params, const std::vector<ExprPtr>& args,
                             TypeVarMap& var_map, std::vector<CallTypeBindingConstraint>& constraints,
                             const TypeVarMap* scalar_args = nullptr) {
  CHECK(callee_params.size() == args.size())
      << "DeduceCallTypeBindings: callee_params size (" << callee_params.size() << ") must match args size ("
      << args.size() << ")";

  for (size_t i = 0; i < callee_params.size(); ++i) {
    if (!callee_params[i] || !args[i]) continue;
    CollectCallTypeBindings(callee_params[i]->GetType(), args[i]->GetType(), "argument " + std::to_string(i),
                            var_map, constraints, scalar_args);
  }
}

TypeVarMap CollectCallScalarArgs(const std::vector<VarPtr>& callee_params, const std::vector<ExprPtr>& args) {
  CHECK(callee_params.size() == args.size())
      << "DeduceCallTypeBindings: callee_params size (" << callee_params.size() << ") must match args size ("
      << args.size() << ")";
  TypeVarMap scalar_args;
  for (size_t i = 0; i < callee_params.size(); ++i) {
    if (callee_params[i] && args[i] && As<ScalarType>(callee_params[i]->GetType())) {
      scalar_args.emplace(callee_params[i].get(), args[i]);
    }
  }
  return scalar_args;
}

// Track Scalar provenance independently of the winning numeric binding. A
// competing observation can retain rows = 2*n after rows was already bound to
// a constant, and deferred metadata inference can introduce further edges.
TypeVarMap CollectCallScalarProvenance(const std::vector<VarPtr>& callee_params,
                                       const TypeVarMap& scalar_args, const TypeVarMap& var_map,
                                       const std::vector<CallTypeBindingConstraint>& constraints) {
  TypeVarMap sources;
  if (scalar_args.empty()) return sources;
  std::unordered_map<const Var*, std::vector<const Var*>> dependents;
  auto add_dependencies = [&](const Var* target, const ExprPtr& expr) {
    var_collectors::VarDefUseCollector uses;
    uses.VisitExpr(expr);
    for (const auto* dependency : uses.var_uses_ordered) dependents[dependency].push_back(target);
  };
  // Map keys are parameter/type variables. Visit them in AST order rather than
  // iterating the pointer-keyed map, so source-span selection is deterministic.
  var_collectors::VarDefUseCollector type_vars;
  for (const auto& param : callee_params) {
    if (!param) continue;
    type_vars.VisitExpr(param);
    var_collectors::VisitTypeExprFields(type_vars, param->GetType());
  }
  for (const auto* var : type_vars.var_uses_ordered) {
    if (const auto binding = var_map.find(var); binding != var_map.end()) {
      add_dependencies(var, binding->second);
    }
  }
  for (const auto& constraint : constraints) {
    add_dependencies(constraint.var.get(), constraint.existing);
    add_dependencies(constraint.var.get(), constraint.candidate);
    if (constraint.scalar_source) add_dependencies(constraint.var.get(), constraint.scalar_source);
  }
  std::vector<const Var*> pending;
  pending.reserve(type_vars.var_uses_ordered.size());
  for (const auto& param : callee_params) {
    if (!param) continue;
    if (const auto scalar = scalar_args.find(param.get()); scalar != scalar_args.end()) {
      if (sources.emplace(param.get(), scalar->second).second) pending.push_back(param.get());
    }
  }
  // Each reachable variable is queued once, including cycles and identity
  // observations. Only formal Scalar parameters seed provenance; arbitrary
  // variables appearing in their actual expressions do not become contracts.
  size_t next = 0;
  while (next < pending.size()) {
    const auto* var = pending[next++];
    const auto found = dependents.find(var);
    if (found == dependents.end()) continue;
    const auto source = sources.at(var);
    for (const auto* dependent : found->second) {
      if (sources.emplace(dependent, source).second) pending.push_back(dependent);
    }
  }
  return sources;
}

struct ScalarTileViewExpr {
  ExprPtr declared;
  ExprPtr observed;
  Span span;
  std::string context;
  std::string field;
  bool actual_tile;
};

// Collect complete expressions once. Structural inference cannot by itself
// validate arbitrary Scalar-dependent metadata or missing actual fields.
void CollectScalarTileViewExprs(const TypePtr& pattern, const TypePtr& value, const TypeVarMap& scalar_args,
                                const std::string& context, std::vector<ScalarTileViewExpr>& exprs) {
  if (auto tuple = As<TupleType>(pattern)) {
    auto actual = As<TupleType>(value);
    for (size_t i = 0; i < tuple->types_.size(); ++i) {
      CollectScalarTileViewExprs(tuple->types_[i],
                                 actual && i < actual->types_.size() ? actual->types_[i] : nullptr,
                                 scalar_args, context + " tuple element[" + std::to_string(i) + "]", exprs);
    }
    return;
  }
  auto tile = As<TileType>(pattern);
  if (!tile || !tile->tile_view_) return;
  auto actual = As<TileType>(value);
  std::optional<TileView> actual_view;
  if (actual) {
    actual_view = tile_view_semantics::GetEffectiveTileView(*actual);
    // An omitted offset denotes zero for scalar argument matching only.
    if (!actual_view->start_offset) actual_view->start_offset = IndexZero();
  }
  auto collect = [&](const ExprPtr& declared, const ExprPtr& observed, const std::string& field) {
    if (!declared) return;
    var_collectors::VarDefUseCollector uses;
    uses.VisitExpr(declared);
    for (const auto* var : uses.var_uses_ordered) {
      if (const auto arg = scalar_args.find(var); arg != scalar_args.end()) {
        exprs.push_back({declared, observed, arg->second->span_, context, field, actual != nullptr});
        return;
      }
    }
  };
  for (size_t i = 0; i < tile->tile_view_->valid_shape.size(); ++i) {
    collect(tile->tile_view_->valid_shape[i],
            actual_view && i < actual_view->valid_shape.size() ? actual_view->valid_shape[i] : nullptr,
            "valid_shape[" + std::to_string(i) + "]");
  }
  for (size_t i = 0; i < tile->tile_view_->stride.size(); ++i) {
    // An absent stride stays unspecified: packed strides depend on tile layout.
    collect(tile->tile_view_->stride[i],
            actual_view && i < actual_view->stride.size() ? actual_view->stride[i] : nullptr,
            "stride[" + std::to_string(i) + "]");
  }
  collect(tile->tile_view_->start_offset, actual_view ? actual_view->start_offset : nullptr, "start_offset");
}

std::vector<ScalarTileViewExpr> CollectScalarTileViewExprs(const std::vector<VarPtr>& callee_params,
                                                           const std::vector<ExprPtr>& args,
                                                           const TypeVarMap& scalar_args) {
  std::vector<ScalarTileViewExpr> exprs;
  if (scalar_args.empty()) return exprs;
  for (size_t i = 0; i < callee_params.size(); ++i) {
    if (callee_params[i] && args[i]) {
      CollectScalarTileViewExprs(callee_params[i]->GetType(), args[i]->GetType(), scalar_args,
                                 "argument " + std::to_string(i), exprs);
    }
  }
  return exprs;
}

void RefineScalarTileViewBindings(const std::vector<ScalarTileViewExpr>& exprs, const TypeVarMap& scalar_args,
                                  TypeVarMap& var_map, std::vector<CallTypeBindingConstraint>& constraints) {
  std::vector<size_t> pending;
  std::vector<bool> queued(exprs.size(), true);
  std::vector<bool> done(exprs.size(), false);
  std::vector<std::unordered_set<const Var*>> subscribed(exprs.size());
  std::unordered_map<const Var*, std::vector<size_t>> dependents;
  pending.reserve(exprs.size());
  for (size_t i = 0; i < exprs.size(); ++i) pending.push_back(i);
  // Failed anchors subscribe to unresolved dependencies. New bindings wake
  // only those fields, rather than rescanning all metadata to a fixed point.
  size_t next = 0;
  while (next < pending.size()) {
    const size_t index = pending[next++];
    queued[index] = false;
    if (done[index]) continue;
    const auto& expr = exprs[index];
    auto expected = ResolveCallExpr(expr.declared, scalar_args, var_map);
    auto observed = expr.observed ? ResolveCallExpr(expr.observed, scalar_args, var_map) : nullptr;
    if (!observed || structural_equal(expected, observed) ||
        ProveValidExtentEqual(expected, observed) == ProofResult::kTrue) {
      done[index] = true;
      continue;
    }
    var_collectors::VarDefUseCollector declared_vars;
    declared_vars.VisitExpr(expr.declared);
    std::vector<const Var*> missing;
    for (const auto* var : declared_vars.var_uses_ordered) {
      if (!scalar_args.count(var) && !var_map.count(var)) missing.push_back(var);
    }
    if (missing.empty()) {
      done[index] = true;
      continue;
    }
    if (CanDecomposeCallExprPattern(expr.declared, expr.observed, &scalar_args, &var_map)) {
      CollectCallExprBindings(expr.declared, expr.observed, expr.context + " " + expr.field, var_map,
                              constraints, false, &scalar_args);
      done[index] = true;
      for (const auto* var : missing) {
        if (!var_map.count(var)) continue;
        const auto found = dependents.find(var);
        if (found == dependents.end()) continue;
        for (const auto dependent : found->second) {
          if (!done[dependent] && !queued[dependent]) {
            pending.push_back(dependent);
            queued[dependent] = true;
          }
        }
      }
      continue;
    }
    var_collectors::VarDefUseCollector dependencies;
    dependencies.VisitExpr(expected);
    dependencies.VisitExpr(observed);
    for (const auto* var : dependencies.var_uses_ordered) {
      if (!var_map.count(var) && subscribed[index].insert(var).second) {
        dependents[var].push_back(index);
      }
    }
  }
}

void ValidateScalarTileViewExprs(const std::vector<ScalarTileViewExpr>& exprs, const TypeVarMap& scalar_args,
                                 const TypeVarMap& var_map) {
  for (const auto& expr : exprs) {
    auto expected = GeneralAnalyzer().Simplify(ResolveCallExpr(expr.declared, scalar_args, var_map));
    auto observed = expr.observed
                        ? GeneralAnalyzer().Simplify(ResolveCallExpr(expr.observed, scalar_args, var_map))
                        : nullptr;
    const bool equal = observed && (structural_equal(expected, observed) ||
                                    ProveValidExtentEqual(expected, observed) == ProofResult::kTrue);
    CHECK_SPAN(equal, expr.span)
        << expr.context << ": Scalar-dependent Tile " << expr.field << " mismatch: expected "
        << PythonPrint(expected) << ", got "
        << (observed ? PythonPrint(observed) : (expr.actual_tile ? "unspecified" : "a non-Tile argument"))
        << "; expressions are not provably equal and inline calls do not emit a runtime shape guard";
  }
}

// Tile physical placeholders specialize independently at inline call sites.
// A symbol also used by tensor metadata, explicit Tile view metadata, or an
// actual scalar parameter still carries a shared contract and remains strict.
void CollectStrictInlineTypeVars(const TypePtr& type, var_collectors::VarDefUseCollector& collector) {
  if (auto tuple = As<TupleType>(type)) {
    for (const auto& element : tuple->types_) CollectStrictInlineTypeVars(element, collector);
    return;
  }
  if (auto tile = As<TileType>(type)) {
    if (tile->tile_view_) {
      for (const auto& dim : tile->tile_view_->valid_shape) collector.VisitExpr(dim);
      for (const auto& stride : tile->tile_view_->stride) collector.VisitExpr(stride);
      if (tile->tile_view_->start_offset) collector.VisitExpr(tile->tile_view_->start_offset);
    }
    return;
  }
  var_collectors::VisitTypeExprFields(collector, type);
}

void CollectInlineTileTypeVars(const TypePtr& type, var_collectors::VarDefUseCollector& collector) {
  if (auto tuple = As<TupleType>(type)) {
    for (const auto& element : tuple->types_) CollectInlineTileTypeVars(element, collector);
  } else if (As<TileType>(type)) {
    var_collectors::VisitTypeExprFields(collector, type);
  }
}

}  // namespace

std::unordered_map<const Var*, ExprPtr> DeduceCallTypeBindings(const std::vector<VarPtr>& callee_params,
                                                               const std::vector<ExprPtr>& args) {
  TypeVarMap var_map;
  std::vector<CallTypeBindingConstraint> constraints;
  const auto scalar_args = CollectCallScalarArgs(callee_params, args);
  CollectCallTypeBindings(callee_params, args, var_map, constraints, &scalar_args);
  const auto scalar_views = CollectScalarTileViewExprs(callee_params, args, scalar_args);
  RefineScalarTileViewBindings(scalar_views, scalar_args, var_map, constraints);
  // An identity observation denotes a dimension already owned by the caller.
  // Keep it even when another argument has a padded physical extent.
  for (const auto& constraint : constraints) {
    if (constraint.var.get() == constraint.existing.get()) {
      var_map[constraint.var.get()] = constraint.var;
    }
  }
  // A callee-only symbol cannot describe two incompatible actual extents.
  // Leave it unbound rather than silently sizing a cloned local from whichever
  // argument happened to be visited first. Compare caller expressions verbatim.
  for (const auto& constraint : constraints) {
    auto it = var_map.find(constraint.var.get());
    if (it == var_map.end() || it->second.get() == constraint.var.get()) continue;
    if (!structural_equal(constraint.existing, constraint.candidate) &&
        ProveValidExtentEqual(constraint.existing, constraint.candidate) != ProofResult::kTrue) {
      var_map.erase(it);
    }
  }
  return var_map;
}

namespace {

struct TensorCallOperand {
  std::vector<ExprPtr> formal;
  std::vector<ExprPtr> actual;
  std::string name;
};

void CollectTensorCallOperands(const TypePtr& formal, const TypePtr& actual, const std::string& name,
                               bool blocked_dispatch, std::vector<TensorCallOperand>& operands) {
  if (auto tensor = AsTensorTypeLike(formal)) {
    auto arg = AsTensorTypeLike(actual);
    if (!arg) return;
    auto& pair = operands.emplace_back(TensorCallOperand{tensor->shape_, arg->shape_, name});
    const auto& view = tensor->tensor_view_;
    if (blocked_dispatch && view && view->layout == TensorLayout::NZ &&
        (!arg->tensor_view_ || arg->tensor_view_->layout == TensorLayout::ND) && pair.actual.size() >= 2 &&
        tensor_view_semantics::IsBlockedNzShape(pair.formal, tensor->dtype_, view->c0)) {
      // BlockNzTensorViews changes the CHIP signature to [B, C/c0, R/16, 16, c0].
      // The HOST descriptor still describes whole matrices in logical coordinates.
      const auto& blocked = tensor->shape_;
      // A descriptor already carrying the physical fractal axes binds them
      // directly, including when the batch extent is dynamic.
      if (pair.actual.size() == blocked.size() &&
          std::equal(blocked.begin() + 1, blocked.end(), pair.actual.begin() + 1, AreExprsEqual)) {
        return;
      }
      const size_t row_axis = pair.actual.size() - 2;
      ExprPtr batch = MakeIndexConst(1);
      for (size_t i = 0; i < row_axis; ++i) {
        batch = tensor_view_semantics::MakeIndexMul(batch, pair.actual[i]);
      }
      pair.actual = {batch, pair.actual[row_axis], pair.actual.back()};
      pair.formal = {blocked[0], tensor_view_semantics::MakeIndexMul(blocked[2], blocked[3]),
                     tensor_view_semantics::MakeIndexMul(blocked[1], blocked[4])};
    }
  } else if (auto tuple = As<TupleType>(formal)) {
    if (auto arg = As<TupleType>(actual)) {
      for (size_t i = 0; i < std::min(tuple->types_.size(), arg->types_.size()); ++i) {
        CollectTensorCallOperands(tuple->types_[i], arg->types_[i], name + "[" + std::to_string(i) + "]",
                                  blocked_dispatch, operands);
      }
    }
  }
}

bool CallExtentsDisagree(const ExprPtr& expected, const ExprPtr& actual) {
  if (expected == actual || !AreComparableIntegerScalarExprs(expected, actual)) return false;
  const auto proof = ProveValidExtentEqual(expected, actual);
  if (proof != ProofResult::kUnknown) return proof == ProofResult::kFalse;
  // Equality requires the difference to contain zero. In particular, a
  // formal 2*R cannot bind to an odd extent by truncating integer division.
  return GeneralAnalyzer().modular_set(MakeSub(expected, actual)).base != 0;
}

}  // namespace

std::optional<CallTensorShapeError> FindCallTensorShapeError(const std::vector<VarPtr>& params,
                                                             const std::vector<ExprPtr>& args,
                                                             const Function& callee, bool worker_dispatch,
                                                             IRMutator* caller_extents) {
  // LowerL2TensorCollectives shares one descriptor-driven template per dtype.
  // Its sampled signature extents are not part of the builtin ABI.
  if (callee.HasAttr(kAttrBuiltinTemplateDir) &&
      callee.GetAttr<bool>(kAttrRequireContiguousOperands, false)) {
    return std::nullopt;
  }
  const bool bind_symbols = caller_extents && callee.func_type_ != FunctionType::Inline;
  CHECK(params.size() == args.size())
      << "callee_params size (" << params.size() << ") must match args size (" << args.size() << ")";
  const bool blocked_dispatch = worker_dispatch && callee.HasAttr(tensor_view_semantics::kNzBlockedAttr);
  std::vector<TensorCallOperand> operands;
  for (size_t i = 0; i < args.size(); ++i) {
    if (params[i] && args[i]) {
      CollectTensorCallOperands(params[i]->GetType(), args[i]->GetType(), params[i]->name_hint_,
                                blocked_dispatch, operands);
    }
  }
  TypeVarMap bindings;
  if (bind_symbols) bindings = CollectCallScalarArgs(params, args);
  std::vector<CallTypeBindingConstraint> constraints;
  for (const auto& [formal, actual, name] : operands) {
    if (formal.size() != actual.size()) {
      return CallTensorShapeError{typecheck::ErrorType::SHAPE_DIMENSION_MISMATCH,
                                  "parameter '" + name + "' expects rank " + std::to_string(formal.size()) +
                                      ", got rank " + std::to_string(actual.size()) +
                                      ". Match tensor ranks at the call site; use explicit indexing or "
                                      "drop_dims for sliced unit axes."};
    }
    if (bind_symbols) {
      CollectCallExprVectorBindings(formal, actual, name, bindings, constraints, true);
    }
  }
  // Collect all operands first: a later tensor or scalar can determine an
  // earlier compound extent. Unknown caller extents can still match at runtime.
  CallTypeSubstitution subst(bindings);
  auto caller_value = [&](const ExprPtr& expr) {
    return caller_extents ? caller_extents->VisitExpr(expr) : expr;
  };
  for (const auto& [formal, actual, name] : operands) {
    for (size_t axis = 0; axis < formal.size(); ++axis) {
      const auto& dim = formal[axis];
      if (!bind_symbols && !As<ConstInt>(dim)) continue;
      const auto expected = bind_symbols ? caller_value(subst.VisitExpr(dim)) : dim;
      const auto extent = caller_value(actual[axis]);
      if (CallExtentsDisagree(expected, extent)) {
        return CallTensorShapeError{typecheck::ErrorType::SHAPE_VALUE_MISMATCH,
                                    "parameter '" + name + "' expects extent " + PythonPrint(expected) +
                                        " at axis " + std::to_string(axis) + ", got " + PythonPrint(extent)};
      }
    }
  }
  for (const auto& constraint : constraints) {
    if (constraint.existing == constraint.candidate) continue;
    const auto first = caller_value(subst.VisitExpr(constraint.existing));
    const auto next = caller_value(subst.VisitExpr(constraint.candidate));
    if (!AreExprsEqual(first, next) && ProveValidExtentEqual(first, next) != ProofResult::kTrue) {
      return CallTensorShapeError{typecheck::ErrorType::SHAPE_VALUE_MISMATCH,
                                  "shape symbol '" + constraint.var->name_hint_ +
                                      "' has conflicting bindings " + PythonPrint(first) + " and " +
                                      PythonPrint(next) + " at " + constraint.context};
    }
  }
  return std::nullopt;
}

std::vector<TypePtr> DeduceCallReturnType(const std::vector<VarPtr>& callee_params,
                                          const std::vector<ExprPtr>& args,
                                          const std::vector<TypePtr>& return_types, bool is_inline) {
  // An inline call without results requests validation of its shared Tile
  // contracts. Keep legacy Tensor-only void helpers' per-operand dimensions.
  const bool validate_inline_tiles = is_inline && return_types.empty();
  TypeVarMap var_map;
  std::vector<CallTypeBindingConstraint> constraints;
  TypeVarMap scalar_args;
  if (is_inline) {
    // Scalar values are authoritative even when their only type occurrence is
    // in a Tile view. Seed every argument first so parameter order cannot let
    // metadata replace an actual value, including a caller-owned identity.
    scalar_args = CollectCallScalarArgs(callee_params, args);
    var_map = scalar_args;
  }
  CollectCallTypeBindings(callee_params, args, var_map, constraints, is_inline ? &scalar_args : nullptr);
  // Void callees still consume their arguments: equal carrier geometry must
  // not let an E2M1 buffer reach an E1M2 body (or vice versa) without a cast.
  if (return_types.empty() && !validate_inline_tiles) return return_types;
  const auto scalar_views = CollectScalarTileViewExprs(callee_params, args, scalar_args);
  if (is_inline) RefineScalarTileViewBindings(scalar_views, scalar_args, var_map, constraints);
  if (var_map.empty()) return InstantiateCallReturnTypes(callee_params, args, return_types, var_map);

  var_collectors::VarDefUseCollector strict_vars;
  if (is_inline) {
    for (const auto& param : callee_params) {
      if (!param) continue;
      if (As<ScalarType>(param->GetType())) strict_vars.VisitExpr(param);
      CollectStrictInlineTypeVars(param->GetType(), strict_vars);
    }
  }

  std::unordered_set<const Var*> relevant_vars;
  if (validate_inline_tiles) {
    var_collectors::VarDefUseCollector tile_vars;
    for (const auto& param : callee_params) {
      if (param) CollectInlineTileTypeVars(param->GetType(), tile_vars);
    }
    std::vector<const Var*> pending;
    for (const auto* var : tile_vars.var_uses_ordered) {
      if (strict_vars.var_uses.count(var) && relevant_vars.insert(var).second) pending.push_back(var);
    }
    // Retain every argument for transitive proofs: M = 2*N must also check
    // repeated bindings of N. Unrelated Tensor dimensions remain independent.
    std::unordered_map<const Var*, std::vector<const CallTypeBindingConstraint*>> dependencies;
    for (const auto& constraint : constraints) dependencies[constraint.var.get()].push_back(&constraint);
    auto add_dependencies = [&](const ExprPtr& expr) {
      var_collectors::VarDefUseCollector uses;
      uses.VisitExpr(expr);
      for (const auto* var : uses.var_uses_ordered) {
        if (relevant_vars.insert(var).second) pending.push_back(var);
      }
    };
    // Dependencies append to this worklist, so process its growing tail.
    size_t next = 0;
    while (next < pending.size()) {
      const auto* var = pending[next++];
      if (const auto binding = var_map.find(var); binding != var_map.end()) {
        add_dependencies(binding->second);
      }
      if (const auto found = dependencies.find(var); found != dependencies.end()) {
        for (const auto* constraint : found->second) {
          add_dependencies(constraint->existing);
          add_dependencies(constraint->candidate);
          if (constraint->scalar_source) add_dependencies(constraint->scalar_source);
        }
      }
    }
  }

  // Validate repeated bindings only after all arguments have contributed.
  // A constraint may mention another callee placeholder that is bound by a
  // later argument (for example STAGED = NR * 64, then NR = world_size()).
  for (const auto& constraint : constraints) {
    if (validate_inline_tiles && !relevant_vars.count(constraint.var.get())) continue;
    if (is_inline && constraint.tile_physical && !strict_vars.var_uses.count(constraint.var.get())) continue;
    if (structural_equal(constraint.existing, constraint.candidate)) continue;
    CallTypeSubstitution substitution(var_map);
    auto existing = substitution.VisitExpr(constraint.existing);
    auto candidate = substitution.VisitExpr(constraint.candidate);
    if (structural_equal(existing, candidate)) continue;
    CHECK_SPAN(ProveValidExtentEqual(existing, candidate) == ProofResult::kTrue, constraint.existing->span_)
        << "Dynamic type variable '" << constraint.var->name_hint_ << "' has conflicting bindings "
        << PythonPrint(existing) << " and " << PythonPrint(candidate) << " that are not provably equal at "
        << constraint.context << "; cross-function calls do not emit a runtime shape guard";
  }
  if (is_inline) {
    // Select complete fields after refinement, including fields that depend on
    // Scalars through shared dimensions rather than mentioning them directly.
    const auto scalar_sources = CollectCallScalarProvenance(callee_params, scalar_args, var_map, constraints);
    const auto dependent_views = CollectScalarTileViewExprs(callee_params, args, scalar_sources);
    ValidateScalarTileViewExprs(dependent_views, scalar_args, var_map);
  }
  if (return_types.empty()) return return_types;

  // Do not choose the first Tile argument's extent for another operand. Leave
  // only conflicting generic Tile symbols unresolved; InlineFunctions retypes
  // the result from its actual returned expression after splicing the body.
  if (is_inline) {
    const auto inline_bindings = DeduceCallTypeBindings(callee_params, args);
    for (const auto& constraint : constraints) {
      if (!constraint.tile_physical || strict_vars.var_uses.count(constraint.var.get())) continue;
      const auto found = inline_bindings.find(constraint.var.get());
      if (found == inline_bindings.end()) {
        var_map.erase(constraint.var.get());
      } else {
        var_map[constraint.var.get()] = found->second;
      }
    }
  }

  return InstantiateCallReturnTypes(callee_params, args, return_types, var_map);
}

// A packed tile counts byte carriers along BLayout's contiguous axis. Changing
// that axis must preserve logical rows/columns, not the raw carrier shape:
// row-major [M,K/2] becomes column-major [M/2,K]. PTOAS expands only the
// destination's packing axis when declaring the ISA tile.
void RetargetPackedFp4Geometry(DataType dtype, TileLayout source_layout, TileLayout target_layout,
                               std::vector<ExprPtr>& shape, TileView& view, const Span& span,
                               const std::string& op_name) {
  if (!dtype.IsPackedFp4() || source_layout == target_layout) return;
  CHECK_SPAN(shape.size() >= 2, span)
      << op_name << ": changing a packed FP4 packing axis requires at least two dimensions";
  const size_t old_axis = source_layout == TileLayout::col_major ? shape.size() - 2 : shape.size() - 1;
  const size_t new_axis = target_layout == TileLayout::col_major ? shape.size() - 2 : shape.size() - 1;
  auto convert = [&](std::vector<ExprPtr>& dims) {
    if (dims.empty()) return;
    auto two = std::make_shared<ConstInt>(2, DataType::INDEX, span);
    auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, span);
    CHECK_SPAN(DimensionsEqual(MakeFloorMod(dims[new_axis], two, span), zero), span)
        << op_name << ": packed FP4 layout conversion requires an even extent on the new packing axis";
    if (auto extent = As<ConstInt>(dims[new_axis])) {
      dims[new_axis] = std::make_shared<ConstInt>(extent->value_ / 2, extent->dtype(), span);
    } else {
      dims[new_axis] = MakeFloorDiv(dims[new_axis], two, span);
    }
    if (auto extent = As<ConstInt>(dims[old_axis])) {
      CHECK_SPAN(extent->value_ <= std::numeric_limits<int64_t>::max() / 2, span)
          << op_name << ": packed FP4 layout conversion extent overflows int64";
      dims[old_axis] = std::make_shared<ConstInt>(extent->value_ * 2, extent->dtype(), span);
    } else {
      dims[old_axis] = MakeMul(dims[old_axis], two, span);
    }
  };
  convert(shape);
  convert(view.valid_shape);
}

// Public shapes count byte carriers. MX arithmetic and scales count values;
// expand the contiguous axis before inferring M/K/N, including before memory
// inference has moved an ND/DN operand into its hardware Left/Right layout.
std::vector<ExprPtr> GetMatmulLogicalShape(const TileTypePtr& tile, bool valid) {
  auto dims = valid ? GetValidShape(tile) : tile->shape_;
  if (!tile->dtype_.IsPackedFp4()) return dims;
  INTERNAL_CHECK(dims.size() == 2) << "Internal error: matmul logical shape requires rank two";
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  // L0A's special one-row vector transfer packs K, even though the
  // descriptor keeps the Cube-mandated column-major block layout.
  const auto rows = As<ConstInt>(tile->shape_[0]);
  const bool is_left_vector = tile->GetMemorySpace() == MemorySpace::Left && rows && rows->value_ == 1;
  const size_t axis = view.blayout == TileLayout::col_major && !is_left_vector ? 0 : 1;
  dims[axis] = AdjustPackedFp4CastLastDim({dims[axis]}, tile->dtype_, DataType::FP32, Span::unknown())[0];
  return dims;
}

}  // namespace ir
}  // namespace pypto
