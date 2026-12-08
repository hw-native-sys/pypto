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

/**
 * @file transform.cpp
 * @brief Shape transformation tensor operations (reshape, transpose)
 *
 * This file implements shape transformation operations for tensors including
 * reshape and transpose operations.
 */

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/reinterpret_view_semantics.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {

namespace {
// ============================================================================
// Helper Functions (file-local)
// ============================================================================

/**
 * @brief Normalize axis index to handle negative indexing
 *
 * @param axis The axis index (can be negative)
 * @param ndim The number of dimensions
 * @return The normalized axis index
 */
int NormalizeAxis(int axis, size_t ndim) {
  if (axis < 0) {
    axis += static_cast<int>(ndim);
  }
  CHECK(axis >= 0 && axis < static_cast<int>(ndim))
      << "Axis " << axis << " is out of range for " << ndim << "D tensor";
  return axis;
}

// Stride / shape-product helpers live in
// include/pypto/ir/transforms/utils/tensor_view_semantics.h so passes,
// verifiers, and op type-inference all share one implementation.
using tensor_view_semantics::BuildRowMajorStrides;
using tensor_view_semantics::ComputeShapeProduct;
using tensor_view_semantics::MakeIndexMul;

bool ExprEqual(const ExprPtr& lhs, const ExprPtr& rhs) {
  auto lhs_const = As<ConstInt>(lhs);
  auto rhs_const = As<ConstInt>(rhs);
  if (lhs_const && rhs_const) return lhs_const->value_ == rhs_const->value_;
  return structural_equal(lhs, rhs);
}

ExprPtr LeadingProduct(const std::vector<ExprPtr>& dims) {
  ExprPtr product = std::make_shared<ConstInt>(1, DataType::INDEX, Span::unknown());
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    product = MakeIndexMul(product, dims[i]);
  }
  return product;
}

ExprPtr ShapeProduct(const std::vector<ExprPtr>& dims) {
  ExprPtr product = std::make_shared<ConstInt>(1, DataType::INDEX, Span::unknown());
  for (const auto& dim : dims) {
    product = MakeIndexMul(product, dim);
  }
  return product;
}

bool IsNdLeadingCollapseTo2D(const std::vector<ExprPtr>& source_shape,
                             const std::vector<ExprPtr>& source_valid_shape,
                             const std::vector<ExprPtr>& target_shape,
                             const std::vector<ExprPtr>& target_valid_shape) {
  if (source_shape.empty() || source_valid_shape.size() != source_shape.size() || target_shape.size() != 2 ||
      target_valid_shape.size() != 2) {
    return false;
  }
  const bool is_leading_collapse = ExprEqual(target_shape[0], LeadingProduct(source_shape)) &&
                                   ExprEqual(target_shape[1], source_shape.back()) &&
                                   ExprEqual(target_valid_shape[0], LeadingProduct(source_valid_shape)) &&
                                   ExprEqual(target_valid_shape[1], source_valid_shape.back());
  const auto one = std::make_shared<ConstInt>(1, DataType::INDEX, Span::unknown());
  const bool is_linear_prefix_collapse = ExprEqual(target_shape[0], one) &&
                                         ExprEqual(target_shape[1], ShapeProduct(source_shape)) &&
                                         ExprEqual(target_valid_shape[0], one) &&
                                         ExprEqual(target_valid_shape[1], ShapeProduct(source_valid_shape));
  if (!is_leading_collapse && !is_linear_prefix_collapse) {
    return false;
  }

  bool past_boundary = false;
  const size_t checked_rank = is_linear_prefix_collapse ? source_shape.size() : source_shape.size() - 1;
  for (size_t i = 0; i < checked_rank; ++i) {
    const bool is_full = ExprEqual(source_valid_shape[i], source_shape[i]);
    if (past_boundary && !is_full) return false;
    auto valid_dim = As<ConstInt>(source_valid_shape[i]);
    if (!past_boundary && !(valid_dim && valid_dim->value_ == 1)) {
      past_boundary = true;
    }
  }
  return true;
}

// Compare the last sampled coordinate against its bound. In the all-static
// case compare by division so an overflowing (count - 1) * step cannot wrap
// back into the parent. Dynamic bounds follow the existing tensor contract.
bool WindowExceedsBound(const ExprPtr& count, const ExprPtr& offset, const ExprPtr& step,
                        const ExprPtr& bound, arith::Analyzer& analyzer) {
  auto n = As<ConstInt>(count);
  auto start = As<ConstInt>(offset);
  auto increment = As<ConstInt>(step);
  auto limit = As<ConstInt>(bound);
  if (n && start && increment && limit) {
    if (n->value_ == 0) return false;
    return start->value_ >= limit->value_ ||
           n->value_ - 1 > (limit->value_ - 1 - start->value_) / increment->value_;
  }
  auto one = std::make_shared<ConstInt>(1, DataType::INDEX, count->span_);
  auto last = MakeAdd(offset, MakeMul(MakeSub(count, one), step));
  return analyzer.CanProve(MakeGe(last, bound));
}

// Window geometry consumes scalar values. Bind payload reads before constructing the descriptor.
class WindowGeometryChecker : public IRVisitor {
 protected:
  void VisitExpr_(const VarPtr&) override {}
  void VisitExpr_(const IterArgPtr&) override {}

  void VisitExpr_(const CallPtr& call) override {
    const auto* entry = LookupOpEntry(call->op_);
    CHECK_SPAN(entry && entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::NoAccess,
               call->span_)
        << "tensor.view: bind the result of " << call->op_->name_
        << " to a scalar variable before using it in window shape, offsets, steps or valid_shape";
    IRVisitor::VisitExpr_(call);
  }

  void VisitExpr_(const SubmitPtr& submit) override {
    CHECK_SPAN(false, submit->span_) << "tensor.view: bind a submit result to a scalar variable before using "
                                        "it in window shape, offsets, steps or valid_shape";
  }
};

// A sampled window preserves the source layout. All geometry operands use the
// immediate parent's coordinates, including when that parent is itself sampled.
TypePtr DeduceTensorWindowView(const std::vector<ExprPtr>& args, TensorLayout new_layout) {
  auto source = AsTensorTypeLike(args[0]->GetType());
  CHECK(source) << "tensor.view window requires a GM tensor";
  const auto rank = source->shape_.size();
  CHECK(rank > 0) << "tensor.view window requires rank >= 1";
  TensorView view = source->tensor_view_.value_or(TensorView{});
  CHECK(new_layout == view.layout && (new_layout == TensorLayout::ND || new_layout == TensorLayout::DN))
      << "tensor.view window must preserve its parent ND or DN layout";
  CHECK(view.layout != TensorLayout::DN || rank >= 2) << "tensor.view DN window requires rank >= 2";
  CHECK(!source->dtype_.IsPackedFp4() && storage_size::GetStorageBitWidth(source->dtype_) % 8 == 0)
      << "tensor.view window requires a byte-addressable scalar element";
  WindowGeometryChecker geometry_checker;
  auto geometry = [&](size_t operand) {
    auto tuple = As<MakeTuple>(args[operand]);
    CHECK(tuple && tuple->elements_.size() == rank) << "tensor.view window geometry must match parent rank";
    for (const auto& dim : tuple->elements_) {
      auto scalar = As<ScalarType>(dim->GetType());
      CHECK(scalar && (scalar->dtype_.IsInt() || scalar->dtype_ == DataType::INDEX))
          << "tensor.view window geometry must contain integers";
      geometry_checker.VisitExpr(dim);
    }
    return tuple->elements_;
  };
  const auto shape = geometry(1);
  const auto offsets = geometry(2);
  const auto steps = geometry(3);
  const auto valid_shape = args.size() == 5 ? geometry(4) : shape;
  const auto& parent_valid = view.valid_shape.empty() ? source->shape_ : view.valid_shape;
  CHECK(parent_valid.size() == rank) << "tensor.view parent valid shape rank mismatch";
  if (view.stride.empty()) {
    view.stride = tensor_view_semantics::BuildLogicalStridesFromLayout(source->shape_, view.layout);
  }
  auto canonical = tensor_view_semantics::CheckCanonicalView(source->shape_, view.stride, view.layout);
  CHECK(canonical.ok) << "tensor.view window has an invalid parent stride: " << canonical.reason;
  arith::Analyzer analyzer;
  auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, args[0]->span_);
  for (size_t i = 0; i < rank; ++i) {
    CHECK(!analyzer.CanProve(MakeLe(shape[i], zero))) << "tensor.view window shape must be positive";
    CHECK(!analyzer.CanProve(MakeLe(steps[i], zero))) << "tensor.view window steps must be positive";
    CHECK(!analyzer.CanProve(MakeLt(offsets[i], zero))) << "tensor.view window offsets must be nonnegative";
    CHECK(!analyzer.CanProve(MakeLt(valid_shape[i], zero)) &&
          !analyzer.CanProve(MakeGt(valid_shape[i], shape[i])))
        << "invalid tensor.view window valid shape";
    CHECK(!WindowExceedsBound(shape[i], offsets[i], steps[i], source->shape_[i], analyzer))
        << "tensor.view window exceeds parent shape";
    if (!view.valid_shape.empty() && !analyzer.CanProveEqual(valid_shape[i], zero)) {
      CHECK(!WindowExceedsBound(valid_shape[i], offsets[i], steps[i], parent_valid[i], analyzer))
          << "tensor.view window exceeds parent validity";
    }
    auto child_stride = MakeIndexMul(view.stride[i], steps[i]);
    CHECK(!(As<ConstInt>(view.stride[i]) && As<ConstInt>(steps[i])) || As<ConstInt>(child_stride))
        << "tensor.view window stride overflows index range";
    view.stride[i] = std::move(child_stride);
  }
  view.valid_shape = args.size() == 5 ? valid_shape : std::vector<ExprPtr>{};
  if (auto dist = As<DistributedTensorType>(source)) {
    return std::make_shared<DistributedTensorType>(shape, dist->dtype_, std::nullopt, std::move(view),
                                                   dist->window_buffer_);
  }
  return std::make_shared<TensorType>(shape, source->dtype_, std::nullopt, std::move(view));
}

}  // anonymous namespace

// ============================================================================
// Type Inference Functions
// ============================================================================

TypePtr DeduceTensorReshapeType(const std::vector<ExprPtr>& args,
                                const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // tensor.reshape requires 2 arguments (input, shape) with optional 3rd (valid_shape)
  CHECK(args.size() == 2 || args.size() == 3)
      << "tensor.reshape requires 2 or 3 arguments (input, shape[, valid_shape]), but got " << args.size();

  // First argument must be TensorType
  auto tensor_type = As<TensorType>(args[0]->GetType());
  CHECK(tensor_type) << "tensor.reshape requires first argument to be a TensorType, but got "
                     << args[0]->GetType()->TypeName();
  CHECK_SPAN(!tensor_type->tensor_view_ || !IsMxTensorLayout(tensor_type->tensor_view_->layout),
             args[0]->span_)
      << "tensor.reshape does not support MX-layout tensors";
  CHECK_SPAN(!tensor_type->dtype_.IsPackedFp4(), args[0]->span_)
      << "tensor.reshape is not supported for FP4E2M1X2/FP4E1M2X2 (see docs/en/dev/fp4.md)";

  // Second argument must be TupleType (shape)
  auto shape_tuple_type = As<TupleType>(args[1]->GetType());
  CHECK(shape_tuple_type) << "tensor.reshape requires shape to be TupleType, but got "
                          << args[1]->GetType()->TypeName();

  // Validate all shape elements are ScalarType with integer dtype
  for (size_t i = 0; i < shape_tuple_type->types_.size(); ++i) {
    auto scalar_type = As<ScalarType>(shape_tuple_type->types_[i]);
    CHECK(scalar_type) << "tensor.reshape shape tuple element " << i << " must be ScalarType, but got "
                       << shape_tuple_type->types_[i]->TypeName();
    CHECK(scalar_type->dtype_.IsInt())
        << "tensor.reshape shape tuple element " << i << " must have integer dtype, but got "
        << scalar_type->dtype_.ToString();
  }

  // Extract new shape dimensions
  // If args[1] is MakeTuple, extract elements directly to preserve constants
  // Otherwise use TupleGetItemExpr for runtime tuples
  std::vector<ExprPtr> new_shape;
  new_shape.reserve(shape_tuple_type->types_.size());

  if (auto make_tuple = As<MakeTuple>(args[1])) {
    // MakeTuple: extract elements directly to preserve ConstInt
    new_shape = make_tuple->elements_;
  } else {
    // Runtime tuple: use TupleGetItemExpr
    for (size_t i = 0; i < shape_tuple_type->types_.size(); ++i) {
      new_shape.emplace_back(
          std::make_shared<TupleGetItemExpr>(args[1], static_cast<int>(i), args[1]->span_));
    }
  }

  // For static shapes, verify that the total number of elements matches
  int64_t old_product = ComputeShapeProduct(tensor_type->shape_);
  int64_t new_product = ComputeShapeProduct(new_shape);

  if (old_product > 0 && new_product > 0) {
    CHECK(old_product == new_product) << "tensor.reshape: cannot reshape tensor of size " << old_product
                                      << " into shape with size " << new_product;
  }

  // A reshape is a zero-copy view, so it cannot invent data: the result's valid
  // region is the source's, mapped through the reshape. A region the target
  // shape cannot represent is rejected rather than rounded up to fully valid.
  // Row-major flat order needs BOTH an ND layout and packed row-major strides:
  // tensor.transpose of a non-trailing axis pair keeps the ND layout while
  // permuting the strides, so ND alone does not imply the element order the
  // flat-prefix mapping walks.
  bool row_major_contiguous = true;
  if (tensor_type->tensor_view_.has_value()) {
    const TensorView& source_view = *tensor_type->tensor_view_;
    row_major_contiguous =
        source_view.layout == TensorLayout::ND &&
        (source_view.stride.empty() || tile_view_semantics::ShapeExprListsEquivalent(
                                           source_view.stride, BuildRowMajorStrides(tensor_type->shape_)));
  }
  std::vector<ExprPtr> mapped_valid =
      ComputeReshapeValidShape(GetValidShape(tensor_type), tensor_type->shape_, new_shape,
                               row_major_contiguous, args[0]->span_, "tensor.reshape");

  // The optional 3rd argument may narrow the mapped region but may never claim
  // data outside it. Unknown symbolic relations reject, because reshape emits
  // no runtime guard that could cut the request back.
  if (args.size() == 3) {
    auto valid_shape_tuple = As<MakeTuple>(args[2]);
    CHECK(valid_shape_tuple) << "tensor.reshape valid_shape (3rd argument) must be a MakeTuple";
    const std::vector<ExprPtr>& requested = valid_shape_tuple->elements_;
    CHECK_SPAN(requested.size() == new_shape.size(), args[2]->span_)
        << "tensor.reshape: valid_shape rank (" << requested.size() << ") must match the target shape rank ("
        << new_shape.size() << ")";
    const ExprPtr zero = std::make_shared<ConstInt>(0, DataType::INDEX, args[2]->span_);
    for (size_t i = 0; i < requested.size(); ++i) {
      // An upper bound alone admits a negative extent: -1 <= 5 proves true, and
      // a negative valid_shape is not a region at all. Zero stays legal -- it is
      // how an empty region is spelled.
      CHECK_SPAN(ProveValidExtentLessEqual(zero, requested[i]) == ProofResult::kTrue, args[2]->span_)
          << "tensor.reshape: explicit valid_shape[" << i << "]=" << PythonPrint(requested[i])
          << " must be provably >= 0; a valid extent counts real elements";
      const ProofResult within_source = ProveValidExtentLessEqual(requested[i], mapped_valid[i]);
      CHECK_SPAN(within_source == ProofResult::kTrue, args[2]->span_)
          << "tensor.reshape: explicit valid_shape[" << i << "]=" << PythonPrint(requested[i])
          << " is not provably within the source-derived extent " << PythonPrint(mapped_valid[i]);
    }
    mapped_valid = requested;
  }

  // Return new TensorType with reshaped dimensions and same dtype. A fully valid
  // region is canonicalized away by the constructor, leaving no view at all.
  const PadValue pad =
      tensor_type->tensor_view_.has_value() ? tensor_type->tensor_view_->pad : PadValue::null;
  TensorView tensor_view({}, TensorLayout::ND, std::move(mapped_valid), pad);
  return std::make_shared<TensorType>(new_shape, tensor_type->dtype_, std::nullopt,
                                      std::make_optional(std::move(tensor_view)));
}

TypePtr DeduceTensorReinterpretViewType(const std::vector<ExprPtr>& args,
                                        const std::vector<std::pair<std::string, std::any>>& kwargs) {
  constexpr const char* kOpName = "tensor.reinterpret_view";
  CHECK(args.size() == 1 || args.size() == 2)
      << kOpName << " requires 1 or 2 arguments (data[, shape]), but got " << args.size();
  CHECK_SPAN(!As<DistributedTensorType>(args[0]->GetType()), args[0]->span_)
      << kOpName << " does not support DistributedTensorType in the initial implementation";

  auto tensor_type = As<TensorType>(args[0]->GetType());
  CHECK_SPAN(tensor_type, args[0]->span_)
      << kOpName << " requires data to be a TensorType, but got " << args[0]->GetType()->TypeName();
  CHECK_SPAN(!tensor_type->tensor_view_ || !IsMxTensorLayout(tensor_type->tensor_view_->layout),
             args[0]->span_)
      << kOpName << " does not support MX-layout tensors";
  CHECK_SPAN(!tensor_type->shape_.empty(), args[0]->span_) << kOpName << " requires a tensor rank >= 1";

  const DataType target_dtype = GetRequiredKwarg<DataType>(kwargs, "dtype", kOpName);
  const TensorLayout layout =
      tensor_type->tensor_view_.has_value() ? tensor_type->tensor_view_->layout : TensorLayout::ND;
  // NZ is a legal TensorType layout (in its blocked form), but reinterpreting a
  // fractal-blocked buffer under a new dtype would silently change which bytes
  // each element maps to — the fractal geometry is dtype-dependent (c0 = 32 /
  // sizeof(dtype)). Refuse rather than mis-address.
  CHECK_SPAN(layout != TensorLayout::NZ, args[0]->span_)
      << kOpName << " does not support the NZ layout: its fractal blocking depends on the element "
      << "size, so reinterpreting the dtype would remap every element. Slice the NZ tensor directly.";
  CHECK_SPAN(layout != TensorLayout::DN || tensor_type->shape_.size() >= 2, args[0]->span_)
      << kOpName << " requires rank >= 2 for DN layout";

  bool preserve_explicit_stride = false;
  if (tensor_type->tensor_view_.has_value() && !tensor_type->tensor_view_->stride.empty()) {
    const auto expected_stride =
        tensor_view_semantics::BuildLogicalStridesFromLayout(tensor_type->shape_, layout);
    CHECK_SPAN(
        tile_view_semantics::ShapeExprListsEquivalent(tensor_type->tensor_view_->stride, expected_stride),
        args[0]->span_)
        << kOpName << " only supports packed tensors with canonical strides for their layout";
    preserve_explicit_stride = true;
  }

  std::optional<std::vector<ExprPtr>> requested_shape;
  if (args.size() == 2) {
    requested_shape = reinterpret_view_semantics::ExtractShape(args[1], kOpName);
    CHECK_SPAN(layout != TensorLayout::DN || requested_shape->size() >= 2, args[1]->span_)
        << kOpName << " requires target rank >= 2 for DN layout";
  }

  const size_t contiguous_axis =
      layout == TensorLayout::DN ? tensor_type->shape_.size() - 2 : tensor_type->shape_.size() - 1;
  const std::vector<ExprPtr> source_valid =
      tensor_type->tensor_view_.has_value() ? tensor_type->tensor_view_->valid_shape : std::vector<ExprPtr>{};
  auto plan = reinterpret_view_semantics::Resolve(tensor_type->shape_, source_valid, tensor_type->dtype_,
                                                  target_dtype, contiguous_axis, requested_shape, kOpName,
                                                  args[0]->span_);

  TensorView result_view;
  result_view.layout = layout;
  result_view.valid_shape = std::move(plan.valid_shape);
  const PadValue source_pad =
      tensor_type->tensor_view_.has_value() ? tensor_type->tensor_view_->pad : PadValue::null;
  result_view.pad = reinterpret_view_semantics::NormalizePad(source_pad);
  if (preserve_explicit_stride) {
    result_view.stride = tensor_view_semantics::BuildLogicalStridesFromLayout(plan.shape, layout);
  }
  return std::make_shared<TensorType>(std::move(plan.shape), target_dtype, tensor_type->memref_,
                                      std::make_optional(std::move(result_view)));
}

TypePtr DeduceTensorTransposeType(const std::vector<ExprPtr>& args,
                                  const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // tensor.transpose requires 3 arguments (input, axis1, axis2) with optional 4th (valid_shape)
  CHECK(args.size() == 3 || args.size() == 4)
      << "tensor.transpose requires 3 or 4 arguments (input, axis1, axis2[, valid_shape]), but got "
      << args.size();

  // First argument must be TensorType
  auto tensor_type = As<TensorType>(args[0]->GetType());
  CHECK(tensor_type) << "tensor.transpose requires first argument to be a TensorType, but got "
                     << args[0]->GetType()->TypeName();
  CHECK_SPAN(!tensor_type->tensor_view_ || !IsMxTensorLayout(tensor_type->tensor_view_->layout),
             args[0]->span_)
      << "tensor.transpose does not support MX-layout tensors";

  const auto& input_shape = tensor_type->shape_;
  size_t ndim = input_shape.size();

  CHECK(ndim >= 2) << "tensor.transpose requires at least 2 dimensions, but got " << ndim;

  // Second argument is axis1 (ConstInt)
  auto axis1_const = As<ConstInt>(args[1]);
  CHECK(axis1_const) << "tensor.transpose requires second argument (axis1) to be a ConstInt";

  // Third argument is axis2 (ConstInt)
  auto axis2_const = As<ConstInt>(args[2]);
  CHECK(axis2_const) << "tensor.transpose requires third argument (axis2) to be a ConstInt";

  // Normalize axes (handle negative indexing)
  int axis1 = NormalizeAxis(static_cast<int>(axis1_const->value_), ndim);
  int axis2 = NormalizeAxis(static_cast<int>(axis2_const->value_), ndim);

  CHECK(axis1 != axis2) << "tensor.transpose: axis1 and axis2 must be different, but got axis1=" << axis1
                        << ", axis2=" << axis2;
  CHECK_SPAN(!tensor_type->dtype_.IsPackedFp4(), args[0]->span_)
      << "tensor.transpose is not supported for FP4E2M1X2/FP4E1M2X2 (see docs/en/dev/fp4.md)";

  // Create new shape by swapping the specified dimensions
  std::vector<ExprPtr> new_shape = input_shape;
  std::swap(new_shape[axis1], new_shape[axis2]);

  // Encode the post-transpose layout via two complementary mechanisms:
  //
  //  1. Layout tag (ND/DN). Only the canonical trailing-two-dim swap can be
  //     described by toggling the tag — non-trailing transposes leave the tag
  //     unchanged because ND/DN only describes the trailing two dims. PTOAS
  //     reads this tag and EmitMakeTensorViews / EmitTileLoadPTO use it to
  //     drive the implicit "swap last two dims" path used by DN-source loads.
  //
  //  2. Explicit strides. tensor.transpose at orchestration level lowers to
  //     runtime Tensor::transpose, a metadata-only swap of shapes / offsets;
  //     the underlying GM data stays in the source's row-major layout. So the
  //     physical strides for the post-transpose view are the source's strides
  //     reordered at (axis1, axis2). Recording those strides on the result
  //     type lets EmitMakeTensorViews emit a make_tensor_view that matches
  //     the actual memory layout instead of fabricating column-major strides
  //     from the swapped shape (which would be wrong for a row-major source).
  //
  // Why both: the layout tag is needed for PTOAS contracts (it expects DN on
  // any trailing-transposed view at the kernel boundary), while the explicit
  // strides are needed because ND/DN alone cannot distinguish "source data is
  // column-major in the IR shape" (a DN-source tile.load) from "source data is
  // row-major and we want a transposed view of it"
  // (this op's path). The codegen disambiguates by checking
  // tensor_view_->stride: if it's non-empty, skip the implicit DN swap.
  bool is_trailing_swap =
      (static_cast<size_t>(axis1) == ndim - 1 && static_cast<size_t>(axis2) == ndim - 2) ||
      (static_cast<size_t>(axis1) == ndim - 2 && static_cast<size_t>(axis2) == ndim - 1);

  TensorLayout in_layout = TensorLayout::ND;
  PadValue pad = PadValue::null;
  std::vector<ExprPtr> in_valid_shape;
  std::vector<ExprPtr> in_stride;
  if (tensor_type->tensor_view_.has_value()) {
    in_layout = tensor_type->tensor_view_->layout;
    pad = tensor_type->tensor_view_->pad;
    in_valid_shape = tensor_type->tensor_view_->valid_shape;
    in_stride = tensor_type->tensor_view_->stride;
  }
  TensorLayout out_layout = in_layout;
  if (is_trailing_swap) {
    out_layout = (in_layout == TensorLayout::ND) ? TensorLayout::DN : TensorLayout::ND;
  }

  // Resolve the post-transpose strides: prefer input's explicit strides;
  // otherwise derive row-major strides from the input shape (works for both
  // static and dynamic dims — ConstInt chains fold). Then swap at the same
  // axes as the shape swap to reflect the metadata-only transpose.
  std::vector<ExprPtr> result_stride =
      !in_stride.empty() ? std::move(in_stride) : BuildRowMajorStrides(input_shape);
  if (!result_stride.empty()) {
    std::swap(result_stride[axis1], result_stride[axis2]);
  }

  // Carry forward valid_shape. Two cases differ in coordinate system:
  //   - explicit 4th arg: already in the OUTPUT's coordinate system (user
  //     supplies it for the transposed tensor), so use as-is. We also CHECK
  //     that its rank matches the tensor rank to catch user errors early.
  //   - inherited from input's tensor_view_: in the INPUT's coordinate system,
  //     so swap at (axis1, axis2) to match the output shape.
  std::vector<ExprPtr> valid_shape;
  if (args.size() == 4) {
    auto valid_shape_tuple = As<MakeTuple>(args[3]);
    CHECK(valid_shape_tuple) << "tensor.transpose valid_shape (4th argument) must be a MakeTuple";
    valid_shape = valid_shape_tuple->elements_;
    CHECK(valid_shape.size() == ndim) << "tensor.transpose: valid_shape rank (" << valid_shape.size()
                                      << ") must match tensor rank (" << ndim << ")";
  } else if (!in_valid_shape.empty()) {
    valid_shape = std::move(in_valid_shape);
    std::swap(valid_shape[axis1], valid_shape[axis2]);
  }

  // Attach a TensorView whenever any non-default field needs to travel with
  // the result type (strides, non-default layout, valid_shape, or pad). The
  // identity transpose-of-transpose collapses back to a bare TensorType
  // because the strides round-trip to row-major and layout flips back to ND.
  auto strides_match_row_major = [&]() {
    if (result_stride.empty() || out_layout != TensorLayout::ND) return false;
    auto canonical = BuildRowMajorStrides(new_shape);
    if (canonical.size() != result_stride.size()) return false;
    // Equal when both are ConstInt with the same value, OR when the two
    // ExprPtrs point to the same underlying node (covers symbolic Var dims:
    // BuildRowMajorStrides reuses the input shape's ExprPtrs so that the
    // round-trip transpose-of-transpose lands on identical pointers for the
    // dynamic-shape case).
    return std::equal(canonical.begin(), canonical.end(), result_stride.begin(),
                      [](const ExprPtr& a, const ExprPtr& b) {
                        auto ca = As<ConstInt>(a);
                        auto cb = As<ConstInt>(b);
                        if (ca && cb) return ca->value_ == cb->value_;
                        return a == b;
                      });
  };
  bool record_stride = !result_stride.empty() && !strides_match_row_major();
  if (record_stride || out_layout != TensorLayout::ND || !valid_shape.empty() || pad != PadValue::null) {
    TensorView view(record_stride ? std::move(result_stride) : std::vector<ExprPtr>{}, out_layout,
                    std::move(valid_shape), pad);
    return std::make_shared<TensorType>(new_shape, tensor_type->dtype_, std::nullopt,
                                        std::make_optional(std::move(view)));
  }
  return std::make_shared<TensorType>(new_shape, tensor_type->dtype_);
}

// ============================================================================
// Registration Function for Tensor Transform Operations
// ============================================================================

TypePtr DeduceTensorViewType(const std::vector<ExprPtr>& args,
                             const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // tensor.view(src[, shape[, valid_shape]], *, layout=None) reinterprets a tensor over the
  // same physical memory. shape-only derives a canonical view for that shape
  // with the source layout; layout-only preserves the legacy layout-only trailing
  // pair flip; both derive canonical strides from the requested shape+layout.
  CHECK(!args.empty() && args.size() <= 5) << "invalid tensor.view operand count: " << args.size();

  auto src_type = AsTensorTypeLike(args[0]->GetType());
  CHECK(src_type) << "tensor.view: src must be TensorType or DistributedTensorType, got "
                  << args[0]->GetType()->TypeName();

  std::optional<TensorLayout> requested_layout;
  for (const auto& [k, v] : kwargs) {
    if (k == "layout") {
      requested_layout = AnyCast<TensorLayout>(v, "layout");
      break;
    }
  }
  CHECK(args.size() >= 2 || requested_layout.has_value())
      << "tensor.view requires at least one of shape or layout";

  TensorLayout src_layout =
      src_type->tensor_view_.has_value() ? src_type->tensor_view_->layout : TensorLayout::ND;
  TensorLayout new_layout = requested_layout.value_or(src_layout);
  if (args.size() >= 4) return DeduceTensorWindowView(args, new_layout);
  const bool has_shape = args.size() >= 2;
  // FP8E8M0 scale buffers may alias between packed ND storage and the Cube
  // consumer layouts. MX_A_ZZ covers LeftScale boxes; MX_B_NN covers RightScale.
  const bool is_mx_scale_backing_nd_view =
      has_shape && src_type->dtype_ == DataType::FP8E8M0 &&
      ((src_layout == TensorLayout::MX_A_ZZ && new_layout == TensorLayout::ND) ||
       (src_layout == TensorLayout::ND && new_layout == TensorLayout::MX_A_ZZ) ||
       (src_layout == TensorLayout::MX_B_NN && new_layout == TensorLayout::ND) ||
       (src_layout == TensorLayout::ND && new_layout == TensorLayout::MX_B_NN) ||
       (src_layout == TensorLayout::MX_A_ND && new_layout == TensorLayout::ND) ||
       (src_layout == TensorLayout::ND && new_layout == TensorLayout::MX_A_ND));
  CHECK_SPAN((!IsMxTensorLayout(src_layout) && !IsMxTensorLayout(new_layout)) || is_mx_scale_backing_nd_view,
             args[0]->span_)
      << "tensor.view does not support MX layouts except shaped ND/MX_A_ZZ/MX_B_NN backing views "
         "and shaped ND/MX_A_ND backing views for FP8E8M0";
  // NZ is a legal TensorType layout (in its blocked form), but tensor.view
  // reinterprets shape/strides, and a blocked NZ view's dims are a fractal
  // decomposition rather than free axes — re-viewing them would break the
  // addressing. Milestone 1 therefore keeps NZ out of tensor.view except for
  // explicit backing-memory aliases between NZ and 2D ND ([B*(C/c0), R*c0]).
  // Source first: when the source is NZ, ``new_layout`` defaults to it, so
  // checking the destination first would report the derived symptom instead of
  // the annotation the user actually wrote.
  const bool is_nz_backing_alias_candidate =
      has_shape && requested_layout.has_value() &&
      ((src_layout == TensorLayout::NZ && new_layout == TensorLayout::ND) ||
       (src_layout == TensorLayout::ND && new_layout == TensorLayout::NZ));
  if (!is_nz_backing_alias_candidate) {
    CHECK(src_layout != TensorLayout::NZ)
        << "tensor.view does not support an NZ source: its dims are a fractal decomposition, "
        << "so re-viewing them would break the fractal addressing. Slice the NZ tensor directly.";
    CHECK(new_layout != TensorLayout::NZ)
        << "tensor.view cannot produce an NZ layout: the blocked NZ shape is derived from the "
        << "source tensor by BlockNzTensorViews, not chosen at a view site";
  }

  if (src_type->tensor_view_.has_value() && !src_type->tensor_view_->stride.empty()) {
    auto canon_check = tensor_view_semantics::CheckCanonicalView(
        src_type->shape_, src_type->tensor_view_->stride, src_layout, /*relaxed_symbolic=*/true);
    CHECK(canon_check.ok) << "tensor.view: src view is not canonical for layout "
                          << TensorLayoutToString(src_layout) << ": " << canon_check.reason;
  }

  std::vector<ExprPtr> new_shape;
  const bool has_explicit_valid_shape = args.size() == 3;
  if (has_shape && src_type->tensor_view_.has_value() && !src_type->tensor_view_->stride.empty()) {
    auto packed_stride = tensor_view_semantics::BuildLogicalStridesFromLayout(src_type->shape_, src_layout);
    const auto& src_stride = src_type->tensor_view_->stride;
    bool is_packed_source = packed_stride.size() == src_stride.size() &&
                            std::equal(packed_stride.begin(), packed_stride.end(), src_stride.begin(),
                                       [](const ExprPtr& a, const ExprPtr& b) {
                                         auto ca = As<ConstInt>(a);
                                         auto cb = As<ConstInt>(b);
                                         if (ca && cb) return ca->value_ == cb->value_;
                                         return structural_equal(a, b);
                                       });
    CHECK(is_packed_source)
        << "tensor.view: shape reinterpret requires a packed source when the source has explicit stride";
  }
  if (has_shape) {
    auto shape_tuple_type = As<TupleType>(args[1]->GetType());
    CHECK(shape_tuple_type) << "tensor.view: shape must be TupleType, got " << args[1]->GetType()->TypeName();
    for (size_t i = 0; i < shape_tuple_type->types_.size(); ++i) {
      auto scalar_type = As<ScalarType>(shape_tuple_type->types_[i]);
      CHECK(scalar_type) << "tensor.view shape tuple element " << i << " must be ScalarType, but got "
                         << shape_tuple_type->types_[i]->TypeName();
      CHECK(scalar_type->dtype_.IsInt())
          << "tensor.view shape tuple element " << i << " must have integer dtype, got "
          << scalar_type->dtype_.ToString();
    }
    if (auto make_tuple = As<MakeTuple>(args[1])) {
      new_shape = make_tuple->elements_;
    } else {
      for (size_t i = 0; i < shape_tuple_type->types_.size(); ++i) {
        new_shape.emplace_back(
            std::make_shared<TupleGetItemExpr>(args[1], static_cast<int>(i), args[1]->span_));
      }
    }

    for (size_t i = 0; i < new_shape.size(); ++i) {
      if (auto dim = As<ConstInt>(new_shape[i])) {
        CHECK(dim->value_ > 0) << "tensor.view shape dimension " << i << " must be positive, got "
                               << dim->value_;
      }
    }

    int64_t old_product = ComputeShapeProduct(src_type->shape_);
    int64_t new_product = ComputeShapeProduct(new_shape);
    if (old_product >= 0 && new_product >= 0) {
      CHECK(old_product == new_product) << "tensor.view: cannot reinterpret tensor of size " << old_product
                                        << " as shape with size " << new_product;
    }
  } else {
    new_shape = src_type->shape_;
    if (src_layout != new_layout) {
      CHECK(src_type->shape_.size() >= 2)
          << "tensor.view: cross-layout reinterpret requires rank >= 2, got " << src_type->shape_.size();
      std::swap(new_shape[new_shape.size() - 2], new_shape[new_shape.size() - 1]);
    }
  }

  CHECK(!new_shape.empty()) << "tensor.view: target shape must have rank >= 1";
  CHECK(new_layout != TensorLayout::DN || new_shape.size() >= 2)
      << "tensor.view: DN layout requires rank >= 2, got " << new_shape.size();

  bool result_nz_blocked = false;
  if (is_nz_backing_alias_candidate) {
    const auto c0_override = src_type->tensor_view_ ? src_type->tensor_view_->c0 : std::nullopt;
    const int64_t c0 = tensor_view_semantics::NzC0Elems(src_type->dtype_, c0_override);
    auto nz_plane = [&](const std::vector<ExprPtr>& shape,
                        bool blocked) -> std::optional<std::pair<int64_t, int64_t>> {
      if (blocked) {
        if (!tensor_view_semantics::IsBlockedNzShape(shape, src_type->dtype_, c0_override))
          return std::nullopt;
        auto batch = As<ConstInt>(shape[0]);
        auto cols = As<ConstInt>(shape[1]);
        auto rows = As<ConstInt>(shape[2]);
        if (!batch || !cols || !rows || batch->value_ <= 0 || cols->value_ <= 0 || rows->value_ <= 0) {
          return std::nullopt;
        }
        return std::make_pair(batch->value_ * cols->value_,
                              rows->value_ * tensor_view_semantics::kNzFractalRow * c0);
      }
      if (shape.size() < 2) return std::nullopt;
      int64_t batch = 1;
      for (size_t i = 0; i + 2 < shape.size(); ++i) {
        auto extent = As<ConstInt>(shape[i]);
        if (!extent || extent->value_ <= 0 || __builtin_mul_overflow(batch, extent->value_, &batch)) {
          return std::nullopt;
        }
      }
      auto rows = As<ConstInt>(shape[shape.size() - 2]);
      auto cols = As<ConstInt>(shape.back());
      if (!rows || !cols || rows->value_ <= 0 || cols->value_ <= 0 ||
          rows->value_ % tensor_view_semantics::kNzFractalRow != 0 || cols->value_ % c0 != 0) {
        return std::nullopt;
      }
      return std::make_pair(batch * (cols->value_ / c0), rows->value_ * c0);
    };
    auto extract_nd_plane = [&](const std::vector<ExprPtr>& shape) -> std::pair<int64_t, int64_t> {
      CHECK(shape.size() == 2) << "tensor.view: NZ backing ND alias must have rank 2, got " << shape.size();
      auto p0 = As<ConstInt>(shape[0]);
      auto p1 = As<ConstInt>(shape[1]);
      CHECK(p0 && p1 && p0->value_ > 0 && p1->value_ > 0)
          << "tensor.view: NZ backing ND alias requires static positive 2D shape";
      return {p0->value_, p1->value_};
    };
    const bool nz_source = src_layout == TensorLayout::NZ;
    const auto& nz_shape = nz_source ? src_type->shape_ : new_shape;
    const auto nd_plane = extract_nd_plane(nz_source ? new_shape : src_type->shape_);
    const bool known_blocked = nz_source && tensor_view_semantics::IsNzBlocked(*src_type);
    const auto expected = nz_plane(nz_shape, known_blocked);
    // The ND backing plane disambiguates a physical result from a logical
    // rank-five shape when only the blocked interpretation matches.
    const bool legacy_alias = !known_blocked && nz_plane(nz_shape, true) == nd_plane;
    result_nz_blocked = !nz_source && expected != nd_plane && legacy_alias;
    CHECK(expected == nd_plane || legacy_alias)
        << "tensor.view: NZ<->ND backing alias requires 2D ND shape [B * (C / c0), R * c0], got ["
        << nd_plane.first << ", " << nd_plane.second << "]";
  }

  TensorView new_view;
  if (!has_shape && src_type->tensor_view_.has_value() && !src_type->tensor_view_->stride.empty()) {
    std::vector<ExprPtr> new_stride = src_type->tensor_view_->stride;
    if (src_layout != new_layout) {
      std::iter_swap(new_stride.end() - 2, new_stride.end() - 1);
    }
    new_view = TensorView(std::move(new_stride), new_layout);
  } else if (new_layout == TensorLayout::NZ) {
    // The physical descriptor is supplied by the blocker or a recorded
    // result type. A rank-five shape alone may still be logical.
    new_view = TensorView(std::vector<ExprPtr>{}, TensorLayout::NZ);
    new_view.nz_blocked = result_nz_blocked;
  } else {
    new_view = tensor_view_semantics::CanonicalizeView(new_shape, new_layout);
  }

  if (src_type->tensor_view_.has_value()) {
    const auto& src_view = src_type->tensor_view_.value();
    if (src_layout == TensorLayout::NZ && new_layout == TensorLayout::NZ) {
      new_view.c0 = src_view.c0;
      new_view.nz_blocked = src_view.nz_blocked;
    }
    if (has_shape && !has_explicit_valid_shape && !src_view.valid_shape.empty()) {
      bool is_fully_valid =
          src_view.valid_shape.size() == src_type->shape_.size() &&
          std::equal(src_view.valid_shape.begin(), src_view.valid_shape.end(), src_type->shape_.begin(),
                     [](const ExprPtr& valid_dim, const ExprPtr& shape_dim) {
                       return structural_equal(valid_dim, shape_dim);
                     });
      CHECK(is_fully_valid)
          << "tensor.view: shape reinterpret does not support a source with a partial valid_shape";
    }
    // valid_shape is inherited only when logical dimensions are unchanged.
    // Shape reinterpretation requires an explicit output valid_shape because
    // the old coordinates cannot be carried forward implicitly.
    if (!has_shape && !src_view.valid_shape.empty()) {
      std::vector<ExprPtr> new_valid_shape = src_view.valid_shape;
      if (src_layout != new_layout && new_valid_shape.size() >= 2) {
        std::iter_swap(new_valid_shape.end() - 2, new_valid_shape.end() - 1);
      }
      new_view.valid_shape = std::move(new_valid_shape);
    }
    // An explicit valid_shape identifies the intended shape mapping, so the
    // source padding metadata remains meaningful for that view as well.
    if (!has_shape || has_explicit_valid_shape) {
      new_view.pad = src_view.pad;
    }
  }

  if (has_explicit_valid_shape) {
    auto valid_shape_tuple = As<MakeTuple>(args[2]);
    CHECK(valid_shape_tuple) << "tensor.view valid_shape (3rd argument) must be a MakeTuple";
    const auto& valid_shape = valid_shape_tuple->elements_;
    CHECK(valid_shape.empty() || valid_shape.size() == new_shape.size())
        << "tensor.view: valid_shape rank (" << valid_shape.size() << ") must match target shape rank ("
        << new_shape.size() << ")";
    for (size_t i = 0; i < valid_shape.size(); ++i) {
      auto scalar_type = As<ScalarType>(valid_shape[i]->GetType());
      CHECK(scalar_type && scalar_type->dtype_.IsInt())
          << "tensor.view valid_shape dimension " << i << " must have integer dtype";
      auto valid_dim = As<ConstInt>(valid_shape[i]);
      auto shape_dim = As<ConstInt>(new_shape[i]);
      if (valid_dim) {
        CHECK(valid_dim->value_ > 0) << "tensor.view valid_shape dimension " << i << " must be positive, got "
                                     << valid_dim->value_;
      }
      if (valid_dim && shape_dim) {
        CHECK(valid_dim->value_ <= shape_dim->value_)
            << "tensor.view valid_shape dimension " << i << " (" << valid_dim->value_
            << ") exceeds target shape dimension " << shape_dim->value_;
      }
    }
    const bool source_has_valid_shape =
        src_type->tensor_view_.has_value() && !src_type->tensor_view_->valid_shape.empty();
    if (!valid_shape.empty()) {
      CHECK(source_has_valid_shape)
          << "tensor.view: an explicit target valid_shape requires a source valid_shape";
      CHECK(src_layout == TensorLayout::ND && new_layout == TensorLayout::ND)
          << "tensor.view: explicit valid_shape shape reinterpretation only supports ND layout";
      CHECK(IsNdLeadingCollapseTo2D(src_type->shape_, src_type->tensor_view_->valid_shape, new_shape,
                                    valid_shape))
          << "tensor.view: explicit valid_shape must describe an ND leading-dimension collapse or "
             "contiguous-prefix linear collapse to 2D";
    } else if (source_has_valid_shape) {
      CHECK(false) << "tensor.view: a partial source valid_shape requires a non-empty target valid_shape";
    }
    new_view.valid_shape = valid_shape;
  }

  if (auto dt = As<DistributedTensorType>(args[0]->GetType())) {
    return std::make_shared<DistributedTensorType>(new_shape, src_type->dtype_, src_type->memref_,
                                                   std::make_optional(std::move(new_view)),
                                                   dt->window_buffer_);
  }
  return std::make_shared<TensorType>(new_shape, src_type->dtype_, src_type->memref_,
                                      std::make_optional(std::move(new_view)));
}

// Reshape is a zero-copy view.  Marking that relationship also lets
// ConvertTensorToTileOps propagate a consumer's memory-space requirement back
// through reshape to a load-like producer such as tensor.slice.
REGISTER_OP("tensor.reshape")
    .set_op_category("TensorOp")
    .set_description("Reshape tensor to new shape")
    .add_argument("input", "Input tensor (TensorType)")
    .add_argument("shape", "New shape dimensions (TupleType of ScalarType(INT64))")
    .add_argument("valid_shape",
                  "Optional logical valid shape (MakeTuple, same rank as `shape`) carried onto the "
                  "result TensorView; present only in the 3-arg form")
    .set_output_memory_inherit_input()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTensorReshapeType(args, kwargs);
    });

REGISTER_OP("tensor.reinterpret_view")
    .set_op_category("TensorOp")
    .set_description(
        "Zero-copy reinterpretation of a packed tensor with a different dtype and equal byte size")
    .add_argument("data", "Input tensor (packed canonical TensorType)")
    .add_argument("shape", "Optional target shape; omitted to scale the physically contiguous dimension")
    .set_attr<DataType>("dtype")
    .set_output_memory_inherit_input()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTensorReinterpretViewType(args, kwargs);
    });

REGISTER_OP("tensor.transpose")
    .set_op_category("TensorOp")
    .set_description("Transpose tensor by swapping two axes")
    .add_argument("input", "Input tensor (TensorType)")
    .add_argument("axis1", "First axis to swap (ConstInt)")
    .add_argument("axis2", "Second axis to swap (ConstInt)")
    .add_argument("valid_shape",
                  "Optional logical valid shape (MakeTuple, same rank as input) given in the "
                  "OUTPUT/transposed coordinate order and carried onto the result TensorView; "
                  "present only in the 4-arg form")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTensorTransposeType(args, kwargs);
    });

REGISTER_OP("tensor.view")
    .set_op_category("TensorOp")
    .set_description("Describe a shape/layout reinterpretation or sampled window over the same storage")
    .add_argument("input", "Input tensor (TensorType or DistributedTensorType, packed canonical or bare)")
    .add_argument("shape", "Optional target shape dimensions (TupleType of integer scalars)")
    .add_argument("valid_shape_or_offsets", "Target valid shape for reinterpretation or origin of a window")
    .add_argument("steps", "Optional per-axis parent coordinate steps for a window")
    .add_argument("window_valid_shape", "Optional valid extents for a window")
    .set_attr<TensorLayout>("layout")
    .set_output_memory_inherit_input()
    .no_execution_memory_access()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTensorViewType(args, kwargs);
    });
TypePtr DeduceTensorConcatType(const std::vector<ExprPtr>& args,
                               const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 2) << "tensor.concat requires 2 arguments (src0, src1), got " << args.size();

  auto t0 = As<TensorType>(args[0]->GetType());
  auto t1 = As<TensorType>(args[1]->GetType());
  CHECK(t0) << "tensor.concat: src0 must be TensorType, got " << args[0]->GetType()->TypeName();
  CHECK(t1) << "tensor.concat: src1 must be TensorType, got " << args[1]->GetType()->TypeName();
  CHECK(t0->dtype_ == t1->dtype_) << "tensor.concat: src0 and src1 must have same dtype, got "
                                  << t0->dtype_.ToString() << " and " << t1->dtype_.ToString();
  CHECK(t0->shape_.size() == 2 && t1->shape_.size() == 2) << "tensor.concat requires 2D tensors";

  auto r0 = As<ConstInt>(t0->shape_[0]);
  auto r1 = As<ConstInt>(t1->shape_[0]);
  if (r0 && r1) {
    CHECK(r0->value_ == r1->value_) << "tensor.concat: row count must match, got " << r0->value_ << " vs "
                                    << r1->value_;
  }

  std::vector<ExprPtr> out_shape = {t0->shape_[0]};
  auto c0 = As<ConstInt>(t0->shape_[1]);
  auto c1 = As<ConstInt>(t1->shape_[1]);
  if (c0 && c1) {
    out_shape.push_back(std::make_shared<ConstInt>(c0->value_ + c1->value_, c0->dtype(), args[0]->span_));
  } else {
    out_shape.push_back(std::make_shared<Add>(t0->shape_[1], t1->shape_[1], DataType::INDEX, args[0]->span_));
  }

  return std::make_shared<TensorType>(out_shape, t0->dtype_);
}

REGISTER_OP("tensor.concat")
    .set_op_category("TensorOp")
    .set_description("Concatenate two tensors along column dimension")
    .add_argument("src0", "First source tensor (TensorType)")
    .add_argument("src1", "Second source tensor (TensorType)")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTensorConcatType(args, kwargs);
    });

TypePtr DeduceTensorSetValidShapeType(const std::vector<ExprPtr>& args,
                                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 3)
      << "tensor.set_validshape requires exactly 3 arguments (tensor, valid_rows, valid_cols), but got "
      << args.size();

  auto tensor_type = As<TensorType>(args[0]->GetType());
  CHECK(tensor_type) << "tensor.set_validshape requires first argument to be a TensorType, but got "
                     << args[0]->GetType()->TypeName();
  CHECK(tensor_type->shape_.size() == 2)
      << "tensor.set_validshape requires a 2D tensor, but got rank " << tensor_type->shape_.size();

  auto check_scalar_index = [](const ExprPtr& arg, const char* name) {
    auto st = As<ScalarType>(arg->GetType());
    CHECK(st) << "tensor.set_validshape " << name << " must be ScalarType, but got "
              << arg->GetType()->TypeName();
    CHECK(st->dtype_.IsIndexLike()) << "tensor.set_validshape " << name
                                    << " must have dtype INT64, UINT64, or INDEX, but got "
                                    << st->dtype_.ToString();
  };
  check_scalar_index(args[1], "valid_rows");
  check_scalar_index(args[2], "valid_cols");

  auto check_const_bound = [&](const char* name, const ExprPtr& valid, const ExprPtr& bound) {
    if (auto c = As<ConstInt>(valid)) {
      CHECK(c->value_ >= 0) << "tensor.set_validshape " << name << " must be >= 0, got " << c->value_;
      if (auto b = As<ConstInt>(bound)) {
        CHECK(c->value_ <= b->value_) << "tensor.set_validshape " << name << " (" << c->value_
                                      << ") exceeds tensor bound " << b->value_;
      }
    }
  };
  check_const_bound("valid_rows", args[1], tensor_type->shape_[0]);
  check_const_bound("valid_cols", args[2], tensor_type->shape_[1]);

  TensorView tensor_view;
  if (tensor_type->tensor_view_.has_value()) {
    tensor_view = *tensor_type->tensor_view_;
  }
  tensor_view.valid_shape = {args[1], args[2]};

  return std::make_shared<TensorType>(tensor_type->shape_, tensor_type->dtype_, tensor_type->memref_,
                                      std::make_optional(std::move(tensor_view)));
}

// Public: reachable from the DSL as `pl.set_validshape` / `pl.tensor.set_validshape`.
// The result aliases the input's storage, so it inherits the input's memory
// space — the same relation `tile.set_validshape` already declares. Without it,
// ConvertTensorToTileOps cannot propagate a consumer's memory-space requirement
// back through set_validshape to the load-like producer, so a matmul operand
// wrapped in set_validshape is materialised in Vec and bridged to Mat with a
// tile.move. That move is a vector->cube boundary, which flips an otherwise
// pure-CUBE InCore scope to MIXED and makes ExpandMixedKernel split it into an
// AIC/AIV pair (issue #2227).
REGISTER_OP("tensor.set_validshape")
    .set_op_category("TensorOp")
    .set_description("Update valid-shape metadata of a tensor without data movement")
    .add_argument("tensor", "Input tensor (TensorType, 2D)")
    .add_argument("valid_rows", "Number of valid rows (ScalarType INDEX/INT64/UINT64)")
    .add_argument("valid_cols", "Number of valid columns (ScalarType INDEX/INT64/UINT64)")
    .set_output_memory_inherit_input()
    // Metadata-only: no data moves, so the result names the same buffer as the
    // input. Orthogonal to the space-inheritance above (see
    // OpRegistryEntry::OutputMemoryInheritsInput).
    //
    // ConvertTensorToTileOps rewrites this op to `tile.set_validshape` before
    // any param-lineage consumer runs, so nothing reads this today. Declared
    // anyway because it is true, and because the alternative failure is silent:
    // a lineage walk that cannot see the aliasing reports the result as a fresh
    // kernel allocation.
    .set_output_reuses_input(0)
    // The in-place slot is metadata, not data: this op rebinds the valid extent
    // and moves nothing, so no dependency edge should order against it. A
    // verdict on record — the gate requires one, and "writes nothing" is the
    // honest answer rather than an omission.
    .no_arg_writes()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTensorSetValidShapeType(args, kwargs);
    });

}  // namespace ir
}  // namespace pypto
