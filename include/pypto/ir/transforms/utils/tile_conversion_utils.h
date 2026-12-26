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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_TILE_CONVERSION_UTILS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_TILE_CONVERSION_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/flat_vec_layout.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::ir::tile_conversion_utils {

/// Build a canonical INDEX multiply for shape and offset collapse. Constant
/// overflow is a compiler error; zero and identity operands are folded.
inline ExprPtr MakeCanonicalIndexMul(const ExprPtr& lhs, const ExprPtr& rhs, const Span& span,
                                     const char* pass_name) {
  auto lhs_const = As<ConstInt>(lhs);
  auto rhs_const = As<ConstInt>(rhs);
  if (lhs_const && rhs_const) {
    int64_t folded = 0;
    INTERNAL_CHECK_SPAN(!__builtin_mul_overflow(lhs_const->value_, rhs_const->value_, &folded), span)
        << pass_name << ": integer overflow while canonicalizing index multiply";
    return std::make_shared<ConstInt>(folded, DataType::INDEX, span);
  }
  if ((lhs_const && lhs_const->value_ == 0) || (rhs_const && rhs_const->value_ == 0)) {
    return std::make_shared<ConstInt>(0, DataType::INDEX, span);
  }
  return tensor_view_semantics::MakeIndexMul(lhs, rhs, span);
}

/// Whether the valid sub-box over the leading "row" dims ``[0, ndim-1)`` of an ND
/// load window flattens to a contiguous row axis in row-major order — the
/// precondition for collapsing an ND ``tile.load`` into a 2D ND2NZ GlobalTensor.
///
/// Scanning the row dims from the outermost in: any number of leading singleton
/// (``valid == 1``) dims, then at most one partial "boundary" dim, after which
/// every dim must span its full tensor extent. (A whole load, a batch sub-range,
/// and batch-1 matrix-row tiling all satisfy this; only a partial dim *under a
/// non-singleton outer dim* — a multi-batch slice that also cuts the matrix-row
/// dim — makes the rows non-contiguous.) Offsets do not affect contiguity (they
/// fold into the partition's row offset), so only valid vs tensor extents matter.
///
/// This is the single source of truth shared by the ``FlattenTileNdTo2D``
/// whole-vs-per-batch routing decision and the ``tile.load`` codegen contiguity
/// guard, so the two stay in lockstep. ``valid`` and ``tensor_dims`` must be the
/// same length (the load window rank); a mismatch returns true (the caller owns
/// that guard).
inline bool IsRowMajorCollapseContiguous(const std::vector<ExprPtr>& valid,
                                         const std::vector<ExprPtr>& tensor_dims) {
  if (valid.size() != tensor_dims.size()) return true;
  const size_t ndim = valid.size();
  bool past_boundary = false;
  for (size_t i = 0; i + 1 < ndim; ++i) {
    const bool is_full = AreExprsEqual(valid[i], tensor_dims[i]);
    if (past_boundary) {
      if (!is_full) return false;
      continue;
    }
    auto vi = As<ConstInt>(valid[i]);
    if (!(vi && vi->value_ == 1)) past_boundary = true;
  }
  return true;
}

/// Build a MakeTuple of zero INDEX constants for load/store offsets.
inline ExprPtr MakeZeroOffsets(size_t ndim, const Span& span) {
  std::vector<ExprPtr> zeros;
  zeros.reserve(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    zeros.push_back(std::make_shared<ConstInt>(0, DataType::INDEX, span));
  }
  return std::make_shared<MakeTuple>(zeros, span);
}

/// Physical rows for a rank-2 FP32 column occupying whole 32-byte Vec blocks.
inline std::optional<int64_t> Fp32ColumnCapacity(const std::vector<ExprPtr>& shape, DataType dtype) {
  if (dtype != DataType::FP32 || shape.size() != 2 || !IsConstValue(shape[1], 1)) return std::nullopt;
  const auto rows = As<ConstInt>(shape[0]);
  if (!rows || rows->value_ <= 0) return std::nullopt;
  constexpr int64_t kBlockElements = 8;
  CHECK_SPAN(rows->value_ <= std::numeric_limits<int64_t>::max() - (kBlockElements - 1), rows->span_)
      << "FP32 column exceeds the supported tile size";
  return (rows->value_ + kBlockElements - 1) / kBlockElements * kBlockElements;
}

/// Build a MakeTuple from a shape vector.
inline ExprPtr MakeShapeTuple(const std::vector<ExprPtr>& shape, const Span& span) {
  return std::make_shared<MakeTuple>(shape, span);
}

/// Round a static physical axis without changing the logical transfer window.
inline std::vector<ExprPtr> AlignTileAxis(const std::vector<ExprPtr>& shape, int64_t align, size_t axis,
                                          const Span& span) {
  if (align <= 1 || shape.size() != 2 || axis >= shape.size()) return shape;
  auto extent = As<ConstInt>(shape[axis]);
  if (!extent || extent->value_ <= 0) return shape;

  const int64_t remainder = extent->value_ % align;
  if (remainder == 0) return shape;
  auto boxed = shape;
  boxed[axis] = std::make_shared<ConstInt>(extent->value_ + align - remainder, DataType::INDEX, span);
  return boxed;
}

/// Align the physical storage, leaving the caller's logical transfer extent intact.
inline std::vector<ExprPtr> VecLoadStorageShape(const TensorType& src, const std::vector<ExprPtr>& shape,
                                                const Span& span, bool preserve_column_pitch = false) {
  return AlignTileAxis(shape, DnVecLoadRowAlignment(src, shape, preserve_column_pitch), 0, span);
}

/// Request ND only before a layout join or a lowering that builds row coordinates.
/// ResolveBackendOpLayouts lowers this layout-changing move to a physical
/// transpose. Never reinterpret a packed carrier or reshape a column vector.
inline ExprPtr EnsureRowMajorMatrix(const ExprPtr& value, const std::string& name,
                                    std::vector<StmtPtr>& stmts, const Span& span) {
  const auto tile = As<TileType>(value->GetType());
  if (!tile || !IsFlatDnVecMatrix(*tile)) {
    return value;
  }
  auto move = OpRegistry::GetInstance().Create("tile.move", {value},
                                               {{"target_memory", MemorySpace::Vec},
                                                {"blayout", TileLayout::row_major},
                                                {"slayout", TileLayout::none_box}},
                                               span);
  auto result = std::make_shared<Var>(name, move->GetType(), span);
  stmts.push_back(std::make_shared<AssignStmt>(result, move, span));
  return result;
}

/// Both input operands of a 2D pto.ttrans use the source tile's shape and memory space.
inline CallPtr CreateTransposeScratch(const TileType& src, const Span& span) {
  return OpRegistry::GetInstance().Create(
      "tile.create", {MakeShapeTuple(src.shape_, span)},
      {{"dtype", src.dtype_}, {"target_memory", src.GetMemorySpace().value_or(MemorySpace::Vec)}}, span);
}

/// Build a signal-slot offset tuple [rank_expr, 0] for notify/wait ops.
/// The signal matrix is shape [nranks, 1], so two INDEX elements suffice.
inline ExprPtr MakeSignalOffsets(const ExprPtr& rank_expr, const Span& span) {
  std::vector<ExprPtr> elements = {rank_expr, std::make_shared<ConstInt>(0, DataType::INDEX, span)};
  return std::make_shared<MakeTuple>(std::move(elements), span);
}

/// Build a 2D signal-slot offset tuple [row_expr, rank_expr] for 2D signal
/// matrices (e.g. ring allreduce signals of shape [2*(NR-1), NR]).
inline ExprPtr MakeSignalOffsets(const ExprPtr& rank_expr, const ExprPtr& row_expr, const Span& span) {
  std::vector<ExprPtr> elements = {row_expr, rank_expr};
  return std::make_shared<MakeTuple>(std::move(elements), span);
}

/// Standalone conversions can run without a configured target.
inline const backend::Backend* ActiveBackend() {
  if (const auto* ctx = PassContext::Current()) return ctx->TryGetBackend();
  return backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr;
}

/// Query the registered select rule before constructing a Call. Standalone
/// IR passes historically use A5 geometry and no dtype gate without a target;
/// preserve that fallback here, without assigning defaults to other backends.
inline backend::OpScratchPlan PlanSelectScratch(const std::string& op_name,
                                                const backend::OpScratchRequest& request) {
  const auto* target = ActiveBackend();
  if (!target) {
    return {backend::OpScratchStatus::Required, backend::TileScratchSpec{DataType::UINT8, 1, 32}, ""};
  }
  const auto plan = target->PlanOpScratch(op_name, request);
  INTERNAL_CHECK(plan.has_value()) << "Internal error: missing scratch rule for " << op_name;
  return *plan;
}

/// TSEL synthesis is source-independent. Existing tensor conversions need
/// only the geometry, whereas composite select also supplies the source dtype.
inline backend::TileScratchSpec TselScratchSpec() {
  const auto plan = PlanSelectScratch("tile.sel", {});
  INTERNAL_CHECK(plan.status == backend::OpScratchStatus::Required && plan.spec)
      << "Internal error: TSEL scratch geometry must be known";
  return *plan.spec;
}

}  // namespace pypto::ir::tile_conversion_utils

#endif  // PYPTO_IR_TRANSFORMS_UTILS_TILE_CONVERSION_UTILS_H_
