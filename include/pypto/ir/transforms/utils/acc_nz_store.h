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
#ifndef PYPTO_IR_TRANSFORMS_UTILS_ACC_NZ_STORE_H_
#define PYPTO_IR_TRANSFORMS_UTILS_ACC_NZ_STORE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "pypto/backend/ascend/ascend_fixpipe_spec.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/phase.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir {

// FIXPIPE encodes the valid rectangle in mSize/nSize. It reads L0C at the
// physical row pitch, or ceil(validRows/16)*16 for a compact accumulator.
inline void ValidateAccNzStoreShape(const TileType& source, const TileView& view, DataType gm_dtype,
                                    const scalar_offset_facts::ScalarOffsetFacts& facts, const CallPtr& store,
                                    std::optional<int64_t> c0) {
  const auto& span = store->span_;
  CHECK_SPAN(source.shape_.size() == 2 && view.valid_shape.size() == 2, span)
      << "NZ tile.store requires a two-dimensional Acc tile.";
  CHECK_SPAN(view.blayout == TileLayout::col_major && view.slayout == TileLayout::row_major &&
                 view.fractal == tile_view_semantics::kAccFractal,
             span)
      << "NZ tile.store requires the ordinary NZ-boxed Acc layout.";
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const auto physical = As<ConstInt>(source.shape_[axis]);
    CHECK_SPAN(physical && physical->value_ > 0 && physical->value_ % 16 == 0 &&
                   (axis != 0 || physical->value_ <= std::numeric_limits<uint16_t>::max()),
               span)
        << "NZ tile.store requires static positive physical Acc extents in multiples of 16, and rows <= "
        << std::numeric_limits<uint16_t>::max() << ".";
    const auto& extent = view.valid_shape[axis];
    const auto alignment =
        axis == 0 ? 16 : std::max<int64_t>(16, tensor_view_semantics::NzC0Elems(gm_dtype, c0));
    const bool phased = store->GetKwarg<int>("st_phase", 0) != static_cast<int>(STPhase::kUnspecified);
    if (const auto valid = As<ConstInt>(extent)) {
      CHECK_SPAN(valid->value_ >= (phased ? 1 : 0) && valid->value_ <= physical->value_ &&
                     valid->value_ % alignment == 0,
                 span)
          << "NZ tile.store requires a valid Acc rectangle of complete boxes within the physical tile.";
    } else {
      int budget = scalar_offset_facts::kScalarOffsetProofStepBudget;
      CHECK_SPAN(scalar_offset_facts::IsProvableMultipleOf(extent, alignment, facts, &budget) &&
                     scalar_offset_facts::IsProvableNonNegative(extent, facts, &budget) &&
                     scalar_offset_facts::IsProvableAtMost(extent, physical->value_, facts, &budget),
                 span)
          << "NZ tile.store requires provably aligned, bounded valid " << (axis == 0 ? "rows." : "columns.");
      // Only an unphased store may skip an empty window. A phased FIXPIPE
      // must execute a valid transfer to check or release the producer's unit flag.
      if (phased) {
        int positive_budget = scalar_offset_facts::kScalarOffsetProofStepBudget;
        CHECK_SPAN(scalar_offset_facts::IsProvablePositive(extent, facts, &positive_budget), span)
            << "A phased NZ tile.store requires provably positive valid "
            << (axis == 0 ? "rows." : "columns.");
      }
    }
  }
}

// The native destination stride equals the partition height. A single
// column block never uses that stride and can occupy any bounded row window.
inline bool IsValidAccNzRowWindow(const ExprPtr& row_offset, const ExprPtr& rows, int64_t parent_rows,
                                  const ExprPtr& column_blocks,
                                  const scalar_offset_facts::ScalarOffsetFacts& facts) {
  const auto at_most = [&](const ExprPtr& expr, int64_t limit) {
    int budget = scalar_offset_facts::kScalarOffsetProofStepBudget;
    return scalar_offset_facts::IsProvableAtMost(expr, limit, facts, &budget);
  };
  int budget = scalar_offset_facts::kScalarOffsetProofStepBudget;
  if (!scalar_offset_facts::IsProvableNonNegative(row_offset, facts, &budget) ||
      !at_most(MakeAdd(row_offset, rows, rows->span_), parent_rows)) {
    return false;
  }
  const auto fixed_rows = As<ConstInt>(rows);
  return at_most(column_blocks, 1) ||
         (fixed_rows && (fixed_rows->value_ == 0 || fixed_rows->value_ == parent_rows));
}

inline int ValidateAccNzStoreMode(const CallPtr& call, const TileTypePtr& source,
                                  const TensorTypePtr& destination, const backend::Backend* target) {
  const auto* l0 = target ? target->GetExtension<backend::AscendL0Spec>() : nullptr;
  CHECK_SPAN(l0 && l0->acc_to_nz_gm_store_max_cols > 0, call->span_)
      << "NZ Acc tile.store is unsupported on this backend";
  CHECK_SPAN(source->GetMemorySpace() == MemorySpace::Acc, call->span_)
      << "NZ tile.store requires an Acc source for FIXPIPE writeback";
  const auto c0 = destination->tensor_view_ ? destination->tensor_view_->c0 : std::nullopt;
  if (destination->dtype_ == DataType::FP32 &&
      tensor_view_semantics::NzC0Elems(destination->dtype_, c0) == 8) {
    CHECK_SPAN(source->dtype_ == DataType::FP32, call->span_)
        << "FP32 NZ C0=8 requires an FP32 Acc source to enable Channel Split; use c0=16";
  }
  const bool vector = static_cast<bool>(GetFixpipeScaleOperand(call));
  const bool scaled =
      vector || GetFixpipeScalarOperand(call) || GetOptionalDoubleKwarg(call->kwargs_, "pre_quant");
  if (scaled) {
    CHECK_SPAN(!vector || target->GetMemSize(MemorySpace::Scaling) > 0, call->span_)
        << "NZ tile.store with per-column controls requires Scaling memory";
    CHECK_SPAN(
        target->RequireExtension<backend::AscendFixpipeSpec>().SupportsFixpipePreQuant(
            source->dtype_, destination->dtype_, backend::FixpipeDest::kGm, HasPackedFixpipeControl(call)),
        call->span_)
        << "NZ tile.store has no scaled FIXPIPE conversion from " << source->dtype_.ToString() << " to "
        << destination->dtype_.ToString() << " on this backend";
  } else {
    CHECK_SPAN(backend::SupportsAscendAccToGmDtype(destination->dtype_) &&
                   CubeWritebackSupportsDataType(source->dtype_, destination->dtype_),
               call->span_)
        << "NZ tile.store has no unscaled FIXPIPE conversion from " << source->dtype_.ToString() << " to "
        << destination->dtype_.ToString();
  }
  return l0->acc_to_nz_gm_store_max_cols;
}

}  // namespace pypto::ir

#endif  // PYPTO_IR_TRANSFORMS_UTILS_ACC_NZ_STORE_H_
