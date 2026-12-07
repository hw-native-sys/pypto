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
#ifndef PYPTO_IR_TRANSFORMS_UTILS_VEC_NZ_STORE_H_
#define PYPTO_IR_TRANSFORMS_UTILS_VEC_NZ_STORE_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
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

// The NZ DMA reads and writes whole C0 lines. Source and destination may
// reinterpret equal-width elements, while their complete-box coordinates agree.
inline void ValidateDmaNzStore(const CallPtr& call, const TileTypePtr& source,
                               const TensorTypePtr& destination, const backend::Backend* target,
                               const scalar_offset_facts::ScalarOffsetFacts& facts = {}) {
  const auto* spec = target ? target->GetExtension<backend::AscendTargetSpec>() : nullptr;
  CHECK_SPAN(spec && spec->memory.SupportsNzDmaDataType(source->dtype_) &&
                 spec->memory.SupportsNzDmaDataType(destination->dtype_) &&
                 source->dtype_.GetBit() == destination->dtype_.GetBit(),
             call->span_)
      << "NZ DMA tile.store requires supported source and destination types of equal bitwidth, got "
      << source->dtype_.ToString() << " and " << destination->dtype_.ToString();
  CHECK_SPAN(!destination->tensor_view_->c0 || *destination->tensor_view_->c0 == 8, call->span_)
      << "FP32 NZ C0=16 requires FIXPIPE Acc writeback; standard DMA NZ tiles use 32-byte C0 lines";
  const auto view = tile_view_semantics::GetEffectiveTileView(*source);
  CHECK_SPAN(source->shape_.size() == 2 && view.valid_shape.size() == 2 &&
                 view.blayout == TileLayout::col_major && view.slayout == TileLayout::row_major &&
                 view.fractal == 512 &&
                 (source->GetMemorySpace() == MemorySpace::Vec || view.compact == CompactMode::null),
             call->span_)
      << "NZ DMA tile.store requires a standard 512-byte NZ tile";
  for (size_t axis = 0; axis < 2; ++axis) {
    const auto physical = As<ConstInt>(source->shape_[axis]);
    const auto valid = As<ConstInt>(view.valid_shape[axis]);
    const int64_t alignment =
        axis == 0 ? tensor_view_semantics::kNzFractalRow : tensor_view_semantics::NzC0Elems(source->dtype_);
    CHECK_SPAN(physical && physical->value_ > 0 && physical->value_ % alignment == 0, call->span_)
        << "NZ DMA tile.store requires a static allocation of complete NZ boxes";
    if (valid) {
      CHECK_SPAN(valid->value_ >= 0 && valid->value_ <= physical->value_ && valid->value_ % alignment == 0,
                 call->span_)
          << "NZ DMA tile.store requires complete NZ boxes within the source tile";
    } else {
      int budget = scalar_offset_facts::kScalarOffsetProofStepBudget;
      const auto& extent = view.valid_shape[axis];
      CHECK_SPAN(source->GetMemorySpace() == MemorySpace::Vec &&
                     scalar_offset_facts::IsProvableMultipleOf(extent, alignment, facts, &budget) &&
                     scalar_offset_facts::IsProvableNonNegative(extent, facts, &budget) &&
                     scalar_offset_facts::IsProvableAtMost(extent, physical->value_, facts, &budget),
                 call->span_)
          << "NZ DMA tile.store requires dynamic Vec extents provably within "
             "the physical source and aligned to complete NZ boxes";
    }
  }
  CHECK_SPAN(call->GetKwarg<int>("atomic", 0) != static_cast<int>(AtomicType::kAdd) ||
                 IsAtomicAddDtype(destination->dtype_),
             call->span_)
      << "NZ DMA tile.store cannot atomically add into " << destination->dtype_.ToString();
  CHECK_SPAN(!GetFixpipeScalarOperand(call) && !GetFixpipeScaleOperand(call) &&
                 !GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") &&
                 !call->GetKwarg<bool>("pre_relu", false) &&
                 call->GetKwarg<int>("st_phase", static_cast<int>(STPhase::kUnspecified)) ==
                     static_cast<int>(STPhase::kUnspecified),
             call->span_)
      << "NZ DMA tile.store does not support FIXPIPE epilogues or st_phase";
}

}  // namespace pypto::ir
#endif  // PYPTO_IR_TRANSFORMS_UTILS_VEC_NZ_STORE_H_
