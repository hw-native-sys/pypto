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
 * @file pto_ops_memory.cpp
 * @brief PTO codegen registration for memory / tensor / array / SPMD ops.
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_capabilities.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/layout_contract.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/codegen/codegen_base.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/phase.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/acc_nz_store.h"
#include "pypto/ir/transforms/utils/flat_vec_layout.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/vec_nz_store.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/backend/ascend/pto_ops_internal.h"

namespace pypto {
namespace backend {

using ir::As;
using ir::AsTensorTypeLike;
using ir::AsVarLike;
using ir::CallPtr;
using ir::ExprPtr;
using ir::ScalarType;
using ir::TensorType;
using ir::Var;
using pto_ops_detail::GetPtoL2Hint;

using pto_ops_detail::AsPto;
using pto_ops_detail::BeginNonEmptyRegion;
using pto_ops_detail::CheckArity;
using pto_ops_detail::EmitFlatOffsetSSAFromValues;
using pto_ops_detail::EmitIndexOperand;
using pto_ops_detail::EmitPartitionViewPTO;
using pto_ops_detail::EndNonEmptyRegion;
using pto_ops_detail::GetDimStrings;
using pto_ops_detail::GetIndexOffsetCodes;
using pto_ops_detail::GetSizeCodes;
using pto_ops_detail::MakePartitionTensorViewType;

// Helper function for StoreFP
static std::string MakeStoreFPCodegenPTO(const std::string& pto_op_name, const CallPtr& op,
                                         codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  CheckArity(op, pto_op_name, 3);
  std::string src = codegen.GetExprAsCode(op->args_[0]);
  std::string fp = codegen.GetExprAsCode(op->args_[1]);
  std::string mem = codegen.GetExprAsCode(op->args_[2]);
  codegen.Emit(pto_op_name + " ins(" + src + ", " + fp + ") outs(" + mem + ")");
  return "";
}

// Select native PTO enum spellings from the semantic frontend policy after
// choosing the target. PTOAS owns encodings, target/path checks and ISA emission.
std::optional<std::string> pto_ops_detail::GetPtoL2Hint(const CallPtr& op, const Backend& backend,
                                                        bool store) {
  const auto policy = static_cast<ir::CachePolicy>(op->GetKwarg<int>("cache", 0));
  const auto support = CheckAscendCachePolicySupport(backend, policy, store);
  CHECK_SPAN(support.status == OpSupportStatus::Supported, op->span_) << support.reason;
  if (policy == ir::CachePolicy::kDefault ||
      !backend.RequireExtension<AscendTargetSpec>().supports_extended_cache_policy) {
    return std::nullopt;
  }
  // PTOAS owns the direction-specific encodings and checks the target/path.
  // Symbolic attributes keep an explicit NormalFirstVictim distinct from omission.
  switch (policy) {
    case ir::CachePolicy::kNormalFirstVictim:
      return "normal_first_victim";
    case ir::CachePolicy::kNormalLastVictim:
      return "normal_last_victim";
    case ir::CachePolicy::kNormalPersistent:
      return "normal_persistent";
    case ir::CachePolicy::kBypass:
      // Preserve existing A5 BYPASS reads without using the A2/A3 offset path.
    case ir::CachePolicy::kNotAllocKeep:
      return "not_alloc_keep";
    case ir::CachePolicy::kNotAllocClean:
      return "not_alloc_clean";
    case ir::CachePolicy::kNotAllocDrop:
      return "not_alloc_drop";
    case ir::CachePolicy::kDefault:
    case ir::CachePolicy::kDCacheBypass:
      break;
  }
  INTERNAL_UNREACHABLE_SPAN(op->span_) << "Internal error: invalid cache policy";
}

// Once empty transfers have been guarded, a [1,1] tile has one live address in
// either layout. The same holds for a static [1,1] load into a padded vector.
// Only the transfer uses this alias. Consumers such as fillpad keep the original view.
static void UseSingletonTransferView(const ir::TileTypePtr& tile, const ir::TensorTypePtr& tensor,
                                     const std::string& tensor_view, codegen::PTOCodegen& codegen,
                                     std::string& value, std::string& type,
                                     const std::vector<ExprPtr>& load_valid_shape = {}) {
  const auto singleton = [](const std::vector<ExprPtr>& shape) {
    return shape.size() == 2 && ir::IsConstValue(shape[0], 1) && ir::IsConstValue(shape[1], 1);
  };
  if (!tile || tile->shape_.size() != 2 || tile->GetMemorySpace() != ir::MemorySpace::Vec ||
      (!singleton(tile->shape_) && !singleton(load_valid_shape))) {
    return;
  }
  const auto gm_layout = codegen.GetTensorViewLayout(tensor_view, *tensor);
  if ((gm_layout != ir::TensorLayout::ND && gm_layout != ir::TensorLayout::DN) ||
      tensor->dtype_.IsPackedFp4()) {
    return;
  }
  const bool column = gm_layout == ir::TensorLayout::DN;
  const auto layout = column ? ir::TileLayout::col_major : ir::TileLayout::row_major;
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
  if (view.blayout == layout) return;

  // DenseVectorPitch describes extra backing storage. A packed vector already
  // has its full extent in the shape, and treshape must preserve that capacity.
  auto pitch = ir::tile_view_semantics::DenseVectorPitch(*tile);
  if (!pitch) {
    if (!view.stride.empty() || view.start_offset || view.slayout != ir::TileLayout::none_box ||
        view.compact != ir::CompactMode::null) {
      return;
    }
    const size_t axis = view.blayout == ir::TileLayout::col_major ? 0 : 1;
    const auto length = As<ir::ConstInt>(tile->shape_[axis]);
    if (!length || length->value_ <= 1 || !ir::IsConstValue(tile->shape_[1 - axis], 1)) return;
    pitch = length->value_;
  }
  const auto transfer_type = codegen::FormatTileBufTypeString(
      "vec", codegen.GetTypeString(tile->dtype_), column ? *pitch : 1, column ? 1 : *pitch, layout,
      view.slayout, view.fractal, view.pad, view.compact, 1, 1);
  const auto alias = codegen.NewNamedTemp("singleton_transfer");
  codegen.RegisterTileViewName(alias, value);
  codegen.Emit(alias + " = pto.treshape " + value + " : " + type + " -> " + transfer_type);
  value = alias;
  type = transfer_type;
}

// tile.load: emit pto.subview + pto.tload
static std::string MakeTileLoadCodegenPTO(AscendPtoTarget pto_target, const CallPtr& op,
                                          codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  auto tensor = AsVarLike(op->args_[0]);
  INTERNAL_CHECK_SPAN(tensor, op->span_) << "tile.load first argument must be a Var or IterArg";

  auto offsets_tuple = As<ir::MakeTuple>(op->args_[1]);
  INTERNAL_CHECK_SPAN(offsets_tuple, op->span_) << "tile.load second argument must be a tuple (offsets)";

  INTERNAL_CHECK_SPAN(op->args_.size() >= 3, op->span_)
      << "tile.load expects at least 3 arguments (tensor, offsets, shapes), but got " << op->args_.size();

  auto shapes_tuple = As<ir::MakeTuple>(op->args_[2]);
  INTERNAL_CHECK_SPAN(shapes_tuple, op->span_) << "tile.load third argument must be a tuple (shapes)";

  // valid_shape is optional: when omitted (callers built before the 4-arg
  // signature was introduced, or hand-written IR), fall back to shapes so the
  // partition_view covers the entire physical region — equivalent to the DSL
  // behavior `pl.load(..., valid_shape=None)`.
  auto valid_shape_tuple = shapes_tuple;
  if (op->args_.size() >= 4) {
    valid_shape_tuple = As<ir::MakeTuple>(op->args_[3]);
    INTERNAL_CHECK_SPAN(valid_shape_tuple, op->span_)
        << "tile.load fourth argument must be a tuple (valid_shape)";
  }

  auto tensor_type = AsTensorTypeLike(tensor->GetType());
  INTERNAL_CHECK_SPAN(tensor_type, op->span_) << "tile.load tensor argument must have TensorType";

  INTERNAL_CHECK_SPAN(!shapes_tuple->elements_.empty(), op->span_)
      << "tile.load shapes tuple must have at least one element";

  // Tensor lowering pads its own allocations. Preserve explicit tile shapes
  // and diagnose an illegal pitch before passing the module to PTOAS.
  const auto tile = codegen.GetCurrentResultTileType();
  if (tile && ir::IsFlatVecMatrix(*tile)) {
    const auto align = ir::DnVecLoadRowAlignment(*tensor_type, tile->shape_);
    const auto rows = As<ir::ConstInt>(tile->shape_[0]);
    CHECK_SPAN(!rows || rows->value_ % align == 0, op->span_)
        << "DN Vec tile.load requires a 32-byte aligned column. Use a physical row count divisible by "
        << align << " and specify the logical extent with valid_shape";
  }

  std::string dtype_str = codegen.GetTypeString(tensor_type->dtype_);
  std::string tile_buf = codegen.GetCurrentResultTarget();
  INTERNAL_CHECK_SPAN(!tile_buf.empty(), op->span_) << "tile.load requires assignment target (tile_buf)";

  std::string tile_buf_type = codegen.GetCurrentResultTileBufTypeString();

  // PTOAS v0.74 owns MX packing. Both the source view and load window are
  // logical rank-2; retaining the MX tag selects the physical scale layout.
  std::string pto_layout;
  if (tensor_type->tensor_view_.has_value()) {
    if (tensor_type->tensor_view_->layout == ir::TensorLayout::MX_A_ZZ) {
      pto_layout = "mx_a_zz";
    } else if (tensor_type->tensor_view_->layout == ir::TensorLayout::MX_B_NN) {
      pto_layout = "mx_b_nn";
    } else if (tensor_type->tensor_view_->layout == ir::TensorLayout::MX_B_DN) {
      pto_layout = "mx_b_dn";
    } else if (tensor_type->tensor_view_->layout == ir::TensorLayout::MX_A_ND) {
      pto_layout = "mx_a_nd";
    }
    if (!pto_layout.empty()) {
      INTERNAL_CHECK_SPAN(
          ir::tensor_view_semantics::IsLogicalMxShape(tensor_type->shape_, tensor_type->tensor_view_->layout),
          op->span_)
          << "Internal error: MX tile.load reached codegen without a canonical logical rank-2 shape — "
          << "use LegalizeMxScaleTensorViews for PTOAS v0.74";
    }
  }

  // RFC #1300 P7: the IR's offsets / shapes / valid_shape are already in
  // canonical coordinates (matching the source TensorType's shape). There is
  // no implicit dn_swap here — earlier passes ensure all coordinate systems
  // match before codegen. For MX, LegalizeMxScaleTensorViews sets args[3] to the
  // fractal-aligned logical shapes window when logical valid_shape was
  // narrowed, so partition sizes stay SFractal-safe. MX_A_ND keeps its
  // compact row extent: TLOAD converts only those valid rows into ZZ.
  std::vector<std::string> partition_dims = GetDimStrings(valid_shape_tuple->elements_);
  std::vector<std::string> offset_codes = GetIndexOffsetCodes(offsets_tuple->elements_, codegen);
  std::vector<std::string> size_codes = GetSizeCodes(valid_shape_tuple->elements_, codegen);
  std::string tensor_view = codegen.GetOrCreateTensorView(tensor);
  std::string tensor_view_type = codegen.GetTensorViewTypeString(tensor_type.get(), tensor_view);
  const auto rows =
      shapes_tuple->elements_.size() == 2 ? As<ir::ConstInt>(shapes_tuple->elements_[0]) : nullptr;
  if (pto_layout == "mx_a_nd" && tensor_type->tensor_view_.has_value() && rows && rows->value_ == 1) {
    // A5's one-row Mat scale load expects a dense ND vector descriptor.
    // The ordinary MX_A_ND descriptor groups its last axis into pairs, which
    // the ISA uses only for the multi-row GM-to-ZZ path. The GM bytes are
    // already row-major, so keep the source origin, extents and row stride.
    const auto& source_view = *tensor_type->tensor_view_;
    auto shape = GetSizeCodes(tensor_type->shape_, codegen);
    auto strides =
        GetSizeCodes(source_view.stride.empty() ? ir::tensor_view_semantics::BuildLogicalStridesFromLayout(
                                                      tensor_type->shape_, source_view.layout)
                                                : source_view.stride,
                     codegen);
    tensor_view = codegen.NewNamedTemp(tensor->name_hint_ + "_scale_vector");
    codegen.Emit(tensor_view + " = pto.make_tensor_view " + codegen.GetTensorBasePtr(tensor) + ", shape = [" +
                 shape[0] + ", " + shape[1] + "], strides = [" + strides[0] + ", " + strides[1] +
                 "] {layout = #pto.layout<nd>} : " + tensor_view_type);
    pto_layout = "nd";
  }

  const auto attributes = pto_ops_detail::GetLoadAttributes(op, pto_layout, codegen);
  if (ir::tile_view_semantics::HasZeroValidExtent(valid_shape_tuple->elements_)) return "";
  const bool guarded = BeginNonEmptyRegion(op, valid_shape_tuple->elements_, codegen, size_codes);
  std::string partition_type = MakePartitionTensorViewType(partition_dims, dtype_str);
  std::string partition_view = EmitPartitionViewPTO(tensor->name_hint_, tensor_view, tensor_view_type,
                                                    partition_type, offset_codes, size_codes, codegen);

  UseSingletonTransferView(tile, tensor_type, tensor_view, codegen, tile_buf, tile_buf_type,
                           valid_shape_tuple->elements_);
  std::ostringstream tload_line;
  tload_line << "pto.tload ins(" << partition_view << " : " << partition_type << ") outs(";
  tload_line << tile_buf << " : " << tile_buf_type << ")" << attributes;
  codegen.Emit(tload_line.str());
  EndNonEmptyRegion(guarded, codegen);

  // No follow-up `pto.set_validshape` is emitted: every `pto.alloc_tile`
  // already carries the desired `valid_row` / `valid_col` operands, and the
  // partition_view above already reflects the same valid region.

  return "";
}

std::string pto_ops_detail::GetLoadAttributes(const CallPtr& op, const std::string& pto_layout,
                                              codegen::PTOCodegen& codegen) {
  // The declared GM cache-access policy (pypto #2680). PTOAS >= v0.64 carries a
  // streaming read as a `cache_policy` attribute on `pto.tload` plus an optional
  // byte `offset` it adds to that one load's source address. On a2a3 the offset
  // is the driver-owned distance to the page's uncached alias, threaded in as a
  // synthetic kernel parameter (see PTOCodegen::GetL2CacheOffsetArgSSA); the
  // attribute alone declares the policy but moves no address. Both are attached
  // below, alongside the MX layout attribute when it applies.
  const auto policy = static_cast<ir::CachePolicy>(op->GetKwarg<int>("cache", 0));
  const auto l2_hint = GetPtoL2Hint(op, codegen.GetBackend(), false);

  std::ostringstream tload_line;
  std::vector<std::string> attrs;
  if (l2_hint) {
    attrs.emplace_back("l2_hint = #pto.load_l2_hint<" + *l2_hint + ">");
  }
  if (!pto_layout.empty()) {
    attrs.push_back("layout = #pto.layout<" + pto_layout + ">");
  }
  if (policy == ir::CachePolicy::kBypass && !l2_hint) {
    attrs.emplace_back("cache_policy = #pto.load_cache_policy<l2_bypass>");
  }

  // Default-valued attributes are omitted so an undeclared load keeps its
  // byte-identical PTO form. PTOAS expects all present attributes in one dict
  // (same contract as tile.store below).
  if (!attrs.empty()) {
    tload_line << " {";
    for (size_t i = 0; i < attrs.size(); ++i) {
      if (i != 0) tload_line << ", ";
      tload_line << attrs[i];
    }
    tload_line << "}";
  }

  // A2/A3 BYPASS uses an explicit byte offset after the attribute dict. PTOAS
  // adds it to the source address of this l2_bypass load. A5 uses the ISA hint
  // above and does not enter this address-offset path.
  if (policy == ir::CachePolicy::kBypass && !l2_hint) {
    const std::string l2_cache_offset = codegen.GetL2CacheOffsetArgSSA();
    if (!l2_cache_offset.empty()) {
      tload_line << " offset = " << l2_cache_offset << " : i64";
    }
  }
  return tload_line.str();
}

// The 910 L1 DMA encodes the burst length and both gaps in 32-byte blocks.
// A single row/column can cross ND/DN only if its GM addresses are actually
// consecutive: TStoreMat selects traversal using the *source* layout.
static void ValidateFlatMatStore(const CallPtr& op, const ir::TileTypePtr& tile,
                                 const ir::TensorTypePtr& tensor, const ir::MakeTuplePtr& offsets,
                                 const ir::TileView& view, const ir::MakeTuplePtr& sizes) {
  const auto layout = ir::tensor_view_semantics::GetTensorLayout(*tensor);
  CHECK_SPAN(layout == ir::TensorLayout::ND || layout == ir::TensorLayout::DN, op->span_)
      << "Mat tile.store requires an ND, DN or NZ GM destination";
  const bool nd = view.blayout == ir::TileLayout::row_major;
  CHECK_SPAN(tile->shape_.size() == 2 && view.slayout == ir::TileLayout::none_box &&
                 (nd || view.blayout == ir::TileLayout::col_major),
             op->span_)
      << "Mat tile.store to ND or DN requires a flat row-major or column-major source; "
         "store boxed L1 data to an NZ tensor";
  const size_t rank = tensor->shape_.size();
  CHECK_SPAN(rank >= 2 && rank <= 5 && offsets->elements_.size() == rank, op->span_)
      << "Mat tile.store requires a rank-2 through rank-5 GM partition and matching offsets";
  const auto& partition = sizes ? sizes->elements_ : view.valid_shape;
  CHECK_SPAN(partition.size() == rank, op->span_) << "Mat tile.store requires a complete GM partition shape";
  const size_t tile_inner = nd ? 1 : 0;
  const size_t tile_outer = 1 - tile_inner;
  const size_t inner = rank - 2 + tile_inner;
  const size_t outer = rank - 2 + tile_outer;
  const auto& line = view.valid_shape[tile_inner];
  const auto& bursts = partition[outer];
  const auto physical_line = As<ir::ConstInt>(tile->shape_[tile_inner]);
  const auto physical_outer = As<ir::ConstInt>(tile->shape_[tile_outer]);
  INTERNAL_CHECK_SPAN(physical_line && physical_outer, op->span_) << "Mat physical shape must be static";
  ir::arith::Analyzer analyzer;
  auto flattened = bursts;
  for (size_t axis = 0; axis + 2 < rank; ++axis) {
    flattened = ir::tensor_view_semantics::MakeIndexMul(flattened, partition[axis]);
  }
  CHECK_SPAN(analyzer.CanProveEqual(line, partition[inner]) &&
                 analyzer.CanProveEqual(view.valid_shape[tile_outer], flattened),
             op->span_)
      << "Mat tile.store partition dimensions must match the source's valid DMA lines";
  const auto strides = tensor->tensor_view_ && !tensor->tensor_view_->stride.empty()
                           ? tensor->tensor_view_->stride
                           : ir::tensor_view_semantics::BuildLogicalStridesFromLayout(tensor->shape_, layout);
  // The ISA accepts signed 32-bit GM strides for the leading loops. Strides
  // on a single-panel axis are unused and may be larger than the encoding.
  for (size_t axis = 0; axis + 2 < rank; ++axis) {
    CHECK_SPAN(
        analyzer.CanProveLess(partition[axis], 2) || analyzer.CanProveLess(strides[axis], int64_t{1} << 31),
        op->span_)
        << "Mat tile.store requires each repeated GM panel stride to fit signed 32 bits";
  }
  const bool matched = nd == (layout == ir::TensorLayout::ND);
  CHECK_SPAN(matched || (tile->dtype_.GetBit() < 64 && physical_outer->value_ == 1), op->span_)
      << "Mat tile.store requires matching ND/DN layouts; only 8/16/32-bit single-line tiles may cross "
         "layouts";
  const auto unit = As<ir::ConstInt>(strides[inner]);
  CHECK_SPAN(unit && unit->value_ == 1, op->span_)
      << "Mat tile.store requires unit GM stride along the source's contiguous axis";
  const int64_t elems_per_block = ir::tensor_view_semantics::NzC0Elems(tile->dtype_);
  const auto aligned = [&](const ir::ExprPtr& expr) {
    const auto mod = analyzer.modular_set(expr);
    return mod.coeff % elems_per_block == 0 && mod.base % elems_per_block == 0;
  };
  constexpr int64_t max_blocks = std::numeric_limits<uint16_t>::max();
  CHECK_SPAN(aligned(line) && (physical_line->value_ <= max_blocks * elems_per_block ||
                               analyzer.CanProveLess(line, max_blocks * elems_per_block + 1)),
             op->span_)
      << "Mat tile.store requires a valid DMA line of whole 32-byte blocks (at most 65535 blocks)";
  CHECK_SPAN(physical_outer->value_ < 4096 || analyzer.CanProveLess(bursts, 4096), op->span_)
      << "Mat tile.store requires fewer than 4096 bursts";
  if (!analyzer.CanProveLess(bursts, 2)) {
    // Gaps are unused by one-burst transfers, even for a very large parent pitch.
    for (const auto& pitch : {tile->shape_[tile_inner], strides[outer]}) {
      auto gap = std::make_shared<ir::Sub>(pitch, line, DataType::INDEX, op->span_);
      CHECK_SPAN(aligned(gap) && analyzer.CanProveGreaterEqual(gap, 0) &&
                     analyzer.CanProveLess(gap, (max_blocks + 1) * elems_per_block),
                 op->span_)
          << "Mat tile.store requires inter-burst gaps of 0 through 65535 whole 32-byte blocks";
    }
  }
}

// tile.store: emit pto.partition_view + pto.tstore
static std::string MakeTileStoreCodegenPTO(AscendPtoTarget pto_target, const CallPtr& op,
                                           codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  const auto& backend = codegen.GetBackend();
  const auto runtime_scale = ir::GetFixpipeScalarOperand(op);
  const auto scale = ir::GetFixpipeScaleOperand(op);
  const size_t data_args = op->args_.size() - static_cast<size_t>(runtime_scale || scale);
  INTERNAL_CHECK_SPAN(data_args == 3 || data_args == 4, op->span_)
      << "tile.store expects a tile, offsets, destination and optional partition shape or FIXPIPE scale tile";
  const auto partition_shape = data_args == 4 ? As<ir::MakeTuple>(op->args_[3]) : nullptr;
  INTERNAL_CHECK_SPAN(data_args == 3 || partition_shape, op->span_)
      << "tile.store fourth data argument must be a partition shape";
  if (scale) pto_ops_detail::ValidateVectorFixpipeCodegen(op, scale, codegen);
  auto tile = AsVarLike(op->args_[0]);
  INTERNAL_CHECK_SPAN(tile, op->span_) << "tile.store first argument must be a Var or IterArg";

  auto offsets_tuple = As<ir::MakeTuple>(op->args_[1]);
  INTERNAL_CHECK_SPAN(offsets_tuple, op->span_) << "tile.store second argument must be a tuple (offsets)";

  auto tile_type = As<ir::TileType>(tile->GetType());
  INTERNAL_CHECK_SPAN(tile_type, op->span_) << "tile.store first argument must have TileType";
  const auto tile_view = ir::tile_view_semantics::GetEffectiveTileView(*tile_type);
  const auto& valid_shape = tile_view.valid_shape;
  INTERNAL_CHECK_SPAN(valid_shape.size() == 2, op->span_) << "tile.store tile valid_shape must be 2D";

  auto height_code = codegen.GetExprAsCode(valid_shape[0]);
  auto width_code = codegen.GetExprAsCode(valid_shape[1]);

  auto output_tensor = AsVarLike(op->args_[2]);
  INTERNAL_CHECK_SPAN(output_tensor, op->span_) << "tile.store output_tensor must be a Var or IterArg";

  auto tensor_type = AsTensorTypeLike(output_tensor->GetType());
  INTERNAL_CHECK_SPAN(tensor_type, op->span_) << "tile.store output_tensor must have TensorType";

  // Direct codegen can bypass ResolveBackendOpLayouts. Never emit an
  // incompatible TSTORE even when frontend capability checks were disabled.
  CHECK_SPAN(!ir::FlatVecStoreRepair(*tile_type, *tensor_type), op->span_)
      << "Vec tile.store requires matching ND/DN layouts. Run ResolveBackendOpLayouts "
         "or transpose the tile into the destination layout before storing";

  const bool nz_destination =
      ir::tensor_view_semantics::GetTensorLayout(*tensor_type) == ir::TensorLayout::NZ;
  const auto c0 = tensor_type->tensor_view_ ? tensor_type->tensor_view_->c0 : std::nullopt;
  if (tile_type->GetMemorySpace() == ir::MemorySpace::Mat) {
    CHECK_SPAN(!runtime_scale && !scale && !ir::GetOptionalDoubleKwarg(op->kwargs_, "pre_quant") &&
                   !op->GetKwarg<bool>("pre_relu", false) &&
                   op->GetKwarg<int>("st_phase", 0) == static_cast<int>(ir::STPhase::kUnspecified),
               op->span_)
        << "Mat tile.store uses plain DMA and does not accept FIXPIPE epilogues or st_phase";
    CHECK_SPAN(backend.TryInferPipe(op) == ir::PipeType::MTE3, op->span_)
        << "Mat-to-GM tile.store requires a direct Mat-to-DDR DMA route on the target";
    const auto dma_dtype = [](DataType dtype) {
      return (dtype.IsInt() && dtype.GetBit() >= 8) || dtype == DataType::FP16 || dtype == DataType::BF16 ||
             dtype == DataType::FP32;
    };
    CHECK_SPAN(dma_dtype(tile_type->dtype_) && dma_dtype(tensor_type->dtype_) &&
                   tile_type->dtype_.GetBit() == tensor_type->dtype_.GetBit(),
               op->span_)
        << "Mat tile.store requires equal-width integer (8/16/32/64-bit), FP16, BF16 or FP32 types";
    if (!nz_destination) {
      ValidateFlatMatStore(op, tile_type, tensor_type, offsets_tuple, tile_view, partition_shape);
    }
  }

  if (nz_destination) {
    INTERNAL_CHECK_SPAN(
        ir::tensor_view_semantics::IsBlockedNzShape(tensor_type->shape_, tensor_type->dtype_, c0) &&
            partition_shape &&
            partition_shape->elements_.size() == ir::tensor_view_semantics::kNzBlockedRank &&
            offsets_tuple->elements_.size() == ir::tensor_view_semantics::kNzBlockedRank,
        op->span_)
        << "Internal error: NZ store requires a blocked rank-five partition";
  }
  if (nz_destination && (tile_type->GetMemorySpace() == ir::MemorySpace::Vec ||
                         tile_type->GetMemorySpace() == ir::MemorySpace::Mat)) {
    const bool dynamic = !As<ir::ConstInt>(valid_shape[0]) || !As<ir::ConstInt>(valid_shape[1]);
    ir::ValidateDmaNzStore(
        op, tile_type, tensor_type, &backend,
        dynamic ? codegen.GetScalarOffsetFacts() : ir::scalar_offset_facts::ScalarOffsetFacts{});
  } else if (nz_destination) {
    // Validate the concrete write after tiling, using the same source and
    // destination descriptors that the ordinary rank-N emitter uses below.
    const auto max_columns = ir::ValidateAccNzStoreMode(op, tile_type, tensor_type, &backend);
    const auto facts = codegen.GetScalarOffsetFacts();
    ir::ValidateAccNzStoreShape(*tile_type, tile_view, tensor_type->dtype_, facts, op, c0);
    codegen.RequireFixpipeMoveShape(tile, op->span_);
    auto physical_cols = As<ir::ConstInt>(tile_type->shape_[1]);
    CHECK_SPAN(physical_cols->value_ <= max_columns, op->span_)
        << "NZ tile.store requires each emitted Acc tile to have columns <= " << max_columns << ". "
        << "Use a matmul with a single direct store for automatic N tiling, tile the output columns "
        << "explicitly, or store to pl.ND.";
    const auto bytes = ir::utils::StaticPhysicalAllocationBytes(tile_type, ir::MemorySpace::Acc, backend);
    INTERNAL_CHECK_SPAN(bytes.has_value(), op->span_)
        << "Internal error: the physical footprint of a validated static NZ store source must be known";
    const uint64_t capacity = backend.GetMemSize(ir::MemorySpace::Acc);
    CHECK_SPAN(*bytes <= capacity, op->span_)
        << "NZ tile.store requires one Acc tile to fit L0C: the source needs " << *bytes
        << " bytes, but this backend's L0C capacity is " << capacity
        << " bytes. NZ writes must cover all destination rows; use a matmul with a single direct store "
        << "for automatic N tiling, tile the output columns explicitly, or store to pl.ND.";

    auto parent_rows = As<ir::ConstInt>(tensor_type->shape_[2]);
    CHECK_SPAN(parent_rows && ir::IsValidAccNzRowWindow(partition_shape->elements_[2], parent_rows->value_,
                                                        partition_shape->elements_[1], facts),
               op->span_)
        << "NZ tile.store requires an in-bounds row window. For multiple column blocks, the store must "
           "cover all rows of its destination at row offset 0 because FIXPIPE uses the partition height "
           "as its column-block stride.";
    for (size_t axis = 3; axis < ir::tensor_view_semantics::kNzBlockedRank; ++axis) {
      auto offset = As<ir::ConstInt>(offsets_tuple->elements_[axis]);
      INTERNAL_CHECK_SPAN(offset && offset->value_ == 0, op->span_)
          << "Internal error: NZ tile.store offsets must begin at a complete fractal";
    }
  }

  if (nz_destination) {
    const auto expected =
        ir::tensor_view_semantics::NzStorePartitionShape(valid_shape, tensor_type->dtype_, op->span_, c0);
    ir::arith::Analyzer analyzer;
    for (size_t axis = 0; axis < expected.size(); ++axis) {
      CHECK_SPAN(analyzer.CanProveEqual(partition_shape->elements_[axis], expected[axis]), op->span_)
          << "NZ tile.store partition must match the tile's valid shape in complete boxes";
    }
    ir::tensor_view_semantics::ValidateNzStoreWindow(offsets_tuple->elements_, partition_shape->elements_,
                                                     tensor_type->shape_, codegen.GetScalarOffsetFacts(),
                                                     op->span_);
  }

  std::string dtype_str = codegen.GetTypeString(tensor_type->dtype_);
  std::string tensor_view = codegen.GetOrCreateTensorView(output_tensor);
  std::string tile_buf = codegen.GetVarName(tile);

  std::string tensor_view_type = codegen.GetTensorViewTypeString(tensor_type.get(), tensor_view);
  std::string tile_buf_type = codegen.GetExprTypeAnnotation(op->args_[0]);

  auto result_var = codegen.GetCurrentResultVar();
  if (result_var != nullptr) {
    codegen.RegisterTensorView(result_var, tensor_view);
    codegen.RegisterVarToMlir(result_var, tensor_view);
    codegen.InheritTensorBasePtr(result_var, output_tensor);
    // SSA-capture form ``data = pl.store(local, [0, 0], data)`` rebinds the
    // DistributedTensor LHS to a fresh Var; mirror the base-ptr alias so
    // ``pld.tile.remote_load`` etc. on the rebound name resolve the same
    // CommContext as the original source.
    codegen.RegisterCommCtxFor(result_var, codegen.GetCommCtxSSAFor(output_tensor.get()));
  }

  const int st_phase = op->GetKwarg<int>("st_phase", static_cast<int>(ir::STPhase::kUnspecified));
  INTERNAL_CHECK_SPAN(ir::IsValidSTPhase(st_phase), op->span_)
      << "tile.store st_phase must encode STPhase::kUnspecified, kPartial, or kFinal, got " << st_phase;
  // A final store also clears the unit flag set by its final GEMV producer.
  // Eliding or guarding only the consumer would break AccStorePhaseValid's
  // straight-line pairing and can stall a later producer. Keep phased stores
  // unconditional, including the backend's existing empty-window restrictions.
  bool guarded = false;
  if (st_phase == static_cast<int>(ir::STPhase::kUnspecified)) {
    if (ir::tile_view_semantics::HasZeroValidExtent(valid_shape)) return "";
    guarded = BeginNonEmptyRegion(op, valid_shape, codegen);
  }

  std::string partition_view;
  std::string partition_type;
  const size_t tensor_rank = tensor_type->shape_.size();

  // RFC #1300 P7: the IR's offsets / shapes are already in canonical
  // coordinates (matching the source TensorType's shape). No implicit
  // dn_swap here — the IR-level lowering passes (P6 + canonical TensorView)
  // are responsible for ensuring all coordinate systems match before codegen.

  const bool conv_store =
      tensor_type->tensor_view_ && ir::IsConvTensorLayout(tensor_type->tensor_view_->layout);
  if ((tensor_rank > 2 && partition_shape) || conv_store) {
    const auto& shape_elems = partition_shape ? partition_shape->elements_ : tensor_type->shape_;
    if (conv_store) {
      const bool blocked = tensor_type->tensor_view_->layout == ir::TensorLayout::NC1HWC0;
      CHECK_SPAN((pto_target == AscendPtoTarget::kA2A3) == blocked, op->span_)
          << "Convolution GM writeback requires a destination layout supported by the target: "
          << "NC1HWC0 on A2/A3, NCHW, NHWC or NCDHW on A5";
    }
    const auto& offset_elems = offsets_tuple->elements_;
    auto partition_dims = GetDimStrings(shape_elems);
    auto offset_codes = GetIndexOffsetCodes(offset_elems, codegen);
    auto size_codes = GetSizeCodes(shape_elems, codegen);
    partition_type = MakePartitionTensorViewType(partition_dims, dtype_str);
    partition_view = EmitPartitionViewPTO(output_tensor->name_hint_, tensor_view, tensor_view_type,
                                          partition_type, offset_codes, size_codes, codegen);
  } else {
    // Logical 1D/2D path, including MX views whose packing PTOAS owns.
    INTERNAL_CHECK_SPAN(tensor_rank <= 2, op->span_)
        << "Internal error: non-convolution tile.store to a rank-" << tensor_rank
        << " tensor requires a partition shape from FlattenTileNdTo2D";
    std::string height_dim = "?", width_dim = "?";
    if (auto h = As<ir::ConstInt>(valid_shape[0])) height_dim = std::to_string(h->value_);
    if (auto w = As<ir::ConstInt>(valid_shape[1])) width_dim = std::to_string(w->value_);
    std::vector<std::string> partition_dims = {height_dim, width_dim};
    auto offset_codes = GetIndexOffsetCodes(offsets_tuple->elements_, codegen);
    std::vector<std::string> size_codes = {height_code, width_code};
    partition_type = MakePartitionTensorViewType(partition_dims, dtype_str);
    partition_view = EmitPartitionViewPTO(output_tensor->name_hint_, tensor_view, tensor_view_type,
                                          partition_type, offset_codes, size_codes, codegen);
  }

  UseSingletonTransferView(tile_type, tensor_type, tensor_view, codegen, tile_buf, tile_buf_type);
  std::ostringstream tstore_line;
  tstore_line << "pto.tstore ins(" << tile_buf;
  if (!tile_buf_type.empty()) {
    tstore_line << " : " << tile_buf_type;
  }
  // FIXPIPE scalar pre-quantization: the accumulator is multiplied by this FP32
  // scale on the way out, which is what lets an INT32 accumulator reach an FP16
  // tensor (DEQF16) or an INT8 one (REQ8) without a vector round-trip. PTOAS
  // takes the packed word as a second `ins(...)` operand here — unlike
  // `pto.tinsert`, which spells it as a trailing `pre_quant <ssa> : i64` clause
  // (both verified against ptoas v0.61).
  const auto pre_quant = ir::GetOptionalDoubleKwarg(op->kwargs_, "pre_quant");
  if (pre_quant || runtime_scale) {
    tstore_line << ", "
                << pto_ops_detail::EmitFixpipeScalarWord(codegen, tensor_type->dtype_, pre_quant,
                                                         runtime_scale)
                << " : i64";
  } else if (scale) {
    tstore_line << " fp " << codegen.GetExprAsCode(scale) << " : " << codegen.GetExprTypeAnnotation(scale);
  }
  tstore_line << ") outs(" << partition_view << " : " << partition_type << ")";

  std::vector<std::string> attrs;

  // FIXPIPE activation. It runs on the *accumulator*, ahead of the pre-quant
  // multiply -- hence `reluPreMode` -- so the pair reproduces
  // `maximum(tile, 0) * s` and NOT `maximum(tile * s, 0)`. The two agree for
  // every s > 0, which is why only a negative scale separates them; measured
  // that way on a2a3 by `acc_to_gm_negative_scale` in
  // tests/st/runtime/ops/test_fixpipe_epilogue.py. The destination clamp is
  // last, after the multiply.
  if (op->GetKwarg<bool>("pre_relu", false)) {
    attrs.emplace_back("reluPreMode = #pto<relu_pre_mode normal_relu>");
  }

  if (st_phase != static_cast<int>(ir::STPhase::kUnspecified)) {
    attrs.push_back("stPhase = #pto<st_phase " + ir::STPhaseToPTOString(static_cast<ir::STPhase>(st_phase)) +
                    ">");
  }

  // Optional atomic-add combine mode (split-K accumulation into GM).
  const int atomic_int = op->GetKwarg<int>("atomic", 0);
  INTERNAL_CHECK_SPAN(atomic_int == static_cast<int>(ir::AtomicType::kNone) ||
                          atomic_int == static_cast<int>(ir::AtomicType::kAdd),
                      op->span_)
      << "tile.store atomic kwarg must encode AtomicType::kNone or kAdd, got " << atomic_int;
  if (atomic_int == static_cast<int>(ir::AtomicType::kAdd)) {
    attrs.emplace_back("atomicType = #pto<atomic_type atomic_add>");
  }

  const auto l2_hint = GetPtoL2Hint(op, codegen.GetBackend(), true);
  if (l2_hint) {
    attrs.emplace_back("l2_hint = #pto.store_l2_hint<" + *l2_hint + ">");
  }

  // Default-valued attributes are omitted so ordinary stores keep their
  // byte-identical PTO form. PTOAS expects all present attributes in one dict.
  if (!attrs.empty()) {
    tstore_line << " {";
    for (size_t i = 0; i < attrs.size(); ++i) {
      if (i != 0) tstore_line << ", ";
      tstore_line << attrs[i];
    }
    tstore_line << "}";
  }
  codegen.Emit(tstore_line.str());
  EndNonEmptyRegion(guarded, codegen);

  return "";
}

// tile.mscatter(src, idx, output_tensor) -> pto.mscatter
// Generates:
//   %pview = pto.partition_view %tensor_view, offsets=[0,...], sizes=[d0,...] : ... -> ...
//   pto.mscatter ins(%src, %idx : !pto.tile_buf<...>, !pto.tile_buf<...>)
//                outs(%pview : !pto.partition_tensor_view<...>)
static std::string MakeTileMscatterCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK(op->args_.size() == 3)
      << "tile.mscatter requires 3 arguments (src, idx, output_tensor), got " << op->args_.size();

  auto src = AsVarLike(op->args_[0]);
  INTERNAL_CHECK(src) << "tile.mscatter src must be a Var or IterArg";
  auto idx = AsVarLike(op->args_[1]);
  INTERNAL_CHECK(idx) << "tile.mscatter idx must be a Var or IterArg";
  auto output_tensor = AsVarLike(op->args_[2]);
  INTERNAL_CHECK(output_tensor) << "tile.mscatter output_tensor must be a Var or IterArg";

  auto tensor_type = AsTensorTypeLike(output_tensor->GetType());
  INTERNAL_CHECK(tensor_type) << "tile.mscatter output_tensor must have TensorType";

  std::string src_name = codegen.GetVarName(src);
  std::string idx_name = codegen.GetVarName(idx);
  std::string src_type_annot = codegen.GetExprTypeAnnotation(op->args_[0]);
  std::string idx_type_annot = codegen.GetExprTypeAnnotation(op->args_[1]);

  std::string dtype_str = codegen.GetTypeString(tensor_type->dtype_);
  std::string tensor_view = codegen.GetOrCreateTensorView(output_tensor);
  std::string tensor_view_type = codegen.GetTensorViewTypeString(tensor_type.get(), tensor_view);

  // Build pto.partition_view covering the entire tensor (mscatter uses per-element
  // indices, so the partition is the whole tensor — offsets all zero, sizes = shape).
  std::string partition_view = codegen.NewNamedTemp(output_tensor->name_hint_ + "_pview");
  std::ostringstream partition_line;
  partition_line << partition_view << " = pto.partition_view " << tensor_view;
  partition_line << ", offsets = [";
  for (size_t i = 0; i < tensor_type->shape_.size(); ++i) {
    if (i > 0) partition_line << ", ";
    partition_line << codegen.GetOrEmitConstant(static_cast<int64_t>(0), DataType::INDEX);
  }
  partition_line << "], sizes = [";
  std::string partition_type = "!pto.partition_tensor_view<";
  for (size_t i = 0; i < tensor_type->shape_.size(); ++i) {
    if (i > 0) {
      partition_line << ", ";
      partition_type += "x";
    }
    if (auto c = As<ir::ConstInt>(tensor_type->shape_[i])) {
      partition_line << codegen.GetOrEmitConstant(c->value_, DataType::INDEX);
      partition_type += std::to_string(c->value_);
    } else {
      partition_line << codegen.GetExprAsCode(tensor_type->shape_[i]);
      partition_type += "?";
    }
  }
  partition_line << "]";
  partition_type += "x" + dtype_str + ">";
  partition_line << " : " << tensor_view_type << " -> " << partition_type;
  codegen.Emit(partition_line.str());

  // Emit pto.mscatter with partition_view in outs()
  std::ostringstream mscatter_line;
  mscatter_line << "pto.mscatter ins(" << src_name << ", " << idx_name;
  if (!src_type_annot.empty() && !idx_type_annot.empty()) {
    mscatter_line << " : " << src_type_annot << ", " << idx_type_annot;
  }
  mscatter_line << ") outs(" << partition_view << " : " << partition_type << ")";
  codegen.Emit(mscatter_line.str());

  // Propagate tensor_view, base-ptr, and CommContext aliases to the result var
  // so downstream ops on an SSA-rebound DistributedTensor LHS still resolve.
  auto result_var = codegen.GetCurrentResultVar();
  if (result_var != nullptr) {
    codegen.RegisterTensorView(result_var, tensor_view);
    codegen.RegisterVarToMlir(result_var, tensor_view);
    codegen.InheritTensorBasePtr(result_var, output_tensor);
    codegen.RegisterCommCtxFor(result_var, codegen.GetCommCtxSSAFor(output_tensor.get()));
  }

  return "";
}

// tile.mgather(mem, idx[, scratch]) -> pto.mgather (fresh Vec or Mat tile).
static std::string MakeTileMgatherCodegenPTO(AscendPtoTarget pto_target, const CallPtr& op,
                                             codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK(op->args_.size() >= 2 && op->args_.size() <= 4)
      << "tile.mgather requires 2 to 4 arguments, got " << op->args_.size();

  auto mem = AsVarLike(op->args_[0]);
  INTERNAL_CHECK(mem) << "tile.mgather mem must be a Var or IterArg";
  auto idx = AsVarLike(op->args_[1]);
  INTERNAL_CHECK(idx) << "tile.mgather idx must be a Var or IterArg";

  auto tensor_type = AsTensorTypeLike(mem->GetType());
  INTERNAL_CHECK(tensor_type) << "tile.mgather mem must have TensorType or DistributedTensorType";

  const int coalesce = op->GetKwarg<int>("coalesce", static_cast<int>(ir::MgatherCoalesceMode::kRow));
  INTERNAL_CHECK(coalesce == static_cast<int>(ir::MgatherCoalesceMode::kRow) ||
                 coalesce == static_cast<int>(ir::MgatherCoalesceMode::kElem))
      << "tile.mgather coalesce must be 0 (row) or 1 (elem), got " << coalesce;
  const char* coalesce_name = coalesce == static_cast<int>(ir::MgatherCoalesceMode::kElem) ? "elem" : "row";
  const int gather_oob = op->GetKwarg<int>("gather_oob", 0);
  INTERNAL_CHECK(gather_oob >= 0 && gather_oob <= 3)
      << "tile.mgather gather_oob must be in [0, 3], got " << gather_oob;
  static constexpr const char* kGatherOobNames[] = {"undefined", "clamp", "wrap", "zero"};
  const ir::MemorySpace target_memory = op->GetKwarg<ir::MemorySpace>("target_memory", ir::MemorySpace::Vec);
  const bool is_a2a3 = pto_target == AscendPtoTarget::kA2A3;

  if (is_a2a3 && (tensor_type->dtype_ == DataType::FP8E4M3FN || tensor_type->dtype_ == DataType::FP8E5M2 ||
                  tensor_type->dtype_ == DataType::HF8)) {
    CHECK_SPAN(false, op->span_) << "tile.mgather dtype " << tensor_type->dtype_.ToString()
                                 << " is not supported on the 'a2a3' backend; use the A5 backend";
  }

  auto result_type = As<ir::TileType>(op->GetType());
  INTERNAL_CHECK(result_type) << "tile.mgather result must be a TileType";
  if (is_a2a3 && target_memory == ir::MemorySpace::Vec) {
    auto idx_tile = As<ir::TileType>(idx->GetType());
    INTERNAL_CHECK(idx_tile) << "tile.mgather Vec idx must be a TileType";
    auto idx_rows = As<ir::ConstInt>(idx_tile->shape_[0]);
    if (coalesce == static_cast<int>(ir::MgatherCoalesceMode::kRow)) {
      CHECK_SPAN(idx_rows && idx_rows->value_ == 1, op->span_)
          << "tile.mgather row mode on the 'a2a3' backend requires idx shape [1, R]";
    }
    CHECK_SPAN(
        !tensor_type->tensor_view_.has_value() || tensor_type->tensor_view_->layout == ir::TensorLayout::ND,
        op->span_)
        << "tile.mgather Vec output on the 'a2a3' backend currently requires an ND source tensor";
    const auto& result_view = ir::tile_view_semantics::GetEffectiveTileView(*result_type);
    CHECK_SPAN(ir::tile_view_semantics::TileLayoutSpec::From(result_view).IsND(), op->span_)
        << "tile.mgather Vec output from an ND tensor on the 'a2a3' backend requires "
           "row_major/none layout";
    auto result_cols = As<ir::ConstInt>(result_type->shape_[1]);
    INTERNAL_CHECK(result_cols) << "tile.mgather Vec output columns must be static";
    CHECK_SPAN((result_cols->value_ * static_cast<int64_t>(tensor_type->dtype_.GetByte())) % 32 == 0,
               op->span_)
        << "tile.mgather Vec output on the 'a2a3' backend requires each physical row to be "
           "32-byte aligned";
  }

  auto emit_full_partition = [&](const ir::VarPtr& tensor) {
    auto type = AsTensorTypeLike(tensor->GetType());
    INTERNAL_CHECK(type) << "tile.mgather GM operand must be tensor-like";
    const std::string dtype = codegen.GetTypeString(type->dtype_);
    const std::string tensor_view = codegen.GetOrCreateTensorView(tensor);
    const std::string tensor_view_type = codegen.GetTensorViewTypeString(type.get(), tensor_view);
    std::vector<std::string> dims;
    std::vector<std::string> offsets;
    std::vector<std::string> sizes;
    dims.reserve(type->shape_.size());
    offsets.reserve(type->shape_.size());
    sizes.reserve(type->shape_.size());
    for (const auto& dim : type->shape_) {
      offsets.push_back(codegen.GetOrEmitConstant(static_cast<int64_t>(0), DataType::INDEX));
      if (auto constant = As<ir::ConstInt>(dim)) {
        dims.push_back(std::to_string(constant->value_));
        sizes.push_back(codegen.GetOrEmitConstant(constant->value_, DataType::INDEX));
      } else {
        dims.emplace_back("?");
        sizes.push_back(codegen.GetExprAsCode(dim));
      }
    }
    const std::string partition_type = MakePartitionTensorViewType(dims, dtype);
    const std::string partition_view = EmitPartitionViewPTO(tensor->name_hint_, tensor_view, tensor_view_type,
                                                            partition_type, offsets, sizes, codegen);
    return std::pair<std::string, std::string>{partition_view, partition_type};
  };

  const auto [mem_view, mem_view_type] = emit_full_partition(mem);
  std::string idx_name;
  std::string idx_type;
  std::string scratch_name;
  std::string scratch_type;
  if (target_memory == ir::MemorySpace::Mat) {
    const auto [view, type] = emit_full_partition(idx);
    idx_name = view;
    idx_type = type;
    if (coalesce == static_cast<int>(ir::MgatherCoalesceMode::kElem)) {
      INTERNAL_CHECK(op->args_.size() >= 3) << "tile.mgather Mat elem mode requires scratch";
      auto scratch = AsVarLike(op->args_[2]);
      INTERNAL_CHECK(scratch) << "tile.mgather scratch must be a Var or IterArg";
      CHECK_SPAN(scratch.get() != mem.get() && scratch.get() != idx.get(), op->span_)
          << "tile.mgather Mat elem scratch must not alias mem or idx";
      auto scratch_tensor_type = AsTensorTypeLike(scratch->GetType());
      INTERNAL_CHECK(scratch_tensor_type) << "tile.mgather scratch must be tensor-like";
      if (scratch_tensor_type->memref_.has_value() && tensor_type->memref_.has_value()) {
        CHECK_SPAN(!ir::MemRef::MayAlias(*scratch_tensor_type->memref_, *tensor_type->memref_), op->span_)
            << "tile.mgather Mat elem scratch must not overlap mem";
      }
      auto idx_tensor_type = AsTensorTypeLike(idx->GetType());
      INTERNAL_CHECK(idx_tensor_type) << "tile.mgather Mat idx must be tensor-like";
      if (scratch_tensor_type->memref_.has_value() && idx_tensor_type->memref_.has_value()) {
        CHECK_SPAN(!ir::MemRef::MayAlias(*scratch_tensor_type->memref_, *idx_tensor_type->memref_), op->span_)
            << "tile.mgather Mat elem scratch must not overlap idx";
      }
      const auto [scratch_view, type] = emit_full_partition(scratch);
      scratch_name = scratch_view;
      scratch_type = type;
    }
  } else {
    idx_name = codegen.GetVarName(idx);
    idx_type = codegen.GetExprTypeAnnotation(op->args_[1]);
  }

  const std::string dst = codegen.GetCurrentResultTarget();
  const std::string dst_type = codegen.GetCurrentResultTileBufTypeString();
  std::ostringstream mgather_line;
  mgather_line << "pto.mgather ins(" << mem_view << ", " << idx_name;
  if (!scratch_name.empty()) mgather_line << ", " << scratch_name;
  if (!idx_type.empty()) {
    mgather_line << " : " << mem_view_type << ", " << idx_type;
    if (!scratch_type.empty()) mgather_line << ", " << scratch_type;
  }
  mgather_line << ") outs(" << dst;
  if (!dst_type.empty()) mgather_line << " : " << dst_type;
  mgather_line << ") {coalesce = #pto<coalesce " << coalesce_name << ">";
  if (gather_oob != 0) {
    mgather_line << ", gatherOob = #pto<gather_oob " << kGatherOobNames[gather_oob] << ">";
  }
  mgather_line << "}";
  codegen.Emit(mgather_line.str());
  return "";
}

// Helper function for tile.alloc (no-op: allocation handled elsewhere)
static std::string MakeTileAllocCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  (void)op;
  (void)codegen_base;
  return "";  // No MLIR emission - pto.alloc_tile generated from MemRefs in TileTypes
}

// Linearize coordinates ordered from the slowest to the fastest varying axis.
static std::string GetFlatOffsetSSA(const std::vector<ir::ExprPtr>& indices,
                                    const std::vector<ir::ExprPtr>& shape, codegen::PTOCodegen& codegen) {
  int64_t flat_offset = 0;
  bool all_constant = true;
  for (size_t i = 0; i < indices.size() && all_constant; ++i) {
    auto idx_val = As<ir::ConstInt>(indices[i]);
    if (!idx_val) {
      all_constant = false;
      break;
    }

    int64_t stride = 1;
    for (size_t j = i + 1; j < shape.size(); ++j) {
      auto dim_val = As<ir::ConstInt>(shape[j]);
      if (!dim_val) {
        all_constant = false;
        break;
      }
      stride *= dim_val->value_;
    }
    if (!all_constant) break;
    flat_offset += idx_val->value_ * stride;
  }

  if (all_constant) {
    return codegen.GetOrEmitConstant(flat_offset, DataType::INDEX);
  }

  std::vector<std::string> index_ssa;
  index_ssa.reserve(indices.size());
  for (const auto& index : indices) {
    if (auto c = As<ir::ConstInt>(index)) {
      index_ssa.push_back(codegen.GetOrEmitConstant(c->value_, DataType::INDEX));
      continue;
    }
    index_ssa.push_back(codegen.EmitCastToIndex(index, codegen.GetExprAsCode(index)));
  }
  return EmitFlatOffsetSSAFromValues(index_ssa, shape, codegen, "flat_offset");
}

static std::string GetTileElementOffsetSSA(const ir::MakeTuplePtr& indices, const ir::TileTypePtr& tile,
                                           codegen::PTOCodegen& codegen) {
  const auto& coords = indices->elements_;
  const auto& shape = tile->shape_;
  // DN stores columns contiguously. Use the physical pitch even on a partial tile.
  if (coords.size() == 2 && ir::IsFlatVecMatrix(*tile) &&
      ir::tile_view_semantics::GetEffectiveTileView(*tile).blayout == ir::TileLayout::col_major) {
    return GetFlatOffsetSSA({coords[1], coords[0]}, {shape[1], shape[0]}, codegen);
  }
  return GetFlatOffsetSSA(coords, shape, codegen);
}

// Helper function for tile.read (indices -> flat offset -> pto.tgetval)
static std::string MakeTileReadCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_)
      << "tile.read requires 2 arguments, but got " << op->args_.size();

  auto tile_type = As<ir::TileType>(op->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(tile_type, op->span_) << "tile.read first argument must be TileType";

  auto indices_tuple = As<ir::MakeTuple>(op->args_[1]);
  INTERNAL_CHECK_SPAN(indices_tuple, op->span_) << "tile.read second argument must be MakeTuple (indices)";

  std::string src = codegen.GetExprAsCode(op->args_[0]);
  std::string src_type = codegen.GetExprTypeAnnotation(op->args_[0]);
  std::string result = codegen.GetCurrentResultTarget();
  std::string scalar_type = codegen.GetTypeString(tile_type->dtype_);

  std::string off = GetTileElementOffsetSSA(indices_tuple, tile_type, codegen);

  std::ostringstream oss;
  oss << result << " = pto.tgetval ins(" << src << ", " << off;
  if (!src_type.empty()) {
    oss << " : " << src_type << ", index";
  } else {
    oss << " : , index";
  }
  oss << ") outs : " << scalar_type;
  codegen.Emit(oss.str());
  return "";
}

// Helper function for tile.write (indices -> flat offset -> pto.tsetval)
static std::string MakeTileWriteCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
      << "tile.write requires 3 arguments, but got " << op->args_.size();

  auto tile_type = As<ir::TileType>(op->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(tile_type, op->span_) << "tile.write first argument must be TileType";

  auto indices_tuple = As<ir::MakeTuple>(op->args_[1]);
  INTERNAL_CHECK_SPAN(indices_tuple, op->span_) << "tile.write second argument must be MakeTuple (indices)";

  std::string tile = codegen.GetExprAsCode(op->args_[0]);
  std::string tile_type_str = codegen.GetExprTypeAnnotation(op->args_[0]);
  std::string value = codegen.GetExprAsCode(op->args_[2]);
  std::string value_type = codegen.GetExprTypeAnnotation(op->args_[2]);

  std::string off = GetTileElementOffsetSSA(indices_tuple, tile_type, codegen);

  std::ostringstream oss;
  oss << "pto.tsetval ins(" << off << ", " << value;
  oss << " : index";
  if (!value_type.empty()) oss << ", " << value_type;
  oss << ") outs(" << tile;
  if (!tile_type_str.empty()) oss << " : " << tile_type_str;
  oss << ")";
  codegen.Emit(oss.str());

  auto result_var = codegen.GetCurrentResultVar();
  if (result_var != nullptr) {
    codegen.RegisterVarToMlir(result_var, tile);
  }
  return "";
}

// Scalar GM access uses coordinates relative to the tensor's current base
// pointer. ND/DN views carry physical element strides, including row gaps.
static std::string GetTensorElementOffsetSSA(const ir::MakeTuplePtr& indices, const ir::TensorTypePtr& type,
                                             codegen::PTOCodegen& codegen) {
  const auto& view = type->tensor_view_;
  if (!view || (view->layout != ir::TensorLayout::ND && view->layout != ir::TensorLayout::DN)) {
    return GetFlatOffsetSSA(indices->elements_, type->shape_, codegen);
  }
  const auto offset = ir::TensorElementOffset(type, indices);
  return codegen.EmitCastToIndex(offset, codegen.GetExprAsCode(offset));
}

// VPTO's DEV operations take a signless integer and an offset in elements.
static void EmitScalarDeviceAccess(codegen::PTOCodegen& cg, DataType dtype, const std::string& base,
                                   const std::string& offset, std::string value, const std::string& result) {
  CHECK(cg.GetBackend().RequireExtension<AscendTargetSpec>().supports_scalar_dcache_bypass)
      << "Scalar DCache bypass requires an A5 device kernel";
  const auto type = cg.GetTypeString(dtype);
  const auto bits = "i" + std::to_string(dtype.GetBit());
  const auto pointer = "!pto.ptr<" + bits + ">";
  auto address = base;
  if (type != bits) {
    address = cg.NewTemp();
    cg.Emit(address + " = pto.castptr " + base + " : !pto.ptr<" + type + "> -> " + pointer);
  }
  const bool load = value.empty();
  const auto loaded = load && type != bits ? cg.NewTemp() : result;
  if (!load && type != bits) {
    auto converted = cg.NewTemp();
    cg.Emit(converted + " = builtin.unrealized_conversion_cast " + value + " : " + type + " to " + bits);
    value = converted;
  }
  const auto symbol = cg.RegisterScalarAccess(bits, load);
  const auto args = address + ", " + offset;
  const auto params = pointer + ", index";
  if (load) {
    cg.Emit(loaded + " = func.call @" + symbol + "(" + args + ") : (" + params + ") -> " + bits);
  } else {
    cg.Emit("func.call @" + symbol + "(" + args + ", " + value + ") : (" + params + ", " + bits + ") -> ()");
  }
  if (load && type != bits) {
    cg.Emit(result + " = builtin.unrealized_conversion_cast " + loaded + " : " + bits + " to " + type);
  }
}

static std::string MakeTensorReadCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_)
      << "tensor.read requires 2 arguments, but got " << op->args_.size();

  auto tensor_type_ptr = AsTensorTypeLike(op->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(tensor_type_ptr, op->span_) << "tensor.read first argument must be TensorType";

  auto indices_tuple = As<ir::MakeTuple>(op->args_[1]);
  INTERNAL_CHECK_SPAN(indices_tuple, op->span_) << "tensor.read second argument must be MakeTuple (indices)";

  auto scalar_type_ptr = As<ir::ScalarType>(op->GetType());
  INTERNAL_CHECK_SPAN(scalar_type_ptr, op->span_) << "tensor.read result must be ScalarType";
  std::string scalar_type = codegen.GetTypeString(scalar_type_ptr->dtype_);

  // pto.store/pto.load need the base !pto.ptr; resolve via the tensor var
  // even after a slice-assign rebound it to a tensor_view (issue #1493).
  std::string src = codegen.GetTensorBasePtr(AsVarLike(op->args_[0]));
  std::string src_type = codegen.GetExprTypeAnnotation(op->args_[0]);
  std::string result = codegen.GetCurrentResultTarget();

  if (src_type.empty()) {
    src_type = "!pto.ptr<" + codegen.GetTypeString(tensor_type_ptr->dtype_) + ">";
  }

  std::string off = GetTensorElementOffsetSSA(indices_tuple, tensor_type_ptr, codegen);

  std::ostringstream oss;
  if (ir::op_predicates::IsDCacheBypassRead(op)) {
    // Cast and comparison visitors can evaluate a load without an assignment LHS.
    if (result.empty()) result = codegen.NewTemp();
    EmitScalarDeviceAccess(codegen, tensor_type_ptr->dtype_, src, off, "", result);
    codegen.SetCurrentExprValue(result);
    return "";
  }
  oss << result << " = pto.load " << src << "[" << off << "]";
  if (!src_type.empty()) {
    oss << " : " << src_type;
  }
  oss << ", index -> " << scalar_type;
  codegen.Emit(oss.str());
  return "";
}

static std::string MakeTensorWriteCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
      << "tensor.write requires 3 arguments, but got " << op->args_.size();

  auto tensor_type_ptr = AsTensorTypeLike(op->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(tensor_type_ptr, op->span_) << "tensor.write first argument must be TensorType";

  auto indices_tuple = As<ir::MakeTuple>(op->args_[1]);
  INTERNAL_CHECK_SPAN(indices_tuple, op->span_) << "tensor.write second argument must be MakeTuple (indices)";

  // pto.store needs the base !pto.ptr; resolve via the tensor var even after
  // a prior slice-assign rebound it to a tensor_view (issue #1493).
  const auto dest_var = AsVarLike(op->args_[0]);
  std::string tensor = codegen.GetTensorBasePtr(dest_var);
  std::string tensor_type_str = codegen.GetExprTypeAnnotation(op->args_[0]);
  std::string value = codegen.GetExprAsCode(op->args_[2]);
  std::string value_type = codegen.GetExprTypeAnnotation(op->args_[2]);

  if (tensor_type_str.empty()) {
    tensor_type_str = "!pto.ptr<" + codegen.GetTypeString(tensor_type_ptr->dtype_) + ">";
  }

  std::string off = GetTensorElementOffsetSSA(indices_tuple, tensor_type_ptr, codegen);

  if (ir::op_predicates::IsDCacheBypassWrite(op)) {
    EmitScalarDeviceAccess(codegen, tensor_type_ptr->dtype_, tensor, off, value, "");
  } else {
    std::ostringstream oss;
    oss << "pto.store " << value << ", " << tensor << "[" << off << "]";
    if (!tensor_type_str.empty() || !value_type.empty()) {
      oss << " : ";
      if (!tensor_type_str.empty()) oss << tensor_type_str;
      oss << ", index, ";
      if (!value_type.empty()) oss << value_type;
    }
    codegen.Emit(oss.str());
  }

  auto result_var = codegen.GetCurrentResultVar();
  if (result_var != nullptr) {
    const auto view = codegen.TryGetTensorView(dest_var);
    if (!view.empty()) codegen.RegisterTensorView(result_var, view);
    codegen.RegisterVarToMlir(result_var, view.empty() ? tensor : view);
    codegen.RegisterBasePtr(result_var, tensor);
    codegen.RegisterCommCtxFor(result_var, codegen.GetCommCtxSSAFor(dest_var.get()));
  }
  return "";
}

static std::string MakeTensorDimCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_)
      << "tensor.dim requires 2 arguments, but got " << op->args_.size();
  auto input_tensor = ir::AsTensorTypeLike(op->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(input_tensor, op->span_)
      << "tensor.dim requires a tensor operand, got " << op->args_[0]->GetType()->TypeName();
  auto axis = codegen.GetConstIntValue(op->args_[1]);
  if (axis < 0) axis += static_cast<int64_t>(input_tensor->shape_.size());
  INTERNAL_CHECK_SPAN(axis >= 0 && static_cast<size_t>(axis) < input_tensor->shape_.size(), op->span_)
      << "tensor.dim axis " << axis << " out of range for tensor with rank " << input_tensor->shape_.size();
  auto shape = input_tensor->shape_[axis];
  // Read the declared extent directly, including composite scalar expressions.
  // No tensor_view needs to have been emitted for the operand yet.
  std::string shape_name;
  if (auto constant = ir::As<ir::ConstInt>(shape)) {
    // Extents are INDEX values regardless of a constant's declared signedness.
    // arith.index_cast cannot consume the ui64 emitted for a UINT64 constant.
    shape_name = codegen.GetOrEmitConstant(constant->value_, DataType::INDEX);
  } else {
    shape_name = codegen.EmitCastToIndex(shape, codegen.GetExprAsCode(shape));
  }
  codegen.SetCurrentExprValue(shape_name);
  return "";
}

// Emit a value SSA whose MLIR type matches the array's element dtype. The IR's
// array.update_element verifier permits an `index`-typed value into an integer
// array (and vice-versa), so the C++ orchestration path relies on implicit
// conversion. PTO/MLIR is strictly typed, so any dtype mismatch is bridged with
// an explicit arith cast here (index_cast for index<->int, trunci/extsi/extui
// for int width changes).
static std::string EmitLocalArrayValue(codegen::PTOCodegen& codegen, const ir::ExprPtr& value,
                                       DataType target) {
  std::string ssa = codegen.GetExprAsCode(value);
  auto value_type = ir::As<ScalarType>(value->GetType());
  if (!value_type || value_type->dtype_ == target) {
    return ssa;
  }
  DataType src = value_type->dtype_;
  std::string mlir_op;
  if (src == DataType::INDEX || target == DataType::INDEX) {
    mlir_op = "arith.index_cast";
  } else if (src.GetBit() > target.GetBit()) {
    mlir_op = "arith.trunci";
  } else if (src.GetBit() < target.GetBit()) {
    mlir_op = src.IsUnsignedInt() ? "arith.extui" : "arith.extsi";
  } else {
    // Same bit width but distinct dtype (signed vs unsigned, e.g. i32 vs ui32):
    // no arith width/index cast applies, yet the operand type must still match
    // the element dtype. Bridge with the MLIR escape-hatch cast. Unreachable for
    // verifier-valid IR (array.update_element requires equal dtypes for
    // non-index values), but keeps the operand well-typed rather than silently
    // emitting a mistyped value.
    mlir_op = "builtin.unrealized_conversion_cast";
  }
  std::string out = codegen.NewTemp();
  codegen.Emit(out + " = " + mlir_op + " " + ssa + " : " + codegen.GetTypeString(src) + " to " +
               codegen.GetTypeString(target));
  return out;
}

bool SupportsAscendRemoteBf16AtomicAdd(AscendPtoTarget target) {
  return (target == AscendPtoTarget::kA2A3 ? GetAscend910TargetSpec() : GetAscend950TargetSpec())
      .supports_atomic_add_bf16;
}

bool SupportsAscendLocalBf16AtomicAdd(const Backend& backend, AscendPtoTarget target) {
  return backend.RequireExtension<AscendL0Spec>().supports_bf16_tstore_atomic ||
         SupportsAscendRemoteBf16AtomicAdd(target);
}

bool SupportsAscendVecFp8NzStore(AscendPtoTarget target) { return target == AscendPtoTarget::kA5; }

// Non-quantizing TSTORE uses the same four destination types on both targets
// (A2/A3 CheckAcc2gm and A5 CheckStaticAcc).
bool SupportsAscendAccToGmDtype(const DataType& dtype) {
  return dtype == DataType::INT32 || dtype == DataType::FP32 || dtype == DataType::FP16 ||
         dtype == DataType::BF16;
}

bool SupportsAscendGmPreQuant(AscendPtoTarget target, const DataType& src, const DataType& dst) {
  // PTO-ISA GetScalarPreQuantMode silently drops unsupported scales on A5.
  // INT16 takes a shift count rather than a scale on A2/A3.
  const bool byte = dst == DataType::INT8 || dst == DataType::UINT8;
  const bool a5 = target == AscendPtoTarget::kA5;
  if (src == DataType::INT32) return byte || dst == DataType::FP16 || (a5 && dst == DataType::BF16);
  return src == DataType::FP32 &&
         (byte || (a5 && (dst == DataType::FP32 || dst == DataType::HF8 || dst == DataType::FP16 ||
                          dst == DataType::BF16 || dst == DataType::FP8E4M3FN)));
}

static OpSupportResult CheckAccWriteback(AscendPtoTarget target, const DataType& src, const DataType& dst,
                                         bool scaled) {
  if (scaled) {
    if (SupportsAscendGmPreQuant(target, src, dst)) return {OpSupportStatus::Supported, ""};
    std::string listed;
    for (DataType candidate : {DataType::INT8, DataType::UINT8, DataType::FP16, DataType::BF16,
                               DataType::FP32, DataType::HF8, DataType::FP8E4M3FN}) {
      if (!SupportsAscendGmPreQuant(target, src, candidate)) continue;
      if (!listed.empty()) listed += "/";
      listed += candidate.ToString();
    }
    return {
        OpSupportStatus::Unsupported,
        "the fix-pipe has no scale-bearing " + src.ToString() + " -> " + dst.ToString() +
            " mode. Supported destinations from a '" + src.ToString() + "' accumulator here are " +
            (listed.empty() ? "none" : listed) +
            ". Scale in the vector unit instead -- pl.mul(pl.cast(result, ...), scale) -- and store that."};
  }
  if (!SupportsAscendAccToGmDtype(dst)) {
    return {OpSupportStatus::Unsupported,
            "The fix-pipe narrows an Acc tile only into INT32/FP32/FP16/BF16. Narrow through the vector unit "
            "first -- "
            "cast the matmul result to '" +
                dst.ToString() +
                "' (e.g. pl.cast(result, ...)) and store that -- or accumulate "
                "into an INT32/FP32 tensor and convert afterwards."};
  }
  if (ir::CubeWritebackSupportsDataType(src, dst)) return {OpSupportStatus::Supported, ""};
  return {OpSupportStatus::Unsupported,
          "the fix-pipe writeback converts only FP32 -> FP16/BF16, so reaching '" + dst.ToString() +
              "' from '" + src.ToString() + "' is " + ir::DescribeCubeWritebackScaledConversion(src, dst) +
              " and needs a scale this store cannot carry. Convert in the vector unit instead -- "
              "pl.cast(result, " +
              dst.ToString() + ") and store that -- or store into a '" + src.ToString() +
              "' tensor (for a matmul, that is out_dtype=" + src.ToString() + ")."};
}

static OpSupportResult CheckStoreSupport(const Backend& backend, AscendPtoTarget target,
                                         const CallPtr& call) {
  if (call->args_.size() < 3 || !call->args_[0] || !call->args_[2]) {
    return {OpSupportStatus::Unknown, "tile.store requires source and destination operands"};
  }
  const auto src = As<ir::TileType>(call->args_[0]->GetType());
  const auto dst = AsTensorTypeLike(call->args_[2]->GetType());
  if (!dst) return {OpSupportStatus::Unknown, "tile.store requires a destination tensor"};
  auto cache = CheckAscendCachePolicySupport(
      backend, static_cast<ir::CachePolicy>(call->GetKwarg<int>("cache", 0)), true);
  if (cache.status != OpSupportStatus::Supported) return cache;
  auto atomic = CheckAscendAtomicSupport(backend, call, 2);
  if (atomic.status != OpSupportStatus::Supported) return atomic;
  if (!src || !src->GetMemorySpace()) {
    return {OpSupportStatus::Unknown, "tile.store requires a resolved source tile"};
  }
  if (ir::FlatVecStoreRepair(*src, *dst)) {
    // Frontend verification precedes layout repair. Defer pairs that can
    // still be legalized, then check the actual pair again at emission.
    if (!ir::CanTransposeFlatVec(src->dtype_)) {
      return {OpSupportStatus::Unsupported, "Vec tile.store cannot convert ND/DN layouts for " +
                                                src->dtype_.ToString() +
                                                ". Use a destination matching the source layout"};
    }
    return {OpSupportStatus::Unknown, "Vec tile.store requires ND/DN conversion before lowering"};
  }
  const bool nz = dst->tensor_view_ && dst->tensor_view_->layout == ir::TensorLayout::NZ;
  if (nz &&
      (src->GetMemorySpace() == ir::MemorySpace::Vec || src->GetMemorySpace() == ir::MemorySpace::Mat)) {
    const auto& memory = backend.RequireExtension<AscendTargetSpec>().memory;
    if (!memory.SupportsNzDmaDataType(src->dtype_) || !memory.SupportsNzDmaDataType(dst->dtype_) ||
        src->dtype_.GetBit() != dst->dtype_.GetBit()) {
      return {OpSupportStatus::Unsupported, "NZ DMA tile.store requires supported types of equal bitwidth"};
    }
  } else if (src->GetMemorySpace() == ir::MemorySpace::Acc) {
    const bool scaled = ir::HasFixpipeScale(call);
    return CheckAccWriteback(target, src->dtype_, dst->dtype_, scaled);
  } else if (nz) {
    return {OpSupportStatus::Unsupported, "NZ tile.store requires a Vec, Mat or Acc source"};
  }
  return {OpSupportStatus::Supported, ""};
}

void RegisterMemoryOps(Backend& backend, AscendPtoTarget pto_target,
                       const std::unordered_set<std::string>& exclude_ops) {
  // Register ops with custom codegen logic
  auto reg = [&](const char* op_name, BackendCodegenFunc fn) {
    if (!ShouldRegister(exclude_ops, op_name)) return;
    backend.RegisterOp(op_name).f_codegen(std::move(fn));
  };

  // On-core arrays (ArrayType) -> PTOAS stack-local arrays. The IR's
  // SSA-functional update_element semantics are realized in place: PTOCodegen's
  // AssignStmt dispatch aliases an array.update_element result Var to the input
  // array's SSA name BEFORE invoking the codegen below, so the emitted
  // pto.local_array_set mutates the same `pto.declare_local_array` storage.
  reg("array.create", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_) << "array.create requires 1 argument (extent)";
    auto array_type = ir::As<ir::ArrayType>(op->GetType());
    CHECK(array_type) << "array.create must return ArrayType";
    std::string result = codegen.GetCurrentResultTarget();
    INTERNAL_CHECK_SPAN(!result.empty(), op->span_) << "array.create requires an assignment target";
    codegen.Emit(result + " = pto.declare_local_array -> " +
                 codegen::FormatLocalArrayTypeString(*array_type));
    return std::string("");
  });

  reg("array.get_element", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_)
        << "array.get_element requires 2 arguments (array, index)";
    auto array_type = ir::As<ir::ArrayType>(op->args_[0]->GetType());
    CHECK(array_type) << "array.get_element first argument must be an ArrayType";
    std::string result = codegen.GetCurrentResultTarget();
    INTERNAL_CHECK_SPAN(!result.empty(), op->span_) << "array.get_element requires an assignment target";
    std::string arr = codegen.GetExprAsCode(op->args_[0]);
    std::string idx = EmitIndexOperand(codegen, op->args_[1], "array.get_element index");
    codegen.Emit(result + " = pto.local_array_get " + arr + "[" + idx +
                 "] : " + codegen::FormatLocalArrayTypeString(*array_type) + " -> " +
                 codegen::DataTypeToMLIR(array_type->dtype_));
    return std::string("");
  });

  reg("array.update_element", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
        << "array.update_element requires 3 arguments (array, index, value)";
    auto array_type = ir::As<ir::ArrayType>(op->args_[0]->GetType());
    CHECK(array_type) << "array.update_element first argument must be an ArrayType";
    // arr resolves to the input array's SSA; the AssignStmt dispatch has already
    // aliased the result Var to this name, so the write is in place.
    std::string arr = codegen.GetExprAsCode(op->args_[0]);
    std::string idx = EmitIndexOperand(codegen, op->args_[1], "array.update_element index");
    std::string value = EmitLocalArrayValue(codegen, op->args_[2], array_type->dtype_);
    codegen.Emit("pto.local_array_set " + arr + "[" + idx + "], " + value + " : " +
                 codegen::FormatLocalArrayTypeString(*array_type) + ", " +
                 codegen::DataTypeToMLIR(array_type->dtype_));
    return std::string("");
  });

  // SPMD identity ops read from synthetic i32 params that PTOCodegen appends to
  // the func.func signature whenever the function body contains
  // tile.get_block_idx / tile.get_block_num / tile.get_subblock_idx. The kernel
  // wrapper resolves the runtime values from intrinsic.h::get_block_idx(args) /
  // get_block_num(args) / get_sub_block_id(args) and forwards them as the
  // trailing call args (canonical order: block_idx, block_num, subblock_idx).
  // subblock_idx deliberately reads the runtime lane id rather than the ccec
  // get_subblockid() register, which returns a stale value under the
  // tensormap_and_ringbuffer dispatch (see intrinsic.h).
  auto reg_spmd_identity_op = [&](const char* tile_op, std::string (codegen::PTOCodegen::*getter)() const) {
    reg(tile_op, [tile_op, getter](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
      auto& codegen = AsPto(codegen_base);
      INTERNAL_CHECK_SPAN(op->args_.empty(), op->span_)
          << tile_op << " takes no arguments, got " << op->args_.size();
      std::string result = codegen.GetCurrentResultTarget();
      INTERNAL_CHECK_SPAN(!result.empty(), op->span_) << tile_op << " requires assignment target";
      std::string arg_ssa = (codegen.*getter)();
      INTERNAL_CHECK_SPAN(!arg_ssa.empty(), op->span_)
          << tile_op << " requires PTOCodegen SPMD signature params to be initialised";
      codegen.Emit(result + " = arith.index_cast " + arg_ssa + " : i32 to index");
      return std::string("");
    });
  };
  reg_spmd_identity_op("tile.get_block_idx", &codegen::PTOCodegen::GetSpmdBlockIdxArgSSA);
  reg_spmd_identity_op("tile.get_block_num", &codegen::PTOCodegen::GetSpmdBlockNumArgSSA);
  reg_spmd_identity_op("tile.get_subblock_idx", &codegen::PTOCodegen::GetSpmdSubblockIdxArgSSA);

  const auto reg_scalar_access = RegisterWithContract(
      backend, exclude_ops, VecSlots(1, Any{"Scalar offsets use the effective row or column pitch"}));
  reg_scalar_access("tile.read", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTileReadCodegenPTO(op, codegen);
  });
  reg_scalar_access("tile.write", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTileWriteCodegenPTO(op, codegen);
  });
  auto register_scalar_access = [&](const char* name, BackendCodegenFunc fn) {
    if (!ShouldRegister(exclude_ops, name)) return;
    backend.RegisterOp(name)
        .f_check_support([&backend](const CallPtr& call) -> OpSupportResult {
          if (call->GetKwarg<int>("cache") == static_cast<int>(ir::CachePolicy::kDCacheBypass) &&
              !backend.RequireExtension<AscendTargetSpec>().supports_scalar_dcache_bypass) {
            return {OpSupportStatus::Unsupported, "Scalar DCache bypass requires an A5 device kernel"};
          }
          return {OpSupportStatus::Supported, ""};
        })
        .f_codegen(std::move(fn));
  };
  register_scalar_access("tensor.read", MakeTensorReadCodegenPTO);
  register_scalar_access("tensor.write", MakeTensorWriteCodegenPTO);

  // ``tensor.view`` (RFC #1300 section 3.3): pure metadata reinterpret over the
  // same physical buffer. A compiler pass may prepend a view at the top of an
  // InCore body to bridge layouts or reshape the logical tensor.
  //
  // Codegen lowers this to a fresh ``pto.make_tensor_view`` bound to the
  // input's underlying buffer (the function parameter SSA), using the LHS's
  // own ``(shape, stride, layout)`` from its TensorType. Downstream
  // ``tile.load`` lookups via ``GetOrCreateTensorView`` find the LHS through
  // the ``RegisterTensorView`` call below. The LHS also aliases the input base
  // pointer and CommContext so later tensor or distributed ops address the
  // original storage.
  reg("tensor.view", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.size() >= 1 && op->args_.size() <= 5, op->span_)
        << "tensor.view requires 1 to 5 operands";
    auto input_var = AsVarLike(op->args_[0]);
    INTERNAL_CHECK_SPAN(input_var, op->span_) << "tensor.view input must be a Var/IterArg";

    auto lhs_var = codegen.GetCurrentResultVar();
    INTERNAL_CHECK_SPAN(static_cast<bool>(lhs_var), op->span_)
        << "Internal error: tensor.view result var must be set by VisitStmt_(AssignStmt)";
    auto lhs_type = ir::AsTensorTypeLike(lhs_var->GetType());
    INTERNAL_CHECK_SPAN(lhs_type, op->span_)
        << "tensor.view output must be TensorType or DistributedTensorType, got "
        << lhs_var->GetType()->TypeName();
    INTERNAL_CHECK_SPAN(lhs_type->tensor_view_.has_value(), op->span_)
        << "Internal error: tensor.view output must have an explicit TensorView "
           "(set by DeduceTensorViewType + CanonicalizeView)";

    const size_t rank = lhs_type->shape_.size();
    const auto& view = lhs_type->tensor_view_.value();
    INTERNAL_CHECK_SPAN(view.stride.size() == rank, op->span_)
        << "Internal error: tensor.view output stride rank " << view.stride.size()
        << " does not match shape rank " << rank;

    std::string result_buf = codegen.GetCurrentResultTarget();
    INTERNAL_CHECK_SPAN(!result_buf.empty(), op->span_) << "Internal error: result buf must be set";
    std::string input_base_ptr = codegen.GetTensorBasePtr(input_var);
    if (ir::IsWindowTensorView(op)) {
      // input_base_ptr already includes the parent window's origin. Only
      // apply this edge, even when InitMemRef has recorded a cumulative offset.
      auto offset =
          ir::TensorElementOffset(AsTensorTypeLike(input_var->GetType()), As<ir::MakeTuple>(op->args_[2]));
      auto offset_value = codegen.EmitCastToIndex(offset, codegen.GetExprAsCode(offset));
      auto ptr_type = "!pto.ptr<" + codegen.GetTypeString(lhs_type->dtype_) + ">";
      auto ptr = codegen.NewTemp();
      codegen.Emit(ptr + " = pto.addptr " + input_base_ptr + ", " + offset_value + " : " + ptr_type +
                   ", index -> " + ptr_type);
      input_base_ptr = ptr;
    }
    codegen.RegisterBasePtr(lhs_var, input_base_ptr, ir::IsWindowTensorView(op));
    codegen.RegisterCommCtxFor(lhs_var, codegen.GetCommCtxSSAFor(input_var.get()));

    auto input_type = ir::AsTensorTypeLike(input_var->GetType());
    INTERNAL_CHECK_SPAN(input_type, op->span_)
        << "tensor.view input must be TensorType or DistributedTensorType";

    // The result SSA name (auto-allocated by VisitStmt_(AssignStmt) for the
    // backend-dispatched RHS Call) doubles as the tensor_view SSA name —
    // register it in tensor_to_view so ordinary tile.load lookups resolve.
    // ND→MX aliases retain logical rank-2 coordinates for PTOAS-owned packing,
    // so they share this ordinary make_tensor_view path.
    codegen.RegisterTensorView(lhs_var, result_buf);
    codegen.RegisterVarToMlir(lhs_var, result_buf);

    // Materialize shape and stride SSA names.
    auto emit_dim = [&](const ir::ExprPtr& dim) -> std::string {
      if (auto c = As<ir::ConstInt>(dim)) {
        return codegen.GetOrEmitConstant(c->value_, DataType::INDEX);
      }
      return codegen.EmitCastToIndex(dim, codegen.GetExprAsCode(dim));
    };
    std::vector<std::string> shape_dim_names(rank);
    for (size_t j = 0; j < rank; ++j) shape_dim_names[j] = emit_dim(lhs_type->shape_[j]);
    std::vector<std::string> stride_names(rank);
    for (size_t j = 0; j < rank; ++j) stride_names[j] = emit_dim(view.stride[j]);

    std::ostringstream oss;
    oss << result_buf << " = pto.make_tensor_view " << input_base_ptr << ", shape = [";
    for (size_t j = 0; j < rank; ++j) {
      if (j > 0) oss << ", ";
      oss << shape_dim_names[j];
    }
    oss << "], strides = [";
    for (size_t j = 0; j < rank; ++j) {
      if (j > 0) oss << ", ";
      oss << stride_names[j];
    }
    oss << "]" << codegen::PTOCodegen::GetTensorViewLayoutAttr(view.layout) << " : "
        << codegen.GetTensorViewTypeString(lhs_type.get());
    return oss.str();
  });

  if (ShouldRegister(exclude_ops, "tile.load")) {
    backend.RegisterOp("tile.load")
        .set_layout_contract(
            VecSlots(0, Any{"TLOAD selects the tile order from the GM descriptor and target memory"}))
        .f_check_support([&backend](const CallPtr& call) {
          return CheckAscendCachePolicySupport(
              backend, static_cast<ir::CachePolicy>(call->GetKwarg<int>("cache", 0)), false);
        })
        .f_codegen([pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeTileLoadCodegenPTO(pto_target, op, codegen);
        });
  }
  if (ShouldRegister(exclude_ops, "tile.store")) {
    backend.RegisterOp("tile.store")
        .set_layout_contract([](const LayoutContext& ctx) -> LayoutContract {
          auto src = ctx.GetTile(VecIn(0));
          if (src && ctx.call->args_.size() >= 3) {
            if (auto dst = ir::AsTensorTypeLike(ctx.call->args_[2]->GetType())) {
              auto layout = ir::FlatVecStoreLayout(*src, *dst);
              if (layout) return {{{VecIn(0), *layout == ir::TileLayout::row_major ? ND() : DN()}}};
            }
          }
          return {{{VecIn(0), Any{"TSTORE validates vector and boxed transfers against the GM descriptor"}}}};
        })
        .f_check_support([&backend, pto_target](const CallPtr& call) {
          return CheckStoreSupport(backend, pto_target, call);
        })
        .f_codegen([pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeTileStoreCodegenPTO(pto_target, op, codegen);
        });
  }

  // tile.mscatter: src and idx must be row_major (MTE3 DMA reads UB linearly)
  if (ShouldRegister(exclude_ops, "tile.mscatter")) {
    backend.RegisterOp("tile.mscatter")
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeTileMscatterCodegenPTO(op, codegen);
        })
        .set_layout_contract(VecSlots(2, ND(), 0));
  }

  if (ShouldRegister(exclude_ops, "tile.mgather")) {
    backend.RegisterOp("tile.mgather")
        .set_layout_contract(LayoutContract{{{VecIn(1), ND()}, {VecOut(), ND()}}})
        .f_codegen([pto_target](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeTileMgatherCodegenPTO(pto_target, op, codegen);
        });
  }

  const auto reg_allocate = RegisterWithContract(
      backend, exclude_ops,
      VecSlots(0, Any{"Allocation creates the requested descriptor without accessing data"}));
  reg_allocate("tile.alloc", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTileAllocCodegenPTO(op, codegen);
  });

  reg_allocate("tile.create", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    (void)op;
    (void)codegen_base;
    return std::string("");  // No MLIR emission - tile allocation handled by pto.alloc_tile
  });

  reg("tile.store_fp", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeStoreFPCodegenPTO("pto.tstore.fp", op, codegen);
  });

  reg("tensor.dim", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTensorDimCodegenPTO(op, codegen);
  });

  reg("system.fence", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.empty(), op->span_)
        << "system.fence takes no arguments, got " << op->args_.size();
    codegen.Emit("pto.fence.barrier_all #pto.fence_scope<gm>");
    return std::string("");
  });

  reg("system.cacheinvalid", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    // No-arg form: invalidate the whole GM address space.
    if (op->args_.empty()) {
      std::string cmo = "pto.cmo.cacheinvalid all #pto.address_space<gm>";
      if (op->GetKwarg<bool>("comm_acquire", false)) cmo += " {pto.comm_acquire}";
      codegen.Emit(cmo);
      return std::string("");
    }
    INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
        << "system.cacheinvalid takes 0 (whole-GM) or 3 arguments (tensor, shapes, offsets), got "
        << op->args_.size();
    const auto tensor_var = AsVarLike(op->args_[0]);
    INTERNAL_CHECK_SPAN(tensor_var, op->span_)
        << "system.cacheinvalid first argument must be a tensor variable";
    auto tensor_type = AsTensorTypeLike(tensor_var->GetType());
    INTERNAL_CHECK_SPAN(tensor_type, op->span_) << "system.cacheinvalid first argument must be a tensor";
    auto shapes_tuple = As<ir::MakeTuple>(op->args_[1]);
    INTERNAL_CHECK_SPAN(shapes_tuple, op->span_) << "system.cacheinvalid shapes must be a tuple";
    auto offsets_tuple = As<ir::MakeTuple>(op->args_[2]);
    INTERNAL_CHECK_SPAN(offsets_tuple, op->span_) << "system.cacheinvalid offsets must be a tuple";

    const std::string dtype_str = codegen.GetTypeString(tensor_type->dtype_);

    // Every region — a single element included — is addressed through a
    // partition_tensor_view, matching tile.store's outs() operand. ptoas lowers
    // that to a DCCI on the view's base address (hw-native-sys/PTOAS#1001, in
    // v0.52), so the all-ones case needs no special handling: a raw `!pto.ptr`
    // operand is rejected outright, at parse without a type annotation and by
    // the lowering pass with one.
    const std::string tensor_view = codegen.GetOrCreateTensorView(tensor_var);
    const std::string tensor_view_type = codegen.GetTensorViewTypeString(tensor_type.get(), tensor_view);
    const std::string partition_type =
        MakePartitionTensorViewType(GetDimStrings(shapes_tuple->elements_), dtype_str);
    const std::string payload_view =
        EmitPartitionViewPTO(tensor_var->name_hint_, tensor_view, tensor_view_type, partition_type,
                             GetIndexOffsetCodes(offsets_tuple->elements_, codegen),
                             GetSizeCodes(shapes_tuple->elements_, codegen), codegen);
    codegen.Emit("pto.cmo.cacheinvalid " + payload_view + " single_cache_line : " + partition_type);
    return std::string("");
  });

  const auto register_pipe_barrier = [&reg](const char* op_name, const char* pipe) {
    reg(op_name, [op_name, pipe](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
      auto& codegen = AsPto(codegen_base);
      INTERNAL_CHECK_SPAN(op->args_.empty(), op->span_)
          << op_name << " takes no arguments, got " << op->args_.size();
      codegen.Emit(std::string("pto.barrier <") + pipe + ">");
      return std::string("");
    });
  };
  register_pipe_barrier("system.bar_mte1", "PIPE_MTE1");
  register_pipe_barrier("system.bar_mte2", "PIPE_MTE2");
  register_pipe_barrier("system.bar_mte3", "PIPE_MTE3");
  register_pipe_barrier("system.bar_m", "PIPE_M");
  register_pipe_barrier("system.bar_v", "PIPE_V");
  register_pipe_barrier("system.bar_s", "PIPE_S");
  register_pipe_barrier("system.bar_fix", "PIPE_FIX");
  register_pipe_barrier("system.bar_all", "PIPE_ALL");
}
}  // namespace backend
}  // namespace pypto
