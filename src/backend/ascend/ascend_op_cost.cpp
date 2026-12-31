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

#include "pypto/backend/ascend/ascend_op_cost.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/op_cost.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::backend {
namespace {

using ir::As;
using ir::AsTensorTypeLike;
using ir::CallPtr;
using ir::ConstBool;
using ir::ConstInt;
using ir::ExecutionMemoryAccessEvidence;
using ir::ExprPtr;
using ir::GetMatmulLogicalShape;
using ir::GetValidShape;
using ir::IsOp;
using ir::MemorySpace;
using ir::PipeType;
using ir::TensorLayout;
using ir::TileLayout;
using ir::TileType;
using ir::TileTypePtr;
using ir::TupleType;
using ir::transform_utils::EvalConstInt;
using Model = AscendL0CostModel;
using Target = Model::DrainTarget;

struct StaticTileGeometry {
  uint64_t bytes = 0;
  int64_t rows = 0;
  int64_t cols = 0;
  DataType dtype;
};

/// Use the known valid extent on each axis, bounded by the physical window.
std::optional<int64_t> ResolveLogicalDim(const std::vector<ExprPtr>& valid,
                                         const std::vector<ExprPtr>& physical, size_t axis) {
  if (axis >= valid.size() || axis >= physical.size()) return std::nullopt;
  const auto limit = EvalConstInt(physical[axis]);
  if (!limit || *limit < 0) return std::nullopt;
  if (valid[axis] == physical[axis]) return limit;
  const auto extent = EvalConstInt(valid[axis]).value_or(*limit);
  if (extent < 0 || extent > *limit) return std::nullopt;
  return extent;
}

std::optional<StaticTileGeometry> ExtractGeometry(DataType dtype, const std::vector<ExprPtr>& shape,
                                                  const std::vector<ExprPtr>& valid) {
  if (valid.empty() || shape.size() != valid.size()) return std::nullopt;

  int64_t leading_rows = 1;
  for (size_t axis = 0; axis + 1 < valid.size(); ++axis) {
    const auto extent = ResolveLogicalDim(valid, shape, axis);
    if (!extent || __builtin_mul_overflow(leading_rows, *extent, &leading_rows)) return std::nullopt;
  }
  const auto cols = ResolveLogicalDim(valid, shape, valid.size() - 1);
  uint64_t elements;
  if (!cols || __builtin_mul_overflow(leading_rows, *cols, &elements)) return std::nullopt;
  const std::optional<uint64_t> bytes = ir::storage_size::StaticStorageBytes(elements, dtype);
  if (!bytes.has_value()) return std::nullopt;
  return StaticTileGeometry{*bytes, leading_rows, *cols, dtype};
}

std::optional<StaticTileGeometry> ExtractTileGeometry(const TileTypePtr& tile) {
  if (!tile) return std::nullopt;
  return ExtractGeometry(tile->dtype_, tile->shape_, GetValidShape(tile));
}

// A barrier contributes ordering edges in the caller. Its wait is not
// local data work. A soft syncall, however, also polls global memory.
bool IsControl(const CallPtr& call) {
  if (IsOp(call, "system.syncall")) {
    return call->args_.empty() && call->GetKwarg<std::string>("mode", "hard") == "hard";
  }
  return ir::core_affinity::IsPipeBarrier(call) || ir::core_affinity::IsBufferToken(call) ||
         ir::op_predicates::IsInitializePipe(call) || ir::op_predicates::IsTFree(call) ||
         IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag") || IsOp(call, "system.sync_src") ||
         IsOp(call, "system.sync_dst") || IsOp(call, "system.set_intra_block") ||
         IsOp(call, "system.wait_intra_block") || IsOp(call, "system.sync_set") ||
         IsOp(call, "system.sync_wait") || IsOp(call, "system.reserve_buffer") ||
         IsOp(call, "system.import_peer_buffer") || IsOp(call, "system.talloc_to_aic") ||
         IsOp(call, "system.talloc_to_aiv");
}

bool IsSpecialVectorOp(const CallPtr& call) {
  return IsOp(call, "tile.exp") || IsOp(call, "tile.rsqrt") || IsOp(call, "tile.sqrt") ||
         IsOp(call, "tile.log") || IsOp(call, "tile.div") || IsOp(call, "tile.divs") ||
         IsOp(call, "tile.recip") || IsOp(call, "tile.sin") || IsOp(call, "tile.cos") ||
         IsOp(call, "tile.fmod") || IsOp(call, "tile.fmods") || IsOp(call, "tile.rem") ||
         IsOp(call, "tile.rems") || IsOp(call, "tile.row_expand_div") || IsOp(call, "tile.col_expand_div") ||
         IsOp(call, "tile.row_expand_expdif") || IsOp(call, "tile.col_expand_expdif") ||
         IsOp(call, "tile.sort32") || IsOp(call, "tile.mrgsort_format1") ||
         IsOp(call, "tile.mrgsort_format2") || IsOp(call, "tile.tquant_mx_raw") ||
         IsOp(call, "tile.tmov_x2zz");
}

bool IsReductionVectorOp(const CallPtr& call) {
  return IsOp(call, "tile.row_sum") || IsOp(call, "tile.col_sum") || IsOp(call, "tile.row_max") ||
         IsOp(call, "tile.col_max") || IsOp(call, "tile.row_min") || IsOp(call, "tile.col_min") ||
         IsOp(call, "tile.row_prod") || IsOp(call, "tile.col_prod") || IsOp(call, "tile.row_argmax") ||
         IsOp(call, "tile.row_argmin") || IsOp(call, "tile.col_argmax") || IsOp(call, "tile.col_argmin");
}

bool IsNzTileLayout(const TileTypePtr& tile) {
  if (!tile) return false;
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == TileLayout::col_major && view.slayout == TileLayout::row_major;
}

// Only regular ND DMA has a single GM row stride. A slice can keep the
// original pitch even when its logical width equals the tile width.
uint64_t GmRowStrideBytes(const ExprPtr& operand) {
  const auto tensor = AsTensorTypeLike(operand->GetType());
  if (!tensor || tensor->shape_.size() != 2) return 0;
  const auto& view = tensor->tensor_view_;
  if (view && view->layout != TensorLayout::ND) return 0;
  auto pitch = EvalConstInt(tensor->shape_.back());
  if (view && !view->stride.empty()) {
    const auto& stride = view->stride;
    if (stride.size() != tensor->shape_.size() || EvalConstInt(stride.back()) != 1) return 0;
    pitch = EvalConstInt(stride[stride.size() - 2]);
  }
  if (!pitch || *pitch <= 0) return 0;
  return ir::storage_size::StaticStorageBytes(static_cast<uint64_t>(*pitch), tensor->dtype_).value_or(0);
}

// A load prices the destination window. A store prices the source window.
// Only a regular ND transfer has a single physical pitch.
std::optional<double> GmCycles(const Model& model, const std::optional<StaticTileGeometry>& geometry,
                               MemorySpace source, MemorySpace dest, uint64_t pitch = 0) {
  if (!geometry) return std::nullopt;
  return model.GmTransferCycles(source, dest, geometry->bytes, geometry->rows, pitch);
}

std::optional<double> LoadCycles(const CallPtr& call, const Model& model) {
  const auto dst = As<TileType>(call->GetType());
  if (!dst || !dst->memory_space_ || call->args_.empty()) return std::nullopt;
  if (IsOp(call, "tile.gather_row") && (call->args_.size() == 5 || call->args_.size() == 6)) {
    // This instruction only updates a subwindow of its destination.
    const auto window = As<ir::MakeTuple>(call->args_[4]);
    const auto valid = As<ir::MakeTuple>(call->args_.back());
    if (!window || !valid) return std::nullopt;
    return GmCycles(model, ExtractGeometry(dst->dtype_, window->elements_, valid->elements_),
                    MemorySpace::DDR, *dst->memory_space_, GmRowStrideBytes(call->args_[1]));
  }
  if (!IsOp(call, "tile.load") && !IsOp(call, "tile.mgather")) return std::nullopt;
  const auto pitch = IsOp(call, "tile.load") ? GmRowStrideBytes(call->args_[0]) : 0;
  return GmCycles(model, ExtractTileGeometry(dst), MemorySpace::DDR, *dst->memory_space_, pitch);
}

std::optional<double> StoreCycles(const CallPtr& call, const Model& model) {
  if ((!IsOp(call, "tile.store") && !IsOp(call, "tile.mscatter")) || call->args_.size() < 3) {
    return std::nullopt;
  }
  const auto src = As<TileType>(call->args_[0]->GetType());
  if (!src || !src->memory_space_) return std::nullopt;
  const auto pitch = IsOp(call, "tile.store") ? GmRowStrideBytes(call->args_[2]) : 0;
  return GmCycles(model, ExtractTileGeometry(src), *src->memory_space_, MemorySpace::DDR, pitch);
}

std::optional<double> MoveCycles(const CallPtr& call, const Model& model) {
  if (!IsOp(call, "tile.move") && !IsOp(call, "tile.extract") && !IsOp(call, "tile.extract_into")) {
    return std::nullopt;
  }
  const auto dst = As<TileType>(call->GetType());
  const auto geom = ExtractTileGeometry(dst);
  if (!geom || !dst->memory_space_) return std::nullopt;
  MemorySpace side;
  switch (*dst->memory_space_) {
    case MemorySpace::Left:
    case MemorySpace::LeftScale:
      side = MemorySpace::Left;
      break;
    case MemorySpace::Right:
    case MemorySpace::RightScale:
    case MemorySpace::Bias:
      side = MemorySpace::Right;
      break;
    default:
      return std::nullopt;
  }
  return geom->bytes == 0 ? 0.0 : model.MoveCycles(side, static_cast<double>(geom->bytes));
}

std::optional<double> DrainCycles(const Model& model, const TileTypePtr& src, Target target,
                                  const TileTypePtr& window = nullptr) {
  if (!src || src->memory_space_ != MemorySpace::Acc || src->shape_.size() != 2) return std::nullopt;
  // An extract narrows the window. FIXPIPE still reads the accumulator
  // at its original element width even when the output is converted.
  const auto geom = ExtractTileGeometry(window ? window : src);
  if (!geom) return std::nullopt;
  if (geom->bytes == 0) return 0.0;
  return model.DrainCycles(geom->rows, geom->cols, static_cast<int64_t>(src->dtype_.GetByte()), target);
}

std::optional<double> FixpipeCycles(const CallPtr& call, const Model& model) {
  if (IsOp(call, "tile.store") && call->args_.size() >= 3) {
    const auto dst = AsTensorTypeLike(call->args_[2]->GetType());
    if (!dst) return std::nullopt;
    const bool nz = dst->tensor_view_ && dst->tensor_view_->layout == TensorLayout::NZ;
    return DrainCycles(model, As<TileType>(call->args_[0]->GetType()), nz ? Target::Nz : Target::Nd);
  }
  const bool insert = IsOp(call, "tile.assemble");
  const bool extract = IsOp(call, "tile.extract");
  const size_t source = insert ? 1 : 0;
  if ((!insert && !extract && !IsOp(call, "tile.move")) || call->args_.size() <= source) return std::nullopt;
  const auto dst = As<TileType>(call->GetType());
  if (!dst || (dst->memory_space_ != MemorySpace::Vec && dst->memory_space_ != MemorySpace::Mat)) {
    return std::nullopt;
  }
  const bool nz = dst->memory_space_ == MemorySpace::Vec && IsNzTileLayout(dst);
  return DrainCycles(model, As<TileType>(call->args_[source]->GetType()), nz ? Target::Nz : Target::Mat,
                     extract ? dst : nullptr);
}

// The FIFO protocol determines when the payload is ready. Only the actual
// local transfer belongs here. The on-chip V2C path has no GM-store fit.
OpCostEstimate PeerTransfer(const CallPtr& call, const Backend& backend, const Model& model) {
  // An entry exchanges ownership. Payload accesses appear separately.
  if (ir::op_predicates::IsGmFifoEntryOp(call)) return {std::nullopt, 0.0};
  const bool staged = backend.RequireExtension<AscendCrossCoreSpec>().requires_gm_pipe_buffer;
  if (ir::op_predicates::IsTPop(call)) {
    const auto tile = As<TileType>(call->GetType());
    if (!tile || !tile->memory_space_) return {};
    if (!staged) return {std::nullopt, 0.0};
    return {PipeType::MTE2,
            GmCycles(model, ExtractTileGeometry(tile), MemorySpace::DDR, *tile->memory_space_)};
  }
  if (call->args_.empty()) return {};
  const auto src = As<TileType>(call->args_[0]->GetType());
  if (IsOp(call, "tile.tpush_to_aic")) {
    if (!staged || !src || src->memory_space_ != MemorySpace::Vec) return {PipeType::MTE3, std::nullopt};
    return {PipeType::MTE3, GmCycles(model, ExtractTileGeometry(src), MemorySpace::Vec, MemorySpace::DDR)};
  }
  Target target = staged ? Target::Nd : Target::Mat;
  TileTypePtr window;
  if (IsOp(call, "tile.tpush_to_aiv_direct")) {
    if (staged || call->args_.size() < 3) return {};
    const auto dst = As<TileType>(call->args_[1]->GetType());
    if (!dst || dst->memory_space_ != MemorySpace::Vec) return {};
    if (IsNzTileLayout(dst)) target = Target::Nz;
    // Only a single-lane TEXTRACT narrows the source. The fourth operand
    // can also be a scale, and a dual-lane issue transfers both halves.
    const bool extract = call->args_.size() > 3 && As<ir::MakeTuple>(call->args_[3]);
    if (extract && call->GetKwarg<int>("split", 0) == 0) window = dst;
  }
  return {PipeType::FIX, DrainCycles(model, src, target, window)};
}

std::optional<double> MatrixCycles(const CallPtr& call, const AscendL0CostModel& model,
                                   std::optional<bool> init_product) {
  const bool is_plain =
      IsOp(call, "tile.matmul") || IsOp(call, "tile.matmul_bias") || IsOp(call, "tile.gemv") ||
      IsOp(call, "tile.gemv_bias") || IsOp(call, "tile.batch_matmul") || IsOp(call, "tile.matmul_mx") ||
      IsOp(call, "tile.matmul_mx_bias") || IsOp(call, "tile.gemv_mx") || IsOp(call, "tile.gemv_mx_bias");
  const bool predicated_acc =
      IsOp(call, "tile.matmul_acc") || IsOp(call, "tile.gemv_acc") || IsOp(call, "tile.batch_matmul_acc");
  if (!is_plain && !predicated_acc && !IsOp(call, "tile.matmul_mx_acc") && !IsOp(call, "tile.gemv_mx_acc")) {
    return std::nullopt;
  }

  TileTypePtr lhs;
  TileTypePtr rhs;
  for (const ExprPtr& arg : call->args_) {
    const TileTypePtr tile = As<TileType>(arg->GetType());
    if (!tile || !tile->memory_space_.has_value()) continue;
    if (*tile->memory_space_ == MemorySpace::Left && !lhs) lhs = tile;
    if (*tile->memory_space_ == MemorySpace::Right && !rhs) rhs = tile;
  }
  if (!lhs || !rhs || lhs->shape_.size() != rhs->shape_.size()) return std::nullopt;
  if ((lhs->dtype_.IsPackedFp4() || rhs->dtype_.IsPackedFp4()) && lhs->shape_.size() != 2) {
    return std::nullopt;
  }

  const std::vector<ExprPtr> lhs_valid = GetMatmulLogicalShape(lhs, /*use_valid_shape=*/true);
  const std::vector<ExprPtr> rhs_valid = GetMatmulLogicalShape(rhs, /*use_valid_shape=*/true);
  const std::vector<ExprPtr> lhs_phys = GetMatmulLogicalShape(lhs, /*use_valid_shape=*/false);
  const std::vector<ExprPtr> rhs_phys = GetMatmulLogicalShape(rhs, /*use_valid_shape=*/false);
  if (lhs_valid.size() != rhs_valid.size() || (lhs_valid.size() != 2 && lhs_valid.size() != 3)) {
    return std::nullopt;
  }

  int64_t batch = 1;
  size_t m_axis = 0;
  if (lhs_valid.size() == 3) {
    const auto lhs_batch = ResolveLogicalDim(lhs_valid, lhs_phys, 0);
    const auto rhs_batch = ResolveLogicalDim(rhs_valid, rhs_phys, 0);
    if (!lhs_batch || !rhs_batch || *lhs_batch != *rhs_batch) {
      return std::nullopt;
    }
    batch = *lhs_batch;
    m_axis = 1;
  }
  const auto m = ResolveLogicalDim(lhs_valid, lhs_phys, m_axis);
  const auto k_lhs = ResolveLogicalDim(lhs_valid, lhs_phys, m_axis + 1);
  const auto k_rhs = ResolveLogicalDim(rhs_valid, rhs_phys, m_axis);
  const auto n = ResolveLogicalDim(rhs_valid, rhs_phys, m_axis + 1);
  if (!m || !k_lhs || !k_rhs || !n || *k_lhs != *k_rhs) {
    return std::nullopt;
  }
  if (batch == 0 || *m == 0 || *k_lhs == 0 || *n == 0) {
    return 0.0;
  }

  const int64_t input_bits = lhs->dtype_.IsPackedFp4() ? 4 : static_cast<int64_t>(lhs->dtype_.GetBit());
  if (input_bits <= 0) return std::nullopt;

  std::optional<bool> resolved_init;
  if (is_plain) {
    resolved_init = true;
  } else if (predicated_acc && call->args_.size() == 4) {
    if (const auto flag = As<ConstBool>(call->args_[3])) {
      resolved_init = flag->value_;
    } else if (const auto int_flag = As<ConstInt>(call->args_[3])) {
      resolved_init = int_flag->value_ != 0;
    } else if (init_product.has_value()) {
      resolved_init = init_product;
    }
  } else {
    resolved_init = false;
  }

  // Only the startup term can differ between the two execution modes.
  if (!resolved_init && model.mad_init_head_cycles.value_or(model.mad_head_cycles) != model.mad_head_cycles) {
    return std::nullopt;
  }
  return static_cast<double>(model.MadCycles(*m, *k_lhs, *n, input_bits, resolved_init.value_or(false))) *
         static_cast<double>(batch);
}

// The valid rectangle is copied only for a fresh destination. In both
// realizations the right edge and the remaining full rows still need fills.
// Charge each nonempty window with the same vector-work approximation.
OpCostEstimate FillpadCost(const CallPtr& call, const Model& model) {
  const OpCostEstimate unknown{PipeType::V, std::nullopt};
  if (call->args_.size() != 1) return unknown;
  const auto src = As<TileType>(call->args_[0]->GetType());
  const auto dst = As<TileType>(call->GetType());
  if (!src || !dst || src->memory_space_ != MemorySpace::Vec || dst->memory_space_ != MemorySpace::Vec ||
      src->dtype_ != dst->dtype_ || !ir::AreExprVectorsEqual(src->shape_, dst->shape_)) {
    return unknown;
  }
  const auto valid = ExtractTileGeometry(src);
  const auto full = ExtractGeometry(dst->dtype_, dst->shape_, dst->shape_);
  if (!valid || !full) return unknown;
  const auto window = [&](int64_t rows, int64_t cols) {
    return model.VectorCycles(Model::VectorOp::Elementwise, rows, cols, dst->dtype_);
  };
  if (!valid->bytes) return {PipeType::V, window(full->rows, full->cols)};
  const auto right = window(valid->rows, full->cols - valid->cols);
  const auto bottom = window(full->rows - valid->rows, full->cols);
  const auto copy = IsOp(call, "tile.fillpad") ? window(valid->rows, valid->cols) : 0.0;
  if (!right || !bottom || !copy) return unknown;
  return {PipeType::V, *copy + *right + *bottom, *copy};
}

// Register and vector instruction families share representative curves.
// Reduction work follows the input. A cast follows its wider operand. A
// partial update charges only the inserted payload, never the whole target.
std::optional<double> VectorCycles(const CallPtr& call, const Model& model) {
  using VectorOp = Model::VectorOp;
  const bool reduce = IsReductionVectorOp(call);
  const bool insert = IsOp(call, "tile.assemble");
  const bool extract = IsOp(call, "tile.extract");
  if (reduce || insert || extract) {
    const size_t source = insert ? 1 : 0;
    if (call->args_.size() <= source) return std::nullopt;
    const auto window = As<TileType>(extract ? call->GetType() : call->args_[source]->GetType());
    if (!window || window->memory_space_ != MemorySpace::Vec) return std::nullopt;
    const auto geom = ExtractTileGeometry(window);
    if (!geom) return std::nullopt;
    return model.VectorCycles(reduce ? VectorOp::Reduction : VectorOp::Elementwise, geom->rows, geom->cols,
                              geom->dtype);
  }
  std::optional<StaticTileGeometry> work;
  const auto account = [&](const ir::TypePtr& type) {
    const auto tile = As<TileType>(type);
    if (!tile) return true;
    if (tile->memory_space_ != MemorySpace::Vec) return false;
    const auto geometry = ExtractTileGeometry(tile);
    if (!geometry) return false;
    if (!work || geometry->bytes > work->bytes) work = geometry;
    return true;
  };
  if (const auto tuple = As<TupleType>(call->GetType())) {
    for (const auto& type : tuple->types_) {
      if (!account(type)) return std::nullopt;
    }
  } else if (!account(call->GetType())) {
    return std::nullopt;
  }
  if (!work) return std::nullopt;
  const bool mask_first = IsOp(call, "tile.sel") || IsOp(call, "tile.sels") || IsOp(call, "tile.select");
  for (size_t i = mask_first ? 1 : 0; i < call->args_.size(); ++i) {
    if (!account(call->args_[i]->GetType())) return std::nullopt;
  }
  return model.VectorCycles(IsSpecialVectorOp(call) ? VectorOp::Special : VectorOp::Elementwise, work->rows,
                            work->cols, work->dtype);
}

OpCostEstimate Estimate(const CallPtr& call, const Backend& backend, std::optional<bool> init_product) {
  if (!call) return {};
  const auto* entry = ir::LookupOpEntry(call->op_);
  if (!entry) return {};
  const bool tile = call->op_->name_.rfind("tile.", 0) == 0;
  if ((tile && entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::NoAccess) ||
      IsOp(call, "tile.mark_remote_written") || (!tile && IsControl(call))) {
    return {std::nullopt, 0.0};
  }
  // A scalar memory access uses S even when its result is a Vec tile.
  if (IsOp(call, "tensor.read") || IsOp(call, "tensor.write") || IsOp(call, "tile.read") ||
      IsOp(call, "tile.write")) {
    return {PipeType::S, std::nullopt};
  }
  if (!tile || backend.CheckOpSupport(call->op_->name_).status == OpSupportStatus::Unsupported) return {};
  const auto& model = backend.RequireExtension<AscendL0Spec>().cost_model;
  using ir::core_affinity::CrossCoreRole;
  const auto role = entry->GetCrossCoreRole();
  if (role == CrossCoreRole::TPush || role == CrossCoreRole::TPop || IsOp(call, "tile.tpush_to_aiv_direct")) {
    return PeerTransfer(call, backend, model);
  }
  const auto pipe = backend.TryInferPipe(call);
  if (!pipe) return {};
  switch (*pipe) {
    case PipeType::MTE2:
      return {pipe, LoadCycles(call, model)};
    case PipeType::MTE3:
      return {pipe, StoreCycles(call, model)};
    case PipeType::MTE1:
      return {pipe, MoveCycles(call, model)};
    case PipeType::FIX:
      return {pipe, FixpipeCycles(call, model)};
    case PipeType::M:
      return {pipe, MatrixCycles(call, model, init_product)};
    case PipeType::V:
      if (IsOp(call, "tile.fillpad") || IsOp(call, "tile.fillpad_inplace")) return FillpadCost(call, model);
      return {pipe, VectorCycles(call, model)};
    case PipeType::S:
    case PipeType::ALL:
      return {pipe, std::nullopt};
  }
  return {};
}

OpCostEstimate EstimateFunction(const CallPtr& call, const ir::FunctionPtr& callee, const Backend& backend) {
  if (!call || !callee || callee->func_type_ != ir::FunctionType::VF ||
      !backend.GetExtension<AscendRegSpec>() || !ir::As<ir::GlobalVar>(call->op_) ||
      call->op_->name_ != callee->name_) {
    return {};
  }
  // Outlined VF bodies have register instructions, not tile calls. Expose a
  // traffic estimate for distinct UB arguments, without guessing instruction
  // counts or inventing a latency for an opaque scalar-only function.
  const auto& model = backend.RequireExtension<AscendL0Spec>().cost_model;
  std::unordered_set<const ir::Expr*> seen;
  double total = 0.0;
  for (const ExprPtr& arg : call->args_) {
    const auto tile = As<TileType>(arg->GetType());
    if (!tile || !seen.insert(arg.get()).second) continue;
    const auto geometry = ExtractTileGeometry(tile);
    if (tile->memory_space_ != MemorySpace::Vec || !geometry) return {PipeType::V, std::nullopt};
    const auto cycles =
        model.VectorCycles(Model::VectorOp::Elementwise, geometry->rows, geometry->cols, geometry->dtype);
    if (!cycles) return {PipeType::V, std::nullopt};
    total += *cycles;
  }
  if (seen.empty()) return {PipeType::V, std::nullopt};
  return {PipeType::V, total};
}

}  // namespace

const OpCostModel& GetAscendOpCostModel() {
  static constexpr OpCostModel model{Estimate, EstimateFunction};
  return model;
}

}  // namespace pypto::backend
