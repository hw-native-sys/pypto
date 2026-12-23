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

#include "pypto/ir/transforms/op_conversion_registry.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_flat_gather_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/gather_compare_scratch.h"
#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/utils/tile_conversion_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/op/distributed/async_transfer.h"

namespace pypto {
namespace ir {

using tile_view_semantics::TileLayoutSpec;

using tile_conversion_utils::Fp32ColumnCapacity;
using tile_conversion_utils::MakeShapeTuple;
using tile_conversion_utils::MakeZeroOffsets;

namespace {

// tile.cast round mode: None(0), RINT(1), ROUND(2), FLOOR(3), CEIL(4), TRUNC(5), ODD(6).
// `mode` is a declared attr that codegen reads unconditionally when emitting
// `pto.tcvt {rmode = ...}`, so every tile.cast built here must supply one.
// Follows the LowerCompositeOps convention: ROUND only where a conversion actually
// rounds (float -> int), NONE where it cannot — all the index casts below are
// int -> int, where the rounding mode is a no-op.
constexpr int kCastModeNone = 0;
constexpr int kCastModeRound = 2;

bool IsConstOne(const ExprPtr& expr) { return IsConstValue(expr, 1); }

// Without flat-index gather, lower each row separately.
bool SupportsFlatIndexGather() {
  const auto* ctx = PassContext::Current();
  const auto* backend =
      ctx ? ctx->TryGetBackend()
          : (backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr);
  return backend && backend->GetExtension<backend::AscendFlatGatherSpec>() != nullptr;
}

// Detect row-broadcast pattern: [M, N] op [M, 1] or [M, 1] op [M, N]
// Returns {wider_arg_idx, narrower_arg_idx} if broadcast detected, empty otherwise
std::pair<int, int> DetectRowBroadcast(const std::vector<ExprPtr>& args) {
  auto type0 = As<TileType>(args[0]->GetType());
  auto type1 = As<TileType>(args[1]->GetType());
  if (!type0 || !type1) return {-1, -1};
  if (type0->shape_.size() != 2 || type1->shape_.size() != 2) return {-1, -1};

  bool rhs_is_col_vec = IsConstOne(type1->shape_[1]) && !IsConstOne(type0->shape_[1]);
  bool lhs_is_col_vec = IsConstOne(type0->shape_[1]) && !IsConstOne(type1->shape_[1]);

  if (rhs_is_col_vec) return {0, 1};
  if (lhs_is_col_vec) return {1, 0};
  return {-1, -1};
}

ConversionResult ConvertTensorMul(const std::vector<ExprPtr>& args,
                                  const std::vector<std::pair<std::string, std::any>>& kwargs,
                                  const Span& span) {
  const auto lhs = As<TileType>(args[0]->GetType());
  const auto rhs = As<TileType>(args[1]->GetType());
  INTERNAL_CHECK_SPAN(lhs && rhs, span) << "tensor.mul requires tile operands after memory promotion";
  auto& reg = OpRegistry::GetInstance();
  if (PhysicalShapesEqual(lhs->shape_, rhs->shape_)) {
    return ConversionResult{reg.Create("tile.mul", args, kwargs, span)};
  }

  // A native column operand can have extra physical rows for block alignment.
  // Row expansion reads the matrix's valid rows.
  std::optional<size_t> broadcast_axis;
  if (lhs->shape_.size() == 2 && rhs->shape_.size() == 2) {
    for (size_t axis = 0; axis < 2; ++axis) {
      const bool same_extent =
          DimensionsEqual(lhs->shape_[1 - axis], rhs->shape_[1 - axis]) ||
          (axis == 1 &&
           ProveValidExtentEqual(GetValidShape(lhs)[0], GetValidShape(rhs)[0]) == ProofResult::kTrue);
      if (same_extent && IsConstOne(lhs->shape_[axis]) != IsConstOne(rhs->shape_[axis])) {
        broadcast_axis = axis;
        break;
      }
    }
  }
  CHECK_SPAN(broadcast_axis.has_value(), span)
      << "tensor.mul cannot lower broadcast from " << FormatShape(lhs->shape_) << " and "
      << FormatShape(rhs->shape_) << ": expected equal shapes or a rank-2 single-axis broadcast";

  // Multiplication commutes, but the hardware always reads the vector from src1.
  const size_t axis = *broadcast_axis;
  const size_t vector_idx = IsConstOne(lhs->shape_[axis]) ? 0 : 1;
  const size_t matrix_idx = 1 - vector_idx;
  const auto& vector = vector_idx == 0 ? lhs : rhs;
  const auto matrix_valid = GetValidShape(matrix_idx == 0 ? lhs : rhs);
  const auto vector_valid = GetValidShape(vector);
  CHECK_SPAN(
      ProveValidExtentEqual(vector_valid[axis], vector->shape_[axis]) == ProofResult::kTrue &&
          ProveValidExtentLessEqual(matrix_valid[1 - axis], vector_valid[1 - axis]) == ProofResult::kTrue,
      span)
      << "tensor.mul broadcast vector must cover the matrix valid region, got matrix valid_shape "
      << FormatShape(matrix_valid) << " and vector valid_shape " << FormatShape(vector_valid);
  // A covering column-broadcast vector (valid_cols not proven equal to matrix
  // valid_cols, including bounded dynamic matrix valid_cols) must be narrowed
  // via a non-mutating tile.slice so tile.col_expand_mul sees matching valid
  // column extents without mutating a shared vector tile in place.
  std::vector<StmtPtr> prologue;
  ExprPtr vec_arg = args[vector_idx];
  if (axis == 0 && ProveValidExtentEqual(matrix_valid[1], vector_valid[1]) != ProofResult::kTrue) {
    auto to_index_extent = [&](const ExprPtr& extent) -> ExprPtr {
      auto scalar_type = As<ScalarType>(extent->GetType());
      if (scalar_type && scalar_type->dtype_.IsIndexLike()) return extent;
      if (auto c = As<ConstInt>(extent)) {
        return std::make_shared<ConstInt>(c->value_, DataType::INDEX, extent->span_);
      }
      auto cast_expr = MakeCast(extent, DataType::INDEX, span);
      auto cast_var = std::make_shared<Var>("col_valid_idx", cast_expr->GetType(), span);
      prologue.push_back(std::make_shared<AssignStmt>(cast_var, cast_expr, span));
      return cast_var;
    };
    auto slice_shape =
        MakeShapeTuple({to_index_extent(vector->shape_[0]), to_index_extent(vector->shape_[1])}, span);
    auto slice_offsets = MakeZeroOffsets(2, span);
    auto narrowed_valid =
        MakeShapeTuple({to_index_extent(vector_valid[0]), to_index_extent(matrix_valid[1])}, span);
    auto slice_call = reg.Create("tile.slice", {vec_arg, slice_shape, slice_offsets, narrowed_valid}, span);
    auto narrowed_var = std::make_shared<Var>("col_vec_valid", slice_call->GetType(), span);
    prologue.push_back(std::make_shared<AssignStmt>(narrowed_var, slice_call, span));
    vec_arg = narrowed_var;
  }
  auto mul_call = reg.Create(axis == 0 ? "tile.col_expand_mul" : "tile.row_expand_mul",
                             {args[matrix_idx], vec_arg}, span);
  return ConversionResult{std::move(prologue), mul_call};
}

// Allocate a Vec scratch tile shaped like ``model``, append its binding to
// ``prologue``, and return the Var to pass as the op's scratch operand.
//
// Several PTO instructions need a scratch buffer that the *tile* frontend makes the
// caller supply, because tile buffer lifetimes are user-managed (``pto.txor``'s third
// operand, the high-precision ``pto.trsqrt`` form). The tensor-level conversions
// synthesize it instead, so tensor authors never see a ``tmp`` parameter.
VarPtr AppendScratchTile(std::vector<StmtPtr>* prologue, const std::shared_ptr<const TileType>& model,
                         const std::string& name, const Span& span) {
  auto shape_tuple = MakeShapeTuple(model->shape_, span);
  std::vector<std::pair<std::string, std::any>> create_kwargs = {{"dtype", model->dtype_},
                                                                 {"target_memory", MemorySpace::Vec}};
  auto create_call = OpRegistry::GetInstance().Create("tile.create", {shape_tuple}, create_kwargs, span);
  auto tmp_var = std::make_shared<Var>(name, create_call->GetType(), span);
  prologue->push_back(std::make_shared<AssignStmt>(tmp_var, create_call, span));
  return tmp_var;
}

ConversionResult ConvertFlatGather(const std::vector<ExprPtr>& args, const Span& span,
                                   const ConversionContext& context) {
  auto& reg = OpRegistry::GetInstance();
  std::vector<StmtPtr> prologue;
  auto emit = [&](const CallPtr& call, const std::string& name) -> VarPtr {
    auto var = std::make_shared<Var>(name, call->GetType(), span);
    prologue.push_back(std::make_shared<AssignStmt>(var, call, span));
    return var;
  };
  ExprPtr index = args[1];
  if (auto tensor = AsTensorTypeLike(index->GetType())) {
    const auto valid = GetValidShape(tensor);
    index = emit(reg.Create("tile.load",
                            {index, MakeZeroOffsets(2, span), MakeShapeTuple(tensor->shape_, span),
                             MakeShapeTuple(valid, span)},
                            {{"target_memory", MemorySpace::Vec}}, span),
                 "gather_idx");
  }
  auto index_type = As<TileType>(index->GetType());
  INTERNAL_CHECK_SPAN(index_type, span) << "flat gather conversion requires a tile index after loading";
  CHECK_SPAN(!index_type->memory_space_ || *index_type->memory_space_ == MemorySpace::Vec, span)
      << "flat gather requires indices in Vec; move the index tile to Vec first";
  const auto index_view = tile_view_semantics::GetEffectiveTileView(*index_type);
  CHECK_SPAN(TileLayoutSpec::From(index_view).IsND(), span)
      << "flat gather requires indices with an unboxed row-major layout";
  if (AsTensorTypeLike(args[0]->GetType())) {
    return ConversionResult{std::move(prologue),
                            reg.Create("tile.mgather", {args[0], index}, {{"coalesce", 1}}, span)};
  }

  auto source = As<TileType>(args[0]->GetType());
  INTERNAL_CHECK_SPAN(source, span) << "flat gather conversion requires a GM tensor or on-chip tile";
  CHECK_SPAN(source->shape_.size() == 2, span) << "flat gather on-chip source must be a 2D Vec tile";
  CHECK_SPAN(!source->memory_space_ || *source->memory_space_ == MemorySpace::Vec, span)
      << "flat gather on-chip source must be in Vec; move it to Vec or gather from GM";
  CHECK_SPAN(tile_view_semantics::GetEffectiveTileLayout(*source).IsND(), span)
      << "flat gather on-chip source must have an unboxed row-major layout";
  auto rows = As<ConstInt>(source->shape_[0]);
  auto cols = As<ConstInt>(source->shape_[1]);
  CHECK_SPAN(rows && cols, span) << "flat gather on-chip source must have a static shape";
  CHECK_SPAN(rows->value_ == 1 || (cols->value_ * source->dtype_.GetByte()) % 32 == 0, span)
      << "flat gather on-chip source rows must be 32-byte aligned; gather directly from the GM tensor "
         "for unaligned rows";

  // Type metadata alone cannot prove packing: tile.slice retains the parent's
  // pitch without encoding it in TileView. Only reuse a proven packed producer.
  ExprPtr packed = args[0];
  if (context.packed_tiles.count(packed) == 0) {
    auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, span);
    // A2/A3 TEXTRACT cannot copy INT16/INT32. Integer addition of zero is an
    // exact identity and packs the result without a lossy float conversion.
    packed =
        source->dtype_.IsInt()
            ? emit(reg.Create("tile.adds", {args[0], std::make_shared<ConstInt>(0, source->dtype_, span)},
                              span),
                   "gather_src")
            : emit(reg.Create("tile.extract", {args[0], zero, zero, MakeShapeTuple(source->shape_, span)},
                              {{"target_memory", MemorySpace::Vec}}, span),
                   "gather_src");
  }
  auto tmp = AppendScratchTile(&prologue, index_type, "gather_tmp", span);
  auto valid_tmp = emit(
      reg.Create("tile.set_validshape", {tmp, index_view.valid_shape[0], index_view.valid_shape[1]}, span),
      "gather_tmp_valid");
  auto result = emit(reg.Create("tile.gather", {packed, index, valid_tmp}, span), "gather_flat");
  return ConversionResult{std::move(prologue),
                          reg.Create("tile.set_validshape",
                                     {result, index_view.valid_shape[0], index_view.valid_shape[1]}, span)};
}

// The space one operator's argument is declared to require, straight from its
// `set_input_memory`. `Constraint` is the raw value; the two exported helpers
// below wrap it.
MemorySpace ConstraintOf(std::string_view op_name_view, size_t arg_index) {
  const std::string op_name(op_name_view);
  auto& registry = OpRegistry::GetInstance();
  // A conversion that names an operator which does not exist is a bug in this
  // registry, not user input. Classify it before `GetEntry`, whose own CHECK
  // would report the same typo as a user-facing `ValueError`.
  INTERNAL_CHECK(registry.IsRegistered(op_name))
      << "Internal error: a conversion asks for argument " << arg_index << " of " << op_name
      << ", which is not a registered operator. Correct the name in the conversion registration.";
  const auto& spec = registry.GetEntry(op_name).GetMemorySpec();
  INTERNAL_CHECK(spec.has_value() && arg_index < spec->input_constraints.size() &&
                 !spec->input_constraints[arg_index].empty())
      << "Internal error: a conversion asks for argument " << arg_index << " of " << op_name
      << ", but that operator declares no set_input_memory for it, so there is no space to read. "
         "Declare the constraint on the operator, or drop the operand from input_reqs.";
  // Backends list the canonical (cheapest, no-move) space first -- the same
  // convention InferTileMemorySpace's demand collection follows.
  return spec->input_constraints[arg_index].front();
}

}  // namespace

// A conversion entry does not *state* an operand's space; it *names the
// operators that consume it*, and the value comes from their declarations --
// the one place the ISA constraint is written.
//
// Every operator the converter can emit for this operand must be listed,
// because a converter that dispatches on rank reaches more than one of them,
// and they must agree. That agreement is structural, not luck:
// `FlattenTileNdTo2D` unrolls `tile.batch_matmul` into `tile.matmul`, so the
// same operand ends up in the same buffer either way. Checking it here is what
// stops a later change to one of the two from drifting past the bridge
// unnoticed -- resolving against whichever name a registration happened to list
// would keep working and quietly bridge against an operator the call never
// becomes.
OperandSpace OperandSpaceOf(std::initializer_list<std::string_view> op_names, size_t arg_index) {
  INTERNAL_CHECK(op_names.size() > 0) << "Internal error: a conversion declares a requirement for argument "
                                      << arg_index << " without naming any operator that consumes it.";
  const std::string_view first_name = *op_names.begin();
  const MemorySpace first = ConstraintOf(first_name, arg_index);
  for (const std::string_view other_name : op_names) {
    const MemorySpace other = ConstraintOf(other_name, arg_index);
    INTERNAL_CHECK(other == first)
        << "Internal error: a conversion can emit either " << first_name << " or " << other_name
        << " for argument " << arg_index
        << ", but they demand different memory: " << MemorySpaceToString(first) << " vs "
        << MemorySpaceToString(other)
        << ". One bridge cannot satisfy both. Make the declarations agree, or split the registration "
           "so each target derives its own requirement.";
  }
  return OperandSpace(first);
}

// The memory space a *bridged* `tile.load` must target for that same operand.
//
// The constraint and the load target are not the same space, which is why this
// is not `OperandSpaceOf`: `tile.matmul` constrains its operands to `Left` and
// `Right`, but MTE2 fills no L0 buffer, so the bridge loads into `Mat` and
// `InferTileMemorySpace` Phase 2 adds the `Mat -> L0` move. `StagingSpaceForLoad`
// holds that mapping for the whole compiler, so a bridged load and a load
// `InferTileMemorySpace` retargets place the same operand in the same buffer.
//
// Only for operands the bridge actually loads. An operand materialised in place
// -- an accumulator, which nothing but the MAD unit writes -- has no staging
// space at all and takes `OperandSpaceOf` instead.
OperandSpace BridgeSpaceOf(std::initializer_list<std::string_view> op_names, size_t arg_index) {
  const MemorySpace constraint = OperandSpaceOf(op_names, arg_index).Get();
  const auto staged = StagingSpaceForLoad(constraint);
  INTERNAL_CHECK(staged.has_value())
      << "Internal error: a conversion asks to bridge argument " << arg_index << " of " << *op_names.begin()
      << ", which requires " << MemorySpaceToString(constraint)
      << " memory, but no tile.load reaches that space even indirectly. Such an operand has to be "
         "created where it is needed rather than loaded, so its requirement takes OperandSpaceOf.";
  return OperandSpace(*staged);
}

OpConversionRegistry& OpConversionRegistry::GetInstance() {
  static OpConversionRegistry instance;
  return instance;
}

OpConversionRegistry::OpConversionRegistry() {
  RegisterScalarAndUnaryOps();
  RegisterBroadcastAndTransformOps();
  RegisterElementwiseBinaryOps();
  RegisterMemoryOps();
  RegisterMatmulOps();
  RegisterReductionOps();
  RegisterSortOps();
  RegisterGatherOps();
  RegisterPagedGatherOps();
  RegisterScatterOps();
  RegisterCmpOps();
  RegisterDistributedOps();
  RegisterCrossCoreOps();
}

// ============================================================================
// Scalar and unary ops: simple 1:1 tensor → tile name mapping
// ============================================================================

void OpConversionRegistry::RegisterScalarAndUnaryOps() {
  RegisterSimple("tensor.adds", "tile.adds");
  RegisterSimple("tensor.subs", "tile.subs");
  RegisterSimple("tensor.muls", "tile.muls");
  RegisterSimple("tensor.divs", "tile.divs");
  // fmod has no broadcast (row-expand) form, so both the tensor-tensor and
  // tensor-scalar variants are simple 1:1 lowerings.
  RegisterSimple("tensor.fmod", "tile.fmod");
  RegisterSimple("tensor.fmods", "tile.fmods");

  RegisterSimple("tensor.neg", "tile.neg");
  RegisterSimple("tensor.abs", "tile.abs");
  RegisterSimple("tensor.recip", "tile.recip");
  RegisterSimple("tensor.exp", "tile.exp");
  RegisterSimple("tensor.log", "tile.log");
  RegisterSimple("tensor.sin", "tile.sin");
  RegisterSimple("tensor.cos", "tile.cos");
  RegisterSimple("tensor.sqrt", "tile.sqrt");
  // Coefficient slices can inherit a parent pitch which is absent from their
  // logical tensor shape. Finish these conversions after the kernel body has
  // been bridged, when the original on-chip storage and offsets are known.
  for (const std::string name : {"tensor.quant", "tensor.dequant"}) {
    RegisterCustom(name, [name](const auto& args, const auto& kwargs, const Span& span) {
      const auto source = As<TileType>(args[0]->GetType());
      INTERNAL_CHECK_SPAN(source, span) << name << " requires a tile after GM bridging";
      const auto dtype =
          name == "tensor.dequant" ? DataType::FP32 : (args.size() == 3 ? DataType::UINT8 : DataType::INT8);
      TileView view;
      view.valid_shape = GetValidShape(source);
      auto result = std::make_shared<TileType>(source->shape_, dtype, std::nullopt, view, MemorySpace::Vec);
      return ConversionResult{
          std::make_shared<Call>(OpRegistry::GetInstance().GetOp(name), args, kwargs, result, span)};
    });
  }
  RegisterSimple("tensor.cast", "tile.cast");

  // tensor.rsqrt preserves high_precision when lowering to tile.rsqrt.
  // The tmp scratch tile is allocated via tile.create when high_precision=True.
  RegisterCustom(
      "tensor.rsqrt",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 1, span)
            << "tensor.rsqrt conversion expects 1 arg, got " << args.size();
        auto& op_reg = OpRegistry::GetInstance();
        const auto& input = args[0];

        bool high_precision = GetKwargOr<bool>(kwargs, "high_precision", false);
        if (!high_precision) {
          return ConversionResult{op_reg.Create("tile.rsqrt", {input}, span)};
        }

        auto tile_type = As<TileType>(input->GetType());
        INTERNAL_CHECK_SPAN(tile_type, span)
            << "tensor.rsqrt conversion: input must be TileType after memory promotion, got "
            << input->GetType()->TypeName();

        std::vector<StmtPtr> prologue;
        auto tmp_var = AppendScratchTile(&prologue, tile_type, "rsqrt_tmp", span);

        auto rsqrt_call = op_reg.Create("tile.rsqrt", {input, tmp_var}, {{"high_precision", true}}, span);
        return ConversionResult{std::move(prologue), rsqrt_call};
      });

  // Bitwise / shift ops. Type deduction already rejects broadcasting operands
  // (there is no tile.row_expand_and), so every shape that reaches here maps 1:1.
  RegisterSimple("tensor.and", "tile.and");
  RegisterSimple("tensor.ands", "tile.ands");
  RegisterSimple("tensor.or", "tile.or");
  RegisterSimple("tensor.ors", "tile.ors");
  RegisterSimple("tensor.not", "tile.not");
  RegisterSimple("tensor.shl", "tile.shl");
  RegisterSimple("tensor.shls", "tile.shls");
  RegisterSimple("tensor.shr", "tile.shr");
  RegisterSimple("tensor.shrs", "tile.shrs");

  // tensor.xor/xors -> tile.xor/xors(lhs, rhs, tmp). pto.txor/txors need a third
  // scratch operand, which the tile frontend makes the caller supply. Allocate it
  // here so tensor-level authors never see it — same shape of lowering as the
  // high-precision tensor.rsqrt scratch above.
  auto MakeXorConv = [](const std::string& tensor_op, const std::string& tile_op) -> ConversionFunc {
    return [tensor_op, tile_op](const std::vector<ExprPtr>& args,
                                const std::vector<std::pair<std::string, std::any>>& kwargs,
                                const Span& span) -> ConversionResult {
      INTERNAL_CHECK_SPAN(args.size() == 2, span)
          << tensor_op << " -> " << tile_op << " conversion expects 2 args (lhs, rhs), got " << args.size();
      // The scratch tile matches the lhs: tile.xor's dst shape/dtype follow src0,
      // and tile.xors preserves the src element type outright.
      auto tile_type = As<TileType>(args[0]->GetType());
      INTERNAL_CHECK_SPAN(tile_type, span) << tensor_op << " -> " << tile_op
                                           << " conversion: lhs must be TileType after memory promotion, got "
                                           << args[0]->GetType()->TypeName();

      std::vector<StmtPtr> prologue;
      auto tmp_var = AppendScratchTile(&prologue, tile_type, "xor_tmp", span);

      auto xor_call = OpRegistry::GetInstance().Create(tile_op, {args[0], args[1], tmp_var}, span);
      return ConversionResult{std::move(prologue), xor_call};
    };
  };
  RegisterCustom("tensor.xor", MakeXorConv("tensor.xor", "tile.xor"));
  RegisterCustom("tensor.xors", MakeXorConv("tensor.xors", "tile.xors"));
}

// ============================================================================
// Broadcast and transform ops: simple 1:1 name mapping
// ============================================================================

void OpConversionRegistry::RegisterBroadcastAndTransformOps() {
  RegisterSimple("tensor.row_expand_mul", "tile.row_expand_mul");
  RegisterSimple("tensor.row_expand_div", "tile.row_expand_div");
  RegisterSimple("tensor.col_expand_mul", "tile.col_expand_mul");
  RegisterSimple("tensor.col_expand_add", "tile.col_expand_add");
  RegisterSimple("tensor.row_expand", "tile.row_expand");
  RegisterSimple("tensor.row_expand_add", "tile.row_expand_add");
  RegisterSimple("tensor.row_expand_sub", "tile.row_expand_sub");
  RegisterSimple("tensor.col_expand", "tile.col_expand");
  RegisterSimple("tensor.col_expand_sub", "tile.col_expand_sub");
  RegisterSimple("tensor.col_expand_div", "tile.col_expand_div");
  RegisterSimple("tensor.row_expand_max", "tile.row_expand_max");
  RegisterSimple("tensor.row_expand_min", "tile.row_expand_min");
  RegisterSimple("tensor.row_expand_expdif", "tile.row_expand_expdif");
  RegisterSimple("tensor.col_expand_max", "tile.col_expand_max");
  RegisterSimple("tensor.col_expand_min", "tile.col_expand_min");
  RegisterSimple("tensor.col_expand_expdif", "tile.col_expand_expdif");
  RegisterSimple("tensor.expands", "tile.expands");

  RegisterSimple("tensor.reshape", "tile.reshape");
  RegisterSimple("tensor.reinterpret_view", "tile.reinterpret_view");

  // tensor.transpose → tile.transpose(input, axis1, axis2). The pto.ttrans scratch is a pure
  // codegen detail, not a semantic operand: FlattenTileNdTo2D is the sole owner of the
  // *ttrans* scratch (it emits the codegen-ready 4-arg form for both 2D and per-page >2D
  // transposes, before the memory allocator runs), because its shape depends on the
  // 2D-flattening decision that has not been made at conversion time. So the conversion
  // emits no tmp here. Scratch operands that a tile op declares as *required* — pto.txor's
  // third operand, the high-precision pto.trsqrt form — are synthesized here instead, via
  // AppendScratchTile; emitting the op without them would produce invalid IR.
  RegisterCustom(
      "tensor.transpose",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        // The optional 4th tensor-level arg is valid_shape; it has no tile-level equivalent.
        INTERNAL_CHECK_SPAN(args.size() == 3 || args.size() == 4, span)
            << "tensor.transpose conversion expects 3 or 4 args (input, axis1, axis2[, valid_shape]), got "
            << args.size();
        auto& op_reg = OpRegistry::GetInstance();
        const auto& input = args[0];

        INTERNAL_CHECK_SPAN(As<TileType>(input->GetType()), span)
            << "tensor.transpose conversion: input must be TileType after memory promotion, got "
            << input->GetType()->TypeName();

        auto transpose_call = op_reg.Create("tile.transpose", {input, args[1], args[2]}, span);
        return ConversionResult{{}, transpose_call};
      });

  RegisterSimple("tensor.concat", "tile.concat");
  RegisterSimple("tensor.set_validshape", "tile.set_validshape");

  RegisterCustom("tensor.full", [](const auto& args, const auto& kwargs, const Span& span) {
    auto& reg = OpRegistry::GetInstance();
    const auto shape = As<MakeTuple>(args[0]);
    const auto capacity =
        shape ? Fp32ColumnCapacity(shape->elements_, GetKwargOr<DataType>(kwargs, "dtype", DataType::FP32))
              : std::nullopt;
    if (capacity) {
      // TEXPANDS writes row-major tiles. Fill a contiguous, 32-byte-aligned
      // row and transpose its descriptor to expose the original column.
      const auto padded = std::make_shared<ConstInt>(*capacity, DataType::INDEX, span);
      auto dims = MakeShapeTuple({shape->elements_[1], padded}, span);
      auto full = reg.Create("tile.full", {dims, args[1]}, kwargs, span);
      auto row = std::make_shared<Var>("full_row", full->GetType(), span);
      std::vector<StmtPtr> stmts{std::make_shared<AssignStmt>(row, full, span)};
      auto transpose = reg.Create("tile.transpose_view", {row}, span);
      if (IsConstValue(shape->elements_[0], *capacity)) return ConversionResult{std::move(stmts), transpose};
      auto column = std::make_shared<Var>("full_column", transpose->GetType(), span);
      stmts.push_back(std::make_shared<AssignStmt>(column, transpose, span));
      return ConversionResult{std::move(stmts),
                              reg.Create("tile.slice", {column, shape, MakeZeroOffsets(2, span)}, span)};
    }
    return ConversionResult{reg.Create("tile.full", args, kwargs, span)};
  });
  RegisterSimple("tensor.ci", "tile.ci");
  RegisterSimple("tensor.random", "tile.random");
}

// ============================================================================
// Broadcast-aware elementwise binary ops
//
// When both operands have the same shape → tile.{op}
// When one operand is [M,1] (column vector) → tile.row_expand_{op}
// ============================================================================

void OpConversionRegistry::RegisterElementwiseBinaryOps() {
  auto MakeBroadcastBinaryConv = [](const std::string& tile_op, const std::string& row_expand_op,
                                    bool enforce_tdiv_contract = false) -> ConversionFunc {
    return [tile_op, row_expand_op, enforce_tdiv_contract](
               const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
               const Span& span) -> ConversionResult {
      auto& op_reg = OpRegistry::GetInstance();
      std::vector<ExprPtr> converted_args = args;
      std::vector<StmtPtr> prologue;
      std::optional<DataType> promoted_dtype;
      if (enforce_tdiv_contract) {
        INTERNAL_CHECK_SPAN(args.size() == 2, span)
            << "tensor.div conversion expects exactly 2 tile operands, got " << args.size();
        auto lhs_type = As<TileType>(args[0]->GetType());
        auto rhs_type = As<TileType>(args[1]->GetType());
        INTERNAL_CHECK_SPAN(lhs_type && rhs_type, span)
            << "tensor.div conversion requires TileType operands after memory promotion";

        promoted_dtype = PromoteDataTypes(lhs_type->dtype_, rhs_type->dtype_);
        INTERNAL_CHECK_SPAN(promoted_dtype, span)
            << "tensor.div conversion cannot promote " << lhs_type->dtype_.ToString() << " and "
            << rhs_type->dtype_.ToString();

        const std::vector<std::shared_ptr<const TileType>> arg_types = {lhs_type, rhs_type};
        for (size_t i = 0; i < converted_args.size(); ++i) {
          if (arg_types[i]->dtype_ == *promoted_dtype) continue;
          std::vector<std::pair<std::string, std::any>> cast_kwargs = {
              {"target_type", *promoted_dtype},
              {"mode", kCastModeRound},
          };
          auto cast_call = op_reg.Create("tile.cast", {converted_args[i]}, cast_kwargs, span);
          const std::string name = i == 0 ? "div_lhs_cast" : "div_rhs_cast";
          auto cast_var = std::make_shared<Var>(name, cast_call->GetType(), span);
          prologue.push_back(std::make_shared<AssignStmt>(cast_var, cast_call, span));
          converted_args[i] = cast_var;
        }
      }

      auto [wider, narrower] = DetectRowBroadcast(converted_args);
      if (wider >= 0) {
        if (enforce_tdiv_contract) {
          INTERNAL_CHECK_SPAN(wider == 0, span)
              << "tensor.div cannot lower a row-vector lhs broadcast: pto.trowexpanddiv implements only "
                 "matrix / row-vector";
          INTERNAL_CHECK_SPAN(!GetKwargOr<bool>(kwargs, "high_precision", false), span)
              << "tensor.div(high_precision=True) does not support row broadcasting: "
                 "the PTO high-precision row-expand division form requires an explicit tmp tile";
          INTERNAL_CHECK_SPAN(*promoted_dtype == DataType::FP16 || *promoted_dtype == DataType::FP32, span)
              << "tensor.div row broadcasting supports only FP16 or FP32 because the executable "
                 "pto.trowexpanddiv templates are floating-point only";

          auto main_type = As<TileType>(converted_args[wider]->GetType());
          auto row_type = As<TileType>(converted_args[narrower]->GetType());
          INTERNAL_CHECK_SPAN(main_type && row_type, span)
              << "tensor.div row broadcasting requires TileType operands after memory promotion";
          const auto main_valid_shape = GetValidShape(main_type);
          const auto row_valid_shape = GetValidShape(row_type);
          INTERNAL_CHECK_SPAN(main_valid_shape.size() >= 2 && row_valid_shape.size() >= 2, span)
              << "tensor.div row broadcasting requires rank-2 valid regions";
          CHECK_SPAN(
              ProveValidExtentLessEqual(main_valid_shape[main_valid_shape.size() - 2],
                                        row_valid_shape[row_valid_shape.size() - 2]) == ProofResult::kTrue,
              span)
              << "tensor.div row broadcasting requires the divisor valid rows to cover the dividend, but "
                 "got dividend valid_shape "
              << FormatShape(main_valid_shape) << " and divisor valid_shape " << FormatShape(row_valid_shape);
          const auto one = std::make_shared<ConstInt>(1, DataType::INDEX, span);
          CHECK_SPAN(
              ProveValidExtentEqual(row_valid_shape[row_valid_shape.size() - 1], one) == ProofResult::kTrue,
              span)
              << "tensor.div row broadcasting requires the divisor's first column to be valid, but got "
                 "valid_shape "
              << FormatShape(row_valid_shape);
        }
        auto row_expand_call =
            op_reg.Create(row_expand_op, {converted_args[wider], converted_args[narrower]}, span);
        return ConversionResult{std::move(prologue), row_expand_call};
      }

      if (enforce_tdiv_contract) {
        auto div_call = kwargs.empty() ? op_reg.Create(tile_op, converted_args, span)
                                       : op_reg.Create(tile_op, converted_args, kwargs, span);
        return ConversionResult{std::move(prologue), div_call};
      }

      if (kwargs.empty()) {
        return ConversionResult{op_reg.Create(tile_op, args, span)};
      }
      return ConversionResult{op_reg.Create(tile_op, args, kwargs, span)};
    };
  };

  RegisterCustom("tensor.add", MakeBroadcastBinaryConv("tile.add", "tile.row_expand_add"));
  RegisterCustom("tensor.sub", MakeBroadcastBinaryConv("tile.sub", "tile.row_expand_sub"));
  RegisterCustom("tensor.mul", ConvertTensorMul);
  RegisterCustom("tensor.div", MakeBroadcastBinaryConv("tile.div", "tile.row_expand_div", true));
  // tensor.maximum/minimum dispatch by rhs type:
  //   tensor rhs → tile.maximum/minimum
  //   scalar rhs → tile.maximums/minimums
  // There is no tensor.maximums/minimums front-end op — the unified tensor op
  // is rewritten here based on the rhs operand type.
  auto MakeMinMaxConv = [](const std::string& tile_op, const std::string& tile_scalar_op) -> ConversionFunc {
    return [tile_op, tile_scalar_op](const std::vector<ExprPtr>& args,
                                     const std::vector<std::pair<std::string, std::any>>& kwargs,
                                     const Span& span) -> ConversionResult {
      INTERNAL_CHECK_SPAN(args.size() == 2, span)
          << "tensor.maximum/minimum conversion expects 2 args, got " << args.size();
      auto& op_reg = OpRegistry::GetInstance();
      const std::string& chosen = As<ScalarType>(args[1]->GetType()) ? tile_scalar_op : tile_op;
      if (kwargs.empty()) {
        return ConversionResult{op_reg.Create(chosen, args, span)};
      }
      return ConversionResult{op_reg.Create(chosen, args, kwargs, span)};
    };
  };
  RegisterCustom("tensor.maximum", MakeMinMaxConv("tile.maximum", "tile.maximums"));
  RegisterCustom("tensor.minimum", MakeMinMaxConv("tile.minimum", "tile.minimums"));

  // Partial-combine ops have no broadcast (row-expand) or scalar form, so each
  // is a simple 1:1 lowering.
  RegisterSimple("tensor.part_add", "tile.part_add");
  RegisterSimple("tensor.part_mul", "tile.part_mul");
  RegisterSimple("tensor.part_max", "tile.part_max");
  RegisterSimple("tensor.part_min", "tile.part_min");
}

// ============================================================================
// Memory ops: slice, assemble, create, fillpad, scatter_update, read, write
// ============================================================================

void OpConversionRegistry::RegisterMemoryOps() {
  // tensor.slice → tile.load (gm_tensor) or tile.slice (local_tensor)
  RegisterCustom(
      "tensor.slice",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() >= 3 && args.size() <= 5, span)
            << "tensor.slice conversion expects 3-5 args "
               "(tensor, shape, offset[, valid_shape[, drop_dims]])";
        auto& op_reg = OpRegistry::GetInstance();
        const auto& input = args[0];
        const auto& shape = args[1];
        const auto& offset = args[2];
        auto shape_type = As<TupleType>(shape->GetType());
        INTERNAL_CHECK_SPAN(shape_type, span) << "tensor.slice shape must be a tuple";
        auto full_shape = ExtractTupleElements(shape, shape_type->types_.size());
        auto offset_type = As<TupleType>(offset->GetType());
        INTERNAL_CHECK_SPAN(offset_type, span) << "tensor.slice offset must be a tuple";
        auto offsets = ExtractTupleElements(offset, offset_type->types_.size());
        auto drop_dims =
            ParseSliceDropDims(args.size() == 5 ? args[4] : nullptr, full_shape, "tensor.slice conversion");
        CHECK_SPAN(drop_dims.size() < full_shape.size(), span)
            << "tensor.slice conversion does not support rank-0 tiles; keep one unit axis or use "
               "tensor.read for a scalar result";
        auto reduced_shape = MakeShapeTuple(ApplyDropDims(full_shape, drop_dims), span);

        auto apply_drop_dims = [&](const ExprPtr& value) -> ConversionResult {
          if (drop_dims.empty()) return ConversionResult{value};
          auto loaded_var = std::make_shared<Var>("slice_load", value->GetType(), span);
          std::vector<StmtPtr> prologue = {std::make_shared<AssignStmt>(loaded_var, value, span)};
          auto reshape_call = op_reg.Create("tile.reshape", {loaded_var, reduced_shape}, {}, span);
          return ConversionResult{std::move(prologue), reshape_call};
        };

        // Extract pad_value kwarg (if any) to forward to the emitted tile.slice.
        std::vector<std::pair<std::string, std::any>> forward_kwargs;
        for (const auto& kv : kwargs) {
          if (kv.first == "pad_value") {
            forward_kwargs.push_back(kv);
            break;
          }
        }

        // ``AsTensorTypeLike`` matches both ``TensorType`` and
        // ``DistributedTensorType`` (issue #1694): inside an InCore scope a
        // window is just this rank's local GM, so slicing it lowers to a
        // ``tile.load`` exactly like a plain tensor slice. The exact-kind
        // ``As<TensorType>`` would miss the window and trip the unreachable
        // guard below.
        auto tensor_type = AsTensorTypeLike(input->GetType());
        auto tile_type = As<TileType>(input->GetType());

        if (tensor_type) {
          // The tile.load path does not currently accept pad_value. If the user set
          // pad_value on a tensor.slice over a TensorType input, the pad intent is
          // lost here — a follow-up tile.fillpad is the workaround until tile.load
          // grows its own pad_value kwarg.
          std::vector<ExprPtr> requested_valid;
          if (args.size() >= 4) {
            auto valid_shape_tuple = As<MakeTuple>(args[3]);
            INTERNAL_CHECK_SPAN(valid_shape_tuple, span)
                << "tensor.slice valid_shape must be a MakeTuple during conversion";
            requested_valid = valid_shape_tuple->elements_;
          }
          auto valid_shape = MakeShapeTuple(
              InferTensorSliceFullValidShape(*tensor_type, full_shape, offsets, requested_valid,
                                             GetKwargOr<bool>(kwargs, "clamp", false), span),
              span);
          std::vector<std::pair<std::string, std::any>> load_kwargs = {{"target_memory", MemorySpace::Vec}};
          auto load_call = op_reg.Create("tile.load", {input, offset, shape, valid_shape}, load_kwargs, span);
          return apply_drop_dims(load_call);
        }

        if (tile_type) {
          // tile.slice natively understands valid_shape and drop_dims. Keep the
          // full-rank window operands intact so it can validate against the
          // source tile before reducing the result rank.
          auto slice_call = op_reg.Create("tile.slice", args, forward_kwargs, span);
          return ConversionResult{slice_call};
        }

        INTERNAL_UNREACHABLE_SPAN(span)
            << "tensor.slice conversion: unexpected input type: " << input->GetType()->TypeName();
        return ConversionResult{nullptr};  // unreachable
      });

  // tensor.assemble → tile.store or tile.assemble depending on types
  RegisterCustom(
      "tensor.assemble",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 3, span)
            << "tensor.assemble conversion expects 3 args (target, source, offset)";
        auto& op_reg = OpRegistry::GetInstance();

        const auto& target = args[0];
        const auto& source = args[1];
        const auto& offset = args[2];

        // ``AsTensorTypeLike`` matches a ``DistributedTensorType`` window the
        // same way it does a plain tensor (issue #1694): a slice-assign whose
        // target is a local window must lower to ``tile.store`` into that
        // window, not fall through to the unconverted fallback (which the
        // InCore verifier then rejects).
        auto source_tile_type = As<TileType>(source->GetType());
        auto target_tensor_type = AsTensorTypeLike(target->GetType());
        auto target_tile_type = As<TileType>(target->GetType());

        // Optional atomic-add combine mode. Valid only on the GM-store path
        // (tile source + tensor target) — a tile-to-tile assemble has no
        // global-memory destination to atomically accumulate into.
        int atomic = GetKwargOr<int>(kwargs, "atomic", static_cast<int>(AtomicType::kNone));
        const bool atomic_add = atomic == static_cast<int>(AtomicType::kAdd);
        constexpr const char* kAtomicTileToTileMsg =
            "tensor.assemble with atomic=AtomicType.Add requires a global-memory destination "
            "(a function output tensor), but this assemble targets an on-chip tile";

        if (source_tile_type && target_tensor_type) {
          if (atomic_add) {
            std::vector<std::pair<std::string, std::any>> store_kw = {{"atomic", atomic}};
            return ConversionResult{op_reg.Create("tile.store", {source, offset, target}, store_kw, span)};
          }
          return ConversionResult{op_reg.Create("tile.store", {source, offset, target}, span)};
        }

        if (source_tile_type && target_tile_type) {
          CHECK_SPAN(!atomic_add, span) << kAtomicTileToTileMsg;
          auto assemble_call = op_reg.Create("tile.assemble", {target, source, offset}, span);
          return ConversionResult{assemble_call};
        }

        if (target_tile_type && !source_tile_type) {
          CHECK_SPAN(!atomic_add, span) << kAtomicTileToTileMsg;
          // A window (DistributedTensorType) source stages into the tile target
          // through the same local tile.load path as a plain tensor (issue #1694).
          auto source_tensor_type = AsTensorTypeLike(source->GetType());
          INTERNAL_CHECK_SPAN(source_tensor_type, span)
              << "tensor.assemble: source must be TensorType, DistributedTensorType or TileType, but got "
              << source->GetType()->TypeName();
          std::vector<StmtPtr> prologue;
          auto offsets_load = MakeZeroOffsets(source_tensor_type->shape_.size(), span);
          auto shapes = MakeShapeTuple(source_tensor_type->shape_, span);
          std::vector<std::pair<std::string, std::any>> load_kw = {{"target_memory", MemorySpace::Vec}};
          auto load_call = op_reg.Create("tile.load", {source, offsets_load, shapes, shapes}, load_kw, span);
          auto source_tile_var = std::make_shared<Var>("assemble_src", load_call->GetType(), span);
          prologue.push_back(std::make_shared<AssignStmt>(source_tile_var, load_call, span));

          auto assemble_call = op_reg.Create("tile.assemble", {target, source_tile_var, offset}, span);
          return ConversionResult{std::move(prologue), assemble_call};
        }

        // Neither target nor source is a tile: the assemble stays a tensor-level op,
        // so there is no store to carry the atomic combine and the kwarg would be
        // forwarded to a node that has no consumer for it. Same user-facing
        // limitation as the orchestration-level guard in HandleTensorAssembleAssign.
        CHECK_SPAN(!atomic_add, span)
            << "tensor.assemble with atomic=AtomicType.Add requires a tile source stored into a "
               "global-memory target: the source must be an on-chip compute result (the split-K "
               "partial product), not a plain tensor. This assemble copies one tensor into "
               "another, so there is no store to carry the atomic combine.";

        if (kwargs.empty()) {
          return ConversionResult{op_reg.Create("tensor.assemble", args, span)};
        }
        return ConversionResult{op_reg.Create("tensor.assemble", args, kwargs, span)};
      });

  // tensor.scatter_update → tile.scatter (whole-row scatter via flat indices).
  //   input [m, d], index [b, s] (row numbers), src [b*s, d]: input[index.flat[k]] = src[k].
  //   pto.tscatter writes per-element: dst.flat[flat_idx[k, c]] = src[k, c], so each src
  //   row k is written whole into dst row index.flat[k] when flat_idx[k, c] = index.flat[k]*d + c.
  //   Build flat_idx = ci([n,d]) + (index.flat - k)*d, where ci[k,c]=k*d+c, then reconstruct the
  //   DPS row-preserve with the same zeroed-scatter + mask + select blend as tensor.scatter.
  // Where each bridged operand lands in the lowering below: `input` is the
  // else-operand of the DPS preserve blend, `index` is expanded into the flat
  // index tile the scatter addresses with, and `src` is the scatter source.
  std::unordered_map<size_t, InputSpaceReq> scatter_update_input_reqs = {
      {0, {BridgeSpaceOf({"tile.sel"}, 2), std::nullopt}},
      {1, {BridgeSpaceOf({"tile.scatter"}, 2), std::nullopt}},
      {2, {BridgeSpaceOf({"tile.scatter"}, 1), std::nullopt}},
  };
  auto scatter_update_conv = [](const std::vector<ExprPtr>& args,
                                const std::vector<std::pair<std::string, std::any>>& kwargs,
                                const Span& span) -> ConversionResult {
    INTERNAL_CHECK_SPAN(args.size() == 3, span)
        << "tensor.scatter_update conversion expects 3 args (input, index, src)";
    auto& op_reg = OpRegistry::GetInstance();
    auto input_tile = As<TileType>(args[0]->GetType());
    auto idx_tile = As<TileType>(args[1]->GetType());
    auto src_tile = As<TileType>(args[2]->GetType());
    INTERNAL_CHECK_SPAN(input_tile && idx_tile && src_tile, span)
        << "tensor.scatter_update conversion: input/index/src must be Vec tiles after bridge";
    // 4D input/src is accepted by the op's type deduction but not yet lowered, so a 4D call
    // type-checks and would otherwise hit an internal error here — surface it as a user error.
    CHECK_SPAN(input_tile->shape_.size() == 2 && src_tile->shape_.size() == 2, span)
        << "scatter_update: only 2D input/src is currently supported in lowering, got input rank "
        << input_tile->shape_.size() << " and src rank " << src_tile->shape_.size();
    auto src_rows = As<ConstInt>(src_tile->shape_[0]);
    auto idx_b = As<ConstInt>(idx_tile->shape_[0]);
    auto idx_s = As<ConstInt>(idx_tile->shape_[1]);
    auto dst_rows = As<ConstInt>(input_tile->shape_[0]);
    auto dst_cols = As<ConstInt>(input_tile->shape_[1]);
    INTERNAL_CHECK_SPAN(src_rows && idx_b && idx_s && dst_rows && dst_cols, span)
        << "tensor.scatter_update conversion requires static shapes for index expansion";
    const int64_t n = src_rows->value_;  // b*s flattened scatter rows
    // src rows must equal the flattened index size, since each src row k is written whole
    // into dst[index.flat[k]] and flat_idx is built over the [n, d] template (n = b * s).
    INTERNAL_CHECK_SPAN(n == idx_b->value_ * idx_s->value_, span)
        << "tensor.scatter_update conversion: src rows (" << n
        << ") must match index size (b * s = " << idx_b->value_ * idx_s->value_ << ")";
    const int64_t d = dst_cols->value_;  // feature width (= src cols)
    const int64_t m = dst_rows->value_;
    const DataType dt = input_tile->dtype_;
    // pto.tscatter requires the index element size to match dst (4B→i32, 2/1B→i16).
    const DataType idx_dtype =
        (static_cast<int>(dt.GetBit()) / 8 == 4) ? DataType(DataType::INT32) : DataType(DataType::INT16);
    // For 2-byte dst the tscatter index is i16, so the largest flat destination index
    // (m*d - 1) must fit in i16; otherwise it silently overflows and scatters to wrong rows.
    if (idx_dtype == DataType(DataType::INT16)) {
      CHECK_SPAN(m * d <= 32767, span) << "scatter_update: " << dt.ToString() << " dst has m*d = " << m * d
                                       << " elements, exceeding the i16 flat-index limit (32767); "
                                       << "reduce dst rows*cols or use a 4-byte dtype";
    }
    // Build the flat-index math entirely in i32, then narrow only the finished [n, d] flat_idx
    // to idx_dtype. Every intermediate tile stays in the canonical i32 layout — identical to
    // the FP32 path — which avoids narrowing a small/odd-shaped tile: the i32 [b, s] index has
    // a 32-byte-aligned row (cols * 4), whereas a 2-byte [b, s] tile (cols * 2) does not. The
    // final flat_idx is row-major [n, d] with a 32-byte-aligned row, so casting it to i16 is
    // alignment-legal.
    const DataType compute_dtype(DataType::INT32);

    auto make_idx = [&](int64_t v) -> ExprPtr {
      return std::make_shared<ConstInt>(v, DataType::INDEX, span);
    };
    auto make_cd = [&](int64_t v) -> ExprPtr { return std::make_shared<ConstInt>(v, compute_dtype, span); };
    ExprPtr one = make_idx(1);
    std::vector<std::pair<std::string, std::any>> ci_kw = {{"dtype", compute_dtype}, {"descending", false}};
    std::vector<StmtPtr> prologue;
    auto emit = [&](const std::string& name_op, const std::vector<ExprPtr>& a,
                    const std::vector<std::pair<std::string, std::any>>& kw,
                    const std::string& nm) -> VarPtr {
      auto call = kw.empty() ? op_reg.Create(name_op, a, span) : op_reg.Create(name_op, a, kw, span);
      auto var = std::make_shared<Var>(nm, call->GetType(), span);
      prologue.push_back(std::make_shared<AssignStmt>(var, call, span));
      return var;
    };
    // col_nd[k, c] = c: column arange [1, d] expanded across n rows (tile.ci needs a
    // single-row source, so build [1, d] then col_expand into the [n, d] template).
    auto col_ar = emit("tile.ci", {make_cd(0), MakeShapeTuple({one, make_idx(d)}, span)}, ci_kw, "su_col");
    auto tmpl = emit("tile.full", {MakeShapeTuple({make_idx(n), make_idx(d)}, span), make_cd(0)},
                     {{"dtype", compute_dtype}}, "su_tmpl");
    auto col_nd = emit("tile.col_expand", {tmpl, col_ar}, {}, "su_col_nd");
    // row_base[k] = index.flat[k] * d, broadcast across cols; flat_idx = index.flat[k]*d + c.
    ExprPtr idx_src = args[1];
    if (idx_tile->dtype_ != compute_dtype) {
      idx_src = emit("tile.cast", {idx_src}, {{"target_type", compute_dtype}, {"mode", kCastModeNone}},
                     "su_idx_i32");
    }
    auto idx_flat =
        emit("tile.reshape", {idx_src, MakeShapeTuple({make_idx(n), one}, span)}, {}, "su_idx_flat");
    auto row_base = emit("tile.muls", {idx_flat, make_cd(d)}, {}, "su_row_base");
    auto flat_idx = emit("tile.row_expand_add", {col_nd, row_base}, {}, "su_flat_idx");
    // Narrow the finished row-major [n, d] flat indices to the tscatter-required width.
    if (idx_dtype != compute_dtype) {
      flat_idx = emit("tile.cast", {flat_idx}, {{"target_type", idx_dtype}, {"mode", kCastModeNone}},
                      "su_flat_idx_cast");
    }

    const int dt_bytes = static_cast<int>(dt.GetBit()) / 8;
    const DataType mask_dt = (dt_bytes == 4)   ? DataType(DataType::FP32)
                             : (dt_bytes == 2) ? DataType(DataType::FP16)
                                               : DataType(DataType::INT8);
    auto make_full = [&](const DataType& f, int64_t r, int64_t c, double v, const std::string& nm) -> VarPtr {
      ExprPtr val = f.IsFloat() ? ExprPtr(std::make_shared<ConstFloat>(v, f, span))
                                : ExprPtr(std::make_shared<ConstInt>(static_cast<int64_t>(v), f, span));
      return emit("tile.full", {MakeShapeTuple({make_idx(r), make_idx(c)}, span), val}, {{"dtype", f}}, nm);
    };
    auto scattered =
        emit("tile.scatter", {make_full(dt, m, d, 0.0, "su_v0"), args[2], flat_idx}, {}, "su_vals");
    auto mask =
        emit("tile.scatter",
             {make_full(mask_dt, m, d, 0.0, "su_m0"), make_full(mask_dt, n, d, 1.0, "su_ones"), flat_idx}, {},
             "su_mask");
    ExprPtr zero_s = mask_dt.IsFloat() ? ExprPtr(std::make_shared<ConstFloat>(0.0, mask_dt, span))
                                       : ExprPtr(std::make_shared<ConstInt>(0, mask_dt, span));
    auto pred = emit("tile.cmps", {mask, zero_s}, {{"cmp_type", 1}}, "su_pred");
    const auto tsel_scratch = tile_conversion_utils::TselScratchSpec();
    auto tmp = emit("tile.create", {MakeShapeTuple({one, make_idx(tsel_scratch.cols)}, span)},
                    {{"dtype", tsel_scratch.dtype}, {"target_memory", MemorySpace::Vec}}, "su_tmp");
    auto out = op_reg.Create("tile.sel", {pred, scattered, args[0], tmp}, span);
    return ConversionResult{std::move(prologue), out};
  };
  // Both the tensor entry and the DSL tile.scatter_update op expand to tile.scatter.
  RegisterCustom("tensor.scatter_update", scatter_update_conv,
                 std::unordered_map<size_t, InputSpaceReq>(scatter_update_input_reqs));
  RegisterCustom("tile.scatter_update", scatter_update_conv, std::move(scatter_update_input_reqs));

  // tensor.create → tile.create with static buffer size validation
  RegisterCustom(
      "tensor.create",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 1, span) << "tensor.create conversion expects 1 arg (shape)";
        auto& op_reg = OpRegistry::GetInstance();

        // No target_memory: `tensor.create` says nothing about where the tile
        // must live, and this conversion has no consumer context to derive it
        // from. Stamping Vec here would be an invention, and a load-bearing one
        // -- a matmul accumulator allocated with `pl.create_tensor` would arrive
        // at `tile.matmul_acc` in Vec, violating the op's declared Acc operand
        // constraint. Leaving the space unset lets InferTileMemorySpace (pass 20)
        // place the tile from actual consumer demand, which resolves the
        // accumulator to Acc and every vector-fed tile to Vec as before.
        std::vector<std::pair<std::string, std::any>> new_kwargs;
        for (const auto& [key, value] : kwargs) {
          if (key == "dtype") {
            new_kwargs.emplace_back(key, value);
          }
        }

        auto shape_tuple = As<MakeTuple>(args[0]);
        DataType dtype = GetKwargOr<DataType>(kwargs, "dtype", DataType::FP32);
        if (shape_tuple && backend::BackendConfig::IsConfigured()) {
          int64_t total_elements = 1;
          bool all_const = true;
          for (const auto& dim : shape_tuple->elements_) {
            if (auto c = As<ConstInt>(dim)) {
              total_elements *= c->value_;
            } else {
              all_const = false;
              break;
            }
          }
          if (all_const) {
            auto tile_bytes = storage_size::StaticStorageBytes(static_cast<uint64_t>(total_elements), dtype);
            const auto* be = backend::GetBackend();
            if (be && tile_bytes.has_value()) {
              // The destination space is not decided yet (see above), so size the
              // tile against the largest on-chip buffer: anything over that cannot
              // fit anywhere and is worth catching early. The exact per-space check
              // belongs to AllocateMemoryAddr (pass 37), once the space is known.
              uint64_t mem_size = 0;
              for (MemorySpace space : {MemorySpace::Vec, MemorySpace::Mat, MemorySpace::Acc}) {
                mem_size = std::max(mem_size, be->GetMemSize(space));
              }
              INTERNAL_CHECK_SPAN(mem_size == 0 || *tile_bytes <= mem_size, span)
                  << "tensor.create: tile size (" << *tile_bytes
                  << " bytes) exceeds the largest on-chip buffer capacity (" << mem_size << " bytes) at "
                  << span.to_string();
            }
          }
        }

        auto create_call = op_reg.Create("tile.create", args, new_kwargs, span);
        return ConversionResult{create_call};
      });

  // tensor.fillpad → tile.fillpad (with auto-load for TensorType inputs)
  RegisterCustom(
      "tensor.fillpad",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 1, span) << "tensor.fillpad conversion expects 1 arg (input)";
        auto& op_reg = OpRegistry::GetInstance();
        const auto& input = args[0];

        if (auto tile = As<TileType>(input->GetType())) {
          const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
          const auto capacity = Fp32ColumnCapacity(tile->shape_, tile->dtype_);
          // A fully valid sub-block slice has no padding to fill and no standalone
          // native descriptor. Keep reading the view backed by its aligned parent.
          if (capacity && !IsConstValue(tile->shape_[0], *capacity) &&
              tile_view_semantics::ShapeExprListsEquivalent(tile->shape_, GetValidShape(tile))) {
            return ConversionResult{input};
          }
          if (capacity && TileLayoutSpec::From(view).IsDN()) {
            // TFILLPAD uses physical columns as its vector row stride. A contiguous column
            // has the same bytes as one row, which keeps every vector address block-aligned.
            auto transpose = op_reg.Create("tile.transpose_view", {input}, span);
            auto row = std::make_shared<Var>("fillpad_row", transpose->GetType(), span);
            auto fill = op_reg.Create("tile.fillpad", {row}, kwargs, span);
            auto filled = std::make_shared<Var>("filled_row", fill->GetType(), span);
            return ConversionResult{{std::make_shared<AssignStmt>(row, transpose, span),
                                     std::make_shared<AssignStmt>(filled, fill, span)},
                                    op_reg.Create("tile.transpose_view", {filled}, span)};
          }
          return ConversionResult{op_reg.Create("tile.fillpad", {input}, kwargs, span)};
        }

        auto tensor_type = As<TensorType>(input->GetType());
        INTERNAL_CHECK_SPAN(tensor_type, span)
            << "tensor.fillpad conversion: input must be TensorType or TileType, got "
            << input->GetType()->TypeName();

        auto offsets = MakeZeroOffsets(tensor_type->shape_.size(), span);
        auto shapes = MakeShapeTuple(tensor_type->shape_, span);

        std::vector<ExprPtr> logical_valid_shape = tensor_type->shape_;
        if (tensor_type->tensor_view_.has_value() && !tensor_type->tensor_view_->valid_shape.empty()) {
          logical_valid_shape = tensor_type->tensor_view_->valid_shape;
        }
        auto valid_shape = MakeShapeTuple(logical_valid_shape, span);

        std::vector<std::pair<std::string, std::any>> load_kwargs = {{"target_memory", MemorySpace::Vec}};
        auto load_call = op_reg.Create("tile.load", {input, offsets, shapes, valid_shape}, load_kwargs, span);
        auto load_var = std::make_shared<Var>("fillpad_src", load_call->GetType(), span);

        std::vector<StmtPtr> prologue;
        prologue.push_back(std::make_shared<AssignStmt>(load_var, load_call, span));

        ExprPtr fillpad_call;
        if (kwargs.empty()) {
          fillpad_call = op_reg.Create("tile.fillpad", {load_var}, span);
        } else {
          fillpad_call = op_reg.Create("tile.fillpad", {load_var}, kwargs, span);
        }
        return ConversionResult{std::move(prologue), fillpad_call};
      });

  // tensor.fillpad_expand → tile.fillpad_expand (with auto-load for TensorType inputs).
  // args[0] = source (tensor or tile), args[1] = destination shape tuple.
  RegisterCustom(
      "tensor.fillpad_expand",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 2, span)
            << "tensor.fillpad_expand conversion expects 2 args (input, shape)";
        auto& op_reg = OpRegistry::GetInstance();
        const auto& input = args[0];
        const auto& shape = args[1];

        if (As<TileType>(input->GetType())) {
          return ConversionResult{op_reg.Create("tile.fillpad_expand", {input, shape}, kwargs, span)};
        }

        auto tensor_type = As<TensorType>(input->GetType());
        INTERNAL_CHECK_SPAN(tensor_type, span)
            << "tensor.fillpad_expand conversion: input must be TensorType or TileType, got "
            << input->GetType()->TypeName();

        // Load the (smaller) source tensor into a tile carrying its valid region.
        auto offsets = MakeZeroOffsets(tensor_type->shape_.size(), span);
        auto shapes = MakeShapeTuple(tensor_type->shape_, span);
        std::vector<ExprPtr> logical_valid_shape = tensor_type->shape_;
        if (tensor_type->tensor_view_.has_value() && !tensor_type->tensor_view_->valid_shape.empty()) {
          logical_valid_shape = tensor_type->tensor_view_->valid_shape;
        }
        auto valid_shape = MakeShapeTuple(logical_valid_shape, span);

        std::vector<std::pair<std::string, std::any>> load_kwargs = {{"target_memory", MemorySpace::Vec}};
        auto load_call = op_reg.Create("tile.load", {input, offsets, shapes, valid_shape}, load_kwargs, span);
        auto load_var = std::make_shared<Var>("fillpad_expand_src", load_call->GetType(), span);

        std::vector<StmtPtr> prologue;
        prologue.push_back(std::make_shared<AssignStmt>(load_var, load_call, span));

        auto expand_call = op_reg.Create("tile.fillpad_expand", {load_var, shape}, kwargs, span);
        return ConversionResult{std::move(prologue), expand_call};
      });

  // tensor.read → tensor.read (gm_tensor) or tile.read (local_tensor)
  // ``AsTensorTypeLike`` matches both ``TensorType`` and ``DistributedTensorType``
  // (a window-bound TensorType subclass). Distributed-tensor reads on the
  // local rank's slice have identical semantics to a plain GM read — they
  // ride the same lowered ``tensor.read`` op.
  RegisterCustom(
      "tensor.read",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 2, span)
            << "tensor.read conversion expects 2 args (tensor, indices)";
        auto& op_reg = OpRegistry::GetInstance();
        const auto& input = args[0];

        if (AsTensorTypeLike(input->GetType())) {
          if (kwargs.empty()) {
            return ConversionResult{op_reg.Create("tensor.read", args, span)};
          }
          return ConversionResult{op_reg.Create("tensor.read", args, kwargs, span)};
        }

        if (As<TileType>(input->GetType())) {
          CHECK_SPAN(GetIntKwarg(kwargs, "cache", 0) != static_cast<int>(CachePolicy::kDCacheBypass), span)
              << "Scalar DCache bypass requires a GM tensor";
          return ConversionResult{op_reg.Create("tile.read", args, span)};
        }

        INTERNAL_UNREACHABLE_SPAN(span)
            << "tensor.read conversion: unexpected input type: " << input->GetType()->TypeName();
        return ConversionResult{nullptr};  // unreachable
      });

  // tensor.write → tensor.write (gm_tensor) or tile.write (local_tensor)
  // See tensor.read above for the ``AsTensorTypeLike`` rationale.
  RegisterCustom(
      "tensor.write",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 3, span)
            << "tensor.write conversion expects 3 args (tensor, indices, value)";
        auto& op_reg = OpRegistry::GetInstance();
        const auto& dest = args[0];

        if (AsTensorTypeLike(dest->GetType())) {
          if (kwargs.empty()) {
            return ConversionResult{op_reg.Create("tensor.write", args, span)};
          }
          return ConversionResult{op_reg.Create("tensor.write", args, kwargs, span)};
        }

        if (As<TileType>(dest->GetType())) {
          CHECK_SPAN(GetIntKwarg(kwargs, "cache", 0) != static_cast<int>(CachePolicy::kDCacheBypass), span)
              << "Scalar DCache bypass requires a GM tensor";
          return ConversionResult{op_reg.Create("tile.write", args, span)};
        }

        INTERNAL_UNREACHABLE_SPAN(span)
            << "tensor.write conversion: unexpected input type: " << dest->GetType()->TypeName();
        return ConversionResult{nullptr};  // unreachable
      });

  // SPMD block-identity queries: tensor-scope aliases lower 1:1 to tile.* form.
  RegisterSimple("tensor.get_block_idx", "tile.get_block_idx");
  RegisterSimple("tensor.get_subblock_idx", "tile.get_subblock_idx");
  RegisterSimple("tensor.get_block_num", "tile.get_block_num");

  RegisterCustom(
      "tensor.expand_clone",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 2, span)
            << "tensor.expand_clone conversion expects 2 args (input, target)";

        auto& op_reg = OpRegistry::GetInstance();
        const auto& input = args[0];
        const auto& target = args[1];

        auto input_tensor_type = As<TensorType>(input->GetType());
        INTERNAL_CHECK_SPAN(input_tensor_type, span)
            << "tensor.expand_clone conversion: input must be TensorType, but got "
            << input->GetType()->TypeName();

        auto target_tensor_type = As<TensorType>(target->GetType());
        INTERNAL_CHECK_SPAN(target_tensor_type, span)
            << "tensor.expand_clone conversion: target must be TensorType, but got "
            << target->GetType()->TypeName();

        const auto& input_shape = input_tensor_type->shape_;
        const auto& target_shape = target_tensor_type->shape_;

        INTERNAL_CHECK_SPAN(input_shape.size() == 3, span)
            << "tensor.expand_clone conversion: input rank must be 3, but got " << input_shape.size();
        INTERNAL_CHECK_SPAN(target_shape.size() == input_shape.size(), span)
            << "tensor.expand_clone conversion: input rank (" << input_shape.size()
            << ") must match target rank (" << target_shape.size() << ")";

        int broadcast_dim = -1;
        for (size_t i = 0; i < input_shape.size(); ++i) {
          if (DimensionsEqual(input_shape[i], target_shape[i])) {
            continue;
          }
          auto input_const = GetConstantDimension(input_shape[i]);
          INTERNAL_CHECK_SPAN(input_const && *input_const == 1, span)
              << "tensor.expand_clone conversion requires input dim " << i
              << " to be 1 for broadcasting, but got " << PythonPrint(input_shape[i]);
          INTERNAL_CHECK_SPAN(broadcast_dim < 0, span)
              << "tensor.expand_clone conversion allows broadcasting in at most one dimension";
          broadcast_dim = static_cast<int>(i);
        }

        std::vector<StmtPtr> prologue;

        auto make_index_const = [&](int64_t value) -> ExprPtr {
          return std::make_shared<ConstInt>(value, DataType::INDEX, span);
        };

        auto make_tuple = [&](std::vector<ExprPtr> elems) -> ExprPtr {
          return std::make_shared<MakeTuple>(std::move(elems), span);
        };

        auto load_tensor_tile = [&](const ExprPtr& tensor, const ExprPtr& offsets,
                                    const std::vector<ExprPtr>& shape,
                                    const std::vector<ExprPtr>& logical_valid_shape,
                                    const std::string& name_hint, std::vector<StmtPtr>& stmts) -> ExprPtr {
          auto shapes = MakeShapeTuple(shape, span);
          auto valid_shape = MakeShapeTuple(logical_valid_shape, span);
          std::vector<std::pair<std::string, std::any>> load_kwargs = {{"target_memory", MemorySpace::Vec}};
          auto load_call =
              op_reg.Create("tile.load", {tensor, offsets, shapes, valid_shape}, load_kwargs, span);
          auto load_var = std::make_shared<Var>(name_hint, load_call->GetType(), span);
          stmts.push_back(std::make_shared<AssignStmt>(load_var, load_call, span));
          return load_var;
        };

        DataType input_dtype = input_tensor_type->dtype_;

        std::vector<ExprPtr> input_valid_shape = input_shape;
        if (input_tensor_type && input_tensor_type->tensor_view_.has_value() &&
            !input_tensor_type->tensor_view_->valid_shape.empty()) {
          input_valid_shape = input_tensor_type->tensor_view_->valid_shape;
        }

        ExprPtr zero = make_index_const(0);
        ExprPtr one = make_index_const(1);

        if (broadcast_dim < 0) {
          ExprPtr input_tile = input;
          auto offsets = MakeZeroOffsets(input_shape.size(), span);
          input_tile = load_tensor_tile(input, offsets, input_shape, input_valid_shape, "expand_clone_input",
                                        prologue);
          auto store_call = op_reg.Create("tile.store", {input_tile, offsets, target}, span);
          return ConversionResult{std::move(prologue), store_call};
        }

        if (broadcast_dim == 0) {
          ExprPtr input_tile = input;
          auto offsets = MakeZeroOffsets(input_tensor_type->shape_.size(), span);
          input_tile = load_tensor_tile(input, offsets, input_shape, input_valid_shape, "expand_clone_input",
                                        prologue);

          auto loop_var = std::make_shared<Var>("i", std::make_shared<ScalarType>(DataType::INDEX), span);
          auto iter_arg = std::make_shared<IterArg>("expand_clone_acc", target_tensor_type, target, span);
          auto return_var = std::make_shared<Var>("expand_clone_d0_result", target_tensor_type, span);

          auto loop_offsets = make_tuple({loop_var, zero, zero});
          auto store_call = op_reg.Create("tile.store", {input_tile, loop_offsets, iter_arg}, span);
          auto store_var = std::make_shared<Var>("expand_clone_d0_store", store_call->GetType(), span);

          std::vector<StmtPtr> body_stmts;
          body_stmts.push_back(std::make_shared<AssignStmt>(store_var, store_call, span));
          auto body =
              std::make_shared<ControlFlowBody>(std::move(body_stmts), std::vector<ExprPtr>{store_var}, span);
          auto for_stmt = std::make_shared<ForStmt>(loop_var, zero, target_shape[0], one,
                                                    std::vector<IterArgPtr>{iter_arg}, body,
                                                    std::vector<VarPtr>{return_var}, span);
          prologue.push_back(for_stmt);
          return ConversionResult{std::move(prologue), return_var};
        }

        if (broadcast_dim == 1) {
          auto loop_var = std::make_shared<Var>("i", std::make_shared<ScalarType>(DataType::INDEX), span);
          auto iter_arg = std::make_shared<IterArg>("expand_clone_acc", target_tensor_type, target, span);
          auto return_var = std::make_shared<Var>("expand_clone_d1_result", target_tensor_type, span);

          auto loop_offsets = make_tuple({loop_var, zero, zero});
          std::vector<ExprPtr> slice_shape = {one, one, input_valid_shape[2]};

          std::vector<StmtPtr> body_stmts;
          auto input_tile = load_tensor_tile(input, loop_offsets, slice_shape, slice_shape,
                                             "expand_clone_d1_input", body_stmts);

          std::vector<std::pair<std::string, std::any>> create_kwargs = {{"dtype", input_dtype},
                                                                         {"target_memory", MemorySpace::Vec}};
          auto create_shape = MakeShapeTuple({one, target_shape[1], target_shape[2]}, span);
          auto create_call = op_reg.Create("tile.create", {create_shape}, create_kwargs, span);
          auto create_var = std::make_shared<Var>("expand_clone_d1_target", create_call->GetType(), span);
          body_stmts.push_back(std::make_shared<AssignStmt>(create_var, create_call, span));

          auto col_expand_call = op_reg.Create("tile.col_expand", {create_var, input_tile}, span);
          auto col_expand_var =
              std::make_shared<Var>("expand_clone_d1_col", col_expand_call->GetType(), span);
          body_stmts.push_back(std::make_shared<AssignStmt>(col_expand_var, col_expand_call, span));

          auto store_call = op_reg.Create("tile.store", {col_expand_var, loop_offsets, iter_arg}, span);
          auto store_var = std::make_shared<Var>("expand_clone_d1_store", store_call->GetType(), span);
          body_stmts.push_back(std::make_shared<AssignStmt>(store_var, store_call, span));
          auto body =
              std::make_shared<ControlFlowBody>(std::move(body_stmts), std::vector<ExprPtr>{store_var}, span);
          auto for_stmt = std::make_shared<ForStmt>(loop_var, zero, target_shape[0], one,
                                                    std::vector<IterArgPtr>{iter_arg}, body,
                                                    std::vector<VarPtr>{return_var}, span);
          prologue.push_back(for_stmt);
          return ConversionResult{std::move(prologue), return_var};
        }

        auto offsets = MakeZeroOffsets(target_shape.size(), span);
        auto input_tile =
            load_tensor_tile(input, offsets, input_shape, input_valid_shape, "expand_clone_input", prologue);

        std::vector<std::pair<std::string, std::any>> create_kwargs = {{"dtype", input_dtype},
                                                                       {"target_memory", MemorySpace::Vec}};
        auto create_shape = MakeShapeTuple(target_shape, span);
        auto create_call = op_reg.Create("tile.create", {create_shape}, create_kwargs, span);
        auto create_var = std::make_shared<Var>("expand_clone_d2_target", create_call->GetType(), span);
        prologue.push_back(std::make_shared<AssignStmt>(create_var, create_call, span));

        auto row_expand_call = op_reg.Create("tile.row_expand", {create_var, input_tile}, span);
        auto row_expand_var = std::make_shared<Var>("expand_clone_d2_row", row_expand_call->GetType(), span);
        prologue.push_back(std::make_shared<AssignStmt>(row_expand_var, row_expand_call, span));
        auto store_call = op_reg.Create("tile.store", {row_expand_var, offsets, target}, span);
        return ConversionResult{std::move(prologue), store_call};
      });
}

// ============================================================================
// Matmul ops: tensor.matmul / tensor.matmul_acc with Mat-space input_reqs
// ============================================================================

void OpConversionRegistry::RegisterMatmulOps() {
  // Helper: report rank of a Tensor or Tile typed argument. By the time the
  // conversion lambda runs, BridgeInputSpaces has already loaded TensorType args
  // into TileType operands per input_reqs, so the args we see here may be either
  // tile- or tensor-typed.
  auto rank_of = [](const ExprPtr& e) -> size_t {
    if (auto t = As<TileType>(e->GetType())) return t->shape_.size();
    // ``AsTensorTypeLike`` so a window operand BridgeInputSpaces left tensor-typed
    // (Acc reqs are never bridged) reports its rank instead of tripping the guard.
    if (auto t = AsTensorTypeLike(e->GetType())) return t->shape_.size();
    INTERNAL_UNREACHABLE << "matmul conversion: argument has unexpected type " << e->GetType()->TypeName();
  };

  // tensor.matmul: 2D × 2D → tile.matmul; any operand ≥3D → tile.batch_matmul.
  // a_trans/b_trans are honored via InputSpaceReq below — the producer load is
  // emitted natural (target_memory=Mat) plus a zero-copy tile.transpose_view, so
  // the transposed tile arrives at matmul/batch_matmul already in the correct
  // orientation.
  RegisterCustom(
      "tensor.matmul",
      [rank_of](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
                const Span& span) -> ConversionResult {
        std::vector<std::pair<std::string, std::any>> tile_kwargs;
        for (const auto& kwarg : kwargs) {
          if (kwarg.first == "tf32_mode") tile_kwargs.push_back(kwarg);
        }
        INTERNAL_CHECK_SPAN(args.size() == 2, span) << "tensor.matmul conversion expects 2 args (lhs, rhs)";
        const bool nd = rank_of(args[0]) > 2 || rank_of(args[1]) > 2;
        const std::string out_op = nd ? "tile.batch_matmul" : "tile.matmul";
        return ConversionResult{
            OpRegistry::GetInstance().Create(out_op, {args[0], args[1]}, tile_kwargs, span)};
      },
      // Both targets of the rank dispatch above are named: an ND operand makes
      // this a tile.batch_matmul, so deriving from tile.matmul alone would read
      // an operator this call may never become. They are required to agree.
      //
      // The right operand carries N. tensor.matmul_acc deliberately does not
      // declare it: its accumulator must agree with the product on physical N
      // just as it must on M, which needs the same cross-tile decider M has
      // (see m_align_from_arg) reaching the tile.create that allocates it.
      {{0, {BridgeSpaceOf({"tile.matmul", "tile.batch_matmul"}, 0), "a_trans", /*cube_m_axis=*/true}},
       {1,
        {BridgeSpaceOf({"tile.matmul", "tile.batch_matmul"}, 1), "b_trans", /*cube_m_axis=*/false,
         /*m_align_from_arg=*/std::nullopt, /*cube_n_axis=*/true}}});

  // tensor.quant_mx: materialize the source in Vec and preserve the paired
  // tuple result. The normal return-store path writes each projection to its
  // own GM output when the values leave the InCore function; when they feed a
  // tensor.matmul_mx below, the bridge instead keeps them on chip and the
  // mixed-kernel expansion recognizes the direct V2C hand-off.
  RegisterCustom(
      "tensor.quant_mx",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 1, span) << "tensor.quant_mx conversion expects one source";
        return ConversionResult{OpRegistry::GetInstance().Create("tile.tquant_mx", args, kwargs, span)};
      },
      {{0, {BridgeSpaceOf({"tile.tquant_mx"}, 0), std::nullopt}}});

  // tensor.matmul_mx: all four operands are loaded to Mat. InferTileMemorySpace
  // then promotes data to Left/Right and scale tiles to LeftScale/RightScale.
  // Keeping the scale inputs explicit is important: their MX TensorLayout
  // selects TLoadMxCube* rather than an ordinary byte load.
  // The FP8 RHS data and scale must share the same padded physical N (valid N is unchanged).
  RegisterCustom(
      "tensor.matmul_mx",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 4, span)
            << "tensor.matmul_mx conversion expects lhs, lhs_scale, rhs, rhs_scale";
        INTERNAL_CHECK_SPAN(kwargs.empty(), span)
            << "tensor.matmul_mx conversion accepts no keyword arguments";
        auto inputs = args;
        std::vector<StmtPtr> transfers;
        auto& registry = OpRegistry::GetInstance();
        for (size_t index : {0U, 2U}) {
          const auto data = As<TileType>(args[index]->GetType());
          if (!data || !data->dtype_.IsPackedFp4() || data->GetMemorySpace() != MemorySpace::Mat) continue;
          const size_t axis = index == 0 ? 0 : 1;
          const auto scale = As<TileType>(args[index + 1]->GetType());
          const auto& extent = scale->shape_[axis];
          const auto logical = GetMatmulLogicalShape(data);
          if (DimensionsEqual(logical[axis], extent)) continue;
          auto window = data->shape_;
          // Only the crossover Mat orientation was padded at the load: M/N is
          // unpacked in that Mat, and so is expressed directly in logical values.
          window[axis] = extent;
          const auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, span);
          auto extract =
              registry.Create("tile.extract", {args[index], zero, zero, MakeShapeTuple(window, span)},
                              {{"target_memory", index == 0 ? MemorySpace::Left : MemorySpace::Right}}, span);
          auto operand = std::make_shared<Var>(index == 0 ? "mx_left" : "mx_right", extract->GetType(), span);
          transfers.push_back(std::make_shared<AssignStmt>(operand, extract, span));
          inputs[index] = operand;
        }
        return ConversionResult{std::move(transfers), registry.Create("tile.matmul_mx", inputs, span)};
      },
      {{0, {BridgeSpaceOf({"tile.matmul_mx"}, 0), std::nullopt, /*cube_m_axis=*/true}},
       {1, {BridgeSpaceOf({"tile.matmul_mx"}, 1), std::nullopt}},
       {2,
        {BridgeSpaceOf({"tile.matmul_mx"}, 2), std::nullopt, /*cube_m_axis=*/false,
         /*m_align_from_arg=*/std::nullopt, /*cube_n_axis=*/true}},
       {3,
        {BridgeSpaceOf({"tile.matmul_mx"}, 3), std::nullopt, /*cube_m_axis=*/false,
         /*m_align_from_arg=*/std::nullopt, /*cube_n_axis=*/true,
         /*n_extent_from_arg=*/2}}});

  // tensor.matmul_acc: 2D × 2D × 2D → tile.matmul_acc; any operand ≥3D →
  // tile.batch_matmul_acc. Same a_trans/b_trans handling as tensor.matmul.
  RegisterCustom(
      "tensor.matmul_acc",
      [rank_of](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
                const Span& span) -> ConversionResult {
        std::vector<std::pair<std::string, std::any>> tile_kwargs;
        for (const auto& kwarg : kwargs) {
          if (kwarg.first == "tf32_mode") tile_kwargs.push_back(kwarg);
        }
        INTERNAL_CHECK_SPAN(args.size() == 3 || args.size() == 4, span)
            << "tensor.matmul_acc conversion expects 3 args (acc, lhs, rhs) or 4 with init_cond";
        const bool nd = rank_of(args[0]) > 2 || rank_of(args[1]) > 2 || rank_of(args[2]) > 2;
        const std::string out_op = nd ? "tile.batch_matmul_acc" : "tile.matmul_acc";
        std::vector<ExprPtr> out_args = {args[0], args[1], args[2]};
        // init_cond rides along on both forms. The batched op forwards it to every
        // tile.matmul_acc FlattenTileNdTo2D unrolls it into, so the predicate's
        // domain is exactly tensor.matmul_acc's own: whatever shape accumulates
        // without a predicate accumulates with one. (batch_count > 1 is rejected
        // later, in FlattenTileNdTo2D, for a reason unrelated to init_cond — the
        // per-batch accumulator is a strided L0C row window the MAD cannot address.)
        if (args.size() == 4) out_args.push_back(args[3]);
        return ConversionResult{OpRegistry::GetInstance().Create(out_op, out_args, tile_kwargs, span)};
      },
      // Same M boxing as tensor.matmul, on *both* cube tiles the M axis runs
      // through. tile.matmul_acc requires the accumulator and the product to
      // agree on physical M, so boxing the left operand alone would trade a
      // ptoas rejection for an operand-mismatch one — the two have to move
      // together, which is what `m_align_from_arg` states: the accumulator's own
      // Acc box is 16 rows, but it adopts whatever extent the left operand's
      // layout requires. The accumulator's req carries no bridge load (there is
      // no data path into Acc); it exists so ConsumerSpaceCollector can hand the
      // demand back to the allocation site, where HandleBoxedAccCreate answers
      // it. Hence `OperandSpaceOf` for arg 0 and `BridgeSpaceOf` for the two
      // that really are loaded. Both targets of the rank dispatch are named for
      // the same reason as tensor.matmul above.
      {{0,
        {OperandSpaceOf({"tile.matmul_acc", "tile.batch_matmul_acc"}, 0), std::nullopt,
         /*cube_m_axis=*/true, /*m_align_from_arg=*/1}},
       {1, {BridgeSpaceOf({"tile.matmul_acc", "tile.batch_matmul_acc"}, 1), "a_trans", /*cube_m_axis=*/true}},
       {2, {BridgeSpaceOf({"tile.matmul_acc", "tile.batch_matmul_acc"}, 2), "b_trans"}}});
}

// ============================================================================
// Reduction ops: row_max, row_sum, row_min (with tmp_tile workspace)
// ============================================================================

void OpConversionRegistry::RegisterReductionOps() {
  auto MakeReductionConv = [](const std::string& tile_op) -> ConversionFunc {
    return [tile_op](const std::vector<ExprPtr>& args,
                     const std::vector<std::pair<std::string, std::any>>& kwargs,
                     const Span& span) -> ConversionResult {
      INTERNAL_CHECK_SPAN(args.size() == 1, span) << tile_op << " conversion expects 1 arg (input tile)";
      auto& op_reg = OpRegistry::GetInstance();

      const auto& input = args[0];
      auto tile_type = As<TileType>(input->GetType());
      INTERNAL_CHECK_SPAN(tile_type, span)
          << tile_op << " conversion: input must be TileType, got " << input->GetType()->TypeName();

      std::vector<ExprPtr> tmp_shape = tile_type->shape_;
      if (tmp_shape.size() >= 2) {
        auto last = As<ConstInt>(tmp_shape.back());
        if (!last || last->value_ < 128) {
          tmp_shape.back() = std::make_shared<ConstInt>(128, DataType::INDEX, span);
        }
      }
      auto shape_tuple = std::make_shared<MakeTuple>(tmp_shape, span);
      std::vector<std::pair<std::string, std::any>> create_kwargs = {{"dtype", tile_type->dtype_},
                                                                     {"target_memory", MemorySpace::Vec}};
      auto create_call = op_reg.Create("tile.create", {shape_tuple}, create_kwargs, span);

      auto tmp_var = std::make_shared<Var>("tmp_tile", create_call->GetType(), span);
      std::vector<StmtPtr> prologue;
      prologue.push_back(std::make_shared<AssignStmt>(tmp_var, create_call, span));

      auto reduction_call = op_reg.Create(tile_op, {input, tmp_var}, span);
      return ConversionResult{std::move(prologue), reduction_call};
    };
  };

  // Argmax/argmin require a tmp tile shaped EXACTLY like the source (the pto-isa
  // TROWARGMAX/TCOLARGMAX kernels read the column count from the tmp/src extent).
  // Unlike the row_sum-style scratch above, the last dim must NOT be padded to
  // 128 — a wider tmp makes the column argmax iterate past the valid columns and
  // return the last-row index for every column.
  auto MakeScratchReductionConv = [](const std::string& tile_op, bool half_rows = false) -> ConversionFunc {
    return [tile_op, half_rows](const std::vector<ExprPtr>& args,
                                const std::vector<std::pair<std::string, std::any>>& kwargs,
                                const Span& span) -> ConversionResult {
      INTERNAL_CHECK_SPAN(args.size() == 1, span) << tile_op << " conversion expects 1 arg (input tile)";
      auto& op_reg = OpRegistry::GetInstance();

      const auto& input = args[0];
      auto tile_type = As<TileType>(input->GetType());
      INTERNAL_CHECK_SPAN(tile_type, span)
          << tile_op << " conversion: input must be TileType, got " << input->GetType()->TypeName();

      auto tmp_shape = tile_type->shape_;
      // TCOLSUM's binary path stores only the first pairwise stage in UB.
      // Keep a full-size fallback for non-static or higher-rank tile shapes.
      if (half_rows && tmp_shape.size() == 2) {
        if (auto rows = As<ConstInt>(tmp_shape[0]); rows && rows->value_ > 0) {
          tmp_shape[0] = std::make_shared<ConstInt>((rows->value_ + 1) / 2, DataType::INDEX, span);
        }
      }
      auto shape_tuple = std::make_shared<MakeTuple>(tmp_shape, span);
      std::vector<std::pair<std::string, std::any>> create_kwargs = {{"dtype", tile_type->dtype_},
                                                                     {"target_memory", MemorySpace::Vec}};
      auto create_call = op_reg.Create("tile.create", {shape_tuple}, create_kwargs, span);

      auto tmp_var = std::make_shared<Var>("tmp_tile", create_call->GetType(), span);
      std::vector<StmtPtr> prologue;
      prologue.push_back(std::make_shared<AssignStmt>(tmp_var, create_call, span));

      auto reduction_call = op_reg.Create(tile_op, {input, tmp_var}, span);
      return ConversionResult{std::move(prologue), reduction_call};
    };
  };

  RegisterCustom("tensor.row_max", MakeReductionConv("tile.row_max"));
  RegisterCustom("tensor.row_sum", MakeReductionConv("tile.row_sum"));
  RegisterCustom("tensor.row_min", MakeReductionConv("tile.row_min"));
  RegisterCustom("tensor.row_prod", MakeReductionConv("tile.row_prod"));

  // Binary col_sum uses ceil(M/2) scratch rows for a static 2D input.
  RegisterCustom(
      "tensor.col_sum",
      [binary_conv = MakeScratchReductionConv("tile.col_sum", true)](
          const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
          const Span& span) -> ConversionResult {
        if (GetKwargOr<bool>(kwargs, "is_binary", false)) {
          return binary_conv(args, {}, span);
        }
        return ConversionResult{OpRegistry::GetInstance().Create("tile.col_sum", args, span)};
      });
  RegisterSimple("tensor.col_max", "tile.col_max");
  RegisterSimple("tensor.col_min", "tile.col_min");
  RegisterSimple("tensor.col_prod", "tile.col_prod");

  // Argmax/argmin all require a tmp scratch tile (including the column variants,
  // unlike col_max/col_min), sized exactly like the source (no 128 padding).
  RegisterCustom("tensor.row_argmax", MakeScratchReductionConv("tile.row_argmax"));
  RegisterCustom("tensor.row_argmin", MakeScratchReductionConv("tile.row_argmin"));
  RegisterCustom("tensor.col_argmax", MakeScratchReductionConv("tile.col_argmax"));
  RegisterCustom("tensor.col_argmin", MakeScratchReductionConv("tile.col_argmin"));
}

// ============================================================================
// Sort ops: sort32, mrgsort_format1, mrgsort_format2 — simple 1:1 name mapping.
// Auto-bridge in the convert pass loads TensorType args to Vec tiles.
// ============================================================================

void OpConversionRegistry::RegisterSortOps() {
  RegisterSimple("tensor.sort32", "tile.sort32");
  RegisterSimple("tensor.mrgsort_format1", "tile.mrgsort_format1");
  RegisterSimple("tensor.gather_mask", "tile.gather_mask");

  // tensor.mrgsort_format2: 2-4 srcs → tile.mrgsort_format2 with a synthesized
  // scratch tmp tile allocated locally in Vec memory.
  //
  // The tile-level op requires (srcs..., tmp). We don't expose tmp at the
  // tensor level because its shape equals the merged output shape (sum of src
  // last dims) — we can derive it; there is no user-visible value. The per-way
  // "executed" status is a vector<4xi16> output of pto.tmrgsort that codegen
  // synthesizes directly, so no executed tile is plumbed through the IR.
  //
  // Inputs (srcs) are auto-bridged to Vec tiles by the framework (input_reqs).
  std::unordered_map<size_t, InputSpaceReq> mrgsort2_input_reqs;
  for (size_t i = 0; i < 4; ++i) {
    // `emplace`, not `operator[]`: a requirement has no default -- its space is
    // derived, never blank-then-assigned.
    mrgsort2_input_reqs.emplace(i, InputSpaceReq{BridgeSpaceOf({"tile.mrgsort_format2"}, i), std::nullopt});
  }
  RegisterCustom(
      "tensor.mrgsort_format2",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() >= 2 && args.size() <= 4, span)
            << "tensor.mrgsort_format2 conversion expects 2-4 src args, got " << args.size();
        auto& op_reg = OpRegistry::GetInstance();

        // After the framework's input_reqs bridge, all srcs should be Vec tiles.
        std::vector<std::shared_ptr<const TileType>> src_tile_types;
        src_tile_types.reserve(args.size());
        for (size_t i = 0; i < args.size(); ++i) {
          auto tt = As<TileType>(args[i]->GetType());
          INTERNAL_CHECK_SPAN(tt, span)
              << "tensor.mrgsort_format2 conversion expects bridged Vec tile at arg " << i;
          src_tile_types.push_back(tt);
        }
        const auto& src0_tile = src_tile_types.front();

        // tmp shape = same rank as src0, last dim = sum of all srcs' last dims.
        std::vector<ExprPtr> tmp_shape(src0_tile->shape_.begin(), src0_tile->shape_.end() - 1);
        int64_t const_sum = 0;
        bool all_const = true;
        for (const auto& st : src_tile_types) {
          auto c = As<ConstInt>(st->shape_.back());
          if (!c) {
            all_const = false;
            break;
          }
          const_sum += c->value_;
        }
        ExprPtr last_dim;
        if (all_const) {
          last_dim = std::make_shared<ConstInt>(const_sum, DataType::INDEX, span);
        } else {
          last_dim = src_tile_types[0]->shape_.back();
          for (size_t i = 1; i < src_tile_types.size(); ++i) {
            last_dim =
                std::make_shared<Add>(last_dim, src_tile_types[i]->shape_.back(), DataType::INDEX, span);
          }
        }
        tmp_shape.push_back(last_dim);

        std::vector<StmtPtr> prologue;

        // Synthesize tmp: tile.create(tmp_shape, dtype=src0.dtype, target_memory=Vec)
        auto tmp_shape_tuple = std::make_shared<MakeTuple>(tmp_shape, span);
        std::vector<std::pair<std::string, std::any>> tmp_create_kwargs = {
            {"dtype", src0_tile->dtype_}, {"target_memory", MemorySpace::Vec}};
        auto tmp_create = op_reg.Create("tile.create", {tmp_shape_tuple}, tmp_create_kwargs, span);
        auto tmp_var = std::make_shared<Var>("mrgsort2_tmp", tmp_create->GetType(), span);
        prologue.push_back(std::make_shared<AssignStmt>(tmp_var, tmp_create, span));

        // Assemble tile.mrgsort_format2 call: (src0..srcN-1, tmp) + kwargs.
        std::vector<ExprPtr> tile_args(args.begin(), args.end());
        tile_args.push_back(tmp_var);
        auto mrgsort_call = op_reg.Create("tile.mrgsort_format2", tile_args, kwargs, span);
        return ConversionResult{std::move(prologue), mrgsort_call};
      },
      std::move(mrgsort2_input_reqs));
}

// ============================================================================
// Generalized gather lowering.
//
// pto.tgather index form expects flat element offsets into src
// (dst[i,j] = src_flat[indices[i,j]]). Torch-style last-dim gather exposes
// column indices, so they must be expanded to flat offsets for multi-row src.
//
// A5 (GetPtoTargetArch()=="a5"): Case 1/2 emit one full-tile gather after
//   flat_idx[i,j] = i * src_cols + index[i,j]  (mirrors tensor.scatter).
// A2A3 / other: keep the legacy per-row (rows=1) loop where column indices
//   equal flat indices within each 1-row src slice.
//
// FlattenTileNdTo2D constraint: tile.load, tile.store, tile.reshape may
// produce/consume >2D tiles; all other tile ops must be 2D.
// tile.load with an N-D shape is automatically flattened to 2D by merging
// all leading dims: [d0,...,d_{n-1}] → [d0*…*d_{n-2}, d_{n-1}].
// Because of this, we explicitly tile.reshape every N-D tile.load result to
// 2D before passing it to any other op.
//
// Storage for rank-3 output: we return a 2D tile [I0*I1, I2] (where I2 is
// the tensor's last dim).  FlattenTileNdTo2D injects partition_shape
// [1, I0*I1, I2] for the resulting tile.store, so element [0,j,k] maps to
// physical j*I2+k — covering all I0*I1*I2 elements without overlap.
// We always add a trailing tile.reshape so Phase 3 (RewriteReturnedAssemble-
// LoopToStore) does not fire; we want the full-tile store path instead.
//
// Four cases (by rank and norm_dim):
//
// Case 1  rank==2, dim==1 (last):
//   A5: load [I0,S1]/[I0,K], expand flat indices, one tile.gather → [I0,K].
//   A2A3: loop over I0 rows: load [1,S1] and [1,K], single-row gather.
//
// Case 2  rank==3, dim==2 (last):
//   A5: reshape to [I0*I1,S2]/[I0*I1,K], then same flat full-tile gather.
//   A2A3: nested loop: outer I0 × inner I1, single-row gathers + reshape.
//
// Case 3  rank==3, dim==0 (first):
//   Flat-index gather: for each output row r = i0*I1+i1:
//     inp_flat = inp[:, i1, :].flatten()  → [1, S0*I2]
//     idx_row  = idx[i0, i1, :]           → [1, I2]
//     flat_idx = idx_row * I2 + [0..I2-1] → [1, I2]
//     out_row  = gather(inp_flat, flat_idx) → [1, I2]
//   Accumulator [I0*I1, I2]; reshape→[I0*I1,I2]; tile.store at [0,0,0].
//
// Case 4  rank==3, dim==1 (middle):
//   Flat-index gather: for each output row r = i0*I1+i1:
//     inp_flat = inp[i0, :, :].flatten()  → [1, S1*I2]
//     idx_row  = idx[i0, i1, :]           → [1, I2]
//     flat_idx = idx_row * I2 + [0..I2-1] → [1, I2]
//     out_row  = gather(inp_flat, flat_idx) → [1, I2]
//   Accumulator [I0*I1, I2]; reshape→[I0*I1,I2]; tile.store at [0,0,0].
// ============================================================================

void OpConversionRegistry::RegisterGatherOps() {
  // tensor.gather (index form) — accepts TensorType or TileType for input/index.
  // Upstream conversions may already have lowered an argument to a tile, so we
  // emit tile.load when the source is still a tensor and tile.slice when it is
  // already a tile (the latter only safe for 2D; FlattenTileNdTo2D rejects >2D
  // tile.slice).
  RegisterCustom(
      "tensor.gather",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span, const ConversionContext& context) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 2, span)
            << "tensor.gather conversion expects 2 args (input, index), got " << args.size();
        const bool has_dim =
            std::any_of(kwargs.begin(), kwargs.end(), [](const auto& kwarg) { return kwarg.first == "dim"; });
        if (!has_dim) return ConvertFlatGather(args, span, context);
        auto& op_reg = OpRegistry::GetInstance();

        const auto& input = args[0];
        const auto& index = args[1];

        auto get_shape_dtype = [&](const ExprPtr& e,
                                   const char* role) -> std::pair<std::vector<ExprPtr>, DataType> {
          if (auto t = As<TensorType>(e->GetType())) return {t->shape_, t->dtype_};
          if (auto t = As<TileType>(e->GetType())) return {t->shape_, t->dtype_};
          INTERNAL_UNREACHABLE_SPAN(span)
              << "tensor.gather conversion: " << role << " must be TensorType or TileType, got "
              << e->GetType()->TypeName();
          return {};  // unreachable
        };
        auto input_info = get_shape_dtype(input, "input");
        auto index_info = get_shape_dtype(index, "index");
        const auto& input_shape = input_info.first;
        const DataType input_dtype = input_info.second;
        const auto& index_shape = index_info.first;
        const int64_t rank = static_cast<int64_t>(input_shape.size());
        INTERNAL_CHECK_SPAN(rank >= 2, span) << "tensor.gather conversion: rank must be >= 2, got " << rank;

        int dim_val = GetKwargOr<int>(kwargs, "dim", -1);
        int norm_dim = dim_val < 0 ? dim_val + static_cast<int>(rank) : dim_val;
        INTERNAL_CHECK_SPAN(norm_dim >= 0 && norm_dim < static_cast<int>(rank), span)
            << "tensor.gather conversion: dim out of range, got " << dim_val;

        auto make_idx = [&](int64_t value) -> ExprPtr {
          return std::make_shared<ConstInt>(value, DataType::INDEX, span);
        };
        auto make_i32 = [&](int64_t value) -> ExprPtr {
          return std::make_shared<ConstInt>(value, DataType::INT32, span);
        };
        auto zero = make_idx(0);
        auto one = make_idx(1);

        std::vector<std::pair<std::string, std::any>> load_kwargs = {{"target_memory", MemorySpace::Vec}};
        std::vector<std::pair<std::string, std::any>> tmp_create_kwargs = {
            {"dtype", DataType(DataType::INT32)}, {"target_memory", MemorySpace::Vec}};

        std::vector<StmtPtr> prologue;

        // --- Low-level helpers ---

        auto emit_to = [&](std::vector<StmtPtr>& stmts, const std::string& op_name,
                           const std::vector<ExprPtr>& op_args,
                           const std::vector<std::pair<std::string, std::any>>& op_kwargs,
                           const std::string& name) -> VarPtr {
          auto call = op_kwargs.empty() ? op_reg.Create(op_name, op_args, span)
                                        : op_reg.Create(op_name, op_args, op_kwargs, span);
          auto var = std::make_shared<Var>(name, call->GetType(), span);
          stmts.push_back(std::make_shared<AssignStmt>(var, call, span));
          return var;
        };

        auto emit = [&](const std::string& op_name, const std::vector<ExprPtr>& op_args,
                        const std::vector<std::pair<std::string, std::any>>& op_kwargs,
                        const std::string& name) -> VarPtr {
          return emit_to(prologue, op_name, op_args, op_kwargs, name);
        };

        // Emit tile.reshape.
        auto reshape_to = [&](std::vector<StmtPtr>& stmts, const ExprPtr& src,
                              const std::vector<ExprPtr>& new_shape, const std::string& name) -> VarPtr {
          return emit_to(stmts, "tile.reshape", {src, MakeShapeTuple(new_shape, span)}, {}, name);
        };

        auto emit_load_or_slice = [&](std::vector<StmtPtr>& stmts, const ExprPtr& src, const ExprPtr& offsets,
                                      const ExprPtr& shape, const std::string& name) -> VarPtr {
          if (As<TileType>(src->GetType())) {
            return emit_to(stmts, "tile.slice", {src, shape, offsets, shape}, {}, name);
          }
          return emit_to(stmts, "tile.load", {src, offsets, shape, shape}, load_kwargs, name);
        };

        // Emit single-row tile.gather (with scratch tile); src_row and idx_row must be 2D.
        auto single_row_gather = [&](std::vector<StmtPtr>& stmts, const VarPtr& src_row,
                                     const VarPtr& idx_row, int64_t idx_cols,
                                     const std::string& name) -> VarPtr {
          auto tmp_sh = MakeShapeTuple({one, make_idx(idx_cols)}, span);
          auto tmp = emit_to(stmts, "tile.create", {tmp_sh}, tmp_create_kwargs, name + "_tmp");
          return emit_to(stmts, "tile.gather", {src_row, idx_row, tmp}, {}, name);
        };

        // Build a ForStmt that accumulates [1, acc_cols] rows into [acc_rows, acc_cols].
        // body_builder receives (loop_var, iter_arg, body_stmts) and returns a [1, acc_cols] tile.
        auto make_loop =
            [&](std::vector<StmtPtr>& outer_stmts, const std::string& lname, const ExprPtr& loop_stop,
                int64_t acc_rows, int64_t acc_cols, DataType acc_dtype,
                const std::function<VarPtr(const VarPtr&, const IterArgPtr&, std::vector<StmtPtr>&)>&
                    body_builder) -> VarPtr {
          std::vector<std::pair<std::string, std::any>> acc_kwargs = {{"dtype", acc_dtype},
                                                                      {"target_memory", MemorySpace::Vec}};
          auto acc_init = emit_to(outer_stmts, "tile.create",
                                  {MakeShapeTuple({make_idx(acc_rows), make_idx(acc_cols)}, span)},
                                  acc_kwargs, lname + "_acc_init");
          auto acc_type = acc_init->GetType();
          auto lv = std::make_shared<Var>(lname + "_lv", std::make_shared<ScalarType>(DataType::INDEX), span);
          auto ia = std::make_shared<IterArg>(lname + "_ia", acc_type, acc_init, span);
          auto rv = std::make_shared<Var>(lname + "_rv", acc_type, span);

          std::vector<StmtPtr> body_stmts;
          auto row_result = body_builder(lv, ia, body_stmts);
          auto ofs = std::make_shared<MakeTuple>(std::vector<ExprPtr>{lv, zero}, span);
          auto asmbl = emit_to(body_stmts, "tile.assemble", {ia, row_result, ofs}, {}, lname + "_asmbl");
          auto body =
              std::make_shared<ControlFlowBody>(std::move(body_stmts), std::vector<ExprPtr>{asmbl}, span);
          outer_stmts.push_back(std::make_shared<ForStmt>(
              lv, zero, loop_stop, one, std::vector<IterArgPtr>{ia}, body, std::vector<VarPtr>{rv}, span));
          return rv;
        };

        // Get ConstInt value from a shape expression.
        auto get_const = [&](const ExprPtr& expr, const char* what) -> int64_t {
          auto c = As<ConstInt>(expr);
          INTERNAL_CHECK_SPAN(c, span)
              << "tensor.gather: " << what << " must be ConstInt for rank>2 lowering";
          return c->value_;
        };

        const DataType idx_dtype = index_info.second;

        // A5 helper: flat_idx[i,j] = i * src_cols + index[i,j].
        // Prefer a linear arange reshaped to [rows, idx_cols] so every allocated
        // tile has a 32-byte-aligned row (avoids tile.ci([1, rows]) when rows is
        // small). Falls back to row_expand_add for odd idx_cols (UT-only shapes).
        auto emit_a5_flat_idx = [&](std::vector<StmtPtr>& stmts, const VarPtr& idx_2d, int64_t rows,
                                    int64_t src_cols, int64_t idx_cols,
                                    const std::string& prefix) -> ExprPtr {
          const DataType compute_dtype(DataType::INT32);
          auto make_cd = [&](int64_t v) -> ExprPtr {
            return std::make_shared<ConstInt>(v, compute_dtype, span);
          };
          ExprPtr idx_i32 = idx_2d;
          if (idx_dtype != compute_dtype) {
            idx_i32 = emit_to(stmts, "tile.cast", {idx_2d},
                              {{"target_type", compute_dtype}, {"mode", kCastModeNone}}, prefix + "_idx_i32");
          }
          if (rows == 1) {
            if (idx_dtype == compute_dtype) return idx_i32;
            return emit_to(stmts, "tile.cast", {idx_i32},
                           {{"target_type", idx_dtype}, {"mode", kCastModeNone}}, prefix + "_flat_cast");
          }

          std::vector<std::pair<std::string, std::any>> ci_kw = {{"dtype", compute_dtype},
                                                                 {"descending", false}};
          ExprPtr flat;
          // INT32 row is 32B-aligned when cols % 8 == 0 (K=8/32/64 on HW ST).
          if ((idx_cols % 8) == 0) {
            const int64_t nk = rows * idx_cols;
            auto lin = emit_to(stmts, "tile.ci", {make_cd(0), MakeShapeTuple({one, make_idx(nk)}, span)},
                               ci_kw, prefix + "_lin");
            auto lin_2d = reshape_to(stmts, lin, {make_idx(rows), make_idx(idx_cols)}, prefix + "_lin2d");
            auto row_ids = emit_to(stmts, "tile.divs", {lin_2d, make_cd(idx_cols)}, {}, prefix + "_row_ids");
            auto row_base =
                emit_to(stmts, "tile.muls", {row_ids, make_cd(src_cols)}, {}, prefix + "_row_base");
            flat = emit_to(stmts, "tile.add", {idx_i32, row_base}, {}, prefix + "_flat_idx");
          } else {
            auto row_flat =
                emit_to(stmts, "tile.ci", {make_cd(0), MakeShapeTuple({one, make_idx(rows)}, span)}, ci_kw,
                        prefix + "_ci_rows");
            auto row_ar = reshape_to(stmts, row_flat, {make_idx(rows), one}, prefix + "_row_arange");
            auto row_base =
                emit_to(stmts, "tile.muls", {row_ar, make_cd(src_cols)}, {}, prefix + "_row_base");
            flat = emit_to(stmts, "tile.row_expand_add", {idx_i32, row_base}, {}, prefix + "_flat_idx");
          }
          if (idx_dtype != compute_dtype) {
            return emit_to(stmts, "tile.cast", {flat}, {{"target_type", idx_dtype}, {"mode", kCastModeNone}},
                           prefix + "_flat_cast");
          }
          return flat;
        };

        // A5 flat-index gather addresses the source as a flat 1D array
        // (flat[i,j] = i * src_cols + index[i,j]), which assumes the source is
        // stored row-major with stride == src_cols. A tile.slice *view* of a
        // wider tile keeps the parent's stride (e.g. rope = full[:, nope:head]
        // has stride HEAD_DIM, not ROPE_DIM), so the flat offset misaddresses
        // every row past the first — only row 0 survives. tile.load already
        // materializes TensorType sources to a fresh contiguous tile; only
        // TileType sources — lowered to a view-only tile.slice by
        // emit_load_or_slice — need this copy into a fresh contiguous tile.
        auto materialize_src_contig = [&](const VarPtr& src, int64_t rows, int64_t cols, DataType dtype,
                                          const std::string& name) -> VarPtr {
          auto sh = MakeShapeTuple({make_idx(rows), make_idx(cols)}, span);
          std::vector<std::pair<std::string, std::any>> alloc_kw = {{"dtype", dtype},
                                                                    {"target_memory", MemorySpace::Vec}};
          auto contig = emit_to(prologue, "tile.create", {sh}, alloc_kw, name + "_alloc");
          auto ofs = std::make_shared<MakeTuple>(std::vector<ExprPtr>{zero, zero}, span);
          return emit_to(prologue, "tile.assemble", {contig, src, ofs}, {}, name + "_copy");
        };

        // ================================================================
        // Case 1  rank==2, dim==1 (last dim)
        // A5: full-tile gather with flat indices (mirrors tensor.scatter).
        // A2A3: legacy per-row loop (column index == flat within rows=1 src).
        // ================================================================
        if (rank == 2 && norm_dim == 1) {
          int64_t I0 = get_const(index_shape[0], "index.shape[0]");
          int64_t S1 = get_const(input_shape[1], "input.shape[1]");
          int64_t K = get_const(index_shape[1], "index.shape[1]");

          if (SupportsFlatIndexGather()) {
            // INT16 flat-index range guard (same bound as tensor.scatter).
            if (idx_dtype == DataType::INT16) {
              const int64_t kMaxFlat = 32768;
              const int64_t max_rows = S1 == 0 ? kMaxFlat : kMaxFlat / S1;
              CHECK_SPAN(I0 <= max_rows, span)
                  << "tensor.gather (A5) with INT16 indices: rows(" << I0 << ") * src_cols(" << S1
                  << ") exceeds the INT16 index range (max flat index 32767, rows <= " << max_rows << ").";
            }

            auto zero_ofs = std::make_shared<MakeTuple>(std::vector<ExprPtr>{zero, zero}, span);
            auto inp_sh = MakeShapeTuple({make_idx(I0), make_idx(S1)}, span);
            auto inp_full = emit_load_or_slice(prologue, input, zero_ofs, inp_sh, "gather_inp");
            // Materialize a possibly-strided TileType source (see comment on
            // materialize_src_contig) so the flat-index gather addresses it
            // correctly. TensorType sources are already contiguous (tile.load).
            VarPtr gather_src = inp_full;
            if (As<TileType>(input->GetType())) {
              gather_src = materialize_src_contig(inp_full, I0, S1, input_dtype, "gather_src");
            }
            auto idx_sh = MakeShapeTuple({make_idx(I0), make_idx(K)}, span);
            auto idx_full = emit_load_or_slice(prologue, index, zero_ofs, idx_sh, "gather_idx");

            auto flat_idx = emit_a5_flat_idx(prologue, idx_full, I0, S1, K, "gather");
            auto tmp_sh = MakeShapeTuple({make_idx(I0), make_idx(K)}, span);
            auto tmp = emit("tile.create", {tmp_sh}, tmp_create_kwargs, "gather_tmp");
            auto result = emit("tile.gather", {gather_src, flat_idx, tmp}, {}, "gather");
            return ConversionResult{std::move(prologue), result};
          }

          auto result =
              make_loop(prologue, "gather", index_shape[0], I0, K, input_dtype,
                        [&](const VarPtr& lv, const IterArgPtr& /*ia*/, std::vector<StmtPtr>& bs) -> VarPtr {
                          auto row_ofs = std::make_shared<MakeTuple>(std::vector<ExprPtr>{lv, zero}, span);
                          auto inp_sh = MakeShapeTuple({one, make_idx(S1)}, span);
                          auto inp_row = emit_load_or_slice(bs, input, row_ofs, inp_sh, "gather_inp_row");
                          auto idx_sh = MakeShapeTuple({one, make_idx(K)}, span);
                          auto idx_row = emit_load_or_slice(bs, index, row_ofs, idx_sh, "gather_idx_row");
                          return single_row_gather(bs, inp_row, idx_row, K, "gather_row");
                        });
          return ConversionResult{std::move(prologue), result};
        }

        // ================================================================
        // Case 2  rank==3, dim==2 (last dim)
        // Result tile: [I0*I1, K] where tile[i0*I1+i1, k] = output[i0, i1, k].
        // A5: reshape to 2D then full-tile flat gather. A2A3: nested row loops.
        // ================================================================
        if (rank == 3 && norm_dim == 2) {
          int64_t I0 = get_const(index_shape[0], "index.shape[0]");
          int64_t I1 = get_const(index_shape[1], "index.shape[1]");
          int64_t S2 = get_const(input_shape[2], "input.shape[2]");
          int64_t K = get_const(index_shape[2], "index.shape[2]");
          int64_t I1K = I1 * K;
          int64_t I0I1 = I0 * I1;

          if (SupportsFlatIndexGather()) {
            if (idx_dtype == DataType::INT16) {
              const int64_t kMaxFlat = 32768;
              const int64_t max_rows = S2 == 0 ? kMaxFlat : kMaxFlat / S2;
              CHECK_SPAN(I0I1 <= max_rows, span)
                  << "tensor.gather (A5) with INT16 indices: rows(" << I0I1 << ") * src_cols(" << S2
                  << ") exceeds the INT16 index range (max flat index 32767, rows <= " << max_rows << ").";
            }

            auto zero_ofs = std::make_shared<MakeTuple>(std::vector<ExprPtr>{zero, zero, zero}, span);
            auto inp_sh = MakeShapeTuple({make_idx(I0), make_idx(I1), make_idx(S2)}, span);
            auto inp_raw = emit_load_or_slice(prologue, input, zero_ofs, inp_sh, "gather_inp_raw");
            auto inp_2d = reshape_to(prologue, inp_raw, {make_idx(I0I1), make_idx(S2)}, "gather_inp");
            // Materialize a possibly-strided TileType source (see comment on
            // materialize_src_contig); the reshape above preserves a strided
            // 3D slice's wider stride, which would break the flat-index gather.
            VarPtr gather_src = inp_2d;
            if (As<TileType>(input->GetType())) {
              gather_src = materialize_src_contig(inp_2d, I0I1, S2, input_dtype, "gather_src");
            }
            auto idx_sh = MakeShapeTuple({make_idx(I0), make_idx(I1), make_idx(K)}, span);
            auto idx_raw = emit_load_or_slice(prologue, index, zero_ofs, idx_sh, "gather_idx_raw");
            auto idx_2d = reshape_to(prologue, idx_raw, {make_idx(I0I1), make_idx(K)}, "gather_idx");

            auto flat_idx = emit_a5_flat_idx(prologue, idx_2d, I0I1, S2, K, "gather");
            auto tmp_sh = MakeShapeTuple({make_idx(I0I1), make_idx(K)}, span);
            auto tmp = emit("tile.create", {tmp_sh}, tmp_create_kwargs, "gather_tmp");
            auto result = emit("tile.gather", {gather_src, flat_idx, tmp}, {}, "gather");
            // Trailing reshape keeps Phase 3 off (same as the legacy path).
            auto out_2d = reshape_to(prologue, result, {make_idx(I0I1), make_idx(K)}, "gather_out");
            return ConversionResult{std::move(prologue), out_2d};
          }

          // Outer loop: i0=0..I0-1, accumulates [I0, I1*K].
          auto outer_result = make_loop(
              prologue, "gather_outer", index_shape[0], I0, I1K, input_dtype,
              [&](const VarPtr& outer_lv, const IterArgPtr& /*oia*/, std::vector<StmtPtr>& ob) -> VarPtr {
                // Inner loop: i1=0..I1-1, accumulates [I1, K].
                auto inner_result =
                    make_loop(ob, "gather_inner", index_shape[1], I1, K, input_dtype,
                              [&](const VarPtr& inner_lv, const IterArgPtr& /*iia*/,
                                  std::vector<StmtPtr>& bs) -> VarPtr {
                                auto ofs = std::make_shared<MakeTuple>(
                                    std::vector<ExprPtr>{outer_lv, inner_lv, zero}, span);
                                // Load with 3D shape → 3D tile type; immediately reshape to 2D.
                                auto inp_sh = MakeShapeTuple({one, one, make_idx(S2)}, span);
                                auto inp_raw = emit_load_or_slice(bs, input, ofs, inp_sh, "gather_inp_raw");
                                auto inp_row = reshape_to(bs, inp_raw, {one, make_idx(S2)}, "gather_inp_row");
                                auto idx_sh = MakeShapeTuple({one, one, make_idx(K)}, span);
                                auto idx_raw = emit_load_or_slice(bs, index, ofs, idx_sh, "gather_idx_raw");
                                auto idx_row = reshape_to(bs, idx_raw, {one, make_idx(K)}, "gather_idx_row");
                                return single_row_gather(bs, inp_row, idx_row, K, "gather_row");
                              });
                // Reshape [I1, K] → [1, I1*K] for outer assemble.
                return reshape_to(ob, inner_result, {one, make_idx(I1K)}, "gather_inner_flat");
              });
          // Reshape [I0, I1*K] → [I0*I1, K].  Prevents Phase 3 and gives correct 2D layout.
          auto out_2d = reshape_to(prologue, outer_result, {make_idx(I0I1), make_idx(K)}, "gather_out");
          return ConversionResult{std::move(prologue), out_2d};
        }

        // ================================================================
        // Case 3  rank==3, dim==0 (first dim)
        // out[i0, i1, k] = inp[idx[i0, i1, k], i1, k]
        // Result tile: [I0*I1, I2] where tile[i0*I1+i1, k] = output[i0, i1, k].
        //
        // Uses flat-index gather to avoid intermediate tiles with I0 (potentially
        // non-8-aligned) columns, which would violate hardware 32-byte row alignment.
        // For each output row r = i0*I1+i1:
        //   inp_flat = inp[:, i1, :].flatten()  → [1, S0*S2]
        //   idx_row  = idx[i0, i1, :]           → [1, I2]
        //   flat_idx = idx_row * S2 + [0..I2-1] → [1, I2]
        //   out_row  = gather(inp_flat, flat_idx) → [1, I2]
        // ================================================================
        if (rank == 3 && norm_dim == 0) {
          // The flat-index lowering computes `idx_row * S2 + offset` in INT32 and
          // feeds that INT32 flat index into tile.gather. That only matches the
          // tgather b32 form (32-bit src, indices read as u32); a 2-byte src would
          // require the b16 form with 2-byte indices, which the flat index cannot
          // satisfy. Reject 16-bit src here rather than emit a width-mismatched
          // (silently corrupt) gather. Full 16-bit-src support would mirror the
          // scatter lowering (INT16 range tile + tile.cast narrow).
          CHECK_SPAN(input_dtype == DataType::FP32 || input_dtype == DataType::INT32, span)
              << "tensor.gather: rank-3 gather on dim 0 uses an INT32 flat index that only "
                 "matches the tgather b32 form (32-bit src); 16-bit src is not yet supported "
                 "on this axis. Got input dtype "
              << input_dtype.ToString();
          int64_t S0 = get_const(input_shape[0], "input.shape[0]");
          int64_t S2 = get_const(input_shape[2], "input.shape[2]");
          int64_t I0 = get_const(index_shape[0], "index.shape[0]");
          int64_t I1 = get_const(index_shape[1], "index.shape[1]");
          int64_t I2 = get_const(index_shape[2], "index.shape[2]");
          int64_t I0I1 = I0 * I1;
          int64_t S0S2 = S0 * S2;

          // Precompute constant range tile [0, 1, ..., I2-1] (shared across all loop iterations).
          std::vector<std::pair<std::string, std::any>> ci_kw = {{"dtype", DataType(DataType::INT32)}};
          auto range_1d = emit("tile.ci", {make_i32(0), MakeShapeTuple({one, make_idx(I2)}, span)}, ci_kw,
                               "gather_range");

          // Outer loop: r=0..I0*I1-1, accumulating [I0*I1, I2].
          auto result = make_loop(
              prologue, "gather_main", make_idx(I0I1), I0I1, I2, input_dtype,
              [&](const VarPtr& lv, const IterArgPtr& /*ia*/, std::vector<StmtPtr>& bs) -> VarPtr {
                auto i0_expr = MakeFloorDiv(lv, make_idx(I1), span);
                auto i1_expr = MakeFloorMod(lv, make_idx(I1), span);

                // Load inp[:, i1, :] → [S0, 1, I2] → [S0, I2] → [1, S0*I2].
                auto inp_ofs = std::make_shared<MakeTuple>(std::vector<ExprPtr>{zero, i1_expr, zero}, span);
                auto inp_sh = MakeShapeTuple({input_shape[0], one, input_shape[2]}, span);
                auto inp_raw = emit_load_or_slice(bs, input, inp_ofs, inp_sh, "gather_inp_raw");
                auto inp_2d = reshape_to(bs, inp_raw, {input_shape[0], input_shape[2]}, "gather_inp_2d");
                auto inp_flat = reshape_to(bs, inp_2d, {one, make_idx(S0S2)}, "gather_inp_flat");

                // Load idx[i0, i1, :] → [1, 1, I2] → [1, I2].
                auto idx_ofs =
                    std::make_shared<MakeTuple>(std::vector<ExprPtr>{i0_expr, i1_expr, zero}, span);
                auto idx_sh = MakeShapeTuple({one, one, index_shape[2]}, span);
                auto idx_raw = emit_load_or_slice(bs, index, idx_ofs, idx_sh, "gather_idx_raw");
                auto idx_row = reshape_to(bs, idx_raw, {one, index_shape[2]}, "gather_idx_row");

                // flat_idx[k] = idx_row[k] * S2 + k  →  selects inp_flat[flat_idx[k]].
                auto idx_sc = emit_to(bs, "tile.muls", {idx_row, make_i32(S2)}, {}, "gather_idx_s");
                auto flat_idx = emit_to(bs, "tile.add", {idx_sc, range_1d}, {}, "gather_fidx");

                return single_row_gather(bs, inp_flat, flat_idx, I2, "gather_row");
              });
          // Reshape [I0*I1, I2] is already the correct 2D layout; prevents Phase 3 optimization.
          auto out_2d = reshape_to(prologue, result, {make_idx(I0I1), make_idx(I2)}, "gather_out");
          return ConversionResult{std::move(prologue), out_2d};
        }

        // ================================================================
        // Case 4  rank==3, dim==1 (middle dim)
        // out[i0, i1, k] = inp[i0, idx[i0, i1, k], k]
        // Result tile: [I0*I1, I2] where tile[i0*I1+i1, k] = output[i0, i1, k].
        //
        // Uses flat-index gather to avoid intermediate tiles with I1 (potentially
        // non-8-aligned) columns, which would violate hardware 32-byte row alignment.
        // For each output row r = i0*I1+i1:
        //   inp_flat = inp[i0, :, :].flatten()  → [1, S1*S2]
        //   idx_row  = idx[i0, i1, :]           → [1, I2]
        //   flat_idx = idx_row * S2 + [0..I2-1] → [1, I2]
        //   out_row  = gather(inp_flat, flat_idx) → [1, I2]
        // ================================================================
        CHECK_SPAN(rank == 3 && norm_dim == 1, span) << "tensor.gather: unsupported (rank, dim) combination, "
                                                     << "got rank=" << rank << " norm_dim=" << norm_dim;

        // Same flat-index/INT32 limitation as the dim==0 case above — only the
        // tgather b32 form (32-bit src) is reachable. See that case for rationale.
        CHECK_SPAN(input_dtype == DataType::FP32 || input_dtype == DataType::INT32, span)
            << "tensor.gather: rank-3 gather on dim 1 uses an INT32 flat index that only "
               "matches the tgather b32 form (32-bit src); 16-bit src is not yet supported "
               "on this axis. Got input dtype "
            << input_dtype.ToString();

        {
          int64_t I0 = get_const(index_shape[0], "index.shape[0]");
          int64_t I1 = get_const(index_shape[1], "index.shape[1]");
          int64_t I2 = get_const(index_shape[2], "index.shape[2]");
          int64_t S1 = get_const(input_shape[1], "input.shape[1]");
          int64_t S2 = get_const(input_shape[2], "input.shape[2]");
          int64_t I0I1 = I0 * I1;
          int64_t S1S2 = S1 * S2;

          // Precompute constant range tile [0, 1, ..., I2-1] (shared across all loop iterations).
          std::vector<std::pair<std::string, std::any>> ci_kw = {{"dtype", DataType(DataType::INT32)}};
          auto range_1d = emit("tile.ci", {make_i32(0), MakeShapeTuple({one, make_idx(I2)}, span)}, ci_kw,
                               "gather_range");

          // Outer loop: r=0..I0*I1-1, accumulating [I0*I1, I2].
          auto result = make_loop(
              prologue, "gather_main", make_idx(I0I1), I0I1, I2, input_dtype,
              [&](const VarPtr& lv, const IterArgPtr& /*ia*/, std::vector<StmtPtr>& bs) -> VarPtr {
                auto i0_expr = MakeFloorDiv(lv, make_idx(I1), span);
                auto i1_expr = MakeFloorMod(lv, make_idx(I1), span);

                // Load inp[i0, :, :] → [1, S1, I2] → [S1, I2] → [1, S1*I2].
                auto inp_ofs = std::make_shared<MakeTuple>(std::vector<ExprPtr>{i0_expr, zero, zero}, span);
                auto inp_sh = MakeShapeTuple({one, input_shape[1], input_shape[2]}, span);
                auto inp_raw = emit_load_or_slice(bs, input, inp_ofs, inp_sh, "gather_inp_raw");
                auto inp_2d = reshape_to(bs, inp_raw, {input_shape[1], input_shape[2]}, "gather_inp_2d");
                auto inp_flat = reshape_to(bs, inp_2d, {one, make_idx(S1S2)}, "gather_inp_flat");

                // Load idx[i0, i1, :] → [1, 1, I2] → [1, I2].
                auto idx_ofs =
                    std::make_shared<MakeTuple>(std::vector<ExprPtr>{i0_expr, i1_expr, zero}, span);
                auto idx_sh = MakeShapeTuple({one, one, index_shape[2]}, span);
                auto idx_raw = emit_load_or_slice(bs, index, idx_ofs, idx_sh, "gather_idx_raw");
                auto idx_row = reshape_to(bs, idx_raw, {one, index_shape[2]}, "gather_idx_row");

                // flat_idx[k] = idx_row[k] * S2 + k  →  selects inp_flat[flat_idx[k]].
                auto idx_sc = emit_to(bs, "tile.muls", {idx_row, make_i32(S2)}, {}, "gather_idx_s");
                auto flat_idx = emit_to(bs, "tile.add", {idx_sc, range_1d}, {}, "gather_fidx");

                return single_row_gather(bs, inp_flat, flat_idx, I2, "gather_row");
              });

          // Reshape [I0*I1, I2] is already the correct 2D layout; prevents Phase 3 optimization.
          auto out_2d = reshape_to(prologue, result, {make_idx(I0I1), make_idx(I2)}, "gather_out");
          return ConversionResult{std::move(prologue), out_2d};
        }
      });

  // tensor.gather_compare → tile.gather_compare
  // Bridges input tensor into a Vec tile, synthesizes the UINT8 tmp workspace
  // tile, and emits a single tuple-typed `tile.gather_compare` call. kvalue is
  // a scalar threshold and passes through unchanged. The dst (gathered indices)
  // and cdst (per-row match counts) tile types are deduced into the call's
  // TupleType output; downstream init_memref allocates the backing buffers
  // from that TupleType.
  std::unordered_map<size_t, InputSpaceReq> gc_input_reqs = {
      {0, {BridgeSpaceOf({"tile.gather_compare"}, 0), std::nullopt}},
  };
  RegisterCustom(
      "tensor.gather_compare",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 2, span)
            << "tensor.gather_compare conversion expects 2 args (input, kvalue), got " << args.size();
        auto& op_reg = OpRegistry::GetInstance();

        auto src_tile = As<TileType>(args[0]->GetType());
        INTERNAL_CHECK_SPAN(src_tile, span)
            << "tensor.gather_compare conversion: input must be Vec tile after bridge, got "
            << args[0]->GetType()->TypeName();
        INTERNAL_CHECK_SPAN(src_tile->shape_.size() == 2, span)
            << "tensor.gather_compare conversion: input must be 2D, got rank " << src_tile->shape_.size();

        std::vector<StmtPtr> prologue;

        // The native compare gather writes a mask, an index table and converted
        // thresholds. Reserve the complete workspace before memory planning.
        auto scratch_shape = src_tile->shape_;
        const auto* context = PassContext::Current();
        const auto* backend =
            context
                ? context->TryGetBackend()
                : (backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr);
        const auto* spec = backend ? backend->GetExtension<backend::AscendTargetSpec>() : nullptr;
        if (spec && spec->toolchain.requires_level3_tmp_scratch) {
          const auto rows = As<ConstInt>(src_tile->shape_[0]);
          const auto cols = As<ConstInt>(src_tile->shape_[1]);
          const auto plan = rows && cols ? backend::PlanGatherCompareScratch(rows->value_, cols->value_,
                                                                             src_tile->dtype_.GetByte())
                                         : std::nullopt;
          CHECK_SPAN(plan, span) << "gather_compare requires a representable static scratch capacity";
          scratch_shape = {std::make_shared<ConstInt>(1, DataType::INDEX, span),
                           std::make_shared<ConstInt>(plan->bytes, DataType::INDEX, span)};
        }
        auto tmp_shape_tuple = std::make_shared<MakeTuple>(scratch_shape, span);
        std::vector<std::pair<std::string, std::any>> tmp_create_kwargs = {
            {"dtype", DataType(DataType::UINT8)}, {"target_memory", MemorySpace::Vec}};
        auto tmp_create = op_reg.Create("tile.create", {tmp_shape_tuple}, tmp_create_kwargs, span);
        auto tmp_var = std::make_shared<Var>("gc_tmp", tmp_create->GetType(), span);
        prologue.push_back(std::make_shared<AssignStmt>(tmp_var, tmp_create, span));

        // Forward only kwargs the tile op understands (cmp_mode, offset, out_cols, count_dtype).
        std::vector<std::pair<std::string, std::any>> tile_kwargs;
        tile_kwargs.reserve(kwargs.size());
        for (const auto& [k, v] : kwargs) {
          if (k == "cmp_mode" || k == "offset" || k == "out_cols" || k == "count_dtype") {
            tile_kwargs.emplace_back(k, v);
          }
        }

        std::vector<ExprPtr> tile_args = {args[0], args[1], tmp_var};
        auto tile_call = op_reg.Create("tile.gather_compare", tile_args, tile_kwargs, span);
        return ConversionResult{std::move(prologue), tile_call};
      },
      std::move(gc_input_reqs));
}

// ============================================================================
// Paged gather lowering: tensor.paged_gather -> fully-scalar per-row GM->on-chip
// load loop on the Cube core.
//
// For each gathered row i (i in [0, rows), rows = runtime indices count):
//   idx   = indices[i]                         (scalar GM read -> pto.load)
//   phys  = block_table[idx / block_size] * block_size + idx % block_size  (scalar)
//   row   = tile.load(src, [phys, col_off], [1, size], target_memory=space)  (GM->L1/UB)
//   acc'  = tile.assemble(acc, row, [i, 0])     (write row i into the on-chip tile)
// The bulk KV data goes GM->L1 directly (never UB); only the small index/page-table
// metadata is scalar-read from GM. Mirrors gitcode.com/cann/pypto experimental
// GatherInL1 (OpCoreType::AIC). The accumulator is sized statically by max_indices.
// ============================================================================
void OpConversionRegistry::RegisterPagedGatherOps() {
  RegisterCustom(
      "tensor.paged_gather",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 3, span)
            << "tensor.paged_gather conversion expects 3 args (src, indices, block_table), but got "
            << args.size();
        auto& op_reg = OpRegistry::GetInstance();
        const auto& src = args[0];
        const auto& indices = args[1];
        const auto& block_table = args[2];

        auto src_type = As<TensorType>(src->GetType());
        INTERNAL_CHECK_SPAN(src_type, span) << "tensor.paged_gather: src must be TensorType";
        auto idx_type = As<TensorType>(indices->GetType());
        INTERNAL_CHECK_SPAN(idx_type, span) << "tensor.paged_gather: indices must be TensorType";
        auto bt_type = As<TensorType>(block_table->GetType());
        INTERNAL_CHECK_SPAN(bt_type, span) << "tensor.paged_gather: block_table must be TensorType";

        int block_size = 0;
        int size = 0;
        int col_off = 0;
        int max_indices = 0;
        bool is_trans = false;
        MemorySpace space = MemorySpace::Mat;
        for (const auto& [k, v] : kwargs) {
          if (k == "block_size") {
            block_size = AnyCast<int>(v, "block_size");
          } else if (k == "size") {
            size = AnyCast<int>(v, "size");
          } else if (k == "col_off") {
            col_off = AnyCast<int>(v, "col_off");
          } else if (k == "max_indices") {
            max_indices = AnyCast<int>(v, "max_indices");
          } else if (k == "is_trans") {
            is_trans = AnyCast<bool>(v, "is_trans");
          } else if (k == "space") {
            space = AnyCast<MemorySpace>(v, "space");
          }
        }
        INTERNAL_CHECK_SPAN(block_size > 0 && size > 0 && max_indices > 0, span)
            << "tensor.paged_gather: block_size/size/max_indices must be set and positive";
        INTERNAL_CHECK_SPAN(!is_trans || space == MemorySpace::Mat, span)
            << "tensor.paged_gather: is_trans=true requires space=Mat (L1)";

        const DataType dtype = src_type->dtype_;
        auto make_idx = [&](int64_t value) -> ExprPtr {
          return std::make_shared<ConstInt>(value, DataType::INDEX, span);
        };
        auto make_tuple = [&](std::vector<ExprPtr> elems) -> ExprPtr {
          return std::make_shared<MakeTuple>(std::move(elems), span);
        };
        ExprPtr zero = make_idx(0);
        ExprPtr one = make_idx(1);
        ExprPtr bs = make_idx(block_size);

        std::vector<StmtPtr> prologue;

        // Runtime gathered-row count = last dim of indices (1D: [n]; 2D: [1, n]).
        // Read it via tensor.dim so the loop bound is a proper SSA scalar (works for
        // both static and dynamic index shapes and survives print/parse round-trip).
        const int64_t rows_axis = (idx_type->shape_.size() == 1) ? 0 : 1;
        // Static capacity guard: the accumulator holds at most `max_indices` rows,
        // so a compile-time-known indices length must not exceed it (otherwise
        // tile.gather_row would write out of bounds via dst_offset).
        if (auto rows_const = ir::As<ir::ConstInt>(idx_type->shape_[rows_axis])) {
          CHECK_SPAN(rows_const->value_ <= max_indices, span)
              << "tensor.paged_gather: indices length (" << rows_const->value_ << ") exceeds max_indices ("
              << max_indices << ")";
        }
        auto rows_call = op_reg.Create("tensor.dim", {indices, make_idx(rows_axis)}, span);
        auto rows = std::make_shared<Var>("pg_rows", rows_call->GetType(), span);
        prologue.push_back(std::make_shared<AssignStmt>(rows, rows_call, span));

        // 1) Allocate the static on-chip accumulator tile.
        std::vector<ExprPtr> acc_shape = is_trans
                                             ? std::vector<ExprPtr>{make_idx(size), make_idx(max_indices)}
                                             : std::vector<ExprPtr>{make_idx(max_indices), make_idx(size)};
        std::vector<std::pair<std::string, std::any>> create_kwargs = {{"dtype", dtype},
                                                                       {"target_memory", space}};
        auto acc_create =
            op_reg.Create("tile.create", {MakeShapeTuple(acc_shape, span)}, create_kwargs, span);
        auto acc_var = std::make_shared<Var>("paged_gather_acc", acc_create->GetType(), span);
        prologue.push_back(std::make_shared<AssignStmt>(acc_var, acc_create, span));

        // 2) Per-row loop carrying the accumulator tile.
        auto loop_var = std::make_shared<Var>("pg_i", std::make_shared<ScalarType>(DataType::INDEX), span);
        auto iter_arg = std::make_shared<IterArg>("paged_gather_iter", acc_create->GetType(), acc_var, span);
        auto return_var = std::make_shared<Var>("paged_gather_result", acc_create->GetType(), span);

        std::vector<StmtPtr> body;
        auto bind = [&](const std::string& name_hint, const ExprPtr& expr) -> ExprPtr {
          auto var = std::make_shared<Var>(name_hint, expr->GetType(), span);
          body.push_back(std::make_shared<AssignStmt>(var, expr, span));
          return var;
        };

        // idx = indices[i] (scalar GM read), cast to INDEX for address math.
        ExprPtr idx_read = (idx_type->shape_.size() == 1)
                               ? op_reg.Create("tensor.read", {indices, make_tuple({loop_var})}, span)
                               : op_reg.Create("tensor.read", {indices, make_tuple({zero, loop_var})}, span);
        auto idx_raw = bind("pg_idx_raw", idx_read);
        auto idx_i = bind("pg_idx", MakeCast(idx_raw, DataType::INDEX, span));
        auto block_id = bind("pg_blk", MakeFloorDiv(idx_i, bs, span));
        auto rem = bind("pg_rem", MakeFloorMod(idx_i, bs, span));

        // pblk = block_table[block_id] (scalar GM read), cast to INDEX.
        ExprPtr pblk_read =
            (bt_type->shape_.size() == 1)
                ? op_reg.Create("tensor.read", {block_table, make_tuple({block_id})}, span)
                : op_reg.Create("tensor.read", {block_table, make_tuple({zero, block_id})}, span);
        auto pblk_raw = bind("pg_pblk_raw", pblk_read);
        auto pblk = bind("pg_pblk", MakeCast(pblk_raw, DataType::INDEX, span));
        auto phys = bind("pg_phys", MakeAdd(MakeMul(pblk, bs, span), rem, span));

        // acc' = tile.gather_row(acc, src, dst_offset, src_offset, [1, size]).
        // Loads the physical GM row straight into the accumulator sub-region via
        // pto.subview + pto.tload (GM -> on-chip, no pto.tmov). DPS: writes acc in
        // place, so the loop-carried chain (init / iter_arg / yield / return_var)
        // keeps the accumulator's TileType throughout. is_trans places the row as a
        // column at [0, i]; otherwise as a row at [i, 0].
        ExprPtr dst_offset = is_trans ? make_tuple({zero, loop_var}) : make_tuple({loop_var, zero});
        ExprPtr src_offset = make_tuple({phys, make_idx(col_off)});
        auto row_shapes = MakeShapeTuple({one, make_idx(size)}, span);
        std::vector<std::pair<std::string, std::any>> gr_kwargs = {{"transpose", is_trans}};
        auto gr_call = op_reg.Create("tile.gather_row", {iter_arg, src, dst_offset, src_offset, row_shapes},
                                     gr_kwargs, span);
        auto gr_var = bind("pg_row", gr_call);
        auto loop_body =
            std::make_shared<ControlFlowBody>(std::move(body), std::vector<ExprPtr>{gr_var}, span);
        auto for_stmt =
            std::make_shared<ForStmt>(loop_var, zero, rows, one, std::vector<IterArgPtr>{iter_arg}, loop_body,
                                      std::vector<VarPtr>{return_var}, span);
        prologue.push_back(for_stmt);
        return ConversionResult{std::move(prologue), return_var};
      });

  // tensor.create_l1 -> tile.create(target_memory=Mat). The on-chip accumulator
  // for a kernel-driven paged gather_row; deduced as a TensorType at the tensor
  // level so it composes with tensor.matmul, lowered to an L1 (Mat) tile here.
  RegisterCustom(
      "tensor.create_l1",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 1, span)
            << "tensor.create_l1 conversion expects 1 arg (shape), but got " << args.size();
        auto& op_reg = OpRegistry::GetInstance();
        DataType dtype = DataType::FP32;
        bool transpose = false;
        for (const auto& [k, v] : kwargs) {
          if (k == "dtype") dtype = AnyCast<DataType>(v, "dtype");
          if (k == "transpose") transpose = AnyCast<bool>(v, "transpose");
        }
        std::vector<std::pair<std::string, std::any>> create_kwargs = {
            {"dtype", dtype}, {"target_memory", MemorySpace::Mat}, {"transpose", transpose}};
        auto create_call = op_reg.Create("tile.create", {args[0]}, create_kwargs, span);
        return ConversionResult{create_call};
      });

  // tensor.gather_row -> tile.gather_row (DPS, GM->on-chip per-row tload). The
  // accumulator (args[0]) has already been converted to a Mat tile; src (args[1])
  // stays GM (tensor.gather_row is in kSelfLoadingOps so it is not auto-bridged).
  RegisterCustom(
      "tensor.gather_row",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 5 || args.size() == 6, span)
            << "tensor.gather_row conversion expects 5-6 args (acc, src, dst_offset, src_offset, "
               "shapes[, valid_shape]), but got "
            << args.size();
        auto& op_reg = OpRegistry::GetInstance();
        // Both forms share the operand order and transfer attributes, including
        // explicit DEFAULT. Forward the read hint even for a dynamic valid_shape.
        auto gr_call = op_reg.Create("tile.gather_row", args, kwargs, span);
        return ConversionResult{gr_call};
      });
}

// ============================================================================
// Scatter lowering (mirror of gather, no compare-form).
//
// tensor.scatter (index form, MVP — rank-2, dim=-1 column scatter):
//   The framework auto-bridges (input, index, src) to Vec tiles via input_reqs.
//   We build the flattened per-element destination index from the column index
//   (flat_idx = index + i*dst_cols) and emit tile.scatter against the tile-level
//   DPS signature (dst, src, indexes), then reconstruct the DPS preserve with a
//   select blend. The surrounding pass wraps the tile result in a tile.store to
//   the output tensor param.
//
// tensor.scatter_mask: same idea — the mask-form scatter emission zero-fills the
//   whole dst before writing the selected columns, so it does not preserve dst
//   either. We reconstruct DPS preserve with the same zeroed-scatter + mask +
//   select blend, which also makes chaining two patterns into one dst sound.
// ============================================================================

void OpConversionRegistry::RegisterScatterOps() {
  // Same operand roles as tensor.scatter_update: `input` is the preserve
  // blend's else-operand, `index` feeds the flat index tile, `src` is scattered.
  std::unordered_map<size_t, InputSpaceReq> scatter_input_reqs = {
      {0, {BridgeSpaceOf({"tile.sel"}, 2), std::nullopt}},
      {1, {BridgeSpaceOf({"tile.scatter"}, 2), std::nullopt}},
      {2, {BridgeSpaceOf({"tile.scatter"}, 1), std::nullopt}},
  };
  RegisterCustom(
      "tensor.scatter",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 3, span)
            << "tensor.scatter conversion expects 3 args (input, index, src), got " << args.size();

        // Validate dim — MVP supports dim=-1 only (column scatter).
        int dim_val = GetKwargOr<int>(kwargs, "dim", -1);
        auto input_tile = As<TileType>(args[0]->GetType());
        auto idx_tile = As<TileType>(args[1]->GetType());
        auto src_tile = As<TileType>(args[2]->GetType());
        INTERNAL_CHECK_SPAN(input_tile && idx_tile && src_tile, span)
            << "tensor.scatter conversion: input/index/src must be Vec tiles after bridge";
        const int rank = static_cast<int>(input_tile->shape_.size());
        const int norm_dim = dim_val < 0 ? dim_val + rank : dim_val;
        INTERNAL_CHECK_SPAN(rank == 2 && norm_dim == rank - 1, span)
            << "tensor.scatter conversion currently supports rank-2 input with dim=-1 only, got "
            << "rank=" << rank << " dim=" << dim_val;

        // The hardware pto.tscatter scatters per *element* using flattened
        // destination indices: dst.flat[idx[i,j]] = src[i,j], looping over the
        // `idx` tile's valid [rows, cols]. The tensor-level API exposes the
        // gather-style column index (same shape as src): index[i,j] is the
        // destination *column* of src[i,j], with the row preserved (the
        // column-wise inverse of gather, out[i, index[i,j]] = src[i,j]). We
        // therefore turn the column index into the flattened index the hardware
        // expects by adding each row's flat base offset:
        //
        //   flat_idx[i, j] = i * dst_cols + index[i, j]
        //
        // Built via row_base[i] = i * dst_cols broadcast across columns:
        //   flat_idx = index + row_base   (row-broadcast add)
        auto& op_reg = OpRegistry::GetInstance();
        auto src_rows = As<ConstInt>(src_tile->shape_[0]);
        // `cols` is the flat-layout column count of the scattered destination.
        // input/output and the inner tile.scatter dst all share this width (S),
        // so reading it off `input` is equivalent to the dst column count used
        // in the `i * dst_cols` flat-index formula above.
        auto dst_cols_c = As<ConstInt>(input_tile->shape_[1]);
        INTERNAL_CHECK_SPAN(src_rows && dst_cols_c, span)
            << "tensor.scatter conversion requires static src rows and dst cols for index expansion";
        const int64_t n = src_rows->value_;
        const int64_t cols = dst_cols_c->value_;
        // Build the flat-index arithmetic in the index tile's own dtype so it
        // keeps satisfying the pto.tscatter element-size matching rule (INT32
        // for 4-byte dst, INT16 for 2/1-byte dst).
        const DataType idx_dtype = idx_tile->dtype_;

        // INT16 flat-index range guard. For 2-byte element dtypes the flattened
        // destination indices are INT16, whose largest representable value is
        // 32767. The biggest index this lowering produces is
        // (n-1)*cols + (cols-1) == n*cols - 1, so n*cols must stay <= 32768.
        // 4-byte dtypes use INT32 indices and are effectively unbounded here.
        // Without this check an oversized tile would silently overflow INT16 and
        // scatter to wrong addresses instead of failing loudly.
        if (idx_dtype == DataType::INT16) {
          // Bound via division so the product never overflows int64_t: rows is
          // capped so rows*cols stays <= 32768. cols is always > 0 here (a
          // 2-byte tile has at least one column), but guard against 0 anyway.
          const int64_t kMaxFlat = 32768;
          const int64_t max_rows = cols == 0 ? kMaxFlat : kMaxFlat / cols;
          CHECK_SPAN(n <= max_rows, span)
              << "tensor.scatter with element dtype " << input_tile->dtype_.ToString()
              << " uses INT16 flattened indices, but the destination is too large: rows(" << n << ") * cols("
              << cols << ") exceeds the INT16 index range (max flat index 32767, rows <= " << max_rows
              << "). Use a smaller tile or split the scatter into chunks.";
        }

        auto make_idx = [&](int64_t v) -> ExprPtr {
          return std::make_shared<ConstInt>(v, DataType::INDEX, span);
        };
        auto make_idx_dt = [&](int64_t v) -> ExprPtr {
          return std::make_shared<ConstInt>(v, idx_dtype, span);
        };
        ExprPtr one = make_idx(1);
        // tile.ci carries both attrs (dtype, descending); supply both so the
        // emitted Call matches the parser-reconstructed one on round-trip.
        std::vector<std::pair<std::string, std::any>> ci_kw = {{"dtype", idx_dtype}, {"descending", false}};

        std::vector<StmtPtr> prologue;
        auto emit = [&](const std::string& op_name, const std::vector<ExprPtr>& op_args,
                        const std::vector<std::pair<std::string, std::any>>& op_kwargs,
                        const std::string& name) -> VarPtr {
          auto call = op_kwargs.empty() ? op_reg.Create(op_name, op_args, span)
                                        : op_reg.Create(op_name, op_args, op_kwargs, span);
          auto var = std::make_shared<Var>(name, call->GetType(), span);
          prologue.push_back(std::make_shared<AssignStmt>(var, call, span));
          return var;
        };
        auto reshape_to = [&](const VarPtr& src, const std::vector<ExprPtr>& shape,
                              const std::string& name) -> VarPtr {
          return emit("tile.reshape", {src, MakeShapeTuple(shape, span)}, {}, name);
        };

        // flat_idx[i, j] = i * dst_cols + index[i, j], built from a per-row base
        // offset broadcast across the columns.
        ExprPtr flat_idx;
        if (n == 1) {
          // Single source row: the only row base offset is 0 * dst_cols = 0, so
          // the flat index equals the column index directly. Emitting the row
          // arange here would create a tile.ci of shape [1, 1], which trips the
          // pto.tci "innermost dim (Cols) != 1" ISA constraint (see
          // DeduceTileCiType in src/ir/op/tile_ops/memory.cpp). That constraint
          // is about column vectors, not a 1-row scatter, so skip the arange.
          flat_idx = args[1];
        } else {
          // row_arange[i] = i  (contiguous arange reshaped to [N, 1]).
          auto row_flat = emit("tile.ci", {make_idx_dt(0), MakeShapeTuple({one, make_idx(n)}, span)}, ci_kw,
                               "scatter_ci_rows");
          auto row_ar = reshape_to(row_flat, {make_idx(n), one}, "scatter_row_arange");
          // row_base[i] = i * dst_cols  (shape [N, 1]).
          auto row_base = emit("tile.muls", {row_ar, make_idx_dt(cols)}, {}, "scatter_row_base");
          // flat_idx[i, j] = index[i, j] + row_base[i]  (row-broadcast add → [N, K]).
          flat_idx = emit("tile.row_expand_add", {args[1], row_base}, {}, "scatter_flat_idx");
        }

        // pto.tscatter only writes the scattered positions and does NOT preserve
        // the destination's other elements (its `dst` operand is treated as
        // write-only), so unwritten coordinates would read back as garbage/zero
        // instead of keeping `input`. PTOAS confirmed this is the machine
        // instruction's behaviour (dst is not RMW), so we permanently
        // reconstruct the preserve semantics on the PyPTO side with a select —
        // which, unlike a multiply-based blend (`input * mask`), emits no
        // pto.tmul (A2/A3 tmul rejects bf16/i8):
        //
        //   scattered = scatter(zeros,   src,  flat_idx)  # src @written, 0 @unwritten
        //   mask      = scatter(zeros_m, ones,  flat_idx)  # 1   @written, 0 @unwritten
        //   pred      = (mask != 0)                         # packed predicate
        //   out       = sel(pred, scattered, input)         # written→scattered, else→input
        //
        // Both scatters MUST use a zeroed base: pto.tscatter zeros unwritten
        // slots, so only a zero base survives to mark the unwritten positions.
        const DataType dt = input_tile->dtype_;
        auto dst_rows_c = As<ConstInt>(input_tile->shape_[0]);
        auto src_cols_c = As<ConstInt>(src_tile->shape_[1]);
        INTERNAL_CHECK_SPAN(dst_rows_c && src_cols_c, span)
            << "tensor.scatter conversion requires static dst rows and src cols for the preserve blend";
        const int64_t m = dst_rows_c->value_;
        const int64_t k = src_cols_c->value_;

        // The mask scatter reuses `flat_idx`, so its element size must match
        // `dt` (else the pto.tscatter index-size rule breaks); within that size
        // pick a compare-friendly type so tile.cmps is well-defined for any
        // supported `dt` (e.g. bf16 → f16 mask).
        const int dt_bytes = static_cast<int>(dt.GetBit()) / 8;
        const DataType mask_dt = (dt_bytes == 4)   ? DataType(DataType::FP32)
                                 : (dt_bytes == 2) ? DataType(DataType::FP16)
                                                   : DataType(DataType::INT8);

        auto make_full = [&](const DataType& fdt, int64_t rows, int64_t cols_, double v,
                             const std::string& name) -> VarPtr {
          ExprPtr val = fdt.IsFloat()
                            ? ExprPtr(std::make_shared<ConstFloat>(v, fdt, span))
                            : ExprPtr(std::make_shared<ConstInt>(static_cast<int64_t>(v), fdt, span));
          std::vector<std::pair<std::string, std::any>> full_kw = {{"dtype", fdt}};
          return emit("tile.full", {MakeShapeTuple({make_idx(rows), make_idx(cols_)}, span), val}, full_kw,
                      name);
        };

        // scattered[*, *] = scatter src into a zeroed [dst_rows, dst_cols] base.
        auto values_zero = make_full(dt, m, cols, 0.0, "scatter_values_zero");
        auto scattered = emit("tile.scatter", {values_zero, args[2], flat_idx}, {}, "scatter_values");
        // mask[*, *] = scatter ones into a zeroed base (1 @written, 0 @unwritten).
        auto mask_zero = make_full(mask_dt, m, cols, 0.0, "scatter_mask_zero");
        auto ones_src = make_full(mask_dt, n, k, 1.0, "scatter_ones");
        auto mask = emit("tile.scatter", {mask_zero, ones_src, flat_idx}, {}, "scatter_mask");
        // pred = (mask != 0)  → packed predicate mask (NE = cmp_type 1).
        ExprPtr zero_scalar = mask_dt.IsFloat() ? ExprPtr(std::make_shared<ConstFloat>(0.0, mask_dt, span))
                                                : ExprPtr(std::make_shared<ConstInt>(0, mask_dt, span));
        std::vector<std::pair<std::string, std::any>> cmp_kw = {{"cmp_type", 1}};
        auto pred = emit("tile.cmps", {mask, zero_scalar}, cmp_kw, "scatter_pred");
        // tmp = TSEL scratch tile (UINT32 [1,16] on level3 backends).
        const auto tsel_scratch = tile_conversion_utils::TselScratchSpec();
        std::vector<std::pair<std::string, std::any>> tmp_kw = {{"dtype", tsel_scratch.dtype},
                                                                {"target_memory", MemorySpace::Vec}};
        auto tmp = emit("tile.create", {MakeShapeTuple({one, make_idx(tsel_scratch.cols)}, span)}, tmp_kw,
                        "scatter_sel_tmp");
        // out = sel(pred, scattered, input, tmp): scattered @written, input @unwritten.
        auto out_call = op_reg.Create("tile.sel", {pred, scattered, args[0], tmp}, span);
        return ConversionResult{std::move(prologue), out_call};
      },
      std::move(scatter_input_reqs));

  // `input` is the mask-scatter source; `dst` is the preserve blend's
  // else-operand, reached through tile.sel rather than tile.scatter_mask.
  std::unordered_map<size_t, InputSpaceReq> scatter_mask_input_reqs = {
      {0, {BridgeSpaceOf({"tile.scatter_mask"}, 1), std::nullopt}},
      {1, {BridgeSpaceOf({"tile.sel"}, 2), std::nullopt}},
  };
  RegisterCustom(
      "tensor.scatter_mask",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 2, span)
            << "tensor.scatter_mask conversion expects 2 args (input, dst), got " << args.size();
        auto& op_reg = OpRegistry::GetInstance();
        auto input_tile = As<TileType>(args[0]->GetType());
        auto dst_tile = As<TileType>(args[1]->GetType());
        INTERNAL_CHECK_SPAN(input_tile && dst_tile, span)
            << "tensor.scatter_mask conversion: input/dst must be Vec tiles after bridge";

        // The mask-form scatter emission zero-fills the entire dst tile before
        // writing the mask-selected columns, so it does NOT preserve dst's
        // unselected columns — they read back as 0. To
        // honour the DPS preserve contract (and make chaining two patterns into
        // one dst sound), reconstruct preserve on the PyPTO side with the same
        // zeroed-scatter + mask + select blend as the index form:
        //
        //   scattered = scatter_mask(zeros,   input)  # input @selected, 0 @unselected
        //   mask      = scatter_mask(zeros_m, ones)   # 1     @selected, 0 @unselected
        //   pred      = (mask != 0)                    # packed predicate
        //   out       = sel(pred, scattered, dst)      # selected→scattered, else→dst
        auto in_rows = As<ConstInt>(input_tile->shape_[0]);
        auto in_cols = As<ConstInt>(input_tile->shape_[1]);
        auto dst_cols_c = As<ConstInt>(dst_tile->shape_[1]);
        INTERNAL_CHECK_SPAN(in_rows && in_cols && dst_cols_c, span)
            << "tensor.scatter_mask conversion requires static shapes for the preserve blend";
        const int64_t b = in_rows->value_;
        const int64_t c = in_cols->value_;
        const int64_t dst_cols = dst_cols_c->value_;
        const DataType dt = dst_tile->dtype_;

        // Mask blend dtype: a compare-friendly type within dst's element size
        // (bf16 → f16) so tile.cmps is well-defined for any supported dtype.
        const int dt_bytes = static_cast<int>(dt.GetBit()) / 8;
        const DataType mask_dt = (dt_bytes == 4)   ? DataType(DataType::FP32)
                                 : (dt_bytes == 2) ? DataType(DataType::FP16)
                                                   : DataType(DataType::INT8);

        auto make_idx = [&](int64_t v) -> ExprPtr {
          return std::make_shared<ConstInt>(v, DataType::INDEX, span);
        };
        std::vector<StmtPtr> prologue;
        auto emit = [&](const std::string& op_name, const std::vector<ExprPtr>& op_args,
                        const std::vector<std::pair<std::string, std::any>>& op_kwargs,
                        const std::string& name) -> VarPtr {
          auto call = op_kwargs.empty() ? op_reg.Create(op_name, op_args, span)
                                        : op_reg.Create(op_name, op_args, op_kwargs, span);
          auto var = std::make_shared<Var>(name, call->GetType(), span);
          prologue.push_back(std::make_shared<AssignStmt>(var, call, span));
          return var;
        };
        auto make_full = [&](const DataType& fdt, int64_t rows, int64_t cols_, double v,
                             const std::string& name) -> VarPtr {
          ExprPtr val = fdt.IsFloat()
                            ? ExprPtr(std::make_shared<ConstFloat>(v, fdt, span))
                            : ExprPtr(std::make_shared<ConstInt>(static_cast<int64_t>(v), fdt, span));
          return emit("tile.full", {MakeShapeTuple({make_idx(rows), make_idx(cols_)}, span), val},
                      {{"dtype", fdt}}, name);
        };

        // scattered = input written into the mask-selected columns of a zeroed dst.
        auto values_zero = make_full(dt, b, dst_cols, 0.0, "scatter_mask_values_zero");
        auto scattered = emit("tile.scatter_mask", {values_zero, args[0]}, kwargs, "scatter_mask_values");
        // mask = ones written into the same selected columns of a zeroed base.
        auto mask_zero = make_full(mask_dt, b, dst_cols, 0.0, "scatter_mask_mask_zero");
        auto ones_src = make_full(mask_dt, b, c, 1.0, "scatter_mask_ones");
        auto mask = emit("tile.scatter_mask", {mask_zero, ones_src}, kwargs, "scatter_mask_mask");
        // pred = (mask != 0)  → packed predicate (NE = cmp_type 1).
        ExprPtr zero_scalar = mask_dt.IsFloat() ? ExprPtr(std::make_shared<ConstFloat>(0.0, mask_dt, span))
                                                : ExprPtr(std::make_shared<ConstInt>(0, mask_dt, span));
        auto pred = emit("tile.cmps", {mask, zero_scalar}, {{"cmp_type", 1}}, "scatter_mask_pred");
        // tmp = TSEL scratch tile (UINT32 [1,16] on level3 backends).
        const auto tsel_scratch = tile_conversion_utils::TselScratchSpec();
        auto tmp = emit("tile.create", {MakeShapeTuple({make_idx(1), make_idx(tsel_scratch.cols)}, span)},
                        {{"dtype", tsel_scratch.dtype}, {"target_memory", MemorySpace::Vec}},
                        "scatter_mask_sel_tmp");
        // out = sel(pred, scattered, dst, tmp): scattered @selected, dst @unselected.
        auto out_call = op_reg.Create("tile.sel", {pred, scattered, args[1], tmp}, span);
        return ConversionResult{std::move(prologue), out_call};
      },
      std::move(scatter_mask_input_reqs));
}

// ============================================================================
// Tensor compare op: lower to packed mask + tile.full(one/zero) + tile.sel.
// Dispatches to tile.cmp (tensor-vs-tensor) or tile.cmps (tensor-vs-scalar)
// based on the rhs operand type — there is no tensor.cmps front-end op.
// ============================================================================

void OpConversionRegistry::RegisterCmpOps() {
  auto CmpConv = [](const std::vector<ExprPtr>& args,
                    const std::vector<std::pair<std::string, std::any>>& kwargs,
                    const Span& span) -> ConversionResult {
    auto& op_reg = OpRegistry::GetInstance();
    auto lhs_tile = As<TileType>(args[0]->GetType());
    INTERNAL_CHECK_SPAN(lhs_tile, span)
        << "tensor.cmp conversion: lhs must be TileType after memory promotion, got "
        << args[0]->GetType()->TypeName();

    std::string tile_cmp_op;
    std::vector<ExprPtr> result_shape;
    DataType result_dtype = lhs_tile->dtype_;
    if (auto rhs_tile = As<TileType>(args[1]->GetType())) {
      tile_cmp_op = "tile.cmp";
      auto broadcast_result = BroadcastShapes(lhs_tile->shape_, rhs_tile->shape_);
      INTERNAL_CHECK_SPAN(broadcast_result.success, span)
          << "tensor.cmp conversion: incompatible shapes " << FormatShape(lhs_tile->shape_) << " and "
          << FormatShape(rhs_tile->shape_);
      result_shape = broadcast_result.shape;
      auto promoted = PromoteDataTypes(lhs_tile->dtype_, rhs_tile->dtype_);
      INTERNAL_CHECK_SPAN(promoted, span)
          << "tensor.cmp conversion: incompatible dtypes " << lhs_tile->dtype_.ToString() << " and "
          << rhs_tile->dtype_.ToString();
      result_dtype = *promoted;
    } else if (auto rhs_scalar = As<ScalarType>(args[1]->GetType())) {
      tile_cmp_op = "tile.cmps";
      result_shape = lhs_tile->shape_;
      auto promoted = PromoteDataTypes(lhs_tile->dtype_, rhs_scalar->dtype_);
      INTERNAL_CHECK_SPAN(promoted, span)
          << "tensor.cmp conversion: incompatible dtypes " << lhs_tile->dtype_.ToString() << " and "
          << rhs_scalar->dtype_.ToString();
      result_dtype = *promoted;
    } else {
      INTERNAL_UNREACHABLE_SPAN(span) << "tensor.cmp conversion: rhs must be TileType or ScalarType, got "
                                      << args[1]->GetType()->TypeName();
    }

    std::vector<StmtPtr> prologue;

    auto mask_call = op_reg.Create(tile_cmp_op, args, kwargs, span);
    auto mask_var = std::make_shared<Var>("cmp_mask", mask_call->GetType(), span);
    prologue.push_back(std::make_shared<AssignStmt>(mask_var, mask_call, span));

    auto shape_tuple = std::make_shared<MakeTuple>(result_shape, span);
    auto make_full = [&](double v, const std::string& name) {
      std::vector<std::pair<std::string, std::any>> kw = {{"dtype", result_dtype}};
      ExprPtr val = result_dtype.IsFloat()
                        ? ExprPtr(std::make_shared<ConstFloat>(v, result_dtype, span))
                        : ExprPtr(std::make_shared<ConstInt>(static_cast<int64_t>(v), result_dtype, span));
      auto call = op_reg.Create("tile.full", {shape_tuple, val}, kw, span);
      auto var = std::make_shared<Var>(name, call->GetType(), span);
      prologue.push_back(std::make_shared<AssignStmt>(var, call, span));
      // The packed predicate inherits the lhs valid region. Full 0/1 tiles
      // would ask TSEL to read mask bits outside that region on a tail tile.
      // Keep the logical element extents here, not the mask's packed byte width.
      // set_validshape is 2D-only. Do not turn an expanded lhs broadcast
      // into a partial result; that path still needs broadcast-aware masks.
      const auto valid_shape = GetValidShape(lhs_tile);
      if (result_shape.size() == 2 && ValidExtentsEqual(lhs_tile->shape_, result_shape) &&
          !ValidExtentsEqual(valid_shape, result_shape)) {
        std::vector<ExprPtr> valid_args = {var};
        valid_args.insert(valid_args.end(), valid_shape.begin(), valid_shape.end());
        auto valid_call = op_reg.Create("tile.set_validshape", valid_args, span);
        auto valid_var = std::make_shared<Var>(name + "_valid", valid_call->GetType(), span);
        prologue.push_back(std::make_shared<AssignStmt>(valid_var, valid_call, span));
        return valid_var;
      }
      return var;
    };
    auto one_var = make_full(1.0, "cmp_one");
    auto zero_var = make_full(0.0, "cmp_zero");

    const auto tsel_scratch = tile_conversion_utils::TselScratchSpec();
    std::vector<ExprPtr> tmp_shape_dims = {
        std::make_shared<ConstInt>(1, DataType::INDEX, span),
        std::make_shared<ConstInt>(tsel_scratch.cols, DataType::INDEX, span)};
    auto tmp_shape_tuple = std::make_shared<MakeTuple>(tmp_shape_dims, span);
    std::vector<std::pair<std::string, std::any>> tmp_kw = {{"dtype", tsel_scratch.dtype},
                                                            {"target_memory", MemorySpace::Vec}};
    auto tmp_call = op_reg.Create("tile.create", {tmp_shape_tuple}, tmp_kw, span);
    auto tmp_var = std::make_shared<Var>("cmp_tmp", tmp_call->GetType(), span);
    prologue.push_back(std::make_shared<AssignStmt>(tmp_var, tmp_call, span));

    auto sel_call = op_reg.Create("tile.sel", {mask_var, one_var, zero_var, tmp_var}, span);
    return ConversionResult{std::move(prologue), sel_call};
  };

  RegisterCustom("tensor.cmp", CmpConv);
}

// ============================================================================
// Distributed (pld.*) ops: synthesise auxiliary tile scratch buffers so the
// memory allocator assigns UB addresses before codegen (--pto-level=level3)
// ============================================================================

namespace {

// Build the 2-D [rows, cols] VEC staging-tile shape tuple for a put/get
// transfer. Flattens the N-D transfer shape (rows = product(leading dims),
// cols = innermost dim). When the user supplied chunk_rows / chunk_cols attrs
// (0 = unset), caps the staging tile to that sub-tile so pto-isa TPUT/TGET
// auto-chunks the full transfer through it — transfers larger than UB no longer
// need a full-size staging tile. Oversized chunk values are clamped to the
// flattened extent (a no-op single transfer).
//
// The transfer extent may be dynamic (a runtime sub-extent of the fixed
// window). A dynamic flattened dim must be bounded by the corresponding static
// chunk (the staging tile is statically allocated in UB) — the deducer's
// ValidateDynamicTransferHasChunk has already enforced this, so a missing chunk
// here is a compiler bug.
ExprPtr MakeTputStageShape(const std::vector<ExprPtr>& transfer_shape,
                           const std::vector<std::pair<std::string, std::any>>& kwargs, const Span& span,
                           const char* op_name) {
  const int chunk_rows = GetKwargOr<int>(kwargs, "chunk_rows", 0);
  const int chunk_cols = GetKwargOr<int>(kwargs, "chunk_cols", 0);

  // cols = innermost dim (chunk_cols caps it; chunk_cols bounds it when dynamic).
  int64_t cols_val;
  if (auto last = As<ConstInt>(transfer_shape.back())) {
    cols_val = (chunk_cols > 0) ? std::min<int64_t>(last->value_, chunk_cols) : last->value_;
  } else {
    INTERNAL_CHECK_SPAN(chunk_cols > 0, span)
        << op_name << ": dynamic innermost transfer dim requires a static chunk_cols";
    cols_val = chunk_cols;
  }

  // rows = product(leading dims) (chunk_rows caps it; bounds it when any leading
  // dim is dynamic).
  int64_t rows_prod = 1;
  bool rows_static = true;
  for (size_t i = 0; i + 1 < transfer_shape.size(); ++i) {
    if (auto d = As<ConstInt>(transfer_shape[i])) {
      rows_prod *= d->value_;
    } else {
      rows_static = false;
    }
  }
  int64_t rows_val;
  if (rows_static) {
    rows_val = (chunk_rows > 0) ? std::min<int64_t>(rows_prod, chunk_rows) : rows_prod;
  } else {
    INTERNAL_CHECK_SPAN(chunk_rows > 0, span)
        << op_name << ": dynamic leading transfer dim requires a static chunk_rows";
    rows_val = chunk_rows;
  }

  auto rows_expr = std::make_shared<ConstInt>(rows_val, DataType::INDEX, span);
  auto cols_expr = std::make_shared<ConstInt>(cols_val, DataType::INDEX, span);
  return std::make_shared<MakeTuple>(std::vector<ExprPtr>{rows_expr, cols_expr}, span);
}

// Drop the staging-only chunk_rows / chunk_cols / pipeline attrs before
// forwarding the remaining kwargs (e.g. put's `atomic`) to the tile-level op —
// the stage tile's shape encodes the chunk and the presence of a second stage
// tile encodes the pipeline, so the tile-level op needs neither attr of its own.
std::vector<std::pair<std::string, std::any>> StripChunkKwargs(
    const std::vector<std::pair<std::string, std::any>>& kwargs) {
  std::vector<std::pair<std::string, std::any>> out;
  out.reserve(kwargs.size());
  for (const auto& kv : kwargs) {
    if (kv.first == "chunk_rows" || kv.first == "chunk_cols" || kv.first == "pipeline") continue;
    out.push_back(kv);
  }
  return out;
}

}  // namespace

void OpConversionRegistry::RegisterDistributedOps() {
  // pld.tensor.remote_store -> pld.tile.remote_store, 1:1 (the same shape as
  // tensor.aiv_shard -> tile.aiv_shard: one op, two IR levels, identical
  // argument surface, so no argument can be silently dropped by the lowering).
  //
  // The InputSpaceReq is what makes the op total on its src. BridgeInputSpaces
  // only rewrites TensorType operands, so:
  //   - a computed value has already been lowered to a tile by its producer
  //     earlier in this pass and passes straight through, keeping whatever space
  //     it computed in (Vec or Acc — both are legal pto.tstore sources);
  //   - a src still resident in GM is auto-bridged with a natural tile.load into
  //     Vec, and a tensor.slice producer is loaded directly into Vec by the
  //     consumer-driven path.
  RegisterSimple("pld.tensor.remote_store", "pld.tile.remote_store",
                 {{0, {BridgeSpaceOf({"pld.tile.remote_store"}, 0), std::nullopt}}});

  // Materialize the workspace at the constructor, in its original control-flow
  // region. Both assigned and discarded constructors take this path.
  RegisterCustom(
      "pld.system.make_session",
      [](const std::vector<ExprPtr>& args, const auto& kwargs, const Span& span) -> ConversionResult {
        auto& registry = OpRegistry::GetInstance();
        const bool rdma = GetKwargOr<int>(kwargs, "engine", 0) == static_cast<int>(CommEngine::kRDMA);
        if (!rdma || args.size() != 1) {
          return ConversionResult(registry.Create("pld.system.make_session", args, kwargs, span));
        }
        auto dim = [&](int64_t n) { return std::make_shared<ConstInt>(n, DataType::INDEX, span); };
        auto shape = MakeShapeTuple({dim(1), dim(kRdmaScratchBytes)}, span);
        auto create = registry.Create(
            "tile.create", {shape}, {{"dtype", DataType::UINT8}, {"target_memory", MemorySpace::Vec}}, span);
        auto scratch = std::make_shared<Var>("rdma_scratch", create->GetType(), span);
        auto session = registry.Create("pld.system.make_session", {args[0], scratch}, kwargs, span);
        return ConversionResult({std::make_shared<AssignStmt>(scratch, create, span)}, session);
      });

  // Keep both GM endpoints and the original destination/event tuple. The
  // explicit workspace use keeps UB live through the session's last submit.
  auto event_transfer = [](const char* tile_op) -> ContextualConversionFunc {
    return [tile_op](const std::vector<ExprPtr>& args, const auto& kwargs, const Span& span,
                     const ConversionContext& context) {
      INTERNAL_CHECK_SPAN(args.size() == 4, span)
          << "Tensor event transfers require (dst, peer, src, session)";
      auto operands = args;
      auto scratch = context.session_scratch.find(args[3]);
      if (scratch != context.session_scratch.end()) operands.push_back(scratch->second);
      return ConversionResult(OpRegistry::GetInstance().CreateInternal(tile_op, operands, kwargs, span));
    };
  };
  RegisterCustom("pld.tensor.put_async_event", event_transfer("pld.tile.put_async"));
  RegisterCustom("pld.tensor.get_async_event", event_transfer("pld.tile.get_async"));

  // pld.tensor.put -> tile.create(stage) + pld.tile.put(dst, peer, src, stage).
  // Stage shape is [rows, cols] with rows = product(leading dims), cols =
  // innermost dim: the 2-D-flattened transfer extent codegen previously
  // synthesized inline. For subregion put, use the explicit transfer shape
  // rather than the full dst window shape and forward offsets/shape to
  // pld.tile.put.
  RegisterCustom(
      "pld.tensor.put",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 3 || args.size() == 6, span)
            << "pld.tensor.put conversion expects 3 args (dst, peer, src) or 6 "
               "(dst, peer, src, dst_offsets, src_offsets, shape), got "
            << args.size();
        auto& op_reg = OpRegistry::GetInstance();

        auto dst_type = As<DistributedTensorType>(args[0]->GetType());
        INTERNAL_CHECK_SPAN(dst_type, span)
            << "pld.tensor.put conversion: dst must be DistributedTensorType, got "
            << args[0]->GetType()->TypeName();

        // A tile-typed src means the author pushed a *computed* value: its
        // producer lowered to a tile earlier in this pass. TPUT needs two GM
        // descriptors (the staging tile it takes is its own bounce buffer, not a
        // data source), so there is no lowering here. Reject at the op the author
        // actually wrote — deferring to pld.tile.put's deducer produces
        // "pld.tile.put src must be a Tensor..." naming an internal op, and the
        // put-only args below (atomic, chunking, src_offsets) would be silently
        // dropped by any tile-level fallback.
        CHECK_SPAN(!As<TileType>(args[2]->GetType()), span)
            << "pld.tensor.put src must be a GM tensor, but got a computed value that lowers to a "
               "tile: TPUT transfers between two GM regions, and a UB tile has no GM address. "
               "Use pld.tensor.remote_store(src, target, peer, offsets) to push a computed value "
               "straight to a peer (pld.remote_store dispatches to it automatically).";
        std::vector<ExprPtr> transfer_shape = dst_type->shape_;
        if (args.size() == 6) {
          auto shape_tuple_arg = As<MakeTuple>(args[5]);
          INTERNAL_CHECK_SPAN(shape_tuple_arg, span) << "pld.tensor.put conversion: shape must be MakeTuple";
          transfer_shape = shape_tuple_arg->elements_;
        }
        INTERNAL_CHECK_SPAN(!transfer_shape.empty(), span)
            << "pld.tensor.put conversion: transfer shape requires rank >= 1";

        // Flatten N-D to [rows, cols] and (optionally) cap to the chunk attrs so
        // pto-isa TPUT auto-chunks the full transfer through a sub-tile.
        auto shape_tuple = MakeTputStageShape(transfer_shape, kwargs, span, "pld.tensor.put conversion");

        std::vector<std::pair<std::string, std::any>> create_kwargs = {{"dtype", dst_type->dtype_},
                                                                       {"target_memory", MemorySpace::Vec}};
        std::vector<StmtPtr> prologue;
        // Materialize one (single-buffer) or two (pipeline / ping-pong) VEC
        // staging tiles. Two distinct tile.create Vars give the memory allocator
        // two non-overlapping UB addresses, satisfying pto-isa's ping/pong
        // constraint. `pipeline` was validated (both chunk dims set) by the
        // deducer; here it only selects the buffer count.
        const bool pipeline = GetKwargOr<bool>(kwargs, "pipeline", false);
        auto make_stage = [&](const char* hint) -> ExprPtr {
          auto create_call = op_reg.Create("tile.create", {shape_tuple}, create_kwargs, span);
          auto v = std::make_shared<Var>(hint, create_call->GetType(), span);
          prologue.push_back(std::make_shared<AssignStmt>(v, create_call, span));
          return v;
        };

        std::vector<ExprPtr> put_args{args[0], args[1], args[2],
                                      make_stage(pipeline ? "tput_stage_ping" : "tput_stage")};
        if (pipeline) {
          put_args.push_back(make_stage("tput_stage_pong"));
        }
        if (args.size() == 6) {
          put_args.insert(put_args.end(), args.begin() + 3, args.end());
        }
        // chunk_* / pipeline attrs are consumed by the stage sizing/count above;
        // forward only the tile-level op's own attrs (atomic).
        auto put_call = op_reg.Create("pld.tile.put", put_args, StripChunkKwargs(kwargs), span);
        return ConversionResult{std::move(prologue), put_call};
      });

  // pld.tensor.get -> tile.create(stage) + pld.tile.get(dst, peer, src, stage).
  // Mirror pld.tensor.put so the TGET VEC bounce buffer is allocated by the IR
  // memory pipeline instead of being synthesized as an unaddressed codegen-only
  // tile. Subregion get uses the explicit transfer shape.
  RegisterCustom(
      "pld.tensor.get",
      [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs,
         const Span& span) -> ConversionResult {
        INTERNAL_CHECK_SPAN(args.size() == 3 || args.size() == 6, span)
            << "pld.tensor.get conversion expects 3 args (dst, peer, src) or 6 "
               "(dst, peer, src, dst_offsets, src_offsets, shape), got "
            << args.size();
        // Only the optional chunk_rows / chunk_cols / pipeline staging attrs are
        // accepted here; they are consumed by the stage sizing / count below
        // (not forwarded to the tile-level op).
        auto& op_reg = OpRegistry::GetInstance();

        auto dst_type = AsTensorTypeLike(args[0]->GetType());
        INTERNAL_CHECK_SPAN(dst_type, span)
            << "pld.tensor.get conversion: dst must be Tensor or DistributedTensor, got "
            << args[0]->GetType()->TypeName();
        std::vector<ExprPtr> transfer_shape = dst_type->shape_;
        if (args.size() == 6) {
          auto shape_tuple_arg = As<MakeTuple>(args[5]);
          INTERNAL_CHECK_SPAN(shape_tuple_arg, span) << "pld.tensor.get conversion: shape must be MakeTuple";
          transfer_shape = shape_tuple_arg->elements_;
        }
        INTERNAL_CHECK_SPAN(!transfer_shape.empty(), span)
            << "pld.tensor.get conversion: transfer shape requires rank >= 1";

        // Flatten N-D to [rows, cols] and (optionally) cap to the chunk attrs so
        // pto-isa TGET auto-chunks the full transfer through a sub-tile.
        auto shape_tuple = MakeTputStageShape(transfer_shape, kwargs, span, "pld.tensor.get conversion");

        std::vector<std::pair<std::string, std::any>> create_kwargs = {{"dtype", dst_type->dtype_},
                                                                       {"target_memory", MemorySpace::Vec}};
        std::vector<StmtPtr> prologue;
        // One (single-buffer) or two (pipeline / ping-pong) VEC staging tiles —
        // mirror the put path. `pipeline` validated (both chunk dims) by the
        // deducer.
        const bool pipeline = GetKwargOr<bool>(kwargs, "pipeline", false);
        auto make_stage = [&](const char* hint) -> ExprPtr {
          auto create_call = op_reg.Create("tile.create", {shape_tuple}, create_kwargs, span);
          auto v = std::make_shared<Var>(hint, create_call->GetType(), span);
          prologue.push_back(std::make_shared<AssignStmt>(v, create_call, span));
          return v;
        };

        std::vector<ExprPtr> get_args{args[0], args[1], args[2],
                                      make_stage(pipeline ? "tget_stage_ping" : "tget_stage")};
        if (pipeline) {
          get_args.push_back(make_stage("tget_stage_pong"));
        }
        if (args.size() == 6) {
          get_args.insert(get_args.end(), args.begin() + 3, args.end());
        }
        // No kwargs forwarded: pld.tensor.get's only attrs are chunk_rows /
        // chunk_cols / pipeline, all consumed by the stage sizing/count above;
        // pld.tile.get registers no attrs. (put forwards `atomic`.)
        auto get_call = op_reg.Create("pld.tile.get", get_args, span);
        return ConversionResult{std::move(prologue), get_call};
      });
}

// ============================================================================
// Cross-core split-axis ops: tensor.aiv_shard / tensor.aic_gather
// ============================================================================
// High-level (@pl.jit / pl.spmd) author-facing shard / gather emitted inside a
// ``for aiv_id in pl.split_aiv(...)`` region. Each lowers 1:1 to its tile op
// (tile.aiv_shard / tile.aic_gather). LowerAutoVectorSplit prepares their explicit
// boundary valid extents, then ExpandMixedKernel lowers them to cross-core pipes.
//
// Boundary memory space. The tile-level split deducer (DeduceSplitReshape)
// intentionally leaves it null (returns a TileType with a null memref / null
// memory_space), because the deduction fixpoint must not inherit an input-side
// layout. OpRegistry::Create then fills that null from the CONSUMER-side memory
// the tile op declares via set_output_memory (cross_core.cpp): Vec for the C->V
// aiv_shard (AIV pops into UB), Mat for the V->C aic_gather (AIC pops into L1).
// So this converter attaches nothing of its own — it just asserts the space
// arrived. The gather must retain Mat to match the V->C tpop emitted by
// ExpandMixedKernel; assigning Vec to both directions would violate that contract.
//
// No InputSpaceReq. The realistic (region-only) operand is an on-chip tile — a
// cube Acc matmul result for aiv_shard, a Vec vector-compute result for
// aic_gather — already lowered to a TileType earlier in this same pass, so it
// reaches the converter tile-typed and passes straight into the tile op (the tile
// deducer accepts any 2D TileType regardless of memory space). aiv_shard / gather
// ARE the cross-core transfer, so no tile.load should be synthesized; adding a Vec
// InputSpaceReq would inject a spurious Vec load and force a cube input to Vec,
// violating the Acc-to-Vec boundary contract. Distributed operands were
// rejected upstream (parser + tensor deducer), so only a plain TileType arrives.
void OpConversionRegistry::RegisterCrossCoreOps() {
  auto convert = [](const std::string& tile_op) -> ConversionFunc {
    return [tile_op](const std::vector<ExprPtr>& args,
                     const std::vector<std::pair<std::string, std::any>>& kwargs,
                     const Span& span) -> ConversionResult {
      INTERNAL_CHECK_SPAN(args.size() == 1, span)
          << "Internal error: " << tile_op << " conversion expects 1 arg, got " << args.size();
      auto& op_reg = OpRegistry::GetInstance();
      // args[0] is already tile-typed here (its producer lowered earlier in this
      // pass); the tile deducer forwards the "split" attr and halves/doubles the
      // split-axis extent.
      // The boundary memory needs no re-attachment here: the split deducer leaves
      // the space null, and Create fills it from the tile op's set_output_memory
      // declaration (Vec for the shard, Mat for the gather).
      auto call = op_reg.Create(tile_op, args, kwargs, span);
      auto tt = As<TileType>(call->GetType());
      INTERNAL_CHECK_SPAN(tt && tt->memory_space_.has_value(), span)
          << "Internal error: OpRegistry::Create left " << tile_op
          << " without a memory space; it must fill the space-less deduced TileType from the op's "
             "set_output_memory declaration";
      return ConversionResult{call};
    };
  };
  RegisterCustom("tensor.aiv_shard", convert("tile.aiv_shard"));
  RegisterCustom("tensor.aic_gather", convert("tile.aic_gather"));
}

void OpConversionRegistry::RegisterSimple(const std::string& from_op, const std::string& to_op,
                                          std::unordered_map<size_t, InputSpaceReq> input_reqs) {
  // Capture to_op by value for the lambda
  ConversionFunc func = [to_op](const std::vector<ExprPtr>& args,
                                const std::vector<std::pair<std::string, std::any>>& kwargs,
                                const Span& span) -> ConversionResult {
    auto& reg = OpRegistry::GetInstance();
    CallPtr call;
    if (kwargs.empty()) {
      call = reg.Create(to_op, args, span);
    } else {
      call = reg.Create(to_op, args, kwargs, span);
    }
    return ConversionResult{call};
  };
  RegisterCustom(from_op, std::move(func), std::move(input_reqs));
}

void OpConversionRegistry::RegisterCustom(const std::string& from_op, ConversionFunc func,
                                          std::unordered_map<size_t, InputSpaceReq> input_reqs) {
  RegisterCustom(
      from_op,
      [func = std::move(func)](const std::vector<ExprPtr>& args,
                               const std::vector<std::pair<std::string, std::any>>& kwargs, const Span& span,
                               const ConversionContext&) { return func(args, kwargs, span); },
      std::move(input_reqs));
}

void OpConversionRegistry::RegisterCustom(const std::string& from_op, ContextualConversionFunc func,
                                          std::unordered_map<size_t, InputSpaceReq> input_reqs) {
  conversions_[from_op] = ConversionEntry{std::move(func), std::move(input_reqs)};
}

const ConversionEntry* OpConversionRegistry::Lookup(const std::string& op_name) const {
  auto it = conversions_.find(op_name);
  if (it == conversions_.end()) {
    return nullptr;
  }
  return &it->second;
}

bool OpConversionRegistry::HasConversion(const std::string& op_name) const {
  return conversions_.count(op_name) > 0;
}

}  // namespace ir
}  // namespace pypto
