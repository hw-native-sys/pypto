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
 * @file pto_ops_crosscore.cpp
 * @brief PTO codegen registration for cross-core (TPUSH/TPOP/TFREE/pipe) ops.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <ios>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_capabilities.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/codegen/codegen_base.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/acc_push_epilogue.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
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

using pto_ops_detail::AsPto;
using pto_ops_detail::CheckSafeIdentifier;
using pto_ops_detail::EmitIndexOperand;

static bool IsSameDimExpr(const ExprPtr& lhs, const ExprPtr& rhs) {
  if (lhs == rhs) {
    return true;
  }
  auto lhs_const = As<ir::ConstInt>(lhs);
  auto rhs_const = As<ir::ConstInt>(rhs);
  return lhs_const && rhs_const && lhs_const->value_ == rhs_const->value_;
}

static std::shared_ptr<const ir::TileType> GetTpushTileType(const ExprPtr& tile_expr) {
  if (auto tile_type = ir::GetTileTypeWithMemRef(tile_expr->GetType())) {
    return tile_type;
  }
  return As<ir::TileType>(tile_expr->GetType());
}

static bool EmitTpushTransportValidShape(const char* target, const CallPtr& op, codegen::PTOCodegen& codegen,
                                         const std::string& tile_buf, const std::string& tile_type,
                                         int split) {
  // split == 0 normally means no cross-core split. Two physical FIFO cases
  // still require a box-normalized transport: partial Acc->Vec payloads and
  // the 910 no-split dual-AIV dispatch path. The latter
  // (function attr `dual_aiv_dispatch`) runs the producer on TWO AIV subblocks
  // that share one FIFO slot while the single cube consumer pops the FULL
  // slot. If the producer narrowed its valid_shape (e.g. set_validshape on a
  // partial attention block), the un-narrowed rows/cols of the slot stay stale
  // and feed garbage into the consumer's matmul. So for that mode we must
  // still transport the full box, exactly as for split==1/2 — this extends
  // PR #1454's fix to the split==0 dual-dispatch case.
  auto source_tile_type = GetTpushTileType(op->args_[0]);
  if (!source_tile_type || source_tile_type->shape_.size() < 2) {
    return false;
  }
  const bool dual_aiv_no_split = (split == 0) && codegen.IsDualAivDispatchFunction() &&
                                 codegen.GetBackend()
                                     .RequireExtension<AscendTargetSpec>()
                                     .kernel_abi.requires_no_split_dual_aiv_dispatch;
  const bool acc_to_vec =
      std::string_view(target) == "aiv" && source_tile_type->GetMemorySpace() == ir::MemorySpace::Acc;
  const bool acc_to_vec_no_split = (split == 0) && acc_to_vec;
  if ((split == 0 && !dual_aiv_no_split && !acc_to_vec_no_split) || tile_buf.empty() || tile_type.empty()) {
    return false;
  }

  const auto tile_view = ir::tile_view_semantics::GetEffectiveTileView(*source_tile_type);
  if (tile_view.valid_shape.size() < 2) {
    return false;
  }
  const bool compact_acc_to_vec = acc_to_vec && tile_view.compact == ir::CompactMode::normal;
  // Where the transported row count IS the lane partition (a dual-mode TMOV that
  // hands each lane half the pushed rows), a split push has to carry the box.
  const bool lanes_locate_own_band = !codegen.GetBackend()
                                          .RequireExtension<AscendCrossCoreSpec>()
                                          .splits_cube_to_vector_transport_in_hardware;

  // The default transport is the producer's full box on both axes. Columns
  // always need it: the FIFO slot's row pitch is the transported column count,
  // and both the pop's GM stride and LEFT_RIGHT's lane offset assume the box,
  // so a narrowed column range would mis-stride every row after the first.
  // Localization back to the user's logical valid happens on the consumer side
  // via LocalizeValidDimForSplit.
  const auto& shape = source_tile_type->shape_;
  const auto& valid_shape = tile_view.valid_shape;
  ExprPtr transport_row = shape[0];
  ExprPtr transport_col = shape[1];

  // The ROW extent of an Acc -> Vec push, by contrast, is never needed past
  // validRow where each lane locates its own band in a GM slot (A2/A3). No lane
  // reads a slot row at or beyond it as data: a split lane's band is
  // `clamp(V - lane * S, 0, S)` rows starting at `lane * S` (the balanced
  // `S = ceil(V / 2)` when the extent is static, the box half when it is
  // deferred), so every band ends at or before row V, and an empty tile remains
  // an empty protocol operation that must not be widened at all. Where the push
  // splits the rows in hardware instead, the box is what places lane 1 at the
  // box half, so a split push keeps it (and a compact tile is refused below).
  //
  // For a no-split push, and for a compact tile at a split whose lanes locate
  // their own band, the row extent must in fact stay exactly as the producer
  // wrote it. Every L0C reader
  // derives its source pitch from validRow -- `ceil(validRow/16)*16` for a
  // compact tile, `TileData::Rows` otherwise (pto-isa `tstore_common.hpp`,
  // `TStoreAccNz2nd`) -- and `mad` laid the result out at the pitch implied by
  // the L0A operand's *valid* rows (`TMatmul.hpp`:
  // `uint16_t m = aMatrix.GetValidRow()`). Widening the rows here re-derives
  // that pitch from the physical box, so TPUSH walks L0C at a stride `mad`
  // never wrote at: with a 64-row box valid to 16 the push picks up N-fractal 4j
  // for every fractal j, silently corrupting the valid rows (issue #2510; at a
  // split, 1792 of 2048 valid elements). A non-compact tile reads at `Rows`
  // either way, so its split transport keeps the full box.
  if (acc_to_vec_no_split || (split != 0 && compact_acc_to_vec && lanes_locate_own_band)) {
    for (const auto& valid_dim : valid_shape) {
      if (auto dim_const = As<ir::ConstInt>(valid_dim); dim_const && dim_const->value_ == 0) {
        return false;
      }
    }
    transport_row = valid_shape[0];
  }

  // For the 910 no-split dual-AIV path there is NO genuine cross-core row
  // split: subblock 0 runs the full computation while subblock 1 is a
  // pipe-balancing replay whose tile carries valid_shape (0, 0). So here we
  // widen the COLUMNS only -- carrying the producer's fillpad'd cols >=
  // valid_col, which fixes the stale-col feed into the consumer matmul --
  // while PRESERVING the producer's row valid_shape. Widening the rows to the
  // full box would push subblock-1's garbage rows into the shared FIFO slot
  // and race/overwrite subblock-0's real data. Genuine split==1/2 paths keep
  // widening both axes because the row split is real there.
  if (dual_aiv_no_split) {
    transport_row = valid_shape[0];
    // A statically-zero-row producer IS the subblock-1 pipe-balancing replay:
    // it moves no data regardless of the column box, so a col-widening
    // transport is pure overhead AND (on 910) perturbs the shared-slot
    // dual-AIV merge -- emitting it regressed the cross_core_v2c_nosplit
    // golden. Only the real subblock-0 push (non-zero rows, possibly narrowed
    // by set_validshape) needs the full-column transport.
    if (auto row_const = As<ir::ConstInt>(transport_row); row_const && row_const->value_ == 0) {
      return false;
    }
  }

  // A push that splits its rows in hardware must carry the box, but a compact
  // tile read at the box's pitch is not what `mad` wrote. The two requirements
  // are mutually exclusive there, so the shape is refused rather than lowered
  // into skewed data -- unless the two pitches coincide (a single-fractal-block
  // accumulator, `ceil(validRow/16)*16 == Rows`).
  CHECK_SPAN(!(split != 0 && compact_acc_to_vec && !lanes_locate_own_band) ||
                 ir::AccPitchesCoincide(valid_shape[0], shape[0]),
             op->span_)
      << "a row-narrowed matmul accumulator cannot cross a split Cube-to-Vector boundary on this "
      << "backend: its split push hands each vector lane half of the transported rows, so it must "
      << "transport the full physical box, while mad wrote L0C at the pitch implied by the matmul's "
      << "valid rows. Either drop the row narrowing on the matmul's left operand (narrow the result "
      << "with pl.set_validshape instead), or route the accumulator through GM and dequantize it in a "
      << "second scope.";

  if (IsSameDimExpr(transport_row, valid_shape[0]) && IsSameDimExpr(transport_col, valid_shape[1])) {
    return false;
  }

  std::string row = EmitIndexOperand(codegen, transport_row, "tpush transport valid_row");
  std::string col = EmitIndexOperand(codegen, transport_col, "tpush transport valid_col");
  codegen.Emit("pto.set_validshape " + tile_buf + ", " + row + ", " + col + " : " + tile_type);
  return true;
}

static void EmitLogicalTpushValidShapeRestore(const CallPtr& op, codegen::PTOCodegen& codegen,
                                              const std::string& tile_buf, const std::string& tile_type) {
  auto source_tile_type = GetTpushTileType(op->args_[0]);
  INTERNAL_CHECK(source_tile_type) << "Internal error: tpush validShape restore requires a TileType source";
  const auto tile_view = ir::tile_view_semantics::GetEffectiveTileView(*source_tile_type);
  INTERNAL_CHECK(tile_view.valid_shape.size() >= 2)
      << "Internal error: tpush validShape restore requires rank-2 validShape";
  const auto& valid_shape = tile_view.valid_shape;
  std::string row = EmitIndexOperand(codegen, valid_shape[0], "tpush logical valid_row");
  std::string col = EmitIndexOperand(codegen, valid_shape[1], "tpush logical valid_col");
  codegen.Emit("pto.set_validshape " + tile_buf + ", " + row + ", " + col + " : " + tile_type);
}

static std::string FormatFrontendPipeAttrs(const CallPtr& op, int split) {
  std::ostringstream oss;
  oss << "{";
  if (op->HasKwarg("id")) {
    const int id = op->GetKwarg<int>("id", 0);
    CHECK(id >= 0) << "Frontend pipe 'id' attribute must be non-negative, got " << id;
    oss << "id = " << id << ", ";
  }
  oss << "split = " << split << "}";
  return oss.str();
}

// SSBUF addresses and synchronization flags belong to PTOAS. Emit the
// frontend protocol in one module so it can pair endpoint-local pipe IDs.
enum class CtrlAction { Init, Push, Pop, Free };

static BackendCodegenFunc CtrlCodegen(AscendPtoTarget target, bool cube, CtrlAction action) {
  return [target, cube, action](const CallPtr& op, codegen::CodegenBase& base) -> std::string {
    auto& cg = AsPto(base);
    CHECK_SPAN(target == AscendPtoTarget::kA5, op->span_) << "Control pipes require A5 EmitC";
    CHECK_SPAN(cube ? cg.IsAICFunction() : cg.IsAIVFunction(), op->span_)
        << op->op_->name_ << " requires an " << (cube ? "AIC" : "AIV") << " function";
    if (action == CtrlAction::Init) {
      std::ostringstream init;
      init << "pto." << (cube ? "aic" : "aiv") << "_initialize_pipe {id = " << op->GetKwarg<int>("id", 0)
           << ", dir_mask = " << op->GetKwarg<int>("dir_mask")
           << ", slot_num = " << op->GetKwarg<int>("slot_num")
           << ", channel = " << std::quoted(op->GetKwarg<std::string>("channel")) << ", peer_func = @"
           << op->GetKwarg<std::string>("peer_func")
           << ", ctrl = #pto.ctrl_pipe<payload = i32, aivs = " << op->GetKwarg<std::string>("aivs")
           << ", merge = " << op->GetKwarg<std::string>("merge") << std::boolalpha
           << ", enable_forward = " << op->GetKwarg<bool>("enable_forward", true)
           << ", enable_backward = " << op->GetKwarg<bool>("enable_backward", true) << ">} ()";
      cg.Emit(init.str());
      return "";
    }
    const std::string peer = cube ? "aiv" : "aic";
    const auto attrs = FormatFrontendPipeAttrs(op, 0);
    // The frontend accepts only signless i32. Preserve all UINT32 bits.
    if (action == CtrlAction::Push) {
      const auto value = cg.GetExprAsCode(op->args_.at(0));
      const auto word = cg.NewNamedTemp("ctrl_word");
      cg.Emit(word + " = builtin.unrealized_conversion_cast " + value + " : ui32 to i32");
      cg.Emit("pto.tpush_to_" + peer + "(" + word + " : i32) " + attrs);
    } else if (action == CtrlAction::Pop) {
      const auto word = cg.NewNamedTemp("ctrl_word");
      cg.Emit(word + " = pto.tpop_from_" + peer + " " + attrs + " -> i32");
      const auto result = cg.GetCurrentResultTarget();
      if (!result.empty()) {
        cg.Emit(result + " = builtin.unrealized_conversion_cast " + word + " : i32 to ui32");
      }
    } else {
      cg.Emit("pto.tfree_from_" + peer + " " + attrs);
    }
    return "";
  };
}

static std::string FormatInitializePipeAttrs(const CallPtr& op, int dir_mask, int slot_size,
                                             const AscendCrossCoreSpec& spec) {
  const bool epilogue = op->HasKwarg("c2v_dtype");
  const bool relu = op->GetKwarg<bool>("pre_relu", false);
  CHECK_SPAN(!relu || epilogue, op->span_) << "pre_relu requires an explicit c2v_dtype";
  CHECK_SPAN(!epilogue || (dir_mask == 1 && spec.supports_c2v_fixpipe_epilogue), op->span_)
      << "C2V epilogues require an A5 C2V-only pipe (dir_mask=1)";
  const auto dtype = op->GetKwarg<DataType>("c2v_dtype", DataType::FP32);
  CHECK_SPAN(!epilogue || dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16,
             op->span_)
      << "c2v_dtype must be FP32, FP16, or BF16, got " << dtype.ToString();
  std::ostringstream oss;
  oss << "{";
  if (op->HasKwarg("id")) {
    const int id = op->GetKwarg<int>("id", 0);
    CHECK(id >= 0) << "Frontend initialize_pipe 'id' attribute must be non-negative, got " << id;
    oss << "id = " << id << ", ";
  }
  oss << "dir_mask = " << dir_mask << ", slot_size = " << slot_size;
  if (op->HasKwarg("slot_num")) {
    const int slot_num = op->GetKwarg<int>("slot_num", 0);
    CHECK(slot_num > 0) << "Frontend initialize_pipe 'slot_num' attribute must be positive, got " << slot_num;
    oss << ", slot_num = " << slot_num;
  }
  if (op->HasKwarg("local_slot_num")) {
    const int local_slot_num = op->GetKwarg<int>("local_slot_num", 0);
    CHECK(local_slot_num > 0) << "Frontend initialize_pipe 'local_slot_num' attribute must be positive, got "
                              << local_slot_num;
    oss << ", local_slot_num = " << local_slot_num;
  }
  if (epilogue) {
    // This is a per-pipe contract, not a per-push setting. PTOAS validates the
    // peer initializer, FP32 Acc producer and typed non-split consumer together.
    const char* quant = dtype == DataType::BF16   ? "f32_bf16"
                        : dtype == DataType::FP16 ? "f32_f16"
                                                  : "no_convert";
    oss << ", nosplit = true, acc_push_epilogue = #pto.acc_push_epilogue<layout = nz2nd, quant = " << quant
        << ", relu = " << (relu ? "normal_relu" : "no_relu") << ">";
  } else {
    if (op->HasKwarg("nosplit")) {
      oss << ", nosplit = " << (op->GetKwarg<bool>("nosplit", false) ? "true" : "false");
    }
    if (op->HasKwarg("acc_push_epilogue")) {
      const auto e = op->GetKwarg<ir::AccPushEpilogue>("acc_push_epilogue");
      const auto schema_error = ir::ValidateAccPushEpilogue(e);
      INTERNAL_CHECK_SPAN(schema_error.empty(), op->span_) << "Internal error: " << schema_error;
      oss << ", acc_push_epilogue = #pto.acc_push_epilogue<layout = " << e.at("layout")
          << ", quant = " << e.at("quant") << ", relu = " << e.at("relu") << ">";
    }
  }
  oss << "}";
  return oss.str();
}

static std::string EmitAivLaneOperand(const CallPtr& op, codegen::PTOCodegen& codegen,
                                      const ir::TypePtr& entry_type, int split) {
  const auto& lane = op->args_.back();
  auto scalar = As<ScalarType>(lane->GetType());
  CHECK_SPAN(scalar && scalar->dtype_ == DataType::INT64, op->span_)
      << "aiv_subblockid requires an INT64 scalar; explicitly cast other scalar dtypes";
  CHECK_SPAN(split >= 1 && split <= 4, op->span_) << "aiv_subblockid requires split=1, 2, 3, or 4";
  auto tile = As<ir::TileType>(entry_type);
  CHECK_SPAN(tile && tile->GetMemorySpace() == ir::MemorySpace::Vec, op->span_)
      << "aiv_subblockid requires an AIV-side Vec Tile entry; GlobalTensor is unsupported";
  if (auto value = As<ir::ConstInt>(lane)) {
    CHECK_SPAN(value->value_ == 0 || value->value_ == 1, op->span_)
        << "aiv_subblockid must be 0 or 1, got " << value->value_;
  }
  return " aiv_subblockid(" + codegen.GetExprAsCode(lane) + ")";
}

// Global entries carry a live GM descriptor. TALLOC/TPOP assign its slot
// address; the caller schedules the actual TSTORE/TLOAD before TPUSH/TFREE.
static std::string EmitGlobalEntry(const CallPtr& op, codegen::PTOCodegen& codegen, const char* peer,
                                   bool producer) {
  const int id = op->GetKwarg<int>("id", 0);
  const int split = op->GetKwarg<int>("split", 0);
  const auto init = codegen.GetGlobalEntryPipe(id);
  CHECK_SPAN(init, op->span_) << op->op_->name_ << " requires initialization with gm_slot_tensor for pipe "
                              << id;
  const bool v2c = std::string_view(peer) == (producer ? "aic" : "aiv");
  CHECK_SPAN(std::string_view(peer) == "aiv" ? codegen.IsAICFunction() : codegen.IsAIVFunction(), op->span_)
      << op->op_->name_ << " must run on the core opposite to its peer";
  CHECK_SPAN(init->GetKwarg<int>("dir_mask") == (v2c ? 2 : 1), op->span_)
      << "GM FIFO entry direction mismatch";
  CHECK_SPAN(split == 0 || split == 1, op->span_) << "GM FIFO entry supports split=0 or row split=1";
  const auto result = codegen.GetCurrentResultVar();
  INTERNAL_CHECK_SPAN(result, op->span_) << "A GM FIFO entry must bind a Tensor";
  const auto type = AsTensorTypeLike(result->GetType());
  CHECK_SPAN(type && type->shape_.size() == 2, op->span_) << "GM FIFO entry requires a static 2D Tensor";
  const auto rows = As<ir::ConstInt>(type->shape_[0]);
  const auto cols = As<ir::ConstInt>(type->shape_[1]);
  const auto bits = type->dtype_.GetBit();
  const int lanes = split == 1 && !codegen.IsAICFunction() ? 2 : 1;
  const int bytes = init->GetKwarg<int>("slot_size");
  CHECK_SPAN(rows && cols && rows->value_ > 0 && cols->value_ > 0 && bits >= 8 && bits % 8 == 0 &&
                 rows->value_ <= bytes / lanes / (bits / 8) / cols->value_,
             op->span_)
      << "GM FIFO entry does not fit the configured slot_size";
  const std::string ssa = codegen.GetCurrentResultTarget();
  codegen.RegisterFifoEntry(result, ssa, id, split, producer);
  codegen.Emit(ssa + " = pto." + (producer ? "talloc_to_" : "tpop_from_") + peer + " " +
               FormatFrontendPipeAttrs(op, split) + " -> " +
               codegen.GetTensorViewTypeString(type.get(), ssa));
  return "";
}

static std::string EmitGlobalEntryRelease(const CallPtr& op, codegen::PTOCodegen& codegen, const char* peer,
                                          bool producer) {
  CHECK_SPAN(std::string_view(peer) == "aiv" ? codegen.IsAICFunction() : codegen.IsAIVFunction(), op->span_)
      << op->op_->name_ << " must run on the core opposite to its peer";
  auto entry = AsVarLike(op->args_.front());
  INTERNAL_CHECK_SPAN(entry, op->span_) << "A GM FIFO entry requires an SSA descriptor";
  auto view = codegen.GetOrCreateTensorView(entry);
  codegen.CheckFifoEntry(op, view, producer);
  const auto type = AsTensorTypeLike(entry->GetType());
  codegen.Emit(std::string("pto.") + (producer ? "tpush_to_" : "tfree_from_") + peer + "(" + view + " : " +
               codegen.GetTensorViewTypeString(type.get(), view) + ") " +
               FormatFrontendPipeAttrs(op, op->GetKwarg<int>("split", 0)));
  return "";
}

static std::string MakeTpushCodegenPTO(const char* target, const CallPtr& op,
                                       codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  const std::string op_name = std::string("tpush_to_") + target;

  const bool aiv_side = std::string_view(target) == "aic";
  const bool buffer_push = ir::IsOp(op, "buffer.peer_push");
  INTERNAL_CHECK_SPAN(
      buffer_push ? op->args_.size() == 2 : (op->args_.size() == 1 || (aiv_side && op->args_.size() == 2)),
      op->span_)
      << op_name << " requires a tile and, on AIV only, an optional aiv_subblockid operand";
  auto tile = AsVarLike(op->args_[0]);
  INTERNAL_CHECK_SPAN(tile, op->span_) << op_name << " first argument must be a Var or IterArg";

  const int split = op->GetKwarg<int>("split", buffer_push ? 0 : -1);
  const std::string lane =
      !buffer_push && op->args_.size() == 2 ? EmitAivLaneOperand(op, codegen, tile->GetType(), split) : "";
  if (AsTensorTypeLike(tile->GetType())) {
    CHECK_SPAN(!op->HasKwarg("lane_stride"), op->span_) << "GM FIFO entries use the physical lane stride";
    return EmitGlobalEntryRelease(op, codegen, target, true);
  }
  CHECK_SPAN(!codegen.GetGlobalEntryPipe(op->GetKwarg<int>("id", 0)), op->span_)
      << "gm_slot_tensor pipe requires Tensor entries on every transfer";
  if (std::string_view(target) == "aiv" && codegen.GetC2VPipeDtype(op->GetKwarg<int>("id", 0)).has_value()) {
    auto source = GetTpushTileType(op->args_[0]);
    auto buffer = As<ir::BufferType>(op->args_[0]->GetType());
    CHECK_SPAN(
        (source && source->dtype_ == DataType::FP32 && source->GetMemorySpace() == ir::MemorySpace::Acc) ||
            (buffer && buffer->dtype_ == DataType::FP32 && buffer->memory_space_ == ir::MemorySpace::Acc),
        op->span_)
        << "C2V epilogue producer must push an FP32 Acc tile";
  }

  CHECK(ir::IsValidSplitCode(split))
      << op_name
      << " requires 'split' attribute (0=none, 1=up-down, 2=left-right, 3=up-down/odd, "
         "4=left-right/odd), got "
      << split;
  CHECK(!(ir::IsOddSplitCode(split) && std::string_view(target) == "aic"))
      << op_name << ": pto-isa has no odd split for the Vector -> Cube direction (split = " << split
      << "). Only the Cube -> Vector shard splits an odd axis.";

  std::string tile_buf = codegen.GetExprAsCode(op->args_[0]);
  std::string tile_type = codegen.GetExprTypeAnnotation(op->args_[0]);
  // FixPipe divides the extent it reads. Keeping the compact Acc's valid rows
  // both preserves MAD's pitch and places each half at the start of its lane's slot.
  const bool split_valid_rows =
      std::string_view(target) == "aiv" && split == ir::kSplitUpDown &&
      codegen.GetBackend()
          .RequireExtension<AscendCrossCoreSpec>()
          .splits_cube_to_vector_transport_in_hardware &&
      !codegen.GetC2VPipeDtype(op->GetKwarg<int>("id", 0)).has_value() && !op->HasKwarg("lane_stride") &&
      ir::cross_core_pipe::GetA5C2VRowTailBoxStride(op->args_[0]->GetType()).has_value();
  const bool restore_valid_shape =
      !split_valid_rows && EmitTpushTransportValidShape(target, op, codegen, tile_buf, tile_type, split);
  std::ostringstream oss;
  oss << "pto.tpush_to_" << target << "(" << tile_buf;
  if (!tile_type.empty()) {
    oss << " : " << tile_type;
  }
  oss << ") " << FormatFrontendPipeAttrs(op, split) << lane;
  codegen.Emit(oss.str());
  if (restore_valid_shape) {
    EmitLogicalTpushValidShapeRestore(op, codegen, tile_buf, tile_type);
  }

  return "";
}

// tile.tpop_from_{aic,aiv}: Pop a tile another core pushed. `target` is "aic"
// (from Cube into Vector) or "aiv" (from Vector into Cube).
static std::string MakeTpopCodegenPTO(
    const char* target, const CallPtr& op, codegen::CodegenBase& codegen_base,
    const std::optional<std::pair<std::string, std::string>>& buffer_valid = std::nullopt) {
  auto& codegen = AsPto(codegen_base);
  const std::string op_name = std::string("tpop_from_") + target;

  const bool aiv_side = std::string_view(target) == "aic";
  INTERNAL_CHECK_SPAN(
      buffer_valid ? op->args_.size() == 2 : (op->args_.empty() || (aiv_side && op->args_.size() == 1)),
      op->span_)
      << op_name << " accepts only an optional AIV-side aiv_subblockid operand";

  const int split = op->GetKwarg<int>("split", 0);
  const auto entry_type = AsTensorTypeLike(op->GetType());
  const auto result_tile_type = codegen.GetCurrentResultTileType();
  const std::string lane =
      buffer_valid || op->args_.empty()
          ? ""
          : EmitAivLaneOperand(op, codegen, entry_type ? op->GetType() : ir::TypePtr(result_tile_type),
                               split);
  if (entry_type) {
    CHECK_SPAN(!op->HasKwarg("lane_stride"), op->span_) << "GM FIFO entries use the physical lane stride";
    return EmitGlobalEntry(op, codegen, target, false);
  }
  CHECK_SPAN(!codegen.GetGlobalEntryPipe(op->GetKwarg<int>("id", 0)), op->span_)
      << "gm_slot_tensor pipe requires Tensor entries on every transfer";
  if (std::string_view(target) == "aic") {
    if (auto dtype = codegen.GetC2VPipeDtype(op->GetKwarg<int>("id", 0))) {
      auto result = codegen.GetCurrentResultTileType();
      auto buffer = As<ir::BufferType>(op->GetType());
      CHECK_SPAN((result && result->dtype_ == *dtype) || (buffer && buffer->dtype_ == *dtype), op->span_)
          << "C2V pop dtype must match the initializer's c2v_dtype=" << dtype->ToString();
    }
  }

  CHECK(ir::IsValidSplitCode(split))
      << op_name
      << " requires 'split' attribute (0=none, 1=up-down, 2=left-right, 3=up-down/odd, "
         "4=left-right/odd), got "
      << split;
  CHECK(!(ir::IsOddSplitCode(split) && std::string_view(target) == "aiv"))
      << op_name << ": pto-isa has no odd split for the Vector -> Cube direction (split = " << split
      << "). Only the Cube -> Vector shard splits an odd axis.";

  std::string result_buf = codegen.GetCurrentResultTarget();
  INTERNAL_CHECK_SPAN(!result_buf.empty(), op->span_) << op_name << " requires assignment target (tile_buf)";
  std::string result_type = codegen.GetCurrentResultTileBufTypeString();
  auto [logical_row, logical_col] =
      buffer_valid ? *buffer_valid : codegen.GetCurrentResultTpopValidShapeOperands();

  // The Cube->Vector producer transports the physical column box, while the
  // a2a3 FIFO pop derives its GM row pitch from runtime validCol (twice
  // validCol for LEFT_RIGHT). Preserve that pitch independently of the logical
  // valid_shape, then restore the logical result before vector consumers.
  // Keep a statically empty pop empty: the dual-AIV no-split replay balances
  // the pipe, and a split lane with zero localized extent must also move nothing.
  bool statically_empty = false;
  bool has_static_logical_shape = false;
  if (result_tile_type) {
    const auto result_view = ir::tile_view_semantics::GetEffectiveTileView(*result_tile_type);
    has_static_logical_shape = result_view.valid_shape.size() >= 2;
    for (const auto& valid_dim : result_view.valid_shape) {
      auto dim_const = As<ir::ConstInt>(valid_dim);
      has_static_logical_shape = has_static_logical_shape && static_cast<bool>(dim_const);
      if (dim_const && dim_const->value_ == 0) {
        statically_empty = true;
      }
    }
  }
  // The physical box must be static too, not just the logical extent: the
  // treshape below rebuilds the logical type from ConstInt dims, and a split
  // tile CAN carry a dynamic physical extent (ReshapeSplitAxis lowers a dynamic
  // split axis to floordiv(dim, 2)). Without this the pop would reach that
  // INTERNAL_CHECK instead of falling back to the direct-TPOP path.
  // Odd lanes have different valid extents and must retain their direct
  // per-lane TPOP operands rather than a static metadata rebind.
  const bool use_static_transport =
      std::string_view(target) == "aic" && !ir::IsOddSplitCode(split) && !logical_row.empty() &&
      !logical_col.empty() && has_static_logical_shape && !statically_empty && result_tile_type &&
      result_tile_type->GetMemorySpace() == ir::MemorySpace::Vec && result_tile_type->shape_.size() >= 2 &&
      As<ir::ConstInt>(result_tile_type->shape_[0]) && As<ir::ConstInt>(result_tile_type->shape_[1]);
  // PTOAS enforces the same contract from the other side ("expects odd C2V
  // split tpop to provide per-sub-core valid_row and valid_col operands"), so
  // fail here with the op's own span rather than in the assembler.
  INTERNAL_CHECK_SPAN(!ir::IsOddSplitCode(split) || (!logical_row.empty() && !logical_col.empty()), op->span_)
      << "Internal error: " << op_name
      << " with an odd split must carry per-lane valid_row / valid_col operands; the split-axis "
         "localization in LowerAutoVectorSplit produces them";
  const int lane_stride = op->GetKwarg<int>("lane_stride", 0);
  INTERNAL_CHECK_SPAN(!op->HasKwarg("lane_stride") || lane_stride > 0, op->span_)
      << "Internal error: " << op_name << " requires a positive lane_stride when present";
  std::string transport_row = logical_row;
  std::string transport_col = logical_col;
  if (use_static_transport) {
    ExprPtr transport_row_expr = result_tile_type->shape_[0];
    if (split != ir::kSplitNone && lane_stride > 0) {
      const auto axis = static_cast<size_t>(ir::SplitAxisFromSplitCode(split));
      const auto capacity = As<ir::ConstInt>(result_tile_type->shape_[axis]);
      INTERNAL_CHECK_SPAN(lane_stride <= capacity->value_, op->span_)
          << "Internal error: " << op_name << " lane_stride exceeds the physical lane capacity";
      // A hardware-split transport has already assigned the lane's box before
      // TPOP; changing its valid extent cannot relocate that physical band.
      CHECK_SPAN(!codegen.GetBackend()
                         .RequireExtension<AscendCrossCoreSpec>()
                         .splits_cube_to_vector_transport_in_hardware ||
                     lane_stride == capacity->value_,
                 op->span_)
          << op_name << ": lane_stride must equal the physical lane capacity for hardware split transport";
      // The default step is physical capacity, not the logical valid extent.
      // A rebalanced UP_DOWN partition explicitly overrides it: validRow sets
      // lane 1's FIFO origin, while validCol must retain the producer's pitch.
      // LEFT_RIGHT couples its step and row pitch through 2 * validCol, so a
      // smaller step cannot represent the producer's physical column pitch.
      CHECK_SPAN(axis != 1 || lane_stride == capacity->value_, op->span_)
          << op_name
          << ": LEFT_RIGHT lane_stride must equal the physical lane capacity to preserve "
             "the producer's row pitch";
      if (axis == 0) {
        transport_row_expr = std::make_shared<ir::ConstInt>(lane_stride, DataType::INDEX, op->span_);
      }
    }
    transport_row = EmitIndexOperand(codegen, transport_row_expr, "tpop transport row");
    transport_col = EmitIndexOperand(codegen, result_tile_type->shape_[1], "tpop transport col");
  }

  // When transport uses static transport extents, pop into a temporary and
  // expose the logical result via pto.treshape without changing transport metadata.
  // PTOAS has a dedicated zero-copy treshape-over-tpop lowering
  // that preserves the FIFO tile handle while rebuilding its static valid
  // metadata. A full-box pto.subview is not equivalent here: PTOAS lowers that
  // path through a disconnected tile handle on A2/A3.
  //
  // The static transport optimization rebinds the logical extent. Signed byte
  // transport also rebinds the element type and needs a mutable logical descriptor.
  const int c2v_pipe = aiv_side ? op->GetKwarg<int>("id", 0) : -1;
  // PTOAS uses signedness on the FIFO consumer to pick the FIXPIPE byte controls.
  // Other PyPTO tile operations use signless i8. Rebind the exact popped bytes.
  const bool signed_transport =
      codegen.IsC2VByteQuantPipe(c2v_pipe) && result_tile_type && result_tile_type->dtype_ == DataType::INT8;
  if (signed_transport) {
    const auto c = codegen::ExtractTileTypeInfo(*result_tile_type, "si8");
    result_type = codegen::FormatTileBufTypeString("vec", c.dtype_str, c.rows, c.cols, c.blayout, c.slayout,
                                                   c.fractal, c.pad, c.compact, c.v_row, c.v_col,
                                                   c.v_row_dynamic, c.v_col_dynamic);
  }
  std::string transport_buf =
      use_static_transport || signed_transport ? codegen.NewNamedTemp("tpop_transport") : result_buf;
  std::ostringstream oss;
  oss << transport_buf << " = pto.tpop_from_" << target;
  if (!transport_row.empty() || !transport_col.empty()) {
    INTERNAL_CHECK_SPAN(!transport_row.empty() && !transport_col.empty(), op->span_)
        << "Internal error: " << op_name << " dynamic valid_shape requires both valid_row and valid_col";
    oss << "(" << transport_row << ", " << transport_col << ")";
  }
  oss << " " << FormatFrontendPipeAttrs(op, split) << lane;
  if (!result_type.empty()) {
    oss << " -> " << result_type;
  }
  codegen.Emit(oss.str());
  if (c2v_pipe >= 0 && result_tile_type) {
    codegen.RegisterTileBufType(transport_buf, result_type, result_tile_type);
  }
  codegen.RegisterTpopTileName(transport_buf, c2v_pipe);
  if (use_static_transport || signed_transport) {
    const auto logical_type = signed_transport
                                  ? codegen.GetTileBufTypeStringFromTileType(result_tile_type)
                                  : codegen.GetViewTileBufTypeStringFromTileType(result_tile_type);
    INTERNAL_CHECK_SPAN(!logical_type.empty(), op->span_)
        << "Internal error: tpop localization requires a logical tile type";
    const auto logical_buf = codegen.NewNamedTemp("tpop_logical");
    codegen.Emit(logical_buf + " = pto.treshape " + transport_buf + " : " + result_type + " -> " +
                 logical_type);
    codegen.RegisterTileBufType(logical_buf, logical_type, result_tile_type);
    if (signed_transport) {
      // TRESHAPE rebinds the bytes but does not initialize a mutable descriptor.
      // Set the full extent too, so subsequent set_validshape calls can narrow it.
      if (logical_row.empty()) {
        std::tie(logical_row, logical_col) =
            codegen.GetCurrentResultTpopValidShapeOperands(/*include_full_extent=*/true);
      }
      codegen.RegisterMutableTileName(logical_buf);
      codegen.Emit("pto.set_validshape " + logical_buf + ", " + logical_row + ", " + logical_col + " : " +
                   logical_type);
    }
    // The descriptor retains the FIFO's dense physical shape and pitch. SIMT can
    // borrow this payload like an ordinary TPOP, including its signed-byte view.
    codegen.RegisterTpopTileName(logical_buf, c2v_pipe);
    codegen.SetCurrentResultBuf(logical_buf);
  }

  return "";
}

/// tfree codegen for system.tfree_to_{aic,aiv}: emits pto.tfree_from_{aic,aiv} {split = N}
static std::string MakeTfreeCodegenPTO(const char* target, const CallPtr& op,
                                       codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  const std::string op_name = std::string("tfree_to_") + target;

  INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_)
      << op_name << " requires 1 argument (tile from tpop), got " << op->args_.size();
  INTERNAL_CHECK_SPAN(op->HasKwarg("split"), op->span_)
      << "Internal error: system." << op_name
      << " is missing its 'split' kwarg; StampTfreeSplit must "
         "run before codegen to copy it from the originating tpop";
  const int split = op->GetKwarg<int>("split", 0);

  std::ostringstream oss;
  if (AsTensorTypeLike(op->args_.front()->GetType())) {
    return EmitGlobalEntryRelease(op, codegen, target, false);
  }
  if (std::string_view(target) == "aic") codegen.EmitVFC2VRelease(op->args_[0]);
  oss << "pto.tfree_from_" << target << " " << FormatFrontendPipeAttrs(op, split);
  codegen.Emit(oss.str());

  return "";
}

static bool ExprIsI32Scalar(const ir::ExprPtr& expr) {
  if (auto st = As<ScalarType>(expr->GetType())) {
    return st->dtype_ == DataType::INT32;
  }
  return false;
}

// Pipe buffer operands are i32 SSA. GetExprAsCode(ConstInt) uses index constants; use i32 here.
static std::string GetPipeBufOperandI32SSA(codegen::PTOCodegen& codegen, const ir::ExprPtr& expr) {
  if (auto c = As<ir::ConstInt>(expr)) {
    return codegen.GetOrEmitConstant(static_cast<int64_t>(static_cast<int32_t>(c->value_)), DataType::INT32);
  }
  INTERNAL_CHECK_SPAN(ExprIsI32Scalar(expr), expr->span_)
      << "Initialize-pipe buffer operand must be INT32 scalar SSA or integral ConstInt placeholder";
  return codegen.GetExprAsCode(expr);
}

// Helper to format initialize_pipe operand list
static void EmitInitializePipeOperands(std::ostringstream& oss, const std::string& gm_ssa,
                                       const std::string& c2v_ssa, const std::string& v2c_ssa) {
  if (!gm_ssa.empty()) {
    oss << "\n      (gm_slot_buffer = " << gm_ssa << " : !pto.ptr<f32>"
        << ", c2v_consumer_buf = " << c2v_ssa << " : i32"
        << ", v2c_consumer_buf = " << v2c_ssa << " : i32)";
  } else {
    oss << " (c2v_consumer_buf = " << c2v_ssa << " : i32"
        << ", v2c_consumer_buf = " << v2c_ssa << " : i32)";
  }
}

// system.{aic,aiv}_initialize_pipe: Initialize a cross-core pipe. `target` is
// "aic" (Cube side) or "aiv" (Vector side); operands are explicit i32 SSAs
// (validated by the MixedKernelExpanded verifier).
static std::string MakeInitializePipeCodegenPTO(const char* target, const CallPtr& op,
                                                codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  const std::string op_name = std::string(target) + "_initialize_pipe";

  if (op->args_.size() == 1 && AsTensorTypeLike(op->args_.front()->GetType())) {
    auto slots = AsVarLike(op->args_.front());
    INTERNAL_CHECK_SPAN(slots, op->span_) << "gm_slot_tensor requires an SSA operand";
    const auto view = codegen.GetOrCreateTensorView(slots);
    const auto type = AsTensorTypeLike(slots->GetType());
    codegen.RegisterGlobalEntryPipe(op->GetKwarg<int>("id", 0), op);
    codegen.Emit("pto." + op_name + " " +
                 FormatInitializePipeAttrs(op, op->GetKwarg<int>("dir_mask"), op->GetKwarg<int>("slot_size"),
                                           codegen.GetBackend().RequireExtension<AscendCrossCoreSpec>()) +
                 " (gm_slot_tensor = " + view + " : " + codegen.GetTensorViewTypeString(type.get(), view) +
                 ")");
    return "";
  }
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_)
      << op_name << " requires 2 arguments (c2v_consumer_buf, v2c_consumer_buf), got " << op->args_.size();
  const int dir_mask = op->GetKwarg<int>("dir_mask", -1);
  const int slot_size = op->GetKwarg<int>("slot_size", -1);
  CHECK(dir_mask >= 0) << op_name << " requires 'dir_mask' attribute";
  CHECK(slot_size > 0) << op_name << " requires 'slot_size' attribute";

  std::string c2v_ssa = GetPipeBufOperandI32SSA(codegen, op->args_[0]);
  std::string v2c_ssa = GetPipeBufOperandI32SSA(codegen, op->args_[1]);
  CHECK(!c2v_ssa.empty() && !v2c_ssa.empty()) << op_name << ": failed to lower buffer operands to SSA names";

  std::ostringstream oss;
  oss << "pto." << target << "_initialize_pipe "
      << FormatInitializePipeAttrs(op, dir_mask, slot_size,
                                   codegen.GetBackend().RequireExtension<AscendCrossCoreSpec>());
  const int pipe_id = op->GetKwarg<int>("id", 0);
  constexpr int c2v = ir::core_affinity::kDirMaskC2V;
  constexpr int both = c2v | ir::core_affinity::kDirMaskV2C;
  if (std::string_view(target) == "aiv" && (dir_mask == c2v || dir_mask == both)) {
    const auto slots = op->GetKwarg<int>("slot_num", ir::cross_core_pipe::GetPtoasImplicitSlotNum(dir_mask));
    codegen.RecordC2VBuffer(pipe_id, c2v_ssa, slot_size, slots);
    if (op->HasKwarg("acc_push_epilogue")) {
      const auto epilogue = op->GetKwarg<ir::AccPushEpilogue>("acc_push_epilogue");
      if (ir::AccPushQuantModes().at(epilogue.at("quant")).result == DataType::INT8) {
        codegen.RecordC2VByteQuantPipe(pipe_id);
      }
    }
  }
  if (op->HasKwarg("c2v_dtype")) {
    codegen.RecordC2VPipeDtype(pipe_id, op->GetKwarg<DataType>("c2v_dtype"));
  }
  EmitInitializePipeOperands(oss, codegen.GetGMSlotBufferSSAForPipe(pipe_id, dir_mask), c2v_ssa, v2c_ssa);
  codegen.Emit(oss.str());

  return "";
}

static std::string MakeCrossCoreSyncCodegenPTO(const char* action, const CallPtr& op,
                                               codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  const std::string op_name = std::string("system.sync_") + action;
  INTERNAL_CHECK_SPAN(op->args_.size() <= 1, op->span_)
      << op_name << " accepts at most one dynamic event-id operand, got " << op->args_.size();

  const int pipe_value = op->GetKwarg<int>("pipe", -1);
  INTERNAL_CHECK_SPAN(
      pipe_value >= static_cast<int>(ir::PipeType::MTE1) && pipe_value <= static_cast<int>(ir::PipeType::ALL),
      op->span_)
      << op_name << " requires a valid pipe attribute, got " << pipe_value;

  const bool has_static_event_id = op->HasKwarg("event_id");
  const bool has_dynamic_event_id = op->args_.size() == 1;
  INTERNAL_CHECK_SPAN(has_static_event_id != has_dynamic_event_id, op->span_)
      << op_name << " requires exactly one static event_id attribute or dynamic event-id operand";

  std::string event_code;
  if (has_static_event_id) {
    const int event_id = op->GetKwarg<int>("event_id", -1);
    INTERNAL_CHECK_SPAN(event_id >= 0 && event_id <= 13, op->span_)
        << op_name << " event_id must be in the user-available range [0, 13], got " << event_id;
    event_code = std::to_string(event_id);
  } else {
    auto event_type = ir::As<ScalarType>(op->args_[0]->GetType());
    INTERNAL_CHECK_SPAN(event_type && event_type->dtype_ == DataType::INDEX, op->span_)
        << op_name << " dynamic event id must have ScalarType(INDEX)";
    event_code = codegen.GetExprAsCode(op->args_[0]);
  }

  std::ostringstream oss;
  oss << "pto.sync." << action << " <PIPE_" << ir::PipeTypeToString(static_cast<ir::PipeType>(pipe_value))
      << ">, " << event_code;
  if (op->HasKwarg("ffts_mode")) {
    INTERNAL_CHECK_SPAN(std::string_view(action) == "set", op->span_)
        << op_name << " does not support ffts_mode";
    const int ffts_mode = op->GetKwarg<int>("ffts_mode", -1);
    INTERNAL_CHECK_SPAN(ffts_mode >= 0 && ffts_mode <= 2, op->span_)
        << op_name << " ffts_mode must be in [0, 2], got " << ffts_mode;
    oss << " {ffts_mode = " << ffts_mode << " : i32}";
  }
  codegen.Emit(oss.str());
  return "";
}

static std::string MakeIntraBlockSyncCodegenPTO(const char* action, const CallPtr& op,
                                                codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() <= 1, op->span_)
      << "Named intra-block sync accepts at most one dynamic event-id operand";
  const bool has_static_event_id = op->HasKwarg("event_id");
  INTERNAL_CHECK_SPAN(has_static_event_id != !op->args_.empty(), op->span_)
      << "Named intra-block sync requires exactly one static or dynamic event-id form";
  INTERNAL_CHECK_SPAN(!op->HasKwarg("ffts_mode"), op->span_)
      << "Named intra-block sync does not accept ffts_mode";
  const int pipe = op->GetKwarg<int>("pipe");
  INTERNAL_CHECK_SPAN(pipe >= static_cast<int>(ir::PipeType::MTE1) &&
                          pipe <= static_cast<int>(ir::PipeType::FIX) && pipe != ir::PipeType::M,
                      op->span_)
      << "Named intra-block sync requires FIX, MTE1, MTE2, MTE3, V, or S";
  if (has_static_event_id) {
    const int event_id = op->GetKwarg<int>("event_id");
    INTERNAL_CHECK_SPAN(event_id >= 0 && event_id <= 31, op->span_)
        << "Named intra-block static event_id must be in [0, 31]";
  }
  auto support = CheckAscendIntraBlockSupport(codegen.GetBackend(), op);
  CHECK_SPAN(support.status == OpSupportStatus::Supported, op->span_) << support.reason;
  std::ostringstream oss;
  oss << "pto." << action << "_intra_block <PIPE_" << ir::PipeTypeToString(static_cast<ir::PipeType>(pipe))
      << ">, ";
  if (op->args_.empty()) {
    oss << op->GetKwarg<int>("event_id");
  } else {
    auto type = ir::As<ScalarType>(op->args_[0]->GetType());
    INTERNAL_CHECK_SPAN(type && (type->dtype_ == DataType::INT32 || type->dtype_ == DataType::INT64),
                        op->span_)
        << "Named intra-block dynamic event id must be INT32 or INT64";
    oss << codegen.GetExprAsCode(op->args_[0]) << " : " << (type->dtype_ == DataType::INT32 ? "i32" : "i64");
  }
  codegen.Emit(oss.str());
  return "";
}

static std::string MakeSetFFTSCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_)
      << "system.set_ffts requires one workspace tensor, got " << op->args_.size();
  auto workspace = As<ir::Var>(op->args_[0]);
  INTERNAL_CHECK_SPAN(workspace, op->span_) << "system.set_ffts workspace must be a tensor variable";
  auto tensor_type = ir::AsTensorTypeLike(workspace->GetType());
  INTERNAL_CHECK_SPAN(
      tensor_type && tensor_type->dtype_ == DataType::INT64 && tensor_type->shape_.size() == 1, op->span_)
      << "system.set_ffts workspace must be a one-dimensional INT64 tensor";
  auto extent = As<ir::ConstInt>(tensor_type->shape_[0]);
  INTERNAL_CHECK_SPAN(extent && extent->value_ >= 256, op->span_)
      << "system.set_ffts workspace must have a static length of at least 256 INT64 elements";
  codegen.Emit("pto.set_ffts " + codegen.GetVarName(workspace) + " : !pto.ptr<i64>");
  return "";
}

// PTOAS 0.79 accepts a PIPE_* attribute syntactically but its EmitC
// legalization for get_buf/rls_buf consumes an operation endpoint.
static const char* BufferTokenEndpoint(ir::PipeType pipe) {
  switch (pipe) {
    case ir::PipeType::MTE1:
      return "TMOV_M2L";
    case ir::PipeType::MTE2:
      return "TLOAD";
    case ir::PipeType::MTE3:
      return "TSTORE_VEC";
    case ir::PipeType::M:
      return "TMATMUL";
    case ir::PipeType::V:
      return "TVEC";
    case ir::PipeType::FIX:
      return "TSTORE_ACC";
    default:
      throw ValueError("Unsupported A5 buffer token pipe: " + ir::PipeTypeToString(pipe));
  }
}

void pto_ops_detail::EmitPeerReserve(const CallPtr& op, codegen::PTOCodegen& codegen) {
  INTERNAL_CHECK_SPAN(op->args_.size() == 0, op->span_)
      << "reserve_buffer takes no arguments, got " << op->args_.size();

  const auto name = op->GetKwarg<std::string>("name");
  const int size = op->GetKwarg<int>("size", -1);
  const int base = op->GetKwarg<int>("base", -1);
  // Under memory_planner=PtoAS, AllocateMemoryAddr is skipped and ptoas PlanMemory places the
  // reserved region itself (`auto = true`, base absent — ptoas rejects both being present).
  const bool auto_alloc = !codegen.EmitTileAddr();
  CHECK(!name.empty()) << "reserve_buffer requires 'name' attribute";
  CHECK(size > 0) << "reserve_buffer requires positive 'size' attribute, got " << size;
  INTERNAL_CHECK_SPAN(auto_alloc || base >= 0, op->span_)
      << "reserve_buffer requires AllocateMemoryAddr to resolve 'base' before PTO emission, got " << base;
  CheckSafeIdentifier(name, "reserve_buffer 'name'");

  std::string ssa_name = codegen.GetCurrentResultTarget();
  if (ssa_name.empty()) {
    // EvalStmt context — derive SSA name from buffer name hint
    ssa_name = codegen.NewNamedTemp(name);
  }

  std::string location;
  if (codegen.IsAICFunction()) {
    location = "mat";
  } else if (codegen.IsAIVFunction()) {
    location = "vec";
    if (!auto_alloc) {
      codegen.RecordVecReservation(ssa_name, base, size);
    }
  } else {
    location = "undefined";
  }

  std::ostringstream oss;
  oss << ssa_name << " = pto.reserve_buffer {name = \"" << name << "\", size = " << size
      << ", location = #pto.address_space<" << location << ">, auto = " << (auto_alloc ? "true" : "false");
  if (!auto_alloc) {
    oss << ", base = " << base;
  }
  oss << "} -> i32";
  codegen.Emit(oss.str());
}

void pto_ops_detail::EmitBufferPeerTransport(const CallPtr& op, codegen::PTOCodegen& codegen,
                                             const std::pair<std::string, std::string>& valid) {
  const char* peer = codegen.IsAICFunction() ? "aiv" : "aic";
  if (ir::IsOp(op, "buffer.peer_pop")) {
    MakeTpopCodegenPTO(peer, op, codegen, valid);
  } else if (ir::IsOp(op, "buffer.peer_push")) {
    MakeTpushCodegenPTO(peer, op, codegen);
  } else {
    INTERNAL_CHECK_SPAN(ir::IsOp(op, "buffer.peer_free"), op->span_) << "Unknown Buffer peer operation";
    MakeTfreeCodegenPTO(peer, op, codegen);
  }
}

void RegisterCrossCoreOps(Backend& backend, AscendPtoTarget pto_target,
                          const std::unordered_set<std::string>& exclude_ops) {
  // Register ops with custom codegen logic
  auto reg = [&](const char* op_name, BackendCodegenFunc fn) {
    if (!ShouldRegister(exclude_ops, op_name)) return;
    backend.RegisterOp(op_name).f_codegen(std::move(fn));
  };

  auto emit_flag = [](const ir::CallPtr& op, codegen::CodegenBase& base, const char* instruction) {
    auto& codegen = AsPto(base);
    codegen.RecordExplicitPipeFlag();
    const int src = op->GetKwarg<int>("src_pipe");
    const int dst = op->GetKwarg<int>("dst_pipe");
    const std::string src_name = "PIPE_" + ir::PipeTypeToString(static_cast<ir::PipeType>(src));
    const std::string dst_name = "PIPE_" + ir::PipeTypeToString(static_cast<ir::PipeType>(dst));
    if (op->args_.empty()) {
      codegen.Emit(std::string("pto.") + instruction + "[\"" + src_name + "\", \"" + dst_name +
                   "\", \"EVENT_ID" + std::to_string(op->GetKwarg<int>("event_id")) + "\"]");
    } else {
      INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_)
          << "Internal error: flag has multiple event operands";
      const auto event = EmitIndexOperand(codegen, op->args_[0], "pipeline flag event id");
      codegen.Emit(std::string("pto.") + instruction + "_dyn [#pto.pipe<" + src_name + ">, #pto.pipe<" +
                   dst_name + ">, " + event + "]");
    }
    return std::string("");
  };
  reg("system.set_flag", [emit_flag](const ir::CallPtr& op, codegen::CodegenBase& base) {
    return emit_flag(op, base, "set_flag");
  });
  reg("system.wait_flag", [emit_flag](const ir::CallPtr& op, codegen::CodegenBase& base) {
    return emit_flag(op, base, "wait_flag");
  });

  auto emit_buffer_lock = [pto_target](const ir::CallPtr& op, codegen::CodegenBase& base,
                                       const char* instruction) {
    auto& codegen = AsPto(base);
    CHECK_SPAN(pto_target == AscendPtoTarget::kA5 && (codegen.IsAICFunction() || codegen.IsAIVFunction()),
               op->span_)
        << op->op_->name_ << " requires A5 and an AIC or AIV function";
    INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_) << "Buffer lock requires one buffer ID";
    const auto pipe = static_cast<ir::PipeType>(op->GetKwarg<int>("pipe"));
    const auto affinity = ir::core_affinity::ClassifyCallAffinity(op);
    using ir::core_affinity::CoreAffinity;
    CHECK_SPAN(affinity != CoreAffinity::CUBE || codegen.IsAICFunction(), op->span_)
        << op->op_->name_ << " on PIPE_" << ir::PipeTypeToString(pipe) << " requires an AIC function";
    CHECK_SPAN(affinity != CoreAffinity::VECTOR || codegen.IsAIVFunction(), op->span_)
        << op->op_->name_ << " on PIPE_" << ir::PipeTypeToString(pipe) << " requires an AIV function";
    codegen.RecordManualBufferToken();
    const std::string endpoint = std::string(" \"") + BufferTokenEndpoint(pipe) + "\", ";
    if (auto id = As<ir::ConstInt>(op->args_[0])) {
      codegen.Emit(std::string("pto.") + instruction + endpoint + std::to_string(id->value_) + ", 0");
    } else {
      const auto dynamic_id = EmitIndexOperand(codegen, op->args_[0], "buffer lock ID");
      codegen.Emit(std::string("pto.") + instruction + "_dyn" + endpoint + dynamic_id + ", 0");
    }
    return std::string("");
  };
  reg("system.get_buf", [emit_buffer_lock](const ir::CallPtr& op, codegen::CodegenBase& base) {
    return emit_buffer_lock(op, base, "get_buf");
  });
  reg("system.rls_buf", [emit_buffer_lock](const ir::CallPtr& op, codegen::CodegenBase& base) {
    return emit_buffer_lock(op, base, "rls_buf");
  });

  reg("system.talloc_to_aic", [](const CallPtr& op, codegen::CodegenBase& cg) {
    return EmitGlobalEntry(op, AsPto(cg), "aic", true);
  });
  reg("system.talloc_to_aiv", [](const CallPtr& op, codegen::CodegenBase& cg) {
    return EmitGlobalEntry(op, AsPto(cg), "aiv", true);
  });
  reg("tile.tpush_to_aiv", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTpushCodegenPTO("aiv", op, codegen);
  });
  reg("tile.tpop_from_aiv", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTpopCodegenPTO("aiv", op, codegen);
  });
  reg("tile.tpush_to_aic", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTpushCodegenPTO("aic", op, codegen);
  });
  reg("tile.tpop_from_aic", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTpopCodegenPTO("aic", op, codegen);
  });
  reg("system.tfree_to_aic", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTfreeCodegenPTO("aic", op, codegen);
  });
  reg("system.tfree_to_aiv", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeTfreeCodegenPTO("aiv", op, codegen);
  });
  reg("system.aic_initialize_ctrl_pipe", CtrlCodegen(pto_target, true, CtrlAction::Init));
  reg("system.tpush_ctrl_to_aiv", CtrlCodegen(pto_target, true, CtrlAction::Push));
  reg("system.tpop_ctrl_from_aiv", CtrlCodegen(pto_target, true, CtrlAction::Pop));
  reg("system.tfree_ctrl_to_aiv", CtrlCodegen(pto_target, true, CtrlAction::Free));
  reg("system.aiv_initialize_ctrl_pipe", CtrlCodegen(pto_target, false, CtrlAction::Init));
  reg("system.tpush_ctrl_to_aic", CtrlCodegen(pto_target, false, CtrlAction::Push));
  reg("system.tpop_ctrl_from_aic", CtrlCodegen(pto_target, false, CtrlAction::Pop));
  reg("system.tfree_ctrl_to_aic", CtrlCodegen(pto_target, false, CtrlAction::Free));
  reg("system.aic_initialize_pipe", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeInitializePipeCodegenPTO("aic", op, codegen);
  });
  reg("system.aiv_initialize_pipe", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeInitializePipeCodegenPTO("aiv", op, codegen);
  });
  for (const auto* name : {"system.set_quant_scalar", "system.set_quant_vector"}) {
    reg(name, [](const ir::CallPtr& op, codegen::CodegenBase& base) {
      auto& codegen = AsPto(base);
      INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_) << "set_quant requires one operand";
      const bool vector = ir::IsOp(op, "system.set_quant_vector");
      const auto operand = codegen.GetExprAsCode(op->args_[0]);
      const auto type = vector ? codegen.GetExprTypeAnnotation(op->args_[0]) : "f32";
      codegen.Emit(std::string("pto.set_quant_") + (vector ? "vector(" : "scalar(") + operand + " : " + type +
                   ") {id = " + std::to_string(op->GetKwarg<int>("id", 0)) + "}");
      return std::string("");
    });
  }
  reg("system.sync_set", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeCrossCoreSyncCodegenPTO("set", op, codegen);
  });
  reg("system.sync_wait", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeCrossCoreSyncCodegenPTO("wait", op, codegen);
  });
  if (ShouldRegister(exclude_ops, "system.set_intra_block")) {
    backend.RegisterOp("system.set_intra_block")
        .f_check_support(
            [&backend](const CallPtr& call) { return CheckAscendIntraBlockSupport(backend, call); })
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeIntraBlockSyncCodegenPTO("set", op, codegen);
        });
  }
  if (ShouldRegister(exclude_ops, "system.wait_intra_block")) {
    backend.RegisterOp("system.wait_intra_block")
        .f_check_support(
            [&backend](const CallPtr& call) { return CheckAscendIntraBlockSupport(backend, call); })
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeIntraBlockSyncCodegenPTO("wait", op, codegen);
        });
  }
  reg("system.set_ffts", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeSetFFTSCodegenPTO(op, codegen);
  });

  reg("tile.bind_reserved_mat", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    CHECK_SPAN(codegen.EmitTileAddr(), op->span_)
        << "A resident L1 update requires the PyPTO or DSA_RP memory planner to bind its shared address";
    auto addr = codegen.NewTemp();
    codegen.Emit(addr + " = arith.extui " + codegen.GetExprAsCode(op->args_[0]) + " : i32 to i64");
    if (op->args_.size() == 3) {
      auto offset = As<ir::ConstInt>(op->args_[2]);
      INTERNAL_CHECK_SPAN(offset && offset->value_ >= 0, op->span_) << "Expected static Mat byte_offset";
      if (offset->value_ != 0) {
        const auto delta = codegen.NewTemp();
        const auto effective = codegen.NewTemp();
        codegen.Emit(delta + " = arith.constant " + std::to_string(offset->value_) + " : i64");
        codegen.Emit(effective + " = arith.addi " + addr + ", " + delta + " : i64");
        addr = effective;
      }
    }
    const auto type = codegen.GetCurrentResultTileBufTypeString();
    auto [rows, cols] = codegen.GetCurrentResultTpopValidShapeOperands(/*include_full_extent=*/true);
    auto line = codegen.GetCurrentResultTarget() + " = pto.alloc_tile addr = " + addr;
    if (!rows.empty()) line += " valid_row = " + rows + " valid_col = " + cols;
    codegen.Emit(line + " : " + type);
    return std::string{};
  });

  reg("system.reserve_buffer", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    pto_ops_detail::EmitPeerReserve(op, AsPto(codegen));
    return std::string("");
  });

  reg("system.import_peer_buffer", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.size() == 0, op->span_)
        << "import_peer_buffer takes no arguments, got " << op->args_.size();

    const auto name = op->GetKwarg<std::string>("name");
    const auto peer_func = op->GetKwarg<std::string>("peer_func");
    CHECK(!name.empty()) << "import_peer_buffer requires 'name' attribute";
    CHECK(!peer_func.empty()) << "import_peer_buffer requires 'peer_func' attribute";
    CheckSafeIdentifier(name, "import_peer_buffer 'name'");
    CheckSafeIdentifier(peer_func, "import_peer_buffer 'peer_func'");

    std::string ssa_name = codegen.GetCurrentResultTarget();
    if (ssa_name.empty()) {
      ssa_name = codegen.NewNamedTemp(name + "_import");
    }

    std::ostringstream oss;
    oss << ssa_name << " = pto.import_reserved_buffer {name = \"" << name << "\", peer_func = @" << peer_func
        << "} -> i32";
    codegen.Emit(oss.str());

    return std::string("");
  });

  reg("system.syncall", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
    auto& codegen = AsPto(codegen_base);
    // Cross-core all-participant barrier (pto::SYNCALL). `mode` selects the
    // hard/FFTS form (no operands) or the soft/GM-polling form (operands).
    const auto core_type = op->GetKwarg<std::string>("core_type", "mix");
    const auto mode = op->GetKwarg<std::string>("mode", "hard");
    CHECK(core_type == "aiv_only" || core_type == "aic_only" || core_type == "mix")
        << "system.syncall: core_type must be aiv_only|aic_only|mix, got " << core_type;

    if (mode == "hard") {
      INTERNAL_CHECK_SPAN(op->args_.empty(), op->span_)
          << "system.syncall (hard form) takes no arguments, got " << op->args_.size();
      codegen.Emit("pto.syncall() mode = #pto.sync_all_mode<hard>, core_type = #pto.sync_core_type<" +
                   core_type + ">");
      return std::string("");
    }

    CHECK(mode == "soft") << "system.syncall: mode must be hard|soft, got " << mode;
    // The current PTO-ISA uses one soft operand ABI for every participant set:
    // [gm_workspace] or [gm_workspace, used_cores]. Omitting used_cores asks
    // PTO-ISA to derive the participant count from the launch configuration.
    INTERNAL_CHECK_SPAN(op->args_.size() == 1 || op->args_.size() == 2, op->span_)
        << "system.syncall (soft " << core_type << ") requires gm_workspace and optional used_cores, got "
        << op->args_.size() << " operands";

    // gm_workspace: shared GM int32 tensor. PTOAS v0.60's tile-native soft
    // SYNCALL ABI takes the raw GM pointer and constructs its fixed 16-element
    // GlobalTensor internally. PTO-ISA uses one exclusive 64-byte cache line,
    // so a statically shaped workspace must contain at least 16 int32 elements.
    auto gm_var = AsVarLike(op->args_[0]);
    CHECK_SPAN(gm_var, op->span_) << "system.syncall soft: gm_workspace must be a tensor variable";
    auto gm_tt = As<ir::TensorType>(gm_var->GetType());
    CHECK_SPAN(gm_tt && !gm_tt->shape_.empty(), op->span_)
        << "system.syncall soft: gm_workspace must be a tensor with rank >= 1";
    const std::string dtype_str = codegen.GetTypeString(gm_tt->dtype_);
    CHECK_SPAN(dtype_str == "i32", op->span_)
        << "system.syncall soft: gm_workspace must be an INT32 tensor, got " << dtype_str;

    constexpr int64_t kSyncAllSoftWorkspaceInt32 = 16;
    int64_t static_capacity = 1;
    bool has_dynamic_dim = false;
    for (const auto& dim_expr : gm_tt->shape_) {
      auto dim = As<ir::ConstInt>(dim_expr);
      if (!dim) {
        has_dynamic_dim = true;
        continue;
      }
      CHECK_SPAN(dim->value_ > 0, op->span_)
          << "system.syncall soft: gm_workspace dimensions must be positive, got " << dim->value_;
      static_capacity = std::min(kSyncAllSoftWorkspaceInt32,
                                 static_capacity * std::min(kSyncAllSoftWorkspaceInt32, dim->value_));
    }
    if (!has_dynamic_dim) {
      CHECK_SPAN(static_capacity >= kSyncAllSoftWorkspaceInt32, op->span_)
          << "system.syncall soft: gm_workspace must contain at least " << kSyncAllSoftWorkspaceInt32
          << " INT32 elements (64 bytes), got " << static_capacity;
    }

    // Assemble the operand and type lists: gm_ptr[, used_cores].
    std::vector<std::string> operands = {codegen.GetTensorBasePtr(gm_var)};
    std::vector<std::string> types = {"!pto.ptr<i32>"};
    if (op->args_.size() == 2) {
      CHECK_SPAN(ExprIsI32Scalar(op->args_[1]), op->span_)
          << "system.syncall soft: used_cores must be an INT32 scalar";
      operands.push_back(codegen.GetExprAsCode(op->args_[1]));
      types.emplace_back("i32");
    }

    std::ostringstream oss;
    oss << "pto.syncall(";
    for (size_t i = 0; i < operands.size(); ++i) {
      if (i > 0) oss << ", ";
      oss << operands[i];
    }
    oss << " : ";
    for (size_t i = 0; i < types.size(); ++i) {
      if (i > 0) oss << ", ";
      oss << types[i];
    }
    oss << ") mode = #pto.sync_all_mode<soft>, core_type = #pto.sync_core_type<" << core_type << ">";
    codegen.Emit(oss.str());
    return std::string("");
  });
}
}  // namespace backend
}  // namespace pypto
