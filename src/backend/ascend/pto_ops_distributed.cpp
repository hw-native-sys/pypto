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
 * @file pto_ops_distributed.cpp
 * @brief PTO codegen registration for distributed (pld.*) ops.
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_capabilities.h"
#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/layout_contract.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/codegen/codegen_base.h"
#include "pypto/codegen/distributed/comm_layout.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"
#include "src/backend/ascend/pto_ops_internal.h"
#include "src/ir/op/distributed/async_transfer.h"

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
using pto_ops_detail::EmitPartitionViewPTO;
using pto_ops_detail::GetDimStrings;
using pto_ops_detail::GetIndexOffsetCodes;
using pto_ops_detail::GetSizeCodes;
using pto_ops_detail::MakePartitionTensorViewType;

// ============================================================================
// Distributed N6: pld.tile.remote_load / pld.system.notify / pld.system.wait
// ============================================================================

namespace {

// Resolve a DistributedTensor argument to its parameter Var + matching
// CommContext SSA. The argument is expected to be a Var directly bound to a
// function parameter (no aliasing); the verifier on remote_load / notify /
// wait already requires DistributedTensorType, but additionally checks that
// the var has a CommContext ptr threaded through the func.func signature.
struct DistTensorBinding {
  ir::VarPtr var;
  std::shared_ptr<const ir::DistributedTensorType> type;
  std::string local_ptr_ssa;
  std::string ctx_ssa;
};

DistTensorBinding ResolveDistTensorBinding(const ExprPtr& arg, codegen::PTOCodegen& codegen,
                                           const char* op_name) {
  auto var = AsVarLike(arg);
  CHECK(var) << op_name << " expects DistributedTensor argument to be a Var-like expression, got "
             << arg->TypeName();
  auto dist_type = As<ir::DistributedTensorType>(var->GetType());
  CHECK(dist_type) << op_name << " expects DistributedTensorType, got " << var->GetType()->TypeName();
  // Resolve via the base-ptr alias mechanism rather than the raw ``var_to_mlir``
  // binding. For a function parameter both return ``%argN`` (the ``!pto.ptr``);
  // for an SSA-rebound Var (``data = pl.store(local, [0, 0], data)``) the
  // store codegen rewrites ``var_to_mlir`` to the tensor-view alias but
  // propagates the underlying base pointer via ``RegisterBasePtr`` —
  // ``GetTensorBasePtr`` follows that alias and returns the original
  // ``!pto.ptr`` SSA, which is what ``pto.addptr`` expects below.
  std::string local_ptr = codegen.GetTensorBasePtr(var);
  std::string ctx_ssa = codegen.GetCommCtxSSAFor(var.get());
  CHECK(!ctx_ssa.empty()) << op_name << " requires a CommContext pointer arg threaded for DistributedTensor '"
                          << var->name_hint_ << "', but none was found in the function signature";
  return {var, dist_type, std::move(local_ptr), std::move(ctx_ssa)};
}

// Emit, all inside the caller's own ``func.func``:
//   (1) the CommContext reads + byte→element division that yield the
//       peer-vs-local **element offset** (``index``), via
//       ``PTOCodegen::EmitCommRemoteOffsetInline``;
//   (2) a ``pto.addptr`` against the local DistributedTensor pointer, and
//   (3) a ``pto.make_tensor_view`` rooted at the resulting peer pointer.
//
// Steps (2) and (3) cannot be hoisted into a shared ``func.func`` helper
// because of two intertwined PTOAS constraints:
//
// * ``pto.addptr`` must feed ``pto.make_tensor_view`` /
//   ``initialize_l2g2l_pipe(gm_addr)`` / ``load|store`` *within
//   the same func.func*. A helper that ended with ``addptr → return``
//   would only feed ``func.return``, which PTOAS rejects.
// * ``pto.make_tensor_view`` always lowers to ``memref<…, strided<[?,
//   ?], offset: ?>>`` when strides are passed as operands, but
//   ``!pto.tensor_view<…>`` source syntax cannot carry a strided layout
//   suffix — so the view cannot be returned across a func boundary
//   either.
//
// Step (1) *could* live in a helper returning the offset, and used to.
// It no longer does: a mixed cube+vector kernel group is one MLIR module
// holding both the AIC and the AIV function, and a module-level helper
// carries no ``pto.kernel_kind``, so PTOAS's section wrapping strands its
// value-returning ``return`` outside the ``__DAV_VEC__`` guard and the
// cube compile fails on undeclared identifiers. Emitting the arithmetic
// inline keeps every line inside the caller's guarded section.
//
// Generated MLIR (2-D example, ``DistributedTensor[[1, 64], FP32]``):
//
//   %peer_idx = arith.index_cast %peer : i32 to index
//   %rk_pair = pto.load %ctx[%c2_index] : !pto.ptr<i64> -> i64
//   ...                                (see EmitCommRemoteOffsetInline)
//   %delems = arith.index_cast %delems_i : i64 to index
//   %peer_ptr = pto.addptr %local_ptr, %delems
//             : !pto.ptr<f32> -> !pto.ptr<f32>
//   %peer_view = pto.make_tensor_view %peer_ptr,
//                   shape = [%c1, %c64], strides = [%c64, %c1]
//                   {layout = #pto.layout<nd>}
//                   : !pto.tensor_view<?x?xf32>
struct PeerViewInfo {
  std::string ssa;
  std::string view_type_str;
  std::string ptr_ssa;
};

/// @param tail_padding_elements Extra elements to add to the innermost dim of
///        the emitted view. Non-zero only for an internal FP16
///        `remote_load` carrying `allow_physical_tail_padding`, whose slice is
///        rounded up to a 32-byte boundary and so may reach past the window's
///        logical width into the block the comm domain reserves for it. The
///        view has to declare that reach: `pto.partition_view` is verified
///        against its source, and a source narrower than its own slice is
///        rejected by PTOAS >= 0.61. See `kRemoteLoadFp16TailPaddingElements`.
PeerViewInfo EmitCommRemoteView(const DistTensorBinding& target, const ExprPtr& peer_expr,
                                codegen::PTOCodegen& codegen, int64_t tail_padding_elements = 0) {
  const auto& shape = target.type->shape_;
  const size_t rank = shape.size();
  CHECK(rank >= 1) << "DistributedTensor must have rank >= 1 for peer view emission";
  INTERNAL_CHECK(tail_padding_elements >= 0)
      << "Internal error: negative peer-view tail padding " << tail_padding_elements;
  const std::string dtype_str = codegen.GetTypeString(target.type->dtype_);
  const std::string ptr_type = "!pto.ptr<" + dtype_str + ">";

  // Peer rank may be any scalar int; the offset arithmetic indexes the
  // CommContext with it as ``index``, so normalise here. Constants and
  // i32/i64 values flow through EmitCastToIndex (no-op when already
  // index-typed).
  std::string peer_ssa = codegen.EmitCastToIndex(peer_expr, codegen.GetExprAsCode(peer_expr));

  // (1) Peer-vs-local element offset, emitted inline into this function.
  std::string delems = codegen.EmitCommRemoteOffsetInline(target.ctx_ssa, peer_ssa, target.type->dtype_);

  // (2) addptr from the local pointer by that element offset.
  std::string peer_ptr = codegen.NewTemp();
  codegen.Emit(peer_ptr + " = pto.addptr " + target.local_ptr_ssa + ", " + delems + " : " + ptr_type +
               ", index -> " + ptr_type);

  // (3) make_tensor_view at the call site. Mirror ``EmitMakeTensorViews`` so
  // local and peer views use identical shape/stride/layout metadata.
  // ``addptr``'s direct consumer is this ``make_tensor_view`` in the same
  // func, satisfying PTOAS's per-func lowering rule.
  std::vector<std::string> shape_ssa(rank);
  for (size_t i = 0; i < rank; ++i) {
    if (auto ci = As<ir::ConstInt>(shape[i])) {
      shape_ssa[i] = codegen.GetOrEmitConstant(ci->value_, DataType::INDEX);
    } else {
      shape_ssa[i] = codegen.EmitCastToIndex(shape[i], codegen.GetExprAsCode(shape[i]));
    }
  }
  const auto& tensor_view = target.type->tensor_view_;
  bool is_column_vector = false;
  if (rank >= 2) {
    auto last_dim = As<ir::ConstInt>(shape.back());
    is_column_vector = last_dim && last_dim->value_ == 1;
  }
  const bool use_column_vector_convention = is_column_vector && !tensor_view.has_value();

  ir::TensorLayout layout = ir::TensorLayout::ND;
  if (tensor_view.has_value()) {
    layout = tensor_view->layout;
  }
  if (use_column_vector_convention) {
    layout = ir::TensorLayout::DN;
  }

  auto emit_stride_mul = [&](const std::string& lhs, size_t dim_idx) {
    std::string mul = codegen.NewTemp();
    codegen.Emit(mul + " = arith.muli " + lhs + ", " + shape_ssa[dim_idx] + " : index");
    return mul;
  };

  std::vector<std::string> stride_ssa(rank);
  const bool has_explicit_stride = tensor_view.has_value() && !tensor_view->stride.empty();
  if (has_explicit_stride) {
    CHECK(tensor_view->stride.size() == rank)
        << "EmitCommRemoteView: explicit stride rank " << tensor_view->stride.size()
        << " does not match tensor shape rank " << rank;
    for (size_t i = 0; i < rank; ++i) {
      if (auto ci = As<ir::ConstInt>(tensor_view->stride[i])) {
        stride_ssa[i] = codegen.GetOrEmitConstant(ci->value_, DataType::INDEX);
      } else {
        stride_ssa[i] =
            codegen.EmitCastToIndex(tensor_view->stride[i], codegen.GetExprAsCode(tensor_view->stride[i]));
      }
    }
  } else if (use_column_vector_convention) {
    stride_ssa[rank - 2] = codegen.GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX);
    if (rank == 2) {
      stride_ssa[rank - 1] = shape_ssa[0];
    } else {
      stride_ssa[rank - 1] = shape_ssa[rank - 1];
      stride_ssa[rank - 3] = shape_ssa[rank - 2];
      for (int j = static_cast<int>(rank) - 4; j >= 0; --j) {
        const size_t dim = static_cast<size_t>(j);
        stride_ssa[dim] = emit_stride_mul(stride_ssa[dim + 1], dim + 1);
      }
    }
  } else if (layout == ir::TensorLayout::DN) {
    CHECK(rank >= 2) << "EmitCommRemoteView: DN layout requires rank >= 2, got " << rank;
    stride_ssa[rank - 2] = codegen.GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX);
    stride_ssa[rank - 1] = shape_ssa[rank - 2];
    if (rank >= 3) {
      stride_ssa[rank - 3] = emit_stride_mul(shape_ssa[rank - 2], rank - 1);
      for (int j = static_cast<int>(rank) - 4; j >= 0; --j) {
        const size_t dim = static_cast<size_t>(j);
        stride_ssa[dim] = emit_stride_mul(stride_ssa[dim + 1], dim + 1);
      }
    }
  } else {
    stride_ssa[rank - 1] = codegen.GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX);
    if (rank >= 2) {
      stride_ssa[rank - 2] = shape_ssa[rank - 1];
      for (int j = static_cast<int>(rank) - 3; j >= 0; --j) {
        const size_t dim = static_cast<size_t>(j);
        stride_ssa[dim] = emit_stride_mul(stride_ssa[dim + 1], dim + 1);
      }
    }
  }

  CHECK_SPAN(!ir::IsConvTensorLayout(layout), peer_expr->span_)
      << "Distributed remote access does not support convolution GM layouts";

  std::string peer_view = codegen.NewTemp();
  std::ostringstream view_type;
  view_type << "!pto.tensor_view<";
  for (size_t i = 0; i < rank; ++i) {
    if (i > 0) view_type << "x";
    view_type << "?";
  }
  view_type << "x" << dtype_str << ">";

  // The declared extent of the innermost dim, which may reach past the logical
  // width into the reserved tail (see `tail_padding_elements`). Kept separate
  // from `shape_ssa`: the strides above are the real memory layout and must NOT
  // move when the declared extent grows.
  std::vector<std::string> view_shape_ssa = shape_ssa;
  if (tail_padding_elements > 0) {
    const size_t last = rank - 1;
    if (auto ci = As<ir::ConstInt>(shape[last])) {
      view_shape_ssa[last] = codegen.GetOrEmitConstant(ci->value_ + tail_padding_elements, DataType::INDEX);
    } else {
      std::string pad = codegen.GetOrEmitConstant(tail_padding_elements, DataType::INDEX);
      std::string widened = codegen.NewTemp();
      codegen.Emit(widened + " = arith.addi " + shape_ssa[last] + ", " + pad + " : index");
      view_shape_ssa[last] = widened;
    }
  }

  std::ostringstream mv;
  mv << peer_view << " = pto.make_tensor_view " << peer_ptr << ", shape = [";
  for (size_t i = 0; i < rank; ++i) {
    if (i > 0) mv << ", ";
    mv << view_shape_ssa[i];
  }
  mv << "], strides = [";
  for (size_t i = 0; i < rank; ++i) {
    if (i > 0) mv << ", ";
    mv << stride_ssa[i];
  }
  mv << "]" << codegen::PTOCodegen::GetTensorViewLayoutAttr(layout) << " : " << view_type.str();
  codegen.Emit(mv.str());

  return {peer_view, view_type.str(), peer_ptr};
}

}  // namespace

// pld.tile.remote_load reads a peer's window into a local tile. Lowers to:
//   delems = <inline CommContext peer-offset arithmetic> : index
//   peer_ptr = pto.addptr local_ptr, delems
//   peer_view = pto.make_tensor_view peer_ptr, shape=..., strides=...
//   pto.partition_view peer_view, offsets=..., sizes=<valid_shape-or-shape>
//   pto.tload ins(<pview>) outs(<tile>) with an optional A5 L2 hint
static std::string MakeRemoteLoadCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 4 || op->args_.size() == 5, op->span_)
      << "pld.tile.remote_load requires 4 or 5 arguments "
         "(target, peer, offsets, shape[, valid_shape]), got "
      << op->args_.size();

  const auto support = codegen.GetBackend().CheckOpSupport(op);
  CHECK_SPAN(support.status == OpSupportStatus::Supported, op->span_) << support.reason;
  auto binding = ResolveDistTensorBinding(op->args_[0], codegen, "pld.tile.remote_load");
  auto offsets_tuple = As<ir::MakeTuple>(op->args_[2]);
  INTERNAL_CHECK_SPAN(offsets_tuple, op->span_) << "pld.tile.remote_load offsets must be MakeTuple";
  auto shapes_tuple = As<ir::MakeTuple>(op->args_[3]);
  INTERNAL_CHECK_SPAN(shapes_tuple, op->span_) << "pld.tile.remote_load shape must be MakeTuple";
  auto result_tile_type = As<ir::TileType>(op->GetType());
  INTERNAL_CHECK_SPAN(result_tile_type, op->span_) << "pld.tile.remote_load result must be a TileType";

  // An internal FP16 remote_load may have had its read rounded up to a 32-byte
  // boundary by LowerCompositeOps, so the slice below can reach up to
  // `kRemoteLoadFp16TailPaddingElements` past the window's logical width, into
  // the block the comm domain reserves. The op's type deducer already widens
  // the source that way; the emitted view must say the same thing, or it is
  // narrower than the partition_view taken from it.
  const int64_t tail_padding =
      op->GetKwarg<bool>("allow_physical_tail_padding", false) ? ir::kRemoteLoadFp16TailPaddingElements : 0;
  auto peer_view = EmitCommRemoteView(binding, op->args_[1], codegen, tail_padding);

  const std::string dtype_str = codegen.GetTypeString(binding.type->dtype_);
  const auto result_tile_view = ir::tile_view_semantics::GetEffectiveTileView(*result_tile_type);
  const auto& valid_shape_elems = result_tile_view.valid_shape;
  std::string partition_type = MakePartitionTensorViewType(GetDimStrings(valid_shape_elems), dtype_str);
  std::string partition_view =
      EmitPartitionViewPTO(binding.var->name_hint_ + "_peer", peer_view.ssa, peer_view.view_type_str,
                           partition_type, GetIndexOffsetCodes(offsets_tuple->elements_, codegen),
                           GetSizeCodes(valid_shape_elems, codegen), codegen);

  std::string tile_buf = codegen.GetCurrentResultTarget();
  INTERNAL_CHECK_SPAN(!tile_buf.empty(), op->span_)
      << "pld.tile.remote_load requires assignment target (tile_buf)";
  std::string tile_buf_type = codegen.GetCurrentResultTileBufTypeString();

  std::ostringstream tload;
  tload << "pto.tload ins(" << partition_view << " : " << partition_type << ") outs(" << tile_buf << " : "
        << tile_buf_type << ")";
  if (auto hint = pto_ops_detail::GetPtoL2Hint(op, codegen.GetBackend(), false)) {
    tload << " {l2_hint = #pto.load_l2_hint<" << *hint << ">}";
  }
  codegen.Emit(tload.str());
  return "";
}

// pld.tile.remote_store(src_tile, target, peer, offsets, *, atomic) — write a
// local tile into a peer's slice of a window-bound DistributedTensor. Lowers to:
//   delems    = <inline CommContext peer-offset arithmetic> : index
//   peer_ptr  = pto.addptr local_ptr, delems
//   peer_view = pto.make_tensor_view peer_ptr, shape=..., strides=...
//   pto.partition_view peer_view, offsets=..., sizes=<tile.valid_shape padded
//                                                     with leading 1s>
//   pto.tstore ins(<tile>) outs(<pview>)
//       [{atomicType = #pto<atomic_type atomic_add>}]
//
// The optional atomicType attr is the cross-rank twin of tile.store's split-K
// accumulation: it makes the push a combine (peer_region += tile) instead of an
// overwrite, and is emitted only for AtomicType::kAdd.
//
// The tile's valid_shape is 2-D (height, width); when target_rank > 2 the
// leading (target_rank - 2) partition dims are size-1 — matching the
// notify codegen's one_dims(rank, "1") pattern — so a 2-D tile push lands
// on the inner two dims of an N-D peer slice without forcing the caller to
// reshape.
static std::string MakeRemoteStoreCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 4, op->span_)
      << "pld.tile.remote_store requires 4 arguments (src_tile, target, peer, offsets), got "
      << op->args_.size();

  auto src_tile = AsVarLike(op->args_[0]);
  INTERNAL_CHECK_SPAN(src_tile, op->span_) << "pld.tile.remote_store src_tile must be a Var or IterArg";
  auto tile_type = As<ir::TileType>(src_tile->GetType());
  INTERNAL_CHECK_SPAN(tile_type, op->span_) << "pld.tile.remote_store src_tile must have TileType";

  auto binding = ResolveDistTensorBinding(op->args_[1], codegen, "pld.tile.remote_store");
  auto offsets_tuple = As<ir::MakeTuple>(op->args_[3]);
  INTERNAL_CHECK_SPAN(offsets_tuple, op->span_) << "pld.tile.remote_store offsets must be MakeTuple";

  auto peer_view = EmitCommRemoteView(binding, op->args_[2], codegen);
  const std::string dtype_str = codegen.GetTypeString(binding.type->dtype_);

  const auto tile_view = ir::tile_view_semantics::GetEffectiveTileView(*tile_type);
  const auto& valid_shape = tile_view.valid_shape;
  INTERNAL_CHECK_SPAN(valid_shape.size() == 2, op->span_)
      << "pld.tile.remote_store tile valid_shape must be 2D";
  const size_t target_rank = binding.type->shape_.size();
  INTERNAL_CHECK_SPAN(target_rank >= 2, op->span_)
      << "pld.tile.remote_store target rank must be >= 2 to hold a 2-D tile";

  std::vector<std::string> dim_strs(target_rank - 2, "1");
  std::vector<std::string> size_codes(target_rank - 2,
                                      codegen.GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX));
  auto append_dim = [&](const ir::ExprPtr& expr) {
    if (auto c = As<ir::ConstInt>(expr)) {
      dim_strs.push_back(std::to_string(c->value_));
    } else {
      dim_strs.emplace_back("?");
    }
    size_codes.push_back(codegen.GetExprAsCode(expr));
  };
  append_dim(valid_shape[0]);
  append_dim(valid_shape[1]);
  const std::string partition_type = MakePartitionTensorViewType(dim_strs, dtype_str);

  std::string partition_view = EmitPartitionViewPTO(
      binding.var->name_hint_ + "_peer", peer_view.ssa, peer_view.view_type_str, partition_type,
      GetIndexOffsetCodes(offsets_tuple->elements_, codegen), size_codes, codegen);

  std::string tile_buf = codegen.GetVarName(src_tile);
  std::string tile_buf_type = codegen.GetExprTypeAnnotation(op->args_[0]);

  std::ostringstream tstore_line;
  tstore_line << "pto.tstore ins(" << tile_buf;
  if (!tile_buf_type.empty()) {
    tstore_line << " : " << tile_buf_type;
  }
  tstore_line << ") outs(" << partition_view << " : " << partition_type << ")";

  // Optional atomic-add combine mode — the cross-rank twin of tile.store's
  // split-K accumulation, and what an all-to-all combine needs to sum peers'
  // contributions in place. The attr is emitted only for atomic_add so a plain
  // remote_store's codegen stays byte-identical (pto.tstore's atomicType
  // defaults to none).
  const int atomic_int = op->GetKwarg<int>("atomic", 0);
  INTERNAL_CHECK_SPAN(atomic_int == static_cast<int>(ir::AtomicType::kNone) ||
                          atomic_int == static_cast<int>(ir::AtomicType::kAdd),
                      op->span_)
      << "pld.tile.remote_store atomic kwarg must encode AtomicType::kNone or kAdd, got " << atomic_int;
  if (atomic_int == static_cast<int>(ir::AtomicType::kAdd)) {
    // Same backend restriction as tile.store: bf16 atomic-add into GM is only
    // honoured on the A2/A3 store path (pto-isa set_atomic_bf16). The hardware
    // atomic dispatch keys on the GM *destination* dtype, which here is the
    // peer window's dtype.
    const auto support = codegen.GetBackend().CheckOpSupport(op);
    CHECK_SPAN(support.status != OpSupportStatus::Unsupported, op->span_) << support.reason;
    tstore_line << " {atomicType = #pto<atomic_type atomic_add>}";
  }
  codegen.Emit(tstore_line.str());

  // Direct UB-to-GM TSTORE bypasses the scalar D-cache.
  // InsertCommFence inserts the GM release fence.
  return "";
}

// pld.system.notify(target, peer, offsets, value, *, op) — atomically signal a
// peer rank's slot in a DistributedTensor signal matrix.
//   delems = <inline CommContext peer-offset arithmetic> : index
//   peer_ptr = pto.addptr local_ptr, delems
//   peer_view = pto.make_tensor_view peer_ptr, shape=..., strides=...
//   pto.partition_view peer_view, sizes=[1, ..., 1]
//   pto.comm.tnotify(<pview>, <value>) {notifyOp = #pto<notify_op (set|atomic_add)>}
static std::string MakeNotifyCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 4, op->span_)
      << "pld.system.notify requires 4 arguments (target, peer, offsets, "
         "value), got "
      << op->args_.size();

  auto binding = ResolveDistTensorBinding(op->args_[0], codegen, "pld.system.notify");
  auto offsets_tuple = As<ir::MakeTuple>(op->args_[2]);
  INTERNAL_CHECK_SPAN(offsets_tuple, op->span_) << "pld.system.notify offsets must be MakeTuple";

  const int notify_op_int = op->GetKwarg<int>("op", 0);
  CHECK(notify_op_int == static_cast<int>(ir::NotifyOp::kAtomicAdd) ||
        notify_op_int == static_cast<int>(ir::NotifyOp::kSet))
      << "pld.system.notify op kwarg must encode NotifyOp::kAtomicAdd or kSet, got " << notify_op_int;
  const std::string notify_attr =
      notify_op_int == static_cast<int>(ir::NotifyOp::kAtomicAdd) ? "atomic_add" : "set";

  auto peer_view = EmitCommRemoteView(binding, op->args_[1], codegen);

  // Notify slot is a single signal cell — partition_view sizes are 1 per dim.
  const std::string dtype_str = codegen.GetTypeString(binding.type->dtype_);
  const size_t rank = binding.type->shape_.size();
  std::vector<std::string> one_dims(rank, "1");
  std::vector<std::string> one_size_ssa(rank,
                                        codegen.GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX));
  std::string partition_type = MakePartitionTensorViewType(one_dims, dtype_str);
  std::string partition_view = EmitPartitionViewPTO(
      binding.var->name_hint_ + "_peer", peer_view.ssa, peer_view.view_type_str, partition_type,
      GetIndexOffsetCodes(offsets_tuple->elements_, codegen), one_size_ssa, codegen);

  // PTOAS's TNotifyOp declares `value` as AnySignlessInteger with an
  // additional 32-bit-width verifier check (the comm ISA's signal slot is a
  // fixed i32 register) — MLIR's IndexType does not satisfy that, so a
  // pl.range loop induction variable (default dtype INDEX) used as `value`
  // would otherwise reach PTOAS as `index` and fail to parse ("invalid kind
  // of type specified"). Cast to i32 the same way pto_ops_datamove.cpp casts
  // blockLen for its own "must be i32 per PTO ISA" operand; EmitCastToI32 is
  // a no-op when the operand is already INT32.
  std::string value_ssa = codegen.GetExprAsCode(op->args_[3]);
  auto value_scalar = As<ir::ScalarType>(op->args_[3]->GetType());
  CHECK(value_scalar) << "pld.system.notify value must have ScalarType, got "
                      << op->args_[3]->GetType()->TypeName();
  value_ssa = codegen.EmitCastToI32(op->args_[3], value_ssa);
  std::string value_type = codegen.GetTypeString(DataType::INT32);
  // A notify publishes completion to a peer. Pipeline synchronisation before
  // TNOTIFY is PTOAS's responsibility — its TNotify lowering drains what it
  // issued (MTE2/MTE3) and owns the ordering. Do NOT emit a pto.barrier here:
  // a conservative catch-all reads as a workaround, and a minimal-scope drain
  // (e.g. PIPE_V) would assert a claim about PTOAS's internals that the layer
  // above must not depend on. Validated on-device: the notify/wait ST set
  // passes with no barrier at all — see the PR thread.
  std::ostringstream tnotify;
  tnotify << "pto.comm.tnotify(" << partition_view << ", " << value_ssa << " : " << partition_type << ", "
          << value_type << ") {notifyOp = #pto<notify_op " << notify_attr << ">}";
  codegen.Emit(tnotify.str());
  return "";
}

// pld.system.wait(signal, offsets, expected, *, cmp) — block until local signal
// slot satisfies cmp against expected. wait is local (no peer arithmetic):
//   pto.partition_view <local_view>, offsets=..., sizes=[1,..,1]
//   pto.comm.twait(<pview>, <expected>) {cmp = #pto<wait_cmp (eq|ge)>}
static std::string MakeWaitCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
      << "pld.system.wait requires 3 arguments (signal, offsets, expected), got " << op->args_.size();

  auto signal_var = AsVarLike(op->args_[0]);
  CHECK(signal_var) << "pld.system.wait signal must be a Var-like expression";
  auto dist_type = As<ir::DistributedTensorType>(signal_var->GetType());
  CHECK(dist_type) << "pld.system.wait signal must be DistributedTensorType, got "
                   << signal_var->GetType()->TypeName();

  auto offsets_tuple = As<ir::MakeTuple>(op->args_[1]);
  INTERNAL_CHECK_SPAN(offsets_tuple, op->span_) << "pld.system.wait offsets must be MakeTuple";

  const int cmp_int = op->GetKwarg<int>("cmp", 0);
  CHECK(cmp_int == static_cast<int>(ir::WaitCmp::kEq) || cmp_int == static_cast<int>(ir::WaitCmp::kGe))
      << "pld.system.wait cmp kwarg must encode WaitCmp::kEq or kGe, got " << cmp_int;
  const std::string cmp_attr = cmp_int == static_cast<int>(ir::WaitCmp::kEq) ? "eq" : "ge";

  // Reuse the local tensor_view created by EmitMakeTensorViews — wait only
  // touches the local signal slot. The view's MLIR type must match the
  // emit-time form (all dims printed as ``?``), not the IR-level concrete
  // shape, otherwise the SSA value picks up two incompatible types when other
  // uses (tile.load, etc.) reference the same view. Mirrors tile.load at
  // line 1192 above.
  std::string local_view = codegen.GetOrCreateTensorView(signal_var);
  std::string local_view_type = codegen.GetTensorViewTypeString(dist_type.get(), local_view);
  const std::string dtype_str = codegen.GetTypeString(dist_type->dtype_);
  const size_t rank = dist_type->shape_.size();

  std::vector<std::string> one_dims(rank, "1");
  std::vector<std::string> one_size_ssa(rank,
                                        codegen.GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX));
  std::string partition_type = MakePartitionTensorViewType(one_dims, dtype_str);
  std::string partition_view =
      EmitPartitionViewPTO(signal_var->name_hint_ + "_local", local_view, local_view_type, partition_type,
                           GetIndexOffsetCodes(offsets_tuple->elements_, codegen), one_size_ssa, codegen);

  // PTOAS's TWaitOp declares `cmpValue` as AnySignlessInteger with an
  // additional 32-bit-width verifier check — see notify codegen above for
  // the full rationale. Cast to i32 so a pl.range loop induction variable
  // (default dtype INDEX, e.g. `expected=step + 1`) doesn't reach PTOAS as
  // `index` and fail with "invalid kind of type specified". EmitCastToI32
  // is a no-op when the operand is already INT32.
  std::string expected_ssa = codegen.GetExprAsCode(op->args_[2]);
  auto expected_scalar = As<ir::ScalarType>(op->args_[2]->GetType());
  CHECK(expected_scalar) << "pld.system.wait expected must have ScalarType, got "
                         << op->args_[2]->GetType()->TypeName();
  expected_ssa = codegen.EmitCastToI32(op->args_[2], expected_ssa);
  std::string expected_type = codegen.GetTypeString(DataType::INT32);
  std::ostringstream twait;
  twait << "pto.comm.twait(" << partition_view << ", " << expected_ssa << " : " << partition_type << ", "
        << expected_type << ") {cmp = #pto<wait_cmp " << cmp_attr << ">}";
  codegen.Emit(twait.str());
  return "";
}

// pld.system.defer_wait(signal, offsets, expected, *, cmp) — register a local
// signal slot as this task's deferred completion condition. Unlike wait, this
// does not emit pto.comm.twait and therefore does not occupy the AIV core while a
// peer is still producing data. The generated kernel wrapper implements the
// checked runtime adapter and forwards kernel_entry's raw args so it can reach
// the scheduler-owned AsyncCtx.
static std::string MakeDeferWaitCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
      << "pld.system.defer_wait requires 3 arguments (signal, offsets, expected), got " << op->args_.size();

  auto signal_var = AsVarLike(op->args_[0]);
  INTERNAL_CHECK_SPAN(signal_var, op->span_) << "pld.system.defer_wait signal must be a Var-like expression";
  auto dist_type = As<ir::DistributedTensorType>(signal_var->GetType());
  CHECK_SPAN(dist_type, op->span_)
      << "pld.system.defer_wait currently supports only a direct DistributedTensor function parameter; "
         "tensor.slice/tensor.view and other signal aliases are not supported because their logical origin "
         "is not encoded for deferred-completion lowering (got "
      << signal_var->GetType()->TypeName() << ")";
  INTERNAL_CHECK_SPAN(dist_type->dtype_ == DataType::INT32, op->span_)
      << "pld.system.defer_wait signal dtype must be INT32, got " << dist_type->dtype_.ToString();

  auto offsets_tuple = As<ir::MakeTuple>(op->args_[1]);
  INTERNAL_CHECK_SPAN(offsets_tuple, op->span_) << "pld.system.defer_wait offsets must be MakeTuple";
  const size_t rank = dist_type->shape_.size();
  INTERNAL_CHECK_SPAN(offsets_tuple->elements_.size() == rank, op->span_)
      << "pld.system.defer_wait offsets rank " << offsets_tuple->elements_.size()
      << " does not match signal rank " << rank;

  const int cmp_int = op->GetKwarg<int>("cmp", 0);
  INTERNAL_CHECK_SPAN(cmp_int == static_cast<int>(ir::WaitCmp::kGe), op->span_)
      << "pld.system.defer_wait only supports WaitCmp::kGe, got " << cmp_int;

  // A direct parameter's wrapper pointer already includes Tensor.start_offset.
  // TensorView does not carry a logical origin, however, so a tensor.slice (or
  // any other rebinding whose value SSA differs from its backing pointer) cannot
  // be flattened correctly here. Reject that shape until the IR represents the
  // origin explicitly instead of silently registering a counter in another
  // region of the allocation.
  const std::string signal_base = codegen.GetTensorBasePtr(signal_var);
  CHECK_SPAN(signal_base == codegen.GetVarName(signal_var), op->span_)
      << "pld.system.defer_wait currently supports only a direct DistributedTensor function parameter; "
         "tensor.slice/tensor.view and SSA-rebound signal aliases do not carry their logical base offset "
         "into "
         "the deferred-completion adapter";

  // Compute a flat element offset from the signal's logical strides. The
  // default pass pipeline materializes explicit TensorView strides; bare ND
  // tensors remain implicit, so derive their canonical packed stride here.
  // Passing base + element_offset separately avoids PTOAS's same-function
  // pto.addptr consumer restriction for external func.call operands.
  ir::TensorLayout layout = ir::TensorLayout::ND;
  std::vector<ExprPtr> strides;
  if (dist_type->tensor_view_.has_value()) {
    layout = dist_type->tensor_view_->layout;
    strides = dist_type->tensor_view_->stride;
  }
  // NZ is fractal and has no logical-stride representation, so the loop below
  // would flatten a coordinate that does not exist. `MaterializeTensorStrides`
  // rejects an NZ view on any tensor-like type as a user error before codegen,
  // independent of whether its stride is explicit, so reaching here with one is
  // a compiler bug rather than a bad program.
  INTERNAL_CHECK_SPAN(layout != ir::TensorLayout::NZ, op->span_)
      << "Internal error: NZ signal TensorView reached pld.system.defer_wait lowering";
  if (strides.empty()) {
    strides = ir::tensor_view_semantics::BuildLogicalStridesFromLayout(dist_type->shape_, layout);
  }
  INTERNAL_CHECK_SPAN(strides.size() == rank, op->span_)
      << "pld.system.defer_wait signal stride rank " << strides.size() << " does not match signal rank "
      << rank;

  const std::vector<ExprPtr>& bounds =
      dist_type->tensor_view_.has_value() && !dist_type->tensor_view_->valid_shape.empty()
          ? dist_type->tensor_view_->valid_shape
          : dist_type->shape_;
  INTERNAL_CHECK_SPAN(bounds.size() == rank, op->span_)
      << "pld.system.defer_wait signal bound rank " << bounds.size() << " does not match signal rank "
      << rank;

  const std::string zero = codegen.GetOrEmitConstant(static_cast<int64_t>(0), DataType::INDEX);
  std::string element_offset = zero;
  std::string any_coordinate_oob;
  auto emit_coordinate_as_index = [&](const ExprPtr& coordinate) {
    auto scalar_type = As<ScalarType>(coordinate->GetType());
    INTERNAL_CHECK_SPAN(scalar_type, op->span_)
        << "pld.system.defer_wait offset must have ScalarType, got " << coordinate->GetType()->TypeName();
    std::string value = codegen.GetExprAsCode(coordinate);
    const DataType dtype = scalar_type->dtype_;
    if (!dtype.IsUnsignedInt()) {
      return codegen.EmitCastToIndex(coordinate, value);
    }

    // MLIR's arith.index_cast accepts signless integers, not PyPTO's uiN
    // dialect types. More importantly, casting the same-bitwidth iN bridge
    // directly would sign-extend values with the high bit set (for example,
    // UINT8 200 would become -56). Preserve unsigned coordinate semantics by
    // zero-extending to i64 before converting to index. UINT64 cannot be
    // widened; values above INT64_MAX retain their high bit and are rejected
    // by the coordinate's negative/OOB guard below.
    const std::string unsigned_type = codegen.GetTypeString(dtype);
    const std::string signless_type = unsigned_type.substr(1);  // uiN -> iN
    std::string signless = codegen.NewTemp();
    codegen.Emit(signless + " = builtin.unrealized_conversion_cast " + value + " : " + unsigned_type +
                 " to " + signless_type);
    if (dtype.GetBit() < 64) {
      std::string widened = codegen.NewTemp();
      codegen.Emit(widened + " = arith.extui " + signless + " : " + signless_type + " to i64");
      signless = std::move(widened);
    }
    std::string index = codegen.NewTemp();
    codegen.Emit(index + " = arith.index_cast " + signless + " : i64 to index");
    return index;
  };
  for (size_t i = 0; i < rank; ++i) {
    const std::string offset = emit_coordinate_as_index(offsets_tuple->elements_[i]);
    std::string bound;
    if (auto constant = As<ir::ConstInt>(bounds[i])) {
      bound = codegen.GetOrEmitConstant(constant->value_, DataType::INDEX);
    } else {
      bound = codegen.EmitCastToIndex(bounds[i], codegen.GetExprAsCode(bounds[i]));
    }
    std::string negative = codegen.NewTemp();
    codegen.Emit(negative + " = arith.cmpi slt, " + offset + ", " + zero + " : index");
    std::string past_end = codegen.NewTemp();
    codegen.Emit(past_end + " = arith.cmpi sge, " + offset + ", " + bound + " : index");
    std::string coordinate_oob = codegen.NewTemp();
    codegen.Emit(coordinate_oob + " = arith.ori " + negative + ", " + past_end + " : i1");
    if (any_coordinate_oob.empty()) {
      any_coordinate_oob = std::move(coordinate_oob);
    } else {
      std::string combined_oob = codegen.NewTemp();
      codegen.Emit(combined_oob + " = arith.ori " + any_coordinate_oob + ", " + coordinate_oob + " : i1");
      any_coordinate_oob = std::move(combined_oob);
    }

    std::string stride;
    if (auto constant = As<ir::ConstInt>(strides[i])) {
      stride = codegen.GetOrEmitConstant(constant->value_, DataType::INDEX);
    } else {
      stride = codegen.EmitCastToIndex(strides[i], codegen.GetExprAsCode(strides[i]));
    }
    std::string term = codegen.NewTemp();
    codegen.Emit(term + " = arith.muli " + offset + ", " + stride + " : index");
    std::string next = codegen.NewTemp();
    codegen.Emit(next + " = arith.addi " + element_offset + ", " + term + " : index");
    element_offset = std::move(next);
  }

  INTERNAL_CHECK_SPAN(!any_coordinate_oob.empty(), op->span_)
      << "pld.system.defer_wait signal must have rank >= 1";
  const std::string invalid_offset = codegen.GetOrEmitConstant(static_cast<int64_t>(-1), DataType::INDEX);
  std::string checked_element_offset = codegen.NewTemp();
  codegen.Emit(checked_element_offset + " = arith.select " + any_coordinate_oob + ", " + invalid_offset +
               ", " + element_offset + " : index");
  std::string element_offset_i64 = codegen.NewTemp();
  codegen.Emit(element_offset_i64 + " = arith.index_cast " + checked_element_offset + " : index to i64");

  auto expected_scalar = As<ScalarType>(op->args_[2]->GetType());
  INTERNAL_CHECK_SPAN(expected_scalar, op->span_)
      << "pld.system.defer_wait expected must have ScalarType, got " << op->args_[2]->GetType()->TypeName();
  INTERNAL_CHECK_SPAN(expected_scalar->dtype_.IsInt() || expected_scalar->dtype_ == DataType::INDEX,
                      op->span_)
      << "pld.system.defer_wait expected must be integer or index typed";
  std::string expected_i64 = codegen.GetExprAsCode(op->args_[2]);
  const DataType expected_dtype = expected_scalar->dtype_;
  if (expected_dtype == DataType::INDEX) {
    std::string casted = codegen.NewTemp();
    codegen.Emit(casted + " = arith.index_cast " + expected_i64 + " : index to i64");
    expected_i64 = std::move(casted);
  } else if (expected_dtype == DataType::UINT64) {
    std::string casted = codegen.NewTemp();
    codegen.Emit(casted + " = builtin.unrealized_conversion_cast " + expected_i64 + " : ui64 to i64");
    expected_i64 = std::move(casted);
  } else if (expected_dtype != DataType::INT64) {
    std::string source_type = codegen.GetTypeString(expected_dtype);
    if (expected_dtype.IsUnsignedInt()) {
      std::string signless = codegen.NewTemp();
      const std::string signless_type = source_type.substr(1);  // uiN -> iN
      codegen.Emit(signless + " = builtin.unrealized_conversion_cast " + expected_i64 + " : " + source_type +
                   " to " + signless_type);
      expected_i64 = std::move(signless);
      source_type = signless_type;
    }
    std::string casted = codegen.NewTemp();
    const std::string extension = expected_dtype.IsUnsignedInt() ? "arith.extui" : "arith.extsi";
    codegen.Emit(casted + " = " + extension + " " + expected_i64 + " : " + source_type + " to i64");
    expected_i64 = std::move(casted);
  }

  const std::string raw_args = codegen.GetDeferredCompletionRawArgsSSA();
  INTERNAL_CHECK_SPAN(!raw_args.empty(), op->span_)
      << "pld.system.defer_wait requires the hidden raw dispatch-args parameter";
  const std::string adapter = codegen.RegisterDeferredCompletionAdapter();
  codegen.Emit("func.call @" + adapter + "(" + raw_args + ", " + signal_base + ", " + element_offset_i64 +
               ", " + expected_i64 + ") : (!pto.ptr<i64>, !pto.ptr<i32>, i64, i64) -> ()");
  return "";
}

static void EmitTransferBarrier(codegen::PTOCodegen& codegen) {
  // BUFID forbids manual pipe barriers. A GM fence still drains the transfer pipes.
  codegen.Emit(codegen.UsesBufferIdSync() ? "pto.fence.barrier_all #pto.fence_scope<gm>"
                                          : "pto.barrier <PIPE_ALL>");
}

// pld.tile.put(dst, peer, src, stage[, dst_offsets, src_offsets, shape],
//              *, atomic) - synchronous cross-rank bulk write of the local
// slice `src` into the peer rank's slice of `dst`. `stage` is a VEC scratch
// TileType pre-allocated by an IR-level `tile.create` (so the memory allocator
// gives it a UB address before codegen at --pto-level=level3).
// Lowers to:
//   delems   = <inline CommContext peer-offset arithmetic> : index
//   dst_ptr  = pto.addptr <dst_local_ptr>, delems
//   dst_view = pto.make_tensor_view dst_ptr, shape=..., strides=...
//   dst_pv   = pto.partition_view dst_view, offsets=<dst_offsets>, sizes=<transfer_shape>
//   src_pv   = pto.partition_view <src_local_view>, offsets=<src_offsets>, sizes=<transfer_shape>
//   pto.comm.tput(dst_pv, src_pv, buf(%stage)
//       : <ptype>, <ptype>, <stage_type>) {atomicType = #pto<atomic_type (atomic_none|atomic_add)>}
//
// Full-slice tile.put (4 args) uses zero offsets and the full dst/src shape.
// Subregion tile.put (7 args) uses the explicit offsets and transfer shape that
// ConvertTensorToTileOps forwarded from user-facing pld.tensor.put. The stage
// tile carries the full transfer extent OR (when chunk_rows/chunk_cols were
// supplied) a sub-tile of it; pto-isa TPUT reads the full extent from the
// partition views and 2-D-slides the transfer through the stage tile, so the
// stage only has to fit within the flattened transfer (verified by
// DeducePutTileType), not equal it.
static std::string MakePutCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  const size_t n = op->args_.size();
  INTERNAL_CHECK_SPAN(n == 4 || n == 5 || n == 7 || n == 8, op->span_)
      << "pld.tile.put requires 4/5 (single/double stage, full-slice) or 7/8 (single/double stage, "
         "subregion) arguments (dst, peer, src, stage[, stage2][, dst_offsets, src_offsets, shape]), got "
      << n;
  // Optional second staging tile (ping-pong double-buffering). The region
  // tuples, when present, always follow the stage operand(s).
  const bool has_stage2 = (n == 5 || n == 8);
  const bool has_region = (n == 7 || n == 8);
  const size_t region_base = 4 + (has_stage2 ? 1 : 0);

  // dst: remote (peer-addressed) DistributedTensor destination.
  auto dst_binding = ResolveDistTensorBinding(op->args_[0], codegen, "pld.tile.put");

  // src: local source — DistributedTensor (window-bound) or plain Tensor.
  // Both reuse the local tensor_view created by EmitMakeTensorViews (no peer
  // arithmetic, like wait's signal). TPUT only requires src to be a readable
  // local GM region; window membership is not needed on the source side.
  auto src_var = AsVarLike(op->args_[2]);
  CHECK(src_var) << "pld.tile.put src must be a Var-like expression";
  auto src_tt = AsTensorTypeLike(src_var->GetType());
  CHECK(src_tt) << "pld.tile.put src must be a Tensor or DistributedTensor, got "
                << src_var->GetType()->TypeName();

  const int atomic_int = op->GetKwarg<int>("atomic", 0);
  CHECK(atomic_int == static_cast<int>(ir::AtomicType::kNone) ||
        atomic_int == static_cast<int>(ir::AtomicType::kAdd))
      << "pld.tile.put atomic kwarg must encode AtomicType::kNone or kAdd, got " << atomic_int;
  const std::string atomic_attr =
      atomic_int == static_cast<int>(ir::AtomicType::kAdd) ? "atomic_add" : "atomic_none";

  const auto& shape = dst_binding.type->shape_;
  const size_t rank = shape.size();
  INTERNAL_CHECK_SPAN(rank >= 1, op->span_) << "pld.tile.put requires rank >= 1";
  const std::string dtype_str = codegen.GetTypeString(dst_binding.type->dtype_);

  std::vector<std::string> dst_offsets;
  std::vector<std::string> src_offsets;
  std::vector<std::string> size_ssa;
  std::vector<ExprPtr> transfer_shape;

  if (!has_region) {
    // Full-slice partition views: offsets all-zero, sizes = full shape. dst and
    // src share the same partition_tensor_view type (same dtype + static shape).
    std::string c0 = codegen.GetOrEmitConstant(static_cast<int64_t>(0), DataType::INDEX);
    dst_offsets.assign(rank, c0);
    src_offsets.assign(rank, c0);
    transfer_shape = shape;
    size_ssa = GetSizeCodes(transfer_shape, codegen);
  } else {
    // Subregion partition views: user-facing tensor.put supplied the two
    // offset tuples plus a shared static transfer shape. The explicit stage
    // tile was sized to this transfer shape by ConvertTensorToTileOps.
    auto dst_offsets_tuple = As<ir::MakeTuple>(op->args_[region_base]);
    auto src_offsets_tuple = As<ir::MakeTuple>(op->args_[region_base + 1]);
    auto shape_tuple = As<ir::MakeTuple>(op->args_[region_base + 2]);
    INTERNAL_CHECK_SPAN(dst_offsets_tuple, op->span_) << "pld.tile.put dst_offsets must be MakeTuple";
    INTERNAL_CHECK_SPAN(src_offsets_tuple, op->span_) << "pld.tile.put src_offsets must be MakeTuple";
    INTERNAL_CHECK_SPAN(shape_tuple, op->span_) << "pld.tile.put shape must be MakeTuple";
    INTERNAL_CHECK_SPAN(dst_offsets_tuple->elements_.size() == rank, op->span_)
        << "pld.tile.put dst_offsets rank must match tensor rank";
    INTERNAL_CHECK_SPAN(src_offsets_tuple->elements_.size() == rank, op->span_)
        << "pld.tile.put src_offsets rank must match tensor rank";
    INTERNAL_CHECK_SPAN(shape_tuple->elements_.size() == rank, op->span_)
        << "pld.tile.put shape rank must match tensor rank";
    dst_offsets = GetIndexOffsetCodes(dst_offsets_tuple->elements_, codegen);
    src_offsets = GetIndexOffsetCodes(src_offsets_tuple->elements_, codegen);
    transfer_shape = shape_tuple->elements_;
    size_ssa = GetSizeCodes(transfer_shape, codegen);
  }

  std::string partition_type = MakePartitionTensorViewType(GetDimStrings(transfer_shape), dtype_str);

  // dst: inline peer-offset + addptr + make_tensor_view at the call site, then
  // a full-slice or subregion partition_view.
  auto dst_peer_view = EmitCommRemoteView(dst_binding, op->args_[1], codegen);
  std::string dst_pview =
      EmitPartitionViewPTO(dst_binding.var->name_hint_ + "_peer", dst_peer_view.ssa,
                           dst_peer_view.view_type_str, partition_type, dst_offsets, size_ssa, codegen);

  // src: local tensor_view + full-slice or subregion partition_view (no peer arithmetic).
  // Use the shared helper for the source view type so it matches the dynamic-dim
  // tensor_view SSA that GetOrCreateTensorView emits (mirroring dst's peer view
  // and every other tensor-view op in this file); a hand-rolled static-shape
  // string would mismatch that SSA's type.
  std::string src_local_view = codegen.GetOrCreateTensorView(src_var);
  std::string src_view_type = codegen.GetTensorViewTypeString(src_tt.get(), src_local_view);
  std::string src_pview = EmitPartitionViewPTO(src_var->name_hint_ + "_local", src_local_view, src_view_type,
                                               partition_type, src_offsets, size_ssa, codegen);

  std::string stage = codegen.GetExprAsCode(op->args_[3]);
  std::string stage_type = codegen.GetExprTypeAnnotation(op->args_[3]);
  INTERNAL_CHECK_SPAN(!stage_type.empty(), op->span_)
      << "Internal error: pld.tile.put stage tile " << stage << " has no tile_buf type annotation";

  // Optional second staging tile selects pto-isa's ping-pong TPUT overload. Both
  // tiles ride in a single buf(...) operand group, each contributing a trailing
  // tile_buf type in the operand type list.
  std::string stage2, stage2_type;
  if (has_stage2) {
    stage2 = codegen.GetExprAsCode(op->args_[4]);
    stage2_type = codegen.GetExprTypeAnnotation(op->args_[4]);
    INTERNAL_CHECK_SPAN(!stage2_type.empty(), op->span_)
        << "Internal error: pld.tile.put stage2 tile " << stage2 << " has no tile_buf type annotation";
  }

  // The VEC staging tile(s) are not synthesized here: pld.tensor.put has already
  // been lowered to tile.create + pld.tile.put so the allocator can assign the
  // stage tile(s) real UB addresses before this PTO emission step.

  // TPUT reads the local source GM through MTE2. If the caller populated that
  // source via an immediately preceding TSTORE, order the store before TPUT's
  // source read; otherwise one rank can observe stale zeros while another wins
  // the timing race.
  EmitTransferBarrier(codegen);

  std::ostringstream tput;
  tput << "pto.comm.tput(" << dst_pview << ", " << src_pview << ", buf(" << stage;
  if (has_stage2) tput << ", " << stage2;
  tput << ") : " << partition_type << ", " << partition_type << ", " << stage_type;
  if (has_stage2) tput << ", " << stage2_type;
  tput << ") {atomicType = #pto<atomic_type " << atomic_attr << ">}";
  codegen.Emit(tput.str());

  // InsertCommFence supplies the GM release fence for the peer DMA write.
  return "";
}

static std::string MakeGetCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& codegen = AsPto(codegen_base);
  const size_t n = op->args_.size();
  INTERNAL_CHECK_SPAN(n == 4 || n == 5 || n == 7 || n == 8, op->span_)
      << "pld.tile.get requires 4/5 (single/double stage, full-slice) or 7/8 (single/double stage, "
         "subregion) arguments (dst, peer, src, stage[, stage2][, dst_offsets, src_offsets, shape]), got "
      << n;
  const bool has_stage2 = (n == 5 || n == 8);
  const bool has_region = (n == 7 || n == 8);
  const size_t region_base = 4 + (has_stage2 ? 1 : 0);

  // dst: local destination — DistributedTensor (window-bound) or plain Tensor.
  // Both reuse the local tensor_view created by EmitMakeTensorViews (no peer
  // arithmetic, like wait's signal). TGET only requires dst to be a writable
  // local GM region; window membership is not needed on the destination side.
  auto dst_var = AsVarLike(op->args_[0]);
  CHECK(dst_var) << "pld.tile.get dst must be a Var-like expression";
  auto dst_tt = AsTensorTypeLike(dst_var->GetType());
  CHECK(dst_tt) << "pld.tile.get dst must be a Tensor or DistributedTensor, got "
                << dst_var->GetType()->TypeName();

  // src: remote (peer-addressed) DistributedTensor source.
  auto src_binding = ResolveDistTensorBinding(op->args_[2], codegen, "pld.tile.get");
  auto peer_scalar = As<ir::ScalarType>(op->args_[1]->GetType());
  CHECK(peer_scalar) << "pld.tile.get peer must be ScalarType at codegen, got "
                     << op->args_[1]->GetType()->TypeName();

  const auto& dst_shape = dst_tt->shape_;
  const size_t rank = dst_shape.size();
  const std::string dtype_str = codegen.GetTypeString(dst_tt->dtype_);

  std::vector<std::string> dst_offsets;
  std::vector<std::string> src_offsets;
  std::vector<std::string> size_ssa;
  std::vector<ExprPtr> transfer_shape;

  if (!has_region) {
    std::string c0 = codegen.GetOrEmitConstant(static_cast<int64_t>(0), DataType::INDEX);
    dst_offsets.assign(rank, c0);
    src_offsets.assign(rank, c0);
    transfer_shape = dst_shape;
    size_ssa = GetSizeCodes(transfer_shape, codegen);
  } else {
    auto dst_offsets_tuple = As<ir::MakeTuple>(op->args_[region_base]);
    auto src_offsets_tuple = As<ir::MakeTuple>(op->args_[region_base + 1]);
    auto shape_tuple = As<ir::MakeTuple>(op->args_[region_base + 2]);
    INTERNAL_CHECK_SPAN(dst_offsets_tuple, op->span_) << op->op_->name_ << " dst_offsets must be MakeTuple";
    INTERNAL_CHECK_SPAN(src_offsets_tuple, op->span_) << op->op_->name_ << " src_offsets must be MakeTuple";
    INTERNAL_CHECK_SPAN(shape_tuple, op->span_) << op->op_->name_ << " shape must be MakeTuple";
    INTERNAL_CHECK_SPAN(dst_offsets_tuple->elements_.size() == rank, op->span_)
        << op->op_->name_ << " dst_offsets rank must match tensor rank";
    INTERNAL_CHECK_SPAN(src_offsets_tuple->elements_.size() == rank, op->span_)
        << op->op_->name_ << " src_offsets rank must match tensor rank";
    INTERNAL_CHECK_SPAN(shape_tuple->elements_.size() == rank, op->span_)
        << op->op_->name_ << " shape rank must match tensor rank";
    dst_offsets = GetIndexOffsetCodes(dst_offsets_tuple->elements_, codegen);
    src_offsets = GetIndexOffsetCodes(src_offsets_tuple->elements_, codegen);
    transfer_shape = shape_tuple->elements_;
    size_ssa = GetSizeCodes(transfer_shape, codegen);
  }

  std::string partition_type = MakePartitionTensorViewType(GetDimStrings(transfer_shape), dtype_str);

  // dst: local tensor_view + full-slice partition_view.
  std::string dst_local_view = codegen.GetOrCreateTensorView(dst_var);
  std::string dst_view_type = codegen.GetTensorViewTypeString(dst_tt.get(), dst_local_view);
  std::string dst_pview = EmitPartitionViewPTO(dst_var->name_hint_ + "_local", dst_local_view, dst_view_type,
                                               partition_type, dst_offsets, size_ssa, codegen);

  // src: inline peer-offset + addptr + make_tensor_view at the call site, then
  // a full-slice partition_view.
  auto src_peer_view = EmitCommRemoteView(src_binding, op->args_[1], codegen);
  std::string src_pview =
      EmitPartitionViewPTO(src_binding.var->name_hint_ + "_peer", src_peer_view.ssa,
                           src_peer_view.view_type_str, partition_type, src_offsets, size_ssa, codegen);

  std::string stage = codegen.GetExprAsCode(op->args_[3]);
  std::string stage_type = codegen.GetExprTypeAnnotation(op->args_[3]);
  INTERNAL_CHECK_SPAN(!stage_type.empty(), op->span_)
      << "Internal error: pld.tile.get stage tile " << stage << " has no tile_buf type annotation";

  // Optional second staging tile selects pto-isa's ping-pong TGET overload (both
  // tiles in one buf(...) group, each with a trailing tile_buf type).
  std::string stage2, stage2_type;
  if (has_stage2) {
    stage2 = codegen.GetExprAsCode(op->args_[4]);
    stage2_type = codegen.GetExprTypeAnnotation(op->args_[4]);
    INTERNAL_CHECK_SPAN(!stage2_type.empty(), op->span_)
        << "Internal error: pld.tile.get stage2 tile " << stage2 << " has no tile_buf type annotation";
  }

  // Mirror TPUT's ordering guard. TGET may read a peer source that was just
  // populated from a local TSTORE before the cross-rank handshake; keep the
  // local store visible before the peer-side TGET source read.
  EmitTransferBarrier(codegen);

  std::ostringstream tget;
  tget << "pto.comm.tget(" << dst_pview << ", " << src_pview << ", buf(" << stage;
  if (has_stage2) tget << ", " << stage2;
  tget << ") : " << partition_type << ", " << partition_type << ", " << stage_type;
  if (has_stage2) tget << ", " << stage2_type;
  tget << ")";
  codegen.Emit(tget.str());

  // Drain TGET's writes into the local dst before returning. As with TPUT, when
  // the staging tile is smaller than the transfer pto-isa TGET 2-D-slides the
  // transfer through multiple chunks; a following local read of `dst` must not
  // race ahead of the last chunk's MTE3 store.
  //
  // WORKAROUND for PTOAS#872 (TGET counterpart): remove once PTOAS drains a
  // chunked tget itself.
  EmitTransferBarrier(codegen);
  return "";
}

// pld.tensor.put_async / pld.tensor.get_async — asynchronous URMA transfer.
//
// IR surface: (dst, peer, src[, dst_offsets, src_offsets, shape]) -> dst.
// The remote endpoint is window-bound; the local endpoint may be a plain Tensor.
// V1 has no native PTOAS
// schema for the async transfer (RFC 141 VD6), so codegen issues a *private
// external* func.call into a helper the Python backend generates per dtype:
//
//   pypto_urma_{put,get}_async_<dtype>(
//       raw_args, comm_ctx, dst_base, src_base,
//       dst_byte_offset, src_byte_offset, nbytes, peer,
//       dst_extent, src_extent)
//
// The helper resolves the peer MR, validates the URMA workspace and submits
// through ``send_request_entry``; codegen supplies the base pointers, byte
// offsets, the byte count, the peer index and each endpoint's byte span.
// Nothing is staged through UB and
// no ``pto.comm.tput``/``tget`` is emitted, so the transfer keeps the
// producer-InOut -> consumer-In completion contract of the enclosing task.
//
// The result does not allocate either: it aliases ``dst``. ``ShouldAliasResult
// ToInPlaceInput`` only covers TileType results, so the tensor alias is
// registered here explicitly.
static std::string MakeAsyncTransferCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base,
                                               bool is_put) {
  auto& codegen = AsPto(codegen_base);
  const std::string op_name = is_put ? "pld.tensor.put_async" : "pld.tensor.get_async";
  // The generated helper includes the A5 URMA runtime headers, but the common
  // distributed registrations are installed on every backend. Reject a
  // non-A5 target here instead of emitting device C++ that cannot compile.
  CHECK_SPAN(codegen.GetBackend().GetExtension<AscendUrmaSpec>() != nullptr, op->span_)
      << op_name << " requires the A5 backend; URMA async transfers are not available on the "
      << codegen.GetBackend().RequireExtension<AscendTargetSpec>().toolchain.pto_target_arch << " target";
  const size_t n = op->args_.size();
  INTERNAL_CHECK_SPAN(n == 3 || n == 6, op->span_)
      << op_name << " requires 3 (full slice) or 6 (subregion) arguments "
      << "(dst, peer, src[, dst_offsets, src_offsets, shape]), got " << n;

  auto remote_binding = ResolveDistTensorBinding(op->args_[is_put ? 0 : 2], codegen, op_name.c_str());
  auto dst_var = AsVarLike(op->args_[0]);
  auto src_var = AsVarLike(op->args_[2]);
  INTERNAL_CHECK_SPAN(dst_var && src_var, op->span_)
      << "Internal error: " << op_name << " endpoints must be Var-like expressions";
  auto dst_type = ir::AsTensorTypeLike(dst_var->GetType());
  auto src_type = ir::AsTensorTypeLike(src_var->GetType());
  INTERNAL_CHECK_SPAN(dst_type && src_type, op->span_)
      << "Internal error: " << op_name << " endpoints must be tensors";
  const std::string dst_ptr = codegen.GetTensorBasePtr(dst_var);
  const std::string src_ptr = codegen.GetTensorBasePtr(src_var);
  const DataType dtype = dst_type->dtype_;
  INTERNAL_CHECK_SPAN(dtype == src_type->dtype_, op->span_)
      << "Internal error: " << op_name << " endpoints have different dtypes (" << dtype.ToString() << " vs "
      << src_type->dtype_.ToString() << ")";
  // Offsets on the wire are bytes; the IR offsets and shapes are element
  // counts. Both operands are element addresses, so the factor is the element
  // size in bytes.
  const size_t element_bits = dtype.GetBit();
  CHECK_SPAN(element_bits >= 8 && element_bits % 8 == 0, op->span_)
      << op_name << " supports only byte-sized element types, got " << dtype.ToString() << " ("
      << element_bits << " bits)";
  const int64_t element_bytes = static_cast<int64_t>(element_bits / 8);
  INTERNAL_CHECK_SPAN(element_bytes > 0, op->span_)
      << "Internal error: " << op_name << " element size is zero for " << dtype.ToString();

  const size_t rank = dst_type->shape_.size();
  INTERNAL_CHECK_SPAN(rank >= 1, op->span_) << op_name << " requires rank >= 1";

  // Logical element strides. A direct parameter's wrapper pointer already
  // includes Tensor.start_offset, so only the subregion coordinates contribute
  // to the byte offset below.
  auto logical_strides = [&](const ir::TensorTypePtr& type) {
    std::vector<ExprPtr> strides;
    ir::TensorLayout layout = ir::TensorLayout::ND;
    if (type->tensor_view_.has_value()) {
      layout = type->tensor_view_->layout;
      strides = type->tensor_view_->stride;
    }
    INTERNAL_CHECK_SPAN(layout != ir::TensorLayout::NZ, op->span_)
        << "Internal error: NZ view reached " << op_name << " lowering";
    if (strides.empty()) {
      strides = ir::tensor_view_semantics::BuildLogicalStridesFromLayout(type->shape_, layout);
    }
    INTERNAL_CHECK_SPAN(strides.size() == type->shape_.size(), op->span_)
        << "Internal error: " << op_name << " stride rank " << strides.size() << " does not match shape rank "
        << type->shape_.size();
    return strides;
  };

  // Sum(coordinate[i] * stride[i]) in elements. A fully static subregion folds
  // to one constant; only a dynamic coordinate needs the arithmetic. When it is
  // emitted, GetIndexOffsetCodes clamps each coordinate non-negative, matching
  // the partition_view path: a negative coordinate is a verifier error, but
  // codegen must still not produce a negative address if one slips through.
  auto constant_int = [](const ExprPtr& expr) -> std::optional<int64_t> {
    if (auto constant = As<ir::ConstInt>(expr)) return constant->value_;
    return std::nullopt;
  };
  auto static_element_offset = [&](const ir::TensorTypePtr& type,
                                   const std::vector<ExprPtr>& offsets) -> std::optional<int64_t> {
    const auto strides = logical_strides(type);
    int64_t total = 0;
    for (size_t i = 0; i < offsets.size(); ++i) {
      const auto coordinate = constant_int(offsets[i]);
      const auto stride = constant_int(strides[i]);
      if (!coordinate.has_value() || !stride.has_value()) return std::nullopt;
      int64_t term = 0;
      if (__builtin_mul_overflow(*coordinate, *stride, &term) ||
          __builtin_add_overflow(total, term, &total)) {
        return std::nullopt;
      }
    }
    return total;
  };
  auto emit_element_offset = [&](const ir::TensorTypePtr& type, const std::vector<ExprPtr>& offsets,
                                 std::optional<int64_t> known) -> std::string {
    if (known.has_value()) return codegen.GetOrEmitConstant(*known, DataType::INDEX);
    const auto strides = logical_strides(type);
    std::string sum = codegen.GetOrEmitConstant(static_cast<int64_t>(0), DataType::INDEX);
    for (size_t i = 0; i < offsets.size(); ++i) {
      const std::string coordinate = GetIndexOffsetCodes({offsets[i]}, codegen).front();
      const std::string stride = GetSizeCodes({strides[i]}, codegen).front();
      const std::string term = codegen.NewTemp();
      codegen.Emit(term + " = arith.muli " + coordinate + ", " + stride + " : index");
      const std::string next = codegen.NewTemp();
      codegen.Emit(next + " = arith.addi " + sum + ", " + term + " : index");
      sum = next;
    }
    return sum;
  };

  const std::string element_bytes_index = codegen.GetOrEmitConstant(element_bytes, DataType::INDEX);
  auto emit_byte_offset = [&](const std::string& elements_index, std::optional<int64_t> known_elements) {
    if (known_elements.has_value()) {
      int64_t known_bytes = 0;
      if (!__builtin_mul_overflow(*known_elements, element_bytes, &known_bytes)) {
        return codegen.GetOrEmitConstant(known_bytes, DataType::INT64);
      }
      // Overflow: fall through to the runtime multiply rather than wrap.
    }
    const std::string bytes_index = codegen.NewTemp();
    codegen.Emit(bytes_index + " = arith.muli " + elements_index + ", " + element_bytes_index + " : index");
    const std::string bytes_i64 = codegen.NewTemp();
    codegen.Emit(bytes_i64 + " = arith.index_cast " + bytes_index + " : index to i64");
    return bytes_i64;
  };

  auto static_byte_count = [&](const std::vector<ExprPtr>& shape) -> std::optional<int64_t> {
    int64_t elements = 1;
    for (const auto& dim : shape) {
      const auto extent = constant_int(dim);
      if (!extent.has_value() || *extent <= 0) return std::nullopt;
      if (__builtin_mul_overflow(elements, *extent, &elements)) return std::nullopt;
    }
    int64_t bytes = 0;
    if (__builtin_mul_overflow(elements, element_bytes, &bytes)) return std::nullopt;
    return bytes;
  };
  auto emit_byte_count = [&](const std::vector<ExprPtr>& shape, std::optional<int64_t> known) {
    if (known.has_value()) return codegen.GetOrEmitConstant(*known, DataType::INT64);
    std::string elements_i64 = codegen.GetOrEmitConstant(static_cast<int64_t>(1), DataType::INT64);
    for (const auto& dim : shape) {
      const std::string dim_index = GetSizeCodes({dim}, codegen).front();
      const std::string dim_i64 = codegen.NewTemp();
      codegen.Emit(dim_i64 + " = arith.index_cast " + dim_index + " : index to i64");
      const std::string next = codegen.NewTemp();
      codegen.Emit(next + " = arith.muli " + elements_i64 + ", " + dim_i64 + " : i64");
      elements_i64 = next;
    }
    const std::string element_bytes_i64 = codegen.GetOrEmitConstant(element_bytes, DataType::INT64);
    const std::string bytes_i64 = codegen.NewTemp();
    codegen.Emit(bytes_i64 + " = arith.muli " + elements_i64 + ", " + element_bytes_i64 + " : i64");
    return bytes_i64;
  };

  // Byte span of the whole tensor view, stride gaps included:
  //   (1 + sum((shape_i - 1) * stride_i)) * sizeof(T)
  // A canonical packed view reduces to prod(shape) * sizeof(T). The adapter
  // bounds a dynamic subregion against this span, so it must cover gaps: the
  // IR verifier only bounds static coordinates, and the enclosing window holds
  // every registered buffer, so a window-only check would let an offset past
  // one tensor overwrite the next.
  auto static_span_bytes = [&](const ir::TensorTypePtr& type) -> std::optional<int64_t> {
    const auto strides = logical_strides(type);
    int64_t elements = 1;
    for (size_t i = 0; i < type->shape_.size(); ++i) {
      const auto dim = constant_int(type->shape_[i]);
      const auto stride = constant_int(strides[i]);
      if (!dim.has_value() || !stride.has_value() || *dim <= 0) return std::nullopt;
      int64_t span = 0;
      if (__builtin_mul_overflow(*dim - 1, *stride, &span) ||
          __builtin_add_overflow(elements, span, &elements)) {
        return std::nullopt;
      }
    }
    int64_t bytes = 0;
    if (__builtin_mul_overflow(elements, element_bytes, &bytes)) return std::nullopt;
    return bytes;
  };
  auto emit_span_bytes = [&](const ir::TensorTypePtr& type) -> std::string {
    const auto known = static_span_bytes(type);
    if (known.has_value()) return codegen.GetOrEmitConstant(*known, DataType::INT64);
    const auto strides = logical_strides(type);
    const std::string one_index = codegen.GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX);
    std::string elements_index = one_index;
    for (size_t i = 0; i < type->shape_.size(); ++i) {
      const std::string dim = GetSizeCodes({type->shape_[i]}, codegen).front();
      const std::string stride = GetSizeCodes({strides[i]}, codegen).front();
      const std::string extent = codegen.NewTemp();
      codegen.Emit(extent + " = arith.subi " + dim + ", " + one_index + " : index");
      const std::string term = codegen.NewTemp();
      codegen.Emit(term + " = arith.muli " + extent + ", " + stride + " : index");
      const std::string next = codegen.NewTemp();
      codegen.Emit(next + " = arith.addi " + elements_index + ", " + term + " : index");
      elements_index = next;
    }
    const std::string bytes_index = codegen.NewTemp();
    codegen.Emit(bytes_index + " = arith.muli " + elements_index + ", " + element_bytes_index + " : index");
    const std::string bytes_i64 = codegen.NewTemp();
    codegen.Emit(bytes_i64 + " = arith.index_cast " + bytes_index + " : index to i64");
    return bytes_i64;
  };

  std::vector<ExprPtr> dst_offsets;
  std::vector<ExprPtr> src_offsets;
  std::vector<ExprPtr> transfer_shape = dst_type->shape_;
  if (n == 6) {
    auto dst_offsets_tuple = As<ir::MakeTuple>(op->args_[3]);
    auto src_offsets_tuple = As<ir::MakeTuple>(op->args_[4]);
    auto shape_tuple = As<ir::MakeTuple>(op->args_[5]);
    INTERNAL_CHECK_SPAN(dst_offsets_tuple, op->span_) << op_name << " dst_offsets must be MakeTuple";
    INTERNAL_CHECK_SPAN(src_offsets_tuple, op->span_) << op_name << " src_offsets must be MakeTuple";
    INTERNAL_CHECK_SPAN(shape_tuple, op->span_) << op_name << " shape must be MakeTuple";
    INTERNAL_CHECK_SPAN(dst_offsets_tuple->elements_.size() == rank, op->span_)
        << op_name << " dst_offsets rank " << dst_offsets_tuple->elements_.size()
        << " does not match tensor rank " << rank;
    INTERNAL_CHECK_SPAN(src_offsets_tuple->elements_.size() == rank, op->span_)
        << op_name << " src_offsets rank " << src_offsets_tuple->elements_.size()
        << " does not match tensor rank " << rank;
    INTERNAL_CHECK_SPAN(shape_tuple->elements_.size() == rank, op->span_)
        << op_name << " shape rank " << shape_tuple->elements_.size() << " does not match tensor rank "
        << rank;
    dst_offsets = dst_offsets_tuple->elements_;
    src_offsets = src_offsets_tuple->elements_;
    transfer_shape = shape_tuple->elements_;
  }

  // The full-slice form transfers nothing outside the view origin, so both
  // element offsets are the static zero.
  const auto dst_static_elements =
      n == 6 ? static_element_offset(dst_type, dst_offsets) : std::optional<int64_t>(0);
  const auto src_static_elements =
      n == 6 ? static_element_offset(src_type, src_offsets) : std::optional<int64_t>(0);
  const std::string dst_byte_offset =
      emit_byte_offset(emit_element_offset(dst_type, dst_offsets, dst_static_elements), dst_static_elements);
  const std::string src_byte_offset =
      emit_byte_offset(emit_element_offset(src_type, src_offsets, src_static_elements), src_static_elements);
  std::string byte_count = emit_byte_count(transfer_shape, static_byte_count(transfer_shape));
  // A dynamic subregion can satisfy the flattened span check and still cross
  // an inner dimension: a 32-wide row slice starting at a runtime column 50 of
  // a 64-wide row is contiguous in memory but selects different elements than
  // the rectangle. The IR verifier bounds static coordinates per dimension, so
  // reproduce that check at runtime. An invalid region collapses to a zero
  // byte count, which the helper rejects with the async-invalid error.
  if (n == 6) {
    const std::string zero_index = codegen.GetOrEmitConstant(static_cast<int64_t>(0), DataType::INDEX);
    // GetIndexOffsetCodes clamps to zero so a negative coordinate cannot reach
    // address generation. That also makes a non-negative check on its result
    // vacuous, so the guard reads the unclamped index value instead; clamping
    // remains in place for the emitted byte offset.
    auto unclamped_offset = [&](const ExprPtr& expr) -> std::string {
      if (auto constant = As<ir::ConstInt>(expr)) {
        return codegen.GetOrEmitConstant(constant->value_, DataType::INDEX);
      }
      return codegen.EmitCastToIndex(expr, codegen.GetExprAsCode(expr));
    };
    std::string in_bounds;
    auto append_dim_checks = [&](const ir::TensorTypePtr& type, const std::vector<ExprPtr>& offsets) {
      for (size_t dim = 0; dim < type->shape_.size(); ++dim) {
        const std::string off = unclamped_offset(offsets[dim]);
        const std::string extent = GetSizeCodes({transfer_shape[dim]}, codegen).front();
        const std::string limit = GetSizeCodes({type->shape_[dim]}, codegen).front();
        // `off + extent <= limit` can wrap for large runtime coordinates and
        // pass the upper-bound check. Bound the terms separately instead: both
        // must be non-negative, the origin must fit, and the room left to the
        // endpoint limit must cover the extent. A wrapped `limit - off` only
        // feeds a guard whose `off_fits` term is already false.
        const std::string off_non_negative = codegen.NewTemp();
        codegen.Emit(off_non_negative + " = arith.cmpi sge, " + off + ", " + zero_index + " : index");
        const std::string extent_non_negative = codegen.NewTemp();
        codegen.Emit(extent_non_negative + " = arith.cmpi sge, " + extent + ", " + zero_index + " : index");
        const std::string off_fits = codegen.NewTemp();
        codegen.Emit(off_fits + " = arith.cmpi sle, " + off + ", " + limit + " : index");
        const std::string room = codegen.NewTemp();
        codegen.Emit(room + " = arith.subi " + limit + ", " + off + " : index");
        const std::string extent_fits = codegen.NewTemp();
        codegen.Emit(extent_fits + " = arith.cmpi sle, " + extent + ", " + room + " : index");
        const std::string position_ok = codegen.NewTemp();
        codegen.Emit(position_ok + " = arith.andi " + off_non_negative + ", " + extent_non_negative +
                     " : i1");
        const std::string length_ok = codegen.NewTemp();
        codegen.Emit(length_ok + " = arith.andi " + off_fits + ", " + extent_fits + " : i1");
        const std::string dim_ok = codegen.NewTemp();
        codegen.Emit(dim_ok + " = arith.andi " + position_ok + ", " + length_ok + " : i1");
        if (in_bounds.empty()) {
          in_bounds = dim_ok;
        } else {
          const std::string both = codegen.NewTemp();
          codegen.Emit(both + " = arith.andi " + in_bounds + ", " + dim_ok + " : i1");
          in_bounds = both;
        }
      }
    };
    append_dim_checks(dst_type, dst_offsets);
    append_dim_checks(src_type, src_offsets);
    const std::string zero_bytes = codegen.GetOrEmitConstant(static_cast<int64_t>(0), DataType::INT64);
    const std::string guarded = codegen.NewTemp();
    codegen.Emit(guarded + " = arith.select " + in_bounds + ", " + byte_count + ", " + zero_bytes + " : i64");
    byte_count = guarded;
  }
  const std::string dst_extent = emit_span_bytes(dst_type);
  const std::string src_extent = emit_span_bytes(src_type);
  // The helper takes a 64-bit rank coordinate. Keeping the full width avoids
  // aliasing a wide value (2**32 + 1) to a valid but unintended rank.
  const std::string peer = codegen.EmitCastToI64(op->args_[1], codegen.GetExprAsCode(op->args_[1]));

  const std::string raw_args = codegen.GetDeferredCompletionRawArgsSSA();
  INTERNAL_CHECK_SPAN(!raw_args.empty(), op->span_)
      << op_name << " requires the hidden raw dispatch-args parameter";

  const std::string pointer_type = "!pto.ptr<" + codegen.GetTypeString(dtype) + ">";
  const std::string adapter = codegen.RegisterUrmaTransferAdapter(is_put, dtype);
  // PUT resolves its remote endpoint from dst and GET from src. The helper
  // samples that endpoint's CommDomain context for the peer mapping.
  const std::string comm_ctx_ssa = remote_binding.ctx_ssa;
  codegen.Emit("func.call @" + adapter + "(" + raw_args + ", " + comm_ctx_ssa + ", " + dst_ptr + ", " +
               src_ptr + ", " + dst_byte_offset + ", " + src_byte_offset + ", " + byte_count + ", " + peer +
               ", " + dst_extent + ", " + src_extent + ") : (!pto.ptr<i64>, !pto.ptr<i64>, " + pointer_type +
               ", " + pointer_type + ", i64, i64, i64, i64, i64, i64) -> ()");

  // The result names `dst`'s storage. Bind the pointer, the CommContext and the
  // existing tensor view so a later consumer addresses the same window instead
  // of the fresh temp VisitStmt_(AssignStmt) pre-allocated for this call.
  if (auto lhs = codegen.GetCurrentResultVar()) {
    codegen.RegisterVarToMlir(lhs, dst_ptr);
    codegen.RegisterBasePtr(lhs, dst_ptr);
    const std::string dst_ctx = codegen.GetCommCtxSSAFor(dst_var.get());
    if (!dst_ctx.empty()) codegen.RegisterCommCtxFor(lhs, dst_ctx);
    const std::string dst_view = codegen.TryGetTensorView(dst_var);
    if (!dst_view.empty()) codegen.RegisterTensorView(lhs, dst_view);
  }
  return "";
}

constexpr char kRdmaSession[] = R"(!emitc.opaque<"pto::comm::AsyncSession">)";
constexpr char kRdmaSessionRef[] = R"(!emitc.opaque<"const pto::comm::AsyncSession&">)";

// The native RDMA session borrows the planned UB allocation for its lifetime.
// Completion belongs to the task; the existing verifier makes defer a marker.
static std::string MakeRdmaSessionCodegenPTO(const CallPtr& op, codegen::PTOCodegen& cg) {
  CHECK_SPAN(cg.GetBackend().RequireExtension<AscendTargetSpec>().toolchain.pto_target_arch == "a2a3",
             op->span_)
      << "RDMA sessions require the A3 backend";
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_) << "RDMA session requires planned UB scratch";
  const auto scratch = cg.GetExprAsCode(op->args_[1]);
  const auto type = cg.GetTileBufTypeStringFromTileType(ir::As<ir::TileType>(op->args_[1]->GetType()));
  const auto signature = std::string("(!pto.ptr<i64>, !pto.ptr<i64>, ") + type + ") -> " + kRdmaSession;
  cg.RegisterUrmaAdapter("pypto_rdma_make_session", signature);
  const auto session = cg.GetCurrentResultVar() ? cg.GetCurrentResultTarget() : cg.NewTemp();
  const auto initial = cg.NewTemp();
  cg.Emit(session + R"( = "emitc.variable"() {value = #emitc.opaque<"">} : () -> )" + kRdmaSession);
  cg.Emit("pto.barrier <PIPE_ALL>");
  cg.Emit(initial + " = func.call @pypto_rdma_make_session(" + cg.GetDeferredCompletionRawArgsSSA() + ", " +
          cg.GetExprAsCode(op->args_[0]) + ", " + scratch + ") : " + signature);
  cg.Emit("\"emitc.assign\"(" + session + ", " + initial + ") : (" + kRdmaSession + ", " + kRdmaSession +
          ") -> ()");
  cg.SetCurrentExprValue(session);
  return "";
}

static std::string MakeRdmaTransferCodegenPTO(const CallPtr& op, codegen::PTOCodegen& cg) {
  INTERNAL_CHECK_SPAN(op->args_.size() == 5, op->span_) << "RDMA requires a materialized session and scratch";
  const auto dst = ir::AsVarLike(op->args_[0]), src = ir::AsVarLike(op->args_[2]);
  INTERNAL_CHECK_SPAN(dst && src, op->span_)
      << "Internal error: RDMA endpoints must be materialized GM views";
  const auto type = ir::AsTensorTypeLike(dst->GetType());
  CHECK_SPAN(
      ir::As<ir::DistributedTensorType>(dst->GetType()) && ir::As<ir::DistributedTensorType>(src->GetType()),
      op->span_)
      << "RDMA requires two registered DistributedTensor endpoints";
  CHECK_SPAN(type->dtype_.GetBit() >= 8 && type->dtype_.GetBit() % 8 == 0, op->span_)
      << "RDMA requires byte-addressable elements";
  int64_t static_bytes = static_cast<int64_t>(type->dtype_.GetByte());
  bool fully_static = true;
  for (const auto& dim : type->shape_) {
    const auto extent = ir::As<ir::ConstInt>(dim);
    if (!extent) {
      fully_static = false;
      continue;
    }
    CHECK_SPAN(extent->value_ > 0 && extent->value_ <= INT32_MAX / static_bytes, op->span_)
        << "RDMA request must have a positive byte count no greater than INT32_MAX";
    static_bytes *= extent->value_;
  }
  CHECK_SPAN(!fully_static || static_bytes % 64 == 0, op->span_)
      << "RDMA request byte count must be 64-byte aligned";
  INTERNAL_CHECK_SPAN(!cg.GetCommCtxSSAFor(dst.get()).empty() && !cg.GetCommCtxSSAFor(src.get()).empty(),
                      op->span_)
      << "Internal error: RDMA endpoints require materialized communication contexts";
  auto bytes = cg.GetOrEmitConstant(static_cast<int64_t>(type->dtype_.GetByte()), DataType::INT64);
  // Bound both factors by 2^31 so each i64 product fits in 2^62. Negative
  // or oversized extents saturate to an invalid sentinel; the helper rejects
  // zero and all byte counts above INT32_MAX rather than accepting overflow.
  for (const auto& dim : type->shape_) {
    const auto extent = cg.EmitCastToI64(dim, cg.GetExprAsCode(dim));
    const auto limit = cg.GetOrEmitConstant(int64_t{INT32_MAX} + 1, DataType::INT64);
    const auto bounded = cg.NewTemp(), partial = cg.NewTemp(), product = cg.NewTemp();
    cg.Emit(bounded + " = arith.minui " + extent + ", " + limit + " : i64");
    cg.Emit(partial + " = arith.minui " + bytes + ", " + limit + " : i64");
    cg.Emit(product + " = arith.muli " + partial + ", " + bounded + " : i64");
    bytes = product;
  }
  const auto session_ref = cg.NewTemp();
  cg.Emit(session_ref + " = builtin.unrealized_conversion_cast " + cg.GetExprAsCode(op->args_[3]) + " : " +
          kRdmaSession + " to " + kRdmaSessionRef);
  // PTOAS also plans UB when tile addresses are omitted. Keep the tile live through each
  // call even though the native submit entry receives only the session's scratch binding.
  const auto scratch_type =
      cg.GetTileBufTypeStringFromTileType(ir::As<ir::TileType>(op->args_[4]->GetType()));
  const auto element = cg.GetTypeString(type->dtype_);
  CHECK_SPAN(element.rfind("!pto.", 0) != 0 && element != "i1", op->span_)
      << "RDMA requires byte-addressable elements";
  const std::string ptr = "!pto.ptr<" + element + ">";
  const bool is_put = ir::IsAsyncTransferPut(op);
  const auto name = std::string("pypto_rdma_") + (is_put ? "put_" : "get_") + element;
  const auto signature = std::string("(!pto.ptr<i64>, ") + kRdmaSessionRef + ", " + scratch_type +
                         ", !pto.ptr<i64>, !pto.ptr<i64>, " + ptr + ", " + ptr + ", i64, i64)";
  cg.RegisterUrmaAdapter(name, signature);
  cg.Emit("pto.barrier <PIPE_ALL>");
  // Both pointers are local window views. The checked helper converts the
  // remote view's offset using the peer MR and verifies the actual domain.
  const auto local_ctx = cg.GetCommCtxSSAFor(is_put ? src.get() : dst.get());
  const auto remote_ctx = cg.GetCommCtxSSAFor(is_put ? dst.get() : src.get());
  cg.Emit("func.call @" + name + "(" + cg.GetDeferredCompletionRawArgsSSA() + ", " + session_ref + ", " +
          cg.GetExprAsCode(op->args_[4]) + ", " + local_ctx + ", " + remote_ctx + ", " +
          cg.GetTensorBasePtr(dst) + ", " + cg.GetTensorBasePtr(src) + ", " + bytes + ", " +
          cg.EmitCastToI64(op->args_[1], cg.GetExprAsCode(op->args_[1])) + ") : " + signature + " -> ()");
  return "";
}

static void EmitUrmaStatusCheck(codegen::PTOCodegen& cg, const std::string& ok) {
  cg.RegisterUrmaAdapter("pypto_urma_check_status", "(!pto.ptr<i64>, i1)");
  cg.Emit("func.call @pypto_urma_check_status(" + cg.GetDeferredCompletionRawArgsSSA() + ", " + ok +
          ") : (!pto.ptr<i64>, i1) -> ()");
}

static std::string MakeUrmaSessionCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& cg = AsPto(codegen_base);
  if (op->GetKwarg<int>("engine", 0) == static_cast<int>(ir::CommEngine::kRDMA)) {
    return MakeRdmaSessionCodegenPTO(op, cg);
  }
  CHECK_SPAN(cg.GetBackend().GetExtension<AscendUrmaSpec>() != nullptr, op->span_)
      << "pld.system.make_session requires the A5 backend";
  const auto workspace = cg.NewTemp();
  const std::string signature = "(!pto.ptr<i64>) -> !pto.ptr<i8, gm>";
  cg.RegisterUrmaAdapter("pypto_urma_workspace", signature);
  cg.Emit(workspace + " = func.call @pypto_urma_workspace(" + cg.GetExprAsCode(op->args_[0]) +
          ") : " + signature);
  const auto session = cg.GetCurrentResultVar() ? cg.GetCurrentResultTarget() : cg.NewTemp();
  const auto ok = cg.NewTemp();
  cg.Emit(session + ", " + ok + " = pto.comm.build_urma_session workspace(" + workspace +
          " : !pto.ptr<i8, gm>) -> !pto.async_session<urma>, i1");
  EmitUrmaStatusCheck(cg, ok);
  cg.SetCurrentExprValue(session);
  return "";
}

constexpr char kSessionRef[] = R"(!emitc.opaque<"pto::comm::AsyncSession&">)";
// EmitC variables require an EmitC-compatible type. Both adapters use the ISA event by value.
constexpr char kUrmaEvent[] = R"(!emitc.opaque<"pto::comm::AsyncEvent">)";

// Work around PTOAS #1817: EmitC can fold a single-use func.call into its consumer, even across
// control flow. Anchor both results: sinking the event reorders submissions, and sinking the wait
// into a loop that reads its success flag can skip or repeat it. A statement assignment fixes the
// evaluation point without adding a fence or changing the adapter ABI.
static std::string EmitUrmaCallResult(codegen::PTOCodegen& cg, const std::string& call,
                                      const std::string& type, const std::string& initializer) {
  const auto value = cg.NewTemp();
  const auto result = cg.GetCurrentResultVar() ? cg.GetCurrentResultTarget() : cg.NewTemp();
  cg.Emit(value + " = " + call);
  cg.Emit(result + " = \"emitc.variable\"() {value = " + initializer + "} : () -> " + type);
  cg.Emit("emitc.assign " + value + " : " + type + " to " + result + " : " + type);
  return result;
}

static std::string EmitUrmaSessionRef(codegen::PTOCodegen& cg, const std::string& session) {
  // PTOAS lowers a native session in an external function signature by value.
  // Bind a C++ reference so the adapter shares the builder's mutable session.
  const auto session_ref = cg.NewTemp();
  cg.Emit(session_ref + " = builtin.unrealized_conversion_cast " + session +
          " : !pto.async_session<urma> to " + kSessionRef);
  return session_ref;
}

constexpr char kPolicyType[] = R"(!emitc.opaque<"PyptoUrmaPolicy">)";
constexpr char kPolicyRef[] = R"(!emitc.opaque<"PyptoUrmaPolicy&">)";

static std::string MakeUrmaSessionViewCodegenPTO(const CallPtr&, codegen::CodegenBase& codegen_base) {
  auto& cg = AsPto(codegen_base);
  const auto result = cg.GetCurrentResultVar() ? cg.GetCurrentResultTarget() : cg.NewTemp();
  cg.Emit(result + R"( = "emitc.variable"() {value = #emitc.opaque<"{}">} : () -> )" + kPolicyType);
  cg.SetCurrentExprValue(result);
  return "";
}

static std::string EmitPolicyRef(codegen::PTOCodegen& cg, const std::string& policy) {
  const auto ref = cg.NewTemp();
  cg.Emit(ref + " = builtin.unrealized_conversion_cast " + policy + " : " + kPolicyType + " to " +
          kPolicyRef);
  return ref;
}

static std::string UrmaControlArgs(const CallPtr& op, codegen::PTOCodegen& cg) {
  const auto policy =
      cg.GetOrEmitConstant(static_cast<int64_t>(op->GetKwarg<int>("cqe_policy", 0)), DataType::UINT32);
  const auto mode_arg =
      cg.GetOrEmitConstant(static_cast<int64_t>(op->GetKwarg<int>("submit_mode", 0)), DataType::UINT32);
  const auto batch =
      cg.GetOrEmitConstant(op->HasKwarg("batch_size") ? static_cast<int64_t>(op->GetKwarg<int>("batch_size"))
                                                      : static_cast<int64_t>(UINT32_MAX),
                           DataType::UINT32);
  return policy + ", " + mode_arg + ", " + batch;
}

static std::string MakeSetSessionConfigCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& cg = AsPto(codegen_base);
  const bool view = ir::IsOp(cg.ResolveAsyncSession(op->args_[0]), "pld.system.session_view");
  const auto handle = cg.GetExprAsCode(op->args_[0]);
  const auto ref = view ? EmitPolicyRef(cg, handle) : EmitUrmaSessionRef(cg, handle);
  const auto signature = std::string("(") + (view ? kPolicyRef : kSessionRef) + ", ui32, ui32, ui32)";
  const std::string name = view ? "pypto_urma_set_view_config" : "pypto_urma_set_session_config";
  cg.RegisterUrmaAdapter(name, signature);
  cg.Emit("func.call @" + name + "(" + ref + ", " + UrmaControlArgs(op, cg) + ") : " + signature + " -> ()");
  return "";
}

static std::string MakeEventTransferCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& cg = AsPto(codegen_base);
  const auto builder = cg.ResolveAsyncSession(op->args_[3]);
  const bool view = ir::IsOp(builder, "pld.system.session_view");
  INTERNAL_CHECK_SPAN(view || ir::IsOp(builder, "pld.system.make_session"), op->span_)
      << "Internal error: Event transfer requires a uniquely defined make_session";
  if (builder->GetKwarg<int>("engine", 0) == static_cast<int>(ir::CommEngine::kRDMA)) {
    return MakeRdmaTransferCodegenPTO(op, cg);
  }
  const bool is_put = ir::IsAsyncTransferPut(op);
  const auto dst = ir::AsVarLike(op->args_[0]);
  const auto src = ir::AsVarLike(op->args_[2]);
  const auto* kind = is_put ? "Gather PUT" : "Scatter GET";
  const auto& op_name = op->op_->name_;
  const auto* urma = cg.GetBackend().GetExtension<AscendUrmaSpec>();
  CHECK_SPAN(urma, op->span_) << op_name << " requires the A5 backend";
  INTERNAL_CHECK_SPAN(dst && src, op->span_)
      << "Internal error: " << kind << " endpoints must be materialized tensor variables";
  const auto type = ir::AsTensorTypeLike(dst->GetType());
  const auto bits = type->dtype_.GetBit();
  CHECK_SPAN(bits >= 8 && bits % 8 == 0, op->span_) << op_name << " requires byte-sized elements";
  constexpr int64_t kMaxBytes = int64_t{256} << 20;
  int64_t fixed_bytes = static_cast<int64_t>(bits / 8);
  std::vector<ir::ExprPtr> dynamic_dims;
  for (const auto& dim : type->shape_) {
    if (auto extent = ir::As<ir::ConstInt>(dim)) {
      CHECK_SPAN(extent->value_ > 0 && extent->value_ <= kMaxBytes / fixed_bytes, op->span_)
          << "URMA " << kind << " requires 1 byte through 256 MiB per request";
      fixed_bytes *= extent->value_;
    } else {
      dynamic_dims.push_back(dim);
    }
  }
  std::string bytes = cg.GetOrEmitConstant(fixed_bytes, DataType::INT64);
  for (const auto& dim : dynamic_dims) {
    auto extent = cg.EmitCastToI64(dim, cg.GetExprAsCode(dim));
    auto product = cg.NewTemp();
    // Bound both factors before multiplication so an oversized dynamic request
    // still reaches the adapter as out of range, even for multi-dimensional shapes.
    auto limit = cg.GetOrEmitConstant(kMaxBytes + 1, DataType::INT64);
    auto factor = cg.NewTemp(), partial = cg.NewTemp();
    cg.Emit(factor + " = arith.minui " + extent + ", " + limit + " : i64");
    cg.Emit(partial + " = arith.minui " + bytes + ", " + limit + " : i64");
    cg.Emit(product + " = arith.muli " + partial + ", " + factor + " : i64");
    bytes = product;
  }

  const auto peer = cg.EmitCastToI64(op->args_[1], cg.GetExprAsCode(op->args_[1]));
  const auto element = cg.GetTypeString(type->dtype_);
  const std::string ptr = "!pto.ptr<" + element + ">";
  const auto suffix = element.rfind("!pto.", 0) == 0 ? element.substr(5) : element;
  const auto mode = op->GetAttr<std::string>(ir::kAttrAsyncTransferCompletionMode);
  INTERNAL_CHECK_SPAN(mode == ir::kCompletionModeWait || mode == ir::kCompletionModeDefer, op->span_)
      << "missing async transfer completion mode";
  const bool native = mode == ir::kCompletionModeWait;
  const auto* put_adapter = native ? "pypto_urma_native_put_" : "pypto_urma_gather_put_";
  const auto* get_adapter = native ? "pypto_urma_native_get_" : "pypto_urma_scatter_get_";
  const auto name = (is_put ? put_adapter : get_adapter) + suffix;
  const auto signature = std::string("(!pto.ptr<i64>, !pto.ptr<i64>, ") + kSessionRef + ", !pto.ptr<ui8>, " +
                         ptr + ", " + ptr + ", i64, i64)";

  const auto scratch = cg.FindFunctionParam(kUrmaScatterScratchParam);
  INTERNAL_CHECK_SPAN(scratch, op->span_) << kind << " requires materialized GM descriptor scratch";
  const auto buffer = ir::AsTensorTypeLike(scratch->GetType());
  const auto extent =
      buffer && buffer->shape_.size() == 1 ? ir::As<ir::ConstInt>(buffer->shape_[0]) : nullptr;
  INTERNAL_CHECK_SPAN(
      extent && buffer->dtype_ == DataType::UINT8 && extent->value_ >= urma->scatter_scratch_bytes, op->span_)
      << "URMA descriptor scratch must cover every physical sender";
  const auto session = cg.GetExprAsCode(view ? builder->args_[0] : op->args_[3]);
  const auto session_ref = EmitUrmaSessionRef(cg, session);
  if (view) {
    const auto policy = EmitPolicyRef(cg, cg.GetExprAsCode(op->args_[3]));
    const auto select_signature = std::string("(") + kSessionRef + ", " + kPolicyRef + ")";
    cg.RegisterUrmaAdapter("pypto_urma_select_policy", select_signature);
    cg.Emit("func.call @pypto_urma_select_policy(" + session_ref + ", " + policy + ") : " + select_signature +
            " -> ()");
  }
  // The remote window supplies the peer mapping in both directions.
  const auto comm_ctx = cg.GetCommCtxSSAFor(is_put ? dst.get() : src.get());
  INTERNAL_CHECK_SPAN(!comm_ctx.empty(), op->span_)
      << kind << " has no CommContext bound to its window endpoint";
  const auto args = cg.GetDeferredCompletionRawArgsSSA() + ", " + comm_ctx + ", " + session_ref + ", " +
                    cg.GetTensorBasePtr(scratch) + ", " + cg.GetTensorBasePtr(dst) + ", " +
                    cg.GetTensorBasePtr(src) + ", " + bytes + ", " + peer;
  if (!native) {
    cg.RegisterUrmaAdapter(name, signature);
    cg.Emit("func.call @" + name + "(" + args + ") : " + signature + " -> ()");
    return "";
  }

  const std::string native_signature = signature + " -> " + kUrmaEvent;
  cg.RegisterUrmaAdapter(name, native_signature);
  EmitUrmaCallResult(cg, "func.call @" + name + "(" + args + ") : " + native_signature, kUrmaEvent,
                     R"(#emitc.opaque<"{}">)");
  return "";
}

static std::string MakeWaitEventCodegenPTO(const CallPtr& op, codegen::CodegenBase& codegen_base) {
  auto& cg = AsPto(codegen_base);
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_)
      << "Native wait_event requires an event and its submitting session after lowering";
  const auto event = cg.GetExprAsCode(op->args_[0]);
  const auto builder = cg.ResolveAsyncSession(op->args_[1]);
  const auto session =
      cg.GetExprAsCode(ir::IsOp(builder, "pld.system.session_view") ? builder->args_[0] : op->args_[1]);
  const auto session_ref = EmitUrmaSessionRef(cg, session);
  const auto raw_args = cg.GetDeferredCompletionRawArgsSSA();
  INTERNAL_CHECK_SPAN(!raw_args.empty(), op->span_) << "Native URMA wait requires raw dispatch arguments";
  const auto signature = std::string("(!pto.ptr<i64>, ") + kUrmaEvent + ", " + kSessionRef + ") -> i1";
  cg.RegisterUrmaAdapter("pypto_urma_wait_event", signature);
  const auto call =
      "func.call @pypto_urma_wait_event(" + raw_args + ", " + event + ", " + session_ref + ") : " + signature;
  cg.SetCurrentExprValue(EmitUrmaCallResult(cg, call, "i1", "false"));
  return "";
}

// Emit ``%rk_pair = pto.load %ctx[%slot] : !pto.ptr<i64> -> i64`` for
// the (rankId, rankNum) u64 slot. Shared by ``pld.system.rank`` (low 32 bits)
// and ``pld.system.nranks`` (high 32 bits) — see comm_layout.h for the static
// asserts that anchor rankNum at rankId + 4 in the same i64 slot.
static std::string EmitLoadRankPair(codegen::PTOCodegen& cg, const std::string& ctx_ssa) {
  namespace cl = codegen::distributed::comm_layout;
  constexpr int64_t kRankSlotIdx = static_cast<int64_t>(cl::kRankIdOffset / cl::kWindowSlotStride);
  std::string slot_c = cg.GetOrEmitConstant(kRankSlotIdx, DataType::INDEX);
  std::string rk_pair = cg.NewTemp();
  cg.Emit(rk_pair + " = pto.load " + ctx_ssa + "[" + slot_c + "] : !pto.ptr<i64>, index -> i64");
  return rk_pair;
}

void RegisterDistributedOps(Backend& backend, AscendPtoTarget,
                            const std::unordered_set<std::string>& exclude_ops) {
  // Register ops with custom codegen logic
  auto reg = [&](const char* op_name, BackendCodegenFunc fn) {
    if (!ShouldRegister(exclude_ops, op_name)) return;
    backend.RegisterOp(op_name).f_codegen(std::move(fn));
  };

  // Distributed N6 ops — cross-rank tile load + per-rank signal notify/wait +
  // synchronous bulk get/put. See MakeRemoteLoadCodegenPTO /
  // MakeNotifyCodegenPTO / MakeWaitCodegenPTO / MakeGetCodegenPTO /
  // MakePutCodegenPTO for the emitted MLIR shape. Cross-rank ops inline the
  // CommContext scalar reads and peer-vs-local element-offset arithmetic
  // before ``pto.addptr`` + ``pto.make_tensor_view``. Keeping the full chain
  // in the caller satisfies PTOAS memory-consistency and addptr-consumer
  // checks. Byte-offset literals are pinned to ``comm_layout::k*`` constants
  // (PyPTO compile-time static_asserts catch any CommContext ABI drift).
  if (ShouldRegister(exclude_ops, "pld.tile.remote_load")) {
    backend.RegisterOp("pld.tile.remote_load")
        .set_layout_contract(VecSlots(0, Any{"The peer tensor layout determines the loaded tile descriptor"}))
        .f_check_support([&backend](const CallPtr& call) -> OpSupportResult {
          const auto policy = static_cast<ir::CachePolicy>(call->GetKwarg<int>("cache", 0));
          // A2/A3 implements local BYPASS with a no-cache alias offset. The peer
          // window path has no such offset and requires native L2 hints instead.
          if (policy != ir::CachePolicy::kDefault &&
              !backend.RequireExtension<AscendTargetSpec>().supports_extended_cache_policy) {
            return {OpSupportStatus::Unsupported,
                    "pld.tile.remote_load with a non-default cache policy is only supported on A5. "
                    "A2/A3 supports only DEFAULT for peer loads. Omit the cache argument."};
          }
          return CheckAscendCachePolicySupport(backend, policy, false);
        })
        .f_codegen(MakeRemoteLoadCodegenPTO);
  }
  if (ShouldRegister(exclude_ops, "pld.tile.remote_store")) {
    backend.RegisterOp("pld.tile.remote_store")
        .set_layout_contract(
            VecSlots(1, Any{"The peer tensor view controls the destination transfer layout"}))
        .f_check_support(
            [&backend](const CallPtr& call) { return CheckAscendAtomicSupport(backend, call, 1); })
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakeRemoteStoreCodegenPTO(op, codegen);
        });
  }
  reg("pld.system.notify",
      [](const ir::CallPtr& op, codegen::CodegenBase& codegen) { return MakeNotifyCodegenPTO(op, codegen); });
  reg("pld.system.wait",
      [](const ir::CallPtr& op, codegen::CodegenBase& codegen) { return MakeWaitCodegenPTO(op, codegen); });
  reg("pld.system.defer_wait", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeDeferWaitCodegenPTO(op, codegen);
  });

  // Distributed N7 ops — CommContext accessor lowering.
  //
  // ``pld.system.get_comm_ctx(dist_t) -> CommCtxType``: pure SSA alias. No
  // MLIR is emitted; the ctx-ptr arg slot that PTOCodegen's
  // ``GenerateFunction`` appended for ``dist_t`` is obtained through
  // ``GetCommCtxSSAFor`` and published as the current expression value.
  // The surrounding ``VisitStmt_(AssignStmt)`` binds it to the LHS Var.
  // Downstream ``pld.system.rank(ctx)`` / ``pld.system.nranks(ctx)`` codegen
  // resolves ``ctx`` via the standard ``GetExprAsCode(call->args_[0])`` path.
  reg("pld.system.get_comm_ctx",
      [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) -> std::string {
        auto& cg = AsPto(codegen_base);
        INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_)
            << "pld.system.get_comm_ctx expects exactly 1 argument, got " << op->args_.size();
        auto var = ir::AsVarLike(op->args_[0]);
        CHECK(var) << "pld.system.get_comm_ctx expects a Var (DistributedTensor param), got "
                   << op->args_[0]->TypeName();
        std::string ctx_ssa = cg.GetCommCtxSSAFor(var.get());
        CHECK(!ctx_ssa.empty())
            << "No CommContext ptr arg threaded for DistributedTensor '" << var->name_hint_
            << "' — ensure the func.func ctx segment was emitted (PTOCodegen::GenerateFunction)";
        if (auto lhs = cg.GetCurrentResultVar()) {
          cg.RegisterVarToMlir(lhs, ctx_ssa);
        }
        cg.SetCurrentExprValue(ctx_ssa);
        return "";
      });

  // ``pld.system.rank(ctx)``: IR ``ScalarType(INT32)``; MLIR type is ``i32``.
  // ``i32`` (PTOAS rejects ``arith.trunci`` to ``ui32``). Low 32 bits of the
  // (rankId, rankNum) u64 slot via ``pto.load`` + ``arith.trunci``.
  reg("pld.system.rank", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) -> std::string {
    auto& cg = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_)
        << "pld.system.rank expects exactly 1 argument, got " << op->args_.size();
    std::string ctx_ssa = cg.GetExprAsCode(op->args_[0]);
    std::string rk_pair = EmitLoadRankPair(cg, ctx_ssa);
    std::string rk = cg.GetCurrentResultTarget();
    cg.Emit(rk + " = arith.trunci " + rk_pair + " : i64 to i32");
    cg.SetCurrentExprValue(rk);
    return "";
  });

  // ``pld.system.nranks(ctx)``: same INT32 IR / i32 MLIR convention.
  // High 32 bits of the same slot —
  // ``kRankNumOffset == kRankIdOffset + 4`` lets us shift the already-loaded
  // i64 right by 32 instead of issuing a second pto.load.
  reg("pld.system.nranks", [](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) -> std::string {
    auto& cg = AsPto(codegen_base);
    INTERNAL_CHECK_SPAN(op->args_.size() == 1, op->span_)
        << "pld.system.nranks expects exactly 1 argument, got " << op->args_.size();
    namespace cl = codegen::distributed::comm_layout;
    static_assert(cl::kRankNumOffset == cl::kRankIdOffset + 4,
                  "pld.system.nranks codegen assumes rankNum sits in the high 32 bits of rankId's i64 slot");
    std::string ctx_ssa = cg.GetExprAsCode(op->args_[0]);
    std::string rk_pair = EmitLoadRankPair(cg, ctx_ssa);
    std::string c32 = cg.GetOrEmitConstant(static_cast<int64_t>(32), DataType::INT64);
    std::string rn_i64 = cg.NewTemp();
    cg.Emit(rn_i64 + " = arith.shrui " + rk_pair + ", " + c32 + " : i64");
    std::string rn = cg.GetCurrentResultTarget();
    cg.Emit(rn + " = arith.trunci " + rn_i64 + " : i64 to i32");
    cg.SetCurrentExprValue(rn);
    return "";
  });
  const auto reg_stage = RegisterWithContract(
      backend, exclude_ops, VecSlots(5, Any{"The transfer uses Vec storage only as a byte staging buffer"}));
  reg_stage("pld.tile.get", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeGetCodegenPTO(op, codegen);
  });
  if (ShouldRegister(exclude_ops, "pld.tile.put")) {
    backend.RegisterOp("pld.tile.put")
        .set_layout_contract(VecSlots(5, Any{"TPUT uses Vec storage only as a staging buffer"}))
        .f_check_support(
            [&backend](const CallPtr& call) { return CheckAscendAtomicSupport(backend, call, 0); })
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
          return MakePutCodegenPTO(op, codegen);
        });
  }
  if (ShouldRegister(exclude_ops, "pld.system.make_session")) {
    backend.RegisterOp("pld.system.make_session")
        .set_layout_contract(LayoutContract{{{VecIn(1), Any{"RDMA validates its flat byte buffer"}}}})
        .f_check_support([&backend](const CallPtr& call) -> OpSupportResult {
          const bool rdma = backend.HasCapability(ascend_capabilities::kRdmaAsync);
          const bool urma = backend.GetExtension<AscendUrmaSpec>() != nullptr;
          // A name-only query asks whether any session engine is implemented.
          // Actual calls must be checked before the registered emitter can
          // bypass frontend fallback rules and reach late codegen diagnostics.
          if (!call) {
            return {rdma || urma ? OpSupportStatus::Supported : OpSupportStatus::Unsupported, ""};
          }
          const auto engine = static_cast<ir::CommEngine>(
              call->GetKwarg<int>("engine", static_cast<int>(ir::CommEngine::kURMA)));
          if ((engine == ir::CommEngine::kRDMA && rdma) || (engine == ir::CommEngine::kURMA && urma)) {
            return {OpSupportStatus::Supported, ""};
          }
          return {OpSupportStatus::Unsupported,
                  engine == ir::CommEngine::kRDMA
                      ? "pld.system.make_session engine RDMA requires the A3 backend"
                      : "pld.system.make_session engine URMA requires the A5 backend"};
        })
        .f_codegen(MakeUrmaSessionCodegenPTO);
  }
  reg("pld.system.session_view", MakeUrmaSessionViewCodegenPTO);
  reg("pld.system.set_session_config", MakeSetSessionConfigCodegenPTO);
  reg_stage("pld.tile.put_async", MakeEventTransferCodegenPTO);
  reg_stage("pld.tile.get_async", MakeEventTransferCodegenPTO);
  reg("pld.system.wait_event", MakeWaitEventCodegenPTO);
  // Deferred transfers register their completion when submitted.
  reg("pld.system.defer_wait_event", [](const ir::CallPtr&, codegen::CodegenBase&) { return std::string{}; });
  // V1 asynchronous URMA transfer, emitted straight from the tensor-level op
  // (no tile staging, no lower-to-tile step).
  reg("pld.tensor.put_async", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeAsyncTransferCodegenPTO(op, codegen, /*is_put=*/true);
  });
  reg("pld.tensor.get_async", [](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
    return MakeAsyncTransferCodegenPTO(op, codegen, /*is_put=*/false);
  });
}
}  // namespace backend
}  // namespace pypto
