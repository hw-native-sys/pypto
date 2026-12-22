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

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/codegen/codegen_base.h"
#include "pypto/codegen/distributed/distributed_codegen.h"
#include "pypto/codegen/distributed/distributed_op_registry.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/utils/collective_operand_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/utils/collective_launch.h"

namespace pypto {
namespace codegen {

using ir::As;
using ir::CallPtr;
using ir::ConstInt;
using ir::ExprPtr;
using ir::MakeTuple;

namespace {

std::string ReduceScatterOpSuffix(int reduce_op) {
  CHECK(reduce_op == static_cast<int>(ir::ReduceOp::kSum))
      << "builtin.tensor.reduce_scatter variant mangling currently supports only ReduceOp.Sum, got "
      << reduce_op;
  return "sum";
}

std::string ReduceScatterOpCpp(int reduce_op) {
  CHECK(reduce_op == static_cast<int>(ir::ReduceOp::kSum))
      << "builtin.tensor.reduce_scatter currently supports only ReduceOp.Sum, got " << reduce_op;
  return "ReduceOp::kSum";
}

std::string Fp32VariantSuffix(const DataType& dtype) {
  CHECK(dtype == DataType::FP32)
      << "builtin tensor collective variant mangling currently supports only FP32, got " << dtype.ToString();
  return "fp32";
}

std::string Fp32TypeCpp(const DataType& dtype) {
  CHECK(dtype == DataType::FP32)
      << "builtin tensor collective template instantiation currently supports only FP32, got "
      << dtype.ToString();
  return "float";
}

std::string ArgDirectionToTensorArgType(ir::ArgDirection dir) {
  switch (dir) {
    case ir::ArgDirection::Input:
      return "TensorArgType.INPUT";
    case ir::ArgDirection::InOut:
      return "TensorArgType.INOUT";
    case ir::ArgDirection::Output:
      return "TensorArgType.OUTPUT";
    case ir::ArgDirection::OutputExisting:
      return "TensorArgType.OUTPUT_EXISTING";
    default:
      throw pypto::ValueError("unsupported ArgDirection for builtin tensor collective dispatch");
  }
}

/// Emit the per-device chip dispatch for a builtin tensor collective.
///
/// The scalar tail is, in order: the comm-domain rank count (unless
/// ``emit_rank_count`` is false), one CommContext pointer per remote operand, and — only
/// for the builtins that launch an SPMD grid — ``core_num``.
///
/// ``emit_rank_count=false`` drops the leading rank-count scalar for a builtin
/// whose kernel reads ``CommContext::rankNum`` instead. The two are the same
/// number by construction (``comm_derive_context`` builds a per-domain context
/// whose ``rankNum`` is that domain's rank count, and ``domain_size`` is
/// ``len(workers)``), so the scalar is pure redundancy for such a kernel — and
/// carrying it would force that kernel's source to differ between this rail and
/// the managed CHIP rail, whose argument layout has no scalar tail before the
/// CommCtx params.
void EmitBuiltinWindowCollectiveDispatch(DistributedCodegen& codegen, const CallPtr& call,
                                         const std::string& variant,
                                         std::optional<int> core_num = std::nullopt,
                                         bool emit_rank_count = true) {
  INTERNAL_CHECK(call && call->op_)
      << "Internal error: builtin tensor collective dispatch needs a valid Call";

  const std::string rank_expr = codegen.ResolveRankExpr(call);
  INTERNAL_CHECK_SPAN(!rank_expr.empty(), call->span_)
      << "Internal error: builtin tensor collective dispatch must carry device= attr";

  const auto arg_directions = call->GetArgDirections();
  INTERNAL_CHECK_SPAN(arg_directions.size() == call->args_.size(), call->span_)
      << "Internal error: builtin tensor collective dispatch arg_directions length mismatch";

  const auto roles = ir::GetCollectiveOperandRoles(call->op_);
  INTERNAL_CHECK_SPAN(roles.has_value(), call->span_) << "Missing builtin collective operand roles";
  std::vector<std::string> context_handles;
  std::vector<std::string> context_exprs;
  for (size_t index : roles->context_args) {
    auto type = ir::As<ir::DistributedTensorType>(call->args_[index]->GetType());
    INTERNAL_CHECK_SPAN(type, call->span_) << "Builtin collective remote operand must be distributed";
    CHECK_SPAN(type->window_buffer_.has_value(), call->span_)
        << "HOST builtin collectives do not support external windows";
    const auto& buffer = type->window_buffer_.value();
    const auto handle = codegen.GetCommDomainHandleVar(buffer);
    context_handles.push_back(handle);
    // Host mappings need the accessor to keep the context alive through dispatch.
    context_exprs.push_back(buffer->memory_source_ == "host" ? handle + ".device_context(" + rank_expr + ")"
                                                             : handle + "[" + rank_expr + "].device_ctx");
  }
  const auto& handle_var = context_handles.front();
  std::vector<std::string> ordering_handles;
  std::set<std::string> seen_handles;

  const std::string ta_var = codegen.NextTaskArgsVar();

  codegen.Emit(ta_var + " = TaskArgs()");
  // Scalar-typed args (e.g. all_to_all_v's core_num, a genuine argument since
  // dynamic core_num support was added) can't be emitted inline here — TaskArgs
  // requires every tensor added before any scalar, and the ordering-token
  // tensor below still has to follow every window/tile arg. Collect their code
  // in arg order and emit them after that token AND after the fixed
  // domain-size/context scalars, but ahead of the out-of-band core_num
  // attribute scalar below. Entry templates read these slots positionally.
  std::vector<std::string> deferred_scalar_args;
  for (size_t i = 0; i < call->args_.size(); ++i) {
    const std::string tag = ArgDirectionToTensorArgType(arg_directions[i]);
    if (auto dist_type = ir::As<ir::DistributedTensorType>(call->args_[i]->GetType())) {
      CHECK_SPAN(dist_type->window_buffer_.has_value(), call->span_)
          << "HOST builtin collectives do not support external windows";
      const auto& window_buffer = dist_type->window_buffer_.value();
      const std::string arg_handle = codegen.GetCommDomainHandleVar(window_buffer);
      if (seen_handles.insert(arg_handle).second) ordering_handles.push_back(arg_handle);
      const std::string name = codegen.SanitizeName(window_buffer->name_hint_);
      const std::string shape = codegen.FormatShapeTuple(dist_type->shape_);
      const std::string dtype_enum =
          "DataType." + DistributedCodegen::DataTypeToSimplerEnum(dist_type->dtype_);
      codegen.Emit(ta_var + ".add_tensor(" + arg_handle + "[" + rank_expr + "].buffers[\"" + name +
                   "\"].tensor(shapes=" + shape + ", dtype=" + dtype_enum + "), " + tag + ")");
      continue;
    }
    if (ir::As<ir::TileType>(call->args_[i]->GetType())) {
      const std::string arg_name = codegen.GetExprAsCode(call->args_[i]);
      INTERNAL_CHECK_SPAN(!arg_name.empty(), call->span_)
          << "Internal error: builtin tensor collective tile arg must resolve to a Python name";
      codegen.Emit(ta_var + ".add_tensor(tensors[\"" + arg_name + "\"], " + tag + ")");
      continue;
    }
    if (ir::As<ir::ScalarType>(call->args_[i]->GetType())) {
      deferred_scalar_args.push_back(codegen.GetExprAsCode(call->args_[i]));
      continue;
    }
    INTERNAL_CHECK_SPAN(false, call->span_)
        << "Internal error: unsupported builtin tensor collective arg type at index " << i;
  }

  // Order this task against every domain it touches, including local-only
  // operands. Tokens stay after the real tensors and are not forwarded to AIV.
  for (const auto& handle : ordering_handles) {
    codegen.Emit(ta_var + ".add_tensor(tensors[\"" + handle + "_ord\"][" + rank_expr +
                 "], TensorArgType.INOUT)");
  }
  if (emit_rank_count) {
    codegen.Emit(ta_var + ".add_scalar(" + handle_var + "[" + rank_expr + "].domain_size)");
  }
  // Contexts follow remote-operand order, even when several share a domain.
  // Entry templates and the managed CHIP kernel signatures use this same ABI.
  for (const auto& context : context_exprs) codegen.Emit(ta_var + ".add_scalar(" + context + ")");
  // A genuine dynamic scalar argument (e.g. all_to_all_v's core_num) — a
  // reference to its actual runtime value, unlike the `core_num` out-of-band
  // *attr* parameter just below, which is always baked as a literal.
  for (const auto& arg_code : deferred_scalar_args) {
    codegen.Emit(ta_var + ".add_scalar(" + arg_code + ")");
  }
  if (core_num.has_value()) {
    codegen.Emit(ta_var + ".add_scalar(" + std::to_string(*core_num) + ")");
  }
  codegen.Emit("_keep.append(" + ta_var + ")");
  codegen.Emit(codegen.ChipSubmitExpr(variant, ta_var, rank_expr));
}

/// Match the iteration space of each HOST template. Striped kernels divide
/// tiles among blocks over the whole tensor or one output row.
enum class HostTileLayout { kTensor, kScatterRow };

[[nodiscard]] int64_t SelectHostTileElements(const CallPtr& call, HostTileLayout layout, int blocks,
                                             const backend::HostCollectiveTiling& tuning) {
  constexpr int64_t kDefault = ir::kDefaultCollectiveTileElements;
  const int64_t tile_bytes = tuning.striped_tile_bytes;
  if (tile_bytes == 0) return kDefault;

  const auto target = As<ir::DistributedTensorType>(call->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(target, call->span_) << "HOST collective target must be distributed";
  if (target->dtype_ != DataType::FP32 ||
      (ir::IsOp(call, "builtin.tensor.allreduce") &&
       call->GetAttr<int>("op") != static_cast<int>(ir::ReduceOp::kSum))) {
    return kDefault;
  }

  // The two-buffer templates place their second tile at 0x10000. Keep
  // both buffers within their 64 KiB slots, even for a future target.
  constexpr int64_t kElementBytes = sizeof(float);
  constexpr int64_t kTileSlotBytes = 0x10000;
  INTERNAL_CHECK_SPAN(tile_bytes <= kTileSlotBytes && tile_bytes % kElementBytes == 0, call->span_)
      << "Invalid HOST collective tile size in bytes: " << tile_bytes;

  // A dynamic outer rank count does not affect a static row. Never use
  // window capacity here: multiple differently sized views can share it.
  int64_t payload_bytes = kElementBytes;
  const size_t first_dim = layout == HostTileLayout::kTensor ? 0 : 1;
  for (size_t i = first_dim; i < target->shape_.size(); ++i) {
    auto dim = As<ConstInt>(target->shape_[i]);
    if (!dim || dim->value_ <= 0 || __builtin_mul_overflow(payload_bytes, dim->value_, &payload_bytes)) {
      return kDefault;
    }
  }
  if (payload_bytes < tuning.min_payload_bytes || payload_bytes / tile_bytes < blocks) {
    return kDefault;
  }
  return tile_bytes / kElementBytes;
}

/// Specialize before deduplication so a small and a large call in the same
/// program can never share the wrong binary. Only the width enters the key.
void EmitTiledHostCollective(DistributedCodegen& codegen, const CallPtr& call, std::string variant,
                             HostTileLayout layout, std::map<std::string, std::string> vars, int core_num) {
  const auto& target = backend::GetBackend()->RequireExtension<backend::AscendTargetSpec>();
  const int64_t elements = SelectHostTileElements(call, layout, core_num, target.memory.host_collectives);
  if (elements != ir::kDefaultCollectiveTileElements) {
    variant += "__tile" + std::to_string(elements);
  }
  if (codegen.MarkBuiltinEmitted(variant)) {
    vars.emplace("tile_elements", std::to_string(elements));
    vars.emplace("launch_core_count_method", target.toolchain.launch_spec_core_count_method);
    codegen.RecordBuiltinNextLevel(call, variant, std::move(vars));
  }
  EmitBuiltinWindowCollectiveDispatch(codegen, call, variant, core_num);
}

}  // namespace

REGISTER_DISTRIBUTED_OP(pld_system_register_ccu, "pld.system.register_ccu") {
  auto& dist_codegen = dynamic_cast<DistributedCodegen&>(codegen);
  const auto callable = op->GetKwarg<std::string>("chip_callee");
  const auto [domain_handle, ccu_id] = dist_codegen.ResolveCcuRegistration(op, callable);
  const auto device = dist_codegen.ResolveRankExpr(op);
  INTERNAL_CHECK_SPAN(!device.empty(), op->span_) << "CCU registration requires an explicit device";
  return domain_handle + ".get_or_register_ccu(callables[\"" + callable +
         "\"], ccu_id=" + std::to_string(ccu_id) + ", worker=" + device + ")";
}

// ============================================================================
// pld.tensor.alloc_window_buffer — host-side marker, no runtime emission.
//
// The alloc op is consumed at compile time by ``MaterializeCommDomainScopes``; the
// resulting ``WindowBuffer`` metadata is emitted as part of the domain's
// ``buffers=[CommBufferSpec(...), ...]``
// spec list before the first dispatch. The host_orch.py module never needs
// to reach for the IR-level alloc op again — chip dispatch reads the device
// wire view from ``__comm_d0[r].buffers["<name>"].tensor(...)`` instead. Returning
// empty signals the surrounding ``AssignStmt`` visitor to drop the line.
// ============================================================================
REGISTER_DISTRIBUTED_OP(pld_tensor_alloc_window_buffer, "pld.tensor.alloc_window_buffer") {
  (void)op;
  (void)codegen;
  return "";
}

// ============================================================================
// pld.tensor.window — check dynamic capacity at the view declaration.
//
// The view is IR metadata; per-rank wire Tensors are still built at dispatch.
// Returning an empty expression suppresses the wrapping Python assignment.
// ============================================================================
REGISTER_DISTRIBUTED_OP(pld_tensor_window, "pld.tensor.window") {
  auto& dist_codegen = dynamic_cast<DistributedCodegen&>(codegen);
  dist_codegen.EmitWindowCapacityCheck(op);
  return "";
}

// ============================================================================
// builtin.tensor.allreduce: compiler-generated host collective chip dispatch.
// ============================================================================

/// Emit the chip dispatch shared by the mesh and ring host AllReduce builtins.
///
/// Both algorithms take a static block count in the last HOST scalar slot.
std::string EmitAllReduceLikeDispatch(DistributedCodegen& dist_codegen, const CallPtr& op, bool mesh) {
  const int reduce_op = op->GetAttr<int>("op");
  const auto dtype = op->GetAttr<DataType>("dtype");
  const auto reduce_variant = ir::GetAllReduceOpVariant(reduce_op);
  const std::string variant = op->op_->name_ + "__" + reduce_variant.suffix + "__" + dtype.ToString();

  const int core_num = op->GetAttr<int>("core_num");
  INTERNAL_CHECK_SPAN(core_num > 0, op->span_) << "Internal error: invalid HOST allreduce block count";

  std::map<std::string, std::string> vars{{"op_cpp", reduce_variant.cpp},
                                          {"dtype_cpp", dtype.ToCTypeString()}};
  if (mesh) {
    vars.emplace("reduce_inst", reduce_variant.instruction);
    EmitTiledHostCollective(dist_codegen, op, variant, HostTileLayout::kTensor, std::move(vars), core_num);
  } else {
    // The ring partitions shards and has its own fixed staging geometry.
    if (dist_codegen.MarkBuiltinEmitted(variant)) {
      vars.emplace("launch_core_count_method", backend::GetBackend()
                                                   ->RequireExtension<backend::AscendTargetSpec>()
                                                   .toolchain.launch_spec_core_count_method);
      dist_codegen.RecordBuiltinNextLevel(op, variant, std::move(vars));
    }
    EmitBuiltinWindowCollectiveDispatch(dist_codegen, op, variant, core_num);
  }
  return "";
}

REGISTER_DISTRIBUTED_OP(builtin_tensor_allreduce, "builtin.tensor.allreduce") {
  auto* dist_codegen = dynamic_cast<DistributedCodegen*>(&codegen);
  INTERNAL_CHECK(dist_codegen) << "builtin.tensor.allreduce codegen requires DistributedCodegen";
  return EmitAllReduceLikeDispatch(*dist_codegen, op, /*mesh=*/true);
}

// ============================================================================
// builtin.tensor.allreduce_ring: host ring allreduce chip dispatch.
// ============================================================================
REGISTER_DISTRIBUTED_OP(builtin_tensor_allreduce_ring, "builtin.tensor.allreduce_ring") {
  auto* dist_codegen = dynamic_cast<DistributedCodegen*>(&codegen);
  INTERNAL_CHECK(dist_codegen) << "builtin.tensor.allreduce_ring codegen requires DistributedCodegen";
  return EmitAllReduceLikeDispatch(*dist_codegen, op, /*mesh=*/false);
}

// ============================================================================
// builtin.tensor.barrier: compiler-generated host collective chip dispatch.
// ============================================================================
REGISTER_DISTRIBUTED_OP(builtin_tensor_barrier, "builtin.tensor.barrier") {
  auto* dist_codegen = dynamic_cast<DistributedCodegen*>(&codegen);
  INTERNAL_CHECK(dist_codegen) << "builtin.tensor.barrier codegen requires DistributedCodegen";
  const std::string variant = op->op_->name_ + "__" + Fp32VariantSuffix(DataType::FP32);

  if (dist_codegen->MarkBuiltinEmitted(variant)) {
    dist_codegen->RecordBuiltinNextLevel(op, variant, {{"dtype_cpp", Fp32TypeCpp(DataType::FP32)}});
  }
  EmitBuiltinWindowCollectiveDispatch(*dist_codegen, op, variant);
  return "";
}

// ============================================================================
// builtin.tensor.broadcast: compiler-generated host collective chip dispatch.
// ============================================================================
REGISTER_DISTRIBUTED_OP(builtin_tensor_broadcast, "builtin.tensor.broadcast") {
  auto* dist_codegen = dynamic_cast<DistributedCodegen*>(&codegen);
  INTERNAL_CHECK(dist_codegen) << "builtin.tensor.broadcast codegen requires DistributedCodegen";
  const int root = op->GetAttr<int>("root");
  const auto dtype = op->GetAttr<DataType>("dtype");
  const std::string variant =
      op->op_->name_ + "__root" + std::to_string(root) + "__" + Fp32VariantSuffix(dtype);

  // core_num itself is validated by LowerHostTensorCollectives (including the
  // backend capacity bound), so codegen only forwards it — same multicore
  // treatment as builtin.tensor.allreduce (RFC #2521 plan 85/B6b).
  const int core_num = op->GetAttr<int>("core_num");
  INTERNAL_CHECK_SPAN(core_num > 0, op->span_)
      << "Internal error: builtin.tensor.broadcast core_num must be positive, got " << core_num
      << "; LowerHostTensorCollectives should have rejected it";

  EmitTiledHostCollective(*dist_codegen, op, variant, HostTileLayout::kTensor,
                          {{"root_cpp", std::to_string(root)}, {"dtype_cpp", Fp32TypeCpp(dtype)}}, core_num);
  return "";
}

// ============================================================================
// builtin.tensor.reduce_scatter: compiler-generated host collective chip dispatch.
// ============================================================================
REGISTER_DISTRIBUTED_OP(builtin_tensor_reduce_scatter, "builtin.tensor.reduce_scatter") {
  auto* dist_codegen = dynamic_cast<DistributedCodegen*>(&codegen);
  INTERNAL_CHECK(dist_codegen) << "builtin.tensor.reduce_scatter codegen requires DistributedCodegen";
  const int reduce_op = op->GetAttr<int>("op");
  const auto dtype = op->GetAttr<DataType>("dtype");
  const std::string variant =
      op->op_->name_ + "__" + ReduceScatterOpSuffix(reduce_op) + "__" + Fp32VariantSuffix(dtype);

  // core_num itself is validated by LowerHostTensorCollectives (including the
  // backend capacity bound), so codegen only forwards it — same multicore
  // treatment as builtin.tensor.allreduce (RFC #2521 plan 85/B6b).
  const int core_num = op->GetAttr<int>("core_num");
  INTERNAL_CHECK_SPAN(core_num > 0, op->span_)
      << "Internal error: builtin.tensor.reduce_scatter core_num must be positive, got " << core_num
      << "; LowerHostTensorCollectives should have rejected it";

  EmitTiledHostCollective(*dist_codegen, op, variant, HostTileLayout::kScatterRow,
                          {{"op_cpp", ReduceScatterOpCpp(reduce_op)}, {"dtype_cpp", Fp32TypeCpp(dtype)}},
                          core_num);
  return "";
}

// ============================================================================
// builtin.tensor.allgather: compiler-generated chip dispatch for pld.tensor.allgather.
// ============================================================================
REGISTER_DISTRIBUTED_OP(builtin_tensor_allgather, "builtin.tensor.allgather") {
  auto* dist_codegen = dynamic_cast<DistributedCodegen*>(&codegen);
  INTERNAL_CHECK(dist_codegen) << "builtin.tensor.allgather codegen requires DistributedCodegen";
  const auto dtype = op->GetAttr<DataType>("dtype");
  const std::string variant = op->op_->name_ + "__" + Fp32VariantSuffix(dtype);

  if (dist_codegen->MarkBuiltinEmitted(variant)) {
    dist_codegen->RecordBuiltinNextLevel(op, variant, {{"dtype_cpp", Fp32TypeCpp(dtype)}});
  }
  EmitBuiltinWindowCollectiveDispatch(*dist_codegen, op, variant);
  return "";
}

// ============================================================================
// builtin.tensor.all_to_all: compiler-generated chip dispatch for pld.tensor.all_to_all.
// ============================================================================
REGISTER_DISTRIBUTED_OP(builtin_tensor_all_to_all, "builtin.tensor.all_to_all") {
  auto* dist_codegen = dynamic_cast<DistributedCodegen*>(&codegen);
  INTERNAL_CHECK(dist_codegen) << "builtin.tensor.all_to_all codegen requires DistributedCodegen";
  const auto dtype = op->GetAttr<DataType>("dtype");
  const std::string variant = op->op_->name_ + "__" + Fp32VariantSuffix(dtype);

  if (dist_codegen->MarkBuiltinEmitted(variant)) {
    dist_codegen->RecordBuiltinNextLevel(op, variant, {{"dtype_cpp", Fp32TypeCpp(dtype)}});
  }
  // Both CHIP and HOST kernels read the domain size from the target context.
  EmitBuiltinWindowCollectiveDispatch(*dist_codegen, op, variant, std::nullopt, /*emit_rank_count=*/false);
  return "";
}

// ============================================================================
// builtin.tensor.all_to_all_v: compiler-generated chip dispatch for pld.tensor.all_to_all_v.
// ============================================================================
REGISTER_DISTRIBUTED_OP(builtin_tensor_all_to_all_v, "builtin.tensor.all_to_all_v") {
  auto* dist_codegen = dynamic_cast<DistributedCodegen*>(&codegen);
  INTERNAL_CHECK(dist_codegen) << "builtin.tensor.all_to_all_v codegen requires DistributedCodegen";
  const auto dtype = op->GetAttr<DataType>("dtype");
  const std::string variant = op->op_->name_ + "__" + dtype.ToString();

  if (dist_codegen->MarkBuiltinEmitted(variant)) {
    dist_codegen->RecordBuiltinNextLevel(
        op, variant,
        {{"dtype_cpp", dtype.ToCTypeString()},
         {"launch_core_count_method", backend::GetBackend()
                                          ->RequireExtension<backend::AscendTargetSpec>()
                                          .toolchain.launch_spec_core_count_method}});
  }
  // Rank-count scalar re-added (RFC #2521 K2): entry.cpp.in needs the
  // participating rank count P to compute the admitted block count
  // B = CalAllToAllVBlocks(P, L) before choosing the launch width. It reaches
  // only entry.cpp.in's own dispatch args, never the synthesized kernel's own
  // `CoreTaskArgs` — that kernel still derives nranks from CommContext::rankNum
  // for its own purposes, so its argument layout remains identical to the
  // managed CHIP rail's, which renders the same kernel template.
  EmitBuiltinWindowCollectiveDispatch(*dist_codegen, op, variant, /*core_num=*/std::nullopt,
                                      /*emit_rank_count=*/true);
  return "";
}

// ============================================================================
// tensor.slice — emit Python tensor indexing into ``tensors[...]``.
//
// IR form:
//   t = tensor.slice(input, shape, offset, valid_shape, drop_dims)
//
// where shape / offset / valid_shape / drop_dims are MakeTuples. valid_shape
// is purely IR metadata and is ignored at the host layer. For each axis:
//   * axis ∈ drop_dims → scalar Python index ``offset[axis]`` (rank
//     reduction, must be a unit dim)
//   * otherwise        → slice ``offset[axis] : offset[axis] + shape[axis]``
//
// A complete leading-axis selection needs only an integer index. Other
// slices keep their explicit bounds and rank reduction.
// ============================================================================
REGISTER_DISTRIBUTED_OP(tensor_slice, "tensor.slice") {
  auto& dist_codegen = dynamic_cast<DistributedCodegen&>(codegen);

  INTERNAL_CHECK_SPAN(op->args_.size() == 3 || op->args_.size() == 4 || op->args_.size() == 5, op->span_)
      << "tensor.slice host_orch codegen expects 3-5 args (input, shape, offset[, valid_shape[, "
         "drop_dims]]), "
         "got "
      << op->args_.size();

  // This handler indexes the host tensors dict. Distributed windows are
  // resolved through per-rank buffers and have no entry in that dict.
  CHECK_SPAN(ir::As<ir::TensorType>(op->args_[0]->GetType()), op->span_)
      << "tensor.slice in a HOST orchestrator currently supports plain Tensor operands only";

  const std::string input_name = codegen.GetExprAsCode(op->args_[0]);
  CHECK(!input_name.empty()) << "tensor.slice input must resolve to a non-empty Python name";

  const std::string lhs = codegen.GetCurrentResultTarget();
  CHECK(!lhs.empty()) << "tensor.slice in host_orch must have an assignment target";

  auto shape_tuple = As<MakeTuple>(op->args_[1]);
  INTERNAL_CHECK_SPAN(shape_tuple, op->span_) << "tensor.slice shape must be MakeTuple";
  auto offset_tuple = As<MakeTuple>(op->args_[2]);
  INTERNAL_CHECK_SPAN(offset_tuple, op->span_) << "tensor.slice offset must be MakeTuple";
  CHECK(offset_tuple->elements_.size() == shape_tuple->elements_.size())
      << "tensor.slice offset/shape rank mismatch";

  std::set<int64_t> drop_dims;
  if (op->args_.size() == 5) {
    auto dd_tuple = As<MakeTuple>(op->args_[4]);
    INTERNAL_CHECK_SPAN(dd_tuple, op->span_) << "tensor.slice drop_dims must be MakeTuple";
    for (const auto& e : dd_tuple->elements_) {
      auto ci = As<ConstInt>(e);
      CHECK(ci) << "tensor.slice drop_dims entries must be ConstInt";
      drop_dims.insert(ci->value_);
    }
  }

  const auto& input_shape = ir::As<ir::TensorType>(op->args_[0]->GetType())->shape_;
  const auto& dims = shape_tuple->elements_;
  const auto& offsets = offset_tuple->elements_;
  bool whole_row = drop_dims.size() == 1 && drop_dims.count(0) && dims.size() == input_shape.size();
  for (size_t i = 1; whole_row && i < dims.size(); ++i) {
    const auto offset = As<ConstInt>(offsets[i]);
    whole_row = offset && offset->value_ == 0 && ir::AreExprsEqual(dims[i], input_shape[i]);
  }

  std::ostringstream indices;
  const size_t index_count = whole_row ? 1 : dims.size();
  for (size_t i = 0; i < index_count; ++i) {
    if (i > 0) indices << ", ";
    const std::string offset_i = codegen.GetExprAsCode(offset_tuple->elements_[i]);
    if (drop_dims.count(static_cast<int64_t>(i)) > 0) {
      // Integer indexing drops this axis.
      indices << offset_i;
    } else {
      const std::string shape_i = codegen.GetExprAsCode(shape_tuple->elements_[i]);
      // Constant-fold ``0 + shape_i`` for readability when offset is 0.
      auto offset_const = As<ConstInt>(offset_tuple->elements_[i]);
      if (offset_const && offset_const->value_ == 0) {
        indices << "0:" << shape_i;
      } else {
        indices << offset_i << ":" << offset_i << " + " << shape_i;
      }
    }
  }

  std::ostringstream line;
  line << "tensors[\"" << lhs << "\"] = tensors[\"" << input_name << "\"][" << indices.str() << "]";
  codegen.Emit(line.str());
  return "";
}

// ============================================================================
// tensor.assemble — write a source tensor into a target tensor slice.
//
// IR form:
//   result = tensor.assemble(target, source, offset, *, atomic)
//
// The operation is SSA-functional but writes in place: ``result`` aliases
// ``target`` after the source's valid region has been copied into the target
// window. HOST orchestrators have no atomic-combine instruction, so atomic add
// is rejected instead of being silently reduced to a plain Python assignment.
// ============================================================================
REGISTER_DISTRIBUTED_OP(tensor_assemble, "tensor.assemble") {
  auto& dist_codegen = dynamic_cast<DistributedCodegen&>(codegen);

  INTERNAL_CHECK_SPAN(op->args_.size() == 3, op->span_)
      << "Internal error: tensor.assemble expects 3 arguments";

  const int atomic = op->GetKwarg<int>("atomic", static_cast<int>(ir::AtomicType::kNone));
  CHECK_SPAN(atomic == static_cast<int>(ir::AtomicType::kNone), op->span_)
      << "pl.assemble(..., atomic=pl.AtomicType.Add) is only supported inside an InCore function. "
         "This assemble is in a HOST orchestrator, where no atomic-combine instruction exists. Move it "
         "inside the scope that produces the partial result.";

  const std::string target_name = codegen.GetExprAsCode(op->args_[0]);
  const std::string source_name = codegen.GetExprAsCode(op->args_[1]);
  const std::string lhs = codegen.GetCurrentResultTarget();
  CHECK(!target_name.empty()) << "tensor.assemble target must resolve to a non-empty Python name";
  CHECK(!source_name.empty()) << "tensor.assemble source must resolve to a non-empty Python name";
  CHECK(!lhs.empty()) << "tensor.assemble in a HOST orchestrator must have an assignment target";

  auto target_type = ir::As<ir::TensorType>(op->args_[0]->GetType());
  auto source_type = ir::As<ir::TensorType>(op->args_[1]->GetType());
  CHECK_SPAN(target_type && source_type, op->span_)
      << "tensor.assemble in a HOST orchestrator currently supports plain Tensor operands only";

  auto offset_tuple = As<MakeTuple>(op->args_[2]);
  INTERNAL_CHECK_SPAN(offset_tuple, op->span_) << "Internal error: tensor.assemble offset must be MakeTuple";
  const size_t target_rank = target_type->shape_.size();
  const size_t source_rank = source_type->shape_.size();
  CHECK_SPAN(offset_tuple->elements_.size() == target_rank, op->span_)
      << "tensor.assemble in a HOST orchestrator requires offset rank to match target rank";
  CHECK_SPAN(source_rank <= target_rank, op->span_)
      << "tensor.assemble in a HOST orchestrator requires source rank not to exceed target rank";

  const std::vector<ExprPtr> source_valid_shape = ir::GetValidShape(source_type);
  const size_t leading_target_rank = target_rank - source_rank;
  std::ostringstream target_indices;
  std::ostringstream source_indices;
  for (size_t i = 0; i < target_rank; ++i) {
    if (i > 0) {
      target_indices << ", ";
    }
    const std::string offset_i = codegen.GetExprAsCode(offset_tuple->elements_[i]);
    const std::string extent_i =
        i < leading_target_rank ? "1" : codegen.GetExprAsCode(source_valid_shape[i - leading_target_rank]);
    auto offset_const = As<ConstInt>(offset_tuple->elements_[i]);
    if (offset_const && offset_const->value_ == 0) {
      target_indices << "0:" << extent_i;
    } else {
      target_indices << offset_i << ":" << offset_i << " + " << extent_i;
    }
  }
  for (size_t i = 0; i < source_rank; ++i) {
    if (i > 0) {
      source_indices << ", ";
    }
    source_indices << "0:" << codegen.GetExprAsCode(source_valid_shape[i]);
  }

  const auto target = dist_codegen.HostTensorView(target_name, target_type->dtype_, /*write=*/true);
  std::string source = dist_codegen.HostTensorView(source_name, source_type->dtype_);
  if (source_rank > 0) source += "[" + source_indices.str() + "]";
  codegen.Emit(target + "[" + target_indices.str() + "] = " + source);
  if (lhs != target_name) {
    codegen.Emit("tensors[\"" + lhs + "\"] = tensors[\"" + target_name + "\"]");
  }
  return "";
}

}  // namespace codegen
}  // namespace pypto
