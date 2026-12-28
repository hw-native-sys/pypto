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
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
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
// to reach for the IR-level alloc op again — chip dispatch reads the view
// from ``domain.member(domain_rank).buffers["<name>"].tensor(...)``. Returning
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

// The HOST SPMD emitter owns argument binding and submission for both ordinary
// CHIP functions and template-backed collectives. Only template selection and
// materialization depend on the builtin here.
std::string DistributedCodegen::ResolveBuiltinCollective(const CallPtr& op) {
  const auto dtype = ir::IsOp(op, "builtin.tensor.barrier") ? DataType::FP32 : op->GetAttr<DataType>("dtype");
  std::string variant = op->op_->name_ + "__";
  std::map<std::string, std::string> vars;
  const bool mesh = ir::IsOp(op, "builtin.tensor.allreduce");
  const bool scatter = ir::IsOp(op, "builtin.tensor.reduce_scatter");
  const bool broadcast = ir::IsOp(op, "builtin.tensor.broadcast");
  const bool exchange = ir::IsOp(op, "builtin.tensor.all_to_all_v");
  if (mesh || ir::IsOp(op, "builtin.tensor.allreduce_ring")) {
    const auto reduce = ir::GetAllReduceOpVariant(op->GetAttr<int>("op"));
    variant += reduce.suffix;
    variant += "__" + dtype.ToString();
    vars.emplace("op_cpp", reduce.cpp);
    vars.emplace("dtype_cpp", dtype.ToCTypeString());
    if (mesh) vars.emplace("reduce_inst", reduce.instruction);
  } else if (exchange) {
    variant += dtype.ToString();
    vars.emplace("dtype_cpp", dtype.ToCTypeString());
  } else {
    if (broadcast) {
      const auto root = std::to_string(op->GetAttr<int>("root"));
      variant += "root" + root + "__";
      vars.emplace("root_cpp", root);
    } else if (scatter) {
      const int reduce = op->GetAttr<int>("op");
      variant += ReduceScatterOpSuffix(reduce) + "__";
      vars.emplace("op_cpp", ReduceScatterOpCpp(reduce));
    }
    variant += Fp32VariantSuffix(dtype);
    vars.emplace("dtype_cpp", Fp32TypeCpp(dtype));
  }

  if (op->HasAttr(ir::kAttrCoreNum) || exchange) {
    const auto& target = backend::GetBackend()->RequireExtension<backend::AscendTargetSpec>();
    vars.emplace("launch_core_count_method", target.toolchain.launch_spec_core_count_method);
    // Only these three kernels stripe tiles. Resolve width before deduplication
    // so small and large calls in one program select the correct binary.
    if (mesh || scatter || broadcast) {
      const auto layout = scatter ? HostTileLayout::kScatterRow : HostTileLayout::kTensor;
      const auto elements = SelectHostTileElements(op, layout, op->GetAttr<int>(ir::kAttrCoreNum),
                                                   target.memory.host_collectives);
      vars.emplace("tile_elements", std::to_string(elements));
      if (elements != ir::kDefaultCollectiveTileElements) variant += "__tile" + std::to_string(elements);
    }
  }
  if (MarkBuiltinEmitted(variant)) RecordBuiltinNextLevel(op, variant, std::move(vars));
  return variant;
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

  // Simpler owns the mapping and validates each write against the callback's
  // grants. Copy only the valid source region, right-aligned with the target.
  const auto index = dist_codegen.LocalImportName("__copy_index");
  const auto product = dist_codegen.LocalImportName("__product");
  const auto range = dist_codegen.LocalImportName("__range");
  const auto target = dist_codegen.LocalImportName("__copy_target");
  const auto source = dist_codegen.LocalImportName("__copy_source");
  const auto prefix = target_rank - source_rank;
  std::ostringstream coordinates;
  coordinates << "(";
  for (size_t i = 0; i < target_rank; ++i) {
    if (i) coordinates << ", ";
    coordinates << codegen.GetExprAsCode(offset_tuple->elements_[i]);
    if (i >= prefix) coordinates << " + " << index << "[" << (i - prefix) << "]";
  }
  coordinates << (target_rank == 1 ? ",)" : ")");
  const auto shape = ir::GetValidShape(source_type);
  std::ostringstream ranges;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) ranges << ", ";
    ranges << range << "(" << codegen.GetExprAsCode(shape[i]) << ")";
  }
  codegen.Emit("from itertools import product as " + product);
  codegen.Emit("from builtins import range as " + range);
  const auto storage = dist_codegen.HostStorage("tensors[\"" + source_name + "\"]", source_type->dtype_);
  codegen.Emit(target + " = " +
               dist_codegen.HostStorage("tensors[\"" + target_name + "\"]", target_type->dtype_));
  codegen.Emit("with orch.host_view(" + storage + ") as " + source + ":");
  codegen.Emit("    for " + index + " in " + product + "(" + ranges.str() + "):");
  const auto value = source + "[" + index + "]";
  codegen.Emit("        orch.set_tensor_data(" + target + ", " + coordinates.str() + ", " +
               dist_codegen.HostCopyValue(value, source_type->dtype_, target_type->dtype_) + ")");
  if (lhs != target_name) {
    codegen.Emit("tensors[\"" + lhs + "\"] = tensors[\"" + target_name + "\"]");
  }
  return "";
}

}  // namespace codegen
}  // namespace pypto
