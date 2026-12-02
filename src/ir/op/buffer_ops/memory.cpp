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

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {

namespace {

void CheckIntegerOperand(const ExprPtr& value, const std::string& context) {
  CHECK(value) << context << " must not be null";
  auto scalar = As<ScalarType>(value->GetType());
  CHECK_SPAN(scalar && (scalar->dtype_.IsInt() || scalar->dtype_ == DataType::INDEX), value->span_)
      << context << " must be an integer or INDEX scalar";
}

void CheckValidExtent(const ExprPtr& extent, int64_t physical_extent, size_t axis,
                      const std::string& op_name) {
  CheckIntegerOperand(extent, op_name + " runtime valid extent");
  if (auto constant = As<ConstInt>(extent)) {
    CHECK_SPAN(constant->value_ >= 0 && constant->value_ <= physical_extent, extent->span_)
        << op_name << " valid extent for dimension " << axis << " must be between 0 and " << physical_extent
        << ", got " << constant->value_;
  }
}

void ValidateBufferAlloc(const std::vector<ExprPtr>& args, const TypePtr& result_type) {
  CHECK(args.size() == 1 || args.size() == 2)
      << "buffer.alloc requires a runtime-valid tuple and an optional effective address";
  auto buffer = As<BufferType>(result_type);
  CHECK(buffer) << "buffer.alloc result must have BufferType";
  CHECK(args[0]) << "buffer.alloc runtime valid extents must not be null";
  auto valid = As<MakeTuple>(args[0]);
  CHECK_SPAN(valid, args[0]->span_) << "buffer.alloc runtime valid extents must be a MakeTuple";
  const auto dynamic_count =
      static_cast<size_t>(std::count(buffer->valid_shape_.begin(), buffer->valid_shape_.end(), int64_t{-1}));
  CHECK_SPAN(valid->elements_.size() == dynamic_count, valid->span_)
      << "buffer.alloc requires " << dynamic_count
      << " runtime valid extent(s), one per dynamic descriptor dimension, got " << valid->elements_.size();

  size_t operand_index = 0;
  for (size_t axis = 0; axis < buffer->valid_shape_.size(); ++axis) {
    if (buffer->valid_shape_[axis] != -1) continue;
    const auto& extent = valid->elements_[operand_index++];
    CheckValidExtent(extent, buffer->shape_[axis], axis, "buffer.alloc");
  }

  if (args.size() == 2) {
    CheckIntegerOperand(args[1], "buffer.alloc effective address");
    if (auto address = As<ConstInt>(args[1])) {
      CHECK_SPAN(address->value_ >= 0, address->span_)
          << "buffer.alloc effective address must be nonnegative; omit the operand for addressless "
             "allocation";
    }
  }
}

// Uniform slots share one allocation; the selector is an alias, never a new
// allocation. Initially all slot metadata is static so selecting one slot cannot
// read or change another slot's valid extents.
void ValidateMultiAlloc(const std::vector<ExprPtr>& args, const TypePtr& result_type) {
  auto multi = As<MultiBufferType>(result_type);
  CHECK(multi) << "buffer.alloc_multi result must have MultiBufferType";
  ValidateBufferAlloc(args, multi->element_type_);
  const auto& element = multi->element_type_;
  CHECK(std::none_of(element->valid_shape_.begin(), element->valid_shape_.end(), [](int64_t value) {
    return value < 0;
  })) << "buffer.alloc_multi currently requires static slot valid extents";
  const auto bytes = backend::PhysicalBufferBytes(element);
  CHECK(bytes && *bytes > 0 &&
        *bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) /
                      static_cast<uint64_t>(multi->slot_count_))
      << "buffer.alloc_multi requires representable uniform physical slot storage";
}

void ValidateSlot(const std::vector<ExprPtr>& args, const TypePtr& result_type) {
  CHECK(args.size() == 2 && args[0] && args[1]) << "buffer.slot requires a multi-buffer and a slot index";
  const auto multi = As<MultiBufferType>(args[0]->GetType());
  CHECK(multi && structural_equal(result_type, multi->element_type_))
      << "buffer.slot result must equal its multi-buffer element descriptor";
  CheckIntegerOperand(args[1], "buffer.slot index");
  if (auto index = As<ConstInt>(args[1])) {
    CHECK_SPAN(index->value_ >= 0 && index->value_ < multi->slot_count_, index->span_)
        << "buffer.slot index must lie in [0, " << multi->slot_count_ << ")";
  }
  // Dynamic range is an execution precondition, not established by the type.
  // Native emission checks the supported selector forms before using the index.
}

bool IsPeerReserveDescriptor(const BufferTypePtr& type) {
  return type && type->shape_.size() == 1 && type->valid_shape_ == type->shape_ &&
         type->dtype_ == DataType::UINT8 &&
         (type->memory_space_ == MemorySpace::Vec || type->memory_space_ == MemorySpace::Mat) &&
         type->blayout_ == TileLayout::row_major && type->slayout_ == TileLayout::none_box &&
         type->fractal_ == 1 && type->pad_ == PadValue::null && type->compact_ == CompactMode::null;
}

void ValidatePeerTile(const ExprPtr& arg) {
  CHECK(AsVarLike(arg)) << "Peer Buffer transfer requires an SSA handle";
  const auto type = As<BufferType>(arg->GetType());
  CHECK(type && type->shape_.size() == 2 &&
        (type->memory_space_ == MemorySpace::Acc || type->memory_space_ == MemorySpace::Mat ||
         type->memory_space_ == MemorySpace::Vec))
      << "Peer Buffer transfer requires a rank-2 Vec, Mat or Acc payload";
}

TypePtr DeduceSetValidShape(const std::vector<ExprPtr>& args) {
  CHECK(args.size() == 2) << "buffer.set_validshape requires a buffer and a tuple of all valid extents";
  CHECK(args[0] && args[1]) << "buffer.set_validshape operands must not be null";
  auto buffer = As<BufferType>(args[0]->GetType());
  CHECK_SPAN(buffer, args[0]->span_) << "buffer.set_validshape requires a BufferType operand";
  auto valid = As<MakeTuple>(args[1]);
  CHECK_SPAN(valid, args[1]->span_) << "buffer.set_validshape valid extents must be a MakeTuple";
  CHECK_SPAN(valid->elements_.size() == buffer->shape_.size(), valid->span_)
      << "buffer.set_validshape requires one valid extent per physical dimension";
  for (size_t axis = 0; axis < buffer->shape_.size(); ++axis) {
    const auto& extent = valid->elements_[axis];
    CheckValidExtent(extent, buffer->shape_[axis], axis, "buffer.set_validshape");
    if (buffer->valid_shape_[axis] != -1) {
      auto constant = As<ConstInt>(extent);
      CHECK_SPAN(constant && constant->value_ == buffer->valid_shape_[axis], extent->span_)
          << "buffer.set_validshape cannot change static valid dimension " << axis << " ("
          << buffer->valid_shape_[axis] << "); its descriptor must already mark changing dimensions dynamic";
    }
  }
  return GetVoidType();
}

// Vec transfers copy elements unchanged. A Mat load is MTE2's ND-to-fractal
// conversion of a cube operand. An Acc store is the fix-pipe drain, whose only
// unscaled conversions are the accumulator's own type and FP32 -> FP16/BF16.
void CheckTransferEndpoints(const TensorType& tensor, const BufferType& buffer, bool load,
                            const std::string& name) {
  const auto space = buffer.memory_space_;
  if (space == MemorySpace::Vec) {
    CHECK(tensor.dtype_ == buffer.dtype_ && backend::IsDenseBufferTransferDtype(buffer.dtype_))
        << name << " requires matching FP16/BF16/FP32/INT32 GM tensors and Vec buffers";
  } else if (load && space == MemorySpace::Mat) {
    CHECK(tensor.dtype_ == buffer.dtype_ && backend::IsCubeOperandDtype(buffer.dtype_))
        << name << " into Mat requires matching FP16/BF16/FP32/INT8 GM tensors and buffers";
  } else if (!load && space == MemorySpace::Acc) {
    CHECK(backend::IsMatrixBufferDtype(space, buffer.dtype_) &&
          CubeWritebackSupportsDataType(buffer.dtype_, tensor.dtype_))
        << name << " from Acc cannot convert " << buffer.dtype_.ToString() << " to "
        << tensor.dtype_.ToString() << " without a scale";
  } else {
    CHECK(false) << name << " does not support " << MemorySpaceToString(space)
                 << " buffers; loads target Vec or Mat and stores read Vec or Acc";
  }
}

TypePtr DeduceBufferTransfer(const std::vector<ExprPtr>& args, bool load) {
  const std::string name = load ? "buffer.load" : "buffer.store";
  CHECK(args.size() == 4) << name << " requires tensor/buffer, offsets, valid extents, and destination";
  for (const auto& arg : args) CHECK(arg) << name << " operands must not be null";
  auto tensor = As<TensorType>(args[load ? 0 : 3]->GetType());
  auto buffer = As<BufferType>(args[load ? 3 : 0]->GetType());
  CHECK(tensor && buffer) << name << " requires an ordinary GM TensorType and a BufferType";
  CHECK(tensor->shape_.size() == 2 && buffer->shape_.size() == 2)
      << name << " requires rank-2 tensor and buffer operands";
  CheckTransferEndpoints(*tensor, *buffer, load, name);
  auto offsets = As<MakeTuple>(args[1]);
  auto valid = As<MakeTuple>(args[2]);
  CHECK(offsets && offsets->elements_.size() == 2 && valid && valid->elements_.size() == 2)
      << name << " requires rank-2 MakeTuple offsets and valid extents";
  const auto& tensor_valid = GetEffectiveTensorValidShape(*tensor);
  CHECK(tensor_valid.size() == 2) << name << " requires a rank-2 GM tensor valid shape";
  for (size_t axis = 0; axis < 2; ++axis) {
    const auto& offset = offsets->elements_[axis];
    const auto& extent = valid->elements_[axis];
    CheckIntegerOperand(offset, name + " offset");
    CheckValidExtent(extent, buffer->shape_[axis], axis, name);
    auto constant_offset = As<ConstInt>(offset);
    auto constant_extent = As<ConstInt>(extent);
    if (constant_offset) CHECK(constant_offset->value_ >= 0) << name << " offsets must be nonnegative";
    if (buffer->valid_shape_[axis] != -1) {
      CHECK(constant_extent && constant_extent->value_ == buffer->valid_shape_[axis])
          << name << " valid extent must equal the buffer's static valid dimension " << axis;
    }
    for (const auto& bound : {tensor->shape_[axis], tensor_valid[axis]}) {
      if (auto dimension = As<ConstInt>(bound); dimension && constant_offset && constant_extent) {
        CHECK(constant_offset->value_ <= dimension->value_ &&
              constant_extent->value_ <= dimension->value_ - constant_offset->value_)
            << name << " transfer window exceeds GM tensor physical or valid dimension " << axis;
      }
    }
  }
  return GetVoidType();
}

}  // namespace

// The immutable physical descriptor is Call::type_, never a duplicate kwarg.
// Only dynamic valid extents occur in arg 0, ordered by their descriptor axes.
// Arg 1, when present, is the final effective byte address: zero is valid and
// no base/offset is added here. Addressless roots request fresh storage;
// addressed roots can overlap. Allocate does not imply initialized data or
// disjoint storage. Runtime extent bounds and address nonnegativity remain
// preconditions when they cannot be checked statically.
REGISTER_OP("buffer.alloc")
    .set_description("Declare a buffer with explicit runtime valid extents and an optional effective address")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .add_argument("valid_extents", "Tuple of runtime valid extents for dynamic descriptor dimensions")
    .add_argument("address", "Optional final effective byte address; omission requests fresh storage")
    .set_output_arity(1)
    .set_buffer_non_memory_arg(0)
    .set_buffer_non_memory_arg(1)
    .set_buffer_result_behavior(BufferResultBehavior::Allocate)
    .f_validate_explicit_type([](const std::vector<ExprPtr>& args,
                                 const std::vector<std::pair<std::string, std::any>>&,
                                 const TypePtr& result_type) { ValidateBufferAlloc(args, result_type); });

REGISTER_OP("buffer.alloc_multi")
    .set_description("Declare one allocation of uniform buffer slots")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .add_argument("valid_extents", "Empty tuple for the initially supported static slot descriptors")
    .add_argument("address", "Optional effective base of the entire allocation")
    .set_output_arity(1)
    .set_buffer_non_memory_arg(0)
    .set_buffer_non_memory_arg(1)
    .set_buffer_result_behavior(BufferResultBehavior::Allocate)
    .f_validate_explicit_type([](const std::vector<ExprPtr>& args,
                                 const std::vector<std::pair<std::string, std::any>>&,
                                 const TypePtr& result) { ValidateMultiAlloc(args, result); });

REGISTER_OP("buffer.slot")
    .set_description("Alias one uniform slot without accessing payload storage")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .add_argument("source", "Uniform multi-buffer allocation")
    .add_argument("index", "Slot index with an execution precondition of 0 <= index < count")
    .set_output_arity(1)
    .set_buffer_arg_effect(0, BufferAccess::None, BufferAccess::Read)
    .set_buffer_non_memory_arg(1)
    .set_buffer_result_behavior(BufferResultBehavior::Alias, 0)
    .f_validate_explicit_type([](const std::vector<ExprPtr>& args,
                                 const std::vector<std::pair<std::string, std::any>>&,
                                 const TypePtr& result) { ValidateSlot(args, result); });

// Runtime valid state belongs to the handle. Updating it does not create a
// second handle or write data, and must not change immutable descriptor fields.
REGISTER_OP("buffer.set_validshape")
    .set_description("Update runtime valid extents without changing the buffer descriptor or data")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .add_argument("buffer", "Buffer whose runtime valid metadata is updated")
    .add_argument("valid_extents", "Tuple of all valid extents; static descriptor dimensions must agree")
    .set_output_arity(0)
    .set_buffer_arg_effect(0, BufferAccess::None, BufferAccess::Write)
    .set_buffer_non_memory_arg(1)
    .set_buffer_result_behavior(BufferResultBehavior::None)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>&) {
      return DeduceSetValidShape(args);
    });

// A typed declaration of the same allocation emitted as pto.reserve_buffer.
// The address operation below supplies its native i32 SSA operand to the
// authored pipe initializer without creating a second storage object.
REGISTER_OP("buffer.peer_reserve")
    .set_description("Declare the byte storage backing a local peer FIFO")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .no_argument()
    .set_attr<std::string>("name")
    .set_attr<int>("size")
    .set_attr<int>("base")
    .set_output_arity(1)
    .set_buffer_result_behavior(BufferResultBehavior::Allocate)
    .f_validate_explicit_type([](const std::vector<ExprPtr>& args,
                                 const std::vector<std::pair<std::string, std::any>>& kwargs,
                                 const TypePtr& result) {
      const auto type = As<BufferType>(result);
      const auto bytes = GetIntKwarg(kwargs, "size", 0);
      CHECK(args.empty() && IsPeerReserveDescriptor(type) && bytes == type->shape_[0] &&
            GetIntKwarg(kwargs, "base", -1) >= -1 && !GetKwargOr<std::string>(kwargs, "name", "").empty())
          << "buffer.peer_reserve requires a named byte descriptor matching its native reservation";
    });

REGISTER_OP("buffer.peer_reserve_addr")
    .set_description("Expose a local peer reserve as the native initializer's i32 handle")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .add_argument("reserve", "Local peer receive storage")
    .set_output_arity(1)
    .set_buffer_arg_effect(0, BufferAccess::None, BufferAccess::Read)
    .set_buffer_result_behavior(BufferResultBehavior::Value)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>&) {
      CHECK(args.size() == 1 && AsVarLike(args[0]) &&
            IsPeerReserveDescriptor(As<BufferType>(args[0]->GetType())))
          << "buffer.peer_reserve_addr requires a peer reserve handle";
      return std::make_shared<ScalarType>(DataType::INT32);
    });

REGISTER_OP("buffer.peer_pop")
    .set_description("Advance a peer receive FIFO and borrow the captured local slot")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .set_cross_core_role(core_affinity::CrossCoreRole::TPop)
    .add_argument("reserve", "Backing reserve of the selected receive pipe")
    .add_argument("valid", "Logical valid row and column extents on this receive")
    .set_attr<int>("id")
    .set_attr<int>("split")
    .set_output_arity(1)
    .set_buffer_arg_effect(0, BufferAccess::Write, BufferAccess::Read)
    .set_buffer_non_memory_arg(1)
    .set_buffer_result_behavior(BufferResultBehavior::Borrow, 0)
    .f_validate_explicit_type([](const std::vector<ExprPtr>& args,
                                 const std::vector<std::pair<std::string, std::any>>& kwargs,
                                 const TypePtr& result) {
      CHECK(args.size() == 2 && AsVarLike(args[0]) && args[1])
          << "buffer.peer_pop requires an explicit reserve and valid extents";
      const auto reserve = As<BufferType>(args[0]->GetType());
      const auto type = As<BufferType>(result);
      const auto valid = As<MakeTuple>(args[1]);
      CHECK(IsPeerReserveDescriptor(reserve) && type && type->shape_.size() == 2 &&
            type->memory_space_ == reserve->memory_space_ && valid && valid->elements_.size() == 2 &&
            GetIntKwarg(kwargs, "id", 0) >= 0 && GetIntKwarg(kwargs, "split", 0) == kSplitNone)
          << "buffer.peer_pop requires a no-split receive into the reserve's memory space";
      const auto bytes = backend::PhysicalBufferBytes(type);
      CHECK(bytes && *bytes <= static_cast<uint64_t>(reserve->shape_[0]))
          << "buffer.peer_pop payload must fit its backing reserve";
      for (size_t axis = 0; axis < type->shape_.size(); ++axis) {
        const auto& extent = valid->elements_[axis];
        CheckValidExtent(extent, type->shape_[axis], axis, "buffer.peer_pop");
        const auto constant = As<ConstInt>(extent);
        CHECK(type->valid_shape_[axis] < 0 || (constant && constant->value_ == type->valid_shape_[axis]))
            << "buffer.peer_pop valid operands must agree with the result descriptor";
      }
    });

REGISTER_OP("buffer.peer_push")
    .set_description("Send a Buffer payload using the authored peer FIFO")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .set_cross_core_role(core_affinity::CrossCoreRole::TPush)
    .add_argument("payload", "Placed tile read by the native push")
    .add_argument("valid", "Logical valid row and column extents on this send")
    .set_attr<int>("id")
    .set_attr<int>("split")
    .set_output_arity(0)
    .set_buffer_arg_effect(0, BufferAccess::Read, BufferAccess::Read)
    .set_buffer_non_memory_arg(1)
    .set_buffer_result_behavior(BufferResultBehavior::None)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      CHECK(args.size() == 2 && args[1] && GetIntKwarg(kwargs, "id", 0) >= 0 &&
            GetIntKwarg(kwargs, "split", 0) == kSplitNone)
          << "buffer.peer_push requires one no-split payload";
      ValidatePeerTile(args[0]);
      const auto type = As<BufferType>(args[0]->GetType());
      const auto valid = As<MakeTuple>(args[1]);
      CHECK(valid && valid->elements_.size() == 2) << "buffer.peer_push needs native valid extents";
      for (size_t axis = 0; axis < type->shape_.size(); ++axis) {
        const auto& extent = valid->elements_[axis];
        CheckValidExtent(extent, type->shape_[axis], axis, "buffer.peer_push");
        const auto constant = As<ConstInt>(extent);
        CHECK(type->valid_shape_[axis] < 0 || (constant && constant->value_ == type->valid_shape_[axis]))
            << "buffer.peer_push valid operands must agree with its payload descriptor";
      }
      return std::make_shared<VoidType>();
    });

REGISTER_OP("buffer.peer_free")
    .set_description("End the lexical lifetime of a peer receive borrow")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .set_cross_core_role(core_affinity::CrossCoreRole::TFree)
    .add_argument("borrow", "The original peer pop result")
    .set_attr<int>("id")
    .set_attr<int>("split")
    .set_output_arity(0)
    .set_buffer_arg_effect(0, BufferAccess::None, BufferAccess::Read)
    .set_buffer_result_behavior(BufferResultBehavior::None)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      CHECK(args.size() == 1 && GetIntKwarg(kwargs, "id", 0) >= 0 &&
            GetIntKwarg(kwargs, "split", -1) == kSplitNone)
          << "buffer.peer_free requires the original no-split pop result";
      ValidatePeerTile(args[0]);
      return std::make_shared<VoidType>();
    });

// Transfers expose their complete GM window and do not change valid metadata.
// Dynamic extents must match the buffer's current metadata at execution time;
// bounds not statically provable remain lowering/runtime preconditions. Like
// other destination-passing operations, execution access evidence stays Unknown.
REGISTER_OP("buffer.load")
    .set_description("Load an explicit GM tensor window into a buffer destination")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .add_argument("tensor", "Source GM tensor")
    .add_argument("offsets", "Tuple of GM element offsets")
    .add_argument("valid_extents", "Tuple of transfer extents matching current buffer valid metadata")
    .add_argument("dst", "Destination buffer")
    .set_output_arity(0)
    .set_buffer_arg_effect(0, BufferAccess::Read, BufferAccess::Read)
    .set_buffer_non_memory_arg(1)
    .set_buffer_non_memory_arg(2)
    .set_buffer_arg_effect(3, BufferAccess::Write, BufferAccess::Read)
    .set_buffer_result_behavior(BufferResultBehavior::None)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>&) {
      return DeduceBufferTransfer(args, true);
    });

REGISTER_OP("buffer.store")
    .set_description("Store a buffer's active data into an explicit GM tensor window")
    .set_op_category("BufferOp")
    .set_ir_stage(OpIRStage::Buffer)
    .set_internal_only()
    .add_argument("src", "Source buffer")
    .add_argument("offsets", "Tuple of GM element offsets")
    .add_argument("valid_extents", "Tuple of transfer extents matching current buffer valid metadata")
    .add_argument("tensor", "Destination GM tensor")
    .set_output_arity(0)
    .set_buffer_arg_effect(0, BufferAccess::Read, BufferAccess::Read)
    .set_buffer_non_memory_arg(1)
    .set_buffer_non_memory_arg(2)
    .set_buffer_arg_effect(3, BufferAccess::Write, BufferAccess::Read)
    .set_buffer_result_behavior(BufferResultBehavior::None)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>&) {
      return DeduceBufferTransfer(args, false);
    });

// Runtime identity reads are scalar values, not storage handles. They use the
// same wrapper ABI as their logical Tile counterparts and have no memory effects.
[[maybe_unused]] const bool kBufferSpmdQueriesRegistered = [] {
  for (const auto* name : {"buffer.get_block_idx", "buffer.get_block_num", "buffer.get_subblock_idx"}) {
    OpRegistry::GetInstance()
        .Register(name)
        .set_description("Read a scalar SPMD identity from the kernel runtime ABI")
        .no_argument()
        .set_op_category("BufferOp")
        .set_ir_stage(OpIRStage::Buffer)
        .set_internal_only()
        .no_execution_memory_access()
        .set_output_arity(1)
        .set_buffer_result_behavior(BufferResultBehavior::Value)
        .f_deduce_type([name](const std::vector<ExprPtr>& args,
                              const std::vector<std::pair<std::string, std::any>>&) -> TypePtr {
          CHECK(args.empty()) << name << " requires no arguments";
          return std::make_shared<ScalarType>(DataType::INDEX);
        });
  }
  return true;
}();

}  // namespace ir
}  // namespace pypto
