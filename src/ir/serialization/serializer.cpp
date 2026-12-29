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

#include "pypto/ir/serialization/serializer.h"

#include <any>
#include <cstdint>
#include <fstream>
#include <ios>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/ir/acc_push_epilogue.h"

// clang-format off
#include <msgpack.hpp>
// clang-format on

#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/program.h"
#include "pypto/ir/reflection/field_visitor.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/simt.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace serialization {

/**
 * @brief Field visitor for serialization
 *
 * Visits all fields of an IR node and serializes them to MessagePack format.
 */
class FieldSerializerVisitor {
 public:
  using result_type = msgpack::object;

  explicit FieldSerializerVisitor(msgpack::zone& zone, class IRSerializer::Impl& ctx)
      : zone_(zone), ctx_(ctx) {}

  [[nodiscard]] result_type InitResult() const;

  // Visit IRNode pointer fields
  template <typename IRNodePtrType>
  result_type VisitIRNodeField(const IRNodePtrType& field);

  // Visit optional IRNode pointer fields
  template <typename IRNodePtrType>
  result_type VisitIRNodeField(const std::optional<IRNodePtrType>& field);

  // Visit vector of IRNode pointers
  template <typename IRNodePtrType>
  result_type VisitIRNodeVectorField(const std::vector<IRNodePtrType>& field);

  // Visit map of IRNode pointers
  template <typename KeyType, typename ValueType, typename Compare>
  result_type VisitIRNodeMapField(const std::map<KeyType, ValueType, Compare>& field);

  // Visit leaf fields
  result_type VisitLeafField(const int& field);
  result_type VisitLeafField(const int64_t& field);
  result_type VisitLeafField(const uint64_t& field);
  result_type VisitLeafField(const double& field);
  result_type VisitLeafField(const bool& field);
  result_type VisitLeafField(const std::string& field);
  result_type VisitLeafField(const DataType& field);
  result_type VisitLeafField(const FunctionType& field);
  result_type VisitLeafField(const FunctionIRStage& field);
  result_type VisitLeafField(const ForKind& field);
  result_type VisitLeafField(const HardwareLoopPolicy& field);
  result_type VisitLeafField(const InlineLanguage& field);

  result_type VisitLeafField(const ScopeKind& field);
  result_type VisitLeafField(const MemorySpace& field);
  result_type VisitLeafField(const std::optional<MemorySpace>& field);
  result_type VisitLeafField(const MemRefScope& field);
  result_type VisitLeafField(const Level& field);
  result_type VisitLeafField(const Role& field);
  result_type VisitLeafField(const std::optional<Level>& field);
  result_type VisitLeafField(const std::optional<Role>& field);
  result_type VisitLeafField(const SplitMode& field);
  result_type VisitLeafField(const std::optional<SplitMode>& field);
  result_type VisitLeafField(const std::optional<int>& field);
  result_type VisitLeafField(const std::optional<bool>& field);
  result_type VisitLeafField(const ParamDirection& field);
  result_type VisitLeafField(const std::vector<ParamDirection>& field);
  result_type VisitLeafField(const ArgDirection& field);
  result_type VisitLeafField(const std::vector<ArgDirection>& field);
  result_type VisitLeafField(const std::vector<std::string>& field);
  result_type VisitLeafField(const TypePtr& field);
  result_type VisitLeafField(const OpPtr& field);
  result_type VisitLeafField(const Span& field);
  result_type VisitLeafField(const std::vector<TypePtr>& field);
  result_type VisitLeafField(const std::vector<std::pair<std::string, std::any>>& field);
  result_type VisitLeafField(const std::vector<int64_t>& field);
  result_type VisitLeafField(const std::vector<int>& field) {
    return VisitLeafField(std::vector<int64_t>(field.begin(), field.end()));
  }

  // Field kind hooks
  template <typename FVisitOp>
  void VisitIgnoreField(FVisitOp&& visit_op) {
    visit_op();
  }

  template <typename FVisitOp>
  void VisitDefField(FVisitOp&& visit_op) {
    visit_op();
  }

  template <typename FVisitOp>
  void VisitUsualField(FVisitOp&& visit_op) {
    visit_op();
  }

  // No-op path tracking hooks (path tracking is only needed in StructuralEqualImpl<true>)
  void PushFieldName([[maybe_unused]] const char* name) {}
  void PopFieldName() {}

  // Combine field results into a map
  template <typename Desc>
  void CombineResult(result_type& acc, result_type field_result, const Desc& desc);

 private:
  msgpack::zone& zone_;
  class IRSerializer::Impl& ctx_;
  std::map<std::string, msgpack::object> fields_;
};

/**
 * @brief Implementation class for IRSerializer
 */
class IRSerializer::Impl {
 public:
  Impl() = default;

  std::vector<uint8_t> Serialize(const IRNodePtr& node) {
    ptr_to_id_.clear();
    next_id_ = 0;

    msgpack::sbuffer buffer;
    msgpack::packer<msgpack::sbuffer> packer(buffer);

    msgpack::zone zone;
    auto obj = SerializeNode(node, zone);
    packer.pack(obj);

    return std::vector<uint8_t>(buffer.data(), buffer.data() + buffer.size());
  }

  msgpack::object SerializeNode(const IRNodePtr& node, msgpack::zone& zone) {
    INTERNAL_CHECK(node) << "Cannot serialize null IR node";

    // Check if we've already serialized this pointer
    auto it = ptr_to_id_.find(node.get());
    if (it != ptr_to_id_.end()) {
      // Return a reference to the already-serialized node
      std::map<std::string, msgpack::object> ref_map;
      ref_map["ref"] = msgpack::object(it->second, zone);
      return msgpack::object(ref_map, zone);
    }

    // Assign a new ID to this node
    uint64_t id = next_id_++;
    ptr_to_id_[node.get()] = id;

    // Serialize the node with its ID and type
    std::map<std::string, msgpack::object> node_map;
    node_map["id"] = msgpack::object(id, zone);
    node_map["type"] = msgpack::object(node->TypeName(), zone);

    // Serialize fields using field visitor
    node_map["fields"] = SerializeFields(node, zone);

    return msgpack::object(node_map, zone);
  }

  msgpack::object SerializeFields(const IRNodePtr& node, msgpack::zone& zone) {
#define SERIALIZE_FIELDS(Type)              \
  if (auto p = As<Type>(node)) {            \
    return SerializeFieldsGeneric(p, zone); \
  }

#define SERIALIZE_FIELDS_BASE(Type)         \
  if (auto p = As<Type>(node)) {            \
    return SerializeFieldsGeneric(p, zone); \
  }

    SERIALIZE_FIELDS(MemRef);
    SERIALIZE_FIELDS(IterArg);
    SERIALIZE_FIELDS(Var);
    SERIALIZE_FIELDS(ConstInt);
    SERIALIZE_FIELDS(ConstFloat);
    SERIALIZE_FIELDS(ConstBool);
    SERIALIZE_FIELDS(Call);
    SERIALIZE_FIELDS(Submit);
    SERIALIZE_FIELDS(MakeTuple);
    SERIALIZE_FIELDS(TupleGetItemExpr);

    // BinaryExpr and UnaryExpr are abstract base classes, use dynamic_pointer_cast
    SERIALIZE_FIELDS_BASE(BinaryExpr);
    SERIALIZE_FIELDS_BASE(UnaryExpr);

    SERIALIZE_FIELDS(AssignStmt);
    SERIALIZE_FIELDS(IfStmt);
    SERIALIZE_FIELDS(ControlFlowBody);
    SERIALIZE_FIELDS(ReturnStmt);
    SERIALIZE_FIELDS(ForStmt);
    SERIALIZE_FIELDS(WhileStmt);
    SERIALIZE_FIELDS(InCoreScopeStmt);
    SERIALIZE_FIELDS(ClusterScopeStmt);
    SERIALIZE_FIELDS(HierarchyScopeStmt);
    SERIALIZE_FIELDS(SpmdScopeStmt);
    SERIALIZE_FIELDS(SplitAivScopeStmt);
    SERIALIZE_FIELDS(RuntimeScopeStmt);
    SERIALIZE_FIELDS(CommDomainScopeStmt);
    SERIALIZE_FIELDS(GraphScopeStmt);
    SERIALIZE_FIELDS(RegScopeStmt);
    SERIALIZE_FIELDS(SeqStmts);
    SERIALIZE_FIELDS(EvalStmt);
    SERIALIZE_FIELDS(SimtLaunchStmt);
    SERIALIZE_FIELDS(SimtScopeStmt);
    SERIALIZE_FIELDS(BreakStmt);
    SERIALIZE_FIELDS(ContinueStmt);
    SERIALIZE_FIELDS(InlineStmt);
    SERIALIZE_FIELDS(Function);
    SERIALIZE_FIELDS(Program);
    SERIALIZE_FIELDS(WindowBuffer);

#undef SERIALIZE_FIELDS
#undef SERIALIZE_FIELDS_BASE

    INTERNAL_UNREACHABLE_SPAN(node->span_) << "Unknown IR node type in serialization: " << node->TypeName();
  }

  msgpack::object SerializeSpan(const Span& span, msgpack::zone& zone) {
    std::map<std::string, msgpack::object> span_map;
    span_map["filename"] = msgpack::object(span.filename_, zone);
    span_map["begin_line"] = msgpack::object(span.begin_line_, zone);
    span_map["begin_column"] = msgpack::object(span.begin_column_, zone);
    span_map["end_line"] = msgpack::object(span.end_line_, zone);
    span_map["end_column"] = msgpack::object(span.end_column_, zone);
    return msgpack::object(span_map, zone);
  }

  msgpack::object SerializeMemRef(const std::optional<MemRefPtr>& memref_opt, msgpack::zone& zone) {
    if (!memref_opt.has_value()) {
      return msgpack::object();  // null
    }

    const auto& memref = *memref_opt.value();
    std::map<std::string, msgpack::object> memref_map;
    // `base` (the name) is what old blobs carry and what old readers expect, so it
    // stays. `base_node` is the base as a real node, which is what actually
    // preserves identity: allocation identity is base_ *pointer* identity, and the
    // node graph shares one object across every reference to it — including the
    // alloc statement that defines the Ptr. Reconstructing a base from its name
    // instead gives the MemRefs a Var that is not the alloc's, so the address
    // allocator cannot match them to their allocation.
    memref_map["base"] = msgpack::object(memref.base_->name_hint_, zone);
    memref_map["base_node"] = SerializeNode(memref.base_, zone);
    memref_map["byte_offset"] = SerializeNode(memref.byte_offset_, zone);
    memref_map["size"] = msgpack::object(memref.size_, zone);
    // An author-declared allocation is only a declaration because of these three
    // fields: drop them and `pl.MemRef("buf", slots=2)[1]` reads back as an
    // ordinary compiler allocation, so InitMemRef stops treating it as declared
    // and the selected slot is gone. Written only when they carry something —
    // the reader defaults to exactly these values — so an ordinary allocation
    // still serializes byte-for-byte as before.
    if (memref.is_pinned_) {
      memref_map["is_pinned"] = msgpack::object(memref.is_pinned_, zone);
    }
    if (memref.slot_count_ != 1) {
      memref_map["slot_count"] = msgpack::object(memref.slot_count_, zone);
    }
    if (memref.slot_index_.has_value() && *memref.slot_index_) {
      memref_map["slot_index"] = SerializeNode(*memref.slot_index_, zone);
    }
    if (memref.declared_space_.has_value()) {
      memref_map["declared_space"] = msgpack::object(MemorySpaceToString(*memref.declared_space_), zone);
    }
    if (memref.scope_ != MemRefScope::kLocal) {
      memref_map["scope"] = msgpack::object(MemRefScopeToString(memref.scope_), zone);
    }
    if (memref.slot_bytes_ != 0) {
      memref_map["slot_bytes"] = msgpack::object(memref.slot_bytes_, zone);
    }
    return msgpack::object(memref_map, zone);
  }

  msgpack::object SerializeTileView(const std::optional<TileView>& tile_view, msgpack::zone& zone) {
    if (!tile_view.has_value()) {
      return msgpack::object();  // null
    }

    std::map<std::string, msgpack::object> tv_map;

    // Serialize valid_shape
    std::vector<msgpack::object> valid_shape_vec;
    for (const auto& dim : tile_view->valid_shape) {
      valid_shape_vec.push_back(SerializeNode(dim, zone));
    }
    tv_map["valid_shape"] = msgpack::object(valid_shape_vec, zone);

    // Serialize stride
    std::vector<msgpack::object> stride_vec;
    for (const auto& dim : tile_view->stride) {
      stride_vec.push_back(SerializeNode(dim, zone));
    }
    tv_map["stride"] = msgpack::object(stride_vec, zone);

    // Serialize a missing start_offset as MessagePack nil.
    tv_map["start_offset"] =
        tile_view->start_offset ? SerializeNode(tile_view->start_offset, zone) : msgpack::object();

    // Serialize blayout
    std::string blayout_str;
    switch (tile_view->blayout) {
      case TileLayout::none_box:
        blayout_str = "none_box";
        break;
      case TileLayout::row_major:
        blayout_str = "row_major";
        break;
      case TileLayout::col_major:
        blayout_str = "col_major";
        break;
    }
    tv_map["blayout"] = msgpack::object(blayout_str, zone);

    // Serialize slayout
    std::string slayout_str;
    switch (tile_view->slayout) {
      case TileLayout::none_box:
        slayout_str = "none_box";
        break;
      case TileLayout::row_major:
        slayout_str = "row_major";
        break;
      case TileLayout::col_major:
        slayout_str = "col_major";
        break;
    }
    tv_map["slayout"] = msgpack::object(slayout_str, zone);

    // Serialize fractal
    tv_map["fractal"] = msgpack::object(tile_view->fractal);

    // Serialize pad
    std::string pad_str;
    switch (tile_view->pad) {
      case PadValue::null:
        pad_str = "null";
        break;
      case PadValue::zero:
        pad_str = "zero";
        break;
      case PadValue::max:
        pad_str = "max";
        break;
      case PadValue::min:
        pad_str = "min";
        break;
    }
    tv_map["pad"] = msgpack::object(pad_str, zone);

    // Serialize compact mode. Older blobs omit this key and deserialize to
    // CompactMode::null via TileView's field default.
    tv_map["compact"] = msgpack::object(CompactModeToString(tile_view->compact), zone);

    return msgpack::object(tv_map, zone);
  }

  msgpack::object SerializeTensorView(const std::optional<TensorView>& tensor_view, msgpack::zone& zone) {
    if (!tensor_view.has_value()) {
      return msgpack::object();  // null
    }

    std::map<std::string, msgpack::object> tv_map;

    // Serialize stride
    std::vector<msgpack::object> stride_vec;
    for (const auto& dim : tensor_view->stride) {
      stride_vec.push_back(SerializeNode(dim, zone));
    }
    tv_map["stride"] = msgpack::object(stride_vec, zone);

    // Serialize layout enum
    tv_map["layout"] = msgpack::object(TensorLayoutToString(tensor_view->layout), zone);

    // Serialize valid_shape
    std::vector<msgpack::object> valid_shape_vec;
    for (const auto& dim : tensor_view->valid_shape) {
      valid_shape_vec.push_back(SerializeNode(dim, zone));
    }
    tv_map["valid_shape"] = msgpack::object(valid_shape_vec, zone);

    // Serialize pad enum (same string encoding as TileView::pad)
    std::string pad_str;
    switch (tensor_view->pad) {
      case PadValue::null:
        pad_str = "null";
        break;
      case PadValue::zero:
        pad_str = "zero";
        break;
      case PadValue::max:
        pad_str = "max";
        break;
      case PadValue::min:
        pad_str = "min";
        break;
    }
    tv_map["pad"] = msgpack::object(pad_str, zone);
    if (tensor_view->c0) tv_map["c0"] = msgpack::object(*tensor_view->c0, zone);

    return msgpack::object(tv_map, zone);
  }

  msgpack::object SerializeType(const TypePtr& type, msgpack::zone& zone) {
    INTERNAL_CHECK(type) << "Cannot serialize null Type";

    std::map<std::string, msgpack::object> type_map;
    type_map["type_kind"] = msgpack::object(type->TypeName(), zone);

    if (auto reg = As<RegType>(type)) {
      const auto kind = reg->GetRegKind();
      type_map["kind"] = msgpack::object(static_cast<uint8_t>(kind), zone);
      if (kind != RegKind::UReg) {
        type_map["shape"] = msgpack::object(reg->GetShape(), zone);
        type_map["dtype"] = msgpack::object(reg->GetDType().Code(), zone);
      }
    } else if (auto scalar_type = As<ScalarType>(type)) {
      type_map["dtype"] = msgpack::object(scalar_type->dtype_.Code(), zone);
    } else if (type->GetKind() == ObjectKind::TensorType ||
               type->GetKind() == ObjectKind::DistributedTensorType) {
      // DistributedTensorType has identical fields to TensorType — share the
      // serialization code via static_cast. The "type_kind" key already
      // distinguishes the two for the deserializer.
      auto tensor_type = std::static_pointer_cast<const TensorType>(type);
      type_map["dtype"] = msgpack::object(tensor_type->dtype_.Code(), zone);

      std::vector<msgpack::object> shape_vec;
      for (const auto& dim : tensor_type->shape_) {
        shape_vec.push_back(SerializeNode(dim, zone));
      }
      type_map["shape"] = msgpack::object(shape_vec, zone);

      // Serialize memref if present
      if (tensor_type->memref_.has_value()) {
        type_map["memref"] = SerializeMemRef(tensor_type->memref_, zone);
      }

      // Serialize tensor_view if present
      if (tensor_type->tensor_view_.has_value()) {
        type_map["tensor_view"] = SerializeTensorView(tensor_type->tensor_view_, zone);
      }

      // DistributedTensorType-only: serialise the optional WindowBuffer
      // back-reference as a node reference (WindowBuffer is an IRNode and
      // shares the ref-table with the rest of the IR).
      if (type->GetKind() == ObjectKind::DistributedTensorType) {
        auto dt = std::static_pointer_cast<const DistributedTensorType>(type);
        if (dt->window_buffer_.has_value()) {
          type_map["window_buffer"] = SerializeNode(*dt->window_buffer_, zone);
        }
      }
    } else if (auto tile_type = As<TileType>(type)) {
      type_map["dtype"] = msgpack::object(tile_type->dtype_.Code(), zone);

      std::vector<msgpack::object> shape_vec;
      for (const auto& dim : tile_type->shape_) {
        shape_vec.push_back(SerializeNode(dim, zone));
      }
      type_map["shape"] = msgpack::object(shape_vec, zone);

      // Serialize memref if present
      if (tile_type->memref_.has_value()) {
        type_map["memref"] = SerializeMemRef(tile_type->memref_, zone);
      }

      // Serialize tile_view if present
      if (tile_type->tile_view_.has_value()) {
        type_map["tile_view"] = SerializeTileView(tile_type->tile_view_, zone);
      }

      if (tile_type->memory_space_.has_value()) {
        type_map["memory_space"] = msgpack::object(static_cast<uint8_t>(*tile_type->memory_space_), zone);
      }
    } else if (auto buffer_type = As<BufferType>(type)) {
      // A final buffer descriptor contains static numbers, not shape expressions
      // or a reference to a second storage identity.
      type_map["physical_shape"] = msgpack::object(buffer_type->shape_, zone);
      type_map["dtype"] = msgpack::object(buffer_type->dtype_.Code(), zone);
      type_map["memory_space"] = msgpack::object(static_cast<uint8_t>(buffer_type->memory_space_), zone);
      type_map["valid_shape"] = msgpack::object(buffer_type->valid_shape_, zone);
      type_map["blayout"] = msgpack::object(static_cast<uint8_t>(buffer_type->blayout_), zone);
      type_map["slayout"] = msgpack::object(static_cast<uint8_t>(buffer_type->slayout_), zone);
      type_map["fractal"] = msgpack::object(buffer_type->fractal_, zone);
      type_map["pad"] = msgpack::object(static_cast<uint8_t>(buffer_type->pad_), zone);
      type_map["compact"] = msgpack::object(static_cast<uint8_t>(buffer_type->compact_), zone);
    } else if (auto multi_buffer_type = As<MultiBufferType>(type)) {
      type_map["element_type"] = SerializeType(multi_buffer_type->element_type_, zone);
      type_map["slot_count"] = msgpack::object(multi_buffer_type->slot_count_, zone);
    } else if (auto array = As<TensorArrayType>(type)) {
      type_map["extent"] = msgpack::object(array->extent_, zone);
      type_map["element_type"] = SerializeType(array->element_type_, zone);
    } else if (auto array_type = As<ArrayType>(type)) {
      type_map["dtype"] = msgpack::object(array_type->dtype_.Code(), zone);
      std::vector<msgpack::object> shape_vec;
      shape_vec.push_back(SerializeNode(array_type->shape_.at(0), zone));
      type_map["shape"] = msgpack::object(shape_vec, zone);
    } else if (auto tuple_type = As<TupleType>(type)) {
      std::vector<msgpack::object> types_vec;
      for (const auto& t : tuple_type->types_) {
        types_vec.push_back(SerializeType(t, zone));
      }
      type_map["types"] = msgpack::object(types_vec, zone);
    } else if (IsA<MemRefType>(type) || IsA<UnknownType>(type) || IsA<VoidType>(type) || IsA<PtrType>(type) ||
               IsA<WindowBufferType>(type) || IsA<CommCtxType>(type) || IsA<CcuRegistrationType>(type) ||
               IsA<PrefetchAsyncContextType>(type) || IsA<AsyncEventType>(type) ||
               IsA<AsyncSessionType>(type)) {
      // Singleton marker types (no extra fields beyond the type_kind key).
    } else {
      INTERNAL_UNREACHABLE << "Unknown Type subclass: " << type->TypeName();
    }

    return msgpack::object(type_map, zone);
  }

  msgpack::object SerializeDataType(const DataType& dtype, msgpack::zone& zone) {
    std::map<std::string, msgpack::object> dtype_map;
    dtype_map["type"] = msgpack::object("DataType", zone);
    dtype_map["code"] = msgpack::object(dtype.Code(), zone);
    return msgpack::object(dtype_map, zone);
  }

  msgpack::object SerializeOp(const OpPtr& op, msgpack::zone& zone) {
    INTERNAL_CHECK(op) << "Cannot serialize null Op";

    std::map<std::string, msgpack::object> op_map;
    op_map["name"] = msgpack::object(op->name_, zone);

    // Check if it's a GlobalVar
    if (IsA<GlobalVar>(op)) {
      op_map["is_global_var"] = msgpack::object(true, zone);
    } else {
      op_map["is_global_var"] = msgpack::object(false, zone);
    }

    return msgpack::object(op_map, zone);
  }

  template <typename NodePtr>
  msgpack::object SerializeFieldsGeneric(const NodePtr& node, msgpack::zone& zone) {
    using NodeType = typename NodePtr::element_type;
    auto descriptors = NodeType::GetFieldDescriptors();

    FieldSerializerVisitor visitor(zone, *this);
    return std::apply(
        [&](auto&&... descs) {
          return reflection::FieldIterator<NodeType, FieldSerializerVisitor, decltype(descs)...>::Visit(
              *node, visitor, descs...);
        },
        descriptors);
  }

 private:
  uint64_t next_id_;
  std::unordered_map<const IRNode*, uint64_t> ptr_to_id_;
};

// FieldSerializerVisitor implementation

msgpack::object FieldSerializerVisitor::InitResult() const { return msgpack::object(fields_, zone_); }

template <typename IRNodePtrType>
msgpack::object FieldSerializerVisitor::VisitIRNodeField(const IRNodePtrType& field) {
  return ctx_.SerializeNode(field, zone_);
}

// Overload for std::optional<IRNodePtr>
template <typename IRNodePtrType>
msgpack::object FieldSerializerVisitor::VisitIRNodeField(const std::optional<IRNodePtrType>& field) {
  if (field.has_value() && *field) {
    return ctx_.SerializeNode(*field, zone_);
  } else {
    // Return null object for empty optional
    return msgpack::object();
  }
}

template <typename IRNodePtrType>
msgpack::object FieldSerializerVisitor::VisitIRNodeVectorField(const std::vector<IRNodePtrType>& field) {
  std::vector<msgpack::object> vec;
  vec.reserve(field.size());
  for (const auto& item : field) {
    vec.push_back(ctx_.SerializeNode(item, zone_));
  }
  return msgpack::object(vec, zone_);
}

template <typename KeyType, typename ValueType, typename Compare>
msgpack::object FieldSerializerVisitor::VisitIRNodeMapField(
    const std::map<KeyType, ValueType, Compare>& field) {
  // Serialize map as array of {key, value} pairs
  std::vector<msgpack::object> entries;
  for (const auto& [key, value] : field) {
    std::map<std::string, msgpack::object> entry;
    entry["key"] = ctx_.SerializeOp(key, zone_);
    entry["value"] = ctx_.SerializeNode(value, zone_);
    entries.emplace_back(entry, zone_);
  }
  return msgpack::object(entries, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const int& field) {
  return msgpack::object(field, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const int64_t& field) {
  return msgpack::object(field, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const uint64_t& field) {
  return msgpack::object(field, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const double& field) {
  return msgpack::object(field, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const bool& field) {
  return msgpack::object(field, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::string& field) {
  return msgpack::object(field, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const DataType& field) {
  return ctx_.SerializeDataType(field, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const FunctionType& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const FunctionIRStage& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const HardwareLoopPolicy& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const ForKind& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const InlineLanguage& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const ScopeKind& field) {
  return msgpack::object(ScopeKindToString(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const MemorySpace& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::optional<MemorySpace>& field) {
  if (field.has_value()) {
    return msgpack::object(MemorySpaceToString(*field), zone_);
  }
  return msgpack::object();  // null
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const MemRefScope& field) {
  return msgpack::object(MemRefScopeToString(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const Level& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const Role& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::optional<Level>& field) {
  if (field.has_value()) {
    return msgpack::object(static_cast<uint8_t>(*field), zone_);
  }
  return msgpack::object();  // null
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::optional<Role>& field) {
  if (field.has_value()) {
    return msgpack::object(static_cast<uint8_t>(*field), zone_);
  }
  return msgpack::object();  // null
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const SplitMode& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::vector<int64_t>& field) {
  std::vector<msgpack::object> vec;
  vec.reserve(field.size());
  for (auto v : field) {
    vec.emplace_back(v, zone_);
  }
  return msgpack::object(vec, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::optional<SplitMode>& field) {
  if (field.has_value()) {
    return msgpack::object(static_cast<uint8_t>(*field), zone_);
  }
  return msgpack::object();  // null
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::optional<int>& field) {
  if (field.has_value()) {
    return msgpack::object(*field, zone_);
  }
  return msgpack::object();  // null
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::optional<bool>& field) {
  if (field.has_value()) {
    return msgpack::object(*field, zone_);
  }
  return msgpack::object();  // null
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const ParamDirection& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::vector<ParamDirection>& field) {
  std::vector<msgpack::object> vec;
  vec.reserve(field.size());
  for (const auto& dir : field) {
    vec.emplace_back(static_cast<uint8_t>(dir), zone_);
  }
  return msgpack::object(vec, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const ArgDirection& field) {
  return msgpack::object(static_cast<uint8_t>(field), zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::vector<ArgDirection>& field) {
  std::vector<msgpack::object> vec;
  vec.reserve(field.size());
  for (const auto& dir : field) {
    vec.emplace_back(static_cast<uint8_t>(dir), zone_);
  }
  return msgpack::object(vec, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::vector<std::string>& field) {
  std::vector<msgpack::object> vec;
  vec.reserve(field.size());
  for (const auto& s : field) {
    vec.emplace_back(s, zone_);
  }
  return msgpack::object(vec, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const TypePtr& field) {
  return ctx_.SerializeType(field, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const OpPtr& field) {
  return ctx_.SerializeOp(field, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const Span& field) {
  return ctx_.SerializeSpan(field, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(const std::vector<TypePtr>& field) {
  std::vector<msgpack::object> vec;
  vec.reserve(field.size());
  for (const auto& type : field) {
    vec.push_back(ctx_.SerializeType(type, zone_));
  }
  return msgpack::object(vec, zone_);
}

msgpack::object FieldSerializerVisitor::VisitLeafField(
    const std::vector<std::pair<std::string, std::any>>& kwargs) {
  // Use vector to preserve order (msgpack will serialize as array of [key, value] pairs)
  std::vector<msgpack::object> kwargs_msgs;

  auto make_pair = [this](const std::string& key, const msgpack::object& value) -> msgpack::object {
    std::map<std::string, msgpack::object> pair_map;
    pair_map["key"] = msgpack::object(key, zone_);
    pair_map["value"] = value;
    return msgpack::object(pair_map, zone_);
  };

  for (const auto& [key, value] : kwargs) {
    // Serialize common types
    if (value.type() == typeid(int)) {
      kwargs_msgs.push_back(make_pair(key, VisitLeafField(AnyCast<int>(value, "serializing kwarg: " + key))));
    } else if (value.type() == typeid(bool)) {
      kwargs_msgs.push_back(
          make_pair(key, VisitLeafField(AnyCast<bool>(value, "serializing kwarg: " + key))));
    } else if (value.type() == typeid(std::string)) {
      kwargs_msgs.push_back(
          make_pair(key, VisitLeafField(AnyCast<std::string>(value, "serializing kwarg: " + key))));
    } else if (value.type() == typeid(AccPushEpilogue)) {
      std::map<std::string, msgpack::object> contract;
      contract["type"] = msgpack::object("AccPushEpilogue", zone_);
      contract["value"] = msgpack::object(AnyCast<AccPushEpilogue>(value), zone_);
      kwargs_msgs.push_back(make_pair(key, msgpack::object(contract, zone_)));
    } else if (value.type() == typeid(double)) {
      kwargs_msgs.push_back(
          make_pair(key, VisitLeafField(AnyCast<double>(value, "serializing kwarg: " + key))));
    } else if (value.type() == typeid(float)) {
      kwargs_msgs.push_back(
          make_pair(key, VisitLeafField(AnyCast<float>(value, "serializing kwarg: " + key))));
    } else if (value.type() == typeid(DataType)) {
      kwargs_msgs.push_back(
          make_pair(key, VisitLeafField(AnyCast<DataType>(value, "serializing kwarg: " + key))));
    } else if (value.type() == typeid(MemorySpace)) {
      auto space = AnyCast<MemorySpace>(value, "serializing kwarg: " + key);
      std::map<std::string, msgpack::object> space_map;
      space_map["type"] = msgpack::object("MemorySpace", zone_);
      space_map["value"] = msgpack::object(MemorySpaceToString(space), zone_);
      kwargs_msgs.push_back(make_pair(key, msgpack::object(space_map, zone_)));
    } else if (value.type() == typeid(TensorLayout)) {
      auto layout = AnyCast<TensorLayout>(value, "serializing kwarg: " + key);
      std::map<std::string, msgpack::object> layout_map;
      layout_map["type"] = msgpack::object("TensorLayout", zone_);
      layout_map["value"] = msgpack::object(TensorLayoutToString(layout), zone_);
      kwargs_msgs.push_back(make_pair(key, msgpack::object(layout_map, zone_)));
    } else if (value.type() == typeid(TileLayout)) {
      auto layout = AnyCast<TileLayout>(value, "serializing kwarg: " + key);
      std::map<std::string, msgpack::object> tile_layout_map;
      tile_layout_map["type"] = msgpack::object("TileLayout", zone_);
      tile_layout_map["value"] = msgpack::object(TileLayoutToString(layout), zone_);
      kwargs_msgs.push_back(make_pair(key, msgpack::object(tile_layout_map, zone_)));
    } else if (value.type() == typeid(SimtAxis)) {
      std::map<std::string, msgpack::object> axis_map;
      axis_map["type"] = msgpack::object("SimtAxis", zone_);
      axis_map["value"] = msgpack::object(SimtAxisToString(AnyCast<SimtAxis>(value, key)), zone_);
      kwargs_msgs.push_back(make_pair(key, msgpack::object(axis_map, zone_)));
    } else if (value.type() == typeid(PadValue)) {
      auto pad = AnyCast<PadValue>(value, "serializing kwarg: " + key);
      std::map<std::string, msgpack::object> pad_map;
      pad_map["type"] = msgpack::object("PadValue", zone_);
      switch (pad) {
        case PadValue::null:
          pad_map["value"] = msgpack::object("null", zone_);
          break;
        case PadValue::zero:
          pad_map["value"] = msgpack::object("zero", zone_);
          break;
        case PadValue::max:
          pad_map["value"] = msgpack::object("max", zone_);
          break;
        case PadValue::min:
          pad_map["value"] = msgpack::object("min", zone_);
          break;
      }
      kwargs_msgs.push_back(make_pair(key, msgpack::object(pad_map, zone_)));
    } else if (value.type() == typeid(ArgDirection)) {
      std::map<std::string, msgpack::object> dir_map;
      dir_map["type"] = msgpack::object("ArgDirection", zone_);
      dir_map["value"] = VisitLeafField(AnyCast<ArgDirection>(value, "serializing kwarg: " + key));
      kwargs_msgs.push_back(make_pair(key, msgpack::object(dir_map, zone_)));
    } else if (value.type() == typeid(std::vector<ArgDirection>)) {
      const auto& dirs = AnyCast<std::vector<ArgDirection>>(value, "serializing kwarg: " + key);
      std::map<std::string, msgpack::object> dir_map;
      dir_map["type"] = msgpack::object("ArgDirectionVector", zone_);
      dir_map["value"] = VisitLeafField(dirs);
      kwargs_msgs.push_back(make_pair(key, msgpack::object(dir_map, zone_)));
    } else if (value.type() == typeid(VarPtr)) {
      // Reserved Var-valued scope/call attr (e.g. kAttrTaskIdVar). Serialize the
      // Var through the node-reference machinery so it round-trips by identity —
      // a later attr referencing the same Var (kAttrManualDepEdges) emits a
      // {"ref": id} and resolves back to the same VarPtr on deserialization.
      const auto& var = AnyCast<VarPtr>(value, "serializing kwarg: " + key);
      std::map<std::string, msgpack::object> var_map;
      var_map["type"] = msgpack::object("Var", zone_);
      var_map["value"] = var ? ctx_.SerializeNode(var, zone_) : msgpack::object();
      kwargs_msgs.push_back(make_pair(key, msgpack::object(var_map, zone_)));
    } else if (value.type() == typeid(std::vector<VarPtr>)) {
      // Reserved Var-list scope/call attrs (kAttrManualDepEdges,
      // kAttrArgDirOverrideVars, kAttrDumpVars). Each entry serializes through
      // the same node-reference machinery; a null entry (skipped by codegen)
      // round-trips as a nil placeholder to preserve list positions.
      const auto& vars = AnyCast<std::vector<VarPtr>>(value, "serializing kwarg: " + key);
      std::vector<msgpack::object> var_vec;
      var_vec.reserve(vars.size());
      for (const auto& var : vars) {
        var_vec.push_back(var ? ctx_.SerializeNode(var, zone_) : msgpack::object());
      }
      std::map<std::string, msgpack::object> var_list_map;
      var_list_map["type"] = msgpack::object("VarList", zone_);
      var_list_map["value"] = msgpack::object(var_vec, zone_);
      kwargs_msgs.push_back(make_pair(key, msgpack::object(var_list_map, zone_)));
    } else if (value.type() == typeid(std::vector<int32_t>)) {
      // kAttrArgDirectionOverrides — the no_dep argument-index list the outliner
      // writes onto a synthesised Call (DeriveCallDirections later flips each
      // indicated arg slot to NoDep).
      const auto& idxs = AnyCast<std::vector<int32_t>>(value, "serializing kwarg: " + key);
      std::vector<msgpack::object> idx_vec;
      idx_vec.reserve(idxs.size());
      for (int32_t v : idxs) idx_vec.emplace_back(v, zone_);
      std::map<std::string, msgpack::object> idx_map;
      idx_map["type"] = msgpack::object("Int32Vector", zone_);
      idx_map["value"] = msgpack::object(idx_vec, zone_);
      kwargs_msgs.push_back(make_pair(key, msgpack::object(idx_map, zone_)));
    } else if (value.type() == typeid(std::vector<std::pair<VarPtr, int>>)) {
      // kAttrCachePolicyVars — the (tensor Var, CachePolicy) pairs the DSL parser
      // writes onto a ScopeStmt for `pl.set_cache_policy(t, policy)`. The Var half
      // rides the same node-reference machinery as the Var-list attrs above so it
      // round-trips by identity; the policy half is a plain int.
      const auto& entries = AnyCast<std::vector<std::pair<VarPtr, int>>>(value, "serializing kwarg: " + key);
      std::vector<msgpack::object> entry_vec;
      entry_vec.reserve(entries.size());
      for (const auto& [var, policy] : entries) {
        std::map<std::string, msgpack::object> entry_map;
        entry_map["var"] = var ? ctx_.SerializeNode(var, zone_) : msgpack::object();
        entry_map["policy"] = msgpack::object(policy);
        entry_vec.emplace_back(entry_map, zone_);
      }
      std::map<std::string, msgpack::object> pol_map;
      pol_map["type"] = msgpack::object("VarPolicyList", zone_);
      pol_map["value"] = msgpack::object(entry_vec, zone_);
      kwargs_msgs.push_back(make_pair(key, msgpack::object(pol_map, zone_)));
    } else if (value.type() == typeid(std::vector<std::pair<int32_t, int>>)) {
      // kAttrCachePolicyParams — the (param index, CachePolicy) pairs the outliner
      // writes onto an outlined Function, consumed and erased by
      // ConvertTensorToTileOps. Both halves are plain ints.
      const auto& entries = AnyCast<std::vector<std::pair<int32_t, int>>>(value, "serializing kwarg: " + key);
      std::vector<msgpack::object> entry_vec;
      entry_vec.reserve(entries.size());
      for (const auto& [idx, policy] : entries) {
        std::map<std::string, msgpack::object> entry_map;
        entry_map["index"] = msgpack::object(idx);
        entry_map["policy"] = msgpack::object(policy);
        entry_vec.emplace_back(entry_map, zone_);
      }
      std::map<std::string, msgpack::object> pol_map;
      pol_map["type"] = msgpack::object("IndexPolicyList", zone_);
      pol_map["value"] = msgpack::object(entry_vec, zone_);
      kwargs_msgs.push_back(make_pair(key, msgpack::object(pol_map, zone_)));
    } else if (value.type() == typeid(ExprPtr)) {
      // Reserved Expr-valued attr (e.g. kAttrWorker, the distributed
      // device-placement expression). Serialize through the node-reference
      // machinery, like the Var-valued attrs above.
      const auto& expr = AnyCast<ExprPtr>(value, "serializing kwarg: " + key);
      std::map<std::string, msgpack::object> expr_map;
      expr_map["type"] = msgpack::object("Expr", zone_);
      expr_map["value"] = expr ? ctx_.SerializeNode(expr, zone_) : msgpack::object();
      kwargs_msgs.push_back(make_pair(key, msgpack::object(expr_map, zone_)));
    } else {
      throw TypeError("Invalid kwarg type for key: " + key +
                      ", expected int, bool, std::string, double, float, DataType, MemorySpace, "
                      "TensorLayout, TileLayout, PadValue, ArgDirection, std::vector<ArgDirection>, "
                      "std::vector<int32_t>, VarPtr, std::vector<VarPtr>, "
                      "std::vector<std::pair<VarPtr, int>>, "
                      "std::vector<std::pair<int32_t, int>>, or ExprPtr, but got " +
                      DemangleTypeName(value.type().name()));
    }
  }

  return msgpack::object(kwargs_msgs, zone_);
}

template <typename Desc>
void FieldSerializerVisitor::CombineResult(result_type& acc, result_type field_result, const Desc& desc) {
  fields_[desc.name] = field_result;
  acc = msgpack::object(fields_, zone_);
}

// IRSerializer implementation

IRSerializer::IRSerializer() : impl_(std::make_unique<Impl>()) {}

IRSerializer::~IRSerializer() = default;

std::vector<uint8_t> IRSerializer::Serialize(const IRNodePtr& node) { return impl_->Serialize(node); }

// Public API functions

std::vector<uint8_t> Serialize(const IRNodePtr& node) {
  IRSerializer serializer;
  return serializer.Serialize(node);
}

void SerializeToFile(const IRNodePtr& node, const std::string& path) {
  auto data = Serialize(node);
  std::ofstream file(path, std::ios::binary);
  CHECK(file) << "Failed to open file for writing: " + path;
  file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  CHECK(file) << "Failed to write to file: " + path;
}

}  // namespace serialization
}  // namespace ir
}  // namespace pypto
