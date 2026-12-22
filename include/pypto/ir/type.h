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

#ifndef PYPTO_IR_TYPE_H_
#define PYPTO_IR_TYPE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/core.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/reflection/field_traits.h"
#include "pypto/ir/span.h"

namespace pypto {
namespace ir {

// Forward declarations
class Expr;
using ExprPtr = std::shared_ptr<const Expr>;

class MemRef;
using MemRefPtr = std::shared_ptr<const MemRef>;

class WindowBuffer;
using WindowBufferPtr = std::shared_ptr<const WindowBuffer>;

/**
 * @brief Base class for type representations in the IR
 *
 * Types represent the structure and properties of values in the IR.
 * All types are immutable.
 */
class Type {
 public:
  virtual ~Type() = default;

  /**
   * @brief Get the Kind of this type
   *
   * @return The ObjectKind enum value identifying the concrete type
   */
  [[nodiscard]] virtual ObjectKind GetKind() const = 0;

  /**
   * @brief Get the type name of this type
   *
   * @return Human-readable type name (e.g., "ScalarType", "TensorType")
   */
  [[nodiscard]] virtual std::string TypeName() const { return "Type"; }

  static constexpr auto GetFieldDescriptors() { return std::make_tuple(); }
};

using TypePtr = std::shared_ptr<const Type>;

/**
 * @brief Unknown type representation
 *
 * Represents an unknown or unspecified type.
 * Used as the default type for expressions when type information is not available.
 */
class UnknownType : public Type {
 public:
  /**
   * @brief Create an unknown type
   */
  UnknownType() = default;

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::UnknownType; }
  [[nodiscard]] std::string TypeName() const override { return "UnknownType"; }

  static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using UnknownTypePtr = std::shared_ptr<const UnknownType>;

/**
 * @brief Get a shared pointer to the singleton UnknownType instance
 *
 * @return Shared pointer to UnknownType
 */
inline UnknownTypePtr GetUnknownType() {
  static const auto unknown_type = std::make_shared<UnknownType>();
  return unknown_type;
}

/**
 * @brief Known absence of an SSA result
 *
 * Unlike UnknownType, this type does not stand for an unresolved value. It is
 * the result type of statement-only operations, and cannot describe a value
 * bound by an assignment, passed as an operand, or yielded by control flow.
 */
class VoidType : public Type {
 public:
  VoidType() = default;

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::VoidType; }
  [[nodiscard]] std::string TypeName() const override { return "VoidType"; }

  static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using VoidTypePtr = std::shared_ptr<const VoidType>;

/** @brief Get the shared singleton representing a known absence of results. */
inline VoidTypePtr GetVoidType() {
  static const auto void_type = std::make_shared<VoidType>();
  return void_type;
}

namespace detail {

/// Reject a known absence of values at a value-bearing type position.
/// UnknownType and existing null handling are deliberately unchanged.
void CheckValueType(const TypePtr& type, const Span& span, const char* context);

}  // namespace detail

/**
 * @brief Scalar type representation
 *
 * Represents a scalar value type with a data type.
 */
class ScalarType : public Type {
 public:
  DataType dtype_;

  /**
   * @brief Create a scalar type
   *
   * @param dtype Data type
   */
  explicit ScalarType(DataType dtype) : dtype_(dtype) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ScalarType; }
  [[nodiscard]] std::string TypeName() const override { return "ScalarType"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Type::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&ScalarType::dtype_, "dtype")));
  }
};

using ScalarTypePtr = std::shared_ptr<const ScalarType>;

enum class RegKind : uint8_t { VecReg = 0, MaskReg = 1, UReg = 2 };

/**
 * @brief Register value descriptor, independent of addressable tile storage.
 *
 * VecReg and MaskReg have one static logical lane dimension and an element
 * dtype. UReg carries linear, region-local squeeze-store alignment state
 * without a lane dimension or element dtype.
 */
class RegType : public Type {
 public:
  RegType(int64_t shape, DataType dtype, RegKind kind);
  [[nodiscard]] static std::shared_ptr<const RegType> GetUReg();

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::RegType; }
  [[nodiscard]] std::string TypeName() const override { return "RegType"; }
  [[nodiscard]] int64_t GetShape() const;
  [[nodiscard]] int64_t GetLanes() const { return GetShape(); }
  [[nodiscard]] DataType GetDType() const;
  [[nodiscard]] RegKind GetRegKind() const { return kind_; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Type::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&RegType::shape_, "shape"),
                                          reflection::UsualField(&RegType::dtype_, "dtype"),
                                          reflection::UsualField(&RegType::kind_, "kind")));
  }

 private:
  RegType() : kind_(RegKind::UReg) {}

  std::optional<int64_t> shape_;
  std::optional<DataType> dtype_;
  RegKind kind_;
};

using RegTypePtr = std::shared_ptr<const RegType>;

inline bool IsVecRegType(const TypePtr& type) {
  return type && type->GetKind() == ObjectKind::RegType &&
         std::static_pointer_cast<const RegType>(type)->GetRegKind() == RegKind::VecReg;
}
inline bool IsMaskRegType(const TypePtr& type) {
  return type && type->GetKind() == ObjectKind::RegType &&
         std::static_pointer_cast<const RegType>(type)->GetRegKind() == RegKind::MaskReg;
}

inline bool IsURegType(const TypePtr& type) {
  return type && type->GetKind() == ObjectKind::RegType &&
         std::static_pointer_cast<const RegType>(type)->GetRegKind() == RegKind::UReg;
}

/**
 * @brief Tensor layout enumeration
 *
 * Defines the available tensor layout types:
 * - ND: ND layout
 * - DN: DN layout
 * - NZ: NZ layout
 */
enum class TensorLayout {
  ND,       ///< ND layout
  DN,       ///< DN layout
  NZ,       ///< NZ layout
  MX_A_ZZ,  ///< MX Left/A scale GM pack (ZZ)
  MX_B_NN,  ///< MX Right/B scale GM pack (NN)
  MX_A_ND,  ///< Row-major MX Left/A scales; TLOAD converts ND to L1 ZZ
  NCHW,
  NHWC,
  NCDHW,
  NC1HWC0,
  MX_B_DN  ///< Column-major GM source for A5 BDN2NN scale loads
};

inline bool IsConvTensorLayout(TensorLayout layout) {
  return layout == TensorLayout::NCHW || layout == TensorLayout::NHWC || layout == TensorLayout::NCDHW ||
         layout == TensorLayout::NC1HWC0;
}

/** True when layout selects the MX scale GM load path (TLoadMxCube*). */
inline bool IsMxTensorLayout(TensorLayout layout) {
  return layout == TensorLayout::MX_A_ZZ || layout == TensorLayout::MX_B_NN ||
         layout == TensorLayout::MX_A_ND || layout == TensorLayout::MX_B_DN;
}

/**
 * @brief Convert TensorLayout enum to string
 *
 * @param layout Tensor layout enum value
 * @return String representation
 */
std::string TensorLayoutToString(TensorLayout layout);

/**
 * @brief Convert string to TensorLayout enum
 *
 * @param str String representation of tensor layout
 * @return Corresponding TensorLayout enum value
 * @throws TypeError if the string does not match any known layout
 */
TensorLayout StringToTensorLayout(const std::string& str);

/**
 * @brief Pad mode enumeration (shared by TileView and TensorView)
 *
 * Defines the padding mode applied when a tile/tensor view access falls
 * outside `valid_shape` but still within the physical shape:
 * - null: No padding
 * - zero: Pad with zero
 * - max: Pad with maximum value of the element type
 * - min: Pad with minimum value of the element type
 */
enum class PadValue {
  null,  ///< No padding
  zero,  ///< Zero padding
  max,   ///< Max value padding
  min    ///< Min value padding
};

/**
 * @brief Tensor view representation
 *
 * Represents the view information for a tensor, including stride, layout,
 * valid_shape, and pad mode. The shape is stored in TensorType itself.
 */
struct TensorView {
  std::vector<ExprPtr> stride;  ///< Stride for each dimension
  TensorLayout layout;          ///< Tensor layout type
  std::vector<ExprPtr>
      valid_shape;                ///< Valid shape for each dimension (optional, empty means use full shape)
  PadValue pad = PadValue::null;  ///< Pad mode for accesses outside valid_shape but within shape
  std::optional<int64_t> c0;      ///< NZ column block width; default inferred from dtype

  /**
   * @brief Default constructor with ND layout and empty stride/valid_shape
   */
  TensorView() : layout(TensorLayout::ND) {}

  /**
   * @brief Constructor with all parameters
   *
   * @param stride Stride for each dimension
   * @param layout Tensor layout type
   * @param valid_shape Valid shape for each dimension (optional, defaults to empty)
   * @param pad Pad mode (optional, defaults to PadValue::null)
   */
  TensorView(std::vector<ExprPtr> stride, TensorLayout layout, std::vector<ExprPtr> valid_shape = {},
             PadValue pad = PadValue::null, std::optional<int64_t> c0 = std::nullopt);

  /**
   * @brief Constructor with integer stride and valid_shape (auto-converted to ConstInt)
   *
   * @param stride Stride for each dimension (int64, converted to ConstInt with INDEX dtype)
   * @param layout Tensor layout type
   * @param valid_shape Valid shape for each dimension (int64, defaults to empty)
   * @param pad Pad mode (optional, defaults to PadValue::null)
   */
  TensorView(const std::vector<int64_t>& stride, TensorLayout layout,
             const std::vector<int64_t>& valid_shape = {}, PadValue pad = PadValue::null,
             std::optional<int64_t> c0 = std::nullopt);

  /**
   * @brief Get field descriptors for reflection-based visitation
   *
   * @return Tuple of field descriptors
   */
  static constexpr auto GetFieldDescriptors() {
    return std::make_tuple(reflection::UsualField(&TensorView::stride, "stride"),
                           reflection::UsualField(&TensorView::layout, "layout"),
                           reflection::UsualField(&TensorView::valid_shape, "valid_shape"),
                           reflection::UsualField(&TensorView::pad, "pad"),
                           reflection::UsualField(&TensorView::c0, "c0"));
  }
};

/**
 * @brief Tile layout enumeration
 *
 * Shared by blayout and slayout fields in TileView:
 * - none_box: No layout constraint
 * - row_major: Row-major layout
 * - col_major: Column-major layout
 */
enum class TileLayout {
  none_box,   ///< No layout constraint
  row_major,  ///< Row-major layout
  col_major   ///< Column-major layout
};

/**
 * @brief Convert TileLayout enum to string
 */
std::string TileLayoutToString(TileLayout layout);

/**
 * @brief Convert string to TileLayout enum
 */
TileLayout StringToTileLayout(const std::string& str);

/**
 * @brief Tile compact-mode enumeration
 *
 * Controls how partial boxed tiles are packed by layout-changing operations:
 * - null: Use the ordinary physical-tile layout
 * - normal: Pack only the valid region for a boundary tile
 * - row_plus_one: Add one physical row per Vec NZ panel
 */
enum class CompactMode {
  null,          ///< Ordinary non-compact layout
  normal,        ///< Compact valid-region layout
  row_plus_one,  ///< Padded Vec NZ panel pitch
};

/**
 * @brief Convert CompactMode enum to string
 */
std::string CompactModeToString(CompactMode mode);

/**
 * @brief Convert string to CompactMode enum
 */
CompactMode StringToCompactMode(const std::string& str);

/**
 * @brief Convert a serialized PadValue spelling to its enum value.
 *
 * Returns nullopt for an unknown spelling so each deserializer can keep its
 * own error message and exception class.
 */
std::optional<PadValue> TryStringToPadValue(const std::string& str);

/**
 * @brief Physical descriptor of an explicit on-chip buffer reference
 *
 * A BufferType describes mutable storage referenced by an immutable SSA value.
 * It is deliberately independent of ShapedType: there is no MemRef binding,
 * storage address, or runtime expression in the descriptor. Allocation and
 * view operations supply ownership, addresses, offsets, and runtime valid
 * extents as ordinary operands.
 *
 * Physical shape is currently static and measured in elements of dtype.
 * Each valid_shape entry is either a static extent or -1 for a runtime extent;
 * an omitted valid_shape is normalized to the physical shape. Layout and
 * packing constraints specific to a target belong to buffer op verification.
 */
class BufferType : public Type {
 public:
  std::vector<int64_t> shape_;        ///< Positive static physical extents
  DataType dtype_;                    ///< Element type, including sub-byte packing
  MemorySpace memory_space_;          ///< Resolved on-chip tile memory space
  std::vector<int64_t> valid_shape_;  ///< Static extents, or -1 for dynamic valid state
  TileLayout blayout_;                ///< Resolved block layout
  TileLayout slayout_;                ///< Scatter layout
  uint64_t fractal_;                  ///< Fractal size in bytes
  PadValue pad_;                      ///< Padding interpretation
  CompactMode compact_;               ///< Partial-tile compact mode

  BufferType(std::vector<int64_t> shape, DataType dtype, MemorySpace memory_space,
             std::vector<int64_t> valid_shape = {}, TileLayout blayout = TileLayout::row_major,
             TileLayout slayout = TileLayout::none_box, uint64_t fractal = 512, PadValue pad = PadValue::null,
             CompactMode compact = CompactMode::null);

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::BufferType; }
  [[nodiscard]] std::string TypeName() const override { return "BufferType"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Type::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&BufferType::shape_, "shape"),
                                          reflection::UsualField(&BufferType::dtype_, "dtype"),
                                          reflection::UsualField(&BufferType::memory_space_, "memory_space"),
                                          reflection::UsualField(&BufferType::valid_shape_, "valid_shape"),
                                          reflection::UsualField(&BufferType::blayout_, "blayout"),
                                          reflection::UsualField(&BufferType::slayout_, "slayout"),
                                          reflection::UsualField(&BufferType::fractal_, "fractal"),
                                          reflection::UsualField(&BufferType::pad_, "pad"),
                                          reflection::UsualField(&BufferType::compact_, "compact")));
  }
};

using BufferTypePtr = std::shared_ptr<const BufferType>;

/**
 * @brief Descriptor of an explicit multi-slot buffer allocation
 *
 * Every slot has the same immutable BufferType. Selecting a slot produces a
 * BufferType reference; the slot index is an operation operand, not type state.
 */
class MultiBufferType : public Type {
 public:
  BufferTypePtr element_type_;  ///< Physical descriptor shared by every slot
  int64_t slot_count_;          ///< Positive number of slots

  MultiBufferType(BufferTypePtr element_type, int64_t slot_count);

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::MultiBufferType; }
  [[nodiscard]] std::string TypeName() const override { return "MultiBufferType"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(
        Type::GetFieldDescriptors(),
        std::make_tuple(reflection::UsualField(&MultiBufferType::element_type_, "element_type"),
                        reflection::UsualField(&MultiBufferType::slot_count_, "slot_count")));
  }
};

using MultiBufferTypePtr = std::shared_ptr<const MultiBufferType>;

/**
 * @brief Tile view representation
 *
 * Represents the view information for a tile, including valid shape,
 * stride, start offset, block layout, scatter layout, fractal size,
 * pad mode, and compact mode. This is used by TileType to track how a tile views
 * its underlying memory.
 *
 * @note `fractal` is a size **in bytes**, not an element count. In a boxed
 *       (NZ/ZN) layout the inner box is `M0 = 16` rows by
 *       `fractal / dtype_bytes / M0` columns, so the same byte value describes
 *       a different element geometry per dtype — see the `box_cols`
 *       computation in `src/backend/ascend/pto_ops_datamove.cpp`. The two
 *       matmul-path values are both 16x16 boxes: `512` (Mat/Left/Right
 *       operand, 16x16 FP16) and `1024` (Acc accumulator, 16x16 FP32/INT32).
 *       MX scale tiles (LeftScale/RightScale) instead carry `kMXScaleFractal`
 *       = 32, the MX block size of one shared exponent per 32 elements; the
 *       scale dtype is 1 byte, so bytes and elements coincide there.
 */
struct TileView {
  std::vector<ExprPtr> valid_shape;            ///< Valid shape dimensions
  std::vector<ExprPtr> stride;                 ///< Stride for each dimension
  ExprPtr start_offset;                        ///< Starting offset
  TileLayout blayout = TileLayout::row_major;  ///< Block layout
  TileLayout slayout = TileLayout::none_box;   ///< Scatter layout
  uint64_t fractal = 512;                      ///< Fractal size in bytes (not elements)
  PadValue pad = PadValue::null;               ///< Pad mode
  CompactMode compact = CompactMode::null;     ///< Partial-tile compact mode

  /**
   * @brief Default constructor for aggregate initialization
   */
  TileView() = default;

  /**
   * @brief Constructor with all parameters
   *
   * @param valid_shape Valid shape dimensions
   * @param stride Stride for each dimension
   * @param start_offset Starting offset
   * @param blayout Block layout
   * @param slayout Scatter layout
   * @param fractal Fractal size in bytes (not elements)
   * @param pad Pad mode
   * @param compact Partial-tile compact mode
   */
  TileView(std::vector<ExprPtr> valid_shape, std::vector<ExprPtr> stride, ExprPtr start_offset,
           TileLayout blayout = TileLayout::row_major, TileLayout slayout = TileLayout::none_box,
           uint64_t fractal = 512, PadValue pad = PadValue::null, CompactMode compact = CompactMode::null);

  /**
   * @brief Constructor with integer valid_shape and stride (auto-converted to ConstInt)
   *
   * @param valid_shape Valid shape dimensions (int64, converted to ConstInt with INDEX dtype)
   * @param stride Stride for each dimension (int64, converted to ConstInt with INDEX dtype)
   * @param start_offset Starting offset
   * @param blayout Block layout
   * @param slayout Scatter layout
   * @param fractal Fractal size in bytes (not elements)
   * @param pad Pad mode
   * @param compact Partial-tile compact mode
   */
  TileView(const std::vector<int64_t>& valid_shape, const std::vector<int64_t>& stride, ExprPtr start_offset,
           TileLayout blayout = TileLayout::row_major, TileLayout slayout = TileLayout::none_box,
           uint64_t fractal = 512, PadValue pad = PadValue::null, CompactMode compact = CompactMode::null);

  /**
   * @brief Get field descriptors for reflection-based visitation
   *
   * @return Tuple of field descriptors
   */
  static constexpr auto GetFieldDescriptors() {
    return std::make_tuple(reflection::UsualField(&TileView::valid_shape, "valid_shape"),
                           reflection::UsualField(&TileView::stride, "stride"),
                           reflection::UsualField(&TileView::start_offset, "start_offset"),
                           reflection::UsualField(&TileView::blayout, "blayout"),
                           reflection::UsualField(&TileView::slayout, "slayout"),
                           reflection::UsualField(&TileView::fractal, "fractal"),
                           reflection::UsualField(&TileView::pad, "pad"),
                           reflection::UsualField(&TileView::compact, "compact"));
  }
};

bool operator==(const TileView& lhs, const TileView& rhs);
bool operator!=(const TileView& lhs, const TileView& rhs);

/**
 * @brief Hash a TileView consistently with operator==
 *
 * For each ExprPtr field, mirrors AreExprsEqual's identity rule: ConstInt nodes
 * hash by integer value (matching the value carve-out), binary ops hash
 * structurally (kind + operands), all other expressions hash by pointer
 * identity (matching shared_ptr equality). Other fields hash by value. The
 * contract is: lhs == rhs implies Hash(lhs) == Hash(rhs).
 */
size_t Hash(const TileView& tv);

/**
 * @brief Base class for shaped types (tensors and tiles)
 *
 * Represents types that have shape dimensions and optional memory references.
 * Both TensorType and TileType inherit from this class.
 */
class ShapedType : public Type {
 public:
  DataType dtype_;                   ///< Element data type
  std::vector<ExprPtr> shape_;       ///< Shape dimensions (symbolic or constant)
  std::optional<MemRefPtr> memref_;  ///< Optional memory reference (shared pointer)

  /**
   * @brief Create a shaped type without memory reference
   *
   * @param dtype Element data type
   * @param shape Shape dimensions
   */
  ShapedType(DataType dtype, std::vector<ExprPtr> shape);

  /**
   * @brief Create a shaped type with constant shape
   *
   * @param dtype Element data type
   * @param shape Shape dimensions
   */
  ShapedType(DataType dtype, const std::vector<int64_t>& shape, std::optional<MemRefPtr> memref);

  /**
   * @brief Create a shaped type with memory reference (shared_ptr)
   *
   * @param dtype Element data type
   * @param shape Shape dimensions
   * @param memref Memory reference (shared pointer)
   */
  ShapedType(DataType dtype, std::vector<ExprPtr> shape, MemRefPtr memref);

  /**
   * @brief Create a shaped type with optional memory reference (shared_ptr)
   *
   * @param dtype Element data type
   * @param shape Shape dimensions
   * @param memref Optional memory reference (shared pointer)
   */
  ShapedType(DataType dtype, std::vector<ExprPtr> shape, std::optional<MemRefPtr> memref);

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ShapedType; }
  [[nodiscard]] std::string TypeName() const override { return "ShapedType"; }
  [[nodiscard]] virtual std::optional<MemorySpace> GetMemorySpace() const { return std::nullopt; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Type::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&ShapedType::dtype_, "dtype"),
                                          reflection::UsualField(&ShapedType::shape_, "shape"),
                                          reflection::UsualField(&ShapedType::memref_, "memref")));
  }
};

using ShapedTypePtr = std::shared_ptr<const ShapedType>;

/**
 * @brief Tensor type representation
 *
 * Represents a tensor type with a data type and shape dimensions.
 */
class TensorType : public ShapedType {
 public:
  std::optional<TensorView> tensor_view_;  ///< Optional tensor view information

  /**
   * @brief Create a tensor type without memory reference or tensor view
   *
   * @param shape Shape dimensions
   * @param dtype Element data type
   */
  TensorType(std::vector<ExprPtr> shape, DataType dtype)
      : ShapedType(dtype, std::move(shape)), tensor_view_(std::nullopt) {}

  /**
   * @brief Create a tensor type with memory reference (shared_ptr)
   *
   * @param shape Shape dimensions
   * @param dtype Element data type
   * @param memref Memory reference (shared pointer)
   */
  TensorType(std::vector<ExprPtr> shape, DataType dtype, MemRefPtr memref)
      : ShapedType(dtype, std::move(shape), std::move(memref)), tensor_view_(std::nullopt) {}

  /**
   * @brief Create a tensor type with constant shape
   *
   * @param shape Shape dimensions
   * @param dtype Element data type
   * @param memref Optional memory reference (shared pointer)
   */
  TensorType(const std::vector<int64_t>& shape, DataType dtype, std::optional<MemRefPtr> memref)
      : ShapedType(dtype, shape, std::move(memref)), tensor_view_(std::nullopt) {}

  /**
   * @brief Create a tensor type with optional memory reference (shared_ptr)
   *
   * @param shape Shape dimensions
   * @param dtype Element data type
   * @param memref Optional memory reference (shared pointer)
   */
  TensorType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref)
      : ShapedType(dtype, std::move(shape), std::move(memref)), tensor_view_(std::nullopt) {}

  /**
   * @brief Create a tensor type with optional memory reference and tensor view (shared_ptr)
   *
   * @param shape Shape dimensions
   * @param dtype Element data type
   * @param memref Optional memory reference (shared pointer)
   * @param tensor_view Tensor view information
   */
  TensorType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref,
             std::optional<TensorView> tensor_view);

  /**
   * @brief Create a tensor type with constant shape and tensor view
   *
   * @param shape Shape dimensions
   * @param dtype Element data type
   * @param memref Optional memory reference (shared pointer)
   * @param tensor_view Optional tensor view information
   */
  TensorType(const std::vector<int64_t>& shape, DataType dtype, std::optional<MemRefPtr> memref,
             std::optional<TensorView> tensor_view);

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::TensorType; }
  [[nodiscard]] std::string TypeName() const override { return "TensorType"; }
  [[nodiscard]] std::optional<MemorySpace> GetMemorySpace() const override { return MemorySpace::DDR; }

  /// Returns true when this tensor uses DN (data-normal / transposed) layout.
  [[nodiscard]] bool IsDNLayout() const {
    return tensor_view_.has_value() && tensor_view_->layout == TensorLayout::DN;
  }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(ShapedType::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&TensorType::tensor_view_, "tensor_view")));
  }
};

using TensorTypePtr = std::shared_ptr<const TensorType>;

/**
 * @brief Distributed tensor type — a per-rank slice of a HCCL window buffer carved by a CommDomainScopeStmt.
 *
 * Subclass of :class:`TensorType` with a distinct ``ObjectKind`` so that
 * verifiers can reject plain ``TensorType`` arguments to cross-rank ops
 * (``pld.tile.remote_load`` / ``pld.system.notify`` / ``pld.system.wait``).
 *
 * Note ``As<TensorType>`` does NOT match ``DistributedTensorType`` (precise
 * ObjectKind match). This is intentional — the cross-rank ops use
 * ``As<DistributedTensorType>`` to enforce that only window-bound tensors flow
 * through them.
 */
class DistributedTensorType : public TensorType {
 public:
  /// Optional back-reference to the :class:`WindowBuffer` whose allocation this
  /// tensor is a view of. Populated by ``MaterializeCommDomainScopes``;
  /// ``std::nullopt`` for user-declared parameter annotations like
  /// ``pld.DistributedTensor[[shape], dtype]``. Two DistributedTensorTypes with
  /// the same shape / dtype but different ``window_buffer_`` values are
  /// structurally distinct, so passes can tell apart slices of different
  /// HCCL window buffer carved by a CommDomainScopeStmt.
  std::optional<WindowBufferPtr> window_buffer_;

  DistributedTensorType(std::vector<ExprPtr> shape, DataType dtype)
      : TensorType(std::move(shape), dtype), window_buffer_(std::nullopt) {}

  DistributedTensorType(std::vector<ExprPtr> shape, DataType dtype, MemRefPtr memref)
      : TensorType(std::move(shape), dtype, std::move(memref)), window_buffer_(std::nullopt) {}

  DistributedTensorType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref)
      : TensorType(std::move(shape), dtype, std::move(memref)), window_buffer_(std::nullopt) {}

  DistributedTensorType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref,
                        std::optional<TensorView> tensor_view)
      : TensorType(std::move(shape), dtype, std::move(memref), std::move(tensor_view)),
        window_buffer_(std::nullopt) {}

  DistributedTensorType(const std::vector<int64_t>& shape, DataType dtype)
      : TensorType(shape, dtype, std::nullopt), window_buffer_(std::nullopt) {}

  DistributedTensorType(const std::vector<int64_t>& shape, DataType dtype, std::optional<MemRefPtr> memref)
      : TensorType(shape, dtype, std::move(memref)), window_buffer_(std::nullopt) {}

  DistributedTensorType(const std::vector<int64_t>& shape, DataType dtype, std::optional<MemRefPtr> memref,
                        std::optional<TensorView> tensor_view)
      : TensorType(shape, dtype, std::move(memref), std::move(tensor_view)), window_buffer_(std::nullopt) {}

  /// Construct a DistributedTensorType produced by ``pld.tensor.window``: the result
  /// is paired with the originating :class:`WindowBuffer` so passes can recover
  /// the comm-group / slot identity later.
  DistributedTensorType(std::vector<ExprPtr> shape, DataType dtype, WindowBufferPtr window_buffer)
      : TensorType(std::move(shape), dtype), window_buffer_(std::move(window_buffer)) {}

  /// Full-fields constructor used by deserialization to faithfully restore
  /// every optional field (memref, tensor_view, window_buffer) in one shot.
  DistributedTensorType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref,
                        std::optional<TensorView> tensor_view, std::optional<WindowBufferPtr> window_buffer)
      : TensorType(std::move(shape), dtype, std::move(memref), std::move(tensor_view)),
        window_buffer_(std::move(window_buffer)) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::DistributedTensorType; }
  [[nodiscard]] std::string TypeName() const override { return "DistributedTensorType"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(
        TensorType::GetFieldDescriptors(),
        std::make_tuple(reflection::UsualField(&DistributedTensorType::window_buffer_, "window_buffer")));
  }
};

using DistributedTensorTypePtr = std::shared_ptr<const DistributedTensorType>;

/**
 * @brief Tile type representation
 *
 * Represents a tile type (multi-dimensional tensor).
 * Tiles are used for hardware-optimized operations on multi-dimensional data structures.
 * Note: Code generation currently only supports up to 2D tiles.
 */
class TileType : public ShapedType {
 public:
  std::optional<TileView> tile_view_;        ///< Optional tile view information
  std::optional<MemorySpace> memory_space_;  ///< Optional tile memory space; required when memref_ is present

  TileType(const std::vector<int64_t>& shape, DataType dtype, std::optional<MemRefPtr> memref = std::nullopt,
           std::optional<TileView> tile_view = std::nullopt,
           std::optional<MemorySpace> memory_space = std::nullopt);

  TileType(std::vector<ExprPtr> shape, DataType dtype, std::optional<MemRefPtr> memref = std::nullopt,
           std::optional<TileView> tile_view = std::nullopt,
           std::optional<MemorySpace> memory_space = std::nullopt);

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::TileType; }
  [[nodiscard]] std::string TypeName() const override { return "TileType"; }
  [[nodiscard]] std::optional<MemorySpace> GetMemorySpace() const override;

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(ShapedType::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&TileType::tile_view_, "tile_view"),
                                          reflection::UsualField(&TileType::memory_space_, "memory_space")));
  }

 private:
  static std::optional<MemorySpace> ValidateMemorySpace(const std::optional<MemRefPtr>& memref,
                                                        std::optional<MemorySpace> memory_space);
};

using TileTypePtr = std::shared_ptr<const TileType>;

/**
 * @brief Array type representation
 *
 * Represents a small fixed-size homogeneous 1-D array that lives on the
 * on-core scalar register file / C stack (memory space ScalarLocal). All
 * elements share the same scalar dtype. Distinct from TensorType (which
 * lowers to GM/DDR pointers) and TileType (which is vector or cube hardware
 * state).
 *
 * Writes are SSA-functional: `array.update_element(arr, i, v)` returns a new
 * SSA value of ArrayType representing "arr with element i set to v" — no
 * in-place mutation in the IR. Codegen lowers a chain of update_element
 * Calls back to in-place C-stack mutation when the dataflow allows.
 *
 * v1 constraints:
 *  - Element dtype must be an integer type (signed or unsigned, or BOOL).
 *  - Shape is exactly rank-1; the single extent must be a compile-time ConstInt.
 *  - Never carries a MemRef (memref_ is always nullopt) — codegen lowers
 *    create/get_element/update_element directly to a C-stack array.
 *
 * An ArrayType value may be created and used inside any function/region
 * (orchestration or incore), but cannot cross function boundaries — see the
 * ArrayNotEscapedVerifier for the rule.
 */
class ArrayType : public ShapedType {
 public:
  /**
   * @brief Create an array type with a ConstInt extent.
   *
   * @param dtype Element data type (must be integer).
   * @param extent Number of elements (must be a ConstInt).
   */
  ArrayType(DataType dtype, ExprPtr extent);

  /**
   * @brief Create an array type with a literal int extent.
   *
   * @param dtype Element data type (must be integer).
   * @param extent Number of elements.
   */
  ArrayType(DataType dtype, int64_t extent);

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ArrayType; }
  [[nodiscard]] std::string TypeName() const override { return "ArrayType"; }
  [[nodiscard]] std::optional<MemorySpace> GetMemorySpace() const override {
    return MemorySpace::ScalarLocal;
  }

  /// Single-axis extent. Always a ConstInt — validated in constructor.
  [[nodiscard]] ExprPtr extent() const { return shape_.at(0); }

  static constexpr auto GetFieldDescriptors() { return ShapedType::GetFieldDescriptors(); }
};

using ArrayTypePtr = std::shared_ptr<const ArrayType>;

/// Fixed collection of HOST tensor references. The container has no common
/// MemRef or leading dimension. Selection preserves each binding's storage.
class TensorArrayType : public Type {
 public:
  TensorArrayType(int64_t extent, TensorTypePtr element_type);

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::TensorArrayType; }
  [[nodiscard]] std::string TypeName() const override { return "TensorArrayType"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(
        Type::GetFieldDescriptors(),
        std::make_tuple(reflection::UsualField(&TensorArrayType::extent_, "extent"),
                        reflection::UsualField(&TensorArrayType::element_type_, "element_type")));
  }

  int64_t extent_;
  TensorTypePtr element_type_;
};

using TensorArrayTypePtr = std::shared_ptr<const TensorArrayType>;

/**
 * @brief Tuple type representation
 *
 * Represents a tuple type containing multiple types.
 * Tuples are used for multiple return values and structured data.
 */
class TupleType : public Type {
 public:
  std::vector<TypePtr> types_;  // Types in the tuple

  /**
   * @brief Create a tuple type
   *
   * @param types List of types in the tuple
   */
  explicit TupleType(std::vector<TypePtr> types);

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::TupleType; }
  [[nodiscard]] std::string TypeName() const override { return "TupleType"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Type::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&TupleType::types_, "types")));
  }
};

using TupleTypePtr = std::shared_ptr<const TupleType>;

/**
 * @brief Memory reference type representation
 *
 * Represents a memory reference type for shaped data (tensors and tiles).
 * Used as the type for MemRef variables.
 */
class MemRefType : public Type {
 public:
  /**
   * @brief Create a memory reference type
   */
  MemRefType() = default;

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::MemRefType; }
  [[nodiscard]] std::string TypeName() const override { return "MemRefType"; }

  static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using MemRefTypePtr = std::shared_ptr<const MemRefType>;

/**
 * @brief Get a shared pointer to the singleton MemRefType instance
 *
 * @return Shared pointer to MemRefType
 */
inline MemRefTypePtr GetMemRefType() {
  static const auto memref_type = std::make_shared<MemRefType>();
  return memref_type;
}

/**
 * @brief Pointer type for base allocation identity tokens
 *
 * Represents the type of variables returned by tile.alloc / tensor.alloc.
 * A Ptr variable is the allocation identity token that MemRefs reference
 * via their base_ field.
 */
class PtrType : public Type {
 public:
  PtrType() = default;

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::PtrType; }
  [[nodiscard]] std::string TypeName() const override { return "Ptr"; }

  static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using PtrTypePtr = std::shared_ptr<const PtrType>;

/**
 * @brief Get a shared pointer to the singleton PtrType instance
 *
 * @return Shared pointer to PtrType
 */
inline PtrTypePtr GetPtrType() {
  static const auto ptr_type = std::make_shared<PtrType>();
  return ptr_type;
}

/**
 * @brief Singleton marker type for ``pld.tensor.alloc_window_buffer`` results.
 *
 * Carries no per-instance fields; all allocation metadata (size, host-staging
 * flags, etc.) lives on the :class:`WindowBuffer` Var subclass that the alloc
 * op binds. Cross-rank op verifiers dispatch on this marker
 * (``As<WindowBufferType>``) to reject non-window arguments.
 */
class WindowBufferType : public Type {
 public:
  WindowBufferType() = default;

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::WindowBufferType; }
  [[nodiscard]] std::string TypeName() const override { return "WindowBufferType"; }

  static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using WindowBufferTypePtr = std::shared_ptr<const WindowBufferType>;

/// Get the shared singleton WindowBufferType instance.
inline WindowBufferTypePtr GetWindowBufferType() {
  static const auto window_buffer_type = std::make_shared<WindowBufferType>();
  return window_buffer_type;
}

/**
 * @brief Singleton marker type for ``pld.system.get_comm_ctx`` results.
 *
 * Represents the communication context of a window-bound
 * :class:`DistributedTensorType` — the runtime ``CommContext`` struct from
 * which scalar fields like ``rank`` / ``nranks`` are read.
 *
 * Carries no per-instance fields; the back-reference to the originating
 * :class:`WindowBuffer` / :class:`CommDomainScopeStmt` is recovered at codegen time
 * from the producing ``pld.system.get_comm_ctx`` argument's type. Cross-rank op
 * verifiers dispatch on this marker (``As<CommCtxType>``) to reject
 * non-CommCtx arguments to ``pld.system.rank`` / ``pld.system.nranks``.
 */
class CommCtxType : public Type {
 public:
  CommCtxType() = default;

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::CommCtxType; }
  [[nodiscard]] std::string TypeName() const override { return "CommCtxType"; }

  static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using CommCtxTypePtr = std::shared_ptr<const CommCtxType>;

/// Get the shared singleton CommCtxType instance.
inline CommCtxTypePtr GetCommCtxType() {
  static const auto comm_ctx_type = std::make_shared<CommCtxType>();
  return comm_ctx_type;
}

/// HOST-only resource handle for a CCU definition registered in a live domain.
class CcuRegistrationType : public Type {
 public:
  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::CcuRegistrationType; }
  [[nodiscard]] std::string TypeName() const override { return "CcuRegistrationType"; }
  static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};
using CcuRegistrationTypePtr = std::shared_ptr<const CcuRegistrationType>;
inline CcuRegistrationTypePtr GetCcuRegistrationType() {
  static const auto type = std::make_shared<CcuRegistrationType>();
  return type;
}

/**
 * @brief Opaque handle to an asynchronous GM->L2 prefetch context.
 *
 * Produced by ``prefetch.make_context()`` and consumed by
 * ``prefetch.async_prefetch`` / ``prefetch.session``.
 * Lowers to PTOAS ``!pto.prefetch_async_context`` (C++ ``pto::PrefetchAsyncContext``).
 *
 * Carries no per-instance fields; the runtime injects the backing SDMA workspace.
 */
class PrefetchAsyncContextType : public Type {
 public:
  PrefetchAsyncContextType() = default;

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::PrefetchAsyncContextType; }
  [[nodiscard]] std::string TypeName() const override { return "PrefetchAsyncContextType"; }

  static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using PrefetchAsyncContextTypePtr = std::shared_ptr<const PrefetchAsyncContextType>;

/// Get the shared singleton PrefetchAsyncContextType instance.
inline PrefetchAsyncContextTypePtr GetPrefetchAsyncContextType() {
  static const auto prefetch_async_context_type = std::make_shared<PrefetchAsyncContextType>();
  return prefetch_async_context_type;
}

/**
 * @brief Opaque handle to an in-flight asynchronous DMA completion event.
 *
 * Returned by ``prefetch.async_prefetch`` and consumed by ``prefetch.wait``
 * together with the matching :class:`AsyncSessionType`. Lowers to PTOAS
 * ``!pto.async_event`` (C++ ``pto::comm::AsyncEvent``).
 */
class AsyncEventType : public Type {
 public:
  AsyncEventType() = default;

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::AsyncEventType; }
  [[nodiscard]] std::string TypeName() const override { return "AsyncEventType"; }

  static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using AsyncEventTypePtr = std::shared_ptr<const AsyncEventType>;

/// Get the shared singleton AsyncEventType instance.
inline AsyncEventTypePtr GetAsyncEventType() {
  static const auto async_event_type = std::make_shared<AsyncEventType>();
  return async_event_type;
}

/**
 * @brief Opaque handle to the asynchronous DMA session an event belongs to.
 *
 * Projected out of a :class:`PrefetchAsyncContextType` by ``prefetch.session``
 * and paired with an :class:`AsyncEventType` in ``prefetch.wait``. Lowers to
 * PTOAS ``!pto.async_session`` (C++ ``pto::comm::AsyncSession``).
 */
class AsyncSessionType : public Type {
 public:
  AsyncSessionType() = default;

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::AsyncSessionType; }
  [[nodiscard]] std::string TypeName() const override { return "AsyncSessionType"; }

  static constexpr auto GetFieldDescriptors() { return Type::GetFieldDescriptors(); }
};

using AsyncSessionTypePtr = std::shared_ptr<const AsyncSessionType>;

/// Get the shared singleton AsyncSessionType instance.
inline AsyncSessionTypePtr GetAsyncSessionType() {
  static const auto async_session_type = std::make_shared<AsyncSessionType>();
  return async_session_type;
}

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TYPE_H_
