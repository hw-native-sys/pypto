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

#ifndef PYPTO_IR_TILE_VIEW_SEMANTICS_H_
#define PYPTO_IR_TILE_VIEW_SEMANTICS_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/type.h"

namespace pypto::ir::tile_view_semantics {

/// MX block-scale fractal size: the 32-byte scale box (A5 ISA).
/// Distinct from kMXGroupSize (elements sharing one E8M0 exponent), even though
/// both are numerically 32 today.
inline constexpr int kMXScaleFractal = 32;

/// MX block-32 quantization group size: elements sharing one E8M0 exponent.
inline constexpr int64_t kMXGroupSize = 32;

/// Physical SFractal box for packed MX GM scale GlobalTensors
/// (``BlockMxScaleTensorViews``).
inline constexpr int64_t kMXSFractalRows = 16;
inline constexpr int64_t kMXSFractalCols = 2;

/// Acc (L0C) fractal size: the accumulator is NZ-boxed at 1024 bytes.
inline constexpr uint64_t kAccFractal = 1024;

/// Physical order and box size only. View extents, offsets, padding and
/// compact mode remain independent when a layout is copied or transposed.
struct TileLayoutSpec {
  static constexpr uint64_t kDefaultFractal = 512;

  TileLayout blayout = TileLayout::row_major;
  TileLayout slayout = TileLayout::none_box;
  uint64_t fractal = kDefaultFractal;

  static constexpr TileLayoutSpec ND() { return {}; }
  static constexpr TileLayoutSpec DN() { return {TileLayout::col_major, TileLayout::none_box}; }
  static constexpr TileLayoutSpec NZ(uint64_t bytes = kDefaultFractal) {
    return {TileLayout::col_major, TileLayout::row_major, bytes};
  }
  static constexpr TileLayoutSpec ZN(uint64_t bytes = kDefaultFractal) {
    return {TileLayout::row_major, TileLayout::col_major, bytes};
  }
  static constexpr TileLayoutSpec ZZ(uint64_t bytes = kDefaultFractal) {
    return {TileLayout::row_major, TileLayout::row_major, bytes};
  }
  static constexpr TileLayoutSpec NN(uint64_t bytes = kDefaultFractal) {
    return {TileLayout::col_major, TileLayout::col_major, bytes};
  }

  static TileLayoutSpec From(const TileView& view) { return {view.blayout, view.slayout, view.fractal}; }

  // Order-only checks deliberately accept different box sizes (e.g. Mat and Acc NZ).
  [[nodiscard]] constexpr bool SameOrder(const TileLayoutSpec& other) const {
    return blayout == other.blayout && slayout == other.slayout;
  }
  [[nodiscard]] constexpr bool IsBoxed() const { return slayout != TileLayout::none_box; }
  [[nodiscard]] constexpr bool IsRowMajor() const { return blayout == TileLayout::row_major; }
  [[nodiscard]] constexpr bool IsND() const { return SameOrder(ND()); }
  [[nodiscard]] constexpr bool IsDN() const { return SameOrder(DN()); }
  [[nodiscard]] constexpr bool IsNZ() const { return SameOrder(NZ()); }
  [[nodiscard]] constexpr bool IsZN() const { return SameOrder(ZN()); }
  [[nodiscard]] constexpr bool IsZZ() const { return SameOrder(ZZ()); }
  [[nodiscard]] constexpr bool IsNN() const { return SameOrder(NN()); }
  [[nodiscard]] constexpr bool IsMxScale() const { return fractal == kMXScaleFractal && (IsZZ() || IsNN()); }

  /// Flip each axis independently. Swapping the fields would leave NN/ZZ
  /// unchanged and put none_box in the block field for ND/DN.
  [[nodiscard]] constexpr TileLayoutSpec Transpose() const {
    auto flip = [](TileLayout axis) {
      if (axis == TileLayout::row_major) return TileLayout::col_major;
      if (axis == TileLayout::col_major) return TileLayout::row_major;
      return axis;
    };
    return {flip(blayout), flip(slayout), fractal};
  }
};

inline constexpr bool operator==(const TileLayoutSpec& lhs, const TileLayoutSpec& rhs) {
  return lhs.SameOrder(rhs) && lhs.fractal == rhs.fractal;
}
inline constexpr bool operator!=(const TileLayoutSpec& lhs, const TileLayoutSpec& rhs) {
  return !(lhs == rhs);
}

/// Static row/column granularity of one boxed tile storage unit.
struct BoxedTileAlignment {
  int64_t rows = 1;
  int64_t cols = 1;
};

/// Return the physical shape granularity imposed by a boxed TileView.
///
/// The result mirrors PTO's boxed ``tile_buf`` contract. Fractal-512 tiles
/// orient their 32-byte axis according to ``slayout``; accumulator
/// fractal-1024 tiles are 16x16, and MX-scale fractal-32 tiles are 16x2 or
/// 2x16 according to ``slayout``. Non-boxed or unsupported layouts return
/// ``nullopt`` so callers cannot silently apply a guessed alignment.
inline std::optional<BoxedTileAlignment> GetBoxedTileAlignment(const TileView& view, const DataType& dtype) {
  if (!TileLayoutSpec::From(view).IsBoxed()) return std::nullopt;

  switch (view.fractal) {
    case kAccFractal:
      return BoxedTileAlignment{/*rows=*/16, /*cols=*/16};
    case kMXScaleFractal:
      if (view.slayout == TileLayout::row_major) {
        return BoxedTileAlignment{/*rows=*/16, /*cols=*/2};
      }
      if (view.slayout == TileLayout::col_major) {
        return BoxedTileAlignment{/*rows=*/2, /*cols=*/16};
      }
      return std::nullopt;
    case TileLayoutSpec::kDefaultFractal: {
      constexpr int64_t kAlignedBits = int64_t{32} * 8;
      const int64_t storage_bits = static_cast<int64_t>(storage_size::GetStorageBitWidth(dtype));
      if (storage_bits <= 0 || kAlignedBits % storage_bits != 0) return std::nullopt;
      const int64_t packed_extent = kAlignedBits / storage_bits;
      if (view.slayout == TileLayout::row_major) {
        return BoxedTileAlignment{/*rows=*/16, /*cols=*/packed_extent};
      }
      if (view.slayout == TileLayout::col_major) {
        return BoxedTileAlignment{/*rows=*/packed_extent, /*cols=*/16};
      }
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

/// Physical geometry of an NZ-boxed accumulator (L0C) tile.
///
/// ``box`` is the storage granularity (16x16 for the accumulator); ``row_stride``
/// / ``col_stride`` are the *physical element* distances covered by one logical
/// row / column step, so the physical element index of logical ``(r, c)`` is
/// ``r * row_stride + c * col_stride`` and one box occupies
/// ``box.rows * box.cols`` contiguous physical elements.
struct AccumulatorTileGeometry {
  BoxedTileAlignment box;    ///< Physical storage granularity of one box
  int64_t row_stride = 0;    ///< Physical elements per logical row step
  int64_t col_stride = 0;    ///< Physical elements per logical column step
  int64_t box_elements = 0;  ///< Physical elements in one box (box.rows * box.cols)
};

/// Physical geometry of a 2-D accumulator (L0C) tile, or nullopt when the tile
/// is not NZ-boxed and therefore keeps row-major-dense addressing.
///
/// The accumulator dual is ``blayout=col_major / slayout=row_major /
/// fractal=kAccFractal``: the tile is a grid of 16x16 boxes stored column of
/// boxes first. One logical row step therefore advances by one box width (16
/// elements) while one logical column step advances by a whole physical column
/// (``shape[0]`` elements), so box ``(r_b, c_b)`` begins at
/// ``(c_b * shape[0] / 16 + r_b) * kAccFractal`` bytes. This mirrors PTO's own
/// subview address lowering, which scales the subview's logical offsets by
/// exactly these strides.
///
/// Guards, all of which fall back to the row-major-dense arithmetic:
/// * Any other layout — the fractal-512 Mat/Left/Right duals and every
///   ``none_box`` (Vec / DDR / tensor) tile — is left alone. Only the
///   ``none_box`` tiles are genuinely row-major dense; the fractal-512 duals are
///   boxed as well, and their slice arithmetic is a separate, still-open problem
///   that is deliberately not changed here.
/// * A dtype whose 16x16 box is not ``kAccFractal`` bytes wide, i.e. anything
///   but a 4-byte accumulator element. ``GetBoxedTileAlignment`` reports 16x16
///   for every fractal-1024 view regardless of dtype, so this guard is what
///   keeps a (nonsensical, but constructible) sub-byte accumulator on the packed
///   row-major path instead of handing it a box grid that does not exist.
/// * Non-2D shapes and dynamic row extents, which have no box grid.
/// * A physical extent that is not a whole number of boxes. PTO rejects such an
///   accumulator outright (``rows`` / ``cols`` must be multiples of the inner
///   shape), except for the single-row form it allows — and there the NZ map
///   degenerates to ``col_stride == 1``, i.e. to exactly the row-major-dense
///   arithmetic the fallback already performs. So falling back is either
///   unreachable or identical, never a silent approximation.
///
/// ``CompactMode`` is deliberately not a factor here: ``normal`` addresses exactly
/// like ``null`` in L0C. The padded ``row_plus_one`` layout is Vec-only.
inline std::optional<AccumulatorTileGeometry> GetAccumulatorTileGeometry(const TileView& view,
                                                                         const std::vector<ExprPtr>& shape,
                                                                         const DataType& dtype) {
  if (TileLayoutSpec::From(view) != TileLayoutSpec::NZ(kAccFractal)) return std::nullopt;
  if (shape.size() != 2) return std::nullopt;

  auto box = GetBoxedTileAlignment(view, dtype);
  if (!box || box->rows <= 0 || box->cols <= 0) return std::nullopt;

  // The box must really span `kAccFractal` bytes for these strides to describe
  // it, which pins the element width to 4 bytes (FP32 / INT32).
  const uint64_t storage_bits = storage_size::GetStorageBitWidth(dtype);
  if (storage_bits == 0 || storage_bits % 8 != 0) return std::nullopt;
  if (static_cast<uint64_t>(box->rows) * static_cast<uint64_t>(box->cols) * (storage_bits / 8) !=
      kAccFractal) {
    return std::nullopt;
  }

  auto rows = As<ConstInt>(shape[0]);
  auto cols = As<ConstInt>(shape[1]);
  if (!rows || !cols || rows->value_ <= 0 || cols->value_ <= 0) return std::nullopt;
  if (rows->value_ % box->rows != 0 || cols->value_ % box->cols != 0) return std::nullopt;

  AccumulatorTileGeometry geometry;
  geometry.box = *box;
  geometry.row_stride = box->cols;
  geometry.col_stride = rows->value_;
  geometry.box_elements = box->rows * box->cols;
  return geometry;
}

/// Return whether two shape-like expression lists are statically identical.
inline bool ShapeExprListsEquivalent(const std::vector<ExprPtr>& lhs, const std::vector<ExprPtr>& rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (size_t i = 0; i < lhs.size(); ++i) {
    // ConstInt by value, binary composites structurally, others by pointer.
    if (!AreExprsEqual(lhs[i], rhs[i])) {
      return false;
    }
  }
  return true;
}

/// A zero in any dimension makes the valid region empty. Keep this separate
/// from the all-zero replay marker: ordinary window intersection can also
/// produce [rows, 0], without changing the physical allocation or sync protocol.
inline bool HasZeroValidExtent(const std::vector<ExprPtr>& valid_shape) {
  return std::any_of(valid_shape.begin(), valid_shape.end(), [](const ExprPtr& dim) {
    auto value = As<ConstInt>(dim);
    return value && value->value_ == 0;
  });
}

/// Recognize SplitVectorKernel's all-zero replay marker. This is a provenance
/// convention, not the general empty-region predicate; see HasZeroValidExtent.
/// Subview inference must still distinguish this replay marker from an ordinary
/// partially valid parent (gh#1507, gh#1649). Neither a single zero nor the marker
/// can be encoded as a static PTO-ISA valid mask; dynamic views also need explicit
/// initialization because TRESHAPE only aliases storage (gh#2870, gh#2879).
inline bool IsZeroValidShapeSentinel(const std::vector<ExprPtr>& valid_shape) {
  if (valid_shape.empty()) {
    return false;
  }
  return std::all_of(valid_shape.begin(), valid_shape.end(), [](const ExprPtr& dim) {
    auto value = As<ConstInt>(dim);
    return value != nullptr && value->value_ == 0;
  });
}

/// Infer the implicit block layout used when Python syntax omits TileView.
inline TileLayout InferImplicitTileLayoutFromShape(const std::vector<ExprPtr>& shape) {
  if (shape.size() != 2) {
    return TileLayout::row_major;
  }

  auto rows_const = As<ConstInt>(shape[0]);
  auto cols_const = As<ConstInt>(shape[1]);
  if (!rows_const || !cols_const) {
    return TileLayout::row_major;
  }
  return (cols_const->value_ == 1 && rows_const->value_ > 1) ? TileLayout::col_major : TileLayout::row_major;
}

/// Physical pitch of a contiguous, one-dimensional Vec allocation. The stride
/// of its singleton axis records the backing extent without changing the
/// logical tensor shape seen by arithmetic, reshapes and control flow.
inline std::optional<int64_t> DenseVectorPitch(const TileType& tile) {
  if (!tile.tile_view_ || tile.tile_view_->stride.size() != 2 || tile.shape_.size() != 2) return std::nullopt;
  const auto& view = *tile.tile_view_;
  if (tile.GetMemorySpace() != MemorySpace::Vec || view.slayout != TileLayout::none_box ||
      view.start_offset || view.compact != CompactMode::null) {
    return std::nullopt;
  }
  const size_t axis = view.blayout == TileLayout::col_major ? 0 : 1;
  const auto length = As<ConstInt>(tile.shape_[axis]);
  const auto singleton = As<ConstInt>(tile.shape_[1 - axis]);
  const auto step = As<ConstInt>(view.stride[axis]);
  const auto pitch = As<ConstInt>(view.stride[1 - axis]);
  if (!length || !singleton || singleton->value_ != 1 || !step || step->value_ != 1 || !pitch ||
      pitch->value_ <= length->value_) {
    return std::nullopt;
  }
  return pitch->value_;
}

/// Default layout for a given shape and space. Right inherits the shape's
/// block order even for column vectors. An op can override it (e.g. tile.move).
inline TileLayoutSpec GetImplicitTileLayout(const std::vector<ExprPtr>& shape,
                                            const std::optional<MemorySpace>& memory_space = std::nullopt) {
  if (memory_space) {
    switch (*memory_space) {
      case MemorySpace::Mat:
      case MemorySpace::Left:
        return TileLayoutSpec::NZ();
      case MemorySpace::Right:
        return {InferImplicitTileLayoutFromShape(shape), TileLayout::col_major};
      case MemorySpace::LeftScale:
        return TileLayoutSpec::ZZ(kMXScaleFractal);
      case MemorySpace::RightScale:
        return TileLayoutSpec::NN(kMXScaleFractal);
      case MemorySpace::Scaling:
        return TileLayoutSpec::ND();
      case MemorySpace::Acc:
        return TileLayoutSpec::NZ(kAccFractal);
      default:
        break;
    }
  }
  return InferImplicitTileLayoutFromShape(shape) == TileLayout::col_major ? TileLayoutSpec::DN()
                                                                          : TileLayoutSpec::ND();
}

/// Box size depends only on the memory space, regardless of shape.
inline uint64_t GetImplicitFractal(const std::optional<MemorySpace>& memory_space) {
  return GetImplicitTileLayout({}, memory_space).fractal;
}

/// Overwrite only @p view's layout fields, leaving valid_shape / stride /
/// start_offset / pad (which describe the data, not the memory) untouched.
inline void SetTileLayout(TileView& view, const TileLayoutSpec& layout) {
  view.blayout = layout.blayout;
  view.slayout = layout.slayout;
  view.fractal = layout.fractal;
}

/// Build the implicit TileView semantics represented by omitted Python syntax.
inline TileView GetImplicitTileView(const std::vector<ExprPtr>& shape,
                                    const std::optional<MemorySpace>& memory_space = std::nullopt) {
  TileView implicit_view;
  implicit_view.valid_shape = shape;
  SetTileLayout(implicit_view, GetImplicitTileLayout(shape, memory_space));
  return implicit_view;
}

inline const char* ValidateFixpipeControlRow(const std::vector<ExprPtr>& shape, const TileView& view) {
  const auto cols = shape.size() == 2 ? As<ConstInt>(shape[1]) : nullptr;
  if (!cols || !IsConstValue(shape[0], 1) || cols->value_ <= 0 || cols->value_ % 16) {
    return "requires shape [1, N] with N a positive multiple of 16 (128-byte alignment)";
  }
  const auto& valid = view.valid_shape.empty() ? shape : view.valid_shape;
  if (valid.size() != 2 || !IsConstValue(valid[0], 1) || !IsConstValue(valid[1], cols->value_)) {
    return "requires valid_shape to cover the full [1, N] shape";
  }
  const auto& stride = view.stride;
  if (stride.empty() ||
      (stride.size() == 2 && IsConstValue(stride[0], cols->value_) && IsConstValue(stride[1], 1))) {
    return nullptr;
  }
  return "requires packed row-major stride [N, 1]";
}

/// Return whether TileView matches the printer's raw TileView() defaults.
inline bool IsDefaultPrintedTileView(const TileView& tile_view, const std::vector<ExprPtr>& shape) {
  if (!tile_view.stride.empty() || tile_view.start_offset || tile_view.pad != PadValue::null ||
      tile_view.compact != CompactMode::null) {
    return false;
  }

  const std::vector<ExprPtr>& normalized_valid_shape =
      tile_view.valid_shape.empty() ? shape : tile_view.valid_shape;
  if (!ShapeExprListsEquivalent(normalized_valid_shape, shape)) {
    return false;
  }

  return TileLayoutSpec::From(tile_view) == TileLayoutSpec::ND();
}

/// Return whether TileView matches the semantics of omitted Python syntax.
inline bool IsImplicitPrintedTileView(const TileView& tile_view, const std::vector<ExprPtr>& shape,
                                      const std::optional<MemorySpace>& memory_space = std::nullopt) {
  // Empty valid_shape is semantically equivalent to shape (per the convention
  // in NormalizeImplicitTileView). Treat both forms as the same encoding so a
  // default-constructed TileView also collapses to nullopt and the canonical
  // encoding is unique.
  if (!tile_view.valid_shape.empty() && !ShapeExprListsEquivalent(tile_view.valid_shape, shape)) {
    return false;
  }
  if (!tile_view.stride.empty() || tile_view.start_offset || tile_view.pad != PadValue::null ||
      tile_view.compact != CompactMode::null) {
    return false;
  }

  return TileLayoutSpec::From(tile_view) == GetImplicitTileLayout(shape, memory_space);
}

/// Normalize sparse/default TileView syntax to a comparable semantic form.
inline TileView NormalizeImplicitTileView(const std::optional<TileView>& tile_view,
                                          const std::vector<ExprPtr>& shape,
                                          const std::optional<MemorySpace>& memory_space = std::nullopt,
                                          bool fill_start_offset = false) {
  TileView normalized = tile_view.value_or(TileView{});
  if (normalized.valid_shape.empty()) {
    normalized.valid_shape = shape;
  }
  if (!tile_view.has_value() || IsDefaultPrintedTileView(normalized, shape)) {
    SetTileLayout(normalized, GetImplicitTileLayout(shape, memory_space));
  }
  if (fill_start_offset && !normalized.start_offset) {
    normalized.start_offset = std::make_shared<ConstInt>(0, DataType::INDEX, Span::unknown());
  }
  return normalized;
}

/// Return whether explicit TileView() can be safely omitted in printed syntax.
inline bool CanOmitExplicitEmptyTileView(const std::vector<ExprPtr>& shape,
                                         const std::optional<MemorySpace>& memory_space = std::nullopt) {
  return GetImplicitTileLayout(shape, memory_space) == TileLayoutSpec::ND();
}

/// Return the valid_shape the printer should materialize for tile operations.
inline std::vector<ExprPtr> GetPrintedValidShape(const std::optional<TileView>& tile_view,
                                                 const std::vector<ExprPtr>& shape) {
  if (tile_view.has_value() && !tile_view->valid_shape.empty()) {
    return tile_view->valid_shape;
  }
  return shape;
}

/// Read just the layout without copying expression vectors from the view.
inline TileLayoutSpec GetEffectiveTileLayout(const TileType& tile_type) {
  if (tile_type.tile_view_) return TileLayoutSpec::From(*tile_type.tile_view_);
  return GetImplicitTileLayout(tile_type.shape_, tile_type.memory_space_);
}

/// Return the effective TileView for a TileType. Empty valid_shape is expanded
/// to the physical shape, and an absent view receives the implicit layout for
/// (shape, memory_space). Callers that need semantic view fields should use
/// this rather than inspecting the canonical sparse storage directly.
inline TileView GetEffectiveTileView(const TileType& tile_type) {
  if (tile_type.tile_view_.has_value()) {
    TileView effective = *tile_type.tile_view_;
    if (effective.valid_shape.empty()) {
      effective.valid_shape = tile_type.shape_;
    }
    return effective;
  }
  return GetImplicitTileView(tile_type.shape_, tile_type.memory_space_);
}

/// Public FP8E8M0 scale boxing, shared by deduction and cross-core transport.
inline bool IsMxScaleView(const TileType& tile_type) {
  return tile_type.dtype_ == DataType::FP8E8M0 && GetEffectiveTileLayout(tile_type).IsMxScale();
}

/// TileType overload that first resolves implicit memory-space layout.
inline std::optional<BoxedTileAlignment> GetBoxedTileAlignment(const TileType& tile_type) {
  return GetBoxedTileAlignment(GetEffectiveTileView(tile_type), tile_type.dtype_);
}

/// TileType overload that first resolves implicit memory-space layout.
///
/// The strides are taken from the *physical* shape (``shape_``), never from
/// ``valid_shape``: PTO scales a subview's offsets by the source tile_buf's
/// declared rows, which PyPTO emits from ``shape_``.
inline std::optional<AccumulatorTileGeometry> GetAccumulatorTileGeometry(const TileType& tile_type) {
  return GetAccumulatorTileGeometry(GetEffectiveTileView(tile_type), tile_type.shape_, tile_type.dtype_);
}

}  // namespace pypto::ir::tile_view_semantics

#endif  // PYPTO_IR_TILE_VIEW_SEMANTICS_H_
