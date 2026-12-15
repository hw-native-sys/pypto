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
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::ir {
namespace {
using Args = std::vector<ExprPtr>;
using Kwargs = std::vector<std::pair<std::string, std::any>>;

bool Supported(DataType t) {
  return t == DataType::FP16 || t == DataType::BF16 || t == DataType::FP32 || t == DataType::INT8 ||
         t == DataType::UINT8 || t == DataType::INT16 || t == DataType::UINT16 || t == DataType::INT32 ||
         t == DataType::UINT32;
}

bool IsLinearContiguousVecTile(const TileType& tile) {
  if (tile.shape_.empty() || tile.shape_.size() > 2) return false;
  const TileView view = tile_view_semantics::GetEffectiveTileView(tile);
  if (view.pad != PadValue::null || view.compact != CompactMode::null ||
      view.slayout != TileLayout::none_box ||
      (!view.stride.empty() && view.stride.size() != tile.shape_.size())) {
    return false;
  }
  // Append follows flattened row-major element order. Explicit dense strides
  // describe the same storage as implicit ones; singleton axes create no gaps.
  int64_t expected_stride = 1;
  bool vector_shaped = tile.shape_.size() == 1;
  for (size_t i = tile.shape_.size(); i > 0; --i) {
    const auto dimension = As<ConstInt>(tile.shape_[i - 1]);
    if (!dimension || dimension->value_ <= 0 ||
        dimension->value_ > std::numeric_limits<int64_t>::max() / expected_stride) {
      return false;
    }
    vector_shaped |= dimension->value_ == 1;
    if (!view.stride.empty() && dimension->value_ != 1) {
      const auto stride = As<ConstInt>(view.stride[i - 1]);
      if (!stride || stride->value_ != expected_stride) return false;
    }
    expected_stride *= dimension->value_;
  }
  return view.blayout == TileLayout::row_major || (view.blayout == TileLayout::col_major && vector_shaped);
}

bool NativeDecodeDType(DataType dtype) {
  return dtype.IsPackedFp4() || dtype == DataType::FP8E4M3FN || dtype == DataType::FP8E5M2;
}

RegTypePtr Register(const ExprPtr& e, RegKind kind, bool allow_encoded_float = false) {
  auto t = As<RegType>(e->GetType());
  CHECK_SPAN(t && t->GetRegKind() == kind, e->span_)
      << "Expected " << (kind == RegKind::VecReg ? "VecReg" : "MaskReg");
  CHECK_SPAN(
      kind == RegKind::MaskReg || Supported(t->GetDType()) ||
          (allow_encoded_float && (NativeDecodeDType(t->GetDType()) || t->GetDType() == DataType::HF8)),
      e->span_)
      << "Unsupported register dtype " << t->GetDType().ToString();
  return t;
}

RegTypePtr Mask(const ExprPtr& expr, const RegTypePtr& vector) {
  auto mask = Register(expr, RegKind::MaskReg);
  CHECK_SPAN(mask->GetShape() == vector->GetShape(), expr->span_) << "Mask lane mismatch";
  return mask;
}

void Match(const RegTypePtr& a, const RegTypePtr& b) {
  CHECK(a->GetShape() == b->GetShape()) << "Register lane shape mismatch";
  CHECK(a->GetDType() == b->GetDType()) << "Register dtype mismatch (including signedness)";
}

int Lanes(const Kwargs& kw) {
  int n = GetRequiredKwarg<int>(kw, "lanes", "reg");
  CHECK(n > 0) << "Register lanes must be positive";
  return n;
}

int64_t Constant(const ExprPtr& e, const char* label) {
  // TODO(reg-vmi-generalize): the P0 allocation/layout ABI still requires
  // static physical geometry and strides. Relax this when symbolic physical
  // layouts can be lowered; dynamic offsets and valid_shape pass through.
  auto c = As<ConstInt>(e);
  CHECK_SPAN(c, e->span_) << label << " must be a static integer in P0";
  return c->value_;
}

int64_t Product(const std::vector<ExprPtr>& shape) {
  int64_t result = 1;
  CHECK(!shape.empty()) << "Register memory access requires nonempty shape";
  for (const auto& e : shape) {
    auto n = Constant(e, "Tile dimension");
    CHECK(n > 0 && result <= std::numeric_limits<int64_t>::max() / n)
        << "Tile capacity must be a positive representable static extent";
    result *= n;
  }
  return result;
}

// The bounding extent includes gaps for bounds/dependency checks, but gaps
// must never be credited as initialized. Arithmetic is checked before multiplying.
int64_t BlockStrideExtent(DataType dtype, int64_t lanes, int stride, const Span& span) {
  CHECK_SPAN(stride > 0 && stride <= std::numeric_limits<int16_t>::max(), span)
      << "block_stride must be a positive i16 integer (1..32767)";
  const auto bytes = static_cast<int64_t>(dtype.GetByte());
  CHECK_SPAN(bytes > 0 && bytes <= 32, span) << "Register element size must be in [1, 32] bytes";
  const int64_t block = 32 / bytes;
  const int64_t last = lanes - 1;
  const int64_t tail = last % block + 1;
  CHECK(last / block <= (std::numeric_limits<int64_t>::max() - tail) / (stride * block))
      << "Register strided extent overflows";
  return (last / block) * stride * block + tail;
}

// BRC_BLK replicates one 32-byte block of FP32 or UINT32, regardless of the
// number of output lanes. Bounds and memory effects use the same read width.
constexpr int64_t kRepeatBlockElements = 8;

void CheckBlockLoadAlignment(const TileType& tile, const ExprPtr& offset, const char* mode) {
  // Only MemRef offsets are in bytes. Reduce before converting the element
  // offsets to bytes so even large offsets cannot overflow the alignment check.
  const auto origin = tile.tile_view_ ? tile.tile_view_->start_offset : nullptr;
  const auto base = tile.memref_ ? (*tile.memref_)->byte_offset_ : nullptr;
  const auto elements = Constant(offset, "Block load offset") % 32 +
                        (origin ? Constant(origin, "Block load View offset") % 32 : 0);
  const auto bytes = elements * static_cast<int64_t>(tile.dtype_.GetByte()) +
                     (base ? Constant(base, "Block load MemRef offset") % 32 : 0);
  CHECK_SPAN(bytes % 32 == 0, offset->span_) << mode << " reg.load requires a 32-byte aligned address";
}

// Direct VMI transfers operate on byte, halfword and word carriers. Encoded
// formats still need a typed lowering. Keep this independent of arithmetic.
bool TransferDType(DataType dtype) {
  if (dtype.IsInt()) return dtype.GetBit() == 8 || dtype.GetBit() == 16 || dtype.GetBit() == 32;
  return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32 ||
         dtype == DataType::FP8E4M3FN || dtype == DataType::FP8E5M2 || dtype == DataType::HF8 ||
         dtype == DataType::FP8E8M0 || dtype.IsPackedFp4();
}

enum class DirectAccess { None, Load, Store };

// A full NZ view is physically dense apart from the optional padding row.
// The stride is in 32-byte blocks and the offset is already physical.
void CheckNZAccess(const TileType& tile, const TileView& view, const ExprPtr& offset, int64_t extent,
                   int stride) {
  const int64_t block = 32 / static_cast<int64_t>(tile.dtype_.GetByte());
  CHECK(tile.shape_.size() == 2 && view.fractal == 512 &&
        (view.valid_shape.empty() ||
         tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, tile.shape_)) &&
        view.stride.empty() && (!view.start_offset || Constant(view.start_offset, "NZ origin") == 0))
      << "Register NZ access requires a full 2D fractal-512 view with implicit pitch and zero origin";
  const auto rows = Constant(tile.shape_[0], "NZ rows");
  CHECK(rows % 16 == 0 && Constant(tile.shape_[1], "NZ columns") % block == 0)
      << "Register NZ access requires complete NZ panels";
  auto start = As<ConstInt>(offset);
  CHECK(!start || start->value_ % block == 0) << "NZ offset must be 32-byte aligned";
  if (tile.memref_) {
    auto base = As<ConstInt>((*tile.memref_)->byte_offset_);
    CHECK(!base || base->value_ % 32 == 0) << "NZ allocation must be 32-byte aligned";
  }
  if (view.compact != CompactMode::row_plus_one) return;
  const int64_t pitch = rows + 1;
  if (!start) {
    CHECK(stride == pitch) << "Dynamic RowPlusOne offset requires block_stride equal to rows + 1";
    return;
  }
  // Do not treat gaps between blocks as writes. A panel step preserves
  // the row, so even a very long row transfer needs just one check.
  const int64_t blocks = stride % pitch == 0 ? 1 : (extent - 1) / (stride * block) + 1;
  CHECK(blocks <= kMaxTrackedRegStrideBlocks) << "Cannot prove RowPlusOne padding safety";
  for (int64_t i = 0; i < blocks; ++i) {
    CHECK((start->value_ / block + i * stride) % pitch != rows)
        << "RowPlusOne register access touches padding";
  }
}

TileTypePtr Memory(const Args& args, int64_t lanes, bool read, bool linear_destination = false,
                   DirectAccess direct = DirectAccess::None, int block_stride = 1) {
  auto t = As<TileType>(args[0]->GetType());
  CHECK_SPAN(t, args[0]->span_) << "reg.load/store requires a Vec Tile";
  CHECK(t->GetMemorySpace() == MemorySpace::Vec) << "reg.load/store requires Vec UB memory";
  CHECK(direct == DirectAccess::None ? Supported(t->dtype_) : TransferDType(t->dtype_))
      << "Unsupported load/store dtype";
  auto offset_type = As<ScalarType>(args[1]->GetType());
  CHECK(offset_type && offset_type->dtype_ == DataType::INDEX) << "offset must be an INDEX scalar";
  int64_t capacity = Product(t->shape_);
  const bool row_plus_one = t->tile_view_ && t->tile_view_->compact == CompactMode::row_plus_one;
  const bool nz = direct != DirectAccess::None && t->tile_view_ &&
                  t->tile_view_->blayout == TileLayout::col_major &&
                  t->tile_view_->slayout == TileLayout::row_major &&
                  (row_plus_one || t->tile_view_->compact == CompactMode::null);
  if (row_plus_one) {
    CHECK(nz) << "RowPlusOne requires a direct register load or store";
    const auto cols = Constant(t->shape_[1], "RowPlusOne columns");
    CHECK(capacity <= std::numeric_limits<int64_t>::max() - cols) << "RowPlusOne capacity overflows";
    capacity += cols;
  }
  auto offset_const = As<ConstInt>(args[1]);
  int64_t offset = offset_const ? offset_const->value_ : 0;
  CHECK(lanes <= capacity && (!offset_const || (offset >= 0 && offset <= capacity - lanes)))
      << "Register access exceeds capacity bounds";
  if (linear_destination) {
    CHECK_SPAN(IsLinearContiguousVecTile(*t), args[0]->span_)
        << "squeeze_store destination requires a contiguous one- or two-dimensional Vec Tile view";
  }
  if (t->tile_view_) {
    const auto& v = *t->tile_view_;
    if (nz) CheckNZAccess(*t, v, args[1], lanes, block_stride);
    // Offsets and block strides address flat storage. A boxed/padded View
    // needs a separate physical-layout contract; block_stride alone does not
    // make its logical indexing contiguous.
    const bool linear_vector =
        direct != DirectAccess::None && v.blayout == TileLayout::col_major && IsLinearContiguousVecTile(*t);
    if (!linear_destination && !nz && !linear_vector) {
      CHECK(v.blayout == TileLayout::row_major && v.slayout == TileLayout::none_box &&
            v.compact == CompactMode::null)
          << "Register memory requires a contiguous row-major View";
    }
    // Verify the full physical stride, not just the last dimension: flattening
    // a padded row would otherwise read padding as the next logical row.
    if (!linear_destination && !nz && !linear_vector && !v.stride.empty()) {
      CHECK(v.stride.size() == t->shape_.size()) << "View stride rank mismatch";
      int64_t stride = 1;
      for (size_t i = t->shape_.size(); i > 0; --i) {
        CHECK(Constant(v.stride[i - 1], "stride") == stride) << "View must be contiguous";
        stride *= Constant(t->shape_[i - 1], "shape");
      }
    }
    if (auto start = As<ConstInt>(v.start_offset)) CHECK(start->value_ >= 0) << "Negative View offset";
    if (read && !nz && !v.valid_shape.empty()) {
      CHECK(v.valid_shape.size() == t->shape_.size()) << "valid_shape rank mismatch";
      // A contiguous read can cross rows; both endpoints and every crossed
      // row must lie in the initialized rectangular valid_shape.
      int64_t stride = capacity;
      for (size_t i = 0; i < t->shape_.size(); ++i) {
        auto dim = Constant(t->shape_[i], "shape");
        stride /= dim;
        auto valid_const = As<ConstInt>(v.valid_shape[i]);
        // Unknown validity/offsets pass through to VMI. Check only facts that
        // are known statically; callers own runtime bounds and initialization.
        if (!valid_const) continue;
        auto valid = valid_const->value_;
        CHECK(valid >= 0 && valid <= dim) << "Invalid valid_shape";
        if (!offset_const) continue;
        auto interval_is_valid = [&](int64_t begin, int64_t end) {
          bool wraps = begin / (stride * dim) != end / (stride * dim);
          int64_t max_coordinate = wraps ? dim - 1 : (end / stride) % dim;
          return max_coordinate < valid;
        };
        const auto last = offset + lanes - 1;
        if (interval_is_valid(offset, last)) continue;
        CHECK(block_stride > 1) << "Load interval is not proven initialized by valid_shape";
        const int64_t block = 32 / static_cast<int64_t>(t->dtype_.GetByte());
        const int64_t step = block * block_stride;
        // The coordinate on this axis repeats every stride * dim elements.
        // A step that is a multiple of that period needs only one check.
        const int64_t blocks = step % (stride * dim) == 0 ? 1 : (lanes - block) / step + 1;
        CHECK(blocks <= kMaxTrackedRegStrideBlocks)
            << "Block-strided load footprint is not proven initialized by valid_shape";
        for (int64_t b = 0; b < blocks; ++b) {
          const int64_t begin = offset + b * step;
          CHECK(interval_is_valid(begin, begin + block - 1))
              << "Load interval is not proven initialized by valid_shape";
        }
      }
    }
  } else {
    // Stream destinations have already proved their effective (possibly
    // implicit) layout above; ordinary register accesses retain their contract.
    CHECK(linear_destination || t->shape_.size() == 1 ||
          (direct != DirectAccess::None && t->shape_.size() == 2))
        << "2D register memory access requires an explicit contiguous View";
  }
  if (t->memref_ && !(*t->memref_)->is_pinned_ && offset_const) {
    // A View may be smaller than its allocation, but its base offset still
    // contributes to the accessed range. Check the actual MemRef region too.
    ExprPtr start_expr = t->tile_view_ ? t->tile_view_->start_offset : nullptr;
    auto start_const = As<ConstInt>(start_expr);
    if (!start_expr || start_const) {
      uint64_t start = start_const ? static_cast<uint64_t>(start_const->value_) : 0;
      uint64_t elements = (*t->memref_)->size_ / t->dtype_.GetByte();
      CHECK(start <= elements && static_cast<uint64_t>(offset) <= elements - start &&
            static_cast<uint64_t>(lanes) <= elements - start - static_cast<uint64_t>(offset))
          << "Register View access exceeds root capacity bounds";
    }
  }
  return t;
}

void Scalar(const ExprPtr& e, DataType dtype) {
  auto scalar = As<ScalarType>(e->GetType());
  CHECK(scalar) << "Expected scalar base/value";
  // DSL literals are normalized to the requested dtype before construction.
  // Raw IR construction must obey the same contract so printing and reparsing
  // cannot change the operand type or reject an otherwise accepted literal.
  CHECK(scalar->dtype_ == dtype) << "Scalar dtype must match register dtype";
}

TypePtr Binary(const Args& a, const Kwargs& k, const std::string& name) {
  CHECK(a.size() == 2 || a.size() == 3) << "Binary register operation expects 2 operands and optional mask";
  auto x = Register(a[0], RegKind::VecReg);
  Match(x, Register(a[1], RegKind::VecReg));
  if (a.size() == 3) {
    CHECK(Register(a[2], RegKind::MaskReg)->GetShape() == x->GetShape()) << "Mask lane mismatch";
  }
  CHECK(GetStringKwarg(k, "pmode", "zero") == "zero") << "P0 pmode must be zero (merge unsupported)";
  const auto dtype = x->GetDType();
  CHECK(name != "mul" || (dtype != DataType::INT8 && dtype != DataType::UINT8))
      << "reg.mul rejects 8-bit dtype";
  CHECK(name != "div" || dtype == DataType::FP16 || dtype == DataType::FP32 ||
        (dtype.IsInt() && (dtype.GetBit() == 16 || dtype.GetBit() == 32)))
      << "reg.div requires FP16, FP32, or a signed or unsigned 16- or 32-bit integer";
  return x;
}

enum class Saturation { Forbidden, Required, NoSatOnly };

struct ConversionRule {
  std::string_view rounding;
  Saturation saturation;
  DataType source;
  DataType target;
};

// Keep the operand and attribute contract explicit for each pair. Same-width
// floating conversions can have different saturation rules in each direction.
constexpr ConversionRule kConversionRules[] = {
    {"", Saturation::Forbidden, DataType::FP16, DataType::FP32},
    {"", Saturation::Forbidden, DataType::BF16, DataType::FP32},
    {"", Saturation::Forbidden, DataType::FP4E2M1X2, DataType::BF16},
    {"", Saturation::Forbidden, DataType::FP4E1M2X2, DataType::BF16},
    {"", Saturation::Forbidden, DataType::INT32, DataType::FP32},
    {"", Saturation::Forbidden, DataType::INT8, DataType::FP16},
    {"", Saturation::Forbidden, DataType::INT8, DataType::INT16},
    {"", Saturation::Forbidden, DataType::INT8, DataType::INT32},
    {"", Saturation::Forbidden, DataType::INT16, DataType::INT32},
    {"", Saturation::Forbidden, DataType::UINT8, DataType::UINT16},
    {"", Saturation::Forbidden, DataType::UINT8, DataType::UINT32},
    {"", Saturation::Forbidden, DataType::UINT16, DataType::UINT32},
    {"", Saturation::NoSatOnly, DataType::INT32, DataType::INT8},
    {"", Saturation::Required, DataType::INT32, DataType::INT16},
    {"", Saturation::NoSatOnly, DataType::INT16, DataType::INT8},
    {"", Saturation::Required, DataType::UINT32, DataType::UINT8},
    {"", Saturation::Required, DataType::UINT32, DataType::UINT16},
    {"", Saturation::Required, DataType::UINT16, DataType::UINT8},
    {"", Saturation::Required, DataType::INT32, DataType::UINT16},
    {"", Saturation::Required, DataType::INT32, DataType::UINT8},
    {"", Saturation::Required, DataType::INT16, DataType::UINT8},
    {"", Saturation::Required, DataType::UINT32, DataType::INT16},
    {"", Saturation::NoSatOnly, DataType::UINT32, DataType::INT8},
    {"", Saturation::NoSatOnly, DataType::UINT16, DataType::INT8},
    {"RAZ", Saturation::Required, DataType::FP32, DataType::FP16},
    {"RAZ", Saturation::Required, DataType::FP32, DataType::BF16},
    {"RAHZ", Saturation::Forbidden, DataType::FP16, DataType::BF16},
    {"RAHZ", Saturation::Required, DataType::BF16, DataType::FP16},
    {"RAFCZ", Saturation::Required, DataType::FP32, DataType::INT32},
    {"RAFCZ", Saturation::Required, DataType::FP32, DataType::INT16},
    {"RAFCZ", Saturation::Forbidden, DataType::FP16, DataType::INT32},
    {"RAFCZ", Saturation::Required, DataType::FP16, DataType::INT16},
    {"RAFCZ", Saturation::Required, DataType::FP16, DataType::INT8},
    {"RAFCZ", Saturation::Required, DataType::FP16, DataType::UINT8},
    {"RAFCZ", Saturation::Required, DataType::BF16, DataType::INT32},
    {"RAZ", Saturation::Required, DataType::FP32, DataType::FP8E4M3FN},
    {"RAHZ", Saturation::Required, DataType::FP32, DataType::FP8E5M2},
    {"RAHZ", Saturation::Required, DataType::FP16, DataType::FP8E4M3FN},
    {"RAHZ", Saturation::Required, DataType::FP16, DataType::FP8E5M2},
    {"RAHZ", Saturation::Required, DataType::BF16, DataType::FP8E4M3FN},
    {"RAHZ", Saturation::Required, DataType::BF16, DataType::FP8E5M2},
    {"", Saturation::Forbidden, DataType::FP8E4M3FN, DataType::FP32},
    {"", Saturation::Forbidden, DataType::FP8E4M3FN, DataType::FP16},
    {"", Saturation::Forbidden, DataType::FP8E4M3FN, DataType::BF16},
    {"", Saturation::Forbidden, DataType::FP8E5M2, DataType::FP32},
    {"", Saturation::Forbidden, DataType::FP8E5M2, DataType::FP16},
    {"", Saturation::Forbidden, DataType::FP8E5M2, DataType::BF16},
    {"", Saturation::Forbidden, DataType::HF8, DataType::FP32},
    {"", Saturation::Forbidden, DataType::HF8, DataType::FP16},
    {"", Saturation::Forbidden, DataType::HF8, DataType::BF16},
    {"", Saturation::Required, DataType::FP32, DataType::HF8},
    {"", Saturation::Required, DataType::FP16, DataType::HF8},
    {"RAFZC", Saturation::Forbidden, DataType::BF16, DataType::FP4E2M1X2},
    {"RAFZC", Saturation::Forbidden, DataType::BF16, DataType::FP4E1M2X2},
};

TypePtr Convert(const Args& args, const Kwargs& kwargs) {
  CHECK(args.size() == 1 || args.size() == 2) << "reg.convert expects one VecReg and an optional MaskReg";
  auto value = Register(args[0], RegKind::VecReg, true);
  const auto src = value->GetDType();
  const auto dst = GetRequiredKwarg<DataType>(kwargs, "dtype", "reg.convert");
  CHECK_SPAN(src != dst, args[0]->span_) << "reg.convert requires different source and destination dtypes";
  if (args.size() == 2) Mask(args[1], value);
  const auto* rule =
      std::find_if(std::begin(kConversionRules), std::end(kConversionRules),
                   [src, dst](const auto& entry) { return entry.source == src && entry.target == dst; });
  CHECK(rule != std::end(kConversionRules))
      << "reg.convert: Unsupported convert dtype pair " << src.ToString() << " -> " << dst.ToString();

  bool has_rounding = false;
  bool has_saturate = false;
  for (const auto& [key, attr] : kwargs) {
    if (key == "rounding") {
      has_rounding = true;
      const auto mode = AnyCast<std::string>(attr, key);
      CHECK(mode.size() == 1 && rule->rounding.find(mode[0]) != std::string_view::npos)
          << "reg.convert: Unsupported rounding for convert pair " << src.ToString() << " -> "
          << dst.ToString();
    } else if (key == "saturate") {
      has_saturate = true;
      CHECK(rule->saturation == Saturation::Required ||
            (rule->saturation == Saturation::NoSatOnly && !AnyCast<bool>(attr, key)))
          << "reg.convert: Unsupported saturate for convert pair " << src.ToString() << " -> "
          << dst.ToString();
    }
  }
  CHECK(rule->rounding.empty() || has_rounding) << "reg.convert requires normalized rounding";
  CHECK(rule->saturation == Saturation::Forbidden || has_saturate)
      << "reg.convert requires explicit saturate";
  // Each packed FP4 carrier decodes to two consecutive BF16 lanes.
  const bool packed_decode = src.IsPackedFp4() && dst == DataType::BF16;
  const bool packed_encode = src == DataType::BF16 && dst.IsPackedFp4();
  CHECK(!packed_decode || value->GetShape() <= std::numeric_limits<int64_t>::max() / 2)
      << "Packed FP4 conversion lane count overflows";
  CHECK_SPAN(!packed_encode || value->GetShape() % 2 == 0, args[0]->span_)
      << "Packed FP4 conversion requires an even number of BF16 source lanes";
  auto lanes = value->GetShape() * (packed_decode ? 2 : 1) / (packed_encode ? 2 : 1);
  return std::make_shared<RegType>(lanes, dst, RegKind::VecReg);
}

bool Integer(DataType dtype) { return dtype.IsInt() && dtype.GetBit() <= 32 && dtype.GetBit() >= 8; }
bool Float(DataType dtype) { return dtype == DataType::FP16 || dtype == DataType::FP32; }

void CheckComparison(DataType dtype, const Kwargs& kwargs, const std::string& op) {
  const bool floating = Float(dtype) || dtype == DataType::BF16;
  CHECK(floating || Integer(dtype)) << "Unsupported " << op << " dtype";
  const auto predicate = GetRequiredKwarg<std::string>(kwargs, "predicate", op);
  CHECK(predicate == "eq" || predicate == "ne" || predicate == "lt" || predicate == "le" ||
        predicate == "gt" || predicate == "ge" ||
        (floating && (predicate == "oeq" || predicate == "one" || predicate == "olt" || predicate == "ole" ||
                      predicate == "ogt" || predicate == "oge")))
      << "Invalid compare predicate " << predicate << " for " << op << " with " << dtype.ToString();
}

RegTypePtr Vec(const ExprPtr& expr, bool allow_bf16 = false) {
  auto type = Register(expr, RegKind::VecReg);
  CHECK_SPAN(Integer(type->GetDType()) || Float(type->GetDType()) ||
                 (allow_bf16 && type->GetDType() == DataType::BF16),
             expr->span_)
      << "Unsupported VF dtype " << type->GetDType().ToString();
  return type;
}

void Pmode(const Kwargs& kwargs) {
  CHECK(GetStringKwarg(kwargs, "pmode", "zero") == "zero") << "VF pmode must be zero";
}

TypePtr Unary(const Args& args, const Kwargs& kwargs, const std::string& name) {
  CHECK(args.size() == 1 || args.size() == 2) << "Unary VF expects value and optional mask";
  auto x = Vec(args[0], name == "abs");
  auto dtype = x->GetDType();
  if (name == "abs") {
    CHECK(Float(dtype) || dtype == DataType::BF16 || dtype.IsSignedInt())
        << "reg.abs requires float or signed integer dtype";
  } else if (name == "relu") {
    CHECK(Float(dtype) || dtype == DataType::INT32) << "reg.relu requires FP16/FP32/INT32 dtype";
  } else if (name == "bitwise_not") {
    CHECK(Integer(dtype) || Float(dtype)) << "reg.bitwise_not requires integer or FP16/FP32 dtype";
  } else if (name != "neg") {
    CHECK(Float(dtype)) << "Transcendental VF requires FP16/FP32 dtype";
  }
  if (args.size() == 2) Mask(args[1], x);
  Pmode(kwargs);
  return x;
}

TypePtr IntegerBinary(const Args& args, const Kwargs& kwargs, bool allow_merge) {
  CHECK(args.size() == 2 || args.size() == 3) << "Binary VF expects two vectors and optional mask";
  auto x = Vec(args[0]);
  auto y = Vec(args[1]);
  CHECK(Integer(x->GetDType())) << "Bitwise and shift operations require integer dtype";
  Match(x, y);
  if (args.size() == 3) Mask(args[2], x);
  if (allow_merge) {
    auto mode = GetStringKwarg(kwargs, "pmode", "zero");
    CHECK(mode == "zero" || mode == "merge") << "reg.bitwise_xor pmode must be zero or merge";
    CHECK(mode != "merge" || args.size() == 3) << "reg.bitwise_xor pmode=merge requires a mask";
  } else {
    Pmode(kwargs);
  }
  return x;
}

TypePtr ScalarOperation(const Args& args, const Kwargs& kwargs, const std::string& name) {
  CHECK(args.size() == 3) << "Scalar VF expects vector, scalar and mask";
  auto x = Vec(args[0], name == "adds" || name == "maximums" || name == "minimums" || name == "compares");
  auto scalar = As<ScalarType>(args[1]->GetType());
  bool shift = name == "shift_lefts" || name == "shift_rights";
  auto dtype = shift ? DataType::INT16 : x->GetDType();
  CHECK(scalar && scalar->dtype_ == dtype) << "Scalar dtype mismatch (shifts require i16)";
  if (shift) CHECK(Integer(x->GetDType())) << "Scalar shift requires integer dtype";
  if (name == "muls") CHECK(x->GetDType().GetBit() >= 16) << "reg.muls rejects 8-bit dtype";
  auto mask = Mask(args[2], x);
  Pmode(kwargs);
  if (name != "compares") return x;
  CheckComparison(x->GetDType(), kwargs, "reg.compares");
  return mask;
}

// A5 executes a grouped reduction natively only for these group counts, and
// only when the count divides the source lane count. Outside that set PTOAS has
// no layout to assign, so reject it here where the lane count is still visible
// in DSL terms rather than letting it fail during layout assignment.
bool GroupCount(int64_t groups) { return groups == 1 || groups == 2 || groups == 4 || groups == 8; }

TypePtr Reduction(const Args& args, const Kwargs& kwargs, const std::string& name) {
  CHECK(args.size() == 2) << "Reduction requires source and mask";
  auto x = Vec(args[0]);
  CHECK(x->GetDType().GetBit() >= 16) << "Reduction rejects 8-bit dtype";
  Mask(args[1], x);
  if (name == "reduce_sum" && Float(x->GetDType())) {
    CHECK(GetKwargOr<bool>(kwargs, "reassoc", false)) << "Floating reduce_sum requires reassoc=True";
  }
  // An absent group_size means a full reduction to one lane, the original
  // contract. Detect absence by key, not by a zero default: raw IR may pass
  // group_size explicitly, and a bogus 0 must be rejected rather than silently
  // degrading to a full reduction.
  const auto entry = std::find_if(kwargs.begin(), kwargs.end(),
                                  [](const auto& kwarg) { return kwarg.first == "group_size"; });
  if (entry == kwargs.end()) return std::make_shared<RegType>(1, x->GetDType(), RegKind::VecReg);
  const auto group_size = AnyCast<int>(entry->second, "group_size");
  CHECK(group_size > 0 && x->GetShape() % group_size == 0)
      << "reg." << name << " group_size must be positive and divide the " << x->GetShape() << " source lanes";
  const int64_t groups = x->GetShape() / group_size;
  CHECK(GroupCount(groups)) << "reg." << name << " supports 1, 2, 4 or 8 groups; group_size " << group_size
                            << " over " << x->GetShape() << " lanes requests " << groups;
  return std::make_shared<RegType>(groups, x->GetDType(), RegKind::VecReg);
}

TypePtr Fused(const Args& a, const Kwargs& k, const std::string& name) {
  const size_t inputs = (name == "axpy" || name == "mula") ? 3 : 2;
  CHECK(a.size() == inputs + 1 || (name == "mula" && a.size() == inputs))
      << "reg." << name << " has invalid operand count";
  auto x = Register(a[0], RegKind::VecReg);
  const auto dtype = x->GetDType();
  if (name == "mula") {
    CHECK(dtype != DataType::INT8 && dtype != DataType::UINT8)
        << "reg.mula requires floating-point or 16/32-bit integer registers";
  } else {
    CHECK(dtype == DataType::FP16 || dtype == DataType::FP32)
        << "reg." << name << " requires FP16/FP32 registers";
  }
  for (size_t i = 1; i < inputs; ++i) {
    if ((name == "axpy" && i == 2) || name == "lrelu") {
      Scalar(a[i], dtype);
    } else {
      Match(x, Register(a[i], RegKind::VecReg));
    }
  }
  if (a.size() > inputs) Mask(a.back(), x);
  Pmode(k);
  // EXPDIF widens its FP16 inputs; it is not a dtype-preserving binary op.
  if (name == "expdif") return std::make_shared<RegType>(x->GetShape(), DataType::FP32, RegKind::VecReg);
  return x;
}

TypePtr Paired(const Args& a, const Kwargs& k, const std::string& name) {
  const bool carry = name == "addc" || name == "subc" || name == "addcs" || name == "subcs";
  const bool carry_in = name == "addcs" || name == "subcs";
  const bool interleave = name == "intlv" || name == "dintlv";
  CHECK(a.size() == (carry_in ? 4 : 3) || (interleave && a.size() == 2))
      << "reg." << name << " has invalid operand count";
  auto x = Register(a[0], RegKind::VecReg);
  Match(x, Register(a[1], RegKind::VecReg));
  if (a.size() >= 3) Mask(a.back(), x);
  if (carry_in) Mask(a[2], x);
  if (carry || name == "mull") {
    CHECK(x->GetDType() == DataType::INT32 || x->GetDType() == DataType::UINT32)
        << "reg." << name << " requires INT32/UINT32 registers";
  }
  if (name == "mull") {
    CHECK(x->GetShape() == 64 || x->GetShape() == 128 || x->GetShape() == 256)
        << "reg.mull requires 64, 128, or 256 lanes";
  } else if (!carry) {
    CHECK(x->GetShape() % 2 == 0) << "Interleave/deinterleave require even lane counts";
  }
  if (!carry) Pmode(k);
  TypePtr second = carry ? std::make_shared<RegType>(x->GetShape(), DataType::BOOL, RegKind::MaskReg) : x;
  return std::make_shared<TupleType>(std::vector<TypePtr>{x, second});
}

TileTypePtr IndexedMemory(const Args& a, bool read) {
  // The index vector can repeat addresses and need not fit in the Tile's lane
  // count. Validate the storage geometry only; bounds and initialization of
  // active indexed addresses are runtime obligations, as with dynamic offsets.
  auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, a[0]->span_);
  const size_t base_index = read ? 3 : 4;
  // Shift the scalar pointer, not the unsigned lane indices. This preserves
  // narrow index ranges and lets dynamic row origins stay scalar arithmetic.
  auto base = a.size() > base_index ? a[base_index] : zero;
  auto tile = Memory({a[0], base}, 1, false);
  auto offsets = Register(a[1], RegKind::VecReg);
  CHECK(offsets->GetDType() == DataType::UINT16 || offsets->GetDType() == DataType::UINT32)
      << "Indexed register memory requires UINT16/UINT32 element offsets";
  // The physical indexed paths use 16-bit offsets for byte/halfword data,
  // and 32-bit offsets for word data. Byte gathers promote their result.
  const auto offset_dtype = tile->dtype_.GetBit() == 32 ? DataType::UINT32 : DataType::UINT16;
  CHECK(offsets->GetDType() == offset_dtype)
      << "Indexed memory requires UINT16 offsets for 8/16-bit data and UINT32 offsets for 32-bit data";
  Mask(a[read ? 2 : 3], offsets);
  if (!read) {
    auto value = Register(a[2], RegKind::VecReg);
    CHECK(value->GetShape() == offsets->GetShape()) << "Indexed value/offset lane mismatch";
    CHECK(value->GetDType() == tile->dtype_) << "Scatter dtype mismatch";
  }
  return tile;
}
}  // namespace

// Zero-operand fences are observable ordering effects, handled explicitly by DCE.
REGISTER_OP("reg.mem_bar")
    .set_op_category("RegOp")
    .set_reg_op("pto.mem_bar")
    .set_description("Order UB memory operations within a register scope")
    .no_argument()
    .set_attr<std::string>("kind")
    .f_deduce_type([](const Args& a, const Kwargs& k) -> TypePtr {
      CHECK(a.empty()) << "reg.mem_bar expects no operands";
      const auto kind = GetRequiredKwarg<std::string>(k, "kind", "reg.mem_bar");
      static const std::vector<std::string> kinds{
          "VV_ALL", "VST_VLD", "VLD_VST", "VST_VST", "VS_ALL", "VST_LD", "VLD_ST", "VST_ST",
          "SV_ALL", "ST_VLD",  "LD_VST",  "ST_VST",  "SS_ALL", "ST_LD",  "LD_ST",  "ST_ST"};
      CHECK(std::find(kinds.begin(), kinds.end(), kind) != kinds.end())
          << "Invalid reg.mem_bar kind: " << kind;
      return GetUnknownType();
    });

REGISTER_OP("reg.load")
    .set_op_category("RegOp")
    .set_description("Read contiguous or block-strided elements, or repeat one initialized Vec UB block")
    .set_reg_op("pto.vmi.vload")
    .add_argument("tile", "Source Vec Tile")
    .add_argument("offset", "Element offset")
    .set_attr<int>("lanes")
    .set_attr<int>("block_stride")
    .set_attr<bool>("repeat_block")
    .set_input_memory(0, MemorySpace::Vec)
    .set_arg_effect(0, ArgEffect::Read)
    .f_deduce_type([](const Args& a, const Kwargs& k) -> TypePtr {
      CHECK(a.size() == 2) << "reg.load expects tile, offset";
      auto lanes = Lanes(k);
      const int stride = GetKwargOr<int>(k, "block_stride", 1);
      auto tile = As<TileType>(a[0]->GetType());
      CHECK_SPAN(tile, a[0]->span_) << "reg.load requires a Vec Tile";
      int64_t extent = lanes;
      const bool has_stride =
          std::any_of(k.begin(), k.end(), [](const auto& kwarg) { return kwarg.first == "block_stride"; });
      if (GetKwargOr<bool>(k, "repeat_block", false)) {
        CHECK_SPAN(!has_stride, a[0]->span_) << "repeat_block cannot be combined with block_stride";
        CHECK_SPAN(lanes == 64 && (tile->dtype_ == DataType::FP32 || tile->dtype_ == DataType::UINT32),
                   a[0]->span_)
            << "repeat_block requires 64 FP32 or UINT32 lanes, got " << lanes << " "
            << tile->dtype_.ToString();
        CheckBlockLoadAlignment(*tile, a[1], "repeat_block");
        extent = kRepeatBlockElements;
      } else if (has_stride) {
        if (tile->dtype_ == DataType::FP8E4M3FN) {
          // A typed E4M3 VSLDB reads eight complete blocks into one physical register.
          CHECK_SPAN(lanes == 256, a[1]->span_)
              << "FP8E4M3FN block-strided reg.load requires 256 lanes, got " << lanes;
          CheckBlockLoadAlignment(*tile, a[1], "FP8E4M3FN block-strided");
        } else {
          CHECK_SPAN(TransferDType(tile->dtype_), a[0]->span_) << "Unsupported block-strided load dtype";
        }
        const auto bytes = static_cast<int64_t>(tile->dtype_.GetByte());
        // VSLDB operates in whole 32-byte blocks. Bound all bytes of every
        // active block instead of assuming an element mask protects a tail.
        CHECK_SPAN(lanes % (32 / bytes) == 0, a[0]->span_)
            << "block-strided reg.load requires whole 32-byte blocks";
        extent = BlockStrideExtent(tile->dtype_, lanes, stride, a[0]->span_);
      }
      auto t = Memory(a, extent, true, /*linear_destination=*/false, DirectAccess::Load, stride);
      return std::make_shared<RegType>(lanes, t->dtype_, RegKind::VecReg);
    });
REGISTER_OP("reg.store")
    .set_op_category("RegOp")
    .set_description("Write active lanes in contiguous or block-strided Vec UB storage")
    .set_reg_op("pto.vmi.vstore")
    .add_argument("tile", "Destination Vec Tile")
    .add_argument("offset", "Element offset")
    .add_argument("value", "VecReg value")
    .add_argument("mask", "Optional MaskReg")
    .set_attr<int>("block_stride")
    .set_arg_effect(0, ArgEffect::Write)
    .set_input_memory(0, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .set_output_reuses_input(0)
    .f_deduce_type([](const Args& a, const Kwargs& k) -> TypePtr {
      CHECK(a.size() == 3 || a.size() == 4) << "reg.store expects tile, offset, value, optional mask";
      auto v = As<RegType>(a[2]->GetType());
      CHECK_SPAN(v && v->GetRegKind() == RegKind::VecReg, a[2]->span_) << "Expected VecReg";
      CHECK_SPAN(TransferDType(v->GetDType()), a[2]->span_) << "Unsupported register store dtype";
      const int stride = GetKwargOr<int>(k, "block_stride", 1);
      const auto extent = BlockStrideExtent(v->GetDType(), v->GetShape(), stride, a[0]->span_);
      auto t = Memory(a, extent, false, /*linear_destination=*/false, DirectAccess::Store, stride);
      CHECK(t->dtype_ == v->GetDType()) << "Store dtype mismatch";
      if (a.size() == 4) {
        CHECK(Register(a[3], RegKind::MaskReg)->GetShape() == v->GetShape()) << "Mask lane mismatch";
      }
      return t;
    });

// These operations share their exact operand and attribute contract. Keeping
// the declaration and inference in one loop prevents accidental promotion drift.
static bool RegisterArithmetic() {
  for (const auto& name : {"add", "sub", "mul", "div", "minimum", "maximum"}) {
    auto& e = OpRegistry::GetInstance().Register(std::string("reg.") + name);
    e.set_op_category("RegOp")
        .set_description("Same-type register arithmetic with inactive-zero lanes")
        .set_reg_op(std::string("pto.vmi.") + (std::string(name) == "minimum"   ? "vmin"
                                               : std::string(name) == "maximum" ? "vmax"
                                                                                : std::string("v") + name))
        .add_argument("lhs", "VecReg")
        .add_argument("rhs", "VecReg")
        .add_argument("mask", "Optional MaskReg")
        .set_attr<std::string>("pmode")
        .no_arg_writes()
        .f_deduce_type([name](const Args& a, const Kwargs& k) { return Binary(a, k, name); });
  }
  return true;
}
static const bool arithmetic_registered = RegisterArithmetic();

REGISTER_OP("reg.convert")
    .set_op_category("RegOp")
    .set_description("Explicit whitelist register conversion")
    .set_reg_op("pto.vmi.vcvt")
    .add_argument("value", "VecReg")
    .add_argument("mask", "Optional MaskReg matching the source lanes")
    .set_attr<DataType>("dtype")
    .set_attr<std::string>("rounding")
    .set_attr<bool>("saturate")
    .no_arg_writes()
    .f_deduce_type(Convert);

REGISTER_OP("reg.interpret_cast")
    .set_op_category("RegOp")
    .set_description("Reinterpret register bits without numeric conversion")
    .set_reg_op("pto.vmi.vinterpret_cast")
    .add_argument("value", "VecReg")
    .set_attr<DataType>("dtype")
    .no_arg_writes()
    .f_deduce_type([](const Args& a, const Kwargs& k) -> TypePtr {
      CHECK(a.size() == 1) << "reg.interpret_cast expects one VecReg";
      auto x = Register(a[0], RegKind::VecReg, true);
      auto dtype = GetRequiredKwarg<DataType>(k, "dtype", "reg.interpret_cast");
      CHECK(!x->GetDType().IsPackedFp4() || dtype == DataType::UINT8)
          << "Packed FP4 can only be reinterpreted as UINT8 storage; use reg.convert for numeric decoding";
      CHECK(Supported(dtype)) << "Unsupported reinterpret destination dtype";
      const auto source_bits = static_cast<int64_t>(x->GetDType().GetBit());
      const auto target_bits = static_cast<int64_t>(dtype.GetBit());
      INTERNAL_CHECK(source_bits > 0 && target_bits > 0) << "Supported register widths must be positive";
      CHECK(x->GetShape() <= std::numeric_limits<int64_t>::max() / source_bits)
          << "Reinterpret total bit count is too large";
      const int64_t bits = x->GetShape() * source_bits;
      CHECK(bits % target_bits == 0) << "Reinterpret total bits must form whole destination lanes";
      CHECK(bits / target_bits <= std::numeric_limits<int>::max())
          << "Reinterpret result lane count is too large";
      return std::make_shared<RegType>(bits / target_bits, dtype, RegKind::VecReg);
    });

REGISTER_OP("reg.group_broadcast")
    .set_op_category("RegOp")
    .set_description("Broadcast one group-slot lane back across each logical group")
    .set_reg_op("pto.vmi.group_broadcast")
    .add_argument("value", "VecReg holding one lane per group")
    .set_attr<int>("lanes")
    .no_arg_writes()
    .f_deduce_type([](const Args& a, const Kwargs& k) -> TypePtr {
      CHECK(a.size() == 1) << "reg.group_broadcast expects one VecReg";
      auto x = Vec(a[0]);
      // The group count is the source lane count: this op consumes exactly the
      // grouped-reduction result, so passing num_groups separately could only
      // disagree with it. `lanes` is the width to expand back to.
      const auto lanes = Lanes(k);
      CHECK(GroupCount(x->GetShape()))
          << "reg.group_broadcast source must hold 1, 2, 4 or 8 group lanes, got " << x->GetShape();
      CHECK(lanes % x->GetShape() == 0) << "reg.group_broadcast requires the " << x->GetShape()
                                        << " groups to divide the " << lanes << " result lanes";
      return std::make_shared<RegType>(lanes, x->GetDType(), RegKind::VecReg);
    });

REGISTER_OP("reg.create_group_mask")
    .set_op_category("RegOp")
    .set_description("Activate a prefix within each logical lane group")
    .set_reg_op("pto.vmi.create_group_mask")
    .add_argument("active_elems_per_group", "INDEX scalar")
    .set_attr<int>("num_groups")
    .set_attr<int>("group_size")
    .no_arg_writes()
    .f_deduce_type([](const Args& a, const Kwargs& k) -> TypePtr {
      CHECK(a.size() == 1) << "reg.create_group_mask expects one INDEX scalar";
      Scalar(a[0], DataType::INDEX);
      const auto groups = GetRequiredKwarg<int>(k, "num_groups", "reg.create_group_mask");
      const auto size = GetRequiredKwarg<int>(k, "group_size", "reg.create_group_mask");
      CHECK(groups > 0 && size > 0 && groups <= std::numeric_limits<int>::max() / size)
          << "Grouped mask requires positive num_groups and group_size with representable lane count";
      if (auto active = As<ConstInt>(a[0])) {
        CHECK_SPAN(active->value_ >= 0 && active->value_ <= size, a[0]->span_)
            << "active_elems_per_group must be in [0, group_size]";
      } else {
        CHECK_SPAN((size & (size - 1)) == 0, a[0]->span_)
            << "reg.create_group_mask with a runtime count requires a power-of-two group_size, got " << size
            << ". Use a constant active_elems_per_group for this group_size.";
      }
      return std::make_shared<RegType>(groups * size, DataType::BOOL, RegKind::MaskReg);
    });

static bool RegisterHistograms() {
  for (const auto& name : {"chist", "dhist"}) {
    OpRegistry::GetInstance()
        .Register(std::string("reg.") + name)
        .set_op_category("RegOp")
        .set_description("Accumulate masked UINT8 histogram counts into UINT16 bins")
        .set_reg_op(std::string("pto.vmi.v") + name)
        .add_argument("acc", "UINT16 VecReg with 128 or 256 bins")
        .add_argument("source", "UINT8 VecReg")
        .add_argument("mask", "MaskReg selecting source lanes")
        .no_arg_writes()
        .f_deduce_type([](const Args& a, const Kwargs&) -> TypePtr {
          CHECK(a.size() == 3) << "Histogram expects accumulator, source and mask";
          auto acc = Register(a[0], RegKind::VecReg);
          auto source = Register(a[1], RegKind::VecReg);
          CHECK(acc->GetDType() == DataType::UINT16 && (acc->GetShape() == 128 || acc->GetShape() == 256))
              << "Histogram accumulator must be UINT16 with 128 or 256 bins";
          CHECK(source->GetDType() == DataType::UINT8) << "Histogram source must be UINT8";
          Mask(a[2], source);
          return acc;
        });
  }
  return true;
}
static const bool histograms_registered = RegisterHistograms();

static bool RegisterGenerators() {
  for (const auto& name : {"broadcast", "index_gen", "full_mask", "active_mask"}) {
    auto& e = OpRegistry::GetInstance().Register(std::string("reg.") + name);
    e.set_op_category("RegOp")
        .set_description("Register or mask generator")
        .set_reg_op(std::string(name) == "broadcast"   ? "pto.vmi.vbrc"
                    : std::string(name) == "index_gen" ? "pto.vmi.vci"
                    : std::string(name) == "full_mask" ? "pto.vmi.pset"
                                                       : "pto.vmi.create_mask")
        .set_attr<int>("lanes")
        .no_arg_writes();
    std::string op(name);
    if (op == "full_mask") {
      e.no_argument();
    } else {
      e.add_argument("value", "Scalar input");
    }
    if (op == "broadcast") e.add_argument("mask", "Optional destination MaskReg");
    if (op == "broadcast" || op == "index_gen") e.set_attr<DataType>("dtype");
    if (op == "index_gen") e.set_attr<std::string>("order");
    e.f_deduce_type([op](const Args& a, const Kwargs& k) -> TypePtr {
      CHECK(a.size() == (op == "full_mask" ? 0 : 1) || (op == "broadcast" && a.size() == 2))
          << "Invalid generator operand count";
      int n = Lanes(k);
      bool mask = op == "full_mask" || op == "active_mask";
      auto dtype = mask ? DataType::BOOL : GetRequiredKwarg<DataType>(k, "dtype", "reg");
      if (!mask) {
        CHECK(Supported(dtype)) << "Unsupported generator dtype";
        if (op == "broadcast" && As<RegType>(a[0]->GetType())) {
          // Broadcast reductions directly without a UB store/load or scalar transfer.
          auto value = Register(a[0], RegKind::VecReg);
          CHECK(value->GetShape() == 1) << "Register broadcast requires a one-lane VecReg";
          CHECK(value->GetDType() == dtype) << "Register broadcast dtype mismatch";
        } else {
          Scalar(a[0], dtype);
        }
      }
      if (op == "active_mask") {
        auto t = As<ScalarType>(a[0]->GetType());
        CHECK(t && t->dtype_ == DataType::INDEX) << "active_lanes must be INDEX";
        // Runtime counts are caller-bounded; retain early checks for constants.
        if (auto active = As<ConstInt>(a[0])) {
          CHECK(active->value_ >= 0 && active->value_ <= n) << "active_lanes must be in [0, lanes]";
        }
      }
      if (op == "index_gen") {
        // A5 VCI has no BF16 form. Reject at the shared schema boundary so
        // DSL, Builder and raw-IR verification fail before reaching codegen.
        CHECK_SPAN(dtype != DataType::BF16, a[0]->span_)
            << "reg.index_gen does not support BF16 VCI; use an integer index dtype";
        auto order = GetStringKwarg(k, "order", "ascending");
        CHECK(order == "ascending" || order == "descending")
            << "reg.index_gen order must be ascending or descending";
      }
      auto result = std::make_shared<RegType>(n, dtype, mask ? RegKind::MaskReg : RegKind::VecReg);
      if (op == "broadcast" && a.size() == 2) Mask(a[1], result);
      return result;
    });
  }
  return true;
}
static const bool generators_registered = RegisterGenerators();

REGISTER_OP("reg.duplicate_highest")
    .set_op_category("RegOp")
    .set_description("Broadcast the highest lane of one physical vector to active destination lanes")
    .set_reg_op("pto.vmi.vselr")
    .add_argument("value", "Full 256-byte VecReg")
    .add_argument("mask", "Optional destination MaskReg")
    .no_arg_writes()
    .f_deduce_type([](const Args& args, const Kwargs&) -> TypePtr {
      CHECK(args.size() == 1 || args.size() == 2)
          << "reg.duplicate_highest expects a value and optional mask";
      auto value = Register(args[0], RegKind::VecReg);
      CHECK_SPAN(value->GetShape() == static_cast<int64_t>(256 / value->GetDType().GetByte()), args[0]->span_)
          << "reg.duplicate_highest requires one full 256-byte register";
      if (args.size() == 2) Mask(args[1], value);
      return value;
    });

REGISTER_OP("reg.mask_prefix_sum")
    .set_op_category("RegOp")
    .set_description("Exclusive prefix count of a 64-lane predicate mask")
    .set_reg_op("pto.vmi.active_prefix_index")
    .add_argument("mask", "64-lane MaskReg")
    .no_arg_writes()
    .f_deduce_type([](const Args& args, const Kwargs&) -> TypePtr {
      CHECK(args.size() == 1) << "reg.mask_prefix_sum expects one mask";
      auto mask = Register(args[0], RegKind::MaskReg);
      CHECK_SPAN(mask->GetShape() == 64, args[0]->span_) << "reg.mask_prefix_sum requires a 64-lane mask";
      return std::make_shared<RegType>(mask->GetShape(), DataType::INT32, RegKind::VecReg);
    });

REGISTER_OP("reg.compare")
    .set_op_category("RegOp")
    .set_description("Seeded register comparison")
    .set_reg_op("pto.vmi.vcmp")
    .add_argument("lhs", "VecReg")
    .add_argument("rhs", "VecReg")
    .add_argument("seed", "MaskReg")
    .set_attr<std::string>("predicate")
    .no_arg_writes()
    .f_deduce_type([](const Args& a, const Kwargs& k) -> TypePtr {
      CHECK(a.size() == 3) << "reg.compare expects lhs, rhs, seed";
      auto x = Register(a[0], RegKind::VecReg);
      Match(x, Register(a[1], RegKind::VecReg));
      auto m = Register(a[2], RegKind::MaskReg);
      CHECK(m->GetShape() == x->GetShape()) << "Mask lane mismatch";
      CheckComparison(x->GetDType(), k, "reg.compare");
      return m;
    });
REGISTER_OP("reg.select")
    .set_op_category("RegOp")
    .set_description("Select register lanes")
    .set_reg_op("pto.vmi.vsel")
    .add_argument("mask", "MaskReg")
    .add_argument("true_value", "VecReg")
    .add_argument("false_value", "VecReg")
    .no_arg_writes()
    .f_deduce_type([](const Args& a, const Kwargs&) -> TypePtr {
      CHECK(a.size() == 3) << "reg.select expects mask, true_value, false_value";
      auto m = Register(a[0], RegKind::MaskReg);
      auto v = Register(a[1], RegKind::VecReg);
      Match(v, Register(a[2], RegKind::VecReg));
      CHECK(v->GetShape() == m->GetShape()) << "Mask lane mismatch";
      return v;
    });
REGISTER_OP("reg.copy")
    .set_op_category("RegOp")
    .set_description("Copy active vector lanes, preserving inactive destination lanes")
    .set_reg_op("pto.vmi.vsel")
    .add_argument("dst", "Destination VecReg")
    .add_argument("src", "Source VecReg")
    .add_argument("mask", "MaskReg")
    .no_arg_writes()
    .f_deduce_type([](const Args& a, const Kwargs&) -> TypePtr {
      CHECK(a.size() == 3) << "reg.copy expects dst, src, mask";
      auto dst = Register(a[0], RegKind::VecReg);
      Match(dst, Register(a[1], RegKind::VecReg));
      Mask(a[2], dst);
      return dst;
    });
REGISTER_OP("reg.copy_mask")
    .set_op_category("RegOp")
    .set_description("Copy active predicate lanes and clear inactive lanes")
    .set_reg_op("pto.vmi.vand")
    .add_argument("src_mask", "Source MaskReg")
    .add_argument("control_mask", "Control MaskReg")
    .no_arg_writes()
    .f_deduce_type([](const Args& a, const Kwargs&) -> TypePtr {
      CHECK(a.size() == 2) << "reg.copy_mask expects src_mask, control_mask";
      auto src = Register(a[0], RegKind::MaskReg);
      Match(src, Register(a[1], RegKind::MaskReg));
      return src;
    });
static bool RegisterMaskLogic() {
  for (const auto& name : {"and", "or", "xor", "not"}) {
    std::string op(name);
    auto& e = OpRegistry::GetInstance().Register("reg.mask_" + op);
    e.set_op_category("RegOp")
        .set_description("Boolean mask logic")
        .set_reg_op("pto.vmi.v" + op)
        .add_argument("lhs", "MaskReg")
        .no_arg_writes();
    if (op != "not") e.add_argument("rhs", "MaskReg");
    const bool accepts_control = op == "not" || op == "or";
    if (accepts_control) e.add_argument("control_mask", "Optional governing MaskReg");
    e.f_deduce_type([op, accepts_control](const Args& a, const Kwargs&) -> TypePtr {
      const size_t inputs = op == "not" ? 1 : 2;
      CHECK(a.size() == inputs || (accepts_control && a.size() == inputs + 1))
          << "Invalid mask operand count";
      auto m = Register(a[0], RegKind::MaskReg);
      for (size_t i = 1; i < a.size(); ++i) Match(m, Register(a[i], RegKind::MaskReg));
      return m;
    });
  }
  return true;
}
static const bool masks_registered = RegisterMaskLogic();

static bool RegisterComputeFamilies() {
  for (const auto& [name, opcode] :
       std::vector<std::pair<std::string, std::string>>{{"abs", "vabs"},
                                                        {"neg", "vneg"},
                                                        {"relu", "vrelu"},
                                                        {"exp", "vexp"},
                                                        {"log", "vln"},
                                                        {"sqrt", "vsqrt"},
                                                        {"bitwise_not", "vnot"}}) {
    OpRegistry::GetInstance()
        .Register("reg." + name)
        .set_op_category("RegOp")
        .set_description("Predicated lane-wise unary VF operation")
        .set_reg_op("pto.vmi." + opcode)
        .add_argument("value", "VecReg")
        .add_argument("mask", "Optional MaskReg")
        .set_attr<std::string>("pmode")
        .no_arg_writes()
        .f_deduce_type([op_name = name](const Args& args, const Kwargs& kwargs) {
          return Unary(args, kwargs, op_name);
        });
  }
  for (const auto& [name, opcode] :
       std::vector<std::pair<std::string, std::string>>{{"bitwise_and", "vand"},
                                                        {"bitwise_or", "vor"},
                                                        {"bitwise_xor", "vxor"},
                                                        {"shift_left", "vshl"},
                                                        {"shift_right", "vshr"}}) {
    OpRegistry::GetInstance()
        .Register("reg." + name)
        .set_op_category("RegOp")
        .set_description("Predicated integer binary VF operation")
        .set_reg_op("pto.vmi." + opcode)
        .add_argument("lhs", "VecReg")
        .add_argument("rhs", "VecReg")
        .add_argument("mask", "Optional MaskReg")
        .set_attr<std::string>("pmode")
        .no_arg_writes()
        .f_deduce_type([allow_merge = name == "bitwise_xor"](const Args& args, const Kwargs& kwargs) {
          return IntegerBinary(args, kwargs, allow_merge);
        });
  }
  for (const auto& [name, opcode] :
       std::vector<std::pair<std::string, std::string>>{{"adds", "vadds"},
                                                        {"muls", "vmuls"},
                                                        {"maximums", "vmaxs"},
                                                        {"minimums", "vmins"},
                                                        {"shift_lefts", "vshls"},
                                                        {"shift_rights", "vshrs"},
                                                        {"compares", "vcmps"}}) {
    auto& entry = OpRegistry::GetInstance().Register("reg." + name);
    entry.set_op_category("RegOp")
        .set_description("Seeded vector-scalar VF operation")
        .set_reg_op("pto.vmi." + opcode)
        .add_argument("value", "VecReg")
        .add_argument("scalar", "Scalar")
        .add_argument("mask", "MaskReg")
        .no_arg_writes()
        .f_deduce_type([op_name = name](const Args& args, const Kwargs& kwargs) {
          return ScalarOperation(args, kwargs, op_name);
        });
    if (name == "compares") {
      entry.set_attr<std::string>("predicate");
    } else {
      entry.set_attr<std::string>("pmode");
    }
  }
  for (const auto& [name, opcode] : std::vector<std::pair<std::string, std::string>>{
           {"reduce_sum", "vcadd"}, {"reduce_max", "vcmax"}, {"reduce_min", "vcmin"}}) {
    auto& entry = OpRegistry::GetInstance().Register("reg." + name);
    entry.set_op_category("RegOp")
        .set_description("Masked reduction to one lane, or to one lane per logical group")
        .set_reg_op("pto.vmi." + opcode)
        .add_argument("value", "VecReg")
        .add_argument("mask", "MaskReg")
        .set_attr<int>("group_size")
        .no_arg_writes()
        .f_deduce_type([op_name = name](const Args& args, const Kwargs& kwargs) {
          return Reduction(args, kwargs, op_name);
        });
    if (name == "reduce_sum") {
      entry.set_attr<bool>("reassoc");
    }
  }
  return true;
}
static const bool compute_families_registered = RegisterComputeFamilies();

REGISTER_OP("reg.gather_lanes")
    .set_op_category("RegOp")
    .set_description("Dynamic register lane permutation")
    .set_reg_op("pto.vmi.vselr")
    .add_argument("value", "VecReg")
    .add_argument("indices", "VecReg")
    .no_arg_writes()
    .f_deduce_type([](const Args& args, const Kwargs&) -> TypePtr {
      CHECK(args.size() == 2) << "gather_lanes requires source and indices";
      auto x = Vec(args[0]);
      auto indices = Vec(args[1]);
      auto width = x->GetDType().GetBit();
      CHECK(Integer(indices->GetDType()) && indices->GetDType().GetBit() == width) << "Index width mismatch";
      CHECK(indices->GetShape() == x->GetShape()) << "Index lane mismatch";
      CHECK(x->GetShape() == 64 || (width <= 16 && x->GetShape() == 128) ||
            (width == 8 && x->GetShape() == 256))
          << "Unsupported vselr lane count";
      return x;
    });

static bool RegisterFusedOps() {
  for (const std::string name : {"expdif", "axpy", "mula", "lrelu", "prelu"}) {
    auto& e = OpRegistry::GetInstance().Register("reg." + name);
    e.set_op_category("RegOp")
        .set_reg_op("pto.vmi.v" + name)
        .set_description("Fused register arithmetic/activation")
        .add_argument(name == "mula" ? "acc" : "x", "VecReg");
    if (name == "mula") {
      e.add_argument("lhs", "VecReg").add_argument("rhs", "VecReg");
    } else if (name == "axpy") {
      e.add_argument("acc", "VecReg").add_argument("alpha", "Matching float scalar");
    } else {
      e.add_argument(name == "lrelu" ? "slope" : (name == "prelu" ? "alpha" : "max_value"),
                     name == "lrelu" ? "Matching float scalar" : "VecReg");
    }
    e.add_argument("mask", "MaskReg (optional for mula)")
        .set_attr<std::string>("pmode")
        .no_arg_writes()
        .f_deduce_type([name](const Args& a, const Kwargs& k) { return Fused(a, k, name); });
  }
  return true;
}
static const bool fused_registered = RegisterFusedOps();

static bool RegisterPairedOps() {
  for (const std::string name : {"mull", "addc", "subc", "addcs", "subcs", "intlv", "dintlv"}) {
    auto& e = OpRegistry::GetInstance().Register("reg." + name);
    e.set_op_category("RegOp")
        .set_reg_op("pto.vmi.v" + name)
        .set_description("Two-result register operation")
        .add_argument("lhs", "VecReg")
        .add_argument("rhs", "VecReg");
    if (name == "addcs" || name == "subcs") e.add_argument("carry_in", "Carry/not-borrow MaskReg");
    e.add_argument("mask", name == "intlv" || name == "dintlv" ? "Optional MaskReg" : "MaskReg")
        .set_output_arity(2)
        .no_arg_writes();
    if (name == "mull" || name == "intlv" || name == "dintlv") e.set_attr<std::string>("pmode");
    e.f_deduce_type([name](const Args& a, const Kwargs& k) { return Paired(a, k, name); });
  }
  return true;
}
static const bool paired_registered = RegisterPairedOps();

REGISTER_OP("reg.gather")
    .set_op_category("RegOp")
    .set_reg_op("pto.vmi.vgather")
    .set_description("Masked indexed UB read with element offsets")
    .add_argument("tile", "Source Vec Tile")
    .add_argument("offsets", "Unsigned index VecReg")
    .add_argument("mask", "MaskReg")
    .add_argument("base_offset", "Optional scalar INDEX element offset")
    .set_attr<std::string>("pmode")
    .set_input_memory(0, MemorySpace::Vec)
    .set_arg_effect(0, ArgEffect::Read)
    .f_deduce_type([](const Args& a, const Kwargs& k) -> TypePtr {
      CHECK(a.size() == 3 || a.size() == 4) << "reg.gather expects tile, offsets, mask, optional base_offset";
      auto tile = IndexedMemory(a, true);
      auto indices = Register(a[1], RegKind::VecReg);
      auto dtype = tile->dtype_;
      // The byte gather form zero-extends, including signed byte sources.
      if (dtype == DataType::INT8) dtype = DataType::INT16;
      if (dtype == DataType::UINT8) dtype = DataType::UINT16;
      CHECK(indices->GetDType() != DataType::UINT16 || dtype.GetBit() == 16)
          << "UINT16 gather offsets require 16-bit results";
      Pmode(k);
      return std::make_shared<RegType>(indices->GetShape(), dtype, RegKind::VecReg);
    });
REGISTER_OP("reg.scatter")
    .set_op_category("RegOp")
    .set_reg_op("pto.vmi.vscatter")
    .set_description("Masked indexed UB write; return destination alias")
    .add_argument("tile", "Destination Vec Tile")
    .add_argument("offsets", "Unsigned index VecReg")
    .add_argument("value", "VecReg")
    .add_argument("mask", "MaskReg")
    .add_argument("base_offset", "Optional scalar INDEX element offset")
    .set_input_memory(0, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .set_arg_effect(0, ArgEffect::Write)
    .set_output_reuses_input(0)
    .f_deduce_type([](const Args& a, const Kwargs&) -> TypePtr {
      CHECK(a.size() == 4 || a.size() == 5)
          << "reg.scatter expects tile, offsets, value, mask, optional base_offset";
      return IndexedMemory(a, false);
    });

// A stream is represented by explicit state edges, including through loop
// carries. It is not an ordinary Tile version or a per-call compress_store.
REGISTER_OP("reg.squeeze")
    .set_op_category("RegOp")
    .set_description("Pack selected UINT16/UINT32 lanes in stable order")
    .set_reg_op("pto.vmi.compress")
    .add_argument("value", "One physical UINT16/UINT32 VecReg")
    .add_argument("mask", "Matching MaskReg")
    .no_arg_writes()
    .f_deduce_type([](const Args& a, const Kwargs&) -> TypePtr {
      CHECK(a.size() == 2) << "reg.squeeze expects value and mask";
      auto value = Register(a[0], RegKind::VecReg);
      const auto dtype = value->GetDType();
      CHECK(dtype == DataType::UINT16 || dtype == DataType::UINT32) << "reg.squeeze requires UINT16/UINT32";
      const auto bytes = dtype.GetByte();
      CHECK(bytes > 0 && value->GetShape() == 256 / bytes)
          << "reg.squeeze requires one full 256-byte register";
      CHECK(Register(a[1], RegKind::MaskReg)->GetShape() == value->GetShape())
          << "Squeeze mask lane mismatch";
      return value;
    });

REGISTER_OP("reg.squeeze_store_init")
    .set_op_category("RegOp")
    .set_description("Initialize a region-local UReg squeeze-store state")
    .set_reg_op("pto.addptr")
    .add_argument("dst", "Destination Vec Tile")
    .add_argument("offset", "Initial element offset")
    .set_input_memory(0, MemorySpace::Vec)
    .no_arg_writes()
    .f_deduce_type([](const Args& a, const Kwargs&) -> TypePtr {
      CHECK(a.size() == 2) << "squeeze_store_init expects destination and offset";
      auto tile = Memory(a, 0, false, /*linear_destination=*/true);
      CHECK(tile->dtype_ == DataType::UINT16 || tile->dtype_ == DataType::UINT32)
          << "squeeze_store requires UINT16/UINT32 destination";
      return RegType::GetUReg();
    });

REGISTER_OP("reg.squeeze_store_step")
    .set_op_category("RegOp")
    .set_description("Append selected lanes and return the next UReg squeeze-store state")
    .set_reg_op("pto.vmi.compress_store")
    .add_argument("ureg", "Current UReg squeeze-store state")
    .add_argument("dst", "The stream destination")
    .add_argument("value", "One physical UINT16/UINT32 VecReg")
    .add_argument("mask", "Matching MaskReg")
    .set_input_memory(1, MemorySpace::Vec)
    .set_arg_effect(1, ArgEffect::Write)
    .f_deduce_type([](const Args& a, const Kwargs& k) -> TypePtr {
      CHECK(a.size() == 4) << "squeeze_store_step expects UReg value, destination, VecReg and MaskReg";
      CHECK(IsURegType(a[0]->GetType())) << "Expected current UReg squeeze-store state";
      auto packed = OpRegistry::GetInstance().Create("reg.squeeze", {a[2], a[3]}, k, a[2]->span_);
      auto tile = As<TileType>(a[1]->GetType());
      CHECK(tile && tile->GetMemorySpace() == MemorySpace::Vec) << "Expected Vec Tile destination";
      CHECK(tile->dtype_ == As<RegType>(packed->GetType())->GetDType())
          << "Squeeze destination dtype mismatch";
      CHECK(IsLinearContiguousVecTile(*tile))
          << "squeeze_store destination must have a contiguous linear Vec Tile view; flatten the Tile or "
             "use a contiguous row-major view";
      return RegType::GetUReg();
    });

REGISTER_OP("reg.squeeze_store_flush")
    .set_op_category("RegOp")
    .set_description("Finalize the UReg squeeze-store state and return the destination alias")
    .set_reg_op("pto.vmi.compress_store")  // PTOAS flushes the last append when its pointer is dead.
    .add_argument("ureg", "Final UReg squeeze-store state")
    .add_argument("dst", "The stream destination")
    .set_input_memory(1, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .set_arg_effect(1, ArgEffect::Write)
    .set_output_reuses_input(1)
    .f_deduce_type([](const Args& a, const Kwargs&) -> TypePtr {
      CHECK(a.size() == 2) << "squeeze_store_flush expects final UReg value and destination";
      CHECK(IsURegType(a[0]->GetType())) << "Expected final UReg squeeze-store state";
      auto tile = As<TileType>(a[1]->GetType());
      CHECK(tile && tile->GetMemorySpace() == MemorySpace::Vec &&
            (tile->dtype_ == DataType::UINT16 || tile->dtype_ == DataType::UINT32))
          << "Expected UINT16/UINT32 Vec Tile destination";
      CHECK(IsLinearContiguousVecTile(*tile))
          << "squeeze_store destination must have a contiguous linear Vec Tile view; flatten the Tile or "
             "use a contiguous row-major view";
      return tile;
    });

REGISTER_OP("reg.squeeze_store_status")
    .set_op_category("RegOp")
    .set_description("Store the flushed squeeze stream's byte count in the first UINT32 of a Vec Tile")
    .set_reg_op("pto.sprsts")
    .add_argument("flushed", "SSA result of the latest squeeze_store_flush")
    .add_argument("dst", "UINT32 status destination")
    .set_input_memory(0, MemorySpace::Vec)
    .set_input_memory(1, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .set_arg_effect(1, ArgEffect::Write)
    .set_output_reuses_input(1)
    .f_deduce_type([](const Args& a, const Kwargs&) -> TypePtr {
      CHECK(a.size() == 2) << "squeeze_store_status expects the flushed Tile and a status Tile";
      auto flushed = As<TileType>(a[0]->GetType());
      CHECK(flushed && flushed->GetMemorySpace() == MemorySpace::Vec &&
            (flushed->dtype_ == DataType::UINT16 || flushed->dtype_ == DataType::UINT32))
          << "squeeze_store_status requires a flushed UINT16/UINT32 Vec Tile";
      auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, a[1]->span_);
      auto dst = Memory({a[1], zero}, 1, /*read=*/false, /*linear_destination=*/true);
      CHECK(dst->dtype_ == DataType::UINT32) << "squeeze_store_status requires a UINT32 status Tile";
      return dst;
    });

std::optional<size_t> RegStoreTargetIndex(const CallPtr& call) {
  if (IsOp(call, "reg.store") || IsOp(call, "reg.scatter")) return 0;
  if (IsOp(call, "reg.squeeze_store_step") || IsOp(call, "reg.squeeze_store_flush") ||
      IsOp(call, "reg.squeeze_store_status")) {
    return 1;
  }
  return std::nullopt;
}

bool IsRegMemoryAccess(const CallPtr& call) {
  return IsOp(call, "reg.load") || IsOp(call, "reg.gather") || RegStoreTargetIndex(call).has_value();
}

RegMemoryEffect GetRegMemoryEffect(const CallPtr& call) {
  if (IsOp(call, "reg.squeeze_store_step") || IsOp(call, "reg.squeeze_store_flush")) {
    (void)OpRegistry::GetInstance().Create(call->op_->name_, call->args_, call->kwargs_, call->span_);
    auto tile = As<TileType>(call->args_[1]->GetType());
    // Selected counts and the post-updated cursor are dynamic. Neither a full
    // Tile overwrite nor initialization of its untouched tail can be inferred.
    return {call->args_[1],   tile->memref_ ? (*tile->memref_)->base_ : nullptr,
            ArgEffect::Write, std::nullopt,
            std::nullopt,     IsOp(call, "reg.squeeze_store_step") ? call->args_[3] : nullptr};
  }

  CHECK(IsRegMemoryAccess(call)) << "Expected register memory operation";
  // This query is public and can receive a manually created Call. Validate
  // operand arity and types before indexing, even if its result type is forged.
  auto validated =
      OpRegistry::GetInstance().Create(call->op_->name_, call->args_, call->kwargs_, call->span_);
  bool load = IsOp(call, "reg.load") || IsOp(call, "reg.gather");
  bool indexed = IsOp(call, "reg.gather") || IsOp(call, "reg.scatter");
  const bool status = IsOp(call, "reg.squeeze_store_status");
  const auto& target = call->args_[status ? 1 : 0];
  auto tile = As<TileType>(target->GetType());
  // SPRSTS writes one word at the status view origin, without a lane mask.
  int64_t extent = 1;
  if (!status) {
    auto reg = As<RegType>(load ? validated->GetType() : call->args_[2]->GetType());
    INTERNAL_CHECK_SPAN(reg, call->span_) << "Register memory effect requires a vector value";
    extent = GetKwargOr<bool>(call->kwargs_, "repeat_block", false) ? kRepeatBlockElements : reg->GetShape();
  }
  const auto stride = GetKwargOr<int>(call->kwargs_, "block_stride", 1);
  if (stride != 1) {
    extent = BlockStrideExtent(tile->dtype_, extent, stride, call->span_);
  }
  // Endpoints are half-open ELEMENT coordinates relative to MemRef.base,
  // including both byte_offset / element_bytes and the TileView origin.
  // An absent root or endpoint means unknown, never an empty/zero access.
  // Optional static initialization analysis converts these coordinates to
  // bytes; codegen emits the pointer-relative offset independently.
  RegMemoryEffect result{
      target,
      tile->memref_ ? (*tile->memref_)->base_ : nullptr,
      load ? ArgEffect::Read : ArgEffect::Write,
      std::nullopt,
      std::nullopt,
      indexed ? call->args_[load ? 2 : 3] : (call->args_.size() == 4 ? call->args_[3] : nullptr)};
  // An index vector describes an unknown set, never a contiguous lane interval.
  if (indexed) return result;
  auto offset =
      status ? std::make_shared<ConstInt>(0, DataType::INDEX, call->span_) : As<ConstInt>(call->args_[1]);
  ExprPtr base = tile->tile_view_ ? tile->tile_view_->start_offset : nullptr;
  auto base_const = As<ConstInt>(base);
  if (offset && (!base || base_const)) {
    int64_t start = base_const ? base_const->value_ : 0;
    if (tile->memref_) {
      auto bytes = As<ConstInt>((*tile->memref_)->byte_offset_);
      int64_t element_bytes = static_cast<int64_t>(tile->dtype_.GetByte());
      if (!bytes || bytes->value_ < 0 || bytes->value_ % element_bytes != 0 ||
          start > std::numeric_limits<int64_t>::max() - bytes->value_ / element_bytes) {
        return result;
      }
      start += bytes->value_ / element_bytes;
    }
    if (start >= 0 && offset->value_ >= 0 && start <= std::numeric_limits<int64_t>::max() - offset->value_ &&
        start + offset->value_ <= std::numeric_limits<int64_t>::max() - extent) {
      result.begin = start + offset->value_;
      result.end = *result.begin + extent;
    }
  }
  // TODO(reg-vmi-generalize): carry symbolic ranges for optional analysis of
  // dynamic accesses. Unknown endpoints already pass through to PTOAS VMI.
  return result;
}
}  // namespace pypto::ir
