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

#include "pypto/codegen/pto/pto_type_utils.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace codegen {

using ir::As;

std::string FormatMatmulTf32Attr(const ir::CallPtr& call, bool supports_tf32) {
  const auto mode = call->GetKwarg<std::string>("tf32_mode", "");
  if (mode.empty()) return "";
  CHECK_SPAN(supports_tf32, call->span_)
      << call->op_->name_ << " tf32_mode requires the Ascend950 PTO backend";
  INTERNAL_CHECK_SPAN(mode == "round_even" || mode == "round_away", call->span_)
      << "Internal error: invalid matmul tf32_mode '" << mode << "'";
  return " {tf32_mode = #pto<tf32_mode " + mode + ">}";
}

bool UsesImplicitColumnTensorLayout(const ir::TensorType& tensor) {
  const auto layout = tensor.tensor_view_ ? tensor.tensor_view_->layout : ir::TensorLayout::ND;
  return tensor.shape_.size() >= 2 && ir::IsConstValue(tensor.shape_.back(), 1) &&
         !ir::IsMxTensorLayout(layout) && !ir::IsConvTensorLayout(layout) && !tensor.dtype_.IsPackedFp4();
}

std::string DataTypeToMLIR(DataType dtype) {
  if (dtype == DataType::FP32) {
    return "f32";
  } else if (dtype == DataType::FP16) {
    return "f16";
  } else if (dtype == DataType::BF16) {
    return "bf16";
  } else if (dtype == DataType::FP8E4M3FN) {
    // PTOAS v0.48 tile_buf dtype spelling (lowercase f8e4m3 does not parse).
    return "f8E4M3FN";
  } else if (dtype == DataType::FP8E5M2) {
    return "f8E5M2";
  } else if (dtype == DataType::FP8E8M0) {
    // Bare `f8E8M0` does not parse; PTOAS v0.48+ requires the dialect type.
    // EmitC maps loc=scaling + !pto.f8E8M0 → TileType::ScaleLeft/ScaleRight
    // (ui8 would wrongly become Fixpipe TileType::Scaling).
    return "!pto.f8E8M0";
  } else if (dtype == DataType::HF8) {
    return "!pto.hif8";
  } else if (dtype == DataType::FP4E2M1X2) {
    // Packed FP4 custom types require the PTO dialect prefix in every context.
    return "!pto.f4E2M1x2";
  } else if (dtype == DataType::FP4E1M2X2) {
    return "!pto.f4E1M2x2";
  } else if (dtype == DataType::INT32) {
    return "i32";
  } else if (dtype == DataType::UINT32) {
    return "ui32";
  } else if (dtype == DataType::INDEX) {
    return "index";
  } else if (dtype == DataType::INT64) {
    return "i64";
  } else if (dtype == DataType::UINT64) {
    return "ui64";
  } else if (dtype == DataType::INT8) {
    return "i8";
  } else if (dtype == DataType::UINT8) {
    return "ui8";
  } else if (dtype == DataType::INT16) {
    return "i16";
  } else if (dtype == DataType::UINT16) {
    return "ui16";
  } else if (dtype == DataType::BOOL) {
    return "i1";
  } else {
    throw ValueError("Invalid DataType value");
  }
}

std::string FormatLocalArrayTypeString(const ir::ArrayType& array_type) {
  auto extent = As<ir::ConstInt>(array_type.extent());
  CHECK(extent) << "array element extent must be a compile-time ConstInt for incore codegen";
  CHECK(array_type.dtype_ != DataType::TASK_ID)
      << "TASK_ID arrays are an orchestration-only construct (runtime dependency tracking) "
         "and cannot be lowered to an incore !pto.local_array";
  std::ostringstream oss;
  oss << "!pto.local_array<" << extent->value_ << "x" << DataTypeToMLIR(array_type.dtype_) << ">";
  return oss.str();
}

std::string MemorySpaceToMLIR(ir::MemorySpace space) {
  if (space == ir::MemorySpace::DDR) {
    return "gm";
  } else if (space == ir::MemorySpace::Vec) {
    return "vec";
  } else if (space == ir::MemorySpace::Mat) {
    return "mat";
  } else if (space == ir::MemorySpace::Left) {
    return "left";
  } else if (space == ir::MemorySpace::Right) {
    return "right";
  } else if (space == ir::MemorySpace::Acc) {
    return "acc";
  } else if (space == ir::MemorySpace::Bias) {
    return "bias";
  } else if (space == ir::MemorySpace::Scaling || space == ir::MemorySpace::LeftScale ||
             space == ir::MemorySpace::RightScale) {
    // PTOAS v0.48 exposes a single MLIR loc `scaling` for scale / fixpipe buffers
    // (TileType::ScaleLeft/ScaleRight are not yet distinct tile_buf locs).
    return "scaling";
  } else {
    throw ValueError("Invalid MemorySpace value");
  }
}

const char* TileLayoutToStr(ir::TileLayout layout) {
  switch (layout) {
    case ir::TileLayout::none_box:
      return "none_box";
    case ir::TileLayout::row_major:
      return "row_major";
    case ir::TileLayout::col_major:
      return "col_major";
    default:
      INTERNAL_CHECK(false) << "Unknown TileLayout: " << static_cast<int>(layout);
      return "";
  }
}

std::optional<size_t> GetPtoFp4LogicalAxis(const std::string& loc, const std::string& dtype_str,
                                           ir::TileLayout blayout, int64_t physical_rows) {
  if ((loc != "mat" && loc != "left" && loc != "right") ||
      (dtype_str != DataTypeToMLIR(DataType::FP4E2M1X2) &&
       dtype_str != DataTypeToMLIR(DataType::FP4E1M2X2))) {
    return std::nullopt;
  }
  // See GetMatmulLogicalShape: the one-row L0A vector path packs K.
  if (loc == "left" && physical_rows == 1) return 1;
  return blayout == ir::TileLayout::col_major ? 0 : 1;
}

std::vector<ir::ExprPtr> GetPtoTileCoordinates(const ir::TileType& tile,
                                               const std::vector<ir::ExprPtr>& coordinates) {
  const auto space = tile.GetMemorySpace();
  INTERNAL_CHECK(space) << "Internal error: PTO tile coordinates require a memory space";
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(tile);
  auto result = coordinates;
  const auto rows = tile.shape_.empty() ? nullptr : As<ir::ConstInt>(tile.shape_[0]);
  if (auto axis = GetPtoFp4LogicalAxis(MemorySpaceToMLIR(*space), DataTypeToMLIR(tile.dtype_), view.blayout,
                                       rows ? rows->value_ : 0)) {
    INTERNAL_CHECK(result.size() == 2) << "Internal error: packed Cube coordinates must be rank two";
    result[*axis] =
        ir::AdjustPackedFp4CastLastDim({result[*axis]}, tile.dtype_, DataType::FP32, ir::Span::unknown())[0];
  }
  return result;
}

std::string FormatTileBufTypeString(const std::string& loc, const std::string& dtype_str, int64_t rows,
                                    int64_t cols, ir::TileLayout blayout, ir::TileLayout slayout,
                                    uint64_t fractal, ir::PadValue pad, ir::CompactMode compact,
                                    int64_t v_row, int64_t v_col, bool v_row_dynamic, bool v_col_dynamic) {
  // IR shapes and memory planning count byte carriers. PTOAS v0.72 keeps
  // Cube tile dimensions logical (GitCode PTOAS !381); Vec/GM still count
  // carriers. Convert only the serialized descriptor, never its allocation.
  if (auto axis = GetPtoFp4LogicalAxis(loc, dtype_str, blayout, rows)) {
    if (*axis == 0) {
      rows *= 2;
      v_row *= 2;
    } else {
      cols *= 2;
      v_col *= 2;
    }
  }
  std::ostringstream oss;
  oss << "!pto.tile_buf<loc=" << loc << ", dtype=" << dtype_str;
  oss << ", rows=" << rows << ", cols=" << cols;
  oss << ", v_row=" << (v_row_dynamic ? "?" : std::to_string(v_row));
  oss << ", v_col=" << (v_col_dynamic ? "?" : std::to_string(v_col));
  oss << ", blayout=" << TileLayoutToStr(blayout);
  oss << ", slayout=" << TileLayoutToStr(slayout);
  oss << ", fractal=" << fractal;
  oss << ", pad=" << static_cast<int>(pad);
  if (compact != ir::CompactMode::null) {
    oss << ", compact=" << static_cast<int>(compact);
  }
  oss << ">";
  return oss.str();
}

std::string FormatMultiTileBufTypeString(const std::string& slot_type_str, uint64_t count) {
  INTERNAL_CHECK(count >= kMinMultiTileBufSlots && count <= kMaxMultiTileBufSlots)
      << "Internal error: multi_tile_buf count must be in [" << kMinMultiTileBufSlots << ", "
      << kMaxMultiTileBufSlots << "], got " << count;
  std::ostringstream oss;
  oss << "!pto.multi_tile_buf<" << slot_type_str << ", count=" << count << ">";
  return oss.str();
}

namespace {

/// Bytes a boxed fractal row is aligned to, mirroring PTOAS' `kAlignedBytes`.
constexpr int64_t kBoxAlignedBytes = 32;

/// Box granularity PTOAS derives for @p fractal / @p slayout, or nullopt when
/// the layout is one this rule does not cover (see `CheckBoxedTileExtents`).
std::optional<std::pair<int64_t, int64_t>> BoxGranularity(uint64_t fractal, ir::TileLayout slayout,
                                                          int64_t elem_bytes) {
  if (fractal == ir::tile_view_semantics::kAccFractal) {
    return std::pair<int64_t, int64_t>{16, 16};
  }
  if (fractal != 512 || elem_bytes <= 0 || kBoxAlignedBytes % elem_bytes != 0) {
    // The MX-scale fractal carries its own contract, and a carrier wider than
    // the alignment has no whole-box grid; PTOAS diagnoses both itself.
    return std::nullopt;
  }
  const int64_t packed = kBoxAlignedBytes / elem_bytes;
  if (slayout == ir::TileLayout::row_major) return std::pair<int64_t, int64_t>{16, packed};
  if (slayout == ir::TileLayout::col_major) return std::pair<int64_t, int64_t>{packed, 16};
  return std::nullopt;
}

}  // namespace

void CheckBoxedTileExtents(const ir::TileType& tile_type, const TileTypeComponents& components,
                           const ir::Span* span) {
  // A non-boxed tile is addressed as a flat run of bytes; the box rule is not
  // about it. (PTOAS checks a byte-size alignment there instead.)
  if (components.slayout == ir::TileLayout::none_box) return;

  // `ExtractTileTypeInfo` falls back to its struct default for a dimension that
  // is not a `ConstInt`, so a dynamic physical extent would be checked -- and
  // emitted -- as that placeholder instead of as itself. `InitMemRef` (pass 34)
  // already refuses a dynamic `TileType::shape_`, so reaching codegen with one
  // is a pass bug, not user input.
  for (const auto& dim : tile_type.shape_) {
    INTERNAL_CHECK(As<ir::ConstInt>(dim))
        << "Internal error: a boxed tile reached codegen with a dynamic physical extent ("
        << ir::PythonPrint(dim)
        << "); InitMemRef requires a static TileType::shape_, with any runtime extent in TileView";
  }
  CheckBoxedTileExtents(tile_type.dtype_, tile_type.GetMemorySpace(), components, span);
}

void CheckBoxedTileExtents(const DataType& dtype, std::optional<ir::MemorySpace> space,
                           const TileTypeComponents& components, const ir::Span* span) {
  if (components.slayout == ir::TileLayout::none_box) return;
  const int64_t bits = static_cast<int64_t>(ir::storage_size::GetStorageBitWidth(dtype));
  if (bits <= 0 || bits % 8 != 0) return;  // sub-byte carrier: not this rule
  auto box = BoxGranularity(components.fractal, components.slayout, bits / 8);
  if (!box) return;
  // Plain locals rather than a structured binding: the lambda below captures
  // them, which C++17 does not allow for binding names.
  // BoxGranularity uses bytes. Convert each logical FP4 box to the
  // carrier units of TileTypeComponents on the axis packed in this space.
  const auto axis = GetPtoFp4LogicalAxis(space ? MemorySpaceToMLIR(*space) : "", components.dtype_str,
                                         components.blayout, components.rows);
  const int64_t logical_rows = box->first * (axis && components.slayout == ir::TileLayout::col_major ? 2 : 1);
  const int64_t logical_cols =
      box->second * (axis && components.slayout == ir::TileLayout::row_major ? 2 : 1);
  const int64_t inner_rows = logical_rows / (axis == 0 ? 2 : 1);
  const int64_t inner_cols = logical_cols / (axis == 1 ? 2 : 1);

  const std::string where = space.has_value() ? ir::MemorySpaceToString(*space) : std::string("unresolved");
  auto report = [&](const char* axis, int64_t extent, int64_t inner) {
    const int64_t padded = (extent + inner - 1) / inner * inner;
    // The span is optional: some allocations are hoisted out of any single
    // statement, and a location-less message still names the tile.
    CHECK_SPAN(false, span != nullptr ? *span : ir::Span("", 0, 0))
        << "a " << where << " tile of physical shape [" << components.rows << ", " << components.cols
        << "] and dtype " << dtype.ToString() << " must be a whole number of " << inner_rows << "x"
        << inner_cols << " fractal boxes, but its " << axis << " extent " << extent
        << " is not a multiple of " << inner
        << ". PTO addresses a boxed tile one box at a time, so a partial box has no address. The "
           "*logical* extent is free -- allocate "
        << padded << " on that axis and declare " << extent
        << " as the tile's valid_shape (`valid_shape=` on pl.load / pl.tile.create + "
           "pl.set_validshape), which moves and computes only the real data. A tensor-level "
           "pl.matmul / pl.matmul_acc does this for its M axis automatically.";
  };

  // PTOAS exempts the row axis for Vec (unboxed rows) and for a single-row tile
  // (the NZ map degenerates); the column rule always applies.
  const bool row_exempt = (space.has_value() && *space == ir::MemorySpace::Vec) || components.rows == 1;
  if (!row_exempt && inner_rows > 0 && components.rows % inner_rows != 0) {
    report("row", components.rows, inner_rows);
  }
  if (inner_cols > 0 && components.cols % inner_cols != 0) {
    report("column", components.cols, inner_cols);
  }
}

void CheckFlatTileExtents(const ir::TileType& tile_type, const TileTypeComponents& components,
                          const ir::Span* span) {
  // The boxed rule owns everything else; these two partition the tiles.
  if (components.slayout != ir::TileLayout::none_box) return;

  const DataType& dtype = tile_type.dtype_;
  const int64_t bits = static_cast<int64_t>(ir::storage_size::GetStorageBitWidth(dtype));
  if (bits <= 0 || bits % 8 != 0) return;  // sub-byte carrier: not this rule
  const int64_t elem_bytes = bits / 8;

  // `blayout` names the contiguous axis: row_major runs along the columns,
  // col_major along the rows. Any other value is a layout this rule does not
  // model, so leave it to PTOAS rather than guess.
  const bool row_major = components.blayout == ir::TileLayout::row_major;
  if (!row_major && components.blayout != ir::TileLayout::col_major) return;

  // `ExtractTileTypeInfo` substitutes its struct default for a non-ConstInt
  // dimension, so checking one would report the placeholder rather than the
  // tile. Only a statically known extent is this check's business.
  const size_t axis = row_major ? 1 : 0;
  if (tile_type.shape_.size() <= axis || !As<ir::ConstInt>(tile_type.shape_[axis])) return;

  const int64_t extent = row_major ? components.cols : components.rows;
  const int64_t extent_bytes = extent * elem_bytes;
  if (extent_bytes > 0 && extent_bytes % kBoxAlignedBytes == 0) return;

  const auto space = tile_type.GetMemorySpace();
  const std::string where = space.has_value() ? ir::MemorySpaceToString(*space) : std::string("unresolved");
  const int64_t per_unit = kBoxAlignedBytes / elem_bytes;  // elem_bytes divides 32 for every byte dtype
  const int64_t padded = (extent + per_unit - 1) / per_unit * per_unit;
  const char* axis_name = row_major ? "column" : "row";

  // A warning, not a CHECK. The rule is real and PTOAS enforces it, but the
  // default pipeline still emits tiles that break it -- a ragged FP16 ring tail
  // lands physically [1, 17] rather than padded to [1, 32]. Hard-failing here
  // would reject the compiler's own output, so PTOAS stays the gate and PyPTO
  // adds the location and the remedy that its message lacks. Promote this to
  // CHECK_SPAN once the producer passes pad their physical extents; the
  // accompanying tests already pin both readings.
  const ir::Span where_span = span != nullptr ? *span : ir::Span("", 0, 0);
  LOG_WARN << "[FlatTileExtents] " << where_span.to_string() << ": "
           << "a " << where << " tile of physical shape [" << components.rows << ", " << components.cols
           << "] and dtype " << dtype.ToString() << " is addressed as a flat run of bytes, so its "
           << axis_name << " extent must span a whole number of " << kBoxAlignedBytes << "-byte units, but "
           << extent << " x " << elem_bytes << " = " << extent_bytes
           << " bytes is not. PTO takes the contiguous axis (" << (row_major ? "row_major" : "col_major")
           << " makes that the " << axis_name << "s) in " << kBoxAlignedBytes << "-byte steps, so "
           << per_unit << " elements of " << dtype.ToString()
           << " is the smallest addressable extent -- a [1, 1], [2, 2] "
              "or [4, 4] FP32 tile is equally unallocatable, this is not about the shape being a vector. "
              "The *logical* extent is free: allocate "
           << padded << " on that axis and declare " << extent
           << " as the tile's valid_shape (`valid_shape=` on pl.load / pl.tile.create + pl.set_validshape), "
              "which moves and computes only the real data. A single-element operand is usually better read "
              "as a scalar instead -- `pl.read(t, [i, 0])` feeds the scalar form of the op (pl.mul, pl.adds, "
              "...) with no tile at all, which is the spelling to reach for when the tile exists only to "
              "carry one value into a broadcast.";
}

TileTypeComponents ExtractTileTypeInfo(const ir::TileType& tile_type, const std::string& dtype_str_override) {
  TileTypeComponents c;
  c.dtype_str = dtype_str_override.empty() ? DataTypeToMLIR(tile_type.dtype_) : dtype_str_override;

  // Effective view encodes implicit defaults for the memory space (Mat/Right/Acc).
  // Packed FP4 dimensions already count byte carriers in every memory space.
  ir::TileView view = ir::tile_view_semantics::GetEffectiveTileView(tile_type);

  // PTO tiles are 2D. A rank>2 tile has no `rows`/`cols` to read: taking the
  // first two dimensions and dropping the rest silently shrinks the tile
  // ([2, 8, 128] would render as rows=2, cols=8 -- 16 elements instead of
  // 2048), which either mis-sizes an allocation or makes ptoas reject a
  // `pto.treshape` for a total-byte-size mismatch. `FlattenTileNdTo2D` (pass
  // 14) collapses every InCore tile to `[product(leading), last]` and its
  // `TileOps2D` verifier enforces that, so reaching here with rank>2 is a pass
  // bug rather than user input.
  INTERNAL_CHECK(tile_type.shape_.size() <= 2)
      << "Internal error: a rank-" << tile_type.shape_.size() << " tile " << ir::FormatShape(tile_type.shape_)
      << " reached PTO codegen; PTO tile_buf is 2D, so FlattenTileNdTo2D must have collapsed it to "
         "[product(leading dims), last dim] first";

  if (tile_type.shape_.size() >= 2) {
    if (auto c0 = As<ir::ConstInt>(tile_type.shape_[0])) c.rows = c0->value_;
    if (auto c1 = As<ir::ConstInt>(tile_type.shape_[1])) c.cols = c1->value_;
  } else if (tile_type.shape_.size() == 1) {
    if (auto c0 = As<ir::ConstInt>(tile_type.shape_[0])) {
      c.rows = 1;
      c.cols = c0->value_;
    }
  }
  // Valid extent is always conveyed dynamically via `valid_row` / `valid_col`
  // operands on `pto.alloc_tile`; the type string therefore always reads
  // `v_row=?, v_col=?`.  Subview result types infer static valid dims via
  // InferSubviewTileTypeComponents (in pto_ops_common.cpp) separately.
  c.v_row = c.rows;
  c.v_col = c.cols;
  c.v_row_dynamic = true;
  c.v_col_dynamic = true;

  if (const auto pitch = ir::tile_view_semantics::DenseVectorPitch(tile_type)) {
    (view.blayout == ir::TileLayout::col_major ? c.rows : c.cols) = *pitch;
  }
  c.blayout = view.blayout;
  c.slayout = view.slayout;
  c.fractal = view.fractal;
  c.pad = view.pad;
  c.compact = view.compact;
  return c;
}

int64_t EncodeFixpipePreQuant(double scale, const DataType& dst) {
  // pto-isa `SET_QUANT_SCALAR_IMPL`: the register word is the FP32 scale's bit
  // pattern, zero-extended. The scale is narrowed to float first -- that is the
  // precision the hardware multiplies in, so rounding it here rather than at the
  // device keeps the emitted constant and the executed scale the same value.
  const auto narrowed = static_cast<float>(scale);
  uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(narrowed), "FP32 scale must be 4 bytes to bit-cast");
  std::memcpy(&bits, &narrowed, sizeof(bits));
  auto word = static_cast<uint64_t>(bits);
  // Byte-sized destinations carry their signedness in bit 46; wider ones have no
  // such field and must leave it clear. pto-isa sets the bit for `int8_t` only,
  // so `uint8_t` and the byte-sized float formats (hf8, fp8e4m3) leave it clear.
  if (dst.GetBit() == 8) {
    constexpr uint64_t kSignBit = uint64_t{1} << 46;
    word = (word & ~kSignBit) | (dst == DataType::INT8 ? kSignBit : uint64_t{0});
  }
  return static_cast<int64_t>(word);
}

}  // namespace codegen
}  // namespace pypto
