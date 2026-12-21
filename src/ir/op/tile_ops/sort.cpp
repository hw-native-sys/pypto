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
 * @file sort.cpp
 * @brief Sorting tile operations (Sort32, MrgSort and A5 direct UB sorts)
 *
 * This file implements sort operations for tile-level programming.
 * Sort32 sorts fixed-size 32-element blocks and maps to pto.tsort32.
 * MrgSort merges 4 pre-sorted lists and maps to pto.tmrgsort (format2).
 */

#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/op/sort_utils.h"

namespace pypto {
namespace ir {

// Helper to get kwargs value with optional default
template <typename T>
static T GetKwarg(const std::vector<std::pair<std::string, std::any>>& kwargs, const std::string& key,
                  const std::optional<T>& default_value = std::nullopt) {
  for (const auto& [k, v] : kwargs) {
    if (k == key) {
      return AnyCast<T>(v, "kwarg key: " + key);
    }
  }
  if (default_value) {
    return *default_value;
  }
  throw ValueError("Missing kwarg: " + key);
}

TypePtr DeduceTileSort32Type(const std::vector<ExprPtr>& args,
                             const std::vector<std::pair<std::string, std::any>>& kwargs,
                             const std::string& op_name) {
  CHECK(args.size() == 2 || args.size() == 3)
      << "The operator " << op_name << " requires 2 or 3 arguments (src, idx[, tmp]), but got "
      << args.size();

  // First arg: src tile (f16 or f32)
  auto src_type = As<TileType>(args[0]->GetType());
  CHECK(src_type) << "The operator " << op_name << " requires first argument to be a TileType, but got "
                  << args[0]->GetType()->TypeName();
  CHECK(src_type->dtype_ == DataType::FP16 || src_type->dtype_ == DataType::FP32)
      << "The operator " << op_name << " requires src dtype to be FP16 or FP32, but got "
      << src_type->dtype_.ToString();

  // Second arg: idx tile — one index per src element, so it is shaped like src.
  // TSORT32 pairs src[i] with idx[i] positionally; an idx that does not cover src
  // reads past its own buffer, and a wider one silently ignores the tail. State the
  // relation in the type so it is enforced once here instead of per consumer
  // (gh#2612 -- LowerAutoVectorSplit is otherwise blind to this operand and cannot
  // tell a legal full-width one from per-lane data left un-sharded).
  //
  // Only a PROVABLE mismatch is an error; an undecidable symbolic relation is left
  // to the backend, so dynamic extents keep working exactly as before.
  auto idx_type = As<TileType>(args[1]->GetType());
  CHECK(idx_type) << "The operator " << op_name << " requires second argument to be a TileType, but got "
                  << args[1]->GetType()->TypeName();
  CHECK(idx_type->shape_.size() == src_type->shape_.size())
      << "The operator " << op_name << " requires idx to have the same rank as src (one index per element), "
      << "but got idx rank " << idx_type->shape_.size() << " against src rank " << src_type->shape_.size();
  for (size_t d = 0; d < src_type->shape_.size(); ++d) {
    CHECK(ProveValidExtentEqual(idx_type->shape_[d], src_type->shape_[d]) != ProofResult::kFalse)
        << "The operator " << op_name << " requires idx to have the same shape as src (one index per "
        << "element), but got idx shape " << FormatShape(idx_type->shape_) << " against src shape "
        << FormatShape(src_type->shape_);
  }

  if (args.size() == 3) {
    auto tmp_type = As<TileType>(args[2]->GetType());
    CHECK(tmp_type) << "The operator " << op_name
                    << " requires optional third argument 'tmp' to be a TileType, but got "
                    << args[2]->GetType()->TypeName();
    CHECK(tmp_type->dtype_ == src_type->dtype_)
        << "The operator " << op_name << " requires tmp dtype to match src dtype ("
        << src_type->dtype_.ToString() << "), but got " << tmp_type->dtype_.ToString();
  }

  // TSORT32 stores 8-byte value-index pairs: 2 FP32 or 4 FP16 elements.
  const auto& input_shape = src_type->shape_;
  CHECK(!input_shape.empty()) << "The operator " << op_name << " requires non-empty input shape";
  const auto output_shape = GetSort32OutputShape(input_shape, src_type->dtype_, args[0]->span_);
  const auto output_valid_shape =
      GetSort32OutputShape(GetValidShape(src_type), src_type->dtype_, args[0]->span_);

  TileView tile_view;
  tile_view.valid_shape = output_valid_shape;
  InheritTileViewLayout(tile_view, src_type);
  return std::make_shared<TileType>(output_shape, src_type->dtype_, std::nullopt, tile_view);
}

// ============================================================================
// Registration for Sort Operations
// ============================================================================

REGISTER_OP("tile.sort32")
    .set_op_category("TileOp")
    .functional_execution_memory_access()
    .set_description("Sort fixed 32-element blocks (maps to pto.tsort32)")
    .add_argument("src", "Input value tile (TileType, f16 or f32)")
    .add_argument("idx", "Input index tile (TileType)")
    .add_argument("tmp", "Optional A2/A3 scratch tile (same dtype and capacity as src)")
    .set_input_memory(0, MemorySpace::Vec)
    .set_input_memory(1, MemorySpace::Vec)
    .set_input_memory(2, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .not_inplace_safe()
    // tmp IS exempt for the same target reason as tile.gather's: the "same dtype
    // and capacity as src" rule is an A2/A3 one that the PTOAS verifier already
    // enforces where the target is known. Rejecting here would break the form
    // A5 accepts to duplicate a check this pass cannot make accurately.
    .set_lane_invariant_arg(2)
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileSort32Type(args, kwargs, "tile.sort32");
    });

namespace {

using arith::TryEvaluateIntConstant;

// Direct A5 sort instructions walk adjacent records, with no stride or row
// descriptor. A single row keeps UB offsets independent of the physical pitch.
int64_t SortRowWidth(const ExprPtr& arg, const char* op, DataType dtype) {
  const auto tile = As<TileType>(arg->GetType());
  CHECK_SPAN(tile && tile->dtype_ == dtype, arg->span_)
      << op << " requires a " << dtype.ToString() << " tile";
  const auto& shape = tile->shape_;
  CHECK_SPAN(shape.size() == 2 && TryEvaluateIntConstant(shape[0]) == 1, arg->span_)
      << op << " requires a single-row tile, got " << FormatShape(shape);
  const auto cols = TryEvaluateIntConstant(shape[1]);
  CHECK_SPAN(cols && *cols > 0 && *cols <= std::numeric_limits<int>::max(), arg->span_)
      << op << " requires a positive static column count";
  return *cols;
}

DataType SortValueDtype(const ExprPtr& arg, const char* op) {
  const auto tile = As<TileType>(arg->GetType());
  CHECK_SPAN(tile && (tile->dtype_ == DataType::FP16 || tile->dtype_ == DataType::FP32), arg->span_)
      << op << " requires FP16 or FP32 values";
  return tile->dtype_;
}

// Widen *before* combining sizes: even counts that fit in uint8 can describe
// thousands of output columns. Fold static controls to keep static tile views.
ExprPtr SortIndex(const ExprPtr& value, const char* role) {
  const auto type = As<ScalarType>(value->GetType());
  CHECK_SPAN(type && type->dtype_.IsInt(), value->span_) << role << " must be an integer scalar";
  if (auto n = TryEvaluateIntConstant(value)) return arith::MakeConstInt(*n, DataType::INDEX);
  return type->dtype_ == DataType::INDEX ? value : MakeCast(value, DataType::INDEX, value->span_);
}

ExprPtr SortRepeats(const ExprPtr& value) {
  auto repeats = SortIndex(value, "repeat_times");
  if (auto n = TryEvaluateIntConstant(repeats)) {
    CHECK_SPAN(*n >= 1 && *n <= 255, value->span_) << "repeat_times must be in [1, 255], got " << *n;
  }
  return repeats;
}

TypePtr SortResult(DataType dtype, int64_t capacity, const ExprPtr& pairs) {
  const auto one = arith::MakeConstInt(1, DataType::INDEX);
  const auto factor = arith::MakeConstInt(GetSort32OutputWidthFactor(dtype), DataType::INDEX);
  TileView view;
  view.valid_shape = {one, SortIndex(MakeMul(pairs, factor), "valid width")};
  view.blayout = TileLayout::row_major;
  return std::make_shared<TileType>(std::vector<ExprPtr>{one, arith::MakeConstInt(capacity, DataType::INDEX)},
                                    dtype, std::nullopt, view);
}

TypePtr DeduceBitSortType(const std::vector<ExprPtr>& args,
                          const std::vector<std::pair<std::string, std::any>>&) {
  CHECK(args.size() == 3) << "tile.bitsort requires values, indices and repeat_times";
  const auto dtype = SortValueDtype(args[0], "tile.bitsort");
  const auto cols = SortRowWidth(args[0], "tile.bitsort", dtype);
  CHECK(SortRowWidth(args[1], "tile.bitsort indices", DataType::UINT32) == cols)
      << "tile.bitsort requires indices with the same shape as values";
  const auto repeats = SortRepeats(args[2]);
  CHECK(TryEvaluateIntConstant(repeats).value_or(1) <= cols / 32)
      << "tile.bitsort requires 32 input elements per repeat, got " << cols << " columns";
  return SortResult(dtype, cols * GetSort32OutputWidthFactor(dtype),
                    MakeMul(repeats, arith::MakeConstInt(32, DataType::INDEX)));
}

TypePtr DeduceMergeSortType(const std::vector<ExprPtr>& args,
                            const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == 7) << "tile.merge_sort requires four sources, lengths, offsets and repeat_times";
  const auto dtype = SortValueDtype(args[0], "tile.merge_sort");
  const int64_t factor = GetSort32OutputWidthFactor(dtype);
  const auto lengths = As<MakeTuple>(args[4]);
  const auto offsets = As<MakeTuple>(args[5]);
  CHECK(lengths && lengths->elements_.size() == 4 && offsets && offsets->elements_.size() == 4)
      << "tile.merge_sort requires four lengths and four offsets";
  const auto repeats = SortRepeats(args[6]);
  const auto count = TryEvaluateIntConstant(repeats);
  const bool exhausted = GetKwarg<bool>(kwargs, "exhausted", false);
  const int64_t capacity = GetKwarg<int>(kwargs, "out_cols");
  CHECK(capacity > 0 && capacity % factor == 0)
      << "tile.merge_sort out_cols must hold whole 8-byte pairs, got " << capacity;

  // Zero is a static channel selector. A dynamic length denotes an enabled
  // channel and must be positive. Check the smallest possible access when
  // some controls are unknown, including all repeats and the full write even
  // when the hardware can stop early.
  ExprPtr prefix;
  int64_t min_pairs = 0;
  size_t active = 0;
  std::array<ExprPtr, 4> sizes, starts;
  int64_t first_width = 0;
  for (size_t i = 0; i < 4; ++i) {
    auto width = SortRowWidth(args[i], "tile.merge_sort", dtype);
    // A preceding sort can leave the unused physical tail uninitialized.
    const auto valid = GetValidShape(As<TileType>(args[i]->GetType()));
    width = std::min(width, TryEvaluateIntConstant(valid[1]).value_or(width));
    if (i == 0) first_width = width;
    auto& length = sizes[i];
    auto& offset = starts[i];
    length = SortIndex(lengths->elements_[i], "tile.merge_sort length");
    offset = SortIndex(offsets->elements_[i], "tile.merge_sort offset");
    const auto n = TryEvaluateIntConstant(length);
    const auto start = TryEvaluateIntConstant(offset);
    const auto literal = As<ConstInt>(lengths->elements_[i]);
    if (literal && literal->value_ == 0) {
      CHECK(start == 0) << "tile.merge_sort disabled channels require offset 0";
      continue;
    }
    CHECK(i == active) << "tile.merge_sort only allows trailing disabled channels";
    CHECK(!n || (*n > 0 && *n <= 4095)) << "tile.merge_sort active lengths must be in [1, 4095]";
    CHECK(!start || (*start >= 0 && *start % factor == 0))
        << "tile.merge_sort offsets must be nonnegative and 8-byte aligned";
    CHECK(TryEvaluateIntConstant(valid[0]) != 0 && width >= 0 &&
          start.value_or(0) <= width - n.value_or(1) * factor)
        << "tile.merge_sort run " << i << " exceeds its valid source capacity";
    min_pairs += n.value_or(1);
    ++active;
    if (!prefix) {
      prefix = length;
    } else {
      prefix = exhausted ? MakeMin(prefix, length) : MakeAdd(prefix, length);
    }
  }
  CHECK(active >= 2) << "tile.merge_sort requires at least two active channels";
  if (count != 1) {
    // VMRGSORT4 advances all source addresses by one packed four-run
    // group. No stride field exists for repeating independent allocations.
    CHECK(active == 4 && !exhausted) << "tile.merge_sort repeats require four channels and exhausted=False";
    for (size_t i = 1; i < 4; ++i) {
      CHECK(args[i] == args[0] && ProveValidExtentEqual(sizes[0], sizes[i]) != ProofResult::kFalse)
          << "tile.merge_sort repeats require four equal runs in the same tile";
      const auto stride =
          MakeMul(sizes[0], arith::MakeConstInt(static_cast<int64_t>(i) * factor, DataType::INDEX));
      const auto expected = MakeAdd(starts[0], stride);
      CHECK(ProveValidExtentEqual(expected, starts[i]) != ProofResult::kFalse)
          << "tile.merge_sort repeats require adjacent runs";
    }
    CHECK(TryEvaluateIntConstant(starts[0]).value_or(0) <=
          first_width - min_pairs * count.value_or(1) * factor)
        << "tile.merge_sort repeated groups exceed the source capacity";
  }
  CHECK(min_pairs * count.value_or(1) <= capacity / factor)
      << "tile.merge_sort out_cols is too small for the full merge";
  return SortResult(dtype, capacity, count == 1 ? prefix : MakeMul(prefix, repeats));
}

}  // namespace

REGISTER_OP("tile.bitsort")
    .set_op_category("TileOp")
    .functional_execution_memory_access()
    .set_description("Sort consecutive 32-element runs on A5")
    .add_argument("values", "Single-row FP16 or FP32 tile")
    .add_argument("indices", "Matching UINT32 tile")
    .add_argument("repeat_times", "Number of groups of 32 pairs")
    .set_input_memory(0, MemorySpace::Vec)
    .set_input_memory(1, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .not_inplace_safe()
    .f_deduce_type(DeduceBitSortType);

REGISTER_OP("tile.merge_sort")
    .set_op_category("TileOp")
    .functional_execution_memory_access()
    .set_description("Merge two to four sorted UB runs on A5")
    .add_argument("src0", "First pair tile")
    .add_argument("src1", "Second pair tile")
    .add_argument("src2", "Third pair tile")
    .add_argument("src3", "Fourth pair tile")
    .add_argument("lengths", "Four run lengths in pairs")
    .add_argument("offsets", "Four offsets in storage elements")
    .add_argument("repeat_times", "Number of merge groups")
    .set_attr<int>("out_cols")
    .set_attr<bool>("exhausted")
    .set_input_memory(0, MemorySpace::Vec)
    .set_input_memory(1, MemorySpace::Vec)
    .set_input_memory(2, MemorySpace::Vec)
    .set_input_memory(3, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .not_inplace_safe()
    .f_deduce_type(DeduceMergeSortType);

// ============================================================================
// MrgSort: 2-4 way merge sort (format2) — maps to pto.tmrgsort
// ============================================================================

TypePtr DeduceTileMrgSortType(const std::vector<ExprPtr>& args,
                              const std::vector<std::pair<std::string, std::any>>& kwargs,
                              const std::string& op_name) {
  // Arg layout: (src0, ..., srcN-1, tmp)
  //   2-way: 3 args  (src0, src1, tmp)
  //   3-way: 4 args  (src0, src1, src2, tmp)
  //   4-way: 5 args  (src0, src1, src2, src3, tmp)
  //
  // The PTO ISA exposes the per-way "executed" status as a vector<4xi16>
  // output of pto.tmrgsort, not as a tile operand. Codegen synthesizes that
  // vector directly; no IR-level executed tile is needed.
  CHECK(args.size() >= 3 && args.size() <= 5)
      << "The operator " << op_name << " requires 3-5 arguments (2-4 srcs + tmp), but got " << args.size();

  size_t n_srcs = args.size() - 1;

  // src0: sorted input tile (f16 or f32)
  auto src0_type = As<TileType>(args[0]->GetType());
  CHECK(src0_type) << "The operator " << op_name << " requires argument 0 to be a TileType, but got "
                   << args[0]->GetType()->TypeName();
  CHECK(src0_type->dtype_ == DataType::FP16 || src0_type->dtype_ == DataType::FP32)
      << "The operator " << op_name << " requires src dtype to be FP16 or FP32, but got "
      << src0_type->dtype_.ToString();

  // src1..srcN-1: remaining source tiles — must match src0 dtype
  for (size_t i = 1; i < n_srcs; ++i) {
    auto src_type = As<TileType>(args[i]->GetType());
    CHECK(src_type) << "The operator " << op_name << " requires argument " << i
                    << " to be a TileType, but got " << args[i]->GetType()->TypeName();
    CHECK(src_type->dtype_ == src0_type->dtype_)
        << "The operator " << op_name << " requires all src tiles to have matching dtype, but argument " << i
        << " has " << src_type->dtype_.ToString() << " (expected " << src0_type->dtype_.ToString() << ")";
  }

  // tmp workspace tile (last arg)
  auto tmp_type = As<TileType>(args[n_srcs]->GetType());
  CHECK(tmp_type) << "The operator " << op_name << " requires argument " << n_srcs
                  << " (tmp) to be a TileType, but got " << args[n_srcs]->GetType()->TypeName();

  // kwarg: exhausted (bool, default false)
  [[maybe_unused]] bool exhausted = GetKwarg<bool>(kwargs, "exhausted", false);

  // Output shape matches tmp tile (the merge destination buffer)
  TileView tile_view;
  tile_view.valid_shape = tmp_type->shape_;
  InheritTileViewLayout(tile_view, src0_type);
  return std::make_shared<TileType>(tmp_type->shape_, src0_type->dtype_, std::nullopt, tile_view);
}

REGISTER_OP("tile.mrgsort_format2")
    .set_op_category("TileOp")
    .set_description(
        "Merge sort 2-4 sorted lists, format2 (maps to pto.tmrgsort). "
        "Args: (src0, src1[, src2[, src3]], tmp). "
        "2-way: 3 args, 3-way: 4 args, 4-way: 5 args.")
    .add_argument("src0", "First sorted input tile (FP16 or FP32)")
    .add_argument("src1", "Second sorted input tile")
    .add_argument("tmp_or_src2", "Third sorted input tile (3/4-way) or tmp workspace (2-way)")
    .add_argument("tmp_or_src3", "Fourth sorted input tile (4-way) or tmp workspace (3-way)")
    .add_argument("tmp", "(4-way only) Temporary workspace tile")
    .set_attr<bool>("exhausted")
    .set_input_memory(0, MemorySpace::Vec)
    .set_input_memory(1, MemorySpace::Vec)
    .set_input_memory(2, MemorySpace::Vec)
    .set_input_memory(3, MemorySpace::Vec)
    .set_input_memory(4, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .not_inplace_safe()
    // NOT declared lane-invariant: in the 5-argument (4-way) form where arg 4 is
    // the workspace, DeduceTileMrgSortType reads its extent, so a full-width one
    // beside halved inputs is already rejected by the auto-split pass's
    // type-consistency check. `tmp_or_src2` / `tmp_or_src3` are unclassifiable
    // for a different reason: which of them is workspace is decided by the
    // positional argument COUNT, not by a kwarg, so a per-position declaration
    // cannot express it. They stay undeclared, and the pass treats them as data.
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileMrgSortType(args, kwargs, "tile.mrgsort_format2");
    });

// ============================================================================
// MrgSort1: single-list merge sort (format1) — maps to pto.tmrgsort
// ============================================================================

TypePtr DeduceTileMrgSort1Type(const std::vector<ExprPtr>& args,
                               const std::vector<std::pair<std::string, std::any>>& kwargs,
                               const std::string& op_name) {
  CHECK(args.size() == 2) << "The operator " << op_name << " requires 2 arguments (src, block_len), but got "
                          << args.size();

  // arg0: src tile (f16 or f32)
  auto src_type = As<TileType>(args[0]->GetType());
  CHECK(src_type) << "The operator " << op_name << " requires argument 0 to be a TileType, but got "
                  << args[0]->GetType()->TypeName();
  CHECK(src_type->dtype_ == DataType::FP16 || src_type->dtype_ == DataType::FP32)
      << "The operator " << op_name << " requires src dtype to be FP16 or FP32, but got "
      << src_type->dtype_.ToString();

  // arg1: block_len (integer scalar)
  auto block_len_type = As<ScalarType>(args[1]->GetType());
  CHECK(block_len_type) << "The operator " << op_name
                        << " requires argument 1 (block_len) to be a ScalarType, but got "
                        << args[1]->GetType()->TypeName();
  CHECK(block_len_type->dtype_.IsInt())
      << "The operator " << op_name << " requires block_len to be an integer type, but got "
      << block_len_type->dtype_.ToString();

  // Validate constant block_len: must be a positive multiple of 64
  if (auto const_val = As<ConstInt>(args[1])) {
    CHECK(const_val->value_ > 0 && const_val->value_ % 64 == 0)
        << "The operator " << op_name << " requires block_len to be a positive multiple of 64, but got "
        << const_val->value_;
  }

  // Output shape matches src (merge destination has same dimensions as input)
  TileView tile_view;
  tile_view.valid_shape = src_type->shape_;
  InheritTileViewLayout(tile_view, src_type);
  return std::make_shared<TileType>(src_type->shape_, src_type->dtype_, std::nullopt, tile_view);
}

REGISTER_OP("tile.mrgsort_format1")
    .set_op_category("TileOp")
    .functional_execution_memory_access()
    .set_description("Single-list merge sort, format1 (maps to pto.tmrgsort format1)")
    .add_argument("src", "Input tile containing pre-sorted runs (FP16 or FP32)")
    .add_argument("block_len", "Run length for merge sort (integer scalar, multiple of 64)")
    .set_input_memory(0, MemorySpace::Vec)
    .set_output_memory(MemorySpace::Vec)
    .not_inplace_safe()
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      return DeduceTileMrgSort1Type(args, kwargs, "tile.mrgsort_format1");
    });

}  // namespace ir
}  // namespace pypto
