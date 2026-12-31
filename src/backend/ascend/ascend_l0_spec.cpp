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

#include "pypto/backend/ascend/ascend_l0_spec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <optional>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/storage_size.h"

namespace pypto::backend {

namespace {

// Check the intermediate products as well as the final repetition count.
// Logical problems can be much larger than the tiles that fit on the device.
int64_t Product(std::initializer_list<int64_t> factors) {
  int64_t result = 1;
  for (const auto factor : factors) {
    CHECK(!__builtin_mul_overflow(result, factor, &result))
        << "Matmul cost: repeated reduction work exceeds int64 range";
  }
  return result;
}

int64_t Sum(int64_t a, int64_t b) {
  int64_t sum;
  CHECK(!__builtin_add_overflow(a, b, &sum)) << "Matmul cost: repeated reduction work exceeds int64 range";
  return sum;
}

// Ascend950DT_9582. Isolated operations at 1.65 GHz, with the matched
// empty fence removed from the 32/128 repetition slope.
// See the AutoTileMatmulL0 guide for the measured range and holdout.
AscendL0CostModel Make950CostModel() {
  AscendL0CostModel model;
  model.profile = AscendL0CostModel::Profile::A5;
  model.bw_l0a = 256;
  model.bw_l0b = 256;
  model.move_head_cycles = 28;
  model.bw_drain = 128;
  model.drain_fixed_cycles = 200;
  model.drain_row_cycles = 0;
  model.drain_penalty_cycles = 0;
  model.mad_head_cycles = 97;
  model.mad_fp32_passes = 8;
  model.mad_min_long_side = 3;
  return model;
}

// Increment over a dense transfer with identical payload. The A5 fit uses
// 128 B read and 256 B write granularity. Across a full alignment period,
// Q - gcd(row_bytes, Q) is the mean extra span of a row at granularity Q.
// These are fitted throughput terms, not per-instruction issue latencies.
double StridedVecCycles(uint64_t bytes, int64_t rows, uint64_t gm_row_stride, bool load) {
  if (rows <= 1 || gm_row_stride == 0 || bytes == 0) return 0;
  const auto count = static_cast<uint64_t>(rows);
  const auto width = bytes / count;
  if (width >= gm_row_stride || bytes % count != 0) return 0;
  const auto height = static_cast<double>(rows);
  const auto payload = static_cast<double>(bytes);
  if (load) {
    const auto fragments = height * (1.0 + static_cast<double>(width - std::gcd(width, 128U)) / 128.0);
    // Issue, useful bytes and row fragments can overlap. Only charge
    // the part of the limiting rate that exceeds dense throughput.
    return std::max(
        {0.0, height - payload / 64.0, fragments * (4.0 / 3.0) - std::max(160.0, payload / 96.0)});
  }
  const double partial = 1.0 - static_cast<double>(std::gcd(width, 256U)) / 256.0;
  const auto pitch = static_cast<double>(gm_row_stride);
  return height * partial * (1.0 + 64.0 / pitch + std::max(0.0, 1.0 - pitch / 128.0));
}

}  // namespace

std::optional<double> AscendL0CostModel::GmTransferCycles(ir::MemorySpace source, ir::MemorySpace destination,
                                                          uint64_t bytes, int64_t rows,
                                                          uint64_t gm_row_stride) const {
  using ir::MemorySpace;
  const bool a5 = profile == Profile::A5;
  const double payload = static_cast<double>(bytes);
  const auto cycles = [payload](double startup, double bandwidth) {
    return payload == 0 ? 0.0 : startup + payload / bandwidth;
  };
  if (source == MemorySpace::DDR && destination == MemorySpace::Mat) {
    return a5 ? cycles(223, 105) : cycles(196, 110);
  }
  if (source == MemorySpace::DDR && destination == MemorySpace::Vec) {
    if (bytes == 0) return 0.0;
    if (rows <= 0) return std::nullopt;
    if (a5) return cycles(153, 104) + StridedVecCycles(bytes, rows, gm_row_stride, /*load=*/true);
    // At fixed payload, short rows on 910 incur extra setup. The measured
    // excess saturates around eight rows and vanishes for wide transfers.
    const double height = static_cast<double>(rows);
    const double row_bytes = std::max(64.0, payload / height);
    const double narrow = std::max(0.0, 34000 / row_bytes - 40);
    return cycles(185, 110) + narrow * std::min(1.0, (height - 1) / 7);
  }
  if (source == MemorySpace::Vec && destination == MemorySpace::DDR) {
    if (a5) return cycles(147, 159) + StridedVecCycles(bytes, rows, gm_row_stride, /*load=*/false);
    return cycles(231, 138);
  }
  if (!a5 && source == MemorySpace::Mat && destination == MemorySpace::DDR) return cycles(248, 120);
  return std::nullopt;
}

std::optional<double> AscendL0CostModel::VectorCycles(VectorOp op, int64_t rows, int64_t cols,
                                                      DataType dtype) const {
  const auto bits = ir::storage_size::GetStorageBitWidth(dtype);
  if (!bits || rows < 0 || cols < 0) return std::nullopt;
  // Elementwise throughput is measured per 256-byte repeat. Special
  // operations and reductions also depend on the calibrated lane width.
  if (op != VectorOp::Elementwise && bits != 16 && bits != 32) return std::nullopt;
  if (rows == 0 || cols == 0) return 0.0;
  const double height = static_cast<double>(rows);
  const double width = static_cast<double>(cols) * static_cast<double>(bits) / 8;
  const double repeats = std::ceil(height * width / 256);
  const bool a5 = profile == Profile::A5;
  // TADD, TEXP and TROWSUM are the measured representatives of these classes.
  switch (op) {
    case VectorOp::Elementwise:
      if (!a5) return 27 + std::max(height, repeats);
      return std::max(65 + repeats, 44 + 2.125 * repeats);
    case VectorOp::Special:
      return (a5 ? 72 : 32) + (bits == 16 ? 4 : 2) * repeats;
    case VectorOp::Reduction: {
      if (!a5) return 60 + 7 * height + std::max(0.0, width / 256 - 1) * (21 + height);
      const double groups = std::ceil(static_cast<double>(cols) / 64);
      if (bits == 16) return std::max(86 + 6 * height, 93 + height * (1 + 3 * groups));
      return 81 + height * (cols < 64 ? 4 : 5 + groups);
    }
  }
  return std::nullopt;
}

double AscendL0CostModel::MoveCycles(ir::MemorySpace destination, double bytes, int64_t count) const {
  INTERNAL_CHECK(destination == ir::MemorySpace::Left || destination == ir::MemorySpace::Right)
      << "MTE1 move requires an L0A or L0B destination";
  const double bandwidth = destination == ir::MemorySpace::Left ? bw_l0a : bw_l0b;
  return bytes / bandwidth + static_cast<double>(count) * move_head_cycles;
}

int64_t AscendL0CostModel::MadCycles(int64_t m, int64_t k, int64_t n, int64_t input_bits,
                                     bool init_product) const {
  INTERNAL_CHECK(m > 0 && n > 0 && k > 0 && input_bits > 0) << "MAD requires positive tile geometry";
  const auto mt = 1 + (m - 1) / 16;
  const auto nt = 1 + (n - 1) / 16;
  const auto kt = std::max<int64_t>(1, static_cast<int64_t>(mad_k_fractal_bytes) * 8 / input_bits);
  const auto passes = input_bits == 32 ? std::max(1, mad_fp32_passes) : 1;
  const auto work =
      Product({std::min(mt, nt), std::max<int64_t>({mt, nt, mad_min_long_side}), 1 + (k - 1) / kt, passes});
  return Sum(work, init_product ? mad_init_head_cycles.value_or(mad_head_cycles) : mad_head_cycles);
}

double AscendL0CostModel::DrainCycles(int64_t m, int64_t n, int64_t accumulator_bytes,
                                      DrainTarget target) const {
  INTERNAL_CHECK(m > 0 && n > 0 && accumulator_bytes > 0) << "FIXPIPE requires positive tile geometry";
  const double rows = static_cast<double>(m);
  const double width = static_cast<double>(n) * static_cast<double>(accumulator_bytes);
  // NZ writes stream the blocked accumulator. Equal byte counts have
  // comparable costs across aspect ratios on both devices.
  if (target == DrainTarget::Nz) {
    const int startup = profile == Profile::A5 ? 180 : 240;
    return startup + rows * width / bw_drain;
  }
  if (profile == Profile::A5) {
    if (target == DrainTarget::Mat) return 39 + rows * width / 256;
    // The ND fit depends on whether a wide row ends on a 128-byte boundary.
    if (width > 256 && std::fmod(width, 128.0) != 0) {
      return 350 + rows * (1 + width / 80);
    }
    const double row_bytes = width <= 128 ? width : 256 * std::ceil(width / 256);
    return drain_fixed_cycles + rows * row_bytes / bw_drain;
  }
  // In the A2/A3 direct ND and Mat scratch sweep the number of
  // serialized passes follows the odd part of the N-fractal count.
  const auto n0 = std::max<int64_t>(1, drain_c0_bytes / accumulator_bytes);
  auto bursts = 1 + (n - 1) / n0;
  while ((bursts & 1) == 0) bursts /= 2;
  const double per_row =
      std::max(drain_row_cycles, width / bw_drain) + drain_penalty_cycles * static_cast<double>(bursts - 1);
  return drain_fixed_cycles + rows * per_row;
}

namespace {

using Model = AscendL0CostModel;

struct PanelCosts {
  int64_t outputs;
  int64_t blocks_k;
  int64_t bytes;
  double cycles;
  bool rows_outer;
};

// A traversal moves each panel once, including the issue cost of each K block.
// Both legality and pricing must see the same choice of outer loop.
PanelCosts PricePanels(const Model& model, const Model::MatmulPlan& plan) {
  const auto [rows, cols, depth] = plan.problem;
  const auto [m, n, k] = plan.tile;
  INTERNAL_CHECK(rows > 0 && cols > 0 && depth > 0 && m > 0 && n > 0 && k > 0 && plan.bytes_a > 0 &&
                 plan.bytes_b > 0 && plan.bytes_c > 0 && plan.repetitions >= 0)
      << "Invalid tiled matmul geometry";
  const auto panels_m = 1 + (rows - 1) / m;
  const auto panels_n = 1 + (cols - 1) / n;
  const auto blocks_k = 1 + (depth - 1) / k;
  const auto bytes_a = Product({plan.bytes_a, rows, depth});
  const auto bytes_b = Product({plan.bytes_b, depth, cols});
  const double a =
      model.MoveCycles(ir::MemorySpace::Left, static_cast<double>(bytes_a), Product({panels_m, blocks_k}));
  const double b =
      model.MoveCycles(ir::MemorySpace::Right, static_cast<double>(bytes_b), Product({panels_n, blocks_k}));
  const bool rows_outer = plan.reuse == Model::PanelReuse::HoldLeft ||
                          (plan.reuse != Model::PanelReuse::HoldRight &&
                           a + b * static_cast<double>(panels_m) <= a * static_cast<double>(panels_n) + b);
  const bool stream = plan.reuse == Model::PanelReuse::StreamBoth;
  const auto passes_a = stream || !rows_outer ? panels_n : 1;
  const auto passes_b = stream || rows_outer ? panels_m : 1;
  const auto bytes = Sum(Product({bytes_a, passes_a}), Product({bytes_b, passes_b}));
  const double cycles = a * static_cast<double>(passes_a) + b * static_cast<double>(passes_b);
  return {Product({panels_m, panels_n}), blocks_k, bytes, cycles, rows_outer};
}

// The exposed direct-store path peels each M/N boundary. A buffered
// writeback issues uniform full windows, even for a partial final panel.
double MatmulDrainCycles(const Model& model, const Model::MatmulPlan& plan, int64_t outputs) {
  const auto rows = plan.problem.m;
  const auto cols = plan.problem.n;
  const auto m = plan.tile.m;
  const auto n = plan.tile.n;
  const auto store = [&](int64_t height, int64_t width) {
    return model.DrainCycles(height, width, plan.bytes_c, plan.target);
  };
  const double full = store(m, n);
  if (!plan.price_store_edges || plan.double_buffer_c || (rows % m == 0 && cols % n == 0)) {
    return static_cast<double>(outputs) * full;
  }
  const auto tail_m = rows % m;
  const auto tail_n = cols % n;
  const auto whole_rows = rows / m;
  const auto whole_cols = cols / n;
  double cycles = static_cast<double>(whole_rows) * static_cast<double>(whole_cols) * full;
  if (tail_n) cycles += static_cast<double>(whole_rows) * store(m, tail_n);
  if (tail_m) cycles += static_cast<double>(whole_cols) * store(tail_m, n);
  if (tail_m && tail_n) cycles += store(tail_m, tail_n);
  return cycles;
}

}  // namespace

bool AscendL0CostModel::PreferRowsOuter(const MatmulPlan& plan) const {
  return PricePanels(*this, plan).rows_outer;
}

AscendL0CostModel::MatmulCost AscendL0CostModel::EstimateMatmul(const MatmulPlan& plan) const {
  const auto panels = PricePanels(*this, plan);
  const auto [rows, cols, depth] = plan.problem;
  const auto [m, n, k] = plan.tile;
  const auto repetitions = std::max<int64_t>(1, plan.repetitions);
  const auto outputs = panels.outputs;
  const auto padded = Product({outputs, m, n, panels.blocks_k, k, repetitions});

  const auto stores = Product({plan.read_c ? 2 : 1, plan.bytes_c, rows, cols});
  const auto traffic = Sum(Product({panels.bytes, repetitions}), stores);
  const double load = panels.cycles * static_cast<double>(repetitions);

  // Each output initializes once across all reduction blocks, unless C
  // is an input. A narrower K peel charges its actual instruction shape.
  const auto bits = Product({plan.bytes_a, 8});
  const auto whole = depth / k ? Product({depth / k, MadCycles(m, k, n, bits)}) : 0;
  const auto peel = depth % k ? MadCycles(m, depth % k, n, bits) : 0;
  auto per_output = Product({Sum(whole, peel), repetitions});
  if (!plan.read_c && mad_init_head_cycles) {
    per_output = Sum(per_output - mad_head_cycles, *mad_init_head_cycles);
  }
  const double compute = std::max(load, static_cast<double>(Product({outputs, per_output})));
  const double drain = MatmulDrainCycles(*this, plan, outputs);
  // The first compute and last drain have no overlap partner. Charge one
  // average tile of the shorter pipe in addition to the longer pipe.
  const double wall = plan.double_buffer_c
                          ? std::max(compute, drain) + std::min(compute, drain) / static_cast<double>(outputs)
                          : compute + drain;
  CHECK(std::isfinite(wall) && wall <= 9007199254740992.0)
      << "Matmul cost: wall cycles " << wall << " are non-finite or out of range";
  return {static_cast<int64_t>(std::llround(wall)), load, traffic, padded};
}

bool AscendL0Spec::SupportsMatToBiasMove(const DataType& source_dtype, const DataType& bias_dtype) const {
  return (source_dtype == DataType::INT32 && bias_dtype == DataType::INT32) ||
         (bias_dtype == DataType::FP32 && (source_dtype == DataType::FP32 || source_dtype == DataType::FP16 ||
                                           (supports_bf16_mat_to_bias && source_dtype == DataType::BF16)));
}

int AscendL0Spec::GetL0cMAlignment(const DataType& accumulator_dtype) const {
  return accumulator_dtype == DataType::INT32 ? int32_l0c_m_alignment : fractal_alignment;
}

const AscendL0Spec& GetAscend910L0Spec() {
  static const AscendL0Spec spec{
      /*fractal_alignment=*/16,
      /*int32_l0c_m_alignment=*/32,
      /*int8_transposed_rhs_n_alignment=*/32,
      /*min_l0_tile_dim=*/16,
      /*requires_low_precision_mat_scratch=*/true,
      /*acc_to_nz_gm_store_max_cols=*/(1 << 12) - 1,
      /*supports_bf16_mat_to_bias=*/false,
      /*cost_model=*/{},
  };
  return spec;
}

const AscendL0Spec& GetAscend950L0Spec() {
  static const AscendL0Spec spec{
      /*fractal_alignment=*/16,
      /*int32_l0c_m_alignment=*/16,
      /*int8_transposed_rhs_n_alignment=*/16,
      /*min_l0_tile_dim=*/16,
      /*requires_low_precision_mat_scratch=*/false,
      /*acc_to_nz_gm_store_max_cols=*/(1 << 12) - 1,
      /*supports_bf16_mat_to_bias=*/true,
      /*cost_model=*/Make950CostModel(),
      /*supports_bf16_tstore_atomic=*/true,
  };
  return spec;
}

}  // namespace pypto::backend
