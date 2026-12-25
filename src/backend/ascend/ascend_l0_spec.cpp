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
#include <optional>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/memory_space.h"

namespace pypto::backend {

namespace {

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

}  // namespace

std::optional<double> AscendL0CostModel::GmTransferCycles(ir::MemorySpace source, ir::MemorySpace destination,
                                                          uint64_t bytes, int64_t rows) const {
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
    if (a5) return cycles(153, 104);
    // At fixed payload, short rows on 910 incur extra setup. The measured
    // excess saturates around eight rows and vanishes for wide transfers.
    const double height = static_cast<double>(rows);
    const double row_bytes = std::max(64.0, payload / height);
    const double narrow = std::max(0.0, 34000 / row_bytes - 40);
    return cycles(185, 110) + narrow * std::min(1.0, (height - 1) / 7);
  }
  if (source == MemorySpace::Vec && destination == MemorySpace::DDR) {
    return a5 ? cycles(147, 159) : cycles(231, 138);
  }
  if (!a5 && source == MemorySpace::Mat && destination == MemorySpace::DDR) return cycles(248, 120);
  return std::nullopt;
}

std::optional<double> AscendL0CostModel::VectorCycles(VectorOp op, int64_t rows, int64_t cols,
                                                      DataType dtype) const {
  const auto bits = dtype.GetBit();
  if ((bits != 16 && bits != 32) || rows < 0 || cols < 0) return std::nullopt;
  if (rows == 0 || cols == 0) return 0.0;
  const double height = static_cast<double>(rows);
  const double width = static_cast<double>(cols) * (bits == 16 ? 2 : 4);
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

int64_t AscendL0CostModel::MadCycles(int64_t m, int64_t k, int64_t n, int64_t input_bits) const {
  INTERNAL_CHECK(m > 0 && n > 0 && k > 0 && input_bits > 0) << "MAD requires positive tile geometry";
  const auto mt = 1 + (m - 1) / 16;
  const auto nt = 1 + (n - 1) / 16;
  const auto kt = std::max<int64_t>(1, static_cast<int64_t>(mad_k_fractal_bytes) * 8 / input_bits);
  const auto passes = input_bits == 32 ? std::max(1, mad_fp32_passes) : 1;
  const auto work = std::min(mt, nt) * std::max<int64_t>({mt, nt, mad_min_long_side});
  return mad_head_cycles + work * (1 + (k - 1) / kt) * passes;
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
