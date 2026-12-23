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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_L0_SPEC_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_L0_SPEC_H_

#include <cstdint>
#include <optional>

#include "pypto/core/dtype.h"
#include "pypto/ir/memory_space.h"

namespace pypto::backend {

/// One device calibration for instruction work, in core cycles. The L0
/// chooser counts issued instructions. Scheduling accounts for dependencies
/// and overlap separately. The defaults are the A2/A3 device calibration.
struct AscendL0CostModel {
  enum class Profile { A2A3, A5 };
  enum class DrainTarget { Nd, Nz, Mat };
  enum class VectorOp { Elementwise, Special, Reduction };

  Profile profile = Profile::A2A3;
  double bw_l0a = 129.7;  ///< Mat to Left, bytes per cycle.
  double bw_l0b = 85.4;   ///< Mat to Right, bytes per cycle.
  int move_head_cycles = 0;

  double bw_drain = 118.0;
  double drain_fixed_cycles = 164.0;
  double drain_row_cycles = 4.45;  ///< Row floor for the A2/A3 ND and Mat fit.
  double drain_penalty_cycles = 2.6;
  int drain_c0_bytes = 32;

  int mad_head_cycles = 21;
  int mad_k_fractal_bytes = 32;
  int mad_fp32_passes = 2;
  int mad_min_long_side = 1;

  /// Dense GM transfers. Rows distinguish narrow repeated loads from a
  /// contiguous row with the same payload. Accumulator stores use DrainCycles.
  /// Unsupported routes return nullopt even for an empty transfer.
  [[nodiscard]] std::optional<double> GmTransferCycles(ir::MemorySpace source, ir::MemorySpace destination,
                                                       uint64_t bytes, int64_t rows) const;
  /// Total payload over count Mat-to-L0 instructions, including issue costs.
  [[nodiscard]] double MoveCycles(ir::MemorySpace destination, double bytes, int64_t count = 1) const;
  [[nodiscard]] int64_t MadCycles(int64_t m, int64_t k, int64_t n, int64_t input_bits) const;
  [[nodiscard]] double DrainCycles(int64_t m, int64_t n, int64_t accumulator_bytes, DrainTarget target) const;
  /// Dense vector tile. Calibrated for 16- and 32-bit lanes only.
  [[nodiscard]] std::optional<double> VectorCycles(VectorOp op, int64_t rows, int64_t cols,
                                                   DataType dtype) const;
};

struct AscendL0Spec {
  /// Cube work-shape alignment, in elements.
  int fractal_alignment = 16;
  /// Physical M-row alignment of INT32 accumulators.
  int int32_l0c_m_alignment = 16;
  /// Column-origin alignment for an INT8 transposing Mat-to-Right extract.
  int int8_transposed_rhs_n_alignment = 16;
  /// Minimum legal cube work dimension, in elements.
  int min_l0_tile_dim = 16;
  /// Acc-to-Mat scratch must use a narrowed element type.
  bool requires_low_precision_mat_scratch = false;
  /// TStoreAccNz2nz nSize limit in columns. Zero disables this writeback.
  int acc_to_nz_gm_store_max_cols = 0;
  bool supports_bf16_mat_to_bias = false;
  AscendL0CostModel cost_model{};
  /// Local TSTORE can atomically add into a BF16 destination.
  bool supports_bf16_tstore_atomic = false;

  [[nodiscard]] bool SupportsMatToBiasMove(const DataType& source_dtype, const DataType& bias_dtype) const;
  [[nodiscard]] int GetL0cMAlignment(const DataType& accumulator_dtype) const;
};

[[nodiscard]] const AscendL0Spec& GetAscend910L0Spec();
[[nodiscard]] const AscendL0Spec& GetAscend950L0Spec();

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_L0_SPEC_H_
