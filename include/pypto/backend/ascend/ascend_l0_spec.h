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

/// Device calibration for instruction work and tiled matmul estimates in
/// core cycles. The defaults are the A2/A3 device calibration.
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
  /// Optional initial-product startup cost when distinct from accumulation.
  /// Unset reuses `mad_head_cycles` for both plain matmul and matmul_acc.
  std::optional<int> mad_init_head_cycles = std::nullopt;
  int mad_k_fractal_bytes = 32;
  int mad_fp32_passes = 2;
  int mad_min_long_side = 1;

  /// Logical work for one candidate. The chooser supplies legal tile dimensions
  /// and loop constraints. This model never queries device capacity or ranks plans.
  struct MatmulShape {
    int64_t m, n, k;
  };
  enum class PanelReuse { ChooseCheaper, HoldLeft, HoldRight, StreamBoth };
  struct MatmulPlan {
    MatmulShape problem;
    MatmulShape tile;
    int64_t bytes_a, bytes_b, bytes_c;
    int64_t repetitions;  ///< Zero denotes an unknown trip count. Price one reduction block.
    PanelReuse reuse;
    DrainTarget target;
    bool read_c;
    bool double_buffer_c;
    bool price_store_edges;
  };
  struct MatmulCost {
    int64_t cycles;
    double load_cycles;
    int64_t traffic_bytes;
    int64_t padded_compute;
  };

  /// Traversal also determines which operand is subject to nested buffering limits.
  [[nodiscard]] bool PreferRowsOuter(const MatmulPlan& plan) const;
  [[nodiscard]] MatmulCost EstimateMatmul(const MatmulPlan& plan) const;

  /// GM transfers. Pass the physical distance between consecutive GM row
  /// starts in bytes when known. Zero retains the dense estimate. Accumulator
  /// stores use DrainCycles. Unsupported routes return nullopt.
  [[nodiscard]] std::optional<double> GmTransferCycles(ir::MemorySpace source, ir::MemorySpace destination,
                                                       uint64_t bytes, int64_t rows,
                                                       uint64_t gm_row_stride = 0) const;
  /// Total payload over count Mat-to-L0 instructions, including issue costs.
  [[nodiscard]] double MoveCycles(ir::MemorySpace destination, double bytes, int64_t count = 1) const;
  [[nodiscard]] int64_t MadCycles(int64_t m, int64_t k, int64_t n, int64_t input_bits,
                                  bool init_product = false) const;
  [[nodiscard]] double DrainCycles(int64_t m, int64_t n, int64_t accumulator_bytes, DrainTarget target) const;
  /// Dense vector tile. Elementwise operations extrapolate by storage bytes.
  /// Special operations and reductions require calibrated 16- or 32-bit lanes.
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
