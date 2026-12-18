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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_L0_TILE_CHOOSER_H_
#define PYPTO_IR_TRANSFORMS_UTILS_L0_TILE_CHOOSER_H_

#include <cstdint>
#include <string>

namespace pypto {
namespace ir {
namespace utils {

/**
 * @brief Which GEMM operand is pinned (held resident) across the L0 tiling loops.
 *
 * Axis 2 of the design space (loop permutation -> stationarity; see
 * DESIGN_SPACE.md). The choice fixes the per-operand double-buffer depth: the
 * stationary operand is single-buffered (depth 1, full L0 buffer); the moving
 * operand(s) are double-buffered (depth 2).
 *
 *   - kOutputStationary: pin the L0C accumulator (the base when k < K); both
 *     operands stream (dbA = dbB = 2).
 *   - kAStationary: pin the left operand A (k == K); A loaded once per row
 *     (dbA = 1), B streams (dbB = 2).
 *   - kBStationary: pin the right operand B (k == K); B loaded once per column
 *     (dbB = 1), A streams (dbA = 2).
 */
enum class Stationarity { kOutputStationary, kAStationary, kBStationary };

/**
 * @brief Inputs to ChooseL0Tile.
 *
 * Captures the problem dimensions and the backend's hardware constraints in a
 * single struct so callers (the AutoTileMatmulL0 pass and tests) can build it
 * once and pass it around.
 */
struct L0TileConfig {
  // Problem dimensions (must be > 0). The L1 / Mat tile shape is static —
  // dynamic shapes are resolved earlier in the pipeline.
  int M = 0;
  int N = 0;
  int K = 0;

  // Source K-block reductions accumulated before one output drain. K remains
  // the width of each source block for capacity and inner-K legality. Zero
  // means unknown: use one block as a cost lower bound, without dbC selection.
  int reduction_iterations = 1;

  // Storage multiplicity from the enclosing source pipeline, not arithmetic
  // repetition. A split-K inner pipeline composes its operand depth with this
  // depth; a full-K block uses the larger of the ordinary and source depths.
  // A separate K peel alongside an inner pipeline also occupies source-depth
  // operand slots; it is not free merely because its width is smaller than k.
  int reduction_pipeline_stages = 1;

  // Each output tile completes an independent source reduction. Both operands
  // are reloaded even at k == K; there is no full-K held-panel sweep. This
  // emitter supports output-stationary, single-C plans only.
  bool independent_output_tiles = false;

  // L0 capacities in bytes (typically read from Backend::GetMemSize).
  uint32_t l0a_bytes = 0;
  uint32_t l0b_bytes = 0;
  uint32_t l0c_bytes = 0;

  // Element sizes in bytes for the three operand tiles.
  // Defaults match BF16 x BF16 -> FP32 GEMM.
  uint32_t bytes_a = 2;
  uint32_t bytes_b = 2;
  uint32_t bytes_c = 4;

  // Lower bounds and alignment for the L0 tile shape (m, n, k).
  // Defaults reflect the cube fractal across Ascend AI Core generations.
  int min_m = 16;
  int min_n = 16;
  int min_k = 16;
  int align_m = 16;
  int align_n = 16;
  int align_k = 16;

  // Alignment of successive RHS extraction origins along N. A single window
  // starts at zero and a peeled tail inherits the aligned interior step.
  int n_origin_alignment = 1;

  // Physical row alignment of one L0C accumulator allocation. This is
  // deliberately separate from align_m: align_m constrains legal cube work
  // shapes, while l0c_align_m accounts for rows that occupy SRAM outside the
  // logical/valid M extent. Ascend910's INT8 -> INT32 path, for example,
  // charges M=16 as 32 physical accumulator rows.
  int l0c_align_m = 16;

  // Physical boxing applied to the logical output window before it enters
  // L0A/L0B/L0C. Most callers leave these at 1 because their tile shape is
  // already physical. A caller that materializes a boundary window in a
  // boxed Mat layout must provide the layout's row/column granularity so the
  // chooser charges the same padded operand/result shapes that lowering will
  // allocate. L0C applies l0c_align_m after box_align_m.
  int box_align_m = 1;
  int box_align_n = 1;

  // Optional caller-imposed upper bound on the logical N tile extent. Zero
  // means unbounded. AutoTileMatmulL0 uses this for auxiliary L0 resources
  // whose footprint depends only on N, notably the architectural bias table
  // used by tile.matmul_bias. This is a capacity constraint, not a cost-model
  // coefficient.
  int max_n = 0;

  // Optional tighter N bound for a full-K output-grid candidate whose N axis
  // is the moving axis of the emitted pipeline. This models an N-dependent
  // auxiliary resource that is stage-replicated in that schedule. Zero means
  // no additional bound. A/B/output stationarity remain in one exhaustive
  // search: candidates that hold N in the sequential outer loop keep max_n.
  int max_n_pipelined = 0;

  // Optional bound for the same N-dependent resource when its definition is
  // nested under two pipeline levels. Zero means no additional bound. This is
  // normally tighter than max_n_pipelined because stage replication composes.
  int max_n_nested_pipelined = 0;

  // --- Realizable mask -----------------------------------------------------
  // The chooser scores the design space (stationarity x dbC), but only EMITS
  // design points whose caller can lower. These gates select the realizable
  // subset; they default to the conservative output-stationary, single-L0C
  // baseline. Callers open the gates for the schedules they implement. Operand
  // double-buffer depths (dbA, dbB) are NOT gates: they are derived from the
  // chosen stationarity (moving operand -> 2, stationary -> 1).

  // Allow A-stationary / B-stationary loop orders (pin an operand, k == K). When
  // false only output-stationary is considered.
  bool allow_a_stationary = false;
  bool allow_b_stationary = false;

  // Allow the L0C double-buffer (dbC = 2): two accumulators ping-ponged so the
  // FIXPIPE drain overlaps the next tile's compute (half the L0C budget, drain
  // hidden). When false only single-L0C (dbC = 1) is considered.
  bool allow_double_buffer_c = false;

  // Whether the matmul reads its accumulator (C = beta * C + A @ B). When
  // true, C traffic doubles in the cost estimate.
  bool c_read = false;

  // Cost-model parameters (filled from
  // AscendL0Spec::cost_model). Bandwidths are in BYTES PER CYCLE so the
  // chooser scores wall-clock directly: an exposed drain uses
  // max(C_load, C_mad) + C_drain; dbC=2 overlaps the drain and includes one
  // fill/drain bubble.
  // Defaults are Ascend a2a3 (910) for the common BF16 x BF16 -> FP32 GEMM, so
  // standalone callers (tests) get a sane model without wiring a backend.
  double bw_a = 129.7;                // L1->L0A bytes/cycle (on-device MTE1 sweep, R^2 0.993).
  double bw_b = 85.4;                 // L1->L0B bytes/cycle (on-device MTE1 sweep; ~1.52:1 vs L0A).
  double bw_drain = 118.0;            // FIXPIPE per-row byte throughput, L0C bytes/cycle (dominates wide N).
  double drain_fixed_cycles = 164.0;  // Per-FIXPIPE-drain fixed issue overhead, m-independent (sweep).
  double drain_row_cycles =
      4.45;  // Per-M-row FLOOR (burst-issue setup); per-row = max(floor, bytes_c*n/bw_drain).
  double drain_penalty_cycles =
      2.6;                       // Misalignment: cycles per M-row per extra serial burst pass (odd(N1)-1).
  int drain_c0_bytes = 32;       // NZ fractal C0 in bytes (N0 = C0 / bytes_c; 8 fp32).
  int mad_head = 21;             // Fixed per-TMATMUL issue overhead.
  int mad_k_fractal_bytes = 32;  // Cube K-fractal width (kt = this / bytes_a).
  int mad_fp32_passes = 2;       // Cube passes/K-fractal for full fp32 MMAD (arch-specific; a2a3=2, a5=8).

  // Whether the chooser may pick a tile dimension larger than the problem
  // dimension (i.e. pad M / N / K up to reach `min_m` / `min_n` / `min_k`).
  //
  // Default false: at L0 we do not pad up the problem dimensions. The cube
  // minimum (16) must already be satisfied by the input shape; callers that
  // see smaller shapes should skip the matmul with a perf hint rather than
  // ask the chooser to fabricate padding. Note this flag does NOT control
  // boundary-tile handling — when `M % m != 0` the outer loop's last
  // iteration is naturally partial; that is the pass's responsibility, not
  // the chooser's.
  bool allow_padding = false;

  // Allow a non-divisor final K block (K-boundary peel). K and the chosen k
  // must both obey align_k so the peeled tail K - floor(K/k)*k is aligned too.
  // Callers derive this grid from emitted operand layouts (e.g. 32 for INT8,
  // normally 16 for BF16/FP16). When full K fits, k == K needs no K loop;
  // otherwise the pass peels the partial final block. Misaligned K admits no
  // legal peeled candidate; AutoTile leaves it untouched with PH-AT-007.
  // When false, enumeration admits only aligned divisors of K.
  bool allow_k_boundary = false;

  bool price_direct_store_edges = false;  ///< Use valid M/N edge sizes for exposed direct GM stores.
  // When dbC is allowed, require a strict win over all single-C schedules.
  // For nested output pipelines, include both copies of an odd inner tail's
  // moving operand in the L0A or L0B capacity check.
  // With calibrated edge costs, charge peeled stores outside the pipeline.
  // With uniform pricing, require compute savings to cover extra store issues.
  bool model_direct_store_buffering = false;
};

/**
 * @brief Output of ChooseL0Tile.
 *
 * On success, `(m, n, k)` is the chosen L0 tile shape and `perf_hint` is
 * empty. On a fallback the chooser still returns a legal `(m, n, k)` and
 * `perf_hint` contains a diagnostic string the caller may forward via
 * EmitDiagnostics with severity PerfHint.
 */
struct L0TileResult {
  int m = 0;
  int n = 0;
  int k = 0;

  // Estimated L1 <-> L0 traffic in bytes for the chosen tile (lower is
  // better). Retained for tests / inspection; the chooser now ranks by
  // estimated_cost_cycles, not this value.
  int64_t estimated_traffic_bytes = 0;

  // Estimated wall-clock for the chosen tile in core cycles (the roofline
  // objective the chooser ranks by; lower is better):
  //   double_buffer_c == false : max(C_load, C_mad) + C_drain  (drain exposed)
  //   double_buffer_c == true  : max(C_load, C_mad, C_drain)
  //                              + min(compute, C_drain)/T      (drain hidden except
  //                              the one-tile pipeline fill/drain bubble; T = tiles)
  int64_t estimated_cost_cycles = 0;

  // Padded work = ceil(M/m)*m * ceil(N/n)*n * ceil(K/k)*k,
  // multiplied by max(1, reduction_iterations). Used as a tie-breaker.
  int64_t padded_compute_volume = 0;

  // --- Chosen design point (beyond the (m, n, k) tile) ---------------------
  // The pinned operand / loop order. Output-stationary unless allow_a_stationary
  // / allow_b_stationary opened the operand-stationary routes (k == K). The
  // per-operand double-buffer depths (dbA, dbB) are NOT reported separately:
  // they are fully determined by this field (moving operand -> depth 2,
  // stationary -> depth 1 / full buffer); see the Stationarity enum doc.
  Stationarity stationarity = Stationarity::kOutputStationary;

  // For the full-K output-stationary emit (BuildFullKPipelined at k == K), which
  // operand is hoisted to the outer loop (loaded once per outer step, reused
  // across the inner sweep): true = hold A (rows outer), false = hold B (cols
  // outer). This is the SAME bandwidth-weighted decision the wall cost is scored
  // under (LoadCycles' min-hoist), recorded here so the emit obeys the scored
  // hoist by construction rather than re-deriving it from raw byte traffic (the
  // ~130:85 L0A:L0B ratio makes "fewest bytes" and "fewest cycles" disagree).
  // Only meaningful for output-stationary k == K; A/B-stationary force the loop
  // order from `stationarity`, and split-K (k < K) uses a different emitter.
  bool os_holds_a = true;

  // Whether the chooser chose to double-buffer L0C (two accumulators ping-ponged
  // to overlap the FIXPIPE drain). True only when allow_double_buffer_c was set,
  // the single-L0C optimum already tiles the output (a full [M, N, K] tile that
  // fits one L0C is left untiled instead), the moving inner loop has at least two
  // full interior tiles, K reduces in one pass (k == K), and the double-buffered
  // wall was strictly lower. The stationary outer axis may have one tile.
  //
  // NOTE: the caller must REALIZE this with a genuine two-accumulator schedule
  // (two co-live L0C buffers). A full-K emitter that threads the output as a
  // single iter-arg chain yields ONE L0C buffer regardless of
  // pipeline_overlap_stores, so it must not set allow_double_buffer_c until that
  // lowering exists — otherwise the chooser only shrinks the tile (budgeting
  // L0C/2) without hiding the drain, a regression.
  bool double_buffer_c = false;

  // Empty on success. Non-empty when the chooser couldn't pick an "ideal"
  // tile but landed on a legal fallback (e.g., M < min_m so we padded up).
  std::string perf_hint;
};

/**
 * @brief Pick an L0 GEMM schedule using the roofline model and buffering policy.
 *
 * Scores the roofline cost model (see DESIGN_SPACE.md in the pto-isa cost-model
 * study) over the design space and returns the selected design point
 *   P = (m, n, k, stationarity, dbC),
 * where dbA / dbB are derived from `stationarity` (moving operand -> depth 2,
 * stationary -> depth 1). Inner prefetch depth is at most 2; an enclosing
 * source pipeline's storage replication is accounted for separately.
 * A "realizable mask" (the allow_* gates) restricts which points may be emitted;
 * it defaults to the conservative subset {output-stationary, dbC = 1}.
 *
 *   1. Enumerate the allowed (stationarity, dbC) combinations. For each, derive
 *      the operand depths and L0 budgets:
 *        A0 = L0A/(bytes_a*dbA), B0 = L0B/(bytes_b*dbB), C0 = L0C/(bytes_c*dbC).
 *   2. Enumerate every legal aligned (m, n) with
 *      AlignUp(AlignUp(m, box_align_m), l0c_align_m) *
 *      AlignUp(n, box_align_n) <= C0 and n <= max_n when max_n > 0. A full-K
 *      output-grid candidate additionally obeys max_n_pipelined when its
 *      N-dependent resource is under one pipeline level, and
 *      max_n_nested_pipelined when under two. For each (m, n),
 *      every legal aligned k (AlignUp(m, box_align_m)*k <= A0,
 *      AlignUp(n, box_align_n)*k <= B0, k >= min_k; k | K when neither
 *      padding nor k_boundary; plus k == K when the full K fits one block). ALL k
 *      are scored -- ceil(K/k)*ceil(k/kt) is non-monotone in k when kt != align_k,
 *      so the largest legal k is not always wall-optimal.
 *   3. Score each tile by wall (cycles):
 *        C_mad  = ceil(M/m)*ceil(N/n) *
 *                 (ceil(K/k)*mad_head + cpr*ceil(m/16)*Kfrac*ceil(n/16))
 *          Kfrac = floor(K/k)*ceil(k/kt) + ceil((K - floor(K/k)*k)/kt)
 *                  (the K-peel tail is scored at its own width, not rounded to k)
 *        C_drain for uniform store windows = ceil(M/m)*ceil(N/n) *
 *                  (drain_fixed + m*(max(drain_row, bytes_c*n/BW_drain) + drain_penalty*(odd(N1)-1)))
 *                  (per output tile: m-independent fixed issue overhead + a PER-M-ROW
 *                   cost = max(floor, throughput) [floor drain_row for narrow N,
 *                   byte throughput for wide N] plus the misalignment residual
 *                   odd(N1)-1 -- N1 = ceil(n/N0), N0 = drain_c0_bytes/bytes_c = 8
 *                   (fp32 L0C); M/N-split adds drains, K-split does not)
 *        C_load (BW-weighted, by stationarity):
 *          OS full-K : min(held-A, held-B) route (hoist the cheaper operand; the
 *                      recorded os_holds_a drives the emit) — held-A / held-B as below
 *          OS split-K: ba*M*K*ceil(N/n)/BW_A + bb*K*N*ceil(M/m)/BW_B  (both re-streamed)
 *          A-stat    : ba*M*K/BW_A           + bb*K*N*ceil(M/m)/BW_B   (k==K, held-A)
 *          B-stat    : ba*M*K*ceil(N/n)/BW_A + bb*K*N/BW_B             (k==K, held-B)
 *        compute = max(C_load, C_mad)
 *        With price_direct_store_edges, sum the same per-window cost at actual M/N extents
 *        for a single-buffered direct store. Each partial window still issues a store.
 *        wall    = compute + C_drain                         (dbC == 1)
 *                = max(compute, C_drain)
 *                  + min(compute, C_drain)/T                 (dbC == 2)
 *          where T = ceil(M/m)*ceil(N/n); the second term is the one-tile
 *          pipeline fill/drain bubble. With model_direct_store_buffering
 *          and price_direct_store_edges, only
 *          adjacent full windows overlap. Each peeled window pays its own
 *          store and one average tile of compute outside the pipeline.
 *      with kt = mad_k_fractal_bytes/bytes_a, cpr = bytes_a/2. Ties break by lex
 *      (padded_compute, ceil(K/k), C_load, -m*n, -k) -- the C_load key picks the
 *      lower-hidden-load aspect among MAD-bound (m,n)<->(n,m) ties.
 *   4. Pick the minimum-wall point. With model_direct_store_buffering, compare
 *      the best single and buffered schedules separately. Under uniform pricing,
 *      require exposed compute savings across complete tiles to exceed the
 *      issue overhead of any extra stores before adopting the buffered winner.
 *      A-stationary / B-stationary require k == K (operand residency). dbC = 2
 *      additionally requires at least two full tiles on the moving inner axis
 *      and k == K. Richer regimes are searched when the output-stationary
 *      baseline tiles or is infeasible; an infeasible baseline must not reject
 *      a legal enabled operand-stationary regime. An unsplit baseline keeps
 *      its existing native geometry. The (m, n) grid
 *      is bounded by
 *      AlignUp(AlignUp(m, box_align_m), l0c_align_m) *
 *      AlignUp(n, box_align_n) <= C0 and the boxed operand caps, k by K/align_k:
 *      O((C0/align^2) * (K/align_k)) per matmul -- a hardware constant, independent
 *      of IR size; the chooser runs once per matmul op, so the pass stays linear
 *      in the IR.
 *
 * @param cfg All inputs (problem dims + hardware + realizable-mask gates).
 * @return Chosen design point and metadata. Throws ValueError if the inputs
 *   are invalid (e.g., non-positive dims, capacities too small to fit any
 *   legal tile).
 */
L0TileResult ChooseL0Tile(const L0TileConfig& cfg);

}  // namespace utils
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_UTILS_L0_TILE_CHOOSER_H_
