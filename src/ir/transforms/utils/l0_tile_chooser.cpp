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

#include "pypto/ir/transforms/utils/l0_tile_chooser.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/core/logging.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"

namespace pypto {
namespace ir {
namespace utils {

namespace {

// ===========================================================================
// Small numerical helpers
// ===========================================================================

constexpr int64_t AlignDown(int64_t x, int64_t a) { return (x / a) * a; }

constexpr int64_t AlignUp(int64_t x, int64_t a) { return ((x + a - 1) / a) * a; }

constexpr int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Physical extent after the caller's boxed-layout padding. Reuse the shared
// overflow-safe L0C alignment helper rather than duplicating unsigned
// round-up arithmetic here; n=1 makes its result exactly AlignUp(extent,
// alignment).
std::optional<uint64_t> BoxedExtent(int64_t extent, int64_t alignment) {
  return L0cPhysicalElements(extent, /*n=*/1, alignment);
}

// Exact L0C allocation occupied after caller-side Mat boxing and backend L0C
// row padding. The ordering mirrors lowering: first materialize a physical
// [boxed_m, boxed_n] result type, then allocate that type in L0C.
std::optional<uint64_t> CandidateL0cPhysicalElements(int64_t m, int64_t n, const L0TileConfig& cfg) {
  const auto boxed_m = BoxedExtent(m, cfg.box_align_m);
  const auto boxed_n = BoxedExtent(n, cfg.box_align_n);
  if (!boxed_m || !boxed_n || *boxed_m > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      *boxed_n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return std::nullopt;
  }
  return L0cPhysicalElements(static_cast<int64_t>(*boxed_m), static_cast<int64_t>(*boxed_n), cfg.l0c_align_m);
}

// ===========================================================================
// Candidate scoring
// ===========================================================================

// One enumerated design-space combination (the axes beyond the tile shape).
// dbA / dbB are derived from `stat`; dbc is the L0C double-buffer choice.
struct Regime {
  Stationarity stat = Stationarity::kOutputStationary;
  bool dbc = false;  // true => dbC = 2 (drain hidden)
};

// Per-operand double-buffer depth derived from stationarity: the stationary
// operand is single-buffered (false), the moving operand(s) double-buffered.
struct OperandDB {
  bool a = true;
  bool b = true;
};
OperandDB DeriveOperandDB(Stationarity stat) {
  switch (stat) {
    case Stationarity::kAStationary:
      return {/*a=*/false, /*b=*/true};  // A pinned
    case Stationarity::kBStationary:
      return {/*a=*/true, /*b=*/false};  // B pinned
    case Stationarity::kOutputStationary:
      break;
  }
  return {/*a=*/true, /*b=*/true};  // both stream
}

struct Candidate {
  int m = 0;
  int n = 0;
  int k = 0;
  backend::AscendL0CostModel::MatmulCost cost;
  Regime regime;
};

// All legal k values for a fixed (m, n), ascending. k is a REAL search axis:
// the MAD term ceil(K/k)*ceil(k/kt) is NOT monotonic in k when kt != align_k
// (e.g. bytes_a=1 -> kt=32 > align_k=16), so the largest legal k is not always
// wall-optimal. The caller must score every returned k, not just the largest.
//
// Legality mirrors the three regimes:
//   * legacy (no relaxation): aligned k that DIVIDE K -- the pass has no
//     K-boundary handling, so a non-divisor k would be skipped (PH-AT-007).
//   * allow_k_boundary: any aligned k <= capacity, PLUS k == K when the full K
//     reduction fits one L0 block (a single block; K and k == K obey align_k).
//   * allow_padding: aligned k bounded by the aligned-up problem size.
std::vector<int> EnumerateLegalKs(int m, int n, const L0TileConfig& cfg, int64_t A0, int64_t B0) {
  std::vector<int> ks;
  const auto boxed_m = BoxedExtent(m, cfg.box_align_m);
  const auto boxed_n = BoxedExtent(n, cfg.box_align_n);
  if (!boxed_m || !boxed_n || *boxed_m > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      *boxed_n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return ks;
  }
  const int64_t k_from_a = A0 / static_cast<int64_t>(*boxed_m);
  const int64_t k_from_b = B0 / static_cast<int64_t>(*boxed_n);
  const int64_t cap = std::min(k_from_a, k_from_b);  // max k that fits L0a and L0b
  // Both padded bounds must use the same grid, including when min_k > K.
  const int64_t k_problem = cfg.allow_padding ? AlignUp(std::max<int64_t>(cfg.K, cfg.min_k), cfg.align_k)
                                              : static_cast<int64_t>(cfg.K);
  const int64_t k_hi = AlignDown(std::min(cap, k_problem), cfg.align_k);
  // allow_k_boundary admits a NON-DIVISOR k (the K-peel) ONLY when K is itself
  // align_k-aligned: then every full block AND the peeled tail (K - floor(K/k)*k)
  // obey the emitted operand alignment. A misaligned K has no valid k-tiling
  // (an illegally boxed tail or whole-K block), so it yields no candidate
  // here and the pass skips the matmul (PH-AT-007) rather than emit invalid extracts.
  const bool peel_ok = cfg.allow_k_boundary && (cfg.K % cfg.align_k == 0);
  for (int64_t k = AlignUp(static_cast<int64_t>(cfg.min_k), cfg.align_k); k <= k_hi; k += cfg.align_k) {
    if (!cfg.allow_padding && !peel_ok && cfg.K % k != 0) continue;  // divisors only
    ks.push_back(static_cast<int>(k));
  }
  return ks;
}

// Only full-K sweeps can hold one panel across output tiles. Selection
// of the cheaper legal traversal and all cycle estimates belong to the model.
backend::AscendL0CostModel::MatmulPlan TilePlan(int m, int n, int k, const L0TileConfig& cfg,
                                                const Regime& regime) {
  using Reuse = backend::AscendL0CostModel::PanelReuse;
  auto reuse = Reuse::ChooseCheaper;
  if (regime.stat == Stationarity::kAStationary) {
    reuse = Reuse::HoldLeft;
  } else if (regime.stat == Stationarity::kBStationary) {
    reuse = Reuse::HoldRight;
  } else if (cfg.independent_output_tiles || k < cfg.K) {
    reuse = Reuse::StreamBoth;
  }
  return {{cfg.M, cfg.N, cfg.K},       {m, n, k}, cfg.bytes_a,      cfg.bytes_b, cfg.bytes_c,
          cfg.reduction_iterations,    reuse,     cfg.drain_target, cfg.c_read,  regime.dbc,
          cfg.price_direct_store_edges};
}

// Ordering: lower is better. Primary key is the roofline wall (cycles); ties
// (equal cycles) break by lex (padded_compute, ceil(K/k), C_load, -m*n, -k).
bool Better(const Candidate& a, const Candidate& b, const L0TileConfig& cfg) {
  if (a.cost.cycles != b.cost.cycles) return a.cost.cycles < b.cost.cycles;
  if (a.cost.padded_compute != b.cost.padded_compute) return a.cost.padded_compute < b.cost.padded_compute;
  const int64_t a_kblocks = CeilDiv(cfg.K, a.k);
  const int64_t b_kblocks = CeilDiv(cfg.K, b.k);
  if (a_kblocks != b_kblocks) return a_kblocks < b_kblocks;
  // Prefer less hidden MTE1 work when the MAD term masks a difference
  // in traversal count, bandwidth or instruction startup.
  if (a.cost.load_cycles != b.cost.load_cycles) return a.cost.load_cycles < b.cost.load_cycles;
  const int64_t a_area = static_cast<int64_t>(a.m) * a.n;
  const int64_t b_area = static_cast<int64_t>(b.m) * b.n;
  if (a_area != b_area) return a_area > b_area;  // larger area preferred
  return a.k > b.k;                              // larger k preferred
}

// Build the scored candidate for an explicit (m, n, k). nullopt if illegal
// (below min, or the output overflows L0C, or m/n exceed the problem dims
// without padding). The operand-capacity legality of k is the caller's job
// (EnumerateLegalKs only returns k that fit L0a/L0b).
std::optional<Candidate> MakeCandidate(int m, int n, int k, const L0TileConfig& cfg, int64_t C0,
                                       const Regime& regime) {
  if (m < cfg.min_m || n < cfg.min_n || k < cfg.min_k) return std::nullopt;
  if (cfg.max_n > 0 && n > cfg.max_n) return std::nullopt;
  const bool is_full_k_output_grid = k == cfg.K && (m != cfg.M || n != cfg.N);
  const bool output_stationary = regime.stat == Stationarity::kOutputStationary;
  const bool n_resource_is_pipelined = regime.stat == Stationarity::kAStationary || output_stationary;
  if (cfg.max_n_pipelined > 0 && is_full_k_output_grid && n_resource_is_pipelined &&
      n > cfg.max_n_pipelined) {
    return std::nullopt;
  }
  // Without padding, the chosen tile must not exceed the problem dimensions.
  // Aligned-down boundary tiles (m <= M but M % m != 0) are still permitted —
  // the full-K emitter peels the partial boundary into a straight-line tail.
  if (!cfg.allow_padding && (m > cfg.M || n > cfg.N)) return std::nullopt;
  auto c_elements = CandidateL0cPhysicalElements(m, n, cfg);
  if (!c_elements || *c_elements > static_cast<uint64_t>(C0)) return std::nullopt;
  const auto plan = TilePlan(m, n, k, cfg, regime);
  if (cfg.max_n_nested_pipelined > 0 && is_full_k_output_grid && output_stationary &&
      n > cfg.max_n_nested_pipelined && cfg.cost_model.PreferRowsOuter(plan)) {
    return std::nullopt;
  }
  return Candidate{m, n, k, cfg.cost_model.EstimateMatmul(plan), regime};
}

// Enumerate the legal aligned (m, n, k) grid under capacity C0 for one
// design-space regime and return its minimum-wall tile. EVERY legal k per
// (m, n) is scored (k is not monotone in wall -- see EnumerateLegalKs), so this
// is a true exhaustive search over the regime's tile shapes, not (m, n) with a
// largest-k shortcut.
//
// require_inner_pair: only tiles with at least two full interior iterations on
//   the moving inner axis are considered. BuildFullKPipelined attaches the dbC
//   marker to that loop only, so the stationary outer axis may have one tile.
//   Use floor division here: a peeled partial-boundary tile is emitted outside
//   the pipeline and cannot provide the second ping/pong stage.
// require_full_k: only tiles that reduce K in a single pass (k == K) are
//   considered -- needed for the operand-stationary routes (A/B held across K)
//   and for the dbC=2 ping-pong (realized only by the full-K pipelined emitter).
//
// Complexity: O((C0 / align^2) * (K / align_k)) per matmul -- the (m, n) grid is
// bounded by AlignUp(AlignUp(m,box_align_m),l0c_align_m) *
// AlignUp(n,box_align_n) <= C0 and the boxed L0A/L0B capacities, k by
// K/align_k. A hardware constant per op, independent of IR size. The chooser
// runs once per matmul op (matmul ops are O(N)), so the pass stays linear in
// the IR.
std::optional<Candidate> EnumerateBest(const L0TileConfig& cfg, const Regime& regime, int64_t A0, int64_t B0,
                                       int64_t C0, bool require_inner_pair, bool require_full_k) {
  const int64_t m_min = AlignUp(static_cast<int64_t>(cfg.min_m), cfg.align_m);
  const int64_t n_min = AlignUp(static_cast<int64_t>(cfg.min_n), cfg.align_n);
  const int64_t m_hi =
      cfg.allow_padding ? AlignUp(static_cast<int64_t>(std::max(cfg.M, cfg.min_m)), cfg.align_m) : cfg.M;
  int64_t n_hi =
      cfg.allow_padding ? AlignUp(static_cast<int64_t>(std::max(cfg.N, cfg.min_n)), cfg.align_n) : cfg.N;
  if (cfg.max_n > 0) n_hi = std::min<int64_t>(n_hi, cfg.max_n);
  std::optional<Candidate> best;
  for (int64_t m = m_min; m <= m_hi; m += cfg.align_m) {
    const auto boxed_m = BoxedExtent(m, cfg.box_align_m);
    const auto boxed_min_n = BoxedExtent(n_min, cfg.box_align_n);
    if (!boxed_m || !boxed_min_n || *boxed_m > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        *boxed_min_n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      break;
    }
    auto physical_m_elements = L0cPhysicalElements(static_cast<int64_t>(*boxed_m), /*n=*/1, cfg.l0c_align_m);
    if (!physical_m_elements ||
        *physical_m_elements > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      break;
    }
    const int64_t physical_m = static_cast<int64_t>(*physical_m_elements);
    // n >= min_n must fit the physical accumulator footprint; once it cannot,
    // no larger m can either.
    if (physical_m > C0 / static_cast<int64_t>(*boxed_min_n)) break;
    const int64_t n_max = std::min<int64_t>(n_hi, C0 / physical_m);
    for (int64_t n = n_min; n <= n_max; n += cfg.align_n) {
      if (n < cfg.N && n % cfg.n_origin_alignment != 0) continue;
      if (require_inner_pair) {
        const auto plan = TilePlan(static_cast<int>(m), static_cast<int>(n), cfg.K, cfg, regime);
        if ((cfg.cost_model.PreferRowsOuter(plan) ? cfg.N / n : cfg.M / m) < 2) continue;
      }
      for (const int k : EnumerateLegalKs(static_cast<int>(m), static_cast<int>(n), cfg, A0, B0)) {
        if (require_full_k && k != cfg.K) continue;
        // Source and inner pipelines compose storage memberships, not source
        // reduction arithmetic. A boundary window cannot exceed this boxed
        // maximum, so this also validates its selected K and peeled K tail.
        const auto db = DeriveOperandDB(regime.stat);
        const int64_t depth_a = k < cfg.K ? (db.a ? 2LL : 1LL) * cfg.reduction_pipeline_stages
                                          : std::max(db.a ? 2 : 1, cfg.reduction_pipeline_stages);
        const int64_t depth_b = k < cfg.K ? (db.b ? 2LL : 1LL) * cfg.reduction_pipeline_stages
                                          : std::max(db.b ? 2 : 1, cfg.reduction_pipeline_stages);
        // With a source pipeline, the separately emitted K peel is replicated
        // beside the inner pipeline's operand roots. Reserve it as well. A
        // lone full block plus peel is already covered by the two-slot budget.
        const int64_t tail = cfg.reduction_pipeline_stages > 1 && cfg.K / k >= 2 ? cfg.K % k : 0;
        const int64_t extra_tail = tail * static_cast<int64_t>(cfg.reduction_pipeline_stages);
        const int64_t stored_k_a = depth_a * k + extra_tail;
        const int64_t stored_k_b = depth_b * k + extra_tail;
        const auto boxed_n = BoxedExtent(n, cfg.box_align_n);
        if (!boxed_n || *boxed_m > cfg.l0a_bytes / cfg.bytes_a / stored_k_a ||
            *boxed_n > cfg.l0b_bytes / cfg.bytes_b / stored_k_b) {
          continue;
        }
        auto c = MakeCandidate(static_cast<int>(m), static_cast<int>(n), k, cfg, C0, regime);
        if (c && (!best || Better(*c, *best, cfg))) best = c;
      }
    }
  }
  return best;
}

// Operand (L0A/L0B) element budgets for a regime: stationary operand uses the
// full buffer (depth 1), the moving operand is halved (depth 2).
int64_t L0aBudget(const L0TileConfig& cfg, const OperandDB& db) {
  return static_cast<int64_t>(cfg.l0a_bytes) / (static_cast<int64_t>(cfg.bytes_a) * (db.a ? 2 : 1));
}
int64_t L0bBudget(const L0TileConfig& cfg, const OperandDB& db) {
  return static_cast<int64_t>(cfg.l0b_bytes) / (static_cast<int64_t>(cfg.bytes_b) * (db.b ? 2 : 1));
}
// L0C element budget per accumulator: halved for dbC=2. Candidate legality
// additionally applies caller-side m/n boxing and then rounds m up to
// cfg.l0c_align_m before applying this budget.
int64_t L0cBudget(const L0TileConfig& cfg, const Regime& r) {
  return static_cast<int64_t>(cfg.l0c_bytes) / (static_cast<int64_t>(cfg.bytes_c) * (r.dbc ? 2 : 1));
}

}  // namespace

L0TileResult ChooseL0Tile(const L0TileConfig& cfg) {
  // 1. Validate inputs.
  CHECK(cfg.M > 0 && cfg.N > 0 && cfg.K > 0)
      << "ChooseL0Tile: M, N, K must all be positive (got " << cfg.M << ", " << cfg.N << ", " << cfg.K << ")";
  CHECK(cfg.reduction_iterations >= 0) << "ChooseL0Tile: reduction_iterations must be non-negative";
  CHECK(cfg.reduction_pipeline_stages > 0) << "ChooseL0Tile: reduction_pipeline_stages must be positive";
  CHECK(cfg.l0a_bytes > 0 && cfg.l0b_bytes > 0 && cfg.l0c_bytes > 0)
      << "ChooseL0Tile: L0 capacities must be positive";
  CHECK(cfg.bytes_a > 0 && cfg.bytes_b > 0 && cfg.bytes_c > 0)
      << "ChooseL0Tile: element byte sizes must be positive";
  CHECK(cfg.min_m > 0 && cfg.min_n > 0 && cfg.min_k > 0)
      << "ChooseL0Tile: minimum tile dimensions must be positive";
  CHECK(cfg.max_n == 0 || cfg.max_n >= cfg.min_n)
      << "ChooseL0Tile: max_n must be zero (unbounded) or at least min_n (got max_n=" << cfg.max_n
      << ", min_n=" << cfg.min_n << ")";
  CHECK(cfg.max_n_pipelined >= 0 &&
        (cfg.max_n == 0 || cfg.max_n_pipelined == 0 || cfg.max_n_pipelined <= cfg.max_n))
      << "ChooseL0Tile: max_n_pipelined must be non-negative and no greater than max_n when both "
         "are bounded (got max_n_pipelined="
      << cfg.max_n_pipelined << ", max_n=" << cfg.max_n << ")";
  CHECK(cfg.max_n_nested_pipelined >= 0 && (cfg.max_n_pipelined == 0 || cfg.max_n_nested_pipelined == 0 ||
                                            cfg.max_n_nested_pipelined <= cfg.max_n_pipelined))
      << "ChooseL0Tile: max_n_nested_pipelined must be non-negative and no greater than "
         "max_n_pipelined when both are bounded (got max_n_nested_pipelined="
      << cfg.max_n_nested_pipelined << ", max_n_pipelined=" << cfg.max_n_pipelined << ")";
  CHECK(cfg.align_m > 0 && cfg.align_n > 0 && cfg.align_k > 0 && cfg.l0c_align_m > 0 && cfg.box_align_m > 0 &&
        cfg.box_align_n > 0)
      << "ChooseL0Tile: tile and physical L0C alignments must be positive";
  CHECK(cfg.n_origin_alignment > 0) << "ChooseL0Tile: N extraction origin alignment must be positive";
  const auto& costs = cfg.cost_model;
  CHECK(costs.bw_l0a > 0.0 && costs.bw_l0b > 0.0 && costs.bw_drain > 0.0)
      << "ChooseL0Tile: roofline bandwidths must be strictly positive (got bw_a=" << costs.bw_l0a
      << ", bw_b=" << costs.bw_l0b << ", bw_drain=" << costs.bw_drain
      << ") -- they divide the load/drain cost.";
  CHECK(costs.drain_c0_bytes > 0 && costs.drain_row_cycles >= 0.0 && costs.drain_penalty_cycles >= 0.0 &&
        costs.drain_fixed_cycles >= 0.0)
      << "ChooseL0Tile: drain params must be non-negative with a positive fractal C0 (got drain_c0_bytes="
      << costs.drain_c0_bytes << ", drain_row_cycles=" << costs.drain_row_cycles
      << ", drain_penalty_cycles=" << costs.drain_penalty_cycles
      << ", drain_fixed_cycles=" << costs.drain_fixed_cycles << ").";

  // Without padding, the problem dimensions themselves must already meet the
  // cube minimum. Callers (the pass) should pre-screen and skip with a
  // perf-hint rather than rely on the chooser to fabricate padding.
  if (!cfg.allow_padding) {
    CHECK(cfg.M >= cfg.min_m)
        << "ChooseL0Tile: allow_padding=false but M=" << cfg.M << " is below the cube minimum tile dimension "
        << cfg.min_m << ". The pass should skip this matmul with a perf hint instead of calling the chooser.";
    CHECK(cfg.N >= cfg.min_n) << "ChooseL0Tile: allow_padding=false but N=" << cfg.N
                              << " is below the cube minimum tile dimension " << cfg.min_n;
    CHECK(cfg.K >= cfg.min_k) << "ChooseL0Tile: allow_padding=false but K=" << cfg.K
                              << " is below the cube minimum tile dimension " << cfg.min_k;
  }

  // 2. Baseline budgets for output-stationary / dbC=1 (both operands
  //    double-buffered, one full L0C accumulator). A constrained output axis
  //    may make this regime infeasible while an enabled operand-stationary
  //    regime fits its held operand in the full buffer. Preliminary capacity
  //    checks must therefore use the largest realizable operand budgets;
  //    enumeration below still applies each regime's own exact capacities.
  const OperandDB os_db = DeriveOperandDB(Stationarity::kOutputStationary);
  const int64_t A0 = L0aBudget(cfg, os_db);
  const int64_t B0 = L0bBudget(cfg, os_db);
  const Regime base_regime;  // OS, dbC=1
  const int64_t C0_base = L0cBudget(cfg, base_regime);
  const int64_t max_a0 = cfg.allow_a_stationary && !cfg.independent_output_tiles
                             ? L0aBudget(cfg, DeriveOperandDB(Stationarity::kAStationary))
                             : A0;
  const int64_t max_b0 = cfg.allow_b_stationary && !cfg.independent_output_tiles
                             ? L0bBudget(cfg, DeriveOperandDB(Stationarity::kBStationary))
                             : B0;

  const auto min_m = AlignUp(static_cast<int64_t>(cfg.min_m), cfg.align_m);
  const auto min_n = AlignUp(static_cast<int64_t>(cfg.min_n), cfg.align_n);
  const auto min_boxed_m = BoxedExtent(min_m, cfg.box_align_m);
  const auto min_boxed_n = BoxedExtent(min_n, cfg.box_align_n);
  CHECK(min_boxed_m && *min_boxed_m <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
        static_cast<int64_t>(*min_boxed_m) <= max_a0 / cfg.min_k)
      << "ChooseL0Tile: L0a capacity " << max_a0 << " elements is too small to fit the minimum tile ("
      << min_m << " x " << cfg.min_k << ")";
  CHECK(min_boxed_n && *min_boxed_n <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
        static_cast<int64_t>(*min_boxed_n) <= max_b0 / cfg.min_k)
      << "ChooseL0Tile: L0b capacity " << max_b0 << " elements is too small to fit the minimum tile ("
      << cfg.min_k << " x " << min_n << ")";
  const auto min_c_elements = CandidateL0cPhysicalElements(min_m, min_n, cfg);
  CHECK(min_c_elements && *min_c_elements <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
        C0_base >= static_cast<int64_t>(*min_c_elements))
      << "ChooseL0Tile: L0c capacity " << C0_base
      << " elements is too small to fit the minimum physical tile footprint ("
      << (min_c_elements ? std::to_string(*min_c_elements) : std::string("unrepresentable"))
      << " elements for logical " << min_m << " x " << min_n << ")";

  // 3. Score every legal tile. The best panel traversal depends on both
  // the move costs and the number of MAD and FIXPIPE instructions.
  std::optional<Candidate> best =
      EnumerateBest(cfg, base_regime, A0, B0, C0_base, /*require_inner_pair=*/false,
                    /*require_full_k=*/false);
  // Explore the rest of the design space when the baseline tiles or has no
  // legal candidate. A full [M, N, K] tile that fits one L0C is "already L0-sized":
  // the caller skips tiling, so no richer algorithm (operand-stationary, dbC=2)
  // should turn it into a multi-tile grid for a marginal modelled gain the
  // lowering's loop/extract overhead would erase. Each enumerated regime is gated
  // by the realizable mask and adopted only on a STRICTLY lower wall (ties keep
  // the simpler, earlier regime -- the baseline first).
  const bool is_tiled = !best || !(best->m == cfg.M && best->n == cfg.N && best->k == cfg.K);
  if (is_tiled && !cfg.independent_output_tiles) {
    std::vector<Stationarity> stats = {Stationarity::kOutputStationary};
    if (cfg.allow_a_stationary) stats.push_back(Stationarity::kAStationary);
    if (cfg.allow_b_stationary) stats.push_back(Stationarity::kBStationary);
    for (const Stationarity stat : stats) {
      const OperandDB db = DeriveOperandDB(stat);
      const int64_t a0 = L0aBudget(cfg, db);
      const int64_t b0 = L0bBudget(cfg, db);
      const bool is_os = stat == Stationarity::kOutputStationary;
      for (int dbc = 0; dbc <= (cfg.allow_double_buffer_c && cfg.reduction_iterations > 0 ? 1 : 0); ++dbc) {
        const Regime r{stat, /*dbc=*/dbc == 1};
        if (is_os && !r.dbc) continue;  // baseline, already scored
        const int64_t c0 = L0cBudget(cfg, r);
        if (!min_c_elements || c0 < static_cast<int64_t>(*min_c_elements)) {
          continue;  // can't fit the physical minimum tile
        }
        // Operand-stationary pins an operand across K (k == K); dbC=2 needs the
        // full-K emitter and at least two full iterations of its moving inner
        // loop. The stationary outer axis may contain a single tile.
        const bool require_full_k = !is_os || r.dbc;
        const bool require_inner_pair = r.dbc;
        auto cand = EnumerateBest(cfg, r, a0, b0, c0, require_inner_pair, require_full_k);
        // Cross-regime tie policy: a non-baseline regime is adopted only on a
        // STRICTLY lower wall, so an equal-wall A/B-stationary or dbC=2 candidate
        // never displaces the already-scored output-stationary baseline. This is
        // a deterministic "prefer the simpler lowering" rule, not enumeration
        // order. (Within a regime, Better() applies the full lexicographic key.)
        if (cand && (!best || cand->cost.cycles < best->cost.cycles)) best = cand;
      }
    }
  }

  CHECK(best) << "ChooseL0Tile: no legal (m, n, k) tile found for M=" << cfg.M << ", N=" << cfg.N
              << ", K=" << cfg.K << ". This indicates the hardware capacity is below the configured "
              << "minimum tile shape; check L0a/L0b/L0c bytes and min_m/min_n/min_k.";

  L0TileResult result;
  result.m = best->m;
  result.n = best->n;
  result.k = best->k;
  result.estimated_traffic_bytes = best->cost.traffic_bytes;
  result.estimated_cost_cycles = best->cost.cycles;
  result.padded_compute_volume = best->cost.padded_compute;
  result.stationarity = best->regime.stat;
  result.double_buffer_c = best->regime.dbc;
  // This flag describes the full-K output-stationary emitter only.
  result.os_holds_a = cfg.cost_model.PreferRowsOuter(TilePlan(best->m, best->n, cfg.K, cfg, base_regime));

  // 6. Perf-hint diagnostics for borderline cases (callers may forward via
  //    EmitDiagnostics with severity PerfHint).
  if (cfg.M < cfg.min_m || cfg.N < cfg.min_n || cfg.K < cfg.min_k) {
    std::stringstream ss;
    ss << "Matmul shape (M=" << cfg.M << ", N=" << cfg.N << ", K=" << cfg.K
       << ") is below the cube minimum tile dimension " << cfg.min_m << "; tile shape padded up to ("
       << result.m << ", " << result.n << ", " << result.k
       << "). Consider reshaping or fusing with adjacent ops to amortise the padding.";
    result.perf_hint = ss.str();
  }

  return result;
}

}  // namespace utils
}  // namespace ir
}  // namespace pypto
