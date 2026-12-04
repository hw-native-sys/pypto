# AutoTileMatmulL0 Pass

Automatic L0C double buffering is disabled for PYPTO and DSA_RP, including the
legacy `enable_pypto_l0c_double_buffer=True` opt-in. These planners select the
best single-C geometry using the full L0C capacity. PTOAS retains its existing
automatic dbC selection for native allocator compatibility, independently of
the legacy flag. Explicit buffering attributes and their lowering are preserved.

L0 tiling for static 2D `tile.matmul`, `tile.matmul_acc`, and `tile.matmul_bias`: pick an L0 tile shape `(m, n, k)` from the active backend's L0 capacities and rewrite the call into a 2-stage pipelined K-loop with per-iter Mat→Left/Right `tile.extract`s. Capacity checks use the accumulator's physical L0C footprint, not just its logical shape. When that footprint exceeds L0c, the pass M/N-tiles a fresh plain or biased matmul, or the canonical frontend split-K create/pipeline/store chain, into `[m, n]` output sub-tiles.

## Overview

Mat-resident matmuls produced upstream by `ConvertTensorToTileOps` + [`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md) carry full `(M, N, K)` operand shapes — almost always larger than the cube unit's L0a/L0b/L0c capacity. This pass picks an L0-fitting `(m, n, k)` and rewrites the matmul into a K-loop whose body extracts `[m, k]` and `[k, n]` slabs into `Left` / `Right` and accumulates into an `Acc`-resident iter-arg. The loop is marked `ForKind::Pipeline` with `pipeline_stages=2` so the downstream [`LowerPipelineLoops`](33-lower_pipeline_loops.md) pass produces a 2-deep ping-pong on the per-iter operand extracts.

An operand already placed in `Left` or `Right` is a manual L0 scheduling decision, so AutoTile does not silently replace or subdivide it. Legal manual tiles remain untouched. If one static operand by itself exceeds its backend space—for example an FP16 `Right[256, 256]` requiring 131072 bytes in a 65536-byte L0B—the pass instead fails at that operand with its variable name, physical shape, dtype, required/available bytes, and two fixes: keep the operand in `Mat` and pass it directly to the matmul so AutoTile can choose legal L0 tiles, or manually extract a smaller L0 tile. This early operation-specific error prevents the later allocator failure from being preceded by an irrelevant MemoryReuse fallback warning.

Already-L0 pipelines are not automatically marked for accumulator double buffering. An explicit `pipeline_double_buffer_c` attribute remains a caller-owned scheduling decision and is preserved.

**K-tiling vs M/N-tiling.** When the chooser returns `m == M` and `n == N` the output's **physical** allocation fits L0c, so only the K dimension is tiled (one K-loop). Ordinary capacity is `AlignUp(M, GetL0cMAlignment(dtype)) × N × bytes_c`; on Ascend910, for example, a logical INT32 `M = 16` accumulator occupies 32 physical rows. The canonical split-K path also passes its operand layouts' Mat-box granularity into the chooser: it charges `AlignUp(AlignUp(m, box_m), l0c_align_m) × AlignUp(n, box_n) × bytes_c`, plus the correspondingly boxed L0A/L0B panels, before selecting a tile. When the chooser returns `m < M` or `n < N`, the output would overflow L0c. The pass tiles the **output** into a `ceil(M/m) × ceil(N/n)` grid. For a fresh plain or biased matmul it computes and places every sub-tile directly; a biased matmul replaces a single-use full bias load, with only sibling loads between it and the matmul, by `[1, n]` window loads from the same effect-free observation region and applies each window once on the first K block of its output tile. Biased matmul currently requires M/N/K to satisfy the operands' boxed layout alignment; plain matmul retains its padded boundary support. For the canonical frontend split-K form, the pass clones the complete source K reduction for every output sub-tile. An oversized full `[M, N]` Acc is never materialized. The output tensor is chained through the per-sub-tile stores in SSA form (`out → out_t0 → out_t1 → …`).

**One physical-size contract.** `ChooseL0Tile` and `InitMemRef` all use the same backend-aware L0C row-footprint helper. Canonical split-K additionally supplies its shared layout-aware Mat box alignment to `ChooseL0Tile`, so selection applies the same M/N padding that its load rebuilding will materialize before the common L0C row padding. A tile admitted by either planner is therefore allocated with the padded shape used by the capacity decision; two live padded accumulators cannot be assigned adjacent logical ranges that overlap physically.

**Fits-L0c chained cast-fold.** A chained matmul whose `[M, N]` result *fits* L0c (no M/N tiling) but feeds a second matmul through a downcast — `c = matmul(a, b); cb = cast(c, bf16); d = matmul(cb, e)` — needs the bf16 intermediate in **Mat** (L1) for the consumer. Left alone, `tile.cast` lowers to a **Vector** `pto.tcvt` (a cube→vector→cube round-trip that overflows the Vec buffer at `[128, 128]`). Instead the pass folds the cast into a **single full-window** Acc→Mat `tile.assemble` — the same `MatScratchPlacer` as the oversized Mat-scratch path, but one `PlaceAt` at offset `(0, 0)` rather than a grid — so the downcast stays on the cube as a FIXPIPE `pto.tinsert`. This is a cast-peephole independent of K tiling: it fires whether the producer was left whole (`k == K`) or K-looped (`k < K`), and only when every use of the cast result is a matmul operand (a non-matmul consumer keeps the Vector cast). The fold also mirrors exactly what FIXPIPE can reproduce — an **`f32 → bf16/f16`** downcast whose round mode is **`rint`** (round-half-to-*even*), FIXPIPE's fixed tie rule — the same on A2/A3 and A5 (the pto-isa CPU reference narrows via `std::bfloat16_t` with no arch branch, and `pto.tinsert` carries no `rmode`; the backends differ only in the scratch dtype, not the rounding). A non-`f32` accumulator (e.g. an `int32` matmul result, which would need a scaled *dequant*), the cast's default **`round`** mode (round-half-*away*), or a directional/truncating mode (`none`/`floor`/`ceil`/`trunc`/`odd`) all keep the Vector `pto.tcvt` — the only path that honors the requested `rmode` — and the pass emits a `PH-AT-010` hint pointing at `mode="rint"`. The same guard (`CastFoldableToFixpipeMat`) gates the oversized Mat-scratch fold below. Oversized results never reach this peephole — their cast is folded per sub-tile by the M/N path above.

An explicit `MemRef` on the cast result keeps the cast in its declared allocation and slot. This applies to both the whole-result and M/N-tiled cast folds.

**Pipeline position**: After [`LegalizeTileCast`](19-legalize_tile_cast.md), before [`CanonicalizeTileSlice`](21-canonicalize_tile_slice.md) and [`InferTileMemorySpace`](22-infer_tile_memory_space.md). All tile ops are already 2D and memory spaces have not yet been inferred.

**Requirements**: `SSAForm`, `SplitIncoreOrch`, `IncoreTileOps`, `TileOps2D`, `NormalizedStmtStructure`.

**Produces**: same as required (property-preserving rewrite).

**Invalidates**: nothing.

**When to use**: Always, as part of the default tile-stage pipeline. The pass is a no-op when no Mat-resident matmul needs tiling or cast folding.

## API

| C++ | Python | Level |
| --- | ------ | ----- |
| `pass::AutoTileMatmulL0()` | `passes.auto_tile_matmul_l0()` | Program-level |

```python
from pypto.pypto_core import passes

l0_tile_pass = passes.auto_tile_matmul_l0()
program_tiled = l0_tile_pass(program)
```

## Algorithm

For each `tile.matmul`, `tile.matmul_acc`, or `tile.matmul_bias` in an InCore-typed function:

1. **Filter** — operand layout: `(lhs, rhs)` for `tile.matmul`, `(acc, lhs, rhs)` or `(acc, lhs, rhs, init_cond)` for `tile.matmul_acc`, and `(lhs, rhs, bias)` for `tile.matmul_bias`. Arity 4 is accepted **only** for the accumulate kind — a fresh matmul has no accumulator to predicate and `tile.matmul_bias` carries no `init_cond` operand. All matrix operands must be `Var`/`IterArg` (via `AsVarLike`) of `TileType` with static 2D shape. Before the residency filter, a static matrix operand already in its final `Left`/`Right` space is rejected when its physical footprint alone exceeds L0A/L0B; this impossible manual allocation cannot be repaired by reuse or planner choice. Individually legal manual L0 operands remain untouched. For automatic tiling, the right (B) operand must be `memory_space == Mat`. Plain/accumulating matmul retains the historical `Mat`-or-`Vec` left operand support; biased matmul deliberately requires both matrix operands in `Mat`. Its bias must be `[1, N]`, resident in `Mat` or `Bias`, and use the accumulator dtype (FP32 for floating-point matrix operands, INT32 for integer matrix operands). A Mat-resident bias additionally requires a backend-supported Mat→Bias dtype pair. Biased M/N/K must satisfy the matrix operands' layout-derived boxed alignment. Other cases are skipped or diagnosed conservatively.
2. **Pick L0 tile shape** — call `utils::ChooseL0Tile(cfg)` with the active `BackendHandler`'s `GetCapacityBytes()` (for `MemorySpace::Left`, `Right`, and `Acc`), `GetL0FractalAlignment()` / `GetMinL0TileDim()`, `GetL0cMAlignment(accumulator_dtype)`, and `GetL0CostModel()` (L1↔L0 bandwidths + MAD issue overhead), plus per-operand element width (`bytes_a/b/c`) read from the call's result type. Biased matmul additionally caps candidate N with `GetCapacityBytes(MemorySpace::Bias) / bytes_c`; this is a hard auxiliary-SRAM limit, not a roofline coefficient. For a Mat-backed bias reconstructed inside a full-K output grid, the same exhaustive search applies schedule-aware caps: B-stationary keeps one Bias slot, A-stationary and output-stationary with N outer use two, and output-stationary with N in the inner pipeline composes both pipeline memberships and uses four. An already-Bias-resident source is defined outside the grid and always consumes one slot. Candidate L0C legality is `AlignUp(AlignUp(m, box_align_m), l0c_align_m) × AlignUp(n, box_align_n) × bytes_c × dbC <= L0C`; the box alignments default to 1 and are set from the canonical split-K operands' effective Mat layouts when that path will physically pad a window. The boxed M/N extents also gate L0A/L0B. The logical work shape and roofline accounting remain `[m, n]`. `c_read = is_matmul_acc` because `tile.matmul_acc` threads the caller's accumulator through the K-loop's iter-arg (γ_C = 2, doubling the C traffic the model charges). The chooser returns `(m, n, k)` plus the chosen design point — an **exhaustive roofline-`wall` minimum**, not a closed form; see [Cost model & design space](#cost-model--design-space-choosel0tile) below.
3. **Skip if already L0-sized** — `(m, n, k) == (M, N, K)`.
4. **Skip with `PerfHint` for unsupported regimes**:
   - Sub-byte dtypes (cube path doesn't support them) — `PH-AT-003`.
   - `ChooseL0Tile` rejects the configuration — `PH-AT-005`.
5. **Build the K-loop** (per output sub-tile — the whole output when K-only, or each `[m, n]` sub-tile when M/N tiling):
   - `tile.matmul` — iter-arg init is the Acc-resident `tile.create([m, n], dtype, target_memory=Acc)` seed; the loop body is one predicated `tile.matmul_acc(c_iter, sa, sb, ko == 0)` whose predicate overwrites the accumulator on the first L0 block and accumulates into it afterwards. Because `tile.matmul_acc` declares `set_output_reuses_input(0)`, the create / call / yield / return_var chain is one L0C buffer by construction. The peeled `if ko == 0` shape this replaces put one logical value on **two** Acc buffers and merged them at a phi — a state no supported target can realize, since nothing reads L0C but the FIXPIPE drain and there is therefore no Acc→Acc copy to reconcile the arms.
   - `tile.matmul_acc` — iter-arg init is the caller's accumulator directly (its type already matches the per-iter `tile.matmul_acc` output); every iteration is uniform `tile.matmul_acc`. The 3-operand spelling emits no predicate at all, because the caller's accumulator is already live on the first iteration and must never be overwritten. The 4-operand spelling carries the caller's `init_cond`, which means "this is the first K step of the *user's* reduction" — the emitted call ANDs it with the loop's own `ko == 0` ("the first L0 block of that step"), so the accumulator is overwritten only where both hold. A lone straight-line full block (`⌊K/k⌋ == 1`) forwards `init_cond` verbatim: that block *is* the first K block, so composing a statically-true `ko == 0` would only add a foldable node. The peeled partial tail drops the predicate entirely and emits the 3-operand call — it runs at a K offset past every full block, so it is never the first block.
   - `tile.matmul_bias` — the first K block is **head-peeled** out of the loop: a straight-line `tile.matmul_bias` applies the bias exactly once *and* mints the accumulator, and the loop then runs over the remaining full blocks accumulating into it with plain `tile.matmul_acc`. `tile.matmul_bias` carries no `init_cond` operand, so it cannot use the predicated body a plain `tile.matmul` gets; peeling reaches the same one-buffer chain without a predicate. It deliberately does **not** peel into an `IfStmt`: a phi between the fresh `tile.matmul_bias` and the in-place `tile.matmul_acc` would give one logical value two producers on two L0C buffers, which no target can realize (there is no `Acc`→`Acc` copy) and which `MemoryReuse` can only repair after the fact by rewriting buffer identity. With exactly two full blocks the second is straight-line too, since a 1-trip pipeline loop would be degenerate. The pass therefore generates no accumulator phi at all. For N tiling, the matching window is reconstructed as an independent tensor→Mat `tile.load`, then transferred with `tile.move` to Bias (`pto.tload` + `pto.tmov`). A zero-copy one-row Mat `tile.slice` is not used because its boxed `pto.subview` is not PTOAS-legal.
   - Per-iter operand extracts use `tile.extract(src, idx_row, idx_col, [shape], target_memory=Left|Right)` — the SSA-form fusion of the older `tile.slice` (Mat-resident result) + `tile.mov` (Mat→Left/Right) pair. This eliminates the intermediate Mat-resident slice tile and lowers to `pto.textract` rather than `pto.subview`, sidestepping the latter's `valid_row` codegen mismatch. For an output sub-tile at origin `(mi, ni)` the extracts slice `lhs[mi:mi+m, ko:ko+k]` and `rhs[ko:ko+k, ni:ni+n]`; the K-only case is `mi == ni == 0`, `m == M`, `n == N`.
   - **Vec left operand staging** — when the left (A) operand is `Vec`-resident (PV / `score·V`), a single `tile.move(lhs, target_memory=Mat)` is emitted **before** the K-loop and the per-iter Left extract slices from that staged Mat tile (so the extract source is Mat exactly like the QK path). Keeping the Vec→Mat crossing a `tile.move` lets [`ExpandMixedKernel`](26-expand_mixed_kernel.md) recognise it (`CollectCVBoundaryMoves` only matches `tile.move`) and lower it to the cross-core `tpop_from_aiv` handshake (which lands the data in Mat). Extracting straight from the Vec tile would instead leave the operand a dangling cross-boundary free variable on the cube side.
   - The K-loop is `ForKind::Pipeline` with `pipeline_stages=2`.
   - **Non-divisor K (K-boundary peel)** — when the chosen `k` does not divide `K`, the pipelined loop covers only the `⌊K/k⌋` full blocks (bound `⌊K/k⌋·k`) and a straight-line `tile.matmul_acc` peels the partial last block of width `K − ⌊K/k⌋·k`; when only one full block fits (`⌊K/k⌋ == 1`), a single straight-line full block + tail replaces the loop. The K grid is the stricter of the backend fractal and the emitted Left-column/Right-row boxed alignments: 32 elements for INT8, normally 16 for BF16/FP16. This applies to plain, accumulating and biased matmuls, with or without dbC. Both `K` and selected `k` obey this grid, so any peeled tail also has a legal boxed width. Enumeration rounds `min_k` up to the grid rather than treating it as a grid offset. The chooser admits non-divisor `k` only with `allow_k_boundary`, which this pass enables. A source `K` that is not aligned to the required grid is left untouched with `PH-AT-007`, rather than generating an invalid full block or tail.
6. **M/N tiling (when `m < M` or `n < N`)** — the output exceeds L0c, or the cost model selects a smaller output tile.

   For a **fresh `tile.matmul` or `tile.matmul_bias` whose result is consumed by exactly one supported `tile.store(c, base, out[, shapes])`**, with that consumer store as the first non-load statement after the matmul, the pass tiles the output into a `ceil(M/m) × ceil(N/n)` grid: for each sub-tile origin `(mi, ni)` it computes the `[m, n]` (partial on the boundary, `min(m, M-mi) × min(n, N-ni)`) sub-tile and emits `tile.store(c_sub, [base_r + mi, base_c + ni], out_prev)`. Biased matmul also reloads the corresponding `[1, n]` bias window from the defining tensor into Mat and moves it to Bias, where the cube broadcasts it over that sub-tile's M rows. Requiring the store to be the first non-load prevents deferred grid emission from crossing an effect. When **K spans ≥ 2 L0 blocks**, each sub-tile is an independent **pipelined K-loop**. When **`k == K`**, the grid is emitted as nested loops over the divisible interior so [`LowerPipelineLoops`](33-lower_pipeline_loops.md) double-buffers the moving operand. The outer loop owns the stationary panel; output-stationary versus A/B-stationary loop order follows the chooser's design point. The L-shaped partial boundary is peeled into straight-line partial tiles, so `m`/`n` need not divide `M`/`N`. The stores chain the output tensor in SSA form; the final store's result replaces the original store downstream.

   ND direct stores support ordinary 2D offsets and explicit partition windows `[1, ..., 1, M, N]` in rank-2 or higher tensors. For an ND store, `DirectGmPlacer` preserves every leading batch offset, adds `(mi, ni)` to the final two offsets, and emits `[1, ..., 1, valid_m, valid_n]` from the subtile's valid extent. This preserves nonzero offsets and boundary tiles without changing output strides, store attributes, or the SSA output chain. Windows that collapse multiple batch pages into matrix rows, windows that differ from the full matrix shape, and ND stores without an explicit window do not use this mapping; they retain the shape-preserving K-only fallback when it fits. The canonical loop-level split-K matcher below uses the same store-geometry check; NZ destinations follow the separate constraints below.

   A **canonical frontend split-K reduction** is matched as an adjacent `tile.create([M, N])` full-output accumulator placeholder, one pipeline carrying that value through the K reduction, and one supported direct output store. The reduction itself is accepted in **either source spelling**:

   - **peeled** — an `if` with `tile.matmul` for the first K block and `tile.matmul_acc` for later blocks, merged at the branch's phi;
   - **predicated** — a single 4-operand `tile.matmul_acc(acc, lhs, rhs, init_cond)` accumulating into the loop's only iter-arg, with no branch and no phi.

   In the predicated spelling `init_cond` must be a split-K seed test: `<x> == 0` where `x` is this loop's own induction variable, or a body-local scalar defined as `<induction variable> * <nonzero constant>` (the `k0 = kb * K_TILE` spelling every peeled kernel already uses for its `if`). Matching the induction variable by identity is what rejects a caller-supplied flag or another loop's variable — neither is evidence that the accumulator is overwritten on the first K block. Such a triplet is left untouched and reported with a `PH-AT-006` hint rather than silently losing M/N tiling.

   The two distinct operands must come from direct per-iteration GM→Mat loads whose static shape and valid shape cover the full rectangular panels; the loop may contain only scalar address calculations besides those loads. The pass moves the output grid outside the source K loop: for each `(mi, ni)`, it creates a legal `[m, n]` Acc, clones the complete K loop, narrows both loads to that output window, completes the full K reduction, then stores the tile. The retiled loop keeps whichever spelling the source used, so both spellings produce the same output grid, the same narrowed loads and the same store chain, differing only in that reduction statement. Under PyPTO and DSA-RP placement, the canonical retiler directly emits the selected inner-K schedule: the peeled spelling places its K schedules behind the branch, while the predicated spelling composes `init_cond and ko == 0`. There is no second chooser invocation on a narrowed call for these planners; PTOAS retains the compatibility route described below. This ordering is essential: slicing the existing full Acc would still require the impossible `[M, N]` L0C allocation.

   The following M/N regimes remain **deferred**: an arbitrary standalone `tile.matmul_acc` with a caller-owned accumulator (it does not match the canonical chain above), a `Vec` left operand (PV path), a biased matmul whose already-`Bias`-resident source would need an unsupported Bias-to-Bias N sub-window, a Mat bias that is not a single-use 2D load with only sibling loads before the matmul, and a result consumed on-chip that is **not** consumed entirely as a matmul operand. Treating every non-load statement as a barrier preserves the original bias snapshot across intervening stores or other effects; removing the replaced full load avoids redundant traffic. A result consumed entirely as a matmul operand takes the Mat-scratch placement below.

   **Placement (direct-store vs Mat-scratch).** Both grids hand each `[m, n]` Acc sub-tile to a `SubtilePlacer`. The **`DirectGmPlacer`** stores it to the DDR output (`tile.store`, above). The **`MatScratchPlacer`** instead keeps the whole `[M, N]` result on-chip in an L1/**Mat** scratch — created once with `tile.create(target_memory=Mat)` (whose implicit NZ TileView `col_major/row_major` is the matmul-operand layout), then each sub-tile is assembled in place via `tile.assemble(scratch, sub, [mi, ni])`. For the low-precision bf16/f16 scratch used by the chained path this Acc→Mat writeback lowers to FIXPIPE `pto.tinsert`; a supported same-dtype full-window assemble uses `pto.subview` + `pto.tmov`. The pass selects Mat-scratch when the matmul result's uses are **all** matmul-operand reads *and* the `[M, N]` scratch fits the backend handler's Mat capacity (`GetCapacityBytes(MemorySpace::Mat)`) — a conservative necessary-condition gate that keeps oversized chained matmuls on the deferred `PH-AT-006` path instead of emitting an impossible on-chip allocation (a full packed-peak check that also accounts for coexisting Mat tensors is a follow-up). On selection it remaps the result `Var` to the scratch so the consumer reads it on-chip. `tile.assemble`'s `set_output_memory_inherit_input()` makes the chain share one Mat base, so the assemble is in place (no unsupported Mat→Mat preservation copy). Both the split-K (unrolled, constant offsets) and full-K (pipelined, loop-variable offsets) grids drive either placer.

   > **Legacy-PyPTO limitation — operand-stationary chained producers + L0 packing.** A chained-matmul (Mat-scratch) producer shares L0 with its consumer (sequential; the intermediate stays in L1, never DDR — the `L0C→L1→L0A` trip). An A/B-stationary producer pins one monolithic full-L0 operand buffer while a pipelined consumer needs multiple smaller buffers. The legacy PYPTO planner's `AllocateMemoryAddr` bump-stacks reuse classes and never subdivides a freed region (for example, reusing a 64 KB producer buffer for one 32 KB consumer slot wastes 32 KB, and the other slot spills → L0 overflow), so the pass forces Mat-scratch producers to **output-stationary only under that planner**. `DSA_RP` and `PTOAS` retain the chooser's operand-stationary schedule. PTOAS additionally retains its previous dbC enumeration to avoid the A2/A3 Left-memory packing regression exposed by forcing this chain to single-C. Adding equivalent lifetime-aware subdivision to the legacy allocator is tracked by [issue #1908](https://github.com/hw-native-sys/pypto/issues/1908).

   **Shape-preserving fallback.** For a fresh `tile.matmul` or `tile.matmul_bias`, if neither M/N placement can accept the result's consumers, retry the chooser with `m == M`, `n == N`, output stationarity, and one accumulator. This K-only fallback preserves the result and its consumers while splitting oversized operands under every planner. The same retry applies when a selected N grid needs a Mat bias window that cannot be reconstructed: it reuses the original full bias snapshot and applies bias only on the first K block. Both the full output and the full Bias vector must fit their physical memories; otherwise the original rejection is preserved. The chooser still enforces physical L0A/L0B/L0C capacity; an output that itself exceeds L0C remains deferred. For example, the FP32 batch-transposed `(B, M, K, N) = (4, 64, 128, 512)` case keeps its batch assembly and reduces K in legal panels instead of allocating a 256 KiB Right tile in 64 KiB L0B. Successful M/N schedules retain their existing planner and buffering policy. Caller-owned `tile.matmul_acc` reductions retain their existing scheduling: this fallback does not replan their K loops, because call-local capacity checks do not account for enclosing pipeline replication.

7. **Rewrite the enclosing `SeqStmts`** — substitute uses of the original matmul's `Var` (K-only) or the consumer store's result (M/N) with the new `return_var`. Substitution is scoped to the `SeqStmts` that contains the rewrite, so it does not leak into sibling regions.

8. **Preserve existing L0 pipelines** — automatic accumulator-buffer recognition is disabled before analysis. An explicit `pipeline_double_buffer_c` attribute remains unchanged.

Direct-store M/N grids execute at the consumer store, so their operand snapshots must survive until that point. Before selection, a function-wide index follows storage aliases and records writes by allocation and slot. It also follows plain result aliases to their consumer store, so renaming the result cannot hide an intervening input overwrite. Different constant slots are disjoint; unresolved aliases, changing carries, and unknown physical effects (including cross-core ring recycling) are conservative. Ordinary and atomic GM stores do not overwrite the input tiles' on-chip storage. If delaying a read would cross a possible overwrite, the chooser is restricted to a full-output K-only plan. If no such plan fits, compilation reports an actionable error: store the result before reusing its input storage, or use separate input slots. The pass does not move GM stores earlier, because distinct tensor parameters may alias.

A matmul result with an explicit MemRef likewise requires a full-output plan. K tiling attaches that binding to the first allocation owner (the accumulator placeholder or fresh/head-peeled matmul), preserving generated layout and valid-shape metadata; accumulation and tail blocks inherit the same storage. M/N tiling must not silently replace the declared whole-result storage with unrelated sub-tiles. Existing PTOAS restrictions remain explicit errors, including single-slot declarations and multi-slot values carried through unsupported loop phis; use PYPTO or DSA_RP for those compositions.

The pass is a `ProgramPass` and walks each function with an `IRMutator`; functions are returned unchanged when no rewrite fires (no `MutableCopy` cost for matmul-free programs).

## Explicit accumulator phases

`tile.matmul` and `tile.matmul_acc` retain their `acc_phase` through automatic
tiling. Omitted or `Unspecified` phases preserve the existing schedule. With
`Partial`, every generated K block remains `Partial`. With `Final`, every
intermediate block is `Partial` and only the last physical K block is `Final`.

For a non-divisor K, the existing peeled tail is the final block. For a
divisible K, the pass peels the last full block from the pipeline instead of
marking every loop iteration `Final`. A remaining single full block is emitted
straight-line; two or more intermediate blocks retain their pipeline. The
original `init_cond` applies only to the first block, so the peeled last block
always accumulates. The final result is therefore defined outside the K loop
and can be consumed by its final store in the same straight-line region.

M/N direct-store tiling gives every output sub-tile its own final producer and
preserves `st_phase=Final` on the corresponding store, including boundary
sub-tiles. Final results require this explicit drain and cannot be replaced by
a Mat-scratch assembly without a matching store. These transformations retain
the existing synchronization; phase attributes alone establish no performance
claim.

## NZ GM destinations

An FP32 NZ output uses the blocked, four-argument `tile.store` produced by
[`BlockNzTensorViews`](17-block_nz_tensor_views.md#accumulator-stores). For a
supported Mat-resident matmul whose result has exactly one such store
consumer, the output grid keeps the complete M axis and tiles **N only**.
This is a legality constraint on candidate selection: choosing an ordinary
M/N optimum and then refusing its partial-row stores would miss legal
full-M alternatives. Existing K tiling and enabled operand-stationary
schedules remain available within that constraint. An infeasible
output-stationary baseline does not prevent searching a legal enabled
operand-stationary regime with a larger held-operand budget.

For a column chunk at `ni`, the store retains its parent tensor and batch
offset, adds `ni / 8` to its blocked column offset, and uses the explicit
partition `[1, n / 8, M / 16, 16, 8]`. Each emitted Acc tile covers all parent
rows at row offset 0. This avoids the A2/A3 NZ store's unsupported partial-row
destination stride; a layout annotation alone cannot repair that stride.

The initial logical output may exceed L0C or the store instruction's column
field. Only the smaller emitted Acc tiles become allocations, and each must
fit the backend's L0C capacity and have at most 4095 columns. N and every tail
remain multiples of 16, so the effective aligned maximum is 4080 columns.
The GM destination's total size is not bounded by L0C. If an M extent admits
no legal N/K tile, analysis reports a dedicated compile-time diagnostic.
Producer/use patterns outside the supported rewrite remain subject to
allocation checks and the final NZ-store guard. Explicit column tiling is
also supported; M splitting remains unavailable for NZ writes.

Snapshot checks apply only to supported Mat-backed direct-store folds. Unknown storage provenance retains its known memory space: an Acc write cannot overwrite a Mat input, while opaque effects remain conservative. Already fitting off-grid whole matmuls keep their declared result storage without being forced onto the tiling grid. Functions already lowered to Buffer IR are left untouched. The emitter checks the actual direct-store route too: a bias barrier can forbid N-window reconstruction while permitting a full-N M-only fold, whose input snapshot must still be preserved.

## Shared view semantics and Call rebuilding

These existing helpers describe different parts of a window; keep their
responsibilities separate:

| Helper | Contract |
| ------ | -------- |
| `tile_view_semantics::GetEffectiveTileView` | Resolves an on-chip tile's implicit layout and expands empty validity to its physical shape |
| `tile_view_semantics::GetAccumulatorTileGeometry` | Reads supported Acc geometry from the **physical** source shape; narrowing `valid_shape` does not change that source's pitch |
| `InferWindowReadValidShape` | Derives a read window's validity from the source, offsets, window, and explicit request; does not choose storage or copy timing |
| `GetValidShape` / `InferWriteValidShapeUnion` | Reads effective validity and derives the destination's valid-region union without changing its physical shape or strides |
| `tensor_view_semantics::BlockNzShape` / `BlockNzOffsets` | Maps GM `TensorLayout::NZ` coordinates into the rank-5 descriptor; this is distinct from an Acc `TileView` |

Read GM layout from `TensorType::tensor_view_` (absent means ND), and on-chip
configuration from the effective `TileView`. Keep physical shape, validity,
offsets/strides, and optional destination partition separate: a smaller valid
window never changes the parent allocation's physical pitch.

Identify operand roles by the operator contract. The fourth argument of
`tile.store(tile, offsets, tensor, partition)` describes the destination
partition; the fourth argument of `tile.slice(tile, shape, offsets, valid_shape)`
describes validity. Argument count alone identifies neither layout nor pitch.

`transform_utils::RebuildRegisteredCall(original, new_args, remap_expr)`
in `pypto/ir/transforms/utils/transform_utils.h` shares registry type
deduction and Expr-metadata preservation. The caller
supplies its SSA substitution callback and decides which replacements are
terminal, so a generated loop carry is not traversed back through its own
initializer. The helper does not infer replacements from argument positions,
select aliases, carry MemRefs, or insert or move copies. Direct GM placement
and canonical split-K retiling retain those decisions at their existing sites.

For a later adoption in [PR #3155](https://github.com/hw-native-sys/pypto/pull/3155),
`CanonicalizeTileSlice` can use the same helper in `TryRewriteMatmul`,
`TryRewriteColExpand`, and `TryMaterializeUnalignedVecCall`, after deciding
which operands to materialize. For example:

```cpp
// The caller owns this explicit map, including terminal {new_var, new_var} entries.
auto rebuilt = transform_utils::RebuildRegisteredCall(
    call, new_args, [&](const ExprPtr& expr) {
      return transform_utils::Substitute(expr, terminal_replacements);
    });
```

This reuse leaves slice recognition, validity refinement, MemRef/alias
propagation, and definition-site versus consumer-site copy timing in that pass.

## Cost model & design space (`ChooseL0Tile`)

Search minima are lower bounds, rounded up to the corresponding alignment; they do not offset the tile grid. With padding enabled, the upper bound includes the first aligned tile meeting both the problem extent and the minimum. An auxiliary `max_n` still caps N. Search alignment and physical boxing do not change the cube's 16×16 M/N MAD fractals: increasing either search stride must not discount the compute work of an unchanged tile.

Result-use classification counts all reads once per function after canonical split-K rewriting, including captures in nested regions and value references in call attributes and keyword arguments. Keyword references count as reads, never as positional matrix operands. Each region then indexes only its direct stores and casts against that immutable census. This avoids rescanning every descendant at every enclosing `SeqStmts`; read indexing is linear in IR size, independent of nesting depth. Metadata remains a use unless the rewrite remaps its owning region: direct-store metadata follows the replacement source, and seed references inside a cloned canonical loop follow the new initializer. When following a plain-alias chain to a store, only that store's metadata references to its actual input alias are discounted; references to earlier aliases or from retained consumers still require the whole value. Ownership ranges are indexed by stable SSA definition Vars and queried with binary search, so eligibility analysis stays within O(N log N) without rescanning nested bodies.

K-schedule emission preserves the rebuilt MAD attributes, including seed references remapped to each canonical output tile. K-only result substitution also remaps expression-valued keyword references in retained consumers.

`ChooseL0Tile` picks the L0 GEMM tile by an **exhaustive roofline search**, not a closed form. For every legal aligned `(m, n, k)` — each a multiple of `GetL0FractalAlignment()`, with `AlignUp(m, l0c_align_m) × n` used for the L0C budget — it estimates wall-clock in core cycles and returns the minimum:

- `wall ≈ max(C_load, C_mad) + C_drain` when FIXPIPE writeback from L0C is exposed (single L0C), or
- `wall ≈ max(C_load, C_mad, C_drain) + min(compute, C_drain) / T` when the drain is hidden behind compute (double-buffered L0C, `T` output tiles). The `+ min(…)/T` term is the pipeline **fill/drain bubble** — the first tile's compute (or the last tile's drain) has no partner to overlap, so the ideal all-hidden `T·max` roofline undercounts by one tile's non-dominant pipe (50% of the smaller pipe for two output tiles and ≈25% at a 2×2 grid). This keeps dbC=2 from being over-picked on small grids.

`C_load` is the L1→L0A/L0B operand traffic under the chosen loop order, scaled by the per-buffer bandwidths from `GetL0CostModel()` (on-device MTE1 sweep: `bw_l0a≈130`, `bw_l0b≈85` B/cyc, ~1.52:1); `C_mad` is the cube MAD cost (per-`TMATMUL` issue overhead × K-fractal count). `C_drain` is the FIXPIPE L0C writeback, charged **per output tile** as a **per-M-row** cost: `⌈M/m⌉·⌈N/n⌉ · (drain_fixed + m·(max(drain_row, bytes_c·n/bw_drain) + drain_penalty·(odd(⌈n/N0⌉)−1)))`. A direct fit of an on-device FIXPIPE sweep: FIXPIPE addresses one M-row of the `N1 M1 M0 N0` FRACTAL_NZ accumulator at a time (so cost ∝ `m`), each row a grouped `nburst`/`loop` over the `N1 = ⌈n/N0⌉` N-fractals (`N0 = 32/bytes_c = 8` for the fp32 L0C). The per-row cost is `max(floor, throughput)` — a fixed burst-issue **floor** `drain_row` (row addressing/setup, N-independent) that dominates narrow N, or the fractal **throughput** `bytes_c·n/bw_drain` that dominates wide N (crossover ~n=131) — plus the **misalignment** residual: a non-power-of-two fractal count serializes the odd part `odd(N1)−1` into extra passes at `drain_penalty` per M-row (the predicate is a **non-power-of-two `N1`**, not literally `N%32`: `n=80 → odd(10)=5` is penalized, and so is `n=96 → odd(12)=3` even though `96%32=0`; aligned power-of-two `N1` such as `n=128 → 16` pays nothing). Because the drain count is `⌈M/m⌉·⌈N/n⌉`, **splitting the output (M/N) adds drains but splitting K does not** (partial sums accumulate in one L0C, drained once per `(m,n)` block). The per-M-row form makes the chooser prefer **wide-N / small-M** tiles (fewer FIXPIPE rows per drain) and correctly prices a misaligned-N tile so it is not over-selected — e.g. `320×320` lands an aligned `(160,128,64)` instead of the drain-bound `160×80`. Device-validated (drain 0.93–1.09×, loads R²=0.993). The search is exhaustive over **all** legal `k` per `(m, n)` (not the largest legal k — `⌈K/k⌉·⌈k/kt⌉` is non-monotone in `k` when `kt ≠ align_k`). Wall ties break lexicographically on `(padded_compute, ⌈K/k⌉, C_load, …)`; the `C_load` key picks the lower-hidden-load aspect among MAD-bound `(m,n)`↔`(n,m)` ties (L0B's slower bandwidth favours fewer m-blocks).

For a direct FP32 accumulator store to NZ global memory, AutoTile takes the write bandwidth from the target’s NZ store estimate (initially 122 B/cycle on A2/A3). Other destinations use the target’s general drain rate (118 B/cycle on A2/A3). Only the byte-throughput term changes. The row floor, issue overhead, and overlap with the next tile still follow the formula above. The operand traffic in this score starts at Mat (L1). A GM layout change that produces the same Mat tiles before the L0 loop adds the same input cost to every candidate schedule.

For A2/A3 matmuls with matching BF16, FP16, or FP32 inputs and a full static FP32 output stored directly to ND or NZ GM, a single-buffered schedule sums this cost over the actual store windows. Each boundary window pays one issue overhead, with its valid row count and column width determining its row and fractal costs. The double-buffered overlap estimate continues to use uniform tile sizes.

The search ranges over the **design space** `P = (m, n, k, stationarity, dbC)`:

- **stationarity** `{output, A, B}` — which operand is pinned across the L0 grid. This *derives* the per-operand double-buffer depths (`dbA`/`dbB`): the moving operand(s) double-buffer (depth 2), the stationary one single-buffers (depth 1). They are not searched independently.
- **dbC** `{1, 2}` — whether the L0C accumulator is double-buffered to overlap the FIXPIPE drain with the next tile's compute.

A **realizable mask** (the `allow_a_stationary` /
`allow_b_stationary` / `allow_double_buffer_c` config gates) restricts which
design points are *enumerated and emitted* to those whose lowering exists. A
gated-off axis is not scored. The pass opens the **A/B-stationary** gates: the
held operand is pinned **single-buffered** across the moving grid (`k == K`) by
a `ForKind::Sequential` outer loop in `BuildFullKPipelined`; a pipelined outer
loop would require twice its full-L0 budget.

**Planner-specific automatic dbC policy.** `AutoTileMatmulL0` sets
`allow_double_buffer_c=false` before invoking `ChooseL0Tile` for PYPTO and
DSA_RP, regardless of the stored legacy flag. These planners search the genuine
single-C design space, rather than selecting at half capacity and stripping
the buffering afterward. PTOAS retains `allow_double_buffer_c=true`: forcing
its existing chained-matmul workloads to single-C exposes a native Left-memory
packing limitation. Preserving its previous enumeration avoids that compile
regression; it does not repair the allocator or establish a dbC speedup.
Automatic recognition of existing L0 pipelines remains disabled for all planners.

The original BF16 `(256x256 @ 256x256) @ 256x64` chain still exposes a
**pre-existing PTOAS A5 limitation** with this preserved policy: a 64 KiB Left
producer buffer precedes two co-live 32 KiB consumer buffers, but native
whole-buffer reuse requests 96 KiB instead of subdividing the dead producer's
storage. The same emitted program fails on the pre-policy base. Native Tile/Buffer
tests track that exact overflow as a strict expected failure; the system test
excludes only PTOAS on A5/A5 simulation. A2/A3 PTOAS coverage is restored.
This policy does not repair PTOAS allocation or change the numerical workload.

The chooser API retains its dbC design points for explicit cost-model queries;
its formulas and hardware constants are unchanged. Explicit buffering IR still
uses the existing lowering paths. Separate physical slots alone do not prove
that FIXPIPE draining overlaps compute or that the resulting tile geometry is
profitable. This policy makes no new claim about explicit-buffer performance.

> **This is a model-driven tile change, not a behavior-neutral refactor.** The roofline objective replaced an earlier traffic-minimizing closed-form chooser, so the selected `(m, n, k)` differs from before for MAD-bound shapes. The pre/post tiles for representative shapes are pinned in `test_l0_tile_chooser.py::TestL0TilingRooflineMigration`.

The full rationale (the perf-sim derivation of the bandwidth / MAD numbers, the stationarity and double-buffer findings) lives in the chooser header `l0_tile_chooser.h` and the perf-sim study `DESIGN_SPACE.md`. `ChooseL0Tile`'s optimum is verified against a brute-force re-enumeration of the same cost model in `tests/ut/ir/transforms/test_l0_tile_chooser.py` — an independent check of the *solver* (that it finds the model's global minimum), not of the model against hardware.

### Static valid-output bounds

For a supported local direct-store (including singleton-batch ND windows) or
Mat-scratch consumer, the chooser and
both output-grid emitters use the same aligned static valid M/N rectangle.
Complete padding-only boxes are storage, not output work: a 416-column source
with valid N=17 needs only the aligned prefix, not tiles with valid N=0.
A partially valid final box remains present with its original valid extent.
Input boxes and Mat-scratch allocation sizes retain their physical shapes;
the assembled scratch restores the producer's valid rectangle before reuse.

This does not resize an arbitrary caller-owned accumulator, a returned tile,
or an unsupported consumer. A Bias-resident operand still requires full N;
a Mat bias without a reconstructible load snapshot retains its original grid.
Symbolic valid extents retain the existing physical-bound policy; no runtime
extent is guessed, and no new dynamic-empty-tile lowering is introduced.
Store eligibility is checked against the original physical matrix shape before
bounding the work grid. Unsupported windows retain the full-shape K-only fallback;
its result is never narrowed to the valid prefix. The chooser's cost coefficients,
K search, and dbC policy are unchanged.

## Examples

### Plain `tile.matmul`

**Before** (Mat-resident `tile.matmul` with `M = N = 128`, `K = 256`):

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, ...):
        ...
        c: pl.Tile[[128, 128], pl.FP32] = pl.tile.matmul(a_mat, b_mat)
        ...
```

**After** (chooser picks `m = 128, n = 128, k = 64`):

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, ...):
        ...
        c_l0_init = pl.tile.create([128, 128], pl.FP32, target_memory=Acc)
        for ko, (c_iter,) in pl.pipeline(0, 256, 64, init_values=(c_l0_init,), stage=2):
            sa = pl.tile.extract(a_mat, 0, ko, [128, 64], target_memory=Left)
            sb = pl.tile.extract(b_mat, ko, 0, [64, 128], target_memory=Right)
            c_acc = pl.tile.matmul_acc(c_iter, sa, sb, ko == 0)
            c = pl.yield_(c_acc)
        # c (the yield-LHS) holds the accumulated Acc-typed result.
        ...
```

### Row-narrowed left operand: the seed declares `compact`

When the left operand's valid rows are not provably its physical rows, the
accumulator seed is emitted as a *narrowed, compact* placeholder:

```python
c_l0_init_storage = pl.tile.create([64, 128], pl.INT32, target_memory=Acc, compact=True)
c_l0_init = pl.tile.set_validshape(c_l0_init_storage, 16, 128)
```

`mad` takes M from the L0A operand's **valid** rows and lays the product out in
L0C with an N-fractal stride of `ceil(M/16)*16` (pto-isa `TMatmul.hpp`), and
only a compact tile makes a reader recompute that pitch instead of using the
physical row count. `tile.matmul` gets the mode from
`StampCompactForNarrowedAccRows`, but `tile.matmul_acc` **inherits** its
accumulator operand's mode — so a non-compact seed drags every accumulate step,
and the `tile.store` / `tile.tpush_to_aiv` after the loop, back to the physical
pitch and scrambles every N-fractal above the first (issues #2470, #2510).

The mode is *declared* on the `tile.create` rather than stamped onto the type
afterwards because a declaration is what survives: `InferTileMemorySpace`
re-deduces every call whose arguments changed, discarding pass-applied type
refinements, while a kwarg is re-read by the deducer each time.
`AccCompactValid` verifies the resulting contract.

### `tile.matmul_acc`

The caller's accumulator threads through the iter-arg directly; no `init_cond` predicate is emitted, because that accumulator is already live on the first iteration and must never be overwritten:

```python
for ko, (c_iter,) in pl.pipeline(0, K, k, init_values=(acc_init,), stage=2):
    sa = pl.tile.extract(a_mat, 0, ko, [m, k], target_memory=Left)
    sb = pl.tile.extract(b_mat, ko, 0, [k, n], target_memory=Right)
    c_new = pl.tile.matmul_acc(c_iter, sa, sb)
    c = pl.yield_(c_new)
# c (the yield-LHS) holds the accumulated Acc-typed result.
```

### `tile.matmul_acc` with a caller-supplied `init_cond`

`pl.tile.matmul_acc(acc_init, a_mat, b_mat, init_cond=user_cond)` is the split-K idiom: `user_cond` marks the first K step of the user's own reduction. The pass composes it with the `ko == 0` its K-loop introduces, so the accumulator is overwritten only on the first L0 block of that step:

```python
for ko, (c_iter,) in pl.pipeline(0, k_full, k, init_values=(acc_init,), stage=2):
    sa = pl.tile.extract(a_mat, 0, ko, [m, k], target_memory=Left)
    sb = pl.tile.extract(b_mat, ko, 0, [k, n], target_memory=Right)
    c_new = pl.tile.matmul_acc(c_iter, sa, sb, user_cond and ko == 0)
    c_kmain = pl.yield_(c_new)
# Peeled partial tail (k does not divide K): unpredicated 3-operand form —
# it runs at K offset k_full > 0, so it is never the first block.
sat = pl.tile.extract(a_mat, 0, k_full, [m, k_eff], target_memory=Left)
sbt = pl.tile.extract(b_mat, k_full, 0, [k_eff, n], target_memory=Right)
c = pl.tile.matmul_acc(c_kmain, sat, sbt)
```

A literal `True` predicate is composed the same way rather than folded back to `tile.matmul`: folding it would mint a second L0C buffer, and the backend emitter already selects the right instruction for a compile-time predicate — see [`init_cond` in the operator reference](../ir/05-operators.md), which also covers what the emitter does with the `ko == 0` this pass generates once `LowerPipelineLoops` folds it per replica.

### M/N tiling (output exceeds L0c)

**Before** (`M = N = 512`, `K = 512`, FP32; the `[512, 512]` FP32 output is 1 MB > L0c, so the chooser picks `m = n = 256, k = 32`):

```python
c: pl.Tile[[512, 512], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(lhs_mat, rhs_mat)
out = pl.store(c, [0, 0], out)
```

**After** (2×2 grid of `[256, 256]` Acc sub-tiles, each a pipelined K-loop, each stored straight to the output — one sub-tile shown; the store chains `out → out_t0 → out_t1 → out_t2 → out_t3`):

```python
# Sub-tile (mi=256, ni=0): rows [256:512], cols [0:256].
c_t1_init = pl.tile.create([256, 256], dtype=pl.FP32, target_memory=Acc)
for ko, (c_iter,) in pl.pipeline(0, 512, 32, init_values=(c_t1_init,), stage=2):
    sa = pl.tile.extract(lhs_mat, 256, ko, [256, 32], target_memory=Left)
    sb = pl.tile.extract(rhs_mat, ko, 0, [32, 256], target_memory=Right)
    c_t1_acc = pl.tile.matmul_acc(c_iter, sa, sb, ko == 0)
    c_t1 = pl.yield_(c_t1_acc)
out_t1 = pl.store(c_t1, [256, 0], out_t0)  # store sub-tile to out[256:512, 0:256]
```

On A2/A3, transposing an INT8 Mat tile into Right requires each N window to start on a 32-column boundary. The chooser enforces this on the step between windows. A whole 16-column tile at offset zero and a 16-column tail at offset 32 are both legal.

Boundary sub-tiles (when `m`/`n` do not divide `M`/`N`) have logical extents `[min(m, M-mi), min(n, N-ni)]` — e.g. a 96×528 FP32 output with K=16 on Ascend910 (PYPTO planner) splits into two `96×256` stores and a `96×16` tail. For the canonical split-K rewrite, each operand's physical Mat shape is rounded up to the effective boxed-layout granularity while `valid_shape` retains the logical extent. This granularity is part of chooser capacity legality, including when a full logical tile such as INT8 N=80 boxes to physical N=96. `tile.matmul` / `tile.matmul_acc` propagate the same physical/valid distinction to the loop-carried Acc, and `tile.store` transfers only the valid rectangle at the original logical offset. For example, an INT8 Right tile with a 16-column N tail is represented physically as `[K, 32]` with `valid_shape=[K, 16]`, producing an Acc with physical N=32 and valid N=16.

For a canonical split-K chain, the same grid encloses the **source** reduction rather than slicing its final Acc. In issue #2232, the logical INT32 `[16, 1152]` result occupies `32 × 1152 × 4 = 144 KiB` physically on Ascend910, so it is split along N. Each generated N tile runs all eight source K blocks and stores its result before the next N tile starts.

For PyPTO and DSA-RP placement, the canonical chooser decision is also the emission contract: each full output
tile and boxed M/N boundary emits the selected inner `k`, with a final
`source_K % k` block when needed. The retiler calls the ordinary K-block
builder directly, including for `k == source_K`; it does not recursively
choose another schedule on each narrowed matmul. The same rule applies when
only K needs tiling and the output already fits L0C.

PTOAS-managed placement retains the established M/N pre-rewrite followed by
ordinary call-level K tiling. This explicit compatibility route avoids a native
PTOAS v0.67 Left-memory overflow for a legal nested boundary/tail schedule
(`M=272, N=384, source_K=176`, three source iterations, stage two). The direct
single-decision contract is not claimed for that planner, and its allocator is
unchanged.

The direct canonical route supplies three independent schedule facts. `reduction_iterations`
counts source blocks before the one output drain; it scales load, MAD, traffic,
and padded work, not the width used for operand legality. A value of zero means
unknown and uses one source block as a cost lower bound without claiming dbC
profitability. `reduction_pipeline_stages` instead describes physical operand
replication: split-K inner stages multiply the enclosing source depth, while
full-K blocks use the larger ordinary/source depth. A separately emitted K peel
also reserves source-depth operand slots beside an inner pipeline. Finally,
`independent_output_tiles` requires both operands to reload for each output
reduction even when `k == source_K`; it excludes held-panel and dbC schedules
that this emitter does not implement. Ordinary matmuls retain the default
one-reduction, one-source-stage schedule. Hardware cost constants are unchanged.
Declared accumulator or Mat-operand MemRefs and explicitly buffered loops remain
manual storage decisions, including bindings on branch results, merged values,
and loop carries; this canonical fold does not rebuild their allocations or slot
selections. Ordinary K tiling can still retain and consume those loads.

### Fits-L0c chained matmul (cast-fold)

**Before** (`[128, 128]` intermediate fits L0c; `K = 64` fits L0, so the producer is a single matmul):

```python
c  = pl.tile.matmul(a_mat, b_mat)          # [128, 128] Acc f32 — fits L0c
cb = pl.tile.cast(c, pl.BF16)              # would lower to a Vector pto.tcvt
d  = pl.tile.matmul(cb, e_mat)             # consumes the bf16 intermediate on-chip
out = pl.tile.store(d, [0, 0], out)
```

**After** (the cast is folded into one full-window Acc→Mat assemble; `cb`'s consumer reads the Mat scratch):

```python
c       = pl.tile.matmul(a_mat, b_mat)                       # unchanged (fits L0c)
c_mat   = pl.tile.create([128, 128], dtype=pl.BF16, target_memory=Mat)  # the L1/Mat scratch
c_mat_t0 = pl.tile.assemble(c_mat, c, [0, 0])                # Acc f32 → Mat bf16 (cube pto.tinsert)
d       = pl.tile.matmul(c_mat_t0, e_mat)                    # reads the scratch on-chip
out     = pl.tile.store(d, [0, 0], out)
```

The `tile.cast` is dropped. When the producer needs a K-loop (`k < K`), the K-loop is emitted as usual and its Acc result feeds the *same* single `tile.assemble` — the fold is independent of K tiling.

Both the full-window cast fold and the M/N scratch path restore the producer's
`valid_shape` after assembling into the scratch. The allocation retains its full
physical box, while chained consumers see only the original valid rows and
columns, including symbolic extents. Fully valid results need no extra view.

## Fractal boundary: why the tail needs no special case

The chooser returns a 16-aligned `(m, n, k)` and this pass peels whatever the
grid does not cover, so a boundary tile carries `M mod m` physical rows. Those
rows must still form whole NZ fractal boxes — ptoas rejects anything else with
`'pto.alloc_tile' op expects result boxed tile rows to be a multiple of
innerRows (16)`.

The invariant that makes the peel legal is established upstream, not here:
[`ConvertTensorToTileOps`](13-convert_tensor_to_tile_ops.md) allocates every 2-D
cube tile the M axis runs through — the left operand, and for `tensor.matmul_acc` the
accumulator with it — with *the axis carrying M* rounded up to the box and the
true extent in `valid_shape`. That axis is the rows for a natural operand, and
the columns for an `a_trans` one, whose natural load is boxed before
`tile.transpose_view` swaps M onto the product's row axis; `tensor.matmul_acc`
gives its accumulator the same M alignment either way. The `M` this pass sees is therefore already a multiple of 16, and
`M % m` with both `M` and `m` multiples of 16 is a multiple of 16 as well. Every
emitted tile — interior and tail alike — is a whole number of boxes by
construction, for the accumulating spelling as much as the plain one.

Padding the tensor at conversion is what makes this work; padding it *only* at
the operand would not be enough on its own, because this pass would still
compute the tail from the unpadded logical `M`.

## Backend constraints

L0/Mat capacities and fractal alignment come from the active `BackendHandler`. The pass reads from `PassContext::Current()->GetBackendHandler()` when a context is active, and falls back to `pypto::backend::GetBackend()->GetHandler()` for direct callers (e.g. tests that don't wrap in a `PassContext`).

| Handler call | Used as |
| ------------ | ------- |
| `GetCapacityBytes(MemorySpace::Left)` | L0a (Left) capacity for chooser |
| `GetCapacityBytes(MemorySpace::Right)` | L0b (Right) capacity for chooser |
| `GetCapacityBytes(MemorySpace::Acc)` | L0c (Acc) capacity for chooser |
| `GetCapacityBytes(MemorySpace::Bias)` | Bias-table capacity; caps `tile.matmul_bias` candidate N |
| `SupportsMatToBiasMove(src, dst)` | PTO-ISA dtype legality for materialising a Mat-resident bias |
| `GetCapacityBytes(MemorySpace::Mat)` | Mat (L1) capacity for Mat-scratch gate |
| `GetL0FractalAlignment()` | M/N/K alignment grid for the chooser |
| `GetL0cMAlignment(dtype)` | Physical M-row alignment for L0C capacity; 32 for INT32 on Ascend910 |
| `GetMinL0TileDim()` | Minimum per-axis tile dim |

Adding a new backend therefore only needs to provide these handler hooks — the pass itself is backend-neutral.

## Implementation

**Header**: `include/pypto/ir/transforms/passes.h`

**Properties**: `include/pypto/ir/transforms/pass_properties.h` (`kAutoTileMatmulL0Properties`)

**Implementation**:

- `src/ir/transforms/auto_tile_matmul_l0_pass.cpp` — pass entry, canonical split-K rewrite, K-loop and M/N-grid emission.
- `src/ir/transforms/auto_tile_matmul_l0/analysis.cpp` — matmul eligibility, explicit L0 capacity diagnostics, and L0 schedule selection.
- `src/ir/transforms/auto_tile_matmul_l0/storage_contracts.cpp` — storage lineage and indexed writes for deferred-input snapshot checks.
- `src/ir/transforms/auto_tile_matmul_l0/pipeline_plan.cpp` — existing-pipeline accumulator buffering analysis and capacity planning.
- `src/ir/transforms/auto_tile_matmul_l0/common.cpp` — shared shape checks and sibling-use counting.
- `src/ir/transforms/auto_tile_matmul_l0/internal.h` — private tiling plans and cross-module declarations.

**Chooser utility**: `src/ir/transforms/utils/l0_tile_chooser.cpp` — roofline cost-model L0 tile picker (exhaustive over the legal aligned grid; see [Cost model & design space](#cost-model--design-space-choosel0tile)), shared with future tilers.

**Python binding**: `python/bindings/modules/passes.cpp`

**Tests**: `tests/ut/ir/transforms/test_auto_tile_matmul_l0.py`, `tests/ut/ir/transforms/test_l0_tile_chooser.py`

## Pass Properties

| Property | Value |
| -------- | ----- |
| Required | SSAForm, SplitIncoreOrch, IncoreTileOps, TileOps2D, NormalizedStmtStructure |
| Produced | SSAForm, SplitIncoreOrch, IncoreTileOps, TileOps2D, NormalizedStmtStructure |
| Invalidated | — |

## Scope

| Op | Action |
| -- | ------ |
| `tile.matmul` over static-2D operands (Mat left, or Vec left for PV) + Mat right, output fits L0c | Rewritten to 2-stage pipelined K-loop (predicated `tile.matmul_acc` body — one Acc buffer, no phi); a Vec left operand is staged to Mat first |
| `tile.matmul` (plain, Mat left, Mat right) whose output exceeds L0c, consumed by one 2D or singleton-batch ND `tile.store` | M/N-tiled: `ceil(M/m) × ceil(N/n)` grid of sub-tile K-loops, each stored straight to the output (direct-store) |
| `tile.matmul` (plain) whose output exceeds L0c, consumed *entirely* as a matmul operand (chained matmul), and whose `[M, N]` scratch fits Mat/L1 | M/N-tiled into an L1/**Mat** scratch (per-sub-tile Acc→Mat `tile.assemble`), kept on-chip for the consumer (Mat-scratch) |
| `tile.matmul` whose output *fits* L0c, downcast via `tile.cast(c, bf16/f16)` whose result is consumed *entirely* as a matmul operand (chained) | Cast-fold: one full-window Acc→Mat `tile.assemble` (cube `pto.tinsert`); the cast is dropped — no Vector `pto.tcvt` round-trip |
| `tile.matmul_acc` over static-2D operands (Mat left, or Vec left for PV) + Mat right, output fits L0c | Rewritten to 2-stage pipelined K-loop (uniform `matmul_acc` body) |
| The same call written with a caller-supplied `init_cond` (4 operands) | Also K-tiled: the loop body carries `init_cond and ko == 0`, a lone straight-line full block carries `init_cond` verbatim, and the peeled tail stays 3-operand |
| Canonical split-K `create([M,N])` → pipeline (either `matmul` first + loop-carried `matmul_acc` later, or one predicated `matmul_acc(acc, lhs, rhs, <loop var> == 0)`) → one 2D store, physical output exceeds L0c | M/N-tiled outside the K loop; each `[m,n]` tile completes the full K reduction before it is stored |
| `tile.matmul[_acc]` with a Vec **right** operand | Skipped (the B operand must feed L0B from L1) |
| `tile.matmul_bias` with static Mat matrix operands and a `[1,N]` Mat/Bias source, output fits L0c but K does not | K-tiled; the first block is a head-peeled straight-line `matmul_bias` that initializes each output tile once, and the loop over the remaining blocks uses `matmul_acc` (no `IfStmt`, one L0C buffer) |
| `tile.matmul_bias` with static Mat matrix operands and a single-use, full rectangular `[1,N]` Mat bias load separated from the call only by sibling loads, output exceeds L0c, with one direct store or only later matmul-operand uses | M/N-tiled after replacing the full load with per-N tensor→Mat window loads; placed through the same direct-GM or Mat-scratch strategies as fresh `tile.matmul` |
| `tile.matmul_bias` with a Vec left operand, or an already-Bias-resident source requiring N tiling | Skipped; the new biased path requires native Mat operands and cannot emit Bias-to-Bias sub-window extracts |
| Already L0-sized matmul (`(m, n, k) == (M, N, K)`) | Untouched |
| Output exceeds L0c but no M/N placement applies — non-canonical standalone `matmul_acc`, Vec left, a non-matmul-operand consumer, or a chained-matmul scratch whose `[M, N]` exceeds Mat/L1 | Skipped with `PerfHint` (`PH-AT-006`) |
| `K` not a multiple of the cube fractal (16) | Skipped with `PerfHint` (`PH-AT-007`) — no fractal-aligned K-tiling |
| Sub-byte dtypes | Skipped with `PerfHint` |
| Non-InCore functions (Orchestration, Opaque) | Untouched |

## Diagnostics

The pass emits `PerfHint` diagnostics rather than failing when it declines to rewrite — the original matmul is left intact and runs through the rest of the pipeline unchanged. PerfHint codes:

| Code | Meaning |
| ---- | ------- |
| `PH-AT-003` | Sub-byte dtype on operand or accumulator |
| `PH-AT-005` | `ChooseL0Tile` rejected the configuration |
| `PH-AT-006` | Output exceeds L0c but no supported M/N placement applies — for `tile.matmul_acc`, this specifically means a caller-owned accumulator outside the canonical create/split-K-pipeline/store chain, or a 4-operand call inside an otherwise canonical chain whose `init_cond` is not a split-K seed test on the loop's induction variable. It also covers a Vec left operand, an already-Bias-resident `tile.matmul_bias` source that would need N sub-windowing, a result consumed on-chip that is not entirely a matmul operand, or a chained-matmul scratch that exceeds Mat/L1 capacity. Under PyPTO/DSA-RP, a canonical source trip count that is unknown or outside the model range also emits this hint, while retaining a single-C cost lower bound. The static canonical split-K case from issue #2232 does not emit this hint. |
| `PH-AT-007` | Non-16-aligned `K` — no fractal-aligned K-tiling exists (any peeled tail or whole-K block would have non-fractal cols), so the matmul is left untouched |
| `PH-AT-008` | `ChooseL0Tile` returned a fallback configuration with a perf hint message |
| `PH-AT-009` | Backend needs a bf16/f16 on-chip Mat scratch (e.g. Ascend910) but the oversized chained-matmul intermediate is f32 — cast the matmul result to bf16/f16 before the consumer matmul; left on the deferred path |
| `PH-AT-010` | A fits-L0c chained-matmul cast cannot fold onto the cube FIXPIPE (which narrows `f32 → bf16/f16` with round-half-to-even only): the source is non-f32, or the round mode is not `rint` (e.g. the default `round`, or `floor`/`ceil`/`trunc`/`odd`/`none`). Kept on the Vector `pto.tcvt` path — a cube→vector→cube round-trip that may overflow the Vec buffer at large `[M, N]`. Cast an f32 result with `mode="rint"` to keep it on the cube. |
| `PH-AT-011` | A biased matmul cannot form a legal Bias window: unsupported Mat→Bias dtype pair, non-Mat matrix operand, partial/dynamic/non-load-backed N window, insufficient Bias capacity, or layout-misaligned M/N/K. The call is unchanged. |

## See also

- [`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md) — upstream pass; produces the static-2D Mat-resident tile shapes this pass consumes
- [`InferTileMemorySpace`](22-infer_tile_memory_space.md) — downstream pass; bridges Vec/Acc accumulators that this pass deliberately leaves alone
- [`LowerPipelineLoops`](33-lower_pipeline_loops.md) — consumes the `ForKind::Pipeline` + `pipeline_stages=2` produced here

## A2/A3 device sweep

Use an Ascend 910B2 and the PYPTO memory planner. Record the checked-out revision, runtime and ISA pins, PTOAS version and loaded object hashes. Build this revision with its pinned dependencies and PTOAS 0.79. From the repository root, set up the sweep as follows:

```bash
SWEEP=tests/benchmarks/a2a3_autotile
OUT="$PWD/build/a2a3-sweep"
mkdir -p "$OUT"
python "$SWEEP/sweep.py" manifest > "$OUT/contracts.tsv"
python "$SWEEP/sweep.py" stock --contract 0 --out "$OUT/stock-0"
```

Build the stock artifacts for all chosen contracts first. Then apply the benchmark instrumentation with `git apply tests/benchmarks/a2a3_autotile/catalogue.patch` and rebuild. Run the following for each contract, substituting a selected index for INDEX:

```bash
python "$SWEEP/sweep.py" plan --contract 0 --out "$OUT/plan-0"
python "$SWEEP/select_schedules.py" "$OUT/plan-0/chooser.txt"
python "$SWEEP/sweep.py" force --contract 0 --index INDEX --out "$OUT/force-0-INDEX"
```

- Use six fitting shapes in M × N × K order: 32×32×32, 16×64×512, 256×128×256, 96×512×16, 192×400×16 and 128×128×128. Reserve 16×128×256, 64×512×64 and 96×528×16 for retrospective validation. Freeze the formula before examining them. At each shape test the dtype and layout combinations from the manifest. Three of the 95 primary contracts (INT8 IDs 59, 66 and 94) exceed accumulator capacity in the stock build. Record these as compile exclusions. The remaining 92 contracts have up to eight schedules each. Add 96×496×16 and 96×544×16 only if the aligned/tail comparison changes the preferred schedule beyond control noise or the model misses the transition.
- Compare the automatic instrumented kernel with the stock code. Match physical schedule tuples across input layouts where legal and deduplicate identical device objects within each contract. Reuse archived paired measurements only when the contract, planner, schedule tuple, loaded code and protocol match. Count a refused schedule or an emitter fallback separately.
- On an idle exclusive card, check each device-built artifact against the independent CPU reference. Create a two-column, tab-separated arm list with a label and artifact directory per line. Include `auto` and `repeat` pointing to the same directory. Run `python "$SWEEP/measure.py" arms.tsv "$OUT/0.jsonl" --device 0` with a fresh log per contract. Defaults are four counterbalanced blocks, ten warmups and ten timed dispatches. Quarantine panels with a paired median repeat/auto outside [0.94, 1.06]. Label differences overlapping parity or the control band unresolved. Confirm at most two changed choices with seed 4111 and 12 blocks.
- Limit the first booking to four card-hours total, covering the primary shapes first. Report coverage, exclusions, pending contracts, paired timings and automatic regret relative to the fastest measured legal schedule for each contract. Timing includes the initial GM-to-Mat loads. The local schedule score starts with operands in Mat.
