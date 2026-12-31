# MemoryReuse Pass

Uses dependency analysis to identify memory reuse opportunities and removes redundant alloc operations.

## Overview

This pass analyzes variable lifetimes and dependencies to enable memory sharing. Variables with non-overlapping lifetimes in the same memory space can share MemRef objects, reducing memory footprint.

After applying MemRef sharing, the pass also **removes redundant `tile.alloc` statements** for MemRefs that are no longer referenced by any TileType variable.

**Key insights**:

- Variables that don't overlap in lifetime can reuse memory
- Only variables in the same memory space can share MemRef
- Lifetime is determined by def-use analysis
- After sharing, MemRefs that become unreferenced are cleaned up along with their alloc statements

**When to use**: This is the opportunistic reuse stage for
`MemoryPlanner.PYPTO`. It runs after
[`MaterializeSemanticAliases`](45-materialize_semantic_aliases.md) and before
[`AllocateMemoryAddr`](47-allocate_memory_addr.md). `MemoryPlanner.DSA_RP`
skips it so independent buffers remain visible to the DSA-RP solver;
`MemoryPlanner.PTOAS` skips it because ptoas owns lifetime reuse.
Semantics-required loop-carry and in-place aliases are already materialized by
`MaterializeSemanticAliases` in all three modes.

The preceding pass also chooses the capacity of compiler-created selection
pools. A proven-safe [conditional reset](45-materialize_semantic_aliases.md#conditional-reset-storage)
can enter planning as one shared static slot. Otherwise the two-slot pool retains
its complete capacity; whole-allocation reuse never discards a live slot.

## Planner boundary

`MemoryReuse` selects shared MemRef identities before address assignment.
`DSA_RP` instead keeps those identities separate and jointly chooses their
addresses under capacity and reuse penalties in `AllocateMemoryAddr`. Running
both would erase alternatives before DSA-RP can evaluate them. Correctness
facts collected for this pass—lifetime interference, semantic no-alias rules,
and target hazards—remain hard constraints in the DSA-RP problem.

## API

| C++ | Python | Level |
| --- | ------ | ----- |
| `pass::MemoryReuse()` | `passes.memory_reuse()` | Function-level |

**Factory function**:

```cpp
Pass MemoryReuse();
```

**Python usage**:

```python
from pypto.pypto_core import passes

reuse_pass = passes.memory_reuse()
program_optimized = reuse_pass(program)
```

## Algorithm

1. **Lifetime Analysis**: Walk the full IR tree, including nested control flow, to compute variable lifetimes from their definitions and uses. Reads of loop-carried tiles and loop results extend the lifetime of the initializer's storage, even when that initializer is an `if` result or the result of another loop. A divergent `if` result extends the lifetimes of its branch-local producers. When both arms forward the same tile, their result extends that tile's lifetime without adding a branch-sharing exemption. A tile defined outside a loop and used inside it, including in a `while` condition, stays live through the loop's end.
2. **Interference Check**: Identify variables with overlapping lifetimes
3. **MemRef Sharing** (global first-fit-decreasing packing, `IdentifyReuseOpportunities`): Within each memory space, intervals are packed **largest-first**; every later interval joins the first existing buffer all of whose members it can share with (non-overlapping lifetime + hazard/no-alias safe — see `can_share`). A buffer's allocated size is fixed by its first (largest) member, so admitting a smaller member afterwards costs nothing — and a *later, larger* interval can now host an *earlier, smaller* one. (The previous definition-order greedy had a one-directional size gate `source.size >= target.size`, so two lifetime-disjoint tiles whose small one was defined first were never coalesced.) The representative each member is rebased onto is the buffer's largest member; its `tile.alloc` dominates the whole function because InitMemRef hoists every alloc to the function-body head, so a representative defined after some of its members is safe. Because the packer no longer runs in program order, every pairwise gate (hazard, no-alias) is checked in both directions.

   **Capacity-overflow subrange fallback (PYPTO only).** The pass first computes the legacy whole-buffer packing above and keeps it byte-for-byte when its exact allocator footprint fits the backend capacity. Only when that footprint overflows does it retry packing smaller roots into aligned subranges of an existing largest-member arena. For example, after a dead 64 KiB root has reserved `[0, 65536)`, two later 32 KiB roots that are live together may occupy `[0, 32768)` and `[32768, 65536)`. The 64 KiB lifetime must not overlap either smaller root; the two smaller roots must occupy disjoint byte ranges because they interfere. The retry selects the lowest aligned gap not blocked by a member that cannot share bytes with the candidate. It never grows an arena, so two 32 KiB arenas do not become a new 64 KiB arena; the 64 KiB representative must already exist. If subdivision still does not fit, the existing pipeline-depth shed and legacy fallback run unchanged.

   Subdivision moves a complete root allocation; it never packs into holes outside an alias/view's accessed window. The candidate and arena roots must therefore have constant, non-negative allocation offsets. A symbolic offset is supported only on a direct internal `tile.slice`, whose runtime address PTO reconstructs from the translated source tile and the slice operands. If a memory space contains another dynamic-offset member, such as a reshape, reinterpret, or transpose view of that slice, subdivision is disabled for the complete space so compacting unrelated roots cannot turn a legacy overflow into wrong code. Constant member offsets are still checked to be non-negative and in bounds; supported symbolic slices keep the exact relative expression `arena_offset + placement + (member_offset - root_offset)`. A dynamic root offset remains ineligible, and pinned/declared allocations remain closed. Lifetime interference, pipeline separation, target hazards, and op no-alias rules still call `can_share`; if any such rule prevents byte overlap, the two root address intervals must be disjoint. `AllocateMemoryAddr` sizes the physical slot from the arena root's complete allocation capacity; every constant subrange was already checked to stay within that capacity. A pure dynamic `tile.slice` MemRef then retains the legacy bare-base address because PTO lowers its actual window as `pto.subview` of the already placed source tile using the slice operands. Downstream reshape folding compares base plus offset and tile signature, while PTO DPS aliasing also compares the extent. Sibling root subranges therefore cannot be mistaken for the same tile merely because their base pointers match.
4. **Realign control-flow MemRefs after reuse.** Step 3 updates producers and initializers defined by `AssignStmt`. In the legacy Tile path, `AlignLoopCarriesToInitMutator` aligns each loop's `iter_arg` and `return_var` with its `initValue` before visiting the body. This gives nested loops the updated outer accumulator and prevents an illegal Acc-to-Acc `tile.move` in step 7 ([#1352](https://github.com/hw-native-sys/pypto/issues/1352)).

   Both the legacy Tile and Buffer IR paths refresh an Acc `if` result after visiting both arms. If the arms yield the same allocation, byte offset, size and pipeline slot, the result inherits that MemRef. A subsequent `matmul_acc` or loop initializer then uses the reused buffer even when unrolling creates consecutive conditionals ([#3877](https://github.com/hw-native-sys/pypto/issues/3877)). Step 5 handles divergent arms.
5. **Accumulator if-phi coalescing** (`TopDownRetargeter::CoalesceAccumulatorIfPhis`): `LowerPipelineLoops` peels a stage-2 K-loop into `if`-phis whose live branch is an in-place `matmul_acc` (on the accumulator buffer) and whose dead `if k==0` branch is a fresh `matmul` seed on a *different* Acc buffer. Left alone, step 7 would try to reconcile them with an `acc→acc tile.move` — a second co-live L0C buffer (overflow) that ptoas also rejects (no legal Acc→Acc `tmov`). This step identifies the in-place-accumulator branch by its `reuses_input` producer and retargets the *other* branch's seed onto the accumulator buffer, so both branches share it and no move is emitted (matching `mad_acc`'s shared-`%dst` semantics). Scoped to `Acc`; the retarget is **mandatory** (a declined retarget is an `INTERNAL_CHECK`, never a move — no legal Acc→Acc move exists). It bypasses the *global* dead-at-assign liveness check (which would false-decline on the legitimate post-if phi consumer), but only after verifying the two preconditions branch exclusivity actually needs: (a) the seed producer is a `Call` lexically **inside** the branch (a pre-if value yielded through the branch runs unconditionally and would clobber the accumulator the sibling in-place branch reads), and (b) a **branch-scoped** `IsTargetDeadAtAssign` (bounded to stop at the enclosing `if`) finds no same-branch tail read of the accumulator buffer. When either fails, the phi remains uncoalesced and step 7 fails loudly rather than manufacturing unsupported Acc→Acc IR

   **Direction of travel (long horizon).** The shape this step repairs is the *hand-peeled* split-K idiom. `tile.matmul_acc(acc, lhs, rhs, init_cond=(k == 0))` expresses the same reduction on one buffer and needs no repair, and [`AutoTileMatmulL0`](20-auto_tile_matmul_l0.md) now generates that form (head-peeling the bias K-loop, which has no `init_cond` operand), so no compiler-generated IR reaches this step any more. It is kept for the peels in author source — pypto-lib alone has 95 of them — and retiring it would need that migration to land first. Prefer `init_cond` in new code; do not expect this step to disappear soon
6. **Semantic alias buffer normalization** (`NormalizeIdentityCopyBuffersMutator`,
   runs on **both sides** of step 7): retargeting can leave a result's declared
   MemRef stale even after its operand was substituted. Normalize all required
   alias relationships in one forward walk, substituting repaired results into
   downstream uses:

   | Alias category | Required result storage |
   | -------------- | ----------------------- |
   | Bare SSA alias `x = y` | Current source's exact MemRef window |
   | Registered `output_reuses_input` result | Exact window of the registered writeback input |
   | Registered first-input buffer-aliasing operation | Current first input's allocation, offset, and slot identity, plus the operation-relative offset; retain the result extent |
   | Tensor/DistributedTensor For/While arguments and returns | Current initializer's exact window, including on zero-trip loops |

   These rules apply to shaped results with MemRefs, including tile and tensor
   writebacks. Bare SSA renames follow the complete source type without copying
   data. Call-result retyping preserves the result's shape, dtype,
   view/distribution metadata, and follows the current input's memory space for
   tile results. An explicit writeback contract takes precedence over first-input
   inheritance. The first-input buffer-alias predicate requires both
   `OutputMemoryInheritsInput()` and `IsInplaceSafe()`; memory-space inheritance
   alone does not establish a buffer alias.
   `ReanchorAliasingOutput` handles the call categories through their registered
   contracts, including writing operations such as `assemble`; it does not
   classify all buffer aliases as metadata-only views. Real non-in-place
   `tile.transpose` and independent `tile.extract` results are excluded.

   Tensor loop-boundary repair runs in both legacy Tile and Buffer IR modes,
   preserving boundary shape, view metadata, and distributed-window identity.
   Independent yielded tensors are not retargeted. Tile carries retain their
   separate canonical-buffer alignment and yield transfers in step 7.

   Relative view offsets are recomputed from the operation and added to the
   current input offset once. Compare the complete physical window, including
   extent and pipeline-slot metadata: the base can remain unchanged while its
   window or slot changes. Apply the same window rule when `RetypeApplier`
   follows planned input rewrites. The forward substitutions repair arbitrary
   alias chains without fixed-point iteration and make normalization idempotent.

   The **before** walk makes carry aliases such as `lag2 = lag1` visible to step
   7's parallel writeback ordering. This pre-yield-fixup form seeds unresolved
   `IfStmt` results and propagates their status through bare aliases and both
   call categories and tensor loop boundaries, even if an intermediate
   result already has the same MemRef. Calls depending on an unresolved phi are
   not anchored to its provisional window. Otherwise a later phi could choose a
   producer's temporary buffer as its canonical destination, leaving that buffer
   unwritten when the producer is re-anchored after fixup. The **after** walk
   repairs all aliases once step 7 has selected canonical phi storage. Either
   walk is a no-op when no mismatch exists.
7. **Yield fixup**: Fix MemRef mismatches in control flow return variables. Acc→Acc copies are not legal, so a residual mismatched Acc carry is an internal error rather than a `tile.move`:
   - **ForStmt**: Ensure all 4 loop-carry variables (initValue, iter_arg, yield value, return_var) share the same MemRef. Inserts `tile.move` before yield if MemRefs differ. `pl.yield_` rebinds every carry **simultaneously**, but the copies realizing it run in sequence, so they are ordered against each other rather than emitted in iter_arg order: a copy that reads a byte range another copy writes runs first. Without that ordering a shift register collapses — for `lag2 = lag1; lag1 = v`, writing lag1's buffer first makes lag2 read the *new* lag1 and the loop carries `lag2 == lag1` ([#2481](https://github.com/hw-native-sys/pypto/issues/2481)). A swap (`cur, prev = prev, cur`) has no valid order at all, so one member is copied into a fresh scratch buffer ahead of both writebacks and its own writeback reads the scratch; that allocation is hoisted onto the function-body head like every other. Carries whose buffers *overlap* — most often two carries seeded from one tile, which makes them one buffer — cannot be saved by any order and are rejected here with a `CHECK`, where the carries still have names
   - **IfStmt**: Patch return_vars to the canonical (then-branch) MemRef, and give any arm whose yield value lives on a different buffer a `tile.move` into that buffer, so every path through the `if` writes the phi. An arm's yield value may be the enclosing loop's `IterArg` — `if cond: acc = f(acc)` leaves a bare `yield acc_iter` on the other arm — so arms are matched with `AsVarLike`, not `As<Var>`: `IterArg` carries its own `ObjectKind`, and skipping it left the phi buffer unwritten on that path while the return_var was still patched onto the sibling arm's buffer, feeding the loop carry stale data ([#2481](https://github.com/hw-native-sys/pypto/issues/2481))
8. **Remove redundant allocs**: Collect all MemRefs still referenced by TileType variables, then remove `tile.alloc` statements whose MemRef is no longer in use

**Reuse conditions**:

- Non-overlapping lifetimes (no interference). Two variables do NOT overlap when `prev.last_use <= curr.def` (i.e., the source's last use can be at the same statement as the target's definition, since inputs are read before outputs are written within a single statement).
- Same memory space
- A buffer is sized to its **largest** member; because packing is largest-first, every member admitted later is no larger than the representative, so no explicit byte-size check is needed (and the reuse direction is no longer constrained to "earlier-and-larger only")
- Subrange placement is attempted only after an exact known-capacity overflow. A candidate must fit wholly inside the existing representative's capacity at an address accepted by the backend alignment policy; every simultaneously live or otherwise non-shareable member blocks its complete byte range.
- **No-alias guard** (op-semantic): the op that defines the reusing variable may forbid its output from sharing a buffer with one or more of its input operands, because the hardware reads those inputs *while* writing the output — an in-place write would corrupt the op mid-flight. Three sources feed one per-output forbidden-input set (`ForbidAliasCollector`):
  - `not_inplace_safe()` — the op cannot run with `src == dst`, so its output must not alias **any** input operand.
  - `forbid_output_alias(i)` — the op is in-place-safe w.r.t. its value operands but reads a **specific** operand while writing its output, so the output must not alias that one operand's buffer.
  - **dtype-changing `tile.cast`** — widening casts require disjoint source and destination buffers on every target. A2/A3 narrowing casts also require disjoint buffers. TCVT processes the full-repeat heads of all rows before their tails, so later output rows can overwrite unread source tails ([#2973](https://github.com/hw-native-sys/pypto/issues/2973)). This rule applies regardless of shape or dynamic valid shape. On A5, BF16 to packed FP4 requires separate buffers because TCVT clears the destination before reading the source ([#3987](https://github.com/hw-native-sys/pypto/issues/3987)). Other A5 narrowing casts and same-width casts still allow reuse. One shared predicate enforces the rule in both allocation planners (PyPTO and DSA_RP), control-flow retargeting, and PTO codegen validation of explicit physical addresses. PTOAS-managed allocation omits that address check because physical addresses are not assigned yet. TPOP sources and their views use reserved pipe storage without a MemRef. Codegen validates explicit source addresses only, while their cast results still receive general-pool allocations.

  MemoryReuse refuses to place the output on a forbidden operand's **physical buffer**, resolving each operand through both reuse-map coalescing *and* VIEW inheritance (a `reshape`/`slice` shares its source's MemRef base) — so a forbidden operand reached indirectly (its owning tile reused onto another buffer, or occupied via a view) is still caught. For a tuple-returning op, the constraint is propagated from the tuple temporary to every tile-valued `TupleGetItem` result.

  Ops that currently declare a no-alias constraint:

  | Op(s) | Constraint | Why the output cannot alias the input |
  | ----- | ---------- | ------------------------------------- |
  | `tile.recip`, `tile.rsqrt` | `not_inplace_safe` | high-precision path reads the input **and** a tmp scratch while writing the output |
  | `tile.row_sum` / `row_max` / `row_min` | `not_inplace_safe` | `TROW*` reads the full input row + tmp scratch while writing the reduced `[M, 1]` output |
  | `tile.col_sum` (A5, binary) | Output disjoint from `tmp` (operand 1) | `TCOLSUM` reuses the same scratch rows for successive groups of columns. A later group can overwrite earlier sums if `dst` overlaps `tmp`. |
  | `tile.mrgsort_format1` | `not_inplace_safe` | merge-sort intrinsic requires `src != dst` |
  | `tile.move` | `not_inplace_safe` | `TMOV` requires distinct source and destination addresses; baked-address PTO codegen rejects a remaining same-address move rather than silently treating it as a no-op |
  | `tile.rem`, `tile.rems`, `tile.fmod`, `tile.fmods` | `not_inplace_safe` | The remainder kernels write intermediate quotient/remainder state into `dst` while still reading the original dividend; aliasing `dst` with that source corrupts the final correction/subtraction. In addition, A2/A3 `tile.rem` / `tile.rems` codegen rejects a scratch `tmp` MemRef that overlaps any live tile source (the dividend and, for `tile.rem`, the divisor), including overlapping subviews; A5 does not consume that scratch operand |
  | `tile.transpose` | `not_inplace_safe` | `pto.ttrans` is not in-place safe: the a2a3 unaligned scalar path writes `dst` directly from `src` (no tmp staging), so `dst == src` corrupts the data mid-write. The output always gets a fresh buffer (also enforced in InitMemRef, which never inherits the input's buffer for it). |
  | `tile.sel` | `forbid_output_alias(0)` (mask), `(3)` (tmp) | `TSEL` reads the predicate mask + tmp scratch while writing `dst` |
  | `tile.sels` | target-aware | `TSELS` keeps `dst` disjoint from the predicate mask and may reuse `src` or `tmp`; A2/A3 writes the scalar into `tmp` and loads it with `set_cmpmask` before writing `dst`, so `tmp` may alias `dst` but must remain disjoint from mask/src; A5 retains an unread `tmp` ABI operand that may alias any operand |
  | `tile.prelu` | target-aware | A2/A3 is `not_inplace_safe` because `TPRELU` reads `src`, `slope`, and `tmp` while writing `dst`; A5 retains the ABI-required `tmp` operand but does not read it, so `dst` may reuse `tmp` but not the active `src`/`slope` inputs |
  | `tile.{row,col}_expand{,_mul,_add,_sub,_div}` | `forbid_output_alias(1)` (broadcast vector) | the row/col vector (arg 1) is re-read for **every** output row/col, so an output aliasing it is overwritten after the first row/col |
  | `tile.cast` (widening on all targets, narrowing on A2/A3, BF16 to packed FP4 on A5) | output and input byte ranges must be disjoint | writes can clobber unread source elements (see above) |

- **Pipeline-stage guard** (capacity-gated, replication path only): `pl.pipeline(stage=F)` replicates a loop body `F` times for ping-pong, and `LowerPipelineLoops` tags each clone's tile-producing `Call` with a `pipeline_membership` `(group, stage)` (see [33-lower_pipeline_loops.md](33-lower_pipeline_loops.md)). This whole guard is about that replication path. Under `memory_planner=PTOAS` an eligible loop is instead claimed earlier by [`LowerPipelineToSlots`](32-lower_pipeline_to_slots.md), which gives each load a `pl.MemRef(..., slots=F)` indexed `iv % F` and leaves one un-replicated body — no clones, no `pipeline_membership`, and MemoryReuse is skipped for that pipeline anyway. Everything that follows describes only the loops that pass declines. The `F` clones run concurrently under the scheduler, so their program-order-disjoint lifetimes are *not* a safe reuse signal — collapsing concurrent clones onto one buffer injects a false write-after-read that serializes the stages (the #1475 cube-matmul-operand collapse). MemoryReuse therefore keeps concurrent clones in **distinct buffers in every memory space** — including the L0 matmul spaces (Left/Right/Acc/Bias), and regardless of whether a tile is a load or a `tile.move` result — up to the **max-affordable double-buffering depth** `F_g = min(depth_g, ⌊C_s / slot_g⌋)`: a clone at stage `k` lands in residue `ordinal(k) mod F_g` (the **dense** stage ordinal, so sparse stage IDs like `{0, 2}` can't collide via raw `2 mod 2 == 0 mod 2`), so concurrent clones never share (full ping-pong when it fits, maximal spread when the space is tight). Whether the separation fits is decided by the **exact per-space allocator footprint** (`SpaceFootprint`, shared with `AllocateMemoryAddr` — parity by construction), not an estimate. When a space still overflows at every group's affordable depth, a **graceful cross-group shed** lowers one group's depth by a residue and re-packs (choosing the group by the `MaxRelief` heuristic — free the most bytes first, ties by lowest group id); if the shed exhausts, the pass re-packs from scratch in a **legacy fallback** (`force_legacy`), so it never overflows where the legacy packing would have fit. A space whose capacity is unknown (no backend configured) uses the legacy predicate, so the capacity-gated path is never worse than legacy. When the gate reduces a group below its requested `stage=` depth (or a space hits the legacy fallback), MemoryReuse emits a diagnostic through the unified channel — a `PH-MR-001` **perf hint** (or a **warning** for the fallback) naming the requested vs achieved depth and the fix (shrink the per-stage tile to `≤ C_s / stage`, or lower `stage=` to what fits) — so a capacity-forced serialization is never silent. The fallback warning is suppressed when one physical buffer alone exceeds the entire memory space: that is an intrinsically impossible allocation, not a reuse/depth degradation, and an operation-specific check or `AllocateMemoryAddr` reports it as a hard error. Once the reuse decision is made, MemoryReuse strips the now-consumed `pipeline_membership` attr so it does not ride downstream into later passes or codegen.
- `DSA_RP` skips `MemoryReuse`; it represents requested pipeline depth as hard
  separations and performs its pipeline-only fallback in `AllocateMemoryAddr`.

**Overflow diagnostics.** When the legacy fallback still overflows and pipeline source provenance is available, the existing warning reports the function's complete packing footprint for that memory space, including scratch, other pipelines, reserves, and alignment. A single original loop supplies its requested `stage=` and source location; multiple origins are deduplicated by source and stage and listed without attributing the whole footprint to one loop. A successful fallback does not report an exceeded capacity, and missing provenance retains the generic warning without inventing a stage. This only enriches diagnostics: packing, depth shedding, fallback decisions, and warning conditions are unchanged. For example (illustrative source location):

```text
Vec reuse plan exceeds capacity in 'hc_head_rms' (328192 B > 188416 B); check pipeline(stage=4) at rms.py:30:13
```

**No shape / dtype / TileView compatibility gate**: tiles that share a physical MemRef may carry **different** shapes, dtypes, or `TileView` attributes. PTO codegen binds a per-variable `alloc_tile` to each tile, so each alias declares the shared base with its own static shape / dtype / layout / `valid_shape`. This permits, for example:

- cross-dtype reuse — a BF16 tile reusing a dead FP32 tile's buffer (e.g. across a narrowing `tile.cast` on A5, or after the source lifetime has ended);
- `tile.fillpad` output reusing its input, and two fillpad outputs with different `pad` sharing one buffer;
- N-D tiles with divergent `valid_shape` sharing a buffer (each keeps its own `valid_shape` on its own `alloc_tile`);
- L0 cube-input `Left` / `Right` sub-tiles of differing shape sharing one slot (e.g. fused-attention QK `Right` `[k, SEQ]` reused by PV `Right` `[k', HEAD]`, halving peak L0B — issue #1595).

  Earlier revisions gated reuse on an `AreTileTypesCompatible` shape / dtype / view match (with a narrow L0 byte-reuse exception); that gate has been removed. Correctness for read-while-write ops is now handled precisely by the no-alias guard above rather than by a coarse whole-tile match.

**Alloc cleanup**:

After MemRef sharing, some MemRef objects become unreferenced (their variables now point to a different shared MemRef). The pass traverses the surrounding `SeqStmts` and removes any `tile.alloc` `AssignStmt` whose LHS MemRef pointer is not in the set of still-used MemRefs.

## Declared allocations

For shared on-chip storage, the owner reserves every slot even when its
own views use fewer bytes. An `is_remote=True` declaration preserves the
alias and slot checks on the peer without entering its packing or capacity
calculation. A Mat view borrowed from `tile.from_buffer` still belongs to
its reservation.

Reuse is opportunistic: any two tiles whose lifetimes do not overlap are candidates
for one buffer. That is the right default for capacity, but it is not free — two
tiles sharing a buffer are ordered by a WAR dependency the source never asked for,
and the hardware must serialize work the scheduler could otherwise overlap.

Referencing a declared `pl.MemRef("name")` in a tile annotation lets the author take an
allocation out of the packer's hands. InitMemRef materializes it as a `tile.alloc(..., pinned=True)`
(see [InitMemRef](44-init_memref.md#declared-allocations)), and this pass then treats it as
closed: a pinned interval opens its own slot in the first-fit pack and that slot is
skipped when placing every later candidate. (Isolation is a per-slot flag inside the
packing loop rather than another `can_share` gate — `can_share` is the innermost step
of an O(M²) pack that re-runs per shed step, so the check is resolved once per interval
instead of once per pair.) Concretely:

- Tiles the author bound to **different** buffers are never coalesced, however
  disjoint their lifetimes — the point is to keep them independent.
- Tiles the author bound to the **same** buffer already share one base from InitMemRef
  and stay that way.
- Unbound tiles are packed as before, and never pulled into a declared allocation.

The cost is the author's to manage: pinning trades capacity for parallelism, and an
over-pinned kernel surfaces as a hard `AllocateMemoryAddr` overflow rather than being
silently coalesced back.

**Operand contracts.** Before grouping a declared allocation, both planners
check each operation's original inputs and results, including tuple projections.
A last read can share its slot with `tile.exp` when the physical windows match.
`tile.recip` requires disjoint storage even at that last read. A proven partial
overlap also violates an exact-or-disjoint contract. The comparison uses the
accessed extent and inherited slice pitch, since a slot can hold a larger tile.
An identity join or loop carry retains the pitch when it forwards the same
physical window. Branches may have different producers if their addresses,
shapes, and pitches agree. A transfer to a different buffer uses its own layout.
If incoming pitches differ, or a reshape hides the gaps in a strided slice,
the planner cannot prove an exact match at the same address. It rejects
in-place reuse there, including uses inside the loop after a backedge.
Repeated use of the same symbolic index identifies the same slot. Unresolved
rotations remain the author's responsibility and do not establish disjointness
for Buffer IR verification. Packing-only restrictions remain placement rules.

**Overlap check.** Independently written tiles whose static physical byte ranges
overlap must not clobber a value that is still read later on the same control-flow path.
For each byte range, `DeclaredStorageValidator` in `AnalyzeAllocationConstraints`
tracks the reads that can observe the incoming value, the last writes that can
reach the exit and whether a path preserves the incoming value. It combines
branch alternatives before checking the preceding writes. At a loop backedge,
only reads of values defined before the loop can conflict with the previous
iteration's writes.

With N accesses and control-flow nodes, the balanced interval tree has O(log N)
levels. Each access splits at most two boundary intervals per level. A merge
takes constant time when either side is uniform. Merging two split intervals
consumes one split before recursing, so all merges together take O(N log N) time.

Tiles on *different* slots of a `pl.MemRef(slots=N)` declaration or disjoint `offset=` /
`tile.slice` sub-ranges may be live together, and touching lifetimes remain legal
(a tile's last read may be the statement that overwrites its bytes, including in-place
loop-carried accumulators). A pure-write operation (`ArgEffect::Write` without read,
such as `tile.mark_remote_written` or `tile.extract_into`) refreshes a descriptor
view's observation point along the path where it executes. A path that skips the
write retains its incoming value. Every path reaching a read must supply valid
bytes, including each loop backedge and the path that skips a loop entirely.

Reading a refreshed descriptor observes its current contents. Reading the
result of an earlier `tile.extract_into` or `tile.matmul_acc` still requires
the bytes produced by that update. Filling the padding of a narrower view
can also overwrite valid elements of its parent.

For a static 2D row-major Vec `tile.assemble`, only the patch is written.
The result can still read the whole destination. Windows spanning the same
rows at a common pitch can be compared by column when every dense access
covers those rows or misses them. For direct L0A and L0B slices and inserts
with a common parent and row expression, the validator compares logical rows.
For example, 64 rows at `slot * 128` end just before the 64 rows at
`slot * 128 + 64`. Unrelated expressions may overlap.

If one stage writes a payload and the other arm forwards a newly created
handle, a different stage of the same index can forward that handle without
reading the payload. The index, group size and stage count must all match.
A loop result or carry can hold earlier data even when its initializer was
an empty handle.

Forwarding a tile through a yield in the same physical window needs no copy.
When a counted loop can no longer repeat, the validator checks such a yield
only if the result can still be observed. It keeps the check on possible
backedges and on transfers between different windows. For a declared accumulator,
a loop-local descriptor can receive a new seed on each outer iteration.

When a branch result needs a copy, its destination must preserve later reads of
the declared bytes, even through a descriptor created after the branch.
A runtime slot index
(`l0c[i % 2]`) has no static byte window, so the overlap check is skipped there — the
rotation is the author's to get right — while isolation from every other allocation
still holds.
A tile written or yielded in `then` never conflicts with reads or writes in the matching
`else` arm; after the join, a write overlapping the yielded range still conflicts if the
result is needed later.
Scaling buffers retain their asynchronous TPUSH lifetime.
When a branch returns two tiles in swapped slots, the compiler uses a temporary to preserve both values.
If a branch yields a tile and its slice, assigning the slice to another name before the yield
preserves its offset and valid shape. Both results can share a single transfer. This also works across nested conditionals when both inner arms return the same view of the corresponding tile. If only two slices with the same origin are returned, the wider, fully valid slice can supply the narrower one. Partially overlapping slices can be copied separately when every shared destination byte comes from the same source byte. Inconsistent offsets still raise an error.
For overlapping branch results with known byte offsets, the pass sorts the destination ranges
and sweeps them once. Even when every result overlaps every other result, the number of
destination comparisons grows linearly with the number of results.
To order the copies, the pass groups overlapping source and destination windows into regions.
Each copy contributes one edge between regions. If a swap would overwrite several slices of one
tile, the slices can share a snapshot of that tile when it uses at most as much scratch space.
Tiles that land on the allocation by inheritance rather than by binding — views, in-place
results, bare SSA aliases — are excluded: they are the same data as their source, so
overlapping with it is expected.

Because the isolation guarantee lives here, and ptoas replaces this pass wholesale,
A declared allocation under `memory_planner=PTOAS` is **rejected** at InitMemRef rather than
silently honored-but-unenforced: allocating them without isolating them would
hand back exactly the coalescing the author wrote the binding to prevent.
`memory_planner=DSA_RP` also skips this pass, but preserves the contract in its
allocation problem: every declared allocation is hard-separated from every
other allocation in its memory space, and independently bound co-live members
of one declaration are rejected before solving.

## Ascend910 load + tpop_from_aic hazard

On Ascend910 AIV functions with a non-`None` `SplitMode`, a writer that consumes **both** a `tile.load` result (or a legal-view descendant of one) **and** a `tile.tpop_from_aic` value must not place its output in the same physical buffer as that load result. Allowing the writer's output to in-place-reuse the load buffer produces silently wrong results on this hardware.

MemoryReuse owns every buffer-coalescing decision, so it prevents the hazardous sharing from ever forming rather than relying on a later split. When the guard is active, the reuse decision is blocked exactly when:

- the writer's defining op consumes a `tile.tpop_from_aic` value, **and**
- the buffer member it would reuse in place (whose last use is the writer's def statement) is load-derived.

Both classifications are keyed on `Var` identity, not on the presence of a MemRef. `InitMemRef` intentionally leaves TPOP results, their zero-copy views and plain SSA aliases without a MemRef because they use reserved pipe storage rather than the general allocation pool. The collector still recognizes these producers and follows buffer-aliasing view operations and plain aliases before classifying the consuming writer. Producing an independent value from a TPOP input does not make that output a TPOP alias.

An operand takes one extra step when a value reaches the writer through a **loop carry**: an `IterArg` is never itself an `AssignStmt` def. For a carry with a MemRef, [`MaterializeSemanticAliases`](45-materialize_semantic_aliases.md) has fused the carry chain — init value, `IterArg`, yield value — onto one base, so the collector can additionally consult that base's taint. Reading operands with `AsVarLike` (never `As<Var>`, which does not match `IterArg`'s own `ObjectKind`) makes that carry visible.

A carry also breaks program order, so the collector walks the body **twice**. The producer that taints a carry's buffer may stand *after* the use it taints — `w = tile.add(l, carry); p = tile.tpop_from_aic(); yield p` reads a tpop value in `w` from iteration 1 onwards, but a single forward walk classifies `w` before it has seen `p`. A third traversal could add nothing: the base sets are complete after the first walk (a `tile.tpop_from_aic` def is order-independent, and a view shares its source's base), so only the `Var` sets grow in the second, and those propagate in program order within it. Both walks are O(N).

The shared allocation analysis gates the guard on `AscendCrossCoreSpec::requires_split_load_tpop_workaround` (true only for Ascend910) and the function being split-AIV; on every other backend / function kind the hazard classification is inactive and reuse behaviour is unchanged. When called without an active `PassContext`, analysis resolves the same configured backend rather than disabling the guard. MemoryReuse rejects the hazardous sharing; DSA_RP exports it as a hard target-hazard separation, never a relaxable reuse penalty. The writer is still free to reuse any **non**-load buffer — only the load + tpop in-place combination is rejected. (This guard previously lived in a dedicated `LegalizePTOBufferReuse` pass that split the buffer after the fact; it now folds into MemoryReuse.)

## Written-workspace hazard

`set_workspace_arg(i)` declares an operand to be *compiler-supplied scratch: the hardware writes it, but it carries no result the caller reads*; a writing `set_arg_effect(i, ...)` says the write happens. `tile.gather`, `tile.quant_mx` and `tile.sels` all declare one.

Such a buffer is written by the intrinsic **itself**, on whatever pipe its implementation chooses. A2/A3's TSELS opens with `*scalarPtr = scalar` — a one-element store into `tmp` at offset 0 issued on the **scalar** pipe — while every tile operand is read on the vector pipe. pto-isa orders only the op's own RAW (`PtoSetWaitFlag<PIPE_S, PIPE_V>` before `set_cmpmask`); nothing retires an earlier *vector* reader of that buffer first. The write never reaches the generated `.pto` as a write either — the emitter passes operands positionally — so no sync insertion downstream can see the WAR.

MemoryReuse therefore has to prevent the placement:

- a var passed to a written workspace operand must not join a buffer whose other member's lifetime **ends at or before** the workspace's def point.

In straight-line code the guard is **directional**, which keeps the legal opposite case: a later value — typically the TSELS `dst` — may still join the workspace's own buffer, because by then it has retired. `forbid_output_alias(0)` continues to cover `dst` vs `mask` independently.

Inside a loop that direction collapses. The back edge re-writes the workspace from the scalar pipe on iteration *i+1* while iteration *i*'s vector reads of anything sharing that buffer — the `dst`, and whatever consumes it — can still be in flight, so lifetime order within one iteration proves nothing about the next. A workspace enclosed in a `ForStmt` or `WhileStmt` therefore takes an **exclusive** buffer, blocked in both directions. Those two are the only statements that repeat a body by the time MemoryReuse runs: `pl.pipeline` is lowered to a loop by [`LowerPipelineToSlots`](32-lower_pipeline_to_slots.md) / [`LowerPipelineLoops`](33-lower_pipeline_loops.md).

It is keyed on the registry rather than on operator names or a backend flag, and is **not** backend-gated: PyPTO cannot know which pipe a given intrinsic writes a workspace from, so every declared one is isolated. A5's TSELS happens to leave `tmp` untouched (it dups the scalar into a vector register via `vdup`), and paying a small buffer there is the price of not encoding per-intrinsic pipe knowledge in the pass. The same fact is consumed by DSA-RP as a `TargetHazard` separation, so both planners agree.

Legacy reduction scratch recognized through `LaneInvariantArg::Scratch`
receives the same loop-lifetime isolation only inside loops marked
`software_pipeline_slots` by the software-pipeline transformation.
This additional isolation applies to the marked steady-state loop. Preload and
drain statements outside that loop retain the existing allocation constraints.
Merely enabling the option, ordinary loops and declined loops retain the
existing legacy-scratch allocation policy.

When the original packing exceeds the backend's capacity, MemoryReuse may retire
that legacy pipeline scratch before reducing pipeline depth. Admission is
positive and applies to both complete allocation families:

- Scratch must originate from a local, independent `tile.create`. Its only
  payload uses may be scratch operands; retaining its contents as data excludes
  the whole family. The scan includes steady, drain, and other uses throughout
  the function, without requiring a single pipeline owner.
- The other family must originate from ordinary local storage, not a function
  parameter or external backing. All members must have known definitions and
  uses. Loop carries, branch results, asynchronous or cross-core escapes, and
  unknown operations are ineligible on either side.
- Both families must have fixed, complete single-slot storage. Only immutable
  metadata aliases with a known static byte window are admitted; mutable
  validity updates and unresolved windows retain isolation. Different families
  need not have the same shape or dtype.
- The other family's definition must follow the scratch family's final use,
  including drain uses. Their outermost-loop ranges must be known and disjoint.
  A phase may contain nested loops or runtime trip counts; two phases that
  repeat under a common outer loop remain isolated.

Every member of a packed arena is checked, not just its representative. Explicit
written-workspace contracts remain strict. These conditions avoid relying on
control-flow alias repair to make an opportunistic scratch relocation valid.

This is a single capacity-relief retry at the requested depth. A layout that
already fits is preserved exactly. The retry is accepted only if it fits the
current capacity; otherwise the original packing and depth-shedding path are
restored. This analysis establishes storage ownership and lifetime constraints;
ordering device accesses remains the backend's responsibility. The decision
adds no synchronization, copy, or GM promotion.
The benefit is a larger feasible tile or preserved buffering depth, not a
guaranteed speedup for the same tile.

Without the guard, `pl.tile.select`-built clamps corrupt exactly element 0 of the compare source: the composite's synthesized workspace is born and dies inside one statement, which makes it the prime reuse candidate for the buffer the preceding `tile.cmps` is still reading.

## Example

### MemRef Sharing with Alloc Cleanup

**Before** (after InitMemRef):

```python
# SeqStmts [
mem_vec_0: MemRefType = tile.alloc(Vec, -1, 16384, 0)
mem_vec_1: MemRefType = tile.alloc(Vec, -1, 16384, 1)
mem_vec_2: MemRefType = tile.alloc(Vec, -1, 16384, 2)
tile_a: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.load(...)
tile_b: Tile[[64, 64], FP32, memref=mem_vec_1] = tile.add(tile_a, ...)
# tile_a last use ↑
tile_c: Tile[[64, 64], FP32, memref=mem_vec_2] = tile.load(...)
# ]
```

**After** (tile_c reuses mem_vec_0 from tile_a, alloc for mem_vec_2 removed):

```python
# SeqStmts [
mem_vec_0: MemRefType = tile.alloc(Vec, -1, 16384, 0)
mem_vec_1: MemRefType = tile.alloc(Vec, -1, 16384, 1)
# mem_vec_2 alloc removed — no longer referenced
tile_a: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.load(...)
tile_b: Tile[[64, 64], FP32, memref=mem_vec_1] = tile.add(tile_a, ...)
tile_c: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.load(...)
# tile_c now shares mem_vec_0 with tile_a
# ]
```

### Producer-Consumer Reuse

When a variable's last use is at the same statement that defines a new variable (producer-consumer relationship), the new variable can reuse the old variable's memory because inputs are read before outputs are written:

```python
# Before:
tile_a: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.create(...)
tile_b: Tile[[64, 64], FP32, memref=mem_vec_1] = tile.muls(tile_a, 0.0)
# tile_a.last_use == tile_b.def → reuse allowed

# After:
tile_a: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.create(...)
tile_b: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.muls(tile_a, 0.0)
# tile_b reuses mem_vec_0
```

### Overlapping Lifetimes (No Reuse)

When a variable is still alive **after** another variable's definition (last_use > def), their lifetimes truly overlap and they cannot share memory:

```python
# SeqStmts [
mem_vec_0: MemRefType = tile.alloc(Vec, -1, 16384, 0)
mem_vec_1: MemRefType = tile.alloc(Vec, -1, 16384, 1)
tile_a: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.load(...)
tile_b: Tile[[64, 64], FP32, memref=mem_vec_1] = tile.load(...)
# tile_a.last_use > tile_b.def → tile_a still live when tile_b is defined
# ]
```

## Implementation

**Header**: `include/pypto/ir/transforms/passes.h`

```cpp
Pass MemoryReuse();
```

**Implementation**: `src/ir/transforms/memory_reuse_pass.cpp`

**Internal modules** (`src/ir/transforms/memory_reuse/`):

- `semantic_aliases.cpp` owns must-alias retargeting and its planner-specific orchestration.
- `lifetime_analysis.cpp` implements the public allocation-lifetime analysis overloads.
- `allocation_constraints.cpp` collects hardware/no-alias constraints and validates declared allocations for both planners.
- `packing.cpp` selects placements and applies physical MemRef sharing.
- `yield_fixup.cpp` repairs control-flow storage boundaries, normalizes identity aliases and removes obsolete allocations.
- `storage.cpp` / `storage.h` share physical-window predicates, storage moves and small visitor helpers.
- `internal.h` declares private stage interfaces; the entry file retains pass registration and the MemoryReuse phase order.

**Key algorithms**:

- `LifetimeAnalyzer` walks the full IR tree to compute variable lifetimes (including nested control flow)
- `AnalyzeAllocationLifetimes` builds MemRef sharing groups and lifetime intervals
- `IdentifyReuseOpportunities` finds reuse candidates, retries with aligned subrange placement on a known-capacity overflow, and records each member's placement offset
- `ApplyMemRefSharing` updates MemRef pointers via `MemRefSharingMutator`
- `TopDownRetargeter::CoalesceAccumulatorIfPhis` coalesces peeled loop-carried accumulator `if`-phis by retargeting the dead-branch seed onto the in-place accumulator buffer, so `YieldFixupMutator` never emits an illegal `acc→acc tile.move` (see Algorithm step 5)
- `YieldFixupMutator` fixes ForStmt/IfStmt yield/return_var MemRef mismatches after reuse (inserts `tile.move` when legal; rejects residual Acc→Acc mismatches)
- `NormalizeIdentityCopyBuffersMutator` maintains bare SSA, registered writeback-result, and first-input buffer aliases after retargeting; `ReanchorAliasingOutput` follows current input windows through downstream call chains (see Algorithm step 6)
- `UsedMemRefCollector` gathers still-referenced MemRef pointers after sharing
- `RemoveUnusedAllocStatements` filters out redundant `tile.alloc` statements from `SeqStmts`

**Python binding**: `python/bindings/modules/passes.cpp`

```cpp
passes.def("memory_reuse", &pass::MemoryReuse, "Memory reuse optimization");
```

**Tests**: `tests/ut/ir/transforms/test_memory_reuse.py`

- Tests non-overlapping lifetime reuse with MemRef sharing
- Tests producer-consumer reuse (last_use == def at same statement)
- Tests overlapping lifetime no-reuse
- Tests memory space separation
- Tests byte-size compatibility
- Tests cross-dtype / cross-`TileView` reuse (now permitted: BF16↔FP32, fillpad output↔input, divergent `valid_shape`)
- Tests the no-alias guard (`TestForbidOutputAlias` + `TestInplaceOps`), one case per constraint above:
  - `tile.recip` / `tile.rsqrt` / `tile.row_sum` — output must not alias input (`not_inplace_safe`)
  - `tile.sel` — output must not alias the mask / tmp (`forbid_output_alias`)
  - `tile.sels` — output never aliases mask; both A2/A3 and A5 permit tmp/output alias, while A2/A3 backend validation still rejects tmp overlap with mask/src
  - `tile.prelu` — A2/A3 output must not alias any input; A5 output may alias only the unused `tmp`
  - `tile.col_expand_mul` — output must not alias the broadcast vector
  - `tile.cast` — widening on all targets, narrowing on A2/A3, and BF16 to packed FP4 on A5 require disjoint buffers. Coverage includes views, dynamic valid shapes, loop carries, both allocation planners, and explicit overlapping physical addresses
  - a forbidden operand reached through a VIEW is still honored (physical-buffer resolution)
- Tests semantic alias chains after writeback retargeting, including view offsets, same-allocation window changes, pipeline slots, unresolved if-phis, and normalization idempotence
- Tests redundant alloc statement removal
- Tests control flow lifetime analysis (nested IfStmt in ForStmt, branch variable sharing)
