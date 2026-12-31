# AllocateMemoryAddr Pass

Assigns real memory addresses to MemRefs backed by existing allocations.

## Overview

This pass allocates concrete memory addresses for non-DDR MemRefs and standalone
`tile.alloc` roots (such as normalized Tile FIFO rings and reserved Mat storage).
Ordinary tile `tile.alloc` statements stay pointer-and-size declarations with
addressed MemRefs on tile and tensor types; owner `tile.alloc` roots referenced
by `initialize_pipe` or `tile.bind_reserved_mat` receive their resolved `addr`
attribute before PTO code generation. Address placement is selected by
`MemoryPlanner`:

- `PYPTO` uses the deterministic sequential allocator after `MemoryReuse`.
- `DSA_RP` constructs and solves capacity-constrained dynamic storage
  allocation with reuse penalties in process.
- `PTOAS` skips this pass and leaves address assignment to ptoas.

**Key responsibilities**:

- Collect live `tile.alloc` roots and unique MemRef objects from TileType variables
- Place movable and fixed-base (`fixed_base >= 0`) owner `tile.alloc` roots
  alongside tiles, writing back `addr` on owner roots that need explicit addresses
- Allocate aligned addresses within each independent memory space
- Under `DSA_RP`, preserve correctness constraints and minimize recognized
  costly reuse among capacity-fitting placements
- Update MemRefs in variable types and preserve call attributes such as `completion_mode` when rewriting scratch operands
- Preserve `tile.alloc` pointer identities while updating every MemRef use

**When to use**: Final memory-management pass before code generation. Under
`PYPTO` it runs after `MemoryReuse`; under `DSA_RP`, `MemoryReuse` is skipped
and this pass consumes the allocation identities from
`MaterializeSemanticAliases`.

## API

| C++ | Python | Level |
| --- | ------ | ----- |
| `pass::AllocateMemoryAddr()` | `passes.allocate_memory_addr()` | Program-level |

**Factory function**:

```cpp
Pass AllocateMemoryAddr();
```

**Python usage**:

```python
from pypto.pypto_core import passes

alloc_pass = passes.allocate_memory_addr()
program_with_addrs = alloc_pass(program)
```

Select the opt-in DSA-RP mode at compilation:

```python
from pypto.ir import compile
from pypto.pypto_core import passes

compile(program, memory_planner=passes.MemoryPlanner.DSA_RP)
```

## Algorithm

1. Collect live `tile.alloc` roots (`CollectLiveAllocRoots`) together with
   unique MemRefs and their offsets relative to each allocation base.
2. Reserve fixed-base owner roots (`fixed_base >= 0`) at their requested ranges
   in both planners (`SpaceFootprint::ReserveFixed` under `PYPTO` and
   `DsaProblem::Reserve` under `DSA_RP`), verifying alignment and non-overlap
   while leaving free space below `fixed_base` available to movable buffers.
3. Both planners record one byte address per owner allocation, keyed by the
   base `Var` identity, excluding remote (`is_remote=True`) proxies from local
   placement. `PYPTO` places movable roots and buffers in policy order via
   `SpaceFootprint` with the required alignment. `DSA_RP` models standalone
   movable owner roots as whole-function pinned buffers, validates each space's
   solution, and translates local buffer IDs to allocation bases.
4. Once all spaces succeed, shared writeback gives each MemRef a fresh
   identity at `base address + relative offset`. Views keep their symbolic
   offsets and slot metadata. The IR mutator rewrites references in types,
   operands and call attributes together and writes back the resolved `addr`
   attribute on owner `tile.alloc` roots that need explicit addresses.

### Shared on-chip storage

The pass first places local roots on each core and records the owner's
base for each `shared_id`. Both `PYPTO` and `DSA_RP` exclude remote
proxies from local placement. A second traversal applies the owner's base
plus each peer view's relative offset. This also works when both kernels
own storage for each other or the peer has no local allocations.

For example, a 1,024-byte reservation at the start of L1 leaves the first
shared Mat slot at byte 1,024 or later on **both** cores. A typed view of
the reservation keeps its own base. The verifier checks matching owners,
sizes, slot counts and address bounds that can be determined statically.
Direct sharing requires A5 and an in-tree planner.

### DSA-RP policy

The adapter builds one `DsaProblem` per allocated on-chip memory space. Each
instance owns its capacity, reserved ranges and local buffer IDs. The solver
orders and places only buffers from that space. Each post-alias allocation
identity becomes one buffer with byte size, alignment and a conservative
half-open lifetime. The problem has:

- **hard constraints** for lifetime interference, reserved ranges, semantic
  no-alias rules, target hazards, and requested pipeline-stage separation.
  Author-declared `pl.MemRef` allocations
  are also hard-separated from every other allocation in their memory space.
  A multi-slot declaration is placed as one buffer covering its full declared
  extent, while each member retains its constant or runtime-selected slot offset;
- **soft unit-weight pairs** for lifetime-compatible physical reuse that the
  built-in recognizer identifies as a cross-pipe WAR or WAW handoff; and
- a hard arena-capacity bound. Capacity and correctness are never traded for a
  lower reuse cost.

If the backend supplies no capacity for a memory space, DSA-RP starts with
the reserved prefix and adds each buffer's size plus up to `alignment - 1`
bytes of padding using saturating arithmetic. This leaves room to align each
base in any placement order. A backend-provided capacity remains a hard limit.

Recognition is conservative. It requires complete access information,
full-allocation handoff endpoints, and a verified initial write. Same-pipe,
partial-view, or uncertain cases receive no penalty. The active backend maps
each supported executable call to a hardware pipe from its operation, resolved
source/destination memory spaces, and the selected SoC's direct memory graph;
an op-specific backend hook handles routes that are not uniquely inferable.
Unsupported or ambiguous routes are skipped. The recognizer consumes that backend metadata
and does not duplicate an architecture route table, invoke ptoas, or simulate
its synchronization pass.

The explicit pair model is output-sensitive. With `B` reusable buffers, a
kernel can contain `Theta(B^2)` lifetime conflicts or candidate penalty pairs,
so recognition and solver graph construction are quadratic in the worst case.
This documented complexity exception is confined to the opt-in `DSA_RP`
planner; the default planner is unchanged.

The standalone solver also accepts two kinds of input that the current IR
adapter does not yet produce. A same-base-or-disjoint pair can share a start
address even if its sizes differ. Any staggered overlap is illegal. Other
hard constraints still apply. A weighted penalty can specify pairs of byte
windows relative to the two buffer bases. If any pair overlaps after
placement, the record contributes its weight once. Separate records add.
An empty window list selects whole-buffer overlap.

Construction enforces the model invariants. Each space starts with a positive
capacity. Insert buffers before their relations. An insertion rejects invalid
geometry, unknown endpoints, invalid byte windows or total weight overflow
without changing the problem. A well-formed problem may still be infeasible.
The solver consumes the completed instance directly.

Before placing buffers, each solve grows one set of pairwise hard conflicts,
preferring larger buffers and breaking size ties by higher conflict count,
then buffer ID. These buffers need disjoint bytes. If their total size exceeds
capacity after subtracting the union of reserved ranges, the solver returns
`kNoFit` and the buffer IDs in the conflicting set, including the buffer that
exceeded the bound. Otherwise it continues normally. This bound can
miss conflicts, alignment costs and fragmentation. A relaxed solve recomputes
the bound with its own hard constraints.

Within each solve, the only objective is the sum of active reuse penalties.
The solver tries size-ordered first fit first. Canonical greedy then considers aligned boundaries
of legal base ranges and penalty windows. Within each order it minimizes
incremental penalty and chooses the lowest address on a tie. Across complete
placements, only a strictly lower cost replaces the incumbent. Peak usage is
diagnostic only.

Each space solves for pipeline intent independently.

1. With eligible pipeline pairs, `SolveWithPipelineIntent` calls `SolveHeuristics`
   on the strict problem. A feasible placement ends the solve. A capacity proof
   (`kNoFit`) or a miss by all greedy orders (`kHeuristicMiss`) triggers one retry.
2. The retry converts **all** eligible pairs in that space into whole-buffer
   penalties. Each pair adds `relaxed_pipeline_weight` once on overlap, regardless
   of its number of owners. The C++ argument defaults to 10. Existing penalties
   and their byte windows remain in effect. Co-live buffers and separations
   required by semantics, declared storage or target correctness stay hard.
3. The retry uses `Solve` on the relaxed problem. With no eligible pairs, the
   adapter calls `Solve` directly on the strict problem. After a heuristic miss,
   `Solve` tries greedy orders without penalty guidance if soft weights exist.
   It ranks those placements under the original objective. If needed, backtracking
   tries aligned addresses until it finds a placement, proves infeasibility
   (`kNoFit`), or exhausts the default 100,000 candidate budget (`kSearchExhausted`).
4. The allocator validates the placement against the selected problem and writes
   addresses only after all spaces succeed. A failed validation raises an internal
   error immediately. When released pairs actually overlap, `PH-DSA-001` reports
   the strict capacity proof or heuristic miss, the overlapping, released and
   eligible counts, all owning group IDs, and the number of overlaps with
   independent reuse-hazard evidence.

> **Toolchain requirement:** `DSA_RP` relies on ptoas InsertSync recognizing
> physical range overlap across distinct allocation roots. Use a modern ptoas
> containing the tile-native memory planner and its cross-root local-overlap
> analysis (PTOAS PR #913 and follow-up fixes). Older releases that compare
> allocation-root identity without comparing planned physical ranges are not
> compatible with DSA-RP placements.

The model, recognizer, solver, validation, and writeback are all in-process.
`DSA_RP` exposes no problem export, placement replay, reference-placement, or
profiling interface.

### Sequential `PYPTO` policy

- Each memory space has its own address space starting from 0. Fixed-base
  `tile.alloc` roots reserve their `[fixed_base, aligned_end)` intervals in
  `SpaceFootprint`, and movable buffers fill the first aligned free interval
  (including space below a high `fixed_base`). When no fixed-base root is
  present, `SpaceFootprint` keeps a single interval `[0, ∞)` and matches a
  monotonic cursor byte-for-byte.
- The default policy orders MemRefs by name. The first occurrence of a base
  determines its position before `SpaceFootprint` accounts for stricter
  alignment requirements such as those of MX FP8 operands, cross-core Mat
  (512 B), and explicit-address Vec FIFO roots (256 B).
- DDR MemRefs are skipped (addresses managed externally)

**View MemRefs (slices) share one slot**:

MemRefs that share the same `base_` Ptr (a root allocation plus its `tile.slice` views) are co-located in a single slot sized by the largest member, since every view physically aliases its parent. Each member keeps its own relative offset within the slot: `new_addr = slot_base + member.byte_offset` (the relative offset InitMemRef computed). The root sits at `slot_base`; a view at row `k` sits at `slot_base + k * row_stride`. This matters for chains where a view's offset is not re-derived at codegen — e.g. a `tile.reshape` of a `tile.slice` does not emit `pto.subview`, so its `pto.alloc_tile addr` is read directly from this MemRef offset.

A symbolic relative offset is never dropped. Such an offset appears when a view's slice offset is a scalar Var — a constant bound inside an `if`, loop, or `pl.spmd` body, where Simplify does not substitute it, or a genuinely runtime row — as well as for a declared allocation's runtime slot index. Collapsing it onto `slot_base` would make a reshape of that slice read the parent's first rows. The pass first folds every scalar Var assigned exactly once to a constant into the offset, so a constant row yields a constant address; this is required, because the final Simplify later substitutes such a constant into the statements and deletes its binding without remapping MemRef offsets. An offset that still names a runtime value becomes the expression `slot_base + member.byte_offset`, which codegen lowers into the tile's runtime address assignment. Both planners (`PYPTO` and `DSA_RP`) build the address through `MakeAbsoluteMemRefAddress`.

Backends can override these defaults by supplying a custom `MemoryAllocatorPolicy` via `Backend::CreateMemoryAllocatorPolicy()`. See [Allocation Policy](#allocation-policy) below.

## Example

### Before (after the selected reuse analysis)

```python
# SeqStmts [
mem_vec_0: Ptr = tile.alloc(Vec, 16384)
mem_vec_1: Ptr = tile.alloc(Vec, 16384)
tile_a: Tile[[64, 64], FP32, MemRef(mem_vec_0, -1, 16384)] = tile.load(...)
tile_b: Tile[[64, 64], FP32, MemRef(mem_vec_1, -1, 16384)] = tile.add(tile_a, ...)
# ]
```

### After (addresses assigned)

```python
# SeqStmts [
mem_vec_0: Ptr = tile.alloc(Vec, 16384)  # unchanged declaration
mem_vec_1: Ptr = tile.alloc(Vec, 16384)  # unchanged declaration
tile_a: Tile[[64, 64], FP32, MemRef(mem_vec_0, 0, 16384)] = tile.load(...)
tile_b: Tile[[64, 64], FP32, MemRef(mem_vec_1, 16384, 16384)] = tile.add(tile_a, ...)
# ]
```

### Multiple Memory Spaces

```python
# Before:
mem_vec_0: Ptr = tile.alloc(Vec, 2048)
mem_left_1: Ptr = tile.alloc(Left, 2048)
mem_right_2: Ptr = tile.alloc(Right, 2048)
mem_acc_3: Ptr = tile.alloc(Acc, 2048)

# After (each space starts from addr=0):
tile_vec: Tile[..., MemRef(mem_vec_0, 0, 2048)] = ...
tile_left: Tile[..., MemRef(mem_left_1, 0, 2048)] = ...
tile_right: Tile[..., MemRef(mem_right_2, 0, 2048)] = ...
tile_acc: Tile[..., MemRef(mem_acc_3, 0, 2048)] = ...
```

## Implementation

**Header**: `include/pypto/ir/transforms/passes.h`

```cpp
Pass AllocateMemoryAddr();
```

**Implementation**: `src/ir/transforms/allocate_memory_addr_pass.cpp`

- `memref_collectors::CollectMemRefsWithSpace` collects unique MemRefs and their
  memory spaces for address assignment. During PTO codegen, `PrepareTileStorage`
  records the resulting tile storage in a `TileStoragePlan`.
- `PlanWithPyPTO` assigns sequential aligned addresses per memory space using a `MemoryAllocatorPolicy`
- `dsa_adapter::BuildDsaAllocationPlan` derives conservative lifetimes and
  mandatory separations in `src/ir/transforms/dsa/allocation_plan.cpp`
- `dsa_adapter::BuildProblems` partitions the allocation facts and reuse penalties by memory space
- `dsa::CanonicalGreedySolver` searches capacity-fitting placements and
  `dsa::ValidateSolution` independently checks the result
- `MemRefUpdateMutator` updates MemRefs in variable and expression types and
  writes resolved `addr` attributes onto owner `tile.alloc` roots that require
  explicit addresses; ordinary tile `tile.alloc` declarations stay unchanged

**Python binding**: `python/bindings/modules/passes.cpp`

```cpp
passes.def("allocate_memory_addr", &pass::AllocateMemoryAddr,
           "Allocates real memory addresses for existing alloc operations.");
```

**Tests**:
`tests/ut/ir/transforms/test_allocate_memory_addr_pass.py`,
`tests/ut/ir/transforms/test_dsa_reuse_penalty_recognizer.py`,
`tests/ut/ir/transforms/test_memory_reuse.py`,
`tests/ut/cpp/dsa_reuse_penalty_solver_test.cpp`, and
`tests/ut/cpp/dsa_pipeline_adapter_test.cpp`

- Tests address allocation with 32-byte alignment
- Tests multiple MemRef allocations
- Tests empty function (no tiles)
- Tests alloc statements are prepended to the function body's top-level `SeqStmts`
- Tests raw pointer uniqueness for MemRef deduplication
- Tests default policy behavior without a backend configured
- Tests the capacity diagnostic attributes reserved cross-core pipe bytes (see below)
- Tests DSA-RP geometry, capacity, hard constraints, penalty activation,
  deterministic canonical-greedy placement, and independent validation
- Tests exact pre-solver recognized-edge sets as well as their final placement geometry
- Checks per-space pipeline relaxation, group ownership, overlap counts and mandatory separations
- Checks paired byte costs, equal-base legality, geometry retries and the distinction between
  a capacity proof, a heuristic miss and an exhausted search budget

## Allocation Policy

The pass delegates placement decisions to a `MemoryAllocatorPolicy` interface (`include/pypto/ir/memory_allocator_policy.h`), making the allocation strategy extensible without modifying the pass itself.

### Interface

```cpp
class MemoryAllocatorPolicy {
 public:
  virtual ~MemoryAllocatorPolicy() = default;
  virtual bool ShouldAllocate(MemorySpace space) const = 0;
  virtual uint64_t AlignAddress(uint64_t addr, MemorySpace space) const = 0;
  virtual void OrderMemRefs(std::vector<MemRefPtr>& refs) const = 0;
};
```

| Method | Purpose | Default behavior |
| ------ | ------- | ---------------- |
| `ShouldAllocate` | Filter which memory spaces receive addresses | Skip DDR; allocate all on-chip spaces |
| `AlignAddress` | Align a raw address for a given space | Space-specific Cube alignment, otherwise 32 bytes |
| `OrderMemRefs` | Sort MemRefs within a space before allocation | Ascending by `MemRef::name_hint_` |

### Default policy

`DefaultMemoryAllocatorPolicy` supplies the defaults above when no backend is configured.

### Backend override

When a backend is configured (`BackendConfig::IsConfigured()`), the pass calls `Backend::CreateMemoryAllocatorPolicy()` to obtain the policy. The default `Backend` implementation returns `DefaultMemoryAllocatorPolicy`. Custom backends can override this virtual method to provide different alignment rules, ordering, or space filtering:

```cpp
class MyBackend : public Backend {
 public:
  MemoryAllocatorPolicyPtr CreateMemoryAllocatorPolicy() const override {
    return std::make_unique<MyCustomPolicy>();
  }
};
```

## Capacity verification

Both planners count every live owner `tile.alloc` root (fixed-base and movable)
even when a space has no tiles. An allocation ending exactly at the limit fits.
`PlanWithPyPTO` checks the full footprint, including private tiles, unbound
slots and symbolic offsets. `AllocateMemoryAddr` rejects oversized fixed-base
reservations before building `DSA_RP` problems. The solver enforces capacity in
each space and the allocator checks the solution.

The standalone `AllocatedMemoryAddr` verifier checks the highest static end
(`addr + size`) across owner `tile.alloc` roots and allocated tiles, verifies
alignment and non-overlap among owner roots, and validates that every
`is_remote=True` root matches a unique owner `shared_id` with identical space
and size. It reports one capacity diagnostic per overflowing space. An unknown
limit skips the capacity check.

When the overflowing space holds an explicit-address FIFO or reserved-Mat
`tile.alloc` root, those bytes are counted in the high-water mark even though
they have no static `TileType` MemRef in the per-tile accounting an author can
inspect. The diagnostic therefore attributes those reserved bytes explicitly:

```text
Function 'qk_pv_aic': Mat buffer usage (1064960 bytes) exceeds platform limit (524288 bytes).
1048576 bytes of that space are occupied by reserved cross-core tile.alloc buffers —
this is the cross-core pipe ring. Lower its depth with
optimizations=[pl.cross_core_slot(slot_num=N)] on the enclosing pl.at(...), or shrink the
tile that crosses the cube/vector boundary
```

The ring built by `BuildAutomaticPipeSetup` reserves `slot_size × local_depth`
bytes for full popped tiles. The local depth defaults to `slot_num` (default 2).
An explicit `local_slot_num` overrides it, so the diagnostic suggests reducing
`local_slot_num` while keeping the transport depth. The consumer pays for the
ring in Mat/L1 for V2C (`pl.aic_gather`) or Vec/UB for C2V (`pl.aiv_shard`).
Only the affected space gets the reservation note. The depth hint requires
an exact match with `BuildPipeBufferName` for the kernel, so a hand-authored
`scratch_v2c_slot_buffer` gets byte attribution without a depth hint.

The ring depth is deliberately **not** auto-capped to fit: depth is the cross-core pipelining depth, so silently shrinking it would turn a loud compile error into a quiet throughput regression.
