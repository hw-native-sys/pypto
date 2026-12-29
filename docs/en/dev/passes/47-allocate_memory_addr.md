# AllocateMemoryAddr Pass

Assigns real memory addresses to MemRefs backed by existing allocations.

## Overview

This pass allocates concrete memory addresses for non-DDR MemRefs. The
`tile.alloc` statements declare allocation roots and sizes, so their pointer
results and Call arguments remain unchanged; addressed MemRefs live on tile and
tensor types. The pass also resolves
`system.reserve_buffer(base=AUTO)` before PTO code generation. Address
placement is selected by `MemoryPlanner`:

- `PYPTO` uses the deterministic sequential allocator after `MemoryReuse`.
- `DSA_RP` constructs and solves capacity-constrained dynamic storage
  allocation with reuse penalties in process.
- `PTOAS` skips this pass and leaves address assignment to ptoas.

**Key responsibilities**:

- Collect unique MemRef objects from TileType variables
- Resolve `system.reserve_buffer` bases to explicit addresses per function
- Allocate aligned addresses within each independent memory space
- Under `DSA_RP`, preserve correctness constraints and minimize recognized
  costly reuse among capacity-fitting placements
- Update MemRefs in variable types and preserve call attributes such as `completion_mode` when rewriting scratch operands
- Preserve `tile.alloc` pointer declarations while updating every MemRef use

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

1. Resolve AUTO reservations and exclude their ranges from ordinary placement.
2. Collect unique MemRefs and their offsets relative to the allocation base.
3. Both planners record one byte address per allocation, keyed by the base
   `Var` identity. `PYPTO` places buffers in policy order with the required
   alignment. `DSA_RP` validates each space's solution and translates its
   local buffer IDs to allocation bases.
4. Once all spaces succeed, shared writeback gives each MemRef a fresh
   identity at `base address + relative offset`. Views keep their symbolic
   offsets and slot metadata. The IR mutator rewrites references in types,
   operands and call attributes together and sets the resolved `base` on
   `system.reserve_buffer`.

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

The only objective is the sum of active reuse penalties. The solver tries
size-ordered first fit first. Canonical greedy then considers aligned boundaries
of legal base ranges and penalty windows. Within each order it minimizes
incremental penalty and chooses the lowest address on a tie. Across complete
placements, only a strictly lower cost replaces the incumbent. Peak usage is
diagnostic only. If all attempts fail, the solver retries without penalties,
including orders generated independently of the weights. Every feasible
retry competes under the original penalties and the same tie rule.

If no constructive order fits, a backtracking search tries aligned addresses
until it finds a feasible placement, rules out every placement in a pool
(`kNoFit`), or reaches the candidate budget (`kSearchExhausted`). The default
limit is 100,000 candidates per space per solve. This fallback seeks
feasibility only. The allocator validates every selected placement before
writeback.

Pipeline intent uses a strict-then-soft policy independently in each space.

1. Run the solver with all requested pipeline separations hard.
2. On either `kNoFit` or `kSearchExhausted`, relax only separations whose
   sole reason is pipeline intent, add unit reuse penalties and solve again
   in that space. Other spaces keep their own strict constraints and results.
3. Emit the `PH-DSA-001` performance diagnostic if the selected placement
   overlaps a relaxed pair. Semantic and target-hazard separations stay hard.
   If the relaxed search also fails, the diagnostic distinguishes proven
   infeasibility of that allocation problem from budget exhaustion.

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

- Each memory space has its own address space starting from 0 unless `system.reserve_buffer` already reserved a leading window in that space
- The default policy orders MemRefs by name. The first occurrence of a base
  determines its position before `SpaceFootprint` accounts for stricter
  alignment requirements such as those of MX FP8 operands.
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
  rewrites resolved `system.reserve_buffer` bases in one traversal; `tile.alloc`
  remains a pointer-and-size declaration

**Python binding**: `python/bindings/modules/passes.cpp`

```cpp
passes.def("allocate_memory_addr", &pass::AllocateMemoryAddr,
           "Allocates real memory addresses for existing alloc operations.");
```

**Tests**:
`tests/ut/ir/transforms/test_allocate_memory_addr_pass.py`,
`tests/ut/ir/transforms/test_dsa_reuse_penalty_recognizer.py`, and
`tests/ut/cpp/dsa_reuse_penalty_solver_test.cpp`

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
- Checks paired byte costs, equal-base legality, geometry retries and the distinction between
  a proved no-fit and an exhausted search budget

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

Before writeback, `PlanWithPyPTO` checks the full footprint against the
backend limit, including unbound slots and buffers with symbolic offsets.
`DSA_RP` enforces capacity in each space's problem and checks the solution.
After writeback, the `AllocatedMemoryAddr` property verifier checks the
high-water mark (`addr + size`) of statically addressed tiles. The verifier
and `PlanWithPyPTO` share the reservation diagnostic below via `ReservedBytesNote`.

Because `system.reserve_buffer` reserves a leading window that every tile is then allocated *above*, its bytes are counted in the high-water mark but are **not** a MemRef — they are invisible in the per-tile accounting an author can inspect. When the overflowing space is the one that pays for a reserve buffer, the diagnostic therefore names that window explicitly. It is stated as the allocation **floor** (`reserved_end_by_space`, the aligned max-END tiles are placed above) rather than as "bytes the buffers occupy": an explicitly based buffer or an alignment gap makes the floor exceed the summed buffer sizes, and the floor is what the overflow was charged.

```text
Function 'qk_pv_aic': Mat buffer usage (1064960 bytes) exceeds platform limit (524288 bytes).
The first 1048576 bytes of that space are reserved by system.reserve_buffer, so tiles
are allocated above them — this is the cross-core pipe ring. Lower its depth with
optimizations=[pl.cross_core_slot(slot_num=N)] on the enclosing pl.at(...), or shrink the
tile that crosses the cube/vector boundary
```

The ring is `slot_size x slot_num` bytes, built by `BuildAutomaticPipeSetup` (`src/ir/transforms/utils/cross_core_pipe.cpp`) — `slot_size` is the FULL tile the consuming core pops, and `slot_num` defaults to `kDefaultAutoPipeSlotNum` (2, in every direction). That policy number is deliberately kept out of the message so it cannot go stale; the byte count it reports is read from the same `ResolveReserveBufferBases` result the allocator used as its floor. The ring lives in the **consuming** core's memory — Mat/L1 for V2C (`pl.aic_gather`), Vec/UB for C2V (`pl.aiv_shard`) — so the note is emitted only for the space that `GetReserveBufferMemorySpace` maps the function to. Two things are scoped deliberately: a Vec overflow in a function whose reserve buffer is in Mat gets the bare message, and the `pl.cross_core_slot` remediation is appended only when a buffer is actually one of the pipe rings. That is an **exact** name match, not a suffix test: `BuildPipeBufferName` is re-applied to this function's own kernel name (`<kernel>_aic` / `<kernel>_aiv` -> `<kernel>_v2c_slot_buffer`), because `pl.reserve_buffer` takes an arbitrary name and a hand-authored `scratch_v2c_slot_buffer` must not be pointed at a knob that cannot resize it. A hand-authored `pl.reserve_buffer` still gets its bytes attributed, but is not pointed at a knob that cannot shrink it.

The ring depth is deliberately **not** auto-capped to fit: depth is the cross-core pipelining depth, so silently shrinking it would turn a loud compile error into a quiet throughput regression.
