# Distributed Operators (N6)

## Overview

The N6 distributed op family gives the Python DSL direct, typed access to the
hardware's cross-rank communication primitives. Every op operates against a
**window-bound** [`DistributedTensorType`](ir/02-types.md) — a tensor whose
storage is a slice of a symmetric, per-rank communication window allocated by
`pld.alloc_window_buffer`. Verifiers in this family generally reject plain
`TensorType` (strict kind-trait matching — `As<DistributedTensorType>` does
not match a plain `TensorType`), so a non-window-bound tensor can never be fed
into a cross-rank slot by accident. **Two documented exceptions**, both matched
via `AsTensorTypeLike` and detailed under Namespacing below: `put`/`tile.put`
accept a plain `Tensor` as `src`, and `get`/`tile.get` accept one as `dst` —
TPUT/TGET only need a readable/writable *local* GM region on that side. The
window-bound side (`put.dst`, `get.src`) still requires a `DistributedTensor`.

HOST communication-domain allocations round each buffer's physical size to
64 bytes while retaining its exact logical tensor size. This satisfies the
32-byte transfer alignment and isolates distinct buffers on scalar cache
lines: a DCCI writeback while staging counts must not overwrite signal credits
concurrently delivered by a peer into a neighbouring buffer. Views within one
buffer still require their own synchronization when sharing a cache line.

There are **seventeen ops** and **five ABI enums**:

| Op | Direction | Result | Hardware |
| -- | --------- | ------ | -------- |
| `pld.tile.remote_load` | pull (read peer → local tile) | `TileType` | TLOAD |
| `pld.tile.remote_store` | push (write local tile → peer) | `Unknown` (side effect) | TSTORE |
| `pld.tensor.remote_store` | push (write local tensor-level value → peer); lowered 1:1 to `pld.tile.remote_store` | `Unknown` (side effect) | TSTORE |
| `pld.tensor.get` | pull (read peer → local GM) | `Unknown` (side effect) | TGET |
| `pld.tensor.put` | push (write local → peer) | `Unknown` (side effect) | TPUT |
| `pld.tensor.get_async` | asynchronous pull (peer → local GM) | aliases `dst` | URMA (A5); external helper + adapter |
| `pld.tensor.put_async` | asynchronous push (local → peer GM) | aliases `dst` | URMA (A5); external helper + adapter |
| `pld.tensor.allreduce` | collective reduce over window slices | `DistributedTensorType` (same as src) | composite / HOST builtin / CHIP builtin |
| `pld.tensor.barrier` | synchronise visibility of window data across ranks | `DistributedTensorType` (same as src) | builtin collective |
| `pld.tensor.broadcast` | replicate root rank's data to all ranks | `DistributedTensorType` (same as src) | builtin collective |
| `pld.tensor.reduce_scatter` | reduce and scatter chunks across ranks | `DistributedTensorType` (same as src) | builtin collective |
| `pld.tensor.allgather` | gather data from all ranks via window | `DistributedTensorType` (same as src) | builtin collective |
| `pld.tensor.all_to_all` | push-based symmetric personalized exchange — every rank pushes its per-destination chunks to every peer's window via `pld.tensor.put` (TPUT), returns window as result | `DistributedTensorType` (same as src) | composite / HOST builtin |
| `pld.tensor.all_to_all_v` | variable-size all-to-all (MPI_Alltoallv) — pushes `clamp(send_counts[dest], 0, MAX_RECV)` rows per destination into a flat 2D staging window (transfer size is the runtime row count, so padding never crosses the wire), and fills `recv_counts[src, 0]` so the receiver knows which rows are valid — the builtin kernel pulls ONE word per peer from that peer's own `send_counts` window (scalar read; no fixed-width requirement) and clamps reader-side, gated by a two-round credit barrier; the composite rail atomically resets local counts, announces readiness to all peers, then waits for each destination before publishing nonzero counts via `pld.system.notify` (AtomicAdd) and pushing payload; a final barrier completes the exchange; returns window as result (same window-as-result pattern as symmetric `all_to_all`) | `DistributedTensorType` (same as target) | composite / HOST builtin / CHIP builtin |
| `pld.system.notify` | signal a peer's slot | `Unknown` (side effect) | TNOTIFY |
| `pld.system.wait` | block on own slot | `Unknown` (side effect) | TWAIT |
| `pld.system.defer_wait` | defer this task's logical completion on a local counter | `Unknown` (side effect) | Simpler completion runtime (no PTOAS wait op) |

The seven side-effect-only ops produce [`UnknownType`](ir/02-types.md): they
exist for their cross-rank effect, not for an SSA value a consumer reads.

## Async transfer validation

See [Async transfer validation](distributed_async.md) for the supported transfer matrix, usage pattern, ABI notes and failure diagnostics.

### Explicit PUT and GET completion

| Operation | Result |
| --------- | ------ |
| `pld.system.make_session(comm_ctx, scratch=None, *, engine=pld.CommEngine.URMA)` | A peer-independent `pl.AsyncSession` for this AIV and workspace. A3 RDMA requires a `[1, 512]` UINT8 Vec scratch tile; A5 URMA uses the default engine. |
| `pld.tensor.get_async_event(dst, peer, src, *, engine=pld.CommEngine.URMA)` | `(dst, event)`; tuple element 0 aliases the local destination |
| `pld.tile.get_async(dst, peer, src, session, *, cqe_policy=None, submit_mode=None, batch_size=None)` | `(dst_after, event)`; `dst_after` aliases the local destination. URMA permits ordinary GM or any domain's window as `dst`; RDMA requires both endpoints to be registered `DistributedTensor` windows in the same RDMA-only DEVICE domain. Build the session from the source context. |
| `pld.tile.put_async(dst, peer, src, session, *, cqe_policy=None, submit_mode=None, batch_size=None)` | `(dst_after, event)`; `dst_after` aliases the remote destination window. URMA permits ordinary local GM or any domain's readable window as `src`; RDMA requires both endpoints to be registered `DistributedTensor` windows in the same RDMA-only DEVICE domain. Build the session from the destination context. |
| `pld.system.wait_event(event[, session])` | A `BOOL` success flag after waiting in the current kernel |
| `pld.system.defer_wait_event(event[, session])` | A statement handing completion to the issuing task |

RDMA supports these explicit Tile operations with `defer_wait_event` only;
in-kernel `wait_event` and URMA-specific submission controls are not supported.

PUT and GET submit dense GM views of matching shape and dtype. Each submission selects
one peer. PUT takes a remote destination window and GET takes a remote source window.
Both directions can reuse a session across peers and views of the same InCore
`DistributedTensor` parameter. Build a separate session for each distinct remote
window parameter, even when the host places both windows in the same domain.
The compiler may remove duplicate `make_session` calls for the same engine and
originating window; this does not change the one-event-per-submission
completion contract.

On A5 TMR, complete each waitable tile PUT or GET event exactly once in the same
branch and loop iteration. Both completion operations accept an optional second
argument naming the submitting session.

- `wait_event(event)` waits on the native Gather PUT or Scatter GET event in the
  current kernel and returns a success flag.
- `defer_wait_event(event)` lets Simpler register completion with the issuing task.
  Dependent tasks can use the result after that task retires.

For tensor GET, both completion operations take just the event. Support is limited to the frontend and IR.

One session can fetch from different peers. In the example below, both GET events are consumed by `defer_wait_event`, so Simpler registers their completion with the issuing task. Dependent tasks can consume both destinations after that task retires.

```python
session = pld.system.make_session(pld.system.get_comm_ctx(window))
left, first = pld.tile.get_async(left, first_peer, window, session)
right, second = pld.tile.get_async(right, second_peer, window, session)
pld.system.defer_wait_event(first)
pld.system.defer_wait_event(second, session)
```

## Namespacing: why `tile.*` vs `tensor.*` vs `system.*`

The namespace encodes the IR level the op lives at, not an arbitrary grouping:

- **`pld.tile.remote_load`** produces a *tile* (on-core SRAM region), so it is a
  sibling of `tile.load` and lives in `pld.tile`.
- **`pld.tile.remote_store`** consumes a *tile* (the symmetric write companion
  of `remote_load`), so it is a sibling of `tile.store` and lives in
  `pld.tile`.
- **`pld.tensor.remote_store`** is the same op one IR level up — it consumes a
  *tensor-level* value, so it lives in `pld.tensor` and `ConvertTensorToTileOps`
  lowers it 1:1 to `pld.tile.remote_store`. This is the `tensor.aiv_shard` /
  `tile.aiv_shard` shape (**one op, two levels, one identical argument
  surface**), and it is why the tensor-level push is a separate entry point
  rather than an overload of `pld.tensor.put`: dispatching `put` on the kind of
  its `src` would make five of its arguments (`src_offsets`, `shape`, `atomic`,
  `chunk_*`, `pipeline`) conditionally meaningless depending on how the value
  was produced upstream — a property invisible at the call site.
- **`pld.tensor.get` / `pld.tensor.put`** read and write *tensor* (GM) operands
  on both sides. The window-bound side is the one the peer needs a slot for
  (`get.src`, `put.dst`); the local side (`get.dst`, `put.src`) also accepts a
  plain `Tensor`, so kernels can TGET into / TPUT from host-backed tensors
  without staging through a window buffer. The VEC staging tile they bounce
  through is materialised by `ConvertTensorToTileOps` as an internal
  `pld.tile.get` / `pld.tile.put`, never on the DSL surface. Both are therefore
  siblings of `pld.tensor.alloc_window_buffer` / `pld.tensor.window`, **not** of
  the tile-producing `remote_load`.
- **`pld.system.notify` / `pld.system.wait` / `pld.system.defer_wait`** drive
  the per-rank signal slot — pure control-plane synchronisation with no data
  operand — so they live in `pld.system`. `wait` blocks and later resumes its
  kernel; `defer_wait` returns and transfers readiness to the scheduler TaskId.

## Core placement in a mixed kernel

`ExpandMixedKernel` splits a mixed InCore function into an AIC and an AIV
function using `core_affinity::ClassifyCallAffinity`. Statements that classify
`SHARED` are **duplicated onto both lanes**, so every distributed op has to be
explicit about two independent questions: *which* core may run it, and *how many
times* it may run.

| Op | Affinity | Why |
| -- | -------- | --- |
| `pld.tile.put` / `pld.tensor.put`, `pld.tile.get` / `pld.tensor.get` | `VECTOR` (declared) | TPUT/TGET stream GM → UB → remote GM through a VEC staging tile; ptoas enforces it (`verifyCommStagingTileLike` requires `AddressSpace::VEC`). The tile forms would classify VECTOR incidentally via their staging-tile operand; the tensor forms have no tile operand and would otherwise be duplicated onto the cube lane |
| `pld.tile.remote_store` | derived: VECTOR | Inherits VECTOR from its source tile operand via the first-tile-argument rule |
| `pld.tile.remote_load` | `SHARED` (**known gap**) | Its tile is the *result*, not an argument, and it declares no memory spec — so both memory rules miss it and it reaches the `SHARED` fallback, which `ExpandMixedKernel` replicates onto both lanes. Benign today: the cube copy produces a `Vec` tile no cube statement consumes, so DCE removes it. Not fixed by declaring VECTOR (a false ISA claim — the destination could be a cube-side buffer) nor by classifying from the result tile: `LowerAutoVectorSplit` treats a VECTOR-affine leaf as "halve this", and the halving path has no rewrite for the op's `offsets` / `shape` tuples. A real fix teaches the halving path about the op |
| `pld.system.notify` / `pld.system.wait` | `SHARED` (deliberately undeclared) | Their pto-isa implementations are pure scalar/GM (`st_atomic`, `dcci`, `dsb`) and ptoas imposes no core or section constraint — pto-isa's own cube-built `allgather_gemm_compute_kernel.cpp` calls TWAIT. Declaring VECTOR here would be a false claim about the ISA |

`pld.system.notify` additionally carries the registry's `set_no_duplicate()`
flag — for **both** `NotifyOp` forms. The hazard on the cube lane is not
double-counting but **premature release from the wrong lane**: the AIC copy can
publish the signal before the AIV lane's TPUT has landed the data that signal
releases, so the peer reads stale bytes. A `NotifyOp::kSet` fires that race
exactly as readily as an atomic-add.

`pld.system.wait` is deliberately left unmarked, and not because TWAIT is
idempotent: it *blocks*, and its presence on the cube lane is load-bearing —
pinning it to the vector lane would let the matmul race past the peer data it
waits on.

The flag is orthogonal to affinity (it constrains replication, not placement).
`ExpandMixedKernel` applies it when consuming `pl.split_aiv` regions, pinning
a region's core-agnostic no-duplicate calls to the AIV lane. Software-pipeline
analysis also treats these calls as non-replicable; see
`docs/en/dev/ir/05-operators.md` and
`docs/en/dev/passes/26-expand_mixed_kernel.md`.

**Comm ops written outside every region are still duplicated onto both lanes,
and nothing diagnoses it.** Putting the comm phase in a `pl.split_aiv` region is
the author's job; see `docs/en/user/language/04-scopes.md`.

## ABI enums (`include/pypto/ir/comm.h`)

The enum values form an append-only ABI. IR stores the integer values in op kwargs.
Async transfers and allgather share the `CommEngine` enum for their `engine` kwargs.

```cpp
enum class NotifyOp : int { kAtomicAdd = 0, kSet = 1 };   // pld.system.notify
enum class WaitCmp  : int { kEq = 0,        kGe = 1 };     // pld.system.wait / defer_wait
enum class AtomicType : int { kNone = 0,    kAdd = 1 };    // pld.tensor.put, remote_store
enum class ReduceOp : int { kSum = 0, kMax = 1, kMin = 2, kProd = 3 };  // pld.tensor.allreduce
enum class CommEngine : int { kDefault = 0, kURMA = 1, kCCU_SCHED = 2, kCCU_MS = 3 };
```

| Enum | Variant | Meaning |
| ---- | ------- | ------- |
| `NotifyOp` | `kAtomicAdd` | atomically add `value` into the peer's signal slot |
| `NotifyOp` | `kSet` | non-atomic store of `value` into the peer's signal slot |
| `WaitCmp` | `kEq` | block until `*signal_slot == expected` |
| `WaitCmp` | `kGe` | wait, or defer task completion, until `*signal_slot >= expected` |
| `AtomicType` | `kNone` | plain remote store — overwrite the peer's dst slice |
| `AtomicType` | `kAdd` | atomically add the source data into the peer's dst slice |
| `ReduceOp` | `kSum` | sum-reduce every participating rank's window slice |
| `ReduceOp` | `kMax` | max-reduce every participating rank's window slice |
| `ReduceOp` | `kMin` | min-reduce every participating rank's window slice |
| `ReduceOp` | `kProd` | product-reduce every participating rank's window slice |
| `CommEngine` | `kURMA` | URMA asynchronous transfer engine |
| `CommEngine` | `kDefault` | Default collective lowering |
| `CommEngine` | `kCCU_SCHED` | CCU AllGather with direct writes to peer HBM |
| `CommEngine` | `kCCU_MS` | CCU AllGather staged through CCU MS |

The DSL exposes all five enums under `pld`. The C++ type deducer validates the stored integers.

## Barrier-signal protocol

Every `pld.tensor.*` collective (`allreduce`, `barrier`, `broadcast`,
`reduce_scatter`, `allgather`, `all_to_all`, `all_to_all_v`) synchronises through one shared,
**self-clearing credit barrier** built from `pld.system.notify` /
`pld.system.wait`. `all_to_all_v` uses the
**two-round** variant described at the end of this section:

```text
Body:      barrier(1); barrier(2); ...; barrier(N)   # g counted within this
                                                      # call only
  barrier(g):
    for peer != my_rank: notify(signal, peer, <my cell>, 1, op=AtomicAdd)
    for src  != my_rank: wait  (signal, <src cell>, g,   cmp=Ge)

Epilogue:  for src != my_rank:
               notify(signal, my_rank, <src cell>, -N, op=AtomicAdd)
```

`AtomicAdd` turns each cell into a credit counter: every notify is a
producer's `+1`, and the epilogue is the sole consumer's `-N`. Atomic
subtraction retires this call's credits while preserving early next-call
credits. The signal is all-zero after every rank retires this call only if
no next-call credits have arrived; generation `g` restarts at 1 without a
cross-call ledger. InCore `all_to_all_v` splits readiness announcements from
on-demand destination waits, so a zero-row edge lets a fast peer post both
next-call credits before a slow rank retires its current two. A cell may
reach 4; `AtomicAdd(-2)` preserves both early credits.

`Ge` (not `Eq`) is load-bearing: a fast peer can advance a cell past the value
the waiting rank is looking for before that rank ever polls it, so an
equality wait would never unblock. For the same reason `Set` must never be
mixed with `AtomicAdd` on the same cells — a set could clobber an already
advanced counter.

`N` (the credit total the epilogue subtracts) may be a **runtime scalar** —
`pld.system.notify`'s `value` only requires `ScalarType` — so a mesh
allreduce's per-chunk credit count does not need to be known at compile time.

`all_to_all_v` uses a **two-round** variant on both builtin and InCore
composite rails. The builtin protects the counts lifetime and receive-window
reuse across calls with Barrier A (`+1` / wait `Ge(1)`) before the count pull
and Barrier B (`+1` / wait `Ge(2)`) after the payload push. The InCore rail
atomically resets its own receive counts and announces readiness to every
peer. It then waits for each non-self destination at `Ge(1)` before publishing
a nonzero clamped count and pushing that destination's payload; it does not
wait for all destinations before starting the first send. Zero-row counts
remain zero from the receiver reset, without a publication. Barrier B
(`Ge(2)`) completes the exchange. Both rails subtract 2 per local slot in a
single `AtomicAdd(-2)` epilogue — never a signal reset, so an early credit
from the next invocation is preserved. The signal is reusable across
sequential calls.

**Constraints:**

| Constraint | Why |
| ---------- | --- |
| One signal must not be shared between mesh (`[NR, 1]`) and ring (`[2*(NR-1), NR]`) allreduce | Mesh addresses `[rank, 0]`; ring addresses `[row, rank]` — a shape mismatch, checked at lowering time |
| A call aborted mid-flight (error / timeout) leaves the signal non-zero | After outstanding work has stopped, recreate the domain before reusing the signal |

Because the protocol is call-local, InCore collectives support rank-uniform
`for` / `while` / `if` — each call is a closed cycle, so the same compile-time
`expected` values are reused every iteration. Rank-divergent control flow
deadlocks, surfaced by `TWAIT`'s spin-count assert.
For `all_to_all_v`, loop support is InCore-only: HOST orchestrators still
reject `for` / `while` calls because loop-carried comm-domain window lifetime
management is not modeled.

## Op reference

### `pld.tile.remote_load` (TLOAD)

```text
pld.tile.remote_load(target, peer, offsets, shape[, valid_shape])
    -> TileType(shape, target.dtype)
```

Reads a region of the `peer` rank's slice of a window-bound `DistributedTensor`
into a local tile. Mirrors `tile.load` at the IR level (positional `offsets` /
`shape` tuples, `TileType` result) but the source is a *remote* slice — the
address translation is realised at codegen by inline peer-offset arithmetic
over the `CommContext` + `addptr` + `make_tensor_view`.

`valid_shape` is optional. With or without it, type inference intersects the
requested window with the source tensor's effective valid region and checks
provable physical bounds. When present, `shape` remains the physical UB tile
allocation while `valid_shape` additionally limits the remote partition and
the tile's valid extent. This is the fixed-width ragged-tail form used by
chunked collectives.

Every symbolic source or requested valid extent that survives inference must
be runtime-bound by a kernel scalar, loop variable, or physical tensor-shape
parameter. A symbol that appears only in type metadata is rejected during PTO
codegen.

Verifier: `target` must be `DistributedTensorType`; `peer` must be a
`ScalarType` rank index; `offsets` / `shape` / optional `valid_shape` must each
be a `MakeTuple` whose rank equals `target.shape.size()`.

DSL (`python/pypto/language/distributed/op/tile_ops.py`) accepts positional or
keyword arguments; the IR op keeps them positional, matching `tile.load`.

### `pld.tile.remote_store` / `pld.tensor.remote_store` (TSTORE)

```text
pld.tile.remote_store(src_tile, target, peer, offsets, *, atomic: int = 0) -> Unknown
pld.tensor.remote_store(src, target, peer, offsets, *, atomic: int = 0) -> Unknown
```

Writes a local value into a region of the `peer` rank's slice of a window-bound
`DistributedTensor`. Mirrors `tile.store` at the IR level (positional `offsets`
tuple, optional `atomic` attr, side-effect-only return) but the destination is a
*remote* slice — address translation happens at codegen via inline peer-offset
arithmetic over the `CommContext` + `addptr` + `make_tensor_view`.

The two forms differ **only** in the IR level of `src`; `pld.remote_store`
dispatches on the operand, so user code reads the same at either level.

Verifier (both forms):

| Rule | Note |
| ---- | ---- |
| `target` is `DistributedTensorType`, `peer` a `ScalarType` rank index | |
| `offsets` is a `MakeTuple` of rank `target.shape.size()` | |
| `src.dtype == target.dtype`, `target` rank ≥ 2 | |
| `src` is 2-D, or N-D with every leading dim 1 | the deducer runs *before* `FlattenTileNdTo2D` collapses N-D tiles; a leading extent > 1 would fold into the row count and overrun the target |
| the pushed region fits inside `target` at `offsets` (static dims only) | `remote_store` has no transfer `shape` to clamp against — the extent comes from `src`, so without this an oversized push silently overwrote the peer's neighbouring region |
| `src` is `TileType` (tile form) / `TensorType` (tensor form) | each diagnostic names the sibling entry point, so the author lands on the one for their level |

Lowering (tensor form): `ConvertTensorToTileOps` rewrites it 1:1 to the tile
form via `RegisterSimple`. Its `InputSpaceReq{Vec}` makes the op *total* on its
argument surface — `BridgeInputSpaces` only rewrites `TensorType` operands, so a
computed value (already a tile) passes straight through keeping its space, while
a GM-resident `src` is auto-bridged with a natural `tile.load` into Vec.

Codegen: the tile is 2-D (height × width) after the tile pipeline; the emitted
`pto.partition_view` has `target`'s rank with the leading `(target.rank - 2)`
dims set to size 1 (matching `notify`'s `one_dims(rank, "1")`). A 2-D push
therefore lands on the inner two dims of any N-D peer slice (N ≥ 2) without the
caller reshaping — and guards the older codegen that emitted a fixed-2D
`partition_view` regardless of target rank.

`atomic = AtomicType.kAdd` appends `{atomicType = #pto<atomic_type atomic_add>}`
to the `pto.tstore`, making the push a **combine** (`peer_region += src`) — the
cross-rank twin of `tile.store`'s split-K accumulation, and what an all-to-all
combine needs. Emitted only for `kAdd`, so plain pushes stay byte-identical.
`kAdd` requires an fp32/bf16/fp16/int32/int16/int8 dtype -- the same hardware
allow-list `tile.store` enforces -- and bf16 carries the same Ascend910-only
restriction on top.

`pld.tensor.put` (TPUT) has **no** tile-source form — its staging tile is a
bounce buffer, not a data source. Pushing a computed value is `remote_store`'s
job; pushing a bulk GM region that need not fit on-core is `put`'s.

DSL (`python/pypto/language/distributed/op/tile_ops.py`,
`.../tensor_ops.py`) exposes `target` / `peer` / `offsets` as
positional-or-keyword for readability and round-tripping; the IR ops keep them
positional, matching `tile.store`.

### `pld.tensor.put` (TPUT)

```text
pld.tensor.put(dst, peer, src, *, atomic: int,
               chunk_rows: int = 0, chunk_cols: int = 0, pipeline: bool = False) -> Unknown
pld.tensor.put(dst, peer, src, dst_offsets, src_offsets, shape,
               *, atomic: int, chunk_rows: int = 0, chunk_cols: int = 0, pipeline: bool = False) -> Unknown
```

Synchronously writes local `src` data into the `peer` rank's slice of the
window-bound `dst`. `dst` is a GM-level `DistributedTensor` view; `src` may be
either a `DistributedTensor` view *or* a plain `Tensor` — TPUT only requires a
readable local GM region on the source side, so kernels can push directly from
host-backed inputs without first staging through a window buffer. The VEC
staging tile is materialised by `ConvertTensorToTileOps` as an internal
`tile.create + pld.tile.put`, so it flows through PyPTO's memory allocator and
never appears on the DSL surface.

With no offsets/shape this writes the full local `src` slice to the full peer
`dst` slice. Supplying `dst_offsets`, `src_offsets`, and `shape` narrows the
transfer to matching subregions; all three must be provided together.

**Staging-tile chunking.** By default the staging tile spans the whole
flattened transfer `[rows, cols]` extent (`rows` = product of the leading dims,
`cols` = the innermost dim), so a transfer must fit in UB. The optional
`chunk_rows` / `chunk_cols` attrs (`0` = full) shrink the staging tile to a
sub-tile of that extent; the codegen keeps the `pto.comm.tput` partition views
at the **full** transfer extent and pto-isa TPUT 2-D-slides the transfer through
the smaller stage. This lets a single `put` move data larger than UB without the
caller writing an explicit chunk loop. Oversized chunk values are clamped to the
transfer extent.

**Double-buffering (`pipeline`).** Setting `pipeline=True`
makes `ConvertTensorToTileOps` materialise **two** identical VEC staging tiles
(`tput_stage_ping` / `tput_stage_pong`) and thread both into `pld.tile.put` as a
second `stage` operand. The codegen then emits the ping-pong form
`pto.comm.tput(dst_pv, src_pv, buf(%ping, %pong) : …)`, which PTOAS routes to
pto-isa's double-buffered `TPUT` overload — it overlaps the TLOAD of the next
chunk with the TSTORE of the previous one across the two tiles. Because the
benefit only exists when the transfer is chunked into more than one piece,
`pipeline` **requires both `chunk_rows` and `chunk_cols` to be set** (the deducer
and the DSL both reject `pipeline` without a full chunk). The two tiles are
distinct `tile.create` allocations, so the memory allocator gives them
non-overlapping UB addresses (pto-isa's ping/pong requirement).

**Dynamic transfer extent.** The transfer may be **dynamic** — either the
subregion `shape` (a runtime sub-extent of the window) or the `dst` / `src`
window (`DistributedTensorType`) dims themselves, for a full-slice transfer.
pto-isa reads the extent from the partition views at runtime, so the codegen
emits a dynamic partition view (`<?x…>`) and chunks it. A dynamic flattened
transfer dim must be bounded by the corresponding static chunk, because the VEC
staging tile is statically allocated: a dynamic innermost dim requires
`chunk_cols`, a dynamic leading dim requires `chunk_rows`. For a full-slice
transfer the `dst` and `src` dims must match — by value when static, structurally
when dynamic.

Verifier: `dst` must be `DistributedTensorType`; `src` must be either
`TensorType` or `DistributedTensorType` (matched via `AsTensorTypeLike`);
`peer` must be a `ScalarType`; `dst` and `src` must share element type, rank,
and **positive** dimensions (positivity checked on static dims; dynamic dims are
allowed and bounded by the chunk). Full-slice `put` requires matching `dst` /
`src` shape; subregion `put` allows different full slice extents as long as the
explicit transfer region is in bounds (checked on static dims). Any dynamic
transfer dim requires a matching static chunk (see above). `atomic` selects
overwrite vs atomic-add (see `AtomicType`). `atomic=Add` additionally requires a
`FP32/BF16/FP16/INT32/INT16/INT8` destination (the hardware atomic-add dtypes,
since TPUT lands its chunks through the same store pipe as `tile.store`); a
`BF16` destination is further restricted to the Ascend910 (A2/A3) profile by the
`AtomicAddDtypeValid` property verifier. The lowered `pld.tile.put` verifier
requires the staging tile to **fit within** the flattened transfer in both
**static** dims (it may be smaller — a chunk — but never larger; dynamic dims
are bounded by the chunk at runtime).

### `pld.tensor.get` (TGET)

```text
pld.tensor.get(dst, peer, src, *, chunk_rows: int = 0, chunk_cols: int = 0, pipeline: bool = False) -> Unknown
pld.tensor.get(dst, peer, src, dst_offsets, src_offsets, shape,
               *, chunk_rows: int = 0, chunk_cols: int = 0, pipeline: bool = False) -> Unknown
```

Synchronously reads the `peer` rank's slice of the window-bound `src` into the
local `dst`. `dst` may be a window-bound `DistributedTensor` or a plain
`Tensor`; `src` must be a window-bound `DistributedTensor`. The VEC staging
tile is materialised by `ConvertTensorToTileOps` as an internal
`tile.create + pld.tile.get`, so it flows through PyPTO's memory allocator and
never appears on the DSL surface.

With no offsets/shape this reads the full peer `src` slice into the full local
`dst` slice. Supplying `dst_offsets`, `src_offsets`, and `shape` narrows the
transfer to matching subregions; all three must be provided together. The
optional `chunk_rows` / `chunk_cols` attrs (`0` = full) shrink the staging tile
to a sub-tile of the flattened transfer extent so pto-isa TGET auto-chunks the
full transfer through it — same contract as `put` above, including a **dynamic
transfer** (the subregion `shape` or the full-slice `dst` / `src` window dims)
bounded by a matching static chunk (dynamic innermost needs `chunk_cols`,
dynamic leading needs `chunk_rows`). Setting `pipeline=True`
double-buffers the chunked read through two staging tiles
(`tget_stage_ping` / `tget_stage_pong`), emitting
`pto.comm.tget(…, buf(%ping, %pong) : …)` for pto-isa's ping-pong `TGET`
overload — same contract as `put`, and likewise **requires both `chunk_rows` and
`chunk_cols`**.

Verifier: `dst` must be either `TensorType` or `DistributedTensorType` (matched
via `AsTensorTypeLike`); `src` must be `DistributedTensorType`; `peer` must be a
`ScalarType`; `dst` and `src` must share element type, rank, and **positive**
dimensions (positivity checked on static dims; dynamic dims allowed, bounded by
the chunk). Full-slice `get` requires matching `dst` / `src` shape; subregion
`get` allows different full slice extents as long as the explicit transfer
region is in bounds (checked on static dims); any dynamic transfer dim requires
a matching static chunk. Besides `chunk_rows` / `chunk_cols`, `get` accepts no
keyword attributes.

### `pld.tensor.all_to_all_v`

```text
pld.tensor.all_to_all_v(
    input, target, signal, send_counts, recv_counts, *, core_num: int | Scalar[INDEX] = 1
) -> DistributedTensorType(target)
```

Variable-size all-to-all (MPI_Alltoallv). Flat 2D layouts:

- `input` — Tensor or DistributedTensor `[NR*MAX_RECV, SIZE]`
- `target` — DistributedTensor `[NR*MAX_RECV, SIZE]` (window-as-result)
- `signal` — DistributedTensor INT32 `[NR, S]` (credit-based two-round barrier;
reusable across consecutive calls — zero-init once, never reset). Any positive
compile-time `S` is accepted. `S` is the per-block lane count of the block-aware
barrier (RFC #2521 K2): each admitted block owns the private lane
`peer * S + block_idx`, so the barrier supports any launch width up to `S`.
Counts never ride the signal — they are pulled from the `send_counts` windows —
so no lane is reserved for them
- `send_counts` — INT32 `[NR]` or `[NR, 1]` (runtime rows per dest). On the
HOST/CHIP builtin rails it must be a window-bound `DistributedTensor` (each
peer reads this rank's entry through `CommRemotePtr`); a plain `Tensor` is
accepted only on the InCore composite rail
- `recv_counts` — DistributedTensor INT32 `[NR, 1]` (InOut recvcounts)

`input` and `target` are addressed by flat element arithmetic, so both must be
packed row-major views and must be two distinct buffers. Supported payload
dtypes on the HOST and CHIP builtin rails are **FP32 and INT8** (INT8 is the
RFC #2521 A1 canonical benchmark dtype). A statically provable
violation — a non-ND layout, a stride vector that is not the packed one, a
`valid_shape` narrower than the shape, or the same operand in both roles — is
rejected by the type deducer. Two *distinct* `pld.window()` views of one
allocation are **not**: the deducer runs when the Call is built, before
`DistributedTensorType::window_buffer_` is bound. Only the HOST rail rejects
those, by resolving each operand back to its `WindowBuffer` (see below); on the
InCore and CHIP rails the operands arrive as function parameters with no such
provenance, so distinctness is the caller's obligation.

On the managed CHIP/L2 rail, an operand built in the orchestration must be
provably row-major, or `LowerL2TensorCollectives` rejects it (see the
[pass reference](passes/44-lower_l2_tensor_collectives.md#current-limitations)
for what is proven and why). As a backstop, orchestration codegen emits one
`is_contiguous` check per operand ahead of its `rt_submit_aiv_task`.
The first non-contiguous operand latches `SIMPLER_ERROR_INVALID_ARGS` naming it
(`__builtin_all_to_all_v__fp32: signal must be a contiguous row-major view`),
and the runtime then drops the submit. A non-zero view offset is fine — the
kernel adds `start_offset` — only a non-row-major stride vector is rejected.

`MAX_RECV = target.shape[0] // NR`. Lowering reads `send_counts[dest]` at
runtime, clamps it to `[0, MAX_RECV]`, and fills the receive-side count vector
`recv_counts[src, 0]`. The builtin kernel (HOST and managed CHIP/L2 rails) does
this by **pulling**: each rank stages its own send vector into its `send_counts`
window, and after Barrier A every rank reads the ONE word it needs from each
peer's window with a scalar non-cacheable read — no bulk transfer and no
fixed-width buffer requirement; the `[NR]` INT32 vector is all the window must
hold — then clamps the raw value reader-side (`recv_counts[src, 0] =
clamp(send_counts_of[src][my_rank], 0, MAX_RECV)`). The exchange is gated by a
**two-round credit barrier**: Barrier A (before the pull) certifies every rank
staged its counts and finished consuming the previous invocation's receive
window; Barrier B (after the push) certifies every peer read this rank's counts
and pushed before it returns. The InCore composite rail atomically resets its
own receive counts and announces readiness to all peers. For each non-self
destination it waits for that destination's readiness before publishing a
positive clamped count into `recv_counts[my_rank, 0]` via `pld.system.notify`
(AtomicAdd) and pushing payload. A zero-row destination keeps the receiver's
reset value without a count publication or payload transfer. A final `Ge(2)`
barrier completes the exchange. Both reset and publication use
atomics: scalar stores would flush an entire cache line and could overwrite a
neighboring count or signal. The push transfers exactly that many rows — the
transfer shape is the runtime `[rows, SIZE]`, not the compile-time capacity —
so padding rows never cross the wire. After the call the receiver uses
`recv_counts[src, 0]` to identify the valid rows; the remainder of its capacity
slot is never written at all. Window memory is not *guaranteed* zeroed and can
carry over within a process, so those untouched bytes are undefined.

> [!WARNING]
> **Trim to `recv_counts` before doing arithmetic over the capacity block.**
> The untouched tail is *uninitialised*, so it can decode as **NaN or Inf** —
> not merely as a wrong-but-finite value. This is a change in kind, not just in
> value: the previous full-capacity push left the sender's surplus rows there,
> which were always finite FP32. Code that reduces or otherwise computes across
> the dense `[NR*MAX_RECV, SIZE]` block and masks by `recv_counts` *afterwards*
> — the natural MoE-dispatch shape — was correct before and will now propagate
> NaN into otherwise-valid rows. Mask first, then compute.

The clamp is two-sided, and the lower bound is load-bearing in two places: it
keeps a negative `send_counts` from becoming a negative transfer extent, and —
because the published count is that same clamped value — a negative
`send_counts[dest]` now publishes `recv_counts = 0` rather than the negative
number itself. Both rails changed together, so they remain bit-for-bit
identical on a negative input.

On the InCore path this is a `pld.tile.put` whose transfer shape is the runtime
count, fed through a static `[1, SIZE]` staging tile that the TPUT engine
auto-chunks; PTOAS accepts dynamic partition-view dims on `pto.comm.tput`
(`TPutOp::verify` passes `AllowDynamicPartitionView`), and no `chunk_rows` attr
is needed because the staging tile is explicit. On the HOST path the kernel
derives `MAX_RECV` at entry from the runtime rank count
(`target.shape[0] / nranks`), so it is always consistent with the devices
actually running. Both rails apply the identical two-sided clamp and the same
`[rows, SIZE]` extent, keeping them bit-for-bit identical on the wire.

**InCore composite** (`LowerCompositeOps`): the primitive above, decomposed
into `pld.tile.put` + `pld.system.notify`/`wait` inside a chip kernel.

`core_num` is the requested AIV block limit `L`. **For each exchange, all participating ranks
must pass the same positive value of `L`.** The value can change between exchanges.
Given the target domain's rank count `P`, the admitted block count `B` is `L` when
`L < P`, and otherwise the largest multiple of `P` that does not exceed `L`.
It is a genuine dynamic argument (`int | Scalar[INDEX]`, mirroring
`pld.tensor.remote_store`'s `peer` parameter), so one compiled binary serves any
`L` without recompilation: neither `L` nor `B` enters the builtin variant name.

On the HOST rail (RFC #2521 K2) that mapping is applied at the materialised
entry, which is the single `L -> B` site: the entry derives `B` from the rank
count and `core_num`, rejects a signal narrower than `B` with an explicit
runtime argument error **before** submitting the AIV task, and launches exactly
`B` blocks with `require_sync_start`. The block-aware signal lanes above are
what make `B > 1` correct. The entry also reports the three quantities §13.3
names to DFX — one `LOG_TIMING` line per call carrying `requested_core_num=L
launched_core_num=B active_lanes=min(B, stride) lanes_per_peer=K` (`0` in the
`B < NR` stride regime) plus the rank count, at the default log threshold — so
the launch width is observable from
the device log alone instead of being inferred from the data path.

The shared HOST/CHIP builtin uses two 32-KiB UB staging buffers per AIV
(64 KiB total, independent of payload dtype). Large transfers use TPUT
ping-pong buffering to overlap the next chunk's load with the previous
chunk's store. Small transfers that fit in one buffer take the single-transfer
path; valid columns limit both buffers to the actual payload or tail extent,
so unused capacity is never transferred.

The admitted blocks **partition the work** (RFC #2521 K3):

- `B >= NR` — peer × length: `K = B / NR` lanes per peer, block `idx` owns
  `(peer, lane) = (idx / K, idx % K)`. Each lane pushes one **contiguous**
  sub-range of that peer's valid payload (split with `ceil`; interior
  boundaries rounded up to 32 bytes per the RFC's `SplitAligned`, so every
  lane's `TPUT` starts 32-byte aligned and only the final tail may be ragged —
  never interleaved by chunk), so `K = 1` degenerates to the previous
  whole-range push and the wire shape (`[rows, SIZE]` flat TPUTs) is unchanged.
- `B < NR` — multi-peer-per-core: block `idx` owns peers `idx, idx + B,
  idx + 2B, …`, pushing each peer's full range.

Counts remain a pull with the same two-sided clamp, but the pull is owned by
one block per rank: `recv_counts` is `NR` adjacent `int32` words — one or more
64-byte cache lines — and a `dcci` write-back flushes the whole line, so
partitioning the counts writes across blocks would let one block's write-back
clobber a neighbour's fresh word in the same line. The barriers, credits and
the kernel ABI are
unchanged; the per-lane completion surface stays the `AtomicAdd(-2)`
self-clearing credit lanes.

The InCore composite rail rejects any `core_num` other than a compile-time `1`,
naming the CHIP rail in the diagnostic. The CHIP/L2 rail (below) accepts either
form. The CHIP orchestration computes `B = CalAllToAllVBlocks(P, L)` with `P = signal.shape[0]`. The signal view must have exactly one row per rank in the target domain.
Literal limits fold during lowering; dynamic limits are evaluated before submit.
See
[`44-lower_l2_tensor_collectives.md`](passes/44-lower_l2_tensor_collectives.md).

**CHIP builtin** (`LowerL2TensorCollectives`): the same call written one level
down, in a CHIP `Orchestration` body rather than in `host_orch`. It is rewritten
into a call to a synthesized AIV kernel rendered from the *same* builtin
template the HOST rail uses, so the wire behaviour is identical and only the
dispatch structure differs: the collective becomes one AIV task of the caller's
own pipeline — no per-device fan-out, no nested L2 dispatch — ordered against
the surrounding compute by ordinary TensorMap dependencies. See
[`44-lower_l2_tensor_collectives.md`](passes/44-lower_l2_tensor_collectives.md).

**HOST builtin** (`LowerHostTensorCollectives`): the same 5-arg call, made
from a `host_orch` function, lowers per-device to `builtin.tensor.all_to_all_v`
— an in-kernel-TPUT AIV builtin following the same pattern as
`builtin.tensor.all_to_all`. `input` and `send_counts` must both be
window-bound `DistributedTensor`s at this layer (narrower than the composite's
`AsTensorTypeLike`, forced by the HOST dispatch codegen, which only supports
window-bound or tile args) — all five operands (`input`, `target`, `signal`,
`send_counts`, `recv_counts`) must resolve to pairwise-distinct window
allocations (aliasing any pair is a cross-process race: data-vs-data is a TPUT
overwrite, data-vs-control is a notify/count write racing a kernel read,
control-vs-control is a notify racing a count publish). The kernel derives
`MAX_RECV` at entry as `target.shape[0] / nranks` (the runtime comm-domain
size), so the block layout is always consistent with the devices actually
running — no exact `signal.shape[0]` == device-count requirement and no
per-`MAX_RECV` variant mangling. Not supported inside a `for`/`while` loop in
`host_orch` yet — `MaterializeCommDomainScopes` rejects it because loop-carried
comm-domain window lifetime management is not modeled. The credit barrier is
reusable across sequential calls, and InCore calls support rank-uniform loops.

### `pld.tensor.allreduce`

```text
pld.tensor.allreduce(src, *, op: ReduceOp = ReduceOp.Sum, mode: str = "mesh", core_num: int = 1) -> DistributedTensorType(src)
pld.tensor.allreduce(src, signal, *, op: ReduceOp = ReduceOp.Sum, mode: str = "mesh", core_num: int | Scalar[INT16] = 1) -> DistributedTensorType(src)
```

Reduces every participating rank's window-bound `src` slice in place and returns
the same type as `src`. The following chunking rules describe InCore lowering.

Fully-valid packed mesh targets are viewed as one logical `[1, N]` stream and
processed in UB chunks of at most 16 KiB. A statically known `N` smaller than
that budget shrinks the physical chunk to the smallest 32-byte-aligned width
that covers `N`; larger or dynamic inputs retain the maximum width. The last
chunk keeps its selected physical width
but carries `valid_shape=[1, min(chunk, N-offset)]`, so arbitrary element counts
neither read nor store past the end.

For mesh lowering, a partial `TensorView.valid_shape` is preserved for packed ND
targets when its valid box can be represented by collapsing the leading dimensions
to one 2D rectangle and a statically bounded physical tile fits within one 16-KiB
chunk. A symbolic valid extent falls back to the source's physical rectangle when
that rectangle fits the budget. Oversized partial rectangles,
strided targets, DN partial views, and non-representable partial boxes are rejected
explicitly.

Any symbolic target or partial-valid extent that survives lowering must be
runtime-bound by a kernel scalar, loop variable, or physical tensor-shape
parameter; a type-metadata-only symbol is rejected during PTO codegen. A fully
dynamic physical target dimension is bound from that tensor parameter.

- **`"mesh"` (default)** — direct all-to-all exchange with O(P) HCCL windows.
  Signal shape `[NR, 1]` (one cell per rank). A ready barrier (generation 1)
  precedes the chunk loop. Each chunk performs `remote_load+accumulate`, then
  a barrier on its own call-local generation before store-back, preventing
  write-after-read races. A self-clearing epilogue then subtracts the call's
  total credit count back out of every cell (see
  [Barrier-signal protocol](#barrier-signal-protocol)), so the signal is
  all-zero again once the call completes.
- **`"ring"`** — NCCL-style chunked reduce-scatter + allgather schedule with
  O(1) HCCL windows.  Signal shape `[2 * (NR − 1), NR]` (one row per ring
  round, one cell per rank). A packed ND target is viewed as one logical
  `[1, SIZE]` stream; a partial valid box must be a contiguous row-major
  prefix. Lowering keeps the full physical
  `[1, product(target.shape)]` view and records the logical prefix as
  `TensorView.valid_shape=[1, product(target.valid_shape)]`. FP32 divides
  `SIZE` with balanced `floor(i * SIZE / NR)` boundaries. FP16 rounds each
  interior boundary up to 16 elements (32 bytes) and caps it at `SIZE`, so
  every non-empty segment begins at an MTE-safe address without changing the
  packed user-visible layout. Empty segments remain legal for very short
  inputs. Each segment is processed in at most 16-KiB physical subchunks; an
  FP16 ragged remote tail rounds only its physical read span to 32 bytes and
  restores the logical `valid_shape` before reduction or store. Every
  subchunk uses ready and read-complete barriers on its own call-local
  generation before store-back, preventing write-after-read races. A
  self-clearing epilogue subtracts the call's total credit count back out of
  every row of the signal afterward.

Only HOST mesh calls may omit `signal`, including in `for` and `while` loops.
[`SynthesizeAllReduceSignals`](passes/49-synthesize_allreduce_signals.md)
hoists one INT32 signal window per data buffer outside loops and sizes it for
the widest implicit launch on that buffer. The self-clearing
[barrier protocol](#barrier-signal-protocol) permits ordered reuse.

All mesh paths and InCore ring support FP16 and FP32 with `ReduceOp.Sum`,
`Max`, `Min` and `Prod`. InCore uses UB-bounded chunks and rounds FP16 remote
tail reads to 32 bytes. The mesh builtin
rounds FP16 and FP32 tail reads to 32 bytes. Both preserve the logical size.
HOST ring supports only FP32 `Sum` and requires an explicit INT32 signal
`[2 * (NR - 1) + 1, NR*S]` with an extra row for the return barrier.

#### HOST and CHIP multi-core AllReduce (`core_num`)

`core_num` sets the exact number of AIV blocks **on each rank**. HOST dispatches
a builtin orchestration task per rank. In CHIP orchestration,
[`LowerL2TensorCollectives`](passes/44-lower_l2_tensor_collectives.md#mesh-allreduce)
submits a mesh or [ring](passes/44-lower_l2_tensor_collectives.md#ring-allreduce)
kernel as one task inside the existing pipeline. CHIP requires separate,
fully valid, contiguous data and signal windows.

```python
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)
```

| Constraint | Rule |
| ---------- | ---- |
| Range | Positive Python `int` (default `1`). CHIP also accepts a [runtime `Scalar[INT16]`](passes/44-lower_l2_tensor_collectives.md#allreduce-launch-width) |
| Schedule | HOST and CHIP support multiple blocks in both modes. HOST requires a static width |
| Capacity | At most the backend's AIV core count (submitted via `rt_submit_aiv_task`, so one block = one AIV core) |
| InCore | Must stay `1`. An InCore collective is single-block; one inside a multi-block `pl.spmd` launch is rejected by `LowerCompositeOps`. A collective in the launch wrapper body (outside the launched kernel) is rejected at any width, including `1`, because codegen emits only the wrapper's inner call |

**HOST and CHIP ring.** Use FP32 `Sum` and an INT32 signal of shape
`[2*(P-1)+1, P*S]` for `2 <= P <= 16` ranks and `S >= core_num`.
Block `b` owns columns `[b*P, (b+1)*P)` in each row and processes
256-element tiles cyclically within each rank chunk. CHIP requires a static
signal shape. The AIV kernel checks it against the actual communication
domain before any data transfer. An invalid layout fails the dispatch.

**Mesh signal layout.** The signal is a peer-major, lane-contiguous
`[world_size, signal_stride]` matrix with `signal_stride >= core_num`. Block `b`
waits on `signal_base + peer * signal_stride + b` and notifies peer `p` at
`signal_base + my_rank * signal_stride + b`, so every `(peer, block)` pair owns
an independent counter. A rank-1 `[world_size]` signal (stride 1) is valid only
for `core_num == 1`. An explicit signal may have spare lanes.

**Mesh kernel partitioning.** Blocks own 256-element tiles block-cyclically — block
`b` processes tiles `b, b + C, b + 2C, ...` for `C` launched blocks — so no two
blocks touch the same chunk. Each block runs the ready barrier once, then a
read-done barrier per chunk. That per-chunk barrier must stay **before** the
store: without it a rank could overwrite its source chunk before the matching
block on another rank has remote-loaded it. Blocks with no data still run the
ready barrier, keeping ranks symmetric and letting `core_num` exceed the chunk
count. Blocks at or beyond `signal_stride` have no lane to own, so they retire
immediately without joining the barrier; `signal_stride` is equal on every rank,
so all ranks retire the same blocks and the protocol stays symmetric.

**Why one SPMD grid rather than `pl.parallel`.** `pl.parallel(N)` emits `N`
independent tasks, each with its own TaskId and scheduling lifetime — unsafe for
an in-place collective. Ranks may schedule chunk tasks in different orders, so a
task waiting on another rank's matching chunk can deadlock, and conservative
dependency tracking on the shared InOut window tends to serialize them anyway.
One SPMD grid avoids both: `require_sync_start` admits all blocks together and
`block_idx` gives deterministic, matching partitioning on every rank. That is a
per-card admission guarantee, not a global simultaneous start across ranks — the
ready barrier absorbs cross-rank launch skew.

### `pld.tensor.allgather`

```python
target = pld.tensor.allgather(local_data, target, signal)  # CommEngine.Default
target_sched = pld.tensor.allgather(x_sched, target_sched, signal_sched, engine=pld.CommEngine.CCU_SCHED)
target_ms = pld.tensor.allgather(x_ms, target_ms, signal_ms, engine=pld.CommEngine.CCU_MS)
```

The HOST path also accepts a `core_num` keyword (default `1`); see the
**HOST multi-core** notes below for the per-destination-slice partition it
activates.

```text
pld.tensor.allgather(local_data, target, signal, *, engine=pld.CommEngine.Default,
                     core_num: int = 1) -> DistributedTensorType(target)
```

Each rank contributes one row `[1, SIZE]`. The call returns the window-bound `DistributedTensor` target containing all `NR` rows in rank order. Use distinct input and target buffers to avoid a cross-rank data race.

| Engine and execution scope | Input | Required INT32 signal | Transfer |
| -------------------------- | ----- | --------------------- | -------- |
| `Default`, HOST | DistributedTensor staging window | `[NR]` when `core_num == 1`, else `[NR, signal_stride]` with `signal_stride >= core_num` | Builtin pushes the local row to each peer; with `core_num > 1`, blocks partition the destination peer range |
| `Default`, InCore | Local Tensor | `[NR, 1]` | `pld.tile.put` writes row `my_rank` on each peer, followed by a barrier and self-clearing epilogue |
| `CCU_SCHED`, CHIP | BF16 DistributedTensor window | `[NR, 1]` | CCU writes directly to peer HBM |
| `CCU_MS`, CHIP | BF16 DistributedTensor window | `[NR, 1]` | CCU stages data in MS before writing to peer HBM |

**CCU domains.** Ascend950 (`a5`) supports straight-line CHIP calls on 2–64 ranks with Simpler's domain-binding ABI v2. Input, target and signal must be full, packed ND windows with positive static shapes in the same domain. The signal supplies a task dependency. CCU channels handle the peer handshake. Give each mode its own three windows when both modes run on the same workers. See [CCU lowering and execution](passes/44-lower_l2_tensor_collectives.md#ccu-allgather).

**HOST multi-core (`core_num > 1`).** `core_num` selects the number of AIV
blocks used by the HOST allgather builtin. Unlike the broadcast /
reduce_scatter builtins — whose blocks partition the data-row tile range —
allgather's blocks partition the **destination peer range**: block `b` of
`active_blocks = min(block_num, signal_stride)` owns peers
`[b * NR / active_blocks, (b + 1) * NR / active_blocks)` and pushes this
rank's chunk into those peers' `target[my_rank, :]`. Slices may be of
unequal size when `NR % active_blocks != 0`, with the "include self
(HCCL identity)" push naturally owned by whichever slice contains
`my_rank`. The barrier is symmetric per-block: block `b` publishes on
every peer's lane `[r, b]` and waits on local `[peer, b]` for every
peer; the aggregate across blocks `0..active_blocks-1` is "every rank's
every block has completed". `core_num` must be a positive compile-time
int no larger than the configured backend's AIV core count. InCore calls
must keep `core_num == 1`; an InCore collective inside a multi-block
`pl.spmd` launch is rejected by `LowerCompositeOps` at compile time.

**Shape contract.** The deducer compares `target.shape[1]` with
`local_data.shape[1]` structurally rather than requiring a compile-time
constant, so a symbol shared by both sides is admissible — including a runtime
chunk width. The rail form `[TP, width * D]` is therefore valid; `[TP * width,
D]` is not, and is rejected at IR construction with *"target SIZE must equal
input SIZE"*.

**Default shape contract.** The target shape is `[NR, SIZE]`. Its trailing extent must structurally equal the input's trailing extent, including a shared runtime width. For an input row of width `width * D`, use `[TP, width * D]`. IR construction rejects `[TP * width, D]` with *“target SIZE must equal input SIZE”*.

**Type contract.** The deducer is shared by both execution paths, so it accepts
what either needs: `local_data` may be a plain `Tensor` **or** a
`DistributedTensor` (the HOST builtin stages through a `[1, SIZE]
DistributedTensor` window, while InCore passes the plain chunk); `target` must be
a window-bound `DistributedTensor` of `[NR, SIZE]`; `signal` must be INT32 and
one of **`[NR]`** or **`[NR, signal_stride]`** with `signal_stride` a positive
constant — the path-specific restrictions above still apply (HOST rank-2 needs
`signal_stride >= core_num`, InCore requires `[NR, 1]`); and `local_data` and
`target` must be different buffers — aliasing them is a cross-process data race.

The InCore lowering is stricter than the deducer on one point: its barrier
indexes one cell per rank, so it requires `signal` to be 2D `[NR, 1]`
(`ValidateMeshSignalShape`). A `[NR, 1]` signal therefore satisfies both paths,
while a rank-one `[NR]` signal is HOST-only. A signal shaped for ring
`allreduce` (`[2*(NR-1), NR]`) cannot be shared with this collective on the
InCore path. On the HOST path it also cannot be shared when `NR != 2`; at
`NR = 2` that shape equals `[NR, 2]`, which HOST admits only when
`core_num <= 2`.

**Default InCore lowering.** `pld.tile.put` handles chunking for static and runtime widths with a bounce buffer of at most 16 KiB. Bind symbolic extents to a kernel scalar, loop variable or physical tensor-shape parameter for PTO codegen. The barrier indexes one cell per rank. Give ring allreduce's `[2*(NR-1), NR]` signal a separate window. See [allreduce chunking](#pldtensorallreduce).

### `pld.tensor.reduce_scatter`

```text
pld.tensor.reduce_scatter(target, signal, *, op: ReduceOp = ReduceOp.Sum,
                          core_num: int = 1) -> DistributedTensorType(target)
```

`target` is `[NR, SIZE]`. Each rank stages all `NR` chunks before the call; after
it, rank `r`'s row `[r, 0:SIZE]` holds the element-wise reduction of chunk `r`
across every rank (Sum/Max/Min/Prod by `ReduceOp`). On the HOST path, the signal
may be rank-1 `[NR]` only when `core_num == 1`, or rank-2
`[NR, signal_stride]` with a constant `signal_stride >= core_num`. The InCore
path requires `[NR, 1]`.

For HOST calls, `core_num` selects the number of AIV blocks used by the
reduce-scatter builtin (the HOST multi-core launch, mirroring allreduce). It
must be a positive compile-time int no larger than the configured
backend's AIV core count; the builtin is submitted with `require_sync_start`, so
an over-subscribed launch is rejected instead of hanging. InCore calls must keep
`core_num == 1`; an InCore collective inside a multi-block `pl.spmd` launch is
rejected by `LowerCompositeOps` at compile time. Use the HOST `core_num` path or
the managed CHIP/L2 rail for multi-core.

The row is walked in UB-sized chunks of at most 16 KiB. A static, 32-byte-aligned
`SIZE` that fits one chunk keeps the single-tile path (ready barrier, peer loop,
post-reduce barrier, store, epilogue); anything larger, not 32-byte aligned, or
symbolic uses the chunked path: one ready barrier, then a read-complete barrier per chunk on
generation `2 + chunk_index`, with a ragged final chunk carried as
`valid_shape = min(chunk_cols, SIZE - offset)`. Either way a self-clearing
epilogue restores the signal (see
[Barrier-signal protocol](#barrier-signal-protocol)), so one signal serves
back-to-back calls.

Chunking is what makes a large, unaligned, or symbolic `SIZE` expressible at all:
the single-tile form allocates the whole row as one VEC tile, which overflows the
VEC budget for a real payload and is rejected by PTOAS whenever the row's byte
width is not 32-byte aligned. A static `SIZE` below one chunk but not 32-byte
aligned therefore also takes the chunked path, which rounds the physical chunk
width up to the next aligned extent and keeps the logical width in `valid_shape`.
A symbolic `SIZE` must be runtime-bound by a kernel scalar, loop variable, or
physical tensor-shape parameter.

### `pld.system.notify` (TNOTIFY)

```text
pld.system.notify(target, peer, offsets, value, *, op: int) -> Unknown
```

Writes `value` into the `peer` rank's signal slot of `target` (a window-bound
`DistributedTensor`, typically a 1-D INT32 "signal matrix"). `op` selects
atomic-add vs set (see `NotifyOp`).

Verifier: `target` must be `DistributedTensorType`; `peer` and `value` must be
`ScalarType`; `offsets` must be a `MakeTuple` of rank equal to the target rank.

### `pld.system.wait` (TWAIT)

```text
pld.system.wait(signal, offsets, expected, *, cmp: int) -> Unknown
```

Blocks until this rank's own signal slot of `signal` satisfies the `cmp`
predicate against `expected` (see `WaitCmp`).

Verifier: `signal` must be `DistributedTensorType`; `expected` must be
`ScalarType`; `offsets` must be a `MakeTuple` of rank equal to the signal rank.

### `pld.system.defer_wait` (Simpler deferred completion)

Signature: `pld.system.defer_wait(signal, offsets, expected, *, cmp: int) -> Unknown`.

Registers a local counter condition without `pto.comm.twait`. The kernel can retire and
release its AIV, but Simpler delays the ordinary TaskId's completion until every condition
is ready; the kernel is never resumed.

The current implementation accepts a direct window-bound INT32 `DistributedTensor` parameter with ND/DN
addressing, integer/index offsets and threshold, and only `WaitCmp::kGe`.
Slices/views/SSA aliases, NZ layout, and rank-zero signals are rejected. Counter
storage is INT32 but polling is unsigned `>=`: thresholds and published values must
remain monotonic in `[0, INT32_MAX]`; `-1` appears as `UINT32_MAX` and falsely
satisfies. One task may register at most 64 conditions, independent of the scheduler's
64-concurrent-deferred-task limit.

The scope outliner requires a dedicated top-level single-block pure-AIV `pl.at(CORE_GROUP)`
waiter with no predicate or `allow_early_resolve=True`.
Pure scalar work may occur between registrations, but `tensor.read`,
payload/cache operations, and other communication cannot. Scalars carried across
a branch merge or a loop iteration are such bookkeeping — the SSA phi / iter_arg
yields `ConvertToSSA` inserts for them are accepted, and a loop that registers no
condition is allowed and needs no statically known trip count. A terminal waiter with no
continuation may be submitted fire-and-forget and need not capture a TaskId. An
unmarked direct `@pl.jit.incore` / AIV use is rejected because it bypasses the
validated single-block task launch and runtime `AsyncCtx` contract. Programmatically
constructed IR carrying the internal waiter marker is accepted only after the full
body and orchestration call-site contract is revalidated.

Continuation uses ordinary `deps=[wait_tid]`; there is no second dependency type.
Simpler withholds the normal TaskId fanout until the counter is ready. Its standard
task-start cache invalidation then runs on the normally dispatched consumer. The
producer must still make payload writes visible before publishing the signal, and
the waiter must remain ineligible for early resolve so consumer pickup cannot precede readiness.

Codegen passes checked flattened offsets and raw dispatch arguments to an adapter that
registers a counter `CompletionToken` in `AsyncCtx`. The legacy
`pld.system.wait`/`pto.comm.twait` path is unchanged. See the
[distributed primitives guide](../user/distributed/02-primitives.md#deferred-completion-release-the-core-keep-the-task-pending)
for the complete programming contract and examples.

## Shared codegen infrastructure

The low-level RMA and synchronization ops lower through PTO codegen helpers in
`src/backend/ascend/pto_ops_distributed.cpp` and `src/codegen/pto/pto_codegen.cpp`.
The reusable pieces — shared so each op's lowering carries no bespoke peer
arithmetic — are:

| Helper | Role |
| ------ | ---- |
| `PTOCodegen::EmitCommRemoteOffsetInline` | emits the `CommContext` reads + byte-to-element division **inline** in the caller's own `func.func`, turning `(ctx, peer)` into the element offset of the peer's window slice. No module-level helper is emitted: a mixed cube+vector group is one MLIR module holding both the AIC and the AIV function, and a helper carrying no `pto.kernel_kind` strands its value-returning `return` outside PTOAS's `__DAV_VEC__` section guard |
| `EmitCommRemoteView` | emits the inline peer offset + `addptr` + `make_tensor_view` at the call site, yielding the peer-addressed view (used by `remote_load`, `get`'s `src`, and `put`'s `dst`) |
| `EmitPartitionViewPTO` | wraps a tensor view in a full-slice `partition_view` with given offsets/sizes (used by every op for both local and peer operands) |
| `ResolveDistTensorBinding` | resolves a `DistributedTensor` arg to its codegen binding (type + window var) |
| `AsTensorTypeLike` | kind-trait downcast accepting both `TensorType` and `DistributedTensorType` where a view's element/shape info is read uniformly |

The local-vs-remote split is intentional: a *local* PTO operand (e.g. `get`'s
`dst`, `put`'s `src`, `wait`'s `signal`) reuses the tensor view already created
by `EmitMakeTensorViews` with no peer arithmetic, while a *remote* operand (e.g.
`remote_load`'s `target`, `get`'s `src`, `put`'s `dst`) goes through
`EmitCommRemoteView`. `defer_wait` is also local, but its adapter receives the
direct parameter base plus a checked flattened logical element offset rather
than a PTO tensor view.

## Pipeline integration

Comm domains and their slot allocations are materialised by the
[`MaterializeCommDomainScopes`](passes/50-materialize_comm_domain_scopes.md) pass, which wraps each
host_orch body in nested `CommDomainScopeStmt` nodes (one per inferred comm domain) and produces the
per-window `WindowBuffer` records that the runtime binds physical buffers to.
Distributed codegen rounds each slot's physical allocation up to 64 bytes and
sums these padded sizes for the domain window. `CommBufferSpec.count` and
`DistributedTensor` shapes retain their logical extents. This keeps independent
slots on separate A2/A3 D-cache lines: a scalar store followed by DCCI writes
back a whole 64-byte line and must not overwrite an adjacent signal slot's
credits. The padding also covers 32-byte remote-transfer alignment and tails.
Host-level tensor collectives are then lowered by
[`LowerHostTensorCollectives`](passes/52-lower_host_tensor_collectives.md) into internal builtin chip
dispatches before the final `Simplify`.

## Testing

- **IR / parser**: `tests/ut/ir/parser/test_remote_load.py`,
  `tests/ut/ir/parser/test_remote_store.py`, `test_system_ops.py`,
  `test_get_op.py`, `test_put_op.py`, plus the negative verifier coverage
  in `tests/ut/ir/test_distributed_ops.py`.
- **Codegen**: `tests/ut/codegen/distributed/test_distributed_pto_codegen.py`.
- **End-to-end (ST)**: `tests/st/distributed/test_l3_allreduce.py` (mesh
  allreduce with dynamic rank dim `NR = pl.dynamic("NR")`; **P=2** default,
  **P=4** on any four devices (e.g. `--device=0,1,2,3` or `--device=0-3`)),
  `test_l3_allgather.py`, `test_l3_reduce_scatter.py`, `test_l3_broadcast.py`
  (each likewise dynamic-NR, P=2/P=4),
  `test_l3_tensor_allreduce_intrinsic.py`, `test_l3_tensor_allreduce_ring_intrinsic.py`,
  `test_l3_tensor_allgather_runtime_width.py` (composite allgather at a runtime
  extent: one compile exercised at three different extents),
  `test_l3_tensor_reduce_scatter_intrinsic.py`, `test_l3_tensor_reduce_scatter_chunked.py`,
  `test_l3_tensor_reduce_scatter_runtime_size.py` (one compile at runtime sizes
  1001 / 12288 / 12289),
  `test_l3_allreduce_ring.py` (hand-rolled ring RS+AG), `test_l3_host_tensor_allreduce.py`,
  `test_l3_host_tensor_allreduce_ring.py`,
  `test_l3_ep_dispatch_combine.py`, `test_l3_notify_wait.py`,
  `test_l3_tensor_all_to_all_v_intrinsic.py` (InCore composite),
  `test_l3_host_tensor_all_to_all_v.py` (HOST builtin),
  `test_l2_tensor_all_to_all_v.py` (CHIP builtin),
  and related L3 STs
  under `tests/st/distributed/`. **Put/get canonical e2e contracts** are now
  enabled: `test_l3_put.py` (ring overwrite, row-offset put, atomic-add put, and
  chunked/pipelined transfers ✅), `test_l3_get.py` (ring read, row-offset get ✅),
  and `test_l3_remote_store.py` (tile-level subview push ✅, plus a
  tensor-level push of a *computed* value ✅). Deferred completion is covered by
  `test_l3_deferred_completion.py`: A2/A3 AIV-saturation/core-release,
  already-ready registration reuse, A5 cross-rank correctness, persistent
  monotonic epochs, and ordinary TaskId dependency gating. Other communication
  STs use the `pld.system.notify` / `pld.system.wait` handshake pattern
  established by notify/wait and collective STs.

## A3 RDMA sessions and events

Use an explicit RDMA session with caller-owned scratch for Tile PUT/GET, and
`defer_wait_event` for task completion. See
[RDMA session semantics, scratch requirements and limitations](distributed_async.md#a3-rdma-sessions-and-events).
