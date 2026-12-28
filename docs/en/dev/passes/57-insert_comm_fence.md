# InsertCommFence Pass

## Overview

`InsertCommFence` implements the *data-before-signal* memory-consistency contract
the latest PTOAS defines in its `pto-memory-consistency` pass and pushes onto the
compiler. "Pushes onto the compiler" is literal: ptoas requires the markers but
does not check for them, so satisfying the contract is entirely this pass's job
(see [ptoas does not gate this](#ptoas-does-not-gate-this--the-markers-are-the-compilers-obligation)).
The contract is **two-sided**:

- **Publish side.** A `pto.comm.tnotify` requires an explicit
  `pto.fence.barrier_all #pto.fence_scope<gm>` after any matching
  `pto.cmo.cacheinvalid` release marker and before the signal — a cross-rank write
  must be visible to the peer before the notify that signals it.
- **Consume side.** A cacheable GM load after `pto.comm.twait` (or a successful
  `pto.comm.ttest`) requires an explicit `pto.cmo.cacheinvalid all
  #pto.address_space<gm>` first, so the reader sees the peer's fresh write.

## Deferred payload acquires

`InsertPayloadAcquires` tracks one pending acquire per control-flow path. It
starts pending at A5 `HOST_BUILD_GRAPH` kernel entry. A signal `pld.system.wait`,
a completed GET (`pld.system.wait_event`) or `system.syncall` sets the same
state on every target. An event of unknown origin is treated as a GET. A PUT
updates peer GM, so its completion does not start a local acquire. Submitting
a transfer or deferring its wait does not establish completion.

| Next operation | Effect on a pending acquire |
| -------------- | --------------------------- |
| Cached `tensor.read` or `tensor.write` | Invalidate before the access. A partial write can preserve stale bytes in the same line. |
| SIMT launch with cached GM access, inline code, submit or opaque call | Invalidate before the operation. |
| Tile DMA including `remote_load`, prefetch, `DCACHE_BYPASS` scalar access, local computation | Keep pending. |
| Communication context, rank, session, submission, signal or wait operations | Keep pending. Communication metadata and the signal line are separate from cached payload. |
| Whole-GM invalidate | Reuse it. A region invalidate or fence alone cannot discharge the acquire. |
| Kernel exit without a cached consumer | Discard the pending state. |

The pass assumes cached accesses can alias any GET destination. Consecutive
waits and wait loops need no special handling. For example, this path uses a
single invalidate even when the first two waits run in a loop.

```text
wait(signal) → wait(GET) → syncall → remote_load → cacheinvalid() → tensor.read
```

A pending acquire can move before a read loop, including nested loops, a
conditional read, a dynamic trip count or a `while`. Executing one invalidate
when the runtime trip count is zero is safe. A proven zero-trip body is
skipped and the pending state passes through. A new acquire, an explicit
whole-GM invalidate, a lane-predicated access or an early exit can prevent
hoisting. For example, a loop that waits and then reads on every iteration
still acquires after each wait. Loop back edges carry pending state to the
next iteration, including a cached `while` condition.

Both cache markers are the **same** `system.cacheinvalid` op, in two forms
distinguished by arity:

| Form | IR | Lowers to |
| ---- | -- | --------- |
| Region | `system.cacheinvalid(tensor, shapes, offsets)` | `pto.cmo.cacheinvalid … single_cache_line` |
| Whole-GM | `system.cacheinvalid()` (no args) | `pto.cmo.cacheinvalid all #pto.address_space<gm>` |

New consumer invalidates are untagged. If an existing
`system.cacheinvalid(comm_acquire=True)` satisfies a pending acquire and a
cached consumer relies on it, the pass removes the tag so PTOAS cannot elide
the operation. A marker with no such consumer retains its tag.

`system.fence` lowers to `pto.fence.barrier_all #pto.fence_scope<gm>` — a GM
barrier with DDR observability, stronger than a bare `pto.barrier <PIPE_ALL>`.

## Stale scalar reads

After kernel splitting and cache maintenance insertion, the pass checks the scalar GM
accesses that remain in each functional InCore kernel. At the same address within a core,
it rejects:

- a cached `tensor.read` that may see an old value after an earlier cached read and a
  `DCACHE_BYPASS` `tensor.write`;
- a `DCACHE_BYPASS` `tensor.read` that may miss an earlier dirty cached `tensor.write`;
- a `DCACHE_BYPASS` `tensor.write` that may be overwritten later by a dirty cached
  `tensor.write` writeback.

Each hazard requires an untagged covering `system.cacheinvalid` followed by `system.fence`
before the conflicting access (a fence alone cannot clean or invalidate DCache). Across an
acquire barrier (`system.syncall`, `pld.system.wait`, or a GET `pld.system.wait_event`), a
`DCACHE_BYPASS` `tensor.write` published by `system.fence()` before the barrier and followed
by the barrier's untagged whole-GM acquire `system.cacheinvalid()` also clears the stale
state for a subsequent cached read. Each AIV lane keeps its own cache history across
`pl.split_aiv` regions in the same kernel.

The check matches the underlying tensor and byte offset through write aliases, loop-carried
values and views. Views created in separate branches can match when both resolve to the
same origin. Opaque calls end tracking of earlier accesses. See [Cache Policy](../language/05-cache-policy.md)
for access and invalidation choices.

## Cross-core publication at `system.syncall`

Both hard and soft barriers can hand GM data from one core to another.
Both modes release outstanding payload writes, including A5 Vec-to-GM MTE3
stores. On A2/A3 and A5, TNOTIFY publishes its own signal line. It adds no payload
release requirement and leaves earlier pending writes intact.

| Writes reaching the barrier | Release required before `syncall` |
| --------------------------- | ------------------------------------ |
| None, or all writes already published | None |
| DMA, FIXPIPE, or `DCACHE_BYPASS` scalar stores, including pushes to a GM-backed pipe | `system.fence()` |
| Cached scalar GM writes or possible opaque GM writes | `system.cacheinvalid()` followed by `system.fence()` |

The pass joins the strongest outstanding requirement across branches, loop back
edges and exits. A loop with barriers and no new GM writes can release incoming
writes once before the loop. Each `syncall` stays in place.
An untagged whole-GM invalidate cleans pending scalar writes.
A GM fence then completes publication. A region invalidate or an elidable acquire
cannot establish that all dirty lines have been cleaned.

After the barrier, the first cached payload access on each path requires an
untagged whole-GM invalidate. This includes a partial scalar write, which can
preserve stale bytes from the same cache line. Repeated barriers can share the
acquire. Tile-only consumers need no cache maintenance. The soft barrier manages
its private counter with atomics on A5 and with device loads and single-line
maintenance on A2/A3. Evaluating a scalar operand such as `used_cores` can still
consume an earlier acquire.

## Async PUT source publication

Before an A5 `pld.tile.put_async` reads its local GM source, the pass checks
which writes can reach the PUT. Because external tensor parameters can alias,
a write to any GM buffer may affect that source. Vec-to-GM MTE3 stores and
`DCACHE_BYPASS` scalar stores need a GM fence. Cached scalar stores and
unknown writes need a whole-GM cache clean followed by a fence. Each release
covers later PUTs on that path until another write. The ISA publishes WQEs
separately.

A read-only PUT loop releases incoming GM writes once before the loop. For
example, a cached scalar write followed by 15 PUTs in a loop and a final PUT
needs one cache clean and fence before the loop. If the source was already
published, none of these PUTs needs a release.

The pass checks nested loops, branches, loop operands and yielded values.
A possible GM write keeps the release on the paths that reach a PUT. Explicit
cache maintenance and lane-specific scopes can also prevent hoisting. When
the trip count is dynamic, a hoisted release runs even on the skip path.
A statically empty loop leaves the incoming writes pending for the next PUT.

At joins, the strongest pending requirement wins. A write at the end of an
iteration can reach the next iteration's first PUT and a PUT after the loop.
`continue` carries writes to the loop test, `break` carries them only to the
loop exit, and `return` ends the path. A known single iteration has no back edge.

## What the pass inserts

The pass places the following markers.

- **after each local publishing write** — a `tile.store`, cached scalar
  `tensor.write`, or `get` into a window-bound local destination: a **region**
  `system.cacheinvalid` **immediately followed by a `system.fence`**. For a
  cached scalar `tensor.write`, the marker uses a unit `[1, ...]` shape at the
  write's own coordinates so the single-line DCCI cleans the cache line actually
  dirtied by the store (falling back to untagged whole-GM `system.cacheinvalid()`
  if coordinates cannot be reused purely). DMA `tile.store` and `get` markers
  keep the base-address form; any local publishing write targeting an MX-layout
  window (notably `tile.store` into `MX_A_ZZ` / `MX_B_NN`) falls back to untagged
  whole-GM `system.cacheinvalid()` because region `system.cacheinvalid` rejects
  MX layouts;
- **after each bypass / remote publishing write** — `remote_store`, `put`, or a
  `DCACHE_BYPASS` scalar `tensor.write` to a window: only a `system.fence`;
- **after each opaque publishing write** — a `Submit`, or a call to an
  unregistered user function whose body is not analysed here (no single
  addressable region): a conservative **whole-GM** `system.cacheinvalid()` +
  `system.fence`;
- **before the first possibly cached payload access** following an acquire
  boundary, insert a whole-GM `system.cacheinvalid()` unless already covered.
- **notify** requires no additional marker.

```text
store(win_a); store(win_b); notify        (local window stores)
  -> store(win_a); cacheinvalid(win_a); fence; store(win_b); cacheinvalid(win_b); fence; notify

for c: store; for p: notify                 (write and notify in separate loops)
  -> for c: (store; cacheinvalid; fence);
     for p: notify

wait; read
  -> wait; cacheinvalid(); read
```

Why the notify needs no marker, and the fence sits at the write: ptoas associates
the required release fence with a publishing write's `cacheinvalid`, not with the
notify. So a `tnotify` that releases data written earlier — even in a *different*
loop — is already satisfied by that write's `cacheinvalid; fence`; the fence does
**not** need to sit next to the notify. A pure barrier notify (no data at all)
requires nothing. (This was verified by removing the notify-side markers from the
ring-allreduce `.pto` and confirming ptoas 0.50 still accepts it; removing the
wait-side `cacheinvalid all`, by contrast, was rejected on 0.50.)

### ptoas does not gate this — the markers are the compiler's obligation

**ptoas 0.52 accepts a module with the markers missing.** Re-running the check
above on 0.52, against the same `ring_step` kernel from
`tests/st/distributed/collectives/test_l3_allreduce_ring.py`:

| Variant | ptoas 0.52 |
| ------- | ---------- |
| unmodified | accepted |
| wait-side `cacheinvalid all` removed (rejected on 0.50) | accepted |
| every `cacheinvalid` **and** `system.fence` removed | accepted |

Nothing is diagnosed; the corresponding instructions are simply not emitted:

| IR marker | Instruction lost when absent |
| --------- | ---------------------------- |
| region `cacheinvalid` | `PTOAS__DCCI_SINGLE_CACHE_LINE(<GlobalTensor>)` |
| whole-GM `cacheinvalid()` | `dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE)` |
| `system.fence` | `pipe_barrier(PIPE_MTE2/MTE3/FIX); dsb(DSB_DDR)` |

So there is **no compile-time safety net**. A missing marker is not a build
error but a data race: the reader may observe a stale cache line, dependent on
timing, cache state, transfer size and rank count. Do not read a green test run
as evidence that a marker is unnecessary — the pass's own history shows the
failure mode is silent. While the pin was on ptoas 0.50 the publish-side region
`cacheinvalid` emitted no call at all (`hw-native-sys/PTOAS#995`), so it never
reached the device, and the distributed suite stayed green throughout.

A region `cacheinvalid` invalidates only the single 64-byte cache line
containing its partition's starting address, regardless of shape. For cached scalar
`tensor.write` into a window-bound destination, the pass therefore uses a
unit `[1, ...]` shape at the write's own coordinates (falling back to untagged
whole-GM `system.cacheinvalid()` when the coordinates contain impure expressions).
A `DCACHE_BYPASS` scalar `tensor.write` to a window bypasses the producer's scalar
D-cache directly to GM and emits `system.fence()` only, matching `remote_store` /
`put` and preserving `VerifyScalarStaleReads` parity with plain tensors. For DMA
`tile.store` and `get`, the pass keeps the target's full shape at all-zero offsets.
Because region `system.cacheinvalid` rejects MX layouts, any local publishing
write targeting an MX-layout window (notably `tile.store` into `MX_A_ZZ` /
`MX_B_NN`) falls back to untagged whole-GM `system.cacheinvalid()`.

### Keep region markers in the scope of the write

Placing the region cacheinvalid immediately after its write means the target `Var`
is trivially in scope (the write just used it) — whether it is a window parameter,
an alias (`dv = pl.tensor.view(win); remote_store(dv)`), a loop-carried `iter_arg`,
or a value defined inside a branch. There is **no cross-scope tracking and nothing
is ever silently dropped**: every marker lands next to the op that needs it, at
every nesting level. A bare single-statement branch/loop body is wrapped in place
(`body -> { body; markers }`); after the first run the body is a `SeqStmts`, so the
pass stays idempotent.

## Position in the pipeline

```text
... -> ClassifyIterArgCarry -> InsertCommFence -> MaterializeValidShapeSymbols   (last)
```

It runs after every statement-reordering pass in the Default pipeline
(`SkewCrossCorePipeline`, `LowerPipelineLoops`, `CanonicalizeIOOrder`, ...).
This preserves the order of releases, synchronization and cached consumers
through codegen. [`MaterializeValidShapeSymbols`](58-materialize_valid_shape_symbols.md)
rewrites device-kernel signatures without reordering statements.

## Writes marked for cross-rank signals

| Case | cacheinvalid | fence |
| ---- | ------------ | ----- |
| `tile.store` into a window-bound `DistributedTensorType` (a peer can `remote_load` it) | pass (local region, dst arg 2; whole-GM if MX layout) | pass |
| `tensor.write` into a window-bound `DistributedTensorType` (scalar write, kept unconverted by `ConvertTensorToTileOps`) | cached: pass (unit region at write indices; whole-GM if impure); `DCACHE_BYPASS`: none | pass |
| `pld.tile.get` / `pld.tensor.get` into a window-bound `DistributedTensorType` destination | pass (local region, dst arg 0) | pass |
| `pld.tile.remote_store` (direct UB-to-GM peer `TSTORE`) | none (bypasses scalar D-cache) | **pass** |
| `pld.tile.put` / `pld.tensor.put` (peer-offset DMA write) | none (DMA bypasses scalar D-cache) | **pass** |
| `Submit`, or a call to an unregistered user function (no single addressable region) | pass (whole-GM, no args) | pass |

A `remote_load` returns a tile. Stores and GETs into a plain `Tensor` participate
in cross-core publication when a later `syncall` can expose the write to other cores.

## Publication and reuse

`InsertCommMarkers` handles the producer side. It places each release next
to the write, even when the corresponding notify occurs in another loop.
`InsertGmPublishes` tracks pending writes for asynchronous PUTs, then for
`syncall` so the barrier can reuse releases already inserted for PUTs.

```text
store(win); notify                   -> store(win); cacheinvalid(win); fence; notify
store(win); for: notify               -> store(win); cacheinvalid(win); fence; for: notify
for: { notify; store(win) }           -> for: { notify; store(win); cacheinvalid(win); fence }
```

An existing `cacheinvalid` immediately after a write is recognized and **not
duplicated** only when it covers the required address — either an untagged
whole-GM `system.cacheinvalid()` or a region `cacheinvalid` on the target (or
its direct write-result alias) whose offsets match the release address (a
mismatched offset or an elidable `comm_acquire=True` marker does not suppress
publication; if the matching marker is missing a trailing `system.fence`, only
the fence is appended). The consumer analysis reuses whole-GM invalidates
on the paths where they execute. Running the pass again is idempotent.

## Codegen interaction

`remote_store` emits a direct UB-to-GM `pto.tstore` that bypasses the scalar
data cache. The pass supplies its GM release fence.

`put` reads its source through MTE2 and writes the peer window through DMA.
The barrier before `pto.comm.tput` orders a preceding source write before this read.
After `tput`, the pass supplies the GM release fence. On A3 vector cores, PTOAS
lowers this fence to `pipe_barrier(PIPE_ALL)` followed by `dsb(DSB_DDR)`, so the
peer write becomes visible before a subsequent notification.

## Consumers

None downstream in the pipeline. PTO codegen lowers the inserted `system.cacheinvalid`
(region or whole-GM by arity) and `system.fence` via their existing op handlers; no
other pass reasons about them.
