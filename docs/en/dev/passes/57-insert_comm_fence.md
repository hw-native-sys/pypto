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

A distributed GET can asynchronously overwrite cached local GM. Its event wait
marks a whole-GM acquire as pending. Before the next scalar GM read, partial
scalar write or opaque operation that may access cached payload, the pass emits
one `system.cacheinvalid()`. Multiple completed GETs share this
invalidate, including when another transfer is submitted between waits. A PUT updates
peer GM. Pure tile DMA and register arithmetic can leave the acquire pending,
and a kernel returning without a cached consumer needs no GET acquire.

```text
GET(a) → wait(a) → PUT → wait(PUT) → GET(b) → wait(b)
       → cacheinvalid all → scalar_load(b)
```

At branches and loop headers the pass accounts for pending GETs on incoming
paths, including loop back edges and exits. A statically nonempty `for` loop can
share one invalidate before the loop when every trip consumes the pending GET
and the body has no new GET wait or early exit. The pass conservatively treats
scalar cached payload accesses as possible aliases of any GET destination.

On A5 `HOST_BUILD_GRAPH` each kernel that may use its scalar D-cache also
issues a whole-GM invalidate at entry. The pass reuses an unconditional whole-GM
invalidate after a pure preamble such as a scalar cast, block-index lookup or
`tile.arange` initialization. It removes `comm_acquire=True` from a reused marker.
Control flow, GM accesses, synchronization and opaque calls end the preamble.
A kernel whose only GM accesses are tile DMA or `CachePolicy.DCACHE_BYPASS` scalar accesses (with no communication, prefetch, or cached SIMT helpers) needs no entry invalidate.

Both cache markers are the **same** `system.cacheinvalid` op, in two forms
distinguished by arity:

| Form | IR | Lowers to |
| ---- | -- | --------- |
| Region | `system.cacheinvalid(tensor, shapes, offsets)` | `pto.cmo.cacheinvalid … single_cache_line` |
| Whole-GM | `system.cacheinvalid()` (no args) | `pto.cmo.cacheinvalid all #pto.address_space<gm>` |

Signal waits in kernels with an entry acquire, a GET wait, or mixed cached reads
and `DCACHE_BYPASS` writes also use an untagged whole-GM invalidate. Other signal
waits use `system.cacheinvalid(comm_acquire=True)`. Codegen adds `{pto.comm_acquire}`,
which lets PTOAS omit the CMO when it proves scalar GM cache maintenance is
unnecessary. Explicit and release markers remain untagged.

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
The same rules apply to AIV-only, AIC-only and mixed participants.

| Writes reaching the barrier | Markers immediately before `syncall` |
| --------------------------- | ------------------------------------ |
| None, or all writes already published | None |
| DMA, FIXPIPE, or `DCACHE_BYPASS` scalar stores, including pushes to a GM-backed pipe | `system.fence()` |
| Cached scalar GM writes or possible opaque GM writes | `system.cacheinvalid()` followed by `system.fence()` |

The pass joins the strongest outstanding requirement across branches, loop back
edges and exits. An untagged whole-GM invalidate cleans pending scalar writes.
A GM fence then completes publication. A region invalidate or an elidable acquire
cannot establish that all dirty lines have been cleaned.

After the barrier, the first cached payload access on each path requires an
untagged whole-GM invalidate. This includes a partial scalar write, which can
preserve stale bytes from the same cache line. Repeated barriers can share the
acquire. Tile-only consumers need no cache maintenance. The soft barrier manages
its private counter with atomics on A5 and with device loads and single-line
maintenance on A2/A3. Evaluating a scalar operand such as `used_cores` can still
consume an earlier acquire.

## Gather PUT source publication

Before an A5 `pld.tile.put_async` or `pld.tensor.put_async_event` reads a local GM source, including a window-backed source, the pass checks for preceding writes in its straight-line block. A GM fence drains pending Vec-to-GM MTE3 Tile stores and `DCACHE_BYPASS` scalar stores. It covers later PUTs until another potentially aliasing write. Read-only sources at kernel entry need no payload release. The pass keeps one pending-write state per straight-line block rather than one per source buffer. Scoping the release to the buffer a PUT reads would require the written buffer and the source to be provably disjoint, and PyPTO has no runtime `noalias` contract: distinct SSA variables, MemRefs, or tensor parameters may all name one allocation, so a store to any of them may be the write this PUT has to publish. A write whose target cannot be named at all — an opaque or unregistered callee, or a Submit — is covered by the same state. A write whose target buffer cannot be named — an opaque or unregistered callee, or a Submit — is treated as affecting every source. Across control-flow boundaries or for unknown or cached Scalar writes, the pass conservatively uses a whole-GM clean and a GM fence when it cannot prove the source is already published. Descriptor publication still uses the Gather adapter's own cache-line clean and DDR barrier.

## What the pass inserts

The structural part of the pass places the following publication and signal markers.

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
- **after each signal wait** — a **whole-GM** `system.cacheinvalid` (the consume-side
  invalidate before the next cacheable read). **Batched**: a run of consecutive
  waits, or a *pure wait-loop* (a `for`/`while` whose body — through `if`/`seq`
  nesting — contains only waits **and at least one**, e.g. the mesh composite's
  `for src: if src != me: wait(...)`), performs no memory access between the
  waits, so ONE whole-GM `cacheinvalid` is emitted after the run/loop instead
  of one per wait — `(P-1)` whole-cache flushes become 1 per barrier generation.
  The traversal stays structural (no dataflow), using a local pure-wait-loop
  check; loops that also load (e.g. ring's per-step `wait; load`) are not pure
  and keep the per-wait invalidate. A **wait-free** loop is not pure either: an
  empty body is vacuously "wait-only", so the classification requires ≥ 1 wait
  — otherwise the pass would append a whole-GM `cacheinvalid` after a loop that
  emitted nothing before (a regression in a pass whose point is removing
  flushes);
- **notify** — nothing.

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

### Markers land where the write / wait / notify is (always in scope)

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
(`SkewCrossCorePipeline`, `LowerPipelineLoops`, `CanonicalizeIOOrder`, ...). The
inserted ops have no operands and no dependency edges, so an earlier insertion
could be moved away from its notify/wait; running here keeps them adjacent through
codegen. Only [`MaterializeValidShapeSymbols`](58-materialize_valid_shape_symbols.md)
follows, and it rewrites device-kernel signatures rather than reordering statements. The passes before it only touch orchestration bodies (`Orchestration` and
`Graph`), so the InCore IR
this pass sees is exactly what codegen lowers.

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

## Publication and signal-wait traversal

The signal-wait traversal carries one piece of control-flow state — a flag that suppresses the
per-wait invalidate while visiting the body of a **pure wait-loop** (a `for`/`while`
whose body contains only `pld.system.wait` through seq/if nesting — **at least
one** — with memory-inert control expressions; a wait-free loop is not a pure
wait-loop):

- at each **local publishing write**, append `region cacheinvalid; fence` (falling back to untagged whole-GM `cacheinvalid(); fence` for MX-layout targets or impure scalar coordinates);
- at each **bypass / remote publishing write** (`remote_store` / `put` /
  `DCACHE_BYPASS` scalar `tensor.write` to a window), append `fence` only;
- at each **wait**, append `cacheinvalid()` — **batched**: a pure wait-loop shares
  ONE whole-GM `cacheinvalid()` after the loop, and a run of consecutive waits
  shares ONE after the run. No memory access occurs between the waits, so an
  invalidate after the last is equivalent to one after every wait — `(P-1)`
  whole-cache flushes per barrier generation become 1 in the mesh composite.
- **notify** is left untouched.

`if`/`for`/`while` bodies are visited normally; the only special handling is
wrapping a bare single-statement body (a write/wait that is the sole body of an
`if`/`for` without an enclosing `SeqStmts`) so its marker still lands — a bare
pure wait-loop body gets the same suppression and one `cacheinvalid()` after the
loop. Because the rules are otherwise local and append-only, control flow is
irrelevant: a write inside one loop is correctly marked whether or not its notify
lives in another. A control expression that reads GM (`tensor.read`, whether cached or
`DCACHE_BYPASS`) disqualifies a loop from being pure, so the acquire is never
deferred past a GM read that could depend on peer data.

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
the fence is appended). An existing whole-GM `cacheinvalid` immediately after a
wait is likewise reused, so the pass stays idempotent.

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
