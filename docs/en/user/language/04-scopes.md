# Scopes and Placement

> **Legacy Python API examples:** `platform=` calls on this page are retained for
> compatibility. They emit `DeprecationWarning`; new code should use
> `backend_type` and `execution_mode`. See the [target mapping](../../dev/08-entry-points.md#legacy-platform-examples).

Where work runs: marking a region as device work, grouping co-scheduled cores, and
spreading a kernel across blocks.

> **Prerequisites:** [Functions and Programs](01-functions.md) and
> [Programming Model § execution model](../03-programming-model.md#the-execution-model).

## Concept

Placement answers one question: **which piece of hardware runs this code.**

There are five constructs, written with `with` (or `for`), each with its own execution-domain limits:

| Construct | Places work on |
| --------- | -------------- |
| `pl.at` | A core group — marks a region as device work |
| `pl.cluster` | One physical cluster — co-schedules a Cube and a Vector kernel |
| `pl.spmd` | `n` blocks — the same kernel, once per block |
| `pl.split_aiv` | Two AIV lanes — splits one region across both |
| `pl.simt_scope` | A scalar thread block inside an explicit AIV kernel on A5 |

The alternative to `pl.at` is writing a separate `@pl.jit.incore` function and calling it.
They produce the same thing: `pl.at` is outlined into exactly such a function during
compilation. Use the scope when the region is short and belongs where it is written; use a
separate function when it deserves a name or is called from more than one place.

Placement is not the same as **ordering** — what must finish before a task starts. The
runtime derives that from the parameter directions in [Types](00-types.md) and the buffers
each task touches. That machinery, and the interfaces for steering it by hand, are
[Tasks and Ordering](../tasks/index.md); this page is only about where code lands.

## Quickstart: mark a region as device work

<!-- doctest: setup -->
```python
import pypto.language as pl
import torch
from pypto.runtime import RunConfig

CFG = RunConfig(platform="__PLATFORM__")
torch.manual_seed(0)
X = torch.randn(256, 128, dtype=torch.float32)
Y = torch.randn(256, 128, dtype=torch.float32)
```

<!-- doctest: run -->
```python
@pl.jit
def scale(
    x: pl.Tensor[[256, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[256, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.mul(x, 2.0)
    return out

out = torch.zeros(256, 128, dtype=torch.float32)
compiled = scale.compile(X, out, config=CFG)
compiled(X, out, config=CFG)
torch.testing.assert_close(out, X * 2.0, rtol=1e-4, atol=1e-4)
```

| Element | What it does |
| ------- | ------------ |
| `@pl.jit` | The entry point — control plane, which cannot hold operators itself |
| `with pl.at(level=pl.Level.CORE_GROUP)` | Marks the region as device work, giving the operators somewhere legal to live |
| `pl.mul(x, 2.0)` | Runs on the core group |

Without the `pl.at`, this kernel fails to compile with `Misplaced tensor op ... should be
inside InCore block` — see [Functions and Programs](01-functions.md).

## Mechanics

### `pl.at`

`level=` picks the hierarchy level. `pl.Level.CORE_GROUP` is the one that produces an
InCore scope, and the region becomes its own kernel function during compilation.

Two optional keywords shape that outlined kernel:

| Keyword | Meaning |
| ------- | ------- |
| `optimizations=[pl.cross_core_slot(slot_num=N)]` | Ring depth of the automatic cross-core pipeline |
| `name_hint="..."` | Name for the outlined function |

Entries in `optimizations=` must be written inline at the call site — the parser reads the
AST, so a list built up in a variable is not accepted. `pl.cross_core_slot` sizes the channel; explicit `pl.split_aiv` regions inside the scope describe per-lane work.

```python
with pl.at(level=pl.Level.CORE_GROUP,
           optimizations=[pl.cross_core_slot(slot_num=4)]):
    ...
```

Omitting `cross_core_slot` keeps the default ring depth of 2 slots per active direction —
enough to double-buffer the handoff while leaving on-chip room for the tiles themselves.
Raise it when the producing core should be able to run further ahead.

### SPMD

`pl.spmd(n)` runs the same kernel on `n` blocks. Two forms, differing in whether the body
reads the block index:

```python
# Dispatch form — the body launches a kernel defined elsewhere. `self.kernel`
# means this form needs @pl.program; from @pl.jit, use the loop form below.
with pl.spmd(4):
    out = self.kernel(a, b, out)
```

The loop form is the one a `@pl.jit` entry can write directly:

<!-- doctest: run -->
```python
@pl.jit
def spmd_add(
    a: pl.Tensor[[256, 128], pl.FP32],
    b: pl.Tensor[[256, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[256, 128], pl.FP32]],
):
    for i in pl.spmd(2):                    # `i` binds the block index
        off = i * 128
        out = pl.store(
            pl.add(pl.load(a, [off, 0], [128, 128]), pl.load(b, [off, 0], [128, 128])),
            [off, 0],
            out,
        )
    return out

out = torch.zeros(256, 128, dtype=torch.float32)
compiled = spmd_add.compile(X, Y, out, config=CFG)
compiled(X, Y, out, config=CFG)
torch.testing.assert_close(out, X + Y, rtol=1e-4, atol=1e-4)
```

A `with pl.spmd(n):` body that neither reads the block index nor dispatches a kernel is
rejected — every block would be doing identical work.

When a hard `pl.system.syncall` is involved, size the launch from the device rather than
from a literal: pass `pl.system.available_cluster_count()` (mixed or cube-only kernels) or
`pl.system.available_aiv_count()` (vector-only), written inline at the call site.

### Clusters and AIV lanes

`with pl.cluster():` groups AIC and AIV kernels so they are co-scheduled on the same
physical cluster, producing a `Group` function.

`for aiv_id in pl.split_aiv(2, mode=...):` splits one region across the two AIV lanes. It
belongs to mixed-kernel programming — AIC and AIV cooperating inside one function — which
the tutorials chapter covers end to end.

`mode=` picks how the two lanes divide the work:

| `mode=` | Each lane gets |
| ------- | -------------- |
| `pl.SplitMode.UP_DOWN` / `LEFT_RIGHT` | Explicit shard/gather splits/joins rows or columns; author the body per lane |
| `pl.SplitMode.NONE` | The **full** body; you dispatch disjoint work via `aiv_id` — task-parallel |

The region never implicitly halves compute tiles or rewrites load/store offsets, even without a crossing. Use the lane ID to author disjoint slices and output addresses.

**Opening one region changes the rules for the whole function.** The regions then own
every placement decision for vector work, so vector compute has to live inside a region:

```python
with pl.at(level=pl.Level.CORE_GROUP):
    for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.NONE):
        ...                                    # phase 1 — per-lane work via aiv_id
    pl.system.syncall(core_type=pl.KernelType.MIX)  # barrier: outside, runs on both
    mm = pl.matmul(q, k)                       # cube work: outside, runs on AIC
    for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
        out = pl.add(pl.aiv_shard(mm), bias)   # phase 2 — full-width vector work
```

One region per vector phase. `mode=NONE` is the wrapper for a phase you do **not** want
halved: both lanes run the full body, which is what un-regioned vector code did anyway, so
wrapping it changes the text and not the execution. Cube ops and barriers stay outside.

`mm` is cube-produced and read on the vector lane, so it crosses the AIC/AIV boundary —
`pl.aiv_shard` is what says so. The next section explains why that is required.

A function with **no** `pl.split_aiv` at all is unaffected — write it exactly as before.

**Every crossing in one function must agree on split-vs-no-split.** All the
`pl.aiv_shard` / `pl.aic_gather` calls in a function ride a single cross-core pipe, and the
hardware fixes that pipe as either split or un-split for its whole lifetime. So a
`mode=NONE` region that crosses the boundary cannot sit beside an `UP_DOWN` or `LEFT_RIGHT`
region that also crosses it:

```python
for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
    a = pl.exp(pl.aiv_shard(mm0))         # crossing, no split
for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
    b = pl.exp(pl.aiv_shard(mm1))         # crossing, split      -> rejected
```

Two **different** split axes are fine, because the axis is chosen per transfer — only
split-vs-no-split belongs to the pipe:

```python
for r in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
    a = pl.exp(pl.aiv_shard(mm0))
for c in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
    b = pl.exp(pl.aiv_shard(mm1))         # accepted
```

A region that carries **no** crossing is free to use any mode — the `mode=NONE` region that
only pins a `pld.system.notify` to the vector lane never touches the pipe. When two phases
genuinely need different transports, put them in separate `pl.at(level=pl.Level.CORE_GROUP)`
scopes: each becomes its own function, and so gets its own pipe.

### Name every tile that crosses a region edge

**Once a function opens a region, a tile crossing a region edge must say so.** The
boundary between the two cores is yours to place in manual mode, so the compiler stops
choosing it for you:

| Direction | Where it is written | Op |
| --------- | ------------------- | -- |
| Cube value read on the vector lane (C->V) | at the top of the region | `pl.aiv_shard(x)` |
| Vector value read on the cube lane (V->C) | inside the region, before the read | `pl.aic_gather(x)` |

```python
mm = pl.matmul(q, k)                        # cube, outside every region
for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.NONE):
    v = pl.exp(pl.aiv_shard(mm))            # C->V: named
    kv = pl.aic_gather(v)                   # V->C: named
out = pl.matmul(kv, w)                      # cube again, outside
```

Drop either call and the crossing still *works* — the compiler emits the same transfer
either way — but it is then a boundary nobody chose, in a program whose whole point is
that you chose it. So it is rejected instead; the diagnostic names the value and the op
that reads it.

**In a `mode=NONE` region both ops cross without splitting.** There is no split axis to
halve or re-join, so the shape passes through unchanged — `pl.aiv_shard` of a `[128, 128]`
tile is a `[128, 128]` tile. Only in `UP_DOWN` / `LEFT_RIGHT` do they also halve (shard)
and re-join (gather).

**Only gather a value both AIV lanes agree on.** The hardware requires both sub-lanes to
take part in a no-split handshake, and they share one destination slot with no per-lane
offset. Nothing arbitrates between them: both lanes push, so if they hold *different*
values the cube receives an **unspecified** one of the two. Not lane 0's — unspecified.

There is no way to select a lane here. Guarding the *production* of the value does not
help: lane 1 still reaches the push and still sends whatever its tile holds. So a
`pl.aic_gather` out of a `mode=NONE` region is well-defined only when the value is
lane-uniform — computed identically on both lanes, or made identical before the gather. If
the lanes must contribute different data to the cube, this construct cannot express it;
route it through GM and order it yourself, or use a data-parallel (`UP_DOWN` /
`LEFT_RIGHT`) region, where each lane owns a declared half and the gather re-joins them.

The compiler does not check any of this.

**For a GM handoff, use the shared tensor directly.** On A5, write the Cube store and
the dependent Vector load or store in program order. When the compiler can match the
shared GM parameter and control flow, it forwards the tile or inserts matching intra-block
events. For example, if a Cube loop or branch finishes before the first Vector access,
the cores synchronize once after the loop or branch, even when the loop runs zero times.
Leave this handoff to the compiler. Adding `pl.system.syncall` can make it reject the
kernel. See the [A5 GM access rules](../../dev/passes/26-expand_mixed_kernel.md#storeload-cross-lane-dependencies).

On A2/A3, the automatic handshake covers a single Cube store followed by a Vector load
of the same GM tensor in the same body or a nested body. A Cube read of data written by
Vector, or a communication op such as `pld.tensor.put` reading the buffer, needs an
explicit handoff. If A5 cannot match the shared address or the event sequence, use
separate AIC and AIV kernels with matching signals and waits.

### Put cross-rank comm ops in a region

A region also decides placement for ops that have no lane of their own.
`pld.system.notify` is core-agnostic — the hardware runs TNOTIFY on either core —
so in a kernel that mixes cube and vector work the compiler emits it on **both**
the AIC and the AIV lane. Wrap the comm phase in a region and it is pinned to the
vector lane instead:

```python
for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
    pld.tensor.put(dst=win, peer=peer, src=out,
                   dst_offsets=[0, 0], src_offsets=[0, 0], shape=[16, 256])
    pld.system.notify(target=sig, peer=peer, offsets=[0, 0], value=1,
                      op=pld.NotifyOp.AtomicAdd)
```

The cube copy is the dangerous one: the AIC lane can reach the notify before the
AIV lane's put has landed the data, publishing a signal for bytes that are not
there yet. A region removes it.

### Shard once-only side effects across the two AIV lanes

**A `mode=NONE` region body runs on BOTH AIV sub-lanes.** That is the whole point
of the mode — the region is not "one lane", it is two lanes running the same
code, and you dispatch the disjoint work with the loop's `aiv_id`. The snippet
above is therefore still incomplete: it fires *one* notify per lane, i.e. **two**
notifies for the same peer.

An op whose side effect must happen once per logical occurrence — a
`pld.system.notify` above all — must be either **sharded by `aiv_id`** or
**guarded to one lane**:

```python
# sharded: each lane takes a different set of peers
for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.NONE):
    for owner in pl.range(aiv_id, NUM_PEERS, 2):
        pld.system.notify(target=sig, peer=owner, offsets=[0, 0], value=1,
                          op=pld.NotifyOp.AtomicAdd)

# guarded: lane 0 does it, lane 1 skips
for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.NONE):
    if aiv_id == 0:
        pld.system.notify(target=sig, peer=peer, offsets=[0, 0], value=1,
                          op=pld.NotifyOp.AtomicAdd)
```

**The guarded form carries an ordering obligation the sharded one does not.**
The two AIV lanes run asynchronously — nothing orders lane 0 against lane 1. So
a lane-0-guarded notify may publish *before* lane 1's writes have landed, and
the peer then reads data that is still in flight. It is safe only when the data
the signal releases was written by lane 0 itself. If lane 1 contributes any of
it, order the two lanes explicitly before the notify, or prefer the sharded form
— there each lane releases only what it wrote, so the question does not arise.

**What goes wrong without it.** `NotifyOp.AtomicAdd` accumulates into the peer's
slot. Two lanes notifying the *same* peer make that rank's counter read `2` when
one rank has arrived. A `pld.system.wait` waiting for two arrivals is released by
one — so that rank runs ahead and reads a buffer whose data has not landed. The
symptom is wrong numbers on one rank, intermittently, at multi-rank runtime; it
does not reproduce on one rank and it does not look like a synchronisation bug.

### What the compiler does and does not do here

| Behaviour | What it means |
| --------- | ------------- |
| **Does** | Keeps a region's comm ops off the **cube** lane. Outside a region they are duplicated onto the AIC lane as well. |
| **Does not** | Check the lane-sharding. A notify that both AIV lanes run against the same peer compiles cleanly and **is not diagnosed**. |

The compiler cannot diagnose it: the correct form and the wrong form produce the
same single statement in the AIV function, differing only in whether `aiv_id`
reached the call's arguments. Getting this right is the author's job.

### Cross-lane ordering is yours too

For dependencies **between hardware pipelines on one core**, use
`pl.system.set_flag(src_pipe, dst_pipe, event_id=0, *, core_type=None)` after the
producer and `pl.system.wait_flag(src_pipe, dst_pipe, event_id=0, *, core_type=None)`
before the consumer. For example, an AIV load on MTE2 followed by vector work
can use:

```python
a = pl.tile.load(input_a, [0, 0], [16, 16])
pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
b = pl.tile.load(input_b, [0, 0], [16, 16])  # Used later with its own synchronization
pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
result = pl.tile.adds(a, 1.0)
```

MTE2 signals after loading `a`. The wait gates V, so V can compute `result`
while the unrelated load of `b` continues. Source order alone does not imply
completion order between these pipelines.

Both calls are side-effect statements. The three identifiers must match in a
pair. Source and destination must be different concrete `pl.PipeType` values;
`ALL` is not an event endpoint. A literal event ID is 0 through 7. An INDEX
scalar can select an event ID at runtime, but must evaluate to 0 through 7.
Each flag is consumed by one wait, so loops that reuse a slot must finish its
previous handshake first. In a mixed InCore function, pass
`core_type=pl.KernelType.AIC` or `AIV` to keep the call on that kernel;
otherwise it is emitted on both. These operations do not synchronize AIC with
AIV and do not publish GM cache lines. PTOAS's current automatic sync pass
skips a function containing static explicit flags, so the author must provide
all required pipeline dependencies in that function. Dynamic-only flags do not
currently trigger that skip in PTOAS; use a static flag pair when taking over
sync placement for the whole function.
Keep explicit flags outside `pl.pipeline` loops. Pipeline scheduling cannot yet
preserve their authored order, so PyPTO rejects either flag in such a loop.
Use `pl.range` when manually synchronizing work inside a loop.

On A5, the AIC matrix and FIX pipes can also acquire/release an explicit
hardware buffer token with `pl.system.get_buf(buf_id, pipe=...)` and
`pl.system.rls_buf(buf_id, pipe=...)`. These lower to mode-0 buffer locks;
`pipe` is either `pl.PipeType.M` or `pl.PipeType.FIX`, and the ID is a
literal in [0, 31] or a dynamic INDEX scalar in the same range. For example,
a rotating L0C accumulator can be protected by the same token on M
while producing it and on FIX while consuming it. The author controls token
allocation, paired acquire/release, and all other pipe dependencies.
Use `pl.range`, not `pl.pipeline`, for manually synchronized loops.

For explicit L1→L0 storage assignment, `pl.tile.extract_into(dst, src, row, col)`
(A5) writes a standard TEXTRACT directly into an existing full-valid Left or Right
tile, including a contiguous physical slot view of a larger parent tile.
Consume the returned SSA alias of `dst`; for a parent window, assemble that alias
back into the parent. Use `pl.tile.extract` to allocate a new result.
It does not implement a smaller half extract retaining a larger parent's pitch.

For a pipeline barrier, use `pl.system.barrier(*, pipe)`. The required keyword
accepts any `pl.PipeType` member. A single-pipe barrier orders preceding and
following work on that pipeline, which is the cheap way to order a buffer reuse
against an in-flight transfer without spending an event slot. A barrier drains
a *pipe*, not an operation, so pick the pipe your transfer rides: `MTE2` for
GM → UB/L1 loads, `MTE3` for UB → GM stores (and the A5 UB → L1 route), `MTE1`
for the L1 → L0A/L0B operand feed, `FIX` for the L0C writeback. `ALL` waits for
preceding work
across all pipelines on the current core. For example, an `ALL` barrier after
both loads above would wait for `b` as well as `a` before vector computation.
Barriers neither allocate nor consume event slots; an outstanding `set_flag`
still requires its matching `wait_flag`.

Migrate removed APIs to the unified spelling:

| Removed call | Unified call |
| ------------ | ------------ |
| `pl.system.bar_v()` | `pl.system.barrier(pipe=pl.PipeType.V)` |
| `pl.system.bar_m()` | `pl.system.barrier(pipe=pl.PipeType.M)` |
| `pl.system.bar_all()` | `pl.system.barrier(pipe=pl.PipeType.ALL)` |

The old wrappers are no longer available. The Python IR printer emits the unified
spelling for all three forms, with the same internal IR and native barriers.
`ALL` does not synchronize different cores; cross-core arrival uses
`pl.system.syncall(...)` as described below.

### Choosing a synchronization primitive

`pl.system` exposes five mechanisms. They are not interchangeable — each orders a
different thing, and only two of them cost an event slot.

| Primitive | What it orders | Scope | Event slot | Use it when |
| --------- | -------------- | ----- | ---------- | ----------- |
| `barrier(pipe=...)` | Drains one hardware pipeline: everything already issued on that pipe completes before anything after it | One core, one pipe | No | You need a coarse "this pipe is done" fence, and the dependency you are ordering is *on that pipe* |
| `barrier(pipe=pl.PipeType.ALL)` | Drains every pipeline on the current core | One core, all pipes | No | The phases touch several pipes and you do not want to enumerate them |
| `set_flag` / `wait_flag` | One directed producer → consumer handoff between two pipes | One core, two pipes | Yes (0-7) | You want to order *one* dependency without stalling the whole pipe — strictly cheaper at runtime than a barrier, strictly more expensive in slots |
| `sync_set` / `sync_wait` | A directed event between the cube and vector **cores** | Cross-core, one direction | Yes | Two lanes must hand off explicitly and you are writing the protocol yourself |
| `syncall(...)` | Arrival of every participating core | Cross-core, all participants | No | All cores must reach the same point; note it orders *arrival only*, not data visibility |
| `fence()` | Makes global-memory writes visible | One core, GM | No | A GM buffer is written by one lane and read by another; pair it with cache maintenance |

Two distinctions are worth keeping straight:

- **Barrier vs. flag pair — not interchangeable.** A barrier drains *one pipe*; a flag
  pair orders *one producer → consumer dependency between two pipes*. A barrier is
  therefore **not** a drop-in replacement for a flag pair on a cross-pipeline handoff:
  draining MTE3 says the stores issued so far have completed, it does not by itself gate
  a vector consumer. Reach for a barrier at a phase boundary on a single pipe, a flag
  pair (or `ALL`) for a cross-pipeline handoff. This matters most in a function that
  already contains static flags, where PTOAS skips automatic synchronization and your
  explicit ordering is the only ordering.
- **`barrier(ALL)` vs. `syncall`.** `ALL` is *one core, every pipe*. `syncall` is *every
  core, arrival only*. Neither implies the other, and neither makes GM writes visible —
  that is `fence()` plus cache maintenance.

`PipeType.S` is accepted for completeness but orders nothing in practice: both of
PTOAS's synchronization allocators treat a scalar-to-scalar pair as already ordered
on every architecture, so the scalar pipe sequences its own operations. It is
expressible and reaches the emitted code; it just buys you nothing.

Barriers are **rejected inside `pl.pipeline`**, exactly as explicit flags are: a barrier
has no operand, so pipeline scheduling has no dependency edge to hold it in place and
could order it before the transfer it was written to follow. Use `pl.range` when you need
to place one inside a loop.

### Barriers inside a mixed kernel

A mixed InCore function is expanded into two kernels, an AIC and an AIV one, and the two
lanes own different pipelines: FIX and MTE1 are cube-side, V is vector-side. A barrier
carries no operand, so nothing in it says which lane it belongs to — by default it is
duplicated into **both** kernels, and the lane that does not own the pipe executes a
barrier for a pipe it never uses.

Pin it with `core_type`, the same keyword `set_flag` / `wait_flag` take:

```python
pl.system.barrier(pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)   # cube lane only
pl.system.barrier(pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)     # vector lane only
```

Omit `core_type` in a function already typed `AIC` or `AIV`: there is only one kernel to
land in, so there is nothing to disambiguate. `KernelType.MIX` is rejected — it names a
participant set, which is meaningful for `syncall` but not for a single-core pipe drain;
omitting the keyword is how a barrier reaches both lanes.

AIC and AIV run **asynchronously**. An explicit handoff is needed, for example, when
Cube writes a GM buffer that `pld.tensor.put` reads on the Vector lane. To order that
handoff with `syncall`, publish the producer's cache lines and complete a GM fence before
the barrier, then invalidate the consumer's cache before it reads. The tensor-region
form of `pl.system.cacheinvalid` covers only the line containing the view's base address.

The conservative sequence below uses whole-GM cache maintenance and the soft barrier, so
it is safe for multi-cache-line buffers and partial occupancy. `sync_ws` is an exclusive,
zero-initialized 16-element `INT32` GM tensor, and `participant_count` is the total number
of participating AIC and AIV cores.

```python
pl.system.cacheinvalid()  # publish all producer cache lines
pl.system.fence()         # wait until they are visible in GM
pl.system.syncall(
    mode=pl.SyncAllMode.SOFT,
    core_type=pl.KernelType.MIX,
    gm_workspace=sync_ws,
    used_cores=participant_count,
)                         # synchronize arrival only
pl.system.cacheinvalid()  # consumer invalidates before reading
```

For a finer handoff than a whole-barrier rendezvous, `pl.system.sync_set` / `pl.system.sync_wait`
raise and await a single cross-core event. In a **mixed** InCore kernel, pin each one to the lane
that must run it with `core_type=pl.KernelType.AIC` or `core_type=pl.KernelType.AIV`; in an
explicitly typed AIC or AIV kernel the lane is already known, so omit the argument.

```python
pl.system.sync_set(0, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)   # raised on AIV
pl.system.sync_wait(0, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)    # awaited on AIC
```

## Edge Cases

> **Fatal pitfall:** `pl.spmd` is an assertion, not a request. You are telling the compiler
> the blocks are independent. If they are not, the result is a race — not a diagnostic.

| Symptom | Likely cause | Fix |
| ------- | ------------ | --- |
| **`Misplaced tensor op ... should be inside InCore block`** | Operators sit directly in the `@pl.jit` body | Wrap them in `with pl.at(level=pl.Level.CORE_GROUP):` |
| **`with pl.spmd(n):` body rejected** | It neither reads the block index nor dispatches a kernel | Read `pl.tile.get_block_idx()`, or call a kernel |
| **Most `pl.write` stores vanish, a different set each run** | Concurrent instances write different elements of one 64-byte cache line — the line, not the element, is what reaches DDR | Give each instance whole 64-byte lines, or write from `pl.spmd(1)`; see [Memory](03-memory.md#scalar-writes-from-concurrent-task-instances) |
| **`optimizations=` rejected** | Built up in a variable — the parser reads the AST | Write the list inline at the call site |
| **Printed IR cannot be reparsed** | A device-size query was bound to a name before use | Write the call inline where it is used |
| **`vector op '...' sits outside every pl.split_aiv region`** | The function opens a region, so the regions own vector placement | Wrap that phase in `for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):` |
| **`cube op '...' inside a pl.split_aiv region`** | A region body is AIV work | Move the `pl.matmul` out of the region |
| **`'x' is produced on the CUBE lane ... reads it on the VECTOR lane inside one`** | An unnamed C->V crossing into a region | Read it as `pl.aiv_shard(x)` at the top of the region |
| **`'x' is defined inside a pl.split_aiv region but ... reads it on the CUBE lane outside`** | An unnamed V->C crossing out of a region | Gather it inside the region: `x = pl.aic_gather(x)` |
| **`'tile.aiv_shard' operand is in Vec, but it transfers a cube-produced value`** (or `'... operand ... is produced on the VECTOR lane by 'tile.full''`) | `pl.aiv_shard` of a value the AIV lane produced (`pl.full` / `pl.load`) — it already lives on the vector lane, so there is no crossing to name | Drop the `pl.aiv_shard`: author the value at the per-lane extent inside the region, or lane-localize the load with the region's `aiv_id` |
| **`'pl.aiv_shard' crosses the AIC/AIV boundary under ... but ... earlier in this function crosses it under ...`** | One function's crossings mix `mode=NONE` with a split mode; they share one cross-core pipe | Make every crossing agree on split-vs-no-split, drop the crossing from one region, or split the phases into separate `pl.at(level=pl.Level.CORE_GROUP)` scopes |
| **The cube reads one lane's value at random** | A V->C crossing out of a `mode=NONE` region — both lanes push, one shared slot, no arbitration, **not diagnosed** | Gather only a lane-uniform value; use a data-parallel region if the lanes hold different halves |
| **A peer's signal counter reads twice what it should** | Both AIV lanes ran the same `pld.system.notify` — **not diagnosed** | Shard the notify by `aiv_id`, or guard it with `if aiv_id == 0:` |
| **A rank reads stale data after its `pld.system.wait` returns** | Either the double-notify above, or an incomplete cache-publication/fence/barrier/invalidation sequence between the cube and vector phases | Shard the notify; add the full GM handoff sequence |

## See Also

- [Functions and Programs](01-functions.md) — the alternative to `pl.at`: a separate `@pl.jit.incore` function.
- [Control Flow](02-control-flow.md) — the loops these scopes sit inside.
- [Memory and Data Movement](03-memory.md) — what the placed code does with buffers.
- [Tasks and Ordering](../tasks/index.md) — when the placed work runs relative to everything else.
- [OutlineIncoreScopes](../../dev/passes/10-outline_incore_scopes.md) — how `pl.at` becomes a function.
- [ExpandMixedKernel](../../dev/passes/26-expand_mixed_kernel.md) — what `pl.split` drives.

## SIMT: scalar threads inside an AIV kernel

Use `pl.simt_scope` inside `@pl.jit.aiv` for per-element indexing, irregular
control flow, warp collectives, or scalar atomics on A5. Tile operations belong
outside the scope; ordinary regular Tile/SIMD computation remains a useful
baseline when comparing performance. A SIMT block is local to the AIV caller;
`dims` does not create runtime tasks or distribute work across AIV cores.

Import `pypto.language as pl`, then write a device helper and a JIT entry:

```python
@pl.jit.aiv
def copy_aiv(src: pl.Tensor[[1, 32], pl.FP32],
             dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
             valid: pl.Scalar[pl.INT32]):
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        if tid < valid:
            value = pl.simt.load(src, (0, tid))
            pl.simt.store(dst, (0, tid), value)
    return dst

@pl.jit
def copy(src: pl.Tensor[[1, 32], pl.FP32],
         dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
         valid: pl.Scalar[pl.INT32]):
    return copy_aiv(src, dst, valid)
```

Here the caller supplies `0 <= valid <= 32` and initialized `dst` storage.
Indices are not automatically bounds-checked. Threads outside the valid range
do nothing, so the output tail retains its previous values. Use `InOut`, not
`Out`, for partially updated GM storage. SIMT stores must match the storage
dtype; use `pl.cast(value, pl.INT32)` when index arithmetic produces a value to
store in an INT32 tensor.

- `dims=(x, y, z)` contains positive compile-time integers, with a product up to
  2,048. Resource limits are inferred; do not supply register/thread limits.
- Query `thread_idx` and `block_dim` with `pl.simt.Axis.X/Y/Z`. For a flattened
  index, use `x + block_dim(X) * (y + block_dim(Y) * z)`. A block can process
  more elements with `pl.range(linear, valid, total_threads)`.
- Scalar locals are private to each thread and cannot escape the scope.
  Writable storage captures are rebound automatically. GM aliases observe the
  same updated memory; a saved Tile value preserves its old version.
- Build views outside the scope. Tensor subviews retain physical strides and
  their nonzero origin. Borrowed UB slice/reshape views require materialization
  with `pl.tile.extract` before launch; see the [storage limits](../../dev/codegen/05-simt-lowering.md).
- Sliced Tensor arguments crossing an AIV function boundary require static
  physical strides that agree at every call to that parameter. For varying
  pitches, pass the full parent and use parent-relative indices in the helper.
- FP32/INT32 storage is supported. CPU simulation, packed values, nested SIMT,
  launch inside `reg_scope`, and early `return`/`break`/`continue` are unsupported.
  `syncthreads` must be reached unconditionally; a fence alone is not a rendezvous.

Compile with `RunConfig(backend_type=BackendType.Ascend950,
execution_mode=ExecutionMode.ONBOARD)`. Compiling does not reserve a device;
run only on an allocated A5 device. The runnable examples default to compile-only:

| Example | Use case |
| ------- | -------- |
| [Strided copy](../../../../examples/advanced/07_simt_strided_copy.py) | Three-dimensional threads, GM subviews with different row pitches, two outputs and preserved guards/tails |
| [Warp compaction](../../../../examples/advanced/04_simt_compaction.py) | Stable indices/counts using ballot or shuffle scan |
| [Mixed row update](../../../../examples/advanced/06_simt_row_update.py) | Tile producer → SIMT update → Tile consumer, old Tile preservation and SIMD comparison |
| [Atomic histogram](../../../../examples/advanced/08_simt_atomic_histogram.py) | Contending atomic counts, old-value tickets and bitwise membership masks |
| [Scalar conversion](../../../../examples/advanced/09_simt_scalar_conversion.py) | FP16/BF16 conversion, explicit integer rounding, FP32 bitcast and sign-bit manipulation |

```bash
python examples/advanced/07_simt_strided_copy.py --dims 8 4 8 --valid 257
python examples/advanced/08_simt_atomic_histogram.py --valid 47
python examples/advanced/09_simt_scalar_conversion.py --valid 47
task-submit --device auto --max-time 600 --run \
  'python examples/advanced/07_simt_strided_copy.py --device "$TASK_DEVICE" --dims 8 4 8 --valid 257'
```

Use the configured project environment for both commands. See the
[API contracts](../../dev/ir/11-simt.md) for supported math, warp, atomic and
synchronization operations, and [native acceptance](../../dev/codegen/05-simt-lowering.md)
for compilation versus hardware evidence.

The histogram initializes its counters and masks on the host. `atomic_add`
returns a unique per-bin ticket in unspecified thread order. `atomic_or` accumulates
16 input-position classes per bin, even though its return value is unused.
The conversion example uses finite inputs with rounding ties, signed zero and
FP16 overflow. It explicitly clips to the FP16 finite range before `ftof`;
`ftoi` contrasts truncation with nearest-even rounding, while `bitcast` preserves
the FP32 representation. Both examples accept `--valid` from 0 to 64 and print
the results when run with `--device`.

Use `pl.simt.lanemask_lt()` to select physical lanes below the caller, as in the
compaction example. `bitcast` preserves FP32/INT32 bits; `atomic_sub` and INT32
`atomic_and/or/xor` update initialized GM/UB storage. Min/max atomics and redux
accept `unsigned=True` for INT32 carriers. Shuffle `bound` narrows the source
window without changing its default width. See the [coverage matrix](../../dev/codegen/06-simt-interface-coverage.md)
for validation evidence and remaining limitations.
