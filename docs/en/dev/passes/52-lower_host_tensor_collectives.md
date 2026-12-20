# LowerHostTensorCollectives Pass

## Overview

`LowerHostTensorCollectives` rewrites host-orchestrator calls to
`pld.tensor.allreduce`, `pld.tensor.barrier`, `pld.tensor.broadcast`,
`pld.tensor.reduce_scatter`, `pld.tensor.allgather`,
`pld.tensor.all_to_all`, and `pld.tensor.all_to_all_v` into compiler-internal
builtin chip dispatches. It runs
after [`MaterializeCommDomainScopes`](50-materialize_comm_domain_scopes.md), so
each window-bound data tensor and explicit or synthesized signal tensor already has a
`WindowBuffer` back-reference and belongs to an inferred communication domain.

The pass does not change non-host functions. InCore allreduce calls continue to
use [`LowerCompositeOps`](15-lower_composite_ops.md).

## Position in the pipeline

```text
... -> SynthesizeAllReduceSignals -> MaterializeCommDomainScopes -> LowerHostTensorCollectives -> MaterializeDistTensorCtx -> Simplify (final) -> MaterializeRuntimeScopes
```

The final `Simplify` runs after this pass so any generated loop bounds or
constant expressions can still be folded before runtime scopes are inserted.

## Behavior

For a host-orchestrator call:

```python
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)
data = pld.tensor.allreduce(data, ring_signal, op=pld.ReduceOp.Sum, mode="ring", core_num=4)
signal = pld.tensor.barrier(signal)
data = pld.tensor.broadcast(data, signal, root=0)
data = pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
data = pld.tensor.allgather(stage, data, signal)
data = pld.tensor.all_to_all(stage, data, signal)
data = pld.tensor.all_to_all_v(input, target, signal, send_counts, recv_counts)
```

`pld.tensor.allreduce` dispatches on its `mode` kwarg: the default
`mode="mesh"` lowers to `builtin.tensor.allreduce`, while `mode="ring"` lowers
to `builtin.tensor.allreduce_ring`. Any other value is rejected as a user
error.

For `allgather` / `all_to_all` / `all_to_all_v`, `stage`/`input` (TPUT source)
and `data`/`target` (result) must be two distinct windows. For `allgather` the
`stage` window holds only this rank's single chunk and is `[1, SIZE]`; for
`all_to_all` it carries one per-destination chunk per row and is
`[NR, SIZE]`; for `all_to_all_v` it carries one `MAX_RECV`-row capacity block
per destination and is `[NR*MAX_RECV, SIZE]`. In both `all_to_all` /
`all_to_all_v` cases `data`/`target` is the peers'-push-in result window.
`all_to_all_v` additionally requires `send_counts` (window-bound at this
layer; peers pull ONE word per rank from it, so the `[NR]` INT32 vector is all
the buffer must hold) and `recv_counts` (window-bound, filled by the kernel) —
the five window args may belong to different `CommDomainScopeStmt` domains,
and must be pairwise-distinct window allocations
(aliasing any pair is a cross-process race, whether data-vs-data,
data-vs-control, or control-vs-control).

The pass emits the corresponding `builtin.tensor.*` dispatch per participating
device (including `builtin.tensor.allreduce` /
`builtin.tensor.allreduce_ring`, `builtin.tensor.barrier`,
`builtin.tensor.broadcast`, `builtin.tensor.reduce_scatter`,
`builtin.tensor.allgather`, `builtin.tensor.all_to_all`, and
`builtin.tensor.all_to_all_v`). When the surrounding comm-domain scope has an
explicit device list, the pass emits a `SeqStmts`; otherwise it emits a
sequential `for r in
pld.system.world_size()` loop.

Each generated builtin call carries the collective-specific args and kwarg
attributes from the source `pld.tensor.*` call.  Window-bound INOUT tensors
are threaded through as-is; scalar kwarg values (`op`, `root`, `dtype`, and the
`core_num` of allreduce, broadcast, reduce_scatter, allgather, and all_to_all)
are forwarded to the builtin. `all_to_all_v`'s
`MAX_RECV` is not a lowering-time attribute: the HOST kernel derives it at
entry as `target.shape[0] / nranks` (the runtime comm-domain size), so no
per-`MAX_RECV` codegen variant mangling is needed and the block layout stays
consistent with the devices actually running.

Assignments preserve the user-facing rebind idiom by appending
`<result> = <original expr>` after the generated builtin calls.

## Printed form

The `builtin.tensor.*` operators are `internal_only` in the registry: no DSL
wrapper spells them, and the user-facing op-creation path rejects them by name.
The python printer still has to render them, and does so under the `pl.builtin`
namespace — the same `pl.` prefix it puts on any non-`pld` registered operator:

```python
for r_1 in pl.range(pl.const(0, pl.INT64), pld.system.world_size(), pl.const(1, pl.INT64)):
    pl.builtin.tensor.allreduce(
        data, signal, op=0, dtype=pl.FP32, core_num=1,
        attrs={"op": 0, "dtype": pl.FP32, "core_num": 1, "device": r_1,
               "arg_directions": [pl.adir.inout, pl.adir.inout]},
    )
```

The parser reads that spelling back (`ast_parser._parse_builtin_op`), so the
lowered dispatch survives print -> parse. It is a machine-only surface, scoped
to names actually registered under `builtin.`, and it accepts only what the
printer can write: the `device` and `arg_directions` attrs are required, since
orchestration codegen reads both back behind internal checks. A hand-written
call omitting them is rejected as a user error at parse time rather than
surfacing as a compiler-bug diagnostic during codegen. Write the composite
`pld.tensor.*` form instead.

Whole-program print/parse round-trip preserves the enclosing communication
scopes and window back-references through the private dump syntax documented in
[`MaterializeCommDomainScopes`](50-materialize_comm_domain_scopes.md#text-round-trip).
The parser restores this metadata directly, without rerunning materialization.

## Checks

The pass requires materialized `DistributedTensorType` views. Each remote
operand uses its own communication context, including signals and send counts.
The data/target domain selects the launch ranks (the signal domain for a barrier).
Domain compatibility is the caller's responsibility. Dispatch includes ordering
tokens for every domain touched, including local-only input/output domains. The host allreduce builtin supports
`ReduceOp.Sum`, `Max`, `Min`, and `Prod` over FP16 or FP32 data and arbitrary
positive element counts. It processes 256-element chunks and rounds ragged FP16
and FP32 load spans to 32 bytes without changing the logical tensor shape.
Its INT32 signal tensor may be rank-1 `[world_size]` or rank-2
`[world_size, signal_stride]`, with enough static capacity when the
participating device count is statically known. Because the signal is produced
by `pld.window`, it is packed by construction and the builtin indexes it as a
flat row-major array.

Mesh allreduce takes one signal lane per launched AIV block: a rank-1 signal is
valid only when `core_num == 1`, and a rank-2 signal needs a constant
`signal_stride >= core_num` (a wider stride is accepted, so an explicit signal
may carry spare lanes). `core_num` must also fit the configured backend's AIV
core count — the builtin is submitted as a standalone AIV kernel with
`require_sync_start`, so an over-subscribed launch could never be admitted and
would hang instead of failing. The bound is skipped when no backend is
configured (pure-IR tests). HOST mesh and ring accept positive compile-time
widths. Both entries set the block count and request synchronized startup.
The entry checks the bound rank count against the signal before submission.

`pld.tensor.broadcast` and `pld.tensor.reduce_scatter` use the same block-indexed
multicore launch for their HOST builtins. Their `core_num` is forwarded, a
rank-1 signal is valid only when `core_num == 1`, and a rank-2 signal needs a
constant `signal_stride >= core_num` (a wider stride is accepted). They are
submitted with `require_sync_start` and the same AIV capacity bound as mesh
allreduce: an over-subscribed launch is rejected before it can be admitted and
hang. InCore calls must keep `core_num == 1`; an InCore collective inside a
multi-block `pl.spmd` launch is rejected by `LowerCompositeOps` at compile time.
Use the HOST `core_num` path or the managed CHIP/L2 rail for multi-core.

`pld.tensor.allgather` and `pld.tensor.all_to_all` add the same
`core_num` HOST-builtin knob with a different **partition axis**. Where
broadcast / reduce_scatter blocks partition the data-row tile range, allgather /
all_to_all blocks partition the **destination peer range**: block `b` of
`active_blocks = min(block_num, signal_stride)` owns peers
`[b * NR / active_blocks, (b + 1) * NR / active_blocks)` and pushes to only
those peers. Slices may be of unequal size when `NR % active_blocks != 0`, with
self-push owned by whichever slice contains `my_rank`. The barrier is
symmetric per-block: block `b` publishes on every peer's lane
`[r, b]` and waits on local `[peer, b]`; the aggregate across blocks
`0..active_blocks-1` proves every rank's every block has completed, so
every peer has received every rank's chunk. Signal-shape and InCore
restrictions are the same as the other multicore host collectives.

Ring allreduce uses a rank-2 INT32 signal shaped `[2*NR-1, NR*S]`.
Each block owns `NR` columns, so `S >= core_num`. The one-block shape
`[2*NR-1, NR]` remains valid. A static row count fixes the intended rank count
even if the HOST loop bound is dynamic. The pass checks a known domain size
and the entry verifies the actual dimensions at runtime. Each block processes
a disjoint sequence of 256-element tiles in every chunk in both phases.
Ring allreduce partitions each rank's `src` into `NR` balanced,
potentially ragged chunks at runtime — chunk `r` spans `[floor(numel*r/NR), floor(numel*(r+1)/NR))` — so
`numel(src)` need not be divisible by `NR` and the host-ring `src` shape need not be statically
known. Every TPUT transfer is narrowed to its chunk's exact extent via the staging tile's valid
shape, so ragged and dynamic inputs are fully supported.

Ring allreduce currently supports only `ReduceOp.Sum` with `dtype=FP32`.
`ReduceOp.Max`, `ReduceOp.Min`, `ReduceOp.Prod`, and `FP16` are not yet available
with `mode="ring"`. Ring allreduce also supports at most 16 participating
devices (`world_size <= 16`).

The `builtin.tensor.allreduce_ring` kernel is **push-based**: data movement uses
`pto::comm::TPUT` (remote write) — the reduce-scatter phase accumulates into the
right neighbour's slot via `TPUT<AtomicAdd>`, and the allgather phase forwards
each finalized chunk with a non-atomic `TPUT`, mirroring the in-tree `allgather`
/ `all_to_all` host builtins.  Ordering is `pipe_barrier(PIPE_ALL)` around each
transfer plus `dsb(DSB_DDR)` before every `TNOTIFY` (not
`pto.fence.barrier_all`, which does not drain the MTE DMA pipe).  Cross-rank
synchronisation uses the O(1) `NeighborBarrier` (notify/wait the two ring
neighbours only) — safe on NPU because the TPUT write pipeline orders the data
ahead of the signal, which the old pull model (TLOAD/TSTORE) did not.

The ring kernel is **self-clearing**: after the final barrier its epilogue
restores every used barrier row to zero (a local `TNOTIFY(-1, AtomicAdd)` on
each credited cell — the two neighbour cells per round for `NeighborBarrier`,
all P−1 cells for the `RoundBarrier` fallback), so a single signal buffer can
be reused across back-to-back calls exactly like the other host builtins
(#2279).  For `nranks == 2` both neighbours collapse onto one peer, so that
single credited cell carries two +1s and is restored with two −1s.

All window operands of a HOST collective — data and signal alike — must
resolve to pairwise distinct `WindowBuffer` allocations. Two `pld.window()`
views over the same `alloc_window_buffer` are a cross-process data race under
in-kernel TPUT/notify: data-vs-data is a reduce overwrite, data-vs-control
races a notify/count write against a kernel read, and control-vs-control races
a notify against a count publish. `LowerHostTensorCollectives` rejects any
aliasing pair before emitting the builtin dispatch.

`broadcast`'s `root` kwarg is additionally bounds-checked when the
participating device count is statically known: on an explicit static device
subset it must satisfy `root < participating device count`. The fully-dynamic
"all device" domain cannot be checked at compile time (no device count is
known there) — the same documented limitation as the signal-capacity check.

Signals are reusable for the self-clearing host builtins: those kernels clear
their barrier cells after every call (credit-barrier epilogue), so one
synthesized or user-allocated signal can back any number of consecutive or
loop-carried collective calls without re-allocation. `all_to_all_v`'s signal is
reusable too, through a different mechanism: its builtin kernel is the one
**two-round** credit barrier (+1 / `Ge(1)` before the pull, +1 / `Ge(2)` after
the push, a single `AtomicAdd(-2)` per local slot in the epilogue), so a
consecutive call leaves no stale satisfied cell behind.

`all_to_all_v` calls inside a `for`/`while` loop in `host_orch` are still
rejected up front by
[`MaterializeCommDomainScopes`](50-materialize_comm_domain_scopes.md), which
runs immediately before this pass — a compiler limitation (dynamic
re-invocation would need loop-carried window lifetime management), not a
property of the signal, and the same restriction `LowerCompositeOps` enforces
on the InCore path. On an explicit static device subset, `all_to_all_v`'s
signal follows the generic capacity bound — `shape[0] >=` the participating
device count — and `MAX_RECV` is derived at kernel entry from
`target.shape[0] / nranks` (the runtime rank count), never from the signal
shape.

## Pass properties

| Field | Value |
| ----- | ----- |
| `required` | `{IRProperty::CommDomainScopesMaterialized}` |
| `produced` | `{IRProperty::CommDomainScopesMaterialized}` |
| `invalidated` | `{}` |

## Reference

- Source: [src/ir/transforms/lower_host_tensor_collectives_pass.cpp](../../../../src/ir/transforms/lower_host_tensor_collectives_pass.cpp)
- Header: [include/pypto/ir/transforms/passes.h](../../../../include/pypto/ir/transforms/passes.h)
- Tests: [tests/ut/ir/transforms/test_lower_host_tensor_collectives.py](../../../../tests/ut/ir/transforms/test_lower_host_tensor_collectives.py)

## Indexed A5 URMA exchange

`pld.tensor.indexed_all_to_all_v` supports L2 orchestration only. Calls directly
from a HOST orchestrator are rejected before window resolution.

## HOST multi-core allgather partition

`core_num` selects the number of AIV blocks the HOST allgather builtin uses.
Unlike the broadcast / reduce_scatter builtins — whose blocks partition the
data-row tile range — allgather's blocks partition the **destination peer
range**: block `b` of `active_blocks = min(block_num, signal_stride)` owns
peers `[b * NR / active_blocks, (b + 1) * NR / active_blocks)` and pushes this
rank's chunk into those peers' `target[my_rank, :]`. Slices may be of unequal
size when `NR % active_blocks != 0`, with the "include self (HCCL identity)"
push naturally owned by whichever slice contains `my_rank`.

The barrier is symmetric per-block: block `b` publishes on every peer's lane
`[r, b]` and waits on local `[peer, b]` for every peer; the aggregate across
blocks `0..active_blocks-1` is "every rank's every block has completed".

`core_num` must be a positive compile-time int no larger than the configured
backend's AIV core count. InCore calls must keep `core_num == 1`; an InCore
collective inside a multi-block `pl.spmd` launch is rejected by
`LowerCompositeOps` at compile time.

The InCore lowering is stricter than the deducer on one point: its barrier
indexes one cell per rank, so it requires `signal` to be 2D `[NR, 1]`
(`ValidateMeshSignalShape`). A `[NR, 1]` signal therefore satisfies both paths,
while a rank-one `[NR]` signal is HOST-only. Ring `allreduce` requires
`[2*NR-1, NR*S]`, including the final return-barrier row. For every supported
`NR >= 2`, this exceeds the `NR` rows required by allgather on both paths.
Use separate signals even for two ranks, where the one-block ring needs `[3, 2]`.
