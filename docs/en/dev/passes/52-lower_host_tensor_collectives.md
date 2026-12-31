# LowerHostTensorCollectives Pass

## Overview

`LowerHostTensorCollectives` rewrites host-orchestrator calls to
`pld.tensor.allreduce`, `pld.tensor.barrier`, `pld.tensor.broadcast`,
`pld.tensor.reduce_scatter`, `pld.tensor.allgather`,
`pld.tensor.all_to_all`, and `pld.tensor.all_to_all_v` into HOST SPMD calls
to compiler-generated wrappers. It runs
after [`MaterializeCommDomainScopes`](42-materialize_comm_domain_scopes.md), so
each window-bound data tensor and explicit or synthesized signal tensor already has a
`WindowBuffer` back-reference and belongs to an inferred communication domain.

The pass does not change non-host functions. InCore allreduce calls continue to
use [`LowerCompositeOps`](15-lower_composite_ops.md).

## Position in the pipeline

```text
... -> ExpandManualPhaseFence -> LowerHostTensorCollectives -> MaterializeDistTensorCtx -> Simplify -> LegalizeGraphBoundary -> MaterializeRuntimeScopes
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

The pass constructs the [outlined HOST SPMD form](11-outline_cluster_scopes.md#host-spmd-dispatch)
directly. The outer call carries the window arguments, access directions and
ordered workers of the data or target domain (the signal domain for a barrier).
An explicit subgroup keeps its worker IDs. An empty `workers` list on a
compiler-generated collective means `range(world_size)` at runtime. User
`pld.spmd` scopes still require a nonempty static worker list.

Each `FunctionType.Spmd` wrapper has `dispatch_level="HOST"` and one
`builtin.tensor.*` call. The wrapper takes read-only tensors before writable
ones and passes them to the builtin in kernel argument order. Window handles
remain valid across the in-place writes. The standard HOST SPMD emitter
builds one `GroupTaskArgs` and calls `orch.submit_next_level_group` once.
The builtin selects a template-backed CHIP entry and its scalar layout.
Communication contexts follow remote operands in kernel order, including
repeated contexts when operands share a domain.

Simpler schedules the Group as one dependency node. Suppose rank 0 is still
waiting for an input of collective A and independent collective B is ready.
If B goes first, all participating ranks enter B first. No rank can enter A
while a peer enters B in the opposite order. This gives blocking builtins a
consistent dispatch order without requiring simultaneous kernel entry.

Each generated builtin call carries the collective-specific args and kwarg
attributes from the source `pld.tensor.*` call.  Window-bound INOUT tensors
are threaded through as-is; scalar kwarg values (`op`, `root`, `dtype`, and the
`core_num` of allreduce, broadcast, and reduce_scatter) are forwarded to the
builtin. `all_to_all_v`'s
`MAX_RECV` is not a lowering-time attribute: the HOST kernel derives it at
entry as `target.shape[0] / nranks` (the runtime comm-domain size), so no
per-`MAX_RECV` codegen variant mangling is needed and the block layout stays
consistent with the devices actually running.

Assignments preserve the user-facing rebind idiom by appending
`<result> = <original expr>` after the HOST SPMD call.

### HOST kernel tile selection

After lowering, distributed codegen selects the tile width for each call
from the target specification and the logical view. On Ascend 910 (A2/A3),
the following FP32 operations use 4,096-element tiles (16 KiB) when the
static payload is at least `max(64 KiB, core_num × 16 KiB)`.

| HOST builtin | Payload used for tile selection |
| ------------ | ------------------------------- |
| Mesh AllReduce (Sum), Broadcast | Entire logical tensor on one rank |
| ReduceScatter (Sum) | One output row, even when the rank count is dynamic |

The threshold gives every block at least one full tile. For example, a
64 KiB payload qualifies with four blocks but needs 256-element tiles with
eight blocks. Dynamic or smaller payloads and other supported dtypes,
reductions and targets keep the 256-element default. Ring, AllToAllV and
CHIP retain their existing tile sizes.

Codegen adds the selected nondefault width to the builtin key before
deduplication. Two views of one window can therefore use different kernels.
Views with the same specialization reuse a kernel regardless of their exact
length. The launch count, signal layout and calling convention are unchanged.
Mesh AllReduce drains pending remote reads before notifying peers that they
may overwrite their inputs.

## Printed form

The `builtin.tensor.*` operators are `internal_only` in the registry: no DSL
wrapper spells them, and the user-facing op-creation path rejects them by name.
The python printer still has to render them, and does so under the `pl.builtin`
namespace — the same `pl.` prefix it puts on any non-`pld` registered operator:

```python
pl.builtin.tensor.allreduce(
    data, signal, op=0, dtype=pl.FP32, core_num=1,
    attrs={"op": 0, "dtype": pl.FP32, "core_num": 1,
           "arg_directions": [pl.adir.inout, pl.adir.inout]},
)
```

`parse_builtin_op` reads this machine-only spelling for registered builtins.
It requires one `arg_directions` entry per operand and rejects the placement
attributes `device`, `worker`, and `workers` on the inner builtin. The outer
SPMD call carries placement. Use `pld.tensor.*` in user code.

Whole-program print/parse round-trip preserves the enclosing communication
scopes and window back-references through the private dump syntax documented in
[`MaterializeCommDomainScopes`](42-materialize_comm_domain_scopes.md#text-round-trip).
The parser restores this metadata directly, without rerunning materialization.

## Checks

The pass requires materialized `DistributedTensorType` views. Each remote
operand uses its own communication context, including signals and send counts.
The caller ensures domain compatibility and any required protocol ordering.
Dispatch passes the collective's actual tensor operands with their access
modes. Sharing a domain adds no dependency between dispatches.

The HOST mesh AllReduce builtin supports
`ReduceOp.Sum`, `Max`, `Min`, and `Prod` over FP16 or FP32 data and arbitrary
positive element counts. At either [tile width](#host-kernel-tile-selection),
it rounds tail loads up to a multiple of 32 bytes and stores only valid elements.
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

Self-clearing HOST builtins retire their barrier credits after each call,
so consecutive calls can reuse a signal. Both `all_to_all` and `all_to_all_v`
use a [two-round credit barrier](../distributed_ops.md#barrier-signal-protocol).
The first round protects the previous receive window and, for `all_to_all_v`,
also makes the send counts available. The second confirms payload delivery.

`all_to_all_v` calls inside a `for`/`while` loop in `host_orch` are still
rejected up front by
[`MaterializeCommDomainScopes`](42-materialize_comm_domain_scopes.md), which
runs immediately before this pass — a compiler limitation (dynamic
re-invocation would need loop-carried window lifetime management), not a
property of the signal, and the same restriction `LowerCompositeOps` enforces
on the InCore path. For an explicit static device subset, HOST lowering checks
that `signal.shape[0] >= device_count` for `all_to_all_v`. At runtime the kernel
requires `signal.shape[0] == nranks` and matching signal and data domain sizes.
Even extra rows cause `INVALID_ARGS`. The kernel derives `MAX_RECV` from
`target.shape[0] / nranks` using the runtime rank count.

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
