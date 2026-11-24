# LowerL2TensorCollectives Pass

## Overview

`LowerL2TensorCollectives` is the CHIP/L2 rail for managed collectives. It
rewrites a `pld.tensor.*` collective written in a **CHIP orchestration body**
into a call to a compiler-synthesized AIV kernel, so the collective becomes one
ordinary task inside the caller's own pipeline.

It handles mesh and ring AllReduce, AllToAllV, indexed AllToAllV and CCU BF16 AllGather.

It handles `pld.tensor.all_to_all_v` with either a compile-time or a runtime
`core_num`, indexed all-to-all-v, and the CCU BF16 allgather path described
below -- **except inside a `FunctionType::Graph` body**, where `core_num` must
still be a compile-time constant. `IsChipOrch` intentionally routes a Graph-body
collective through this rail too (a Graph derives `Level::CHIP`), but a runtime
width becomes a non-literal launch attribute, and `LegalizeGraphBoundary`'s
`LaunchSpecChecker` rejects every non-constant launch there: Graph recording
copies the launch spec into the replay node and restores it unchanged on every
later call, so a runtime width would silently replay the first call's block
count for every subsequent one.

The HOST rail ([`LowerHostTensorCollectives`](52-lower_host_tensor_collectives.md))
solves the same problem one level up, and differently: it fans the collective
out into one `builtin.tensor.*` chip dispatch *per device*. Each such dispatch is
a whole extra L2 orchestration task whose only job is to submit one AIV kernel,
so a `compute -> collective -> consume` sequence costs three L3 -> L2 round
trips per rank. On this rail it costs one.

```text
HOST rail                                CHIP rail (this pass)
─────────                                ─────────────────────
L3 -> L2  stage task                     L3 -> L2  chip_pipeline
L3 -> L2  builtin collective dispatch              ├── stage         (AIV task)
          └── rt_submit_aiv_task                   ├── collective    (AIV task)
L3 -> L2  consume task                             └── consume       (AIV task)
```

## Position in the pipeline

```text
... -> FuseCreateAssembleToSlice -> LowerL2TensorCollectives -> LegalizeSpmdLaunches -> DeriveCallDirections -> AutoDeriveTaskDependencies -> ...
```

The position is load-bearing. The emitted call must reach
[`DeriveCallDirections`](46-derive_call_directions.md) and
[`AutoDeriveTaskDependencies`](47-auto_derive_task_dependencies.md) like any
other kernel call: those two passes are what turn the synthesized kernel's
parameter directions into the TensorMap edges that order
`compute -> collective -> consume`. Running the rewrite after them would leave
the collective task unordered.

It also runs before
[`MaterializeDistTensorCtx`](53-materialize_dist_tensor_ctx.md), which appends
the `CommCtx` arguments the kernel needs (see *ABI* below).

## Mesh AllReduce

In a CHIP pipeline, pass the data and signal as separate, fully valid,
contiguous `DistributedTensor` windows. Both are `InOut` parameters. The
generated AIV task returns `(data, signal)` in parameter order. The public
operation yields `data`. A later call using the same signal consumes the
second writeback.

```python
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)
```

The pass uses the HOST mesh kernel template and specializes it by dtype
(FP16 or FP32) and reduction (`Sum`, `Max`, `Min` or `Prod`). Each call sets
its own launch width. `core_num` is the exact number of AIV blocks per rank.
A multi-block launch sets `sync_start=True` so all blocks can enter the
barrier together.

The shared AIV kernel receives `data`, `signal`, the data context and the
signal context at `args[0..3]`. It reads `rankNum` from the data context
and supports up to 16 ranks. The HOST entry retains its existing scalar
positions and omits the rank count when submitting the AIV task.

For `P` ranks the INT32 signal needs shape `[P, S]` with constant
`S >= core_num`, or `[P]` for a single block. Each block uses a separate
lane and clears its own credits. The pass checks the lane count before HOST
binds the windows. The caller must provide at least one signal row per rank
and distinct allocations for the two windows. If data and signal use different
domains, these must agree on rank membership and ordering. All ranks must agree on
shapes, reduction and launch width. CHIP requires an explicit signal. See the
[AllReduce implementation](../distributed_ops.md#pldtensorallreduce)
and `tests/st/distributed/collectives/test_l2_tensor_allreduce.py`.

## Ring AllReduce

CHIP ring uses the same launch rules and window requirements as mesh, with
FP32 `Sum` only. The explicit INT32 signal has static shape
`[2*(P-1)+1, P*S]`. The pass derives the rank count `P` (2 to 16) from
the row count. It must match the runtime domain. The first `2*(P-1)` rows
cover reduce-scatter and allgather, and the final row is the return barrier.

`S >= core_num` reserves one group of `P` columns per block. Block `b` uses
columns `[b*P, (b+1)*P)` in every row and handles 256-element tiles
`b, b+core_num, ...` within each rank chunk. This keeps the same block
responsible for each tile across rounds. A block with no tiles still joins
the barriers. HOST uses the same layout with a static launch width.

Both mesh and ring checks in this pass run at compile time. The shared AIV
kernel reads the bound data context's `rankNum` before the first barrier.
It reports `SIMPLER_ERROR_INVALID_ARGS` if the signal context has a different
rank count, mesh has fewer than `P` rows, or ring has a row count other than
`2*P-1` or a column count other than a positive multiple of `P`. The scheduler
fails that dispatch.

## AllReduce launch width

Both CHIP modes accept a Python `int` (default `1`) or a runtime
`pl.Scalar[pl.INT16]`. The caller must ensure any explicit cast fits INT16.
All ranks must use the same width. The IR keeps
Python integer widths in the `core_num` keyword and represents a runtime width
as the third operand after `target` and `signal`. Lowering moves the width
to the launch specification, keeping the AIV kernel ABI unchanged.

A single constant block needs no launch attributes. Other widths use the same
`core_num` and `sync_start=True` attributes as indexed AllToAllV.
[LegalizeSpmdLaunches](45-legalize_spmd_launches.md) guards a runtime width
unless it can prove the value positive. A width already folded to a
nonpositive constant (such as `w - w`) is rejected by LowerL2TensorCollectives.
A nonpositive value only known at runtime skips
the task and preserves the data on every rank. All ranks must agree on the
width to avoid leaving peers waiting at a barrier.

Reserve a positive, static number of signal lanes `S` for the maximum planned
width. A rank-1 mesh signal has one lane. The pass rejects a constant width
that exceeds `S` or the configured AIV capacity. Runtime launches use the
normal synchronized SPMD admission checks. If an admitted launch exceeds
`S`, only the first `S` blocks participate and they stride over all tiles.

## AllToAllV

For a CHIP orchestration body:

```python
@pl.function(type=pl.FunctionType.Orchestration)
def chip_pipeline(self, inp, out, stage, data, signal, counts, recv):
    stage, counts = self.stage_step(inp, stage, counts)
    data = pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=1)
    return self.consume_step(data, recv, out)
```

the collective becomes:

```python
results = self.__builtin_all_to_all_v__fp32(stage, counts, data, signal, recv)
data = results[0]
recv = results[2]
# INT8 (RFC #2521 A1 canonical payload) synthesizes __builtin_all_to_all_v__int8
# with builtin_template_vars = "dtype_cpp=int8_t"
```

where `__builtin_all_to_all_v__{fp32,int8}` is a synthesized `FunctionType.AIV`
function added to the program:

| Aspect | Value |
| ------ | ----- |
| Parameters | `input, send_counts, target, signal, recv_counts` — canonical types, **not** the call site's: `input` / `recv_counts` are declared plain `Tensor`; `target`, `signal`, `send_counts` are `DistributedTensor` |
| Directions | `In, In, InOut, InOut, InOut` |
| Body | `return target, signal, recv_counts` — one `ReturnStmt`, never compiled |
| Attrs | `builtin_template_dir`, `builtin_template_vars`, `require_contiguous_operands` |

One function is synthesized per variant and shared by every call site of that
variant.

### Writebacks and the public result

The handwritten kernel writes buffers in place. Its IR body returns every
writable parameter in order, so `MaterializeDistTensorCtx` can trace each
tuple element to its window. The caller executes the task once and takes
slot 0 for the public result. It projects auxiliary writebacks when later
tasks use them. A direct `return` of the collective launches the task and
returns the original target parameter, preserving `ReturnParamsExplicit`.

### Shared AllToAllV kernel source

The synthesized function does not name a `.cpp` path the way an
[external kernel](../language/04-external-kernels.md) does. It names the builtin
*template package* — the same one `builtin.tensor.all_to_all_v` declares via
`set_template_dir` — plus the substitutions to render it with:

```text
builtin_template_dir  = ":pypto.runtime.builtins.collectives.all_to_all_v"
builtin_template_vars = "dtype_cpp=float"
```

The PTO backend renders `templates/kernel.cpp.in` into
`kernels/aiv/<name>.cpp` of the chip sub-build and lists it in the generated
`kernel_config.py` — the same path a PyPTO-generated kernel takes, except the
text comes from the template instead of from ptoas.

`dtype_cpp` is the *only* substitution either rail makes, and both give it the
same value, so the two rendered kernels are **byte-identical**. The ST asserts
this end to end by diffing the two rails' rendered sources.

### ABI

Both rails reach the kernel with the same argument layout:

| Slot | HOST rail | CHIP rail (this pass) |
| ---- | --------- | --------------------- |
| `args[0..4]` | `input, send_counts, target, signal, recv_counts` | same |
| `args[5]` | send-count context | same |
| `args[6..7]` | target and signal contexts | same |

Neither rail passes a rank-count scalar. The kernel reads
`CommContext::rankNum`, which is the same number the HOST dispatch used to pass
as `domain_size`: `comm_derive_context` builds a context **per comm domain**, so
its `rankNum` is that domain's rank count. Dropping the scalar costs one GM load
at kernel entry and buys a single shared source. The orchestration-side launch
width does not read that context: a CHIP orchestration receives the per-rank
*device* pointer, so the width uses the signal's static `NR` instead (see
*Launch width*).

`MaterializeDistTensorCtx` appends one context per remote operand in canonical
parameter order (send counts, target, signal). Local input and receive counts
stay plain `Tensor` in the synthesized signature, even when supplied as window
views. When a caller passes a window for receive counts, its writeback retains
the window type and context. A later task can use it as send counts without
adding a fourth context to the exchange kernel. Each context resolves to its
operand's own domain. The caller ensures compatible participants and rank ordering.

Indexed all-to-all-v inserts its local index tensor at `args[2]`, moving the three
contexts to `args[6..8]`. Its target uses URMA; signal and send counts use MTE.

### Launch width

`core_num` is the requested block limit `L`, and the admitted block count is
`B = CalAllToAllVBlocks(P, L)`: `L` while `L < P`, otherwise the largest multiple of `P` not exceeding `L`
(RFC #2521 frozen item #3 — a pure function of `(P, L)`, with no payload input). Where `B` is computed
depends on whether `L` is known at compile time.

**Compile-time `L`.** The pass folds `B` itself, with `P` taken from the static `NR` of the `[NR, S]` signal.

- `B == 1` leaves the kernel call untouched.
- `B > 1` attaches `core_num=B` and `sync_start=True` to the kernel call. The block-aware barrier needs every
  admitted block resident together, and the runtime rejects an over-capacity sync-start launch instead of
  part-starting it.

`B` — never `L` — is what is validated: `signal` must satisfy `S >= B`, so `L=10, P=8` (which launches 8
blocks) accepts `S=8`.

**Runtime `L`.** Nothing can be folded, so the pass emits the same formula as orchestration arithmetic ahead
of the dispatch, branch-free because the expression codegen has no ternary and `min`/`max` alone cannot
express the split:

```text
NR = signal.shape[0]                  # static; must equal the runtime domain size
B = L - (L % NR) * (L >= NR)
```

`NR` is deducer-enforced positive, so the divisor is always defined; no runtime
context read and no floored-divisor guard is emitted. The resulting `B` is
attached to the launch spec as computed. [`LegalizeSpmdLaunches`](45-legalize_spmd_launches.md) cannot prove a runtime `B`
positive, so it emits the dispatch inside `if (B > 0)` and preserves the empty path; clamping the width to
`max(B, 1)` would instead launch one block for a malformed call.

Dynamic parameter validity — `L > 0`, `P == NR`, `S >= B`, and admission within the AIV count — is
the caller's responsibility and is **not** validated by this pass. The runtime still enforces launch
admission: an over-capacity `require_sync_start` launch is rejected at submit instead of being part-started.

The indexed variant (`pld.tensor.indexed_all_to_all_v`) launches exactly its `L` — `B = L`, with no rank
arithmetic — and accepts the same compile-time or runtime form.

In both cases the launch spec rides the call's attrs, which are not kernel parameters, so the five-operand
ABI above is unchanged and one binary serves any runtime `L`. The HOST rail computes the same `B` in its
generated entry; all sites are pinned to RFC #2521's worked-example table.

### Constraints and diagnostics

| Condition | Diagnostic |
| --------- | ---------- |
| compile-time `core_num` outside `[1, INT32_MAX]` | rejected — the same bound the HOST rail's entry enforces at runtime |
| compile-time `signal` stride `S < B` | rejected — `B` is the folded block count (see *Launch width*), not the raw `core_num` |
| runtime `core_num` / signal stride | not diagnosed here — dynamic validity is the caller's responsibility (RFC #2521 frozen item #10); the runtime still rejects an over-capacity sync-start launch at submit |
| `dtype != FP32 && dtype != INT8` | rejected — FP32 and INT8 are supported (same allowlist as the HOST rail) |
| collective left in a non-HOST orchestration body | rejected by the pass's own postcondition check |

The residual check runs over every orchestration body except a HOST
orchestrator (which defers to its own rail, five passes later). InCore bodies
are not checked: the composite rail
([`LowerCompositeOps`](15-lower_composite_ops.md)) owns those and already ran 26
passes earlier, so re-reporting them here would blame the wrong pass.

## What this pass does *not* do

- It does not create a `CommDomain` or allocate collective payload staging.
  CCU allgather does synthesize local scheduling tokens.
  L3 still creates the domain, exchanges window addresses and binds the
  windows; L2 consumes local views and an already-built context.
- It does not fan out per device. The `device=` dispatch stays in the HOST
  orchestrator, one `chip_pipeline` per rank.
- It does not emit a nested L2 -> L2 dispatch. The collective is an AIV task of
  the caller's pipeline, not another chip callable.

## Current limitations

- **Runtime `core_num` validation is deferred.** A dynamic `L`, a non-positive `L`, `NR != P`, and
  `S < B` are not diagnosed at compile time, and no runtime guard is emitted in this change. RFC #2521
  §12.3 asks for those checks; representing them in IR (a side-effecting runtime assertion lowered by
  common codegen) is a follow-up. Until then the caller owns dynamic parameter validity, and a one-sided
  failure is per-rank: its peers block in the kernel's exchange barrier, whose wait has no timeout, so a
  malformed request hangs until the watchdog fires (frozen item #10 accepts this).
- **Operand validation is static apart from contiguity, and aliasing is only partly covered.** The
  `pld.tensor.all_to_all_v` type deducer rejects what the operand types alone
  prove: a non-ND layout, a stride vector that is not the packed one, a
  `valid_shape` narrower than the shape, and `input` being the *same
  expression* as `target`. It does **not** reject two distinct `pld.window()`
  views of one allocation — deduction runs when the Call is built, and
  `DistributedTensorType::window_buffer_` is not bound until
  [`MaterializeCommDomainScopes`](50-materialize_comm_domain_scopes.md)
  (pass 46). Whole-allocation distinctness is a **HOST-rail** guarantee:
  `LowerHostTensorCollectives` resolves each operand back to its `WindowBuffer`
  within the same `host_orch` body and runs `CheckPairwiseDistinctWindows` over
  all five. This rail — like the InCore composite rail — sees the operands as
  enclosing-pipeline parameters and has no such provenance, so pairwise-distinct
  windows are the caller's obligation here. **Contiguity is decided at compile
  time here, with a runtime backstop.** The type deducer cannot see a slice's
  strides (a sliced type carries none), and a runtime verdict would be per rank:
  suppressing one rank's submit while its peers launch leaves them in the
  kernel's `ExchangeBarrier`, a hang rather than a rejection. So this pass
  traces every operand of the call as written through every value that can
  reach it (AssignStmt, loop-carried and `if`/`for`/`while` results — a loop
  result also traces its initializer, which a zero-trip loop returns) as an
  **allow-list**: params, windows and `tensor.create` are row-major roots; `reshape`, `view`,
  `set_validshape`, `assemble` (its target), a collective's result (its target),
  a kernel's or `pl.submit`'s result or tuple element (the argument it returns)
  and a slice that narrows only the leading dimension of a statically shaped
  tensor are followed to their source; anything else, including
  `tensor.transpose` and any other slice, is rejected, as is any value on the
  chain with a non-ND layout or an explicit stride other than the packed one
  (the steps assume a packed source and a slice drops its parent's stride: a
  leading-dimension slice of a DN or padded tensor is not contiguous, and an ND
  `view` of a DN tensor lowers to a runtime transpose). Some
  safe programs are rejected too — a `tensor.write` result, a `[1, N]` slice of
  a `[1, W]` tensor, a slice whose offsets are not a literal tuple, a result its
  callee's ReturnStmt does not name as a parameter — since a missed acceptance
  is safe and a wrong one is not. The synthesized kernel also carries
  `require_contiguous_operands`, and orchestration codegen emits one
  `is_contiguous` check per tensor operand ahead of the submit, latching
  `SIMPLER_ERROR_INVALID_ARGS` on the first violation, as a backstop for
  caller-supplied operands: argument packing rejects a non-contiguous host torch
  tensor, but a prebuilt runtime `Tensor` is checked only there. The signal-stride
  check `S >= B` is a compile-time diagnostic only: it applies when `core_num` is
  compile-time and `B` is folded. For a runtime `core_num`, `S` is still a static
  literal but `B` is not, so the comparison is left to the caller.
- **Rank count.** The kernel reads `CommContext::rankNum`, so an explicit device
  subset smaller than the context's rank count would be handled differently from
  the HOST rail, which passes the comm domain's `domain_size`.
- **Domain compatibility is the caller's responsibility.** Remote operands
  use separate contexts, so different domains are supported. Their participants
  and rank ordering must agree with the collective's target domain.

## Tests

- `tests/ut/ir/transforms/test_lower_l2_tensor_collectives.py` — lowered shape,
  synthesized signature and directions, template attrs, variant sharing,
  InCore pass-through, launch-spec attachment and block-count fold, capacity check, runtime `core_num`
  width emission and the empty runtime prelude for a literal, INT8 variant.
- `tests/ut/codegen/distributed/test_builtin_collective_kernel_source.py` —
  HOST and CHIP rails render a byte-identical kernel for FP32 and INT8.
- `tests/ut/ir/transforms/test_lower_composite_ops.py` — the composite rail
  defers a CHIP-orchestration collective to this pass and rejects
  `core_num != 1` in an InCore body.
- `tests/ut/ir/transforms/test_lower_host_tensor_collectives.py` — pins the
  window-aliasing rejection as a **HOST-rail** guarantee
  (`CheckPairwiseDistinctWindows`), which is the contrast the *Current
  limitations* note above is defined against.
- `tests/st/distributed/collectives/test_l2_tensor_all_to_all_v.py` — hardware
  correctness for P=2/4; the 0 / 1 / capacity / over-capacity / negative count
  matrix the InCore and HOST rails also run, which holds all three rails to one
  wire golden; and the structural assertions that no builtin chip dispatch is
  emitted, that the builtin kernel is rendered into the pipeline's own
  sub-build, and that the HOST rail renders a byte-identical kernel source.

## Indexed A5 URMA variant

`pld.tensor.indexed_all_to_all_v(input, target, signal, send_counts,
recv_counts, index, core_num=L)` uses the managed L2 task pipeline and its own
kernel template. Six tensor operands precede CommContext at slot 6. Input,
index and recv_counts may be local tensors; send_counts must be a window.
All six operands, `index` included, get the same contiguity check and backstop
as the plain op (see [Current limitations](#current-limitations)).
`L` is a positive exact launch width and may be compile-time or a runtime
`Scalar[INDEX]`; a dynamic value's validity is the caller's responsibility, as
on the plain op. All AIVs share local copies
between remote submission and CQ waits; AIVs beyond P only help local copies.
Only A5 URMA PER_PEER transport is supported, with one writer per destination.
Callers must order exchanges sharing queues; reusing the same InOut signal
creates that dependency even when payload windows differ. HOST and InCore
calls are unsupported. See the [user contract](../../user/distributed/20-all_to_all.md#indexed-alltoallv-on-a5-urma).

## CCU allgather

`pld.CommEngine.CCU_SCHED` and `pld.CommEngine.CCU_MS` lower Ascend950 CHIP BF16 allgather to an AIV wrapper and a
`FunctionType.CCU` native builtin declaration. Supported operands are window
input `[1, N]`, target `[NR, N]`, and INT32 signal `[NR, 1]`, with full contiguous
ND views, static positive shapes, and 2–64 ranks. Calls must form a straight-line
CHIP sequence. Input and target must be distinct. The compiler checks known view strides.
The caller guarantees packed rows when strides are unknown.

The shared AIV wrapper has `(input, target, signal, order)` parameters; all three
user windows retain DistributedTensor types. Its body invokes the actual CCU
callee as an effectful statement and returns `(target, signal, order)`.
Successive requests pass the updated order token. The native declaration
carries `builtin_template_dir/vars`; native source is deduplicated by implementation
and specialization, independently of wrapper shapes. Codegen resolves the callee
to the callable's definition ID, shared by HOST `ccu_id` and device requests.
There is no call-site identifier, slot parameter or `ccu_slot` attr.

One local InOut order tensor per CHIP conservatively serializes CCU requests.
Signal remains an InOut scheduling operand even though native allgather does not
pack it. Directions and dependencies are derived before domain materialization.
`MaterializeDistTensorCtx` appends one context per DistributedTensor, including
all three wrapper windows. These compiler-added contexts are excluded from the
native algorithm parameter pack; the wrapper has seven parameters in total.

`engine=pld.CommEngine.CCU_SCHED` writes directly to peer HBM.
`engine=pld.CommEngine.CCU_MS` stages data in CCU MS before writing to peer HBM.
The selected engine determines both the generated schedule and the Simpler communication domain's mode.
Independent windows can use different modes on the same workers.

### Domain registration

`MaterializeCommDomainScopes` keeps its existing window/device membership rules.
A temporary provenance analysis follows SSA aliases, tensor views and returned
parameter aliases to resolve each collective's windows at each HOST dispatch.
All operands of one request, including signal, must resolve to the same domain;
one CHIP can contain requests for different domains.

For each used `(worker, domain, CHIP callable, native CCU module)` combination,
the pass inserts a HOST-only registration after its representative allocation
inside the domain. For a dispatch that selects between workers, the
`ccu_bindings_by_worker` attribute references the registrations for all reachable
workers. Each registration supplies its own logical worker ID. Generated HOST
Python builds the dictionary when the last required handle becomes available.

```python
reg0 = domain.get_or_register_ccu(callables["chip"], ccu_id=0, worker=0)
reg1 = domain.get_or_register_ccu(callables["chip"], ccu_id=0, worker=1)
bindings = {0: [reg0], 1: [reg1]}
for rank in range(2):
    # Construct this rank's task_args from its windows.
    _submit_chip(orch, callables["chip"], task_args, config, rank, ccu_bindings=bindings[rank])
```

A dispatch with a single known worker passes its handle list directly. HOST
codegen preserves rank-dependent branches written by the caller.

`worker` is required. Each registration returns that worker's local handle.
All potentially new registrations precede the run's first task submission, even
when several rank loops dispatch tasks. Window construction and rank loops stay
intact; a rank selector at each dispatch chooses its local handles. Allocations
that become available only after the first submission cannot support new CCU
registrations and are rejected. Dispatches with the same registration key reuse one
handle for the lifetime of the domain. Only windows used by CCU require an
unconditional allocation.

Registration has resource/failure effects and is preserved by DCE. Handles are
SSA values in dispatch attributes. The caller ensures that peers participate in
compatible collectives in the same order and agree on payload sizes and window slots.
A positive bounded rank loop (up to 64 ranks) and statically decidable rank-selection branches are supported.
Other conditional/repeated dispatch, dynamic rank selection, nested device calls
and CCU window allocations inside control flow remain unsupported.

Generated HOST Python calls
`domain.get_or_register_ccu(callables[name], ccu_id=N, worker=rank)` and passes
`ccu_bindings=[local_registration, ...]` to `_submit_chip` for the same rank.
The sequence is a deduplicated launch requirement set; its positions and order
have no identity meaning. The IR `worker` attr selects the runtime worker.
The register op explicitly names its consuming `chip_callee`. Like AIV `func_id`,
CCU IDs are assigned on first use within each callable. CHIP codegen produces one
registration table for packaging and wrapper constants; HOST codegen consumes
that exact table. The same definition may have different IDs in different
callables, with separate registrations. Different submissions may use different
definitions at the same domain/ID; a single submission cannot bind conflicting
registrations there.

### Native source contract and validation boundary

Generated CHIP artifacts with native CCU modules declare `CCU_DOMAIN_ABI_VERSION = 2`
and `CCU_RUNTIME_SUPPORTED = True`. Before compilation, the builder checks the
`a5` platform, the ABI version and the contiguous, zero-based module IDs.
Simpler's `ccu_compile_cache_token()` supplies the host compiler, flags, include
and library paths, and the SDK/PTO-ISA identity header for the native manifest.
PyPTO compiles each module under a timeout and passes the complete host ELF
binaries to `ChipCallable.build(..., ccu_modules=...)` in ID order. Prebuilt
replay restores those binaries in the same order without invoking a compiler.

HOST registers each module in its communication domain before the first task
submission. `_submit_chip` forwards the registrations via `ccu_bindings`,
including when DFX is enabled. On device,
`submit_ccu_mission(async_ctx, comm_ctx, ccu_id, call_args)` selects the domain
by context and the local mission by ID. Task dependencies serialize repeated
requests that share the mission.

Each request loads `10 + 3 * NR` uint64 words in one batch from a 64-byte-aligned
parameter buffer. The words describe the input address/token, tail offset, source
row offset, segment count, four GoSize values, each destination address/token and
**domain-logical rank**, and the final segment size. Peers use ordinary scalar
arguments; `PeerRank` conversion is removed. Registration channels are indexed
in domain-logical order, including local-copy selection. Each destination is
resolved before constructing the HCOMM LoopGroups because their bodies permit
transfers and waits but forbid `CCU_IF`.

CCU_MS broadcasts 4 KiB chunks with 128 lanes and segments inputs at 4 GiB.
CCU_SCHED writes directly to remote HBM and uses 32 KiB chunks with eight
lanes for the local copy. Both use separate main and remainder LoopGroups,
readiness/completion handshakes and the resident trigger loop. After requests complete and become visible, simpler must stop and
confirm quiescence before releasing per-run state. No static request count or
user EXIT request is introduced.

Peer handshakes use notify index `0`, with mask `1` for readiness and mask `2`
for completion. All requests sharing a domain channel must be serialized to
reuse this index safely. The callable-local `ccu_id` selects a mission only;
it does not select the peer notify index and may differ across ranks.

CPU tests cover lowering and codegen across overlapping domains, registration reuse,
callable-local IDs, compiler arguments, prebuilt replay and binding forwarding.
The two-rank A5 system test runs BF16 allgather twice per invocation and checks
the gathered rows on both ranks over repeated one-shot and persistent invocations.
