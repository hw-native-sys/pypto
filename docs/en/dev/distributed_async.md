# Async transfer validation

`pld.tensor.put_async` and `pld.tensor.get_async` lower on the A5 backend to a
dtype-suffixed external helper call (`pypto_urma_{put,get}_async_<dtype>`).
Each direction and dtype used in a module has one generated function. It
uses the URMA workspace requested through the IR `engines` field and submits
through the runtime without polling.
Completion is owned by the enclosing task: submission registers the request's
completion condition, so a later task that consumes the destination as an input
is released only after the transfer retires. The remote endpoint (`put_async.dst`
or `get_async.src`) must be a window-bound `DistributedTensor`. The local endpoint
(`put_async.src` or `get_async.dst`) accepts a plain `Tensor` or a
`DistributedTensor` from another communication domain. Both endpoints must be
dense row-major. The caller supplies memory accessible to URMA; this API adds no
automatic MR registration or staging. The result preserves the type and storage
of `dst`; returning from the op does not imply completion.

Adapter symbols and C++ element types reuse the shared dtype conversions.

- Python builders require `engine=pld.CommEngine.URMA` (also the default).
  Integers, floats, booleans, strings, and unrelated enums are rejected before
  integer conversion. Raw IR stores the engine as integer `1`.
- `peer` must be an integer/index scalar. Negative constant ranks are rejected;
  this check does not establish runtime rank bounds for a communication domain.
- `dst_offsets`, `src_offsets`, and `shape` must be supplied together. A region
  must be contiguous on both endpoints: skip leading transfer dimensions known
  to equal one, then require every dimension after the first non-singleton to
  span its full extent. Dynamic extents may exceed one and are not skipped.
  Thus `[1, 32]` inside `[16, 64]` and `[1, 2, 64]` inside `[2, 4, 64]` are
  contiguous, but `[2, 32]` and `[2, 1, 64]`, respectively, are not.

## Device argument checks for tensor PUT and GET

PyPTO Debug builds enable these checks by default. Release and RelWithDebInfo
builds disable them (`NDEBUG`). Query `passes.get_default_urma_debug_checks()`
for the installed compiler's default. To diagnose a transfer in a Release
installation, enable checks when compiling the program.

```python
from pypto import passes

with passes.PassContext([], urma_debug_checks=True):
    compiled = program.compile(config=cfg)
```

With checks enabled, generated code validates the original offsets and
extents per dimension before submission. For example, a 32-element slice
starting at column 50 of a 64-column row fails even if the next row fits in
the allocation. The helper rejects an invalid peer, missing workspace,
invalid byte count, overflowing base-plus-offset address or out-of-bounds
endpoint or remote window range. It reports `ASYNC_COMPLETION_INVALID`
through the task. Missing dispatch arguments trap before context access.

With `urma_debug_checks=False`, the caller must supply a valid workspace,
an in-domain peer other than the local rank, and contiguous regions within
every dimension of both views. Byte counts must be positive multiples of the
element size. Offsets, lengths and addresses must be representable, and
both endpoints and the remote window must cover the transfer. Violations
can access unintended memory without a diagnostic.

The setting is independent of IR verification and applies only to these two
tensor operations. Tile operations, session waits, task completion registration
and runtime submission errors are unchanged. The JIT keys checked and unchecked
artifacts separately. Replaying a saved binary retains its original mode.
Recompile to change it.

## Contiguous GET and PUT with an explicit A5 URMA session

Use the URMA domain of the GET source or PUT destination. Each submission returns
a destination alias and one event. Both endpoints must be dense row-major ND views with matching
shapes and dtypes. Lowering uses their offsets directly. Explicit strides must be static and dense
on non-singleton axes. A `[1, 32]` view accepts both `[32, 1]` and `[64, 1]`. A `[2, 32]` view
rejects the latter because it leaves a gap between rows.

`pld.tensor.get_async_event(dst, peer, src, session)` reads the peer's `src`.
`pld.tensor.put_async_event(dst, peer, src, session)` writes the peer's `dst`.
The remote range must fit the memory region registered for that peer.
The local endpoint can be ordinary GM or a window in another domain.

[MaterializeAsyncSessions](passes/43-materialize_async_sessions.md) allocates one
2 KiB UINT8 Vec tile per physical session that issues transfers. The ISA can stage
32 single-SGE work queue entries (WQEs) in UB and copy them to the send queue
with MTE3. The tile holds queue entries only. Data moves directly between GM
endpoints. Neither direction requires a GM descriptor argument.

PTOAS builds the session with the planned tile. Generated C++ helpers use the
contiguous Tensor overloads of `TPUT_ASYNC` and `TGET_ASYNC` with that session's
current policy. Deferred completion uses Simpler's corresponding Tensor requests.
This keeps policy changes ordered across control flow while
[PTOAS #1893](https://github.com/hw-native-sys/PTOAS/issues/1893) is open.

### Session policy

`s.set_config(...)` and `pld.system.set_session_config(s, ...)` lower to the same ordered, in-place write.
Aliases observe the update. Each call replaces the full policy. Omitted fields use the construction
defaults `OneCqe`, `Immediate` and `UINT32_MAX`. An explicit `batch_size` must be an integer in
`[0, INT32_MAX]`, positive for deferred modes. The setter preserves the queue cursor, counts and
staged requests.

When a later setter replaces a policy before any PUT or GET can use it, the compiler keeps
only the last write at its original position. This applies through aliases and includes
`s.set_config()` resets. A post on another logical handle uses that handle's own policy.

The IR uses PTO-ISA values (`NoCqe = 0`, `OneCqe = 1`, `Final = 2`). Omitting `cqe_policy` selects `OneCqe`.

- `cqe_policy` controls completion. Wait for each `OneCqe` event. Leave `NoCqe` events unconsumed
  and wait on a covering payload-bearing `Final` on the same session and queue. The policy at
  submission determines whether the event can be consumed.
- `submit_mode` controls publication. `Immediate` publishes immediately. Each `Defer` post checks the
  accumulated count against the current threshold. `DeferAndSubmit` publishes the batch with that post.
  Neither a setter nor a wait publishes pending requests.
- Use `defer_wait_event` only if no path to the submission has configured the session. Even an
  explicit reset requires `wait_event` for waitable events.

After a branch or loop, paths may differ in `batch_size`, `submit_mode` or the choice between
`OneCqe` and `Final`. Ensure every path publishes the batch before waiting. If some paths use
`NoCqe` and others produce a waitable event, call `set_config` again before the next transfer.

The setter casts both the CQE policy and submit mode directly to their PTO-ISA enums.
Compile-time checks enforce matching values. This avoids lookup tables in `.rodata`,
which A5 omits when packaging only `.text` (#3808).
PUT and GET use the session by reference and leave its policy intact.

### Completion and visibility

For native GET and PUT, Simpler configures the completion queues with `ExternalPoller`.
The generated wait adapter obtains the issuing task's `AsyncCtx` from its raw dispatch arguments
and calls `simpler::urma::wait_native_event` with the original session and event. This lets
the AIV advance the queues before the ISA checks their published tails. Check the Boolean
result before using the data. A failed post or an unpublished completion target returns false.

Choose one completion operation per waitable event. With `pld.system.wait_event(event)` or
`pld.system.wait_event(event, session)`, the issuing AIV waits on the native
transfer event. A successful wait permits PUT source reuse or a local GET read. A PUT receiver
still needs cross-rank synchronization before reading the data. With
`pld.system.defer_wait_event(event)`, Simpler registers completion with the task,
so keep `src` unchanged until that task retires.

For native PUT and GET, PyPTO stores each event and each wait result in an EmitC local at the call site
to work around [PTOAS #1817](https://github.com/hw-native-sys/PTOAS/issues/1817) in version 0.80.
This preserves the order of submissions and waits even when the kernel only reads the success flag
inside a loop that may run zero or more times.

Before a PUT the compiler orders potentially aliasing writes to the local source.
A pending MTE3 Tile store requires a GM fence. Unknown write effects require
whole-cache maintenance and a fence.

Each explicit-session request covers 1 byte through 256 MiB. The compiler rejects
invalid fixed sizes. The adapter checks the byte count, peer and remote window
range before posting and reports invalid requests to the task. Callers must keep
both ranges inside their tensor views and the local allocation.

## Task-owned Tensor PUT and GET

| Dimension | Current support | Not yet supported |
| --------- | --------------- | ----------------- |
| Ops | `pld.tensor.put_async` / `get_async` | native PTOAS async ops |
| Engine | URMA only (`pld.CommEngine.URMA`); SDMA/RDMA rejected by name | URMA / SDMA / RDMA selection |
| Target | A5 (Ascend 950) InCore/AIV body | additional targets once the helper ABI is ported |
| Payload | one contiguous region per call; the runtime splits transfers above 256 MiB internally | multi-SGE / scatter-gather lists |
| Completion | enclosing AIV task (normal done + registered async conditions); producer `InOut` → consumer `In` | explicit events, `wait`/`test`, per-request release |
| Registration | remote endpoint is window-bound; local endpoint may be a plain `Tensor` or belong to another domain | automatic MR registration / implicit staging |
| Source lifetime | caller must not overwrite `src` until the transfer task retires | runtime-managed lifetime |
| Remote visibility | receiver still needs the existing cross-rank notify/wait protocol | completion-ordered remote consumption |

**Usage pattern.** The transfer runs in the InCore body that owns the
destination. The destination is the producer's `InOut` output, and a later
task consumes it as `In`:

```python
data = pl.store(row, [my_rank, 0], data)
for peer in pl.range(nranks):
    if peer != my_rank:
        pld.tensor.put_async(
            data,
            peer=peer,
            src=data,
            dst_offsets=[my_rank, 0],
            src_offsets=[my_rank, 0],
            shape=[1, SIZE],
            engine=pld.CommEngine.URMA,
        )
return data
```

Returning from the op does **not** mean the bytes have moved. The consumer's
`In` dependency on `data` is the ordering point, and `src` must not be
overwritten until that task retires. Other compute in the producer task may
run before or after the submission, but it must not overwrite `src` while the
transfer is outstanding. A remote consumer still needs the
existing cross-rank notify/wait protocol: local task completion orders the
issuer, not the peer's reads.

**ABI note.** `CommContext` is 1104 bytes with four workspace engine slots
(SDMA, URMA, RDMA, CCU). The CCU slot extends the previous 1088-byte layout
without changing the rank or window offsets. The change is global, including
A2/A3 builds, so codegen and the runtime must move together. The async helper
reads the URMA workspace from `comm_workspace<CommWorkspaceKind::URMA>(*ctx)` and requires the domain
to request `workspace_engines=("urma",)`. `MaterializeCommDomainScopes` traces
this requirement to the remote buffer and groups it separately from MTE buffers;
a single allocation used by both primitive families is rejected.

**Failure diagnostics.** Capacity is enforced transitively:
`allocation >= window view >= transfer region`. When a window is
materialized, its dense byte size (`product(shape) * dtype_bytes`) must fit the
allocation's logical size; an oversized view is rejected even if the program
only accesses a prefix. The physical cache-line padding of a slot is not
addressable through a view. The verifier also rejects a non-window remote endpoint, a
non-contiguous region, a missing offset/shape argument, a negative constant
peer, an invalid engine, and a transfer region that does not fit its endpoint
view when known statically. Both modes reject overflowing constant byte counts
and offsets during compilation. A symbolic view or slot size is checked on the
host when the window declaration executes, before its consumers. Neither mode
falls back to SDMA or RDMA.

**Compatibility.** The return type (`dst`) and completion guarantee are stable.
Capacity validation adds no generated-kernel ABI change; symbolic view/slot
sizes are checked in host orchestration. Static window declarations are now
validated at compile time, so an existing program whose window view exceeds its
backing allocation is rejected instead of compiling. The task owns completion for
`pld.tensor.put_async` and `pld.tensor.get_async`. The explicit-session operations
`pld.tensor.put_async_event` and `pld.tensor.get_async_event` return an event that the issuing
AIV can wait on or hand off to the task. Multi-SGE transfers remain future work.

## URMA session reuse

On one AIV in an InCore invocation, use one `pld.system.make_session` result across all peers and remote windows of each URMA domain. A new native session can claim the same queue group and cause a pending wait to return false. Check the status of each wait independently of the data.

In L3, [MaterializeAsyncSessions](passes/43-materialize_async_sessions.md) reuses a session for a proven shared workspace only if its constructor runs on every path to the later construction and the session still owns the queue on that AIV. A scope boundary or a change of queue ownership ends reuse. Each submission keeps its own event.

Sharing across known different domains fails compilation. If only `worker.submit` can establish whether two external parameters share a domain, the pass warns and preserves the session choices in the source. Check the actual bindings at each submission. Standalone InCore IR requires the same originating window for reuse.

Configuration does not block reuse. When the compiler merges sessions and either has a `set_config` call, including a reset through an alias, it warns once for the shared session. The handles share one physical queue, including its cursor and pending batch. Each logical handle retains its own `cqe_policy`, `submit_mode` and `batch_size`. An alias sees updates to its original handle. A different handle keeps its own settings and eligibility for `defer_wait_event`.

For example, configure two handles on the same queue with `Defer` thresholds of 8 and 2. The first PUT stages one request. A second PUT on the other handle sees the shared count reach 2 and publishes both requests. To change the policy for all aliases together, configure one handle and reuse it explicitly.

## A3 RDMA sessions and events

This release exposes explicit `make_session`, Tensor PUT/GET, and `defer_wait_event` only.
V1 Tensor RDMA, implicit session creation/reuse and RDMA native `wait_event` are follow-up work.
Existing URMA Tensor APIs and the default URMA engine are preserved.

```python
s = pld.system.make_session(pld.get_comm_ctx(src), engine=pld.CommEngine.RDMA)
pair = pld.tensor.get_async_event(dst, peer, src, s)
pld.system.defer_wait_event(pair[1], s)
```

PUT uses `pld.tensor.put_async_event(dst, peer, src, s)`. Both directions return
`(dst_alias, event)`. Tuple unpacking, direct `pair[1]` and omitted completion
sessions are supported. Each event must be deferred exactly once; an explicit
completion session must match its producer. The submission helper reuses that
session, checks capacity and registers the condition once. Defer codegen is a
verified marker and does not register it again. Submission/registration failure
fails the task and blocks successors. AICPU observes conditions after the issuing
AIV FIN; FIN alone does not establish RDMA success.

The AIV adapter builds one peer-independent `pto::comm::AsyncSession` for each
explicit constructor. The session binds scratch, local rank and sync ID on QP 0.
Each transfer translates the remote view with `RdmaPeerTensor`, builds
`RdmaTput(dst, src, workspace, peer)` or `RdmaTget(dst, src, workspace, peer)`
and calls `send_request_entry(ctx, request, session)`. The peer may change
between submissions. The tile operand stays live through the final PTOAS call
so the planner cannot reuse its storage early. Only the constructor binds it.
If the queue is busy, the adapter calls `fail_request` because the generated
kernel cannot retry the unsent request.

The constructor bridge obtains the task's deferred `AsyncCtx`, validates its
communication domain/workspace and rank, adapts the planned UB tile, and calls
ISA `BuildAsyncSession<RDMA>`. A false constructor result fails the task even
when no transfer follows. It does not post WQEs, poll or reclaim a CQ. PTOAS
0.80's native builders lower to SDMA and URMA; the current URMA builder does not
provide RDMA's rank/scratch/success contract. Until that native lowering exists,
the small bridge keeps SDK task-state handling out of generated business code.
Submission still owns defer registration; AICPU owns completion progress.

Both endpoints must be contiguous, same-dtype registered windows in one RDMA-only
DEVICE domain. QP 0 is used; positive byte counts must be 64-byte aligned and at
most INT32_MAX. `MaterializeAsyncSessions` creates a row-major UINT8 Vec tile of static shape
`[1, 512]` immediately before each RDMA constructor that omits scratch. Explicit
scratch must be the direct result of `pl.tile.create` with the same dtype, shape,
layout and memory space. `MaterializeAsyncSessions` rejects slices, extracts and
aliases before merging sessions. Each lowered `pld.tile.put_async`
or `pld.tile.get_async` references the constructor's tile, keeping it live through
the last submission. Tensor event calls have no scratch argument. RDMA sessions
remain distinct even when they share a window. `rdma_config` still flows
through prepare/create_comm_domain to the SDK. Host code prepares resources and
schedules tasks.

Transfer length uses the full `shape`. A `[1,64]` FP32 view with
`valid_shape=[1,16]` still transfers 256 B. Dense symbolic single-row views
`[1,n]` are supported. Views with gaps between rows are rejected.
The V1 Tensor operations and native `wait_event` remain URMA-only.

Binary cache entries and generated sidecars distinguish the effective SDK compile
options. Switching RDMA ON to OFF therefore recompiles and rejects unsupported
kernels even in an existing artifact directory with old `.o` files. Existing Simpler
and PTO-ISA revision checks invalidate helper changes; no RDMA ABI field is stored.
Regenerate older artifacts. The A3 SDK supplies the IN_DIE backend flags.
Set `SIMPLER_ENABLE_PTO_RDMA_WORKSPACE=ON` to opt into the dedicated hardware
tests. This test setting does not switch the SDK backend on or off.

Dedicated acceptance covers Tensor PUT/GET × defer × 256 B, 4 KiB and 64 KiB: reused
explicit sessions, dependent GET consumers, remote PUT targets, unchanged sources,
both canaries and failure blocking successors. Prepare device binaries outside
the queue with `tests/scripts/prepare_rdma_onboard.py`, then submit each
`test_registered_rdma_tensor_events` case separately through task-submit. The GET
preparation also creates `failure-get-defer-256/{fill_all,transfer_all,readback_all}`
for `test_failed_rdma_blocks_successor`. Dedicated JUnit must have zero skips.
CQ wraparound, concurrent tasks sharing a CQ and A5
hardware are not established by these cases.

A rejected request can poison its native run lane. Domain release and worker
close can then report unconfirmed reclamation. The worker retains unreleased
native handles. Failure recovery is tracked in
[simpler #2823](https://github.com/hw-native-sys/simpler/issues/2823).
The isolated negative case verifies the propagated error, blocked consumer and
retained ownership. It does not claim that failed-run resources were reclaimed.

From an empty output directory, prepare all seven cases outside the device queue:

```bash
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --operation=get
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --operation=put
```
