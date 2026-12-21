# Async transfer validation

`pld.tensor.put_async` and `pld.tensor.get_async` lower on the A5 backend to a
dtype-suffixed external helper call (`pypto_urma_{put,get}_async_<dtype>`). The
helper validates the request against both endpoint tensor extents and the
communication window, requests the URMA workspace from the IR `engines` field,
and submits through the existing runtime entry point; it never polls.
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

## Explicit-session Scatter GET and Gather PUT on A5 TMR

`pld.tensor.get_async_event(dst, peer, src, session=s)` and
`pld.tensor.put_async_event(dst, peer, src, session=s)` use the same A5 emitters as their Tile counterparts.
Build `s` from the remote endpoint (GET source or PUT destination). Each operation returns a destination
alias and one event. The Tensor calls read session policy and accept dense, equal-shaped GM views
of the same dtype. Lowering uses their offsets directly and preserves one completion owner per event.

Both endpoints require row-major ND layout. Explicit strides must be static and match the dense
row-major strides even on axes of extent one. For a `[1, 32]` view, `[32, 1]` is accepted and
`[64, 1]` is rejected even though both select the same bytes. This check applies to the endpoint
views independently of the subregion rules above.

`pld.tile.get_async(dst, peer, src, session)` submits one contiguous range of 1 byte through 256 MiB. The ISA session belongs to the issuing AIV and the source window's communication domain. The pinned ISA's contiguous GET takes the local and remote addresses directly. Lowering fills in the submitting session for `wait_event(event)`, so the native wait has explicit event and session operands.

### Session policy

`s.set_config(...)` and `pld.system.set_session_config(s, ...)` lower to the same ordered statement.
Construction and every setter use `OneCqe`, `Immediate` and `UINT32_MAX` for omitted fields.
An explicit `batch_size` must be an integer in `[0, INT32_MAX]` and positive for either deferred mode.
A setter preserves the queue cursor, staged requests, counters and unconfirmed prefix. It issues no request.
All aliases observe the write. If paths or loop iterations disagree, write the policy before submitting again.

`Defer` compares the accumulated count on each affected queue with the current threshold.
`DeferAndSubmit` publishes the batch. A wait preserves configuration and never publishes staged work.
A `NoCqe` event cannot be consumed, even after a later setter selects `Final`.
The caller must publish and wait on a covering payload-bearing `Final` on the same session and queue.
Only implicit default submissions allow `defer_wait_event`, including when a subsequent setter precedes the defer.
Explicit Tile controls apply a complete tuple for one post, then the persistent policy resumes.

On A5 both directions pass the session by reference. For 15 prefix PUTs and one final row,
the generated loop has one setter before it and one after it. The submit helper takes no
policy arguments and performs no configuration stores on this path. The compiler may unroll the loop.
Use the matched `tile_put_rows` and `session_put_rows` cases in `test_l3_urma_async.py` to check status
and receiver data independently. The `session_get_batch_commit` case stages a GET below 8, changes the
threshold to 2, posts another GET and checks both waits after publication.

The entire `src` byte range must lie in the memory region registered for `peer` in the session's domain.
The local `dst` may be ordinary device GM or a window in another domain.

`pld.tile.put_async(dst, peer, src, session)` submits one Gather PUT and accepts the same per-call
`cqe_policy`, `submit_mode`, and `batch_size` controls as GET on the native wait path.
Both adapters map the controls with conditional expressions because A5 ships only the
`.text` section (see #3808).

For native GET and PUT, Simpler configures the completion queues with `ExternalPoller`.
The generated wait adapter obtains the issuing task's `AsyncCtx` from its raw dispatch arguments
and calls `simpler::urma::wait_native_event` with the original session and event. This lets
the AIV advance the queues before the ISA checks their published tails. Check the Boolean
result before using the data. A failed post or an unpublished completion target returns false.

Choose one completion operation per waitable event. With `pld.system.wait_event(event)` or
`pld.system.wait_event(event, session)`, the issuing AIV waits on the native
`TPUT_ASYNC` event. A successful wait lets the kernel reuse `src`. The receiver
still needs cross-rank synchronization before reading the data. With
`pld.system.defer_wait_event(event)`, Simpler registers completion with the task,
so keep `src` unchanged until that task retires.

For native PUT and GET, PyPTO stores each event and each wait result in an EmitC local at the call site
to work around [PTOAS #1817](https://github.com/hw-native-sys/PTOAS/issues/1817) in version 0.80.
This preserves the order of submissions and waits even when the kernel only reads the success flag
inside a loop that may run zero or more times.

Both PUT paths write the source descriptor into a task-owned GM cache line reserved for the issuing AIV's PTO-ISA queue group. Both use the AIV's native session by reference. The session takes its URMA workspace and remote offset from `dst`. The entire destination range must lie in the MR registered for `peer`. The source may be ordinary local GM or a locally readable window in any communication domain. For either source type, the compiler orders potentially aliasing writes before submission. A pending MTE3 Tile store requires a GM fence. The compiler retains whole-cache maintenance and a fence when it cannot establish the write effects. Descriptor publication has separate synchronization.

Each Gather PUT request is limited to 256 MiB. Fixed extents above this limit are rejected at compile time. Before submission, the adapter checks that the computed byte count is in the range 1 byte through 256 MiB and that the full destination range fits within the communication window. Invalid requests report a task error. The caller must ensure that the source range fits its local allocation and that the destination stays within its own tensor view inside the window.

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
view. A symbolic view or slot size is checked on the host when the window declaration
executes, before its consumers. The generated helper rejects at runtime an invalid peer
(`peer < 0`, `peer >= nranks`, or `peer == rankId`), an out-of-range endpoint
or window byte range, a zero/unaligned byte count, and a missing workspace. All
failures are loud; there is no silent SDMA/RDMA fallback.

**Compatibility.** The return type (`dst`) and completion guarantee are stable.
Capacity validation adds no generated-kernel ABI change; symbolic view/slot
sizes are checked in host orchestration. Static window declarations are now
validated at compile time, so an existing program whose window view exceeds its
backing allocation is rejected instead of compiling. The task owns completion for
`pld.tensor.put_async` and `pld.tensor.get_async`. The explicit-session operations
`pld.tensor.put_async_event` and `pld.tensor.get_async_event` return an event that the issuing
AIV can wait on or hand off to the task. Multi-SGE transfers remain future work.

## URMA session reuse

Explicit Tile controls or any session setter disable automatic reuse, including after a reset.

Within one function and AIV, the compiler can reuse a default URMA session for different peers, views of a window and windows [proven to share a workspace](passes/51-materialize_async_sessions.md#urma-workspace-identity) at every call. Each transfer uses its own endpoint context and address. The compiler preserves the original events and waits. It keeps configured sessions separate, never moves a constructor out of a branch or loop, and never reuses a session across lane-changing scopes.

Building another URMA session on the same AIV and workspace changes the queue epoch. Simpler checks ownership before waiting, so a successful remote write can still be followed by a failed wait. The [session pass](passes/51-materialize_async_sessions.md) discards an earlier candidate at a surviving construction. A programmer retaining an old handle across such a build must finish its work before the build.

## A3 RDMA sessions and events

This release exposes explicit `make_session`, Tile PUT/GET, and `defer_wait_event` only.
Tensor RDMA, implicit session creation/reuse and RDMA native `wait_event` are follow-up work.
Existing URMA Tensor APIs and the default URMA engine are preserved.

```python
scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
s = pld.system.make_session(pld.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)
pair = pld.tile.get_async(dst, peer, src, s)
pld.system.defer_wait_event(pair[1], s)
```

PUT uses `pld.tile.put_async(dst, peer, src, s)`. Both directions return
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
communication domain/workspace and rank, adapts the explicit UB tile, and calls
ISA `BuildAsyncSession<RDMA>`. A false constructor result fails the task even
when no transfer follows. It does not post WQEs, poll or reclaim a CQ. PTOAS
0.80's native builders lower to SDMA and URMA; the current URMA builder does not
provide RDMA's rank/scratch/success contract. Until that native lowering exists,
the small bridge keeps SDK task-state handling out of generated business code.
Submission still owns defer registration; AICPU owns completion progress.

Both endpoints must be contiguous, same-dtype registered windows in one RDMA-only
DEVICE domain. QP 0 is used; positive byte counts must be 64-byte aligned and at
most INT32_MAX. The caller creates a row-major UINT8 Vec tile of static shape `[1, 512]` and passes it
once to `make_session`. Missing scratch or an incompatible dtype, shape, layout or
memory space is rejected at construction. Every PUT/GET reuses this allocation; the
compiler keeps it live through the last submission and does not create tiles or
sessions. `rdma_config` still flows
through prepare/create_comm_domain to the SDK. Host code prepares resources and
schedules tasks.

Transfer length uses the full `shape`. A `[1,64]` FP32 view with
`valid_shape=[1,16]` still transfers 256 B. Dense symbolic single-row views
`[1,n]` are supported. Views with gaps between rows are rejected.
Existing URMA `pld.tensor.get_async_event`,
`pld.tensor.put_async` and `pld.system.wait_event` contracts are not extended here.

Binary cache entries and generated sidecars distinguish the effective SDK compile
options. Switching RDMA ON to OFF therefore recompiles and rejects unsupported
kernels even in an existing artifact directory with old `.o` files. Existing Simpler
and PTO-ISA revision checks invalidate helper changes; no RDMA ABI field is stored.
Regenerate older artifacts. The A3 SDK supplies the IN_DIE backend flags.
Set `SIMPLER_ENABLE_PTO_RDMA_WORKSPACE=ON` to opt into the dedicated hardware
tests. This test setting does not switch the SDK backend on or off.

Dedicated acceptance covers Tile PUT/GET × defer × 256 B, 4 KiB and 64 KiB: reused
explicit sessions, dependent GET consumers, remote PUT targets, unchanged sources,
both canaries and failure blocking successors. Prepare device binaries outside
the queue with `tests/scripts/prepare_rdma_onboard.py`, then submit each
`test_registered_rdma_tile_events` case separately through task-submit. The GET
preparation also creates `failure-get-defer-256/{fill_all,transfer_all,readback_all}`
for `test_failed_rdma_blocks_successor`. Dedicated JUnit must have zero skips.
CQ wraparound, concurrent tasks sharing a CQ and A5
hardware are not established by these cases.

A rejected request can poison its native run lane. Domain release and worker
close can then report unconfirmed reclamation; native handles and ordering
leases remain retained. Failure recovery is tracked in
[simpler #2823](https://github.com/hw-native-sys/simpler/issues/2823).
The isolated negative case verifies the propagated error, blocked consumer and
retained ownership. It does not claim that failed-run resources were reclaimed.

From an empty output directory, prepare all seven cases outside the device queue:

```bash
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --operation=get
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --operation=put
```
