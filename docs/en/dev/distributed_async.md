# Async transfer validation

`pld.tensor.put_async(dst, peer, src, session)` writes the peer's `dst`.
`pld.tensor.get_async(dst, peer, src, session)` reads the peer's `src`.
Both require a session and return `(dst_alias, event)`. The alias shares the
destination's type and storage. Submission alone does not establish completion.

Create the session from the remote window's context. Select the engine on
`pld.system.make_session` (A5 URMA by default, or A3 RDMA). Pass an integer
or index scalar for `peer`. The compiler rejects negative constant ranks.
Use dense `pl.tensor.view` operands to select a subregion. The transfer takes
the entire view and accepts no offsets, shape or engine arguments.

To let a dependent task consume the destination, explicitly hand the event to
the issuing task. For example, a PUT of one row to each peer can reuse one session.

```python
ctx = pld.get_comm_ctx(data)
s = pld.system.make_session(ctx)
row = pl.tensor.view(data, [1, SIZE], offsets=[my_rank, 0])
for peer in pl.range(pld.nranks(ctx)):
    if peer != my_rank:
        _, sent = pld.tensor.put_async(row, peer, row, s)
        pld.system.defer_wait_event(sent)
```

Keep the source unchanged until the issuing task retires. A dependent task can
then reuse it. The receiving rank still needs a cross-rank handshake before
reading the incoming row.

## Contiguous GET and PUT with an explicit A5 URMA session

Use the URMA domain of the GET source or PUT destination. Each submission returns
a destination alias and one event. Both endpoints must be dense row-major ND views with matching
shapes and dtypes. Lowering uses their offsets directly. Explicit strides must be static and dense
on non-singleton axes. A `[1, 32]` view accepts both `[32, 1]` and `[64, 1]`. A `[2, 32]` view
rejects the latter because it leaves a gap between rows.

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

Split larger payloads into dense views of at most 256 MiB and complete each
waitable event separately.

### Workspace and window validation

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
addressable through a view. The host checks symbolic sizes when the window
declaration executes. The URMA adapter rejects an out-of-range peer, the local
rank as peer, and a remote range outside the window. Callers must keep dynamic
view coordinates within their parent tensors.

## URMA session reuse

On one AIV in an InCore invocation, use one `pld.system.make_session` result across all peers and remote windows of each URMA domain. A new native session can claim the same queue group and cause a pending wait to return false. Check the status of each wait independently of the data.

In L3, [MaterializeAsyncSessions](passes/43-materialize_async_sessions.md) reuses a session for a proven shared workspace only if its constructor runs on every path to the later construction and the session still owns the queue on that AIV. A scope boundary or a change of queue ownership ends reuse. Each submission keeps its own event.

Sharing across known different domains fails compilation. If only `worker.submit` can establish whether two external parameters share a domain, the pass warns and preserves the session choices in the source. Check the actual bindings at each submission. Standalone InCore IR requires the same originating window for reuse.

Configuration does not block reuse. When the compiler merges sessions and either has a `set_config` call, including a reset through an alias, it warns once for the shared session. The handles share one physical queue, including its cursor and pending batch. Each logical handle retains its own `cqe_policy`, `submit_mode` and `batch_size`. An alias sees updates to its original handle. A different handle keeps its own settings and eligibility for `defer_wait_event`.

For example, configure two handles on the same queue with `Defer` thresholds of 8 and 2. The first PUT stages one request. A second PUT on the other handle sees the shared count reach 2 and publishes both requests. To change the policy for all aliases together, configure one handle and reuse it explicitly.

## A3 RDMA sessions and events

Select `pld.CommEngine.RDMA` when creating the session. A3 RDMA requires
`defer_wait_event` for every transfer and does not support in-kernel `wait_event`.

```python
s = pld.system.make_session(pld.get_comm_ctx(src), engine=pld.CommEngine.RDMA)
pair = pld.tensor.get_async(dst, peer, src, s)
pld.system.defer_wait_event(pair[1], s)
```

PUT uses `pld.tensor.put_async(dst, peer, src, s)`. Both directions return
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
