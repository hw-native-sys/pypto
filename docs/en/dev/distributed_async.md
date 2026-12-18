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
alias and one event. The Tensor calls use default controls and accept dense, equal-shaped GM views
of the same dtype. Lowering uses their offsets directly and preserves one completion owner per event.

Both endpoints require row-major ND layout. Explicit strides must be static and match the dense
row-major strides even on axes of extent one. For a `[1, 32]` view, `[32, 1]` is accepted and
`[64, 1]` is rejected even though both select the same bytes. This check applies to the endpoint
views independently of the subregion rules above.

`pld.tile.get_async(dst, peer, src, session)` submits one contiguous range of 1 byte through 256 MiB. The ISA session belongs to the issuing AIV and the source window's communication domain. The pinned ISA's contiguous GET takes the local and remote addresses directly. Lowering fills in the submitting session for `wait_event(event)`, so the native wait has explicit event and session operands.

For native GET and Gather PUT submission, select `cqe_policy` (`pld.UrmaCqePolicy.OneCqe`, `NoCqe`, or `Final`), `submit_mode` (`pld.AsyncSubmitMode.Immediate`, `Defer`, or `DeferAndSubmit`), and an optional integer `batch_size` in `[0, INT32_MAX]` (positive for deferred submission). Omitting the controls uses OneCqe, Immediate and the backend threshold UINT32_MAX. Defer tests the current call's threshold against the accumulated count for each affected queue. A wait never publishes deferred work. Leave NoCqe events unconsumed and wait on a covering Final before reading the data. The caller owns publication and final completion. Using `defer_wait_event` requires omitting all three controls.

The entire `src` byte range must lie in the memory region registered for `peer` in the session's domain.
The local `dst` may be ordinary device GM or a window in another domain.

`pld.tile.put_async(dst, peer, src, session)` submits one Gather PUT and accepts the same per-call
`cqe_policy`, `submit_mode`, and `batch_size` controls as GET on the native wait path.
The native Gather PUT adapter maps those controls without a runtime-indexed enum table, so it does
not inherit the A5 `.rodata` lookup defect tracked by issue #3808.
Choose one completion operation per event. With `pld.system.wait_event(event)` or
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

## Session reuse

The compiler may reuse a `pld.system.make_session` result for later calls with the same engine and the same originating window in one function — the distributed tensor the session's context was queried from, so two separate `pld.system.get_comm_ctx(w)` queries on one window share a session. A session is peer-independent, so one session can serve submissions to multiple peers. This optimization removes duplicate constructions without moving a construction site: a session created in a branch or loop remains local to that region, and sessions are not reused across lane-changing scopes or functions. The user still gets one completion event per async submission and must complete each event according to the explicit-session API contract.
