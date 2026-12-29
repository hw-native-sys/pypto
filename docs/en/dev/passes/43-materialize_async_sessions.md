# MaterializeAsyncSessions Pass

`MaterializeAsyncSessions` merges URMA sessions for the same workspace on one AIV and binds each completion to its submitting session. A second native session on the same queue group can invalidate the first session's wait, even when both payloads arrive.

## Stages

The pass specializes functions by URMA domain layout when necessary. In each InCore body it checks event ownership and records deferred submissions by their result tuple before redirecting any handles. These checks also run when automatic property verification is disabled.

| Stage | What it does | Why the order matters |
| ----- | ------------ | --------------------- |
| 1. Deduplicate | Reuse the dominating session for each proven URMA workspace in the same AIV scope | Preserve each post's remote context, address and offset. |
| 2. Bind | Bind UB scratch, stamp completion modes and supply the submitting session to event-only waits | Runs last so a binding names the session that survived stage 1, never one just removed. |

Before merging, the pass checks that each scratch operand of `pld.system.make_session`
is defined directly by `tile.create`. A slice can turn into a separate `tile.extract`
at each use, allowing the memory planner to reuse the constructor's UB too early.
This check also covers discarded constructors. RDMA sessions remain distinct.
Configuration never disqualifies an otherwise eligible URMA session.

[SessionOrigins](../../../../src/ir/transforms/utils/session_origin.h) traces a session to its source window. The pass groups windows by their URMA workspace. `FlattenCallExpr` may introduce separate temporaries for two queries of the same window, so a fresh context variable alone does not imply a new workspace.

`FlattenCallExpr` binds inline session expressions to variables before this pass. A standalone caller starting from nested DSL text must run `flatten_call_expr()` first.

Stage 2's completion mode (`"wait"` or `"defer"`) records whether a transfer's event is consumed by `pld.system.defer_wait_event`, which is how the Ascend backend chooses between an ISA submission with an in-kernel wait and Simpler task completion. It is classified with the same walk `AsyncHandleProvenance` uses, so the pass and that property cannot disagree about which consumer owns an event.

After merging, the pass resolves each Tile PUT or GET through aliases and policy views.
The fifth operand references the physical session's UINT8 Vec tile, keeping it live
through the last submission. A compiler-created `tile.create` immediately precedes
its constructor in the same branch or loop.

- **A3 RDMA** requires an InCore constructor. The pass checks the Vec placement of
  explicit scratch or creates a `[1, 512]` tile for each constructor that omits it.
  The native builder needs this storage even when the result is discarded.
- **A5 URMA** receives a `[1, 2048]` tile per physical queue with Tile submissions.
  The queue retains staged WQEs across loops and policy changes. Unused constructors
  need no tile. Independent live queues receive separate storage.

## Contract and limits

- The peer, direction, transfer size and address can vary between submissions. The session stays local to the function and issuing AIV.
- Reuse requires a dominating constructor that still owns its queue on every incoming path, including loop backedges. An unresolved or discarded L3 constructor can take over a queue and stops reuse.
- A constructor inside a loop or branch stays local to that region. Scope boundaries, including SIMT scopes, reset reuse because the executing lane may change.
- When either constructor has a `set_session_config` through any alias, including an empty reset, the pass merges as usual and warns once per surviving session. Default-only merges are silent.
- The pass keeps one physical `make_session` and creates internal `pld.system.session_view` bindings for the logical policies at their original construction sites. A loop-local handle starts with defaults on every iteration. Aliases resolve to the same policy.
- Before sharing queues, the pass removes a setter when a later write to the same logical handle supersedes it before any submission can observe it. A wait consumes an existing event and does not read the new policy. Conditional writes cannot erase an incoming policy needed on another path. Surviving setters stay in program order.
- For merged handles, A5 selects the submitting handle's CQE policy, submission mode and threshold before posting. It leaves the queue cursor and staged requests intact. Waits use the shared queue, while the verifier matches events and determines deferred ownership using the original logical handles.
- Without HOST bindings, reuse requires the same originating window. An unresolved context or a discarded constructor cannot supply a reusable handle.

## URMA workspace diagnostics

The [workspace analysis](../../../../src/ir/transforms/utils/urma_workspaces.cpp) follows aliases, views and returned windows through `Call` and `Submit`. It tracks two partitions of distributed parameters. In both, each materialized HOST domain with the `urma` engine starts in its own group, distinct from every external domain. The **exact** partition assigns each external HOST parameter a separate group. The **possible** partition groups all external parameters together because `worker.submit` supplies their domains at runtime. Aliases of one parameter stay together in both.

The pass compares arguments within each call and intersects each partition across callers. Group numbers are local to one function. Zero denotes missing lineage and cannot prove a match.

| L3 relationship | One explicit session | Independent constructors on the same AIV |
| --------------- | -------------------- | ---------------------------------------- |
| Same exact group | Accept sharing | Merge when the earlier session still owns the queue |
| Different possible groups at any call site, including internal versus external | Reject the conflicting transfer | Keep separate for that layout |
| Same possible group but different exact groups | Warn and preserve the shared handle | Warn and keep the handles separate |

For ambiguous external windows, materialization warns once per group. The caller must use **one `make_session` result per actual external URMA domain on each AIV in an InCore invocation**. The verifier and context pass accept the binding without repeating the warning.

If a HOST call passes `(e, f, e)`, the first and third arguments refer to the same external parameter. On one AIV, the third PUT reuses the first session even when the kernel constructs a session for `f` in between. All three events retain their own waits. If `worker.submit` binds `e` and `f` to one domain, the caller must explicitly share one session across all three PUTs.

For example, calls with `(a, b)` in domain A and `(c, d)` in domain B both use one session. If another call passes `(a, c)`, a kernel with independent constructors needs two layouts. [Layout specialization](../../../../src/ir/transforms/utils/specialize_urma_layouts.cpp) directs the first two calls to a body with one constructor and the third to a body with two, specializing intermediate dispatchers as needed. An explicit request to share across `(a, c)` remains an error.

## Pipeline position

Runs immediately after [MaterializeCommDomainScopes](42-materialize_comm_domain_scopes.md)
and before [InitMemRef](44-init_memref.md). Pipeline replication has finished and
HOST dispatches still identify the internal domains. Storage planning sees each
specialized kernel with its surviving constructors and final consumer bindings.
External domains are bound at runtime.

It requires `NoNestedCalls`, `CommDomainScopesMaterialized` and `AsyncHandleProvenance`. The first is produced by `FlattenCallExpr` in the common tensor prefix and is what guarantees every session operand is already a `Var`; the other two are produced by `MaterializeCommDomainScopes`, and `AsyncHandleProvenance` is what guarantees each waitable event has a unique, statically traceable consumer, whose completion mode is stamped in stage 2.

`AsyncHandleProvenance`'s event/session pairing check must run **before** this pass deduplicates. A GET submitted on `s1` followed by `wait_event(e, s2)` has to be reported even when `s1` and `s2` share a reuse key; merging first would rewrite `s2` to `s1` and erase the mismatch. The pipeline normally checks this after `MaterializeCommDomainScopes`. A standalone
`MaterializeAsyncSessions` invocation checks the original definitions too.
When a wait names the wrong session through an alias, the diagnostic identifies
the wait and both constructors when source locations are available.

[`MaterializeDistTensorCtx`](53-materialize_dist_tensor_ctx.md) applies the same domain rules to the materialized contexts. Each transfer retains the context of its own remote window.

The produced `AsyncSessionsMaterialized` property checks four things:

1. every explicit session operand refers to an earlier `make_session` result in the same function;
2. every event submission carries a completion mode that agrees with the consumer of its event, with a `NoCqe` submission — which has no consumer — classified as `"wait"`;
3. a wait on an event names the session that transfer was submitted on;
4. the session is compatible with the remote window of a URMA transfer (GET source or PUT destination, including views). RDMA checks the registered windows against the session domain at submission.

(2) and (3) only become true once this pass has run. The property is therefore **not** in `GetDefaultVerifyProperties()`: an explicit pre-lowering `run_verifier()` has to keep accepting the authored one-operand `pld.system.wait_event(e)`, which is precisely the form this pass completes. It stays in `GetVerifiedProperties()`, so the pipeline checks it where the pass declares it produced, and nowhere earlier.

The classification in (2) reuses the walk the pass stamps from, so pass and verifier cannot disagree about which consumer owns an event — through its non-throwing entry point `ClassifyEventTransfers`, not `CollectDeferredEventTransfers`, so an `AsyncHandleProvenance` defect is reported as a diagnostic alongside the other properties instead of aborting the verifier. In (3), only the *missing* binding is new: `AsyncHandleProvenance` already rejects an authored two-operand wait that names another submission's session, and it must keep doing so **before** deduplication. Repeating that comparison here therefore guards against a defect in the pass's own binding rather than against authored IR.

For (4), missing local lineage is checked later by `MaterializeDistTensorCtx`. Distinct parameters in standalone InCore IR still require separate sessions.

## Source

- Pass: [src/ir/transforms/materialize_async_sessions_pass.cpp](../../../../src/ir/transforms/materialize_async_sessions_pass.cpp)
- Verifier: [src/ir/verifier/verify_async_sessions.cpp](../../../../src/ir/verifier/verify_async_sessions.cpp)
- [Session rewrites](../../../../tests/ut/ir/transforms/test_materialize_async_sessions.py) and [domain checks](../../../../tests/ut/ir/verifier/test_async_sessions.py)
