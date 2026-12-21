# MaterializeAsyncSessions Pass

`MaterializeAsyncSessions` owns the async session lifetime: it collapses the sessions that are interchangeable, and binds each submission and completion to the session it acts on.

## Stages

For each InCore body, the pass first checks event ownership and records deferred
submissions by their result tuple. It does so even when automatic property checks
are disabled. Replacing a session leaves these tuple definitions intact.
The two rewriting stages then run in order.

| Stage | What it does | Why the order matters |
| ----- | ------------ | --------------------- |
| 1. Deduplicate | Collapses constructions that share a key, redirecting uses of a later duplicate to the earliest dominating one | — |
| 2. Bind | Stamps each submission's completion mode, and gives an event-only `wait_event` the session that submitted its transfer | Runs last so a binding names the session that survived stage 1, never one just removed. |

URMA candidates are keyed by engine and proven workspace within the function. If the workspace is unknown, the key falls back to the originating window parameter. Two independent `get_comm_ctx(w)` queries can therefore share a session even without a HOST binding. RDMA constructors keep their individual scratch buffers.

The window behind a session is resolved by `SessionOrigins` (`src/ir/transforms/utils/session_origin.h`), shared with [`MaterializeDistTensorCtx`](53-materialize_dist_tensor_ctx.md) — only the identity differs: the window parameter here, the materialized `CommCtx` `Var` there. A null origin means *not determined* (the walk cannot see it, or two windows reach the value on different paths) and is always read as "decline to merge", never as a match.

The pass does **not** name an inline `make_session` operand. A session is mutable state shared by reference, so an operand that is not a `Var` cannot be referred to by a later completion — but `FlattenCallExpr` already binds every nested call to a temporary, and this pass declares `NoNestedCalls` as a prerequisite instead of repeating that extraction. Argument extraction keeps one owner, and the pipeline proves the property holds here rather than this pass assuming it. A standalone caller that starts from nested DSL text runs `flatten_call_expr()` first, exactly as the pipeline does.

Stage 2's completion mode (`"wait"` or `"defer"`) records whether a transfer's event is consumed by `pld.system.defer_wait_event`, which is how the Ascend backend chooses between native PTOAS submission and the Simpler adapter. It is classified with the same walk `AsyncHandleProvenance` uses, so the pass and that property cannot disagree about which consumer owns an event.

## Contract and limits

- The session is peer-independent; peer, direction, endpoint, and transfer size are not part of the key.
- The pass operates per function and never merges sessions across functions.
- A surviving URMA constructor claims a new queue epoch on the issuing AIV. A configured, discarded or unproven construction can therefore invalidate a previous candidate. Different keys alone cannot prove disjoint queues.
- Both arms of an `if` can use a dominating session. It remains available after the join only if both arms preserve it. A loop can inherit a session only when no construction can replace the owner on the backedge. A branch or loop never exports a new session.
- Construction sites are never moved. In particular, a loop-local construction is not hoisted.
- Scope boundaries reset the available anchors. This includes `ScopeStmt` subclasses and SIMT scopes, preventing reuse across regions that may execute on distinct lanes.
- Calls whose originating window cannot be determined are left untouched — the walk cannot see it, or two windows reach the context on different paths. This conservative under-merge avoids treating two unrelated windows as one.
- Only a window taken as a `DistributedTensor` parameter is an identity. A window produced by an allocation, or a session built from a `CommCtx` *parameter* with no `get_comm_ctx` in the function, resolves to nothing and is never merged. The second case is a deliberate narrowing: the previous comm-ctx-value key did merge those, and keying on the window trades that for recognising two separate queries on one window, which is the case that occurs in practice.
- A setter through any alias, including an empty `s.set_config()`, excludes the construction from reuse. An explicit Tile override also excludes it because the queue can retain pending requests. The pass marks submissions on configured handles with `uses_session_config`. Native submissions without Tile overrides then read the existing policy by reference.

The pass removes calls only. It never moves or duplicates a construction, preserving `make_session`'s `set_no_duplicate()` lane semantics.

## URMA workspace identity

The [workspace analysis](../../../../src/ir/transforms/utils/urma_workspaces.cpp) groups
distributed parameters that share an URMA workspace at every call site. Each materialized
HOST scope with the `urma` engine seeds a separate group. The analysis follows aliases,
views and returned windows through `Call` and `Submit`. If one call passes windows from
domain A and another passes windows from domain B, the pair still qualifies when each
call stays within one domain. One split pair or unknown binding defeats that proof.

At debug level the pass logs each parameter's workspace class. Compare classes only
within a function. Zero means unknown, even when both parameters have class zero.
A loop carry retains its initial window when the backedge resolves to that window.
An unresolved backedge invalidates that seed before the analysis propagates any calls,
including calls earlier in the loop body.

The optimizer, verifier and context materializer each analyze their input on demand.
Two distinct windows can use one session only with a common nonzero class. Each
transfer still uses its own remote context, address and offset. Combining default
constructors leaves the submission order, event count and wait count unchanged.

## Pipeline position

Runs immediately after [`MaterializeCommDomainScopes`](50-materialize_comm_domain_scopes.md) and before [`LowerHostTensorCollectives`](52-lower_host_tensor_collectives.md). At this point the domain and engine are known, and the host dispatch structure that needs the session identity is still present.

It requires `NoNestedCalls`, `CommDomainScopesMaterialized` and `AsyncHandleProvenance`. The first is produced by `FlattenCallExpr` in the common tensor prefix and is what guarantees every session operand is already a `Var`; the other two are produced by `MaterializeCommDomainScopes`, and `AsyncHandleProvenance` is what guarantees each event has a unique, statically traceable consumer, whose completion mode is stamped in stage 2.

`AsyncHandleProvenance`'s event/session pairing check must run **before** this pass deduplicates. A GET submitted on `s1` followed by `wait_event(e, s2)` has to be reported even when `s1` and `s2` share a reuse key; merging first would rewrite `s2` to `s1` and erase the mismatch. The pipeline normally checks this after `MaterializeCommDomainScopes`. A standalone
`MaterializeAsyncSessions` invocation checks the original definitions too.
When a wait names the wrong session through an alias, the diagnostic identifies
the wait and both constructors when source locations are available.

`MaterializeDistTensorCtx` checks the session against the remote endpoint again while materializing the context of each window. Reusing a queue never substitutes one endpoint's context for another.

The produced `AsyncSessionsMaterialized` property checks four things:

1. every explicit session operand refers to an earlier `make_session` result in the same function;
2. every Tensor or Tile event submission carries a completion mode that agrees with the consumer of its event, with a `NoCqe` submission — which has no consumer — classified as `"wait"`;
3. a wait on an event names the session that transfer was submitted on;
4. the remote endpoint of a URMA transfer (GET source or PUT destination, including views) comes from the session's window or a proven member of its workspace. RDMA checks the registered windows against the session domain at submission.

(2) and (3) only become true once this pass has run. The property is therefore **not** in `GetDefaultVerifyProperties()`: an explicit pre-lowering `run_verifier()` has to keep accepting the authored one-operand `pld.system.wait_event(e)`, which is precisely the form this pass completes. It stays in `GetVerifiedProperties()`, so the pipeline checks it where the pass declares it produced, and nowhere earlier.

The classification in (2) reuses the walk the pass stamps from, so pass and verifier cannot disagree about which consumer owns an event — through its non-throwing entry point `ClassifyEventTransfers`, not `CollectDeferredEventTransfers`, so an `AsyncHandleProvenance` defect is reported as a diagnostic alongside the other properties instead of aborting the verifier. In (3), only the *missing* binding is new: `AsyncHandleProvenance` already rejects an authored two-operand wait that names another submission's session, and it must keep doing so **before** deduplication. Repeating that comparison here therefore guards against a defect in the pass's own binding rather than against authored IR.

For (4), two known, distinct windows without a common workspace produce a diagnostic at the transfer identifying the session constructor. If a window origin is unavailable, the optimizer declines to merge and the property leaves the final check to `MaterializeDistTensorCtx`.

## Source

- Pass: [src/ir/transforms/materialize_async_sessions_pass.cpp](../../../../src/ir/transforms/materialize_async_sessions_pass.cpp)
- Verifier: [src/ir/verifier/verify_async_sessions.cpp](../../../../src/ir/verifier/verify_async_sessions.cpp)
- Tests: [tests/ut/ir/transforms/test_materialize_async_sessions.py](../../../../tests/ut/ir/transforms/test_materialize_async_sessions.py)
