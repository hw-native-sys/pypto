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

Before merging, the pass checks that each scratch operand of `pld.system.make_session`
is defined directly by `tile.create`. A slice can turn into a separate `tile.extract`
at each use, allowing the memory planner to reuse the constructor's UB too early.
This check also covers discarded constructors. RDMA sessions remain distinct.
Only URMA sessions are eligible for merging.

Candidates are keyed by `(engine, originating window)` — the distributed tensor the session's context was queried from, not the context value itself. `FlattenCallExpr` mints a fresh temporary per extracted call and does no CSE, so `make_session(ctx)` and `make_session(get_comm_ctx(w))` with `ctx = get_comm_ctx(w)` arrive on two distinct context `Var`s although both name one domain; on Ascend950 that was the difference between one `pto.comm.build_urma_session` and two. A session is peer-independent and carries no per-query state, so two sessions on one window are interchangeable by construction.

The window behind a session is resolved by `SessionOrigins` (`src/ir/transforms/utils/session_origin.h`), shared with [`MaterializeDistTensorCtx`](53-materialize_dist_tensor_ctx.md) — only the identity differs: the window parameter here, the materialized `CommCtx` `Var` there. A null origin means *not determined* (the walk cannot see it, or two windows reach the value on different paths) and is always read as "decline to merge", never as a match.

The pass does **not** name an inline `make_session` operand. A session is mutable state shared by reference, so an operand that is not a `Var` cannot be referred to by a later completion — but `FlattenCallExpr` already binds every nested call to a temporary, and this pass declares `NoNestedCalls` as a prerequisite instead of repeating that extraction. Argument extraction keeps one owner, and the pipeline proves the property holds here rather than this pass assuming it. A standalone caller that starts from nested DSL text runs `flatten_call_expr()` first, exactly as the pipeline does.

Stage 2's completion mode (`"wait"` or `"defer"`) records whether a transfer's event is consumed by `pld.system.defer_wait_event`, which is how the Ascend backend chooses between native PTOAS submission and the Simpler adapter. It is classified with the same walk `AsyncHandleProvenance` uses, so the pass and that property cannot disagree about which consumer owns an event.

## Contract and limits

- The session is peer-independent; peer, direction, endpoint, and transfer size are not part of the key.
- The pass operates per function and never merges sessions across functions.
- An existing session can be reused inside an `if` arm or loop body when it was constructed before that region. A session created only inside a branch or loop is not exported to sibling or following code.
- Construction sites are never moved. In particular, a loop-local construction is not hoisted.
- Scope boundaries reset the available anchors. This includes `ScopeStmt` subclasses and SIMT scopes, preventing reuse across regions that may execute on distinct lanes.
- Calls whose originating window cannot be determined are left untouched — the walk cannot see it, or two windows reach the context on different paths. This conservative under-merge avoids treating two unrelated windows as one.
- Only a window taken as a `DistributedTensor` parameter is an identity. A window produced by an allocation, or a session built from a `CommCtx` *parameter* with no `get_comm_ctx` in the function, resolves to nothing and is never merged. The second case is a deliberate narrowing: the previous comm-ctx-value key did merge those, and keying on the window trades that for recognising two separate queries on one window, which is the case that occurs in practice.
- A session read by a submission carrying explicit controls (`cqe_policy`, `submit_mode`, `batch_size`) is never merged. The A5 runtime keeps the submit mode, CQE policy and deferred batch count on the session object, and admits a session on the deferred path only while all three hold their defaults, so collapsing a controlled session would both join batch accumulators and risk handing the deferred path a session it refuses. The submission's session operand and the "carries controls" test both come from the operator registry, so a submission op added later is covered without changing this pass.

The pass removes calls only. It does not clone or create a session, preserving `make_session`'s `set_no_duplicate()` lane semantics. An unbound `EvalStmt` has no result that later operations can reference and is not a reuse candidate.

## URMA workspace diagnostics

The [workspace analysis](../../../../src/ir/transforms/utils/urma_workspaces.cpp) groups
distributed parameters that share an URMA workspace at every call site. Each materialized
HOST scope with the `urma` engine seeds a separate group. The analysis follows aliases,
views and returned windows through `Call` and `Submit`. If one call passes windows from
domain A and another passes windows from domain B, the pair still qualifies when each
call stays within one domain. One split pair or unknown binding defeats that proof.

At debug level the pass logs each parameter's workspace class. Compare classes only
within a function. Zero means unknown, even when both parameters have class zero.
The verifier and context materializer report the proof in cross-window diagnostics.
Each consumer analyzes its current program on demand. Cross-window URMA reuse remains
disabled. Each transfer retains its own remote context, address and offset.

## Pipeline position

Runs immediately after [`MaterializeCommDomainScopes`](50-materialize_comm_domain_scopes.md) and before [`LowerHostTensorCollectives`](52-lower_host_tensor_collectives.md). At this point the domain and engine are known, and the host dispatch structure that needs the session identity is still present.

It requires `NoNestedCalls`, `CommDomainScopesMaterialized` and `AsyncHandleProvenance`. The first is produced by `FlattenCallExpr` in the common tensor prefix and is what guarantees every session operand is already a `Var`; the other two are produced by `MaterializeCommDomainScopes`, and `AsyncHandleProvenance` is what guarantees each event has a unique, statically traceable consumer, whose completion mode is stamped in stage 2.

`AsyncHandleProvenance`'s event/session pairing check must run **before** this pass deduplicates. A GET submitted on `s1` followed by `wait_event(e, s2)` has to be reported even when `s1` and `s2` share a reuse key; merging first would rewrite `s2` to `s1` and erase the mismatch. The pipeline normally checks this after `MaterializeCommDomainScopes`. A standalone
`MaterializeAsyncSessions` invocation checks the original definitions too.
When a wait names the wrong session through an alias, the diagnostic identifies
the wait and both constructors when source locations are available.

`MaterializeDistTensorCtx`, which runs later, keeps the check that a URMA submission's session and its remote window come from the same `DistributedTensor` parameter. That check needs that pass's communication-context plan; the session itself does not, which is why the two are separated.

The produced `AsyncSessionsMaterialized` property checks four things:

1. every explicit session operand refers to an earlier `make_session` result in the same function;
2. every event submission carries a completion mode that agrees with the consumer of its event, with a `NoCqe` submission — which has no consumer — classified as `"wait"`;
3. a wait on an event names the session that transfer was submitted on;
4. a URMA transfer's remote endpoint — the source of a GET, the destination of a PUT, views included — resolves to the same distributed tensor as the window its session was built from.

(2) and (3) only become true once this pass has run. The property is therefore **not** in `GetDefaultVerifyProperties()`: an explicit pre-lowering `run_verifier()` has to keep accepting the authored one-operand `pld.system.wait_event(e)`, which is precisely the form this pass completes. It stays in `GetVerifiedProperties()`, so the pipeline checks it where the pass declares it produced, and nowhere earlier.

The classification in (2) reuses the walk the pass stamps from, so pass and verifier cannot disagree about which consumer owns an event — through its non-throwing entry point `ClassifyEventTransfers`, not `CollectDeferredEventTransfers`, so an `AsyncHandleProvenance` defect is reported as a diagnostic alongside the other properties instead of aborting the verifier. In (3), only the *missing* binding is new: `AsyncHandleProvenance` already rejects an authored two-operand wait that names another submission's session, and it must keep doing so **before** deduplication. Repeating that comparison here therefore guards against a defect in the pass's own binding rather than against authored IR.

(4) is the guard on the reuse key. The pass merges exactly when two sessions resolve to one window, so a merge cannot create a mismatch; if it ever did, this reports it in window terms at the boundary of the pass that owns session identity, instead of surfacing two passes later as a context-identity failure inside `MaterializeDistTensorCtx`. It is deliberately weaker than that later check: an origin the walk cannot determine is skipped rather than rejected, the same "decline, never assert" rule the key itself follows.

## Source

- Pass: [src/ir/transforms/materialize_async_sessions_pass.cpp](../../../../src/ir/transforms/materialize_async_sessions_pass.cpp)
- Verifier: [src/ir/verifier/verify_async_sessions.cpp](../../../../src/ir/verifier/verify_async_sessions.cpp)
- Tests: [tests/ut/ir/transforms/test_materialize_async_sessions.py](../../../../tests/ut/ir/transforms/test_materialize_async_sessions.py)
