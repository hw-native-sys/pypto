# Persistent L3 execution

Prepared distributed programs normally reuse one Simpler worker but enter a
new `Worker.run()` for every dispatch. Programs that allocate communication
windows therefore allocate and release their CommDomains on every call.

Use `persistent=True` to retain generated CommDomains for the lifetime of the
prepared worker:

```python
with decode.prepare(persistent=True) as worker:
    for _ in range(100):
        worker(x, weights, output)
```

The persistent path is opt-in. The default `prepare()` behavior is unchanged.

## Lifecycle

Generated HOST code calls `orch.get_or_allocate_domain` on every Run, passing
`retain_after_run=persistent`. Simpler validates the domain configuration and
records each use against the current Run, including cache hits.

| Entry | Default | Lifetime |
| ----- | ------- | -------- |
| One-shot call or `compiled.prepare()` | `persistent=False` | Simpler releases the domain after the Run. The next Run allocates a fresh window. |
| `compiled.prepare(persistent=True)` | Explicit opt-in | The prepared Worker retains the domain until close. |
| `exported.bind(...)` | `persistent=True` | The caller can release the handle after its Runs finish or let Worker close reclaim it. Pass `persistent=False` for per-Run allocation. |

## Window contents

A retained Host or Device window keeps its contents across Runs. Simpler runs
the initializer once per allocation. The program must reset signals, advance
epochs or otherwise distinguish fresh data from previous results. For example,
a wait for a counter of one may complete immediately on the next Run if the
previous notification remains in the window.

## Multiple compiled programs

Persistent execution supports the existing multi-program prepared worker:

```python
with prefill.prepare(extra_compiled=[decode], persistent=True) as worker:
    worker.run(prefill, prefill_x, weights, kv_cache)
    worker.run(decode, decode_x, weights, kv_cache)
    worker.run(decode, decode_x, weights, kv_cache)
```

Domains are isolated by `(compiled program, generated domain name)`. Prefill's
`comm_d0` and decode's `comm_d0` therefore remain distinct even when their
generated names match. All prepared programs still must satisfy the normal
platform, runtime, and device-ID compatibility checks.

Graph construction remains serialized by `DistributedWorker.submit()` and
Simpler. Once accepted, persistent runs follow the same bounded asynchronous
dispatch contract as ordinary runs: up to two PyPTO metadata frames may be
published, while the backend's negotiated depth determines how many device
runs can actually overlap.

## Static rank descriptor replay

Call `prepare()` on the compiled DSL program or loaded prebuilt artifact.
This call enables replay for the primary program.

```python
with compiled.prepare(
    persistent=True,
    reset_persistent_windows=False,
    static_rank_orchestration=True,
) as rt:
    rt(*args)
    rt(*args)
```

The flag defaults to `False`. Enabling it requires persistent execution and
an explicit `reset_persistent_windows=False`. Other combinations raise
`ValueError` during preparation. Set only the replay flag to `False` for
a same-runtime comparison. Generated Host files are used as built.

Opt in for a tensor-only entry whose stable bindings determine one independent
local chip submission per rank, in rank order. The Host entry may request
stable program-owned domains through the provider and retain objects in the
dispatch keepalive. It must ignore submission handles and produce descriptors
independently of tensor contents.

Before enabling replay, PyPTO validates the HOST entry's AST as pure static
rank dispatch. The whitelist permits basic tensor views and aliases in non-parameter
frame keys, generated rank-column guards, world-size ranges, stable communication domains,
and fresh `TaskArgs` builders; imported builder helpers must pass the same
bounded recursive check. HOST tensor writes (including `pl.assemble`), allocations,
parameter rebinding, copies, SUB_WORKER submissions, data-dependent control flow,
mutable global reads, unknown calls, and unavailable source use ordinary dispatch.
Immutable global bindings are checked again before replay; changed bindings also
fall back to ordinary dispatch. Generated temporary view keys belong to the
runtime's dispatch frame and are not returned to the caller.

The first call builds and submits the graph normally. Later calls with the
same bindings replay the descriptors through ordinary Simpler submission.
Replay re-enrolls retained domains in the current run and preserves the current call config.
Changed bindings or domain instances need a new capture. Scalar input
parameters, externally provided windows, SUB_WORKER callbacks, DFX and
runtimes without `TaskArgs.snapshot_for_replay()` use ordinary dispatch.

## Runtime dependency

PyPTO submits through `Worker.submit()` and drains outstanding dispatch handles
before closing the Worker. Simpler owns the cached domain handles and releases
them on close. Rebuild generated HOST artifacts to use this calling convention.

## Worker-owned external domains

A prepared worker can create a retained domain with `create_comm_domain` and pass
its named windows to independently compiled HOST entries. Each entry declares a
static, contiguous ND `pld.DistributedTensor` for each window. Each invocation
selects the owner and slot through its actual `DomainTensor` arguments.

The schema 4 sidecar marks external parameters with `is_distributed` in declaration order.
Reload uses these parameters to reconstruct the scalar suffix. Each window
occupies one scalar slot holding its buffer index. The paired hidden context at
the end occupies three uint64 slots for the eight-byte little-endian owner ID,
domain ID and generation. The runner passes these scalars through the native HOST callback’s `TaskArgs`. Ordinary tensors and typed Python scalars remain available by name for HOST slicing and control flow. At each
invocation the HOST entry resolves each distinct ref through the active
orchestrator, materializes each member's named buffer and device context, and
attaches one ordering buffer per distinct domain to a CHIP dispatch.
HOST orchestration passes distributed windows from the start of their named buffer.
Submissions sharing a domain can occupy both dispatch frames, including when both
write the same window. Simpler orders device accesses in submission order. Domain
release rejects new uses and drains its accepted dispatches before freeing the ordering
buffers. Worker close drains all accepted dispatches. Cold reload requires callers to
create the runtime resources and supply the windows again.

An interrupted wait keeps the dispatch arguments and its domain alive. If native cancellation cannot confirm completion, the worker retains them until native teardown succeeds.
