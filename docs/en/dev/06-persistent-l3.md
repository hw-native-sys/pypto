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

Enable descriptor replay for a prepared program with stable tensor bindings:

```python
with compiled.prepare(persistent=True, static_rank_orchestration=True) as rt:
    rt(*args)  # Build and capture the rank descriptors.
    rt(*args)  # Reuse them with the same bindings.
```

A caller that owns a Simpler Worker uses the same generated HOST entry. Give
each independent binding set its own plan and select the appropriate plan for
each Run. The handles in this example come from the caller's Worker
registration, and `config` is its Simpler `CallConfig`.

```python
exported = compiled.get_simpler_callable()
plan_a = exported.prepare_static_rank()
plan_b = exported.prepare_static_rank()

def submit(tensors, plan, mode):
    callback = exported.bind(
        tensors=tensors,
        callables=registered_chips,
        sub_ids={},
        keepalive=[],
        world_size=worker_count,
        replay_plan=plan,
        replay_mode=mode,
    )
    simpler_worker.run(callback, config=config)

submit(tensors_a, plan_a, "capture")
submit(tensors_b, plan_b, "capture")
submit(tensors_a, plan_a, "replay")
submit(tensors_b, plan_b, "replay")
```

The default `"auto"` mode captures a missing binding and reuses a matching
one. Explicit `"replay"` requires a match before submitting any CHIP work.
A match includes the Worker, registered CHIP handles, tensor views, and live
domain instances. Each replay records the domains' use in the current Run
and uses that Run's call configuration. Direct MPI and pointer-backed
resident tensors are both recognized as bindings. When the installed
Simpler declines a snapshot, including for remote sidecars on the pinned
runtime, PyPTO reports the refusal and uses ordinary submission.

The static subset permits basic tensor views, generated rank-column guards,
stable program-owned domains, and one independent snapshot-capable CHIP
submission per rank in rank order. HOST writes such as `pl.assemble`, scalar
parameters, external or initialized windows, SubWorkers, and DFX need the
ordinary HOST path. The prepared worker reports why it cannot replay an
ineligible entry or binding. Explicit plan creation raises for an ineligible
artifact or a Simpler runtime without `TaskArgs.snapshot_for_replay()`.
Regenerate older HOST artifacts to expose replay on their entry.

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
