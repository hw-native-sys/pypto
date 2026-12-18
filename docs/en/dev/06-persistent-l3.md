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

## Dynamic post-init registration and hot-swap

On an already-initialized `DistributedWorker` (including `persistent=True`),
programs can be registered, replaced, or unregistered live without recreating
resident `DeviceTensor` buffers or external `CommDomain` windows:

- `register_program(compiled, *, callbacks=None, window_sources=None, reuse_base_tensors_from=None)`
  validates platform, device IDs, runtime, sub-worker capacity, combined chip
  and HOST-domain SDMA readiness (`_requires_sdma`), callback names/arities,
  normalized `window_sources` snapshots, and Direct MPI restrictions before
  broadcasting callables via `simpler.Worker.register()`. If any callable
  registration fails, previously registered handles are rolled back.
- **Pre-fork `FORK_SHM` reuse (`reuse_base_tensors_from`):** child processes
  cannot see host shared-memory allocations created after `init()`. Programs
  with empty `_alloc_intermediates` register directly; otherwise callers must
  supply a live `reuse_base_tensors_from` program whose probed intermediate
  tensors match in keys, shapes, and dtypes. The new program aliases the
  donor's two worker-global `_DispatchFrame` slots, which stay valid even if
  the donor program is later unregistered.
- **Monotonic `domain_prefix` isolation & cleanup:** every dynamically
  registered program using internal domains receives a fresh strictly
  monotonic `p{k}:` prefix so its retained `CommDomain`s never collide with
  earlier or external domains. `unregister_program(compiled)` drains pending
  dispatches (rejecting concurrent `close()` and abandoned native frames),
  releases retained internal domains matching `domain_prefix` via
  `self._w.live_domains` when exposed by the runtime (leaving external
  `CommDomain`s intact; older mocks/workers without `live_domains` skip this
  step and rely on `close()`), and unregisters callable handles. Partial
  cleanup failures retain unresolved handles/domains in state for retry.
- `replace_program(old_compiled, new_compiled, *, callbacks=None, window_sources=None, unregister_old=False)`
  executes registration and optional unregistration atomically under the
  worker dispatch lock and keeps `_multi_program` and `_compiled` aligned with
  the live program registry.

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
Two submissions can occupy both frames while sharing a window. On A5 a chip
can start the next run while a peer still reads the previous run's window.
For a shared external domain or a repeated persistent internal domain, PyPTO
passes the earlier native handle as `success_predecessor`. The next graph
can be prepared early, but its device work waits for success on every rank.
PyPTO waits for the first successful dispatch before treating its persistent
domains as reusable. It also waits outside the callback when the next entry
needs a fresh internal allocation, because a held callback cannot allocate
device resources.
Domain release rejects new uses and drains accepted dispatches and their
active predecessors in submission order before freeing the ordering buffers.
Waiting for a dependent handle observes the predecessor first and shares
one timeout budget across both waits. A cancellation retains the original
failure even after its predecessor's slot has been reused. Worker close drains all accepted dispatches. Cold reload requires callers to
create the runtime resources and supply the windows again.

An interrupted wait keeps the dispatch arguments and its domain alive. If native cancellation cannot confirm completion, the worker retains them until native teardown succeeds.
