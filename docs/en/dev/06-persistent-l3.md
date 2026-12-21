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

## Runtime dependency

PyPTO submits through `Worker.submit()` and drains outstanding dispatch handles
before closing the Worker. Simpler owns the cached domain handles and releases
them on close. Rebuild generated HOST artifacts to use this calling convention.

## Worker-owned external domains

A prepared worker can create a retained domain with `create_comm_domain` and pass
its named windows to independently compiled HOST entries. Each entry declares a
static, contiguous ND `pld.DistributedTensor` for each window. Each invocation
selects the owner and slot through its actual `DomainTensor` arguments.

The schema 4 and 5 sidecars mark external parameters with `is_distributed` in declaration order.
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

## Binding HOST tensor arrays

A HOST entry can accept `pl.Array[N, pl.Tensor[...]]` in any parameter
direction. Supply all `N` elements, including preallocated `Out` elements.
For a two-worker entry that reads `state[r]` and writes `out[r]` inside
`pld.spmd([1, 0])`, the first shard belongs to worker 1.

```python
workers = [1, 0]
with compiled.prepare() as rt:
    state = rt.alloc_stacked_tensor(host_state, worker_ids=workers)
    out = rt.alloc_stacked_tensor(host_out, worker_ids=workers)
    rt(state, out)
    rt.copy_stacked_from(out, host_out)
```

The two CPU tensors have shape `[2, *local_shape]`. The prepared worker
checks each shard's owner and preserves its buffer identity and view offset.
Both the prepared worker and `exported.bind(...)` accept a list or tuple of
registered Simpler tensors. An ordinary stacked CPU tensor and a bare device
pointer lack the separate element bindings an array requires.

Each submission snapshots the sequence in logical rank order. Changing the
list afterward cannot redirect an accepted task. Retain the registered
storage until the run completes and give concurrent writes independent
buffers. Simpler checks allocation identity against the selected worker at
group submission. Execution uses the local mailbox transport and requires
a runtime with `SpmdTaskArgs` for `pld.spmd`.

The worker binds CPU views, device shards and ordering tokens before entering
the HOST callback. Declare a `StackedDeviceTensor` used by `pld.spmd` as
`pl.Array[N, pl.Tensor[...]]`. The worker binds the shards as a tuple of
Simpler tensors. For `weights[r]`, the generated code passes the entire tuple
directly to `SpmdTaskArgs.add_tensor` in logical rank order.

For a CHIP scalar argument bound to `pld.rank_idx()`, HOST emits one
`SpmdTaskArgs.add_scalar` call with a constant tuple of logical ranks.
For workers `[3, 1]`, the tuple `(0, 1)` sends 0 to worker 3 and 1 to
worker 1. A shared scalar occupies one slot in each member's argument list.

For an array signature, preparation identifies all occurrences of each shared
dynamic dimension. Each dispatch compares their current extents before calling
HOST, including when the worker reuses resident descriptors. For example, if a
weight element and a dense input both use `K`, they must agree on `K` for that
dispatch. A dimension occurring only once needs no equality comparison.

For a dense `pl.Tensor`, `x[r]` passes the original descriptor to the same
method with the local shape, strides and byte distance between rows, including
padding. If the CPU tensor exceeds the CHIP rank limit by one, the worker
binds a tuple of local views over the same storage. General affine slices
use the descriptor's current geometry. Dispatch-only code imports Simpler
and never indexes a Torch tensor.

`node.graph_build` measures the callback after binding. Include the blocking
worker call when measuring the cost of both binding and execution.
