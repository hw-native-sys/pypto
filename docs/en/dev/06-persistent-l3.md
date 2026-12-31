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

## HOST buffer reuse

Generated HOST entries use the active Simpler orchestration callback to
access CPU data. The Worker uses its own buffers directly and can reuse
imported storage across Runs while the same backing remains registered.
Each access checks the current permissions and uses the tensor's byte
offset, shape and strides. The entry keeps no mapping table or scalar
values between Runs.

Reuse the same Worker, for example through `prepare()`, to benefit from
this reuse. The `persistent` option controls communication domains and
is independent of HOST tensor access.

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

## Explicit tensor binding

For either persistence mode, `worker.bind_tensors(compiled, *tensors)` uses
the registered HOST parameter metadata to bind descriptors without reserving
a dispatch frame. It omits ordinary scalars from the caller's tensor list.
For external windows it packs an entry `TaskArgs` template with zeroes in
the ordinary scalar slots. The binding retains its inputs and the distinct
external domains. The caller manages binding lifetime and compatibility as
described in [the execution guide](../user/distributed/03-execution.md#reuse-tensor-bindings-across-dispatches).

`worker.submit(compiled, binding, *scalars)` retains the binding in the
selected frame. It adds descriptors to that frame's private HOST dictionary
alongside its scratch buffers and the current Python scalar values. With
external windows, each pass gets a fresh entry argument object. Simpler
copies the template when there are no ordinary scalars. Otherwise PyPTO
replaces the entire scalar vector, preserving window indices and the context
suffix. Each pass checks domain liveness and runs HOST orchestration,
including construction of fresh group arguments and dependencies.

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
  without HOST scratch tensors register directly. Otherwise callers must
  supply a live `reuse_base_tensors_from` program whose probed intermediate
  tensors match in keys, shapes, and dtypes. Use
  `fork_shm_layout_signature(compiled)` to inspect a program's canonical sorted
  `(name, shape, dtype)` signature (reading the recorded layout directly for a
  live registered program without re-invoking the allocator) and
  `is_fork_shm_layout_compatible(donor, candidate)` to preflight hot-swap
  compatibility. On mismatch, registration fails fast with per-key diffs
  (added, removed, or changed `(shape, dtype)`) without mutating live frames
  or `_states`. The new program aliases the donor's two worker-global
  `_DispatchFrame` slots, which stay valid even if the donor program is later
  unregistered.
- **Monotonic `domain_prefix` isolation & cleanup:** every dynamically
  registered program using internal domains receives a fresh strictly
  monotonic `p{k}:` prefix so its retained `CommDomain`s never collide with
  earlier or external domains. `unregister_program(compiled)` drains pending
  dispatches (rejecting concurrent `close()` and abandoned native frames),
  releases retained internal domains matching `domain_prefix` via
  `self._w.live_domains`, unregisters callable handles, and synchronously
  evicts both `_bound_host_views` and `_validated_shards` entries for the
  unregistered program's parameters (alongside discarding its `domain_prefix`
  from `_ready_domain_prefixes`). Partial cleanup failures retain unresolved
  handles/domains in state for retry.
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

The schema 16 and 17 sidecars mark external parameters with `is_distributed` in declaration order.
Reload uses these parameters to reconstruct the scalar suffix. Each window
occupies one scalar slot holding its buffer index. The paired hidden context at
the end occupies three uint64 slots for the eight-byte little-endian owner ID,
domain ID and generation. The runner passes these scalars through the native HOST callback’s `TaskArgs`. Ordinary tensors and typed Python scalars remain available by name for HOST slicing and control flow. At each
invocation the HOST entry resolves each distinct ref through the active
orchestrator and materializes each member's named buffer and device context.
HOST orchestration passes distributed windows from the start of their named buffer.
Two frames can reference the same window. PyPTO validates window arguments
at binding or ordinary submission and checks domain liveness at every submission.
For each persistent program, the first dispatch
that creates internal domains must succeed before another dispatch can reuse
them. Once ready, the program keeps its original domain prefix. Each dispatch
rebuilds its HOST graph and submits it directly to Simpler.

Sharing a communication domain adds no dependency between CHIP dispatches
and no cross-run barrier. Within a HOST graph, Simpler infers dependencies
from the submitted tensors and their access modes. Use `pl.submit(..., deps=[...])`
for any additional local ordering required by the communication protocol.

On A5 a chip can start its next run while a peer still reads the previous
window. The caller must ensure the protocol supports overlap or wait for the
earlier result before preparing the next request. Each handle reports its own
result. A failed dispatch may invalidate a domain, but all accepted users must
still finish before their resources can be released.

Domain release rejects new uses and drains accepted users in submission order
before releasing the native domain. Worker close drains all accepted
dispatches. Cold reload requires callers to create the runtime resources and
supply the windows again.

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

For `pl.Array[2, pl.Tensor[[32, 64], pl.FP16, pl.NZ]]`, pack each matrix in
[NZ order](passes/17-block_nz_tensor_views.md) before upload. Each descriptor can
use the logical shape `[32, 64]` or the blocked shape `[1, 4, 2, 16, 16]`.
Binding requires contiguous storage and preserves the buffer and byte offset.
It changes only the descriptor shape and strides, leaving the bytes untouched.
The two array elements remain separate, including after artifact reload.
For NZ element types without a Torch equivalent, the carrier must match
the element's storage width. For example, pass pre-encoded `pl.HF8` values
in NZ order as `torch.uint8` bytes. All shards must use the same carrier dtype.

Each submission snapshots the sequence in logical rank order. Changing the
list afterward cannot redirect an accepted task. Retain the registered
storage until the run completes and give concurrent writes independent
buffers. Simpler checks allocation identity against the selected worker at
group submission. Arrays and `pld.spmd` follow the usual L3 transport
selection. Eligible standalone A3 workers use Direct MPI by default.
Use `compiled.prepare(l2_transport="mailbox")` to select local mailbox
explicitly. For either transport, each `pld.spmd` lowers to one
`orch.submit_next_level_group` call with a `GroupTaskArgs` template.

The worker binds CPU views and device shards before entering
the HOST callback. A `StackedDeviceTensor` requires a parameter declared as
`pl.Array[N, pl.Tensor[...]]` in both ordinary HOST loops and `pld.spmd`.
`run` and `submit` reject a stack bound to a plain `pl.Tensor` before reserving
a dispatch frame. When migrating a resident weight, replace
`pl.Tensor[[N, R, C], dtype]` with `pl.Array[N, pl.Tensor[[R, C], dtype]]`
and recompile. Keep the same `weights[r]` selection.

The worker binds the array's shards as a tuple of Simpler tensors.
All shards in an array must have the same shape and dtype, including
the same size along each dynamic axis. For `weights[r]`, the generated code
passes the entire tuple directly to
`GroupTaskArgs.add_tensor` in logical rank order.

For a CHIP scalar argument bound to `pld.rank_idx()`, HOST emits one
`GroupTaskArgs.add_scalar` call with a constant tuple of logical ranks.
For workers `[3, 1]`, the tuple `(0, 1)` sends 0 to worker 3 and 1 to
worker 1. A shared scalar occupies one slot in each member's argument list.
For a per-rank scalar the helper passes an ordered list or tuple to the same
API. The helper uses `orch.get_tensor_data` for individual `pl.read` calls
on read-only HOST inputs. For a direct rank lookup in a one-dimensional
input, it opens a read-only `orch.host_view`, reads just the group prefix
and releases the view before submission.
Dynamic scalar calculations share a single loop over logical ranks. Tensor
bindings and submission stay outside that loop.

For a dense `pl.Tensor`, `x[r]` passes the original descriptor to
`GroupTaskArgs.add_tensor` with the local shape, strides and byte distance between rows, including
padding. A 6D HOST tensor stays a single descriptor. Its 5D row shape and
strides are supplied to `add_tensor` when building the group. General affine
slices use the descriptor's current geometry, with one byte per BOOL element.
Dispatch-only code imports Simpler
and never indexes a Torch tensor.

`node.graph_build` measures the callback after binding. Include the blocking
worker call when measuring the cost of both binding and execution.
