# Execution

## Export HOST orchestration to Simpler

For a newly generated entry, pass Simpler descriptors to `exported.bind`.
After `worker.init()`, bind shared CPU parameters and scratch with
`bind_host_tensors(worker, tensors)` from
`pypto.runtime.distributed_runner`. Keep the result through completion.
A custom binding must support the generated indexing expressions and expose
`.shapes` whenever the entry reads a dynamic extent.

Call `compiled.get_simpler_callable()` on a distributed program to get the
generated HOST entry, its optional `alloc_intermediates` function, and its
named CHIP and SubWorker callables. `parameter_names` lists the binding keys
in signature order, and `required_callbacks` names the SubWorkers that need
a caller-supplied implementation. `sub_workers` contains only concrete
implementations. Before registration, call
`exported.bind_sub_workers(callbacks={"inspect_result": inspect_result})`
to combine them with callbacks that accept one Simpler `MappedArgs` argument.
Missing callbacks, unknown names, and incompatible signatures are rejected
before Worker initialization. See `examples/runtime/distributed_callback.py`.

Create a Simpler Worker with `runtime=exported.runtime_name`. The
`exported.enable_sdma` field describes CHIP prefetch and HOST peer-access
requirements. Simpler manages the SDMA workspace per device. Register the CHIP
and SubWorker callables (use `kind="sub"` for SubWorkers), then initialize the Worker. Bind the caller's tensors and
registration handles with `callback = exported.bind(...)`. Register the root
with `entry = worker.register(callback, kind="orch")` and call `worker.run(entry)`.
Keep the entry registered until its runs finish. For fork-inherited shared host tensors,
call `exported.alloc_intermediates(tensors)` before initialization if the
allocator is present. It adds the scratch tensors to the supplied dictionary.
The caller owns placement, buffers, communication domains, and cleanup.
Run the complete example with
`python examples/runtime/export_host_orchestration.py` on the A3 simulator.

Newly generated HOST entries reuse internal communication domains across
runs on the same Worker. The first Run allocates the windows and dispatches
the computation. Simpler tracks each Run's references to the domain.
A Direct MPI parent resolves windows by logical Worker ID and binds the
device context on the target L2. A collective uses the full domain size
even when the parent has no device context.
Order conflicting accesses across Runs and wait for all
peers to finish reading before reusing the same bytes.
Simpler checks the name, members and layout on each run. When independent
programs share a Worker, give each program with internal domains a distinct
nonempty `domain_prefix` in `exported.bind(...)`, e.g. `"decode:"` for
`decode:comm_d0`. Omit `domain_prefix` for programs without internal domains.
The default `exported.bind(..., persistent=True)` preserves window contents.
Reset signals or use epochs before reuse. Release the handle after its Runs
finish or let the Worker close it. Pass `persistent=False` to release at Run
completion. Recompile older HOST artifacts before use.

## Export a CHIP callable to Simpler

`compiled.get_simpler_callable("chip_entry")` returns the named
`ChipCallable`, its runtime name, and the argument directions recorded in the
native signature. A single-chip `CompiledProgram` uses
`get_simpler_callable()` without an entry name.

```python
from pypto.ir import DistributedCompiledProgram
from simpler.worker import Worker, WorkerSpec

program = DistributedCompiledProgram.from_dir(artifact_dir)
exported = program.get_simpler_callable("chip_entry")
spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
with Worker(spec, platform="a2a3", runtime=exported.runtime_name) as worker:
    handle = worker.register(exported.callable)
    worker.init()
    # Submit the caller's orchestration with this registered handle.
```

The caller initializes and closes the Worker, binds any communication domains,
and submits `TaskArgs` through Simpler. Exporting a callable does not run the
generated HOST entry.

On A5 HBG, if the exported CHIP reads HOST tensors and has no compatible
Calendar key, rebuild it with `pl.system.set_outer_calendar_hash(key)` or use
`worker.register(exported.callable, disable_pgo=True)`. For a HOST bundle,
use `worker.register(exported.chip_callables[name], disable_pgo=True)`
for each affected CHIP.

> **Legacy Python API examples:** `platform=` calls on this page are retained for
> compatibility. They emit `DeprecationWarning`; new code should use
> `backend_type` and `execution_mode`. See the [target mapping](../../dev/08-entry-points.md#legacy-platform-examples).

A one-off compile-and-dispatch call is enough for a quick test. Production
code instead amortizes setup — starting chip processes, assembling kernels —
across many dispatches on a reusable `DistributedWorker`.

Every HOST-to-CHIP call or `pl.submit` must select a logical worker, even
when the program uses only one device. Use `chip(x, worker=0)` for the first
configured device or `pl.submit(chip, x, worker=r)` for logical rank `r`.
The same placement rule applies to CHIP orchestrators defined outside
`@pl.program` and called by name. The deprecated `device=` spelling still works.
Inline CHIP orchestration uses
`pl.at(level=pl.Level.CHIP, role=pl.Role.Orchestrator, worker=r)`.
Call a same-level SubWorker directly without `worker=`.

In a POD orchestrator, `worker=` indexes HOST workers. `pld.num_workers()`
returns the number of immediate children. HOST code can still use `pld.world_size()`.

On A5 HBG each CHIP orchestration [selects its own Calendar bucket](../execution/01-run.md)
with `pl.system.set_outer_calendar_hash(key)`. Pass the inputs that determine
the local schedule as ordinary CHIP arguments. This also works inside `pld.spmd`.
Each member chooses its own key while the group retains one completion handle.
The HOST still selects the worker for individual calls with `worker=`.

## DistributedWorker

Obtained via `compiled.prepare()`. Setup (worker startup, comm bootstrap, kernel assembly)
happens once; dispatch happens many times.

```python
with compiled.prepare() as rt:
    rt(host_x, host_out)
    # ... more dispatches ...
# rt.close() runs on exit — releases buffers and shuts down workers.
```

`compiled.prepare()` returns a `DistributedWorker` (also constructible
directly via `DistributedWorker(compiled)`, importable from
`pypto.runtime`, but `prepare()` is the documented entry point).

### Methods

| Method | Description |
| ------ | ----------- |
| `compiled.prepare(config=None, *, extra_compiled=(), persistent=False, window_sources=None, enable_sdma=False, disable_pgo=False, disable_pgo_for=(), callbacks=None, sub_worker_overrides=None, inherited_host_tensors=None, startup_timeout_s=None, rdma_config=None, l2_transport=None)` | Create worker, start chip processes, return `DistributedWorker`. Use as context manager. |
| `rt(x, y, z)` | Single dispatch — coerces args, calls host_orch. |
| `rt.run(compiled, x, y, z)` | Multi-program dispatch — selects the target program. |
| `rt.submit(compiled, x, y, z)` | Bounded asynchronous dispatch — returns a `DistributedRunHandle`. |
| `rt.bind_tensors(compiled, *tensors)` | Validate and bind all non-scalar HOST arguments once. Returns a `TensorBinding`. |
| `rt.submit(compiled, binding, *scalars)` | Reuse bound descriptors and supply all ordinary scalars for this dispatch. `rt.run` accepts the same arguments and waits for completion. |
| `rt.register_program(compiled, *, callbacks=None, window_sources=None, reuse_base_tensors_from=None)` | Dynamically register a compatible program after worker initialization. |
| `rt.unregister_program(compiled)` | Drain dispatches, release program-scoped persistent domains, and unregister callables. Returns `False` if not registered. |
| `rt.replace_program(old_compiled, new_compiled, *, callbacks=None, window_sources=None, unregister_old=False)` | Atomically register `new_compiled` reusing `old_compiled`'s pre-fork intermediate frames, optionally unregistering `old_compiled`. |
| `rt.fork_shm_layout_signature(compiled)` | Return canonical sorted `(name, shape, dtype)` signature of a program's pre-fork `FORK_SHM` scratch tensors. |
| `rt.is_fork_shm_layout_compatible(donor, candidate)` | Return `True` if `candidate` has no `FORK_SHM` scratch tensors or matches live `donor`'s canonical layout signature. |
| `rt.alloc_tensor(shape, dtype, *, init=None)` | Allocate an owned resident tensor. `init` copies from the host once. |
| `rt.free_tensor(tensor)` | Release an owned resident tensor. |
| `rt.copy_to(dst_dev_ptr, src_host_ptr, nbytes, *, dst_offset=0, src_offset=0, worker_id=0)` | Explicit staged H2D copy. `dst_offset` and `src_offset` address sub-ranges: copy from `src_host_ptr + src_offset` into `dst_dev_ptr + dst_offset`. `dst_offset + nbytes` must fit the device allocation. A host `torch.Tensor` source only needs to be CPU-contiguous and may be created after `prepare()`. |
| `rt.copy_from(dst_host_ptr, src_dev_ptr, nbytes, *, dst_offset=0, src_offset=0, worker_id=0)` | Explicit staged D2H copy. `dst_offset` and `src_offset` address sub-ranges: copy from `src_dev_ptr + src_offset` into `dst_host_ptr + dst_offset`. `src_offset + nbytes` must fit the device allocation. A host `torch.Tensor` destination only needs to be CPU-contiguous and may be created after `prepare()`. |
| `rt.alloc_stacked_tensor(host_w)` | Shard host_w along dim 0 — shard `i` uploaded to card `i`. Returns `StackedDeviceTensor`. |
| `rt.free_stacked_tensor(stacked)` | Release all shards of a `StackedDeviceTensor`. |
| `rt.copy_stacked_from(stacked, host_out)` | Staged D2H read-back of every shard into a CPU-contiguous `host_out`; it may be allocated after `prepare()`. |
| `rt.committed_device_memory(worker_id=0)` | Device HBM (bytes) this worker's own allocator has committed on card `worker_id` — tensors, pooled arenas, runtime buffers. Sum across ids for a multi-chip total. |
| `rt.device_memory_info(worker_id=0)` | `(free_bytes, total_bytes)` for the whole card `worker_id` runs on, as the driver sees it. Use this to size an allocation; anything else on the card moves `free_bytes` without moving the committed total. Raises on simulator backends rather than reporting zeros. |
| `rt.release_inherited_host_tensor_refs()` | Drop compatibility lifetime references retained in the parent process. |
| `rt.close()` | Release buffers, shut down chip workers. Called automatically as context manager. |

### `prepare()` Parameters Worth Knowing

On Linux, standalone A3 tensor-map and host-build-graph L3 uses Direct MPI by default when the
installed Simpler runtime supports it and the optional `mpi4py` package is
installed. Other hosts and installations without MPI support use mailbox.
`rt.alloc_tensor()` returns a `DeviceTensor` on either transport. Direct MPI
tensors carry a Buffer handle and logical `worker_id`. Use them with
`rt.copy_to(device, host)`, `rt.copy_from(host, device)`, and
`rt.free_tensor(device)`. The host endpoint for these copies is a contiguous CPU tensor.
Inherited host tensors require mailbox and return pointer-backed tensors.
Callbacks follow the same transport selection as other tasks. Both transports
serialize callbacks, including tensors captured by a closure. Declare each
result as a writable task argument so the scheduler can track its dependencies.
Use `compiled.prepare(l2_transport="mpi")` to require Direct MPI.
On the same host, a CPU SubWorker can share Host memory with the caller.
Writes to shared views may be visible even if the task fails or is cancelled.
Restore or overwrite those ranges before reusing them.
For cross-host or unshareable views, each task can stage up to 512 MiB
and write back up to 512 MiB, excluding shared views. If either total
exceeds 1 MiB, Direct MPI transfers the data in chunks.
Copied outputs are written back only after the task succeeds without
cancellation and the worker validates the results.
A3 Host windows and domains with SDMA or
RDMA workspaces require onboard `tensormap_and_ringbuffer` execution with all
members on the L3 host.
Code that previously checked `MpiDeviceTensor` can check `tensor.is_mpi`
instead. Read `tensor.data_ptr` only for a pointer-backed tensor.
Select `compiled.prepare(l2_transport="mailbox")` when an application needs
device pointers. Both transports support `exportable=True` allocations with
`rt.export_buffer(device)` and `rt.release_export(exported)`. If Direct MPI fails to start, PyPTO
reports the underlying error and suggests the same mailbox option for local
execution. For mailbox copies with a device pointer, use a contiguous CPU tensor
or a host pointer and pass the byte count explicitly.

- **`config`** sets [ring capacities](../../dev/05-runtime-ring-sizing.md)
  for every program on this worker. Pass a `RunConfig` to `compiled.prepare`.
  Later dispatches can omit the ring fields or repeat the same sizes. Prepare
  a new worker to change them. Pass diagnostics and Calendar mode at dispatch.
- **`disable_pgo=True`** disables Calendar caching and training across the worker
  on A5 `host_build_graph`, including simulation. Reading HOST control tensors
  leaves caching enabled by default. If only `decode` cannot guarantee compatible
  schedules within each bucket, use `compiled.prepare(disable_pgo_for=["decode"])`.
  Each name must match a `next_levels/<name>/` in the primary program or
  `extra_compiled`. Unknown names raise `ValueError` before worker startup.
  The selection also applies to matching functions in programs registered
  later. These choices are fixed at preparation and leave SubWorkers unaffected.
- **`persistent=True`** retains CommDomains and their contents across Runs.
  The program manages signal reuse and data validity. By default, Simpler
  releases domains at Run completion. See `docs/en/dev/06-persistent-l3.md`.
- **`extra_compiled`** — see "Several Programs on One Worker" below.
- **`startup_timeout_s`** — optionally overrides Simpler's positive finite
  startup-readiness deadline for the worker hierarchy. Leave it as
  `None` to keep Simpler's default; increase it for legitimately slow cold
  starts rather than disabling the bound.

### Bounded Asynchronous Dispatch

`DistributedWorker.submit(compiled, *args)` returns a
`DistributedRunHandle` after Simpler accepts the dispatch. When the backend
supports asynchronous execution, the caller can prepare host work for the next
request while the current request is still running. `run()` and `rt(...)`
remain blocking compatibility wrappers.

The worker owns exactly two reusable dispatch metadata frames. The first two
submissions may be in flight together; a third `submit()` waits for the oldest
handle before it constructs or publishes another dispatch. Each handle
snapshots its runtime configuration and retains its arguments and generated
task metadata until completion.

Use `handle.result(timeout)` or its alias `handle.wait(timeout)` to wait and
raise the cached dispatch error. `handle.done` reports terminal completion
without blocking.

```python
with compiled.prepare() as rt:
    first = rt.submit(compiled, input_a, weight, output_a)
    second = rt.submit(compiled, input_b, weight, output_b)
    first.result()
    second.result()
```

Within one HOST graph, Simpler infers dependencies from the tensors and their
access modes. Sharing a communication domain adds no dependency. If the
protocol requires additional local ordering, declare it with
[`pl.submit(..., deps=[...])`](../tasks/02-submit.md). The caller must also
provide any required cross-rank synchronization.

Reusing an external `DomainTensor` window or a persistent internal domain does
not make the next dispatch wait for all ranks of the previous one to succeed.
On A5, one rank may start its next run while another rank still reads the old
window. Overlap submissions only when the communication protocol allows that
reuse. PyPTO checks the first dispatch that creates a persistent domain before
reusing it.

Independent threads can submit runs using a shared Direct MPI Fabric domain.
Simpler holds the backing until all runs retire. Callers must order conflicting
reads and writes across runs.

If the next request overwrites data still in use, consumes the previous host
result, or requires the previous dispatch to succeed, wait **before** preparing
the next request. For example, migrate consecutive writes to a shared window
to this pattern:

```python
with compiled.prepare() as rt:
    first = rt.submit(compiled, *args_a)
    first.result()
    args_b = build_next_batch()
    rt.submit(compiled, *args_b).result()
```

Keep shared inputs stable throughout HOST graph construction and until all
readers finish. Read-only resident weights may be shared. Give overlapping
dispatches distinct mutable host inputs and outputs. Retain each buffer until
its dispatch finishes, including copy-back. Check each handle's result, even
if an earlier dispatch failed. Closing the worker drains accepted handles in
FIFO order. Diagnostic two-pass swimlane capture stays synchronous and returns
an already-completed handle.

When an exception leaves a worker or communication domain's `with` block,
cleanup still drains pending runs. PyPTO logs secondary errors and propagates
the original exception. On normal exit, a pending run's failure propagates to
the caller.

### Reuse tensor bindings across dispatches

When the buffers and views stay fixed, call `bind_tensors` once. Pass the
non-scalar parameters in declaration order, including outputs and external
windows. A tensor array counts as one argument. A one-element tensor is still
a tensor. On each submission pass every ordinary scalar in its own declaration
order. Omit `*scalars` when there are none.

For a HOST signature `decode(tokens, seq_len, weights, window, scale, output)`
with scalars `seq_len` and `scale`, allocate shared HOST tensors before
`prepare()` and obtain `weights` and `window` from the same worker.

```python
binding = rt.bind_tensors(compiled, tokens, weights, window, output)
for step, batch in enumerate(batches, start=1):
    tokens.copy_(batch)
    rt.submit(compiled, binding, step, 0.5).result()
```

Each submission runs HOST orchestration again. It skips tensor validation
and descriptor construction. Use a binding only with the same worker and
program registration. Keep all storage and domains live through completion.
Changes to buffer contents are visible through the binding. Create a new
binding when changing storage, shape, strides, dtype, array membership or
windows. Discard obsolete bindings. The worker does not track their validity.
Use separate bindings for overlapping requests with distinct mutable buffers.

### Resident Tensor Ownership

Resident arguments are supported only on a prepared worker. A `DeviceTensor`
must be returned by that same `DistributedWorker`'s `alloc_tensor`, and a
`StackedDeviceTensor` must be returned by its `alloc_stacked_tensor`. These
allocation APIs retain the Simpler owner `Buffer` on every device tensor or
shard so the address-free wire ABI can derive a valid Tensor descriptor.
Manually wrapping a raw pointer, or reusing a resident tensor with another
worker, is rejected.

## DeviceTensor

A worker-resident buffer that lives on the device across dispatches.
When a `DeviceTensor` is passed as an argument to a compiled program,
the runtime skips H2D/D2H copies — the device already has the data.

```python
import torch

with compiled.prepare() as rt:
    weight = rt.alloc_tensor((1024, 4096), torch.float16, init=host_weight)
    rt(x, weight, out)   # dispatch via worker — no H2D/D2H
```

## StackedDeviceTensor

Declare the HOST parameter as `pl.Array[N, pl.Tensor[shape, dtype]]` for both
worker loops and `pld.spmd`. Here `N` counts shards and `shape` describes one
shard. The prepared worker binds one Simpler descriptor per shard. For
example, with `worker_ids=[1, 0]` submit `x[0]` to worker 1 and `x[1]` to worker 0.
A plain `pl.Tensor` parameter rejects a `StackedDeviceTensor`.

Sharded across devices — obtained via `rt.alloc_stacked_tensor()`:

```python
# HOST weight parameter: pl.Array[4, pl.Tensor[[1024, 4096], pl.FP32]]
with compiled.prepare() as rt:
    host_weights = torch.randn(4, 1024, 4096).contiguous()  # post-prepare host tensor
    stacked = rt.alloc_stacked_tensor(host_weights)
    rt(x, stacked, out)
```

Explicit resident upload and copy-back through `rt.alloc_tensor(init=...)`,
`rt.alloc_stacked_tensor(...)`, `rt.copy_to(...)`, `rt.copy_from(...)`, and
`rt.copy_stacked_from(...)` stage through runtime-owned POSIX shared memory.
When a host endpoint is a `torch.Tensor`, it only needs to be CPU-contiguous;
it may be an ordinary tensor allocated after `prepare()`. It does not need
`.share_memory_()`, pre-fork allocation, or `inherited_host_tensors`.

### Skipping the staging copy

Staging costs one full host-side copy of the payload, which for a large resident weight
is worth avoiding. A range registered through `inherited_host_tensors` is named in place
instead — no staging buffer, no memcpy — because it predates the fork and every child
holds it at the same address.

**Listing a tensor is a guarantee you make.** By passing it in
`inherited_host_tensors` you assert two things:

- its backing is **visible across processes** — a `MAP_SHARED` mapping, whether torch's
  own shared memory or an external file mapping; and
- that mapping stays **valid for the worker's lifetime**.

Passing a `MAP_PRIVATE` backing is **unsupported**. Copy-on-write leaves the child reading
its pre-fork snapshot, so an upload may carry stale or incorrect data. Nothing detects
this for you.

PyPTO cannot verify the guarantee, and does not try. `torch.is_shared()` answers a
different question — whether the storage is a torch shared-memory allocation — and a
read-only `MAP_SHARED` file mapping wrapped with `mmap` + `numpy.frombuffer` +
`torch.from_numpy` is genuinely shared while reporting `False`. Reading
`/proc/self/maps` would answer correctly but only on Linux, and the simulator also runs
on macOS. So `is_shared()` is kept as a one-way signal: `True` confirms a torch-managed
shared backing, `False` is inconclusive, and for the tensors it cannot confirm PyPTO
emits one `RuntimeWarning` at `prepare()` time and proceeds. It never rejects the tensor
and never falls back to staging — falling back would silently reinstate the copy you
asked it to skip.

```python
weights = map_readonly_shared(path)          # mmap-backed MAP_SHARED, is_shared() == False
with compiled.prepare(
    inherited_host_tensors=[weights],        # "visible in every child, for my lifetime"
) as rt:
    resident = rt.alloc_stacked_tensor(weights)
```

The guarantee is about visibility, so it holds in both directions: a listed range may be
an upload source or a read-back destination. Anything not listed, or allocated after
`prepare()`, keeps staging exactly as before.

**One allocation, one Buffer.** A listed tensor names its whole *storage*, not the extent
of the view you passed. Every view of one storage therefore collapses to a single runtime
Buffer and reaches its own bytes by offset — list `w`, `w[:2]` and `w[2:]` and you still
get one. This is what keeps the number of Buffers a property of the memory rather than of
which views you happened to list; a per-view Buffer would name the same bytes twice, and
one identity may name only one backing.

### Read-only backings

One Buffer carries one access mode, fixed when it is created, so a listed allocation is
declared writable by default — that is what a read-back destination needs. Wrap an entry
in `ReadOnlyHostTensor` when the backing is shared but **not** writable, typically a
`MAP_SHARED` mapping of a read-only file descriptor:

```python
from pypto.runtime import ReadOnlyHostTensor

with compiled.prepare(
    inherited_host_tensors=[kv_cache, ReadOnlyHostTensor(weights)],
) as rt:
    ...
```

That allocation's Buffer is then declared `READ`, and a `copy_from` into it raises a
`ValueError` instead of leaving the forked child to fault on the store. Writability cannot
be inferred any more than visibility can — torch erases it, a write probe faults rather
than raising, and `/proc/self/maps` is Linux-only — so marking is a caller guarantee, just
like listing the tensor in the first place.

Listing one allocation both read-only and writable raises `ValueError`: one allocation has
one access mode, and neither narrowing nor widening it silently is recoverable.

The marker governs the named-copy descriptor only. Dispatch arguments are named by the
runtime's own path, which this does not reach, so marking a dispatch IO buffer read-only
does not stop the child from writing it.

## One-Shot vs Persistent Worker

### One-Shot

```python
import torch
from pypto.ir import DistributedConfig
from pypto.runtime import RunConfig

dc = DistributedConfig(device_ids=[0, 1, 2, 3])
cfg = RunConfig(platform="a2a3", distributed_config=dc)
compiled = orchestrator.compile(config=cfg)   # reads shapes from orchestrator's own annotations

inputs = torch.randn(4, 1, 256)
outputs = torch.zeros_like(inputs)
compiled(inputs, outputs)   # blocks until all ranks finish
```

One-shot execution accepts host `torch.Tensor` arguments only. For a
`pl.Scalar[pl.INT32]` parameter, pass a zero-dimensional CPU tensor such as
`torch.tensor(7, dtype=torch.int32)`. The HOST entry receives the scalar
value `7`. Tensor parameters are bound to Simpler descriptors.
Use a prepared worker for `DeviceTensor` and `StackedDeviceTensor`.

### Persistent Worker (Repeated Dispatch)

Reusing the same worker object across many dispatches — the default
lifecycle for any `DistributedWorker`. (Not to be confused with the
`persistent=True` CommDomain-window-retention flag above — that's an
opt-in that skips per-dispatch window alloc/release; amortizing the
fork/comm-bootstrap cost shown here happens regardless of `persistent=`.)

```python
host_x = torch.zeros((4, 1, 256), dtype=torch.float32).share_memory_()
host_out = torch.zeros_like(host_x).share_memory_()

with compiled.prepare() as rt:
    for step in steps:
        host_x.copy_(next_input(step))
        rt(host_x, host_out)
        consume(host_out)
```

> **Fatal pitfall:** host `torch.Tensor` arguments passed directly to
> `rt(...)` or `rt.run(...)` must call `.share_memory_()` before `prepare()`.
> If you forget, the runtime rejects the buffer at dispatch time — the child
> processes cannot access the parent's private memory. This rule does not
> apply to the explicit staged upload/copy-back APIs listed above.

## Several Programs on One Worker

A single `DistributedWorker` can dispatch multiple compiled programs:

```python
compiled_a = ir.compile(ProgramA, platform="a2a3", distributed_config=dc)
compiled_b = ir.compile(ProgramB, platform="a2a3", distributed_config=dc)

with compiled_a.prepare(extra_compiled=[compiled_b]) as rt:
    rt.run(compiled_a, host_x, host_out)  # dispatch ProgramA
    rt.run(compiled_b, host_x, host_out)  # dispatch ProgramB
```

The worker reuses its chip processes and comm setup — no fork penalty.
Pass additional programs at construction via `extra_compiled=`, or register
compatible programs dynamically after initialization with
`rt.register_program(compiled_b, ...)`, `rt.replace_program(compiled_a, compiled_b, ...)`,
and `rt.unregister_program(compiled_a)`:

- **Compatibility checks:** dynamically registered programs must match the
  worker's `platform`, `device_ids`, and `runtime`, fit within the worker's
  initialized `num_sub_workers` capacity, satisfy `enable_sdma` requirements
  (including HOST-domain SDMA), and provide valid `callbacks` and
  `window_sources`. Direct MPI workers can register and replace programs with
  internal domains or external windows. Recompile older HOST entries before
  registering them. HOST arguments and CHIP signatures must use the same ABI.
- **`reuse_base_tensors_from` restriction:** `DistributedWorker` forks child
  processes during `prepare()`/`__init__()`, so post-`init()` registration
  cannot create new pre-fork `FORK_SHM` host intermediate tensors.
  A program with no host intermediates can be registered directly.
  A program with host intermediates must pass
  `reuse_base_tensors_from=donor` (or use `replace_program`) where `donor` is a
  currently registered program with matching intermediate tensor keys, shapes,
  and dtypes. Call `rt.fork_shm_layout_signature(compiled)` or
  `rt.is_fork_shm_layout_compatible(donor, candidate)` to preflight compatibility;
  on mismatch, registration raises `RuntimeError` with per-key diffs while
  leaving live frames intact.
- **Single- vs multi-program dispatch:** having two or more live programs puts
  the worker in multi-program mode, where the `rt(*args)` shortcut is ambiguous
  and raises `TypeError` — dispatch explicitly via `rt.run(...)`. Unregistering
  down to a single live program restores `rt(*args)` targeting the remaining
  program. Passing an unregistered program to `rt.run(...)` raises
  `ValueError`.

## CLI Launch

Launching a distributed program is identical to launching a single-device
one — see [00-model § Launch Command](00-model.md#launch-command): plain
`python script.py`, no separate multi-process launcher.

## Environment Variables

### Compile-Time Macros

These are C preprocessor `#define` macros in `profiling_config.h`, **not environment variables**.
They default to `1` (enabled) and are set at build time via CMake flags. Setting them as shell
env vars has no effect.

| Macro | Default | Effect |
| ----- | ------- | ------ |
| `SIMPLER_HOST_STRACE` | `1` (on) | Required at build time for `benchmark()` timing markers. Without it, `benchmark()` raises `RuntimeError`. |
| `SIMPLER_DFX` | `1` (on) | Umbrella gate for device-side profiling (orchestrator/scheduler metrics, PMU counters, scope stats, swimlane trace). Sub-tier flags require this to be `1`. |

### Runtime Environment Variable

| Variable | Default | Effect |
| -------- | ------- | ------ |
| `SIMPLER_DEVICE_STRACE_ENABLE` | off | Set to `1` for device-domain `[STRACE]` markers. `benchmark()` enables them for the worker lifetime and restores the previous setting. Clock alignment also requests device timing. |

### Benchmark Env Vars

The `pypto-lib` golden benchmark harness reads `PYPTO_BENCH` /
`PYPTO_BENCH_ROUNDS` / `PYPTO_BENCH_WARMUP` / `PYPTO_BENCH_RAW` — these are
not defined or consumed anywhere in this repository. See `pypto-lib`'s own
documentation for current defaults. `pypto.runtime.benchmark()` (this
repo's own harness) is documented separately in the performance guide.

## Worked example

`examples/runtime/distributed_callback.py` binds a Python callback to a HOST-level
`SubWorker` declared with a `...` body. The callback reads the CHIP result and
returns a metric through an explicit output tensor. Both `prepare()` and a
caller-owned Simpler Worker can use the same callback.

## See Also

- [00-model](00-model.md) — Quickstart and model vocabulary
- [04-debugging](04-debugging.md) — Common failure patterns
- [Getting Started](../00-getting_started.md) — Runtime setup

### Host window file sources

Pass `window_sources={"engram_l1": shard_files}` to `compiled.prepare()` or
`DistributedWorker` for a window declared with `memory_source="host", init="engram_l1"`.
Open the files **after compilation**, in domain rank order. Initialization reads each
file from offset zero, restores its position, and copies the logical window size.
The caller owns the files. With `persistent=True`, initialization runs once per
allocation. Both Host and Device windows preserve their contents across Runs.
See [Host DDR windows](../../dev/passes/42-materialize_comm_domain_scopes.md)
for the full lifecycle and error contract.

The rank list may also contain contiguous CPU `torch.Tensor` objects, for example
`window_sources={"engram_l1": [rank0_tensor, rank1_tensor]}`, or mix files and tensors.
Tensor sources are copied as raw bytes at domain creation, with no dtype conversion.
They must contain at least the logical window size. Keep their storage and contents
stable until initialization completes. Runtime capability checks run during worker
setup rather than on each submit.

## Sharing an external table between programs

Prepare the ordinary inputs and outputs before constructing the worker. Both HOST entries declare a static `pld.DistributedTensor[[1, 65], pl.UINT8]` table argument. Rank sources follow the declared member order. Here each source supplies 65 bytes and each physical slot occupies 128 bytes.

```python
from pypto import DataType
from pypto.runtime import DistributedWorker, DomainBufferSpec

with DistributedWorker([prefill, decode]) as worker:
    with worker.create_comm_domain(
        members=[0, 1],
        buffers=[DomainBufferSpec("weights", (1, 65), DataType.UINT8)],
        memory_source="host",
        window_sources={"weights": [rank0_file, rank1_file]},
    ) as domain:
        weights = domain.tensor("weights")
        worker.submit(prefill, weights, prefill_output).result()
        worker.submit(decode, weights, decode_output).result()
```

`members` lists local worker indices in domain-rank order. Bind the resulting
windows on their creating worker. For the default `memory_source="device"`,
omit `window_sources` and populate each window with a CHIP task. Leaving the
domain's `with` block waits for accepted work and releases its allocations.
Both mailbox and Direct MPI can hold windows until a Run completes, even
when the task only uses Host tensors.

On A2/A3 with `tensormap_and_ringbuffer`, a peer read such as `pld.tile.remote_load`
from a window declared with `pld.alloc_window_buffer(..., memory_source="host")`
automatically requests SDMA for the domain, even without prefetch.

For external Host windows, pass `workspace_engines=("sdma",)` to
`create_comm_domain()` to map peer windows. Simpler initializes the device
workspace. Local reads with `pl.load` need no peer mapping. The legacy
`enable_sdma` argument no longer selects mailbox. Use `l2_transport="mailbox"`
when fork inheritance is required.

On A5, asynchronous peer GET from a Host window requires
`workspace_engines=("urma",)` and the native runtime's dense member order
starting at worker zero.

### URMA sessions for external domains

**Within one InCore invocation, each AIV must call `make_session` once per external URMA domain and use that handle for all its remote windows.** A second session on the same queue group can cause an earlier wait to fail even if the data arrived.

Suppose `worker.submit` passes `domain.tensor("act")` and `domain.tensor("scale")` from the same external device domain. The InCore code below submits both PUTs on one session. Each issuing AIV writes to its own local `status` buffer of type `pl.InOut[pl.Tensor[[1], pl.INT32]]`.

```python
s = pld.system.make_session(pld.get_comm_ctx(act))
sent_act = pld.tensor.put_async(act, peer, local_act, session=s)[1]
sent_scale = pld.tensor.put_async(scale, peer, local_scale, session=s)[1]
ok_act = pld.system.wait_event(sent_act)
ok_scale = pld.system.wait_event(sent_scale)
if ok_act and ok_scale:
    pl.write(status, [0], 1)
else:
    pl.write(status, [0], 0)
```

Run both waits before testing the results so a failed first wait cannot skip the second. Reuse the two source buffers only when `status[0]` is `1`. Treat `0` as a transfer failure. The local flag does not notify the receiver. If the peer is waiting, [signal success or failure](02-primitives.md#asynchronous-get-and-put-on-a5).

Check the actual bindings at each `worker.submit`. Use separate sessions for different domains. An external domain is always distinct from a domain allocated inside the program. If the compiler cannot tell whether two external HOST parameters share a domain, it warns and keeps your session choices. Two separate handles can still conflict at runtime if the parameters share a domain.
