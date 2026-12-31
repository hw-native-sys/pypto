# Worker Ring Sizing

A worker fixes its ring capacities at startup. PyPTO passes the three CHIP
ring fields from [`RunConfig`](../../../python/pypto/runtime/runner.py) to
Simpler as `Worker.init(runtime_env=...)`. Simpler copies the `RuntimeEnv`
and allocates storage on demand. All programs and chip workers under the
same distributed worker share these settings. The L3 worker takes a separate
HOST heap size at construction.

## Where to set capacities

| Execution path | Where to set the ring fields |
| -------------- | ---------------------------- |
| One-shot L2 or L3 | `compiled(*args, config=cfg)` creates a worker using `cfg` |
| Reusable L2 | `ChipWorker(config=cfg)` |
| Reusable L3 | `compiled.prepare(config=cfg)` or `DistributedWorker(..., config=cfg)` |
| Eager Torch kernels | Pass the ring arguments directly to `pypto.torch.init(...)` |

On a reused worker, omit the ring fields or repeat the values used at startup.
A different capacity raises `ValueError`. To change sizes, create a new worker.
The compiled artifact stays valid. For eager kernels, the worker belongs to the
process, so start a fresh process to change sizes.

Program dispatches still take [DFX settings](03-runtime-dfx.md) and Calendar
PGO mode through `CallConfig`. For eager kernels, `pypto.torch.init` supplies
these settings for every submission.

## CHIP fields and validation

| `RunConfig` field | Unit per ring | Valid nonzero values |
| ----------------- | ------------- | -------------------- |
| `ring_task_window` | In-flight task slots | Power of two in `[4, INT32_MAX]` |
| `ring_heap` | Output heap bytes | Multiple of 1024 in `[1024, UINT64_MAX]` |
| `ring_dep_pool` | Dependency-edge entries | `[4, INT32_MAX]` |

A scalar applies to all four scope depths. A list or tuple must contain four
integers for rings 0 through 3. In `RunConfig`, `None` leaves a field unset
and a zero **entry** selects the runtime default for that ring. Scalar zero
and booleans are invalid. A repeated field must match all four startup entries
after scalar expansion, including any zeros.

`RunConfig` checks these inputs at construction. Simpler's `RuntimeEnv.validate()`
also enforces the native limits, including the task window's upper bound.
`pypto.torch.init` accepts positive sizes or `None` and validates the native
capacities before claiming the process execution mode.

## Reusing an L2 worker

For a single-chip program compiled for the default simulator target, use the
same capacities for a one-shot run and a reusable worker.

```python
from pypto.runtime import ChipWorker, RunConfig

cfg = RunConfig(ring_task_window=128, ring_heap=8 * 1024 * 1024, ring_dep_pool=256)
compiled(*args, config=cfg)

with ChipWorker(config=cfg) as worker:
    worker.run(compiled, *args)
    worker.run(compiled, *args, config=RunConfig(enable_scope_stats=True))
```

A one-shot replay through `CompiledProgram.from_dir(...)` can use another
configuration without recompiling. The dependency-capture subprocess for
onboard swimlane collection uses the same capacities as the device run.

## Sizing the L3 HOST heap

`RunConfig(l3_heap_ring_size=2 << 30)` gives each HOST heap ring 2 GiB.
PyPTO passes this value to the root Simpler `Worker(heap_ring_size=...)`.
It takes one unsigned 64-bit byte count. `None` uses Simpler's default
(currently 1 GiB per ring) and `0` disables the heap. The CHIP `ring_heap`
setting has no effect on HOST allocations.

HOST `pl.create_tensor` allocations share the Run's implicit scope. Include
all executed iterations when sizing the heap. For example, five allocations
of 256 MiB require at least 1.25 GiB in that ring. Leave room for other live
allocations and any overlapping Runs.

For a program that writes to `out`, allocate `x`, `y`, and `out` in shared CPU
memory before starting the Worker. Pass all three tensors to both calls.

```python
from pypto.runtime import RunConfig

cfg = RunConfig(l3_heap_ring_size=2 << 30)
compiled(x, y, out, config=cfg)

with compiled.prepare(config=cfg) as worker:
    worker.run(compiled, x, y, out)
```

## Sharing an L3 worker

When prefill and decode share resident data such as a KV cache, choose
capacities that cover both programs. Pass them once at preparation.

```python
from pypto.runtime import RunConfig

cfg = RunConfig(ring_task_window=[256, 128, 64, 0])
with prefill.prepare(config=cfg, extra_compiled=[decode]) as worker:
    worker.run(prefill, *prefill_args)
    worker.run(decode, *decode_args)
```

Use [scope statistics](../user/performance/05-memory.md) to check the peak
usage at each depth before increasing a capacity.
