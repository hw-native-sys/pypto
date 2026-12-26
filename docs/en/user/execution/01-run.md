# Running

> **Legacy Python API examples:** `platform=` calls on this page are retained for
> compatibility. They emit `DeprecationWarning`; new code should use
> `backend_type` and `execution_mode`. See the [target mapping](../../dev/08-entry-points.md#legacy-platform-examples).

Dispatching a `CompiledProgram`, and keeping resident data resident.

## Concept

A `CompiledProgram` is a handle to compiled artifacts plus the metadata the runtime needs
to launch them. `ChipWorker` owns the device connection and the registrations. For
program execution, obtain the handle with `compiled = kernel.compile(*args, config=cfg)`
and dispatch through `compiled(*args, config=cfg)`, or use `worker.run(compiled, *args)`
when library code needs an explicit worker or a serving runtime pre-registers kernels.

Program execution transfers host tensors according to their parameter directions.
A `DeviceTensor` skips those transfers, which makes resident weights and KV caches viable.
Direct `kernel(*args)` calls use a separate eager path: they require `pypto.torch.init()`
and real NPU tensors, borrow their storage on the current Torch stream, and use the
KERNEL contract/cache instead of the PROGRAM contract/cache used by `.compile()`.
They do not provide host-tensor or simulator program dispatch. See
[kernel mode](../../dev/runtime/kernel-mode.md) for the eager prerequisites.

## Quickstart: keep a weight on the device

<!-- doctest: setup -->
```python
import pypto.language as pl
import torch
from pypto import ir
from pypto.runtime import ChipWorker, RunConfig

ROWS, COLS = 128, 128
PLATFORM = "__PLATFORM__"


@pl.jit
def add_kernel(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        ta = pl.load(a, [0, 0], [ROWS, COLS])
        tb = pl.load(b, [0, 0], [ROWS, COLS])
        pl.store(pl.add(ta, tb), [0, 0], out)
    return out


torch.manual_seed(0)
A = torch.randn(ROWS, COLS, dtype=torch.float32)
B = torch.randn(ROWS, COLS, dtype=torch.float32)

# A DeviceTensor carries no shape/dtype for the @pl.jit specializer to read, so
# the resident-weight pattern below runs a *compiled* program rather than the
# jit entry directly.
compiled = ir.compile(add_kernel.lower(A, B, torch.zeros(ROWS, COLS)), platform=PLATFORM)
```

<!-- doctest: run -->
```python
cfg = RunConfig(platform=PLATFORM)

with ChipWorker(config=cfg) as w:
    resident = w.alloc_tensor((ROWS, COLS), torch.float32, init=B)  # stays on device
    for _ in range(3):                                              # three "batches"
        out = torch.zeros(ROWS, COLS, dtype=torch.float32)
        w.run(compiled, A, resident, out)
        torch.testing.assert_close(out, A + B, rtol=1e-4, atol=1e-4)
    w.free_tensor(resident)
```

`alloc_tensor` returns a `DeviceTensor` that compiled programs accept anywhere a
`torch.Tensor` is accepted. The runtime treats the buffer as already resident and skips
both H2D and D2H for that argument.

When several L2 arguments share a CPU buffer, create one tensor with
`torch.frombuffer` and slice it. For example, pass `base[:64]` and `base[64:]`.
This preserves the storage identity and each view's byte offset across calls.
Separately wrapping overlapping regions can make the storage ambiguous, even
when the tensor elements you use are disjoint. Keep the backing alive until
the call finishes.

## Mechanics

### The `CompiledProgram` contract

| Member | Gives you |
| ------ | --------- |
| `output_dir` | Where the artifacts are |
| `platform` / `backend_type` | What it was built for; the worker checks the first |
| `param_names` / `output_indices` / `has_return` | The call shape, for a harness binding arguments itself |
| `program` | The `Program` that was handed to `compile` — usually pre-pass, and `None` after `from_dir` |
| `chip_callable` / `runtime_name` / `runtime_config` | The runtime-side handles |
| `validate_ir` | Per-pass semantic comparison ([Precision](../precision/00-workflow.md)) |
| `from_dir` / `load` | Rebuild a handle from a saved artifact directory |

> **`compiled.program` is not the IR that produced the artifacts.** It is whatever
> `Program` you handed to `compile`, stored as-is; the transformed program codegen ran on is
> not retained, and a handle rebuilt with `from_dir` has no program at all.
>
> On the usual `ir.compile(MyProgram)` path that input is pre-pass IR. It need not be — the
> setup above compiles `add_kernel.lower(...)`, which is already lowered, so *there*
> `compiled.program` is post-pass. The property makes no promise either way; it hands back
> what it was given. For the lowered IR specifically, use `kernel.lower(*args)` or read a
> pass dump.

### Explicit dispatch

`worker.run(compiled, *args)` is a one-shot. `worker.register(compiled)` returns a handle
that skips the per-call lookup, which is what a hot loop wants:

<!-- doctest: run -->
```python
worker = ChipWorker(config=RunConfig(platform=PLATFORM))
try:
    handle = worker.register(compiled)               # eager registration
    out = torch.zeros(ROWS, COLS, dtype=torch.float32)
    for _ in range(3):                               # hot loop, no cid lookup
        handle(A, B, out)
    torch.testing.assert_close(out, A + B, rtol=1e-4, atol=1e-4)
finally:
    worker.close()                                   # cids + DeviceTensors released
```

`register` triggers the assembly and load once; the returned handle is what you call per
launch. `close()` releases the registrations and any `DeviceTensor` the caller forgot.

### `DeviceTensor`

| Rule | Detail |
| ---- | ------ |
| **Allocated by the worker** | `w.alloc_tensor(shape, dtype, init=...)` |
| **Not copied back automatically** | Read it with `w.copy_from(host_ptr, t.data_ptr, t.nbytes)` |
| **Freed explicitly** | `w.free_tensor(t)`; `close()` auto-frees as a backstop, not as the plan |
| **Bound to its worker** | It is not portable to another `ChipWorker` |

For VMM sharing on A2/A3 and A5, allocate with `exportable=True` and call
`exported = worker.export_buffer(tensor)`. Simpler prefers Fabric V2. Check
`exported.handle_type` before sharing the lease. A `"fabric"` consumer must
select a device in the same SuperPoD. The `"ipc"` fallback requires the same
host and device. PyPTO distributed workers support exports on the local
mailbox path only.

The consumer imports the lease with `simpler.buffer_export.BufferMapping` in
its current ACL context. The original worker retains ownership. Keep both the
worker and mapping alive.
Before freeing the tensor or closing the worker, drain external accesses,
unregister external resources, successfully close the mapping, and call
`worker.release_export(exported)`. Outstanding exports make free and close
refuse cleanup. A `BufferExportError` exposes its unconfirmed lease as
`error.exported`; `release_export(error.exported)` confirms and retires it.
A `BufferImportError` exposes `error.mapping` for explicit cleanup retry in the
importing context; retain the source lease until that cleanup succeeds.

A real control timeout keeps its original payload alive. Retry `release_export`
after the late reply arrives; it reconciles the original RETAIN/RELEASE instead
of replaying it. This retires resources, but does not reopen the poisoned
computation endpoint: close that worker and create a new one. An unresolved
allocation reply prevents close until it completes; incomplete allocation
rollback stays owned by the worker for a later close attempt. Failed VMM free
revokes use while preserving a cleanup-only identity: retry `free_tensor` or
close the worker; do not compute, copy, or export the retired tensor.

Only share handles with trusted consumers over a confidential channel.
Neither handle type checks the importing PID. Never log a handle. Retiring a
lease cannot revoke a leaked handle. Reuse one consumer mapping per backing
because CANN restricts repeated imports of the same handle.

### Low-precision allocation dtypes

The runtime names E5M2 tensors `FP8E5M2`. Use `torch.float8_e5m2` on the host
when the installed PyTorch provides it. Generated orchestration describes
allocations for `pl.HF8` and `pl.FP4E1M2X2` as `UINT8` byte buffers while
in-core code preserves their declared element types.

### `RunConfig` fields that affect dispatch

`RunConfig` carries both compile-side and runtime-side settings; the compile-side ones are
[the previous page](00-compile.md). What matters at dispatch:

| Field | Effect |
| ----- | ------ |
| `platform` / `device_id` | Which device, and which artifact the worker will accept |
| `enable_chip_swimlane` / `enable_dep_gen` / `enable_pmu` / `enable_dump_args` / `enable_scope_stats` | DFX capture ([Performance](../performance/00-swimlane.md)) |
| `ring_task_window` / `ring_heap` / `ring_dep_pool` | [Ring capacities](../performance/05-memory.md) fixed at worker startup |
| `calendar_pgo_mode` | A5 Host Build Graph (HBG) Calendar profile-guided optimization (PGO) on a cache miss |

For one-shot execution, pass ring sizes in `config`. For reuse, set them on
`ChipWorker(config=...)` or `compiled.prepare(config=...)`. Later calls can
omit the sizes or repeat them. A conflicting size raises `ValueError`.

The platform selects the AICPU thread count automatically. Omit
`RunConfig.aicpu_thread_num` in new code. PyPTO accepts this field for
compatibility and ignores its value. Values other than `None` or `0` trigger
a `DeprecationWarning`.

### Select the outer Calendar bucket

On A5 HBG (including A5 simulation), call `pl.system.set_outer_calendar_hash(key)`
once per execution of a top-level CHIP orchestration with caching enabled.
Simpler accepts the entire unsigned 64-bit range. A fixed schedule can explicitly
select `0`. PyPTO supplies no default. Simpler rejects a missing key, a second
declaration or a declaration inside a Graph when it binds the program.

For example, when `count` alone determines the number of tasks, use it directly.

```python
import pypto.language as pl


@pl.jit.incore
def increment(x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]]):
    tile = pl.load(x, [0, 0], [16, 32])
    return pl.store(pl.add(tile, 1.0), [0, 0], x)


@pl.jit
def repeat_increment(x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]], count: pl.Scalar[pl.INDEX]):
    pl.system.set_outer_calendar_hash(count)
    for _ in pl.range(count):
        x = increment(x)
    return x
```

Within one registration, choose distinct keys when the order, task count,
kernel, launch width, dependencies or Graph positions are incompatible.
A Graph has its own independent [`calendar_hash`](../language/01-functions.md).
PyPTO retains the cache opt-out for registrations that read HOST control tensors.

Move any previous `outer_calendar_hash=` dispatch setting from `RunConfig`,
eager calls, HOST calls or `pl.submit` into the CHIP body. Rebuild saved
orchestrations with the updated Simpler headers. The setter has no effect on
A2/A3 or TMR.

All three `calendar_pgo_mode` settings reuse cached plans. On a cache miss,
`"default"` (`0`) trains both outer and Graph plans, `"graph_only"` (`1`) trains
only Graph plans, and `"disabled"` (`2`) trains neither. Each untrained scope
caches a static plan. For example, switching from `"disabled"` to `"default"`
reuses the static plan while it remains cached. Choose a new bucket to train
a fresh plan. This setting leaves compilation and other runtimes unchanged.
For eager kernels, set the mode once in `pypto.torch.init()` or use the default.

For temporary diagnostics on A5 or A5 simulation with `runtime="host_build_graph"`,
use `ChipWorker(config=cfg, runtime="host_build_graph", disable_pgo=True)` to
disable Calendar caching and training for the entire worker. To compare the same program
with and without PGO on a default worker, call `worker.register(compiled)` and
`worker.register(compiled, disable_pgo=True)`. The two handles keep separate
registrations. `worker.run(compiled, ...)` and direct calls to `compiled(...)`
inside the worker context use the default registration. A dispatch mode cannot
re-enable PGO disabled by the worker or registration. See also
[distributed execution](../distributed/03-execution.md) for L3 workers.

**Some `RunConfig` fields belong to the harness, not to dispatch.** `rtol` / `atol`,
`golden_data_dir`, `save_kernels` and `codegen_only` are read by the system-test harness,
which compiles, generates a golden and compares. Going through `compiled(...)`,
`worker.run(...)` or a registration handle, they do nothing — in particular
**`codegen_only=True` does not stop a dispatch on this path**, so do not rely on it to
avoid a launch. (`save_kernels_dir` is the exception: `RunConfig.compile_kwargs()`
forwards it as `ir.compile`'s `output_dir`.)

## Edge Cases

| Symptom | Cause | Fix |
| ------- | ----- | --- |
| **Worker rejects the program before the first dispatch** | Artifact's `platform` differs from the worker's | Compile for the platform you dispatch on |
| **`DeviceTensor` rejected at a JIT entry** | Eager calls require real Torch NPU tensors; `.compile()` cannot infer shape/dtype from a `DeviceTensor` | Compile using host metadata samples or full annotations, then dispatch the compiled program |
| **Device memory grows across launches** | `DeviceTensor` never freed | `free_tensor`, or scope the worker with `with` |
| **`run()` gives no host/device split** | `execution_time` is total wall clock | Use `pypto.runtime.benchmark` for `device_wall_us` / `host_wall_us` |

## See Also

- [Compiling](00-compile.md) — producing the artifact this page dispatches.
- [Getting started](../00-getting_started.md) — the same ground, in the shortest form.
- [Host](../performance/06-host.md) — when the host span is the one to shrink.
- [Distributed execution](../distributed/03-execution.md) — the multi-rank worker.
