# Compiling

> **Legacy Python API examples:** `platform=` calls on this page are retained for
> compatibility. They emit `DeprecationWarning`; new code should use
> `backend_type` and `execution_mode`. See the [target mapping](../../dev/08-entry-points.md#legacy-platform-examples).

Follow a single-chip compilation in the [addition example](../architecture.md). For a `@pl.jit` function, call `kernel.compile(*args)` to specialize the program using the sample shapes and types. If you have a program defined with `@pl.program`, call `ir.compile(program)` directly.

The compiler transforms the IR and generates orchestration and kernel code. For a regular tile kernel, PTOAS translates `.pto` to C++. The returned `CompiledProgram` records the artifact directory and the information needed to dispatch the program. When you call this object, PyPTO builds or reuses the binaries and passes the assembled program to the Simpler runtime for execution.

## Compile and inspect the artifacts

<!-- doctest: setup -->
```python
import pypto.language as pl
import torch
from pypto.runtime import RunConfig

CFG = RunConfig(platform="__PLATFORM__")
torch.manual_seed(0)
A = torch.randn(128, 128, dtype=torch.float32)
B = torch.randn(128, 128, dtype=torch.float32)
```

<!-- doctest: run -->
```python
@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


out = torch.zeros(128, 128, dtype=torch.float32)
compiled = add.compile(A, B, out, config=CFG)

print("artifacts in:", compiled.output_dir)
assert compiled.platform == CFG.platform
assert compiled.param_names == ["a", "b", "out"]
```

`compile()`'s positional arguments are **the kernel's own arguments**, not compile options.
`add.compile(skip_ptoas=True)` is bound against the kernel signature and raises
`TypeError: got an unexpected keyword argument`; compile options travel in
`config=RunConfig(...)`.

## Mechanics

### `ir.compile` parameters

The parameters below, of which four carry most decisions. The rest have defaults you rarely
move. All are keyword-only — only `program` is positional.

| Parameter | Default | What it decides |
| --------- | ------- | --------------- |
| `program` | — | The `ir.Program` to compile |
| `output_dir` | `None` | Where artifacts land; `None` means a fresh `<base>/<name>_<YYYYmmdd_HHMMSS>_<random>` per call, under `PYPTO_PROG_BUILD_DIR` or `build_output`. The timestamp is for reading; the random tail keeps concurrent compiles apart, so read `compiled.output_dir` rather than deriving it |
| `strategy` | `Default` | The pass pipeline. `Default` is the only strategy |
| `dump_passes` | `True` | IR snapshot after every pass — see below |
| `backend_type` | `Ascend910` | Target for passes and codegen (`Ascend910` / `Ascend950`) |
| `platform` | `None` | Execution platform the artifact is built for; must match the worker that dispatches it |
| `skip_ptoas` | `False` | Keep raw `.pto` for regular tile kernels and skip PTOAS |
| `allow_reg_spill` | `False` | Set to `True` to allow register spills in generated A5 RegScope VF helpers. Other targets and SIMT helpers are unaffected |
| `verification_level` | `None` | `NONE` / `BASIC` / `ROUNDTRIP`; `None` defers to `PYPTO_VERIFY_LEVEL`, else `BASIC` |
| `memory_planner` | `None` | `PYPTO` / `DSA_RP` / `PTOAS` — who plans on-chip buffers ([Memory](../performance/05-memory.md)) |
| `diagnostic_phase` | `None` | Which phase warnings and perf hints are gated at |
| `disabled_diagnostics` | `None` | Silence specific checks rather than all of them |
| `profiling` | `False` | Per-stage compile timing into `report/pipeline_profile.{txt,json}` |
| `distributed_config` | `None` | Compile a HOST-level program per rank ([Distributed](../distributed/index.md)) |
| `analyze_auto_scopes_for_deps` | `False` | Compiler-derived dependencies for AUTO scopes |
| `enable_pypto_l0c_double_buffer` | `None` | Legacy flag; automatic dbC is disabled for PYPTO/DSA_RP, retained for PTOAS independently of this flag |
| `emit_source_loc` | `None` | Carry DSL source locations into the emitted `.pto` |
| `dump_ptoas_passes` | `False` | Also dump ptoas's own pass IR |
| `runtime` | `None` | Simpler runtime ABI to target — `TENSORMAP_AND_RINGBUFFER` or `HOST_BUILD_GRAPH`. This selects the execution path for [Graph fragments](../language/01-functions.md). `None` inherits the active `PassContext`. The worker must match it |

### Pass dumps

`ir.compile` saves snapshots by default. JIT compilation with `kernel.compile` leaves them off by default. Use `config=RunConfig(dump_passes=True)` to enable them.

| Value | Effect |
| ----- | ------ |
| `False` / `PassDumpLevel.NONE` | No snapshots |
| `True` / `PassDumpLevel.CONCISE` | One snapshot per pass |
| `PassDumpLevel.EXPLICIT` | Same, with implicit tile layouts and distributed window buffers resolved |

They land in `<output_dir>/passes_dump/NN_after_<PassName>.py`, numbered in execution
order. `EXPLICIT` is what the [memory map](../tools/02-memory-map.md) reads, and what you
want when the question is "which pass changed this".

### What ends up in the output directory

| Path | Holds |
| ---- | ----- |
| `passes_dump/` | Per-pass IR snapshots, when `dump_passes` asks for them |
| `ptoas/` | Generated `.pto` per InCore function, beside the `.cpp` ptoas produced |
| `kernels/` | Kernel C++ sources, or raw `.pto` for regular tile kernels when skipping PTOAS |
| `orchestration/` | C++ code that submits tasks to Simpler |
| `kernel_config.py` | Orchestration entry and kernel registrations. Skipping PTOAS omits this file for the tile example |
| `report/perf_hints.log` | Compile-time performance hints ([Performance](../performance/index.md)) |
| `report/pipeline_profile.*` | Per-stage compile timing, when `profiling=True` |
| `dfx_outputs/` | Written at *run* time by the DFX flags, not by compilation |

### `JITFunction.compile`

`kernel.compile(*sample_args, config=cfg)` specializes and compiles for the PROGRAM
contract without dispatching. It returns a cached `CompiledProgram`; repeated explicit
`.compile()` calls with the same specialization and compile configuration return the
identical object. Run it with `compiled(*args, config=cfg)` or an explicit worker.

Direct `kernel(*args)` calls instead require `pypto.torch.init()` and real NPU tensors.
They specialize, compile and submit through the eager KERNEL contract, whose cache entry
is separate from PROGRAM compilation. Their optional `config` is `CompileOptions`, not
`RunConfig`; host tensors and simulator execution use the explicit program path above.
See [kernel mode](../../dev/runtime/kernel-mode.md) for the full eager contract.

The PROGRAM artifact exposes the whole extraction surface, which a harness driving the runtime
directly needs: `chip_callable`, `runtime_name`, `runtime_config`, `output_dir`,
`platform`, `output_indices`, `param_names`, `orchestration_names`, `has_return`.
Argument marshalling is not part of that surface — dispatch through
[`ChipWorker`](01-run.md#explicit-dispatch), which does it for you.

`lower(*args)` goes one step less far: it runs the passes and returns the `Program`,
writing no artifacts — which also means no `passes_dump/`. It is the right form for
[torch codegen](../tools/01-torch-codegen.md), which wants the IR itself; the
[memory map](../tools/02-memory-map.md) reads a dump on disk and therefore needs
`compile()`.

## Edge Cases

| Symptom | Cause | Fix |
| ------- | ----- | --- |
| **`TypeError: got an unexpected keyword argument`** | Compile option passed positionally to `compile()` | Put it in `config=RunConfig(...)` |
| **Worker rejects the artifact** | `platform` at compile time differs from the worker's | Compile with the platform you will dispatch on |
| **No `passes_dump/`** | `lower()` writes no artifacts; `dump_passes=False` | Use `compile()`, or pass `dump_passes=PassDumpLevel.EXPLICIT` |
| **Memory map has nothing to draw** | `memory_planner=PTOAS` skips `AllocateMemoryAddr`, so the dump carries no offsets | Compare end to end instead |

> **`verification_level` is a debugging lever, not a default to raise.** `BASIC` is the
> default — unless `PYPTO_VERIFY_LEVEL` says otherwise, since the parameter defers to it
> when left `None`. `ROUNDTRIP` additionally reparses each dump and is markedly slower.
> Raise it when you suspect malformed IR, and put it back.

## See Also

- [Running](01-run.md) — dispatching what this page produced.
- [Pass Manager](../../dev/passes/00-pass_manager.md) — the pipeline `strategy` selects.
- [Debugging](../tools/00-debugging.md) — reading the IR this page dumps.
- [Precision](../precision/index.md) — when compilation succeeds but the numbers are wrong.
