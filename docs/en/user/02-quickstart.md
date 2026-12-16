# Writing tensor-level kernels

> **Legacy Python API examples:** `platform=` calls on this page are retained for
> compatibility. They emit `DeprecationWarning`; new code should use
> `backend_type` and `execution_mode`. See the [target mapping](../dev/08-entry-points.md#legacy-platform-examples).

The addition in the [architecture diagram](architecture.md) loads two tiles, adds them and stores the result. Here you can write those four lines as `out[:] = pl.add(a, b)`. You name the two tensors to add and the destination. The compiler handles the transfers to and from on-chip memory.

## Read the addition function

- `@pl.jit` marks the entry point. During compilation, PyPTO parses the function body and specializes it for the tensor shapes and types.
- `with pl.at(level=pl.Level.CORE_GROUP):` marks the computation that runs on a core group. Put the addition inside this scope.
- `pl.Out` marks an output. The caller allocates `out` and the function writes the result there at execution time. Use `pl.InOut` if the function also reads the previous contents.

After [installing PyPTO](01-installation.md), run through the `print(...)` line to inspect the output directory. Execution and verification require PTOAS and the runtime. The repository tests replace `__PLATFORM__` with a target platform. To try this manually on the [A2/A3 simulator](index.md), use `CFG = RunConfig()` below.

## Element-wise addition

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
def add(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


compiled = add.compile()
print(f"Generated code in: {compiled.output_dir}")

out = torch.zeros(128, 128, dtype=torch.float32)
compiled = add.compile(A, B, out, config=CFG)
compiled(A, B, out, config=CFG)
torch.testing.assert_close(out, A + B, rtol=1e-4, atol=1e-4)
```

| Line | What it does |
| ---- | ------------ |
| `@pl.jit` | Specializes the body into an Orchestration entry point on first compile |
| `a: pl.Tensor[[128, 128], pl.FP32]` | A 128×128 FP32 array in DDR. `In` is the default direction |
| `out: pl.Out[pl.Tensor[...]]` | Marks the buffer that receives the result |
| `with pl.at(level=pl.Level.CORE_GROUP)` | Assigns the computation to a core group |
| `out[:] = pl.add(a, b)` | Add matching elements across both tensors. The compiler handles data movement |
| `return out` | Returns the written tensor |
| `add.compile()` | Runs the pipeline and returns a `CompiledProgram` |

The `ConvertTensorToTileOps` pass rewrites the tensor addition as tile loads, an add and a store. To inspect those operations, use `add.lower(A, B, out).as_python()` or [save IR snapshots](tools/03-ir-trace.md).

If compilation reports `Misplaced tensor op`, check that the addition is indented inside `with pl.at(...)`.

## Combining operations

### Chaining operators

Intermediate values are ordinary Python names. They need no annotation, and no buffer is
declared for them — the compiler allocates whatever the chain requires:

<!-- doctest: run -->
```python
@pl.jit
def add_then_square(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        s = pl.add(a, b)
        out[:] = pl.mul(s, s)
    return out


out = torch.zeros(128, 128, dtype=torch.float32)
compiled = add_then_square.compile(A, B, out, config=CFG)
compiled(A, B, out, config=CFG)
torch.testing.assert_close(out, (A + B) * (A + B), rtol=1e-4, atol=1e-4)
```

Write shapes and dtypes inline in the annotations. A module-level alias
(`T = pl.Tensor[[128, 128], pl.FP32]`) does **not** work: the parser reads the annotation
as source text and cannot resolve the alias, and you get
*"Parameter 'a' missing type annotation"*.

### Loops

`pl.range()` builds a loop in the IR, inside the on-chip scope. A value carried across
iterations is written as ordinary reassignment:

```python
@pl.jit
def accumulate(
    a: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        t = pl.add(a, a)
        for i in pl.range(3):
            t = pl.add(t, a)      # carried across iterations
        out[:] = pl.mul(t, t)
    return out
```

Rebinding `t` looks like mutation but is not: the IR is SSA, and the parser gives each
iteration's value its own name while threading it through the loop as a carried value.
Reading `t` after the loop reads the last iteration's result.

Loop forms:

```python
for i in pl.range(10):        # 0 .. 9
for i in pl.range(0, 100, 2): # 0, 2, 4, ... 98
```

### Splitting work across functions

Beyond one kernel, put the computation in a `@pl.jit.incore` sub-function and let the
entry dispatch it. An `.incore` function is already on the execution plane, so it needs no
`pl.at`:

```python
@pl.jit.incore
def add_kernel(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    out[:] = pl.add(a, b)
    return out

@pl.jit
def add_program(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    return add_kernel(a, b, out)      # discovered automatically — no registration
```

```text
add_program   (@pl.jit, Orchestration)  — control plane: dispatches
  └── add_kernel (@pl.jit.incore)       — execution plane: computes
```

The `@pl.jit` family, one decorator per IR function kind:

| Decorator | Becomes | Use for |
| --------- | ------- | ------- |
| `@pl.jit` | Orchestration | The chip-level entry point |
| `@pl.jit.incore` | InCore | A device kernel, outlined into its own file |
| `@pl.jit.inline` | Inline | A helper spliced into every call site |
| `@pl.jit.opaque` | Opaque | A separate IR function that may wrap loops and `pl.at` scopes |
| `@pl.jit.host` | `level=HOST, role=Orchestrator` | The HOST entry of a distributed (multi-card) program |

Sub-functions are discovered from the entry's body, so you just call them by name. One
deliberate exception: a plain `@pl.jit` entry does **not** discover other `@pl.jit`
entries — only `.host` reaches across the chip boundary, which keeps two unrelated
top-level kernels from silently folding into one program.

### Compiling

```python
compiled = add.compile()
print(f"Generated code in: {compiled.output_dir}")
```

`add.compile()` returns a `CompiledProgram`. Open `compiled.output_dir` to inspect the [compilation artifacts](execution/00-compile.md). Start with the task submission in `orchestration/`, then look in `kernels/` for the code that processes the data.

If the JIT cannot find PTOAS, it keeps the raw `.pto` files for inspection. Install PTOAS and recompile before running this example. The default `RunConfig()` leaves pass snapshots off. Enable `dump_passes` to save them.

How `compile()` gets its shapes:

| Signature style | Call it as |
| --------------- | ---------- |
| Fully annotated `pl.Tensor[[...], dtype]` | `kernel.compile()` — no arguments at all |
| Bare `pl.Tensor` | `kernel.compile(a, b, out)` with sample tensors |

Sample tensors are read for shape and dtype only; contents are never touched, so
`torch.empty(...)` is enough.

> **`compile()`'s arguments are the kernel's, not the compiler's.** `compile(*args, **kwargs)`
> binds the decorated function's own parameters. Passing an `ir.compile()` option there —
> `compile(skip_ptoas=True)` — is either rejected as an unexpected kernel argument or
> silently ignored. Compile-side options travel through `config=RunConfig(...)`, whose
> compile knobs are forwarded to `ir.compile()`.

To inspect a kernel without producing code, `lower()` specializes the JIT function, runs
the configured pass pipeline, and returns the post-pass `ir.Program`:

```python
import torch

x = torch.zeros((128, 128), dtype=torch.float32)
program = add.lower(x, x, x)
```

It performs no code generation and does not populate the compiled-program cache. This
makes it fast, but also means it does **not** catch codegen-stage errors such as the
misplaced-tensor-op failure above. Use `compile()` to verify code generation.

### Reading the IR

The previous call to `add.lower(x, x, x)` returned the transformed `program`. Compare it with the parsed program.

```python
print(add.specialize(x, x, x).as_python())
print(program.as_python())
```

Find the tensor addition first, then the tile loads, addition and store inserted by the compiler. To isolate the change, compare the IR snapshots before and after `ConvertTensorToTileOps`.

## Run on the simulator

In the [simulator environment](index.md), reuse the `add` function above with two constant tensors.

```python
import torch
from pypto.runtime import RunConfig

a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full((128, 128), 3.0, dtype=torch.float32)
out = torch.zeros((128, 128), dtype=torch.float32)

compiled = add.compile(a, b, out, config=RunConfig())
compiled(a, b, out, config=RunConfig())
assert torch.allclose(out, a + b, rtol=1e-5, atol=1e-5)
```

Explicit `compile()` specializes and caches a program; calling the returned
program dispatches it with `RunConfig`. This supports host tensors on device or
simulator platforms, as in `examples/basics/01_hello_world.py`. Direct
`@pl.jit` calls instead require `pypto.torch.init()` and NPU tensors; see
[Torch eager kernels](../dev/runtime/kernel-mode.md).

## Edge Cases

> Check inputs and outputs in the Python caller. To inspect how the compiler interpreted the function, print `add.lower(a, b, out).as_python()`. Stepping through the parser in a Python debugger cannot show computations running on a device.

| Symptom | Likely cause | Fix |
| ------- | ------------ | --- |
| **`Misplaced tensor op ... should be inside InCore block`** | Operators directly in the `@pl.jit` body | Wrap them in `with pl.at(level=pl.Level.CORE_GROUP):`, or move them into a `@pl.jit.incore` sub-function |
| **`Parameter 'a' missing type annotation`** | Annotation written through a module-level alias | Write `pl.Tensor[[...], dtype]` inline in the signature |
| **`Cannot reassign 'out' with a different type`** | The expression's dtype differs from the declared `Out` dtype | Match them, or bind the result to a new name |
| **`got an unexpected keyword argument 'skip_ptoas'`** | An `ir.compile()` option passed to `compile()` | Pass compile options via `config=RunConfig(...)` |
| **Output tensor comes back unchanged** | Result written to a parameter not declared `pl.Out[...]` | Add the direction |
| **`lower()` succeeds but `compile()` fails** | `lower()` does not run code generation | Expected — use `compile()` as the codegen check |
| **`AttributeError: as_python`** | Called on the jit function | Call `add.lower(a, b, out).as_python()` on the IR |

`PYPTO_PROG_BUILD_DIR` is a **runtime environment variable** —
`PYPTO_PROG_BUILD_DIR=/tmp/out python kernel.py` relocates every compile output.
Distinguish it from `SIMPLER_HOST_STRACE` and `SIMPLER_DFX`, which are **compile-time
macros** of the runtime (`-DXXX=1` at build time); setting those in the shell has no
effect.

## See Also

- [Installation](01-installation.md) — getting to the point where these examples import.
- [Programming Model](03-programming-model.md) — tensor vs. tile vs. block level, the two planes, the memory hierarchy, and the execution model.
- [Language Guide](language/index.md) — the full surface: tile-level authoring, `pl.load` / `pl.store`, memory spaces, and the `@pl.function` / `@pl.program` form `@pl.jit` specializes into.
- [Operations](ops/index.md) — the operator surface across `pl.*`, `pl.tensor.*`, and `pl.tile.*`.
- [Running on Device](00-getting_started.md) — resident device tensors, explicit dispatch, benchmarking, distributed execution.
- `examples/basics/` and `examples/kernels/` — tile-level kernels in the same `@pl.jit` idiom.
