# From Python to Ascend with one addition

The [first test](first-test.md) uses two 128 × 128 tensors. Every element of `a` is 2, every element of `b` is 3, and the output `c` starts at zero. **Which line makes the values in `c` change to 5?**

```python
compiled = tile_add.compile(a, b, c, config=RunConfig())
compiled(a, b, c, config=RunConfig())
```

The second line. The first prepares a program. The second runs it on this batch of data. Follow the [example source](../../../examples/basics/01_hello_world.py) through the first compilation and execution of a single-chip program.

Use the [architecture map](../index.md) to explore the Python DSL, IR, passes and code generation.

## 01 Where does the Python code read and write?

```python
@pl.jit
def tile_add(a: pl.Tensor, b: pl.Tensor, c: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        tile_a = pl.load(a, [0, 0], [128, 128])
        tile_b = pl.load(b, [0, 0], [128, 128])
        tile_c = pl.add(tile_a, tile_b)
        pl.store(tile_c, [0, 0], c)
    return c
```

Each tensor represents a whole array. The caller supplies `c` as the output buffer, marked with `pl.Out`. Each `pl.load` starts at the top left, `[0, 0]`, and brings a 128 × 128 block into on-chip memory. We call this block a tile. Here one tile happens to cover the entire input.

`pl.add` adds matching elements of the two tiles. Then `pl.store` writes the result to `c`. You can also write [`c[:] = pl.add(a, b)`](02-quickstart.md) inside the same scope and let the compiler insert the loads and store.

## 02 What does the front end learn from the arguments?

The signature only says `pl.Tensor`. The front end reads the shapes and data types of the arguments to produce a program for 128 × 128 FP32 tensors. This step is called specialization. The parser records functions, scopes and operations in an intermediate representation (IR). The entire program is an `ir.Program`.

Change every 2 in `a` to 7 and the shapes and types stay the same. You can call the same `compiled` object again and expect every output element to be 10.

## 03 How does a compute region become a kernel?

The compiler rewrites the IR in steps called passes. Start with the boundary marked by `with pl.at(...)`. The compiler extracts the loads, add and store into a separate kernel function and leaves a call at the original site. Passes for the Ascend target determine layouts, where tiles live on chip and which buffers can share storage.

To see this change, print both versions of the IR after the example creates `a`, `b` and `c`. Find the compute region in the first version, then look for the new function and its caller in the second.

```python
print(tile_add.specialize(a, b, c).as_python())
print(tile_add.lower(a, b, c).as_python())
```

Both calls are optional inspection tools. For normal use, call `compile()` directly. To see which pass made a particular change, use [IR Trace](tools/03-ir-trace.md).

## 04 Why does code generation produce two kinds of code?

Open `compiled.output_dir` and follow the two branches in the diagram.

| Question | Where to look | What happens in this example |
| -------- | ------------- | ---------------------------- |
| Who submits the task? | Orchestration code in `orchestration/` | Submit one addition task with `a`, `b` and `c` |
| What does the task do? | InCore code in `kernels/` | Load two tiles, add matching elements and store the result |

PyPTO emits the orchestration directly in C++. For the kernel, PyPTO emits a `.pto` file, the external PTOAS tool translates it to C++, and PyPTO adds a wrapper. The file `kernel_config.py` records the orchestration entry point and which kernels to register. The `CompiledProgram` returned to Python ties these artifacts together.

If this example leaves only raw `.pto` files in `kernels/` and no `kernel_config.py`, check `ptoas --version`. When the JIT cannot find PTOAS, it skips that step and still lets you inspect the code. To run the addition, [set up the toolchain](index.md) and recompile.

## 05 Who schedules tasks after compilation?

When `compile()` returns a `CompiledProgram`, all four stages in the [compiler diagram](../index.md) have finished. The values in `c` are still zero.

When you call `compiled(a, b, c, ...)`, PyPTO builds or reuses the binaries. Its [execution API](execution/01-run.md) hands the program to [Simpler](../dev/00-ecosystem.md#simpler-task-runtime), a separate runtime that schedules tasks according to their dependencies. Here there is only one addition task. With the default `RunConfig()` it runs on the A2/A3 simulator.

A task that reads `c` has to wait for the addition to finish writing it. If two subsequent tasks both read `c` and write separate outputs, they can start together. The next section follows [three kernels and five tasks](execution-models.md) through this decision.

## 06 How do you check the result?

The example checks the entire output with `torch.allclose(c, a + b, rtol=1e-5, atol=1e-5)`. A 5 in the top left corner alone could hide missing writes elsewhere.

- **Some values still zero?** Check the offsets and sizes in `pl.load` and the region covered by `pl.store`. See [checking numerical results](precision/index.md).
- **Correct but slower than expected?** Use the [task timeline](performance/00-swimlane.md) to separate waiting time from computation.

## Follow the source

| Example steps | Start here |
| ------------- | ---------- |
| 01–02 Python and parsing | [JIT specialization](../../../python/pypto/jit/decorator.py) · [Parser](../../../python/pypto/language/parser/) |
| 03 Compiler passes | [Common passes](../../../python/pypto/ir/pass_manager.py) · [Ascend passes](../../../src/backend/ascend/ascend_lowering_passes.cpp) |
| 04 Code generation | [Compiler driver](../../../python/pypto/ir/compile.py) · [Orchestration](../../../src/codegen/orchestration/orchestration_codegen.cpp) · [Kernel](../../../src/codegen/pto/pto_codegen.cpp) · [PTOAS integration](../../../python/pypto/backend/pto_backend.py) |
| 05–06 Execution and verification | [Assembly and dispatch](../../../python/pypto/runtime/device_runner.py) · [Addition test](../../../tests/st/examples/00_hello_world/test_hello_world.py) |

This example uses explicit compilation. If you already have a `@pl.program`, pass it directly to `ir.compile`. For direct calls on a PyTorch NPU stream or execution across chips, see [compile and execution entry points](../dev/08-entry-points.md).
