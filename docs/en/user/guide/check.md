---
hide:
  - footer
---

# Memory layout

Adding two 128 × 128 FP32 tiles produces a third tile of the same size. Each tile holds 64 KiB. Does the kernel have to reserve 192 KiB?

First ask **when each value is still needed**. After the last read of an input, another tile may be able to use its storage if the instructions and layout allow it. To see how much space this addition actually reserves, plot the compiler's allocation decisions.

## Map the on-chip memory for one addition

Run the following code from the repository root in an environment with PyPTO and CPU PyTorch. It imports the [first addition example](../../../../examples/basics/01_hello_world.py). Keep `program`, `compiled` and the tensors for the next two sections.

```python
import subprocess
import sys

import torch
from examples.basics.hello_world import tile_add
from pypto import ir

a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full_like(a, 3.0)
c = torch.zeros_like(a)
program = tile_add.specialize(a, b, c)
compiled = ir.compile(program, dump_passes=ir.PassDumpLevel.EXPLICIT, skip_ptoas=True)
print(compiled.output_dir)
subprocess.run(
    [sys.executable, "-m", "pypto.tools.memory_map", str(compiled.output_dir), "-o", "map.html"],
    check=True,
)
```

`tile_add.specialize` produces the program before compiler passes. `ir.compile` records the intermediate representation (IR) after each transformation, with `PassDumpLevel.EXPLICIT` including layout details. Here `skip_ptoas=True` skips the external conversion so we can inspect the compiler's decisions. To run the addition, compile and execute it separately as in the [first test](../first-test.md).

Open `map.html` in a browser. Select the kernel containing the addition and find the `Vec` panel for vector memory. Check three things.

1. **Horizontal axis.** The width of a rectangle spans the allocated byte addresses. Compare the difference between the endpoints with 64 KiB to look for alignment or layout overhead.
2. **Vertical axis.** Statements run from top to bottom. A rectangle covers the interval during which the data needs storage. Its height tells you nothing about instruction timing.
3. **Overlap.** If two tiles use the same addresses at separate times, you are seeing storage reuse. If their lifetimes also overlap, check whether they are two views of the same data. Compare addresses within the same memory space.

When given a compilation directory, the [map tool](../../../../python/pypto/tools/memory_map.py) looks in `passes_dump/` for a file ending in `_after_AllocateMemoryAddr.py`. If it cannot find the file, check `dump_passes` first. When PTOAS plans memory, PyPTO skips this pass. If allocation itself failed, try [fewer rows per tile](dsl-data.md#tiles) to get a working case and consult the [memory map guide](../tools/02-memory-map.md) and [address allocation rules](../../dev/passes/41-allocate_memory_addr.md).

## Torch code generation

Does the compiler's program express the addition you intended? `torch_codegen` translates that IR into PyTorch code you can run on a CPU to check accesses and arithmetic.

Append the following to the earlier Python example. `exec` runs generated Python source. Use only the code you just generated locally from the trusted example.

```python
from pypto.debug import torch_codegen

source = torch_codegen(program, check_shapes=True)
namespace = {}
exec(source, namespace)
namespace[tile_add.__name__](a, b, c)
torch.testing.assert_close(c, a + b, rtol=0, atol=0)
```

`torch_codegen` returns a source string. `exec` defines the function in `namespace`, then the next line looks it up by its original entry name `tile_add` and calls it. `check_shapes=True` adds shape and type checks to the generated code. The final assertion verifies the values. Every output element should be 5.

That checks the original program. To find the transformation after which the result first diverges, reuse the pass dumps. Match the dictionary keys to the actual parameter names `a`, `b` and `c` in the example, and supply a fresh zeroed output buffer.

```python
compiled.validate_ir(
    {"a": a, "b": b, "c": torch.zeros_like(c)},
    {"c": a + b},
    rtol=0,
    atol=0,
)
```

[Pass validation](../../../../python/pypto/ir/compiled_program.py) clones the inputs for each dump, executes the generated code and compares the outputs. On a mismatch, inspect the [IR changes](../tools/03-ir-trace.md) between the failing pass and its predecessor. If an operation is unsupported by the generator, that step has no numerical result to compare yet. Investigate the operation separately. Even after all supported checks pass, verify actual execution on the simulator or device. See the [Torch code generation guide](../tools/01-torch-codegen.md) and [cross-core validation example](../../../../tests/st/codegen/torch/test_torch_codegen_cross_core.py).

## Tracking down numerical errors

After `assert_close` fails, first ask **which positions differ and by how much**. A missing tile and a few rounding differences call for different checks.

The following example introduces an easy-to-recognize error into the correct output. When debugging your own program, use its output for `actual` and remove the line that zeros half the tensor.

```python
expected = a + b
actual = expected.clone()
actual[64:] = 0
bad = ~torch.isclose(actual, expected, rtol=0, atol=0)
if bad.any():
    print(bad.nonzero()[0].tolist())
    print(bad.sum().item())
    print((actual - expected).abs().max().item())
```

The first mismatch should be `[64, 0]`. There are 8,192 mismatches with a maximum absolute error of 5. Since the problem starts exactly at a row boundary and the entire lower half is zero, check the iteration count, store offsets and valid extent first.

| Symptom | First check |
| ------- | ----------- |
| The output stays at its initial value or an entire tile is missing | Give every row a distinct value. Check `pl.load` and `pl.store` offsets and whether the code writes to `out[:]` |
| Only the last columns or row maxima are wrong | Check `valid_shape` and padding. Zero padding can turn the maximum of an all-negative row into 0 |
| Mixed-precision results differ slightly | Build the reference from identical inputs. Check conversions, accumulation types and reduction order before choosing tolerances |
| Repeated runs on the same inputs differ substantially | Look for tasks writing overlapping regions or readers starting before the data is ready. See [task dependencies](dsl-tasks.md#task-dependencies) |

The values 2 and 3 in this addition are exactly representable, so zero tolerance works here. Other floating-point calculations can round. For finite values, `torch.isclose` allows an absolute difference of `atol + rtol * abs(expected)`. Near a zero reference value, `atol` matters most. Preserve the failing inputs and reference outputs before narrowing down the cause. See the [numerical debugging workflow](../precision/00-workflow.md), [worked cases](../precision/01-cases.md) and [runtime data collection](../tools/04-runtime-dfx.md).

---

[Previous Compiler debugging and analysis](debug.md) · [Architecture](../../index.md)
