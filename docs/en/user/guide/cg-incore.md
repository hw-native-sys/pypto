---
hide:
  - footer
---

# InCore computation

[Orchestration](cg-orchestration.md) selects a kernel. To see why an element becomes 5, look inside that kernel. In the [entry point example](../entry-points.md), one line adds two 128 × 128 FP32 tensors, `out[:] = pl.add(a, b)`. The chip also has to load the inputs and write the result back.

The [addition example in the repository](../../../../examples/basics/01_hello_world.py) makes those steps explicit. This excerpt shows the compute region inside the function. Its output parameter is named `c`.

```python
with pl.at(level=pl.Level.CORE_GROUP):
    tile_a = pl.load(a, [0, 0], [128, 128])
    tile_b = pl.load(b, [0, 0], [128, 128])
    tile_c = pl.add(tile_a, tile_b)
    pl.store(tile_c, [0, 0], c)
```

Both loads start at the top left. One tile covers each input. When you write the tensor expression, [tensor-to-tile conversion](../../dev/passes/13-convert_tensor_to_tile_ops.md) supplies the corresponding operations. The [PTO code generator](../../../../src/codegen/pto/pto_codegen.cpp) receives the transformed program.

## Operation mapping

Start with loads, arithmetic and stores. Follow the data between them before digging into the type declarations.

| Action | InCore IR | Operation in the PTO file |
| ------ | --------- | ------------------------- |
| Read a tile from an input tensor | `tile.load` | `pto.tload` |
| Add two tiles element by element | `tile.add` | `pto.tadd` |
| Write the result to the output tensor | `tile.store` | `pto.tstore` |

What changes if you write `pl.add(tile_a, 3.0)`? Only one operand is a tile. The other is a scalar. Look at `test_pto_codegen_tile_adds` in the [scalar addition tests](../../../../tests/ut/codegen/test_pto_codegen.py) and notice the extra `s` in `pto.tadds`.

The [operation mapping table](../../../../src/backend/ascend/pto_ops_shared.cpp) distinguishes the two additions. The [memory operation generator](../../../../src/backend/ascend/pto_ops_memory.cpp) also prepares tensor views for loads and stores, so expect more operations in the file. See the [PTO code generation reference](../../dev/codegen/00-pto_codegen.md) for details.

## PTO IR files (.pto)

A `.pto` file is a text representation of the program in the PTO dialect of MLIR. To inspect PyPTO's output, you can skip the external PTOAS tool. Keep the definitions of `add`, `a`, `b` and `out` from the [orchestration example](cg-orchestration.md) and replace the compilation and print statements with this snippet.

```python
from pypto import ir

program = add.specialize(a, b, out)
review = ir.compile(program, skip_ptoas=True)
for path in (review.output_dir / "kernels").rglob("*.pto"):
    print(path.relative_to(review.output_dir))
    for line in path.read_text().splitlines():
        if any(op in line for op in ("pto.tload ", "pto.tadd ", "pto.tstore ")):
            print(line.strip())
```

First, `specialize` returns the program before passes. Then `ir.compile` runs the passes once and generates code. Pass `skip_ptoas` to `ir.compile`. For this example, look under `kernels/aiv/` for the `.pto` file. The filtered lines should show two input loads, an addition and a store. Follow the inputs in `ins` and the destinations in `outs` to trace the result from `pto.tadd` to `pto.tstore`.

This build is for inspection. To run the addition, set up PTOAS and make a full build with `compiled = ir.compile(program)`. See the [compilation options](../execution/00-compile.md) and [`_emit_single_function_output` in the backend](../../../../python/pypto/backend/pto_backend.py).

## Kernel wrapper

Why does a full build produce two C++ files for the same addition? Here are the paths under `compiled.output_dir` for an ordinary vector kernel. Replace `<name>` with the generated name.

```text
ptoas/<name>.pto       →   ptoas/<name>.cpp   →   kernels/aiv/<name>.cpp
```

PTOAS translates the `.pto` on the left into the C++ in the middle. PyPTO adds the runtime entry point, `kernel_entry`, and writes the file on the right. The entry receives a common argument array. The computation needs pointers that it can use to read and write FP32 values.

These two lines expand the `_generate_arg_unpacking` template in the [wrapper generator](../../../../python/pypto/backend/pto_backend.py) for a first tensor named `a` with FP32 elements.

```cpp
__gm__ Tensor* a_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
__gm__ float* a = reinterpret_cast<__gm__ float*>(a_tensor->buffer.addr) + a_tensor->start_offset;
```

The first line reads the tensor descriptor. The second adds the view offset to the start of the buffer. If a full tensor works but a slice reads the wrong data, check `start_offset` here and then the coordinates in the kernel load. Adding the same offset twice moves the starting point twice.

The [kernel wrapper reference](../../dev/codegen/02-kernel_wrapper.md) covers the other arguments. These files are still source code. [Building binaries and passing the program to Simpler](cg-artifacts.md#compiledprogram) comes later.

---

[Previous Orchestration](cg-orchestration.md) · [Architecture](../../index.md) · [Next Compilation artifacts](cg-artifacts.md)
