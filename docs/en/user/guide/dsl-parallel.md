---
hide:
  - footer
---

# Registers and SIMD

In `(a + b) * b`, you use the sum just once. Can the multiply consume it directly from registers? On the vector core (AIV) of Ascend 950 (A5), `pl.reg_scope()` lets you spell out how the two vector instructions work together.

Choose the level of control that fits your problem.

| What do you need to control? | Where to start |
| ---------------------------- | -------------- |
| Which block of data to read or write | [Tiles](dsl-data.md#tiles), a good starting point for regular elementwise work |
| How many values an instruction processes and which positions it writes | Register operations (Reg) for single instruction, multiple data (SIMD) |
| Which index each thread accesses and which branch it takes | [SIMT threads](#simt-threads), each running the same program with its own addresses |

Both examples target A5 and require the matching [PyPTO and PTOAS toolchain](../01-installation.md). If you are learning on the A2/A3 simulator, you can still trace the indices by hand. Run the commands from the repository root.

## Add and multiply 64 values at once

The [register add and multiply example](../../../../examples/a5/01_register_add_mul.py) loads three 1 × 1,024 FP32 tensors into on-chip Vec memory and flattens them into one-dimensional tiles `a`, `b` and `c`. Here is the register region from `register_add_mul`. Each position in the vector is called a lane.

```python
with pl.reg_scope():
    for chunk in pl.hardware_loop(16):
        x = pl.reg.load(a, offset=chunk * 64, lanes=64)
        y = pl.reg.load(b, offset=chunk * 64, lanes=64)
        summed = pl.reg.add(x, y)
        product = pl.reg.mul(summed, y)
        mask = pl.reg.full_mask(lanes=64)
        _stored = pl.reg.store(c, offset=chunk * 64, value=product, mask=mask)
```

On the second iteration, `chunk = 1`. Both loads cover indices 64 through 127. The vectors `summed` and `product` live in registers. A lane with inputs 2 and 3 first gets 5, then 15. Iteration 16 starts at index 960 and writes through 1,023, covering the last part of the tile.

**Where does `pl.reg.store` write?** It updates the on-chip tile `c`. Outside the register region, the function reshapes `c` to two dimensions and calls `pl.store` to write back to global memory. To preserve some lanes, initialize `c` with their old values and use a mask to select the lanes to update. A `full_mask` works here because each iteration has 64 valid elements. For a partial final vector, check load bounds too. A store mask cannot protect an earlier read.

```bash
python examples/a5/01_register_add_mul.py --save-kernels-dir build/reg-add-mul
```

The script only generates code. An `OK` message confirms that step alone. Inspect the output directory for the kernel and the vector function (VF) it calls, then locate the loop. `pl.hardware_loop(16)` requires a hardware loop and belongs inside `pl.reg_scope()`. Only certain targets and loop forms qualify. Start with `pl.range` for ordinary loops. See [register programming and masks](../language/07-reg-scope.md) and [VF code generation requirements](../../dev/codegen/03-vpto-vf-integration.md).

## SIMT threads

Suppose you need to copy the first 13 elements of a 32-element row and preserve the other 19. Each thread can decide whether its position needs copying. This is one use for single instruction, multiple threads (SIMT).

Here is the kernel from the [SIMT guide](../language/08-simt-scope.md). It requires an explicit `@pl.jit.aiv` function. The guide includes the calling `@pl.jit` entry and the driver. The caller keeps `valid` between 0 and 32, inclusive.

```python
import pypto.language as pl


@pl.jit.aiv
def copy_aiv(
    src: pl.Tensor[[1, 32], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    valid: pl.Scalar[pl.INT32],
):
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        if tid < valid:
            value = pl.simt.load(src, (0, tid))
            pl.simt.store(dst, (0, tid), value)
    return dst
```

`dims=(32, 1, 1)` defines one block of 32 threads in an AIV invocation. Their X coordinates run from 0 to 31. If `src` contains 0 through 31, `dst` starts at -1 everywhere and `valid=13`, check that index 12 receives 12 and index 13 still contains -1. Try `valid=0` and `valid=32` to cover no writes and a full copy. Use `pl.InOut` because the destination can retain old values.

**You can have fewer threads than elements.** The [strided copy example](../../../../examples/a5/04_simt_strided_copy.py) uses 8 × 4 × 8 threads to process 257 valid elements. After flattening its coordinates, each thread advances by 256. Thread 0 handles indices 0 and 256, with the latter at the start of the next row.

```bash
python examples/a5/04_simt_strided_copy.py --valid 257
python examples/a5/04_simt_strided_copy.py --valid 257 --device 0
```

The first command only compiles. The second requires access to A5 device 0 and checks copied values, thread tags and regions that should remain untouched. Adjust `--device` to match your assigned device.

If several threads update one counter, a plain read, increment and write can lose updates. See the [atomic histogram example](../../../../examples/a5/05_simt_atomic_histogram.py). To distribute a workload across cores, arrange [SPMD sharding](dsl-tasks.md#spmd-sharding) outside the kernel before dividing up work among its threads. `pl.simt_scope` cannot nest inside `pl.reg_scope`. See the [scope parser](../../../../python/pypto/language/parser/scope_parser.py) for the checks.

---

[Previous Data and computation](dsl-data.md) · [Architecture](../../index.md) · [Next Memory and transfers](dsl-memory.md)
