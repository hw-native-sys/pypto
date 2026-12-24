---
hide:
  - footer
---

# SIMT threads

**You have 256 threads and 257 elements to copy. Who copies the last one?** In the [strided copy example](../../../../examples/a5/04_simt_strided_copy.py), thread 0 comes back for it. Each thread runs the same code but computes its own addresses and decides when to stop. This is single instruction, multiple threads (SIMT).

## Thread indexing

On an Ascend 950 (A5) vector core (AIV), each `pl.simt_scope` runs one thread block per AIV invocation. Use an explicit `@pl.jit.aiv` function. The three dimensions `(X, Y, Z)` must be positive integers known at compile time. Each axis and the product of all three are [limited to 2,048](../../../../src/backend/ascend/ascend_simt_spec.cpp). To split work across cores, use [SPMD sharding](dsl-tasks.md#spmd-sharding) outside the scope.

Here is the body of `strided_copy_kernel` with the diagnostic tags omitted. The source and destination views each have 8 rows and 256 columns. The caller supplies `valid`, the number of elements to copy in row order.

```python
with pl.simt_scope(dims=(X, Y, Z)):
    x = pl.simt.thread_idx(pl.simt.Axis.X)
    y = pl.simt.thread_idx(pl.simt.Axis.Y)
    z = pl.simt.thread_idx(pl.simt.Axis.Z)
    nx = pl.simt.block_dim(pl.simt.Axis.X)
    ny = pl.simt.block_dim(pl.simt.Axis.Y)
    nz = pl.simt.block_dim(pl.simt.Axis.Z)
    linear = x + nx * (y + ny * z)
    threads = nx * ny * nz
    for i in pl.range(linear, valid, threads):
        row = i // 256
        col = i % 256
        value = pl.simt.load(src, (row, col))
        pl.simt.store(dst, (row, col), value)
```

`thread_idx` gives the thread's coordinates. `block_dim` gives the lengths of the axes. With the default `(8, 4, 8)`, X varies fastest. Thread `(0, 1, 0)` has linear index 8, and `(7, 3, 7)` has index 255. Each iteration loads one scalar and stores it at the same position in the destination view.

## Strides and bounds

For `valid=257`, the loop stops before index 257. All coordinates start at zero.

| Thread | Indices copied | Positions in the view (row, column) |
| ------ | -------------- | ----------------------------------- |
| 0 | 0, 256 | (0, 0), (1, 0) |
| 1 | 1 | (0, 1) |
| 255 | 255 | (0, 255) |

**Two different quantities happen to equal 256.** The loop step is the number of threads. The divisor and remainder use the width of the view. Change the block to `(8, 4, 4)` and the step becomes 128. Thread 0 now copies indices 0, 128 and 256. The last one still starts the second row.

The parent tensors have different row strides. The source view starts at `src[1, 7]` and the destination at `dst[2, 11]` in the original tensors. View coordinate `(1, 0)` therefore copies `src[2, 7]` to `dst[3, 11]`. The views already account for those offsets. Adding them again in the kernel would shift the copy.

## Compile and verify

With the [A5 toolchain](../01-installation.md) installed, run these commands from the repository root. The first only compiles. The last two require an allocated A5 device. Replace 0 with its device index.

```bash
python examples/a5/04_simt_strided_copy.py --valid 257
python examples/a5/04_simt_strided_copy.py --valid 257 --device 0
python examples/a5/04_simt_strided_copy.py --dims 8 4 4 --valid 257 --device 0
```

The script compares the entire destination with a CPU reference and checks the source and thread tags. Both launches should copy the same values, even though different threads handle some positions. With the default inputs, `dst[3, 11]` should be 145.75 and its neighbor `dst[3, 12]` should retain -777. The destination uses `pl.InOut` to preserve untouched values.

Try `--valid 0` and `--valid 2048` on the device. The first should leave everything untouched. The second should fill the entire 8 × 256 view while preserving its surrounding border. This limit comes from the view size. See the [SIMT guide](../language/08-simt-scope.md) for synchronization and atomic updates.

---

[Previous Memory and transfers](dsl-memory.md) · [Architecture](../../index.md) · [Next Task orchestration and parallelism](dsl-tasks.md)
