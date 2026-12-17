---
hide:
  - footer
---

# Memory and transfers

Return to [tile addition](dsl-data.md#tiles). Each FP32 tensor has 128 rows and 128 columns. The kernel handles 64 rows at a time. Follow the second block from input to output.

At the start of the second iteration, both input tensors reside in global memory (GM). Two `pl.load` calls bring their last 64 rows into on-chip vector memory (Vec), `pl.add` computes the result tile and `pl.store` writes it into `out` in global memory. The final `return out` passes the output back to the caller.

**How large is one tile?** Each of the 64 × 128 FP32 values takes 4 bytes, so one tile holds 32 KiB. Two inputs and one output would occupy 96 KiB if all three needed separate storage at the same time. Alignment, temporary buffers and reuse affect the actual allocation. If you run out of space, try fewer rows per tile and use the [memory map](../tools/02-memory-map.md) to check which tiles are live together.

Matrix multiplication uses a different path. Start with [blocked matrix multiplication](../tutorials/02-matmul.md) and see [which on-chip spaces `pl.move` can connect](../language/03-memory.md). Use `pl.load` to read from global memory and `pl.move` for transfers between on-chip spaces.

**What if there are 130 rows?** Two full tiles of 64 cover 128 rows. Schedule a third iteration for the last two rows, keeping reads and writes within bounds. If you reserve a full tile for the tail, distinguish its allocated size from the region described by `valid_shape`. A reduction also needs the right padding. Zeros work for a sum but change the maximum of an all-negative row. See the [valid shape and padding example](../../../../examples/kernels/06_dyn_valid_shape.py) and [row reduction tutorial](../tutorials/01-reduction-softmax.md).

Check the offsets with this plain Python loop before writing the kernel. Each line gives the starting row, valid row count and valid bytes for one input tile.

```python
rows, cols = 130, 128
tile_rows = 64
bytes_per_element = 4

for start in range(0, rows, tile_rows):
    valid_rows = min(tile_rows, rows - start)
    valid_bytes = valid_rows * cols * bytes_per_element
    print(start, valid_rows, valid_bytes)
```

The last line is `128 2 1024`. The third iteration starts at `[128, 0]` with a valid shape of `[2, 128]`. Only 1 KiB of the input is valid even if you reserved 32 KiB for the tile. Change `rows` to 128 and the third iteration should disappear.

## Operator catalog

When you know the computation but need a function name, start with the [catalog by operation](../ops/01-catalog.md). When a call fails, check the signature for the type of data you have.

| Goal | Look up | Check first |
| ---- | ------- | ----------- |
| Add two entire arrays element by element | [`pl.tensor.add`](../../api/tensor.md) | Do the shapes match or support the required broadcast? |
| Add two blocks already on chip | [`pl.tile.add`](../../api/tile.md) | Are both inputs Tiles? |
| Add 3 to each element of a tile | [`pl.add`](../../api/language.md) | The second argument of `pl.add(ta, 3.0)` selects tile-scalar addition |
| Write selected lanes of a vector | [Registers and masks](dsl-parallel.md) | Does the target support register operations in this region? |

For example, if you already have `ta` but `b` is still a Tensor, load `tb` with the same offset and size before calling `pl.add(ta, tb)`. Checking both argument types often reveals a Tensor/Tile mismatch before you need to change the function name.

---

[Previous Registers and SIMD](dsl-parallel.md) · [Architecture](../../index.md) · [Next Task orchestration and parallelism](dsl-tasks.md)
