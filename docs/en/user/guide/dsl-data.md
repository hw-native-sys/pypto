---
hide:
  - footer
---

# Data and computation

Why does one addition use `pl.add(a, b)` directly while another needs two `pl.load` calls before `pl.add(ta, tb)`?

The arguments tell you. With whole arrays (Tensors), the compiler handles transfers. With on-chip blocks (Tiles), you have already chosen and loaded the regions you need. **Use Tiles when you need to control how many rows to read and where each read starts.** Both forms can call `pl.add` because it [dispatches on argument types](../ops/00-dispatch.md).

## Tensors

Change the inputs so row 0 of `a` contains zeros, row 1 contains ones, and so on. Keep `b` filled with 3. Now the result tells you which row the function read.

After [setting up the simulator](../index.md), start a `.py` file with this example.

```python
import pypto.language as pl
import torch


@pl.jit
def add_tensor(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


def check(kernel):
    a = torch.arange(128, dtype=torch.float32).reshape(128, 1).repeat(1, 128)
    b = torch.full_like(a, 3.0)
    out = torch.zeros_like(a)
    compiled = kernel.compile(a, b, out)
    compiled(a, b, out)
    print(out[[0, 63, 64, 127], 0].tolist())
    torch.testing.assert_close(out, a + b)


check(add_tensor)
```

`out[:]` covers the entire output. `check` verifies every one of the 16,384 elements. The first elements of rows 0, 63, 64 and 127 should be 3, 66, 67 and 130. The next implementation places a tile boundary between rows 63 and 64.

If the formula is all you need to specify, keep using [Tensor operations](../02-quickstart.md). For example, to square the sum, write `s = pl.add(a, b)` and `out[:] = pl.mul(s, s)` in the same compute region. For that formula, change the reference in `check` to `(a + b).square()` as well.

## Tiles

Append this code to the same file. It performs the same addition 64 rows at a time.

```python
@pl.jit
def add_tiles(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        for i in pl.range(2):
            row = i * 64
            ta = pl.load(a, [row, 0], [64, 128])
            tb = pl.load(b, [row, 0], [64, 128])
            pl.store(pl.add(ta, tb), [row, 0], out)
    return out


check(add_tiles)
```

Read `pl.load(a, [row, 0], [64, 128])` as a starting position followed by a block size. Offsets count elements. The first dimension selects rows and the second selects columns.

| `i` | `row` | Read from `a` and `b` | Write to `out` |
| --- | ----- | --------------------- | -------------- |
| 0 | 0 | Rows 0–63 | Rows 0–63 |
| 1 | 64 | Rows 64–127 | Rows 64–127 |

Try changing both load offsets to `[0, 0]` while leaving the store alone. Row 64 will contain 3 where you expected 67. Constant input data could hide that repeated read. Encoding the position in the data makes indexing errors easier to spot.

For a larger example, see [`chunked_add`](../../../../examples/basics/02_elementwise.py), which splits 512 rows into four tiles of 128 rows. The [elementwise tutorial](../tutorials/00-elementwise.md) walks through the conversion from Tensors to Tiles.

---

[Previous Types and shapes](dsl-basics.md) · [Architecture](../../index.md) · [Next Registers and SIMD](dsl-parallel.md)
