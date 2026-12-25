---
hide:
  - footer
---

# MPMD kernels

How can one matrix core and two vector cores share the work of `out = a @ b + bias`? The matrix core computes the product. Each vector core adds bias to half of it. **Two patterns coexist in this compute region.** The matrix and vector cores run different programs, while the two vector cores run the same program on different data.

## SPMD and MPMD

| Model | How the work is divided | Example |
| ----- | ----------------------- | ------- |
| Single program, multiple data (SPMD) | Blocks run the same program and use their IDs to choose their data | In [tiled addition](dsl-tasks.md#spmd-sharding), each block handles 128 of the 256 rows |
| Multiple program, multiple data (MPMD) | Processing units run different programs on the data assigned to them | A matrix core computes a product, then vector cores read the product and add bias |
| Single instruction, multiple threads (SIMT) | Threads inside a core use their IDs to select elements and can take different branches | In the [conditional copy](dsl-parallel.md#simt-threads), only the first 13 of 32 threads write back |

MPMD describes how programs share work. A mixed kernel on Ascend is one way to implement it. The example below uses `pl.split_aiv` to divide data between two vector cores. Here `lane` is 0 or 1 and identifies a vector core. A SIMT thread ID identifies a thread within a block.

## Core roles

Open the [mixed-kernel example](../../../../examples/kernels/09_mixed_kernel.py). The function `staged_matmul_bias` uses two `pl.at` regions, one for multiplication and one for the bias addition. The function `mixed_matmul_bias_lr` puts both operations in one region. Here is its compute region for an output with `N = 128` columns.

```python
with pl.at(
    level=pl.Level.CORE_GROUP,
    optimizations=[pl.cross_core_slot(slot_num=1)],
    name_hint="mixed_left_right",
):
    acc = pl.matmul(a, b, out_dtype=pl.FP32)
    for lane in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
        half = pl.aiv_shard(acc)
        col = lane * (N // 2)
        out[:, col : col + N // 2] = pl.add(half, bias[:, col : col + N // 2])
```

The matrix core (AIC) multiplies the 128 × 256 matrix `a` by the 256 × 128 matrix `b` to produce a 128 × 128 matrix `acc`. Each vector core (AIV) takes 64 columns, adds the corresponding bias and writes those output columns. The compiler [splits this region into an AIC function and an AIV function](../../dev/passes/26-expand_mixed_kernel.md). Both AIVs run the latter.

## Data handoff

Follow column 64, counting from zero. `LEFT_RIGHT` splits the product by column, and `pl.aiv_shard(acc)` gives each AIV its half.

| `lane` | Product columns received | Bias read and output written |
| ------ | ------------------------ | ---------------------------- |
| 0 | 0 through 63 | `bias[:, 0:64]` → `out[:, 0:64]` |
| 1 | 64 through 127 | `bias[:, 64:128]` → `out[:, 64:128]` |

Column 64 is **local column 0** in the second AIV's tile. If `acc[0, 64]` is 5 and `bias[0, 64]` is 3, then `out[0, 64]` should be 8. If only the right half is wrong, check that the second AIV applies `col = 64` to both the bias and the output. When splitting by row, change both slices to use rows too.

After [setting up the A2/A3 simulator](../index.md), run the staged, row-split and column-split versions from the repository root.

```bash
python examples/kernels/09_mixed_kernel.py --mode staged
python examples/kernels/09_mixed_kernel.py --mode mixed
python examples/kernels/09_mixed_kernel.py --mode left_right
```

Each run uses `torch.allclose` to compare the entire output with `a.float() @ b.float() + bias` and prints `OK` on success. All three versions should agree within the floating-point tolerance. To follow how a task calls these functions, see the [execution model](../execution-models.md).

---

[Previous Task orchestration and parallelism](dsl-tasks.md) · [Architecture](../../index.md) · [Next Multi-device orchestration](dsl-distributed.md)
