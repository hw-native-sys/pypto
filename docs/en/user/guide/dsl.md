---
hide:
  - footer
---

# Python DSL

Take two 128 × 128 arrays full of 2s and 3s. To get 5 in every output cell, describe the calculation, place the work and identify the destination.

```python
import pypto.language as pl


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out
```

`pl.add(a, b)` describes the calculation. `out[:]` targets storage supplied by the caller. `pl.at` assigns the region to a core group. PyPTO reads this Python description into a program and compiles it. Follow [entry points and syntax](../entry-points.md) to watch the output change from 0 to 5.

## What should I change first?

| New requirement | Where to start |
| --------------- | -------------- |
| Take 64 rows now and 128 next time | [Types and shapes](dsl-basics.md) explains when dimensions become known. [Control flow](dsl-basics.md#loops-and-branches) handles blocks and tails |
| Process half the input at a time | [Tensors and tiles](dsl-data.md) splits the addition into two iterations of 64 rows |
| Process several values with one vector instruction | [Registers and SIMD](dsl-parallel.md) uses a mask to select active lanes |
| Count transfers and estimate space | [Memory and transfers](dsl-memory.md) calculates bytes per tile. [Look up operators](dsl-memory.md#operator-catalog) by operand type |
| Give each thread its own index and copy just the valid tail | [SIMT threads](dsl-simt.md) derives the positions from thread coordinates |
| Split work across cores or make one task wait for another | [Tasks and parallelism](dsl-tasks.md) covers scopes, dependencies and SPMD |
| Multiply on a matrix core and add a bias on vector cores | [MPMD kernels](dsl-mpmd.md) follows the data from one core type to another |
| Give two devices the combined result | [Multi-device orchestration](dsl-distributed.md) goes from local shards to collective communication |

## How can I test the offsets?

Uniform inputs can hide an offset bug. Replace input creation and execution in the [entry example](../entry-points.md#pljit) with this code to give each row a distinct value.

```python
import torch

a = torch.arange(128, dtype=torch.float32).reshape(128, 1).repeat(1, 128)
b = torch.full_like(a, 3.0)
out = torch.full_like(a, -1.0)
compiled = add.compile(a, b, out)
compiled(a, b, out)
print(out[0, 0].item(), out[64, 0].item())  # 3.0 67.0
torch.testing.assert_close(out, a + b)
```

Row 64 should start with 67. A value of 3 suggests you read row 0 twice. If it is still -1, check the second write. Keep this test when you switch to tiles. See the [programming model](../03-programming-model.md) and [syntax reference](../../api/syntax.md) for terminology.

---

[Architecture](../../index.md) · [Next Entry points and syntax](../entry-points.md)
