---
hide:
  - footer
---

# Task orchestration and parallelism

After adding two 128 × 128 tensors, one task adds 1 to the result and another adds 2. Can those tasks start together? Yes, once the addition finishes and each new result has its own storage.

First identify a computation you can dispatch independently. Then list the results it must wait for. Finally, consider splitting a single piece of work across cores.

## The `pl.at` scope

Start with one dispatch from the [addition example](../../../../examples/basics/01_hello_world.py). Here is the same computation using Tensor operations. The caller supplies inputs `a` and `b` and the output buffer `out`.

```python
import pypto.language as pl


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out
```

`@pl.jit` defines the entry that orchestrates tasks. `pl.at(level=pl.Level.CORE_GROUP)` marks the work for a core group. In this entry, the compiler extracts the addition into an InCore function and leaves a call to it at the original location.

To check this boundary, prepare three 128 × 128 FP32 samples and print `add.specialize(a, b, out).as_python()` and `add.lower(a, b, out).as_python()`. Look for `pl.at` in the first program and the extracted function and call in the second. To reuse the same addition in multiple places, you can define it with `@pl.jit.incore` from the start. See [scopes and placement](../language/04-scopes.md) and [outlining InCore scopes](../../dev/passes/10-outline_incore_scopes.md).

**How much work belongs in one scope?** If two steps always process the same tile in succession, try keeping them together. Splitting them introduces another submission and requires a way to pass the intermediate result. If the steps could run independently, list their reads and writes before deciding where to split.

## Task dependencies

A kernel is reusable code. Each dispatch creates a task. The [vector computation example](../../../../examples/orchestration/02_vector_dag.py) reuses three kernels for five tasks. Here are the five calls in `vector_dag`, omitting the `pl.create_tensor` calls that allocate separate storage for `c`, `d`, `e` and `g`.

```python
c = kernel_add_128(a, b, c)
d = kernel_add_scalar_128(c, 1.0, d)
e = kernel_add_scalar_128(c, 2.0, e)
g = kernel_mul_128(d, e, g)
f = kernel_add_128(g, c, f)
```

Fill `a` with 2 and `b` with 3. Pick one position and trace the dependencies of each call.

| Result | Data that must be ready | Value at this position |
| ------ | ----------------------- | ---------------------- |
| `c` | Inputs `a` and `b` | 5 |
| `d` | `c` | 6 |
| `e` | `c` | 7 |
| `g` | `d` and `e` | 42 |
| `f` | `g` and `c` | 47 |

The tasks producing `d` and `e` only read their shared input `c`, so they can overlap. If you overwrite `d` with `e` to save space, the multiply loses one of its inputs. Declare argument directions accurately so the runtime can track these relationships. Use `pl.InOut` when an operation needs the old contents.

Default automatic tracking infers dependencies from buffer reads and writes. When those accesses do not express a required order, add it explicitly. This excerpt from an orchestration body assumes separate outputs `left` and `right` and an external requirement that the second operation wait for the first.

```python
with pl.at(level=pl.Level.CORE_GROUP) as first:
    left[:] = pl.add(a, a)
with pl.at(level=pl.Level.CORE_GROUP, deps=[first]):
    right[:] = pl.add(b, b)
```

`first` is a task ID. Ordinary independent additions do not need this wait. Omit `deps=[first]` to let the scheduler overlap them. See [automatic dependencies](../tasks/00-model.md) and [explicit submission and waits](../tasks/02-submit.md).

In the [simulator environment](../index.md), run `python examples/orchestration/02_vector_dag.py`. The script checks the full output against a PyTorch reference, which gives 47 everywhere. To find out whether the two branches actually overlapped, inspect the [task timeline](../performance/00-swimlane.md).

## SPMD sharding

Increase the input to 256 × 128. Both cores perform the same addition on different rows. Single program, multiple data (SPMD) lets you write the code once and give each execution block its own index.

Save this example as a `.py` file and run it on the simulator. The lower half of the input has different values so you can detect duplicate reads.

```python
import pypto.language as pl
import torch


@pl.jit
def spmd_add(
    a: pl.Tensor[[256, 128], pl.FP32],
    b: pl.Tensor[[256, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[256, 128], pl.FP32]],
):
    for i in pl.spmd(2):
        off = i * 128
        ta = pl.load(a, [off, 0], [128, 128])
        tb = pl.load(b, [off, 0], [128, 128])
        out = pl.store(pl.add(ta, tb), [off, 0], out)
    return out


a = torch.full((256, 128), 2.0, dtype=torch.float32)
a[128:] = 7.0
b = torch.full_like(a, 3.0)
out = torch.zeros_like(a)
compiled = spmd_add.compile(a, b, out)
compiled(a, b, out)
torch.testing.assert_close(out, a + b)
```

`i` is the block index. Block 0 starts at row 0 and block 1 at row 128. Their results should be 5 and 10 respectively. Check rows 127 and 128 first. If only the load offset changes, the blocks still write to the same location and can overwrite each other. `pl.spmd(2)` specifies the number of blocks. The body computes their addresses.

The loop form extracts a kernel automatically. If you already have a separate kernel, see the [SPMD dispatch form](../language/04-scopes.md#spmd). The [JIT sharding tests](../../../../tests/ut/jit/test_spmd.py) cover more patterns.

## Mixed AIC and AIV kernels

Now compute `a @ b + bias`. The matrix core (AIC) handles matrix multiplication and vector cores (AIV) add the bias. Start with two tasks, then try handing the data over inside a single core group.

The [mixed kernel example](../../../../examples/kernels/09_mixed_kernel.py) uses 128 × 256 and 256 × 128 FP16 inputs with 128 × 128 FP32 bias and output tensors. Here is the compute region of `mixed_matmul_bias`, with `M = 128`.

```python
with pl.at(
    level=pl.Level.CORE_GROUP,
    optimizations=[pl.cross_core_slot(slot_num=1)],
    name_hint="mixed_up_down",
):
    acc = pl.matmul(a, b, out_dtype=pl.FP32)
    for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
        half = pl.aiv_shard(acc)
        row = lane * (M // 2)
        out[row : row + M // 2, :] = pl.add(half, bias[row : row + M // 2, :])
```

`pl.matmul` computes the full matrix product. `UP_DOWN` partitions it by row and `pl.aiv_shard(acc)` selects the half assigned to the current AIV. The first AIV takes rows 0–63 and the second takes rows 64–127. Select matching rows in the bias and output. One cross-core buffer slot leaves room for each AIV's bias and output buffers.

```bash
python examples/kernels/09_mixed_kernel.py --mode staged
python examples/kernels/09_mixed_kernel.py --mode mixed
```

The first command separates the two stages and the second uses a mixed kernel. Both check the result against `a.float() @ b.float() + bias`. If only the lower half is wrong, check that the second AIV uses `row` for both the bias and the output. For a column split, see `mixed_matmul_bias_lr` in the same file and the [mixed kernel tutorial](../tutorials/03-mixed-kernel.md).

---

[Previous Memory and transfers](dsl-memory.md) · [Architecture](../../index.md) · [Next Multi-device orchestration](dsl-distributed.md)
