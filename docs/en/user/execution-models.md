# How three kernels become five tasks

In the [architecture diagram](architecture.md), **orchestration** decides which kernels to call and passes them tensors. **InCore** code describes what a kernel does with its inputs. Each time the orchestrator submits a kernel for execution, it creates a **task**.

## Follow one element through the program

Open [`02_vector_dag.py`](../../../examples/orchestration/02_vector_dag.py) and start with the `@pl.jit` entry `vector_dag`. Its two inputs are 128 × 128 tensors filled with 2 and 3. The entry uses `pl.create_tensor` to make room for intermediate results. Pick any one element and follow it through the five kernel calls.

| Call in `vector_dag` | Calculation | Value |
| -------------------- | ----------- | ----- |
| `c = kernel_add_128(a, b, c)` | `a + b` | 5 |
| `d = kernel_add_scalar_128(c, 1.0, d)` | `c + 1` | 6 |
| `e = kernel_add_scalar_128(c, 2.0, e)` | `c + 2` | 7 |
| `g = kernel_mul_128(d, e, g)` | `d * e` | 42 |
| `f = kernel_add_128(g, c, f)` | `g + c` | 47 |

The first and last tasks use the same addition kernel with different tensors. The two scalar additions also share a kernel. That gives five tasks from three kernel definitions.

**Which tasks can run together?** Once `c` is ready, both scalar additions can read it. They write separate outputs, so neither has to wait for the other. Multiplication needs both `d` and `e`. The final addition needs `g` and the original `c`. By default, the runtime tracks [these dependencies](tasks/00-model.md) from the buffers each task reads and writes.

## Look inside one task

Find the definition of `kernel_add_128` in the same file.

```python
@pl.jit.incore
def kernel_add_128(a: pl.Tensor, b: pl.Tensor, output: pl.Out[pl.Tensor]):
    """Adds two tensors element-wise: result = a + b"""
    a_tile = pl.load(a, [0, 0], [128, 128])
    b_tile = pl.load(b, [0, 0], [128, 128])
    result = pl.add(a_tile, b_tile)
    pl.store(result, [0, 0], output)
    return output
```

`pl.load` brings each input onto the chip as one tile. `pl.add` adds the tiles element by element. `pl.Out` marks the destination, and `pl.store` writes the result there. On the first call, `output` is `c`. On the last call, it is `f`.

In [the first addition example](../../../examples/basics/01_hello_world.py), the same steps appear inside `with pl.at(level=pl.Level.CORE_GROUP):`. The compiler extracts that region into an InCore function. Defining [a named kernel](language/01-functions.md) with `@pl.jit.incore` lets you reuse it directly.

Run `python examples/orchestration/02_vector_dag.py` from the repository root. The example compares `f` with a PyTorch calculation and prints `OK` if they match.

## How can a task divide up the work?

### Run the same code on different slices (SPMD)

In the [SPMD addition](language/04-scopes.md#spmd), `for i in pl.spmd(2)` assigns each block 128 rows. The starting row is `i * 128`, so the two blocks write rows 0–127 and 128–255. If another task must wait for the whole launch, use [`with pl.spmd(n) as tid`](tasks/02-submit.md) to capture its task ID and pass `deps=[tid]` to the later task.

### Give different cores different jobs (MPMD)

In [`mixed_matmul_bias`](../../../examples/kernels/09_mixed_kernel.py), the matrix core (AIC) computes `a @ b`. Two vector cores (AIVs) each add bias to half the rows. Follow `pl.aiv_shard(acc)` to see which half each AIV receives, then check that its bias slice and output rows match. The [mixed-kernel tutorial](tutorials/03-mixed-kernel.md) also shows how to split by column.

### Control individual elements on Ascend 950 (A5)

In the [register example](../../../examples/a5/01_register_add_mul.py), each vector instruction operates on 64 FP32 elements at once (SIMD). Each iteration inside [`pl.reg_scope()`](language/07-reg-scope.md) computes `(x + y) * y` and uses a full mask to write all 64 results to a tile. Sixteen iterations cover all 1,024 elements. The compiler extracts this region into a vector function (VF) that the kernel calls. For per-thread indices or branches, see [`pl.simt_scope`](language/08-simt-scope.md).
