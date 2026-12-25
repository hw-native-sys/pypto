---
hide:
  - footer
---

# Types and shapes

Your addition works on 128 × 128 inputs. Can you pass the next batch of 64 rows to the same `compiled` object?

A bare `pl.Tensor` says that the argument is a tensor. PyPTO learns its row count, column count and element type from the sample. **Reuse the compiled program when only the values change. When a static dimension or element type changes, call `compile` with new samples to select the matching version.**

## Change the inputs and inspect the signature

Save this code in a `.py` file. You only need working imports of PyPTO and CPU PyTorch. [`specialize`](../entry-points.md#pljit) lets you inspect the program before compiler passes run. The addition never executes here.

```python
import pypto.language as pl
import torch


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


for rows, dtype in [(128, torch.float32), (64, torch.float32), (64, torch.float16)]:
    a = torch.empty((rows, 128), dtype=dtype)
    b = torch.empty_like(a)
    out = torch.empty_like(a)
    print(add.specialize(a, b, out).as_python())
```

Look for three sets of parameter annotations in the printed functions. The first uses 128 × 128 FP32 tensors. The second changes only the row count. The third also changes each element from a 32-bit float to a 16-bit float. Uninitialized `torch.empty` tensors work here because specialization only reads their metadata. Fill in real values before checking a numerical result.

### Which dimensions belong in the signature?

| What you know | How to annotate the input | How to compile |
| ------------- | ------------------------- | -------------- |
| You have samples and want to compile for them | `a: pl.Tensor` | Pass samples for `a`, `b` and `out` |
| Both dimensions are always 128 | `a: pl.Tensor[[128, 128], pl.FP32]` | Once all three tensors have complete annotations, this addition supports `add.compile()` |
| The width is 128 and the row count changes often | Define `M = pl.dynamic("M")` first, then use `a: pl.Tensor[[M, 128], pl.FP32]` | Share `M` across all three parameters. Changes to the row count alone can reuse a compiled version |

Wrap the output in `pl.Out[...]` in the last example. The height can vary between calls, but the three tensors must still agree for this addition. Their width and element type stay fixed. In the [dynamic dimension cache test](../../../../tests/ut/jit/test_decorator.py), find `test_annotation_dynamic_dim_cache_hit_different_concrete_value` and compare the number of cache entries for 256 and 512 rows.

**Changing the signature alone cannot handle an arbitrary row count.** The cache test loads one fixed-size tile. The [physical tile size is static](../../../../src/ir/transforms/init_memref.cpp). Loop over tiles and handle the valid region of a partial last tile. A function that only loads the first 128 rows of a 512-row input still needs work for the other 384 rows. See [Tiles](dsl-data.md#tiles) for a blocked implementation.

### Do you need the old output values?

- `a: pl.Tensor` is an input. The caller supplies data for the function to read.
- `out: pl.Out[pl.Tensor]` receives the result. Use `out[:] = ...` to write back to the caller. An assignment like `out = ...` rebinds the name and can leave the original buffer untouched.
- For `out + a`, or to preserve values outside a partial write, use `pl.InOut[pl.Tensor]` and initialize it first.

A scale factor can be a `pl.Scalar[pl.FP32]` with a different value at each execution. For a tile size needed at compile time, consider `pl.constexpr`. Changing that value selects a different specialization. See [types and argument directions](../language/00-types.md) and [slice assignment](../language/06-syntax.md).

## Loops and branches

Start with `a + b` and add `b` three more times. For inputs filled with 2 and 3, each element should go through 5, 8, 11 and 14. Each addition consumes the previous result, so use a sequential `pl.range` loop.

This example runs on its own after [setting up the simulator](../index.md).

```python
import pypto.language as pl
import torch


@pl.jit
def add_four(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        total = pl.add(a, b)
        for i in pl.range(3):
            total = pl.add(total, b)
        out[:] = total
    return out


a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full_like(a, 3.0)
out = torch.zeros_like(a)
compiled = add_four.compile(a, b, out)
compiled(a, b, out)
torch.testing.assert_close(out, a + 4 * b)
```

Initialize `total` before the loop and reassign it each time. Initializing it inside the loop would reset it to 5 on every iteration, giving 8 each time. To investigate, print `add_four.lower(a, b, out).as_python()` and check whether each iteration passes its result to the next.

| How do iterations interact? | Start here |
| --------------------------- | ---------- |
| Each iteration reads the previous result | `pl.range(n)` |
| Iterations read and write independent slices | `pl.parallel(n)` expresses independence. See [SPMD](dsl-tasks.md#spmd-sharding) for explicit assignment to blocks |
| A small literal trip count makes unrolling worthwhile | `pl.unroll(4)` expands the loop at the cost of larger code |
| The next load could overlap the current computation | Try `pl.pipeline(n, stage=2)` and check on-chip memory use |

**How do you choose the valid width of the last tile?** This excerpt comes from the InCore region in the [dynamic valid shape example](../../../../examples/kernels/06_dyn_valid_shape.py). The three integers in `cfg` indicate whether this is the last tile, the valid width of the last tile and the full width.

```python
is_last = pl.read(cfg, [0])
last_valid_len = pl.read(cfg, [1])
full_len = pl.read(cfg, [2])
if is_last == 1:
    vlen = last_valid_len
else:
    vlen = full_len
```

`[1, 13, 64]` selects 13 and `[0, 13, 64]` selects 64. Both branches assign a value of the same type to `vlen` so the following `pl.load` can use it in `valid_shape`. This condition applies to the whole tile. To choose values independently per element, look up [`pl.select` and related operators](../ops/01-catalog.md). See [control flow](../language/02-control-flow.md) for explicit loop results, conditional loops and branch rules.

---

[Previous Entry points and syntax](../entry-points.md) · [Architecture](../../index.md) · [Next Data and computation](dsl-data.md)
