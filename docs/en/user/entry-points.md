---
hide:
  - footer
---

# Entry points and syntax

**Start with `@pl.jit` when writing your first operator.** To add two tensors, write a function that describes the calculation. Give PyPTO two input tensors and a place to write the result. It can read the shapes and data types from those tensors.

When would you use `@pl.program`? Suppose you are testing whether the compiler can extract an addition into a separate kernel. You want to control how many functions exist before optimization and which one contains the addition. With `@pl.program`, you can write that starting program explicitly.

| What you want to do | Suggested approach |
| ------------------- | ------------------ |
| Write an operator for a model and compile it once you have input tensors | [`@pl.jit`](#pljit) |
| Reuse the same computation in several places | Keep the `@pl.jit` entry and extract an [`@pl.jit.incore` function](execution-models.md) |
| Write a compiler test that specifies which functions exist and how they call each other | [`@pl.program`](#plprogram) with `@pl.function` |

Both examples add two 128 × 128 tensors element by element and write the result to `out`. Every element of `a` starts at 2 and every element of `b` at 3. After [setting up the A2/A3 simulator](index.md), save each example in its own `.py` file and run it.

## `@pl.jit`

JIT stands for just-in-time compilation. The `@pl.jit` decorator makes `add` an entry point for the PyPTO compiler. Compare `add.compile(...)` and `compiled(...)` below. Which one changes the values in `out` from 0 to 5?

<!-- doctest: run -->
```python
import pypto.language as pl
import torch


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full_like(a, 3.0)
out = torch.zeros_like(a)

compiled = add.compile(a, b, out)
print(out[0, 0].item())  # 0.0

compiled(a, b, out)
print(out[0, 0].item())  # 5.0
torch.testing.assert_close(out, a + b)

a.fill_(7.0)
compiled(a, b, out)
print(out[0, 0].item())  # 10.0
torch.testing.assert_close(out, a + b)
```

**The call to `compiled(a, b, out)` performs the addition.** The earlier call to `add.compile(a, b, out)` only needs the shapes and data types of the three tensors. PyPTO uses this information to give all three parameters the type 128 × 128 FP32 tensor. This step is called **specialization**. PyPTO then compiles that version or reuses an existing one.

The last few lines replace every 2 in `a` with a 7. The shapes and data types are unchanged, so you can call the same `compiled` object again. This time the result is 10.

Three pieces of syntax explain how the function works.

- `pl.Tensor` identifies a tensor parameter. Here we leave its dimensions and element type for PyPTO to determine at compile time.
- `pl.Out[pl.Tensor]` tells the compiler that the caller has provided space for the result. The assignment `out[:] = pl.add(a, b)` writes to that space.
- `with pl.at(level=pl.Level.CORE_GROUP):` places the indented computation on a core group. Moving the addition to the top level of the orchestration function can trigger a `Misplaced tensor op` error during compilation.

> **Can I call `add(a, b, out)` directly?** Use the two steps above for this simulator example. A direct call to `add(...)` uses [PyTorch NPU eager execution](../dev/runtime/kernel-mode.md), which requires `pypto.torch.init()` and NPU tensors.

## `@pl.program`

Here is the same addition with the shapes and data types spelled out in the signature. Notice where `ir.compile(Add128)` appears. At that point, we have yet to create `a` and `b`.

<!-- doctest: run -->
```python
import pypto.language as pl
import torch
from pypto import ir


@pl.program
class Add128:
    @pl.function
    def main(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            out[:] = pl.add(a, b)
        return out


compiled = ir.compile(Add128)

a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full_like(a, 3.0)
out = torch.zeros_like(a)
compiled(a, b, out)
print(out[0, 0].item())  # 5.0
torch.testing.assert_close(out, a + b)
```

**Why is there a `class` definition but no call to `Add128()`?** As soon as Python finishes defining the class, `@pl.program` parses it into the compiler's intermediate representation (IR). The name `Add128` now refers to an `ir.Program` object. Pass it directly to `ir.compile`.

Each `@pl.function` marks a function in the program. This example has just one, `main`. If you also defined an `add_kernel` method, `main` could call it as `self.add_kernel(a, b, out)`. See the [two-function example](language/01-functions.md#plfunction-and-plprogram). The `self` parameter belongs to the class syntax. You still pass just three tensors at execution time.

## Where do the two paths meet?

Both paths give the compiler an `ir.Program`. You can print it before optimization in either example.

| Step | `@pl.jit` | `@pl.program` |
| ---- | --------- | ------------- |
| After decoration | A function `add` that PyPTO can specialize | A parsed program `Add128` |
| Inspect IR | `print(add.specialize(a, b, out).as_python())` | `print(Add128.as_python())` |
| Compile | `add.compile(a, b, out)` | `ir.compile(Add128)` |
| Run | `compiled(a, b, out)` | `compiled(a, b, out)` |

**What changes for 64 × 128 inputs?** The first example leaves the dimensions open. Replace all three tensors and call `add.compile(a, b, out)` again. In the second example, `Add128` specifies the dimensions. Update all three parameter shapes and the return shape before recompiling.

You can still use `@pl.jit` when you know the dimensions in advance. If you specify the shape and data type of every tensor in the signature, you can compile this addition with `add.compile()`. The choice depends on whether you want PyPTO to discover the program from the functions you call or you want to specify the full program structure yourself.

Next, read [types and shapes](guide/dsl-basics.md). For other decorators, see [functions and programs](language/01-functions.md) or the [syntax reference](../api/syntax.md).

---

[Previous Python DSL](guide/dsl.md) · [Architecture](../index.md) · [Next Types and shapes](guide/dsl-basics.md)
