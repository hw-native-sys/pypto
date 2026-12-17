---
hide:
  - footer
---

# Types and semantics

Read `out[:] = pl.add(a, b)` as two questions. What shape and element type will the right side produce? Which existing storage will the left side modify? **Type inference answers the first question. Read and write information answers the second.** A result shape alone cannot distinguish an overwrite from an accumulation.

## Type system

Inspect the first argument of the [handwritten `Add128`](../entry-points.md#plprogram) before compilation.

```python
from pypto import DataType, ir

main = Add128.get_function("main")
t = main.params[0].type
assert isinstance(t, ir.TensorType)
assert t.dtype == DataType.FP32
assert all(isinstance(d, ir.ConstInt) for d in t.shape)
print([d.value for d in t.shape])  # [128, 128]
```

Each dimension in `t.shape` is itself an expression. Here both are constants with value 128. Declare the first dimension as `pl.dynamic("M")` and it may be a symbol. Check for a constant before extracting an integer in a pass.

FP32 can describe a single coefficient in a `ScalarType` or the elements of an entire input in a `TensorType`. A kernel working on a local block often uses a `TileType`. Check its memory space, layout and valid region. A tile with capacity for 64 columns might have only 13 valid columns at the boundary. Write back only valid results. See [types and views](../../dev/ir/02-types.md).

## Operators

For `pl.add` with two tensor arguments, look up `tensor.add` in the [elementwise operators](../../../../src/ir/op/tensor_ops/elementwise.cpp). Run this from the repository root.

```bash
git grep -A 8 -F 'REGISTER_OP("tensor.add")' -- src/ir/op/tensor_ops/elementwise.cpp
```

Find the `lhs` and `rhs` arguments and follow `.f_deduce_type` to `DeduceTensorOpElementwiseBinaryType`. Two 128 × 128 FP32 tensors produce another 128 × 128 FP32 tensor. Change the right input to 64 × 128 and the first dimensions differ with neither equal to 1. They cannot broadcast. Inspect the two inputs first.

For a scalar on the right, look for `tensor.adds` in that file. When adding an operator, check that later passes and the backend can handle it too. See the [operator system](../../dev/ir/05-operators.md) and [instruction mapping](cg-incore.md#operation-mapping).

## Input and output

Start `out` at 10, `a` at 2 and `b` at 3 everywhere.

**Overwrite.** Declare `out` as `pl.Out[pl.Tensor]` and put this line inside the core group. Addition reads only the two inputs and replaces the old 10.

```python
out[:] = pl.add(a, b)  # 5
```

**Accumulate.** Reset `out` to 10, declare it as `pl.InOut[pl.Tensor]` and replace the line inside the core group with this one. This time the addition needs the old 10.

```python
out[:] = pl.add(out, pl.add(a, b))  # 15
```

Starting at zero hides the difference because both cases yield 5.

A function's `param_directions` records these contracts by position. A task reading a result must wait for the task that writes it. An incorrect direction can let a reader see stale values. See [direction inference](../../dev/ir/08-param-directions.md) and [task dependencies](pass-deps.md).

## Op effects

A three-parameter function can contain dozens of calls. Which call modified `out`? Find `.set_arg_effect(2, ...)` in the [`tile.store` registration](../../../../src/ir/op/tile_ops/memory.cpp). Index 2 refers to the third argument, `output_tensor`.

| Operation | Effect on the destination | Needs its old value? |
| --------- | ------------------------- | -------------------- |
| Ordinary store over a region | `Write` | No |
| Atomic accumulation | `ReadWrite` | Yes |
| Read a value from storage | `Read` | Yes, leaves it unchanged |

An ordinary store to row 0 never reads the other rows. **The region a single operation touches and the initial data a function needs are separate questions.** If the caller needs the remaining rows preserved, check how the initial data reaches the function. For a missing dependency, trace the writer's effect, then the parameter direction and finally the edge between tasks. See [effects and write channels](../../dev/ir/10-operator-effects.md).

---

[Previous Program structure](ir-structure.md) · [Architecture](../../index.md) · [Next IR comparison](ir-compare.md)
