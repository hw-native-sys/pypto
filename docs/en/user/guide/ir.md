---
hide:
  - footer
---

# IR · Intermediate representation

How did the compiler interpret the addition? Ask it to print the program it read. This representation lets the compiler inspect and transform a program step by step. We call it intermediate representation, or IR.

Use `add` and the three tensors from the [entry example](../entry-points.md#pljit). Insert this before `add.compile`.

```python
from pypto import ir

program = add.specialize(a, b, out)
assert isinstance(program, ir.Program)
print(program.as_python())
print(out[0, 0].item())  # 0.0
```

The printed program looks like Python. Check three things first.

1. The original signature said `a: pl.Tensor`. Now it includes 128 × 128 and FP32, supplied by the sample arguments.
2. Find the addition inside `CORE_GROUP`. Check that it reads two different inputs. Names may have suffixes, so follow them back to their definitions.
3. Find the destination of the sum. Check both the value the function returns and the write to the caller's `out`.

`program` holds the computation. The addition has yet to run, so `out[0, 0]` in this example is still 0. With a [handwritten program](../entry-points.md#plprogram), use `print(Add128.as_python())` at the same point.

## Where should I start reading?

| Question | Section |
| -------- | ------- |
| How do names, slices and calls become nodes? | [JIT specialization and parsing](ir-frontend.md) removes the slice in `out[:]` |
| How can I locate a calculation in a script? | [Program structure](ir-structure.md) walks Program → Function → Stmt → Expr |
| Can these inputs be added and which parameter changes? | [Types and semantics](ir-semantics.md) checks shapes, directions and effects |
| Will renaming break a test and how do I save a failing case? | [Comparison and serialization](ir-compare.md) experiments with `x + y` and `x + x` |

If the initial program already looks wrong, revisit annotations, slices and scopes. If the unexpected read or write appears later, [compare successive passes](pass-common.md). See the [IR reference](../../dev/ir/index.md) for nodes and fields.

---

[Previous Multi-device orchestration](dsl-distributed.md) · [Architecture](../../index.md) · [Next JIT specialization and parsing](ir-frontend.md)
