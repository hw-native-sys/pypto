---
hide:
  - footer
---

# JIT specialization and parsing

Call the same `add` with 128 rows today and 64 tomorrow. Its `pl.Tensor` annotations say nothing about the row count. Where does the compiler learn it?

Keep the definition of `add` from the [first example](../entry-points.md#pljit). You can skip the compilation and execution lines for this experiment.

```python
import torch

for rows in (128, 64):
    a = torch.full((rows, 128), 2.0, dtype=torch.float32)
    b = torch.full_like(a, 3.0)
    out = torch.zeros_like(a)
    program = add.specialize(a, b, out)
    print(program.as_python())
```

Compare the signatures. All three tensors go from 128 × 128 to 64 × 128. They still hold FP32 values and the operation stays the same. **Specialization fills in what the source left open using information from the call.** Changing a value from 2 to 7 leaves the signature alone. A row count declared with [`pl.dynamic`](dsl-basics.md) stays symbolic.

`specialize` stops here. It runs no optimization passes and leaves the compiled-program cache untouched. Call `add.lower(...)` to inspect the result of the passes. To drive compilation yourself, feed `add.specialize(...)` to `ir.compile` so the pipeline runs only once. See the [JIT implementation](../../../../python/pypto/jit/decorator.py) and the [entry point reference](../../dev/08-entry-points.md).

## AST parser

What changes if you drop `[:]` from the assignment? Ask Python's `ast` module to compare the syntax.

```python
import ast

for line in ("out[:] = pl.add(a, b)", "out = pl.add(a, b)"):
    stmt = ast.parse(line).body[0]
    print(type(stmt.targets[0]).__name__, type(stmt.value).__name__)
```

The lines print `Subscript Call` and `Name Call`. Both right sides call a function. The first left side identifies a destination. The second binds a name, which alone cannot guarantee a write to the caller's buffer.

Python's abstract syntax tree (AST) identifies a call but cannot tell whether `a` and `b` are tensors or on-chip tiles. The PyPTO [parser](../../../../python/pypto/language/parser/ast_parser.py) looks up types from annotations and the current scope, resolves the call and assignment, and builds IR. For an undefined name, check that a definition reaches the use through both branches of any `if`. On-chip addresses come much later. See [parsing in detail](../../dev/ir/07-parser.md).

## IR Builder

A compiler test might need just one assignment for a pass to transform. You can use the same `IRBuilder` as the parser. For a small example, replace the two tensors with integers.

```python
from pypto import DataType, ir

ib = ir.IRBuilder()
i64 = ir.ScalarType(DataType.INT64)
with ib.function("sum_two") as f:
    x = f.param("x", i64)
    y = f.param("y", i64)
    f.return_type(i64)
    total = ib.var("total", i64)
    ib.assign(total, ir.Add(x, y, DataType.INT64, ir.Span.unknown()))
    ib.return_stmt(total)

fn = f.get_result()
print(fn.name)  # sum_two
```

`f.param` defines two inputs. `ir.Add` describes which values to add. `ib.assign` places the assignment in the body. `f.return_type` declares a type and `ib.return_stmt` names the value to return. Call `get_result()` after leaving the context, once the function is complete.

This produces a function description. Checking `2 + 3 = 5` still requires execution. Checking that the first statement assigns a sum to `total` only requires [inspecting the body](ir-structure.md#statement). See the [builder reference](../../dev/ir/06-builder.md) and [Python implementation](../../../../python/pypto/ir/builder.py).

---

[Previous IR · Intermediate representation](ir.md) · [Architecture](../../index.md) · [Next Program structure](ir-structure.md)
