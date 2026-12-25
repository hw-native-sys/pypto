---
hide:
  - footer
---

# Program structure

Where is the addition? Look up a function in a `Program`, walk the statements in its body and find the expression that produces the result. Here is the [`sum_two` example](ir-frontend.md#ir-builder) without types or source locations.

```text
Function sum_two(x, y)
└── SeqStmts
    ├── AssignStmt
    │   ├── var    total
    │   └── value  Add(x, y)
    └── ReturnStmt(total)
```

## Program

Return to the [handwritten `Add128`](../entry-points.md#plprogram). Insert this after the class definition, before `ir.compile`.

```python
print([fn.name for fn in Add128.functions.values()])  # ['main']
main = Add128.get_function("main")
assert main is not None
```

Only `main` exists at this point. The `functions` mapping has global symbols (`GlobalVar`) as keys and functions as values. If you know the name, `get_function("main")` retrieves the function or returns `None`. Print the list before diagnosing a missing kernel. A `pl.at` region may become a separate function only after [outlining](pass-lowering.md).

## Function

Before reading the body, check the inputs and how the caller gets the output.

```python
print(main.func_type)
for param, direction in zip(main.params, main.param_directions):
    print(param.name_hint, direction, param.type)
assert len(main.params) == 3
assert len(main.return_types) == 1
```

The parameters correspond to `a`, `b` and `out` in order. Match each variable in `params` with the same index in `param_directions`. The function returns one tensor and its output buffer occupies the third argument slot. The return types alone cannot identify the output argument. Here `func_type` is still `Opaque`. A bare `@pl.function` starts with no division between orchestration and computation. Once [`OutlineIncoreScopes`](../../../../src/ir/transforms/outline_incore_scopes_pass.cpp) extracts the core group, `main` becomes an `Orchestration` function that schedules the new kernel.

## Statement

The addition inside `Add128` sits in a nested region. To look at just two statements, append this to the [`sum_two` builder example](ir-frontend.md#ir-builder), where `fn` is the result of `f.get_result()`.

```python
assert isinstance(fn.body, ir.SeqStmts)
assign, ret = fn.body.stmts
assert isinstance(assign, ir.AssignStmt)
assert isinstance(ret, ir.ReturnStmt)
print(assign.var.name_hint, ret.value[0].name_hint)  # total total
```

`SeqStmts` orders two statements. The first assigns `total` and the second returns it. A single statement can also serve directly as the body. When walking arbitrary functions, descend into loop bodies for `ForStmt` and branches for `IfStmt`. Looking only at the top level can miss the computation.

## Expression

Follow the assignment's `value` to see the operation that produces the result.

```python
expr = assign.value
assert isinstance(expr, ir.Add)
print(expr.left.name_hint, expr.right.name_hint)  # x y
```

`x + y` produces a value. The statement `total = x + y` uses it. Replace the right operand with `x` and the statement kind and return type stay the same, yet the result is now `x + x`. **Inspect the operands when tracking down a wrong input.**

That was a scalar `ir.Add`. Tensor addition with `pl.add(a, b)` uses an `ir.Call`. Look at `op.name` and `args`. Searching only for `ir.Add` will miss it. See the [node hierarchy](../../dev/ir/01-hierarchy.md), [bindings](../../../../python/pypto/pypto_core/ir.pyi) and [builder tests](../../../../tests/ut/ir/high_level/test_builder.py).

---

[Previous JIT specialization and parsing](ir-frontend.md) · [Architecture](../../index.md) · [Next Types and semantics](ir-semantics.md)
