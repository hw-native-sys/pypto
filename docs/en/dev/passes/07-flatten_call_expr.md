# FlattenCallExpr Pass

Flattens nested call expressions into three-address code form.

## Overview

This pass ensures that call expressions do not appear in nested contexts by extracting them into temporary variables. It enforces a three-address code constraint where:

1. Call arguments cannot be calls
2. If conditions cannot be calls
3. For loop ranges (start/stop/step) cannot be calls
4. Binary/unary expression operands cannot be calls
5. Return values cannot be calls
6. Yield values cannot be calls

These constraints apply to evaluated expressions, not type metadata. A tensor
shape such as `pl.tensor.dim(x, 0) * 2` stays an expression in the type; extracting
it into a body-local temporary would invalidate loop-carried types and outlined
signatures. `NoNestedCalls` follows the same boundary. Outlining captures tensor
operands referenced by these types before the parameters that depend on them.

SIMT functions retain the entire `while` condition expression, including nested
calls. PTO codegen evaluates it in the `scf.while` before region on every check,
with loop-carried values in scope. Hoisting a vote or shuffle before the loop
would change its evaluation frequency and can create an out-of-scope IterArg.
`NoNestedCalls` exempts this condition only; the loop body is still flattened
and verified normally.

For a non-SIMT `while` condition containing `pl.tensor.read(..., cache=pl.CachePolicy.DCACHE_BYPASS)`, the pass emits
the initial flag check before entry and refreshes it at the end of each iteration
using the yielded values. The loop carries the resulting predicate. Both checks
use ordinary assignments, including any calls that compute the flag address.
For a loop with a break, control-flow lowering guards entry to the condition
check so exiting never reads another flag.

**Requires**: `TypeChecked`, `SSAForm` properties. These properties are automatically verified at BASIC level once produced; use a `VerificationInstrument` via `PassContext` if you need required properties to be validated before running passes.

**When to use**: Typically schedule this pass after the type-checking pass and before code generation to simplify downstream analysis and code generation; this ordering is a convention rather than an automatically enforced requirement.

Operands are visited and materialized **left to right** before visiting the next
operand, including binary operands, loop bounds, and tuple elements. For example,
`f() - (g() + 1)` must execute `f()` before `g()`. Tuple construction evaluates
**every** element before projection: `(f(), value)[1]` still executes `f()`.
Extracting those calls before `LowerCompositeOps` folds tuple projections keeps
unselected atomic updates observable. Tuple-returning `Call` and `Submit`
expressions are also bound before projection.

Call and submit arguments that project a Tensor from a tuple are also bound to a variable so GM consumers can resolve the tensor view and its storage.

## API

| C++ | Python | Level |
| --- | ------ | ----- |
| `pass::FlattenCallExpr()` | `passes.flatten_call_expr()` | Function-level |

**Factory function**:

```cpp
Pass FlattenCallExpr();
```

**Python usage**:

```python
from pypto.pypto_core import passes

flatten_pass = passes.flatten_call_expr()
program_flat = flatten_pass(program)
```

## Algorithm

1. **Detect Nested Calls**: Identify call expressions in nested contexts
2. **Extract to Temps**: Create temporary variables (named like `t__tmp_v0`, `t__tmp_v1`, etc.)
3. **Insert AssignStmt**: Add assignment statements before the original statement
4. **Replace with Var**: Replace nested call with temporary variable reference
5. **Handle Control Flow**: For if/for statements, insert extracted temporaries directly before the control-flow node in the enclosing `SeqStmts`

**Extraction locations**:

- Before AssignStmt/EvalStmt: Insert directly before
- Before IfStmt/ForStmt: Insert as sibling statements in the enclosing `SeqStmts`
- Extract calls from return values before the ReturnStmt. Append temporaries for yielded expressions to the owning branch or loop. When it ends with a runtime or split-AIV scope, append them inside that scope so they can use variables declared there.
- Inside ScopeStmt (`pl.at()`): Temporaries are always inserted **inside** the scope body, preserving execution-context boundaries

**Why ReturnStmt and ControlFlowBody::yield_values_ matter.** Downstream passes and codegen rewrite operations by walking top-level `AssignStmt` / `EvalStmt`. A Call left directly in a `return` or `pl.yield_` is invisible to them: a `return call(...)` used to be silently dropped from orchestration codegen, and a `pl.yield_(pl.add(acc, row))` used to keep its `tensor.add` unconverted while `ConvertTensorToTileOps` lowered the surrounding operands to Tiles — surfacing much later as a tensor-level operator rejecting a `TileType` argument.

## Example

### Nested Call Arguments

**Before**:

```python
c = foo(bar(a))  # bar(a) is nested in foo's arguments
```

**After**:

```python
t__tmp_v0 = bar(a)
c = foo(t__tmp_v0)
```

### Nested Call in If Condition

**Before**:

```python
if is_valid(compute(x)):
    y = 1
```

**After**:

```python
t__tmp_v0 = compute(x)
t__tmp_v1 = is_valid(t__tmp_v0)
if t__tmp_v1:
    y = 1
```

### Multiple Nested Calls

**Before**:

```python
result = add(mul(a, b), div(c, d))
```

**After**:

```python
t__tmp_v0 = mul(a, b)
t__tmp_v1 = div(c, d)
result = add(t__tmp_v0, t__tmp_v1)
```

### Nested in Binary Expression

**Before**:

```python
x = compute(a) + compute(b)
```

**After**:

```python
t__tmp_v0 = compute(a)
t__tmp_v1 = compute(b)
x = t__tmp_v0 + t__tmp_v1
```

### Direct Call in Return

**Before**:

```python
return self.tile_add(a, b, f)
```

**After**:

```python
t__tmp_v0 = self.tile_add(a, b, f)
return t__tmp_v0
```

Without this normalization, the `Call` reaches codegen still wrapped inside a `ReturnStmt`. Some codegen paths (notably `OrchestrationCodegen::VisitStmt_(ReturnStmtPtr)`) treat `ReturnStmt` as a no-op and would silently drop the kernel dispatch.

### Nested Call inside Scope Block

**Before**:

```python
with pl.at(level=pl.Level.CORE_GROUP):
    result = assemble(target, cast(x, BF16), offsets)
```

**After**:

```python
with pl.at(level=pl.Level.CORE_GROUP):
    t__tmp_v0 = cast(x, BF16)
    result = assemble(target, t__tmp_v0, offsets)
```

The temporary stays inside the `pl.at()` block. Without this scope-awareness, `t__tmp_v0 = cast(...)` would be hoisted outside the scope, causing a "Misplaced tensor op" error during codegen.

## Implementation

**Header**: `include/pypto/ir/transforms/passes.h`

```cpp
Pass FlattenCallExpr();
```

**Implementation**: `src/ir/transforms/flatten_call_expr.cpp`

- Uses IRMutator to traverse expressions
- Maintains temporary variable counter
- Collects extracted assignments
- Rebuilds statements with flattened expressions

**Python binding**: `python/bindings/modules/passes.cpp`

```cpp
passes.def("flatten_call_expr", &pass::FlattenCallExpr, "Flatten nested calls");
```

**Tests**: `tests/ut/ir/transforms/test_flatten_call_expr_pass.py`

- Tests call arguments extraction
- Tests if condition extraction
- Tests for range extraction
- Tests binary/unary expression extraction
- Tests multiple nested calls
- Tests scope-aware extraction (`pl.at()` blocks)

## Error Types

The pass can detect and report nested call violations via `NestedCallErrorType`:

- `CALL_IN_CALL_ARGS`: Call in call arguments
- `CALL_IN_IF_CONDITION`: Call in if condition
- `CALL_IN_FOR_RANGE`: Call in for range
- `CALL_IN_BINARY_EXPR`: Call in binary expression
- `CALL_IN_UNARY_EXPR`: Call in unary expression
