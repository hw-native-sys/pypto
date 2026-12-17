# DSL syntax reference

Writing your first operator? [Entry points and syntax](../user/entry-points.md) compares `@pl.jit` and `@pl.program` using the same addition.

## Functions and data

[Usage and examples](../user/language/01-functions.md)

| Construct | Purpose |
| --------- | ------- |
| `@pl.jit` | Specialize the chip entry for its parameter types and shapes. |
| `@pl.jit.incore` | Define a callable device compute kernel. |
| `@pl.jit.inline` | Inline a reusable DSL helper at each call site. |
| `@pl.jit.host` | Define the host entry of a distributed program. |
| `@pl.program` | Group explicitly decorated functions into one program. |
| `@pl.function` | Declare a typed DSL function with an explicit function kind. |
| `pl.func_attr` | Attach attributes to the function in its prologue. |
| `@pl.jit.opaque` | Define a callable helper that can contain loops and explicit execution scopes. |

## Types and parameters

[Usage and examples](../user/language/00-types.md)

| Construct | Purpose |
| --------- | ------- |
| `pl.Tensor` | Describe a tensor by shape and element dtype. |
| `pl.Array` | Define a fixed-length array, for example to collect producer task IDs. |
| `pl.Tile` | Describe a tile with its shape, dtype and memory space. |
| `pl.Scalar` | Annotate a scalar parameter or value. |
| `pl.Out` | Declare a buffer written by the callee. |
| `pl.InOut` | Declare a buffer read and updated by the callee. |
| `pl.dynamic` | Name a symbolic dimension in a tensor shape. |
| `pl.constexpr` | Specialize on a compile-time parameter value. |

## Loops and branches

[Usage and examples](../user/language/02-control-flow.md)

| Construct | Purpose |
| --------- | ------- |
| `pl.range` | Build a sequential loop. Use loop-carried values when an iteration consumes its predecessor’s result. |
| `pl.parallel` | Mark iterations as parallel in the IR. Use independent output slices when parallelizing a map. |
| `pl.unroll` | Expand a loop at compile time. Bounds must be integer literals and the trip count must fit the 1024-iteration limit. |
| `pl.pipeline` | Build a software-pipelined loop. The stage count controls how many iterations are grouped together. |
| `pl.hardware_loop` | Use `pl.hardware_loop(stop)` inside `pl.reg_scope()` to require a hardware loop over `[0, stop)` with step 1. See the [example and restrictions](../dev/language/01-statements.md#required-hardware-loops). |
| `pl.while_` | Build a condition-controlled loop with explicit loop-carried values. |
| `pl.cond` | Specify the continuation condition inside a while_ loop. |
| `pl.yield_` | Pass values from a loop body to the next iteration or out of a structured region. |

Inside an orchestration entry, this region places the computation on a core group. The four iterations can be expanded at compile time and each addition uses the previous sum. To express parallel iterations with `pl.parallel`, partition the work so each iteration can compute its output independently.

```python
with pl.at(level=pl.Level.CORE_GROUP):
    total = a
    for i in pl.unroll(4):
        total = pl.add(total, b)
    out[:] = total
```

## Execution scopes and tasks

[Usage and examples](../user/language/04-scopes.md)

| Construct | Purpose |
| --------- | ------- |
| `pl.at` | Place a region at a hardware level. CORE_GROUP outlines an InCore compute region. |
| `pl.spmd` | Launch one program across multiple blocks. The loop form exposes the block index. |
| `pl.cluster` | Group co-scheduled AIC and AIV kernels that share cluster resources. |
| `pl.split_aiv` | Partition a region across two AIV lanes and use the lane index to select each shard. |
| `pl.graph` | Mark an orchestration region for graph capture and replay on a supported runtime. |
| `pl.reg_scope` | Open an Ascend 950 vector register region for SIMD operations. |
| `pl.simt_scope` | Open a thread-oriented region for SIMT operations. |
| `pl.manual_scope` | Manage task dependencies explicitly within the scope. |
| `pl.scope` | Group tasks under a dependency-management mode. |
| `pl.submit` | Submit a task and capture its task ID for downstream dependencies. |
| `pl.spmd_submit` | Dispatch a kernel across multiple blocks and return its result and one task ID for the entire launch. |

## Compile-time directives

[Usage and examples](../user/language/05-directives.md)

| Construct | Purpose |
| --------- | ------- |
| `pl.static_assert` | Check a condition while parsing and report the message if it fails. |
| `pl.static_print` | Inspect a value while the DSL source is being parsed. |
| `pl.const` | Construct a scalar constant with an explicit dtype. |
