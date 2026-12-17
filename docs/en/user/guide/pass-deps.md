---
hide:
  - footer
---

# Task dependencies and scopes

In [the five-task example](../execution-models.md), we compute `c = a + b`, then `d = c + 1` and `e = c + 2`. **Does the addition that produces `e` have to wait for `d`?** Both additions need `c`. As long as they write separate outputs, neither needs to wait for the other.

Find `vector_dag` in the [source](../../../../examples/orchestration/02_vector_dag.py). It contains five kernel calls. The compiler places a runtime scope around them. This sketch shows the first three calls before and after `MaterializeRuntimeScopes`.

```text
Before
    c = kernel_add_128(a, b, c)
    d = kernel_add_scalar_128(c, 1.0, d)
    e = kernel_add_scalar_128(c, 2.0, e)

After
    AUTO scope
        c = kernel_add_128(a, b, c)
        d = kernel_add_scalar_128(c, 1.0, d)
        e = kernel_add_scalar_128(c, 2.0, e)
```

`AUTO` enables automatic dependency tracking in this region. PyPTO generates the orchestration code with its scopes. The Simpler runtime schedules ready tasks during execution. **Sharing a scope does not force the tasks to run in sequence.**

By default, the orchestration body, loop bodies and conditional branches can all get scopes. Marking the entry `@pl.jit(auto_scope=False)` stops this pass from inserting them. It also avoids inserting an AUTO scope inside a user-written MANUAL region. See the [scope insertion rules](../../dev/passes/55-materialize_runtime_scopes.md) and [scope tests](../../../../tests/ut/ir/transforms/test_materialize_runtime_scopes.py).

## Dependencies

How does the runtime know which task to wait for? Check the kernel arguments. The first call writes `c` through a parameter marked `pl.Out`. The next two calls both read that same buffer. At compile time, [`DeriveCallDirections`](../../dev/passes/46-derive_call_directions.md) records these accesses on each call. In this diagram of all five calls, an arrow means the task on the right needs a result from the left.

```text
                ┌→ d = c + 1 ─┐
c = a + b ──┬───┤             ├→ g = d * e ─┐
            │   └→ e = c + 2 ─┘             ├→ f = g + c
            └───────────────────────────────┘
```

Follow the long line at the bottom. The last task still needs the original `c`, so we must preserve it after computing `d` and `e`.

With the default automatic scopes, Simpler tracks dependencies from the buffers each task reads and writes. Identical snapshots around `AutoDeriveTaskDependencies` can still mean that tasks depend on one another. To see which relationships the compiler can determine in advance, compare two compilations after creating the inputs in the example's `main()`.

```python
for analyze in (False, True):
    config = RunConfig(dump_passes=True, analyze_auto_scopes_for_deps=analyze)
    compiled = vector_dag.compile(a, b, f, config=config)
    print(compiled.output_dir)
```

Find `AutoDeriveTaskDependencies` under both `passes_dump/` directories and compare the same call. With analysis enabled, the compiler can attach the producing task's ID for dependencies it can establish. The runtime can still track accesses whose extent the compiler cannot determine. In user-written MANUAL scopes, [declare the dependencies explicitly](../tasks/02-submit.md). The option leaves these scopes alone. See the [dependency rules](../../dev/passes/47-auto_derive_task_dependencies.md) and [automatic and manual scope tests](../../../../tests/ut/ir/transforms/test_auto_derive_task_dependencies.py).

## Buffer IR

Once we know both tasks wait for `c`, look inside the first kernel. Where does it put the sum of the two tiles before storing it to `c`?

In Tile IR, `tile.add` produces a value whose type carries the storage information. For selected kernels, `LowerTileToBuffer` makes the [planned buffers](pass-memory.md) explicit arguments to the operations. This sketch omits allocations and type details to focus on the reads and writes.

```text
Tile IR
    total = tile.add(lhs, rhs)
    result = tile.store(total, (0, 0), c)

Buffer IR
    buffer.add(a_buf, b_buf, sum_buf)
    buffer.store(sum_buf, (0, 0), (128, 128), c)
```

Follow `sum_buf` to see where the addition writes and where the store reads. It may share storage with an input. Making this argument explicit adds no transfer and leaves the dependencies between tasks unchanged.

If you still see `tile.add` at the end, check whether `SelectBufferIRFunctions` selected this kernel. Selection applies to an entire kernel. An unsupported operation or shape can keep that kernel in Tile IR while others in the same program use Buffer IR. See the [conversion criteria](../../dev/passes/59-lower_tile_to_buffer.md) and [selection tests](../../../../tests/ut/ir/transforms/test_select_buffer_ir_functions.py).

---

[Previous On-chip memory](pass-memory.md) · [Architecture](../../index.md) · [Next CodeGen · Code generation](codegen.md)
