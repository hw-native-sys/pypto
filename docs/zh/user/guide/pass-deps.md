---
hide:
  - footer
---

# 任务依赖与作用域

[三个核函数，五个任务](../execution-models.md)里，先算出 `c = a + b`，再分别算 `d = c + 1` 和 `e = c + 2`。**算 `e` 的任务写在后面，它要等 `d` 算完吗？** 两个任务都得等 `c`，但只要各写各的输出，它们之间就没有先后要求。

先看[示例源码](../../../../examples/orchestration/02_vector_dag.py)中的 `vector_dag`。原来函数里连续写了五次核函数调用，编译器后来会给这些调用加上运行时作用域。下面简化了 `MaterializeRuntimeScopes` 前后的编排代码，只保留前三次调用。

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

`AUTO` 表示在这个范围内自动跟踪任务依赖。PyPTO 生成带作用域的编排代码，运行时 Simpler 在执行时安排就绪的任务。**把调用放进同一个作用域，不会把它们强制排成一列。**

默认情况下，编排函数体、循环体和条件分支都可以有这样的作用域。给入口加 `@pl.jit(auto_scope=False)` 后，这一步就不再替你插入作用域。手写的 MANUAL 区域内部也不会再自动套一层 AUTO。想知道某个范围从哪来，可以对照[作用域插入规则](../../dev/passes/55-materialize_runtime_scopes.md)和[作用域测试](../../../../tests/ut/ir/transforms/test_materialize_runtime_scopes.py)。

## 依赖推导

运行时怎么知道谁该等谁？先看核函数的参数。第一次调用把结果写到 `pl.Out` 标记的 `c`，接下来两次都把同一块 `c` 当输入。编译时，[`DeriveCallDirections`](../../dev/passes/46-derive_call_directions.md) 把读写方向记在调用上。把五次调用的关系画出来，每根箭头表示右边要等左边产生数据。

```text
                ┌→ d = c + 1 ─┐
c = a + b ──┬───┤             ├→ g = d * e ─┐
            │   └→ e = c + 2 ─┘             ├→ f = g + c
            └───────────────────────────────┘
```

看最下面那条长线。最后一步还要用最早算出的 `c`，所以不能在算完 `d` 和 `e` 后覆盖它。

默认的自动作用域由 Simpler 根据参数读写跟踪依赖。即使 `AutoDeriveTaskDependencies` 的前后快照相同，也不能断定任务之间没有依赖。若要观察编译器能提前确定哪些关系，在示例的 `main()` 中创建好输入后，用下面两次编译比较。

```python
for analyze in (False, True):
    config = RunConfig(dump_passes=True, analyze_auto_scopes_for_deps=analyze)
    compiled = vector_dag.compile(a, b, f, config=config)
    print(compiled.output_dir)
```

在两份 `passes_dump/` 里找 `AutoDeriveTaskDependencies`，对比同一处调用。开启分析后，编译器可以给能确定的依赖加上生产者的任务 ID。遇到无法静态确定的访问范围，仍可由运行时跟踪。手写 MANUAL 作用域需要你[显式写出依赖](../tasks/02-submit.md)，这个选项不会替你补上。更多例子见[依赖推导规则](../../dev/passes/47-auto_derive_task_dependencies.md)和[自动、手动模式对照测试](../../../../tests/ut/ir/transforms/test_auto_derive_task_dependencies.py)。

## Buffer IR

确认两个任务都等到 `c` 后，接着问一个核内问题。第一个核函数在把结果写回 `c` 之前，先把两个数据块的和放在哪里？

在 Tile IR 里，`tile.add` 产生一个值，存储信息附在类型上。对于选中的核函数，`LowerTileToBuffer` 把[规划好的缓冲区](pass-memory.md)直接写进操作参数。下面省略分配语句和形状信息，保留缓冲区的读写关系。

```text
Tile IR
    total = tile.add(lhs, rhs)
    result = tile.store(total, (0, 0), c)

Buffer IR
    buffer.add(a_buf, b_buf, sum_buf)
    buffer.store(sum_buf, (0, 0), (128, 128), c)
```

现在沿着 `sum_buf` 就能看到加法写到哪里、写回操作又从哪里读。它用的空间可能已经和某个输入复用。写出这个参数不会多产生一次数据搬运，也不会改变外层谁等谁。

如果最后仍看到 `tile.add`，先看 `SelectBufferIRFunctions` 是否选中了这个函数。选择按整个核函数进行，某个操作或形状不满足条件时，该核函数可以保留 Tile IR。同一程序里的其他核函数仍可使用 Buffer IR。参见 [Buffer IR 的转换条件](../../dev/passes/59-lower_tile_to_buffer.md)和[选择测试](../../../../tests/ut/ir/transforms/test_select_buffer_ir_functions.py)。

---

[上一页 片上内存规划](pass-memory.md) · [架构图](../../index.md) · [下一页 CodeGen · 代码生成](codegen.md)
