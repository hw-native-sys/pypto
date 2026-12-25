---
hide:
  - footer
---

# 通用变换 · Pass Manager

[加法示例](../entry-points.md)在核组里只写了 `out[:] = pl.add(a, b)`。到生成代码时，已经有了独立的核函数，里面还有读入和写回数据的操作。**是哪一步加进去的？**

编译器分很多步改写中间表示（IR），每一步叫一个 Pass。Pass Manager 把这些步骤排好顺序。想知道某个操作从哪里来，先找到它首次出现的那份 IR，再和上一份对比。

在示例的 `@pl.jit` 版本里，创建好 `a`、`b` 和 `out` 后，用下面几行替换原来的编译语句。这里让编译器在每一步后都保存一份 IR，同时列出与这次加法有关的几份文件。

```python
from pathlib import Path

from pypto.runtime import RunConfig

compiled = add.compile(a, b, out, config=RunConfig(dump_passes=True))
snapshots = Path(compiled.output_dir) / "passes_dump"
for name in ("frontend", "OutlineIncoreScopes", "ConvertTensorToTileOps"):
    print(*sorted(snapshots.glob(f"*_{name}.py")))
```

先打开 `00_frontend.py`，找到加法所在的计算区域。再看 `OutlineIncoreScopes` 之后的文件，加法移进了一个新函数。到 `ConvertTensorToTileOps` 之后，找两次读入、一次相加和一次写回。想看某一步到底改了什么，就把它和**编号紧挨着的上一份**对比。

只想看起点和终点，可以打印 `add.specialize(a, b, out).as_python()` 和 `add.lower(a, b, out).as_python()`。后者跑完 Pass 就停下，不生成代码。需要中间文件时用上面的 `compile` 写法。实际顺序见 [Pass Manager](../../dev/passes/00-pass_manager.md) 的[通用步骤](../../../../python/pypto/ir/pass_manager.py)和[昇腾后端追加的步骤](../../../../src/backend/ascend/ascend_lowering_passes.cpp)。不同配置会跳过一些步骤，所以用名字找文件比记编号可靠。

## 函数内联

[跨函数调用示例](../../../../examples/basics/07_cross_function_calls.py)把 `(a + 1) * 2` 拆成两个带 `@pl.jit.inline` 的辅助函数。按上面的方法编译 `main_kernel(a, c)`，对比 `InlineFunctions` 前后的文件。为看清变化，下面省略张量声明和各块的读写细节。

```text
Before
    intermediate = add_helper(a, intermediate)
    c = mul_helper(intermediate, c)

After
    CORE_GROUP 1    intermediate ← a + 1
    CORE_GROUP 2    c ← intermediate * 2
```

编译器把每个辅助函数的内容复制到调用处，并用这次传入的参数替换形参。这样，后续步骤可以直接看到两个计算区域。**两个调用消失了，两个区域还在。** 要数派发了几个任务，得看后面编排函数里提交了几次。

如果只是想在多处调用同一个核函数，用 `@pl.jit.incore`，这一步会保留它。原来的加法没有内联函数，前后可能完全相同。更多边界情况见 [InlineFunctions](../../dev/passes/02-inline_functions.md) 和[内联测试](../../../../tests/ut/ir/transforms/test_inline_functions.py)。

## SSA 转换

同一个名字先后指向两个值，怎么知道某次加法读的是哪一个？看看[重复赋值测试](../../../../tests/ut/ir/transforms/test_convert_to_ssa_pass.py)中的 `test_single_reassignment`。下面摘出测试的两行计算和它期望的写法。

```python
# Before
result = pl.add(x, 1.0)
result = pl.add(result, 2.0)

# After
result_0 = pl.add(x, 1.0)
result_1 = pl.add(result_0, 2.0)
```

假设 `x` 里某个元素是 2。第二次加法读到的是第一次算出的 3，最后得到 5。给两个结果各取一个名字，这层关系就写清楚了。每个名字只定义一次，这叫**静态单赋值（SSA）**。打印出来的后缀可能和测试里不同。

看 `ConvertToSSA` 的快照时，从最后一个操作的输入往回找定义。碰到循环累加，再看第一轮从哪里取初值、每轮把哪个结果传给下一轮。已经满足 SSA 的代码可能看不到变化。即使多出了名字，也不能据此推断多占了几块内存。具体的循环和分支例子见 [ConvertToSSA](../../dev/passes/05-convert_to_ssa.md)。

---

[上一页 Pass 优化](passes.md) · [架构图](../../index.md) · [下一页 提取核函数与算子降级](pass-lowering.md)
