---
hide:
  - footer
---

# Pass 优化

[第一章](../entry-points.md)只写了一行加法。为什么最后会出现一个单独的核函数，还多了读入和写回？把程序从入口到生成代码之间的变化分成许多小步，每一步叫一个 Pass。有的步骤拆分函数，有的把计算改写成硬件支持的形式，有的才是为了少用内存或缩短等待时间。

## 先看同一段程序的前后两版

在 `@pl.jit` 加法例子里，准备好 `a`、`b`、`out` 后，暂时用下面的代码代替编译和执行。

```python
before = add.specialize(a, b, out)
after = add.lower(a, b, out)
for program in (before, after):
    print([fn.name for fn in program.functions.values()])
    print(program.as_python())
```

第一次打印时，找到核组作用域里的加法。第二次，先看编排入口把工作交给了哪个函数，再去那个函数里找读入、计算、写回。下面只保留数据流，方便和自己的输出对照。

```text
CORE_GROUP     out[:] = add(a, b)
                       ↓
Orchestration  submit kernel(a, b, out)
InCore         load a ─┐
                       ├─ add ── store out
               load b ─┘
```

第二版出现了更多操作，因为它写清了数据怎样进出核函数。单看 IR 的行数判断不了快慢。要看是哪一步引入了这些操作，打开 [Pass 快照](pass-common.md)。不同后端和配置选用的步骤不同，建议按名称找。

## 带着问题读 Pass

| 观察到的变化 | 先查什么 |
| ------------ | -------- |
| 一个辅助函数消失了，同一个变量有好几个版本 | [函数内联和 SSA](pass-common.md) |
| 加法移进新函数，一次矩阵乘被拆成多次 | [提取核函数、Tensor → Tile 和矩阵分块](pass-lowering.md) |
| 多了数据布局转换，或一个核拆成矩阵和向量两部分 | [布局、混合核和软件流水](pass-layout.md) |
| 两块数据用了同一个地址，或片上容量不够 | [内存规划、复用和地址分配](pass-memory.md) |
| 后一个任务为什么要等，为什么算子多了目标缓冲区参数 | [任务依赖、作用域和 Buffer IR](pass-deps.md) |

`lower` 返回的已经是跑过 Pass 的程序。要生成文件，回到原来的 `add.compile(a, b, out)`。各 Pass 的前置条件和实现见 [Pass 参考](../../dev/passes/index.md)，完整流程从 [Pass Manager 源码](../../../../python/pypto/ir/pass_manager.py)读起。

---

[上一页 结构比较](ir-compare.md) · [架构图](../../index.md) · [下一页 通用变换 · Pass Manager](pass-common.md)
