---
hide:
  - footer
---

# Python DSL

给你两张 128 × 128 的表。第一张每格是 2，第二张每格是 3。要让输出的每一格都变成 5，先写出计算，再告诉 PyPTO 由谁来做、结果放在哪里。

```python
import pypto.language as pl


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out
```

`pl.add(a, b)` 说明怎么算。`out[:]` 指向调用方给的输出空间。`pl.at` 划出一段交给核组完成的工作。这里的 Python 是用来描述计算的语言，PyPTO 会把这段代码读成一份程序，再编译它。想亲眼看到输出从 0 变成 5，先照[程序入口与语法](../entry-points.md)跑一遍。

## 先改哪一行？

| 你想给加法加什么要求 | 从哪里开始 |
| -------------------- | ---------- |
| 这次有 64 行，下次有 128 行 | [类型与形状](dsl-basics.md)决定尺寸何时确定。[循环与分支](dsl-basics.md#循环与分支)处理分块和尾块 |
| 一次只处理半张表 | [张量和数据块](dsl-data.md)把加法改成两轮，每轮处理 64 行 |
| 想用一条向量指令处理一批数 | [Reg · SIMD](dsl-parallel.md)用掩码控制哪些位置需要更新 |
| 想知道数据搬了几次、占多少空间 | [内存与搬运](dsl-memory.md)算清每块字节数，再按输入类型[查算子](dsl-memory.md#算子目录) |
| 每个线程自己算下标，到最后一行只复制有效元素 | [SIMT 线程并行](dsl-simt.md)从线程编号算出每次要复制的位置 |
| 想把两块交给不同的核，或让第二个任务等第一个 | [任务编排与并行](dsl-tasks.md)讲作用域、依赖和 SPMD 分片 |
| 矩阵核做乘法，向量核接着加偏置 | [MPMD 异构分工](dsl-mpmd.md)讲不同的核怎么分工、怎样交接结果 |
| 两张卡都要拿到合计结果 | [多卡编排](dsl-distributed.md)从本地分片讲到集合通信 |

## 怎么知道分块写对了？

两块输入都填常数，写错偏移量也可能看不出来。把[入口示例](../entry-points.md#pljit)创建输入和执行的部分换成下面几行，让每一行都有自己的编号。

```python
import torch

a = torch.arange(128, dtype=torch.float32).reshape(128, 1).repeat(1, 128)
b = torch.full_like(a, 3.0)
out = torch.full_like(a, -1.0)
compiled = add.compile(a, b, out)
compiled(a, b, out)
print(out[0, 0].item(), out[64, 0].item())  # 3.0 67.0
torch.testing.assert_close(out, a + b)
```

第 64 行应该是 67。若它也等于 3，可能又读了一遍第 0 行。若它仍是 -1，先查第二块有没有写回。这个检查同样适用于你接下来要写的分块版本。需要查术语时，打开[编程模型](../03-programming-model.md)或[语法速查](../../api/syntax.md)。

---

[架构图](../../index.md) · [下一页 程序入口与语法](../entry-points.md)
