---
hide:
  - footer
---

# IR · 中间表示

如果你想知道编译器有没有看懂加法，最直接的办法就是让它把读到的程序打印出来。这份能被编译器逐步检查、改写的程序叫中间表示，简称 IR。

沿用[入口示例](../entry-points.md#pljit)里的 `add` 和三个张量，在 `add.compile` 之前插入下面几行。

```python
from pypto import ir

program = add.specialize(a, b, out)
assert isinstance(program, ir.Program)
print(program.as_python())
print(out[0, 0].item())  # 0.0
```

你会看到一份很像 Python 的程序。先对照三个地方。

1. 原来写的是 `a: pl.Tensor`。现在签名中能找到 128 × 128 和 FP32，因为这次已经传入了具体张量。
2. 顺着 `CORE_GROUP` 找到加法，确认它用的是两个不同的输入。变量名可能带后缀，跟着它们的定义往上找。
3. 看加法结果写到了哪里。函数返回一个张量和写入调用者的 `out` 是两件事，需要同时检查。

`program` 保存的是计算过程。此时还没做加法，所以示例中的 `out[0, 0]` 仍为 0。若改用[手写程序](../entry-points.md#plprogram)，同一个观察点就是 `print(Add128.as_python())`。

## 从哪里开始读一份 IR？

| 你手上有什么问题 | 打开哪一节 |
| ---------------- | ---------- |
| Python 里的名字、切片和调用如何变成节点 | [JIT 特化与解析](ir-frontend.md)，试着去掉 `out[:]` 的切片 |
| 想用脚本定位某行计算 | [程序结构](ir-structure.md)，按 Program → Function → Stmt → Expr 逐层找 |
| 两个输入能否相加，哪个参数会被修改 | [类型与算子语义](ir-semantics.md)，看形状、参数方向和算子效应 |
| 变量改名后测试还能通过吗，怎么保存现场 | [结构比较与序列化](ir-compare.md)，用 `x + y` 和 `x + x` 做实验 |

若打印出来的起始程序已经错了，先回到标注、切片和作用域。若这里正确，后面却多了一次读写，就去[逐步对照 Pass](pass-common.md)。节点和字段的完整列表见 [IR 参考](../../dev/ir/index.md)。

---

[上一页 多卡编排](dsl-distributed.md) · [架构图](../../index.md) · [下一页 JIT 特化与解析](ir-frontend.md)
