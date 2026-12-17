---
hide:
  - footer
---

# 数据与计算

`pl.add(a, b)` 和 `pl.add(ta, tb)` 都叫加法，为什么一段代码要先写两次 `pl.load`？

先看传进去的是什么。`a` 和 `b` 是整张数组（Tensor），写加法时可以把数据搬运交给编译器。`ta` 和 `tb` 是你选好位置、读到片上的数据块（Tile）。**要自己决定每次读几行、从哪一行开始，就用 Tile。** 两种写法都能用 `pl.add`，因为它会[根据参数类型选择算子](../ops/00-dispatch.md)。

## Tensor 张量

先给加法换一组输入。让 `a` 的第 0 行全是 0，第 1 行全是 1，依此类推。`b` 仍然全是 3。这样一来，看结果就能知道读的是哪一行。

按[环境准备](../index.md)配置好模拟器，在一个 `.py` 文件中先写下面这段。

```python
import pypto.language as pl
import torch


@pl.jit
def add_tensor(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


def check(kernel):
    a = torch.arange(128, dtype=torch.float32).reshape(128, 1).repeat(1, 128)
    b = torch.full_like(a, 3.0)
    out = torch.zeros_like(a)
    compiled = kernel.compile(a, b, out)
    compiled(a, b, out)
    print(out[[0, 63, 64, 127], 0].tolist())
    torch.testing.assert_close(out, a + b)


check(add_tensor)
```

这里的 `out[:]` 表示覆盖整个输出。`check` 会检查全部 16,384 个位置。第 0、63、64、127 行的首元素应当分别是 3、66、67、130。特意挑相邻的第 63、64 行，是因为下一种写法正好在它们之间分块。

如果只关心对哪些元素做什么运算，可以继续用[张量级写法](../02-quickstart.md)。例如先相加再平方，可以在同一计算区域里写 `s = pl.add(a, b)` 和 `out[:] = pl.mul(s, s)`。改公式时也要把 `check` 中的参考结果改成 `(a + b).square()`。

## Tile 数据块

在同一个文件下方接着写。这里仍然做加法，每次只处理 64 行。

```python
@pl.jit
def add_tiles(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        for i in pl.range(2):
            row = i * 64
            ta = pl.load(a, [row, 0], [64, 128])
            tb = pl.load(b, [row, 0], [64, 128])
            pl.store(pl.add(ta, tb), [row, 0], out)
    return out


check(add_tiles)
```

读 `pl.load(a, [row, 0], [64, 128])` 时，把两组数分别读作“从哪里开始”和“取多大一块”。偏移量按元素计，第一维是行，第二维是列。

| `i` | `row` | 从 `a` 和 `b` 读取 | 写入 `out` |
| --- | ----- | ------------------ | ---------- |
| 0 | 0 | 第 0 至 63 行 | 第 0 至 63 行 |
| 1 | 64 | 第 64 至 127 行 | 第 64 至 127 行 |

试着把两个 `load` 的起点都换成 `[0, 0]`，保留原来的 `store`。第 64 行会得到 3，正确答案是 67。如果输入全是常数，重复读第一块也可能通过检查。调分块时，让数据带上自己的位置很有用。

更大的例子见 [`chunked_add`](../../../../examples/basics/02_elementwise.py)。它把 512 行拆成四块，每块 128 行。[分块教程](../tutorials/00-elementwise.md)解释了怎样从张量写法一步步改过去。

---

[上一页 类型与形状](dsl-basics.md) · [架构图](../../index.md) · [下一页 Reg · SIMD 寄存器计算](dsl-parallel.md)
