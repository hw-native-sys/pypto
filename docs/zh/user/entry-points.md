---
hide:
  - footer
---

# 程序入口与语法

**第一次写算子，先用 `@pl.jit`。** 比如要把两个张量相加，你写一个函数说明怎么算，给它两份输入和一块输出空间，PyPTO 就能从这些张量里读出形状和数据类型。

那为什么还要有 `@pl.program`？假设你在改编译器，想测试它能不能把一段加法提取成独立的核函数。这时你会关心优化前有几个函数、加法写在哪个函数里。用 `@pl.program` 就能把这份起始程序直接写出来。

| 要做的事 | 建议写法 |
| -------- | -------- |
| 给模型写一个算子，拿到输入张量后再编译 | [`@pl.jit`](#pljit) |
| 多个地方复用同一段核内计算 | 保留 `@pl.jit` 入口，把计算提取成 [`@pl.jit.incore` 函数](execution-models.md) |
| 手写编译器测试，明确指定有哪些函数、谁调用谁 | [`@pl.program`](#plprogram) 配合 `@pl.function` |

下面用两种写法做同一道题。两个 128 × 128 的张量，`a` 全是 2，`b` 全是 3，把对应位置的数相加，写进 `out`。按[环境准备](index.md)配置好 A2/A3 模拟器后，两段代码可以分别保存为 `.py` 文件运行。

## `@pl.jit`

JIT 是即时编译（Just-In-Time compilation）的缩写。`@pl.jit` 加在函数上，把 `add` 变成 PyPTO 的编译入口。读下面的代码时，留意 `add.compile(...)` 和 `compiled(...)`。哪一步把 `out` 从 0 变成了 5？

<!-- doctest: run -->
```python
import pypto.language as pl
import torch


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full_like(a, 3.0)
out = torch.zeros_like(a)

compiled = add.compile(a, b, out)
print(out[0, 0].item())  # 0.0

compiled(a, b, out)
print(out[0, 0].item())  # 5.0
torch.testing.assert_close(out, a + b)

a.fill_(7.0)
compiled(a, b, out)
print(out[0, 0].item())  # 10.0
torch.testing.assert_close(out, a + b)
```

**真正做加法的是 `compiled(a, b, out)`。** 前面的 `add.compile(a, b, out)` 只需要知道这三个张量的形状和数据类型。PyPTO 据此把函数里的三个参数都确定为 128 × 128 的 FP32 张量，这一步叫**特化**。然后它编译这个版本，或复用已经编好的版本。

最后把 `a` 里的 2 全换成 7。形状和数据类型没变，同一个 `compiled` 就能再算一次，这次得到 10。

再看函数里的几个标记。

- `pl.Tensor` 表示这个参数是张量。这里只写了类型，具体尺寸和元素类型留给编译时确定。
- `pl.Out[pl.Tensor]` 告诉编译器，调用方已经为结果留好了空间。真正写入这块空间的是 `out[:] = pl.add(a, b)`。
- `with pl.at(level=pl.Level.CORE_GROUP):` 把缩进里的计算交给一个核组。直接把加法写在编排入口的最外层，编译时可能会报 `Misplaced tensor op`。

> **能直接写 `add(a, b, out)` 吗？** 在这里的模拟器示例中，用上面的两步写法。直接调用 `add(...)` 会走 [PyTorch NPU 直调](../dev/runtime/kernel-mode.md)，需要先调用 `pypto.torch.init()` 并传入 NPU 张量。

## `@pl.program`

还是同一个加法。这次我们先把形状和数据类型写进函数签名，再编译。注意 `ir.compile(Add128)` 的位置，执行到这里时，连 `a` 和 `b` 都还没创建。

<!-- doctest: run -->
```python
import pypto.language as pl
import torch
from pypto import ir


@pl.program
class Add128:
    @pl.function
    def main(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            out[:] = pl.add(a, b)
        return out


compiled = ir.compile(Add128)

a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full_like(a, 3.0)
out = torch.zeros_like(a)
compiled(a, b, out)
print(out[0, 0].item())  # 5.0
torch.testing.assert_close(out, a + b)
```

**为什么写了 `class`，却没有 `Add128()`？** 类定义结束时，`@pl.program` 已经把它解析成了编译器能读的程序，也就是中间表示（IR）里的 `ir.Program`。名字 `Add128` 现在指向这份程序，直接交给 `ir.compile` 即可。

`@pl.function` 标出程序里的一个函数。这里仅有 `main`。如果再定义一个 `add_kernel` 方法，`main` 可以用 `self.add_kernel(a, b, out)` 调用它。[两个函数的完整写法](language/01-functions.md#plfunction-与-plprogram)展示了这个区别。`self` 只在写类时使用，执行时仍然只传三个张量。

## 两种写法在哪里汇合？

两种写法最终都把一份 `ir.Program` 交给编译器。想看它长什么样，可以在各自的例子里打印优化前的 IR。

| 对比项 | `@pl.jit` | `@pl.program` |
| ------ | --------- | ------------- |
| 装饰后得到什么 | 可按参数特化的函数 `add` | 已经解析好的程序 `Add128` |
| 怎么看 IR | `print(add.specialize(a, b, out).as_python())` | `print(Add128.as_python())` |
| 怎么编译 | `add.compile(a, b, out)` | `ir.compile(Add128)` |
| 怎么执行 | `compiled(a, b, out)` | `compiled(a, b, out)` |

**输入换成 64 × 128，改哪里？** 第一段的 `pl.Tensor` 没写死尺寸，换好三个张量后再调用一次 `add.compile(a, b, out)` 即可。第二段的 `Add128` 已经写明尺寸，要把三个参数和返回值的形状一起改掉，再编译。

如果你事先就知道尺寸，也可以继续用 `@pl.jit`。给所有张量写全形状和数据类型后，这个加法函数可以直接用 `add.compile()` 编译。选哪种写法，关键在于你想让 PyPTO 从函数调用中整理出程序，还是想自己指定完整的程序结构。

下一节看[类型与形状](guide/dsl-basics.md)。要查其他装饰器，可以打开[函数与程序](language/01-functions.md)或[语法速查](../api/syntax.md)。

---

[上一页 Python DSL](guide/dsl.md) · [架构图](../index.md) · [下一页 类型与形状](guide/dsl-basics.md)
