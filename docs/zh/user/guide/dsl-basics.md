---
hide:
  - footer
---

# 类型与形状

加法已经能算 128 × 128 的输入。如果下一批只有 64 行，能把它交给原来的 `compiled` 吗？

先看函数知道什么。`pl.Tensor` 只说明这里要传张量。拿到样本后，PyPTO 才知道行数、列数和每个元素的类型。**只改元素的值，可以复用已编译的程序。静态尺寸或类型变了，就用新样本再调用一次 `compile`，让 PyPTO 选择对应的版本。**

## 换一批输入，看看函数签名

把下面的代码保存成 `.py` 文件。只需能导入 PyPTO 和 CPU 版 PyTorch。这里用 [`specialize`](../entry-points.md#pljit) 查看编译前的程序，没有执行加法。

```python
import pypto.language as pl
import torch


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


for rows, dtype in [(128, torch.float32), (64, torch.float32), (64, torch.float16)]:
    a = torch.empty((rows, 128), dtype=dtype)
    b = torch.empty_like(a)
    out = torch.empty_like(a)
    print(add.specialize(a, b, out).as_python())
```

在打印出的函数参数中，找三组不同的标注。第一组是 128 × 128、FP32，第二组只改了行数，第三组又把每个元素从 32 位浮点数改成了 16 位浮点数。`torch.empty` 没有给元素赋初值也没关系，特化时只读取张量的描述。要检查数值，先把输入填好再执行。

### 哪些尺寸应该写进签名？

| 已知条件 | 参数怎么写 | 编译时怎么用 |
| -------- | ---------- | ------------ |
| 先拿到样本，按样本编译 | `a: pl.Tensor` | 传入 `a`、`b` 和 `out` 三个样本 |
| 总是 128 行、128 列 | `a: pl.Tensor[[128, 128], pl.FP32]` | 三个张量都写全后，这个加法可以用 `add.compile()` |
| 总是 128 列，行数经常变 | 先定义 `M = pl.dynamic("M")`，再写 `a: pl.Tensor[[M, 128], pl.FP32]` | 在三个参数上共用 `M`。只有行数变化时，可复用同一份编译结果 |

最后一种写法里，给输出加上 `pl.Out[...]`。行数可以变化，但每次调用时三个张量仍须满足这个加法的约定。列数和元素类型仍然固定。可以看[动态维度缓存测试](../../../../tests/ut/jit/test_decorator.py)中的 `test_annotation_dynamic_dim_cache_hit_different_concrete_value`，比较传入 256 行和 512 行时的缓存条目数。

**只改上面加法的签名，处理不了任意多行。** 上面的缓存测试只读一个固定大小的块。片上块的[物理尺寸要在编译时确定](../../../../src/ir/transforms/init_memref.cpp)，处理不同的行数时要按块循环，最后不足一块时还要指定有效范围。 如果函数里只读了左上角的 128 行，换成 512 行后还得自己安排另外 384 行的计算。分块写法见 [Tile 数据块](dsl-data.md#tile-数据块)。

### 输出需要原来的值吗？

- `a: pl.Tensor` 是输入。函数读取它，调用方准备好数据。
- `out: pl.Out[pl.Tensor]` 接收结果。`out[:] = ...` 把结果写回调用方。只写 `out = ...` 会给名字绑定一个新值，调用方的缓冲区可能仍是原样。
- 如果要算 `out + a`，或只覆盖一部分、其余位置要保留原值，用 `pl.InOut[pl.Tensor]` 并先初始化它。

单个比例系数可以用 `pl.Scalar[pl.FP32]`，每次执行传入不同的值。若一个数决定编译时就得知道的块大小，可用 `pl.constexpr`，改变它会选择另一份特化结果。更多标注见[类型和参数方向](../language/00-types.md)与[切片赋值](../language/06-syntax.md)。

## 循环与分支

把题目改成“从 `a + b` 开始，再加三次 `b`”。当 `a` 全是 2、`b` 全是 3，每个位置应当依次得到 5、8、11、14。后一次加法用到前一次的结果，所以用顺序循环 `pl.range`。

按[环境准备](../index.md)配置好模拟器后，下面这段可以独立运行。

```python
import pypto.language as pl
import torch


@pl.jit
def add_four(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        total = pl.add(a, b)
        for i in pl.range(3):
            total = pl.add(total, b)
        out[:] = total
    return out


a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full_like(a, 3.0)
out = torch.zeros_like(a)
compiled = add_four.compile(a, b, out)
compiled(a, b, out)
torch.testing.assert_close(out, a + 4 * b)
```

`total` 在循环外给初值，每轮重新赋值。把它移到循环里初始化，每轮都会从 5 开始，只能算到 8。这个问题也能通过打印 `add_four.lower(a, b, out).as_python()` 排查，看看上一轮的结果有没有传到下一轮。

| 计算之间是什么关系？ | 从这里选 |
| -------------------- | -------- |
| 后一轮读上一轮的值 | `pl.range(n)` |
| 各轮读写彼此独立的分片 | `pl.parallel(n)` 表达各轮可并行。显式把分片交给不同 block，见 [SPMD](dsl-tasks.md#spmd-分片) |
| 次数是很小的整数字面量，想让编译器展开 | `pl.unroll(4)`，注意展开会增加代码量 |
| 想让下一块的搬运和当前块计算重叠 | `pl.pipeline(n, stage=2)`，还要检查片上空间是否够用 |

**最后一块只有部分列有效时，怎么选长度？** 下面摘自[动态有效形状示例](../../../../examples/kernels/06_dyn_valid_shape.py)的核内代码。`cfg` 是一个包含三个整数的张量，分别表示是否为末块、末块有效列数、整块列数。

```python
is_last = pl.read(cfg, [0])
last_valid_len = pl.read(cfg, [1])
full_len = pl.read(cfg, [2])
if is_last == 1:
    vlen = last_valid_len
else:
    vlen = full_len
```

`cfg` 为 `[1, 13, 64]` 时取 13，改为 `[0, 13, 64]` 时取 64。两个分支都给 `vlen` 一个相同类型的值，后面才能把它传入 `pl.load` 的 `valid_shape`。这里的条件决定整块的处理方式。若同一块里不同元素要各自选值，可查 [`pl.select` 等比较与选择算子](../ops/01-catalog.md)。显式传递循环结果、条件循环和分支规则见[控制流](../language/02-control-flow.md)。

---

[上一页 程序入口与语法](../entry-points.md) · [架构图](../../index.md) · [下一页 数据与计算](dsl-data.md)
