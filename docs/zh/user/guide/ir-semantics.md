---
hide:
  - footer
---

# 类型与算子语义

看一条 `out[:] = pl.add(a, b)`，要分开问两件事。右边能算出什么形状、什么类型的值？左边会修改哪块已有的数据？**前一个问题靠类型推导，后一个问题靠读写信息。** 只看结果的形状，分不清一次覆盖和一次累加。

## 类型系统

沿用[手写程序](../entry-points.md#plprogram)的 `Add128`。下面的代码在编译前检查第一个参数。

```python
from pypto import DataType, ir

main = Add128.get_function("main")
t = main.params[0].type
assert isinstance(t, ir.TensorType)
assert t.dtype == DataType.FP32
assert all(isinstance(d, ir.ConstInt) for d in t.shape)
print([d.value for d in t.shape])  # [128, 128]
```

`t.shape` 的元素本身也是表达式。这里两个维度都是常量，能取到整数 128。若第一维写成 `pl.dynamic("M")`，它就可能是一个符号。写 Pass 时先判断是否为常量，否则碰到动态输入就会失败。

同样是 FP32，单个系数可以用 `ScalarType`。整张输入用 `TensorType`。核内处理一个局部数据块时常会看到 `TileType`，还要看它的内存空间、布局和有效范围。例如一块能装 64 列，最后只有 13 列有效，不能把 64 列都当作有效结果写回。详见[类型和视图](../../dev/ir/02-types.md)。

## 算子注册

`pl.add` 的两个参数如果都是张量，沿着 `tensor.add` 这个名字查[逐元素算子源码](../../../../src/ir/op/tensor_ops/elementwise.cpp)。在仓库根目录运行下面的命令，就能看到它登记了哪些信息。

```bash
git grep -A 8 -F 'REGISTER_OP("tensor.add")' -- src/ir/op/tensor_ops/elementwise.cpp
```

先找 `lhs` 和 `rhs` 两个参数，再看 `.f_deduce_type` 调用了谁。这里交给 `DeduceTensorOpElementwiseBinaryType` 处理。两个 128 × 128 的 FP32 张量逐元素相加，结果仍是 128 × 128 的 FP32。把右边换成 64 × 128，第一维既不相等，也没有一边是 1，无法广播。此时该回头看两份输入的形状。

如果右边是标量，还要查同一文件里的 `tensor.adds`。添加新算子时，注册类型推导只是其中一步，还要确认后续 Pass 和后端有对应实现。参见[算子系统](../../dev/ir/05-operators.md)和[指令映射](cg-incore.md#指令映射)。

## 读写方向

假设调用前 `out` 全是 10，`a` 全是 2，`b` 全是 3。

**覆盖。** `out` 用 `pl.Out[pl.Tensor]`，在核组里写下面这一行。加法只需要两个输入，原来的 10 会被覆盖。

```python
out[:] = pl.add(a, b)  # 5
```

**累加。** 重新把 `out` 填成 10，改用 `pl.InOut[pl.Tensor]`，把核组里的那一行替换成下面这句。这次要先读出原来的 10。

```python
out[:] = pl.add(out, pl.add(a, b))  # 15
```

如果测试总用全零输出，覆盖和累加都得到 5，恰好把错误藏了起来。

函数的 `param_directions` 按参数位置记录这些约定。写入结果的任务和接着读取它的任务之间需要建立依赖。方向写错，后一个任务可能提前读取旧值。见[方向推导](../../dev/ir/08-param-directions.md)和[任务依赖](pass-deps.md)。

## 算子效应

函数有三个参数，里面可能调用了几十个算子。编译器怎么知道哪一个调用改过 `out`？以 [`tile.store` 的注册代码](../../../../src/ir/op/tile_ops/memory.cpp)为例，查 `.set_arg_effect(2, ...)`。下标从 0 开始，第 3 个参数恰好是 `output_tensor`。

| 这次调用做什么 | 对目标的效应 | 需要目标原值吗 |
| -------------- | ------------ | -------------- |
| 普通写回，覆盖指定区域 | `Write` | 不需要 |
| 原子累加 | `ReadWrite` | 需要 |
| 只从某块数据取值 | `Read` | 需要，不修改 |

普通写回即使只覆盖第 0 行，也没有读取其余行。**算子这一次写了多少，和整个函数是否需要保留旧数据，是两个问题。** 若调用方要求其余行保留原值，仍要从函数接口检查初始数据如何传入。排查漏掉的依赖时，先查写入算子的效应，再查函数参数方向，最后查任务间的依赖边。详见[算子效应及写入通道](../../dev/ir/10-operator-effects.md)。

---

[上一页 程序结构](ir-structure.md) · [架构图](../../index.md) · [下一页 结构比较](ir-compare.md)
