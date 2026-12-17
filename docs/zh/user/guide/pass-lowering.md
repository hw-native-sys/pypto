---
hide:
  - footer
---

# 提取核函数与算子降级

[张量加法](../02-quickstart.md)只有一个 `add` 函数。为什么编译后会多出一个函数？把[编译时保存的 IR](pass-common.md)停在 `OutlineIncoreScopes` 这一步，看 `with pl.at(level=pl.Level.CORE_GROUP):` 里面那一行去了哪里。

下面用简写表示变换前后的程序。`add_core` 是为方便阅读取的名字。

```text
Before
    add(a, b, out)
        CORE_GROUP
            out[:] = pl.add(a, b)

After
    add(a, b, out)
        add_core(a, b, out)

    add_core(a, b, out)
        out[:] = pl.add(a, b)
```

原来的 `add` 负责派发工作。编译器把区域里的计算提取成核函数，原处换成一次调用。`a`、`b` 和 `out` 都在区域外定义、区域内使用，所以要传进去。**这一步改变了谁来算，加法仍然作用于整个张量。**

如果已经用 `@pl.jit.incore` 定义了核函数，编译器会保留这条边界。找不到预期的新函数时，先检查加法在哪一种作用域里。参见[提取规则](../../dev/passes/10-outline_incore_scopes.md)和[处理不同函数类型的代码](../../../../src/ir/transforms/outline_incore_scopes_pass.cpp)。

## Tensor 转 Tile

两个输入都是 128 × 128 的 FP32 张量。核函数要读取哪些位置？结果写到哪里？`ConvertTensorToTileOps` 把这些细节补进去。把这一步两侧的 IR 简化成等价的 DSL，就能看到区别。

```python
# Before
out[:] = pl.add(a, b)

# After
x = pl.load(a, [0, 0], [128, 128])
y = pl.load(b, [0, 0], [128, 128])
z = pl.add(x, y)
pl.store(z, [0, 0], out)
```

`[0, 0]` 是起点，`[128, 128]` 是一次读取的范围。这里一个数据块（Tile）恰好装下整张输入。加法的两个参数从 Tensor 变成了 Tile，执行加法之前要读入，之后要写回。这种把高层操作展开成更具体操作的过程叫**降级**。

[第一个加法示例](../../../../examples/basics/01_hello_world.py)已经写出了这些步骤。看它的快照时，不必再找一对新加的读操作。若只在编排入口里看见一次调用，打开被调用的核函数再找。对照 [Tensor 到 Tile 的转换规则](../../dev/passes/13-convert_tensor_to_tile_ops.md)和[转换入口](../../../../src/ir/transforms/convert_tensor_to_tile_ops_pass.cpp)可以确认哪些函数会被处理。

## 矩阵分块

如果一块放不下呢？看[矩阵乘示例](../../../../examples/kernels/08_auto_tile_matmul.py)里的 `ddr_full_k` 和 `ddr_split_k`。它们都计算 `A @ B`，输出都是 256 × 256 的 FP32 矩阵。光这份结果就要 256 KiB，而示例所用 Ascend 910 的累加器空间 L0C 只有 128 KiB。

`AutoTileMatmulL0` 可以把输出按行和列切成小块。每算好一块就写回对应位置。还有一个决定要做，算这一块用到的两个输入，能不能一次放进矩阵核的输入缓冲区？

| 函数 | 两个输入的形状 | 在 IR 里找什么 |
| ---- | -------------- | -------------- |
| `ddr_full_k` | `[256, 32] @ [32, 256]` | 每块一次算完中间的 32 项 |
| `ddr_split_k` | `[256, 128] @ [128, 256]` | 沿中间维度 K 分段取数，累加到同一输出块 |

以输出左上角为例，切行或列改变的是这次写哪些位置。切 K 时，几次计算都在为同一个位置求和。检查 `AutoTileMatmulL0` 前后的快照，先跟踪写回偏移，再找累加循环，就能分清这两种切法。

这项优化针对支持的静态二维矩阵乘法。输入和累加结果都能放下时，原来的一次矩阵乘法可能直接保留。普通逐元素加法也不会经过这一步自动拆成多块。具体条件见[自动分块规则](../../dev/passes/20-auto_tile_matmul_l0.md)和[容量边界测试](../../../../tests/ut/ir/transforms/test_auto_tile_matmul_l0.py)。

---

[上一页 通用变换 · Pass Manager](pass-common.md) · [架构图](../../index.md) · [下一页 数据布局与核间协作](pass-layout.md)
