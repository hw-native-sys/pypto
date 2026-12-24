---
hide:
  - footer
---

# 内存与搬运

回到 [Tile 加法](dsl-data.md#tile-数据块)。输入是 128 行、128 列的 FP32 张量，每次处理 64 行。下面追踪第二块数据从哪儿来、算完放在哪儿。

第二轮开始时，`a` 和 `b` 仍然在全局内存（GM）里。两次 `pl.load` 把各自的后 64 行读进片上的向量缓冲区（Vec），`pl.add` 产生结果块，`pl.store` 将结果送回全局内存里的 `out`。最后的 `return out` 把输出传回上层。

**一块占多大？** 64 × 128 个 FP32 元素，每个 4 字节，一块就是 32 KiB。两块输入和一块输出若同时独占空间，需要 96 KiB。实际分配还要看对齐、临时数据和空间复用。遇到内存不足，先减小每块行数，再用[内存图](../tools/02-memory-map.md)看哪些块同时占着空间。

矩阵乘走另一条路径。可以先看[分块矩阵乘](../tutorials/02-matmul.md)，再看 [`pl.move` 能在哪些片上空间之间搬运](../language/03-memory.md)。`pl.load` 从全局内存取数据，`pl.move` 用于片上空间之间的搬运。

**总行数只有 130 怎么办？** 按 64 行分块，前两块占 128 行，最后只剩 2 行。要安排第三轮处理剩余两行，确保读取和写回都在有效范围内。使用固定大小的尾块时，区分分配大小和 `valid_shape` 指定的有效范围。若还要做规约，填充也要匹配算式。求和可以补零，但一行全是负数时，补零会改变最大值。参见[有效范围与填充示例](../../../../examples/kernels/06_dyn_valid_shape.py)和[行规约教程](../tutorials/01-reduction-softmax.md)。

写核函数前，可以用这几行普通 Python 先算一遍。每行依次打印起始行、有效行数、单个输入块的有效字节数。

```python
rows, cols = 130, 128
tile_rows = 64
bytes_per_element = 4

for start in range(0, rows, tile_rows):
    valid_rows = min(tile_rows, rows - start)
    valid_bytes = valid_rows * cols * bytes_per_element
    print(start, valid_rows, valid_bytes)
```

最后一行是 `128 2 1024`。所以第三轮从 `[128, 0]` 开始，有效范围为 `[2, 128]`。只需要读入 1 KiB 有效数据，即使为这个块预留了 32 KiB。试着把 `rows` 改成 128，第三轮应该消失。

## 算子目录

知道想算什么、还不知道函数名时，先从[按功能分类的算子目录](../ops/01-catalog.md)找。已经写出函数名但参数报错时，查你手上那种数据对应的签名。

| 想做什么 | 从哪一项开始查 | 下笔前检查 |
| -------- | -------------- | ---------- |
| 两张数组逐元素相加 | [`pl.tensor.add`](../../api/tensor.md) | 两个形状是否一致，或是否支持需要的广播 |
| 对已经读入的两个块做加法 | [`pl.tile.add`](../../api/tile.md) | 两个参数是否都已经是 Tile |
| 给数据块的每个元素加 3 | [`pl.add`](../../api/language.md) | `pl.add(ta, 3.0)` 的第二个参数是标量，按块加标量处理 |
| 想让一条指令只写部分通道 | [寄存器与掩码](dsl-parallel.md) | 当前硬件和计算区域是否支持寄存器操作 |

例如手里已有 `ta`，而 `b` 还是整张数组，先用相同的起点和大小取出 `tb`，再做 `pl.add(ta, tb)`。改函数名前先查两个实参的类型，往往就能定位混用 Tensor 和 Tile 的问题。

---

[上一页 Reg · SIMD 寄存器计算](dsl-parallel.md) · [架构图](../../index.md) · [下一页 SIMT 线程并行](dsl-simt.md)
