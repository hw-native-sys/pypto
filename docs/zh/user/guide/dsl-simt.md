---
hide:
  - footer
---

# SIMT 线程并行

**256 个线程要复制 257 个元素，最后一个谁来搬？** 在[带行跨度的拷贝示例](../../../../examples/a5/04_simt_strided_copy.py)里，线程 0 会再跑一轮，接手最后一个元素。所有线程执行同一段代码，各自计算读写地址、判断何时停止。这种方式叫单指令多线程（SIMT）。

## 线程索引

在昇腾 950（A5）的向量核（AIV）上，每次调用 AIV 函数时，一个 `pl.simt_scope` 执行一个线程块。把它写在显式声明的 `@pl.jit.aiv` 函数里。线程块的三个维度 `(X, Y, Z)` 必须是编译时已知的正整数，每一维和三维的乘积都[不能超过 2,048](../../../../src/backend/ascend/ascend_simt_spec.cpp)。要把工作分给多个核，可以在外层用 [SPMD 分片](dsl-tasks.md#spmd-分片)。

下面摘出 `strided_copy_kernel` 的主体，省略了记录线程标记的代码。源视图和目标视图都有 8 行、256 列。调用方传入 `valid`，表示按行从头数，一共要复制多少个元素。

```python
with pl.simt_scope(dims=(X, Y, Z)):
    x = pl.simt.thread_idx(pl.simt.Axis.X)
    y = pl.simt.thread_idx(pl.simt.Axis.Y)
    z = pl.simt.thread_idx(pl.simt.Axis.Z)
    nx = pl.simt.block_dim(pl.simt.Axis.X)
    ny = pl.simt.block_dim(pl.simt.Axis.Y)
    nz = pl.simt.block_dim(pl.simt.Axis.Z)
    linear = x + nx * (y + ny * z)
    threads = nx * ny * nz
    for i in pl.range(linear, valid, threads):
        row = i // 256
        col = i % 256
        value = pl.simt.load(src, (row, col))
        pl.simt.store(dst, (row, col), value)
```

`thread_idx` 读出当前线程的坐标，`block_dim` 读出每个方向的长度。默认的 `(8, 4, 8)` 中，X 方向的编号变化最快。坐标 `(0, 1, 0)` 对应编号 8，`(7, 3, 7)` 对应编号 255。每轮循环只读一个数，再把它写进目标视图的相同位置。

## 步长与边界

取 `valid=257`，循环处理到下标 256 为止。下表中的行、列和线程编号都从 0 开始。

| 线程编号 | 复制的下标 | 视图中的位置（行，列） |
| -------- | ---------- | ---------------------- |
| 0 | 0、256 | (0, 0)、(1, 0) |
| 1 | 1 | (0, 1) |
| 255 | 255 | (0, 255) |

**这里有两个数碰巧都是 256。** 循环步长取线程总数，算行号和列号用的是视图宽度。把线程块改成 `(8, 4, 4)`，步长变成 128。线程 0 这次要复制下标 0、128 和 256，最后一个仍然在第二行开头。

原始张量的行跨度也各不相同。源视图从原张量的 `src[1, 7]` 开始，目标视图从 `dst[2, 11]` 开始。因此，视图中的 `(1, 0)` 会把 `src[2, 7]` 复制到 `dst[3, 11]`。视图已经包含起点偏移，在核函数里再加一次就会读写错位。

## 编译与验证

准备好 [A5 工具链](../01-installation.md)后，从仓库根目录执行以下命令。第一条只编译。后两条需要已分配的 A5 设备，请把 0 换成实际设备编号。

```bash
python examples/a5/04_simt_strided_copy.py --valid 257
python examples/a5/04_simt_strided_copy.py --valid 257 --device 0
python examples/a5/04_simt_strided_copy.py --dims 8 4 4 --valid 257 --device 0
```

脚本将整个目标张量与 CPU 参考结果比较，还检查源张量和线程标记。两次执行时，部分位置由不同线程负责，复制出的数值应当相同。按脚本的默认输入，`dst[3, 11]` 应变成 145.75，紧挨着的 `dst[3, 12]` 应保留原值 -777。为了保留未写位置的旧值，目标参数声明为 `pl.InOut`。

在设备上再试试 `--valid 0` 和 `--valid 2048`。前者应让所有数据保持原样，后者应填满整个 8 × 256 的视图，同时保留视图外的数据。这里的上限由视图大小决定。涉及线程同步或多个线程更新同一位置时，可查阅 [SIMT 手册](../language/08-simt-scope.md)。

---

[上一页 内存与搬运](dsl-memory.md) · [架构图](../../index.md) · [下一页 任务编排与并行](dsl-tasks.md)
