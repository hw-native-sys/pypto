---
hide:
  - footer
---

# MPMD 异构分工

要算 `out = a @ b + bias`，一个矩阵核和两个向量核怎么分工？矩阵核算乘积，两个向量核各给一半结果加上偏置。**同一个计算区域里，可以同时看到两种分工。** 矩阵核和向量核执行不同的程序，两个向量核则执行同一段程序，各自处理不同的数据。

## SPMD 与 MPMD

| 看哪一层 | 怎样分工 | 例子 |
| -------- | -------- | ---- |
| 单程序多数据（SPMD） | 多个执行块运行同一段程序，按编号选择数据 | [分块加法](dsl-tasks.md#spmd-分片)中，两个 block 分别处理前后 128 行 |
| 多程序多数据（MPMD） | 不同执行单元运行各自的程序，按分工处理数据 | 矩阵核算乘积，向量核读乘积和偏置并相加 |
| 单指令多线程（SIMT） | 在核内用线程编号选择元素，每个线程可以走自己的分支 | [按条件复制](dsl-parallel.md#simt-线程)时，32 个线程中只有前 13 个写回 |

MPMD 描述的是程序之间怎么分工。昇腾上的混合核是其中一种实现。下面的例子用 `pl.split_aiv` 给两个向量核分配数据，`lane` 取 0 或 1。这个编号指向一个向量核，和 SIMT 线程块里的线程编号用途不同。

## 核间分工

打开[混合核示例](../../../../examples/kernels/09_mixed_kernel.py)。`staged_matmul_bias` 用两个 `pl.at` 区域先做矩阵乘，再给结果加偏置。`mixed_matmul_bias_lr` 把这两步写在同一个区域里。下面摘出它的计算部分，输出一共有 `N = 128` 列。

```python
with pl.at(
    level=pl.Level.CORE_GROUP,
    optimizations=[pl.cross_core_slot(slot_num=1)],
    name_hint="mixed_left_right",
):
    acc = pl.matmul(a, b, out_dtype=pl.FP32)
    for lane in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
        half = pl.aiv_shard(acc)
        col = lane * (N // 2)
        out[:, col : col + N // 2] = pl.add(half, bias[:, col : col + N // 2])
```

矩阵核（AIC）把 128 × 256 的 `a` 和 256 × 128 的 `b` 相乘，得到 128 × 128 的 `acc`。向量核（AIV）各自取 64 列，加上对应的偏置，再写回对应的输出列。编译器会把这一个区域[拆成 AIC 和 AIV 两个函数](../../dev/passes/26-expand_mixed_kernel.md)。两个 AIV 共用后一个函数。

## 数据交接

跟着第 64 列看一次交接，列号从 0 开始。`LEFT_RIGHT` 指定按列切分，`pl.aiv_shard(acc)` 让每个 AIV 取到自己负责的半块。

| `lane` | 收到的乘积列 | 读取的偏置和写回的位置 |
| ------ | ------------ | ---------------------- |
| 0 | 第 0 至 63 列 | `bias[:, 0:64]` → `out[:, 0:64]` |
| 1 | 第 64 至 127 列 | `bias[:, 64:128]` → `out[:, 64:128]` |

第 64 列是第二个 AIV 收到的**局部第 0 列**。假设 `acc[0, 64]` 是 5，`bias[0, 64]` 是 3，那么 `out[0, 64]` 就该是 8。若左半边正确、右半边错误，先查第二个 AIV 是否把 `col = 64` 同时用在了偏置和输出上。若改成按行分，偏置和输出也要一起改成按行切片。

按[环境准备](../index.md)配置好 A2/A3 模拟器后，在仓库根目录分别运行分阶段、按行拆分和按列拆分三个版本。

```bash
python examples/kernels/09_mixed_kernel.py --mode staged
python examples/kernels/09_mixed_kernel.py --mode mixed
python examples/kernels/09_mixed_kernel.py --mode left_right
```

每次运行都会用 `torch.allclose` 对照 `a.float() @ b.float() + bias` 检查整个输出，验证通过后打印 `OK`。三种写法的分工不同，计算结果应在允许的浮点误差内一致。要继续追踪一次任务如何调用这些函数，可以看[执行模型](../execution-models.md)。

---

[上一页 任务编排与并行](dsl-tasks.md) · [架构图](../../index.md) · [下一页 多卡编排](dsl-distributed.md)
