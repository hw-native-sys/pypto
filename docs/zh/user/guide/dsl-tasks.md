---
hide:
  - footer
---

# 任务编排与并行

两个 128 × 128 的张量相加后，一个任务要给结果加 1，另一个要给结果加 2。这两个任务能同时开始吗？可以，前提是加法已经完成，而且两份新结果各自有地方存放。

写程序时可以分三步想。先把能独立派发的一段计算圈出来，再找出它必须等待的结果，最后看一份工作能不能拆给多个核。

## `pl.at` 作用域

先看[加法示例](../../../../examples/basics/01_hello_world.py)里的一次派发。下面是同一计算的张量写法，`a`、`b` 是输入，`out` 是调用方提供的输出。

```python
import pypto.language as pl


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out
```

`@pl.jit` 定义编排入口，负责安排任务。`pl.at(level=pl.Level.CORE_GROUP)` 标出交给核组执行的部分。在这个入口中，编译器会把里面的加法提取成一个核函数（InCore），在原位置留下对它的调用。

想核对这个边界，给上面的函数准备三个 128 × 128 的 FP32 样本，分别打印 `add.specialize(a, b, out).as_python()` 和 `add.lower(a, b, out).as_python()`。在前一份里找 `pl.at`，在后一份里找提取出的函数和调用。若要在多个地方做同一种加法，也可以一开始就用 `@pl.jit.incore` 单独定义它。参见[作用域与放置](../language/04-scopes.md)和[提取核函数](../../dev/passes/10-outline_incore_scopes.md)。

**一个作用域放多少工作？** 如果两个步骤总是连续处理同一块数据，先放在一起。拆成两个任务就需要让第二个任务拿到中间结果，还多一次提交。若两个步骤可以分别交给不同的任务，先画出它们读写的数据，再决定是否拆分。

## 任务依赖

核函数是一段可以复用的代码。每派发它一次，就有一个具体任务。[向量计算示例](../../../../examples/orchestration/02_vector_dag.py)复用三个核函数，完成五个任务。下面摘出 `vector_dag` 中的五次调用，省略了为 `c`、`d`、`e`、`g` 分配独立空间的 `pl.create_tensor`。

```python
c = kernel_add_128(a, b, c)
d = kernel_add_scalar_128(c, 1.0, d)
e = kernel_add_scalar_128(c, 2.0, e)
g = kernel_mul_128(d, e, g)
f = kernel_add_128(g, c, f)
```

给 `a` 填 2，`b` 填 3。选一个位置，从上到下列出每次调用要等谁。

| 要计算的结果 | 要等哪份数据 | 这个位置的值 |
| ------------ | ------------ | ------------ |
| `c` | 输入 `a`、`b` 就绪 | 5 |
| `d` | `c` | 6 |
| `e` | `c` | 7 |
| `g` | `d` 和 `e` | 42 |
| `f` | `g` 和 `c` | 47 |

`d` 和 `e` 共享的 `c` 只用来读，所以两条分支可以重叠。若为了省空间让 `e` 覆盖 `d`，乘法就拿不到两份不同的结果了。要让运行时判断这些关系，先把参数的读写方向标对，尤其是需要旧值的 `pl.InOut`。

默认的自动跟踪会根据任务读写的缓冲区建立依赖。若先后关系无法从数据读写看出来，可以显式指定。下面是编排函数里的一个片段，假设两次操作分别写 `left` 和 `right`，外部要求第二次等待第一次完成。

```python
with pl.at(level=pl.Level.CORE_GROUP) as first:
    left[:] = pl.add(a, a)
with pl.at(level=pl.Level.CORE_GROUP, deps=[first]):
    right[:] = pl.add(b, b)
```

`first` 是任务 ID。正常的独立加法不需要这个等待，去掉 `deps=[first]` 才能给调度器留出并行的机会。详细规则见[自动依赖](../tasks/00-model.md)和[显式提交与等待](../tasks/02-submit.md)。

在配置好的[模拟器环境](../index.md)里运行 `python examples/orchestration/02_vector_dag.py`，脚本用 PyTorch 检查整个输出是否等于 47。结果正确只能说明数值通过检查。要判断两条分支实际上有没有重叠，看[任务时间线](../performance/00-swimlane.md)。

## SPMD 分片

现在把输入扩成 256 × 128。两个核都做同样的加法，区别只在于处理的行。单程序多数据（SPMD）让你写一份代码，每个执行块（block）拿到自己的编号。

下面是可以保存为 `.py` 文件运行的模拟器示例。特意让下半部分的输入与上半部分不同，便于发现两个 block 读到同一片数据的问题。

```python
import pypto.language as pl
import torch


@pl.jit
def spmd_add(
    a: pl.Tensor[[256, 128], pl.FP32],
    b: pl.Tensor[[256, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[256, 128], pl.FP32]],
):
    for i in pl.spmd(2):
        off = i * 128
        ta = pl.load(a, [off, 0], [128, 128])
        tb = pl.load(b, [off, 0], [128, 128])
        out = pl.store(pl.add(ta, tb), [off, 0], out)
    return out


a = torch.full((256, 128), 2.0, dtype=torch.float32)
a[128:] = 7.0
b = torch.full_like(a, 3.0)
out = torch.zeros_like(a)
compiled = spmd_add.compile(a, b, out)
compiled(a, b, out)
torch.testing.assert_close(out, a + b)
```

`i` 是 block 编号。编号 0 的起点为第 0 行，编号 1 的起点为第 128 行。两块分别写出 5 和 10。检查时先看第 127、128 行。若只改读取的起点，两个 block 仍然写回同一位置，结果可能互相覆盖。`pl.spmd(2)` 只给出分工数量，每个分片的地址由函数体决定。

这里的循环形式会自动提取核函数。如果已有独立的核函数，还可以用 [SPMD 派发形式](../language/04-scopes.md#spmd)。更多写法见 [JIT 分片测试](../../../../tests/ut/jit/test_spmd.py)。

## AIC 和 AIV 混合

调整目标，计算 `a @ b + bias`。矩阵核（AIC）擅长矩阵乘，向量核（AIV）负责给结果加上偏置。可以先把两步写成两个独立任务，再尝试让它们在同一个核组里交接数据。

[混合核示例](../../../../examples/kernels/09_mixed_kernel.py)使用 128 × 256 和 256 × 128 的 FP16 输入，偏置与输出都是 128 × 128 的 FP32 张量。下面摘出 `mixed_matmul_bias` 的计算区域，`M = 128`。

```python
with pl.at(
    level=pl.Level.CORE_GROUP,
    optimizations=[pl.cross_core_slot(slot_num=1)],
    name_hint="mixed_up_down",
):
    acc = pl.matmul(a, b, out_dtype=pl.FP32)
    for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
        half = pl.aiv_shard(acc)
        row = lane * (M // 2)
        out[row : row + M // 2, :] = pl.add(half, bias[row : row + M // 2, :])
```

`pl.matmul` 计算整块矩阵乘结果。`UP_DOWN` 沿行切开它，`pl.aiv_shard(acc)` 取得当前 AIV 对应的半块。第一条 AIV 处理第 0 至 63 行，第二条处理第 64 至 127 行。偏置和输出必须跟着选同样的行。这里给跨核传输留一个缓冲槽，为每个 AIV 自己的偏置和输出腾出空间。

```bash
python examples/kernels/09_mixed_kernel.py --mode staged
python examples/kernels/09_mixed_kernel.py --mode mixed
```

第一条把矩阵乘和加偏置拆开，第二条用混合核。两者都对照 `a.float() @ b.float() + bias` 做数值检查。若只有后半块出错，先查第二条 AIV 的 `row` 是否同时用于偏置和输出。若想按列切分，可以对照同一文件里的 `mixed_matmul_bias_lr` 和[混合核教程](../tutorials/03-mixed-kernel.md)。

---

[上一页 内存与搬运](dsl-memory.md) · [架构图](../../index.md) · [下一页 多卡编排](dsl-distributed.md)
