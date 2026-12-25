---
hide:
  - footer
---

# 多卡编排

两张卡各有一份数据。要是每张卡只给自己的数据加上卡的编号，安排两次本地计算就够了。要是每张卡都需要两份数据的和，就得让它们交换数据。**先确定每张卡要交出什么结果，再决定需不需要通信。**

## 给两张卡分配工作

先给每个参与者一个从 0 开始的编号，叫作 **rank**。假设选了物理设备 4 和 5，配置是 `DistributedConfig(device_ids=[4, 5])`。rank 0 对应设备 4，rank 1 对应设备 5。代码里的 `device=r` 填 rank，实际设备由配置决定。

[第一个双卡程序](../../../../examples/distributed/01_hello_rank.py)把两个 8 × 8 的输入叠成形状为 `[2, 8, 8]` 的张量。第一个维度用来选 rank。下面摘出主机入口，文件中已经定义了 `per_rank` 和核函数 `add_rank`。

```python
import pypto.language as pl
import pypto.language.distributed as pld

N_RANKS = 2
ROWS = 8
COLS = 8


@pl.jit.host
def hello_rank(
    x: pl.Tensor[[N_RANKS, ROWS, COLS], pl.FP32],
    y: pl.Out[pl.Tensor[[N_RANKS, ROWS, COLS], pl.FP32]],
):
    for r in pl.range(pld.world_size()):
        per_rank(x[r], y[r], r, device=r)
```

循环体里的 `r` 用了四次。`x[r]` 选输入，`y[r]` 选输出，第三个实参把编号当作数值传给计算，`device=r` 则选择在哪个设备上执行。

| 读哪一层代码 | 这一层做什么 | 传到下一层的内容 |
| ------------ | ------------ | ---------------- |
| 主机入口 `@pl.jit.host` | 遍历 `pld.world_size()` 个 rank | 对应的输入和输出切片，加上编号 |
| 每张卡的 `@pl.jit` | 安排本卡要执行的任务 | 给 `add_rank` 传入两个 8 × 8 张量和一个整数 |
| 核函数 `@pl.jit.incore` | 将编号转为 FP32，给每个元素加上它 | 结果写入本卡对应的输出切片 |

在能运行分布式程序的 A2/A3 模拟器环境里，从仓库根目录执行下面的命令。第一条只检查编译，第二条会执行并核对结果。

```bash
python examples/distributed/01_hello_rank.py -p a2a3sim -d 0,1 --compile-only
python examples/distributed/01_hello_rank.py -p a2a3sim -d 0,1
```

输入由脚本随机生成。检查的是 `y[0] = x[0]` 和 `y[1] = x[1] + 1`。假设两份输入的左上角恰好是 2 和 3，输出的左上角就分别是 2 和 4。脚本比较全部元素，验证通过后才打印 `OK`。

**常见错误是只改了设备列表。** 这个例子把 rank 数写成了 2，张量的首维和设备列表必须对应。想支持可变数量的设备，参见[动态 rank 数量](../distributed/12-dynamic_rank_count.md)。想跟着一次调用看三层函数怎样配合，参见[三层编程模型](../distributed/07-programming_model.md)和[分布式执行](../distributed/03-execution.md)。

## 集合通信

现在改成两张卡都需要全局结果。若 rank 0 在某个位置有 2，rank 1 有 3，求和后两张卡在该位置都要得到 5。这样的操作叫 **AllReduce**。先按结果要放在哪里选操作。

| 想得到的结果 | 选哪一个 | 两个 rank 上的例子 |
| ------------ | -------- | ------------------ |
| 每张卡都拿到同一份源数据 | [Broadcast](../distributed/17-broadcast.md) | 从 rank 0 广播 2，双方都得到 2 |
| 每张卡都拿到所有分片 | [AllGather](../distributed/18-allgather.md) | 双方都得到按 rank 排列的 `[2, 3]` |
| 每张卡都拿到完整的规约结果 | [AllReduce](../distributed/16-allreduce_reveal.md) | 双方都得到 `2 + 3 = 5` |
| 先规约，每张卡只保留自己的一段 | [ReduceScatter](../distributed/19-reduce_scatter.md) | 输入为 `[2, 4]` 和 `[3, 6]`，求和后两端分别拿 5 和 10 |
| 给不同的接收方发送不同分片 | [AllToAll](../distributed/20-all_to_all.md) | 输入仍是上面两行，两端分别拿到 `[2, 3]` 和 `[4, 6]` |

### 一次 AllReduce 怎么读写？

[内置 AllReduce 示例](../../../../examples/distributed/11_allreduce_reveal.py)让每张卡处理一行 64 个 FP32 数。主机先分配两块通信窗口。`data` 是各张卡用来交换数值的区域，`signal` 用来协调进度。下面把 `reduce_step` 中的模式固定为 `mesh`，保留核内的读写过程。

```python
local = pl.load(x, [0, 0], [1, SIZE])
data = pl.store(local, [0, 0], data)
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="mesh")
recv = pl.load(data, [0, 0], [1, SIZE])
pl.store(recv, [0, 0], y)
```

1. 把本卡输入 `x` 放进数据窗口。只把它读到本地 Tile，其他 rank 还看不到它。
2. 各 rank 执行同一种求和。调用结束后，`data` 里已经是规约结果。
3. 从窗口再读一次，写入 `y`。若误把第一步的 `local` 写回，得到的仍是本卡的原始输入。

这个核内版本在两个 rank 上使用形状为 `[2, 1]` 的 INT32 信号窗口。切到 `ring` 模式时，示例的构造函数同时改变了信号布局。主机、单卡编排和核内三种位置的信号要求各有区别，改模式前对照[集合通信约束](../distributed/01-collectives.md)和[窗口用法](../distributed/08-window_buffer.md)。

```bash
python examples/distributed/11_allreduce_reveal.py -p a2a3sim -d 0,1 --mode mesh
python examples/distributed/11_allreduce_reveal.py -p a2a3sim -d 0,1 --mode ring
```

两次运行都应按各自输入的 `x.sum(dim=0)` 核对每个 rank，允许浮点累加顺序带来的微小偏差。若运行一直在等待，先确认每个 rank 都按相同顺序进入同一组集合通信，再核对信号窗口的形状与初始化。更多排查方法见[分布式调试](../distributed/04-debugging.md)和 [`allreduce` 的参数检查](../../../../python/pypto/language/distributed/op/tensor_ops.py)。

---

[上一页 MPMD 异构分工](dsl-mpmd.md) · [架构图](../../index.md) · [下一页 IR · 中间表示](ir.md)
