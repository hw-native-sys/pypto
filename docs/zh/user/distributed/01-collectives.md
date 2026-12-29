# 集合通信

本页介绍六种内置集合通信及算法选择。所有集合通信在各 rank 间**同步执行**——
每个 rank 必须以相同形状的 signal tensor 调用同一集合通信，否则程序会挂起
或静默数据损坏。

在 HOST 编排中，每次阻塞式 `pld.tensor.*` 集合通信都以一个 Group 提交给所有参与的
worker。即使某个 rank 的输入较晚就绪，各 rank 的派发顺序仍然一致。两个独立的集合通信
可以任意一个先执行，共享通信域本身不会建立依赖。跨轮次的顺序要求见
[异步派发](03-execution.md)。

> **说明：** 以下代码块均为示意性片段——每段仅展示该集合通信相关的原语调用，
> 省略了 `my_rank`/`nranks` 推导、buffer 分配、输入数据搬入等设置代码，并非
> 可直接运行的程序。可运行版本见下方"可运行示例"一节。

## AllReduce

每个 rank 提交其本地数据；每个 rank 接收规约结果（`op=` 选择 `Sum`、`Max`、
`Min` 或 `Prod`）。

```python
# Host 编排器——最简形式（编译器合成 signal）。
data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)  # mesh 模式，就地

# InCore kernel——显式 signal。
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="mesh")
data = pld.tensor.allreduce(data, ring_signal, op=pld.ReduceOp.Sum, mode="ring")

# Host 编排器——把一次调用分摊到每个 rank 的 4 个 AIV 核上。
data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum, core_num=4)
```

### Mesh 模式

- 每步 O(N) 远程流量——每个 rank 读取所有对端
- 一次就绪屏障，每个分块再执行一次读完成屏障，每个 block 使用独立信号槽
- 支持 `pl.dynamic("NR")`
- 最适合小消息和低延迟

### Ring 模式

- 2(P-1) 步：reduce-scatter + allgather
- 每步 O(N/P) 远程流量。HOST 和 CHIP 内核向右邻居推送数据。
- InCore 信号形状为 `[2 × (NR − 1), NR]`，HOST 信号形状为 `[2 × (NR − 1) + 1, NR*S]`
- InCore 使用静态 rank 数时可以用工厂函数。外层 Python 函数接收 `nr`/`size`，
  推导出 `total_rounds = 2 * (nr - 1)`，并在自己的函数体内定义程序，使
  `[total_rounds, nr]` 成为编译期常量。
- 两种装饰器系列都支持这一模式。`@pl.program` / `@pl.function` 会在装饰时
  捕获*定义处*帧的局部变量；`@pl.jit` 系列则会把闭包常量折叠进它重新生成
  的源码，因此在 HOST 编排体内引用的工厂常量同样能够解析。类形式的写法参见
  下方"可运行示例"一节中的
  `collectives/test_l3_tensor_allreduce_ring_intrinsic.py`。
- 最适合大消息（>16 KiB）和高带宽

| 方面 | Mesh | Ring |
| ---- | ---- | ---- |
| 每步远程流量 | O(N) | O(N/P) |
| 屏障轮次 | 就绪后每个分块做读完成同步 | 2(P-1) |
| 最适合 | 小消息，低延迟 | 大消息，高带宽 |

当负载超过约 16 KiB 且 mesh 带宽达到平台期时，可尝试 `mode="ring"`。

### 多核（`core_num`）

对于 HOST 和 CHIP 的 mesh、ring 模式，`core_num` 指定**每个 rank**
使用多少个 AIV block，最多支持 16 个 rank。所有 block 同步启动，按轮转方式分配连续的分块（tile）。
每个 tile 默认处理 256 个元素。在 Ascend 910（A2/A3）上，若逻辑张量大小在编译期已知、
总量至少为 64 KiB 且平均每个 block 至少分到 16 KiB，HOST mesh 的 FP32 `Sum` 会将
每个 tile 的元素数增至 4,096。ring 和 CHIP 仍保持 256 个元素。

在 CHIP 编排（`@pl.jit`）中，集合通信作为一个任务插入已有流水线的生产者和消费者之间。
数据和信号窗口都必须完整且连续。

```python
# HOST or CHIP orchestration with separate data and INT32 signal windows.
# With NR ranks, allocate signal as [NR, 4] or wider.
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)

# Alternatively, FP32 ring with 4 ranks and a [7, 16] INT32 ring_signal.
data = pld.tensor.allreduce(data, ring_signal, mode="ring", core_num=4)
```

- 核数可用 Python `int`（默认 `1`）。CHIP 的两种模式也可将运行时参数
  `width: pl.Scalar[pl.INT16]` 传给 `core_num=width`。所有 rank 取值必须一致。
  显式转换时须确保数值在 INT16 范围内。编译器拒绝非正常量，包括常量折叠的结果。
  仅在运行时得到非正核数时跳过操作，各 rank 的输入保持不变。
  核数不能超过设备的 AIV 核数。请按计划使用的最大核数静态预留信号槽。
- mesh 传入初始化为零、形状为 `[NR, S]` 的 INT32 信号，常量 `S >= core_num`。
  单 block 也可以用 `[NR]`。按序调用时可复用信号。只有 HOST mesh 可以省略信号，包括循环内的调用。
- HOST 和 CHIP ring 传入初始化为零、形状为 `[2*(NR-1)+1, NR*S]` 的 INT32 信号，
  其中 `2 <= NR <= 16` 且 `S >= core_num`。每个 block 在每行使用独立的 `NR` 列。
  CHIP 要求 ring 信号形状静态已知。信号行数不足会使本次执行失败。HOST 两种模式都要求静态核数。
- InCore 要求 `core_num=1`。在多 block 的 `pl.spmd` 中调用
  InCore 集合通信会让每个 block 重复执行整个通信操作，因此编译器会拒绝这种写法。

完整 CHIP 示例见 `tests/st/distributed/collectives/test_l2_tensor_allreduce.py`。

### 变更

`target: InOut` — 数据既被读取（作为规约输入）又被写入（作为规约结果）。所有 rank
必须传入形状相同的 `target` tensor。

### 支持的 ReduceOp

三条路径的 mesh 和 InCore ring 均支持 FP16 和 FP32 的 `Sum`、`Max`、`Min` 和
`Prod`。HOST 和 CHIP ring 仅支持 FP32 `Sum`。所有 rank 必须使用相同的归约运算和模式。

## Barrier

跨 rank 屏障——阻塞直到所有 rank 到达。

```python
# signal: pld.DistributedTensor[[NR, 1], pl.INT32]，新分配的。
signal = pld.tensor.barrier(signal)
```

在 signal 上使用自清理信用屏障（`AtomicAdd(+1)` / `Ge(1)` 并带重置尾声），
因此同一个 signal buffer 可在连续调用间复用。

## Broadcast

将 root rank 的数据广播到所有 rank。

```python
# Root 在调用前写入数据。
if my_rank == ROOT_RANK:
    data = pl.store(local, [0, 0], data)
data = pld.tensor.broadcast(data, signal, root=ROOT_RANK)
# 调用后每个 rank 的 data[0, 0:SIZE] 都持有 root 的数据。
```

Root 必须在调用前写入数据；非 root rank 的输入槽位会被忽略。调用结束后，
每个 rank 都持有 root 的数据。
HOST FP32 Broadcast 与 HOST mesh 的 FP32 `Sum` 采用相同的分块规则，
按单个 rank 上的整个逻辑张量计算数据量。

## AllGather

推式 all-gather——每个 rank 推送自己的本地分片，每个 rank 都收到完整的
汇总矩阵。

```python
# Stage buffer：本 rank 的 [1, SIZE] 分片（推送源）。
stage_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
stage = pld.window(stage_buf, [1, SIZE], dtype=pl.FP32)
stage = pl.store(local_input, [0, 0], stage)

# 结果 buffer：汇总后的 [NR, SIZE]（推送目标）。
data_buf = pld.alloc_window_buffer(NR * SIZE * pl.FP32.get_byte())
data = pld.window(data_buf, [NR, SIZE], dtype=pl.FP32)
sig_buf = pld.alloc_window_buffer(NR * pl.INT32.get_byte())
sig = pld.window(sig_buf, [NR], dtype=pl.INT32)

data = pld.tensor.allgather(stage, data, sig)
# 调用后 data[src, :] 持有 rank src 的分片，对所有 src 均成立。
```

`local_data` 和 `target` **必须是不同的** window buffer。stage buffer 是
每个 rank 的推送源；target buffer 接收汇总后的 `[NR, SIZE]` 结果。

## ReduceScatter

Reduce-scatter：每个 rank 写入全部 NR 个分片，接收自己的规约结果分片。

```python
# One HOST block can use [NR]. For multiple blocks use [NR, core_num] or wider.
sig_buf = pld.alloc_window_buffer(NR * pl.INT32.get_byte())
sig = pld.window(sig_buf, [NR], dtype=pl.INT32)

# 将全部 NR 个分片写入 data[NR, SIZE]。
for j in pl.range(nranks):
    data = pl.store(chunk_j, [j, 0], data)
data = pld.tensor.reduce_scatter(data, sig, op=pld.ReduceOp.Sum)
# data[my_rank, 0:SIZE] 持有本 rank 的规约结果分片。
```

HOST FP32 ReduceScatter 的 `Sum` 按**一行输出**的数据量判断是否达到同一阈值。
例如，在 Ascend 910 上启动 4 个 block 时，形状为 `[2, 8192]` 的 FP32 视图共占
64 KiB，每行只有 32 KiB。此时 Broadcast 每个 tile 处理 4,096 个元素，
ReduceScatter 每个 tile 处理 256 个元素。

## AllToAll

个性化 all-to-all 交换——每个 rank 向每个对端发送一个专属分片，并从每个
对端接收一个专属分片。

```python
# Stage buffer：推送源，[NR, SIZE]，每行是发往对应目标的分片。
stage_buf = pld.alloc_window_buffer(NR * SIZE * pl.FP32.get_byte())
stage = pld.window(stage_buf, [NR, SIZE], dtype=pl.FP32)
for dest in pl.range(nranks):
    stage = pl.store(chunk_for_dest, [dest, 0], stage)

# 结果 buffer：推送目标，[NR, SIZE]。
data_buf = pld.alloc_window_buffer(NR * SIZE * pl.FP32.get_byte())
data = pld.window(data_buf, [NR, SIZE], dtype=pl.FP32)
sig_buf = pld.alloc_window_buffer(NR * pl.INT32.get_byte())
sig = pld.window(sig_buf, [NR], dtype=pl.INT32)

data = pld.tensor.all_to_all(stage, data, sig)
# data[src, :] 持有从 rank src 收到的分片。
```

### 在 CHIP 编排中调用

可以在 `@pl.jit` 中直接调用 `pld.tensor.all_to_all`。HOST 为每个 rank 提交一次 CHIP 编排，
其中交换占一个 AIV 任务。下面的 `stage_step` 和 `consume_step` 是 `@pl.jit.incore` 函数。

```python
@pl.jit
def chip_pipeline(
    inp: pl.Tensor[[NR, SIZE], pl.FP32],
    stage: pl.InOut[pld.DistributedTensor[[NR, SIZE], pl.FP32]],
    target: pl.InOut[pld.DistributedTensor[[NR, SIZE], pl.FP32]],
    signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
    out: pl.Out[pl.Tensor[[NR, SIZE], pl.FP32]],
) -> None:
    stage = stage_step(inp, stage)
    target = pld.tensor.all_to_all(stage, target, signal)
    consume_step(target, out)
```

input、target 和 signal 必须使用相互独立的缓冲区。CHIP 的输入可以是本地张量或窗口，
HOST 则要求输入为窗口。两条通路均使用形状为 `[NR, SIZE]` 的连续 FP32 输入和同形状的
目标窗口，INT32 信号窗口形状为 `[NR]` 或 `[NR, 1]`。通信域应包含 `NR` 个参与者（1–16），
target 和 signal 的 rank 顺序须一致。完整编排见
`tests/st/distributed/collectives/test_l2_tensor_all_to_all.py`。

## 选择 AllReduce 调用位置

| 调用位置 | 降级 Pass | mesh 信号 | ring 信号 | 使用场景 |
| -------- | --------- | --------- | --------- | -------- |
| InCore（`@pl.jit.incore`） | `LowerCompositeOps` | `[NR, 1]` | `[2*(NR-1), NR]` | 在单个 block 内融合通信和计算 |
| CHIP（`@pl.jit`） | `LowerL2TensorCollectives` | 显式传入，每个 block 一个信号槽 | `[2*(NR-1)+1, NR*S]` | 在设备端流水线内调度多核任务 |
| HOST（`@pl.jit.host`） | `LowerHostTensorCollectives` | 显式传入或编译器合成 | `[2*(NR-1)+1, NR*S]` | 在主机端跨设备下发集合通信 |

自定义协议可以在 InCore 中用 `notify`、`wait` 和 `remote_load` 编写循环。
下文的教程对比了手写循环和内置算子。

## 可运行示例

上面每种集合通信在 `tests/st/distributed/` 下都有可运行的对应测试
（以下路径均相对该目录）。[教程](05-tutorials.md)页面是面向用户的对应内容——
先手工构建每种集合通信，再揭示内置原语：

| 集合通信 | 教程步骤 | 先手工？ |
| -------- | -------- | -------- |
| barrier | [09-barrier](09-barrier.md) | 是（步骤 04，然后揭示） |
| allreduce | [13-allreduce_mesh](13-allreduce_mesh.md) · [14-allreduce_two_phase](14-allreduce_two_phase.md) · [15-allreduce_ring](15-allreduce_ring.md) · [16-allreduce_reveal](16-allreduce_reveal.md) | 是（步骤 08–11） |
| broadcast | [17-broadcast](17-broadcast.md) | 是（步骤 12，然后揭示） |
| allgather | [18-allgather](18-allgather.md) | 是（步骤 13，然后揭示） |
| reduce_scatter | [19-reduce_scatter](19-reduce_scatter.md) | 是（步骤 14，然后揭示） |
| all_to_all | [20-all_to_all](20-all_to_all.md) | 是（步骤 15，然后揭示） |

| 集合通信 | InCore 手写 | InCore 组合调用 | HOST 内置 |
| -------- | ----------- | --------------- | --------- |
| allreduce | `collectives/test_l3_allreduce.py` | `collectives/test_l3_tensor_allreduce_intrinsic.py` | `test_l3_host_tensor_allreduce.py` |
| allreduce（ring） | `collectives/test_l3_allreduce_ring.py` | `collectives/test_l3_tensor_allreduce_ring_intrinsic.py` | `test_l3_host_tensor_allreduce_ring.py` |
| barrier | — | `collectives/test_l3_tensor_barrier_intrinsic.py` | `test_l3_host_tensor_barrier.py` |
| broadcast | `collectives/test_l3_broadcast.py` | `collectives/test_l3_tensor_broadcast_intrinsic.py` | `test_l3_host_tensor_broadcast.py` |
| allgather | `collectives/test_l3_allgather.py` | `collectives/test_l3_tensor_allgather_intrinsic.py` | `test_l3_host_tensor_allgather.py` |
| reduce_scatter | `collectives/test_l3_reduce_scatter.py` | `collectives/test_l3_tensor_reduce_scatter_intrinsic.py`、`collectives/test_l3_tensor_reduce_scatter_chunked.py`、`collectives/test_l3_tensor_reduce_scatter_runtime_size.py` | `test_l3_host_tensor_reduce_scatter.py` |
| all_to_all | `collectives/test_l3_all_to_all.py` | `collectives/test_l3_tensor_all_to_all_intrinsic.py` | `test_l3_host_tensor_all_to_all.py` |

## 相关链接

- [00-model](00-model.md) — 快速开始和模型词汇
- [02-primitives](02-primitives.md) — 集合通信的底层基础
- [04-debugging](04-debugging.md) — 常见故障模式
