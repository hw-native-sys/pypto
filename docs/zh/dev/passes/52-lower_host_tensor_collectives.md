# LowerHostTensorCollectives Pass

## 概览

`LowerHostTensorCollectives` 将 host orchestrator 中的
`pld.tensor.allreduce`、`pld.tensor.barrier`、`pld.tensor.broadcast`、
`pld.tensor.reduce_scatter`、`pld.tensor.allgather`、
`pld.tensor.all_to_all` 和 `pld.tensor.all_to_all_v` 改写为对编译器生成的 HOST SPMD 包装函数的调用。
它在 [`MaterializeCommDomainScopes`](42-materialize_comm_domain_scopes.md) 之后运行，
因此 window 绑定的 data tensor 和用户显式传入或编译器合成的 signal tensor 已经带有
`WindowBuffer` 反向引用，并属于推断出的通信域。

该 pass 不修改非 host 函数。InCore allreduce 仍然走
[`LowerCompositeOps`](15-lower_composite_ops.md)。

## Pipeline 位置

```text
... -> ExpandManualPhaseFence -> LowerHostTensorCollectives -> MaterializeDistTensorCtx -> Simplify -> LegalizeGraphBoundary -> MaterializeRuntimeScopes
```

最终的 `Simplify` 位于本 pass 之后，用于继续折叠生成的循环边界或常量表达式，
随后再插入 runtime scopes。

## 行为

对于 host orchestrator 中的调用：

```python
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)
data = pld.tensor.allreduce(data, ring_signal, op=pld.ReduceOp.Sum, mode="ring", core_num=4)
signal = pld.tensor.barrier(signal)
data = pld.tensor.broadcast(data, signal, root=0)
data = pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
data = pld.tensor.allgather(stage, data, signal)
data = pld.tensor.all_to_all(stage, data, signal)
data = pld.tensor.all_to_all_v(input, target, signal, send_counts, recv_counts)
```

`pld.tensor.allreduce` 根据 `mode` kwarg 进行分发：默认 `mode="mesh"` 会 lower 到
`builtin.tensor.allreduce`，而 `mode="ring"` 会 lower 到
`builtin.tensor.allreduce_ring`。其他取值将作为用户错误被拒绝。

对于 `allgather` / `all_to_all` / `all_to_all_v`，`stage`/`input`（TPUT 源）
与 `data`/`target`（结果）必须是两个不同的 window。`allgather` 的 `stage`
只保存本 rank 的单个分片，形状为 `[1, SIZE]`；`all_to_all` 的 `stage` 每行
携带一个按目的地划分的分片，形状为 `[NR, SIZE]`；`all_to_all_v` 的 `input`
每个目的地携带一个 `MAX_RECV` 行容量块，形状为 `[NR*MAX_RECV, SIZE]`。
`all_to_all` / `all_to_all_v` 两种情况下 `data`/`target` 都是 peer 推入的
结果窗口。`all_to_all_v` 还额外要求 `send_counts`（在这一层是窗口绑定的；
对端只会从中拉取自己所需的那一个字，`[NR]` INT32 向量就是该缓冲区需要的全部
内容）和
`recv_counts`（窗口绑定，由内核填充）——五个窗口参数可以位于不同的
`CommDomainScopeStmt` 中，但分配必须
两两互不相同（任意一对发生别名都是跨进程竞争，无论是 data 与 data、
data 与 control，还是 control 与 control 之间）。

本 pass 直接构造[提取后的 HOST SPMD 形式](11-outline_cluster_scopes.md#host-spmd-下发)。
外层调用携带窗口实参、读写方向和 data 或 target 所在通信域的有序 worker 列表。
barrier 使用 signal 所在的域。静态子组保留实际 worker ID。编译器生成的集合通信调用
用空的 `workers` 列表表示运行时的 `range(world_size)`。用户编写的 `pld.spmd`
仍需指定非空静态 worker 列表。

每个 `FunctionType.Spmd` 包装函数都带有 `dispatch_level="HOST"`，内部只有一次
`builtin.tensor.*` 调用。包装函数将只读张量排在可写张量之前，再按内核的参数顺序传给
builtin。原地写入后，调用方仍可使用原窗口句柄。通用 HOST SPMD 代码生成器组装一份
`GroupTaskArgs`，调用一次 `orch.submit_next_level_group`。builtin 决定 CHIP 入口模板
和标量布局。通信上下文按内核中远端操作数的顺序传递，共享同一个域的操作数各占一个槽位。

Simpler 将整个 Group 作为一个依赖节点调度。例如 rank 0 还在等待集合通信 A
的输入，而独立的集合通信 B 已经就绪。如果 B 先下发，所有参与的 rank 都先执行 B，
避免一张卡先进入 A、另一张卡先进入 B 而互相等待。阻塞式 builtin 因此具有一致的
派发顺序，无需各卡同时进入 kernel。

每个生成的 builtin call 携带来源 `pld.tensor.*` 调用中 collective 特定的
参数和 kwarg 属性。窗口绑定的 INOUT tensor 原样传递；标量 kwarg 值
（`op`、`root`、`dtype`，以及 allreduce、broadcast、reduce_scatter 的 `core_num`）转发给 builtin。
`all_to_all_v` 的 `MAX_RECV` 不是 lowering 时的属性：HOST 内核在入口把它推导为
`target.shape[0] / nranks`（运行时通信域大小），因此不再需要按 `MAX_RECV`
进行代码生成的 variant 混入，块布局也始终与实际运行的设备数一致。

若用户代码使用赋值形式，pass 会在 HOST SPMD 调用之后追加
`<result> = <original expr>`，保留 public API 的 rebind 语义。

### HOST 内核分块选择 {#host-kernel-tile-selection}

降低后，分布式代码生成器根据目标配置和每次调用传入的逻辑视图选择分块（tile）宽度。
在 Ascend 910（A2/A3）上，下列 FP32 操作的静态数据量达到
`max(64 KiB, core_num × 16 KiB)` 时，每个 tile 处理 4,096 个元素（16 KiB）。

| HOST 内置算子 | 选择分块宽度时采用的数据量 |
| ------------- | -------------------------- |
| Mesh AllReduce（Sum）、Broadcast | 单个 rank 上的整个逻辑张量 |
| ReduceScatter（Sum） | 一行输出的数据量，允许 rank 数动态变化 |

该阈值保证每个执行块（block）至少分到一个完整的 tile。例如，同样是 64 KiB 的数据，
启动 4 个 block 时满足条件，启动 8 个 block 时则沿用每个 tile 256 个元素的默认值。
数据量动态或低于阈值时，以及使用其他受支持的数据类型、归约操作或目标平台时，均沿用默认值。
Ring、AllToAllV 和 CHIP 沿用原有分块大小。

代码生成器在去重前将非默认分块宽度加入内置算子的键。这样，同一窗口的不同视图
可以使用不同的内核，而特化配置相同的视图即使长度不同也可复用同一内核。
启动块数、信号布局和调用约定保持不变。Mesh AllReduce 在通知对端可以覆盖输入前，
会先等待尚未完成的远端读取结束。

## 打印形式

`builtin.tensor.*` 算子在注册表中标记为 `internal_only`（内部专用）：没有任何
DSL 包装器可以拼写它们，面向用户的算子构造路径也会按名字拒绝它们。但 Python
printer 仍然需要打印它们，因此把它们放在 `pl.builtin` 命名空间下 —— 与它给任何
非 `pld` 注册算子加 `pl.` 前缀的规则一致：

```python
pl.builtin.tensor.allreduce(
    data, signal, op=0, dtype=pl.FP32, core_num=1,
    attrs={"op": 0, "dtype": pl.FP32, "core_num": 1,
           "arg_directions": [pl.adir.inout, pl.adir.inout]},
)
```

`parse_builtin_op` 只接受已注册 builtin 的内部打印形式。每个操作数都必须在
`arg_directions` 中有一个对应项。外层 SPMD 调用指定 Group 成员，解析器会拒绝
内层 builtin 的 `device`、`worker` 和 `workers` 属性。用户代码请使用 `pld.tensor.*`。

完整程序的 print/parse round-trip 通过
[`MaterializeCommDomainScopes`](42-materialize_comm_domain_scopes.md) 中的私有 dump 语法
保留通信域作用域和窗口反向引用。解析器直接恢复这些元数据，无需重跑物化 pass。

## 检查

该 pass 要求已经 materialize 的 `DistributedTensorType` view。每个远端操作数使用
自己的通信上下文（context），包括 signal 和 send counts。调用方保证域兼容性和通信协议要求的执行顺序。
派发时传入集合通信实际使用的张量及其读写方式。共享通信域不会在派发之间增加依赖。

HOST mesh AllReduce 内置算子支持 FP16、FP32 上的 `ReduceOp.Sum`、`Max`、`Min` 和 `Prod`，
元素数量可以是任意正整数。无论采用哪种分块宽度，内核都将尾块读取长度
向上对齐到 32 字节的整数倍，写回时只存储有效元素。
signal 必须是 INT32 tensor，形状可以是 rank-1 `[world_size]` 或 rank-2
`[world_size, signal_stride]`；当参与设备数静态可知时，signal 的静态容量必须足够。
由于 signal 由 `pld.window` 产生，它天然是 packed 的，builtin 按扁平 row-major
数组索引它。

mesh allreduce 为每个启动的 AIV block 分配一条 signal lane：rank-1 signal 仅在
`core_num == 1` 时有效；rank-2 signal 要求第二维是常量且
`signal_stride >= core_num`（允许更宽的 stride，因此显式 signal 可以带有多余
lane）。`core_num` 还必须不超过所配置 backend 的 AIV 核数——该 builtin 以
standalone AIV kernel 提交并设置了 `require_sync_start`，超额的 launch 永远无法
被准入，表现为挂死而非报错。未配置 backend 时（纯 IR 测试）跳过该检查。
HOST mesh 和 ring 的核数均为编译期正整数。两个入口均设置 block 数并请求同步启动，
在提交前按实际 rank 数检查信号。

`pld.tensor.broadcast` 与 `pld.tensor.reduce_scatter` 的 HOST builtin 使用相同的
block-indexed 多核 launch。它们的 `core_num` 同样被转发：rank-1 signal 仅在
`core_num == 1` 时有效；rank-2 signal 要求第二维是常量且
`signal_stride >= core_num`（允许更宽的 stride）。它们与 mesh allreduce 一样以
`require_sync_start` 提交，并受相同的 AIV 容量限制：超额的 launch 会在准入前被
拒绝，而不是挂死。InCore 调用必须保持 `core_num == 1`；位于多 block `pl.spmd`
launch 中的 InCore collective 会被 `LowerCompositeOps` 在编译期拒绝。多核请使用
HOST `core_num` 路径或 managed CHIP/L2 rail。

Ring allreduce 使用形状为 `[2*NR-1, NR*S]` 的二维 INT32 信号。每个 block 独占
`NR` 列，因此 `S >= core_num`。原有单核形状 `[2*NR-1, NR]` 仍有效。
即使 HOST 循环边界动态变化，静态行数也能确定信号布局所对应的 rank 数。
Pass 在通信域大小已知时进行检查，入口在运行时验证实际形状。
两个阶段中，每个 block 在各个分块中轮转处理互不重叠的 256 元素 tile。
ring allreduce 会在运行时把每个 rank 的 `src` 划分为 `NR` 个均衡、可能不齐（ragged）的 chunk——chunk `r` 覆盖 `[floor(numel*r/NR), floor(numel*(r+1)/NR))`——因此 `numel(src)` 不必能被 `NR` 整除，host-ring 的 `src` 形状也不必静态已知。每次 TPUT 传输都通过 staging tile 的 valid shape 精确收窄到对应 chunk 的范围，因此不齐（ragged）与动态输入均得到完整支持。

Ring allreduce 目前仅支持 `ReduceOp.Sum` 和 `dtype=FP32`。
`ReduceOp.Max`、`ReduceOp.Min`、`ReduceOp.Prod` 以及 `FP16` 在
`mode="ring"` 下尚未支持。Ring allreduce 最多支持 16 个参与设备
（`world_size <= 16`）。

`builtin.tensor.allreduce_ring` 内核采用**推送（push）模型**：数据搬运使用
`pto::comm::TPUT`（远端写）——reduce-scatter 阶段通过 `TPUT<AtomicAdd>` 将部分和
累加到右邻居的 slot，allgather 阶段用非原子 `TPUT` 转发每个已归约的 chunk，
与树内 `allgather` / `all_to_all` host builtin 保持一致。顺序保证为每次传输前后
`pipe_barrier(PIPE_ALL)`，并在每次 `TNOTIFY` 前加 `dsb(DSB_DDR)`（而非
`pto.fence.barrier_all`，后者不会排空 MTE DMA 流水线）。跨 rank 同步使用 O(1) 的
`NeighborBarrier`（只通知/等待左右两个 ring 邻居）——在 NPU 上安全是因为 TPUT
写流水线保证数据先于信号可见，而旧的拉取（pull）模型（TLOAD/TSTORE）不具备该保证。

ring 内核是**自清零（self-clearing）**的：最终屏障之后，尾声（epilogue）把每个已使用的
barrier 行恢复为 0（对每个带信用的单元做本地 `TNOTIFY(-1, AtomicAdd)`——
`NeighborBarrier` 每轮是两个邻居单元，`RoundBarrier` 回退路径是所有 P−1 个单元），
因此单个 signal buffer 可以像其它 host builtin（#2279）一样在连续调用间复用。
`nranks == 2` 时两个邻居收敛到同一个 peer，该唯一信用单元携带两个 +1，用两个 −1 恢复。

HOST collective 的所有 window 操作数——data 与 signal 都是如此——必须解析为两两不同的
`WindowBuffer` 分配。同一个 `alloc_window_buffer` 上的两个 `pld.window()` view
在 in-kernel TPUT/notify 下是跨进程数据竞争：data 对 data 是 reduce 覆盖，
data 对 control 是 notify/count 写入与内核读取竞争，control 对 control 是
notify 与 count 发布竞争。`LowerHostTensorCollectives` 在生成 builtin dispatch
之前会拒绝任何别名对。

当参与设备数静态可知时，还会额外校验 `broadcast` 的 `root` kwarg：在显式静态设备子集上，
它必须满足 `root < participating device count`。完全动态的 "all device" 域在编译期无法
校验（那里没有可用的设备数）——与 signal 容量检查存在相同的已记录限制。

自清理的 HOST 内置内核在每次调用后扣除本次屏障信用，因此连续调用可以
复用同一个 signal。`all_to_all` 和 `all_to_all_v` 均使用
[两轮信用屏障](../distributed_ops.md#barrier-signal-protocol)。第一轮保护上一轮的
接收窗口，对 `all_to_all_v` 还确保发送计数已就绪。第二轮确认载荷已送达。

`all_to_all_v` 在 `host_orch` 的 `for`/`while` 循环中调用仍会被本 pass 之前
紧邻运行的 [`MaterializeCommDomainScopes`](42-materialize_comm_domain_scopes.md)
提前拒绝——这是编译器的限制（动态重复调用需要循环携带的窗口生命周期管理），
而不是信号本身的性质，也与 `LowerCompositeOps` 在 InCore 路径上强制的限制相同。
对于显式静态设备子集，HOST 降级时检查 `all_to_all_v` 的 `signal.shape[0] >= device_count`。
运行时内核要求 `signal.shape[0] == nranks`，且信号域与数据域的 rank 数相同。即使信号行数过多也会报告 `INVALID_ARGS`。
内核根据运行时 rank 数按 `target.shape[0] / nranks` 推导 `MAX_RECV`。

## Pass 属性

| 字段 | 取值 |
| ---- | ---- |
| `required` | `{IRProperty::CommDomainScopesMaterialized}` |
| `produced` | `{IRProperty::CommDomainScopesMaterialized}` |
| `invalidated` | `{}` |

## 参考

- 实现：[src/ir/transforms/lower_host_tensor_collectives_pass.cpp](../../../../src/ir/transforms/lower_host_tensor_collectives_pass.cpp)
- 头文件：[include/pypto/ir/transforms/passes.h](../../../../include/pypto/ir/transforms/passes.h)
- 测试：[tests/ut/ir/transforms/test_lower_host_tensor_collectives.py](../../../../tests/ut/ir/transforms/test_lower_host_tensor_collectives.py)

## A5 URMA 索引交换

`pld.tensor.indexed_all_to_all_v` 仅支持 L2 编排，直接在 HOST 编排器中调用
会在窗口解析之前被拒绝。
