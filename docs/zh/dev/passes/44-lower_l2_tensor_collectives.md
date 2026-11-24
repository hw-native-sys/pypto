# LowerL2TensorCollectives Pass

## 概述

`LowerL2TensorCollectives` 是托管集合通信（managed collective）的 CHIP/L2 通路。
它把写在 **CHIP orchestration 函数体**里的 `pld.tensor.*` 集合通信改写成对编译器
合成的 AIV kernel 的调用，使该集合通信成为调用方自身 pipeline 里的一个普通 task。

目前支持 mesh 和 ring AllReduce、AllToAllV、索引式 AllToAllV 和 CCU BF16 AllGather。

目前支持 `pld.tensor.all_to_all_v`，`core_num` 可以是编译期常量，也可以是运行期值——
**但 `FunctionType::Graph` 函数体内例外**：那里 `core_num` 仍必须是编译期常量。
`IsChipOrch` 特意把 Graph 函数体内的集合通信也路由到这条通路（Graph 也派生
`Level::CHIP`），但运行期宽度会变成一个非字面量的 launch attribute，而
`LegalizeGraphBoundary` 的 `LaunchSpecChecker` 会拒绝那里任何非常量的 launch：
Graph 录制会把 launch spec 原样拷贝进 replay 节点并在每次调用时原样恢复，
所以运行期宽度会悄悄把第一次调用的 block count 重放到之后的每一次调用上。

HOST 通路（[`LowerHostTensorCollectives`](52-lower_host_tensor_collectives.md)）
在上一层解决同一问题，做法不同：它把集合通信按设备扇出成**每个设备一次**
`builtin.tensor.*` chip dispatch。每次这样的 dispatch 都是一个完整的 L2
orchestration task，而它唯一的工作就是提交一个 AIV kernel，因此
`compute -> collective -> consume` 序列每张卡要花三次 L3 -> L2 往返。在本通路上
只需一次。

```text
HOST 通路                                 CHIP 通路（本 pass）
─────────                                ─────────────────────
L3 -> L2  stage task                     L3 -> L2  chip_pipeline
L3 -> L2  builtin collective dispatch              ├── stage         (AIV task)
          └── rt_submit_aiv_task                   ├── collective    (AIV task)
L3 -> L2  consume task                             └── consume       (AIV task)
```

## 在流水线中的位置

```text
... -> FuseCreateAssembleToSlice -> LowerL2TensorCollectives -> LegalizeSpmdLaunches -> DeriveCallDirections -> AutoDeriveTaskDependencies -> ...
```

这个位置是必要条件而非偏好。改写后的调用必须像任何其他 kernel 调用一样经过
[`DeriveCallDirections`](46-derive_call_directions.md) 和
[`AutoDeriveTaskDependencies`](47-auto_derive_task_dependencies.md)：正是这两个
pass 把合成 kernel 的参数方向转换成排序 `compute -> collective -> consume` 的
TensorMap 依赖边。放在它们之后改写，会让该 collective task 失去顺序约束。

它同样运行在 [`MaterializeDistTensorCtx`](53-materialize_dist_tensor_ctx.md)
之前 —— 后者会补上 kernel 需要的 `CommCtx` 实参（见下文 *ABI*）。

## Mesh AllReduce

在 CHIP 编排中，数据和信号分别使用独立、完整且连续的 `DistributedTensor` 窗口。
两个参数的方向均为 `InOut`。生成的 AIV 任务按参数顺序返回 `(data, signal)`。
公开算子返回 `data`。后续复用同一信号的调用使用第二个回写结果。

```python
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)
```

该 Pass 与 HOST 共用 mesh 内核模板，按数据类型（FP16 或 FP32）和归约运算
（`Sum`、`Max`、`Min` 或 `Prod`）特化。每个调用点独立指定启动宽度。
`core_num` 表示每个 rank 实际启动的 AIV block 数。多核启动设置 `sync_start=True`，让所有 block 都能进入屏障。

共用 AIV 内核的 `args[0..3]` 依次为 `data`、`signal`、数据上下文和信号上下文。
内核从数据上下文读取 `rankNum`，最多支持 16 个 rank。HOST 入口保留原有标量
参数的位置，提交 AIV 任务时省略 rank 数。

对于 `P` 个 rank，INT32 信号的形状为 `[P, S]`，其中 `S` 为不小于 `core_num` 的常量。
单 block 也可用 `[P]`。每个 block 使用独立的信号槽并清理自己的信用计数。
该 Pass 在 HOST 绑定窗口之前检查信号槽数。调用方须为每个 rank 至少分配一行信号，
并确保数据和信号来自不同的底层分配。若两者位于不同通信域，两个域的成员和 rank 顺序必须相同。
所有 rank 的张量形状、归约运算和启动宽度必须一致。
CHIP 要求显式传入信号。详见
[AllReduce 实现](../distributed_ops.md#pldtensorallreduce)
和 `tests/st/distributed/collectives/test_l2_tensor_allreduce.py`。

## Ring AllReduce

CHIP ring 的启动规则和窗口要求与 mesh 相同，仅支持 FP32 `Sum`。
须显式传入静态形状为 `[2*(P-1)+1, P*S]` 的 INT32 信号。该 Pass 从行数推导出
rank 数 `P`（2 至 16），它必须与运行时通信域大小一致。前 `2*(P-1)` 行用于
reduce-scatter 和 allgather，最后一行用于返回屏障。

`S >= core_num` 为每个 block 预留一组连续的 `P` 列。block `b` 使用每行的
`[b*P, (b+1)*P)` 列，在每个 rank 分块内负责编号为 `b, b+core_num, ...`
的 256 元素 tile。这样各轮中同一 tile 始终由同一个 block 处理。
没有 tile 的 block 也参与屏障。HOST 复用相同布局，启动核数为编译期常量。

本 Pass 对 mesh 和 ring 的检查都在编译期进行。共用的 AIV 内核在第一次屏障前从数据上下文
读取实际通信域的 `rankNum`。若信号上下文的 rank 数不同、mesh 信号行数不足 `P`、
ring 信号行数不等于 `2*P-1` 或列数不是 `P` 的正整数倍，内核上报
`SIMPLER_ERROR_INVALID_ARGS`，调度器终止本次执行。

## AllReduce 启动宽度 {#allreduce-launch-width}

CHIP 的两种模式均接受 Python `int`（默认 `1`）或运行时的 `pl.Scalar[pl.INT16]`。
显式转换为 INT16 时，调用方须保证数值不溢出。
所有 rank 必须使用相同宽度。IR 将常量宽度保留在 `core_num` 关键字参数中，
运行时宽度则作为 `target` 和 `signal` 后的第三个操作数。降级时宽度进入启动规格，
AIV 内核的 ABI 保持不变。

静态单核调用省略启动属性。其他调用与 indexed AllToAllV 一样，仅设置
`core_num` 和 `sync_start=True`。[LegalizeSpmdLaunches](45-legalize_spmd_launches.md)
在无法证明运行时核数为正时生成条件判断。若核数表达式（例如 `w - w`）已折叠为
非正常量，LowerL2TensorCollectives 会报错。若仅在运行时得到非正值，各 rank 跳过任务，
保留原数据。所有 rank 须使用相同核数，否则部分 rank 可能一直等待屏障。

信号槽数 `S` 是编译期正整数，应按计划使用的最大核数预留。一维 mesh 信号只有一个槽位。
静态核数超出 `S` 或已配置的 AIV 核数时，编译器会拒绝该调用。
动态启动沿用 SPMD 同步启动的准入检查。若准入的 block 数超出 `S`，
只有前 `S` 个 block 参与通信，并以 `S` 为步长覆盖所有 tile。

## AllToAllV

对于一个 CHIP orchestration 函数体：

```python
@pl.function(type=pl.FunctionType.Orchestration)
def chip_pipeline(self, inp, out, stage, data, signal, counts, recv):
    stage, counts = self.stage_step(inp, stage, counts)
    data = pld.tensor.all_to_all_v(stage, data, signal, counts, recv, core_num=1)
    return self.consume_step(data, recv, out)
```

该集合通信被改写为：

```python
results = self.__builtin_all_to_all_v__fp32(stage, counts, data, signal, recv)
data = results[0]
recv = results[2]
# INT8（RFC #2521 A1 规范负载）合成为 __builtin_all_to_all_v__int8，
# builtin_template_vars = "dtype_cpp=int8_t"
```

其中 `__builtin_all_to_all_v__{fp32,int8}` 是新增到 program 中的合成
`FunctionType.AIV` 函数：

| 方面 | 取值 |
| ---- | ---- |
| 参数 | `input, send_counts, target, signal, recv_counts` —— 规范化类型，**不是**调用点的类型：`input` / `recv_counts` 声明为普通 `Tensor`；`target`、`signal`、`send_counts` 为 `DistributedTensor` |
| 方向 | `In, In, InOut, InOut, InOut` |
| 函数体 | `return target, signal, recv_counts` —— 单条 `ReturnStmt`，永不参与代码生成 |
| Attrs | `builtin_template_dir`、`builtin_template_vars`、`require_contiguous_operands` |

每个 variant 只合成一个函数，被该 variant 的所有调用点共享。

### 参数回写与公开算子的返回值

手写内核原地写入缓冲区。IR 函数体按顺序返回所有可写参数，便于
`MaterializeDistTensorCtx` 将每个元组元素追溯到对应的窗口。
调用方仅启动一次任务，取第 0 项作为公开算子的结果。后续任务使用
辅助张量时，调用方会提取相应的回写结果。直接 `return` 集合通信算子时，
先启动任务，再返回原始目标参数，保持 `ReturnParamsExplicit` 成立。

### AllToAllV 共享内核源码

合成函数并不像
[external kernel](../language/04-external-kernels.md) 那样直接给出 `.cpp` 路径，
而是指向 builtin **模板包** —— 与 `builtin.tensor.all_to_all_v` 通过
`set_template_dir` 声明的是同一个 —— 外加渲染所需的替换项：

```text
builtin_template_dir  = ":pypto.runtime.builtins.collectives.all_to_all_v"
builtin_template_vars = "dtype_cpp=float"
```

PTO backend 把 `templates/kernel.cpp.in` 渲染到 chip 子构建的
`kernels/aiv/<name>.cpp`，并写入生成的 `kernel_config.py` —— 与 PyPTO 生成的
kernel 走同一条路径，区别只在于文本来自模板而非 ptoas。

`dtype_cpp` 是两条通路**唯一**的替换项，且取值相同，因此两边渲染出的 kernel
**逐字节相同**。ST 通过 diff 两条通路的渲染产物端到端断言这一点。

### ABI

两条通路以**相同**的实参布局到达 kernel：

| 槽位 | HOST 通路 | CHIP 通路（本 pass） |
| ---- | --------- | -------------------- |
| `args[0..4]` | `input, send_counts, target, signal, recv_counts` | 相同 |
| `args[5]` | send-count context | 相同 |
| `args[6..7]` | target 和 signal context | 相同 |

两条通路都不传 rank 数标量。kernel 读 `CommContext::rankNum`，它与 HOST dispatch
过去传的 `domain_size` 是同一个数：`comm_derive_context` **按 comm domain** 建
context，其 `rankNum` 就是该域的 rank 数。去掉这个标量的代价是入口处多一次 GM
读取，换来的是一份共享源码。orchestration 侧的启动宽度不读取该 context：CHIP
orchestration 拿到的是每 rank 的*设备*指针，因此宽度改用 signal 的静态 `NR`
（见*启动宽度*）。

`MaterializeDistTensorCtx` 按规范化参数顺序追加每个远端操作数的 context：
send counts、target、signal。本地 input 和 receive counts 在合成签名中始终为
普通 `Tensor`，即使调用者传入窗口 view。接收计数的回写结果保留调用方的窗口类型和
context，后续任务可以将其用作发送计数，交换内核仍然只需要三个 context。
每个 context 对应操作数自己的域，调用者需保证参与设备和 rank 顺序兼容。

Indexed all-to-all-v 在 `args[2]` 插入本地 index tensor，将三个 context 移至
`args[6..8]`。target 使用 URMA，signal 和 send counts 使用 MTE。

### 启动宽度

`core_num` 是请求的 block 上限 `L`，准入的 block 数为 `B = CalAllToAllVBlocks(P, L)`：当 `L < P`
时取 `L`，否则取不超过 `L` 的最大 `P` 的倍数（RFC #2521 冻结项 #3 —— 它是 `(P, L)` 的纯函数，
不含任何 payload 输入）。`B` 在何处计算取决于 `L` 是否为编译期已知。

**编译期 `L`**。pass 自己折叠 `B`，其中 `P` 取 `[NR, S]` signal 的静态 `NR`。

- `B == 1` 时 kernel 调用保持不变。
- `B > 1` 时在 kernel 调用上附加 `core_num=B` 与 `sync_start=True`。感知 block 的 barrier 要求所有
  准入的 block 同时驻留，而 runtime 会拒绝超出容量的 sync-start 启动，而不是只启动一部分。

被校验的是 `B` 而不是 `L`：`signal` 必须满足 `S >= B`，因此 `L=10, P=8`（实际启动 8 个 block）
接受 `S=8`。

**运行期 `L`**。此时无法折叠，因此 pass 在 dispatch 之前把同一个公式作为 orchestration 算术发射
出来。由于表达式代码生成没有三元运算符，而仅用 `min`/`max` 也无法表达这一分支，公式采用无分支形式：

```text
NR = signal.shape[0]                  # 静态；必须等于运行期域大小
B = L - (L % NR) * (L >= NR)
```

`NR` 由 deducer 保证为正，因此除数始终有定义；不发射运行期 context 读取，也不需要向下取整保护。
得到的 `B` 原样附加到启动规格上。
[`LegalizeSpmdLaunches`](45-legalize_spmd_launches.md) 无法证明运行期 `B` 为正，因此会把 dispatch
包进 `if (B > 0)` 并保留空分支；若把宽度钳位成 `max(B, 1)`，畸形调用反而会启动一个 block。

动态参数的有效性 —— `L > 0`、`P == NR`、`S >= B` 以及不超过 AIV 数 —— 由调用方负责，本 pass
**不**校验。runtime 仍会强制启动准入：超容量的 `require_sync_start` 启动会在提交时被拒绝，而不是
只启动一部分。

indexed 变体（`pld.tensor.indexed_all_to_all_v`）精确启动其 `L` —— 即 `B = L`，不做 rank 算术 ——
同样接受编译期或运行期形式。

两种情况下启动规格都放在调用的 attrs 上，而 attrs 不是 kernel 参数，所以上文的五操作数 ABI 不变，
同一个二进制可服务于任意运行期 `L`。HOST 通路在其生成的 entry 中计算同一个 `B`；所有实现都对照
RFC #2521 的算例表固定。

### 约束与诊断

| 条件 | 诊断 |
| ---- | ---- |
| 编译期 `core_num` 不在 `[1, INT32_MAX]` 内 | 拒绝 —— 与 HOST 通路 entry 在运行期强制的上界相同 |
| 编译期 `signal` 步长 `S < B` | 拒绝 —— `B` 是折叠后的 block 数（见 *启动宽度*），不是原始 `core_num` |
| 运行期 `core_num` / signal 步长 | 不在此诊断 —— 动态有效性由调用方负责（RFC #2521 冻结项 #10）；runtime 仍会在提交时拒绝超容量的 sync-start 启动 |
| `dtype != FP32 && dtype != INT8` | 拒绝 —— 支持 FP32 与 INT8（与 HOST 通路的 allowlist 一致） |
| 集合通信残留在非 HOST 的 orchestration 函数体中 | 被本 pass 自身的后置条件检查拒绝 |

残留检查覆盖除 HOST orchestrator 之外的每个 orchestration 函数体（HOST 交由自己的
通路处理，在五个 pass 之后）。InCore 函数体不检查：它们归 composite 通路
（[`LowerCompositeOps`](15-lower_composite_ops.md)）所有，且该 pass 早在 26 个
pass 之前就已运行，在这里重复报告会指向错误的 pass。

## 本 pass 不做的事

- 不创建 `CommDomain`，也不分配任何集合通信 staging buffer。L3 仍负责创建域、交换
  window 地址并绑定 window；L2 只消费本地视图和已经建好的 context。
- 不做按设备扇出。`device=` 派发仍留在 HOST orchestrator，每张卡一次
  `chip_pipeline`。
- 不产生嵌套的 L2 -> L2 dispatch。该集合通信是调用方 pipeline 的一个 AIV task，
  不是另一个 chip callable。

## 当前限制

- **运行期 `core_num` 校验被推迟**。动态 `L`、非正的 `L`、`NR != P` 以及 `S < B` 都不在编译期诊断，
  本变更也不会发射运行期守卫。RFC #2521 §12.3 要求这些检查；将其表示为 IR（由通用代码生成降低的
  带副作用运行期断言）属于后续工作。在此之前，动态参数的有效性由调用方负责；故障仍是逐 rank 的：
  其对端会阻塞在没有超时的 exchange barrier 上，因此畸形请求会一直挂到看门狗触发（冻结项 #10 接受
  这一点）。
- **除连续性外，操作数校验是静态的，且别名只覆盖了一部分**。`pld.tensor.all_to_all_v` 的类型
  推导只拒绝仅凭操作数类型即可证明的违规：非 ND 布局、与紧凑步长不符的 stride
  向量、比 shape 更窄的 `valid_shape`，以及 `input` 与 `target` 是**同一个表达式**。
  它**不会**拒绝同一块 allocation 上的两个不同 `pld.window()` 视图 —— 类型推导在
  构造 Call 时就已运行，而 `DistributedTensorType::window_buffer_` 要到
  [`MaterializeCommDomainScopes`](50-materialize_comm_domain_scopes.md)（pass 46）
  才被绑定。整块 allocation 层面的互不相同是 **HOST 通路**的保证：
  `LowerHostTensorCollectives` 能在同一个 `host_orch` 函数体内把每个操作数溯源回
  其 `WindowBuffer`，并对五个操作数运行 `CheckPairwiseDistinctWindows`。本通路
  —— 与 InCore composite 通路一样 —— 看到的操作数是外层 pipeline 的参数，没有这样
  的溯源能力，因此在这里「窗口两两互不相同」是调用方的义务。**连续性在本 pass 中于编译期判定，
  并保留运行期兜底**。类型推导看不到切片的步长（切片类型不携带 stride），而运行期判定是按
  rank 独立做出的：若只抑制某一个 rank 的提交而其对端仍然启动，对端会阻塞在 kernel 的
  `ExchangeBarrier` 上（表现为挂死，而非拒绝）。因此本 pass 沿着所有可能到达的值（赋值、
  循环携带值以及 `if`/`for`/`while` 的结果；循环结果还会追溯其初值，因为零次迭代的循环
  返回的就是初值）追溯调用中按原样书写的每个操作数，并采用
  **白名单**：参数、窗口及 `tensor.create` 是行主序的根；
  `reshape`、`view`、`set_validshape`、`assemble`（其目标）、collective 的结果（其目标）、
  kernel 或 `pl.submit` 的结果或其元组元素（其返回的实参）以及仅收窄静态形状 tensor 首维的切片
  会被继续追溯到其来源；其余一律拒绝，包括 `tensor.transpose` 及其他任何切片；链上任何非 ND
  布局、或显式 stride 不等于紧凑 stride 的值也会被拒绝（上述各步都假定来源是紧凑行主序的，而切片
  会丢弃其父 tensor 的 stride：DN 或带填充 stride 的 tensor 的首维切片并不连续，而 DN tensor 的
  ND `view` 会降级为运行期转置）。一些安全的程序也会被拒绝 ——
  `tensor.write` 的结果、`[1, W]` tensor 的 `[1, N]` 切片、偏移不是字面元组的切片、被调函数
  ReturnStmt 未直接写为参数的结果 —— 因为漏掉一次接受是安全的，错误的接受则不是。合成的
  kernel 仍带有 `require_contiguous_operands`，orchestration codegen 会在提交之前为每个
  tensor 操作数生成一条 `is_contiguous` 检查，并在第一个违规处锁存
  `SIMPLER_ERROR_INVALID_ARGS`，作为调用方提供的操作数的兜底：参数打包会拒绝非连续的 host
  torch tensor，但预先构建的运行期 `Tensor` 只在这里检查。signal stride 检查 `S >= B`
  只是编译期诊断：它适用于 `core_num` 为编译期、`B` 已折叠的情况。对运行期 `core_num`，
  `S` 仍是静态字面量而 `B` 不是，因此该比较交由调用方负责。
- **rank 数**。kernel 读取 `CommContext::rankNum`，因此当显式设备子集小于 context
  的 rank 数时，其行为与传入 comm domain `domain_size` 的 HOST 通路不同。
- **域兼容性由调用者保证**。远端操作数使用各自的 context，因此支持不同域；
  参与设备和 rank 顺序必须与 collective 的 target 域兼容。

## 测试

- `tests/ut/ir/transforms/test_lower_l2_tensor_collectives.py` —— 改写后的形态、
  合成签名与方向、模板 attrs、variant 共享、InCore 透传、启动规格附加与 block 数折叠、
  容量检查、运行期 `core_num` 的宽度发射、编译期请求不发射运行期前奏、INT8 variant。
- `tests/ut/codegen/distributed/test_builtin_collective_kernel_source.py` ——
  HOST 与 CHIP 通路对 FP32 / INT8 渲染逐字节相同的 kernel。
- `tests/ut/ir/transforms/test_lower_composite_ops.py` —— composite 通路把
  CHIP orchestration 中的集合通信交给本 pass，并在 InCore 函数体中拒绝
  `core_num != 1`。
- `tests/ut/ir/transforms/test_lower_host_tensor_collectives.py` —— 把窗口别名
  的拒绝固定为 **HOST 通路**的保证（`CheckPairwiseDistinctWindows`），这正是上文
  *当前限制* 一节所对照的另一面。
- `tests/st/distributed/collectives/test_l2_tensor_all_to_all_v.py` —— P=2/4 的
  硬件正确性；InCore 与 HOST 通路同样会跑的 0 / 1 / 容量 / 超容量 / 负数计数矩阵，
  它把三条通路约束到同一份链路 golden；外加三条结构断言：不产生 builtin chip
  dispatch、builtin kernel 被渲染进 pipeline 自己的子构建、HOST 通路渲染出逐字节
  相同的 kernel 源码。

## A5 URMA 索引交换

`pld.tensor.indexed_all_to_all_v(input, target, signal, send_counts,
recv_counts, index, core_num=L)` 使用托管 L2 任务流程及独立的内核模板。
六个 Tensor 操作数之后，第一个 CommContext 位于槽位 6。input、index 和
recv_counts 可以是本地 Tensor；send_counts 必须是窗口。
包括 `index` 在内的全部六个操作数，与普通算子一样接受连续性检查与兜底（见[当前限制](#当前限制)）。
`L` 为正整数，表示精确启动核数，可以是编译期常量或运行期 `Scalar[INDEX]`；
动态取值的有效性由调用方负责（与普通算子一致）。全部 AIV 在远端提交与 CQ 等待之间
分担本地搬运；超过 P 的 AIV 只参与本地搬运。仅支持 A5 URMA PER_PEER 传输，
每个目标队列只有一个写入者。调用者必须为共享队列的交换建立顺序；即使
payload 窗口不同，复用同一个 InOut signal 也能建立此依赖。
不支持 HOST 和 InCore 调用。参见[用户约定](../../user/distributed/20-all_to_all.md#a5-urma-索引-alltoallv)。

## CCU allgather

`pld.CommEngine.CCU_SCHED` 和 `pld.CommEngine.CCU_MS` 将 Ascend950 CHIP BF16 allgather 降低为 AIV wrapper 和
`FunctionType.CCU` native builtin 声明。支持输入窗口 `[1, N]`、目标 `[NR, N]`
和 INT32 signal `[NR, 1]`，要求完整连续 ND 视图、静态正 shape、2–64 rank，
以及 CHIP 中的直线调用序列。input 和 target 必须不同。编译器检查已知的视图步长。
步长未知时，由调用方保证行主序连续。

共享 AIV wrapper 的参数为 `(input, target, signal, order)`，三个用户窗口保留
DistributedTensor 类型。函数体以有副作用的语句调用真实 CCU callee，并返回 `(target, signal, order)`。
后续请求使用更新后的 order 令牌。
native 声明通过 `builtin_template_dir/vars` 指定实现，源码按实现和特化去重，与 wrapper
shape 无关。codegen 从 callee 解析 callable 内的定义编号，HOST 的 `ccu_id` 与设备请求
使用同一个编号。不再有调用点编号、slot 形参或 `ccu_slot` attr。

每个 CHIP 共享一个本地 InOut order Tensor，保守串行化 CCU 请求。signal 保留
InOut 调度效果，即使 native allgather 不打包它。方向和依赖先于域物化推导。
`MaterializeDistTensorCtx` 为每个 DistributedTensor 追加 ctx，包括 wrapper 的
三个窗口。编译器追加的 ctx 不进入 native 算法参数包，wrapper 总共有七个参数。

`engine=pld.CommEngine.CCU_SCHED` 直接写入对端 HBM。
`engine=pld.CommEngine.CCU_MS` 经 CCU MS 搬运至对端 HBM。算子选择的引擎决定生成的搬运代码和
Simpler 的通信域模式。同一组 worker 上的独立窗口可以使用不同模式。

### 域内注册

`MaterializeCommDomainScopes` 保持现有窗口/device 成员推导规则。临时来源分析
沿 SSA 别名、Tensor 视图和函数返回参数别名，在每个 HOST dispatch 解析窗口。
同一次请求的所有窗口（包括 signal）必须同域；一个 CHIP 的不同请求可以使用不同域。

对于每个用到的 `(worker, domain, CHIP callable, 原生 CCU 模块)` 组合，pass 在所属域内、
代表该域的 allocation 之后插入 HOST 注册操作。如果同一提交点可以选择多个 worker，
其 `ccu_bindings_by_worker` 属性引用所有可达 worker 所需的注册。每个注册操作给出自己的
逻辑 worker ID。生成的 HOST Python 在取得最后一个所需句柄时构建字典。

```python
reg0 = domain.get_or_register_ccu(callables["chip"], ccu_id=0, worker=0)
reg1 = domain.get_or_register_ccu(callables["chip"], ccu_id=0, worker=1)
bindings = {0: [reg0], 1: [reg1]}
for rank in range(2):
    # Construct this rank's task_args from its windows.
    _submit_chip(orch, callables["chip"], task_args, config, rank, ccu_bindings=bindings[rank])
```

提交点只对应单个 worker 时直接传递句柄列表。调用方编写的按 rank 分支在生成的 HOST 中保留。

`worker` 必填，每次注册返回该 worker 的本地 handle。所有可能首次创建的注册必须先于
本轮第一次任务提交，即使 HOST 有多个 rank 提交循环。窗口创建与 rank 循环保留，
仅在提交处按 rank 选择对应 handle。若 allocation 在首次提交之后才可用，则拒绝新增
CCU 注册。同一域中，使用同一 CHIP callable、原生 CCU 模块和 worker 的提交复用一个句柄。
只有参与 CCU 的窗口需要无条件分配。

注册具有资源和失败副作用，DCE 会保留它。句柄作为 dispatch 属性中的 SSA 值传递。
调用方保证各 rank 参与相容的 collective，调用顺序、数据宽度和目标窗口槽位一致。
支持最多 64 个 rank 的正次数静态循环及可静态判定的 rank 选择分支。
其他条件/重复提交、动态 rank 选择、嵌套设备调用或控制流内的 CCU 窗口分配仍不支持。

HOST Python 生成 `domain.get_or_register_ccu(callables[name], ccu_id=N, worker=rank)`，
并向同一 rank 的 `_submit_chip` 传递 `ccu_bindings=[local_registration, ...]`。
序列是去重后的启动需求集合，下标和顺序没有身份含义。IR 的 `worker` 属性指定运行时 worker。
register 通过 `chip_callee` 显式指定消费它的 callable。CCU 编号与 AIV `func_id` 一样，
在每个 callable 内按首次使用顺序分配。CHIP codegen 只生成一份注册表，打包与 wrapper
常量使用该表，HOST codegen 直接读取同一结果。相同定义在不同 callable 中可以编号不同，
各自注册。不同提交可在同一域/编号处使用不同定义，单次提交不能在那里绑定冲突注册。

### Native 源码契约与验证边界

包含原生 CCU 模块的 CHIP 产物声明 `CCU_DOMAIN_ABI_VERSION = 2` 和
`CCU_RUNTIME_SUPPORTED = True`。编译前，构建器检查平台为 `a5`、ABI 版本为 2，
且模块 ID 自 0 起连续有序。Simpler 的 `ccu_compile_cache_token()` 提供主机编译器、
参数、头文件和库路径，以及原生 manifest 所用的 SDK/PTO-ISA 标识头文件。PyPTO 为
每个模块的编译设置超时，按 ID 顺序将完整的主机 ELF 交给
`ChipCallable.build(..., ccu_modules=...)`。加载预编译产物时按原顺序恢复这些二进制，无需编译。

HOST 在首次提交任务前将各模块注册到对应的通信域。`_submit_chip` 通过 `ccu_bindings`
传递注册句柄，启用 DFX 时也沿用此路径。在设备端，
`submit_ccu_mission(async_ctx, comm_ctx, ccu_id, call_args)` 通过上下文选择域，
通过 ID 选择该域内的 mission。任务依赖保证共享同一 mission 的重复请求串行执行。

每轮请求从 64 字节对齐的参数缓冲区一次批量读取 `10 + 3 * NR` 个 uint64 word，包括 input 地址/token、尾段偏移、源行偏移、分段数、四个 GoSize 值、各目的端地址/token 和**域内逻辑 rank**，以及末段字节数。peer 使用普通 scalar，删除 `PeerRank` 转换；注册 channel 按域逻辑
rank 索引，包括自 rank 的 LocalCopy 选择。构造 HCOMM LoopGroup 前先解析每个目标
所对应的 peer，因为循环体只能执行传输和等待，不允许使用 `CCU_IF`。

CCU_MS 使用 128 路并行搬运 4 KiB 分片，并按 4 GiB 切分输入。CCU_SCHED
直写对端 HBM，本卡拷贝使用 8 路并行搬运 32 KiB 分片。两种模式均使用独立的
主段和余数 LoopGroup、就绪与完成握手，以及常驻触发循环。所有请求完成且结果可见后，simpler 必须
停止并确认无剩余访存，再释放本轮资源。不增加静态请求次数或用户 EXIT 请求。

peer 握手统一使用 notify index `0`，ready 使用 mask `1`，completion 使用 mask `2`。
共享同一域 channel 的所有请求必须串行执行，才能安全复用该 index。
callable 局部的 `ccu_id` 仅用于选择 mission，不用于选择 peer notify index，
不同 rank 上的值可以不同。

CPU 测试覆盖重叠域的 lowering 和代码生成、注册复用、callable 内的模块 ID、编译参数、
预编译产物重放和绑定转发。A5 双 rank 系统测试在每次调用中执行两次 BF16 allgather，
并在一次性和持久化模式下重复调用，检查两个 rank 上收集到的各行数据。
