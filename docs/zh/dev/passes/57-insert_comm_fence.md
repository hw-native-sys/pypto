# InsertCommFence Pass

## 概述

`InsertCommFence` 实现最新 PTOAS 在其 `pto-memory-consistency` pass 中定义、并下放给
编译器的 *data-before-signal* 内存一致性契约。「下放给编译器」是字面意思：ptoas 要求这些
标记，但**不检查**它们是否存在，因此满足契约完全是本 pass 的职责
（见 [ptoas 不做守门](#ptoas-不做守门--插标记是编译器的义务)）。该契约是**双向**的：

- **发布侧。** `pto.comm.tnotify` 要求在所需的 `pto.cmo.cacheinvalid` 释放标记之后、
  信号之前，显式插入一条 `pto.fence.barrier_all #pto.fence_scope<gm>` —— 跨 rank 的写
  必须在释放它的 notify 之前对 peer 可见。
- **消费侧。** `pto.comm.twait`（或成功的 `pto.comm.ttest`）之后的可缓存 GM load 之前，
  要求显式插入一条 `pto.cmo.cacheinvalid all #pto.address_space<gm>`，使读方看到 peer
  的最新写。

## 延迟到首次缓存访问前执行 Acquire

`InsertPayloadAcquires` 在每条控制流路径上记录是否有待处理的 Acquire。
A5 的 `HOST_BUILD_GRAPH` 内核在入口设置该状态。所有目标上的信号等待
`pld.system.wait`、GET 完成（`pld.system.wait_event`）和 `system.syncall`
也设置同一个状态。来源未知的事件按 GET 处理。PUT 更新对端 GM，等待它完成
不会产生本地 Acquire。提交传输或推迟等待也不代表传输已完成。

| 后续操作 | 对待处理 Acquire 的影响 |
| -------- | ----------------------- |
| 经过缓存的 `tensor.read` 或 `tensor.write` | 访问前失效。局部写可能保留同一缓存行的旧字节。 |
| 访问缓存 GM 的 SIMT 启动、内联代码、Submit 或不透明调用 | 操作前失效。 |
| 包括 `remote_load` 在内的 Tile DMA、预取、`DCACHE_BYPASS` 标量访问、本地计算 | 保留待处理状态。 |
| 通信上下文、rank、会话、提交、信号和等待操作 | 保留待处理状态。通信元数据和信号行与经过缓存的载荷分开维护。 |
| 全 GM 缓存失效 | 复用该操作。仅区域失效或 fence 无法消除待处理状态。 |
| 未遇到缓存访问就退出内核 | 丢弃待处理状态。 |

pass 保守地假设缓存访问可能与任意 GET 目的地址重叠。连续等待和等待循环无需单独判定纯性。
以下路径只需一次失效，即使前两次等待在循环中执行也是如此。

```text
wait(signal) → wait(GET) → syncall → remote_load → cacheinvalid() → tensor.read
```

待处理的 Acquire 可以外提到读循环前，包括嵌套循环、条件读取、动态次数循环和 `while`。
运行时循环次数为零时，允许额外执行一次安全的缓存失效。静态可证明为零次时跳过循环体，
把待处理状态传到循环后。循环内产生新的 Acquire、显式全 GM 失效、按 lane 执行的访问
或提前退出时，可能无法外提。例如每轮先等待再读的循环仍在每轮等待后执行失效。
循环回边将待处理状态传给下一轮，包括经过缓存的 `while` 条件。

两处缓存标记都是**同一个** `system.cacheinvalid` op，按参数个数分两种形态：

| 形态 | IR | 降级为 |
| ---- | -- | ------ |
| 区域 | `system.cacheinvalid(tensor, shapes, offsets)` | `pto.cmo.cacheinvalid … single_cache_line` |
| 全 GM | `system.cacheinvalid()`（无参） | `pto.cmo.cacheinvalid all #pto.address_space<gm>` |

新插入的消费侧失效不带标签。若已有的 `system.cacheinvalid(comm_acquire=True)`
满足待处理的 Acquire 且后续缓存访问依赖它，pass 会去掉标签，防止 PTOAS 省略该操作。
没有此类访问时保留标签。

`system.fence` 降为 `pto.fence.barrier_all #pto.fence_scope<gm>` —— 带 DDR 可见性的 GM
屏障，强于裸的 `pto.barrier <PIPE_ALL>`。

## 标量读取旧值检查

完成 kernel 拆分并插入缓存维护指令后，pass 检查每个函数式 InCore kernel 中保留的标量 GM 访问。
对于同一核内的同一地址，编译器会拒绝以下未维护的混用模式：

- 先通过缓存执行 `tensor.read`，再通过 `DCACHE_BYPASS` 执行 `tensor.write`，随后再次缓存读取（可能读到旧值）；
- 先通过缓存执行 `tensor.write`，再通过 `DCACHE_BYPASS` 执行 `tensor.read`（可能漏读脏缓存行并读到 GM 旧值）；
- 先通过缓存执行 `tensor.write`，再通过 `DCACHE_BYPASS` 执行 `tensor.write`（脏缓存行后续写回可能覆盖旁路写入）。

上述冲突在发生前均需要覆盖该地址的无标签 `system.cacheinvalid` 加 `system.fence`（单独的栅栏无法清理或失效 DCache）。
跨获取屏障（`system.syncall`、`pld.system.wait` 或 GET `pld.system.wait_event`）时，在屏障前经 `system.fence()` 发布的 `DCACHE_BYPASS` `tensor.write`，配合屏障后的无标签全 GM 获取标记 `system.cacheinvalid()`，同样会在后续缓存读之前清除陈旧状态。
在同一个 kernel 的多个 `pl.split_aiv` 区域之间，每个 AIV 核各自保留缓存访问记录。

检查器通过写操作返回的别名、循环携带的值和视图，匹配底层张量与字节偏移。不同分支分别创建的
视图若指向同一张量的同一起始地址，也能匹配。遇到不透明调用时，检查器清除此前的访问记录。
读写策略和缓存失效操作见[缓存策略](../language/05-cache-policy.md)。

## 在 `system.syncall` 处跨核发布数据

硬屏障和软屏障都需要发布尚未完成的载荷写入，包括 A5 上 Vec 到 GM 的 MTE3 写入。
A2/A3 和 A5 的 TNOTIFY 均自行发布信号行，不会增加载荷发布需求，也不会清除此前的待发布写入。

| 到达屏障时的写入状态 | `syncall` 前的发布要求 |
| -------------------- | ------------------------- |
| 没有写入，或所有写入均已发布 | 无 |
| DMA、FIXPIPE 或 `DCACHE_BYPASS` 标量写入，包括向 GM 支持的管道推送数据 | `system.fence()` |
| 经缓存的标量 GM 写入，或不透明操作可能写入了 GM | `system.cacheinvalid()` 后接 `system.fence()` |

pass 在分支汇合、循环回边和退出边上取最强的待发布要求。若循环内有屏障且没有新的 GM 写入，
可以在循环前一次性发布入口处的待发布写入。每个 `syncall` 仍保留在原位。
无标签的全 GM 缓存失效会写回待发布的
标量写入，之后的 GM 栅栏完成发布。区域失效或可消除的 acquire 无法保证已写回所有脏缓存行。

屏障之后，各路径首次访问缓存数据前需要一次无标签的全 GM 缓存失效。部分标量写也需要维护，
因为同一缓存行内未覆盖的字节可能仍是旧值。多次屏障可以共用一次失效。仅通过 tile 读取数据则无需维护。
软屏障在 A5 上使用原子操作，在 A2/A3 上通过设备加载和单缓存行维护来管理自己的计数器。
计算 `used_cores` 等标量实参时仍有可能消费先前待处理的 acquire。

## 异步 PUT 源数据的发布

在 A5 上，`pld.tile.put_async` 读取本地 GM 源之前，pass 会检查哪些写入能到达该 PUT。
由于外部张量参数可能指向同一块内存，写入任一 GM 缓冲区都可能影响 PUT 的源数据。
Vec 到 GM 的 MTE3 写入和 `DCACHE_BYPASS` 标量写入需要 GM 栅栏。经缓存的标量写入或
写入效果未知的操作需要先清理整个 GM 缓存，再执行栅栏。同一路径上的后续 PUT 可以复用
这次发布，直到再次发生写入。ISA 单独处理 WQE 的发布。

若只读 PUT 循环入口有待发布的 GM 写入，pass 在循环前一次性发布。例如，先经缓存写入一个
标量，再循环提交 15 次 PUT，最后在循环外提交一次 PUT，只需在循环前清理一次缓存并执行一次
栅栏。若源数据已经发布，这些 PUT 都无需额外发布。

pass 会检查嵌套循环、分支、循环操作数和迭代传出值。若循环内可能写入 GM，pass 仍按到达
PUT 的路径插入发布操作。显式缓存维护或按 lane 执行的作用域也可能阻止外提。动态循环即使
实际执行零次，也会执行已外提的发布操作。若静态可知循环执行零次，入口处的写入留待下一个
PUT 发布。

在汇合点，pass 保留所有可达路径中最强的待发布要求。迭代末尾的写入可能影响下一轮的首次
PUT 和循环后的 PUT。`continue` 将状态带到循环条件处，`break` 只将状态带到循环出口，
`return` 终止当前路径。已知只执行一次的循环没有回边。

## 本 pass 插入什么

发布和信号等待的结构遍历插入以下标记。

- **每个本地发布写之后** —— 写入 window-bound 本地目标的 `tile.store`、缓存标量 `tensor.write`
  或 `get`，插入一条**区域** `system.cacheinvalid`，**紧跟一条 `system.fence`**。
  其中缓存标量 `tensor.write` 使用写入自身坐标和单位形状 `[1, ...]`，确保单行 DCCI 精确冲刷
  实际被写脏的缓存行（若坐标含不纯表达式则回退为无标签全 GM `system.cacheinvalid()`）；
  DMA `tile.store` 与 `get` 沿用基址形式；由于区域 `system.cacheinvalid` 不支持 MX 布局，
  任何写入 MX 布局窗口的本地发布写（尤其是写入 `MX_A_ZZ` / `MX_B_NN` 的 `tile.store`）
  都会回退为无标签全 GM `system.cacheinvalid()`；
- **每个旁路 / 远端发布写之后** —— `remote_store`、`put` 或写入窗口的 `DCACHE_BYPASS`
  标量 `tensor.write`：只插一条 `system.fence`；
- **每个不透明发布写之后** —— 一个 `Submit`，或对未注册用户函数（其函数体不在本 pass 内分析,
  没有单一可寻址区域）的调用：保守地插一条**全 GM** `system.cacheinvalid()` + `system.fence`；
- **在 Acquire 边界后首次可能经过缓存的载荷访问前**，若尚未覆盖，则插入全 GM `system.cacheinvalid()`。
- **notify** 无需额外标记。

```text
store(win_a); store(win_b); notify        （本地窗口写）
  -> store(win_a); cacheinvalid(win_a); fence; store(win_b); cacheinvalid(win_b); fence; notify

for c: store; for p: notify                 （写与 notify 在不同循环）
  -> for c: (store; cacheinvalid; fence);
     for p: notify

wait; read
  -> wait; cacheinvalid(); read
```

notify 为何无需标记、fence 为何落在写：ptoas 把所需的释放 fence 关联到发布写的
`cacheinvalid`，而非 notify。因此发布「先前（哪怕在*另一个*循环里）写入」数据的 `tnotify`
已由该写的 `cacheinvalid; fence` 满足 —— fence **不必**紧挨 notify。纯 barrier notify
（完全无数据）什么都不需要。（此结论经实测验证：从 ring-allreduce 的 `.pto` 删掉 notify 侧
标记后 ptoas 0.50 仍接受；而删掉 wait 侧的 `cacheinvalid all` 在 0.50 上则被拒绝。）

### ptoas 不做守门 —— 插标记是编译器的义务

**ptoas 0.52 接受缺失标记的模块。** 在 0.52 上重跑上述检查，用的是
`tests/st/distributed/collectives/test_l3_allreduce_ring.py` 里同一个 `ring_step` kernel：

| 变体 | ptoas 0.52 |
| ---- | ---------- |
| 原样 | 接受 |
| 删掉 wait 侧 `cacheinvalid all`（0.50 上会被拒） | 接受 |
| 删光所有 `cacheinvalid` **和** `system.fence` | 接受 |

没有任何诊断信息，只是对应的指令不再生成：

| IR 标记 | 缺失时丢掉的指令 |
| ------- | ---------------- |
| 区域 `cacheinvalid` | `PTOAS__DCCI_SINGLE_CACHE_LINE(<GlobalTensor>)` |
| 全 GM `cacheinvalid()` | `dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE)` |
| `system.fence` | `pipe_barrier(PIPE_MTE2/MTE3/FIX); dsb(DSB_DDR)` |

所以**不存在编译期的安全网**。缺一条标记不会构建失败，而是一个数据竞争：读方可能读到
陈旧的 cache 行，是否发生取决于时序、cache 状态、传输大小和 rank 数。**不要把测试全绿
当作某条标记不必要的证据** —— 本 pass 自身的历史就说明这种失败是静默的：pin 还在 ptoas
0.50 期间，发布侧的区域 `cacheinvalid` 压根没有生成任何调用（`hw-native-sys/PTOAS#995`），
从未到达设备，而分布式测试套件全程保持绿色。

区域 `cacheinvalid` 无论形状多大，只使分区起始地址所在的单条 64 字节缓存行失效。
因此对 window-bound 目标的缓存标量 `tensor.write`，本 pass 以写入自身坐标搭配单位形状 `[1, ...]`
生成区域标记（当坐标含不纯表达式时，回退为无标签全 GM `system.cacheinvalid()`）。
对窗口执行的 `DCACHE_BYPASS` 标量 `tensor.write` 会绕过发射核标量 D-cache 直写 GM，
因此仅插入 `system.fence()`，与 `remote_store` / `put` 一致并保留 `VerifyScalarStaleReads`
与普通张量的等价性。对 DMA `tile.store` 与 `get`，则保留目标完整形状与全零偏移。
由于区域 `system.cacheinvalid` 不支持 MX 布局，任何写入 MX 布局窗口的本地发布写
（尤其是写入 `MX_A_ZZ` / `MX_B_NN` 的 `tile.store`）均回退为无标签全 GM `system.cacheinvalid()`。

### 区域标记与写入保持在同一作用域

把区域 cacheinvalid 紧插在其写之后，目标 `Var` 天然在作用域内（写刚用过它）—— 无论它是
window 参数、别名（`dv = pl.tensor.view(win); remote_store(dv)`）、循环携带的 `iter_arg`，
还是分支内定义的值。**不需要任何跨作用域跟踪，也绝不会 silent drop**：每条标记都落在需要
它的 op 旁边，任何嵌套层级皆然。裸单语句的分支/循环体会就地包裹
（`body -> { body; markers }`）；首次运行后该体成为 `SeqStmts`，故本 pass 幂等。

## 在流水线中的位置

```text
... -> ClassifyIterArgCarry -> InsertCommFence -> MaterializeValidShapeSymbols   (最后)
```

本 pass 在 Default 流水线中所有会重排语句的 pass（`SkewCrossCorePipeline`、
`LowerPipelineLoops`、`CanonicalizeIOOrder` 等）之后运行，确保发布、同步与缓存访问
的顺序保持到代码生成阶段。后续的 [`MaterializeValidShapeSymbols`](58-materialize_valid_shape_symbols.md)
只改写设备内核签名，不会重排语句。

## 跨 rank 信号需要标记的写入

| 情形 | cacheinvalid | fence |
| ---- | ------------ | ----- |
| 写入 window-bound `DistributedTensorType` 的 `tile.store`（peer 可 `remote_load`） | pass（本地区域,dst arg 2；MX 布局回退全 GM） | pass |
| 写入 window-bound `DistributedTensorType` 的 `tensor.write`（标量写,`ConvertTensorToTileOps` 有意不转换它） | 缓存写：pass（写入坐标处的单位区域，不纯坐标回退全 GM）；`DCACHE_BYPASS`：无 | pass |
| 目标为 window-bound `DistributedTensorType` 的 `pld.tile.get` / `pld.tensor.get` | pass（本地区域,dst arg 0） | pass |
| `pld.tile.remote_store`（UB 到 GM 的直接 peer `TSTORE`） | 无（绕过标量 D-cache） | **pass** |
| `pld.tile.put` / `pld.tensor.put`（peer 偏移 DMA 写） | 无（DMA 绕过标量 D-cache） | **pass** |
| `Submit`,或对未注册用户函数的调用（没有单一可寻址区域） | pass（全 GM,无参） | pass |

`remote_load` 返回一个 tile。写入普通 `Tensor` 的 store 或 GET 在后续 `syncall`
可能使其他核观察到该写入时参与跨核发布。

## 发布与复用

`InsertCommMarkers` 负责生产侧，即使对应的 notify 位于另一个循环，也会将发布操作紧接在写入之后。
`InsertGmPublishes` 先分析异步 PUT，再分析 `syncall`，让屏障可以复用已为 PUT 插入的发布操作。

```text
store(win); notify                   -> store(win); cacheinvalid(win); fence; notify
store(win); for: notify               -> store(win); cacheinvalid(win); fence; for: notify
for: { notify; store(win) }           -> for: { notify; store(win); cacheinvalid(win); fence }
```

写之后紧跟的已存在 `cacheinvalid` 只有在真正覆盖目标地址时才会被复用且**不重复插入**
——即无标签全 GM `system.cacheinvalid()`，或目标（含写结果直接别名）与偏移均匹配的区域
`cacheinvalid`（偏移不匹配或可省略的 `comm_acquire=True` 标记不会抑制发布；若匹配标记后
缺少 `system.fence`，则仅补齐该 fence）。消费侧分析在全 GM 失效实际执行的路径上复用已有操作。
重复运行本 pass 保持幂等。

## 与 Codegen 的关系

`remote_store` 生成直接从 UB 写入 GM 的 `pto.tstore`，绕过标量数据缓存。GM 释放 fence
由本 pass 插入。

`put` 通过 MTE2 读取源数据，再通过 DMA 写入对端窗口。`pto.comm.tput` 前的屏障保证
先前对源数据的写入在此次读取前完成。本 pass 在 `tput` 后插入 GM 释放 fence。
在 A3 向量核上，PTOAS 将该 fence 降为 `pipe_barrier(PIPE_ALL)` 和随后的
`dsb(DSB_DDR)`，使对端在收到通知时即可看到写入的数据。

## 消费者

流水线下游无消费者。PTO codegen 通过既有的 op handler 降级插入的 `system.cacheinvalid`
（按参数个数选区域或全 GM）与 `system.fence`；没有其它 pass 需要理解它们。
