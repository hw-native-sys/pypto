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

异步 GET 会覆盖本地 GM。GET 的 `wait_event` 完成后，pass 记下需要刷新本核缓存；
首次可能通过 D-cache 读取数据、部分标量写或不透明调用之前，再插入一条
`system.cacheinvalid()`。即使两次等待之间还有其他传输提交，
多个已完成的 GET 也可以共用这条失效指令。PUT 写入 peer 的 GM。纯 tile DMA 和寄存器运算
无需消费这次失效；kernel 返回前始终没有缓存消费者时可以省掉它。

```text
GET(a) → wait(a) → PUT → wait(PUT) → GET(b) → wait(b)
       → cacheinvalid all → scalar_load(b)
```

pass 在分支汇合、循环回边及退出处合并待处理状态。如果能静态确定 `for` 循环至少执行一次，
每次迭代都访问缓存，并且循环体内没有新的 GET 等待或提前退出，就可以在循环前统一执行一次缓存失效。
pass 保守地把经过标量缓存的数据访问视为可能与 GET 目的区重叠。
A5 `HOST_BUILD_GRAPH` 对可能使用本核标量 D-cache 的 kernel 还会在入口插入一条全 GM 缓存失效指令。
当入口只有标量类型转换、读取核索引或 `tile.arange` 初始化等纯计算时，pass 复用紧随其后、
无条件执行的全 GM 缓存失效，并移除其中的 `comm_acquire=True`。遇到控制流、GM 访存、同步或
不透明调用即停止查找。仅执行 tile DMA 或 `CachePolicy.DCACHE_BYPASS` 标量 GM 访存（且不含通信、预取或缓存 SIMT 辅助函数）的 kernel 无需入口维护。

两处缓存标记都是**同一个** `system.cacheinvalid` op，按参数个数分两种形态：

| 形态 | IR | 降级为 |
| ---- | -- | ------ |
| 区域 | `system.cacheinvalid(tensor, shapes, offsets)` | `pto.cmo.cacheinvalid … single_cache_line` |
| 全 GM | `system.cacheinvalid()`（无参） | `pto.cmo.cacheinvalid all #pto.address_space<gm>` |

带入口维护、GET 等待，或混用缓存标量读与 `DCACHE_BYPASS` 标量写的 kernel 在信号等待后也使用无标记的全 GM 缓存失效指令。其他信号等待使用
`system.cacheinvalid(comm_acquire=True)`，允许 PTOAS 在不需要缓存维护时省略 CMO。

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

硬屏障和软屏障均可用于核间 GM 数据交接。仅 AIV、仅 AIC 以及 AIC/AIV 混合参与时均采用相同规则。

| 到达屏障时的写入状态 | 紧邻 `syncall` 之前的标记 |
| -------------------- | ------------------------- |
| 没有写入，或所有写入均已发布 | 无 |
| DMA、FIXPIPE 或 `DCACHE_BYPASS` 标量写入，包括向 GM 支持的管道推送数据 | `system.fence()` |
| 经缓存的标量 GM 写入，或不透明操作可能写入了 GM | `system.cacheinvalid()` 后接 `system.fence()` |

pass 在分支汇合、循环回边和退出边上取最强的待发布要求。无标签的全 GM 缓存失效会写回待发布的
标量写入，之后的 GM 栅栏完成发布。区域失效或可消除的 acquire 无法保证已写回所有脏缓存行。

屏障之后，各路径首次访问缓存数据前需要一次无标签的全 GM 缓存失效。部分标量写也需要维护，
因为同一缓存行内未覆盖的字节可能仍是旧值。多次屏障可以共用一次失效。仅通过 tile 读取数据则无需维护。
软屏障在 A5 上使用原子操作，在 A2/A3 上通过设备加载和单缓存行维护来管理自己的计数器。
计算 `used_cores` 等标量实参时仍有可能消费先前待处理的 acquire。

## Gather PUT 源数据的发布

A5 上的 `pld.tile.put_async` 或 `pld.tensor.put_async_event` 读取本地 GM 源（包括窗口支持的源）之前，该 pass 检查当前直线代码块中的前序写入。GM 栅栏等待尚未完成的 Vec 到 GM 的 MTE3 Tile 写入及 `DCACHE_BYPASS` 标量写入。没有再次发生可能与源别名的写入时，后续 PUT 可以复用该栅栏。内核入口的只读源无需额外发布。该 pass 以直线代码块为单位维护一个待发布写入状态，而不是按源缓冲区分别跟踪。若要把发布收窄到 PUT 实际读取的缓冲区，就必须证明被写缓冲区与该源互不重叠，而 PyPTO 没有运行时 `noalias` 契约：不同的 SSA 变量、MemRef 乃至不同的张量参数都可能指向同一块分配，因此对其中任意一个的写入都可能正是这次 PUT 需要发布的写入。对于完全无法确定目标缓冲区的写入（不透明或未注册的调用、Submit），同样由该状态覆盖。对于无法确定目标缓冲区的写入（不透明或未注册的调用、Submit），按影响所有源处理。对于控制流边界以及未知或经缓存的 Scalar 写入，无法证明源已发布时，该 pass 会保守地生成整 GM 缓存维护和 GM 栅栏。描述符发布仍由 Gather 适配器执行单缓存行清理和 DDR 屏障。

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
- **每个信号等待之后** —— 一条**全 GM** `system.cacheinvalid`（消费侧在下一次可缓存读之前
  的失效）。**会做批量合并**：连续的一段 wait，或一个**纯 wait 循环**（`for`/`while` 的循环体
  经 `if`/`seq` 嵌套后只含 wait **且至少含一条**，例如 mesh composite 的
  `for src: if src != me: wait(...)`），在 wait 之间不会有任何内存访问，因此只在循环/序列
  **之后**发**一条**全 GM `cacheinvalid`，而不是每个 wait 一条——每个屏障代次从 `(P-1)`
  次整缓存刷新降为 1 次。遍历仍保持结构化（无数据流分析），用一个局部的纯 wait 循环判定；
  同时含 load 的循环（如 ring 逐 step 的 `wait; load`）不算纯循环，仍保留逐 wait 失效。
  **无 wait 的循环同样不算纯**：空 body 是空真地“只含 wait”，因此判定要求 ≥ 1 条 wait——
  否则 pass 会给一个原本什么都不发的循环追加全 GM `cacheinvalid`（在一个以移除刷新为目标的
  pass 里反而引入回归）；
- **notify** —— 什么都不插。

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

### 标记落在写 / wait / notify 所在处（必在作用域内）

把区域 cacheinvalid 紧插在其写之后，目标 `Var` 天然在作用域内（写刚用过它）—— 无论它是
window 参数、别名（`dv = pl.tensor.view(win); remote_store(dv)`）、循环携带的 `iter_arg`，
还是分支内定义的值。**不需要任何跨作用域跟踪，也绝不会 silent drop**：每条标记都落在需要
它的 op 旁边，任何嵌套层级皆然。裸单语句的分支/循环体会就地包裹
（`body -> { body; markers }`）；首次运行后该体成为 `SeqStmts`，故本 pass 幂等。

## 在流水线中的位置

```text
... -> ClassifyIterArgCarry -> InsertCommFence -> MaterializeValidShapeSymbols   (最后)
```

它在 Default 流水线中运行于所有会重排语句的 pass
（`SkewCrossCorePipeline`、`LowerPipelineLoops`、`CanonicalizeIOOrder` ...）之后。插入的
op 无操作数、无依赖边，若更早插入可能被挪离其 notify/wait；放在这里可让它们在 codegen 前
保持相邻。它之前的 pass 只改动编排体（`Orchestration` 与 `Graph`），因此本 pass 看到的 InCore IR 正是
codegen 最终降级的 IR。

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

## 发布和信号等待的结构遍历

信号等待的遍历只携带一项控制流状态 —— 一个标志位：在访问**纯 wait 循环**（`for`/`while` 的 body
经 seq/if 嵌套后只含 `pld.system.wait` —— **至少一条** —— 且控制表达式不触达内存；无 wait
的循环不算纯 wait 循环）的 body 时抑制逐 wait 的 invalidate：

- 每个**本地发布写**处追加 `region cacheinvalid; fence`（MX 布局目标或不纯标量坐标回退为无标签全 GM `cacheinvalid(); fence`）；
- 每个**旁路 / 远端发布写**（`remote_store` / `put` / 写入窗口的 `DCACHE_BYPASS` 标量 `tensor.write`）处只追加 `fence`；
- 每个 **wait** 处追加 `cacheinvalid()` —— **批量**：纯 wait 循环在循环后共享一条全 GM
  `cacheinvalid()`，连续 wait 序列在序列后共享一条。wait 之间没有内存访问，因此最后一次 wait
  之后 invalidate 等价于每次 wait 之后都 invalidate —— 在 mesh composite 中每个屏障代际的
  `(P-1)` 次整缓存冲刷变为 1 次。
- **notify** 保持不动。

`if`/`for`/`while` 的 body 正常递归访问；唯一的特殊处理是包裹裸单语句 body（作为 `if`/`for`
唯一 body、且无外层 `SeqStmts` 的写/wait），使其标记也能落上 —— 裸纯 wait 循环 body 同样获得
抑制，并在循环后落一条 `cacheinvalid()`。由于其余规则都是局部且只追加，控制流无关紧要：某个
循环内的写会被正确标记，无论其 notify 是否在另一个循环。读取 GM 的控制表达式（`tensor.read`，无论是否启用
`DCACHE_BYPASS`）会使循环不再“纯”，从而 acquire 绝不会被推迟到可能依赖 peer 数据的 GM 读取之后。

```text
store(win); notify                   -> store(win); cacheinvalid(win); fence; notify
store(win); for: notify               -> store(win); cacheinvalid(win); fence; for: notify
for: { notify; store(win) }           -> for: { notify; store(win); cacheinvalid(win); fence }
```

写之后紧跟的已存在 `cacheinvalid` 只有在真正覆盖目标地址时才会被复用且**不重复插入**
——即无标签全 GM `system.cacheinvalid()`，或目标（含写结果直接别名）与偏移均匹配的区域
`cacheinvalid`（偏移不匹配或可省略的 `comm_acquire=True` 标记不会抑制发布；若匹配标记后
缺少 `system.fence`，则仅补齐该 fence）。紧接 wait 之后已存在的全 GM `cacheinvalid` 同样
复用，故本 pass 幂等。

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
