# 分布式算子（Distributed Operators，N6）

## 概述

N6 分布式算子族为 Python DSL 提供了对硬件跨 rank（cross-rank）通信原语的直接、带类型的访问。族内每个算子都作用于一个**窗口绑定的（window-bound）**
[`DistributedTensorType`](ir/02-types.md) —— 其存储是 `pld.alloc_window_buffer`
分配的对称、按 rank 划分的通信窗口的一个切片。族内 verifier 通常会拒绝普通
`TensorType`（严格的 kind-trait 匹配 —— `As<DistributedTensorType>` 不匹配普通
`TensorType`），以保证非窗口绑定的 tensor 永远不会被误传入跨 rank 槽位。
**两个明确的例外**（均经 `AsTensorTypeLike` 匹配,详见下方命名空间一节）：
`put`/`tile.put` 的 `src` 与 `get`/`tile.get` 的 `dst` 接受普通 `Tensor` ——
TPUT/TGET 在该侧只需要一段可读/可写的*本地* GM 区域。窗口绑定的一侧
（`put.dst`、`get.src`）仍然必须是 `DistributedTensor`。

HOST 通信域分配会将每个 buffer 的物理大小向上取整到 64 字节，保留 tensor
的精确逻辑大小。这既满足 32 字节传输对齐，也将不同 buffer 隔离在独立的标量
缓存行（cache line）中：暂存 counts 时的 DCCI 回写不能覆盖 peer 并发写入相邻
buffer 的 signal credit。同一个 buffer 内共享缓存行的多个 view 仍需自行同步。

共有**十七个算子**和**五个 ABI 枚举**：

| 算子 | 方向 | 结果 | 硬件 |
| ---- | ---- | ---- | ---- |
| `pld.tile.remote_load` | pull（读 peer → 本地 tile） | `TileType` | TLOAD |
| `pld.tile.remote_store` | push（写本地 tile → peer） | `Unknown`（副作用） | TSTORE |
| `pld.tensor.remote_store` | push（写本地 tensor 级值 → peer）；1:1 下降为 `pld.tile.remote_store` | `Unknown`（副作用） | TSTORE |
| `pld.tensor.get` | pull（读 peer → 本地 GM） | `Unknown`（副作用） | TGET |
| `pld.tensor.put` | push（写本地 → peer） | `Unknown`（副作用） | TPUT |
| `pld.tensor.get_async` | 异步拉取（peer → 本地 GM） | 与 `dst` 别名 | URMA（A5）；外部 helper + adapter |
| `pld.tensor.put_async` | 异步推送（本地 → peer GM） | 与 `dst` 别名 | URMA（A5）；外部 helper + adapter |
| `pld.tensor.allreduce` | 对各 rank 的窗口分片做归约 | `DistributedTensorType`（同 src） | 组合算子 / HOST 内置算子 / CHIP 内置算子 |
| `pld.tensor.barrier` | 跨 rank 同步窗口数据可见性 | `DistributedTensorType`（同 src） | builtin collective |
| `pld.tensor.broadcast` | 将 root rank 的数据复制到所有 rank | `DistributedTensorType`（同 src） | builtin collective |
| `pld.tensor.reduce_scatter` | 跨 rank 规约并分散 | `DistributedTensorType`（同 src） | builtin collective |
| `pld.tensor.allgather` | 从所有 rank 收集数据到窗口 | `DistributedTensorType`（同 src） | builtin collective |
| `pld.tensor.all_to_all` | 基于推送的对称个性化交换——每个 rank 通过 `pld.tensor.put`（TPUT）将自己的各目标 block 推送到每个对等方的窗口中，返回窗口作为结果 | `DistributedTensorType`（同 src） | composite / HOST builtin |
| `pld.tensor.all_to_all_v` | 变长 all-to-all（MPI_Alltoallv）——按每个目标推送 `clamp(send_counts[dest], 0, MAX_RECV)` 行，写入平面 2D 暂存窗口（传输大小是运行时行数，因此填充不会经过链路），并填充 `recv_counts[src, 0]` 使接收方知道哪些行有效——builtin 内核从每个对端自己的 `send_counts` 窗口中读取自己所需的**一个字**（标量读取，无固定宽度要求）并在读取方做钳制，由两轮信用屏障守护；composite 通路先原子清零本地计数并向所有对端宣布就绪，再逐目标等待就绪，用 `pld.system.notify`（AtomicAdd）发布非零计数并推送载荷，最后通过屏障完成交换；返回窗口作为结果（与对称 `all_to_all` 相同的窗口即结果模式） | `DistributedTensorType`（与 target 相同） | composite / HOST builtin / CHIP builtin |
| `pld.system.notify` | 给 peer 的槽位发信号 | `Unknown`（副作用） | TNOTIFY |
| `pld.system.wait` | 在自身槽位上阻塞 | `Unknown`（副作用） | TWAIT |
| `pld.system.defer_wait` | 让本任务的逻辑完成等待本地 counter | `Unknown`（副作用） | Simpler completion runtime（无 PTOAS wait op） |

七个仅有副作用（side-effect-only）的算子产生
[`UnknownType`](ir/02-types.md)：它们因跨 rank 副作用而存在，而非为消费者读取的
SSA 值而存在。

## 异步传输校验（Async Transfer Validation）

支持的传输矩阵、使用模式、ABI 说明和失败诊断见[异步传输校验](distributed_async.md)。

### PUT 和 GET 的显式完成

| 操作 | 结果 |
| ---- | ---- |
| `pld.system.make_session(comm_ctx, scratch=None, *, engine=pld.CommEngine.URMA)` | 当前 AIV 与 workspace 的 `pl.AsyncSession`，可跨 peer 复用。A3 RDMA 必须传入 `[1, 512]` UINT8 Vec scratch tile；A5 URMA 使用默认引擎。 |
| `pld.tensor.get_async_event(dst, peer, src, *, engine=pld.CommEngine.URMA)` | `(dst, event)`，元组第 0 项与本地目标别名相同 |
| `pld.tile.get_async(dst, peer, src, session, *, cqe_policy=None, submit_mode=None, batch_size=None)` | `(dst_after, event)`，其中 `dst_after` 与本地目标共享存储。URMA 允许 `dst` 为普通 GM 或任意域的窗口；RDMA 要求两端均为同一个 RDMA-only DEVICE 域内已注册的 `DistributedTensor` 窗口。使用源窗口上下文创建 session。 |
| `pld.tile.put_async(dst, peer, src, session, *, cqe_policy=None, submit_mode=None, batch_size=None)` | `(dst_after, event)`，其中 `dst_after` 与远端目标窗口共享存储。URMA 允许 `src` 为普通本地 GM 或任意域中可读的窗口；RDMA 要求两端均为同一个 RDMA-only DEVICE 域内已注册的 `DistributedTensor` 窗口。使用目标窗口上下文创建 session。 |
| `pld.system.wait_event(event[, session])` | 在当前核等待，返回 `BOOL` 成功标志 |
| `pld.system.defer_wait_event(event[, session])` | 将完成责任移交给发起传输的 task |

RDMA 仅支持这些显式 Tile 操作与 `defer_wait_event` 配对，暂不支持核内
`wait_event` 及 URMA 专用提交控制参数。

PUT 和 GET 均接受形状及数据类型匹配的连续 GM 视图，每次提交指定一个 peer。
PUT 的目标与 GET 的源分别位于远端窗口。对同一 InCore `DistributedTensor` 形参及其视图，PUT 和 GET 可跨 peer 复用 session。
不同的远端窗口形参分别创建 session，即使 HOST 将它们放在同一通信域。
对于 engine 和来源 window 相同的重复 `make_session` 调用，编译器可以将其合并；
每次提交仍遵守一个提交对应一个 event 的完成契约。

在 A5 TMR 上，每个可等待的 Tile PUT 或 GET 事件都必须在同一分支、同一次循环迭代中完成一次配对。
两种完成操作都可以将发起传输的 session 作为第二个参数传入。

- `wait_event(event)` 在当前核内等待原生 Gather PUT 或 Scatter GET 事件，返回成功标志。
- `defer_wait_event(event)` 由 Simpler 将完成条件登记到发起传输的任务。依赖该任务的下游任务在其退役后可以使用结果。

Tensor GET 的完成操作只接受事件参数，目前仅支持前端和 IR。

同一个 session 可以依次从不同 peer 取数。下例中，两个 GET 的 event 都交给了 `defer_wait_event`，因此 Simpler 会为发起任务登记这两次传输的完成条件。依赖该任务的下游任务在其逻辑完成后可以使用两个目标张量。

```python
session = pld.system.make_session(pld.system.get_comm_ctx(window))
left, first = pld.tile.get_async(left, first_peer, window, session)
right, second = pld.tile.get_async(right, second_peer, window, session)
pld.system.defer_wait_event(first)
pld.system.defer_wait_event(second, session)
```

## 命名空间：为何区分 `tile.*` / `tensor.*` / `system.*`

命名空间编码的是算子所在的 IR 层级，而非随意分组：

- **`pld.tile.remote_load`** 产生一个 *tile*（片上 SRAM 区域），因此是 `tile.load`
  的兄弟,归入 `pld.tile`。
- **`pld.tile.remote_store`** 消费一个 *tile*（`remote_load` 的对称写伴生算子），
  因此是 `tile.store` 的兄弟,同样归入 `pld.tile`。
- **`pld.tensor.remote_store`** 是同一算子上移一个 IR 层级 —— 它消费 *tensor 级*
  的值，因此归入 `pld.tensor`，并由 `ConvertTensorToTileOps` 1:1 下降为
  `pld.tile.remote_store`。这正是 `tensor.aiv_shard` / `tile.aiv_shard` 的形态
  （**一个算子、两个层级、完全相同的参数面**），也是把 tensor 级 push 做成独立
  入口、而不是重载 `pld.tensor.put` 的原因：按 `src` 的种类分派 `put` 会让它的五
  个参数（`src_offsets`、`shape`、`atomic`、`chunk_*`、`pipeline`）随上游如何产生
  该值而变得时而无意义，而这个属性在调用点是看不见的。
- **`pld.tensor.get` / `pld.tensor.put`** 两侧读写的都是 *tensor*（GM）操作数。
  窗口绑定的是 peer 需要槽位的那一侧（`get.src`、`put.dst`）；本地的一侧
  （`get.dst`、`put.src`）也接受普通 `Tensor`,因此 kernel 可以直接 TGET 进 /
  TPUT 出 host 提供的 tensor,不必先经窗口缓冲中转。二者中转用的 VEC staging
  tile 由 `ConvertTensorToTileOps` 物化为内部 `pld.tile.get` / `pld.tile.put`,
  不出现在 DSL 表面。因此二者都是 `pld.tensor.alloc_window_buffer` /
  `pld.tensor.window` 的兄弟,而**不是**产出 tile 的 `remote_load` 的兄弟。
- **`pld.system.notify` / `pld.system.wait` / `pld.system.defer_wait`** 驱动按
  rank 的信号槽位 —— 纯控制面同步,无数据操作数 —— 因此归入 `pld.system`。
  `wait` 阻塞后在原 kernel 内恢复；`defer_wait` 返回并把就绪判断转交给 scheduler
  TaskId。

## 混合 kernel 中的核放置

`ExpandMixedKernel` 使用 `core_affinity::ClassifyCallAffinity` 把混合 InCore 函数
拆分为 AIC 与 AIV 两个函数。被分类为 `SHARED` 的语句会**同时复制到两条通路上**，
因此每个分布式算子都必须明确回答两个彼此独立的问题：*哪个*核可以运行它，以及它
可以运行*多少次*。

| 算子 | 亲和性 | 原因 |
| ---- | ------ | ---- |
| `pld.tile.put` / `pld.tensor.put`、`pld.tile.get` / `pld.tensor.get` | `VECTOR`（显式声明） | TPUT/TGET 经由 VEC 暂存 tile 完成 GM → UB → 远端 GM 的搬运；ptoas 强制校验（`verifyCommStagingTileLike` 要求 `AddressSpace::VEC`）。tile 形式本来就会通过暂存 tile 操作数被间接判为 VECTOR；tensor 形式没有 tile 操作数，若不声明就会被复制到 cube 通路上 |
| `pld.tile.remote_store` | 推导得出：VECTOR | 通过「首个 tile 参数」规则，从其源 tile 操作数继承 VECTOR |
| `pld.tile.remote_load` | `SHARED`（**已知缺口**） | 它的 tile 是*结果*而非参数，且未声明 memory spec —— 两条内存规则都匹配不到，最终落到 `SHARED` 兜底，于是 `ExpandMixedKernel` 会把它复制到两条通路上。目前无害：cube 侧副本产出的 `Vec` tile 没有任何 cube 语句消费，会被 DCE 删除。声明 VECTOR 并不能修复（那是对 ISA 的错误断言 —— 目标可能是 cube 侧缓冲区），按结果 tile 分类同样不行：`LowerAutoVectorSplit` 会把 VECTOR 亲和的叶子节点视为「需要折半」，而折半路径并不会改写该算子的 `offsets` / `shape` 元组。真正的修复是让折半路径认识这个算子 |
| `pld.system.notify` / `pld.system.wait` | `SHARED`（刻意不声明） | 它们的 pto-isa 实现是纯标量/GM 的（`st_atomic`、`dcci`、`dsb`），ptoas 也未施加任何核或 section 约束 —— pto-isa 自己以 cube 编译的 `allgather_gemm_compute_kernel.cpp` 就调用了 TWAIT。在此声明 VECTOR 会对 ISA 做出错误断言 |

`pld.system.notify` 还额外带有注册表的 `set_no_duplicate()` 标记 —— 对**两种**
`NotifyOp` 形式都生效。cube 通路上的风险并不是重复计数，而是**从错误的通路上提前
释放**：AIC 上的那份副本可能在 AIV 通路的 TPUT 尚未把该信号所释放的数据落盘之前
就发布信号，于是对端 rank 读到过期数据。`NotifyOp::kSet` 触发该竞态与原子加完全
一样容易。

`pld.system.wait` 刻意不加标记，原因并非 TWAIT 幂等：它会*阻塞*，出现在 cube 通路
上是有实际作用的 —— 把它钉在向量通路上，会让 matmul 越过它本应等待的对端数据。

该标记与亲和性正交（它约束的是复制而非放置位置）。`ExpandMixedKernel` 在消费
`pl.split_aiv` 区域时，将区域内核无关的 no-duplicate 调用固定在 AIV 通路上。
软件流水分析也将这些调用视为不可复制；参见 `docs/zh/dev/ir/05-operators.md` 与
`docs/zh/dev/passes/26-expand_mixed_kernel.md`。

**写在所有区域之外的通信算子仍然会被复制到两条通路上，且没有任何诊断会提示这一点。**
把通信阶段放进 `pl.split_aiv` 区域是作者的职责；参见
`docs/zh/user/language/04-scopes.md`。

## ABI 枚举（`include/pypto/ir/comm.h`）

枚举值属于只可追加的 ABI，IR 用算子 kwarg 保存它们的整数值。
异步传输和 allgather 的 `engine` 共用 `CommEngine` 枚举。

```cpp
enum class NotifyOp : int { kAtomicAdd = 0, kSet = 1 };   // pld.system.notify
enum class WaitCmp  : int { kEq = 0,        kGe = 1 };     // pld.system.wait / defer_wait
enum class AtomicType : int { kNone = 0,    kAdd = 1 };    // pld.tensor.put、remote_store
enum class ReduceOp : int { kSum = 0, kMax = 1, kMin = 2, kProd = 3 };  // pld.tensor.allreduce
enum class CommEngine : int { kDefault = 0, kURMA = 1, kCCU_SCHED = 2, kCCU_MS = 3 };
```

| 枚举 | 变体 | 含义 |
| ---- | ---- | ---- |
| `NotifyOp` | `kAtomicAdd` | 原子地把 `value` 加到 peer 的信号槽位 |
| `NotifyOp` | `kSet` | 非原子地把 `value` 存入 peer 的信号槽位 |
| `WaitCmp` | `kEq` | 阻塞直到 `*signal_slot == expected` |
| `WaitCmp` | `kGe` | 等待或延迟任务完成，直到 `*signal_slot >= expected` |
| `AtomicType` | `kNone` | 普通远程写 —— 覆盖 peer 的 dst 切片 |
| `AtomicType` | `kAdd` | 原子地把源数据加到 peer 的 dst 切片 |
| `ReduceOp` | `kSum` | 对所有参与 rank 的窗口切片做求和规约 |
| `ReduceOp` | `kMax` | 对所有参与 rank 的窗口切片做最大值规约 |
| `ReduceOp` | `kMin` | 对所有参与 rank 的窗口切片做最小值规约 |
| `ReduceOp` | `kProd` | 对所有参与 rank 的窗口切片做乘法规约 |
| `CommEngine` | `kURMA` | URMA 异步传输引擎 |
| `CommEngine` | `kDefault` | 默认集合通信降低（lowering） |
| `CommEngine` | `kCCU_SCHED` | CCU AllGather 直接写入对端 HBM |
| `CommEngine` | `kCCU_MS` | CCU AllGather 经 CCU MS 暂存后写入对端 HBM |

DSL 在 `pld` 下提供这五种枚举。C++ 类型推导器会校验 IR 中保存的整数值。

## 屏障-信号协议

每个 `pld.tensor.*` 集合通信算子（`allreduce`、`barrier`、`broadcast`、
`reduce_scatter`、`allgather`、`all_to_all`、`all_to_all_v`）都使用同一个**自清理信用屏障**
（self-clearing credit barrier）进行同步，该屏障由 `pld.system.notify` /
`pld.system.wait` 构建。`all_to_all_v` 使用本节末尾描述的**两轮**变体：

```text
Body:      barrier(1); barrier(2); ...; barrier(N)   # g 在本次调用内计数
                                                      # （仅本次调用）
  barrier(g):
    for peer != my_rank: notify(signal, peer, <my cell>, 1, op=AtomicAdd)
    for src  != my_rank: wait  (signal, <src cell>, g,   cmp=Ge)

Epilogue:  for src != my_rank:
               notify(signal, my_rank, <src cell>, -N, op=AtomicAdd)
```

`AtomicAdd` 把每个 cell 变成一个信用计数器：每次 notify 是生产者的 `+1`，尾声
（epilogue）是唯一消费者的 `-N`。原子减法只退休本次调用的信用，保留提前到达的
下一次调用信用。所有 rank 退休本次调用后，只有在没有下一次调用信用到达时，
signal 才为全零；generation `g` 仍从 1 重新开始，无需跨调用账本。InCore
`all_to_all_v` 将就绪广播与按需的目标等待拆开，因此零行边允许快 peer 在慢 rank
退休本轮两个信用之前发出下一轮的两个信用。cell 可达到 4；`AtomicAdd(-2)`
会保留这两个提前到达的信用。

`Ge`（而非 `Eq`）是关键负载：快 peer 可能在慢 rank 轮询前就把 cell 推到期望值
之上，因此相等等待会永久阻塞。同理，`Set` 绝对不能与 `AtomicAdd` 混用在同一个
cell 上 —— set 可能会覆盖已经被推高的计数器。

`N`（尾声要减去的信用总数）可以是**运行时常量** —— `pld.system.notify` 的
`value` 只需要 `ScalarType` —— 因此 mesh allreduce 的每块信用计数不需要在编译期
已知。

`all_to_all_v` 的 builtin 与 InCore composite 通路都使用**两轮**变体。builtin
在计数拉取前执行 Barrier A（`+1` / 等待 `Ge(1)`），在载荷推送后执行 Barrier B
（`+1` / 等待 `Ge(2)`），以保护跨调用的计数生命周期与接收窗口复用。InCore
通路先原子清零自身接收计数并向所有对端宣布就绪，再逐个等待非自身目标的
`Ge(1)` 就绪信用，然后发布非零钳制计数并推送该目标的载荷；首次发送前不需要
等待所有目标。零行计数保留接收方清零后的值，无须发布。Barrier B（`Ge(2)`）
确认交换完成。两条通路都对每个本地槽位做一次 `AtomicAdd(-2)` 收尾
——从不重置信号，因此下一次调用提前到达的信用会被保留。信号可跨顺序调用复用。

**约束：**

| 约束 | 原因 |
| ---- | ---- |
| 同一个 signal 不能在 mesh（`[NR, 1]`）和 ring（`[2*(NR-1), NR]`）allreduce 之间共享 | mesh 寻址 `[rank, 0]`；ring 寻址 `[row, rank]` —— 形状不匹配，在降级时检查 |
| 调用在中途被中止（错误/超时）会留下 signal 为非零 | 确认未完成的任务已停止后，重新建域再复用信号 |

由于协议是调用局部的，InCore 集合通信支持 rank 间一致执行的 `for` / `while` /
`if` —— 每次调用都是封闭循环，因此相同的编译期 `expected` 值在每次迭代中复用。
rank 分叉的控制流会死锁，由 `TWAIT` 的自旋计数断言暴露。
`all_to_all_v` 的循环支持仅限 InCore：HOST 编排器仍会拒绝 `for` / `while`
内的调用，因为编译器尚未建模循环携带的通信域窗口生命周期管理。

## 算子参考

### `pld.tile.remote_load`（TLOAD）

```text
pld.tile.remote_load(target, peer, offsets, shape[, valid_shape])
    -> TileType(shape, target.dtype)
```

把 `peer` rank 的窗口绑定 `DistributedTensor` 切片中的一个区域读入本地 tile。
在 IR 层面镜像 `tile.load`（位置参数 `offsets` / `shape` 元组、`TileType` 结果）,
但源是*远程*切片 —— 地址转换在 codegen 时由内联的 `CommContext` peer 偏移算术
（inline peer-offset arithmetic）+ `addptr` + `make_tensor_view` 实现。

`valid_shape` 可选。无论是否传入，类型推导都会将请求窗口与源 tensor 的实际有效
区域取交集，并检查可证明的物理边界。传入时，`shape` 仍决定 UB tile 的物理分配
大小，`valid_shape` 进一步限制远程 partition 和 tile 的有效范围。分块集合通信
用这种形式表达固定宽度的非对齐尾块。

任何在推导后仍为符号表达式的源有效范围或请求有效范围，都必须在 kernel 中通过
标量参数、循环变量或物理 Tensor shape 参数获得运行时绑定；仅出现在类型元数据
中的符号会在 PTO codegen 阶段被拒绝。

Verifier：`target` 必须是 `DistributedTensorType`；`peer` 必须是 `ScalarType`
rank 索引；`offsets` / `shape` / 可选 `valid_shape` 必须各为 `MakeTuple`,
其 rank 等于 `target.shape.size()`。

DSL（`python/pypto/language/distributed/op/tile_ops.py`）接受位置或关键字参数；
IR 算子保持位置参数，与 `tile.load` 一致。

### `pld.tile.remote_store` / `pld.tensor.remote_store`（TSTORE）

```text
pld.tile.remote_store(src_tile, target, peer, offsets, *, atomic: int = 0) -> Unknown
pld.tensor.remote_store(src, target, peer, offsets, *, atomic: int = 0) -> Unknown
```

把本地值写入 `peer` rank 的窗口绑定 `DistributedTensor` 切片中的一个区域。
在 IR 层面镜像 `tile.store`（位置参数 `offsets` 元组、可选 `atomic` attr、仅副作用
返回值），但目的是*远程*切片 —— 地址转换在 codegen 时由内联的 `CommContext` peer
偏移算术（inline peer-offset arithmetic）+ `addptr` + `make_tensor_view` 实现。

两种形式**只**在 `src` 的 IR 层级上不同；短形式 `pld.remote_store` 按操作数分派，
因此用户代码在两个层级上写法相同。

Verifier（两种形式共用）：

| 规则 | 说明 |
| ---- | ---- |
| `target` 是 `DistributedTensorType`，`peer` 是 `ScalarType` rank 索引 | |
| `offsets` 是 rank 等于 `target.shape.size()` 的 `MakeTuple` | |
| `src.dtype == target.dtype`，`target` rank ≥ 2 | |
| `src` 是 2-D，或前导维全为 1 的 N-D | deducer 运行在 `FlattenTileNdTo2D` 折叠 N-D tile **之前**；前导维 > 1 会被折进行数并越过 target |
| 被写入的区域在 `offsets` 处落在 `target` 内部（仅静态维度） | `remote_store` 自身不携带 transfer `shape` 可供裁剪：范围来自 `src`，所以在此之前一次越界 push 会静默覆写 peer 的相邻区域 |
| `src` 是 `TileType`（tile 形式）/ `TensorType`（tensor 形式） | 两者的诊断都会点名兄弟入口，把作者引向其所处层级对应的那一个 |

下降（tensor 形式）：`ConvertTensorToTileOps` 通过 `RegisterSimple` 将其 1:1 改写为
tile 形式。其 `InputSpaceReq{Vec}` 使该算子在参数面上**完备**——`BridgeInputSpaces`
只改写 `TensorType` 操作数，因此计算值（已是 tile）保持其内存空间直接透传，而仍驻留
在 GM 的 `src` 会被自动桥接一次自然的 `tile.load` 到 Vec。

Codegen：经过标准 tile pipeline 之后 tile 是 2-D（height × width）；发出的
`pto.partition_view` 与 `target` 同 rank，前 `(target.rank - 2)` 维都填 1（与
`notify` 的 `one_dims(rank, "1")` 模式一致）。这样无论 target 是几维（N ≥ 2），
2-D 的 tile push 都能落到 peer 切片的内两维上，调用方无需自行 reshape —— 这也
是用来抓住之前 codegen 对任意 rank 都按 2-D 发 `partition_view` 的隐藏 bug
的回归保护。

`atomic = AtomicType.kAdd` 会在 `pto.tstore` 上追加
`{atomicType = #pto<atomic_type atomic_add>}`，把 push 变成**归约**
（`peer_region += src`）而非覆写 —— 即 `tile.store` split-K 累加的跨 rank 孪生形式，
也是 all-to-all combine 就地累加各 rank 贡献所需要的。该 attr 仅在 `kAdd` 时发出，
因此普通 push 的产物与之前逐字节一致。`kAdd` 要求 dtype 为
fp32/bf16/fp16/int32/int16/int8 —— 与 `tile.store` 强制的硬件允许列表相同 ——
bf16 在此之上还有 Ascend910-only 限制。

`pld.tensor.put`（TPUT）**没有** tile 源形式 —— 它的 staging tile 是中转缓冲而非
数据源。推送计算值是 `remote_store` 的职责；推送无需装入片上的大块 GM 区域则是
`put` 的职责。

DSL（`python/pypto/language/distributed/op/tile_ops.py`、`.../tensor_ops.py`）把
`target` / `peer` / `offsets` 暴露为位置或关键字参数以提升可读性并支持往返；IR 算子
保持位置参数,与 `tile.store` 一致。

### `pld.tensor.put`（TPUT）

```text
pld.tensor.put(dst, peer, src, *, atomic: int,
               chunk_rows: int = 0, chunk_cols: int = 0, pipeline: bool = False) -> Unknown
pld.tensor.put(dst, peer, src, dst_offsets, src_offsets, shape,
               *, atomic: int, chunk_rows: int = 0, chunk_cols: int = 0, pipeline: bool = False) -> Unknown
```

同步地把本地 `src` 数据写入 `peer` rank 的窗口绑定 `dst` 切片。`dst` 是 GM
层级的 `DistributedTensor` 视图；`src` 可以是 `DistributedTensor` 视图,**也
可以**是普通 `Tensor` —— TPUT 在源端只需要一段可读的本地 GM 区域,因此 kernel
可以直接从 host 输入推送,不必先经过窗口缓冲中转。VEC staging tile 由
`ConvertTensorToTileOps` 物化为内部 `tile.create + pld.tile.put`,因此会经过
PyPTO 的内存分配器,但不出现在 DSL 表面。

不提供 offsets/shape 时,该操作把完整的本地 `src` 切片写入完整的 peer `dst`
切片。提供 `dst_offsets`、`src_offsets` 和 `shape` 时,传输会缩小到匹配的
subregion；三者必须一起提供。

**staging tile 分块。** 默认 staging tile 覆盖整个展平后的传输 `[rows, cols]`
范围（`rows` = 前导维之积,`cols` = 最内维），因此一次传输必须放得进 UB。可选的
`chunk_rows` / `chunk_cols`（`0` = 全量）把 staging tile 缩成该范围的子块；codegen
仍让 `pto.comm.tput` 的 partition view 保持**完整**传输范围,由 pto-isa TPUT 在
更小的 stage 上做 2D 滑窗。这样单个 `put` 即可搬运大于 UB 的数据,无需调用方手写
分块循环。超出范围的 chunk 值会被钳到传输范围内。

**双缓冲（`pipeline`）。** 设置 `pipeline=True` 时,
`ConvertTensorToTileOps` 会物化**两个**完全相同的 VEC staging tile
（`tput_stage_ping` / `tput_stage_pong`）并作为第二个 `stage` 操作数一起传给
`pld.tile.put`。codegen 随后发出 ping-pong 形式
`pto.comm.tput(dst_pv, src_pv, buf(%ping, %pong) : …)`,PTOAS 将其路由到 pto-isa
的双缓冲 `TPUT` 重载 —— 它跨两个 tile 把下一个 chunk 的 TLOAD 与上一个 chunk 的
TSTORE 重叠流水。由于只有传输被切成多个 chunk 时双缓冲才有收益,`pipeline`
**要求同时设置 `chunk_rows` 与 `chunk_cols`**（deducer 与 DSL 都会拒绝缺少完整
chunk 的 `pipeline`）。两个 tile 是各自独立的 `tile.create` 分配,内存分配器会给
它们不重叠的 UB 地址（满足 pto-isa 对 ping/pong 的要求）。

**动态传输范围。** 传输范围可以是**动态**的 —— 既可以是 subregion 的 `shape`
（窗口内一段运行时子范围）,也可以是 full-slice 时 `dst` / `src` 窗口
（`DistributedTensorType`）本身的维度。pto-isa 在运行时从 partition view 读取
范围,因此 codegen 发出动态 partition view（`<?x…>`）并对其分块。动态的展平维
必须由对应的静态 chunk 约束,因为 VEC staging tile 是静态分配的:动态最内维需要
`chunk_cols`,动态前导维需要 `chunk_rows`。full-slice 时 `dst` 与 `src` 的维度
必须一致 —— 静态维按值比较,动态维按结构（structural）比较。

Verifier：`dst` 必须是 `DistributedTensorType`；`src` 必须是 `TensorType` 或
`DistributedTensorType`（通过 `AsTensorTypeLike` 匹配）；`peer` 必须是
`ScalarType`；`dst` 与 `src` 必须 element type 相同、rank 相同,且各维都是
**正（positive）**维度（正性仅对静态维校验；动态维允许,由 chunk 约束）。
full-slice `put` 要求 `dst` / `src` 形状一致；subregion `put` 允许完整切片尺寸
不同,只要显式传输区域不越界（仅校验静态维）；任何动态传输维都需配套静态 chunk
（见上）。`atomic` 选择覆盖还是原子加（见 `AtomicType`）。`atomic=Add` 还要求目标为
`FP32/BF16/FP16/INT32/INT16/INT8`（硬件原子加 dtype——TPUT 与 `tile.store` 走同一条 store
流水落盘）；其中 `BF16` 目标进一步由 `AtomicAddDtypeValid` 属性校验器限制为 Ascend910（A2/A3）。下降出的
`pld.tile.put` verifier 要求 staging tile 在两个
**静态**维度上都**不超过**展平后的传输范围（可以更小 —— 即一个 chunk —— 但不能
更大；动态维由 chunk 在运行时约束）。

### `pld.tensor.get`（TGET）

```text
pld.tensor.get(dst, peer, src, *, chunk_rows: int = 0, chunk_cols: int = 0, pipeline: bool = False) -> Unknown
pld.tensor.get(dst, peer, src, dst_offsets, src_offsets, shape,
               *, chunk_rows: int = 0, chunk_cols: int = 0, pipeline: bool = False) -> Unknown
```

同步地把 `peer` rank 的窗口绑定 `src` 切片读入本地 `dst`。`dst` 可以是窗口绑
定的 `DistributedTensor` 或普通 `Tensor`；`src` 必须是窗口绑定的
`DistributedTensor`。VEC staging tile 由 `ConvertTensorToTileOps` 物化为内部
`tile.create + pld.tile.get`,因此会经过 PyPTO 的内存分配器,但不出现在 DSL
表面。

不提供 offsets/shape 时,该操作把完整的 peer `src` 切片读入完整的本地 `dst`
切片。提供 `dst_offsets`、`src_offsets` 和 `shape` 时,传输会缩小到匹配的
subregion；三者必须一起提供。可选的 `chunk_rows` / `chunk_cols`（`0` = 全量）把
staging tile 缩成展平后传输范围的子块,由 pto-isa TGET 自动分块搬运 —— 与上面
`put` 的契约一致,**包括动态传输**（subregion 的 `shape`,或 full-slice 时
`dst` / `src` 窗口维度）,需配套静态 chunk（动态最内维需 `chunk_cols`,动态前导维
需 `chunk_rows`）。设置 `pipeline=True` 时,会通过两个 staging
tile（`tget_stage_ping` / `tget_stage_pong`）对分块读做双缓冲,发出
`pto.comm.tget(…, buf(%ping, %pong) : …)` 以使用 pto-isa 的 ping-pong `TGET`
重载 —— 契约与 `put` 一致,同样**要求同时设置 `chunk_rows` 与 `chunk_cols`**。

Verifier：`dst` 可以是 `DistributedTensorType` 或普通 `TensorType`（通过
`AsTensorTypeLike` 匹配）；`src` 必须是 `DistributedTensorType`；`peer` 必须是
`ScalarType`；`dst` 与 `src` 必须 element type 相同、rank 相同,且各维都是
**正（positive）**维度（正性仅对静态维校验；动态维允许,由 chunk 约束）。
full-slice `get` 要求 `dst` / `src` 形状一致；subregion `get` 允许完整切片尺寸
不同,只要显式传输区域不越界（仅校验静态维）；任何动态传输维都需配套静态 chunk。
除 `chunk_rows` / `chunk_cols` 外,`get` 不接受 keyword attributes。

### `pld.tensor.all_to_all_v`

```text
pld.tensor.all_to_all_v(
    input, target, signal, send_counts, recv_counts, *, core_num: int | Scalar[INDEX] = 1
) -> DistributedTensorType(target)
```

变长 all-to-all（MPI_Alltoallv）。平面 2D 布局：

- `input` — Tensor 或 DistributedTensor `[NR*MAX_RECV, SIZE]`
- `target` — DistributedTensor `[NR*MAX_RECV, SIZE]`（窗口即结果）
- `signal` — DistributedTensor INT32 `[NR, S]`（信用式两轮屏障；可在连续多次调用间复用——初始化一次置零，切勿重置）。接受任意正的编译期常量 `S`。
  `S` 是块感知屏障的每 block 槽位数（RFC #2521 K2）：每个已准入的 block 拥有私有槽位
  `peer * S + block_idx`，因此该屏障支持任意不超过 `S` 的启动宽度。
  计数不经过 signal——它们从 `send_counts` 窗口中拉取——因此没有槽位被预留
- `send_counts` — INT32 `[NR]` 或 `[NR, 1]`（运行时每目标行数）。在 HOST/CHIP
builtin 通路上必须是窗口绑定的 `DistributedTensor`（每个对端通过
`CommRemotePtr` 读取本 rank 的条目）；纯 `Tensor` 仅在 InCore composite
通路上被接受
- `recv_counts` — DistributedTensor INT32 `[NR, 1]`（InOut recvcounts）

`input` 和 `target` 都以扁平元素算术寻址，因此两者都必须是紧凑行主序视图，且必须是
两个不同的 buffer。HOST / CHIP builtin 通路支持的负载 dtype 为 **FP32 与 INT8**
（INT8 是 RFC #2521 A1 规范基准 dtype）。静态可证的违规——非 ND 布局、与紧凑步长不符的 stride 向量、比
shape 更窄的 `valid_shape`，或同一个操作数同时充当两种角色——由类型推导直接拒绝。
但同一块 allocation 上的两个**不同** `pld.window()` 视图**不会**被拒绝：类型推导在
构造 Call 时运行，早于 `DistributedTensorType::window_buffer_` 被绑定。只有 HOST
通路会拒绝这种情况——它把每个操作数溯源回其 `WindowBuffer`（见下文）；在 InCore 与
CHIP 通路上，操作数是以函数参数的形式到达的，没有这样的溯源能力，因此互不相同是
调用方的义务。

在托管 CHIP/L2 通路上，于 orchestration 中构建的操作数必须可证明为行主序，否则
`LowerL2TensorCollectives` 会拒绝它（证明范围及原因见
[pass 参考](passes/44-lower_l2_tensor_collectives.md#当前限制)）。作为兜底，orchestration
codegen 在其 `rt_submit_aiv_task` 之前为每个操作数生成一条 `is_contiguous` 检查。第一个不连续的
操作数会锁存 `SIMPLER_ERROR_INVALID_ARGS` 并给出其名称
（`__builtin_all_to_all_v__fp32: signal must be a contiguous row-major view`），
随后运行时丢弃该次提交。非零视图偏移是允许的——kernel 会加上 `start_offset`——
只有非行主序的步长向量会被拒绝。

`MAX_RECV = target.shape[0] // NR`。降级在运行时读取 `send_counts[dest]`、钳制到
`[0, MAX_RECV]`，并填充接收侧计数向量 `recv_counts[src, 0]`。builtin 内核
（HOST 与托管 CHIP/L2 通路）以**拉取**方式完成：每个 rank 先把自身的发送向量
暂存到自己的 `send_counts` 窗口，Barrier A 之后每个 rank 用一次标量（非缓存）
读取从各对端窗口中取出自己所需的**一个字**——无批量传输、无固定宽度要求，
`[NR]` INT32 向量就是该窗口需要的全部内容——并在**读取方**做钳制
（`recv_counts[src, 0] = clamp(send_counts_of[src][my_rank], 0, MAX_RECV)`）。
整个交换由**两轮信用屏障**守护：Barrier A（拉取前）证明所有 rank 已暂存计数，
且都已消费上一次调用的接收窗口；Barrier B（推送后）证明每个对端都已读完本 rank
的计数并完成推送，方可返回。
InCore composite 通路先原子清零本地接收计数，并向所有对端宣布就绪。对于每个非自身
目标，先等待该目标就绪，再通过 `pld.system.notify`（AtomicAdd）把钳制后的正计数
发布到其 `recv_counts[my_rank, 0]`，然后推送载荷。零行目标保留接收方清零后的值，
无须发布计数或传输载荷。最后通过 `Ge(2)` 屏障确认交换完成。清零和发布均使用原子更新：标量存储会写回整条缓存行，可能覆盖相邻的
计数或信号。推送只传输这么多行——传输形状是运行时
的 `[rows, SIZE]`，而非编译期容量——因此填充行不会经过链路。调用结束之后接收方用
`recv_counts[src, 0]` 识别有效行；其容量槽的其余部分根本不会被写入。窗口内存
不*保证*清零，且可能在同一进程内残留，因此这些未触及的字节是未定义的。

> [!WARNING]
> **先按 `recv_counts` 裁剪，再对容量块做算术运算。**
> 未触及的尾部是*未初始化*的，因此可能解码为 **NaN 或 Inf**——而不只是一个
> 错误但有限的数值。这是**性质**的改变，而不仅仅是数值的改变：此前的满容量
> 推送会把发送方的多余行留在那里，那些始终是有限的 FP32。若代码先在稠密的
> `[NR*MAX_RECV, SIZE]` 块上做归约或其他运算、*之后*才用 `recv_counts` 掩码
> ——这正是 MoE dispatch 的自然写法——那么它此前是正确的，现在会把 NaN 传播
> 到本来有效的行中。请先掩码，再计算。

钳制是双侧的，其下界在两处都起作用：一是避免负的 `send_counts` 变成负的传输
范围；二是由于发布的计数就是同一个钳制后的值，负的 `send_counts[dest]` 现在
会发布 `recv_counts = 0`，而不是那个负数本身。两条路径同步改动，因此在负输入
下仍然逐字节一致。

InCore 路径是一个 `pld.tile.put`，其传输形状为运行时计数，通过静态
`[1, SIZE]` 暂存 tile 送入 TPUT 引擎自动分块；PTOAS 接受 `pto.comm.tput` 上的
动态 partition-view 维度（`TPutOp::verify` 传入 `AllowDynamicPartitionView`），
且由于暂存 tile 是显式的，不需要 `chunk_rows` 属性。HOST 路径的内核在入口根据
运行时 rank 数推导 `MAX_RECV`（`target.shape[0] / nranks`），因此始终与实际运行
的设备数一致。两条路径应用完全相同的双侧钳制和相同的 `[rows, SIZE]` 传输范围，
在链路上保持逐字节一致。

**InCore composite**（`LowerCompositeOps`）：上述原语在芯片内核中被分解为
`pld.tile.put` + `pld.system.notify`/`wait`。

`core_num` 是请求的 AIV block 上限 `L`。**同一次交换中，所有参与的 rank 必须传入相同的正整数 `L`。**
不同次交换可以使用不同的 `L`。设目标通信域的 rank 数为 `P`，当 `L < P` 时，启动块数 `B = L`；
否则，`B` 为不超过 `L` 的最大 `P` 的倍数。
它是真正的动态参数（`int | Scalar[INDEX]`，与
`pld.tensor.remote_store` 的 `peer` 参数模式一致），因此同一个编译产物可服务任意
`L`，无需重新编译：`L` 与 `B` 都不会进入 builtin 变体名。

在 HOST 路径上（RFC #2521 K2），该映射在具化后的入口处应用——入口是唯一的
`L -> B` 位置：它由 rank 数与 `core_num` 推导 `B`，在提交 AIV 任务**之前**以显式
运行时参数错误拒绝宽度小于 `B` 的 signal，并严格启动 `B` 个 block
（`require_sync_start`）。上文按 block 划分的 signal 车道正是为 `B > 1` 服务。入口还会把
§13.3 列出的三个量上报给 DFX——每次调用一行 `LOG_TIMING`，携带 `requested_core_num=L
launched_core_num=B active_lanes=min(B, stride) lanes_per_peer=K`（`B < NR` 的 stride 模式下为 `0`）以及 rank 数，位于默认日志阈值——
因此启动宽度可直接从设备日志读出，而无需从数据通路上推断。

HOST/CHIP 共用的 builtin 在每个 AIV 上使用两个 32 KiB UB 暂存缓冲区
（共 64 KiB，与载荷 dtype 无关）。大传输通过 TPUT 双缓冲（ping-pong）
重叠下一块的读取与上一块的写出。能放入单个缓冲区的小传输走单次搬运路径；
两个缓冲区的有效列数都受实际载荷或尾块长度限制，不会传输未使用的容量。

已准入的 block 会**划分工作**（RFC #2521 K3）：

- `B >= NR` —— peer × length：每个 peer 有 `K = B / NR` 个 lane，block `idx` 拥有
  `(peer, lane) = (idx / K, idx % K)`。每个 lane 推送该 peer 有效载荷的一段
  **连续**子区间（按 `ceil` 切分，内部边界按 32 字节向上取整——即 RFC 的
  `SplitAligned`——因此每个 lane 的 TPUT 都从 32 字节对齐地址开始，仅末段可能参差；
  绝不按 chunk 交错），因此 `K = 1` 退化为此前的全区间推送，链路形态
  （`[rows, SIZE]` 的扁平 TPUT）保持不变。
- `B < NR` —— 每核多 peer：block `idx` 拥有 peer `idx, idx + B, idx + 2B, …`，
  各自推送完整区间。

计数仍为两侧截断的 pull，但 pull 由每个 rank 的单一 block 拥有（`recv_counts`
是 `NR` 个相邻 `int32`，可能跨越一条或多条 64 字节缓存行；将它的写入分散到多个
block 会触发缓存行写回互相覆盖的缺陷类）。屏障、credit 与内核 ABI 均不变；每个 lane 的
完成面仍是 `AtomicAdd(-2)` 的自清零 credit 车道。

InCore 复合路径只接受编译期的 `core_num = 1`，其他取值会被直接拒绝，并在诊断
信息中指明 CHIP 路径。下文的 CHIP/L2 路径两种形式都接受。CHIP 编排取 `P = signal.shape[0]` 计算
`B = CalAllToAllVBlocks(P, L)`，signal 视图行数须等于目标通信域的 rank 数。字面量上限在降级时折叠，动态上限在提交前计算。详见
[`44-lower_l2_tensor_collectives.md`](passes/44-lower_l2_tensor_collectives.md)。

**CHIP builtin**（`LowerL2TensorCollectives`）：同样的调用写在下一层——CHIP
`Orchestration` 函数体中，而不是 `host_orch` 中。它会被改写成对合成 AIV kernel 的
调用，该 kernel 由 HOST 路径使用的*同一份* builtin 模板渲染而来，因此链路行为完全
一致，差别只在派发结构：该集合通信成为调用方自身 pipeline 中的一个 AIV task——不按
设备扇出，也不产生嵌套 L2 dispatch——并通过普通 TensorMap 依赖与前后计算排序。参见
[`44-lower_l2_tensor_collectives.md`](passes/44-lower_l2_tensor_collectives.md)。

**HOST builtin**（`LowerHostTensorCollectives`）：同样的 5 参数调用，在
`host_orch` 函数中发起时，会按设备下降为 `builtin.tensor.all_to_all_v`——
一个内核内 TPUT 的 AIV builtin，遵循与 `builtin.tensor.all_to_all` 相同的模式。
在这一层，`input` 与 `send_counts` 都必须是窗口绑定的 `DistributedTensor`（比
composite 的 `AsTensorTypeLike` 更严格，这是 HOST 派发代码生成强制要求的——
它只支持窗口绑定或 tile 参数）——五个操作数（`input`、`target`、`signal`、
`send_counts`、`recv_counts`）必须两两解析到不同的窗口分配（任意一对发生别名
都是跨进程竞争：data 与 data 之间是 TPUT 覆盖，data 与 control 之间是
notify/count 写入与内核读取竞争，control 与 control 之间是 notify 与 count
发布竞争）。内核在入口把 `MAX_RECV` 推导为 `target.shape[0] / nranks`（运行时
通信域大小），因此块布局始终与实际运行的设备数一致——不再需要
`signal.shape[0]` 与设备数**精确相等**的要求，也不再需要按 `MAX_RECV` 进行
variant 混入。暂不支持在 `host_orch` 的 `for`/`while` 循环内调用——这是编译器的
限制（动态重复调用需要循环携带的窗口生命周期管理，本编译器尚未建模），而不是
信号本身的性质：信用屏障可跨顺序调用复用，InCore 调用支持 rank 间一致执行的循环。

### `pld.tensor.allreduce`

```text
pld.tensor.allreduce(src, *, op: ReduceOp = ReduceOp.Sum, mode: str = "mesh", core_num: int = 1) -> DistributedTensorType(src)
pld.tensor.allreduce(src, signal, *, op: ReduceOp = ReduceOp.Sum, mode: str = "mesh", core_num: int | Scalar[INT16] = 1) -> DistributedTensorType(src)
```

InCore 路径将完全有效的 packed mesh 目标视为一个逻辑 `[1, N]` 线性流，并按最大
16 KiB 的 UB 块处理。若静态已知的 `N` 小于该预算，物理块宽度会收缩到能够
覆盖 `N` 的最小 32-byte 对齐宽度；更大或动态的输入仍使用最大块宽。最后一块保持所选物理宽度不变，同时携带
`valid_shape=[1, min(chunk, N-offset)]`，因此任意元素数量都不会越界读写。

对于 InCore mesh 降级，如果 packed ND 目标的 partial `TensorView.valid_shape` 能通过折叠
leading dimensions 表示为单个 2D 矩形，且静态有界的物理 tile 可放入一个 16-KiB
chunk，Pass 会保留该元数据，并沿用单矩形路径只归约这个矩形。符号型有效范围会在
源 tensor 的物理矩形能放入预算时回退使用该物理矩形；过大的 partial 矩形、strided 目标、DN partial view
和无法按该方式表示的 partial 区域会被明确拒绝。

任何在降级后仍为符号表达式的目标范围或 partial-valid 范围，都必须在 kernel 中
通过标量参数、循环变量或物理 Tensor shape 参数获得运行时绑定；仅出现在类型元数据
中的符号会在 PTO codegen 阶段被拒绝。完全动态的物理目标维度由该 Tensor 参数绑定。

对所有参与 rank 的窗口绑定 `src` 切片做原地 all-reduce，并返回与 `src`
相同的类型。`mode` 关键字选择降级算法：

- **`"mesh"`（默认）** — 全对全直接交换，O(P) 个 HCCL 窗口。信号 shape
  `[NR, 1]`（每 rank 一个槽位）。ready 屏障（generation 1）之后进入 chunk
  循环；每个 chunk 执行 `remote_load+accumulate`，再对本调用局部的
  generation 做屏障，最后才 store-back，从而避免写后读 (WAR) 竞态。自清理
  尾声随后把本次调用的总信用数减回每个 cell（参见
  [屏障-信号协议](#屏障-信号协议)），因此调用完成后 signal 恢复为全零。
- **`"ring"`** — NCCL 风格的分块 reduce-scatter + allgather 调度，
  O(1) 个 HCCL 窗口。信号 shape `[2 * (NR − 1), NR]`（每轮 ring 一行，
  每 rank 一个槽位）。packed ND 目标会被视为逻辑 `[1, SIZE]` 线性流；
  partial valid box 必须是连续的 row-major 前缀。降级会保留完整的物理
  `[1, product(target.shape)]` 视图，并把逻辑前缀记录为
  `TensorView.valid_shape=[1, product(target.valid_shape)]`。
  FP32 使用均衡的 `floor(i * SIZE / NR)` 边界；FP16 会把每个内部边界向上
  对齐到 16 个元素（32 字节）并限制在 `SIZE` 内，因此每个非空 segment 都从
  MTE 安全地址开始，同时不改变用户可见的 packed 布局。很短的输入仍允许空
  segment。每个 segment 再按最大 16 KiB 的物理 subchunk 处理；FP16 尾块只把
  remote load 的物理读取范围向上对齐到 32 字节，并在归约或写回前恢复逻辑
  `valid_shape`。每个 subchunk 在 store-back 前都使用本调用局部的 ready
  和 read-complete generation 做屏障，从而避免写后读 (WAR) 竞态。自清理
  尾声随后把本次调用的总信用数从 signal 的每一行中减去。

只有 HOST mesh 可以省略 `signal`，包括在 `for` 和 `while` 循环中。
[`SynthesizeAllReduceSignals`](passes/49-synthesize_allreduce_signals.md)
在循环外为每个数据缓冲区合成一个 INT32 信号窗口，其宽度取该缓冲区上所有
省略信号的调用中最大的 `core_num`。[自清理屏障协议](#屏障-信号协议)允许按序复用信号。

InCore 的 mesh 和 ring、HOST 和 CHIP 的 mesh 内核均支持 FP16 和 FP32，
归约运算可选 `ReduceOp.Sum`、`Max`、`Min` 和 `Prod`。InCore 按 UB 容量分块，
将 FP16 远端尾块的读取范围向上对齐到 32 字节。mesh 内置内核对 FP16 和 FP32
尾块读取均做 32 字节对齐。两者均保留逻辑大小。HOST ring 只支持 FP32 `Sum`，
要求显式传入形状为 `[2 * (NR - 1) + 1, NR*S]` 的 INT32 信号，额外一行用于返回屏障。

#### HOST 和 CHIP 多核 AllReduce（`core_num`）

`core_num` 指定**每个 rank** 实际启动的 AIV block 数。HOST 为每个 rank 下发一个
内置编排任务。在 CHIP 编排中，
[`LowerL2TensorCollectives`](passes/44-lower_l2_tensor_collectives.md#mesh-allreduce)
将 mesh 或 [ring](passes/44-lower_l2_tensor_collectives.md#ring-allreduce) 内核作为一个任务插入当前流水线。CHIP 要求数据和信号使用独立、完整且连续的窗口。

```python
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)
```

| 约束 | 规则 |
| ---- | ---- |
| 取值 | Python 正整数（默认 `1`）。CHIP 也支持[运行时 `Scalar[INT16]`](passes/44-lower_l2_tensor_collectives.md#allreduce-launch-width) |
| 调度 | HOST 和 CHIP 的两种模式均支持多核。HOST 要求静态核数 |
| 容量 | 不超过 backend 的 AIV 核数（经 `rt_submit_aiv_task` 提交，一个 block 对应一个 AIV 核） |
| InCore | 必须保持 `1`。InCore collective 是单 block 的；位于多 block `pl.spmd` launch 中的会被 `LowerCompositeOps` 拒绝。位于 launch wrapper 函数体（被 launch 的 kernel 之外）的集合通信无论宽度为何（包括 `1`）都会被拒绝，因为 codegen 只发出 wrapper 的内层调用 |

**HOST 和 CHIP ring。** 仅支持 FP32 `Sum`。INT32 信号的形状为 `[2*(P-1)+1, P*S]`，
其中 rank 数 `2 <= P <= 16`，`S >= core_num`。block `b` 使用每行的
`[b*P, (b+1)*P)` 列，在每个 rank 分块内轮转处理 256 元素的 tile。CHIP 要求静态信号形状。
AIV 内核在传输前根据实际通信域检查信号布局，布局不匹配会使本次执行失败。

**Mesh 信号布局。** signal 是 peer-major、lane 连续的
`[world_size, signal_stride]` 矩阵，且 `signal_stride >= core_num`。block `b` 在
`signal_base + peer * signal_stride + b` 上等待，并在
`signal_base + my_rank * signal_stride + b` 上通知 peer `p`，因此每个
`(peer, block)` 组合拥有一个独立计数器。rank-1 `[world_size]` signal（stride 为
1）仅在 `core_num == 1` 时有效。显式信号可以包含额外的空闲槽位。

**Mesh 内核切分。** block 以 block-cyclic 方式拥有 256 元素 tile：block `b` 处理
tile `b, b + C, b + 2C, ...`（`C` 为启动的 block 数），因此任意两个 block 不会
触碰同一个 chunk。每个 block 执行一次 ready barrier，然后每个 chunk 执行一次
read-done barrier。该 per-chunk barrier 必须保持在 store **之前**：否则某个 rank
可能在另一个 rank 上对应的 block 完成 remote load 之前就覆盖了自己的源 chunk。
没有数据的 block 仍会执行 ready barrier，从而保持跨 rank 对称，也允许
`core_num` 超过 chunk 数量。索引达到或超过 `signal_stride` 的 block 没有可用
lane，会直接退出而不参与 barrier；由于各 rank 的 `signal_stride` 一致，所有 rank
退出的是同一批 block，协议依然对称。

**为什么用一个 SPMD grid 而不是 `pl.parallel`。** `pl.parallel(N)` 会产生 `N`
个独立 task，每个都有自己的 TaskId 和调度生命周期，对这种原地集合通信并不安全：
不同 rank 可能以不同顺序调度 chunk task，因此等待另一 rank 对应 chunk 的 task
可能死锁；而且共享 InOut window 上保守的依赖分析往往会把它们串行化。单个 SPMD
grid 避免了这两个问题 —— `require_sync_start` 让所有 block 一起准入，
`block_idx` 在每个 rank 上给出确定且互相匹配的划分。它是单卡准入保证而非跨 rank
的全局同时启动；跨 rank 的启动偏差由 ready barrier 吸收。

### `pld.tensor.allgather`

```python
target = pld.tensor.allgather(local_data, target, signal)  # CommEngine.Default
target_sched = pld.tensor.allgather(x_sched, target_sched, signal_sched, engine=pld.CommEngine.CCU_SCHED)
target_ms = pld.tensor.allgather(x_ms, target_ms, signal_ms, engine=pld.CommEngine.CCU_MS)
```

HOST 路径同时接受 `core_num` 关键字（默认 `1`）；见下方 **HOST 多核** 语义，介绍其激活的按目的端 peer 切片分区协议。

```text
pld.tensor.allgather(local_data, target, signal, *, engine=pld.CommEngine.Default,
                     core_num: int = 1) -> DistributedTensorType(target)
```

每个 rank 提供一行 `[1, SIZE]`。调用返回绑定到窗口的 `DistributedTensor` 目标张量，其中按 rank 顺序存放全部 `NR` 行。输入和目标使用独立缓冲区可避免跨 rank 数据竞争。

| 引擎与执行层级 | 输入 | 必传 INT32 信号窗口 | 搬运方式 |
| -------------- | ---- | ------------------- | -------- |
| `Default`，HOST | DistributedTensor 暂存窗口 | `core_num == 1` 时为 `[NR]`，否则为 `[NR, signal_stride]` 且 `signal_stride >= core_num` | 内建算子将本地行推送到各对端；`core_num > 1` 时按目的端 peer 范围分区 |
| `Default`，InCore | 本地 Tensor | `[NR, 1]` | `pld.tile.put` 写入各对端的第 `my_rank` 行，随后执行屏障并清理信号 |
| `CCU_SCHED`，CHIP | BF16 DistributedTensor 窗口 | `[NR, 1]` | CCU 直接写入对端 HBM |
| `CCU_MS`，CHIP | BF16 DistributedTensor 窗口 | `[NR, 1]` | CCU 经 MS 暂存后写入对端 HBM |

**CCU 通信域。** Ascend950（`a5`）通过 Simpler 的域绑定 ABI v2 支持 2–64 个 rank 上的 CHIP 直线调用。输入、目标和信号必须是同域、形状为静态正整数的完整连续 ND 窗口。信号窗口参与任务依赖，跨 rank 握手由 CCU 通道完成。在同一组 worker 上使用两种 CCU 模式时，每种模式各用一组独立的三个窗口。详见 [CCU 降低与执行](passes/44-lower_l2_tensor_collectives.md#ccu-allgather)。

**HOST 多核（`core_num > 1`）。** `core_num` 选择 HOST allgather builtin 使用的 AIV block 数。与 broadcast / reduce_scatter 的 block 按 data-row 的 tile 范围分区不同，allgather 的 block 按**目的端 peer 范围**分区：`active_blocks = min(block_num, signal_stride)` 中的 block `b` 拥有 peers `[b * NR / active_blocks, (b + 1) * NR / active_blocks)`，仅向其切片内的对端推送本 rank 的分块。当 `NR % active_blocks != 0` 时切片大小可以不等，"包含自身（HCCL identity）" 的 push 自然归属于含有 `my_rank` 的切片所对应的 block。barrier 采用对称 per-block 拓扑：block `b` 在每个对端的 lane `[r, b]` 发布，并在本地 `[peer, b]` 上等待每个对端；跨 blocks `0..active_blocks-1` 的聚合证明"每个 rank 的每个 block 均已完成"。`core_num` 必须是正的编译期 int，且不超过所配置 backend 的 AIV 核数。InCore 调用必须保持 `core_num == 1`；位于多 block `pl.spmd` launch 中的 InCore collective 会被 `LowerCompositeOps` 在编译期拒绝。

**形状约定。** 推导器按结构（而非编译期常量）比较 `target.shape[1]` 与 `local_data.shape[1]`，因此两侧共享的符号是可接受的——运行时分块宽度亦然。轨道的 `[TP, width * D]` 形式因此合法；`[TP * width, D]` 则不然，会在 IR 构造阶段以 *"target SIZE must equal input SIZE"* 被拒绝。

**默认路径的形状约定。** 目标形状为 `[NR, SIZE]`。目标末维与输入末维必须结构相等，可以是两者共用的运行时分块宽度。输入行宽为 `width * D` 时使用 `[TP, width * D]`。`[TP * width, D]` 会在 IR 构造时报 *“target SIZE must equal input SIZE”*。

**类型约定。** 推导器由两条执行路径共用，因此接受两者所需的形式：`local_data`
可以是普通 `Tensor` **或** `DistributedTensor`（HOST builtin 经 `[1, SIZE]` 的
`DistributedTensor` 暂存窗口提交；InCore 传入普通分块）；`target` 必须是窗口绑定的
`DistributedTensor`，形状 `[NR, SIZE]`；`signal` 必须是 INT32，形状为 **`[NR]`**
或 **`[NR, signal_stride]`**（`signal_stride` 为正整型常量）——上文所述的路径限制仍然生效
（HOST 的 rank-2 形状需 `signal_stride >= core_num`；InCore 固定要求 `[NR, 1]`）；
且 `local_data` 与 `target` 必须是不同缓冲区——让二者别名会造成跨进程数据竞争。

InCore 下降在一点上比推导器更严格：其屏障按 rank 索引一格，因此要求 `signal`
为二维 `[NR, 1]`（`ValidateMeshSignalShape`）。所以 `[NR, 1]` 同时满足两条路径，
而一维 `[NR]` 仅适用于 HOST。为 ring `allreduce` 设计的信号（`[2*(NR-1), NR]`）
在 InCore 路径上不能与本集合通信算子共用；在 HOST 路径上也不能共用当 `NR != 2`；
在 `NR = 2` 时该形状等于 `[NR, 2]`，HOST 仅在 `core_num <= 2` 时接受。

**默认 InCore 降低（lowering）。** `pld.tile.put` 使用最多 16 KiB 的中转缓冲区，对静态和运行时宽度执行分块搬运。符号维度须绑定到内核标量、循环变量或实际张量的形状参数，供 PTO 代码生成使用。屏障为每个 rank 索引一个信号槽。ring allreduce 的 `[2*(NR-1), NR]` 信号应使用独立窗口。详见 [allreduce 的分块规则](#pldtensorallreduce)。

### `pld.tensor.reduce_scatter`

```text
pld.tensor.reduce_scatter(target, signal, *, op: ReduceOp = ReduceOp.Sum,
                          core_num: int = 1) -> DistributedTensorType(target)
```

`target` 形状为 `[NR, SIZE]`，每个 rank 在调用前暂存全部 `NR` 个 chunk；调用后 rank `r` 的行 `[r, 0:SIZE]` 持有所有 rank 上 chunk `r` 的逐元素归约结果（按 `ReduceOp` 取 Sum/Max/Min/Prod）。在 HOST 路径上，signal 可以是 rank-1 `[NR]`（仅当 `core_num == 1`）或 rank-2 `[NR, signal_stride]`（第二维为常量且 `signal_stride >= core_num`）；InCore 路径要求 `[NR, 1]`。

对于 HOST 调用，`core_num` 选择 reduce-scatter builtin 使用的 AIV block 数（HOST 多核 launch，与 allreduce 一致）。它必须是正的编译期 int，且不超过所配置 backend 的 AIV 核数；builtin 以 `require_sync_start` 提交，因此超额 launch 会在准入前被拒绝，而不是挂死。InCore 调用必须保持 `core_num == 1`；位于多 block `pl.spmd` launch 中的 InCore collective 会被 `LowerCompositeOps` 在编译期拒绝。多核请使用 HOST `core_num` 路径或 managed CHIP/L2 rail。

该行按不超过 16 KiB 的 UB chunk 遍历。静态且按 32 字节对齐的 `SIZE` 能放进一个 chunk 时沿用单 tile 路径（ready 屏障、peer 循环、post-reduce 屏障、store、尾声）；更大的 `SIZE`、未按 32 字节对齐的 `SIZE` 或符号化 `SIZE` 走分块路径：一个 ready 屏障，随后每个 chunk 在 generation `2 + chunk_index` 上做一次自己的读完成屏障，末尾不整齐的 chunk 以 `valid_shape = min(chunk_cols, SIZE - offset)` 承载。两种路径都用自清理尾声恢复 signal（见[屏障-信号协议](#屏障-信号协议)），因此同一个 signal 可用于连续调用。

分块是让大 `SIZE`、未对齐 `SIZE` 或符号化 `SIZE` 得以表达的前提：单 tile 形式会把整行分配成一个 VEC tile，真实负载下会超出 VEC 预算，且行字节宽度不是 32 字节对齐时会被 PTOAS 拒绝。因此，小于一个 chunk 但未按 32 字节对齐的静态 `SIZE` 也走分块路径：它把物理 chunk 宽度向上取整到对齐范围，并用 `valid_shape` 保留逻辑宽度。符号化 `SIZE` 必须由 kernel 标量、循环变量或物理 tensor 形状参数在运行时绑定。

### `pld.system.notify`（TNOTIFY）

```text
pld.system.notify(target, peer, offsets, value, *, op: int) -> Unknown
```

把 `value` 写入 `peer` rank 的 `target` 信号槽位（一个窗口绑定 `DistributedTensor`,
通常是一维 INT32 "信号矩阵"）。`op` 选择原子加还是 set（见 `NotifyOp`）。

Verifier：`target` 必须是 `DistributedTensorType`；`peer` 与 `value` 必须是
`ScalarType`；`offsets` 必须是 rank 等于 target rank 的 `MakeTuple`。

### `pld.system.wait`（TWAIT）

```text
pld.system.wait(signal, offsets, expected, *, cmp: int) -> Unknown
```

阻塞直到本 rank 自身的 `signal` 信号槽位相对 `expected` 满足 `cmp` 谓词
（见 `WaitCmp`）。

Verifier：`signal` 必须是 `DistributedTensorType`；`expected` 必须是
`ScalarType`；`offsets` 必须是 rank 等于 signal rank 的 `MakeTuple`。

### `pld.system.defer_wait`（Simpler 延迟完成）

```text
pld.system.defer_wait(signal, offsets, expected, *, cmp: int) -> Unknown
```

把本地 counter 条件注册后立即返回，不发出 `pto.comm.twait`。waiter kernel 可以结束并
释放物理 AIV，但 Simpler 会延迟这个普通 TaskId 的完成，直到所有条件就绪；kernel
不会被恢复。

当前实现只接受直接作为参数传入、绑定 window 的 INT32 `DistributedTensor`，采用 ND/DN
寻址，offset 与 threshold 为整数/index，且仅支持 `WaitCmp::kGe`。slice/view/SSA alias、
NZ layout 与零维 signal 都会被拒绝。storage 是 INT32，但按无符号 `>=` 轮询；threshold
和发布值必须在 `[0, INT32_MAX]` 内单调前进，`-1` 会呈现为 `UINT32_MAX` 并错误满足。
每个 task 最多注册 64 个条件；scheduler 同时最多跟踪 64 个延迟 task，这是另一限制。

Scope outliner 要求 waiter 是专用、顶层、单 block 的 pure-AIV `pl.at(CORE_GROUP)`，
不能带 predicate 或 `allow_early_resolve=True`。registration 之间可执行纯标量
bookkeeping/control flow；一旦开始 registration，不能再执行 `tensor.read`、payload/cache
操作或其他通信。跨分支合并或跨循环迭代传递的标量同属 bookkeeping —— `ConvertToSSA`
为它们插入的 phi / iter_arg yield 会被接受；不注册任何条件的循环也允许存在，且无需静态
可知的 trip count。没有 continuation 的末端 waiter 可以 fire-and-forget，无需捕获 TaskId。
未标记而直接从 `@pl.jit.incore` / AIV 使用仍会被拒绝，因为它绕过了已验证的 single-block
task launch 与 runtime `AsyncCtx` 契约。以编程方式构造且携带内部 waiter marker 的 IR，只有
在完整 waiter body 与 orchestration call-site 契约重新验证通过后才会被接受。

Continuation 继续使用普通 `deps=[wait_tid]`，不引入第二种依赖类型。Simpler 在 counter
就绪前扣留普通 TaskId fanout，之后正常派发 consumer 并执行标准 task-start cache
invalidation。producer 仍必须先让 payload 可见再发布 signal；waiter 也必须禁止 early
resolve，避免 consumer 在 readiness 之前被取得。

Codegen 把经过检查、展平的 offset 与原始 dispatch arguments 传给 wrapper adapter；
adapter 取得 `AsyncCtx`、注册 counter `CompletionToken`，并 flush 注册或错误状态。旧的
`pld.system.wait` / `pto.comm.twait` 路径保持不变。完整编程契约与示例见
[分布式原语指南](../user/distributed/02-primitives.md#延迟完成释放物理核保留逻辑任务)。

## 共享 codegen 基础设施

底层 RMA 与同步算子经由 `src/backend/ascend/pto_ops_distributed.cpp` 和
`src/codegen/pto/pto_codegen.cpp` 中的 PTO codegen 辅助函数下降。共享的可复用部件
—— 使每个算子的下降都不携带专门的 peer 算术 —— 如下：

| 辅助函数 | 作用 |
| -------- | ---- |
| `PTOCodegen::EmitCommRemoteOffsetInline` | 在调用者自身的 `func.func` 内**内联**发出 `CommContext` 读取与字节到元素的除法,把 `(ctx, peer)` 转为 peer 窗口切片的元素偏移。不再发出模块级辅助函数：cube+vector 混合 kernel 组是同一个 MLIR module（同时含 AIC 与 AIV 函数）,而不带 `pto.kernel_kind` 的辅助函数会让 PTOAS 的分段包装把其带返回值的 `return` 留在 `__DAV_VEC__` 保护之外 |
| `EmitCommRemoteView` | 在调用点发出内联 peer 偏移 + `addptr` + `make_tensor_view`,得到 peer 寻址的视图（被 `remote_load`、`get` 的 `src` 和 `put` 的 `dst` 使用） |
| `EmitPartitionViewPTO` | 用给定 offsets/sizes 把 tensor view 包成全切片 `partition_view`（被每个算子的本地与 peer 操作数使用） |
| `ResolveDistTensorBinding` | 把 `DistributedTensor` 实参解析为其 codegen 绑定（类型 + 窗口变量） |
| `AsTensorTypeLike` | kind-trait 向下转换,在统一读取视图 element/shape 信息处同时接受 `TensorType` 与 `DistributedTensorType` |

本地与远程的拆分是有意的：*本地* PTO 操作数（如 `get` 的 `dst`、`put` 的
`src`、`wait` 的 `signal`）复用 `EmitMakeTensorViews` 已创建的 tensor view,无
peer 算术；而*远程*操作数
（如 `remote_load` 的 `target`、`get` 的 `src`、`put` 的 `dst`）则经由
`EmitCommRemoteView`。`defer_wait` 同样是本地操作，但其 adapter 接收直接参数 base
与经过检查、展平后的逻辑 element offset，而不是 PTO tensor view。

## 流水线集成

通信域与其槽位分配由
[`MaterializeCommDomainScopes`](passes/50-materialize_comm_domain_scopes.md) pass 完成。该 pass 将每个
host_orch 函数体包裹进嵌套的 `CommDomainScopeStmt` 节点（按推断出的通信域逐层嵌套），并产生运行时据以
绑定物理缓冲的按窗口 `WindowBuffer` 记录。
分布式 codegen 将每个槽位的物理分配向上取整到 64 字节，并对补齐后的大小求和作为通信域窗口大小。
`CommBufferSpec.count` 和 `DistributedTensor` 的 shape 保留逻辑范围。这使独立槽位位于不同的 A2/A3 数据缓存行：
标量写入后的 DCCI 会写回整条 64 字节缓存行，不应覆盖相邻 signal 槽位的 credit。
该补齐同时满足 32 字节远端传输的对齐和尾部空间要求。
随后 [`LowerHostTensorCollectives`](passes/52-lower_host_tensor_collectives.md) 会在最终
`Simplify` 之前把 host-level tensor collectives 降为内部 builtin chip dispatch。

## 测试

- **IR / parser**：`tests/ut/ir/parser/test_remote_load.py`、
  `tests/ut/ir/parser/test_remote_store.py`、`test_system_ops.py`、
  `test_get_op.py`、`test_put_op.py`,以及
  `tests/ut/ir/test_distributed_ops.py` 中的 negative verifier 覆盖。
- **Codegen**：`tests/ut/codegen/distributed/test_distributed_pto_codegen.py`。
- **端到端（ST）**：`tests/st/distributed/test_l3_allreduce.py`（mesh allreduce；
  动态秩维 ``NR = pl.dynamic("NR")``；默认 **P=2**，任意四卡跑 **P=4**，例如
  ``--device=0,1,2,3`` 或 ``--device=0-3``）、`test_l3_allgather.py`、
  `test_l3_reduce_scatter.py`、`test_l3_broadcast.py`（三者同样采用动态 NR，
  P=2/P=4）、`test_l3_tensor_allreduce_intrinsic.py`、
  `test_l3_tensor_allreduce_ring_intrinsic.py`、
  `test_l3_tensor_allgather_runtime_width.py`（运行时范围的 composite allgather：
  一次编译在三种不同范围上执行）、
  `test_l3_tensor_reduce_scatter_intrinsic.py`、
  `test_l3_tensor_reduce_scatter_chunked.py`、
  `test_l3_tensor_reduce_scatter_runtime_size.py`（一次编译在运行时范围 1001 / 12288 / 12289 上执行）、
  `test_l3_allreduce_ring.py`（手写 ring RS+AG）、
  `test_l3_host_tensor_allreduce.py`、`test_l3_host_tensor_allreduce_ring.py`、
  `test_l3_ep_dispatch_combine.py`、`test_l3_notify_wait.py`、
  `test_l3_tensor_all_to_all_v_intrinsic.py`（InCore composite）、
  `test_l3_host_tensor_all_to_all_v.py`（HOST builtin）、
  `test_l2_tensor_all_to_all_v.py`（CHIP builtin），以及
  `tests/st/distributed/` 下其他 L3 ST。**Put/Get 端到端权威契约** 已启用：
  `test_l3_put.py`（环形覆写、行偏移 put、原子加 put、分块/流水 transfer ✅）、
  `test_l3_get.py`（环形读、行偏移 get ✅）、以及 `test_l3_remote_store.py`
  （tile 级子视图 push ✅，以及 tensor 级*计算值* push ✅）。Deferred completion 由
  `test_l3_deferred_completion.py` 覆盖：A2/A3 AIV 饱和与退核、counter 已就绪时的
  注册复用、A5 跨 rank 正确性、持久窗口单调 epoch，以及普通 TaskId 依赖门控。
  其他通信 ST 采用由 notify/wait 和集体 ST 建立的
  `pld.system.notify` / `pld.system.wait` 握手模式。

## A3 RDMA 显式 Tile 与 defer

使用调用方提供 scratch 的显式 RDMA session 提交 Tile PUT/GET，并通过
`defer_wait_event` 登记任务完成条件。完整语义、scratch 要求和限制见
[RDMA 异步接口](distributed_async.md#a3-rdma-显式-tile-与-defer)。
