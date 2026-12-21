# L3 持久执行

通常情况下，准备好的分布式程序会复用同一个 Simpler worker，但每次 dispatch
仍会重新进入一次 `Worker.run()`。因此，包含通信窗口的程序会在每次调用时申请并
释放 CommDomain。

使用 `persistent=True` 可以在 prepared worker 的整个生命周期内保留 generated
CommDomain：

```python
with decode.prepare(persistent=True) as worker:
    for _ in range(100):
        worker(x, weights, output)
```

持久模式需要显式开启，默认的 `prepare()` 行为保持不变。

## 生命周期

生成的 HOST 入口每轮调用 `orch.get_or_allocate_domain`，传入
`retain_after_run=persistent`。Simpler 校验域配置，并将每次使用登记到当前 Run 的完成栅栏。
复用已有句柄时也会登记。

| 入口 | 默认设置 | 生命周期 |
| ---- | -------- | -------- |
| 单次调用或 `compiled.prepare()` | `persistent=False` | Simpler 在 Run 完成后释放域，下次运行重新分配窗口。 |
| `compiled.prepare(persistent=True)` | 显式开启 | Worker 保留域直到关闭。 |
| `exported.bind(...)` | `persistent=True` | 调用方可在相关 Run 完成后释放句柄，也可由 Worker 关闭时回收。传入 `persistent=False` 可逐轮分配。 |

## Window 内容

持久化的 Host 和 Device 窗口会保留上轮内容。Simpler 每次分配只执行一次初始化。
程序需要重置信号、递增轮次计数或采用其他方式识别新数据。例如，上一轮通知使计数器达到 1 后，
下一轮继续等待计数器达到 1 可能立即返回，导致程序读到旧数据。

## 多 compiled program

持久模式支持现有的 multi-program prepared worker：

```python
with prefill.prepare(extra_compiled=[decode], persistent=True) as worker:
    worker.run(prefill, prefill_x, weights, kv_cache)
    worker.run(decode, decode_x, weights, kv_cache)
    worker.run(decode, decode_x, weights, kv_cache)
```

Domain 按 `(compiled program, generated domain name)` 隔离。因此，即使 prefill 和
decode 都生成了 `comm_d0`，它们仍然使用不同的物理 domain。所有 prepared
program 仍须满足原有的 platform、runtime 和 device ID 兼容性检查。

`DistributedWorker.submit()` 和 Simpler 仍会串行构建 graph。请求被接受后，持久
模式与普通模式遵循相同的有界异步分发约定：PyPTO 最多发布两个 metadata frame，
实际可重叠的 device run 数量由 backend 协商出的 depth 决定。

## Runtime 依赖

PyPTO 使用 `Worker.submit()` 提交请求，在关闭 Worker 前等待所有未完成的派发结束。
Simpler 缓存域句柄并在关闭时回收。旧版 HOST 产物需重新编译以使用此调用约定。

## Worker 持有的外部通信域

已准备好的 worker 可以通过 `create_comm_domain` 建域，将命名窗口传给独立编译的
HOST 入口。每个入口以静态、连续 ND 的 `pld.DistributedTensor` 声明窗口。
每次调用传入的 `DomainTensor` 决定域和槽位。

schema 4 和 5 的分布式 metadata 按声明顺序记录形参，用 `is_distributed` 标记外部窗口。
冷加载时按这个顺序恢复 scalar 后缀。每个窗口占一个 scalar 槽，存放
buffer index。配对的隐藏 ctx 位于后缀，占三个 uint64 槽，依次为按小端编码的
8 字节 owner ID、domain ID 和 generation。这些 scalar 由 HOST 回调原有的 `TaskArgs` 传递。普通 tensor 和保留 Python 类型的 scalar 仍按名称供 HOST 切片和控制流使用。
每次运行通过当前 orchestrator 查询各个不同的 ref，按成员取命名 buffer 和设备 ctx，
每个 CHIP 派发为各个不同的域追加一个排序 buffer。HOST 编排从命名 buffer 的起点传递分布式窗口。
共用同一域的提交可以占用两个派发帧，即使两次都写同一个窗口。Simpler 按提交顺序执行设备访问。
释放域时会拒绝新使用，并在该域已接受的派发完成后回收排序 buffer。关闭 worker 会等待所有已接受的派发。冷加载时由调用方重新建立
资源，并传入对应窗口。

等待被中断时，worker 会继续持有该任务的参数和通信域。如果底层取消操作无法确认任务已经结束，worker 会保留这些资源，直到原生 worker 成功关闭。

## 绑定 HOST Tensor 数组

HOST 入口支持各个参数方向的 `pl.Array[N, pl.Tensor[...]]`。调用方提供全部
`N` 个元素，包括预先分配的 `Out` 元素。例如，一个双卡入口在
`pld.spmd([1, 0])` 中读取 `state[r]` 并写入 `out[r]`，首个分片属于 Worker 1。

```python
workers = [1, 0]
with compiled.prepare() as rt:
    state = rt.alloc_stacked_tensor(host_state, worker_ids=workers)
    out = rt.alloc_stacked_tensor(host_out, worker_ids=workers)
    rt(state, out)
    rt.copy_stacked_from(out, host_out)
```

两个 CPU Tensor 的形状均为 `[2, *local_shape]`。已准备的 Worker 校验每个分片的
归属，并保留对应的 Buffer 身份和视图偏移。已准备的 Worker 和 `exported.bind(...)`
都接受由已注册的 Simpler Tensor 组成的列表或元组。单个堆叠 CPU Tensor 或裸设备指针
缺少数组所需的元素绑定。

每次提交按逻辑 Rank 顺序保存描述符序列的快照。后续修改列表不会改变已接受任务的目标。
调用方须将已注册的存储保留到运行完成，并为并发写入提供独立的 Buffer。Simpler 在提交
Group 时按目标 Worker 校验分配身份。执行使用本机 mailbox 传输，`pld.spmd` 需要支持
`SpmdTaskArgs` 的运行时。

Worker 在进入 HOST 回调前绑定 CPU 视图、设备分片和保序 Token。在 `pld.spmd` 中使用
`StackedDeviceTensor` 时，将对应形参声明为 `pl.Array[N, pl.Tensor[...]]`。
Worker 按逻辑 Rank 顺序把分片绑定为 Simpler Tensor 元组。对于 `weights[r]`，
生成的代码将整个元组直接传给 `SpmdTaskArgs.add_tensor`。

当 CHIP 的标量参数绑定到 `pld.rank_idx()` 时，HOST 调用一次
`SpmdTaskArgs.add_scalar`，传入由逻辑 Rank 组成的常量元组。
对于 Worker 列表 `[3, 1]`，元组 `(0, 1)` 将 0 传给 Worker 3，将 1 传给
Worker 1。共享标量在每个成员的参数列表中占一个槽位。

对于包含数组的签名，Worker 在准备阶段找出每个共享动态维度出现的位置。
每次调用 HOST 前都会比较这些位置本次绑定的实际大小，即使常驻分片复用了描述符也要检查。
例如，权重元素和稠密输入都使用动态维度 `K` 时，两者本轮的 `K` 必须相等。
只出现一次的维度无需比较。

对于稠密的 `pl.Tensor`，`x[r]` 向同一接口传入原始描述符、本地形状、步长和包含填充的
行间字节距离。如果 CPU Tensor 的维数比 CHIP 描述符上限多一维，Worker 会在同一存储上
为各行建立本地视图并绑定为元组。一般的仿射切片按本次绑定的形状和步长计算。
仅负责下发的代码直接调用 Simpler，回调中无需对 Torch Tensor 做切片。

`node.graph_build` 只计量绑定完成后的回调。若要同时衡量绑定和执行的开销，
还需记录 Worker 阻塞调用的耗时。
