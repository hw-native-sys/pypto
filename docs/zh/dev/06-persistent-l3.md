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

schema 4 的分布式 metadata 按声明顺序记录形参，用 `is_distributed` 标记外部窗口。
冷加载时按这个顺序恢复 scalar 后缀。每个窗口占一个 scalar 槽，存放
buffer index。配对的隐藏 ctx 位于后缀，占三个 uint64 槽，依次为按小端编码的
8 字节 owner ID、domain ID 和 generation。这些 scalar 由 HOST 回调原有的 `TaskArgs` 传递。普通 tensor 和保留 Python 类型的 scalar 仍按名称供 HOST 切片和控制流使用。
每次运行通过当前 orchestrator 查询各个不同的 ref，按成员取命名 buffer 和设备 ctx，
每个 CHIP 派发为各个不同的域追加一个排序 buffer。HOST 编排从命名 buffer 的起点传递分布式窗口。
共用同一个窗口的两次提交可以同时占用两个派发帧。在 A5 上，一张卡可以启动下一次运行，此时其他卡可能仍在读上一次运行的窗口。
如果两次提交共享外部通信域，或复用同一持久内部通信域，PyPTO 会将前一次运行的原生句柄作为 `success_predecessor` 传入。
下一张图可以提前准备，设备执行要等所有 rank 成功完成前一次运行。
PyPTO 会先等第一次派发成功，再将对应的持久通信域视为可复用。等待前序成功的回调不能分配设备资源，
因此后一个入口还需新建内部通信域时，PyPTO 会在进入回调前等待。
释放域时会拒绝新使用，按提交顺序排空已接受的派发和仍活跃的前序任务，再回收排序 buffer。
等待后继任务时会先核对前序结果，两次等待共用一个超时预算。即使前序任务的槽位已被复用，仍会保留导致后继任务取消的原始错误。关闭 worker 会等待所有已接受的派发。冷加载时由调用方重新建立
资源，并传入对应窗口。

等待被中断时，worker 会继续持有该任务的参数和通信域。如果底层取消操作无法确认任务已经结束，worker 会保留这些资源，直到原生 worker 成功关闭。
