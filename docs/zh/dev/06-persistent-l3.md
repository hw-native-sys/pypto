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

## 静态 rank 描述符重放

在编译后的 DSL 程序或加载的预编译产物上调用 `prepare()`，为主程序启用重放。

```python
with compiled.prepare(
    persistent=True,
    reset_persistent_windows=False,
    static_rank_orchestration=True,
) as rt:
    rt(*args)
    rt(*args)
```

此选项默认为 `False`。启用时必须设置 `persistent=True` 并显式设置
`reset_persistent_windows=False`，否则准备阶段会抛出 `ValueError`。
在同一运行时做对照时，只需把重放选项改为 `False`。直接使用生成的 Host 文件即可。

该入口仅接受张量参数，根据稳定绑定按 rank 顺序为每个 rank 发出一个独立的本地
chip 提交。入口可以通过 provider 请求稳定的程序自有通信域，也可以把对象放入
本次 dispatch 的 keepalive。入口不得使用提交返回的句柄，生成的描述符不得依赖
张量内容。

启用重放前，PyPTO 会验证 HOST 入口的 AST，确认它仅执行纯静态 rank 派发。
白名单允许非形参 frame 键中的基础张量视图和别名、生成的 rank-column 判空分支、
world-size 范围、稳定通信域和新建的 `TaskArgs` 构建器；导入的构建辅助函数
也必须通过相同的有界递归检查。HOST 张量写入（包括 `pl.assemble`）、分配、
形参重新绑定、拷贝、SUB_WORKER 提交、依赖数据的控制流、可变全局变量读取、
未知调用以及无法获取源码时，都使用常规提交。
每次重放前会再次检查不可变全局变量的绑定；绑定变化也会回退到常规提交。
生成的临时视图键属于运行时的 dispatch frame，不会返回给调用方。

首次调用按通常流程构图和提交。后续绑定相同的
调用通过 Simpler 的常规接口重放描述符。重放将保留的通信域登记到当前 run，
并保留当前调用配置。绑定或通信域实例变化时重新捕获。带标量输入、外部窗口、
SUB_WORKER 回调或 DFX 的调用，以及缺少 `TaskArgs.snapshot_for_replay()` 的运行时，
使用常规提交。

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
共用同一域的提交可以占用两个派发帧，即使两次都写同一个窗口。Simpler 按提交顺序执行设备访问。
释放域时会拒绝新使用，并在该域已接受的派发完成后回收排序 buffer。关闭 worker 会等待所有已接受的派发。冷加载时由调用方重新建立
资源，并传入对应窗口。

等待被中断时，worker 会继续持有该任务的参数和通信域。如果底层取消操作无法确认任务已经结束，worker 会保留这些资源，直到原生 worker 成功关闭。
