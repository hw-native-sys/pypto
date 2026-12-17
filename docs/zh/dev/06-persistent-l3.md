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

对张量绑定稳定的程序，可在准备 worker 时启用描述符重放。首轮构建并采集描述符，
后续绑定一致时直接复用。

```python
with compiled.prepare(persistent=True, static_rank_orchestration=True) as rt:
    rt(*args)  # Build and capture the rank descriptors.
    rt(*args)  # Reuse them with the same bindings.
```

直接使用 Simpler Worker 的上层编排同样可以调用导出的 HOST 入口。每套独立的张量绑定
可以使用单独的计划，每轮选择对应的计划。以下示例的 handle 由调用方在 Worker 上注册，
`config` 是该调用方的 Simpler `CallConfig`。

```python
exported = compiled.get_simpler_callable()
plan_a = exported.prepare_static_rank()
plan_b = exported.prepare_static_rank()

def submit(tensors, plan, mode):
    callback = exported.bind(
        tensors=tensors,
        callables=registered_chips,
        sub_ids={},
        keepalive=[],
        world_size=worker_count,
        replay_plan=plan,
        replay_mode=mode,
    )
    simpler_worker.run(callback, config=config)

submit(tensors_a, plan_a, "capture")
submit(tensors_b, plan_b, "capture")
submit(tensors_a, plan_a, "replay")
submit(tensors_b, plan_b, "replay")
```

默认的 `"auto"` 模式会为新绑定采集计划。显式 `"replay"` 在提交任何 CHIP 工作前要求
匹配 Worker、已注册的 CHIP handle、张量视图和仍存活的通信域。重放会为本轮登记
通信域使用并传入当前配置。Direct MPI 与指针型常驻张量均可识别为绑定。若 Simpler
拒绝保存任务参数（例如当前固定版本的远端 sidecar），PyPTO 会报告原因并使用普通提交。

静态子集支持基础视图、生成的 rank 列保护逻辑、稳定的程序自有通信域，以及按 rank 顺序
为每个 rank 构建一份可保存的 CHIP 参数。HOST 写入（例如 `pl.assemble`）、标量参数、
外部或带初始化器的通信窗、SubWorker 和 DFX 走普通 HOST 路径并报告原因。
显式创建计划时，若产物不满足要求或 Simpler 缺少 `TaskArgs.snapshot_for_replay()`，
会直接报错。旧 HOST 产物需要重新生成才能在入口使用重放。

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
