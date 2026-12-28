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

## HOST 缓冲区复用

生成的 HOST 入口在 CPU 上访问张量数据时，每次调用使用一个 Simpler
`ImportRegistry`。同一次调用中，入口和 SPMD 辅助函数复用同一缓冲区的映射。
每次访问都会校验权限，并使用当前视图的偏移、形状和步长。

入口在正常返回或异常退出时关闭注册表。即使缓冲区通过 fork 继承，或 Worker
以 `persistent=True` 创建，下一次调用仍会使用新的注册表。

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

## 显式绑定张量

无论是否启用持久化，`worker.bind_tensors(compiled, *tensors)` 都会使用已注册的
HOST 参数元数据绑定描述符，无需占用派发帧。调用方传入张量时跳过普通标量。
若有外部窗口，绑定时会打包入口 `TaskArgs` 模板，普通标量对应的槽位填零。
绑定持有输入对象和去重后的外部通信域。调用方负责管理绑定的生命周期和适用范围，
详见[执行指南](../user/distributed/03-execution.md#跨次分发复用张量绑定)。

`worker.submit(compiled, binding, *scalars)` 在选中的派发帧中保留绑定引用。
该帧独立的 HOST 字典包含本帧的临时缓冲区、已绑定的描述符和本次 Python 标量值。
若有外部窗口，每次执行都使用独立的入口参数对象。没有普通标量时由 Simpler 复制模板。
有普通标量时 PyPTO 整体替换标量数组，保留窗口索引和通信域上下文后缀。
每次执行仍检查通信域的存活状态，并运行 HOST 编排，重新构造组任务参数和依赖。

## 初始化后动态注册与热替换

在已经完成初始化的 `DistributedWorker`（包括 `persistent=True`）上，可以不重建
常驻 `DeviceTensor` 与外部 `CommDomain` 窗口，直接动态注册、替换或注销程序：

- `register_program(compiled, *, callbacks=None, window_sources=None, reuse_base_tensors_from=None)`
  会在调用 `simpler.Worker.register()` 广播 callable 之前，校验 platform、
  device IDs、runtime、sub-worker 容量、chip 与 HOST 域合并后的 SDMA 就绪条件
  （`_requires_sdma`）、`callbacks` 名称与签名、标准化后的 `window_sources`
  快照，以及 Direct MPI 限制。若任一 callable 注册失败，已注册的句柄会自动回滚。
- **Fork 前 `FORK_SHM` 复用（`reuse_base_tensors_from`）**：子进程无法访问
  `init()` 之后新创建的 host 共享内存。没有 HOST 临时张量的程序可直接注册。
  否则必须传入一个仍在注册表中的 `reuse_base_tensors_from` 基准程序，且其
  探测出的中间张量在键名、形状与 dtype 上完全一致。可调用
  `fork_shm_layout_signature(compiled)` 查询程序规范排序后的
  `(name, shape, dtype)` 签名（已注册程序直接读取记录布局，不会重复调用分配器），
  或调用 `is_fork_shm_layout_compatible(donor, candidate)` 在热替换前预检兼容性。
  布局不匹配时，注册会立即失败并报出逐键差异（新增、缺失或变化的
  `(shape, dtype)`），且不会改动线上帧或 `_states`。新程序会复用基准程序的两份
  worker 全局 `_DispatchFrame` 槽位，即使之后注销基准程序，这些槽位依然有效。
- **单调 `domain_prefix` 隔离与回收**：每个使用内部通信域的动态注册程序都会获
  得严格递增的 `p{k}:` 前缀，确保其保留的 `CommDomain` 不会与历史程序或外部域
  冲突。`unregister_program(compiled)` 会先排空在途派发（并发 `close()` 或存在
  `abandoned` frame 时立即拒绝），在底层运行时暴露 `self._w.live_domains` 时按
  非空 `domain_prefix` 精准释放该程序保留的内部通信域（不影响外部 `CommDomain`；
  未提供 `live_domains` 时回退到 `self._w._live_domains`，两者均未提供时跳过此步
  并由 `close()` 统一回收），注销全部 callable 句柄，并同步清除该程序参数在
  `_bound_host_views` 与 `_validated_shards` 中的缓存项（同时从
  `_ready_domain_prefixes` 移除其 `domain_prefix`）。若清理过程发生部分失败，未完成释放的域与句柄
  会保留在状态中以便重试。
- `replace_program(old_compiled, new_compiled, *, callbacks=None, window_sources=None, unregister_old=False)`
  在 worker 派发锁内原子地完成注册与可选注销，并始终同步维护 `_multi_program`
  与 `_compiled` 状态。

## Runtime 依赖

PyPTO 使用 `Worker.submit()` 提交请求，在关闭 Worker 前等待所有未完成的派发结束。
Simpler 缓存域句柄并在关闭时回收。旧版 HOST 产物需重新编译以使用此调用约定。

## Worker 持有的外部通信域

已准备好的 worker 可以通过 `create_comm_domain` 建域，将命名窗口传给独立编译的
HOST 入口。每个入口以静态、连续 ND 的 `pld.DistributedTensor` 声明窗口。
每次调用传入的 `DomainTensor` 决定域和槽位。

schema 16 和 17 的分布式 metadata 按声明顺序记录形参，用 `is_distributed` 标记外部窗口。
冷加载时按这个顺序恢复 scalar 后缀。每个窗口占一个 scalar 槽，存放
buffer index。配对的隐藏 ctx 位于后缀，占三个 uint64 槽，依次为按小端编码的
8 字节 owner ID、domain ID 和 generation。这些 scalar 由 HOST 回调原有的 `TaskArgs` 传递。普通 tensor 和保留 Python 类型的 scalar 仍按名称供 HOST 切片和控制流使用。
每次运行通过当前 orchestrator 查询各个不同的 ref，按成员取命名 buffer 和设备 ctx。
HOST 编排从命名 buffer 的起点传递分布式窗口。
两个派发帧可以引用同一窗口。PyPTO 在绑定或普通提交时校验窗口参数，每次提交时
检查通信域的存活状态。对每个持久程序，
首次创建内部通信域的派发成功后，其他派发才能复用这些域。就绪后，程序沿用原来的
通信域前缀。每次派发重新构建 HOST 图并直接提交给 Simpler。

共享通信域不会在 CHIP 派发之间增加依赖，也不会形成跨轮屏障。同一次 HOST 编排中，
Simpler 根据提交的张量及其读写方式推导依赖。通信协议要求的其他本地执行顺序
由调用方用 `pl.submit(..., deps=[...])` 声明。

在 A5 上，一张卡开始下一轮时，其他卡可能
仍在读上一轮的窗口。调用方应确保通信协议支持重叠，否则须先等待上一轮结果，再准备
下一轮请求。每个句柄只报告本轮结果。即使某次派发失败导致域失效，也必须等待所有已接受的
使用者结束后才能释放其资源。

释放域时会拒绝新使用，按提交顺序排空已接受的使用者，再释放底层通信域。关闭 worker
会等待所有已接受的派发。冷加载时由调用方重新建立资源，并传入对应窗口。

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

对于 `pl.Array[2, pl.Tensor[[32, 64], pl.FP16, pl.NZ]]`，上传前需分别把每个矩阵按
[NZ 顺序](passes/17-block_nz_tensor_views.md) 排列。每个描述符可以使用逻辑形状
`[32, 64]` 或分块形状 `[1, 4, 2, 16, 16]`。绑定要求存储连续，保留 Buffer 和字节偏移，
只调整描述符的形状与步长，原始字节保持不变。重载编译产物后，两个数组元素仍分别绑定。
对于没有对应 Torch 类型的 NZ 元素，存储类型的位宽必须与元素位宽一致。例如，先将
`pl.HF8` 数值编码并按 NZ 顺序排列，再用 `torch.uint8` 传入。各分片必须使用相同的存储类型。

每次提交按逻辑 Rank 顺序保存描述符序列的快照。后续修改列表不会改变已接受任务的目标。
调用方须将已注册的存储保留到运行完成，并为并发写入提供独立的 Buffer。Simpler 在提交
Group 时按目标 Worker 校验分配身份。数组和 `pld.spmd` 沿用 L3 的传输选择规则。
满足条件的独立 A3 Worker 默认使用 Direct MPI。可通过 `compiled.prepare(l2_transport="mailbox")`
显式选择本机 mailbox。两种传输方式下，每个 `pld.spmd` 都会生成一次
`orch.submit_next_level_group` 调用，使用一个 `GroupTaskArgs` 模板。

Worker 在进入 HOST 回调前绑定 CPU 视图和设备分片。普通 HOST 循环和
`pld.spmd` 都要求将接收 `StackedDeviceTensor` 的形参声明为 `pl.Array[N, pl.Tensor[...]]`。
若传给普通 `pl.Tensor` 形参，`run` 和 `submit` 在分配派发帧前抛出 `TypeError`。
迁移常驻权重时，将 `pl.Tensor[[N, R, C], dtype]` 改为
`pl.Array[N, pl.Tensor[[R, C], dtype]]` 并重新编译，保留原有的 `weights[r]` 索引。

Worker 按逻辑 Rank 顺序把分片绑定为 Simpler Tensor 元组。同一数组的各分片必须具有相同的
形状和 Dtype，包括动态维度的实际大小。对于 `weights[r]`，生成的代码将整个元组直接传给
`GroupTaskArgs.add_tensor`。

当 CHIP 的标量参数绑定到 `pld.rank_idx()` 时，HOST 调用一次
`GroupTaskArgs.add_scalar`，传入由逻辑 Rank 组成的常量元组。
对于 Worker 列表 `[3, 1]`，元组 `(0, 1)` 将 0 传给 Worker 3，将 1 传给
Worker 1。共享标量在每个成员的参数列表中占一个槽位。对于逐 Rank 标量，包装函数向
同一接口传入有序列表或元组。`pl.read` 按当前描述符映射只读 HOST 输入。
用逻辑 Rank 直接索引一维输入时，一次读取前 N 个元素，N 为组大小。
动态标量计算共用一个遍历逻辑 Rank 的循环，Tensor 绑定和整组提交均在循环外执行。

对于稠密的 `pl.Tensor`，`x[r]` 向 `GroupTaskArgs.add_tensor` 传入原始描述符、本地形状、步长和包含填充的
行间字节距离。六维 HOST Tensor 仍绑定为一个描述符，构造 Group 时将选中的五维视图形状
和步长传给 `add_tensor`。一般的仿射切片按本次绑定的形状和步长计算，BOOL 每个元素占一字节。
仅负责下发的代码直接调用 Simpler，回调中无需对 Torch Tensor 做切片。

`node.graph_build` 只计量绑定完成后的回调。若要同时衡量绑定和执行的开销，
还需记录 Worker 阻塞调用的耗时。
