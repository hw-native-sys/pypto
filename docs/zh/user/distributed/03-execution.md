# 执行

> **旧 Python 接口示例：** 本页为兼容现有用法保留 `platform=` 调用，
> 这些调用会发出 `DeprecationWarning`；新代码应使用 `backend_type` 和
> `execution_mode`。参见[目标映射](../../dev/08-entry-points.md#迁移旧-platform-示例)。

一次性的编译并派发调用足以应付快速测试。生产代码则会将设置成本——
启动 chip 进程、组装 kernel——分摊到可复用的 `DistributedWorker` 上的多次
派发中。

HOST 向 CHIP 发起普通调用或 `pl.submit` 时必须显式选择逻辑 worker，即使只使用一张卡。
用 `chip(x, worker=0)` 选择配置中的第一张卡，或用 `pl.submit(chip, x, worker=r)`
选择逻辑编号 `r`。按函数名调用定义在 `@pl.program` 外的 CHIP 编排函数时，也要指定逻辑 worker。
这些调用仍兼容已弃用的 `device=` 写法。
内联 CHIP 编排使用 `pl.at(level=pl.Level.CHIP, role=pl.Role.Orchestrator, worker=r)`。
直接调用同层 SubWorker 时无需指定 `worker=`。

在 POD 编排函数中，`worker=` 索引 HOST worker。`pld.num_workers()` 返回直属
worker 数量。HOST 代码仍可使用 `pld.world_size()`。

在 A5 HBG 上，各 CHIP 编排调用 `pl.system.set_outer_calendar_hash(key)`
[独立选择 Calendar 桶号](../execution/01-run.md)。将决定本卡调度的输入作为普通 CHIP 参数传入。
在 `pld.spmd` 中，每个成员可以独立选桶，整组仍然只有一个完成句柄。
对单独的 CHIP 调用，HOST 仍通过 `worker=` 选择 worker。

## 向 Simpler 导出 HOST 编排

新生成的入口接收 Simpler 描述符。调用 `worker.init()` 后，可使用
`pypto.runtime.distributed_runner` 的 `bind_host_tensors(worker, tensors)`
绑定共享 CPU 参数和临时张量。将结果传给 `exported.bind` 并持有到任务结束。
自行绑定时，参数需支持生成的索引表达式。入口读取动态维度时，参数还需提供 `.shapes`。

对分布式程序调用 `compiled.get_simpler_callable()`，可以取得编译生成的 HOST 入口、可选的
`alloc_intermediates` 函数，以及具名的 CHIP 和 SubWorker callable。`parameter_names`
按签名顺序列出参数绑定键，`required_callbacks` 列出由调用方提供实现的 SubWorker。
`sub_workers` 仅包含已有实现。注册前调用
`exported.bind_sub_workers(callbacks={"inspect_result": inspect_result})`，
将已有实现和接收一个 Simpler `MappedArgs` 参数的回调合并。
缺少必需回调、名称未知或签名不兼容时，绑定会在 Worker 初始化前报错。
完整示例见 `examples/runtime/distributed_callback.py`。

创建 Simpler Worker 时传入 `runtime=exported.runtime_name`。
`exported.enable_sdma` 记录 CHIP 预取和 HOST 通信域的远端访问需求。
Simpler 按设备管理 SDMA 工作区。注册 CHIP 和 SubWorker 后再初始化 Worker。注册 SubWorker 时指定 `kind="sub"`。
用 `callback = exported.bind(...)` 绑定张量和注册句柄。通过
`entry = worker.register(callback, kind="orch")` 注册根编排，调用 `worker.run(entry)`，
并保留注册直到所有相关运行完成。
使用由 fork 继承的共享 HOST 张量时，如果提供了中间张量分配函数，请在初始化前调用
`exported.alloc_intermediates(tensors)`。它会将临时张量写入传入的字典。
选卡、Buffer、通信域和回收由调用方负责。可在 A3 模拟器运行完整示例
`python examples/runtime/export_host_orchestration.py`。

直接执行新生成的 HOST 入口时，同一 Worker 上的多次运行会复用内部通信域。
首次运行时创建窗口并派发计算。Simpler 按 Run 跟踪对通信域的引用。
Direct MPI 父进程按逻辑 Worker ID 解析窗口，目标 L2 绑定设备上下文。
集合通信使用完整的域成员数，父进程可以没有本地设备上下文。
调用方负责安排跨 Run 的读写顺序，在所有对端读完后再覆盖同一块数据。
Simpler 每次校验域名、成员和布局。多个独立程序共用 Worker 时，为每个包含内部通信域的程序
在 `exported.bind(...)` 中指定不同的非空 `domain_prefix`，例如 `"decode:"` 对应
`decode:comm_d0`。没有内部通信域的程序请省略 `domain_prefix`。
直接调用 `exported.bind(...)` 默认使用 `persistent=True`，保留窗口内容。
复用前需重置信号或使用轮次计数。可在相关 Run 完成后释放句柄，也可由 Worker 关闭时回收。
传入 `persistent=False` 可在每轮结束后释放。旧版 HOST 产物需重新编译。

## 向 Simpler 导出 CHIP callable

`compiled.get_simpler_callable("chip_entry")` 返回具名的 `ChipCallable`、
runtime 名称和原生签名中记录的参数方向。单 CHIP 的 `CompiledProgram` 可直接调用
`get_simpler_callable()`，省略入口名。

调用方通过 `WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])` 声明单设备 L3 拓扑，
将该拓扑作为首个参数传给 Simpler Worker。将导出结果的 `callable` 注册到 Worker，在初始化后绑定任务参数和通信域，
完成派发与回收。导出操作不会执行编译生成的 HOST 入口。

在 A5 HBG 上，如果导出的 CHIP 读取 HOST 张量且没有合适的 Calendar 键，
请在编排中调用 `pl.system.set_outer_calendar_hash(key)` 并重新编译，
或使用 `worker.register(exported.callable, disable_pgo=True)` 注册。
若导出了整个 HOST 编排，对受影响的 CHIP 分别调用
`worker.register(exported.chip_callables[name], disable_pgo=True)`。

## DistributedWorker

通过 `compiled.prepare()` 获得。设置（启动 worker、通信引导、kernel 组装）仅执行一次；
分发可执行多次。

```python
with compiled.prepare() as rt:
    rt(host_x, host_out)
    # ... 更多分发 ...
# rt.close() 在退出时自动执行——释放 buffer 并关闭 worker。
```

`compiled.prepare()` 返回一个 `DistributedWorker`（也可以通过
`DistributedWorker(compiled)` 直接构造，可从 `pypto.runtime` 导入，但
`prepare()` 是文档约定的入口）。

### 方法

| 方法 | 描述 |
| ---- | ---- |
| `compiled.prepare(config=None, *, extra_compiled=(), persistent=False, window_sources=None, enable_sdma=False, disable_pgo=False, disable_pgo_for=(), callbacks=None, sub_worker_overrides=None, inherited_host_tensors=None, startup_timeout_s=None, rdma_config=None, l2_transport=None)` | 创建 worker、启动芯片进程，返回 `DistributedWorker`。作为上下文管理器使用。 |
| `rt(x, y, z)` | 单次分发——转换参数，调用 host_orch。 |
| `rt.run(compiled, x, y, z)` | 多程序分发——选择目标程序。 |
| `rt.submit(compiled, x, y, z)` | 有界异步分发——返回 `DistributedRunHandle`。 |
| `rt.bind_tensors(compiled, *tensors)` | 一次性校验并绑定全部非标量 HOST 参数，返回 `TensorBinding`。 |
| `rt.submit(compiled, binding, *scalars)` | 复用张量描述符，传入本次分发的全部普通标量。`rt.run` 接受相同的参数并等待执行完成。 |
| `rt.register_program(compiled, *, callbacks=None, window_sources=None, reuse_base_tensors_from=None)` | 在 worker 初始化之后动态注册兼容程序。 |
| `rt.unregister_program(compiled)` | 排空派发、释放该程序作用域内的持久域并注销 callable；未注册时返回 `False`。 |
| `rt.replace_program(old_compiled, new_compiled, *, callbacks=None, window_sources=None, unregister_old=False)` | 原子地注册 `new_compiled` 并复用 `old_compiled` 的 fork 前中间张量帧，可选注销 `old_compiled`。 |
| `rt.fork_shm_layout_signature(compiled)` | 返回程序 fork 前 `FORK_SHM` 临时张量的规范排序 `(name, shape, dtype)` 签名。 |
| `rt.is_fork_shm_layout_compatible(donor, candidate)` | 若 `candidate` 无 `FORK_SHM` 临时张量或与存活 `donor` 的规范布局签名一致，返回 `True`。 |
| `rt.alloc_tensor(shape, dtype, *, init=None)` | 分配自有的设备驻留张量。`init` 从 Host 拷贝一次。 |
| `rt.free_tensor(tensor)` | 释放自有的设备驻留张量。 |
| `rt.copy_to(dst_dev_ptr, src_host_ptr, nbytes, *, dst_offset=0, src_offset=0, worker_id=0)` | 显式 staged H2D 拷贝。`dst_offset` 和 `src_offset` 用于子区间传输：从 `src_host_ptr + src_offset` 拷贝到 `dst_dev_ptr + dst_offset`。`dst_offset + nbytes` 必须落在 device 分配内。host `torch.Tensor` 源只需为 CPU 连续张量，可在 `prepare()` 后创建。 |
| `rt.copy_from(dst_host_ptr, src_dev_ptr, nbytes, *, dst_offset=0, src_offset=0, worker_id=0)` | 显式 staged D2H 拷贝。`dst_offset` 和 `src_offset` 用于子区间传输：从 `src_dev_ptr + src_offset` 拷贝到 `dst_host_ptr + dst_offset`。`src_offset + nbytes` 必须落在 device 分配内。host `torch.Tensor` 目标只需为 CPU 连续张量，可在 `prepare()` 后创建。 |
| `rt.alloc_stacked_tensor(host_w)` | 沿 dim 0 分片 `host_w`——分片 `i` 上传到卡 `i`。返回 `StackedDeviceTensor`。 |
| `rt.free_stacked_tensor(stacked)` | 释放 `StackedDeviceTensor` 的所有分片。 |
| `rt.copy_stacked_from(stacked, host_out)` | staged D2H 读回 CPU 连续的 `host_out`；可在 `prepare()` 后分配。 |
| `rt.committed_device_memory(worker_id=0)` | 本 worker 自己的分配器在卡 `worker_id` 上已提交的设备 HBM 字节数——张量、池化 arena、运行时 buffer。多卡总量需按 id 求和。 |
| `rt.device_memory_info(worker_id=0)` | `worker_id` 所在整张卡的 `(free_bytes, total_bytes)`，即驱动看到的视图。用它来决定分配多大；卡上其他任何东西都会改变 `free_bytes` 而不改变已提交总量。模拟器后端会抛异常，而不是报告 0。 |
| `rt.release_inherited_host_tensor_refs()` | 释放父进程中为兼容保留的生命周期引用。 |
| `rt.close()` | 释放 buffer，关闭芯片 worker。作为上下文管理器时自动调用。 |

### 值得了解的 `prepare()` 参数

在 Linux 上，当 Simpler 绑定支持 MPI 且已安装可选的 `mpi4py` 包时，独立的 A3 tensor-map 和 host-build-graph L3 默认使用 Direct MPI。
其他操作系统以及缺少 MPI 支持的环境使用 mailbox。
两条路径的 `rt.alloc_tensor()` 都返回 `DeviceTensor`。Direct MPI 张量持有 Buffer 句柄和逻辑
`worker_id`，可传给 `rt.copy_to(device, host)`、
`rt.copy_from(host, device)` 和 `rt.free_tensor(device)`。拷贝的 Host 端
使用连续的 CPU 张量。继承的 Host 张量使用 mailbox，返回带设备指针的张量。
指定回调时仍沿用常规的传输选择规则。两种传输都会序列化回调，包括闭包捕获的张量。
通过显式可写的任务参数返回结果，让调度器能追踪生产者和消费者之间的依赖。
使用 `compiled.prepare(l2_transport="mpi")` 可以指定 Direct MPI。
同一主机上的 CPU SubWorker 可以与调用方共享 Host 内存。
即使任务失败或被取消，调用方也可能看到对共享视图的写入。
复用前请恢复或完整覆盖这些区域。
对于跨主机或无法共享的视图，每个任务的暂存和写回上限各为 512 MiB，共享视图不计入上限。
任一总量超过 1 MiB 时，Direct MPI 会分块传输数据。
使用拷贝时，只有任务成功且未被取消、结果通过 Worker 校验后，才会写回输出。
A3 Host 窗口及使用 SDMA 或 RDMA 工作区的通信域要求在实卡上使用 `tensormap_and_ringbuffer`，且所有成员均位于 L3 所在主机。
原先用 `MpiDeviceTensor` 判断类型的调用方可改用 `tensor.is_mpi`。只有指针型张量提供 `tensor.data_ptr`。
需要设备指针时，使用 `compiled.prepare(l2_transport="mailbox")`。两条传输路径都支持 `exportable=True` 分配及 `rt.export_buffer(device)`、`rt.release_export(exported)`。
如果 Direct MPI 启动失败，PyPTO 会报告底层错误，并提示可显式选择 mailbox 进行本机执行。
mailbox 使用设备指针拷贝时，Host 端可以传入连续的 CPU 张量或 Host 指针，并显式指定字节数。

- **`config`** 为同一 Worker 上的所有程序设置[环形缓冲区容量](../../dev/05-runtime-ring-sizing.md)。
  将 `RunConfig` 传给 `compiled.prepare`。后续派发可省略容量字段或重复传入相同值。
  修改容量需重新准备 Worker。诊断和 Calendar 模式在派发时指定。
- **`disable_pgo=True`** 在 A5 真机或仿真的 `host_build_graph` 运行时上为整个 Worker
  关闭 Calendar 缓存和训练。读取 HOST 控制张量时，缓存默认仍然开启。
  若只有 `decode` 无法保证同一桶内的调度兼容，可用
  `compiled.prepare(disable_pgo_for=["decode"])`。每个名称都必须匹配主程序或
  `extra_compiled` 中的 `next_levels/<name>/`，否则 Worker 启动前会抛出
  `ValueError`。该设置也适用于后续注册程序中的同名函数。
  这些设置在准备阶段确定，不影响 SubWorker。
- **`persistent=True`** 在多次 Run 之间保留通信域及窗口内容。程序负责信号复用和数据有效性。
  默认情况下 Simpler 在每轮结束后释放通信域。详见 `docs/zh/dev/06-persistent-l3.md`。
- **`extra_compiled`**——见下方"在同一个 worker 上运行多个程序"。
- **`startup_timeout_s`**——可选地覆盖 Simpler 对 worker 层级报告
  启动就绪状态所设置的正有限秒数期限。保持为 `None` 时使用 Simpler
  默认值；对于确实较慢的冷启动，应增大该期限，而不是取消期限约束。

### 有界异步分发

`DistributedWorker.submit(compiled, *args)` 在 Simpler 接受分发后返回
`DistributedRunHandle`。后端支持异步执行时，调用方可以在当前请求仍在执行时准备
下一请求的 host 工作。`run()` 和 `rt(...)` 仍是阻塞兼容接口。

worker 固定拥有两个可复用的分发元数据帧。前两次提交可以同时处于执行中；第三次
`submit()` 会先等待最老的 handle，再构造和发布新的分发。每个 handle 会快照本次
运行配置，并把参数和生成的任务元数据保留到完成。

使用 `handle.result(timeout)` 或其别名 `handle.wait(timeout)` 等待完成并抛出缓存的
分发错误；`handle.done` 可无阻塞地报告是否已经结束。

```python
with compiled.prepare() as rt:
    first = rt.submit(compiled, input_a, weight, output_a)
    second = rt.submit(compiled, input_b, weight, output_b)
    first.result()
    second.result()
```

同一次 HOST 编排中，Simpler 根据张量及其读写方式推导依赖。仅共享通信域不会产生依赖。
如果通信协议还要求本地派发遵循特定顺序，请用
[`pl.submit(..., deps=[...])`](../tasks/02-submit.md) 显式声明。
跨 rank 同步仍由调用方保证。

复用外部 `DomainTensor` 窗口或持久内部通信域时，PyPTO 不会自动等待上一轮所有 rank
成功完成。A5 上某张卡开始下一轮时，另一张卡可能仍在读取上一轮的窗口。只有通信协议
允许这样复用时，调用方才能重叠提交。首次复用持久内部通信域前，PyPTO 会确认创建它的
那一轮已成功完成。

多个线程可以提交使用同一个 Direct MPI Fabric 持久域的任务。Simpler 会保留窗口直到所有相关任务结束。
调用方负责安排有冲突的读写顺序。

如果下一轮会覆盖仍在使用的数据、需要上一轮回传到 host 的结果，或要求上一轮成功，
请在**准备下一轮之前**等待。例如，连续写入同一窗口的调用方可以改成下面的写法。

```python
with compiled.prepare() as rt:
    first = rt.submit(compiled, *args_a)
    first.result()
    args_b = build_next_batch()
    rt.submit(compiled, *args_b).result()
```

从 HOST 构图开始到所有读取方结束，请保持共享输入不变。只读常驻权重可以共享。
重叠分发请使用各自独立的可变 host 输入和输出，直到对应分发完成回传才能复用或
释放这些 buffer。即使较早的分发失败，也应分别检查每个 handle 的结果。
关闭 worker 时会按 FIFO 顺序排空所有已接受的 handle。诊断用双遍 swimlane 采集
仍保持同步，并返回一个已经完成的 handle。

当 worker 或通信域的 `with` 代码块因异常退出时，PyPTO 仍会排空待处理任务。
次生错误会记入日志，调用方收到原始异常。正常退出时，排空任务时发现的错误会直接抛给调用方。

### 跨次分发复用张量绑定

当缓冲区及其视图固定时，调用一次 `bind_tensors`，按声明顺序传入所有非标量参数，
包括输出和外部窗口。一个张量数组算一个参数。只有一个元素的张量也按张量传入。
每次提交时，按普通标量在声明中的先后顺序传入全部普通标量。没有标量时省略 `*scalars`。

以 HOST 签名 `decode(tokens, seq_len, weights, window, scale, output)` 为例，
其中 `seq_len` 和 `scale` 是标量。在 `prepare()` 之前分配好共享 HOST 张量，
并从同一个 worker 获取 `weights` 和 `window`。

```python
binding = rt.bind_tensors(compiled, tokens, weights, window, output)
for step, batch in enumerate(batches, start=1):
    tokens.copy_(batch)
    rt.submit(compiled, binding, step, 0.5).result()
```

每次提交仍会执行 HOST 编排，跳过张量校验和描述符构造。绑定只能用于同一个 worker
和同一次注册的程序。调用方须保证缓冲区和通信域在执行完成前一直有效。
原地更新缓冲区内容后可直接复用绑定。更换存储、形状、步长、数据类型、数组成员
或窗口时，请重新绑定并丢弃旧绑定。worker 不跟踪绑定是否失效。
若多个请求重叠执行且使用不同的可写缓冲区，请分别绑定。

### 常驻张量的所有权

常驻参数只能用于 prepared worker。`DeviceTensor` 必须由执行它的同一个
`DistributedWorker.alloc_tensor` 返回，`StackedDeviceTensor` 必须由该 worker
的 `alloc_stacked_tensor` 返回。这些分配接口会在每个设备张量或分片上保留 Simpler
owner `Buffer`，使无地址 wire ABI 能构造有效的 Tensor descriptor。手工包装裸指针，
或把常驻张量交给另一个 worker，都会被拒绝。

## DeviceTensor

设备驻留 buffer，跨分发存活。当 `DeviceTensor` 作为参数传给已编译程序时，
运行时会跳过 H2D/D2H 拷贝——设备上已经有数据。

```python
import torch

with compiled.prepare() as rt:
    weight = rt.alloc_tensor((1024, 4096), torch.float16, init=host_weight)
    rt(x, weight, out)   # 通过 worker 分发——无 H2D/D2H
```

## StackedDeviceTensor

普通 Worker 循环和 `pld.spmd` 都要求将 HOST 形参声明为 `pl.Array[N, pl.Tensor[shape, dtype]]`。
其中 `N` 是分片数量，`shape` 描述单个分片。预先创建的 Worker 为每个分片绑定一个 Simpler
描述符。例如，指定 `worker_ids=[1, 0]` 时，将 `x[0]` 提交给 Worker 1，将 `x[1]` 提交给
Worker 0。普通 `pl.Tensor` 形参拒绝接收 `StackedDeviceTensor`。

跨设备分片——通过 `rt.alloc_stacked_tensor()` 获得：

```python
# HOST weight parameter: pl.Array[4, pl.Tensor[[1024, 4096], pl.FP32]]
with compiled.prepare() as rt:
    host_weights = torch.randn(4, 1024, 4096).contiguous()  # prepare() 后的 host 张量
    stacked = rt.alloc_stacked_tensor(host_weights)
    rt(x, stacked, out)
```

通过 `rt.alloc_tensor(init=...)`、`rt.alloc_stacked_tensor(...)`、
`rt.copy_to(...)`、`rt.copy_from(...)` 和 `rt.copy_stacked_from(...)` 执行的
显式常驻上传与读回，都会经过 runtime 管理的 POSIX 共享内存 staging。host 端为
`torch.Tensor` 时只需是 CPU 连续张量，可以是在 `prepare()` 后创建的普通张量；
无需 `.share_memory_()`、fork 前分配或 `inherited_host_tensors`。

### 跳过 staging 拷贝

staging 需要在 host 侧完整拷贝一份数据；对体积很大的常驻权重，这份拷贝值得省掉。
通过 `inherited_host_tensors` 注册的区间会被直接按地址命名，既不需要 staging buffer
也不需要 memcpy：它在 fork 之前就已存在，每个子进程都在同一地址看到它。

**列入该列表即是你作出的保证。** 把一个张量传入 `inherited_host_tensors`，等于断言两点：

- 它的后备内存**跨进程可见**——即 `MAP_SHARED` 映射，无论是 torch 自己的共享内存
  还是外部文件映射；并且
- 该映射在 worker 的整个生命周期内**始终有效**。

传入 `MAP_PRIVATE` 后备内存属于**不受支持**的用法。写时复制会让子进程一直读到 fork
之前的快照，因此上传的数据可能是陈旧或错误的。这一点不会被自动检测出来。

PyPTO 无法验证这项保证，也不去尝试。`is_shared()` 回答的是另一个问题——storage 是否
为 torch 的共享内存分配；而用 `mmap` + `numpy.frombuffer` + `torch.from_numpy` 包装的
只读 `MAP_SHARED` 文件映射确实是共享的，`is_shared()` 却返回 `False`。读取
`/proc/self/maps` 能给出正确答案，但仅限 Linux，而模拟器同样运行在 macOS 上。因此
`is_shared()` 被保留为单向信号：`True` 可确认是 torch 管理的共享内存，`False` 则无从
判断；对于无法确认的张量，PyPTO 会在 `prepare()` 时发出一次 `RuntimeWarning` 后继续
执行。它既不拒绝该张量，也不退回 staging——退回 staging 会悄悄把你要求省掉的那份拷贝
重新加回来。

```python
weights = map_readonly_shared(path)          # mmap 支撑的 MAP_SHARED，is_shared() == False
with compiled.prepare(
    inherited_host_tensors=[weights],        # “每个子进程都可见，且在我的生命周期内有效”
) as rt:
    resident = rt.alloc_stacked_tensor(weights)
```

这项保证针对的是可见性，因此两个方向都成立：被列入的区间既可作上传源，也可作读回目标。
未列入的张量，或在 `prepare()` 之后分配的张量，其行为与此前完全一致。

**一次分配，一个 Buffer。** 被列入的张量命名的是它的整个 *storage*，而不是你传入的那个
视图的范围。因此同一 storage 的所有视图都归并到同一个 runtime Buffer，各自通过 offset
访问自己的字节——同时列入 `w`、`w[:2]` 和 `w[2:]`，得到的仍然只有一个。这样 Buffer 的
数量就取决于内存本身，而不取决于你碰巧列入了哪些视图；按视图各建一个会让同一段字节被
命名两次，而一个 identity 只能命名一份后备内存。

### 只读后备内存

一个 Buffer 只带一种访问模式，且在创建时就定死，因此被列入的分配默认声明为可写——读回
目标需要的正是这一点。当后备内存是共享但**不可写**时（典型情况是以只读文件描述符建立的
`MAP_SHARED` 映射），把该项用 `ReadOnlyHostTensor` 包装：

```python
from pypto.runtime import ReadOnlyHostTensor

with compiled.prepare(
    inherited_host_tensors=[kv_cache, ReadOnlyHostTensor(weights)],
) as rt:
    ...
```

该分配的 Buffer 随之声明为 `READ`，对它执行 `copy_from` 会抛出 `ValueError`，而不是把
写入错误留给 fork 出的子进程去触发。可写性和可见性一样无法推断——torch 会把它抹掉，写
探测只会直接出错而非抛异常，`/proc/self/maps` 又仅限 Linux——所以标记同样是调用方作出的
保证，与列入该列表本身性质相同。

把同一个分配既列为只读又列为可写会抛出 `ValueError`：一次分配只有一种访问模式，无论
静默取窄还是取宽都无法挽回。

该标记只作用于命名拷贝的 descriptor。dispatch 参数由 runtime 自己的路径命名，不经过这里，
因此把一个 dispatch IO buffer 标记为只读并不能阻止子进程写它。

## One-Shot vs 持久 Worker

### One-Shot

```python
import torch
from pypto.ir import DistributedConfig
from pypto.runtime import RunConfig

dc = DistributedConfig(device_ids=[0, 1, 2, 3])
cfg = RunConfig(platform="a2a3", distributed_config=dc)
compiled = orchestrator.compile(config=cfg)   # 从 orchestrator 自身的类型标注读取形状

inputs = torch.randn(4, 1, 256)
outputs = torch.zeros_like(inputs)
compiled(inputs, outputs)   # 阻塞直到所有 rank 完成
```

one-shot 只接受 host `torch.Tensor` 参数。对于 `pl.Scalar[pl.INT32]` 参数，
请传入零维 CPU 张量，例如 `torch.tensor(7, dtype=torch.int32)`。
HOST 入口收到的是标量值 `7`。张量参数会绑定为 Simpler 描述符。
`DeviceTensor` 和 `StackedDeviceTensor` 需要使用 prepared worker。

### 持久 Worker（重复派发）

在多次派发之间复用同一个 worker 对象——这是任何 `DistributedWorker` 的
默认生命周期。（不要与上文的 `persistent=True` CommDomain-window 保留
标志混淆——那是一个可选项，用于跳过每次派发的 window 分配/释放；本节
展示的分摊 fork/通信引导开销，无论 `persistent=` 取值如何都会发生。）

```python
host_x = torch.zeros((4, 1, 256), dtype=torch.float32).share_memory_()
host_out = torch.zeros_like(host_x).share_memory_()

with compiled.prepare() as rt:
    for step in steps:
        host_x.copy_(next_input(step))
        rt(host_x, host_out)
        consume(host_out)
```

> **致命陷阱：** 直接传给 `rt(...)` 或 `rt.run(...)` 的 host `torch.Tensor`
> 参数必须在 `prepare()` 前调用 `.share_memory_()`。若忘记，运行时会在分发时
> 拒绝该 buffer——子进程无法访问父进程的私有内存。此规则不适用于上面列出的
> 显式 staged 上传/读回接口。

## 在同一个 worker 上运行多个程序

一个 `DistributedWorker` 可以分发多个已编译程序：

```python
compiled_a = ir.compile(ProgramA, platform="a2a3", distributed_config=dc)
compiled_b = ir.compile(ProgramB, platform="a2a3", distributed_config=dc)

with compiled_a.prepare(extra_compiled=[compiled_b]) as rt:
    rt.run(compiled_a, host_x, host_out)  # 分发 ProgramA
    rt.run(compiled_b, host_x, host_out)  # 分发 ProgramB
```

worker 复用其芯片进程和通信设置——没有 fork 开销。除在构造时通过
`extra_compiled=` 传入外，还可以在初始化完成后通过
`rt.register_program(compiled_b, ...)`、`rt.replace_program(compiled_a, compiled_b, ...)`
和 `rt.unregister_program(compiled_a)` 动态注册与注销兼容程序：

- **兼容性校验**：动态注册的程序必须与当前 worker 的 `platform`、`device_ids`
  和 `runtime` 一致，所需 `num_sub_workers` 不超过 worker 已初始化的容量，满足
  `enable_sdma` 要求（包括 HOST 域 SDMA），并提供合法的 `callbacks` 和
  `window_sources`。Direct MPI worker 支持动态注册和替换使用内部通信域或外部窗口的程序。
  注册前请重新编译旧版 HOST 产物，确保 HOST 参数与 CHIP 签名使用相同的 ABI。
- **`reuse_base_tensors_from` 限制**：`DistributedWorker` 在 `prepare()` /
  `__init__()` 阶段完成子进程 fork，因此初始化之后无法新建 fork 前
  `FORK_SHM` host 中间张量。不含 host 中间张量的程序可直接注册。
  含 host 中间张量的程序必须通过
  `reuse_base_tensors_from=donor`（或使用 `replace_program`）指定一个当前仍在
  注册表中且中间张量键名、形状、dtype 完全匹配的基准程序。可通过
  `rt.fork_shm_layout_signature(compiled)` 或
  `rt.is_fork_shm_layout_compatible(donor, candidate)` 预检兼容性；不匹配时会
  抛出包含逐键差异的 `RuntimeError`，且不会改动线上帧。
- **单程序与多程序模式切换**：当同时存在两个及以上已注册程序时，worker 进入多程序
  模式，此时 `rt(*args)` 快捷调用含义不明确会抛出 `TypeError`，必须显式调用
  `rt.run(...)`。注销到仅剩一个程序后，`rt(*args)` 会恢复可用并指向剩余程序；
  向 `rt.run(...)` 传入未注册程序会抛出 `ValueError`。

## CLI 启动

分布式程序的启动方式与单设备程序完全一样——见 [00-model](00-model.md)
中的"启动命令"一节：直接 `python script.py`，不需要单独的多进程启动器。

## 环境变量

### 编译时宏

这些是 C 预处理器 `#define` 宏（定义在 `profiling_config.h`），**不是环境
变量**。默认值为 `1`（开启），通过 CMake 编译参数设置；作为 shell 环境
变量设置对其无效。

| 宏 | 默认值 | 效果 |
| -- | ------ | ---- |
| `SIMPLER_HOST_STRACE` | `1`（开） | `benchmark()` 计时标记在编译期所必需。缺失时 `benchmark()` 会抛出 `RuntimeError`。 |
| `SIMPLER_DFX` | `1`（开） | 设备端分析总开关（编排器/调度器指标、PMU 计数器、scope 统计、swimlane trace）。子开关都需要它为 `1`。 |

### 运行时环境变量

| 变量 | 默认值 | 效果 |
| ---- | ------ | ---- |
| `SIMPLER_DEVICE_STRACE_ENABLE` | 关 | 设为 `1` 开启设备域 `[STRACE]` 标记。`benchmark()` 在 worker 运行期间开启，结束后恢复原设置。时钟对齐也会请求设备计时。 |

### 基准测试环境变量

`pypto-lib` 的 golden 基准测试框架读取 `PYPTO_BENCH` /
`PYPTO_BENCH_ROUNDS` / `PYPTO_BENCH_WARMUP` / `PYPTO_BENCH_RAW`——这些
在本仓库中未定义也未被使用。其当前默认值见 `pypto-lib` 自身的文档。
`pypto.runtime.benchmark()`（本仓库自己的基准测试工具）在性能指南中
单独说明。

## 配套示例

`examples/runtime/distributed_callback.py` 为函数体写成 `...` 的 HOST 级 `SubWorker` 绑定 Python 回调。
回调读取 CHIP 计算结果，通过显式输出 Tensor 回传指标。`prepare()` 和调用方自行创建的
Simpler Worker 可以使用同一个回调。

## 相关链接

- [00-model](00-model.md) — 快速开始和模型词汇
- [04-debugging](04-debugging.md) — 常见故障模式
- [入门指南](../00-getting_started.md) — 运行时设置

### Host 窗口文件来源

对于声明了 `memory_source="host", init="engram_l1"` 的窗口，在 `compiled.prepare()`
或 `DistributedWorker` 中传入 `window_sources={"engram_l1": shard_files}`。
文件在**编译后**打开，按域内 rank 顺序排列。初始化从文件偏移零开始读取逻辑窗口大小，
之后恢复文件原有位置。文件由调用者管理。启用 `persistent=True` 后只在创建域时加载一次，
Host 和 Device 窗口都会保留上轮内容。
完整生命周期与错误约定见 [Host DDR 窗口](../../dev/passes/42-materialize_comm_domain_scopes.md)。

Rank 列表也可以包含连续 CPU `torch.Tensor`，例如
`window_sources={"engram_l1": [rank0_tensor, rank1_tensor]}`，或混合文件与 tensor。
Tensor 在创建域时按原始字节复制，不转换 dtype；来源至少包含窗口逻辑字节数。
初始化完成前须保持来源的存储与内容稳定。运行时能力检查在 worker 初始化阶段完成，不在每次 submit 重复执行。

## 在程序之间共享外部表

创建 worker 前准备普通输入与输出。两个 HOST 入口均以静态 `pld.DistributedTensor[[1, 65], pl.UINT8]` 声明表参数。初始化源按 members 顺序提供。本例每份源数据为 65 字节，每个物理槽占 128 字节。

```python
from pypto import DataType
from pypto.runtime import DistributedWorker, DomainBufferSpec

with DistributedWorker([prefill, decode]) as worker:
    with worker.create_comm_domain(
        members=[0, 1],
        buffers=[DomainBufferSpec("weights", (1, 65), DataType.UINT8)],
        memory_source="host",
        window_sources={"weights": [rank0_file, rank1_file]},
    ) as domain:
        weights = domain.tensor("weights")
        worker.submit(prefill, weights, prefill_output).result()
        worker.submit(decode, weights, decode_output).result()
```

`members` 按域内 rank 顺序列出本地 worker 下标。窗口在建域的 worker 上使用。
默认的 `memory_source="device"` 通过 CHIP 任务填充窗口，无需传入 `window_sources`。
退出域的 `with` 块时会等待已接受的调用完成并释放分配。
即使任务只使用 Host 张量，mailbox 和 Direct MPI 都可能持有窗口直到对应的 Run 完成。

在 A2/A3 的 `tensormap_and_ringbuffer` 运行时上，如果程序通过
`pld.alloc_window_buffer(..., memory_source="host")` 声明窗口，并用 `pld.tile.remote_load`
等操作读取其他 rank 的窗口，即使未使用预取，编译器也会自动为通信域请求 SDMA。

外部 Host 域需要访问远端窗口时，给 `create_comm_domain()` 传入
`workspace_engines=("sdma",)`。Simpler 初始化设备工作区。仅用 `pl.load`
读取本地 Host 窗口无需映射远端窗口。原有参数 `enable_sdma` 不再选择传输方式。
需要通过 fork 继承内存时，显式指定 `l2_transport="mailbox"`。

A5 Host 域的异步远端 GET 需要指定 `workspace_engines=("urma",)`，底层运行时要求
成员从 worker 0 开始连续排列。

### 外部域的 URMA 会话

**在一次 InCore 调用内，每个 AIV 对每个外部 URMA 域只能调用一次 `make_session`，该域的所有远端窗口必须共用这个会话（session）。** 在同一队列组上再次创建 session 可能导致之前的等待失败，即使数据已经到达。

假设 `worker.submit` 传入同一外部设备域中的 `domain.tensor("act")` 和 `domain.tensor("scale")`。下面的 InCore 代码用同一个 session 提交两笔 PUT。每个发起传输的 AIV 都将结果写入自己的本地 `status` 缓冲区，其类型为 `pl.InOut[pl.Tensor[[1], pl.INT32]]`。

```python
s = pld.system.make_session(pld.get_comm_ctx(act))
sent_act = pld.tensor.put_async(act, peer, local_act, session=s)[1]
sent_scale = pld.tensor.put_async(scale, peer, local_scale, session=s)[1]
ok_act = pld.system.wait_event(sent_act)
ok_scale = pld.system.wait_event(sent_scale)
if ok_act and ok_scale:
    pl.write(status, [0], 1)
else:
    pl.write(status, [0], 0)
```

先执行两次等待，再判断结果，避免第一次等待失败时跳过第二次。仅当 `status[0]` 为 `1` 时才可复用这两个源缓冲区。若为 `0`，按传输失败处理。本地标志不会通知接收方。若对端正在等待，请[通知对端成功或失败](02-primitives.md#a5-get-put)。

请在每次 `worker.submit` 时核对实际绑定。若两个窗口属于不同域，则分别创建 session。外部域与程序内部分配的域一定不同。编译器无法判定两个外部 HOST 形参是否共域时会给出警告，保留代码中指定的 session 关系。若运行时这两个形参绑定到同一域，两个独立句柄仍可能冲突。
