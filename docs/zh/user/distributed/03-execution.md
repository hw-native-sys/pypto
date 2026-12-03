# 执行

> **旧 Python 接口示例：** 本页为兼容现有用法保留 `platform=` 调用，
> 这些调用会发出 `DeprecationWarning`；新代码应使用 `backend_type` 和
> `execution_mode`。参见[目标映射](../../dev/08-entry-points.md#迁移旧-platform-示例)。

一次性的编译并派发调用足以应付快速测试。生产代码则会将设置成本——
fork chip 进程、组装 kernel——分摊到可复用的 `DistributedWorker` 上的多次
派发中。

分发时使用 `worker=` 选择下一层的逻辑编号。在 HOST 编排函数中，
它索引配置的设备。在 POD 编排函数中，它索引 HOST worker。
`pld.num_workers()` 返回直属 worker 数量。HOST 代码仍可使用
`device=` 和 `pld.world_size()`。

## DistributedWorker

通过 `compiled.prepare()` 获得。设置（fork、通信引导、kernel 组装）仅执行一次；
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
| `compiled.prepare(config=None, *, extra_compiled=(), persistent=False, reset_persistent_windows=None, window_sources=None, callbacks=None, sub_worker_overrides=None, startup_timeout_s=None)` | 创建 worker、fork 芯片进程，返回 `DistributedWorker`。作为上下文管理器使用。 |
| `rt(x, y, z)` | 单次分发——转换参数，调用 host_orch。 |
| `rt.run(compiled, x, y, z)` | 多程序分发——选择目标程序。 |
| `rt.submit(compiled, x, y, z)` | 有界异步分发——返回 `DistributedRunHandle`。 |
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

当 Simpler 绑定支持 MPI 且已安装可选的 `mpi4py` 包时，独立的 A3 tensor-map L3 默认使用 Direct MPI。
较早的 Simpler 版本、编译时未启用 MPI 的绑定以及未安装 `mpi4py` 的环境均使用 mailbox。使用 Direct MPI 时，
`rt.alloc_tensor()` 返回 `MpiDeviceTensor`，可传给 `rt.copy_to(device, host)`、
`rt.copy_from(host, device)` 和 `rt.free_tensor(device)`。拷贝的 Host 端
使用连续的 CPU 张量。使用继承的 Host 张量、外部窗口来源或依赖、SubWorker
或 SDMA 时走 mailbox，`rt.alloc_tensor()` 返回 `DeviceTensor`。
需要设备指针或可导出分配时，使用 `compiled.prepare(l2_transport="mailbox")`。
如果 Direct MPI 启动失败，PyPTO 会报告底层错误，并提示可显式选择 mailbox 进行本机执行。
mailbox 使用设备指针拷贝时，Host 端可以传入连续的 CPU 张量或 Host 指针，并显式指定字节数。

- **`config`**——可选的 `RunConfig`，仅用于按给定的 ring sizing 预热
  runtime arena 缓存，使首次派发跳过约 800ms 的冷构建。它**不会被保留**：
  每次派发仍需自己传入 `config=`。预热只有在*首次*派发的 sizing 与预热
  时使用的一致时才有收益——见 `docs/en/dev/05-runtime-ring-sizing.md` 中
  arena 预热一节。
- **`persistent=True`**——在 worker 整个生命周期内保留 CommDomain
  window，而不是每次派发都分配/释放。与 **`reset_persistent_windows`**
  搭配使用，后者决定保留的 window 是否在两次请求之间清零（正确性与
  开销的权衡）。见 `docs/en/dev/06-persistent-l3.md`。
- **`extra_compiled`**——见下方"在同一个 worker 上运行多个程序"。
- **`startup_timeout_s`**——可选地覆盖 Simpler 对 fork worker 层级报告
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

重叠分发必须使用不同的可变输入和输出 buffer；对应的 `result()` 返回前不得修改或
释放这些 buffer。只读常驻权重可以共享。关闭 worker 时会按 FIFO 顺序排空所有已接受
的 handle。诊断用双遍 swimlane 采集仍保持同步，并返回一个已经完成的 handle。

### 常驻张量的所有权

常驻参数只能用于 prepared worker。`DeviceTensor` 必须由执行它的同一个
`DistributedWorker.alloc_tensor` 返回；`StackedDeviceTensor` 也可由该 worker 的
本地分配与远端域视图组合构造。这些接口会在每个设备张量或分片上保留 Simpler
owner `Buffer`，使无地址 wire ABI 能构造有效的 Tensor descriptor。手工包装裸指针，
或把常驻张量交给另一个 worker，都会被拒绝。

## 远端部署

DSpark 回放示例在各种部署下都启动 Direct MPI。本机卡通过 `--local-devices`
指定，每台远端主机通过一项 `--remote HOST=ID[,ID...]` 传入。使用远端卡时需
提供可达的 `--local-host`。纯远端部署可以省略 `--local-devices`。

通过 `compiled.prepare(deployment=...)` 传入 `DistributedDeployment`，声明控制器地址和各主机的卡。
PyPTO 注册 CHIP callable，随后由 Simpler 的 `Worker.init()` 为每张卡启动一个 MPI L2。
全同机部署也走这条路径。逻辑 rank 先按本机卡顺序分配，再按输入顺序分配远端主机与卡。

```python
from pypto.runtime import DistributedDeployment, RemoteChipTarget

deployment = DistributedDeployment(
    controller_host="192.0.2.10",
    local_device_ids=(4,),
    remote_chips=(RemoteChipTarget("192.0.2.20", 4),),
)
with compiled.prepare(deployment=deployment) as worker:
    worker.run(compiled, *args)
```

首版远端路径支持 A3 Device-source Fabric 域（`a2a3`、
`comm_profile="a3-fabric-v1"`）及对应模拟器配置（`a2a3sim`、
`comm_profile="sim"`）。应用在 Linux 上运行，各主机采用相同的 MPICH 与 Python
环境。远端主机需要能访问控制器地址。

### 设备 push/notify 派发组

在 `@pl.jit.host` 编排函数中，通过显式 `pl.parallel` 表达需要交换数据、相互等待通知的卡：

```python
for rank in pl.parallel(pld.world_size()):
    chip_step(window, device=rank)
```

每次迭代直接调用同一个 CHIP 入口，并指定独立的逻辑设备。标量表达式和 tensor
视图用于构造逐卡参数，通信域在循环外分配。编译器生成组作用域，收集全部成员参数后，
统一调用 Simpler 的 `submit_next_level_group`。参数构造和校验在组发布前完成；
空迭代范围对应空提交。

各 CHIP Task 内使用 `remote_store`、`notify` 和注册型 `defer_wait` 表达设备阶段，
消费者依赖 waiter 的延迟完成 token。现有通信 fence pass 提供发布标记，A3 executor
提供任务入口缓存处理。应用定义接收槽、信号 epoch、容量及各参与者等待的 peer 集合。
成组接纳提供参与卡的执行机会，设备通知表达 payload 就绪。

相互等待的设备阶段组织在每卡同一个 CHIP Task 内。每卡保持一个在途 L2 Task，
使用同一卡的后续组在当前任务完成后调度；任务内通过独立接收槽和信号区分各块。

首版组形式为独立迭代、每次迭代一个无条件直接 CHIP 调用。嵌套循环、条件分支、
循环携带值和逐成员 TaskId 提交会得到编译诊断。普通 `pl.range` 使用现有提交行为。
远端产物入口绑定版本为 2，使用组契约时重新编译产物。

| API | 调用约定 |
| --- | -------- |
| `rt.allocate_domain(name, window_size=..., buffers=..., members=None)` | 首个请求前建立保留的 Device 域。成员使用逻辑 rank，默认全部 rank。 |
| `rt.bind_domain(compiled, name, domain)` | 将生成的作用域名称（如 `comm_d0`）绑定到该分配。完整且有序的 buffer 布局及成员必须匹配。 |
| `with rt.request(domain): ...` | 在拷贝、HOST 决策、多次派发和回读期间持有 runtime 独占；退出前等待已接纳派发的句柄完成。 |
| `rt.remote_tensor(domain, rank, buffer, shape, dtype, byte_offset=0)` | 借用远端成员指定 Device buffer 的视图，返回没有 `data_ptr` 的 `RemoteDeviceTensor`。 |
| `rt.copy_remote_to(view, host)` / `rt.copy_remote_from(view, host)` | 请求作用域内同步分块拷贝 CPU 连续 tensor，shape 和 dtype 必须匹配。 |
| `rt.copy_domain_to(domain, rank, buffer, host, byte_offset=0)` / `rt.copy_domain_from(...)` | 在请求作用域内上传或读取本地、远端成员的指定 buffer；rank 为逻辑部署 rank。 |
| `rt.release_remote_tensor(view)` | 注销根视图及其切片，存储由通信域持有。 |

使用 `simpler.task_interface.CommBufferSpec`，物理 buffer 大小按 64 字节对齐。
`window_size` 表示应用 buffer 的窗口容量；PyPTO 自动追加保留的 64 字节
`__pypto_order` buffer 并增大实际窗口。该成员本地 buffer 提供稳定的 DAG
顺序，不依赖控制端 HOST 内存。绑定同一分配的各阶段必须声明相同的完整
有序布局（含 padding）。生成的通信上下文携带域身份，由目标 L2 绑定自身设备指针。

远端部署启用保留域执行，并禁用自动窗口重置。应用应在 `request()` 内显式
初始化数据和状态。Simpler 的域独占作用域会拒绝冲突请求。确认各对端已解除映射后，
运行时释放窗口。

远端 tensor 存储来自保留的 Device 域 buffer。通过域复制接口上传数据，并使用
`RemoteDeviceTensor` 视图作为参数。裸指针分配和内存查询接口面向本地卡；
Simpler 通用远端分配接口提供 HOST staging，设备驻留由域视图表达。混合 `StackedDeviceTensor`
可以包含本地分配的 `DeviceTensor` 与远端视图，其逻辑 rank 须与派发位置一致。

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

跨设备分片——通过 `rt.alloc_stacked_tensor()` 获得：

```python
# Host 张量沿 dim 0 分片——分片[i] 存在卡 i 上。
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

one-shot 只接受 host `torch.Tensor` 参数。它会拒绝 `DeviceTensor` 和
`StackedDeviceTensor`；这两种常驻参数都必须使用 prepared worker。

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

worker 复用其芯片进程和通信设置——没有 fork 开销。`compiled_b` 必须通过
`extra_compiled=` 传入，`rt.run(compiled_b, ...)` 才能找到它；传入未注册的
程序会抛出 `ValueError`。准备多个程序也会让 worker 进入多程序模式，此时
`rt(*args)` 快捷方式含义不明确会抛出 `TypeError`——包括主程序在内的每个
程序都必须显式通过 `rt.run(...)` 派发。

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
| `SIMPLER_DEVICE_STRACE_ENABLE` | 开（未设置或非 `"0"`） | 运行时切换设备域 `[STRACE]` 标记。设为 `0` 可在保留 host 标记的同时抑制设备标记。 |

### 基准测试环境变量

`pypto-lib` 的 golden 基准测试框架读取 `PYPTO_BENCH` /
`PYPTO_BENCH_ROUNDS` / `PYPTO_BENCH_WARMUP` / `PYPTO_BENCH_RAW`——这些
在本仓库中未定义也未被使用。其当前默认值见 `pypto-lib` 自身的文档。
`pypto.runtime.benchmark()`（本仓库自己的基准测试工具）在性能指南中
单独说明。

## 配套示例

`examples/runtime/distributed_callback.py` —— 函数体写成 `...` 的 HOST 级 `SubWorker`，于是它作为
纯 Python 回调运行在 fork 出来的编排进程里。当逻辑无法在编译期写出来时就用这个形态：需要读取实时模型
状态的采样闭包、host 侧指标收集器、结果检查器。

## 相关链接

- [00-model](00-model.md) — 快速开始和模型词汇
- [04-debugging](04-debugging.md) — 常见故障模式
- [入门指南](../00-getting_started.md) — 运行时设置

### Host 窗口文件来源

对于声明了 `memory_source="host", init="engram_l1"` 的窗口，在 `compiled.prepare()`
或 `DistributedWorker` 中传入 `window_sources={"engram_l1": shard_files}`。
文件在**编译后**打开，按域内 rank 顺序排列。初始化从文件偏移零开始读取逻辑窗口大小，
之后恢复文件原有位置。文件由调用者管理。启用 `persistent=True` 后只在创建域时加载一次，
Host 与 Device 窗口默认均在复用前清零。设置 `reset_persistent_windows=False` 可保留已加载的表，
此时所有复用通信 buffer 的状态均由调用者管理。清零不会重新执行 initializer。
完整生命周期与错误约定见 [Host DDR 窗口](../../dev/passes/50-materialize_comm_domain_scopes.md)。

Rank 列表也可以包含连续 CPU `torch.Tensor`，例如
`window_sources={"engram_l1": [rank0_tensor, rank1_tensor]}`，或混合文件与 tensor。
Tensor 在创建域时按原始字节复制，不转换 dtype；来源至少包含窗口逻辑字节数。
初始化完成前须保持来源的存储与内容稳定。运行时能力检查在 worker 初始化阶段完成，不在每次 submit 重复执行。

## 在程序之间共享外部表

外部窗口参数走本机 mailbox 路径，调用时省略 `deployment`。Direct MPI 部署使用
`prepare_domains`、`bind_domain` 或 `share_domain` 绑定编译产物的通信域布局。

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
A5 Host 域的异步远端 GET 需要指定 `workspace_engines=("urma",)`，底层运行时要求
成员从 worker 0 开始连续排列。退出域的 `with` 块时会等待已接受的调用完成并释放分配。

## 显式资源规划与普通 CPU 输入输出

`compiled.domain_layouts(world_size=..., **scalars)` 在启动前查询成员、命名槽位、逻辑/物理字节数、偏移、存储来源和 workspace 引擎。动态尺寸提供整数绑定。`rt.prepare_domains(compiled, **scalars)` 按计划分配并绑定 Device、无 workspace engine 的域；计划中的窗口尺寸为应用 payload，运行时另加排序槽。

`rt.share_domain(domain, [(artifact_a, scope_a), (artifact_b, scope_b)], **scalars)` 显式共享窗口，在发布绑定前核对全部产物的成员顺序和完整命名布局。本地与远端部署均使用该绑定。

参数使用独立 Device 驻留域。`domain_tensor` 借用本地或远端 buffer，`stack_domain_tensor(..., shard_axis=...)` 创建输出分片，`alloc_stacked_tensor(host, domain=..., buffer=..., shard_axis=...)` 上传。`[round,rank,...]` 指定 `shard_axis=1`，保留 HOST 的 `x[round,rank]` 索引；正步长 view 保留 stride 和范围。显式复制要求 dense 设备 view，`copy_stacked_from` 恢复 HOST 原轴顺序。上传、运行和回读由同时持有通信域与参数域的 `request` 保护。

remote 同步 `run()` 自动将普通连续 CPU 参数搬到独立 Device staging 域，全部输出下载成功后才发布到调用者。每次调用只向参与 rank 复制实际参数覆盖的范围，大权重适合显式驻留复用。不同底层 storage 的地址重叠会在分配前报错；跨卡冲突读写别名要求显式通信窗口。HOST 可读取尚未由 CHIP 写入的 CPU 标量，包含 HOST `pl.assemble` 的调用需使用其他执行路径。异步 `submit()` 使用驻留参数，HOST 标量传入 Python 值。

现有产物 manifest 增加生成源码哈希、布局与编译时 CommContext ABI，冷加载恢复；`validate_artifacts()` 检查源码，`prepare()` 再与 Simpler native 的 `COMM_CONTEXT_ABI` 核对。需联合重编兼容的 Simpler/PyPTO 扩展。
