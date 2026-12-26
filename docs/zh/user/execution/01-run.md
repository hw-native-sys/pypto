# 运行

> **旧 Python 接口示例：** 本页为兼容现有用法保留 `platform=` 调用，
> 这些调用会发出 `DeprecationWarning`；新代码应使用 `backend_type` 和
> `execution_mode`。参见[目标映射](../../dev/08-entry-points.md#迁移旧-platform-示例)。

派发一个 `CompiledProgram`，并让常驻数据真的常驻。

## 概念

`CompiledProgram` 是一个句柄：指向编译产物，外加运行时启动它们所需的元数据。
`ChipWorker` 持有设备连接与注册。program 执行先通过
`compiled = kernel.compile(*args, config=cfg)` 取得句柄，再调用
`compiled(*args, config=cfg)`；库代码需要显式 worker 或服务化运行时预注册 kernel 时，
也可以使用 `worker.run(compiled, *args)`。

program 执行按参数方向传输主机 Tensor；`DeviceTensor` 跳过这些传输，使常驻权重和
KV cache 成为可能。直接 `kernel(*args)` 使用独立的 eager 路径：要求先调用
`pypto.torch.init()` 并传入真实 NPU Tensor，在当前 Torch stream 上借用其 storage，
使用 KERNEL 契约/缓存，与 `.compile()` 的 PROGRAM 契约/缓存分开。
它不提供主机 Tensor 或模拟器的 program 派发。eager 前置条件见
[kernel 模式](../../dev/runtime/kernel-mode.md)。

## 快速上手：把权重留在设备上

<!-- doctest: setup -->
```python
import pypto.language as pl
import torch
from pypto import ir
from pypto.runtime import ChipWorker, RunConfig

ROWS, COLS = 128, 128
PLATFORM = "__PLATFORM__"


@pl.jit
def add_kernel(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        ta = pl.load(a, [0, 0], [ROWS, COLS])
        tb = pl.load(b, [0, 0], [ROWS, COLS])
        pl.store(pl.add(ta, tb), [0, 0], out)
    return out


torch.manual_seed(0)
A = torch.randn(ROWS, COLS, dtype=torch.float32)
B = torch.randn(ROWS, COLS, dtype=torch.float32)

# A DeviceTensor carries no shape/dtype for the @pl.jit specializer to read, so
# the resident-weight pattern below runs a *compiled* program rather than the
# jit entry directly.
compiled = ir.compile(add_kernel.lower(A, B, torch.zeros(ROWS, COLS)), platform=PLATFORM)
```

<!-- doctest: run -->
```python
cfg = RunConfig(platform=PLATFORM)

with ChipWorker(config=cfg) as w:
    resident = w.alloc_tensor((ROWS, COLS), torch.float32, init=B)  # stays on device
    for _ in range(3):                                              # three "batches"
        out = torch.zeros(ROWS, COLS, dtype=torch.float32)
        w.run(compiled, A, resident, out)
        torch.testing.assert_close(out, A + B, rtol=1e-4, atol=1e-4)
    w.free_tensor(resident)
```

`alloc_tensor` 返回一个 `DeviceTensor`，编译后的程序在任何接受 `torch.Tensor` 的位置都接受它。运行时把这块 buffer 当作已经常驻，对该实参跳过 H2D 与 D2H。

多个 L2 参数共用一块 CPU 内存时，建议用 `torch.frombuffer` 创建一个 Tensor，
再传入 `base[:64]` 和 `base[64:]` 这样的切片。这样可以在多次调用中保留同一存储标识
和各视图的字节偏移。分别包装地址范围重叠的内存时，即使实际使用的元素互不重叠，
运行时也可能无法判断它们是否属于同一块存储。请保留底层内存直到调用结束。

## 机制

### `CompiledProgram` 的契约

| 成员 | 给你什么 |
| ---- | -------- |
| `output_dir` | 产物在哪 |
| `platform` / `backend_type` | 它是为什么构建的；worker 会校验前者 |
| `param_names` / `output_indices` / `has_return` | 调用形状，供自行绑定实参的 harness 使用 |
| `program` | 交给 `compile` 的那份 `Program` —— 通常是未经 pass 的，且经 `from_dir` 重建后为 `None` |
| `chip_callable` / `runtime_name` / `runtime_config` | 运行时侧的句柄 |
| `validate_ir` | 逐 pass 的语义对比（[精度](../precision/00-workflow.md)） |
| `from_dir` / `load` | 从已保存的产物目录重建句柄 |

> **`compiled.program` 不是产出那些产物的那份 IR。** 它是你交给 `compile` 的那个 `Program`，原样存下；codegen 实际跑的那份变换后程序并不保留，而经 `from_dir` 重建的句柄根本没有 program。
>
> 在通常的 `ir.compile(MyProgram)` 路径上，那份输入是未经 pass 的 IR。但不必然如此 —— 上面的准备代码编译的是 `add_kernel.lower(...)`，那本身已经降级过，所以**在那里** `compiled.program` 是过了 pass 的。这个属性不对此做任何承诺，它只是把收到的东西交回来。要专门拿降级后的 IR，用 `kernel.lower(*args)` 或读一份 pass dump。

### 显式派发

`worker.run(compiled, *args)` 是一次性的。`worker.register(compiled)` 返回一个跳过逐次查找的句柄，热循环要的就是它：

<!-- doctest: run -->
```python
worker = ChipWorker(config=RunConfig(platform=PLATFORM))
try:
    handle = worker.register(compiled)               # eager registration
    out = torch.zeros(ROWS, COLS, dtype=torch.float32)
    for _ in range(3):                               # hot loop, no cid lookup
        handle(A, B, out)
    torch.testing.assert_close(out, A + B, rtol=1e-4, atol=1e-4)
finally:
    worker.close()                                   # cids + DeviceTensors released
```

`register` 触发一次装配与加载；返回的句柄才是你每次 launch 调用的东西。`close()` 释放这些注册，以及调用方忘记释放的 `DeviceTensor`。

### `DeviceTensor`

| 规则 | 细节 |
| ---- | ---- |
| **由 worker 分配** | `w.alloc_tensor(shape, dtype, init=...)` |
| **不会自动拷回** | 用 `w.copy_from(host_ptr, t.data_ptr, t.nbytes)` 读回来 |
| **显式释放** | `w.free_tensor(t)`；`close()` 是兜底，不是方案 |
| **绑定在它的 worker 上** | 不能移交给另一个 `ChipWorker` |

在 A2/A3 和 A5 上可用 `exportable=True` 分配 VMM 内存，再调用
`exported = worker.export_buffer(tensor)`。Simpler 优先选择 Fabric V2。共享租约前，
请检查 `exported.handle_type`。`"fabric"` 要求消费者选择同一 SuperPoD 内的设备，
回退到 `"ipc"` 时则要求同一主机和同一设备。PyPTO 的分布式 worker 仅支持通过本地 mailbox 路径导出。

消费者在自己的当前 ACL context 中通过 `simpler.buffer_export.BufferMapping` 导入租约。
原 worker 仍持有内存所有权。
调用方必须保持 worker 和 mapping 存活。释放 tensor 或关闭 worker 前，依次完成：
等待外部访问结束、注销外部资源、成功关闭 mapping、调用
`worker.release_export(exported)`。仍有导出租约时，free 和 close 会拒绝清理。
`BufferExportError` 通过 `error.exported` 提供尚未确认的租约，调用
`release_export(error.exported)` 确认并释放它。`BufferImportError` 通过
`error.mapping` 提供可重试清理的映射；应在导入 context 中完成清理后再释放源租约。

真实控制超时会保留原始载荷。迟到回执到达后重试 `release_export`，将对账同一条
RETAIN/RELEASE，而不重新执行原命令。这只恢复清理能力，不重新开放已隔离的计算
endpoint；应关闭该 worker 并创建新实例。分配回执未决时 close 会拒绝；分配回滚
未完成的资源仍由 worker 持有，可再次 close。VMM free 失败会撤销使用资格，同时
保留仅用于清理的身份：可重试 `free_tensor` 或 close，不可继续计算、复制或导出该 tensor。

仅通过保密通道向可信消费者共享句柄。两种句柄都不校验导入进程的 PID。
请勿记录句柄，释放租约也无法撤销已泄露的句柄。CANN 限制同一句柄的重复导入，
同一 backing 应复用一个消费者 mapping。

### 低精度张量分配的数据类型

运行时用 `FP8E5M2` 表示 E5M2 张量。如果所安装的 PyTorch 提供
`torch.float8_e5m2`，主机端可直接使用它。编排代码将 `pl.HF8` 和
`pl.FP4E1M2X2` 的分配描述为 `UINT8` 字节缓冲区，核内代码保留声明的元素类型。

### 影响派发的 `RunConfig` 字段

`RunConfig` 同时携带编译侧与运行时侧设置；编译侧那些见[上一页](00-compile.md)。派发时要紧的是：

| 字段 | 效果 |
| ---- | ---- |
| `platform` / `device_id` | 用哪块设备，以及 worker 会接受哪种产物 |
| `enable_chip_swimlane` / `enable_dep_gen` / `enable_pmu` / `enable_dump_args` / `enable_scope_stats` | DFX 采集（[性能](../performance/00-swimlane.md)） |
| `ring_task_window` / `ring_heap` / `ring_dep_pool` | Worker 启动时固定的[环形缓冲区容量](../performance/05-memory.md) |
| `calendar_pgo_mode` | A5 Host Build Graph（HBG）Calendar 缓存未命中时的性能反馈优化（PGO）策略 |

一次性执行时，通过 `config` 传入容量。复用 Worker 时，在 `ChipWorker(config=...)`
或 `compiled.prepare(config=...)` 中设置容量。后续调用可省略容量或重复传入相同值，
传入不同值会触发 `ValueError`。

平台自动选择 AICPU 线程数。新代码请省略 `RunConfig.aicpu_thread_num`。
为兼容旧代码，PyPTO 仍接受该字段，但忽略其值。传入 `None` 或 `0` 以外的值
会触发 `DeprecationWarning`。

### 选择顶层 Calendar 桶号

在 A5 HBG（含 A5 仿真）上启用缓存时，每次执行顶层 CHIP 编排都要调用一次
`pl.system.set_outer_calendar_hash(key)`。桶号支持完整的无符号 64 位整数范围。
固定调度可以显式选择 `0`。PyPTO 不提供默认值。漏设、重复设置或在 Graph 内设置时，
Simpler 会在绑定阶段报错。

例如，任务数量仅由 `count` 决定时，可以直接用它分桶。

```python
import pypto.language as pl


@pl.jit.incore
def increment(x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]]):
    tile = pl.load(x, [0, 0], [16, 32])
    return pl.store(pl.add(tile, 1.0), [0, 0], x)


@pl.jit
def repeat_increment(x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]], count: pl.Scalar[pl.INDEX]):
    pl.system.set_outer_calendar_hash(count)
    for _ in pl.range(count):
        x = increment(x)
    return x
```

同一注册内，如果任务顺序、数量、内核、启动宽度、依赖关系或 Graph 插入位置不兼容，
请使用不同的桶号。每个 Graph 的 [`calendar_hash`](../language/01-functions.md)
独立于顶层桶号。对于读取 HOST 控制张量的 CHIP 程序，PyPTO 仍会在注册时关闭缓存。

原先在 `RunConfig`、即时调用、HOST 调用或 `pl.submit` 里通过 `outer_calendar_hash=`
指定桶号的代码，需要将分桶逻辑移入 CHIP 函数体。使用新版 Simpler 头文件重新编译已有的编排产物。
该接口在 A2/A3 和 TMR 上无操作。

三种 `calendar_pgo_mode` 都复用已缓存的计划。缓存未命中时，`"default"`（`0`）训练顶层和 Graph 的计划，
`"graph_only"`（`1`）只训练 Graph 的计划，`"disabled"`（`2`）两者都不训练。
未训练的层会缓存静态计划。例如，从 `"disabled"` 切换到 `"default"` 时，只要静态计划仍在缓存中，
就会继续复用。需要重新训练时，请为对应层选择新桶号。该选项不影响编译和其他运行时。
使用即时执行模式时，可在 `pypto.torch.init()` 中设置一次或使用默认值。

在 A5 真机或仿真的 `host_build_graph` 运行时上排查问题时，可用
`ChipWorker(config=cfg, runtime="host_build_graph", disable_pgo=True)` 为整个 Worker 关闭 Calendar 缓存和训练。
若要对比同一程序开启和关闭 PGO 的效果，可在默认开启 PGO 的 Worker 上分别调用
`worker.register(compiled)` 和 `worker.register(compiled, disable_pgo=True)`，两个句柄使用独立的注册记录。
`worker.run(compiled, ...)` 和 Worker 上下文内的 `compiled(...)` 使用默认注册。
Worker 或注册时关闭了 PGO，单次派发无法重新开启。L3 用法见[分布式执行](../distributed/03-execution.md)。

**`RunConfig` 里有些字段属于 harness，不属于派发。** `rtol` / `atol`、`golden_data_dir`、`save_kernels` 与 `codegen_only` 是由系统测试 harness 读取的 —— 那条路径会编译、生成 golden 并比对。走 `compiled(...)`、`worker.run(...)` 或注册句柄时，它们不起作用；**尤其是 `codegen_only=True` 在这条路径上并不会阻止派发**，别指望用它来避免一次 launch。（`save_kernels_dir` 是例外：`RunConfig.compile_kwargs()` 会把它作为 `ir.compile` 的 `output_dir` 转发。）

## 边界情况

| 现象 | 原因 | 修法 |
| ---- | ---- | ---- |
| **worker 在首次派发前就拒绝该程序** | 产物的 `platform` 与 worker 不一致 | 用你要派发的平台去编译 |
| **JIT 入口拒绝 `DeviceTensor`** | eager 调用要求真实 Torch NPU Tensor；`.compile()` 无法从 `DeviceTensor` 推断 shape/dtype | 使用主机 metadata 样本或完整注解编译，再派发已编译的 program |
| **设备内存随 launch 增长** | `DeviceTensor` 没释放 | `free_tensor`，或用 `with` 圈住 worker |
| **派发不给 host/device 拆分** | `execution_time` 是整段墙上时间 | 用 `pypto.runtime.benchmark` 取 `device_wall_us` / `host_wall_us` |

## 参见

- [编译](00-compile.md) —— 产出本页所派发的产物。
- [快速上手](../00-getting_started.md) —— 同样的内容，最短形式。
- [Host](../performance/06-host.md) —— 当该缩的是 host 那一段时。
- [分布式执行](../distributed/03-execution.md) —— 多 rank 的 worker。
