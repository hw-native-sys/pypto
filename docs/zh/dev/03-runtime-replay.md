# 重放已有的 `build_output`

> **旧 Python 接口示例：** 本页为兼容现有用法保留 `platform=` 调用，
> 这些调用会发出 `DeprecationWarning`；新代码应使用 `backend_type` 和
> `execution_mode`。参见[目标映射](08-entry-points.md#迁移旧-platform-示例)。

在不从 DSL 重新编译的前提下，重跑、修改并重新测量一个已编译的
`build_output/<jit_dir>/`。本页引用的各项诊断开关记录在
[运行时 DFX 开关](03-runtime-dfx.md)。

需要在改完 kernel cpp 之后重新跑一遍编译产物（典型场景：手调 kernel
后用 PMU / swimlane / args-dump 验证修改是否正确），使用 debug 专用
的 [`pypto.runtime.debug.replay`](../../../python/pypto/runtime/debug/replay.py)
模块。L2 构建复用与普通 `compiled(...)` 派发相同的路径，L3 构建则经由从目录重建的
`DistributedCompiledProgram` 派发。两者的 DFX 开关行为完全一致。

```python
from pypto.runtime.debug import replay
from pypto.runtime import RunConfig

replay(
    "build_output/_jit_xxx/",
    a, b, c,
    config=RunConfig(
        platform="a2a3sim",
        enable_pmu=2,
        enable_chip_swimlane=True,
    ),
)
```

CLI 形式（从目录里的 `golden.py` 加载输入）:

```bash
python -m pypto.runtime.debug.replay build_output/_jit_xxx/ \
    --pmu 2 --swimlane --log-level debug
```

默认 `recompile=True` 会强制清掉缓存的 `.so` / `.bin`,确保手改的 cpp
能被重新编译。`recompile=False`（或 CLI 的 `--no-recompile`）只关闭该
强制失效；runtime / PTO-ISA 兼容性检查仍会运行，并可能清理和重建缓存产物。
复用还要求 runtime 与 PTO-ISA 的身份都能确定。runtime 源码 checkout 必须
保持干净；安装版 runtime 也可以使用内嵌的 build commit。PTO-ISA 目前必须是
干净的 Git checkout。若任一身份无法确定，PyPTO 会按安全失败策略重新构建，
而不会信任已有二进制。
`--log-level` 接受和
`PYPTO_RUNTIME_LOG` 相同的值（`debug`、`info`、`timing`、`warn`、
`error`、`null`）;加上 `--log-sync-pypto` 可以把同一档位推到
PyPTO 的 C++ logger。

传 `validate=True`（或 `--validate`）会在执行结束后,用
`golden.py::compute_golden` 计算参考输出,并按 `golden.py` 里声明的
`RTOL` / `ATOL` 公差逐 output 比对;不一致会抛 `AssertionError`。
该开关需要目录里存在 `golden.py`（`ir.compile` 默认会产出）。

## 改 `.pto` 而不是 cpp

`replay`（以及自动生成的 `debug/run.py`）在清理 cpp 二进制之前会先
按 mtime 扫描 `ptoas/*.pto`：任何比同名 `ptoas/<unit>.cpp` 新的
`.pto` 都会触发一次 `ptoas` 重跑，新生成的 body 会 splice 到所有命中
的 `kernels/<core>/<func>.cpp` —— 也就是在两条 sentinel
`// --- ptoas-generated code ---` 与 `// --- Kernel entry point ---`
之间替换。随后照常走 cpp → `.so` 重编译。

| 改了哪些文件 | 实际触发的路径 |
| ------------ | -------------- |
| 只改 `kernels/<core>/<func>.cpp` | `cpp → .so`（保持原有行为） |
| 只改 `ptoas/<unit>.pto` | `pto → cpp → .so`（新增 —— splice + 重编译） |
| 两者都改 | `.pto` 决定 body 段；用户在 cpp wrapper / header 上的改动保留 |

需要 `ptoas` 可被发现（`PTOAS_ROOT` 或 `PATH`）；找不到时静默跳过。
关闭方式：`--no-rebuild-from-pto` 或 `PYPTO_REBUILD_FROM_PTO=0`。
若 `.pto` 编辑会改变 kernel 函数签名，**不在本特性范围**：保存的
wrapper 模板对不上,必须重新 `ir.compile()`。

## 自动生成的 `debug/run.py`

`ir.compile()` 会在 `<output_dir>/debug/run.py` 写一个自包含的
重跑脚本，用户只需要记住一条命令：

```bash
python build_output/<jit_dir>/debug/run.py
```

脚本是对上面 `replay` 流程的封装：

- 如果同目录有 `golden.py`，输入来自
  `golden.generate_inputs()`，并用 `compute_golden` 做数值校验。
- 否则（JIT 路径），输入由脚本内嵌的 shape / dtype 元数据构造，
  用户可自由修改用于实验。脚本还预留了一个
  `_user_compare(<参数名>)` 钩子，会在 `replay` 返回后自动调用 ——
  在里面手写 `assert torch.allclose(...)` 即可对 kernel 输出做
  自定义比对。
- 上面 "改 `.pto` 而不是 cpp" 一节描述的 `.pto` 重建流程在生成的
  脚本里同样生效：改一份 `ptoas/*.pto` 再跑一次,splice 自动发生。
  加 `--no-rebuild-from-pto` 可跳过。

生成过程是 **best-effort** —— 没有干净 orchestration 入口的程序
会静默跳过这一步，编译流程本身不受影响。

设置环境变量 `PYPTO_EMIT_DEBUG_RUNNER=0`（也接受 `false` / `no`，
大小写不敏感）可全局关闭。适合大型测试套件或 benchmark 流水线
（编译量大、不需要 runner）。关闭后底层的
`pypto.runtime.debug.replay` 模块 / CLI 仍可直接对 output 目录使用。

## 对重放的单芯片构建做 benchmark

重放是目录驱动的，但 `benchmark()` 需要一个活的 `CompiledProgram` 来拿
orchestration 参数元数据——这份元数据由 IR `Program` 派生，而目录里没有 IR。所以 `ir.compile()` 会在 `kernel_config.py` 旁边额外
写一个 `compiled_meta.json`（参数元数据 + platform + backend），
`CompiledProgram.from_dir()` 只凭它就能重建出完全可调用的程序——
**不重新编译 pypto、不重跑 pass**：

**`from_dir()` 只重载元数据，不重建源码。** 与 `replay` 不同，它既不做
`.pto` → cpp 拼接，也不失效二进制缓存，所以只调它可能让改动被静默忽略：
改了 `.pto` 不会传到 cpp，改了 cpp 也可能仍被缓存的 `.o` / `.so` 顶替。
按 `replay` 内部的做法显式补上这两步：

```python
from pypto.ir import CompiledProgram
from pypto.runtime import benchmark
from pypto.runtime.debug import invalidate_binary_cache, rebuild_kernel_cpp_from_pto

work_dir = "build_output/<jit_dir>/"
rebuild_kernel_cpp_from_pto(work_dir)  # 仅在改了 ptoas/*.pto 时需要
invalidate_binary_cache(work_dir)      # 丢弃缓存的 .o/.so，让改动真正被编译

compiled = CompiledProgram.from_dir(work_dir, platform="a2a3")
compiled(a, b, c)                                    # 正确性复检
stats = benchmark(compiled, [a, b, c], rounds=100)   # 以及计时
```

`platform` / `backend_type` 默认取编译时记录的值，可覆盖以在别的目标上重放
（例如 `a2a3sim` → `a2a3`）。运行时产物照常从 `kernel_config.py` 重新派生；
重载既不重写 sidecar，也不覆盖手改过的 `debug/run.py`。重建出的对象
`program` 为 `None`（IR 未持久化），`validate_ir()` 仍可从 `passes_dump/` 工作。
multi-orch 的父目录自身没有 sidecar——每个 `next_levels/<name>/` 子构建各有一份，
重载你要的那个子构建即可。分布式构建用
`DistributedCompiledProgram.from_dir`（见下一节）。

编译到**复用的 `output_dir`** 时，sidecar 始终描述本次编译的程序：写入是原子的；
若新程序在该目录下没有可记录的签名（multi-orch 父目录、无法提取签名的
orchestration、IR 中没有同名函数的子构建），则直接删除旧文件。
`ir.compile()` 本身不会清空 `output_dir`，正是这一步保证 `from_dir()` 不会
交出过期的参数 ABI。

一次构建究竟是哪种布局——顶层单个程序，还是每个 orchestration 一个子构建——
由本次 codegen 决定（`pto_backend.multi_chip_orch_names`），而不是扫描目录得出。
因此，上一次 multi-orch 编译遗留的 `next_levels/` 不会让随后编译到同一目录的
single-orch 构建被误判成 multi-orch：新的顶层产物照常可以通过 `compiled(...)`
和 `from_dir()` 访问。遗留的子构建不会被单芯片 codegen 改动，各自的产物与
sidecar 仍然成对匹配（只是整体过期），
`CompiledProgram.from_dir(next_levels/<name>)` 依旧能重放那次旧构建。

**判型标记不会跨构建类型存活。** 一个目录是 L2 还是 L3，由少数几个文件决定：
单芯片看顶层 `kernel_config.py` 与 `compiled_meta.json`，分布式看
`orchestration/host_orch.py` 与 `distributed_meta.json`；而 `replay()` 恰恰是在
「顶层没有 `kernel_config.py`」时才走 L3 路径。因此另一种类型遗留下来的标记不只是
「过期」，它会把整个目录重新指向那次旧构建（旧 L2 的 `kernel_config.py` 会让新的
L3 构建按 L2 重放；旧 L3 的 sidecar 会让 `DistributedCompiledProgram.from_dir`
在已是 L2 产物的目录上仍能加载）。所以每次新编译都会删除**本类型不写的**那些标记，
复用目录要么解析到刚编译的这次构建，要么显式报错。产物目录本身从不删除，只删这些标记。

## 重放 L3 / 分布式构建

Worker 将输入和输出描述符打包到根任务的 `TaskArgs`。生成的 HOST 入口按形参顺序
分别读取张量槽和标量槽，每个槽只解包一次。张量数组占用连续的张量槽，入口将它们绑定为
一个元组。标量槽保存无符号位模式。入口按声明的位宽还原有符号整数、转换布尔值，并解码
FP32 浮点值，包括按 FP32 传递的 FP16 和 BF16 参数。

函数体在切片、任务派发、分支合流和循环迭代间传值时都使用 Python 局部变量。
动态维度从 `x.shapes` 恢复。沿首维选取完整分片时生成 `x[r]`，循环中包含通信窗口操作时也适用。
通用切片沿用源 Buffer 标识，根据起始字节偏移和元素步长计算视图。
生成的 HOST 代码通过 Simpler 的 `orch.get_tensor_data` 读取标量，通过 `orch.host_view`
读取逐 Rank 参数需要的前缀。HOST 中的 `pl.assemble` 通过 `orch.set_tensor_data` 逐元素写入有效区域。
源和目标的数据类型不同时，先按 Torch 张量赋值的规则转换整个有效区域，再开始写入。
相同类型的拷贝无需分配这个临时张量。
Worker 负责跨调用管理存储访问。每次提交持有底层存储直到任务完成。

旧版 HOST 入口若直接构造 `MappedArg`，请先重新生成入口再用此版本的 Simpler 重放。
该构造函数现在要求传入参数方向。

对于普通 CPU `torch.Tensor` 参数，请在 `prepare()` 派生子进程前分配共享存储。
`DistributedWorker` 按派发槽位和形参缓存 HOST 描述符，每种组合最多保留一个。
同一个 Torch Storage 上的新视图只要基址、容量、字节偏移、形状、步长和数据类型相同，就可以复用该描述符。
Worker 假定共享存储在其生命周期内保持注册。
更换存储或改变视图元数据会触发重新绑定。任务完成后，用 `copy_()` 原地更新数据仍可保留原绑定。
注销程序时，Worker 会清除该程序缓存的 HOST 描述符。

重放前请重新编译使用 schema 12 至 17 的分布式程序，并配套重建 Simpler 和原生绑定。
生成的 HOST 代码会把读写方向传给 `MappedArg`，并按 CHIP 签名设置每个张量的方向。
`no_dep=True` 只跳过自动依赖推断，读写方向和传输方式保持不变。
所有签名统一使用 `distributed_meta.json` 的 schema 18。`from_dir` 在派发前校验有序形参元数据和生成的
HOST 源码的摘要。即使两个输入的类型相同，交换它们也会改变摘要。

CHIP 提交时可以对已就绪的 HOST 输入建立快照。对可能产生快照的每次提交，生成的 HOST
代码使用独立的 Simpler 嵌套作用域。退出作用域时释放引用，无需等待任务完成。这样在 HOST
继续构图期间，已完成的任务就能释放快照所占空间。

生成的 `host_orch.py` 在模块加载时导入 Simpler 辅助函数，只绑定程序实际用到的张量数据类型和
非默认张量标记。输入张量沿用 `TaskArgs.add_tensor` 和 `GroupTaskArgs.add_tensor` 的默认值
`TensorArgType.INPUT`。每次调用 HOST 入口时，都会重新构造任务参数。

`tensor.create` 的处理函数在原赋值位置生成 `orch.alloc(shape, dtype).tensor(shape, dtype)`。
形状可以依赖本次调用，未执行的分支不会分配内存。HOST 代码生成保留 Run 的隐式作用域，
所有循环迭代共用这个作用域。配置 [L3 HOST 堆](05-runtime-ring-sizing.md) 时，
应计入实际执行路径上的全部分配，包括循环中每次迭代的分配。作用域结束且下游消费者
执行完毕后，Simpler 可以回收存储。请在读取前写入所需的数据。

在一次 HOST 调用中，所属实例、通信域 ID 和代次（generation）均相同的外部窗口共用通信域句柄和
worker 到 rank 的映射。每个窗口保留自己的缓冲区索引和上下文参数。下次调用时，入口会重新解析通信域，
以便 Simpler 记录该次运行使用的通信域。

向显式指定的单个逻辑 worker 派发 CHIP 任务时，入口直接调用 `TaskArgs.add_tensor`
和 `orch.submit_next_level`。
对于窗口参数，入口先将 worker ID 映射到该成员在通信域内的 rank，再调用 `domain.member(rank)`。
编译器按 CHIP 清单中的张量槽位为 HOST 控制参数生成
`transfer=TensorTransfer.NONE`。编译器从 CHIP 编排推导哪些槽位要求 HOST 访问。
入口在运行时检查这些参数实际的 Buffer 地址空间。普通参数沿用 Simpler 的默认传输规则，
HOST 为 H2D，DEVICE 为 NONE。

对于 HOST 内置集合通信，入口从通信域获取 worker 列表，通过
`orch.submit_next_level_group` 提交一份 `GroupTaskArgs`。同层 SubWorker 调用使用
`orch.submit_sub`，无需指定芯片编号。

在 A5 和 A5 仿真的 `host_build_graph` 模式下，启用 Calendar 缓存的顶层 CHIP 编排
在每次绑定时调用一次 `rt_set_outer_calendar_hash(uint64_t)`。生成的 HOST 模块直接提交组任务。
HOST 张量索引用于决定参数的传输方式。注册、替换或导出 CHIP 函数时，
读取 HOST 控制张量不会改变缓存策略。
调用方必须[按调度兼容性分桶或显式关闭缓存](../user/execution/01-run.md)。
由于 Simpler 的 `CallConfig` 和 `OrchOps` 布局都有变更，需要一起重新生成 HOST 模块并编译 CHIP 动态库。

预备好的 Worker 复用同一个根编排注册，直到 Worker 关闭。每次 `submit` 同步完成构图后
释放本次派发的回调，派发帧保留缓冲区直到运行结束。

分布式（L3）程序——即 `@pl.jit.host` orchestrator 编译出的
`DistributedCompiledProgram`——支持同样的「改 `.pto` 再重跑」循环，
但它的 build 目录形态不同：**没有顶层 `kernel_config.py`**（每个 rank
的配置在 `next_levels/{rank}/` 下），host 驱动是
`orchestration/host_orch.py`，并且 `ir.compile()` 会额外写一个
`distributed_meta.json`：

```text
build_output/<jit_dir>/
  distributed_meta.json          # 参数元数据 + platform + DistributedConfig
  orchestration/host_orch.py     # L3 host 驱动
  next_levels/{rank}/            # 每个 rank 一个完整的单芯片子构建
      kernels/{aic,aiv}/*.cpp
      ptoas/*.pto
      kernel_config.py
```

`replay` 会自动识别这种布局（无顶层 `kernel_config.py` 但存在
`orchestration/host_orch.py`），并改用 Simpler L3 Worker 派发，
而不是单芯片路径。同样的 CLI / `debug/run.py` 流程无需改动：

```bash
python -m pypto.runtime.debug.replay build_output/<jit_dir>/
# 或
python build_output/<jit_dir>/debug/run.py
```

`.pto` → cpp 拼接和 `.so` 失效都会递归进每个 `next_levels/{rank}/`，
所以改 `next_levels/rank0/ptoas/<unit>.pto`（或直接改 kernel cpp）会
被识别，行为与单芯片完全一致。

重载时需要 `distributed_meta.json` 和与之匹配的 `orchestration/host_orch.py`。
既可以一次性调用，也可以留作可复用对象：

```python
from pypto.ir import DistributedCompiledProgram, DistributedConfig

# 一次性（对标单芯片的 CompiledProgram.from_dir）：
DistributedCompiledProgram.from_dir("build_output/<jit_dir>/")(a, b, c)

# 可复用对象（需要时覆盖持久化的 platform / 设备）：
prog = DistributedCompiledProgram.from_dir(
    "build_output/<jit_dir>/",
    platform="a2a3",
    distributed_config=DistributedConfig(device_ids=[0, 1]),
)
prog(a, b, c)
```

这里持久化的参数元数据是 HOST orchestrator 的（与 `host_orch.py` 匹配的
post-SSA 名字），chip callables 通过遍历 `next_levels/` 重建；
`distributed_config` 与 `platform` 一样可覆盖。

`distributed_meta.json` 与单芯片 sidecar 共用同一套加载逻辑，因而契约一致：
原子写入；当编译进该目录的程序没有可记录的签名时直接删除；加载时逐字段校验
（含 `distributed_config` 块）。所以手改或被截断的 sidecar 会以一个
`ValueError` 失败，并指明文件名与重新编译的修复方式。升级至 Simpler 的
`GroupTaskArgs` API 后，请重新编译已保存的 HOST 入口。

L3 replay 会把 `RunConfig` 中的运行时 DFX 字段透传到每个芯片派发，产物写入
`dfx_outputs/rank{r}/d{k}/`；onboard 泳道使用
[运行时 DFX 开关](03-runtime-dfx.md) 里描述的抓图/计时两趟协议。
因此「改完再跑」既支持正确性复检，也支持 L3 运行时诊断。

### 重载后重新绑定数组

含 Tensor 数组的 HOST 签名使用 `distributed_meta.json` 的 schema 18。`array_extent`
记录引用个数，元素的形状、Dtype、布局和方向单独记录。动态维度记为 `-1`。
入口摘要覆盖签名和生成的 HOST 源码，包括有序 Worker 列表。两者不匹配时加载失败。

使用 `DistributedCompiledProgram.from_dir(...)` 重载后，在
[已准备的 Worker 上重新绑定数组](06-persistent-l3.md#绑定-host-tensor-数组)。
数组的存储由调用方持有。单次 `replay()` 无法重建这些绑定，因此这类签名不生成
`debug/run.py`。
