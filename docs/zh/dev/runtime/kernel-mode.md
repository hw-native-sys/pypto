# Torch eager kernel 执行

直接调用 `@pl.jit` 函数时，必须先完成 `pypto.torch.init()`，随后在当前 Torch NPU
stream 上执行 eager kernel。显式 `op.compile()` 保留 program 语义。两条路径共用
specialization、编译、产物存储及下述参数契约。

## 公共签名与 L2 ABI

`ParamInfo` 是 program 执行、Torch 实参校验、注册元数据和 assembly 共用的不可变
参数快照。shape 固化为 tuple，JSON 保留数组。共享 helper 校验名称唯一性和外部返回
别名；索引对应包含 Scalar 的完整参数列表，允许重复。L2 参数池容量单独在单芯片边界
检查，不限制分布式元数据。

不再保留独立 kernel ABI descriptor 或 SDK 字段。编译身份复用 `ArtifactKey` 和
`ToolchainIdentity`，包含请求的 PROGRAM 或 KERNEL 契约。参数 dtype/layout 序列化
保持共享；IR 构造和 pass 负责参数合法性，调用适配器负责 Scalar 范围和借用存储校验。

## 公共编译产物

内部 `CompiledArtifact` 持有单芯片目录、平台、`ArtifactMetadata` 和延迟 callable 加载。
`CompiledProgram` 通过组合保留 live IR、路径兼容、program 返回式分配和 runner。
参数名称、输出分配位置和返回数量从公共 metadata 派生，不在包装层重复保存。
目标属性使用产物的有效平台，包括恢复时显式指定的目标覆盖。
多 orchestration 的子入口共用该产物，父对象保留入口选择；分布式执行保留现有包装层。
公共编译器只写入一次 sidecar，包装结果时不再重写；直接从 live IR 构造的兼容路径
仍会创建 sidecar。

公开 `ir.compile()` 与内部 `_compile_artifact(contract=KERNEL)` 通过 `_compile_to_files()`
共用 passes/codegen；该步骤仅返回 lowered IR 和构建信息，不创建执行包装对象。
`_compile_artifact()` 只接受单芯片单入口，始终返回 `CompiledArtifact`。
公开 `compile()` 负责单程序、多入口和分布式包装，以及无法提取规范 lowered 签名时
的 program 兼容回退。
公开 `compile()` 显式请求 PROGRAM，直接 JIT 调用请求 KERNEL。公共缓存 key、manifest
能力及恢复消费者均携带该契约，防止复用不兼容的产物。不新增公开 `compile_kernel()`。`contract` 选择 PROGRAM/KERNEL
调用规则，`execution_mode` 独立选择目标平台的 SIM/ONBOARD。
kernel 要求单芯片、单入口、显式提供 Out/InOut buffer，
且 Tensor 返回必须别名到外部参数。现有 C++ 返回血缘分析从原始 IR 生成有序别名，
允许重复。该契约检查外部入口签名，不增加独立的内部写入及别名扫描；内部 submit
也必须显式传入 Out 缓冲区。lowering 后核对外部参数 ABI：数量、顺序、
名称、方向、dtype 和 storage。
外部参数名称去除 SSA 版本后缀。
HBG Host Tensor 数据读写被拒绝，设备 submit predicate 保留原语义；program 编译
仍支持原有分配及 Host 控制流程。

metadata 区分逻辑调用签名 `params` 与 assembly 签名 `lowered_params`，均使用
`ParamInfo`。PROGRAM 参数绑定和输出分配使用 lowering 前的原始 `params`，
从产物恢复以及选择多 orchestration 子入口时也保持这一行为；`lowered_params`
为驻留张量和 packed FP4 参数校验提供预期的 NZ shape：将输入的逻辑 shape 转为
blocked 表示，再与编译器生成的五维 shape 比较。运行时 NZ blocking 根据 IR dtype
的位宽计算 C0，因此当前 Torch 版本缺少对应 dtype 映射时也能校验；此时驻留 carrier
的存储位宽必须与 IR dtype 一致。普通编译输入和已经 lowering 的编译
输入使用同一比较方式，无需 shape 阶段标记或修改 sidecar 格式。静态 NZ shape 只要
转换后的 blocked shape 一致，就具有兼容的存储表示，允许逻辑 rank 或前导维度的
拆分方式不同。动态 NZ 仍要求逻辑三维，因为入口代码从第一维读取 batch。
旧的直接包装方式及缺少独立 lowered 签名的 schema 1/2 sidecar，在 metadata 边界
将非五维 NZ shape 转为 blocked 表示；五维 shape 保留原有的 blocked 约定。
schema 3 中仅支持 PROGRAM、没有返回别名分析且 `params` 与 `lowered_params` 完全相同
的旧直接包装 sidecar，也使用相同的归一化处理。
旧产物中的逻辑五维存在歧义，需要重新编译。Torch interop 按逻辑 shape 校验。
NZ lowering 按元素单位验证无 padding 的 blocked 表示，dtype 不变，因此字节数一致。
动态 NZ 支持逻辑 `[B, R, C]` 的 batch 维度；blocked shape 不作为 Torch 的逻辑 shape。

`compiled_meta.json` schema 3 保存两种签名、返回数量、别名、平台/backend 和已验证
执行能力。生产者仅声明本次请求的能力，不自动声明双模式兼容。schema 1/2 旧 program
metadata 仅按 PROGRAM 恢复，不推断 kernel 契约。kernel 必需字段缺失、索引非法或
能力不一致时要求重编译。`from_dir()` 仅读取 metadata，不加载 native。

`ArtifactRuntime` 仍是唯一缓存晋级/加载实现。单芯片恢复先创建 `CompiledArtifact`，
PROGRAM 消费者再加执行包装，内部 KERNEL 消费者直接获取产物。manifest、构建锁、
prebuilt 校验和阶段晋级完全复用。加载串行化并在 assembly 成功后发布状态，不初始化、
注册或执行 Worker。缓存晋级保持源路径身份稳定，运行输出位于不可变缓存外；注册
handle、stream、输入 Tensor 和运行资源不进入公共产物。

program 提交构造无地址的 `TaskArgs`，由 Simpler 解析为 `ChipStorageTaskArgs`。
Torch adapter 通过公开 Worker 接口提交 `TaskArgs`，使用源 Buffer
和 Simpler Tensor 视图描述借用的设备存储。Scalar 的值和类型通过公开 `TaskArgs`
typed scalar 接口传入，由 Simpler 完成 ABI 编码。
`ScalarArgument` 仅保留校验后的值和 dtype，不执行编码。

Runtime 能力检查在显式 Torch kernel 初始化时执行。生命周期层支持 Worker 初始化和
callable 注册及 eager 提交；公开算子注册留待后续迁移。

KERNEL orchestration callable 的 signature 在 tensor direction 后追加 SCALAR 项，
使 Simpler 能校验两个参数池的数量。PROGRAM 与 per-core 依赖 signature 仍保持仅含
tensor 的约定。

## 进程初始化与生命周期

内部 `runtime/kernel` 包按资源归属组织：

- `session.py`：配置、runtime 能力检查和借用上下文会话（`_BorrowedWorkerSession`），
  将公开 `simpler.Worker` 的生命周期操作绑定到 Torch context。
- `context.py`：进程状态、并发注册复用和 pending ticket 清理。
- `owner.py`：生命周期 owner 线程。
- `callable.py`：共享 artifact 身份及绑定上下文的注册记录。
- `pending.py`：原生提交准备及单次调用的资源保留。
- `arguments.py`：会话拥有的 storage 注册及单次 TaskArgs 租用。

session 是生命周期适配层，不是独立执行引擎。Simpler 负责 callable 注册和执行，
进程管理器负责调用准入和缓存。

`pypto.torch.init()` 借用当前 torch_npu 设备上下文。真机 `a2a3` 支持默认的
`tensormap_and_ringbuffer` 和 `host_build_graph`。
A5 上调用 `pypto.torch.init(platform="a5", runtime="host_build_graph")`。
A5 内核执行会拒绝默认 runtime 和模拟器目标。显式 `device` 必须匹配当前设备，
初始化不会切换设备。在录图期间调用 `init()` 会在占用进程模式前抛出 `NotImplementedError`。
预检时，`RuntimeEnv.validate()` 检查启动时固定的环形缓冲区容量，
`CallConfig.validate()` 检查每次提交的诊断和 Calendar 设置。
配置错误、能力缺失和 runtime 身份不匹配也在 preflight 阶段拒绝；内部异常保持原类型。

平台自动选择 AICPU 线程数。可配置 ring 的任务窗口、堆、依赖池和可选的 `workspace_budget_bytes`。
ring 标量广播到四个 scope-depth ring。workspace budget 遵循公开 Worker 的最小 1024 字节要求，
不包含借用的 Tensor 存储。

`pypto.torch.init()` 支持为 eager Kernel 执行配置五项诊断。`enable_chip_swimlane` 指定计时级别，
`enable_dump_args` 指定参数 dump 模式（0/off、1/partial、2/hybrid、3/full），
`enable_pmu` 指定 PMU 事件类型（0 表示关闭）。`enable_dep_gen` 采集任务依赖，
`enable_scope_stats` 采集各 scope 的 ring 统计信息。开启任意一项都必须指定 `output_dir`。
启用诊断后，每次 eager 调用在 `output_dir` 下独占一个 `run_XXXXXX` 子目录，从 `run_000001` 开始编号。
进程退出时 Worker 关闭，保留的采集器将结果写入磁盘。

框架图捕获要求在 `pypto.torch.init()` 时关闭诊断，因为 Simpler 的
`register_model_destroy_notice` 在录图期间不准备诊断资源。

`runtime/` 子模块记录当前 checkout 使用的 Simpler 版本。实际 native binding 的身份由
`check_runtime_pin` 检查，包括身份缺失和显式跳过规则。能力检查要求公开 borrowed init、
caller-stream prepare、Buffer/TaskArgs、PreparedSubmission 和 `flush_diagnostics` 接口；
不查询旧 kernel supported bit 或私有 slot。接口检查和 UT 不构成设备执行正确性验证。

进程管理器持有一个 Worker 和非零 context-generation token，状态包括 UNINITIALIZED、
INITIALIZING、READY、FAILED、CLOSING、CLOSED。同配置初始化幂等，冲突及递归初始化
拒绝，并发初始化共享结果。native 初始化失败保留 Worker 和模式以便清理；关闭后不允许
切换到 program。program 模式在 runner 执行前（包括 DFX dependency-capture 子进程）
及直接初始化 Worker 时占用，导入、编译和 metadata 加载
均不占用模式。一次性分布式执行在将 host Tensor 转换为共享内存或清理已有 dispatch
诊断文件之前占用 program 模式。kernel 初始化后 fork 的子进程必须改用 spawn；未使用的管理器及其继承的锁
在单线程的 at-fork 子进程回调中统一替换一次，早于子进程中的并发首次访问。
父进程未声明模式或使用 PROGRAM 模式时，模式门禁也在 at-fork 子进程回调中重置。
子进程中竞争的 PROGRAM/KERNEL 声明共享同一把锁：一种模式获准，另一种在 native Worker
初始化前抛出异常。继承的 KERNEL 声明不会被重置。

生命周期 owner thread 在调用 L2 Worker 的
`Worker.init(runtime_env=..., borrowed_context_generation=...)`、
`Worker.register(callable)` 和 `Worker.close()` 前绑定借用的 RTS context。
Simpler 管理 runtime binaries、slot 和 native 清理。注册复用 `CompiledArtifact`
的公共加载器，校验 KERNEL 能力及 platform/runtime，保存 opaque `CallableHandle`。
缓存产物复用既有 `ArtifactKey`，私有产物使用对象身份，避免目录覆写后误用旧 handle；
不定义新散列。并发 prepare 共享成功或失败；registry busy 和容量
错误原样传播，不新增 drain、wait 或自动淘汰。

pending ticket 在准备和入队前持有 registration 和每次调用的资源。
`Worker.prepare_submission` 快照参数并返回 `PreparedSubmission`，队列通过原生引用执行提交。
普通调用轮询 `done`，用 `wait(timeout=0)` 有界观察退休状态。`safe_to_release`
是资源清理证明，失败路径也遵循此契约。完成状态未知、观察超时或 source 释放失败时保留
所有者供重试；显式 drain/shutdown 可同步保留的框架 stream 并等待退休。
安全退休的失败释放资源，同时保留并上报原始异常。

关闭诊断时，A2/A3 可将已完成的 eager 调用交给 Torch 观察异步错误。
PyPTO 在导出队列 capsule 之前申请接管已准备的 ticket。Simpler 会检查调用流的
`ACL_STOP_ON_FAILURE` 策略。若策略不支持接管，原 ticket 沿用常规检查和等待流程，
流策略保持不变。即使最后一个 ticket 已退休，drain 和 shutdown 仍会逐一同步已接管
工作的原始流。观察失败时保留流以供重试，并保留首个错误。图捕获仍由模型管理生命周期。

可选 `_torch_npu` 扩展提供生命周期/context、NZ storage 查询、allocator 保护及 Torch 队列桥接。用匹配的
Torch、torch_npu、CANN 头文件及库，通过 `-DPYPTO_BUILD_TORCH_NPU=ON` 构建；
它不链接 Simpler C++ 实现或独立 kernel ABI。默认 core 构建不要求这些可选依赖。
即使启用 `PYTHONOPTIMIZE`，配置阶段仍会执行 C++11 ABI 检查。
关闭逻辑包装已验证的框架 teardown hooks（torch_npu `2.6.0.post2`、`2.10.0.post2`、`2.10.0.post7` 和 `2.10.0.post8`，
允许构建后缀），在框架拆除前关闭 PyPTO。无法安全清理时通过 native anchor 保留资源
直至进程退出，避免 context 销毁后运行析构。
fork 子进程在框架拆除前通过 native anchor 保留继承的状态，不获取继承的锁，也不关闭父进程的 Worker。

## 直接 JIT 调用

```python
import pypto.torch

pypto.torch.init()  # On A5, use the HBG initialization shown above.
# x and out are real NPU tensors; every Out/InOut buffer is supplied.
result = op(x, out)
```

初始化必须先于参数绑定和编译成功完成。省略 `config` 或使用 `CompileOptions` 的默认
平台时，按初始化绑定的目标编译。要在 `CompileOptions` 中显式选择 A5，需要同时指定
`BackendType.Ascend950` 和 `ExecutionMode.ONBOARD`。仅指定执行模式会选择默认的
A2/A3 后端，与 A5 Worker 冲突。直接调用拒绝非默认且不匹配的平台、`RunConfig`
及分布式配置。没有活跃 `PassContext` 时，编译使用 `init` 绑定的 runtime，包括 HBG；
存在活跃 context 时，其 runtime 必须与初始化配置一致。解析后的平台和 runtime
也用于标识缓存产物。`op.compile(..., config=run_config)`
和 `op.warmup(...)` 保留 program 语义，不要求 kernel 初始化；同一进程内 program
与 kernel 执行仍互斥。

在 A5 HBG 上，在 CHIP 编排内调用 `pl.system.set_outer_calendar_hash(key)`。
每次绑定时可以复用普通标量输入，选择兼容的调度计划。即时调用适配器通过 `CallConfig`
传递 Calendar 训练模式。详见[顶层 Calendar 桶号](../../user/execution/01-run.md)。

首次 eager 调用完成 specialization、逻辑签名校验、公共 passes/codegen、产物加载及
assembly、callable 注册。后续调用复用兼容产物和 handle，runtime Scalar 改变不重编译。
返回值为调用方 Tensor 的别名，允许重复别名，不分配业务输出。
capture/replay 要求每个 specialization 已执行 eager 预热并完成注册；冷缓存 miss 会被拒绝。

kernel 调用通过 `runtime.kernel.arguments.BorrowedArguments`，从校验后的 NPU
CallFrame 构造 TaskArgs，并管理本次调用的 storage 租用，不进入 program 的
`runtime.tensor_arg.make_tensor_arg`。pending ticket 持有 BorrowedArguments
直到退休，再调用其 `release()` 方法。
A2/A3 通过 `Worker.register_device_storage` 注册存储基址、完整容量及绑定借用上下文
代次的原生所有者。Worker 独立持有存储引用，注册失败时直接报错，不回退到仅传地址。
A5 仍在 Worker 的设备位置使用 `Buffer.wrap`。
Tensor view 保留字节 offset 和 stride；原生 NZ 使用经过校验的物理 blocked
维度。同一 storage 的 view 和重叠 pending 调用共享会话 source。每个 source 持有原生
`c10::Storage` 引用，不能仅凭地址范围相同就复用不同所有者的 source。入队前适配器
按调用帧核对 storage 身份、基址、容量和 view 指针。调用方不得在使用期间调整存储大小
或重新绑定参数。队列回调不持有租用。
每次调用持有租用
直到 run 退休；最后一个租用通过 `Worker.release_buffer()` 关闭 source 并清除缓存导入。
释放失败时保留租用供后续重试。Tensor 使用 INPUT/OUTPUT_EXISTING/
INOUT 和显式 NONE transfer，Scalar 通过带类型的 ctypes 值传给公开
`TaskArgs.add_scalar`，不隐式执行 H2D。

对于固定的 A5 `host_build_graph` 调用，Torch 内部适配器可用
`pypto.torch.launch.bind_eager(artifact, frame, config)` 绑定校验过的调用帧、
输入租约、类型化标量和 TaskArgs。绑定时按产物的 `comm_context_bindings` 逐项核对
生成的通信标量，确认其指向对应张量所在 SHMEM 窗口的预留上下文槽。两次调用之间
只允许更新张量内容。每次 `submit()` 都会检查原设备、流、视图、实际 Torch 数据类型
（含 FP4 的存储类型）和 SHMEM 所有者，申请新的原生提交并返回原始输出别名。
上次提交仍在途时拒绝复用。图捕获和诊断场景继续使用常规提交路径。

丢弃绑定前调用 `close()`。它会停止接收新提交，若该绑定仍有在途任务，则排空 Worker。
若注册或排空操作与录图冲突，请在录图结束后重试绑定或关闭。关闭失败后绑定仍拒绝新提交，
须重试关闭并确认释放成功后才能复用存储。任务退役且租约释放成功后，显式关闭和 Worker
退出都会清除绑定持有的张量和窗口引用，即使适配器仍保留该句柄。
跨卡调用方须在进入集合通信内核前确认各卡输入均有效，绑定接口只负责本地提交。

Python pending ticket 在准备和 `RunOpApiV2` 入队前持有 BorrowedArguments、Torch stream、
配置、Worker 和 callable。调用线程通过 `stream(false)` 获取原生 stream，不排空 host 队列，
随后调用 `Worker.prepare_submission(..., caller_stream=..., keepalive=...)`。
准备阶段快照参数和配置、保留所有者，不启动设备计算或等待执行通道容量。

原生 adapter 在持有 GIL 时读取 `PreparedSubmission.native_handle` 并保留
`NativeSubmissionRef`。队列回调直接调用 C++ `submit()`；提交、错误记录和原生引用析构均
不进入 Python。入队期间释放调用线程的 GIL，不使用 `g_used_aclop`。
原生失败向 Torch 返回非零状态，使后续排队的消费者被丢弃，并在同步时报告错误。
显式 drain/close 取消这些未执行的提交；prepared ticket 保留原始执行错误。
adapter 与 Simpler 必须一同构建：头文件从已安装包的
`simpler_setup.environment.PROJECT_ROOT / "src/common/worker"` 获取，也支持 wheel assets。
capsule 是同构建接口，不提供独立版本化 ABI。

外层 JIT 返回、原生提交和设备完成是不同阶段。普通 eager ticket 仍需有界 `wait` 观察及
`safe_to_release` 证明才能释放外部所有者。capture 外回收已销毁 graph 时可能同步历史工作，
但新调用仍在入队后返回，不等待自身回调。入队抛异常时尝试取消，
但取消本身不代表清理完成；已消费或清理未完成的 ticket 继续跟踪。显式 shutdown 等待剩余工作。
关闭诊断且张量均为 DEVICE/NONE 时，Simpler 可以轮询可用容量。若仍无法按序入队，
它会拒绝本次 eager 提交，adapter 将失败报告给 Torch。回调不能重试已消费的令牌。
在 ticket 确认可安全释放前，必须保留外部所有者。

UT 使用真实初始化状态转换、JIT passes/codegen、公共产物发布/恢复及二进制校验，
仅模拟外部编译器输出和 native/framework 边界。UT 不证明可选 adapter 真实编译、
实际 taskQueue/GIL/锁行为、allocator 安全或 NPU 数值正确性。下述依赖设备的 ST
覆盖数值执行和队列排空回归；跳过的用例不能证明设备执行正确。

## 原生 Torch graph capture

初始化时须关闭诊断。每个 specialization 都必须先执行 eager 调用并同步，再进入 capture。`compile()` 和
`warmup()` 使用 PROGRAM contract，不能代替 Kernel 注册。capture 只查找已有 KERNEL
specialization 和 callable，不编译、不加载新 binary、不初始化 Worker。
如果之前的 eager 调用仍在排队或执行，Worker 会在入队前拒绝本次录图调用。
结束录图并同步 NPU 后，可以重新录制。

如果 `CacheConfig.extra_source_paths` 中的路径缺失，eager 预热可能通过私有构建成功，
但 capture 无法按指纹找到该产物。恢复缺失的输入，或在使用进程默认配置时调用
`pypto.configure_cache(pypto.CacheConfig(enabled=False))`，然后重新执行 eager 预热和同步。

```python
import torch
import torch_npu
import pypto.torch

pypto.torch.init()
op(x, out)  # Existing @pl.jit kernel, with caller-owned NPU input/output tensors.
torch_npu.npu.synchronize()
# Restore any InOut state changed by eager warmup before recording.
graph = torch_npu.npu.NPUGraph()
with torch_npu.npu.graph(graph):
    op(x, out)
graph.replay()
torch_npu.npu.synchronize()
graph.reset()
op(x, out)  # Automatically reclaim the destroyed graph before enqueueing this call.
torch_npu.npu.synchronize()
```

PyPTO 在每次调用时，通过不排空队列的 stream 查询获取当前 ACL model。session 按 model
分组，使用 Simpler 同构建版本的 `_register_model_destroy_notice(anchor)` 共享 model 销毁通知。
每次调用仍独立持有 preparation、参数快照和资源。收到旧 model 的销毁通知后，其地址可被
新 model 复用。PyPTO 不持有 Python graph 对象，也不修改或包装任何 `NPUGraph` 方法；
capture begin/end、replay 和 reset 全由原生 torch_npu graph 上下文管理。
同一个 graph 的所有 PyPTO 节点须在同一条 stream 上录制。如果第二条 stream 加入同一个
graph 并调用 PyPTO，运行时会在提交前拒绝该调用，Worker 仍可继续使用。录制后可在其他 stream 上 replay。

capture 与 eager 使用相同的无 GIL native submit 回调，入队后返回输出别名，不等待回调。
原生框架的 capture-end 边界负责在 RTS 结束录制前排空 host queue。replay 不进入 Python
JIT。地址、scalar 值和 Host 决定的结构固定；按流顺序修改固定地址上的设备数据会影响
后续 replay。并发 replay 未获验证。

结束 capture 或同步一次 replay 均不代表 graph 不会再使用资源。captured ticket 持有
Tensor/storage、stream 和 callable，直到收到 native model 销毁通知并完成受检清理。
后续普通 `op()` 在自身回调入队前自动回收已销毁 graph 的资源。由于 replay 可使用不同于
录制的 stream，这一步可能同步整个设备上的历史工作。尚存活的 graph 保持资源并可继续回放。

调用所在的 stream 正在录图时会推迟回收，包括新 model 复用已销毁 model 地址的情形。
eager 提交也会检查 PyPTO 仍持有的录制 stream，因此排队等待加入录图的 stream 不会触发 eager 清理。
若另一条 stream 上的录图没有 PyPTO 持有的资源，回收仍可能触发整卡同步，导致 Worker 进入失败状态。
请在此类录图结束后再发起会回收旧图的普通调用。capture 内可以轮询已完成的 eager 预热并将其移出 native
执行队列，但 finalization 推迟到录制结束后。最终仍以 Simpler 的 `safe_to_release` 为
释放 owner 的条件。
清理失败时保留 owner 并拒绝新提交。若之后没有 op 调用，则在 shutdown 时尝试清理。
不提供公开 `drain()` API，没有后台回收线程，用户无需额外调用清理接口。

已有 shutdown hook 不会 reset 或禁止用户 graph。Worker close 时若 graph 仍存活，会保留其资源，
处理完其他待清理的 ticket 后报告错误，期间可能等待 eager 调用完成。进程退出前应 reset 或销毁 graph。销毁失败、部分录制、同步失败、
native release 失败均保留 owner，以便重试清理。

`tests/st/runtime/kernel/test_torch_capture.py` 在 A2/A3 和 A5 上覆盖 HBG，
在 A2/A3 上还覆盖 TMR。两种 task queue 模式（0 和 1）均测试冷调用拒绝、
三个存活 graph 中交错的多个 Torch/PyPTO 节点、其他 stream 上修改输入后的 replay、固定
scalar 快照、独立 model 释放、其余 graph 继续 replay，以及随后复用 eager 路径。
单测还覆盖排队回调、model 地址复用、retention 失败、清理重试和 graph 方法保持原样。
CPU 测试不能代表硬件验证。

## 调用元数据与所有权

[`CallSignature`](../../../../python/pypto/torch/interop.py) 持有共享的不可变
`ir.param_info.ParamInfo` 签名。`describe_call(args)` 复用 `bind_complete_args`，
所有 Out/InOut 参数必须在查询框架上下文前完整传入。返回别名（return alias）使用
完整参数列表中的 Tensor 索引，不能指向 Scalar 或不存在的参数。

每次调用创建新的不可变 `CallFrame`：

| 字段 | 含义 |
| ---- | ---- |
| `tensors` | 按签名顺序保存 Tensor，包含原始 `param_index`、方向、dtype、shape、stride、format、逻辑地址和 storage 边界。 |
| `scalars` | 按签名顺序保存本次类型化基本值及原始 `param_index`；可变 ctypes 输入被复制。 |
| `device_index` | 本次 NPU 当前设备，与全部 Tensor 核对。 |
| `stream` | 本次 torch_npu 当前 stream 对象，由 frame 保持引用。 |
| `return_tensors` | 经校验的返回别名选择的原始调用方对象。 |

Tensor/Scalar 的排列不定义 native ABI 布局。native 参数编码同时消费这些值
和经过校验的产物 metadata。地址、Scalar 实际值和 stream 属于每次调用状态，
不进入编译 key 或持久 metadata。

frame 持有每个 Tensor 及其 storage 对象。`alias_result()` 返回 `None`、单个已有
Tensor 或已有 Tensor 元组，不分配业务输出。仅有 Python 引用不能保护 frame 释放后
的设备异步使用；native 队列所有权和 allocator stream 记录属于独立的 launch 层工作。
frame 使用期间，调用方不能 resize 或使借用的 storage 失效。

## 校验规则

- 接受同一设备上的真实 NPU torch Tensor。拒绝 CPU、Meta/Fake Tensor 和 Worker
  自有对象，不自动选择 program mode。
- BOOL Tensor 在编译或源注册前被拒绝：固定版本运行时缺少借用 BOOL Tensor 的类型映射。
  BOOL Scalar 仍受支持。
- 对照 `ParamInfo` 校验 dtype 和 rank。静态 carrier 维度必须匹配；`-1` 维度使用
  本次大小。打包 FP4 直接使用 `ParamInfo` 已提供的 carrier shape，不再次展开。
- 要求 base NCHW (0)、ND (2) 或 NCDHW (30) 格式的连续 strided view，保留非零 storage offset
  和逻辑地址。其他格式、转置 view、未解析的 conjugate/negative view 及无效 storage
  边界明确报错，不进行复制或格式转换。
- 显式 `layout="NZ"` 时，适配器可借用原生 format 29 的只读输入。
  A2/A3 支持 FP16、BF16 和 INT8，A5 仅支持 BF16。
  物理维度必须对应完整、无 padding、零 storage offset 的 NZ 矩阵。
  声明 NZ 的参数拒绝 base-format storage，适配器不转换布局。
  物理描述符查询按需加载可选 native adapter；UT 仅替换该查询边界。
  签名校验直接比较逻辑 Torch shape 与逻辑 `ParamInfo`；物理查询独立校验
  blocked 维度和字节容量。
- `CallSignature` 接受空 view：它们不访问任何元素，因此非负 storage offset 可以
  超过 storage 容量；仅对非空 view 校验访问范围上界。eager launch 的运行时描述符
  契约更严格，要求 rank 为 1..5，extent/stride 为正 u32 值。
  即使 frame 校验成功，零尺寸 Tensor 仍会在编译或注册前被拒绝；空 view 的互操作
  测试仅覆盖 frame 校验。
- 允许字节区间完全一致的别名（可具有不同 dtype/shape）、同一 storage 上互不相交的 view，以及重叠的
  只读 view。涉及 Out/InOut 的部分重叠需要更丰富的别名契约，当前明确拒绝。
- 使用 program Scalar 类型映射复制 Python 或类型匹配的 ctypes Scalar。
  整数必须位于声明类型范围内，不将浮点数静默截断成整数，拒绝有限浮点值溢出。这不改变 JIT 的运行时
  Scalar 或常量分类。
- autograd 开启时拒绝需要梯度的 Tensor；`torch.no_grad()` 推理可以借用模型参数，
  但不提供 backward 实现。

参数校验后，适配器在**每次调用**查询当前 device/stream，要求当前设备与 Tensor
设备一致，并核对 stream 设备。不切换设备、不缓存首个 stream、不读取 `npu_stream`，
也不同步或入队。这些上下文查询可能初始化 torch_npu 自身的框架上下文，但不创建或
初始化 Simpler/PyPTO Worker。

## 内部 schema 与 Fake/Meta 辅助

`pypto.torch.registration.RegistrationSignature` 持有相同的不可变 `ParamInfo` carrier shape
及返回参数索引。`schema(name)` 将 Out/InOut Tensor 标记为可写，并把每个 Tensor
返回值关联到对应输入的别名集合（alias set）。全部参数均须传入，不推导输出分配。
Scalar 输入映射为 dispatcher 的 `SymInt`、`float` 或 `bool`。`SymInt` 接受普通整数，
并在 dispatch 中保留符号整数，包括没有具体值提示的符号。Scalar 校验保留 dtype
范围检查，不将符号转换为 Python 整数。拒绝直接返回只读输入、Scalar 输出、
纯 Scalar 算子、非法名称与返回别名，以及 UINT64 Scalar：dispatcher 的有符号整数
类型无法表达完整 UINT64 范围。返回别名必须指向 Out/InOut Tensor，因为 dispatcher
schema 检查器不允许直接返回只读输入对象。

`fake(*args)` 接受 FakeTensor 或 Meta Tensor，校验 dtype、rank、静态 shape、
连续性、设备一致性及仅推理约束，然后返回声明的原始输入对象。动态维度及符号整数
Scalar 保持符号形式。直接返回输入保留 stride、storage offset 与别名身份，包括
空切片。该辅助不读取 storage 或地址，不查询 NPU format/device/stream，不分配
业务输出，也不调用 Worker。抽象 Tensor 无法证明真实物理布局与 storage 重叠情况，
因此这些校验仍由真实调用适配器执行。

`define(library, name)` 仅在调用方持有的 `torch.library.Library` 中定义 schema
并注册 fake kernel；调用方负责保留 library 对象及其注册生命周期。重复定义，包括
同名不同签名，均抛出 PyTorch 的重复定义错误，不替换已有定义。导入或重新加载模块
不注册算子。`pypto.torch` 不新增公开注册 API，本阶段也不安装真实设备 kernel。
如果当前 PyTorch 缺少 `torch.library.register_fake`，则回退到
`torch.library.impl_abstract`（PyTorch 2.2–2.3 提供），并保留调用方 Library 的
生命周期管理。两种 API 均不可用时，在安装 schema 前明确报错。该可选辅助要求
至少存在其中一种 API；此回退不新增 PyTorch 2.0–2.1 支持，也不调整整个包的最低依赖版本。

测试使用临时 namespace 和 CPU 实现夹具。在 PyTorch 2.6 上，无 dispatcher 返回值
的纯修改 schema 通过全部
[`torch.library.opcheck`](https://docs.pytorch.org/docs/2.6/library.html#torch.library.opcheck)
检查以及 `torch.compile(backend="aot_eager", fullgraph=True, dynamic=True)`；
测试 wrapper 在调用算子后返回调用方传入的输出 Tensor。通过注册后的 `torch.ops`
验证有具体值提示（backed）和无具体值提示（unbacked）的整数符号原样到达 fake kernel，
且不添加等值 guard；另以 shape 派生的 Scalar 验证不同输入尺寸复用同一编译图。
API 选择测试在 PyTorch 2.6 上模拟旧注册入口，验证 Fake/Meta dispatch、重复定义拒绝
及 Library 清理；不据此宣称旧版 PyTorch 已通过端到端编译器兼容性验证。
带返回别名的 schema 分别
验证 schema 正确性与 Fake/Meta 行为，不把这些检查视为该类算子已支持函数化
（functionalization）或编译执行。正式 kernel 注册、设备执行、autograd 与最终编译器
接线仍属于后续工作。

## 可选依赖与范围

`import pypto.torch` 导出 `init`，初始化后的直接 JIT 调用通过 eager 路径提交 kernel。导入该包、`interop` 或 `registration` 模块不请求 torch_npu、
Simpler 或 native launch 扩展；`torch` 仍是 PyPTO 的常规依赖。真正描述 NPU 调用时
才按需加载 `torch_npu`，缺失时给出针对性的错误信息。

公共编译、metadata/缓存加载、调用 frame 所有权、进程初始化和 eager 提交均已实现。
直接 JIT 调用使用 Torch 队列桥接，显式 `compile()` 保留 program 执行语义。
单元测试通过模拟执行边界验证队列顺序和资源生命周期。native adapter 构建、真实设备
数值正确性、allocator 安全以及目标框架版本上的 capture/replay 仍需设备验证。

## 验证

共享 UT fixture `run_without_optional_runtime` 启动独立 Python 进程，通过导入查找器
（import finder）阻止 `torch_npu`、`simpler`、`simpler_setup`、`_task_interface` 和
`pypto._torch_npu`。
同时捕获 import 语句与 `importlib.import_module()` 动态导入，即使调用方捕获了
`ImportError`，该次尝试仍使检查失败。显式检查在 `PYTHONOPTIMIZE=1` 和 `2` 下仍然生效，
负对照覆盖这两种优化级别及普通执行。子进程关闭 PyTorch backend 自动加载，以隔离
PyPTO 自身行为与已安装的框架插件。查找器的负向测试确保 CPU runner 即使原本就未安装
这些依赖，也不会把导入尝试误报为通过。

这些检查覆盖包导入/重载、program 配置和注册后的 Fake/Meta dispatch，直接进入现有
全量 UT CI，无需可选 runtime 依赖或新增设备 job。它们不验证 native adapter 构建或
设备执行；这些验证仍属于集成分支。

`tests/ut/torch/test_interop.py` 使用真实 CPU storage 和模拟的 NPU device 标签，
只替换框架 format/context 查询。覆盖 view offset、alias、独立 Scalar/stream 快照、
所有权、非法输入和禁止导入可选 runtime 依赖的隔离进程。

`tests/st/runtime/kernel/test_torch_interop.py` 核对真实 NPU Tensor、非默认 stream、
offset view 和非连续输入拒绝行为。没有真实 NPU 或所选平台为模拟器时跳过。
这些测试包含 metadata 验证，以及使用 native adapter 的子进程队列回归测试：
验证持有 GIL 的 `stream.query()` 和 `empty_cache()` 能完成队列排空。
队列回归使用测试专用原生 capsule，将回调阻塞到原生线程释放 gate；另外通过有界等待
持续持有 GIL，验证回调仍能前进。这些测试隔离队列/GIL 行为，不启动 PyPTO 设备 kernel。

`tests/ut/torch/test_registration.py` 覆盖 schema mutation/alias 契约、Fake/Meta
与符号输入、隔离导入、重复定义，以及不依赖真实 kernel executor 的测试内
dispatcher/compiler 集成。

`tests/st/runtime/kernel/test_torch_eager.py` 新增 eager 数值执行 ST，覆盖单次调用、
八次具有数据依赖的连续调用，以及 Torch NPU/PyPTO 交错调用。三种场景均覆盖默认和
非默认 stream，在 A2/A3 和 A5 上测试 HBG，在 A2/A3 上还测试 TMR。
task queue 模式 0 和 1 在独立解释器中执行，以隔离进程执行模式。
CI 使用单独的 pytest 步骤，确保父进程尚未初始化设备。
所有结果在最后一次 stream 同步后与 CPU 参考值比较，连续调用和交错调用之间不插入
同步。输出缓冲区预填 NaN，并改变运行时 scalar，以检测漏写和过期参数。

```bash
python -m pytest tests/st/runtime/kernel/test_torch_eager.py --platform=a2a3 --device=0 -v
python -m pytest tests/st/runtime/kernel/test_torch_eager.py --platform=a5 --device=0 -v
```

A2/A3 的 24 个或 A5 的 12 个执行用例需要真实 NPU、`torch_npu` 和可选的 `pypto._torch_npu` adapter。缺少
这些依赖或指定 `--codegen-only` 时跳过。另有两个 codegen 冒烟用例，分别为两种
runtime 完整编译测试 kernel，但不验证设备执行。执行用例被跳过时，CI 通过不能
证明 eager 数值执行正确。

## SHMEM 图与 Qwen3 TP 工作负载

`pypto.torch.init()` 后，通过通常的 `@pl.jit` 接口调用进程内 SHMEM 内核。
每个 `pld.DistributedTensor` 参数使用 `ShmemWindow.as_torch_tensor()` 返回的连续视图。
例如 `tput_chip(x, src, dst)` 只传声明中的参数。编译器记录每个生成的 `CommContext`
对应的张量。运行时校验视图所属窗口，填充上下文槽，并保留窗口直到异步任务或图回放退役。
已有 Gloo WORLD 时可直接使用。对于使用 HCCL WORLD 的 vLLM Ascend worker，可给 `acquire_gloo_shmem_window`
传入 `gloo_group=get_tp_group().cpu_group`。该组必须使用 Gloo，且成员和 rank
顺序与 WORLD 一致。NPUSHMEM 使用该组的 Store 引导进程内的共享堆，vLLM 的 HCCL
WORLD 保持原样。各 rank 必须以相同顺序建窗。worker 在同一进程持有窗口并将视图传给
PyPTO 内核。

可用 `examples/distributed/gloo_shmem_collectives.py --prepare-only` 在 CPU 上准备 JIT
缓存。双 rank 设备运行使用同一套 PTOAS、CANN 和 SHMEM 环境及同一产物目录。图和模型基准也支持预构建产物，参数同样
使用张量视图。早于通信上下文绑定元数据的产物需要重新编译。

同步设备任务、销毁引用窗口的图并排空提交票据后，可移除窗口及其视图的引用。底层分配由
Torch 对称内存后端管理。

`tests/st/runtime/kernel/test_gloo_shmem_capture.py` 录制包含本地内核与 SHMEM
通信的真实 Torch 图，覆盖 2／4／8 rank 的 TSTORE、TPUT、allreduce、变化输入回放、
设备屏障和图资源回收。在设备分配外执行
`tests/st/runtime/kernel/capture_kernels.py --artifacts <directory>`；
HBG 使用 `--runtime host_build_graph` 和独立目录。分配设备后，通过 torchrun
执行，设置 `PYPTO_SHMEM_EAGER_ARTIFACTS=<directory>`，分别测试
`TASK_QUEUE_ENABLE=0` 和 `1`。

`examples/models/qwen3_tp` 使用已有 KERNEL worker 实现固定形状的 Qwen3-14B
预填充（prefill）和解码（decode），没有 PROGRAM worker 或 PROGRAM 上下文借用。
Gloo 引导 SHMEM 窗口建立；每次归约依次发布数据、执行可复用设备屏障、求和远端数据、
执行第二次屏障后再复用。eager 与 capture 使用同一序列。权重采用 BF16 存储、
FP32 中间计算和显式舍入边界，不宣称与 Hugging Face eager BF16 逐位一致。

申请设备前准备编译产物及各 rank 权重：

```bash
WORLD_SIZE=2 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m examples.models.qwen3_tp.prepare   --artifacts build/qwen-kernel/artifacts --weights build/qwen-kernel/weights   --model /path/to/Qwen3-14B
```

在已分配设备上，从仓库根目录以模块方式启动基准测试。

```bash
torchrun --standalone --nproc-per-node=2 --module tests.benchmarks.qwen3_kernel \
  --mode eager --artifacts build/qwen-kernel/artifacts --weights build/qwen-kernel/weights \
  --prompt-ids prompt.json --output result.json
```

使用 `--mode capture` 测量图回放。默认预热一次后测量五次请求，
每次贪心生成八个 token。输入文件为非空 token ID JSON 数组，最多 32 个 token；
batch 为 1，总缓存长度最多 128。

runner 将 attention 的准备、scores、softmax、context 和 cast 合为每层一次提交，
保留原来的五个设备任务及调用方中间缓冲区。每 rank 每次前向调用数由 763 降为 603。
使用 `--unfused-attention` 运行分开提交的对照，或在 eager 模式使用 `--paired-attention`
在同一进程交替测量两种配置。配对测试分别预热，并在计时外检查所有 logits 逐位一致。

TP2 HBG eager 还将 attention 与其归约合并提交，FFN 与其归约也合并提交。Decode
先单独提交 KV 写入，后续 attention 再读取只读缓存切片。使用
`--paired-layer-grouping --warmups 3` 在同一进程对比半层分组和仅合并 attention 的路径。
`--profile-host` 使用 cProfile 记录每种配置的一次测量请求，诊断耗时包含 profiler 开销。

capture 按 `(position, token_count)` 缓存图，固定张量地址和标量绑定；后续请求
更新输入内容后重放。该有限范围示例不是通用动态位置推理服务。关闭 worker 前重置所有图。

两种模式均设置 `ring_task_window=16`、`ring_heap=1048576` 字节及
`ring_dep_pool=64`。capture 的各入口最多提交五个任务，模型使用调用方提供的中间张量。
准备阶段默认选择 HBG，在有序调用之间共享堆暂存空间。可通过
`--runtime tensormap_and_ringbuffer` 选择 TMR 进行 eager 执行；但缓存完整模型的全部图时，
即使缩小 ring，TMR 保留的逐调用 runtime pool 仍可能耗尽设备内存。
新图录制后，各 rank 先通过 Gloo 集合，再进行首次回放，避免较早完成的 rank 在设备屏障
中等待仍在录制的对端而超时。缓存图的后续回放没有这一 Host 集合。回放只同步设备完成，
不逐项回收仍存活图的 ticket；这些 ticket 在最终重置图后统一回收。

使用同模型、TP 数、输入和输出长度，与 `tests/benchmarks/qwen3_native_vllm.py`
比较。后者使用已安装 vLLM 的默认图配置；`--enforce-eager` 选择 eager 基线。
使用原生 `VLLM_BATCH_INVARIANT` 设置时，输出也会记录该设置。
结果应记录所选配置及依赖版本。
主要比较包含生成与采样的预热后请求墙钟耗时；阶段计时的引擎边界不同，应分别标注。
初始化和图录制不计入预热后的测量。vLLM 初始化中的内部编译仍在分配设备的任务内执行；
PyPTO 产物则提前准备。独立 runner 在贪心采样前将 logits 拷贝至 CPU；vLLM
使用自己的调度、采样与 KV 缓存实现。保留原始样本及 token，并在 CPU 上运行
`tests/st/distributed/test_qwen3_tp_reference.py` 验证 logits 后，再将计时视为有效模型结果。

### 通过 vLLM Ascend 生成

Qwen3 示例为 vLLM Ascend V1 提供
`examples.models.qwen3_tp.vllm_ascend_worker.Qwen3PyPTOAscendWorker`。
vLLM 通过 `LLM.generate()` 调度请求并返回结果。每个 worker 加载对应的 BF16
权重分片，持有 PyPTO KV cache，并用 PyPTO 执行模型前向和 TP 集合通信。
worker 在释放 SHMEM 映射前先回收设备任务。示例支持单活跃序列的贪心文本生成，
提示词最多 32 个 token，上下文最多 128 个 token。

在两张 Ascend 卡上使用 vLLM 0.20.2 和 vLLM Ascend 0.20.2rc1。按上一节先在
CPU 上准备 Qwen3 HBG 产物和 TP2 权重分片，再通过
`additional_config["pypto_qwen3_tp"]` 将两个准备目录传给 worker。

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model=checkpoint_dir,
    worker_cls="examples.models.qwen3_tp.vllm_ascend_worker.Qwen3PyPTOAscendWorker",
    additional_config={"pypto_qwen3_tp": {"artifacts": artifacts_dir, "weights": weights_dir}},
    distributed_executor_backend="mp",
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=128,
    max_num_seqs=1,
    enforce_eager=False,
    compilation_config={"mode": 0, "cudagraph_mode": "FULL"},
    enable_prefix_caching=False,
    enable_chunked_prefill=False,
    async_scheduling=False,
    block_size=128,
)
output = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=8))
```

指定 `--reference` 时，`tests/st/runtime/kernel/vllm_ascend_shmem_probe.py`
验证同一对 worker 依次处理两个请求，并将两个 rank 的每次 prefill 和 decode
输出与独立 PyPTO 参考逐步比较。

设置 `enforce_eager=True` 可使用 Eager 执行。上述配置由 vLLM Ascend 的
`ACLGraphWrapper` 捕获 PyPTO 设备前向，包括 TP 通信；输入更新和 CPU 采样留在
图外。权重、KV、输入及 SHMEM 窗口在请求之间保持地址不变。由于 kernel 的位置和
有效 token 数在录图时固定，worker 按 `(position, token_count)` 缓存图；相同位置
和长度的新输入可复用图。worker 退出时先销毁图，再回收保留的运行时提交。
Capture 仅支持编译模式 `NONE`（0）与图模式 `FULL`；PyPTO 产物已经预编译。

进行端到端对照时，先在 CPU 上准备由多组 prompt token ID 列表组成的 JSON，
再使用相同模型、产物、权重和 `--prompts` 文件运行两次
`vllm_ascend_shmem_probe.py`：分别指定 `--mode eager --output eager.json` 和
`--mode capture --output capture.json`，保持 `--max-tokens` 一致，比较两份 JSON
的完整 `requests` token ID 列表。输入应包含同长度不同内容的 prompt 和重复请求，
以覆盖图复用。探针检查每个 rank 的录图数量和回放次数；`--reference` 仍可用于
可选的逐步 logits 定位。

进程退出还必须给 worker 模型清理返回后的框架最终回收留出时间。原版 vLLM 0.20.2
对 EngineCore 只等待 5 秒，内部 executor 却允许 worker 等待 4+4 秒，可能打断
清理并使 Host RPC 共享内存依赖 Python resource tracker 兜底。本地 vLLM 进程管理
修复（原版 0.20.2 不包含）
采用 30 秒 worker 正常退出期限、5 秒 SIGTERM 退出期限和 60 秒默认外层期限。
这些是等待上限，不是固定延时；worker 已退出时立即返回。显式外层超时保留原有
语义，需要覆盖预期的完整退出预算。该修复属于 vLLM，PyPTO worker 不修改全局
进程管理行为。

异常退出还需要明确 IPC 所有权和信号处理顺序：Host RPC 队列关闭时，由创建者
删除共享内存名称；已有 reader 映射在退出期间仍有效。即使模型清理报告已退休
提交的错误，worker 也继续销毁分布式组。EngineCore 在最终清理期间忽略重复的
SIGTERM/SIGINT，避免客户端收到 `ENGINE_CORE_DEAD` 后发出的信号打断 worker
等待。父进程仍保留超时及 SIGKILL 兜底。这些属于本地 vLLM 修复，原版
vLLM 0.20.2 不包含。

### DeepSeek 整网验证

`examples/models/deepseek_v4_flash/vllm_ascend_worker.py` 提供实验性的八 rank
worker，用于 43 层 DeepSeek-V4-Flash W8A8 模型。它自行持有压缩 KV 缓冲区，
支持单序列 greedy，要求 prompt 恰好为 128 token，每步 decode 为一个 token。
先在 CPU 上准备权重、输入、包含 LM head 的 prefill 产物及 decode 产物，再运行
`tests/st/runtime/kernel/vllm_native_deepseek_probe.py --backend pypto`。
该 worker 复用 vLLM Ascend 0.20.2rc1 原有的建组逻辑，指定 Gloo 作为 WORLD
和模型并行组的后端，直接使用 Gloo WORLD
引导 SHMEM、同步各 worker 并广播采样得到的 token。设备内核通过 SHMEM 传输模型张量。
验证 worker 会拒绝创建 HCCL 进程组，也会拒绝上卡过程中的编译。
Runner 在初始化设备资源前检查 prefill 和 decode 两个产物的运行时是否都与请求一致。
退出时先同步 NPU，再销毁图并关闭运行时。同步报错会重试一次，清理成功后仍向调用方
报告原始错误。若重试或销毁图失败，worker 停止接受新任务，并将图和缓冲区保留到进程退出。
验证脚本的 `--inject-shutdown-sync-error` 参数可在生成结束后逐 rank 验证同步错误恢复。

该后端的启动入口在导入 vLLM 前关闭 `VLLM_ASCEND_APPLY_DSV4_PATCH`：
Ascend 原生 DeepSeek 混合缓存管理器要求多个 vLLM 缓存组，而此 worker 自持
缓存，对 vLLM 声明空缓存组。同时关闭原生 FlashComm1，其序列并行录图尺寸
约束不适用于 PyPTO 模型的并行布局。原生基线保留原生配置。实验性 HBG prefill
路径使用显式请求几何信息和专家计数的设备谓词，避免 Host 读取 Device 生成的
控制数据。CPU 准备将 CP 存储特化到固定 128-token 请求，并按请求总路由数限制
紧凑专家区容量。HBG 保留整个前向的中间张量，不能直接使用 TMR 活跃缓冲区峰值
来确定堆预算。仅通过 CPU 编译和 ABI 检查不能证明 HBG 整网正确。目前固定
128 输入、16 输出 token 的用例已通过八 rank 设备验证，覆盖 HBG/TMR 的 PROGRAM、
KERNEL eager 和 KERNEL ACL Graph，完整 greedy token 序列与原生 vLLM Ascend
一致。不同输入和重复输入的请求也通过 eager/Capture 对照；Capture 每个 rank
复用两张图（prefill 和 decode）。该结果限于固定单序列用例，不代表任意 prompt
长度或并发请求均已验证。

Prefill 编译使用 `deepseek_fullnet_compile_probe.py --phase prefill
--execution kernel --fuse-head`，生成 `kernel-<runtime>-prefill-head`。
将两阶段合为一个入口，可避免 ACL Graph 录图时为 LM head 单独保留完整大小的
运行时 arena。

PROGRAM 入口接收 serving 调用方的张量参数。请求计数和位置保存在 CPU 张量中，
供 HOST 编排在提交前读取。两种运行时分别在独立的编译进程中通过 PassContext
选择。KERNEL prefill 要求所有 rank 传入相同的固定请求参数，KERNEL decode
接收当前有效 token 数标量。

独立 persistent PROGRAM 验证中，`deepseek_fullnet_probe.py run` 为该固定用例
设置 HBG 堆为 8 GiB，TMR 各深度堆为 2/2/4/2 GiB。可通过 `--ring-heap-gib`
覆盖，结果文件记录实际预算。这些是该用例的验证配置，并非通用运行时默认值。

验证 A/B/A 请求复用时，先运行原生探针 `--backend native --reuse-prompts --output native.json`，
然后以相同提示词和生成步数运行 PyPTO 探针并指定 `--reuse-prompts --reference native.json`，
逐请求比对原生 token。单独用 `--inject-peer-errors` 运行 PyPTO 图模式，可验证 rank 0
的非有限 logits 和 rank 1 首次录图失败会在回放前通知所有 worker。HBG 的
`--expect-prepare-failure` 同时检查引擎退出和 worker 报告的堆容量不足诊断。

#### CPU 准备依赖与命令

PyPTO 与 PyPTO-Lib 应使用配套的集成版本。准备脚本另外依赖
[pypto-serving](https://github.com/hw-native-sys/pypto-serving) 的
`9e16e45098cc324e9aa48f904906ca5fcc58b810`，其中提供权重加载器、W8A8 转换器
及 `pypto-deepseek-v4-stacked-v3-nz` sidecar 写入器。这是可选的准备依赖，
不是 PyPTO 运行时依赖。以下通过 `PYTHONPATH` 使用源码；也可执行
`python -m pip install -e ../pypto-serving --no-deps` 安装该 checkout。
使用 PyPTO 的同一 Python 环境，并安装支持 CPU 的 Torch 和 `safetensors`。

将下列路径替换为本地 checkpoint 和模型源码。`PROMPT` 是包含恰好 128 个
整数 token ID 的 JSON 数组，由该 checkpoint 的 tokenizer 生成。
转换与打包均在 CPU 执行，需要容纳转换后 checkpoint 和 stacked sidecar 的
磁盘空间。Prepack 默认拒绝覆盖已有文件，覆盖需显式传入 `--force`。
checkpoint 或打包版本变化后应重新生成；`prepare` 检查格式及来源指纹。

```bash
# Run from the PyPTO checkout in its configured Python/compiler environment.
git clone https://github.com/hw-native-sys/pypto-serving.git ../pypto-serving
git -C ../pypto-serving checkout 9e16e45098cc324e9aa48f904906ca5fcc58b810
export SERVING_SOURCE="$(realpath ../pypto-serving)"
export PYTHONPATH="$SERVING_SOURCE:$PWD:$PWD/python:$PWD/runtime/python:$PWD/runtime:${PYTHONPATH:-}"
python -c 'from pypto_serving.model.deepseek.weight_loader import DeepSeekV4WeightStore'

export MODEL_SOURCE="$(realpath ../pypto-lib/models/deepseek_v4_flash_mtp)"
export ORIGINAL_MODEL=/path/to/DeepSeek-V4-Flash
export W8A8_MODEL=/path/to/DeepSeek-V4-Flash-W8A8
export PROMPT=/path/to/prompt-128.json
export PREPARED="$PWD/build/deepseek-prepared"
export ARTIFACTS="$PWD/build/deepseek-artifacts"
export SIDECAR="$PREPARED/stacked-v3-nz.safetensors"

# Skip conversion only if W8A8_MODEL is already converted by this tool.
python "$SERVING_SOURCE/scripts/convert_deepseek_v4_to_w8a8.py" \
  --input-dir "$ORIGINAL_MODEL" --output-dir "$W8A8_MODEL"
python -m pypto_serving.tools.prepack_deepseek_v4 "$W8A8_MODEL" \
  --ranks 8 --output "$SIDECAR"
for phase in prefill decode; do
  python tests/st/runtime/kernel/deepseek_fullnet_probe.py prepare \
    --phase "$phase" --model-source "$MODEL_SOURCE" --model "$W8A8_MODEL" \
    --sidecar "$SIDECAR" --prompt "$PROMPT" --output "$PREPARED" || break
done
```

必须先成功准备 prefill，再准备 decode：前者生成 `global.pt`、
`global-metadata.json`、`prefill.pt` 和 `cache-zero.pt`；后者复用这些文件，
在同一目录写入 `decode.pt`。任何步骤失败后均不应继续。分配设备前，
在 CPU 完成 KERNEL 产物对的编译和 ABI 检查：
prefill 同时生成确定性样例 `nz-upload-check.pt`，供可选的设备检查 `check-nz-upload` 使用。

```bash
source .claude/skills/testing/load-env.sh
export DEEPSEEK_RUNTIME=hbg  # Or tmr; prepare a separate artifact pair for each.
python tests/st/runtime/kernel/deepseek_fullnet_compile_probe.py \
  --model-source "$MODEL_SOURCE" --output "$ARTIFACTS/kernel-$DEEPSEEK_RUNTIME-prefill-head" \
  --phase prefill --runtime "$DEEPSEEK_RUNTIME" --execution kernel --fuse-head --jobs "$PYPTO_BUILD_JOBS"
python tests/st/runtime/kernel/deepseek_fullnet_compile_probe.py \
  --model-source "$MODEL_SOURCE" --output "$ARTIFACTS/kernel-$DEEPSEEK_RUNTIME-decode" \
  --phase decode --runtime "$DEEPSEEK_RUNTIME" --execution kernel --jobs "$PYPTO_BUILD_JOBS"
python tests/st/runtime/kernel/deepseek_fullnet_probe.py check-abi \
  --sidecar "$SIDECAR" --output "$PREPARED" --artifacts "$ARTIFACTS" \
  --runtime "$DEEPSEEK_RUNTIME" --abi-execution kernel
```

ABI 检查仅证明形状与绑定兼容。设备数值验证仍需使用上述准备输入、
对应产物对及原生基线。
