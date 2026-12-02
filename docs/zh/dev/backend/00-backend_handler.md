# 后端扩展与 BackendHandler

> 跟踪 issue [#948](https://github.com/hw-native-sys/pypto/issues/948)

## 后端分层

公共层的 `Backend` 持有已注册的算子规则，并通过 `GetArchFamily()` 标识架构族。
`Backend910` 和 `Backend950` 均返回 `"ascend"`，序列化类型名分别保留为
`"910"` 和 `"950"`。各架构可在后端构造期间注册不可变的类型化扩展。
扩展的生命周期必须长于后端。`GetExtension<T>()` 返回指针或 `nullptr`，
`RequireExtension<T>()` 返回引用，缺少扩展时抛出 `ValueError` 并列出
目标、架构族和缺少的类型。

Ascend 层在 `backend/ascend/` 中定义 `AscendTargetSpec`，每种目标共享一份
不可变规格。通过 `PassContext::GetBackend()` 可查询算子规则和扩展。
未配置目标时，`PassContext::TryGetBackend()` 返回 `nullptr`。

`BackendHandler` 是原有的行为分发接口。`Backend910` 和 `Backend950`
通过 `GetHandler()` 分别暴露 `Ascend910Handler` 和 `Ascend950Handler` 单例。
已有 pass 调用通过 `PassContext::GetBackendHandler()` 访问该接口。
现有的 40 个业务虚方法已冻结。新的后端行为应放在架构专用扩展或已注册的算子规则中。
`check-backend-boundaries` 钩子强制执行接口冻结、公共后端的头文件依赖边界，
并逐文件检查仍保留的直接目标判断的确切数量。

## 如何放置后端契约

1. 将单个算子的规则与算子一起注册在 `BackendOpInfo` 中。
2. 为可选特性或特定子系统定义独立的只读扩展。仅在实现该特性的目标上注册可选扩展。
3. 在 `PopulateLoweringPasses` 中控制整个 lowering pass 是否启用。
4. `AscendTargetSpec` 仅保存目标的核心属性，分为 `toolchain`、`kernel_abi` 和
   `memory`。硬件规避措施归所属子系统管理，避免引入通用的 `quirks` 字段。

## Ascend 扩展

两个目标均注册以下契约，其 Ascend 实现在 `backend/ascend/` 下。

- `AscendTargetSpec::toolchain` 描述 PTOAS 调用、仿真器、启动 API、三级算子的显式临时空间和精度选择。
  `CheckAscendIncoreDataTypeSupport` 通过 `supports_packed_fp4_incore` 检查打包 FP4 的载体 ABI。
  仅 950 支持两种打包 FP4 格式。
  `kernel_abi` 管理包装器与 lane 下发的契约，包括运行时 subblock 桥接和无切分时的双 AIV 下发。
  `memory` 提供 GM 访问粒度、L2 缓存行大小与最内维性能提示阈值。
- `AscendCastSpec::edges` 列出类型转换合法化所用的有向单指令 TCVT 转换。
- `AscendL0Spec` 提供 Cube 分块约束、累加器对齐、Mat 临时缓冲区精度和经过标定的
  `AscendL0CostModel`。分块选择与物理空间分配使用同一条 L0C 对齐规则。
  `SupportsMatToBiasMove` 检查源类型与偏置类型。`acc_to_nz_gm_store_max_cols`
  表示 Acc 写入 NZ 格式 GM 的最大列数，910 为 4095，950 为零。
- `AscendCrossCoreSpec` 描述传输环和本地环、传输布局、Fixpipe 尾处理及同步规避措施。
  传输视图与消费者环槽位规划函数显式接收该规格。
- `sync::ResourceCatalog` 提供事件、信号及缓冲区信用池。`sync::FindResourceCatalog(target)`
  按目标名称查询 `GetBuiltInBackends()` 中的目录，查询独立于当前配置的后端。

读取可选特性前应检查 `GetExtension<T>()`，空指针表示目标不支持该特性。

- **910** 注册 `AscendBufferIrSpec` 以支持 Buffer IR 选择、转换及索引操作，并注册
  `AscendLocalSoftwarePipelineSpec` 以支持运行时确定迭代次数的本地软件流水线。
- **950** 注册 `AscendSimtSpec`（线程块维度、线程数上限及寄存器分档）、
  `AscendRegSpec`（RegScope、VF 和合法寄存器类型）、`AscendUrmaSpec`（描述符临时空间）、
  `AscendMxSpec`（缩放因子寻址）和 `AscendFlatGatherSpec`（使用扁平索引对整个二维 tile 做 gather）。
  缺少 gather 扩展时，降级过程逐行处理。

架构无关的 `HardwareLoopCapability` 位于 `backend/common/`。注册后，
`PassContext::GetHardwareLoopProfile()` 返回该扩展的配置。两个内置目标目前均使用默认的不支持配置。

## Ascend 内核 ABI

`AscendTargetSpec` 保存 PTOAS 目标与参数、仿真平台、启动 API 以及目标专用的
内核 ABI 配置。对应的 handler 查询方法读取同一份规格。

`AnalyzeAscendKernelAbi(func, backend)` 遍历一次函数体，返回隐藏参数及包装器
调整信息。PTO 代码生成与 Python 包装器使用同一份分析结果，确保在用户派生参数后
追加相同的参数。追加顺序为原始下发参数、SDMA 工作区、L2 别名偏移、SPMD block
和 subblock 标识。在 `Backend910` 上，绕过 L2 的加载使用运行时提供的 L2 别名偏移，
符合条件的切分 AIV FIFO 调用使用运行时 lane。在 `Backend950` 上，对于在两个 AIV
lane 下发且读取运行时 lane 的内核，包装器移除 PTOAS 生成的单 lane 入口保护。

## 原有 handler 接口

pass 通过 `PassContext::CurrentBackend()` 查询后端扩展，通过
`PassContext::CurrentBackendHandler()` 访问 handler。两者在有活动上下文时使用该上下文，
独立运行 pass 时回退到已配置的后端。未配置后端时，查询会抛出 `ValueError`。

| 方法 | 用途 | `Backend910` | `Backend950` |
| ---- | ---- | ------------ | ------------ |
| `SupportCcu()` | 查询后端注册的 `CcuCollectiveSupport` 扩展 | `false` | `true` |
| `GetPtoTargetArch()` | `module attributes {pto.target_arch = "..."}` | `"a2a3"` | `"a5"` |
| `GetSyncResourceCatalog()` | 该后端持有的不可变[同步资源信息](01-sync_resources.md) | A2/A3 资源池 | A5 资源池 |
| `GetLaunchSpecCoreCountMethod()` | `launch_spec` 上设置逻辑 block 数量的运行时 API 名 | `"set_block_num"` | `"set_block_num"` |
| `GetDefaultSimPlatform()` | 默认仿真平台名 | `"a2a3sim"` | `"a5sim"` |
| `GetExtraPtoasFlags()` | ptoas 额外参数 | `["--pto-arch", "a3"]` | `["--pto-arch", "a5"]` |
| `HonorsHighPrecisionAlgorithm()` | PTO-ISA 是否会根据 `high_precision=True` 生成的 `precisionType` 属性选择不同算法；为 false 时两个 PTO 发射路径（Tile 算子回调与 Buffer IR）都会告警该请求被丢弃 | `false` | `true` |
| `RequiresGMPipeBuffer()` | `ExpandMixedKernel` 是否注入 GM 槽位缓冲 | `true` | `false` |
| `GetUrmaScatterScratchBytes()` (`get_urma_scatter_scratch_bytes()`) | 每次派发为 URMA Scatter 描述符预留的 GM 临时缓冲区大小（字节） | `0` | `4608` |
| `SupportsRuntimeBoundLocalSoftwarePipeline()` | 是否对运行时迭代次数启用本地 Vec 软流水降低 | `true` | `false` |
| `SupportsLocalPipeDepth()` | 本地消费者深度是否可独立于跨核传输环深度设置 | `true` | `false` |
| `RequiresSplitLoadTpopWorkaround()` | MemoryReuse 是否做 load + tpop_from_aic 原地复用危害规避 | `true` | `false` |
| `RequiresLevel3TmpScratch()` | InitMemRef 是否物化 level-3 显式 tmp；codegen static-view 桥接 | `true` | `false` |
| `RequiresVtoCFractalAdapt()` | AIV 端 V→C tpush 是否需要 fractal 适配 `tile.move` | `false` | `true` |
| `SupportsVecFp8NzGmStore()` | 是否支持 FP8E4M3FN Vec NZ 到 NZ GM 的普通存储；独立于 Acc/FIXPIPE 存储 | `false` | `true` |
| `RequiresRuntimeSubblockBridge()` | 拆分 AIV 包装器是否从 runtime 上下文取 subblock id | `true` | `false` |
| `RequiresNoSplitDualAivDispatch()` | `no_split` 混合 kernel 是否仍需在两个 AIV lane 上同时下发 | `true` | `false` |
| `SplitsCubeToVectorTransportInHardware()` | 切分的 Cube-to-Vector push 是否由硬件把传输的 extent 各分一半给两个 AIV lane（此时该 extent 即 lane 划分） | `false` | `true` |
| `GetL0cMAlignment(dtype)` | L0C 切分、dbC 容量与分配共同使用的物理 M 行对齐 | INT32 为 32；其余为 16 | 16 |
| `BuildCrossCoreTransferView(dest, view)` | 跨核传输边界处的 tile 视图 | Mat/Left/Right 转 NZ；Vec 保持原样 | Mat/Left/Right 转 NZ（a5 硬件要求边界为 fractal）；Vec 保持原样 |

`tile.rsqrt(high_precision=True)` 不适用此告警钩子：它要求 scratch tile，并为 A5 生成 `precisionType`；A2/A3 虽然忽略选择器，但会通过 scratch 重载兑现高精度请求。精度由显式属性选择，不再仅由 scratch 是否存在决定。

`tile.rem(high_precision=True)` 同样不触发该告警：PTO-ISA `83b1b2b52` 已在 A2/A3 上实现 FP32 高精度 TREM 算法，代码生成会先验证它所需的更大 scratch 容量。

`SupportsRuntimeBoundLocalSoftwarePipeline()` 默认返回 `false`，在后端启用这条降低
路径前保留既有循环回退行为。该查询独立于跨核传输，不表示硬件是否支持相关事件。

## 注册算子规则

`Backend::CheckOpSupport(op_name)` 检查算子是否在指定后端注册。
`Backend::CheckOpSupport(call)` 还会执行已注册的操作数规则。
`src/backend/ascend/pto_ops_*.cpp` 中的共享实现会在各后端注册算子时绑定 `AscendPtoTarget`。
例如，两个目标都注册了 `tile.cmps`，其中仅 A5 支持 INT32 的大小比较。

```python
from pypto import backend

target = backend.get_backend_instance(backend.BackendType.Ascend910)
result = target.check_op_support("tile.matmul_mx")
assert result.status == backend.OpSupportStatus.Unsupported
assert not result.supported
# target.check_op_support(call) checks an existing ir.Call and returns the same result type.
```

`OpSupportResult.reason` 说明拒绝原因或缺失的信息（`Unknown`），支持时为空字符串。
C++ 分配器通过 `Backend::GetOpAliasRule(call)` 查询必须与输出分开存储的输入下标。
缺少规则或下标列表时使用 IR 算子的默认规则。显式空列表表示没有额外限制。
A5 上的 PReLU 禁止输入 0 和 1 与输出共用存储。Cast 在两个目标上做拓宽转换时均禁止输入 0
与输出共用存储，A2/A3 上的窄化转换也有此限制。

`tile.sel` 和 `tile.sels` 在 `BackendOpInfo::scratch_plan_func` 中注册临时空间
规划函数。TSELS 还在 `validate_func` 中注册既有的 dtype 和 MemRef 别名检查。
`PTOCodegen` 在生成 Tile PTO 前调用验证函数。两个后端共享
`pto_ops_select.cpp`，各自的目标规则在注册时绑定。原有的四个 select 专用虚方法
`GetTselScratchSpec`、`GetTselsScratchSpec`、`SupportsTselDataType` 和
`SupportsTselsDataType` 已移除。

Pass 使用 `PassContext::GetBackend()` 查询算子规则。该接口保留现有的全局目标
解析方式，无需由各上下文持有目标。未配置目标的独立 select 降低保留原有的 A5
临时空间规格和 dtype 处理行为。

```python
from pypto import DataType, backend

target = backend.get_backend_instance(backend.BackendType.Ascend910)
plan = target.plan_op_scratch("tile.sels", DataType.FP16, source_cols=128)
# Required: FP16 [1, 128], one physical source row.
```

`Required` 携带以元素为单位、只读的 `TileScratchSpec`。`NotRequired` 表示无需
临时空间。`Unknown` 表示缺少必要输入，`Unsupported` 表示候选方案不受支持。
已注册但没有规划函数的算子返回 `None`，查询未注册的算子时抛出错误。
查询无需读取全局目标、创建 IR 或分配内存。

调用方提供的临时空间原样传递，包括 A5 上其他 dtype 的占位空间。迁移保留既有的
编译器检查和 PTOAS 校验，生命周期与复用继续由内存分配及现有的 IR
workspace 和 alias 元数据决定。

### Cast 临时空间规则

`tile.cast` 在 `pto_ops_cast.cpp` 中随代码生成一起通过 `f_plan_scratch`
注册临时空间规划函数。目标在注册时绑定。`InitMemRef` 和代码生成均调用
`Backend::PlanOpScratch("tile.cast", request)` 查询该规则。

Cast 查询接收 `source_tile` 中不可变的物理与有效形状、`target_dtype` 和实际的
`saturating` 模式。若另外提供 `source_dtype`，它必须与 tile 一致。缺少输入或
容量计算依赖的形状为动态值时返回 `Unknown`。维数不合法时返回 `Unsupported`。
调用方在原始算子位置给出诊断。A5、原生转换及饱和转换无需静态形状便可返回
`NotRequired`。

```python
from pypto import ir

source = ir.TileType([4, 128], DataType.FP32, tile_view=ir.TileView(valid_shape=[3, 96]))
plan = target.plan_op_scratch(
    "tile.cast", source_tile=source, target_dtype=DataType.INT16, saturating=False
)
# Required: INT8 [1, 1152], including the physical row pitch for partial validity.
```

PyPTO 和 DSA-RP 在 `InitMemRef` 中根据返回的规格生成显式临时空间。PTOAS 继续
分配隐式临时空间。代码生成会为依赖临时空间的转换提供静态有效范围视图。
调用方显式传入的临时空间保持原样，并沿用既有检查。

## 内存容量来源

`BackendHandler::GetCapacityBytes(memory_space)` 调用 handler 所属后端的
`Backend::GetMemSize()`。SoC 是容量的唯一来源；handler 不重复保存数值，也不乘以核数
或 die 数。查询返回一个匹配内存组件的字节容量，类型为 `uint64_t`；SoC 未建模该空间
时返回 `0`。若多个核都有该空间，返回第一个匹配组件的容量。未建模不表示硬件没有该内存。

L0A、L0B、L0C、Bias、L1 分别使用 `MemorySpace::Left`、`Right`、`Acc`、`Bias`、`Mat`。
同一个接口也能查询 `Vec` 和 scale 内存。Python 接口为
`handler.get_capacity_bytes(memory_space)`。两种语言原有的五个独立容量方法均由该统一查询
替代。即使尚未配置全局目标，或者当前配置了另一种后端，显式查询该后端的 handler 仍能
返回正确容量。对齐规则、最小 tile 维度和成本模型参数仍与容量分别维护。

## 新增后端流程

1. 在 `src/backend/<arch>/backend_<arch>.cpp` 中实现 `Backend<Arch>` 子类，
   并把源文件加入 `CMakeLists.txt`。实现 `GetArchFamily()`，并在构造期间注册扩展实例。
2. 在 `src/backend/<arch>/backend_<arch>_handler.cpp` 中实现
   `Backend<Arch>Handler` 子类。以所属后端引用初始化基类，该后端的生命周期必须长于
   handler。内置 handler 使用后端单例；后端构造期间不能反过来请求 handler，避免单例
   初始化重入。
3. 让 `Backend<Arch>::GetHandler()` 返回你的 handler 单例。
4. 在 `src/backend/common/backend.cpp` 中给 `GetBackendInstance` 和
   `BackendTypeToString` 各加一行，并在 `BackendType` 枚举中添加新值。
   同时将新后端加入同一文件中的 `GetBuiltInBackends()`，并注册其 `sync::ResourceCatalog`，
   以支持按目标名称查询同步资源目录。

可以用
`tests/ut/backend/test_backend_handler.py` 配合 `tests/ut/ir/transforms/` 与
`tests/ut/codegen/` 里的回归测试做验证。

## Python 访问方式

显式传入后端可以独立于全局配置分析 Ascend 函数。省略后端参数时使用已配置的目标。
选择目标前，`try_get_backend()` 返回 `None`。

```python
from pypto.pypto_core import backend, passes

target = backend.get_backend_instance(backend.BackendType.Ascend950)
target.get_arch_family()  # "ascend"
target.get_type_name()   # "950"
target.get_handler().get_pto_target_arch()  # "a5"

ctx = passes.PassContext([])
configured = ctx.try_get_backend()

# func is an ir.Function, for example from a lowered program.
abi = backend.analyze_ascend_kernel_abi(func, backend=target)
abi.uses_subblock_param
abi.needs_runtime_aiv_lane_prologue_strip
```
