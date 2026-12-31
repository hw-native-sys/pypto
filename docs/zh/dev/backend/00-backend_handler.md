# 后端扩展与降级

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

Ascend 的具体后端位于 `backend/ascend/910/` 与 `backend/ascend/950/`。
每个后端向 `BackendRegistry` 注册单例访问函数、序列化类型名及枚举名。
后端按枚举值顺序列出，顺序与注册先后无关。

## 如何放置后端契约

1. 将单个算子的规则与算子一起注册在 `BackendOpInfo` 中。
2. 为可选特性或特定子系统定义独立的只读扩展。仅在实现该特性的目标上注册可选扩展。
3. 在 `PopulateLoweringPasses` 中控制整个 lowering pass 是否启用。
4. 在 `AscendTargetSpec` 中维护工具链、内核 ABI、内存几何和目标级参数限制。
   能力描述符从已有扩展和算子注册项派生，仅在两者均未表达某项事实时添加目标规格字段。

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
  表示 Acc 写入 NZ 格式 GM 的最大列数，910 和 950 均为 4095。
  `AscendFixpipeSpec` 描述写回转换模式，包括 950 上带系数的 FP32 到 FP32 TSTORE
  （不适用于 TMOV、TINSERT 或 TEXTRACT）。
- `OpCostModel` 让 `EstimateOpCost(call, backend)` 复用同一套标定参数。
  返回值中的管线和周期数可以分别缺省。视图的本地工作量可以为零。
  耗时未知的指令仍可能有已知管线，调用方需保留它的访存和顺序约束。
  调度与等待时间由调用方处理。
  `EstimateInPlaceCopySavings` 返回同一份估价中的拷贝耗时。
  `tile.fillpad` 只拷贝有效矩形，两种执行方式都要写入填充区。
  原地复用是否合法由调用方判断。
  `EstimateFunctionCallCost` 按不同的 UB 实参近似估计 950 上独立 VF 函数的搬运量，
  不推断函数体中的指令条数。
- `AscendCrossCoreSpec` 描述传输环和本地环、传输布局、Fixpipe 尾处理及同步规避措施。
  传输视图与消费者环槽位规划函数显式接收该规格。
- `sync::ResourceCatalog` 提供事件、信号及缓冲区信用池。`sync::FindResourceCatalog(target)`
  按目标名称查询 `GetBuiltInBackends()` 中的目录，查询独立于当前配置的后端。

读取可选特性前应检查 `GetExtension<T>()`，空指针表示目标不支持该特性。

- **910** 注册 `AscendBufferIrSpec` 以支持 Buffer IR 选择、转换及索引操作，并注册
  `AscendLocalSoftwarePipelineSpec` 以支持运行时确定迭代次数的本地软件流水线。
- **950** 注册 `AscendSimtSpec`（线程块维度、线程数上限及寄存器分档）、
  `AscendRegSpec`（RegScope、VF 和合法寄存器类型）、`AscendUrmaSpec`（UB 中暂存 WQE 的空间）、
  `AscendMxSpec`（缩放因子寻址）和 `AscendFlatGatherSpec`（使用扁平索引对整个二维 tile 做 gather）。
  缺少 gather 扩展时，降级过程逐行处理。

架构无关的 `HardwareLoopCapability` 位于 `backend/common/`。注册后，
`PassContext::GetHardwareLoopProfile()` 返回该扩展的配置。两个内置目标对通用循环均使用默认的不支持配置。
Ascend950 还通过 `AscendRegSpec` 提供 `ir.hardware_loop` 能力，在 `pl.reg_scope()` 内由 VPTO VF 下降实现 `pl.hardware_loop`。Ascend910 没有这两种扩展。

## Ascend 内核 ABI

`AscendTargetSpec` 保存 PTOAS 目标与参数、仿真平台、启动 API 以及目标专用的
内核 ABI 配置。

`AnalyzeAscendKernelAbi(func, backend)` 遍历一次函数体，返回隐藏参数及包装器
调整信息。PTO 代码生成与 Python 包装器使用同一份分析结果，确保在用户派生参数后
追加相同的参数。追加顺序为原始下发参数、SDMA 工作区、L2 别名偏移、SPMD block
和 subblock 标识。在 `Backend910` 上，绕过 L2 的加载使用运行时提供的 L2 别名偏移，
符合条件的切分 AIV FIFO 调用使用运行时 lane。在 `Backend950` 上，对于在两个 AIV
lane 下发且读取运行时 lane 的内核，包装器移除 PTOAS 生成的单 lane 入口保护。

## 构建降级流水线

`PassManager` 创建 17 个前端与张量 pass，随后调用
`Backend::PopulateLoweringPasses(pipeline, options)`。两种 Ascend 后端共用同一套降级顺序。
开启 Buffer IR 时，每种规划器都会在地址分配前校验存储。PTOAS 跳过地址分配及分配后校验。
DSA_RP 和 PTOAS 均跳过旧的内存复用 pass。后端基类默认追加零个 pass。

可用 `PassManager.get_strategy(backend=target)` 显式指定后端。
否则，管理器从活动上下文或全局配置中选择后端。尚未选择目标时，独立构建流水线使用 910 的顺序，并保持全局后端未配置。

## 前端支持契约

每个后端通过 `GetCapabilities()` 发布开放的 `BackendCapability` 描述符。`ir.*` ID 由 IR 方言定义，各架构族拥有自己的命名空间。`HasCapability(id)` 对未知 ID 返回 false。Python 通过 `get_built_in_backends()` 枚举后端并读取同一组描述符。

名称与调用查询先检查代码生成注册项，再查前端支持规则，最后调用架构族的 `CheckLoweredOpSupport`。复合算子在下降前需注册规则。仅按名称查询时，传入的调用为空。使用 `CheckTypeSupport`、`CheckStmtSupport`、`CheckFunctionSupport` 检查类型、作用域和函数签名。`Unsupported` 携带诊断原因；证据依赖后续下降时返回 `Unknown`。

## 注册算子规则

`Backend::CheckOpSupport(op_name)` 检查指定后端是否支持该算子。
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

## 内存容量

`Backend::GetMemSize(space)` 与 `backend.get_mem_size(space)` 返回所属 SoC 中第一个匹配内存组件的字节容量。
未建模的空间返回零。该值是单个组件的容量，无需乘以核数或 die 数。

## 新增后端

1. 在架构族目录下添加具体后端，并在其翻译单元中注册单例。
2. 注册算子规则和不可变扩展，按需覆写降级接口以追加目标 pass。
3. 使用 `pypto.backend.driver` 中的 `register_compile_driver(arch_family, driver)` 注册编译驱动。
   `generate` 返回产物文件映射，`multi_chip_orch_names` 返回编排入口名集合。Ascend 驱动按需加载。

## Python 访问方式

显式传入后端可以独立于全局配置分析 Ascend 函数。省略后端参数时使用已配置的目标。
选择目标前，`try_get_backend()` 返回 `None`。

```python
from pypto.pypto_core import backend, passes

target = backend.get_backend_instance(backend.BackendType.Ascend950)
target.get_arch_family()  # "ascend"
target.get_type_name()   # "950"
target.get_target_name()  # "a5"
spec = backend.get_ascend_target_spec(target)
assert spec is not None and spec.pto_target_arch == "a5"

ctx = passes.PassContext([])
configured = ctx.try_get_backend()

# func is an ir.Function, for example from a lowered program.
abi = backend.analyze_ascend_kernel_abi(func, backend=target)
abi.uses_subblock_param
abi.needs_runtime_aiv_lane_prologue_strip
```
