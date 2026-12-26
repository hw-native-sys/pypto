# 外部 Kernel 契约（内部 v1）

本内部契约落实了 [RFC #3293](https://github.com/hw-native-sys/pypto/issues/3293)
中定义的提供方（provider）与运行时（runtime）的职责边界。应用通过名称调用受支持的
DSL kernel。Provider 注册接口仅供内部使用。

## 支持矩阵

TMR 指 `tensormap_and_ringbuffer`，HBG 指 `host_build_graph`。只有 HBG 录制
`@pl.jit.graph` 调用。[TMR 会内联 Graph 函数体](../passes/01-lower_graph_for_runtime.md)，
逐个提交任务。

| 接入方式 | 平台和运行时 | 核类型 | 录制 Graph | 动态形状与视图 | 缓存复用 |
| -------- | ------------ | ------ | ---------- | -------------- | -------- |
| 通过 `external_source` 或 `@pl.jit.extern` 接入[手写 C++](04-external-kernels.md) | A2/A3 或 A5，须有兼容的 kernel 和运行时 | AIC、AIV、MIX | 遵循普通 HBG 规则 | kernel 须处理声明的形状与视图描述符 | JIT 键包含源码及头文件。持久化复用要求依赖可打包 |
| PyPTO Pro 普通 `@pl.jit` 自动发现 | A5/CCEC，HBG 或 TMR | AIC、AIV、MIX | 遵循 HBG 外部调用限制，TMR 内联 | 静态、紧密连续的 ND，首地址按 64 字节对齐且覆盖完整缓存行 | 按内容标识复用 JIT、GENERATED 和 BINARY_READY，各运行时键独立 |
| CANNBotDSL 普通 `@pl.jit` 自动发现 | A5/CCEC，TMR | AIC、AIV、MIX | 内联 | 静态紧密连续 ND，或动态长度和外层步长、最内层步长为 1。每次提交都检查是否覆盖完整的 64 字节缓存行 | 进程内导出、JIT 对象、持久化 GENERATED 和 BINARY_READY |
| CANNBotDSL 普通 `@pl.jit` 自动发现 | A5/CCEC，HBG | AIC、AIV、MIX | 无条件、单 block，操作数可从合法化后的边界取得 | 支持与 TMR 相同的静态和动态视图，每次回放都执行检查 | 产物阶段相同，运行时键独立 |
| CANNBotDSL 直接桥接 | A5/CCEC，TMR 批量提交 | AIC、AIV、MIX | 不支持 | 动态长度、正步长、最内层步长为 1，检查偏移和冲突 | 导出器可复用结果。`compile_task` 每次都编译 |
| `ProviderRegistry` + `TMRBridge`（`c_pointer` v1） | A5/CCEC，TMR | AIC、AIV、MIX | 不支持 | ND 1–5 维，ABI 元数据支持动态长度、正步长及偏移 | 完整捕获可复用 PREPARED。JIT 复用另需按内容标识的绑定 |

CANNBotDSL 仅启动一个 block，不使用同步启动。MIX 将一个 AIC 与两个 AIV lane 配对。
直接降低接口也接受 HBG 目标，`build_submitter` 实现 TMR 批量提交协议。

## 职责

| 组件 | 负责 | 不负责 |
| ---- | ---- | ------ |
| Provider | DSL 识别、编译、元数据转换 | JIT AST 状态和 runtime wrapper |
| 通用契约（Contract） | 逻辑签名、效果、公开返回和存储关系 | 实际 tensor 地址和可变请求状态 |
| JIT | 参数绑定、特化、效果与返回规范化 | 在通用语义中增加 provider 专用分支 |
| 执行适配层（Runtime bridge） | 原生 ABI 转换、目标检查、任务完成保证 | 将公开返回等同于所有被写参数 |

实现见 `python/pypto/jit/external/` 和 `python/pypto/backend/external_bridge.py`。
导入这些模块不会加载可选 DSL。

## 迁移与扩展新的 DSL Provider

手写 C++ 继续使用 `external_source` 和 `@pl.jit.extern`。两者均可与自动发现的
kernel 在同一编排中使用。迁移 DSL 封装时，去掉签名声明和已移除的 `binding=` 参数。
将未配置启动参数的原生 kernel 绑定到名称，显式传入可写缓冲区并以独立语句调用。
由编排函数返回更新后的缓冲区。

1. 在内部适配器实现 `JITProvider.discover` 并加入 `discovery._providers`。
   识别已加载的对象，无需跟踪。返回 `None` 或包含签名、绑定及 constexpr 名称的
   `JITDeclaration`。如需捕获不可变输入，实现 `CapturingKernelProvider` 并在
   有明确作用域的 `ProviderRegistry` 中注册。这两个入口相互独立。
2. 用 `request_from_context` 规范化调用点元数据。为该 `KernelRequest` 生成完全匹配的
   `PreparedKernel` 并运行 `validate_prepared`。包含访问效果、公开返回、隐藏写回、
   自持有文件、ABI、执行要求和准确的依赖身份。
3. 实现 `ContentIdentifiedJITBinding`。在 `prepare_task` 中降低每个变体，
   用 `prepared_digest`、桥接版本、运行时和二进制策略构成 `task_identity`，
   在 `attach_task` 中发布同一任务。为无缓存构建保留 `prepare`。缓存中不得保存实际地址。
4. 用 `validate_target` 校验目标、ABI 和能力。降低为带设备入口和主机校验器的
   `ExternalTask`。在编排中接入校验器，在每次提交前检查实际绑定，回放时也须检查。
   落实资源、二进制和完成要求。
5. 在 `test_provider_jit_binding.py` 的 `discovered_kernel` fixture 中为新 provider
   新增用例，并运行共享测试验证写回、特化、与 C++ 共存和缓存失效。为新保证添加桥接和
   设备测试。核心 JIT 语义应独立于 provider 名称。

## Provider 发现与捕获

`ProviderRegistry` 的作用域由调用者显式管理。注册时分别提供轻量的
`matches(object) -> bool` 识别函数和 `load() -> CapturingKernelProvider` 工厂。
注册与发现阶段都不会加载编译器、捕获输入或编译 kernel。识别函数只能检查对象，
不能导入可选 DSL。框架不隐式扫描插件，也不安装全局 kernel 缓存。

```python
from pypto.jit.external.registry import ProviderRegistry

# ExampleKernel and ExampleProvider are supplied by the integration.
registry = ProviderRegistry()
registry.register("example", matches=lambda obj: isinstance(obj, ExampleKernel),
                  load=ExampleProvider)
ref = registry.discover(kernel)  # None when no provider recognizes the object.
# Explicit selection is available when multiple providers recognize an object.
ref = registry.bind(kernel, provider="example")
captured = ref.capture(request)  # Validated signature and target are now known.
prepared = captured.prepare()
```

多个 provider 同时匹配时明确报错，注册顺序不决定优先级。重复名称和非布尔识别结果也会报错。
显式绑定直接选择指定 provider，不执行自动识别。`KernelRef` 强引用 kernel 和注册项；
registry 不持有已发现的 kernel 或捕获结果。注销只影响后续发现，已有引用仍然有效。
每个注册项的工厂只加载一次，包括并发捕获场景。Provider 必须支持独立并发请求，
或自行串行化编译器调用。

捕获型 provider 实现 `capture(kernel, request) -> CapturedInputs` 和
`prepare(captured, request) -> PreparedKernel`。`CapturedInputs` 持有不可变的、
由 provider 编码的字节快照及 `PreparationIdentity`；摘要必须与快照字节一致。
Provider 将相关源码、引用常量和依赖编码到快照中，并在准备阶段解码快照。
`complete` 仍是 provider 对完整性的承诺，摘要校验无法证明未声明的依赖已被捕获。
`False` 不产生可复用的准备键。`CapturedKernel.prepare()` 通过 `prepare_cached`
使用当前 `CacheConfig`。调用方提供可用的工具链身份，或同时指定 `platform` 和
`runtime_name`。`ArtifactState.PREPARED` 的键包含规范化请求、完整 provider 身份、
附加源码与指纹、bridge 身份、工具链及影响编译语义的环境。命中时将
`prepared_kernel.json` 的 schema 1 数据与捕获的请求和身份核对，并返回契约、ABI、执行要求及自持有的源码字节。
`files/` 内的载荷必须是 SHA-256 摘要相符的普通文件。清理缓存或私有构建目录后，返回值仍可使用。

并发写入者共享构建，并在按键加锁后再次查找。只读未命中和损坏条目走私有构建；
未完成的暂存目录会被忽略。provider 异常及取消直接传播。身份不完整、指纹不可用、
强制重建或准备期间附加源码发生变化时跳过发布。禁用缓存时不探测存储。
`CacheStats.preparation_requests` 统计请求，`preparation_hits` 统计复用，
`preparation_builds` 统计 provider 调用。启用缓存后发生的绕过计入
`preparation_bypasses`，禁用时只计请求和构建。共享私有结果的等待者分别计入请求，整组只计一次 provider 构建。

原有仅提供 prepare 的 `ExternalKernelProvider` 协议继续供直接调用者使用；
registry 使用支持 capture 的协议。

`make_request` 复制参数、常量、选项容器并校验其不可变内容。
`request_from_context` 是兼容边界：仅从 `SpecializeContext` 复制签名元数据和字面量常量，
规范化共享动态维度名称，并将不精确的范围保留为动态维度。
声明的维度按 DSL 符号字面量共享，即使 Python 别名不同也一样；
合成维度（synthesized dimension）仅在引用同一实例时共享，
因此复用局部变量名不会给独立的范围强加相等约束。
长度未经证明的切片使用独立符号，即使元数据回退为父张量的动态维度也不例外；
全切片保留已证明的相等关系。
同一不精确张量元数据的重复别名共享轴符号，独立视图则不共享。
缩短视图在回退边界之外保留独立的运行时维度身份。整形状读取和基于描述符的 reshape
保持这些轴为动态维度，包括跨普通 JIT 依赖的情况。局部视图的描述符读取可能获得独立符号：
parser 不一定能证明它与最初用于指定视图大小的 scalar 相等。完整下标切片保留可证明的相等关系。
省略的 layout 规范化为 ND，不支持的常量会明确报错。旧 context 无法证明 stride 和 offset，
因此分别保留为未约束和运行期绑定。

`__pypto_jit__()` 钩子可返回稳定的 `JITFunction`，交给普通编译流程。
`legacy_builder(ref, target, lower)` 将 context 回调适配到捕获和准备流程，再调用
传入的 `lower(PreparedKernel)`。Provider 不接触实际 context、AST、globals 或 tensor 地址。
仅在 registry 中注册不会启用 JIT 自动发现。

## PyPTO Pro 准备阶段与桥接

导入 `pypto_pro` 后即可[按名称调用 Pro kernel](04-external-kernels.md#在-pypto-中调用-pypto-pro)。
自动发现不会加载尚未导入的包。`PyPTOProProvider` 使用 `pypto_pro.interop.inspect_kernel`
获取位置参数签名。旧版包中的 Pro 对象需要升级。编译器内部缺少依赖时，错误会传递给调用者。

对 A5/CCEC，`prepare` 调用 `export_device(kernel, shapes=shapes, arch="3510")`，
其中 `shapes` 仅包含张量形状。v1 不接受 constexpr 参数或编译器选项。
参数名称、顺序、C++ 类型拼写和张量形状必须完全匹配。每个 `write` 或 `read_write`
都生成覆盖范围为 `Coverage.UNKNOWN` 的隐藏写回。访问类型本身无法证明完整覆盖，
因此 JIT 保留传入依赖和未写入的字节。调用没有公开返回值。

`pypto_pro.device_callable` v1 ABI 按逻辑顺序为每个张量传递 8 字节的 `VIEW_POINTER`，
为每个标量传递自然对齐的值。桥接最多支持 32 个 1–5 维紧密连续的 ND 张量和 16 个标量。
各维必须为静态正整数，首元素地址按 64 字节对齐，视图覆盖完整缓存行。
运行时在每次提交前检查实际步长、偏移、边界、对齐和写入重叠。
`INDEX` 保留逻辑类型，使用 `int64_t` 存储。布尔值取低字节并规范化为真或假。
数值标量保留原始位模式。不支持 FP16 和 BF16 标量。

`pypto_pro_runtime.lower` 为 HBG 或 TMR v1 生成 `pro_call.hpp`，在编译期校验函数签名，
并从以摘要命名的命名空间内调用 `pro.hpp` 导出的符号。共享 A5 回调在任务完成前排空流水线、
刷出写入并恢复状态。单个 block 使用一个 AIC、一个 AIV，或一个 AIC 配对两个 AIV lane。
不支持同步启动、全核驻留和逻辑启动上下文。设备镜像必须通过 `a5-text-only` 检查。
发布时使用选定的桥接实现重新校验任务。

`PyPTOProBinding` 在每次准备时对源码和全部导出头文件做快照。输出摘要无法证明输入捕获完整，
所以 `complete=False` 禁用 PREPARED 复用。下游复用键包括经校验的准备结果摘要、
桥接版本、运行时名称与版本以及二进制策略。生成时发布的字节与查询缓存时使用的字节完全一致。

## CANNBotDSL 准备阶段

`pypto.jit.external.providers.cannbotdsl.CANNBotDSLProvider` 通过可选包的公开
`inspect_kernel`、`export_device` 和 `get_include` API 实现直接调用
`prepare(kernel, request)`。导入适配器不会导入编译器。适配器支持 A5/CCEC、
无默认值的显式位置参数、tensor 和运行时 scalar 描述符，以及命名 constexpr 值。
Tensor 请求必须采用 ND 布局，明确给出正步长且最内层步长为 1；未约束的步长会被
拒绝，不会推断为连续布局。共享维度符号保持共享；仅用作长度的符号允许为零，
用作任一步长的符号最小值为 1，即使该符号同时用作长度。不支持编译选项。

例如，行步长动态的 `(rows, 32)` tensor 可描述为
`TensorSpec(("rows", 32), DataType.FP32, strides=("pitch", 1))`。
运行时 view offset 仍保留在请求中；下述调用适配器在构造提供方的首个有效元素指针时，
只应用一次 offset。运行时绑定校验必须证明得到的地址位于存储边界内。

结果为使用 `cannbotdsl.device_callable` v1 描述符 ABI 的 `PreparedKernel`，
保留导出的物理参数顺序。公开返回为空；每个 tensor 写入都产生内部写回，覆盖范围
保守设为未知，避免仅凭访问掩码丢弃未写入数据的依赖。AIC/AIV/MIX 参与核来自导出，
其中 MIX 包含两个 AIV lane。
逻辑运行时契约中的 scalar 元素类型必须与请求一致，不能仅比较字节宽度。
格式错误的导出（包括缺少 `manifest` 或 `source` 属性）会在交接前抛出 `ContractError`。

准备阶段还会校验 v1 描述符布局：字节偏移 0 处为 8 字节指针，随后依次紧密排列
int64 动态 shape 字段和动态 stride 字段，整体按 8 字节对齐。静态维度不占用描述符
槽位。字段偏移、各数组内的槽位、轴号、总大小及 scalar 类别和位宽必须与请求一致。
数值元数据严格区分类型，不接受以布尔值或浮点数代替整数偏移和大小。

逻辑契约 schema 6 会单独校验，因为物理 `-1` 标记无法表示维度相等关系。Tensor
元素类型、GM 地址空间、shape/stride 表达式及维度边界必须与请求完全一致；额外或
更强的约束会被拒绝。支持的 view 约定为首个有效元素指针、消费端应用 offset、正步长
且元素不重叠；不支持跨参数写重叠。这些检查只验证声明，下述绑定校验器负责验证
实际地址、边界和重叠关系；runtime bridge 必须在每次提交前调用它。

产物拥有 `device_callable.hpp`、完整的 `device_manifest.json`，以及经过摘要校验的
DSL 扩展头文件副本。Manifest 保留描述符布局、view 约束、状态修改、独占资源、
缓存行写隔离、完成条件和二进制加载要求。CANN SDK 头文件仍由消费端工具链提供。
每个请求都将活动的 Python kernel 传给导出器。导出器可以在进程内复用已验证的编译输入。
捕获型 registry 需要独立的不可变输入快照。

### 普通 JIT 自动发现

在普通 `@pl.jit` 中直接调用未配置启动参数的 `@cb.kernel`，
见[外部 DSL 示例](04-external-kernels.md#dsl-kernelpljit)。

AIC、AIV、MIX 均无需注册或编写 `pl.jit.extern` 声明。自动发现从 globals 和 closure
解析直接调用的名称，支持导入别名。模块属性或绑定方法先赋给名称，再定义 JIT 函数，
例如 `native_kernel = module.kernel` 或 `native_kernel = instance.kernel`。
公开 `inspect_kernel()` API 提供参数名，调用点元数据提供 tensor/scalar 类型。
标注为 `cb.Constexpr[int]` 的原生参数接收调用点的 Python 常量，包括延迟求值的注解。
延迟注解请保留 `Constexpr` 名称，因为公开检查接口未提供解析字符串别名所需的命名空间。
参数必须为无默认值的显式位置参数；已配置 host launch 的对象会被拒绝。
PyPTO 不遍历原生函数体，导入 PyPTO 也不会导入 CANNBotDSL。

适配器按对象身份在一次编译请求内去重，支持不可哈希对象，并持有 kernel 和内部签名声明。
不同请求间重新绑定的 kernel 会重新发现。`cannbot-dsl>=0.8.5` 的 `export_device()` 按跟踪后
已验证的 MLIR 字节码在进程内缓存。PyPTO 将导出命中、未命中及绕过计入准备阶段统计；
旧版 API 缺少统计时计为一次绕过和构建。闭包在跟踪时仍是活动对象，因此直接 provider 保留 `complete=False`。

读写方向与隐藏 SSA 写回由经过校验的原生导出决定。AIC/AIV/MIX 拓扑也从导出推导，MIX 生成为
包含一个 AIC 和双 lane AIV 成员的 Group。调用前后可以使用普通 PyPTO 生产者与消费者。

使用 `compile(..., config=RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD))` 或携带相同配置的普通 JIT 执行，
运行时可选择 TMR 或 A5 默认 HBG（`host_build_graph`）。绑定不支持 `specialize()` 或 `lower()`。
可查看新编译生成的程序。仅启动一个 block，不使用同步启动。

静态 ND 视图各维长度须为正整数，布局紧密连续，总字节数为 64 的倍数。
只要有一个动态维度（例如切片 `output[0:valid, :]`），描述符就会在运行时独立绑定每个外层步长。
最内层步长保持为 1。PyPTO Pro 仍要求静态、紧密连续的 ND 视图。

每次提交前（包括复用已加载程序和 HBG 图回放），JIT 都会检查形状、正步长、存储边界和首元素指针的
64 字节对齐。允许空视图。对于非空视图，校验器按步长递增的顺序遍历各轴，跳过长度为 1 的轴，
将相邻元素合并为最大的内层连续块。块大小和其余各轴的步长都须为 64 字节的倍数。
紧密连续的 FP32 `(4, 4)` 视图恰好占一条缓存行。若步长为 `(8, 1)`，各行与间隙会共享缓存行，检查失败。

使用 HBG 时，在 `with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):` 作用域内编译。
录制图中的原生调用须无条件执行，使用单个静态 block，所有 tensor 操作数都能映射到编译后的图边界。标量须为 Graph 参数或字面量。
若视图只能在录制体内构建，请将最终视图作为 Graph 参数传入。编排按设备参数顺序从图边界取出实际视图，
在每次提交 Graph 前执行绑定检查，覆盖首次录制与命中缓存的回放。条件或循环可放在调用 Graph 的外层。
直接批量提交接口继续使用 TMR。

两级 JIT 查找前，`prepare_task` 导出并降低各调用点变体。准备结果的内容摘要、bridge 版本、
运行时名称和版本及二进制策略共同标识编译对象与持久化产物。闭包、辅助函数或 constexpr
改变导出结果时会选择新的特化。生成时 `attach_task` 发布同一份字节。诊断构建和单阶段适配器使用原准备入口。

生成产物打包本地头文件，已纳入身份的 SDK 和运行时提供声明的系统头文件。晋级时在通过零栈与
text-only ELF 准入后记录 `a5-text-only`；读取 READY 时与打包的 kernel 配置核对策略。
旧式原始二进制缓存继续绕过。命中后每次提交仍通过生成的编排检查实际绑定。

这类编排的全部任务均关闭 early dispatch，包括普通 PyPTO 消费者，确保依赖等待生产者完成
及 MIX 全部 FIN。显式 `allow_early_resolve=True` 提示不能覆盖此要求。
原生视图覆盖完整缓存行，保证逻辑不重叠时也不存在缓存行伪共享。
逐核串行执行与桥接层入口/出口的流水线排空、状态恢复共同保证 callback 局部资源独占。

### A5 AIC/AIV/MIX runtime 路径

`pypto.backend.cannbotdsl_runtime.lower(prepared, target)` 在 `a5/ccec` 的 TMR 或 `host_build_graph` v1 上支持
`cannbotdsl.device_callable` v1（`TMRBridge.lower` 仅转发 TMR 目标并拒绝 `host_build_graph`）。支持单 AIC、单 AIV，或一个硬件配对的 AIC + 两个
AIV 组（MIX）。要求无隐式 workspace，以及与导出器完全一致的资源、状态、加载和完成声明。
支持 AIV UB 和 AIC L1/L0A/L0B/L0C 中静态且互不重叠的分配。Bridge 校验整数大小与偏移、
空间和核的归属、对齐（UB 为 32 字节，Cube 空间为 512 字节）、容量和每个空间的精确最高使用地址。
容量上限为 UB 248 KiB、L1 512 KiB、L0A/L0B 各 64 KiB、L0C 256 KiB。
不支持动态分配、重叠的分配记录、共享 SSBUF 或其他内存空间。
未知或更强的要求在编译前被拒绝。每次提交只能包含一个逻辑 block，且不得同步启动。

TMR 持久化 executor 在每个物理核上同步、串行调用 kernel，排队任务也不例外。
回调执行期间，executor 不使用 kernel 的本地内存或同步事件，因此该执行区间提供
资源独占；不同核之间不通过全局锁串行化。Wrapper 在入口前排空继承的流水线和标量
GM 写入，并设置 atomic-none。导出函数返回后，再次排空流水线、刷新标量 GM、执行
DDR barrier，恢复 ASC/DMA/padding/quantization/mask 默认状态和保存的 CTRL，
以 atomic-none 状态返回。此后 executor 才能发布该参与者的 FIN 或执行下一个回调。
AIC 入口还会清除继承的 HF32 模式；两个编译版本均恢复保存的 CTRL。
TMR 将 MIX 任务放入同一物理 cluster，仅在三个参与者的 FIN 全部到达后完成任务。
复用现有完成计数器实现整组汇合，不把本地 pipe barrier 当作跨核 barrier。
Kernel 作者仍须保证组内同步和写入缓存行的独占。

使用 `pypto.backend.cannbotdsl_runtime.compile_task(task, compiler,
pto_isa_root=...)` 按 `task.prepared.execution.cores` 顺序返回 text 镜像元组：AIC/AIV
返回一个镜像，MIX 返回 `(aic_image, aiv_image)`。每个镜像注册为 `CoreCallable`，
MIX 的两个 AIV lane 复用 AIV 镜像。所有镜像均通过准入后才返回元组。它从编译器选定的 CANN SDK
获取 C API 头文件，在编译期间保留拥有所有权的源码，并强制执行 text-only ELF 准入和
静态零栈报告检查。Text-only 编译省略可选的帧指针维护，使无寄存器溢出的 SIMD VF 调用
能够通过同样的零栈检查；实际栈使用仍然被拒绝。旧 `configure_context` helper 仍拒绝该二进制策略。使用上述 JIT 集成，
即可在普通编译路径中保留完整的准入要求。

直接计算测试使用 FP16 Cube matmul（FP32 累加）和 SIMD FP32 `(x + y) * x`。
MIX 任务同时执行两条流水线。每个 AIV lane 用两次 64 元素的寄存器运算写入一个
128 元素的 tile。依赖该任务的 AIV 在整组完成后读取 MIX 的两个输出。

`build_submitter(tasks, function_ids)` 返回拥有所有权的编排头文件。每个任务对应一个
function-ID 元组，顺序与编译镜像一致；例如 `((10,), (20, 21), (30,))` 表示
AIC → MIX → AIV 批次。ID 必须非负，不同 task/core 镜像的 ID 必须互不重复。
相等的 `ExternalTask` 重复出现时，同一个 core 可以复用相同 ID；批次内同一 ID
映射到不同 task 或 core 会被拒绝。每个编译镜像需注册到对应 ID。
生成函数接收
`std::array<CoreTaskArgs*, N>` 并返回已提交任务的 ID。在任何提交前，它校验所有 launch
和绑定；然后通过有序批次辅助层关闭提前派发，并为每对冲突的 64 字节缓存行增加基于
完成的 `DEP_WAIT` 依赖。实际提交使用 `rt_submit_task(MixedKernels, args)`，未使用的
槽位设为 -1；MIX 的第一个 ID 填入 AIC 槽位，第二个 ID 同时填入两个 AIV 槽位，
返回的单个任务 ID 覆盖整组完成。
编排构建必须物化全部头文件，并将 callable、参数描述符和 tensor 存储保留到执行完成。
批次外的调用，包括 PyPTO 生产者和消费者，仍须自行建立依赖或 GM 隔离。
应包含返回的 `SourceArtifact.entry`，不要使用固定文件名。Runtime 入口文件名包含
批次与注册 ID 的摘要，因此多个 submitter 可以共享物化目录和翻译单元。

### 仅加载 text 的二进制准入

`KernelCompiler.compile_incore(..., text_only=True)` 为具有 `kernel_entry` wrapper
的设备可调用源码提供显式启用的 A5 编译路径。它生成独立的函数/数据 section 和编译器
栈用量报告，再按入口顺序链接并回收不可达 section。这样可以删除 `g_tilingKey` 等未被
引用的 SDK 数据。

返回链接后的 ELF 前，编译器要求仅有一个非空、可执行的 `.text`，全局 `kernel_entry`
位于其首字节，不包含未处理的重定位或未解析符号，且 section
表和符号表有效，包括索引 0 处的空 section。所有 section 名称必须为 ASCII，避免加载器
解码名称时忽略无效字符并选择不同的字节。text 提取仅保留 `.text`。独立的 text-only callee 拒绝其他
非空已分配段。链接生成的 VPTO helper 时，加载器允许 Bisheng 生成的
`__CCE_VF_STACK_SIZE` 元数据段，其中存放 32 位栈用量记录。非空的 `.ascend.meta*` section 会被拒绝，因为 kernel 启动元数据可能
要求额外预留 SU/SIMT 栈或 UB。每个保留的函数都必须具有编译器生成的**静态零栈用量**报告。缺失报告、
动态栈帧和正栈用量均会被拒绝，因为持久化 runtime 当前没有每任务编译器栈预留契约。
具有完全相同非空代码范围的函数别名共享一个栈帧，至少需要一份报告，且所有可用的别名报告
都必须显示静态零栈用量。大小为零的符号独立校验。
链接器删除的函数报告不占用预算。编译、报告生成和检查在同一私有构建目录内完成，成功
或失败都会清理该目录。

此可选策略用于 A5 AIC/AIV。模拟器和独立编译的 VPTO helper 缺少所需的栈证据。
结构检查无法证明位置无关性、资源归属、调度或可见性。JIT 产物键包含该策略，
READY 保留准入证据。直接编译每次构建都要检查。`test_kernel_compiler.py`
覆盖无效镜像、栈报告、清理和可选的 CCEC 构建。

### CANNBotDSL 调用适配器（仅编译）

`pypto.backend.cannbotdsl_abi.build_call_adapter(prepared)` 生成拥有全部内容的
`SourceArtifact`，包含 `call_adapter.hpp` 及原生源码、manifest 和头文件。
它不读取 provider 目录，也不导入可选编译器。生成代码前，适配器会重新核对
manifest 与 prepared contract、原生 ABI、执行元数据及源码/头文件摘要的一致性。

生成的设备函数消费 TMR 参数存储（tensor 在前，scalar 位模式槽位在后），保留导出
的物理参数顺序，只应用一次元素 offset，并填充动态 shape/stride 数组。C++ 断言
将实际函数签名、POD 布局、指针和数组类型、偏移、大小及对齐与 manifest 对照检查。
即使原生整型载体的有符号属性与逻辑类型不同，也保持其位模式。Tensor 元素类型必须
与请求一致，不能只比较字节宽度。浮点 scalar 保留
负零和 NaN payload。Bool 槽位的低字节被规范化为合法的 C++ bool。TMR 限制为
最多 32 个 tensor、16 个 scalar，以及 1..5 维 tensor；不支持 FP16/BF16 scalar 槽位。

头文件不定义 `kernel_entry`。运行时桥接层提供入口、落实执行策略，并在每次调用时
运行主机校验器。主机 C++ 测试验证打包和偏移。可选 CCEC 测试编译真实导出。

### CANNBotDSL 逐次调用绑定校验器（binding checker）

`pypto.backend.cannbotdsl_abi.build_binding_checker(prepared)` 生成包含
`binding_check.hpp` 的自持有 `SourceArtifact`。重新核验 prepared manifest 及源码/头文件
摘要后，它为实际 TMR `CoreTaskArgs` 生成校验函数。使用 A5 TMR 编排头文件包含它，
并在打包或提交同一组绑定前调用其导出符号。生成过程不导入可选编译器，也不捕获
任何实际 tensor 地址。每次调用均须重新执行校验，包括命中产物缓存时。

它复用 TMR 对参数数量、已有输出存储、rank/dtype、静态和共享维度、正步长、offset
约束、存储边界及算术溢出的检查。CANNBotDSL 对齐检查作用于首个元素地址
（`buffer.addr + start_offset * element_bytes`），至少满足元素的自然对齐要求。
`c_pointer` bridge 保留独立的分配基地址对齐规则。

对每个非空 tensor，校验器按 stride 排序各轴、忽略长度为 1 的轴，并要求每次跨步
越过此前各轴覆盖的跨度。这能证明带 padding 和轴置换的布局不重叠；无法通过该保守
检查证明的交错布局会被拒绝。不同参数的字节包围区间只有在两者均不写入时才允许
重叠。空 view 不访问字节，但仍要求 stride、offset 合法，指针可表示且满足对齐。
这些检查在 release 构建中仍然生效。

生成校验器前会检查 TMR 元数据表示范围。`INDEX` 使用 runtime 的 `INT64` tensor
标签；E4M3FN 和 E8M0 使用各自独立的 FP8 标签。E5M2 因 TMR 缺少对应标签而被拒绝。
不支持 FP8 runtime scalar，也不支持 FP16/BF16 runtime scalar。

通过校验器**不代表已允许设备执行**：字节级不重叠无法证明任务间的 64 字节缓存行
隔离。资源所有权、栈/加载校验与任务完成保证需要使用上述共享 runtime bridge；
JIT 集成也执行同样的检查。

### CANNBotDSL 跨调用缓存行冲突

`pypto.backend.cannbotdsl_abi.build_conflict_checker(first, second)` 生成包含两侧绑定
校验器的自持有 `conflict_check.hpp`。两个 `PreparedKernel` 可以有不同的签名、dtype
和访问效果。两侧 manifest 必须声明 64 字节 `serialize_conflicting_cache_lines` GM
隔离策略；缺失或未知策略会被拒绝。可选字段 `within_group` 必须为
`kernel_author_must_ensure`，表示协作 kernel 组内的同步仍由 kernel 作者保证。
导出符号接受两个 `CoreTaskArgs`，返回这对调用
是否需要串行化。

无论是否已经发现冲突，返回前都会完整校验两侧调用。它根据实际分配地址、元素
offset、shape、stride 和元素宽度计算各访问 tensor 的保守字节包围区间，再比较包含
末端的缓存行编号，避免在地址空间顶部向上取整溢出。空 tensor 和 `Access.NONE`
不产生访问。允许 read/read 共享；只要共享缓存行且至少一侧写入，就返回 `true`。
带 stride 的 view 中的空隙也保守地计入范围。

例如，两个单元素 FP32 输出 view 分别位于 `0x2000` 和 `0x2004`，虽然字节不重叠，
但同属 `0x2000` 缓存行，因此返回 `true`。第二个 view 移到 `0x2040` 且其他访问独立
时返回 `false`。一侧输出与另一侧输入共享缓存行也要求串行化。指针 offset 在计算
缓存行之前应用。

须比较所有可能并发的调用对，发生冲突时等待前一调用完成。绑定和存储必须保持有效
直至执行完成。返回 `false` 仅证明这一对调用没有 GM 冲突。批量辅助层将冲突转化为
TMR 依赖。普通 JIT 要求视图占据完整缓存行，使用等待任务完成的数据依赖。

### CANNBotDSL 有序批量提交

`pypto.backend.cannbotdsl_submit.build_ordered_submitter(prepared)` 接受非空的
prepared kernel tuple，在 `SourceArtifact.entry` 指定的位置生成自持有头文件。
文件名包含批次身份，避免不同批次互相覆盖；相同的支持头文件可以共享。生成函数接受
`std::array<CoreTaskArgs*, N>` 和同步回调
`(size_t index, CoreTaskArgs& args) -> TaskId`，按批次顺序返回提交得到的 ID。
回调必须提交对应位置的 prepared kernel，同步消费传入的参数和依赖，并返回新任务
ID。辅助层不负责加载 kernel 或授权执行；回调所接入的 runtime 必须先满足这些要求。

第一次回调之前，辅助层验证所有参数及已有依赖、检查所有调用对并分配依赖存储。
每个有冲突的先前调用都贡献 `DEP_WAIT`，包括非相邻调用。不相交和 read/read
共享不增加依赖。已有依赖的 flags（包括 `DEP_RETAIN`）保持有效；匹配到已有边时
补充 `DEP_WAIT`，不会移除 retain。输出分别位于缓存行 A、B、A 的批次只增加
第一项到第三项的顺序约束，中间项仍可独立执行。

辅助层临时替换各 `CoreTaskArgs` 的依赖数组并禁用提前调度。每次回调之后恢复原有
依赖指针、flags 和提前调度设置，异常展开时也恢复。回调不得保留临时指针或修改
批次绑定。提交失败、无效或重复任务 ID 会阻止后续提交；已经提交的任务无法回滚，
因此回调失败不代表批次原子失败。

消费者提交前，生产者必须在同一有效 TMR scope 内保持可引用。绑定和存储须保持有效
直到执行完成。每批重新计算冲突，单独为其他并发调用建立顺序或隔离。直接运行时路径
结合使用该辅助层、经过检查的降低和编译。

## 请求与编译结果

`KernelRequest` 包含有序 `ParameterSpec`、编译期常量、`CompileTarget` 和有效选项。
`TensorSpec` 记录 dtype、shape、layout、stride、offset 和对齐。维度可以是非负整数或请求内的符号名。
stride 和 offset 以元素为单位；空 stride 元组表示未约束，不代表连续。`offset=None` 表示运行期绑定。
scalar 必须声明 `DataType`；TaskId 不是设备 scalar 参数。

记录使用冻结 dataclass 和不可变 tuple/frozenset。校验器拒绝嵌套可变值、重复名称和非有限常量。
声明为 tuple 的字段必须使用实际 tuple，包括 ABI 参数、tensor 维度、结果绑定和 include 路径；
不可变集合不能替代有序 tuple。常量和选项条目也必须使用 `(name, value)` tuple；
capability 集合仍使用无序 frozenset。
容器成员和标量元数据也必须符合声明类型。仅 `SourceFile.content` 接受 bytes；
格式错误的元数据会在语义校验或摘要序列化前触发 `ContractError`。
规范化签名不能携带 `SpecializeContext`、AST、Python 源码表达式或本次调用的数据地址。

`ExternalKernelProvider.prepare(kernel, request)` 接受 provider 持有的不透明引用，返回 `PreparedKernel`：

| 字段 | 约定 |
| ---- | ---- |
| `request` | 原始规范化输入，包含目标、工具链和选项 |
| `contract` | 逻辑参数、效果、公开返回、写回和别名许可 |
| `artifact` | 持有的源码/头文件字节、bundle 相对路径、SHA-256、入口、符号及有序 include 路径 |
| `native_abi` | 独立版本化的物理参数表示 |
| `execution` | 核成员、lane、启动要求及完成保证 |
| `identity` | provider/adapter 版本、源码依赖摘要及完整性承诺 |

每个 `SourceFile.content` 持有不可变 `bytes`，生命周期与 bundle 一致。Provider 在返回前对所有
源码/头文件生成字节快照，因此即使 provider 临时目录已删除或缓存租约已释放，
`RuntimeBridge.lower()` 仍可使用 `PreparedKernel`。`ExternalTask.source` 同样使用这一自包含表示
保存 bridge 生成的源码。

`validate_prepared` 检查每份内容是否与其 SHA-256 一致。顶层 `artifact_manifest.json` 名称由现有
artifact store 保留，不得用于 payload 或目录。Bridge 将已校验字节写入私有目录，并在磁盘上检查
路径/符号链接边界。持久化发布、恢复和租约仍复用 `ArtifactStore`；bundle 不是另一套缓存。
文件路径不能是其他文件的祖先路径：同时包含 `include` 和 `include/header.h` 的 bundle 会被拒绝，
与文件枚举顺序无关。
include 目录及其所有祖先路径也不能与 bundle 中的文件重合；include 目录可以包含普通 bundle 头文件。

## 公开返回与写回

每个 tensor 参数必须有且只有一个 `TensorEffect`。每个被写参数必须有一个 `WritebackBinding`，
与 Python 函数是否返回该参数无关。`ReturnBinding` 独立描述每个公开 tensor 返回；独立的 provider 契约允许重复或只读参数别名；JIT extern 声明要求按规范顺序返回可写张量。
v1 返回与完整的实参 view 共享存储，不一定对应完整底层分配。新分配、设备 scalar 返回以及任意返回 view
表达式不属于 v1 支持范围。

```python
from pypto.jit.external.contracts import (
    Access, Coverage, KernelContract, ParameterSpec, ReturnBinding,
    TensorEffect, TensorSpec, WritebackBinding,
)
from pypto.jit.external.normalization import plan_call
from pypto.pypto_core import DataType

parameters = tuple(
    ParameterSpec(name, TensorSpec((32,), DataType.FP32))
    for name in ("x", "state", "out")
)
contract = KernelContract(
    parameters,
    (
        TensorEffect(0, Access.READ),
        TensorEffect(1, Access.READ_WRITE, Coverage.PARTIAL),
        TensorEffect(2, Access.WRITE, Coverage.FULL),
    ),
    public_returns=(ReturnBinding(1), ReturnBinding(2)),
    writebacks=(WritebackBinding(1), WritebackBinding(2)),
)
plan = plan_call(contract)
assert plan.result_parameters == (1, 2)
assert plan.public_slots == (0, 1)
assert plan.writeback_slots == ((1, 0), (2, 1))
```

对公开调用 `state, result = stage(x, state, out)`，内部调用返回更新后的 `state` 和 `out`。
调用方可使用任一返回值。
JIT 在解析与 SSA 转换前，将外部调用的公开返回值和隐藏 tensor 写回分别投影到
现有 IR。公开返回为 void 的调用仍捕获内部更新；inline 和存储分析传播共享存储的
写入，同时保留 helper 局部名称重绑定的语义。循环与分支中的调用留在原来的执行位置，
零次循环和未执行分支不会调用 kernel。视图参数仅求值一次。投影须在运行 pass 前落实为 IR，
因为 `NormalizeReturnOrder` 可能改变结果槽位的编号。

内部 `SpecializeContext.external_contract` 接收已绑定 extern 声明的已准备契约。
契约的公开返回参数映射必须与声明一致：调用方元数据在此交接之前已推导，
不一致的映射会被拒绝，避免后续函数使用过期的结果元数据。
非 void 的 JIT extern 声明先返回全部 InOut 张量，再返回全部 Out 张量。写回结果保留对应实参的描述符，
包括通过局部别名读取的动态维度。void 声明可以仅在内部传递写回结果。

外部调用须为独立语句，或赋值/return 的完整右值。嵌套表达式、条件、循环迭代器和
上下文管理器头部中的外部调用会报明确错误，应先将调用结果绑定到局部变量。

## 调用点签名特化

含 extern 的调用图按 constexpr 值、tensor shape/dtype/layout 和 scalar dtype
特化依赖及普通 helper。等价签名复用生成函数，不同签名生成不同函数。动态维度按
相等关系规范化，不依赖符号拼写或采样边界；缩短视图的独立运行时维度保持独立。
省略布局与显式 `ND` 保持区分：前者可继承下游声明，后者优先于下游声明。
局部分配保留已知布局，包括显式或默认的 `ND`。
裸 `pl.Scalar` helper/extern 参数从调用点继承类型，显式 scalar 注解保留声明类型。
字面量、显式类型的 `pl.const`、算术、cast、维度读取及局部 scalar 参数遵循 parser 的 scalar 类型提升规则。
分支合流仅在两条路径类型一致时保留 scalar 类型。
传入采样参数时也会携带声明的 scalar dtype；scalar 值不会拆分缓存。
缺失或不支持的外部参数注解会在诊断中指出函数和参数名称。
函数和调用索引限定在单次请求内，每个调用者变体执行一次元数据遍历，支持直接传入
组合的 slice/reshape 表达式，避免为每个调用点重新遍历前缀。
inline helper 直接返回 extern 调用时，保留与先绑定局部变量再返回相同的结果元数据。
直接视图参数的返回别名保留元数据，可继续传给后续 JIT 函数。同一未改变的运行时
长度用于多个切片时共享 extent 符号；scalar 重绑定和不确定的控制流合流使该相等关系失效。

IR 声明根据可写张量参数推导返回别名。非 void 声明先返回全部 InOut 张量，再返回全部 Out 张量，每个位置的 dtype 和形状须匹配。
参见[已有 extern 返回声明](04-external-kernels.md)。

## 部分写入、view 与别名

| 情况 | v1 规则 |
| ---- | ------- |
| 只读或无访问 | 保守映射为 `In`，不因未使用而消除依赖 |
| 仅写且完整覆盖实参 | `Out`，仍接受现有调用方向推导 |
| 读写、部分或未知覆盖 | `InOut`，保留传入依赖 |
| 部分/未知写入且不保证保留未覆盖字节 | 拒绝 |
| 完整写入 view | 不能推导为完整写入根分配 |
| 不同参数重叠，且至少一个被写 | 必须有显式 `AliasPermission` 和 bridge 支持 |
| 没有许可且重叠未知 | 调用前证明或检查不重叠，否则拒绝 |

缺失/未知访问效果会被拒绝；已知写入但覆盖范围未知可以保守处理。别名许可保证 kernel 内部的安全性，
不能仅靠任务调度顺序代替。对 provider 契约，静态可识别的同根别名和视图在缺少 `AliasPermission` 时会被拒绝，
但同一父视图坐标系中具有常量区间且可证明互不重叠的一维切片可以通过。未知坐标、
启用 clamp 的切片、不同父视图以及 reshape 改变的坐标系仍保守处理。
这包括 tuple/list 解包产生的别名、不可变 tuple 绑定的常量索引投影，
以及使用关键字传入源张量的视图。
重绑定更新别名来源；不确定的控制流合流丢弃静态证明。该检查不能证明不同输入缓冲区
或跨 helper 的参数互不重叠，运行时 bridge 仍须在每次调用（包括缓存命中）检查这些
情况。既有 extern 保留原有别名策略。

不能把 `ReturnedParamIndices == None` 当作新分配的证据。完整参数返回分析会在改变 view 时停止；
存储区域分析回答的是另一个问题。必须保留 view 的 shape、stride 和 offset。
零次循环和未执行的分支保留传入存储及依赖。

## 原生 ABI 与执行

`NativeABI` 指定 bridge 理解的布局名称和版本，参数元组按**物理顺序**排列。
每个 `ABIParameter` 包含逻辑参数索引、值种类、字节大小、字节对齐、可选 tensor 轴和元素/字节单位。
scalar 按位复制，不做数值转换。descriptor 内部布局由 ABI 名称/版本定义；名称有效不代表 bridge 支持它。
`ABIValue.DATA_POINTER` 指向分配基址。被访问张量的运行期绑定或符号偏移需要显式 `OFFSET` 字段。
`ABIValue.VIEW_POINTER` 指向视图首元素。桥接已应用偏移，因此始终禁止额外的 `OFFSET` 字段。
两类指针指向的张量只要被访问，符号维度就需要对应轴的 `DIMENSION` 字段，
未约束或符号步长需要对应轴的 `STRIDE` 字段。
固定整数约束可在 provider 编译时使用。受支持的 descriptor ABI 在 descriptor 中携带这些信息；
未使用的指针（`Access.NONE`）不需要 view 元数据槽位。

`ExecutionRequirements` 声明 AIC/AIV 成员和 AIV lane 数。独立 AIV 使用一个 lane，MIX 可以使用一个或两个。
全核驻留要求同步启动；全核 MIX 要求两个 AIV lane。逻辑启动上下文必须显式声明，不能用物理核号替代。

v1 仅支持 `ENTRY_RETURN` 完成保证：入口返回时所有工作已完成，写入已可见。
bridge 必须在 runtime 标记任务完成前插入所需等待和 cache 操作。不支持的异步完成方式应明确拒绝。

`validate_target` 检查编译目标、ABI 名称/版本以及语义和执行能力。从实际效果和启动字段推导的要求，
不能通过省略 capability 标签隐藏。它不证明每次调用的别名、维度、对齐和驻留情况；bridge 仍须检查。
runtime target 字段与 provider 记录采用相同的严格类型校验。支持的 ABI 条目必须是 frozenset 中的
`(str, int)` tuple，名称非空且版本为正整数；不能利用 Python 数值相等规则将 bool 或 float 当作
有效 ABI 版本。runtime 名称和版本也必须非空。

## TMR c_pointer 桥接

`pypto.backend.tmr_bridge.TMRBridge` 将 `c_pointer` ABI v1 转为 A5/CCEC 的 TMR
任务入口。目标使用 `RuntimeTarget(runtime="tmr", version="1", ...)`；版本是内部
runtime 接口版本，不是 runtime 软件包版本。Provider 提供可包含的、返回 `void` 的
设备函数，不能提供 host launch stub；桥接器不导入可选 DSL。

原生参数可按任意物理顺序排列；TMR 仍先传 tensor、再传 scalar。Scalar 按位传递，
C++ 类型须匹配声明。维度、stride 和 offset 使用 1/2/4/8 字节无符号整数，并按
声明转换元素/字节单位。数据指针指向分配基址，原生函数恰好应用一次显式传入或
编译期固定的 offset。Tensor 对齐约束作用于该分配基址，与 offset 无关；
不要求计算后的视图地址满足相同对齐。编译检查参数数量、类型、大小和对齐。

`lower()` 返回拥有源码字节的任务及独立 host 检查器。
`with materialize(task) as native:` 建立私有源码租约；
`native.configure_context(context)` 校验请求，并给既有 extern 特化附加源码、include、
契约及检查器。保持租约直到既有 runtime 完成源码编译/发布。AIC/AIV、mixed Group
和向量 lane 数来自执行契约。CANNBotDSL 支持上文的直接 runtime 和自动 JIT 发现路径。

每次调用都在实际参数打包后、提交前检查 rank/dtype、固定及共享维度、正 stride、
offset、对齐、存储/地址边界和原生元数据位宽，支持普通调用、显式 submit 及参数重排的
SPMD/Group。写入参数未获许可的重叠按保守字节区间拒绝；支持不相交的兄弟视图及
显式别名许可。产物缓存命中仍保留检查。调用原生函数前先关闭 atomic 模式，再保存
CTRL，确保恢复控制状态不会重新启用继承的 atomic 模式；并在 AIC
上清除继承的 HF32 模式；AIV 保留该控制位。设备入口返回前排空流水线、回写缓存并执行
DDR 屏障，然后恢复控制状态并关闭 atomic 模式。

此 `c_pointer` 路径拒绝 `VIEW_POINTER` 和 descriptor ABI。PyPTO Pro 与 CANNBotDSL 各自使用专用桥接。
其他明确拒绝的情况包括非 ND 布局、1–5 之外的 rank、FP16/BF16 scalar、其他
架构/runtime、逻辑 launch context、同步/全驻留启动、runtime 新分配的输出槽及
录制 Graph 的重放。输出须在提交前已有存储。CPU 测试用固定 runtime 头文件编译并
执行参数转换和检查；mock 完成指令仅验证顺序。设备可见性须通过设备执行验证。

## 原始设备镜像入口

A2/A3 和 A5 上的 AIC 和 AIV 执行链接后 ELF 的 `.text` 字节。
`kernel_entry` 必须位于非空、可执行 `.text` 段的偏移零处。
PyPTO 使用 `-ffunction-sections` 编译真机调用方，让入口函数独占一个输入段。
它通过 `-T` 将 Simpler SDK 提供的链接脚本传给 `ld.lld`。脚本将
`.text.kernel_entry` 放在输出段 `.text` 中所有其他代码之前。
`-e kernel_entry` 设置 ELF 入口地址。对于大型映像，单靠符号排序可能会让
其他代码排在入口之前。

PyPTO 在 `compile_incore` 返回前校验链接后的 AI Core ELF，也会在提取代码
或发布缓存前再次校验源码旁缓存的 ELF。非零入口偏移会报错，并给出入口地址、
`.text` 地址和偏移。CPU 模拟器共享库通过符号解析 `kernel_entry`，跳过此检查。

普通 extern 校验不会施加 VPTO helper 对其他分配段的禁令，例如 AscendC 的 block-local
存储段。Helper 构建仍执行 VPTO 的附加自包含镜像校验。

可变二进制缓存使用 schema 4，缓存键包含运行时版本。单芯片和分布式父子级的
`BINARY_READY` 清单均要求 schema 5。Simpler #3848 移除了 URMA 工作区槽位，
导致 A2/A3 TMR 的 `GlobalContext.l2_cache_offset` 字段位置发生变化。
按旧布局编译的内核执行 BYPASS 加载时可能读错偏移量。所有旧版预构建产物均需从源码重新构建。

对于 A2/A3 TMR，每个芯片清单还会记录 `dma_workspace.h` 和 `intrinsic.h` 的摘要。
加载时，PyPTO 在构造任何 callable 前将所有芯片的摘要与已安装的 Simpler 头文件逐一比对。
即使构建时没有 Git 版本标记，独立分布式导出也会执行此检查。
这两个头文件中的任一个发生变化时，都需要重新构建相关预编译产物。

对于 HBG，每个芯片清单都会记录 `orch_ops.h` 的摘要。Simpler #3660 要求编排库
导出 `framework_check_orch_abi`，且 `OrchOps` 表与运行时匹配。即使清单使用
schema 5，若摘要缺失或不一致，也需要从源码重新构建 HBG 产物。

Simpler #3949 将 A5 的 SDMA 从固定 48 通道布局改为每个 AIV 一个队列。
在 A5 真机的 TMR 和 HBG 上，每个使用 SDMA 工作区的芯片都会将从 `pto_isa.pin`
解析出的版本号纳入摘要。由于 PyPTO 无法推断外部内核是否使用该工作区，含外部
内核的芯片也执行此检查。版本变化后需重建受影响的产物。未记录内核来源的旧版
独立导出产物也需要匹配版本摘要。仅含非 SDMA 生成内核的芯片和 A5 模拟器产物
沿用原有的头文件检查。

硬件内核保留链接后的 ELF，Simpler 每次加载时从 `sh_addralign` 读取
`.text` 的对齐要求。即使代码字节相同，两个内核的对齐要求也可能不同。模拟器内核
仍保留共享库。旧版缓存标记会使缓存和 sidecar 失效。

## 版本与缓存身份

未知 schema 版本和必需能力触发 `ContractError`。原生 ABI 版本独立于契约和 host runtime ABI。
新增语义必须显式检查能力，不能根据 provider 名称推断。

`preparation_key` 覆盖规范化签名、常量/选项、目标/工具链、provider/adapter 版本以及源码依赖摘要。
命名常量和选项的顺序不影响身份；物理参数顺序和 include 搜索顺序影响身份。
依赖身份不完整时返回 `None`，要求重新 prepare。`prepared_digest` 对已校验结果生成摘要，包含效果、ABI 和执行要求。
下游可执行产物 key 还须包含 bridge 版本、runtime 和有效构建选项。锁、发布和生命周期复用 `ArtifactStore`。

启用持久化 JIT 时，使用 `CacheConfig(True, cache_dir)` 并确保工具链身份可识别。
关闭 `save_kernels` 并保持 `save_kernels_dir` 未设置。显式指定输出目录或转储 pass
会强制重新生成。命中 GENERATED 时恢复打包的源码。
首次 `load()` 可将其晋级为 BINARY_READY。清空进程内对象后，若命中 READY，
`load()` 直接从二进制恢复可调用对象。两种命中均可出现 `program is None`。
通过 [JIT 缓存计数器](../10-jit-cache.md) 区分 `generated_hits`、`ready_hits`、
`generation_builds`、`binary_builds` 和导出器活动。

## 常见诊断与检查边界

| 症状 | 检查位置与原因 | 处理方法 |
| ---- | -------------- | -------- |
| 缓存行不完整或对齐错误 | JIT 准备时检查静态大小，提交时检查动态连续块、步长和所有首元素地址 | 首地址按 64 字节对齐。连续块须占据完整缓存行，块间距须为 64 字节的倍数 |
| 重叠或别名许可错误 | 规范化阶段检查已知别名。CANNBotDSL 参数区间相交且至少一个写入时，主机校验器拒绝提交 | 为输入输出提供互不重叠的区域，回放时也须满足 |
| 无法校验原生 tensor，或 Graph 内存在条件或重复调用 | HBG 无法将操作数或控制流映射到录制边界 | 在边界传入最终视图和标量参数。将分支和循环移到 Graph 外，仅使用一个静态 block |
| 要求未配置的 kernel | 发现阶段收到已配置的主机启动对象 | 按名称调用原始 `@cb.kernel` 对象 |
| text-only ELF 或栈检查失败 | CCEC 准入发现入口无效、多余的已分配数据、重定位，或栈证据缺失、用量非零 | 链接时把 `kernel_entry` 放在首位，消除不支持的段和寄存器溢出，重新生成静态零栈报告 |
| 缺少导出统计或绕过准备缓存 | 可选包缺少 `device_export_cache_info` 或导出缓存已禁用 | 使用 `cannbot-dsl >= 0.8.5`。检查 `CANNBOTDSL_EXPORT_CACHE_DISABLE`、`CANNBOTDSL_CACHE_MEM_DISABLE` 和导出缓存的条目数及字节数上限 |
| 预构建 schema 不受支持或 `binary_policy` 不一致 | READY 读取器要求 schema 5 且每个 kernel 的策略与配置一致 | 使用当前工具链从源码重建。修改版本号无法更新已编译的偏移量或恢复 ELF 对齐元数据 |

## 验证证据与限制

| `tests/ut/` 下的测试 | 验证内容 |
| -------------------- | -------- |
| `jit/test_external_contract.py` | 不可变请求、访问效果、结果、ABI 单位、能力及源码完整性 |
| `jit/test_external_registry.py` | 惰性发现、歧义、生命周期、并发捕获和 builder 隔离 |
| `jit/test_external_normalization.py` | 内联别名、控制流、部分写入、视图和调用点签名 |
| `jit/test_external_ir_semantics.py` | IR 往返转换、pass、隐藏更新和各拓扑下视图到根张量的依赖 |
| `jit/test_external_preparation_cache.py` | PREPARED 复用、失效、并发写入、损坏与绕过 |
| `jit/test_pypto_pro_provider.py` | 自动发现、v1 导出、视图指针、标量打包、发布与 JIT 特化 |
| `jit/test_cannbotdsl_provider.py` | 导出校验、描述符打包、绑定检查、冲突排序和 MIX 完成协议 |
| `jit/test_provider_jit_binding.py` | 模拟与真实 provider 的共享一致性测试、Graph 检查、GENERATED 复用和模拟 READY 晋级 |
| `jit/test_extern_kernel.py` | C++ 声明、源码和头文件身份、返回契约及旧钩子 |
| `codegen/test_external_runtime_bridge.py` | 使用固定版本的 TMR 头文件验证生成的 `c_pointer` wrapper 和主机检查 |
| `runtime/test_prebuilt_artifact.py` | manifest 校验、旧 schema 拒绝和 ELF 对齐保留 |

[PyPTO Pro 系统测试](../../../../tests/st/runtime/external_kernel/test_pypto_pro.py)
需要 `pypto_pro.interop`，在 A5 HBG 上检查数值结果与 `deps.json` 依赖边。
当 CANNBotDSL 支持导出时，还会检查三个前端组成的调用链。

[A5 系统测试](../../../../tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py)
需要固定版本的 Simpler 包、CANN 工具链及 CANNBotDSL 公开导出接口。
`--platform=a5 --codegen-only` 编译设备和编排二进制并加载可调用对象，无需启动 NPU。
持久化测试需要 `cannbot-dsl >= 0.8.5`，检查 TMR 和 HBG 的 READY 命中、构建计数保持不变及 `a5-text-only` 策略。

在 A5 上去掉 `--codegen-only`，可检查重复执行的直接调用与 JIT AIC/AIV/MIX 链、
Graph 回放、输入变化及 NaN 填充的输出。缓存测试精确比较冷构建和恢复后的结果，
并检查 HBG 重新加载后是否拒绝未对齐的 BF16 视图。这些用例不覆盖组内 Cube 到向量核的
缓冲区交接。缓存计数器反映省去了哪些工作。验证设备可见性须上机执行，评估延迟须实际计时。
