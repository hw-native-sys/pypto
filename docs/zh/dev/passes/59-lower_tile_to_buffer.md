# LowerTileToBuffer Pass

在最终设备表示边界，将完成存储规划的 Tile SSA 转换成显式 Buffer 操作。
PTO codegen 直接接收分配句柄和目标操作数。

## 默认整函数选择

`enable_buffer_ir` 保持 bool 接口，默认 `True`。正常流水线在 `InitMemRef` 之后、
`MaterializeSemanticAliases` 之前执行 `SelectBufferIRFunctions`，将选择记录为函数
属性 `buffer_ir_selected`。存储改写后不重新选择。仅选中的函数执行 Buffer 特有存储
合法化、存储验证和最终转换；其他函数保留 Tile。代码生成按最终函数 stage 分发，
同一 orchestration 可调用两种表示，Submit 返回值、task ID 和依赖保持原有语义。
最终结构、SSA、类型和调用验证仍覆盖整个程序。选中后出现编译、验证或执行错误
直接报告，不捕获错误后重新编译 Tile。

默认支持 a2/a3 上 PYPTO、DSA_RP、PTOAS 规划器的静态物理形状二维稠密 Vec 和普通 cube kernel。
物理行须按 32 字节对齐；valid 可以是物理 shape 内的静态部分矩形或已支持的运行时矩形。
逐元素运算的 Tile 输入与目标必须具有一致的物理 shape 和 valid 范围；仅 valid 相同不足以入选。

带显式 `shapes` 操作数的 store 保持 Tile IR。默认 Buffer store 配方仅接受三个操作数的形式；
选择阶段在存储规划前排除显式分区形式，避免在最终 lowering 阶段失败。

| 算子 | 元素类型 |
| ---- | -------- |
| 普通紧密 ND GM load/store | FP16、BF16、FP32、INT32 |
| add、mul | FP16、FP32、INT32 |
| sub、div、maximum、minimum、abs、exp、sqrt、neg、relu、log、recip | FP32 |
| adds、subs、muls、divs、maximums、minimums、lrelu、full | FP32 |
| row_max、row_sum、row_min、row_prod | FP32，正静态 valid |
| row_expand_add/sub/mul/div/max/min | FP32，正静态 valid，连续列向量 |
| col_sum/max/min/prod | FP32，正静态 valid，顺序归约 |
| col_expand_add/sub/mul/div/max/min | FP32，正静态 valid，单行载体 |
| transpose | FP32，full-valid 稠密二维矩阵 |

标量参数遵循已有 scalar ABI，元素标量在 lowering 中显式转换。
`full` 后接 store 的无 load kernel 也可入选。BF16 传输不包含 BF16 算术或填充。
`recip` 的独立目的地由存储合法化和验证保证；精度属性保留原生既有策略。
GM 返回别名必须解析到参数，其类型（包括 TensorView 元数据）须与声明的返回类型一致；
返回视图不匹配的 kernel 保持 Tile。

带有显式 `shapes=` 分区的 store 也保留在 Tile IR。Buffer store 配方目前根据源的
有效形状（valid shape）推导分区，不携带独立的分区操作数，即使目的地是二维张量也是如此。

FP32 行配方支持 allocation-backed 的稠密矩阵和正静态 valid。归约写入列优先
`[R,1]` 目的地，物理行数须为 8 的倍数。广播读取该列向量，保留矩阵的物理形状和
有效矩形。scratch 是显式的 full-valid FP32 Tile，物理形状须覆盖源；规划时保留为
显式操作数，Buffer IR 声明其写效果。归约的源、scratch 和目的地须互不重叠。广播可以精确复用
矩阵输入，但不能复用列向量。地址复用时列向量保留带类型描述符，不被解释成行优先窗口。

列向量仅用作片上归约和广播操作数。直接从 GM 加载列向量或将其写入 GM 的内核
保留在 Tile IR，等待列向量传输 recipe 的验证；普通稠密传输 recipe 不覆盖跨步列。

支持完整的 `row_max -> row_expand_sub -> exp -> row_sum -> row_expand_div` softmax
链。包含运行时/空 valid 状态、窗口操作数、其他 dtype 或其他归约操作的行配方 kernel
继续 Tile。空归约轴不沿用逐元素操作的无数据路径语义。
`row_expand_add` 使用双输入的连续列向量形式；带可选 scratch 或行优先打包载体的形式仍走 Tile。

列配方沿第一维归约，生成行优先 `[1,C]` 目的地，再将该单行广播到矩阵。
例如 `col_sum(source)` 接 `col_expand_add(source, row)` 会降低为
`buffer.col_sum(source, row)` 和 `buffer.col_expand_add(source, row, destination)`。
物理列按 32 字节对齐，载体保留源的物理列数和有效列数。归约输出须与源分离；
广播可精确复用矩阵，但不能覆盖载体。这些形式要求稠密 FP32 分配和正静态 valid。
带可选 scratch 的二叉树 `col_sum`、窗口操作数、动态或空有效域及其他 dtype 仍走 Tile。

稠密 FP32 `transpose` 复用 `FlattenTileNdTo2D` 已创建的 scratch。
Lowering 去除逻辑轴参数，生成 `buffer.transpose(source, scratch, destination)`。
各描述符均为 full-valid 行优先形式，物理行按 32 字节对齐；目的地交换源的两个维度，
scratch 的形状必须与源完全一致。scratch 为只写，三个操作数的存储均须互不重叠。
跨步窗口、部分或动态 valid 及其他 dtype 继续 Tile。两条路径共用 `pto.ttrans` 指令名和
操作数格式化器，Buffer codegen 不再分配或推导 scratch 容量。

cast/compare/select 链也支持正静态 valid 和 allocation-backed 稠密操作数。
`cast` 支持 FP16→FP32 和 FP32→FP16，舍入模式为 `none`/`rint`，饱和模式为 off；
A2/A3 上两个方向的源和目的地都必须互不重叠。其他 dtype 对、模式和显式 cast scratch 保留 Tile。

`cmp`/`cmps` 支持 FP32 和六种比较模式。UINT8 谓词每个值占一位，低位在前：
物理列数为 `round_up(ceil(C / 8), 32)`，有效列数为 `ceil(valid_C / 8)`，
行数与值相同；掩码和值的布局分别验证。`sel`/`sels` 读取该掩码和匹配的 FP32 值。
A2/A3 的 scratch 为 full-valid UINT32 `[1,16]`（`sel`）或 FP32 `[1,C]`（`sels`）。
scratch 的写效果和不重叠约束显式表达；目的地可精确复用值输入，但必须与掩码和 scratch 分离。
无符号谓词/工作空间描述符不开放无符号 GM 传输或算术。运行时/空 valid 和窗口操作数尚未开放。
Torch 回放显式打包/解包谓词字节，并在共享存储时保留 UINT32 scratch 的物理字宽。

索引形式 `gather` 支持完整有效的稠密 FP16/FP32/INT32 源、INT32 索引和与索引形状一致的
显式 INT32 工作空间；结果采用索引形状和源 dtype。索引为物理元素的展平偏移，非负且不越界
是调用方前置条件，Torch 回放会检查。工作空间可写，必须与源、索引和结果分离；结果也不得
与任何输入重叠。

索引形式 `scatter` 支持 FP32 数据与 INT32 索引，两者的物理形状和正静态有效范围必须
一致，可使用部分有效的源矩形。目的地必须完整有效，且与源、索引分离。原生指令先清零整个
目的地，再按行优先顺序写入；重复索引保留最后一次写入。因此默认选择仅接受同一循环区域内
新建且只被该 scatter 消费的 `full(0)` 目的地。非零初值、仍存活的旧别名和窗口操作数保留
Tile IR。保留原目标值由已有的零初值 scatter、写入掩码比较及 select 链明确表达，emitter
不重建该逻辑。mask/字节偏移 gather、mask scatter 及其他多结果算子尚未纳入本批次。

结构化 If/For/While 可携带 Tile、标量和同一 GM 参数的别名。
分支两臂的 GM 结果必须解析到同一参数；循环回边必须保持初始 GM 别名。
For 要求 INDEX 归纳变量和可证明为正的常量步长。动态/负步长、变化的 GM 别名、
区域内提前 return、无符号标量算术和 device helper 仍不在默认范围内。
Tile carry 的复制在 lowering 前规划；标量 yield 同时赋值，Torch 调试也保留交换语义。
block/subblock 查询使用已有 Buffer 配方。

具有静态或运行时偏移的 Vec slice（包括嵌套 slice）保持父视图的行距。reshape 和 reinterpret 保持物理字节数不变，
要求源行距稠密，单行源也须满足此要求。Vec assemble 要求目标不是窗口，且源与目标行距相同。发生源/目标重叠时，
在规划前显式复制完整的带类型父视图，再重建源窗口；精确原位写入或已证明不相交的静态字节范围不需要快照。
不相交证明使用继承的行距，并包含行间空隙，与验证器的保守存储范围一致。
它通过共享分配的起点和字节偏移识别连续 assemble 的结果，保留重叠源快照所需的逻辑父视图。
算术目标不能复用正在读取的窗口所属存储组。符号累计偏移在各 slice 定义点绑定一次，
重建快照时复用；静态子窗口不能让动态父窗口的存储范围重新变得精确。
动态边界仍是调用者前置条件。向量基址须按 32 字节对齐，例如 FP32 的列偏移
`block * 8` 可以保持对齐。选择器根据标量 SSA 算术与继承的行距证明每个 slice 和
assemble 目标的对齐，包括带显式 valid shape 的 slice。无法证明对齐时保留 Tile IR；
更早的 slice 规范化 pass 可以在选择前物化普通 slice。

静态稠密 Vec reshape 支持同一已规划分配的多个视图。
静态非负 MemRef 偏移必须按 32 字节对齐。lowering 验证分配容量及窗口边界；
选中的非法窗口直接报错，不回退到 Tile IR。

普通 cube 路径为 GM -> Mat -> Left/Right -> Acc -> GM，支持 `move`、`extract`、
`transpose_view`、`matmul` 和 `matmul_acc`。FP16/BF16/FP32 输入以 FP32 累加，
INT8 输入以 INT32 累加。常量或运行时 `init_cond` 选择初始化或累加写入。
较宽的 Acc valid 区域通过同一存储上的乘积视图写入。矩阵区域 carry 必须保持
同一存储别名；任意矩阵 carry 复制、MX、缩放/量化写回和其他 workspace
操作仍不在默认范围。Torch 调试模拟分形布局及共享的已寻址矩阵存储，保留
转置重标记和乘积视图；部分有效乘积之外仅完整未触及的 Acc box 保证保留。

在 A2/A3 上使用 PyPTO 或 DSA_RP 分配内存时，只有一个普通无切分 Cube 到 Vector FIFO
的组可以为两个设备端同时选择 Buffer IR。pop 从已初始化的本地预留区借用存储；
free 将 FIFO 信用归还给生产者。
传输沿用已有 GM 工作区和管道初始化。部分有效载荷（空重放通道除外）、切分传输、
带类型转换的尾处理和 PTOAS 内存规划仍使整个组使用 Tile。每次 pop 及其释放必须位于
同一直线控制流区域内。若借用跨越循环或条件分支，两个端点均保留 Tile。这也包括降低阶段
为运行时有效范围生成的条件分支。对借用视图设置有效形状，或将借用的 tile 用作 assemble 的目标时，整个组也保留在 Tile。

均匀的 `pl.MemRef(slots=N)` 可降为一次 `buffer.alloc_multi` 分配。每次使用通过
`buffer.slot(group, index)` 选择完整槽位，例如 `i % 3` 保留在原循环内。
PYPTO 和 DSA_RP 保留规划的基址，PTOAS 接收无地址的区域。所有槽位须具有相同的描述符和
静态有效范围，单槽大小须满足目标对齐要求。循环内多个槽位同时存活、槽位局部视图或
通过循环传递槽位句柄的 kernel 保留 Tile 表示。
对于显式地址的多槽区域，同一内存空间中各分配的大小必须保证任意放置顺序下基址均满足原生对齐要求。
对于源或结果使用动态槽位的 `tile.gather_compare`，显式地址规划器保留 Tile 表示，
因为存储验证器需要同时使用的操作数具有可确定的地址范围。

A5 在默认流水线保持 Tile，待取得运行时验收后再开放。
其他 reduction、运行时 offset 的 relabel、窗口区域 carry、非连续 relabel、行距不兼容或目标为窗口的
assemble、helper ABI 以及支持的 Cube→Vector FIFO 以外的跨核资源（包括拆分传输、Vector→Cube 传输和带类型转换的尾处理）在正常流水线保持 Tile。同一符号分配需要多个不同形状或
类型的窗口父视图时也保持 Tile；对已 relabel 的窗口再 slice 同样尚未开放。已有生产配方可通过显式底层 pass 流水线开发和测试，
配方存在本身不代表默认支持。

```text
默认 / True: load -> add -> mul -> store  => Buffer
默认 / True: 带显式 scratch 的 FP32 softmax => Buffer
默认 / True: load -> col_sum -> store     => Tile（整个 kernel）
False:       所有 kernel                 => Tile
```

用 `PassContext([], enable_buffer_ir=False)` 选择旧路径。JIT 缓存包含 bool 与 Buffer
语义版本；嵌套 dump/profiling 上下文、预编译 worker 和调试重编译保持有效开关值。

## 共享原生发射

Tile 与 Buffer 适配层分别解析操作数，再使用
`pto_ops_detail::FormatInsOutsClause` 格式化显式 SSA/类型对。格式化器保留
目的地顺序，把转换/比较属性放在 `ins` 内；`FormatPrecisionAttribute` 把
精度选择属性放在 `outs` 后。两个格式化器都不查找存储、不构造视图、不分配
scratch，也不改变操作数类型。仍需这些决策的 Tile callback 在调用格式化器
之前完成处理；Buffer 路径接收的操作数已经显式化。

`GetPtoNativeOpSpec` 向 Tile 注册和 Buffer 配方提供共用的逐元素、轴计算和转置
指令名，以及精度属性名。这是发射元数据，不是支持能力注册表：目标、dtype、布局、
别名和默认选择条件仍由各路径检查。增加原生名称不会开放新的 Buffer 形态。
其他算子族继续使用现有专用发射器。

## 运行时 valid 的默认选择

默认支持 Vec load/store、结果被赋值的 `set_validshape`（包括窗口），以及上表中
形状相同的逐元素配方。独立 setter 语句继续 Tile，因为转换需要显式逻辑结果。
算术输入与结果的 valid 表达式须结构相等；两个 descriptor 维度都是 `-1`
不代表实际运行时值相等。

每个数据消费者都会恢复其 allocation-backed 操作数的逻辑有效尺寸（valid extents）。
因此 setter 在相同存储上创建新值后，旧 SSA 值仍保留原有效矩形；元数据状态不跨分支
或循环缓存。窗口 setter 从原始父来源与偏移重建独立视图，既不修改原视图，也不重复
累加偏移。经过 relabel 的窗口 setter 继续 Tile。

结构化 If/For/While 支持 allocation-backed 的运行时 valid Tile carry，前提是入口、
yield 与结果的 valid 表达式保持相同。变化的有效尺寸通过普通 scalar SSA 传递：
选择或携带尺寸，在使用点对规范存储应用 `set_validshape`。标量交换同时生效，
零次循环保留初始标量状态。DSL 拒绝将 Tile 重赋值为不同 valid-shape 类型；转换
不创建 Buffer-valued phi，也不导出分支局部视图。窗口 Tile carry、嵌套动态 valid
窗口及动态 valid 的 relabel/assemble 仍不在默认选择范围内。

原生标量交换依赖当前固定的 PTOAS 版本保持循环 yield 的并行拷贝（parallel-copy）语义。
见 [PTOAS #1622](https://github.com/hw-native-sys/PTOAS/issues/1622)。
验收会执行生成的 kernel；仅有正确的 Buffer IR 和成功的 native 编译，仍不足以
证明数值正确性。

例如 `narrowed = pl.tile.set_validshape(loaded, 16, cols)` 可以先被 store，再读取
`loaded`；第二次读取恢复 `loaded` 原来的有效矩形。对于窗口，后续 setter 可以在
同一物理窗口内扩大有效区，但新增可读数据必须已在此前初始化。

可变 allocation 使用双轴动态 descriptor，窗口保留逐轴静态/动态 descriptor。
PYPTO 仅允许动态 allocation 与兼容的、覆盖完整容量的 typed root 合并。
独立 allocation 的生命周期结束后，仍可复用其物理地址。

有效长度允许零：allocation metadata 仍更新，但 load/store/算术仅在两轴 valid
均为正时执行。动态 valid 的 subview 在受 guard 保护的消费点物化，因此空路径
不会构造空 native subview。常量空操作在创建 Buffer 调用前消除。view 不逃逸出
分支，也不产生 Buffer-valued phi。扩大 valid 不初始化数据；非零动态长度仍须
满足物理窗口边界，读取区域须已初始化。

`tests/st/runtime/ops/test_buffer_views.py::test_default_dynamic_buffer_windows`
通过公开默认 JIT 入口覆盖三种 planner，在同一编译产物内改变偏移与空/部分/完整
有效区，检查未写区 sentinel 及实际执行的 Buffer/native 产物。
`test_default_dynamic_buffer_state` 进一步覆盖旧别名、窗口 setter、分支汇合、
For/While carry 和变化的标量 valid 状态，包括零次迭代及同时交换，覆盖
FP16/FP32/INT32 和三种 planner。

## 位置与 API

迁移期间，在同一个上下文中创建并运行默认流水线：

```python
from pypto import passes
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

with passes.PassContext([], enable_buffer_ir=True):
    manager = PassManager(OptimizationStrategy.Default)
    lowered = manager.run_passes(program)
```

`LowerTileToBuffer` 位于 `MaterializeValidShapeSymbols` 之后。
存储修复和 `VerifyTileStorage` 位于地址分配之前。PYPTO 与 DSA_RP 提供最终有效字节地址，
PTOAS 提供不带地址的分配身份。即使关闭自动验证，本 pass 也会重新检查存储闭合性。
地址规划器还会检查有效地址区间的重叠。

自定义流水线满足相同的存储、SSA、返回值规范化及设备/编排分离约束后，
可调用 `passes.lower_tile_to_buffer()`。还必须满足 `NoNestedCalls`：在此边界之前执行
`FlattenCallExpr`。该 pass 产生 `BufferIR` 属性，
并使描述 Tile 存储的属性失效。

在 A2/A3 上，自定义流水线可转换仅含预取与排空阶段的直线软件流水。
使用 PYPTO 规划器，在 `enable_buffer_ir=False` 和 `enable_software_pipeline=True`
的 Tile 流水线中完成内存复用与地址分配。退出该上下文，再进入使用 PYPTO 规划器且
设置 `enable_buffer_ir=True`、`enable_software_pipeline=False` 的上下文。
对已分配地址的程序依次运行 `passes.verify_tile_storage()`、
`passes.verify_tile_storage(allocated=True)` 和 `passes.lower_tile_to_buffer()`。
每个软件流水区域都需要按顺序使用 `tile.load` 和 `tile.create` 绑定同一组常量槽位，
并保留一个备用槽位。Buffer 转换保留分配基地址，每个区域仅生成一个 `buffer.alloc_multi`。
预取、原地操作和排空复用同一个槽位句柄。

显式转换会拒绝带标记的稳态循环以及在同一循环内同时存活的多个槽位。
转换还会检查整个函数的控制流，即使在调度区域之外也一样。只要函数中出现任何
`if` 或 `while`，无论条件是否为常量，转换都会失败。如果 `for` 循环的起点、终点
或步长不是常量，转换也会失败。公开的软件流水选项仍选择 Tile，`PassContext` 仍拒绝同时启用两个选项。

## 表示示例

以下记法简写了描述符和标量元组：

```text
# Planned Tile input: lhs, rhs and total carry MemRef storage windows.
lhs = tile.load(A, (0, 0), (16, 32))
rhs = tile.load(B, (0, 0), (16, 32))
total = tile.add(lhs, rhs)
result = tile.store(total, (0, 0), Out)
return result

# Buffer output: allocs occur at the original allocation definitions.
# Each descriptor is Buffer[[16, 32], FP32, Vec].
a_buf = buffer.alloc((), address_a)
b_buf = buffer.alloc((), address_b)
r_buf = buffer.alloc((), address_r)
buffer.load(A, (0, 0), (16, 32), a_buf)
buffer.load(B, (0, 0), (16, 32), b_buf)
buffer.add(a_buf, b_buf, r_buf)
buffer.store(r_buf, (0, 0), (16, 32), Out)
return Out
```

规划器可能已经复用某个分配；示例为便于理解展示三个独立窗口。
PTOAS 省略 `buffer.alloc` 的第二个操作数。地址规划器只传入一次最终有效地址。
写入目标的 Buffer 操作返回 `VoidType`；分配操作返回句柄。

## 转换契约

索引遍历从 Tile 变量收集已规划的 MemRef。生产者调用仍保留逻辑推导类型，
不会建立额外的分配身份。第二次遍历将 Tile 使用替换为 Buffer 句柄，并改写支持的调用。
映射仅存在于 pass 内部，输出 IR 不携带转换旁表。

已有存储定义决定分配位置。对于所有引用均位于同一区域的无地址 PTOAS 累加器，
转换会将描述符声明放在首次引用处，保留生产者的局部生命周期，而不是跨循环回边延长它。
跨区域共享或由循环携带的存储仍保留在原始支配位置。
转换不新增临时空间、不分配地址、不插入隐式传输。
完全相同的自复制会被移除。Tensor 返回别名规范化为已有 GM 参数，
同时保留参数方向和编排 ABI。

转换后的 `InCore`、`AIC`、`AIV` 函数标记为 `FunctionIRStage.Buffer`，编排函数保持原样。
pass 验证输出并保持幂等；转换失败不会修改输入程序。此边界之后不应运行功能式 Tile pass。

合成分配的原始位置未知时，继承已索引 Tile 句柄的源码位置，使原生分配诊断能够定位用户源码。

## 已规划的存储视图

`tile.alloc` 的字节容量始终是分配大小的依据。当同一个根服务多个静态描述符或较小窗口时，
转换声明一个有效范围完整的 `UINT8[capacity / 32, 32]` Buffer，再创建显式
`buffer.subview` 和 `buffer.reshape` 别名。相同的描述符与窗口组合共享一个 SSA 句柄，
即使输入是不同的 Tile 变量。唯一描述符覆盖整个分配时，仍直接使用带类型的分配形式。

```text
# Planned allocation: capacity 4096, effective base address 8192.
# A dense FP32[16,32] member starts at effective address 8256.
root = buffer.alloc((), 8192) : Buffer[[128,32], UINT8, Vec]
window = buffer.subview(root, (2,0)) : Buffer[[64,32], UINT8, Vec]
value = buffer.reshape(window) : Buffer[[16,32], FP32, Vec]
```

每个别名定义放在原始分配旁边，只读取描述符元数据，不读取或复制数据。
发射器按这些已确定的原生形式逐条输出，不恢复分配大小、不选择视图指令，也不增加存储。
逻辑 `tile.reshape` 在检查类型和存储窗口保持不变后消失，其结果由索引中的带类型别名提供。

对于分配地址的规划器，必须有一个 MemRef 大小等于分配容量的成员确定最终基地址。
只有内部窗口时拒绝转换，因为它们的最小地址不能证明分配从哪里开始；
后续显式分配事实表示可解除这个限制。PTOAS 使用符号原点零。
所有视图必须位于原始容量内，字节偏移、字节大小和物理行均须静态且按 32 字节对齐。
分配处仍不支持分形布局的视图和可变视图元数据；带步长的窗口在使用处定义（见下文）。

覆盖完整容量且需要窗口父视图的成员使用该父视图的带类型分配，其他解释通过 reshape 获得。
静态 valid 矩形使用独立的零偏移子视图，因此不带地址的 PTOAS 存储也能保留部分有效的 assemble
目标，无须第二次分配。

## 窗口：slice 与 assemble {#windows-slice-and-assemble}

`tile.slice` 是源在（可能为运行时的）偏移处的窗口，保持源的行距。它的偏移只在 slice 所在位置
可用，因此窗口在那里定义，而不是在分配处；对窗口的重新标注是在同一位置对它的 `buffer.reshape`。
`tile.assemble` 原地写入：把源拷贝进结果存储上的一个窗口；如果规划器给目标和结果分配了不同存储，
先把目标拷贝到结果。

```text
# window = tile.slice(whole, [16, 32], [row, 32]); placed = tile.assemble(canvas, doubled, [16, 0])
window = buffer.subview(whole_buffer, (row, 32), (16, 32)) : Buffer[[16,32], FP32, Vec]
buffer.add(window, window, doubled_buffer)
placed_window = buffer.subview(canvas_buffer, (16, 0), (16, 32)) : Buffer[[16,32], FP32, Vec]
buffer.copy(doubled_buffer, placed_window)
```

每个 lowering 生成的窗口都带 valid 元组，PTOAS 据此确定原生每一维的类型。
常量 valid extent 必须为正且位于窗口范围内；valid extent 为零的 slice 和 assemble 窗口会被拒绝。
PTOAS 无法合法化对字节根重新标注结果的 subview。因此覆盖完整容量的窗口父视图保留带类型的根；
其他共享已寻址存储中的窗口父视图在其规划地址上使用别名分配。
源本身就是 assemble 目标窗口时，数据已原地写好，不需要拷贝。跨内存空间的 assemble（fix-pipe 的
Acc 到 Mat 形式）和降秩 slice 在对应配方完成前会被拒绝。

`BufferIR` 证明每个窗口在被读取期间与写入的目标不重叠。运行时偏移的窗口只能按整个源窗口定位；
带地址的规划器把这类目标放在该范围的一部分上时，lowering 会失败，而不是假定运行时偏移能避开它。
共享分配约束会在 PYPTO 和 DSA_RP 中阻止窗口算术发生这种复用，也覆盖显式底层流水线中的运行时偏移。

## 运行时 valid extent {#runtime-valid-extents}

Assemble 扩大有效区域时，保留原目标数据的复制会通过与原有效矩形匹配的视图写入。
子视图的字面量有效范围必须与结果的对应静态维度一致；动态结果维度必须使用非常量范围。

非常量的 valid extent（或 lane-1 的 `[0, 0]` 哨兵）会让描述符的两个维度都变为动态，
因为原生元数据更新总是同时写两维。分配以物理大小作为初始值，定义此类 tile 的每个操作先用
`buffer.set_validshape` 声明自己产生的 extent；`tile.set_validshape` 直接更新共享的句柄。
指向同一存储窗口、仅 valid extent 不同的 tile 共用一个动态句柄。窗口则在其 subview 中逐维保持
静态或动态，因为视图从不接受元数据更新。动态 tile 必须拥有自己的分配，不能共享字节视图根。

当算术操作组合具有不同有效范围描述符的窗口句柄和分配句柄时，零偏移子视图会为输入和目标
提供一致的逐维描述符。Assemble 的复制源也使用同样的转换。这些视图保留原有存储并使用当前
显式有效范围，不增加数据复制，也不更新窗口的元数据。

```text
# loaded = tile.load(x, [0, 0], [16, 64], [16, cols]); doubled = tile.add(loaded, loaded)
buffer.set_validshape(loaded_buffer, (16, cols))
buffer.load(x, (0, 0), (16, cols), loaded_buffer)
buffer.set_validshape(doubled_buffer, (16, cols))
buffer.add(loaded_buffer, loaded_buffer, doubled_buffer)
```

## 矩阵存储与 cube 转换 {#matrix-storage-and-cube-recipes}

Mat、Left、Right 和 Acc Tile 在 `BufferType` 中保留已确定的分形布局（`blayout`、
`slayout`、`fractal`、`compact`）。它们的物理范围已经是完整的分形块，而分形窗口没有
行主序的字节视图，因此这些空间不使用 `UINT8[N,32]` 根。带地址的规划器已经确定了每个
窗口，所以每个不同窗口都成为位于其最终有效地址的独立 `buffer.alloc`；同一地址上的两个
描述符正是按规划器的放置互为别名。PTOAS 分配没有地址，因此每个分配只承载一个窗口；
对该窗口的等大小重新标注成为 `buffer.reshape` 别名。

```text
# x = a @ b; y = x + a @ b; store y  (FP16 操作数，FP32 累加器)
a_mat = buffer.alloc((), 0)      : Buffer[[64,64], FP16, Mat, NZ]
b_mat = buffer.alloc((), 8192)   : Buffer[[64,64], FP16, Mat, NZ]
a_l0  = buffer.alloc((), 0)      : Buffer[[64,64], FP16, Left]
b_l0  = buffer.alloc((), 0)      : Buffer[[64,64], FP16, Right, ZN]
acc   = buffer.alloc((), 0)      : Buffer[[64,64], FP32, Acc, fractal=1024]
buffer.load(A, (0,0), (64,64), a_mat)
buffer.load(B, (0,0), (64,64), b_mat)
buffer.copy(a_mat, a_l0)
buffer.copy(b_mat, b_l0)
buffer.matmul(a_l0, b_l0, acc)
buffer.matmul_acc(a_l0, b_l0, acc)
buffer.store(acc, (0,0), (64,64), Out)
```

从 Mat 出发的 `tile.move` 转为 `buffer.copy`，`tile.extract` 转为 `buffer.extract`，
`tile.matmul` 转为 `buffer.matmul`。`tile.matmul_acc` 必须已经是原地累加（累加器与结果
共享存储），转为 `buffer.matmul_acc`。其可选的 `init_cond` 决定写入形式：字面量直接选择
一个调用，运行时条件则变成显式 `if`，两个分支分别是 `buffer.matmul` 和
`buffer.matmul_acc`。累加器的 valid 矩形比乘积更宽时，通过同一存储上与乘积同形的视图写入
（带地址时是另一个 alloc，PTOAS 下是 `buffer.reshape`），因为 PTOAS 要求原生 matmul 目标与乘积一致。
这与旧发射器的原生写入相同：乘积之外的完整分形块保持原数据，被部分覆盖的块其余部分不保留。
`tile.transpose_view` 不需要调用：存储索引阶段已经声明了重新标注的
窗口。Acc store 只使用 fix-pipe 不带 scale 的转换；`pre_quant`/`pre_relu`、原子与分阶段
store 以及 cache 策略 load 在对应传输配方完成前仍显式报错。

流水线阶段归属属性只约束存储规划，而规划结果已经记录在 MemRef 中。本 pass 会丢弃该属性
（地址规划更早地去掉它；PTOAS 下它会保留到这里）。其他调用属性仍需显式的转换契约。

## 分支

存储合法化已经为每个 Tile 分支结果选择规范目标窗口，并在各分支体内放置必要的传输。
最终转换移除这些 Tile 结果和 yield 操作数，保留标量结果的相对顺序，
因此原生 `scf.if` 只携带真实的标量 SSA 值。

```text
# Input: (chosen_tile, selected_offset) = if flag:
#          then yield (product, 16); else yield (input_tile, 0)
# Storage legalization gives chosen_tile a canonical destination.
selected_offset = if flag:
    buffer.mul(a_buf, b_buf, destination)
    yield 16
else:
    buffer.copy(a_buf, destination)
    yield 0
buffer.store(destination, (selected_offset, 0), (16, 32), Out)
```

若两个分支体的 GM 结果都解析到同一个已有参数，该结果会被移除，后续使用直接引用该参数。
不同 GM 别名需要单独的动态 GM 转换支持，当前会显式报错。
分布式 Tensor 分支结果也在此边界显式拒绝，即使两个分支体别名指向同一个参数；
它们需要单独的转换支持。
嵌套分支使用具有作用域的 yield 上下文；转换不会为修复区域而新增分配或复制。
分支与 yield 的源码注释会保留。

## 循环

For 和 While 转换在确认 Tile 初始值、iter_args、结果和回边 yield 引用同一个合法化存储后，
移除这些 Tile 循环状态。入口复制已经放在循环前，因此零次迭代仍保留初始值。
交换与扇出所需的快照是循环体内普通的 Buffer 写入；最终转换不会新增临时存储或复制。

原生控制流仅保留标量 iter_args，并保持它们原有的相对顺序。
While 条件引用重写后的标量绑定。若 GM 初始值和回边都解析到同一个参数，GM 循环状态会被移除；
变化的 GM 选择需要单独的转换支持，当前会显式报错。
嵌套循环和分支分别使用独立的 yield 上下文；每个初始值仅在绑定处遍历一次，
避免沿外层循环状态链重复遍历。
与分支结果一样，分布式 Tensor 循环状态在此边界显式拒绝，
直到其区域结果和设备 ABI 转换得到支持。
二进制往返在解码 While 条件前恢复循环状态的定义，
使条件和循环体中的共享引用都指向相同的循环状态。

```text
# Tile carries (left, row, right, column) become two scalar carries.
(row_result, column_result) = for i in range(count), (row=0, column=0):
    buffer.copy(right_buf, scratch_right)
    buffer.copy(left_buf, scratch_left)
    buffer.copy(scratch_right, left_buf)
    buffer.copy(scratch_left, right_buf)
    yield (row + 1, column + 2)
buffer.store(left_buf, (row_result, column_result), (16, 32), Out)
```

标量 SPMD 查询 `tile.get_block_idx`、`tile.get_block_num` 和
`tile.get_subblock_idx` 转换为对应的内部 `buffer.*` 查询，返回 INDEX 值且没有内存效果。
原生发射读取既有运行时传入的 kernel ABI 参数。查询保持为直接 SSA 赋值；
源程序的嵌套调用由此前的 `FlattenCallExpr` 展开。

## 首批支持的转换

当前转换支持直线程序、分支和循环、二维稠密 Vec FP16/BF16/FP32/INT32 Tile、显式存储视图、使用处窗口、静态或运行时有效范围、
普通紧密排列的 ND GM Tensor 以及默认加载/存储策略，另外还有上文的 cube 路径：Mat load、
Mat 到 Left/Right 的拷贝与 extract、matmul/matmul_acc 以及 Acc store。
它转换分配、create、load、store、move、已经合法化的别名及[带类型的逐元素配方](../ir/05-operators.md#typed-buffer-elementwise-recipes)。
标量输入在 lowering 中显式转换为目标 dtype；发射器直接消费这些类型。
`tile.full` 的形状和 dtype 由目标描述符表示，不会重复作为指令属性发射。
GM load/store 保留匹配的元素类型，不插入转换。`add`/`mul` 支持 FP16/FP32/INT32；
BF16 传输支持不代表算术支持。

辅助函数调用、其他布局和其他操作转换由后续迁移切片补齐。
显式底层转换对未支持形式报错；正常流水线将未支持的完整 kernel 保留为 Tile。

二进制序列化保留显式表示和函数阶段。当前 Python 诊断打印器不支持 Buffer DSL 解析往返。

## 测试

`tests/ut/ir/transforms/test_lower_tile_to_buffer.py` 通过公开前端运行三种规划器的完整流水线，
检查显式分配和目标写入、转换的不可变性与幂等性、二进制持久化，并使用原生 PTOAS 编译输出。

`tests/ut/ir/transforms/test_lower_buffer_views.py` 检查分配容量、非零窗口偏移、
重复视图身份、无法证明地址时的诊断、二进制持久化，以及两个目标和三个规划器的原生编译。
它还转换静态和运行时 slice、assemble，以及来自 `tile.load` 与 `tile.set_validshape` 的运行时
valid extent，包括带地址规划器下运行时窗口部分重叠时的失败关闭。

`tests/ut/ir/transforms/test_lower_buffer_matrix.py` 针对 FP16、BF16、FP32 和 INT8 操作数
转换显式及自动分块的 cube 内核，覆盖三种 `init_cond` 形式和转置操作数，并在三种规划器、
两个目标上原生编译生成的 PTO。

数值系统测试应在公开 `@pl.jit` 入口上使用 `st.case(kernel, inputs=..., golden=...)`（配合按参数名索引的
`inputs={"a": ...}` 零分配描述符 `st.randn` / `st.zeros` 或延迟回调 `inputs=lambda: {"a": ...}`）声明纯工作负载与期望结果，并通过测试函数、测试类或
`pytest.param(..., marks=...)` 上的 `@pytest.mark.compile(enable_buffer_ir=True, memory_planner=...)`
配置编译选项（`enable_buffer_ir` 默认为 `True`）。
测试框架 (Harness) 会在内联及预编译工作线程内部应用该标记；仅在测试线程外层设置
`PassContext` 不会配置工作线程。启用的 case 使用独立缓存键。框架检查编译产生的最终
设备函数阶段，并将转换后程序保存为原生构件旁的 `buffer_ir.msgpack`。

`tests/st/runtime/ops/test_buffer_ir.py` 为三种规划器提供带编排的
load/add/mul/store 数值测试，以及精确比较的 cube 用例：FP16/BF16/INT8 的 matmul 加
matmul_acc、带运行时 `init_cond` 的 K 循环、自动分块的 BF16 matmul 以及 `b_trans` matmul。
窗口和 valid extent 用例覆盖切列后 assemble 到新 tile、运行时行 slice，以及来自 `tile.load` 和
`tile.set_validshape` 的运行时 valid 列，每个构件运行四组运行时值。只运行这个目标文件：

```bash
source .claude/skills/testing/load-env.sh
python -m pytest tests/st/runtime/ops/test_buffer_ir.py --platform=a2a3 --device=0 \
    --precompile-workers "$PYPTO_TEST_JOBS" --save-kernels -v
```

预编译模式还会检查实际执行构件所保存的 Buffer 程序和 PTO 源码。
`--codegen-only` 可用于编译检查，但不构成数值验证证据。
框架测试无需设备即可覆盖内联及工作线程中的选项传递。

`tests/st/runtime/control_flow/test_buffer_ir.py` 为每种规划器增加分支、For、While、
嵌套循环和扇出数值测试。编排层从配置 Tensor 读取计数和条件，传给已编译的设备内核，
因此一个构件可执行多条运行时路径。For 和 While 覆盖 0、1、2、3 次迭代、两个分支方向、
奇偶次数交换、交错标量偏移以及同一 GM 的循环状态。独立输出区间保留未写入的哨兵值，
另一个输出保留循环后的原始输入。非对称最终表达式能够发现可交换求和掩盖的交换错误。
嵌套用例包含外层或内层零次迭代；扇出用例检查两个目标读取同一来源。

在提供 task-submit 设备队列的主机上，只运行该有限矩阵：

```bash
source .claude/skills/testing/load-env.sh
python -m pytest tests/st/runtime/control_flow/test_buffer_ir.py --platform=a2a3 \
    --precompile-workers "$PYPTO_TEST_JOBS" --execute-via-task-submit \
    --execute-batch-size=4 --task-max-time=120 --save-kernels -v
```

队列选择可用设备。其他主机应省略队列选项，并通过 `--device` 选择可用设备。
已保存构件的检查还要求原生循环结果仅包含标量，并包含预期的显式操作；
仅通过原生编译并不能证明数值正确。

## 比较 gather 与有序多结果

A2/A3 默认选择支持完整有效域、稠密 FP16/FP32 源的 `tile.gather_compare`
（EQ 或 GT），以及 INT32 源的 EQ。物理行必须包含整数个 256 字节比较块。
索引与计数均为 INT32，索引目的地必须能容纳源的全部列。动态或空有效域、
窗口操作数、其他比较模式和 A5 继续使用 Tile IR。

每个 tuple 结果须在生产者所在序列中具有唯一的直接投影绑定。两个输出的
生命周期均从调用处开始，包括未读取的输出。Lowering 删除 tuple 并显式
传递两个有序目的地；Buffer emitter 不恢复输出或分配 scratch。

A2/A3 原生工作空间包含掩码、INT32 索引表和转换后的阈值。对于 `[R,C]`
源和元素字节宽度 `E`，掩码行宽为 `M = ceil(C / 256) * 32` 字节，
所需容量为 `round_up(R * (M + 4*C + E), M)`。Tensor lowering 在规划前
分配完整容量。显式 Tile scratch 须为完整有效域、稠密 UINT8 `[1,bytes]`，
容量不少于该值且宽度可被 `M` 整除。容量不足会报错，避免原生代码越界写入。

Buffer IR 将完整工作空间作为写效果操作数，并将其零偏移字节前缀的
`[R,M]` 掩码视图交给原生 TGATHER。掩码与 backing 必须同源同起点。
源、完整工作空间和两个目的地必须互不重叠。仅匹配索引前缀与逻辑计数
具有定义值；索引剩余位置和计数 padding 的内容未定义。

对于 PTOAS 规划器，`InitMemRef` 在存储规划前为存在别名或其他用途的 gather
临时空间建立独立分配。工作空间参数不携带调用者可读取的结果，因此无需拷贝。
仅被 gather 调用用作临时空间的独立 `tile.create` 保留原分配。该处理同时适用于
Tile 回退路径和 Buffer 选择路径，并保留其他原生窗口的父缓冲区。
