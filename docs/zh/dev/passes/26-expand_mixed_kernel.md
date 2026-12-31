# ExpandMixedKernel Pass

将混合 InCore 函数展开为独立的 AIC（Cube）+ AIV（Vector）内核，并包装在 Group 函数中。非混合 InCore 函数的 FunctionType 会被转换为 AIC 或 AIV。

## 显式分片与未拆分通信

mixed 函数级 AUTO 拆半已移除，包括跳过 `LowerAutoVectorSplit` 直接调用本 pass
的情况。请使用 `pl.split_aiv`、显式 shard/gather 和用户编写的每 lane 计算。
普通未拆分 mix 保留全幅隐式跨核通信及 backend 所需的握手重放。

## 概述

在 `OutlineIncoreScopes` 和 `ConvertTensorToTileOps` 之后，InCore 函数可能同时包含 Cube 操作（`tile.matmul`、`tile.gemv` 等）和 Vector 操作（`tile.add`、`tile.exp` 等）。部分操作如 `tile.load`、`tile.store`、`tile.move`、`tile.reshape` 根据其 tile 操作数的 MemorySpace 被分类为 Cube 或 Vector。包含两侧操作的函数是**混合 InCore 函数**。硬件要求 Cube 和 Vector 操作在不同的核心类型上运行，因此该 Pass 将它们拆分为：

- **AIC 函数**（`FunctionType::AIC`）— 仅包含 Cube + 共享操作
- **AIV 函数**（`FunctionType::AIV`）— 仅包含 Vector + 共享操作
- **Group 函数**（`FunctionType::Group`）— 依次调用 AIC 和 AIV，替换原始函数

当已有 Group 函数调用该 InCore 函数时（如来自 `OutlineClusterScopes`），该 Pass 会**就地改写该 Group 函数**以直接调用 AIC + AIV，避免产生冗余的 Group 包装。若 standalone `Spmd` 包装函数调用该 InCore，则该 Pass 会保留 `Spmd` 包装，并在其下方创建新的 `Group` 被调函数，使 launch 语义继续保留在 `FunctionType::Spmd` 上。

对于**非混合 InCore 函数**（纯 Cube 或纯 Vector），该 Pass 将 `FunctionType::InCore` 转换为对应的类型，无需拆分：

- 纯 Cube → `FunctionType::AIC`
- 纯 Vector 或仅包含共享操作 → `FunctionType::AIV`

该 Pass 执行后，程序中不再存在 `FunctionType::InCore` 函数。

在 Ascend950 上，如果 AIC 会消费更新后的 BF16 或 FP32 矩阵，在
`pl.split_aiv(2, mode=pl.SplitMode.NONE)` 区域之前加载的矩阵可以在局部
`pl.assemble` 更新期间驻留 L1。AIC 为 Mat 预留空间并加载初值。两个 AIV
导入同一块预留空间，在需要时将源数据转换为 NZ，再用 `TINSERT` 写入指定窗口。
块内事件依次放行 AIV0 和 AIV1，待两侧写入完成后 AIC 才读取 Mat。窗口外保留原值。
用户只需指定数据依赖和插入偏移。

顺序执行的 `pl.range` 可以跨迭代传递同一个 Mat。用初始切片初始化循环变量，
在每次 split 区域之后用 `pl.yield_` 返回更新后的值。两个核在整个循环中共享同一块
L1 预留空间，每一轮都等待两个 AIV 完成写入。循环执行零次时保留初始矩阵。
Cube 也可以在循环内读取更新后的 Mat。只有本轮读取结束后，两个 AIV 才能在下一轮覆盖相同的行。

例如，两个 AIV 可以各自更新局部矩阵中的 16 行。随后矩阵乘读取全部 48 行，
其中前 16 行保留 `base` 的初值。

```python
with pl.at(level=pl.Level.CORE_GROUP):
    mat = pl.slice(base, [48, 64], [0, 0])
    for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
        row = lane * 16
        patch = pl.slice(post, [16, 64], [row, 0])
        mat = pl.assemble(mat, pl.cast(patch, pl.FP32), [16 + row, 0])
    out[:, :] = pl.matmul(mat, weight, out_dtype=pl.FP32)
```

目标是 ND 张量中完整有效的二维切片，两轴均按 NZ 分块对齐。写入数据与目标类型相同。
非空插入的行偏移可以由 AIV 编号计算，列偏移和有效列数须在编译期确定，
且均为 16 个 BF16 或 8 个 FP32 元素的倍数。每次更新
独占目标，直接写在 split 循环体中，让两个 AIV 都能到达同步点。该核组需要
两个空闲的块内事件 ID。包含跨核 FIFO 或运行时选择事件 ID 的核组需要单独规划
同步。PyPTO 和 DSA-RP 支持共享地址绑定。显式 AIV 函数也支持 BF16 和 FP32
NZ 插入，包括使用 RowPlusOne 布局的源 tile。

### 动态参数类型与返回类型

生成的 AIC、AIV 和 Group 各自拥有独立的参数身份（parameter identity）。
对于 `Tensor[[n, 16]]` 或 `Tensor[[n + 16, 16]]` 这类引用标量参数的类型，
Pass 在克隆函数体之前，将类型中的 `n` 重映射为当前函数的新参数。
所有参数映射会先完整建立，因此即使 IR 签名中的标量参数位于引用它的 Tensor
参数之后，也能正确处理。形状和视图元数据（view metadata）由此与循环携带
变量（loop carry）及其初始值保持一致。

AIV 和 Group 的返回类型分别使用各自的参数映射。生成的 Group 内部调用 AIV
时，调用结果类型使用 Group 的映射，元组结果也遵循相同规则。
外部形状符号保留原有身份；变量打印名称相同并不能证明形状相等。

### 手写 Group 的共享参数 ABI

一次运行时 `MixedKernels` 提交会创建一个协同调度的 AIC/AIV task，其中所有
active lane 共用同一份 `CoreTaskArgs` payload。因此，两个已编译 kernel wrapper
必须按完全相同的 tensors-first 参数布局解包。由 mixed-kernel 拆分器生成的 Group
天然满足这一约束，因为两个成员调用都会转发完整的 Group 签名。

手写 `pl.cluster()` 则可能提交源签名不同的成员，例如
`cube(q, k, v, sink, task)` 与 `vec(out, task)`；outline 后的 Group 会捕获这些值的
并集。本 Pass 会把两个 DSL 成员都归一化为该 Group 签名，并改写两个内层 `Call`
或 `Submit`，使其转发完整参数列表。克隆后的成员仍只用原调用的实参参与计算。

归一化还会使用与内联展开相同的类型绑定规则，将成员形参类型中的动态维度绑定到
改写后的 Group 实参。绑定同时应用于局部别名、循环携带值、表达式类型和声明的返回
类型。例如，成员的工作区 `Tensor[[8, N]]` 接收 Group 的工作区
`Tensor[[8, t + 32]]` 时，克隆后的函数体必须始终使用 `t + 32`，不能在类型中残留
未绑定的成员局部符号 `N`。替换只应用一次，以保留调用者尺寸表达式的原始含义。
扩展参数后的 `Call`/`Submit` 结果及接收结果的别名也使用归一化后的成员返回类型，
并保留 Submit 末尾的 TaskId。

当成员返回形参写回值时，adapter 按 Group 形参顺序返回所有可写张量。例如，
Group 有 `sink: InOut` 和 `out: Out` 时，两个成员都返回 `(sink, out)`。只写
`out` 的成员直接透传 `sink`，无需复制。Group 从下标 1 读取该成员原来的结果，
从下标 2 读取 `Submit` 的任务 ID。Pass 追踪原返回值对应的调用实参，即使多个
张量同型或多个结果互为别名，也能选中正确的返回位置。该映射只在改写期间使用。
无返回值的成员保持原样。

本 Pass 首先保存 producer 每个返回位置及其所属函数中的 SSA 表达式、类型和可选
输出形参绑定。`GroupOutputBindings` 沿 consumer 实参的 SSA 别名和 tuple 投影，
确定它对应哪个 producer 调用的哪个输出，再解析调用点实际传入的存储，将其绑定到
统一的 Group 形参。producer 局部的 SSA 变量不会直接复制到 consumer 函数体。

新计算的 Tensor 结果已由
[`ConvertTensorToTileOps`](13-convert_tensor_to_tile_ops.md) 转为显式 `Out` 形参
和 store。该 Pass 将内部输出存储提升为 Group 形参，由外层调用者分配，即使 Group
不返回它也可以传递。已有完整参数的写回复用原存储。这同样覆盖 `Call`/`Submit`
的乱序 tuple 返回、直接传入的 `pair[i]`，以及局部 tuple 别名或嵌套 tuple 投影。
`pl.no_dep` 使用相同的位置映射。
被调函数的摘要只在一次归一化过程中共享，结束后释放。view 和 slice 不作为完整参数
别名；没有调用者可见输出载体的结果会明确报错，避免生成自由变量（free variable）。
按现有 kernel 返回约定，设备计算的标量结果需要显式 Tensor 输出。

该绑定过程不会插入跨核握手。手写 Group 成员并发执行，仍需由原有同步协议保证
producer 的 store 先于 consumer 的 load。

当两个成员 kernel 都只属于该 Group 时，保留其原函数名。如果任一 kernel 还有其他
调用点，Pass 会生成一对 Group 私有 adapter，并把
`import_peer_buffer(peer_func=...)` 改写为 adapter 的 peer 名称，从而为其他调用者保留
原 ABI。外部源码和 runtime-bound 成员无法安全克隆函数体；若它们的参数布局不同，
Pass 会拒绝该 Group，并要求两个声明使用相同签名。

归一化发生在 `InjectGMPipeBuffer` 之前，因此后端注入的 `__gm_pipe_buffer` 会追加到
已经一致的两个成员签名末尾。该过程不需要 `sync_start`：AIC 与 AIV 是同一个 mixed
task 的 subslot，而 `sync_start` 控制的是多 block SPMD 启动准入。
当 Group 经由外层 `Spmd` wrapper 调用时，编排代码生成会沿完整缓冲区别名链追溯到
wrapper 形参，再排列共享参数 payload。

## 不可切分的转置：已前移，不在本 pass

**交换了切分轴**的 `tile.transpose` 无法被正确切分：每个 lane 的切分数据迁移到了*另一个*
维度，而切分仍按*原*轴减半，结果形状错误并会算错。本 pass 不再上报它——该检查已移到仍然
持有所需上下文的位置：

| 形态 | 上报者 |
| ---- | ------ |
| `pl.split_aiv` 区域 | [`AivSplitValid`](99-verifier.md) 检查 (l)，以 [`LowerAutoVectorSplit`](25-lower_auto_vector_split.md) 兜底 |
| 函数级 `pl.split`（无区域） | `LowerAutoVectorSplit` |

在此上报只会得到更差的诊断：会触发区域情形的那趟遍历是 `AppendConsumed`，而它正是**擦除**
了它本该指名的那个包装，因此既说不出区域的模式，也说不出出错的结果名，更给不出修法。至于
函数级情形，它之所以曾留在这里，只是因为本 pass 能看到**每一个**函数，包括
`LowerAutoVectorSplit` 不予下降的纯向量 `pl.split` 内核；那个 pass 现在会校验它的透传分支，
从而在不依赖迟到诊断的前提下补上这一缺口。

**此处仍保留一条整函数的兜底检查，形式为 `INTERNAL_CHECK_SPAN`。** 下文说明本 pass 可以在
`InferTileMemorySpace` 之后被单独调用，而单独调用**不会**校验 `required` 属性——只有
`PassPipeline` 才会。因此跳过 `LowerAutoVectorSplit` 的调用方会在 `AivSplitLoweredValid`
未成立的情况下到达这里；没有该兜底，内核会被静默展开，随后由 `SplitVectorKernel` 算出错误
形状。它是 internal 而非面向用户的：该失败是「pass 前置条件未满足」，而不是作者能从自己源码
读出的事实，因此消息指出被跳过的步骤，而不给出改写建议。

`split_axis::FindTransposeSplitHazard` 仍是共用的检测器：标记**第一个**在切分轴上非 singleton
的 `tile.transpose` 源（若源在切分轴上是 singleton，则不携带切分数据——即广播 no-op 情形——
保持切分；动态的非 `ConstInt` extent 视为非 singleton，保守标记）。

`SplitRegionConsumer` 擦除包装，并在同一份
消费后的 body 上记录临时放置信息，供 mixed 判定和展开共用。纯 AIV 函数也在此消费区域。
没有区域的函数跳过区域消费及 body 重建。擦除区域的注释移到首条生成语句之前，不修改输入元数据；边界展开为传输操作时也保留注释。

本 pass 要求 `AivSplitLoweredValid`。源阶段严格检查边界操作数内存，lowered 阶段仍对本地定义的值执行此检查。展开时，内联调用与已绑定变量均计入词法放置信息，根据
生产 lane 是否拥有操作数进行检查，因此两侧共享的参数不受其内存注解限制。边界结果
内存仍必须属于消费侧 lane。

CV 边界的跨核心数据传输通过将显式 `tile.move` 操作拆分为 `tpush`/`tpop` 对来处理：

| 方向 | AIC 侧 | AIV 侧 |
| ---- | ------ | ------ |
| Cube→Vector（如 Acc→Vec） | `tpush_to_aiv(source_tile)` | `dest_var = tpop_from_aic()` |
| Vector→Cube（如 Vec→Mat/Left/Right） | `dest_var = tpop_from_aiv()` | `tile.move` 适配 fractal 布局，然后 `tpush_to_aic(adapted_tile)` |

**Fractal TileView 布局**：跨核传输 tile 的 TileView 由 `BuildCrossCoreTransferView` 根据目标内存空间计算，不同后端的映射不同：

Ascend950（a5）——硬件跨核 pipe 直接按 fractal 布局传输数据：

| 方向 | Push/Pop TileView (blayout, slayout) | 名称 |
| ---- | ------------------------------------ | ---- |
| Vec->Left | col_major, row_major | NZ |
| Vec->Right | col_major, row_major | NZ |
| Vec->Mat | 需要显式在move中设置，否则同src | — |
| Mat/Acc->Vec | 需要显式在move中设置，否则同src | — |

`Vec->Right` 在边界上按 NZ 传输，而不是 Right 操作数最终的 ZN：a5 通过
`TINSERT_IMPL<TInsertMode::NZ>` 把 Vec tile 插入 Mat FIFO，因此桥接 tile 必须保持
NZ。ZN 属于 cube 侧在 pop 之后所做的 `Mat → Right` `tile.move`，比本表描述的边界晚
一步——与下面 a2a3 表格中写明的拆分相同。

Ascend910（a2a3）——跨核传输经过 GM → Mat，Mat 仅支持 NZ 布局。因此 Left 和 Right 目标在传输边界统一使用 NZ，最终的 Left/Right 布局由后续 `Mat → Left/Right` `tile.move`（MTE1）处理：

| 方向 | Push/Pop TileView (blayout, slayout) | 名称 |
| ---- | ------------------------------------ | ---- |
| Vec->Left | col_major, row_major | NZ |
| Vec->Right | col_major, row_major | NZ |
| Vec->Mat | 保持原始布局 | — |
| Mat/Acc->Vec | 保持原始布局 | — |

在两种后端上，普通数据的 AIV 推送侧（V→C）都会在 `tpush_to_aic` 前插入一个 `tile.move` 将源 tile 转换为所需的 fractal 布局。`tile.move` 辅助函数（`CreateMove`）在结果类型携带 TileView 时会传播 `blayout`/`slayout` kwargs。Ascend950 MX scale 使用下文单独说明的 row/row carrier。

### 手写 pipe 同样获得该适配

上述规则描述的是边界移动路径，它只能看到本 pass 在展开 InCore 函数时构建的 pipe。完全手写的
pipe（`pl.reserve_buffer`、`pl.{aic,aiv}_initialize_pipe` 与 `pl.tpush_to_aic`）不会经过该
路径。在 `RequiresVtoCFractalAdapt()` 成立的后端上，这样的推送会把裸 ND tile 送进一个被 cube
按 fractal 解释的 FIFO，导致弹出 tile 的每个元素都错位。

`AdaptManualVtoCPush` 负责补上这个缺口。它作为本 pass 的最后一个阶段，遍历本 pass **产出**的
每一个 AIV 函数，包括转成 AIV 的纯向量 InCore 函数，以及 mixed 函数拆出的 AIV 半边。普通数据仍
使用固定的 cube 侧 Mat transfer view。对于 MX，pass 会从 AIV import 解析到 AIC reserve，并按
V2C pipe `id` 及出现顺序配对 push/pop，从实际消费方 `tpop` 契约规划每次传输。peer 缺失、initializer
不唯一、push/pop 数量或 split 不匹配、slot 太小都会直接报错，不会猜测布局。

该改写同时支持 FP8E8M0 MX scale 和普通 data tile，保留原 push 的 kwargs/attrs（包括 `id`），并且
保持幂等：已经处于边界 view 的 push 不会再次改写。只有遇到手写 V→C push 时才查询后端能力。

### store/load 跨核依赖

在支持片上直接 C2V 传输的后端（A5）上，未使用的 FIFO 令牌不能保护独立的 GM 读取：
C2V 等待位于 PIPE_V，而 GM load 位于 MTE2。因此本 Pass 将完整、静态二维的行分区写入阶段
改写为真正的 C2V 数据传输。每个 Acc 分区通过普通跨核 move 的 lowering 生成 push/pop，
默认情况下，本 Pass 随后将各分区组装到私有 Vec 存储。FIFO finalizer 在组装后释放该分区，
分区数量不受环深度限制。

消费者的 load（包括循环或分支内的 load）改为从完整 Vec 快照复制一个窗口。每份副本保留
原 load 的布局与独立存储，原地修改 tile 不会破坏快照。
对于带 padding 的尾块，Pass 只将各维均为正的静态有效区域复制到原物理形状的新 tile 中，
再恢复其有效形状。ND `TINSERT` 会检查源 tile 的两个物理维度。由于 `tile.slice` 在原生
代码中保留快照的物理行列数，只要其中一维超过目标，Pass 就先用 `tile.extract` 将多列窗口
复制到紧凑的独立 tile 中。

从多列快照读取 FP32 `[N, 1]` 时，逐行搬运可能因列偏移导致源地址未对齐，也可能因目标行跨度
只有 4 字节导致写地址未对齐。本 Pass 从对齐的矩阵基址按元素索引 `(row + i) * width + col` 执行
gather。内部的 `tile.gather` 使用 `column_result=True`，让原始 `[N, 1]` 列向量拥有结果存储，
并保留用户显式指定的 `MemRef`。代码生成时，`TGATHER` 通过这块存储的临时 `[1, N]` 视图
连续写入数据，无需额外复制。后续 `pl.set_validshape` 仍可修改列向量的有效形状。
对于只有 `V` 行有效的尾块，本 Pass 在 gather 前将行索引上限设为 `row + V - 1`，
在 gather 后为列向量设置 `valid_shape=[V, 1]`。即使只有一个有效元素，行向量的物理布局
仍满足对齐约束。如果整个矩阵只写一次，且唯一的 load 在顶层紧跟该
store，本 Pass 会在 pop 之前准备索引，直接从接收的 tile 执行 gather，随后释放 FIFO 槽位。
其他情况仍使用私有快照，避免跨循环、分支或另一次传输占用槽位。

动态或空的消费者有效区域需要显式 tile move。生产侧 GM store 保留，以维持调用方可见
的张量写入；消费者的数据完全来自 C2V，不依赖这些 GM store。Pass 不插入流水线 barrier 或
set/wait 指令。

自动改写仅支持未分片的消费者，要求所有生产 store 位于顶层、按完整宽度写入不重叠的行分区，并覆盖静态 ND
FP32/FP16/BF16 张量的全部元素，随后才发生 vector 读取。Atomic、quant、relu store 以及
clamp load 不参与改写。已识别但不满足条件的交换会给出错误，建议使用显式 tile move 或独立任务。
忽略返回值的裸 store 仍计入生产侧内存效果；参与跨核交换时会给出诊断。
Vec 快照必须满足后端常规内存规划容量限制。自动改写拒绝既有 C2V/V2C 端点和跨核 move，
包括通过 yield 或原地别名继续使用的值；它不证明这些 FIFO 的生命周期，也不向其协议增加令牌。
未分片限制同时检查区域展开后函数上的 `split_aiv` 标记。循环和分支中保持分配不变的张量来源
会继续追踪，防止逃逸的生产阶段通过返回别名绕过诊断；这些情况应使用显式 tile move。
窄整数 load/store 坐标会扩展为 INDEX，以满足片上 slice/assemble 的约束；已有的 INT64、UINT64
和 INDEX 保持不变。已识别的 cube 写入/vector 读取交换只要含用户跨核事件，即使写入
阶段本身不满足自动改写条件，也会被拒绝：共享或
复用 event ID 不能证明 GM 可见性，增加 FIFO 还可能与已有等待形成环。此时应使用显式 tile move
或显式 AIC/AIV 内核。store 之前或 load 之后的事件不能豁免交换的诊断；本改写不证明手写
事件是否覆盖该交换。

A2/A3 保持现有 GM-backed pipe 行为：单个生产 store 与同一或嵌套作用域内后续 vector load
之间加入 FIFO 握手。嵌套消费者的等待提到外层循环/分支之前，保证每个生产者只执行一次等待。
本次 A5 改写不为 A2/A3 增加多 store GM 通知，也不增加新的限制。

内核中没有显式管道配置时，Pass 会为跨核传输初始化默认 Tile 管道（`id=0`），并在函数开头插入以下操作。

- 消费侧插入 `system.reserve_buffer(...)`
- 生产侧插入 `system.import_peer_buffer(...)`
- 两侧分别插入 `system.aic_initialize_pipe(...)` / `system.aiv_initialize_pipe(...)`

此外，Pass 还会在每条消费侧 `tpop` 链后插入
`system.tfree_to_aic(...)` / `system.tfree_to_aiv(...)`。

显式配置对整个内核生效。只要任意一端预留或导入管道缓冲区，或调用 `pl.aic_initialize_pipe` 或 `pl.aiv_initialize_pipe`，Pass 就会停止自动配置管道。每条 Tile 管道都需要在第一次传输前完成两端的初始化。GM FIFO 使用自己的 `gm_slot_tensor` 和独立的 ID。

例如，内核已经在 `id=2` 上配置了 GM FIFO，调用 `pl.aiv_shard` 或 `pl.aic_gather` 时仍需使用 `id=0` 的 Tile 管道。请按传输方向预留并导入 Tile 缓冲区，在两端显式初始化 `id=0`，或将 Tile 传输移至单独的内核。如果缺少初始化，`ExpandMixedKernel` 会在首次传输处指出缺少配置的管道 ID。

自动模式下，Pass 从拆分后的函数体推导以下参数。

- `dir_mask`：`C2V=1`、`V2C=2`、双向=`3`
- `id`：自动生成 setup 时省略，因此 PTOAS 使用默认 frontend pipe id `0`
- `slot_size`：所有方向中 tile 字节大小的最大值（`shape * dtype bits / 8`）
- `slot_num`：环形缓冲深度——每个方向默认均为 `2`，且始终显式发射；可按 scope 覆盖（见下文）
- `local_slot_num`：可选的 A2/A3 本地消费者深度；省略时使用 `slot_num`
- `buffer_size`：指定本地深度时为 `slot_size * local_slot_num`，否则为 `slot_size * slot_num`
- 自动缓冲区使用 `<func>_c2v_slot_buffer` 或 `<func>_v2c_slot_buffer`。
- reserve-buffer 的 `base`：插入时统一使用 `AUTO`，随后由 `AllocateMemoryAddr` 解析成显式地址

当默认管道两个方向的 tile 大小不同时，两个方向共用较大的 `slot_size`。较小的 tile 会在槽位中留出未用空间。

### MX scale 的 V2C 传输

在 Ascend950 上，mixed `quant_mx` → `matmul_mx` 路径会把两个结果都经 V2C
传递。FP8E8M0 fractal-32 scale 不再走 NZ TINSERT。完整有效的逻辑 row/row scale 直接推送；逻辑
col/col scale 会在完成 carrier 准备后使用官方零拷贝 `tile.transpose_view`，得到物理 shape 转置后的
row/row carrier。若生产者和消费者的逻辑布局不同，则先用真正的 Vec→Vec `tile.move` 转成消费方布局，
再生成 carrier。

AIC `tpop` 始终保留消费方公开的逻辑 shape、layout 与 `valid_shape`。逻辑 scale 部分有效时，生产侧
发送完整物理 box，使 ND insert 连续且按 32 字节对齐。Pass 会先物化一个私有 Vec carrier，再仅对该
carrier 使用 `tile.set_validshape` 扩大有效范围；这样 slice/reshape view 仍保持合法，原始逻辑 scale
的元数据也不会改变。消费侧仍忽略原始逻辑有效区之外的 padding。完整 carrier 的字节数必须放得进
配对 pipe 的 `slot_size`。

显式 `pl.aic_gather` 使用同一条 MX carrier 路径。类型推导保留 FP8E8M0 的 row/row/32、
col/col/32 scale 布局，以及张量级 `MX_A_ZZ` / `MX_B_NN`，使后续 Mat→LeftScale/RightScale
移动仍能识别 scale 格式。普通 shard/gather tile 继续使用目标内存空间的常规传输布局。

`SplitMode.NONE` 保留逻辑形状。对于完全有效的 scale box，`UP_DOWN` 拼接 MX_A_ZZ 的行带，
`LEFT_RIGHT` 拼接 MX_B_NN 的列带。后者的转置视图会把两端的物理分片轴都转换为 UP_DOWN，
而 Mat pop 保留完整的逻辑 col/col 形状。Carrier 校验将每个生产者与对应的半份逻辑形状比较，
并按两条 lane 的总大小检查槽位。沿 scale group 轴分片和部分有效的分片 scale box 需要额外的
分块布局传输处理，因此会被拒绝。

Gather 得到的 Mat tile 会占用 FIFO 槽位，直到消费者释放它们。若先 gather 全部四个 MX matmul
操作数再消费，需要设置 `pl.cross_core_slot(slot_num=4)`；即使 scale 布局正确，两个槽位仍不够。

### 覆盖槽位数（`slot_num`）

默认槽位数（`cross_core_pipe::kDefaultAutoPipeSlotNum` = 2）可以通过
`pl.cross_core_slot(slot_num=N)` 优化条目按 scope 调整：

```python
# 加深自动插入的环，让 cube 能比 vector 核跑得更超前，
# 代价是消费侧的 buffer 空间。
with pl.spmd(4, optimizations=[pl.cross_core_slot(slot_num=4)]):
    ...

# 也支持 pl.at 形式，并可与彼此独立的 split 模式组合：
with pl.at(level=pl.Level.CORE_GROUP,
           optimizations=[pl.cross_core_slot(slot_num=16)]):
    ...
```

该值作为 `slot_num` scope 属性记录，由 `OutlineIncoreScopes` 传播到被 outline
函数的 `slot_num` 属性，并在此 Pass 读取。它决定传输环和发射的 `initialize_pipe`
的 `slot_num` 属性。未指定本地深度时，它也决定保留 buffer 的大小（`slot_size * slot_num`）。无论 scope 是否覆盖该值，自动 setup **始终**发射该属性：
缺少该子句时 PTOAS 会按 `dir_mask` 自行推导深度（单向 8、双向 4），从而越过按更浅
的环预留的 buffer。只有手写的 `pl.system.{aic,aiv}_initialize_pipe` 仍会走到该回退路径。`slot_num`
必须为正数，且与拆分**正交**——它只决定数据通道的大小，不划分计算。它对 scope 实际
使用的方向都生效（cube->vector、vector->cube 或双向），并适用于任何驱动 pipe 的
scope：完全没有 split 的内核同样会驱动一条（a2a3 上通过双 AIV 派发——见下文）。
仅当被 outline 的 scope 最终没有跨核操作时才会被忽略。

**已废弃：** `pl.split(MODE, slot_num=N)` 仍接受该槽位数，但会发出
`DeprecationWarning`。该写法迫使作者写出并不需要的 split 模式——即
`pl.split(pl.SplitMode.NONE, slot_num=N)` 惯用法——而 `OutlineIncoreScopes`
现在会在任何携带 `pl.split_aiv` 区域的 scope 上拒绝它。请把该值迁移到
`pl.cross_core_slot(slot_num=N)`；打印器已统一输出为该形式。

在 A2/A3 上，可用 `local_slot_num` 缩小片上消费者 FIFO，同时保持 GM 传输环深度：

```python
with pl.spmd(4, optimizations=[pl.cross_core_slot(slot_num=4, local_slot_num=1)]):
    ...
```

两个深度都必须为正整数，且 `local_slot_num <= slot_num`。省略 `local_slot_num`
（或传入 `None`）保留现有空间占用。Outliner 传播两个属性；两端初始化操作发射相同的
显式本地深度，每个片上 reserve 按 `slot_size * local_slot_num` 分配。
GM 分配仍使用 `slot_num`，公共最大 `slot_size` 的计算保持不变。
Pass 会检查最终 FIFO 调度；如果本地深度小于同时保留的消费者 pop 数量，则拒绝编译。
它不会为了适配较小深度而重排消费者。

A5 拒绝显式本地深度，即使其值等于 `slot_num`，因为 PTOAS 的该前端 pipe lowering
不支持此属性。编写可移植源码时应省略它。与 `slot_num` 一样，它对没有自动跨核 pipe
的 scope 不生效。

对于消费侧跨核 tile，该 Pass 还会保证每个 `tile.tpop_*` 都有匹配的
`system.tfree_*`。若现有 `tfree` 明显过早，Pass 会在不重排彼此独立 `tpop`
链的前提下，将它延后到同一个 block 中更靠后的语句之后。若 AIC 侧的
`tile.tpop_from_aiv` 结果还需要做同侧 `tile.move`（例如 Mat -> Left/Right/Bias），
则生成的 `system.tfree_to_aiv(...)` 会改写为释放 canonical 的 popped tile，并可被延后到这条 carrier 链之后。

默认流水线中，AIV 通过函数调用执行 VF。VF 声明记录每个返回 Tile 对应哪个调用实参。
后续 store 通过返回值、元组分量或保持同一槽位的循环结果读取 Tile 时，原始接收槽位都必须保持有效。
没有返回值的 VF 调用也会消费实参。单独对原始 `RegScope` 运行本 pass 时，分析会追踪其中
`reg.store`、`reg.scatter` 等写回操作的别名。每条 pipe 按接收顺序释放槽位，移动用户
显式编写的 `tfree` 时保留其属性。

对于仅包含 Tile 操作的函数，分支或循环若 yield 在本区域接收的 Vec Tile，
会先将 yield 的值或 view 复制到独立存储。顺序为
`tpop` → view/消费者 → `tile.move` → `tfree` → `yield`。
因此槽位释放后分支结果仍然有效，后续 phi 降低无需读取已释放的槽位，
且 `yield` 始终是区域的最后一条语句。
两个后端都只对 Vec 接收值执行这种自动复制。在本区域接收的 Mat Tile
及其 view 若被 yield，会在物化前被拒绝：A2/A3 不支持 Mat-to-Mat `TMOV`，
这里也尚未实现可跨后端使用的 Mat 复制方案。应在定义该接收值的分支或
循环内完成对它的消费，再 yield 结果。

对于包含 VF 调用或原始 `RegScope` 的调用方，在分支或循环体内部创建的接收值不能通过
`yield` 逃逸出该区域；函数也不能返回借用存储，包括在嵌套分支或循环中返回外层
接收值及其写回别名。在终结语句之前释放这样的值会使逃逸的别名失效，必须先物化独立存储
再导出该值。外部接收值可以通过分支或循环结果传递，但每条路径必须保留同一个
槽位，包括零次执行循环的初始值；与其他槽位或独立存储合并会被拒绝。
外层接收值尚未释放时，嵌套区域不能在同一 pipe 上继续接收，否则其 free 会释放
较早的槽位。应在进入嵌套区域前完成外层消费者并释放槽位，或使用另一条 pipe。
嵌套区域也不能释放外层接收值。
这些规则保证编译器层面的生命周期，不构成硬件完成条件的证明：
直接 FIFO VF 捕获仍需验证运行时指针 ABI 和同步后才能开放。

对于 Ascend910（a2a3），该 Pass 也支持**没有函数级 split 模式**的 mixed kernel（`split` 未设置或为
`SplitMode.None`）。此时 Pass 会保留单个 AIV kernel body，并为其打上**双 AIV 派发**标记；后续 lowering
会基于运行时 `subblock_idx` 插入分支：AIV lane 0 执行原始函数体，AIV lane 1 重放跨核握手，并将 tile-producing
replay 路径强制为 `valid_shape=[0, 0]`，同时屏蔽可见的 `tile.store` 写回。这样
`pl.at(level=CORE_GROUP)` 形式的 no-split mixed kernel 也能保持 AIC/AIV
握手对称，同时让第二个同步 lane 避免真实 DMA/计算工作。

此 replay 路径仅适用于**非 `split_aiv`** 的 mixed kernel。携带 `pl.split_aiv` 区域的函数——任意模式，包括任务并行的
`pl.SplitMode.NONE`——会被 [`LowerAutoVectorSplit`](25-lower_auto_vector_split.md)（pass 23）标记 `split_aiv`，因此
[`SplitVectorKernel`](28-split_vector_kernel.md) 会将其走 split 路径（两个 AIV lane 经由 `dual_aiv_dispatch` 派发），
而非上述 lane-0-only 的 replay。对 `NONE` 区域这正是所需：两个 lane 都运行**完整**函数体，处理由 `aiv_id` 分派的
不相交工作——丢弃 lane-1 的 store 会导致误编译。

**前置条件**：

- 输入 IR 必须具有 tile 操作（需先运行 `ConvertTensorToTileOps`）
- 输入 IR 必须已提取 InCore 作用域（需先运行 `OutlineIncoreScopes`）
- Tile 操作必须已展平为 2D（需先运行 `FlattenTileNdTo2D`）
- Tile 内存空间必须已推断（需先运行 `InferTileMemorySpace`）
- 跨核 Fractal TileView 分配在 Ascend950 和 Ascend910 后端均受支持

**使用时机**：在 `InferTileMemorySpace` 之后运行，当 InCore 函数可能同时包含 Cube 和 Vector tile 操作时使用。

> **注意**：该 Pass 已经在默认 tile 优化流水线中启用。调试问题或自定义 PassPipeline 时，也可以通过
> `passes.expand_mixed_kernel()(program)` 显式调用。

## API

| C++ | Python | 级别 |
| --- | ------ | ---- |
| `pass::ExpandMixedKernel()` | `passes.expand_mixed_kernel()` | 程序级 |

**Python 用法**：

```python
from pypto.pypto_core import passes

expand_pass = passes.expand_mixed_kernel()
program_expanded = expand_pass(program)
```

## 算法

```text
阶段 1 — 预扫描：
  识别哪些 InCore 函数已有 Group 调用者，以及哪些调用者仍然需要保留原始函数名。

阶段 2 — 展开每个 InCore 函数 F：
  1. 递归分类所有语句的亲和性（包括循环/条件内部）
  2. 检测 CV 边界移动：跨越 cube↔vector 内存空间的 tile.move 操作
     （记录在独立的 boundary_moves 映射中，而不是作为单独的亲和性枚举值）
  2a. A5 在收集边界前，将支持的 store/load 阶段改写为 C2V 数据传输和 Vec 快照。
      A2/A3 保持原有单 store GM 依赖握手（CollectGmCrossLaneSyncs）。
  3. 如果不是混合的（没有 CUBE 操作或没有 VECTOR 操作，且没有边界移动）：
     将 FunctionType 转换为 AIC（纯 Cube）或 AIV（纯 Vector / 仅共享操作）
  4. 构建 AIC 函数体：保留 CUBE + SHARED 语句，删除 VECTOR，递归处理 MIXED 循环
     - 对于边界移动（Cube→Vector）：生成 tpush_to_aiv(source_tile)
     - 对于边界移动（Vector→Cube）：生成 dest_var = tpop_from_aiv()，携带 fractal TileView
  4a. 对由算子驱动的边界（tile.aiv_shard / tile.aic_gather），根据该算子携带的
      MODE 与全宽 tile 的 extent，推导 tpush/tpop 对使用的 pto-isa split CODE
      （BoundaryTransportSplitCode -> split_axis::ShardSplitCode / GatherSplitCode）
      ——见下文“split code”
  5. 构建 AIV 函数体：对称（保留 VECTOR + SHARED，删除 CUBE）
     - 对于边界移动（Cube→Vector）：生成 dest_var = tpop_from_aic()，携带 fractal TileView
     - 对于边界移动（Vector→Cube）：生成 tile.move 适配 fractal 布局，然后 tpush_to_aic(adapted_tile)
  5a. 通过 BuildCrossCoreTransferView 为所有边界 tpop 结果类型和 tpush 前的 tile.move 操作分配 fractal TileView：
      - Ascend950：Left→NZ，Right→ZN，Mat/Vec→保持原始
      - Ascend910：Left→NZ，Right→NZ（Mat 仅支持 NZ），Mat/Vec→保持原始
  6. 修复两侧函数体中的循环携带状态
     - 删除在当前核心侧无用的 dead iter_args——"有用"包含 while 条件，并在循环自身的 yield 上做闭包，
       因此仅被用于喂给另一个存活槽位的 carry（多级 FIFO 轮转）会被保留
     - 为保留下来的 iter_args 补回缺失的 init value 定义
     - 当分支局部值被裁剪后，将悬空 yield 改写为 identity yield
     - 将函数参数和待重映射变量加入分支结果清理的初始作用域，
       在两侧保留仍被使用、直接引用参数或 `n - 1` 等表达式的 if/yield 结果
     - 将悬空的 tile.store 结果变量（被 AIC 侧拆分裁剪的 SSA 版本）重映射到对应的输出参数
  7. 对两个函数体运行死代码消除（递归进入循环）
  8. 再次归一化循环携带状态，因为 DCE 可能移除仅用于过渡的 SHARED 后续引用，
     使某些 iter_arg 到这一步才变成可删除
  9. 再次运行死代码消除，清理第二次裁剪后暴露出的 init-value 链
 10. 保证每条消费侧 `tpop` 链都有匹配的
      `system.tfree_to_aic` / `system.tfree_to_aiv`，并在需要时把明显过早的 free 延后到同一个 block 内更靠后的位置
 11. 如果拆分后的函数体包含跨核 tile 操作，且尚未带有 setup，
      则推导并 prepend reserve/import/initialize_pipe 前缀
 12. 创建 AIC 函数（无返回值）和 AIV 函数（原始返回值）
     - 对于 Ascend910 上的 no-split mixed kernel，为生成的 AIV 打上 dual-dispatch 元数据，
       使后续 lowering 在两个 vector lane 上派发同一个 AIV kernel，并将第二个 lane 的 tile replay
       路径改写为 `valid_shape=[0, 0]`
 13. 如果满足以下任一条件，同时创建 Group 函数（调用 AIC 和 AIV）：
     - 仍有非 Group 调用者需要保留原始函数名（`needs_preserved_name`，例如 standalone Spmd 包装）
     - 尚不存在 Group 调用者（`!has_group_caller`）
 14. 如果已存在 Group 调用者且无需保留名称：跳过额外的 Group 包装

阶段 3 — 改写 Group 调用者：
  对于每个调用了已拆分 InCore 的 Group 函数，将 InCore 调用替换为
  AIC 调用 + AIV 调用序列（AIC 用 EvalStmt，AIV 用 AssignStmt）。

阶段 4 — 归一化手写 mixed Group 的 ABI：
  对于 AIC/AIV 调用未同时转发完整 Group 签名的 Group，把两个 DSL 成员函数体
  重建到同一份 canonical 参数列表上，并改写两个 Call/Submit 以传入完整列表。
  独占成员保留原函数名；否则创建 Group 私有 adapter，并同步重定向 peer_func。
```

**亲和性分类**：

| 亲和性 | 操作 | 分类规则 |
| ------ | ---- | -------- |
| CUBE | `tile.matmul`、`tile.matmul_acc`、`tile.matmul_bias`、`tile.gemv`、`tile.gemv_acc`、`tile.gemv_bias`、`tile.batch_matmul`、`tile.batch_matmul_acc` | 始终为 CUBE（按操作名） |
| CUBE 或 VECTOR | `tile.load` | 按 `target_memory` kwarg：cube 侧内存（Mat、Left、Right、Acc、Bias）→ CUBE；Vec → VECTOR |
| CUBE 或 VECTOR | `tile.store`、`tile.reshape` | 按源 tile 的 `memory_space`：cube 侧内存 → CUBE；Vec → VECTOR |
| MIXED | 跨越 cube↔vector 内存的 `tile.move` | 跨核心侧的叶子移动 —— 同时记录在 `boundary_moves` 映射中（见下文） |
| CUBE 或 VECTOR | `tile.move`（同侧） | 按源 tile 的 `memory_space` |
| VECTOR | 所有其他 `tile.*` 操作（`tile.add`、`tile.exp`、`tile.sub` 等） | 始终为 VECTOR（按操作名） |
| VECTOR | `pld.tile.put`、`pld.tile.get`、`pld.tensor.put`、`pld.tensor.get` | 显式声明 `set_core_affinity(VECTOR)` —— TPUT/TGET 经由 VEC 暂存 tile 中转，ptoas 强制校验该约束 |
| CUBE | `M`、`MTE1` 或 `FIX` 上的 `system.get_buf`、`system.rls_buf` | 这些流水归 AIC |
| VECTOR | `V` 或 `MTE3` 上的 `system.get_buf`、`system.rls_buf` | 这些流水归 AIV |
| 放置前为 SHARED | `MTE2` 上的 `system.get_buf`、`system.rls_buf` | 两种核都有该流水，每个令牌必须归属一个核 |
| SHARED | 其他非 tile 操作、函数调用、控制流、标量操作 | 没有更具体的亲和性规则时使用此默认值 |
| SHARED | `pld.system.notify`、`pld.system.wait` | 按 ISA 属于核无关操作（纯标量/GM），因此不声明亲和性。`notify` 额外声明了 `set_no_duplicate()`（对两种 `NotifyOp` 形式都生效）—— cube 侧的副本可能在向量 lane 的 TPUT 落盘数据之前就释放对端。`wait` 则不声明：它会*阻塞*，其 cube 侧副本是有实际作用的 |
| MIXED | 包含 CUBE 和 VECTOR 子语句的复合语句 | — |
| VECTOR | 区域内、固有亲和性为 SHARED、未声明 lane 的 no-duplicate 调用 | pass 内的区域放置 |

在 A5 上，将函数显式声明为 AIC 或 AIV 即可确定 `MTE2` 令牌的所属核。在混合 `InCore`
核函数中，将 `get_buf` 和 `rls_buf` 都放入 `pl.split_aiv` 区域即可指定 AIV。该 pass 在拆核前
会拒绝位于该区域之外的 `MTE2` 令牌。[A5 手动缓冲区令牌](../../api/system.md#a5-manual-buffer-tokens)

区域将 notify 放在 AIV，保留 wait 的双侧行为、显式 lane 声明和边界两端。
放置映射只存在于本 pass 内，不写入调用属性。共享契约见
[`LowerAutoVectorSplit`](25-lower_auto_vector_split.md)。

**CV 边界检测**：当 `tile.move` 的源 tile 内存和目标内存位于不同核心侧时，该移动为 CV 边界。Cube 侧内存：Mat、Left、Right、Acc、Bias。Vector 侧内存：Vec。同侧移动（如 Mat→Left）按其源内存照常分类。边界叶子移动在亲和性上被标记为 `MIXED`，并额外记录在独立的 `boundary_moves` 映射中；跨核方向（Cube→Vector vs Vector→Cube）由 `CollectCVBoundaryMoves`、`BuildCoreBody` 等调用点通过 `ClassifyMoveDirection` 即时恢复。

**嵌套结构处理**：包含混合操作的 ForStmt、IfStmt 和 WhileStmt 会被复制到 AIC 和 AIV 函数体中，内部内容递归裁剪。

**拆分后的循环状态修复**：在构建 AIC/AIV 函数体时，Pass 会先保留共享的控制流骨架，因此某一侧可能暂时留下多余的 iter_args、缺失的 init value 定义，或引用已被裁剪分支局部值的 yield。Pass 会先在 DCE 前按固定顺序修复这些情况，再在 DCE 后做一次循环状态归一化，因为某些仅用于过渡的共享别名会在 DCE 后消失，进而让相应 iter_arg 变成真正可删除。最后再运行一次 DCE，清理第二次裁剪后暴露出的 init-value 链。

**哪些 carry 算存活**：循环体、while 条件中的引用，以及对应循环结果在循环后的使用，都会作为存活性分析的初始依据。即使最终结果未使用，仅被 while 条件读取的 carry 也必须保留。只被循环的 `ControlFlowBody::yield_values_` 读取的 iter_arg，只要它喂入的槽位存活，它本身就存活——多级 FIFO 正是这种形状：第 `N` 级除了把自己轮转进第 `N-1` 级的那条 yield 之外别无读者。因此存活性分析要在 yield 上做闭包，而不是只看函数体；裁剪后还会断言"while 条件和保留下来的 yield 值均不会引用刚被删除的 carry"。删错 carry 会留下一个自由变量，后续没有任何 Pass 会拒绝它，最终由 PTO codegen 以 "no MLIR mapping for MemRef base ..." 报出。

**Group 包装函数的参数化返回**：新建的 Group 包装函数在所有
返回位置都能追踪到参数回写（经 `return_lineage::ReturnedParamIndices`）时，
直接返回自身参数——AIV 调用作为纯 `EvalStmt` 发出，包装函数直接
`return out_0`，从而维持 `ReturnParamsExplicit` 不变量。只有当某个返回位置
不是参数回写时，才回退到旧的 `result = aiv_call(); return result` 形式。

## split code

`tile.aiv_shard` / `tile.aic_gather` 携带作者选择的 **mode**（`0` / `1` / `2`）；本 pass
生成的传输对携带的是 pto-isa 的 `TileSplitAxis` **code**（`0`..`4`），后者还表达了两个
AIV lane 的*运行时* extent 之间的关系——消费侧正是靠它在 FIFO 槽位中定位 lane 1 的数据段：

| Code | pto-isa | Lane 1 的数据段起点 | 要求 |
| ---- | ------- | ------------------- | ---- |
| 1 / 2 | `TILE_UP_DOWN` / `TILE_LEFT_RIGHT` | `e1 * pitch` | `e0 == e1` |
| 3 / 4 | `TILE_UP_DOWN_ODD` / `TILE_LEFT_RIGHT_ODD` | `(e1 + 1) * pitch` | `e0 == e1 + 1` |

`BoundaryTransportSplitCode` 从**全宽** tile 上读取 lane extent
`eL = clamp(V - L*S, 0, S)`——shard 取其操作数（Cube→Vector），gather 取其结果
（Vector→Cube）。`S` 是分区步长：默认取物理 half，或受支持的低层 IR 中显式
提供的 `lane_stride=S`。本 pass 与 `LowerAutoVectorSplit` 不再为 ragged body 自动推导
新的分区。因此奇数切分轴（奇数物理 box、偶数 box 内的奇数 valid extent，或均分
后的奇数 valid 区域）会取奇数 code；lane 1 为空时保持偶数 code；pto-isa 无法摆放的 ragged
extent（只可能出现在 box 分区上）则被拒绝，并给出可行的取值。两侧 lane 的函数体用相同输入执行同一推导，因此 AIC 与 AIV 侧永远一致。
Vector→Cube 的 gather 没有奇数形态（pto-isa 的向量侧 producer 按 lane 1 自身的 extent
偏移），因此只使用偶数 code。完整推导见
[LowerAutoVectorSplit](25-lower_auto_vector_split.md)。

## 示例 1：InCore 没有已有 Group 调用者

当 Orchestration 直接调用 InCore 时，创建新的 Group 包装函数。

**之前**（经过 `InferTileMemorySpace` 之后）：

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def compute_incore_0(self, x: pl.Tensor[[16, 128], pl.BF16],
                         y: pl.Tensor[[128, 128], pl.BF16],
                         out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]]
                         ) -> pl.Tensor[[16, 128], pl.FP32]:
        x_mat: pl.Tile[[16, 128], pl.BF16] = pl.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
        y_mat: pl.Tile[[128, 128], pl.BF16] = pl.load(y, [0, 0], [128, 128], target_memory=pl.Mem.Mat)
        x_left: pl.Tile[[16, 128], pl.BF16] = pl.move(x_mat, target_memory=pl.Mem.Left)
        y_right: pl.Tile[[128, 128], pl.BF16] = pl.move(y_mat, target_memory=pl.Mem.Right)
        z_tile: pl.Tile[[16, 128], pl.FP32] = pl.matmul(x_left, y_right)
        z_vec: pl.Tile[[16, 128], pl.FP32] = pl.move(z_tile, target_memory=pl.Mem.Vec)
        out_0 = pl.store(z_vec, [0, 0], out_0)
        return out_0

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x, y) -> pl.Tensor[[16, 128], pl.FP32]:
        out_0 = pl.create_tensor([16, 128], dtype=pl.FP32)
        return self.compute_incore_0(x, y, out_0)
```

**之后**（概念性 — 实际 IR 包含所有变量的类型注解；为简洁起见，这里省略自动生成的 pipe setup 前缀）：

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.AIC)
    def compute_incore_0_aic(self, x, y, out_0):
        x_mat = pl.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Mat)  # CUBE：加载到 Mat
        y_mat = pl.load(y, [0, 0], [128, 128], target_memory=pl.Mem.Mat) # CUBE：加载到 Mat
        x_left = pl.move(x_mat, target_memory=pl.Mem.Left)   # CUBE：Mat→Left（同侧）
        y_right = pl.move(y_mat, target_memory=pl.Mem.Right)  # CUBE：Mat→Right（同侧）
        z_tile = pl.matmul(x_left, y_right)              # CUBE 操作
        pl.tile.tpush_to_aiv(z_tile, split=0)        # 边界移动：推送 Acc tile 到 AIV

    @pl.function(type=pl.FunctionType.AIV)
    def compute_incore_0_aiv(self, x, y, out_0) -> pl.Tensor[[16, 128], pl.FP32]:
        # tpop 结果携带 fractal TileView（Vec 目标 → 保持原始布局）
        z_vec: pl.Tile[[16, 128], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tile.tpop_from_aic(split=0)
        out_0 = pl.store(z_vec, [0, 0], out_0)           # VECTOR 操作
        pl.system.tfree_to_aic(z_vec)                    # 释放已消费的跨核槽位
        return out_0

    @pl.function(type=pl.FunctionType.Group)
    def compute_incore_0(self, x, y, out_0) -> pl.Tensor[[16, 128], pl.FP32]:
        self.compute_incore_0_aic(x, y, out_0)
        self.compute_incore_0_aiv(x, y, out_0)
        return out_0  # param-return: the AIV result writes through out_0

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x, y) -> pl.Tensor[[16, 128], pl.FP32]:
        out_0 = pl.create_tensor([16, 128], dtype=pl.FP32)
        return self.compute_incore_0(x, y, out_0)  # 调用 Group（同名）
```

## 示例 2：InCore 有已有 Group 调用者

当 `OutlineClusterScopes` 已经创建了调用 InCore 的 Group 函数时，该 Pass 改写已有 Group，而不创建新的包装函数。若 `OutlineClusterScopes` 创建的是 standalone `Spmd` 包装，则该 Pass 会保留该 `Spmd` 函数，并把它改为调用新的同名 `Group` 函数。

**之前**：

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def compute_incore_0(self, x, y, out_0) -> pl.Tensor[[16, 128], pl.FP32]:
        # ... 混合 Cube + Vector 操作 ...

    @pl.function(type=pl.FunctionType.Group)
    def compute_group(self, x, y, out_0) -> pl.Tensor[[16, 128], pl.FP32]:
        result = self.compute_incore_0(x, y, out_0)
        return result

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x, y) -> pl.Tensor[[16, 128], pl.FP32]:
        out_0 = pl.create_tensor([16, 128], dtype=pl.FP32)
        return self.compute_group(x, y, out_0)
```

**之后** — 已有 Group 被改写，不存在 `compute_incore_0` Group 包装：

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.AIC)
    def compute_incore_0_aic(self, x, y, out_0):
        # ... Cube 操作 + tpush ...

    @pl.function(type=pl.FunctionType.AIV)
    def compute_incore_0_aiv(self, x, y, out_0) -> pl.Tensor[[16, 128], pl.FP32]:
        # ... tpop + Vector 操作 ...

    @pl.function(type=pl.FunctionType.Group)
    def compute_group(self, x, y, out_0) -> pl.Tensor[[16, 128], pl.FP32]:
        self.compute_incore_0_aic(x, y, out_0)       # 改写后：AIC 调用
        result = self.compute_incore_0_aiv(x, y, out_0)  # 改写后：AIV 调用
        return result

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x, y) -> pl.Tensor[[16, 128], pl.FP32]:
        out_0 = pl.create_tensor([16, 128], dtype=pl.FP32)
        return self.compute_group(x, y, out_0)  # 不变
```

循环初值修复按词法作用域跟踪可见定义：外层定义、参数、循环变量、carry
以及等待跨核重映射的值在嵌套体中仍然可见。只补回缺失的 producer，
复合语句只向外导出结果变量，分支局部定义不会泄漏到兄弟分支。

在 A5 上，Vector 循环可携带 Cube 写入共享输出后返回的张量。若 Cube 与循环写入
同一二维输出视图中不相交的区域，AIV 循环使用输出参数作为初值，Cube 计算和写入
只在 AIC 上执行一次。此模式下若写入重叠或无法证明区域不相交，则需要显式指定执行顺序。
若 Cube 也读取该输出，读取区域可能与 Vector 写入区域重叠，同样需要显式指定执行顺序。
若恢复循环初值表达式需要在 AIV 上重放 Cube 写入，编译器会报错。直接传递输出句柄
可让编译器识别定义它的写入。

## 实现

**头文件**：`include/pypto/ir/transforms/passes.h`

**实现文件**：

- `src/ir/transforms/expand_mixed_kernel_pass.cpp`：混合核展开、跨核传输与 pass 流程。
- `src/ir/transforms/expand_mixed_kernel/group_abi.cpp`：手写 Group 的 ABI 规范化、输出绑定分析与成员适配器（adapter）构造；私有头文件 `group_abi.h` 声明结果类型与入口函数。

**Python 绑定**：`python/bindings/modules/passes.cpp`

**测试**：`tests/ut/ir/transforms/test_expand_mixed_kernel_a2a3.py`、`test_expand_mixed_kernel_a5.py`、`test_expand_mixed_kernel_split_aiv.py` 与 `test_group_output_bindings.py`。

## Pass 属性

| 属性 | 值 |
| ---- | -- |
| 所需 | SSAForm, IncoreTileOps, SplitIncoreOrch, TileOps2D, TileMemoryInferred, NormalizedStmtStructure, AivSplitLoweredValid |
| 产生 | SSAForm, MixedKernelExpanded, NormalizedStmtStructure, AccCompactValid |
| 失效 | AccCompactValid, AivSplitLoweredValid |

`HardSyncallOccupancyValid` 移至 `SplitVectorKernel` 之后产生，以便在每个 kernel 的 `FunctionType` 与最终 `dual_aiv_dispatch` 几何形态都确定后再执行校验。当手写混合 `Group` 与其他调用方共享携带硬 `MIX`/`AIV` 屏障的未拆分 AIV 成员时，`group_abi.cpp` 会为该 Group 克隆私有 adapter，避免 `SplitVectorKernel` 改写独立调用方使用的 AIV 函数。

`AccCompactValid` 在此失效并重新产生：Cube->Vector 边界的 `tile.move` 在本 pass 中被重建为 tpush/tpop 对，并带上新构造的消费者类型，因此 Acc compact 契约必须在这份新 IR 上重新校验，而不能沿用 `InferTileMemorySpace` 的结论。

## 属性验证器

`MixedKernelExpandedPropertyVerifier` 会检查：

- 剩余的 `FunctionType::InCore` 函数不再同时包含 Cube 和 Vector tile 操作
- AIC 中的 `tile.tpop_from_aiv` 必须落到 `MemorySpace::Mat`
- AIV 中的 `tile.tpop_from_aic` 必须落到 `MemorySpace::Vec`
- AIC/AIV 中每个 Tile `tpush`/`tpop` 都必须在该核上先完成相同 ID 的管道初始化，且初始化时已启用对应的传输方向
- 每个 AIC/AIV `tile.tpop_*` 都必须有匹配的 `system.tfree_*`
- 跨核 tile 操作的 tile 形状必须是静态已知的（自动 pipe setup 所需）

这样，常见错误（缺少 `initialize_pipe`、缺少 `reserve_buffer` / `import_peer_buffer`、缺少 `tfree`、
非静态 tile 形状、跨核 `tpop`/`tfree` 不匹配）会在 `ExpandMixedKernel` 之后立即报出，而不是拖到 PTO codegen /
`ptoas` 阶段。当前 verifier 只检查按 tile 值/op 的配对关系，并不证明 `tfree` 一定落在该 tile 的真实最后一次使用之后。

## 设计决策

| 决策 | 理由 |
| ---- | ---- |
| 基于 move 的 CV 边界检测 | 显式 `tile.move` 操作标记边界——无需脆弱的变量数据流分析 |
| 使用 `boundary_moves` 映射（而非独立枚举值） | 边界状态可由 `ClassifyMoveDirection` 在调用点即时推导；以侧表存储可让 `CoreAffinity` 保持四个执行侧分类（CUBE / VECTOR / SHARED / MIXED） |
| 数据移动操作基于 MemorySpace 分类 | `tile.load`/`tile.store`/`tile.move`/`tile.reshape` 根据其操作的内存空间服务于 Cube 或 Vector；`InferTileMemorySpace` 在该 Pass 之前已设置此信息 |
| tpop 结果携带 Fractal TileView | tpop 结果类型直接携带 fractal TileView（NZ/ZN），而非剥离布局——下游 Pass 和 codegen 无需额外推断即可看到正确布局 |
| AIV 侧 tpush 前插入 `tile.move` | V→C 传输要求数据为 fractal 布局；在 `tpush_to_aic` 前插入显式 `tile.move` 使布局转换在 IR 中可见 |
| `CreateMove` 传播布局 kwargs | 当结果类型携带 TileView 时，`blayout`/`slayout` 作为 kwargs 转发，使生成的 `tile.move` 调用自描述 |
| Group 保留原始函数名 | 无已有 Group 调用者时：Orchestration 调用点无需修改——不需要重写调用点 |
| 改写已有 Group 调用者 | 当 Group 已调用 InCore 时（如来自 `OutlineClusterScopes`）：就地改写以调用 AIC + AIV，避免冗余的 Group→Group 嵌套 |
| 保留 standalone Spmd 包装 | 当 standalone `Spmd` 调用 InCore 时：保留 `FunctionType::Spmd`，在其下创建 `Group` 被调函数，并继续由 Spmd 持有 `core_num` / `sync_start` |
| 参数复制到所有三个函数 | 简化连接；DCE 在下游 Pass 中移除未使用的参数 |
| 递归处理复合语句 | 正确拆分 `ForStmt`、`IfStmt`、`WhileStmt` 内部的混合操作 |
| 两阶段拆分后循环状态修复 | 先保证 loop-carried state 合法，再在 DCE 移除死共享别名后重新裁剪 iter_arg，最后再跑一次 DCE 清理暴露出的 init-value 链 |
| 自动生成 pipe setup | tensor 级 mixed kernel 无需手写 `reserve_buffer` / `import_peer_buffer` / `initialize_pipe`；Pass 会根据跨核 tile 操作自动推导 |
| 自动生成 tfree 链 | 消费侧拆分内核会补齐缺失的 `tfree`、将其改写为释放 canonical 的 popped tile，并在需要时把明显过早的 free 延后到同一个 block 内更靠后的位置；但不会重排彼此独立的 `tpop` 链顺序 |
| Max-slot-size 策略 | 根据默认管道上最大的 Tile 为每个启用的方向自动分配一组 reserve/import 缓冲区，支持双向 `dir_mask=3` |

## C2V Fixpipe 契约

A5 两端 init 接受 `nosplit` 和 `acc_push_epilogue={layout, quant, relu}`。三个字段均必填。两端需匹配 epilogue、id、槽位字节数与数量、nosplit。生产者通过恒等 SSA 别名导入消费者的具名 reserve buffer。

`nz2nd` 生成行优先无分形 Vec tile，`nz2dn` 生成列优先无分形 tile。`nz2nz` 使用列优先块布局、行优先子布局，仅支持 FP32 `no_convert`。

A5 FIFO 在 NZ2ND 和 NZ2DN 布局下支持以下模式

| Acc 输入 | FIFO 输出 | 标量模式 | 按列模式 |
| -------- | --------- | -------- | -------- |
| INT32 | INT8 | `req8_scalar` | `req8_vec` |
| INT32 | UINT8 | `req8_scalar` | — |
| INT32 | FP16 | `deqf16_scalar` | `deqf16_vec` |
| INT32 | BF16 | `qs322bf16_pre_scalar` | `qs322bf16_pre_vec` |
| FP32 | INT8 | `qf322b8_pre_scalar` | `qf322b8_pre_vec` |
| FP32 | UINT8 | `qf322b8_pre_scalar` | — |
| FP32 | FP16 | `qf322f16_pre_scalar` | — |
| FP32 | BF16 | `qf322bf16_pre_scalar` | — |
| FP32 | HF8 | `qf322hif8_pre_scalar` | — |
| FP32 | FP8E4M3FN | `qf322fp8_pre_scalar` | — |

`no_convert` 保持 FP32/INT32。`f32_f16` 和 `f32_bf16` 转换 FP32，无需 scale。量化前的 ReLU 可选 `no_relu` 或 `normal_relu`。使用 Acc 输入、`dir_mask=1`、`nosplit=true`，push/pop 用 `split=0`。Free 从 pop 继承 split 和 id。提供 epilogue 时 Python 默认 `nosplit=true`，其余情况保留省略。ND 简写要求 FP32 Acc 输入。`c2v_dtype` 选择 FP32、FP16 或 BF16 传输类型，pop 使用相同类型。`c2v_dtype` / `pre_relu` 与结构化 epilogue 互斥。标量控制值为 FP32。向量控制字为 packed i64/u64，从无分形行优先 Mat 移至同布局的 Scaling，与 MX 控制区独立。`[1, N]` 必须完全有效，`N > 0`、为 16 的倍数且覆盖生产者列数。Scaling 的规划预算为 4 KiB，控制字在 TPUSH 完成前不可改写，分配保持到函数结束。标量模式使用 `pl.set_quant_scalar`，按列模式使用 `pl.set_quant_vector`。生成有符号字节时，每个打包控制字需设置第 46 位。配置与同 id 的 TPUSH 在同块且先于 TPUSH。请在向量 setter 前准备 Scaling tile，或在生成 Scaling tile 的操作之后重新调用 setter。控制流、另一 id 的 setter 或 `pre_quant` 写回会使旧状态失效。含 setter 的 pipeline 及祖先（含 stage=1）降为顺序循环。 以 32×16 向量量化为例，两端 init 均传 `dir_mask=1, slot_size=1024, slot_num=2, id=0, nosplit=True, acc_push_epilogue={"layout": "nz2nd", "quant": "deqf16_vec", "relu": "no_relu"}`，A5 省略 `local_slot_num`，消费者按 `slot_size * slot_num` 保留完整环缓冲区（本例 2048 字节），push 前调用 `pl.set_quant_vector(controls, id=0)`，push/pop 均用 `split=0`。

`MixedKernelExpanded` 校验类型、物理布局、转换后槽位字节数、本地环容量及两端 id。当前 PTOAS 要求同 id 使用同一消费者 tile 类型。NZ2NZ 使用 Vec 的 512 字节装箱。验证器检查直线代码和简单布尔分支的端点计数，包括跨 Group 的共享实参与每次调用的布尔字面量绑定。调度任一 Fixpipe 端点的 Group 均须包含其匹配对端。同一对端点可以一起出现在多个 Group 中。跟踪嵌套块内尚未释放的槽位，验证环深度及 FIFO 释放顺序。请在 Orchestration 中编写条件调度。Spmd wrapper 传递实参并直接调度 Group。其他手写控制流由作者保证两端消息配对。自动设置要保留显式非 ND 布局时，A5 要求仅传输 Acc→Vec、`split=0`，且无手写管道设置。两端 init 使用同一布局，Buffer IR 同样适用。双向传输请显式分设管道，或执行行优先 move 后再做实际转置。省略布局时沿用原管道。transpose scratch 使用自身 SSA 类型。序列化、结构比较/哈希和打印保留 `ir::AccPushEpilogue`。`PipeDirectionMetadata` 记录 `acc_push_layouts`、`has_acc_push`、`has_non_acc_push` 、`has_nonzero_split` 和 `non_fp32_acc_push`。`CreateInitializePipe` 在两端写入契约。GlobalTensor FIFO 有独立契约。`test_c2v_fixpipe.py` 覆盖两端校验、往返和两种 Buffer IR 模式的真实 PTOAS 编译。JIT 系统用例以精确整数 golden 和行优先真实转置为对照，核对非方形 DN 转置视图。显式 AIC/AIV JIT 核由 `jit.incore` 声明，由 `CORE_GROUP` 调度。
