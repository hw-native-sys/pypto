# 标量 SIMT IR

在显式 `@pl.jit.aiv` 函数中使用 `pl.simt_scope`，让 SIMT 线程块执行标量代码。
编译器将 region 降为下文的返回 void helper 与显式 launch 模型。

## 公共编写入口

```python
import pypto.language as pl

@pl.jit.aiv
def copy_aiv(src: pl.Tensor[[1, 128], pl.FP32],
             dst: pl.InOut[pl.Tensor[[1, 128], pl.FP32]],
             valid: pl.Scalar[pl.INT32]):
    with pl.simt_scope(dims=(128, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        if tid < valid:
            value = pl.simt.load(src, (0, tid))
            pl.simt.store(dst, (0, tid), value)
    return dst

@pl.jit
def copy(src: pl.Tensor[[1, 128], pl.FP32],
         dst: pl.InOut[pl.Tensor[[1, 128], pl.FP32]],
         valid: pl.Scalar[pl.INT32]):
    return copy_aiv(src, dst, valid)
```

`pl.simt.Axis` 与 `ir.SimtAxis` 是同一枚举。坐标查询必须传入类型化 axis，支持位置
参数或 `axis=`；`lane_id()` 无参数。dims 是三个编译期正整数，描述线程维度，不分配
元素或创建 grid；边界保护必须显式编写。GM Tensor 和 Vec/UB Tile 复用既有存储。
各操作支持不同的标量类型，见[覆盖矩阵](../codegen/06-simt-interface-coverage.md)。

标量赋值属于线程私有绑定，包括对外层标量的遮蔽，scope 外不能读取私有值。store
自动重新绑定外层存储句柄，每个可写捕获只产生一个结果。Tile 更新之前保存的别名
保留旧值；Tensor 别名保持 GM 引用语义。`In` 权限通过视图传播，部分更新要求原内容
已初始化。视图应在 region 外构造。拒绝 `as`、嵌套 region、存储分配/重新绑定、跨界
跳转、VMI 捕获和手工资源上限。scope 可以放在外层循环及条件分支中。

临时 `SimtScopeStmt` 直接继承 `Stmt`，具有 `block_dims`、`body` 字段，并通过
`private_scalars` 标识被重新赋值的外层标量绑定。在绑定、打印、序列化和克隆过程中
保留执行边界。[OutlineSimtScopes](../passes/01-outline_simt_scopes.md)
在 SSA 前生成规范 helper/launch。显式命名 helper 和 `pl.simt.launch` 仍可用于规范 IR。

## 函数与 launch

`FunctionType.SIMT` 追加到函数类型枚举末尾，序列化值为 9。
SIMT helper 没有运行时任务 level、role、binding requirement 或返回值。
`is_incore_type(SIMT)` 为 false，因为 helper 不作为运行时任务提交；
`is_device_function_type(SIMT)` 为 true。

```python
launch = ir.SimtLaunchStmt(
    ir.GlobalVar("helper"),
    [ir.ConstInt(n, DataType.INT32, span) for n in (64, 1, 1)],
    [src, dst],
    [updated_dst],
    [1],
    span,
)
```

`block_dims` 必须包含三个正整型常量；布尔值、动态值及超过 INT32_MAX 的乘积
在构造时被拒绝。`args` 是使用点，`results` 是定义点。
递增的 `result_param_indices` 将每个输出恰好映射到一个 InOut 参数；
输出保留相应实参的完整类型和存储元数据。

该语句支持 visitor/mutator、结构相等与哈希、MessagePack 序列化、深拷贝、
定义前使用检查及 SSA 转换。Python printer 输出如下规范语法：

```python
updated_dst = pl.simt.launch(
    self.helper, src, dst, block_dims=(64, 1, 1), result_param_indices=(1,)
)
```

文本 parser 可以读取该形式。这是 IR 往返格式；上层界面通过 outlining
推导输出映射。

## 标量操作

| 操作 | 结果 | 契约 |
| ---- | ---- | ---- |
| `simt.thread_idx`、`block_idx`、`block_dim`、`grid_dim` | INT32 | 必须显式传入 typed `SimtAxis.X/Y/Z` kwarg |
| `simt.lane_id`、`simt.veccore_id` | INT32 | 无 axis；物理 lane 或 vector core ID |
| `simt.load(storage, indices)` | 元素标量 | Vec/UB Tile 或 GM Tensor |
| `simt.store(storage, indices, value)` | VoidType | 标量类型与存储元素类型一致 |

Python IR wrapper 位于 `pypto.ir.op.simt`。索引规范化为 `MakeTuple`，每个逻辑
维度对应一个整数或 index 标量。store 放入 `EvalStmt`，不能作为赋值右值。
本阶段不支持短向量及不足一个字节的存储元素。

Tensor 表达直接 GM 访问，没有隐式 Tile 搬运。ND/DN 视图沿用已有 stride 和
偏移元数据，不支持分形布局。显式非 Vec 的 Tile 被拒绝。
GM 接受 PTOAS 的 `l1cache="cache"/"uncache"` 以及分别验证的 load/store
`l2cache` 策略集合；UB 不接受 cache 属性。

## 数学、位操作与显式转换

下列操作同时提供 `pl.simt` 和 `pypto.ir.op.simt` 接口。
它们在线程内独立执行，不增加同步。

| API | 操作数 / 结果 | 契约 |
| --- | ------------- | ---- |
| `abs(x)` | FP32 → FP32 | 清除符号位 |
| `min(x, y)`、`max(x, y)` | FP32 → FP32 | minNum/maxNum；只有一个 NaN 时返回数值操作数 |
| `exp`、`log`、`sqrt`、`sin`、`cos` | FP32 → FP32 | 自然指数/对数；三角函数输入为弧度 |
| `ceil`、`floor`、`rint`、`round` | FP32 → FP32 | 向 +∞ / −∞ / 最近偶数 / 最近且中点远离零；保留 FP32 |
| `pow(x, y)`、`fma(x, y, z)` | FP32 → FP32 | 幂；只进行一次最终舍入的融合乘加 |
| `prmt(x, y, selector)` | INT32 → INT32 | 使用选择器低四个半字节进行字节置换 |
| `mulhi(x, y, *, unsigned=False)` | INT32 → INT32 | 有符号/无符号 64 位乘积的高 32 位 |
| `ftoi(x, *, dtype=None, rounding="z", unsigned=False)` | FP16/BF16/FP32 → 32 位整数；FP32 → 64 位整数 | 强制饱和；默认 INT32 |
| `itof(x, *, dtype=None, rounding="r", unsigned=False)` | 32 位整数 → FP16/BF16/FP32；64 位整数 → FP32 | 默认 FP32 |
| `ftof(x, dtype, *, rounding="r", saturate=False)` | 不同 FP16/BF16/FP32 类型对 | 可选有限溢出饱和 |
| `mul_i32toi64(x, y, *, unsigned=False)` | INT32 → INT64 | INT64 位载体中的完整有符号/无符号乘积 |
| `div(x, y, *, precision="intrinsic")` | FP32 → FP32 | 也支持 `precision_0ulp_ftz_true`，遵循目标 flush-to-zero 行为 |
| `rem(x, y)` | FP32 → FP32 | 截断商的余数，符号随被除数；不是 floor modulo |

`rounding` 为编译期字符串：`r` = 最近且中点取偶；`a` = 最近且中点远离零；
`f` = 向 −∞；`c` = 向 +∞；`z` = 向零。
`ftof` 仅在 FP32→FP16 时额外支持 `o`（舍入到奇数）。拒绝同类型 `ftof`、
混合模式 `h`、未支持的转换对和非布尔标志。PTOAS 要求浮点转整数必须饱和：
越界值截断到目标整数范围，A5 上 NaN 的饱和转换结果为零。`unsigned=True` 将
有符号整数载体按无符号解释，不改变 IR 类型。显式 UINT32/UINT64 始终使用无符号
转换，包括标志为默认值时；普通算术遵循 IR 类型。

文本解析器对位置形式和关键字形式的标量操作数使用相同的解析规则。
`math.pi`、`math.inf` 和 `-math.inf` 等求值后的数值属性，与数值字面量及闭包名称
一样转换为带类型的 IR 常量。
原始 IR 打印后重新解析会保留转换属性的省略状态；降低时采用默认值，
不会向解析后的 IR 补入这些属性。

`prmt` 的低四个选择半字节按从低到高顺序分别控制一个结果字节。每个选择值的
低三位选择 `y` 的字节 0–3 或 `x` 的字节 4–7（右操作数提供组合源的低字节）。
A5 忽略半字节的第 3 位及选择器的高 16 位。

PTOAS sin/cos 使用 FP32 范围归约的软件数学实现。数值验收覆盖 `[-4, 4]` 弧度，
不保证大角度输入的精度。

不进行隐式类型提升。现有显式数学函数仍仅支持 FP32。扩展存储、集合操作、原子和
转换遵循逐操作支持矩阵；packed 支持归短向量里程碑。浮点函数遵循目标精度和特殊值行为，不保证
可移植的 NaN payload。`pl.cast`、有符号向下整除/取模和标量 `**` 诊断维持既有
语义；显式 FP32 幂运算使用 `pl.simt.pow`。

```python
# Inside pl.simt_scope; x is an FP32 scalar loaded from storage.
y = pl.const(1.0, pl.FP32) / (pl.const(1.0, pl.FP32) + pl.simt.exp(-x))
index = pl.simt.ftoi(y, rounding="f")
```

### 标量 bitcast 与物理 lane 掩码

`pl.simt.bitcast(value, dtype)` 支持位宽相同的 FP16/BF16/FP32 和
8/16/32/64 位有符号、无符号整数。
它保留全部位模式，包括 NaN payload 和有符号零，不执行数值转换或存储视图重解释。
普通 `pl.cast` 的行为不变。

`pl.simt.lanemask_eq/le/lt/ge/gt()` 返回 INT32 掩码，bit i 表示物理 lane i
相对当前 lane 的关系。掩码涵盖全部 32 个物理 lane，不随分歧改变；
查询活跃 lane 应使用 `vote_ballot(True)`。bit 31 使有符号载体为负，但位模式不变。

## Warp 内协作操作

公共 `pl.simt` 与 IR `pypto.ir.op.simt` 命名空间提供：

| 操作 | 输入 → 结果 | 含义 |
| ---- | ----------- | ---- |
| `vote_all`、`vote_any`、`vote_uni` | BOOL → BOOL | 全部为真、至少一个为真、所有谓词相同 |
| `vote_ballot` | BOOL → INT32 | 活跃 lane i 的谓词为真时置位 bit i |
| `shuffle_idx(value, index, *, width=32, bound=None)` | FP16/FP32 或 32/64 位整数 → 同类型 | 读取子组内相对索引指定的源 lane |
| `shuffle_up`、`shuffle_down` | FP16/FP32 或 32/64 位整数 → 同类型 | 按偏移读取更低/更高的源 lane |
| `shuffle_bfly(value, mask, *, width=32, bound=None)` | FP16/FP32 或 32/64 位整数 → 同类型 | 读取子组内 lane 编号与 mask 异或指定的源 lane |
| `redux_add`、`redux_min`、`redux_max` | FP16/FP32 或 32 位整数 → 同类型 | 归约活跃 lane，并将结果返回每个参与 lane |

A5 warp 含 32 个 lane。参与集合是指令执行时的活跃掩码（active execution mask），
没有显式参与掩码参数；非活跃 lane 不贡献数值。这些是寄存器协作操作，不提供内存
fence 或 block 屏障。结果依赖控制流，不能跨改变活跃集合的分支或循环迭代提升。

Shuffle 的 width 仅支持 **16 或 32**，默认为 32，将 warp 划分为连续子组；不改变
vote/redux 的参与集合。lane 控制参数为 INT32（Python 整数字面量自动规范化）。
选中的源 lane 必须活跃。可选 `bound` 必须位于 `[0, width)`，按子组相对坐标限定源窗口：
`shuffle_up` 为 `[bound, width)`，其余模式为 `[0, bound]`；省略时覆盖完整窗口。
超出窗口或子组时返回调用 lane 自身的值；非活跃源的结果仍未定义。
`shuffle_idx` 在检查窗口前将 index 按 width 取模。

Ballot 返回 INT32 位载体，bit 31 可能使数值为负，应使用位运算读取。INT32 min/max
默认按有符号数比较；`unsigned=True` 将同一 INT32 位载体按无符号数比较（FP32 拒绝此选项）。
加法按 32 位回绕。FP32 遵循目标平台的归约顺序及特殊值规则，不保证
顺序求和或跨平台一致的 NaN/正负零选择。UINT32 min/max 自动使用无符号比较。
不支持 BF16 协作、64 位 redux 和 packed 值。

原生映射为 `pto.vote_*`、`pto.shuffle_*` 和 `pto.redux_{add,min,max}{i,f}`；整数
min/max 显式携带 `signed` 或 `unsigned`。测试经公共 JIT 和 PTOAS LLVM 导出编译所有形式。
可选设备验收位于 `tests/st/runtime/vpto/test_simt_collectives_onboard.py`，覆盖两个
warp、部分活跃集合、ballot bit 31、有符号归约、shuffle 子组及非活跃输出保留。
仅编译测试不代表设备执行验收通过。

### 稳定路由索引与组合 scan

[`examples/advanced/04_simt_compaction.py`](../../../../examples/advanced/04_simt_compaction.py)
在两个 warp 内分别将非零 INT32 标志压缩为有序输入索引。例如标志
`[0, 1, 0, -1, ...]` 对应首行输出 `[1, 3]`，计数为 `2`。每行容量为 32，
计数之后的单元保留初始值。调用方保证 `0 <= valid <= 64`。

`USE_BALLOT` 编译期参数选择两种实现：

- **Ballot：**统计当前 lane 之前的置位数，得到排他前缀排名 (exclusive rank)。
  非负的低位掩码排除 bit 31，避免移位 32 位；使用已有标量位操作计算置位数。
- **Scan：**组合距离为 1、2、4、8、16 的五级 `shuffle_up`。
  每个 lane 都执行 shuffle，仅源 lane 在范围内时累加结果；减去当前标志得到排他排名。

两种实现均在受保护的输入 load 后重新汇合。超过 `valid` 的 lane 贡献零但仍参与，
因此空 warp 和部分有效 warp 也可通过 lane 31 广播总数。`ranks[tid]` 为每个物理
lane 记录排他计数，包括补零的尾部。选中 lane 将输入索引写入
`indices[warp, rank]`，lane 0 写入 `counts[warp]`。

排名也可用于路由载荷寻址。合并各行还需要对 warp 计数做前缀和并执行 scatter；
本示例不提供全局压缩、跨 AIV 同步或完整 dispatch/combine。
scan 由已有操作组合，不新增原生指令。

### Tile/SIMT 混合行更新

[`examples/advanced/06_simt_row_update.py`](../../../../examples/advanced/06_simt_row_update.py)
比较使用八个行系数更新 `[8, 64]` FP32 Tile 的两种方式。每行中小于运行时
`valid` 的列更新为 `(src + 1) * scale`，其他列保留 seed。
后续 Tile 消费者为全部元素加 2 并写出结果；第二个输出在更新**之后**读取原始
seed Tile，检查旧值与新版本仍然独立。

SIMT 路径使用 `dims=(64, 8, 1)`，直接读取原始 `[1, 8]` 系数 Tile，
捕获生产者 Tile 和可写 seed，并在 scope 结束后自动将 seed 绑定至更新结果。
对照路径使用 Tile `row_expand_mul`，再在 `reg_scope` 中通过 SIMD 掩码写入，
产生相同输出，包括尾部和原始 Tile 快照。两者都依赖编译器正常生成的
MTE/Vector/helper 依赖，不添加手工 fence。
调用方保证 `0 <= valid <= 64`，且输入、输出存储互不重叠。

本示例验证混合流水线，不预设 SIMT 对规则行算术比向量操作更快。
设备检查和测量方法见[混合行更新验收](../codegen/05-simt-lowering.md#混合行更新验收)。

## 原子操作与同步

`pl.simt.atomic_add/sub/and/or/xor/min/max/exch(storage, indices, value)` 和
`pl.simt.atomic_cas(storage, indices, compare, value)` 返回**更新前的标量值**。
`pypto.ir.op.simt` 提供同名接口。操作数必须与存储类型一致。
索引沿用 `load`/`store` 的逻辑坐标和物理步长；地址必须按元素宽度自然对齐且不越界。
下表描述原有 32 位形式。

| 操作 | INT32 | FP32 | 存储与返回值 |
| ---- | ----- | ---- | ------------ |
| `atomic_add`、`atomic_sub` | 32 位回绕加减法 | 目标浮点加减法 | GM 和 Vec/UB；返回旧标量 |
| `atomic_and`、`atomic_or`、`atomic_xor` | 位运算更新 | 不支持 | GM 和 Vec/UB；返回旧标量 |
| `atomic_min`、`atomic_max` | 默认有符号；`unsigned=True` 按无符号位比较 | 仅一个操作数为 NaN 时选择数值；均为 NaN 时返回 NaN | GM 和 Vec/UB；返回旧标量 |
| `atomic_exch` | 替换 | 替换 | GM 和 Vec/UB；返回旧标量 |
| `atomic_cas` | 按位比较 | 按位比较，包括 NaN 载荷及正负零 | GM 和 Vec/UB；返回旧标量 |

已验证的 A5 目标比较正负零时，min 选择负零，max 选择正零。不保证算术结果的
NaN 载荷。add/sub/min/max/exch 还支持 FP16/BF16 和 32/64 位有符号、无符号整数；
位原子支持 32/64 位整数；CAS 仅支持 32/64 位整数及 FP32。所有 64 位原子仅允许 GM，
UB 会拒绝。无符号类型自动选择无符号 min/max；不支持 packed 原子。没有可选内存顺序或 scope 参数：操作使用目标地址空间
的原生原子契约，不对其他地址额外提供 acquire/release 或顺序一致性保证。
可选 `l2cache=` 使用 store 缓存策略，仅允许用于 GM。
`DistributedTensor` 窗口按当前 rank 的本地 GM 切片访问，沿用相同的物理 stride、
初始化要求和读写效果；这些操作不提供跨 rank 的远端原子更新。

所有原子均为 `ReadWrite`，包括 Exch 以及未使用返回值的操作。目标必须已初始化；
原子操作不能证明 `Out` 捕获已完整初始化，之前的完整普通覆盖写可以建立此证明。
忽略旧值不会删除原子更新。竞争同一位置的线程观察到一个串行化顺序，
但不保证具体线程先后次序。

```python
@pl.jit.aiv
def increment(counter: pl.InOut[pl.Tensor[[1], pl.INT32]]):
    with pl.simt_scope(dims=(64, 1, 1)):
        pl.simt.atomic_add(counter, (0,), pl.const(1, pl.INT32))
    return counter
```

调用方初始化 `counter`；调用一次增加 64。

| 操作 | 契约 |
| ---- | ---- |
| `syncthreads()` | 当前 SIMT 入口内线程会合；参与线程此前的内存效果先于此后的效果 |
| `threadfence()` | 原生目标 workitem fence；约束调用线程的内存效果顺序 |
| `threadfence_block()` | 原生 block 范围 workitem fence；约束调用线程的内存效果顺序 |

这些操作返回 void，并作为有序调用保留。Fence 不等待其他线程，不是跨 AIV 或全局
屏障；`threadfence` 的名称不代表 CUDA 的 device/system 范围或 CPU 可见性语义。
读取其他线程写入前需要会合，单独 fence 不能使缺少同步的生产消费协议变得安全。

当前版本保守要求 `syncthreads` 位于**所有分支和循环之外**，即使看起来一致的控制流
也拒绝；允许位于已重新汇合的分支之后。含屏障的 helper 不允许提前 return、break
或 continue。Warp vote 不能证明整个 block 一致到达。Fence 不会合，因此允许位于
分歧控制流中。外部 MTE/Vector → SIMT → MTE/Vector 依赖仍由 launch 的存储效果
及 PTOAS 同步处理，这些 builtin 不替代该协议。

## 效果与验证

`analyze_simt_access(helper)` 按参数返回物理读写摘要。
store 的物理效果是 `Write`；launch 的可写参数在逻辑上是 `InOut`，
因为未写元素保留旧内容。launch 输出是更新后的存储版本，不是标量返回值或任务句柄。

`SimtValid` 结构验证器检查 helper 签名、操作域、实参类型、可写映射及重复的
可写实参。helper 接受标量及借用的 Tile/Tensor，禁止分配、重绑存储句柄，
也不能通过控制流结果携带存储句柄。函数体只允许标量控制流及 SIMT builtin。
禁止 Out 参数、普通 Call 或运行时 Submit 调用 helper，以及嵌套 launch。
调用者必须是 AIV 或展开前的 InCore。VMI 寄存器不是可接受的存储操作数；
helper 借用 UB 或 GM 存储。
活动 VMI 寄存器作用域内的 launch 也会被拒绝。混合核展开将 SIMT launch 放在
AIV 上，避免在不同核上重复执行。

## 编译器准备

默认流水线现在会在内存规划前保留存储语义：

- [MaterializeSimtOutputs](../passes/36-materialize_simt_outputs.md) 为每个
  可写 Tile 初始化独立副本。部分写入保留未触及元素，旧 Tile 值在分支和循环中
  仍可读取。
- [SpecializeSimtHelpers](../passes/37-specialize_simt_helpers.md) 根据完整块
  维度、类型及布局和目标创建变体。动态元数据成为标量实参，分配地址不进入特化键。
- GM 结果保留原 Tensor 标识。`simt.store` 使用独立于标量控制器和 DMA 存储的
  `Simt` 写通道。核函数参数方向以 InOut 传播到外层 Call 和 Submit，再由普通
  任务依赖分析处理。即使后续读取使用旧 GM 句柄，设备语句调度也保留 launch 顺序。
- 混合核拆分将 launch 保留在 AIV，并在清理前保留 AIC 借用的 GM 句柄。
  Tensor 视图保留形状、步长和布局，包括通过循环和分支传递的视图与别名。
  仅处理 GM 句柄不会产生额外的 Cube 核函数。

复制前会拒绝已知的可写实参重叠。不同 GM 实参在运行时仍可能别名，调用者负责
保证不重叠。辅助函数参数借用存储，不独立分配。自动选择 Buffer IR 时，SIMT
核函数仍保留在 Functional IR。

## 自动资源推导与实现边界

`infer_simt_resources(launch)` 经 `PassContext` 查询目标的 `AscendSimtSpec`。
Ascend950 的三个维度乘积不得超过 2,048，寄存器数量按以下规则推导：

| 线程数 | 最大寄存器数 |
| ------ | ------------ |
| 1–256 | 128 |
| 257–512 | 64 |
| 513–1,024 | 32 |
| 1,025–2,048 | 16 |

用户不提供 `simt_max_threads` 或 `simt_max_regs`。其他后端明确拒绝 SIMT 资源推导。

规范 IR、验证、存储准备、内存规划集成、资源特化及 A5 可执行子集已实现。
[SIMT lowering 与执行](../codegen/05-simt-lowering.md)说明 ABI、同步、支持类型
和验收测试。独立的[原生 SIMT 探针](../codegen/04-simt-native-validation.md)
保留此前 P0 ABI 测试。公共 scope 路径复用相同后端和 runtime 契约。

## 运行时诊断

`pl.simt.trap()` 和 `pl.simt.assert_(cond)` 是返回 void 的运行时操作，`cond` 必须为 BOOL。
即使没有使用标量结果，其执行副作用仍会保留。它们不同于 Python assert 和编译期检查。
设备终止与宿主错误传播依赖 runtime，尚未完成硬件验证。非法访问必须使用显式控制流
保护；assert/trap 不向编译器保证后续代码绝不会执行。
