# FoldFixpipeStoreCast Pass

`passes.fold_fixpipe_store_cast()` 将末尾的 FP32 → BF16 或 FP32 → FP16 `rint` 转换
折叠到 Ascend950 无缩放的 Acc → GM 存储中。
这是**默认关闭**的实验功能。默认流水线可通过外层 `passes.PassContext` 的
`enable_fixpipe_store_cast=True` 开启。JIT 缓存会区分该设置。

下文的语料统计和 A5 性能结果来自以 PyPTO `69912240a` 为基线的 AutoLayout 实验。
本次移植和复现命令使用 `main` 的默认流水线。原计时数据仅适用于当时的构建。

该 Ascend 函数级 pass 在切片规范化之后、内存推断插入 Vec 搬运之前运行。
它保持 SSAForm、SplitIncoreOrch、IncoreTileOps、TileOps2D 和 NormalizedStmtStructure。
[原有 L0 pass](20-auto_tile_matmul_l0.md) 的 Acc → Mat `tinsert` 路径与此处共用舍入和饱和检查。
GM 存储需要独立的目标与使用点检查。此 pass 不改变分块。

## 路径差异

在 PyPTO-Lib 版本 `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f` 上，对
`models/qwen3_8_27b/in_proj_ab.py` 调用 `build_kernel(t=1024).specialize()`。
八个块各自沿 K=5120 进行 BF16 归约，得到 128×96 的 FP32 Acc 分块。
[CanonicalizeTileSlice](21-canonicalize_tile_slice.md) 之后，两个输出分别对应
`(col, out) = (0, a_proj), (48, b_proj)`。

```text
window = tile.slice(acc, [128, 48], [0, col])
value = tile.cast(window, target_type=BF16, mode="rint")
next_out = tile.store(value, [m0, 0], out)
```

- **A** 保留转换。[InferTileMemorySpace](22-infer_tile_memory_space.md) 插入两次 FP32 搬运。
  混合展开产生一个 AIC 和一个 AIV。两次 AIV 转换均为 `pto.tcvt` 的 `RINT/OFF`。
  根据 `include/pypto/ir/cast_saturation.h`，BF16 缺省饱和模式在 IR 中没有有效值，发射时解析为 OFF。
- **B** 在私有副本中仅将两条赋值的右侧改为 `acc[:, 0:h]` 和 `acc[:, h : 2 * h]`。
  两个 `tile.store` 直接读取 Acc 窗口，目标列偏移都保留为零。每次调用减少 384 KiB 的 FP32 传输，
  两条路径均向 GM 写入 192 KiB。
- **C** 对原始代码开启折叠。两个位置均满足条件。仅替换存储源，
  保留切片、输出 SSA 绑定、偏移、属性、源码位置和顺序。删除失去用途的转换后再次运行结果不变。

## 适用条件

核心条件是存储能否直接读取**同一份 FP32 Acc 数据**，执行指定的转换，并写入完全相同的 GM 位置。
从 InCore 函数中的存储开始，沿单次使用的别名和可选的有效行数设置，回溯到显式 BF16 或 FP16 `rint` 转换。
在整个函数内统计使用点，包括循环初始值、循环和分支的产出、返回值和表达式元数据。
中间允许标量索引运算。遇到其他分块算子、调用、通信或控制流边界就停止回溯。
跳过显式指定执行位置的作用域。在普通循环和分支内部进行局部分析。

- 根据算子注册信息证明生产者的输出固定在 Acc。普通乘积和 MX 乘积适用同一规则，输入数据类型不影响判断。
  仅指定加载或临时分配的目标空间不足以证明来源。沿等价绑定和非空归约循环的产出追溯。
  若循环次数动态变化，要求对同一循环参数原地累加，初值来自 Acc 或临时分配。
  用已证明的 Acc 类型查询后端能力，改写后的存储仍使用当前作用域中的 SSA 值。
- 要求稠密 FP32 分块或零拷贝 Acc 切片。切片须满足物理块对齐、范围合法且列间距不变。
  A5 PTO-ISA 的 `CheckStaticAcc` 将 ND 存储限制在 1–8192 行、1–4095 列。
- 保持转换几何形状和完整有效列宽。若 `set_validshape` 重复生产者的有效范围，删除该设置。
  缩小完整分块的有效行数之前，先确认整个存储别名链没有其他使用点，再将限制转移到 Acc。
  描述符不变时允许多个读取者。紧凑 Acc 的行数决定块间距，必须保留原始有效行数。
- 只接受写入与转换目标类型一致的稠密输出参数的普通无缩放存储。保留两个偏移，包括动态起点。
  目标行步长必须能由 ND 存储接口表示，两个行宽均需为 32 字节的整数倍。动态坐标与原存储一样须在界内。
- 默认 `round`、显式饱和、分阶段累加、部分有效列、显式缓存策略、ReLU、NZ 和不支持的视图均保留原路径。
  A5 支持本地 BF16 原子加，折叠过程保留原子存储的原路径。A2/A3 不启用转换折叠。

不同的输出参数可能共享同一块 GM 存储。只有所有可能重叠的写入都符合条件时，才将它们一起移到 Cube。
重新加载存储结果或通过 SIMT 启动访问输出时，写入顺序会影响结果，因此保留原来的存储。
带显式内存绑定的 `set_validshape` 也须保留，以便 `InitMemRef` 验证。

偏移、有效行数和控制条件必须在 Cube 上可用。即使分块暂存于 Acc，内存推断也可能将读取它的标量运算放在 Vector 上。
通过算术、类型转换及循环结果追踪这些依赖。循环携带的标量、数组和元组都可能依赖上一次迭代中的 Vector 更新。

## PyPTO-Lib 中的优化机会

原始调查在 AutoLayout 流水线中取得 `CanonicalizeTileSlice` 后的 IR。
沿 SSA 赋值、循环返回值和视图回溯 FP32 → BF16 `rint` 的输入，
沿单次使用的别名和可选的 `set_validshape` 追踪到 BF16 GM 存储。
同一源码位置在多个入口和特化中只计一次。332 个模型文件中有 436 处显式 BF16 `rint` 调用。
多数调用的生产者或消费者不匹配。例如 GLM KDA 的 `bf16_matmul` 最后执行 Vector 加法，
多处索引器的转换结果又被送入另一次类型转换。

在下述 358 个已捕获程序上回放扩展后的 pass，**未发现新增的 FP16 存储折叠机会**。
70 个 FP32 → FP16 `rint` 实例中，41 个到达存储，涉及 11 处源码位置，均未直接读取累加器。
Qwen 的 `solve_tril.py` 有 11 处转换用于后续矩阵乘法。默认流水线中的
`AutoTileMatmulL0` 已将这些转换折叠到 Acc → Mat 搬运中，最终的 FP16 存储也已直接读取 Acc。
下文的性能数据仅适用于 BF16 输出。

七个模型系列的 440 个入口中有 352 个到达该阶段。清单包含 423 个顶层 JIT 和 host 入口、
16 个 Qwen 工厂构建和 DeepSeek 视觉工厂。计算覆盖率时，同一入口的不同元数据和
constexpr 特化只计一次。353 个成功构建中有 7,439 个 InCore 函数实例。
其余 88 个入口中，2 个导入失败、68 个特化失败、18 个在前序降级阶段失败。
另有 5 个独立辅助函数或作用域回放到达该阶段。模型入口中发现的 7 处是下限。
6 处独立回放尚未在完整入口中确认。

| 证据 | 模式 | 源码位置 | 处数 |
| ---- | ---- | -------- | ---- |
| 模型入口 | Acc 切片 | Qwen 3.8 `in_proj_ab.py` 65、67 | 2 |
| 模型入口 | 完整 Acc | GLM `indexer.py` 326 | 1 |
| 模型入口 | 部分有效 | GLM `attention.py` 338、506 和 DeepSeek V4.1 `vision.py` 111、285 | 4 |
| 独立回放 | 紧凑 Acc 且部分有效 | DSpark `dspark_drafter.py` 195、635 和低延迟版本 703 | 3 |
| 独立回放 | MX 且部分有效 | DeepSeek V4.1 `gemm.py` 92 | 1 |
| 独立回放 | MX | DeepSeek V4.1 `decode_indexer.py` 1191、1200 | 2 |

回放 353 个入口构建和 5 个独立构建后，入口位置覆盖 **6/7**（15/16 个候选实例），
独立回放覆盖 **6/6**，合计覆盖 13 个源码位置中的 12 个、22 个候选实例中的 21 个。
早期回放还折叠了 `vision.py:285`。该内核同时写入输出与 `InOut` 临时缓冲区，
函数级 pass 无法证明两者的存储互不重叠，因此现在保留这些写入原来的执行核。
所有改写过的程序均通过结构绑定、属性和幂等性检查。

代表性构建的 PTO 与目标文件反汇编显示，每次折叠都产生直接写回 GM 的指令，并消除一次 Vector 转换和一次推送。
Qwen、GLM 索引器的查询投影、GLM 值展开、Engram 和三个 DSpark 投影均不再需要 AIV 内核。
GLM 查询吸收、视觉和 MX 评分仍有其他 Vector 运算。视觉线性层只在无偏置的分支中适用。
两组 MX 评分内核均成功汇编，但外围回放的另一条交错存储在两组中都未通过 VPTO 降级。

扩大搜索后，发现 69 个来自矩阵乘积的 FP32 → BF16 `rint` 实例。
除上述 22 个外，GLM `kda.py` 第 1217 行经等形状的重塑写入三维目标的 [1, 16, 128] 窗口。
独立的直接写回实验通过 A5 汇编，少一次转换和推送。完整入口在两组中均因另一处跨核读取失败。
该候选点尚未通过设备验证。其余 46 个实例分布在 7 处，舍入后立即扩展回 FP32。
这里须保留舍入效果，可另行研究 Acc → Vec 传输。

另对 Qwen 使用 K=256、K 分块 128、四个行块，遍历行高 1、8、16、17、32、64、80、96、128
与窗口宽度 8、16、24、32、33、48、64、96 的组合。原流水线能通过 PTOAS 的 30 种组合均折叠两处存储。
其余 42 种在基线中已有 9 种未通过形状检查、28 种代码生成失败、5 种未通过 PTOAS 子视图检查。
这项测试只衡量编译覆盖率。

## 有效行数的 A5 测量

按[复现数值检查](#复现数值检查)准备环境。在初始值为 −4096、形状为 96×160 的张量中，
从 (16, 16) 写入 64×128 的结果。输入为 1/8 的整数倍，MX 缩放因子相互抵消。
逐字检查 BF16 结果，应等于舍入为 BF16 的 FP64 乘积或保护值。

```bash
mkdir -p "$PWD/build_output" || exit 1
rows_dir="$(mktemp -d "$PWD/build_output/fixpipe-rows.XXXXXXXX")" || exit 1
export rows_dir
python tests/benchmarks/a5_fixpipe_valid_rows.py "$rows_dir" build
task-submit --device auto --device-num 1 --max-time 300 --timeout 0 \
    --run 'python tests/benchmarks/a5_fixpipe_valid_rows.py "$rows_dir" dispatch'
```

TaskQueue 任务 `task_20261215_195120_49940615697` 的 80 种组合全部通过。
五种输入包括 BF16、FP16、FP32、带缩放的 FP8 MX 及左操作数部分有效的 BF16。
基线和优化路径分别验证了 0、1、15、16、17、33、63、64 个有效行。

当前探针运行 78 种组合。自 #3722 起，MAD 要求输入 M 为正数。紧凑布局使用有效行数
作为 M，因此从一行开始。其余四种情况仍会在完整矩阵乘法后验证输出有效行数为零的情形。

### 紧凑布局示例的错误原因

原测试在矩阵乘法前限制了左操作数的有效行数。乘积本身已经出错。
在诊断任务 `task_20261215_192303_46182224413` 中，15 种行数有 9 种的两条存储路径结果不同。
两条路径均可能读到 L0A 块间空隙中的填充值。

以 64×128 的 BF16 左操作数、16 个有效行为例。普通 Mat → Left `TMOV` 按 64 行的间距写入
相邻的 16 列块，矩阵指令按 16 行的间距读取。用单位矩阵相乘即可观察偏移。
在任务 `task_20261215_194717_490025224` 中，第二块的第一个值出现在第五块。
有效行数达到 49 时，向上对齐后间距达到 64，错误消失。

[共用的操作数传输规则](../ir/05-tensor-tile-ops.md) 使写入 Left 或 Right 的部分有效
`tile.move` 和 `tile.extract` 使用相同的紧凑布局。关闭折叠优化时也生效。
A2/A3 共用此传输规则。测试程序在两种架构上均通过 PTOAS 编译，保留 Vector 转换。仅在 A5 真机上执行。
可参阅 PTO-ISA A5 的 `TMov.hpp` 中的 `TMovToLeft` 以及 `TExtractCommon.hpp`
中 `TExtractToA` 和 `TExtractToACompact` 的目标步长。紧凑布局按有效 M 向上对齐至整块，Right 则使用有效 N。
在原测试的两个版本中，只有 Left 类型增加了 `compact=1`，两者 Acc 本身的间距均正确。
任务 `task_20261215_194848_49099127277` 的单位矩阵与随机乘积共 60 次检查均通过。
任务 `task_20261215_195107_4986687096` 另测 80×96 乘 96×64，直接输出 FP32，
没有转换，70 种有效行列数组合全部通过。

### DSpark 投影的 A5 测量

三个独立回放的 DSpark 位置本来就使用紧凑提取。此前统一排除紧凑 Acc，导致这些位置无法折叠。
现在直接存储保留生产者的有效行数及块间距。紧凑乘积若需改变有效行数，仍使用 Vector 路径。

TaskQueue 任务 `task_20261215_194930_49503426201` 独立回放第 635 行所在的投影作用域，
K=12,288，N=4,096。各形状按种子 4889 和 12347 先生成激活再生成权重，均为 −8 到 8 的均匀随机整数，
存为 BF16。两条路径均与舍入为 BF16 的 FP64 乘积完全一致。按下文配对方案，每种形状计时 3,600 次。
两个内核合为一个 AIC。PTO 的静态 Vec 地址高水位从 160 KiB 降为零，Acc 保持 64 KiB。

| 行数 | 指标 | 基线 → 启用 (µs) | 降幅及 95% 置信区间 | 对照带 (µs) | 分种子降幅 (%) | 结论 |
| ---- | ---- | ---------------- | ------------------- | ----------- | -------------- | ---- |
| 17 | 有效时间 | 118.504 → 116.299 | 1.861% [1.603, 2.118] | ±0.420 | 1.958, 1.764 | 通过 |
| 17 | 设备墙钟 | 158.411 → 155.210 | 2.021% [1.787, 2.255] | ±0.385 | 2.148, 1.894 | 通过 |
| 129 | 有效时间 | 201.290 → 202.674 | −0.688% [−2.358, 0.965] | ±2.590 | 1.089, −2.491 | 未确定 |
| 129 | 设备墙钟 | 239.375 → 241.073 | −0.709% [−1.850, 0.423] | ±2.892 | 0.543, −1.972 | 未确定 |

### GLM 注意力的 A5 测量

GLM 采用下文的配对方案，种子为 4889 和 12347，每种形状测量 3,600 次，要求输出哈希完全相同。
任务 `task_20261215_192354_46291621624` 完成了 `mla_absorb_query_test` 的两种形状。
用 `build_mla_absorb_tensor_specs` 生成输入并打乱查询行，按 `golden_absorb_query` 校验，
绝对容差为 0.0001，相对容差为 1/128，不允许坏点。随后 12 行稀疏预填充在首次基线调度时
发生 AICPU 错误 507018，尚未运行优化版本。

任务 `task_20261215_192910_47426130487` 移除上游任务依赖，独立回放 `prefill_value_expand`。
上下文按头排列，权重顺序为 [头数, V, K]，随机数为 −10/8 到 10/8 间的 1/8 整数倍。
两条路径均与舍入为 BF16 的 FP64 乘积完全一致。以下数据仅适用于各独立阶段。

| 阶段 | 行数 | 指标 | 基线 → 启用 (µs) | 降幅及 95% 置信区间 | 对照带 (µs) | 分种子降幅 (%) | 结论 |
| ---- | ---- | ---- | ---------------- | ------------------- | ----------- | -------------- | ---- |
| 查询吸收 | 20 | 有效时间 | 27.474 → 26.669 | 2.928% [1.967, 3.882] | ±0.385 | 3.541, 2.315 | 通过 |
| 查询吸收 | 20 | 设备墙钟 | 67.140 → 66.120 | 1.519% [0.710, 2.323] | ±0.933 | 1.910, 1.128 | 未确定 |
| 查询吸收 | 65 | 有效时间 | 34.060 → 32.818 | 3.646% [-1.664, 8.801] | ±2.183 | 4.539, 2.745 | 未确定 |
| 查询吸收 | 65 | 设备墙钟 | 73.436 → 71.703 | 2.360% [0.184, 4.500] | ±2.507 | 2.112, 2.608 | 未确定 |
| 值展开 | 12 | 有效时间 | 28.310 → 23.540 | 16.850% [16.308, 17.387] | ±0.878 | 16.798, 16.903 | 通过 |
| 值展开 | 12 | 设备墙钟 | 66.593 → 60.976 | 8.434% [8.119, 8.748] | ±0.789 | 8.248, 8.619 | 通过 |
| 值展开 | 33 | 有效时间 | 29.482 → 24.808 | 15.855% [15.343, 16.365] | ±0.223 | 15.607, 16.102 | 通过 |
| 值展开 | 33 | 设备墙钟 | 67.708 → 62.399 | 7.841% [7.497, 8.184] | ±0.276 | 7.614, 8.068 | 通过 |

在两种行数下，查询吸收均保留 AIC 和 AIV。PTO 的每核静态 Vec 地址高水位从 192 KiB 降到 64 KiB，
Acc 维持 64 KiB。值展开从两个内核降到一个 AIC，Acc 维持 8 KiB，原 Vec 地址高水位为 20 KiB。
优化后的 PTO 仍声明一个从未读取的 8 KiB Vec 临时分块，且没有 AIV 内核。
这些数值来自静态地址和分配大小，不代表运行时实测占用。

## GLM 索引器的 A5 测量

原实验用 AutoLayout 特化 `models/glm5_3_flash/indexer.py` 中的 `indexer_proj_test`，仅切换本 pass。
每个 16×256 累加器写入宽度为 4096 的 BF16 张量中的一个窗口。查询投影只需 Cube。
另外三个投影的六个二进制文件在两组中逐字节相同。

取 `build_indexer_proj_specs` 的前八个输入，按顺序核对 `golden_indexer_proj` 的四个输出。
要求所有值有限，绝对容差 0.001，前两个输出的相对容差为 1/64，其余为 0.001，
坏点比例不超过 1%，两组输出哈希完全一致。TaskQueue 任务
`task_20261215_182638_39645332415` 在 16、48、64、128 行均通过。
早期实验改写在 `task_20261215_181832_3913377336` 中也通过了相同检查。

TaskQueue 任务 `task_20261215_182856_4036624733` 测量**四个投影合计**的时间。
用 torch 种子 4889 和 12347 对两个激活张量的行做相同置换。
采用下文的配对方法，每个行数共 3,600 个样本，含基线句柄重复对照。时间单位为 µs。

| 行数 | 指标 | 基线 → 启用 | 降幅及 95% 置信区间 | 重复对照区间半宽 |
| ---- | ---- | ----------- | ------------------- | ---------------- |
| 16 | 有效时间 | 42.976 → 36.516 | 15.03% [14.64, 15.42] | ±0.183 |
| 16 | 设备墙钟 | 82.346 → 74.828 | 9.13% [8.71, 9.55] | ±0.375 |
| 128 | 有效时间 | 202.030 → 114.607 | 43.27% [42.97, 43.58] | ±2.482 |
| 128 | 设备墙钟 | 239.977 → 152.567 | 36.42% [36.12, 36.73] | ±2.267 |

这些结果限于实测软件栈上的投影基准。尚未测量模型端到端延迟。

## 指令约定

`src/backend/ascend/pto_ops_memory.cpp` 的 `CheckAccWriteback` 与本 pass 共用
`CubeWritebackSupportsDataType` 判断无缩放类型组合。A5 将 FP32 窄化为 FP16 或 BF16 时，
分别选择 `F322F16` 或 `F322BF16`。同类型存储无需折叠转换。
INT32 累加结果的转换以及 FP8 或整数输出需要普通转换未提供的缩放或量化控制。

在 PTO-ISA 版本 `01439aa71c1affc1751d60efa55324978bcfc533` 中，
A5 `TStore.hpp` 选择 `GetCastPreQuantModeGm<float, bfloat16_t>()`，禁用 ReLU。
`include/pto/common/arch/register/tstore_common.hpp` 中的 `TStoreAccND` 将
`F322BF16`（BiSheng 15.0.5 中为 16）编码到 `copy_matrix_cc_to_gm` 的 Xt 第 29 位和第 38–34 位。
没有独立的舍入或饱和参数。检查 `FIX_L0C_TO_OUT.f32` 时还须核对寄存器和分区类型。
PTO-ISA 的 `docs/isa/state-and-types/type-system.md` 允许非正规数清零和信号 NaN 静默化。
PyPTO 的转换 API 将非有限数细节交给目标。记录 NaN 位模式并要求各路径逐位一致。

## 复现数值检查

配置本地构建的扩展、匹配的运行时、固定版本的 PTO-ISA、PTOAS 和 A5 CANN，从仓库根目录分别构建四组。
以下命令默认生成 BF16。验证 FP16 时请新建目录，每次调用脚本时都加上 `--output-dtype fp16`，
包括在 TaskQueue 中执行的 `dispatch`。有效行数检查的两个阶段也接受此参数。

```bash
source .claude/skills/testing/load-env.sh
export PYTHONPATH="$PWD/python:$PWD/runtime:$PWD/runtime/python:$PWD:$PYTHONPATH"
mkdir -p "$PWD/build_output" || exit 1
probe_dir="$(mktemp -d "$PWD/build_output/fixpipe.XXXXXXXX")" || exit 1
export probe_dir
export probe=tests/benchmarks/a5_fixpipe_store_cast.py
python "$probe" "$probe_dir" freeze
for arm in vector store fp32 fold; do
    python "$probe" "$probe_dir" "$arm" || exit 1
done
grep -E 'pto\.(tpush_to_aiv|tcvt|tstore)' "$probe_dir"/*/ptoas/windows.pto
```

`vector` 应有两次 FP32 推送、两次 RINT/OFF 转换和两次 Vec 存储。
其余三组均应无 AIV，直接写出两次 FP32 Acc。
`vector`、`store` 和 `fold` 使用所选的输出类型，`fp32` 始终输出 FP32。
核查生成代码后只通过 TaskQueue 执行，由队列管理设备可见性。

```bash
task-submit --device auto --device-num 1 --max-time 300 --timeout 0 \
    --run 'python "$probe" "$probe_dir" dispatch'
python "$probe" "$probe_dir" check
```

FP16 检查逐位比较 Vector、直接存储和编译器折叠的 8,192 个字，并用 NumPy 对实测 FP32 乘积舍入。
NaN 在各路径间逐位比较，另行检查静默位。在使用 PTO-ISA `b226bae3` 的 A5 上，三条路径完全一致。
1 附近两种奇偶中点、溢出中点 65520 以及 2⁻²⁵、2⁻²⁴ 和 2⁻¹⁴ 边界均保留到转换前。
实测 FP32 与理想值的 896 处差异来自 NaN 规范化和零和的符号。
两种输出类型均通过了含保护区的全部 78 项有效行数检查。

对于 BF16，16×64 乘积的 K=16。两个 16×32 窗口的符号不同，每行有标记，两端各有 16 行保护区。
前六列覆盖 1 + 2⁻⁸ 和 1 + 3 × 2⁻⁸ 两个中点及其前后相邻的 FP32 数。
中点舍入为 BF16 字 `3f80` 和 `3f82`。有限数溢出边界 `7f7f8000` 舍入为无穷。
独立整数参考在低半字大于 `8000` 或等于该值且高半字为奇数时向高半字进位。
先将冻结的预期值与独立 FP32 捕获比较，再检查 `comparison.json` 和四个原始数组。
若生产端已改变数值，即使存储结果相同也不能证明原始值的转换行为。

实测 8,192 个 BF16 字在 Vector、手工改写和编译器折叠路径上全部一致。两个中点、相邻值及其负数均到达累加器。
`7f7f7fff` 舍入为 `7f7f`，`7f7f8000` 和 `7f7fffff` 舍入为 `7f80`。无穷保留符号。
FP32 捕获与理想和有 2,176 处差异。微小乘积清零并保留符号，负零和变为正零，
NaN 规范化为 `7fffffff`（BF16 为 `7fff`）。证据限于默认清零模式下实际到达的值，
未覆盖未清零的非正规数或任意 NaN 载荷。八个偏移均正确，保护区完好。
单元测试注入窗口互换、破坏保护区、末行出错和四组输出中的正零同时被改写四种故障。

Vector 二进制包含两处 `FIX_L0C_TO_UB.f32` 和两处 `VCVTFF.f322bf16`。
直接存储路径的 `llvm-objdump -d` 显示两处 `FIX_L0C_TO_OUT.f32`，
Xt 高位立即数为 2112，FP32 写回为 2048。差值 64 左移 32 位编码预量化模式 16。

## Qwen 复现和测量

各组在独立进程中导入固定版本的模型为 `in_proj_ab`，将 `arm` 分别设为
`"baseline"`、`"store"` 和 `"fold"`。每次使用新的 `output` 目录。
`store` 组将手工改写的副本导入为同一别名。

```python
from pypto import backend, ir, passes
from pypto.runtime import ExecutionMode

target = backend.BackendType.Ascend950
backend.set_backend_type(target)
program = in_proj_ab.build_kernel(t=1024).specialize()
with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_fixpipe_store_cast=arm == "fold"):
    compiled = ir.compile(
        program, backend_type=target, execution_mode=ExecutionMode.ONBOARD,
        strategy=ir.OptimizationStrategy.Default, dump_passes=True, output_dir=output,
    )
    compiled.load()
```

对种子 4889、12347 分别调用 `torch.manual_seed(seed)`，依次生成
`x = torch.randn((1024, 5120), dtype=torch.bfloat16)` 和
`w_ab = (torch.randn((96, 5120)) * 0.015625).bfloat16()`。
调用模型的 `golden_fn`，两个 BF16 输出形状均为 [1024, 48]。
依次核对 `a_proj`、`b_proj`（atol 和 rtol 均为 0.003，坏点预算 2%），并要求各组有序哈希完全相同。
两个种子均通过。

每次对照通过 TaskQueue 申请一张卡，使用一个 `pypto.runtime.bench.ChipWorker`。
仅注册一次 A 和候选，使用 `random.Random(seed)` 打乱 A、候选、复用 A 句柄的对照组的全部六种排列。
每块每组执行一次正确性检查、10 次预热和 100 次计时，计时后复查哈希。从运行时跟踪读取包含编排的有效时间和设备墙钟时间。
每轮有 3,600 个计时样本。每组取 12 个块中位数的均值。时间差采用配对 Student 95% 区间（自由度 11），
相对降幅采用 Fieller 区间。仅当整个收益区间高于该轮 A 减重复 A 的区间端点绝对值最大值时判定为胜出。
六项均通过。分种子结果按上述顺序排列，各轮独立且基线不同。

| 对照 | 指标 | A → 候选 (µs) | 节省 (µs), 95% CI | 降幅, 95% CI | 噪声带 (µs) | 分种子降幅 (%) |
| ---- | ---- | ------------- | ----------------- | ------------ | ----------- | -------------- |
| A/B | 有效时间 | 45.928 → 40.393 | 5.535 [4.773, 6.297] | 12.051% [10.572, 13.482] | ±1.674 | 11.483, 12.616 |
| A/B | 设备墙钟时间 | 83.940 → 77.561 | 6.379 [5.788, 6.970] | 7.600% [6.946, 8.244] | ±1.038 | 7.265, 7.933 |
| A/C | 有效时间 | 43.444 → 39.782 | 3.661 [3.458, 3.864] | 8.427% [7.981, 8.871] | ±0.285 | 8.458, 8.396 |
| A/C | 设备墙钟时间 | 80.752 → 76.856 | 3.896 [3.640, 4.152] | 4.825% [4.516, 5.133] | ±0.293 | 4.901, 4.748 |
| A/C 最终 | 有效时间 | 44.259 → 39.669 | 4.590 [4.093, 5.086] | 10.370% [9.360, 11.356] | ±0.865 | 9.240, 11.472 |
| A/C 最终 | 设备墙钟时间 | 82.210 → 76.850 | 5.360 [4.974, 5.745] | 6.520% [6.082, 6.953] | ±1.117 | 6.025, 7.009 |

B、C 去掉源码位置后的 PTO 一致，AIC 二进制相同
（SHA-256 `7a7a996389c9351a8313191b8e5cee436a8e21a88877947deba0e8164ded3a22`）。
A 有 AIC 和 AIV 两个内核，B、C 只有一个 AIC。按 PTO 静态地址高水位计算，每核 Acc 均为 48 KiB，
A 的 Vec 为 36 KiB（24 KiB 接收区和复用的 12 KiB 转换区），B、C 的 Vec 为零。

2026-12-15 的首次数值检查、A/B、A/C、最终数值检查与 A/C 分别对应 TaskQueue 任务
`task_20261215_134857_30853219117`、`task_20261215_135236_3210105833`、
`task_20261215_135800_33215621943` 和 `task_20261215_140214_33770829189`，均退出 0。
PyPTO 基线 `69912240a`，运行时 `9302b0346dfc7fcbe209c5ec5f00b045b36cfb50`，
PTOAS 0.80 A5 级别 3 并插入同步，CANN 9.3.0-beta.1。
Ascend950PR 957b 报告软件 25.9.0、固件 9.2.0.103.201、兼容性 `NOK`。
默认启用前应先在兼容环境中复测。结果仅覆盖该独立投影。

## 独立重复测量

在两个输入种子不变的情况下，将随机排列的种子改为输入种子加 20261215。
TaskQueue 任务 `task_20261215_210634_52141630251`、`task_20261215_210630_5210711232`
和 `task_20261215_210922_53513430075` 共测量 32,400 次。
逐次核对原始跟踪、输出哈希和重新编译后的内核哈希。表中为本次降幅及 95% 置信区间。
六个场景的两个指标均在原始和重复测量中超过对照噪声带。20 行查询吸收的有效时间
在重复测量中未超过噪声带。所有未确定的结果均未证明加速或退化。

| 场景 | 行数 | 有效时间降幅 | 设备墙钟时间降幅 | 两次均通过 |
| ---- | ---- | ------------ | ---------------- | ---------- |
| Qwen | 1024 | 8.83% [8.12, 9.53] | 5.96% [5.50, 6.42] | 是 |
| GLM indexer | 16 | 13.89% [13.32, 14.46] | 7.83% [7.19, 8.46] | 是 |
| GLM indexer | 128 | 44.79% [44.53, 45.06] | 37.85% [37.62, 38.08] | 是 |
| GLM absorb | 20 | 2.30% [1.31, 3.27] | 0.97% [0.40, 1.53] | 未确定 |
| GLM absorb | 65 | 5.49% [-3.80, 14.04] | 2.55% [-0.59, 5.62] | 未确定 |
| GLM expand | 12 | 19.36% [17.44, 21.18] | 10.25% [9.55, 10.94] | 是 |
| GLM expand | 33 | 23.35% [21.33, 25.28] | 11.76% [10.93, 12.57] | 是 |
| DSpark | 17 | 1.88% [1.63, 2.13] | 1.85% [1.62, 2.07] | 是 |
| DSpark | 129 | -0.38% [-1.74, 0.97] | -0.23% [-1.16, 0.70] | 未确定 |

## 回归检查

在仓库根目录使用本地构建的扩展和 PTOAS 执行。测试覆盖默认流水线、被拒绝的 IR 保持不变、
原有 Acc → Mat 折叠、幂等性、验证器属性、生成的 PTO 和缓存隔离。

```bash
source .claude/skills/testing/load-env.sh
export PYTHONPATH="$PWD/python:$PWD:$PYTHONPATH"
python -m pytest -n "$PYPTO_TEST_JOBS" -q --require-ptoas \
    tests/ut/ir/transforms/test_{fold_fixpipe_store_cast,auto_tile_matmul_l0,legalize_tile_cast}.py \
    tests/ut/ir/transforms/test_{pass_manager,pass_pipeline,pipeline_flag_placement}.py \
    tests/ut/codegen/test_{direct_fixpipe_writeback,c2v_fixpipe}.py \
    tests/ut/ir/verifier/test_fixpipe_epilogue.py tests/ut/jit/test_cache.py \
    tests/ut/ir/operators/test_tile_ops.py tests/ut/ir/verifier/test_acc_compact.py \
    tests/ut/ir/transforms/test_{infer_tile_memory_space,auto_tile_matmul_acc_mn}.py \
    tests/ut/codegen/test_{tensor_matmul_valid_shape,mx_ops_codegen,matmul_init_cond}.py
```
