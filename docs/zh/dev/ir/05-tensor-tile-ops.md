# Tensor 与 Tile 算子

本文是[算子系统](05-operators.md)参考文档的数据算子部分。

## TensorOp：N 维张量操作

**用途**：支持完整广播的通用 N 维张量
**类型**：`TensorType`（任意维度）
**位置**：`src/ir/op/tensor_ops/`
**Python API**：`from pypto.ir.op import tensor`

**操作：** `tensor.add/sub/mul/div`（逐元素，支持完整 N 维广播），`tensor.maximum/minimum`（逐元素 max/min；rhs 可为 tensor 或 scalar — `ConvertTensorToTileOps` 根据 rhs 类型分发到 `tile.maximum/minimum` 或 `tile.maximums/minimums`），`tensor.set_validshape`（更新 valid_shape 元数据，不搬移数据；也可通过 `pl.set_validshape` 使用），`tensor.sort32` / `tensor.mrgsort_format1` / `tensor.mrgsort_format2`（排序；分别对应 `tile.sort32` / `tile.mrgsort` 的 tensor 层接口，由 `ConvertTensorToTileOps` 转换为 tile 操作），`tensor.gather`（指定 `dim` 时按维索引，省略时按扁平元素索引；见下文），`tensor.gather_mask`（掩码模式选择；对应 `tile.gather_mask`，支持可选同位宽 `output_dtype`；见[掩码模式](#掩码模式)），`tensor.scatter`（按列散布；`tensor.gather` 的按列逆操作，MVP 仅支持 2D 输入 + `dim=-1` —— `out[b, index[b, k]] = src[b, k]`，`index` 与 `src` 同形状 —— 由 `ConvertTensorToTileOps` 下降到 `tile.scatter`），`tensor.scatter_mask`（按掩码模式散布；对应 `tile.scatter_mask`，将紧凑 `input` 按掩码扩展到 `dst` 的对应列 —— 见[掩码模式](#掩码模式)），`tensor.ci` / `tensor.arange`（生成连续整数序列，下层降到 `tile.ci`；同时通过 `pl.arange` 暴露在顶层 namespace），`tensor.and/ands/or/ors/xor/xors/not/shl/shls/shr/shrs`（仅整数的位运算与移位。此处列出的是注册的 *IR* 名称；其中名字本身是 Python 关键字的三个，其 Python 拼写带尾部下划线 —— `tensor.and_`、`tensor.or_`、`tensor.not_` —— printer 也按该形式输出，以保证 IR 能往返为合法 Python；对应同名 `tile.*` 操作。张量-张量形式的两个操作数形状必须相同 —— 硬件没有 `tile.row_expand_and`，因此广播在类型推导阶段即被拒绝，而不是延迟到 pass 中失败。`tensor.not` 仅支持 int16/uint16，与 `tile.not`/TNOT 一致。移位保持 lhs 的元素类型；`and`/`or`/`xor` 要求操作数使用相同的 8/16/32 位 dtype，scalar 形式使用 tile 下沉要求的同位宽 signless `iN` 编码。`ConvertTensorToTileOps` 将其中九个 1:1 下降，并为 `tensor.xor`/`tensor.xors` 合成 `pto.txor` 所需的临时操作数，使 tensor 层调用者无需提供 `tmp`）

`tensor.view` 是只修改元数据的零拷贝 shape/layout 重新解释操作。它注册为 `TensorOp`，并在 `ConvertTensorToTileOps` 中作为 passthrough 处理；PTO in-core codegen 会将其降级为基于原始 base pointer 的 `pto.make_tensor_view`。目标 rank 至少为 1（DN 至少为 2）。编排层通常仅支持 ND shape 重新解释，且不能同时改变 layout；FP8E8M0 dynamic scale storage 还允许在 packed ND 与 `MX_A_ZZ` 或 `MX_B_NN` 之间建立元素数相同的 shaped alias，编排层保留同一个 runtime tensor，不调用 `reshape`。对部分有效的源张量进行 shape 重新解释时，仅支持把 packed ND 的 leading dimensions 折叠为 2D，或把连续前缀线性折叠为 `[1, product(shape)]`；两种形式都必须显式提供目标 `valid_shape`，并会保留源张量类型及其底层元数据。

扁平 gather 复用 `pl.gather(src, index=idx)`（等价于 `pl.gather(src, idx)`），
语义为 `out = src.reshape(-1)[idx]`。索引是二维 INT32 tensor 或 tile，可在内核中
动态计算。结果为 Tensor，shape 和 valid shape 跟随索引，dtype 跟随源
（FP16/FP32/INT16/INT32）。索引必须指向源的有效元素，不支持负索引或越界检查。
仍位于 GM 的连续 ND 源直接下降为 `tile.mgather`，不会把整个源加载进 UB。
GM 源与索引均可使用本地 `DistributedTensor` 窗口。Tile 索引必须位于 Vec，且为
无分形的行主序布局；其他内存空间的索引需要先搬移到 Vec，转置/分形索引布局
会在 codegen 前被拒绝。物理索引列数须为
正的编译期常量：FP16/INT16 源要求为 16 的倍数，FP32/INT32 要求为 8 的倍数，
从而使索引与输出的物理行均按 32 字节对齐。单行同样受此约束，且会在 flat gather
入口检查，而不是延迟到 codegen。调用方应补齐物理索引 tensor，再通过
`pl.set_validshape` 指定较窄的有效区域（valid region）；有效行列数无需对齐。
例如，FP16 的八个有效列应使用物理 shape 为 `[1, 16]` 的索引：

```python
indices = pl.set_validshape(padded_indices, 1, 8)
values = pl.gather(src, index=indices)  # Physical [1, 16], valid [1, 8].
```

片上源下降为 `tile.gather`，scratch 由编译器管理；源必须为静态二维行主序 Vec，
每行按 32 字节对齐（单行除外）。带 stride 的片上窗口先物化为紧凑 tile：
浮点使用 `tile.extract`，INT16/INT32 使用保持数值不变的整数 `tile.adds(..., 0)`。
已证明紧凑的计算结果直接复用，不再复制；存储情况未知时仍进行紧凑物化。
指定 `dim` 时仍按维索引（二维/三维、任意轴），mask/compare
形式保持不变。详见 [gather 下沉](../passes/13-convert_tensor_to_tile_ops.md#扁平-gather-下沉)。

对于普通 `TensorType` 操作数，已支持的 Tensor-scalar 算术算子（`adds`、
`subs`、`muls`、`divs`、`fmods` 以及 scalar `maximum` 或 `minimum`）和
位运算/移位算子（`ands`、`ors`、`shls` 和 `shrs`）会创建新存储，但不能
把 padding 凭空变成有效数据。因此结果保留 Tensor 操作数的 effective
`valid_shape`，同时丢弃源别名、layout、stride 与 padding 元数据。这与已有的
Tile-scalar 规则一致，确保 ragged tail 经 Tensor-to-Tile 下降后仍保持窄有效区。
Scalar 比较与 XOR（`cmp` 和 `xors`）仍不在此规则的支持范围内。

对于普通 Tensor-tensor 算术算子（`add`、`sub`、`mul`、`div`、`fmod`、
`maximum` 和 `minimum`），当两个操作数的物理 shape 相同，且其 effective
`valid_shape` 可证明相等时，结果同样保留该有效区域。`and`、`or`、`shl` 和
`shr` 也采用这条 exact-region 规则。它不需要映射广播轴，并与相应 Tile
结果契约一致；结果仍是新存储，因此不会继承别名、layout、stride 或 padding
元数据。比较、XOR、`part_*`、广播、不同有效区域，以及直接使用 distributed
window 的操作数不在这条规则范围内，因为它们当前的下降或合并契约需要单独处理。

`pl.reinterpret_view(data, dtype, *, shape=None)` 会根据输入分派到等价的 `pl.tensor` 或 `pl.tile` 算子，并保持返回类型种类不变。它是覆盖完全相同字节的零拷贝视图。通用路径支持有/无符号 8/16/32/64 位整数、FP16、BF16 与 FP32；MX 下降额外只允许 INT8↔FP8E4M3FN/FP8E5M2 和 UINT8↔FP8E8M0 的等字节 alias；packed FP4 额外允许任一 FP4 格式↔UINT8/INT8。省略 `shape` 时，ND/row-major 缩放最后一轴，DN/col-major 按源/目标字节宽度比例缩放倒数第二轴。显式 shape 必须字节数相等；除非能证明它与自动推导 shape 等价，否则必须完全静态。部分有效的 `valid_shape` 只能使用与自动推导结果等价的 shape。零值/null padding 元数据会保留，依赖 dtype 的 max/min padding 则会清除。初始可执行路径支持 packed ND in-core tensor 及 packed、flat（`none_box`）row/col-major tile；DN tensor 可做类型推导但 Tensor-to-Tile 下降会拒绝，编排层 tensor 仅支持 shape 相同的打包 FP4↔UINT8/INT8 别名。

Flat tile 可以携带显式步长（stride），但必须与完整物理 shape 的规范 row/col-major
步长完全一致。这包括 FP4 解码后得到的 FP8 cast 结果，无需先执行展平 reshape
即可建立 INT8 字节 alias。非规范步长、非零或动态 tile 起始偏移（start offset），
以及 boxed MX-scale tile 的显式步长仍不支持。

Ascend950 上的 FP4E2M1X2 ↔ UINT8/INT8 alias 保持 carrier shape 和字节数不变。
InCore tensor 和 tile 均下降为连续、带地址的二维 row-major Vec 存储，要求静态
UB offset，使用 PYPTO 或 DSA_RP 内存规划器。PTOAS Vec 别名规划不支持；编排层支持 shape 相同的 GM 别名。需要变形时先单独 reshape 字节视图，再转换回 packed alias。契约与用法示例见 [FP4 UB 解码](../fp4.md#通过-ub-别名解码-uint8-载体ascend950)。

**示例：**

```python
from pypto.ir.op import tensor

ib = IRBuilder()
with ib.function("tensor_example") as f:
    input_a = f.param("input_a", ir.TensorType([128, 64, 32], DataType.FP32))
    input_b = f.param("input_b", ir.TensorType([128, 64, 32], DataType.FP32))
    f.return_type(ir.TensorType([128, 64, 32], DataType.FP32))
    result = ib.let("result", tensor.add(input_a, input_b))
    ib.return_stmt(result)
```

## TileOp：硬件优化 Tile 操作

**用途**：带有显式内存管理的硬件优化 Tile 操作
**类型**：`TileType`（统一缓冲区中的 Tile）
**位置**：`src/ir/op/tile_ops/`
**Python API**：`from pypto.ir.op import tile`

**设计**：使用 `TileType`（而非单独的 `BlockType`）以保持一致性。命名空间 `tile.*` + `TileType` 清楚地表示硬件优化的 Tile 操作。

### Python 实现布局

公开入口仍为 `pypto.ir.op.tile` 和 `pypto.language.tile`。
两层的 `tile_ops.py` 模块直接重新导出函数，保留调用签名，并避免给源码位置捕获
增加调用栈层级。两层 Python 实现采用相同的私有模块分类：

| 模块 | 职责 |
| ---- | ---- |
| `_tile_memory.py` | 分配、load/store、初始化及形状/视图操作 |
| `_tile_elementwise.py` | 逐元素算术、比较及标量分派 |
| `_tile_linalg.py` | 矩阵乘积及 MX 量化 |
| `_tile_reduction.py` | 行列归约与广播 |
| `_tile_indexing.py` | 索引 gather/scatter、排序及归并排序 |
| `_tile_cross_core.py` | Block 查询及 AIV/AIC 数据交换 |

DSL 的 `_tile_common.py` 保存 `store` 和 `mscatter` 共用的张量类型参数。
实现模块不得导入自身所属层的 `tile_ops.py` 入口模块；共享辅助逻辑位于入口模块
下层，以避免循环导入。新增算子时，在两层对应的实现模块中添加定义，并通过
原有公开模块重新导出。

### 操作列表

| 分类 | 操作 | 描述 |
| ---- | ---- | ---- |
| **内存** | `tile.get_block_idx` | 获取 block 索引（返回 UINT64 标量） |
| - | `tile.load` | TensorType → TileType（DDR 到统一缓冲区） |
| - | `tile.store` | TileType → TensorType（Vec/Acc 写回 DDR，Ascend 910 还支持 Mat 写回 DDR）。Mat DMA 按位复制等位宽元素，源和目标采用匹配的 ND、DN 或 NZ 布局；平铺传输以完整的 32 字节块为单位。 |
| - | `tile.move` | 在 memory space 之间搬移 tile（`target_memory`）—— 见 [tile.move 的结果 view](#tilemove-的结果-view) |
| **逐元素** | `tile.add/sub/mul/div` | Tile-Tile 操作 |
| - | `tile.adds/subs/muls/divs` | Tile-Scalar 操作。**常量**标量操作数会采用 tile 的元素 dtype（裸整数字面量否则会被解析为 `index`，而任何 `pto.t*s` 算子都不接受它）——但整数 tile 上的浮点字面量仍保持 FP32，以保留类型提升语义。显式的 `pl.const(v, dtype)` 属于用户的有意标注，与任何非常量表达式一样保持不变；非常量的 `index` 标量（循环变量、`pl.dim`）会被拒绝——需用 `pl.cast` 转换。`tensor.*s` 同理。 |
| **一元** | `tile.sqrt` | 逐元素平方根 |
| **量化** | `tile.tquant_mx` / `pl.quant_mx` | Ascend950 block-32 量化，返回 `{quant, FP8E8M0 scale}`。`dtype` 为 FP8E4M3FN（输入 FP16/BF16/FP32）或 FP4E2M1X2（输入仅 FP16/BF16）。axis1 将 `[M,K]` 转为 FP4 `[M,K/2]`；axis0 将 `[N,K]` 转为 `[K,N/2]`。scale 仍为 `[M,K/32]` / `[K/32,N]`。要求完整有效区域、`K % 64 == 0`、axis1 `M % 16 == 0`、axis0 `N % 32 == 0`；FP4 axis0 因 ISA carrier 行跨度还要求 `N % 64 == 0`。默认 `quant_scale_alg="ocp"`；FP16/BF16 的 NV 仅支持 axis0。Packed FP4 使用 PYPTO 或 DSA_RP 内存规划器。[Pass 13](../passes/15-lower_composite_ops.md) 生成 TQUANT 和指数 X-to-ZZ TMOV。FP4 tile 结果需经受支持的 Mat→Left/Right 放置后用于 `matmul_mx`；`tensor.matmul_mx` 也支持原生打包 FP4，逻辑 M/K/N 按 16/64/16 对齐（见 [FP4](../fp4.md)）。 `pl.tile.quant_mx_raw` 暴露原生 TQUANT 和 UINT8 指数，无上述 scale 分块对齐限制：axis1 允许任意正 M 和 K%32（原生 FP4 K%64）；支持静态部分有效区域（axis1 物理列须等于有效列）。 其工作区按物理容量校验，而非仅校验有效区域。 |
| **变换** | `tile.slice` | 提取子 tile，静态 shape，可选动态 valid_shape |
| - | `tile.extract` | 从 `src` 在 `(index_row, index_col)` 处提取子 tile，对应 TEXTRACT（Mat→Left/Right，Acc→Mat）。结果 layout 取自 `target_memory` 的隐式 view；`Left`/`Right` 例外，使用 TEXTRACT 侧的 L0 格式（与 `tile.move` 的 TMOV 侧不同）。Acc→Mat 的 FIXPIPE 窗口支持 `dtype`、标量 `pre_quant`（常量乘数、运行时 FP32 乘数或打包的 INT64/UINT64 控制字）和 `pre_relu`。窗口的起始列必须是 16 的整数倍，以满足 L0C 的 64 字节对齐要求。ReLU 在缩放之前执行。INT32→FP16 可直接在片上写出反量化的子块。A5 支持通过 `pre_quant` 传入打包的 `Mem.Scaling` tile。即使 `src` 是切片，第 `k` 个控制字也对应原始累加器的第 `k` 列。窗口的绝对起始列必须是 16 的整数倍常量。 |
| - | `tile.extract_into` | `pl.tile.extract_into(dst, src, row, col)` 生成此 IR 操作。A5 标准 TEXTRACT 写入已有的连续、全有效 Left/Right 目标，并返回同一存储。与新分配结果的 `tile.extract` 不同，目标可为动态 L0 槽位视图。不支持保留父级 pitch 的半块拷贝。 |
| - | `tile.reshape` | 重塑 tile 维度（元素总数须一致）。会把源的 `valid_shape` 带到结果上，且绝不扩大 —— 见[reshape 与有效区域（valid region）](#reshape-与有效区域valid-region) |
| - | `tile.reinterpret_view` | 以不同 dtype 对完全相同的字节做零拷贝视图；可选 shape 默认按 layout 推导（仅支持紧密、非分形 tile） |
| - | `tile.transpose` | 交换 tile 的两个轴及对应的有效范围 |
| - | `tile.set_validshape` | 更新 valid_shape 元数据，不搬移数据 |
| - | `tile.ci` | 生成连续整数序列（升序 start+k 或降序 start-k）；dtype ∈ {INT16, INT32}；最内维 != 1 |
| - | `tile.tri` | 使用 INT32 diagonal offset 生成上三角或下三角 0/1 mask；支持可选的部分 `valid_shape`；映射为 `pto.ttri`。 |
| **规约** | `tile.row_*` / `tile.col_*` | 方向特定的规约（`row_sum`/`row_max`/`row_min`/`row_prod` 折叠最后一轴；`col_*` 折叠第 0 轴）。不存在以 axis 参数化的规约算子 —— ISA 只提供方向特定的指令（`pto.trowsum`、`pto.tcolsum` 等） |
| **聚集** | `tile.gatherb` | 按 32-byte 源块聚集。每个 UINT32 offset 选择一个块；每个 offset 列扩展为 `32 / sizeof(output_dtype)` 个输出元素，valid_shape 同比例扩展。`output_dtype` 默认等于源 dtype，也可选择另一种受支持的字节解释。offset 每行须包含正整数个 8-entry 组。切片源的字节地址必须能被证明为 32-byte 对齐；动态列偏移会被拒绝，而物理行跨度保持对齐时允许动态行偏移。映射为 `pto.tgatherb`。 |
| - | `tile.mgather` | 从 GM tensor 聚集到新 Vec 或 Mat tile。Vec 输出使用 INT32 index tile（`[1,R]`，A5 也支持 `[R,1]`）；Mat 输出使用 ND-layout GM source 与 INT32 index tensor，并采用规范 NZ layout，物理行数按 16 对齐、列数按 `C0 = 32 / sizeof(dtype)` 对齐；可通过较小的二维 `valid_shape` 表达 padding tail。`coalesce="row"` 聚集整行；`"elem"` 按扁平元素索引聚集，且 Mat 输出要求同 dtype、连续 ND、元素数不少于物理输出的 GM `scratch` tensor。`gather_oob` 可选择 `undefined`、`clamp`、`wrap` 或 `zero`。payload dtype 支持 I8/U8/I16/U16/I32/U32/FP16/BF16/FP32，以及仅 A5 支持的 FP8E4M3FN/FP8E5M2/HF8。 |
| **散布** | `tile.scatter` | 按行索引把 `src` 散布到 `dst`（`pto.tscatter` 索引形式；DPS：`dst` 为 in/out，结果别名为 `dst`）。`src` / `dst` dtype ∈ {I8, I16, I32, FP16, FP32, BF16}；`indexes` dtype ∈ {I16, I32}；元素宽度匹配规则：4 字节 dst ↔ INT32，2 字节 dst ↔ INT16，1 字节 dst ↔ INT16。 |
| - | `tile.scatter_mask` | 按掩码模式把 `src` 行写入 `dst` 中由掩码选中的列（DPS：`dst` 为 in/out）。这是 PyPTO codegen 层形式，下降为 `pto.tscatter` 掩码发射 —— **并非**独立的 pto-isa 指令（与 `tile.gather_mask` 不同）。掩码语义见[掩码模式](#掩码模式)。 |

在 Ascend950 上，`quant_mx` 与 `matmul_mx` 可以放在同一个 InCore mixed task
中。编译器会把量化数据与 FP8E8M0 scale 直接经 V2C 传递，同时保留 scale
的逻辑 fractal-32 布局。

`tile.reshape` 保持 dtype、元素总数以及源的有效区域（见下）；`tile.reinterpret_view(data, dtype, *, shape=None)` 改变 dtype，但要求前后总字节数完全相同。省略 `shape` 时，它会根据源/目标 dtype 字节宽度和 tile layout 缩放物理连续轴。在 PTOAS 内存规划下，无论 shape 是否变化，都会下降为保持别名关系的 PTO `treshape` 原语；packed FP4E2M1X2↔UINT8/INT8 alias 是例外：PTOAS 0.65 的 `treshape` 拒绝此 dtype，因此这些类型对仅支持 PYPTO 或 DSA_RP。

Packed `FP4E2M1X2` 的 tile 字节别名需要 PYPTO 或 DSA_RP；PTOAS 0.65
拒绝 FP4 `treshape`。InCore Tensor reinterpret 会降低为 tile 别名，因此有相同的
planner 要求；编排层另支持 shape 相同的 FP4/字节别名。
Carrier 单位约定与可用路径见 [FP4](../fp4.md)。

### A5 分组排序与归并 {#a5-tile-sort}

编译器根据 `pl.tile.sort32` 和 `pl.tile.mrgsort` 的调用参数选择指令。
组数、长度和偏移量仍可在运行时指定。

| Tile 调用 | 指令 | 每次调用的操作 |
| --------- | ---- | -------------- |
| `sort32(src, idx)`，可选 `tmp` | `pto.tsort32` | 按输入的有效范围，每 32 个元素分组排序。 |
| `sort32(src, idx, repeat_times=n)` | `pto.vbitsort`（仅 A5） | 排序指定的 `n` 组，每组 32 个元素。 |
| `mrgsort(src, block_len=k)` | `pto.tmrgsort` 格式 1 | 归并同一 tile 内的有序段，组数由有效宽度推导。 |
| `mrgsort(a, b, ..., tmp=t)` | `pto.tmrgsort` 格式 2 | 归并两到四个 tile 或视图，结果形状由 `t` 决定。 |
| `mrgsort(a, b, c, d, lengths=..., offsets=..., out_cols=...)` | `pto.vmrgsort4`（仅 A5） | 每组归并两到四个窗口，可用 `repeat_times` 指定组数。 |

在 PTOAS 0.80 中，有效宽度静态已知且按 32 对齐时，A5 的 VPTO 模板会将
`pto.tsort32` 展开为 `pto.vbitsort`，重复次数由有效宽度推导。
如果完整分组数在运行时才能确定，可直接传入 `repeat_times`，避免依赖动态有效宽度的
VPTO 模板。分组数固定时，两种写法可以生成相同的硬件指令。

两种 A5 专用形式均无需临时 tile，调用时不要传入 `tmp` 或 `block_len`。
请在核内（InCore）代码的 `pl.reg_scope()` 之外调用。两条指令都在
`pto.vecscope` 外直接读写统一缓冲区（UB）中的 tile。对于包含任一指令的 VPTO 模块，
编译器会内联 `pl.reg_scope(auto_sync=True)`，并拒绝 `pl.reg_scope(auto_sync=False)`。
PyPTO 和 PTOAS 内存规划器均支持编译此类内核。使用 PTOAS 0.80 时，
PyPTO 会保留 VPTO 目标文件，但运行时编排尚不能直接调用该文件中的内核。

使用宽度静态已知的单行 Vec tile。
每个分数与索引对占 8 字节，后 4 字节存放 UINT32 索引，前 4 字节存放 FP32 分数
或带 16 位填充的 FP16 分数。因此，每对占 `w = 2` 个 FP32 或 `w = 4` 个 FP16 存储元素。

`sort32(src, idx, repeat_times=n)` 从形状均为 `[1, N]` 的分数和 UINT32
索引 tile 中各读取 `32 * n` 个元素。两个输入均须有一行有效数据，且有效列数至少为
`32 * n`。每 32 个元素独立降序排列，分数相同时保留原始顺序。
结果共有 `N * w` 列，其中前 `32 * n * w` 列有效。补齐分组时，
调用方需要初始化填充的分数和对应的索引，并将它们计入有效范围。

`mrgsort(src0, src1, src2, src3, *, lengths, offsets, out_cols, repeat_times=1, exhausted=False)`
归并数据类型相同的降序段。分数相同时优先取通道号较小的元素。此时
`tile.mrgsort_format2` 的七个操作数为四个源 tile、两个四元组和重复次数。
编译器在降低时计算 UB 地址并打包指令字段。

| 参数 | 约束 |
| ---- | ---- |
| `lengths` | 启用前两路、三路或四路，每路 1–4095 对。只有末尾的字面量零才会禁用通道。运行时长度必须为正。 |
| `offsets` | 从各自源 tile 的起始地址起，以存储元素为单位计数。每个有效窗口的起点须按 8 字节对齐，整个窗口必须位于源 tile 的有效列内。禁用的通道传入已有 tile，偏移为零。 |
| `repeat_times` | 两个算子均支持 1–255 组。若编译时无法确定归并组数为 1，则需指定同一 tile 中四个等长且相邻的有序段，并设置 `exhausted=False`。下一组起点前移 `w * sum(lengths)` 列，独立生成一个有序段。 |
| `out_cols` | 静态指定的 `w` 的正整数倍。即使提前停止，也应至少预留 `w * repeat_times * sum(lengths)` 列。完整归并后有这么多列有效。 |
| `exhausted=True` | 任意一路耗尽时停止。仅允许一组。保证前 `w * min(active_lengths)` 列有效。实际写入数量取决于分数，算子不返回该数量。 |

编译器检查静态可知的边界与对齐条件。传入运行时整数操作数时，调用方须保证每次调用都满足这些条件。
分组排序的输入地址及两个算子的输出地址均须按 32 字节对齐。

假设将 192 个候选项填充到 256 个，以下 `@pl.jit.incore` 函数片段使用 FP32 的
`values` 和 UINT32 的 `indices`。先将八组归并为两个各含 128 对的有序段，
再将两段归并为一个含 256 对的有序段。

```python
pairs = pl.tile.sort32(values, indices, repeat_times=8)
runs = pl.tile.mrgsort(
    pairs, pairs, pairs, pairs,
    lengths=(32, 32, 32, 32), offsets=(0, 64, 128, 192), out_cols=512, repeat_times=2,
)
merged = pl.tile.mrgsort(
    runs, runs, runs, runs,
    lengths=(128, 128, 0, 0), offsets=(0, 256, 0, 0), out_cols=512,
)
```

对于 512 个有效列的 FP32 输入，`pl.tile.mrgsort(pairs, block_len=64)` 也能完成第一轮归并。
最后一轮归并可像上面一样，通过窗口直接读取同一 tile 中的两段数据。
输入已分段有序时可从 `mrgsort` 开始。调用 `sort32` 时若省略 `repeat_times`，
且有效宽度为动态值或不是 32 的倍数，则在 level 3 下需要[临时空间](../passes/38-init_memref.md)。

### 累加器与 DMA 写回 {#per-column-fixpipe-writeback}

向卷积布局的 GM 张量写回时，在目标张量上声明物理布局。Ascend950 支持
`pl.NHWC`、`pl.NCHW`、`pl.NCDHW`，Ascend910 支持按完整内部通道块写回
`pl.NC1HWC0`。例如，给定形状为 `[32, 32]` 的 INT32 Acc 和
`out: pl.Out[pl.Tensor[[1, 64, 2, 32], pl.FP16, pl.NCHW]]`，
`pl.tile.store(acc, [0, 16, 0, 8], out, shapes=[1, 32, 2, 16], pre_quant=0.5)`
写入第 16–47 个通道和第 8–23 列（从 0 开始计数）。偏移与窗口大小均按声明的轴顺序填写；
省略 `shapes` 时取整个目标张量的形状。使用逐列缩放 tile 写回卷积布局时，`atomic`、`cache` 和 `st_phase` 均须使用默认值。
A2/A3 的 ISA 还支持 `NDC1HWC0`，PTOAS v0.79 对隐式 C0 的降低和校验问题由 [PTOAS #1807](https://github.com/hw-native-sys/PTOAS/issues/1807) 跟踪。

`pl.store(tile, offsets, out, ...)` 和 `pl.tile.store(tile, offsets, out, ...)` 都生成
`pto.tstore` 并返回 `out`。源 tile 所在的存储区和目标元素类型决定写回方式。

| 源和量化参数 | Ascend 910（A2/A3） | Ascend 950（A5） |
| ------------ | ------------------- | ---------------- |
| Vec DMA | 支持等位宽搬运，NZ 按完整分形块写回 | NZ 还支持原生 8 位浮点类型 |
| Mat DMA | 支持 ND、DN、NZ。平铺 DMA 按完整的 32 字节块搬运，内轴步长为 1 | PTOAS 接受 Vec 和 Acc 源 |
| Acc，无缩放 | FP32 → FP32、FP16 或 BF16。INT32 → INT32 | 同 A2/A3 |
| Acc，标量或逐列缩放 | FP32 → INT8、UINT8。INT32 → INT8、UINT8、FP16 | FP32 → INT8、UINT8、FP16、BF16、FP32、FP8E4M3FN、HF8。INT32 → INT8、UINT8、FP16、BF16 |
| `Mem.Scaling` 中的逐列控制字 | 2 KiB（256 个字） | 4 KiB（512 个字） |
| 写回缓存提示 | 默认 | `NORMAL_FIRST_VICTIM`、`NORMAL_LAST_VICTIM`、`NORMAL_PERSISTENT`、`NOT_ALLOC_CLEAN` |

所有列共用系数时，传入 Python 数值或 FP32 标量。传入有明确 INT64/UINT64 类型的标量时，
其位模式作为打包的硬件控制字。使用不同列系数时，将一行打包的 INT64/UINT64 加载到 Mat，
再移到 `pl.Mem.Scaling`。物理列数补齐到 16 的倍数，每个有效 Acc 列至少需要一个有效控制字。
FBUF 用 PYPTO 或 DSA_RP 规划器分配。

向高维 ND 张量中的矩阵写回时，分区形状的各个前导维取 1，例如在 `[batch, row, col]` 写入
`[1, rows, cols]`。Acc 写入 NZ 时，起始列须位于目标 C0 边界。只写一个 C0 块时可在 16 行对齐的位置写入部分行，跨多个 C0 块时须覆盖该 panel 的所有行。
当编译器能证明列数满足对齐要求且源和目标窗口均在边界内时，Acc 的有效列数可以是运行时表达式。普通写回的列数为 0 时，GM 中的值保持不变。

`pre_relu=True` 在缩放前执行 ReLU。`st_phase=pl.STPhase.Partial` 检查 final 生产者的
unit flag，`pl.STPhase.Final` 将其清除。A2/A3 和 A5 的 PTO-ISA 也支持逐列控制与这两个
阶段组合。PyPTO 会在逐列 `pto.tstore` 上保留指定阶段。PTOAS 0.80 在汇编时拒绝这个组合，
默认阶段可以汇编。见 [PTOAS #1808](https://github.com/hw-native-sys/PTOAS/issues/1808)。
原子加按转换后的 GM 类型累加，目标类型支持 FP32、FP16、BF16、INT32、INT16、INT8，
具体组合还须满足上表的搬运和转换要求。

A5 转为 FP16、BF16、INT8、UINT8 或 FP32 时，使用 FP32 系数的符号位、指数和最高 10 位尾数。
FP32 累加值写入浮点目标时可能溢出为无穷大。INT32 累加值写入 FP16 或 BF16 时饱和到有限范围。
写入整数目标时，先就近取偶并饱和，再执行可选的原子加。

`pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant=scale)` 将转换结果写到
NZ Mat tile，供后续 Cube 运算消费。通过 `pl.tile.assemble(mat, acc, [row, col], pre_quant=scale)`
可将转换后的窗口写入已有的非紧凑 NZ Mat tile。Acc 的行必须完全有效，有效宽度和列偏移（包括运行时偏移）均须按目标类型的 32 字节对齐。
第一个缩放参数对应源窗口的第一列。这两个 Mat 操作均可通过 `pre_relu=True` 在转换前
对累加器应用 ReLU。

Ascend910 的 INT32→INT16 写回读取 INT64/UINT64 控制字的第 35 至 32 位，算术右移位数为该字段加一。Python 数字及 FP32 标量用作乘数。
在 Ascend950 上，`tile.move` 设置 `slayout=pl.TileLayout.none_box` 并指定行主或列主 `blayout` 即可输出 ND 或 DN Mat，目标行距或列距须按 32 字节对齐。
对标记为 Final 的累加器，整块 Acc→Mat 移动可传 `st_phase=pl.STPhase.Partial` 检查并保留标志，再用 `pl.STPhase.Final` 检查并清除。PTO-ISA 的 Acc→Mat TINSERT 和 TEXTRACT 也支持这两个阶段。
PTOAS 0.79 会丢弃它们的阶段，因此 PyPTO 仅在整块移动上公开该参数。在 A5 上，PyPTO 可用 TEXTRACT 将 FP32 累加器窗口转换为 HiF8，通过 `tile.extract` 写到 Mat，
或通过 `tpush_to_aiv(..., split=0, src_offset=...)` 写到单个 Vec 通道。
两种写法的 `pre_quant` 均接受标量或逐列 Scaling tile。PTOAS 0.79 会在汇编阶段拒绝这两种转换。
见 [PTOAS #1809](https://github.com/hw-native-sys/PTOAS/issues/1809) 和 [#1810](https://github.com/hw-native-sys/PTOAS/issues/1810)。

在 Ascend910 和 Ascend950 上，INT32 Acc 移动到 FP16 Mat 时可传入 `pre_quant=0.25` 等标量，为所有列应用同一缩放系数。
Ascend910 支持 INT32 到 FP16、INT8 或 UINT8，以及 FP32 到 INT8。Ascend950 支持 INT32 或 FP32 到 FP16、BF16、INT8 或 UINT8，以及 FP32 到 HF8 或 FP8E4M3FN。
传入 FP32 标量可在运行时指定倍率，传入 INT64/UINT64 标量可直接使用打包的 FIXPIPE 控制字。
使用 `pl.tile.set_validshape` 更新 Acc 的有效形状后，将返回的句柄传给带缩放的 `tile.move`。Mat 结果会继承该有效区域。

### 逐行整数反量化（Ascend910 和 Ascend950）

| 算子 | 输入 | 结果 |
| ---- | ---- | ---- |
| `tile.dequant` | 行主序有符号 INT8 或 INT16 tile，以及 FP32 scale 和 offset 列 tile | 物理形状和有效形状均与源 tile 相同的 FP32 tile |

`pl.tile.dequant(src, scale, offset)` 生成 `pto.tdequant`，对每个有效元素计算
`(float(src[i,j]) - offset[i,0]) * scale[i,0]`。scale 和 offset 取每个有效行的第 0 列，包括形状为 `[rows, 8]` 的行主序或列主序参数 tile；
有效行数与源 tile 相同。由于 PTO ISA 指令使用同一个模板类型，scale 和 offset 必须使用相同的物理形状和布局。
系数视图（包括 reshape 和显式缩小有效形状的 subview）在降低前被复制到具有对齐物理行数且形状一致的 FP32 列 tile。
拷贝按原视图的步长读取有效系数。

两个后端均要求源 tile 的物理行按 32 字节对齐。Ascend910 根据有效列数掩蔽尾块。
Ascend950 始终读取完整的 64 元素源向量。最后一次读取需落在源 tile 的物理容量内，可以增加物理列数，也可以在有效行后预留足够的空行。
例如，对于形状为 `[16, 96]` 的张量，`pl.tile.load(src, [0, 0], [16, 128], valid_shape=[16, 96])`
会分配所需的物理列数，并读取 96 列有效数据。

### tile.move 的结果 view

推导出的结果 `TileView` 按字段分别取值：

| 字段 | 结果值的来源 |
| ---- | ------------ |
| `blayout` / `slayout` | 凡目标 space 自带 layout（`Mat`、`Acc`、`Left`、`Right`、`LeftScale`、`RightScale`），取**目标**的 implicit layout；扁平 space（`Vec`、`Bias` 等）则沿用源 tile 的 effective layout。两者都可由 `blayout` / `slayout` kwarg 覆盖 |
| `fractal` | **目标** space 的分块（boxing）粒度：`Acc`（L0C，NZ 分形）为 1024，MX scale tile 为 32，其余为 512。窄化例外是承载字节型 MX scale 的 Vec→Vec 重排或 Vec→Mat 跨核暂存 move，此时保留源的 32-byte scale box |
| `valid_shape` / `pad` | 从源带过来 |
| `stride` / `start_offset` | 丢弃 —— 目标是稠密缓冲区 |

layout 来自目标，因为它描述的是目标缓冲区如何分块，由
`tile_view_semantics::GetImplicitTileLayout` 提供。`Right` 仍需就地覆盖：L0B 要求
`blayout=row_major`，而 `[N, 1]` 形状的 implicit `blayout` 是 `col_major`。

`tile.move` 自己把目标 `memory_space` 打到推导出的类型上（参见
[类型](02-types.md#tiletype) 中的 `TileType` 契约），因此当结果 view 与目标 space 的
implicit view 一致时会折叠为 `nullopt` —— 这与
[`InferTileMemorySpace`](../passes/22-infer_tile_memory_space.md) 为重新定型的 tile
刷新的 per-space implicit view 是同一套。

`tile.move` 不支持原地执行：在同一 memory space 内，源和结果必须解析到不同地址。
PyPTO 与 DSA-RP 规划器会落实该约束；如果显式 MemRef 绑定或手工构造的 IR 仍留下
同地址 move，baked-address PTO codegen 会直接报错。

### 共享存储与结果视图

在 PTOAS 内存规划下，shape 或 layout 不同的变量可以共享一个 MemRef。每个变量
仍保留自己的 `TileType`：共享存储不意味着变量的 shape 相同。对于普通 tile 输出，
包括 tuple 输出和合并 `if` 分支结果的复制，codegen 会选择符合结果变量类型的
目标视图。例如，`[32, 1]` 的结果与 `[1, 32]` 的 allocation 共享存储时，仍通过
`[32, 1]` 的视图写入。后续使用该结果时继续使用选定的视图。

需要新建目标视图时，codegen 在原存储上生成 `pto.treshape`，不增加 allocation。
此时目标的有效 `valid_shape` 必须在编译时已知，因为 `pto.treshape` 没有传入
运行时有效范围的 operand。已有类型兼容的绑定继续使用原路径，包括有效范围为
动态值的情况。原地操作、显式视图操作和 `tile.set_validshape` 保留各自的绑定
语义。此处理不增加任意 dtype 或 layout 转换的支持；既有算子及 PTO 视图的限制
仍然适用。

在 PTOAS 内存规划下，如果选中的存储或结果使用打包类型 `FP4E2M1X2`，codegen
会拒绝新建目标 `pto.treshape`。这类共享别名应使用 `PYPTO` 或 `DSA_RP`
显式地址内存规划。物理配置已经匹配的目标仍可直接使用，无需额外视图。

### reshape 与有效区域（valid region）

reshape 是零拷贝视图，无法凭空产生数据：`tensor.reshape` 与 `tile.reshape` 共用
同一条规则，把源的 `valid_shape` 映射到目标 shape，且绝不扩大。有效区域只能表示为
以原点为锚的矩形框，因此并非所有源区域都能在重新切分后保留：

| 源区域 | 结果 |
| ------ | ---- |
| 完全有效 | `new_shape` —— 会被规范化掉，不产生 view，已有程序不受影响 |
| 可证明为空 | 全零矩形框 |
| 仅增删完全有效的单位轴 | 保留的轴按 1:1 映射，可精确保留任意矩形 |
| 目标 shape 以同样方式切分缓冲区 | `new_shape` 中覆盖同一批元素的矩形框（若存在） |
| 其他情况 | **拒绝** —— `valid_shape` 无法描述 reshape 后的区域 |

最后一条规则把有效区域读作它填充的若干**连续段（run）**。相邻的源轴只要满足
“低位轴完全有效”或“高位轴被钉死在单个坐标上”，就属于同一段；否则高位轴的
stride 会残留在区域中并把它切开。每一段都是自身容量的一个扁平前缀，因此当
`new_shape` 把自己的维度分成同样的段、且每段前缀都落在维度边界上时，区域即可
精确映射。对于静态区域这条规则是**精确的**：当且仅当 `new_shape` 下存在某个矩形框
表示完全相同的元素集合时才接受。

因此 `[8, 16]` valid `[5, 16]` 是单段情形（80 个元素的扁平前缀），可映射为
`[16, 8]` valid `[10, 8]` 或 `[128]` valid `[80]`，而 `[4, 32]` 会被拒绝 ——
80 个元素不是整数行（每行 32）。`[2, 2, 2]` valid `[2, 1, 2]` 是两段情形
`2 | 4` —— 扁平元素集合为 `{0, 1, 4, 5}`，根本不是前缀 —— `[2, 4]` 可以把它写成
valid `[2, 2]`，而 `[8]` 没有每 4 个元素一次的维度边界，无法表示。
`[8, 16]` valid `[8, 5]` 切分为 `8 | 16`，`[16, 8]` 无法按同样方式重新分组，因此
被拒绝。`tensor.reshape` 可选的第三个 `valid_shape` 操作数只能*收窄*推导出的区域，
不能声称拥有该区域之外的数据。

符号化 extent 会削弱规则能证明的范围，但本身并不导致拒绝：**任何**一段都可以原样
携带符号化的*有效* extent —— 只要它所在段的目标维度步长恰好等于该段的 trailing
volume。因此 `[4, 2, 8]` valid `[v, 1, 8]` 即便切分为 `4 | 16` 两段，仍可映射为
`[4, 16]` valid `[v, 8]`。必须是静态的是用来度量区域的*物理*几何：目标各维 extent、
每段自由轴以下的各维 extent、符号化路径上自由轴本身（其维度必须可证明足够宽），
以及区域切分为多段时每一段的容量。达不到这些条件时一律拒绝而不做猜测。

**恒等** `tile.reshape`（目标形状与源形状相同）还会保留源的 layout 三元组
（`blayout` / `slayout` / `fractal`）及其已解析的内存空间，而不是按形状重新推导 layout。
重新推导得到的是与空间无关的扁平 layout；`NormalizeImplicitTileView` 只会为可折叠的
view 兜底，而被收窄、带 pad 或声明了 `compact` 的 Acc 盒永远不可折叠——扁平 layout 于是
被固化下来，其读者会把 L0C 当作普通 row-major 缓冲区来遍历（issue #2470）。

**数据流：** `TensorType (DDR) → tile.load → TileType (Unified Buffer) → tile.{ops} → TileType → tile.store → TensorType (DDR)`

### 掩码模式

`*.gather_mask` / `*.scatter_mask` 使用编译期 `MaskPattern`（`pl.tile.MaskPattern`，整数取值 1–7，与硬件 `VREDUCEv2` 的 pattern mode 一致）按行标记列的一个子集（模式名**从右往左**读，最右位对应列 0）。同一标记集合驱动两个算子做**相反方向**的操作。**`gather_mask`** *选择并紧凑*：从宽输入中读取被标记的列，紧凑写入较窄输出的前若干列（`out_cols = cols / stride`）；这是真实的 pto-isa 指令（`pto.tgather` 掩码形式），A2/A3 **与 A5** 均支持。**`scatter_mask`** *放置并扩展*：把紧凑输入写入更宽 `dst` 的被标记列（`dst_cols = cols * stride`），未标记列保留 `dst` 原值（DPS）；这是 **PyPTO codegen 层形式，并非独立的 pto-isa 指令** —— 不存在 `pto.tscatter` 掩码指令（与 gather 不同）—— PyPTO 为 A2/A3 / CPU-sim 类下降路径发射它。例如对 `[a0 a1 a2 a3 a4 a5 a6 a7]`：gather `P0101 → [a0 a2 a4 a6]`；对 `[s0 s1 s2 s3]` 做 scatter `P0101 → [s0 · s1 · s2 · s3 ·]`（`·` 表示保留的 `dst`）。

| 模式 | 整数 | 标记列 `c` 的条件 | 被标记的列 | 步长 |
| ---- | ---- | ----------------- | ---------- | ---- |
| `P0101` | 1 | `c % 2 == 0` | 0, 2, 4, … | 2 |
| `P1010` | 2 | `c % 2 == 1` | 1, 3, 5, … | 2 |
| `P0001` | 3 | `c % 4 == 0` | 0, 4, 8, … | 4 |
| `P0010` | 4 | `c % 4 == 1` | 1, 5, 9, … | 4 |
| `P0100` | 5 | `c % 4 == 2` | 2, 6, 10, … | 4 |
| `P1000` | 6 | `c % 4 == 3` | 3, 7, 11, … | 4 |
| `P1111` | 7 | 全选 | 全部 | 1 |

最后一维须能被步长整除。`gather_mask` 另接受可选的同位宽 `output_dtype`（按位重解释，而非数值转换）。参考：gather 的选择语义见 `pto-isa` 的 `MaskSelect`（`include/pto/cpu/TGather.hpp`）；pypto 类型推导见 `src/ir/op/tile_ops/gather.cpp`（gather）/ `src/ir/op/tile_ops/scatter.cpp`（scatter）。

### 使用示例

```python
from pypto.ir.op import tile

ib = IRBuilder()
with ib.function("tile_computation") as f:
    input_a = f.param("input_a", ir.TensorType([128, 128], DataType.FP32))
    input_b = f.param("input_b", ir.TensorType([128, 128], DataType.FP32))
    output = f.param("output", ir.TensorType([128, 1], DataType.FP32))
    f.return_type(ir.TensorType([128, 1], DataType.FP32))

    # Load, compute, reduce, store
    tile_a = ib.let("tile_a", tile.load(input_a, [0, 0], [32, 128]))
    tile_b = ib.let("tile_b", tile.load(input_b, [0, 0], [32, 128]))
    tile_mul = ib.let("tile_mul", tile.mul(tile_a, tile_b))
    tile_sqrt = ib.let("tile_sqrt", tile.sqrt(tile_mul))
    # row_sum 折叠最后一轴 -> [32, 1]。scratch tile 必须与输入 dtype 和 rank 相同，
    # 且每一维都不小于输入的对应维度。
    tmp_tile = ib.let("tmp_tile", tile.create([32, 128], DataType.FP32))
    tile_sum = ib.let("tile_sum", tile.row_sum(tile_sqrt, tmp_tile))
    result = ib.let("result", tile.store(tile_sum, [0, 0], output))
    ib.return_stmt(result)
```

### A5 逐行量化

`tile.quant(src, scale[, offset])` 返回与源 tile 的物理形状和有效形状一致的 8 位 Vec
tile。源 tile 为行主序无分形 FP32，物理列数须为 32 的倍数。每次原生加载读取 64 个
FP32 元素，因此物理列数必须覆盖向上对齐到 64 的有效列数。有效列数为动态值时，物理列数
须为 64 的倍数。可以通过带填充的 tile 加载和 `valid_shape` 保留较小的有效列数。
Scale 和可选的 offset 为列主序无分形 FP32 列 tile，每个有效源行对应一个参数。两个参数的物理
类型须一致。

对称形式使用 `pto.tquant` 的 `INT8_SYM`，将 `src * scale` 舍入并饱和到 INT8。
非对称形式使用 `INT8_ASYM`，将 `src * scale + offset` 舍入并饱和到 UINT8。
两种形式均采用最近偶数舍入。

## 类型化 Buffer 逐元素配方 {#typed-buffer-elementwise-recipes}

`backend/common/buffer_elementwise_recipes` 是逻辑到 Buffer 转换、显式操作数约束及
原生助记符共用的生产表。`LowerTileToBuffer` 选择类型化配方 (typed recipe) 并创建
实际的 Buffer 调用。直接 PTO 发射读取同一张表，不重建 Tile IR、不调用旧回调，
也不选择存储位置。此表独立于旧后端回调注册。

| 逻辑算子 | Buffer 算子 | 原生指令 | 输入 |
| -------- | ----------- | -------- | ---- |
| `tile.add` | `buffer.add` | `pto.tadd` | 2 |
| `tile.mul` | `buffer.mul` | `pto.tmul` | 2 |
| `tile.sub` | `buffer.sub` | `pto.tsub` | 2 |
| `tile.div` | `buffer.div` | `pto.tdiv` | 2 |
| `tile.maximum` | `buffer.maximum` | `pto.tmax` | 2 |
| `tile.minimum` | `buffer.minimum` | `pto.tmin` | 2 |
| `tile.abs` | `buffer.abs` | `pto.tabs` | 1 |
| `tile.exp` | `buffer.exp` | `pto.texp` | 1 |
| `tile.sqrt` | `buffer.sqrt` | `pto.tsqrt` | 1 |
| `tile.neg` | `buffer.neg` | `pto.tneg` | 1 |
| `tile.relu` | `buffer.relu` | `pto.trelu` | 1 |
| `tile.log` | `buffer.log` | `pto.tlog` | 1 |
| `tile.recip` | `buffer.recip` | `pto.trecip` | 1 |
| `tile.adds` | `buffer.adds` | `pto.tadds` | buffer, scalar |
| `tile.subs` | `buffer.subs` | `pto.tsubs` | buffer, scalar |
| `tile.muls` | `buffer.muls` | `pto.tmuls` | buffer, scalar |
| `tile.divs` | `buffer.divs` | `pto.tdivs` | buffer, scalar |
| `tile.maximums` | `buffer.maximums` | `pto.tmaxs` | buffer, scalar |
| `tile.minimums` | `buffer.minimums` | `pto.tmins` | buffer, scalar |
| `tile.lrelu` | `buffer.lrelu` | `pto.tlrelu` | buffer, scalar |
| `tile.full` | `buffer.full` | `pto.texpands` | scalar |

每个调用以最终操作数表示目标，并返回 `Void`。源读取数据和元数据；目标写入
有效数据区域并读取元数据。这不保证整个分配已初始化。所有 buffer 操作数必须具有
相同的物理描述符；广播和部分合并语义由独立配方处理。这些算子仅供编译器内部
使用，不新增公开 DSL 函数。

除 `add`、`mul` 外的配方要求 FP32、1 或 2 维、静态 valid 范围、
稠密行主序 Vec 存储、`none_box`、fractal 512，并且没有 padding 或 compact 模式。
其 dtype 约束不会继承原生描述符格式化器的 FP16 支持。`add`/`mul` 要求
FP16/FP32/INT32 操作数。自动转换及普通 GM 传输支持静态二维
FP16/BF16/FP32/INT32 描述符；BF16 算术需要独立的原生配方。
Ascend910 与 Ascend950 都使用这些契约。

公开 `tile.full` 包装器同时接受数值字面量和已解析的标量常量，位置参数与关键字参数
得到一致结果。浮点目标的整数占位常量使用 `ConstFloat`；显式指定类型的常量保留
原始 dtype，直到降低阶段转换。Python 打印器将 `tile.full` 填充常量输出为
`pl.const(value, dtype)`，使打印后重新解析仍保留填充值自身的 dtype，而不依赖 tile
的 dtype。运行时填充值仍不支持。

在 Ascend950 上，Tile 后端用标量逐元素写入来填充 INT64 或 UINT64 tile。A5 的向量广播指令最多支持 32 位整数元素。

在 Buffer call 边界，标量操作数必须匹配目标元素 dtype，且不具有内存效果。
降低阶段在构造该 call 之前转换受支持的源标量表达式，为有符号整数、
INDEX、FP16、BF16 和 FP32 插入显式 `Cast`；INDEX 先转换为 INT64。
其他标量源类型仍不支持。`tile.full(shape, dtype=..., value=...)` 的 shape/dtype
用于选择目标，随后生成 `buffer.full(value_f32, destination)`。代码生成不修复标量类型：

```python
# Logical input: result = tile.adds(value, count_i32)
scalar_f32 = ir.Cast(count_i32, DataType.FP32, span)
# Buffer IR diagnostic notation; the internal op has no public DSL wrapper.
buffer.adds(value_buffer, scalar_f32, result_buffer)  # -> Void
```

`div`、`log`、`recip` 保留可选布尔 kwarg `high_precision`。配方选择相应的原生
精度属性，false 使用原生默认值，不隐式引入 workspace、复制或分配。`recip`
要求源与目标存储不重叠，构造时拒绝两个位置使用同一句柄。`BufferIR` 验证对
表中每个配方检查不同句柄的已分配范围：拒绝部分重叠，仅支持精确原地执行的
配方可接受完全相同的窗口。独立的无地址分配不重叠；未知存储来源或位置需要
后续配方。常量标量地址定义通过记忆化及整数位宽检查求值。直接发射消费此已
验证约束，不执行分配或别名分析。

表中配方接受 valid extent 为静态或运行时（`-1`）的稠密描述符；原生指令读取每个句柄
当前的 valid 元数据，执行时各操作数的元数据必须一致。

整数/位运算、`rsqrt` 及其可选 workspace、部分合并、广播、归约、
随机生成和其他布局仍属于独立迁移工作。公开 API
`backend.get_buffer_elementwise_recipe_names()` 从实际生产表返回排序的独立快照。
列出的名称仅代表上述受限配方，不代表逻辑算子的全部形式。测试覆盖公开流水线
转换、二进制往返、BufferIR 验证、显式目标身份和原生编译；这些验证不替代设备
数值验收。

## Ascend950 MX 存储要求 {#ascend950-mx-storage}

依据 [asc_mmad_mx 规格](https://asc.gitcode.com/api/SIMD-API/c_api/cube_compute/mmad_compute/asc_mmad_mx.html)，硬件维度按逻辑元素数计算，而不是 FP4 打包后的载体字节数。

- 指令 M/N 使用有效维度，仅存储空间的 M/N 向上补齐至 16 的倍数。指令 K 须按 64 对齐。K 存在尾块时，A/B 补齐区域置零，以补齐后的 K 作为有效 K，scale 覆盖全部 K/32 个分组。
- 指令字段范围为 0 至 4095，零值对应硬件空操作。PyPTO 要求非空有效区域（1–4095，K 为 64 的倍数）；符号有效维度也须满足该契约。
- FP8 的 L0A/L0B 数据分形分别为 16×32 / 32×16，FP4 为 16×64 / 64×16；FP32 Acc 为 16×16，E8M0 scale 为 16×2 / 2×16。当前 PyPTO FP4 更严格的搬运约束并非硬件的 M/N 对齐要求。
- FP8 A/B 地址按 1024 字节对齐，FP4 按 512 字节对齐；Acc 按 1024、Bias 按 64 字节对齐。scale 地址为对应数据字节地址除以 16。L0A/L0B 各 64 KiB、各自 scale buffer 各 4 KiB、L0C 256 KiB、Bias 4 KiB。这些是内存分配和放置要求，而非 shape 推导检查。

FP8 B 侧转置搬运的粒度受 [asc_copy_l12l0b](https://asc.gitcode.com/api/SIMD-API/c_api/cube_datamove/cube_compute_load/asc_copy_l12l0b_2d_arch_3510.html) 约束，比 MX 指令本身更严格。Tensor 路径保留所需的 32 列物理 padding；Tile 路径在兼容搬运布局下可使用 16 列存储。

Tensor 降级依据生产者与消费者布局确定 FP8 RHS 存储。平坦 FP8 Vec tile 的物理行跨度须为 32 字节的倍数，cast 和 transpose 会在 MX 桥接前分配满足要求的输入和输出。
连续 GM 数据的 reshape 直接加载新视图；片上 row-major 数据按完整字节对重排到补齐后的行跨度。同逻辑形状的 reshape 保留底层存储和结果的有效范围。
GM 句柄保留原始描述符；共享值的向量和矩阵消费者各自加载或使用相应视图。Transpose 交换有效范围，逐元素操作统一输入的补齐形状。B 与 scale 共享物理 N，有效 N 保持原逻辑范围。

## 加载 MX scale 到已有 tile

在 A5 上，`tile.gather_row(dst, src, dst_offset, src_offset, shapes)` 可将稠密
`MX_A_ND` FP8E8M0 源窗口加载到已有的 A/ZZ Mat tile。偏移使用 `[row, group]`，
`transpose` 须为 `False`。`shapes` 和 `valid_shape` 描述本次传输。返回值是整个
目标 tile 的别名，每次写入保留其他区域。分布式源使用当前 rank 的本地 tensor。

源和目标都必须连续且完整有效。每次传输覆盖全部 group 及完整的 16×2 scale box。
源和目标的 group 偏移均为零。目标行偏移须静态且对齐到 16。动态源行偏移由调用方
保证在界内。

对于两个分离的 128 行 K page，可以先加载到同一个 A/ZZ tile，再用
`tile.transpose_view` 把相同字节解释为 B/NN。

```python
src = pl.tensor.view(k_scale, [cache_rows, 4], layout=pl.MX_A_ND)
scale_zz: pl.Tile[
    [256, 4], pl.FP8E8M0, pl.Mem.Mat,
    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
] = pl.tile.create([256, 4], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
scale_zz = pl.tile.gather_row(scale_zz, src, [0, 0], [page0 * 128, 0], [128, 4])
scale_zz = pl.tile.gather_row(scale_zz, src, [128, 0], [page1 * 128, 0], [128, 4])
right_scale = pl.tile.move(pl.tile.transpose_view(scale_zz), target_memory=pl.Mem.RightScale)
```

每次 `gather_row` 生成一条 `MX_A_ND` TLOAD，直接写入目标子区间。
