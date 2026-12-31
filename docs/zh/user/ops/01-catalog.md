# 算子目录

每个算子家族一行。每个名字都链到 [API 参考](../../api/index.md)看签名 —— 本页为何不重复它们，见 [算子](index.md)。

> **怎么读这些表：** **可达**列给出能用的最短拼法。`pl.` 表示该名字不带限定即可访问；`pl.tile.` / `pl.tensor.` 表示该算子是分层级的。标 **(t)** 的名字是为方便而重新导出到顶层的 tile 专属算子 —— `pl.load` **就是** `pl.tile.load`，不是派发器。

## 创建

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`create_tensor`][pypto.language.tensor.create] | `pl.` | 分配 DDR 张量。`manual_dep=True` 让它在整个生命周期退出依赖跟踪 |
| [`create_tile`][pypto.language.tile.create] | `pl.` (t) | 分配片上缓冲区 |
| [`from_buffer`][pypto.language.tile.from_buffer] | `pl.tile.` | 基于标注为 `pl.Ptr` 的 A5 L1 预留区构造 NZ Mat 视图。`byte_offset` 默认为零。 |
| [`create_l1`][pypto.language.tensor.create_l1] | `pl.` (t) | 显式在 L1 上分配 |
| [`full`][pypto.language.tensor.full] | `pl.` | 用常量填充的张量 |
| [`arange`][pypto.language.tensor.ci] | `pl.` | 连续整数（`tensor.ci`） |
| [`random`][pypto.language.tensor.random] | `pl.` | 随机填充的张量 |
| [`tri`][pypto.language.tile.tri] | `pl.` (t) | 下三角或上三角掩码 tile；`upper=` 选边、`diagonal=` 平移，且只写有效区 |
| [`const`][pypto.language.const] | `pl.` | 带显式 dtype 的字面量 —— 见 [编译期指令](../language/05-directives.md#带类型的常量) |
| `array.create` | `pl.array.` | 分配核内数组 |

## 数据搬运

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`load`][pypto.language.tile.load] | `pl.` (t) | DDR → `Vec`（默认）或 `Mat`，经由 `target_memory=` |
| [`store`][pypto.language.tile.store] | `pl.` (t) | 片上 → DDR。Acc 卷积写回在 Ascend950 上支持 `pl.NHWC`、`pl.NCHW` 和 `pl.NCDHW`，在 Ascend910 上支持 `pl.NC1HWC0`。 |
| [`move`][pypto.language.tile.move] | `pl.` (t) | 片上 → 片上；进入 `Left` / `Right` / `Bias` 的唯一途径 |
| [`reserve_buffer`][pypto.language.system.reserve_buffer] | `pl.` | 预留 FIFO 缓冲区。用 `pl.Ptr` 接收时预留共享 Mat 存储。 |
| [`import_peer_buffer`][pypto.language.system.import_peer_buffer] | `pl.` | 导入对端 FIFO 缓冲区。用 `pl.Ptr` 接收时导入 AIC 的 Mat 预留区。 |

哪些搬运合法见 [内存与数据搬运](../language/03-memory.md)。

## 逐元素算术

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`add`][pypto.language.add] [`sub`][pypto.language.sub] [`mul`][pypto.language.mul] [`div`][pypto.language.div] | `pl.` | 二元算术；右侧给 Python 数字会选中标量操作数形式。Tensor/Tensor 与 Tile/Tile 形式的 `div` 设置 `high_precision=True` 时会在 A5 上选择速度较慢、精度较高的 PTO 路径；A2/A3 接受该参数但 PTO-ISA 会忽略它并返回默认结果，编译时会给出告警 |
| [`neg`][pypto.language.neg] [`abs`][pypto.language.abs] [`recip`][pypto.language.recip] | `pl.` | 取负、绝对值、倒数；FP16/FP32 倒数设置 `high_precision=True` 时会在 A5 上选择速度较慢、精度较高的 PTO 路径；A2/A3 接受该参数但 PTO-ISA 会忽略它并返回默认结果，编译时会给出告警 |
| [`rem`][pypto.language.tile.rem] [`rems`][pypto.language.tile.rems] [`fmod`][pypto.language.fmod] [`fmods`][pypto.language.fmods] | `pl.` | floor 取余（`rem*`）与截断取余（`fmod*`）。Tensor 操作数的 shape 和 dtype 必须一致；tile-tile 操作数的物理 shape 与 valid shape 必须一致。A2/A3 的 `rem*` 支持 FP32/INT32，`fmod*` 仅支持 FP32；A2/A3 INT32 `rem*` 的每个 source/scalar 值必须位于 PTO-ISA 闭区间 `[-2^24, 2^24]`。A2/A3 scalar 形式的 valid extent 必须可证明为正。Tile `rem` / `rems` 的 scratch 物理容量和有效容量都必须可证明足够（分别为两行 / 一行并覆盖全部 source 列），且在 A2/A3 上不得与仍存活的 source 重叠。A5 接受更宽的前端 dtype 集合。`high_precision=True` 仅适用于 FP32 tile-tile：`rem` 在 A2/A3 和 A5 上均生效；`fmod` 在 A5 上生效，在 A2/A3 上被忽略并产生编译告警 |
| [`addc`][pypto.language.tile.addc] [`subc`][pypto.language.tile.subc] [`addsc`][pypto.language.tile.addsc] [`subsc`][pypto.language.tile.subsc] | `pl.` (t) | 带进位操作数的三输入加 / 减 |
| [`part_add`][pypto.language.part_add] [`part_mul`][pypto.language.part_mul] [`part_max`][pypto.language.part_max] [`part_min`][pypto.language.part_min] | `pl.` | 分段算术 |

## 数学

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`exp`][pypto.language.exp] [`log`][pypto.language.log] | `pl.` | 指数、自然对数。`log` 的 `high_precision=True` 在 A5 上选择更慢、更高精度的 PTO 路径；A2/A3 接受该参数但 PTO-ISA 会忽略它并返回默认结果，编译时会给出告警 |
| [`sqrt`][pypto.language.sqrt] [`rsqrt`][pypto.language.rsqrt] | `pl.` | 平方根；倒数平方根。`rsqrt` 在 Tensor 和 Tile 层均默认 `high_precision=False`。Tensor 高精度由编译器分配 scratch；Tile 高精度须写 `pl.tile.rsqrt(src, tmp=tmp, high_precision=True)`（或 `pl.rsqrt(src, high_precision=True, tmp=tmp)`）。仅传 scratch 而未开启高精度会报错；A5 codegen 显式生成 `RsqrtAlgorithm::HIGH_PRECISION`。 |
| [`sin`][pypto.language.tensor.sin] [`cos`][pypto.language.tensor.cos] | `pl.` | 三角函数 |

## 比较与选择

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`cmp`][pypto.language.cmp] [`cmps`][pypto.language.tile.cmps] | `pl.` | 比较两个操作数 / 操作数与标量 |
| [`maximum`][pypto.language.maximum] [`minimum`][pypto.language.minimum] | `pl.` | 两个操作数的逐元素最大 / 最小 |
| [`maximums`][pypto.language.tile.maximums] [`minimums`][pypto.language.tile.minimums] | `pl.` (t) | 与标量的逐元素最大 / 最小 |
| [`max`][pypto.language.tile.max] [`min`][pypto.language.tile.min] | `pl.` (t) | 两个标量取最大 / 最小 —— **不是** tile 规约。规约 tile 请用 `row_max` / `col_max`（以及对应的 `min` 形式） |
| [`select`][pypto.language.tile.select] | `pl.` (t) | `out[i] = cond[i] ? a[i] : b[i]`。条件是 `cmp` / `cmps` 的掩码（若持有 0/1 值，请先比较：`cmps(v, 0, cmp_type=1)`）；任一分支可以是常量标量。不需要 scratch tile，由 lowering 补齐。两个 tile 分支的 shape、valid 范围与 dtype 必须一致 |
| [`sel`][pypto.language.tile.sel] [`sels`][pypto.language.tile.sels] | `pl.` (t) | `select` 背后 1:1 对应 TSEL / TSELS 的形式：必须传掩码，scratch tile 由调用方提供 |

## 激活

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`relu`][pypto.language.tile.relu] | `pl.` (t) | 修正线性 |
| [`prelu`][pypto.language.tile.prelu] [`lrelu`][pypto.language.tile.lrelu] | `pl.` (t) | 参数化 / 泄漏修正线性 |

## 位运算

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`and_`][pypto.language.and_] [`or_`][pypto.language.or_] [`xor`][pypto.language.xor] [`not_`][pypto.language.not_] | `pl.` | 位逻辑 |
| [`ands`][pypto.language.ands] [`ors`][pypto.language.ors] [`xors`][pypto.language.xors] | `pl.` | 与标量的位逻辑 |
| [`shl`][pypto.language.shl] [`shr`][pypto.language.shr] | `pl.` | 左移 / 右移 |
| [`shls`][pypto.language.shls] [`shrs`][pypto.language.shrs] | `pl.` | 按标量位数移位 |

## 规约

行规约折叠最后一个轴；列规约折叠第一个轴。

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`row_sum`][pypto.language.row_sum] [`row_prod`][pypto.language.row_prod] [`row_max`][pypto.language.row_max] [`row_min`][pypto.language.row_min] | `pl.` | 沿行规约 |
| [`col_sum`][pypto.language.col_sum] [`col_prod`][pypto.language.col_prod] [`col_max`][pypto.language.col_max] [`col_min`][pypto.language.col_min] | `pl.` | 沿列规约 |
| [`row_argmax`][pypto.language.row_argmax] [`row_argmin`][pypto.language.row_argmin] | `pl.` | 行极值的下标 |
| [`col_argmax`][pypto.language.col_argmax] [`col_argmin`][pypto.language.col_argmin] | `pl.` | 列极值的下标 |

若干规约接受 `tmp_tile` 参数。传入它会改变规约策略（二叉树 vs 顺序），从而改变浮点结合顺序 —— 结果是在容差内有差异，而不是错误。对部分有效 tile 的规约取决于填充值，见 [内存 § 有效形状](../language/03-memory.md#有效形状与填充)。

Tensor 的 `pl.col_sum(x, is_binary=True)` 使用编译器分配的静态二维输入 `[ceil(M/2), N]` 大小的临时缓冲区（其他形状保守使用输入大小）进行树形归约。默认 `False` 保持顺序归约。该选项改变浮点求和顺序，可能增加 UB 占用。Tile 调用方仍通过传入 `tmp_tile` 选择树形归约。

## 广播与展开

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`row_expand`][pypto.language.row_expand] [`col_expand`][pypto.language.col_expand] | `pl.` | 把被规约的轴广播回全宽 |
| [`row_expand_add`][pypto.language.row_expand_add] [`row_expand_sub`][pypto.language.row_expand_sub] [`row_expand_mul`][pypto.language.row_expand_mul] | `pl.` | 广播与算术融合 |
| [`row_expand_div`][pypto.language.row_expand_div] [`row_expand_max`][pypto.language.row_expand_max] [`row_expand_min`][pypto.language.row_expand_min] | `pl.` | 广播与除法、取最大、取最小融合 |
| [`col_expand_add`][pypto.language.col_expand_add] [`col_expand_sub`][pypto.language.col_expand_sub] [`col_expand_mul`][pypto.language.col_expand_mul] | `pl.` | 按列的对应形式 |
| [`col_expand_div`][pypto.language.col_expand_div] [`col_expand_max`][pypto.language.col_expand_max] [`col_expand_min`][pypto.language.col_expand_min] | `pl.` | 按列的除法、取最大、取最小 |
| [`row_expand_expdif`][pypto.language.row_expand_expdif] [`col_expand_expdif`][pypto.language.col_expand_expdif] | `pl.` | 与 `exp(x - m)` 融合的广播 —— softmax 的核心 |
| [`expand_clone`][pypto.language.tensor.expand_clone] [`expands`][pypto.language.expands] | `pl.` | 把一个值广播到某个形状 |
| [`fillpad`][pypto.language.fillpad] [`fillpad_expand`][pypto.language.fillpad_expand] | `pl.` | 填充无效区；可在同一步里广播 |

## 形状与布局

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`reshape`][pypto.language.reshape] | `pl.` | 重新解释维度 |
| [`transpose`][pypto.language.transpose] | `pl.` | 转置 |
| [`slice`][pypto.language.slice] | `pl.` | 子区域；也可写作 `A[0:16, :]` |
| [`concat`][pypto.language.concat] | `pl.` | 沿轴拼接 |
| [`assemble`][pypto.language.tensor.assemble] | `pl.` | 把子区域写回；也可写作 `dst[i:i+16] = src` |
| [`reinterpret_view`][pypto.language.reinterpret_view] | `pl.` | 不搬数据的重新解释 |
| [`set_validshape`][pypto.language.set_validshape] | `pl.` | 声明 tile 的有效区域 |
| [`cast`][pypto.language.cast] | `pl.` | 转换 dtype —— 可能展开成多跳链，见 [LegalizeTileCast](../../dev/passes/19-legalize_tile_cast.md) |
| [`dim`][pypto.language.tensor.dim] | `pl.` | 张量的运行期维度 |
| [`read`][pypto.language.read] [`write`][pypto.language.write] | `pl.` | 元素访问 |

## 量化

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| `quant` | `pl.tile.` (t) | Ascend950 逐行 FP32 量化，采用最近偶数舍入及饱和。仅提供 scale 时生成对称 INT8，同时提供 offset 时生成非对称 UINT8。 |
| `quant_mx` | `pl.` (T/t) | Ascend950 block-32 动态量化，生成 FP8E4M3FN、FP8E5M2 或打包 `fp4e2m1x2` 数据及 FP8E8M0 scale。FP4 输入须为 FP16/BF16。axis1 返回 FP4 `[M,K/2]`，axis0 将 `[N,K]` 转置为 `[K,N/2]`。两个轴均可选择 `quant_scale_alg="ocp"`（默认）或 `"nv"`。FP8E5M2 仅支持 OCP。Tensor 调用物化 GM 数据和 MX layout scale，tile 调用保留在片上。经 GM 暂存的 FP8/FP4 结果可供 `tensor.matmul_mx` 使用。片上 FP4 量化结果仍需显式跨核搬运，并经受支持的 Mat→Left/Right 放置后用于 tile 矩阵乘（见 [FP4](../../dev/fp4.md)）。 |
| `quant_mx_raw` | `pl.tile.` (t) | 直接使用 Ascend950 TQUANT，返回 FP4E2M1X2 或 INT8 数据及原始 UINT8 指数。axis1 每 32 个有效列分为一组。有列填充时，使用 `canonical_axis1=True` 并保证至少两行有效。FP4 要求物理列数为 64 的倍数。axis0 每 32 个有效行分为一组。设置 `interleave=True` 可交错存储 axis0 的相邻指数对，此时物理行数和有效行数均须为 64 的倍数。分别为 `max` 和 `scaling` 分配起始地址按 32 字节对齐的只写工作区。详见 [MX 工作区容量](../../dev/fp4.md#mx-quantization)。 |
| `dequant` | `pl.tile.` (t) | Ascend910 和 Ascend950 有符号 INT8/INT16 逐行反量化为 FP32，每个有效行使用一个 FP32 scale 和 offset。 |
| `tmov_x2zz` | `pl.` (t) | Ascend950 指数 X-to-ZZ 布局转换（UINT8）。`tmp` 为只写 workspace；axis1 需 `dst_rows`/`dst_cols` 指定 ZZ `[M,G]`（相对 TQUANT 扁平 exp），源可为该扁平 `[1, M*G]` 形状或已成形的 `[M,G]` 形状——已成形且行数大于 1 时必须紧凑（物理列跨度等于有效列数）。两种形式都需要 `align16(M)*G` 字节的物理容量，因为行填充会就地清零：例如 `M=17` 的已成形源物理形状为 `[32,G]`、有效形状为 `[17,G]`。通常由 `quant_mx` 降级使用，而非直接调用 |

## 线性代数

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`matmul`][pypto.language.matmul] | `pl.` | 矩阵乘；`a_trans=` / `b_trans=` 用来替代 DN 注解转置操作数。操作数类型必须成对：INT8、FP16、BF16、FP32 与自身配对，Ascend950 上还支持任意 FP8（E4M3FN / E5M2，**两种顺序**）或 HF8 配对，结果恒为 FP32 |
| [`matmul_acc`][pypto.language.matmul_acc] | `pl.` | 乘累加进已有的 `Acc` tile。操作数配对同 `matmul`；累加器使用 FP32 / INT32 结果类型 |
| [`matmul_bias`][pypto.language.tile.matmul_bias] | `pl.` (t) | 带 bias 操作数的乘法。操作数配对同 `matmul`；bias 与累加器类型一致 |
| [`batch_matmul`][pypto.language.batch_matmul] | `pl.` (t) | 批量矩阵乘，**只接受 tile 操作数**。张量请调 `pl.matmul` —— rank > 2 会在降级时派发到 `tile.batch_matmul` |
| [`gemv`][pypto.language.tile.gemv] [`gemv_acc`][pypto.language.tile.gemv_acc] [`gemv_bias`][pypto.language.tile.gemv_bias] | `pl.` (t) | 矩阵-向量形式，`M == 1`。操作数配对与 `matmul` 相同（含 Ascend950 上的 FP8 / HF8 配对）；结果、累加器与 bias 为 FP32 / INT32 |
| [`matmul_mx`][pypto.language.matmul_mx] [`matmul_mx_acc`][pypto.language.tile.matmul_mx_acc] [`matmul_mx_bias`][pypto.language.tile.matmul_mx_bias] | `pl.` (T/t) | A5 MX 块缩放矩阵乘。Tensor `matmul_mx` 使用定向的 2D data/scale tensor，返回 FP32。Tensor 支持两侧独立选择 FP8E4M3FN 或 FP8E5M2 或两侧均为打包 FP4（E2M1/E1M2，可混合）。打包 ND/DN Tensor 的形状按字节载体计，scale 和输出按逻辑维度计。Tile API 及其专有的 `_acc` 和 `_bias` 形式支持 FP8E4M3FN/FP8E5M2 的四种组合和两侧均为打包 FP4 的组合 |
| [`gemv_mx`][pypto.language.tile.gemv_mx] [`gemv_mx_acc`][pypto.language.tile.gemv_mx_acc] [`gemv_mx_bias`][pypto.language.tile.gemv_mx_bias] | `pl.` (t) | A5 单行 MX 块缩放矩阵乘，支持 FP8 配对或打包 FP4 配对。左侧向量 scale 使用 `MX_A_ND`。从 Mat 搬运到 Left 时按 512 字节整块搬运。原生 FP4 支持静态的 K 和 N 尾块。FP32 累加器有 16 个物理行和 1 个有效行。MX GEMV 与 GEMM tile 形式支持 `acc_phase=pl.AccPhase.Partial` 或 `Final`；Final 结果使用 `pl.store(..., st_phase=pl.STPhase.Final)` 消费 |

`pl.tile.matmul`、`pl.tile.matmul_acc` 和 GEMV 家族通过
`acc_phase=pl.AccPhase` 选择生产者阶段。默认 `Unspecified` 保持现有行为；
中间 K 分块使用 `Partial`，最后一个生产者的 `Final` 必须与使用
`pl.STPhase.Final` 的 store 配对：

其中 `lhs0`、`rhs0`、`lhs1` 和 `rhs1` 是预加载的 tile，`output` 是目标 tensor。

```python
partial = pl.tile.matmul(lhs0, rhs0, acc_phase=pl.AccPhase.Partial)
final = pl.tile.matmul_acc(partial, lhs1, rhs1, acc_phase=pl.AccPhase.Final)
pl.store(final, [0, 0], output, st_phase=pl.STPhase.Final)
```

Matmul 的 `acc_phase` 仅接受关键字传参；`matmul_acc` 保留现有 `init_cond`
位置，两者可一起使用。final 结果必须在同一个直线控制流区域内恰好排空一次；
在这次 store 之前，只允许普通 SSA 别名转发该结果，其他操作不得消费它。条件执行或重复执行时，应把完整配对放在同一个分支或
循环体内。自动 K 切分只给最后一个物理 K 分块分配 `Final`。选择阶段不会删除
编译器的其他同步，也不意味着已经获得性能提升。

## Gather、Scatter、排序

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`gather`][pypto.language.tensor.gather] [`gather_row`][pypto.language.tensor.gather_row] | `pl.` | 按索引 gather |
| [`paged_gather`][pypto.language.tensor.paged_gather] | `pl.` | 跨分页布局 gather |
| [`gatherb`][pypto.language.tile.gatherb] | `pl.` (t) | 按 UINT32 字节偏移 gather 32 字节块；一列偏移展开成 `32 / sizeof(output_dtype)` 个元素 |
| [`mgather`][pypto.language.tile.mgather] | `pl.` (t) | 按索引 tile 从 DDR 张量 gather 行，带 `coalesce=` 与 `gather_oob=` 策略 |
| [`scatter`][pypto.language.tensor.scatter] [`scatter_update`][pypto.language.tensor.scatter_update] | `pl.` | 按索引 scatter；原地更新 |
| [`mscatter`][pypto.language.tile.mscatter] | `pl.` (t) | 带掩码的 scatter |
| [`sort32`][pypto.language.tensor.sort32] [`mrgsort`][pypto.language.tensor.mrgsort] | `pl.` | 对 32 元素组排序；归并已排序段 |

## Block 身份

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`get_block_idx`][pypto.language.tensor.get_block_idx] | `pl.` | `pl.spmd` 下本 block 的索引 |
| [`get_block_num`][pypto.language.tensor.get_block_num] | `pl.` | block 总数 |
| [`get_subblock_idx`][pypto.language.tensor.get_subblock_idx] | `pl.` | `pl.split_aiv` 下的 AIV lane 索引 |

## 跨核传输

混合 kernel 的接口 —— AIC 与 AIV 在同一个 InCore 函数内协作。

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| [`tpush_to_aiv`][pypto.language.system.tpush_to_aiv] [`tpush_to_aic`][pypto.language.system.tpush_to_aic] | `pl.` | 向对端核发送 Tile |
| [`tpop_from_aic`][pypto.language.system.tpop_from_aic] [`tpop_from_aiv`][pypto.language.system.tpop_from_aiv] | `pl.` | 取得对端发送的 Tile |
| [`tfree_to_aic`][pypto.language.system.tfree_to_aic] [`tfree_to_aiv`][pypto.language.system.tfree_to_aiv] | `pl.` | 将 Tile 槽归还给生产端 |
| [`talloc_gm_entry_to_aiv`][pypto.language.system.talloc_gm_entry_to_aiv] [`talloc_gm_entry_to_aic`][pypto.language.system.talloc_gm_entry_to_aic] | `pl.` | 取得 GM FIFO 槽的可写视图 |
| [`tpush_gm_entry_to_aiv`][pypto.language.system.tpush_gm_entry_to_aiv] [`tpush_gm_entry_to_aic`][pypto.language.system.tpush_gm_entry_to_aic] | `pl.` | 通知对端 GM 槽已写好 |
| [`tpop_gm_entry_from_aic`][pypto.language.system.tpop_gm_entry_from_aic] [`tpop_gm_entry_from_aiv`][pypto.language.system.tpop_gm_entry_from_aiv] | `pl.` | 等待并取得对端 GM 槽的可读视图 |
| [`tfree_gm_entry_to_aic`][pypto.language.system.tfree_gm_entry_to_aic] [`tfree_gm_entry_to_aiv`][pypto.language.system.tfree_gm_entry_to_aiv] | `pl.` | 完成最后一次读取后归还 GM 槽 |
| [`aic_initialize_pipe`][pypto.language.system.aic_initialize_pipe] [`aiv_initialize_pipe`][pypto.language.system.aiv_initialize_pipe] | `pl.` | 建立跨核管道 |
| `CtrlPipe` `CtrlAivs` `CtrlMerge` | `pl.` | 配置 A5 标量 FIFO、参与的 AIV 和归并方式 |
| `tpush_ctrl_to_aic` `tpush_ctrl_to_aiv` | `pl.` | 向对端发送一个 UINT32 值 |
| `tpop_ctrl_from_aic` `tpop_ctrl_from_aiv` | `pl.` | 从对端接收一个 UINT32 值 |
| `tfree_ctrl_to_aic` `tfree_ctrl_to_aiv` | `pl.` | 释放已消费的控制 FIFO 槽位 |
| `set_quant_scalar` `set_quant_vector` | `pl.` / `pl.system.` | 设置 FP32 标量或 packed 64-bit 向量 Fixpipe 控制字 |
| [`aiv_shard`][pypto.language.tile.aiv_shard] [`aic_gather`][pypto.language.tile.aic_gather] | `pl.` | 在 AIV lane 间分片 / 在 AIC 上聚回 |
| `AUTO` | `pl.` | 由编译器选择管道参数的哨兵值 |

push 与 pop 必须**配对**，且每次 pop 都必须有对应的 `tfree`。用法见 [混合 kernel 教程](../tutorials/03-mixed-kernel.md)；机制见 [TPUSH/TPOP](../../reference/pto-isa/01-tpush_tpop.md) 与 [ExpandMixedKernel](../../dev/passes/26-expand_mixed_kernel.md)。

## 任务与依赖

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| `set_outer_calendar_hash` | `pl.system.` | 选择本次 CHIP 执行的[顶层 Calendar 桶号](../execution/01-run.md) |
| [`submit`][pypto.language.submit] [`spmd_submit`][pypto.language.spmd_submit] | `pl.` | 派发 kernel 并捕获其生产者 TaskId |
| `deps=` | `pl.at`、内联捕获形式 `pl.spmd` | 添加严格 TaskId 依赖；deferred waiter 使用同一条依赖路径 |
| [`no_dep`][pypto.language.tensor.no_dep] | `pl.` | 让单个任务的单个实参退出依赖跟踪 |
| [`dump_tag`][pypto.language.tensor.dump_tag] | `pl.` | 标记张量做选择性 dump |

见 [作用域与放置](../language/04-scopes.md)。

## 数组

| 算子 | 可达 | 作用 |
| ---- | ---- | ---- |
| `array.create` | `pl.array.` | 分配 |
| `array.get_element` | `pl.array.` | 读取；也可写作 `arr[i]` |
| `array.update_element` | `pl.array.` | 函数式更新；也可写作 `arr[i] = v` |

## 分布式

`pypto.language.distributed`（约定简写 `pld`）承载集合通信与远程原语。完整参考见[分布式编程](../distributed/index.md)；教程见[distributed/00-model.md](../distributed/00-model.md)。

### 功能矩阵

| 操作 | API | 模式 | ReduceOp | Atomic | 支持的 dtype | 说明 |
| ---- | --- | ---- | -------- | ------ | ------------ | ---- |
| AllReduce | [`pld.tensor.allreduce`][pypto.language.distributed.op.tensor_ops.allreduce] | `mesh` 和 `ring`（InCore、CHIP、HOST） | `Sum`、`Max`、`Min`、`Prod`（HOST 和 CHIP ring 仅支持 `Sum`） | — | FP16、FP32（HOST 和 CHIP ring 仅支持 FP32） | HOST 两种模式均使用静态 `core_num`。CHIP 两种模式均支持运行时 INT16 核数，要求显式传入信号。 |
| AllGather | [`pld.tensor.allgather`][pypto.language.distributed.op.tensor_ops.allgather] | — | — | — | 仅 FP32（HOST builtin）；任意 GM dtype（InCore） | 推式。输入和 target 必须是不同的 buffer。 |
| ReduceScatter | [`pld.tensor.reduce_scatter`][pypto.language.distributed.op.tensor_ops.reduce_scatter] | — | `Sum`、`Max`、`Min`、`Prod`（InCore）；仅 `Sum`（HOST builtin） | — | 仅 FP32（HOST builtin）；任意 GM dtype（InCore） | 每个 rank 在调用前将全部 NR 个数据块写入。 |
| Broadcast | [`pld.tensor.broadcast`][pypto.language.distributed.op.tensor_ops.broadcast] | — | — | — | 仅 FP32（HOST builtin）；任意 GM dtype（InCore） | Root 在调用前将数据写入。 |
| All-to-All | [`pld.tensor.all_to_all`][pypto.language.distributed.op.tensor_ops.all_to_all] | — | — | — | 仅 FP32（HOST builtin）；任意 GM dtype（InCore） | 个性化交换。输入和 target 必须是不同的 buffer。 |
| All-to-All-V | [`pld.tensor.all_to_all_v`][pypto.language.distributed.op.tensor_ops.all_to_all_v] | — | — | — | FP32、INT8（HOST/CHIP builtin）；InCore composite 无 FP32/INT8 白名单（input/target dtype 必须一致；基于 [`pld.tile.put`][pypto.language.distributed.op.tile_ops.put] 构建） | 可变长度个性化交换（`MPI_Alltoallv`）。`send_counts`/`recv_counts` 是运行期行数，由两轮 credit barrier 交换；window-as-result（无内建读回阶段）。 |
| Indexed All-to-All-V | [`pld.tensor.indexed_all_to_all_v`][pypto.language.distributed.op.tensor_ops.indexed_all_to_all_v] | — | — | — | FP32、INT8（仅 A5 URMA、L2；HOST 与 InCore 不支持） | 通过 INT32 的 `index[P,C]` 读取 `input[Nmax,H]` 的行；无打包 send buffer。`core_num` 是精确的启动宽度。 |
| Barrier | [`pld.tensor.barrier`][pypto.language.distributed.op.tensor_ops.barrier] | — | — | — | — | Signal 为 INT32，每次调用单次使用。 |
| Put | [`pld.tensor.put`][pypto.language.distributed.op.tensor_ops.put] | — | — | `None_` / `Add` | 所有 GM dtype | `dst` 必须是 window-bound。支持分块和流水线 staging。 |
| Get | [`pld.tensor.get`][pypto.language.distributed.op.tensor_ops.get] | — | — | — | 所有 GM dtype | `src` 必须是 window-bound。支持分块和流水线 staging。 |
| Notify | [`pld.system.notify`][pypto.language.distributed.op.system_ops.notify] | `AtomicAdd` / `Set` | — | — | — | 仅副作用的信号投递。 |
| Wait | [`pld.system.wait`][pypto.language.distributed.op.system_ops.wait] | `Eq` / `Ge` | — | — | — | 仅副作用的信号阻塞。 |
| Deferred Wait | [`pld.system.defer_wait`][pypto.language.distributed.op.system_ops.defer_wait] | 仅 `Ge` | — | — | INT32 signal | 注册单调 counter 条件而不让 AIV 自旋；Simpler 保持普通 waiter TaskId 未完成，后续工作使用普通 `deps=[wait_tid]`。 |
| Async GET | [`pld.tensor.get_async`][pypto.language.distributed.op.tensor_ops.get_async] | `session` | — | — | 连续 GM | A5 URMA 或 A3 RDMA（仅支持 defer）。使用源窗口创建 session。返回 `(dst_alias, event)`。 |
| Async PUT | [`pld.tensor.put_async`][pypto.language.distributed.op.tensor_ops.put_async] | `session` | — | — | 连续 GM | A5 URMA 或 A3 RDMA（仅支持 defer）。使用目标窗口创建 session。返回 `(dst_alias, event)`。 |
| Session 配置 | [`pld.system.set_session_config`][pypto.language.distributed.op.system_ops.set_session_config] | `session`, `cqe_policy`, `submit_mode`, `batch_size` | — | — | — | 仅 A5 URMA。配置后的可等待事件使用 `wait_event`，`NoCqe` 事件不单独等待。 |
| Remote Load | [`pld.tile.remote_load`][pypto.language.distributed.op.tile_ops.remote_load] | — | — | — | 任意（tile） | Tile 级跨 rank 加载。 |
| Remote Store（tile） | [`pld.tile.remote_store`][pypto.language.distributed.op.tile_ops.remote_store] | — | — | `None_` / `Add` | 任意（tile）用于 `None_`；`Add` 要求目标为 `fp32`/`bf16`/`fp16`/`int32`/`int16`/`int8`（`bf16` 需要 Ascend910 A2/A3） | Tile 级跨 rank 写入。 |
| Remote Store（tensor） | [`pld.tensor.remote_store`][pypto.language.distributed.op.tensor_ops.remote_store] | — | — | `None_` / `Add` | 所有 GM dtype；`Add` 要求目标为 `fp32`/`bf16`/`fp16`/`int32`/`int16`/`int8`（`bf16` 需要 Ascend910 A2/A3） | 将一个*计算得到*的张量级值跨 rank 写入；1:1 lower 为 [`pld.tile.remote_store`][pypto.language.distributed.op.tile_ops.remote_store]，中间没有 GM 往返。 |

## 配套示例

每类算子一个可运行文件，供表格条目不够用时查阅：

| 类别 | 示例 |
| ---- | ---- |
| 逐元素算术 | `examples/basics/02_elementwise.py` |
| 标量操作数 | `examples/basics/03_scalar_ops.py` |
| 激活函数 | `examples/basics/04_activation.py` |
| Matmul | `examples/basics/05_matmul.py` |
| 拼接 / assemble | `examples/basics/06_concat.py`、`examples/kernels/05_assemble.py` |
| 规约 | `examples/kernels/02_softmax.py`、`examples/kernels/03_normalization.py` |
| 跨核搬运 | `examples/kernels/09_mixed_kernel.py` |
| 任务与依赖 | `examples/orchestration/01_task_graph.py` |

## See Also

- [选择命名空间](00-dispatch.md) —— 这些拼法该用哪一个。
- [IR 算子](../../dev/ir/05-operators.md) —— 这些名字背后的注册表。
- [PTOAS 算子状态](../../dev/ptoas-op-status.md) —— 各后端的支持情况。
