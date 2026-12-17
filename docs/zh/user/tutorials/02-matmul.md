# 分块 matmul

> **旧 Python 接口示例：** 本页为兼容现有用法保留 `platform=` 调用，
> 这些调用会发出 `DeprecationWarning`；新代码应使用 `backend_type` 和
> `execution_mode`。参见[目标映射](../../dev/08-entry-points.md#迁移旧-platform-示例)。

第一个跑在 cube 单元上的算子，也是第一个 K 轴装不下的算子。

> **前置**：[第一个算子](00-elementwise.md)。
> **配套文件**：`examples/kernels/04_matmul_acc.py`、`examples/kernels/07_split_k.py`、`examples/kernels/08_auto_tile_matmul.py`。

## 你要做的东西

`C = A @ B`，其中 K 轴大于一个 tile，因此乘积必须跨多步累加。然后是一个用确定性换并行度的变体。

## 第 1 步：装得下的 matmul

```python
import pypto.language as pl
import torch
from pypto.runtime import RunConfig

@pl.jit
def matmul_small(
    a: pl.Tensor[[128, 128], pl.FP16],
    b: pl.Tensor[[128, 128], pl.FP16],
    c: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="matmul"):
        c[:] = pl.matmul(a, b, out_dtype=pl.FP32)
    return c

torch.manual_seed(0)
a = torch.randn(128, 128, dtype=torch.float16)
b = torch.randn(128, 128, dtype=torch.float16)
c = torch.zeros(128, 128, dtype=torch.float32)
compiled = matmul_small.compile(a, b, c, config=RunConfig(platform="a2a3sim"))
compiled(a, b, c, config=RunConfig(platform="a2a3sim"))
assert torch.allclose(c, a.float() @ b.float(), rtol=1e-2, atol=1e-2)
```

两个不是风格问题的细节：

**FP16 输入配 `out_dtype=pl.FP32`。** cube 单元以输入精度做乘法、以 FP32 做累加。要一个 FP16 累加器是白白丢精度 —— 宽着累加，必要时最后再 cast。

**容差是 `1e-2` 而不是 `1e-5`。** FP16 输入只带约 3 位十进制有效数字。拿 FP16 matmul 去和 FP32 的 torch 参考在 `1e-5` 上比，正确的代码也会挂；让容差匹配输入精度是写测试的一部分。

## 第 2 步：K 轴装不下

`A[128, 512] @ B[512, 128]` 没法把整个 K 一次搬上片。把 K 切块并累加：第一块产生累加器，其余块加进去。

```python
K_CHUNK = 128

@pl.jit
def matmul_k_blocked(
    a: pl.Tensor[[128, 512], pl.FP16],
    b: pl.Tensor[[512, 128], pl.FP16],
    c: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="k_blocked"):
        acc = pl.matmul(a[:, 0:K_CHUNK], b[0:K_CHUNK, :], out_dtype=pl.FP32)
        for k in pl.range(1, 512 // K_CHUNK):
            k0 = k * K_CHUNK
            acc = pl.matmul_acc(acc, a[:, k0 : k0 + K_CHUNK], b[k0 : k0 + K_CHUNK, :])
        c[:] = acc
    return c
```

`pl.matmul` **创建**累加器，`pl.matmul_acc` **累加进**一个已有的。这个不对称正是循环从 1 开始的原因 —— 第 0 块还没有可累加的对象。把每一块都写成 `pl.matmul_acc`、另外单独分配累加器也可行，代价是多一次初始化。

累加器在整个循环期间都留在片上，只有最后那次写出才碰 DDR —— 这正是分块 K 而非逐块存回部分积的意义。

## 第 3 步：编译器替你做的部分

`AutoTileMatmulL0` 会对装不进 cube L0 缓冲区的 matmul 重新分块，自行选择 M/N/K 的切法。这就是第 1 步为什么你一个 tile 都没命名却能跑通：形状是整体交给 `pl.matmul` 的，由该 pass 安排搬运。

值得记住的推论：**tensor 级操作数上的 `pl.matmul` 不是一条指令**，而是编译器写出来的一个循环嵌套。当你像第 2 步那样手工分块 K，你是在 K 轴上覆盖了它的选择，M/N 仍留给该 pass。`examples/kernels/08_auto_tile_matmul.py` 走了一遍自动选择与直觉选择不一致的那些情形。

## 第 4 步：split-K 及其代价

分块 K 让一个核忙过每一块。**split-K** 则给每个核自己的一段 K，让它们用原子加累加进同一个输出：

```python
KS = K // SPLITS                       # each core's slice of K

with pl.at(level=pl.Level.CORE_GROUP, name_hint="zero_init"):
    c[:] = pl.full([M, N], dtype=pl.FP32, value=0.0)
for ks in pl.parallel(SPLITS):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="split_k"):
        k0 = ks * KS
        partial = pl.matmul(a[:, k0 : k0 + KS], b[k0 : k0 + KS, :], out_dtype=pl.FP32)
        c = pl.assemble(c, partial, [0, 0], atomic=pl.AtomicType.Add)
```

片段 —— `M`、`N`、`K` 与 `SPLITS` 来自外层函数；可运行版本是 `examples/kernels/07_split_k.py`。注意与第 2 步不同：这里每个核都写**整个** `[M, N]` 输出，被切分的是 K，不是输出。

| 方面 | 代价 |
| ---- | ---- |
| 零初始化 | 输出必须先清零；原子加没有「第一个写者」 |
| 确定性 | **跨核的累加顺序不固定**，重复运行的末位可能不同 |
| 何时划算 | K 很大，而 M/N 小到单靠它们填不满这些核 |

第二行才是要掂量的。如果下游测试按位比较，或者你正在追一个数值差异，split-K 会让答案变成移动靶。当并行度比可复现性更值钱时再用它。

## Matrix precision and block scaling (A5)

普通 FP8 矩阵乘使用 `pl.matmul(a, b)`，两侧可分别选用 E4M3FN 或 E5M2。
对于二维 FP32 输入，`tf32_mode="round_even"` 或 `"round_away"` 让输入按 HF32
舍入，中点分别取偶数或远离零，累加保持 FP32。

当每 32 个 K 方向的元素共用一个缩放系数时，使用 `pl.mx.matmul_mx(a, sa, b, sb)`。
每个数据参数后紧跟自己的 FP8E8M0 系数。以逻辑尺寸 M=64、K=128、N=256 为例：

| 参数 | 逻辑形状 | 含义 |
| ---- | -------- | ---- |
| `a`、`sa` | `[64, 128]`、`[64, 4]` | 每行有 4 组 |
| `b`、`sb` | `[128, 256]`、`[4, 256]` | 每列有 4 组 |
| 返回值 | `[64, 256]` | FP32 累加结果 |

`pl.mx.quant_mx(src, group_axis=1)` 返回左操作数及系数，右操作数使用
`group_axis=0`。右侧量化的源矩阵形状为 `[N, K]`，本例为 `[256, 128]`，
对应矩阵乘中逻辑形状为 `[128, 256]` 的 B。Tensor 版本把结果放在 GM，Tile 版本可在片上交给矩阵核。
上表给出矩阵乘的逻辑维度。打包 FP4 的字节数及系数布局见[数据类型](../language/00-types.md)。
[量化与乘法示例](../../../../tests/st/runtime/ops/test_quantized_matmul_mx.py)展示了两侧分别量化时的输入排布。

若要把 FP32 结果按行量化为整数，使用 `pl.quant(src, scale)` 得到 INT8，
或用 `pl.quant(src, scale, offset)` 得到 UINT8。每行先乘缩放系数，再加可选偏移，
按最近偶数舍入并饱和到目标范围。

### MX Quantization (A5)

`pl.mx.quant_mx` 返回可供 MX 计算使用的数据和系数。若需自行管理指数布局，
`pl.tile.quant_mx_raw(src, max_workspace, scaling_workspace, group_axis=...)`
返回数据载体和 UINT8 指数。两个工作区都使用源类型，分别用于分组最大值和
缩放计算。按分组数、物理行距和展开方式预留空间，具体容量见 [Tile API](../../api/tile.md)。

将连续的左侧指数转换成 ZZ 排布时，可用
`pl.mx.tmov_x2zz(src, tmp, group_axis=1, dst_rows=M, dst_cols=G)`，
其中 `G=K/32`。源缓冲区须容纳 M 向上补齐到 16 行后的全部指数，转换会原地清零
行填充。另为 `tmp` 预留至少 `64 + ceil(M/16) * G` 字节。
[系数布局](../language/00-types.md#mx-scale-layouts-a5) · [MX 量化测试](../../../../tests/st/runtime/ops/test_quant_mx_extended.py)

### MX Matmul (A5)

将上例的两块数据和两块系数从 GM 加载到 Mat 后，可把四块布局正确的 Tile 直接传给
`pl.tile.matmul_mx`，由编译器插入搬运。若需控制搬运位置，可参考以下片段。

```python
lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
sa = pl.move(sa_mat, target_memory=pl.Mem.LeftScale)
sb = pl.move(sb_mat, target_memory=pl.Mem.RightScale)
acc = pl.tile.matmul_mx(lhs, sa, rhs, sb)
```

编译器将 LeftScale 的地址与 Left 配对，RightScale 与 Right 配对。从较大的 Mat
面板用 `pl.tile.extract` 取系数子块时，编译器可先绑定目标地址，再把系数写入该地址。
即使循环中系数值不变，复用前仍须确保当前数据地址对应的系数槽位保留了正确的内容。
[地址绑定规则](../../dev/passes/23-insert_mx_scale_addr.md) · [显式搬运示例](../../../../tests/st/runtime/cross_core/test_w2_fp4_nz_mx_scale.py)

| 计算阶段 | 调用方式 | 额外准备 |
| -------- | -------- | -------- |
| 首块带偏置 | `pl.tile.matmul_mx_bias(lhs, sa, rhs, sb, bias)` | 将 FP32 `[1,N]` 偏置从 Mat 搬入 `pl.Mem.Bias` |
| 后续 K 块 | `pl.tile.matmul_mx_acc(acc, lhs, sa, rhs, sb)` | 传入上一步的 Acc 和本块数据、系数，偏置只加一次 |

例如 K=128 分成两个 64 元素的块，每块取连续两组系数。显式标记累加阶段时，
首块传 `acc_phase=pl.AccPhase.Partial`，末块传 `acc_phase=pl.AccPhase.Final`。
在同一直线代码段中，将末块返回的 Acc 原样交给
`pl.store(acc, [0, 0], out, st_phase=pl.STPhase.Final)`，以检查并清除累加标志。
普通 `matmul_bias` 和 `matmul_acc` 省去两份 MX 系数，偏置类型与累加器一致。
单行输入可使用对应的 `pl.mx.gemv_mx`、`gemv_mx_bias` 和 `gemv_mx_acc`。

## FixPipe (A5)

以 FP32 Acc 搬出到 INT8 GM 为例。所有列共用系数时，给 `pl.tile.store` 的
`pre_quant` 传标量。逐列配置时，为 N 个源列准备 `[1,N]` 的 INT64 或 UINT64
控制表。N 必须是 16 到 512 之间的 16 的倍数。每个字的低 32 位保存 FP32 系数的位模式，INT8 输出将第 46 位置 1。
从 GM 加载到 Mat 后，调用 `pl.tile.move(words_mat, pl.Mem.Scaling)`，
把返回的 Tile 传给 `pre_quant`。若启用 `pre_relu=True`，先执行 ReLU 再缩放。

[控制字构造与写回](../../../../tests/st/runtime/ops/test_fixpipe_epilogue.py)中的
`_make_vector_scale_gm_words` 展示了逐列打包方式。这里的 Scaling 供搬出时使用，
MX 的 LeftScale 和 RightScale 则在矩阵乘时读取。

## 边界情况

| 症状 | 可能原因 | 修复 |
| ---- | -------- | ---- |
| **FP16 输入下 `allclose` 在 `1e-5` 失败** | 容差比输入精度还严 | 按 `1e-2` 比；累加器保持 FP32 |
| **相同输入多次运行结果漂移** | split-K 的原子累加顺序不固定 | 属预期 —— 需要确定性就用 K 分块 |
| **split-K 输出大了约一个倍数** | 原子循环前没清零输出 | 先在独立作用域里零初始化 |
| **累加器 dtype 被拒** | `matmul_acc` 要求累加器的 dtype | 用 `pl.matmul(..., out_dtype=pl.FP32)` 创建它 |
| **INT8 输入上 `out_dtype=pl.FP32` 被拒** | 整数操作数在 INT32 中累加，而 cube 写回只做 FP32 -> FP16/BF16 的收窄——整数累加器转到浮点 dtype 属于反量化，其 scale 在这次调用里无处安放 | 改用 `out_dtype=pl.INT32`，再在向量单元里 `pl.cast(result, pl.FP32)` |

## 本页前后的例子

| 示例 | 位置 |
| ---- | ---- |
| `examples/basics/05_matmul.py` | 一次算完的 64x64 matmul —— cube 之外什么都不做 |
| `examples/kernels/04_matmul_acc.py` | K 维分块 + 累加器 |
| `examples/kernels/07_split_k.py` | 本页收尾的 split-K 形式 |
| `examples/kernels/08_auto_tile_matmul.py` | 把 L0 tiling 决策交给编译器 |

## 下一步

[混合 kernel](03-mixed-kernel.md) —— 到目前为止都只用了 cube **或** vector 单元。现在两者同时。
