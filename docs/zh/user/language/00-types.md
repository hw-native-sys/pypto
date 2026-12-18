# 类型

> **旧 Python 接口示例：** 本页为兼容现有用法保留 `platform=` 调用，
> 这些调用会发出 `DeprecationWarning`；新代码应使用 `backend_type` 和
> `execution_mode`。参见[目标映射](../../dev/08-entry-points.md#迁移旧-platform-示例)。

PyPTO 程序里每个值都带有类型，说明它住在哪里、元素有多宽。写对注解，就是在告诉编译器该分配什么、允许做什么。

> **前置**：[编程模型 § 内存层次](../03-programming-model.md#内存层次)。

## Concept

一条类型注解里编码了三件事，值得分开看 —— 它们的失败方式不同。

**值住在哪里。** `pl.Tensor` 在 DDR，`pl.Tile` 是片上缓冲区，`pl.Scalar` 是寄存器宽度的值。这不是提示：在执行面上做张量操作、在控制面上做 tile 操作，都会被拒绝，而容器类型就是编译器判断的依据。

**元素有多宽。** dtype 常量（`pl.FP16`、`pl.INT32` …）命名一种硬件元素格式。混用是合法的，但从不隐式：没有类型提升，宽度不同的地方必须写 `pl.cast`。

**调用方可以怎么用它。** 参数方向 —— `In`（默认）、`pl.Out[...]`、`pl.InOut[...]` —— 是签名的一部分，不是约定。编译器从方向推导任务依赖，所以方向声明错了得到的是**一张错的依赖图**，而不是一个编译错误。

Shape 默认是静态的，在解析期检查。`pl.dynamic()` 让某一维退出这种检查，代价是编译器本可以从这个维度推出的一切。

## 寄存器标注（IR 基础设施）

`pl.Reg[L, dtype]` 描述寄存器值。逻辑 lane 数 `L` 必须是编译期常量，可取 1、2、4、8、64、128 或 256。
可选第三项为 `pl.RegKind.VecReg`（默认值）或 `pl.RegKind.MaskReg`。
MaskReg 必须使用 `pl.BOOL`，VecReg 禁止使用 BOOL。例如，
`pl.Reg[64, pl.FP32]` 和 `pl.Reg[64, pl.BOOL, pl.RegKind.MaskReg]`
都是合法标注。`pl.reg` 提供 `pl.reg_scope()` 内的 P0 寄存器操作；输入隐式捕获，
Reg 和局部 Scalar 不得逃逸。支持 IR 构造、验证、二进制序列化和 DSL 文本往返。
VF 后端编译仍需 PR3；参见[寄存器操作](../../dev/language/06-register-operations.md)。

## Quickstart：读懂一个签名

<!-- doctest: setup -->
```python
import pypto.language as pl
import torch
from pypto.runtime import RunConfig

CFG = RunConfig(platform="__PLATFORM__")
torch.manual_seed(0)
```

<!-- doctest: run -->
```python
M = pl.dynamic("M")                       # an axis whose extent varies at run time


@pl.jit.incore
def scale_rows(
    x: pl.Tensor[[M, 128], pl.FP16],                    # In (default): read-only, DDR
    acc: pl.InOut[pl.Tensor[[M, 128], pl.FP32]],        # read-write, DDR
    out: pl.Out[pl.Tensor[[M, 128], pl.FP32]],          # write-only, DDR
    factor: pl.Scalar[pl.FP32],                         # scalar, passed by value
):
    tx = pl.load(x, [0, 0], [64, 128])
    scaled = pl.mul(pl.cast(tx, pl.FP32), factor)
    acc = pl.store(pl.add(pl.load(acc, [0, 0], [64, 128]), scaled), [0, 0], acc)
    out = pl.store(scaled, [0, 0], out)
    return acc, out


@pl.jit
def apply_scale(
    x: pl.Tensor[[64, 128], pl.FP16],
    acc: pl.InOut[pl.Tensor[[64, 128], pl.FP32]],
    out: pl.Out[pl.Tensor[[64, 128], pl.FP32]],
):
    acc, out = scale_rows(x, acc, out, 2.0)             # the dynamic axis binds to 64 here
    return acc, out


x = torch.randn(64, 128, dtype=torch.float16)
acc = torch.randn(64, 128, dtype=torch.float32)
out = torch.zeros(64, 128, dtype=torch.float32)
acc_before = acc.clone()

compiled = apply_scale.compile(x, acc, out, config=CFG)
compiled(x, acc, out, config=CFG)

scaled = x.float() * 2.0
torch.testing.assert_close(out, scaled, rtol=1e-2, atol=1e-2)               # Out was written
torch.testing.assert_close(acc, acc_before + scaled, rtol=1e-2, atol=1e-2)  # InOut was read *and* written
```

| 元素 | 读作 |
| ---- | ---- |
| `pl.Tensor[[M, 128], pl.FP16]` | 二维 DDR 数组，`M` 行（运行期值），128 列，半精度 |
| `pl.InOut[...]` | kernel 既读又写 —— 编译器会把它同时排在此前的写者和读者之后 |
| `pl.Out[...]` | kernel 只写。在写入前读一个 `Out` 参数读到的是未定义内存 |
| `pl.Scalar[pl.FP32]` | 单个值，不是缓冲区 |
| `M = pl.dynamic("M")` | 该维编译期未知，每次启动时绑定 |

通过原生运行时传入 host tensor 时，`Out` 不会上传缓冲区的初始内容，未写入的
元素没有定义。如果 kernel 只更新部分输出，并要求保留其余 host 数据，应将
该参数声明为 `InOut`，外层入口和被调用函数也应保持这一契约。

## Mechanics

### 数据类型

| 常量 | 位宽 | 说明 |
| ---- | ---- | ---- |
| `pl.BOOL` | 1 | |
| `pl.INT4` / `pl.UINT4` | 4 | |
| `pl.INT8` / `pl.UINT8` | 8 | |
| `pl.INT16` / `pl.UINT16` | 16 | |
| `pl.INT32` / `pl.UINT32` | 32 | |
| `pl.INT64` / `pl.UINT64` | 64 | |
| `pl.FP16` | 16 | IEEE 半精度 |
| `pl.BF16` | 16 | Brain float |
| `pl.FP32` | 32 | IEEE 单精度 |
| `pl.fp4e2m1x2` / `pl.FP4E2M1X2` | 8 | 每字节打包两个 E2M1 值；shape 按字节载体计数 |
| `pl.fp4e1m2x2` / `pl.FP4E1M2X2` | 8 | 每字节打包两个 E1M2 值；shape 按字节载体计数 |
| `pl.FP8E4M3FN` / `pl.FP8E5M2` | 8 | MXFP8 数据格式 |
| `pl.FP8E8M0` | 8 | MX 块缩放指数 |
| `pl.HF4` / `pl.HF8` | 4 / 8 | 海思浮点格式 |
| `pl.INDEX` | 64 | 索引运算 —— 循环变量、维度 |
| `pl.TASK_ID` | — | 已派发任务的生产者句柄 |

`dtype.get_byte()` 返回向上取整后的可按字节寻址元素大小。对于按字节寻址的 dtype，只要字节数是算出来的而不是写死的字面量，就用它。4-bit buffer 不能使用 `logical_elements * dtype.get_byte()`：PyPTO 会把所有语义 4-bit dtype 按每字节两个逻辑元素打包，物理大小为 `ceil(logical_elements / 2)`。

```python
nbytes = 256 * pl.FP32.get_byte()          # 1024, not 256
```

`pl.fp4e2m1x2` 与 `pl.fp4e1m2x2` 是两种不同的打包浮点格式，大写别名分别为
`pl.FP4E2M1X2` 和 `pl.FP4E1M2X2`。每个元素占用一个字节，包含两个 FP4 值。
在 IR、JIT 特化、运行时调用和序列化参数元数据中，shape、`valid_shape`、步长和
偏移均按字节载体（byte carrier）计数，不会隐式缩放维度。
旧的 `pl.FP4`、`DataType.FP4` 和 `DT_FP4` 名称已移除。

显式打包注解接受 `torch.uint8`。E2M1 还接受 `torch.float4_e2m1fn_x2`，物理 shape
保持不变；E1M2 使用 UINT8，因为 Torch 没有对应的原生 dtype。未标注的 UINT8 仍为 UINT8。
在 PyPTO 内部，调用或 submit 的实参与形参任一方为打包 FP4 时，双方 dtype 必须相同。
受支持的 UINT8/INT8 字节别名需要显式使用 `reinterpret_view`，被调用函数的注解不能创建隐式别名。

在 Ascend950 上，两种行主序打包格式均可与 BF16 相互转换：`[4,32]` 载体解码为
`[4,64]` 个数值。E2M1↔E1M2 经 BF16 转换，载体 shape 保持不变。打包要求源维度为
偶数，也接受可证明为偶数的动态 `valid_shape`，例如 `2 * n`。支持 `rint`、`round`、
`floor`、`ceil` 和 `trunc`，拒绝 `odd`。隐式编码链要求经过 BF16 后仍保留原值；
若需要中间舍入，应显式转换为 BF16。

支持 ND/DN 载体搬运和 ND 填充。DN 转换要求完整静态连续的二维 BF16/打包类型端点，
以及 PYPTO/DSA_RP 静态地址。`pl.quant_mx(..., dtype=pl.fp4e2m1x2)` 支持 FP16/BF16
输入；暂不支持 E1M2 量化。Tensor `pl.matmul_mx` 支持打包的 E2M1 和 E1M2 数据。两种格式均不支持 Ascend910/A2A3 执行。
布局、别名与内存规划器限制见 [FP4](../../dev/fp4.md)。

### 声明的标量 dtype 会做转换

带注解的标量赋值、函数实参和数值返回值使用同一套转换规则。类型相同时直接使用原值。
一端是 `pl.INDEX`、另一端是固定宽度整数（`INT8`/`INT16`/`INT32`/`INT64`、
`UINT8`/`UINT16`/`UINT32`/`UINT64`）时，双向都可以转换成声明类型。
其他标量类型不匹配时，需要显式写 `pl.cast`。

标量整数算术产生 `INDEX` 表达式，类型注解可以把结果转换成需要的位宽。

```python
v = pl.cast(i, pl.INT32) + 1                     # pl.Scalar[pl.INDEX]
v: pl.Scalar[pl.INT32] = pl.cast(i, pl.INT32) + 1 # inserts INDEX -> INT32
v: pl.Scalar[pl.INDEX] = pl.const(3, pl.INT32)    # converts INT32 -> INDEX
```

形参声明决定函数体接收到的类型。例如，下面的辅助函数收到 `INDEX` 实参时，
编译器会在调用前插入到 `INT32` 的转换。

```python
@pl.jit.inline
def layer_index(value: pl.Scalar[pl.INT32]) -> pl.Scalar[pl.INT32]:
    return value
```

标量 `Out` 实参直接写回调用方变量，因此要求实参与形参 dtype 一致。

数值返回声明对返回表达式使用同一规则。例如，辅助函数声明 `-> pl.Scalar[pl.INT32]`，
实际返回 `INDEX` 表达式时，会在返回路径上插入转换。整数窄化保留低位，
因此把 `INDEX(256)` 转成 `UINT8` 会得到零。

`@pl.program` 中函数可以按任意顺序定义。解析器先收集签名，再先解析被调用函数，
为没有写返回注解的调用推导结果类型。递归调用的结果用作标量时，需要显式返回类型。

不同固定宽度整数之间，例如 `INT32` 和 `INT64`，即使拓宽也需要显式转换。
涉及浮点、`BOOL` 和任务句柄的类型不匹配也遵循这项要求。这些标量规则同样适用于
元组中的标量元素。Tensor 和 Tile 的转换使用各自的显式操作。

### 容器类型

| 类型 | 住在 | 写法 |
| ---- | ---- | ---- |
| `pl.Tensor[[shape], dtype]` | DDR | `x: pl.Tensor[[64, 128], pl.FP32]` |
| `pl.Tile[[shape], dtype]` | 片上缓冲区（默认 Vec） | `t: pl.Tile[[64, 64], pl.FP32]` |
| `pl.Scalar[dtype]` | 值，不是缓冲区 | `s: pl.Scalar[pl.FP32]` |
| `pl.Array[extent, dtype]` | 核内标量数组 | `a: pl.Array[16, pl.INT32]` |
| `pl.Array[extent, pl.Tensor[...]]` | HOST Tensor 引用数组 | `shards: pl.Array[2, pl.Tensor[[16, 16], pl.FP32]]` |
| `pl.Tuple[T1, T2]` | — | 多值返回注解 |

`pl.TaskId` 是 `pl.Scalar[pl.TASK_ID]` 的便捷别名。

HOST 编排器可以接收多个独立绑定的 Tensor。数组长度必须为编译期正整数，所有元素的形状、
数据类型和布局必须相同。`shards[i]` 和 `pl.array.get_element(shards, i)` 都在
`0 <= i < extent` 范围内选取原 Tensor，保留其存储和维数。要让 CHIP 调用写入预分配的
元素，需在数组类型外包裹 `pl.Out` 或 `pl.InOut`。禁止用 `shards[i] = value` 替换元素绑定。
详见 [HOST 整组下发](../distributed/00-model.md#host-整组下发)。

标量数组仍然局限于函数内部。标量更新产生新的数组值并重绑名字，因此循环内的数组赋值属于循环携带值。

```python
arr = pl.array.create(16, pl.INT32)
arr[i] = value          # array.update_element — functional, rebinds arr
x = arr[i]              # array.get_element
```

### 布局

**`pl.Tensor` 注解请写运行期行主序 shape，不要写布局标记。** 布局是 IR 内部的事，pass 会从实际产生 / 消费各个视图的算子推导出来。

```python
b: pl.Tensor[[N, K], pl.FP32]              # ✅ source shape, no marker
```

只写布局的简写 `pl.Tensor[..., pl.DN]` 不被支持：它会抛 `ParserTypeError`。矩阵乘需要转置操作数时，给 `pl.matmul` 传 `a_trans=True` / `b_trans=True`，或在使用处用 `pl.transpose(x, -2, -1)` 导出转置视图。对产生 DN 的算子做切片或 reshape，会自动继承 DN。只要切片保留了末两个轴，它就保持源张量的 layout，因此对 `[N_RANKS, R, C]` 权重取首轴分片（`w[r]`）仍留在父张量的 layout 上。

**layout 注解必须在调用两端一致。** 它是对内存中字节序的断言，而不是请求转换，因此把 ND 类型的实参传给声明为 `pl.NZ`（或 MX scale layout）的形参会在第一个 pass 运行之前被类型检查拒绝：`Layout mismatch at argument 1 of call to 'nz_helper': parameter 'b' is declared NZ but the argument is ND.` 两端都标注，或者都不标注。DN 属于例外：形参无法声明 DN，DN 值是在使用处经 `pl.transpose` 导出的，把它传给声明为 ND 的形参正是预期用法，而非冲突。

`device=` dispatch 是另一个例外：host 只负责指明缓冲区发往哪张卡，因此存放 NZ 打包字节的 ND host 张量可以绑定到 device program 中声明为 `pl.NZ` 的形参。但这只对完整矩阵成立 —— host 张量本身，或保留最后两个轴完整的切片，例如 `[N_RANKS, R, C]` 堆叠张量的 rank 分片 `w[r]`。矩阵内部的窗口（对整体打包一次的 `[N_RANKS * R, C]` 权重取 `w[r * R : (r + 1) * R]`）会被拒绝：这些行在内存中连续，但它们是若干分形列块中的片段，而不是 NZ 打包的 `[R, C]`。应当对每个分片单独打包，再把分片堆叠起来。无法经由这类切片追溯到 host 形参的实参 —— 例如 reshape 的结果或新创建的张量 —— 同样会被拒绝。追溯只在发起 dispatch 的函数内部进行，因此传入辅助函数的窗口在那里表现为形参，不会被追溯回调用方。

`pl.ND` 是默认的行主序布局，不需要写出来。`pl.NZ` 声明全局内存中的字节按 PTO
原生 NZ 分形序存放。matmul 操作数 load 要求字节已打包，因此可以跳过在线 ND→NZ
转换；受支持的 Acc store 则直接产生 NZ 字节序。标注本身不会转换现有字节：shape
和切片保持逻辑形式，编译器负责推导分块后的物理描述符。要求 dtype 为整字节、
末尾矩阵平面静态且分形对齐（`shape[-2] % 16 == 0`、
`shape[-1] % (256 / dtype 位宽) == 0`），逻辑秩至少为 2。前导轴折叠进描述符唯一的
batch 槽位。

在 A2/A3 上，`pl.store(acc, offsets, out)` 还支持将有效区域完整、静态二维的
FP32 Acc tile 写入 FP32 `pl.NZ` 目标。行列均须为 16 的倍数；tile 必须从行偏移
0 开始覆盖目标的整个行轴。每次 store 只写一个 panel，列偏移和 batch 偏移必须
非负且可证明对齐。独立 panel 应写成 `[PANELS, R, C]`，逐个写回。FP32 NZ 的
C0=8，不改变 tile 的数学值。受支持的 matmul→store 链会自动沿 N 分块，并保留
完整 M 轴；原有的 K 归约分块仍可用。逻辑输出可以超过 L0C 或 store 指令的列数
上限，但每个实际 Acc tile 都必须放入后端 L0C 容量（当前 A2/A3 为 128 KiB），
且列数不超过 4095。GM 目标可以更大。若找不到保留完整 M 的合法方案，自动分块器
会报告编译诊断。无法自动改写的生产者/使用模式仍保留分配检查和最终 store 检查。
用户也可显式按列分块，每块仍须覆盖目标的完整行轴。
Atomic store、FIXPIPE epilogue 选项（`pre_quant`、
`pre_relu`）、dtype 转换、A5、Vec/Mat 源、动态或部分有效 tile 都会被拒绝。
完整范围及底层行窗口限制见
[BlockNzTensorViews](../../dev/passes/17-block_nz_tensor_views.md#accumulator-写回)。

当一个张量的行不连续时 —— 大缓冲区里的一个窗口、外部传进来的跨步切片 —— 用 `pl.TensorView` 描述它，把 stride 显式写出来，而不是留给推断：

```python
view = pl.TensorView(stride=[1024, 1], layout=pl.TensorLayout.ND, valid_shape=[16, 64])
```

只要给了 `stride`、`valid_shape`、`pad` 三者之一，`layout=` 就是必填的。`pl.TensorLayout` 是这些布局常量所属的枚举 —— `pl.ND` 就是 `pl.TensorLayout.ND`。

### MX scale layouts (A5)

先按逻辑元素个数计算分组，再选择 GM 排布。以左矩阵 `[64,128]` 为例，沿 K
连续打包的 FP4 数据占 `[64,64]` 个字节载体，每个载体保存两个数。每 32 个
逻辑元素共用一个 FP8E8M0 系数，所以系数形状为 `[64,4]`。用载体列数除以 32
会少算一半。两侧系数均沿 K 分组，右矩阵 `[128,256]` 对应 `[4,256]`。

GM 的布局标签描述已有字节的排布。`pl.tensor.view` 建立别名，底层数据须已按
该布局准备。搬入后的配对过程见[矩阵乘教程](../tutorials/02-matmul.md#mx-matmul-a5)。

`pl.MX_A_ZZ`、`pl.MX_B_NN` 与 `pl.MX_A_ND` 标注 Ascend950 上 MX
（microscaling）操作数的 **GM scale 张量**。`MX_A_ZZ` 对应左/A 侧 scale pack，
`MX_B_NN` 对应右/B 侧，`MX_A_ND` 对应行主序左/A scales。Mat 到 scale 的
`pl.move` 会校验最终布局，再搬入 `LeftScale` / `RightScale`。

`MX_A_ND` 是仅供 load 使用的 FP8E8M0 描述符，逻辑维度为 `[rows,K/32]`。
AIC `pl.load` 直接把 ND scales 转为 Mat ZZ，支持动态 compact 行基址，无需
16 行对齐，并保留有效行尾。scale groups 数和每次 load 的 group extent 都须为
正静态偶数，group offset 须可证明非负且为 2 的倍数。例如 `[rows,72]` scales 可用
`pl.load(scales, [row_base,0], [16,72], valid_shape=[valid_rows,72])`。
`target_memory` 可省略或指定 `pl.Mem.Mat`。写入使用 ND 张量，再通过
`tensor.view(..., layout=pl.MX_A_ND)` 为相同字节建立别名，无需重新打包。
`matmul_mx` scale 语义保持不变。

这是唯一一处**要求**在 `pl.Tensor` 注解上写布局标记、而非不建议写的场景。MX 的 `pl.load` 可省略 `target_memory`；Python API 会选择 `pl.Mem.Mat`，`matmul_mx` 操作数放置会插入所需 move。常规 MX 子视图（`slice`、`reshape`、`transpose`、`reinterpret_view`）与 MX `remote_load` 会被拒绝。例外：FP8E8M0 的 `pl.tensor.view` 可在 packed ND backing 与 `MX_A_ZZ` / `MX_B_NN` / `MX_A_ND` 之间建立逻辑 rank-2 alias（`layout=mx_*`；PTOAS 提供 ISA 描述符）。矩阵乘本身是 `pl.matmul_mx` 及其 `_acc` / `_bias` 变体，每个操作数各接一块数据 tile 和一块 scale tile。每块 FP8 data tile 可独立选择 `FP8E4M3FN` 或 `FP8E5M2`，Tile API 还支持两侧均为打包 FP4。混合 FP4/FP8 操作数须先显式调用 `pl.cast(fp4_tile, pl.FP8E4M3FN)`。
A5 上，连续 ND E2M1 tile 的物理载体列数为 32 的倍数时，转换只需一次直接 TCVT。
Tile 输入还支持 `layout=pl.NZ`，直接解码到采用普通物理存储的 cube 可用 NZ。
NZ 物理行数须为 16 的倍数，有效行尾使用 `valid_shape`。
E1M2、FP8E5M2 目标及不满足直接路径约束的 E2M1 源描述符仍使用 BF16/FP32 转换链。
详见 [FP4](../../dev/fp4.md)。`pl.quant_mx` 支持 MXFP8 和原生 E2M1 MXFP4，`group_axis` 对齐 PTOAS `grpAxis`。FP8 结果可在同一个混合 InCore 任务中经 V2C 供 `matmul_mx` 使用，包括生成的 Vec→Mat→scale memory 路径。

`pl.MX_B_DN` 在 A5 上描述形状为 `[K/32, N]` 的连续列主序 FP8E8M0 GM 窗口。
两个维度均须为静态正数，`K/32` 须为偶数，`N` 须为 16 的倍数。
底层张量使用 ND 布局，在搬入处用 `pl.tensor.view(..., layout=pl.MX_B_DN)` 建立视图。
`pl.load` 搬入 NN Mat tile，`pl.tile.transpose_view` 将同一段 L1 字节作为 ZZ tile，
供后续提取到 LeftScale。

使用默认 FP8 dtype 时，tensor 量化在 axis1 返回 `[M,K]` 数据与 `MX_A_ZZ[M,K/32]`
缩放因子；axis0 输入 `[N,K]` 时，返回 `[K,N]` 数据与 `MX_B_NN[K/32,N]` 缩放因子。
选择 `dtype=pl.fp4e2m1x2` 会将数据的最后一个维度减半，缩放因子不变。FP4 要求输入为
FP16/BF16、区域完全有效、`K%64==0`、axis1 的 `M%16==0` 及 axis0 的 `N%64==0`。
默认采用 OCP。输出为 FP4E2M1X2 时，两个轴均可使用 NV。不支持 E1M2 量化。
打包输出需要 PYPTO/DSA_RP 静态分配。`pl.tile.quant_mx_raw` 提供原始 UINT8 指数和显式工作区。
Tensor `pl.matmul_mx` 接受 FP8E4M3FN/FP8E5M2 的四种配对或两个打包 FP4 操作数，使用 FP8E8M0 缩放因子，返回二维 FP32 张量。
FP8 和打包 FP4 的逻辑有效 K 均须为正的 64 倍数，且在当前 scale 绑定契约下等于物理 K。
`MX_A_ZZ` 和 `MX_B_NN` 分别要求 M 和 N 完全有效，`MX_A_ND` 可匹配部分有效的 M。
仍不支持 tensor MX 累加、bias、transpose 标志、批处理和动态 shape。

### 动态 shape

`pl.dynamic(name)` 用来标注**编译时未知、且每次启动都可能不同**的轴 —— 随请求变化的 batch、解码过程中不断增长的序列长度。该维的尺寸成为运行期的值，因此一份编译产物服务这个轴的所有取值：动态维在 JIT 缓存 key 里折叠为 `None`，尺寸变化不会触发重编译。

<!-- doctest: run -->
```python
N = pl.dynamic("N")
TILE = 32                       # the physical tile the kernel moves per call


@pl.jit.incore
def rows(x: pl.Tensor[[N, 64], pl.FP32], out: pl.Out[pl.Tensor[[N, 64], pl.FP32]]):
    out = pl.store(pl.mul(pl.load(x, [0, 0], [TILE, 64]), 2.0), [0, 0], out)
    return out


@pl.jit
def drive(x: pl.Tensor[[N, 64], pl.FP32], out: pl.Out[pl.Tensor[[N, 64], pl.FP32]]):
    return rows(x, out)         # the entry is dynamic too, so both extents share it


# Two extents through one program: the dynamic dim collapses to None in the JIT
# cache key, so the second call is not a recompile.
for extent in (TILE, 3 * TILE):
    x = torch.randn(extent, 64, dtype=torch.float32)
    out = torch.zeros(extent, 64, dtype=torch.float32)
    compiled = drive.compile(x, out, config=CFG)
    compiled(x, out, config=CFG)
    torch.testing.assert_close(out[:TILE], x[:TILE] * 2.0, rtol=1e-4, atol=1e-4)
```

入口必须保持 dynamic 才成立。给它一个具体形状会把程序钉死在一个 extent 上；而在 dynamic 形状的张量上做编排级运算（而不是交给 InCore kernel）会更早失败 —— 失败在 `InitMemRef`，它需要常量维。上面这个 kernel 搬的是固定的 `TILE`；要覆盖更大输入的全部，用 [控制流](02-control-flow.md) 里的分块循环。

同一个 `DynVar` 对象在多处注解中使用时指的是同一维 —— 复用这个对象，不要在表示同一个值时再造一个同名的。

确实固定的维度就保持静态。静态尺寸是编译器能据以规划的数字 —— 分块选择、展开因子、静态边界检查 —— 动态维则把这个信息藏了起来。

### SIMT 查询轴

`pl.SimtAxis.X`、`pl.SimtAxis.Y` 和 `pl.SimtAxis.Z` 表示规范 SIMT IR 的坐标轴，
这些枚举值与整数操作数不同。`pl.simt.Axis` 暴露同一枚举，供 `@pl.jit.aiv`
函数内的 `pl.simt_scope(dims=(x, y, z))` 使用。查询必须传入 axis，支持位置参数
或 `axis=`。GM/UB 访问、支持类型及 A5 执行契约见[标量 SIMT IR](../../dev/ir/11-simt.md)。

## 参数方向

| 方向 | 语法 | 编译器据此断定 |
| ---- | ---- | -------------- |
| In（默认） | `x: pl.Tensor[...]` | 只读。排在生产者之后 |
| Out | `x: pl.Out[pl.Tensor[...]]` | 只写不读。排在此前的读者与写者之后 |
| InOut | `x: pl.InOut[pl.Tensor[...]]` | 都有。与一切触碰它的任务之间都有序 |

方向是编译器用来给任务之间定序的依据。把一个 `InOut` 缓冲区声明成 `Out`，等于告诉运行时"在本任务写它之前不需要等任何人" —— 这是一个竞态，不是一条诊断。

## 边界情况

> **致命陷阱：** 把字节数写成元素个数会静默欠分配。`pld.alloc_window_buffer(256)` 预留的是 256 **字节** —— 只够 64 个 FP32，不是 256 个。任何非字面量尺寸都必须写成 `n * pl.<DTYPE>.get_byte()`。没有任何告警；症状是前 64 个元素之后的数据被破坏。

| 症状 | 可能原因 | 修复 |
| ---- | -------- | ---- |
| **报 DN layout-only shorthand 的 `ParserTypeError`** | `pl.Tensor[..., pl.DN]` —— 已移除，它把两套坐标系压进了一条注解 | 写源 shape、不带标记；在使用处用 `pl.transpose(x, -2, -1)` 导出 DN；或让它从产生 DN 的算子经切片/reshape 继承 |
| **只有两个任务重叠时结果才出错** | 读写缓冲区声明成了 `In` 或 `Out` 而非 `InOut` | 按 kernel 实际行为声明方向 |
| **读 `Out` 参数读到垃圾** | `Out` 承诺的是先写后读 | 若此前内容有意义，改用 `pl.InOut[...]` |
| **本以为会隐式提升，却要求 `pl.cast`** | 没有隐式提升 | 补上 cast；多跳类型对见 [LegalizeTileCast](../../dev/passes/19-legalize_tile_cast.md) |
| **两个本应相同的维度被当成互相独立** | 调了两次 `pl.dynamic("M")` | 只创建一次 `DynVar` 并复用该对象 |

并非每个 `pl.cast` 都是一条指令。一对 `(src, dst)` 是映射到单条硬件 `pto.tcvt` 还是展开成一条链，取决于目标架构：`INT32 -> FP16` 在 Ascend910 上是一条指令，在 Ascend950 上会降为 `INT32 -> FP32 -> FP16`。每一跳花费一次 `tcvt`；当中间类型比源类型更窄时，结果可能与直接舍入的转换相差目标类型的 1 ULP。**这是预期行为，不是缺陷** —— 各架构的对照表见 [LegalizeTileCast](../../dev/passes/19-legalize_tile_cast.md)。

对 `Tensor` 和 `Tile` 输入，`pl.cast` 还接受仅关键字参数 `saturation_mode`（`"on"` / `"off"`，或 `1` / `0`）。`"on"` 把超出目标值域的结果钳制到该值域；`"off"` 保留目标平台的非饱和转换，其溢出行为由架构定义。**当目标类型是整数时，默认值是 `"on"`** —— 没有任何标准规定"转换到整数时溢出"应当产生什么，在两者之间"意外得到钳制"更安全，而且在 A2/A3 上它正是硬件原生支持的转换。**浮点**目标类型则保持原样：IEEE 规定窄化溢出产生无穷，除非你显式要求 `"on"`，PyPTO 与之保持一致。多跳 cast 只把该模式作用于最后一跳，即真正到达你所指定 dtype 的那一跳。

## See Also

- [函数与程序](01-functions.md) —— 这些注解出现在哪里，以及签名对调用方意味着什么。
- [内存与数据搬运](03-memory.md) —— 在这些类型所命名的空间之间搬运数据。
- [算子](../ops/index.md) —— 哪些算子接受 `Tensor`、哪些接受 `Tile`。
- [IR 类型](../../dev/ir/02-types.md) —— 这些注解所构建的 IR 层类型系统。
- [LegalizeTileCast](../../dev/passes/19-legalize_tile_cast.md) —— 分架构的 cast 展开及其精度后果。
