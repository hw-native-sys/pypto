# 寄存器作用域用户手册

## 1. 背景与使用场景

`pl.reg_scope()` 面向 A5 AIV kernel 开发，提供更细粒度的向量指令控制。Tile 操作以数据块为单位。在寄存器作用域中，可以指定向量加载与写回的宽度、lane 掩码和寄存器运算顺序。对于分组归约、尾部处理或多步逐元素运算等性能敏感场景，将中间值保留在寄存器中可以减少对 `Vec` 的读写。

[PyPTO 编程模型](../03-programming-model.md) · [内存与数据搬运](03-memory.md)

## 2. Quickstart

下面的 A5 AIV kernel 将 64 个已初始化的 FP32 元素原地加倍。它先把全局内存（GM）中的 Tensor 加载为 Vec Tile，在寄存器中计算后写回原 Tensor。

```python
import pypto.language as pl


@pl.jit.incore
def double_vec(
    data: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
) -> pl.Tensor[[1, 64], pl.FP32]:
    tile = pl.load(data, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec)
    tile = pl.reshape(tile, [64])
    with pl.reg_scope():
        x = pl.reg.load(tile, lanes=64)
        y = pl.reg.add(x, x)
        tile = pl.reg.store(tile, value=y)
    return pl.store(pl.reshape(tile, [1, 64]), [0, 0], data)
```

`pl.reshape` 将 Vec Tile 展平为一维视图，供 `pl.reg.load` 读取。`pl.reg.store` 返回更新后 Tile 的别名，将其恢复为原形状即可写回 GM。

## 3. 编程模式

1. **从 Tile 到寄存器**。在作用域外准备源 Vec Tile 和目标 Vec Tile，在作用域内通过 `pl.reg.load(tile, offset=0, lanes=...)` 读取源 Tile。连续访问 FP32 Tile 时，`offset` 以元素为单位，加载范围内的元素均须已初始化。
2. **在寄存器中计算**。将加载得到的值传给一组 `pl.reg` 操作。通过掩码指定参与运算的 lane，中间结果保留在寄存器中。
3. **从寄存器写回 Tile**。用 `pl.reg.store` 将计算结果写回 Vec Tile。掩码写回保留未选中的元素。返回值是目标 Tile 的别名，沿用原有的 `valid_shape`，即 Tile 各维度的有效范围。作用域外可用这个 Tile 继续计算，也可以通过 `pl.store` 写回 GM。

### 常用编程模式

| 任务 | 写法和约束 |
| ---- | ---------- |
| 固定向量宽度的尾部 | 用 `active_mask` 表示前缀，或用 `index_gen` 加 `compare` 构造每个分块的掩码。 |
| 类型转换 | 用 `convert` 做数值转换，按 dtype 对指定舍入和饱和属性。用 `interpret_cast` 保留位模式，总位宽决定新 lane 数。 |
| 分组计算 | 用 `reduce_max` 等得到每组一个 lane，再用 `group_broadcast` 展回向量。组数合法值为 1、2、4、8。 |
| 索引访存 | `gather_lanes` 在寄存器中重排。`Vec` 上的间接读写用 `gather`、`scatter`，活动索引由调用方保证有效，scatter 的活动索引必须互异。 |
| 固定分块或循环 | 小规模静态分块可用 `pl.unroll`。要求硬件循环时使用 `pl.hardware_loop(stop, init_values=...)`。 |

下面的片段更新输出 Tile 的前 `n` 个元素。三个 Tile 都是已初始化的 64 元素 FP32 Vec Tile，INDEX Scalar `n` 的取值范围为 `[0, 64]`。

```python
with pl.reg_scope():
    x = pl.reg.load(lhs_tile, lanes=64)
    y = pl.reg.load(rhs_tile, lanes=64)
    active = pl.reg.active_mask(n, lanes=64)
    summed = pl.reg.add(x, y)
    out_tile = pl.reg.store(out_tile, value=summed, mask=active)
```

## 4. 主要接口与类型

### `pl.reg_scope(*, auto_sync=True)`

在设备执行上下文中使用，例如 InCore AIV 函数或混合核的 AIV 部分。可用 `pl.at(level=pl.Level.CORE_GROUP)` 建立设备执行上下文。作用域内可以使用外部 Vec Tile 和只读 Scalar。寄存器和作用域内定义的 Scalar 仅在该作用域内有效。寄存器作用域不能嵌套，也不能直接用于编排。

### 在 `pl.range` 中传递有符号状态

在 RegScope 中使用 `pl.range(chunks, init_values=(valid_len,))` 传递 INT32 或 INT64 长度。
循环从 0 开始，步长为 1。以每块 128 个索引为例，长度和位置都使用 INT32。先用 `pl.reg.compares` 将各 lane 的位置与当前剩余长度比较，
再用 `pl.yield_(remaining - pl.const(128, pl.INT32))` 传递下一轮的长度。显式指定减数类型可保持 INT32 结果。
剩余长度为负时，所有 lane 都被屏蔽。
调用方应保证计算不超出有符号类型的范围。使用 INT64 计数时，应先确认余量在 INT32 范围内，再转换为向量元素类型。
零次循环保留初值。如果空解码段仍需写出一个全部屏蔽的块，
传入 `chunks=1` 和 `valid_len=0`。

可在同一个 VF 内用标量 BOOL 条件（如 `if fp8 and t == 0`）执行首块检查。
分支可以返回标量、VecReg 或 MaskReg。逐 lane 选择使用掩码。两个分支可返回同一已捕获的 Tile 视图。跳过 store 时目标保留原值。分支不能返回 Tensor，循环不能携带 Tile 或 Tensor。
含有 squeeze-store 的作用域不支持运行时分支。

### `pl.hardware_loop(stop, *, init_values=None)`

在 RegScope 内使用该接口要求生成顺序硬件循环。循环范围为 `[0, stop)`，步长为 1，最多嵌套四层。`stop` 可以是静态整数或动态整数。非空静态循环最多迭代 65,535 次。调用方保证动态计数与访存范围有效。`init_values` 和 `pl.yield_` 支持跨迭代传递 VecReg 或 MaskReg。硬件循环携带值暂不支持 Scalar、Tile 和 Tensor。连续写出的对齐状态用第 7.5 节的顺序 `pl.range` 模式。硬件循环体不支持运行时分支。逐 lane 选择可以使用掩码和 `pl.reg.select`。RegScope 不支持 `while`。

[控制流](02-control-flow.md) · [硬件循环约束](../../dev/codegen/03-vpto-vf-integration.md#required-hardware-loops)

### 寄存器类型

| 类型 | 用法 |
| ---- | ---- |
| VecReg | `pl.Reg[lanes, dtype]` 表示向量寄存器。`lanes` 是逻辑宽度，`dtype` 是元素类型。 |
| MaskReg | `pl.Reg[lanes, pl.BOOL, pl.RegKind.MaskReg]` 表示逐 lane 谓词。掩码的 lane 数须与操作输入匹配。 |
| UReg | 保存连续写出流的不透明追加状态，没有 lane 数或元素 dtype。 |

VecReg 和 MaskReg 的 lane 数可取 1、2、4、8、64、128 或 256，推导出的结果也受此限制。
例如，`pl.reg.active_mask(32, lanes=64)` 激活 64 个 lane 中的前 32 个，不会缩小加载范围。
A5 的单个物理向量寄存器容量为 256 字节，
可容纳 64 个 FP32、128 个 BF16 或 256 个 UINT8 元素。各操作分别规定支持的逻辑宽度，
第 7.5 节介绍压缩操作对完整寄存器宽度的要求。

操作会推导 VecReg 和 MaskReg 的结果类型。`pl.Reg[...]` 仅用于标注这两类值。UReg 通过连续写出接口取得和传递。用 `pl.reg.squeeze_store_init` 开启写出流，每次追加时用 `pl.reg.squeeze_store_step` 更新状态，最后用 `pl.reg.squeeze_store_flush` 结束写出流。完整用法见第 7.5 节。

## 5. 编译选项

| 配置 | 使用方式 |
| ---- | -------- |
| 设备目标 | RegScope 的目标为 A5 AIV。JIT 显式编译用 `RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)`。 |
| 自动 `Vec` 屏障 | `pl.reg_scope(auto_sync=True)` 是默认值。该开关按作用域设置。 |
| 寄存器 spill | 默认设置为 `allow_reg_spill=False`。如果 A5 RegScope VF helper 需要寄存器 spill，编译会失败。在 `RunConfig`、`CompileOptions` 或 `ir.compile` 中设置 `allow_reg_spill=True`，可允许编译器将寄存器值暂存到预留的 `Vec` 空间，并在需要时重新加载。该选项仅作用于这些辅助函数。 |
| 保存产物 | JIT 的 `RunConfig(save_kernels_dir=...)` 保存编译产物。 |

[编译选项与产物](../execution/00-compile.md)

## 6. 同步接口

### RegScope 边界的 Tile 搬运

Tile 搬运和寄存器计算可以在不同流水上重叠执行。当一条流水读取另一条流水写入的数据时，
消费者必须等生产者写入完成。PyPTO 以 Tile 为粒度标记 RegScope 调用的读写效果，
PTO 汇编器（PTOAS）结合外层 Tile 操作识别依赖并插入同步指令。

以 QuickStart 为例，MTE2 将输入从 GM 搬入 `Vec` 后，V 流水上的 RegScope 才能读取输入。
MTE3 在 V 写完结果 Tile 后才能将其搬出。PTOAS 可以通过配对的 `set_flag` 和 `wait_flag`
事件保证上述顺序。在 A5 上，如果无法分析适配器内嵌套的 helper，PTOAS v0.85 也可能在
适配器调用前后各插入一个 `PIPE_ALL` 屏障。两种 `auto_sync` 设置下都保留这些依赖。

### RegScope 内的访存

作用域内的向量 load 和 store 走不同的访存流水。判断是否需要屏障时，要比较它们实际访问的
`Vec` 地址范围，包括底层分配、视图偏移、激活 lane 和访存步长。例如，64 lane 的 load
访问 `tile[0:64]`，store 访问 `tile[64:128]`，两者的范围互不重叠。两个 Tile 别名即使
变量名和相对视图的偏移不同，仍可能访问同一片内存。

访问范围重叠且至少一方写入时，存在访存依赖。如果寄存器数据依赖等已有约束不足以保证顺序，
就需要屏障补齐顺序约束。

- **先写后读（RAW）** 使用 `VST_VLD`，让后续 load 读到新值。
- **先读后写（WAR）** 使用 `VLD_VST`，让先前的 load 在覆盖前读到旧值。
- **先写后写（WAW）** 使用 `VST_VST`，让第二次 store 决定最终值。

同样的规则适用于跨迭代依赖。如果某次迭代写入下一次迭代要读取的区域，load 需要等待该次 store。
默认 `auto_sync=True` 时，由 PTOAS 插入所需屏障。对于动态 `gather`、`scatter` 地址，
PTOAS 无法证明互不重叠时会按可能重叠处理。

### 手动插入屏障

`pl.reg_scope(auto_sync=False)` 关闭作用域内的自动访存屏障，由 kernel 作者用
`pl.reg.mem_bar(kind)` 提供所需顺序。该语句的 `kind` 是区分大小写的编译期字符串，
指定源和目的访存流水。屏障之后的目的流水访问需要等待屏障之前的源流水访问完成。
以下片段显式约束同一个已初始化的连续 FP32 Vec Tile 上的访问顺序。store 直接使用
load 的结果时，寄存器依赖本身也可能已保证 load 先于 store。

```python
with pl.reg_scope(auto_sync=False):
    x = pl.reg.load(tile, lanes=64)
    pl.reg.mem_bar("VLD_VST")
    tile = pl.reg.store(tile, value=x)
    pl.reg.mem_bar("VST_VLD")
    y = pl.reg.load(tile, lanes=64)
    pl.reg.mem_bar("VLD_VST")
    tile = pl.reg.store(tile, value=y)
    pl.reg.mem_bar("VST_VST")
    tile = pl.reg.store(tile, value=x)
```

`VV_ALL` 对所有向量访存排序。若依赖只涉及特定访存流水，选择相应的屏障类型，
使独立访问仍可重叠执行。

| 屏障类别 | `kind` |
| -------- | ------ |
| 向量 → 向量 | `VV_ALL`、`VST_VLD`、`VLD_VST`、`VST_VST` |
| 向量 → 标量 | `VS_ALL`、`VST_LD`、`VLD_ST`、`VST_ST` |
| 标量 → 向量 | `SV_ALL`、`ST_VLD`、`LD_VST`、`ST_VST` |
| 标量 → 标量 | `SS_ALL`、`ST_LD`、`LD_ST`、`ST_ST` |

[PyPTO 同步细节](../../dev/codegen/03-vpto-vf-integration.md) · [Ascend C 访存流水排序](https://asc.gitcode.com/api/SIMD-API/c_api/reg_compute/reg_sync/asc_mem_bar.html)

## 7. API 参考列表

表中的短签名均使用 `pl.reg.` 前缀。各表列出参数、返回值和类型约束。[开发者参考](../../dev/language/06-register-operations.md)

### 7.1 通用参数与 dtype

| 参数 | 含义 |
| ---- | ---- |
| `value`、`lhs`、`rhs` | 输入 VecReg。二元向量输入的 dtype、signedness 和 lane 数必须相同。 |
| `mask` | 控制操作生效 lane 的 BOOL MaskReg，lane 数与向量一致。`broadcast` 的掩码与目标向量的 lane 数一致。 |
| `seed` | 比较操作必需的控制掩码。seed 为 false 的 lane，其比较结果为 false。 |
| `scalar` | Scalar 或数值字面量。Scalar 的 dtype 必须满足操作要求。 |
| `dtype` | 如 `pl.FP32` 的 dtype 常量，指定生成器输出或转换目标类型。 |
| `lanes` | 支持的静态寄存器宽度。load 和生成器通过关键字传入。 |
| `pmode` | 默认值 `"zero"` 将非激活 lane 清零。仅 `bitwise_xor` 还支持 `"merge"`，此时必须显式传入掩码，非激活 lane 保留 `lhs` 的原值。 |

签名中的 `*` 表示之后的参数只能按关键字传入。省略可选 mask 时所有 lane 参与。
逐元素算术通常保留输入向量的 dtype 和 lane 数。输出类型或宽度有变化时，见各操作的约束。DSL 数值字面量会归一化为要求的 scalar dtype。整数参数不接受 Python
`bool`。

下表定义后续 API 表使用的 dtype 集合。

| 集合 | Dtype |
| ---- | ----- |
| `F` | FP16、FP32 |
| `I` | INT8、UINT8、INT16、UINT16、INT32、UINT32 |
| `S` | INT8、INT16、INT32 |
| `I16_32` | INT16、UINT16、INT32、UINT32 |
| `T` | FP16、BF16、FP32、INT8、UINT8、INT16、UINT16、INT32、UINT32 |
| `C` | FP16、BF16、FP32 及所有 `I` 类型 |

`+` 表示集合并集。BOOL 仅用于掩码。INDEX 用于 offset 和 active lane 数。
API 表未列出的 dtype 均不代表已支持。

### 7.2 内存与同步

| API 签名 | 参数与行为 | 返回值 | Dtype |
| -------- | ---------- | ------ | ----- |
| `load(tile, offset=0, *, lanes, block_stride=None, repeat_block=False)` | 从 Vec UB Tile 连续读取、按 32 字节整块跨步读取或重复一个块。`offset` 为起始元素索引，支持 INDEX Scalar 或整数字面量。 | 与 Tile 同 dtype、包含 `lanes` 个元素的 VecReg | `T` + FP8E4M3FN、FP8E5M2、FP8E8M0、HF8、FP4E2M1X2、FP4E1M2X2 |
| `store(tile, offset=0, value=None, mask=None, *, block_stride=None)` | `tile`，目标 Vec Tile。`offset`，起始元素索引。`value`，必需的 VecReg，虽然 Python 默认值为 None。`mask`，可选写掩码。仅写入激活 lane，保留目标其他元素。 | `tile` 的 Tile 别名 | `T` + FP8E4M3FN、FP8E5M2、FP8E8M0、HF8、FP4E2M1X2、FP4E1M2X2。value 与 Tile dtype 必须一致 |

`repeat_block=True` 要求 FP32 或 UINT32 源数据、`lanes=64` 和静态元素偏移，
并且不能同时指定 `block_stride`。计入视图和分配偏移后的地址须按 32 字节对齐。
只读取一个完整且已初始化的块，结果满足 `out[i] = tile[offset + i % 8]`。
例如在有 16 个元素的 Tile 上，`pl.reg.load(tile, 8, lanes=64, repeat_block=True)`
将最后八个元素按原顺序重复八次。`group_broadcast` 则在每组内重复单个值。

A5 会把含块重复读取的整个 `reg_scope()` 降为物理寄存器指令。
该作用域中的向量须占满 256 字节。请把需要 VMI 的操作（包括指定了
`block_stride` 的读写和 `squeeze_store` 写出流）放在单独的寄存器作用域中。

`block_stride` 是可选的静态正整数，范围为 `[1, 32767]`，单位为 **32 字节块**。
`offset` 的单位为元素。默认连续访存。令元素字节数为 `E`、
块宽为 `B = 32 / E`，活动 lane `i` 访问元素
`offset + (i // B) * block_stride * B + i % B`。
跨步读取的每个块都必须完整且已初始化。FP8E4M3FN 跨步读取要求 256 个 lane，
计入视图和分配偏移后的起始地址须静态可知且按 32 字节对齐。
例如 `pl.reg.load(records, 256, lanes=256, block_stride=9)`
从连续八条 288 字节记录中分别读取末尾的 32 字节。
非活动 lane 和块间空隙保留原值。静态边界检查包含最后一个跨步块，初始化检查
仅认可实际写入的活动块。调用方保证动态 offset 在范围内。省略掩码时所有 lane 均生效。例如
`pl.reg.store(dst, 16, values, mask, block_stride=16)` 将 128 个 BF16 lane
写入八个 NZ 面板，元素偏移为 `16, 272, ..., 1808`。
静态初始化分析每次最多记录跨步写入的前 256 个块，使编译工作量不随 lane 数量无限增长。
后续块不会因该次写入而被证明已初始化。若后续寄存器读取需要该区域，请预先初始化目标。
该分析预算不限制写入的 lane 数量，也不改变生成的写入操作。

offset 以**元素**计，不是字节。静态 offset 必须非负，完整的
访问范围必须位于 Tile 容量内（连续写入为 `[offset, offset + lanes)`），
masked store 也不放宽该限制。
静态 load 必须位于已初始化的 `valid_shape` 内，后续 mask 不能保护未初始化读取。
连续的一维和二维 Vec Tile 可使用隐式视图。更高维度要求显式连续行优先视图。
视图起点计入分配边界检查。下文的 NZ 规则仅适用于直接 load 和 store。

#### 原生编码加载与 NZ 物理读写

对于 packed FP4，`offset` 和 `lanes` 均以**字节载体**为单位，每个载体包含两个
FP4 值。FP8 加载按元素计数。若 FP4 数据存储于 UINT8 Tile，先通过
`tile.reinterpret_view` 创建同形状的 packed FP4 Tile 别名。

FP8E8M0 读写通过无符号字节搬运原始位，每个 lane 对应一个缩放因子。
Tile 和寄存器均保留 FP8E8M0 类型。

直接 load 和 store 支持全量有效的二维 Vec NZ 视图，要求 512 字节分形、零起点和隐式面板间距。
行数须为 16 的倍数，列数须为 `B = 32 / element_bytes` 的倍数。物理元素偏移须按 32 字节对齐。
跨面板访问同一行时，起点为 `row * B`，普通 NZ 使用 `block_stride=rows`，
RowPlusOne 使用 `rows + 1`。后者每个面板额外分配一个块，支持 BF16、FP32 和 FP8E4M3FN。
对于 [16, 256] 的 FP8E4M3FN Tile，`reg.store(nz, row * 32, value, block_stride=17)`
在 4352 字节的存储中跨八个面板写入 256 个元素。

静态访问也可使用连续或其他步长，所有访问块都须避开填充行。
RowPlusOne 使用动态偏移时步长须等于面板间距，调用方负责保证对齐、范围和避开填充行。
对于 BF16，A5 AIV 的 `tile.assemble` 可将有效数据搬入标准 Mat NZ Tile，跳过源填充行。

下表为 BF16 RowPlusOne 的示例。

| 逻辑形状 | Vec 字节数 | block_stride |
| -------- | ---------: | -----------: |
| [16, 512] | 17,408 | 17 |
| [32, 128] | 8,448 | 33 |

当静态检查不能证明违规时，动态 offset 和 valid extent 会传递给后端。调用者负责
运行时边界和初始化。store 不扩大 `valid_shape`，不分配新存储，也不创建快照。
其结果与目标 Tile 具有相同类型，并引用同一存储。

| API 签名 | 参数与效果 | 返回值 |
| -------- | ---------- | ------ |
| `gather(tile, offsets, mask, base_offset=0, *, pmode="zero")` | 用活动索引读取 `Vec`。索引与 mask 同 lane，32 位 Tile 元素用 UINT32 索引，8/16 位用 UINT16。非活动 lane 清零。 | VecReg。INT8/UINT8 分别零扩展到 INT16/UINT16，其余结果保留 Tile dtype。 |
| `scatter(tile, offsets, value, mask, base_offset=0)` | 用活动索引写入 `Vec`。索引、value 与 mask 同 lane，活动索引互异，value 与 Tile dtype 一致。 | 目标 Tile 别名。未选中的存储保留原值。 |
| `mem_bar(kind)` | 对同一 RegScope 内的 `Vec` 操作排序。属性 `kind` 为大小写敏感的编译期字符串。 | 仅语句。 |

索引和 `base_offset` 均按元素相对 Tile view 起点计算。动态地址由调用方保证在范围内，gather 的活动目标还需已初始化。

### 7.3 向量、掩码与逐元素运算

#### 向量与掩码生成器

| API 签名 | 参数与行为 | 返回值 | Dtype |
| -------- | ---------- | ------ | ----- |
| `broadcast(scalar, mask=None, *, lanes, dtype)` | 将指定 dtype 的标量或单 lane VecReg 广播到激活 lane，其余 lane 清零。 | VecReg | `T` |
| `duplicate_highest(value, mask=None)` | 广播完整 256 字节 VecReg 的最后一个 lane。掩码仅控制目标，未激活的 lane 置零。 | 同型 VecReg | `T` |
| `index_gen(base, *, lanes, dtype, order="ascending")` | `base` 为标量起始值；第 `i` 个 lane 在 `"ascending"` 时为 `base + i`，在 `"descending"` 时为 `base - i`。base dtype 必须等于 `dtype`。 | VecReg | `F + I`；类型推导时即拒绝 BF16，不进入 codegen |
| `full_mask(*, lanes)` | 激活所有逻辑 lane。 | BOOL MaskReg | BOOL |
| `active_mask(active_lanes, *, lanes)` | 使用静态或运行时 INDEX 数量激活前缀 `[0, active_lanes)`。常量检查范围 `[0, lanes]`。运行时数量由调用者保证在该范围内。零产生全 false 掩码，输入数量保持不变。 | BOOL MaskReg | BOOL |

A5 VF 仅能捕获整数、FP32 和 INDEX 类型的运行时标量。
使用 FP16 或 BF16 的 `broadcast` 时，可传入数值字面量并指定 `dtype`，
也可在 VMI 中传入同类型的单 lane VecReg。

#### 向量算术

以下每个 API 的签名均为 `(lhs, rhs, mask=None, *, pmode="zero")`，返回 VecReg。
`lhs`、`rhs` 是同类型向量。可选 `mask` 控制参与计算的 lane，非激活结果清零。

| API | 激活 lane 的计算 | Dtype |
| --- | ---------------- | ----- |
| `add` | `lhs + rhs` | `T` |
| `sub` | `lhs - rhs` | `T` |
| `mul` | `lhs * rhs` | FP16、BF16、FP32、INT16、UINT16、INT32、UINT32 |
| `div` | `lhs / rhs` | `F` |
| `minimum` | 逐元素最小值 | `T` |
| `maximum` | 逐元素最大值 | `T` |

#### 一元算术

以下每个 API 的签名均为 `(value, mask=None, *, pmode="zero")`，返回 VecReg。
`value` 为输入向量，`mask` 为可选掩码。

| API | 激活 lane 的计算 | Dtype |
| --- | ---------------- | ----- |
| `abs` | 绝对值 | `F + S` 及 BF16 |
| `neg` | `-value` | `F + I` |
| `relu` | `max(value, 0)` | FP16、FP32、INT32 |
| `exp` | 自然指数 `exp(value)` | `F` |
| `log` | 自然对数 `ln(value)` | `F` |
| `sqrt` | 平方根 | `F` |

#### 整数位运算与向量移位

二元操作签名为 `(lhs, rhs, mask=None, *, pmode="zero")`。
`bitwise_not` 的签名为 `(value, mask=None, *, pmode="zero")`。
这些操作均返回 VecReg，支持可选的同 lane 掩码。二元操作接受 `I`。
`bitwise_not` 还接受 FP16 和 FP32，并对其原始位取反。
向量移位的 `rhs` 为每个 lane 提供独立整数移位量，其 dtype 和 lane 数必须与 `lhs` 相同。

| API | 激活 lane 的计算 | Dtype |
| --- | ---------------- | ----- |
| `bitwise_and` | 整数按位 AND | `I` |
| `bitwise_or` | 整数按位 OR | `I` |
| `bitwise_xor` | 整数按位 XOR | `I` |
| `bitwise_not` | 对整数或 FP16/FP32 的原始位取反 | `I + FP16/FP32` |
| `shift_left` | 左移 | `I` |
| `shift_right` | 有符号输入算术右移，无符号输入逻辑右移 | `I` |

上述操作处理向量。布尔谓词掩码请使用下文的 `mask_and`、`mask_or`、`mask_xor`、`mask_not`。

#### 向量与标量算术及移位

以下每个 API 的签名均为 `(value, scalar, mask, *, pmode="zero")`，返回 VecReg。
`value` 为向量，`scalar` 应用于每个 lane，`mask` **必需**。
与这些操作不同，`broadcast` 会单独构造一个向量值。

| API | 激活 lane 的计算 | 向量 dtype | Scalar dtype |
| --- | ---------------- | ---------- | ------------ |
| `adds` | `value + scalar` | `F + I` 及 BF16 | 与向量相同 |
| `muls` | `value * scalar` | `F + I16_32` | 与向量相同 |
| `maximums` | `max(value, scalar)` | `F + I` 及 BF16 | 与向量相同 |
| `minimums` | `min(value, scalar)` | `F + I` 及 BF16 | 与向量相同 |
| `shift_lefts` | 每个 lane 左移 `scalar` 位 | `I` | INT16 |
| `shift_rights` | 每个 lane 按 signedness 右移 `scalar` 位 | `I` | INT16 |

标量移位量使用 INT16 Scalar。

#### 比较、选择与掩码逻辑

| API 签名 | 参数与行为 | 返回值 | Dtype |
| -------- | ---------- | ------ | ----- |
| `compare(lhs, rhs, seed, *, predicate)` | 在必需的 `seed` 控制下比较同类型向量。`predicate` 指定比较关系。 | 与输入同 lane 的 BOOL MaskReg | `C` |
| `compares(value, scalar, seed, *, predicate)` | 在必需的 `seed` 控制下，将每个 lane 与同 dtype 的 `scalar` 比较。 | 与输入同 lane 的 BOOL MaskReg | `C` |
| `select(mask, true_value, false_value)` | `mask[i]` 为 true 时取 `true_value[i]`，否则取 `false_value[i]`。至少一个分支为 VecReg。标量分支按向量的 dtype 和 lane 数广播。 | VecReg | `F + I` 及 BF16 |
| `copy(dst, src, mask)` | 活动 lane 取 `src`，其余取 `dst`。两个向量的 dtype 和 lane 数相同，mask 与向量 lane 数匹配。 | VecReg | `T` |
| `copy_mask(src_mask, control_mask)` | 复制同 lane 数的控制 mask 选中的源谓词，并清零其他位。 | BOOL MaskReg | BOOL |
| `gather_lanes(value, indices)` | 第 `i` 个结果为 `value[indices[i]]`。`indices` 必须是与输入等存储位宽、等 lane 的整数向量。运行时索引必须位于源 lane 范围内。 | VecReg | `F + I`，另有下表的 lane 限制 |
| `mask_and(lhs, rhs)` | 同 lane 掩码的布尔 AND | BOOL MaskReg | BOOL |
| `mask_or(lhs, rhs, control_mask=None)` | 对 lane 数相同的掩码做布尔 OR。可选控制掩码的 lane 数须与输入相同，未选中的 lane 为 false。 | BOOL MaskReg | BOOL |
| `mask_xor(lhs, rhs)` | 同 lane 掩码的布尔 XOR | BOOL MaskReg | BOOL |
| `mask_not(value, control_mask=None)` | 掩码布尔取反。可选控制掩码的 lane 数须与输入相同，未选中的 lane 为 false。 | BOOL MaskReg | BOOL |
| `mask_prefix_sum(mask)` | 对 64-lane 谓词，统计每个 lane 之前为真的 lane 数 | INT32 VecReg，64 lane | BOOL |

例如，`pl.reg.bitwise_xor(digit, flip, selected, pmode="merge")` 仅对选中的字节执行异或，
其余字节保留 `digit` 的原值。使用同一掩码时，
`pl.reg.broadcast(1, selected, lanes=256, dtype=pl.UINT8)` 在选中的位置写入 1，
其余位置写入 0。两者都支持运行时计算的掩码。

`mask_prefix_sum` 为每个 lane 计算计数，包括掩码为假的 lane。掩码前四位
为 `[true, false, true, true]` 时，结果前四个 lane 为 `[0, 1, 1, 2]`。
该操作也支持含 squeeze-store 流的 RegScope。

在 `pl.reg_scope()` 中，中缀比较生成覆盖所有 lane 的 MaskReg。使用 `&`、`|`、`^`、`~` 组合掩码。
算术运算（`+`、`-`、`*`、`/` 和一元 `-`）遵循相应寄存器算子的 dtype 限制。二元算术任一侧的标量按向量的 lane 数广播。
两个向量的 dtype 和 lane 数必须一致。字面量按向量 dtype 构造，整数向量要求整数字面量。
运行时 Scalar 的 dtype 必须与向量一致。

```python
with pl.reg_scope():
    v = pl.reg.load(src, lanes=128)
    shifted = pl.select(v > threshold, v - threshold, 0.0)
    positive = pl.select(v < 0.0, 0.0, v)
    clamped = pl.select(v < lower, lower, pl.select(v > upper, upper, v))
```

对 FP16、BF16、FP32，`==`、`<`、`<=`、`>`、`>=` 分别使用 `oeq`、`olt`、`ole`、`ogt`、`oge`。
若任一操作数为 NaN，这些比较均返回 false。浮点 `!=` 对 `oeq` 的结果取反，因此遇到 NaN 返回 true。
在向量与向量、向量与标量两种比较中，PTOAS 0.80 都将显式 `ne` 和 `one` 降为同一条 HIVM 比较指令。
整数中缀比较使用 `eq`、`ne`、`lt`、`le`、`gt`、`ge`。

`predicate` 必需。整数和浮点输入均接受 `"eq"`、`"ne"`、`"lt"`、`"le"`、`"gt"` 和 `"ge"`。
整数比较遵循向量 dtype 的有符号性。浮点输入还接受有序谓词 `"oeq"`、`"one"`、`"olt"`、
`"ole"`、`"ogt"` 和 `"oge"`。
seed 与比较输入、输出具有相同 lane 数。

`mask_not` 和 `mask_or` 接受可选的 `control_mask`，未选中的 lane 返回 false。
掩码逻辑操作不接受 `pmode`。`select` 根据掩码逐 lane 从两个值操作数中选择结果。

`gather_lanes` 在寄存器内重排元素。源向量与索引的 lane 数取决于元素存储位宽。

| 元素位宽 | 支持的 lane 数 | 索引 dtype |
| -------- | -------------- | ---------- |
| 8 位 | 64、128、256 | INT8、UINT8 |
| 16 位 | 64、128 | INT16、UINT16 |
| 32 位 | 64 | INT32、UINT32 |

#### 扩展向量运算与多结果

除 `mula`、`intlv`、`dintlv` 的 mask 可选外，
其余操作均要求执行掩码。`expdif`、`axpy`、`mula`、`lrelu`、`prelu`、`mull`、
`intlv` 和 `dintlv` 支持关键字参数 `pmode="zero"`。除表中特别说明外，向量输入的
dtype、符号性和 lane 数必须一致。
Scalar 参数需要匹配要求的 dtype。`axpy`/`lrelu` 的 Python 标量字面量按向量 dtype 归一化。

| API（位置参数） | 结果和约束 |
| --------------- | ---------- |
| `expdif(x, max_value, mask)` | 融合 `exp(x - max_value)`。FP16/FP32 输入，始终返回 FP32 |
| `axpy(x, acc, alpha, mask)` | 融合 `alpha * x + acc`。FP16/FP32，alpha 为标量 |
| `mula(acc, lhs, rhs, mask=None)` | 融合 `acc + lhs * rhs`。FP16/BF16/FP32 或有符号/无符号 16/32 位整数 |
| `lrelu(x, slope, mask)` | Leaky ReLU。FP16/FP32，slope 为标量 |
| `prelu(x, alpha, mask)` | PReLU。FP16/FP32，alpha 为逐 lane 向量 |
| `mull(lhs, rhs, mask)` | 乘积的两个 32 位部分 `(low, high)`。INT32/UINT32，64/128/256 lanes |
| `addc(lhs, rhs, mask)` | `(result, carry)`。INT32/UINT32 |
| `subc(lhs, rhs, mask)` | `(result, not_borrow)`。INT32/UINT32 |
| `addcs(lhs, rhs, carry_in, mask)` | `lhs + rhs + carry_in` 的 `(result, carry_out)`。INT32/UINT32 |
| `subcs(lhs, rhs, carry_in, mask)` | `lhs - rhs - (1 - carry_in)` 的 `(result, not_borrow_out)`。INT32/UINT32 |
| `intlv(lhs, rhs, mask=None)` | 交织后的 `(low, high)`。lane 数必须为偶数 |
| `dintlv(lhs, rhs, mask=None)` | 解交织后的 `(even, odd)`。lane 数必须为偶数 |

表中的掩码按输入宽度解释。进借位操作输出的掩码与执行 mask 含义独立，`subc` 的 true 表示无借位。多结果先绑定再投影，或直接拆包。循环携带与控制流合流前需要拆成独立寄存器。

### 7.4 转换、归约与重排

#### 数值转换

`convert(value, *, dtype, rounding=None, saturate=None)` 返回与输入同 lane、
具有目标 `dtype` 的 VecReg。packed FP4 解码后的 lane 数翻倍。`value` 为源 VecReg。`rounding` 指定受支持收窄转换
的舍入策略，`saturate` 显式指定是否饱和。它们不是通用开关，仅下表中的转换对可接受。

| 源类型 | 目标类型 | `rounding` | `saturate` |
| ------ | -------- | ---------- | ---------- |
| FP16 | FP32 | 必须省略 | 必须省略 |
| BF16 | FP32 | 必须省略 | 必须省略 |
| FP4E2M1X2 / FP4E1M2X2 | BF16 | 必须省略 | 必须省略 |
| FP8E4M3FN / FP8E5M2 | FP32 | 必须省略 | 必须省略 |
| FP32 | FP16 | R/A/Z。DSL 默认 R | 必需，True 或 False |
| FP32 | BF16 | R/A/Z。DSL 默认 R | 必需，True 或 False |
| FP32 | FP8E4M3FN | R/A/Z。DSL 默认 R | 必需，True 或 False |
| FP32 | INT32 | R/A/F/C/Z。DSL 默认 Z | 必需，True 或 False |
| INT32 | FP32 | 必须省略 | 必须省略 |
| INT8 | FP16 | 必须省略 | 必须省略 |
| INT8 | INT16 | 必须省略 | 必须省略 |
| INT16 | INT32 | 必须省略 | 必须省略 |
| UINT8 | UINT16 | 必须省略 | 必须省略 |
| UINT16 | UINT32 | 必须省略 | 必须省略 |
| INT32 | INT8 | 必须省略 | 必需，False |
| INT8 / UINT8 | INT32 / UINT32（同有符号性） | 必须省略 | 必须省略 |
| INT32 | INT16 | 必须省略 | 必需（True 或 False） |
| INT16 | INT8 | 必须省略 | 必需，False |
| UINT32 | UINT16 / UINT8 | 必须省略 | 必需（True 或 False） |
| UINT16 | UINT8 | 必须省略 | 必需（True 或 False） |
| FP16 | BF16 | R/A/H/Z（DSL 默认 R） | 必须省略 |
| BF16 | FP16 | R/A/H/Z（DSL 默认 R） | 必需（True 或 False） |
| FP32 | INT16 | R/A/F/C/Z（DSL 默认 Z） | 必需（True 或 False） |
| FP16 | INT32 | R/A/F/C/Z（DSL 默认 Z） | 必须省略 |
| FP16 | INT16 / INT8 / UINT8 | R/A/F/C/Z（DSL 默认 Z） | 必需（True 或 False） |
| BF16 | INT32 | R/A/F/C/Z（DSL 默认 Z） | 必需（True 或 False） |
| FP32 | FP8E5M2 | R/A/H/Z（DSL 默认 R） | 必需（True 或 False） |
| FP16 / BF16 | FP8E4M3FN / FP8E5M2 | R/A/H/Z（DSL 默认 R） | 必需（True 或 False） |
| FP8E4M3FN / FP8E5M2 | FP16 / BF16 | 必须省略 | 必须省略 |

R 为最近偶数舍入。A 为远离零舍入。F 为向负无穷舍入。C 为向正无穷舍入。
Z 为向零舍入。H 在表中列出时表示 half-up 舍入。
`saturate=True` 表示饱和转换，限制到目标类型范围。`saturate=False` 表示非饱和转换。
同 dtype 的 DSL 转换在两个可选属性均省略时返回原寄存器。
其余 dtype 转换对均拒绝。

FP8 转换保留逻辑 lane 数并产生紧凑的 FP8 值。使用
`interpret_cast(result, dtype=pl.UINT8)` 可通过整数 Tile 写出原始字节。
三种 FP8、HF8 和 packed FP4 均可直接写入同类型 Tile。FP8 算术仍不支持。packed FP4 解码后，每个载体产生两个 BF16 lane。

#### 归约与分组广播

| API 签名 | 参数与行为 | 返回值 | Dtype |
| -------- | ---------- | ------ | ----- |
| `reduce_sum(value, mask, *, reassoc=False, group_size=None)` | 对激活 lane 求和。`reassoc=True` 允许硬件树形求和重结合，浮点输入必须显式开启。整数输入可使用任意布尔值。 | 单 lane VecReg，或每组一个 lane | `F + I16_32` |
| `reduce_max(value, mask, *, group_size=None)` | 求激活 lane 的最大值 | 单 lane VecReg，或每组一个 lane | `F + I16_32` |
| `reduce_min(value, mask, *, group_size=None)` | 求激活 lane 的最小值 | 单 lane VecReg，或每组一个 lane | `F + I16_32` |
| `group_broadcast(value, *, lanes)` | 将分组归约结果广播回各自分组 | 含 `lanes` 个 lane、同 dtype 的 VecReg | `F + I16_32` |

`value` 为源向量。必需的 `mask` 与**源向量**同 lane，而非单 lane。
非激活输入对 sum 贡献 0，对 max 贡献类型最小值或负无穷，对 min 贡献类型最大值
或正无穷。不做隐式扩宽。结果仍是局部寄存器，可用 `store` 写出结果元素。对浮点输入，`reassoc=True` 允许硬件归约树改变加法顺序，舍入结果可能与顺序求和不同。

省略 `group_size` 时按整个向量归约为单 lane。给出 `group_size` 时，源向量按该
宽度切分为等长连续分组，每组产生一个 lane 并按组序排列。组宽必须整除源 lane 数，且组数必须为 1、2、4 或 8。例如，64 lane 的向量使用 `group_size=32` 时得到两组。

`group_broadcast` 正是消费这种结果，把每组的值写回该组的所有 lane，使每组的
scale 能直接除回它来源的激活值。组数取自源 lane 数，不单独传入——单独传入只可能
与操作数矛盾。`lanes` 是广播回的宽度，必须是组数的整数倍。

#### 位重解释、直方图与分组掩码

| API | 契约 |
| --- | ---- |
| `interpret_cast(value, *, dtype)` | 保留所有位，不做数值转换。源类型支持 `T`、FP8E4M3FN 或 FP8E5M2，目标类型支持 `T`。结果 lane 数为 `input_lanes * input_bits / output_bits`，必须整除。 |
| `chist(acc, source, mask)` | `result[b] = acc[b] + count(active source <= b)`，按 65536 取模。 |
| `dhist(acc, source, mask)` | `result[b] = acc[b] + count(active source == b)`，按 65536 取模。 |
| `create_group_mask(active_elems_per_group, *, num_groups, group_size)` | 返回 `num_groups * group_size` lane 的 BOOL MaskReg。当 `i % group_size < active_elems_per_group` 时，第 `i` lane 有效。 |

直方图的 `source` 为 UINT8 VecReg，掩码 lane 数必须与**源**一致。
累加器与结果独立使用 128 或 256 lane 的 UINT16 VecReg，分别覆盖 bin 0–127 或 0–255。
掩码不控制累加器 bin。空掩码保留原累加器值。两个算子均返回新寄存器值，不修改 `acc`。
累积直方图的 bin 128–255 也包含小于 128 的源值计数。结果可通过 `pl.reg.store`
原地写回已读取的累加器区域。

分组掩码的组数和组大小必须为正静态整数，两者乘积必须是支持的掩码宽度。
每组活动数量为 INDEX 标量或整数字面量，范围为 `[0, group_size]`。
A5 上的 8 位、16 位和 32 位操作均可使用动态数量，包括输入为 UINT8 的 `chist` 和 `dhist`。
编译器检查常量数量，调用方保证动态数量在范围内。
这四个 API 均无 `pmode` 参数，自身不访问 `Vec` 内存。

### 7.5 压缩与连续写出

#### 寄存器内的保序压缩

| API 签名 | 操作数、结果与约束 |
| -------- | ------------------ |
| `squeeze(value, mask)` | 对一个完整的 256 字节 UINT16 或 UINT32 VecReg 保序压缩，分别要求 128 或 64 lane。只定义结果的选中前缀。返回同型 VecReg，无 `Vec` 访存。 |

掩码与 `value` 的 lane 数相同，按输入位置选元素。例如，选中一个 64 lane UINT32
寄存器中编号为 1、4、6 的 lane，结果为 `[x1, x4, x6, ...]`，仅 lane 0 到 2 的值有定义。
结果留在寄存器内，接口只返回 VecReg。

写回这一结果时，用 `pl.reg.active_mask(3, lanes=64)` 作为 `pl.reg.store` 的掩码，
它按压缩后的新位置选择元素。目标 Tile 的容量仍须覆盖第 7.2 节规定的完整 store 访问范围。

#### 将选中元素连续写回 Tile

处理多个数据块时，如果每块选中的元素数可能不同，而结果需要在 Tile 中紧邻排列，
使用连续写出流。每次调用 `squeeze_store_step` 时直接传入该块的源寄存器和选择掩码。

| API 签名 | 操作数、结果与约束 |
| -------- | ------------------ |
| `squeeze_store_init(dst, offset=0)` | 以元素 offset 开启写出流，返回初始 UReg 状态。offset 相对目标视图，初始化状态时求值一次。目标字节保持原值。 |
| `squeeze_store_step(curr_ureg, dst, value, mask)` | 消费当前 UReg，将选中 lane 按序追加到原目标，返回后继 UReg。每次提供与 `value` 同 lane 的掩码。 |
| `squeeze_store_flush(final_ureg, dst)` | 消费最后一个 UReg，将余下数据写入原目标，返回目标 Tile 别名。每条流恰好调用一次，零次 step 也要调用。 |
| `squeeze_store_status(flushed, dst)` | 把该流追加的字节数写入 UINT32 状态 Tile 的第一个元素，返回状态 Tile 别名。第一个参数取同一顺序代码块内最近一次 flush 的结果。空流写入零。 |

每次追加后，写入位置按本次选中的元素数前移。编译器传递下一次写入的 UB 指针，
由 PTOAS 处理不足 32 字节的尾部数据，`flush` 完成最后的写入。将一条流的所有
`step` 放在打开流的基本块内，或放在直接嵌套的一层顺序循环中。新流从零开始统计字节数。
两次追加之间若先执行 `reg.mem_bar`，再执行独立的 `reg.squeeze` 或无法证明 32 字节对齐的
读写，计数可能中断。请将这些操作移到第一次追加之前。

目标是连续静态 Vec Tile，dtype 与 UINT16/UINT32 输入一致。支持一维 Tile 及可无复制展平的
连续行优先二维 Tile。目标容量需覆盖 `offset + sum(selected_lanes)`，后续读取限于已初始化区域。
每个 UReg 状态只消费一次。由于写出流共用硬件字节计数器，一个 RegScope 同时只允许
一条活动流。在 `flush` 前，目标及其别名由该流独占。

每次追加使用完整的 256 字节 UINT16 或 UINT32 向量。同一 RegScope 中其他寄存器
操作沿用各自的 lane 数和类型约束。
当 64 个 lane 的前缀计数都包含当前 lane 时，`pl.reg.duplicate_highest(counts)`
会广播第 63 号 lane 中的整块计数。`pl.reg.mask_prefix_sum` 的结果不包含当前 lane，
因此应先为每个 lane 加上它自己的贡献值（0 或 1）。例如，64 个 lane 全部激活时，
最后一个 lane 的计数从 63 变为 64。

```python
with pl.reg_scope():
    state = pl.reg.squeeze_store_init(dst, offset=7)
    for i, (current,) in pl.range(0, 4, init_values=(state,)):
        value = pl.reg.load(src, offset=i * 64, lanes=64)
        keep = pl.reg.active_mask(9, lanes=64)
        next_state = pl.reg.squeeze_store_step(current, dst, value, keep)
        final_state = pl.yield_(next_state)
    written = pl.reg.squeeze_store_flush(final_state, dst)
```

这个片段从已初始化的 256 元素 UINT32 Vec Tile `src` 读取数据。每轮追加 9 个元素，
共写出 36 个元素，占据 `dst[7:43]`。目标是容量至少 43 的连续 UINT32 Vec Tile。

要在同一个 RegScope 内读取写出的字节数，请在进入作用域前创建形状为 `[8]` 的连续
UINT32 Vec Tile `status`。在 flush 后调用 `counts = pl.reg.squeeze_store_status(written, status)`，
再用 `nbytes = pl.tile.read(counts, [0])` 读取第一个字。使用 `auto_sync=False` 时，
请在这两次调用之间插入 `pl.reg.mem_bar("VST_LD")`。

上例中 `nbytes` 为 144（36 个元素 × 4 字节）。读取第一个字时，每一维的索引都应为零。
如果状态 Tile 的形状为 `[2, 8]`，请使用 `pl.tile.read(counts, [0, 0])`。
也可以在作用域外读取 `counts`。

当前后端要求循环内的 step 至少有一个 value 或 mask 输入随迭代变化，同一作用域内
各 step 也要使用可区分的 value/mask 生产者。

[PyPTO 连续写出约束](../../dev/language/06-register-operations.md) · [Ascend C 压缩与非对齐写出](https://asc.gitcode.com/api/SIMD-API/c_api/reg_compute/reg_permute_sel/asc_squeeze_and_storeunalign.html)
