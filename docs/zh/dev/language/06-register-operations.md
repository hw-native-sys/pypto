# 寄存器 API 参考

`pl.reg` 提供在 A5（Ascend950）`pl.reg_scope()` 内使用的逻辑向量和掩码操作。
本文完整列出当前支持的 `pl.reg` 操作、参数、返回类型和 dtype 限制。
下表中的所有操作名称均带有 `pl.reg.` 前缀。

编译器在早期将每个寄存器作用域提取为 `FunctionType.VF` 设备辅助函数，
`reg_scope()` 的前端语法不变。捕获的 Tile 和 Scalar 成为函数参数，Tile 别名可以
返回，寄存器和局部 Scalar 保留在辅助函数内部。

## 作用域与寄存器值

```python
import pypto.language as pl

@pl.function(type=pl.FunctionType.InCore)
def kernel(
    src: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec],
    dst: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec],
):
    with pl.reg_scope():
        x = pl.reg.load(src, lanes=64)
        mask = pl.reg.active_mask(32, lanes=64)
        y = pl.reg.add(x, x, mask=mask)
        out = pl.reg.store(dst, value=y, mask=mask)
    z = pl.tile.add(out, out)
```

`pl.reg_scope(*, auto_sync=True)` 没有 captures、结果列表或 yield，也不能嵌套。
`auto_sync` 必须是编译期 bool；省略或 `True` 保留 UB 屏障自动插入，
`False` 选择显式同步。
前端允许 InCore、AIV 设备上下文，包括 Opaque、Orchestration、Graph 函数内
在 outlining 前显式声明的 InCore 作用域。`ExpandMixedKernel` 后，寄存器区域必须
位于 AIV 函数内。禁止直接在调度代码中使用，也禁止在 RegScope 内嵌套调度作用域。
显式配置非 A5 目标时拒绝；尚未选定目标时，目标检查延迟到编译阶段。

### 显式 UB 屏障

`pl.reg.mem_bar(kind: str) -> None` 仅允许作为寄存器作用域内的语句，
精确生成 `pto.mem_bar "KIND"`，不能赋值、返回或作为表达式使用。
`kind` 是大小写敏感的编译期字符串，无默认值：

| 家族 | 可用类型 |
| ---- | -------- |
| VV | `VV_ALL`, `VST_VLD`, `VLD_VST`, `VST_VST` |
| VS | `VS_ALL`, `VST_LD`, `VLD_ST`, `VST_ST` |
| SV | `SV_ALL`, `ST_VLD`, `LD_VST`, `ST_VST` |
| SS | `SS_ALL`, `ST_LD`, `LD_ST`, `ST_ST` |

```python
# tile is initialized local Vec storage captured from outside the scope.
with pl.reg_scope(auto_sync=False):
    value = pl.reg.load(tile, lanes=64)
    pl.reg.mem_bar("VLD_VST")
    tile = pl.reg.store(tile, value=value)
    pl.reg.mem_bar("VST_VLD")
    value = pl.reg.load(tile, lanes=64)
```

手动作用域由作者提供所有必要的 RAW/WAR/WAW 和跨迭代屏障；自动作用域
也允许显式屏障。`ALL` 仅覆盖所属家族，`VV_ALL` 不覆盖标量访存。
这些屏障只约束同一 vecscope 内的 UB 访问，不能替代跨作用域、DMA、GM
或跨核同步。参见 [VF 编译契约](../codegen/03-vpto-vf-integration.md)。

内联 helper 可以包含 `reg_scope` 并接收显式标注的 Vec Tile。展开时继承调用方的
执行上下文，最终仍必须位于 AIV。寄存器值不能跨越 helper 边界，应返回由
`reg.store` 写入的 Tile。

`pl.Reg[lanes, dtype]` 表示向量寄存器（VecReg）。
`pl.Reg[lanes, pl.BOOL, pl.RegKind.MaskReg]` 表示谓词掩码（MaskReg）。
第三个可选类型注解参数为寄存器种类，默认为 `pl.RegKind.VecReg`。
通常直接根据操作推导寄存器类型。`lanes` 是静态正整数，表示逻辑元素数量，
不是张量 shape，也不是字节数。

外部 Tile 和只读 Scalar 是隐式输入。寄存器与局部 Scalar 不能通过区域外使用、
函数返回、循环结果、元组或向外部变量赋值逃逸；函数边界递归检查嵌套元组类型。Tile 操作数必须源于区域外；
`store` 和 `scatter` 返回的 Tile 别名可以在区域外使用。寄存器操作的返回值都必须赋给变量，
包括 `store` 和 `scatter`。将 `squeeze_store_step` 返回的状态赋给变量，并在循环内通过
`pl.yield_` 携带该状态。
`pl.hardware_loop()`（`HardwareLoopPolicy.Require`）
只能位于该词法作用域内，零次循环也不例外。循环 API 和 hardware-loop policy 参见
[语句](01-statements.md)。

当前 A5 codegen 边界及后端执行限制见 [VF 执行](../codegen/03-vpto-vf-integration.md#required-hardware-loops)。

## 通用参数与 dtype 记法

| 参数 | 含义 |
| ---- | ---- |
| `value`、`lhs`、`rhs` | 输入 VecReg。二元向量输入的 dtype、signedness 和 lane 数必须相同。 |
| `mask` | 控制操作生效 lane 的 BOOL MaskReg，lane 数与向量一致。`broadcast` 的掩码与目标向量的 lane 数一致。 |
| `seed` | 比较操作必需的控制掩码；seed 为 false 的 lane，其比较结果为 false。 |
| `scalar` | Scalar SSA 值或数值字面量。已有 SSA 必须匹配要求的 scalar dtype，不做隐式转换。 |
| `dtype` | 如 `pl.FP32` 的 dtype 常量，指定生成器输出或转换目标类型。 |
| `lanes` | 静态正整数逻辑元素数；load 和生成器通过关键字传入。 |
| `pmode` | 默认值 `"zero"` 将非激活 lane 清零。仅 `bitwise_xor` 还支持 `"merge"`，此时必须显式传入掩码，非激活 lane 保留 `lhs` 的原值。 |

签名中的 `*` 表示之后的参数只能按关键字传入。省略可选 mask 时所有 lane 参与。
除转换、位重解释、直方图、归约、`expdif` 和字节 `gather` 外，
结果保持输入向量 dtype 和 lane 数。不做隐式向量类型提升或
lane 广播。DSL 数值字面量会归一化为要求的 scalar dtype；整数参数不接受 Python
`bool`。原始 IR 和 Builder 操作数必须已具有要求的 dtype。

下表定义后续 API 表使用的精确 dtype 集合：

| 集合 | Dtype |
| ---- | ----- |
| `F` | FP16、FP32 |
| `I` | INT8、UINT8、INT16、UINT16、INT32、UINT32 |
| `S` | INT8、INT16、INT32 |
| `I16_32` | INT16、UINT16、INT32、UINT32 |
| `T` | FP16、BF16、FP32、INT8、UINT8、INT16、UINT16、INT32、UINT32 |
| `C` | FP16、BF16、FP32 及所有 `I` 类型 |

`+` 表示集合并集。BOOL 仅用于掩码；INDEX 用于 offset 和 active lane 数。
API 表未列出的 dtype 均不代表已支持。

## 内存操作

| API 签名 | 参数与行为 | 返回值 | Dtype |
| -------- | ---------- | ------ | ----- |
| `load(tile, offset=0, *, lanes, block_stride=None)` | 从 Vec UB Tile 读取 `lanes` 个连续元素或按 32 字节整块跨步读取。`offset` 为起始元素索引，支持 INDEX Scalar 或整数字面量。 | 与 Tile 同 dtype、包含 `lanes` 个元素的 VecReg | `T`。连续读还支持 FP4E2M1X2、FP4E1M2X2、FP8E4M3FN、FP8E5M2。 |
| `store(tile, offset=0, value=None, mask=None, *, block_stride=None)` | `tile`：目标 Vec Tile。`offset`：起始元素索引。`value`：必需的 VecReg，虽然 Python 默认值为 None。`mask`：可选写掩码；仅写入激活 lane，保留目标其他元素。 | `tile` 的 Tile 别名 | `T`；value 与 Tile dtype 必须一致 |

`block_stride` 是可选的静态正整数，范围为 `[1, 32767]`，单位为 **32 字节块**；
`offset` 的单位为元素。省略 stride 时连续访存。令元素字节数为 `E`、
块宽为 `B = 32 / E`，lane `i` 访问元素
`offset + (i // B) * block_stride * B + i % B`。
跨步 load 要求 `lanes` 为 `B` 的倍数，且实际读取的每个块均已初始化。
PTOAS 将其降为 `vsldb`。
单次访存的稀疏初始化证明最多检查 256 个块或已初始化区间。
如果整个包围区间已初始化，也能证明读取安全。
非活动 lane 和块间空隙保留原值。静态边界检查包含最后一个跨步块，初始化检查
仅认可实际写入的活动块。动态 offset 的运行时安全由调用者保证。内存效果查询返回
包含空隙的保守包围区间，用于依赖和生命周期分析。
PyPTO 为两种操作均生成 `i16` stride 操作数。
跨步 `reg.store` 还会生成与向量 lane 数相同的掩码，省略掩码时使用 `PAT_ALL`。
PTOAS 将 BF16 跨步写入降为 `vsstb`。例如
`pl.reg.store(dst, 16, values, mask, block_stride=16)` 将 128 个 BF16 lane
写入八个 NZ 面板，元素偏移为 `16, 272, ..., 1808`。首版不支持动态 stride 标量。
静态初始化分析每次最多记录跨步写入的前 256 个块，使编译工作量不随 lane 数量无限增长。
后续块不会因该次写入而被证明已初始化；若后续寄存器读取需要该区域，请预先初始化目标。
该分析预算不限制写入的 lane 数量，也不改变生成的写入操作。

offset 以**元素**计，不是字节。静态 offset 必须非负，完整的
访问范围必须位于 Tile 容量内（连续写入为 `[offset, offset + lanes)`），
masked store 也不放宽该限制。

`load` 读取请求的全部 lane。后续操作的 mask 可以丢弃不需要的结果，但整个读取范围
都必须位于已初始化的 `valid_shape` 内。例如，从偏移 32 加载 64 个 lane 时，
即使后续只写入 32 个 lane，仍会读取第 32 至 95 号元素。
需要按 lane 屏蔽内存读取时，请使用带 mask 的 `gather`。

一维 Tile 可直接使用；多维 Tile 需要显式连续行优先 View。除下文 BF16 NZ
RowPlusOne 写入外，拒绝带 padding、boxed 或 compact 的布局。FP4/FP8
加载也接受隐式连续二维 View。View 起始 offset 计入地址计算和底层分配边界检查。

### 原生编码加载与带 padding 的 NZ 写入

对于 packed FP4，`offset` 和 `lanes` 均以**字节载体**为单位，每个载体包含两个
FP4 值。PTOAS 根据逻辑 dtype、布局和使用方式选择物理加载分布模式。
满足对齐要求的 packed FP4 load 后续转为 BF16 时，可降为物理 `UNPK4` load
和 `P0` conversion。FP8 加载以普通元素计数，
FP8 到 FP32 同样选择原生扩宽指令。若 FP4 数据存储于 UINT8 Tile，先通过
`tile.reinterpret_view` 创建同形状的 packed FP4 Tile 别名。

BF16 Vec NZ Tile 选择 `compact=pl.CompactMode.row_plus_one` 时，要求逻辑
形状 `[rows, cols]` 静态、全量有效，且两维均为 16 的倍数。View 的
`start_offset` 必须为零或省略。实际分配
`(rows + 1) * cols * 2` 字节。可直接写入：
`reg.store(nz, row * 16 + panel * (rows + 1) * 16, value, mask, block_stride=rows + 1)`。
offset 是**物理 BF16 元素索引**，不是逻辑 ND 索引。每个 32 字节块落在下一个
NZ 面板的同一行；静态 offset 必须按 32 字节对齐，且不得指向 padding 行。
该布局仍不支持普通 load 或连续 store。A5 AIV 的 `tile.assemble` 可通过
`pto.tinsert` 将有效 NZ 数据搬入标准 Mat NZ Tile，跳过源 padding。

| 逻辑形状 | UB 字节数 | block_stride |
| -------- | --------: | -----------: |
| [16, 512] | 17,408 | 17 |
| [32, 128] | 8,448 | 33 |

当静态检查不能证明违规时，动态 offset 和 valid extent 会传递给后端；调用者负责
运行时边界和初始化。store 不扩大 `valid_shape`，不分配新存储，也不创建快照。
其结果与目标 Tile 具有相同类型，并引用同一存储。

## 向量与掩码生成器

| API 签名 | 参数与行为 | 返回值 | Dtype |
| -------- | ---------- | ------ | ----- |
| `broadcast(scalar, mask=None, *, lanes, dtype)` | 将指定 dtype 的标量或单 lane VecReg 广播到激活 lane，其余 lane 清零。含 squeeze-store 流的作用域仅支持标量输入。 | VecReg | `T` |
| `duplicate_highest(value, mask=None)` | 广播完整 256 字节 VecReg 的最后一个 lane。掩码仅控制目标，未激活的 lane 置零。 | 同型 VecReg | `T` |
| `index_gen(base, *, lanes, dtype, order="ascending")` | `base` 为标量起始值；第 `i` 个 lane 在 `"ascending"` 时为 `base + i`，在 `"descending"` 时为 `base - i`。base dtype 必须等于 `dtype`。 | VecReg | `F + I`；类型推导时即拒绝 BF16，不进入 codegen |
| `full_mask(*, lanes)` | 激活所有逻辑 lane。 | BOOL MaskReg | BOOL |
| `active_mask(active_lanes, *, lanes)` | 使用静态或运行时 INDEX 数量激活前缀 `[0, active_lanes)`。常量检查范围 `[0, lanes]`；运行时数量由调用者保证在该范围内。零产生全 false 掩码，输入数量保持不变。 | BOOL MaskReg | BOOL |

A5 VF 仅能捕获整数、FP32 和 INDEX 类型的运行时标量。
使用 FP16 或 BF16 的 `broadcast` 时，可传入数值字面量并指定 `dtype`，
也可在 VMI 中传入同类型的单 lane VecReg。

## 向量算术

以下每个 API 的签名均为 `(lhs, rhs, mask=None, *, pmode="zero")`，返回 VecReg。
`lhs`、`rhs` 是同类型向量；可选 `mask` 控制参与计算的 lane，非激活结果清零。

| API | 激活 lane 的计算 | Dtype |
| --- | ---------------- | ----- |
| `add` | `lhs + rhs` | `T` |
| `sub` | `lhs - rhs` | `T` |
| `mul` | `lhs * rhs` | FP16、BF16、FP32、INT16、UINT16、INT32、UINT32 |
| `div` | `lhs / rhs` | `F + I16_32` |
| `minimum` | 逐元素最小值 | `T` |
| `maximum` | 逐元素最大值 | `T` |

## 一元算术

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

## 整数位运算与向量移位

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

## 向量与标量算术及移位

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

scalar 移位量在 PyPTO 中是 INT16，发射为 PTOAS signless `i16`。
已有 INT32 SSA 移位量会被拒绝，不会被静默收窄。

## 比较、选择与掩码逻辑

| API 签名 | 参数与行为 | 返回值 | Dtype |
| -------- | ---------- | ------ | ----- |
| `compare(lhs, rhs, seed, *, predicate)` | 在必需的 `seed` 控制下比较同类型向量；`predicate` 指定比较关系。 | 与输入同 lane 的 BOOL MaskReg | `C` |
| `compares(value, scalar, seed, *, predicate)` | 在必需的 `seed` 控制下，将每个 lane 与同 dtype 的 `scalar` 比较。 | 与输入同 lane 的 BOOL MaskReg | `C` |
| `select(mask, true_value, false_value)` | `mask[i]` 为 true 时取 `true_value[i]`，否则取 `false_value[i]`。至少一个分支为 VecReg。标量分支按向量的 dtype 和 lane 数广播。 | VecReg | `F + I` 及 BF16 |
| `gather_lanes(value, indices)` | 在寄存器内重排元素。整数索引的元素位宽和 lane 数必须与 `value` 一致。 | VecReg | `F + I`，另有下表的 lane 限制 |
| `copy(dst, src, mask)` | 活动 lane 取 `src`，其余取 `dst`。两个向量的 dtype 和 lane 数相同，mask 与向量 lane 数匹配。 | VecReg | `T` |
| `copy_mask(src_mask, control_mask)` | 复制同 lane 数的控制 mask 选中的源谓词，并清零其他位。 | BOOL MaskReg | BOOL |
| `mask_and(lhs, rhs)` | 同 lane 掩码的布尔 AND | BOOL MaskReg | BOOL |
| `mask_or(lhs, rhs, control_mask=None)` | 对 lane 数相同的掩码做布尔 OR。可选控制掩码的 lane 数须与输入相同，未选中的 lane 为 false。 | BOOL MaskReg | BOOL |
| `mask_xor(lhs, rhs)` | 同 lane 掩码的布尔 XOR | BOOL MaskReg | BOOL |
| `mask_not(value, control_mask=None)` | 掩码布尔取反。可选控制掩码的 lane 数须与输入相同，未选中的 lane 为 false。 | BOOL MaskReg | BOOL |
| `mask_prefix_sum(mask)` | 对 64 lane MaskReg，统计每个 lane 之前为真的 lane 数 | INT32 VecReg，64 lane | BOOL |

PTOAS 0.80 的 VMI XOR 仅支持将非激活 lane 清零。`pmode="merge"` 先生成
`vxor`，再用 `vsel` 从 `lhs` 恢复非激活 lane。带掩码的 `broadcast` 先用
`vbrc` 广播，再将结果同时作为带掩码的 `vor` 的两个操作数，使非激活 lane 清零。
浮点值通过等位宽整数寄存器传递，保留零的符号位和 NaN 的载荷。
受控的 `mask_not` 和 `mask_or` 用 `vand` 将结果与控制掩码相与。
这些组合可能生成多条指令。在含 squeeze-store 流的作用域中，物理指令
`vdup`、`pnot` 和 `por` 直接接收控制掩码，合并模式的 XOR 仍使用 `vsel`。

`mask_prefix_sum` 为每个 lane 计算计数，包括掩码为假的 lane。掩码前四位为
`[true, false, true, true]` 时，结果前四个 lane 为 `[0, 1, 1, 2]`。
掩码最后一位不计入任何输出 lane。该操作也支持含 squeeze-store 流的 RegScope。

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

`gather_lanes` 通过 PTOAS `vselr` 在寄存器内选择元素。A5 按物理寄存器能容纳的
元素数对索引取模。8、16、32 位元素的模数分别为 256、128、64。
例如，FP32 的索引 65 选中 lane 1。较短的逻辑向量不会改变模数。
使用的结果必须来自已定义的源 lane。在无用结果影响输出或归约前，用 mask 将其屏蔽。
寄存器内选择不访问内存。下表列出支持的逻辑 lane 数。

| 元素位宽 | 支持的 lane 数 | 索引 dtype |
| -------- | -------------- | ---------- |
| 8 位 | 64、128、256 | INT8、UINT8 |
| 16 位 | 64、128 | INT16、UINT16 |
| 32 位 | 64 | INT32、UINT32 |

## 归约

| API 签名 | 参数与行为 | 返回值 | Dtype |
| -------- | ---------- | ------ | ----- |
| `reduce_sum(value, mask, *, reassoc=False, group_size=None)` | 对激活 lane 求和。`reassoc=True` 允许硬件树形求和重结合，浮点输入必须显式开启；整数输入可使用任意布尔值。 | 单 lane VecReg，或每组一个 lane | `F + I16_32` |
| `reduce_max(value, mask, *, group_size=None)` | 求激活 lane 的最大值 | 单 lane VecReg，或每组一个 lane | `F + I16_32` |
| `reduce_min(value, mask, *, group_size=None)` | 求激活 lane 的最小值 | 单 lane VecReg，或每组一个 lane | `F + I16_32` |
| `group_broadcast(value, *, lanes)` | 将分组归约结果广播回各自分组 | 含 `lanes` 个 lane、同 dtype 的 VecReg | `F + I16_32` |

`value` 为源向量；必需的 `mask` 与**源向量**同 lane，而非单 lane。
非激活输入对 sum 贡献 0，对 max 贡献类型最小值或负无穷，对 min 贡献类型最大值
或正无穷。不做隐式扩宽。结果仍是局部寄存器，可用 `store` 写出结果元素。

省略 `group_size` 时按整个向量归约为单 lane。给出 `group_size` 时，源向量按该
宽度切分为等长连续分组，每组产生一个 lane 并按组序排列，对应带 group count 的
PTOAS `vcadd`/`vcmax`/`vcmin`。组宽必须整除源 lane 数，且得到的**组数**必须为
1、2、4 或 8：A5 没有其他分组 layout，因此 16 组的请求在 trace 阶段即被拒绝，
而不是留到 layout 分配时失败。64 lane 上的 MX group-32 量化即 `group_size=32`，
得到两组。

`group_broadcast` 正是消费这种结果，把每组的值写回该组的所有 lane，使每组的
scale 能直接除回它来源的激活值。组数取自源 lane 数，不单独传入——单独传入只可能
与操作数矛盾。`lanes` 是广播回的宽度，必须是组数的整数倍。

```python
with pl.reg_scope():
    x = pl.reg.load(src, lanes=64)
    mask = pl.reg.full_mask(lanes=64)
    # 每 32 个元素的 MX 分组求一个 amax，再广播回该组的 32 个 lane。
    amax = pl.reg.reduce_max(pl.reg.abs(x, mask), mask, group_size=32)
    scale = pl.reg.group_broadcast(amax, lanes=64)
    scaled = pl.reg.div(x, scale, mask)
    out = pl.reg.store(dst, value=scaled)
```

```python
with pl.reg_scope():
    x = pl.reg.load(src, lanes=64)
    mask = pl.reg.active_mask(32, lanes=64)
    y = pl.reg.adds(x, 1.0, mask)
    positive = pl.reg.compares(y, 0.0, mask, predicate="gt")
    selected = pl.reg.select(positive, y, x)
    total = pl.reg.reduce_sum(selected, mask, reassoc=True)
    out = pl.reg.store(dst, value=total)
```

## Dtype 转换

`convert(value, *, dtype, mask=None, rounding=None, saturate=None)` 返回具有目标 `dtype` 的 VecReg。
普通转换保持 lane 数，packed FP4 解码使 lane 数翻倍，编码使 lane 数减半。`value` 为源 VecReg。`rounding` 指定受支持收窄转换
的舍入策略，`saturate` 显式指定是否饱和。它们不是通用开关，仅下表中的转换对可接受。

| 源类型 | 目标类型 | `rounding` | `saturate` |
| ------ | -------- | ---------- | ---------- |
| FP16 | FP32 | 必须省略 | 必须省略 |
| BF16 | FP32 | 必须省略 | 必须省略 |
| FP4E2M1X2 / FP4E1M2X2 | BF16 | 必须省略 | 必须省略 |
| FP8E4M3FN / FP8E5M2 | FP32 | 必须省略 | 必须省略 |
| FP32 | FP16 | R/A/Z；DSL 默认 R | 必需：True 或 False |
| FP32 | BF16 | R/A/Z；DSL 默认 R | 必需：True 或 False |
| FP32 | FP8E4M3FN | R/A/Z；DSL 默认 R | 必需：True 或 False |
| FP32 | INT32 | R/A/F/C/Z；DSL 默认 Z | 必需：True 或 False |
| INT32 | FP32 | 必须省略 | 必须省略 |
| INT8 | FP16 | 必须省略 | 必须省略 |
| INT8 | INT16 | 必须省略 | 必须省略 |
| INT16 | INT32 | 必须省略 | 必须省略 |
| UINT8 | UINT16 | 必须省略 | 必须省略 |
| UINT16 | UINT32 | 必须省略 | 必须省略 |
| INT32 | INT8 | 必须省略 | 必需：False |
| INT8 / UINT8 | INT32 / UINT32（同有符号性） | 必须省略 | 必须省略 |
| INT32 | INT16 | 必须省略 | 必需（True 或 False） |
| INT16 | INT8 | 必须省略 | 必需：False |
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
| HF8 | FP32 / FP16 / BF16 | 必须省略 | 必须省略 |
| FP32 / FP16 | HF8 | 必须省略 | 必需（True 或 False） |
| BF16 | FP4E2M1X2 / FP4E1M2X2 | R/A/F/Z/C（DSL 默认 R） | 必须省略 |
| INT32 | UINT16 / UINT8 | 必须省略 | 必需（True 或 False） |
| INT16 | UINT8 | 必须省略 | 必需（True 或 False） |
| UINT32 | INT16 | 必须省略 | 必需（True 或 False） |
| UINT32 / UINT16 | INT8 | 必须省略 | 必需：False |

R 为最近偶数舍入；A 为就近舍入，恰好居中时远离零；F 为向负无穷舍入；C 为向正无穷舍入；
Z 为向零舍入。H 在表中列出时表示 half-up 舍入。
`saturate=True` 表示饱和转换，限制到目标类型范围；`saturate=False` 表示非饱和转换。
所有受支持的转换均可传入 `mask`，每个源 lane 对应一个谓词，未激活的源 lane 产生零。
packed FP4 解码时，同一个源谓词控制该字节产生的两个 BF16 lane。
BF16 编码为 packed FP4 时，掩码在打包前分别控制每个 BF16 lane。
普通跨 dtype 转换将源掩码直接传给 `pto.vmi.vcvt`。
PTOAS v0.79 对整数拓宽和非饱和整数收窄使用没有谓词操作数的指令。
PyPTO 在转换前使用带谓词的位运算清零未激活的源 lane。
Packed FP4 编码也在配对前清零未激活的 BF16 lane。
省略 `mask` 时转换所有逻辑 lane。`convert` 要求源和目标 dtype 不同。
原始 IR/Builder 调用必须在要求舍入属性
的转换中显式传入归一化后的 rounding；上表默认值由 DSL 封装提供。

FP8 和 HF8 转换保留逻辑 lane 数并产生紧凑的字节值。使用
`interpret_cast(result, dtype=pl.UINT8)` 可通过整数 Tile 写出原始字节。
FP8 和 HF8 算术及直接寄存器存储仍不支持。packed FP4 转换使用原生 VMI `bf16x2`
表示相邻的两个 BF16 lane。使用 `interpret_cast(result, dtype=pl.UINT8)` 写出 packed FP4 字节。

## Ascend 950 寄存器边界行为

以下示例适用于 Ascend 950PR/950DT 的活跃 lane。除特别说明外，算术示例采用
INF/NAN 模式。`convert` 的 `saturate` 参数仅作用于本次转换。

### 移位与整数运算

`shift_left` 和 `shift_right` 按 lane 指定移位量，`shift_lefts` 和 `shift_rights`
共用一个 INT16 移位量。负数表示反向移位。有符号数右移补符号位，无符号数右移和左移均补零。
当移位量的绝对值超过元素位宽时，只有负数实际执行算术右移才得到 −1，其余情况都得到 0。
例如，对 INT16 的 −8 左移 −2 位得到 −2，左移 −17 位得到 −1，右移 −17 位得到 0。

整数 `index_gen` 在类型边界回绕。例如 INT8 从 126 递增，前三项为 126、127、−128。
非饱和整数运算中，`add`、`sub`、`mul` 保留低位。例如 INT32 的 MAX + MAX 得到 −2，
启用整数饱和时得到 MAX。需要完整的 32 × 32 位乘积时使用 `mull`。
若要求整数 `div` 的商可表示，应通过执行掩码排除除数为零和有符号 MIN / −1 的情况。

### 转换与浮点结果

| 操作 | 活跃 lane 的结果 |
| ---- | ---------------- |
| FP32 转 INT32 | 对 2.5，`R` 得 2，`A` 得 3。对 −1.7，`Z` 得 −1，`F` 得 −2。NaN 得 0，±Inf 分别得到整数上限和下限。 |
| 整数窄化 | 对支持两种模式的类型对，饱和时截到目标范围，非饱和时保留低位。INT32 的 32768 转 INT16，饱和时得 32767，非饱和时得 −32768。 |
| FP32 按 `R` 转 FP16 | 饱和时 ±Inf 转为 ±65504，NaN 转为 0。非饱和时保留 ±Inf 和 NaN。FP8E4M3FN 等格式无法表示无穷大。 |
| 浮点 `div` | 非零有限数除以 ±0 得到带符号的无穷大。零除以零、无穷大除以无穷大均得到 NaN。 |
| `sqrt`、`log`、`exp` | `sqrt(-0)` 保留 −0。负数的平方根和对数为 NaN。`log(±0)` 为 −Inf。`exp(-Inf)` 为 0，`exp(+Inf)` 为 +Inf。 |

算术饱和结果与类型有关。例如在饱和模式下，`sqrt(-1)` 对 FP16 得到 0，对 FP32 得到 NaN。
详见 Ascend C [边界值表](https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/api/appendix/reg_vector_compute_interface_boundary_value_summary.md)
和[转换模式](https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/api/SIMD-API/c_api/reg_compute/reg_convert/rounding_mode.md)。

### 双输出与 UB 索引访存

- `mull` 将非活跃 lane 的高低两半都清零。`intlv` 和 `dintlv` 的第 i 个掩码位
  同时控制重排后**两个输出**的第 i 个位置。
- `addc`、`addcs`、`subc`、`subcs` 每个 lane 返回低 32 位和一个标志位。
  执行掩码将非活跃结果清零。只在活跃 lane 使用标志位。置位对加法表示进位，对减法表示无借位。
  `addcs` 和 `subcs` 的独立输入 `carry_in` 分别贡献 +carry 和 −(1 − carry)。
- `gather` 和 `scatter` 的硬件 UB 基址即使在全零掩码下也必须有效且 32 字节对齐。
  计算基址时要计入 Tile 视图起点及折入指针的 `base_offset`。从对齐的 FP32 起点偏移
  8 个元素仍对齐。各索引只需指向有效元素。活跃地址必须在 Tile 和实际可用 UB 范围内。
  `gather_lanes` 的寄存器回绕规则不适用于 UB 访存。
- 非活跃的 gather 跳过读取并返回零，非活跃的 scatter 跳过写入。多个活跃 scatter
  写同一地址时，无法确定保留哪个值。存在依赖的 UB 访问需通过相应内存屏障保证顺序。
  对 8 位数据，gather 零扩展到 16 位（0xff 得到 255）。原生 8 位 scatter
  使用物理偶数字节位置，PyPTO 仍按每个索引对应一个逻辑值传参。

## 扩展 VMI 操作

以下 API 位于 `pl.reg`，发射对应的 `pto.vmi.v*` 操作。除 `mula`、`intlv`、`dintlv` 的 mask 可选外，
其余操作均要求执行掩码。算术 `pmode` 为 `"zero"`；进借位操作和 `scatter` 不暴露
`pmode` 参数。除表中特别说明外，向量输入的 dtype、符号性和 lane 数必须一致。
已有 Scalar SSA 不会被隐式转换；`axpy`/`lrelu` 的 Python 标量字面量按向量 dtype 归一化。

| API（位置参数） | VMI op | 结果和约束 |
| --------------- | ------ | ---------- |
| `expdif(x, max_value, mask)` | `vexpdif` | 融合 `exp(x - max_value)`；FP16/FP32 输入，始终返回 FP32 |
| `axpy(x, acc, alpha, mask)` | `vaxpy` | 融合 `alpha * x + acc`；FP16/FP32，alpha 为标量 |
| `mula(acc, lhs, rhs, mask=None)` | `vmula` | 融合 `acc + lhs * rhs`；FP16/BF16/FP32 或有符号/无符号 16/32 位整数 |
| `lrelu(x, slope, mask)` | `vlrelu` | Leaky ReLU；FP16/FP32，slope 为标量 |
| `prelu(x, alpha, mask)` | `vprelu` | PReLU；FP16/FP32，alpha 为逐 lane 向量 |
| `mull(lhs, rhs, mask)` | `vmull` | 乘积的两个 32 位部分 `(low, high)`；INT32/UINT32，64/128/256 lanes |
| `addc(lhs, rhs, mask)` | `vaddc` | `(result, carry)`；INT32/UINT32 |
| `subc(lhs, rhs, mask)` | `vsubc` | `(result, not_borrow)`；INT32/UINT32 |
| `addcs(lhs, rhs, carry_in, mask)` | `vaddcs` | `lhs + rhs + carry_in` 的 `(result, carry_out)`；INT32/UINT32 |
| `subcs(lhs, rhs, carry_in, mask)` | `vsubcs` | `lhs - rhs - (1 - carry_in)` 的 `(result, not_borrow_out)`；INT32/UINT32 |
| `gather(tile, offsets, mask, base_offset=0)` | `vgather` | 带掩码的索引 UB 读取；非活动结果 lane 为零 |
| `scatter(tile, offsets, value, mask, base_offset=0)` | `vscatter` | 带掩码的索引 UB 写入；返回目标 Tile 别名 |
| `intlv(lhs, rhs, mask=None)` | `vintlv` | 交织后的 `(low, high)`；lane 数必须为偶数 |
| `dintlv(lhs, rhs, mask=None)` | `vdintlv` | 解交织后的 `(even, odd)`；lane 数必须为偶数 |

未知索引或动态读取不会关闭同一分配上已知静态读取的初始化检查；调用者仍需保证
未知读取自身的安全。

双结果通过一个返回元组的 IR Call 和两个 SSA 结果表达。元组、其投影和进借位掩码
都只能在定义它们的 RegScope 中使用。索引双结果前必须先绑定调用，例如
`pair = pl.reg.mull(a, b, mask)`，再取 `low = pair[0]`；不支持直接写
`pl.reg.mull(a, b, mask)[0]`。跨 `if` 合流或循环传递时，必须先拆包为独立
寄存器，例如 `low, high = pl.reg.mull(a, b, mask)`；校验器拒绝元组类型的
合流结果和循环携带值。`mull` 的两部分保留输入的符号性。
减法的进位掩码以 **true 表示无借位**，与控制执行的 mask 是两个不同参数。
PyPTO 直接生成带 mask 的 interleave。`intlv`/`dintlv` 两个输出的非活动 lane
均为零，活动 BF16 值保持原始位模式。省略 mask 时，所有 lane 均活动，并保留融合机会。

`tests/st/runtime/vpto/test_reg_interleave_onboard.py` 检查显式和省略 mask 时的两个输出，
包括原始位模式和保护区域。`@st.cases` 用例矩阵（`test_reg_interleave_onboard`）覆盖不短于单个物理寄存器的向量。
短向量已用 PTOAS v0.77 通过编译检查，A5 数值验证仍待完成。
先在不占卡时准备产物，再在 A5 上执行保存的产物：

```bash
python -m pytest tests/st/runtime/vpto/test_reg_interleave_onboard.py \
  --platform=a5 --collect-only -q --prepared-cases=build/interleave --precompile-workers=16
task-submit --device auto --run \
  'python -m pytest tests/st/runtime/vpto/test_reg_interleave_onboard.py --platform=a5 --prepared-cases=build/interleave --device="$TASK_DEVICE" -v'
```

```python
# Inside a reg_scope, with matching UINT32 registers lo_a/lo_b/hi_a/hi_b:
lo, carry = pl.reg.addc(lo_a, lo_b, mask)
hi, carry_out = pl.reg.addcs(hi_a, hi_b, carry, mask)
product_lo, product_hi = pl.reg.mull(lo_a, lo_b, mask)
interleaved_lo, interleaved_hi = pl.reg.intlv(lo_a, lo_b, mask)
a, b = pl.reg.dintlv(interleaved_lo, interleaved_hi, mask)
```

索引访存的 `offsets` 为 UINT16/UINT32 VecReg，lane 数必须与值/结果及 mask 一致。
索引按**元素**计数，相对于 Tile view 的起点。8/16 位 Tile 元素使用 UINT16
offsets，32 位 Tile 元素使用 UINT32 offsets，与 PTOAS 的物理索引路径保持一致。
gather 将 INT8/UINT8 源数据分别零扩展为 INT16/UINT16，其余结果保持 Tile dtype。
scatter 的值必须匹配 Tile dtype。已有的连续 Vec Tile 几何约束仍然适用。

调用者负责保证活动索引不越界，且 gather 读取的元素已初始化。活动 scatter 索引
必须互不相同。非活动 lane 不访问内存；scatter 保留所有未写入元素，也不扩大
`valid_shape`。索引访存效果保留分配根和掩码，但区间端点未知；与动态 offset 一样，
不构成静态初始化证明。VF helper 保守捕获整个 Tile：gather 为 `read`，scatter 为
`readwrite`。不同 dtype 的捕获通过同一 UB 基址派生出的对应类型指针访问。

索引 codegen 依赖 PTOAS，对同一 vecscope 内未知的索引访存
范围进行同步，包括 RAW、WAR 和 WAW 依赖。该版本包含
[PTOAS #1730](https://github.com/hw-native-sys/PTOAS/issues/1730) 的修复，
因此 PyPTO 不再为每次索引访问发射 `VV_ALL` 屏障。VF 依赖分析由 PTOAS 负责；
PyPTO 不会在生成的 LLVM 中重新检查屏障覆盖。Caller/helper 边界与 GM 同步
保留已有机制。

```python
with pl.reg_scope():
    offsets = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
    mask = pl.reg.active_mask(32, lanes=64)
    values = pl.reg.gather(src, offsets, mask)
    out = pl.reg.scatter(dst, offsets, values, mask)
```

## IR Builder 与查询

| API | 含义 |
| --- | ---- |
| `with ib.reg_scope(span=None, *, auto_sync=True):` | 在 Python IRBuilder 中打开寄存器区域。 |
| `ib.emit_reg(name, op_name, args, kwargs=None, span=None)` | 构造命名操作。`op_name` 是如 `"reg.add"` 的注册名称；`args` 为 IR 操作数，`kwargs` 为操作属性。 |
| `ib.emit_reg_mem_bar(kind, span=None)` | 构造无结果的显式 UB 同步屏障。 |
| `ib.emit_reg_store(name, tile, value, offset=0, mask=None, span=None, *, block_stride=None)` | 构造命名 store，返回目标 Tile 别名。 |
| `ir.get_reg_op_spec(name)` | 查询操作的区域要求和 VMI emitter。 |
| `ir.get_reg_memory_effect(call)` | 查询 load/store 的目标 Tile、已知根分配、读写类型、半开元素区间和可选 mask；未知根或区间端点仍表示未知。 |

C++ IRBuilder 提供 `BeginRegScope`、`EmitReg`、`EmitRegStore`、`EndRegScope`。
Builder 与 DSL 共享类型及参数检查。完成函数时检查区域归属；`RegScopeValid`
验证手工 IR，`MixedKernelExpanded` 检查最终 AIV placement。内存效应查询保留
mask，但不据此认定整个缓冲区已初始化或访问区间互不重叠。

手动同步区域打印为 `pl.reg_scope(auto_sync=False)`。其他非空属性或非空
`name_hint` 会导致打印报错；二进制序列化保留这些字段。空区域打印为 `pass`。
以上 API 列表表示当前前端支持范围；PTOAS 中没有对应上述 API 的指令尚未通过
`pl.reg` 暴露。

## 位重解释、直方图与分组掩码

| API | PTOAS 算子 | 契约 |
| --- | ---------- | ---- |
| `interpret_cast(value, *, dtype)` | `vinterpret_cast` | 保留所有位。目标支持 `T`，源支持 `T`、FP8E4M3FN、FP8E5M2 和 HF8。Packed FP4（FP4E2M1X2 或 FP4E1M2X2）仅可重解释为 UINT8。结果 lane 数为 `input_lanes * input_bits / output_bits`，必须整除。 |
| `chist(acc, source, mask)` | `vchist` | `result[b] = acc[b] + count(active source <= b)`，按 65536 取模。 |
| `dhist(acc, source, mask)` | `vdhist` | `result[b] = acc[b] + count(active source == b)`，按 65536 取模。 |
| `create_group_mask(active_elems_per_group, *, num_groups, group_size)` | `create_group_mask` | 返回 `num_groups * group_size` lane 的 BOOL MaskReg；当 `i % group_size < active_elems_per_group` 时，第 `i` lane 有效。 |

直方图的 `source` 为 UINT8 VecReg，掩码 lane 数必须与**源**一致。
累加器与结果独立使用 128 或 256 lane 的 UINT16 VecReg，分别覆盖 bin 0–127 或 0–255。
掩码不控制累加器 bin；空掩码保留原累加器值。两个算子均返回新寄存器值，不修改 `acc`。
累积直方图的 bin 128–255 也包含小于 128 的源值计数。结果可通过 `pl.reg.store`
原地写回已读取的累加器区域；PTOAS 根据访存与 SSA 数据依赖确定顺序。
A5 回归覆盖两个直方图算子的 128/256-bin 原地更新，包括累加器溢出回绕。

分组掩码的组数和组大小必须为正静态整数。每组活动数量为 INDEX 标量或整数字面量，
范围为 `[0, group_size]`。支持动态数量，由调用者保证范围；常量数量会在构造时检查。
这四个 API 均无 `pmode` 参数，自身不访问 UB 内存。

在 A5 上，动态分组掩码要求 `group_size` 为 2 的幂，支持 8、16 和 32 位元素，
包括直方图的 UINT8 输入。对于其他正整数组大小，请传入常量活动数量。

VF helper 支持混合 Tile dtype：
从同一 UB 基址派生对应类型的指针，偏移按各 Tile 自身的元素位宽计算。

可选 `base_offset` 是以源/目标元素为单位的 INDEX 标量偏移，在应用无符号向量索引之前
叠加到 Tile view 原点。它移动 UB 指针，不广播偏移或扩宽索引。
调用方仍须保证动态活动地址的边界及初始化；非活动 lane 不访问内存。
现有调用默认使用零基址偏移。

`intlv` 和 `dintlv` 可省略 mask，表示所有 lane 均活动。
显式 mask 仍保证非活动结果为零；省略 mask 无需额外的结果清零选择指令。
相邻的两次 BF16 load 后接无 mask 的 `dintlv` 因此可降低为 A5 `DINTLV_B16`，
后续 `convert` 自动选择所需 EVEN/ODD 部分。物理转换部分仍由后端决定。

## 保序压缩与连续写出

`squeeze(value, mask)` 将选中的 lane 按原顺序压到寄存器开头。输入必须是一个
完整的 256 字节 UINT16 或 UINT32 寄存器，分别为 128 或 64 个 lane，并提供同
lane 数的 mask。只有选中元素组成的前缀有定义；写回时应使用选中数量对应的
前缀 mask。该操作保持整数位模式，包括大于 `2**24` 的 UINT32。

```python
with pl.reg_scope():
    value = pl.reg.load(src, lanes=64)  # UINT32 Tile
    keep = pl.reg.active_mask(9, lanes=64)
    packed = pl.reg.squeeze(value, keep)
    out = pl.reg.store(dst, value=packed, mask=keep)
```

多批数据需要在 UB 中连续追加时，显式使用
`squeeze_store_init/step/flush`。通过 `pl.range(..., init_values=...)`
携带不透明状态，并在循环体中 yield 更新后的状态：

```python
status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
with pl.reg_scope():
    init_ureg = pl.reg.squeeze_store_init(dst, offset=7)
    for i, (curr_ureg,) in pl.range(0, 4, init_values=(init_ureg,)):
        value = pl.reg.load(src, offset=i * 64, lanes=64)
        keep = pl.reg.active_mask(9, lanes=64)
        next_ureg = pl.reg.squeeze_store_step(curr_ureg, dst, value, keep)
        final_ureg = pl.yield_(next_ureg)
    written = pl.reg.squeeze_store_flush(final_ureg, dst)
    # dst[7:43] contains four selected prefixes, without gaps.
    status = pl.reg.squeeze_store_status(written, status)
nbytes = pl.tile.read(status, [0])
```

使用 `pl.reg.squeeze_store_status` 读取硬件追加计数。第一个参数取最近一次
flush 的返回值，第二个参数取连续的 UINT32 Vec Tile。计数单位为**本次追加的字节数**，
不包含初始偏移，空流写入零。该操作仅更新状态视图起点的一个字。请在与 flush 相同的
顺序代码块中调用 `squeeze_store_status`，再初始化下一条流。标量读取可以稍后执行。

默认 `auto_sync=True` 时，由 PTOAS 决定插入哪些屏障。手动同步时，可用以下写法
显式表达原生内核中 flush、状态写入和标量读取之间的顺序。

```python
with pl.reg_scope(auto_sync=False):
    state = pl.reg.squeeze_store_init(dst)
    # 在这里追加选中的元素。
    written = pl.reg.squeeze_store_flush(state, dst)
    pl.reg.mem_bar("VST_VLD")
    status = pl.reg.squeeze_store_status(written, status)
    pl.reg.mem_bar("VST_LD")
nbytes = pl.tile.read(status, [0])
```

目标参数是 Tile，不是指针。只有 `init` 接收 `offset`，它在初始化时求值一次，
以元素为单位、相对 Tile 连续视图起点计算，并叠加已有的 View `start_offset`。
例如视图起点为 32、`offset=7` 时，从底层分配的第 39 个元素开始写。
`step` 和 `flush` 不接收 offset，直接延续已有状态链。每次 `step` 使用与 `init` 相同的目标，
mask 的 lane 数必须与 VecReg 一致。追加整个寄存器或已知前缀时，分别使用 full
mask 或 prefix mask。squeeze 结果的尾部未定义，因此 mask 只能选择其中已定义的前缀。

`init` 初始化 UReg 追加状态并返回不透明的 `RegKind.UReg` 值；它不初始化目标
Tile。每次 `step` 必须消费当前循环携带的 UReg 值并返回后继值；循环通过 `init_values`
和 `pl.yield_` 携带它。循环外消费 `pl.yield_` 绑定的循环结果（上例为 `final_ureg`），
循环结束后恰好调用一次 `flush`。
后端将状态链降低为一次 alignment 初始化、循环携带的 `!pto.align`、每轮
`vstur "POST_UPDATE"` 和最后一次 `vstar`。`flush` 返回目标 Tile 的 alias，不会
清零未写容量。调用方负责保证输出容量，并只读取已写入的前缀。

输入可能没有任何数据块，例如某个批次没有候选元素。循环执行零次时，初始状态原样
传给循环结果。已经初始化的链仍然需要恰好一次 flush，即使一次 step 都没有执行；
此时追加零个元素，目标内容保持原值。没有 step 的顺序语句也遵循相同规则：

```python
with pl.reg_scope():
    ureg = pl.reg.squeeze_store_init(dst, offset=7)
    written = pl.reg.squeeze_store_flush(ureg, dst)
```

这样，运行时数据块数量为零或非零都使用同一套 init/step/flush 契约，用户无需另写
条件分支。编译器可以删除已经证明为空的循环，同时转发其初始状态。

PTOAS 0.77 仍将 stored 形式的 VSQZ 标为纯操作，但该指令会推入供 VSTUR
消费的 SQZN 计数。在 PTOAS 完成副作用建模前，验证器拒绝 value 和 mask 都是
循环不变量的写入：至少一个输入必须在当前循环内加载或由循环变量推导。
输入也可以来自循环携带的寄存器，由 `pl.yield_` 用这样的值更新。
同一 RegScope 内多个 step 也不能复用等价的 value/mask 生产者，以免
公共子表达式消除删掉必需的 SQZN 生产者。这包括对同一 value 使用等价的 full mask
或 prefix mask 重复写出，即使这些 mask 分别构造。这是保守的后端限制，追加语义保持不变。

在 A5 上使用 PTOAS 0.77 时，避免在同一 RegScope 内用相同 mask 追加两次从同一未修改地址
加载的值。PTOAS 可能合并这两个 stored VSQZ，导致其中一个 VSTUR 缺少 SQZN 计数。
也应避免在同一 RegScope 内关闭后重新开启流，因为 PTOAS 可能把第二次 AR 重置调度到
第一次 VSTAR flush 之前。受影响用例及后续验证见
[PTOAS #1779](https://github.com/hw-native-sys/PTOAS/issues/1779)。

目标必须是静态一维 Vec Tile，或可以按行优先顺序无复制展平的二维 Vec Tile；
dtype 与输入一致且为 UINT16/UINT32。默认连续布局和显式连续 stride 都可以：
`[2, 64]` 配合 stride `[64, 1]` 合法，stride `[96, 1]` 有行间空隙，会被拒绝。
长度为一的轴不产生间隔，单行、单列视图也支持。首版不支持 boxed、padding、compact
和非退化列优先视图。仅改变 shape 不会让带间隔的视图变连续。
offset 包含 Tile View 起点；入口检查静态容量边界。
与动态 register store 相同，调用方必须保证运行时
`offset + sum(selected_lanes) <= dst_capacity`。接口不会截断或扩容；写出序列
前后的字节保持原值，后续会读取的尾部需要事先初始化。

状态是局限于同一 RegScope 的线性值：每次只消费当前状态，用 step 的结果替换它，
并在退出区域前恰好 flush 一次。状态不能通过函数返回或容器逃逸。活动链期间不得
读写、重绑定目标或其别名。流的开启点只能被顺序 for 循环包围，通过 `init_values` 和
`pl.yield_` 显式携带状态，最多嵌套四层。活动链要求直线控制流或顺序 for 循环，
通过 lane mask 筛选。

当前基于 AR 的 lowering 同时支持一条**活动**追加链。IR 支持 flush 后开启下一条链，
实际执行受上述 PTOAS 0.77 调度限制。Ascend C 分别规定 load 和 store 非对齐寄存器上限为四个。
squeeze-store 还使用共享 AR 状态。支持多条同时活动的 squeeze 链需要独立管理游标与计数，并验证后端；
仅增加资源数量限制不能提供这一能力。参见[寄存器数量限制](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/reg_vector_compute/register_data_types/UnalignRegForLoad-UnalignRegForStore.md)
和 [squeeze-store 的 AR 语义](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0324.html)。

squeeze-store 的对齐状态使用物理 micro 指令，含流的整个 register scope
使用物理寄存器 codegen。支持连续 load/store、标量广播、索引生成、位重解释、
比较、选择、squeeze，以及 mask 生成、逻辑运算与前缀计数。流处于活动状态时，
同一作用域内也可使用 `add`、`adds`、`bitwise_xor`、`duplicate_highest` 和 `gather`。
每个向量占用完整的 256 字节寄存器，掩码含 64、128 或 256 个 lane。
流本身仍仅支持追加 UINT16 或 UINT32。索引读取时，标量基址偏移与视图起点
只对 UB 指针生效一次。对流的目标或其别名做 gather 前，必须先 flush。

在此路径中，`duplicate_highest` 生成带 `position = "HIGHEST"` 的 `pto.vdup`。
不含流的 scope 使用 VMI，先用 `vbrc` 广播最后一个 lane 的索引，
再用 `vselr` 读取该 lane。可选掩码决定保留哪些结果。
