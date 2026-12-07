# 寄存器作用域用户手册

本手册面向在 A5 上开发 AIV 子算子的 PyPTO 用户。正文使用 FP32 向量加法说明寄存器加载、计算和掩码写回。第 7 章列出寄存器接口与约束。

## 1. 使用场景

`pl.reg_scope()` 在 InCore 代码中划出一个寄存器计算区域。典型用途包括多步向量表达式、掩码写回、分组归约，以及通过寄存器访问 `Vec`。

| 写法 | 适用操作 |
| ---- | -------- |
| 普通 Tile 操作 | 用 Tile 表达搬运、矩阵乘、向量计算和流水边界 |
| `pl.reg_scope()` | 从 Vec Tile 载入向量，在寄存器中执行多步计算，再将选定的 lane 写回 |

[PyPTO 编程模型](../03-programming-model.md) · [内存与数据搬运](03-memory.md) · [编译指南](../execution/00-compile.md)

## 2. 第一个 RegScope 片段

在 A5 AIV kernel 中准备三个已初始化的一维 FP32 Vec Tile，`lhs_tile`、`rhs_tile` 和 `out_tile` 各有 64 个元素。INDEX Scalar `n` 指定更新的元素数，取值范围为 `[0, 64]`。

```python
with pl.reg_scope():
    x = pl.reg.load(lhs_tile, lanes=64)
    y = pl.reg.load(rhs_tile, lanes=64)
    active = pl.reg.active_mask(n, lanes=64)
    summed = pl.reg.add(x, y)
    out_tile = pl.reg.store(out_tile, value=summed, mask=active)
```

两次加载各读取完整的 64 个元素。掩码将写回限制在前 `n` 个元素，`out_tile` 的其余元素保留原值。后续 Tile 操作可以使用返回的 Tile 别名。

## 3. 类型、访存与作用域

- `pl.Reg[lanes, dtype]` 表示 VecReg。掩码用 `pl.Reg[lanes, pl.BOOL, pl.RegKind.MaskReg]`。通常由 OP 推导类型。逻辑 lane 数是静态正整数，实际寄存器布局由后端决定。
- 区域隐式捕获外部 Vec Tile 和读取的外部 Scalar。先在区域外准备 Tile，区域内用 `pl.reg.load` 和 `pl.reg.store` 访问这些 Tile。
- 寄存器值和区域内定义的 Scalar 的使用范围限于该区域。要把计算结果传给区域外的 Tile 操作，应在区域内写回外部 Tile，并使用 `reg.store`、`reg.scatter` 或流式写回返回的 Tile 别名。别名共享目标存储，写入范围也不会扩展目标的 `valid_shape`。
- 进入 `reg_scope` 时必须处于设备执行上下文。显式 `pl.at(level=pl.Level.CORE_GROUP)` 可提供该上下文。Mixed kernel 中的寄存器作用域必须在 AIV 上执行。寄存器作用域不能嵌套，也不能直接用作编排作用域。

例如，区域内定义的 `value = pl.reg.load(src, lanes=64)` 若被外层函数返回，会违反寄存器生命周期。把 `pl.reg.store(dst, value=value)` 的结果赋给 Tile 变量，区域外即可继续执行 `pl.store` 或其他 Tile 操作。

## 4. 常用编程模式

| 任务 | 写法和约束 |
| ---- | ---------- |
| 固定向量宽度的尾部 | 用 `active_mask` 表示前缀，或用 `index_gen` 加 `compare` 构造每个分块的掩码。掩码写回保留目标中未写入的元素。 |
| 类型转换 | 用 `convert` 做数值转换，按 dtype 对指定舍入和饱和属性。用 `interpret_cast` 保留位模式，总位宽决定新 lane 数。 |
| 分组计算 | 用 `reduce_max` 等得到每组一个 lane，再用 `group_broadcast` 展回向量。组数合法值为 1、2、4、8。 |
| 索引访存 | `gather_lanes` 在寄存器中重排。`Vec` 上的间接读写用 `gather`、`scatter`，活动索引由调用方保证有效，scatter 的活动索引必须互异。 |
| 固定分块或循环 | 小规模静态分块可用 `pl.unroll`。要求硬件循环时使用 `pl.hardware_loop(stop, init_values=...)`。 |

`pl.hardware_loop` 只能写在 RegScope 内。循环固定从 0 开始、步长为 1，最多嵌套四层。静态非空计数不得超过 65,535，动态计数和访存范围由调用方保证。硬件循环可携带 VecReg、MaskReg，通过 `init_values` 和 `pl.yield_` 传递。UReg 连续写出使用第 7.5 节的顺序 `pl.range` 模式。RegScope 不支持运行时分支和 `while`。需要逐 lane 选择时可以使用掩码和 `select`。

[控制流](02-control-flow.md) · [硬件循环后端范围](../../dev/codegen/03-vpto-vf-integration.md#required-hardware-loops)

## 5. 同步与 Tile 交接

| 位置 | 同步来源 |
| ---- | -------- |
| Tile 搬入 `Vec`、寄存器计算与写回 GM | 编译器负责为产生输入或消费结果的 Tile 搬运安排同步。 |
| 单个 RegScope 内的 `Vec` 访问 | 默认 `auto_sync=True`，自动为冲突访问插入屏障。 |
| 手动同步 | `pl.reg_scope(auto_sync=False)` 关闭作用域内的自动 `Vec` 屏障。用 `pl.reg.mem_bar` 为同一作用域内的冲突访问排序。 |

以下片段假定 `tile` 是外部已初始化的连续 FP32 Vec Tile。首次 load 与后续 store 是 WAR，store 与下一次 load 是 RAW，连续两次 store 对同一区域形成 WAW。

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

`mem_bar` 仅提供本 RegScope 内的 `Vec` 访问排序。DMA、GM、跨作用域和跨核的同步由相应的调用方或流水机制承担。手动模式也要处理跨迭代冲突。`VV_ALL` 对应向量读写组合，涉及标量 `Vec` 访问时参见第 7.2 节的其他屏障类型。

[同步细节](../../dev/codegen/03-vpto-vf-integration.md)

## 6. 编译选项速查

| 配置 | 使用方式 |
| ---- | -------- |
| 设备目标 | RegScope 的目标为 A5 AIV。JIT 显式编译用 `RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)`。 |
| 自动 `Vec` 屏障 | `pl.reg_scope(auto_sync=True)` 是默认值。该开关按作用域设置。 |
| 寄存器 spill | `allow_reg_spill=True` 默认允许 A5 RegScope spill。需要把 spill 作为编译错误时，使用 `RunConfig`、`CompileOptions` 或 `ir.compile` 的 `allow_reg_spill=False`。该开关按编译配置生效。 |
| 保存产物 | JIT 的 `RunConfig(save_kernels_dir=...)` 保存编译产物。 |

[编译选项与产物](../execution/00-compile.md)

## 7. 寄存器 API 参考

表中的短签名均使用 `pl.reg.` 前缀。各表列出参数、返回值和类型约束。

### 7.1 通用参数与 dtype

| 参数 | 含义 |
| ---- | ---- |
| `value`、`lhs`、`rhs` | 输入 VecReg。二元向量输入的 dtype、signedness 和 lane 数必须相同。 |
| `mask` | 控制操作生效 lane 的 BOOL MaskReg，lane 数与输入向量一致。只有签名带 `mask=None` 时才可省略。 |
| `seed` | 比较操作必需的控制掩码。seed 为 false 的 lane，其比较结果为 false。 |
| `scalar` | Scalar 或数值字面量。Scalar 的 dtype 必须满足操作要求。 |
| `dtype` | 如 `pl.FP32` 的 dtype 常量，指定生成器输出或转换目标类型。 |
| `lanes` | 静态正整数逻辑元素数。load 和生成器通过关键字传入。 |
| `pmode` | 非激活结果 lane 的处理策略。仅接受 `"zero"`，即非激活向量 lane 清零。 |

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
| `load(tile, offset=0, *, lanes)` | `tile`，`Vec` 空间中的源 Tile。`offset`，起始元素索引，支持 INDEX Scalar 或整数字面量。读取连续 `lanes` 个元素。 | 与 Tile 同 dtype、包含 `lanes` 个元素的 VecReg | `T` + FP4E2M1X2、FP4E1M2X2、FP8E4M3FN、FP8E5M2 |
| `store(tile, offset=0, value=None, mask=None, *, block_stride=None)` | `tile`，目标 Vec Tile。`offset`，起始元素索引。`value`，必需的 VecReg，虽然 Python 默认值为 None。`mask`，可选写掩码。仅写入激活 lane，保留目标其他元素。 | `tile` 的 Tile 别名 | `T`。value 与 Tile dtype 必须一致 |

`block_stride` 是可选的静态正整数，范围为 `[1, 32767]`，单位为 **32 字节块**。
`offset` 的单位仍是元素。省略时保留连续写入行为。令元素字节数为 `E`、
块宽为 `B = 32 / E`，活动 lane `i` 写入元素
`offset + (i // B) * block_stride * B + i % B`。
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
一维 Tile 可直接使用。多维 Tile 需要显式连续行优先 View。除下文 BF16 NZ
RowPlusOne 写入外，拒绝带 padding、boxed 或 compact 的布局。FP4/FP8
加载也接受隐式连续二维 View。View 起始 offset 计入地址计算和底层分配边界检查。

#### 原生编码加载与带 padding 的 NZ 写入

对于 packed FP4，`offset` 和 `lanes` 均以**字节载体**为单位，每个载体包含两个
FP4 值。FP8 加载按元素计数。若 FP4 数据存储于 UINT8 Tile，先通过
`tile.reinterpret_view` 创建同形状的 packed FP4 Tile 别名。

BF16 Vec NZ Tile 选择 `compact=pl.CompactMode.row_plus_one` 时，要求逻辑
形状 `[rows, cols]` 静态、全量有效，且两维均为 16 的倍数。View 的
`start_offset` 必须为零或省略。实际分配
`(rows + 1) * cols * 2` 字节。可直接写入，
`reg.store(nz, row * 16 + panel * (rows + 1) * 16, value, mask, block_stride=rows + 1)`。
offset 是**物理 BF16 元素索引**，不是逻辑 ND 索引。每个 32 字节块落在下一个
NZ 面板的同一行。静态 offset 必须按 32 字节对齐，且不得指向 padding 行。
该布局仍不支持普通 load 或连续 store。A5 AIV 的 `tile.assemble` 可将有效 NZ 数据搬入标准 Mat NZ Tile，跳过源 padding。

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

| 屏障类别 | `kind` |
| -------- | ------ |
| 向量 → 向量 | `VV_ALL`、`VST_VLD`、`VLD_VST`、`VST_VST` |
| 向量 → 标量 | `VS_ALL`、`VST_LD`、`VLD_ST`、`VST_ST` |
| 标量 → 向量 | `SV_ALL`、`ST_VLD`、`LD_VST`、`ST_VST` |
| 标量 → 标量 | `SS_ALL`、`ST_LD`、`LD_ST`、`ST_ST` |

### 7.3 向量、掩码与逐元素运算

#### 向量与掩码生成器

| API 签名 | 参数与行为 | 返回值 | Dtype |
| -------- | ---------- | ------ | ----- |
| `broadcast(scalar, *, lanes, dtype)` | 将标量或单 lane VecReg 广播到所有 lane。输入 dtype 必须等于 `dtype`。 | VecReg | `T` |
| `index_gen(base, *, lanes, dtype, order="ascending")` | `base` 为标量起始值。第 `i` 个 lane 为 `base + i`。`order` 仅支持 `"ascending"`。base dtype 必须等于 `dtype`。 | VecReg | `F + I`。类型推导时即拒绝 BF16，不进入 codegen |
| `full_mask(*, lanes)` | 激活所有逻辑 lane。 | BOOL MaskReg | BOOL |
| `active_mask(active_lanes, *, lanes)` | 使用静态或运行时 INDEX 数量激活前缀 `[0, active_lanes)`。常量检查范围 `[0, lanes]`。运行时数量由调用者保证在该范围内。零产生全 false 掩码，输入数量保持不变。 | BOOL MaskReg | BOOL |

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
这些操作均返回 VecReg，仅接受 `I`，支持可选的同 lane 掩码。
向量移位的 `rhs` 为每个 lane 提供独立整数移位量，其 dtype 和 lane 数必须与 `lhs` 相同。

| API | 激活 lane 的计算 | Dtype |
| --- | ---------------- | ----- |
| `bitwise_and` | 整数按位 AND | `I` |
| `bitwise_or` | 整数按位 OR | `I` |
| `bitwise_xor` | 整数按位 XOR | `I` |
| `bitwise_not` | 整数按位取反 | `I` |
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
| `select(mask, true_value, false_value)` | `mask[i]` 为 true 时取 `true_value[i]`，否则取 `false_value[i]`。true/false 向量 dtype 和 lane 数必须相同。 | VecReg | `F + I` 及 BF16 |
| `gather_lanes(value, indices)` | 第 `i` 个结果为 `value[indices[i]]`。`indices` 必须是与输入等存储位宽、等 lane 的整数向量。运行时索引必须位于源 lane 范围内。 | VecReg | `F + I`，另有下表的 lane 限制 |
| `mask_and(lhs, rhs)` | 同 lane 掩码的布尔 AND | BOOL MaskReg | BOOL |
| `mask_or(lhs, rhs)` | 同 lane 掩码的布尔 OR | BOOL MaskReg | BOOL |
| `mask_xor(lhs, rhs)` | 同 lane 掩码的布尔 XOR | BOOL MaskReg | BOOL |
| `mask_not(value)` | 掩码布尔取反 | BOOL MaskReg | BOOL |

`predicate` 必需。整数和浮点输入均接受 `"eq"`、`"ne"`、`"lt"`、`"le"`、`"gt"` 和 `"ge"`。
整数比较遵循向量 dtype 的有符号性。浮点输入还接受有序谓词 `"oeq"`、`"one"`、`"olt"`、
`"ole"`、`"ogt"` 和 `"oge"`。任一操作数为 NaN 时，有序谓词返回 false。
seed 与比较输入、输出具有相同 lane 数。掩码逻辑没有额外的
predication mask 或 `pmode`。`select` 使用两个值操作数，mask 表示选择条件，
不是非激活 lane 处理策略。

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
FP8 算术和直接寄存器存储仍不支持。packed FP4 解码后，每个载体产生两个 BF16 lane。

#### 归约与分组广播

| API 签名 | 参数与行为 | 返回值 | Dtype |
| -------- | ---------- | ------ | ----- |
| `reduce_sum(value, mask, *, reassoc=False, group_size=None)` | 对激活 lane 求和。`reassoc=True` 允许硬件树形求和重结合，浮点输入必须显式开启。整数输入可使用任意布尔值。 | 单 lane VecReg，或每组一个 lane | `F + I16_32` |
| `reduce_max(value, mask, *, group_size=None)` | 求激活 lane 的最大值 | 单 lane VecReg，或每组一个 lane | `F + I16_32` |
| `reduce_min(value, mask, *, group_size=None)` | 求激活 lane 的最小值 | 单 lane VecReg，或每组一个 lane | `F + I16_32` |
| `group_broadcast(value, *, lanes)` | 将分组归约结果广播回各自分组 | 含 `lanes` 个 lane、同 dtype 的 VecReg | `F + I16_32` |

`value` 为源向量。必需的 `mask` 与**源向量**同 lane，而非单 lane。
非激活输入对 sum 贡献 0，对 max 贡献类型最小值或负无穷，对 min 贡献类型最大值
或正无穷。不做隐式扩宽。结果仍是局部寄存器，可用 `store` 写出结果元素。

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

分组掩码的组数和组大小必须为正静态整数。每组活动数量为 INDEX 标量或整数字面量，
范围为 `[0, group_size]`。使用动态数量时，`group_size` 必须是 2 的幂，掩码必须由 32 位元素操作消费。8 位和 16 位元素操作需要常量数量，包括输入为 UINT8 的 `chist` 和 `dhist`。编译器检查常量数量，调用方保证动态数量在范围内。
这四个 API 均无 `pmode` 参数，自身不访问 `Vec` 内存。

### 7.5 压缩与连续写出

| API 签名 | 操作数、结果与约束 |
| -------- | ------------------ |
| `squeeze(value, mask)` | 对一个完整的 256 字节 UINT16 或 UINT32 VecReg 保序压缩，分别要求 128 或 64 lane。只定义结果的选中前缀。返回同型 VecReg，无 `Vec` 访存。 |
| `squeeze_store_init(dst, offset=0)` | 以元素 offset 开启写出流，返回 UReg。offset 相对目标视图，初始化状态时求值一次。目标字节保持原值。 |
| `squeeze_store_step(curr_ureg, dst, value, mask)` | 消费当前 UReg，将选中 lane 按序追加到原目标，返回后继 UReg。每次提供与 `value` 同 lane 的掩码。 |
| `squeeze_store_flush(final_ureg, dst)` | 消费最后一个 UReg，将余下数据写入原目标，返回目标 Tile 别名。每条流恰好调用一次，零次 step 也要调用。 |

目标是连续静态 Vec Tile，dtype 与 UINT16/UINT32 输入一致。支持一维 Tile 及可无复制展平的连续行优先二维 Tile。目标容量需覆盖 `offset + sum(selected_lanes)`，后续读取限于已初始化区域。流活动时，当前 UReg 只消费一次，目标及其别名由该流独占。同一区域同时只允许一条活动流。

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

这个片段假定 `src` 是初始化的 256 元素 UINT32 Vec Tile，`dst` 是容量至少 43 的连续 UINT32 Vec Tile。结果写到 `dst[7:43]`。每个循环 step 的 value 或 mask 至少有一项随迭代变化，同一作用域内各 step 也要使用可区分的 value/mask 生产者。可用操作集合与连续开启多条流的工具链约束见[连续写出参考](../../dev/language/06-register-operations.md)。
