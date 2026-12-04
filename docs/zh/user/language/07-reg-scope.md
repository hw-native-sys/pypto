# 寄存器作用域用户手册

本手册面向在 A5 上开发 AIV 子算子的 PyPTO 用户。正文使用 FP32 向量加法说明如何搬运 Tile、计算寄存器值和处理尾部。第 7 章列出寄存器 OP 与相关 IR，便于按操作查阅。

## 1. 使用场景与环境

`pl.reg_scope()` 在 InCore 代码中划出一个寄存器计算区域。典型用途包括多步向量表达式、掩码写回、分组归约，以及需要指定寄存器访问方式的 UB 处理。

| 写法 | 适用操作 |
| ---- | -------- |
| 普通 Tile 操作 | 用 Tile 表达搬运、矩阵乘、向量计算和流水边界 |
| `pl.reg_scope()` | 从 Vec Tile 载入向量，在寄存器中执行多步计算，再将选定的 lane 写回 |
| `pl.simt_scope()` | 按线程表达索引和计算，例如线程粒度的更新 |

当前原生 VF 执行路径使用 **A5（Ascend950）、AIV、ONBOARD**。可以在独立 AIV 中使用，也可以放在受支持的 mixed Group 的 AIV 一侧。选择 PyPTO 所要求的 PTOAS（该版本最低 v0.79）、匹配的 CANN/Bisheng 和 PyPTO 锁定的 Simpler runtime。纯编译可以生成并链接设备产物，执行和数值校验需要分配 A5 设备。

[PyPTO 编程模型](../03-programming-model.md) · [VF 执行接入](../../dev/codegen/03-vpto-vf-integration.md) · [编译指南](../execution/00-compile.md)

## 2. 第一个 RegScope 算子

把下列代码保存为 `vector_add_reg.py`。传入 `n=64` 时计算整行，传入较小的 `n` 时只更新前缀。输入和输出均有完整的 64 元素存储。代码先读入输出 Tile 的旧值，因此掩码关闭的 lane 在整 Tile 写回 GM 时保留原值。

<!-- regscope-manual-quickstart -->
```python
import argparse

import pypto.language as pl
import torch
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig


@pl.jit.incore
def add_body(
    lhs: pl.Tensor[[1, 64], pl.FP32],
    rhs: pl.Tensor[[1, 64], pl.FP32],
    out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
    n: pl.Scalar[pl.INDEX],
) -> pl.Tensor[[1, 64], pl.FP32]:
    a = pl.reshape(pl.load(lhs, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec), [64])
    b = pl.reshape(pl.load(rhs, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec), [64])
    c = pl.reshape(pl.load(out, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec), [64])
    with pl.reg_scope():
        x = pl.reg.load(a, lanes=64)
        y = pl.reg.load(b, lanes=64)
        active = pl.reg.active_mask(n, lanes=64)
        summed = pl.reg.add(x, y)
        c = pl.reg.store(c, value=summed, mask=active)
    return pl.store(pl.reshape(c, [1, 64]), [0, 0], out)


@pl.jit
def vector_add(
    lhs: pl.Tensor[[1, 64], pl.FP32],
    rhs: pl.Tensor[[1, 64], pl.FP32],
    out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
    n: pl.Scalar[pl.INDEX],
) -> pl.Tensor[[1, 64], pl.FP32]:
    return add_body(lhs, rhs, out, n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    cfg = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        save_kernels_dir="build/vector_add_reg",
        dump_passes=True,
    )
    compiled = vector_add.compile(config=cfg)
    compiled.load()
    print(compiled.output_dir)
    if args.device is None:
        return
    run_cfg = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=args.device,
    )
    lhs = torch.arange(64, dtype=torch.float32).reshape(1, 64)
    rhs = torch.full_like(lhs, 2)
    for n in (0, 37, 64):
        out = torch.full_like(lhs, -1)
        compiled(lhs, rhs, out, n, config=run_cfg)
        expected = torch.full_like(lhs, -1)
        expected[:, :n] = lhs[:, :n] + rhs[:, :n]
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


if __name__ == "__main__":
    main()
```

纯编译与链接可执行 `python vector_add_reg.py`。在已分配的设备上，通过 `python vector_add_reg.py --device <device_id>` 校验空前缀、部分前缀和整行。使用 task-submit 的环境可通过 `task-submit --device auto --run 'python vector_add_reg.py --device "$TASK_DEVICE"'` 预约设备后运行。

`active_mask` 的运行时计数由调用方保证在 `[0, 64]`。这里两次 `reg.load` 都读取完整向量，输入必须初始化满 64 个元素。写回掩码只限制 `reg.store` 的写入。

## 3. 类型、访存与作用域

- `pl.Reg[lanes, dtype]` 表示 VecReg。掩码用 `pl.Reg[lanes, pl.BOOL, pl.RegKind.MaskReg]`。通常由 OP 推导类型。逻辑 lane 数是静态正整数，实际寄存器布局由后端决定。
- 区域隐式捕获外部 Vec Tile 和读取的外部 Scalar。先在区域外准备 Tile，区域内用 `pl.reg.load` 和 `pl.reg.store` 访问其 UB 存储。
- 寄存器值和区域内定义的 Scalar 的使用范围限于该区域。要把计算结果传给区域外的 Tile 操作，应在区域内写回外部 Tile，并使用 `reg.store`、`reg.scatter` 或流式写回返回的 Tile 别名。别名共享目标存储，写入范围也不会扩展目标的 `valid_shape`。
- 进入 `reg_scope` 时必须处于设备执行上下文。显式 `pl.at(level=pl.Level.CORE_GROUP)` 可在 outlining 前提供该上下文。Mixed 展开后的执行位置必须在 AIV。寄存器作用域不能嵌套，也不能直接用作编排作用域。
- 连续访存通常按元素给 offset。packed FP4 按字节载体计，BF16 NZ RowPlusOne 跨步写入按物理 BF16 元素计。静态访问受 Tile 容量和初始化检查约束，动态位置的范围与初始化由调用方保证。

例如，区域内定义的 `value = pl.reg.load(src, lanes=64)` 若被外层函数返回，会违反寄存器生命周期。把 `pl.reg.store(dst, value=value)` 的结果赋给 Tile 变量，区域外即可继续执行 `pl.store` 或其他 Tile 操作。

## 4. 常用编程模式

| 任务 | 写法和约束 |
| ---- | ---------- |
| 固定向量宽度的尾部 | 用 `active_mask` 表示前缀，或用 `index_gen` 加 `compare` 构造每个分块的掩码。掩码写回保留目标中未写入的元素。 |
| 类型转换 | 用 `convert` 做数值转换，按 dtype 对指定舍入和饱和属性。用 `interpret_cast` 保留位模式，总位宽决定新 lane 数。 |
| 分组计算 | 用 `reduce_max` 等得到每组一个 lane，再用 `group_broadcast` 展回向量。组数合法值为 1、2、4、8。 |
| 索引访存 | `gather_lanes` 在寄存器中重排。UB 上的间接读写用 `gather`、`scatter`，活动索引由调用方保证有效，scatter 的活动索引必须互异。 |
| 固定分块或循环 | 小规模静态分块可用 `pl.unroll`。要求硬件循环时使用 `pl.hardware_loop(stop, init_values=...)`。 |

`pl.hardware_loop` 只能写在 RegScope 内。循环固定从 0 开始、步长为 1，最多嵌套四层。静态非空计数不得超过 65,535，动态计数和访存范围由调用方保证。硬件循环可携带 VecReg、MaskReg，通过 `init_values` 和 `pl.yield_` 传递。UReg 连续写出使用第 7.5 节的顺序 `pl.range` 模式。原生 VF 中的运行时分支和 `while` 当前会被拒绝。需要逐 lane 选择时可以使用掩码和 `select`。

[控制流](02-control-flow.md) · [硬件循环后端范围](../../dev/codegen/03-vpto-vf-integration.md#required-hardware-loops)

## 5. 同步与 Tile 交接

| 位置 | 同步来源 |
| ---- | -------- |
| Tile 搬入 UB → VF → Tile 写回 GM | PyPTO 的调用适配器保留 Tile 和读写 effect，PTOAS 根据搬运与调用间的依赖插入 MTE2 → V 和 V → MTE3 事件。 |
| 单个 VF 内的 UB 访问 | 默认 `auto_sync=True`。PTOAS 根据重叠访存和 SSA 依赖生成所需屏障。 |
| 手动 VF 内同步 | `pl.reg_scope(auto_sync=False)` 关闭该 helper 的自动 UB 内存屏障。作者使用 `pl.reg.mem_bar` 为同一作用域内的冲突访问排序。 |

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

`mem_bar` 仅提供本 VF 内的 UB 访问排序。DMA、GM、跨作用域和跨核的同步由相应的调用方或流水机制承担。手动模式也要处理跨迭代冲突。`VV_ALL` 对应向量读写组合，涉及标量 UB 访问时参见第 7.2 节的其他屏障类型。

[调用方与 VF 的同步](../../dev/codegen/03-vpto-vf-integration.md)

## 6. 编译选项速查

| 配置 | 使用方式 |
| ---- | -------- |
| 设备目标 | JIT 显式编译用 `RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)`。 |
| 自动 UB 屏障 | `pl.reg_scope(auto_sync=True)` 是默认值。该开关按作用域设置。 |
| 寄存器 spill | `allow_reg_spill=True` 默认允许 A5 RegScope VF spill。需要把 spill 作为编译错误时，使用 `RunConfig`、`CompileOptions` 或 `ir.compile` 的 `allow_reg_spill=False`。该开关按编译配置生效。 |
| 保存产物 | JIT 的 `RunConfig(save_kernels_dir=..., dump_passes=True)` 保存产物和 IR 快照。可从 `kernel_config.py` 的 `vpto_sources` 找到对应 helper。手动同步的作用域使用正常 bundle 编译。 |

[编译选项与产物](../execution/00-compile.md)

## 7. OP 与 IR 完整参考

所有操作表中的短签名均使用 `pl.reg.` 前缀。对应 PyPTO IR 注册名使用 `reg.` 加同名后缀。OP 的输入、属性和产出以表中签名与约束为准。除内存读写及显式屏障外，操作产生的值留在寄存器内。下文出现的 `pto.vmi.*` 是 PTOAS 层的操作名。

### 7.1 IR 结构与类型

| IR 表示 | 含义 |
| ------- | ---- |
| `RegScopeStmt` | 寄存器区域，承载 body 和自动同步属性。前端隐式计算区域捕获。 |
| `RegType`、`RegKind` | VecReg 带 dtype 和逻辑 lane 数。MaskReg 使用 BOOL。UReg 由流式写出 OP 生成并作为不透明状态消费。 |
| `Call`、`AssignStmt`、`EvalStmt` | 有结果的 `reg.*` 绑定到 SSA 值。零结果 `reg.mem_bar` 独立作为语句。多返回值操作形成 TupleType，投影后的寄存器仍受区域生命周期约束。 |
| `FunctionType.VF` | `OutlineRegScopes` 提取出的设备辅助函数。外部 Tile 和 Scalar 进入捕获参数，写回的 Tile 别名可成为输出。PyPTO 在编译时将独立 helper 与 caller 链接到同一 InCore kernel。 |
| `ForStmt`、`HardwareLoopPolicy` | 顺序循环通过循环携带值与 `yield` 传递状态。`pl.hardware_loop` 对应 `Require` 策略。 |

下文的 `load` 对应 `reg.load(tile, offset, lanes=...)`。其中 Tile 和 offset 是 IR 操作数，`lanes` 是 OP 属性。`store` 的 Tile、offset、值及可选 mask 为操作数，`block_stride` 为可选属性。DSL 默认值在进入 IR 时按各 OP 契约归一化。

以第 2 章为例，`passes_dump/*_after_OutlineRegScopes.py` 中的 VF 函数接收 `a`、`b`、`n` 和 `InOut` Tile `c`。以下省略 SSA 后缀并简写 Tile 类型。Caller 使用返回的 Tile 作为后续 GM 写回的输入。

```text
VF add_body_vf_0(a: Vec Tile, b: Vec Tile, n: INDEX, c: InOut Vec Tile):
    with reg_scope():
        x: Reg<64, FP32, VecReg> = reg.load(a, 0, lanes=64)
        y: Reg<64, FP32, VecReg> = reg.load(b, 0, lanes=64)
        active: Reg<64, BOOL, MaskReg> = reg.active_mask(n, lanes=64)
        summed: Reg<64, FP32, VecReg> = reg.add(x, y, pmode="zero")
        written: Vec Tile = reg.store(c, 0, summed, active)
    return c

InCore add_body(...):
    c = add_body_vf_0(a, b, n, c)
    return tile.store(reshape(c, [1, 64]), [0, 0], out)
```

#### 通用参数与 dtype

| 参数 | 含义 |
| ---- | ---- |
| `value`、`lhs`、`rhs` | 输入 VecReg。二元向量输入的 dtype、signedness 和 lane 数必须相同。 |
| `mask` | 控制操作生效 lane 的 BOOL MaskReg，lane 数与输入向量一致。只有签名带 `mask=None` 时才可省略。 |
| `seed` | 比较操作必需的控制掩码。seed 为 false 的 lane，其比较结果为 false。 |
| `scalar` | Scalar SSA 值或数值字面量。已有 SSA 必须匹配要求的 scalar dtype，不做隐式转换。 |
| `dtype` | 如 `pl.FP32` 的 dtype 常量，指定生成器输出或转换目标类型。 |
| `lanes` | 静态正整数逻辑元素数。load 和生成器通过关键字传入。 |
| `pmode` | 非激活结果 lane 的处理策略。仅接受 `"zero"`，即非激活向量 lane 清零。 |

签名中的 `*` 表示之后的参数只能按关键字传入。省略可选 mask 时所有 lane 参与。
逐元素算术通常保留输入向量的 dtype 和 lane 数。输出类型或宽度有变化时，见各操作的约束。DSL 数值字面量会归一化为要求的 scalar dtype。整数参数不接受 Python
`bool`。原始 IR 和 Builder 操作数必须已具有要求的 dtype。

下表定义后续 API 表使用的精确 dtype 集合，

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
| `load(tile, offset=0, *, lanes)` | `tile`，Vec UB 内存中的源 Tile。`offset`，起始元素索引，支持 INDEX Scalar 或整数字面量。读取连续 `lanes` 个元素。 | 与 Tile 同 dtype、包含 `lanes` 个元素的 VecReg | `T` + FP4E2M1X2、FP4E1M2X2、FP8E4M3FN、FP8E5M2 |
| `store(tile, offset=0, value=None, mask=None, *, block_stride=None)` | `tile`，目标 Vec Tile。`offset`，起始元素索引。`value`，必需的 VecReg，虽然 Python 默认值为 None。`mask`，可选写掩码。仅写入激活 lane，保留目标其他元素。 | `tile` 的 Tile 别名 | `T`。value 与 Tile dtype 必须一致 |

`block_stride` 是可选的静态正整数，范围为 `[1, 32767]`，单位为 **32 字节块**。
`offset` 的单位仍是元素。省略时保留连续写入行为。令元素字节数为 `E`、
块宽为 `B = 32 / E`，活动 lane `i` 写入元素
`offset + (i // B) * block_stride * B + i % B`。
非活动 lane 和块间空隙保留原值。静态边界检查包含最后一个跨步块，初始化检查
仅认可实际写入的活动块。动态 offset 的运行时安全由调用者保证。内存效果查询返回
包含空隙的保守包围区间，用于依赖和生命周期分析。
PyPTO 将 stride 生成为 `i16` 操作数，并传入与向量 lane 数相同的掩码。
省略掩码时，PyPTO 生成 `PAT_ALL`。PTOAS 将 BF16 跨步写入降为 `vsstb`。例如
`pl.reg.store(dst, 16, values, mask, block_stride=16)` 将 128 个 BF16 lane
写入八个 NZ 面板，元素偏移为 `16, 272, ..., 1808`。首版不支持动态 stride 标量。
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
FP4 值。PTOAS 根据逻辑 dtype、布局和使用方式选择物理加载分布模式。
满足对齐要求的 packed FP4 load 后续转为 BF16 时，可降为物理 `UNPK4` load
和 `P0` conversion。FP8 加载以普通元素计数，
FP8 到 FP32 同样选择原生扩宽指令。若 FP4 数据存储于 UINT8 Tile，先通过
`tile.reinterpret_view` 创建同形状的 packed FP4 Tile 别名。

BF16 Vec NZ Tile 选择 `compact=pl.CompactMode.row_plus_one` 时，要求逻辑
形状 `[rows, cols]` 静态、全量有效，且两维均为 16 的倍数。View 的
`start_offset` 必须为零或省略。实际分配
`(rows + 1) * cols * 2` 字节。可直接写入，
`reg.store(nz, row * 16 + panel * (rows + 1) * 16, value, mask, block_stride=rows + 1)`。
offset 是**物理 BF16 元素索引**，不是逻辑 ND 索引。每个 32 字节块落在下一个
NZ 面板的同一行。静态 offset 必须按 32 字节对齐，且不得指向 padding 行。
该布局仍不支持普通 load 或连续 store。A5 AIV 的 `tile.assemble` 可通过
`pto.tinsert` 将有效 NZ 数据搬入标准 Mat NZ Tile，跳过源 padding。

| 逻辑形状 | UB 字节数 | block_stride |
| -------- | --------: | -----------: |
| [16, 512] | 17,408 | 17 |
| [32, 128] | 8,448 | 33 |

当静态检查不能证明违规时，动态 offset 和 valid extent 会传递给后端。调用者负责
运行时边界和初始化。store 不扩大 `valid_shape`，不分配新存储，也不创建快照。
其结果与目标 Tile 具有相同类型，并引用同一存储。

| API 签名 | 参数与效果 | 返回值 |
| -------- | ---------- | ------ |
| `gather(tile, offsets, mask, base_offset=0, *, pmode="zero")` | 用活动索引读取 UB。索引与 mask 同 lane，32 位 Tile 元素用 UINT32 索引，8/16 位用 UINT16。非活动 lane 清零。 | VecReg。INT8/UINT8 分别零扩展到 INT16/UINT16，其余结果保留 Tile dtype。 |
| `scatter(tile, offsets, value, mask, base_offset=0)` | 用活动索引写入 UB。索引、value 与 mask 同 lane，活动索引互异，value 与 Tile dtype 一致。 | 目标 Tile 别名。未选中的存储保留原值。 |
| `mem_bar(kind)` | 对同一 vecscope 内的 UB 操作排序。属性 `kind` 为大小写敏感的编译期字符串。 | 仅语句。 |

索引和 `base_offset` 均按元素相对 Tile view 起点计算。动态地址由调用方保证在范围内，gather 的活动目标还需已初始化。依赖分析保守记录目标根与 mask，索引访存区间可能未知。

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

scalar 移位量在 PyPTO 中是 INT16，发射为 PTOAS signless `i16`。
已有 INT32 SSA 移位量会被拒绝，不会被静默收窄。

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

`gather_lanes` 对应 PTOAS `vselr`，在寄存器内重排元素，不访问内存。
支持的源向量与索引 lane 数取决于元素存储位宽，

| 元素位宽 | 支持的 lane 数 | 索引 dtype |
| -------- | -------------- | ---------- |
| 8 位 | 64、128、256 | INT8、UINT8 |
| 16 位 | 64、128 | INT16、UINT16 |
| 32 位 | 64 | INT32、UINT32 |

#### 扩展向量运算与多结果

以下 API 发射对应的 `pto.vmi.v*` 操作。除 `mula`、`intlv`、`dintlv` 的 mask 可选外，
其余操作均要求执行掩码。`expdif`、`axpy`、`mula`、`lrelu`、`prelu`、`mull`、
`intlv` 和 `dintlv` 支持关键字参数 `pmode="zero"`。除表中特别说明外，向量输入的
dtype、符号性和 lane 数必须一致。
已有 Scalar SSA 不会被隐式转换。`axpy`/`lrelu` 的 Python 标量字面量按向量 dtype 归一化。

| API（位置参数） | VMI op | 结果和约束 |
| --------------- | ------ | ---------- |
| `expdif(x, max_value, mask)` | `vexpdif` | 融合 `exp(x - max_value)`。FP16/FP32 输入，始终返回 FP32 |
| `axpy(x, acc, alpha, mask)` | `vaxpy` | 融合 `alpha * x + acc`。FP16/FP32，alpha 为标量 |
| `mula(acc, lhs, rhs, mask=None)` | `vmula` | 融合 `acc + lhs * rhs`。FP16/BF16/FP32 或有符号/无符号 16/32 位整数 |
| `lrelu(x, slope, mask)` | `vlrelu` | Leaky ReLU。FP16/FP32，slope 为标量 |
| `prelu(x, alpha, mask)` | `vprelu` | PReLU。FP16/FP32，alpha 为逐 lane 向量 |
| `mull(lhs, rhs, mask)` | `vmull` | 乘积的两个 32 位部分 `(low, high)`。INT32/UINT32，64/128/256 lanes |
| `addc(lhs, rhs, mask)` | `vaddc` | `(result, carry)`。INT32/UINT32 |
| `subc(lhs, rhs, mask)` | `vsubc` | `(result, not_borrow)`。INT32/UINT32 |
| `addcs(lhs, rhs, carry_in, mask)` | `vaddcs` | `lhs + rhs + carry_in` 的 `(result, carry_out)`。INT32/UINT32 |
| `subcs(lhs, rhs, carry_in, mask)` | `vsubcs` | `lhs - rhs - (1 - carry_in)` 的 `(result, not_borrow_out)`。INT32/UINT32 |
| `intlv(lhs, rhs, mask=None)` | `vintlv` | 交织后的 `(low, high)`。lane 数必须为偶数 |
| `dintlv(lhs, rhs, mask=None)` | `vdintlv` | 解交织后的 `(even, odd)`。lane 数必须为偶数 |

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
其余 dtype 转换对均拒绝。原始 IR/Builder 调用必须在要求舍入属性
的转换中显式传入归一化后的 rounding。上表默认值由 DSL 封装提供。

FP8 转换保留逻辑 lane 数并产生紧凑的 FP8 值。使用
`interpret_cast(result, dtype=pl.UINT8)` 可通过整数 Tile 写出原始字节。
FP8 算术和直接寄存器存储仍不支持。packed FP4 到 BF16 先将每个载体转换到
原生 VMI `bf16x2`，再重解释为连续的两个 BF16 lane，无需查表。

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
宽度切分为等长连续分组，每组产生一个 lane 并按组序排列，对应带 group count 的
PTOAS `vcadd`/`vcmax`/`vcmin`。组宽必须整除源 lane 数，且得到的**组数**必须为
1、2、4 或 8，A5 没有其他分组 layout，因此 16 组的请求在 trace 阶段即被拒绝，
而不是留到 layout 分配时失败。64 lane 上的 MX group-32 量化即 `group_size=32`，
得到两组。

`group_broadcast` 正是消费这种结果，把每组的值写回该组的所有 lane，使每组的
scale 能直接除回它来源的激活值。组数取自源 lane 数，不单独传入——单独传入只可能
与操作数矛盾。`lanes` 是广播回的宽度，必须是组数的整数倍。

#### 位重解释、直方图与分组掩码

| API | PTOAS 算子 | 契约 |
| --- | ---------- | ---- |
| `interpret_cast(value, *, dtype)` | `vinterpret_cast` | 保留所有位，不做数值转换。源和目标均支持 `T`。结果 lane 数为 `input_lanes * input_bits / output_bits`，必须整除。 |
| `chist(acc, source, mask)` | `vchist` | `result[b] = acc[b] + count(active source <= b)`，按 65536 取模。 |
| `dhist(acc, source, mask)` | `vdhist` | `result[b] = acc[b] + count(active source == b)`，按 65536 取模。 |
| `create_group_mask(active_elems_per_group, *, num_groups, group_size)` | `create_group_mask` | 返回 `num_groups * group_size` lane 的 BOOL MaskReg。当 `i % group_size < active_elems_per_group` 时，第 `i` lane 有效。 |

直方图的 `source` 为 UINT8 VecReg，掩码 lane 数必须与**源**一致。
累加器与结果独立使用 128 或 256 lane 的 UINT16 VecReg，分别覆盖 bin 0–127 或 0–255。
掩码不控制累加器 bin。空掩码保留原累加器值。两个算子均返回新寄存器值，不修改 `acc`。
累积直方图的 bin 128–255 也包含小于 128 的源值计数。结果可通过 `pl.reg.store`
原地写回已读取的累加器区域。PTOAS 根据访存与 SSA 数据依赖确定顺序。
A5 回归覆盖两个直方图算子的 128/256-bin 原地更新，包括累加器溢出回绕。

分组掩码的组数和组大小必须为正静态整数。每组活动数量为 INDEX 标量或整数字面量，
范围为 `[0, group_size]`。支持动态数量，由调用者保证范围。常量数量会在构造时检查。
这四个 API 均无 `pmode` 参数，自身不访问 UB 内存。

### 7.5 压缩与连续写出

| API 签名 | 操作数、结果与约束 |
| -------- | ------------------ |
| `squeeze(value, mask)` | 对一个完整的 256 字节 UINT16 或 UINT32 VecReg 保序压缩，分别要求 128 或 64 lane。只定义结果的选中前缀。返回同型 VecReg，无 UB 访存。 |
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

这个片段假定 `src` 是初始化的 256 元素 UINT32 Vec Tile，`dst` 是容量至少 43 的连续 UINT32 Vec Tile。结果写到 `dst[7:43]`。当前物理寄存器 lowering 对带流的作用域限制更严。每个循环 step 的 value 或 mask 至少有一项随迭代变化，同一作用域内各 step 也要使用可区分的 value/mask 生产者。可用操作集合与连续开启多条流的工具链约束见[连续写出参考](../../dev/language/06-register-operations.md)。

### 7.6 IR 构造、查询与验证

| API 或检查 | 用途 |
| ---------- | ---- |
| `ib.reg_scope(span=None, *, auto_sync=True)` | 在 Python IRBuilder 中打开寄存器作用域。 |
| `ib.emit_reg(name, op_name, args, kwargs=None, span=None)` | 按 `reg.*` 注册名构造带名称的 SSA 操作。 |
| `ib.emit_reg_mem_bar(kind, span=None)` | 构造显式 UB 屏障。 |
| `ib.emit_reg_store(name, tile, value, offset=0, mask=None, span=None, *, block_stride=None)` | 构造 store 并返回目标 Tile 别名。 |
| `ir.get_reg_op_spec(name)` | 查询 OP 的区域要求与 lowering 信息。 |
| `ir.get_reg_memory_effect(call)` | 获取寄存器访存的分配根、读写种类、范围和 mask。动态位置或间接索引可产生未知范围。 |
| `RegScopeValid` | 检查 placement、类型、区域生命周期、硬件循环与流式写出的合法性。 |
| `MixedKernelExpanded` | 在 Mixed 拆分后检查寄存器计算的最终核心位置。 |

原始 IR 与 Builder 共用 OP 类型和参数校验。构造字面量时为 IR 提供目标类型，例如 offset 使用 INDEX。C++ builder 对应 `BeginRegScope`、`EmitReg`、`EmitRegStore`、`EndRegScope`。手动同步区域的 DSL 打印使用 `pl.reg_scope(auto_sync=False)`，二进制 IR 序列化保留作用域属性。

[寄存器操作与 IR Builder](../../dev/language/06-register-operations.md)

## 8. 进阶案例与排查

### 8.1 每 32 个 lane 求最大绝对值

以下片段读取 64 元素 FP32 Vec Tile，为两组各求一个绝对值最大值，再把每组结果广播到 32 个 lane 后写回。查看 `amax` 的 IR 类型可确认它只有两个 lane。

```python
with pl.reg_scope():
    value = pl.reg.load(src, lanes=64)
    mask = pl.reg.full_mask(lanes=64)
    magnitude = pl.reg.abs(value, mask)
    amax = pl.reg.reduce_max(magnitude, mask, group_size=32)
    expanded = pl.reg.group_broadcast(amax, lanes=64)
    dst = pl.reg.store(dst, value=expanded)
```

### 8.2 AIC matmul 后的 AIV 尾处理

以下 kernel 将 Cube 的矩阵乘结果转成 BF16 并移入局部 Vec UB。寄存器区域把前 64 个元素乘以 2，其余元素保留原来的 BF16 结果。

```python
@pl.jit
def mixed_reg(
    a: pl.Tensor[[32, 32], pl.BF16],
    b: pl.Tensor[[32, 32], pl.BF16],
    out: pl.Out[pl.Tensor[[32, 32], pl.BF16]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        product = pl.matmul(pl.load(a, [0, 0], [32, 32]), pl.load(b, [0, 0], [32, 32]))
        low_precision = pl.cast(product, pl.BF16, mode="rint")
        vec = pl.tile.move(low_precision, target_memory=pl.MemorySpace.Vec)
        flat = pl.reshape(vec, [1024])
        with pl.reg_scope():
            value = pl.reg.load(flat, lanes=64)
            doubled = pl.reg.add(value, value)
            flat = pl.reg.store(flat, value=doubled)
        out = pl.store(pl.reshape(flat, [32, 32]), [0, 0], out)
    return out
```

若直接捕获 FIFO 窗口，使用当前支持的连续窗口，让槽位保持有效直至 VF 和后续 Tile 消费者完成。[Mixed Group 的 VF 执行](../../dev/codegen/03-vpto-vf-integration.md)

### 8.3 按报错阶段定位

| 症状 | 检查点 |
| ---- | ------ |
| `RegScope cannot nest`、寄存器或局部 Scalar 逃逸 | 检查区域嵌套和返回值。通过写回外部 Vec Tile 传出结果。 |
| dtype、lane、布局或初始化诊断 | 对照第 7 章，核对掩码和向量宽度、offset 的单位、Tile 视图连续性与整个读取区间。 |
| `HardwareLoopPolicy.Require` 诊断 | 检查词法 RegScope、循环计数、归纳变量类型、携带值及嵌套层数。 |
| PTOAS 或 Bisheng 失败 | 从 `kernel_config.py` 找到该 InCore 的 `vpto_sources`，逐个查看 helper。开启 spill 检查时，Bisheng 的栈用量错误来自当次编译的具体 helper。 |
| 最终链接或 ELF 校验失败 | 检查缺失 helper 符号和 `.text` 入口偏移。最终链接与 ELF 要求见 [VF 执行接入](../../dev/codegen/03-vpto-vf-integration.md)。 |
| 真机输出错误 | 先校验整个输出，包括未激活 lane 与相邻区域。再检查 UB 范围和同步，最后比较生成的 Tile 与 VF 代码。 |

完整的编译、产物检查和真机回归可参考 [VF 执行示例说明](../../dev/codegen/03-vpto-vf-integration.md)。
