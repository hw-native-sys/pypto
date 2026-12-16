# `pl.system`

同步、cache 与跨核原语。它们是产生副作用的语句而非产值算子 —— 多数没有返回值。

流水线屏障统一使用 `pl.system.barrier(pipe=...)`，接受 `pl.PipeType` 的任意成员。
屏障按流水生效而非按算子生效：它排空该流水上已发出的一切，因此一次搬运由哪条
流水承载，就由哪条屏障为它定序 —— `MTE2` 对应 GM → UB/L1 搬入，`MTE3` 对应
UB → GM 搬出以及 A5 的 UB → L1 路由，`MTE1` 对应 L1 → L0A/L0B 的操作数喂入，
`FIX` 对应 L0C 写回。`ALL` 覆盖当前核的所有流水线；跨核到达同步使用
`pl.system.syncall(...)`。
原有 `bar_v()`、`bar_m()`、`bar_all()` 接口已移除。具有源、目标方向的事件
交接仍使用独立的 `set_flag` / `wait_flag` 配对，参见
[流水线定序](../user/language/04-scopes.md#lane)。

## A5 CV

在混合内核中，Cube 核（AIC）和 Vector 核（AIV）通过片上 FIFO 交接 Tile。
下表的接口均使用 `pl.system.` 前缀。由消费者在最后一次使用后释放槽位，生产者才能复用。

| 通路 | 生产者发送 | 消费者接收 | 消费者释放 |
| ---- | ---------- | ---------- | ---------- |
| UB → L1，Vec → Mat | `tpush_to_aic` | `tpop_from_aiv` | `tfree_to_aiv` |
| L0C → UB，Acc → Vec | `tpush_to_aiv` | `tpop_from_aic` | `tfree_to_aic` |

### FixPipe

例如，AIV 希望按列读取矩阵乘结果时，可在 `pl.aic_initialize_pipe` 和
`pl.aiv_initialize_pipe` 两端传入相同的
`acc_push_epilogue={"layout": "nz2dn", "quant": "no_convert", "relu": "no_relu"}`。
此配置将 NZ 累加结果搬为列主序 Vec Tile，接收方按列主序声明布局。行主序使用
`nz2nd`。两端还要约定相同的槽位大小、个数和管道 ID。
若已指定目标 UB 缓冲区，使用带 `dst` 的 `tpush_to_aiv`，由调用方安排写入与读取的先后。
具体参数见下文的显式 AIV lane。

FIFO 使用量化时，在 AIC 的 push 前调用 `pl.set_quant_scalar` 或
`pl.set_quant_vector`，并使用相同的管道 ID。前者设置一个系数，后者接收
[Scaling 控制表](tile.md#a5-fixpipe)。带 `dst` 的定向写入则通过 `pre_quant`
传参。完整的槽位生命周期见[手写 FIFO](../user/tutorials/03-mixed-kernel.md#a5-fifo)。

### 单个 AIV 与 AIC 的事件配对

`set_intra_block(event_id, pipe=..., core_type=...)` 在生产流水完成后发出事件，
`wait_intra_block` 在消费流水等待。事件传递就绪信号，数据地址由两端另行约定。
例如在[单 AIV 交接测试](../../../tests/st/runtime/cross_core/test_intra_block.py)中，
AIC 用 MTE1 发出请求，选中的 AIV 在 MTE2 等待，完成 MTE3 写回后应答。

| 选中的 AIV | 请求 ID（AIC 发 → AIV 等） | 应答 ID（AIV 发 → AIC 等） |
| ---------- | -------------------------- | -------------------------- |
| AIV0 | 4 → 4 | 5 → 5 |
| AIV1 | 20 → 4 | 5 → 21 |

示例在 AIC 侧为 AIV1 的本地编号加 16。若与 FIFO 共用同一执行块，手动事件须避开
FIFO 已占用的编号。核内多条流水复用同一个存储槽位时，参见下节的缓冲区令牌。

## A5 manual buffer tokens

A5 手动缓冲区令牌为同一核内不同流水的操作建立执行顺序。访问可复用槽位前调用
`pl.system.get_buf(buf_id, pipe=...)`，访问后调用 `pl.system.rls_buf(buf_id, pipe=...)`。
DSL 对获取和释放均使用 mode 0。

| 核 | 支持的 `pl.PipeType` |
| -- | -------------------- |
| AIC | `M`、`FIX`、`MTE1`、`MTE2` |
| AIV | `V`、`MTE2`、`MTE3` |

ID 可以是 `[0, 31]` 内的整数常量，或运行时取值在该范围内的动态 `pl.INDEX`
标量。作者负责保证动态值的范围，并给独立复用的槽位分配各自的 ID。每条实际执行的
路径上，获取与释放必须使用相同的流水和 ID，且再次在任意流水上获取同一 ID 前必须先
释放它。例如，AIC 的 M 流水写入 L0C 前后获取和释放一次，随后 FIX 流水读取该槽位
前后用同一 ID 再获取和释放一次。

mode 0 的获取会阻塞当前流水，等待此前同 ID 的释放全部完成。释放会等待本流水上
此前发出的工作完成。在同一流水上连续使用同一 ID 的两对操作时，流水内部存在的
依赖仍可能需要流水屏障。CANN mode 1 采用非阻塞获取，其释放还会等待此前同 ID
的释放。PyPTO API 仅公开 mode 0。mode 1 的硬件验证及框架级 Mutex ID 的分配
不在本接口的支持范围内。
[CANN 获取语义](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/C-API/sync/asc_lock.md) ·
[CANN 释放语义](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/C-API/sync/asc_unlock.md)

AIC 和 AIV 都有 MTE2。可使用显式指定为 AIC 或 AIV 的函数确定所属核。在
`@pl.jit` 或普通 `@pl.function` 的混合 `pl.Level.CORE_GROUP` 作用域中，
将 AIV 的令牌操作放在 `pl.split_aiv` 区域内。混合作用域中位于该区域之外的
MTE2 令牌没有明确的所属核。手动循环使用 `pl.range`，调度器会拒绝
`pl.pipeline` 内的令牌操作。PTOAS 0.79 缺少 `PIPE_S` 对应的缓冲区令牌端点。

使用 PTOAS 0.79、PTO-ISA `01439aa7` 和 CANN 9.3，六个 A5 真机用例各运行
12 帧，结果与参考逐元素完全一致。下表每组均覆盖固定槽位和双槽交替。此前的 M/FIX
用例使用 PTOAS 0.79，此前的 AIV 用例使用配套的 0.74 版本。
[设备测试](../../../tests/st/runtime/ops/test_a5_buffer_tokens.py) ·
[此前 AIC 结果](https://github.com/hw-native-sys/pypto/pull/3661) ·
[此前 AIV 结果](https://github.com/hw-native-sys/pypto/pull/3436)

| A5 设备用例 | 生成的内核中观察到的同步 |
| ----------- | ------------------------ |
| AIC L0C 复用 | M 写入累加器，FIX 读出，使用 mode 0 令牌并启用自动事件。 |
| AIC L1 暂存与 L0C 复用 | MTE2 → MTE1 → M → FIX 之间的交接使用手动令牌，显式事件仅用于循环前后。 |
| AIV UB 复用 | MTE2 → V → MTE3 的交接使用手动令牌，最后一次写回由一对显式 MTE3 → S 事件排空。双槽用例的输入 ID 0/1 和输出 ID 2/3 分别对应两组独立的物理 UB 槽位。 |

## 显式 AIV lane

`tpush_to_aic` 和 `tpop_from_aic` 接受可选关键字 `aiv_subblockid`。
Python 整数 0 或 1 转为 INT64 常量；动态操作数必须为
`pl.Scalar[pl.INT64]`。INDEX 或其他标量类型需要通过
`pl.cast(value, pl.INT64)` 显式转换。lane 保存在 SSA 操作数中，经过
outlining（函数提取）和拆核后仍保留。省略参数时维持后端物理 lane
选择和原有管道发射行为。

在已初始化双向管道的 AIV kernel 中：

```python
lane = pl.cast(pl.tile.get_subblock_idx(), pl.INT64)
outgoing = pl.tile.full([16, 16], dtype=pl.FP32, value=1.0)
pl.system.tpush_to_aic(outgoing, split=1, aiv_subblockid=lane)
received = pl.system.tpop_from_aic(
    shape=[16, 16], dtype=pl.FP32, split=1, aiv_subblockid=lane
)
# Consume received before releasing its C2V slot.
pl.system.tfree_to_aic(received)
```

保持 `outgoing` 的存储有效，直到 AIC 消费方用 `tfree_to_aiv` 释放对应的 V2C slot。
示例中的 C2V 释放只针对 `received`。

FIFO 的显式 lane 要求 AIV 侧 Vec Tile entry 和 split=1/2/3/4。
已有的 split、形状、布局和初始化规则仍适用，包括 V2C push 的
odd split 3/4 限制。

在 A5 上，`pl.system.tpush_to_aiv(acc, split=0, dst=mailbox, aiv_subblockid=1)`
从 AIC 通过 FixPipe 直写 AIV1。此写法接受编译期 Python 整数 0 或 1，
将完整的 FP32 Acc 转成同形状的连续 BF16 Vec tile，写入偏移为
`[0, 0]`，行跨度按 32 字节对齐。若 mailbox 是切片，编译器还必须能证明
其起始地址按 32 字节对齐。调用方负责匹配对端 UB 地址，并显式
同步生产与消费。

A5 上的单 lane FIXPIPE 写回可用 `pre_relu=True` 在转换前执行 ReLU。
`pre_quant` 接受 Python 系数、FP32 标量、INT64/UINT64 原始控制字，或 `pl.Mem.Scaling` 中的 `[1, N]` INT64/UINT64
打包参数 tile。目标 mailbox 的 dtype 决定转换类型。FP32 和 INT32 累加器均可输出
INT8、UINT8、FP16 和 BF16。FP32 还可输出 FP8E4M3FN，整块写回和目标窗口写回也支持
HF8。单独启用 ReLU 时，FP32 可输出 FP32、FP16 或 BF16，整块或目标窗口写回还支持 INT32 到 INT32。原始控制字的低 32 位保存 FP32 系数，输出有符号 INT8 时设置第 46 位。
打包参数按源列索引，每列一个 64 位字，使用 PyPTO 内存规划器。

| 传输 | 参数 | 窗口约束 |
| ---- | ---- | -------- |
| 整块写回 | `dst=mailbox` | 源和目标形状相同。Final 累加器可用 `st_phase=pl.STPhase.Final`。 |
| 源窗口提取 | `dst=mailbox, src_offset=[row, col]` | 从源起点提取与 mailbox 相同形状的窗口。列偏移须为 16 的倍数，打包参数从第 `col` 个字开始读取。 |
| 目标窗口写入 | `dst=mailbox, offset=[row, col]` | 按 mailbox 的行距将 Acc 写入该位置，目标字节偏移须 32 字节对齐。 |

源和 mailbox 均须完全有效。调用方须保证运行时偏移合法。TINSERT 和 TEXTRACT 使用 16 位无符号坐标，动态偏移的上界须能从窗口尺寸或偏移表达式证明不超过 65,535。使用动态源列时，打包参数须覆盖整个 Acc 宽度。生产端在 FIX 完成写回后通知各目标 lane，消费端须等到同步后读取 mailbox。

该矩阵描述编译器契约；设备执行需要分别验证每个架构。

| 路径 | A3 | A5 |
| ---- | -- | -- |
| 显式 lane，Vec push/pop，split 1/2 | PTOAS 支持该操作数 | PTOAS 支持该操作数；保留 V2C 布局适配 |
| 显式 lane，C2V pop，split 3/4 | 遵守已有 GM-backed odd split 规则 | 遵守已有 GM-backed odd split 规则 |
| 显式 lane，V2C push，split 3/4 | 保留 PyPTO 限制 | 后端拒绝 odd V2C |
| FIFO 中的 split=0、GlobalTensor 或 AIC 侧 lane | 拒绝 | 拒绝 |
| BF16 `dst`、split=0、静态 lane 的 `tpush_to_aiv` 直写 | 拒绝 | 通过 FixPipe 写入指定的物理 AIV |

在 FIFO 模式中，由作者保证动态 lane 属于 `{0, 1}`，按匹配的 split 协议提供各个
逻辑 lane，并配对 push/pop/free 次数与 pipe ID。不插入运行时范围检查；
越界常量会被拒绝。逻辑 lane 的选择不会把操作迁移到其他物理核，
也不会改变执行它的 kernel。

FIFO lane 的效果取决于后端传输路径。A5 的 Acc→UB C2V 管道返回当前
AIV 的本地 UB 槽；显式 pop lane 不会把该槽重定位到另一个物理 AIV。
该路径应使用匹配的物理 lane。当前固定版本的 GM-backed C2V 实现将
lane 用于 GM 数据分带偏移；该路径仍需单独进行真机验证。

PTO-ISA CPU 模拟器尚未实现显式 lane 的 FIFO 重载。这些端点在 `__CPU_SIM`
下报告编译期诊断；不会删除 lane 来选择其他重载。NPU 执行与
PyTorch 参考 FIFO 属于独立路径。

`tests/st/runtime/cross_core/test_explicit_aiv_lane.py` 使用精确 golden
检查省略、静态和动态 lane，并通过四槽环形缓冲完成十二次传输。
A5 V2C 用例交换逻辑 lane，区分显式选择与忽略操作数的行为；本地
C2V 用例使用匹配的物理 lane。A3、A5 的运行结果必须分别记录。

## L1 到 UB 的支持边界

显式 lane 不建立 Mat（L1）到 Vec（UB）的传输能力。当前 PTOAS 的
`verifyTMovGenericPairing` 不包含 Mat→Vec，950 的内存图
`src/backend/common/soc.cpp` 也没有该边。在出现合法后端机制的证据前
继续维持限制。

各候选机制需要独立契约：

- 直接 TMOV 需要合法的 Mat→Vec 指令、布局、dtype、有效范围及
  生产者/消费者次序。最小汇编拒绝用例位于
  `tests/ut/codegen/test_pto_codegen_aiv_lane.py`。
- Tile TPipe 需要证明 C2V 生产端接受 Mat、AIV 消费端得到 Vec；
  已有 Acc→Vec 管道不能证明这一点。当前 Mat 生产端的最小用例在
  A3、A5 均报错 `tile type must map to a supported producer pipe`。
- 经 GM 路径需要合法的 L1→GM store、AIV GM→UB load、生命周期、cache
  可见性和同步。A3 store verifier 允许 Mat，A5 仅允许 Vec 或 Acc。
  当原始 GM 输入仍可用时，可以单独编写在 AIV 重新读取的算法，
  但这不等于复制已有的任意 L1 tile。

本次不添加内存图边或隐式 staging。这些编译器限制不能证明硬件没有相关
能力。扩展该路径仍需后端指令和协议证据，并明确外部 L1→UB 需求所指机制。

::: pypto.language.system
    options:
      show_root_heading: false
      filters: ["!^_"]
