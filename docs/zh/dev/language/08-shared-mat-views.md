# RFC 4023 共享 L1 Tile 视图检视与验收集

[RFC #4023](https://github.com/hw-native-sys/pypto/issues/4023)
只覆盖一个 A5 MIX 任务中的显式 AIC 和双 AIV。跨任务复用另行设计。

## 用左值注解 `pl.Ptr` 选择存储身份

在 DSL 函数体内用 **直接赋值的 `pl.Ptr` 注解** 选择已有的 Ptr 类型。未注解时仍返回 INT32 的 FIFO 句柄。
沿用原有函数名、参数和短别名。无需新增类型、`memory_space` 参数或 BufferIR 别名机制。
`InitMemRef` 为视图记录相对字节范围。下文的编译验证覆盖 PYPTO 和 DSA_RP，实机验收单独列出。

### W13 用户代码迁移

```python
# AIC
weights: pl.Ptr = pl.system.reserve_buffer(name="weights", size=327680)
w = pl.tile.from_buffer(weights, [128, 2560], pl.FP8E4M3FN)
results = pl.system.import_peer_buffer(name="results", peer_func="vector")
pl.system.aic_initialize_pipe(results, dir_mask=1, slot_size=16384, slot_num=2, id=1)

# AIV
peer: pl.Ptr = pl.system.import_peer_buffer(name="weights", peer_func="cube")
dst = pl.tile.from_buffer(peer, [128, 1280], pl.BF16)
ring = pl.system.reserve_buffer(name="results", size=32768)
pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=16384, slot_num=2, id=1)
```

仅权重预留和导入两处需要 `: pl.Ptr`。两端访问相同的 327680 字节。示例展示一个结果 FIFO。
实际迁移保留全部 FIFO 参数、draft 的第二条管道、READY/FREE 事件、解包和计算逻辑。
绑定不读写或初始化数据，不转换类型，不插入同步。

### DSL 契约

| 赋值或用法 | 预期行为 |
| --- | --- |
| `x = pl.system.reserve_buffer(...)` 或 `x: pl.Scalar[pl.INT32] = ...` | 保留 `ScalarType(INT32)`。同样适用于导入、短别名及既有 FIFO 调用。 |
| `x: pl.Ptr = pl.system.reserve_buffer(...)` | 返回 `PtrType`。本期由 A5 AIC 预留 Mat 存储。 |
| `x: pl.Ptr = pl.system.import_peer_buffer(...)` | 返回 `PtrType`。AIV 从同一 Group 的 AIC 导入，空间和容量由 owner 决定。 |
| 已有 Ptr 的 `alias = x` 或 `alias: pl.Ptr = x` | 保留同一根。名称重新赋值时，前一次注解不影响新调用的分派。 |
| `x: pl.Ptr = scalar` 或给类型转换表达式标注 Ptr | 拒绝转换。仅两个受支持的直接调用可以选择 Ptr 返回值。已有 Ptr 的别名无需转换。 |
| 其他不兼容的结果注解 | 在注解所在行报错。非 INT32 的 Scalar 不能作为 FIFO 句柄。 |
| `from_buffer(reserve_buffer(...), ...)` 等嵌套用法 | 内层无注解，返回 Scalar。提示先用具名的 `pl.Ptr` 变量接收。禁止根据后续消费者反推源类型。 |
| 在 DSL 解析之外执行普通 Python | 包装函数仍返回 Scalar。Python 变量注解本身不改变运行时行为。 |

签名为 `pl.tile.from_buffer(buffer: Ptr, shape: Sequence[int], dtype: DataType, *, byte_offset: IntLike = 0) -> Tile`。
存储空间由来源确定，迁移时去掉原型的 `target_memory`。首版只接受静态正二维且包含完整 NZ 分形的视图。
拒绝普通分配等无关 Ptr、Scalar 句柄、字面量以及无法追溯的根。禁止将 Ptr 用于 FIFO 初始化、整数算术或
原 FIFO 的 `.base` 快捷访问。同一 Group 的独立预留区仍能用于 FIFO。

### 多视图与偏移

```python
buf: pl.Ptr = pl.system.reserve_buffer(name="weights", size=8192)
alias = buf
a = pl.tile.from_buffer(buf, [64, 64], pl.FP16)
b = pl.tile.from_buffer(alias, [64, 128], pl.FP8E4M3FN)
c = pl.tile.from_buffer(buf, [64, 32], pl.FP16)
d = pl.tile.from_buffer(buf, [64, 32], pl.FP16, byte_offset=4096)
e = pl.tile.from_buffer(alias, [64, 32], pl.FP16, byte_offset=4096 - 2048)
```

| 视图 | 相对 buf 的字节区间 | 同一函数内的 MemRef |
| --- | --- | --- |
| a、b | [0, 8192) | 同一完整 MemRef，保留独立的 TileType |
| c | [0, 4096) | 同一 base，长度较小 |
| d | [4096, 8192) | 同一 base，起点不同 |
| e | [2048, 6144) | 同一 base，分别与 c、d 重叠 |

同一函数内五个视图的 `SameAllocation` 均成立，`MayAlias(c, d)` 为假。分支合并不能因为 c、d 同源就互换两者。
还应校验描述符兼容性、起点和范围。分支或循环携带值无法确定唯一可支持的窗口时，给出诊断，
禁止悄悄选取一个分支或另行分配无关存储。

在 `byte_offset` 中表达整数加减，保持 Ptr 本身不变。首版接受字面量和可折叠为整数的表达式，包括特化后的常量。
缩窄前检查有符号运算，拒绝溢出、非整数和无法静态证明的动态偏移。检查基址和有效地址的 Mat 对齐、
NZ 分形方向和物理行数兼容性。用带溢出检查的存储计算函数求物理字节数，逐视图先检查
`view_bytes <= capacity`，再检查 `0 <= offset <= capacity - view_bytes`。
冲突取决于实际访问的字节集合。相交且至少有一方写入时必须排序，跨核显式事件仍由作者负责。

## 细化实现设计

### 1. 在赋值语句中选择结果类型

- `python/pypto/language/parser/ast_parser.py` 的 `_ptr_marker` 区分 `pl.Ptr` 和 `pl.MemRefType`。
  `_parse_ptr_assignment` 保留已有分配和分布式句柄回读路径，仅对直接调用尝试 Ptr 分派。
- `python/pypto/language/parser/op_parser.py` 的 `parse_ptr_reservation` 同时识别 `pl.system.*` 和 `pl.*`。
  先按公开签名绑定参数和默认值，再构造一次带内部属性的 Call。嵌套实参按常规解析。
  变量和 Call 类型一致，保留源码位置和操作属性。Ptr 不进入 FIFO 的 `track_buffer_meta` 路径。
- JIT 特化保留注解并重映射 peer。内联辅助函数可接收 Ptr，内联后必须能追溯到预留区。设备 ABI 不变。

### 2. Python 静态类型检查

`python/pypto/language/op/system_ops.py` 的普通 Python 调用仍然返回 Scalar。
建议为 DSL 示例增加仅在类型检查时可见的签名，运行时分支保持现有函数体。
这里的受限 Python 类型变量不会新增 IR 类型。

```python
if TYPE_CHECKING:
    from typing_extensions import TypeVar

    _Result = TypeVar("_Result", Scalar, Ptr, default=Scalar)

    def reserve_buffer(*, name: str, size: int, base: int = AUTO, span: Span | None = None) -> _Result: ...
    def import_peer_buffer(*, name: str, peer_func: str = "", span: Span | None = None) -> _Result: ...
```

独立的 Pyright 1.1.407 探针开启赋值检查后，两处带注解的调用均推断为 Ptr，默认和显式 FIFO 调用均推断为 Scalar。
旧的 Scalar 签名会报告两处赋值错误。`pyproject.toml` 的测试目录配置关闭了这条诊断，
需单独执行严格检查并验证短别名。上下文推断仍可能接受嵌套调用，管道参数也接受较宽泛的 unwrap 协议。
编译器必须独立拒绝这两种误用。类型检查专用导入不进入运行时，无需按返回值写多个 `@overload` 或全局关闭诊断。

### 3. 在 IR 中持久化分派结果

保留两个既有操作名。在 `src/ir/op/sync_ops/cross_core.cpp` 为两个操作注册可选的内部布尔属性
`as_ptr`。解析器仅对 Ptr 结果写入该属性。
缺省时保留原来的类型和 kwargs 集合。公开 DSL 拒绝用户直接传入该关键字。
注册表每次重建 Call 时均可据此恢复类型。

```cpp
// In the type deduction function shared by both reservation ops.
if (GetKwargOr<bool>(kwargs, "as_ptr", false)) return GetPtrType();
return std::make_shared<ScalarType>(DataType::INT32);
```

IR 表达示例

```text
# Functional IR, before InitMemRef
%buf: Ptr = system.reserve_buffer {name="weights", size=8192, base=-1, as_ptr=true}
%d: Tile = tile.bind_reserved_mat(%buf, (64, 32), 4096) {dtype=FP16}
%ring: i32 = system.import_peer_buffer {name="results", peer_func="vector"}
```

- `python/pypto/language/op/_tile_memory.py` 和 `python/pypto/ir/op/_tile_memory.py`
  校验来源，省略偏移时补零。`src/ir/op/tile_ops/cross_core.cpp` 中的新绑定接收 Ptr、形状元组和整数偏移，
  dtype 仍放在 kwargs 中。仅为已有内部 IR 保留双操作数 i32 零偏移形式，不通过新 DSL 暴露。
- `src/ir/transforms/expand_mixed_kernel/resident_mat.cpp` 的编译器生成路径同步改用 Ptr 和三操作数绑定。
  `src/ir/transforms/utils/cross_core_pipe.cpp` 的 FIFO 构造函数保留原默认行为。
  对重建的 IR 也校验结果类型、内部标记和生产消费双方是否一致。
- `src/ir/transforms/python_printer_stmt.cpp` 的简洁模式通常会省略注解。
  对这两种 Ptr 定义必须始终输出 `: pl.Ptr`，包括简洁模式。在 `python_printer_expr.cpp` 处理公开写法时隐藏内部标记，
  在转储中保留绑定的实际操作数。覆盖二进制序列化、克隆和文本回读。丢失注解会使回读结果静默退回 Scalar。

### 4. 解析预留区并生成视图

1. 保留 `system.import_peer_buffer`，使 `src/ir/transforms/expand_mixed_kernel/group_abi.cpp`
   继续重写 peer。在 `src/ir/transforms/utils/reserved_mat.cpp` 根据特化后的 Group、owner 和名称解析唯一预留区。
   即使关闭可选校验也要检查导出声明无条件执行、定义支配使用、直接别名和所有权唯一性。
   Ptr 导入必须对应 Ptr 预留。多个视图按声明去重，FIFO 覆盖性单独检查。
2. `InitMemRef`（`src/ir/transforms/init_memref.cpp`）按声明容量为本地根建立完整 MemRef。
   owner 和导入端使用各自函数内的 Ptr 变量，由 Group 预留区关联。重复导入归一到同一本地根，PTO 中每个 peer 和名称组合只导入一次。
   首次导入必须支配后续导入。分支间共享时，应将首次导入放在分支之前。
   跨函数同源关系由 Group 映射确定，不能比较两个函数内的变量指针。
   复用 `include/pypto/ir/transforms/utils/memref_utils.h` 的 `MakeAliasingMemRef`，
   按根、偏移和长度复用相同窗口，保留各 Tile 的描述符。根据定义操作识别外部存储根，跳过分配语句插入，
   并在写回、分支、循环携带值中延续存储关系。
3. `include/pypto/ir/transforms/utils/reserve_buffer_utils.h` 的 `ResolveReserveBufferBases`
   已能收集 owner 的原操作。复用其冲突检查和容量统计。
   在 `src/ir/transforms/memory_reuse/lifetime_analysis.cpp` 和 `allocate_memory_addr_pass.cpp`
   中将外部 MemRef 排除在私有分配、生命周期复用和通用地址重写之外，覆盖 DSA_RP 和地址校验。
   owner 计入一次，导入端不计入，私有 Mat 避开预留区。暂不支持 PTOAS 内存规划器。
4. `src/backend/ascend/pto_ops_crosscore.cpp` 沿用原生 i32 预留和导入地址。
   将 Ptr 映射到该 SSA 地址，零扩展为 i64，累加一次**相对字节偏移**。
   派生视图使用累计的相对偏移。零偏移省略加法。下例中 d 的预留基址为 8192，有效地址为 12288。

```text
%root = pto.reserve_buffer {name = "weights", size = 8192, location = #pto.address_space<mat>, auto = false, base = 8192} -> i32
%wide = arith.extui %root : i32 to i64
%delta = arith.constant 4096 : i64
%addr = arith.addi %wide, %delta : i64
%d = pto.alloc_tile addr = %addr ...
```

## 编译验收集

### 可执行的解析器测试

使用当前工作树构建的扩展执行。这里只检查运行 Pass 之前的解析结果，导入用例特意省略 Group。
分别断言 Call 和赋值变量的类型，再打印回读。八个 FIFO 和四个 Ptr 用例均通过。

```python
import pypto.language as pl
from pypto import ir

mismatches = []
for ns in ("pl.system", "pl"):
    for kind, call in (
        ("AIC", 'reserve_buffer(name="weights", size=8192)'),
        ("AIV", 'import_peer_buffer(name="weights", peer_func="cube")'),
    ):
        for suffix in ("", ": pl.Scalar[pl.INT32]", ": pl.Ptr"):
            program = pl.parse_program(f"""
@pl.program
class Probe:
    @pl.function(type=pl.FunctionType.{kind})
    def kernel(self):
        buf{suffix} = {ns}.{call}
""")
            stmt = program.get_function("kernel").body
            assert isinstance(stmt, ir.AssignStmt)
            expected = ir.PtrType if suffix == ": pl.Ptr" else ir.ScalarType
            for ty in (stmt.value.type, stmt.var.type):
                if not isinstance(ty, expected):
                    mismatches.append((ns, kind, suffix))
                    break
                if isinstance(ty, ir.ScalarType):
                    assert ty.dtype == pl.INT32
            ir.assert_structural_equal(program, pl.parse_program(str(program)))
assert not mismatches, mismatches
```

### 测试与交付顺序

| ID | 位置与输入 | 通过条件 |
| --- | --- | --- |
| P1 | `tests/ut/language/parser/test_system_ops.py`、`tests/ut/ir/test_cross_core_ops.py`、`tests/ut/codegen/test_pto_codegen_cross_core.py` | 跑上述矩阵和既有 FIFO 基线，保留默认值、短别名、显式 Scalar、初始化参数和原生 i32 结果。 |
| P2 | `tests/ut/ir/transforms/test_reserved_mat_views.py`、带注解声明和独立的严格 Pyright 测试 | 特化、内联、peer 重命名、简洁和完整打印、二进制往返均保留 Ptr。拒绝嵌套来源、错误注解、Scalar 转 Ptr、无关 Ptr、Ptr 传入 FIFO 及导入两端类型不一致。 |
| P3 | `tests/ut/ir/transforms/test_reserved_mat_views.py`，a–e、重复导入、两个 Group、分支和循环合并 | 检查真实 MemRef 身份、相对范围和重叠。相邻预留区独立。拒绝缺失或有条件执行的导出声明。 |
| P4 | 同一测试集，8192 字节容量上的 4096 字节视图 | 接受 0、4096、可折叠的 4096 − 2048。拒绝 −32、1、4128、溢出、动态偏移和布局不兼容。关闭校验时仍检查诊断。 |
| P5 | `tests/ut/codegen/test_resident_mat_codegen.py`，基址 8192、偏移 4096、两次导入、私有 Mat 和结果 FIFO | 两端地址均为 12288。权重仅预留一次，不生成额外的权重 `tile.alloc`，私有 Mat 不重叠。保留跨视图同步。 |
| P6 | 同一测试集及 `tests/ut/codegen/test_w13_shared_l1_contract.py` | 仅迁移权重绑定。用 PTOAS 对比六种可达模式与宽度组合 × 两种规划器 × 两种私有空间大小。保留结果 id/split、槽位间距、传输次数和事件顺序。 |

P5 的两个 AIV 导入最终对应一条 PTO 导入。PYPTO 和 DSA_RP 生成的 AIC 与 AIV 地址均为 12288。
P6 的 24 种组合已通过 PTOAS 编译和生成代码检查。W13 测试用合成 NZ 数据替代了解包与量化，
不能据此推断实机数值或性能。实机验证见 D 组。

## 原型检视记录

| 优先级 | 依据及缺口 | 设计决策 |
| --- | --- | --- |
| P0 | [上游校验器](https://github.com/hw-native-sys/pypto/blob/228fa15b7934fb117bdceadc508724afe4abf318/src/ir/verifier/mixed_kernel_expanded_verifier.cpp#L224-L302)按绑定次数计数。[#3948](https://github.com/hw-native-sys/pypto/pull/3948/files) 已按相同 SSA 地址去重，尚不能证明地址来源。 | 按 Group、owner 和名称解析唯一预留区。沿直接 SSA 别名追踪，逐视图检查容量、布局、对齐及支配关系。关闭可选校验时仍要诊断非法绑定。 |
| P0 | [InitMemRef](https://github.com/hw-native-sys/pypto/blob/228fa15b7934fb117bdceadc508724afe4abf318/src/ir/transforms/init_memref.cpp#L88-L113)以绑定结果作为借用根。同址的不同结果可能有不同根，现有地址测试无法证明读写顺序。 | 独立记录预留区身份、物理范围、描述符。保留视图自身的类型和寻址，分支合并还要检查视图兼容性。跨视图的写后读、读后写、写后写均需保持顺序。 |
| P0 | [A5 事件](https://github.com/hw-native-sys/pypto/blob/228fa15b7934fb117bdceadc508724afe4abf318/docs/en/dev/ir/12-intra-block-sync.md#L35-L63)与 TPipe 共用资源。逻辑 pipe ID 无法确定最终事件区间。 | 作者配对 READY/FREE。校验已知冲突，验收时检查 PTOAS 最终 flag_base、AIV1 别名和启动事件。动态顺序由作者负责，不能用自动串行化掩盖冲突。 |

## 测试集与判据

基准为 [原始 W13](https://github.com/hw-native-sys/pypto-lib/blob/cccaa2237282ad554d481c7cbe62668d7dcfeb5c/models/deepseek_v4_1_flash_lowlat/routed_expert.py#L254-L565)
及其 [AIV 写入和 drain](https://github.com/hw-native-sys/pypto-lib/blob/cccaa2237282ad554d481c7cbe62668d7dcfeb5c/models/deepseek_v4_1_flash_lowlat/routed_expert.py#L669-L1251)。
[配置](https://github.com/hw-native-sys/pypto-lib/blob/cccaa2237282ad554d481c7cbe62668d7dcfeb5c/models/deepseek_v4_1_flash_lowlat/config.py#L188)取 D=5120。
N=64 走结果管道 2、split=0，其余走管道 1、split=2。draft 同时初始化两个管道。

| 模式 | used | 每个专家的面板顺序 | 全部任务的逻辑结果推送次数（管道 1，管道 2） |
| --- | --- | --- | --- |
| 普通和 draft | 4 | 4 × 320，4 × 256 | 96，0 |
| 普通 | 1 | 9 × 256 | 18，0 |
| draft | 1 | 4 × 128，28 × 64 | 8，56 |
| draft | 0 | 无任务 | 0，0 |

### H 组 · 实现前可执行的主机参考测试

`tests/ut/codegen/test_w13_shared_l1_contract.py` 只验证测试向量、物理映射和事件时序判据。
它不导入 PyPTO，不代表以下 C、D 组通过。

```bash
source .claude/skills/testing/load-env.sh
python -m pytest --confcutdir=tests/ut/codegen tests/ut/codegen/test_w13_shared_l1_contract.py -n "$PYPTO_TEST_JOBS" -q
```

| ID | 输入 | 判据 |
| --- | --- | --- |
| H1 | 四种 N，两个 lane、两个 bank、两个 packet，按槽位和轮次生成可复现的字节 | AIV [128,1280] BF16 写，AIC [128,2560] FP8 读。逐字节一致，窄面板空洞不变。每包 40 KiB 间距，BF16 列步长 160，FP8 为 320。按有效宽度紧排会破坏空洞和读取结果。 |
| H2 | D=5120，Gate 先到、Up 先到，双 bank 回绕 | 每 lane 每 bank 10 轮。首次无 FREE 等待，复用等待 9 次，末尾 drain 1 次。每轮两写后发布一次，首次读前等待，四次读后释放一次。每 panel 共 80 写、160 读、40 对 READY 和 40 对 FREE。 |
| H3 | 故意篡改合法序列及 FIFO 事件区间 | 提前发布、提前释放、漏等、错误 lane、漏 drain 和事件冲突均能被测试判据捕获。 |
| H4 | 上表全部模式 | 每个活跃专家覆盖 2304 列。N=320 的 Gate、Up 分别统计主窗口和尾窗口的推送。 |

### C 组 · 编译器测试

`tests/ut/ir/transforms/test_reserved_mat_views.py` 检查声明来源、容量、作用域和控制流。
`tests/ut/codegen/test_resident_mat_codegen.py` 用合成 NZ 源和简化的计算、结果消费复现 W13 权重传输。
对每种模式下可达的宽度各编译一个面板，包含 320 列的两个结果窗口。对生成的 PTO 和 PTOAS C++ 检查地址、读写顺序和事件。
该测试不执行解包、量化、路由或完整模型。

`ExpandMixedKernel` 在 Group 特化后检查句柄。多次绑定按声明去重，跨组同名预留区独立。
完成 PTOAS 编译时，后端将 IR 中的静态事件与 EmitC 中可识别的 TPipe 声明对照，检查两个 lane 的事件冲突。
跳过 PTOAS 时没有最终事件区间。编译器不证明动态事件、每轮配对或并发窗口互斥。

| ID | 输入 | 判据 |
| --- | --- | --- |
| C1 | 上述 a、b、c 及直接 SSA 别名，两个独立 Group 各自使用同名预留区 | 每组一个预留区，三个视图同基址，类型分别保留，组间独立。验证打印再解析、内联、分支及循环。 |
| C2 | 常量地址、handle 加法、未支配使用、错误 peer、跨组、重名 owner、缺失预留、FIFO 混用 | 逐例拒绝并定位到绑定或声明。另测等量但接错的两个 handle，避免只检查数量。 |
| C3 | 8192 字节视图配 8191 字节预留、未对齐 base、动态或零维、非整分形、同容量但不兼容布局、Vec | 逐例拒绝。容量恰好 8192 通过。 |
| C4 | 通过视图 A 写、B 读，再经 B 写、A 读。保留一个只通过别名消费结果的写入 | 优化后写入仍在，检查读写及覆盖顺序。不同描述符不得互换。相邻独立预留区不合并。 |
| C5 | 原始 Group，PYPTO 和 DSA_RP，各增减一块 32 KiB AIC 私有 Mat | 仅一份 327680 字节权重预留，import 指向 owner。最终两端基址一致，scratch 无交叠。绑定不增加搬运、握手、全核 barrier 或 GM 中转。PTOAS 内存规划器给出诊断。 |
| C6 | 普通及 draft，检查 PTOAS 实际结果，另注入冲突区间 | TPipe 最终区间避开本地 4–7、启动 14 及 AIC 的 +16 别名。静态冲突必须被发现。仅生成 PTO 或跳过 PTOAS 不算通过。 |

### D 组 · A5 实机验收

| ID | 输入 | 判据 |
| --- | --- | --- |
| D1 | 固定同一组权重、激活、scale、路由和编译配置，对照 #3948 与候选。仅迁移绑定及对应能力检测。运行普通、draft 的全部可达宽度。 | 逐字节比较 Gate、Up 及最终输出。记录每个分支实际命中和结果 FIFO 收发。 |
| D2 | 每种宽度连续多 panel，分别延迟 AIV0、AIV1，重复 C5 私有空间扰动 | 无超时、旧包或跨 panel 残留。Gate 先到可先提取，第四次提取后可独立复用。Up 先到按原 AIC 的 Gate 优先顺序消费。 |
| D3 | 同机交替执行两版，固定预热、采样次数和频率设置 | 保留 PTO、最终 flag_base、事件计数、GM 流量、barrier、stall、kernel 和端到端延迟分布。对照基线噪声评估回退，性能门限待确认。 |

#### W13 投影回归

在 A5 上运行 `tests/st/runtime/cross_core/test_w13_shared_mat.py`，使用
`enable_buffer_ir=False`。在 SwiGLU 之前，将 Gate 和 Up 的 FP32 位模式分别与
PyTorch 独立计算的矩阵乘结果对比。带符号 E2M1 权重、整型取值的激活与单位 MX
缩放保证各次累加都能精确表示。每个 lane 解包 40 个 packet，双 bank 循环十轮。

| 用例 | 实机覆盖范围 |
| --- | --- |
| 普通 N=256、320，draft N=64、128、256、320 | 320 KiB 共享环、Scalar 结果 FIFO、draft N=64 不拆分，以及 N=320 的两个窗口 |
| 普通 N=320，分别延迟 AIV0 和 AIV1 | 私有 Mat 增加 32 KiB，两端共享视图均使用字节偏移 4096 |
| 普通 N=320，双写视图 | 从同一 import 在字节偏移 4096、167936 处构造两个各占 160 KiB 的 BF16 视图。Cube 用偏移 4096 处的一个 FP8 视图读取两者。 |

两个跨迭代传递的 AIV 描述符各自覆盖互不重叠的范围。若同时将完整视图及与其重叠的子视图
作为两个独立循环值传递，内存复用检查会拒绝。用例在 `tfree_to_aic` 前用向量指令消费 FIFO
中的 Tile，避免 N=320 尾窗口复用槽位时干扰 GM 写回。原算子在相同位置进行 BF16 转换。

Ascend 950DT 上，六种模式与宽度组合以及两个延迟用例共 63,488 个 FP32 值全部逐位一致。
独立的双写视图用例已通过编译和地址检查，仍待上板验证。

另用原始 W13 Group 做编译对照，普通模式分别激活 2、4 个专家，draft 模式分别激活
1、4 个专家。四组中，Ptr 绑定和当前编译器保留的双操作数 Scalar IR 绑定所生成的
AIC、AIV ELF `.text` 段均逐字节一致。仍待独立构建 #3948 对照、量化输出比对及 D3 性能测量。
