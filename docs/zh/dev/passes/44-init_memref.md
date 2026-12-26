# InitMemRef Pass

物化编译器负责的 PTO level3 scratch，为所有变量初始化内存引用 (MemRef)，并创建地址未分配的 alloc 操作。

## 概述

此 Pass 执行五项任务：

1. **规范化标量常量**，以仅常量模式（constant-only mode）使用共享的 [Simplify](06-simplify.md) 辅助函数
2. **规范化语句 (Statement) 结构**（内部调用 NormalizeStmtStructure）
3. **物化编译器负责的临时存储**，处理 A2/A3 level3 ABI 的 `tile.ci`、窄化 `tile.cast`，以及 A2/A3 与 A5 上需要 scratch 的 `tile.sort32`。`tile.sel` / `tile.sels` / `tile.prelu` 的 caller tmp 原样保留。因 TQUANT 会原地清零填充列，所有规划器都为 `tile.tquant_mx_raw` 的带列填充 FP16/BF16 输入创建独立的 Vec 副本。
4. **为 TileType 和 TensorType 变量初始化 MemRef**
5. **为每个非 DDR 的 MemRef 创建 `tile.alloc` 操作**，地址为 `addr=-1`（未分配）

内存空间从 `TileType::memory_space_` 读取（由 InferTileMemorySpace 设置）。无 `memory_space` 的变量默认为 DDR。

**需要**：SSAForm、SplitIncoreOrch、IncoreTileOps、TileOps2D、TileMemoryInferred、SimtOutputsMaterialized。

**产生**：HasMemRefs、NormalizedStmtStructure。

**失效**：SSAForm（引入了新的 MemRef 变量）。

默认流水线在本 pass 之前运行 [MaterializeAsyncSessions](43-materialize_async_sessions.md)，以便为各特化 kernel 独立规划存储。

## API

| C++ | Python | 级别 |
| --- | ------ | ---- |
| `pass::InitMemRef()` | `passes.init_mem_ref()` | 程序级 |

**工厂函数**：

```cpp
Pass InitMemRef();
```

**Python 用法**：

```python
from pypto.pypto_core import passes

init_pass = passes.init_mem_ref()
program_with_memrefs = init_pass(program)
```

## 算法

1. **规范化常量**：以仅常量模式调用共享的 `transform_utils::SimplifyFunction` 辅助函数，在构建地址之前将可证明的标量常量传播到表达式与类型元数据中。共享的绑定与类型遍历适用于所有算子，而非针对 slice 的专用重写。该模式删除死标量赋值，但保留控制流、phi 和循环携带结构；它跳过恒等 `tensor.view` 折叠、非常量代数重写和死 yield 槽位裁剪。
2. **规范化结构**：调用 `NormalizeStmtStructure` 确保 `SeqStmts` 为扁平结构
3. **物化 level3 scratch**：在 PyPTO 或 DSA-RP 规划模式下，为缺失的编译器 scratch 插入普通 Vec `tile.create`。`tile.ci` 与窄化 `tile.cast` 仍仅适用于 A2/A3，必要的 `tile.sort32` scratch 则同时适用于 A2/A3 和 A5。`tile.sel` / `tile.sels` / `tile.prelu` 的 caller tmp 原样保留。窄化 `tile.cast` **仅在**显式携带 `saturation_mode=0` 时才分配 scratch：该缓冲区是为 PTOAS 的非饱和实现准备的，而饱和形式（即默认值，也是 Pass 合成 cast 的形状）走原生转换，从不读取它（参见 [LegalizeTileCast](19-legalize_tile_cast.md)）。PTOAS 规划器保持不变，由其 level-2 `PlanMemory` 管理隐式 scratch。
4. **解析声明式分配**：收集所有单参数 `pl.MemRef(...)` 声明，并从绑定的 tile 推导出每块分配的大小与内存空间（见[声明式分配](#声明式分配)）
5. **初始化 MemRef**：从 `TileType` 读取 `memory_space`（由 InferTileMemorySpace 设置），创建 MemRef 对象（addr=-1）并附加到变量类型
   - **函数签名**中的可写张量形状和返回类型应引用同一个参数。重建参数 `x` 时，Pass 会同步更新返回形状中 `tensor.dim(x, 0)` 对 `x` 的引用，包括元组元素中的引用。
   - **tile.store**：结果与输出 tensor 参数共享 MemRef（由 `output_reuses_input_arg` 注册表属性指定）
   - **View 操作**（如 `tile.reshape`）：输出与输入 tile 共享 MemRef
   - **复用输入操作**（如 `tile.matmul_acc`、`tile.gemv_acc`）：输出与指定输入共享 MemRef（由 `output_reuses_input_arg` 注册表属性指定）
   - **借用的 FIFO 存储（borrowed FIFO storage）**：`tile.tpop_*` 结果、零拷贝 view、普通别名，以及 `reg.store` / `reg.scatter` 等物理写回结果均保持无 MemRef。写回依据 `output_reuses_input_arg` 追踪目标，包括带 mask 的写回；它们不会为接收缓冲区分配副本。`HasMemRefs` 使用同一分类规则。 对于已提取的 VF 调用，每个返回 Tile 或元组分量继承 VF 声明所指定实参的存储。内存分配和验证在检查分支合并时，都会沿实参追溯到原始接收值。显式绑定的结果必须与实参继承的地址一致。FIFO 槽位没有可静态证明的分配地址。
   - **控制流结果**：`ForStmt` / `WhileStmt` 的循环携带值和结果继承初始缓冲区，包括借用值没有 MemRef 的情况；`IfStmt` 结果继承 yield 值的存储。`HasMemRefs` 在检查消费者前追踪借用的循环携带值和分支结果。
     两个分支引用同一借用槽位时，PTO 代码生成通过 `scf.if` 传递 Tile 句柄，不分配 phi 缓冲区。不同借用槽位仍使用分配的 phi 缓冲区和分支内复制，保证槽位释放后结果仍然有效。这类复制仅支持 Vec 内存：如果 Mat FIFO 接收值需要复制到已分配的分支结果缓冲区，PTO 代码生成会拒绝该操作，包括在 `if` 之前定义的接收值。应在各分支内消费 Mat 值，而不是将其 yield 出去。借用的写回结果使用从输入句柄派生的目标 view，并保留 padding 等结果元数据。
   - **用户绑定的 tile**：保留作者指定的 buffer，而不是新建一块分配
6. **收集非 DDR MemRef**：从 TileType 变量中收集不在 DDR 中的唯一 MemRef 对象
7. **创建 alloc 语句**：为每个非 DDR MemRef 创建 `tile.alloc(memspace, -1, size, id)`；base 属于声明式分配时带上 `pinned=True`
8. **前置 alloc**：将 alloc 语句插入到函数体顶层 `SeqStmts` 的开头

### 构建地址前化简常量输入

命名标量即使在循环内赋值，也可能表示一个常量：`base = 32; fixed_row = base * 2`
与直接使用字面量 `64` 表示同一个切片起点。入口化简会先将该值写回 slice 参数，随后布局
选择与字节偏移计算都使用相同的参数。对于每行 16 列的行主序 FP32 pool，
`[fixed_row, 0]` 因此产生 `ConstInt(4096)`，而不再是符号表达式
`fixed_row * 16 * 4`。后续从原始参数重建视图的 Pass 也能看到相同常量，重叠分析便能识别
这段固定的存储区间。

同一套规范化还覆盖其他算子的普通参数，以及类型中嵌入的表达式，包括声明式分配的槽位
下标。因此，常量槽位下标会产生常量槽位字节偏移。绑定限定在定义所在的区域内，运行时
输入、循环携带值和未确定的分支结果仍保持动态。该仅常量规范化由 `InitMemRef` 内部执行，
所以直接调用和自定义流水线均能获得相同行为，无需提前单独调度 `Simplify` Pass。
保留控制流与携带结构，可以避免改变内存 Pass 即将分析的存储关系。

## 声明式分配

`pl.Tile[[...], dtype, <alloc>, pl.Mem.Vec]` 将一个 tile 绑定到由 kernel 作者声明的分配
上，其中 `<alloc>` 是一个按变量引用的 `pl.MemRef("name")`（或同样的单参数内联形式，也就是
打印器输出的形式）。引用同一块分配的 tile 共享它，且 `MemoryReuse` 绝不会把其他 tile 塞进去。这是手工复用控制——作者为何需要它,见 [MemoryReuse](46-memory_reuse.md#声明式分配)。

**声明如何抵达本 pass。** 解析器把单参数 `pl.MemRef` 解析为一个 `MemRef`，其 `base_` Ptr 按
名字 intern（因此命名同一块分配的两处注解共享同一个 base），`byte_offset = 0`、不带大小，并且
**置上 `is_pinned_`**。这个标志位正是声明的识别依据——重新解析 post-allocation dump 时
同样会在 `TileType` 上出现 MemRef，而那些是编译器的分配。把它显式记录下来（而不是从哨兵大小、或
"pass 站在流水线哪个位置"去推断），使该分类成为数据自身的属性，也让打印器可以把声明输出为
单参数形式——无需编造大小与地址即可完成往返。

本 pass 会**消费**掉这个声明：它产出的 MemRef 是一个携带推导大小的普通 MemRef，标志位已清除。
此后由分配点的 `pinned=True` kwarg 标记该分配归作者所有。

槽位信息是例外——`slot_count_` 与 `slot_index_` 会保留在解析后的 MemRef 上。把下标折算进
`byte_offset_` 回答的是槽位**落在哪里**，并不改变"这是某块 N 槽分配的第 k 个槽位"这一事实；
PTO codegen 正是读取它，才能发出一块 ptoas `pto.alloc_multi_tile` 区域并在每个使用点发一条
`pto.multi_tile_get`，而不是 N 块互不相关的分配。两者是派生关系而非彼此独立：`byte_offset_`
由下标算出，`AllocateMemoryAddr` 还可能把它重定位到物理地址上，因此下标是作者的**选择**，
偏移是它解析后的**位置**。两者都会打印，所以 dump 可以按
`pl.MemRef(base, offset, size, slots=N)[k]` 往返。

在 `memory_planner=PTOAS` 下，**单槽位**声明会被拒绝：它的隔离性由 `MemoryReuse` 保证，而该
pass 被 ptoas 整体替换，ptoas 侧也没有对应概念来接管。多槽位声明则被接受——它的槽位会成为一块
ptoas 区域，ptoas 被禁止合并这些物理段，详见
[Python 语法](../language/00-python_syntax.md#在-ptoas-内存规划器下)。

普通别名重新注解时，解析器先建立独立的带类型绑定，再更新可变变量，以保留约束而不修改源变量的类型。
未注解的新别名在内联期间也保持 LHS 存储未绑定，直到 SSA 替换为当前源变量，避免把旧类型误作显式约束。
声明由被赋值的 `Var` 携带；解析器也在 RHS `Call` 上保留显式的 pinned 注解，使重新赋值时能将
它与 Var 之前推导出的绑定区分开。算子类型推导不分配存储，但可能继承输入的 MemRef
（`tile.gather_row` 直接返回目标累加器的类型）。重建类型的 pass 必须保留显式约束，即使类型
推导省略或继承了 MemRef。`ConvertToSSA` 选择每次定义的元数据；`FlattenTileNdTo2D` 在四处
重建中都携带（ND 展平、≤2D `tile.load`、rank>2 `tile.create`/`tile.full`、通用 tile 算子）；
`InferTileMemorySpace` 在把 Var 类型同步到重建后的 Call 时保留它。只克隆而不重建的 pass（包括
`LowerPipelineLoops` 产出的各流水级 body）经由 `MemRef` 的克隆路径保留它。

**本 pass 推导的内容。** 作者既不写大小也不写地址：

| 属性 | 推导来源 |
| ---- | -------- |
| 大小 | 绑定到该 buffer 的最大 tile |
| 内存空间 | 绑定 tile 共有的空间（必须一致） |
| 地址 | 交给 `AllocateMemoryAddr`，与编译器分配完全一致 |

**被拒绝的绑定**（均为 `pypto::ValueError`，且携带出错 tile 的 span）：

- 绑定的 tile 是动态 shape——声明式分配必须在编译期定型。
- 同一 buffer 上的 tile 内存空间不一致。
- 将 view / 原地算子（`tile.reshape`、`tile.gather_row`、`tile.matmul_acc` 等）的输出
  绑定到与其继承位置不同的存储。继承的绑定或显式绑定解析后若指向相同分配与字节偏移，
  包括多槽位分配的同一槽位，则允许使用。不同分配、不同槽位，或无法证明相等的符号
  偏移都会被拒绝；应改为绑定源 tile。view 按派生后的偏移校验，仅分配基址相同并不充分。

例如，只为 gather 累加器添加绑定是合法的；未注解的结果通过类型推导与循环 SSA
继承该声明：

```python
seed: pl.Tile[[8, 32], pl.BF16, pl.MemRef("stage"), pl.Mem.Vec] = pl.tile.full(
    [8, 32], dtype=pl.BF16, value=0.0
)
result = seed
for row in pl.range(8):
    result = pl.gather_row(result, x, [row, 0], [row, 0], [1, 32])
```

`InitMemRef` 创建一块 pinned 的 `stage` 分配，由 seed、循环携带值与 gather 结果共享。
显式结果注解会经过 SSA 与类型重新推导保留至此处校验。未注解的重新赋值跟随新源值的
绑定；同一变量名之前推导出的绑定不会约束新的定义。

第四条规则——绑定到**同一槽位**的 tile 生命周期不得重叠——需要生命周期信息，因此在
[MemoryReuse](46-memory_reuse.md#声明式分配) 中检查。位于*不同*槽位的 tile 本来就应该同时
存活，这正是多槽位声明的用途。

```python
ping, pong = pl.MemRef(), pl.MemRef()

t0: pl.Tile[[64, 64], pl.FP32, ping, pl.Mem.Vec] = pl.load(a, [0, 0], [64, 64])
t1: pl.Tile[[64, 64], pl.FP32, pong, pl.Mem.Vec] = pl.exp(t0)
t2: pl.Tile[[64, 64], pl.FP32, ping, pl.Mem.Vec] = pl.exp(t1)  # 与 t0 共用
```

会得到两块 pinned 分配，`t0` 与 `t2` 落在 `ping` 上：

```python
ping: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384, pinned=True)
pong: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 16384, pinned=True)
```

### A5 核组内的共享分配

AIC 拥有 Mat（L1），AIV 拥有 Vec（UB）。在同一个 Group 中，一侧通过
`pl.MemRef("data")` 访问另一侧的存储空间时，编译器按名称匹配所有者一侧的唯一声明。
两侧各自使用本地空间时，同名不会触发共享。在 IR 层，若访问端显式指定
`ir.MemRefScope.Group`，所有者也须声明 Group 作用域。`declared_space` 必须与
Tile 一致，两侧槽数也须相同。参与绑定的成员函数进入此 Pass 时应仅属于一个 Group。
无法唯一绑定时会在分配前报错。

每槽须容纳两侧所有视图中最大的「字节偏移加物理大小」。非零 `slot_bytes`
指定对齐前的容量。两侧共用同一槽步长，Mat 按 512 字节对齐，Vec 按 32 字节对齐。
两条 `tile.alloc` 携带相同的组内标识 `shared_id`，仅访问端带有 `is_remote=True`。
寄存器初始化检查按分配对象识别对端的 `tile.assemble` 和直接 `tpush_to_aiv` 写入。
核函数仍负责同步和所读窗口的数据完整性。

## 示例

**变换前**（经过 SSA/tile 操作转换后）：

```python
def main(input_a: Tensor[[64, 64], FP32], output: Tensor[[64, 64], FP32]):
    tile_a: Tile[[64, 64], FP32] = tile.load(input_a, [0, 0], [64, 64])
    tile_b: Tile[[64, 64], FP32] = tile.add(tile_a, tile_a)
    result: Tensor[[64, 64], FP32] = tile.store(tile_b, [0, 0], output)
    return result
```

**变换后**：

```python
def main(
    input_a: Tensor[[64, 64], FP32, MemRef(space=DDR, addr=-1, id=0)],
    output: Tensor[[64, 64], FP32, MemRef(space=DDR, addr=-1, id=1)],
):
    # SeqStmts [
    mem_vec_2: MemRefType = tile.alloc(Vec, -1, 16384, 2)
    mem_vec_3: MemRefType = tile.alloc(Vec, -1, 16384, 3)
    tile_a: Tile[[64, 64], FP32, memref=mem_vec_2] = tile.load(input_a, [0, 0], [64, 64])
    tile_b: Tile[[64, 64], FP32, memref=mem_vec_3] = tile.add(tile_a, tile_a)
    result: Tensor[[64, 64], FP32, memref=mem_ddr_1] = tile.store(tile_b, [0, 0], output)
    #   ReturnStmt [result]
    # ]
```

关键观察：

- `addr=-1` 表示地址尚未分配（稍后由 AllocateMemoryAddr 完成）
- DDR MemRef（参数）不会生成 `tile.alloc` 语句
- `tile.store` 结果与输出张量参数共享 MemRef（通过 `output_reuses_input_arg` 注册表属性指定）
- 复用输入操作（`tile.store`、`matmul_acc`、`gemv_acc`）与指定输入共享 MemRef，避免冗余 alloc
- Alloc 语句放置在函数体顶层 `SeqStmts` 的开头

## 切片视图遵循父张量的布局

`tile.slice` / `tensor.slice` 的结果与父张量共享 `base_` Ptr，并附加一个字节偏移
（byte offset）和收窄后的视图尺寸。只要该 pass 能够精确描述父张量的真实存储布局，
这两个数值就在**该布局下**计算，而不是固定按行主序稠密（row-major dense）模型计算：

| 父张量布局 | 逻辑坐标 `(r, c)` 的偏移 | 视图跨度 |
| ---------- | ------------------------ | -------- |
| `none_box` 行主序稠密（Vec / DDR，以及所有 `tensor.slice`） | `(r * cols + c) * elem_bytes` | 按父张量步长，从首元素到末元素的包络 |
| 累加器（L0C）：`blayout=col_major`、`slayout=row_major`、`fractal=1024`，**且仅限保留完整行范围的窗口** | `c * rows * elem_bytes` | 恰好等于其块列占用的 `cols * rows * elem_bytes`，且连续 |

L0C 并非行主序稠密：它是由 16x16 分形块（box）构成的网格，**按块列优先**存放，因此
`[M, N]` 累加器中第 `(r_b, c_b)` 个块起始于 `(c_b * M/16 + r_b) * 1024` 字节。
`tile_view_semantics::GetAccumulatorTileGeometry` 从父张量的有效 `TileView` 识别该布局
组合并返回两个元素步长——一个逻辑行步进对应一个块宽（16 个元素），一个逻辑列步进对应
一整个物理列（`M` 个元素）。

即使 `tile.slice` 通常会下降为 `pto.subview`（它携带**逻辑**窗口下标并自行重新推导地址），
这一区分仍然重要：某些视图操作**不会**下降为 subview——例如叠加在切片之上的
`tile.reshape`——它会继承该字节偏移并将其作为自己的 `pto.alloc_tile addr`。此处的行主序
数值不只是未对齐，而是指向了错误的数据。

### 为什么只支持保留完整行范围的窗口

被继承的偏移会成为一个**独立**地址，而包裹它的 `alloc_tile` 携带的是*切片自身*的 `rows`。
PTO 由该 `rows` 推导块列步长，因此只有当窗口保留父张量的完整行范围时，NZ 形式才描述的是
父张量的分块：此时 `rows` 未变，每个块都落在父张量放置它的位置上。

`GetSliceAccumulatorGeometry`（`include/pypto/ir/transforms/utils/memref_utils.h`）是偏移
与跨度共同经过的唯一判定条件。它仅在以下情况接受某个窗口：

- 父张量是二维、静态形状、整块对齐、元素宽度为 4 字节的 NZ 累加器；
- 窗口保留父张量的完整行范围，且起始行为 0；
- 列起点是 16 的倍数，**或**是一个运行时值——PTO 在运行时下降的正是同一个线性形式，
  两者完全一致，且双方都无法在编译期检查分块对齐。

批量累加器的形状正是围绕这个判定条件设计的。
[`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md#批量累加器按列打包)
把 `tile.batch_matmul_acc` 累加器的 `B` 页打包进一块 `[M, B*N]` 的 Acc tile，第 `b` 页位于
`[0, b*N]` —— 一个列起点块对齐、保留完整行范围的窗口，也就是这里被接受的形状；对于不满足
该条件的 batch 几何（`M % 16 != 0`、`N % 16 != 0`、元素非 4 字节）它会直接报错，而不是发射
一个会被本判定条件静默拒绝的窗口。因此上面的列表不只是"哪些窗口能得到更好的偏移"的描述，
它是那个 pass 编译时所遵循的契约。

一个值得了解的结果：被接受的列窗口在 NZ 布局下是连续的，因此其跨度恰好等于它实际占用的
字节。两个不相交的列窗口因此在生命周期/重叠分析中互不相交；而此前的行主序包络会相互重叠，
导致 MemoryReuse 拒绝在同一循环中携带两个这样的窗口。这也正是同一块打包累加器的 `B` 页能
共存的原因：它们是同一块分配上的 `B` 个互不相交的列窗口。

### 哪些情况保持行主序算术，以及哪些仍是近似

被该判定条件拒绝的所有情况都逐位回退到这些切片一直以来使用的算术。其中两类确实是行主序
稠密的，其余则是已知缺口——在此列出，以免上表被误读为正确性声明：

- **收窄了行范围的 Acc 窗口**（或起始行非 0）。这是已知缺口而非受支持的情形：这类窗口
  **根本不存在**正确的独立基地址，因为它的块列按父张量的 `rows` 跨步，而其自身描述符按
  它自己的 `rows` 跨步。因此该 pass 保留原有的行主序数值，而不是换成另一个同样错误的数值。
  链接在这类窗口之下的切片同理：其祖先本身已不可寻址，任何叶子节点上的局部算术都无法修复。
- **静态列起点落在 16 宽分形块内部的 Acc 窗口。** `CanonicalizeTileSlice` 明确将这类窗口
  列入白名单，视其为合法的 MAD 目标（它完全位于单个块列内部），且在该路径上切片会下降为
  `pto.subview`，此字节偏移是死值——因此这里不能拒绝它。
- **fractal-512 的 Mat / Left / Right 张量。** 它们同样是分块的，**不是**行主序稠密：
  PTO 为其设定 `rowStride = innerCols`、`colStride = rows`，与累加器具有同样形态的分块结构。
  它们的切片偏移存在同样的潜在不匹配，此处刻意不作改动；对其建模属于另一项工作。

## ForStmt 循环携带变量

ForStmt 有四个循环携带相关变量，遵循特定的 MemRef 共享规则：

| 角色 | 描述 | MemRef 来源 |
| ---- | ---- | ----------- |
| initValue | 首次迭代前的初始值 | 来自产生该值的操作 |
| iter_arg | 循环体内变量 | 继承自 initValue |
| yield value | 每次迭代结束时产出的值 | 来自产生该值的操作（独立分配） |
| return_var | 循环结束后接收最终 yield 值 | 继承自 yield value |

**共享组**：

- 组 A：initValue + iter_arg（共享同一 MemRef）
- 组 B：yield value + return_var（共享同一 MemRef）

组 A 和组 B 可能有不同的 MemRef。yield 与 iter_arg 之间的 MemRef 不一致由后续的 MemoryReuse 解决（必要时插入 `tile.move`）。

## 实现

**头文件**：`include/pypto/ir/transforms/passes.h`

```cpp
Pass InitMemRef();
```

**实现文件**：`src/ir/transforms/init_memref.cpp`

- `transform_utils::SimplifyFunction` 在构建地址之前执行共享的常量规范化逻辑，保留控制流与携带结构
- `NormalizeStmtStructure` 在 MemRef 初始化之前被内部调用
- `MaterializePtoLevel3ScratchMutator` 在所有 tile shape/cast 重写之后、MemRef 收集之前，仅插入缺失的编译器可选 scratch（`tile.ci`、窄化 `tile.cast`、必要的 `tile.sort32`）；`tile.sel` / `tile.sels` / `tile.prelu` 的 caller tmp 原样保留
- `InitMemRefMutator` 从 `TileType` 读取 `memory_space` 并创建 MemRef 对象
  - 处理 view 操作、复用输入操作（`tile.store`、`matmul_acc`、`gemv_acc`）、tile 别名（`a = b`）以及 ForStmt/IfStmt yield 值的 MemRef 共享
- `NonDDRMemRefCollector` 收集唯一的非 DDR MemRef
- `CreateAllocStatement` / `InsertAllocsIntoBody` 创建并插入 alloc 操作

**Python 绑定**：`python/bindings/modules/passes.cpp`

```cpp
passes.def("init_mem_ref", &pass::InitMemRef, "Initialize MemRef for variables");
```

**测试**：`tests/ut/ir/transforms/test_init_memref.py`

- 测试内存空间分配（Vec、Mat、Left、Right、Acc、DDR）
- 测试所有 MemRef 的 addr=-1
- 测试为非 DDR MemRef 创建 tile.alloc 语句
- 测试规范化后的 `SeqStmts` 结构
- 测试命名常量切片起点与声明式槽位下标，包括嵌套区域，并确认动态坐标保持动态
- 测试按 planner/target 门控的 `tile.ci`、窄化 `tile.cast` 与 `tile.sort32` scratch 物化
- 测试 tile.store 结果与输出参数共享 MemRef
- 测试累加操作（matmul_acc）与累加器输入共享 MemRef
- 测试 ForStmt 循环携带变量的 MemRef 关系（initValue/iter_arg 共享，yield/return_var 共享）

## SIMT 存储

先运行 `MaterializeSimtOutputs`。launch 结果与相应可写实参共享 MemRef，
借用的 SIMT 辅助函数参数不分配存储。
