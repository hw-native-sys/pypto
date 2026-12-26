# ConvertTensorToTileOps Pass

将 InCore、AIC 和 AIV 函数中的 tensor 操作（张量操作）转换为 tile 操作（块操作），并更新编排函数的调用点。

## 概述

`OutlineIncoreScopes` 将 InCore 作用域提取为独立函数后，这些函数仍使用 `TensorType` 变量和 `tensor.*` 操作。本 pass 将其降级为直接映射到 PTO-ISA 指令的 `TileType` 变量和 `tile.*` 操作。

本 pass 先记录每个逻辑返回值，再解析其存储来源。新计算的 Tensor 结果会新增显式
`Out` 形参和 `tile.store`；完整返回的局部 GM 分配则移到调用者。同一结果的重复别名
共用存储，已有参数的写回保留原绑定。转换后保留原有 InCore/AIC/AIV 函数类型。
没有返回类型注解时，使用原始返回表达式的类型。新增 `Out` 前会拒绝引用函数体局部
尺寸变量的类型；这类尺寸应作为标量形参传入，或由调用者显式提供 `Out` Tensor。

需要 Tensor 层暂存的分配保留局部 Tile 存储，在出口统一 store。这样既能暂存
Tensor 源的 assemble，也能保留局部标量更新，避免引入不支持的 GM 操作或混用
不同的写回通道。只有显式 GM 内存操作所需且完整返回的分配才在降级前提升。
已经处于 Buffer IR 阶段的函数保持不变。

新增输出形参经 Group/Spmd 包装函数逐层转发，由外层编排/不透明调用者通过
`tensor.create` 分配。Group 内部输出不必属于 Group 的逻辑返回 tuple。

**前置条件**：

- 输入 IR 必须为 SSA 形式
- InCore 作用域必须已提取（需先运行 `OutlineIncoreScopes`）
- 语句结构必须已规范化

**使用时机**：在 `OutlineClusterScopes` 之后、`OptimizeOrchTensors` 之前运行。

`tensor.cmp` 通过打包谓词（packed predicate）和 `tile.sel` 生成数值 0/1 结果。
对于左操作数已具有结果形状的二维比较，选择前生成的全 1/全 0 Tile
使用左操作数的逻辑有效形状（valid shape），
保留部分有效或动态的行列范围，不会将谓词的打包字节宽度当作元素数量。

`tensor.col_sum` 默认转换为单输入的顺序归约 Tile 形式。设置
`is_binary=True` 时，转换器创建与输入类型相同的 Vec 临时缓冲区；静态二维输入使用 `[ceil(M/2), N]`，其他形状保守使用输入大小，
并生成 `tile.col_sum(input, scratch)`。Tensor 层的策略属性在这里消费，
codegen 根据额外的 Tile 参数选择 `isBinary=true`。

对于支持的 physical shape 签名，每个调用在分配输出或传播返回类型前，同时绑定显式
scalar 和 tensor 类型中的隐式维度。替换是同时进行的：`[N, M] -> [M, 128]` 的
第一个结果仍为 M，不能把调用者表达式继续按 callee 符号递归替换。
绑定使用新增输出形参之前的原始签名。Tensor 参数也映射到对应实参，确保包装函数从
更复杂的子函数签名获得的私有输出可以正确使用 `tensor.dim(x, 0)` 等表达式。每个输出
完成存储分配后，将该形参绑定到新存储，再实例化后续输出和返回类型。不需要新增存储的调用保留原实参和调用者坐标下的
返回类型。Spmd/Group 每一层转发分别使用当前调用者的符号坐标。更复杂的签名保留原有 lowering
路径及去重身份保护。

## API

| C++ | Python | 级别 |
| --- | ------ | ---- |
| `pass::ConvertTensorToTileOps()` | `passes.convert_tensor_to_tile_ops()` | Program 级 |

**Python 用法**：

```python
from pypto.pypto_core import passes

convert_pass = passes.convert_tensor_to_tile_ops()
program_tiled = convert_pass(program)
```

## 算法

本 pass 在 Program 级别分三阶段执行：

### 阶段一：转换 InCore 函数

对每个 `FunctionType::InCore` 函数：

1. **预扫描消费端内存需求**（`ConsumerSpaceCollector`）：由 `OpConversionRegistry` 中声明的 `input_reqs` 驱动，为每个变量收集其下游消费者所需的 memory space。典型场景是 `tensor.slice` 喂给 `tensor.matmul`——它需要生成 Mat 空间的 `tile.load`（自然 load，转置时再叠加零拷贝 `tile.transpose_view`），而不是先落到 Vec 再搬出去——但该机制是通用的，并非 matmul 专用。

2. **分析写入并共享只读加载**：转换前，根据算子参数效应，跨 GM 别名和控制流追踪写入。使用默认 tile 输入转换的参数，仅在函数中不会被写入时，才可共享入口 `tile.load`。对参数派生的局部值执行写入，也会保守地禁用该参数的加载共享。含有不透明副作用的调用会禁用入口加载共享。加载出的 tile 保存在独立的操作数缓存中，GM 参数保留原有身份和类型。加载空间遵循消费端需求；没有需求时保持未设置，由 `InferTileMemorySpace` 决定。

3. **通过 TensorToTileMutator 转换函数体**：使用 `OpConversionRegistry` 转换已注册的调用。`BridgeInputSpaces` 在消费语句处提供 tile 操作数：默认输入可复用只读入口加载，可变 GM 操作数则在每次使用时加载。内存操作转换器保留 GM 操作数，并自行执行加载和存储。局部计算结果仍映射到 tile。值流分析（value-flow analysis）识别循环和分支中变为 tile 的结果：通过写操作传递的 GM 句柄保持 GM 类型，计算型循环携带值则获得 tile 初值和类型一致的 yield。

4. **插入 tile.store（出口存储）**：对每个从 `TensorType` 转换为 `TileType` 的返回值，添加 `Out` 参数并插入 `tile.store(tile, zeros, out_param)`。如果返回值来自 `tile.assemble` 循环，则将循环重写为直接使用 `tile.store`（转换时 assemble-loop 重写；与 `OptimizeOrchTensors` 模式 3 不同，该模式处理跨函数优化）。

5. **升级被写入参数的方向（direction）**：通过别名溯源分析（`AnalyzeCallAccess`）把每次读/写归属到其来源参数，再把被写入的 `In` 参数升级为 `Out`（只写）或 `InOut`（既读又写）。**某个算子写哪个实参不再由本 pass 判定**，而是读取该算子在注册表上的声明（`set_arg_effect`，参见 [算子](../ir/05-operators.md#参数效应argument-effects)）；因此 `tile.store`、`tile.mscatter`、`tensor.write`、`tensor.assemble`、`tensor.expand_clone`、`pld.tile.*` / `pld.tensor.*` 推送与拉取家族、`pld.system.notify`、`system.syncall` 以及复合集合通信都经由同一张表进入本分析。被声明为 `Write` 的实参不计为读：只写入子区域的 store 从不读取未触及的部分。由 kwarg 决定的效应按调用逐个解析，因此原子 store 或 `AtomicAdd` 形式的 notify 会把目的操作数标记为读+写，而普通形式不会。用户已显式声明为 `Out` / `InOut` 的参数保持不变。

   从未声明效应的算子仍然按"读取全部实参"处理。该默认值如今只覆盖注册表无话可说的算子（其中绝大多数是纯函数式的），而不再是一张手工维护清单的兜底——新增的写类算子曾经可以悄无声息地从这张清单里漏掉。

### GM 身份与读写顺序

为计算加载 GM 张量会创建一个 tile 值，不能用它替换该张量的所有引用。
例如，下面的 kernel 先读取 `x` 进行计算，再修改一个 GM 元素：

```python
@pl.jit.incore
def kernel(
    x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
    out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
):
    r = pl.row_max(x)
    out[0:16, 0:1] = r
    pl.tensor.write(x, [0, 0], pl.const(1.0, pl.FP32))
    return out
```

归约接收 `tile.load(x, ...)` 的结果。最后的写入保留为
`tensor.write(x, ...)`，生成 GM `pto.store`；它不会变成针对归约输入
tile 的 `tile.write`。同样的规则适用于 `pld.DistributedTensor` 参数、标量读取
以及返回的 GM 别名。

如果后续计算在 GM 写入之后再次读取 `x`，它会在该语句处加载更新后的值。
可变 GM 加载不会跨写入、分支或循环迭代共享。返回其他张量或者不返回值，都不会
丢弃 GM 写入。`InOut` 描述参数效应，不表示在函数退出时无条件存储整个张量。

### GM 存储一致性限制

同一个 InCore 函数不能对同一底层 GM 张量同时使用批量存储
（`tensor.assemble`，下沉为 `tile.store`）和 `tensor.write`。批量存储走
MTE3，标量存储走 D-cache；在 A2/A3 上，仅靠 barrier 不能保证两条路径间的
cache-line 一致性。因此本 pass 会拒绝该组合，而不是生成可能静默丢失标量
覆盖值或相邻批量写入字节的代码。

在执行该限制检查前，本 pass 会将简单的常量标量填充循环规范化为
`tensor.full` 加 `tensor.assemble`，随后下沉为 `tile.full` 加 `tile.store`。
该循环必须是从零开始、步长为一的串行循环；循环体只能包含一次或多次
`tensor.write`，不能包含其他操作。每次写入都必须使用一个循环不变量常量覆盖
连续区域，且展平后的区域必须满足 MTE3 的 32-byte 行对齐要求。这样，完整
block 的回退填充会统一走 MTE3 路径，而不会被当作混合存储拒绝。动态值、无法
规范化的局部更新、未对齐区域和跨步标量循环仍走 D-cache 路径。
如果尝试提升填充循环后会在某个 GM 参数（包括其别名）上混用存储路径，pass
会保留函数原有的标量填充循环。因此，常量初始化后跟动态标量覆盖的模式仍走
D-cache 路径。最终的一致性检查仍会拒绝显式混合存储。

对于先用 `tensor.full` 初始化完整张量、之后只对该张量执行标量更新的模式，本
pass 也会进行片上暂存：标量更新会改写到本地 tile，函数退出前再通过一次
`tile.store` 将完整结果写入 GM。这样可以支持动态稀疏映射构造，同时避免混用
MTE3 与 D-cache 存储路径。该改写要求初始化从零 offset 覆盖完整 shape，且使用
私有的 `tensor.full` 结果；局部初始化、别名、额外 DMA 存储或 GM 目标的其他
用途仍会被拒绝。

检查会跟踪赋值别名以及循环 / 分支携带值。该限制有意保持保守：即使源码中的
offset 看似不相交，只要两种存储路径写入同一个 GM 张量也会被拒绝，因为编译器
目前还不能跨符号 view 与控制流证明 cache-line 分离。写入不同 GM 张量的混合
路径仍然合法。

```python
# 拒绝：局部切片赋值生成 MTE3 TSTORE，随后 pl.write 走 D-cache。
output[0:1, 0:16] = pl.full([1, 16], dtype=pl.INT32, value=-1)
for i in pl.range(4):
    pl.write(output, [0, i], pl.cast(i, pl.INT32))

# 支持：先更新本地片上值，最后只执行一次 GM 存储。
staged = pl.full([1, 32], dtype=pl.INT32, value=-1)
for i in pl.range(4):
    pl.write(staged, [0, i], pl.cast(i, pl.INT32))
output[0:1, 0:32] = staged
```

如果不适合使用单次批量存储，也可以对所有元素统一使用 `tensor.write`。

### 缓存策略声明 → `tile.load` 和 `tile.gather_row` 的 `cache` 参数

本 pass 是声明式 GM 缓存策略从元数据变成访问本身的地方。
[`OutlineIncoreScopes`](10-outline_incore_scopes.md) 把这些声明留在 InCore 函数的
`cache_policy` attr 上 —— `std::vector<std::pair<int32_t, int>>`（参数索引，
`CachePolicy` 的 int 值）。阶段一在每个函数上把这些索引一次性还原为参数 `Var` 身份，
随后为每条源实参属于列表中参数的 `tile.load` 加上 `{"cache", <policy>}`：包括它合成的
入口 load、consumer-driven 的 Mat load、输入空间桥接（input-space bridge）load，以及
body 中本就存在的任何 `tile.load`（用户手写的，或更早的 pass 产生的）。该 attr 在重建
变换后的函数时被**擦除** —— 下游不允许看到它，因为只要后续 pass 增长参数列表，其中的
参数索引就会失效。

`gather_row` 根据第二个操作数 `src` 查找 GM 读取策略。首个操作数是片上目标。
`tensor.gather_row` 下降到 `tile.gather_row` 时保留显式的 `cache` 参数。
`load` 和 `gather_row` 上的显式策略都优先于作用域声明，因此 `cache=pl.CachePolicy.DEFAULT` 可以在 bypass 作用域内把某一次
读取单独放回缓存。A5 上单次 load 的显式 `cache` 也优先，因此本 pass 不会对该 load
添加作用域的 `cache` kwarg。从这里开始，该 kwarg 只是像 `target_memory` 一样随 op 穿过剩余的
pass 抵达 codegen。参见 [GM 缓存访问策略](../language/05-cache-policy.md)。

### 阶段二a：通过 Spmd/Group 包装函数转发新增 Out 参数

包装函数按调用图后序处理，嵌套 Spmd/Group 可以看到被调函数更新后的签名，
不依赖函数名顺序。`OutputParameterRewriter` 处理每个 `Call` 和 `Submit`，
为各调用点所需的存储新增私有 `Out` 形参并转发。不同调用使用独立存储。
包装函数内部不会插入 `tensor.create`，内部输出也不会增加逻辑返回 tuple 的长度。

对于 `Call` 和 `Submit`，新增输出位于尾部通信 context 之前，同时调整实参位置
属性，保留 Submit 的 TaskId 返回位置。

### 阶段二b：更新编排函数调用点

对每个调用了转换后 InCore/AIC/AIV 函数或阶段二a 吸收了新增 Out 参数的包装函数的
编排 / 不透明函数：

1. 为每个新增的输出参数插入 `tensor.create`
2. 将创建的张量作为额外参数传入，放在尾部通信 context 之前

InCore、AIC、AIV、Spmd、Group 函数在本阶段被跳过 —— 它们已在阶段一 / 二a 中被改写。

### 阶段三：传播参数方向

该 Pass 先推导被调用函数的方向。零拷贝 reshape 与原张量共用缓冲区。
当初始方向为 In 的参数支撑 reshape 且子调用写入这块缓冲区时，
编译器推导为 InOut，以保留输入内容。显式 Out 声明仍表示仅输出。

推导结束后，pass 按 `In`、`InOut`、`Out` 的顺序排列张量参数，标量和通信上下文的位置保持不变。
对于每个可写张量对应一个返回值的非空签名，新提升为可写的参数也会获得返回槽。
pass 追踪原返回值的存储来源，同步更新 `Call` 和 `Submit`。例如，将 `tmp` 提升为 `Out` 后，
`f(tmp, x, out) -> out` 变成 `f(x, tmp, out) -> (tmp, out)`。原来读取唯一结果的调用方
改为读取槽位 1，Submit 的任务 ID 移至槽位 2。

有些内核和 Group/Spmd 包装函数在转换时才获得可写参数。如果每个逻辑结果都能追溯到
完整的张量形参，pass 也能补齐原本缺失或不完整的写回列表。函数按形参顺序返回每个
可写缓冲区一次，包括通信信号和包装函数的私有存储。例如，原来返回
`(input, fresh, fresh)` 的内核可以只返回新增的 `Out`。调用方直接复用只读实参
作为第一个结果，后两个别名共用同一写回值。`Submit` 的任务 ID 仍在末尾。
无返回值的函数保持原样。对于存储来源不明确的不完整签名，pass 保留原有结果。

宿主按位置绑定没有 IR 调用方的编排入口。若提升方向会改变入口参数顺序或增加公开返回值，
pass 会保留入口声明的方向。即使方向提升不改变参数顺序，入口也会保持原有的返回顺序。
内部任务仍使用推导出的方向。

## 桥接 load 落在哪个空间

被列入某条 conversion 的 `input_reqs` 的操作数，必须以 tile 的形式抵达 converter：
若它仍是 `TensorType`，`BridgeInputSpaces` 会合成对应的 `tile.load`。该 load 必须
指明一个 memory space，而这个空间是**从消费该操作数的算子自身的声明推导出来的**，
不会在这里再写第二遍。

每条 entry 命名的是操作数，而不是空间：

```cpp
// tensor.matmul：lhs / rhs 作为 rank 分派所选中的那个 matmul 的两个 cube 操作数被桥接。
{{0, {BridgeSpaceOf({"tile.matmul", "tile.batch_matmul"}, 0), "a_trans", /*cube_m_axis=*/true}},
 {1, {BridgeSpaceOf({"tile.matmul", "tile.batch_matmul"}, 1), "b_trans"}}}
```

`BridgeSpaceOf` 从 `OpRegistry` 读取该实参的 `set_input_memory` 约束，再经
`StagingSpaceForLoad` 折算成落点。因此对本 pass 和
[`InferTileMemorySpace`](22-infer_tile_memory_space.md) 而言，操作数的 memory space
只有 `OpRegistry` 这一处声明。

**注册方无法自己写一个空间。** `InputSpaceReq::demanded_space` 的类型是
`OperandSpace`——没有公开构造函数，也没有从 `MemorySpace` 的转换，因此
`{MemorySpace::Vec, ...}` 根本编译不过。取得它的唯一途径就是 `BridgeSpaceOf` /
`OperandSpaceOf`。"只推导、不书写"由此成为类型层面的不变量，而不是下一条注册可以
悄悄忽略的约定。

**一条 requirement 要列出所有可能消费该操作数的算子。** 即便只有一个也写成花括号
列表（`BridgeSpaceOf({"tile.sel"}, 2)`）。当 converter 存在分派时这一点才真正生效：
`tensor.matmul` 对 2D 操作数发射 `tile.matmul`，对 ND 操作数发射
`tile.batch_matmul`，只按前者推导就会读到一个 ND 调用永远不会变成的算子。所列算子
必须声明相同的约束。这种一致性是结构性的而非巧合——
[`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md) 会把 batch 版展开成 2D 版，同一个
操作数无论走哪条路都落在同一块 buffer——一旦出现分歧就直接抛错，而不是静默地按错误
的名字去桥接。

**约束与 load 落点是两个不同的空间，这正是关键。** `tile.matmul` 把操作数约束在
`Left` / `Right`（即 L0A / L0B），但 MTE2 填不了任何 L0 buffer，所以 load 永远无法
直接满足该约束：

| 操作数约束 | load 落点 | 最后一跳 |
| ---------- | --------- | -------- |
| `Vec` | `Vec` | 无 |
| `Mat` | `Mat` | 无 |
| `Left` / `Right` / `Bias` / `LeftScale` / `RightScale` | `Mat` | 由 `InferTileMemorySpace` 阶段 2 插入 `tile.move` |
| `Acc` | — | 不可 load；累加器必须在 L0C 中被*创建* |

这张表由 `StagingSpaceForLoad`（`src/ir/memref.cpp`）持有；`InferTileMemorySpace`
在重定向自己放置的生产者时调用的是同一个函数——所以桥接产生的 load 与推断产生的
load 会把同一个操作数放进同一块 buffer。

**出错时会立即报错。** 若命名了未注册的算子，或该算子在该实参上没有声明
`set_input_memory`，会在构建 conversion registry 时直接抛错，而不是给桥接留下一个
看似合理的默认值。新增算子不会再悄悄掉进两个注册表之间的缝隙。

**并非所有操作数都走这条路。** 还有另外两种放置 tile 的机制，它们都不是"漏声明"：

- **自装载算子**（`tensor.slice`、`tensor.gather`、`tensor.paged_gather`、
  `tensor.gather_row`、`tensor.assemble` 等）在 converter 内部自己合成 load，因为
  load 的 shape 或 offset 本身就是 lowering 的一部分。
- **继承输入的算子**（`tile.assemble`、`tile.gather_row`）声明了
  `set_output_memory_inherit_input()` 或 `set_output_reuses_input(idx)`。它们的空间
  跟随传入的 tile——L1 paged-gather 累加器是 `Mat`，UB 版本是 `Vec`——因此用
  `set_input_memory` 把它钉死反而会逼出一次错误的 `tile.move`，而不是描述硬件。

## MatmulSlice 模式

这是上文通用 `input_reqs` 流程最典型的一个实例，而非独立的机制。当 `tensor.slice` 的结果被 `tensor.matmul` 或 `tensor.matmul_acc` 使用时，slice 必须生成 Mat 空间的 tile 而非 Vec 空间。`ConsumerSpaceCollector` 像处理任何其他消费者一样，从 matmul 的 `input_reqs` 读出这一需求，生产者据此生成自然的 Mat `tile.load`；转置操作数（LHS 用 `a_trans`，RHS 用 `b_trans`）在 matmul 处叠加零拷贝 `tile.transpose_view`。这里没有任何一处按"该 op 是不是 matmul"来匹配 —— 任何声明了非 Vec 需求的 op，其操作数都以同样的方式回传到生产者。

该需求会**穿过**声明了 `set_output_memory_inherit_input()` 的零拷贝元数据 op 继续向上传播 —— `tensor.slice`、`tensor.view`、`tensor.reshape`、`tensor.reinterpret_view`、`tensor.set_validshape`。因此 `pl.matmul(pl.set_validshape(a[:, :K], rows, K), b)` 这样的操作数仍然直接加载到 Mat。若某个别名输入存储的 op 漏掉该声明，传播链就会断开：操作数被物化到 Vec，再通过 `tile.move` 桥接到 Mat，而这是一个 vector→cube 边界，会把本应是纯 CUBE 的 InCore scope 判定为 `MIXED`，导致 [`ExpandMixedKernel`](26-expand_mixed_kernel.md) 将其拆分为 AIC/AIV 两个函数。

### 转置操作数不能取自 Mat 子窗口

`tile.transpose_view` 是对**整块 buffer** 的零拷贝重新标注：结果的 `pto.alloc_tile`
在源地址上携带转置后的 layout，同一地址上的这两条声明就是全部机制。

Mat 驻留 parent 的 `tile.slice` 并不是整块 buffer。它以 `pto.subview` 到达 codegen，
携带运行期 offset 与 **parent 的**行间距，而两者都无法进入 `alloc_tile`：动态 offset
无法折叠进常量 `addr`（见 [`AllocateMemoryAddr`](47-allocate_memory_addr.md)），行间距
也不在类型里。ptoas 同样没有针对该窗口的转置读取 —— 它拒绝以 view 作为 mat 源的
`pto.tmov`（"expects mat-source tmov to use matching src/dst shapes"），也在任意目标
尺寸下拒绝对其做 `pto.treshape`（"expects src and dst to have the same total byte
size"）。Mat 窗口只能被 `pto.textract` 读取，而它没有转置形式。

因此 codegen 会**拒绝**该组合，而不是发射一个静默读到 parent 起始字节的别名：

```python
parent = pl.slice(query, [512, 128], [0, 0])      # 只加载一次到 Mat
for q in pl.range(8):
    window = pl.slice(parent, [64, 128], [q * 64, 0])
    dot = pl.matmul(key, window, b_trans=True)    # codegen 处抛 ValueError
```

改为切分 GM tensor 并单独加载每个窗口 —— 那里的转置仍是零拷贝 —— 或在 GM 中预先转置
数据并去掉该 flag。

覆盖 parent **全部 extent 且 offset 为常量 `[0, 0]`** 的窗口属于例外：它以源自身的行间距
命名了完全相同的字节，因此 codegen 会将其折回 parent 后继续。
[`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md) 对 leading-dim 为 1 的 batch 会逐页
发射这样的 slice，所以这是正常输入而非退化情况。

## Cube 操作数的 M 轴分形对齐（M-Axis Boxing）

一个 cube 操作数有两个彼此独立的尺寸概念，而只有其中一个受到约束。

- **逻辑（logical）尺寸**基本不受限。`pto.tmatmul` 从操作数的 *valid* 区域推导
  `M`、`K`、`N`，取值范围 `[1, 4095]`，没有整除要求；`pto.mad` 的 `disable_gemv`
  子句存在的唯一目的，就是在 `%m == 1` 时选择 L0A 的组织方式。
- **物理（physical）尺寸**必须是整数个 NZ 分形块。块高在所有代次和所有 dtype 下都是
  16 行；块宽是 `32 字节 / sizeof(dtype)`（FP16 为 16，INT8 为 32）。ptoas 直接强制
  这一点 —— `'pto.alloc_tile' op expects result boxed tile rows to be a multiple of
  innerRows (16)` —— pto-isa 的 `TExtract` 也对其读取的 Mat 源 tile 用静态断言
  重复了同一条约束。

因此凡是 matmul M 轴穿过的 cube tile，该轴的物理尺寸都向上对齐到分形块，
并把张量的真实尺寸声明为 `valid_shape`：

```python
# 转换前（M = 100）
y = tensor.matmul(a, b)          # a: Tensor[[100, 256]]

# 转换后
a_mat = pl.tile.load(a, [0, 0], [112, 256], [100, 256], target_memory=pl.Mem.Mat)
y_tile = pl.tile.matmul(a_mat, b_mat)   # Tile[[112, 512]]，valid [100, 512]
```

这份 padding 在代价模型的两个维度上都是免费的：`tile.load` 只搬运 valid 区域，DMA 不变；
MAD 的代价是 `ceil(M/16)` 个 pass，把 M 向上取整到 16 的倍数不会改变它。硬件通过
compact 模式寻址整块内部更窄的 valid 区域，`tile.store` 也只写回 valid 行，因此可观测
结果完全一致。

在这里把 M 变成 16 的倍数，同时也是
[`AutoTileMatmulL0`](20-auto_tile_matmul_l0.md) 在边界处保持合法的原因：该 pass 选择
16 对齐的 tile 并剥离余数，而 16 的倍数只能被切分成同样 16 对齐的块（尾块也不例外），
所以它不需要任何边界特判。

### M 落在哪条轴上

M 并不总是落在行轴。`a_trans` 操作数按*自然*方式加载、再由零拷贝的
`tile.transpose_view` 重解释，因此其加载 tile 的行轴是 `K`、**列**轴才是 `M` ——
分形规则会跟随 M 到它实际所在的那条轴（`InputSpaceReq::cube_m_axis` 由该操作数自身的
转置标志解析出轴号）：

```python
# a: Tensor[[128, 100]]，a_trans=True —— M 是本次加载的列尺寸
a_mat = pl.tile.load(a, [0, 0], [128, 112], [128, 100], target_memory=pl.Mem.Mat)
a_t   = pl.tile.transpose_view(a_mat)   # Tile[[112, 128]]，valid [100, 128]
```

这也意味着：虽然对齐后的尺寸必须一致，各 tile 自身的*粒度*却不同 —— Acc 块在所有
dtype 下都是 16 行，而转置操作数的列块是 `32 / sizeof(dtype)`。因此转置的 INT8
操作数需要 32，与之配对的累加器也必须采用同一个 32；各取各的粒度会得到 128 行的乘积
与 112 行的累加器，而 `tile.matmul_acc` 会拒绝这一组合。
`InputSpaceReq::m_align_from_arg` 指定左操作数为唯一决定者，最终对齐值取它的块尺寸与
累加器 16 行的最小公倍数（所涉粒度均为 2 的幂，故最小公倍数即最大值）。

这条规则挂在「需求」上，而不是挂在某一条代码路径上。有四处可以满足 matmul 操作数的需求，
四处都会按 M 所在的轴对齐：操作数在调用点仍是张量时由 `BridgeInputSpaces` 处理；`tensor.slice`
（以及任何 `set_output_memory_inherit_input()` 传播链）在生产者处满足需求时由
`HandleConsumerDrivenLoad` 处理；生产者是函数参数时由 Phase-1 入口循环处理 ——
`pl.matmul(pl.set_validshape(a, ...), b)` 走的正是这一条；累加器不是被加载而是被分配的，
由 `HandleBoxedAccCreate` 处理。因此 `ConsumerSpaceReq`
在携带内存空间的同时也携带对齐标记。当多个消费者共享同一个生产者时，只有它们全部提出
该需求时才会对齐，从而保证按声明物理尺寸读取该 tile 的消费者不会拿到被 padding 过的 tile。

### `tensor.matmul_acc` 的累加器与其操作数一同对齐

`tensor.matmul_acc` 与 `tensor.matmul` 的 M 约束完全相同，因为 M 轴穿过的两个 cube tile
必须**同时**对齐：`tile.matmul_acc` 要求累加器与乘积的物理 M 一致，只对左操作数做对齐
只会把 ptoas 的拒绝换成一个操作数不匹配的报错。

累加器从不被加载 —— 除矩阵单元外没有任何部件写 L0C —— 因此满足该需求的位置是它的分配点。
`HandleBoxedAccCreate` 改写为它做种子的 `tensor.create`；由于 `tile.create` 不接受 valid
尺寸，收窄由一条独立的 `tile.set_validshape` 承担：

```python
# 转换前（M = 100）
acc = pl.create_tensor([100, 64], pl.FP32)
c = pl.matmul_acc(acc, a, b)

# 转换后
acc_storage = pl.tile.create([112, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
acc_tile = pl.tile.set_validshape(acc_storage, 100, 64)   # Tile[[112, 64]]，valid [100, 64]
a_mat = pl.tile.load(a, [0, 0], [112, 128], [100, 128], target_memory=pl.Mem.Mat)
c_tile = pl.tile.matmul_acc(acc_tile, a_mat, b_mat)
```

这条路径需要额外确定两件操作数路径上没有的事：

- **内存空间在此显式声明，而不是留给 [`InferTileMemorySpace`](22-infer_tile_memory_space.md)。**
  普通的 `tensor.create` 转换刻意不写 `target_memory`，因为它没有消费者上下文可供推导；
  而这里有，且正是提出对齐需求的那一个。显式声明还关乎正确性：Acc tile 的隐式 view 是
  分块 NZ，若种子的空间未定，它会带着原始 row-major view，与跨 split-K 循环与之做循环
  携带的 `tile.matmul_acc` 结果不一致。
- **需求需要跨越循环携带。** split-K 累加器在循环外分配，以 `IterArg` 的身份到达
  `tile.matmul_acc`，因此 `ConsumerSpaceCollector` 用 `AsVarLike` 匹配操作数
  （`IterArg` 有自己的 `ObjectKind`），并为每个 `IterArg` 记录一条指向其种子值的传播边。

对齐后的累加器会声明为 **compact**。`mad` 以 `ceil(validRow/16)*16` 的 pitch 写出乘积
（100 行的乘积即 112），而非 compact 的读取方是按物理行数推导 stride 的 —— 而分形对齐
已把它取整为 112，或在 32 行对齐时取整为 128。compact 让所有读取方重新计算 `mad` 实际
使用的 pitch；不声明它则会被 `AccCompactValid` 直接拒绝（issue #2470）。

### `N` 的粒度

`M` 的对齐调和的是它流经的各个 tile（`Mat` 操作数与其累加器，见
`ResolveCubeMAlignment`）。`N` 要调和的则是**内存空间**，这是 `M` 不需要的：

- 右操作数被加载进 `Mat`，随后由
  [`InferTileMemorySpace`](22-infer_tile_memory_space.md) 提升到 `Right`，而
  `Right` 用相反的 `slayout` 装载同一个 512 字节分形，于是行列粒度对调：

    | 空间 | `slayout` | fp32 块 | fp16 块 |
    | ---- | --------- | ------- | ------- |
    | `Mat` | `row_major` | 16 x 8 | 16 x 16 |
    | `Right` | `col_major` | 8 x 16 | 16 x 16 |

- 乘积落在 `Acc` 中，其 `N` 方向的块在所有 dtype 下都是 16。

两个数字都是真实的，ptoas 针对各自承载它的 tile 分别提出要求。因此只按 `Mat` 的 8
对齐，会得到一个「加载处合法、下一个 op 就被拒」的物理尺寸。`ResolveCubeNAlignment`
因而取三者的最小公倍数；所有粒度都是 2 的幂，故最小公倍数即最大值。

作用范围，以及刻意排除的情况：

| 情况 | 是否对齐 | 原因 |
| ---- | -------- | ---- |
| 2-D `tensor.matmul` 左操作数 | 是，按行 | 其行轴即 M，块高在所有 dtype 下都是 16 |
| 2-D `tensor.matmul_acc` 的左操作数与累加器 | 是，按行 | 同一条轴、同一条规则 —— 且该 op 要求二者物理 M 一致，因此必须一同对齐 |
| `a_trans` 左操作数，以及与之配对的累加器 | 是，按列 | 自然加载的行轴是 K，M 是列尺寸；累加器经 `m_align_from_arg` 采用该操作数的列粒度 |
| 2-D `tensor.matmul` 右操作数 | 是，在承载 `N` 的那根轴上 | 通常是列；`b_trans` 时是行，因为其自然加载把 `K` 放在列上。`N` 的 padding 落在结果无效区之外，不会被任何人读取 |
| `tensor.matmul_acc` 右操作数 | 否 | 其累加器必须像在 `M` 上那样与乘积的物理 `N` 一致，这需要同样的跨 tile 决定者传播到分配它的 `tile.create` |
| 任一操作数的 `K` 轴 | 否 | 除非硬件按 valid col 做掩码（尚未验证），补齐归约轴会把未初始化的 L1 数据带入求和 |
| rank >= 3 的操作数 | 否 | 它下沉为 `tile.batch_matmul`，其行被 [`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md) 打包成单个 `[B*M, N]` tile —— 分形规则约束的是打包后的尺寸，而非该维度 |
| 尺寸为动态值 | 否 | 没有编译期常量可供对齐 |

本 pass 不处理的每一种情况，最终仍由 PyPTO 而非 ptoas 报错：
[PTO codegen](../codegen/00-pto_codegen.md) 会校验它发射的每一条 `pto.alloc_tile`
的分块网格。

## 带 session 的异步传输

`pld.tensor.put_async_event` 和 `pld.tensor.get_async_event` 分别转换为内部算子
`pld.tile.put_async` 和 `pld.tile.get_async`。两端保持在 GM，目标别名、event、
session 和提交控制参数均保持不变。

RDMA 的 `make_session` 省略 scratch 时，Pass 在构造点插入 `tile.create`，
创建一个 `[1, 512]` UINT8 Vec tile。通过该 session 或其 SSA 别名提交时，
第五个操作数都引用同一个 tile，两种内存规划器都能在分配 UB 前看到其生命周期。
URMA 保留四个操作数。后续仍由 `MaterializeAsyncSessions` 处理 session 合并和事件完成。

## DN 存储对齐后的逻辑形状

形状为 `[10, 32]` 的 DN FP32 张量加载到 `[16, 32]` 的 Vec tile 后，只有前十行有效。对逻辑形状相同的输入，二元运算会统一存储形状，即使结果被丢弃也按同一规则处理。将张量 reshape 为 `[5, 64]` 之前，编译器把数据转换为 ND 并提取十个逻辑行，使 reshape 只处理 320 个元素。

## Transpose 下沉

`tensor.transpose` 下沉为 `tile.transpose(input, axis1, axis2)`。对于二维非分形 DN 矩阵，[`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md) 复制其 ND 转置视图，得到独立的转置结果。对于二维 ND 矩阵或高维转置的每一页，该 Pass 在内存分配前为 `pto.ttrans` 创建与源形状相同的临时 tile。下例使用 ND 输入。

```python
# 转换前
y = tensor.transpose(x, 0, 1)

# 本 pass 转换后
y_tile = pl.tile.transpose(x_tile, 0, 1)   # 3-arg，无 scratch

# 经 FlattenTileNdTo2D 后（scratch 在那里物化）
transpose_tmp = pl.tile.create(x.shape, x.dtype, target_memory=x.memory_space)
y_tile = pl.tile.transpose(x_tile, 0, 1, transpose_tmp)
```

## Scatter Update 下沉

Scatter 操作按逻辑行数计算。在构造掩码或展平索引前，编译器将 DN 矩阵转换为 ND 并裁去为对齐而补的行。例如，将 `[2, 8]` 的 INT32 索引加载到对齐的 `[8, 8]` tile 后，按逻辑行序展平得到 16 个行号。按列散射时，临时行偏移向量按块对齐，有效长度仍为源矩阵行数。

`tensor.scatter_update` / `tile.scatter_update`（整行散射，仅支持 `dim=-2`）下沉为逐元素的 `tile.scatter`（`pto.tscatter`）加上 `tile.sel` 保留混合。硬件 `pto.tscatter` 按扁平目标下标逐元素写入（`dst.flat[idx[k, c]] = src[k, c]`），且其 `dst` 操作数是 **write-only**（未写入的槽位不保留），因此本 pass 自行重建“未命中行保留 `input`”的语义。

整行更新 `input[index.flat[k], :] = src[k, :]` 被表达为扁平下标：

```text
flat_idx[k, c] = index.flat[k] * d + c          # d = 特征宽度（= src 列数）
```

扁平下标的算术**全程在 i32 中计算**，仅在最后把成品 row-major `[n, d]` 下标通过一条 `tile.cast` 窄化到 `pto.tscatter` 要求的宽度（2 字节数据用 i16，4 字节用 i32）。全程 i32 保证每个中间 tile 都是规范的、32 字节对齐的 row-major 布局——更早窄化要么作用在 `col_major [n, 1]` 视图上（`tile.cast` 会错位），要么产生不对齐的 2 字节 `[b, s]` tile（`cols * 2` 字节不满足 32 字节对齐）。

生成的 PTO 算子时序（FP32，`[32, 32]` input、`[2, 8]` index、`[16, 32]` src）：

| # | PTO 算子 | 产出 |
| - | -------- | ---- |
| 1–3 | `pto.tload` ×3 | `input_tile`、`index_tile`、`src_tile` |
| 4 | `pto.tci` | 列 arange `[1, d]` = `0..d-1` |
| 5 | `pto.texpands` | 零模板 `[n, d]` |
| 6 | `pto.tcolexpand` | `col_nd[k, c] = c` |
| 7 | `pto.tmuls` | `row_base[k] = index.flat[k] * d`（index reshape 成 `[n, 1]`） |
| 8 | `pto.trowexpandadd` | `flat_idx = col_nd + row_base` → `[n, d]` |
| 8a | `pto.tcvt` | 把 `flat_idx` 窄化 i32→i16（**仅 2 字节 dtype**） |
| 9 | `pto.texpands` | 置零的散射基底 `[m, d]` |
| 10 | `pto.tscatter` | `scattered` = src 散射进零基底（命中位 = src，未命中 = 0） |
| 11–12 | `pto.texpands` ×2 | mask 零基底 `[m, d]`、ones 源 `[n, d]` |
| 13 | `pto.tscatter` | `mask` = ones 散射进零基底（命中位 = 1，未命中 = 0） |
| 14 | `pto.tcmps` | `pred = (mask != 0)` |
| 15 | `pto.tsel` | `out = sel(pred, scattered, input_tile)` |
| 16 | `pto.tstore` | 把 `out` 写回输出张量 |

用 `tile.sel`（而非 `input * mask`）重建保留混合，使下沉不产生 `pto.tmul`（A2/A3 对 bf16/i8 拒绝 `tmul`）。index 的 `reshape [b, s] → [n, 1]` 是 buffer 视图重命名，不是单独的 PTO 算子。

## 扁平 Gather 下沉

`pl.gather(src, index=idx)` 和 `pl.gather(src, idx)` 生成已有的
`tensor.gather`，但**不携带 `dim` 属性**，表示扁平元素索引
`out = src.reshape(-1)[idx]`；显式指定 `dim` 时保持原有的按维索引语义。

前序生产者下降后，转换器根据源的实际类型选择底层操作：

| 转换时的源 | 下沉方式 |
| ---------- | -------- |
| GM `TensorType` / 本地 `DistributedTensorType` 窗口 | 源保留在 GM，仅在必要时加载索引；生成 `tile.mgather(..., coalesce="elem")`，结果位于 Vec |
| 片上 `TileType` | 复用已证明紧凑的源，否则先紧凑物化；分配索引同形状的 INT32 scratch；生成 `tile.gather` |

扁平 gather 自行加载索引，GM 源保留在 GM。生产者下降后检查 tile 索引是否位于 Vec 且不带分形。
非分形 DN 矩阵可以直接交给 `ResolveBackendOpLayouts`。物理转置为 ND 时已得到紧凑存储，
带跨度的 DN 源无需额外提取。仅在裁剪对齐补行或按轴 gather 计算行偏移前提前转换。
`tile.gather` 路径显式恢复 scratch 和结果的 valid shape。dtype、shape、对齐和
索引边界要求见[算子契约](../ir/05-tensor-tile-ops.md)。

其他带 stride 的源通过 `tile.extract`（浮点）或保持数值不变的整数 `tile.adds(..., 0)`
（INT16/INT32）物化为紧凑 tile；A2/A3 TEXTRACT 无法复制这两种整数类型。
转换器通过只读 `ConversionContext` 获取前序生产者的紧凑存储证明，信息在一次
SSA 遍历中收集。已注册的 functional tile 算子若生成独立存储，可证明结果紧凑；
普通别名和 `tile.set_validshape` 保留该证明。其他视图、参数及控制流结果仍视为
未知并保留复制。仅凭 `TileView.stride` 为空不能证明紧凑：`tile.slice` 可能继承
父 tile 的物理行跨度，却不将其记录在该字段中。

## Paged Gather 下沉

`tensor.paged_gather(src, indices, block_table, ...)` 把分页 KV 池中分散的行直接聚合到片上 buffer（默认 L1 / `Mem.Mat`，也可 UB / `Mem.Vec`）。硬件 `pto.tgather` 指令只能写 UB，因此“聚合到 L1”**不是**索引 gather 指令，而是 **Cube 核（AIC）** 上一段全标量的逐行 `GM → 片上` DMA 循环。`src`、`indices`、`block_table` 保持为 GM 张量（该算子注册为 self-loading，框架不会把它们预加载成 Vec tile）。

本 pass 直接物化该循环：

```text
rows = tensor.dim(indices, last_axis)                  # 运行期聚合行数
acc  = tile.create([max_indices, size], target_memory=space)   # 静态片上 buffer
for i in [0, rows):                                    # ForStmt，iter_arg = acc
    idx   = tensor.read(indices, [i])                  # 标量读 GM（pto.load）
    phys  = block_table[idx // block_size] * block_size + idx % block_size   # 标量
    acc   = tile.gather_row(acc, src, [i, 0], [phys, col_off], [1, size])    # GM->片上
    yield acc
```

`tile.gather_row` 是一个 DPS 算子，把一条物理 GM 行直接写入累加器的子区域：`pto.subview`（acc）+ `pto.partition_view`（src）+ `pto.tload`（`GM → 片上`）——**无 `pto.tmov`**。a2a3 上不支持 L1→L1 的 `tmov`（L1 只能经 `GM → L1` 的 `tload` 填充），因此直接把行 load 进累加器子区域,而不是 assemble。

只有小的索引 / 页表元数据是标量读 GM；KV 大数据经 `pto.tload` 直接 `GM → L1`，**全程不经 UB**——消除了 `gather_kv → qk_pv` 流水今天付出的 GM 往返。`is_trans=True`（仅 Mat）按转置加载每行到列偏移 `[0, i]`，得到 matmul B 操作数布局。`max_indices` 静态确定 L1 buffer 大小；运行期 `rows` 驱动循环上界，因此支持动态聚合行数。

**Boxed（NZ）子区域对齐。** L1（`Mem.Mat`）累加器带 matmul 操作数的 NZ 分形布局,`pto.subview` 的 size 必须是内层 box 的整数倍（`M0 = 16` 行；`C0 = fractal_bytes / dtype_bytes / 16` 列）。逐行 gather 只写一行,因此 `tile.gather_row` codegen 发射 **box 对齐的物理 size**（`phys_rows = round_up(1, 16)`,`phys_cols = round_up(size, C0)`），同时只把真实范围标为 valid（`valid = [1, size]`）；`tload` 仅填那一行。UB（`Mem.Vec`,`slayout = none_box`）tile 没有内层 box,使用精确的 `[1, size]` size。聚合后的 L1 tile 由 `tensor.matmul` 直接消费（作为 matmul 操作数的自然用法）。

### 内核驱动的 Gather（`tensor.create_l1` + `tensor.gather_row`）

`tensor.paged_gather` 把每行的源地址写死（`block_table[idx // bs] * bs + idx % bs`）。当内核需要任意的 gather 逻辑——多源选择、无效行 clamp、overlay 池——它可以用两个张量级原语自行构建同样的 L1 累加器，作为 `paged_gather` 的灵活对应版本：

| 算子 | 下降到 | 作用 |
| ---- | ------ | ---- |
| `tensor.create_l1(shape, dtype, transpose=...)` | `tile.create(target_memory=Mat, transpose=...)` | 初始化循环携带的 L1 累加器 |
| `tensor.gather_row(acc, src, dst_off, src_off, shapes, transpose=..., valid_shape=..., cache=...)` | `tile.gather_row`（DPS） | 把一条**调用方寻址**的 GM 行 DMA 进 `acc` |

两者都推导出 `TensorType`，因此聚合结果可与张量级 `tensor.matmul` / softmax 组合；两者都注册为 self-loading（`src` 保持为 GM）。调用方自行计算 `src_off` 与 `dst_off` 槽位，在自己的循环里逐行填充累加器。

**动态传输长度（`valid_shape`）。** `shapes` 必须是编译期常量：它会成为 `pto.subview` 的 `sizes`，而 PTO 方言把该字段定义为静态的 `I64ArrayAttr`（`PTOOps.td` 中的 `SubViewOp`）。可选的 `valid_shape` 承载*运行期*范围——它填入 subview 的 `valid_row` / `valid_col`（声明为 `Optional<Index>` SSA 操作数），以及 GM 侧 `pto.partition_view` 的 sizes（接受动态 `?` 维）。因此动态行数既不改变内存分配，也不影响下文的 box 对齐：子区域仍然按 `shapes` 静态定尺寸，只有拷贝长度可变。省略 `valid_shape` 即传输整个窗口，与既有行为一致。

这样一来，长度只有运行期才知道的连续行区间只需一次调用，而不必写成带条件的逐行循环：

```python
kv = pl.create_l1([128, HEAD_DIM], pl.BF16)
# r1 是运行期 Scalar[INDEX]——例如页边界的切分点
kv = pl.gather_row(kv, pool, [0, 0],  [b0, 0], [128, HEAD_DIM], valid_shape=[r1, HEAD_DIM])
kv = pl.gather_row(kv, pool, [r1, 0], [b1, 0], [128, HEAD_DIM], valid_shape=[128 - r1, HEAD_DIM])
oi = pl.matmul(q, kv, b_trans=True)
```

**边界约束的是被写区域，而非窗口。** `shapes` 决定静态 `pto.subview` 的尺寸，因此当 `dst_offset` 为运行期值时，声明出的窗口可能越过目标末尾——上例中 run 2 在 128 行的 tile 上声明了 `[r1, r1 + 128)`。这之所以成立，是因为传输长度由 `valid_shape` 而非 `shapes` 界定：实际写入的行是 `[r1, r1 + (128 - r1))`，仍在范围内。因此调用方的义务是逐维满足 `dst_offset + valid_shape <= dst.shape`，而 `dst_offset + shapes` 无需成立。上述两段式写法已由 `test_gather_row_two_run_split` 在设备上覆盖。

`valid_shape` 在 DSL 中是仅关键字参数——第 6 个位置参数早已属于 `transpose`，占用它会静默改变既有 `gather_row(..., shapes, True)` 调用的含义。在 IR 层它是位置操作数而非 attr，正是因为它可能是运行期值：它必须留在 use-def 链上，SSA / 活跃性分析才会保住这个标量。它与 `transpose=True` 互斥（见下文）——那条路径需要在 boxed NZ tile 上给出运行期*列*范围，尚未在设备上验证。类型推导会拒绝任何*可证明*违反 `0 <= valid_shape[i] <= shapes[i]` 的情形；无法判定的符号范围则予以接受，而这正是该操作数存在的意义。

**转置（ZN）以构造 `b_trans` matmul 操作数。** `transpose=True` 让聚合后的 tile 直接成为转置的 matmul B 操作数，无需 GM 往返：

- `tensor.create_l1(..., transpose=True)` 分配**转置的 Mat（ZN）分形**（`blayout = row_major`,`slayout = col_major`）——即 `b_trans` 操作数所带的布局。
- `tensor.gather_row(..., transpose=True)` 把 GM 行 `[r, c]` 放成 L1 列 `[c, r]`。`pto.tload` 本身不转置,因此 codegen 把 `src` 表示为 **DN 跨步视图**（`pto.make_tensor_view ... {layout = #pto.layout<dn>}`,shape/strides 互换、base ptr 不变）并把该行分区成列——于是 `tload` 执行 `DN → NZ`,这*即是*转置。（`paged_gather` 的 `is_trans=True` 复用同一条 `tile.gather_row` 路径。）直接的 `ND → NZ` `tload` 会打乱分形布局。

## AIV 切分边界下降（`tensor.aiv_shard` / `tensor.aic_gather`）

`tensor.aiv_shard` / `tensor.aic_gather` 是 cube↔vector AIV 切分边界的 **`@pl.jit` / `pl.spmd` 作者面向**形式。当 `pl.aiv_shard(x)` / `pl.aic_gather(x)` 的操作数 `x` 是高层 **Tensor**（例如一个 `pl.matmul` 结果）、且位于 `for aiv_id in pl.split_aiv(...)` 区域内时发射：

```python
raw = pl.matmul(q, k, b_trans=True, out_dtype=pl.FP32)   # Tensor，位于区域外
for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
    h = pl.aiv_shard(raw)     # C->V：tensor.aiv_shard — 整块 [M, N] -> 本 lane 半块 [M/2, N]
    s = pl.softmax(h)         # AIV 向量运算作用于半块
    full = pl.aic_gather(s)   # V->C：tensor.aic_gather — 各半块 -> 整块 [M, N]
oi = pl.matmul(full, v, out_dtype=pl.FP32)               # Tensor，位于区域外
```

本 pass 将两者**各自 1:1**下降为对应 tile 算子（`tensor.aiv_shard` →
`tile.aiv_shard`、`tensor.aic_gather` → `tile.aic_gather`）。
[`LowerAutoVectorSplit`](25-lower_auto_vector_split.md) 准备用户编写的边界 valid extent，
不合成边界，也不重新划分函数体。随后 `ExpandMixedKernel` 将显式跨界操作下降为
跨核 `tpush`/`tpop` 操作。

**约束**（由张量级类型推导器与 DSL 解析器施加,而非本 pass）：

- **仅 2D** —— `UP_DOWN` / `LEFT_RIGHT` 仅在 2D 物理 tile 视图上有良定义；N 维操作数会被拒绝并给出 `pl.reshape` 到 2D 的提示（N 维张量会被展平为 `[product(leading), last]`,因此展平前的按行切分不会匹配下降实际取用的连续半块）。
- **仅区域内** —— `tensor.*` 形式只能经由 `pl.split_aiv` 区域到达（该区域提供切分模式）。已外联的低层 `pl.tile.aiv_shard(t, split=N)` 形式保持 tile-only；在该形式下传入 Tensor 操作数会被拒绝。
- **拒绝分布式** —— `DistributedTensorType` 操作数超出范围（仅支持 AIV/AIC 切分）,在上游即被拒绝。

**转换细节：**

- **split 关键字透传。** `split` 整型属性（`1` = `UP_DOWN`/axis0,`2` = `LEFT_RIGHT`/axis1,即 tpush/tpop 编码）原样透传给 tile 算子,由其对切分轴长度做减半（shard）或加倍（gather）。
- **边界内存。** tile 级切分推导器有意让边界内存空间保持为空（推导定点不得继承输入侧布局）；随后 `OpRegistry::Create` 会用该 tile 算子 `set_output_memory` 的声明填充它,因此本转换器无需自行重新附着。该空间是**消费侧 lane** 的：`tile.aiv_shard` → `Vec`（AIV 将半块 pop 进 UB）,`tile.aic_gather` → `Mat`（AIC 将整块 pop 进 L1,即 `ExpandMixedKernel` 构造 V→C tpop 所用的空间）。操作数侧则相反——shard 为 `Acc`,gather 为 `Vec`——它由 `AivSplitValid` 验证器强制,而非声明为输入约束：输入约束一旦被违反,`InferTileMemorySpace` 会*插入一次 move* 去满足它,而不是报告作者的错误。
- **不合成 load。** 现实（仅区域内）操作数在转换器运行时已是片上 tile（其生产者——`aiv_shard` 对应 cube matmul,`aic_gather` 对应 Vec 向量算子——已在本 pass 更早处下降）,因此不注入 `tile.load`；`aiv_shard` / `aic_gather` **本身**即是跨核传输。

**本 pass 之前即被识别。** 由于 `tensor.*` 形式从 `OutlineIncoreScopes` 一直存活到本 pass 运行,更早的阶段已将其视为 AIV 切分边界：`ClassifyCallAffinity` 把 `tensor.*` 与 `tile.*` 的 shard/gather 都归为 `MIXED`（使 cube/vector 外联正确切分）,`SplitAivStructuralVerifier` 要求两种形式都必须位于区域内。

## 示例

**转换前**：

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main_incore_0(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
        return y

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(x)
        return y
```

**转换后**：

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.InCore)
    def main_incore_0(
        self, x: pl.Tensor[[64], pl.FP32],
        ret0_out: pl.Out[pl.Tensor[[64], pl.FP32]]
    ) -> pl.Tensor[[64], pl.FP32]:
        x_tile: pl.Tile[[64], pl.FP32] = pl.load(x, (0,), (64,))
        y_tile: pl.Tile[[64], pl.FP32] = pl.tile.add(x_tile, x_tile)
        ret0_store: pl.Tensor[[64], pl.FP32] = pl.store(y_tile, (0,), ret0_out)
        return ret0_store

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        ret0_out: pl.Tensor[[64], pl.FP32] = pl.tensor.create((64,), dtype=pl.FP32)
        y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(x, ret0_out)
        return y
```

关键变更：

- `pl.add(x, x)` → `pl.tile.add(x_tile, x_tile)`（op 转换）
- 入口插入 `tile.load`，出口插入 `tile.store`
- InCore 函数新增 `Out` 参数 `ret0_out`
- 编排函数调用点插入 `tensor.create`

## 循环携带值的 valid_shape 修复

对于两个普通二维 tensor，`tensor.matmul` 已根据操作数推导有效 M/N，同时保留物理 M/N。
例如物理 `[32,128]`、有效 `[17,128]` 与物理 `[128,32]`、有效 `[128,24]` 相乘，得到
物理 `[32,32]`、有效 `[17,24]`，用户无需手写 `set_validshape`。转置标志对两种形状采用
相同的轴映射。本 pass 在 Acc tile 中保留这一区别，store 只写有效矩形。

`ConvertToSSA` 在验证前协调新建二维 tensor 累加器携带值与循环外可见的有效范围。
它通过显式元数据收窄处理种子和累加分支，不改变 `tensor.matmul_acc` 的类型推导。

这并未消除携带值修复的用途：循环仍按种子定型，转换还会引入装箱后的物理形状及 Acc
布局/compact 元数据，而 batched 和 `matmul_acc` 的 tensor 推导契约保持不变。因此，
剥离出的首次乘积仍可能比种子的有效范围更窄：

```python
acc = pl.create_tensor([M, N], dtype=pl.INT32)          # 完整盒
for k0 in pl.pipeline(0, K, K_TILE, stage=2):
    xk = pl.slice(x, [M, K_TILE], [m0, k0], valid_shape=[v, K_TILE])   # 运行期 v
    if k0 == 0:
        acc = pl.matmul(xk, wk, b_trans=True, out_dtype=pl.INT32)
    else:
        acc = pl.matmul_acc(acc, xk, wk, b_trans=True)
```

循环携带值**只按其初值定型**——`ConvertToSSA` 用种子铸出 `IterArg`，本 pass 再用转换后的
种子重铸一次，两者都会把循环的 `return_var` 拉回同一类型——于是收窄在循环边界上消失。
`mad` 以 `ceil(v/16)*16` 的 N-fractal 步长写 L0C，而相信完整盒高的读者按物理行步长遍历，
第一个之后的每个 N-fractal 都会被打乱（issue #2470）。

因此本 pass 在返回前会对每个函数调用 `narrow_loop_carry::NarrowAccCarries`：由
`tile.create` 播种（也包括紧接一个 `set_validshape`）的 Acc 携带值会按 yield 可证明的范围
重新声明——`tile.create(compact=True)`
加 `tile.set_validshape`——并让循环体的 def-use 闭包经由算子自身的 deducer 重新定型。在制造
问题的 pass 里就地修复，才能保持流水线可验证；否则产出的携带值会被 `TypeCheck` 诊断与
`AccCompactValid` 属性验证器拒绝。`FlattenTileNdTo2D` 调用同一个 helper，用于 ND 种子——
它的收窄要等到 `tile.batch_matmul` 展开成 2D matmul 时才出现。

对于 `pl.pipeline(0, 2, stage=2)` 这样的循环，同一修复也支持直接用
`pl.matmul_acc(acc, lhs, rhs, init_cond=(kb == 0))` 更新累加器。当累加器是该循环独占且未绑定
存储的分配、编译期可证明循环非空且首轮必定覆盖时，pass 从操作数推导有效 M/N。有效范围须在
循环入口可见。初值将有效 M/N 传递到循环内及最终写回。行步长一致时，初值沿用原有的
compact 模式。例如单 fractal 块的 `[16, N]` 分配可以按物理行步长写回 7 个有效行。见
[#3475](https://github.com/hw-native-sys/pypto/issues/3475)。

对于其他携带值修复，行步长一致时跳过改写，已收窄种子的 compact 元数据需要与 yield 对齐
的情况除外。修复要求在循环前声明初值的位置可以引用收窄后的有效范围。

## 实现

**头文件**：`include/pypto/ir/transforms/passes.h`

**Pass 入口**：`src/ir/transforms/convert_tensor_to_tile_ops_pass.cpp` 保留
程序级阶段顺序、方向传播、携带值修复及 `IncoreTileOps` 验证器。
私有实现位于 `src/ir/transforms/tensor_to_tile/`：

| 文件 | 职责 |
| ---- | ---- |
| `incore_conversion.cpp` | 消费端/值流分析、操作数加载和桥接、算子转换及返回值存储物化 |
| `gm_access.cpp` | 标量更新规范化、GM 别名/访问分析、混合存储诊断及参数方向升级 |
| `output_propagation.cpp` | 包装函数输出传播和调用方存储分配，包括 Call/Submit 形状替换 |
| `type_propagation.cpp` | 赋值、循环及分支共用的 SSA 类型传播 |
| `internal.h`, `type_propagation.h` | 私有阶段接口及共享 mutator 声明 |

每次内核转换统一拥有其分析器和 mutator 状态。共享 mutator 在自身生命周期内
保留被映射的原始变量；将方法移至类外定义不改变这一所有权。
Pass API 和转换注册表保持不变。

**Python 绑定**：`python/bindings/modules/passes.cpp`

**测试**：`tests/ut/ir/transforms/test_convert_tensor_to_tile_ops.py`、`tests/ut/ir/transforms/test_narrow_loop_carry_valid_shape.py`（携带值修复）

## Pass 属性

| 属性 | 值 |
| ---- | -- |
| Required | SSAForm, SplitIncoreOrch, NormalizedStmtStructure |
| Produced | SSAForm, IncoreTileOps, NormalizedStmtStructure, AivSplitValid |
| Invalidated | AivSplitValid |

`AivSplitValid` 同时被失效并重新产生，从而在此处强制对 split 区域再验证一次。`OutlineIncoreScopes` 建立该属性时，AIV split 边界还是 `tensor.aiv_shard` / `tensor.aic_gather`；TensorType 不携带 memory space，因此验证器的边界内存契约检查在那里必然被跳过。本 Pass 把这些算子改写为 tile 形式并附上声明的边界内存，而这正是该项检查所要检视的内容。

## 关键组件

| 组件 | 作用 |
| ---- | ---- |
| `TensorArgsInConvertedOpsCollector` | IRVisitor — 识别需要入口加载的 tensor 参数 |
| `ConsumerSpaceCollector` | IRVisitor — 依据 `input_reqs` 收集每个变量被消费端要求的 memory space |
| `TypePropagatingMutator` | 基类 IRMutator — 通过控制流传播类型变更 |
| `TensorToTileMutator` | IRMutator — 通过 OpConversionRegistry 将 tensor op 转换为 tile op |
| `OutputParameterRewriter` | 在包装函数中转发输出形参，或在编排调用点分配输出（阶段二） |
| `IncoreTileOpsVerifier` | IRVisitor — 检查 Functional InCore/AIC/AIV 函数体，与转换阶段一致地排除外部和 runtime-bound 函数 |

## 作用范围

| 函数类型 | 操作 |
| -------- | ---- |
| Functional InCore / AIC / AIV | 转换（tensor ops → tile ops）；阶段一可能新增 `Out` 参数；保留 core 类型 |
| 任意 Buffer 阶段函数 | 保持不变；显式存储及 data/metadata 效果已经完成降级 |
| Spmd / Group | 将各内部调用所需的存储提升为私有 `Out` 形参（阶段二a） |
| Orchestration / Opaque | 更新调用点 —— 为每个新增 `Out` 参数插入 `tensor.create`（阶段二b） |
