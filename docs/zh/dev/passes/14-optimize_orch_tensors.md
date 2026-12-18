# OptimizeOrchTensors Pass

优化编排函数与 InCore 函数之间的张量缓冲区使用，消除冗余分配、改善布局信息，并把静态可证明的局部张量窗口在 orchestration callsite 显式化。

## 概述

`ConvertTensorToTileOps` 之后，编排函数在每个 InCore 调用点分配输出张量（`tensor.create`），即使在循环内同一缓冲区可以复用。本 pass 应用五个优化模式来减少分配、改善缓冲区布局信息，并在 orchestration callsite 显式化可静态证明的局部张量窗口。

**前置条件**：

- 输入 IR 必须已完成 InCore 作用域提取和 tile 转换（需先运行 `ConvertTensorToTileOps`）

**使用时机**：在 `ConvertTensorToTileOps` 之后、`FlattenTileNdTo2D` 之前运行。

## API

| C++ | Python | 级别 |
| --- | ------ | ---- |
| `pass::OptimizeOrchTensors()` | `passes.optimize_orch_tensors()` | Program 级 |

**Python 用法**：

```python
from pypto.pypto_core import passes

opt_pass = passes.optimize_orch_tensors()
program_opt = opt_pass(program)
```

## 优化模式

本 pass 按顺序应用五个模式。每个模式可以看到前一个模式的结果。

### 模式 1：迭代参数复用（IterArgReuseOptimizer）

**问题**：在 `for`/`while` 循环内，每次迭代都通过 `tensor.create` 分配新的输出张量，即使 InCore 结果作为 iter-arg 反馈到下一次迭代。

**方案**：将 `Out` 参数合并到对应的 `In` 参数（提升为 `InOut`），移除 `tensor.create`，并重定向 `tile.store` 写入复用的缓冲区。

pass 将提升后的张量移到其余输入之后，同步调整调用实参和按位置记录的属性。
例如，`step(acc, x, out)` 变成 `step(x, acc)`。复用分析只覆盖赋值语句中的调用，
因此当同一内核还有 `Submit` 调用或丢弃结果的调用时，pass 会跳过合并。

**优化前**：

```python
for i in pl.range(N, init_values=[init_buf]):
    out: pl.Tensor = pl.tensor.create(shape, dtype=pl.FP32)  # 冗余分配
    result: pl.Tensor = self.incore_fn(iter_arg, out)          # In + Out 参数
    pl.yield_(result)
```

**优化后**：

```python
for i in pl.range(N, init_values=[init_buf]):
    result: pl.Tensor = self.incore_fn(iter_arg)  # InOut 参数（复用 iter-arg 缓冲区）
    pl.yield_(result)
```

如果任一调用将输出标记为 `no_dep`，pass 会跳过该被调函数的复用优化。
新分配的输出可以无依赖，但累加器仍须等待上一次写入完成。

### 模式 2：Assemble 父张量步长（AssembleParentStridesOptimizer）

**问题**：当编排函数通过 `tensor.assemble` 将 InCore 结果分散到更大的张量时，InCore 函数的 `tile.store` 不知道父张量的步长，可能导致次优的内存布局。

**方案**：分析编排函数中的 `tensor.assemble(parent, incore_result, offset)` 模式，将父张量的形状作为 `TensorView` 步长附加到 InCore 函数的 `Out` 参数类型上，使 `tile.store` 能使用正确的内存布局。

细化后的输出视图类型会传播到存储结果、局部别名、元组构造和投影。通过这些值进行的后续加载和存储保留父张量推导的步长，即使未启用窗口化（windowization），赋值两侧也保持类型对称。

### 模式 3：Assemble 循环重写（AssembleLoopRewriter）

**问题**：InCore 函数包含一个通过 `tile.assemble` 将结果累积到 iter-arg 的 `for` 循环，然后存储最终结果。`tile.assemble` 每次迭代都创建中间 tile 副本。

**方案**：将循环体重写为直接使用 `tile.store`（写入 `Out` 参数），用 `Out` 参数初始化 iter-arg 代替 `tile.create`。

**当模式携带 FIXPIPE epilogue 时放弃改写。** 若循环内的 `tile.assemble` 或循环后的 `tile.store` 带有 `pre_quant` / `pre_relu`，整个模式原样保留。这次改写把写入目标换成了另一个**类别**（片上 tile 变成 GM tensor，而带 scale 的合法 dtype 组合正是按这个类别区分的），同时也换成了另一个**目标 dtype**（打包后的 scale 字正是按它编码的），因此这些 kwarg 无法原样迁移；而在一个优化里重新推导合法性等于把后端表复制一份。放弃改写只损失这次融合，别的什么也不损失；而悄悄丢掉这些 kwarg 损失的是一个 ReLU 或一个反量化 scale，且 `FixpipeEpilogueValid` 事后也抓不到——那时已经没有 epilogue 可拒绝了。匹配逻辑有两份（改写器与死集扫描器），它们共用同一个判据，因此不会出现「一方放弃、另一方已把 store 标记为死代码」而留下未改写循环的情况。

### 模式 4：切片输入步长（SliceInputStridesOptimizer）

**问题**：当编排函数将切片张量（`tensor.slice`）作为 `In` 参数传递给 InCore 函数时，InCore 函数的参数使用连续步长（从自身形状计算），而非父张量的步长。当切片是父张量的非连续视图时，这会导致错误的内存访问。

此 pass 将切片的物理步长沿直接调用或切分出的 SPMD 包装函数传递到 InCore 的 `In` 形参。例如，连续 `[rows, 64]` 张量的 `[rows, 32]` 列切片保留 `[64, 1]` 的步长，即使 `rows` 为动态值。切片起点由运行时视图提供。连续切片可以使用由形参形状推导的步长。动态形状切片传给形状全静态的 InCore 输入时，如果只能在运行时确认物理步长，编译器会给出警告，并使用形参的静态步长。调用者须保证运行时步长与其一致。不同调用处已知的物理步长相互冲突时仍会报错。
例如，连续的 `[2, R, 64]` 输入可以在每次调用时绑定不同的 `R`，批次步长为 `R * 64`，行步长始终为 64。
取 `x[1]` 会移除批次轴，两次调用的核都使用步长 `[64, 1]`。转置时，步长随对应的轴移动。张量实参与形参的 rank 必须一致。要将 `[1, R, 64]` 窗口传给 `[R, 64]` 形参，应在切片上指定 `drop_dims=[0]`；核从降维后描述符的第 0 轴读取 `R`。
例如，在 64 列的张量上从第 1 列（从 0 开始）切出 `[1, 8, 64]` 窗口时，`clamp=True` 将运行时宽度收窄为 63。核函数仍按父张量的行步长 64 定位下一行。
Orchestration 和 Graph 辅助函数按当次调用绑定的形参维度计算连续输入的步长。对于连续的 `x`，用 `cols = pl.tensor.dim(x, 1)` 和 `pl.slice(x, [rows, cols], [start, 0])` 取整行后仍然连续，内轴同时包含固定和动态维度时，多次这样切片也成立。如果辅助函数先后收到同一张表的 64 列整行和 32 列切片，两种调用顺序都使内核使用共同的行步长 64。单行实参的寻址只使用列偏移，即使形参行数为动态值，该调用也不约束行步长。如果另一次调用传入多行，则使用多行实参的行步长。InCore 形参显式声明的 `W + 32` 等步长表达式按当次调用绑定的宽度计算。

细化后的输入视图类型也会传播到局部别名、元组构造和元组投影，使后续使用保留父张量步长，并保持赋值两侧类型对称。

`tensor.write`、`tensor.assemble` 和 `tensor.expand_clone` 等宿主写回结果保留其目标存储的别名关系。
显式 AIV 被调函数也会获得切片 `In`、`InOut` 和调用者提供的 `Out` 参数的物理步长，
包括 `Submit` 调用。分析跟踪嵌套切片、别名、嵌套元组投影、返回的参数写回和显式删除的轴；
切片形状支持字面量和元组值。分布式张量参数保留原类型及窗口缓冲区标识。未内联的 Graph
函数从首次调用获取存储元数据，后续调用对同一记录施加一致性约束。缓存的返回存储元数据
保留 Graph 内部创建的视图，无需重新遍历函数体；Graph 到 AIV 的转发和返回视图都要求
调用者之间的物理步长一致。转发元组按声明的返回槽位展开，后续调用引入的切片来源信息
也会传递到已经分析的使用者。函数属性中的参数引用（包括外部函数返回契约）会随细化后的参数一起重映射。分析保留父张量的
ND/DN 布局和步长，而不使用窗口的逻辑形状重新计算。删除末尾布局平面上的轴或重解释
秩时，解析后的布局按 slice 类型推导规则变为 ND；仅删除前导轴时保留 DN。仅修改元数据的 transpose/view 操作
从源存储推导物理步长，包括非末尾轴的交换。解析切片步长后，形状或数据类型重解释必须满足
对应算子的连续存储约束。在编排中，新增的 reshape 约束仅在结果流向 AIV 参数时检查；
不相关的 InCore 路径和未使用的 reshape 结果保持原有行为。细化后的类型会传播到 AIV 的 For/While
循环携带值（包括嵌套元组）、循环结果、类型一致的分支合并值，以及 SIMT launch 参数及其 SSA 结果。
AIV 函数体内的元数据视图和结果别名算子根据细化后的参数重新推导结果类型，同时保留调用属性。
SIMT helper 特化前，循环回边和分支 yield 必须与细化后的存储类型一致。合并时比较实际物理
步长，因此隐式连续类型与等价的显式连续视图相容。元组携带值仅为实际投影的元素惰性创建
约束；多个循环复用宽元组时，不会逐次复制全部张量叶节点。例如，`[10, 288]` 父张量上的 `[8, 256]` 窗口保留 `[288, 1]` 步长。

这项 AIV 细化要求物理步长为静态值，且同一参数在所有调用处一致。不同跨度的连续张量与
切片混用、动态跨度以及与参数显式步长或布局冲突的情况都会报错。
外部 C++ AIV 核的形参接受连续 ND 布局，且所有到达该实参的路径均已证明为连续 ND 存储时，可使用运行时步长。
例如从连续的 `[ranks, batch, width]` 表中选取一个 rank 后，得到的 `[batch, width]` 块仍连续，行步长为 `width`。
裁剪或移动内轴，或者其他调用点、循环回边改变了派生窗口所继承的步长时，仍需静态步长特化。
循环携带值和分支合并值必须在
每个 yield 处具有一致的物理步长，即使 AIV 调用位于循环内部也需检查。返回的 `Out` 或
`InOut` 参数会将调用者侧步长传给后续使用者。条件分支分别使用进入分支前的绑定（包括 SSA 转换前的 IR），并为后续使用
合并进入分支前已有绑定的更新。分支局部定义仅通过显式 yield 传出，保证嵌套合并的线性复杂度。
不同调用需要不同物理布局时，
请传入完整父张量并使用相对父张量的索引；此 pass 不增加运行时步长 ABI。

声明为 `pl.NZ` 的 `In` 参数会被跳过：其字节按分形分块排列，行主序的父张量步长无法描述它。`BlockNzTensorViews` 会从分块形状推导其步长，并拒绝显式步长。

### 模式 5：静态窗口外提

模式 5 **仅**对显式标注了 `windowize=True` 的 InCore-type function（`InCore`、`AIC` 或 `AIV`）生效。未标注的 kernel 无论访问模式如何都不会被 windowize。

**问题**：某些 outlined callee 实际只写入大 `Out` 张量中的一个静态可证明局部窗口，或只消费大 `In` 张量中的一个静态可证明局部窗口，但调用点仍传入整块张量。后续依赖分析会把它视为整块缓冲区访问，从而引入不必要的串行化。

**方案**：为 callee 克隆出 `__windowed` 版本，收窄被改写的张量参数类型，并局部化内部 offset。然后在 orchestration callsite 物化局部 slice。输出窗口使用 `slice + __windowed call + assemble`：

```python
out_window = pl.tensor.slice(out, shape, offset)
out_window_next = self.kernel__windowed(..., out_window)
out = pl.tensor.assemble(out, out_window_next, offset)
```

输入窗口使用相同的 callsite 局部 slice 物化，但不需要 assemble：

```python
in_window = pl.tensor.slice(inp, shape, offset)
result = self.consumer__windowed(in_window, ...)
```

如果待物化 slice 的 parent 是循环返回 alias，pass 会对 `ForStmt` 和 `WhileStmt`
都把这个 parent 改写为该循环 codegen 可见的 init tensor，避免生成的
orchestration C++ 在作用域外引用 loop-return SSA 名字。循环体内部的
loop-carried iter-arg 不会被这样折叠。

本 pass 有意保持保守的 window eligibility。它不会按 `topk` 等算子名字做特判；只有 callee 函数体能证明满足下面的访问模式时，才会 window 化。

支持的改写形态：

- `FinalStore`：callee 返回一次写入局部窗口的最终 `tile.store(...)` 结果
- `AggregateWindowLoop`：callee 在循环中携带一个或多个 `Out`，并写入静态可证明的聚合窗口，例如 outlined `kv_proj` 分组形态
- `PureInputWindowConsumer`：有数据返回的 callee 中，某个 `In` 张量参数只通过同一个局部输入窗口被使用
- `AggregateInputWindowLoop`：与 `AggregateWindowLoop` 输出改写配套使用；某个 `In` 张量参数只通过内部 loop 的局部 `tile.load`/`tensor.slice` 窗口读取，并且这些 offset 能沿同一个内部 loop 展开为一个静态可证明的 parent-shaped region，例如 qk norm 的 q/k 输入

输出窗口 eligibility：

- 写入必须是静态可证明的局部 `tile.store` 窗口或聚合窗口循环
- window shape 和 offset 必须足够静态，能够物化为 `tensor.slice`
- offset 必须是该 pass 可接受的外层循环变量仿射表达式
- 局部化张量或元组经由 `IfStmt` 分支结果或 `WhileStmt` 携带值/产出值传递时，在这些结构支持窗口来源（window provenance）传播前，被调用函数保持完整张量基线
- 局部化循环携带值（loop carry）中每个被 yield 的张量或 tuple 元素必须保持同一个输出窗口；如果窗口来源（provenance）发生变化（例如交换 offset 不同的输出），callee 保持 full-tensor baseline
- multi-`Out` 改写采用逐输出策略：每个 `Out` 参数独立评估 window eligibility，不满足条件的输出保持 full-tensor baseline 参数
- 如果同一 callsite 中多个被 externalize 的 `Out` 参数解析到同一个 parent tensor，该 callsite 保持 full-tensor；Pattern 5 不尝试把多个 `tensor.assemble` 串成同一个 parent state
- 顺序循环 sibling 只有在每个被改写 `Out` 都能证明跨 sibling iteration 不重叠时才改写
- 同一 scope 内写入同一 parent 或 alias parent tensor 的 sibling writer，只要每个 writer 自身满足静态 output-window eligibility，仍然可以 externalize；但如果同一个 parent 还存在无法 externalize 成 output window 的 sibling full writer（`Out` 或 `InOut`），则写同一 parent 的其他 writer 也保持 full-tensor，避免这个非 window writer 掩盖只被部分初始化的区域
- 对剩余 windowed writer，写写/写读顺序交给 runtime TensorMap 对实际 submit 的 window descriptor 做 overlap 建边
- sibling-writer alias 收集会递归进入嵌套 `SeqStmts`、`ForStmt`、`WhileStmt` 和 `IfStmt` body，因此 loop return、tuple projection 这类 tensor alias 会先折叠到 codegen 可见的 parent，再生成 call-site slice
- 后续 full-parent read 不会关闭输出 window；callsite 暴露真实窗口张量之后，正确性依赖 runtime TensorMap overlap dependence

输入窗口 eligibility：

- 参数必须是 `In` 张量
- callee 内部对该参数的每一次引用都必须匹配同一个局部窗口
- 支持的引用只有 `tile.load` 和 `tensor.slice`
- 拒绝 transpose load
- `tile.load` 的 read shape 必须等于候选 window shape
- 所有匹配引用必须具有相同 window shape 和 offset
- 如果存在任何 unsupported ref，则整个输入参数保持 full-tensor
- pure input-window 的 shape 和 callee-local offset 表达式只能引用 callee 参数；callsite 替换后这些参数可以携带外层 loop-affine 值，windowed callee 内部再相对 `[0, ...]` 读取
- 对 `PureInputWindowConsumer`，如果匹配出的窗口其实是 zero offset 的 full shape，则跳过，因为 slice 不能暴露更窄依赖
- 对 `PureInputWindowConsumer`，如果 callee 没有数据返回，则保持 full-tensor；这类 consumer 可能是 side-effect 或 fence task，full input 本身用于表达更宽的依赖
- input-only 的 `Submit` callsite 保持 full-tensor；在 `manual_scope` 中，即使 callee body 只读局部窗口，full input 也可能有意表达更宽的依赖
- 如果同一个 callee 同时满足 output-window 改写，已经证明成立的 pure input window 会被保留，并在同一个 callsite 一起物化
- 对 `AggregateInputWindowLoop`，所有引用必须位于同一个静态 `ForStmt` 内，至少一个 offset 维度必须随该 loop 变化，并且聚合窗口必须等于输入 parent shape；权重子窗口这类 partial aggregate read 仍保持 full-tensor

非目标与依赖模型：

- pass 不添加 explicit dependency edges
- pass 不重新引入 later full-parent-read guard
- pass 不预生成全局 window descriptor 数组
- pass 不拆分 SPMD launch，也不 externalize per-block SPMD window
- unsupported consumer，包括 full-tensor reader，保持 baseline/full-tensor input
- `DeriveCallDirections` 保持现有 sound 的顺序 `Out -> InOut` 规则；Pattern 5 只是在该 pass 运行前显式化可证明的局部窗口

### Windowize Opt-in 使用方法

Pattern 5（window externalization）**默认关闭**。它只对带有 IR 属性
`windowize = true` 的 InCore-type function（`InCore`、`AIC` 或 `AIV`）
生效。Python DSL 当前通过 `pl.at(...)` 暴露这个属性：

```python
with pl.at(level=pl.Level.CORE_GROUP, windowize=True):
    out = self.my_kernel(...)
```

测试、工具或手写 DSL/IR 也可以直接给 function 加同一个 attr：

```python
@pl.function(type=pl.FunctionType.InCore, attrs={"windowize": True})
def kernel(...):
    ...
```

只有显式标注 `windowize=True` 的 InCore-type function 才能进入 Pattern 5
候选。这是局部二值开关，没有全局开关、policy 字符串或方向级覆盖参数。其他
frontend 或手写 IR 也可以直接使用同一个 function 属性。function 上已有该属性时，
parser/printer round-trip 也会保留它。

仅在 kernel 的局部窗口访问模式稳定、并且额外 call-site slice 预计能暴露更窄
runtime 依赖时使用 `windowize=True`。pass 会把 unsupported cases 保持在
baseline full-tensor 路径，但这个标注仍然是专家 opt-in，因为它可能增加
orchestration 和 scheduling 开销。

一个实用的候选判断方式是看 swimlane 时间线。如果 sibling orchestration tasks
操作同一 tensor 的不同区域，却仍然互相等待，那么这个 kernel 可能受益。常见
线索包括：

- 相邻 tasks 理论上可以重叠，但实际互相等待
- task 之间的空档相对 task 自身执行时间很大
- TensorMap auto-dependency edges 出现在只应访问同一 parent tensor 不同窗口的
  tasks 之间

windowization 会通过 call-site slice 和 `__windowed` callee 显式化这些局部
区域，使 runtime dependency analysis 能基于真实 window descriptor 而不是整块
parent tensor 建依赖。代价是更细粒度的依赖也可能增加 orchestration 工作量，并让
scheduler dispatch/complete 更碎。如果新增开销超过节省的串行化开销，就不应对该
kernel 开启 `windowize=True`。

启用后，应检查生成的 orchestration 中是否出现 `__windowed` callee 和局部
`.view(...)`/slice 参数，并对比开启前后的 runtime 行为。

## 示例（模式 1）

**优化前**：

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def compute(self, x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
        x_tile = pl.load(x, (0,), (64,))
        y_tile = pl.tile.add(x_tile, x_tile)
        ret = pl.store(y_tile, (0,), out_0)
        return ret

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, buf: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        for i in pl.range(10, init_values=[buf]):
            out_0 = pl.tensor.create((64,), dtype=pl.FP32)
            result = self.compute(iter_arg, out_0)
            pl.yield_(result)
        return loop_result
```

**优化后**（模式 1 将 Out 合并到 In，提升为 InOut）：

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.InCore)
    def compute(self, x: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
        x_tile = pl.load(x, (0,), (64,))
        y_tile = pl.tile.add(x_tile, x_tile)
        ret = pl.store(y_tile, (0,), x)
        return ret

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, buf: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        for i in pl.range(10, init_values=[buf]):
            result = self.compute(iter_arg)
            pl.yield_(result)
        return loop_result
```

`tensor.create` 被消除；iter-arg 缓冲区跨迭代复用。

## 实现

**头文件**：`include/pypto/ir/transforms/passes.h`

**主 pass 实现**：`src/ir/transforms/optimize_orch_tensors_pass.cpp`

**模式 5 模块**：`include/pypto/ir/transforms/utils/window_externalization.h`
（对外入口）之上的 `src/ir/transforms/window_externalization/`：

| 文件 | 阶段 |
| ---- | ---- |
| `internal.h` | 共享词汇表 — 改写信息结构体、窗口类型与仿射辅助函数 |
| `common.cpp` | 上述共享辅助函数的实现，以及两个对外的映射工具 |
| `analysis.cpp` | 判定哪些 callee 可窗口化，随后施加类型/ABI 安全策略 |
| `callee_rewrite.cpp` | 将单个 callee 克隆为窗口化形式 |
| `localizers.cpp` | 在克隆后的 callee 体内改写窗口写/读 |
| `orch_rewriter.cpp` | 将 Orchestration callsite 重定向到窗口化克隆 |
| `pass.cpp` | 驱动各阶段；承载对外入口 |

**Python 绑定**：`python/bindings/modules/passes.cpp`

**测试**：`tests/ut/ir/transforms/test_optimize_orch_tensors.py`

## Pass 属性

| 属性 | 值 |
| ---- | -- |
| Required | SplitIncoreOrch, IncoreTileOps |
| Produced | SplitIncoreOrch, IncoreTileOps |
| Invalidated | — |

## 关键组件

| 组件 | 作用 |
| ---- | ---- |
| `IterArgReuseOptimizer` | 模式 1 — 合并 Out 参数到 In 参数以复用循环携带缓冲区 |
| `AssembleParentStridesOptimizer` | 模式 2 — 通过 TensorView 附加父张量步长 |
| `SliceInputStridesOptimizer` | 模式 4 — 通过 TensorView 为切片输入的 In 参数附加父张量步长 |
| `AssembleLoopRewriter` | 模式 3 — 将 tile.assemble 循环重写为 tile.store 循环 |
| `window_externalization::ApplyWindowExternalization` | 模式 5 模块 — 将 eligible 的局部 Out 写和 eligible In-window consumer 改写为显式 callsite slice |
| `BuildOutParamReturnMappings` | 共享辅助函数 — 通过 tile.store 映射 Out 参数到返回索引 |
| `ComputeRowMajorStrides` | 共享辅助函数 — 从形状计算行主序步长 |

## 作用范围

| 函数类型 | 操作 |
| -------- | ---- |
| InCore / outlined non-builtin callee | 参数/函数体重写（模式 1、3、4、5） |
| Orchestration / Opaque | 调用点重写（模式 1、2、5） |
| Group | 不变 |
