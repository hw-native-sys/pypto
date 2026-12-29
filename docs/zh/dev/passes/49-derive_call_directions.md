# DeriveCallDirections Pass

该 pass 先把每个 Group/Spmd wrapper 的有效 `ParamDirection` 物化进其签名，再遍历每个 `Function` body，基于被调用方的 `ParamDirection` 和缓冲区血缘为每个跨函数 `Call` 推导每个参数的 `ArgDirection`，并将解析后的向量写入 `Call.attrs["arg_directions"]`。它**不**触碰 manual scope 的依赖边。

## Overview

PyPTO 采用**两层方向模型**（在 commit `c53dac0d` 引入）：

- `ParamDirection`（`In` / `Out` / `InOut`）位于被调用方 `Function` 上，描述函数签名契约——*"我读/写这个参数。"*
- `ArgDirection`（`Input` / `Output` / `InOut` / `OutputExisting` / `NoDep` / `Scalar`）位于每个 `Call` 站点上，描述运行时任务提交语义——*"这次提交建立这些依赖、使用这种内存所有权模型。"*

两层必须一致但不相同：在 `DeriveCallDirections` 下，被调用方的 `Out` 参数在 call 站点上可能变成 `OutputExisting` 或 `InOut`，取决于是否已有其它 writer 触碰过同一缓冲区。`ArgDirection::Output` 保留给运行时应分配全新输出缓冲区的显式填充 call 站点；本 pass 永不推断它。

`DeriveCallDirections` 就是连接两层的 pass。它遍历每个 `Function` body 中的所有非 builtin `Call`，并将解析后的每参数向量写入 `Call.attrs["arg_directions"]`（保留键 `kAttrArgDirections`，值类型为 `std::vector<ArgDirection>`）。下游消费者——orchestration 代码生成和运行时任务提交层——直接读取 `Call.attrs["arg_directions"]`，而不是从原始参数方向重新计算。

**Submit 被保留，而非降级。** 任务发射——`pl.manual_scope` 内的 `pl.submit(...)`，或被捕获的 auto-scope 派发（`with pl.at(...) as tid:` / `with pl.spmd(...) as tid:`）——是 `ir.Submit`，与 `Call` 同级的一种 kind。`DeriveCallDirections` 为该 `Submit` 推导 `arg_directions`（通过仅用于检查实参的临时 `SubmitToCallView`），并把结果重新附加到一个**全新的 `Submit`** 上，保留其类型化的 `deps_` 字段以及 TASK_ID 增广的 `Tuple[<outputs>..., Scalar[TASK_ID]]` 返回形状（pass-submit-awareness.md 规则 3）。若在此把 `Submit → Call` 降级，会得到一个携带其 callee 从未声明的 Tuple 类型的普通 `Call`——一个无法通过 print → reparse 的非法节点。下游消费者（orchestration codegen、`ExpandManualPhaseFence`、`CollectCommGroups`、`CallDirectionsResolved` verifier）在需要 Call 形态视图时通过 `SubmitToCallView` 转接。

**Manual scope 的依赖边属于独立层。** 一个 `Submit` 在其一等的 `deps_` 字段中携带 `deps=[...]` 边。attrs 编码——`Call.attrs["manual_dep_edges"]`（一个 `vector<VarPtr>`，元素为 `Scalar[TASK_ID]` / `Array[N, TASK_ID]`）——只存在于临时的 `SubmitToCallView` 内部：该 view 为需要 Call 形态的消费者从 `deps_` 合成此 attr；IR 中的普通跨函数 `Call` 永远不携带它（由 ManualDepsOnSubmitOnly 结构性属性校验）。`DeriveCallDirections` 只读写 `arg_directions`；后续 `ExpandManualPhaseFence` pass 可能把某个消费者的完整 TaskId 数组依赖改写为 dummy-barrier TaskId（并保留消费者的 kind：`Submit` 仍是 `Submit`）。

**何时使用**：在 tile pipeline 稳定后运行（要求 `SplitIncoreOrch`），并在任何观察 `Call.attrs["arg_directions"]` 的消费者之前。在 `Default` 策略中它位于 `FuseCreateAssembleToSlice` 与最后一次 `Simplify` 之间。

方向分析将 HOST Tensor 数组视为 Tensor 实参。元素选取保守地与整个数组建立别名。
只读绑定不能传给 CHIP 的可写参数。首次写入已有输出使用 `OutputExisting`。
存在前序写入者或外层声明为 `InOut` 时，调用点提升为 `InOut`。
该规则同样适用于 HOST SPMD 包装函数转发的元素。

单个 CHIP 调用和 HOST SPMD 组首次以 `OutputExisting` 写入时都保留原有签名。
写入提升为 `InOut` 后，派发使用与之匹配的签名，复用同一组二进制。变体键只计算
张量槽位。SubWorker 同样接收提升后的标签，仍使用原有 Python 回调。这样 Simpler
就能在三种派发路径之间按前序写入关系安排覆写顺序。Simpler 要求提升为 `InOut`
的参数具有读写权限。外部只写缓冲区仅适用于仍保留纯输出标签的写入。
`NoDep` 在传入声明方向的同时设置 `no_dep=True`，保留显式任务依赖。

## Properties

| Required | Produced | Invalidated |
| -------- | -------- | ----------- |
| `SplitIncoreOrch` | `CallDirectionsResolved` | — |

`CallDirectionsResolved` property 由已注册的 `CallDirectionsResolved` property verifier 校验（工厂 `CreateCallDirectionsResolvedPropertyVerifier()` 位于 `src/ir/verifier/verify_call_directions.cpp`），因此流水线在本 pass 运行后会自动检查所产生的 `arg_directions` 的完整性——不存在单独的 verify pass。参见 [Verifier](99-verifier.md)。

## API

| C++ | Python | Level |
| --- | ------ | ----- |
| `pass::DeriveCallDirections()` | `passes.derive_call_directions()` | Program-level |

**工厂函数**：

```cpp
Pass DeriveCallDirections();
```

**Python 用法**：

```python
from pypto.pypto_core import passes

derive_pass = passes.derive_call_directions()
program_with_dirs = derive_pass(program)
```

## Algorithm

该 pass 是一个 `ProgramPass`。它先在全 program 范围内改写 Group/Spmd wrapper 的签名（阶段 0），再对每个 `Function` body 运行三个子阶段。

### 0. Wrapper 方向物化（materialization）

解析 wrapper 前，此 pass 将 `SimtLaunchStmt` 的 GM 写入追溯到外层核函数参数，
并将相应参数提升为 InOut。SIMT 结果保留可写实参的 Tensor 根标识，返回值规范化
也保留该关系。Call 和 Submit 调用点随后使用相同的普通方向及依赖规则。
SIMT launch 也计入后续调用的先前写入者。没有 SIMT launch 的函数跳过此
Functional IR 分析，包括已经 lowering 的 Buffer 核函数。

Group/Spmd wrapper 把自己的形参 1:1 转发给内层 kernel 调用，但它自身的 `param_directions_` 对被内层 kernel 写入的形参仍可能标记为 `In`——scope outliner 只根据它抽取出的 body 推断方向，而后续 pass（`ExpandMixedKernel`、`SplitVectorKernel`）在围绕新拆分出的 callee 重建 wrapper body 时并不会回头修正签名。

`MaterializeWrapperDirections` 对整个 program 调用一次 `ComputeWrapperEffectiveDirections`（`include/pypto/ir/transforms/utils/wrapper_call_utils.h`），再把每个结果写回 `Function::param_directions_`。对每个 wrapper，该辅助函数遍历其内层调用，用 `Var` 指针身份把每个实参匹配回 wrapper 形参，再按格 `InOut` > `Out` > `In` 归并内层 callee 的方向。归并从每个 wrapper 的声明方向起算且只会提升，因此绝不会削弱一个已声明的写者。嵌套乃至**相互递归**的 wrapper 通过对该单调传递函数在工作表上迭代求**最小不动点**来解决——因此结果不依赖 wrapper 的访问顺序（`A → B → A` 无论先从哪个起算都收敛到同一结果）。每个 wrapper body 只被遍历一次，且每次提升只让一个形参在格上上升一步，故循环次数被 wrapper 形参总数的两倍所界。

每个 wrapper 都基于**阶段 0 之前的 program 快照**求解，因此结果不依赖函数 map 的遍历顺序。

这确立了一条不变量：**`callee->param_directions_` 是所有 callee 种类的唯一真相源**。下面三个子阶段，以及 `AutoDeriveTaskDependencies`、`CallDirectionsResolved` 验证器和 orchestration codegen，都直接读该字段而不再重算有效方向——这正是让 codegen 保持严格 1-to-1 翻译的关键。验证器会在它检查的每个 program 上重新校验该不变量。

收集缓冲区根之前，pass 会同步更新方向提升后的签名与各调用点。它会重排张量实参、
更新 `no_dep` 索引，并保持调用方看到的逻辑结果顺序，即使多个输出同型也能正确处理。
拆分出的 AIC 和 AIV 共用同一份按位置传递的实参，因此向量侧的方向提升也可能改变
矩阵侧只读张量的位置。

对于按位置传参的混合 Group，即使 Group 签名不变，两个成员也必须接受同一张量顺序。
外部内核保留固定顺序。若方向约束冲突，编译器会报错。

pass 逐元素追踪打包元组的来源。展开已确认的写回值时，直接返回对应参数。
若包装函数直接返回的调用增加了写回值，该调用只执行一次，随后按原逻辑位置选取结果。

### 1. 缓冲区根收集

`BufferRootCollector`（定义于 `include/pypto/ir/transforms/utils/buffer_root_collector.h`）遍历函数 body，将每个 `Var*` 映射到拥有其底层缓冲区的 `Var*`，并通过赋值、循环和 call 输出传播根标识。该 pass 还从函数的形参构建 `param_vars` 集合，用于快速判断 *"根是否落在某个函数形参上？"*。

### 2. 先前 writer 分析

`PriorWriterCollector` 按语句顺序遍历函数，对存储根已知的 Call 和 Submit 记录首写证明。`IfStmt` 的各分支共享进入时的不可变写入快照，合流时归并各分支可能发生的写入。循环的可能写入计入外层作用域，顺序循环通过 R-seq 保留跨迭代的写入顺序。

精确分析的工作量上限按函数的候选节点数和快照深度计算。达到上限后，后续对已知根的写入缺少首写证明。R-prior 用 `InOut` 保留这些调用的写入顺序，因此实际运行中的首个写入也可能使用 `InOut`。

### 3. 方向重写

`CallDirectionMutator` 遍历每个非 builtin `Call`，直接读取 callee 的 `param_directions_`——由于阶段 0 已物化 Group/Spmd wrapper，该字段对所有 callee 种类都是正确的。`sequential_depth_` 计数器在非 `Parallel` 的 `For` 和 `While` 上递增，驱动下面的 *R-seq* 提升。

对每个位置参数，mutator 按下表挑选方向。被调用方的 `Out` 依次尝试三条提升规则——R-seq → R-prior → R-enclosing；都不触发时保持 `OutputExisting`：

| 被调用方 `ParamDirection` | 实参 | `sequential_depth > 0`？ | 有首写证明？ | 所根植的外层参数为 `InOut`？ | 结果 |
| ------------------------- | ---- | ------------------------ | ------------ | ---------------------------- | ---- |
| any | 非 tensor | — | — | — | `Scalar` |
| `In` | tensor | — | — | — | `Input` |
| `InOut` | tensor | — | — | — | `InOut` |
| `Out` | tensor | 是 (R-seq) | — | — | `InOut` |
| `Out` | 存储根有歧义的 tensor | 否 | — | — | `InOut` |
| `Out` | 存储根已知的 tensor | 否 | 缺少 (R-prior) | — | `InOut` |
| `Out` | 存储根已知的 tensor | 否 | 是 | 是 (R-enclosing) | `InOut` |
| `Out` | tensor | 否 | 是或未记录存储根 | 否 | `OutputExisting` |

**R-seq** 在顺序循环内保持跨迭代的 write-after-write 链：只要被调用方的 `Out` 处于任意顺序祖先之下，就**无条件**提升为 `InOut`。早期曾有一个"变 offset store 视为不相交"的例外——当被调用方的 `tile.store` offset 依赖某个参数时，把这类调用保留为 `OutputExisting`——该例外已被移除：要 sound 地证明跨迭代写入互不相交，需要一套真正的依赖分析（仿射 offset 抽取、步长与 tile extent 对比、offset 单射性、跨过程组合），而它当时用的廉价语法检查可能悄悄丢掉真实的 WAW 边。**R-prior** 在已知存储根缺少首写证明时，保留写入顺序。**R-enclosing** 当实参根植的外层函数参数被显式声明为 `pl.InOut` 时，遵从该声明。

预填充的 `Call.attrs["arg_directions"]` 被视作权威并保持不动（某些方向如 `NoDep` 无法从结构上推导）。`Call` / `Submit` 构造函数的 `ValidateArgDirectionsAttr` 仅在向量非空时强制 arity。`CallDirectionsResolved` verifier 要求**带实参**的每个 call-like 节点都有已填充的 `arg_directions` 向量；零实参的派发（例如 callee 不接收任何位置 tensor 实参的 `pl.submit(self.kernel)`）的空向量是合法的，会被接受。

**幂等性**：mutator 跳过任何已带 `attrs["arg_directions"]`（`HasArgDirections()`）的 call，因此第二次运行不会改动已解析的 call。两次运行该 pass 因而产生结构上完全相同的 IR（由 `TestDeriveIdempotent::test_idempotent` 回归测试）。

## Example

在顶层连续两次写同一本地分配缓冲区的 call。第一次是唯一的 writer 单元，保持 `OutputExisting`；第二次命中 R-prior，被提升为 `InOut`，使运行时保持对 `local` 的跨 call WAW 依赖。

### Before

```python
@pl.program
class Prog:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        x: pl.Tensor[[64], pl.FP32],
        out: pl.Out[pl.Tensor[[64], pl.FP32]],
    ) -> pl.Tensor[[64], pl.FP32]:
        t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
        ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
        return ret

    @pl.function
    def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
        local = self.kernel(x, local)   # arg_directions = []  (pre-pass)
        local = self.kernel(x, local)   # arg_directions = []  (pre-pass)
        return local
```

### After

```python
# Same IR shape; only Call.attrs["arg_directions"] changes:
local = self.kernel(x, local)   # arg_directions = [Input, OutputExisting]
local = self.kernel(x, local)   # arg_directions = [Input, InOut]
```

`kernel` 被调用方为参数 `out` 声明 `Out`。因为 `local` 是本地分配的（根落在 `pl.create_tensor` 而非 `main` 形参上），第一次 call 得到 `OutputExisting`（无顺序祖先、无先前 writer 单元），第二次在同一作用域内看到先前 writer 而被提升为 `InOut`。

## Implementation

**头文件**：`include/pypto/ir/transforms/passes.h`

```cpp
Pass DeriveCallDirections();
```

**Properties**：`include/pypto/ir/transforms/pass_properties.h`

```cpp
inline const PassProperties kDeriveCallDirectionsProperties{
    .required = {IRProperty::SplitIncoreOrch},
    .produced = {IRProperty::CallDirectionsResolved}};
```

**实现**：`src/ir/transforms/derive_call_directions_pass.cpp`

- `MaterializeWrapperDirections` —— 阶段 0：把 Group/Spmd 的有效方向写回 `Function::param_directions_`
- `PriorWriterCollector` —— 基于共享分支快照的有界首写分析
- `CallDirectionMutator` —— `IRMutator`，用解析后的 `arg_directions` 向量重写每个非 builtin `Call`
- 复用 `include/pypto/ir/transforms/utils/wrapper_call_utils.h` 中的 `ComputeWrapperEffectiveDirections`，以及 `include/pypto/ir/transforms/utils/buffer_root_collector.h` 中的 `BufferRootCollector`

**Property verifier**：`src/ir/verifier/verify_call_directions.cpp`（工厂位于 `include/pypto/ir/verifier/verifier.h`）

**Python 绑定**：`python/bindings/modules/passes.cpp`

```cpp
passes.def("derive_call_directions", &pass::DeriveCallDirections,
           "Derive Call attrs['arg_directions'] from callee param directions and buffer lineage.");
```

**Type stub**：`python/pypto/pypto_core/passes.pyi`

**手写 IR 辅助**：`python/pypto/ir/directions.py`（`make_call`、小写别名）—— 供测试和手工构建的 IR 片段在 pass 运行前附加显式方向使用。

**Tests**：`tests/ut/ir/transforms/test_derive_call_directions.py`

所有 transform 测试都采用 Before/After/Expected 模式——推导结果完整写在 `Expected` 程序里，并用 `ir.assert_structural_equal` 比较，绝不通过检查单个 IR 字段来断言。在 `Expected` 中，方向以 `attrs={"arg_directions": [pl.adir.<name>, ...]}` 呈现；`pl.no_dep` 标记以配套的 `"arg_direction_overrides": [<index>, ...]` 呈现；phase 0 的 wrapper 方向固化则体现为 wrapper 自身参数上的 `pl.Out` / `pl.InOut`。

- `TestDeriveDirectionMatrix` —— 对 (callee_dir, origin) → ArgDirection 映射表的每个单元各一个测试，包括 R-seq（`pl.range`、`while`）、R-prior（顶层 + 分支 / 顶层之后的 parallel）和 R-enclosing 边界情形
- `TestDeriveIdempotent` —— 两次运行该 pass 得到结构相等的 IR
- `TestDerivePreservesExplicit` —— 预填充的 `arg_directions` 不被覆盖
- `TestDeriveSubmit` / `TestDeriveSpmdSubmit` —— `Submit` 类型、`deps_` 和 SPMD launch spec 均被保留；方向只对调用方提供的 args 前缀推导
- `TestNoDepOverride` —— `pl.no_dep(arg)` 用 `NoDep` 覆盖被标记槽位上推导出的方向（在 callee 的 `In`、`Out`、`InOut` 参数上均合法）
- `TestMaterializeWrapperDirections` —— phase 0 将 Group/Spmd 的有效方向写回签名，涵盖嵌套链、不降级以及互递归不动点等情形
- `TestVerifyPositive` / `TestVerifyNegative` / `TestVerifyWrapperDirections` —— `CallDirectionsResolved` property verifier 接受该 pass 的输出，并拒绝格式错误的 `arg_directions` 赋值和陈旧的 wrapper 签名
