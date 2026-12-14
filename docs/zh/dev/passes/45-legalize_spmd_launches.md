# LegalizeSpmdLaunches

文档编号为 **41**，位于 LowerL2TensorCollectives 之后、
DeriveCallDirections 和 AutoDeriveTaskDependencies 之前。计入实用 pass
NormalizeStmtStructure 后，它是默认流水线的第 **42** 个执行项；
文档编号不计入该实用 pass。

零块 SPMD 计算任务可能触发 AICPU 异常。此 pass 使用 `arith::Analyzer`
证明 `core_num >= 1`，包括纯标量 SSA 绑定、循环范围和外层分支约束。
能证明为正的 launch 保持不变；否则生成 `if core_num > 0`，非正路径跳过
计算任务并保留调用方已有的输出 Tensor。DSL parser 仍拒绝非正字面量。

符号标量绑定保留范围信息而不展开变量名，与后续 Simplify pass 一致。
因此 `remaining > 0` 对 `((remaining + 15) // 16) * 4` 的正数证明
在 Simplify 删除冗余保护后仍可用于 codegen 检查。

带有 `allreduce_core_limit` 的 [CHIP AllReduce](44-lower_l2_tensor_collectives.md#allreduce-launch-width)
调用保留运行时宽度，不生成空分支。跳过任意 rank 都可能导致集合通信死锁，
因此编排代码会在提交前检查宽度，并对超出范围的值报告 `SIMPLER_ERROR_INVALID_ARGS`。

## 输出契约

每个 Tensor Out/InOut 参数都必须具有调用方提供的实参，即使它没有返回或
没有被使用。只有 Out 参数的 kernel 同样受支持。

返回值通过 NormalizeReturnOrder 建立的规范返回形式，按 Var 身份映射到
callee 参数，再映射到调用方实参。多输出、重排返回和 view 分别保留对应关系。
无法映射到现有 Tensor 的逃逸返回值会报错。空路径不会初始化输出内容，
后续 consumer 看到的是 buffer 之前的内容。

没有被使用的元组投影和 Tensor/元组别名不会使 launch 结果逃逸。
此 pass 在判断结果是否需要保留之前清理这些无用绑定。如果没有结果逃逸，
正分支仍执行 launch 以保留写入副作用，空分支则不需要构造返回值。
这也覆盖了 scope outlining 生成的无用嵌套元组，无需改变返回结构或放宽
对活跃返回值的检查。Call、Submit 依赖、TaskId 绑定和 scope metadata 中的
引用仍被保留。即使结果未使用，缺失 Out/InOut 实参也仍会报错。

## SSA 与依赖

概念 IR（实际打印的临时变量名称可能不同）：

```python
if n > 0:
    (a_then, b_then), tid_then = pl.spmd_submit(
        self.kernel, a0, b0, core_num=n, deps=[prior]
    )
    a, b, tid = pl.yield_(a_then, b_then, tid_then)
else:
    tid_empty = pl.system.task_dummy(deps=[prior])
    a, b, tid = pl.yield_(a0, b0, tid_empty)
result, _ = pl.submit(self.consumer, a, b, deps=[tid])
```

IfStmt 在两个分支之外仅定义一次合并结果。Tuple 投影在正分支内展开，
consumer 引用外层结果。生成的 Tensor 结果采用对应调用方 buffer 的类型，
使动态 shape 变量属于调用方而非 callee。即使没有计算任务，dummy task 仍保留显式前驱关系。
正分支保留原 launch 的 metadata。

AutoDeriveTaskDependencies 从相同的入口存储历史分别分析两条分支，将 yield
的 TaskId 提升到 If 结果，并保留空路径所需的早期 producer。无法安全提升
局部 producer 时回退到 runtime TensorMap 推导，不导出分支内的依赖变量。
用户 manual scope 继续使用原有显式依赖。

单一 launch 专用的编译器 GM pipe scratch 分配随 launch 移入正分支，
以保持分配大小推导与 dispatch 相邻。用户输出分配保留在 guard 外；
共享编译器 scratch 会报错。Graph 函数内的动态 launch 仍受 Graph 验证限制。

## API 与属性

```python
from pypto import passes
result = passes.legalize_spmd_launches()(program)
```

要求 NoNestedCalls 和 ReturnParamsExplicit；保留 NoNestedCalls，建立
NormalizedStmtStructure。改写每个 Orchestration 函数前后都会验证其 SSA。
此 pass 不要求或重新建立整个 Program 的 SSAForm：InitMemRef 已使该属性
在后期设备 IR 中失效。控制流改写使调用方向、runtime
scope 和循环 carry 分类失效，这些分析必须随后运行。此 pass 具有幂等性，
无需配置开关。遍历和缓存查找的复杂度与 IR 及调用参数总大小呈线性关系。
结果活跃性分析（result liveness）通过绑定边索引和工作列表处理传递的元组
投影/别名链。

Codegen 还会再次进行算术检查；如果遗漏此 pass，或后续 pass 引入了没有正数
保护的 launch，会在代码生成前报错。
