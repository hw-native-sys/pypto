# IR

[加法示例](../../user/02-quickstart.md)在 `CORE_GROUP` 区域里写了 `out[:] = pl.add(a, b)`。
解析器把这段程序写成中间表示（IR），在 `ir.Program` 里记下计算区域、`a` 和 `b` 的形状与类型，以及求和结果要写到哪里。
用 `print(add.specialize(A, B, out).as_python())` 就能看到[编译变换](../passes/index.md)开始前的程序。

| 页面 | 内容 |
| ---- | ---- |
| [概览](00-overview.md) | 从 Python DSL 到生成 kernel 的编译流水，以及 IR 在其中的位置 |
| [节点层次](01-hierarchy.md) | 所有 IR 节点类型的完整参考，按类别组织 |
| [类型与示例](02-types.md) | 类型系统及其实际用法示例 |
| [结构化比较](03-structural_comparison.md) | 按结构而非指针身份比较 IR 节点 |
| [序列化](04-serialization.md) | 基于 MessagePack 的 `.pto` 序列化 |
| [算子系统](05-operators.md) | 带自动类型推导的类型安全算子定义 |
| [Tensor 与 Tile 算子](05-tensor-tile-ops.md) | 数据算子 API、gather 形式、有效区域与 Tile 布局 |
| [IR Builder](06-builder.md) | 增量构造 IR —— Python 用上下文管理器，C++ 用 Begin/End |
| [IR Parser](07-parser.md) | 通过 `@pl.function` / `@pl.program` 把 Python DSL 转成 IR，以及它强制的 SSA 性质 |
| [参数方向](08-param-directions.md) | `In`/`Out`/`InOut` 如何被推导——各阶段共同读取的注册表声明，以及基于它的四个 pass |
| [多输出算子](09-multi_output_ops.md) | 产生多个值的算子：`TupleType` 结果、为什么目的地绝不作为参数，以及注册表强制的规则 |
| [算子效应](10-operator-effects.md) | Functional 参数访问、写通道及核放置/复制契约 |
| [标量 SIMT IR](11-simt.md) | 无返回值 helper、显式 launch 输出、GM/UB 标量访问及自动资源推导 |
| [块内跨核同步（intra-block synchronization）](12-intra-block-sync.md) | 同一执行块内 AIC/AIV 的事件同步、流水线顺序、核归属及事件资源 |

## 另请参阅

- [Passes](../passes/index.md) —— 运行在该 IR 之上的各种变换。
- [Python IR 语法规范](../language/00-python_syntax.md) —— parser 接受的表层语法。
- [IR 验证器](../passes/99-verifier.md) —— 在 pass 之间检查 IR 合法性的属性验证器。
