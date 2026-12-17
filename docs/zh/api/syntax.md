# DSL 语法速查

第一次写算子？先看[程序入口与语法](../user/entry-points.md)，用同一个加法例子比较 `@pl.jit` 和 `@pl.program`。

## 函数与数据

[用法与示例](../user/language/01-functions.md)

| 写法 | 功能 |
| ---- | ---- |
| `@pl.jit` | 按参数类型和形状特化芯片级入口。 |
| `@pl.jit.incore` | 定义可由编排器调用的核内计算函数。 |
| `@pl.jit.inline` | 在调用处展开可复用的 DSL 辅助函数。 |
| `@pl.jit.host` | 定义分布式程序的主机端入口。 |
| `@pl.program` | 将显式定义的函数组织为一个程序。 |
| `@pl.function` | 声明带类型标注和函数类别的 DSL 函数。 |
| `pl.func_attr` | 在函数开头声明作用于整个函数的属性。 |
| `@pl.jit.opaque` | 定义可包含循环与显式执行区域的独立辅助函数。 |

## 类型与参数

[用法与示例](../user/language/00-types.md)

| 写法 | 功能 |
| ---- | ---- |
| `pl.Tensor` | 指定张量的形状和元素类型。 |
| `pl.Array` | 定义定长数组，例如收集多个生产任务的 ID。 |
| `pl.Tile` | 描述数据块的形状、类型和所在存储空间。 |
| `pl.Scalar` | 标注标量参数或值。 |
| `pl.Out` | 声明由被调用函数写入的缓冲区。 |
| `pl.InOut` | 声明被调用函数既要读取又要更新的缓冲区。 |
| `pl.dynamic` | 在张量形状中声明符号维度。 |
| `pl.constexpr` | 按编译期参数值特化。 |

## 循环与分支

[用法与示例](../user/language/02-control-flow.md)

| 写法 | 功能 |
| ---- | ---- |
| `pl.range` | 构造顺序循环，适合后一次迭代需要前一次结果的情形。 |
| `pl.parallel` | 将循环标记为可并行；逐块计算时让各迭代写入独立的输出分片。 |
| `pl.unroll` | 在编译期展开循环。边界须为整数字面量，迭代次数最多为 1024。 |
| `pl.pipeline` | 构造软件流水循环，用 stage 指定每组迭代的级数。 |
| `pl.hardware_loop` | 在 `pl.reg_scope()` 内用 `pl.hardware_loop(stop)` 要求编译器生成硬件循环，范围为 `[0, stop)`，步长为 1。示例和限制见[强制硬件循环](../dev/language/01-statements.md#强制硬件循环)。 |
| `pl.while_` | 构造按条件继续执行的循环，可显式携带迭代值。 |
| `pl.cond` | 在 while_ 循环内指定继续迭代的条件。 |
| `pl.yield_` | 从循环体传递下轮迭代值，或从结构化区域传出结果。 |

在编排入口内，下面的代码把计算放到一个核组中。四次迭代的次数在编译期已知，展开后每次加法都使用上一次的结果。若要表达各次迭代可并行，应像分块映射那样为每次迭代提供独立的输入和输出区域。

```python
with pl.at(level=pl.Level.CORE_GROUP):
    total = a
    for i in pl.unroll(4):
        total = pl.add(total, b)
    out[:] = total
```

## 执行作用域与任务

[用法与示例](../user/language/04-scopes.md)

| 写法 | 功能 |
| ---- | ---- |
| `pl.at` | 指定代码区域的执行层级。CORE_GROUP 将其中的计算划为 InCore 区域。 |
| `pl.spmd` | 将同一程序派发给多个 block。循环形式提供当前 block 的编号。 |
| `pl.cluster` | 将共享集群资源、协同调度的 AIC 和 AIV kernel 编组。 |
| `pl.split_aiv` | 将区域划给两个 AIV，用各自的编号选择分片。 |
| `pl.graph` | 标记一段编排逻辑，供支持的运行时记录和重放任务图。 |
| `pl.reg_scope` | 在 Ascend 950 上划出执行 SIMD 寄存器运算的区域。 |
| `pl.simt_scope` | 划出以线程为单位执行 SIMT 运算的区域。 |
| `pl.manual_scope` | 在区域内显式管理任务依赖。 |
| `pl.scope` | 按选定的依赖管理模式组织一组任务。 |
| `pl.submit` | 提交任务并取得任务 ID，供后续任务声明依赖。 |
| `pl.spmd_submit` | 将一个 kernel 派发到多个 block，返回结果和代表整个任务的 ID。 |

## 编译期指令

[用法与示例](../user/language/05-directives.md)

| 写法 | 功能 |
| ---- | ---- |
| `pl.static_assert` | 在解析时检查条件，失败时报告指定消息。 |
| `pl.static_print` | 在解析 DSL 源码时打印待检查的值。 |
| `pl.const` | 构造指定类型的标量常量。 |
