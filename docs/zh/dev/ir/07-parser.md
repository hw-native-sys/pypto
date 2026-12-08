# DSL 函数的 IR 解析器 (Parser)

## 概述

IR 解析器 (Parser) 使用装饰器（`@pl.function`、`@pl.program`）将 Python DSL 代码转换为 PyPTO 中间表示 (IR)。它强制执行静态单赋值 (SSA) 属性 (Property)、跟踪源码位置，并支持嵌套控制流。

**关键组件**：装饰器 → AST 解析器 → IR 构建器 (Builder) → 作用域管理器 (SSA) → ir.Function

参见 [IR 构建器](06-builder.md) 了解手动 IR 构建，以及 [Python IR 语法](../language/00-python_syntax.md) 了解完整语法。

## 实现结构

`ASTParser` 仍是函数解析、语句/表达式分派和变量绑定的入口，通过组合专用解析器拆分职责，不使用解析混入类（Mixin）。

| 模块 | 职责 |
| ---- | ---- |
| `control_flow_parser.py` | 循环、条件分支、yield、break 和 continue |
| `scope_parser.py` | 作用域指令、SPMD 和 split-AIV 展开，复用公共作用域生成逻辑 |
| `call_parser.py` | 内核、外部和内联调用；submit 结果绑定 |
| `op_parser.py` | 算子调用、分布式操作和缓冲区元数据 |
| `subscript_parser.py` | Tensor/Tile 索引、切片和下标赋值 |
| `attr_parser.py` | 函数和调用属性解析 |
| `dispatch_semantics.py` | TaskId 生产者、依赖和调度谓词 |
| `source_comments.py` | 注释附着与块边界处理 |
| `region_context.py` | 活跃作用域、split 和手动区域状态 |
| `parser_state.py` | 共享服务、递归回调和状态契约 |
| `syntax_helpers.py` | 共享语法识别 |
| `type_semantics.py` | 共享类型/形状辅助函数在解析侧的拼写，实现位于 `pypto.language.typing.type_utils` |

组件接收显式依赖和少量递归回调，不持有整个 `ASTParser`。每个解析器共享同一个构建器、作用域管理器、求值器、类型解析器和源码位置跟踪器。内联展开临时修改现有求值器和源码跟踪器，因此索引、算子和嵌套语句始终使用一致的闭包和源码坐标。

函数元数据、控制流状态和内联状态分别管理。程序级缓冲区元数据保留装饰器传入的对象身份。调用和作用域共享同一个 `DispatchSemantics` 实例，以统一追踪 TaskId 生产者和绑定代次。

## 用法

### 基本函数

```python
import pypto
import pypto.language as pl

@pl.function
def simple_add(
    x: pl.Tensor[[64, 128], pl.FP16],
    y: pl.Tensor[[64, 128], pl.FP16],
) -> pl.Tensor[[64, 128], pl.FP16]:
    result: pl.Tensor[[64, 128], pl.FP16] = pl.add(x, y)
    return result

# simple_add is now an ir.Function object
assert isinstance(simple_add, pypto.ir.Function)
```

### 类型 (Type) 标注

赋值和算子参数支持 `math.nan`、`math.inf`、`-math.inf` 等 Python 数值模块属性。
在外层 Python 作用域导入 `math` 即可，也支持导入别名。
使用 `pl.const(math.nan, pl.FP32)`（或 `pl.FP16` / `pl.BF16`）显式指定类型。
未使用 `pl.const` 时，类型规则与其他 Python 浮点常量相同。
`pl.const` 要求编译期数值，不能用于转换运行时标量变量。
`@pl.jit` 同样解析 `math.nan` 和 `math.inf`（包括模块别名），在特化源码中
保留它们的位模式，并将其值纳入缓存键。
算子的直接参数保留 Python 数值语义：FP16 张量与 `math.inf` 相加时，标量推导为
FP16，`pl.full` 也可将它用作填充值。打印的 IR 对非有限操作数显式使用
`pl.const`，以保留已有类型。数值属性求值会拒绝复合基表达式中的运行时引用，
例如 `(x + 1.0).real`，避免用闭包中的同名值替代运行时 `x`。
算子参数仍支持张量和 Tile 的类型属性，例如 `pl.cast(x, y.dtype)`：
它们直接从 IR 类型元数据解析，无需进行 Python 求值。

所有参数和局部变量需要类型标注：

```python
x: pl.Tensor[[64, 128], pl.FP16]  # Recommended subscript syntax
x: pl.Tensor((64, 128), pl.FP16)  # Legacy call syntax (also accepted)
```

两种语法等价；打印器始终输出下标记法。

### 带迭代参数的 For 循环

使用 `pl.range()` 和元组解包实现循环携带值（iter_args）：

```python
for i, (sum_val,) in pl.range(10, init_values=(sum_init,)):
    new_sum: pl.Tensor[[1], pl.INT32] = pl.add(sum_val, i)
    sum_out = pl.yield_(new_sum)  # Use pl.yield_ (not yield)
```

**语法**：`loop_var, (iter_arg1, ...)` - iter_args 的数量必须与 init_values 匹配。

`pl.unroll()` 也接受这一显式语法，用于保留打印/解析往返中的过渡 SSA IR。
循环仍为 `ForKind.Unroll`，不会变成顺序循环或被展开。`UnrollLoops` 要求
非 SSA 输入，因此可执行内核仍应使用普通赋值，并先展开循环再转换 SSA。

### Yield 与 If 语句 (Statement)

使用 `pl.yield_()` 从嵌套作用域返回值：

```python
# Single/multiple value yield
result = pl.yield_(expr)
v1, v2, v3 = pl.yield_(expr1, expr2, expr3)

# If statements create phi nodes
if x > 0:
    positive: pl.Tensor[[64], pl.FP32] = pl.mul(x, 2.0)
    result = pl.yield_(positive)
else:
    negative: pl.Tensor[[64], pl.FP32] = pl.mul(x, -1.0)
    result = pl.yield_(negative)
```

## 基于文本的解析

从字符串或文件解析 DSL 代码，用于动态代码生成：

| 函数 | 用途 | 示例 |
| ---- | ---- | ---- |
| `pl.parse(code)` | 从字符串解析（自动检测函数/程序） | `result = pl.parse("@pl.function\ndef f(x): ...")` |
| `pl.loads(path)` | 从文件加载（自动检测函数/程序） | `result = pl.loads('kernel.py')` |

**特性**：

- **自动检测**：自动检测代码是否包含 `@pl.function` 或 `@pl.program`
- 根据检测结果返回 `ir.Function` 或 `ir.Program`
- 每次解析仅限单个函数/程序（否则抛出 `ValueError`）
- 生成与装饰器相同的 `ir.Function`/`ir.Program` 对象
- 参见[调试指南](../../user/tools/00-debugging.md)中的文本往返说明。

**已弃用的别名**（仍然支持）：

- `pl.parse_program(code)` → 请改用 `pl.parse(code)`
- `pl.loads_program(path)` → 请改用 `pl.loads(path)`

## 内部 IR 文本形式

文本解析直接从 AST 读取类型注解，不先把注解作为 Python 表达式执行。
因此，即使 DSL 的运行时 wrapper 没有相应的 Python 运算符，符号 shape 表达式
仍可解析。打印后的 shape 中，带类型的常量叶子会重建算术、幂、按位及移位节点，
不进行常量折叠。普通用户常量表达式仍可折叠；重建 IR 的化简由独立 pass 负责。

Shape 维度也通过表达式解析器恢复私有 `pl._dump.call(...)` 快照，保留记录的
结果类型、操作数绑定及元数据。这些调用必须返回整数或 INDEX 标量。当
`tensor.dim` 的操作数携带存储信息时，可以使用这种形式，并保留未折叠的读取。

嵌套 `pl.Tuple[...]` 表示递归的元组值类型。内置 `tuple[...]` 返回注解仍表示
函数结果列表；嵌套结果列表不是元组值类型，仍会被拒绝。

打印器还使用私有 `pl._dump` 表示。它们是序列化语法，不是新的 kernel 编写 API：

| 打印形式 | 重建的 IR |
| -------- | --------- |
| `pl._dump.logical_xor(x, y)` | BOOL `Xor`；`x ^ y` 则表示整数 `BitXor` |
| `pl.const(pl._dump.float64("7ff0000000000000"), pl.FP32)` | 带显式 dtype 的正无穷 |
| `pl._dump.WindowBuffer`, `pl._dump.Unknown` | 内部无字段类型标记 |

`pl.Ptr` 继续表示 `PtrType`，包括签名中的使用。内部 marker 的 round-trip
不代表任意内部签名都可降低为可执行 kernel。Unknown 仍是类型推断占位符；
void 值类型和非 BOOL 的逻辑 XOR 操作数并未因此合法化。

非有限 `ConstFloat` 使用 16 位十六进制字符编码其存储的 IEEE 754 binary64 值，
与声明的 dtype 无关。NaN 的符号和 payload 均保留。结构比较将位模式相同的 NaN
视为相等，不同位模式视为不等；这是结构同一性，不是 IEEE 运行时比较。
有限值、无穷的符号、dtype 检查及既有的正负零相等语义保持不变。

## SSA 属性

解析器强制执行 SSA：

**单次赋值**：每个变量在每个作用域中只赋值一次

```python
# ✓ Valid
y: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)

# ✗ Invalid - SSA violation
y: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
y = pl.mul(x, 2.0)  # Error: y already defined
```

**作用域隔离**：内部作用域的变量必须通过 yield 传出

```python
# ✗ Invalid - temp not yielded
for i, (sum_val,) in pl.range(10, init_values=(x,)):
    temp: pl.Tensor[[64], pl.FP32] = pl.add(sum_val, i)
return temp  # Error: temp not in outer scope

# ✓ Valid - explicit yield
for i, (sum_val,) in pl.range(10, init_values=(x,)):
    temp: pl.Tensor[[64], pl.FP32] = pl.add(sum_val, i)
    result = pl.yield_(temp)
return result  # OK
```

**迭代参数**：通过 phi 节点在每次迭代中创建新的 SSA 值。

## Span 跟踪与操作

**Span 跟踪**：保留源码位置以提供更好的错误消息

- 每个 IR 节点包含带有文件名、行/列范围的 `Span`
- 支持调试、错误报告和源码到 IR 的映射

**坐标转换 (coordinate conversion)**（`span_tracker.ast_column_to_span_column`）：
`ast` 节点与 `ir.Span` 使用不同的列约定，因此解析器在边界处完成转换：

| 维度 | `ast` 节点 | `ir.Span` |
| ---- | ---------- | --------- |
| 行 | 从 1 开始（`lineno`） | 从 1 开始（`begin_line`） |
| 列 | 从 **0** 开始（`col_offset`） | 从 **1** 开始（`begin_column`） |
| 列单位 | UTF-8 **字节** | **字符** |

CPython 在把内部 `col_offset` 转换为对外报告的 `SyntaxError.offset` 时做的是同样的偏移。
两个方面都很重要：`+1` 使位于行首的节点不落入 `Span::is_valid()` 拒绝的 `column <= 0`
区间；字节到字符的转换则保证在包含非 ASCII 文本的行上，列仍然指向对应的 token。
逆向转换只在消费侧发生一次 —— 位于 `ErrorRenderer._caret_index`，在任何列被用于索引
源码行之前。

**源码映射溯源 (source-map provenance)**（`pl.parse(code, source_map=...)`）：当 `code`
是从其他源码*生成*的 —— 例如 `@pl.jit` 通过 `ast.unparse` 将 kernel 重新生成为
`@pl.program` 字符串 —— 一个 `generated_line → (orig_file, orig_line, orig_col)`
映射会把每个 Span 重映射回用户真实的 `.py`。借助它，解析错误与编译/Pass 错误都会指向
原始文件（例如 `--> kernel.py:8:13`），而非匿名的 `<string>`；错误渲染器也会通过
`linecache` 从该真实文件读取代码片段。映射为**语句粒度**：跨多行的用户语句解析到其起始行，
而*合成语句*（循环桥接赋值、展开的 `M, N = a.shape`、被剥离的 `bind_dynamic`）没有原始行，
保留生成坐标。`@pl.jit` 在 `Specializer.source_map` 中构建该映射；默认值（`None`）对普通解析
是无操作。参见 issue #1612。

**支持的操作**：

| 分类 | 示例 |
| ---- | ---- |
| **张量操作** | `pl.{add, mul, sub, div, matmul, cast, slice, ...}` |
| **二元表达式 (Expression)** | `a + b`, `a - b`, `a * b`, `a / b`, `i == 0`, `x < 10` |
| **字面量** | `42` → `ConstInt`（INDEX），`pl.const(42, pl.INT64)` → 带类型的 `ConstInt`，`3.14` → `ConstFloat` |

参见 [Python IR 语法](../language/00-python_syntax.md) 获取完整操作列表。

## 完整示例

嵌套控制流示例：

```python
@pl.function
def flash_attn_simplified(
    q: pl.Tensor[[64, 128], pl.FP16],
    k: pl.Tensor[[1024, 128], pl.FP16],
) -> pl.Tensor[[64, 128], pl.FP32]:
    attn_init: pl.Tensor[[64, 128], pl.FP32] = pl.create_tensor([64, 128], dtype=pl.FP32)

    for i, (attn,) in pl.range(16, init_values=(attn_init,)):
        k_block: pl.Tensor[[64, 128], pl.FP16] = pl.slice(k, [64, 128], [i * 64, 0])
        scores: pl.Tensor[[64, 128], pl.FP16] = pl.matmul(q, k_block, b_trans=True)

        if i == 0:
            new_attn: pl.Tensor[[64, 128], pl.FP32] = pl.cast(scores, target_type=pl.FP32)
            result = pl.yield_(new_attn)
        else:
            updated: pl.Tensor[[64, 128], pl.FP32] = pl.add(attn, scores)
            result = pl.yield_(updated)

        final = pl.yield_(result)

    return final
```

## 使用 @pl.program 的多函数程序

定义包含多个可相互调用的函数的程序：

```python
@pl.program
class MathOps:
    @pl.function
    def square(self, x: pl.Tensor[[1], pl.INT32]) -> pl.Tensor[[1], pl.INT32]:
        result: pl.Tensor[[1], pl.INT32] = pl.mul(x, x)
        return result

    @pl.function
    def sum_of_squares(self, a: pl.Tensor[[1], pl.INT32], b: pl.Tensor[[1], pl.INT32]) -> pl.Tensor[[1], pl.INT32]:
        a_squared: pl.Tensor[[1], pl.INT32] = self.square(a)  # Cross-function call
        b_squared: pl.Tensor[[1], pl.INT32] = self.square(b)
        result: pl.Tensor[[1], pl.INT32] = pl.add(a_squared, b_squared)
        return result
```

**关键规则**：

- 使用 `@pl.program` 的基于类的语法
- 方法需要 `self` 参数（自动从 IR 中剥离）
- 跨函数调用使用 `self.method_name()` → 解析为 `GlobalVar` 引用
- 两阶段解析：先收集 `GlobalVar`，再解析函数体（支持前向引用）
- 访问函数：`program.get_function("name")`
- 文本解析：`pl.parse(code)`、`pl.loads(path)`（自动检测程序/函数）
- 打印：`program.as_python(prefix="pl", concise=False)` 生成有效的 `@pl.program` 类；可通过 `prefix` 指定模块别名，传入 `concise=True` 可省略中间类型标注

**示例**：参见 `examples/basics/07_cross_function_calls.py`

## 限制与测试

**当前限制**：

- if 条件中仅支持标量比较（不支持张量）
- `@pl.function` 内不支持嵌套函数定义
- 有限的 Python 子集（函数内不支持类、装饰器）
- 所有作用域输出都需要显式 yield
- 所有变量都需要类型标注

**测试**：运行 `pytest tests/ut/language/parser/` 获取完整的解析器测试。

## 另请参阅

- [Python IR 语法](../language/00-python_syntax.md) - 完整语法规范
- [IR 构建器](06-builder.md) - 手动 IR 构建 API
- [IR 概述](00-overview.md) - 核心 IR 概念
