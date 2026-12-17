---
hide:
  - footer
---

# JIT 特化与解析

同一个 `add`，今天传 128 行，明天传 64 行。源码里的 `pl.Tensor` 没写行数，编译器从哪儿知道该处理多少数据？

把下面的代码接在[第一个加法](../entry-points.md#pljit)后面。这里只用到 `add` 的定义。可以先把原例中的编译和执行部分注释掉。

```python
import torch

for rows in (128, 64):
    a = torch.full((rows, 128), 2.0, dtype=torch.float32)
    b = torch.full_like(a, 3.0)
    out = torch.zeros_like(a)
    program = add.specialize(a, b, out)
    print(program.as_python())
```

对照打印出来的函数签名。第一次三个张量都是 128 × 128，第二次都是 64 × 128，元素类型仍然是 FP32。函数里还是同一个加法。**特化就是拿这一次调用提供的信息，补齐程序里留空的部分。** 如果只是把元素值从 2 换成 7，签名不会变。若行数已用 [`pl.dynamic`](dsl-basics.md) 标注，特化会保留这个符号。

`specialize` 到此为止。它不运行优化 Pass，也不读写已编译程序的缓存。要看优化效果，调用 `add.lower(...)`。要接管后续编译，把 `add.specialize(...)` 得到的程序交给 `ir.compile`，否则可能把同一套 Pass 跑两遍。具体流程见 [JIT 入口](../../../../python/pypto/jit/decorator.py)和[编译入口参考](../../dev/08-entry-points.md)。

## AST 解析

再看这一行，左边的 `[:]` 删掉会发生什么？先用 Python 自带的 `ast` 模块看看两种写法在语法上差在哪。

```python
import ast

for line in ("out[:] = pl.add(a, b)", "out = pl.add(a, b)"):
    stmt = ast.parse(line).body[0]
    print(type(stmt.targets[0]).__name__, type(stmt.value).__name__)
```

第一行打印 `Subscript Call`，第二行打印 `Name Call`。右边都是一次调用。左边一个指定写入位置，另一个给名字赋值。后者单靠赋值无法保证结果写回调用者给的缓冲区。

AST 是 Python 的抽象语法树。它看得出有一次函数调用，却不知道 `a` 和 `b` 是张量还是片上的 Tile。PyPTO 的[解析器](../../../../python/pypto/language/parser/ast_parser.py)从参数标注和当前作用域中查到类型，解析调用和赋值，再把操作写进 IR。若错误指向某个变量未定义，先看这个名字在使用前是否已赋值，包括 `if` 的两个分支。这个阶段还没有分配片上地址。[解析流程详解](../../dev/ir/07-parser.md)

## IR Builder

写编译器测试时，有时只想造出一条赋值，检查后面的 Pass 怎么处理它。可以直接使用解析器内部也在用的 `IRBuilder`。为了看清节点，这里把张量加法缩小成两个整数相加。

```python
from pypto import DataType, ir

ib = ir.IRBuilder()
i64 = ir.ScalarType(DataType.INT64)
with ib.function("sum_two") as f:
    x = f.param("x", i64)
    y = f.param("y", i64)
    f.return_type(i64)
    total = ib.var("total", i64)
    ib.assign(total, ir.Add(x, y, DataType.INT64, ir.Span.unknown()))
    ib.return_stmt(total)

fn = f.get_result()
print(fn.name)  # sum_two
```

`f.param` 定义两个输入。`ir.Add` 只描述“把哪两个值相加”，`ib.assign` 才把这条赋值放进函数体。`f.return_type` 声明返回类型，`ib.return_stmt` 指定实际返回的值。退出 `with` 后，`get_result()` 才能取出完整函数。

这里得到的是一份函数描述。想验证 `2 + 3 = 5`，还需要执行计算。想验证“第一条语句把加法结果赋给 `total`”，现在就能[展开函数体](ir-structure.md#stmt-语句)。更多写法见 [Builder 接口](../../dev/ir/06-builder.md)和 [Python 实现](../../../../python/pypto/ir/builder.py)。

---

[上一页 IR · 中间表示](ir.md) · [架构图](../../index.md) · [下一页 程序结构](ir-structure.md)
