---
hide:
  - footer
---

# 程序结构

“我想找那条加法，应该从哪儿找？”从 `Program` 按名字取函数，沿函数体里的语句往下看，直到找到产生结果的表达式。下面是[上一节 `sum_two`](ir-frontend.md#ir-builder) 的结构示意，省略了类型和源码位置。

```text
Function sum_two(x, y)
└── SeqStmts
    ├── AssignStmt
    │   ├── var    total
    │   └── value  Add(x, y)
    └── ReturnStmt(total)
```

## Program 程序

换回[手写的 `Add128`](../entry-points.md#plprogram)，把下面几行放到类定义之后、`ir.compile` 之前。

```python
print([fn.name for fn in Add128.functions.values()])  # ['main']
main = Add128.get_function("main")
assert main is not None
```

现在只有 `main` 一个函数。`functions` 是一张表，键是全局符号 `GlobalVar`，值是函数本身。已知名字时用 `get_function("main")`，查不到会得到 `None`。所以，调试“找不到核函数”时，先打印函数列表。你手写的是一段 `pl.at` 作用域，核函数可能要等到[提取核函数](pass-lowering.md)之后才出现。

## Function 函数

取到 `main`，先看它接收什么、把结果交给谁，再读函数体。

```python
print(main.func_type)
for param, direction in zip(main.params, main.param_directions):
    print(param.name_hint, direction, param.type)
assert len(main.params) == 3
assert len(main.return_types) == 1
```

这三个参数按顺序对应 `a`、`b`、`out`。`params` 保存变量，`param_directions` 按同样的下标给出读写方向。函数返回一个张量，输出缓冲区仍在第三个参数的位置。`return_types` 只告诉你返回值的类型，无法据此判断该把哪个实参当作输出。这里的 `func_type` 还是 `Opaque`。裸写的 `@pl.function` 尚未区分编排和计算。等 [`OutlineIncoreScopes`](../../../../src/ir/transforms/outline_incore_scopes_pass.cpp) 把核组区域提取出去，`main` 才变为 `Orchestration`，负责安排任务，计算留在新提取的核函数中。

## Stmt 语句

在 `Add128` 里，加法藏在作用域里。为了先看清“语句”这一层，把下面代码接到 [`sum_two` 构造示例](ir-frontend.md#ir-builder)之后。这里的 `fn` 就是 `f.get_result()`。

```python
assert isinstance(fn.body, ir.SeqStmts)
assign, ret = fn.body.stmts
assert isinstance(assign, ir.AssignStmt)
assert isinstance(ret, ir.ReturnStmt)
print(assign.var.name_hint, ret.value[0].name_hint)  # total total
```

`SeqStmts` 把两条语句按顺序放在一起。先给 `total` 赋值，再把它返回。只有一条语句时，函数体可以直接就是那条语句。遍历任意函数时，遇到 `ForStmt` 还要看循环体，遇到 `IfStmt` 要看分支。只扫最外层列表会漏掉嵌套的计算。

## Expr 表达式

沿着赋值语句右侧的 `value` 继续走，才会看到实际做了什么运算。

```python
expr = assign.value
assert isinstance(expr, ir.Add)
print(expr.left.name_hint, expr.right.name_hint)  # x y
```

`x + y` 是一个产生值的表达式，`total = x + y` 是一条使用这个值的语句。把右操作数换成 `x`，语句种类和返回类型都不变，算的却成了 `x + x`。**排查“用了错误的输入”时，要看操作数。**

上面是标量 `ir.Add`。对张量写 `pl.add(a, b)`，会看到算子调用 `ir.Call`，要查 `op.name` 和 `args`。若你找遍了 `ir.Add` 仍没找到张量加法，先确认找的是哪一种节点。完整字段见[层次结构](../../dev/ir/01-hierarchy.md)、[绑定声明](../../../../python/pypto/pypto_core/ir.pyi)和 [Builder 测试](../../../../tests/ut/ir/high_level/test_builder.py)。

---

[上一页 JIT 特化与解析](ir-frontend.md) · [架构图](../../index.md) · [下一页 类型与算子语义](ir-semantics.md)
