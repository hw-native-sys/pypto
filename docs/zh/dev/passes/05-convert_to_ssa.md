# ConvertToSSA Pass

将非 SSA IR 转换为静态单赋值 (SSA) 形式，包含变量重命名、phi 节点和 iter_args。

## 概述

此 Pass 将具有对同一变量多次赋值的中间表示 (IR) 转换为 SSA 形式，使每个变量恰好被赋值一次。它处理以下情况：

- **直线代码**：对同一变量的多次赋值
- **If 语句 (Statement)**：在一个或两个分支中修改的变量
- **For 循环**：在循环体内修改的变量
- **混合 SSA/非 SSA**：保留现有的 SSA 结构，同时转换非 SSA 部分

流水线入口通过 `TypeChecked` 校验结构类型，本 Pass 完成后校验 `SSAForm`。后续的异步句柄校验使用这些 SSA 定义追溯事件和 session 的来源。

**使用时机**：在任何需要 SSA 形式的优化或分析之前运行此 Pass（如 OutlineIncoreScopes、内存优化 Pass）。

## API

| C++ | Python | 级别 |
| --- | ------ | ---- |
| `pass::ConvertToSSA()` | `passes.convert_to_ssa()` | 函数级 |

**工厂函数**：

```cpp
Pass ConvertToSSA();
```

**Python 用法**：

```python
from pypto.pypto_core import passes

ssa_pass = passes.convert_to_ssa()
program_ssa = ssa_pass(program)
```

## 算法

1. **变量重命名**：为每次赋值添加 SSA 后缀（x -> x__ssa_v0, x__ssa_v1, x__ssa_v2）
2. **If 的 Phi 节点**：为在 if 分支中修改的变量添加 phi 节点（return_vars + ControlFlowBody::yield_values_），包括在两个分支中独立定义的变量
3. **循环的 Iter_args**：将循环中修改的变量转换为 iter_args + return_vars 模式，带有 ControlFlowBody::yield_values_
4. **逃逸变量提升**：通过前向使用分析，将首次在循环体内定义但在循环后使用的变量提升为 iter_args + return_vars。显式 yield 操作数视为控制流体末尾的使用，if 语句之后的使用也传递到两个分支，以支持隐式 phi 节点。
5. **作用域跟踪**：跨嵌套作用域跟踪变量定义
6. **跨作用域的 escaping 防护**：`RuntimeScopeStmt`、`SplitAivScopeStmt` 和 `RegScopeStmt` 将作用域出口处的活跃变量传递到作用域体内。在 `InCoreScopeStmt` 等提取边界，`ConvertScope` 将 `future_needs_` 限制为进入作用域时已可见的变量。这可以避免作用域外的引用将作用域内的循环变量提升为初始值未定义的迭代参数。作用域体内首次定义的变量仍然可以在作用域外替换，供 `OutlineIncoreScopes` 等后续 pass 使用。
7. **保留**：保持现有 SSA 构造不变

当张量的新版本改变有效形状时，使用该张量的 tensor 算子根据新的操作数推导结果类型，嵌套调用也遵循此规则。

对于新建的二维 tensor 累加器，matmul 的 yield 有效范围可能小于 `tensor.create` 种子。
验证前，`NarrowTensorMatmulCarries` 在有效范围表达式于循环外可见时，通过
`tensor.set_validshape` 收窄完整种子，并重新推导携带值及其使用处的类型。累加分支也显式
收窄结果到同一范围，`tensor.matmul_acc` 本身的类型推导不变。乘积分支提供有效范围，
不依赖 then/else 顺序，也不会静默合并不同乘积的范围。对于可证明至少执行一次且循环体仅含顺序赋值的循环，
如果循环从不读取携带的初始张量，第一轮便会覆盖它，因此也可以将完整种子收窄至 yield 的有效范围。
循环内定义的范围仍不参与收窄。
Tensor-to-tile 转换仍负责协调最终 Acc 布局和 compact 模式。
收窄完成后，如果分支合流处或循环携带值中经重推导的张量 `valid_shape` 仍不一致，SSA 转换会报错。

**关键变换**：

- `x = 1; x = 2` -> `x__ssa_v0 = 1; x__ssa_v1 = 2`
- 具有分歧赋值的 If -> 在两个分支中添加 return_vars 和 ControlFlowBody::yield_values_
- 具有循环携带依赖的 For 循环 -> 添加 iter_args/return_vars/ControlFlowBody::yield_values_
- 循环逃逸变量 -> 提升为 iter_args，以匹配的 Out 参数作为初始值

## 示例

### 直线代码

**变换前**：

```python
x = 1
y = x + 2
x = 3  # Multiple assignment
z = x + 4
```

**变换后**：

```python
x__ssa_v0 = 1
y = x__ssa_v0 + 2
x__ssa_v1 = 3
z = x__ssa_v1 + 4
```

### If 语句

**变换前**：

```python
x = 1
if condition:
    x = 2  # Modified in then branch
z = x + 3  # Uses x after if
```

**变换后**：

```python
x__ssa_v0 = 1
if condition:
    x__ssa_v1 = 2
    yield (x__ssa_v1,)  # Yield modified variable
else:
    yield (x__ssa_v0,)  # Yield original variable
return_vars = (x__phi_v2,)  # Phi node
z = x__phi_v2 + 3
```

### For 循环

**变换前**：

```python
sum = 0
for i in range(10):
    sum = sum + i  # Loop-carried dependency
```

**变换后**：

```python
sum__ssa_v0 = 0
for i in range(10):
    iter_args = (sum__iter_v1,)
    init_values = (sum__ssa_v0,)
    # Loop body
    sum__ssa_v2 = sum__iter_v1 + i
    yield (sum__ssa_v2,)
return_vars = (sum__rv_v3,)
```

### 循环逃逸变量

**变换前**（变量 `out` 首次在循环内定义，在循环后使用）：

```python
for i in range(4):
    tile_c = tile.add(tile_a, tile_b)
    out = tile.store(tile_c, [offset, 0], c)  # first assignment inside loop
return out  # used after loop
```

**变换后**（提升为 iter_arg + return_var）：

```python
for i in range(4):
    iter_args = (out__iter_v0,)
    init_values = (c__ssa_v0,)  # Out parameter as initial value
    tile_c__ssa_v0 = tile.add(tile_a__ssa_v0, tile_b__ssa_v0)
    out__ssa_v1 = tile.store(tile_c__ssa_v0, [offset__ssa_v0, 0], out__iter_v0)
    yield (out__ssa_v1,)
return_vars = (out__rv_v2,)
return out__rv_v2
```

## 实现

**头文件**：`include/pypto/ir/transforms/passes.h`

```cpp
Pass ConvertToSSA();
```

**实现文件**：`src/ir/transforms/convert_to_ssa_pass.cpp`

- 使用手动语句分派和显式作用域管理
- 维护变量重命名的版本映射
- 插入 ControlFlowBody::yield_values_ 并管理 return_vars/iter_args

**Python 绑定**：`python/bindings/modules/passes.cpp`

```cpp
passes.def("convert_to_ssa", &pass::ConvertToSSA, "Convert to SSA form");
```

**测试**：`tests/ut/ir/transforms/test_convert_to_ssa_pass.py`

- 测试直线代码重命名
- 测试 if 语句 phi 节点
- 测试 for 循环 iter_args
- 测试嵌套作用域
- 测试混合 SSA/非 SSA
