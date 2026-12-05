# 语句与控制流

parser 接受的语句形式，以及 `pl.yield_` 背后的 SSA phi 节点语义。类型系统与表达式
文法参见 [Python IR 语法规范](00-python_syntax.md)。

## 语句 (Statement)

### 赋值

```python
x: pl.INT64 = expr
y: pl.Tensor[[4], pl.FP32] = tensor_op(a)
```

在 `@pl.jit` 函数中，元组或列表赋值会先解析完整的右侧表达式，再重新绑定各个目标，
嵌套的序列目标也遵循同一规则。
例如，即使此前已经重新赋值，`x, y = y, x` 仍会交换两个变量的当前值。
后续读取使用到达该位置的路径上的最新绑定。以 `break` 或 `continue` 结束的分支
不参与当前迭代后续语句的合并，但最新绑定仍用于循环退出或后续迭代。
以 `return` 结束的分支不参与后续绑定。
`break` 路径上的写入参与循环退出时的绑定合并，同时保留继续执行路径上独立的已知信息。

多输出 `pl.submit` 和 `pl.spmd_submit` 赋值会保留 `(first, second), task_id`
这一目标结构，并分别重新绑定其中的变量名。

循环内对外层变量的赋值会在零次迭代时保留传入值，并在迭代之间传递更新。
这些循环携带绑定也会穿过 `pl.at` 等设备作用域；SIMT 私有写入和录制的 Graph 体仍保持各自的绑定归属。
条件分支内定义的局部变量不会自动提升为外层绑定。同级循环中的独立局部定义使用不同名称，
不读取前一个区域的值，即使两处守卫条件的嵌套深度不同也如此。
实际的分支结果、显式 yield 和对前次迭代值的读取仍保留所需的合并和循环携带绑定。
只要绑定保持不变，静态形状维度就仍是编译期常量；另一个维度的变化本身
不会使循环展开边界失效。在循环内通过元组或列表目标复制同一个静态维度，
也会保留这一边界。
当源和目标的已知形状、数据类型一致时，张量别名复制会保留这些信息。
重命名别名的静态维度使用其当前绑定的元数据，包括元组和列表形式的形状解包。
延迟的分支合并会保留所有传入值共有的元数据。
即使其他维度不同，所有分支共有的常量维度仍可读取，无需仅为读取该维度而合并张量值。
直接读取、标量复制和形状解包均保留这些常量。不同的解包维度使用新的标量结果，
目标变量仍在原赋值位置更新，保留此前读取到的值。形状不同时仍保留共有的数据类型。
当所有维度均相同时，完整的 `.shape` 读取仍是常量，即使传入张量的数据类型不同。
对于运行时绑定，推导式的迭代目标及其读取属于局部作用域，不会使用外层值或使其失效。
可能改变这些信息的写入会在特化循环条件和循环体之前使依赖它们的别名信息失效，
避免后续迭代继续使用仅在进入循环时成立的信息。
如果这些不变信息使守卫条件始终为假，其中的读取不会使之后被覆盖的条件绑定
成为循环携带值。
静态为空的字面量范围循环、流水线循环和硬件循环，以及条件为字面量假的 while 循环，
会保留这些信息。其不执行的循环体不会发布传入的延迟合并。
字面量循环属性不影响空循环判定；解析器仍会校验原始循环头。
循环体在读取前必然覆盖的变量可以丢弃尚未读取的传入合并；如果循环执行零次，
后续读取仍会取得原来的值。确定会执行的字面量范围循环不存在零次迭代前驱；
`break` 和 `continue` 路径仍会贡献其实际绑定。
如果非空字面量循环的第一次迭代在所有可达读取、`break` 或 `continue` 之前覆盖了绑定，
后续退出路径会携带循环中的当前值，而不会发布未使用的前驱值。
提前退出和动态循环边界仍保留可能使用的传入值。
记录的 Graph 主体不用于证明这种首次迭代覆盖；Graph 后的普通赋值仍可建立该证明。
这一迭代次数判定也适用于带显式 `init_values` 携带值的范围循环。
零次迭代循环仍保留显式输出声明，生成的绑定复制位于显式 `pl.yield_` 终止语句之前，
透明运行时作用域和 `split_aiv` 区域内部也遵循这一顺序。
即使循环体不执行，初始化值的读取和输出绑定仍然生效；
输出保留初始化值的张量元数据和已特化的整数常量。
硬件循环在所需的寄存器作用域中，无论使用位置参数还是关键字 `stop` 边界，
都保留这些初始化信息。
折叠后的形状常量在显式 yield 的分支和循环之外保留外层值，除非通过 yield 发布。
这些作用域内的局部写入不会为原常量创建外层运行时绑定，已有可变运行时变量的更新仍然保留。
循环读取分析排除推导式的局部变量，同时保留其迭代对象对外层变量的读取。
循环携带值的读取需要已定义的传入值，或显式的 `init_values` 项；
不会从 `i == 0` 分支中推断初始化值。
常量布尔后缀不会隐藏无效的标量运算符、非布尔类型的运行时操作数，
也不会抑制必须求值的前缀所产生的错误。稍后的标量重新绑定不会使
此前读取原始参数时的类型信息失效。
`if 1 + 1` 等数值常量表达式仍需满足解析器的布尔条件类型要求，特化不会将其转换为布尔字面量。

不支持 `acc += ...` 和 `acc[...] += ...` 等增量赋值（augmented assignment）。
解析器会标出原语句，并提示使用显式赋值。矩阵归约应使用带 `init_cond` 的
`matmul_acc`：

```python
acc[t0 : t0 + R, :] = pl.matmul_acc(
    acc[t0 : t0 + R, :], x_k, w_k, b_trans=True, init_cond=(k0 == 0)
)
```

第一个 K 步只覆盖该窗口，后续步骤在该窗口内累加，其他窗口保留原值。
编译器可将局部累加器中大小一致的行窗口打包为连续的 L0C 窗口；参见
[累加器逻辑行窗口](../passes/16-flatten_tile_nd_to_2d.md#累加器逻辑行窗口)。

### If 语句 (SSA 风格)

```python
# If with both branches
if condition:
    y1 = pl.yield_(value1)
else:
    y1 = pl.yield_(value2)

# Multiple return values (no inline type annotations)
if condition:
    y1, y2 = pl.yield_(value1, value2)
else:
    y1, y2 = pl.yield_(value3, value4)
```

**要点:**

- `pl.yield_()` 赋值给 SSA phi 节点
- yield 中定义的变量在 if 之后可访问
- 两个分支必须 yield 相同的变量
- 元组解包时不能使用内联类型标注

### For 循环 (带 iter_args 的 SSA 风格)

```python
# 简单循环 (1-3 个位置参数，类似 Python 的 range())
for i in pl.range(stop):                    # start=0, step=1
for i in pl.range(start, stop):             # step=1
for i in pl.range(start, stop, step):       # 完整形式

# 带 iter_args 的循环 (循环携带值)
sum_init: pl.INT64 = 0
for i, (sum,) in pl.range(n, init_values=(sum_init,)):
    sum = pl.yield_(sum + i)
sum_final = sum

# 并行 for 循环 (同样支持 1-3 个参数)
for i in pl.parallel(stop):
for i in pl.parallel(start, stop, step):
    body_statements
```

**要点:** 循环携带值使用 `pl.range()` 或 `pl.parallel()` 的 `init_values`, 元组解包 `(sum,)` 声明 iter_args, `pl.yield_()` 为下一次迭代更新值, 循环结束后 iter_args 包含最终值。`pl.parallel()` 生成 `ForKind.Parallel` 循环, `pl.range()` 生成 `ForKind.Sequential` (默认)。

### While 循环 (带 iter_args 的 SSA 风格)

```python
# 自然 while：条件作为 while 头部表达式
i: pl.Scalar[pl.INT64] = 0
while i < n:
    i = i + 1

# 带 init_values 的 SSA 形式：头部元组 = iter_args，第一条语句是 pl.cond()。
# yield-LHS 名字成为循环外的绑定名（与 pl.range 一致）。
x_init: pl.Scalar[pl.INT64] = 0
for (x,) in pl.while_(init_values=(x_init,)):
    pl.cond(x < n)
    x_next = pl.yield_(x + 1)
# 此处 `x_next` 已由 yield-LHS 绑定；`x` 仅在循环 body 内可见。

# Pre-SSA：body 中完全没有 pl.yield_，由 ConvertToSSA 后续补出。
for (x,) in pl.while_(init_values=(x_init,)):
    pl.cond(x < n)
    x = x + 1

# ❌ init_values 非空时不允许裸 pl.yield_(...)，parser 直接报错：
#    for (x,) in pl.while_(init_values=(x_init,)):
#        pl.cond(x < n)
#        pl.yield_(x + 1)             # ParserSyntaxError: requires assignment-form pl.yield_
```

**要点:** `pl.while_(init_values=(...,))` 复用 `for ... in` 头部，用于 SSA 风格循环；body 的第一条语句必须是 `pl.cond(<bool>)`。循环外的绑定名来自 **yield-LHS**（上面的 `x_next`），而不是头部元组——头部元组中的名字只在循环 body 内可见。这一约定与 `pl.range` **保持一致**：当 `init_values` 非空且 body 中确实出现 `pl.yield_(...)` 调用时，必须使用 assignment 形式。Pre-SSA 形式的循环（body 中完全没有 yield，如最后一种写法）仍然合法。

### 作用域上下文管理器 (Scope Context Managers)

| 形式 | Scope 类型 | 说明 |
| ---- | ---------- | ---- |
| `pl.at(level=pl.Level.CORE_GROUP)` | `InCore` | CORE_GROUP 级固定边界 outline |
| `pl.at(level=pl.Level.CORE_GROUP, optimizations=[pl.split(MODE)])` | `InCore` | 旧式 split 元数据；混合 kernel 的非 NONE 分片会被拒绝 |
| `pl.at(level=pl.Level.CORE_GROUP, optimizations=[pl.cross_core_slot(slot_num=N)])` | `InCore` | InCore + 跨核 pipe 槽位数 |
| `pl.at(level=pl.Level.HOST)`（或任意非 `CORE_GROUP` 级别） | `Hierarchy` | 分布式层级作用域 |
| `pl.cluster()` | `Cluster` | AIC+AIV 协同调度组 |
| `pl.graph("name", deps=[...], calendar_hash=..., prestage_roots=True) as done` | `Graph` | 编排区域。HBG 用必填名字标识提取函数，`deps`/捕获描述外层任务，可选整数 `calendar_hash` 指定 A5 Graph Calendar PGO 分桶。TMR 会[就地展开](../passes/01-lower_graph_for_runtime.md)该区域 |
| `with pl.spmd(N)` / `for i in pl.spmd(N)` | `Spmd`（for-form 内嵌 `InCore`） | SPMD 多 block 派发——见 [pl.spmd](#plspmd-多-block-派发) |
| `pl.spmd(N, optimizations=[pl.split(MODE)])` | `Spmd(InCore(split=MODE))` | 旧式 split 元数据作用于内层 InCore；混合 kernel 的非 NONE 分片会被拒绝 |
| `pl.spmd(N, optimizations=[pl.cross_core_slot(slot_num=N)])` | `Spmd(InCore(slot_num=N))` | 槽位数作用于内层 InCore（两种形式均适用），可与显式 `pl.split_aiv` 区域组合 |
| `pl.scope(mode=pl.ScopeMode.MANUAL)` / `pl.manual_scope()` | `Runtime(manual=true)` | orchestrator 的 MANUAL scope——由用户管理任务排序。两种 `auto_scope` 模式下都可用（它是依赖语义选择）。见[手工依赖原语](02-manual_dependencies.md#手工依赖原语) |
| `pl.scope()` | `Runtime(manual=false)` | orchestrator 的 AUTO scope（`SIMPLER_SCOPE()`）。手写它需要 `@pl.function(auto_scope=False)`（默认 `auto_scope=True` 下由编译器决定 AUTO 放置）。见 [MaterializeRuntimeScopes](../passes/54-materialize_runtime_scopes.md) |

可选的布尔字面量 `prestage_roots=True` 允许 A3 HBG 在图体完整接纳且直接前驱完成全部 block 放置后准备根任务。更早工作保留其所需核类型的资源优先权。实际计算仍等待外部依赖；A5 忽略该提示，TMR 展开时丢弃它。

`pl.scope(..., name_hint="label")` 和 `pl.manual_scope(name_hint="label")`
接受可选的字符串字面量，默认值为 `""`。print/parse 精确保留该标签，包括空白和转义字符。
它不改变运行时依赖行为，也不用于命名提取的函数，但属于继承自 `ScopeStmt` 的
IR 结构相等和哈希契约，因此不会被规范化删除。与提取作用域的名字不同，
该标签无需是 Python 标识符。

#### `pl.spmd` 多 block 派发

`pl.spmd(N)` 把一个 kernel 派发到 `N` 个 block。形式：

- `with pl.spmd(N): ...` —— body **既可以**是调用已声明 InCore kernel 的*派发型* body（`SpmdScopeStmt(body=<stmts>)`，无内层 InCore 包裹），**也可以**是一段*内联*块，自动外包成一段隐式 InCore 区域（与 for-form 相同，只是不自动绑定索引）。区分依据是语义而非语句数量：body 若读取 `pl.tile.get_block_idx()`，即为内联 body 并被包裹；否则即为派发型 body，无论包含多少条语句都不加包裹。若 body 既不读取索引、也不派发 `self.<kernel>(...)` 调用，则会被拒绝。不捕获 producer TaskId。
  - 当 body 唯一的语句是显式的 `with pl.at(<CORE_GROUP level>, ...):` 时，该嵌套 scope 本身*就是* InCore 载体：它会被当作普通嵌套 scope 解析，而不会被二次包裹（`level` 可用位置或关键字形式，也可带 `as tid` / `name_hint=`）。printer 正是以这种形式输出 `Spmd(InCore(...))`，因此这也是该 IR 能够 round-trip 的原因。对于 inline body，若其载体带有只能由载体自身 header 表达的 kwarg（最常见的是 `dumps=`，由前置的 `pl.dump_tag` 合并到载体上），printer 同样输出这种形式，因为 for 形式和 inline `as tid` 形式都会省略该 header。当 body 已提供载体时，`optimizations=` 必须写在该 `pl.at(...)` 上；写在 `pl.spmd(...)` 行会被拒绝，无论载体自身是否也带有该项。
  - 派发型 body 只能启动**一个** kernel。它经由 `FindFirstInnerCall` 下降，而后者在第一个调用处即停止，因此第二个派发不会被启动而是被静默丢弃；parser 会直接拒绝这种写法。提升出的临时变量与 tuple 投影不算派发，不计入数量。
- `for i in pl.spmd(N): ...` —— 循环变量绑定到每个 block 的索引（`pl.tile.get_block_idx()`）；body 自动外包成一段隐式 InCore 区域。
- `with pl.spmd(N, deps=[...]) as tid: ...` —— **捕获形式**：与 `with pl.at(...) as tid:` 对称。body 形态与上面的普通形式相同，并额外在 `tid` 中捕获该分发的 grid 级 producer `pl.Scalar[pl.TASK_ID]`（可用作 `deps=` 边、存入 `pl.array.create(N, pl.TASK_ID)`、或跨入 `pl.manual_scope`）。TaskId 捕获与内联 body 正交——这是该形式相比普通形式唯一多出来的能力。lower 成一个 `ir.Submit`，其尾部 tuple 元素即 grid TaskId；`core_num` / `sync_start` 记录在该 `Submit` 自身的字段上（launch spec 属于启动点，而非外包出的被调函数）。参见下文“手动依赖原语”小节。
- `out, tid = pl.spmd_submit(kernel, *args, core_num=N)` —— **submit 形式**：将 kernel 在 `N` 个 block 上分发，同时捕获该分发的 producer `pl.Scalar[pl.TASK_ID]`（针对已声明 kernel 的 `pl.submit` 版本）。参见下文“手动依赖原语”小节。

以上三种形式也都接受 `allow_early_resolve=True`（布尔字面量；与 `pl.submit` / `pl.at` 相同的 early-dispatch 选项）。即使不写 `as tid` 也会强制走 `ir.Submit` 形态，并 lower 为 `Arg::set_allow_early_resolve(true)`。在嵌套于 `pl.cluster()` 内的 `pl.spmd` 上会被拒绝（此类 scope 会被 unwrap 进 Group 函数、永远不会产生 Submit，提示会丢失）。它们也都接受 `dumps=[t, ...]` —— 在 grid 派发上做选择性张量 dump，记录在 Spmd scope 本身而非自动合成的载体上。它不会强制走 `ir.Submit`，并且可用于嵌套在 `pl.cluster()` 内的 `pl.spmd`，其标记会转移到 Group 派发上。

编译器会自动保护可能非正的动态 SPMD 个数：个数 `<= 0` 时跳过计算 launch。
除非算术分析能证明个数为正，否则每个 Out/InOut Tensor 都必须由调用方提供。
遗漏输出会产生包含 Tensor 名称和参数位置的编译错误。空路径保留返回 Tensor
已有的内容，不执行初始化。参见
[LegalizeSpmdLaunches](../passes/45-legalize_spmd_launches.md)。

可选 `optimizations=[...]`。混合 kernel 使用 `pl.split_aiv` 区域、显式
shard/gather 和用户编写的每 lane 计算；通过
`optimizations=[pl.cross_core_slot(slot_num=4)]` 独立设置 pipe 容量：

| 条目 | 适用形式 | 作用 |
| ---- | -------- | ---- |
| `pl.split(MODE)` | 两种均适用 | 设置旧式内层 InCore split 元数据。混合 kernel 的 UP_DOWN/LEFT_RIGHT 会被拒绝；独立 AIV/AIC 分片仍受支持。即使 MODE=NONE，也不能与显式分片区域共存。 |
| `pl.cross_core_slot(slot_num=N)` | 两种均适用 | 给内层 InCore 设置 `slot_num` 属性——自动跨核 pipe 的槽位数（环深），由 `ExpandMixedKernel` 消费。它只决定数据通道大小，**不**划分计算，因此可与 `pl.split_aiv` 区域共存（而 `pl.split(...)` 不能）。省略时沿用默认深度：每个活跃方向 2 个槽位。 |

`pl.cross_core_slot(slot_num=N, local_slot_num=L)` 还可设置 A2/A3 本地消费者深度
（`1 <= L <= N`）。省略 `L` 时，reserve 仍按环深度分配。A5 不支持显式本地深度。
详见 [ExpandMixedKernel](../passes/26-expand_mixed_kernel.md)。

> `pl.split(MODE, slot_num=N)` 已废弃，且不会恢复混合 kernel 的隐式分片。
> 使用 `pl.cross_core_slot(slot_num=N)`——参见
> [ExpandMixedKernel](../passes/26-expand_mixed_kernel.md#覆盖槽位数slot_num)。

示例参见 [作用域与放置](../../user/language/04-scopes.md)。

### Yield 语句

```python
yield            # No values
yield x          # Single value
yield x, y       # Multiple values
```

### Break 和 Continue

```python
break              # 退出最内层循环
continue           # 跳到下一次迭代
```

**限制:** 仅当**最内层**封闭循环为顺序循环 (`pl.range`) 或 `while` 时有效。当最内层循环为 `pl.parallel()` 或 `pl.unroll()` 时不支持。在外层 `pl.parallel` 循环内嵌套的内层 `pl.range` 循环中使用 `break` 是合法的。**注意:** 代码生成后端对 `break`/`continue` 的支持跟踪在 [#448](https://github.com/hw-native-sys/pypto/issues/448) 中。

### 编译期调试 (Compile-Time Debugging)

`pl.static_print()` 和 `pl.static_assert()` 是仅在解析期执行的构造，用于在解析过程中检查 IR 状态和断言条件。它们**不生成任何 IR**。

```python
@pl.function
def func(x: pl.Tensor[[128, 64], pl.FP16]) -> pl.Tensor[[128, 64], pl.FP16]:
    pl.static_print("input:", x)          # → static_print [file:line]: input: x: pl.Tensor[[128, 64], pl.FP16]
    pl.static_print(f"input: {x}")        # → static_print [file:line]: input: x: pl.Tensor[[128, 64], pl.FP16]
    pl.static_assert(True)                # 静默通过
    pl.static_assert(N > 32, "N too small")  # 在解析期检查闭包变量 N
    return x
```

| 函数 | 用途 | 失败时 |
| ---- | ---- | ------ |
| `pl.static_print(*args)` | 将变量类型/值打印到 stdout | 需要 ≥1 个参数 |
| `pl.static_assert(cond, msg="")` | 断言编译期条件 | 抛出 `ParserError` |
| `pl.dump_tag(tensor)` | 把某个张量标记为运行期选择性 dump 的目标 —— 声明式逐张量标记（在 Orchestration 作用域，或被 orch 内联的 Inline helper 中均可使用 —— 见 [运行期 DFX](../03-runtime-dfx.md#选择性张量-dump)） | 在非 Orchestration / Inline 函数中使用、或参数不是裸变量名时抛出 `ParserSyntaxError` |

**要点：**

- 三者均为语句级构造（不能用在表达式中）
- `static_print` 接受变量、常量、字符串标签（原样打印）和 f-string 的简单 `{expr}` 占位符（格式化为 IR）。不支持转换标志（`!r`、`!s`、`!a`）和格式说明符（`:...`）。
- `static_assert` 支持闭包变量表达式（如 `N > 32`）和 IR 常量
- `static_assert` 的消息参数必须是字符串字面量
- `dump_tag` 接受单个绑定在外层 Orchestration（或 Inline）作用域内的张量变量名，在解析期被消耗，并自始至终以 Var 身份（而非名字）跟踪到 codegen。在显式 `self.kernel(...)` 调用点，它把该张量记录到每个后续消费它的 Call 的 `dump_vars` 上；在 `@pl.jit` / `with pl.at(level=...)` 风格（派发由 outline pass 合成）下，它改为写入所在 scope 的 `dump_vars`，再由 outliner 映射到合成派发的实参上（见 [运行期 DFX](../03-runtime-dfx.md#选择性张量-dump)）。若需要在单次 task 启动处显式列出 dump 目标，请用 `pl.submit(...)` 或派发 scope —— `pl.at(...)` / `pl.spmd(...)` / `pl.cluster(...)` / `pl.graph(...)` —— 上的 `dumps=[...]` kwarg（与 `deps=` 对称）
- 即使后续解析失败，输出仍会显示——适用于调试解析错误

`pl.cluster(dumps=[a])` 将 dump 标记限定于该 cluster 派发，不会标记后续作用域。打印的 IR 使用此显式形式保留 cluster 的 dump 属性。带有作用域 dump 属性的 SPMD 代码保留显式内层 `pl.at(..., dumps=[a])`，使打印后重新解析仍将属性保留在正确的作用域上。

### 语句序列

```python
stmt1            # Natural Python sequencing
stmt2
stmt3
```

## SSA 风格控制流

`pl.yield_()` 为 if/for 语句创建 SSA phi 节点:

```python
# If: phi node at merge point
if condition:
    y1 = pl.yield_(x + 1)
else:
    y1 = pl.yield_(x + 2)
# y1 = phi(x + 1, x + 2)

# For: loop-carried values via iter_args
sum_init: pl.INT64 = 0
for i, (sum,) in pl.range(10, init_values=(sum_init,)):
    sum = pl.yield_(sum + i)
sum_final: pl.INT64 = sum  # captures final value
```

## 参考资料

- [Python IR 语法规范](00-python_syntax.md) —— 类型与表达式
- [手工依赖原语](02-manual_dependencies.md) —— 退出自动依赖跟踪
- [函数与程序结构](03-functions.md) —— 函数类型与参数方向

## 强制硬件循环

`pl.range` 对应 `HardwareLoopPolicy.Auto`。
`pl.hardware_loop(stop, *, init_values=None)` 对应 `Require`，创建 `[0, stop)` 的
Sequential 循环，固定 `start=0`、`step=1`。仅接受 `stop` 和可选的循环携带初始值
`init_values`；拒绝 start、step 和 attrs 参数。`init_values` 重载保留携带值的类型推导。
`Require` 只能位于外层 `pl.reg_scope()` 内，包括空循环。循环体内部的作用域不能满足
这一要求。普通 `pl.range` 循环仍可在寄存器作用域外使用。

```python
@pl.jit.incore
def required_loop(x: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INDEX]:
    with pl.reg_scope():
        for i, (acc,) in pl.hardware_loop(8, init_values=(x,)):
            _result = pl.yield_(acc + i)
    return x
```

该 API 表达意图。A5 检查规范循环资格，并在生成的 PTO 中保留循环，
见 [VF 执行](../codegen/03-vpto-vf-integration.md#required-hardware-loops)。其他目标和未支持的循环形式仍会被拒绝。
`ir.analyze_hardware_loop(loop, profile)` 区分 Eligible、Ineligible 和 Unknown；
Eligible 表示 IR 资格，不等于机器码层面的硬件证据。
动态整数 `stop` 无需静态范围证明，也不插入运行时范围检查；其迭代次数和终止归纳变量
保持未知，但仍检查循环体、嵌套及后端能力。浮点及其他非整数上界会被拒绝。
动态步长或未知效应保持 Unknown；Auto 在三态下均保持普通循环语义。

静态零次 Sequential 循环豁免资格和证据要求，由 Simplify 消除并返回初始 iter_args；
可能为空的动态循环不豁免。Require 在单次循环中也不能丢失意图。
Builder 和手工构造的 IR 同样必须使用常量 `start=0`、`step=1`，零次循环也不例外。
静态上界按无符号 16 位计数器检查：`stop=65535` 合法，`stop=65536` 超出范围。
动态上界由调用者保证在目标支持的范围内，资格分析不要求提供范围证明。
当 `stop=65535` 时，循环执行 65535 次，归纳变量依次为 0 至 65534，
终止时归纳变量为 65535。

目标 profile 定义无符号计数器、次数、嵌套和资源限制以及允许的循环携带类型。
未显式认证的操作按未知处理。分析在当前 IR 上重新计算，结果不进入序列化
和结构哈希。`passes.PassContext([], report_hardware_loops=True)` 可启用 codegen 报告，
由 `context.get_hardware_loop_reports()` 读取；报告不是可复用的正确性证明。
此可选 profile 分析独立于 A5 codegen 准入。A5 backend 当前未提供经过认证的
hardware-loop profile，因此即使 codegen 接受某个非空循环，报告仍可能为
`Unknown` / `HWL_UNSUPPORTED_PROFILE`。循环是否能生成 PTO 应以 codegen 诊断为准。
硬件循环候选内部的嵌套 `for` 也必须使用同一 profile 进行资格分析。内层循环即使保持
`Auto`，只要满足资格即可；内层循环若为 Ineligible 或 Unknown，外层硬件循环也不能通过资格分析。
