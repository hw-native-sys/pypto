# 函数与程序

一个 Python 函数如何变成 IR 函数、该用哪个装饰器，以及函数之间如何互相调用。

> **前置**：[类型](00-types.md)。

## Concept

装饰器不是包装你的函数 —— 它**解析你的源码**。函数体从不作为 Python 执行。这一个事实解释了后面大部分内容：闭包变量为什么是那样的行为、`pl.yield_` 为什么只有写在被装饰函数里才有意义、以及 kernel 体里的错误为什么在解析期带行号报出来，而不是调用时给你一条 traceback。

**写 PyPTO kernel 就用 `@pl.jit`。** 类型来自首次调用时的实参，函数随之特化，子函数自动被发现 —— 你按名字调用，装饰器负责找到它们。`examples/` 用的是这种写法，本手册其余部分也一律用它。

你还会遇到 `@pl.program` 里的 `@pl.function`：一个类，每个方法是一个 IR 函数，函数间调用写成 `self.other(...)`。那种形式是 IR 的一比一转写，主要用于**编写编译器测试用例** —— 测试需要在不运行的前提下把程序的确切形状写出来。作为用户你不需要它，[下面那一节](#plfunction-与-plprogram)是为你读编译器测试或读 printed IR 时准备的。

## Quickstart：一个入口和一个设备 kernel

```python
import pypto.language as pl

@pl.jit.incore
def add_kernel(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    out[:] = pl.add(a, b)
    return out

@pl.jit
def entry(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    out = add_kernel(a, b, out)      # sub-function discovered automatically
    return out
```

| 行 | 作用 |
| -- | ---- |
| `@pl.jit.incore` | 标记设备 kernel —— 执行面，算子住在这里 |
| `@pl.jit.aiv` | 显式 AIV 设备核函数，供 `pl.simt_scope` 使用 |
| `@pl.jit` | 标记芯片级入口 —— 控制面，负责派发 |
| `add_kernel(a, b, out)` | 一次普通调用；装饰器会发现被调方并接进来 |
| `out: pl.Out[...]` | 声明方向，编译器据此给任务定序 |

想看它变成的 IR：调 `entry.lower(*args)` 拿 Pass 后的 `ir.Program`，或调 `entry.compile(*args)` 后打印 `compiled.program.as_python()`。

## Mechanics

### `@pl.jit` 家族

五个变体，一个对应一种 IR 函数类别，让单个程序可以横跨 host、chip、core 三级：

| 装饰器 | IR 目标 | 用于 |
| ------ | ------- | ---- |
| `@pl.jit` | `Orchestration` | chip 级入口，派发 InCore 工作 |
| `@pl.jit.host` | `level=HOST, role=Orchestrator` | HOST 级入口 —— 分配 window buffer、按 rank 派发 chip 编排器 |
| `@pl.jit.incore` | `InCore`、`AIC`、`AIV` 或 `Group` | 设备 kernel；显式 `level=AIC` / `AIV` 选择相应核类型，`level=CORE_GROUP` 协同派发显式对端 |
| `@pl.jit.inline` | `Inline` | 由 `InlineFunctions` 在每个调用点展开的辅助函数 |
| `@pl.jit.opaque` | `Opaque` | 独立 IR 函数，可包含编排循环与 `pl.at` 作用域 |
| `@pl.jit.graph` | `Graph` | 可录制的编排片段。`host_build_graph` 录制和回放任务拓扑。`tensormap_and_ringbuffer` 内联片段，每次调用时提交其中的任务 |

不提供层级（或指定 `level=pl.Level.CHIP_DIE`）时，`@pl.jit.incore` 保持普通 `InCore` 类型。
手写跨核协议时，可分别用 `@pl.jit.incore(level=pl.Level.AIC)` 和 `level=pl.Level.AIV` 定义
两端，再由 `@pl.jit.incore(level=pl.Level.CORE_GROUP)` 辅助函数调用它们。在 `@pl.jit` 入口中
派发一次该组（例如放在 `pl.spmd(...)` 内），两端就作为同一个任务协同执行。显式管道初始化因此
可以经过正常的 JIT 特化与编译链路。
工厂函数生成同名对端时，JIT 在各自 Group 内解析 `peer_func`，并将其改写为对应的生成函数名，
也支持组内通过别名调用对端。

用 `@pl.jit.graph` 标记编排辅助函数，或用 `with pl.graph("name"):` 就地标记较大编排体中的一段。
两种写法都根据[编译目标](../execution/00-compile.md)选择执行路径。`host_build_graph` 将
作用域提取为 Graph 函数，录制片段的任务拓扑并供后续回放。`tensormap_and_ringbuffer` 将
Graph 调用和作用域体展开到所属编排中，每次执行都提交原有任务。片段内部的循环和分支继续
由编排处理。

```python
@pl.jit
def decode(w: pl.Tensor, hidden: pl.InOut[pl.Tensor]):
    for layer in pl.range(40):
        with pl.graph("decoder_layer"):
            ...
    return hidden
```

名字是必填的，用于标识 HBG 提取的函数。Graph 区域不能嵌套在另一个 Graph
区域内，也不能嵌套在 `pl.at` / `pl.cluster` / `pl.spmd` 内 —— 后者会变成单个设备 task，
而 Graph 区域录制的是 task 的拓扑。三种情况都是编译期错误。

编排代码生成目前支持有界的 `for ... in pl.range(...)` 循环，
但不支持 `while`，包括在其中提交 Graph。动态循环可放在 InCore kernel 内。

以 `host_build_graph` 为目标时，在 `@pl.program` 类的手动作用域中可以通过
`pl.submit(self.layer, ..., deps=[producer])` 提交 Graph 方法。这种 Submit
写法要求 `self.<kernel>` 方法引用。在 JIT 入口里，`pl.submit(layer, ..., deps=[producer])`
可直接使用由 `@pl.jit.graph` 修饰的依赖，JIT 会将其转为方法引用。
内联区域可以使用 `with pl.graph("layer", deps=[producer]) as done:`
表达依赖并取得完成号。
`pl.submit` 的末尾 `TASK_ID` 结果与作用域的 `done` 均表示外层 Graph 任务；首次录制时也有效，只有整个调用完成后才完成。
显式前驱约束的是这次调用的外层任务，不会进入已录制 Definition 的内部边。
Graph 函数仍然写入调用方提供的张量，不能向调用方返回新计算的值或图内任务号。
运行时在一次编排执行中复用 Definition。

`with pl.graph("layer", prestage_roots=True):` 允许 A3 HBG 在唯一前驱 Graph 完成前
准备符合条件的根任务。图体完整接纳后，后继 Graph 的 S 检查直接前驱的所有 kernel
均已完成全部 block 的放置或执行完成。更早且尚未完成的 Graph 也必须完整接纳；其他更早任务
在根任务所需核类型上保留优先权，其余外层前驱必须完成。实际计算仍等待全部外部依赖。
该提示默认为 `False`，参数必须是布尔字面量，
不支持的拓扑沿用普通调度。A5 忽略该提示，TMR 展开区域时丢弃它。
要求完成语义的 native kernel 会禁止这种提前准备。

若希望在 A5 Graph Calendar 在线 PGO 中让标量实参不同但计算开销相近的多次运行共享同一份
调度计划，可在 `pl.graph("layer", calendar_hash=bucket)`、`pl.submit(layer, ..., calendar_hash=bucket)`
或直接 Graph 调用 `layer(..., calendar_hash=bucket)` 上传入整数标量表达式作为 `calendar_hash`
（`0` 也是合法的显式桶号）。不支持 A5 Calendar PGO 的运行时会忽略该提示（TMR 展开 Graph 时直接丢弃）。

以 `tensormap_and_ringbuffer` 为目标时，直接调用 Graph 函数，或使用无需外层依赖和完成号
的 Graph 作用域。编译器会拒绝以 Graph 为目标的 `pl.submit`，以及通过 `deps=` 或
`as done` 请求独立外层任务的 Graph 作用域。片段内部任务的依赖和显式同步沿用普通编排语义。
`dumps=` 的标记会随片段内使用相应张量的派发传递。

在 TMR 上，`pl.manual_scope()` 内的 Graph 调用和 `with pl.graph(...)` 区域会触发
编译错误，经由 Inline 辅助函数进入的 Graph 也受此限制。Graph 体内可以声明符合普通
运行时作用域规则的手动作用域。

传给 `pl.submit` 或 `pl.spmd_submit` 的 JIT 依赖也会被发现；callee 的 constexpr
参数参与特化，`deps` 等提交元数据仍保留在提交操作上。

`pl.submit` 和 `pl.spmd_submit` 必须传入全部实参，包括尾部的 `Out` 张量。
需要临时输出时，请用 `pl.create_tensor(...)` 分配并显式传入。省略输出会在解析时触发实参数量错误。

JIT 优先使用特化后的返回值元数据，并用完整注解补充无法推导的槽位。
真正无返回值的 callee 不会额外产生张量结果。Submit 在 callee 各结果后追加一个 TaskId。
单变量 tuple 绑定及常量投影会保留张量元数据，也支持直接作为调用实参的投影；
TaskId 槽位不会被当成张量。

子函数依赖（`.incore` / `.inline` / `.opaque` / `.graph`）从入口函数体自动发现 —— 按名字调用即可。这里的名字在入口函数自身的命名空间中解析，因此别名导入（`from kernels import matmul as mm`，或普通的 `mm = matmul` 重绑定）与其他绑定一样能被发现；生成的程序仍以其 `def` 名字命名该函数。当两个不同的子函数同名时 —— 两个模块各自定义了 `helper`，或同一个工厂产出的两个 kernel —— 后生成的那个会被加上后缀（`helper`、`helper__2`），从而两份特化都得以保留；入口函数始终保留自己的名字。`@pl.jit.host` 入口还会额外发现 `@pl.jit`（chip 编排）依赖，因此一个完整的分布式程序无需任何 `@pl.program` 类。

下面这段只展示发现结构 —— kernel 体已省略，它用到的分布式类型见[分布式](../distributed/index.md)：

```python
import pypto.language.distributed as pld

@pl.jit.inline
def reduce_step(local, peer, out): ...

@pl.jit
def chip_orch(
    inp: pl.Tensor,
    data: pl.InOut[pld.DistributedTensor],
    out: pl.Out[pl.Tensor],
    peer: pl.Scalar[pl.INT32],
):
    reduce_step(inp, peer, out)      # auto-discovered sub-function

@pl.jit.host
def host_orch(
    inputs: pl.Tensor[[2, 1, 256], pl.FP32],
    outputs: pl.Out[pl.Tensor[[2, 1, 256], pl.FP32]],
):
    data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
    for r in pl.range(pld.world_size()):
        data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
        chip_orch(inputs[r], data, outputs[r], (r + 1) % pld.world_size(), device=r)
    return outputs
```

普通 `@pl.jit` 入口**不会**发现其他 `@pl.jit` 入口 —— 只有 `.host` 跨越 chip 边界。这防止两个互不相关的顶层 kernel 被静默折叠进同一个程序。

`@pl.jit.host` 拒绝 `level=`（HOST 是隐含的）。

### Graph 范围的显式依赖

在 HBG 上，使用 `with pl.graph("layer", deps=[ready]) as done:` 等待前驱任务，并捕获整个
Graph 的完成任务号。它复用 `pl.at`/`pl.spmd` 已有的 Submit 元数据；首次录制和
同一次 orchestration run 内的缓存调用都能得到有效的外层完成号。

录制体使用的 TaskId 数组应留在 Graph 内部。用 `deps` 传入外部就绪条件，在
范围之后用 `done` 更新调用者的就绪状态。录制内部的 TaskId 和计算返回值仍
不得跨界。编译产物可以用新参数再次调用，但 Definition 缓存属于每次
orchestration run，不属于 Python callable 的整个生命周期。

### 子函数返回的张量会保留 shape 和 dtype

特化会给每个生成的参数打上具体的 shape 和 dtype，因此子函数返回的张量必须能追溯到某个来源。
两种写法都可用，也可以在同一个入口中混用：

```python
@pl.jit.inline
def make_pair(x: pl.Tensor[[1, 8], pl.FP32]):
    a = pl.create_tensor([1, 8], dtype=pl.FP32)   # helper 自己分配结果
    b = pl.create_tensor([1, 8], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP):
        a[:, :] = x[:, :]
        b[:, :] = pl.mul(x[:, :], 2.0)
    return a, b

@pl.jit.incore
def relu_kernel(x: pl.Tensor, out: pl.Out[pl.Tensor]):   # 调用方分配，kernel 填充
    ...
    return out

@pl.jit
def entry(x: pl.Tensor[[1, 8], pl.FP32], out: pl.Out[pl.Tensor[[1, 8], pl.FP32]]):
    a, b = make_pair(x)          # 元数据从 make_pair 自身的函数体中读出
    buf = pl.create_tensor([1, 8], dtype=pl.FP32)
    mid = relu_kernel(a, buf)    # mid 别名到 buf，因此继承 buf 的元数据
    ...
```

设备 kernel（`@pl.jit.incore`）不能分配内存，所以它只能用第二种写法 —— `pl.create_tensor`
属于控制平面。`@pl.jit.inline` helper 会被拼接进调用方，两种写法都可以用。

CHIP 入口（`@pl.jit`）省略返回类型注解且没有 `return` 语句时，只有恰好一个
`pl.Out` 参数且没有 `pl.InOut` 参数才会隐式返回该 `pl.Out` 参数。具有多个可写参数的
CHIP 入口与 Host、in-core、graph、opaque 和 inline 函数一样，执行到末尾时不返回值。
要让只有一个 `Out` 参数的 CHIP 入口不返回值，可以写 `-> None`、单独的 `return`
或 `return None`。

NZ 张量的完整一维视图也能保留可推断的元数据。例如，对于
`w: pl.Tensor[[256, 512], pl.INT8, pl.NZ]`，`w_flat = pl.reshape(w, [131072])`
可以传给声明为 `src: pl.Tensor` 的 helper；特化后参数为
`src: pl.Tensor[[131072], pl.INT8]`（ND）。reshape 在现有物理字节上建立视图，不进行布局转换或复制。
源张量的每个维度和目标长度都必须是静态值，且目标长度必须等于源张量的元素总数。
其他 NZ reshape 目标形状和符号维度的 NZ 展平仍不受支持。

特化器无法静态计算某个维度本身**不是**问题。由只有设备才知道的值决定尺寸的
`pl.create_tensor` —— `pl.tensor.read(cfg, [0])`、`pld.world_size()` —— 会变成一个动态
维度并继续向下传递，之后由共享的 pass 流水线来判定程序对它做了什么（例如把整个张量作为
tile 加载，就会得到 `InitMemRef requires static shape` —— 与等价的 `@pl.program` 写法
报出的错误完全相同）。

当目标维度由已知张量维度和整数算术（`+`、`-`、`*`、`//` 及一元 `-`）组成时，
`pl.reshape` 也会保留元数据。例如，`pl.reshape(src, [src.shape[0] * src.shape[1]])`
在任一源维度为动态维度时保留动态尺寸。消费该结果的 JIT 函数从 reshape 后张量的描述符中
读取实际尺寸。原始 reshape 表达式仍保留在 IR 中，现有的 reshape 校验保持不变。
`pl.tensor.dim` 支持 `tensor`/`axis` 关键字参数以及静态常量轴和负轴；未知运行时轴仍无法推导。
shape 下标使用非负整数字面量索引；负轴请使用 `pl.tensor.dim(src, -1)`。动态一元 `+` 仍不受支持。

中间标量别名也适用：先写 `total = src.shape[0] * src.shape[1]`，再写
`flat = pl.reshape(src, [total])`，仍会保留动态尺寸。标量计算仍是标量，推导时保存不可变的
表达式快照，到记录张量 shape 时才创建动态轴符号。后续重绑定源变量不会改变已经计算好的
别名。`total = half = total // 2` 这类目标均为普通
变量名的链式赋值只计算一次右侧，并在解析前拆成逐条赋值。静态整数别名正常折叠；未知运行时值和无效
算术仍然无法解析。在条件分支或循环中被重绑定的别名跨越控制流边界时采用保守推导，
不会把一次语法遍历中的值当作确定结果。
张量变量重新赋值后，shape 读取使用当前值，包括整 shape 解包和张量算子的返回结果。
`shape=src.shape` 和 `dtype=src.dtype` 等参数同样使用当前张量的类型。
无关的分支和循环会保留既有别名；循环迭代之间传递的别名暂时视为未知，直到当前迭代中的
确定赋值重新建立其推导结果。
互斥的 `if`/`elif`/`else` 分支从同一组入口标量绑定和张量元数据开始推导；分支汇合后，
条件写入的标量仍视为未知。两臂均建立的相同张量元数据可以继续使用；冲突或缺失的张量
元数据仍视为未知。
复用 Python 变量或多次调用 helper 时，元数据推导会区分不同结果的独立派生维度。
请使用 `n = n + step` 等显式赋值；增强赋值（如 `n += step`）仍不受支持。

真正无法解析的情况是：返回张量的 shape 特化器根本**触及不到** —— 例如用未知运行时标量
（如 `pl.tensor.read(cfg, [0])`）决定尺寸的 `pl.reshape`，或者经过特化器未建模的操作
重新绑定的结果。它会在**下一个**消费该张量的调用处报出
`missing inferred tensor metadata for parameter '<name>'` —— 错误指向的是消费方，但要改的
是生产方：让产生该张量的语句具有可静态推导的 shape，或者把缓冲区作为 `pl.Out[...]`
参数传入。

### 决定 jit kernel 能否编译的三条约束

这是新写的 `@pl.jit` 代码会依次撞上的三个失败。

**1. `@pl.jit` 入口体内不能放算子。** 它是 Orchestration 函数 —— 控制面。把算子放进 `with pl.at(level=pl.Level.CORE_GROUP):`，或者移进 `@pl.jit.incore` 子函数。

```python
@pl.jit
def bad(x: pl.Tensor[[64, 64], pl.FP32], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]):
    out[:] = pl.add(x, x)        # ✗ Misplaced tensor op ... should be inside InCore block
    return out

@pl.jit
def good(x: pl.Tensor[[64, 64], pl.FP32], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(x, x)    # ✓
    return out
```

**2. `JITFunction` 没有 `as_python()`。** 在特化发生之前 IR 并不存在。调用 `lower(*args)` 拿 Pass 后的 `ir.Program`，或调用 `compile(*args)` 后读 `compiled.program.as_python()` 拿特化后、Pass 前的 IR。

**3. `compile()` 收的是 kernel 自己的参数，不是编译选项。** 编译期开关走 `config=RunConfig(...)`；误写的 `compile(skip_ptoas=True)` 会拿去和 kernel 签名做绑定，并抛出 `TypeError: got an unexpected keyword argument`。`@pl.jit` 会自行检测 ptoas 是否可用，所以你不需要传 `skip_ptoas`。

**设备 kernel 不能返回标量。** 运行时的两条任务参数通道是分离的：标量按值传**入**，回来的只有
tensor。因此在 device 上算出、而调用方（派发它的 orchestration 函数，以及其外的 host）又要用的值，
必须装在 tensor 里带回来。藏在 `pl.Tuple[...]` 返回值里的标量同样如此。

```python
@pl.jit.incore
def bad(x: pl.Tensor[[64], pl.FP32]) -> pl.Scalar[pl.INDEX]:   # ✗ 这个返回值没有载体
    ...

@pl.jit.incore                                                  # ✓ 用一个 [1] 的 tensor 带回来
def good(x: pl.Tensor[[64], pl.FP32], n_out: pl.Out[pl.Tensor[[1], pl.INT32]]):
    ...
# 然后在入口体里，派发之后：
n = pl.tensor.read(n_out, [0])
```

同一条规则也适用于你在 `with pl.at(...)` **内部**赋值、在其之后读取的标量——那是变相的 kernel
返回。当这个值只依赖入口体已有的东西（循环变量、标量参数）时，编译器会替你把该计算移出作用
域；当它依赖 device 数据时，编译器会要求你按上面的方式经由 tensor 传递。

**为** kernel 计算标量的辅助函数没有问题——把它写成 `@pl.jit.inline`（`FunctionType.Inline`）。
它会在调用点被展开，因此不是一次任务派发，这条规则对它不适用。

### `@pl.function` 与 `@pl.program`

写编译器测试用例时才会用到这种形式，写 kernel 时不会。它一比一地描述 IR：类就是程序，每个方法是一个函数，调用图是写出来的而非发现出来的。`@pl.jit` 特化成的正是这个形状 —— 打印一个编译好的程序，看到的就是 `@pl.program` 源码。

```python
@pl.program
class Adder:
    @pl.function(type=pl.FunctionType.InCore)
    def add_kernel(self, a, b, out): ...

    @pl.function(type=pl.FunctionType.Orchestration)
    def entry(self, a, b, out):
        out = self.add_kernel(a, b, out)     # explicit cross-function call
        return out
```

每个方法都要有 `self`（会从 IR 中剥离），而 `Adder` 会变成 `ir.Program` —— 不再是一个你能实例化的 Python 类。用 `Adder.as_python()` 打印它。

`type=` 指明每个函数所在的面：

| 函数类型 | 面 | 典型用途 |
| -------- | -- | -------- |
| `Opaque`（默认） | 尚未确定 | 独立构件；从使用它的位置取得所在的面 |
| `InCore` | 执行面 | load / compute / store kernel |
| `Orchestration` | 控制面 | 创建张量、派发 InCore 任务 |
| `Inline` | 无 | 在每个调用点展开，不留下函数 |

在 `@pl.program` 内部调用一个独立的 `@pl.function`，它会作为一个独立函数被加入该程序。而 `@pl.inline`（以及 `@pl.jit.inline`）则在调用点展开，不留下函数。

```python
@pl.inline
def normalize(x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
    return pl.mul(x, 2.0)
```

被装饰的对象是一个 `pl.InlineFunction` —— 供解析器展开的模板，而不是你能从 Python 调用的函数。

### 张量参数与返回值

张量参数（包括分布式张量）按 `In -> InOut -> Out` 排列，未标注方向的张量默认为 `In`。标量参数可放在任意位置。
即使写入了输出，函数也可以返回 `None`。若返回非空，每个可写张量须对应一个槽位，先列出 `InOut` 参数，
再列出 `Out` 参数，各组内保持声明顺序。每个槽位的张量种类、dtype、秩和各维大小均须匹配。
除 `Inline`、`SIMT` 和 `VF` 的签名外，参数顺序错误（`ParamDirectionOrder`，1005）或返回签名不匹配
（`ReturnWritableContract`，1006）都会在降级前导致编译失败。

```python
@pl.jit.incore
def accumulate(
    x: pl.Tensor[[64], pl.FP32],
    scale: pl.Scalar[pl.FP32],
    state: pl.InOut[pl.Tensor[[64], pl.FP32]],
    out: pl.Out[pl.Tensor[[64], pl.FP32]],
) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
    state[:] = pl.add(state, x)
    out[:] = pl.mul(state, scale)
    return state, out
```

### 函数属性：`pl.func_attr`

描述整个函数的元数据，用 `pl.func_attr({...})` 声明为函数体的**第一条语句**：

```python
@pl.program
class Kernels:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64, 64], pl.FP32], w: pl.Tensor[[64, 64], pl.FP32],
               out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]):
        pl.func_attr({"stationary": w, "split": pl.SplitMode.UP_DOWN})
        ...
```

一个*函数*级的声明却写在函数体内，看起来有些别扭，因此值得说明缘由：装饰器在签名绑定任何名字
*之前*求值，所以 `@pl.function(attrs={"stationary": w})` 根本写不出来——此时 `w` 尚不存在。
函数体位置把声明放在参数绑定*之后*，这正是让*引用参数*的属性成为可能的原因。其余可选做法只有
位置下标（`{"stationary_param": 1}`，一旦某个 pass 重排参数就会失效）或无人强制的命名约定。

需要了解的规则：

| 规则 | 原因 |
| ---- | ---- |
| 必须位于所有其他语句之前 | 属性描述的是整个函数，不应显得从函数体中段才开始生效；这同时把可引用的名字限定为参数。 |
| 裸名字始终表示参数 | `pl.func_attr({"n": k})` 记录的是参数 `k`，绝不会是外层作用域中同名的 Python 变量。Python 常量请写成字面量。 |
| 多次调用会合并 | 同一个键声明两次会报错并指出该键，因此哪个取值生效永远不取决于解析顺序。 |
| `auto_scope=` 与 `external_source=` 保留在装饰器上 | 解析器在遍历函数体*之前*就要读取它们，写在函数体位置为时已晚，不会生效。 |

`@pl.function(attrs={...})` 已**废弃**，会发出 `DeprecationWarning`。它仍可解析且行为完全
一致，但只能承载不引用任何名字的取值。打印出的 IR 始终使用未废弃的写法——`pl.func_attr`
prologue，或专用的 `auto_scope=` / `external_source=` 关键字——因此重新解析编译器输出永远
不会触发警告。

#### 在 Ascend 950 上延迟解析 GM 地址

在 AIV 或混合 InCore 函数的开头写入 `pl.func_attr({"defer_gm_addresses": True})`
即可请求开启优化。对于 EmitC 内核中的 AIV 部分，如果某个张量只在条件分支中使用，
跳过该分支时也可以省去读取它的描述符。编译器逐个判断参数是否适用。动态形状张量、
显式视图和共享管道工作区仍在入口解包。该选项默认关闭，不改变调用方的参数。

### 把编译与派发拆开

`JITFunction.compile(*sample_args)` 按 PROGRAM 契约特化与编译，返回 `CompiledProgram`，
不执行派发。它适用于主机 Tensor 或模拟器执行、自行驱动 `ChipWorker`、检查
`compiled.output_dir` 下的产物，或提前做 codegen 校验。通过 `compiled(*args)` 派发返回的对象。

直接 `kernel(*args)` 要求先调用 `pypto.torch.init()` 并传入真实 NPU Tensor，按 eager
KERNEL 契约在当前 Torch stream 上特化、编译并提交。该路径使用独立缓存项，接受
`CompileOptions` 而非 `RunConfig`。前置条件见 [kernel 模式](../../dev/runtime/kernel-mode.md)。

```python
compiled = my_kernel.compile(sample_x, sample_w, sample_out)
print("artifacts in:", compiled.output_dir)
```

返回的对象由 PROGRAM 缓存持有，因此以相同特化和编译配置重复调用 `.compile()` 会得到
完全相同的实例。它不会预热直接 eager 调用使用的独立 KERNEL 缓存。

`lower(*sample_args)` 比它早停一站：只跑 Pass 并返回 Pass 后的 `ir.Program`，不做代码生成、不调 `ptoas`、不写产物、不写缓存。要读降级后的 IR 就用它；要检查代码生成本身就用 `compile()`。两者都接受 `config=RunConfig(...)`，但 `lower()` 会忽略其中的运行时与产物字段。编译选项见 [编译](../execution/00-compile.md)，运行时接口见 [运行](../execution/01-run.md)。

`specialize(*sample_args)` 比它还要早停一站：把入口及其依赖特化成 `@pl.program` 源码并解析，返回**未经任何 Pass** 的 `ir.Program`。只有当下游要自己跑 Pass 流水线时才需要它 —— 最主要的场景是 `ir.compile(program, output_dir=...)`，它会同时跑 Pass 和代码生成，把 `lower()` 的结果喂给它会让流水线跑两遍。

```python
program = my_kernel.specialize(sample_x, sample_w, sample_out)
ir.compile(program, output_dir="build/out", backend_type=BackendType.Ascend910)
```

它不接受 `config=`：这里不跑任何 Pass，`RunConfig` 没有可配置的东西。只有当每个张量参数都带完整形状注解时才能省略采样实参 —— 裸 `pl.Tensor` 没有形状可读。

> 两个特化出相同程序的 kernel，是在 **Pass 之后**才相等，而不是之前：特化器会重命名 SSA 重绑定的局部量（`out` 变成 `out_v1`），规范化会消除这个差异。要和手写 `@pl.program` 断言等价，请比较 `lower()` 的结果。

另有三个访问器可以在不做任何特化的情况下读取签名：`param_names`（按声明顺序）、`output_param_names`（`pl.Out[...]` 与 `pl.InOut[...]` 参数，同样按声明顺序）、以及 `__name__`。

### 外部 C++ kernel

手写的 C++ kernel 可以像普通函数一样被调用。见 [集成手写 C++ Kernel](../../dev/language/04-external-kernels.md)。

## 边界情况

> **致命陷阱：** 验证新的 `@pl.jit` 示例要用完整的 `compile()`，不能只用 `lower()`。`lower()` 在 Pass 之后就停下，所以上面那条"Orchestration 体内放算子"的错误根本不会触发 —— kernel 看上去通过了，直到有人真正去跑它才失败。

| 症状 | 可能原因 | 修复 |
| ---- | -------- | ---- |
| **`Misplaced tensor op ... should be inside InCore block`** | 算子直接写在 `@pl.jit` 体内 | 包进 `with pl.at(level=pl.Level.CORE_GROUP):` 或移入 `@pl.jit.incore` |
| **`AttributeError: 'JITFunction' object has no attribute 'as_python'`** | 在 IR 尚不存在时打印它 | 用 `f.lower(*args)`，或 `f.compile(*args)` 后取 `compiled.program.as_python()` |
| **`lower()` 通过但 `compile()` 失败** | `lower()` 不执行代码生成 | 预期行为 —— 代码生成检查用 `compile()` |
| **`TypeError: got an unexpected keyword argument`** | 编译选项传给了 `compile()`，而它会拿去和 kernel 签名绑定 | 改传 `config=RunConfig(...)` |
| **程序里少了第二个顶层 kernel** | 普通 `@pl.jit` 不发现其他 `@pl.jit` 入口 | 改用 `@pl.jit.host`，或把被调方改成 `.incore` / `.opaque` |
| **`auto_scope=False` 被拒绝** | 用在了 `.incore` / `.opaque` 上 | 放到入口或 `.inline` 辅助函数上 |
| **`@pl.program` 方法缺 `self`** | 每个方法都需要 | 补上 `self`；它会从 IR 中剥离 |
| **`A task cannot return a scalar`** | device kernel 声明了 `pl.Scalar` 返回值 | 写入一个 `[1]` 的 tensor 输出，派发后用 `pl.tensor.read(t, [0])` 读回 |
| **`cannot return a scalar` 并指名某个作用域内的变量** | 在 `pl.at(...)` 内赋值的标量在其之后被读取，且依赖 device 数据 | 经由 `[1]` tensor 传递，或把该计算移出作用域 |

## 配套示例

`examples/basics/07_cross_function_calls.py` —— `@pl.jit.inline` 辅助函数被自动发现为 `@pl.jit`
入口的依赖，并在调用点展开。

## See Also

- [控制流](02-control-flow.md) —— 这些函数体里的循环与条件。
- [作用域与放置](04-scopes.md) —— `pl.at` 与其余放置作用域。
- [快速上手](../02-quickstart.md) —— 同样的装饰器在一个完整例子里的用法。
- [InlineFunctions](../../dev/passes/02-inline_functions.md) —— `Inline` 体如何被拼接。
- [集成手写 C++ Kernel](../../dev/language/04-external-kernels.md) —— 调用外部 kernel。
