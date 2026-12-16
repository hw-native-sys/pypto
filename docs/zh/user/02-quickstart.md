# 编写张量级 kernel

> **旧 Python 接口示例：** 本页为兼容现有用法保留 `platform=` 调用，
> 这些调用会发出 `DeprecationWarning`；新代码应使用 `backend_type` 和
> `execution_mode`。参见[目标映射](../dev/08-entry-points.md#迁移旧-platform-示例)。

[架构图](architecture.md)里的加法先读入两块数据，再相加并写回。这里把这四行缩成一行 `out[:] = pl.add(a, b)`。你只需要指定对哪两个张量做加法，结果写到哪里。编译器负责把数据搬到片上。

## 先读懂加法函数

- `@pl.jit` 标记程序入口。编译时，PyPTO 解析函数体，根据张量的形状和类型生成程序。
- `with pl.at(level=pl.Level.CORE_GROUP):` 圈出在核组上执行的计算。加法要写在这段区域内。
- `pl.Out` 标明输出参数。调用者提前分配 `out`，执行时函数把结果写入这块内存。如果还要读取里面的旧值，用 `pl.InOut`。

[安装 PyPTO](01-installation.md) 后可以先运行到 `print(...)` 查看产物目录。后面的执行和校验需要 PTOAS 和运行时。仓库测试会把 `__PLATFORM__` 替换为目标平台。手动在 [A2/A3 模拟器](index.md) 上试时，把下面的配置改为 `CFG = RunConfig()`。

## 逐元素加法

<!-- doctest: setup -->
```python
import pypto.language as pl
import torch
from pypto.runtime import RunConfig

CFG = RunConfig(platform="__PLATFORM__")
torch.manual_seed(0)
A = torch.randn(128, 128, dtype=torch.float32)
B = torch.randn(128, 128, dtype=torch.float32)
```

<!-- doctest: run -->
```python
@pl.jit
def add(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


compiled = add.compile()
print(f"Generated code in: {compiled.output_dir}")

out = torch.zeros(128, 128, dtype=torch.float32)
compiled = add.compile(A, B, out, config=CFG)
compiled(A, B, out, config=CFG)
torch.testing.assert_close(out, A + B, rtol=1e-4, atol=1e-4)
```

| 行 | 作用 |
| -- | ---- |
| `@pl.jit` | 首次编译时把函数体特化成一个 Orchestration 入口 |
| `a: pl.Tensor[[128, 128], pl.FP32]` | DDR 中一个 128×128 的 FP32 数组。方向默认为 `In` |
| `out: pl.Out[pl.Tensor[...]]` | 标明用来写入结果的缓冲区 |
| `with pl.at(level=pl.Level.CORE_GROUP)` | 指定这段计算交给一个核组执行 |
| `out[:] = pl.add(a, b)` | 对整个张量逐元素相加，编译器负责搬运数据 |
| `return out` | 返回被写入的张量 |
| `add.compile()` | 跑完流水线并返回一个 `CompiledProgram` |

编译器的 `ConvertTensorToTileOps` 这一步把张量加法改写成 Tile 的读、加、写。想看它补了哪些操作，可以用 `add.lower(A, B, out).as_python()`，也可以[保存每一步的 IR](tools/03-ir-trace.md)。

如果编译时报 `Misplaced tensor op`，先检查加法那一行有没有缩进到 `with pl.at(...)` 里面。

## 把多个操作写在一起

### 算子串联

中间值就是普通的 Python 名字。它们不需要标注，也不需要为它们声明缓冲区 —— 这条链需要什么，
编译器就分配什么：

<!-- doctest: run -->
```python
@pl.jit
def add_then_square(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        s = pl.add(a, b)
        out[:] = pl.mul(s, s)
    return out


out = torch.zeros(128, 128, dtype=torch.float32)
compiled = add_then_square.compile(A, B, out, config=CFG)
compiled(A, B, out, config=CFG)
torch.testing.assert_close(out, (A + B) * (A + B), rtol=1e-4, atol=1e-4)
```

形状与 dtype 要**内联写在标注里**。模块级别名（`T = pl.Tensor[[128, 128], pl.FP32]`）**不行**：
parser 把标注当源码文本读，解析不了别名，你会得到 *"Parameter 'a' missing type annotation"*。

### 循环

`pl.range()` 在 IR 里构建循环，位置在片上作用域内部。跨迭代携带的值写成普通的重新赋值：

```python
@pl.jit
def accumulate(
    a: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        t = pl.add(a, a)
        for i in pl.range(3):
            t = pl.add(t, a)      # 跨迭代携带
        out[:] = pl.mul(t, t)
    return out
```

重复绑定 `t` 看起来像就地修改，其实不是：IR 是 SSA 的，parser 给每次迭代的值起独立的名字，
并把它作为携带值穿过循环。循环之后读 `t`，读到的是最后一次迭代的结果。

循环形态：

```python
for i in pl.range(10):        # 0 .. 9
for i in pl.range(0, 100, 2): # 0, 2, 4, ... 98
```

### 把工作拆到多个函数

超出单个 kernel 时，把计算放进 `@pl.jit.incore` 子函数，由入口派发它。`.incore` 函数本身就在
执行面上，所以它不需要 `pl.at`：

```python
@pl.jit.incore
def add_kernel(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    out[:] = pl.add(a, b)
    return out

@pl.jit
def add_program(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    return add_kernel(a, b, out)      # 自动发现 —— 无需注册
```

```text
add_program   (@pl.jit, Orchestration)  —— 控制面：派发
  └── add_kernel (@pl.jit.incore)       —— 执行面：计算
```

`@pl.jit` 家族，每种 IR 函数类型对应一个装饰器：

| 装饰器 | 特化成 | 用于 |
| ------ | ------ | ---- |
| `@pl.jit` | Orchestration | 芯片级入口 |
| `@pl.jit.incore` | InCore | 设备 kernel，外提成独立文件 |
| `@pl.jit.inline` | Inline | 在每个调用点展开的辅助函数 |
| `@pl.jit.opaque` | Opaque | 独立 IR 函数，可包裹循环与 `pl.at` 作用域 |
| `@pl.jit.host` | `level=HOST, role=Orchestrator` | 分布式（多卡）程序的 HOST 入口 |

子函数从入口体内自动发现，所以你按名字调用即可。有一个刻意的例外：普通 `@pl.jit` 入口**不会**
发现其他 `@pl.jit` 入口 —— 只有 `.host` 会跨越芯片边界，这样可以避免两个不相关的顶层 kernel
被静默折叠进同一个 program。

### 编译

```python
compiled = add.compile()
print(f"Generated code in: {compiled.output_dir}")
```

`add.compile()` 返回一个 `CompiledProgram`。通过 `compiled.output_dir` 可以找到[编译产物](execution/00-compile.md)。先看 `orchestration/` 下提交任务的代码，再看 `kernels/` 下实际处理数据的代码。

JIT 找不到 PTOAS 时会保留原始 `.pto` 文件。此时可以检查代码，但要先安装 PTOAS 并重新编译才能运行这个例子。默认的 `RunConfig()` 不保存逐步快照，需要时开启 `dump_passes`。

`compile()` 从哪里取形状：

| 签名写法 | 调用方式 |
| -------- | -------- |
| 完整标注 `pl.Tensor[[...], dtype]` | `kernel.compile()` —— 完全不带参数 |
| 裸 `pl.Tensor` | `kernel.compile(a, b, out)`，传样例张量 |

样例张量只被读取形状与 dtype，内容从不被访问，所以 `torch.empty(...)` 就够了。

> **`compile()` 的参数是 kernel 的，不是编译器的。** `compile(*args, **kwargs)` 绑定的是被装饰
> 函数自己的参数。把 `ir.compile()` 的选项传到这里 —— 例如 `compile(skip_ptoas=True)` ——
> 要么被当作意外的 kernel 参数拒绝，要么被**静默忽略**。编译侧选项要通过
> `config=RunConfig(...)` 传，它的编译类开关会转发给 `ir.compile()`。

只想检查一个 kernel、不产出代码时，`lower()` 会特化 JIT 函数、运行配置对应的 Pass 流水线，
并返回 Pass 后的 `ir.Program`：

```python
import torch

x = torch.zeros((128, 128), dtype=torch.float32)
program = add.lower(x, x, x)
```

它不会执行代码生成，也不会填充编译缓存。这让它很快，但也意味着它**抓不到** codegen 阶段的
错误，比如上面那个 misplaced-tensor-op。需要验证代码生成时请使用 `compile()`。

### 读 IR

前面用 `add.lower(x, x, x)` 得到了变换后的 `program`。把它和刚解析出来的程序放在一起看。

```python
print(add.specialize(x, x, x).as_python())
print(program.as_python())
```

先找张量加法，再找编译器补上的 Tile 读入、加法和写回。想看这几步从哪里来，可以对比 `ConvertTensorToTileOps` 前后的 IR 快照。

## 在模拟器上运行

在[模拟器环境](index.md)中，沿用上面定义的 `add`，把输入换成两个常量张量。

```python
import torch
from pypto.runtime import RunConfig

a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full((128, 128), 3.0, dtype=torch.float32)
out = torch.zeros((128, 128), dtype=torch.float32)

compiled = add.compile(a, b, out, config=RunConfig())
compiled(a, b, out, config=RunConfig())
assert torch.allclose(out, a + b, rtol=1e-5, atol=1e-5)
```

显式 `compile()` 特化并缓存 program；调用返回的 program 时，通过 `RunConfig`
派发执行。该路径支持主机 Tensor，以及设备或模拟器平台，
`examples/basics/01_hello_world.py` 展示了这种用法。直接 `@pl.jit` 调用则要求
先执行 `pypto.torch.init()` 并传入 NPU Tensor；见
[Torch eager kernel](../dev/runtime/kernel-mode.md)。

## 边界情况

> 调试时先在 Python 调用端检查输入和输出。想知道编译器怎样理解函数体，可以打印 `add.lower(a, b, out).as_python()`。在 Python 调试器里单步跟踪解析过程，看不到设备上的实际计算。

| 现象 | 可能的原因 | 处理方法 |
| ---- | ---------- | -------- |
| **`Misplaced tensor op ... should be inside InCore block`** | 算子直接写在 `@pl.jit` 函数体里 | 用 `with pl.at(level=pl.Level.CORE_GROUP):` 包起来，或移进 `@pl.jit.incore` 子函数 |
| **`Parameter 'a' missing type annotation`** | 标注是通过模块级别名写的 | 在签名里内联写 `pl.Tensor[[...], dtype]` |
| **`Cannot reassign 'out' with a different type`** | 表达式的 dtype 与声明的 `Out` dtype 不一致 | 让它们一致，或把结果绑到一个新名字上 |
| **`got an unexpected keyword argument 'skip_ptoas'`** | 把 `ir.compile()` 的选项传给了 `compile()` | 编译选项通过 `config=RunConfig(...)` 传 |
| **输出张量回来时没有变化** | 结果写进了未声明 `pl.Out[...]` 的参数 | 加上方向 |
| **`lower()` 成功但 `compile()` 失败** | `lower()` 不执行代码生成 | 预期行为 —— 代码生成检查用 `compile()` |
| **`AttributeError: as_python`** | 在 jit 函数上调用了它 | 用 `add.lower(a, b, out).as_python()` 查看 IR |

`PYPTO_PROG_BUILD_DIR` 是**运行时环境变量** —— `PYPTO_PROG_BUILD_DIR=/tmp/out python kernel.py`
可以整体改变编译产物位置。请与 `SIMPLER_HOST_STRACE`、`SIMPLER_DFX` 区分开：后两者是运行时的
**编译期宏**（构建时 `-DXXX=1`），在 shell 里设置无效。

## 延伸阅读

- [安装](01-installation.md) —— 让这些例子能 import 起来。
- [编程模型](03-programming-model.md) —— 张量 / tile / block 三级、两个面、内存层次与执行模型。
- [语言指南](language/index.md) —— 完整表面：tile 级写法、`pl.load` / `pl.store`、内存空间，以及 `@pl.jit` 所特化成的 `@pl.function` / `@pl.program` 形态。
- [算子](ops/index.md) —— `pl.*`、`pl.tensor.*`、`pl.tile.*` 三个命名空间的算子全貌。
- [在设备上运行](00-getting_started.md) —— 常驻设备张量、显式派发、性能基准、分布式执行。
- `examples/basics/` 与 `examples/kernels/` —— 同一套 `@pl.jit` 写法下的 tile 级 kernel。
