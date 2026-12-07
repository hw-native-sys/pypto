# 集成手写 C++ Kernel

PyPTO 可以从 PyPTO 编写的 orchestration（编排）中直接调用一个**已有的手写 C++
InCore kernel（核内核函数）**，而不经过 PyPTO 的 tile 代码生成。你在 DSL 里声明一个
*仅有签名的函数头*；orchestration 像调用普通 InCore kernel 那样调用它，但编译器会
跳过其函数体的代码生成，转而把所引用的 `.cpp` 编译为该 kernel。

适用场景：你已有一个调优过的 AICore kernel（例如定制的 attention kernel），希望用
PyPTO orchestration 驱动它，复用 PyPTO 的任务调度、依赖分析与运行时派发。

## 契约（Contract）

从运行时的角度看，外部 kernel 就是一个普通 InCore kernel，因此手写源码必须满足与
PyPTO 生成 kernel 相同的 ABI：

- 导出唯一的 `extern "C" void kernel_entry(__gm__ int64_t* args)` 入口（一个入口
  `.cpp` 一个 kernel；运行时按 `func_id` 派发，符号名固定）。这与 PyPTO 自身生成
  kernel 导出的入口完全一致。
- 声明的**参数顺序与方向**（`pl.Out` / `pl.InOut`）必须与 kernel 读取参数的方式一致
  —— orchestration 会依据声明构建任务负载（`add_input` / `add_inout` /
  `add_output`）。

声明只携带签名，函数体为一个裸的 `...`。

### 多文件 kernel

`external_source` 指向唯一的入口 `.cpp`（导出 `kernel_entry` 的那个）。该文件可以
`#include` 任意数量的兄弟文件 —— PyPTO **在原始路径引用它**（不做拷贝），因此相对
include 会相对原始目录树解析。形如下面这样的 kernel：

```text
my_kernel/
  aic/entry.cpp          # external_source; #include "../kernel/impl.cce"
  kernel/impl.cce        #                  #include "../tiling/params.h"
  tiling/params.h
```

无需改动即可使用 —— 把 `external_source` 指向 `aic/entry.cpp`，整条 `../kernel/` /
`../tiling/` include 链会在编译时被拉入。位于运行时 include 路径上的头文件（如
`tensor.h`、`intrinsic.h`、`pto/pto-inst.hpp`）照常解析。

## `@pl.program` 写法

用 `@pl.function(type=AIC/AIV, external_source=...)` + 空体声明 kernel。混合的
**AIC + AIV** kernel（一次 `MixedKernels` 派发）表示为一个 `pl.FunctionType.Group`，
其成员为一个 AIC 与一个 AIV：

```python
from pathlib import Path
import pypto.language as pl

KDIR = Path(__file__).parent / "kernels"

@pl.program
class PagedAttention:
    @pl.function(type=pl.FunctionType.AIC, external_source=KDIR / "aic/pa.cpp")
    def PA_AIC(self, query: pl.Tensor[[B, H, D], pl.FP16], ...,
               out: pl.Out[pl.Tensor[[B, H, D], pl.FP16]], ...
               ) -> pl.Tensor[[B, H, D], pl.FP16]:
        ...                                   # 函数体在 aic/pa.cpp 中

    @pl.function(type=pl.FunctionType.AIV, external_source=KDIR / "aic/pa.cpp")
    def PA_AIV(self, ...same signature...) -> ...:
        ...

    @pl.function(type=pl.FunctionType.Group)
    def PA(self, ...same signature...) -> ...:
        r = self.PA_AIC(...)                  # 定义 group 成员
        self.PA_AIV(...)
        return r

    @pl.function(type=pl.FunctionType.Orchestration)
    def entry(self, query, ..., out):
        # 在此构建 tiling / workspace 张量（host 侧），然后派发：
        out = self.PA(query, ..., out)        # -> MixedKernels 派发
        return out
```

`external_source` 接受绝对路径，或相对于定义该 program 的文件的相对路径。AIC 与 AIV
成员可指向**同一**源文件（按核各编译一次），也可指向不同文件。

单核 kernel：只声明一个 `AIC` 或 `AIV` 函数，并在 orchestration 中直接调用（无需
group）。

## `@pl.jit.extern` 写法

在 `@pl.jit` 下，用 `@pl.jit.extern` 声明 kernel。`core_type="mixed"` 会自动展开为上面
的 AIC + AIV + Group 形式：

```python
@pl.jit.extern(core_type="mixed",
               aic_source="kernels/aic/pa.cpp",
               aiv_source="kernels/aiv/pa.cpp",
               include_dirs=["kernels/include", "third_party/attention/include"],
               dual_aiv_dispatch=True)
def pa(query: pl.Tensor[[B, H, D], pl.FP16], ...,
       out: pl.Out[pl.Tensor[[B, H, D], pl.FP16]], ...
       ) -> pl.Tensor[[B, H, D], pl.FP16]: ...

@pl.jit
def decode(query: pl.Tensor, ..., out: pl.Out[pl.Tensor]):
    out = pa(query, ..., out)                 # 依赖自动发现
    return out
```

单核写法：`@pl.jit.extern(core_type="aic"|"aiv", source="k.cpp")`。

多输出时，用 tuple 声明每个返回值的完整形状和数据类型。JIT 会为 AIC、AIV 和 mixed
extern 保留该返回类型注解，解析张量类型别名，并折叠模块常量、闭包常量或调用时绑定的
`pl.constexpr` 值。已求值的注解还会保留仅用于签名的工厂函数局部变量，其值参与内存和
磁盘缓存键（cache key）的计算。stub 函数体保持为 `...`，
无需编写 Python `return` 语句：

```python
@pl.jit.extern(core_type="aiv", source="kernels/pair.cpp")
def pair(a: pl.Tensor, y: pl.Out[pl.Tensor], z: pl.Out[pl.Tensor]) -> tuple[
    pl.Tensor[[16, 16], pl.INT8], pl.Tensor[[16, 1], pl.FP32]
]:
    ...

@pl.jit
def entry(a: pl.Tensor, y: pl.Out[pl.Tensor], z: pl.Out[pl.Tensor]):
    y, z = pair(a, y, z)
    return y, z
```

拆包后的输出也可以传给后续 JIT kernel。裸的 `tuple[pl.Tensor, pl.Tensor]` 无法为
仅签名声明提供完整返回类型。已有的单输出 stub 在未提供完整返回类型注解时，仍可从
第一个 `pl.Out` 参数推断返回类型。显式 `-> None` 声明没有公开返回值，编译器仍在内部跟踪
对 `pl.Out` 和 `pl.InOut` 缓冲区的写入。

对于仅签名 stub，完整的显式返回类型注解必须按声明顺序匹配**全部** `pl.Out` 和 `pl.InOut` 参数，
包括每个输出特化后的形状和数据类型。仅靠类型无法确定重排或部分输出的身份。
若 stub 通过单条 return 语句列出参数名，则按返回顺序对这些参数校验注解，
也支持只读别名（见下文）。不兼容的声明会在特化时报错。多个返回值应使用 Python `tuple[...]`（或
`typing.Tuple[...]`）。单元素声明（如 `tuple[pl.Tensor[[16, 32], pl.FP32]]`）
返回一个扁平 Tensor 值，可直接传给后续 kernel。`pl.Tuple[...]` 表示单个元组值（tuple-valued result），无法映射到
各个张量输出缓冲区，因此 extern 不支持这种返回类型。
显式 `tuple[()]`（或 `typing.Tuple[()]`）声明零个返回结果，对于仅签名 stub，仅在没有
`pl.Out`/`pl.InOut` 参数时有效。显式 `return ()` 即使存在输出参数也可声明零个别名。
`pl.Tuple[()]` 和旧式 `pl.Tuple([...])`
仍表示单个 tuple 值，因此不支持。
该校验不适用于缺失或裸返回注解的旧有推断路径。仅通过副作用写入多个缓冲区的 kernel
仍可省略返回类型注解。

对于无法通过入口源码相对引用找到的头文件，使用 `include_dirs=[...]`。与 `source`
相同，每个目录既可以是绝对路径，也可以相对于定义 `@pl.jit.extern` stub 的 Python
文件。解析后的目录会按给定顺序传给 CCEC；被引用头文件的内容和解析后的 include
路径元数据都会参与 JIT cache key。

默认情况下，mixed 外部 kernel 派发一个 AIC lane 和一个 AIV lane。手写 kernel 需要一个
AIC lane 加**两个** AIV 子 lane 时，设置 `dual_aiv_dispatch=True`。此时每个逻辑 block
会启动两次 AIV 入口；AIV 实现必须根据 sub-block id 切分工作，否则会产生重复写或写竞争。
该参数只允许与 `core_type="mixed"` 一起使用。A2/A3 external wrapper 必须通过
`intrinsic.h` 提供的 `get_sub_block_id(args)` 读取 runtime lane id；CCE 自身的 lane
accessor 没有接入 PyPTO 逻辑任务 payload，两个派发都可能读到 lane 0。

直接使用 `@pl.program` 声明时，在 AIV 成员上设置相同的派发约定：

```python
@pl.function(type=pl.FunctionType.AIV, external_source="kernels/aiv/pa.cpp",
             attrs={"dual_aiv_dispatch": True})
def pa_aiv(self, query: pl.Tensor, out: pl.Out[pl.Tensor]): ...
```

路径相对于定义该 kernel 的文件解析。修改所引用的 `.cpp` 会改变 JIT 缓存键，因此即使
Python stub 未变，kernel 变更也会触发重新编译。

## 返回 Tensor 的身份

extern 的返回值是传入原生 kernel 的 Tensor 参数的别名（alias）。返回子集或调整
返回顺序时，用一条 return 语句明确列出参数名：

```python
@pl.jit.extern(core_type="aiv", source="kernels/producer.cpp")
def producer(
    first: pl.Out[pl.Tensor],
    second: pl.Out[pl.Tensor],
    third: pl.Out[pl.Tensor],
) -> tuple[pl.Tensor, pl.Tensor]:
    return second, third
```

这条 return 用于声明别名，不会作为 kernel 计算在 Python 中执行。JIT 将参数引用
保存在函数属性 `external_return_params` 中，保证删除未使用的返回值或提取 SPMD
wrapper 后，后续消费者仍然读取正确的输出 buffer。重复返回同一个参数也会保留。
调用方特化下游 kernel 时，形状、数据类型和布局的传播也遵循这些别名，
包括带有可写临时参数的 extern 返回只读参数的情况。
返回计算表达式、局部变量或通过控制流选择返回值的写法会被拒绝。

在原始 `@pl.function` IR 中，可用函数体开头的
`pl.func_attr({"external_return_params": [second, third]})` 声明相同映射，后面接 `...`。
每个引用必须指向该函数自己的参数，并与相应返回类型的 dtype 和逻辑形状一致。
这些引用会随 SSA 重命名、内存初始化、打印及序列化正确传递。

若没有该属性，原始 extern 声明按参数声明顺序返回**全部** `Out`/`InOut` 参数，
返回数量和 Tensor 类型必须匹配。有歧义的签名会被拒绝，避免按位置猜测返回身份。
JIT 对只有签名的单返回值声明仍使用已有的首个 `Out` 默认值，并显式记录该映射；
需要返回其他参数时，请明确写出 return。

## 编译器行为

- **Passes**：声明没有可执行的 tile 函数体。`ReturnParamsExplicit` 验证返回参数契约，
  `NormalizeReturnOrder` 使用该契约，将 Group/SPMD wrapper 的返回值规范化为参数引用。
- **Orchestration 代码生成**：为该 kernel 分配 `func_id`，并像 DSL kernel 一样生成派发
  —— 单核 AIC/AIV 的 `rt_submit_*_task`，或 group 的 `MixedKernels{aic_id, aiv_id, ...}`
  - `rt_submit_task`。
- **Backend**：对外部 kernel 跳过 ptoas，并在生成的 `kernel_config.py` manifest 中
  像生成 kernel 一样列出它（`func_id`、`core_type`、`signature`），但 `source` 指向
  原始手写 `.cpp`（在原始路径引用，使其兄弟文件仍可达），而非拷贝到产物目录下。

## 约束

- `external_source` 仅在 `FunctionType.AIC` / `FunctionType.AIV` 上有效。
- 原始 `@pl.function` 函数体必须是 `...`（仅签名），前面可有 `pl.func_attr`。
  `@pl.jit.extern` 还可以用上述单条参数 return 声明返回身份。
- 一个 `Group` 必须全为外部 kernel 或全为 DSL kernel —— 不允许在同一 group 中混用外部
  与 DSL 成员。

Provider/bridge 接口基线见[内部外部 kernel 契约](07-external-kernel-contract.md)。

## 在 A5 HBG 中调用 PyPTO Pro

可以在同一个 `@pl.jit` 函数里直接调用 PyPTO、PyPTO Pro 和 CANNBotDSL 的
kernel。让当前 PyPTO 前端的路径位于 Python 搜索路径首位，将提供
`pypto_pro.interop` 的 CANN 包保留在独立目录（例如 CANN 安装目录）。
两种导入顺序均在同一个 Python 进程执行。

```python
import pypto.language as pl
from pypto import passes
from my_pro_kernels import pro_double

@pl.jit
def program(x: pl.Tensor, out: pl.Out[pl.Tensor]):
    pro_double(x, out)
    return out

with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
    compiled = program.compile(x, out, config=a5_config)
compiled(x, out, config=a5_config)
```

首版支持单个逻辑 block、静态正整数 shape 的连续 ND tensor 和运行时标量。
tensor view 首地址须 64 字节对齐，长度须为整条 cache line。Pro 从设备 IR
提取 tensor 的读写方向，HBG 据此记录前后依赖，包含没有标注输出方向的写入。
每次编译重新导出设备函数。三种前端混用的 A5 用例见
`tests/st/runtime/external_kernel/test_pypto_pro.py`。
