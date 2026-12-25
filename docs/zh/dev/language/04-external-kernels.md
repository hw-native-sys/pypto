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

每个返回张量的描述符来自对应的可写实参。完整注解必须与该实参的形状和 dtype 匹配。
裸 `pl.Tensor` 表示单个结果；Python 元组中的裸张量类型由同一位置的实参推导。
显式 `-> None` 声明零个公开结果，编译器仍在内部跟踪写入。多个返回值请使用 Python `tuple[...]`（或
`typing.Tuple[...]`）。单元素声明（如 `tuple[pl.Tensor[[16, 32], pl.FP32]]`）
返回一个扁平 Tensor 值，可直接传给后续 kernel。`pl.Tuple[...]` 表示单个元组值（tuple-valued result），无法映射到
各个张量输出缓冲区，因此 extern 不支持这种返回类型。
显式 `tuple[()]`（或 `typing.Tuple[()]`）声明零个返回结果，对于仅签名 stub，仅在没有
`pl.Out`/`pl.InOut` 参数时有效。显式 `return ()` 即使存在输出参数也可声明零个别名。
`pl.Tuple[()]` 和旧式 `pl.Tuple([...])`
仍表示单个 tuple 值，因此不支持。
仅通过副作用写入多个缓冲区的 kernel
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

非 void 的 extern 返回全部可写张量参数。先列出 InOut 张量，再列出 Out 张量，各组内保持声明顺序。
每个返回值的 dtype 和逻辑形状都必须与对应形参一致。

```python
@pl.jit.extern(core_type="aiv", source="kernels/producer.cpp")
def producer(state: pl.InOut[pl.Tensor], out: pl.Out[pl.Tensor]) -> tuple[pl.Tensor, pl.Tensor]:
    return state, out
```

return 语句列出原生 kernel 更新的缓冲区。在原始 `@pl.function` IR 中，空函数体声明的参数方向和返回类型即可确定这些别名。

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

## 外部 DSL Kernel（`@pl.jit` 自动发现）

在 A5 上，可在 `@pl.jit` 中按名称调用未配置启动参数的 CANNBotDSL kernel。
即使原生调用没有 Python 返回值，PyPTO 也会自动发现 kernel 并跟踪对 `out` 的写入。
无需编写 C++ 声明或指定源码路径。

```python
import cannbotdsl as cb
import pypto.language as pl

@cb.kernel
def increment(x, out):
    for i in cb.range(x.shape[0]):
        out[i] = x[i] + 1.0

@pl.jit
def pipeline(x: pl.Tensor[[64], pl.FP32], out: pl.InOut[pl.Tensor[[64], pl.FP32]]):
    increment(x, out)
    return out
```

编译时选择 `BackendType.Ascend950`、`ExecutionMode.ONBOARD` 和 TMR 或
`host_build_graph`（HBG）运行时。仅启动一个 block，不使用同步启动。静态 ND 视图须紧密连续，
占据完整的 64 字节缓存行。对于 `output[0:valid, :]` 等动态视图，外层步长可在运行时确定，
最内层步长须为 1。

每次提交前（包括 HBG 图回放），PyPTO 都会检查首元素地址是否按 64 字节对齐。
对于非空视图，内层连续块大小和长度大于 1 的各外层轴的步长都须为 64 字节的倍数。
例如，对每行 32 列的紧密连续 FP32 张量取 `output[0:valid, 0:16]`，每行占 64 字节，
行间距为 128 字节。运行时长度可为零。完整示例见 [QK 分数](../../../../examples/a5/cannbotdsl/qk_scores.py)
和 [PV 上下文](../../../../examples/a5/cannbotdsl/pv_context.py)。

### 在 PyPTO 中调用 PyPTO Pro

使用提供 `pypto_pro.interop` v1 的 CANN wheel。两个编译器必须能在同一进程中导入。
在 `PYTHONPATH` 中将本项目的 `python/` 目录放在 CANN 的 `site-packages` 之前，
确保 `pypto` 解析到本项目，`pypto_pro` 解析到 CANN wheel，并保留 wheel 的依赖路径。
如果 CANNBotDSL 包提供 `export_device`，也可以在同一流水线中调用它的 kernel。

将未配置启动参数的 Pro kernel 作为独立语句调用。显式传入目标张量，在调用后直接使用它。
即使 Pro 没有返回值，PyPTO 也会跟踪这次写入。

关闭自动同步后，两次 `pro.system.bar_all()` 分别确保加载完成后再做加法、加法完成后再写回。

```python
import pypto.language as pl
import pypto_pro.language as pro
from pypto import passes
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig

@pro.jit(auto_mutex=False)
def increment(x: pro.Tensor[[1, 64], pro.DT_FP32], out: pro.Tensor[[1, 64], pro.DT_FP32]):
    tt = pro.TileType(shape=[1, 64], dtype=pro.DT_FP32, target_memory=pro.MemorySpace.Vec)
    src = pro.make_tile(tt, addr=0)
    dst = pro.make_tile(tt, addr=256)
    with pro.section_vector():
        pro.load(src, x, [0, 0])
        pro.system.bar_all()
        pro.add(dst, src, 2.0)
        pro.system.bar_all()
        pro.store(out, dst, [0, 0])

@pl.jit
def pipeline(x: pl.Tensor[[1, 64], pl.FP32], out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]):
    increment(x, out)
    return out

config = RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)
with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
    compiled = pipeline.compile(config=config)
```

使用 TMR 时选择 `passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER`。两种 A5 运行时均支持
AIC、AIV 或 MIX 上的单 block。ND 张量的各维必须是正的静态整数，数据紧密连续，
首元素地址按 64 字节对齐，总字节数为 64 的倍数。运行时标量按值传递。
Pro 的 `int64_t` 形参可接收 `pl.Scalar[pl.INDEX]`、整数字面量、`pl.range` 循环索引或 `x.shape[d]`。

PyPTO 在查询缓存前导出每个特化版本。源码、头文件、契约和运行时匹配时，JIT 可按内容标识复用产物。
每次提交都检查实际张量视图。生产者和消费者之间的依赖见
[A5 集成测试](../../../../tests/st/runtime/external_kernel/test_pypto_pro.py)。

支持矩阵、缓存行为和 provider 接口详见[外部 kernel 契约](07-external-kernel-contract.md)。
