# InjectGMPipeBuffer Pass

为通过 GM 路由槽位数据的后端（当前为 Ascend910）注入 `__gm_pipe_buffer` 工作区参数。该 Pass 紧随 `ExpandMixedKernel` 运行。

## 概述

在 Ascend910 上，跨核 `tpush`/`tpop` 通过共享 GM 缓冲区中转，而不是直连的核间通道。在 `ExpandMixedKernel` 已经把 mixed InCore 函数拆分为 AIC/AIV 并 prepend `aic_initialize_pipe` / `aiv_initialize_pipe` 之后，本 Pass：

1. 找出每个函数体中包含 `aic_initialize_pipe` 或 `aiv_initialize_pipe` 的函数。
2. 给上述每个函数追加一个新的 Out-tensor 参数 `__gm_pipe_buffer`。
3. 沿调用图向上传播参数：调用了已新增参数函数的调用者，也会拿到该参数（让工作区从 Orchestration 一路下沉到 AIC/AIV）。
4. 在 Orchestration 或 Graph 边界停止传播。每个调用点通过占位 `tensor.create` 分配独立的工作区，由 codegen 计算实际大小。

本 Pass 只在 IR 中连通 `__gm_pipe_buffer` 参数。GM 缓冲区 footprint 和槽位分配由
codegen 负责：双向 `dir_mask=3` pipe 按一个共享双向工作区计量；其他显式 pipe
按 `(pipe id, direction)` 分配互不重叠的 GM 区域，从而让 PTO codegen 可以独立映射
每条 frontend pipe。

在 Ascend950 上，`pld.tile.get_async` 和 `pld.tile.put_async` 共用一个 `__urma_scatter_scratch` 参数。
每个任务为每个物理 AIV 预留 64 字节。Gather PUT 在此写入源描述符。连续 GET 沿用相同的调用约定。

两种工作区都作为最后一个 `Out` 参数插入，位于末尾的通信上下文之前。非 void 函数在原有返回值之后
返回工作区参数本身。调用者只提取原先使用的结果。例如，`Submit` 的结果从 `(out, tid)` 变为
`(out, scratch, tid)`，调用者读取第 0 和第 2 项。void 函数保持原状。

对于 A3 RDMA，本 Pass 检查 session 是否在 InCore 函数中构造，以及
`ConvertTensorToTileOps` 已绑定的 UB tile 是否最终分配在 Vec 空间。

**前置要求**：

- 输入 IR 已完成 AIC/AIV 拆分并带有跨核 pipe setup（先运行 `ExpandMixedKernel`）。
- 后端请求 GM pipe 缓冲区或正数大小的 URMA Scatter 临时缓冲区。

**何时使用**：在 `ExpandMixedKernel` 之后，针对请求上述缓冲区的后端运行。默认 tile pipeline 已经把它放在正确的位置。

> **说明**：本 Pass 是从 `ExpandMixedKernel` 中拆分出来的，让原先的 Pass 聚焦于 AIC/AIV 拆分逻辑，把 GM 工作区这一关注点收敛到一个由后端门控的独立 transform。

## API

| C++ | Python | 层级 |
| --- | ------ | ---- |
| `pass::InjectGMPipeBuffer()` | `passes.inject_gm_pipe_buffer()` | Program 级 |

**Python 用法**：

```python
from pypto.pypto_core import passes

inject_pass = passes.inject_gm_pipe_buffer()
program = inject_pass(program)
```

## 算法

```text
1. 查找初始化跨核 pipe 或提交 URMA 传输的函数。
2. 沿调用图向上传播工作区需求，保持同一 Group 各成员的参数布局一致。
   遇到 Orchestration 或 Graph 时停止，记录需要分配工作区的调用者。
3. 在改写函数体前确定所有参数位置和返回槽。更新 Call 和 Submit 的实参、
   结果类型和投影索引。在边界内转发工作区，在边界上逐次分配。
```

## 示例

**Before**（`ExpandMixedKernel` 之后，Ascend910）：

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def compute_aic(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ):
        peer = pl.import_peer_buffer(name="c2v", peer_func="compute_aiv")
        pl.aic_initialize_pipe(peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)

    @pl.function(type=pl.FunctionType.AIV)
    def compute_aiv(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ) -> pl.Tensor[[16, 128], pl.FP32]:
        buf = pl.reserve_buffer(name="c2v", size=4096, base=0x1000)
        pl.aiv_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)
        return out_0

    @pl.function(type=pl.FunctionType.Group)
    def compute(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ) -> pl.Tensor[[16, 128], pl.FP32]:
        self.compute_aic(x, y, out_0)
        updated = self.compute_aiv(x, y, out_0)
        return updated

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ) -> pl.Tensor[[16, 128], pl.FP32]:
        updated = self.compute(x, y, out_0)
        return updated
```

**After**：

示例用 `scratch` 表示编译器生成的 `__gm_pipe_buffer`，省略了计算操作。

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.AIC)
    def compute_aic(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        scratch: pl.Out[pl.Tensor[[1], pl.FP32]],
    ):
        peer = pl.import_peer_buffer(name="c2v", peer_func="compute_aiv")
        pl.aic_initialize_pipe(peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)

    @pl.function(type=pl.FunctionType.AIV)
    def compute_aiv(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        scratch: pl.Out[pl.Tensor[[1], pl.FP32]],
    ) -> tuple[pl.Tensor[[16, 128], pl.FP32], pl.Tensor[[1], pl.FP32]]:
        buf = pl.reserve_buffer(name="c2v", size=4096, base=0x1000)
        pl.aiv_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)
        return out_0, scratch

    @pl.function(type=pl.FunctionType.Group)
    def compute(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        scratch: pl.Out[pl.Tensor[[1], pl.FP32]],
    ) -> tuple[pl.Tensor[[16, 128], pl.FP32], pl.Tensor[[1], pl.FP32]]:
        self.compute_aic(x, y, out_0, scratch)
        results = self.compute_aiv(x, y, out_0, scratch)
        updated = results[0]
        return updated, scratch

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ) -> pl.Tensor[[16, 128], pl.FP32]:
        scratch = pl.tensor.create([1], dtype=pl.FP32, layout=pl.TensorLayout.ND, manual_dep=True)
        results = self.compute(x, y, out_0, scratch)
        updated = results[0]
        return updated
```

## 实现

**头文件**：`include/pypto/ir/transforms/passes.h`

```cpp
Pass InjectGMPipeBuffer();
```

**实现**：`src/ir/transforms/inject_gm_pipe_buffer_pass.cpp`

- `ScratchUseFinder` 扫描需要工作区的操作。
- `AddScratchParam` 插入参数并更新非 void 函数的返回类型。
- `ScratchRewriter` 改写返回语句、调用和结果投影，并通过 `CreateScratchTensor` 生成调用点分配。

**Python 绑定**：`python/bindings/modules/passes.cpp`

```cpp
passes.def("inject_gm_pipe_buffer", &pass::InjectGMPipeBuffer,
           "Inject __gm_pipe_buffer workspace parameter for GM-routed cross-core pipes");
```

**测试**：`tests/ut/ir/transforms/test_inject_gm_pipe_buffer.py` 和 `tests/ut/codegen/distributed/test_distributed_pto_codegen.py`。

## Pass 属性

| 属性 | 取值 |
| ---- | ---- |
| Required | SSAForm、MixedKernelExpanded、NormalizedStmtStructure |
| Produced | SSAForm、MixedKernelExpanded、NormalizedStmtStructure |
| Invalidated | — |

本 Pass 保留它所需要的所有属性。

## 设计取舍

| 决策 | 理由 |
| ---- | ---- |
| 与 `ExpandMixedKernel` 解耦 | 让原 Pass 专注于 AIC/AIV 函数体构建，并把 GM 工作区这一关注点收敛到一个可单独禁用的 Pass |
| 通过 `AscendCrossCoreSpec::requires_gm_pipe_buffer` 进行后端门控 | 后端可按需启用，无需在 Pass 代码中散落 `if (backend == "910")` 之类的分支（参见 `pass-context-config.md`） |
| 通过 `initialize_pipe` 操作识别种子，而非按函数名匹配 | 对函数重命名不敏感，也避免误改不需要 setup 的函数 |
| 在 Orchestration 和 Graph 停止传播 | 每次调用分配独立工作区 |
| IR 分配保持为占位 | 让该 IR Pass 聚焦于参数连线，由 codegen 处理后端 footprint 和每条 pipe 的 GM offset |
