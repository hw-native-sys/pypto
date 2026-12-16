# 特性矩阵

什么在哪里被支持，以及那些你会在 dump 里读到、却很少手写的类型。

## Backend

PyPTO 面向两代 Ascend。`backend_type` 在编译期选择其一，它同时改变所跑的 pass 与所发出的 ISA。

| 特性 | `Ascend910`（A2/A3） | `Ascend950`（A5） |
| ---- | -------------------- | ----------------- |
| 平台字符串 | `a2a3`、`a2a3sim` | `a5`、`a5sim` |
| cube/vector 混合作用域 | 支持 | 支持 |
| 跨核环（`pl.cross_core_slot`） | 支持 | 支持 |
| GM pipe buffer 注入 | 支持（`InjectGMPipeBuffer` 受 backend 门控） | 无 |
| 多跳 `tile.cast` 展开 | 不需要 | `INT32 -> FP16` 经 FP32 展开（[精度](../precision/00-workflow.md)） |
| MX matmul 系列 | 无 | 支持 |
| `pl.hardware_loop` | 不支持 | 支持，在 `pl.reg_scope()` 内使用 |

逐算子的支持情况见 [PTOAS 算子状态](../../dev/ptoas-op-status.md)，那张表是生成的而非手工维护；上表覆盖的是用户会撞上的特性级差异。

## 前端能力查询

使用 `pl.mx` 访问 MX 算子、缩放布局和打包的 FP4 类型。原有顶层名称仍是别名。寄存器与 SIMT 算子分别位于 `pl.reg` 和 `pl.simt`。对已解析的 `program` 指定后端进行查询，不会改变当前编译目标。

```python
import pypto.language as pl
from pypto import backend, ir

targets = pl.capabilities.supported_backends(pl.mx.quant_mx)
target = backend.get_backend_instance(backend.BackendType.Ascend910)
pl.capabilities.is_supported(pl.matmul, target, param="tf32_mode")
pl.capabilities.get_contract(pl.store).param_capabilities
diagnostics = ir.check_backend_support(program, target)
```

分布式接口 `pld.tensor.indexed_all_to_all_v` 依赖 URMA。

| 能力 ID | Ascend910 | Ascend950 |
| ------- | --------- | --------- |
| `ir.reg_scope` | 不支持 | 支持 |
| `ir.simt_scope` | 不支持 | 支持 |
| `ir.mx_quant` | 不支持 | 支持 |
| `ir.packed_fp4` | 不支持 | 支持 |
| `ir.matmul_tf32` | 不支持 | 支持 |
| `ir.matmul_fp8` | 不支持 | 支持 |
| `ir.row_quant` | 不支持 | 支持 |
| `ir.hardware_loop` | 不支持 | 支持 |
| `ascend.urma_async` | 不支持 | 支持 |
| `ascend.ccu_collective` | 不支持 | 支持 |
| `ascend.manual_buffer_token` | 不支持 | 支持 |
| `ascend.direct_peer_push` | 不支持 | 支持 |
| `ascend.extended_cache_policy` | 不支持 | 支持 |
| `ascend.scalar_dcache_bypass` | 不支持 | 支持 |
| `ascend.atomic_add_bf16` | 支持 | 不支持 |
| `ascend.high_precision_algorithm` | 不支持 | 支持 |
| `ascend.intra_block_pipe_s` | 不支持 | 支持 |
| `ascend.extended_intra_block_event_ids` | 不支持 | 支持 |

能力描述特性，具体算子还需要相应的下降实现。`list_apis(tier=ApiTier.FEATURE_GATED)` 列出受能力约束的契约，`support_matrix()` 按后端报告可用性。对于 `div`、`log`、`recip` 和 `fmod`，查询 `high_precision` 表示是否原生选择该算法。在 Ascend910 上编译会发出 `HighPrecisionIgnored` 并采用默认精度。

## 内存规划器

| 规划器 | 谁来分配 | 备注 |
| ------ | -------- | ---- |
| `PYPTO`（默认） | `MemoryReuse` + `AllocateMemoryAddr` 烘焙地址 | [内存图](../tools/02-memory-map.md)能画出结果 |
| `DSA_RP` | PyPTO 自带的容量受限规划器 | |
| `PTOAS` | ptoas `PlanMemory` 负责复用与寻址 | PyPTO 的分配 pass 被跳过，因此 pass dump 里没有偏移 |

## 校验级别

| 级别 | 会跑什么 |
| ---- | -------- |
| `NONE` | 不做 IR 校验 |
| `BASIC`（默认） | 每个 pass 之后的结构检查 |
| `ROUNDTRIP` | 额外重新解析每份 dump —— 明显更慢，用于追查畸形 IR |

## 你会读到但很少手写的类型

它们出现在 pass dump 与打印器发出的 IR 里。它们属于公开面，是因为打印器要经它们往返，而不是因为 kernel 作者会手写它们。

| 类型 | 是什么 | 取值 |
| ---- | ------ | ---- |
| `Ptr` | 分配身份令牌的 DSL 包装类型 | 由分配操作产生 |
| `MemRefType` | `pl.MemRef` 绑定的类型 | — |
| `TileView` | tile 的有效形状与 stride 视图 | 由 `pl.TileView(...)` 构造 |
| `TileLayout` | tile 布局 | `row_major`、`col_major`、`none_box` |
| `CompactMode` | 非满 tile 的压缩方式 | `normal`、`null` |
| `PipeType` | 指令走哪条硬件流水 | `MTE1`、`MTE2`、`MTE3`、`M`、`V`、`S` |

`PipeType` 正是 [L0 指令级 trace](../performance/04-incore.md) 汇报所用的词汇，所以即便你从不写它，也值得认得。

## 异步预取句柄

GM→L2 预取面暴露三种句柄类型。它们由预取 API 产出、由其完成调用消费；kernel 持有它们，而不构造它们。

| 句柄 | 是什么 |
| ---- | ------ |
| `PrefetchAsyncContext` | 一个 GM→L2 预取上下文 |
| `AsyncEvent` | 一个在飞的预取完成事件 |
| `AsyncSession` | `AsyncEvent` 所属的会话 |

## 分布式 (`pld`)

分布式命名空间与 `pl` 并列，通过 `pld` 访问。集合通信下沉到哪条通路取决于它写在哪里，而不是某个开关。

| 通路 | 写在哪里 | 产出什么 |
| ---- | -------- | -------- |
| InCore 组合算子 | `@pl.jit.incore` kernel | 在调用方自己的 kernel 内展开为点对点原语 |
| CHIP / L2 | CHIP 编排体 | 为受支持的集合通信——`allreduce`、`all_to_all_v`、`indexed_all_to_all_v` 和 CCU `allgather`——合成一个 AIV task；其余集合通信（如 `barrier`）会被拒绝 |
| HOST 内置 | HOST 编排器 | 预构建的内置集合通信 kernel，由 host 下发 |

CHIP/L2 通路只下沉 `allreduce`、`all_to_all_v`、`indexed_all_to_all_v` 和 CCU `allgather`；
其他集合通信（如 `barrier`）会被拒绝——请在 HOST 编排器或 InCore 函数中编写它们。

| 面 | 入口 |
| -- | ---- |
| 集合通信 | `pld.tensor.allreduce`、`allgather`、`reduce_scatter`、`broadcast`、`barrier`、`all_to_all`、`all_to_all_v`、`indexed_all_to_all_v` |
| 单边传输 | `pld.tensor.put` / `get`、`pld.tile.put` / `get`、`remote_load` / `remote_store` |
| 异步传输 | `pld.tensor.put_async` / `get_async` / `get_async_event`、`pld.tile.put_async` / `get_async` |
| Session 与事件 | `pld.system.make_session`、`wait_event`、`defer_wait_event`、`get_comm_ctx` |
| Window | `pld.tensor.window`、`alloc_window_buffer`、`pld.DistributedTensor` |

`pld.tensor.get_async_event` 目前仅提供前端/IR 支持；可运行的带事件 GET 是 `pld.tile.get_async`。

`pld.UrmaCqePolicy`、`pld.AsyncSubmitMode` 与 `pld.CommEngine` 选择每次调用的完成与传输策略；
哪些形式接受它们见[原语](../distributed/02-primitives.md)。按算子的完整能力表——模式、规约算子、
dtype——见[算子目录](../ops/01-catalog.md)。

## 参见

- [编译](../execution/00-compile.md) —— `backend_type`、`memory_planner` 与 `verification_level` 在哪里设置。
- [算子](../ops/index.md) —— 算子面，以及该用哪个命名空间。
- [FAQ](01-faq.md) —— 已知限制与迁移。
