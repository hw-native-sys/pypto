# Feature Matrix

What is supported where, and the types you will meet in dumps but rarely write.

## Backends

PyPTO targets two Ascend generations. `backend_type` selects which at compile time, and it
changes both the passes that run and the ISA that is emitted.

| Feature | `Ascend910` (A2/A3) | `Ascend950` (A5) |
| ------- | ------------------- | ---------------- |
| Platform strings | `a2a3`, `a2a3sim` | `a5`, `a5sim` |
| Mixed cube/vector scopes | Yes | Yes |
| Cross-core ring (`pl.cross_core_slot`) | Yes | Yes |
| GM pipe buffer injection | Yes (`InjectGMPipeBuffer` is backend-gated) | No |
| Multi-hop `tile.cast` expansion | Not needed | `INT32 -> FP16` expands via FP32 ([Precision](../precision/00-workflow.md)) |
| MX matmul family | No | Yes |
| `pl.hardware_loop` | No | Yes, inside `pl.reg_scope()` |

Per-operator support is tracked in [PTOAS Operator Status](../../dev/ptoas-op-status.md),
which is generated rather than hand-maintained; the table above covers the feature-level
differences a user hits.

## Frontend capability queries

Use `pl.mx` for MX operations, scale layouts and packed FP4 types. Existing top-level spellings are aliases. `pl.reg` and `pl.simt` expose their respective dialects. For a parsed `program`, query a backend without changing the active compilation target.

```python
import pypto.language as pl
from pypto import backend, ir

targets = pl.capabilities.supported_backends(pl.mx.quant_mx)
target = backend.get_backend_instance(backend.BackendType.Ascend910)
pl.capabilities.is_supported(pl.matmul, target, param="tf32_mode")
pl.capabilities.get_contract(pl.store).param_capabilities
diagnostics = ir.check_backend_support(program, target)
```

`pld.tensor.indexed_all_to_all_v` requires URMA.

| Capability ID | Ascend910 | Ascend950 |
| ------------- | --------- | --------- |
| `ir.reg_scope` | No | Yes |
| `ir.simt_scope` | No | Yes |
| `ir.mx_quant` | No | Yes |
| `ir.packed_fp4` | No | Yes |
| `ir.matmul_tf32` | No | Yes |
| `ir.matmul_fp8` | No | Yes |
| `ir.row_quant` | No | Yes |
| `ir.hardware_loop` | No | Yes |
| `ascend.urma_async` | No | Yes |
| `ascend.ccu_collective` | No | Yes |
| `ascend.manual_buffer_token` | No | Yes |
| `ascend.direct_peer_push` | No | Yes |
| `ascend.extended_cache_policy` | No | Yes |
| `ascend.scalar_dcache_bypass` | No | Yes |
| `ascend.atomic_add_bf16` | Yes | No |
| `ascend.high_precision_algorithm` | No | Yes |
| `ascend.intra_block_pipe_s` | No | Yes |
| `ascend.extended_intra_block_event_ids` | No | Yes |

A capability describes a feature. Individual operations also require a lowering. `list_apis(tier=ApiTier.FEATURE_GATED)` lists the gated contracts, and `support_matrix()` reports availability by backend. The `high_precision` query for `div`, `log`, `recip` and `fmod` reports native algorithm selection. Compilation on Ascend910 emits `HighPrecisionIgnored` and uses default precision.

## Memory planners

| Planner | Who allocates | Notes |
| ------- | ------------- | ----- |
| `PYPTO` (default) | `MemoryReuse` + `AllocateMemoryAddr` bake addresses | The [memory map](../tools/02-memory-map.md) can draw the result |
| `DSA_RP` | PyPTO's in-tree capacity-constrained planner | |
| `PTOAS` | ptoas `PlanMemory` owns reuse and addressing | PyPTO's allocation passes are skipped, so pass dumps carry no offsets |

## Verification levels

| Level | Runs |
| ----- | ---- |
| `NONE` | No IR verification |
| `BASIC` (default) | Structural checks after each pass |
| `ROUNDTRIP` | Also reparses each dump — markedly slower, for chasing malformed IR |

## Types you will read but rarely write

These appear in pass dumps and in IR the printer emits. They are part of the public surface
because the printer round-trips through them, not because a kernel author writes them by
hand.

| Type | Meaning | Values |
| ---- | ------- | ------ |
| `Ptr` | DSL wrapper for allocation identity tokens | Produced by allocation operations |
| `MemRefType` | The type of a `pl.MemRef` binding | — |
| `TileView` | A tile's valid shape and stride view | Built by `pl.TileView(...)` |
| `TileLayout` | Tile layout | `row_major`, `col_major`, `none_box` |
| `CompactMode` | Partial-tile compaction | `normal`, `null` |
| `PipeType` | Which hardware pipe an instruction uses | `MTE1`, `MTE2`, `MTE3`, `M`, `V`, `S` |

`PipeType` is the vocabulary the [L0 instruction trace](../performance/04-incore.md) reports
in, so it is worth recognising even though nothing you write names it.

## Asynchronous prefetch handles

The GM→L2 prefetch surface exposes three handle types. They are produced by the prefetch
API and consumed by its completion calls; a kernel holds them, it does not construct them.

| Handle | Meaning |
| ------ | ------- |
| `PrefetchAsyncContext` | A GM→L2 prefetch context |
| `AsyncEvent` | An in-flight prefetch completion event |
| `AsyncSession` | The session an `AsyncEvent` belongs to |

## Distributed (`pld`)

The distributed namespace is reached as `pld`, beside `pl`. Which rail a collective lowers to
depends on where it is written, not on a flag.

| Rail | Written in | What it emits |
| ---- | ---------- | ------------- |
| InCore composite | an `@pl.jit.incore` kernel | expanded into point-to-point primitives in the caller's own kernel |
| CHIP / L2 | a CHIP orchestration body | one synthesized AIV task for the supported collectives — `allreduce`, `all_to_all_v`, `indexed_all_to_all_v` and CCU `allgather`; residual collectives such as `barrier` are rejected |
| HOST builtin | a HOST orchestrator | a prebuilt builtin collective kernel, dispatched from the host |

The CHIP/L2 rail lowers only `allreduce`, `all_to_all_v`, `indexed_all_to_all_v` and CCU
`allgather`; other collectives such as `barrier` are rejected — write them in a HOST orchestrator
or an InCore function.

| Surface | Entry points |
| ------- | ------------ |
| Collectives | `pld.tensor.allreduce`, `allgather`, `reduce_scatter`, `broadcast`, `barrier`, `all_to_all`, `all_to_all_v`, `indexed_all_to_all_v` |
| One-sided transfer | `pld.tensor.put` / `get`, `pld.tile.put` / `get`, `remote_load` / `remote_store` |
| Asynchronous transfer | `pld.tensor.put_async` / `get_async` / `get_async_event`, `pld.tile.put_async` / `get_async` |
| Sessions and events | `pld.system.make_session`, `wait_event`, `defer_wait_event`, `get_comm_ctx` |
| Windows | `pld.tensor.window`, `alloc_window_buffer`, `pld.DistributedTensor` |

`pld.tensor.get_async_event` is frontend/IR only; `pld.tile.get_async` is the runnable
event-returning GET.

`pld.UrmaCqePolicy`, `pld.AsyncSubmitMode` and `pld.CommEngine` select the per-call completion
and transport policies; see [Primitives](../distributed/02-primitives.md) for which forms accept
them. The full per-operator capability table — modes, reduce ops, dtypes — is the
[operator catalog](../ops/01-catalog.md).

## See Also

- [Compiling](../execution/00-compile.md) — where `backend_type`, `memory_planner` and `verification_level` are set.
- [Operations](../ops/index.md) — the operator surface, and which namespace to use.
- [FAQ](01-faq.md) — known limitations and migrations.
