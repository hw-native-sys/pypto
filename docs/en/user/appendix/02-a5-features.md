# A5 features

Compile for A5 with `BackendType.Ascend950`. The table maps supported
[Ascend C 3510 features](https://asc.gitcode.com/guide/cross_gen_migration_guide/instructions_for_new_features/3510_new_features.html)
and related PyPTO operations to tasks. See the [feature matrix](00-feature-matrix.md) for backend comparisons.

| Task | A5 programming interface | Dependencies | Details |
| ---- | ------------------------ | ------------ | ------- |
| Feed vector results to Cube | UB → L1 transfers a Vec tile from AIV to Mat on AIC | [FIFO](../tutorials/03-mixed-kernel.md#cross-core-fifo-a5), L1 | [On-chip communication](../../api/system.md#aic-and-aiv-communication-a5) |
| Process matrix results on Vector | L0C → UB transfers Acc from AIC to Vec on AIV | [FIFO](../tutorials/03-mixed-kernel.md#cross-core-fifo-a5), UB | [Mixed kernels](../tutorials/03-mixed-kernel.md) |
| Convert layout or precision during transfer | FixPipe applies NZ2ND, NZ2DN or quantization in a cross-core FIFO | `acc_push_epilogue`, [per-column controls](../tutorials/02-matmul.md#fixpipe-a5) | [FixPipe](../tutorials/03-mixed-kernel.md#fixpipe) |
| Choose matrix precision | `pl.matmul` accepts FP8 or configurable FP32 input rounding | FP8 / `tf32_mode` / [L0A](../language/03-memory.md#matrix-data-flow-a5) | [Matrix precision](../tutorials/02-matmul.md#matrix-precision-and-block-scaling-a5) |
| Prepare MX inputs | `pl.mx.quant_mx` returns data and scales | [Raw API workspaces](../tutorials/02-matmul.md#mx-quantization-a5), `group_axis` | [MX layouts](../language/00-types.md#mx-scale-layouts-a5) |
| Multiply block-scaled matrices | `pl.mx.matmul_mx` pairs data with scales | [LeftScale, RightScale](../language/03-memory.md#matrix-data-flow-a5), [FP4](../language/00-types.md#mx-scale-layouts-a5) | [MX multiplication and accumulation](../tutorials/02-matmul.md#mx-matmul-a5) |
| Quantize per row | `pl.quant` uses one scale and an optional offset per row | FP32, `scale`, `offset` | [Quantization](../tutorials/02-matmul.md#matrix-precision-and-block-scaling-a5) |
| Control vector instructions and masks | `pl.reg_scope` and `pl.hardware_loop` | Vec, MaskReg | [RegScope manual](../language/07-reg-scope.md) |
| Access elements and update counters per thread | Combine `pl.simt_scope` and `pl.simt.atomic_add` with Tile operations | `dims`, GM / Vec | [SIMT manual](../language/08-simt-scope.md) |
| Reuse a buffer slot across pipelines | Acquire and release a token with `get_buf` and `rls_buf` | `MemRef`, `buf_id`, `pipe` | [Manual tokens](../../api/system.md#a5-manual-buffer-tokens) |
| Coordinate AIC with one AIV | Pair `set_intra_block` with `wait_intra_block` | `event_id`, `pipe`, `core_type` | [Peer events](../../api/system.md#aic-and-aiv-communication-a5) |
| Control cache allocation for read-only data | Choose a `CachePolicy` for a scope or a single load | `pl.at`, `pl.spmd`, `pl.load` | [Read policies](../performance/05-memory.md#cache-policies-a5) |
| Budget vector memory | Count live tiles and receive slots per AIV | Vec, alignment | [UB capacity](../performance/05-memory.md#ub-capacity-a5) |
