# PyPTO Language API

## DSL syntax

Use the [syntax reference](syntax.md) to choose a construct by purpose. For Python expressions, see [slicing, assignment and operators](../user/language/06-syntax.md).

## Operators by namespace

Start with the [functional catalog](../user/ops/01-catalog.md) for arithmetic, reductions, data movement and matrix operations.

| Page | Covers |
| ---- | ------ |
| [`pl`](language.md) | Decorators, types, control flow, and the type-dispatched operator wrappers |
| [`pl.tile`](tile.md) | Tile-level operators — inside an InCore function |
| [`pl.tensor`](tensor.md) | Whole-tensor operations, including arithmetic, slicing and assembly |
| [`pl.system`](system.md) | Synchronization, cache and cross-core primitives |
| [`pl.array`](array.md) | Fixed-length arrays, mainly for `pl.TASK_ID` fan-in |
| [`pl.prefetch`](prefetch.md) | Asynchronous GM to L2 prefetch |
| [`pl.optimizations`](optimizations.md) | The entries that `pl.at(..., optimizations=[...])` accepts |
| [`pld`](distributed.md) | The cross-rank namespace — collectives, window buffers, P2P transfers |
| [`pl.reg`](../dev/language/06-register-operations.md) | Ascend 950 SIMD register loads, masks, arithmetic and stores |
