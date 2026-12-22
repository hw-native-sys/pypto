# ResolveBackendOpLayouts Pass

This pass repairs elementwise operands, explicit Vec layout changes and flat Vec stores. It runs after `InferTileMemorySpace` and before `ExpandMixedKernel`, then restores `NormalizedStmtStructure`.

## Overview

Elementwise operations declare input and output layouts through `Backend::GetTileLayoutSpec`. For `tile.store`, the destination tensor determines the required layout. A contiguous ND matrix requires a row-major Vec tile. A DN matrix requires a column-major Vec tile. Both use `slayout=none_box`.

A `tile.transpose_view` swaps axes and layout while retaining the source bytes. For an ND input of shape `[16, 32]` containing consecutive values, the first row of the DN view of shape `[32, 16]` is `[0, 32, 64, ...]`. Copying the same bytes to a row-major buffer with `TMOV` would give `[0, 1, 2, ...]`.

**Requirements**:

- Run after `FlattenTileNdTo2D` (assumes 2-D tile ops).
- Function must be `InCore` — Orchestration / Group functions are skipped.
- A backend must be configured via `BackendConfig::Set(...)`. Otherwise the pass is a no-op.

**When to use**: As part of the `Default` tile-PTO pipeline, after layout-altering passes (`FlattenTileNdTo2D`, `InferTileMemorySpace`) and before `ExpandMixedKernel`. The pass manager already places it in the correct slot.

## API

| C++ | Python | Level |
| --- | ------ | ----- |
| `pass::ResolveBackendOpLayouts()` | `passes.resolve_backend_op_layouts()` | Function-level |

**Python usage**:

```python
from pypto.pypto_core import passes

repair = passes.resolve_backend_op_layouts()
program = repair(program)
```

## Algorithm

The pass counts uses of each SSA result, then rewrites calls in assignments and evaluation statements. A flat Vec matrix changes layout without changing logical shape by pairing a zero-copy view with a physical transpose. The source of `tile.transpose` must be row-major.

| Required change | Operations in order |
| --------------- | ------------------- |
| DN → ND | `tile.transpose_view` to expose the row-major bytes, then `tile.transpose` |
| ND → DN | `tile.transpose`, then `tile.transpose_view` to restore the logical axes |
| Column vector `[N, 1]` for a linear op | Reshape to `[1, N]`, then reshape the result back when the operation preserves shape |
| Other layout constraints, including boxed tiles | Use the existing `tile.move` route |

The pass provides source-shaped scratch for each physical transpose because `FlattenTileNdTo2D` has already run. The views swap valid extents as well as the physical shape. An explicit Vec-to-Vec `tile.move` that changes ND/DN layout uses the same conversion. The result variable and its users take the new tile descriptor, including the physical transpose's padding mode.

When an output has a declared `pl.MemRef`, the physical transpose writes to that slot. Subsequent transpose and reinterpret views alias it. Ordinary `[N, 1]` tensor destinations use an implicit DN descriptor, so an INT64 or UINT64 column already in DN needs no conversion.

On A5, `FP8E4M3FN` and `FP8E5M2` use an `INT8` view for the transpose and an `INT8` scratch tile.
The result is viewed again as the original FP8 type. Both views alias storage, so the single
`TTRANS` preserves all payload bits without a numeric cast.

Repeated operands in one call share a conversion. When a repaired result has no explicit allocation and all its users are stores, ND stores read the row-major result directly. A DN store still gets the original layout.

Adjacent `tile.exp`, `tile.sqrt` and `tile.abs` assignments in the same block can also share ND results. Both operations must require row-major input and output. The intermediate must be a flat Vec matrix with one use and no explicit allocation. Its ND replacement must preserve the dtype, shape and valid extents. For example, `transpose_view → exp → sqrt → abs` on an ND matrix needs one physical transpose before `exp` and a second only for a DN destination. An adjacent `tile.move` that requests an unbound ND matrix of the same shape and valid extent can also take this result directly. This saves a round trip through DN for `gather(abs(x), dim=-1, index=idx)`. An additional use, an intervening statement or a control-flow boundary prevents forwarding across that edge.

In a FIFO consumer the views stay connected to the popped slot until the physical transpose reads them. `SplitVectorKernel` keeps the handshakes and skips the transpose on the empty replay lane.

Direct stores accept either flat layout for a physical single row or column with elements narrower than 64 bits. Matrix conversion requires unpacked 8-, 16- or 32-bit elements. The backend defers repairable mismatches during frontend verification and rejects any residual mismatch before emitting `pto.tstore`.

## Example

(adapted from `tests/ut/ir/transforms/test_resolve_backend_op_layouts_pass.py::test_rewrites_column_vector_add_through_row_major_reshape`, with the Ascend910 backend active)

**Before**:

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def repro(
        self,
        data: pl.Tensor[[16, 256], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
    ) -> pl.Tensor[[16, 1], pl.FP32]:
        acc_0: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
            [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
        )
        acc_1: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.muls(acc_0, 0.0)
        chunk: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.load(data, [0, 0], [16, 256])
        tmp: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
            [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
        )
        partial: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.row_sum(chunk, tmp)
        updated: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.add(acc_1, partial)
        stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(updated, [0, 0], out)
        return stored
```

**After**:

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.InCore)
    def repro(
        self,
        data: pl.Tensor[[16, 256], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
    ) -> pl.Tensor[[16, 1], pl.FP32]:
        acc_0: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
            [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
        )
        acc_0_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(acc_0, [1, 16])
        acc_1_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.muls(acc_0_rm, 0.0)
        acc_1: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(acc_1_rm, [16, 1])
        chunk: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.load(data, [0, 0], [16, 256])
        tmp: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
            [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
        )
        partial: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.row_sum(chunk, tmp)
        acc_1_rm2: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(acc_1, [1, 16])
        partial_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(partial, [1, 16])
        updated_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.add(acc_1_rm2, partial_rm)
        updated: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(updated_rm, [16, 1])
        stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(updated, [0, 0], out)
        return stored
```

`tile.muls`, `tile.add`, and similar elementwise PTO ops require `row_major` inputs and output. Each constrained call is wrapped: the `[16, 1]` operand is reshaped to `[1, 16]` immediately before the call, the call runs in row-major form, and the result is reshaped back to `[16, 1]` so downstream code (`tile.store`, return type) keeps the user-visible shape. `tile.row_sum` is unconstrained, so its inputs and output are left as-is.

## Implementation

| File | Role |
| ---- | ---- |
| `include/pypto/ir/transforms/passes.h` (`ResolveBackendOpLayouts`) | Public C++ factory |
| `src/ir/transforms/resolve_backend_op_layouts_pass.cpp` | Mutator and pass body |
| `include/pypto/ir/transforms/pass_properties.h` (`kResolveBackendOpLayoutsProperties`) | Pass properties |
| `python/bindings/modules/passes.cpp` (`resolve_backend_op_layouts`) | Python binding |
| `python/pypto/pypto_core/passes.pyi` (`resolve_backend_op_layouts`) | Type stub |
| `tests/ut/ir/transforms/test_resolve_backend_op_layouts_pass.py` | Layout repair tests for vectors and matrices |

Layout constraints are registered per op via `BackendOpRegistryEntry::set_input_layout` / `set_output_layout` in `src/backend/ascend/pto_ops_elementwise.cpp` (e.g. row-major elementwise ops listed in `RowMajorOps()`, `tile.cast`, `tile.rsqrt`, `tile.cmps`, `tile.sort32`, `tile.mscatter`, ...).

`CheckSimpleOpLayoutClassified` requires exactly one layout rule for each entry in `kSimpleOps`. The `set_row_major_matrix()` rule applies only to flat Vec matrices and preserves the axes of broadcast coefficients and reduction results.

`tile.quant` and `tile.dequant` require ND source matrices and keep the scale and offset columns in their original layouts. `tile.gather` requires ND indices independently of the source matrix. Its fresh result follows the index shape. Mask gather keeps the source valid row count when it compacts columns. Compare gather writes indices and counts into separate row-major tiles.

The compiler prepares DN matrices for a two-dimensional `tensor.gather` on the last axis before expanding it into row slices or flat index arithmetic. It aligns physical loads, converts each DN operand once and uses the logical index shape for the output.

Both scatter forms update their ND destination in place. When another use or an explicit allocation can observe the original DN destination, the pass writes the converted result back to that destination. An unbound, single-use load needs no writeback.

The simple operator table uses the following classifications.

| Set | Meaning | Examples |
| --- | ------- | -------- |
| `RowMajorOps()` | The PTOAS lowering walks every operand and the result as one flat run of elements, so a `col_major` operand must be repaired first | `tile.add`, `tile.minimums`, `tile.neg`, `tile.xors` |
| `RowMajorMatrixOps()` | The first operand and result require row-major order when they are flat Vec matrices | `tile.row_expand_sub`, `tile.row_sum`, `tile.gather` |
| `LayoutAwareOps()` | The lowering reads the operand layout itself | `tile.matmul`, `tile.fillpad` |

The classification is per operator **family**: an operator and its scalar / carry variants address memory identically, so `tile.maximum`, `tile.maximums`, `tile.minimum` and `tile.minimums` all belong to the same set. Splitting a family is how a `col_major` carrier reached `pto.tmins` unrepaired and silently computed wrong numbers for every row but the first.

Key helpers in the pass source:

- `NeedsInputRepair` / `NeedsOutputRepair` — detect constrained `row_major` slots whose current tile layout is not row-major.
- `ConvertFlatVec` — pairs a view with a physical transpose.
- `RepairStore` — selects an existing ND result or converts the source to match the destination.
- `RewriteFunction` — bypasses non-`InCore` functions and the unconfigured-backend case before invoking the mutator.

## Pass Properties

| Property | Value |
| -------- | ----- |
| Required | SSAForm, IncoreTileOps, SplitIncoreOrch, TileOps2D |
| Produced | SSAForm, IncoreTileOps, SplitIncoreOrch, TileOps2D, NormalizedStmtStructure |
| Invalidated | — |

Each repair sequence temporarily wraps a previously single-statement op with extra `tile.reshape` assignments, which would break the canonical statement layout. To keep `NormalizedStmtStructure` intact across the pass, `ResolveBackendOpLayouts` invokes `NormalizeStmtStructure` on its own output before returning, so the property is **produced** rather than invalidated.

## Design Decisions

| Decision | Rationale |
| -------- | --------- |
| Drive layout requirements from `Backend::GetTileLayoutSpec` rather than hard-coded op lists in the pass | Each backend declares its own constraints next to its codegen registration. The pass stays backend-agnostic per `pass-context-config.md`; new constrained ops cost one `set_input_layout` call, not a pass edit. |
| Prefer `tile.reshape` for `[N, 1]` vectors | `[N, 1]` col-major and `[1, N]` row-major share the same flat memory, so reshape is cheaper and preserves the existing vector repair behavior. |
| Convert flat Vec matrices before splitting vector lanes | Memory planning sees the transpose scratch, and the empty lane can suppress the physical transpose. |
| Bypass when no backend is configured | Many tests build IR without selecting a backend. A no-op fast path keeps those green and avoids spurious mutations. |
| Skip non-`InCore` functions | Layout constraints apply to per-core elementwise execution; Orchestration and Group functions only contain calls to lower-level kernels and have nothing to repair. |
