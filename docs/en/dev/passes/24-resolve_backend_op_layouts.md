# ResolveBackendOpLayouts Pass

This pass repairs elementwise operands, explicit Vec layout changes and flat Vec stores. It runs after `InferTileMemorySpace` and before `ExpandMixedKernel`, then restores `NormalizedStmtStructure`.

## Overview

The active backend declares input and result layouts through `Backend::GetLayoutContract(call, assigned_result)`. For `tile.store`, the destination tensor determines the required layout. A contiguous ND matrix requires a row-major Vec tile. A DN matrix requires a column-major Vec tile. Both use `slayout=none_box`.

A `tile.transpose_view` swaps axes and layout while retaining the source bytes. For an ND input of shape `[16, 32]` containing consecutive values, the first row of the DN view of shape `[32, 16]` is `[0, 32, 64, ...]`. Copying the same bytes to a row-major buffer with `TMOV` would give `[0, 1, 2, ...]`.

**Requirements**:

- Run after `FlattenTileNdTo2D` (assumes 2-D tile ops).
- Function must be `InCore` — Orchestration / Group functions are skipped.
- The pass uses `PassContext::TryGetBackend()`. Outside a pass context it consults `BackendConfig`. If no backend is available, the pass leaves the function unchanged.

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

An unbound result of `tile.exp`, `tile.sqrt` or `tile.abs` can feed a single read-only ND operand in the same block. The replacement must preserve the dtype, physical shape and valid extents. An independent load, tile creation or valid-shape update may intervene. Another use, an explicit allocation, a write, a workspace operand or a control-flow boundary prevents this reuse. A matching unbound ND move can also reuse the result. On an ND matrix, `transpose_view → exp → sqrt → abs` needs one physical transpose before `exp` and a second only for a DN destination.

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

`tile.muls`, `tile.add`, and similar elementwise PTO ops require `row_major` inputs and output. Each constrained call is wrapped: the `[16, 1]` operand is reshaped to `[1, 16]` immediately before the call, the call runs in row-major form, and the result is reshaped back to `[16, 1]` so downstream code (`tile.store`, return type) keeps the user-visible shape. The ND input of `tile.row_sum` already satisfies its matrix requirement. The column result can remain DN.

## Implementation

| File | Role |
| ---- | ---- |
| `include/pypto/ir/transforms/passes.h` (`ResolveBackendOpLayouts`) | Public C++ factory |
| `src/ir/transforms/resolve_backend_op_layouts_pass.cpp` | Mutator and pass body |
| `include/pypto/ir/transforms/pass_properties.h` (`kResolveBackendOpLayoutsProperties`) | Pass properties |
| `python/bindings/modules/passes.cpp` (`resolve_backend_op_layouts`) | Python binding |
| `python/pypto/pypto_core/passes.pyi` (`resolve_backend_op_layouts`) | Type stub |
| `tests/ut/ir/transforms/test_resolve_backend_op_layouts_pass.py` | Layout repair tests for vectors and matrices |

### Operator layout contracts

`BackendOpRegistryEntry::set_layout_contract` accepts either a fixed contract or a function of `LayoutContext`. Both forms produce a list of alternative signatures. Every constraint in one signature applies together. Slots identify a positional argument or tuple result and a memory space. Scalar arguments and absent optional operands do not need repair.

| Operator | Vec inputs | Vec results |
| -------- | ---------- | ----------- |
| `tile.exp` | ND | ND |
| `tile.addsc` | ND source and carry at positions 0 and 2. Position 1 is a scalar. | ND |
| `tile.prelu` | ND source, slope and workspace on both targets | ND |
| `tile.sels` | ND mask and source. The workspace must be ND on A2/A3 and is unused on A5. | ND |
| `tile.gather` | ND matrix, ND indices, ND workspace on A2/A3 or unused workspace on A5 | ND |
| `tile.dequant` | ND source, ND or DN scale, offset in the scale layout | ND |
| `tile.transpose_view` | Any layout supported by the view | Transposed layout of the source |
| `tile.store` | Layout selected by the GM destination for flat matrices | No Vec result |

`ND()` and `DN()` each require one unboxed order. Use `OneOf{ND(), DN()}` to allow either order for the same slot, as in the scale operand of `tile.dequant`. An exact pattern also checks the fractal size, such as the 32-byte ZZ result of `tile.tmov_x2zz`. `SameAs` and `TransposeOf` relate slots without implying storage sharing. `Any` requires a reason. The registry validates fixed signatures at registration and generated signatures at query time. The Ascend inventory audit covers both table entries and custom emitters.

The resolver checks physical dimensions. A physical `[16, 32]` matrix with one valid row retains its matrix pitch. A physical `[1, 32]` vector can use either flat order where the instruction permits it.

`tile.quant` and `tile.dequant` require ND source matrices and keep the scale and offset columns in their original layouts. `tile.gather` requires ND indices independently of the source matrix. Its fresh result follows the index shape. Mask gather keeps the source valid row count when it compacts columns. Compare gather writes indices and counts into separate row-major tiles.

The compiler prepares DN matrices for a two-dimensional `tensor.gather` on the last axis before expanding it into row slices or flat index arithmetic. It aligns physical loads, converts each DN operand once and uses the logical index shape for the output.

Both scatter forms update their ND destination in place. When another use or an explicit allocation can observe the original DN destination, the pass writes the converted result back to that destination. An unbound, single-use load needs no writeback.

An unused workspace may still have a layout requirement. PTOAS 0.85 requires an ND workspace for `tile.prelu`, `tile.rem`, `tile.rems` and `tile.sel` on A5. It accepts a DN workspace for `tile.gather`, `tile.xor`, `tile.xors` and `tile.sels` on A5.

The fixed input query `get_input_tile_layout(name, index)` returns an order only when every signature requires the same flat order (ND or DN) independently of the call. It returns `None` for scalars, boxed layouts and call-dependent orders. For example, the gather source depends on the physical shape, while the indices always require ND. Use `backend.get_layout_contract(call)` on a backend instance to inspect all alternatives, including result slots.

A DN slice retains its parent's physical row count as the column pitch. The pass swaps the parent axes, offsets and valid extents together for `transpose_view`. It then applies the [Vec slice alignment check](21-canonicalize_tile_slice.md) to the surviving windows. For an FP32 parent of shape `[32, 64]`, offset `[8, 1]` is 160 bytes from the base and stays zero-copy. Offset `[1, 8]` is 1028 bytes from the base and needs one `TEXTRACT` for a vector read. Scalar accesses use the original parent coordinates so intervening writes stay visible.

For a single row or column, the parent still determines the pitch. A DN column is contiguous and can stay a view when aligned. Consecutive elements of a DN row are a full column pitch apart, even at offset `[0, 0]`. Vector readers receive a dense copy gathered with scalar reads and writes. The same rule applies to a column of the transposed parent.

An explicit transpose of a DN matrix window uses one `TEXTRACT` to produce an independent result. A layout conversion that preserves the logical axes extracts the window before `TTRANS`. Vector writes require a directly addressable, aligned window because writes to a temporary would leave the parent unchanged.

E5M2 quantization requests ND before reshaping consecutive groups of 32 columns. An input already placed in ND needs no copy.

The following functions implement layout repair.

- `PlanRepairs` identifies Vec inputs and results for which every alternative requires ND.
- `ConvertFlatVec` — pairs a view with a physical transpose.
- `RepairStore` — selects an existing ND result or converts the source to match the destination.
- `RewriteFunction` — bypasses non-`InCore` functions and the unconfigured-backend case before invoking the mutator.

### Migrating a backend extension

C++ extensions using the old layout API must update their registrations and rebuild. Replace the chain of `set_input_layout` and `set_output_layout` calls with one `set_layout_contract` call. For example, a unary operator with one ND input and one ND output can register the following contract on its existing entry.

```cpp
using namespace pypto::backend;
const LayoutSlot input{LayoutSlot::Kind::Input, 0, pypto::ir::MemorySpace::Vec};
const LayoutSlot output{LayoutSlot::Kind::Output, 0, pypto::ir::MemorySpace::Vec};
entry.set_layout_contract(LayoutContract{{{input, ND()}, {output, ND()}}});
```

Replace `GetTileLayoutSpec(name)` with `GetLayoutContract(call, assigned_result)` to inspect the applicable signatures. Use `GetInputTileLayout(name, index)` only for unconditional input orders. In Python, `None` from `get_input_tile_layout` does not guarantee that every layout is legal. For example, A5 `tile.cast` accepts DN for specific dense FP4 conversions. Query `get_layout_contract(call)` with the actual operands to select the applicable rule.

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
| Query the backend through `GetLayoutContract` | Simple and custom emitters declare their constraints at registration. The pass can query both targets with the same API. |
| Prefer `tile.reshape` for `[N, 1]` vectors | `[N, 1]` col-major and `[1, N]` row-major share the same flat memory, so reshape is cheaper and preserves the existing vector repair behavior. |
| Convert flat Vec matrices before splitting vector lanes | Memory planning sees the transpose scratch, and the empty lane can suppress the physical transpose. |
| Bypass when no backend is configured | Many tests build IR without selecting a backend. A no-op fast path keeps those green and avoids spurious mutations. |
| Skip non-`InCore` functions | Layout constraints apply to per-core elementwise execution; Orchestration and Group functions only contain calls to lower-level kernels and have nothing to repair. |
