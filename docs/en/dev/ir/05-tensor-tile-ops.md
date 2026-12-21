# Tensor and Tile Operators

Part of the [Operator System](05-operators.md) reference.

## TensorOp: N-Dimensional Tensor Operations

**Purpose**: General N-dimensional tensors with full broadcasting
**Type**: `TensorType` (arbitrary dimensions)
**Location**: `src/ir/op/tensor_ops/`
**Python API**: `from pypto.ir.op import tensor`

**Operations:** `tensor.add/sub/mul/div` (element-wise with full N-D broadcasting), `tensor.maximum/minimum` (element-wise max/min; rhs may be tensor or scalar — `ConvertTensorToTileOps` dispatches to `tile.maximum/minimum` or `tile.maximums/minimums` based on the rhs operand type), `tensor.set_validshape` (update valid-shape metadata without data movement; also reachable as `pl.set_validshape`), `tensor.sort32` / `tensor.mrgsort_format1` / `tensor.mrgsort_format2` (sorting; tensor-level counterparts of `tile.sort32` / `tile.mrgsort` — converted to tile ops by `ConvertTensorToTileOps`), `tensor.gather` (axis indexing with `dim`, or flat element indexing without `dim`; see below), `tensor.gather_mask` (mask-pattern gather; tensor-level counterpart of `tile.gather_mask`, with optional same-bit-width `output_dtype` — see [Mask patterns](#mask-patterns)), `tensor.scatter` (column scatter; the column-wise inverse of `tensor.gather`, MVP supports rank-2 inputs with `dim=-1` — `out[b, index[b, k]] = src[b, k]`, `index` same shape as `src` — and lowers to `tile.scatter` via `ConvertTensorToTileOps`), `tensor.scatter_mask` (mask-pattern row-scatter; tensor-level counterpart of `tile.scatter_mask`, expands a compact `input` tensor into the mask-marked columns of `dst` — see [Mask patterns](#mask-patterns)), `tensor.ci` / `tensor.arange` (contiguous integer sequence generation; lowers to `tile.ci`; also exposed at top level as `pl.arange`), `tensor.and/ands/or/ors/xor/xors/not/shl/shls/shr/shrs` (integer-only bitwise and shift ops. These are the registered *IR* names; the Python spellings for the three whose leaf is a Python keyword carry a trailing underscore -- `tensor.and_`, `tensor.or_`, `tensor.not_` -- and the printer emits that form so IR round-trips as valid Python; tensor-level counterparts of the matching `tile.*` ops. Both operands of a tensor-tensor form must have the same shape — there is no `tile.row_expand_and`, so broadcasting is rejected at type deduction rather than failing later in the pass. `tensor.not` is int16/uint16 only, matching `tile.not`/TNOT. Shifts keep the lhs element type; `and`/`or`/`xor` require matching 8/16/32-bit operand dtypes, and scalar forms use the same-width signless `iN` encoding required by their tile lowering. `ConvertTensorToTileOps` lowers nine of them 1:1, and synthesizes the `pto.txor` scratch operand for `tensor.xor`/`tensor.xors` so tensor-level callers never supply a `tmp`)

`tensor.view` is a metadata-only zero-copy shape/layout reinterpret. It is registered as a `TensorOp` passthrough in `ConvertTensorToTileOps`; PTO in-core codegen lowers it to `pto.make_tensor_view` over the original base pointer. Targets require rank at least 1 (DN requires rank at least 2). Orchestration shape reinterpret is normally ND-only and cannot also change layout. FP8E8M0 dynamic scale storage additionally permits an equal-element-count shaped alias between packed ND and `MX_A_ZZ` or `MX_B_NN`; orchestration preserves the same runtime tensor without calling `reshape`. Shape reinterpretation of a partially valid source is limited to either a packed ND leading-dimension collapse to 2D or a contiguous-prefix linear collapse to `[1, product(shape)]`; both require an explicit target `valid_shape`. These forms preserve the source tensor kind and backing metadata.

Flat gather reuses `pl.gather(src, index=idx)` (equivalently `pl.gather(src, idx)`):
`out = src.reshape(-1)[idx]`. The index is a 2D INT32 tensor or tile and can be
computed inside the kernel. The output is a Tensor with the index's shape and
valid shape, and the source's dtype (FP16/FP32/INT16/INT32). Indices must refer to
valid source elements; negative indexing and bounds checking are not provided.
A contiguous ND source still in GM lowers directly to `tile.mgather`, without
loading the entire source into UB. Both GM sources and indices may be local
`DistributedTensor` windows. Tile indices must be in Vec with an unboxed row-major
layout; non-Vec indices must be moved first, and transposed/boxed index layouts
are rejected before codegen. Physical index columns
must be a positive static multiple of 16 for FP16/INT16 sources, or 8 for
FP32/INT32, so both index and output rows are 32-byte aligned. This restriction
applies even to a single row and is checked at the flat-gather boundary, not
deferred to codegen. Pad the physical index tensor and use `pl.set_validshape`
for a narrower valid region; its valid row/column counts need not be aligned.
For example, FP16 with eight valid columns uses physical indices `[1, 16]`:

```python
indices = pl.set_validshape(padded_indices, 1, 8)
values = pl.gather(src, index=indices)  # Physical [1, 16], valid [1, 8].
```

An on-chip source lowers to `tile.gather`
with compiler-managed scratch; it must be static 2D row-major Vec with 32-byte-aligned
rows (or one row). Strided on-chip windows are packed first: `tile.extract` for
floating point, exact integer `tile.adds(..., 0)` for INT16/INT32. Proven packed
computed sources are reused without a copy; unknown storage still gets packed.
Specifying `dim` retains axis indexing (rank 2/3, any axis), and mask/compare
forms are unchanged. See [gather lowering](../passes/13-convert_tensor_to_tile_ops.md#flat-gather-lowering).

For plain `TensorType` operands, the supported Tensor-scalar arithmetic
operators (`adds`, `subs`, `muls`, `divs`, `fmods`, and scalar `maximum` or
`minimum`) and bitwise/shift operators (`ands`, `ors`, `shls`, and `shrs`)
create fresh storage but cannot create valid data in padding. Their results
therefore preserve the tensor operand's effective `valid_shape` while dropping
source alias, layout, stride, and padding metadata. This matches the existing
Tile-scalar rule and keeps a ragged tail narrow through Tensor-to-Tile lowering.
Scalar comparison and XOR (`cmp` and `xors`) remain excluded.

The ordinary arithmetic Tensor-tensor operators (`add`, `sub`, `mul`, `div`,
`fmod`, `maximum`, and `minimum`) also preserve the effective `valid_shape`
when both operands have identical physical shapes and their effective valid
regions are provably equal. The same exact-region rule applies to `and`, `or`,
`shl`, and `shr`. It needs no broadcast-axis mapping and agrees with the
corresponding Tile result contract; the result remains fresh storage and
therefore inherits no alias, layout, stride, or padding metadata. Comparison,
XOR, `part_*`, broadcasting, different valid regions, and direct distributed
window operands are not covered by this rule because their current lowering or
combination contracts require separate handling.

`pl.reinterpret_view(data, dtype, *, shape=None)` dispatches to the equivalent `pl.tensor` or `pl.tile` operator and returns the same kind. It is a zero-copy view over exactly the same bytes. General reinterpretation supports signed/unsigned 8/16/32/64-bit integers, FP16, BF16, and FP32; MX lowering additionally permits only the byte-identical INT8↔FP8E4M3FN/FP8E5M2 and UINT8↔FP8E8M0 pairs; packed FP4 additionally permits either FP4 format↔UINT8/INT8. With no `shape`, ND/row-major scales the last axis and DN/col-major scales the penultimate axis by the source/target byte-width ratio. An explicit shape must be byte-equivalent and fully static unless it is provably identical to the auto-inferred shape; a partial `valid_shape` only permits that auto-equivalent shape. Zero/null padding metadata is preserved, while dtype-dependent max/min padding is cleared. The initial executable path supports packed ND in-core tensors and packed flat (`none_box`) row/col-major tiles; DN tensor inference is available but Tensor-to-Tile lowering rejects it, and orchestration tensors support only same-shape packed-FP4↔UINT8/INT8 aliases.

Flat tiles may carry explicit strides when they exactly match the canonical
row/col-major strides of the full physical shape. This includes FP8 cast results
after FP4 decoding; no flattening reshape is needed before an INT8 byte alias.
Noncanonical strides, nonzero or dynamic tile start offsets, and explicit
strides on boxed MX-scale tiles remain unsupported.

FP4E2M1X2 ↔ UINT8/INT8 aliases on Ascend950 preserve carrier shape and byte
size. InCore tensors and tiles lower to dense address-backed 2D row-major Vec
storage with static UB offsets, using PYPTO or DSA_RP memory planning.
PTOAS Vec alias planning is unsupported; same-shape orchestration GM aliases are supported. Reshape the
byte view separately before aliasing back. See [FP4 UB decoding](../fp4.md#decode-a-uint8-carrier-through-a-ub-alias-ascend950)
for the contract and usage example.

**Example:**

```python
from pypto.ir.op import tensor

ib = IRBuilder()
with ib.function("tensor_example") as f:
    input_a = f.param("input_a", ir.TensorType([128, 64, 32], DataType.FP32))
    input_b = f.param("input_b", ir.TensorType([128, 64, 32], DataType.FP32))
    f.return_type(ir.TensorType([128, 64, 32], DataType.FP32))
    result = ib.let("result", tensor.add(input_a, input_b))
    ib.return_stmt(result)
```

## TileOp: Hardware-Optimized Tile Operations

**Purpose**: Hardware-optimized tile operations with explicit memory management
**Type**: `TileType` (tiles in unified buffers)
**Location**: `src/ir/op/tile_ops/`
**Python API**: `from pypto.ir.op import tile`

**Design**: Uses `TileType` (not separate `BlockType`) for consistency. Namespace `tile.*` + `TileType` clearly indicates hardware-optimized tile operations.

### Python implementation layout

The public entry points remain `pypto.ir.op.tile` and `pypto.language.tile`.
Their `tile_ops.py` modules re-export functions directly, preserving call
signatures and avoiding extra stack frames in source-location capture.
Both Python layers group implementations into the same private modules:

| Module | Responsibility |
| ------ | -------------- |
| `_tile_memory.py` | Allocation, load/store, initialization, and shape/view operations |
| `_tile_elementwise.py` | Element-wise arithmetic, comparisons, and scalar dispatch |
| `_tile_linalg.py` | Matrix products and MX quantization |
| `_tile_reduction.py` | Row/column reductions and broadcasts |
| `_tile_indexing.py` | Indexed gather/scatter, sorting, and merge sorting |
| `_tile_cross_core.py` | Block queries and AIV/AIC transfers |

The DSL's `_tile_common.py` holds the shared tensor type parameter used by
`store` and `mscatter`. Implementation modules must not import their own
`tile_ops.py` facade; shared helpers stay below the facade to avoid import
cycles. Add new operators to the matching implementation in each layer and
re-export them through the existing public modules.

### Operations

| Category | Operations | Description |
| -------- | ---------- | ----------- |
| **Memory** | `tile.get_block_idx` | Get hardware block index (→ ScalarType(DataType::UINT64)) |
| - | `tile.load` | TensorType → TileType (DDR to unified buffer) |
| - | `tile.store` | TileType → TensorType (Vec/Acc to DDR, also Mat to DDR on Ascend 910). Mat DMA copies equal-width elements through matching ND/DN or NZ layouts; flat transfers use complete 32-byte blocks. |
| - | `tile.move` | Move a tile between memory spaces (`target_memory`) — see [Result view of tile.move](#result-view-of-tilemove) |
| **Element-wise** | `tile.add/sub/mul/div` | Tile-Tile operations |
| - | `tile.adds/subs/muls/divs` | Tile-Scalar operations. A **constant** scalar operand adopts the tile's element dtype (a bare int literal is otherwise parsed as `index`, which no `pto.t*s` op accepts) — except a float literal on an integer tile, which keeps FP32 so promotion is preserved. An explicit `pl.const(v, dtype)` is a deliberate annotation and is left as-is, as is any non-constant expression; a non-constant `index` scalar (loop var, `pl.dim`) is rejected — convert it with `pl.cast`. Same rule for `tensor.*s`. |
| **Unary** | `tile.sqrt` | Element-wise square root |
| **Quantization** | `tile.tquant_mx` / `pl.quant_mx` | Ascend950 block-32 quantization returning `{quant, FP8E8M0 scale}`. `dtype` is FP8E4M3FN (FP16/BF16/FP32 source) or FP4E2M1X2 (FP16/BF16 source only). Axis1 maps `[M,K]` to FP4 `[M,K/2]`; axis0 maps `[N,K]` to `[K,N/2]`. Scales remain `[M,K/32]` / `[K/32,N]`. Requires a full valid region, `K % 64 == 0`, axis1 `M % 16 == 0`, axis0 `N % 32 == 0`; FP4 axis0 requires `N % 64 == 0` for the ISA carrier stride. `quant_scale_alg="ocp"` is the default; NV FP16/BF16 supports axis0 only. Packed FP4 uses the PYPTO or DSA_RP memory planner. [Pass 13](../passes/15-lower_composite_ops.md) emits TQUANT plus exponent X-to-ZZ TMOV. FP4 tile results need supported Mat→Left/Right placement before `matmul_mx`; `tensor.matmul_mx` also accepts native packed FP4 with logical M/K/N aligned to 16/64/16 (see [FP4](../fp4.md)). `pl.tile.quant_mx_raw` exposes native TQUANT and UINT8 exponents without these blocked-scale alignments: axis1 allows arbitrary positive M and K%32 (native FP4 K%64); static partial valid regions are supported (axis1 requires tight physical columns). Its workspaces are checked by physical capacity, not just valid extent. |
| **Transform** | `tile.slice` | Extract a sub-tile with static shape, optional dynamic valid_shape, and optional `drop_dims` (numpy-style rank reduction over static unit axes; result clamped to a 2D minimum) |
| - | `tile.extract` | Extract a sub-tile from `src` at `(index_row, index_col)` with TEXTRACT (Mat→Left/Right, Acc→Mat). The result's layout comes from `target_memory`'s implicit view, except `Left`/`Right`, which take the TEXTRACT-side L0 formats (these differ from `tile.move`'s TMOV-side ones). Acc→Mat FIXPIPE windows accept `dtype`, an optional `pre_quant` (literal multiplier, FP32 runtime multiplier, or packed INT64/UINT64 runtime control word) and `pre_relu`. The source window starts at a multiple of 16 columns (64-byte L0C alignment). ReLU runs before scaling. INT32→FP16 with a scale writes an on-chip dequantized window. On A5, pass a packed `Mem.Scaling` tile through `pre_quant` for per-column scaling. Word `k` scales column `k` of the original accumulator, including when `src` is a slice. The absolute starting column must be a constant multiple of 16. |
| - | `tile.extract_into` | `pl.tile.extract_into(dst, src, row, col)` lowers to this IR op. A5 standard TEXTRACT into an existing dense, full-valid Left/Right destination; returns the same storage. Unlike allocating `tile.extract`, the destination can be a dynamic L0 slot view. Does not support pitched half copies. |
| - | `tile.reshape` | Reshape tile to new dimensions (element count must match). Carries the source's `valid_shape` through without widening it — see [Reshape and the valid region](#reshape-and-the-valid-region) |
| - | `tile.reinterpret_view` | Zero-copy view with a different dtype and the same exact bytes; optional shape uses layout-aware inference (packed flat tiles only) |
| - | `tile.transpose` | Swap two axes of a tile and the corresponding valid extents |
| - | `tile.set_validshape` | Update valid-shape metadata without data movement |
| - | `tile.ci` | Generate contiguous integer sequence (start + k / start - k); dtype ∈ {INT16, INT32}; innermost dim != 1 |
| - | `tile.tri` | Generate a lower/upper triangular 0/1 mask with an INT32 diagonal offset; supports an optional partial `valid_shape`; maps to `pto.ttri`. |
| **Reduction** | `tile.row_*` / `tile.col_*` | Direction-specific reduction (`row_sum`/`row_max`/`row_min`/`row_prod` collapse the last axis; `col_*` collapse axis 0). There is no axis-parameterized reduction — the ISA has only direction-specific intrinsics (`pto.trowsum`, `pto.tcolsum`, …) |
| **Gather** | `tile.gatherb` | Gather 32-byte source blocks. Each UINT32 offset selects one block; each offset column expands to `32 / sizeof(output_dtype)` output elements, and valid shape expands identically. `output_dtype` defaults to the source dtype and may select another supported byte interpretation. Offset rows contain a positive multiple of eight entries. A sliced source must have a byte address provably aligned to 32 bytes; dynamic column offsets are rejected, while dynamic row offsets remain valid when the physical row stride preserves alignment. Maps to `pto.tgatherb`. |
| - | `tile.mgather` | Gather from a GM tensor into a fresh Vec or Mat tile. Vec output uses an INT32 index tile (`[1,R]`, or A5 `[R,1]`); Mat output uses ND-layout GM source and INT32 index tensors plus canonical NZ layout, with physical rows aligned to 16 and columns aligned to `C0 = 32 / sizeof(dtype)`. Mat output accepts a smaller 2D `valid_shape` for padded tails. `coalesce="row"` gathers complete rows, while `"elem"` flat-indexes elements and requires a same-dtype, contiguous-ND GM `scratch` tensor with at least as many elements as the physical output. `gather_oob` selects `undefined`, `clamp`, `wrap`, or `zero`. Payload dtypes are I8/U8/I16/U16/I32/U32/FP16/BF16/FP32, plus the A5-only FP8E4M3FN/FP8E5M2/HF8 forms. |
| **Scatter** | `tile.scatter` | Row-scatter `src` into `dst` at per-row indices (`pto.tscatter` index form; DPS — `dst` is in/out, the result aliases `dst`). `src`/`dst` dtype ∈ {I8, I16, I32, FP16, FP32, BF16}; `indexes` dtype ∈ {I16, I32}; element-size matching rule: 4-byte dst ↔ INT32, 2-byte dst ↔ INT16, 1-byte dst ↔ INT16. |
| - | `tile.scatter_mask` | Mask-pattern row-scatter: write each `src` row into the mask-marked columns of `dst` (DPS — `dst` is in/out). A PyPTO codegen form lowered to a `pto.tscatter` mask emission — **not** a distinct pto-isa instruction (unlike `tile.gather_mask`). See [Mask patterns](#mask-patterns). |

On Ascend950, `quant_mx` and `matmul_mx` may share the same InCore mixed task.
The compiler transports both quantized data and the FP8E8M0 scale directly over
V2C while retaining the scale's logical fractal-32 layout.

`tile.reshape` preserves dtype, element count, and the source's valid region (see below); `tile.reinterpret_view(data, dtype, *, shape=None)` changes dtype while preserving exact byte size. Without `shape`, it scales the physically contiguous axis using the source/target dtype byte widths and tile layout. Under PTOAS memory planning, it lowers to the aliasing PTO `treshape` primitive for both same-shape and width-changing views, except packed FP4E2M1X2↔UINT8/INT8 aliases: PTOAS 0.65 rejects that dtype in `treshape`, so these pairs require PYPTO or DSA_RP.

Packed `FP4E2M1X2` byte aliases require PYPTO or DSA_RP for tiles; PTOAS 0.65
rejects FP4 `treshape`. InCore tensor reinterpret operations lower to tile
aliases and require the same planners; same-shape orchestration FP4/byte aliases are also supported.
See [FP4](../fp4.md) for the carrier-unit contract and supported alias paths.

### A5 block sorting and merging {#a5-tile-sort}

The arguments to `pl.tile.sort32` and `pl.tile.mrgsort` select the instruction
at compile time. Counts and offsets can still vary at runtime.

| Tile call | Instruction | Work per call |
| --------- | ----------- | ------------- |
| `sort32(src, idx)` with optional `tmp` | `pto.tsort32` | Sort the input's valid region in blocks of 32. |
| `sort32(src, idx, repeat_times=n)` | `pto.vbitsort` (A5 only) | Sort exactly `n` blocks of 32. |
| `mrgsort(src, block_len=k)` | `pto.tmrgsort` format 1 | Merge runs in one tile, deriving the group count from its valid width. |
| `mrgsort(a, b, ..., tmp=t)` | `pto.tmrgsort` format 2 | Merge two to four tiles or views into a result sized by `t`. |
| `mrgsort(a, b, c, d, lengths=..., offsets=..., out_cols=...)` | `pto.vmrgsort4` (A5 only) | Merge two to four windows per group, with optional `repeat_times`. |

In PTOAS 0.80 the A5 VPTO template for a statically aligned `pto.tsort32`
already computes the repeat count from the valid width and emits `pto.vbitsort`.
For a runtime count of complete blocks, pass `repeat_times` directly. This
avoids relying on a VPTO template for a dynamic valid width. Both paths can
produce the same hardware instruction for a fixed count.

The two A5-only forms require no scratch tile. Omit `tmp` and `block_len`.
Call them in InCore code outside `pl.reg_scope()`. Both read and write
unified buffer (UB) tiles directly, outside `pto.vecscope`. In a VPTO module
containing either instruction, the compiler inlines `pl.reg_scope(auto_sync=True)`
regions and rejects `pl.reg_scope(auto_sync=False)`. Both the PyPTO and PTOAS
memory planners support kernel compilation. With PTOAS 0.80, PyPTO retains
the VPTO object but cannot call it from runtime orchestration.

Use single-row Vec tiles of static width. Each pair occupies 8 bytes,
with a UINT32 index in the second word.
The first word holds an FP32 score or an FP16 score with 16 bits of padding.
Thus one pair spans `w = 2` FP32 or `w = 4` FP16 storage elements.

`sort32(src, idx, repeat_times=n)` reads `32 * n` elements from matching
`[1, N]` score and UINT32 index tiles. Both inputs must have a valid row
with at least `32 * n` valid columns. Each group of 32 sorts
independently in descending order. Equal scores retain input order. The
result has `N * w` columns, of which `32 * n * w` are valid. When padding
a group, initialize both the extra scores and the corresponding indices
and include them in the valid region.

`mrgsort(src0, src1, src2, src3, *, lengths, offsets, out_cols, repeat_times=1, exhausted=False)`
merges descending runs of the same dtype. Equal scores favor the earlier
source. The seven operands of `tile.mrgsort_format2` are the four source
tiles, two four-element tuples and the repeat count. Lowering computes the
UB addresses and packs the instruction fields.

| Argument | Contract |
| -------- | -------- |
| `lengths` | Supply 1–4095 pairs per enabled source. Enable the first two, three or four sources. Only literal trailing zeros disable sources. Runtime lengths must stay positive. |
| `offsets` | Count storage elements from each source base. Each active window must start on an 8-byte boundary and fit within the source's valid columns. For disabled sources pass an existing tile and zero offset. |
| `repeat_times` | Both ops accept 1–255 groups. Unless the merge count is statically 1, supply four equal-length, contiguous runs in one tile and use `exhausted=False`. The next group advances by `w * sum(lengths)` columns and produces a separate run. |
| `out_cols` | A static, positive multiple of `w`. Reserve at least `w * repeat_times * sum(lengths)` columns even with early exhaustion. This many columns are valid after a complete merge. |
| `exhausted=True` | Stop when any source runs out. Use one group. The guaranteed valid prefix is `w * min(active_lengths)` columns. The actual count depends on the scores and is not returned. |

The compiler checks known bounds and alignment. For runtime integer
operands the caller must uphold these limits on every invocation. Align
block sort inputs and all destination addresses to 32 bytes.

For 192 candidates padded to 256, the following fragment inside
`@pl.jit.incore` uses FP32 `values` and UINT32 `indices`. Eight groups
become two runs of 128 pairs and then one run of 256 pairs.

```python
pairs = pl.tile.sort32(values, indices, repeat_times=8)
runs = pl.tile.mrgsort(
    pairs, pairs, pairs, pairs,
    lengths=(32, 32, 32, 32), offsets=(0, 64, 128, 192), out_cols=512, repeat_times=2,
)
merged = pl.tile.mrgsort(
    runs, runs, runs, runs,
    lengths=(128, 128, 0, 0), offsets=(0, 256, 0, 0), out_cols=512,
)
```

For 512 valid FP32 columns, `pl.tile.mrgsort(pairs, block_len=64)` also
performs the first merge round. The window form above reads the two final
runs directly from one tile. If the input already contains sorted runs,
start with `mrgsort`. For `sort32` without `repeat_times`, a dynamic or
non-32-aligned valid width requires [scratch space](../passes/38-init_memref.md)
at level 3.

### Accumulator and DMA writeback {#per-column-fixpipe-writeback}

For convolution GM output, declare the physical layout on the destination tensor.
Ascend950 accepts `pl.NHWC`, `pl.NCHW`, and `pl.NCDHW`. Ascend910 accepts
`pl.NC1HWC0` with a complete inner channel block. For example, given a
`[32, 32]` INT32 Acc and `out: pl.Out[pl.Tensor[[1, 64, 2, 32], pl.FP16, pl.NCHW]]`,
`pl.tile.store(acc, [0, 16, 0, 8], out, shapes=[1, 32, 2, 16], pre_quant=0.5)`
writes channels 16–47 and columns 8–23. Offsets and sizes follow the declared
axis order. Omitting `shapes` selects the full destination shape. With a per-column
scale tile, convolution stores require the default `atomic`, `cache` and `st_phase` settings.
The A2/A3 ISA also supports
`NDC1HWC0`; lowering and verifying its implicit C0 dimension is tracked in [PTOAS #1807](https://github.com/hw-native-sys/PTOAS/issues/1807) for v0.79.

`pl.store(tile, offsets, out, ...)` and `pl.tile.store(tile, offsets, out, ...)` both emit
`pto.tstore` and return `out`. The source memory and the destination dtype select the transfer.

| Source and control | Ascend 910 (A2/A3) | Ascend 950 (A5) |
| ------------------ | ------------------ | --------------- |
| Vec DMA | Equal-width transfers, including whole NZ boxes | Also supports native 8-bit floating-point types in NZ |
| Mat DMA | ND, DN and NZ. Flat DMA uses whole 32-byte blocks and a unit-stride inner axis | PTOAS accepts Vec and Acc sources |
| Acc, unscaled | FP32 → FP32, FP16 or BF16. INT32 → INT32 | Same |
| Acc, scalar or per-column scale | FP32 → INT8 or UINT8. INT32 → INT8, UINT8 or FP16 | FP32 → INT8, UINT8, FP16, BF16, FP32, FP8E4M3FN or HF8. INT32 → INT8, UINT8, FP16 or BF16 |
| Packed per-column controls in `Mem.Scaling` | 2 KiB (256 words) | 4 KiB (512 words) |
| Store cache hints | Default | `NORMAL_FIRST_VICTIM`, `NORMAL_LAST_VICTIM`, `NORMAL_PERSISTENT`, `NOT_ALLOC_CLEAN` |

Use a Python number or an FP32 scalar for a common multiplier, or a typed INT64/UINT64 scalar
for a packed hardware word. For independent columns, load one packed INT64/UINT64 row into
Mat and move it to `pl.Mem.Scaling`. Pad the physical width to a multiple of 16 and supply
at least one valid word per valid Acc column. Use the PYPTO or DSA_RP planner for FBUF allocation.

For an ND matrix in a higher-rank output, pass the partition shape with one element on each
leading axis, for example `[1, rows, cols]` at `[batch, row, col]`. An Acc-to-NZ write starts on a destination C0 boundary. One C0 block can update an
in-bounds row window. A write spanning multiple C0 blocks covers all rows of one panel.
The valid Acc column count may be a runtime expression when the compiler can prove its alignment
and that the source and destination windows fit. A zero-width ordinary store leaves GM untouched.

Use `pre_relu=True` for ReLU before scaling. `st_phase=pl.STPhase.Partial` checks a final
producer's unit flag and `pl.STPhase.Final` clears it. On A2/A3 and A5, PTO-ISA also supports
both phases with per-column controls. PyPTO emits the phase on the per-column `pto.tstore`;
PTOAS 0.80 assembles the default phase and rejects the phased form.
See [PTOAS #1808](https://github.com/hw-native-sys/PTOAS/issues/1808).

Atomic addition uses the converted GM dtype. Its supported destinations are
FP32, FP16, BF16, INT32, INT16 and INT8, subject to the transfer's own dtype rules.

A5 uses the sign, exponent and upper ten fraction bits of the FP32 coefficient for conversion
to FP16, BF16, INT8, UINT8 or FP32. FP32 accumulator values can overflow a floating-point
destination to infinity. INT32 accumulator values saturate to the finite FP16 or BF16 range.
Integer destinations round to nearest even and saturate before an optional atomic addition.

`pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant=scale)`
writes a converted NZ Mat tile for reuse by Cube. Use
`pl.tile.assemble(mat, acc, [row, col], pre_quant=scale)` to insert the converted
window in an existing noncompact NZ Mat tile. Use fully valid Acc rows. The valid width and column offset must both
be aligned to 32 destination bytes, including a runtime column offset. The first scale
word applies to the first source column. Both Mat operations accept
`pre_relu=True` to apply ReLU to the accumulator before conversion.

On Ascend910, packed INT32-to-INT16 writeback uses bits 35:32 of each INT64/UINT64 control word.
The arithmetic right shift is that field plus one. A Python number or FP32 scalar selects a multiplier.
On Ascend950, `tile.move` also accepts `slayout=pl.TileLayout.none_box` with a row-major (ND)
or column-major (DN) `blayout`; the destination pitch must be a multiple of 32 bytes.
A whole Acc-to-Mat move can consume a final accumulator with `st_phase=pl.STPhase.Partial`
to leave its unit flag set, or `pl.STPhase.Final` to clear it. PTO-ISA exposes phased Acc-to-Mat TINSERT and TEXTRACT.
PTOAS 0.79 discards their phase; PyPTO therefore exposes it only on the whole-tile move.
On A5, PyPTO emits FP32-to-HiF8 TEXTRACT for an Acc window written to Mat with `tile.extract`,
or to a single Vec lane with `tpush_to_aiv(..., split=0, src_offset=...)`. Both take a scalar
or per-column Scaling tile through `pre_quant`. PTOAS 0.79 rejects these conversions during assembly.
See [PTOAS #1809](https://github.com/hw-native-sys/PTOAS/issues/1809) and [#1810](https://github.com/hw-native-sys/PTOAS/issues/1810).

On Ascend910 and Ascend950, pass a scalar such as `pre_quant=0.25` to apply the same scale across the accumulator when moving INT32 Acc to FP16 Mat.
Ascend910 supports INT32 to FP16, INT8 or UINT8, and FP32 to INT8. Ascend950 supports INT32 or FP32 to FP16, BF16, INT8 or UINT8, and FP32 to HF8 or FP8E4M3FN.
Pass an FP32 scalar to set the scale at runtime, or an INT64/UINT64 scalar to supply its packed FIXPIPE control word.
After changing the Acc valid shape with `pl.tile.set_validshape`, pass the returned handle to the scaled move. The Mat result inherits that valid region.

### Row-wise integer dequantization (Ascend910 and Ascend950)

| Operation | Inputs | Result |
| --------- | ------ | ------ |
| `tile.dequant` | Row-major signed INT8 or INT16 tile and FP32 scale and offset column tiles | FP32 tile with the same physical and valid shapes as the source |

`pl.tile.dequant(src, scale, offset)` emits `pto.tdequant`. Each valid
element is `(float(src[i,j]) - offset[i,0]) * scale[i,0]`. Scale and
offset use the first column of each valid row, including for wider row-major or column-major
parameter tiles such as `[rows, 8]`. Their valid row counts match the source.
They must share their physical shape and layout because the PTO ISA
intrinsic uses one template type for both.
Coefficient views, including reshapes and subviews with explicitly narrowed valid
shapes, are copied into matching FP32 column tiles with aligned physical row
counts before lowering. The copies read only the valid coefficient values using
the original view's pitch.

The A5 instruction reads full 64-element source vectors, including the
last partial vector. Both backends require a 32-byte-aligned physical row.
Ascend910 masks the tail using the valid width. On Ascend950 the final vector read must fit the source allocation.
Either pad the row width or reserve unused rows after the final valid row.
For a `[16, 96]` tensor, `pl.tile.load(src, [0, 0], [16, 128], valid_shape=[16, 96])`
allocates the required tile width and reads the 96 valid columns.

### Result view of `tile.move`

The deduced result `TileView` splits by field:

| Field | Source of the result value |
| ----- | -------------------------- |
| `blayout` / `slayout` | The **destination** space's implicit layout wherever it has one of its own (`Mat`, `Acc`, `Left`, `Right`, `LeftScale`, `RightScale`); for the flat spaces (`Vec`, `Bias`, …) the source tile's effective layout carries over. A `blayout` / `slayout` kwarg overrides either |
| `fractal` | The **destination** space's boxing granularity: `Acc` (L0C, NZ-boxed) is 1024, MX scale tiles are 32, everything else 512. A byte-valued MX-scale Vec-to-Vec reorder or Vec-to-Mat cross-core staging move is the narrow exception: it preserves the source's 32-byte scale boxes |
| `valid_shape` / `pad` | Carried over from the source |
| `stride` / `start_offset` | Dropped — the destination is a dense buffer |

The layout comes from the destination because it describes how that buffer is
boxed; `tile_view_semantics::GetImplicitTileLayout` supplies it. `Right` needs a
local override — L0B requires `blayout=row_major` even for an `[N, 1]` shape,
whose implicit `blayout` is `col_major`.

`tile.move` stamps the destination `memory_space` itself (see the `TileType`
contract in [Types](02-types.md#tiletype)), so a result view matching the
destination's implicit view collapses to `nullopt` — the same per-space view
[`InferTileMemorySpace`](../passes/22-infer_tile_memory_space.md) refreshes a
retyped tile to.

`tile.move` is not in-place safe: within one memory space, its source and result
must resolve to distinct addresses. The PyPTO and DSA-RP planners enforce this
constraint, and baked-address PTO codegen reports an error if an explicit
MemRef binding or hand-built IR still presents a same-address move.

### Shared storage and result views

Under PTOAS memory planning, variables with different shapes or layouts can
share one MemRef. Each variable retains its own `TileType`: sharing storage
does not make the variables' shapes identical. For ordinary tile outputs,
including tuple outputs and copies that merge `if` branches, codegen selects a
destination view matching the result variable's type. For example, a `[32, 1]`
result sharing storage with a `[1, 32]` allocation is written through a
`[32, 1]` view. Later uses of that result retain the selected view.

When a new destination view is needed, codegen emits `pto.treshape` over the
existing storage without adding an allocation. The destination's effective
`valid_shape` must then be known at compile time, because `pto.treshape` has no
runtime valid-extent operands. Existing compatible bindings, including those
with dynamic valid extents, follow their original path. In-place operations,
explicit view operations, and `tile.set_validshape` retain their own binding
semantics. This handling does not add support for arbitrary dtype or layout
conversions; the existing operation and PTO view restrictions still apply.

Under PTOAS planning, codegen rejects a new destination `pto.treshape` if either
the selected storage or the result uses packed `FP4E2M1X2`. Use `PYPTO` or
`DSA_RP` addressed memory planning for these shared aliases. A destination whose
physical configuration already matches remains usable without an additional view.

### Reshape and the valid region

A reshape is a zero-copy view, so it cannot invent data: `tensor.reshape` and
`tile.reshape` share one rule that carries the source's `valid_shape` into the
target shape and never widens it. A valid region is an origin-anchored box, so
not every source region survives a repartition — the rule maps what it can:

| Source region | Result |
| ------------- | ------ |
| Fully valid | `new_shape` — canonicalized away, so no view survives and no existing program changes |
| Provably empty | An all-zero box |
| Only full unit axes added / removed | Surviving axes map 1:1; an arbitrary rectangle is preserved exactly |
| One the target shape cuts the same way | The box of `new_shape` spanning those same cells, if one exists |
| Anything else | **Rejected** — `valid_shape` cannot describe the reshaped region |

The last rule reads the region as the **runs** of elements it fills.
Neighbouring source axes stay in one run while the lower one is fully valid or
the upper one is pinned to a single coordinate; anywhere else the upper axis's
stride survives into the region and cuts it. Each run then holds a flat prefix
of its own volume, and the region maps exactly when `new_shape` groups its own
dimensions into the same runs and each prefix falls on a dimension boundary
there. For a static region the rule is **exact**: it accepts if and only if some
box of `new_shape` denotes the very same cells.

So `[8, 16]` valid `[5, 16]` is the one-run case (a flat prefix of 80 cells): it
maps to `[16, 8]` valid `[10, 8]` and to `[128]` valid `[80]`, while `[4, 32]` is
rejected — 80 cells is not a whole number of 32-wide rows. `[2, 2, 2]` valid
`[2, 1, 2]` is the two-run case `2 | 4` — flat cells `{0, 1, 4, 5}`, no prefix at
all — which `[2, 4]` spells as valid `[2, 2]` and `[8]` cannot spell, having no
dimension boundary every 4 elements. `[8, 16]` valid `[8, 5]` cuts into `8 | 16`
and `[16, 8]` cannot regroup that way, so it is rejected. `tensor.reshape`'s
optional third `valid_shape` operand may only *narrow* the derived region, never
claim data outside it.

A symbolic extent narrows what the rule can prove, but does not by itself
reject. **Any** run may carry a symbolic *valid* extent through unchanged, onto a
dimension of its own run whose step is exactly that run's trailing volume — so
`[4, 2, 8]` valid `[v, 1, 8]` maps to `[4, 16]` valid `[v, 8]` even though it
cuts into the two runs `4 | 16`. What has to be static is the *physical* geometry
the region is measured against: the target extents, the extents below each run's
free axis, the free axis itself on the symbolic path (its dimension must be
provably wide enough), and — once the region cuts into more than one run — each
run's volume. Anything less is rejected rather than guessed.

An **identity** `tile.reshape` — one whose target shape equals the source's —
additionally keeps the source's layout triple (`blayout` / `slayout` / `fractal`) and its
resolved memory space, instead of re-deriving the layout from the shape. Re-deriving
yields the space-agnostic flat layout, which `NormalizeImplicitTileView` rescues only for
a view that collapses; an Acc box that is narrowed, padded, or declared `compact` never
collapses, so the flat layout would stick and its reader would walk L0C as a plain
row-major buffer (issue #2470).

**Data Flow:** `TensorType (DDR) → tile.load → TileType (Unified Buffer) → tile.{ops} → TileType → tile.store → TensorType (DDR)`

### Mask patterns

`*.gather_mask` / `*.scatter_mask` use a compile-time `MaskPattern` (`pl.tile.MaskPattern`, integer values 1–7, matching the hardware `VREDUCEv2` pattern modes) to mark a per-row subset of columns (names read **right-to-left**, rightmost bit = column 0). The same mark set drives the two ops in opposite directions. **`gather_mask`** *selects & compacts*: it reads the marked columns of a wide input into the leading columns of a narrower output (`out_cols = cols / stride`); this is a real pto-isa instruction (`pto.tgather` mask form), supported on A2/A3 **and A5**. **`scatter_mask`** *places & expands*: it writes a compact input into the marked columns of a wider `dst` (`dst_cols = cols * stride`), leaving unmarked columns at their prior `dst` value (DPS); this is a **PyPTO codegen-level form, not a distinct pto-isa instruction** — there is no `pto.tscatter` mask instruction (unlike gather) — and PyPTO emits it for A2/A3 / CPU-sim style lowering paths. E.g. for `[a0 a1 a2 a3 a4 a5 a6 a7]`: gather `P0101 → [a0 a2 a4 a6]`; scatter of `[s0 s1 s2 s3]` `P0101 → [s0 · s1 · s2 · s3 ·]` (`·` = preserved `dst`).

| Pattern | int | Marks column `c` when | Marked columns | Stride |
| ------- | --- | --------------------- | -------------- | ------ |
| `P0101` | 1 | `c % 2 == 0` | 0, 2, 4, … | 2 |
| `P1010` | 2 | `c % 2 == 1` | 1, 3, 5, … | 2 |
| `P0001` | 3 | `c % 4 == 0` | 0, 4, 8, … | 4 |
| `P0010` | 4 | `c % 4 == 1` | 1, 5, 9, … | 4 |
| `P0100` | 5 | `c % 4 == 2` | 2, 6, 10, … | 4 |
| `P1000` | 6 | `c % 4 == 3` | 3, 7, 11, … | 4 |
| `P1111` | 7 | always | all | 1 |

The last dim must be divisible by the stride. `gather_mask` also accepts an optional same-bit-width `output_dtype` (bit-reinterpret, not a value cast). Reference: gather selection is `MaskSelect` in `pto-isa` `include/pto/cpu/TGather.hpp`; pypto type deduction in `src/ir/op/tile_ops/gather.cpp` (gather) / `src/ir/op/tile_ops/scatter.cpp` (scatter).

### Example Usage

```python
from pypto.ir.op import tile

ib = IRBuilder()
with ib.function("tile_computation") as f:
    input_a = f.param("input_a", ir.TensorType([128, 128], DataType.FP32))
    input_b = f.param("input_b", ir.TensorType([128, 128], DataType.FP32))
    output = f.param("output", ir.TensorType([128, 1], DataType.FP32))
    f.return_type(ir.TensorType([128, 1], DataType.FP32))

    # Load, compute, reduce, store
    tile_a = ib.let("tile_a", tile.load(input_a, [0, 0], [32, 128]))
    tile_b = ib.let("tile_b", tile.load(input_b, [0, 0], [32, 128]))
    tile_mul = ib.let("tile_mul", tile.mul(tile_a, tile_b))
    tile_sqrt = ib.let("tile_sqrt", tile.sqrt(tile_mul))
    # row_sum collapses the last axis -> [32, 1]. Its scratch tile must have
    # the same dtype and rank and be at least as large as the input in every dimension.
    tmp_tile = ib.let("tmp_tile", tile.create([32, 128], DataType.FP32))
    tile_sum = ib.let("tile_sum", tile.row_sum(tile_sqrt, tmp_tile))
    result = ib.let("result", tile.store(tile_sum, [0, 0], output))
    ib.return_stmt(result)
```

### A5 row-wise quantization

`tile.quant(src, scale[, offset])` returns an 8-bit Vec tile with the source
physical and valid shape. The source is FP32, unboxed and row-major, with a
physical column count divisible by 32. The native load reads 64 FP32
elements per repeat, so the physical width must cover the valid width rounded
up to 64. When the valid width is dynamic, the physical width must be a multiple
of 64. A padded tile load can preserve a smaller logical width via `valid_shape`.
Scale and optional offset are column-major unboxed FP32 column tiles with one value per valid
source row. Both parameter tiles must share the same physical type.

The symmetric form uses `pto.tquant` with `INT8_SYM` and rounds and saturates
`src * scale` to INT8. The asymmetric form uses `INT8_ASYM` and rounds and
saturates `src * scale + offset` to UINT8. Both use round-to-nearest-even.

## Typed Buffer elementwise recipes

`backend/common/buffer_elementwise_recipes` is the shared production table for
logical-to-Buffer conversion, explicit operand contracts, and native mnemonics.
`LowerTileToBuffer` selects a typed recipe and creates a real Buffer call. Direct
PTO emission reads that same recipe; it does not reconstruct Tile IR, invoke
legacy callbacks, or choose storage. The table is deliberately separate from
legacy backend callback registration.

| Logical operation | Buffer operation | Native instruction | Inputs |
| ----------------- | ---------------- | ------------------ | ------ |
| `tile.add` | `buffer.add` | `pto.tadd` | 2 |
| `tile.mul` | `buffer.mul` | `pto.tmul` | 2 |
| `tile.sub` | `buffer.sub` | `pto.tsub` | 2 |
| `tile.div` | `buffer.div` | `pto.tdiv` | 2 |
| `tile.maximum` | `buffer.maximum` | `pto.tmax` | 2 |
| `tile.minimum` | `buffer.minimum` | `pto.tmin` | 2 |
| `tile.abs` | `buffer.abs` | `pto.tabs` | 1 |
| `tile.exp` | `buffer.exp` | `pto.texp` | 1 |
| `tile.sqrt` | `buffer.sqrt` | `pto.tsqrt` | 1 |
| `tile.neg` | `buffer.neg` | `pto.tneg` | 1 |
| `tile.relu` | `buffer.relu` | `pto.trelu` | 1 |
| `tile.log` | `buffer.log` | `pto.tlog` | 1 |
| `tile.recip` | `buffer.recip` | `pto.trecip` | 1 |
| `tile.adds` | `buffer.adds` | `pto.tadds` | buffer, scalar |
| `tile.subs` | `buffer.subs` | `pto.tsubs` | buffer, scalar |
| `tile.muls` | `buffer.muls` | `pto.tmuls` | buffer, scalar |
| `tile.divs` | `buffer.divs` | `pto.tdivs` | buffer, scalar |
| `tile.maximums` | `buffer.maximums` | `pto.tmaxs` | buffer, scalar |
| `tile.minimums` | `buffer.minimums` | `pto.tmins` | buffer, scalar |
| `tile.lrelu` | `buffer.lrelu` | `pto.tlrelu` | buffer, scalar |
| `tile.full` | `buffer.full` | `pto.texpands` | scalar |

Every call has its destination as the final operand and returns `Void`. Sources
read data and metadata; destinations write active data and read metadata. This
is not a whole-allocation initialization guarantee. All buffer operands need identical
physical descriptors; broadcasting and partial-combine semantics are separate
recipes. These operators are compiler-internal, not new public DSL functions.

Recipes other than `add` and `mul` require FP32, rank 1 or 2, static
valid extents, dense row-major Vec storage, `none_box`, fractal 512, and no padding
or compact mode. Their dtype contract does not inherit FP16 support from the
native descriptor formatter. `add`/`mul` require FP16/FP32/INT32 operands.
Automatic conversion and ordinary GM transfers support static rank-2
FP16/BF16/FP32/INT32 descriptors; BF16 arithmetic requires a separate native
recipe. Both Ascend910 and Ascend950 use these contracts.

The public `tile.full` wrapper accepts both numeric literals and parsed scalar
constants, so positional and keyword fill values agree. Integer placeholders
use `ConstFloat` for a floating destination; explicitly typed constants keep
their declared dtype until lowering. The Python printer emits `tile.full` fill
constants as `pl.const(value, dtype)` so print-to-parse roundtrips preserve the
fill dtype independently of the tile dtype. Runtime fill values remain invalid.

On Ascend950 the Tile backend fills an INT64 or UINT64 tile with scalar element stores. The A5 vector broadcast instruction supports integer elements up to 32 bits.

At the Buffer-call boundary, scalar operands must match the destination element
dtype and have no memory effects. Before constructing that call, lowering converts
supported source scalar expressions using explicit `Cast` expressions for signed integers,
INDEX, FP16, BF16 and FP32; INDEX uses an intermediate INT64 cast. Other
scalar source types remain unsupported. `tile.full(shape, dtype=..., value=...)`
consumes shape/dtype when selecting its destination, then emits
`buffer.full(value_f32, destination)`. Codegen performs no scalar type repair:

```python
# Logical input: result = tile.adds(value, count_i32)
scalar_f32 = ir.Cast(count_i32, DataType.FP32, span)
# Buffer IR diagnostic notation; the internal op has no public DSL wrapper.
buffer.adds(value_buffer, scalar_f32, result_buffer)  # -> Void
```

`div`, `log`, and `recip` preserve the optional boolean `high_precision` kwarg.
The recipe selects the corresponding native precision attribute; false uses
the native default. No implicit workspace, copy, or allocation is introduced.
`recip` requires source and destination storage to be disjoint. Construction
rejects one handle used in both positions. `BufferIR` verification checks placed
ranges across different handles for every table recipe: partial overlap is
rejected, and equal complete windows are accepted only by exact-in-place recipes.
Distinct addressless allocations are disjoint; unknown provenance or placement
requires a later recipe. Constant scalar address definitions are evaluated with
memoization and integer-width checks. Direct emission consumes this verified
contract without performing allocation or alias analysis.

Table recipes accept dense descriptors whose valid extents are static or
runtime (`-1`); the native instructions read each handle's current valid
metadata, which must agree across operands at execution time.

Integer/bitwise operations, `rsqrt` and its optional workspace,
partial combines, broadcasts, reductions, random generators and other layouts
remain separate migration work. The public
`backend.get_buffer_elementwise_recipe_names()` API returns a sorted independent
snapshot from this actual table. A listed name denotes the restricted recipe
above, not every form of that logical operator. Tests exercise public lowering,
binary round trips, BufferIR verification, explicit destination identities, and
native compilation; they do not substitute for numerical device acceptance.

## Ascend950 MX storage requirements {#ascend950-mx-storage}

The [asc_mmad_mx specification](https://asc.gitcode.com/api/SIMD-API/c_api/cube_compute/mmad_compute/asc_mmad_mx.html) defines the hardware contract in logical element counts, not packed FP4 carrier bytes.

- Instruction M/N are valid extents; only their storage dimensions are rounded up to multiples of 16. The instruction K must be aligned to 64. For a K tail, zero-pad A and B, use the padded K as the valid K, and provide scales for all K/32 groups.
- The instruction fields accept 0 through 4095; zero is a hardware NOP. PyPTO requires nonempty valid extents (1–4095, with K a multiple of 64). Symbolic valid extents must obey the same contract.
- L0A/L0B data fractals are 16×32 / 32×16 for FP8, and 16×64 / 64×16 for FP4. FP32 Acc uses 16×16, and E8M0 scales use 16×2 / 2×16. FP4's stricter PyPTO staging constraints are not hardware M/N alignment requirements.
- A/B addresses require 1024-byte alignment for FP8 or 512 for FP4; Acc requires 1024 and Bias 64. Each scale address is the paired data byte address divided by 16. L0A/L0B each have 64 KiB, their scale buffers each 4 KiB, L0C 256 KiB, and Bias 4 KiB. These storage requirements apply to allocation and placement, not shape deduction.

For FP8 B-side transposed staging, [asc_copy_l12l0b](https://asc.gitcode.com/api/SIMD-API/c_api/cube_datamove/cube_compute_load/asc_copy_l12l0b_2d_arch_3510.html) has stricter transfer granularity than the MX instruction. The Tensor path keeps the necessary 32-column storage padding; the Tile path can use native 16-column storage with a compatible staging layout.

Tensor lowering derives FP8 RHS storage from producer and consumer layouts. A flat FP8 Vec tile
requires a 32-byte pitch, so casts and transposes allocate legal inputs and outputs before the MX
bridge. Dense GM reshapes load the reshaped view directly; row-major on-chip reshapes with complete
byte pairs repack the bytes into the new padded pitch. Identity reshapes retain the underlying
storage. A GM handle keeps its original descriptor; vector and cube consumers of a shared value
use separate loads or legal views, rather than inheriting one another's storage pitch. Transposition
also swaps the valid extents, and pointwise operations harmonize their padded operands without
widening the logical result. B and its scale share physical N, while valid N remains the original
logical extent.

## Loading MX scales into an existing tile

On A5, `tile.gather_row(dst, src, dst_offset, src_offset, shapes)` loads a
dense `MX_A_ND` FP8E8M0 source into a window of an existing A/ZZ Mat tile.
Offsets use `[row, group]` and `transpose` must be `False`. `shapes` and
`valid_shape` describe the transfer. The result aliases the entire
destination and each write preserves its other windows. A distributed
source uses the current rank's local tensor.

The source and destination must be fully valid and packed. Each transfer
must cover all groups and complete 16×2 scale boxes. Both group offsets
are zero. The destination row offset is static and aligned to 16. The
caller ensures a dynamic source row offset is in bounds.

For a B scale assembled from two disjoint 128-row cache pages, load both
pages as A/ZZ and then use `tile.transpose_view` to obtain the B/NN view
of the same bytes:

```python
src = pl.tensor.view(k_scale, [cache_rows, 4], layout=pl.MX_A_ND)
scale_zz: pl.Tile[
    [256, 4], pl.FP8E8M0, pl.Mem.Mat,
    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
] = pl.tile.create([256, 4], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
scale_zz = pl.tile.gather_row(scale_zz, src, [0, 0], [page0 * 128, 0], [128, 4])
scale_zz = pl.tile.gather_row(scale_zz, src, [128, 0], [page1 * 128, 0], [128, 4])
right_scale = pl.tile.move(pl.tile.transpose_view(scale_zz), target_memory=pl.Mem.RightScale)
```

Each `gather_row` lowers to one `MX_A_ND` TLOAD into the destination window.
