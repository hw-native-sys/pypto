# PTO Codegen

The PTO Codegen (`PTOCodegen`) generates MLIR code in PTO-ISA dialect from PyPTO IR. It transforms high-level PyPTO programs into low-level PTO instructions suitable for accelerator execution.

PyPTO requires PTOAS v0.85 or newer. Tile and Buffer codegen emit `#pto<div_precision diff_compensation>` for `div(high_precision=True)`; the Python API and `log`/`recip` attributes are unchanged. Runtime `dc6cb31` pins PTO-ISA `0beeffdd` in `runtime/pto_isa.pin`, providing `pto::GatherSync::Async` for the A2/A3 row gathers emitted by PTOAS v0.74.

On A5, transposing a boxed Vec E8M0 scale tile with positive static valid extents can use a single typed `pto.treshape`. The two layouts share the same packed scale bytes.

PyPTO emits `index` for element offsets in pointer arithmetic, scalar memory
accesses and VMI loads and stores. In `pto.vmi.vload` and `pto.vmi.vstore`,
the offset type follows the UB pointer type. A masked store also prints the
predicate type after `index`. Group and block strides have implicit types
(`index` and `i16`, respectively).

`tile.slice` emits both offsets and valid extents as `index` operands of
`pto.subview`, including when the slice uses an integer scalar parameter.

[LegalizeMxScaleTensorViews](../passes/18-block_mx_scale_tensor_views.md) preserves logical rank-2 MX shapes, strides, and offsets. PTOAS constructs packed descriptors from `mx_a_zz` / `mx_b_nn`; do not relabel these views as ND.

A2/A3 remainder scratch must match the input dtype and be disjoint from its sources. Physical and valid extents must satisfy:

| Operation | Minimum rows | Minimum columns |
| --------- | ------------ | --------------- |
| TREM | 2 (PTOAS requirement) | `k*S + 8*ceil(S/256) + 8`, `k` = 3 for INT32, else 1 |
| TREMS | 1 | `k*S + 8*ceil(S/256) + 8`, `k` = 2 for INT32, else 1 |

`S` is the source row stride rounded to 8 elements. FP32 high-precision TREM requires the larger of that column count and `192*C + 8*ceil(C/4) + 8 + (64 if C == 1 else 0) + 640*min(C, 8)`, where `C = max(valid_cols // 64, 1)`. Use the physical width when the valid column count is dynamic.

The ISA keeps INT32 intermediates in the scratch and never writes the sources.

## Design Principle: Strict 1-to-1 Mapping

Codegen must be a **strict 1-to-1 translation** from IR to generated code. Each IR node maps directly to its corresponding output construct — no optimization, analysis, or indirection transformation should occur in the codegen layer.

| Belongs in codegen | Belongs in an earlier pass |
| ------------------ | -------------------------- |
| IR node → output code mapping | Data-flow analysis (e.g., tracing return values to parameters) |
| Type/format conversion (DataType → MLIR type) | IR restructuring or canonicalization |
| Name mangling and SSA bookkeeping | Optimization or simplification |

**Why:** Codegen that embeds analysis becomes fragile — it duplicates logic that passes already handle, and it's harder to test in isolation. Keeping codegen a straightforward translation ensures it stays predictable and maintainable.

**When analysis is found in codegen:** File a tracking issue and refactor it into a dedicated pass when bandwidth allows. [#814](https://github.com/hw-native-sys/pypto/issues/814) was an example: return-to-parameter tracing in orchestration codegen has been refactored into the [`NormalizeReturnOrder`](../passes/30-normalize_return_order.md) pass.

## Overview

### Key Features

- **Implicit Lowering**: Automatically generates `pto.partition_view` from `tile.load`/`tile.store`
- **MemRef-based Allocation**: Maps IR MemRef objects to `pto.alloc_tile` operations
- **Type-aware Conversion**: Derives tile_buf/tensor_view types from TileType metadata

### Synchronization selection

An outlined mixed A5 kernel uses event synchronization by default. Set
`ptoas_buffer_id_sync=True` in both `aic_initialize_pipe` and
`aiv_initialize_pipe` to select automatic Buffer-ID synchronization. The
emitted PTO records the selection for artifact rebuilds. Set
`ptoas_plan_memory=True` on both initializers to delegate on-chip memory
planning to PTOAS at `--pto-level=level2`.

With automatic Buffer-ID synchronization, PTOAS v0.85 drains outstanding
operations such as AIC `TPUSH` and AIV `TSTORE` at kernel exit. Leave these
exit barriers to PTOAS. A manual `pto.barrier` conflicts with automatic
Buffer-ID insertion. The exit barrier does not order accesses inside the kernel.
For synchronous `put` and `get`, PyPTO uses a GM fence under BUFID to order
the source read and to drain `get` before a local consumer reads the result.
For consecutive transfers, PYPTO and DSA_RP keep the staging buffers separate.
The PTOAS v0.85 planner can reuse an address and trigger a nested `get_buf` error.

Under Buffer-ID synchronization, a function with an explicit `get_buf` or
`rls_buf` owns its IDs and must supply all necessary handoffs. A group in
which every kernel owns its IDs runs without automatic insertion. PTOAS v0.85
rejects automatic insertion when any function in the same module has manual
tokens. PyPTO checks both static and dynamic tokens during compilation and
when rebuilding an edited PTO file. [Manual token contract](../../api/system.md#a5-manual-buffer-tokens)

### Generation Order

Floating-point constants use decimal scientific notation for finite values and
target-width hexadecimal bit patterns for NaN and infinity. For example,
`pl.const(math.nan, pl.FP32)` emits `arith.constant 0x7FC00000 : f32`;
`math.inf` and `-math.inf` emit `0x7F800000` and `0xFF800000`. Non-finite
constants support FP32, FP16, and BF16. Narrowing preserves the sign and high
NaN payload bits, retaining a nonzero payload if all payload bits would be lost.
Other dtypes receive a diagnostic rather than an invalid floating-point literal.

The codegen generates MLIR in the following fixed order:

1. **Constants**: `arith.constant` for index and float values
2. **Tensor Views**: `pto.make_tensor_view` for referenced GM tensor parameters that need views
3. **Allocations**: `pto.alloc_tile` for all tile buffers (based on MemRef)
4. **Operations**: Function body with load, compute, store operations

The tensor-view and allocation prologue is rendered into a buffer *before* the
constants block is finalized, so a constant that appears only inside a shape or
stride expression — e.g. the `2` in a composite parameter dim `M * 2` — is still
declared in the constants block before its use.

Shape expressions may retain `tensor.dim(x, axis)`. Codegen emits the selected
declared extent as an INDEX operand, including constant, symbolic and composite
extents; it does not require an existing tensor view for `x` or a prior IR fold.
Only scalar symbols in that extent become dynamic-dimension ABI arguments, not
the tensor operand itself. Printed type annotations preserve these reads when
parsed again, without evaluating parameter references as Python values. Shape-only
assignment annotations replace an inferred shape only when direct dimension-read temporaries
prove structural equivalence; otherwise the inferred runtime shape is retained.
Constant extents are emitted directly as INDEX, including unsigned constants.

### Dynamic shape arguments across outlined boundaries

An outlined scope captures scalar symbols needed by its tensor parameter types,
even when the kernel body never reads them directly. A bare axis such as `[B, 16]`
binds `B` through its tensor descriptor. Supported invertible axes such as
`[B * 2, 16]` also retain descriptor extraction, so the caller need not have a
separate scalar binding for `B`. A composite axis such as
`[(B + 15) // 16 * 16 + T * 4, 16]` does not bind either symbol: the outliner
conservatively adds explicit `B` and `T` parameters and passes their caller values.
These symbols must have caller-side runtime bindings: scalar parameters, body
value definitions, or bare dimensions of tensor parameters. A symbol appearing
only inside a non-invertible type expression is rejected during outlining,
before it can become an undeclared orchestration argument.
It keeps the expression intact; it does not replace it with a new `ROWS` symbol.

IR scalar parameters precede annotations that reference them. Runtime dispatch
and the native kernel signature instead use tensor pointers first, then explicit
scalar payloads, then any remaining descriptor-derived dimensions. PTO codegen
and the wrapper share `collect_tensor_shape_dyn_vars` for this last group. An
explicit scalar wins over descriptor extraction, deduplicated by Var identity,
so a symbol used by both a shape and the body is forwarded exactly once.

For authored kernels, descriptor extraction still supports bare dimensions and
single-symbol addition, subtraction, and nonzero constant multiplication.
Floor division has no general inverse: `B // 5 == 2` does not prove `B == 10`.
Pass such symbols explicitly or expose them through another supported dimension;
otherwise wrapper generation reports an error. Existing runtime descriptors and
scalar packing are unchanged.

## Architecture

### Explicit Buffer input

`BufferIREmitter::GenerateFunction` validates explicitly constructed Buffer IR before
emission. Its GM path supports static, packed ND rank-2 FP16/BF16/FP32/INT32/INT8 Tensor parameters
and normalized Tensor parameter returns. Tile and Buffer entry preparation maps declared
parameters to native argument slots in stable tensors-first order and selects
the GM views needed by the body. An unused tensor keeps its argument slot. Tensor returns remain in IR
for orchestration aliasing; they do not create native return values.

`buffer.load` and `buffer.store` each render an explicit window as
`pto.partition_view` followed by `pto.tload` or `pto.tstore`. Their destination,
offsets, and valid extents come from ordinary operands. `buffer.add`, `mul`, and
`copy` render their explicit buffer destinations. Each `pto.alloc_tile` comes
from a `buffer.alloc` in the same scope; an address is emitted exactly when its
operand is present, independently of the legacy emission flag. GM transfers
never create a buffer, infer valid-state updates, or reconstruct a logical Tile.

With the default `enable_buffer_ir=True`, the pipeline runs `LowerTileToBuffer`
for selected whole kernels before entering this direct path. Unsupported kernels
retain Functional Tile IR; `False` keeps all kernels on that path. See [Buffer contracts](../ir/02-types.md#buffer-operator-contracts)
for descriptor, direction, dynamic-window, and ABI limits. Native compilation
tests establish syntax and operand dataflow; numerical execution is a separate
integration requirement.

Storage aliases arrive as explicit `buffer.subview` and `buffer.reshape`
operations; a subview with a valid tuple renders a `valid [..]` clause whose
constant or SSA operands type each native result dimension. Codegen maps them to `pto.subview` and `pto.treshape`, preserving the
source handle and result descriptor without allocating, copying, or inferring
storage windows. Descriptor bounds and alias legality are verified before emission.

Mat, Left, Right and Acc descriptors render as `loc=mat|left|right|acc` with
their fractal `blayout`/`slayout`/`fractal` fields, and must be whole fractal
boxes: a partial box is rejected with the same extent-to-allocate diagnostic as
the legacy path. `buffer.matmul` and `buffer.matmul_acc` render as
`pto.tmatmul` and `pto.tmatmul.acc`; the accumulating form passes its
destination as the first input, as PTOAS requires. `buffer.extract` renders as
`pto.textract` with `index` offsets, and a Mat to Left/Right `buffer.copy` as
`pto.tmov`.

### Shared native emission

Tile and Buffer share [native metadata and formatting](../passes/59-lower_tile_to_buffer.md#shared-native-emission).

### Class Structure

**Header**: `include/pypto/codegen/pto/pto_codegen.h`

```cpp
namespace pypto::codegen {

class PTOCodegen : public CodegenBase {
 public:
  PTOCodegen();
  explicit PTOCodegen(const backend::Backend* backend);

  std::string Generate(const ir::ProgramPtr& program, bool emit_tile_addr = true,
                       bool emit_source_loc = true);

  // CodegenBase interface
  std::string GetCurrentResultTarget() const override;
  void Emit(const std::string& line) override;
  std::string GetExprAsCode(const ir::ExprPtr& expr) override;
  std::string GetTypeString(const DataType& dtype) const override;

  // PTO-specific helpers for operator codegen
  std::string NewTemp();
  std::string GetOrCreateTensorView(const ir::VarPtr& tensor);
  std::string GetOrEmitConstant(int64_t value, DataType dt);   // int/index overload
  std::string GetOrEmitConstant(double value, DataType dt);    // float overload
  std::string GetTensorViewTypeString(const ir::TensorType* tensor_type) const;
  std::string GetTileBufTypeString(const ir::Var* base_ptr) const;
  std::string GetExprTypeAnnotation(const ir::ExprPtr& expr);
  std::string GetCurrentResultTileBufTypeString() const;
};

}  // namespace codegen
```

### Implementation Components

The implementation lives in `src/codegen/pto/`.

| Component | Purpose |
| --------- | ------- |
| `PTOCodegen` | Main visitor class (inherits `CodegenBase`) for IR traversal |
| `PrepareTileStorage` | Builds a `TileStoragePlan` with MemRef identities, tile allocation specs, and shared storage groups |
| `TileStorageEmitter` | Binds the storage plan to SSA handles and tracks allocations, views, aliases, and destinations within each function |
| `CrossCoreEmitter` | Shares GM slot offsets across the module and tracks pipe bindings and C2V receives within each function |
| Helper functions | `DataTypeToMLIR()`, `MemorySpaceToMLIR()` |

## Python API

### Basic Usage

```python
from pypto.ir import compile, OptimizationStrategy
from pypto.backend import BackendType
import pypto.language as pl

@pl.program
class MyKernel:
    @pl.function
    def vector_add(self,
                   a: pl.Tensor[[32, 32], pl.FP32],
                   b: pl.Tensor[[32, 32], pl.FP32]):
        tile_a = pl.load(a, [0, 0], [32, 32])
        tile_b = pl.load(b, [0, 0], [32, 32])
        tile_c = pl.add(tile_a, tile_b)
        pl.store(tile_c, [0, 0], a)

# Compile with PTO backend
output_dir = compile(
    MyKernel,
    strategy=OptimizationStrategy.Default,
    backend_type=BackendType.Ascend910,
)
```

The `compile()` function automatically applies the selected optimization strategy and invokes the appropriate codegen based on `backend_type`.
`Default` is the only optimization strategy.

### Direct Codegen Access

```python
from pypto.pypto_core import codegen

# After pass transformations
pto_codegen = codegen.PTOCodegen()
pto_code = pto_codegen.generate(transformed_program)
print(pto_code)
```

## Operator Mappings

### Tile Operations → PTO Instructions

| PyPTO Operation | Generated PTO-ISA |
| --------------- | ----------------- |
| `tile.load(tensor, [row, col], [h, w])` | `pto.partition_view` + `pto.tload` |
| `tile.store(tile, [row, col], tensor)` | `pto.partition_view` + `pto.tstore` |
| `tile.slice(tile, [h, w], [row, col][, valid_shape=...])` | `pto.subview` (zero-copy view; `valid [...]` clause emitted only when `valid_shape` is supplied) |
| `tile.assemble(target, source, [row, col])` | (optional) `pto.tmov target -> dst`, then `pto.tinsert` for supported ND Vec copies / A5 BF16/FP32 NZ Vec-to-Mat inserts / FIXPIPE writebacks; otherwise `pto.subview` + `pto.tmov` |
| `tile.tpush_to_aiv(acc, split=1, dst=dst, offset=[row, col], st_phase=...)` | A5 direct split-M FIXPIPE: `pto.tinsert`, or `pto.tmov` with `stPhase=final` for a complete final writeback |
| `tile.tpush_to_aiv(acc, split=0, dst=bf16_dst, aiv_subblockid=lane)` | A5 direct FP32 Acc → BF16 Vec `pto.tmov` with `single_mode_vec0` or `single_mode_vec1` |
| `tile.tpush_to_aiv(acc, split=0, dst=dst, aiv_subblockid=lane, pre_quant=..., pre_relu=...)` | Single-lane A5 FIXPIPE uses `pto.tmov` for the whole mailbox, `pto.textract` for `src_offset`, and `pto.tinsert` for a destination window. |
| `tile.mark_remote_written(tile)` | No instruction; records peer-initialized UB for register analysis |
| `tile.set_validshape(tile, vr, vc)` | `pto.set_validshape`; a view operand is rejected (see below) |
| `tile.sel(mask, src0, src1, tmp)` | `pto.tsel` for matching data tile types with no subview backing, otherwise `pto.tpartsel` |
| `tile.mul(lhs, rhs)` | `pto.tmul` |
| `tile.addc(src0, src1, carry)` | `pto.taddc` (`src0 + src1 + carry`) |
| `tile.subc(src0, src1, carry)` | `pto.tsubc` (`src0 - src1 + carry`) |
| `tile.addsc(src0, scalar, carry)` | `pto.taddsc` (`src0 + scalar + carry`) |
| `tile.subsc(src0, scalar, carry)` | `pto.tsubsc` (`src0 - scalar + carry`) |
| `tile.adds(tile, scalar)` | `pto.tadds` (tile + scalar) |
| `tile.and_(lhs, rhs)` / `tile.ands(lhs, scalar)` | `pto.tand` / `pto.tands`; scalar is same-width signless `iN` |
| `tile.or_(lhs, rhs)` / `tile.ors(lhs, scalar)` | `pto.tor` / `pto.tors`; scalar is same-width signless `iN` |
| `tile.xor(lhs, rhs, tmp)` / `tile.xors(lhs, scalar, tmp)` | `pto.txor` / `pto.txors`; scalar is same-width signless `iN` |
| `tile.fillpad_expand(src, shape)` | `pto.tfillpad_expand ins(%src) outs(%dst)` (the `shape` tuple is type-deduction only; the larger `dst` and its pad come from the result type) |

`tile.select` uses the same instruction selection when it lowers through `tile.sel`.
`TSEL` requires a single native tile type for both data sources and the destination.
`TPARTSEL` accepts independent types, including slices that retain the parent's physical row pitch.

**`tile.slice` / `tile.assemble` lowering details.** `tile.slice` and fallback `tile.assemble` use `pto.subview`, a pure source alias with no data movement or extra `pto.alloc_tile`.
The result `tile_buf` must share the source's `dtype`, `memory_space`, `blayout`, `slayout`, `fractal`, `pad`, and `compact`.
`DeduceTileSliceType` propagates the five `TileView` fields to satisfy these constraints by construction.
Backend codegen also runs a `CheckSubviewTileCompat` guard at lowering time:

- Source and result must both carry an explicit `TileView`.
- `dtype`, `blayout`, `slayout`, `fractal`, `pad`, and `compact` must match exactly.
- `pad` must be `PadValue::null` — `pto.subview` is a view, not a fillpad,
  so use `tile.fillpad` on the slice result if zero/min/max padding is
  required.

For `tile.assemble`, the leading `pto.tmov target → dst` is only emitted
when buffer reuse did not collapse `target` and the destination buffer; in
that case it preserves any data outside the insertion window. ND (`row_major`,
`none_box`) Vec-to-Vec copies of FP32, FP16, and BF16 use
`pto.tinsert` with the original destination and explicit offsets. This preserves
the destination row pitch and copies only the source's valid region, leaving
the rest of the target intact. A `subview + tmov` is insufficient for column
insertion on A2/A3: PTOAS resolves the view to its parent's physical dimensions,
then rejects the unequal source/destination shapes (#2717). Other copies retain
the `pto.subview + pto.tmov` path. A2/A3 PTOAS rejects INT16/INT32 TINSERT,
and the pinned ISA rejects INT8/UINT8 TINSERT with dynamic valid columns;
existing whole-tile integer TMOV copies are preserved.
On A2/A3, the insertion column offset must be 32-byte aligned (8 FP32 or
16 FP16/BF16 elements). Codegen diagnoses a constant offset violating this
restriction; callers must preserve it for dynamic offsets too.

In an explicit A5 `FunctionType.AIV` function, `tile.assemble` lowers a same-dtype
BF16 or FP32 Vec-to-Mat insert to MTE3 `pto.tinsert`. Both tiles use NZ
(`col_major`, `row_major`, fractal 512). The Mat target uses the standard
non-compact layout. A fully valid Vec source with zero origin can use
`CompactMode.row_plus_one` to add one 32-byte row to the pitch of each panel.
Omit `TileView.stride` for this layout so the descriptor uses the padded panel pitch.
A `[16, 512]` FP32 source with this layout occupies 34,816 bytes. Inserting it at
`[16, 0]` in a `[32, 512]` Mat tile writes rows 16–31 and preserves rows 0–15.

The result must reuse the Mat target. A zero valid row or column count leaves
the target unchanged. Codegen skips a statically empty window and checks the
live descriptor when its emptiness depends on a runtime extent or an alias update.
For a transfer, the source valid column count and the
column offset must each be a compile-time multiple of one 32-byte block
(8 FP32 or 16 BF16 elements). Both offsets must fit in 16 bits and a transfer
can cover at most 4095 column blocks. The same width limits apply to any
`set_validshape` update that can leave the source nonempty, including updates
through aliases and across loop backedges. An update with a known zero extent
can use any valid width, including a runtime value. For a BF16 or FP32 partial update inside
a CORE_GROUP, the compiler can reserve the parent Mat once and synchronize its AIV writers with the cube consumer.
[ExpandMixedKernel](../passes/26-expand_mixed_kernel.md#overview) describes the supported data flow.

**FIXPIPE epilogue on the Acc writeback.**  A *converting* `Acc → Mat` assemble
and every `Acc → GM` store are the cube's fix-pipe draining L0C, which can
multiply by an FP32 scale and apply ReLU on the way out; both ops carry that as
`pre_quant` / `pre_relu`. The order is **ReLU, then the multiply, then the
destination clamp** — the activation is a *pre*-quant stage (pto-isa's
`ReluPreMode`) that sees the raw accumulator, so the pair computes
`maximum(tile, 0) * scale`, not `maximum(tile * scale, 0)`. Those agree for every
`scale > 0`, which is why only a negative scale separates them; `acc_to_gm_negative_scale`
in `tests/st/runtime/ops/test_fixpipe_epilogue.py` measures it on a2a3.

The scale also *selects* the lowering — an `INT32` accumulator reaches an `FP16`
Mat tile only because it carries one (`DEQF16`) — so one predicate,
`ir::CubeMatWritebackUsesFixpipe`, decides it for the emitter and
`FixpipeEpilogueValid` alike; a same-dtype Acc-to-Mat assemble converts nothing, stays a
plain `pto.tmov`, and carries no epilogue. `pto.tinsert` and `pto.tstore` spell
the packed scale operand differently, neither form guessable from the other —
both pinned with their provenance at the emission sites. See
`codegen::EncodeFixpipePreQuant` for the register layout, `99-verifier.md` for
the per-backend dtype tables.

For scalar-scaled `tile.assemble`, the `pto.tinsert` instruction drains Acc to Mat.
Ascend910 accepts FP32 → INT8 and INT32 → INT8/UINT8/FP16. Ascend950 also
accepts FP32 → UINT8/FP16/BF16/HF8/FP8E4M3FN and INT32 → BF16. The scale
uses the same packed register word as `tile.store`. An FP32 scalar operand supplies a runtime multiplier. An INT64 or UINT64 scalar supplies the packed word verbatim, including bit 46 for signed-byte output. Row and column offsets
locate the converted window in a noncompact 512-byte NZ Mat tile. Use fully valid Acc rows and
align both the valid width and the column offset to 32 destination bytes. For scalar and per-column scales,
updates to the Acc descriptor through any alias must preserve the physical rows, the column alignment, and the
verified insertion window. A full-tile overwrite into a separate Mat allocation must keep the full width.
The A5 device applies FP32 → HF8 and FP32 → FP8E4M3FN scales. The pinned
CPU simulator omits these two FIXPIPE conversions and returns an unscaled value.

**`tile.set_validshape` lowering.** PyPTO restricts user-facing validity mutation to supported mutable handles. Arbitrary slice/reshape views remain rejected, including runtime-valid slices; view identity is tracked independently of the rendered dimensions. Use `valid_shape=` on a slice or narrow its source first. Compiler-created dynamic descriptors can be initialized separately. Non-FP4 statically empty slices bind an address-only, full-window subview and initialize a dynamic reshape with the actual empty extent; this avoids static zero masks without allocating or copying payload data. Packed FP4 uses initialized addressed descriptors under the [FP4 slice restrictions](../fp4.md).

**Empty valid regions.** Either valid dimension being zero denotes an empty region, regardless of physical allocation size. Empty/runtime-valid reshape and reinterpret descriptors use dynamic valid dimensions initialized by `pto.set_validshape` after `pto.treshape`; static positive dimensions retain their static encoding. Ordinary Tile/Buffer transfers skip static empty windows and guard runtime windows, preserving output identity and untouched destination data. A statically empty `tile.gather_row` or INT32 Vec `tile.assemble` leaves the entire destination unchanged. Final-phase stores remain unconditional to clear the paired producer's unit flag; guard producer and store together in source when skipping a phased operation, subject to existing backend restrictions.

PTOAS supports locally allocated, TPOP-derived, and contiguous subview-derived descriptors ([#1724](https://github.com/hw-native-sys/PTOAS/issues/1724), [#1706](https://github.com/hw-native-sys/PTOAS/issues/1706)). Codegen checks SSA ancestry while preserving slice offsets and distinct alias identities; inferred runtime slice validity is passed explicitly. Every slice ancestor must be contiguous; a full-width child cannot hide a strided parent. Strided windows and unknown/control-flow roots require materialization before descriptor initialization. `SplitVectorKernel` retains empty replay reshape/reinterpret/transpose aliases and TPOP/TPUSH/TFREE handshakes. Replacing these FIFO aliases with `tile.create` would allocate a full payload buffer.

### Cross-Core Operations → PTO Instructions

| PyPTO Operation | Generated PTO-ISA | Description |
| --------------- | ----------------- | ----------- |
| `tile.tpush_to_aiv(tile, split=N[, id=I])` | `pto.tpush_to_aiv ins(%tile : type) {[id = I, ]split = N}` | Cube → Vector push |
| `tile.tpush_to_aic(tile, split=N[, id=I])` | `pto.tpush_to_aic ins(%tile : type) {[id = I, ]split = N}` | Vector → Cube push |
| `tile.tpop_from_aic(split=N[, id=I])` | `%buf = pto.tpop_from_aic {[id = I, ]split = N} -> type` | Pop from Cube pipe |
| `tile.tpop_from_aiv(split=N[, id=I])` | `%buf = pto.tpop_from_aiv {[id = I, ]split = N} -> type` | Pop from Vector pipe |
| `system.tfree_to_aic(tile_from_tpop[, id=I])` | `pto.tfree_from_aic {[id = I, ]split = N}` | Release a consumer slot back to Cube |
| `system.tfree_to_aiv(tile_from_tpop[, id=I])` | `pto.tfree_from_aiv {[id = I, ]split = N}` | Release a consumer slot back to Vector |
| `system.aic_initialize_pipe(...)` | `pto.aic_initialize_pipe {[id = I, ]dir_mask = D, slot_size = S[, slot_num = N][, local_slot_num = L][, nosplit = true, acc_push_epilogue = E]} (c2v_consumer_buf = %ssa : i32, v2c_consumer_buf = %ssa : i32)` | Cube pipe init (`slot_num`/`local_slot_num` emitted only when set; otherwise PTOAS uses its defaults) |
| `system.aiv_initialize_pipe(...)` | `pto.aiv_initialize_pipe {[id = I, ]dir_mask = D, slot_size = S[, slot_num = N][, local_slot_num = L][, nosplit = true, acc_push_epilogue = E]} (c2v_consumer_buf = %ssa : i32, v2c_consumer_buf = %ssa : i32)` | Vector pipe init (`slot_num`/`local_slot_num` emitted only when set; otherwise PTOAS uses its defaults) |
| `system.reserve_buffer(...)` | `%name = pto.reserve_buffer {name = "N", size = S, location = #pto.address_space<loc>, auto = false, base = B} -> i32` | Reserve buffer (`auto = true`, `base` omitted under `memory_planner=PTOAS`) |
| `system.import_peer_buffer(...)` | `%name = pto.import_reserved_buffer {name = "N", peer_func = @F} -> i32` | Import peer buffer |
| `system.syncall(core_type=C)` | `pto.syncall() mode = #pto.sync_all_mode<hard>, core_type = #pto.sync_core_type<C>` | Cross-core all-participant barrier (hard/FFTS form) |
| `system.syncall(mode="soft", core_type=C, gm_workspace=ws, used_cores=N)` | `pto.syncall(%gm_ptr[, %used] : !pto.ptr<i32>[, i32]) mode = #pto.sync_all_mode<soft>, core_type = #pto.sync_core_type<C>` | Current PTO-ISA soft/GM-polling barrier (partial occupancy; at least 64-byte GM workspace; explicit `N=0` derives the count from device launch registers and omits `%used`) |

With explicit `c2v_dtype` on an A5 C2V-only initializer, codegen additionally
emits `nosplit = true` and `acc_push_epilogue`. For `c2v_dtype=pl.BF16,
pre_relu=True`, the extra attribute is:

```text
acc_push_epilogue = #pto.acc_push_epilogue<layout = nz2nd, quant = f32_bf16, relu = normal_relu>
```

PTOAS lowers this to `FixpipeParams<NZ2ND, F322BF16, NormalRelu>` on `TPUSH`;
`TPOP` receives a BF16 Vec tile. FP16 selects `f32_f16`, FP32 selects
`no_convert`, and `pre_relu=False` selects `no_relu`. Both initializers carry
the same contract. Unsupported targets/directions, non-FP32 Acc producers and
mismatched pop dtypes are rejected; PTOAS checks peer and split compatibility.
The reserved buffer and FIFO slot sizes must describe the transmitted dtype,
not the FP32 accumulator. The accumulator itself remains FP32 for other users.

**Notes:**

- Push ops use an `ins()` clause with a typed tile buffer; frontend pop ops produce an SSA result with a `-> !pto.tile_buf<...>` result type
- `id` is optional. When omitted, PTOAS defaults to frontend pipe id `0`. Use explicit ids only when authoring multiple independent frontend pipes; automatic bidirectional mixed-kernel setup keeps a single `dir_mask = 3` pipe.
- If the pushed tile was allocated with dynamic `valid_row` / `valid_col` operands or updated by
  `tile.set_validshape`, `tpush` emits the same tile handle after its runtime valid shape has been
  updated. For split `tpush`, codegen temporarily uses the full physical transport box, then restores
  the producer tile's logical valid shape.
- `split` is pto-isa's `TileSplitAxis`, printed verbatim. `0` = no split, `1` / `2` = up-down /
  left-right, and `3` / `4` = the same two axes over an **odd** extent:

  | Code | pto-isa | Lane 0 | Lane 1 | Lane 1's band starts at |
  | ---- | ------- | ------ | ------ | ----------------------- |
  | 0 | `TILE_NO_SPLIT` | whole tile | (single reader) | — |
  | 1 / 2 | `TILE_UP_DOWN` / `TILE_LEFT_RIGHT` | `e0` | `e1` | `e1 * pitch` |
  | 3 / 4 | `TILE_UP_DOWN_ODD` / `TILE_LEFT_RIGHT_ODD` | `e0` | `e1` | `(e1 + 1) * pitch` |

  `eL` is lane `L`'s **runtime** valid extent on the split axis — the ISA reads it off the popped
  tile (`popVecTileFromGMFiFo`), so the even codes require `e0 == e1` and the odd ones
  `e0 == e1 + 1`. [LowerAutoVectorSplit](../passes/25-lower_auto_vector_split.md) materializes those
  extents and [ExpandMixedKernel](../passes/26-expand_mixed_kernel.md) picks the matching code.
- The Cube-to-Vector FIFO carries a compacted rectangle: the producer stores its `valid_row` x
  `valid_col` block at a `valid_col` row pitch, and each consumer lane reads its band back with the
  same pitch (`gmStrideR = valid_col`, doubled for the left-right codes). A partial valid shape on
  one side of the transport and not the other therefore mis-strides the pop — silent corruption of
  the *valid* region, since the ISA's matching assertion is compiled out in release builds. So a
  partial Acc-to-Vec transfer uses the full physical box for TPOP and for the TPUSH **columns**,
  whether the transfer is no-split or split, and restores the logical valid shape immediately on each
  side of the transport — on the consumer side through a metadata-only `pto.treshape` that
  encodes the static logical extents without changing the transport descriptor.
  The split-axis extent is one exception: it stays per-lane on the TPOP operands, because that is
  what tells the ISA where lane 1's band begins — which is also why a per-lane extent the compiler
  could not verify must never get there. An explicit `pl.split_aiv` boundary whose split-axis extent is a
  runtime value keeps the FULL box on the popped tile (`split_axis::WithFullSplitAxisValid`) so the
  even code's band lands on the box half, and carries the lane's own extent on the consumers
  instead.
- The **row** extent of a *no-split* Acc-to-Vec TPUSH is the other exception: it stays exactly as the
  producer wrote it. TPUSH runs `TStoreAccNz2nd` out of L0C, whose source pitch is
  `ceil(validRow/16)*16` for a compact tile and `TileData::Rows` otherwise, while `mad` laid the
  product out at the pitch implied by the L0A operand's *valid* rows. Widening `validRow` before the
  push re-derives that pitch from the physical box, so the fix-pipe walks L0C at a stride `mad` never
  wrote at — with a 64-row box valid to 16 the push picks up N-fractal `4j` for every fractal `j`
  (issue #2510). The rows past `validRow` stay stale in the slot, which is what a narrowed
  `valid_shape` already promises about its invalid region, and the transport moves `validRow` rows
  instead of the whole box.
- A **split** Acc-to-Vec transport of a *compact* tile keeps the producer's rows too on a backend
  whose lanes locate their own band in a GM slot (A2/A3). No lane reads a
  slot row at or past `validRow` as data — a lane's band is `clamp(V - lane * S, 0, S)` rows starting
  at `lane * S`, with `S` the balanced `ceil(V / 2)` for a static extent and the box half for a
  deferred one — so the box rows were never needed, and widening them skews the compact L0C read
  exactly as above (1792 of 2048 valid elements wrong for a 64-row box valid to 16 across
  `pl.split(UP_DOWN)`). A non-compact tile reads L0C at `Rows` whatever its `validRow`, so its split
  transport keeps the full box. With a runtime extent, the A2/A3 consumer may pop the full box
  and apply the valid extent after the pop.
- On A5, a hand-written `split=1` C2V push of a compact FP32 Acc tail uses its valid rows when the
  columns are full and the pipe has no dtype conversion or explicit lane stride. The consumer
  reserves half the physical rows and uses the first `validRow // 2` rows in each slot. The
  valid row count must be positive and even, including at runtime. A runtime tail whose box and
  compact pitches always match keeps its box partition, which also supports odd row counts.
  The lane stride recorded by
  generated shard and standalone split passes preserves the physical partition chosen by their
  lowering. For a physical partition, incompatible compact and box pitches still produce a
  compile-time diagnostic.
- When a tpop result `TileView.valid_shape` differs from the physical tile shape, PTO codegen emits PTOAS frontend operands as `%buf = pto.tpop_from_*(%valid_row, %valid_col) {[id = I, ]split = N} -> !pto.tile_buf<..., v_row=?, v_col=?, ...>`. This covers dynamic expressions and static non-full shapes such as `[0, 0]`; the operands carry the logical extents used by compute and store. The full-box Cube-to-Vector transport above overrides this for a statically-shaped, non-empty partial pop, because `pto.treshape` carries no valid-row/valid-col operands and so can only restore *static* logical extents.
- For split consumers of a hand-written pop, `SplitVectorKernel` localizes those dynamic tpop
  valid-shape operands per subblock (for example global `[8, 16]` becomes
  `[8, 16]` then `[0, 16]` under up/down split of a `[16, 16]` tile). An odd
  split axis reaches the operands the same way — a `[17, 128]` tile pops
  `[9, 128]` on lane 0 and `[8, 128]` on lane 1 under `split = 3`.
- `system.tfree_*` derives `split` from its tile argument, so the frontend must free the exact SSA value produced by `tile.tpop_*`, even though the PTO instruction itself does not take the tile as an explicit operand
- `ExpandMixedKernel` now auto-generates consumer-side `system.tfree_*` after split-generated `tile.tpop_*`, preserving `tpop -> direct users -> tfree -> next tpop`
- Normalized cross-core FIFO and reserved-Mat `tile.alloc` roots lower to `pto.reserve_buffer` (owner) and `pto.import_reserved_buffer` (`is_remote=True` peer carrying `peer_func`), returning `i32` SSA values that `initialize_pipe` references as operands. Ordinary and direct-shared `pl.MemRef` `tile.alloc` statements emit neither op.
- Under `memory_planner=PYPTO` or `DSA_RP`, `AllocateMemoryAddr` writes the
  resolved `addr` onto owner `tile.alloc` roots before PTO emission, so PTO emits
  `auto = false, base = <value>`. Under `memory_planner=PTOAS` that pass is
  skipped, so PTO emits `auto = true` with `base` omitted (ptoas rejects both
  attributes together) and ptoas `PlanMemory` places the reserved region.
  An explicit `reserve_buffer(base=...)` address, including zero, requires
  `PYPTO` or `DSA_RP`. PyPTO reports an error if the kernel delegates placement
  to PTOAS because level 2 cannot honor a fixed address.
- `pto.reserve_buffer` location is derived from the `tile.alloc` memory space (`mat` for AIC / L1, `vec` for AIV / UB)
- `pto.import_reserved_buffer` uses MLIR symbol syntax (`@func_name`) for `peer_func`
- Owner and peer names use the same encoding of `shared_id`. `SanitizePtoIdentifier` escapes punctuation as `_xHH` and escapes literal `_x` prefixes, keeping qualified names distinct from user names.

### Parameter Type Handling

| PyPTO Type | MLIR Parameter Type | Post-processing |
| ---------- | ------------------- | --------------- |
| `TensorType` | `!pto.ptr<dtype>` | Use the pointer directly for rank zero. Otherwise generate `pto.make_tensor_view` as needed. |
| `ScalarType` | `dtype` (e.g., `f32`) | Direct usage as `%argN` |
| `TileType` | Not allowed as parameter | Must be computed internally |

## Code Generation Details

### Tensor View Generation

Tile and Buffer codegen skip entry views for raw workspace pointers and rank-zero GM tensors.
For rank-zero tensors, `pl.read(t, [])` and `pl.write(t, [], value)` use the parameter pointer at offset zero.
For other referenced GM tensors, the emitter uses the prepared shape, strides, and layout to build the view.

```mlir
%0 = pto.make_tensor_view %arg0,
     shape = [%c32_index, %c32_index]
     strides = [%c32_index, %c1_index]
     {layout = #pto.layout<nd>}
     : !pto.tensor_view<?x?xf32>
```

**Key aspects**:

- Shape from `TensorType.shape_`
- Explicit strides take precedence. A packed 2D ND view uses `[dim1, 1]`.
- Constants (`%c32_index`, `%c1_index`) auto-generated, including any that appear only inside a composite shape/stride expression
- Composite dims lower to arithmetic, e.g. `M * 2` → `arith.muli %M, %c2_index`
- Tensor view type uses `?` for each dimension (e.g., `?x?xf32` for 2D)

#### Layout Handling for 2D Tensors

The `layout` attribute on `make_tensor_view` tells PTOAS the memory layout
convention. View preparation uses the tensor's IR type and shape:

| Case | Shape emitted | Strides emitted | Layout | Notes |
| ---- | ------------- | --------------- | ------ | ----- |
| ND `[R, C]` | `[R, C]` | `[C, 1]` | `nd` | Standard row-major |
| DN `[R, C]` (both > 1) | `[R, C]` | `[1, R]` | `dn` | Packed column-major |
| Column vector `[M, 1]` | `[M, 1]` | `[1, M]` | `dn` | Auto-detected, no DN annotation needed |

**Column vector auto-DN**: Any 2D tensor whose last dimension is a compile-time
constant `1` (i.e., shape `[M, 1]`) is automatically emitted with `layout = dn`
and strides `[1, M]`. This is required because PTOAS always infers DN for the
shape/stride pattern `[M, 1] / [1, 1]`, making the degenerate ND representation
ambiguous. The codegen resolves this by always using unambiguous DN strides.
Users do not need to annotate `[M, 1]` tensors with `pl.DN` in the DSL.

Example for a `[16, 1]` column vector (no DN annotation in DSL):

```mlir
%col_view = pto.make_tensor_view %arg1,
    shape = [%c16_index, %c1_index], strides = [%c1_index, %c16_index]
    {layout = #pto.layout<dn>}
    : !pto.tensor_view<?x?xf32>
```

### Allocation Generation

For ordinary fixed-address allocations, `TileStorageEmitter` can emit distinct
`pto.alloc_tile` descriptors for variables that share a MemRef. In this example,
both descriptors use the same address and have different shapes.

```mlir
%mi_tile = pto.alloc_tile addr = %c8320_i64 : !pto.tile_buf<loc=vec, dtype=f32, rows=16, cols=1,
                      v_row=16, v_col=1, blayout=col_major,
                      slayout=none_box, fractal=512, pad=0>
%mi_tile_nd = pto.alloc_tile addr = %c8320_i64 : !pto.tile_buf<loc=vec, dtype=f32, rows=1, cols=16,
                      v_row=1, v_col=16, blayout=row_major,
                      slayout=none_box, fractal=512, pad=0>
```

**Tile variable → alloc_tile mapping**:

- Memory space (`TileType.memory_space_`) → `loc` attribute (using PTO address space names)
- Tile dtype and dimensions derived from each variable's own TileType metadata
- `addr` attribute from `MemRef.byte_offset_`, emitted as `arith.constant ... : i64` for constant offsets or evaluated (and cast to `i64` if needed) for runtime offset expressions
- Variables sharing the same MemRef produce the same `addr` SSA value

#### Who plans memory: `compile(memory_planner=...)`

Who assigns the physical `addr` is selected by the `memory_planner` option
(`ir.compile(..., memory_planner=passes.MemoryPlanner.PYPTO | DSA_RP | PTOAS)`,
default `PYPTO`). It threads to both the pass pipeline (via `PassContext`) and
codegen:

| Mode | Pipeline | `pto.alloc_tile` | `pto.reserve_buffer` | ptoas |
| ---- | -------- | ---------------- | -------------------- | ----- |
| `PYPTO` (default) | runs `MaterializeSemanticAliases` + `MemoryReuse` + `AllocateMemoryAddr` | emits `addr = <const>` (from `MemRef.byte_offset_`) | `auto = false, base = <const>` | `--pto-level=level3` (trusts baked addresses) |
| `DSA_RP` | runs `MaterializeSemanticAliases` + `AllocateMemoryAddr`; skips `MemoryReuse` | emits the in-process canonical-greedy DSA-RP `addr = <const>` | `auto = false, base = <const>` | `--pto-level=level3` (trusts baked addresses) |
| `PTOAS` | runs `MaterializeSemanticAliases`; **skips** `MemoryReuse` + `AllocateMemoryAddr` | omits `addr` (`PTOCodegen.generate(emit_tile_addr=False)`) | `auto = true` (no `base`) | `--pto-level=level2` (ptoas `PlanMemory` does reuse + addresses) |

Memory planning is split into two passes: **`MaterializeSemanticAliases`**
forces *semantics-required* aliasing (loop-carried accumulators, in-place ops)
to share one MemRef, while **`MemoryReuse`** does *opportunistic* lifetime-based
coalescing of independent buffers for `PYPTO`. `DSA_RP` skips that coalescing
and places the independent identities under capacity and reuse penalties in
`AllocateMemoryAddr`. `InitMemRef` + `MaterializeSemanticAliases` run in all
three modes, so must-alias buffers survive. In `PTOAS` mode, ptoas `PlanMemory`
(which `level2` requires, rejecting any `addr` operand) performs lifetime reuse
and address assignment.

> **Caveat:** `PTOAS` mode skips the Ascend910 `load + tpop_from_aic` in-place
> hazard guard (part of `MemoryReuse`) and reserve-buffer base resolution
> (`AllocateMemoryAddr`); those are deferred to ptoas. `compile()` emits a
> warning — verify affected kernels on-device.

#### Multi-slot declarations become one ptoas region (`PTOAS` mode)

A declared multi-slot allocation (`pl.MemRef(slots=N)`, see
[Python syntax](../language/00-python_syntax.md#slots)) is not lowered to N
`alloc_tile`s. It maps onto ptoas's own multi-buffer pair, one region declared in
the function head and one slot selection per use:

```mlir
%l0c_mb = pto.alloc_multi_tile valid_row = %c64_index valid_col = %c64_index
        : !pto.multi_tile_buf<!pto.tile_buf<loc=vec, dtype=f32, rows=64, cols=64, ...>, count=2>
scf.for %i = %c0_index to %c4_index step %c1_index {
  %slot = arith.remsi %i, %c2_index : index
  %t = pto.multi_tile_get %l0c_mb[%slot]
     : !pto.multi_tile_buf<..., count=2> -> !pto.tile_buf<loc=vec, ...>
  ...
}
```

Signed integer and `INDEX` slots use [corrected floor remainders](../passes/32-lower_pipeline_to_slots.md#generated-pto-ir), preserving Python's `%` semantics. The correction is skipped — as it is above — when the dividend is provably non-negative and the divisor a positive constant, because `arith.remsi` already agrees with floor-modulo there.

Two properties matter:

- **No `addr`.** ptoas `PlanMemory` places the region and is forbidden to merge
  its slots, which is what carries the author's separation into `level2`.
- **The operand is the slot index, not the byte offset** `InitMemRef` derived from
  it. The corrected remainder feeds `multi_tile_get` directly; it is never scaled
  by the slot's byte size. ptoas recognizes the index (`i % 2`) to decide which
  accesses can share a slot, and that earns the rotation per-slot (dynamic) event ids —
  iteration *i*'s load overlapping iteration *i-1*'s compute.

Under the PTOAS planner, `MultiBufferEmitter::PlanRegions` checks eligibility before walking the function body.
A shape ptoas cannot describe (slots holding differently shaped tiles, slots declaring different valid shapes,
a loop-carried slot prefetch, a space other than
Vec / Mat / Acc, a runtime valid shape, a slot carried out of an `if` or loop as
a phi, a count outside ptoas's `[2, 16]`) is a `ValueError` naming the shape,
because falling back to per-slot `alloc_tile` would let ptoas plan the slots on
top of each other.

**Two slots in one iteration.** Synchronization depends on when each slot is
written and read.

| Form | ptoas behaviour | Upstream |
| ---- | --------------- | -------- |
| Two slots filled and read in the same iteration | ≤ 0.55 guards only the first `multi_tile_get`; the second load races the next iteration's write (measured wrong on device with 0.54). 0.56+ guards the body with one static event for the whole region — correct, but none of the per-slot overlap the region form exists for | [PTOAS#1118](https://github.com/hw-native-sys/PTOAS/issues/1118), fixed in 0.56 |
| Prefetch: slot 0 filled before the loop, then each iteration fills slot `(i+1) % 2` while reading slot `i % 2` | ≤ 0.62 primes and drains both slots' events as for a one-slot rotation, off by one here: wrong data for an even trip count, a device hang for an odd one. 0.63 primes only the slot the loop writes first; 0.64 and 0.65 prime both again | [PTOAS#1519](https://github.com/hw-native-sys/PTOAS/issues/1519), fixed in 0.63, regressed in 0.64 |

In a non-nested counted loop, the PTOAS planner accepts the rotating slot indices
`i % 2` and `(i + 1) % 2`. The first index may simplify to `i` when the loop bounds
prove `0 <= i < 2`. Each slot must receive one unconditional full-tile load or fresh
matmul result, and both results must be consumed in that iteration. Using fixed indices
`0` and `1` for the same two writes in the loop triggers the co-live-slot error.
Sibling loops may reuse the same allocation when each meets these conditions.
Read-only bindings and cross-iteration prefetch remain guarded.
With the PyPTO planner, codegen recognizes slots marked by software-pipeline
lowering in the IR; generating an already lowered program requires no additional
option. It accepts canonical co-live Vec slots after validating static, uniform
geometry, the fixed region base, slot stride and alignment. The slot expression must be a constant or
a nonnegative loop induction variable plus a nonnegative constant, modulo the
slot count, with index-typed arithmetic throughout. These slot remainders reuse
the scalar expression emitter to generate `arith.remui`.

At level3, schedules with at most one live slot per loop iteration may use
`pto.alloc_multi_tile addr = <base>`. Co-live prefetch slots, including static
loops, and runtime or predicated schedules use addressed parent buffers and
`pto.subview` to avoid the multi-tile synchronization regression above.
Both preserve the complete slot allocation owned by PyPTO. Dynamic subviews
currently receive conservative synchronization in stock PTOAS
([#1587](https://github.com/hw-native-sys/PTOAS/issues/1587)). Unsupported user-declared regions keep
the ordinary fixed-address `alloc_tile` path, which preserves their separation.
Untransformed programs continue to use that original path.
See [LowerPipelineToSlots](../passes/32-lower_pipeline_to_slots.md) for the
preload/main/drain transformation and its whole-loop fallback rules.

### Load Operation Transformation

`tile.load` selects a window of the tensor parameter's GM view with `pto.partition_view`,
using the offsets and sizes from the IR. `pto.tload` reads that window into the result
tile buffer identified by its MemRef and typed by its TileType.

For a static `[1, 1]` load into a dense Vec vector, both block layouts address
the same first element. If the GM and Vec layouts disagree, `pto.treshape`
gives `pto.tload` a matching view of the same storage. For example, a DN load
into a padded `[1, 64]` row uses a `[64, 1]` column view with one valid element.
`pto.tfillpad` still consumes the original row. The transfer follows the selected
GM view's layout. An explicit ND view of a `[1, 1]` parameter stays ND even
when the parameter itself has an implicit DN view.

### Store Operation Transformation

`tile.store` selects the destination window with `pto.partition_view`.
`pto.tstore` reads the source tile buffer and writes that window.

### Compute Operations

#### Example: Tile Multiplication

`tile.mul` resolves both input variables to tile buffers for the typed `ins` clause of
`pto.tmul`. The result's MemRef supplies the buffer for its typed `outs` clause.
The [complete example](#complete-example) shows both loads, the multiply and the store in one kernel.

### Source Locations (`loc`)

Every emitted **operation** carries a trailing MLIR location built from the IR
`Span`, e.g. `pto.tadd ins(...) outs(...) loc("kernels/attn.py":41:9)`. ptoas
propagates `loc()` verbatim into its diagnostics, so a verifier rejection names
the user's `.py` line instead of a line in the generated `.pto` — a file that,
under `@pl.jit`, the user never sees (spans there are already remapped from the
synthesized `<jit:name>` text back to the real source).

**Which span is used** — bound at two levels, the second refining the first:

| Level | Bound in | Source |
| ----- | -------- | ------ |
| Statement (primary) | `PTOCodegen::VisitStmt` | `Stmt::span_` |
| Call (refinement) | `PTOCodegen::VisitExpr_(CallPtr)` | `Call::span_`, only when nested inside the statement span |

The containment test is what makes this correct. `Call::span_` is
column-accurate when preserved, but passes that synthesize tile ops
(`ConvertTensorToTileOps`) rebuild the `Call` carrying the enclosing
*function*'s span while leaving the `AssignStmt`'s own span intact. Such a span
begins before the statement, fails containment, and is discarded in favour of
the statement span — otherwise most operations would report the `def` line.

**No location is emitted for**: region braces, separators and block labels
(`loc(...)` is legal only at the end of a complete operation, so these use
`EmitStructural()` rather than `Emit()`); `arith.constant` in the constants
section (deduplicated across uses, so no single span fits); and nodes whose span
is unknown or has no filename.

**Disabling** — `Generate(program, emit_tile_addr, emit_source_loc)`,
`compile(..., emit_source_loc=...)`, or `PYPTO_EMIT_PTO_LOC=0`. The output is
then byte-identical to the location-free form; this is the escape hatch for a
ptoas build whose parser rejects a trailing location, since ptoas ships
independently of PyPTO.

## Boxed Tile Extents

See [Boxed tile extent validation](07-boxed-tile-extents.md) for the layout-specific allocation checks, diagnostics, and remedy.

## Complete Example

### Input: PyPTO Program

```python
import pypto.language as pl

@pl.program
class MulKernel:
    @pl.function
    def mul_kernel_2d(self,
                     a: pl.Tensor[[32, 32], pl.FP32],
                     b: pl.Tensor[[32, 32], pl.FP32],
                     c: pl.Tensor[[32, 32], pl.FP32]):
        # Load tiles
        tile_a = pl.load(a, [0, 0], [32, 32])
        tile_b = pl.load(b, [0, 0], [32, 32])

        # Multiply
        tile_c = pl.mul(tile_a, tile_b)

        # Store result
        pl.store(tile_c, [0, 0], c)
```

### Output: PTO-ISA MLIR

```mlir
module {
  func.func @mul_kernel_2d(%arg0: !pto.ptr<f32>,
                          %arg1: !pto.ptr<f32>,
                          %arg2: !pto.ptr<f32>) {
    // Constants
    %c32_index = arith.constant 32 : index
    %c1_index = arith.constant 1 : index
    %c0_index = arith.constant 0 : index

    // Tensor views
    %3 = pto.make_tensor_view %arg0, shape = [%c32_index, %c32_index]
         strides = [%c32_index, %c1_index] : !pto.tensor_view<?x?xf32>
    %4 = pto.make_tensor_view %arg1, shape = [%c32_index, %c32_index]
         strides = [%c32_index, %c1_index] : !pto.tensor_view<?x?xf32>
    %5 = pto.make_tensor_view %arg2, shape = [%c32_index, %c32_index]
         strides = [%c32_index, %c1_index] : !pto.tensor_view<?x?xf32>

    // Allocations
    %0 = pto.alloc_tile : !pto.tile_buf<loc=vec, dtype=f32, rows=32, cols=32, ...>
    %1 = pto.alloc_tile : !pto.tile_buf<loc=vec, dtype=f32, rows=32, cols=32, ...>
    %2 = pto.alloc_tile : !pto.tile_buf<loc=vec, dtype=f32, rows=32, cols=32, ...>

    // Load tile_a
    %6 = pto.partition_view %3, offsets = [%c0_index, %c0_index], sizes = [%c32_index, %c32_index]
         : !pto.tensor_view<?x?xf32> -> !pto.partition_tensor_view<32x32xf32>
    pto.tload ins(%6 : !pto.partition_tensor_view<32x32xf32>)
              outs(%0 : !pto.tile_buf<...>)

    // Load tile_b
    %7 = pto.partition_view %4, offsets = [%c0_index, %c0_index], sizes = [%c32_index, %c32_index]
         : !pto.tensor_view<?x?xf32> -> !pto.partition_tensor_view<32x32xf32>
    pto.tload ins(%7 : !pto.partition_tensor_view<32x32xf32>)
              outs(%1 : !pto.tile_buf<...>)

    // Multiply
    pto.tmul ins(%0 : !pto.tile_buf<...>, %1 : !pto.tile_buf<...>)
             outs(%2 : !pto.tile_buf<...>)

    // Store tile_c
    %8 = pto.partition_view %5, offsets = [%c0_index, %c0_index], sizes = [%c32_index, %c32_index]
         : !pto.tensor_view<?x?xf32> -> !pto.partition_tensor_view<32x32xf32>
    pto.tstore ins(%2 : !pto.tile_buf<...>)
               outs(%8 : !pto.partition_tensor_view<32x32xf32>)

    return
  }
}
```

## Variable Mapping

### Internal Tracking

The codegen maintains several mappings to track MLIR variable names:

| Mapping | Purpose | Example |
| ------- | ------- | ------- |
| `var_to_mlir_` | IR variable → MLIR SSA name | `"tile_a"` → `"%0"` |
| `tensor_to_view_` | Parameter → tensor_view | `"a"` → `"%3"` |
| `memref_to_mlir_` | MemRef pointer → tile_buf | `memref.get()` → `"%0"` |
| `memref_to_tile_type_` | MemRef pointer → TileType | Used for deriving tile_buf types |

**SSA value naming**:

- Parameters: `%arg0`, `%arg1`, `%arg2`, ...
- Constants: `%c0_index`, `%c1_index`, `%c32_index`, `%c0_i64`, `%cst`, ...
- Results: `%0`, `%1`, `%2`, ...

### MemRef-based Resolution

For operations like `tile.mul`:

```python
tile_c = pl.mul(tile_a, tile_b)
```

The codegen:

1. Resolves `tile_a` → `%0` via `var_to_mlir_`
2. Resolves `tile_b` → `%1` via `var_to_mlir_`
3. Gets `tile_c`'s MemRef from its TileType
4. Maps MemRef → `%2` via `memref_to_mlir_`
5. Gets tile_buf type from `memref_to_tile_type_`
6. Generates: `pto.tmul ins(%0 : !pto.tile_buf<...>, %1 : !pto.tile_buf<...>) outs(%2 : !pto.tile_buf<...>)`

## Type Conversions

### DataType Mapping

| PyPTO DataType | MLIR Type |
| -------------- | --------- |
| `DataType::FP32` | `f32` |
| `DataType::FP16` | `f16` |
| `DataType::BF16` | `bf16` |
| `DataType::INT32` | `i32` |
| `DataType::INT64` | `i64` |
| `DataType::INT8` | `i8` |
| `DataType::UINT8` | `ui8` |

Tile and Buffer codegen prepare the signed `FloorDiv` and `FloorMod` lowering before function emission.
A dividend proved non-negative from literals or enclosing loop bounds and a positive constant divisor
permit `arith.divsi` or `arith.remsi` when the proof holds at the emitted width. Otherwise the emitter
uses `arith.floordivsi` or a signed remainder with a sign correction.

### Scalar Boolean Casts

`pl.cast(flag, dtype)` maps scalar `False` to numeric zero and `True` to numeric
one, for both literals and runtime values. BOOL uses MLIR `i1`, but must not be
interpreted as a signed one-bit integer during conversion.

| Destination | Lowering |
| ----------- | -------- |
| Signed integer | `arith.extui` from `i1` to the destination width |
| Unsigned integer | `arith.extui` to signless `iN`, then bridge to `uiN` |
| INDEX | `arith.index_castui` |
| Floating point | Zero-extend to `i32`, then `arith.sitofp` |
| BOOL | Identity |

The floating-point path uses an integer carrier because direct `(float)bool`
casts emitted by PTOAS are rejected by A3's device compiler. Ordinary signed
integer widening still uses sign extension. These rules apply to scalar casts;
tensor and tile conversion operators have their own lowering.

### Memory Space Mapping

| PyPTO MemorySpace | PTO Address Space |
| ----------------- | ----------------- |
| `MemorySpace::DDR` | `gm` (global memory) |
| `MemorySpace::Vec` | `vec` (vector buffer) |
| `MemorySpace::Mat` | `mat` (matrix buffer) |
| `MemorySpace::Left` | `left` |
| `MemorySpace::Right` | `right` |
| `MemorySpace::Acc` | `acc` (accumulator) |
| `MemorySpace::Bias` | `bias` (bias buffer) |

### Tile Buffer Attributes

Generated `alloc_tile` operations derive dtype and dimensions from TileType metadata, and
layout/fractal/pad/compact mode from the associated TileView (when available):

```mlir
!pto.tile_buf<
  loc=vec,             // PTO address space (from MemorySpace)
  dtype=f32,           // Element data type (from TileType)
  rows=32,             // Tile height (from TileType shape)
  cols=32,             // Tile width (from TileType shape)
  v_row=32,            // Virtual row size (= rows)
  v_col=32,            // Virtual column size (= cols)
  blayout=row_major,   // Block layout (from TileView, default: row_major)
  slayout=none_box,    // Scatter layout (from TileView, default: none_box)
  fractal=512,         // Fractal size in bytes, not elements (from TileView, default: 512)
  pad=0,               // Pad mode as int (from TileView, default: 0/null)
  compact=1            // Optional compact mode (normal=1; omitted for null=0)
>
```

**TileView-derived attributes**:

| Attribute | Source | Enum Values | Default |
| --------- | ------ | ----------- | ------- |
| `blayout` | `TileView::blayout` | `none_box`, `row_major`, `col_major` | `row_major` |
| `slayout` | `TileView::slayout` | `none_box`, `row_major`, `col_major` | `none_box` |
| `fractal` | `TileView::fractal` | uint64 | `512` |
| `pad` | `TileView::pad` | `null(0)`, `zero(1)`, `max(2)`, `min(3)` | `null(0)` |
| `compact` | `TileView::compact` | `null(0)`, `normal(1)` | `null(0)` |

When no TileView is associated with the MemRef, the codegen falls back to the default values listed above.
The `compact` attribute is omitted for its null default. Two paths set `normal(1)` automatically:

- A partial `tile.extract` into L0A/L0B, so TEXTRACT transfers only the logical `valid_shape` instead
  of treating box-alignment padding as data.
- An **Acc (L0C) tile whose valid rows are not provably equal to its physical rows**, as produced by the
  `tile.matmul`, `tile.matmul_bias`, and `tile.matmul_mx` deducers. `mad` always lays the product out
  with an N-fractal stride of `ceil(validRow/16)*16` taken from the *lhs* valid rows, while every Acc
  reader derives its stride from the compile-time physical `Rows` unless the tile is compact. Without
  the flag a runtime-narrowed accumulator is read back at a different pitch than it was written at.
  Only the **row** extent decides this — every Acc stride the ISA derives is a function of `validRow`
  alone, so a narrowed column extent keeps the non-compact form.

  Compact is stamped **only where the accumulator's layout is established**, never re-derived on an
  alias of it. `tile.matmul_acc` (and `matmul_mx_acc`) *inherit* the accumulator operand's mode,
  because the op reuses that operand's buffer in place and codegen aliases the two only when their
  full tile config matches. `tile.set_validshape` likewise inherits: it is metadata-only and may run
  *after* the buffer was written, so the pitch its readers must use is the one `mad` already wrote at
  — deriving a new one from the narrowed rows would re-interpret bytes that were never repacked.

  A buffer can also *declare* the mode at creation: `tile.create(..., target_memory=Acc,
  compact=True)`. A fresh L0C buffer has no prior bytes to re-interpret, so a declaration is not an
  alias re-derivation — and it is what `AutoTileMatmulL0` puts on the accumulator seed it synthesizes
  when it splits K, since `tile.matmul_acc` inherits from that seed and a non-compact one drags the
  whole chain, and the reader after the loop, back to the physical pitch. A declaration is also the
  only form that survives: a type a pass stamps onto a call is discarded as soon as any later pass
  re-deduces it (`InferTileMemorySpace` does), whereas a kwarg is re-read every time.

  `AccCompactValid` (see [Verifier](../passes/99-verifier.md)) checks both halves of the contract:
  every `tile.matmul_acc` accumulates into a compact buffer when `mad`'s pitch differs from the
  accumulator's physical row count, and no tile outside Left/Right/Acc carries a compact mode at
  all.

Note that the Acc → L1 readers (`TExtractAccToMat`, `TMovCcToCb`) have no `CompactMode` branch in
PTO-ISA on either a2a3 or a5, so a runtime-narrowed accumulator consumed by `tile.extract` /
`tile.move` into L1 still reads at the physical `Rows` pitch. That gap needs a matching PTO-ISA change.

## Kernel Wrapper Generation (PTO Backend)

The PTO backend wraps each ptoas-generated InCore function for runtime dispatch. See [PTO Kernel Wrapper Generation](02-kernel_wrapper.md) for the output layout, runtime configuration, argument unpacking, and SPMD identity parameters.

## See Also

- [Pass Manager](../passes/00-pass_manager.md): Understanding pass pipeline
- [IR Builder](../ir/06-builder.md): Constructing IR programmatically
- [Operator Organization](../ir/05-operators.md): Block operation details
- [PTOAS Op Status Matrix](../ptoas-op-status.md): Frontend / ST coverage per PTOAS op
