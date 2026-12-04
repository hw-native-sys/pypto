# RegScope User Manual

Use this manual to write A5 AIV kernels with `pl.reg_scope()`. The vector
addition example covers Tile movement, register arithmetic, and masked
writeback. Chapter 7 describes the register operations and their IR.

## 1. When to use RegScope

RegScope defines a register computation within InCore code. Use it for
multi-step vector expressions, masked writeback, grouped reductions, and
register-level access to the unified buffer (UB).

| Construct | Use |
| --------- | --- |
| Tile operations | Express data movement, matmul, and vector computation on Tiles. |
| `pl.reg_scope()` | Load vectors from Vec Tiles, compute in registers, and write selected lanes back. |
| `pl.simt_scope()` | Express per-thread indexing and computation. |

Native VF execution uses **A5 (Ascend950), AIV, and ONBOARD**. It runs in
standalone AIV kernels and on the AIV side of supported mixed Groups. Use
PTOAS v0.79 or newer, the matching CANN/Bisheng toolchain, and the Simpler
runtime pinned by PyPTO. Compiling and linking can run without a device.
Running and checking the result require an allocated A5 device.

[Programming model](../03-programming-model.md) · [VF execution](../../dev/codegen/03-vpto-vf-integration.md) · [Compilation](../execution/00-compile.md)

## 2. Write your first RegScope kernel

Save the example as `vector_add_reg.py`. Each input and the output have
storage for 64 elements. Passing `n=64` updates the whole row. Smaller values
update only the prefix. Loading the old output preserves inactive lanes when
the entire Tile is written back to GM.

```python
import argparse

import pypto.language as pl
import torch
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig


@pl.jit.incore
def add_body(
    lhs: pl.Tensor[[1, 64], pl.FP32],
    rhs: pl.Tensor[[1, 64], pl.FP32],
    out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
    n: pl.Scalar[pl.INDEX],
) -> pl.Tensor[[1, 64], pl.FP32]:
    a = pl.reshape(pl.load(lhs, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec), [64])
    b = pl.reshape(pl.load(rhs, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec), [64])
    c = pl.reshape(pl.load(out, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec), [64])
    with pl.reg_scope():
        x = pl.reg.load(a, lanes=64)
        y = pl.reg.load(b, lanes=64)
        active = pl.reg.active_mask(n, lanes=64)
        summed = pl.reg.add(x, y)
        c = pl.reg.store(c, value=summed, mask=active)
    return pl.store(pl.reshape(c, [1, 64]), [0, 0], out)


@pl.jit
def vector_add(
    lhs: pl.Tensor[[1, 64], pl.FP32],
    rhs: pl.Tensor[[1, 64], pl.FP32],
    out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
    n: pl.Scalar[pl.INDEX],
) -> pl.Tensor[[1, 64], pl.FP32]:
    return add_body(lhs, rhs, out, n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    cfg = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        save_kernels_dir="build/vector_add_reg",
        dump_passes=True,
    )
    compiled = vector_add.compile(config=cfg)
    compiled.load()
    print(compiled.output_dir)
    if args.device is None:
        return
    run_cfg = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=args.device,
    )
    lhs = torch.arange(64, dtype=torch.float32).reshape(1, 64)
    rhs = torch.full_like(lhs, 2)
    for n in (0, 37, 64):
        out = torch.full_like(lhs, -1)
        compiled(lhs, rhs, out, n, config=run_cfg)
        expected = torch.full_like(lhs, -1)
        expected[:, :n] = lhs[:, :n] + rhs[:, :n]
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


if __name__ == "__main__":
    main()
```

Run `python vector_add_reg.py` to compile and link. On an allocated device,
run `python vector_add_reg.py --device <device_id>` to check an empty prefix,
a partial prefix, and the entire row. With task-submit, use
`task-submit --device auto --run 'python vector_add_reg.py --device "$TASK_DEVICE"'`.

The caller keeps the runtime `active_mask` count in `[0, 64]`. Each input
`reg.load` reads the full 64 elements and requires all of them to be
initialized. The mask controls only the elements written by `reg.store`.

## 3. Types, memory, and scope

- `pl.Reg[lanes, dtype]` describes a VecReg. Use `pl.Reg[lanes, pl.BOOL, pl.RegKind.MaskReg]`
  for a mask. Operations usually infer the type. The lane count is a positive
  static integer, and the backend chooses the physical register layout.
- The region implicitly captures external Vec Tiles and read-only Scalars.
  Prepare Tiles outside and access their UB storage with `pl.reg.load` and
  `pl.reg.store` inside.
- Registers and locally defined Scalars stay in the region. Write results to
  an external Tile with `reg.store`, `reg.scatter`, or a dense store. The
  returned Tile aliases the destination and retains its `valid_shape`.
- Enter `reg_scope` from a device context. An explicit
  `pl.at(level=pl.Level.CORE_GROUP)` can establish it before outlining.
  Mixed expansion must place the region on AIV. RegScope cannot nest or run
  directly in orchestration.
- Contiguous offsets typically count elements. Packed FP4 counts byte
  carriers. Padded BF16 NZ RowPlusOne stores count physical BF16 elements.
  Static accesses are checked against capacity and initialization. For dynamic
  accesses, the caller is responsible for both.

## 4. Common patterns

| Task | Pattern |
| ---- | ------- |
| Handle a tail | Use `active_mask` for a prefix or `index_gen` and `compare` for a per-chunk mask. Masked stores preserve unwritten elements. |
| Convert types | Use `convert` with the rounding and saturation settings for the dtype pair. Use `interpret_cast` to preserve the bits and adjust the lane count to the element width. |
| Compute in groups | Use `reduce_max` or another grouped reduction to produce one lane per group. Expand the result with `group_broadcast`. Group counts are 1, 2, 4, and 8. |
| Access by index | Use `gather_lanes` to reorder a register or `gather` and `scatter` to access UB. Keep active indices in range and active scatter indices distinct. |
| Repeat an operation | Use `pl.unroll` for small static repetitions or `pl.hardware_loop(stop, init_values=...)` to require hardware loop lowering. |

`pl.hardware_loop` goes inside RegScope. It starts at zero, takes unit steps,
and supports up to four nested levels. A nonempty static count is at most
65,535. The caller is responsible for dynamic counts and memory bounds. Carry
VecRegs and MaskRegs through `init_values` and `pl.yield_`. For UReg dense
stores, use the sequential `pl.range` pattern in section 7.5. The native VF
path rejects runtime branches and `while`. Use masks and `select` for per-lane choices.

[Control flow](02-control-flow.md) · [Hardware loops](../../dev/codegen/03-vpto-vf-integration.md#required-hardware-loops)

## 5. Synchronization and Tile handoff

| Boundary | Synchronization |
| -------- | --------------- |
| Tile transfer into UB, VF call, and transfer to GM | PyPTO preserves Tile operands and call effects. PTOAS inserts MTE2 → V and V → MTE3 events based on caller dependencies. |
| UB accesses inside a VF | `auto_sync=True` is the default. PTOAS inserts barriers based on overlapping memory accesses and SSA dependencies. |
| Explicit UB synchronization | `pl.reg_scope(auto_sync=False)` disables automatic UB barriers for the helper. Use `pl.reg.mem_bar` to order conflicting accesses in the region. |

The snippet assumes `tile` is an initialized, contiguous FP32 Vec Tile. A
load followed by a store forms a WAR dependency. A store followed by a load
forms a RAW dependency. The final two stores form a WAW dependency.

```python
with pl.reg_scope(auto_sync=False):
    x = pl.reg.load(tile, lanes=64)
    pl.reg.mem_bar("VLD_VST")
    tile = pl.reg.store(tile, value=x)
    pl.reg.mem_bar("VST_VLD")
    y = pl.reg.load(tile, lanes=64)
    pl.reg.mem_bar("VLD_VST")
    tile = pl.reg.store(tile, value=y)
    pl.reg.mem_bar("VST_VST")
    tile = pl.reg.store(tile, value=x)
```

`mem_bar` orders UB accesses inside one VF. The caller or the relevant
pipeline mechanism handles DMA, GM, cross-scope, and cross-core synchronization.
Manual scopes also need barriers for loop-carried conflicts. `VV_ALL` covers
vector memory accesses. Section 7.2 lists the other barrier types.

[Caller and VF synchronization](../../dev/codegen/03-vpto-vf-integration.md#two-synchronization-boundaries)

## 6. Compilation options

| Setting | Usage |
| ------- | ----- |
| Device target | For explicit JIT compilation use `RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)`. |
| Automatic UB barriers | `pl.reg_scope(auto_sync=True)` is the default. The setting applies per scope. |
| Register spill | `allow_reg_spill=True` is the default. Set `allow_reg_spill=False` in `RunConfig`, `CompileOptions`, or `ir.compile` to treat A5 RegScope VF spill as a compilation error. |
| Artifacts | `RunConfig(save_kernels_dir=..., dump_passes=True)` saves output and IR dumps. Find the helper through `vpto_sources` in `kernel_config.py`. Manual scopes use the same bundle compilation path. |

[Compilation options and artifacts](../execution/00-compile.md)

## 7. Operations and IR reference

Short API names use the `pl.reg.` prefix. Matching PyPTO IR operation names
use `reg.`. The tables give operands, attributes, results, and constraints.
`pto.vmi.*` names refer to PTOAS operations.

### 7.1 IR structure and types

| Representation | Role |
| -------------- | ---- |
| `RegScopeStmt` | Holds the body and automatic synchronization attribute. The frontend derives captures. |
| `RegType` and `RegKind` | A VecReg has a dtype and lane count. A MaskReg uses BOOL. Dense stores produce and consume opaque UReg state. |
| `Call`, `AssignStmt`, and `EvalStmt` | Result-producing `reg.*` operations bind SSA values. `reg.mem_bar` is a standalone statement. Paired results form a TupleType with region-local projections. |
| `FunctionType.VF` | Helper produced by `OutlineRegScopes`. Captured Tiles and Scalars become parameters. Written Tile aliases can become outputs. The helper is linked with its caller in one InCore kernel. |
| `ForStmt` and `HardwareLoopPolicy` | Sequential loops carry state using `init_values` and `pl.yield_`. `pl.hardware_loop` selects the `Require` policy. |

For `reg.load(tile, offset, lanes=...)`, the Tile and offset are operands and
`lanes` is an attribute. For `reg.store`, the Tile, offset, value, and
optional mask are operands, and `block_stride` is an optional attribute.
The DSL normalizes defaults before building the IR.

In the chapter 2 example, look in `passes_dump/*_after_OutlineRegScopes.py`
for the VF receiving `a`, `b`, `n`, and InOut Tile `c`. The simplified
IR below omits SSA suffixes and Tile type details.

```text
VF add_body_vf_0(a: Vec Tile, b: Vec Tile, n: INDEX, c: InOut Vec Tile):
    with reg_scope():
        x: Reg<64, FP32, VecReg> = reg.load(a, 0, lanes=64)
        y: Reg<64, FP32, VecReg> = reg.load(b, 0, lanes=64)
        active: Reg<64, BOOL, MaskReg> = reg.active_mask(n, lanes=64)
        summed: Reg<64, FP32, VecReg> = reg.add(x, y, pmode="zero")
        written: Vec Tile = reg.store(c, 0, summed, active)
    return c

InCore add_body(...):
    c = add_body_vf_0(a, b, n, c)
    return tile.store(reshape(c, [1, 64]), [0, 0], out)
```

#### Common parameters and dtypes

| Parameter | Meaning |
| --------- | ------- |
| `value`, `lhs`, `rhs` | Input VecRegs. Binary vector operands have identical dtype, signedness and lane count. |
| `mask` | Governing BOOL MaskReg with the same lanes as the input vector. Optional only where the signature has `mask=None`. |
| `seed` | Required governing MaskReg for comparison; inactive seed lanes produce false result lanes. |
| `scalar` | Scalar SSA value or numeric literal. Existing SSA dtype must match the required scalar dtype; there is no implicit cast. |
| `dtype` | A dtype constant such as `pl.FP32`; specifies generator output or conversion destination dtype. |
| `lanes` | Static positive logical element count, supplied by keyword for generators and loads. |
| `pmode` | Inactive-result policy. Only `"zero"` is accepted, so inactive vector lanes become zero. |

`*` in a signature starts keyword-only parameters. Omitted optional masks mean
all lanes participate. Element-wise arithmetic usually preserves the input vector dtype and lane count.
See each operation for output type and lane changes. DSL
numeric literals are normalized to the requested scalar dtype;
Python `bool` is not accepted as an integer argument. Raw IR and Builder operands
must already have the required dtype.

The tables use the following exact dtype sets:

| Set | Dtypes |
| --- | ------ |
| `F` | FP16, FP32 |
| `I` | INT8, UINT8, INT16, UINT16, INT32, UINT32 |
| `S` | INT8, INT16, INT32 |
| `I16_32` | INT16, UINT16, INT32, UINT32 |
| `T` | FP16, BF16, FP32, INT8, UINT8, INT16, UINT16, INT32, UINT32 |
| `C` | FP16, BF16, FP32 and all `I` dtypes |

`+` denotes set union. BOOL is used only for masks; INDEX is used for offsets
and active-lane counts. No table entry implies support for other dtypes.

### 7.2 Memory and synchronization

| API signature | Parameters and behavior | Result | Dtypes |
| ------------- | ----------------------- | ------ | ------ |
| `load(tile, offset=0, *, lanes)` | `tile`: source Tile in Vec UB memory. `offset`: starting element index (INDEX Scalar or integer literal). Reads `lanes` consecutive elements. | VecReg with `lanes` and Tile dtype | `T` + FP4E2M1X2, FP4E1M2X2, FP8E4M3FN, FP8E5M2 |
| `store(tile, offset=0, value=None, mask=None, *, block_stride=None)` | `tile`: destination Vec Tile. `offset`: starting element index. `value`: required VecReg despite the Python default. `mask`: optional write mask. Only active lanes are written; other destination elements are preserved. | Tile alias of `tile` | `T`; value and Tile dtype must match |

`block_stride` is an optional positive static integer in `[1, 32767]`, measured
in **32-byte blocks**; `offset` remains in elements. Omission preserves the
contiguous store. For element size `E`, block width `B = 32 / E`, active lane
`i` writes element `offset + (i // B) * block_stride * B + i % B`.
Inactive lanes and gaps retain their prior contents. Static bounds include the
last strided block; initialization checks credit only active written blocks.
Dynamic offsets remain caller-managed. The memory-effect query returns the
conservative bounding interval, including gaps, for dependency/lifetime analysis.
PyPTO emits the stride as an `i16` operand and a predicate with the vector's lane count.
If the mask is omitted, PyPTO emits `PAT_ALL`. PTOAS lowers BF16 block-stride stores to `vsstb`.
For example, `pl.reg.store(dst, 16, values, mask, block_stride=16)` writes
128 BF16 lanes into eight NZ panels at element offsets `16, 272, ..., 1808`.
Dynamic stride scalars are not exposed in this initial API.
Static initialization analysis records at most the first 256 blocks of each
strided store to bound compile-time work independently of the lane count.
Later blocks are not proved initialized by that store; initialize the destination
first when subsequent register loads need that larger region. This analysis
budget does not restrict the store's lane count or change its generated writes.

Offsets count **elements**, not bytes. Static offsets must be nonnegative and the
whole accessed footprint must fit the Tile capacity, including for masked
stores (`[offset, offset + lanes)` for contiguous stores). Static loads must lie inside initialized `valid_shape`; a later
mask cannot protect an uninitialized load. One-dimensional Tiles are directly
supported. Multidimensional Tiles require an explicit contiguous row-major View;
padded, boxed or compact layouts are rejected except the BF16 NZ RowPlusOne
store described below. Encoded FP4/FP8 loads also accept an implicit contiguous
2D view. View start offsets are included in address and allocation-bound checks.

#### Native encoded loads and padded NZ stores

For packed FP4, both `offset` and `lanes` count **byte carriers**, not individual
nibbles. PTOAS selects the physical load distribution from the logical dtype,
layout and uses. An aligned packed FP4 load followed by BF16 conversion can
lower to a physical `UNPK4` load and `P0` conversion.
FP8 loads use ordinary element counts; FP8-to-FP32 also selects the native widening
conversion. For raw UINT8 FP4 payload, first create a same-shape packed FP4 Tile
alias with `tile.reinterpret_view`.

A fully valid static BF16 Vec NZ Tile with `compact=pl.CompactMode.row_plus_one`
has logical dimensions `[rows, cols]`, where both dimensions are multiples of
16 and the view must have zero (or omitted) `start_offset`. The buffer
occupies `(rows + 1) * cols * 2` bytes. Write it directly with
`reg.store(nz, row * 16 + panel * (rows + 1) * 16, value, mask, block_stride=rows + 1)`.
The offset is a **physical BF16 element index**, not a logical ND index. Each
32-byte block lands in the same row of the next NZ panel; static offsets must
be 32-byte aligned and cannot start in padding. Ordinary loads and contiguous
stores on this padded view remain unsupported. A5 AIV `tile.assemble` can
insert the valid NZ payload into a standard Mat NZ tile using `pto.tinsert`;
the source pitch includes padding while the Mat pitch does not.

| Logical shape | UB bytes | Block stride |
| ------------- | -------: | -----------: |
| [16, 512] | 17,408 | 17 |
| [32, 128] | 8,448 | 33 |

Dynamic offsets and valid extents pass through when static checks cannot prove a
violation. The caller owns their runtime bounds and initialization. A store does
not enlarge `valid_shape`, allocate storage or create a snapshot: its result
aliases the destination and has exactly the destination Tile type.

| API signature | Parameters and behavior | Result |
| ------------- | ----------------------- | ------ |
| `gather(tile, offsets, mask, base_offset=0, *, pmode="zero")` | Read active UB indices. Use UINT32 indices for 32-bit elements and UINT16 for 8- or 16-bit elements. Offsets and mask have the same lane count. Inactive lanes are zero. | VecReg. INT8/UINT8 zero-extend to INT16/UINT16. Other dtypes are preserved. |
| `scatter(tile, offsets, value, mask, base_offset=0)` | Write active UB indices. Offsets, value, and mask have the same lane count. Active indices are distinct. The value dtype matches the Tile. | Destination Tile alias. Unselected elements are preserved. |
| `mem_bar(kind)` | Order UB accesses in one vecscope. `kind` is a case-sensitive compile-time string. | Statement only. |

The indices and `base_offset` count elements relative to the Tile view origin.
The caller maintains bounds and initialization for the active addresses.
The memory effect records the target root and mask and may have an unknown interval.

| Barrier family | `kind` |
| -------------- | ------ |
| Vector → vector | `VV_ALL`, `VST_VLD`, `VLD_VST`, `VST_VST` |
| Vector → scalar | `VS_ALL`, `VST_LD`, `VLD_ST`, `VST_ST` |
| Scalar → vector | `SV_ALL`, `ST_VLD`, `LD_VST`, `ST_VST` |
| Scalar → scalar | `SS_ALL`, `ST_LD`, `LD_ST`, `ST_ST` |

### 7.3 Vectors, masks, and element-wise operations

#### Vector and mask generators

| API signature | Parameters and behavior | Result | Dtypes |
| ------------- | ----------------------- | ------ | ------ |
| `broadcast(scalar, *, lanes, dtype)` | Repeat a scalar or one-lane VecReg into every lane. Input dtype must equal `dtype`. | VecReg | `T` |
| `index_gen(base, *, lanes, dtype, order="ascending")` | `base`: scalar start value; result lane `i` is `base + i`. `order` accepts only `"ascending"`. Base dtype must equal `dtype`. | VecReg | `F + I`; BF16 is rejected during type deduction, before codegen |
| `full_mask(*, lanes)` | Activate every logical lane. | BOOL MaskReg | BOOL |
| `active_mask(active_lanes, *, lanes)` | Activate the prefix `[0, active_lanes)` using a static or runtime INDEX count. Constants are checked against `[0, lanes]`; callers must keep runtime counts in that range. Zero creates an all-false mask; the input count is unchanged. | BOOL MaskReg | BOOL |

#### Vector arithmetic

Each API below has signature `(lhs, rhs, mask=None, *, pmode="zero")` and returns
a VecReg. `lhs` and `rhs` are same-type vectors; an optional `mask` governs both
inputs and zeroes inactive result lanes.

| API | Active-lane calculation | Dtypes |
| --- | ----------------------- | ------ |
| `add` | `lhs + rhs` | `T` |
| `sub` | `lhs - rhs` | `T` |
| `mul` | `lhs * rhs` | FP16, BF16, FP32, INT16, UINT16, INT32, UINT32 |
| `div` | `lhs / rhs` | `F` |
| `minimum` | Elementwise minimum | `T` |
| `maximum` | Elementwise maximum | `T` |

#### Unary arithmetic

Each API below has signature `(value, mask=None, *, pmode="zero")` and returns
a VecReg. `value` is the input vector and `mask` is optional.

| API | Active-lane calculation | Dtypes |
| --- | ----------------------- | ------ |
| `abs` | Absolute value | `F + S` and BF16 |
| `neg` | `-value` | `F + I` |
| `relu` | `max(value, 0)` | FP16, FP32, INT32 |
| `exp` | Natural exponential `exp(value)` | `F` |
| `log` | Natural logarithm `ln(value)` | `F` |
| `sqrt` | Square root | `F` |

#### Integer bitwise operations and vector shifts

The binary signature is `(lhs, rhs, mask=None, *, pmode="zero")`.
`bitwise_not` has signature `(value, mask=None, *, pmode="zero")`.
All return VecRegs, accept `I` only, and use optional same-lane masks.
For vector shifts, `rhs` supplies a separate integer shift amount for each lane
and must match `lhs` in dtype and lanes.

| API | Active-lane calculation | Dtypes |
| --- | ----------------------- | ------ |
| `bitwise_and` | Integer bitwise AND | `I` |
| `bitwise_or` | Integer bitwise OR | `I` |
| `bitwise_xor` | Integer bitwise XOR | `I` |
| `bitwise_not` | Integer bitwise complement | `I` |
| `shift_left` | Left shift | `I` |
| `shift_right` | Arithmetic right shift for signed input, logical right shift for unsigned input | `I` |

These are vector operations. For boolean predicate masks, use `mask_and`,
`mask_or`, `mask_xor` and `mask_not` below.

#### Vector-scalar arithmetic and shifts

Each API below has signature `(value, scalar, mask, *, pmode="zero")` and returns
a VecReg. `value` is the vector, `scalar` is applied to every lane, and `mask` is
**required**. Unlike these APIs, `broadcast` creates a separate vector value.

| API | Active-lane calculation | Vector dtypes | Scalar dtype |
| --- | ----------------------- | ------------- | ------------ |
| `adds` | `value + scalar` | `F + I` and BF16 | Same as vector |
| `muls` | `value * scalar` | `F + I16_32` | Same as vector |
| `maximums` | `max(value, scalar)` | `F + I` and BF16 | Same as vector |
| `minimums` | `min(value, scalar)` | `F + I` and BF16 | Same as vector |
| `shift_lefts` | Left shift each lane by `scalar` | `I` | INT16 |
| `shift_rights` | Signedness-aware right shift each lane by `scalar` | `I` | INT16 |

Scalar-shift amounts are INT16 in PyPTO and emitted as PTOAS signless `i16`.
Existing INT32 SSA shift amounts are rejected instead of being silently narrowed.

#### Comparison, selection and mask logic

| API signature | Parameters and behavior | Result | Dtypes |
| ------------- | ----------------------- | ------ | ------ |
| `compare(lhs, rhs, seed, *, predicate)` | Compare same-type vectors under required `seed`. `predicate` chooses the comparison. | BOOL MaskReg with input lanes | `C` |
| `compares(value, scalar, seed, *, predicate)` | Compare each lane to `scalar`, whose dtype matches `value`, under required `seed`. | BOOL MaskReg with input lanes | `C` |
| `select(mask, true_value, false_value)` | Lane `i` is `true_value[i]` when `mask[i]` is true, else `false_value[i]`. True/false vectors must match in dtype and lanes. | VecReg | `F + I` and BF16 |
| `gather_lanes(value, indices)` | Lane `i` is `value[indices[i]]`. `indices` is an integer vector with the same storage width and lanes as `value`; runtime indices must be within source lanes. | VecReg | `F + I`, with lane restrictions below |
| `mask_and(lhs, rhs)` | Boolean AND of same-lane masks | BOOL MaskReg | BOOL |
| `mask_or(lhs, rhs)` | Boolean OR of same-lane masks | BOOL MaskReg | BOOL |
| `mask_xor(lhs, rhs)` | Boolean XOR of same-lane masks | BOOL MaskReg | BOOL |
| `mask_not(value)` | Boolean inversion of a mask | BOOL MaskReg | BOOL |

`predicate` is required. Integer and floating-point inputs accept `"eq"`, `"ne"`,
`"lt"`, `"le"`, `"gt"` and `"ge"`. Integer comparisons follow the vector dtype
signedness. Floating-point inputs also accept `"oeq"`, `"one"`, `"olt"`,
`"ole"`, `"ogt"` and `"oge"`, which return false if either operand is NaN. A comparison's
seed has the same lane count as its input and result. Mask logic has no additional
predication mask or `pmode`; `select` uses both value operands and its mask is the
selection condition, not an inactive-lane policy.

`gather_lanes` maps to PTOAS `vselr`, a register permutation, and does not access
memory. Its supported source/index lane counts depend on element storage width:

| Element width | Supported lanes | Index dtypes |
| ------------- | --------------- | ------------ |
| 8 bits | 64, 128, 256 | INT8, UINT8 |
| 16 bits | 64, 128 | INT16, UINT16 |
| 32 bits | 64 | INT32, UINT32 |

#### Extended VMI operations and multiple results

These operations emit their matching `pto.vmi.v*` operation. `mula`, `intlv`,
and `dintlv` accept an optional mask. The others require an execution mask.
`expdif`, `axpy`, `mula`, `lrelu`, `prelu`, `mull`, `intlv`, and `dintlv` accept
`pmode="zero"`. Unless otherwise specified, vector operands agree in dtype,
signedness, and lane count. The DSL normalizes Python scalar literals for
`axpy` and `lrelu` to the vector dtype. Scalar SSA operands retain their types.

| API (positional arguments) | VMI op | Result and contract |
| -------------------------- | ------ | ------------------- |
| `expdif(x, max_value, mask)` | `vexpdif` | Fused `exp(x - max_value)`; FP16/FP32 inputs, always FP32 result |
| `axpy(x, acc, alpha, mask)` | `vaxpy` | Fused `alpha * x + acc`; FP16/FP32, scalar alpha |
| `mula(acc, lhs, rhs, mask=None)` | `vmula` | Fused `acc + lhs * rhs`; FP16/BF16/FP32 or signed/unsigned 16/32-bit integers |
| `lrelu(x, slope, mask)` | `vlrelu` | Leaky ReLU; FP16/FP32, scalar slope |
| `prelu(x, alpha, mask)` | `vprelu` | PReLU; FP16/FP32, per-lane alpha vector |
| `mull(lhs, rhs, mask)` | `vmull` | `(low, high)` 32-bit product halves; INT32/UINT32, 64/128/256 lanes |
| `addc(lhs, rhs, mask)` | `vaddc` | `(result, carry)`; INT32/UINT32 |
| `subc(lhs, rhs, mask)` | `vsubc` | `(result, not_borrow)`; INT32/UINT32 |
| `addcs(lhs, rhs, carry_in, mask)` | `vaddcs` | `(result, carry_out)` for `lhs + rhs + carry_in`; INT32/UINT32 |
| `subcs(lhs, rhs, carry_in, mask)` | `vsubcs` | `(result, not_borrow_out)` for `lhs - rhs - (1 - carry_in)`; INT32/UINT32 |
| `intlv(lhs, rhs, mask=None)` | `vintlv` | `(low, high)` interleaved vectors; even lane count |
| `dintlv(lhs, rhs, mask=None)` | `vdintlv` | `(even, odd)` deinterleaved vectors; even lane count |

The execution mask is interpreted at the input width. Carry and borrow masks
are distinct from the execution mask. A true subtraction carry indicates no
borrow. Bind a tuple result before indexing, or unpack it directly. Carry
individual registers through control-flow joins and loops.

### 7.4 Conversion, reduction, and rearrangement

#### Numeric conversion

`convert(value, *, dtype, rounding=None, saturate=None)` returns a VecReg with the
same lanes and destination `dtype`, except packed FP4 decoding doubles the lane count. `value` is the source VecReg. `rounding`
selects rounding for supported narrowing conversions; `saturate` explicitly
chooses saturation. They are not universal flags: only the pairs below accept them.

| Source | Destination | `rounding` | `saturate` |
| ------ | ----------- | ---------- | ---------- |
| FP16 | FP32 | Must be omitted | Must be omitted |
| BF16 | FP32 | Must be omitted | Must be omitted |
| FP4E2M1X2 / FP4E1M2X2 | BF16 | Must be omitted | Must be omitted |
| FP8E4M3FN / FP8E5M2 | FP32 | Must be omitted | Must be omitted |
| FP32 | FP16 | R/A/Z; DSL default R | Required: True or False |
| FP32 | BF16 | R/A/Z; DSL default R | Required: True or False |
| FP32 | FP8E4M3FN | R/A/Z; DSL default R | Required: True or False |
| FP32 | INT32 | R/A/F/C/Z; DSL default Z | Required: True or False |
| INT32 | FP32 | Must be omitted | Must be omitted |
| INT8 | FP16 | Must be omitted | Must be omitted |
| INT8 | INT16 | Must be omitted | Must be omitted |
| INT16 | INT32 | Must be omitted | Must be omitted |
| UINT8 | UINT16 | Must be omitted | Must be omitted |
| UINT16 | UINT32 | Must be omitted | Must be omitted |
| INT32 | INT8 | Must be omitted | Required: False |
| INT8 / UINT8 | INT32 / UINT32 (same signedness) | Must be omitted | Must be omitted |
| INT32 | INT16 | Must be omitted | Required (True or False) |
| INT16 | INT8 | Must be omitted | Required: False |
| UINT32 | UINT16 / UINT8 | Must be omitted | Required (True or False) |
| UINT16 | UINT8 | Must be omitted | Required (True or False) |
| FP16 | BF16 | R/A/H/Z (DSL default R) | Must be omitted |
| BF16 | FP16 | R/A/H/Z (DSL default R) | Required (True or False) |
| FP32 | INT16 | R/A/F/C/Z (DSL default Z) | Required (True or False) |
| FP16 | INT32 | R/A/F/C/Z (DSL default Z) | Must be omitted |
| FP16 | INT16 / INT8 / UINT8 | R/A/F/C/Z (DSL default Z) | Required (True or False) |
| BF16 | INT32 | R/A/F/C/Z (DSL default Z) | Required (True or False) |
| FP32 | FP8E5M2 | R/A/H/Z (DSL default R) | Required (True or False) |
| FP16 / BF16 | FP8E4M3FN / FP8E5M2 | R/A/H/Z (DSL default R) | Required (True or False) |
| FP8E4M3FN / FP8E5M2 | FP16 / BF16 | Must be omitted | Must be omitted |

R rounds to nearest with ties to even; A rounds away from zero; F rounds
toward negative infinity; C toward positive infinity; Z toward zero and H rounds half up where listed.
`saturate=True` selects saturation (clamping to the target range);
`saturate=False` selects non-saturating conversion.
Same-dtype DSL conversion returns the original register if both optional
attributes are omitted. Other dtype pairs are rejected.
FP8 conversions preserve logical lanes as compact FP8 values.
Use `interpret_cast(result, dtype=pl.UINT8)` to store their raw bytes through
an integer Tile. FP8 arithmetic and direct register stores remain unsupported.
Packed FP4-to-BF16 converts each carrier to a native VMI `bf16x2` element, then
reinterprets it as two consecutive BF16 lanes; no lookup table is used.

Raw IR/Builder calls must supply normalized rounding explicitly
where required; the defaults above are supplied by the DSL wrapper.

#### Reduction and grouped broadcast

| API signature | Parameters and behavior | Result | Dtypes |
| ------------- | ----------------------- | ------ | ------ |
| `reduce_sum(value, mask, *, reassoc=False, group_size=None)` | Sum active lanes. `reassoc=True` permits hardware tree reassociation and is required for floating input; integers accept either value. | One-lane VecReg, or one lane per group | `F + I16_32` |
| `reduce_max(value, mask, *, group_size=None)` | Maximum of active lanes | One-lane VecReg, or one lane per group | `F + I16_32` |
| `reduce_min(value, mask, *, group_size=None)` | Minimum of active lanes | One-lane VecReg, or one lane per group | `F + I16_32` |
| `group_broadcast(value, *, lanes)` | Expand a grouped result back across its groups | VecReg with `lanes` lanes, same dtype | `F + I16_32` |

`value` is the source vector; required `mask` has the **source** lane count, not
one lane. Inactive inputs contribute 0 for sum, the dtype minimum (or negative
infinity) for max, and the dtype maximum (or positive infinity) for min. No
implicit widening is performed. Results remain local registers; use `store` to
write the output elements.

Omitting `group_size` reduces the whole vector to one lane. Supplying it splits
the source into equal contiguous groups of that width and produces one lane per
group, in group order — PTOAS `vcadd`/`vcmax`/`vcmin` with a group count. The
group width must divide the source lane count, and the resulting **group count**
must be 1, 2, 4 or 8: A5 has no other grouped layout, so a 16-group request is
rejected at trace time rather than during layout assignment. MX-style group-32
quantization over 64 lanes is therefore `group_size=32`, giving two groups.

`group_broadcast` consumes exactly such a result and writes each group's value
back across that group's lanes, so a per-group scale can divide the activations
it came from. The group count is the source lane count — it is never passed
separately, since it could only disagree with the operand. `lanes` is the width
to expand back to and must be a multiple of the group count.

#### Bit reinterpretation, histograms, and grouped masks

| API | PTOAS operation | Contract |
| --- | --------------- | -------- |
| `interpret_cast(value, *, dtype)` | `vinterpret_cast` | Preserve every bit, without numeric conversion. Source and destination use `T`; result lanes equal `input_lanes * input_bits / output_bits`, which must be integral. |
| `chist(acc, source, mask)` | `vchist` | `result[b] = acc[b] + count(active source <= b)`, modulo 65536. |
| `dhist(acc, source, mask)` | `vdhist` | `result[b] = acc[b] + count(active source == b)`, modulo 65536. |
| `create_group_mask(active_elems_per_group, *, num_groups, group_size)` | `create_group_mask` | Return a BOOL MaskReg with `num_groups * group_size` lanes. Lane `i` is active iff `i % group_size < active_elems_per_group`. |

Histogram `source` is a UINT8 VecReg; its governing mask has the **source**
lane count. The independent accumulator and result are UINT16 VecRegs with
128 or 256 bins, covering 0–127 or 0–255. The mask does not gate accumulator
bins: an empty mask returns the accumulator unchanged. Both operations return
new register values without mutating `acc`. Cumulative bins 128–255 include
counts from values below 128 as well. Results can be stored back over the loaded
accumulator with `pl.reg.store`; PTOAS determines ordering from memory and SSA
dependencies. The A5 regression covers both histogram operations with in-place
128/256-bin updates, including accumulator wraparound.

Grouped-mask geometry consists of positive static integers. The active count
is an INDEX scalar or integer literal in `[0, group_size]`; dynamic counts are
supported and callers must keep them in range. Constant counts are validated.
These four APIs have no `pmode` argument and access no UB memory themselves.

### 7.5 Compaction and dense stores

| API signature | Operands, results, and constraints |
| ------------- | ---------------------------------- |
| `squeeze(value, mask)` | Stable compaction of a full 256-byte UINT16 or UINT32 VecReg with 128 or 64 lanes respectively. Returns a VecReg of the same type with only the selected prefix defined. |
| `squeeze_store_init(dst, offset=0)` | Open a stream and return UReg state. Evaluate the element offset relative to the target view once. Preserve the destination bytes. |
| `squeeze_store_step(curr_ureg, dst, value, mask)` | Consume the current UReg, append selected lanes to the original destination in order, and return the next UReg. The mask and value have the same lane count. |
| `squeeze_store_flush(final_ureg, dst)` | Consume the final UReg, write the remainder, and return the destination Tile alias. Each stream must flush exactly once, including when there are zero steps. |

Use a static, contiguous Vec Tile matching the UINT16 or UINT32 source. The
Tile can be one-dimensional or a contiguous row-major view that can be
flattened without a copy. Capacity must cover `offset + sum(selected_lanes)`.
Read only initialized elements. Consume each UReg once and reserve the
target region and its aliases for one active stream.

```python
with pl.reg_scope():
    state = pl.reg.squeeze_store_init(dst, offset=7)
    for i, (current,) in pl.range(0, 4, init_values=(state,)):
        value = pl.reg.load(src, offset=i * 64, lanes=64)
        keep = pl.reg.active_mask(9, lanes=64)
        next_state = pl.reg.squeeze_store_step(current, dst, value, keep)
        final_state = pl.yield_(next_state)
    written = pl.reg.squeeze_store_flush(final_state, dst)
```

The example reads from a 256-element UINT32 Vec Tile `src` and writes
`dst[7:43]` in a contiguous UINT32 Vec Tile with at least 43 elements.
Physical register lowering requires at least the value or the mask to vary
across iterations of a repeated step. Steps within the same scope must have
distinguishable value or mask producers. See the supported operation subset
and the toolchain requirements for consecutive streams.
[Dense stores](../../dev/language/06-register-operations.md#stable-compaction-and-dense-stores)

### 7.6 IR Builder, inspection, and validation

| API | Meaning |
| --- | ------- |
| `with ib.reg_scope(span=None, *, auto_sync=True):` | Open a register region in Python IRBuilder. |
| `ib.emit_reg(name, op_name, args, kwargs=None, span=None)` | Create a named register operation. `op_name` is the registered name such as `"reg.add"`; `args` contains IR operands, `kwargs` operation attributes. |
| `ib.emit_reg_mem_bar(kind, span=None)` | Emit a statement-only explicit UB barrier. |
| `ib.emit_reg_store(name, tile, value, offset=0, mask=None, span=None, *, block_stride=None)` | Emit a named store and return the destination Tile alias. |
| `ir.get_reg_op_spec(name)` | Inspect the operation's region requirement and VMI emitter. |
| `ir.get_reg_memory_effect(call)` | Inspect a load/store's target Tile, known root allocation, read/write access, half-open element interval and optional mask. Unknown roots or interval endpoints remain unknown. |

`RegScopeValid` checks placement, types, lifetimes, hardware loops, and stream
legality. `MixedKernelExpanded` checks final placement in mixed kernels.
Use the same validation rules for raw IR and builders as in the DSL. Give raw
literals the required type, such as INDEX for offsets. The C++ builder
provides `BeginRegScope`, `EmitReg`, `EmitRegStore`, and `EndRegScope`. The
DSL printer uses `pl.reg_scope(auto_sync=False)` for a manual region. Binary
serialization preserves the scope attribute.
[Register operations and IR Builder](../../dev/language/06-register-operations.md)

## 8. Further examples and troubleshooting

### 8.1 Maximum absolute value in groups of 32

This reads a 64-element FP32 Vec Tile, computes one maximum absolute value
per group, and broadcasts each result across 32 lanes. `amax` has two lanes.

```python
with pl.reg_scope():
    value = pl.reg.load(src, lanes=64)
    mask = pl.reg.full_mask(lanes=64)
    magnitude = pl.reg.abs(value, mask)
    amax = pl.reg.reduce_max(magnitude, mask, group_size=32)
    expanded = pl.reg.group_broadcast(amax, lanes=64)
    dst = pl.reg.store(dst, value=expanded)
```

### 8.2 AIV post-processing after an AIC matmul

This converts the Cube matmul result to BF16 and moves it to local Vec UB.
The register region doubles the first 64 elements and keeps the original
BF16 values elsewhere.

```python
@pl.jit
def mixed_reg(
    a: pl.Tensor[[32, 32], pl.BF16],
    b: pl.Tensor[[32, 32], pl.BF16],
    out: pl.Out[pl.Tensor[[32, 32], pl.BF16]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        product = pl.matmul(pl.load(a, [0, 0], [32, 32]), pl.load(b, [0, 0], [32, 32]))
        low_precision = pl.cast(product, pl.BF16, mode="rint")
        vec = pl.tile.move(low_precision, target_memory=pl.MemorySpace.Vec)
        flat = pl.reshape(vec, [1024])
        with pl.reg_scope():
            value = pl.reg.load(flat, lanes=64)
            doubled = pl.reg.add(value, value)
            flat = pl.reg.store(flat, value=doubled)
        out = pl.store(pl.reshape(flat, [32, 32]), [0, 0], out)
    return out
```

When capturing a FIFO window directly, use a supported contiguous window
and keep the slot live until the VF and later Tile consumers finish.
[Mixed Group VF execution](../../dev/codegen/03-vpto-vf-integration.md#supported-execution-subset)

### 8.3 Find the failing stage

| Symptom | What to check |
| ------- | ------------- |
| `RegScope cannot nest`, or a register or local Scalar escapes | Check nesting and return values. Write results through an external Vec Tile. |
| Dtype, lane, layout, or initialization error | Check mask and vector widths, offset units, contiguous views, and the full read range against chapter 7. |
| `HardwareLoopPolicy.Require` error | Check the lexical RegScope, loop count, induction variable type, carried values, and nesting depth. |
| PTOAS or Bisheng compilation failure | Find the InCore kernel in `kernel_config.py` and inspect its `vpto_sources`. With spill checking enabled, the stack-usage error applies to the helper being compiled. |
| Final link or ELF validation failure | Inspect unresolved helper symbols and the `.text` entry offset. [VF execution](../../dev/codegen/03-vpto-vf-integration.md) |
| Incorrect device output | Check the whole output, including inactive lanes and adjacent regions. Inspect UB ranges and synchronization, then compare the generated Tile and VF code. |

[VF compilation, artifact inspection, and device examples](../../dev/codegen/03-vpto-vf-integration.md#run-the-complete-examples)
