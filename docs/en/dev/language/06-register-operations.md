# Register API reference

`pl.reg` provides logical vector and mask operations inside `pl.reg_scope()` on
A5 (Ascend950). This page lists every supported `pl.reg` operation, its parameters,
return type and dtype restrictions. All names in the tables have the `pl.reg.` prefix.

The compiler outlines each register scope early into a `FunctionType.VF`
device helper. The public `reg_scope()` syntax is unchanged. Captured Tiles
and Scalars become function parameters; Tile aliases can be returned, while
registers and local Scalars remain inside the helper.

## Scope and register values

```python
import pypto.language as pl

@pl.function(type=pl.FunctionType.InCore)
def kernel(
    src: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec],
    dst: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec],
):
    with pl.reg_scope():
        x = pl.reg.load(src, lanes=64)
        mask = pl.reg.active_mask(32, lanes=64)
        y = pl.reg.add(x, x, mask=mask)
        out = pl.reg.store(dst, value=y, mask=mask)
    z = pl.tile.add(out, out)
```

`pl.reg_scope(*, auto_sync=True)` has no captures, result list or yield.
`auto_sync` must be a compile-time bool; omitted or `True` retains automatic
UB barrier insertion, while `False` selects explicit synchronization. Scopes cannot
nest. The frontend accepts InCore and AIV device contexts, including an explicit
InCore scope inside an Opaque, Orchestration or Graph function before outlining.
After `ExpandMixedKernel`, the region must belong to an AIV function. Direct use
in orchestration code and orchestration scopes inside RegScope are rejected.
Explicit non-A5 targets are rejected; target checks wait until compilation if no
target has been selected.

### Explicit UB barriers

`pl.reg.mem_bar(kind: str) -> None` is a statement-only operation inside a
register scope. It emits exactly `pto.mem_bar "KIND"`; it cannot be assigned,
returned or used as an expression. `kind` is a case-sensitive compile-time
string with no default:

| Family | Accepted kinds |
| ------ | -------------- |
| VV | `VV_ALL`, `VST_VLD`, `VLD_VST`, `VST_VST` |
| VS | `VS_ALL`, `VST_LD`, `VLD_ST`, `VST_ST` |
| SV | `SV_ALL`, `ST_VLD`, `LD_VST`, `ST_VST` |
| SS | `SS_ALL`, `ST_LD`, `LD_ST`, `ST_ST` |

```python
# tile is initialized local Vec storage captured from outside the scope.
with pl.reg_scope(auto_sync=False):
    value = pl.reg.load(tile, lanes=64)
    pl.reg.mem_bar("VLD_VST")
    tile = pl.reg.store(tile, value=value)
    pl.reg.mem_bar("VST_VLD")
    value = pl.reg.load(tile, lanes=64)
```

Manual scopes require the author to provide all necessary RAW/WAR/WAW and
loop-carried barriers. Explicit barriers are also allowed in automatic scopes.
`ALL` covers only its family: `VV_ALL` does not cover scalar memory operations.
These barriers order UB accesses within one vecscope; they do not replace
cross-scope, DMA, GM or cross-core synchronization. See the
[VF compilation contract](../codegen/03-vpto-vf-integration.md).

Inline helpers may contain `reg_scope` and accept explicitly typed Vec Tiles.
They inherit their caller's execution context when expanded; final placement
must still be AIV. A register value cannot cross the helper boundary: return
Tiles written by `reg.store` instead.

`pl.Reg[lanes, dtype]` describes a vector register (`VecReg`).
`pl.Reg[lanes, pl.BOOL, pl.RegKind.MaskReg]` describes a predicate mask (`MaskReg`).
The optional third annotation field is the register kind; its default is
`pl.RegKind.VecReg`. Register values are normally inferred from operations.
`lanes` is a static positive integer, not a tensor shape or a byte count.

External Tiles and read-only Scalars are implicit inputs. Registers and local
Scalars cannot escape their defining region through later uses, function returns,
loop results, tuples or assignments to outer variables. Nested tuple types are
checked at function boundaries too. Tile operands must
originate outside the region; `store` and `scatter` return aliases usable after the region.
Assign register operation results to variables, including `store` and
`scatter`. Assign the state returned by `squeeze_store_step` and carry it
through `pl.yield_` inside a loop. See [statements](01-statements.md) for loop
APIs and hardware-loop policy.
`pl.hardware_loop()` (`HardwareLoopPolicy.Require`) is restricted to this lexical
scope, including when the loop has zero trips.
The A5 codegen boundary and backend execution limitations are
described in [VF execution](../codegen/03-vpto-vf-integration.md#required-hardware-loops).

## Common parameters and dtype notation

| Parameter | Meaning |
| --------- | ------- |
| `value`, `lhs`, `rhs` | Input VecRegs. Binary vector operands have identical dtype, signedness and lane count. |
| `mask` | Governing BOOL MaskReg with the same lane count as the vector. For `broadcast`, it matches the destination. |
| `seed` | Required governing MaskReg for comparison; inactive seed lanes produce false result lanes. |
| `scalar` | Scalar SSA value or numeric literal. Existing SSA dtype must match the required scalar dtype; there is no implicit cast. |
| `dtype` | A dtype constant such as `pl.FP32`; specifies generator output or conversion destination dtype. |
| `lanes` | Static positive logical element count, supplied by keyword for generators and loads. |
| `pmode` | The default `"zero"` clears inactive lanes. Only `bitwise_xor` also accepts `"merge"`, which requires an explicit mask and preserves `lhs` on inactive lanes. |

`*` in a signature starts keyword-only parameters. Omitted optional masks mean
all lanes participate. Except for conversion, reinterpretation, histograms,
reduction, `expdif` and byte `gather`, results preserve the input vector dtype
and lanes. There is no implicit vector promotion or lane broadcasting. DSL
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

## Memory operations

| API signature | Parameters and behavior | Result | Dtypes |
| ------------- | ----------------------- | ------ | ------ |
| `load(tile, offset=0, *, lanes, block_stride=None, repeat_block=False)` | Read contiguous elements, strided 32-byte blocks or one repeated block from a Vec UB Tile. `offset` is the starting element index (INDEX Scalar or integer literal). | VecReg with `lanes` and Tile dtype | `T` + FP8E4M3FN, FP8E5M2, FP8E8M0, HF8, FP4E2M1X2, FP4E1M2X2 |
| `store(tile, offset=0, value=None, mask=None, *, block_stride=None)` | `tile`: destination Vec Tile. `offset`: starting element index. `value`: required VecReg despite the Python default. `mask`: optional write mask. Only active lanes are written; other destination elements are preserved. | Tile alias of `tile` | `T` + FP8E4M3FN, FP8E5M2, FP8E8M0, HF8, FP4E2M1X2, FP4E1M2X2. Match the value and Tile dtypes. |

`repeat_block=True` requires FP32 or UINT32, `lanes=64` and a static element
offset. Omit `block_stride` in this mode. The address including view and
allocation offsets must be 32-byte aligned. The load reads one complete,
initialized block and produces `out[i] = tile[offset + i % 8]`.
The memory effect covers `[offset, offset + 8)`. On A5 one `pto.vlds` with
`BRC_BLK` repeats those eight elements in order eight times. Consecutive
blocks advance the element offset by eight.

A5 lowers the entire `reg_scope()` containing a repeated block to physical
register instructions. Use full 256-byte vectors in that scope. Place operations
that require VMI, including `block_stride` loads and stores, in a separate scope.

`block_stride` is an optional positive static integer in `[1, 32767]`, measured
in **32-byte blocks**. The `offset` is in elements. Access is contiguous by
default. For element size `E` and block width `B = 32 / E`, lane
`i` addresses element `offset + (i // B) * block_stride * B + i % B`.
A block-strided load requires `lanes` to be a multiple of `B` and each
accessed block to be initialized. PTOAS lowers it to `vsldb`.
For FP8E4M3FN, an explicit stride requires 256 lanes and a statically known
32-byte aligned address including `MemRef.byte_offset_` and `TileView.start_offset`.
For 288-byte records ending in 32 scale bytes, `block_stride=9` reads eight
scale blocks per register. Offsets 256 and 2560 give bounding intervals
`[256, 2304)` and `[2560, 4608)`. Only the scale bytes need initialization.
The compiler proves sparse initialization up to 256 blocks or initialized
intervals per access. A fully initialized bounding interval also proves the
load safe.
Inactive lanes and gaps retain their prior contents. Static bounds include the
last strided block; initialization checks credit only active written blocks.
Dynamic offsets remain caller-managed. The memory-effect query returns the
conservative bounding interval, including gaps, for dependency/lifetime analysis.
For both operations, PyPTO emits the stride as an `i16` operand.
A block-strided `reg.store` also emits a predicate with the vector's lane count,
using `PAT_ALL` when the mask is omitted. PTOAS lowers BF16 block-stride stores to `vsstb`.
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
mask cannot protect an uninitialized load. Dense 1D and 2D Vec Tiles can use an implicit view.
Higher ranks require an explicit contiguous row-major view. View origins
count toward the allocation bounds. The NZ rules below apply to direct
loads and stores only.

### Native encoded loads and physical NZ access

For packed FP4, both `offset` and `lanes` count **byte carriers**, not individual
nibbles. PTOAS selects the physical load distribution from the logical dtype,
layout and uses. An aligned packed FP4 load followed by BF16 conversion can
lower to a physical `UNPK4` load and `P0` conversion.
FP8 loads use ordinary element counts; FP8-to-FP32 also selects the native widening
conversion. For raw UINT8 FP4 payload, first create a same-shape packed FP4 Tile
alias with `tile.reinterpret_view`.

FP8E8M0 loads and stores preserve the scale bits through unsigned byte lanes.
The Tile and register retain the FP8E8M0 dtype. Each lane carries one scale.

Direct loads and stores accept full 2D Vec NZ views with 512-byte fractals,
zero origin and implicit panel pitch. Rows must be a multiple of 16 and
columns a multiple of `B = 32 / element_bytes`. Use a 32-byte aligned physical
element offset. A row starts at `row * B` and uses `block_stride=rows`, or
`rows + 1` for RowPlusOne. The latter reserves one extra block per panel
and supports BF16, FP32 and FP8E4M3FN. For a [16, 256] FP8E4M3FN Tile,
`reg.store(nz, row * 32, value, block_stride=17)` writes 256 lanes across
eight panels in a 4352-byte allocation.

Static accesses may also use contiguous or other strides when all touched
blocks avoid padding. A dynamic RowPlusOne offset requires the panel pitch
and the caller must ensure alignment, bounds and a non-padding row.
For BF16, A5 AIV `tile.assemble` can copy valid data to a standard Mat NZ
Tile while skipping the source padding.

The following sizes are for BF16 RowPlusOne.

| Logical shape | UB bytes | Block stride |
| ------------- | -------: | -----------: |
| [16, 512] | 17,408 | 17 |
| [32, 128] | 8,448 | 33 |

Dynamic offsets and valid extents pass through when static checks cannot prove a
violation. The caller owns their runtime bounds and initialization. A store does
not enlarge `valid_shape`, allocate storage or create a snapshot: its result
aliases the destination and has exactly the destination Tile type.

## Stable compaction and dense stores

`squeeze(value, mask)` packs selected lanes into the beginning of one register,
preserving their order. It accepts one full 256-byte UINT16 or UINT32 register
(128 or 64 lanes) and a matching mask. Only the selected prefix is defined; use
a prefix mask of the selected count when storing it. Integer bits are preserved,
including UINT32 values above `2**24`.

```python
with pl.reg_scope():
    value = pl.reg.load(src, lanes=64)  # UINT32 Tile
    keep = pl.reg.active_mask(9, lanes=64)
    packed = pl.reg.squeeze(value, keep)
    out = pl.reg.store(dst, value=packed, mask=keep)
```

Use the explicit `squeeze_store_init/step/flush` operations when successive
chunks must append into one dense UB sequence. Carry the opaque state through
the loop with `pl.range(..., init_values=...)` and yield each updated state:

```python
status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
with pl.reg_scope():
    init_ureg = pl.reg.squeeze_store_init(dst, offset=7)
    for i, (curr_ureg,) in pl.range(0, 4, init_values=(init_ureg,)):
        value = pl.reg.load(src, offset=i * 64, lanes=64)
        keep = pl.reg.active_mask(9, lanes=64)
        next_ureg = pl.reg.squeeze_store_step(curr_ureg, dst, value, keep)
        final_ureg = pl.yield_(next_ureg)
    written = pl.reg.squeeze_store_flush(final_ureg, dst)
    # dst[7:43] contains four selected prefixes, without gaps.
    status = pl.reg.squeeze_store_status(written, status)
nbytes = pl.tile.read(status, [0])
```

To read the hardware append count, pass the result of the latest flush and a
contiguous UINT32 Vec Tile to `pl.reg.squeeze_store_status`. The count is in
**bytes appended** and excludes the initial offset. An empty stream writes zero.
The operation writes just the first word at the status view origin. Call
`squeeze_store_status` in the same straight-line block as the flush, before
initializing the next stream.

You can read the first word of the returned status Tile inside the same VF
or after the scope as shown above. Inside the VF, `pl.tile.read(status, [0])`
lowers to `pto.load` from the same `!pto.ptr<ui32, ub>` address that
`pto.sprsts "AR"` writes. This applies the status view origin exactly once.
With `auto_sync=True`, PTOAS inserts `VST_LD` between the status store and
the scalar load. With `auto_sync=False`, insert the barrier explicitly.

```python
with pl.reg_scope(auto_sync=False):
    state = pl.reg.squeeze_store_init(dst)
    # Append the selected lanes here.
    written = pl.reg.squeeze_store_flush(state, dst)
    pl.reg.mem_bar("VST_VLD")
    status = pl.reg.squeeze_store_status(written, status)
    pl.reg.mem_bar("VST_LD")
    nbytes = pl.tile.read(status, [0])
```

The destination is a Tile, not a pointer. Only `init` accepts `offset`: it is
evaluated once and counts elements from the Tile's contiguous view origin,
including any existing View `start_offset`. For example, a view origin of 32
and `offset=7` start at element 39 of the backing allocation. `step` and `flush`
have no offset argument; they continue the existing chain. Each `step` must use the same
destination as `init`, and its mask must match the VecReg lane count. Use a
full or prefix mask when appending all lanes or a known prefix. A squeezed
register has an undefined tail, so use a mask that selects only its defined
prefix.

`init` initializes the UReg append state and returns an opaque
`RegKind.UReg` value; it does not initialize the destination Tile. Each
`step` must consume the current loop-carried UReg value and returns its
successor; the loop carries that value through `init_values` and `pl.yield_`.
Outside the loop, consume the result bound by `pl.yield_` (`final_ureg` above).
Call `flush` exactly once after the loop. The
backend lowers the chain to one alignment initialization, loop-carried
`!pto.align` passed through `vstur "POST_UPDATE"`, and one final `vstar`.
`flush` returns an alias of the destination Tile; it does not zero unwritten
capacity. The caller guarantees total output capacity and reads only the
written prefix.

An input can contain zero chunks, for example when a batch has no candidates.
Zero iterations forward the initial state unchanged. A chain that has been
initialized still requires exactly one flush, even when no step ran; it appends
zero elements and preserves the destination. The same rule covers an empty
straight-line sequence:

```python
with pl.reg_scope():
    ureg = pl.reg.squeeze_store_init(dst, offset=7)
    written = pl.reg.squeeze_store_flush(ureg, dst)
```

This keeps one init/step/flush contract for zero and nonzero runtime counts,
without a separate user-side conditional. Proven empty loops can be removed
while forwarding their initial state.

PTOAS 0.77 treats the stored form of VSQZ as pure, although it pushes a
SQZN count consumed by VSTUR. Until that effect is modeled in PTOAS, the verifier
rejects loop-invariant value/mask pairs: load or derive at least one input inside
the current loop. The input may come from a loop carry updated by such a value
through `pl.yield_`. Reusing equivalent value/mask producers for multiple steps in
one RegScope is also rejected to prevent commoning away a required SQZN producer.
This includes repeated writes of one value with equivalent full or prefix masks,
even when those masks were constructed separately.
These are conservative backend restrictions, not a change to append semantics.

With PTOAS 0.77 on A5, avoid using two loads from the same unchanged address
with the same mask in one RegScope. PTOAS can merge their stored VSQZ producers,
leaving a VSTUR without its SQZN count. Also avoid reopening a stream in the
same RegScope. PTOAS can schedule the second AR reset before the first VSTAR
flush. See [PTOAS #1779](https://github.com/hw-native-sys/PTOAS/issues/1779) for
the affected cases and follow-up validation.

The destination must be a static one-dimensional Vec Tile or a two-dimensional
Vec Tile that can be flattened in row-major order without copying. UINT16/UINT32
dtype must match the input. Both implicit dense layout and explicit dense strides
are accepted: `[2, 64]` with stride `[64, 1]` is valid; stride `[96, 1]` has row
gaps and is rejected. Singleton axes contribute no gap, including single-row or
single-column views. Boxed, padded, compact and nondegenerate column-major views
are unsupported. Changing shape alone does not make a strided view contiguous.
Offsets include the Tile View origin and are checked against static capacity at
entry. As with dynamic register stores, the caller
must ensure `offset + sum(selected_lanes) <= dst_capacity` at runtime.
There is no truncation or allocation growth. Bytes before and after the written
sequence retain their contents; initialize any tail that will later be read.

The state is linear and local to its RegScope: consume only the current state,
replace it with the step result, and flush once before leaving the region. It
cannot escape through a function return or container. Do not read, write or rebind
the destination or its aliases while the chain is active. Every for loop
enclosing a stream opening must be sequential. Carry state with `init_values` and
`pl.yield_`, with at most four nested loop levels. Use lane masks for filtering
while a chain is active. The active chain requires straight-line or sequential
for-loop control flow.

The current AR-based lowering supports one **active** append chain at a time.
The IR supports sequential chains after flushing, subject to the PTOAS 0.77
scheduling limitation above. Ascend C documents separate limits of four load
and four store unalign registers. Squeeze-store also uses shared AR state.
Supporting multiple live squeeze chains requires independent
cursor/count management and backend validation; increasing a resource limit alone
does not provide that support. See the [register limits](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/reg_vector_compute/register_data_types/UnalignRegForLoad-UnalignRegForStore.md)
and [squeeze-store AR semantics](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0324.html).

Squeeze-store uses physical micro instructions for its alignment state. A
register scope containing a stream uses physical register codegen throughout.
Supported operations include contiguous loads/stores, scalar broadcast, index
generation, reinterpretation, comparisons, selection, squeeze, and mask
generation, logic and prefix counts. The same scope also supports `add`,
`adds`, `bitwise_xor`, `duplicate_highest` and `gather`, including while a
stream is active. Each vector occupies 256 bytes and its mask has 64, 128
or 256 lanes. The stream itself still appends only UINT16 or UINT32 values.
For indexed reads, the scalar base and view origin shift the UB pointer once.
Flush the stream before gathering from its destination or an alias.

In this path, `duplicate_highest` emits `pto.vdup` with `position = "HIGHEST"`.
Scopes without streams use VMI, where `vbrc` repeats the last lane index and
`vselr` reads that lane. An optional mask selects which results to keep.

## Vector and mask generators

| API signature | Parameters and behavior | Result | Dtypes |
| ------------- | ----------------------- | ------ | ------ |
| `broadcast(scalar, mask=None, *, lanes, dtype)` | Repeat a scalar or one-lane VecReg of the requested dtype into active lanes. Inactive lanes become zero. A squeeze-store scope requires a scalar input. | VecReg | `T` |
| `duplicate_highest(value, mask=None)` | Broadcast the last lane of a full 256-byte VecReg. The mask controls the destination only. Inactive lanes become zero. | Same VecReg type | `T` |
| `index_gen(base, *, lanes, dtype, order="ascending")` | `base`: scalar start value; result lane `i` is `base + i` for `"ascending"` or `base - i` for `"descending"`. Base dtype must equal `dtype`. | VecReg | `F + I`; BF16 is rejected during type deduction, before codegen |
| `full_mask(*, lanes)` | Activate every logical lane. | BOOL MaskReg | BOOL |
| `active_mask(active_lanes, *, lanes)` | Activate the prefix `[0, active_lanes)` using a static or runtime INDEX count. Constants are checked against `[0, lanes]`; callers must keep runtime counts in that range. Zero creates an all-false mask; the input count is unchanged. | BOOL MaskReg | BOOL |

An A5 VF can capture runtime scalars of integer, FP32 and INDEX types.
For FP16 or BF16 `broadcast`, use a numeric literal with the requested
`dtype` or a matching one-lane VecReg in VMI.

## Vector arithmetic

Each API below has signature `(lhs, rhs, mask=None, *, pmode="zero")` and returns
a VecReg. `lhs` and `rhs` are same-type vectors; an optional `mask` governs both
inputs and zeroes inactive result lanes.

| API | Active-lane calculation | Dtypes |
| --- | ----------------------- | ------ |
| `add` | `lhs + rhs` | `T` |
| `sub` | `lhs - rhs` | `T` |
| `mul` | `lhs * rhs` | FP16, BF16, FP32, INT16, UINT16, INT32, UINT32 |
| `div` | `lhs / rhs` | `F + I16_32` |
| `minimum` | Elementwise minimum | `T` |
| `maximum` | Elementwise maximum | `T` |

## Unary arithmetic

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

## Integer bitwise operations and vector shifts

The binary signature is `(lhs, rhs, mask=None, *, pmode="zero")`.
`bitwise_not` has signature `(value, mask=None, *, pmode="zero")`.
All return VecRegs and use optional same-lane masks. The binary operations accept `I`.
`bitwise_not` also accepts FP16 and FP32 and complements their storage bits.
For vector shifts, `rhs` supplies a separate integer shift amount for each lane
and must match `lhs` in dtype and lanes.

| API | Active-lane calculation | Dtypes |
| --- | ----------------------- | ------ |
| `bitwise_and` | Integer bitwise AND | `I` |
| `bitwise_or` | Integer bitwise OR | `I` |
| `bitwise_xor` | Integer bitwise XOR | `I` |
| `bitwise_not` | Bitwise complement of integer or FP16/FP32 storage bits | `I + FP16/FP32` |
| `shift_left` | Left shift | `I` |
| `shift_right` | Arithmetic right shift for signed input, logical right shift for unsigned input | `I` |

These are vector operations. For boolean predicate masks, use `mask_and`,
`mask_or`, `mask_xor` and `mask_not` below.

## Vector-scalar arithmetic and shifts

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

## Comparison, selection and mask logic

| API signature | Parameters and behavior | Result | Dtypes |
| ------------- | ----------------------- | ------ | ------ |
| `compare(lhs, rhs, seed, *, predicate)` | Compare same-type vectors under required `seed`. `predicate` chooses the comparison. | BOOL MaskReg with input lanes | `C` |
| `compares(value, scalar, seed, *, predicate)` | Compare each lane to `scalar`, whose dtype matches `value`, under required `seed`. | BOOL MaskReg with input lanes | `C` |
| `select(mask, true_value, false_value)` | Lane `i` is `true_value[i]` when `mask[i]` is true, else `false_value[i]`. At least one branch is a VecReg. A scalar branch broadcasts to its dtype and lane count. | VecReg | `F + I` and BF16 |
| `gather_lanes(value, indices)` | Lane `i` is `value[indices[i]]`. `indices` is an integer vector with the same storage width and lanes as `value`; runtime indices must be within source lanes. | VecReg | `F + I`, with lane restrictions below |
| `copy(dst, src, mask)` | Select `src` on active lanes and `dst` on inactive lanes. Vectors have the same dtype and lane count, and the mask matches that count. | VecReg | `T` |
| `copy_mask(src_mask, control_mask)` | Copy source predicate bits selected by a same-lane control mask and clear other bits. | BOOL MaskReg | BOOL |
| `mask_and(lhs, rhs)` | Boolean AND of same-lane masks | BOOL MaskReg | BOOL |
| `mask_or(lhs, rhs, control_mask=None)` | Boolean OR of same-lane masks. Lanes outside the optional same-lane control mask become false. | BOOL MaskReg | BOOL |
| `mask_xor(lhs, rhs)` | Boolean XOR of same-lane masks | BOOL MaskReg | BOOL |
| `mask_not(value, control_mask=None)` | Invert the mask. Lanes outside the optional same-lane control mask become false. | BOOL MaskReg | BOOL |
| `mask_prefix_sum(mask)` | Exclusive count of true lanes before each lane of a 64-lane MaskReg | INT32 VecReg, 64 lanes | BOOL |

PTOAS 0.80 supports only zeroing for VMI XOR. For `pmode="merge"`, codegen
emits `vxor` followed by `vsel` to recover inactive lanes from `lhs`.
Masked `broadcast` uses `vbrc` followed by a zeroing `vor` with two identical
operands. Floating-point values pass through same-width integer registers to
preserve signed zero and NaN payloads. Controlled `mask_not` and `mask_or` apply
`vand` with the control mask to the result. These sequences can lower to
multiple instructions. In squeeze-store scopes, physical `vdup`, `pnot` and
`por` take the governing mask directly, and merging XOR still uses `vsel`.

`mask_prefix_sum` computes a count for every lane, including false lanes. For a
mask starting with `[true, false, true, true]`, the result starts with
`[0, 1, 1, 2]`. The last mask bit does not contribute to any output lane.
The operation also supports RegScopes that contain a squeeze-store stream.

Inside `pl.reg_scope()`, infix comparisons produce a MaskReg across all lanes.
Combine masks with `&`, `|`, `^`, and `~`. Arithmetic (`+`, `-`, `*`, `/`, unary `-`)
uses the corresponding register operation's dtype restrictions. A scalar on either
side of a binary arithmetic operation broadcasts to the vector's lane count.
Two vectors must have identical dtype and lanes. Literals adopt the vector dtype.
Integer vectors require integer literals. A runtime Scalar must already match the dtype.

```python
with pl.reg_scope():
    v = pl.reg.load(src, lanes=128)
    shifted = pl.select(v > threshold, v - threshold, 0.0)
    positive = pl.select(v < 0.0, 0.0, v)
    clamped = pl.select(v < lower, lower, pl.select(v > upper, upper, v))
```

For FP16, BF16 and FP32, `==`, `<`, `<=`, `>`, and `>=` use `oeq`, `olt`, `ole`,
`ogt`, and `oge` respectively. Unordered lanes are false. Floating-point `!=`
inverts `oeq`, so a NaN in either operand yields true. PTOAS 0.80 lowers explicit
`ne` and `one` to the same HIVM compare intrinsic for both vector and scalar comparisons.
Integer infix operators use `eq`, `ne`, `lt`, `le`, `gt`, and `ge`.

`predicate` is required. Integer and floating-point inputs accept `"eq"`, `"ne"`,
`"lt"`, `"le"`, `"gt"` and `"ge"`. Integer comparisons follow the vector dtype
signedness. Floating-point inputs also accept `"oeq"`, `"one"`, `"olt"`,
`"ole"`, `"ogt"` and `"oge"`. A comparison's
seed has the same lane count as its input and result.

`mask_not` and `mask_or` accept an optional `control_mask` and return false
outside it. Mask logic operations do not accept `pmode`. For each lane,
`select` uses its mask to choose between its two value operands.

`gather_lanes` maps to PTOAS `vselr`, a register permutation, and does not access
memory. Its supported source/index lane counts depend on element storage width:

| Element width | Supported lanes | Index dtypes |
| ------------- | --------------- | ------------ |
| 8 bits | 64, 128, 256 | INT8, UINT8 |
| 16 bits | 64, 128 | INT16, UINT16 |
| 32 bits | 64 | INT32, UINT32 |

## Reductions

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

```python
with pl.reg_scope():
    x = pl.reg.load(src, lanes=64)
    mask = pl.reg.full_mask(lanes=64)
    # One amax per 32-element MX group, then back across its own 32 lanes.
    amax = pl.reg.reduce_max(pl.reg.abs(x, mask), mask, group_size=32)
    scale = pl.reg.group_broadcast(amax, lanes=64)
    scaled = pl.reg.div(x, scale, mask)
    out = pl.reg.store(dst, value=scaled)
```

```python
with pl.reg_scope():
    x = pl.reg.load(src, lanes=64)
    mask = pl.reg.active_mask(32, lanes=64)
    y = pl.reg.adds(x, 1.0, mask)
    positive = pl.reg.compares(y, 0.0, mask, predicate="gt")
    selected = pl.reg.select(positive, y, x)
    total = pl.reg.reduce_sum(selected, mask, reassoc=True)
    out = pl.reg.store(dst, value=total)
```

## Dtype conversion

`convert(value, *, dtype, mask=None, rounding=None, saturate=None)` returns a VecReg with the
destination `dtype` and preserves the lane count for ordinary conversions. Packed FP4 decoding doubles the lane count and encoding halves it. `value` is the source VecReg. `rounding`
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
| HF8 | FP32 / FP16 / BF16 | Must be omitted | Must be omitted |
| FP32 / FP16 | HF8 | Must be omitted | Required (True or False) |
| BF16 | FP4E2M1X2 / FP4E1M2X2 | R/A/F/Z/C (DSL default R) | Must be omitted |
| INT32 | UINT16 / UINT8 | Must be omitted | Required (True or False) |
| INT16 | UINT8 | Must be omitted | Required (True or False) |
| UINT32 | INT16 | Must be omitted | Required (True or False) |
| UINT32 / UINT16 | INT8 | Must be omitted | Required: False |

R rounds to nearest with ties to even; A rounds away from zero; F rounds
toward negative infinity; C toward positive infinity; Z toward zero and H rounds half up where listed.
`saturate=True` selects saturation (clamping to the target range);
`saturate=False` selects non-saturating conversion.
Every supported conversion accepts a `mask` with one predicate per source
lane. Inactive source lanes produce zero. A packed FP4 source predicate governs
both BF16 outputs from that byte. For BF16-to-FP4 encoding, each predicate
governs one BF16 value before adjacent lanes are packed.
PyPTO normally passes the source predicate directly to `pto.vmi.vcvt`.
For integer widening and non-saturating integer narrowing, PTOAS v0.79
uses operations without a predicate operand. PyPTO clears inactive source
lanes with a predicated bitwise operation before converting. Packed FP4
encoding also clears inactive BF16 lanes before pairing. Omitting `mask`
converts all logical lanes.
`convert` requires different source and destination dtypes.
FP8 and HF8 conversions preserve logical lanes as compact byte values.
Use `interpret_cast(result, dtype=pl.UINT8)` to store their raw bytes through
an integer Tile. All three FP8 formats, HF8 and packed FP4 support direct stores to matching Tiles.
FP8 and HF8 arithmetic remain unsupported.
Packed FP4 conversion uses native VMI `bf16x2` for each pair of adjacent BF16
lanes. Use `interpret_cast(result, dtype=pl.UINT8)` to store the packed bytes.

Raw IR/Builder calls must supply normalized rounding explicitly
where required; the defaults above are supplied by the DSL wrapper.

## Extended VMI operations

These APIs live under `pl.reg` and emit the corresponding `pto.vmi.v*` operation.
The masks of `mula`, `intlv`, and `dintlv` are optional; the other operations
require a governing mask. Arithmetic
`pmode` is `"zero"`; carry operations and `scatter` expose no `pmode` argument.
Vector operands must agree in dtype, signedness and lane count unless explicitly
specified below. Existing scalar SSA values are never implicitly cast; Python
scalar literals for `axpy`/`lrelu` are normalized to the vector dtype.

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
| `gather(tile, offsets, mask, base_offset=0)` | `vgather` | Masked indexed UB read; inactive result lanes are zero |
| `scatter(tile, offsets, value, mask, base_offset=0)` | `vscatter` | Masked indexed UB write; returns the destination Tile alias |
| `intlv(lhs, rhs, mask=None)` | `vintlv` | `(low, high)` interleaved vectors; even lane count |
| `dintlv(lhs, rhs, mask=None)` | `vdintlv` | `(even, odd)` deinterleaved vectors; even lane count |

Unknown indexed or dynamic reads do not disable initialization checks for known
static reads on the same allocation. Their own safety remains the caller's responsibility.

Paired results use one tuple-producing IR Call and two SSA results. The tuple,
its projections and all carry masks remain local to the defining RegScope.
Bind a paired call before indexing it: use `pair = pl.reg.mull(a, b, mask)`
followed by `low = pair[0]`. Direct `pl.reg.mull(a, b, mask)[0]` is rejected.
Unpack paired results before carrying them through `if` joins or loops: pass
individual registers (for example, `low, high = pl.reg.mull(a, b, mask)`),
not the tuple itself. The verifier rejects tuple-valued joins and loop carries.
`mull` preserves input signedness in both halves. Subtraction carry masks use
**true for no borrow**; they are distinct from the execution mask.
PyPTO emits masked interleave directly. Both outputs of `intlv`/`dintlv`
have zero in inactive lanes and preserve the bit patterns of active BF16
values. Omitting the mask enables all lanes and preserves fusion opportunities.

`tests/st/runtime/vpto/test_reg_interleave_onboard.py` checks both results for explicit and
omitted masks, including raw bits and guard regions. The `@st.cases` matrix
(`test_reg_interleave_onboard`) covers lengths at least as wide as one physical
register. Short-vector code generation has compile coverage with PTOAS v0.77;
A5 numerical validation for those lengths is pending. Prepare artifacts outside
device allocation, then execute the saved artifacts on A5:

```bash
python -m pytest tests/st/runtime/vpto/test_reg_interleave_onboard.py \
  --platform=a5 --collect-only -q --prepared-cases=build/interleave --precompile-workers=16
task-submit --device auto --run \
  'python -m pytest tests/st/runtime/vpto/test_reg_interleave_onboard.py --platform=a5 --prepared-cases=build/interleave --device="$TASK_DEVICE" -v'
```

```python
# Inside a reg_scope, with matching UINT32 registers lo_a/lo_b/hi_a/hi_b:
lo, carry = pl.reg.addc(lo_a, lo_b, mask)
hi, carry_out = pl.reg.addcs(hi_a, hi_b, carry, mask)
product_lo, product_hi = pl.reg.mull(lo_a, lo_b, mask)
interleaved_lo, interleaved_hi = pl.reg.intlv(lo_a, lo_b, mask)
a, b = pl.reg.dintlv(interleaved_lo, interleaved_hi, mask)
```

For indexed memory, `offsets` is a UINT16/UINT32 VecReg with the same lane count
as the value/result and mask. Indices count **elements**, relative to the Tile
view origin. Use UINT16 offsets for 8/16-bit Tile elements and UINT32 offsets
for 32-bit Tile elements, matching the PTOAS physical indexed paths. INT8/UINT8
gather sources are zero-extended to INT16/UINT16 respectively. Other gather results retain the
Tile dtype. Scatter values must match the Tile dtype. The existing contiguous
Vec Tile geometry restrictions still apply.

The caller must ensure active indexed addresses are in bounds and gather reads
initialized elements. Active scatter indices must be pairwise distinct.
Inactive lanes perform no memory access, and scatter preserves every unwritten
element without enlarging `valid_shape`. Indexed effects retain the allocation
root and predicate but have unknown interval endpoints. Like dynamic offsets,
they do not establish static initialization proofs. VF helpers capture the
whole accessed Tile conservatively (`read` for gather, `readwrite` for scatter).
Mixed-dtype captures use typed pointers derived from the same UB base.

Indexed codegen relies on PTOAS to synchronize unknown indexed
footprints within a vecscope, including RAW, WAR and WAW dependencies. This
version includes the fix for [PTOAS #1730](https://github.com/hw-native-sys/PTOAS/issues/1730),
so PyPTO emits no per-access `VV_ALL` fences. PTOAS owns VF dependency analysis;
PyPTO does not recheck barrier coverage in emitted LLVM. Caller/helper boundary
and GM synchronization retain their existing mechanisms.

```python
with pl.reg_scope():
    offsets = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
    mask = pl.reg.active_mask(32, lanes=64)
    values = pl.reg.gather(src, offsets, mask)
    out = pl.reg.scatter(dst, offsets, values, mask)
```

## IR Builder and inspection

| API | Meaning |
| --- | ------- |
| `with ib.reg_scope(span=None, *, auto_sync=True):` | Open a register region in Python IRBuilder. |
| `ib.emit_reg(name, op_name, args, kwargs=None, span=None)` | Create a named register operation. `op_name` is the registered name such as `"reg.add"`; `args` contains IR operands, `kwargs` operation attributes. |
| `ib.emit_reg_mem_bar(kind, span=None)` | Emit a statement-only explicit UB barrier. |
| `ib.emit_reg_store(name, tile, value, offset=0, mask=None, span=None, *, block_stride=None)` | Emit a named store and return the destination Tile alias. |
| `ir.get_reg_op_spec(name)` | Inspect the operation's region requirement and VMI emitter. |
| `ir.get_reg_memory_effect(call)` | Inspect a load/store's target Tile, known root allocation, read/write access, half-open element interval and optional mask. Unknown roots or interval endpoints remain unknown. |

C++ IRBuilder provides `BeginRegScope`, `EmitReg`, `EmitRegStore` and `EndRegScope`.
Builders use the same type and argument validation as the DSL. Completing a
function validates ownership; `RegScopeValid` validates manually constructed IR,
and `MixedKernelExpanded` checks final AIV placement. Memory-effect inspection
preserves masks without claiming full-buffer initialization or disjointness.

Python printing emits `pl.reg_scope(auto_sync=False)` for a manual scope.
Other nonempty attributes and nonempty `name_hint` raise an error to avoid losing
metadata; binary serialization preserves those fields. Empty scopes print as
`pass`. The API list above describes the supported frontend surface; PTOAS
instructions without a corresponding listed API are not exposed through `pl.reg`.

## Bit reinterpretation, histograms and grouped masks

| API | PTOAS operation | Contract |
| --- | --------------- | -------- |
| `interpret_cast(value, *, dtype)` | `vinterpret_cast` | Preserve every bit. The destination uses `T`. The source can use `T`, FP8E4M3FN, FP8E5M2, or HF8. Packed FP4 (FP4E2M1X2 or FP4E1M2X2) can be reinterpreted as UINT8 only. Result lanes equal `input_lanes * input_bits / output_bits`, which must be integral. |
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

On A5, dynamic grouped masks require a power-of-two `group_size` and support
8-, 16-, and 32-bit consumers, including UINT8 histogram inputs. For other
positive group sizes, pass a constant active count.

VF helpers derive typed pointers from one shared UB base and express offsets
in each Tile's own elements.

The optional `base_offset` is a scalar INDEX offset in source/destination elements,
added to the Tile view origin before applying the unsigned vector indices.
It shifts the UB pointer without broadcasting the offset or widening the indices.
Dynamic active addresses and initialization remain the caller's responsibility;
masked-off lanes are not accessed. Existing calls default to a zero base offset.

`intlv` and `dintlv` accept an omitted mask for all-active rearrangement.
Explicit masks retain zero-inactive-result semantics; omitted masks do not need
result-clearing selects. Two adjacent BF16 loads followed by unmasked `dintlv`
can therefore lower to A5 `DINTLV_B16`, with `convert` selecting the required
EVEN/ODD parts automatically. Physical conversion parts remain a backend choice.
