# RegScope User Manual

## 1. Background and use cases

`pl.reg_scope()` gives A5 AIV kernel authors finer control over vector instructions.
Tile operations work on blocks of data. Inside a RegScope, you specify the
register load and store widths, lane masks, and sequence of vector operations.
For performance-sensitive work such as grouped reductions, tail handling, or
multi-step element-wise computations, keeping intermediate values in registers
can reduce accesses to `Vec`.

[Programming model](../03-programming-model.md) · [Memory and data movement](03-memory.md)

## 2. Quickstart

The following A5 AIV kernel doubles 64 initialized FP32 elements in place.
It loads the Tensor from global memory (GM) into a Vec Tile, doubles the
values in registers, and writes them back to the Tensor.

```python
import pypto.language as pl


@pl.jit.incore
def double_vec(
    data: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
) -> pl.Tensor[[1, 64], pl.FP32]:
    tile = pl.load(data, [0, 0], [1, 64], target_memory=pl.MemorySpace.Vec)
    tile = pl.reshape(tile, [64])
    with pl.reg_scope():
        x = pl.reg.load(tile, lanes=64)
        y = pl.reg.add(x, x)
        tile = pl.reg.store(tile, value=y)
    return pl.store(pl.reshape(tile, [1, 64]), [0, 0], data)
```

`pl.reshape` gives `pl.reg.load` a one-dimensional view of the Vec Tile.
`pl.reg.store` returns an alias to the updated Tile. Reshape that alias back to
the original Tile shape before writing it to GM.

## 3. Programming model

1. **Tile to register.** Prepare the source and destination Vec Tiles outside
   the scope. Inside, `pl.reg.load(tile, offset=0, lanes=...)` reads from the
   source Tile. For contiguous FP32 accesses, `offset` counts elements and
   the full load range must be initialized.
2. **Compute in registers.** Chain `pl.reg` operations on the loaded values.
   Use masks to control active lanes and keep intermediate results in registers.
3. **Register to Tile.** Call `pl.reg.store` to write the result to a Vec Tile.
   A masked store preserves unwritten elements. The result aliases the
   destination and retains its `valid_shape`, which describes the valid extent of each Tile dimension.
   Use that Tile outside the scope
   in later Tile computations or write it to GM with `pl.store`.

### Common patterns

| Task | Pattern |
| ---- | ------- |
| Handle a tail | Use `active_mask` for a prefix or `index_gen` and `compare` for a per-chunk mask. |
| Convert types | Use `convert` with the rounding and saturation settings for the dtype pair. Use `interpret_cast` to preserve the bits and adjust the lane count to the element width. |
| Compute in groups | Use `reduce_max` or another grouped reduction to produce one lane per group. Expand the result with `group_broadcast`. Group counts are 1, 2, 4, and 8. |
| Access by index | Use `gather_lanes` to reorder a register or `gather` and `scatter` to access `Vec`. Keep active indices in range and active scatter indices distinct. |
| Repeat an operation | Use `pl.unroll` for small static repetitions or `pl.hardware_loop(stop, init_values=...)` to require hardware loop lowering. |

For example, the following scope updates the first `n` elements of a 64-element
output Tile. The three Tiles are initialized FP32 Vec Tiles, and the INDEX
Scalar `n` is in `[0, 64]`.

```python
with pl.reg_scope():
    x = pl.reg.load(lhs_tile, lanes=64)
    y = pl.reg.load(rhs_tile, lanes=64)
    active = pl.reg.active_mask(n, lanes=64)
    summed = pl.reg.add(x, y)
    out_tile = pl.reg.store(out_tile, value=summed, mask=active)
```

## 4. Main interfaces and types

### `pl.reg_scope(*, auto_sync=True)`

Use it in a device context, such as an InCore AIV function or the AIV part of a
mixed kernel. `pl.at(level=pl.Level.CORE_GROUP)` can establish a device context.
Vec Tiles and read-only Scalars defined outside the region are available inside.
Registers and locally defined Scalars stay inside their defining region.
RegScopes cannot nest or run directly in orchestration.

### Signed state in `pl.range`

Use `pl.range(chunks, init_values=(valid_len,))` inside a RegScope to carry
an INT32 or INT64 length. Start at zero and step by one. For 128 indices per
chunk, use INT32 for both the length and the lane positions. Compare them with
`pl.reg.compares`, then use `pl.yield_(remaining - pl.const(128, pl.INT32))`.
The typed decrement keeps the result in INT32. A negative
remainder masks all lanes. Keep the arithmetic within the signed dtype.
Cast an INT64 remainder to INT32 only when it fits the vector element type.
Zero trips leave the initial value unchanged. For an empty decode segment
that must write one masked chunk, pass `chunks=1` and `valid_len=0`.

A scalar BOOL condition such as `if fp8 and t == 0` can select a first-chunk
check in the same VF. Branches can return scalars, VecReg and MaskReg values.
Use masks for per-lane choices. Both arms may return the same captured Tile
view. A skipped store preserves its contents. Branches cannot return Tensors,
and loops cannot carry Tiles or Tensors. Runtime branches are unavailable in squeeze-store scopes.

### `pl.hardware_loop(stop, *, init_values=None)`

Use this interface inside a RegScope to require a sequential hardware loop.
It iterates over `[0, stop)` with step one and supports up to four nested
levels. Integer stops can be static or dynamic. A nonempty static loop can
iterate up to 65,535 times. The caller keeps dynamic counts and memory accesses
in range. `init_values` and `pl.yield_` accept VecReg and MaskReg loop carries.
Scalar, Tile, and Tensor values are unsupported as hardware loop carries.
To carry dense-store alignment state, use the sequential `pl.range` pattern in
section 7.5. Hardware loops must be free of runtime branches. Use masks and
`pl.reg.select` for per-lane choices. RegScope rejects `while`.

[Control flow](02-control-flow.md) · [Hardware loop constraints](../../dev/codegen/03-vpto-vf-integration.md#required-hardware-loops)

### Register types

| Type | Usage |
| ---- | ----- |
| VecReg | `pl.Reg[lanes, dtype]` describes a vector register. `lanes` is its logical width and `dtype` is the element type. |
| MaskReg | `pl.Reg[lanes, pl.BOOL, pl.RegKind.MaskReg]` describes one predicate per lane. Match the mask lane count to the operation's input. |
| UReg | Holds the opaque append state for a dense-store stream. It has no lane count or element dtype. |

VecReg and MaskReg support 1, 2, 4, 8, 64, 128 or 256 lanes, including
inferred results. For example, `pl.reg.active_mask(32, lanes=64)` activates
32 of the 64 lanes. It does not reduce the size of a load. One physical vector
register on A5 holds 256 bytes, which fits 64 FP32, 128 BF16, or 256 UINT8
elements. Each operation specifies its supported logical widths. Section 7.5
covers the full-register requirement for compaction.

Operations infer VecReg and MaskReg result types. Use `pl.Reg[...]` for
VecReg and MaskReg annotations only. To use UReg, open a stream with
`pl.reg.squeeze_store_init`, pass its state to `pl.reg.squeeze_store_step` for
each append, and finish with `pl.reg.squeeze_store_flush`. Section 7.5 shows
the complete sequence.

## 5. Compilation options

| Setting | Usage |
| ------- | ----- |
| Device target | RegScope targets A5 AIV. For explicit JIT compilation use `RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)`. |
| Automatic `Vec` barriers | `pl.reg_scope(auto_sync=True)` is the default. The setting applies per scope. |
| Register spill | With the default `allow_reg_spill=False`, compilation fails if an A5 RegScope VF helper needs to spill registers. Set `allow_reg_spill=True` in `RunConfig`, `CompileOptions`, or `ir.compile` to let the compiler save values in reserved `Vec` storage and reload them when needed. This option applies only to those helpers. |
| Artifacts | `RunConfig(save_kernels_dir=...)` saves compiled kernel artifacts. |

[Compilation options and artifacts](../execution/00-compile.md)

## 6. Synchronization interfaces

### Tile transfers across the RegScope boundary

Tile transfers and register computation run on separate pipelines that can
overlap. When one pipeline uses data written by another, the consumer must
wait until the producer has finished writing it. PyPTO supplies the Tile read
and write effects of the RegScope call at Tile granularity. PTOAS uses those
effects and the surrounding Tile operations to identify dependencies and
insert synchronization.

In the QuickStart, MTE2 loads the input before the RegScope call on V reads
it. MTE3 waits for V to finish writing the result Tile before storing it.
PTOAS can enforce these dependencies with paired `set_flag` and `wait_flag`
events. On A5, v0.85 can also insert a `PIPE_ALL` barrier on each side of an
adapter call when it cannot analyze the nested helper. These dependencies
apply with either `auto_sync` setting.

### Memory accesses within a RegScope

Vector loads and stores use separate pipelines inside the RegScope. Decide
whether a barrier is needed by comparing their actual `Vec` memory footprints,
including the underlying allocation, view offsets, active lanes and strides.
For example, a 64-lane load from `tile[0:64]` and a store to `tile[64:128]`
access disjoint regions. Two Tile aliases may overlap even when their names
and view-relative offsets differ.

A memory dependency exists when the footprints overlap and at least one
access writes. A barrier supplies the required order when existing
dependencies, such as register data flow, do not already enforce it.

- **Read after write (RAW)** uses `VST_VLD` so the later load sees the new data.
- **Write after read (WAR)** uses `VLD_VST` so the earlier load sees the old data before it is overwritten.
- **Write after write (WAW)** uses `VST_VST` so the second store determines the final value.

The same rule applies across loop iterations. If one iteration stores to a
region the next iteration loads, the load must wait for that store.
With the default `auto_sync=True`, PTOAS inserts the required barriers and
treats dynamic `gather` and `scatter` addresses conservatively when it cannot
prove them disjoint.

### Explicit barriers

`pl.reg_scope(auto_sync=False)` lets the kernel author supply the required
intra-scope ordering with `pl.reg.mem_bar(kind)`. The statement takes a
case-sensitive compile-time string naming the source and destination memory
pipelines. Destination-pipeline accesses after the barrier wait for the
source-pipeline accesses before it. The following example explicitly orders
the overlapping accesses to an initialized, contiguous FP32 Vec Tile. When
a store directly consumes a load's result, the register dependency can
already enforce the load-to-store order.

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

`VV_ALL` orders all vector memory accesses. Use the access-specific kind
when a narrower dependency is sufficient, so independent accesses can overlap.

| Barrier family | `kind` |
| -------------- | ------ |
| Vector → vector | `VV_ALL`, `VST_VLD`, `VLD_VST`, `VST_VST` |
| Vector → scalar | `VS_ALL`, `VST_LD`, `VLD_ST`, `VST_ST` |
| Scalar → vector | `SV_ALL`, `ST_VLD`, `LD_VST`, `ST_VST` |
| Scalar → scalar | `SS_ALL`, `ST_LD`, `LD_ST`, `ST_ST` |

[PyPTO synchronization details](../../dev/codegen/03-vpto-vf-integration.md#two-synchronization-boundaries) · [Ascend C memory pipeline ordering](https://asc.gitcode.com/api/SIMD-API/c_api/reg_compute/reg_sync/asc_mem_bar.html)

## 7. API reference

The signatures use the `pl.reg.` prefix. The tables give parameters, results,
and supported types. [Developer reference](../../dev/language/06-register-operations.md)

### 7.1 Common parameters and dtypes

| Parameter | Meaning |
| --------- | ------- |
| `value`, `lhs`, `rhs` | Input VecRegs. Binary vector operands have identical dtype, signedness and lane count. |
| `mask` | Governing BOOL MaskReg with the same lane count as the vector. For `broadcast`, it matches the destination. |
| `seed` | Required governing MaskReg for comparison; inactive seed lanes produce false result lanes. |
| `scalar` | A Scalar or numeric literal. A Scalar must have the required dtype. |
| `dtype` | A dtype constant such as `pl.FP32`; specifies generator output or conversion destination dtype. |
| `lanes` | Supported static register width, supplied by keyword for generators and loads. |
| `pmode` | The default `"zero"` clears inactive lanes. Only `bitwise_xor` also accepts `"merge"`, which requires an explicit mask and preserves `lhs` on inactive lanes. |

`*` in a signature starts keyword-only parameters. Omitted optional masks mean
all lanes participate. Element-wise arithmetic usually preserves the input vector dtype and lane count.
See each operation for output type and lane changes. PyPTO converts numeric
literals to the expected scalar dtype. Integer parameters reject `bool`.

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
| `load(tile, offset=0, *, lanes, block_stride=None, repeat_block=False)` | Read contiguous elements, strided 32-byte blocks or one repeated block from a Vec UB Tile. `offset` is the starting element index (INDEX Scalar or integer literal). | VecReg with `lanes` and Tile dtype | `T` + FP8E4M3FN, FP8E5M2, FP8E8M0, HF8, FP4E2M1X2, FP4E1M2X2 |
| `store(tile, offset=0, value=None, mask=None, *, block_stride=None)` | `tile`: destination Vec Tile. `offset`: starting element index. `value`: required VecReg despite the Python default. `mask`: optional write mask. Only active lanes are written; other destination elements are preserved. | Tile alias of `tile` | `T` + FP8E4M3FN, FP8E5M2, FP8E8M0, HF8, FP4E2M1X2, FP4E1M2X2. Match the value and Tile dtypes. |

`repeat_block=True` requires FP32 or UINT32, `lanes=64` and a static element
offset. Omit `block_stride` in this mode. The address including view and
allocation offsets must be 32-byte aligned. The load reads one complete,
initialized block and produces `out[i] = tile[offset + i % 8]`.
For a 16-element Tile, `pl.reg.load(tile, 8, lanes=64, repeat_block=True)`
repeats the last eight elements in order eight times. In comparison,
`group_broadcast` repeats one value within each group.

A5 lowers the entire `reg_scope()` containing a repeated block to physical
register instructions. Use full 256-byte vectors in that scope. Place operations
that require VMI in a separate scope. These include strided loads and stores
and `squeeze_store` streams.

`block_stride` is an optional positive static integer in `[1, 32767]`, measured
in **32-byte blocks**. The `offset` is in elements. Access is contiguous by
default. For element size `E` and block width `B = 32 / E`, active lane
`i` addresses element `offset + (i // B) * block_stride * B + i % B`.
Block-strided loads read whole initialized blocks. FP8E4M3FN requires 256
lanes and a static, 32-byte aligned address including the view and allocation
offsets. For example, `pl.reg.load(records, 256, lanes=256, block_stride=9)`
reads the last 32 bytes of each of eight consecutive 288-byte records.
Inactive lanes and gaps retain their prior contents. Static bounds include the
last strided block; initialization checks credit only active written blocks.
The caller keeps dynamic offsets in range. Omitting the mask enables all
lanes. For example, `pl.reg.store(dst, 16, values, mask, block_stride=16)`
writes 128 BF16 lanes at NZ panel offsets `16, 272, ..., 1808`.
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

#### Native encoded loads and physical NZ access

For packed FP4, both `offset` and `lanes` count **byte carriers**, not individual
nibbles. FP8 loads count elements. For raw UINT8 FP4 payload, create a
same-shape packed FP4 Tile alias with `tile.reinterpret_view` before loading.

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

| Logical shape | Vec bytes | Block stride |
| ------------- | --------: | -----------: |
| [16, 512] | 17,408 | 17 |
| [32, 128] | 8,448 | 33 |

Dynamic offsets and valid extents pass through when static checks cannot prove a
violation. The caller owns their runtime bounds and initialization. A store does
not enlarge `valid_shape`, allocate storage or create a snapshot: its result
aliases the destination and has exactly the destination Tile type.

| API signature | Parameters and behavior | Result |
| ------------- | ----------------------- | ------ |
| `gather(tile, offsets, mask, base_offset=0, *, pmode="zero")` | Read the Vec Tile at active indices. Use UINT32 indices for 32-bit elements and UINT16 for 8- or 16-bit elements. Offsets and mask have the same lane count. Inactive lanes are zero. | VecReg. INT8/UINT8 zero-extend to INT16/UINT16. Other dtypes are preserved. |
| `scatter(tile, offsets, value, mask, base_offset=0)` | Write the Vec Tile at active indices. Offsets, value, and mask have the same lane count. Active indices are distinct. The value dtype matches the Tile. | Destination Tile alias. Unselected elements are preserved. |
| `mem_bar(kind)` | Order `Vec` accesses in one RegScope. `kind` is a case-sensitive compile-time string. | Statement only. |

The indices and `base_offset` count elements relative to the Tile view origin.
The caller maintains bounds and initialization for the active addresses.

### 7.3 Vectors, masks, and element-wise operations

#### Vector and mask generators

| API signature | Parameters and behavior | Result | Dtypes |
| ------------- | ----------------------- | ------ | ------ |
| `broadcast(scalar, mask=None, *, lanes, dtype)` | Repeat a scalar or one-lane VecReg of the requested dtype into active lanes. Inactive lanes become zero. | VecReg | `T` |
| `duplicate_highest(value, mask=None)` | Broadcast the last lane of a full 256-byte VecReg. The mask controls the destination only. Inactive lanes become zero. | Same VecReg type | `T` |
| `index_gen(base, *, lanes, dtype, order="ascending")` | `base`: scalar start value; result lane `i` is `base + i` for `"ascending"` or `base - i` for `"descending"`. Base dtype must equal `dtype`. | VecReg | `F + I`; BF16 is rejected during type deduction, before codegen |
| `full_mask(*, lanes)` | Activate every logical lane. | BOOL MaskReg | BOOL |
| `active_mask(active_lanes, *, lanes)` | Activate the prefix `[0, active_lanes)` using a static or runtime INDEX count. Constants are checked against `[0, lanes]`; callers must keep runtime counts in that range. Zero creates an all-false mask; the input count is unchanged. | BOOL MaskReg | BOOL |

An A5 VF can capture runtime scalars of integer, FP32 and INDEX types.
For FP16 or BF16 `broadcast`, use a numeric literal with the requested
`dtype` or a matching one-lane VecReg in VMI.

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

Use an INT16 Scalar for a scalar shift amount.

#### Comparison, selection and mask logic

| API signature | Parameters and behavior | Result | Dtypes |
| ------------- | ----------------------- | ------ | ------ |
| `compare(lhs, rhs, seed, *, predicate)` | Compare same-type vectors under required `seed`. `predicate` chooses the comparison. | BOOL MaskReg with input lanes | `C` |
| `compares(value, scalar, seed, *, predicate)` | Compare each lane to `scalar`, whose dtype matches `value`, under required `seed`. | BOOL MaskReg with input lanes | `C` |
| `select(mask, true_value, false_value)` | Lane `i` is `true_value[i]` when `mask[i]` is true, else `false_value[i]`. At least one branch is a VecReg. A scalar branch broadcasts to its dtype and lane count. | VecReg | `F + I` and BF16 |
| `copy(dst, src, mask)` | Select `src` on active lanes and `dst` on inactive lanes. Vectors have the same dtype and lane count, and the mask matches that count. | VecReg | `T` |
| `copy_mask(src_mask, control_mask)` | Copy source predicate bits selected by a same-lane control mask and clear other bits. | BOOL MaskReg | BOOL |
| `gather_lanes(value, indices)` | Lane `i` is `value[indices[i]]`. `indices` is an integer vector with the same storage width and lanes as `value`; runtime indices must be within source lanes. | VecReg | `F + I`, with lane restrictions below |
| `mask_and(lhs, rhs)` | Boolean AND of same-lane masks | BOOL MaskReg | BOOL |
| `mask_or(lhs, rhs, control_mask=None)` | Boolean OR of same-lane masks. Lanes outside the optional same-lane control mask become false. | BOOL MaskReg | BOOL |
| `mask_xor(lhs, rhs)` | Boolean XOR of same-lane masks | BOOL MaskReg | BOOL |
| `mask_not(value, control_mask=None)` | Invert the mask. Lanes outside the optional same-lane control mask become false. | BOOL MaskReg | BOOL |
| `mask_prefix_sum(mask)` | Count true mask lanes strictly before each lane of a 64-lane predicate | INT32 VecReg, 64 lanes | BOOL |

For example, `pl.reg.bitwise_xor(digit, flip, selected, pmode="merge")` flips
only the selected bytes and leaves all other bytes of `digit` intact.
With the same mask, `pl.reg.broadcast(1, selected, lanes=256, dtype=pl.UINT8)`
produces a byte vector of ones and zeros. Both accept a mask computed at runtime.

`mask_prefix_sum` writes a count for every lane, including false lanes. A
mask starting with `[true, false, true, true]` produces `[0, 1, 1, 2]` in
the first four lanes. The operation also works in squeeze-store RegScopes.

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

`gather_lanes` permutes lanes within a register. Its supported source/index lane counts depend on element storage width:

| Element width | Supported lanes | Index dtypes |
| ------------- | --------------- | ------------ |
| 8 bits | 64, 128, 256 | INT8, UINT8 |
| 16 bits | 64, 128 | INT16, UINT16 |
| 32 bits | 64 | INT32, UINT32 |

#### Extended vector operations and multiple results

`mula`, `intlv`, and `dintlv` accept an optional mask. The others require an execution mask.
`expdif`, `axpy`, `mula`, `lrelu`, `prelu`, `mull`, `intlv`, and `dintlv` accept
`pmode="zero"`. Unless otherwise specified, vector operands agree in dtype,
signedness, and lane count. The DSL normalizes Python scalar literals for
`axpy` and `lrelu` to the vector dtype. Scalar operands retain their types.

| API (positional arguments) | Result and contract |
| -------------------------- | ------------------- |
| `expdif(x, max_value, mask)` | Fused `exp(x - max_value)`; FP16/FP32 inputs, always FP32 result |
| `axpy(x, acc, alpha, mask)` | Fused `alpha * x + acc`; FP16/FP32, scalar alpha |
| `mula(acc, lhs, rhs, mask=None)` | Fused `acc + lhs * rhs`; FP16/BF16/FP32 or signed/unsigned 16/32-bit integers |
| `lrelu(x, slope, mask)` | Leaky ReLU; FP16/FP32, scalar slope |
| `prelu(x, alpha, mask)` | PReLU; FP16/FP32, per-lane alpha vector |
| `mull(lhs, rhs, mask)` | `(low, high)` 32-bit product halves; INT32/UINT32, 64/128/256 lanes |
| `addc(lhs, rhs, mask)` | `(result, carry)`; INT32/UINT32 |
| `subc(lhs, rhs, mask)` | `(result, not_borrow)`; INT32/UINT32 |
| `addcs(lhs, rhs, carry_in, mask)` | `(result, carry_out)` for `lhs + rhs + carry_in`; INT32/UINT32 |
| `subcs(lhs, rhs, carry_in, mask)` | `(result, not_borrow_out)` for `lhs - rhs - (1 - carry_in)`; INT32/UINT32 |
| `intlv(lhs, rhs, mask=None)` | `(low, high)` interleaved vectors; even lane count |
| `dintlv(lhs, rhs, mask=None)` | `(even, odd)` deinterleaved vectors; even lane count |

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
an integer Tile. All three FP8 formats, HF8 and packed FP4 support direct stores to matching Tiles.
FP8 and HF8 arithmetic remain unsupported.
Decoding packed FP4 produces two BF16 lanes per byte carrier.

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
write the output elements. With floating-point inputs, `reassoc=True` allows the
hardware reduction tree to change the addition order. Rounding can therefore
differ from a sequential sum.

Omitting `group_size` reduces the whole vector to one lane. Supplying it splits
the source into equal contiguous groups of that width and produces one lane per
group, in group order. The group width must divide the source lane count, and the resulting **group count**
must be 1, 2, 4, or 8. For example, `group_size=32` gives two groups for a
64-lane vector.

`group_broadcast` consumes exactly such a result and writes each group's value
back across that group's lanes, so a per-group scale can divide the activations
it came from. The group count is the source lane count — it is never passed
separately, since it could only disagree with the operand. `lanes` is the width
to expand back to and must be a multiple of the group count.

#### Bit reinterpretation, histograms, and grouped masks

| API | Contract |
| --- | -------- |
| `interpret_cast(value, *, dtype)` | Preserve every bit, without numeric conversion. The source uses `T`, FP8E4M3FN, or FP8E5M2. The destination uses `T`. Result lanes equal `input_lanes * input_bits / output_bits`, which must be integral. |
| `chist(acc, source, mask)` | `result[b] = acc[b] + count(active source <= b)`, modulo 65536. |
| `dhist(acc, source, mask)` | `result[b] = acc[b] + count(active source == b)`, modulo 65536. |
| `create_group_mask(active_elems_per_group, *, num_groups, group_size)` | Return a BOOL MaskReg with `num_groups * group_size` lanes. Lane `i` is active iff `i % group_size < active_elems_per_group`. |

Histogram `source` is a UINT8 VecReg; its governing mask has the **source**
lane count. The independent accumulator and result are UINT16 VecRegs with
128 or 256 bins, covering 0–127 or 0–255. The mask does not gate accumulator
bins: an empty mask returns the accumulator unchanged. Both operations return
new register values without mutating `acc`. Cumulative bins 128–255 include
counts from values below 128 as well. Results can be stored back over the loaded
accumulator with `pl.reg.store`.

The positive static group dimensions must multiply to a supported mask width.
The active count is an INDEX Scalar or integer literal in `[0, group_size]`.
A5 supports runtime counts with 8-, 16-,
and 32-bit consumers, including `chist` and `dhist` with UINT8 sources.
The compiler validates constant counts. Keep runtime counts in range.
These four APIs have no `pmode` argument and access no `Vec` memory themselves.

### 7.5 Compaction and dense stores

#### Compact selected lanes in a register

| API signature | Operands, results, and constraints |
| ------------- | ---------------------------------- |
| `squeeze(value, mask)` | Stable compaction of a full 256-byte UINT16 or UINT32 VecReg with 128 or 64 lanes respectively. Returns a VecReg of the same type with only the selected prefix defined. |

The mask selects lanes at their original positions and has the same lane
count as `value`. For example, selecting lanes 1, 4, and 6 of a 64-lane
UINT32 register produces `[x1, x4, x6, ...]`. Only lanes 0 through 2 of that
result have defined values. The result stays in registers and the API
returns only the VecReg.

To store this result, use `pl.reg.active_mask(3, lanes=64)` with
`pl.reg.store`. The store mask selects the new positions in the packed
register. The destination must still fit the full store footprint described
in section 7.2.

#### Append selected lanes to a Tile

Use a dense-store stream when multiple chunks select different numbers of
elements and their results must occupy one contiguous range. Pass each
chunk's source register and selection mask directly to `squeeze_store_step`.

| API signature | Operands, results, and constraints |
| ------------- | ---------------------------------- |
| `squeeze_store_init(dst, offset=0)` | Open a stream and return its initial UReg state. Evaluate the element offset relative to the target view once. Preserve the destination bytes. |
| `squeeze_store_step(curr_ureg, dst, value, mask)` | Consume the current UReg, append selected lanes to the original destination in order, and return the next UReg. The mask and value have the same lane count. |
| `squeeze_store_flush(final_ureg, dst)` | Consume the final UReg, write the remainder, and return the destination Tile alias. Each stream must flush exactly once, including when there are zero steps. |
| `squeeze_store_status(flushed, dst)` | Store the completed stream’s byte count at the start of the UINT32 status Tile and return its alias. Pass the latest flush result in the same straight-line block. An empty stream writes zero. |

Each step advances the write position by the number of selected elements.
The compiler carries the next UB pointer and lets PTOAS handle partial
32-byte blocks. Flush completes the last block. Place all steps in the
opening block or in one directly nested sequential loop. A new stream
starts a new byte count.
Between steps, a `reg.mem_bar` followed by `reg.squeeze` or a load or store
without proven 32-byte alignment can break the count. Move those operations
before the first step.

Use a static, contiguous Vec Tile matching the UINT16 or UINT32 source. The
Tile can be one-dimensional or a contiguous row-major view that can be
flattened without a copy. Capacity must cover `offset + sum(selected_lanes)`.
Read only initialized elements. Consume each UReg state once. One stream
can be active per RegScope because streams share the hardware byte counter.
Give that stream exclusive access to its destination and all aliases until
`flush`.

Each append takes a full 256-byte UINT16 or UINT32 vector. Other register
operations in the same scope keep their usual lane and dtype constraints.
For a 64-lane vector of inclusive prefix counts, `pl.reg.duplicate_highest(counts)`
broadcasts the chunk total from lane 63. If you start with `pl.reg.mask_prefix_sum`,
add each lane’s 0/1 contribution first. Its exclusive counts end at 63 when
all 64 lanes are active.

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

The example reads from an initialized 256-element UINT32 Vec Tile `src`.
It appends 9 selected elements per iteration for a total of 36, filling
`dst[7:43]` in a contiguous UINT32 Vec Tile with at least 43 elements.

To read the byte count in the same RegScope, create a contiguous UINT32 Vec
Tile `status` of shape `[8]` before entering the scope. After the flush, call
`counts = pl.reg.squeeze_store_status(written, status)`, then read the first
word with `nbytes = pl.tile.read(counts, [0])`. With `auto_sync=False`, insert
`pl.reg.mem_bar("VST_LD")` between those two calls.

Here `nbytes` is 144 (36 elements × 4 bytes). Use one zero index per dimension.
For a status Tile of shape `[2, 8]`, use `pl.tile.read(counts, [0, 0])`.
You can also read `counts` after the scope.

The current backend requires at least one of the value and mask inputs to vary across iterations of a
repeated step. Steps within the same scope must have
distinguishable value or mask producers. See the supported operation subset
and the toolchain requirements for consecutive streams.
[PyPTO dense-store constraints](../../dev/language/06-register-operations.md#stable-compaction-and-dense-stores) · [Ascend C unaligned compaction store](https://asc.gitcode.com/api/SIMD-API/c_api/reg_compute/reg_permute_sel/asc_squeeze_and_storeunalign.html)
