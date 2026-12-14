# Catalog

Every operator family, one line each. Every name links into the
[API Reference](../../api/index.md) for its signature — see [Operations](index.md) for why
this page does not repeat them.

> **Reading the tables:** the **Reach** column gives the shortest spelling that works.
> `pl.` means the name is available unqualified; `pl.tile.` / `pl.tensor.` mean the
> operator is level-specific. Names marked **(t)** are tile-only operators re-exported at
> top level for convenience — `pl.load` *is* `pl.tile.load`, not a dispatcher.

## Creation

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`create_tensor`][pypto.language.tensor.create] | `pl.` | Allocate a DDR tensor. `manual_dep=True` opts it out of dependency tracking for its lifetime |
| [`create_tile`][pypto.language.tile.create] | `pl.` (t) | Allocate an on-chip buffer |
| [`create_l1`][pypto.language.tensor.create_l1] | `pl.` (t) | Allocate in L1 explicitly |
| [`full`][pypto.language.tensor.full] | `pl.` | A tensor filled with a constant |
| [`arange`][pypto.language.tensor.ci] | `pl.` | Consecutive integers (`tensor.ci`) |
| [`random`][pypto.language.tensor.random] | `pl.` | Random-filled tensor |
| [`tri`][pypto.language.tile.tri] | `pl.` (t) | Lower- or upper-triangular mask tile; `upper=` picks the side, `diagonal=` shifts it, and only the valid region is written |
| [`const`][pypto.language.const] | `pl.` | A literal with an explicit dtype — see [Directives](../language/05-directives.md#typed-constants) |
| `array.create` | `pl.array.` | Allocate an on-core array |

## Data movement

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`load`][pypto.language.tile.load] | `pl.` (t) | DDR → `Vec` (default) or `Mat`, via `target_memory=` |
| [`store`][pypto.language.tile.store] | `pl.` (t) | On-chip → DDR. Acc convolution writeback supports `pl.NHWC`, `pl.NCHW` and `pl.NCDHW` on Ascend950, and `pl.NC1HWC0` on Ascend910. |
| [`move`][pypto.language.tile.move] | `pl.` (t) | On-chip → on-chip; the only path into `Left` / `Right` / `Bias` |
| [`reserve_buffer`][pypto.language.system.reserve_buffer] | `pl.` | Reserve a cross-core buffer |
| [`import_peer_buffer`][pypto.language.system.import_peer_buffer] | `pl.` | Reference a peer core's buffer |

See [Memory and Data Movement](../language/03-memory.md) for which moves are legal.

## Elementwise arithmetic

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`add`][pypto.language.add] [`sub`][pypto.language.sub] [`mul`][pypto.language.mul] [`div`][pypto.language.div] | `pl.` | Binary arithmetic; a Python number on the right selects the scalar-operand form. For Tensor/Tensor and Tile/Tile `div`, `high_precision=True` selects the slower, higher-precision PTO path on A5; on A2/A3 PTO-ISA ignores it and returns the default result, which compilation warns about |
| [`neg`][pypto.language.neg] [`abs`][pypto.language.abs] [`recip`][pypto.language.recip] | `pl.` | Unary negate, absolute value, reciprocal. For FP16/FP32 reciprocal, `high_precision=True` selects the slower, higher-precision PTO path on A5; on A2/A3 PTO-ISA ignores it and returns the default result, which compilation warns about |
| [`rem`][pypto.language.tile.rem] [`rems`][pypto.language.tile.rems] [`fmod`][pypto.language.fmod] [`fmods`][pypto.language.fmods] | `pl.` | Floor (`rem*`) and truncating (`fmod*`) remainder. Tensor operands must match shape and dtype; tile-tile operands must match physical and valid shapes. A2/A3 supports FP32/INT32 for `rem*` and FP32 for `fmod*`; every A2/A3 INT32 `rem*` source/scalar value must be in the inclusive PTO-ISA domain `[-2^24, 2^24]`. A2/A3 scalar forms require provably positive valid extents. Tile `rem` / `rems` scratch must have provably sufficient physical and valid capacity (two / one rows and all source columns) and must not overlap a live source on A2/A3. A5 accepts the wider frontend dtype union. `high_precision=True` is FP32 tile-tile only: `rem` honors it on A2/A3 and A5; `fmod` honors it on A5 but ignores it on A2/A3 with a compilation warning |
| [`addc`][pypto.language.tile.addc] [`subc`][pypto.language.tile.subc] [`addsc`][pypto.language.tile.addsc] [`subsc`][pypto.language.tile.subsc] | `pl.` (t) | Three-input add / subtract with carry operand |
| [`part_add`][pypto.language.part_add] [`part_mul`][pypto.language.part_mul] [`part_max`][pypto.language.part_max] [`part_min`][pypto.language.part_min] | `pl.` | Partial (segmented) arithmetic |

## Math

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`exp`][pypto.language.exp] [`log`][pypto.language.log] | `pl.` | Exponential, natural logarithm. For `log`, `high_precision=True` selects the slower, higher-precision PTO path on A5; on A2/A3 PTO-ISA ignores it and returns the default result, which compilation warns about |
| [`sqrt`][pypto.language.sqrt] [`rsqrt`][pypto.language.rsqrt] | `pl.` | Square root; reciprocal square root. `rsqrt` defaults to `high_precision=False` at both levels. Tensor high precision allocates scratch automatically; Tile high precision requires `pl.tile.rsqrt(src, tmp=tmp, high_precision=True)` (or `pl.rsqrt(src, high_precision=True, tmp=tmp)`). Scratch without the flag is rejected. A5 codegen emits `RsqrtAlgorithm::HIGH_PRECISION`. |
| [`sin`][pypto.language.tensor.sin] [`cos`][pypto.language.tensor.cos] | `pl.` | Trigonometric |

## Comparison and selection

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`cmp`][pypto.language.cmp] [`cmps`][pypto.language.tile.cmps] | `pl.` | Compare two operands / operand against a scalar |
| [`maximum`][pypto.language.maximum] [`minimum`][pypto.language.minimum] | `pl.` | Elementwise max / min of two operands |
| [`maximums`][pypto.language.tile.maximums] [`minimums`][pypto.language.tile.minimums] | `pl.` (t) | Elementwise max / min against a scalar |
| [`max`][pypto.language.tile.max] [`min`][pypto.language.tile.min] | `pl.` (t) | Scalar max / min of two values — **not** a tile reduction. To reduce a tile use `row_max` / `col_max` (and the `min` forms) |
| [`select`][pypto.language.tile.select] | `pl.` (t) | `out[i] = cond[i] ? a[i] : b[i]`. The condition is a `cmp` / `cmps` mask (for a 0/1 value, compare it first: `cmps(v, 0, cmp_type=1)`); either branch may be a constant scalar. No scratch tile — it is filled in during lowering. Two tile branches must share shape, valid extents, and dtype |
| [`sel`][pypto.language.tile.sel] [`sels`][pypto.language.tile.sels] | `pl.` (t) | The 1:1 TSEL / TSELS forms behind `select`: mask required, scratch tile supplied by the caller |

## Activations

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`relu`][pypto.language.tile.relu] | `pl.` (t) | Rectified linear |
| [`prelu`][pypto.language.tile.prelu] [`lrelu`][pypto.language.tile.lrelu] | `pl.` (t) | Parametric / leaky rectified linear |

## Bitwise

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`and_`][pypto.language.and_] [`or_`][pypto.language.or_] [`xor`][pypto.language.xor] [`not_`][pypto.language.not_] | `pl.` | Bitwise logic |
| [`ands`][pypto.language.ands] [`ors`][pypto.language.ors] [`xors`][pypto.language.xors] | `pl.` | Bitwise logic against a scalar |
| [`shl`][pypto.language.shl] [`shr`][pypto.language.shr] | `pl.` | Shift left / right |
| [`shls`][pypto.language.shls] [`shrs`][pypto.language.shrs] | `pl.` | Shift by a scalar amount |

## Reductions

Row reductions collapse the last axis; column reductions collapse the first.

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`row_sum`][pypto.language.row_sum] [`row_prod`][pypto.language.row_prod] [`row_max`][pypto.language.row_max] [`row_min`][pypto.language.row_min] | `pl.` | Reduce along a row |
| [`col_sum`][pypto.language.col_sum] [`col_prod`][pypto.language.col_prod] [`col_max`][pypto.language.col_max] [`col_min`][pypto.language.col_min] | `pl.` | Reduce along a column |
| [`row_argmax`][pypto.language.row_argmax] [`row_argmin`][pypto.language.row_argmin] | `pl.` | Index of the row extremum |
| [`col_argmax`][pypto.language.col_argmax] [`col_argmin`][pypto.language.col_argmin] | `pl.` | Index of the column extremum |

Several reductions accept a `tmp_tile` argument. Passing one changes the reduction
strategy (binary tree versus sequential), which changes floating-point association — the
results differ within tolerance rather than being wrong. Reductions over a partially valid
tile depend on the pad value; see
[Memory § valid shape](../language/03-memory.md#valid-shape-and-padding).

Tensor `pl.col_sum(x, is_binary=True)` selects binary-tree reduction with compiler-managed scratch of shape `[ceil(M/2), N]` for static 2D inputs (full input shape otherwise). The default `False` preserves sequential reduction. This changes floating-point summation order and can increase UB usage. Tile callers continue to select the tree by passing `tmp_tile`.

## Broadcast and expand

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`row_expand`][pypto.language.row_expand] [`col_expand`][pypto.language.col_expand] | `pl.` | Broadcast a reduced axis back to full width |
| [`row_expand_add`][pypto.language.row_expand_add] [`row_expand_sub`][pypto.language.row_expand_sub] [`row_expand_mul`][pypto.language.row_expand_mul] | `pl.` | Broadcast fused with an arithmetic op |
| [`row_expand_div`][pypto.language.row_expand_div] [`row_expand_max`][pypto.language.row_expand_max] [`row_expand_min`][pypto.language.row_expand_min] | `pl.` | Broadcast fused with division, max, or min |
| [`col_expand_add`][pypto.language.col_expand_add] [`col_expand_sub`][pypto.language.col_expand_sub] [`col_expand_mul`][pypto.language.col_expand_mul] | `pl.` | Column-wise equivalents |
| [`col_expand_div`][pypto.language.col_expand_div] [`col_expand_max`][pypto.language.col_expand_max] [`col_expand_min`][pypto.language.col_expand_min] | `pl.` | Column-wise division, max, and min |
| [`row_expand_expdif`][pypto.language.row_expand_expdif] [`col_expand_expdif`][pypto.language.col_expand_expdif] | `pl.` | Broadcast fused with `exp(x - m)` — the softmax kernel |
| [`expand_clone`][pypto.language.tensor.expand_clone] [`expands`][pypto.language.expands] | `pl.` | Broadcast a value across a shape |
| [`fillpad`][pypto.language.fillpad] [`fillpad_expand`][pypto.language.fillpad_expand] | `pl.` | Fill the invalid region; optionally broadcast in the same step |

## Shape and layout

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`reshape`][pypto.language.reshape] | `pl.` | Reinterpret dimensions |
| [`transpose`][pypto.language.transpose] | `pl.` | Transpose |
| [`slice`][pypto.language.slice] | `pl.` | Sub-region; also written `A[0:16, :]` |
| [`concat`][pypto.language.concat] | `pl.` | Join along an axis |
| [`assemble`][pypto.language.tensor.assemble] | `pl.` | Write a sub-region back; also written `dst[i:i+16] = src` |
| [`reinterpret_view`][pypto.language.reinterpret_view] | `pl.` | Reinterpret without moving data |
| [`set_validshape`][pypto.language.set_validshape] | `pl.` | Declare the meaningful region of a tile |
| [`cast`][pypto.language.cast] | `pl.` | Convert dtype — may expand to a multi-hop chain, see [LegalizeTileCast](../../dev/passes/19-legalize_tile_cast.md) |
| [`dim`][pypto.language.tensor.dim] | `pl.` | A tensor's runtime dimension |
| [`read`][pypto.language.read] [`write`][pypto.language.write] | `pl.` | Element access |

## Quantization

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| `quant` | `pl.tile.` (t) | Ascend950 per-row FP32 quantization with nearest-even rounding and saturation. A scale gives symmetric INT8, and supplying offset selects asymmetric UINT8. |
| `quant_mx` | `pl.` (T/t) | Ascend950 block-32 dynamic quantization to FP8E4M3FN or packed `fp4e2m1x2` data plus FP8E8M0 scales. FP4 requires FP16/BF16 input; axis1 returns `[M,K/2]`, axis0 transposes `[N,K]` to `[K,N/2]`. `quant_scale_alg="ocp"` is the default; `"nv"` covers axis0 for every source dtype and axis1 for FP32, while axis1 FP16/BF16 NV is unsupported by PTOAS. Tensor calls materialize GM data and MX-layout scales; tile calls stay on-chip. GM-staged FP8/FP4 results can feed `tensor.matmul_mx`; FP4 tile results require explicit cross-core staging and supported Mat→Left/Right placement before tile matmul (see [FP4](../../dev/fp4.md)). |
| `quant_mx_raw` | `pl.tile.` (t) | Direct Ascend950 TQUANT with explicit max/scaling workspaces. Returns native FP4E2M1X2 or INT8 data and raw UINT8 exponent codes, without blocked MX scale packing. Axis1 accepts any positive row count and K divisible by 32 (64 for native FP4); source valid rows may be smaller than physical rows. Axis0 consumes source orientation directly and groups 32 valid rows; `interleave=True` interleaves exponent pairs for FP16/BF16 with rows divisible by 64. The instruction indexes write-only workspace storage from the source tile. PTOAS v0.79 additionally rounds flat axis1 scaling capacity to 128 B16 or 64 FP32 elements. |
| `dequant` | `pl.tile.` (t) | Ascend910 and Ascend950 row-wise dequantization of signed INT8/INT16 to FP32 with one FP32 scale and offset per valid row. |
| `tmov_x2zz` | `pl.` (t) | Ascend950 exponent X-to-ZZ layout conversion (UINT8). Workspace `tmp` is write-only; axis1 needs `dst_rows`/`dst_cols` for ZZ `[M,G]` over flat TQUANT exp, and accepts either that flat `[1, M*G]` source or a shaped `[M,G]` one — a shaped multi-row source must be compact (physical column stride equal to its valid column count). Either form needs physical capacity for `align16(M)*G` bytes because the row padding is zeroed in place, so a shaped source for `M=17` is physically `[32,G]` with valid `[17,G]`. Typically used via `quant_mx` lowering rather than directly |

## Linear algebra

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`matmul`][pypto.language.matmul] | `pl.` | Matrix multiply; `a_trans=` / `b_trans=` transpose an operand in place of a DN annotation. Operand dtypes must pair: INT8, FP16, BF16 or FP32 with itself, plus any FP8 (E4M3FN / E5M2, **either order**) or HF8 pair on Ascend950, which always produces FP32 |
| [`matmul_acc`][pypto.language.matmul_acc] | `pl.` | Multiply-accumulate into an existing `Acc` tile. Same operand pairs as `matmul`; the accumulator carries the FP32 / INT32 result dtype |
| [`matmul_bias`][pypto.language.tile.matmul_bias] | `pl.` (t) | Multiply with a bias operand. Same operand pairs as `matmul`; the bias matches the accumulator dtype |
| [`batch_matmul`][pypto.language.batch_matmul] | `pl.` (t) | Batched multiply, **tile operands only**. For tensors call `pl.matmul` — rank > 2 dispatches to `tile.batch_matmul` during lowering |
| [`gemv`][pypto.language.tile.gemv] [`gemv_acc`][pypto.language.tile.gemv_acc] [`gemv_bias`][pypto.language.tile.gemv_bias] | `pl.` (t) | Matrix-vector forms, `M == 1`. Same operand pairs as `matmul` (including the FP8 / HF8 pairs on Ascend950); the result, accumulator and bias are FP32 / INT32 |
| [`matmul_mx`][pypto.language.matmul_mx] [`matmul_mx_acc`][pypto.language.tile.matmul_mx_acc] [`matmul_mx_bias`][pypto.language.tile.matmul_mx_bias] | `pl.` (T/t) | A5 MX block-scale multiply. Tensor `matmul_mx` uses oriented 2D data/scale tensors and returns FP32. Tensor accepts all four FP8E4M3FN/FP8E5M2 pairs and packed FP4 pairs (E2M1/E1M2, including mixed formats). Packed ND/DN tensor shapes count byte carriers, while scales and output use logical dimensions. The Tile API supports all four FP8E4M3FN/FP8E5M2 pairs and packed FP4 pairs, including the Tile-only `_acc` and `_bias` forms |
| [`gemv_mx`][pypto.language.tile.gemv_mx] [`gemv_mx_acc`][pypto.language.tile.gemv_mx_acc] [`gemv_mx_bias`][pypto.language.tile.gemv_mx_bias] | `pl.` (t) | A5 one-row MX block-scale multiply with FP8 pairs or packed FP4 pairs. Use `MX_A_ND` scales for the left vector. Mat-to-Left staging uses whole 512-byte blocks. Native FP4 accepts static K and N tails. The FP32 accumulator has 16 physical rows and one valid row. The GEMV and GEMM MX tile variants accept `acc_phase=pl.AccPhase.Partial` or `Final`; consume a Final result with `pl.store(..., st_phase=pl.STPhase.Final)` |

`pl.tile.matmul`, `pl.tile.matmul_acc`, and the GEMV family accept producer
phases through `acc_phase=pl.AccPhase`. `Unspecified` is the default and keeps
the existing behavior. Use `Partial` for intermediate K chunks and pair the
last producer's `Final` with a store using `pl.STPhase.Final`:

Here `lhs0`, `rhs0`, `lhs1`, and `rhs1` are preloaded tiles, and `output` is the
destination tensor.

```python
partial = pl.tile.matmul(lhs0, rhs0, acc_phase=pl.AccPhase.Partial)
final = pl.tile.matmul_acc(partial, lhs1, rhs1, acc_phase=pl.AccPhase.Final)
pl.store(final, [0, 0], output, st_phase=pl.STPhase.Final)
```

For Matmul, `acc_phase` is keyword-only; `matmul_acc` retains its existing
`init_cond` position and both options can be used together. A final result
must be drained exactly once in the same straight-line region. Before that
store, only a plain SSA alias may forward it; other operations may not consume it. Put the entire pair inside a branch or loop body when
execution is conditional or repeated. Automatic K tiling assigns `Final` only
to the last physical K block. Selecting phases does not remove the compiler's
other synchronization or imply a performance improvement.

## Gather, scatter, sort

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`gather`][pypto.language.tensor.gather] [`gather_row`][pypto.language.tensor.gather_row] | `pl.` | Gather by index |
| [`paged_gather`][pypto.language.tensor.paged_gather] | `pl.` | Gather across a paged layout |
| [`gatherb`][pypto.language.tile.gatherb] | `pl.` (t) | Gather 32-byte blocks by UINT32 byte offset; one offset column expands to `32 / sizeof(output_dtype)` elements |
| [`mgather`][pypto.language.tile.mgather] | `pl.` (t) | Gather rows from a DDR tensor by index tile, with `coalesce=` and `gather_oob=` policies |
| [`scatter`][pypto.language.tensor.scatter] [`scatter_update`][pypto.language.tensor.scatter_update] | `pl.` | Scatter by index; update in place |
| [`mscatter`][pypto.language.tile.mscatter] | `pl.` (t) | Masked scatter |
| [`sort32`][pypto.language.tensor.sort32] [`mrgsort`][pypto.language.tensor.mrgsort] | `pl.` | Sort a 32-element group; merge sorted runs |
| [`vbitsort`][pypto.language.tile.vbitsort] | `pl.tile.` | Sort a runtime number of complete 32-element groups on A5 |
| [`vmrgsort4`][pypto.language.tile.vmrgsort4] | `pl.tile.` | Merge sorted runs on A5 with packed runtime controls |

### Native A5 sort controls

Use these operations in a standalone AIV kernel compiled with PTOAS v0.80's
VPTO backend. PyPTO selects VPTO when either operation is present. The
resulting object uses the native PTOAS ABI. PyPTO orchestration currently
requires the EmitC device-call ABI.

`pl.tile.vbitsort(values, indices, repeat_times)` reads exactly
`32 * repeat_times` valid elements from each single-row input. Values are
FP16 or FP32 and indices are UINT32. Each group produces 32 descending
value/index pairs. Each pair occupies 8 bytes, or four FP16 elements or two
FP32 elements. The hardware repeat count is 1–255 per instruction. Pad a
partial group before calling, or use `pl.sort32` for tile-managed tails.

`pl.tile.vmrgsort4` takes four single-row, row-major FP16 or FP32 Vec tile
views of the same dtype. Align source view addresses to 8 bytes. Pass the
first tile again in positions for disabled channels.

| Argument | Encoding |
| -------- | -------- |
| `count` | Four unsigned 16-bit lengths in 8-byte pairs. Channel `i` starts at bit `16 * i`. |
| `config` | Repeat count (1–255) in bits 0–7, channel mask (`0x3`, `0x7`, or `0xf`) in bits 8–11, stop on input exhaustion in bit 12. Set higher bits to zero. |
| `out_cols` | Static physical capacity in FP16 or FP32 elements. Reserve space for all enabled runs across all repeats. |
| `valid_cols` | Pair-aligned output prefix that the caller guarantees is written, in the same units as `out_cols`. |
| `offsets` | Four optional scalar source offsets in storage elements, defaulting to zero. Align each offset to a pair. |

For example, merge two FP32 runs of 32 pairs each in one instruction.

```python
merged = pl.tile.vmrgsort4(
    run0, run1, run0, run0, 32 | (32 << 16), 1 | (0x3 << 8),
    128, out_cols=128,
)
```

You can supply `count` and `config` as runtime 64-bit scalars and
`valid_cols` as an integer scalar. To merge from a shared backing tile,
pass it for every source and supply a tuple such as
`(0, stride, 2 * stride, 3 * stride)` for `offsets`. The offsets form
UB addresses directly. With multiple repeats, the source
addresses must describe the starts of runs in consecutive merge groups
in UB. Each source view must cover every run read through its channel,
including later repeats. Keep runtime lengths and offsets within these
views and the destination capacity. In exhausted mode the instruction can stop
before writing the full destination. Set `valid_cols` to a guaranteed
prefix. The operation exposes no per-channel consumed counts.

## Block identity

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`get_block_idx`][pypto.language.tensor.get_block_idx] | `pl.` | This block's index under `pl.spmd` |
| [`get_block_num`][pypto.language.tensor.get_block_num] | `pl.` | The block count |
| [`get_subblock_idx`][pypto.language.tensor.get_subblock_idx] | `pl.` | The AIV lane index under `pl.split_aiv` |

## Cross-core transfer

The mixed-kernel surface — AIC and AIV cooperating inside one InCore function.

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`tpush_to_aiv`][pypto.language.system.tpush_to_aiv] [`tpush_to_aic`][pypto.language.system.tpush_to_aic] | `pl.` | Push a tile to the peer core |
| [`tpop_from_aic`][pypto.language.system.tpop_from_aic] [`tpop_from_aiv`][pypto.language.system.tpop_from_aiv] | `pl.` | Pop a tile pushed by the peer |
| [`tfree_to_aic`][pypto.language.system.tfree_to_aic] [`tfree_to_aiv`][pypto.language.system.tfree_to_aiv] | `pl.` | Release a popped slot back to the producer |
| [`aic_initialize_pipe`][pypto.language.system.aic_initialize_pipe] [`aiv_initialize_pipe`][pypto.language.system.aiv_initialize_pipe] | `pl.` | Set up the cross-core pipe |
| `set_quant_scalar` `set_quant_vector` | `pl.` / `pl.system.` | Set FP32 scalar / packed 64-bit vector Fixpipe controls |
| [`aiv_shard`][pypto.language.tile.aiv_shard] [`aic_gather`][pypto.language.tile.aic_gather] | `pl.` | Shard across AIV lanes / gather back on AIC |
| `AUTO` | `pl.` | Sentinel for compiler-chosen pipe parameters |

Push and pop must be **paired**, and each pop must be matched by a `tfree`. The tutorial covering this is
[Mixed kernels](../tutorials/03-mixed-kernel.md); the machine-level mechanics are in
[TPUSH/TPOP](../../reference/pto-isa/01-tpush_tpop.md) and
[ExpandMixedKernel](../../dev/passes/26-expand_mixed_kernel.md).

## Tasks and dependencies

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| [`submit`][pypto.language.submit] [`spmd_submit`][pypto.language.spmd_submit] | `pl.` | Dispatch a kernel and capture its producer TaskId |
| `deps=` | `pl.at`, captured inline `pl.spmd` | Add strict TaskId dependencies; deferred waiters use this same dependency path |
| [`no_dep`][pypto.language.tensor.no_dep] | `pl.` | Exclude one argument of one task from dependency tracking |
| [`dump_tag`][pypto.language.tensor.dump_tag] | `pl.` | Mark a tensor for selective dump |

See [Scopes and Placement](../language/04-scopes.md).

## Arrays

| Operator | Reach | What it does |
| -------- | ----- | ------------ |
| `array.create` | `pl.array.` | Allocate |
| `array.get_element` | `pl.array.` | Read; also written `arr[i]` |
| `array.update_element` | `pl.array.` | Functional update; also written `arr[i] = v` |

## Distributed

`pypto.language.distributed` (conventionally `pld`) carries the collectives and remote
primitives. Full reference at [Distributed Programming](../distributed/index.md);
tutorial at [distributed/00-model.md](../distributed/00-model.md).

### Capability Matrix

| Operation | API | Modes | ReduceOp | Atomic | Supported dtypes | Notes |
| --------- | --- | ----- | -------- | ------ | ---------------- | ----- |
| AllReduce | [`pld.tensor.allreduce`][pypto.language.distributed.op.tensor_ops.allreduce] | `mesh` (InCore + HOST), `ring` (InCore + HOST) | `Sum`, `Max`, `Min`, `Prod` (mesh); `Sum` only (HOST ring) | — | FP16, FP32 (mesh; hard compile-time check); HOST ring: FP32 only (4-byte) | Mesh: O(N) remote traffic per step. Ring: O(N/P) remote traffic per step, 2(P-1) steps. |
| AllGather | [`pld.tensor.allgather`][pypto.language.distributed.op.tensor_ops.allgather] | — | — | — | FP32 only (HOST builtin); any GM dtype (InCore) | Push-based. Input and target must be different buffers. |
| ReduceScatter | [`pld.tensor.reduce_scatter`][pypto.language.distributed.op.tensor_ops.reduce_scatter] | — | `Sum`, `Max`, `Min`, `Prod` (InCore); `Sum` only (HOST builtin) | — | FP32 only (HOST builtin); any GM dtype (InCore) | Every rank stages all NR chunks before the call. |
| Broadcast | [`pld.tensor.broadcast`][pypto.language.distributed.op.tensor_ops.broadcast] | — | — | — | FP32 only (HOST builtin); any GM dtype (InCore) | Root stages data before the call. |
| All-to-All | [`pld.tensor.all_to_all`][pypto.language.distributed.op.tensor_ops.all_to_all] | — | — | — | FP32 only (HOST builtin); any GM dtype (InCore) | Personalized exchange. Input and target must be different buffers. |
| All-to-All-V | [`pld.tensor.all_to_all_v`][pypto.language.distributed.op.tensor_ops.all_to_all_v] | — | — | — | FP32, INT8 (HOST/CHIP builtin); no FP32/INT8 allowlist on the InCore composite (matching input/target dtype required; built from [`pld.tile.put`][pypto.language.distributed.op.tile_ops.put]) | Variable-size personalized exchange (`MPI_Alltoallv`). `send_counts`/`recv_counts` are runtime row counts exchanged via a two-round credit barrier; window-as-result (no built-in read-back). |
| Indexed All-to-All-V | [`pld.tensor.indexed_all_to_all_v`][pypto.language.distributed.op.tensor_ops.indexed_all_to_all_v] | — | — | — | FP32, INT8 (A5 URMA, L2 only — HOST and InCore unsupported) | Reads `input[Nmax,H]` rows through an INT32 `index[P,C]`; no packed send buffer. `core_num` is an exact launch width. |
| Barrier | [`pld.tensor.barrier`][pypto.language.distributed.op.tensor_ops.barrier] | — | — | — | — | Signal is INT32, single-shot per call. |
| Put | [`pld.tensor.put`][pypto.language.distributed.op.tensor_ops.put] | — | — | `None_` / `Add` | All GM dtypes | `dst` must be window-bound. Supports chunked + pipelined staging. |
| Get | [`pld.tensor.get`][pypto.language.distributed.op.tensor_ops.get] | — | — | — | All GM dtypes | `src` must be window-bound. Supports chunked + pipelined staging. |
| Notify | [`pld.system.notify`][pypto.language.distributed.op.system_ops.notify] | `AtomicAdd` / `Set` | — | — | — | Side-effect-only signal deposit. |
| Wait | [`pld.system.wait`][pypto.language.distributed.op.system_ops.wait] | `Eq` / `Ge` | — | — | — | Side-effect-only signal block. |
| Deferred Wait | [`pld.system.defer_wait`][pypto.language.distributed.op.system_ops.defer_wait] | `Ge` only | — | — | INT32 signal | Register a monotonic counter condition without spinning the AIV; Simpler keeps the ordinary waiter TaskId incomplete and later work uses ordinary `deps=[wait_tid]`. |
| Async GET | `pld.tile.get_async` | `cqe_policy`, `submit_mode`, `batch_size` | — | — | Dense GM | A5 single-peer Scatter GET with in-kernel wait or task completion. |
| Remote Load | [`pld.tile.remote_load`][pypto.language.distributed.op.tile_ops.remote_load] | — | — | — | Any (tile) | Tile-level cross-rank load. |
| Remote Store (tile) | [`pld.tile.remote_store`][pypto.language.distributed.op.tile_ops.remote_store] | — | — | `None_` / `Add` | Any (tile) for `None_`; `Add` requires an `fp32`/`bf16`/`fp16`/`int32`/`int16`/`int8` destination (`bf16` needs Ascend910 A2/A3) | Tile-level cross-rank store. |
| Remote Store (tensor) | [`pld.tensor.remote_store`][pypto.language.distributed.op.tensor_ops.remote_store] | — | — | `None_` / `Add` | All GM dtypes; `Add` requires an `fp32`/`bf16`/`fp16`/`int32`/`int16`/`int8` destination (`bf16` needs Ascend910 A2/A3) | Pushes a *computed* tensor-level value cross-rank; lowers 1:1 to [`pld.tile.remote_store`][pypto.language.distributed.op.tile_ops.remote_store], so no GM round-trip in between. |

## Worked examples

One runnable file per family, for when the table entry is not enough:

| Family | Example |
| ------ | ------- |
| Elementwise arithmetic | `examples/basics/02_elementwise.py` |
| Scalar operands | `examples/basics/03_scalar_ops.py` |
| Activations | `examples/basics/04_activation.py` |
| Matmul | `examples/basics/05_matmul.py` |
| Concatenation / assemble | `examples/basics/06_concat.py`, `examples/kernels/05_assemble.py` |
| Reductions | `examples/kernels/02_softmax.py`, `examples/kernels/03_normalization.py` |
| Cross-core transfer | `examples/kernels/09_mixed_kernel.py` |
| Tasks and dependencies | `examples/orchestration/01_task_graph.py` |

## See Also

- [Choosing a Namespace](00-dispatch.md) — which of these spellings to use.
- [IR Operators](../../dev/ir/05-operators.md) — the registry behind these names.
- [PTOAS Operator Status](../../dev/ptoas-op-status.md) — per-backend support.
