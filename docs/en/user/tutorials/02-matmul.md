# Tiled Matmul

> **Legacy Python API examples:** `platform=` calls on this page are retained for
> compatibility. They emit `DeprecationWarning`; new code should use
> `backend_type` and `execution_mode`. See the [target mapping](../../dev/08-entry-points.md#legacy-platform-examples).

The first operator that runs on the cube unit, and the first whose K axis does not fit.

> **Prerequisites:** [Your first operator](00-elementwise.md).
> **Companion files:** `examples/kernels/04_matmul_acc.py`,
> `examples/kernels/07_split_k.py`, `examples/kernels/08_auto_tile_matmul.py`.

## What you are building

`C = A @ B` where the K axis is larger than one tile, so the product has to be accumulated
across several steps. Then one variant that trades determinism for parallelism.

## Step 1: a matmul that fits

```python
import pypto.language as pl
import torch
from pypto.runtime import RunConfig

@pl.jit
def matmul_small(
    a: pl.Tensor[[128, 128], pl.FP16],
    b: pl.Tensor[[128, 128], pl.FP16],
    c: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="matmul"):
        c[:] = pl.matmul(a, b, out_dtype=pl.FP32)
    return c

torch.manual_seed(0)
a = torch.randn(128, 128, dtype=torch.float16)
b = torch.randn(128, 128, dtype=torch.float16)
c = torch.zeros(128, 128, dtype=torch.float32)
compiled = matmul_small.compile(a, b, c, config=RunConfig(platform="a2a3sim"))
compiled(a, b, c, config=RunConfig(platform="a2a3sim"))
assert torch.allclose(c, a.float() @ b.float(), rtol=1e-2, atol=1e-2)
```

Two details that are not stylistic:

**`out_dtype=pl.FP32` with FP16 inputs.** The cube unit multiplies in the input precision
and accumulates in FP32. Asking for an FP16 accumulator loses precision for nothing —
accumulate wide, cast at the end if you must.

**The tolerance is `1e-2`, not `1e-5`.** FP16 inputs carry ~3 decimal digits. Comparing a
FP16 matmul against a FP32 torch reference at `1e-5` fails on correct code; picking the
tolerance to match the input precision is part of writing the test.

## Step 2: the K axis does not fit

`A[128, 512] @ B[512, 128]` cannot stage all of K at once. Split K into blocks, and
accumulate: the first block produces the accumulator, the rest add into it.

```python
K_CHUNK = 128

@pl.jit
def matmul_k_blocked(
    a: pl.Tensor[[128, 512], pl.FP16],
    b: pl.Tensor[[512, 128], pl.FP16],
    c: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="k_blocked"):
        acc = pl.matmul(a[:, 0:K_CHUNK], b[0:K_CHUNK, :], out_dtype=pl.FP32)
        for k in pl.range(1, 512 // K_CHUNK):
            k0 = k * K_CHUNK
            acc = pl.matmul_acc(acc, a[:, k0 : k0 + K_CHUNK], b[k0 : k0 + K_CHUNK, :])
        c[:] = acc
    return c
```

`pl.matmul` **creates** an accumulator; `pl.matmul_acc` **adds into** one. The asymmetry is
why the loop starts at 1 — the zeroth block has nothing to add into yet. Writing
`pl.matmul_acc` for every block, over an accumulator you allocated separately, also works
and costs one extra initialisation.

The accumulator stays on-chip across the whole loop. Only the final store touches
DDR — which is the point of blocking K rather than storing each partial product.

## Step 3: when the compiler does it for you

`AutoTileMatmulL0` re-tiles a matmul that does not fit the cube's L0 buffers, choosing the
M/N/K blocking itself. That is why step 1 worked without you naming a single tile: the
shapes were handed to `pl.matmul` whole and the pass sorted out the staging.

The consequence worth knowing: **a `pl.matmul` on tensor-level operands is not one
instruction.** It is a loop nest the compiler wrote. When you block K by hand as in step 2,
you are overriding that choice for the K axis and leaving M/N to the pass.
`examples/kernels/08_auto_tile_matmul.py` walks the cases where the automatic choice
differs from the obvious one.

## Step 4: split-K, and what it costs

Blocking K keeps one core busy across every block. **Split-K** gives each core its own
slice of K and has them accumulate into the same output with an atomic add:

```python
KS = K // SPLITS                       # each core's slice of K

with pl.at(level=pl.Level.CORE_GROUP, name_hint="zero_init"):
    c[:] = pl.full([M, N], dtype=pl.FP32, value=0.0)
for ks in pl.parallel(SPLITS):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="split_k"):
        k0 = ks * KS
        partial = pl.matmul(a[:, k0 : k0 + KS], b[k0 : k0 + KS, :], out_dtype=pl.FP32)
        c = pl.assemble(c, partial, [0, 0], atomic=pl.AtomicType.Add)
```

Fragment — `M`, `N`, `K` and `SPLITS` come from the enclosing function; the runnable
version is `examples/kernels/07_split_k.py`. Note that unlike step 2, every core writes
the *whole* `[M, N]` output — it is K that is divided, not the output.

| Aspect | Cost |
| ------ | ---- |
| Zero-init | The output must be zeroed first; atomic add has no "first writer" |
| Determinism | **Accumulation order across cores is not fixed**, so repeated runs may differ in the last bits |
| When it pays | K is large and M/N are too small to fill the cores on their own |

That second row is the one to weigh. If a downstream test compares bitwise, or you are
chasing a numerical discrepancy, split-K makes the answer a moving target. Use it when the
parallelism is worth more than reproducibility.

## Matrix precision and block scaling (A5)

For ordinary FP8 multiplication, call `pl.matmul(a, b)` with E4M3FN or E5M2
chosen independently for each input. For rank-2 FP32 inputs, set
`tf32_mode="round_even"` or `"round_away"` to round inputs to HF32 with ties
to even or away from zero respectively. Accumulation stays FP32.

When 32 elements along K share a scale, use `pl.mx.matmul_mx(a, sa, b, sb)`.
Each data operand is followed by its FP8E8M0 scales. For M=64, K=128 and
N=256 the logical dimensions are as follows.

| Argument | Logical shapes | Meaning |
| -------- | -------------- | ------- |
| `a`, `sa` | `[64, 128]`, `[64, 4]` | Four groups per row |
| `b`, `sb` | `[128, 256]`, `[4, 256]` | Four groups per column |
| Result | `[64, 256]` | FP32 accumulation |

`pl.mx.quant_mx(src, group_axis=1)` returns the left operand and scales.
For the right operand, pass a source of shape `[N, K]` (here `[256, 128]`)
to `pl.mx.quant_mx(src, group_axis=0)` for logical B of shape `[128, 256]`.
Tensor calls materialize results
in GM. Tile calls can feed Cube on chip. The table gives logical matmul
dimensions. See [data types](../language/00-types.md) for packed FP4
byte counts and scale layouts and the [quantized matmul examples](../../../../tests/st/runtime/ops/test_quantized_matmul_mx.py)
for input layouts when quantizing either side.

To quantize FP32 results per row, use `pl.quant(src, scale)` for INT8 or
`pl.quant(src, scale, offset)` for UINT8. Each row is scaled, optionally
shifted, rounded to nearest with ties to even and saturated to the output range.

### MX Quantization (A5)

`pl.mx.quant_mx` returns data and scales ready for MX computation. To manage
exponent layout explicitly, use
`pl.tile.quant_mx_raw(src, max_workspace, scaling_workspace, group_axis=...)`.
It returns data carriers and UINT8 exponents. Both workspaces use the source
dtype for group maxima and scaling respectively. Size them for the group count,
physical pitch and unrolling as specified in the [Tile API](../../api/tile.md).

For contiguous left exponents, use
`pl.mx.tmov_x2zz(src, tmp, group_axis=1, dst_rows=M, dst_cols=G)` to form ZZ
layout with `G=K/32`. Allow space in the source for M rounded up to 16 rows.
Conversion zeros the row padding in place. Reserve at least
`64 + ceil(M/16) * G` bytes separately for `tmp`.
[Scale layouts](../language/00-types.md#mx-scale-layouts-a5) · [MX quantization tests](../../../../tests/st/runtime/ops/test_quant_mx_extended.py)

### MX Matmul (A5)

Load both operands and their scales into Mat using the layouts above. Pass all four
tiles to `pl.tile.matmul_mx` for automatic placement or control the moves explicitly as follows.

```python
lhs = pl.move(lhs_mat, target_memory=pl.Mem.Left)
rhs = pl.move(rhs_mat, target_memory=pl.Mem.Right)
sa = pl.move(sa_mat, target_memory=pl.Mem.LeftScale)
sb = pl.move(sb_mat, target_memory=pl.Mem.RightScale)
acc = pl.tile.matmul_mx(lhs, sa, rhs, sb)
```

The compiler pairs LeftScale with the Left address and RightScale with Right.
For a scale subtile extracted from a larger Mat panel with `pl.tile.extract`,
it can bind the destination before writing the scales. Even when scale values
are loop invariant, reuse requires the scale slot for the current data address
to retain those values. [Binding rules](../../dev/passes/23-insert_mx_scale_addr.md) · [Explicit moves](../../../../tests/st/runtime/cross_core/test_w2_fp4_nz_mx_scale.py)

| Stage | Call | Additional input |
| ----- | ---- | ---------------- |
| First chunk with bias | `pl.tile.matmul_mx_bias(lhs, sa, rhs, sb, bias)` | Move the FP32 `[1,N]` bias from Mat into `pl.Mem.Bias` |
| Subsequent K chunks | `pl.tile.matmul_mx_acc(acc, lhs, sa, rhs, sb)` | Pass the previous Acc and this chunk's data and scales. Apply bias once. |

Splitting K=128 into two chunks of 64 selects two consecutive scale groups per
chunk. To mark phases explicitly, pass `acc_phase=pl.AccPhase.Partial` on the
first chunk and `acc_phase=pl.AccPhase.Final` on the last. In the same straight-line
region, pass that exact final Acc to
`pl.store(acc, [0, 0], out, st_phase=pl.STPhase.Final)` to check and clear the unit flag.
Ordinary `matmul_bias` and
`matmul_acc` omit both MX scales. Match the bias dtype to the accumulator.
For a single row, use `pl.mx.gemv_mx`, `gemv_mx_bias` or `gemv_mx_acc`.

## FixPipe (A5)

Consider an FP32 Acc written to INT8 GM. For a shared coefficient, pass a
scalar as `pre_quant` to `pl.tile.store`. For per-column scaling, prepare a
`[1,N]` INT64 or UINT64 control table for N source columns. N must be a multiple of 16 from 16 to 512. Store the FP32
coefficient's bit pattern in the low 32 bits of each word and set bit 46
for INT8 output. Load the table from GM into Mat, call
`pl.tile.move(words_mat, pl.Mem.Scaling)`, then pass the resulting tile as
`pre_quant`. With `pre_relu=True`, ReLU precedes scaling.

See `_make_vector_scale_gm_words` in the [writeback tests](../../../../tests/st/runtime/ops/test_fixpipe_epilogue.py)
for packing. FixPipe consumes Scaling on writeback. Matrix multiplication
reads LeftScale and RightScale on input.

## Edge Cases

| Symptom | Likely cause | Fix |
| ------- | ------------ | --- |
| **`allclose` fails at `1e-5` on FP16 inputs** | Tolerance tighter than the input precision | Compare at `1e-2`; keep the accumulator FP32 |
| **Results drift between identical runs** | Split-K's atomic accumulation order is not fixed | Expected — use K-blocking if you need determinism |
| **Split-K output is too large by roughly a factor** | The output was not zeroed before the atomic loop | Zero-init in its own scope first |
| **Accumulator dtype rejected** | `matmul_acc` requires the accumulator's dtype | Create it with `pl.matmul(..., out_dtype=pl.FP32)` |
| **`out_dtype=pl.FP32` rejected on INT8 inputs** | Integer operands accumulate in INT32, and the cube writeback narrows only FP32 -> FP16/BF16 — an integer accumulator reaching a float dtype is a dequantization, and its scale has nowhere to live in the call | Ask for `out_dtype=pl.INT32`, then `pl.cast(result, pl.FP32)` in the vector unit |

## Before and after this page

| Example | Where it sits |
| ------- | ------------- |
| `examples/basics/05_matmul.py` | One 64x64 matmul in one shot — the cube with nothing else going on |
| `examples/kernels/04_matmul_acc.py` | K-dimension tiling with an accumulator |
| `examples/kernels/07_split_k.py` | The split-K form this page ends on |
| `examples/kernels/08_auto_tile_matmul.py` | Handing the L0 tiling decision to the compiler |

## Next

[Mixed kernels](03-mixed-kernel.md) — everything so far used the cube *or* the vector
units. Now both, at once.
