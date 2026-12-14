# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Runtime tests for NZ matmul operand loads and FP32 Acc writeback.

``pl.NZ`` is an *assertion about the bytes already in GM* — that they are in
pto-isa's NZ fractal order — not a request to convert anything. So the host has
to produce those bytes (``_pack_nz``) and the golden has to read them back
logically (``_unpack_nz``). The DSL keeps the logical ``[N, K]`` shape and
logical slicing throughout; ``BlockNzTensorViews`` supplies the physical rank-5
description the backend needs.

What this guards is that the weight's ``TLOAD`` is NZ->NZ rather than ND->NZ,
so no online fractal conversion runs on the weight load.

The writeback cases additionally exercise Acc->NZ on A2/A3. Their FP32 output
uses C0=8, independently of the FP16 operand's C0=16. Nonzero column windows
and independent SPMD batch panels leave sentinel regions around every write;
the comparison checks the entire allocation's physical bytes, including those
untouched guards. Each store covers the parent matrix's complete row axis,
as required by the currently supported PTO-ISA NZ store stride contract.

Four kernels cover the three coordinate axes the pass has to map, because a
whole-tensor load leaves every offset zero and so exercises none of them:

| Kernel | Weight window | Offset under test |
| ------ | ------------- | ----------------- |
| ``nz_matmul`` | all of ``[N, K]`` | none — the baseline |
| ``nz_matmul_n_sliced`` | two ``[N/2, K]`` halves | row fractal, ``n0 // 16`` |
| ``nz_matmul_k_sliced`` | ``[N, K/2]`` upper half | C0 column block, ``k0 // c0`` |
| ``nz_matmul_layer_sliced`` | one layer of ``[LAYERS, N, K]`` | batch, through a ``pl.slice`` |

Inputs are small integers so the FP32 accumulation is exact and the comparison
runs at ``rtol=atol=0``: a mis-addressed fractal reads entirely different
elements, which must not be able to hide under a numeric tolerance.

Requires PTOAS >= 0.61, the first release that treats an explicit ``layout=nz``
annotation on ``pto.make_tensor_view`` as authoritative instead of re-inferring
it structurally (see ``docs/en/dev/passes/17-block_nz_tensor_views.md``).
"""

import pypto.language as pl
import pytest
import torch
from harness import st

M, K, N = 64, 256, 128
N_TILE = N // 2
K_TILE = K // 2
LAYERS, LAYER = 3, 2
STORE_M, STORE_K, STORE_N = 64, 64, 16
STORE_COLUMNS = 64
STORE_PANELS = 2
STORE_GUARDED_PANELS = STORE_PANELS + 2
AUTO_STORE_N, AUTO_STORE_K = 2048, 16
AUTO_STORE_SPLIT_K, AUTO_STORE_K_TILE = 128, 32
AUTO_STORE_PARENT_N = AUTO_STORE_N + 32
AUTO_STORE_STATIONARY_M, AUTO_STORE_STATIONARY_N = 2048, 32

# One 32-byte C0 line and a 16-row fractal are the two constants that define
# pto-isa's NZ blocking; `c0` is the number of *elements* in that line, so it
# follows from the dtype width.
_C0_BYTES = 32
_FRACTAL_ROWS = 16


def _c0_elems(dtype: torch.dtype) -> int:
    """Number of elements in one 32-byte C0 line for *dtype*."""
    return _C0_BYTES // dtype.itemsize


def _pack_nz(logical: torch.Tensor) -> torch.Tensor:
    """Reorder a logical row-major ``[R, C]`` matrix into NZ fractal order.

    NZ is "column blocks outside, row fractals inside": ``c0`` contiguous
    elements form one C0 line, 16 rows form one ``16 x c0`` fractal, ``R/16``
    fractals walk down the row axis, and ``C/c0`` steps between column blocks —
    the blocked shape ``[C/c0, R/16, 16, c0]`` that ``BlockNzTensorViews`` gives
    the GM view.

    The result is reshaped back to ``[R, C]`` so the buffer the harness
    allocates matches the *logical* shape the kernel is annotated with. Only the
    byte order differs; the element count is identical.
    """
    rows, cols = logical.shape
    c0 = _c0_elems(logical.dtype)
    assert rows % _FRACTAL_ROWS == 0, f"NZ needs {_FRACTAL_ROWS}-row fractals, got {rows} rows"
    assert cols % c0 == 0, f"NZ needs whole C0 lines of {c0} elements, got {cols} cols"
    return (
        logical.reshape(rows // _FRACTAL_ROWS, _FRACTAL_ROWS, cols // c0, c0)
        .permute(2, 0, 1, 3)
        .contiguous()
        .reshape(rows, cols)
    )


def _unpack_nz(packed: torch.Tensor) -> torch.Tensor:
    """Restore NZ-ordered bytes to the logical row-major ``[R, C]`` matrix."""
    rows, cols = packed.shape
    c0 = _c0_elems(packed.dtype)
    return (
        packed.reshape(cols // c0, rows // _FRACTAL_ROWS, _FRACTAL_ROWS, c0)
        .permute(1, 2, 0, 3)
        .contiguous()
        .reshape(rows, cols)
    )


# ============================================================================
# Kernels
#
# `target_memory=pl.Mem.Mat` is required on an NZ load, not merely preferred:
# NZ->NZ is the cube operand path, and BlockNzTensorViews rejects any other
# target rather than mis-addressing the tensor.
# ============================================================================


@pl.jit.incore
def _nz_matmul_kernel(
    x: pl.Tensor[[M, K], pl.FP16],
    w: pl.Tensor[[N, K], pl.FP16, pl.NZ],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """out = x @ w^T, with w read straight out of its NZ fractal layout."""
    xt = pl.load(x, [0, 0], [M, K], target_memory=pl.Mem.Mat)
    wt = pl.load(w, [0, 0], [N, K], target_memory=pl.Mem.Mat)
    return pl.store(pl.matmul(xt, pl.tile.transpose_view(wt)), [0, 0], out)


@pl.jit
def nz_matmul(
    x: pl.Tensor[[M, K], pl.FP16],
    w: pl.Tensor[[N, K], pl.FP16, pl.NZ],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    return _nz_matmul_kernel(x, w, out)


@pl.jit.incore
def _nz_matmul_n_sliced_kernel(
    x: pl.Tensor[[M, K], pl.FP16],
    w: pl.Tensor[[N, K], pl.FP16, pl.NZ],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """The same product, but the weight arrives as two N halves.

    The second load's logical row offset ``N_TILE`` must become the fractal
    offset ``N_TILE // 16``. Drop the division and the load reads 64 fractals
    past where it should; drop the offset and both halves read the same rows —
    either way the right half of ``out`` is wrong while the left half still
    matches, so the two-half shape localises the failure.
    """
    xt = pl.load(x, [0, 0], [M, K], target_memory=pl.Mem.Mat)
    lo = pl.load(w, [0, 0], [N_TILE, K], target_memory=pl.Mem.Mat)
    hi = pl.load(w, [N_TILE, 0], [N_TILE, K], target_memory=pl.Mem.Mat)
    out = pl.store(pl.matmul(xt, pl.tile.transpose_view(lo)), [0, 0], out)
    return pl.store(pl.matmul(xt, pl.tile.transpose_view(hi)), [0, N_TILE], out)


@pl.jit
def nz_matmul_n_sliced(
    x: pl.Tensor[[M, K], pl.FP16],
    w: pl.Tensor[[N, K], pl.FP16, pl.NZ],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    return _nz_matmul_n_sliced_kernel(x, w, out)


@pl.jit.incore
def _nz_matmul_k_sliced_kernel(
    x: pl.Tensor[[M, K], pl.FP16],
    w: pl.Tensor[[N, K], pl.FP16, pl.NZ],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """A partial-K product over the upper half of the reduction axis.

    This is the other offset axis: the logical column offset ``K_TILE`` maps to
    the C0 block offset ``K_TILE // c0``, a different slot of the blocked view
    than the row fractal above.
    """
    xt = pl.load(x, [0, K_TILE], [M, K_TILE], target_memory=pl.Mem.Mat)
    wt = pl.load(w, [0, K_TILE], [N, K_TILE], target_memory=pl.Mem.Mat)
    return pl.store(pl.matmul(xt, pl.tile.transpose_view(wt)), [0, 0], out)


@pl.jit
def nz_matmul_k_sliced(
    x: pl.Tensor[[M, K], pl.FP16],
    w: pl.Tensor[[N, K], pl.FP16, pl.NZ],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    return _nz_matmul_k_sliced_kernel(x, w, out)


@pl.jit.inline(auto_scope=False)
def _nz_matmul_layer_body(
    x: pl.Tensor[[M, K], pl.FP16],
    w_layer: pl.Tensor[[1, N, K], pl.FP16, pl.NZ],
    out: pl.Tensor[[M, N], pl.FP32],
):
    """The same product against one layer's window, written at tensor level.

    A rank-3 window reaches the cube through ``pl.matmul_acc``, not
    ``pl.load`` + ``pl.matmul``: a tile-level load of one would produce a rank-3
    tile, which the matmul rejects at parse time. It is also how the grouped
    expert this feature exists for reads its weight.
    """
    for nb in pl.spmd(N // N_TILE, name_hint="nz_layer_mm"):
        n0 = nb * N_TILE
        acc = pl.create_tensor([1, M, N_TILE], dtype=pl.FP32)
        for k0 in pl.pipeline(0, K, K, stage=2):
            acc = pl.matmul_acc(
                acc,
                x[0:M, k0 : k0 + K],
                w_layer[0:1, n0 : n0 + N_TILE, k0 : k0 + K],
                b_trans=True,
                init_cond=(k0 == 0),
            )
        out[:, n0 : n0 + N_TILE] = pl.reshape(acc, [M, N_TILE])


@pl.jit(auto_scope=False)
def nz_matmul_layer_sliced(
    x: pl.Tensor[[M, K], pl.FP16],
    w: pl.Tensor[[LAYERS, N, K], pl.FP16, pl.NZ],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """A layer-stacked weight, sliced on its leading axis before the matmul.

    This is how a multi-layer model reaches one layer's weight, and it is the
    axis the blocked view can narrow: the slice keeps whole ``[N, K]`` matrices,
    so its bytes stay contiguous. Reading ``LAYER`` rather than layer 0 is what
    makes a dropped batch offset visible — layer 0's product would otherwise
    match by accident.
    """
    w_layer: pl.Tensor[[1, N, K], pl.FP16, pl.NZ] = pl.slice(w, [1, N, K], [LAYER, 0, 0])
    with pl.scope():
        _nz_matmul_layer_body(x, w_layer, out)
    return out


@pl.jit.incore
def _nz_store_acc_kernel(
    x: pl.Tensor[[STORE_M, STORE_K], pl.FP16],
    w: pl.Tensor[[STORE_K, STORE_N], pl.FP16],
    out: pl.Out[pl.Tensor[[STORE_M, STORE_N], pl.FP32, pl.NZ]],
) -> pl.Tensor[[STORE_M, STORE_N], pl.FP32, pl.NZ]:
    xt = pl.load(x, [0, 0], [STORE_M, STORE_K], target_memory=pl.Mem.Mat)
    wt = pl.load(w, [0, 0], [STORE_K, STORE_N], target_memory=pl.Mem.Mat)
    return pl.store(pl.matmul(xt, wt), [0, 0], out)


@pl.jit
def nz_store_acc(
    x: pl.Tensor[[STORE_M, STORE_K], pl.FP16],
    w: pl.Tensor[[STORE_K, STORE_N], pl.FP16],
    out: pl.Out[pl.Tensor[[STORE_M, STORE_N], pl.FP32, pl.NZ]],
) -> pl.Tensor[[STORE_M, STORE_N], pl.FP32, pl.NZ]:
    return _nz_store_acc_kernel(x, w, out)


@pl.jit.incore
def _nz_store_column_panels_kernel(
    x: pl.Tensor[[STORE_M, STORE_K], pl.FP16],
    w: pl.Tensor[[STORE_K, 2 * STORE_N], pl.FP16],
    out: pl.InOut[pl.Tensor[[STORE_M, STORE_COLUMNS], pl.FP32, pl.NZ]],
) -> pl.Tensor[[STORE_M, STORE_COLUMNS], pl.FP32, pl.NZ]:
    """Write two disjoint windows, separated and surrounded by guard columns.

    Eight is one FP32 C0 line: starting there catches a store that uses the
    FP16 operand's C0=16 instead of the destination's declared byte format.
    Each write is still 16 columns wide, as required by Acc NZ writeback.
    """
    xt = pl.load(x, [0, 0], [STORE_M, STORE_K], target_memory=pl.Mem.Mat)
    lo = pl.load(w, [0, 0], [STORE_K, STORE_N], target_memory=pl.Mem.Mat)
    hi = pl.load(w, [0, STORE_N], [STORE_K, STORE_N], target_memory=pl.Mem.Mat)
    out = pl.store(pl.matmul(xt, lo), [0, 8], out)
    return pl.store(pl.matmul(xt, hi), [0, 40], out)


@pl.jit
def nz_store_column_panels(
    x: pl.Tensor[[STORE_M, STORE_K], pl.FP16],
    w: pl.Tensor[[STORE_K, 2 * STORE_N], pl.FP16],
    out: pl.InOut[pl.Tensor[[STORE_M, STORE_COLUMNS], pl.FP32, pl.NZ]],
) -> pl.Tensor[[STORE_M, STORE_COLUMNS], pl.FP32, pl.NZ]:
    return _nz_store_column_panels_kernel(x, w, out)


@pl.jit
def nz_store_narrowed_acc(
    x: pl.Tensor[[64, 64], pl.FP16],
    w: pl.Tensor[[64, 64], pl.FP16],
    out: pl.InOut[pl.Tensor[[32, 64], pl.FP32, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(x, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        b = pl.tile.load(w, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        product = pl.tile.matmul(a, b)
        window = pl.tile.set_validshape(product, 32, 32)
        out = pl.tile.store(window, [0, 8], out)
    return out


@pl.jit
def nz_store_runtime_column_extent(
    x: pl.Tensor[[64, 64], pl.FP16],
    w: pl.Tensor[[64, 64], pl.FP16],
    blocks: pl.Tensor[[1], pl.INT64],
    out: pl.InOut[pl.Tensor[[32, 64], pl.FP32, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(x, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        b = pl.tile.load(w, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        product = pl.tile.matmul(a, b)
        valid_cols = pl.min(pl.max(pl.tensor.read(blocks, [0]), 0), 3) * 16
        window = pl.tile.set_validshape(product, 32, valid_cols)
        out = pl.tile.store(window, [0, 8], out)
    return out


@pl.jit
def nz_store_compact_acc(
    x: pl.Tensor[[64, 64], pl.FP16],
    w: pl.Tensor[[64, 64], pl.FP16],
    out: pl.InOut[pl.Tensor[[32, 64], pl.FP32, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(x, [0, 0], [64, 64], valid_shape=[32, 64], target_memory=pl.Mem.Mat)
        b = pl.tile.load(w, [0, 0], [64, 64], valid_shape=[64, 32], target_memory=pl.Mem.Mat)
        out = pl.tile.store(pl.tile.matmul(a, b), [0, 8], out)
    return out


@pl.jit
def nz_extracted_compact_acc(
    x: pl.Tensor[[64, 64], pl.FP16],
    w: pl.Tensor[[64, 64], pl.FP16],
    out: pl.InOut[pl.Tensor[[32, 64], pl.FP32, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(x, [0, 0], [64, 64], valid_shape=[32, 64], target_memory=pl.Mem.Mat)
        b = pl.tile.load(w, [0, 0], [64, 64], valid_shape=[64, 32], target_memory=pl.Mem.Mat)
        left = pl.tile.extract(a, 0, 0, [64, 64], target_memory=pl.Mem.Left)
        right = pl.tile.extract(b, 0, 0, [64, 64], target_memory=pl.Mem.Right)
        out = pl.tile.store(pl.tile.matmul(left, right), [0, 8], out)
    return out


@pl.jit
def nz_store_batch_panels(
    x: pl.Tensor[[STORE_PANELS * STORE_M, STORE_K], pl.FP16],
    w: pl.Tensor[[STORE_K, STORE_N], pl.FP16],
    out: pl.InOut[pl.Tensor[[STORE_GUARDED_PANELS, STORE_M, STORE_N], pl.FP32, pl.NZ]],
) -> pl.Tensor[[STORE_GUARDED_PANELS, STORE_M, STORE_N], pl.FP32, pl.NZ]:
    """Each SPMD lane owns a whole matrix; the leading/trailing panels guard it.

    Distinct input rows give the lanes distinct results, so dropping the batch
    offset cannot accidentally pass. A single store must carry a batch extent
    of one rather than folding multiple matrices into Acc rows or columns.
    """
    for panel in pl.spmd(STORE_PANELS, name_hint="nz_store_panel"):
        xt = pl.load(x, [panel * STORE_M, 0], [STORE_M, STORE_K], target_memory=pl.Mem.Mat)
        wt = pl.load(w, [0, 0], [STORE_K, STORE_N], target_memory=pl.Mem.Mat)
        pl.store(pl.matmul(xt, wt), [panel + 1, 0, 0], out)
    return out


@pl.jit.incore
def _nz_auto_store_full_k_kernel(
    x: pl.Tensor[[STORE_M, AUTO_STORE_K], pl.FP16],
    w: pl.Tensor[[AUTO_STORE_K, AUTO_STORE_N], pl.FP16],
    out: pl.Out[pl.Tensor[[STORE_M, AUTO_STORE_N], pl.FP32, pl.NZ]],
) -> pl.Tensor[[STORE_M, AUTO_STORE_N], pl.FP32, pl.NZ]:
    """One logical 512 KiB Acc must become several legal full-row stores."""
    xt = pl.load(x, [0, 0], [STORE_M, AUTO_STORE_K], target_memory=pl.Mem.Mat)
    wt = pl.load(w, [0, 0], [AUTO_STORE_K, AUTO_STORE_N], target_memory=pl.Mem.Mat)
    return pl.store(pl.matmul(xt, wt), [0, 0], out)


@pl.jit
def nz_auto_store_full_k(
    x: pl.Tensor[[STORE_M, AUTO_STORE_K], pl.FP16],
    w: pl.Tensor[[AUTO_STORE_K, AUTO_STORE_N], pl.FP16],
    out: pl.Out[pl.Tensor[[STORE_M, AUTO_STORE_N], pl.FP32, pl.NZ]],
) -> pl.Tensor[[STORE_M, AUTO_STORE_N], pl.FP32, pl.NZ]:
    return _nz_auto_store_full_k_kernel(x, w, out)


@pl.jit
def nz_auto_store_guarded_batches(
    x: pl.Tensor[[STORE_PANELS * STORE_M, AUTO_STORE_K], pl.FP16],
    w: pl.Tensor[[AUTO_STORE_K, AUTO_STORE_N], pl.FP16],
    out: pl.InOut[pl.Tensor[[STORE_GUARDED_PANELS, STORE_M, AUTO_STORE_PARENT_N], pl.FP32, pl.NZ]],
) -> pl.Tensor[[STORE_GUARDED_PANELS, STORE_M, AUTO_STORE_PARENT_N], pl.FP32, pl.NZ]:
    """Automatic N tiling composes with batch offsets and a nonzero C0 offset."""
    for panel in pl.spmd(STORE_PANELS, name_hint="nz_auto_store_panel"):
        xt = pl.load(x, [panel * STORE_M, 0], [STORE_M, AUTO_STORE_K], target_memory=pl.Mem.Mat)
        wt = pl.load(w, [0, 0], [AUTO_STORE_K, AUTO_STORE_N], target_memory=pl.Mem.Mat)
        pl.store(pl.matmul(xt, wt), [panel + 1, 0, 8], out)
    return out


@pl.jit
def nz_auto_store_split_k(
    x: pl.Tensor[[STORE_M, AUTO_STORE_SPLIT_K], pl.FP16],
    w: pl.Tensor[[AUTO_STORE_SPLIT_K, AUTO_STORE_N], pl.FP16],
    out: pl.InOut[pl.Tensor[[STORE_M, AUTO_STORE_PARENT_N], pl.FP32, pl.NZ]],
) -> pl.Tensor[[STORE_M, AUTO_STORE_PARENT_N], pl.FP32, pl.NZ]:
    """Each automatically chosen column tile accumulates every source K panel.

    A full 128x2048 weight tile would exceed L1. This explicit K pipeline is
    the canonical create/reduce/store form; the compiler must place its N grid
    outside the reduction rather than write partial sums or retain a 512 KiB Acc.
    """
    for _ in pl.spmd(1, name_hint="nz_auto_store_split_k"):
        initial = pl.tile.create([STORE_M, AUTO_STORE_N], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for ko, (carry,) in pl.pipeline(
            0, AUTO_STORE_SPLIT_K, AUTO_STORE_K_TILE, init_values=(initial,), stage=2
        ):
            xt = pl.load(x, [0, ko], [STORE_M, AUTO_STORE_K_TILE], target_memory=pl.Mem.Mat)
            wt = pl.load(w, [ko, 0], [AUTO_STORE_K_TILE, AUTO_STORE_N], target_memory=pl.Mem.Mat)
            current = pl.tile.matmul_acc(carry, xt, wt, ko == 0)
            acc = pl.yield_(current)
        pl.store(acc, [0, 8], out)
    return out


@pl.jit.incore
def _nz_auto_store_stationary_a_kernel(
    x: pl.Tensor[[AUTO_STORE_STATIONARY_M, AUTO_STORE_K], pl.FP16],
    w: pl.Tensor[[AUTO_STORE_K, AUTO_STORE_STATIONARY_N], pl.FP16],
    out: pl.Out[pl.Tensor[[AUTO_STORE_STATIONARY_M, AUTO_STORE_STATIONARY_N], pl.FP32, pl.NZ]],
) -> pl.Tensor[[AUTO_STORE_STATIONARY_M, AUTO_STORE_STATIONARY_N], pl.FP32, pl.NZ]:
    """Only stationary-A keeps full M: Left fills 64 KiB and each Acc 128 KiB."""
    xt = pl.load(x, [0, 0], [AUTO_STORE_STATIONARY_M, AUTO_STORE_K], target_memory=pl.Mem.Mat)
    wt = pl.load(w, [0, 0], [AUTO_STORE_K, AUTO_STORE_STATIONARY_N], target_memory=pl.Mem.Mat)
    return pl.store(pl.matmul(xt, wt), [0, 0], out)


@pl.jit
def nz_auto_store_stationary_a(
    x: pl.Tensor[[AUTO_STORE_STATIONARY_M, AUTO_STORE_K], pl.FP16],
    w: pl.Tensor[[AUTO_STORE_K, AUTO_STORE_STATIONARY_N], pl.FP16],
    out: pl.Out[pl.Tensor[[AUTO_STORE_STATIONARY_M, AUTO_STORE_STATIONARY_N], pl.FP32, pl.NZ]],
) -> pl.Tensor[[AUTO_STORE_STATIONARY_M, AUTO_STORE_STATIONARY_N], pl.FP32, pl.NZ]:
    return _nz_auto_store_stationary_a_kernel(x, w, out)


# ============================================================================
# Cases
# ============================================================================


def _inputs() -> dict[str, torch.Tensor]:
    """Small integers, so the FP32 accumulation is exact at rtol=atol=0."""
    generator = torch.Generator().manual_seed(17)
    x = torch.randint(-4, 5, (M, K), generator=generator).to(torch.float16)
    w_logical = torch.randint(-4, 5, (N, K), generator=generator).to(torch.float16)
    return {"x": x, "w": _pack_nz(w_logical), "out": torch.zeros((M, N), dtype=torch.float32)}


def _full_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    x = tensors["x"].to(torch.float32)
    w = _unpack_nz(tensors["w"]).to(torch.float32)
    return torch.matmul(x, w.T)


def _layer_inputs() -> dict[str, torch.Tensor]:
    """``LAYERS`` distinct weights; only ``LAYER``'s may reach the product."""
    generator = torch.Generator().manual_seed(23)
    x = torch.randint(-4, 5, (M, K), generator=generator).to(torch.float16)
    w_logical = torch.randint(-4, 5, (LAYERS, N, K), generator=generator).to(torch.float16)
    packed = torch.stack([_pack_nz(w_logical[layer]) for layer in range(LAYERS)])
    return {"x": x, "w": packed, "out": torch.zeros((M, N), dtype=torch.float32)}


def _layer_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    x = tensors["x"].to(torch.float32)
    w = _unpack_nz(tensors["w"][LAYER]).to(torch.float32)
    return torch.matmul(x, w.T)


def _k_sliced_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    x = tensors["x"].to(torch.float32)[:, K_TILE:]
    w = _unpack_nz(tensors["w"]).to(torch.float32)[:, K_TILE:]
    return torch.matmul(x, w.T)


def _nz_cases():
    for kernel, label, golden, inputs in (
        (nz_matmul, "full", _full_golden, _inputs),
        (nz_matmul_n_sliced, "n_sliced", _full_golden, _inputs),
        (nz_matmul_k_sliced, "k_sliced", _k_sliced_golden, _inputs),
        (nz_matmul_layer_sliced, "layer_sliced", _layer_golden, _layer_inputs),
    ):
        yield st.case(
            kernel,
            inputs=inputs,
            name=f"matmul_nz_{label}_{M}x{K}x{N}",
            golden=golden,
            rtol=0.0,
            atol=0.0,
        )


def _nz_store_inputs(rows: int, cols: int, reduction: int = STORE_K) -> tuple[torch.Tensor, torch.Tensor]:
    """Nonzero integer products are exact FP32 values, including their sign."""
    generator = torch.Generator().manual_seed(3036)
    x = torch.randint(1, 5, (rows, reduction), generator=generator).to(torch.float16)
    w = torch.randint(-4, 0, (reduction, cols), generator=generator).to(torch.float16)
    return x, w


def _nz_store_full_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    return _pack_nz(tensors["x"].float() @ tensors["w"].float())


def _nz_store_columns_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    logical = _unpack_nz(tensors["out"]).clone()
    product = tensors["x"].float() @ tensors["w"].float()
    logical[:, 8:24] = product[:, :STORE_N]
    logical[:, 40:56] = product[:, STORE_N:]
    return _pack_nz(logical)


def _nz_store_batches_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    packed = tensors["out"].clone()
    for panel in range(STORE_PANELS):
        x = tensors["x"][panel * STORE_M : (panel + 1) * STORE_M].float()
        packed[panel + 1] = _pack_nz(x @ tensors["w"].float())
    return packed


def _assert_nz_store_bytes_equal(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    """Check every FP32 bit, including all untouched guard columns/panels."""
    assert actual.keys() == expected.keys()
    for name, got in actual.items():
        reference = expected[name]
        assert got.shape == reference.shape, name
        assert got.dtype == reference.dtype == torch.float32, name
        assert torch.equal(got.contiguous().view(torch.int32), reference.contiguous().view(torch.int32)), (
            f"{name}: NZ payload or an untouched guard differs at the byte level"
        )


def _nz_store_narrowed_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    expected = _unpack_nz(tensors["out"]).clone()
    expected[:, 8:40] = tensors["x"][:32].float() @ tensors["w"][:, :32].float()
    return _pack_nz(expected)


def _nz_store_cases():
    def _make_store_acc_inputs():
        x, w = _nz_store_inputs(STORE_M, STORE_N)
        return {"x": x, "w": w, "out": torch.zeros((STORE_M, STORE_N), dtype=torch.float32)}

    yield st.case(
        nz_store_acc,
        inputs=_make_store_acc_inputs,
        name="matmul_nz_store_acc_64x16",
        golden=_nz_store_full_golden,
        compare=_assert_nz_store_bytes_equal,
    )

    def _make_column_panels_inputs():
        x, w = _nz_store_inputs(STORE_M, 2 * STORE_N)
        # Position-dependent sentinels catch shifts as well as unintended writes.
        logical = torch.arange(STORE_M * STORE_COLUMNS, dtype=torch.float32).reshape(STORE_M, STORE_COLUMNS)
        return {"x": x, "w": w, "out": _pack_nz(logical + 1_000_000)}

    yield st.case(
        nz_store_column_panels,
        inputs=_make_column_panels_inputs,
        name="matmul_nz_store_nonzero_column_panels",
        golden=_nz_store_columns_golden,
        compare=_assert_nz_store_bytes_equal,
    )

    def _make_guarded_32x64_inputs():
        x, w = _nz_store_inputs(64, 64, 64)
        guards = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64) + 100_000
        return {"x": x, "w": w, "out": _pack_nz(guards)}

    for kernel in (nz_store_narrowed_acc, nz_store_compact_acc, nz_extracted_compact_acc):
        yield st.case(
            kernel,
            inputs=_make_guarded_32x64_inputs,
            golden=_nz_store_narrowed_golden,
            compare=_assert_nz_store_bytes_equal,
        )

    def dynamic_golden(tensors):
        result = _unpack_nz(tensors["out"]).clone()
        width = int(tensors["blocks"].item()) * 16
        result[:, 8 : 8 + width] = tensors["x"][:32].float() @ tensors["w"][:, :width].float()
        return _pack_nz(result)

    def _make_runtime_extent_inputs(c: int):
        x, w = _nz_store_inputs(64, 64, 64)
        out = _pack_nz(torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64) + 100_000)
        return {"x": x, "w": w, "blocks": torch.tensor([c]), "out": out}

    for count in (0, 1, 2, 3):
        yield st.case(
            nz_store_runtime_column_extent,
            inputs=lambda c=count: _make_runtime_extent_inputs(c),
            name=f"nz_store_runtime_column_extent_{count * 16}",
            golden=dynamic_golden,
            compare=_assert_nz_store_bytes_equal,
        )

    def _make_batch_panels_inputs():
        x, w = _nz_store_inputs(STORE_PANELS * STORE_M, STORE_N)
        logical = torch.arange(STORE_GUARDED_PANELS * STORE_M * STORE_N, dtype=torch.float32).reshape(
            STORE_GUARDED_PANELS, STORE_M, STORE_N
        )
        return {"x": x, "w": w, "out": torch.stack([_pack_nz(panel) for panel in logical + 1_000_000])}

    yield st.case(
        nz_store_batch_panels,
        inputs=_make_batch_panels_inputs,
        name="matmul_nz_store_spmd_guarded_batch_panels",
        golden=_nz_store_batches_golden,
        compare=_assert_nz_store_bytes_equal,
    )


def _nz_auto_store_guarded_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    packed = tensors["out"].clone()
    for panel in range(STORE_PANELS):
        logical = _unpack_nz(packed[panel + 1])
        x = tensors["x"][panel * STORE_M : (panel + 1) * STORE_M].float()
        logical[:, 8 : 8 + AUTO_STORE_N] = x @ tensors["w"].float()
        packed[panel + 1] = _pack_nz(logical)
    return packed


def _nz_auto_store_split_k_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    logical = _unpack_nz(tensors["out"]).clone()
    logical[:, 8 : 8 + AUTO_STORE_N] = tensors["x"].float() @ tensors["w"].float()
    return _pack_nz(logical)


def _nz_auto_store_cases():
    def _make_full_k_inputs():
        x, w = _nz_store_inputs(STORE_M, AUTO_STORE_N, AUTO_STORE_K)
        return {"x": x, "w": w, "out": torch.zeros((STORE_M, AUTO_STORE_N), dtype=torch.float32)}

    yield st.case(
        nz_auto_store_full_k,
        inputs=_make_full_k_inputs,
        name="matmul_nz_auto_store_full_k_64x2048",
        golden=_nz_store_full_golden,
        compare=_assert_nz_store_bytes_equal,
    )

    def _make_guarded_batches_inputs():
        x, w = _nz_store_inputs(STORE_PANELS * STORE_M, AUTO_STORE_N, AUTO_STORE_K)
        logical = torch.arange(
            STORE_GUARDED_PANELS * STORE_M * AUTO_STORE_PARENT_N, dtype=torch.float32
        ).reshape(STORE_GUARDED_PANELS, STORE_M, AUTO_STORE_PARENT_N)
        return {"x": x, "w": w, "out": torch.stack([_pack_nz(panel) for panel in logical + 1_000_000])}

    yield st.case(
        nz_auto_store_guarded_batches,
        inputs=_make_guarded_batches_inputs,
        name="matmul_nz_auto_store_guarded_batches_64x2048",
        golden=_nz_auto_store_guarded_golden,
        compare=_assert_nz_store_bytes_equal,
    )

    def _make_split_k_inputs():
        x, w = _nz_store_inputs(STORE_M, AUTO_STORE_N, AUTO_STORE_SPLIT_K)
        logical = torch.arange(STORE_M * AUTO_STORE_PARENT_N, dtype=torch.float32).reshape(
            STORE_M, AUTO_STORE_PARENT_N
        )
        return {"x": x, "w": w, "out": _pack_nz(logical + 1_000_000)}

    yield st.case(
        nz_auto_store_split_k,
        inputs=_make_split_k_inputs,
        name="matmul_nz_auto_store_split_k_64x2048",
        golden=_nz_auto_store_split_k_golden,
        compare=_assert_nz_store_bytes_equal,
    )

    def _make_stationary_a_inputs():
        x, w = _nz_store_inputs(AUTO_STORE_STATIONARY_M, AUTO_STORE_STATIONARY_N, AUTO_STORE_K)
        out = torch.zeros((AUTO_STORE_STATIONARY_M, AUTO_STORE_STATIONARY_N), dtype=torch.float32)
        return {"x": x, "w": w, "out": out}

    yield st.case(
        nz_auto_store_stationary_a,
        inputs=_make_stationary_a_inputs,
        name="matmul_nz_auto_store_stationary_a_2048x32",
        golden=_nz_store_full_golden,
        compare=_assert_nz_store_bytes_equal,
    )


@pytest.mark.parametrize("dtype, expected_c0", [(torch.int16, 16), (torch.float32, 8)])
def test_pack_places_each_element_at_its_blocked_offset(dtype, expected_c0):
    """The host packer is this test's own premise, so pin it independently.

    A roundtrip alone would accept any self-inverse permutation (a plain
    transpose, say), so check the absolute destination: logical ``(r, c)`` with
    ``r = i*16 + ii`` and ``c = j*c0 + jj`` must land at flat offset
    ``j*(R*c0) + i*(16*c0) + ii*c0 + jj``.
    """
    rows, cols = 64, 128
    # int16 pins the FP16 operand format; FP32 pins the Acc store's C0=8.
    # Both represent every element index exactly (unlike FP16 past 2048).
    logical = torch.arange(rows * cols, dtype=dtype).reshape(rows, cols)
    c0 = _c0_elems(logical.dtype)
    assert c0 == expected_c0

    flat = _pack_nz(logical).reshape(-1)
    for r, c in ((0, 0), (0, c0), (1, 0), (17, 33), (rows - 1, cols - 1)):
        i, ii = divmod(r, _FRACTAL_ROWS)
        j, jj = divmod(c, c0)
        offset = j * (rows * c0) + i * (_FRACTAL_ROWS * c0) + ii * c0 + jj
        assert flat[offset] == logical[r, c], f"({r}, {c}) is not at blocked offset {offset}"

    assert torch.equal(_unpack_nz(_pack_nz(logical)), logical)


@st.cases(*_nz_cases())
def test_matmul_nz(case_run):
    """An NZ weight is consumed from its fractal layout with no conversion."""
    case_run.assert_passed()


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(*_nz_store_cases(), *_nz_auto_store_cases())
def test_matmul_nz_store(case_run):
    """FP32 Acc writes native C0=8 NZ bytes and preserves all guard regions."""
    case_run.assert_passed()


@pl.jit
def quantized_nz_scalar(
    a: pl.Tensor[[32, 64], pl.INT8],
    b: pl.Tensor[[64, 32], pl.INT8],
    multiplier: pl.Tensor[[1], pl.FP32],
    out: pl.InOut[pl.Tensor[[32, 96], pl.FP16, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        x = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        y = pl.tile.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(x, y)
        scale = pl.tensor.read(multiplier, [0])
        out = pl.tile.store(acc, [0, 32], out, pre_quant=scale)
    return out


@pl.jit
def nz_store_single_column_block(
    x: pl.Tensor[[16, 64], pl.INT8],
    w: pl.Tensor[[64, 32], pl.INT8],
    out: pl.InOut[pl.Tensor[[48, 48], pl.FP16, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        b = pl.tile.load(w, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(a, b)
        active = pl.tile.set_validshape(acc, 16, 16)
        out = pl.tile.store(active, [16, 16], out, pre_quant=0.5)
    return out


def _nz_single_column_block_case():
    def _inputs_fn():
        gen = torch.Generator().manual_seed(220)
        x = torch.randint(-4, 5, (16, 64), generator=gen, dtype=torch.int8)
        w = torch.randint(-4, 5, (64, 32), generator=gen, dtype=torch.int8)
        guards = (torch.arange(48 * 48).reshape(48, 48) % 2048).to(torch.float16)
        return {"x": x, "w": w, "out": _pack_nz(guards)}

    def _golden_fn(tensors):
        expected = _unpack_nz(tensors["out"]).clone()
        expected[16:32, 16:32] = (tensors["x"].float() @ tensors["w"][:, :16].float()) * 0.5
        return _pack_nz(expected)

    return st.case(
        nz_store_single_column_block,
        inputs=_inputs_fn,
        golden=_golden_fn,
        rtol=0,
        atol=0,
    )


@pl.jit
def quantized_nz_channels(
    a: pl.Tensor[[32, 64], pl.BF16],
    b: pl.Tensor[[64, 32], pl.BF16],
    words: pl.Tensor[[1, 32], pl.INT64],
    out: pl.InOut[pl.Tensor[[32, 96], pl.FP32, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        x = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        y = pl.tile.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(x, y)
        controls = pl.tile.load(words, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
        scale = pl.tile.move(controls, pl.Mem.Scaling)
        out = pl.tile.store(
            acc,
            [0, 32],
            out,
            pre_quant=scale,
            atomic=pl.AtomicType.Add,
            cache=pl.CachePolicy.NORMAL_PERSISTENT,
        )
    return out


@pl.jit
def quantized_nz_wide(
    a: pl.Tensor[[32, 16], pl.FP16],
    b: pl.Tensor[[16, 2048], pl.FP16],
    multiplier: pl.Tensor[[1], pl.FP32],
    out: pl.InOut[pl.Tensor[[32, 2112], pl.INT8, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        x = pl.tile.load(a, [0, 0], [32, 16], target_memory=pl.Mem.Mat)
        y = pl.tile.load(b, [0, 0], [16, 2048], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(x, y)
        scale = pl.tensor.read(multiplier, [0])
        out = pl.tile.store(acc, [0, 32], out, pre_quant=scale)
    return out


def _wide_quantized_nz_case():
    # The FP32 accumulator exceeds the A2/A3 L0C capacity and needs N tiling.
    def _inputs_fn():
        gen = torch.Generator().manual_seed(83)
        a = torch.randint(-8, 9, (32, 16), generator=gen).half()
        b = torch.randint(-8, 9, (16, 2048), generator=gen).half()
        scale = torch.tensor([-0.5])
        output = torch.full((32, 2112), 49, dtype=torch.int8)
        return {"a": a, "b": b, "multiplier": scale, "out": _pack_nz(output)}

    def _golden_fn(tensors):
        expected = _unpack_nz(tensors["out"]).clone()
        expected[:, 32:2080] = (
            ((tensors["a"].float() @ tensors["b"].float()) * tensors["multiplier"])
            .round()
            .clamp(-128, 127)
            .to(torch.int8)
        )
        return _pack_nz(expected)

    return st.case(quantized_nz_wide, inputs=_inputs_fn, golden=_golden_fn, rtol=0, atol=0)


def _quantized_nz_case(channel: bool):
    def _inputs_fn():
        gen = torch.Generator().manual_seed(79)
        src_dtype = torch.bfloat16 if channel else torch.int8
        a = torch.randint(-4, 5, (32, 64), dtype=torch.int8, generator=gen).to(src_dtype)
        b = torch.randint(-4, 5, (64, 32), dtype=torch.int8, generator=gen).to(src_dtype)
        scale = ((torch.arange(32) % 7).float() - 3).reshape(1, 32) / 8 if channel else torch.tensor([-0.5])
        controls = scale.view(torch.int32).long() & 0xFFFFFFFF if channel else scale
        output = torch.full((32, 96), 49.0, dtype=torch.float32 if channel else torch.float16)
        ctrl_key = "words" if channel else "multiplier"
        return {"a": a, "b": b, ctrl_key: controls, "out": _pack_nz(output)}

    def _golden_fn(tensors):
        scale = ((torch.arange(32) % 7).float() - 3).reshape(1, 32) / 8 if channel else torch.tensor([-0.5])
        expected = _unpack_nz(tensors["out"]).clone()
        expected[:, 32:64] = (tensors["a"].float() @ tensors["b"].float()) * scale + (
            49.0 if channel else 0.0
        )
        return _pack_nz(expected)

    return st.case(
        quantized_nz_channels if channel else quantized_nz_scalar,
        inputs=_inputs_fn,
        golden=_golden_fn,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(_quantized_nz_case(False), _wide_quantized_nz_case(), _nz_single_column_block_case())
def test_quantized_nz_scalar(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a5")
@st.cases(_quantized_nz_case(True))
def test_quantized_nz_channels(case_run):
    case_run.assert_passed()


@pl.jit
def unscaled_nz_bf16(
    a: pl.Tensor[[32, 32], pl.FP16],
    b: pl.Tensor[[32, 32], pl.FP16],
    out: pl.InOut[pl.Tensor[[32, 96], pl.BF16, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        lhs = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        rhs = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        out = pl.store(acc, [0, 32], out, pre_relu=True, atomic=pl.AtomicType.Add)
    return out


def _make_vec_nz_atomic(source_dtype):
    @pl.jit
    def vec_nz_atomic(
        source: pl.Tensor[[32, 32], source_dtype],
        out: pl.InOut[pl.Tensor[[64, 96], pl.BF16, pl.NZ]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            # The input contains one pre-packed panel. TLOAD copies its bytes into
            # a named Vec allocation; TSTORE reads that same storage in NZ order.
            _bytes: pl.Tile[[32, 32], source_dtype, pl.MemRef("panel"), pl.Mem.Vec] = pl.load(
                source, [0, 0], [32, 32], target_memory=pl.Mem.Vec
            )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
            tile: pl.Tile[
                [32, 32],
                source_dtype,
                pl.MemRef("panel"),
                pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
            ] = pl.tile.create([32, 32], source_dtype, target_memory=pl.Mem.Vec)
            out = pl.store(tile, [16, 32], out, atomic=pl.AtomicType.Add)
        return out

    return vec_nz_atomic


@pl.jit
def vec_nz_dynamic_window(
    source: pl.Tensor[[32, 32], pl.INT16],
    blocks: pl.Tensor[[4], pl.INT64],
    out: pl.InOut[pl.Tensor[[64, 64], pl.INT16, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        raw_rows = pl.tensor.read(blocks, [0])
        raw_cols = pl.tensor.read(blocks, [1])
        raw_row_offset = pl.tensor.read(blocks, [2])
        raw_col_offset = pl.tensor.read(blocks, [3])
        rows = pl.min(pl.max(raw_rows, 0), 2) * 16
        cols = pl.min(pl.max(raw_cols, 0), 2) * 16
        row_offset = pl.min(pl.max(raw_row_offset, 0), 2) * 16
        col_offset = pl.min(pl.max(raw_col_offset, 0), 2) * 16
        _bytes: pl.Tile[[32, 32], pl.INT16, pl.MemRef("panel"), pl.Mem.Vec] = pl.load(
            source, [0, 0], [32, 32], target_memory=pl.Mem.Vec
        )
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
        tile: pl.Tile[
            [32, 32],
            pl.INT16,
            pl.MemRef("panel"),
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
        ] = pl.tile.create([32, 32], pl.INT16, target_memory=pl.Mem.Vec)
        active = pl.tile.set_validshape(tile, rows, cols)
        out = pl.store(active, [row_offset, col_offset], out)
    return out


@pl.jit
def per_column_nd_window(
    a: pl.Tensor[[32, 32], pl.INT8],
    b: pl.Tensor[[32, 32], pl.INT8],
    words: pl.Tensor[[1, 32], pl.INT64],
    out: pl.InOut[pl.Tensor[[2, 64, 96], pl.FP16]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        lhs = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        rhs = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        controls = pl.tile.load(words, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
        scale = pl.tile.move(controls, pl.Mem.Scaling)
        out = pl.store(acc, [1, 16, 32], out, shapes=[1, 32, 32], pre_quant=scale, pre_relu=True)
    return out


def _unscaled_bf16_nz_case():
    def _inputs_fn():
        gen = torch.Generator().manual_seed(219)
        a = torch.randint(-8, 9, (32, 32), generator=gen).half()
        b = torch.randint(-8, 9, (32, 32), generator=gen).half()
        seed = torch.full((32, 96), 17, dtype=torch.bfloat16)
        return {"a": a, "b": b, "out": _pack_nz(seed)}

    def _golden_fn(tensors):
        expected = _unpack_nz(tensors["out"]).clone()
        expected[:, 32:64] += (tensors["a"].float() @ tensors["b"].float()).relu().bfloat16()
        return _pack_nz(expected)

    return st.case(unscaled_nz_bf16, inputs=_inputs_fn, golden=_golden_fn, rtol=0, atol=0)


def _vec_nz_reinterpret_case(*, reinterpret):
    def _inputs_fn():
        values = (torch.arange(64 * 64).reshape(64, 64) % 33 - 16).bfloat16()
        seed = torch.full((64, 96), 23, dtype=torch.bfloat16)
        panel = _pack_nz(
            values[16:48, 16:48].contiguous().view(torch.int16 if reinterpret else torch.bfloat16)
        )
        return {"source": panel, "out": _pack_nz(seed)}

    def _golden_fn(tensors):
        values = (torch.arange(64 * 64).reshape(64, 64) % 33 - 16).bfloat16()
        expected = _unpack_nz(tensors["out"]).clone()
        expected[16:48, 32:64] += values[16:48, 16:48]
        return _pack_nz(expected)

    return st.case(
        _make_vec_nz_atomic(pl.INT16 if reinterpret else pl.BF16),
        inputs=_inputs_fn,
        name="vec_nz_reinterpret_atomic" if reinterpret else "vec_nz_bf16_atomic",
        golden=_golden_fn,
        rtol=0,
        atol=0,
    )


def _vec_nz_dynamic_case(rows, cols, row_offset, col_offset):
    def _inputs_fn():
        values = (torch.arange(32)[:, None] * 193 + torch.arange(32)[None, :]).short()
        seed = torch.full((64, 64), -22000, dtype=torch.int16)
        return {
            "source": _pack_nz(values),
            "blocks": torch.tensor([rows, cols, row_offset, col_offset]),
            "out": _pack_nz(seed),
        }

    def _golden_fn(tensors):
        values = _unpack_nz(tensors["source"])
        expected = _unpack_nz(tensors["out"]).clone()
        i, j = row_offset * 16, col_offset * 16
        height, width = rows * 16, cols * 16
        expected[i : i + height, j : j + width] = values[:height, :width]
        return _pack_nz(expected)

    return st.case(
        vec_nz_dynamic_window,
        inputs=_inputs_fn,
        name=f"vec_nz_dynamic_{rows}x{cols}_at_{row_offset}_{col_offset}",
        golden=_golden_fn,
        rtol=0,
        atol=0,
    )


def _per_column_nd_case(*, signed_scale):
    def _inputs_fn():
        gen = torch.Generator().manual_seed(221)
        a = torch.randint(-4, 5, (32, 32), dtype=torch.int8, generator=gen)
        b = torch.randint(-4, 5, (32, 32), dtype=torch.int8, generator=gen)
        scale = ((torch.arange(32) % 7).float() - 3).reshape(1, 32) / 8
        if not signed_scale:
            scale = scale.abs()
        words = scale.view(torch.int32).long() & 0xFFFFFFFF
        seed = torch.full((2, 64, 96), 71, dtype=torch.float16)
        return {"a": a, "b": b, "words": words, "out": seed}

    def _golden_fn(tensors):
        scale = ((torch.arange(32) % 7).float() - 3).reshape(1, 32) / 8
        if not signed_scale:
            scale = scale.abs()
        expected = tensors["out"].clone()
        expected[1, 16:48, 32:64] = (tensors["a"].float() @ tensors["b"].float()).relu() * scale
        return expected

    return st.case(
        per_column_nd_window,
        inputs=_inputs_fn,
        name="per_column_nd_signed_scale" if signed_scale else "per_column_nd_positive_scale",
        golden=_golden_fn,
        rtol=0,
        atol=0,
    )


@st.cases(
    pytest.param(_unscaled_bf16_nz_case(), marks=pytest.mark.platforms("a2a3", "a2a3sim", "a5")),
    pytest.param(
        _vec_nz_reinterpret_case(reinterpret=False), marks=pytest.mark.platforms("a2a3", "a2a3sim", "a5")
    ),
    pytest.param(
        _per_column_nd_case(signed_scale=False), marks=pytest.mark.platforms("a2a3", "a2a3sim", "a5")
    ),
    # cpu/TStore.hpp numerically casts DMA input, and cpu/common.hpp applies
    # ReLU after scaling. Device tests verify the DMA bits and pre-ReLU order.
    pytest.param(_vec_nz_reinterpret_case(reinterpret=True), marks=pytest.mark.platforms("a2a3", "a5")),
    pytest.param(_per_column_nd_case(signed_scale=True), marks=pytest.mark.platforms("a2a3", "a5")),
)
def test_tstore_matrix_windows(case_run):
    case_run.assert_passed()


@pl.jit
def acc_nz_dynamic_rows(
    a: pl.Tensor[[32, 64], pl.INT8],
    b: pl.Tensor[[64, 32], pl.INT8],
    count: pl.Tensor[[1], pl.INT64],
    out: pl.InOut[pl.Tensor[[64, 64], pl.FP16, pl.NZ]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        x = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        y = pl.tile.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(x, y)
        raw = pl.tensor.read(count, [0])
        rows = pl.min(pl.max(raw, 0), 2) * 16
        active = pl.tile.set_validshape(acc, rows, 16)
        out = pl.tile.store(active, [16, 16], out, pre_quant=0.5)
    return out


def _acc_nz_dynamic_rows_case(blocks):
    def _inputs_fn():
        gen = torch.Generator().manual_seed(223)
        a = torch.randint(-4, 5, (32, 64), generator=gen, dtype=torch.int8)
        b = torch.randint(-4, 5, (64, 32), generator=gen, dtype=torch.int8)
        seed = (torch.arange(64 * 64).reshape(64, 64) % 2048).half()
        return {"a": a, "b": b, "count": torch.tensor([blocks]), "out": _pack_nz(seed)}

    def _golden_fn(tensors):
        expected = _unpack_nz(tensors["out"]).clone()
        height = blocks * 16
        expected[16 : 16 + height, 16:32] = (
            tensors["a"][:height].float() @ tensors["b"][:, :16].float()
        ) * 0.5
        return _pack_nz(expected)

    return st.case(
        acc_nz_dynamic_rows,
        inputs=_inputs_fn,
        name=f"acc_nz_dynamic_rows_{blocks}",
        golden=_golden_fn,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(_acc_nz_dynamic_rows_case(0), _acc_nz_dynamic_rows_case(1), _acc_nz_dynamic_rows_case(2))
def test_tstore_dynamic_acc_nz_window(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(
    _vec_nz_dynamic_case(1, 1, 1, 1),
    _vec_nz_dynamic_case(1, 2, 2, 2),
    _vec_nz_dynamic_case(2, 1, 2, 0),
    _vec_nz_dynamic_case(0, 2, 1, 0),
    _vec_nz_dynamic_case(2, 0, 0, 2),
)
def test_tstore_dynamic_nz_window(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
