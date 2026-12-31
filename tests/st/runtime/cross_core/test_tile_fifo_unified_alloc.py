# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PR 2 (C02c) runtime verification for omitted-buffer Tile FIFO unified allocation.

Covers:
1. 3-slot concurrent hold (dspark-style): pop 3 V2C slots before freeing any,
   consume in reverse order, then free in FIFO order.
2. Ring wrap-around after tfree: 7 iterations (>2 full wraps) across 3-slot
   V2C + C2V rings without overwriting unread slots or deadlocking.
3. Cross-Group isolation: two CORE_GROUP kernels reusing the same (AIC, AIV)
   kernel pair in one program produce exact independent outputs.
"""

import sys

import pypto.language as pl
import pytest
import torch
from harness import st
from pypto.pypto_core.passes import MemoryPlanner

TILE = 16
SLOT_BYTES = TILE * TILE * 4  # 16x16 FP32 = 1024 B


# ---------------------------------------------------------------------------
# 1. 3-slot concurrent hold (omitted-buffer V2C pipe id=1, slot_num=3)
# ---------------------------------------------------------------------------


@pl.jit.incore(level=pl.Level.AIV)
def _hold3_vec(x: pl.Tensor[[3 * TILE, TILE], pl.FP32]):
    pl.func_attr({"dual_aiv_dispatch": True})
    pl.system.aiv_initialize_pipe(dir_mask=2, slot_size=SLOT_BYTES, slot_num=3, id=1)
    x0 = pl.tile.adds(pl.load(x, [0, 0], [TILE, TILE], target_memory=pl.Mem.Vec), 1.0)
    x1 = pl.tile.adds(pl.load(x, [TILE, 0], [TILE, TILE], target_memory=pl.Mem.Vec), 2.0)
    x2 = pl.tile.adds(pl.load(x, [2 * TILE, 0], [TILE, TILE], target_memory=pl.Mem.Vec), 3.0)
    pl.system.tpush_to_aic(x0, split=0, id=1)
    pl.system.tpush_to_aic(x1, split=0, id=1)
    pl.system.tpush_to_aic(x2, split=0, id=1)


@pl.jit.incore(level=pl.Level.AIC)
def _hold3_cube(
    w: pl.Tensor[[TILE, TILE], pl.FP32],
    out: pl.Out[pl.Tensor[[3 * TILE, TILE], pl.FP32]],
) -> pl.Tensor[[3 * TILE, TILE], pl.FP32]:
    pl.system.aic_initialize_pipe(dir_mask=2, slot_size=SLOT_BYTES, slot_num=3, id=1)
    # Hold all 3 slots concurrently before computing or freeing any.
    k0 = pl.system.tpop_from_aiv(shape=[TILE, TILE], dtype=pl.FP32, split=0, id=1)
    k1 = pl.system.tpop_from_aiv(shape=[TILE, TILE], dtype=pl.FP32, split=0, id=1)
    k2 = pl.system.tpop_from_aiv(shape=[TILE, TILE], dtype=pl.FP32, split=0, id=1)
    wt = pl.move(pl.load(w, [0, 0], [TILE, TILE], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right)
    # Consume in reverse order (k2, k1, k0) so premature slot reuse corrupts k0/k1.
    y2 = pl.matmul(pl.move(k2, target_memory=pl.Mem.Left), wt)
    y1 = pl.matmul(pl.move(k1, target_memory=pl.Mem.Left), wt)
    y0 = pl.matmul(pl.move(k0, target_memory=pl.Mem.Left), wt)
    pl.system.tfree_to_aiv(k0, id=1)
    pl.system.tfree_to_aiv(k1, id=1)
    pl.system.tfree_to_aiv(k2, id=1)
    out = pl.store(y2, [0, 0], out)
    out = pl.store(y1, [TILE, 0], out)
    out = pl.store(y0, [2 * TILE, 0], out)
    return out


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _hold3_group(
    x: pl.Tensor[[3 * TILE, TILE], pl.FP32],
    w: pl.Tensor[[TILE, TILE], pl.FP32],
    out: pl.Out[pl.Tensor[[3 * TILE, TILE], pl.FP32]],
) -> pl.Tensor[[3 * TILE, TILE], pl.FP32]:
    _hold3_vec(x)
    return _hold3_cube(w, out)


@pl.jit(auto_scope=False)
def three_slot_concurrent_hold(
    x: pl.Tensor[[3 * TILE, TILE], pl.FP32],
    w: pl.Tensor[[TILE, TILE], pl.FP32],
    out: pl.Out[pl.Tensor[[3 * TILE, TILE], pl.FP32]],
) -> pl.Tensor[[3 * TILE, TILE], pl.FP32]:
    with pl.spmd(1):
        out = _hold3_group(x, w, out)
    return out


# ---------------------------------------------------------------------------
# 2. Ring wrap-around after tfree (7 steps > 2 wraps on 3-slot V2C + C2V rings)
# ---------------------------------------------------------------------------

WRAP_STEPS = 7


@pl.jit.incore(level=pl.Level.AIV)
def _wrap_vec(
    x: pl.Tensor[[WRAP_STEPS * TILE, TILE], pl.FP32],
    out: pl.Out[pl.Tensor[[WRAP_STEPS * TILE, TILE], pl.FP32]],
) -> pl.Tensor[[WRAP_STEPS * TILE, TILE], pl.FP32]:
    pl.func_attr({"dual_aiv_dispatch": True})
    pl.system.aiv_initialize_pipe(dir_mask=2, slot_size=SLOT_BYTES, slot_num=3, id=1)
    pl.system.aiv_initialize_pipe(dir_mask=1, slot_size=SLOT_BYTES, slot_num=3, id=0)
    for step in pl.range(WRAP_STEPS):
        row = step * TILE
        xt = pl.tile.adds(pl.load(x, [row, 0], [TILE, TILE], target_memory=pl.Mem.Vec), 1.0)
        pl.system.tpush_to_aic(xt, split=0, id=1)
        yt = pl.system.tpop_from_aic(shape=[TILE, TILE], dtype=pl.FP32, split=0, id=0)
        out = pl.store(pl.tile.adds(yt, 2.0), [row, 0], out)
        pl.system.tfree_to_aic(yt, id=0)
    return out


@pl.jit.incore(level=pl.Level.AIC)
def _wrap_cube(w: pl.Tensor[[TILE, TILE], pl.FP32]):
    pl.system.aic_initialize_pipe(dir_mask=2, slot_size=SLOT_BYTES, slot_num=3, id=1)
    pl.system.aic_initialize_pipe(dir_mask=1, slot_size=SLOT_BYTES, slot_num=3, id=0)
    wt = pl.move(pl.load(w, [0, 0], [TILE, TILE], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right)
    for _step in pl.range(WRAP_STEPS):
        xt = pl.system.tpop_from_aiv(shape=[TILE, TILE], dtype=pl.FP32, split=0, id=1)
        yt = pl.matmul(pl.move(xt, target_memory=pl.Mem.Left), wt)
        pl.system.tfree_to_aiv(xt, id=1)
        pl.system.tpush_to_aiv(yt, split=0, id=0)


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _wrap_group(
    x: pl.Tensor[[WRAP_STEPS * TILE, TILE], pl.FP32],
    w: pl.Tensor[[TILE, TILE], pl.FP32],
    out: pl.Out[pl.Tensor[[WRAP_STEPS * TILE, TILE], pl.FP32]],
) -> pl.Tensor[[WRAP_STEPS * TILE, TILE], pl.FP32]:
    _wrap_cube(w)
    return _wrap_vec(x, out)


@pl.jit(auto_scope=False)
def ring_wrap_around_after_tfree(
    x: pl.Tensor[[WRAP_STEPS * TILE, TILE], pl.FP32],
    w: pl.Tensor[[TILE, TILE], pl.FP32],
    out: pl.Out[pl.Tensor[[WRAP_STEPS * TILE, TILE], pl.FP32]],
) -> pl.Tensor[[WRAP_STEPS * TILE, TILE], pl.FP32]:
    with pl.spmd(1):
        out = _wrap_group(x, w, out)
    return out


# ---------------------------------------------------------------------------
# 3. Cross-Group isolation (two Groups reusing the exact same AIC/AIV pair)
# ---------------------------------------------------------------------------


@pl.jit.incore(level=pl.Level.AIV)
def _iso_vec(
    x: pl.Tensor[[TILE, TILE], pl.FP32],
    bias: pl.Tensor[[TILE, TILE], pl.FP32],
    out: pl.Out[pl.Tensor[[2 * TILE, TILE], pl.FP32]],
    out_row: pl.Scalar[pl.INDEX],
) -> pl.Tensor[[2 * TILE, TILE], pl.FP32]:
    pl.func_attr({"dual_aiv_dispatch": True})
    pl.system.aiv_initialize_pipe(dir_mask=2, slot_size=SLOT_BYTES, slot_num=2, id=1)
    pl.system.aiv_initialize_pipe(dir_mask=1, slot_size=SLOT_BYTES, slot_num=2, id=0)
    xt = pl.load(x, [0, 0], [TILE, TILE], target_memory=pl.Mem.Vec)
    bt = pl.load(bias, [0, 0], [TILE, TILE], target_memory=pl.Mem.Vec)
    pl.system.tpush_to_aic(pl.add(xt, bt), split=0, id=1)
    yt = pl.system.tpop_from_aic(shape=[TILE, TILE], dtype=pl.FP32, split=0, id=0)
    out = pl.store(pl.sub(yt, bt), [out_row, 0], out)
    pl.system.tfree_to_aic(yt, id=0)
    return out


@pl.jit.incore(level=pl.Level.AIC)
def _iso_cube(w: pl.Tensor[[TILE, TILE], pl.FP32]):
    pl.system.aic_initialize_pipe(dir_mask=2, slot_size=SLOT_BYTES, slot_num=2, id=1)
    pl.system.aic_initialize_pipe(dir_mask=1, slot_size=SLOT_BYTES, slot_num=2, id=0)
    wt = pl.move(pl.load(w, [0, 0], [TILE, TILE], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right)
    xt = pl.system.tpop_from_aiv(shape=[TILE, TILE], dtype=pl.FP32, split=0, id=1)
    yt = pl.matmul(pl.move(xt, target_memory=pl.Mem.Left), wt)
    pl.system.tfree_to_aiv(xt, id=1)
    pl.system.tpush_to_aiv(yt, split=0, id=0)


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _iso_group_alpha(
    x: pl.Tensor[[TILE, TILE], pl.FP32],
    w: pl.Tensor[[TILE, TILE], pl.FP32],
    bias: pl.Tensor[[TILE, TILE], pl.FP32],
    out: pl.Out[pl.Tensor[[2 * TILE, TILE], pl.FP32]],
) -> pl.Tensor[[2 * TILE, TILE], pl.FP32]:
    _iso_cube(w)
    return _iso_vec(x, bias, out, 0)


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _iso_group_beta(
    x: pl.Tensor[[TILE, TILE], pl.FP32],
    w: pl.Tensor[[TILE, TILE], pl.FP32],
    bias: pl.Tensor[[TILE, TILE], pl.FP32],
    out: pl.Out[pl.Tensor[[2 * TILE, TILE], pl.FP32]],
) -> pl.Tensor[[2 * TILE, TILE], pl.FP32]:
    _iso_cube(w)
    return _iso_vec(x, bias, out, TILE)


@pl.jit(auto_scope=False)
def cross_group_isolation(
    x1: pl.Tensor[[TILE, TILE], pl.FP32],
    w1: pl.Tensor[[TILE, TILE], pl.FP32],
    b1: pl.Tensor[[TILE, TILE], pl.FP32],
    x2: pl.Tensor[[TILE, TILE], pl.FP32],
    w2: pl.Tensor[[TILE, TILE], pl.FP32],
    b2: pl.Tensor[[TILE, TILE], pl.FP32],
    out: pl.Out[pl.Tensor[[2 * TILE, TILE], pl.FP32]],
) -> pl.Tensor[[2 * TILE, TILE], pl.FP32]:
    with pl.spmd(1):
        out = _iso_group_alpha(x1, w1, b1, out)
    with pl.spmd(1):
        out = _iso_group_beta(x2, w2, b2, out)
    return out


# ---------------------------------------------------------------------------
# Case builders (small exact integer inputs => exact FP32/TF32 matmul rtol=0, atol=0)
# ---------------------------------------------------------------------------


def _small_int_matrix(rows: int, cols: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, (rows, cols), generator=gen, dtype=torch.int32).to(torch.float32)


def _hold3_case(planner: MemoryPlanner):
    def inputs():
        return {
            "x": _small_int_matrix(3 * TILE, TILE, seed=101),
            "w": _small_int_matrix(TILE, TILE, seed=102),
            "out": torch.full((3 * TILE, TILE), float("nan"), dtype=torch.float32),
        }

    def golden(tensors):
        x, w = tensors["x"], tensors["w"]
        y0 = (x[0:TILE] + 1.0) @ w
        y1 = (x[TILE : 2 * TILE] + 2.0) @ w
        y2 = (x[2 * TILE : 3 * TILE] + 3.0) @ w
        return torch.cat([y2, y1, y0], dim=0)

    return pytest.param(
        st.case(
            three_slot_concurrent_hold,
            inputs=inputs,
            golden=golden,
            name=f"tile_fifo_hold3_{planner.name.lower()}",
            rtol=0.0,
            atol=0.0,
        ),
        marks=pytest.mark.compile(memory_planner=planner),
    )


def _wrap_case(planner: MemoryPlanner):
    def inputs():
        return {
            "x": _small_int_matrix(WRAP_STEPS * TILE, TILE, seed=201),
            "w": _small_int_matrix(TILE, TILE, seed=202),
            "out": torch.full((WRAP_STEPS * TILE, TILE), float("nan"), dtype=torch.float32),
        }

    def golden(tensors):
        x, w = tensors["x"], tensors["w"]
        chunks = [((x[i * TILE : (i + 1) * TILE] + 1.0) @ w) + 2.0 for i in range(WRAP_STEPS)]
        return torch.cat(chunks, dim=0)

    return pytest.param(
        st.case(
            ring_wrap_around_after_tfree,
            inputs=inputs,
            golden=golden,
            name=f"tile_fifo_wrap7_{planner.name.lower()}",
            rtol=0.0,
            atol=0.0,
        ),
        marks=pytest.mark.compile(memory_planner=planner),
    )


def _cross_group_case(planner: MemoryPlanner):
    def inputs():
        return {
            "x1": _small_int_matrix(TILE, TILE, seed=301),
            "w1": _small_int_matrix(TILE, TILE, seed=302),
            "b1": _small_int_matrix(TILE, TILE, seed=303),
            "x2": _small_int_matrix(TILE, TILE, seed=304),
            "w2": _small_int_matrix(TILE, TILE, seed=305),
            "b2": _small_int_matrix(TILE, TILE, seed=306),
            "out": torch.full((2 * TILE, TILE), float("nan"), dtype=torch.float32),
        }

    def golden(tensors):
        y1 = ((tensors["x1"] + tensors["b1"]) @ tensors["w1"]) - tensors["b1"]
        y2 = ((tensors["x2"] + tensors["b2"]) @ tensors["w2"]) - tensors["b2"]
        return torch.cat([y1, y2], dim=0)

    return pytest.param(
        st.case(
            cross_group_isolation,
            inputs=inputs,
            golden=golden,
            name=f"tile_fifo_cross_group_{planner.name.lower()}",
            rtol=0.0,
            atol=0.0,
        ),
        marks=pytest.mark.compile(memory_planner=planner),
    )


@pytest.mark.platforms("a5", "a5sim")
@st.cases(
    _hold3_case(MemoryPlanner.PYPTO),
    _hold3_case(MemoryPlanner.DSA_RP),
    _hold3_case(MemoryPlanner.PTOAS),
    _wrap_case(MemoryPlanner.PYPTO),
    _wrap_case(MemoryPlanner.DSA_RP),
    _cross_group_case(MemoryPlanner.PYPTO),
    _cross_group_case(MemoryPlanner.DSA_RP),
)
def test_tile_fifo_unified_alloc_runtime(case_run: st.CaseRun) -> None:
    case_run.assert_passed()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", *sys.argv[1:]]))
