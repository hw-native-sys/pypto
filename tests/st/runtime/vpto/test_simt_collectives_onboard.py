# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Warp collectives through public JIT, native compilation and A5 execution."""

import runpy
import sys
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from pypto import CacheConfig
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig

_ST_DIR = Path(__file__).resolve().parents[2]
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

from harness import st  # noqa: E402

pytestmark = pytest.mark.platforms("a5", reason="SIMT collectives require A5")
ROOT = Path(__file__).resolve().parents[4]

ACTIVE_COUNTS = (0, 1, 15, 16, 17, 31, 32)
NUM_ACTIVES = len(ACTIVE_COUNTS)
COMPACTION_VALIDS = (0, 1, 17, 31, 32, 33, 47, 63, 64)
NUM_COMPACTION_PATTERNS = 7
NUM_COMPACTION_CASES = NUM_COMPACTION_PATTERNS * len(COMPACTION_VALIDS)
COUNTS_STRIDE = 8  # 32-byte aligned GM view stride for [2] INT32 slice

_COMPACTION_MODULE = runpy.run_path(str(ROOT / "examples/a5/02_simt_compaction.py"))
_COMPACT_WARPS = _COMPACTION_MODULE["compact_warps"]


@pl.jit.aiv
def collective_kernel(
    integers: pl.InOut[pl.Tensor[[11, 64], pl.INT32]],
    floats: pl.InOut[pl.Tensor[[7, 64], pl.FP32]],
    active: pl.Scalar[pl.INT32],
):
    with pl.simt_scope(dims=(64, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        lane = pl.simt.lane_id()
        value = pl.cast(tid - 40, pl.INT32)
        fp = pl.cast(value, pl.FP32)
        if lane < active:
            pred = value > 0
            pl.simt.store(integers, (0, tid), pl.cast(pl.simt.vote_all(pred), pl.INT32))
            pl.simt.store(integers, (1, tid), pl.cast(pl.simt.vote_any(pred), pl.INT32))
            pl.simt.store(integers, (2, tid), pl.cast(pl.simt.vote_uni(pred), pl.INT32))
            pl.simt.store(integers, (3, tid), pl.simt.vote_ballot(pred))
            pl.simt.store(integers, (4, tid), pl.simt.shuffle_idx(value, pl.cast(lane // 16 * 16, pl.INT32)))
            pl.simt.store(integers, (5, tid), pl.simt.shuffle_up(value, 1, width=16))
            pl.simt.store(integers, (6, tid), pl.simt.shuffle_down(value, 1, width=16))
            pl.simt.store(integers, (7, tid), pl.simt.shuffle_bfly(value, 1))
            pl.simt.store(integers, (8, tid), pl.simt.redux_add(value))
            pl.simt.store(integers, (9, tid), pl.simt.redux_min(value))
            pl.simt.store(integers, (10, tid), pl.simt.redux_max(value))
            pl.simt.store(floats, (0, tid), pl.simt.shuffle_idx(fp, 0, width=16))
            pl.simt.store(floats, (1, tid), pl.simt.shuffle_up(fp, 1))
            pl.simt.store(floats, (2, tid), pl.simt.shuffle_down(fp, 1))
            pl.simt.store(floats, (3, tid), pl.simt.shuffle_bfly(fp, 1, width=16))
            pl.simt.store(floats, (4, tid), pl.simt.redux_add(fp))
            pl.simt.store(floats, (5, tid), pl.simt.redux_min(fp))
            pl.simt.store(floats, (6, tid), pl.simt.redux_max(fp))
    return integers, floats


@pl.jit
def collective_entry(
    integers: pl.InOut[pl.Tensor[[11, 64], pl.INT32]],
    floats: pl.InOut[pl.Tensor[[7, 64], pl.FP32]],
    active: pl.Scalar[pl.INT32],
):
    return collective_kernel(integers, floats, active)


@pl.jit
def _collective_sweep_entry(
    actives: pl.Tensor[[NUM_ACTIVES], pl.INT32],
    integers: pl.InOut[pl.Tensor[[NUM_ACTIVES * 11, 64], pl.INT32]],
    floats: pl.InOut[pl.Tensor[[NUM_ACTIVES * 7, 64], pl.FP32]],
):
    for step in pl.range(NUM_ACTIVES):
        active = pl.tensor.read(actives, [step])
        i_slot = pl.slice(integers, [11, 64], [step * 11, 0])
        f_slot = pl.slice(floats, [7, 64], [step * 7, 0])
        i_slot, f_slot = collective_kernel(i_slot, f_slot, active)
        integers = pl.assemble(integers, i_slot, [step * 11, 0])
        floats = pl.assemble(floats, f_slot, [step * 7, 0])
    return integers, floats


@pl.jit.aiv
def while_collective_kernel(dst: pl.InOut[pl.Tensor[[64], pl.INT32]], active: pl.Scalar[pl.INT32]):
    with pl.simt_scope(dims=(64, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        lane = pl.simt.lane_id()
        if lane < active:
            n = lane
            # The collective must read the current loop-carried n on each check.
            # Even lane zero keeps iterating until the highest active lane finishes.
            while pl.simt.vote_any(n > 0):
                n = pl.cast(n - 1, pl.INT32)
            pl.simt.store(dst, (tid,), n)
    return dst


@pl.jit
def while_collective_entry(dst: pl.InOut[pl.Tensor[[64], pl.INT32]], active: pl.Scalar[pl.INT32]):
    return while_collective_kernel(dst, active)


@pl.jit
def _while_collective_sweep_entry(
    actives: pl.Tensor[[NUM_ACTIVES], pl.INT32],
    dst: pl.InOut[pl.Tensor[[NUM_ACTIVES * 64], pl.INT32]],
):
    for step in pl.range(NUM_ACTIVES):
        active = pl.tensor.read(actives, [step])
        slot = pl.slice(dst, [64], [step * 64])
        slot = while_collective_kernel(slot, active)
        dst = pl.assemble(dst, slot, [step * 64])
    return dst


@pl.jit
def _compaction_sweep_entry(
    flags: pl.Tensor[[NUM_COMPACTION_CASES * 64], pl.INT32],
    valids: pl.Tensor[[NUM_COMPACTION_CASES], pl.INT32],
    indices: pl.InOut[pl.Tensor[[NUM_COMPACTION_CASES * 2, 32], pl.INT32]],
    counts: pl.InOut[pl.Tensor[[NUM_COMPACTION_CASES * COUNTS_STRIDE], pl.INT32]],
    ranks: pl.InOut[pl.Tensor[[NUM_COMPACTION_CASES * 64], pl.INT32]],
    USE_BALLOT: pl.constexpr = True,
):
    for step in pl.range(NUM_COMPACTION_CASES):
        valid = pl.tensor.read(valids, [step])
        fl_s = pl.slice(flags, [64], [step * 64])
        idx_s = pl.slice(indices, [2, 32], [step * 2, 0])
        cnt_s = pl.slice(counts, [2], [step * COUNTS_STRIDE])
        rnk_s = pl.slice(ranks, [64], [step * 64])
        idx_s, cnt_s, rnk_s = _COMPACT_WARPS(fl_s, idx_s, cnt_s, rnk_s, valid, USE_BALLOT)
        indices = pl.assemble(indices, idx_s, [step * 2, 0])
        counts = pl.assemble(counts, cnt_s, [step * COUNTS_STRIDE])
        ranks = pl.assemble(ranks, rnk_s, [step * 64])
    return indices, counts, ranks


def compile_collectives(directory: Path, *, entry=collective_entry):
    return entry.compile(
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=str(directory),
            dump_passes=True,
        )
    )


def check_results(integers: torch.Tensor, floats: torch.Tensor, active: int) -> None:
    # Ignore only shuffle destinations whose source was inactive or outside the
    # subgroup. Every unwritten lane must retain its original sentinel.
    expected_i = torch.full_like(integers, -777)
    expected_f = torch.full_like(floats, -777)
    valid_i = torch.ones_like(integers, dtype=torch.bool)
    valid_f = torch.ones_like(floats, dtype=torch.bool)
    for warp in range(2):
        values = [warp * 32 + lane - 40 for lane in range(active)]
        predicates = [value > 0 for value in values]
        bits = sum(1 << lane for lane, pred in enumerate(predicates) if pred)
        if bits >= 1 << 31:
            bits -= 1 << 32
        for lane in range(active):
            tid = warp * 32 + lane
            expected_i[:4, tid] = torch.tensor(
                [
                    all(predicates),
                    any(predicates),
                    len(set(predicates)) == 1,
                    bits,
                ],
                dtype=torch.int32,
            )
            expected_i[8:, tid] = torch.tensor([sum(values), min(values), max(values)])
            expected_f[4:, tid] = torch.tensor([sum(values), min(values), max(values)])
            selections = [
                (expected_i, valid_i, 4, lane // 16 * 16, 32),
                (expected_i, valid_i, 5, lane - 1, 16),
                (expected_i, valid_i, 6, lane + 1, 16),
                (expected_i, valid_i, 7, lane ^ 1, 32),
                (expected_f, valid_f, 0, lane // 16 * 16, 16),
                (expected_f, valid_f, 1, lane - 1, 32),
                (expected_f, valid_f, 2, lane + 1, 32),
                (expected_f, valid_f, 3, lane ^ 1, 16),
            ]
            for expected, valid, row, source, width in selections:
                if 0 <= source < active and source // width == lane // width:
                    expected[row, tid] = values[source]
                else:
                    valid[row, tid] = False
    torch.testing.assert_close(integers[valid_i], expected_i[valid_i], rtol=0, atol=0)
    torch.testing.assert_close(floats[valid_f], expected_f[valid_f], rtol=0, atol=0)


def compile_compaction(directory: Path, use_ballot: bool):
    return _COMPACTION_MODULE["compact"].compile(
        USE_BALLOT=use_ballot,
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=str(directory),
            dump_passes=True,
        ),
    )


def compaction_inputs() -> tuple[torch.Tensor, ...]:
    lanes = torch.arange(64)
    generator = torch.Generator().manual_seed(3404)
    return (
        torch.zeros(64, dtype=torch.int32),
        torch.ones(64, dtype=torch.int32),
        (lanes % 2).to(torch.int32),
        # Both sign bits and both warp boundaries must survive ballot counting.
        ((lanes == 0) | (lanes == 31) | (lanes == 32) | (lanes == 63)).to(torch.int32),
        (lanes < 32).to(torch.int32),
        (lanes >= 32).to(torch.int32),
        # Selection means nonzero, including negative values, not flags == 1.
        torch.randint(-2, 3, (64,), generator=generator, dtype=torch.int32),
    )


def check_compaction(
    flags: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    ranks: torch.Tensor,
    valid: int,
) -> None:
    selected = (flags != 0) & (torch.arange(64) < valid)
    expected_indices = torch.full_like(indices, -777)
    expected_counts = selected.reshape(2, 32).sum(dim=1).to(torch.int32)
    expected_ranks = (
        (selected.reshape(2, 32).cumsum(dim=1) - selected.reshape(2, 32).to(torch.int64))
        .reshape(64)
        .to(torch.int32)
    )
    for warp in range(2):
        ids = torch.arange(warp * 32, (warp + 1) * 32)
        chosen = ids[selected[ids]].to(torch.int32)
        expected_indices[warp, : len(chosen)] = chosen
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(counts, expected_counts, rtol=0, atol=0)
    torch.testing.assert_close(ranks, expected_ranks, rtol=0, atol=0)


def _collective_compare(actual: dict[str, torch.Tensor], _expected: dict[str, torch.Tensor]) -> None:
    for step, active in enumerate(ACTIVE_COUNTS):
        i_slot = actual["integers"][step * 11 : (step + 1) * 11]
        f_slot = actual["floats"][step * 7 : (step + 1) * 7]
        check_results(i_slot, f_slot, active)


def _while_collective_golden(_tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    slots = []
    for active in ACTIVE_COUNTS:
        expected = torch.full((64,), -777, dtype=torch.int32)
        for warp in range(2):
            expected[warp * 32 : warp * 32 + active] = torch.arange(active, dtype=torch.int32) - (active - 1)
        slots.append(expected)
    return torch.cat(slots, dim=0)


def _collective_case() -> st.Case:
    return st.case(
        _collective_sweep_entry,
        inputs={
            "actives": st.tensor(
                (NUM_ACTIVES,),
                pl.INT32,
                init=lambda: torch.tensor(ACTIVE_COUNTS, dtype=torch.int32),
            ),
            "integers": st.full((NUM_ACTIVES * 11, 64), -777, pl.INT32),
            "floats": st.full((NUM_ACTIVES * 7, 64), -777.0, pl.FP32),
        },
        name="simt_collectives_warp",
        golden=lambda _tensors: None,
        compare=_collective_compare,
    )


def _while_collective_case() -> st.Case:
    return st.case(
        _while_collective_sweep_entry,
        inputs={
            "actives": st.tensor(
                (NUM_ACTIVES,),
                pl.INT32,
                init=lambda: torch.tensor(ACTIVE_COUNTS, dtype=torch.int32),
            ),
            "dst": st.full((NUM_ACTIVES * 64,), -777, pl.INT32),
        },
        name="simt_collectives_while",
        golden=_while_collective_golden,
        rtol=0.0,
        atol=0.0,
    )


def _make_compaction_flags() -> torch.Tensor:
    patterns = compaction_inputs()
    return torch.cat([flags for flags in patterns for _ in COMPACTION_VALIDS], dim=0)


def _make_compaction_valids() -> torch.Tensor:
    return torch.tensor(
        [v for _ in range(NUM_COMPACTION_PATTERNS) for v in COMPACTION_VALIDS],
        dtype=torch.int32,
    )


def _compaction_compare(actual: dict[str, torch.Tensor], _expected: dict[str, torch.Tensor]) -> None:
    patterns = compaction_inputs()
    step = 0
    for flags in patterns:
        for valid in COMPACTION_VALIDS:
            idx_s = actual["indices"][step * 2 : (step + 1) * 2]
            cnt_block = actual["counts"][step * COUNTS_STRIDE : (step + 1) * COUNTS_STRIDE]
            rnk_s = actual["ranks"][step * 64 : (step + 1) * 64]
            check_compaction(flags, idx_s, cnt_block[:2], rnk_s, valid)
            assert bool((cnt_block[2:] == -777).all())
            step += 1


def _compaction_case(use_ballot: bool) -> st.Case:
    method = "ballot" if use_ballot else "scan"
    return st.case(
        _compaction_sweep_entry,
        inputs={
            "flags": st.tensor((NUM_COMPACTION_CASES * 64,), pl.INT32, init=_make_compaction_flags),
            "valids": st.tensor((NUM_COMPACTION_CASES,), pl.INT32, init=_make_compaction_valids),
            "indices": st.full((NUM_COMPACTION_CASES * 2, 32), -777, pl.INT32),
            "counts": st.full((NUM_COMPACTION_CASES * COUNTS_STRIDE,), -777, pl.INT32),
            "ranks": st.full((NUM_COMPACTION_CASES * 64,), -777, pl.INT32),
            "USE_BALLOT": use_ballot,
        },
        name=f"simt_compaction_{method}",
        golden=lambda _tensors: None,
        compare=_compaction_compare,
    )


@st.cases(_collective_case(), _while_collective_case())
def test_simt_collectives(case_run: st.CaseRun) -> None:
    case_run.assert_passed()


@st.cases(_compaction_case(True), _compaction_case(False))
def test_simt_compaction(case_run: st.CaseRun) -> None:
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
