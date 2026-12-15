# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Boundary-value atomic validation, including native floating CAS comparison."""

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

pytestmark = pytest.mark.platforms("a5", reason="SIMT atomics require A5")
ROOT = Path(__file__).resolve().parents[4]


@pl.jit.aiv
def integer_kernel(
    values: pl.Tensor[[2, 32], pl.INT32],
    state: pl.InOut[pl.Tensor[[4, 32], pl.INT32]],
    old: pl.InOut[pl.Tensor[[8, 32], pl.INT32]],
    copied: pl.Out[pl.Tensor[[4, 32], pl.INT32]],
):
    tile = pl.load(state, (0, 0), (4, 32))
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        update = pl.simt.load(values, (0, tid))
        compare = pl.simt.load(values, (1, tid))
        previous = pl.simt.atomic_add(state, (0, tid), update)
        pl.simt.store(old, (0, tid), previous)
        previous = pl.simt.atomic_min(state, (1, tid), update)
        pl.simt.store(old, (1, tid), previous)
        previous = pl.simt.atomic_max(state, (2, tid), update)
        pl.simt.store(old, (2, tid), previous)
        previous = pl.simt.atomic_cas(state, (3, tid), compare, update)
        pl.simt.store(old, (3, tid), previous)
        previous = pl.simt.atomic_add(tile, (0, tid), update)
        pl.simt.store(old, (4, tid), previous)
        previous = pl.simt.atomic_min(tile, (1, tid), update)
        pl.simt.store(old, (5, tid), previous)
        previous = pl.simt.atomic_max(tile, (2, tid), update)
        pl.simt.store(old, (6, tid), previous)
        previous = pl.simt.atomic_cas(tile, (3, tid), compare, update)
        pl.simt.store(old, (7, tid), previous)
    pl.store(tile, (0, 0), copied)
    return state, old, copied


@pl.jit
def integer_entry(
    values: pl.Tensor[[2, 32], pl.INT32],
    state: pl.InOut[pl.Tensor[[4, 32], pl.INT32]],
    old: pl.InOut[pl.Tensor[[8, 32], pl.INT32]],
    copied: pl.Out[pl.Tensor[[4, 32], pl.INT32]],
):
    return integer_kernel(values, state, old, copied)


@pl.jit.aiv
def floating_kernel(
    values: pl.Tensor[[2, 32], pl.FP32],
    state: pl.InOut[pl.Tensor[[4, 32], pl.FP32]],
    old: pl.InOut[pl.Tensor[[8, 32], pl.FP32]],
    copied: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
):
    tile = pl.load(state, (0, 0), (4, 32))
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        update = pl.simt.load(values, (0, tid))
        compare = pl.simt.load(values, (1, tid))
        previous = pl.simt.atomic_add(state, (0, tid), update)
        pl.simt.store(old, (0, tid), previous)
        previous = pl.simt.atomic_min(state, (1, tid), update)
        pl.simt.store(old, (1, tid), previous)
        previous = pl.simt.atomic_max(state, (2, tid), update)
        pl.simt.store(old, (2, tid), previous)
        previous = pl.simt.atomic_cas(state, (3, tid), compare, update)
        pl.simt.store(old, (3, tid), previous)
        previous = pl.simt.atomic_add(tile, (0, tid), update)
        pl.simt.store(old, (4, tid), previous)
        previous = pl.simt.atomic_min(tile, (1, tid), update)
        pl.simt.store(old, (5, tid), previous)
        previous = pl.simt.atomic_max(tile, (2, tid), update)
        pl.simt.store(old, (6, tid), previous)
        previous = pl.simt.atomic_cas(tile, (3, tid), compare, update)
        pl.simt.store(old, (7, tid), previous)
    pl.store(tile, (0, 0), copied)
    return state, old, copied


@pl.jit
def floating_entry(
    values: pl.Tensor[[2, 32], pl.FP32],
    state: pl.InOut[pl.Tensor[[4, 32], pl.FP32]],
    old: pl.InOut[pl.Tensor[[8, 32], pl.FP32]],
    copied: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
):
    return floating_kernel(values, state, old, copied)


def compile_case(directory: Path, *, entry=integer_entry):
    return entry.compile(
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=str(directory),
            dump_passes=True,
        )
    )


def _integer_seed() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    initial = torch.tensor([-(2**31), 2**31 - 1, -1, 0, 1, 100, -100, 17], dtype=torch.int32).repeat(4)
    updates = torch.tensor([-1, 1, 1, -1, -(2**31), 2**31 - 1, -200, 19], dtype=torch.int32).repeat(4)
    compares = initial.clone()
    compares[1::2] = 1234
    return initial, updates, compares


def _integer_golden(_tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    initial, updates, compares = _integer_seed()
    expected = torch.stack(
        [
            initial + updates,
            torch.minimum(initial, updates),
            torch.maximum(initial, updates),
            torch.where(initial == compares, updates, initial),
        ]
    )
    return {
        "state": expected,
        "old": initial.repeat(8, 1),
        "copied": expected.clone(),
    }


def _floating_seed() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    initial_bits = torch.tensor(
        [0, -2147483648, 0x7FC00001, 0x7FC00002, 0x7F800000, -8388608, 0x3F800000, -1082130432],
        dtype=torch.int32,
    ).repeat(4)
    initial_f = initial_bits.view(torch.float32)
    updates_f = torch.tensor(
        [-0.0, 0.0, 2.0, float("nan"), -float("inf"), float("inf"), float("nan"), 2.0],
        dtype=torch.float32,
    ).repeat(4)
    compares_bits = initial_bits.clone()
    compares_bits[0::8] = -2147483648
    compares_bits[1::8] = 0
    compares_bits[3::8] = 0x7FC00001
    return initial_bits, initial_f, updates_f, compares_bits


def _floating_golden(_tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    initial_bits, initial_f, updates_f, compares_bits = _floating_seed()
    expected_cas = torch.where(initial_bits == compares_bits, updates_f.view(torch.int32), initial_bits).view(
        torch.float32
    )
    expected_min = torch.tensor(
        [-0.0, -0.0, 2.0, float("nan"), -float("inf"), -float("inf"), 1.0, -1.0],
        dtype=torch.float32,
    ).repeat(4)
    expected_max = torch.tensor(
        [0.0, 0.0, 2.0, float("nan"), float("inf"), float("inf"), 1.0, 2.0],
        dtype=torch.float32,
    ).repeat(4)
    expected_state = torch.stack([initial_f + updates_f, expected_min, expected_max, expected_cas])
    return {
        "state": expected_state,
        "old": initial_bits.repeat(8, 1).view(torch.float32),
        "copied": expected_state.clone(),
    }


def _floating_compare(actual: dict[str, torch.Tensor], _expected: dict[str, torch.Tensor]) -> None:
    initial_bits, initial_f, updates_f, compares_bits = _floating_seed()
    state_f = actual["state"]
    old_f = actual["old"]
    copied_f = actual["copied"]

    torch.testing.assert_close(old_f.view(torch.int32), initial_bits.repeat(8, 1), rtol=0, atol=0)
    torch.testing.assert_close(state_f.view(torch.int32), copied_f.view(torch.int32), rtol=0, atol=0)
    # A5 CAS compares representations: opposite signed zeros do not match,
    # equal NaN payloads match, and distinct NaN payloads do not match.
    expected_cas = torch.where(initial_bits == compares_bits, updates_f.view(torch.int32), initial_bits)
    torch.testing.assert_close(state_f[3].view(torch.int32), expected_cas, rtol=0, atol=0)
    # Add may canonicalize NaN payloads; only the numerical result matters.
    torch.testing.assert_close(state_f[0], initial_f + updates_f, rtol=0, atol=0, equal_nan=True)
    expected_min = torch.tensor(
        [-0.0, -0.0, 2.0, float("nan"), -float("inf"), -float("inf"), 1.0, -1.0],
        dtype=torch.float32,
    ).repeat(4)
    expected_max = torch.tensor(
        [0.0, 0.0, 2.0, float("nan"), float("inf"), float("inf"), 1.0, 2.0],
        dtype=torch.float32,
    ).repeat(4)
    for got, exp_f in ((state_f[1], expected_min), (state_f[2], expected_max)):
        torch.testing.assert_close(got, exp_f, rtol=0, atol=0, equal_nan=True)
        zero = exp_f == 0
        torch.testing.assert_close(got[zero].view(torch.int32), exp_f[zero].view(torch.int32), rtol=0, atol=0)


def _integer_edges_case() -> st.Case:
    return st.case(
        integer_entry,
        inputs={
            "values": st.tensor(
                (2, 32),
                pl.INT32,
                init=lambda: torch.stack(_integer_seed()[1:3]),
            ),
            "state": st.tensor((4, 32), pl.INT32, init=lambda: _integer_seed()[0].repeat(4, 1)),
            "old": st.zeros((8, 32), pl.INT32),
            "copied": st.tensor((4, 32), pl.INT32, init=lambda: _integer_seed()[0].repeat(4, 1)),
        },
        name="simt_atomic_edges_integer",
        golden=_integer_golden,
        rtol=0.0,
        atol=0.0,
    )


def _floating_edges_case() -> st.Case:
    return st.case(
        floating_entry,
        inputs={
            "values": st.tensor(
                (2, 32),
                pl.FP32,
                init=lambda: torch.stack([_floating_seed()[2], _floating_seed()[3].view(torch.float32)]),
            ),
            "state": st.tensor((4, 32), pl.FP32, init=lambda: _floating_seed()[1].repeat(4, 1)),
            "old": st.zeros((8, 32), pl.FP32),
            "copied": st.tensor((4, 32), pl.FP32, init=lambda: _floating_seed()[1].repeat(4, 1)),
        },
        name="simt_atomic_edges_floating",
        golden=_floating_golden,
        compare=_floating_compare,
    )


@st.cases(_integer_edges_case(), _floating_edges_case())
def test_simt_atomic_edges_onboard(case_run: st.CaseRun) -> None:
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
