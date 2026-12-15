# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Atomic old values, contention and UB barrier visibility on the public JIT path."""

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
TRIALS = 3


@pl.jit.aiv
def atomic_kernel(
    integers: pl.InOut[pl.Tensor[[6, 32], pl.INT32]],
    floats: pl.InOut[pl.Tensor[[6, 32], pl.FP32]],
    old_i: pl.InOut[pl.Tensor[[5, 32], pl.INT32]],
    old_f: pl.InOut[pl.Tensor[[5, 32], pl.FP32]],
    old_ub: pl.InOut[pl.Tensor[[5, 32], pl.INT32]],
    old_ubf: pl.InOut[pl.Tensor[[5, 32], pl.FP32]],
    ub_out: pl.Out[pl.Tensor[[6, 32], pl.INT32]],
    ubf_out: pl.Out[pl.Tensor[[6, 32], pl.FP32]],
):
    ub = pl.load(integers, (0, 0), (6, 32))
    ubf = pl.load(floats, (0, 0), (6, 32))
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        vi = tid + pl.const(1, pl.INT32)
        vf = pl.cast(vi, pl.FP32)
        previous = pl.simt.atomic_add(integers, (0, 0), vi)
        pl.simt.store(old_i, (0, tid), previous)
        previous = pl.simt.atomic_min(integers, (1, 0), vi)
        pl.simt.store(old_i, (1, tid), previous)
        previous = pl.simt.atomic_max(integers, (2, 0), vi)
        pl.simt.store(old_i, (2, tid), previous)
        previous = pl.simt.atomic_exch(integers, (3, 0), vi)
        pl.simt.store(old_i, (3, tid), previous)
        previous = pl.simt.atomic_cas(integers, (4, 0), pl.const(0, pl.INT32), vi)
        pl.simt.store(old_i, (4, tid), previous)
        pl.simt.atomic_add(integers, (5, 0), pl.const(1, pl.INT32))
        previous = pl.simt.atomic_add(floats, (0, 0), vf)
        pl.simt.store(old_f, (0, tid), previous)
        previous = pl.simt.atomic_min(floats, (1, 0), vf)
        pl.simt.store(old_f, (1, tid), previous)
        previous = pl.simt.atomic_max(floats, (2, 0), vf)
        pl.simt.store(old_f, (2, tid), previous)
        previous = pl.simt.atomic_exch(floats, (3, 0), vf)
        pl.simt.store(old_f, (3, tid), previous)
        previous = pl.simt.atomic_cas(floats, (4, 0), pl.const(0.0, pl.FP32), vf)
        pl.simt.store(old_f, (4, tid), previous)
        pl.simt.atomic_add(floats, (5, 0), pl.const(1.0, pl.FP32))
        previous = pl.simt.atomic_add(ub, (0, 0), vi)
        pl.simt.store(old_ub, (0, tid), previous)
        previous = pl.simt.atomic_min(ub, (1, 0), vi)
        pl.simt.store(old_ub, (1, tid), previous)
        previous = pl.simt.atomic_max(ub, (2, 0), vi)
        pl.simt.store(old_ub, (2, tid), previous)
        previous = pl.simt.atomic_exch(ub, (3, 0), vi)
        pl.simt.store(old_ub, (3, tid), previous)
        previous = pl.simt.atomic_cas(ub, (4, 0), pl.const(0, pl.INT32), vi)
        pl.simt.store(old_ub, (4, tid), previous)
        pl.simt.atomic_add(ub, (5, 0), pl.const(1, pl.INT32))
        previous = pl.simt.atomic_add(ubf, (0, 0), vf)
        pl.simt.store(old_ubf, (0, tid), previous)
        previous = pl.simt.atomic_min(ubf, (1, 0), vf)
        pl.simt.store(old_ubf, (1, tid), previous)
        previous = pl.simt.atomic_max(ubf, (2, 0), vf)
        pl.simt.store(old_ubf, (2, tid), previous)
        previous = pl.simt.atomic_exch(ubf, (3, 0), vf)
        pl.simt.store(old_ubf, (3, tid), previous)
        previous = pl.simt.atomic_cas(ubf, (4, 0), pl.const(0.0, pl.FP32), vf)
        pl.simt.store(old_ubf, (4, tid), previous)
        pl.simt.atomic_add(ubf, (5, 0), pl.const(1.0, pl.FP32))
        pl.simt.threadfence()
        pl.simt.threadfence_block()
    pl.store(ub, (0, 0), ub_out)
    pl.store(ubf, (0, 0), ubf_out)
    return integers, floats, old_i, old_f, old_ub, old_ubf, ub_out, ubf_out


@pl.jit
def atomic_entry(
    integers: pl.InOut[pl.Tensor[[6, 32], pl.INT32]],
    floats: pl.InOut[pl.Tensor[[6, 32], pl.FP32]],
    old_i: pl.InOut[pl.Tensor[[5, 32], pl.INT32]],
    old_f: pl.InOut[pl.Tensor[[5, 32], pl.FP32]],
    old_ub: pl.InOut[pl.Tensor[[5, 32], pl.INT32]],
    old_ubf: pl.InOut[pl.Tensor[[5, 32], pl.FP32]],
    ub_out: pl.Out[pl.Tensor[[6, 32], pl.INT32]],
    ubf_out: pl.Out[pl.Tensor[[6, 32], pl.FP32]],
):
    return atomic_kernel(integers, floats, old_i, old_f, old_ub, old_ubf, ub_out, ubf_out)


@pl.jit
def _atomic_sweep_entry(
    integers: pl.InOut[pl.Tensor[[TRIALS * 6, 32], pl.INT32]],
    floats: pl.InOut[pl.Tensor[[TRIALS * 6, 32], pl.FP32]],
    old_i: pl.InOut[pl.Tensor[[TRIALS * 5, 32], pl.INT32]],
    old_f: pl.InOut[pl.Tensor[[TRIALS * 5, 32], pl.FP32]],
    old_ub: pl.InOut[pl.Tensor[[TRIALS * 5, 32], pl.INT32]],
    old_ubf: pl.InOut[pl.Tensor[[TRIALS * 5, 32], pl.FP32]],
    ub_out: pl.Out[pl.Tensor[[TRIALS * 6, 32], pl.INT32]],
    ubf_out: pl.Out[pl.Tensor[[TRIALS * 6, 32], pl.FP32]],
):
    for t in pl.range(TRIALS):
        int_s = pl.slice(integers, [6, 32], [t * 6, 0])
        flt_s = pl.slice(floats, [6, 32], [t * 6, 0])
        oi_s = pl.slice(old_i, [5, 32], [t * 5, 0])
        of_s = pl.slice(old_f, [5, 32], [t * 5, 0])
        oub_s = pl.slice(old_ub, [5, 32], [t * 5, 0])
        oubf_s = pl.slice(old_ubf, [5, 32], [t * 5, 0])
        uo_s = pl.slice(ub_out, [6, 32], [t * 6, 0])
        ufo_s = pl.slice(ubf_out, [6, 32], [t * 6, 0])
        int_s, flt_s, oi_s, of_s, oub_s, oubf_s, uo_s, ufo_s = atomic_kernel(
            int_s, flt_s, oi_s, of_s, oub_s, oubf_s, uo_s, ufo_s
        )
        integers = pl.assemble(integers, int_s, [t * 6, 0])
        floats = pl.assemble(floats, flt_s, [t * 6, 0])
        old_i = pl.assemble(old_i, oi_s, [t * 5, 0])
        old_f = pl.assemble(old_f, of_s, [t * 5, 0])
        old_ub = pl.assemble(old_ub, oub_s, [t * 5, 0])
        old_ubf = pl.assemble(old_ubf, oubf_s, [t * 5, 0])
        ub_out = pl.assemble(ub_out, uo_s, [t * 6, 0])
        ubf_out = pl.assemble(ubf_out, ufo_s, [t * 6, 0])
    return integers, floats, old_i, old_f, old_ub, old_ubf, ub_out, ubf_out


@pl.jit.aiv
def barrier_kernel(
    src: pl.Tensor[[1, 128], pl.INT32],
    dst: pl.InOut[pl.Tensor[[1, 128], pl.INT32]],
    published: pl.InOut[pl.Tensor[[1, 128], pl.INT32]],
    copied: pl.Out[pl.Tensor[[1, 128], pl.INT32]],
):
    tile = pl.load(src, (0, 0), (1, 128))
    with pl.simt_scope(dims=(128, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        pl.simt.store(tile, (0, tid), tid)
        pl.simt.store(published, (0, tid), tid)
        pl.simt.threadfence()
        pl.simt.threadfence_block()
        pl.simt.syncthreads()
        # Read a different warp's write only after the block rendezvous.
        neighbor = pl.simt.load(tile, (0, (tid + 32) % 128))
        gm_neighbor = pl.simt.load(published, (0, (tid + 32) % 128), l1cache="uncache")
        pl.simt.store(dst, (0, tid), neighbor + gm_neighbor)
        pl.simt.threadfence()
    # Outer MTE visibility is the launch protocol's responsibility.
    pl.store(tile, (0, 0), copied)
    return dst, published, copied


@pl.jit
def barrier_entry(
    src: pl.Tensor[[1, 128], pl.INT32],
    dst: pl.InOut[pl.Tensor[[1, 128], pl.INT32]],
    published: pl.InOut[pl.Tensor[[1, 128], pl.INT32]],
    copied: pl.Out[pl.Tensor[[1, 128], pl.INT32]],
):
    return barrier_kernel(src, dst, published, copied)


@pl.jit
def _barrier_sweep_entry(
    src: pl.Tensor[[TRIALS, 128], pl.INT32],
    dst: pl.InOut[pl.Tensor[[TRIALS, 128], pl.INT32]],
    published: pl.InOut[pl.Tensor[[TRIALS, 128], pl.INT32]],
    copied: pl.Out[pl.Tensor[[TRIALS, 128], pl.INT32]],
):
    for t in pl.range(TRIALS):
        src_s = pl.slice(src, [1, 128], [t, 0])
        dst_s = pl.slice(dst, [1, 128], [t, 0])
        pub_s = pl.slice(published, [1, 128], [t, 0])
        cop_s = pl.slice(copied, [1, 128], [t, 0])
        dst_s, pub_s, cop_s = barrier_kernel(src_s, dst_s, pub_s, cop_s)
        dst = pl.assemble(dst, dst_s, [t, 0])
        published = pl.assemble(published, pub_s, [t, 0])
        copied = pl.assemble(copied, cop_s, [t, 0])
    return dst, published, copied


def compile_case(directory: Path, *, entry=atomic_entry):
    return entry.compile(
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=str(directory),
            dump_passes=True,
        )
    )


def check_atomics(state: torch.Tensor, old: torch.Tensor) -> None:
    assert state[0, 0].item() == 528
    assert state[1, 0].item() == 1
    assert state[2, 0].item() == 32
    assert state[5, 0].item() == 32
    # Add returns the serialized prefix sums; the first old value is zero.
    assert old[0].min().item() == 0
    assert old[0].unique().numel() == 32
    assert bool(((old[1] >= 1) & (old[1] <= 100)).all())
    assert bool(((old[2] >= -100) & (old[2] <= 32)).all())
    # Exchange serializes a permutation, with one final value left in storage.
    values = torch.cat((old[3], state[3, :1])).sort().values
    expected = torch.tensor([-1, *range(1, 33)], dtype=state.dtype)
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    # Exactly one CAS succeeds; failures all return the winning replacement.
    winner = state[4, 0].item()
    assert 1 <= winner <= 32
    assert (old[4] == 0).sum().item() == 1
    assert bool(((old[4] == 0) | (old[4] == winner)).all())
    assert bool((state[:, 1:] == -777).all())


def _make_initial_state(dtype: torch.dtype) -> torch.Tensor:
    state = torch.full((TRIALS, 6, 32), -777, dtype=dtype)
    seed = torch.tensor([0, 100, -100, -1, 0, 0], dtype=dtype)
    state[:, :, 0] = seed
    return state.reshape(TRIALS * 6, 32)


def _compare_atomics(actual: dict[str, torch.Tensor], _expected: dict[str, torch.Tensor]) -> None:
    for t in range(TRIALS):
        s_rows = slice(t * 6, (t + 1) * 6)
        o_rows = slice(t * 5, (t + 1) * 5)
        for state, old in (
            (actual["integers"][s_rows], actual["old_i"][o_rows]),
            (actual["floats"][s_rows], actual["old_f"][o_rows]),
            (actual["ub_out"][s_rows], actual["old_ub"][o_rows]),
            (actual["ubf_out"][s_rows], actual["old_ubf"][o_rows]),
        ):
            check_atomics(state, old)


def _atomic_case() -> st.Case:
    return st.case(
        _atomic_sweep_entry,
        inputs={
            "integers": st.tensor((TRIALS * 6, 32), pl.INT32, init=lambda: _make_initial_state(torch.int32)),
            "floats": st.tensor((TRIALS * 6, 32), pl.FP32, init=lambda: _make_initial_state(torch.float32)),
            "old_i": st.full((TRIALS * 5, 32), -777, pl.INT32),
            "old_f": st.full((TRIALS * 5, 32), -777.0, pl.FP32),
            "old_ub": st.full((TRIALS * 5, 32), -777, pl.INT32),
            "old_ubf": st.full((TRIALS * 5, 32), -777.0, pl.FP32),
            "ub_out": st.empty((TRIALS * 6, 32), pl.INT32),
            "ubf_out": st.empty((TRIALS * 6, 32), pl.FP32),
        },
        name="simt_atomics_contention",
        golden=lambda _tensors: None,
        compare=_compare_atomics,
    )


def _barrier_golden(_tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    lanes = torch.arange(128, dtype=torch.int32)
    neighbor_sum = (2 * ((lanes + 32) % 128)).unsqueeze(0).repeat(TRIALS, 1)
    direct = lanes.unsqueeze(0).repeat(TRIALS, 1)
    return {
        "dst": neighbor_sum,
        "published": direct,
        "copied": direct,
    }


def _barrier_case() -> st.Case:
    return st.case(
        _barrier_sweep_entry,
        inputs={
            "src": st.full((TRIALS, 128), -777, pl.INT32),
            "dst": st.full((TRIALS, 128), -777, pl.INT32),
            "published": st.full((TRIALS, 128), -777, pl.INT32),
            "copied": st.full((TRIALS, 128), -777, pl.INT32),
        },
        name="simt_atomics_barrier",
        golden=_barrier_golden,
        rtol=0.0,
        atol=0.0,
    )


@st.cases(_atomic_case(), _barrier_case())
def test_simt_atomics_onboard(case_run: st.CaseRun) -> None:
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
