# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numerical coverage for single-level static and runtime-bound local pipelines."""

from collections.abc import Callable

import pypto.language as pl
import pytest
import torch
from harness import st

from tests.software_pipeline_cases import make_epilogue

_DYNAMIC_TRIPS = (-4611686018427387905, -1, 0, 1, 2, 3, 65)
_STATIC_CAPACITY = 9
_STATIC_TRIPS = 7
_STATIC_STAGE = 3


@pl.jit
def dynamic_pipeline(
    x: pl.Tensor[[144, 64], pl.FP32],
    stop: pl.Scalar[pl.INDEX],
    y: pl.InOut[pl.Tensor[[144, 64], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        for i in pl.pipeline(2, stop, 2, stage=3):
            tile = pl.load(x, [i, 0], [1, 64])
            y = pl.store(pl.add(tile, 0.25), [i, 0], y)
    return y


@pl.jit
def binary_pipeline(
    x: pl.Tensor[[_STATIC_CAPACITY, 1024], pl.FP32],
    z: pl.Tensor[[_STATIC_CAPACITY, 1024], pl.FP32],
    y: pl.InOut[pl.Tensor[[_STATIC_CAPACITY, 1024], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        for row in pl.pipeline(_STATIC_TRIPS, stage=_STATIC_STAGE):
            a = pl.load(x, [row, 0], [1, 1024])
            b = pl.load(z, [row, 0], [1, 1024])
            pl.store(pl.add(pl.add(a, b), 0.25), [row, 0], y)
    return y


def _dynamic_pipeline_golden(stop: int) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
    def _golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        expected = tensors["y"].clone()
        expected[2:stop:2] = tensors["x"][2:stop:2] + 0.25
        return expected

    return _golden


def _make_static_pipeline_xz() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(2026)
    x = torch.randn((_STATIC_CAPACITY, 1024), generator=generator)
    z = torch.randn((_STATIC_CAPACITY, 1024), generator=generator)
    return x, z


def _static_pipeline_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    expected = tensors["y"].clone()
    expected[:_STATIC_TRIPS] = tensors["x"][:_STATIC_TRIPS] + tensors["z"][:_STATIC_TRIPS] + 0.25
    return expected


def _make_epilogue_inputs(capacity: int) -> Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    def _build() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        generator = torch.Generator().manual_seed(2026)
        acc = torch.randint(-127, 128, (capacity * 64, 64), generator=generator, dtype=torch.int32)
        scale = torch.randn((capacity * 64, 1), generator=generator)
        coef = torch.randn((1, 64), generator=generator)
        return acc, scale, coef

    return _build


def _epilogue_golden(active: int) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
    def _golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        expected = tensors["out"].clone()
        rows = active * 64
        expected[:rows] = (tensors["acc"][:rows].float().clamp_min(0) * tensors["coef"]).sum(
            dim=1, keepdim=True
        ) * tensors["scale"][:rows]
        return expected

    return _golden


@st.cases(
    *[
        pytest.param(
            st.case(
                dynamic_pipeline,
                inputs={
                    "x": st.arange(144 * 64, dtype=pl.FP32, shape=(144, 64)),
                    "stop": 2 + trips * 2,
                    "y": st.full((144, 64), -777.0, pl.FP32),
                },
                name=f"dynamic_pipeline_trips_{trips}",
                golden=_dynamic_pipeline_golden(2 + trips * 2),
                rtol=0,
                atol=0,
            ),
            marks=pytest.mark.compile(enable_software_pipeline=True),
        )
        for trips in _DYNAMIC_TRIPS
    ]
)
def test_runtime_pipeline_preserves_unwritten_rows(case_run: st.CaseRun) -> None:
    """Check wraparound, nonzero start/step, empty loops and guarded tails."""
    case_run.assert_passed()


@st.cases(
    *[
        pytest.param(
            st.case(
                binary_pipeline,
                inputs={
                    ("x", "z"): _make_static_pipeline_xz,
                    "y": st.full((_STATIC_CAPACITY, 1024), -777.0, pl.FP32),
                },
                name=f"static_binary_pipeline_sw_{int(software)}",
                golden=_static_pipeline_golden,
                rtol=0,
                atol=0,
            ),
            # The default non-pipelined path uses Buffer IR. Force Tile IR in both
            # variants so numerical differences isolate scheduling and slot reuse.
            marks=pytest.mark.compile(enable_buffer_ir=False, enable_software_pipeline=software),
        )
        for software in (False, True)
    ]
)
def test_static_pipeline_reuses_slots_without_touching_tail(case_run: st.CaseRun) -> None:
    """Check two-input slot wraparound and untouched output rows."""
    case_run.assert_passed()


@st.cases(
    *[
        pytest.param(
            st.case(
                make_epilogue(capacity, dynamic),
                inputs={
                    ("acc", "scale", "coef"): _make_epilogue_inputs(capacity),
                    "n": active,
                    "out": st.full((capacity * 64, 1), -777.0, pl.FP32),
                },
                name=f"score_epilogue_cap{capacity}_act{active}_dyn{int(dynamic)}_sw{int(software)}",
                golden=_epilogue_golden(active),
                rtol=2e-5,
                atol=2e-4,
            ),
            marks=pytest.mark.compile(enable_buffer_ir=False, enable_software_pipeline=software),
        )
        for capacity, active, dynamic in ((3, 3, False), (3, 2, True))
        for software in (False, True)
    ]
)
def test_score_epilogue_keeps_reduction_workspace_values(case_run: st.CaseRun) -> None:
    """Validate cast, broadcast, workspace reduction and inactive output canaries."""
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
