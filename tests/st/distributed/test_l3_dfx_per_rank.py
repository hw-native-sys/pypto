# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed st: per-dispatch DFX artifact isolation.

A rank-pinned chip dispatch (``self.add_one(x[r], y[r], device=r)``) runs with a
:class:`~pypto.runtime.RunConfig` that enables the runtime diagnostics
(``enable_dep_gen`` / ``enable_scope_stats``). Each chip collects its own DFX
buffers and the L3 driver namespaces them per dispatch, so the artifacts land
under ``<output_dir>/dfx_outputs/rank{r}/d{k}/`` with no collisions — ``d{k}``
is the card's k-th dispatch, so even multiple dispatches to one card stay
separate. Each rank here runs exactly one dispatch, so the dir is ``d0``:

    dfx_outputs/
      rank0/d0/recording_N/execution_M/deps.json
      rank0/d0/recording_N/execution_M/scope_stats/scope_stats.jsonl
      rank1/d0/recording_N/execution_M/deps.json
      rank1/d0/recording_N/execution_M/scope_stats/scope_stats.jsonl

This exercises the driver wiring (``_make_call_config`` setting the DFX flags +
base ``output_prefix``) and the runtime wiring that splits it into
``/rank{worker}/d{k}`` per dispatch.

``enable_chip_swimlane`` is also covered: on L3 it co-enables dep_gen and emits
``chip_swimlane_records.json`` and ``deps.json`` in separate recordings per
dispatch; onboard it is additionally converted to
``rank{r}/d{k}/merged_swimlane_*.json`` (conversion is skipped on the simulator,
which does not ship the converter's task metadata).
"""

import sys

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st
from pypto.runtime.runner import _dfx_file

ROWS = 16
COLS = 32


def _build_per_rank_program():
    """Build a minimal per-rank ``+ 1`` dispatch program at call time."""

    @pl.program
    class PerRankAddOne:
        @pl.function(type=pl.FunctionType.InCore)
        def add_one(
            self,
            x: pl.Tensor[[ROWS, COLS], pl.FP32],
            y: pl.Out[pl.Tensor[[ROWS, COLS], pl.FP32]],
        ) -> pl.Tensor[[ROWS, COLS], pl.FP32]:
            for row in pl.parallel(ROWS):
                x_row = pl.slice(x, [1, COLS], [row, 0])
                y_row = pl.add(x_row, 1.0)
                y = pl.assemble(y, y_row, [row, 0])
            return y

        @pl.function(type=pl.FunctionType.Orchestration)
        def child(
            self,
            x: pl.Tensor[[ROWS, COLS], pl.FP32],
            y: pl.Out[pl.Tensor[[ROWS, COLS], pl.FP32]],
        ) -> pl.Tensor[[ROWS, COLS], pl.FP32]:
            y = self.add_one(x, y)
            return y

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            x: pl.Tensor[[pl.dynamic("NR"), ROWS, COLS], pl.FP32],
            y: pl.Out[pl.Tensor[[pl.dynamic("NR"), ROWS, COLS], pl.FP32]],
        ):
            # Simpler assigns one DFX directory per rank-pinned dispatch.
            for r in pl.range(pld.world_size()):
                self.child(x[r], y[r], device=r)

    return PerRankAddOne


def _rank_input(n_ranks: int):
    shape = (n_ranks, ROWS, COLS)
    return st.tensor(shape, pl.FP32, init=lambda: torch.randn(shape, dtype=torch.float32))


_CASE_P2 = st.case(
    _build_per_rank_program,
    name="l3_dfx_per_rank_p2",
    inputs={
        "x": _rank_input(2),
        "y": st.zeros((2, ROWS, COLS), pl.FP32),
    },
    golden=lambda t: t["x"] + 1.0,
    atol=1e-8,
)
_CASE_P4 = st.case(
    _build_per_rank_program,
    name="l3_dfx_per_rank_p4",
    inputs={
        "x": _rank_input(4),
        "y": st.zeros((4, ROWS, COLS), pl.FP32),
    },
    golden=lambda t: t["x"] + 1.0,
    atol=1e-8,
)
_RANKS_BY_CASE = {
    "l3_dfx_per_rank_p2": 2,
    "l3_dfx_per_rank_p4": 4,
}


class TestL3DfxPerRank:
    """L3 distributed runtime: DFX artifacts are isolated per dispatch."""

    @pytest.mark.dfx(dep_gen=True, scope_stats=True)
    @st.cases(
        pytest.param(_CASE_P2, marks=pytest.mark.multi_card(2), id="2"),
        pytest.param(_CASE_P4, marks=pytest.mark.multi_card(4), id="4"),
    )
    def test_dfx_artifacts_isolated_per_rank(self, case_run):
        case_run.assert_passed()
        assert case_run.work_dir is not None

        # Each rank's single dispatch owns a distinct ``rank{r}/d0`` subdir with
        # non-empty diagnostic artifacts.
        dfx_base = case_run.work_dir / "dfx_outputs"
        assert dfx_base.is_dir(), f"missing DFX base dir: {dfx_base}"
        n_ranks = _RANKS_BY_CASE[case_run.case.name]
        for r in range(n_ranks):
            disp_dir = dfx_base / f"rank{r}" / "d0"
            assert disp_dir.is_dir(), f"missing per-dispatch DFX dir: {disp_dir}"

            deps = _dfx_file(disp_dir, "deps.json")
            assert deps is not None and deps.stat().st_size > 0, f"empty/missing deps.json for rank {r}"

            scope_stats = _dfx_file(disp_dir, "scope_stats/scope_stats.jsonl")
            assert scope_stats is not None and scope_stats.stat().st_size > 0, (
                f"empty/missing scope_stats.jsonl for rank {r}: {scope_stats}"
            )

    @pytest.mark.multi_card(2)
    @pytest.mark.dfx(swimlane=True)
    @st.cases(
        st.case(
            _build_per_rank_program,
            name="l3_dfx_swimlane_p2",
            inputs={
                "x": _rank_input(2),
                "y": st.zeros((2, ROWS, COLS), pl.FP32),
            },
            golden=lambda t: t["x"] + 1.0,
            atol=1e-8,
        ),
    )
    def test_swimlane_per_rank(self, case_run):
        """Swimlane on L3 co-enables dep_gen and produces per-dispatch records.

        On a real device the records are additionally converted to
        ``rank{r}/d0/merged_swimlane_*.json``; on the simulator conversion is
        skipped (no task metadata), so only the raw records are asserted.
        """
        case_run.assert_passed()
        assert case_run.work_dir is not None

        n_ranks = 2
        platform = case_run.case.platform or (case_run.config.platform if case_run.config is not None else "")
        is_sim = platform.endswith("sim")
        dfx_base = case_run.work_dir / "dfx_outputs"
        for r in range(n_ranks):
            disp_dir = dfx_base / f"rank{r}" / "d0"
            assert (disp_dir / "dispatch_program.json").read_text() == '{"program": "child"}'
            records = _dfx_file(disp_dir, "chip_swimlane_records.json")
            assert records is not None and records.stat().st_size > 0, (
                f"empty/missing chip_swimlane_records.json for rank {r}: {records}"
            )
            # dep_gen is co-enabled so the converter has a task graph.
            deps = _dfx_file(disp_dir, "deps.json")
            assert deps is not None and deps.stat().st_size > 0, f"empty/missing deps.json for rank {r}"

            if not is_sim:
                merged = list(disp_dir.glob("merged_swimlane_*.json"))
                assert merged and merged[0].stat().st_size > 0, (
                    f"missing merged_swimlane_*.json for rank {r} in {disp_dir}"
                )


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
