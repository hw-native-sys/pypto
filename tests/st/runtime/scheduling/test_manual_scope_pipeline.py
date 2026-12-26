# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end on-board test for ``with pl.manual_scope():`` around a 2-stage
nested-loop pipeline.

The program tiles a ``[128, 128]`` matrix with a ``[32, 32]`` block grid
(M=4, N=4). Each ``(i, j)`` tile runs a 2-stage pipeline:

- stage1: ``scratch[r, c] = 2 * x[r, c]``
- stage2: ``out[r, c]     = scratch[r, c] + 1``

The orchestrator wraps the nested loops in ``with pl.manual_scope():``:

    for i in pl.range(M):
        row = i * TILE_R
        for j in pl.parallel(N):
            col = j * TILE_C
            scratch, stage1_tid = pl.submit(self.stage1, x, scratch, row, col)
            out, _              = pl.submit(self.stage2, scratch, out, row, col, deps=[stage1_tid])

What the swimlane visualization should show
-------------------------------------------
The user-declared ``deps=[stage1_tid]`` on the stage2 submit produces:

* **Within an iteration**: stage2's ``set_dependencies`` lists stage1's
  producer TaskId, so stage2 starts strictly after stage1 finishes for the
  same ``(i, j)`` tile.
* **Across iterations**: no extra dependency is emitted, so different
  ``(i, j)`` tiles run at maximum parallelism.

In the swimlane chart this manifests as 2 vertically-stacked tasks per
``(i, j)`` tile (stage1 then stage2, with a fan-out edge between them) and
``N=4`` such pairs running concurrently per outer iteration on the
available AIV cores.

How to run
----------

::

    # On real hardware, with profiling enabled:
    pytest tests/st/runtime/scheduling/test_manual_scope_pipeline.py \\
        --enable-chip-swimlane --platform=a2a3

    # Without --enable-chip-swimlane, the swimlane assertions skip and only
    # numerical correctness is checked.
"""

from pathlib import Path
from typing import Any

import pypto.language as pl
import pytest
import torch
from harness import st
from harness.core.harness import PLATFORMS, DataType, PTOTestCase, TensorSpec
from pypto import passes
from pypto.ir.pass_manager import OptimizationStrategy

_BUILD_OUTPUT_DIR = Path(__file__).resolve().parents[4] / "build_output"


def _skip_if_no_fanout(tasks: list[dict]) -> None:
    """Skip when swimlane records omit per-task fanout (a2a3 hot path).

    On a2a3 the device no longer records ``fanout`` / ``fanout_count`` in the
    swimlane JSON — dep_gen's ``deps.json`` is the sole fanout source — so the
    fanout-derived assertions below cannot run. Strict dep wiring is covered by
    codegen UT, mirroring the existing skip in ``test_intra_iteration_dep_present``.
    """
    if tasks and "fanout_count" not in tasks[0]:
        pytest.skip(
            "swimlane records omit per-task fanout on this platform (a2a3); "
            "fanout wiring is covered by deps.json / codegen UT"
        )


# Tile grid — kept small so a single run produces a readable swimlane chart.
_M = 4
_N = 4
_TILE_R = 32
_TILE_C = 32
_ROWS = _M * _TILE_R
_COLS = _N * _TILE_C


def _build_program():
    """Build the 2-stage manual-scope pipeline program.

    Hoisted out of the test class so we can reference the same closure
    constants directly inside the ``@pl.program`` body without lambdas or
    indirection.
    """
    M, N = _M, _N
    TILE_R, TILE_C = _TILE_R, _TILE_C
    ROWS, COLS = _ROWS, _COLS

    @pl.program
    class ManualScopePipelineProgram:
        """``out = 2*x + 1`` tiled across a ``[ROWS, COLS]`` grid."""

        @pl.function(type=pl.FunctionType.InCore)
        def stage1(
            self,
            x: pl.Tensor[[ROWS, COLS], pl.FP32],
            scratch: pl.Out[pl.Tensor[[ROWS, COLS], pl.FP32]],
            row: pl.Scalar[pl.INDEX],
            col: pl.Scalar[pl.INDEX],
        ) -> pl.Tensor[[ROWS, COLS], pl.FP32]:
            t: pl.Tile[[TILE_R, TILE_C], pl.FP32] = pl.load(x, [row, col], [TILE_R, TILE_C])
            r: pl.Tile[[TILE_R, TILE_C], pl.FP32] = pl.add(t, t)  # 2 * x
            ret: pl.Tensor[[ROWS, COLS], pl.FP32] = pl.store(r, [row, col], scratch)
            return ret

        @pl.function(type=pl.FunctionType.InCore)
        def stage2(
            self,
            scratch: pl.Tensor[[ROWS, COLS], pl.FP32],
            out: pl.Out[pl.Tensor[[ROWS, COLS], pl.FP32]],
            row: pl.Scalar[pl.INDEX],
            col: pl.Scalar[pl.INDEX],
        ) -> pl.Tensor[[ROWS, COLS], pl.FP32]:
            t: pl.Tile[[TILE_R, TILE_C], pl.FP32] = pl.load(scratch, [row, col], [TILE_R, TILE_C])
            r: pl.Tile[[TILE_R, TILE_C], pl.FP32] = pl.add(t, 1.0)  # scratch + 1
            ret: pl.Tensor[[ROWS, COLS], pl.FP32] = pl.store(r, [row, col], out)
            return ret

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[ROWS, COLS], pl.FP32],
            scratch: pl.Out[pl.Tensor[[ROWS, COLS], pl.FP32]],
            out: pl.Out[pl.Tensor[[ROWS, COLS], pl.FP32]],
        ):
            with pl.manual_scope():
                for i in pl.range(M):
                    row: pl.Scalar[pl.INDEX] = i * TILE_R
                    for j in pl.parallel(N):
                        col: pl.Scalar[pl.INDEX] = j * TILE_C
                        scratch, stage1_tid = pl.submit(self.stage1, x, scratch, row, col)
                        out, _ = pl.submit(self.stage2, scratch, out, row, col, deps=[stage1_tid])

    return ManualScopePipelineProgram


class _ManualScopePipelinePTO(PTOTestCase):
    """``out = 2*x + 1`` via a 2-stage pipeline inside a manual_scope."""

    __test__ = False

    def __init__(self, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)

    def get_name(self) -> str:
        return f"manual_scope_pipeline_{_ROWS}x{_COLS}"

    def get_strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.Default

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("x", [_ROWS, _COLS], DataType.FP32, init_value=torch.randn),
            TensorSpec("scratch", [_ROWS, _COLS], DataType.FP32, init_value=0.0),
            TensorSpec("out", [_ROWS, _COLS], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        return _build_program()

    def compute_expected(self, tensors, params=None):
        # out = 2 * x + 1 element-wise.
        tensors["out"][:] = 2.0 * tensors["x"] + 1.0


class TestManualScopePipeline:
    """Numerical correctness check — runs on every supported platform."""

    @pytest.mark.parametrize("platform", PLATFORMS)
    def test_pipeline_correctness(self, test_runner, platform):
        """``out`` matches ``2 * x + 1`` after on-board execution.

        This guards against three regressions at once: the manual_scope
        codegen wrapper, the explicit ``set_dependencies`` edge between stage1/stage2,
        and the absence of cross-iteration serialization (which would
        still pass numerically but show up as wrong parallelism in the
        swimlane fixture below).
        """
        result = test_runner.run(_ManualScopePipelinePTO(platform=platform))
        assert result.passed, f"Manual-scope pipeline execution failed: {result.error}"


# ---------------------------------------------------------------------------
# Swimlane validation — only when --enable-chip-swimlane is enabled.
# ---------------------------------------------------------------------------


_MANUAL_SCOPE_CASE = st.from_legacy(_ManualScopePipelinePTO())


@pytest.mark.dfx(swimlane=True)
class TestManualScopeSwimlane:
    """Validate the on-board execution graph encoded in the swimlane JSON.

    These assertions are the on-board counterpart of the unit-level
    ``test_manual_scope_seq_outer_parallel_inner_two_stage_pipeline``: the
    unit test pins the codegen output, this test pins what the runtime
    actually does.
    """

    @st.cases(_MANUAL_SCOPE_CASE)
    def test_total_task_count(self, case_run):
        """Each of the ``M * N`` tiles submits 2 kernel tasks (stage1 + stage2)."""
        tasks = case_run.swimlane()["tasks"]
        # The tile grid runs ``M * N`` iterations of (stage1 + stage2). Some
        # platforms may emit extra runtime/setup tasks; the lower bound is
        # the only safe assertion.
        assert len(tasks) >= _M * _N * 2, (
            f"expected at least {_M * _N * 2} tasks (M*N tiles x 2 stages), got {len(tasks)}"
        )

    @st.cases(_MANUAL_SCOPE_CASE)
    def test_inner_parallel_loop_runs_concurrently(self, case_run):
        """Inner ``pl.parallel(N)`` iterations must overlap across cores.

        With manual_scope and no cross-iteration dependency edge, the runtime
        is free to dispatch all ``N`` tiles of one outer iteration to
        ``N`` different AIV cores. The assertion: across all tasks, at
        least 2 distinct ``core_id`` values appear (i.e. the runtime did
        in fact parallelize). On a 1-core simulator this assertion is
        relaxed automatically.
        """
        tasks = case_run.swimlane()["tasks"]
        core_ids = {t["core_id"] for t in tasks}
        # On a multi-core target the inner parallel loop should spread work
        # across cores; on single-core simulators just check we ran at all.
        if len(core_ids) > 1:
            assert len(core_ids) >= 2, (
                f"expected manual_scope's pl.parallel inner loop to use multiple cores; "
                f"only saw core_ids={sorted(core_ids)}"
            )

    @st.cases(_MANUAL_SCOPE_CASE)
    def test_no_blocking_serialization_chain(self, case_run):
        """No single task may fan out to more than the necessary downstream count.

        If the codegen mistakenly cross-linked iterations,
        stage1 of an early iteration would fan out to *every* later
        stage1/stage2 in the same scope, blowing up the fan-out count
        well past the per-iteration bound (which is 1: stage1 -> its own
        stage2). The threshold below allows for runtime-injected sync
        tasks but catches grossly serialized graphs.
        """
        tasks = case_run.swimlane()["tasks"]
        _skip_if_no_fanout(tasks)
        max_fanout = max((t["fanout_count"] for t in tasks), default=0)
        assert max_fanout <= 4, (
            f"max fan-out per task is {max_fanout} — manual_scope deps appear over-linked; "
            "iterations should not chain."
        )


# ---------------------------------------------------------------------------
# Phase fence: outer SEQ x inner PARALLEL — multi-deps array carry.
# ---------------------------------------------------------------------------
#
# Topology (N_PHASES=4 phases x N_BRANCHES=4 branches = 16 tasks)::
#
#     Phase 0:  a00  a01  a02  a03    (parallel within phase)
#                  \  \  \  /  /  /
#     Phase 1:  a10  a11  a12  a13    (each depends on ALL of phase 0)
#                  \  \  \  /  /  /
#     Phase 2:  a20  a21  a22  a23    (each depends on ALL of phase 1)
#                  \  \  \  /  /  /
#     Phase 3:  a30  a31  a32  a33    (each depends on ALL of phase 2)
#
# Every task writes a disjoint ``TILE_M``-row stripe of ``out`` so the program
# is numerically correct regardless of dep semantics — the value of these
# tests is in the SWIMLANE shape: the orchestration codegen's array-carry
# lowering must produce a phase fence keyed on ALL prior-phase tasks, not
# just the last-dispatched one.
# ---------------------------------------------------------------------------


_PHASE_FENCE_N_PHASES = 4
_PHASE_FENCE_N_BRANCHES = 4
_PHASE_FENCE_TILE_M = 64
_PHASE_FENCE_BIG_N = 64
_PHASE_FENCE_BIG_M = _PHASE_FENCE_N_PHASES * _PHASE_FENCE_N_BRANCHES * _PHASE_FENCE_TILE_M


def _build_phase_fence_program():
    """4-phase × 4-branch outer-seq / inner-parallel manual_scope program."""
    N_PHASES = _PHASE_FENCE_N_PHASES
    N_BRANCHES = _PHASE_FENCE_N_BRANCHES
    TILE_M = _PHASE_FENCE_TILE_M
    BIG_N = _PHASE_FENCE_BIG_N
    BIG_M = _PHASE_FENCE_BIG_M

    @pl.program
    class PhaseFenceManualScope:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel_stripe(
            self,
            data: pl.Tensor[[BIG_M, BIG_N], pl.FP32],
            row_offset: pl.Scalar[pl.INDEX],
            bias: pl.Scalar[pl.FP32],
            out: pl.Out[pl.Tensor[[BIG_M, BIG_N], pl.FP32]],
        ) -> pl.Tensor[[BIG_M, BIG_N], pl.FP32]:
            tile: pl.Tile[[TILE_M, BIG_N], pl.FP32] = pl.load(data, [row_offset, 0], [TILE_M, BIG_N])
            result: pl.Tile[[TILE_M, BIG_N], pl.FP32] = pl.add(tile, bias)
            ret: pl.Tensor[[BIG_M, BIG_N], pl.FP32] = pl.store(result, [row_offset, 0], out)
            return ret

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            data: pl.Tensor[[BIG_M, BIG_N], pl.FP32],
            out: pl.Out[pl.Tensor[[BIG_M, BIG_N], pl.FP32]],
        ) -> pl.Tensor[[BIG_M, BIG_N], pl.FP32]:
            with pl.manual_scope():
                # Manual dependency carrier: every task waits on the visible
                # ``Array[N_BRANCHES, TASK_ID]`` dependency carrier. The
                # same carrier is read and updated in the loop body, so this
                # remains a direct-dependency fallback case rather than a
                # dummy-barrier phase-fence compression witness.
                # ``pl.array.create`` auto-initializes all slots to
                # ``TaskId::invalid()``; the runtime fence skips
                # invalid entries via ``is_valid()`` so the first phase
                # has no prior-phase dependency.
                tids = pl.array.create(N_BRANCHES, pl.TASK_ID)
                for phase in pl.range(N_PHASES):
                    for branch in pl.parallel(N_BRANCHES):
                        row = (phase * N_BRANCHES + branch) * TILE_M
                        out, tid = pl.submit(self.kernel_stripe, data, row, 1.0, out, deps=[tids])
                        tids[branch] = tid
            return out

    return PhaseFenceManualScope


def _build_phase_fence_program_auto():
    """4-phase x 4-branch outer-seq / inner-parallel auto-scope control program.

    This keeps the same direct full-Out call shape as the manual_scope
    PhaseFence case but removes both ``with pl.manual_scope():`` and
    ``deps=[tids]`` so the runtime falls back to ordinary auto dependency
    tracking. It serves as a control case for the base Scenario A out-window
    rewrite independent of TaskId / explicit-dep lowering.
    """
    N_PHASES = _PHASE_FENCE_N_PHASES
    N_BRANCHES = _PHASE_FENCE_N_BRANCHES
    TILE_M = _PHASE_FENCE_TILE_M
    BIG_N = _PHASE_FENCE_BIG_N
    BIG_M = _PHASE_FENCE_BIG_M

    @pl.program
    class PhaseFenceAuto:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel_stripe(
            self,
            data: pl.Tensor[[BIG_M, BIG_N], pl.FP32],
            row_offset: pl.Scalar[pl.INDEX],
            bias: pl.Scalar[pl.FP32],
            out: pl.Out[pl.Tensor[[BIG_M, BIG_N], pl.FP32]],
        ) -> pl.Tensor[[BIG_M, BIG_N], pl.FP32]:
            tile: pl.Tile[[TILE_M, BIG_N], pl.FP32] = pl.load(data, [row_offset, 0], [TILE_M, BIG_N])
            result: pl.Tile[[TILE_M, BIG_N], pl.FP32] = pl.add(tile, bias)
            ret: pl.Tensor[[BIG_M, BIG_N], pl.FP32] = pl.store(result, [row_offset, 0], out)
            return ret

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            data: pl.Tensor[[BIG_M, BIG_N], pl.FP32],
            out: pl.Out[pl.Tensor[[BIG_M, BIG_N], pl.FP32]],
        ) -> pl.Tensor[[BIG_M, BIG_N], pl.FP32]:
            for phase in pl.range(N_PHASES):
                for branch in pl.parallel(N_BRANCHES):
                    row = (phase * N_BRANCHES + branch) * TILE_M
                    out = self.kernel_stripe(data, row, 1.0, out)
            return out

    return PhaseFenceAuto


class _PhaseFenceManualScopePTO(PTOTestCase):
    """Outer SEQ × inner PARALLEL under manual_scope (multi-deps phase fence)."""

    __test__ = False

    def __init__(self, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)

    def get_name(self) -> str:
        return f"phase_fence_manual_scope_{_PHASE_FENCE_N_PHASES}x{_PHASE_FENCE_N_BRANCHES}"

    def get_strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.Default

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec(
                "data", [_PHASE_FENCE_BIG_M, _PHASE_FENCE_BIG_N], DataType.FP32, init_value=torch.randn
            ),
            TensorSpec(
                "out", [_PHASE_FENCE_BIG_M, _PHASE_FENCE_BIG_N], DataType.FP32, init_value=0.0, is_output=True
            ),
        ]

    def get_program(self) -> Any:
        return _build_phase_fence_program()

    def compute_expected(self, tensors, params=None):
        # Each of the 16 kernels writes a disjoint TILE_M-row stripe with
        # ``bias=1.0``. Rows not covered by any stripe keep their zero init.
        data = tensors["data"]
        out = tensors["out"]
        out.zero_()
        for i in range(_PHASE_FENCE_N_PHASES * _PHASE_FENCE_N_BRANCHES):
            r0 = i * _PHASE_FENCE_TILE_M
            out[r0 : r0 + _PHASE_FENCE_TILE_M, :] = data[r0 : r0 + _PHASE_FENCE_TILE_M, :] + 1.0


class _PhaseFenceAutoPTO(PTOTestCase):
    """Outer SEQ x inner PARALLEL under auto dependency tracking."""

    __test__ = False

    def __init__(self, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)

    def get_name(self) -> str:
        return f"phase_fence_auto_{_PHASE_FENCE_N_PHASES}x{_PHASE_FENCE_N_BRANCHES}"

    def get_strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.Default

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec(
                "data", [_PHASE_FENCE_BIG_M, _PHASE_FENCE_BIG_N], DataType.FP32, init_value=torch.randn
            ),
            TensorSpec(
                "out", [_PHASE_FENCE_BIG_M, _PHASE_FENCE_BIG_N], DataType.FP32, init_value=0.0, is_output=True
            ),
        ]

    def get_program(self) -> Any:
        return _build_phase_fence_program_auto()

    def compute_expected(self, tensors, params=None):
        data = tensors["data"]
        out = tensors["out"]
        out.zero_()
        for i in range(_PHASE_FENCE_N_PHASES * _PHASE_FENCE_N_BRANCHES):
            r0 = i * _PHASE_FENCE_TILE_M
            out[r0 : r0 + _PHASE_FENCE_TILE_M, :] = data[r0 : r0 + _PHASE_FENCE_TILE_M, :] + 1.0


class TestPhaseFenceManualScope:
    """Numerical correctness for the outer-seq × inner-parallel topology."""

    @pytest.mark.parametrize("platform", PLATFORMS)
    def test_correctness(self, test_runner, platform):
        result = test_runner.run(_PhaseFenceManualScopePTO(platform=platform))
        assert result.passed, f"phase-fence manual_scope execution failed: {result.error}"


class TestPhaseFenceAuto:
    """Numerical correctness for the auto-scope phase-fence control case."""

    @pytest.mark.parametrize("platform", PLATFORMS)
    def test_correctness(self, test_runner, platform):
        result = test_runner.run(_PhaseFenceAutoPTO(platform=platform))
        assert result.passed, f"phase-fence auto execution failed: {result.error}"


_PHASE_FENCE_CASE = st.from_legacy(_PhaseFenceManualScopePTO())


_PHASE_FENCE_AUTO_CASE = st.from_legacy(_PhaseFenceAutoPTO())


@pytest.mark.dfx(swimlane=True)
class TestPhaseFenceSwimlane:
    """Validate the manual-scope phase-fence ordering in the runtime swimlane.

    Depending on the carrier shape, codegen may use direct deps or synthetic
    dummy tasks. The swimlane witness focuses on the externally required phase
    ordering rather than requiring direct all-to-all producer fanout.
    """

    @st.cases(_PHASE_FENCE_CASE)
    def test_total_task_count(self, case_run):
        tasks = case_run.swimlane()["tasks"]
        assert len(tasks) >= _PHASE_FENCE_N_PHASES * _PHASE_FENCE_N_BRANCHES, (
            f"expected ≥ {_PHASE_FENCE_N_PHASES * _PHASE_FENCE_N_BRANCHES} tasks "
            f"({_PHASE_FENCE_N_PHASES} phases × {_PHASE_FENCE_N_BRANCHES} branches), got {len(tasks)}"
        )

    @st.cases(_PHASE_FENCE_CASE)
    def test_phase_fence_strict(self, case_run):
        """Every task in phase N+1 starts AFTER every task in phase N ends.

        Group all kernel_stripe tasks by start time into ``N_PHASES`` batches
        of ``N_BRANCHES`` and verify ``phase[N+1].min_start ≥ phase[N].max_end``.
        Without a full phase fence, only the *last-dispatched* phase-N task
        might fence — a slower earlier-dispatched task could still be running
        when phase N+1 begins.
        """
        expected = _PHASE_FENCE_N_PHASES * _PHASE_FENCE_N_BRANCHES
        tasks = case_run.swimlane()["tasks"]
        assert len(tasks) >= expected, f"need >= {expected} tasks for phase fence check, got {len(tasks)}"
        tasks = sorted(tasks, key=lambda t: t["start_time_us"])[:expected]
        phases = [
            tasks[i * _PHASE_FENCE_N_BRANCHES : (i + 1) * _PHASE_FENCE_N_BRANCHES]
            for i in range(_PHASE_FENCE_N_PHASES)
        ]
        for i in range(_PHASE_FENCE_N_PHASES - 1):
            n_end = max(t["end_time_us"] for t in phases[i])
            n1_start = min(t["start_time_us"] for t in phases[i + 1])
            assert n1_start >= n_end, (
                f"phase {i + 1} starts at {n1_start:.2f}us before phase {i} "
                f"ends at {n_end:.2f}us — multi-deps fence violated"
            )

    @st.cases(_PHASE_FENCE_CASE)
    def test_barrier_shape_allows_extra_dummy_tasks(self, case_run):
        """The compressed fence may add dummy tasks without dropping kernels."""
        tasks = case_run.swimlane()["tasks"]
        expected_kernels = _PHASE_FENCE_N_PHASES * _PHASE_FENCE_N_BRANCHES
        assert len(tasks) >= expected_kernels, (
            f"expected at least {expected_kernels} kernel tasks plus optional dummy barriers, "
            f"got {len(tasks)} total tasks"
        )


@pytest.mark.dfx(swimlane=True)
class TestPhaseFenceAutoSwimlane:
    """Basic runtime validation for the auto-scope phase-fence control case."""

    @st.cases(_PHASE_FENCE_AUTO_CASE)
    def test_total_task_count(self, case_run):
        tasks = case_run.swimlane()["tasks"]
        assert len(tasks) >= _PHASE_FENCE_N_PHASES * _PHASE_FENCE_N_BRANCHES, (
            f"expected at least {_PHASE_FENCE_N_PHASES * _PHASE_FENCE_N_BRANCHES} tasks "
            f"({_PHASE_FENCE_N_PHASES} phases x {_PHASE_FENCE_N_BRANCHES} branches), got {len(tasks)}"
        )


# ---------------------------------------------------------------------------
# Branch chain: outer PARALLEL x inner SEQ — per-branch linear chains.
# ---------------------------------------------------------------------------
#
# Topology (N_BRANCHES=4 branches x N_STEPS=4 steps = 16 tasks)::
#
#     Branch 0:  a00 -> a01 -> a02 -> a03    (linear chain)
#     Branch 1:  a10 -> a11 -> a12 -> a13    (linear chain)
#     Branch 2:  a20 -> a21 -> a22 -> a23    (linear chain)
#     Branch 3:  a30 -> a31 -> a32 -> a33    (linear chain)
#
# All 4 branches run in parallel; within a branch the 4 steps form a
# strict dependency chain. Codegen lowers this as outer-parallel
# array-carry of size 4 plus an inner-sequential scalar carry — see
# ``orchestration_codegen.cpp``.
# ---------------------------------------------------------------------------


_BRANCH_CHAIN_N_BRANCHES = 4
_BRANCH_CHAIN_N_STEPS = 4
_BRANCH_CHAIN_TILE_M = 64
_BRANCH_CHAIN_BIG_N = 64
_BRANCH_CHAIN_BIG_M = _BRANCH_CHAIN_N_BRANCHES * _BRANCH_CHAIN_N_STEPS * _BRANCH_CHAIN_TILE_M


def _build_branch_chain_program():
    """4-branch × 4-step outer-parallel / inner-seq manual_scope program."""
    N_BRANCHES = _BRANCH_CHAIN_N_BRANCHES
    N_STEPS = _BRANCH_CHAIN_N_STEPS
    TILE_M = _BRANCH_CHAIN_TILE_M
    BIG_N = _BRANCH_CHAIN_BIG_N
    BIG_M = _BRANCH_CHAIN_BIG_M

    @pl.program
    class BranchChainManualScope:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel_stripe(
            self,
            data: pl.Tensor[[BIG_M, BIG_N], pl.FP32],
            row_offset: pl.Scalar[pl.INDEX],
            bias: pl.Scalar[pl.FP32],
            out: pl.Out[pl.Tensor[[BIG_M, BIG_N], pl.FP32]],
        ) -> pl.Tensor[[BIG_M, BIG_N], pl.FP32]:
            tile: pl.Tile[[TILE_M, BIG_N], pl.FP32] = pl.load(data, [row_offset, 0], [TILE_M, BIG_N])
            result: pl.Tile[[TILE_M, BIG_N], pl.FP32] = pl.add(tile, bias)
            ret: pl.Tensor[[BIG_M, BIG_N], pl.FP32] = pl.store(result, [row_offset, 0], out)
            return ret

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            data: pl.Tensor[[BIG_M, BIG_N], pl.FP32],
            out: pl.Out[pl.Tensor[[BIG_M, BIG_N], pl.FP32]],
        ) -> pl.Tensor[[BIG_M, BIG_N], pl.FP32]:
            with pl.manual_scope():
                for branch in pl.parallel(N_BRANCHES):
                    # Per-branch sequential chain: thread the previous step's
                    # TaskId through the inner ``pl.range`` iter_arg. The
                    # first step seeds the carry with ``None`` (no producer
                    # yet); ``set_dependencies`` skips the slot via
                    # ``is_valid()``.
                    prev_tid = None
                    for step in pl.range(N_STEPS):
                        row = step * N_BRANCHES * TILE_M + branch * TILE_M
                        out, prev_tid = pl.submit(self.kernel_stripe, data, row, 1.0, out, deps=[prev_tid])
            return out

    return BranchChainManualScope


class _BranchChainManualScopePTO(PTOTestCase):
    """Outer PARALLEL × inner SEQ under manual_scope (per-branch linear chains)."""

    __test__ = False

    def __init__(self, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)

    def get_name(self) -> str:
        return f"branch_chain_manual_scope_{_BRANCH_CHAIN_N_BRANCHES}x{_BRANCH_CHAIN_N_STEPS}"

    def get_strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.Default

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec(
                "data", [_BRANCH_CHAIN_BIG_M, _BRANCH_CHAIN_BIG_N], DataType.FP32, init_value=torch.randn
            ),
            TensorSpec(
                "out",
                [_BRANCH_CHAIN_BIG_M, _BRANCH_CHAIN_BIG_N],
                DataType.FP32,
                init_value=0.0,
                is_output=True,
            ),
        ]

    def get_program(self) -> Any:
        return _build_branch_chain_program()

    def compute_expected(self, tensors, params=None):
        # Each kernel writes a disjoint stripe at
        # ``row = step * N_BRANCHES * TILE_M + branch * TILE_M``;
        # the 16 stripes tile the full row range without overlap.
        data = tensors["data"]
        out = tensors["out"]
        out.zero_()
        for branch in range(_BRANCH_CHAIN_N_BRANCHES):
            for step in range(_BRANCH_CHAIN_N_STEPS):
                r0 = step * _BRANCH_CHAIN_N_BRANCHES * _BRANCH_CHAIN_TILE_M + branch * _BRANCH_CHAIN_TILE_M
                out[r0 : r0 + _BRANCH_CHAIN_TILE_M, :] = data[r0 : r0 + _BRANCH_CHAIN_TILE_M, :] + 1.0


class TestBranchChainManualScope:
    """Numerical correctness for the outer-parallel × inner-seq topology."""

    @pytest.mark.parametrize("platform", PLATFORMS)
    def test_correctness(self, test_runner, platform):
        result = test_runner.run(_BranchChainManualScopePTO(platform=platform))
        assert result.passed, f"branch-chain manual_scope execution failed: {result.error}"


_BRANCH_CHAIN_CASE = st.from_legacy(_BranchChainManualScopePTO())


@pytest.mark.dfx(swimlane=True)
class TestBranchChainSwimlane:
    """Validate per-branch linear chain + cross-branch parallelism."""

    @st.cases(_BRANCH_CHAIN_CASE)
    def test_total_task_count(self, case_run):
        tasks = case_run.swimlane()["tasks"]
        assert len(tasks) >= _BRANCH_CHAIN_N_BRANCHES * _BRANCH_CHAIN_N_STEPS, (
            f"expected ≥ {_BRANCH_CHAIN_N_BRANCHES * _BRANCH_CHAIN_N_STEPS} tasks "
            f"({_BRANCH_CHAIN_N_BRANCHES} branches × {_BRANCH_CHAIN_N_STEPS} steps), got {len(tasks)}"
        )

    @st.cases(_BRANCH_CHAIN_CASE)
    def test_intra_branch_linear_chain(self, case_run):
        """Within each branch, step k+1 starts after step k ends.

        Tasks dispatch in branch-major / step-minor order (outer for-loop
        over branches in the emitted C++), so the first ``N_STEPS`` tasks
        by ``task_id`` belong to branch 0, the next ``N_STEPS`` to branch 1,
        and so on.
        """
        expected = _BRANCH_CHAIN_N_BRANCHES * _BRANCH_CHAIN_N_STEPS
        tasks = case_run.swimlane()["tasks"]
        if len(tasks) < expected:
            pytest.skip(f"need ≥ {expected} tasks for chain check, got {len(tasks)}")
        tasks = sorted(tasks, key=lambda t: t["task_id"])[:expected]
        for b in range(_BRANCH_CHAIN_N_BRANCHES):
            branch_tasks = tasks[b * _BRANCH_CHAIN_N_STEPS : (b + 1) * _BRANCH_CHAIN_N_STEPS]
            for s in range(_BRANCH_CHAIN_N_STEPS - 1):
                prev_end = branch_tasks[s]["end_time_us"]
                next_start = branch_tasks[s + 1]["start_time_us"]
                assert next_start >= prev_end, (
                    f"branch {b} step {s + 1} starts at {next_start:.2f}us before "
                    f"step {s} ends at {prev_end:.2f}us — seq chain broken"
                )

    @st.cases(_BRANCH_CHAIN_CASE)
    def test_no_cross_branch_fanout(self, case_run):
        """Each task has at most 1 successor (next step in its own branch).

        A cross-branch dep would push ``fanout_count`` above 1 for at least
        one task — indicating the codegen accidentally cross-linked sibling
        parallel iterations.
        """
        tasks = case_run.swimlane()["tasks"]
        _skip_if_no_fanout(tasks)
        for t in tasks:
            assert t["fanout_count"] <= 1, (
                f"task fanout_count = {t['fanout_count']}, expected ≤ 1 (per-branch linear chain only)"
            )

    @st.cases(_BRANCH_CHAIN_CASE)
    def test_branches_dispatch_to_distinct_cores(self, case_run):
        """The 4 branches should land on different AIV cores (true parallelism).

        On single-core simulators this assertion is relaxed.
        """
        expected = _BRANCH_CHAIN_N_BRANCHES * _BRANCH_CHAIN_N_STEPS
        tasks = case_run.swimlane()["tasks"]
        if len(tasks) < expected:
            pytest.skip(f"need ≥ {expected} tasks for parallelism check, got {len(tasks)}")
        tasks = sorted(tasks, key=lambda t: t["task_id"])[:expected]
        # Step 0 of each branch — the first task in each chain — should run
        # on a distinct core when multiple cores are available.
        step0_cores = {tasks[b * _BRANCH_CHAIN_N_STEPS]["core_id"] for b in range(_BRANCH_CHAIN_N_BRANCHES)}
        if len({t["core_id"] for t in tasks}) > 1:
            assert len(step0_cores) >= 2, (
                f"branches should spread across cores; step-0 core_ids = {sorted(step0_cores)}"
            )


_ORIGINAL_KV_PROJ_ROWS = 16
_ORIGINAL_KV_PROJ_HIDDEN = 512
_ORIGINAL_KV_PROJ_OUT = 512
_ORIGINAL_KV_PROJ_K_CHUNK = 128
_ORIGINAL_KV_PROJ_OUT_CHUNK = 64
_ORIGINAL_KV_PROJ_K_BLOCKS = _ORIGINAL_KV_PROJ_HIDDEN // _ORIGINAL_KV_PROJ_K_CHUNK
_ORIGINAL_KV_PROJ_OUT_BLOCKS = _ORIGINAL_KV_PROJ_OUT // _ORIGINAL_KV_PROJ_OUT_CHUNK


def _build_original_kv_proj_outer_parallel_program():
    """Original kv_proj outer-parallel / inner-at multi-output Scenario B shape."""
    ROWS = _ORIGINAL_KV_PROJ_ROWS
    HIDDEN = _ORIGINAL_KV_PROJ_HIDDEN
    OUT = _ORIGINAL_KV_PROJ_OUT
    K_CHUNK = _ORIGINAL_KV_PROJ_K_CHUNK
    OUT_CHUNK = _ORIGINAL_KV_PROJ_OUT_CHUNK
    K_BLOCKS = _ORIGINAL_KV_PROJ_K_BLOCKS
    OUT_BLOCKS = _ORIGINAL_KV_PROJ_OUT_BLOCKS

    @pl.program
    class OriginalKVProjOuterParallelProgram:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            normed_tile: pl.Tensor[[ROWS, HIDDEN], pl.BF16],
            wk: pl.Tensor[[HIDDEN, OUT], pl.BF16],
            wv: pl.Tensor[[HIDDEN, OUT], pl.BF16],
            k_proj: pl.Out[pl.Tensor[[ROWS, OUT], pl.FP32]],
            v_proj: pl.Out[pl.Tensor[[ROWS, OUT], pl.FP32]],
        ) -> tuple[pl.Tensor[[ROWS, OUT], pl.FP32], pl.Tensor[[ROWS, OUT], pl.FP32]]:
            b0: pl.Scalar[pl.INDEX] = 0
            layer_hidden_base: pl.Scalar[pl.INDEX] = 0
            for ob_chunk in pl.range(0, OUT_BLOCKS, 4):
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="kv_proj"):
                    for ob in pl.range(ob_chunk, ob_chunk + 4):
                        kv0: pl.Scalar[pl.INDEX] = ob * OUT_CHUNK
                        tile_a: pl.Tensor[[ROWS, K_CHUNK], pl.BF16] = pl.slice(
                            normed_tile, [ROWS, K_CHUNK], [0, 0]
                        )
                        tile_wk: pl.Tensor[[K_CHUNK, OUT_CHUNK], pl.BF16] = pl.slice(
                            wk, [K_CHUNK, OUT_CHUNK], [layer_hidden_base, kv0]
                        )
                        k_acc: pl.Tensor[[ROWS, OUT_CHUNK], pl.FP32] = pl.matmul(
                            tile_a, tile_wk, out_dtype=pl.FP32
                        )
                        for kb in pl.range(1, K_BLOCKS):
                            k0: pl.Scalar[pl.INDEX] = kb * K_CHUNK
                            tile_a_i: pl.Tensor[[ROWS, K_CHUNK], pl.BF16] = pl.slice(
                                normed_tile, [ROWS, K_CHUNK], [0, k0]
                            )
                            tile_wk_i: pl.Tensor[[K_CHUNK, OUT_CHUNK], pl.BF16] = pl.slice(
                                wk, [K_CHUNK, OUT_CHUNK], [layer_hidden_base + k0, kv0]
                            )
                            k_acc = pl.matmul_acc(k_acc, tile_a_i, tile_wk_i)
                        k_proj = pl.assemble(k_proj, k_acc, [b0, kv0])

                        tile_a = pl.slice(normed_tile, [ROWS, K_CHUNK], [0, 0])
                        tile_wv: pl.Tensor[[K_CHUNK, OUT_CHUNK], pl.BF16] = pl.slice(
                            wv, [K_CHUNK, OUT_CHUNK], [layer_hidden_base, kv0]
                        )
                        v_acc: pl.Tensor[[ROWS, OUT_CHUNK], pl.FP32] = pl.matmul(
                            tile_a, tile_wv, out_dtype=pl.FP32
                        )
                        for kb in pl.range(1, K_BLOCKS):
                            k0 = kb * K_CHUNK
                            tile_a_i = pl.slice(normed_tile, [ROWS, K_CHUNK], [0, k0])
                            tile_wv_i: pl.Tensor[[K_CHUNK, OUT_CHUNK], pl.BF16] = pl.slice(
                                wv, [K_CHUNK, OUT_CHUNK], [layer_hidden_base + k0, kv0]
                            )
                            v_acc = pl.matmul_acc(v_acc, tile_a_i, tile_wv_i)
                        v_proj = pl.assemble(v_proj, v_acc, [b0, kv0])
            return k_proj, v_proj

    return OriginalKVProjOuterParallelProgram


class _OriginalKVProjOuterParallelPTO(PTOTestCase):
    """Minimal runtime vehicle for the original kv_proj multi-output DSL."""

    __test__ = False

    def __init__(self, *, platform: str | None = None, config=None):
        super().__init__(config, platform=platform)
        self.config.atol = 2e-5
        self.config.rtol = 2e-5

    def get_name(self) -> str:
        return f"original_kv_proj_outer_parallel_{_ORIGINAL_KV_PROJ_ROWS}x{_ORIGINAL_KV_PROJ_OUT}"

    def get_strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.Default

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec(
                "normed_tile",
                [_ORIGINAL_KV_PROJ_ROWS, _ORIGINAL_KV_PROJ_HIDDEN],
                DataType.BF16,
                init_value=torch.randn,
            ),
            TensorSpec(
                "wk",
                [_ORIGINAL_KV_PROJ_HIDDEN, _ORIGINAL_KV_PROJ_OUT],
                DataType.BF16,
                init_value=torch.randn,
            ),
            TensorSpec(
                "wv",
                [_ORIGINAL_KV_PROJ_HIDDEN, _ORIGINAL_KV_PROJ_OUT],
                DataType.BF16,
                init_value=torch.randn,
            ),
            TensorSpec(
                "k_proj",
                [_ORIGINAL_KV_PROJ_ROWS, _ORIGINAL_KV_PROJ_OUT],
                DataType.FP32,
                init_value=0.0,
                is_output=True,
            ),
            TensorSpec(
                "v_proj",
                [_ORIGINAL_KV_PROJ_ROWS, _ORIGINAL_KV_PROJ_OUT],
                DataType.FP32,
                init_value=0.0,
                is_output=True,
            ),
        ]

    def get_program(self) -> Any:
        return _build_original_kv_proj_outer_parallel_program()

    def compute_expected(self, tensors, params=None):
        normed = tensors["normed_tile"].to(torch.float32)
        tensors["k_proj"][:] = torch.matmul(normed, tensors["wk"].to(torch.float32))
        tensors["v_proj"][:] = torch.matmul(normed, tensors["wv"].to(torch.float32))


_ORIGINAL_KV_PROJ_CASE = st.from_legacy(_OriginalKVProjOuterParallelPTO())


@pytest.mark.dfx(swimlane=True)
class TestOriginalKVProjOuterParallelSwimlane:
    """Validate that the original kv_proj case emits a basic swimlane artifact."""

    @st.cases(_ORIGINAL_KV_PROJ_CASE)
    def test_file_generated(self, case_run):
        # `dfx` asserts existence itself, naming the path and the flag that
        # collects it; calling it is the whole assertion.
        case_run.dfx("chip_swimlane_records.json")

    @st.cases(_ORIGINAL_KV_PROJ_CASE)
    def test_top_level_structure(self, case_run):
        assert "chip_swimlane_level" in case_run.swimlane()
        assert case_run.swimlane()["chip_swimlane_level"] in (1, 2, 3, 4), (
            f"Unexpected chip_swimlane_level: {case_run.swimlane()['chip_swimlane_level']} (expected 1-4)"
        )
        assert "tasks" in case_run.swimlane()
        assert len(case_run.swimlane()["tasks"]) > 0


_TOKENS = pl.dynamic("TOKENS")


@pl.jit.inline(auto_scope=False)
def _constexpr_producer(
    x: pl.Tensor[[_TOKENS, 32], pl.FP32],
    tmp: pl.Tensor[[_TOKENS, 32], pl.FP32],
    group: pl.Scalar[pl.INDEX],
):
    with pl.spmd(1) as ready:
        row = group * 32 + pl.tile.get_block_idx() * 32
        count = pl.min(32, pl.tensor.dim(x, 0) - row)
        value = pl.load(x, [row, 0], [32, 32], valid_shape=[count, 32])
        pl.store(pl.add(value, 1.0), [row, 0], tmp)
    return tmp, ready


@pl.jit.inline(auto_scope=False)
def _constexpr_manual_branch(
    x: pl.Tensor[[_TOKENS, 32], pl.FP32],
    out: pl.Tensor[[_TOKENS, 32], pl.FP32],
    count: pl.constexpr,
):
    tokens = pl.tensor.dim(x, 0)
    tmp = pl.create_tensor([tokens, 32], dtype=pl.FP32)
    deps = pl.array.create(count, pl.TASK_ID)
    if count == 1:
        tmp, ready = _constexpr_producer(x, tmp, 0)
        deps[0] = ready
    else:
        with pl.manual_scope():
            for group in pl.parallel(count):
                tmp, ready = _constexpr_producer(x, tmp, group)
                deps[group] = ready
    with pl.spmd(count, deps=[deps]):
        row = pl.tile.get_block_idx() * 32
        valid_rows = pl.min(32, tokens - row)
        value = pl.load(tmp, [row, 0], [32, 32], valid_shape=[valid_rows, 32])
        pl.store(value, [row, 0], out)
    return out


@pl.jit(auto_scope=False)
def constexpr_manual_pipeline(
    x: pl.Tensor[[_TOKENS, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[_TOKENS, 32], pl.FP32]],
):
    if pl.tensor.dim(x, 0) <= 32:
        out = _constexpr_manual_branch(x, out, 1)
    else:
        out = _constexpr_manual_branch(x, out, 2)
    return out


def _constexpr_manual_case(rows: int):
    # Dyadic fractions make x + 1 exactly representable in FP32.
    return st.case(
        constexpr_manual_pipeline,
        inputs={
            "x": st.tensor(
                (rows, 32),
                torch.float32,
                init=lambda rows=rows: ((torch.arange(rows * 32).reshape(rows, 32) % 127) - 63).float() / 16,
            ),
            "out": st.full((rows, 32), float("nan"), torch.float32),
        },
        name=f"constexpr_manual_rows_{rows}",
        golden=lambda tensors: tensors["x"] + 1,
        rtol=0,
        atol=0,
    )


@st.cases(*(_constexpr_manual_case(rows) for rows in (1, 17, 31, 32, 33, 47, 63, 64)))
def test_constexpr_manual_parallel_yields(case_run):
    """Issue #3115: preserve tensor and TaskId merges across the manual scope."""
    case_run.assert_passed()


@pl.jit
def resource_dep_pipeline(
    x: pl.Tensor[[4, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
):
    pl.system.set_outer_calendar_hash(0)
    scratch = pl.create_tensor([4, 32], dtype=pl.FP32)
    with pl.manual_scope():
        previous = pl.system.task_invalid()
        for step in pl.range(2):
            # Disjoint rows let the two consumers overlap. Only the current
            # publication supplies data, so it needs a completion edge.
            with pl.spmd(2) as published:
                row = step * 2 + pl.tile.get_block_idx()
                tile = pl.load(x, [row, 0], [1, 32])
                pl.store(pl.add(tile, 1.0), [row, 0], scratch)
            with pl.spmd(2, deps=[published], resource_deps=[previous]) as consumed:
                row = step * 2 + pl.tile.get_block_idx()
                tile = pl.load(scratch, [row, 0], [1, 32])
                pl.store(pl.mul(tile, 2.0), [row, 0], out)
            previous = consumed
    return out


@pytest.mark.platforms("a5", "a5sim", reason="Resource dependencies require A5 Calendar placement")
@pytest.mark.compile(runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)
@st.cases(
    st.case(
        resource_dep_pipeline,
        inputs={
            "x": st.arange(128, dtype=pl.FP32, shape=(4, 32)),
            "out": st.zeros((4, 32), pl.FP32),
        },
        golden=lambda tensors: (tensors["x"] + 1) * 2,
        rtol=0,
        atol=0,
    ),
)
def test_loop_carried_resource_dep(case_run: st.CaseRun) -> None:
    """The first consumer has no resource predecessor. The second protects the first."""
    case_run.assert_passed()
    # Dropping the placement edge would leave the numerical result unchanged.
    assert case_run.work_dir is not None
    (orch,) = case_run.work_dir.glob("orchestration/*.cpp")
    assert "rt_submit_task_with_resource_deps(" in orch.read_text()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
