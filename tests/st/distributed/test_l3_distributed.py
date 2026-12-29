# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed runtime test: HOST orchestrator → CHIP worker → SubWorker.

Equivalent to simpler's test_l3_dependency.py but written in PyPTO DSL.

Three hierarchy levels:
  - HOST Orchestrator: dispatches chip work + SubWorker verification
  - Chip Orchestration: manages InCore kernel dispatch on device
  - InCore: tile-level vector add kernel (a + b → f)

Computation: f = a + b
Verifies: TensorMap dependency inference, cross-fork data visibility,
DAG ordering (SubWorker runs after chip completes).
"""

import sys

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st
from pypto.pypto_core import passes
from pypto.runtime import RunConfig

from examples.runtime.distributed_callback import InspectProgram

SIZE = 128 * 128


@pl.program
class L3DependencyProgram:
    """L3: HOST orch → CHIP worker (a + b) → SubWorker (verify)."""

    @pl.function(type=pl.FunctionType.InCore)
    def tile_add(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        tile_a = pl.load(a, [0, 0], [128, 128])
        tile_b = pl.load(b, [0, 0], [128, 128])
        tile_f = pl.add(tile_a, tile_b)
        out_f = pl.store(tile_f, [0, 0], f)
        return out_f

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip_orch(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        pl.system.set_outer_calendar_hash(0)
        out_f = self.tile_add(a, b, f)
        return out_f

    @pl.function(level=pl.Level.HOST, role=pl.Role.SubWorker)
    def verify(f: pl.Tensor[[128, 128], pl.FP32]):
        expected = torch.full((128, 128), 5.0, dtype=torch.float32)
        if not torch.allclose(f, expected, rtol=1e-5, atol=1e-5):
            raise AssertionError(
                f"SubWorker verify failed: expected 5.0, got max={f.max().item()}, min={f.min().item()}"
            )

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        out_f: pl.Tensor[[128, 128], pl.FP32] = self.chip_orch(a, b, f, worker=0)
        self.verify(out_f)
        return out_f


@pl.program
class L3DependencyInlineProgram:
    """L3: all levels inlined into host_orch via pl.at() using tensor API."""

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        sum_buf: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
        sub_buf: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CHIP, role=pl.Role.Orchestrator, worker=0):
            pl.system.set_outer_calendar_hash(0)
            with pl.at(level=pl.Level.CORE_GROUP):
                out = pl.add(a, b)
                pl.assemble(sum_buf, out, [0, 0])
        with pl.at(level=pl.Level.CHIP, role=pl.Role.Orchestrator, worker=1):
            pl.system.set_outer_calendar_hash(0)
            with pl.at(level=pl.Level.CORE_GROUP):
                out = pl.sub(a, b)
                pl.assemble(sub_buf, out, [0, 0])


_L3_DEP_CASE = st.case(
    L3DependencyProgram,
    inputs={
        "a": st.full((128, 128), 2.0, pl.FP32),
        "b": st.full((128, 128), 3.0, pl.FP32),
        "f": st.zeros((128, 128), pl.FP32),
    },
    golden=lambda t: t["a"] + t["b"],
    rtol=1e-5,
    atol=1e-5,
    name="l3_dependency_program",
)

_L3_DEP_INLINE_CASE = st.case(
    L3DependencyInlineProgram,
    inputs={
        "a": st.full((128, 128), 2.0, pl.FP32),
        "b": st.full((128, 128), 3.0, pl.FP32),
        "sum_buf": st.zeros((128, 128), pl.FP32),
        "sub_buf": st.zeros((128, 128), pl.FP32),
    },
    golden=lambda t: {"sum_buf": t["a"] + t["b"], "sub_buf": t["a"] - t["b"]},
    rtol=1e-5,
    atol=1e-5,
    name="l3_dependency_inline_program",
)


@pytest.mark.compile(num_sub_workers=1, aicpu_thread_num=4)
class TestL3Dependency:
    """Compile and execute distributed programs with an L3 Worker."""

    @st.cases(_L3_DEP_CASE)
    def test_execute(self, case_run):
        """Compile and run the program on an L3 Worker and verify f = a + b."""
        case_run.assert_passed()

    @pytest.mark.multi_card(2)
    @st.cases(_L3_DEP_INLINE_CASE)
    def test_execute_inline(self, case_run):
        """End-to-end: all levels inlined via pl.at(), verify sum = a + b."""
        case_run.assert_passed()


@pytest.mark.compile(num_sub_workers=1, aicpu_thread_num=4)
@pytest.mark.stages("compile")
class TestL3SubWorkerOverride:
    """``prepare(sub_worker_overrides=...)`` swaps a generated sub-worker for a closure."""

    @pytest.mark.platforms("a2a3sim", reason="Compare explicit SubWorker outputs across local transports")
    @pytest.mark.parametrize("transport", ["mailbox", "mpi"])
    @st.cases(
        st.case(
            InspectProgram,
            name="l3_callback_output",
            inputs={
                "a": st.full((128, 128), 2.0, pl.FP32),
                "b": st.full((128, 128), 3.0, pl.FP32),
                "f": st.zeros((128, 128), pl.FP32),
                "observed": st.zeros((1,), pl.FP32),
            },
        )
    )
    def test_callback_writes_explicit_output(self, case_run, transport):
        from pypto.runtime.distributed_runner import (  # noqa: PLC0415
            _tensor_from_continuous,
            local_l2_transport,
        )

        if transport == "mpi" and local_l2_transport() is not None:
            pytest.skip("requires Linux, mpi4py and MPI-enabled Simpler")

        def inspect_result(args):
            value = _tensor_from_continuous(args[0])
            observed = _tensor_from_continuous(args[1])
            observed[0] = value[0, 0]

        a = torch.full((128, 128), 2.0).share_memory_()
        b = torch.full((128, 128), 3.0).share_memory_()
        f = torch.zeros_like(a).share_memory_()
        result = torch.full((1,), float("nan")).share_memory_()
        with case_run.compiled.prepare(
            callbacks={"inspect_result": inspect_result}, l2_transport=transport
        ) as rt:
            assert rt._uses_direct_mpi == (transport == "mpi")
            rt(a, b, f, result)
        assert torch.equal(f, a + b)
        assert result.item() == 5.0

    @st.cases(_L3_DEP_CASE)
    def test_prepare_overrides_verify_sub_worker(self, case_run, tmp_path, request):
        """The override closure runs in place of the generated ``verify`` placeholder.

        Reuses ``L3DependencyProgram`` (host_orch → chip add → ``verify`` sub-worker).
        Only the override writes the shared marker, so it records both the
        callback execution and the value read from the chip output.
        """
        compiled = case_run.compiled
        from pypto.runtime.distributed_runner import _tensor_from_continuous  # noqa: PLC0415

        # Allocate the task arguments in shared memory before prepare().
        host_a = torch.full((128, 128), 2.0, dtype=torch.float32).share_memory_()
        host_b = torch.full((128, 128), 3.0, dtype=torch.float32).share_memory_()
        host_f = torch.zeros((128, 128), dtype=torch.float32).share_memory_()

        # Simpler serializes the closure. Reopen this test's mapping by path
        # so the parent sees writes from the deserialized callback.
        marker_path = tmp_path / "override.marker"

        def open_marker() -> torch.Tensor:
            return torch.from_file(str(marker_path), shared=True, size=2, dtype=torch.float32)

        marker = open_marker().zero_()
        request.addfinalizer(marker_path.unlink)

        def override_verify(args):
            f = _tensor_from_continuous(args[0])
            shared = open_marker()
            shared[0] = 1.0
            shared[1] = float(f.reshape(-1)[0].item())

        with compiled.prepare(sub_worker_overrides={"verify": override_verify}) as rt:
            rt(host_a, host_b, host_f)

        expected = torch.full((128, 128), 5.0, dtype=torch.float32)
        assert torch.allclose(host_f, expected, rtol=1e-5, atol=1e-5), (
            f"compute wrong: expected f = a + b = 5.0, got max diff {(host_f - expected).abs().max().item()}"
        )
        assert marker[0].item() == 1.0, (
            "override sub-worker did not run — the generated `verify` placeholder "
            "ran instead (marker left untouched)"
        )
        assert abs(marker[1].item() - 5.0) < 1e-5, (
            f"override observed wrong f value: {marker[1].item()} (expected 5.0)"
        )

    @st.cases(_L3_DEP_CASE)
    def test_prepare_rejects_unknown_override_name(self, case_run):
        """An override naming a non-existent sub-worker fails fast with a clear error."""
        compiled = case_run.compiled
        with pytest.raises(ValueError, match="not sub-workers"):
            compiled.prepare(sub_worker_overrides={"nonexistent": lambda args: None})


@pl.jit.incore
def increment(value: pl.InOut[pl.Tensor[[16, 32], pl.FP32]]) -> pl.Tensor[[16, 32], pl.FP32]:
    tile = pl.load(value, [0, 0], [16, 32])
    return pl.store(pl.add(tile, 1.0), [0, 0], value)


@pl.jit
def repeat_increment(
    value: pl.InOut[pl.Tensor[[16, 32], pl.FP32]], count: pl.Scalar[pl.INDEX]
) -> pl.Tensor[[16, 32], pl.FP32]:
    pl.system.set_outer_calendar_hash(count)
    for _ in pl.range(count):
        value = increment(value)
    return value


@pl.jit.host
def variable_chip_schedule(value: pl.InOut[pl.Tensor[[16, 32], pl.FP32]]) -> pl.Tensor[[16, 32], pl.FP32]:
    # The CHIP entry separates one-task and two-task schedules, even without training.
    value = repeat_increment(value, 1, worker=0)
    value = repeat_increment(value, 2, worker=0)
    value = repeat_increment(value, 1, worker=0)
    return value


@pytest.mark.platforms("a5", "a5sim", reason="A5 HBG outer Calendar plan reuse")
@pytest.mark.compile(runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)
@pytest.mark.stages("compile")
@st.cases(st.case(variable_chip_schedule, name="l3_variable_chip_schedule"))
def test_l3_variable_chip_schedule(case_run, test_config):
    """One HOST dispatch must use separate plans even when training is disabled."""
    compiled = case_run.compiled
    value = torch.zeros((16, 32)).share_memory_()
    config = RunConfig(platform=test_config.platform, calendar_pgo_mode="disabled")
    compiled(value, config=config)
    torch.testing.assert_close(value, torch.full_like(value, 4.0))


@pl.jit
def rank_increment(
    value: pl.InOut[pl.Tensor[[16, 32], pl.FP32]], rank: pl.Scalar[pl.INDEX], step: pl.Scalar[pl.INDEX]
):
    count = 1 + rank * step
    pl.system.set_outer_calendar_hash(count)
    for _ in pl.range(count):
        value = increment(value)
    return value


@pl.jit.host
def grouped_increment(value: pl.InOut[pl.Tensor[[2, 16, 32], pl.FP32]], step: pl.Scalar[pl.INDEX]):
    with pld.spmd([1, 0]):
        r = pld.rank_idx()
        rank_increment(value[r], r, step)


@pytest.mark.platforms("a5", "a5sim", reason="Independent per-chip A5 Calendar plans")
@pytest.mark.multi_card(2)
@pytest.mark.compile(runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)
@pytest.mark.stages("compile")
@st.cases(st.case(grouped_increment, name="l3_grouped_increment"))
def test_spmd_per_rank_calendar(case_run, test_config):
    """The first logical rank keeps a one-task plan while the second changes task counts."""
    value = torch.zeros((2, 16, 32)).share_memory_()
    expected = torch.zeros_like(value)
    with case_run.compiled.prepare(config=test_config) as worker:
        for step in (1, 2, 1):
            worker(value, step, config=test_config)
            expected[0] += 1
            expected[1] += 1 + step
            torch.testing.assert_close(value, expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
