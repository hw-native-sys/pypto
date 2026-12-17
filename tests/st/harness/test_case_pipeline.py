# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end guard for the ``st.cases`` declaration path.

A case declared with ``@st.cases(...)`` has to survive the whole route:
collection reads it out of ``callspec.params``, the pre-compile pool builds its
IR from the ``@pl.jit`` entry, the golden runs in this process, and the device
step is batched like any other case.

The discovery half is what this file actually guards, and it is guarded by
assertion rather than by inspection: a case the pipeline picked up has a
published artifact directory, and one that fell through to the per-case inline
path does not.  Before ``st.cases`` existed, a ``@pl.jit`` test could not be
discovered at all — it silently took the inline path — so a regression here
would otherwise show up only as CI getting slower.

Runs card-free under ``--codegen-only``; on a device it is one small kernel in
the batched pool.
"""

import json
import os
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pypto.language as pl
import pytest
import torch
from pypto._target import ExecutionMode
from pypto.backend import BackendType
from pypto.ir.pass_manager import OptimizationStrategy
from pypto.pypto_core.passes import MemoryPlanner
from pypto.runtime import execute_artifact as exec_art_mod
from pypto.runtime.runner import DfxOptions, RunConfig

from harness import st
from harness.core import test_runner as tr

_IMPORT_PID = os.getpid()

M = 16
N = 16


@pl.jit.incore
def _abs_kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
    tile_a = pl.load(a, [0, 0], [M, N])
    return pl.store(pl.tile.abs(tile_a), [0, 0], out)


@pl.jit
def _abs_entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
    out = _abs_kernel(a, out)
    return out


@pl.jit.incore
def _add_kernel(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    ta = pl.load(a, [0, 0], [M, N])
    tb = pl.load(b, [0, 0], [M, N])
    return pl.store(pl.add(ta, tb), [0, 0], out)


@pl.jit
def _add_entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    return _add_kernel(a, b, out)


@dataclass
class _StubConfig:
    rtol: float
    atol: float


@dataclass
class _StubCase:
    """The surface ``_schedule_exec_after_golden`` reads: a name and a tolerance."""

    rtol: float
    atol: float

    @property
    def config(self) -> _StubConfig:
        return _StubConfig(self.rtol, self.atol)

    def get_name(self) -> str:
        return "shared_case"


_A_DESC = st.randn((M, N), torch.float32, seed=0)
_OUT_DESC = st.zeros((M, N), torch.float32)
_ABS_INPUTS = {"a": _A_DESC, "out": _OUT_DESC}


@st.cases(
    st.case(
        _abs_entry,
        inputs=_ABS_INPUTS,
        name="harness_pipeline_abs",
        golden=lambda tensors: torch.abs(tensors["a"]),
    ),
)
def test_declared_case_runs(case_run, test_config, request):
    """The declared case compiles, runs, and matches its golden."""
    case_run.assert_passed()
    assert case_run.config is test_config
    assert test_config.platform == case_run.case.platform

    # Discovery check: with the pre-compile pool active, a discovered case owns
    # a published artifact directory. ``None`` here means collection did not see
    # the declaration and the case fell back to inline compilation.
    assert case_run.work_dir.is_dir()
    pto_roots = [
        (case_run.work_dir / sub).resolve()
        for sub in ("kernels", "ptoas")
        if (case_run.work_dir / sub).exists()
    ] or [case_run.work_dir.resolve()]
    assert [p for root in pto_roots for p in root.rglob("*.pto")]
    assert (case_run.work_dir / "kernel_config.py").is_file()
    if (
        request.config.getoption("--precompile-workers") is not None
        or request.config.getoption("--prepared-cases") is not None
    ):
        assert (case_run.work_dir / "golden.py").exists() != bool(request.config.getoption("--codegen-only"))


def _never_materialize(*_args, **_kwargs):
    raise AssertionError("inputs/golden must not run under @pytest.mark.compile(codegen_only=True)")


@pytest.mark.compile(codegen_only=True)
@st.cases(
    st.case(
        _abs_entry,
        inputs={
            "a": st.tensor((M, N), pl.FP32, init=_never_materialize),
            "out": st.tensor((M, N), pl.FP32, init=_never_materialize),
        },
        name="harness_pipeline_per_item_codegen_only",
        golden=_never_materialize,
    ),
)
def test_per_item_codegen_only_mark_skips_execution_and_exposes_work_dir(case_run, test_config):
    """Per-item @pytest.mark.compile(codegen_only=True) compiles Stage 1 and skips Stage 2/golden."""
    case_run.assert_passed()
    assert test_config.codegen_only is True
    assert case_run.case.get_codegen_only() is True
    assert case_run.work_dir.is_dir()
    pto_roots = [
        (case_run.work_dir / sub).resolve()
        for sub in ("kernels", "ptoas")
        if (case_run.work_dir / sub).exists()
    ] or [case_run.work_dir.resolve()]
    assert [p for root in pto_roots for p in root.rglob("*.pto")]
    assert (case_run.work_dir / "kernel_config.py").is_file()
    assert not (case_run.work_dir / "golden.py").exists()
    assert not (case_run.work_dir / "data").exists()


_PRECOMPILE_ABS_CASE = st.case(
    _abs_entry,
    inputs=_ABS_INPUTS,
    name="harness_pipeline_precompile_abs",
)
_PRECOMPILE_ADD_CASE = st.case(
    _add_entry,
    inputs={"a": _A_DESC, "b": _A_DESC, "out": _OUT_DESC},
    name="harness_pipeline_precompile_add",
)


@pytest.mark.stages("compile")
@st.cases(
    st.case(
        _abs_entry,
        inputs=_ABS_INPUTS,
        name="harness_pipeline_stage1_work_dir_only",
    ),
)
def test_stage1_mark_stages_compile_exposes_work_dir_without_golden(case_run):
    """@pytest.mark.stages('compile') exposes case_run.work_dir even on 0-card hosts / --codegen-only."""
    case_run.assert_passed()
    assert case_run.work_dir.is_dir()
    pto_roots = [
        (case_run.work_dir / sub).resolve()
        for sub in ("kernels", "ptoas")
        if (case_run.work_dir / sub).exists()
    ] or [case_run.work_dir.resolve()]
    assert [p for root in pto_roots for p in root.rglob("*.pto")]
    assert (case_run.work_dir / "kernel_config.py").is_file()
    assert not (case_run.work_dir / "golden.py").exists()


@pytest.mark.stages("compile")
@st.cases(
    st.case(
        _abs_entry,
        inputs=_ABS_INPUTS,
        name="harness_pipeline_stage1_case_compiled",
    ),
)
def test_stage1_case_run_compiled_l2(case_run, test_config):
    """@pytest.mark.stages('compile') + case_run.compiled returns and caches CompiledProgram."""
    from pypto.ir.compiled_program import CompiledProgram  # noqa: PLC0415

    assert case_run.work_dir.is_dir()
    compiled_prog = case_run.compiled
    assert isinstance(compiled_prog, CompiledProgram)
    assert case_run.compiled is compiled_prog
    inp = torch.full((M, N), -3.25, dtype=torch.float32)
    out = torch.zeros((M, N), dtype=torch.float32)
    compiled_prog(inp, out, config=test_config)
    assert torch.equal(out, torch.full((M, N), 3.25, dtype=torch.float32))


@pytest.mark.stages("compile")
@st.precompile(_PRECOMPILE_ABS_CASE, _PRECOMPILE_ADD_CASE)
def test_stage1_precompile_multi_program_composition(test_runner, test_config):
    """@st.precompile prebuilds multiple programs for custom multi-program execution in one item."""
    from pypto.ir.compiled_program import CompiledProgram  # noqa: PLC0415

    assert _PRECOMPILE_ABS_CASE.get_platform() is None
    assert _PRECOMPILE_ADD_CASE.get_platform() is None
    prog_abs = test_runner.compile(_PRECOMPILE_ABS_CASE)
    prog_add = test_runner.compile(_PRECOMPILE_ADD_CASE)
    assert isinstance(prog_abs, CompiledProgram)
    assert isinstance(prog_add, CompiledProgram)
    assert _PRECOMPILE_ABS_CASE.get_platform() is None
    assert _PRECOMPILE_ADD_CASE.get_platform() is None

    x = torch.full((M, N), -4.0, dtype=torch.float32)
    mid = torch.zeros((M, N), dtype=torch.float32)
    final = torch.zeros((M, N), dtype=torch.float32)
    prog_abs(x, mid, config=test_config)
    prog_add(mid, mid, final, config=test_config)
    assert torch.equal(final, torch.full((M, N), 8.0, dtype=torch.float32))


@pytest.mark.stages("compile", "execute")
@st.cases(
    st.case(
        _abs_entry,
        inputs=_ABS_INPUTS,
        name="harness_pipeline_stage1_2_case_exec_no_golden",
        golden=None,
    ),
)
def test_stage1_2_mark_stages_compile_execute_without_golden(case_run):
    """@pytest.mark.stages('compile', 'execute') executes Stage 1+2 via case_run without golden."""
    case_run.assert_passed()
    assert case_run.work_dir.is_dir()
    assert (case_run.work_dir / "kernel_config.py").is_file()
    with pytest.raises(AssertionError, match="only available under @pytest.mark.stages"):
        _ = case_run.compiled


def _compare_abs_seven(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    assert torch.equal(actual["out"], torch.full((M, N), 7.0, dtype=torch.float32))
    assert torch.equal(expected["out"], torch.zeros((M, N), dtype=torch.float32))


@st.cases(
    st.case(
        _abs_entry,
        inputs={"a": st.full((M, N), -7.0, pl.FP32), "out": st.zeros((M, N), pl.FP32)},
        name="harness_pipeline_stage1_2_3_compare_no_golden",
        golden=None,
        compare=_compare_abs_seven,
    ),
)
def test_stage1_2_3_case_run_compare_without_golden(case_run):
    """Stage 1 + Stage 2 + Stage 3 via case_run runs custom compare when golden is None."""
    case_run.assert_passed()
    assert case_run.work_dir.is_dir()


@st.cases(
    pytest.param(
        st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="harness_pipeline_cfg_ptoas",
            rtol=1e-3,
            atol=1e-4,
            golden=lambda tensors: torch.abs(tensors["a"]),
        ),
        marks=pytest.mark.compile(
            strategy=OptimizationStrategy.Default,
            memory_planner=MemoryPlanner.PTOAS,
            enable_pypto_l0c_double_buffer=False,
            enable_buffer_ir=True,
        ),
    ),
    pytest.param(
        st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="harness_pipeline_cfg_a5_only",
            rtol=1e-2,
            atol=1e-3,
            golden=lambda tensors: torch.abs(tensors["a"]),
        ),
        marks=[
            pytest.mark.platforms("a5", reason="per-entry platform routing check"),
            pytest.mark.compile(memory_planner=MemoryPlanner.DSA_RP, enable_buffer_ir=False),
        ],
    ),
)
def test_compile_mark_and_per_entry_platform_routing(case_run, test_config, test_runner):
    """@pytest.mark.compile and per-entry platforms marks propagate to compilation and test_config."""
    case_run.assert_passed()
    assert case_run.config is test_config
    assert test_runner.config is test_config
    assert test_config.rtol == case_run.case.rtol
    assert test_config.atol == case_run.case.atol
    assert test_config.memory_planner == case_run.case.get_memory_planner()
    assert test_config.strategy == case_run.case.get_strategy()
    assert test_config.platform == case_run.case.platform
    if case_run.case.name == "harness_pipeline_cfg_a5_only":
        assert test_config.platform == "a5"
        assert case_run.case.platform == "a5"
        assert case_run.case.get_memory_planner() == MemoryPlanner.DSA_RP
        assert case_run.case.get_enable_buffer_ir() is False
    else:
        assert case_run.case.get_memory_planner() == MemoryPlanner.PTOAS
        assert case_run.case.get_enable_pypto_l0c_double_buffer() is False
        assert case_run.case.get_enable_buffer_ir() is True


_SHARED_COMPILE_CASE = st.case(
    _abs_entry,
    inputs=_ABS_INPUTS,
    name="harness_pipeline_shared_case",
    golden=lambda tensors: torch.abs(tensors["a"]),
)


@st.cases(_SHARED_COMPILE_CASE)
def test_shared_case_default_compile(case_run, test_config, request):
    """Shared Case constant compiles with default Buffer IR enabled when unmarked."""
    case_run.assert_passed()
    assert case_run.case is not _SHARED_COMPILE_CASE
    assert _SHARED_COMPILE_CASE.get_platform() is None
    assert _SHARED_COMPILE_CASE.get_memory_planner() is None
    assert _SHARED_COMPILE_CASE.get_enable_buffer_ir() is True
    assert case_run.case.get_enable_buffer_ir() is True
    assert case_run.config is test_config
    if (
        request.config.getoption("--precompile-workers") is not None
        or request.config.getoption("--prepared-cases") is not None
    ):
        assert case_run.work_dir is not None
        compiled_dir = (
            case_run.work_dir.parent.parent if case_run.work_dir.parent.name == "runs" else case_run.work_dir
        )
        assert compiled_dir.name.endswith("@buffer_ir")
        assert (compiled_dir / "buffer_ir.msgpack").exists()


@pytest.mark.compile(memory_planner=MemoryPlanner.PTOAS, enable_buffer_ir=False)
@st.cases(_SHARED_COMPILE_CASE)
def test_shared_case_compile_override(case_run, test_config, test_runner, request):
    """Reusing the same Case under @pytest.mark.compile builds a distinct Stage 1 artifact."""
    case_run.assert_passed()
    assert case_run.case is not _SHARED_COMPILE_CASE
    assert _SHARED_COMPILE_CASE.get_memory_planner() is None
    assert _SHARED_COMPILE_CASE.get_enable_buffer_ir() is True
    assert case_run.case.get_memory_planner() == MemoryPlanner.PTOAS
    assert case_run.case.get_enable_buffer_ir() is False
    assert test_config.memory_planner == MemoryPlanner.PTOAS
    assert test_runner.config is test_config
    if (
        request.config.getoption("--precompile-workers") is not None
        or request.config.getoption("--prepared-cases") is not None
    ):
        assert case_run.work_dir is not None
        compiled_dir = (
            case_run.work_dir.parent.parent if case_run.work_dir.parent.name == "runs" else case_run.work_dir
        )
        assert compiled_dir.name.endswith("@ptoas")
        assert not (compiled_dir / "buffer_ir.msgpack").exists()


@pytest.mark.compile(memory_planner="dsa-rp")
def test_direct_jit_test_config_receives_compile_mark(test_config):
    """Direct @pl.jit(..., config=test_config) tests receive @pytest.mark.compile overrides."""
    assert test_config.memory_planner == MemoryPlanner.DSA_RP


@st.cases(
    pytest.param(
        st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="harness_pipeline_per_entry_dfx",
            golden=lambda tensors: torch.abs(tensors["a"]),
        ),
        marks=pytest.mark.dfx(dump_args=2),
    ),
)
def test_per_entry_dfx_mark_propagates_to_test_config(case_run, test_config):
    """Per-entry @pytest.mark.dfx skips under --codegen-only and sets test_config on device runs."""
    case_run.assert_passed()
    assert case_run.config is test_config
    assert test_config.enable_dump_args == 2
    assert test_config.save_kernels is True


@pytest.mark.ci_unscheduled(tier="manual", reason="manual tier skip contract check")
def test_manual_tier_skips_unless_explicitly_requested():
    """Runs only when PYPTO_CI_TIER=manual; skipped by default in local and CI runs."""
    assert os.environ.get("PYPTO_CI_TIER") == "manual"


class TestSharedRun:
    """One declared case, several test functions, one device run.

    A swimlane or dump-args group asserts a dozen different things about a
    single profiled run.  Written as ``@st.cases(SAME_CASE)`` on each test, the
    device work has to happen once: the artifact is already shared, so
    scheduling a run per assertion buys nothing and costs a card run each time.

    Driven against ``_schedule_exec_after_golden`` directly rather than through
    a session, because the property is about how many executions are submitted
    -- something a passing test run cannot show.
    """

    @staticmethod
    def _artifact(tmp_path):
        class _Artifact:
            error = None
            work_dir = tmp_path

        return _Artifact()

    def test_one_submit_per_key(self, tmp_path, monkeypatch):
        submitted: list[str] = []

        class _Pool:
            def submit(self, _fn, _tc, cache_key, _artifact):
                submitted.append(cache_key)
                fut = Future()
                fut.set_result(None)
                return fut

        monkeypatch.setattr(tr, "_execute_pool", _Pool())
        monkeypatch.setattr(tr, "_execute_futures", {})
        monkeypatch.setitem(tr._pipeline_ctx, "codegen_only", True)

        tc = _StubCase(rtol=1e-5, atol=1e-5)
        artifact = self._artifact(tmp_path)
        first = tr._schedule_exec_after_golden(tc, "shared@a2a3@default", artifact)
        second = tr._schedule_exec_after_golden(tc, "shared@a2a3@default", artifact)

        assert submitted == ["shared@a2a3@default"], "the second declaration re-ran the case"
        assert first is second, "both tests must await the same run"

    def test_a_name_collision_is_named_not_absorbed(self, tmp_path, monkeypatch):
        """Same key, different tolerance means two cases share a name.

        They already share the compile artifact and its golden.py, so silently
        reusing the run would validate one case against the other's threshold.
        """

        class _Pool:
            def submit(self, _fn, _tc, _cache_key, _artifact):
                fut = Future()
                fut.set_result(None)
                return fut

        monkeypatch.setattr(tr, "_execute_pool", _Pool())
        monkeypatch.setattr(tr, "_execute_futures", {})
        monkeypatch.setitem(tr._pipeline_ctx, "codegen_only", True)

        artifact = self._artifact(tmp_path)
        tr._schedule_exec_after_golden(_StubCase(1e-5, 1e-5), "dup@a2a3@default", artifact)
        with pytest.raises(AssertionError, match="disagree on tolerance"):
            tr._schedule_exec_after_golden(_StubCase(1e-3, 1e-3), "dup@a2a3@default", artifact)


class TestDfxExecutionIsolationAndParity:
    """Shared Stage 1 compilation + isolated Stage 2 DFX directories + test_config parity."""

    def test_shared_compile_key_and_isolated_stage2_directories(self, tmp_path):
        plain = st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="dfx_shared_stage1",
            golden=lambda t: torch.abs(t["a"]),
        ).for_platform("a2a3")
        swimlane_dfx = DfxOptions(enable_chip_swimlane=4)
        dump_dfx = DfxOptions(enable_dump_args=1, enable_scope_stats=True)

        # Stage 1 _cache_key depends on compile settings alone, independent of Stage 2 DfxOptions.
        base_key = tr._cache_key(plain)
        assert base_key == "dfx_shared_stage1@a2a3@default@buffer_ir"

        assert tr._dfx_run_tag(None) == ""
        assert tr._dfx_run_tag(DfxOptions()) == ""
        assert tr._dfx_run_tag(swimlane_dfx) == "dfx_sw4_da0_pmu0_dep0_sc0"
        assert tr._dfx_run_tag(dump_dfx) == "dfx_sw0_da1_pmu0_dep0_sc1"

        compiled = tmp_path / base_key
        (compiled / "kernels").mkdir(parents=True)
        (compiled / "kernels" / "k.cpp").write_text("// kernel")
        (compiled / "orchestration").mkdir()
        (compiled / "orchestration" / "o.cpp").write_text("// orch")
        (compiled / "kernel_config.py").write_text("RUNTIME_CONFIG = {}")
        (compiled / "golden.py").write_text("RTOL = 1e-5\nATOL = 1e-5\n")
        (compiled / "data" / "in").mkdir(parents=True)
        (compiled / "data" / "in" / "a.pt").write_bytes(b"in")
        (compiled / "data" / "out").mkdir(parents=True)
        (compiled / "data" / "out" / "out.pt").write_bytes(b"out")
        (compiled / "data" / "actual").mkdir(parents=True)
        (compiled / "data" / "actual" / "out.pt").write_bytes(b"non_dfx_actual")

        assert tr._execution_work_dir(compiled, DfxOptions()) == compiled
        exec_dir = tr._execution_work_dir(compiled, swimlane_dfx)
        assert exec_dir == compiled / "runs" / "dfx_sw4_da0_pmu0_dep0_sc0"
        assert (exec_dir / "kernels").is_symlink()
        assert (exec_dir / "kernel_config.py").is_symlink()
        assert (exec_dir / "golden.py").is_file() and not (exec_dir / "golden.py").is_symlink()
        assert (exec_dir / "data" / "in").is_symlink()
        assert (exec_dir / "data" / "out").is_symlink()
        assert not (exec_dir / "data" / "actual").exists()
        assert not (exec_dir / "dfx_outputs").exists()

    def test_pipeline_golden_preserves_stage_contracts_and_errors(self, tmp_path, monkeypatch):
        keys = ("plain", "compare", "codegen", "compile", "distributed", "broken")
        cases = {key: SimpleNamespace(_needs_golden=key != "compare") for key in keys}
        futures = {}
        for key in keys:
            future: Future = Future()
            future.set_result(
                tr.CompileArtifact(
                    work_dir=tmp_path / key,
                    resolved_platform="a2a3",
                    codegen_only=key == "codegen",
                    stage1_only=key == "compile",
                    is_distributed=key == "distributed",
                )
            )
            futures[key] = future
        generated = {}

        def write_golden(case, path, *, compute_expected):
            assert case is cases[path.parent.name]
            generated[path.parent.name] = compute_expected
            if path.parent.name == "broken":
                raise ValueError("reference failed")

        monkeypatch.setattr(tr, "_compile_futures", futures)
        monkeypatch.setattr(tr, "_write_golden_for_test_case", write_golden)
        tr._publish_prepared_manifest(tmp_path, cases, {"broken"}, pipeline_golden=True)
        assert generated == {"plain": True, "compare": False, "broken": True}
        assert json.loads((tmp_path / "prepared.json").read_text()) == list(keys)
        assert "reference failed" in (tmp_path / "broken" / ".compile_error").read_text()
        with pytest.raises(pytest.UsageError, match="reference failed"):
            tr._publish_prepared_manifest(tmp_path / "required", cases, pipeline_golden=True)
        assert not (tmp_path / "required" / "prepared.json").exists()

    def test_deduplicated_dfx_runs_and_case_run_resolution(self, tmp_path, monkeypatch):
        submitted: list[tuple[str, Path, DfxOptions]] = []

        class _Pool:
            def submit(self, _fn, _tc, exec_key, exec_artifact):
                submitted.append((exec_key, exec_artifact.work_dir, tr._exec_dfx_by_key[exec_key]))
                fut = Future()
                fut.set_result(tr.RunResult(passed=True, test_name="shared_dfx"))
                return fut

        plain = st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="shared_dfx",
            golden=lambda t: torch.abs(t["a"]),
        ).for_platform("a2a3")
        key = tr._cache_key(plain)
        compiled = tmp_path / key
        compiled.mkdir(parents=True)
        cfut: Future = Future()
        cfut.set_result(tr.CompileArtifact(work_dir=compiled, resolved_platform="a2a3"))

        monkeypatch.setattr(tr, "_execute_pool", _Pool())
        monkeypatch.setattr(tr, "_execute_futures", {})
        monkeypatch.setattr(tr, "_exec_dfx_by_key", {})
        monkeypatch.setattr(tr, "_compile_futures", {key: cfut})
        # This test models the compile pool, even inside a prepared-case session.
        monkeypatch.delitem(tr._pipeline_ctx, "prepared_cases", raising=False)
        monkeypatch.setitem(tr._pipeline_ctx, "codegen_only", False)
        monkeypatch.setitem(tr._pipeline_ctx, "cache_dir", tmp_path)

        # 1) Non-DFX run executes in compiled work_dir.
        tr.set_current_item_dfx(DfxOptions())
        try:
            f_plain = tr._schedule_exec_after_golden(plain, key, cfut.result())
            plain_run = st.CaseRun(plain, f_plain.result())
            assert plain_run.work_dir == compiled

            # 2) Three methods sharing @pytest.mark.dfx(swimlane=True) deduplicate to 1 run in runs/<tag>.
            sw_dfx = DfxOptions(enable_chip_swimlane=4)
            tr.set_current_item_dfx(sw_dfx)
            f_sw1 = tr._schedule_exec_after_golden(plain, key, cfut.result())
            f_sw2 = tr._schedule_exec_after_golden(plain, key, cfut.result())
            f_sw3 = tr._schedule_exec_after_golden(plain, key, cfut.result())
            assert f_sw1 is f_sw2 is f_sw3

            expected_run_dir = compiled / "runs" / "dfx_sw4_da0_pmu0_dep0_sc0"
            record = expected_run_dir / "dfx_outputs" / "chip_swimlane_records.json"
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text("{}")

            sw_run = st.CaseRun(plain, f_sw1.result())
            assert sw_run.work_dir == expected_run_dir
            assert sw_run.dfx("chip_swimlane_records.json") == record
        finally:
            tr.set_current_item_dfx(None)

        assert len(submitted) == 2
        assert submitted[0] == (key, compiled, DfxOptions())
        assert submitted[1] == (
            f"{key}@dfx_sw4_da0_pmu0_dep0_sc0",
            compiled / "runs" / "dfx_sw4_da0_pmu0_dep0_sc0",
            DfxOptions(enable_chip_swimlane=4),
        )
        assert tr._resolve_case_dfx(Mock(), DfxOptions(enable_pmu=2)) == DfxOptions(enable_pmu=2)

    @pytest.mark.dfx(dump_args=True)
    def test_function_scoped_test_config_matches_active_item(self, test_config, request):
        """Function-scoped test_config resolves the exact per-item platform and DFX as test_runner."""
        cli_dump = request.config.getoption("--dump-args") or 1
        assert test_config.enable_dump_args == cli_dump
        assert test_config.save_kernels is True
        case = st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="config_parity_case",
            golden=lambda t: torch.abs(t["a"]),
        )
        runner = tr.TestRunner()
        assert tr._current_item_platform["value"] == test_config.platform
        assert tr._current_item_dfx["value"] == test_config.dfx_options()
        assert tr._resolve_platform(runner.config.platform, case) == test_config.platform
        assert runner._effective_dfx(case) == test_config.dfx_options()
        assert SimpleNamespace(cfg=test_config).cfg.dfx_options().enable_dump_args == cli_dump

    def test_function_scoped_test_config_default_and_codegen_parity(self, test_config):
        case = st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="config_default_parity_case",
            golden=lambda t: torch.abs(t["a"]),
        )
        runner = tr.TestRunner()
        assert tr._current_item_platform["value"] == test_config.platform
        assert tr._current_item_dfx["value"] == test_config.dfx_options()
        assert tr._resolve_platform(runner.config.platform, case) == test_config.platform
        assert runner._effective_dfx(case) == test_config.dfx_options()

    @pytest.mark.isolated_process(reason="verify per-item forked subprocess isolation")
    def test_isolated_process_runs_in_forked_child(self, request):
        if request.config.getoption("--codegen-only"):
            assert os.getpid() == _IMPORT_PID
        else:
            assert os.getpid() != _IMPORT_PID

    def test_prepared_cases_deduplicates_within_session_and_reruns_across_sessions(
        self, tmp_path, monkeypatch
    ):
        case = st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="prepared_session_scope",
            golden=lambda t: torch.abs(t["a"]),
        ).for_platform("a2a3")
        key = tr._cache_key(case)
        compiled = tmp_path / key
        compiled.mkdir(parents=True)
        (compiled / "golden.py").write_text("RTOL = 1e-5\nATOL = 1e-5\n")
        (tmp_path / "prepared.json").write_text(json.dumps([key]), encoding="utf-8")

        exec_calls: list[tuple[Path, str, DfxOptions]] = []

        def execute(wd, plat, _dev, dfx, validate):
            exec_calls.append((wd, plat, dfx))
            recording = wd / f"dfx_outputs/recording_{len(exec_calls)}/execution_1"
            recording.mkdir(parents=True)
            (recording / "chip_swimlane_records.json").write_text(str(len(exec_calls)), encoding="utf-8")

        monkeypatch.setattr(exec_art_mod, "execute_artifact_dir", execute)
        monkeypatch.setattr(
            tr,
            "_validate_after_device_run",
            lambda tc, _wd, elapsed: tr.RunResult(
                passed=True, test_name=tc.get_name(), execution_time=elapsed
            ),
        )
        monkeypatch.setattr(tr, "_pipeline_ctx", {})
        monkeypatch.setattr(tr, "_prepared_executed", set())

        runner = tr.TestRunner(
            RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD)
        )
        sw_dfx = DfxOptions(enable_chip_swimlane=2)

        tr.configure_prepared_cases(tmp_path, None, session_id="session_1")
        assert runner._run_prepared(case, key, "a2a3", sw_dfx).passed
        # Clear in-process set to simulate a sibling xdist worker in the same session_1.
        tr._prepared_executed.clear()
        assert runner._run_prepared(case, key, "a2a3", sw_dfx).passed
        assert len(exec_calls) == 1

        # A subsequent pytest invocation with a new session_id must re-execute on device.
        tr.configure_prepared_cases(tmp_path, None, session_id="session_2")
        result = runner._run_prepared(case, key, "a2a3", sw_dfx)
        assert result.passed
        assert len(exec_calls) == 2
        monkeypatch.setitem(tr._current_item_dfx, "value", sw_dfx)
        record = st.CaseRun(case, result).dfx("chip_swimlane_records.json")
        assert record.read_text(encoding="utf-8") == "2"
        archived = list(exec_calls[-1][0].glob("previous-*/dfx_outputs/recording_1/execution_1/*.json"))
        assert [path.read_text(encoding="utf-8") for path in archived] == ["1"]

    def test_inline_dfx_artifact_work_dir_with_non_default_memory_planner(
        self, tmp_path, monkeypatch, request
    ):
        if request.config.getoption("--codegen-only"):
            pytest.skip("runtime execution test skipped under --codegen-only")
        from pypto.runtime import device_runner as dev_runner_mod  # noqa: PLC0415

        case = st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="inline_ptoas_dfx",
            golden=lambda t: torch.abs(t["a"]),
        ).for_platform("a2a3sim")
        inline_dir = tmp_path / "inline_work"
        (inline_dir / "kernels").mkdir(parents=True)
        (inline_dir / "kernels" / "k.cpp").write_text("// kernel")
        (inline_dir / "orchestration").mkdir()
        (inline_dir / "orchestration" / "o.cpp").write_text("// orch")

        monkeypatch.setattr(tr, "_pipeline_ctx", {})
        monkeypatch.setattr(tr, "_compile_futures", {})
        monkeypatch.setattr(tr, "_prepared_executed", set())
        monkeypatch.setattr(tr, "_inline_exec_dirs", {})
        monkeypatch.setattr(tr, "_temp_inline_dirs", [])
        monkeypatch.setattr(tr, "_current_item_dfx", {"value": DfxOptions(enable_dump_args=1)})
        monkeypatch.setattr(tr, "_inline_work_dir", lambda *_a: (inline_dir, False))
        monkeypatch.setattr(tr, "_install_backend", lambda *_a: None)
        monkeypatch.setattr(tr, "_compile_case_program", lambda *_a, **_kw: None)
        monkeypatch.setattr(tr, "_write_golden_for_test_case", lambda *_a: None)
        monkeypatch.setattr(dev_runner_mod, "_compile_and_assemble", lambda *_a: (Mock(), None, {}))
        monkeypatch.setattr(tr, "_execute_golden_case", lambda *_a, **_kw: None)

        cfg = RunConfig(
            backend_type=BackendType.Ascend910,
            execution_mode=ExecutionMode.SIM,
            memory_planner=MemoryPlanner.PTOAS,
            enable_dump_args=1,
            save_kernels=True,
        )
        res = tr.TestRunner(cfg).run(case)
        assert res.passed
        assert tr.artifact_work_dir(case) == inline_dir

    def test_task_submit_unbatched_dfx_and_forked_child_direct_execution(self, tmp_path, monkeypatch):
        case = st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="direct_fallback_case",
            golden=lambda t: torch.abs(t["a"]),
        ).for_platform("a2a3")
        key = tr._cache_key(case)
        compiled = tmp_path / key
        compiled.mkdir(parents=True)
        (compiled / "golden.py").write_text("RTOL = 1e-5\nATOL = 1e-5\n")
        cfut: Future = Future()
        cfut.set_result(tr.CompileArtifact(work_dir=compiled, resolved_platform="a2a3"))

        ready_evt = threading.Event()
        ready_evt.set()
        ts_calls: list[tuple[Path, str, DfxOptions]] = []
        direct_calls: list[tuple[Path, str, DfxOptions]] = []

        monkeypatch.setattr(tr, "_compile_futures", {key: cfut})
        monkeypatch.setattr(tr, "_case_to_batch", {})
        monkeypatch.setattr(tr, "_batches_ready", ready_evt)
        monkeypatch.setattr(tr, "_inline_exec_dirs", {})
        monkeypatch.setattr(
            tr,
            "_pipeline_ctx",
            {
                "cache_dir": tmp_path,
                "session_platform": "a2a3",
                "memory_planner": None,
                "codegen_only": False,
                "execute_mode": "task-submit",
                "runs_by_key": {},
            },
        )
        monkeypatch.setattr(tr, "_write_golden_for_test_case", lambda *_a: None)
        monkeypatch.setattr(
            tr,
            "_validate_after_device_run",
            lambda tc, _wd, elapsed: tr.RunResult(
                passed=True, test_name=tc.get_name(), execution_time=elapsed
            ),
        )
        monkeypatch.setattr(
            tr,
            "_run_artifact_via_task_submit",
            lambda wd, plat, dfx, *_a: (ts_calls.append((wd, plat, dfx)) or True, None, 3),
        )
        monkeypatch.setattr(
            exec_art_mod,
            "execute_artifact_dir",
            lambda wd, plat, _dev, dfx=None, validate=False: direct_calls.append((wd, plat, dfx)),
        )

        # 1) _batch_submitter skips compile_key when runs_by_key explicitly omits it (isolated_process).
        monkeypatch.setattr(tr, "_execute_pool", Mock())
        tr._batch_submitter(64, tmp_path)
        assert tr._case_to_batch == {}

        # 2) Unbatched DFX variant in task-submit parent falls back to _run_artifact_via_task_submit.
        dump_dfx = DfxOptions(enable_dump_args=1)
        monkeypatch.setattr(tr, "_pipeline_pid", os.getpid())
        monkeypatch.setattr(tr, "_current_item_dfx", {"value": dump_dfx})
        tr.quiesce_pipeline_before_fork()
        npu_cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD)
        res_ts = tr.TestRunner(npu_cfg).run(case)
        assert res_ts.passed
        assert len(ts_calls) == 1
        assert ts_calls[0][0] == compiled / "runs" / "dfx_sw0_da1_pmu0_dep0_sc0"
        assert tr._last_device["value"] == 3
        assert tr.artifact_work_dir(case) == compiled / "runs" / "dfx_sw0_da1_pmu0_dep0_sc0"

        # 3) Forked child (_pipeline_pid != os.getpid()) runs directly without touching parent pools.
        dead_ready = threading.Event()  # unset — child must NOT block on _batches_ready
        monkeypatch.setattr(tr, "_batches_ready", dead_ready)
        monkeypatch.setattr(tr, "_pipeline_pid", os.getpid() + 99999)
        monkeypatch.setitem(tr._pipeline_ctx, "execute_mode", "device-pool")
        res_fork = tr.TestRunner(npu_cfg).run(case)
        assert res_fork.passed
        assert len(direct_calls) == 1
        assert direct_calls[0][0] == compiled / "runs" / "dfx_sw0_da1_pmu0_dep0_sc0"


def _build_l3_per_rank_jit_host():
    import pypto.language.distributed as pld  # noqa: PLC0415

    nr = pl.dynamic("NR")

    @pl.jit.incore
    def _scale_incore(
        inp: pl.Tensor[[1, N], pl.FP32],
        out: pl.Out[pl.Tensor[[1, N], pl.FP32]],
    ) -> pl.Tensor[[1, N], pl.FP32]:
        tile_x = pl.load(inp, [0, 0], [1, N])
        return pl.store(pl.add(tile_x, tile_x), [0, 0], out)

    @pl.jit
    def _scale_chip(
        inp: pl.Tensor[[1, N], pl.FP32],
        out: pl.Out[pl.Tensor[[1, N], pl.FP32]],
    ) -> pl.Tensor[[1, N], pl.FP32]:
        return _scale_incore(inp, out)

    @pl.jit.host
    def _host_orch(
        x: pl.Tensor[[nr, 1, N], pl.FP32],
        y: pl.Out[pl.Tensor[[nr, 1, N], pl.FP32]],
    ) -> pl.Tensor[[nr, 1, N], pl.FP32]:
        for r in pl.range(pld.world_size()):
            _scale_chip(x[r], y[r], worker=r)
        return y

    return _host_orch


def _build_l3_tuple_program():
    @pl.program
    class _L3TupleProg:
        @pl.function(type=pl.FunctionType.InCore)
        def sum_diff_k(
            self,
            a: pl.Tensor[[M, N], pl.FP32],
            b: pl.Tensor[[M, N], pl.FP32],
            out_sum: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            out_diff: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        ) -> tuple[pl.Tensor[[M, N], pl.FP32], pl.Tensor[[M, N], pl.FP32]]:
            ta = pl.load(a, [0, 0], [M, N])
            tb = pl.load(b, [0, 0], [M, N])
            rs = pl.store(pl.add(ta, tb), [0, 0], out_sum)
            rd = pl.store(pl.sub(ta, tb), [0, 0], out_diff)
            return rs, rd

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            a: pl.Tensor[[M, N], pl.FP32],
            b: pl.Tensor[[M, N], pl.FP32],
            out_sum: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            out_diff: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        ) -> tuple[pl.Tensor[[M, N], pl.FP32], pl.Tensor[[M, N], pl.FP32]]:
            return self.sum_diff_k(a, b, out_sum, out_diff)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            a: pl.Tensor[[M, N], pl.FP32],
            b: pl.Tensor[[M, N], pl.FP32],
            out_sum: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            out_diff: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        ) -> tuple[pl.Tensor[[M, N], pl.FP32], pl.Tensor[[M, N], pl.FP32]]:
            return self.chip_orch(a, b, out_sum, out_diff)

    return _L3TupleProg


class TestThreeStageRunnerAndDistributedL3:
    """Unit & harness tests for always-on work_dir, compile kwargs, and 2-phase L3 execution."""

    def test_inline_and_prepared_work_dir_retention_and_cleanup(self, tmp_path, monkeypatch, request):
        if request.config.getoption("--codegen-only"):
            pytest.skip("runtime execution test skipped under --codegen-only")
        from pypto.runtime import device_runner as dev_runner_mod  # noqa: PLC0415

        monkeypatch.setattr(tr, "_pipeline_ctx", {})
        monkeypatch.setattr(tr, "_compile_futures", {})
        monkeypatch.setattr(tr, "_prepared_executed", set())
        monkeypatch.setattr(tr, "_inline_exec_dirs", {})
        monkeypatch.setattr(tr, "_temp_inline_dirs", [])
        monkeypatch.setattr(dev_runner_mod, "_compile_and_assemble", lambda *_a: (Mock(), "sim", {}))
        monkeypatch.setattr(tr, "_execute_golden_case", lambda *_a, **_kw: None)

        inline_case = st.case(
            _abs_entry,
            inputs=_ABS_INPUTS,
            name="inline_workdir_check",
            golden=lambda t: torch.abs(t["a"]),
        ).for_platform("a2a3sim")
        cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.SIM)
        res = tr.TestRunner(cfg).run(inline_case)
        run_view = st.CaseRun(inline_case, res, config=cfg)
        run_view.assert_passed()
        wd = run_view.work_dir
        assert wd.is_dir()
        assert list(wd.rglob("*.pto"))
        assert (wd / "kernel_config.py").is_file()
        assert wd in tr._temp_inline_dirs

        # Fixture finalizer cleanup removes temporary inline dirs.
        tr.cleanup_inline_exec_dirs()
        assert not wd.exists()

        # Prepared-cases mode also supports per-item codegen_only=True and non-None work_dir.
        cg_case = st.case(
            _abs_entry,
            inputs={
                "a": st.tensor((M, N), pl.FP32, init=_never_materialize),
                "out": st.tensor((M, N), pl.FP32, init=_never_materialize),
            },
            name="prepared_cg_only_check",
            golden=_never_materialize,
        ).bind_item("a2a3", codegen_only=True)
        cg_key = tr._cache_key(cg_case)
        prep_dir = tmp_path / "prepared"
        tr._install_backend(BackendType.Ascend910)
        tr._compile_for_cache(cg_case, prep_dir / cg_key, "a2a3", False, False, None)
        (prep_dir / "prepared.json").write_text(json.dumps([cg_key]), encoding="utf-8")
        tr.configure_prepared_cases(prep_dir, None, session_id="cg_sess")
        cg_cfg = RunConfig(
            backend_type=BackendType.Ascend910,
            execution_mode=ExecutionMode.ONBOARD,
            codegen_only=True,
        )
        cg_res = tr.TestRunner(cg_cfg).run(cg_case)
        cg_view = st.CaseRun(cg_case, cg_res, config=cg_cfg)
        cg_view.assert_passed()
        assert cg_view.work_dir == prep_dir / cg_key
        assert list(cg_view.work_dir.rglob("*.pto"))
        assert (cg_view.work_dir / "kernel_config.py").is_file()
        assert not (cg_view.work_dir / "golden.py").exists()

    def test_compile_overrides_propagate_to_pass_context_and_distributed_config(self, tmp_path, monkeypatch):
        from pypto import passes as _passes  # noqa: PLC0415

        captured: dict[str, Any] = {}

        def _spy_compile(_prog: Any, **kwargs: Any) -> Any:
            ctx = _passes.PassContext.current()
            assert ctx is not None
            captured["memory_planner"] = ctx.get_memory_planner()
            captured["enable_buffer_ir"] = ctx.get_enable_buffer_ir()
            captured["enable_software_pipeline"] = ctx.get_enable_software_pipeline()
            captured["runtime"] = ctx.get_runtime()
            captured["sync_strategy"] = ctx.get_sync_strategy()
            captured["kwargs"] = kwargs
            return "compiled_sentinel"

        monkeypatch.setattr(tr.ir, "compile", _spy_compile)

        l3_case = st.case(
            _build_l3_per_rank_jit_host,
            inputs={"x": st.ones((2, 1, N), pl.FP32), "y": st.zeros((2, 1, N), pl.FP32)},
            name="spy_l3_compile_knobs",
            golden=lambda t: t["x"] * 2.0,
        ).bind_item(
            "a5",
            memory_planner=MemoryPlanner.PYPTO,
            sync_strategy=_passes.AutoSyncStrategy.BUFID,
            enable_software_pipeline=True,
            runtime=_passes.RuntimeKind.HOST_BUILD_GRAPH,
            num_sub_workers=2,
            aicpu_thread_num=4,
            multi_card=4,
        )
        out = tr._compile_case_program(
            l3_case,
            l3_case.get_program(),
            output_dir=str(tmp_path / "spy_out"),
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
        )
        assert out == "compiled_sentinel"
        assert captured["memory_planner"] == MemoryPlanner.PYPTO
        assert captured["enable_buffer_ir"] is False
        assert captured["enable_software_pipeline"] is True
        assert captured["runtime"] == _passes.RuntimeKind.HOST_BUILD_GRAPH
        assert captured["sync_strategy"] == _passes.AutoSyncStrategy.BUFID
        dc = captured["kwargs"]["distributed_config"]
        assert dc.device_ids == [0, 1, 2, 3]
        assert dc.num_sub_workers == 2
        assert dc.runtime == "host_build_graph"
        assert dc.aicpu_thread_num == 4

        # Runner-level RunConfig(enable_software_pipeline=True) also disables default Buffer IR
        # and keys with @swpipe1 without @buffer_ir.
        default_case = st.case(_abs_entry, inputs=_ABS_INPUTS, name="swpipe_runner_cfg").for_platform("a2a3")
        assert "@swpipe1" in tr._cache_key(default_case, "a2a3", session_software_pipeline=True)
        assert "@buffer_ir" not in tr._cache_key(default_case, "a2a3", session_software_pipeline=True)
        tr._compile_case_program(
            default_case,
            default_case.get_program(),
            output_dir=str(tmp_path / "spy_swpipe_runner"),
            backend_type=BackendType.Ascend910,
            execution_mode=ExecutionMode.ONBOARD,
            enable_software_pipeline=True,
        )
        assert captured["enable_software_pipeline"] is True
        assert captured["enable_buffer_ir"] is False

    def test_recursive_next_levels_leaf_chip_prebuild(self, tmp_path, monkeypatch, request):
        if request.config.getoption("--codegen-only"):
            pytest.skip("runtime execution test skipped under --codegen-only")
        from pypto.runtime import device_runner as dev_runner_mod  # noqa: PLC0415

        nested_a = tmp_path / "next_levels" / "host_0" / "next_levels" / "chip_a"
        flat_b = tmp_path / "next_levels" / "chip_b"
        non_chip = tmp_path / "next_levels" / "host_0"
        nested_a.mkdir(parents=True)
        flat_b.mkdir(parents=True)
        (nested_a / "kernel_config.py").write_text("RUNTIME_CONFIG = {}\n", encoding="utf-8")
        (flat_b / "kernel_config.py").write_text("RUNTIME_CONFIG = {}\n", encoding="utf-8")
        (non_chip / "host_meta.json").write_text("{}\n", encoding="utf-8")

        built: list[tuple[Path, str]] = []
        monkeypatch.setattr(
            dev_runner_mod,
            "_compile_and_assemble",
            lambda chip_dir, plat: built.append((chip_dir, plat)) or (Mock(), "tmr", {}),
        )
        tr._prebuild_distributed_chips(tmp_path, "a2a3")
        assert built == [(flat_b, "a2a3"), (nested_a, "a2a3")]

    def test_l3_two_phase_prepare_skip_execute_validate_and_dfx(self, tmp_path, monkeypatch, request):
        if request.config.getoption("--codegen-only"):
            pytest.skip("runtime execution test skipped under --codegen-only")
        from pypto import passes as _passes  # noqa: PLC0415
        from pypto.runtime import device_runner as dev_runner_mod  # noqa: PLC0415
        from pypto.runtime import distributed_runner as dist_runner_mod  # noqa: PLC0415

        monkeypatch.setattr(tr, "_pipeline_ctx", {})
        monkeypatch.setattr(tr, "_compile_futures", {})
        monkeypatch.setattr(tr, "_prepared_executed", set())
        monkeypatch.setattr(tr, "_inline_exec_dirs", {})
        monkeypatch.setattr(tr, "_temp_inline_dirs", [])

        assembled_chips: list[tuple[str, str]] = []
        monkeypatch.setattr(
            dev_runner_mod,
            "_compile_and_assemble",
            lambda chip_dir, plat: assembled_chips.append((chip_dir.name, plat)) or (Mock(), "hbg", {}),
        )

        mc_case = st.case(
            _build_l3_per_rank_jit_host,
            inputs={
                "x": st.full((2, 1, N), 3.0, pl.FP32),
                "y": st.zeros((2, 1, N), pl.FP32),
            },
            name="l3_two_phase_jit_host",
            golden=lambda t: t["x"] * 2.0,
        ).bind_item(
            "a2a3",
            runtime=_passes.RuntimeKind.HOST_BUILD_GRAPH,
            num_sub_workers=1,
            aicpu_thread_num=4,
            multi_card=2,
        )
        single_rank_case = st.case(
            _build_l3_tuple_program,
            inputs={
                "a": st.full((M, N), 5.0, pl.FP32),
                "b": st.full((M, N), 2.0, pl.FP32),
            },
            name="l3_single_rank_tuple",
            golden=lambda t: (t["a"] + t["b"], t["a"] - t["b"]),
        ).bind_item("a2a3")

        prep_dir = tmp_path / "prepared_l3"
        prep_dir.mkdir()
        tr._install_backend(BackendType.Ascend910)
        mc_art = tr._fused_compile_task(mc_case, prep_dir, "a2a3", False, False, None)
        sr_art = tr._fused_compile_task(single_rank_case, prep_dir, "a2a3", False, False, None)
        assert mc_art.error is None and mc_art.is_distributed is True
        assert sr_art.error is None and sr_art.is_distributed is True
        assert (mc_art.work_dir / "distributed_meta.json").is_file()
        assert (sr_art.work_dir / "distributed_meta.json").is_file()
        assert len(assembled_chips) >= 2

        mc_meta = json.loads((mc_art.work_dir / "distributed_meta.json").read_text(encoding="utf-8"))
        sr_meta = json.loads((sr_art.work_dir / "distributed_meta.json").read_text(encoding="utf-8"))
        assert mc_meta["distributed_config"] == {
            "device_ids": [0, 1],
            "num_sub_workers": 1,
            "runtime": "host_build_graph",
            "aicpu_thread_num": 4,
        }
        # Unmarked L3 case (multi_card is None) defaults to n_ranks=1 -> device_ids=[0].
        assert sr_meta["distributed_config"]["device_ids"] == [0]

        mc_key = tr._cache_key(mc_case)
        sr_key = tr._cache_key(single_rank_case)
        (prep_dir / "prepared.json").write_text(json.dumps([mc_key, sr_key]), encoding="utf-8")

        # 1) Stage 2 onboard with only 1 device [0]: multi_card(2) skips cleanly, single-rank L3 runs on [0].
        tr.configure_prepared_cases(prep_dir, None, session_id="l3_s1", device_ids=[0])
        onboard_cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD)
        with pytest.raises(pytest.skip.Exception, match=r"requires 2 devices, got \[0\]"):
            tr.TestRunner(onboard_cfg).run(mc_case)

        dispatched: list[tuple[list[int], str, int, int, Path]] = []

        def _fake_exec_dist(compiled: Any, coerced_args: Any, config: Any = None) -> None:
            dc = compiled._distributed_config
            dispatched.append(
                (
                    list(dc.device_ids),
                    dc.runtime,
                    dc.num_sub_workers,
                    dc.aicpu_thread_num,
                    compiled.output_dir,
                )
            )
            if len(coerced_args) == 4:
                coerced_args[2].copy_(coerced_args[0] + coerced_args[1])
                coerced_args[3].copy_(coerced_args[0] - coerced_args[1])
            else:
                coerced_args[1].copy_(coerced_args[0] * 2.0)
            if config is not None and config.enable_dep_gen:
                for rank_idx in range(len(dc.device_ids)):
                    dep_file = compiled.output_dir / "dfx_outputs" / f"rank{rank_idx}" / "d0" / "deps.json"
                    dep_file.parent.mkdir(parents=True, exist_ok=True)
                    dep_file.write_text("{}", encoding="utf-8")

        monkeypatch.setattr(dist_runner_mod, "_execute_distributed", _fake_exec_dist)

        sr_res = tr.TestRunner(onboard_cfg).run(single_rank_case)
        sr_view = st.CaseRun(single_rank_case, sr_res, config=onboard_cfg)
        sr_view.assert_passed()
        assert dispatched[-1][0] == [0]
        assert sr_view.work_dir == sr_art.work_dir

        # 2) Stage 2 onboard with 2 allocated devices [2, 3]: multi_card(2) executes, validates, isolates DFX.
        tr.configure_prepared_cases(prep_dir, None, session_id="l3_s2", device_ids=[2, 3])
        dep_dfx = DfxOptions(enable_dep_gen=True)
        monkeypatch.setitem(tr._current_item_dfx, "value", dep_dfx)
        mc_res = tr.TestRunner(onboard_cfg).run(mc_case)
        mc_view = st.CaseRun(mc_case, mc_res, config=onboard_cfg)
        mc_view.assert_passed()
        assert dispatched[-1][:4] == ([2, 3], "host_build_graph", 1, 4)
        assert mc_view.work_dir == mc_art.work_dir / "runs" / tr._dfx_run_tag(dep_dfx)
        assert mc_view.dfx("rank0/d0/deps.json").is_file()
        assert mc_view.dfx("rank1/d0/deps.json").is_file()
        monkeypatch.setitem(tr._current_item_dfx, "value", None)

        # 3) Wrong device output fails Stage 3 golden validation cleanly.
        monkeypatch.setattr(
            dist_runner_mod,
            "_execute_distributed",
            lambda _c, coerced, _cfg=None: coerced[1].fill_(-999.0),
        )
        tr.configure_prepared_cases(prep_dir, None, session_id="l3_s3", device_ids=[2, 3])
        bad_res = tr.TestRunner(onboard_cfg).run(mc_case)
        assert not bad_res.passed
        assert bad_res.error is not None and "golden validation failed" in bad_res.error

    def test_real_two_rank_l3_simulator_roundtrip(self, tmp_path, monkeypatch, request):
        """End-to-end 2-rank L3 Stage 1 compile + Stage 2 a2a3sim execution + Stage 3 validation."""
        if request.config.getoption("--codegen-only"):
            pytest.skip("runtime execution test skipped under --codegen-only")
        monkeypatch.setattr(tr, "_pipeline_ctx", {})
        monkeypatch.setattr(tr, "_compile_futures", {})
        monkeypatch.setattr(tr, "_prepared_executed", set())
        monkeypatch.setattr(tr, "_inline_exec_dirs", {})
        monkeypatch.setattr(tr, "_temp_inline_dirs", [])

        sim_case = st.case(
            _build_l3_per_rank_jit_host,
            inputs={
                "x": st.arange(0, 2 * N, dtype=torch.float32, shape=(2, 1, N)),
                "y": st.zeros((2, 1, N), pl.FP32),
            },
            name="l3_real_sim_2rank",
            golden=lambda t: t["x"] * 2.0,
        ).bind_item("a2a3sim", multi_card=2)

        prep_dir = tmp_path / "prepared_sim_l3"
        prep_dir.mkdir()
        tr._install_backend(BackendType.Ascend910)
        sim_art = tr._fused_compile_task(sim_case, prep_dir, "a2a3sim", False, False, None)
        assert sim_art.error is None, sim_art.error
        assert (sim_art.work_dir / "distributed_meta.json").is_file()
        assert tr._discover_leaf_chip_dirs(sim_art.work_dir)

        sim_key = tr._cache_key(sim_case)
        (prep_dir / "prepared.json").write_text(json.dumps([sim_key]), encoding="utf-8")
        tr.configure_prepared_cases(prep_dir, None, session_id="sim_s1", device_ids=[0])

        sim_cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.SIM)
        sim_res = tr.TestRunner(sim_cfg).run(sim_case)
        sim_view = st.CaseRun(sim_case, sim_res, config=sim_cfg)
        sim_view.assert_passed()
        assert sim_view.work_dir == sim_art.work_dir

    def test_stage1_compile_api_across_modes_l2_l3_errors_and_skips(  # noqa: PLR0915
        self, tmp_path, monkeypatch, request
    ):
        if request.config.getoption("--codegen-only"):
            pytest.skip("runtime execution test skipped under --codegen-only")
        from pypto import passes as _passes  # noqa: PLC0415
        from pypto.ir.compiled_program import CompiledProgram  # noqa: PLC0415
        from pypto.ir.distributed_compiled_program import DistributedCompiledProgram  # noqa: PLC0415
        from pypto.runtime import device_runner as dev_runner_mod  # noqa: PLC0415

        monkeypatch.setattr(tr, "_pipeline_ctx", {})
        monkeypatch.setattr(tr, "_compile_futures", {})
        monkeypatch.setattr(tr, "_prepared_executed", set())
        monkeypatch.setattr(tr, "_inline_exec_dirs", {})
        monkeypatch.setattr(tr, "_temp_inline_dirs", [])
        monkeypatch.setattr(tr, "_current_item_platform", {"value": None})
        monkeypatch.setattr(tr, "_current_item_compile", {"value": None})
        monkeypatch.setattr(tr, "_current_item_multi_card", {"value": None})
        monkeypatch.setattr(tr, "_current_item_precompile_cases", {"value": ()})
        monkeypatch.setattr(dev_runner_mod, "_compile_and_assemble", lambda *_a: (Mock(), "tmr", {}))

        raw_l2 = st.case(_abs_entry, inputs=_ABS_INPUTS, name="stage1_api_l2")
        raw_l3 = st.case(
            _build_l3_per_rank_jit_host,
            inputs={"x": st.ones((2, 1, N), pl.FP32), "y": st.zeros((2, 1, N), pl.FP32)},
            name="stage1_api_l3",
        )

        # 1) Inline fallback: compiles into temp dir without golden.py, resolves artifact_work_dir, cleans up.
        sim_cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.SIM)
        monkeypatch.setitem(tr._current_item_platform, "value", "a2a3sim")
        prog_inline = tr.TestRunner(sim_cfg).compile(raw_l2)
        assert isinstance(prog_inline, CompiledProgram)
        assert raw_l2.get_platform() is None
        inline_wd = tr.artifact_work_dir(raw_l2)
        assert inline_wd is not None and inline_wd.is_dir()
        assert not (inline_wd / "golden.py").exists()
        tr.cleanup_inline_exec_dirs()
        assert not inline_wd.exists()

        # 2) Precompile pool: stage1_only skips golden.py & batch submitter, surfaces error.
        bound_l2 = raw_l2.bind_item("a2a3")
        bound_l2._stage1_only = True
        pool_dir = tmp_path / "pool_stage1"
        pool_dir.mkdir()
        tr._install_backend(BackendType.Ascend910)
        art_l2 = tr._fused_compile_task(bound_l2, pool_dir, "a2a3", False, False, None)
        assert art_l2.error is None and art_l2.stage1_only is True
        assert not (art_l2.work_dir / "golden.py").exists()

        fut_ok: Future = Future()
        fut_ok.set_result(art_l2)
        key_l2 = tr._cache_key(bound_l2)

        bad_case = st.case(_abs_entry, inputs=_ABS_INPUTS, name="stage1_api_bad").bind_item("a2a3")
        key_bad = tr._cache_key(bad_case)
        fut_bad: Future = Future()
        fut_bad.set_result(
            tr.CompileArtifact(work_dir=pool_dir / key_bad, resolved_platform="a2a3", error="boom")
        )

        monkeypatch.setattr(tr, "_compile_futures", {key_l2: fut_ok, key_bad: fut_bad})
        monkeypatch.setattr(tr, "_case_to_batch", {})
        monkeypatch.setattr(tr, "_execute_pool", Mock())
        monkeypatch.setitem(tr._current_item_platform, "value", "a2a3")
        tr._batch_submitter(64, pool_dir)
        assert tr._case_to_batch == {}

        onboard_cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD)
        prog_pool = tr.TestRunner(onboard_cfg).compile(raw_l2)
        assert isinstance(prog_pool, CompiledProgram)
        with pytest.raises(AssertionError, match="Pre-compilation of .* failed:\nboom"):
            tr.TestRunner(onboard_cfg).compile(bad_case)

        # Under codegen_only, @st.precompile(GOOD, BAD) checks all sibling Stage 1 compiles before skipping.
        cg_cfg = RunConfig(
            backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD, codegen_only=True
        )
        monkeypatch.setitem(tr._current_item_precompile_cases, "value", (raw_l2, bad_case))
        with pytest.raises(AssertionError, match="boom"):
            tr.TestRunner(cg_cfg).compile(raw_l2)

        monkeypatch.setitem(tr._current_item_precompile_cases, "value", (raw_l2,))
        with pytest.raises(
            pytest.skip.Exception, match="Stage 1 codegen succeeded; skipping runtime execution"
        ):
            tr.TestRunner(cg_cfg).compile(raw_l2)
        monkeypatch.setitem(tr._current_item_precompile_cases, "value", ())

        # 3) --prepared-cases: checks .compile_error, skips onboard L3 if cards < n_ranks, returns DCP if >=.
        monkeypatch.setattr(tr, "_compile_futures", {})
        ovr_l3 = tr.CompileOverrides(
            runtime=_passes.RuntimeKind.HOST_BUILD_GRAPH,
            num_sub_workers=1,
            aicpu_thread_num=2,
            explicit_keys=frozenset({"runtime", "num_sub_workers", "aicpu_thread_num"}),
        )
        bound_l3 = raw_l3.bind_item(
            "a2a3",
            runtime=_passes.RuntimeKind.HOST_BUILD_GRAPH,
            num_sub_workers=1,
            aicpu_thread_num=2,
            multi_card=2,
        )
        bound_l3._stage1_only = True
        prep_dir = tmp_path / "prepared_stage1"
        prep_dir.mkdir()
        art_l3 = tr._fused_compile_task(bound_l3, prep_dir, "a2a3", False, False, None)
        assert art_l3.error is None and art_l3.is_distributed is True
        key_l3 = tr._cache_key(bound_l3)

        err_dir = prep_dir / key_bad
        err_dir.mkdir(parents=True)
        (err_dir / ".compile_error").write_text("syntax error in pto", encoding="utf-8")
        (prep_dir / "prepared.json").write_text(json.dumps([key_l3, key_bad]), encoding="utf-8")

        tr.configure_prepared_cases(prep_dir, None, session_id="s1_err", device_ids=[0])
        runner_onboard = tr.TestRunner(onboard_cfg)
        with pytest.raises(AssertionError, match="syntax error in pto"):
            runner_onboard.compile(bad_case)
        failed_view = st.CaseRun(
            bad_case,
            runner_onboard.compile_stage1(bad_case),
            config=onboard_cfg,
            stages=("compile",),
            runner=runner_onboard,
        )
        assert not failed_view.passed
        with pytest.raises(AssertionError, match=r"(?s)stage1_api_bad failed:.*syntax error in pto"):
            _ = failed_view.compiled

        monkeypatch.setitem(tr._current_item_compile, "value", ovr_l3)
        monkeypatch.setitem(tr._current_item_multi_card, "value", 2)
        s1_cardless_view = st.CaseRun(
            raw_l3,
            runner_onboard.compile_stage1(raw_l3),
            config=onboard_cfg,
            stages=("compile",),
            runner=runner_onboard,
        )
        s1_cardless_view.assert_passed()
        assert s1_cardless_view.work_dir == art_l3.work_dir
        with pytest.raises(pytest.skip.Exception, match=r"requires 2 devices, got \[0\]"):
            _ = s1_cardless_view.compiled

        tr.configure_prepared_cases(prep_dir, None, session_id="s1_ok", device_ids=[4, 5])
        s1_ok_view = st.CaseRun(
            raw_l3,
            runner_onboard.compile_stage1(raw_l3),
            config=onboard_cfg,
            stages=("compile",),
            runner=runner_onboard,
        )
        dcp = s1_ok_view.compiled
        assert s1_ok_view.compiled is dcp
        assert isinstance(dcp, DistributedCompiledProgram)
        assert dcp._distributed_config.device_ids == [4, 5]
        assert dcp._distributed_config.runtime == "host_build_graph"
        assert dcp._distributed_config.num_sub_workers == 1
        assert dcp._distributed_config.aicpu_thread_num == 2
        assert tr._last_device["value"] == 4

        exec_view = st.CaseRun(
            raw_l3,
            tr.RunResult(passed=True, test_name="stage1_api_l3", execution_time=0.0),
            config=onboard_cfg,
            stages=("compile", "execute"),
            runner=runner_onboard,
        )
        with pytest.raises(AssertionError, match="Stage 2 already executed automatically"):
            _ = exec_view.compiled

    def test_stage2_validate_false_and_compare_without_golden_l2_and_l3(self, tmp_path, monkeypatch, request):
        if request.config.getoption("--codegen-only"):
            pytest.skip("runtime execution test skipped under --codegen-only")
        from pypto.runtime import device_runner as dev_runner_mod  # noqa: PLC0415
        from pypto.runtime import distributed_runner as dist_runner_mod  # noqa: PLC0415

        monkeypatch.setattr(tr, "_pipeline_ctx", {})
        monkeypatch.setattr(tr, "_compile_futures", {})
        monkeypatch.setattr(tr, "_prepared_executed", set())
        monkeypatch.setattr(tr, "_inline_exec_dirs", {})
        monkeypatch.setattr(tr, "_temp_inline_dirs", [])

        # Missing golden contract on Case.compute_expected remains intact.
        l2_no_golden = st.case(
            _abs_entry, inputs=_ABS_INPUTS, name="l2_no_golden_check", golden=None
        ).bind_item("a2a3sim")
        with pytest.raises(ValueError, match="has no golden"):
            l2_no_golden.compute_expected({})

        sim_cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.SIM)
        res_l2_exec = tr.TestRunner(sim_cfg).run(l2_no_golden, validate=False)
        assert res_l2_exec.passed
        res_l2_val = tr.TestRunner(sim_cfg).run(l2_no_golden, validate=True)
        assert not res_l2_val.passed
        assert res_l2_val.error is not None and "has no golden" in res_l2_val.error
        tr.cleanup_inline_exec_dirs()

        # L3 prepared: validate=False passes; validate=True without golden/compare fails; custom compare runs.
        monkeypatch.setattr(dev_runner_mod, "_compile_and_assemble", lambda *_a: (Mock(), "tmr", {}))
        monkeypatch.setattr(
            dist_runner_mod,
            "_execute_distributed",
            lambda _c, coerced, _cfg=None: coerced[1].copy_(coerced[0] * 2.0),
        )
        l3_no_golden = st.case(
            _build_l3_per_rank_jit_host,
            inputs={"x": st.full((2, 1, N), 3.0, pl.FP32), "y": st.zeros((2, 1, N), pl.FP32)},
            name="l3_no_golden_shared",
            golden=None,
        ).bind_item("a2a3", multi_card=2)
        l3_cmp_ok = st.case(
            _build_l3_per_rank_jit_host,
            inputs={"x": st.full((2, 1, N), 3.0, pl.FP32), "y": st.zeros((2, 1, N), pl.FP32)},
            name="l3_compare_only",
            golden=None,
            compare=lambda actual, expected: (
                None
                if (
                    torch.equal(actual["y"], torch.full((2, 1, N), 6.0))
                    and torch.equal(expected["y"], torch.zeros((2, 1, N)))
                )
                else (_ for _ in ()).throw(AssertionError("mismatch"))
            ),
        ).bind_item("a2a3", multi_card=2)
        l3_cmp_fail = st.case(
            _build_l3_per_rank_jit_host,
            inputs={"x": st.full((2, 1, N), 3.0, pl.FP32), "y": st.zeros((2, 1, N), pl.FP32)},
            name="l3_compare_only",
            golden=None,
            compare=lambda _a, _e: (_ for _ in ()).throw(AssertionError("custom l3 reject")),
        ).bind_item("a2a3", multi_card=2)

        prep_dir = tmp_path / "prepared_l3_stages"
        prep_dir.mkdir()
        tr._install_backend(BackendType.Ascend910)
        art_ng = tr._fused_compile_task(l3_no_golden, prep_dir, "a2a3", False, False, None)
        art_cmp = tr._fused_compile_task(l3_cmp_ok, prep_dir, "a2a3", False, False, None)
        assert art_ng.error is None and art_cmp.error is None

        keys = [tr._cache_key(l3_no_golden), tr._cache_key(l3_cmp_ok)]
        (prep_dir / "prepared.json").write_text(json.dumps(keys), encoding="utf-8")
        tr.configure_prepared_cases(prep_dir, None, session_id="l3_stage_comp", device_ids=[0, 1])
        onboard_cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD)

        # Stage 1+2 (validate=False) passes; Stage 1+2+3 (validate=True) on same artifact catches no golden.
        assert tr.TestRunner(onboard_cfg).run(l3_no_golden, validate=False).passed
        bad_ng = tr.TestRunner(onboard_cfg).run(l3_no_golden, validate=True)
        assert not bad_ng.passed
        assert bad_ng.error is not None and "has no golden" in bad_ng.error

        # Stage 1+2+3 with golden=None and compare=... succeeds or reports custom comparator failure.
        assert tr.TestRunner(onboard_cfg).run(l3_cmp_ok, validate=True).passed
        bad_cmp = tr.TestRunner(onboard_cfg).run(l3_cmp_fail, validate=True)
        assert not bad_cmp.passed
        assert bad_cmp.error is not None and "custom l3 reject" in bad_cmp.error

    def test_no_golden_upgrade_and_single_rank_l3_lease_eviction(self, monkeypatch, tmp_path, request):
        """Cover .no_golden upgrade, persisted input snapshots, L3 lease eviction, and stage1 retry."""
        if request.config.getoption("--codegen-only"):
            pytest.skip("runtime execution test skipped under --codegen-only")
        import pypto.runtime.device_runner as dev_runner_mod  # noqa: PLC0415
        import pypto.runtime.distributed_runner as dist_runner_mod  # noqa: PLC0415

        import harness.core.test_runner as tr  # noqa: PLC0415
        import harness.worker_lease as wl  # noqa: PLC0415

        monkeypatch.setattr(tr, "_pipeline_ctx", {})
        monkeypatch.setattr(tr, "_compile_futures", {})
        monkeypatch.setattr(tr, "_prepared_executed", set())
        monkeypatch.setattr(tr, "_inline_exec_dirs", {})
        monkeypatch.setattr(tr, "_temp_inline_dirs", [])

        # 1) Shared cache key: golden=None first writes golden.py + data/.no_golden + zero data/out;
        # a subsequent golden-bearing Case upgrades data/out both on compiled_dir and DFX runs/<tag>/.
        shared_no_golden = st.case(
            _abs_kernel,
            inputs={"a": st.full((M, N), -4.0, pl.FP32), "out": st.zeros((M, N), pl.FP32)},
            name="shared_upgrade_case",
            golden=None,
        )
        shared_with_golden = st.case(
            _abs_kernel,
            inputs={"a": st.full((M, N), -4.0, pl.FP32), "out": st.zeros((M, N), pl.FP32)},
            name="shared_upgrade_case",
            golden=lambda t: torch.abs(t["a"]),
        )
        base_a = tmp_path / "shared_base_a"
        tr._write_golden_for_test_case(shared_no_golden, base_a / "golden.py")
        assert (base_a / "golden.py").is_file()
        assert (base_a / "data" / ".no_golden").is_file()
        dfx_exec_a = tr._execution_work_dir(base_a, DfxOptions(enable_dump_args=1))
        assert (dfx_exec_a / "golden.py").is_file()
        tr._atomic_save_data_files({"out": torch.full((M, N), 4.0)}, dfx_exec_a / "data" / "actual")
        res_dfx = tr._validate_after_device_run(shared_with_golden, dfx_exec_a, 0.0)
        assert res_dfx.passed, res_dfx.error
        assert not (base_a / "data" / ".no_golden").is_file()

        base_b = tmp_path / "shared_base_b"
        tr._write_golden_for_test_case(shared_no_golden, base_b / "golden.py")
        assert (base_b / "data" / ".no_golden").is_file()
        tr._ensure_base_golden(shared_with_golden, base_b)
        assert not (base_b / "data" / ".no_golden").is_file()
        assert torch.equal(
            torch.load(base_b / "data" / "out" / "out.pt", weights_only=True), torch.full((M, N), 4.0)
        )

        # 2) Single-rank L3 (n_ranks == 1, no @pytest.mark.multi_card) evicts any leased L2 ChipWorker
        # before returning from TestRunner.compile() or dispatching inside TestRunner.run().
        evictions: list[str] = []
        monkeypatch.setattr(wl, "evict_worker_lease", lambda: evictions.append("evicted"))
        monkeypatch.setattr(dev_runner_mod, "_compile_and_assemble", lambda *_a: (Mock(), "tmr", {}))
        monkeypatch.setattr(
            dist_runner_mod,
            "_execute_distributed",
            lambda _c, coerced, _cfg=None: coerced[1].copy_(coerced[0] * 2.0),
        )
        l3_one_rank = st.case(
            _build_l3_per_rank_jit_host,
            inputs={"x": st.full((1, 1, N), 5.0, pl.FP32), "y": st.zeros((1, 1, N), pl.FP32)},
            name="l3_single_rank_evict",
            golden=lambda t: t["x"] * 2.0,
        ).bind_item("a2a3")

        prep_dir = tmp_path / "prepared_l3_one_rank"
        prep_dir.mkdir()
        tr._install_backend(BackendType.Ascend910)
        art_1r = tr._fused_compile_task(l3_one_rank, prep_dir, "a2a3", False, False, None)
        assert art_1r.error is None
        (prep_dir / "prepared.json").write_text(json.dumps([tr._cache_key(l3_one_rank)]), encoding="utf-8")
        tr.configure_prepared_cases(prep_dir, None, session_id="l3_1r_evict", device_ids=[0])

        onboard_cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD)
        compiled_1r = tr.TestRunner(onboard_cfg).compile(l3_one_rank)
        assert compiled_1r is not None
        assert len(evictions) == 1

        res_1r = tr.TestRunner(onboard_cfg).run(l3_one_rank)
        assert res_1r.passed, res_1r.error
        assert len(evictions) == 2

        # 3) validate=False does not invoke golden; subsequent validate=True upgrades from persisted inputs.
        calls = {"init": 0, "golden": 0}

        def _non_idempotent_init():
            calls["init"] += 1
            return torch.full((1, 1, N), float(calls["init"]))

        def _raising_or_doubling_golden(t):
            calls["golden"] += 1
            if calls["golden"] == 1 and fail_golden["active"]:
                raise RuntimeError("golden must not be called when validate=False")
            return t["x"] * 2.0

        fail_golden = {"active": True}
        l3_stateful_init = st.case(
            _build_l3_per_rank_jit_host,
            inputs={
                "x": st.tensor((1, 1, N), pl.FP32, init=_non_idempotent_init),
                "y": st.zeros((1, 1, N), pl.FP32),
            },
            name="l3_persisted_input_snapshot",
            golden=_raising_or_doubling_golden,
        ).bind_item("a2a3")
        art_snap = tr._fused_compile_task(l3_stateful_init, prep_dir, "a2a3", False, False, None)
        assert art_snap.error is None
        (prep_dir / "prepared.json").write_text(
            json.dumps([tr._cache_key(l3_stateful_init)]), encoding="utf-8"
        )
        tr.configure_prepared_cases(prep_dir, None, session_id="l3_snap", device_ids=[0])
        assert tr.TestRunner(onboard_cfg).run(l3_stateful_init, validate=False).passed
        assert calls == {"init": 1, "golden": 0}
        fail_golden["active"] = False
        res_snap_val = tr.TestRunner(onboard_cfg).run(l3_stateful_init, validate=True)
        assert res_snap_val.passed, res_snap_val.error
        assert calls["init"] == 1  # reloaded from persisted data/in, not re-initialized!

        # 4) Failed _compile_inline_stage1 does not publish _inline_exec_dirs, allowing clean retry.
        tr._pipeline_ctx.clear()
        tr._inline_exec_dirs.clear()
        flaky_case = st.case(_abs_entry, inputs=_ABS_INPUTS, name="flaky_inline_stage1").for_platform(
            "a2a3sim"
        )
        orig_get_prog = flaky_case.get_program
        attempt = {"n": 0}

        def _flaky_prog():
            attempt["n"] += 1
            if attempt["n"] == 1:
                raise RuntimeError("transient build failure")
            return orig_get_prog()

        monkeypatch.setattr(flaky_case, "get_program", _flaky_prog)
        sim_runner = tr.TestRunner(
            RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.SIM)
        )
        assert not sim_runner.compile_stage1(flaky_case).passed
        assert tr._inline_exec_dirs == {}
        assert sim_runner.compile_stage1(flaky_case).passed
        tr.cleanup_inline_exec_dirs()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
