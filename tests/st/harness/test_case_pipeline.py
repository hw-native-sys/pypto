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
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pypto.language as pl
import pytest
import torch
from pypto._cache_config import CacheConfig
from pypto._target import ExecutionMode
from pypto.backend import (
    BackendType,
    get_backend_type,
    is_backend_configured,
    reset_for_testing,
)
from pypto.ir.pass_manager import OptimizationStrategy
from pypto.pypto_core import ir, passes
from pypto.pypto_core.passes import MemoryPlanner
from pypto.runtime import execute_artifact as exec_art_mod
from pypto.runtime.jit_cache import run_config_compile_identity
from pypto.runtime.runner import DfxOptions, RunConfig

from harness import st
from harness.core import test_runner as tr
from harness.core.harness import DataType, PTOTestCase, TensorSpec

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


torch.manual_seed(0)
_A = torch.randn(M, N, dtype=torch.float32)


@st.cases(
    st.case(
        _abs_entry,
        _A,
        torch.zeros(M, N, dtype=torch.float32),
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
    if request.config.getoption("--precompile-workers") is not None:
        assert case_run.work_dir is not None, (
            "case was not picked up by the pre-compile pipeline — "
            "pytest_collection_finish did not read it from callspec.params"
        )
        assert (case_run.work_dir / "golden.py").exists()


@st.cases(
    pytest.param(
        st.case(
            _abs_entry,
            _A,
            torch.zeros(M, N, dtype=torch.float32),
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
            _A,
            torch.zeros(M, N, dtype=torch.float32),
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
    _A,
    torch.zeros(M, N, dtype=torch.float32),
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
    if request.config.getoption("--precompile-workers") is not None:
        assert case_run.work_dir is not None
        assert case_run.work_dir.name.endswith("@buffer_ir")
        assert (case_run.work_dir / "buffer_ir.msgpack").exists()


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
    if request.config.getoption("--precompile-workers") is not None:
        assert case_run.work_dir is not None
        assert case_run.work_dir.name.endswith("@ptoas")
        assert not (case_run.work_dir / "buffer_ir.msgpack").exists()


@pl.jit
def _direct_jit_probe(a: pl.Tensor, out: pl.Out[pl.Tensor]):
    out = _abs_kernel(a, out)
    return out


def _direct_jit_compile_config(test_config: RunConfig) -> RunConfig:
    """Align backend_type with an active precompile pool when running multi-platform single-process."""
    backend = test_config.backend_type
    if tr._compile_pools and is_backend_configured():
        backend = get_backend_type()
    elif is_backend_configured() and get_backend_type() != backend:
        reset_for_testing()
    return replace(test_config, backend_type=backend, cache_config=CacheConfig(enabled=False))


@pytest.fixture
def _ambient_hbg_pass_context():
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        yield


class _LegacyDsaRpCase(PTOTestCase):
    """Legacy PTOTestCase whose subclass getter pins MemoryPlanner.DSA_RP."""

    __test__ = False

    def get_name(self) -> str:
        return "harness_pipeline_legacy_dsarp"

    def get_memory_planner(self) -> MemoryPlanner | None:
        return MemoryPlanner.DSA_RP

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [M, N], DataType.FP32, init_value=-2.0),
            TensorSpec("out", [M, N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        @pl.program
        class _LegacyAbsProgram:
            @pl.function(type=pl.FunctionType.InCore)
            def abs_incore(
                self,
                a: pl.Tensor[[M, N], pl.FP32],
                out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                tile_a = pl.load(a, [0, 0], [M, N])
                return pl.store(pl.tile.abs(tile_a), [0, 0], out)

            @pl.function(type=pl.FunctionType.Orchestration)
            def orchestrator(
                self,
                a: pl.Tensor[[M, N], pl.FP32],
                out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                return self.abs_incore(a, out)

        return _LegacyAbsProgram

    def compute_expected(self, tensors: dict[str, torch.Tensor], params: Any = None) -> None:
        del params
        tensors["out"][:] = torch.abs(tensors["a"])


@pytest.mark.compile(memory_planner="dsa-rp")
def test_direct_jit_test_config_receives_compile_mark(test_config):
    """Direct @pl.jit(..., config=test_config) tests receive @pytest.mark.compile overrides."""
    assert test_config.memory_planner == MemoryPlanner.DSA_RP
    assert passes.PassContext.current() is None


def test_direct_jit_unmarked_preserves_ambient_defaults(test_config):
    """Unmarked direct-JIT tests do not enter a PassContext and keep Buffer IR on."""
    assert passes.PassContext.current() is None
    identity = dict(pair for pair in run_config_compile_identity(test_config) if isinstance(pair, tuple))
    assert identity["enable_buffer_ir"] is True
    assert identity["enable_pypto_l0c_double_buffer"] is False


@pytest.mark.compile(enable_buffer_ir=False)
def test_direct_jit_disable_buffer_ir_mark(test_config):
    """@pytest.mark.compile(enable_buffer_ir=False) configures direct @pl.jit lower/compile."""
    ctx = passes.PassContext.current()
    assert ctx is not None
    assert ctx.get_enable_buffer_ir() is False

    cfg = _direct_jit_compile_config(test_config)
    out = torch.zeros(M, N, dtype=torch.float32)
    lowered = _direct_jit_probe.lower(_A, out, config=cfg)
    incore_fns = [fn for fn in lowered.functions.values() if ir.is_incore_type(fn.func_type)]
    assert incore_fns
    assert all(fn.ir_stage == ir.FunctionIRStage.Functional for fn in incore_fns)

    _direct_jit_probe._cache.clear()
    _direct_jit_probe.compile(_A, out, config=cfg)
    assert len(_direct_jit_probe._cache) == 1
    cache_key = next(iter(_direct_jit_probe._cache))
    opts = dict(cache_key.compile_opts or ())
    assert opts["enable_buffer_ir"] is False
    assert opts["buffer_ir_version"] == 0


@pytest.mark.compile(enable_pypto_l0c_double_buffer=True)
def test_direct_jit_enable_l0c_double_buffer_mark(test_config):
    """@pytest.mark.compile(enable_pypto_l0c_double_buffer=True) configures direct @pl.jit cache keys."""
    ctx = passes.PassContext.current()
    assert ctx is not None
    assert ctx.get_enable_pypto_l0c_double_buffer() is True

    cfg = _direct_jit_compile_config(test_config)
    out = torch.zeros(M, N, dtype=torch.float32)
    _direct_jit_probe._cache.clear()
    _direct_jit_probe.compile(_A, out, config=cfg)
    assert len(_direct_jit_probe._cache) == 1
    cache_key = next(iter(_direct_jit_probe._cache))
    opts = dict(cache_key.compile_opts or ())
    assert opts["enable_pypto_l0c_double_buffer"] is True


@pytest.mark.compile(memory_planner="pypto", enable_buffer_ir=False, enable_pypto_l0c_double_buffer=True)
def test_direct_jit_merges_onto_ambient_pass_context(_ambient_hbg_pass_context, test_config):
    """Explicit compile pass flags merge onto any outer ambient PassContext without conflict."""
    ctx = passes.PassContext.current()
    assert ctx is not None
    assert ctx.get_runtime() == passes.RuntimeKind.HOST_BUILD_GRAPH
    assert ctx.get_memory_planner() == MemoryPlanner.PYPTO
    assert ctx.get_enable_buffer_ir() is False
    assert ctx.get_enable_pypto_l0c_double_buffer() is True

    identity = dict(pair for pair in run_config_compile_identity(test_config) if isinstance(pair, tuple))
    assert identity["runtime"] == "host_build_graph"
    assert identity["enable_buffer_ir"] is False
    assert identity["enable_pypto_l0c_double_buffer"] is True


def test_legacy_pto_case_unmarked_honors_subclass_planner(test_runner, request):
    """Unmarked legacy PTOTestCase keeps its own get_memory_planner() override."""
    tc = _LegacyDsaRpCase()
    result = test_runner.run(tc)
    assert result.passed, result.error
    if request.config.getoption("--precompile-workers") is not None:
        wd = tr.artifact_work_dir(tc)
        assert wd is not None and wd.name.endswith("@dsa_rp@buffer_ir")


@pytest.mark.compile(memory_planner=MemoryPlanner.PTOAS)
def test_legacy_pto_case_compile_mark_overrides_subclass_planner(
    test_runner, test_config, request, tmp_path, monkeypatch
):
    """@pytest.mark.compile(memory_planner=PTOAS) beats LegacyCase.get_memory_planner() in pool and inline."""
    tc = _LegacyDsaRpCase()
    assert test_config.memory_planner == MemoryPlanner.PTOAS
    result = test_runner.run(tc)
    assert result.passed, result.error
    if request.config.getoption("--precompile-workers") is not None:
        wd = tr.artifact_work_dir(tc)
        assert wd is not None and wd.name.endswith("@ptoas@buffer_ir")

    # Verify inline TestRunner.run(tc) directly passes PTOAS rather than tc.get_memory_planner() (DSA_RP).
    seen_planners: list[MemoryPlanner | None] = []
    inline_dir = tmp_path / "legacy_inline_ptoas"
    (inline_dir / "kernels").mkdir(parents=True)
    (inline_dir / "kernels" / "k.cpp").write_text("// kernel")
    (inline_dir / "orchestration").mkdir()
    (inline_dir / "orchestration" / "o.cpp").write_text("// orch")
    monkeypatch.setattr(tr, "_compile_futures", {})
    monkeypatch.setattr(tr, "_inline_work_dir", lambda *_a: (inline_dir, False))
    monkeypatch.setattr(tr, "_install_backend", lambda *_a: None)
    monkeypatch.setattr(tr, "_write_golden_for_test_case", lambda *_a: None)
    monkeypatch.setattr(
        tr,
        "_compile_case_program",
        lambda _tc, _prog, **kw: seen_planners.append(kw.get("memory_planner")),
    )
    inline_cfg = replace(test_config, codegen_only=True)
    object.__setattr__(inline_cfg, "_compile_overrides", getattr(test_config, "_compile_overrides", None))
    inline_res = tr.TestRunner(inline_cfg).run(_LegacyDsaRpCase())
    assert inline_res.passed, inline_res.error
    assert seen_planners == [MemoryPlanner.PTOAS]


@pytest.mark.compile(memory_planner=None)
def test_legacy_pto_case_compile_mark_none_resets_subclass_and_session_planner(
    test_config, tmp_path, monkeypatch
):
    """@pytest.mark.compile(memory_planner=None) resets case and session planners."""
    assert test_config.memory_planner is None
    seen_planners: list[MemoryPlanner | None] = []
    inline_dir = tmp_path / "legacy_inline_reset"
    (inline_dir / "kernels").mkdir(parents=True)
    (inline_dir / "kernels" / "k.cpp").write_text("// kernel")
    (inline_dir / "orchestration").mkdir()
    (inline_dir / "orchestration" / "o.cpp").write_text("// orch")
    monkeypatch.setattr(tr, "_compile_futures", {})
    monkeypatch.setattr(tr, "_inline_work_dir", lambda *_a: (inline_dir, False))
    monkeypatch.setattr(tr, "_install_backend", lambda *_a: None)
    monkeypatch.setattr(tr, "_write_golden_for_test_case", lambda *_a: None)
    monkeypatch.setattr(
        tr,
        "_compile_case_program",
        lambda _tc, _prog, **kw: seen_planners.append(kw.get("memory_planner")),
    )
    # Even if a RunConfig carries a session planner, the active item's explicit memory_planner=None wins.
    inline_cfg = replace(test_config, memory_planner=MemoryPlanner.PYPTO, codegen_only=True)
    object.__setattr__(inline_cfg, "_compile_overrides", getattr(test_config, "_compile_overrides", None))
    runner = tr.TestRunner(inline_cfg)
    tc = _LegacyDsaRpCase()
    assert tr._cache_key(tc, "a2a3", MemoryPlanner.PYPTO, runner._item_compile_overrides()).endswith(
        "@default@buffer_ir"
    )
    inline_res = runner.run(tc)
    assert inline_res.passed, inline_res.error
    assert seen_planners == [None]


@st.cases(
    pytest.param(
        st.case(
            _abs_entry,
            _A,
            torch.zeros(M, N, dtype=torch.float32),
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
            _A,
            torch.zeros(M, N, dtype=torch.float32),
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
            _A,
            torch.zeros(M, N, dtype=torch.float32),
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
            _A,
            torch.zeros(M, N, dtype=torch.float32),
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
            _A,
            torch.zeros(M, N, dtype=torch.float32),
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
            _A,
            torch.zeros(M, N, dtype=torch.float32),
            name="prepared_session_scope",
            golden=lambda t: torch.abs(t["a"]),
        ).for_platform("a2a3")
        key = tr._cache_key(case)
        compiled = tmp_path / key
        compiled.mkdir(parents=True)
        (compiled / "golden.py").write_text("RTOL = 1e-5\nATOL = 1e-5\n")
        (tmp_path / "prepared.json").write_text(json.dumps([key]), encoding="utf-8")

        exec_calls: list[tuple[Path, str, DfxOptions]] = []
        monkeypatch.setattr(
            exec_art_mod,
            "execute_artifact_dir",
            lambda wd, plat, _dev, dfx=None, validate=False: exec_calls.append((wd, plat, dfx)),
        )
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
        assert runner._run_prepared(case, key, "a2a3", sw_dfx).passed
        assert len(exec_calls) == 2

    def test_inline_dfx_artifact_work_dir_with_non_default_memory_planner(self, tmp_path, monkeypatch):
        from pypto.runtime import device_runner as dev_runner_mod  # noqa: PLC0415

        case = st.case(
            _abs_entry,
            _A,
            torch.zeros(M, N, dtype=torch.float32),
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
            _A,
            torch.zeros(M, N, dtype=torch.float32),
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
