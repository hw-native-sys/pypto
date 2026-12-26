# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for the harness task-submit execute path.

``subprocess.run`` is mocked so these run without a device, without
``task-submit``, and without compiling anything. They pin the argv the harness
hands to ``task-submit``, the pass/fail classification, and the sim guard that
keeps simulator platforms off the borrow-a-card path.

The harness package (``harness.core.test_runner``) lives under ``tests/st``; add
that dir to ``sys.path`` so this device-free unit test can import it directly.
"""

import dataclasses
import gc
import importlib
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
import weakref
import xml.etree.ElementTree as ET
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import yaml
from pypto.pypto_core.passes import MemoryPlanner
from pypto.runtime import execute_artifact
from pypto.runtime.runner import DfxOptions, RunConfig

from tests.ci import native_stream, progress, run_suite, streaming
from tests.ci.suites import SUITES
from tests.st import execute_ready

_ST_DIR = Path(__file__).resolve().parents[2] / "st"
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

test_runner = importlib.import_module("harness.core.test_runner")
# The lease module saves the original dispatch function at import time.
# Load it before prepared-case tests patch execute_artifact_dir.
worker_lease = importlib.import_module("harness.worker_lease")


@pytest.fixture(autouse=True)
def _reset_pipeline_ctx():
    """Isolate the module-global pipeline ctx / pools between tests."""
    saved_ctx = dict(test_runner._pipeline_ctx)
    saved_pool = test_runner._device_pool
    test_runner._pipeline_ctx.clear()
    test_runner._executed_device.clear()
    yield
    test_runner._pipeline_ctx.clear()
    test_runner._pipeline_ctx.update(saved_ctx)
    # Direct assignment (not setattr); pyright sees the importlib-loaded module as
    # bare ModuleType, so ignore its spurious unknown-attribute error.
    test_runner._device_pool = saved_pool  # pyright: ignore[reportAttributeAccessIssue]


def _proc(returncode, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def _planner_case():
    return SimpleNamespace(
        get_name=lambda: "planner_case",
        get_program=lambda: object(),
        get_strategy=lambda: None,
        get_backend_type=lambda: test_runner.BackendType.Ascend910,
        get_memory_planner=lambda: None,
        get_enable_pypto_l0c_double_buffer=lambda: None,
        config=RunConfig(memory_planner=None),
    )


def _write_minimal_compile_output(_program, *, output_dir, **_kwargs):
    assert test_runner.passes.PassContext.current().get_memory_planner() == MemoryPlanner.DSA_RP
    assert test_runner.passes.PassContext.current().get_enable_buffer_ir() is False
    work_dir = Path(output_dir)
    (work_dir / "kernels").mkdir(parents=True)
    (work_dir / "kernels" / "kernel.cpp").touch()
    (work_dir / "orchestration").mkdir()
    (work_dir / "orchestration" / "orch.cpp").touch()


# ---------------------------------------------------------------------------
# System-test memory-planner precedence
# ---------------------------------------------------------------------------


def test_case_memory_planner_is_authoritative():
    case = SimpleNamespace(
        get_memory_planner=lambda: MemoryPlanner.PTOAS,
        config=RunConfig(memory_planner=MemoryPlanner.PYPTO),
    )
    assert test_runner._resolve_case_memory_planner(case, MemoryPlanner.DSA_RP) == MemoryPlanner.PTOAS


def test_case_run_config_precedes_session_memory_planner():
    case = SimpleNamespace(
        get_memory_planner=lambda: None,
        config=RunConfig(memory_planner=MemoryPlanner.PYPTO),
    )
    assert test_runner._resolve_case_memory_planner(case, MemoryPlanner.DSA_RP) == MemoryPlanner.PYPTO


def test_session_memory_planner_is_fallback():
    case = SimpleNamespace(
        get_memory_planner=lambda: None,
        config=RunConfig(memory_planner=None),
    )
    assert test_runner._resolve_case_memory_planner(case, MemoryPlanner.DSA_RP) == MemoryPlanner.DSA_RP


def test_system_test_cache_key_separates_memory_planners():
    case = SimpleNamespace(
        get_name=lambda: "case",
        get_platform=lambda: "a2a3",
        get_backend_type=lambda: None,
        get_memory_planner=lambda: None,
        config=RunConfig(memory_planner=None),
    )
    assert test_runner._cache_key(case, "a2a3", MemoryPlanner.PYPTO).endswith("@pypto")
    assert test_runner._cache_key(case, "a2a3", MemoryPlanner.DSA_RP).endswith("@dsa_rp")


def test_precompile_forwards_session_memory_planner(tmp_path):
    case = _planner_case()
    with (
        patch.object(
            test_runner.ir,
            "compile",
            side_effect=_write_minimal_compile_output,
        ) as ir_compile,
        patch.object(test_runner, "_write_golden_for_test_case"),
    ):
        test_runner._compile_for_cache(
            case,
            tmp_path,
            "a2a3",
            dump_passes=False,
            analyze_auto_scopes_for_deps=False,
            session_memory_planner=MemoryPlanner.DSA_RP,
        )
    assert "memory_planner" not in ir_compile.call_args.kwargs


def test_inline_compile_forwards_session_memory_planner():
    case = _planner_case()
    config = RunConfig(
        platform="a2a3sim",
        memory_planner=MemoryPlanner.DSA_RP,
        codegen_only=True,
    )
    with (
        patch.object(
            test_runner.ir,
            "compile",
            side_effect=_write_minimal_compile_output,
        ) as ir_compile,
        patch.object(test_runner, "_write_golden_for_test_case"),
    ):
        result = test_runner.TestRunner(config)._run_inline(case, "a2a3sim")
    assert result.passed, result.error
    assert "memory_planner" not in ir_compile.call_args.kwargs


# ---------------------------------------------------------------------------
# _dfx_to_cli
# ---------------------------------------------------------------------------


def test_dfx_to_cli_empty_for_default():
    assert test_runner._dfx_to_cli(DfxOptions()) == []


@pytest.mark.parametrize("mode,level", [("partial", 1), ("hybrid", 2), ("full", 3)])
def test_dfx_to_cli_emits_only_enabled_flags(mode, level):
    dfx = DfxOptions(enable_chip_swimlane=True, enable_dump_args=mode, enable_pmu=5, enable_dep_gen=True)
    argv = test_runner._dfx_to_cli(dfx)
    assert argv == [
        "--enable-chip-swimlane",
        "4",
        "--dump-args",
        str(level),
        "--enable-pmu",
        "5",
        "--enable-dep-gen",
    ]


def _load_st_conftest():
    """Import tests/st/conftest.py under a private name.

    Loaded by path rather than ``import conftest`` so pytest's own conftest
    collection is not disturbed.
    """
    import importlib.util  # noqa: PLC0415

    path = _ST_DIR / "conftest.py"
    spec = importlib.util.spec_from_file_location("_st_conftest_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeConfig:
    """Minimal stand-in for ``pytest.Config.getoption``."""

    def __init__(self, bare=0, level=None, deprecated=False):
        self._values = {
            "--enable-chip-swimlane": bare,
            "--chip-swimlane-level": level,
            "enable_l2_swimlane_deprecated": deprecated,
        }

    def getoption(self, name):
        return self._values[name]


def test_st_conftest_resolves_the_swimlane_options():
    resolve = _load_st_conftest()._resolve_swimlane_option
    assert resolve(_FakeConfig()) == 0
    assert resolve(_FakeConfig(bare=4)) == 4
    assert resolve(_FakeConfig(level=2)) == 2
    assert resolve(_FakeConfig(level=0)) == 0  # explicit off
    # An explicit level wins over the bare enable flag.
    assert resolve(_FakeConfig(bare=4, level=1)) == 1


def test_st_conftest_still_accepts_the_deprecated_flag():
    # CI passes --enable-l2-swimlane, so it must keep resolving (with a warning).
    resolve = _load_st_conftest()._resolve_swimlane_option
    with pytest.warns(DeprecationWarning, match="--enable-l2-swimlane is deprecated"):
        assert resolve(_FakeConfig(deprecated=True)) == 4


def test_execute_artifact_accepts_the_deprecated_swimlane_flag():
    # CI and existing scripts still pass --enable-l2-swimlane; it must keep
    # working (with a DeprecationWarning) and land on the canonical level.
    parser = execute_artifact._build_parser()
    args = parser.parse_args(["--enable-l2-swimlane", "2", "--device-id", "0"])
    with pytest.warns(DeprecationWarning, match="--enable-l2-swimlane is deprecated"):
        assert execute_artifact._resolve_swimlane_args(parser, args) == 2

    bare = parser.parse_args(["--enable-l2-swimlane", "--device-id", "0"])
    with pytest.warns(DeprecationWarning):
        assert execute_artifact._resolve_swimlane_args(parser, bare) == 4

    absent = parser.parse_args(["--enable-chip-swimlane", "3", "--device-id", "0"])
    assert execute_artifact._resolve_swimlane_args(parser, absent) == 3


def test_execute_artifact_rejects_conflicting_swimlane_flags():
    parser = execute_artifact._build_parser()
    args = parser.parse_args(["--enable-chip-swimlane", "1", "--enable-l2-swimlane", "3", "--device-id", "0"])
    with pytest.raises(SystemExit), pytest.warns(DeprecationWarning):
        execute_artifact._resolve_swimlane_args(parser, args)


def test_dfx_to_cli_round_trips_the_swimlane_level():
    # Regression (issue #2385): a level 1-3 capture must survive the harness ->
    # execute_artifact CLI hop instead of being flattened to the bare flag.
    for level in (1, 2, 3, 4):
        argv = test_runner._dfx_to_cli(DfxOptions(enable_chip_swimlane=level))
        assert argv == ["--enable-chip-swimlane", str(level)]
        # ``--device-id`` is the parser's only required argument.
        parsed = execute_artifact._build_parser().parse_args([*argv, "--device-id", "0"])
        assert parsed.enable_chip_swimlane == level


# ---------------------------------------------------------------------------
# _parse_executed_device
# ---------------------------------------------------------------------------


def test_parse_executed_device():
    assert test_runner._parse_executed_device("noise\nPYPTO_EXEC_RESULT=PASS device=7\n") == 7
    assert test_runner._parse_executed_device("PYPTO_EXEC_RESULT=FAIL\n") is None


# ---------------------------------------------------------------------------
# _run_artifact_via_task_submit — argv + result handling
# ---------------------------------------------------------------------------


def test_task_submit_argv_and_pass(tmp_path):
    dfx = DfxOptions(enable_chip_swimlane=True)
    with patch.object(
        test_runner.subprocess,
        "run",
        return_value=_proc(0, "PYPTO_EXEC_RESULT=PASS device=4\n"),
    ) as run:
        passed, error, device = test_runner._run_artifact_via_task_submit(
            tmp_path, "a2a3", dfx, max_time=600, queue_timeout=1800
        )
    assert (passed, error, device) == (True, None, 4)
    argv = run.call_args.args[0]
    assert argv[0] == "task-submit"
    assert "--device" in argv and "auto" in argv
    assert "--timeout" in argv and "1800" in argv
    assert "--max-time" in argv and "600" in argv
    # No --env / --ptoas: rely on task-submit preserving the caller's env, so the
    # minimal CI task-submit (which lacks those options) works.
    assert "--env" not in argv
    assert "--ptoas" not in argv
    run_cmd = argv[-1]
    assert "pypto.runtime.execute_artifact" in run_cmd
    assert "--device-id $TASK_DEVICE" in run_cmd
    assert "--enable-chip-swimlane" in run_cmd
    # Device run only; the harness validates with the real tolerance afterwards.
    assert "--no-validate" in run_cmd
    # full child output persisted next to the artifact
    assert (tmp_path / "execute.log").exists()


def test_task_submit_pins_device_when_requested(tmp_path):
    """Test mode: a specific --device pins the card instead of borrowing auto."""
    with patch.object(
        test_runner.subprocess, "run", return_value=_proc(0, "PYPTO_EXEC_RESULT=PASS device=2\n")
    ) as run:
        passed, _, device = test_runner._run_artifact_via_task_submit(
            tmp_path, "a2a3", DfxOptions(), 600, 1800, device="2"
        )
    assert passed is True
    assert device == 2
    argv = run.call_args.args[0]
    assert argv[argv.index("--device") + 1] == "2"


def test_task_submit_real_failure(tmp_path):
    with patch.object(
        test_runner.subprocess, "run", return_value=_proc(1, "PYPTO_EXEC_RESULT=FAIL\n", "Traceback: boom")
    ):
        passed, error, device = test_runner._run_artifact_via_task_submit(
            tmp_path, "a2a3", DfxOptions(), 600, 1800
        )
    assert passed is False
    assert device is None
    assert "Test failed on device" in error
    assert "boom" in error


def test_task_submit_queue_timeout_is_distinguished(tmp_path):
    with patch.object(test_runner.subprocess, "run", return_value=_proc(1, "", "")):
        passed, error, _ = test_runner._run_artifact_via_task_submit(
            tmp_path, "a2a3", DfxOptions(), 600, 1800
        )
    assert passed is False
    assert "queue wait timed out" in error


def test_task_submit_watchdog_kill_is_distinguished(tmp_path):
    with patch.object(test_runner.subprocess, "run", return_value=_proc(137, "", "")):
        passed, error, _ = test_runner._run_artifact_via_task_submit(
            tmp_path, "a2a3", DfxOptions(), 600, 1800
        )
    assert passed is False
    assert "--max-time" in error


@pytest.mark.parametrize("exc", [FileNotFoundError(), PermissionError("not executable")])
def test_task_submit_exec_failure(tmp_path, exc):
    # OSError (missing binary *or* not-executable) is reported as an exec failure,
    # not a device test failure — with the "do not pass --execute-via-task-submit"
    # hint so the operator knows to drop the flag on this host.
    with patch.object(test_runner.subprocess, "run", side_effect=exc):
        passed, error, _ = test_runner._run_artifact_via_task_submit(
            tmp_path, "a2a3", DfxOptions(), 600, 1800
        )
    assert passed is False
    assert "do not pass --execute-via-task-submit" in error


# ---------------------------------------------------------------------------
# _fused_execute_task dispatch — sim guard
# ---------------------------------------------------------------------------


def _artifact(platform, *, enable_sdma=False):
    return test_runner.CompileArtifact(
        work_dir=Path("unused_work_dir"),
        resolved_platform=platform,
        error=None,
        runtime_name="rt",
        chip_callable=object(),
        enable_sdma=enable_sdma,
    )


def test_sim_platform_never_borrows_a_card():
    """task-submit mode + a *sim* platform must stay on the in-process pool."""
    test_runner._pipeline_ctx["execute_mode"] = "task-submit"
    pool: queue.Queue = queue.Queue()
    pool.put(0)
    test_runner._device_pool = pool  # pyright: ignore[reportAttributeAccessIssue]
    tc = Mock()
    tc.get_name.return_value = "case_sim"
    timing = SimpleNamespace(device_wall_us=1.0, host_wall_us=2.0)
    with (
        patch.object(test_runner, "_execute_golden_case", return_value=timing) as on_dev,
        patch.object(test_runner, "_run_artifact_via_task_submit") as via_ts,
    ):
        result = test_runner._fused_execute_task(
            tc,
            "case_sim@a2a3sim",
            _artifact("a2a3sim", enable_sdma=True),
        )
    assert result.passed is True
    on_dev.assert_called_once()
    assert on_dev.call_args.kwargs["enable_sdma"] is True
    via_ts.assert_not_called()


def test_fused_compile_records_sdma_capability(tmp_path, stub_device_runner):
    stub_device_runner._compile_and_assemble.return_value = (
        object(),
        "tensormap_and_ringbuffer",
        {"enable_sdma": True},
    )
    tc = Mock()

    with (
        patch.object(test_runner, "_resolve_platform", return_value="a2a3"),
        patch.object(test_runner, "_cache_key", return_value="prefetch@a2a3"),
        patch.object(test_runner, "_compile_for_cache"),
    ):
        artifact = test_runner._fused_compile_task(tc, tmp_path, "a2a3", False, False)

    assert artifact.enable_sdma is True


@pytest.mark.parametrize("raw", ["", "1", "1,01", "4,4", "0,2,7", "-1,2", "a,1", "1,", "0-1"])
def test_device_workers_reject_invalid_allocation(raw):
    workers = importlib.import_module("harness.device_workers")
    with pytest.raises(pytest.UsageError, match="2 distinct device IDs"):
        workers.allocated_devices(raw, 2)


@pytest.fixture
def fake_device_queue(tmp_path, monkeypatch):
    """Record allocation arguments and run the requested shell payload using synthetic IDs."""
    submit_log = tmp_path / "submissions"
    submit = tmp_path / "task-submit"
    submit.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'echo "${*:1:9}" >> "$SUBMIT_LOG"\n'
        'export TASK_DEVICE="$IDS"\n'
        'exec bash -c "${10}"\n'
    )
    submit.chmod(0o755)
    monkeypatch.setenv("PYTEST_DEBUG_TEMPROOT", str(tmp_path))
    monkeypatch.setenv("SUBMIT_LOG", str(submit_log))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PYTHONPATH", str(_ST_DIR.parent) + os.pathsep + os.getenv("PYTHONPATH", ""))
    return submit_log


@pytest.mark.parametrize(
    ("ids", "expected_status", "reuse"), [("7,2", 0, False), ("5", 1, False), ("2,7", 0, True)]
)
def test_device_workers_submit_once_and_bind_real_xdist_workers(
    tmp_path, monkeypatch, fake_device_queue, ids, expected_status, reuse
):
    """Run the ST plugin and xdist against a fake queue; never open a device."""
    count = len(ids.split(","))
    case = tmp_path / "test worker binding.py"
    case.write_text(
        "import os\nfrom pathlib import Path\nimport pytest\n"
        '@pytest.mark.parametrize("item", range(8))\n'
        "def test_binding(item, device_ids, test_config, worker_id):\n"
        "    device = int(os.environ['TASK_DEVICE'])\n"
        "    assert device_ids == [device] and test_config.device_id == device\n"
        "    Path(worker_id).write_text(str(device))\n"
        "    assert os.environ['FAIL_ONE'] != '1' or item != 0\n"
    )
    # A CPU queue job can expose an empty TASK_DEVICE before requesting cards.
    monkeypatch.setenv("TASK_DEVICE", ids if reuse else "")
    monkeypatch.setenv("IDS", ids)
    monkeypatch.setenv("FAIL_ONE", str(expected_status))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "st.conftest",
            case.name,
            "-q",
            f"--device-workers={count}",
            "--task-queue-timeout=25",
            "--task-max-time=10",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == expected_status, result.stdout + result.stderr
    if reuse:
        assert not fake_device_queue.exists()
    else:
        assert fake_device_queue.read_text().splitlines() == [
            f"--device auto --device-num {count} --timeout 25 --max-time 10 --run"
        ]
    assert [(tmp_path / f"gw{i}").read_text() for i in range(count)] == ids.split(",")


def test_stream_validation_and_native_deferred_pass(tmp_path, monkeypatch, fake_device_queue, capsys):
    """Host validation and the real xdist tail must partition all IDs, retaining skips in one JUnit."""
    test = tmp_path / "test_stream.py"
    test.write_text(
        "import os, pytest\n"
        "@pytest.mark.parametrize('value', range(4))\n"
        "def test_case(value, worker_id):\n"
        "    if value in (1, 2):\n"
        "        assert not os.environ.get('TASK_DEVICE') and worker_id == 'master'\n"
        "    else:\n"
        "        assert os.environ['TASK_DEVICE'] == '7' and worker_id == 'gw0'\n"
        "    if value == 3:\n"
        "        pytest.skip('deferred skip')\n"
        "    if value == 0:\n"
        "        pytest.xfail('expected failure')\n"
    )
    ids = [f"{test.name}::test_case[{i}]" for i in range(4)]
    # An extra selector remains in argv when the native pass replaces the suite
    # targets. It must not replay a case already assigned to host validation.
    extra = tmp_path / "test_extra.py"
    extra.write_text(
        "import os\n"
        "def test_host_only(worker_id):\n"
        "    assert not os.environ.get('TASK_DEVICE') and worker_id == 'master'\n"
    )
    ids.append(f"{extra.name}::test_host_only")
    directory = tmp_path / "prepared_cases"
    directory.mkdir()
    (directory / "stream-items.json").write_text(json.dumps(ids))
    (directory / "prepared.json").write_text('["key"]')
    deferred = [ids[0], ids[3]]
    meta = {"session": "current", "deferred": deferred, "devices": {"key": 6}}
    (directory / "stream-results.json").write_text(json.dumps(meta))
    monkeypatch.delenv("TASK_DEVICE", raising=False)
    monkeypatch.setenv("IDS", "7")
    suite = dataclasses.replace(SUITES["st-a2a3-shard-b"], targets=(test.name,))
    plan = run_suite.build_suite_plan(
        suite, tmp_path, stream_batch_size=64, extra_pytest_args=["-p", "st.conftest", extra.name]
    )
    env = run_suite._build_subprocess_env(plan["env"])
    stream = streaming.Stream(directory, suite, "auto", 64, 4)
    reporter = streaming.StreamProgress(time.monotonic())
    reporter.begin(ids, suite)
    capsys.readouterr()
    checks = (stream, plan["commands"][-1]["cmd"], "current", deferred, env, tmp_path, reporter)
    code, output = run_suite._run_stream_checks(*checks)
    assert code == 0, output
    assert len(fake_device_queue.read_text().splitlines()) == 1
    report = ET.parse(tmp_path / "junit.xml")
    assert sorted(c.attrib["name"] for c in report.iter("testcase")) == [
        *(f"test_case[{i}]" for i in range(4)),
        "test_host_only",
    ]
    assert len(list(report.iter("skipped"))) == 2
    assert {entry.get("type") for entry in report.iter("skipped")} == {"pytest.skip", "pytest.xfail"}
    live = capsys.readouterr().out
    assert "PYPTO_PROGRESS=" not in live and "100%" not in live
    cases = progress.read_cases(tmp_path / "stream-logs")
    assert cases == dict(zip(ids, ["xfail", "pass", "pass", "skip", "pass"], strict=True))
    reporter.finish(cases, tmp_path / "junit.xml", 30)
    summary = capsys.readouterr().out
    assert "pass=3 fail=0 skip=1 xfail=1" in summary and "(pytest=" in summary
    for phase in ("validation", "deferred"):
        assert "test session starts" in (tmp_path / "stream-logs" / f"{phase}.log").read_text()

    # Replay the same reports without another queue request. Keep the host results
    # and fail even if the interrupted device process returned success.
    def replay(phase, *args, **kwargs):
        return (status if phase == "deferred" else 0), "", 0.0

    (directory / "deferred.xml").write_bytes(b"<testsuite><testcase")
    for status in (23, 0):
        with patch.object(run_suite, "_run_logged_phase", replay):
            assert run_suite._run_stream_checks(*checks)[0] == (status or 1)
        merged = ET.parse(tmp_path / "junit.xml")
        assert len(list(merged.iter("testcase"))) == 4
        assert "deferred.xml" in (merged.findtext(".//error") or "")


def test_device_workers_cards_per_worker_and_task_submit_device(tmp_path, monkeypatch, fake_device_queue):
    """Multi-card slicing gives each xdist worker K cards and forwards --task-submit-device."""
    workers = importlib.import_module("harness.device_workers")
    assert workers.partition_allocation("7,2,5,0", 2, 2) == [[7, 2], [5, 0]]
    with pytest.raises(pytest.UsageError, match="--cards-per-worker must be positive"):
        workers.partition_allocation("7,2", 2, 0)

    case = tmp_path / "test_multicard_workers.py"
    case.write_text(
        "import os\nfrom pathlib import Path\nimport pytest\n"
        "@pytest.mark.multi_card(2)\n"
        '@pytest.mark.parametrize("item", range(4))\n'
        "def test_slice(item, device_ids, test_config, worker_id):\n"
        "    expected = [int(x) for x in os.environ['TASK_DEVICE'].split(',')]\n"
        "    assert len(expected) == 2\n"
        "    assert device_ids == expected and test_config.device_id == expected[0]\n"
        "    Path(worker_id).write_text(os.environ['TASK_DEVICE'])\n"
    )
    monkeypatch.setenv("TASK_DEVICE", "")
    monkeypatch.setenv("IDS", "7,2,5,0")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "st.conftest",
            case.name,
            "-q",
            "--device-workers=2",
            "--cards-per-worker=2",
            "--task-submit-device=0-7",
            "--task-queue-timeout=25",
            "--task-max-time=10",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert fake_device_queue.read_text().splitlines() == [
        "--device 0-7 --device-num 4 --timeout 25 --max-time 10 --run"
    ]
    assert [(tmp_path / "gw0").read_text(), (tmp_path / "gw1").read_text()] == ["7,2", "5,0"]

    # Pre-existing TASK_DEVICE conflicts with an explicit non-auto --task-submit-device.
    monkeypatch.setenv("TASK_DEVICE", "7,2,5,0")
    conflict = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "st.conftest",
            case.name,
            "-q",
            "--device-workers=2",
            "--cards-per-worker=2",
            "--task-submit-device=0-7",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert conflict.returncode != 0
    assert "cannot apply --task-submit-device when TASK_DEVICE is already set" in conflict.stderr


def test_a5_workflow_runs_both_suites_in_one_allocation(
    tmp_path, tmp_path_factory, monkeypatch, fake_device_queue
):
    workflow = yaml.safe_load((_ST_DIR.parents[1] / ".github/workflows/ci-full.yml").read_text())
    job = workflow["jobs"]["st-a5-onboard"]
    (suite_step,) = [s for s in job["steps"] if s.get("uses") == "./.github/actions/run-ci-suite"]
    assert suite_step["with"]["suite"] == "st-a5-onboard"
    assert suite_step["with"]["task-submit-device"] == "auto"
    assert "kill-orphaned-tasks" not in suite_step["with"]
    (kill_step,) = [s for s in job["steps"] if s.get("uses") == "./.github/actions/kill-orphaned-tasks"]
    assert kill_step.get("if") == "always()"
    assert kill_step["with"] == {"checkout-path": "a5-checkout"}

    base_spec = SUITES["st-a5-onboard"]
    assert base_spec.forked is False
    plan = run_suite.build_suite_plan(base_spec, tmp_path / "plan-out", task_submit_device="auto")
    assert [step["stage"] for step in plan["commands"]] == ["prepare", "execute"]

    # Exercise Stage 2 persistent-xdist task-submit dispatch end to end with a lightweight
    # stand-in derived from SUITES["st-a5-onboard"]: prebuild_hooks and precompile_workers
    # are disabled here (covered by build_suite_plan above) and device_workers is scaled
    # from 4 to 2 so local unit runs stay device- and build-free.
    controller_pid = os.getpid()
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path_factory.mktemp("runner-temp")))
    (tmp_path / "activate.sh").write_text('export TMPDIR="$RUNNER_TEMP"\n')
    (tmp_path / "vpto").mkdir()
    (tmp_path / "test_ops.py").write_text(
        "import os\nfrom pathlib import Path\ndef test_operator(test_config, tmp_path):\n"
        "    assert tmp_path.is_relative_to(Path(__file__).resolve().parent)\n"
        "    assert test_config.device_id == int(os.environ['TASK_DEVICE'])\n"
    )
    (tmp_path / "vpto/test_suite.py").write_text(
        "import os\n"
        "worker_pid = os.getpid()\n"
        f"def test_persistent(): assert os.getpid() == worker_pid and worker_pid != {controller_pid}\n"
        "def test_reg_extended_onboard():\n"
        f"    assert os.getpid() == worker_pid and worker_pid != {controller_pid}\n"
        "    assert False, 'injected register failure'\n"
        "def test_build_only(): assert False, 'unexpected selection'\n"
    )
    monkeypatch.setenv("PYTEST_ADDOPTS", "-p st.conftest")
    monkeypatch.setenv("TASK_DEVICE", "")
    monkeypatch.setenv("IDS", "7,2")
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])

    mini_a5_spec = dataclasses.replace(
        base_spec,
        targets=("test_ops.py", "vpto"),
        precompile_workers=0,
        device_workers=2,
        prebuild_hooks=(),
    )
    out_dir = tmp_path / "ci-out"
    rc = run_suite.execute_suite(mini_a5_spec, out_dir, task_submit_device="auto", cwd=tmp_path)
    assert rc == pytest.ExitCode.TESTS_FAILED
    assert fake_device_queue.read_text().splitlines() == [
        "--device auto --device-num 2 --timeout 7200 --max-time 3600 --run"
    ]
    report = out_dir / "junit.xml"
    assert report.is_file() and (out_dir / "timings.json").is_file()
    cases = {node.attrib["name"]: node.find("failure") for node in ET.parse(report).iter("testcase")}
    assert set(cases) == {"test_operator", "test_persistent", "test_reg_extended_onboard"}
    assert cases["test_operator"] is None and cases["test_persistent"] is None
    failure = cases["test_reg_extended_onboard"]
    assert failure is not None and "injected register failure" in failure.attrib["message"]


@pytest.mark.parametrize(("workers", "width", "queued"), [(4, 1, True), (2, 2, False), (1, 1, False)])
def test_native_stream_preserves_card_slices_and_isolation(
    tmp_path, monkeypatch, fake_device_queue, workers, width, queued, capsys
):
    """Run real pytest/xdist on a synthetic queue with an early and an isolated selection."""
    devices = ["7", "2", "5", "0"][: workers * width]
    monkeypatch.setenv("TASK_DEVICE", "")
    monkeypatch.setenv("IDS", ",".join(devices))
    monkeypatch.setenv("PYTEST_ADDOPTS", "-p st.conftest")
    monkeypatch.setenv(
        "PATH",
        str(tmp_path) + os.pathsep + str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
    )
    (tmp_path / "test_native.py").write_text(
        "import os, pytest\nfrom pathlib import Path\n"
        "parent = os.getpid()\n"
        "@pytest.mark.parametrize('i', range(8))\n"
        "def test_ready(i, device_ids, worker_id):\n"
        "    assert os.getpid() == parent\n"
        "    assert device_ids == [int(x) for x in os.environ['TASK_DEVICE'].split(',')]\n"
        "    Path(f'ran-{i}').open('x').write(worker_id)\n"
        "    Path(worker_id).write_text(os.environ['TASK_DEVICE'])\n"
        "def test_late(): assert Path('out/prepared_cases/prepared.json').exists()\n"
        "@pytest.mark.isolated_process(reason='must fork')\n"
        "def test_iso(): assert os.getpid() != parent\n"
    )
    suite = dataclasses.replace(
        SUITES["st-a2a3-shard-a"],
        targets=("test_native.py",),
        exclude_targets=(),
        deselect_targets=(),
        device_workers=workers,
        cards_per_worker=width,
    )
    out = tmp_path / "out"
    directory = out / "prepared_cases"
    ids = [f"test_native.py::test_ready[{i}]" for i in range(8)]
    all_ids = [*ids, "test_native.py::test_late", "test_native.py::test_iso"]

    def produce(*args, **kwargs):
        directory.mkdir(parents=True)
        (directory / "stream-items.json").write_text(json.dumps(all_ids))
        (directory / "native-items.json").write_text(json.dumps([all_ids[-1]]))
        (directory / "key").mkdir()
        test_runner.ReadyBatches(directory, 1, {"key": ids}, native=True).publish(("a2a3", "tmr"), ["key"])
        if not queued:
            # Release Stage 1 only after the first allocation has returned. Neither
            # worker may wait for prepared.json, and no case can run twice.
            for _ in range(1200):
                if (directory / "allocation-0.json").exists() or (directory / "stop").exists():
                    break
                threading.Event().wait(0.05)
            assert (directory / "allocation-0.json").exists()
        (directory / "prepared.json").write_text('["key"]')
        return 0, "", 1.0

    monkeypatch.setattr(run_suite, "_prepare_stream", produce)
    status = run_suite.execute_suite(suite, out, task_submit_device="0-7", cwd=tmp_path, stream_batch_size=1)
    assert status == 0, (out / "junit.xml").read_text()
    submissions = fake_device_queue.read_text().splitlines()
    assert len(submissions) == (1 if queued else 2)
    assert all(f"--device 0-7 --device-num {workers * width} " in line for line in submissions)
    for i in range(workers):
        assert (tmp_path / f"gw{i}").read_text().split(",") == devices[i * width : (i + 1) * width]
    assert len(list(ET.parse(out / "junit.xml").iter("testcase"))) == len(all_ids)
    assert progress.read_cases(out / "stream-logs") == dict.fromkeys(all_ids, "pass")
    live, summary = capsys.readouterr().out.split("grouped test progress summary")
    assert live.count("100%") == 1 and "100%  complete" in live
    assert "PYPTO_PROGRESS=" not in live and "(pytest=" in summary
    metrics = json.loads((out / "timings.json").read_text())["streaming"]
    assert metrics["keys_executed_before_manifest"] == int(not queued)
    assert metrics["batch_allocations"] == len(submissions)
    assert metrics["device_workers"] == workers and metrics["cards_per_worker"] == width


@pytest.mark.parametrize("compile_error", [None, "bad kernel"])
@pytest.mark.parametrize("streaming", [False, True])
def test_prepare_only_publishes_complete_cases_without_device(
    tmp_path, monkeypatch, compile_error, streaming
):
    case = _planner_case()
    case.get_platform = lambda: "a5"
    case.bind_platform = lambda _platform: None
    key = test_runner._cache_key(case, "a5")
    artifact = test_runner.CompileArtifact(tmp_path / key, "a5", error=compile_error, runtime_name="hbg")
    monkeypatch.setattr(test_runner, "_compile_futures", {})
    with (
        patch("pypto.runtime.ensure_pto_isa_root"),
        patch.object(test_runner, "set_backend_type"),
        patch.object(test_runner, "_fused_compile_task", return_value=artifact),
        patch.object(test_runner, "_pool_submitter") as execute,
    ):
        try:
            kwargs = dict(
                test_cases=[case],
                cache_dir=tmp_path,
                session_platform="a5",
                dump_passes=False,
                codegen_only=False,
                pypto_log_level=test_runner.LogLevel.ERROR,
                compile_workers=1,
                device_pool=queue.Queue(),
                execute_mode="prepare-only",
                ready_batches=test_runner.ReadyBatches(tmp_path, 32, {key: ["item"]}) if streaming else None,
            )
            manifest = tmp_path / "prepared.json"
            if compile_error:
                with pytest.raises(pytest.UsageError, match=compile_error):
                    test_runner.start_pipeline(**kwargs)
                assert not manifest.exists()
                assert (tmp_path / "stream-aborted").exists() == streaming
            else:
                test_runner.start_pipeline(**kwargs)
                assert json.loads(manifest.read_text()) == [key]
            assert (tmp_path / "ready-0.json").exists() == (streaming and not compile_error)
            execute.assert_not_called()
        finally:
            test_runner.shutdown_pipeline()


def test_prepared_case_uses_assigned_device_and_real_tolerance(tmp_path):
    case = _planner_case()
    case.get_platform = lambda: "a5"
    case.bind_platform = lambda _platform: None
    key = test_runner._cache_key(case, "a5")
    work_dir = tmp_path / key
    work_dir.mkdir()
    (tmp_path / "prepared.json").write_text(json.dumps([key]))
    test_runner.configure_prepared_cases(tmp_path, None)
    runner = test_runner.TestRunner(RunConfig(platform="a5", device_id=7))
    with (
        patch.object(execute_artifact, "execute_artifact_dir") as execute,
        patch.object(test_runner, "validate_persisted_outputs") as validate,
    ):
        assert runner.run(case).passed
        assert execute.call_args.args == (work_dir, "a5", 7)
        assert execute.call_args.kwargs["validate"] is False
        validate.assert_called_once_with(work_dir, case.config.rtol, case.config.atol)
        assert test_runner.artifact_work_dir(case) == work_dir
        case.get_name = lambda: "missing"
        missing = runner.run(case)
        assert not missing.passed and "No prepared artifact" in missing.error
        assert execute.call_count == 1

        # Explicit codegen_only=True TestRunner calls bypass _run_prepared and compile inline.
        codegen_runner = test_runner.TestRunner(RunConfig(platform="a5", codegen_only=True))
        with patch.object(codegen_runner, "_run_inline") as run_inline:
            run_inline.return_value = test_runner.RunResult(
                passed=True, test_name="inline_codegen", execution_time=0.0
            )
            assert codegen_runner.run(case).passed
            run_inline.assert_called_once()
        assert execute.call_count == 1


def test_prepare_only_persists_xfail_only_compile_error_for_stage2(tmp_path, monkeypatch):
    case = _planner_case()
    case.get_platform = lambda: "a2a3"
    case.bind_platform = lambda _platform: None
    key = test_runner._cache_key(case, "a2a3")
    work_dir = tmp_path / key
    artifact = test_runner.CompileArtifact(work_dir, "a2a3", error="ValueError: unsupported split")
    monkeypatch.setattr(test_runner, "_compile_futures", {})
    with (
        patch("pypto.runtime.ensure_pto_isa_root"),
        patch.object(test_runner, "set_backend_type"),
        patch.object(test_runner, "_fused_compile_task", return_value=artifact),
    ):
        try:
            test_runner.start_pipeline(
                test_cases=[case],
                cache_dir=tmp_path,
                session_platform="a2a3",
                dump_passes=False,
                codegen_only=False,
                pypto_log_level=test_runner.LogLevel.ERROR,
                compile_workers=1,
                device_pool=queue.Queue(),
                execute_mode="prepare-only",
                xfail_only_keys={key},
                ready_batches=test_runner.ReadyBatches(tmp_path, 32, {}),
            )
            assert json.loads((tmp_path / "prepared.json").read_text()) == [key]
            assert not (tmp_path / "ready-0.json").exists()
            assert (work_dir / ".compile_error").read_text() == "ValueError: unsupported split"
        finally:
            test_runner.shutdown_pipeline()

    test_runner.configure_prepared_cases(tmp_path, None)
    test_runner.configure_session_defaults("a2a3", None)
    runner = test_runner.TestRunner(RunConfig(platform="a2a3", device_id=0))
    with patch.object(execute_artifact, "execute_artifact_dir") as execute:
        res = runner.run(case)
        assert not res.passed
        assert res.error == "Pre-compilation failed: ValueError: unsupported split"
        assert test_runner.artifact_work_dir(case) is None
        execute.assert_not_called()


# ---------------------------------------------------------------------------
# _run_batch_via_task_submit — one task-submit task per batch, marker parsing
# ---------------------------------------------------------------------------


def test_batch_argv_and_per_artifact_results(tmp_path):
    wd1 = tmp_path / "a@a2a3"
    wd2 = tmp_path / "b@a2a3"
    wd3 = tmp_path / "c@a2a3"
    entries = [(wd1, "a2a3"), (wd2, "a2a3"), (wd3, "a2a3")]
    manifest = tmp_path / "batch_0.json"
    # wd2 fails, wd3 has no marker (process died before reaching it).
    stdout = f"PYPTO_EXEC_RESULT=PASS work_dir={wd1} device=2\nPYPTO_EXEC_RESULT=FAIL work_dir={wd2}\n"
    with patch.object(test_runner.subprocess, "run", return_value=_proc(1, stdout, "boom")) as run:
        results = test_runner._run_batch_via_task_submit(entries, manifest, "auto", DfxOptions(), 600, 1800)
    # manifest written + batch command shape
    assert json.loads(manifest.read_text()) == [
        {"work_dir": str(wd1), "platform": "a2a3"},
        {"work_dir": str(wd2), "platform": "a2a3"},
        {"work_dir": str(wd3), "platform": "a2a3"},
    ]
    run_cmd = run.call_args.args[0][-1]
    assert "--batch-manifest" in run_cmd
    assert "--no-validate" in run_cmd
    # per-artifact verdicts
    assert results[str(wd1)] == (True, None, 2)
    assert results[str(wd2)][0] is False  # FAIL marker
    assert results[str(wd3)][0] is False  # no marker -> failed
    assert "no result marker" in results[str(wd3)][1]


def test_batch_missing_task_submit(tmp_path):
    entries = [(tmp_path / "a@a2a3", "a2a3")]
    with patch.object(test_runner.subprocess, "run", side_effect=FileNotFoundError):
        results = test_runner._run_batch_via_task_submit(
            entries, tmp_path / "b.json", "auto", DfxOptions(), 600, 1800
        )
    ok, error, _ = results[str(tmp_path / "a@a2a3")]
    assert ok is False
    assert "do not pass --execute-via-task-submit" in error


# ---------------------------------------------------------------------------
# _batch_submitter — bucketing keeps each batch single (platform, runtime)
# ---------------------------------------------------------------------------


def test_batch_submitter_never_mixes_runtimes_within_a_batch(tmp_path):
    """A batch child opens ONE ChipWorker keyed on (platform, runtime); if a
    batch mixed runtimes, a differing artifact would miss ChipWorker.current()
    and open a second Worker.init() on the same card (halMemCtl EACCES). Two
    same-platform but different-runtime artifacts must land in SEPARATE batches.
    """
    from concurrent.futures import Future  # noqa: PLC0415

    runtime_by_wd: dict[str, str] = {}
    compile_futures: dict[str, Future] = {}
    for name, runtime in [("a", "rtA"), ("b", "rtB"), ("c", "rtA"), ("d", "rtB")]:
        wd = tmp_path / f"{name}@a2a3"
        runtime_by_wd[str(wd)] = runtime
        fut: Future = Future()
        fut.set_result(
            test_runner.CompileArtifact(
                work_dir=wd,
                resolved_platform="a2a3",
                error=None,
                runtime_name=runtime,
                chip_callable=object(),
            )
        )
        compile_futures[f"{name}@a2a3"] = fut

    submitted: list[list[tuple[Path, str]]] = []

    def _fake_submit(_fn, entries, *_args):
        submitted.append(list(entries))
        done: Future = Future()
        done.set_result({})
        return done

    fake_pool = SimpleNamespace(submit=_fake_submit)
    test_runner._case_to_batch.clear()
    test_runner._batches_ready.clear()
    with (
        patch.object(test_runner, "_execute_pool", fake_pool),
        patch.dict(test_runner._compile_futures, compile_futures, clear=True),
    ):
        # A batch_size larger than either bucket forces the flush through the
        # per-(platform, runtime) leftover path, exercising the bucket key.
        test_runner._batch_submitter(batch_size=10, cache_dir=tmp_path)

    assert test_runner._batches_ready.is_set()
    # Two runtimes → two batches, each pure in its runtime.
    assert len(submitted) == 2
    for batch in submitted:
        runtimes = {runtime_by_wd[str(wd)] for wd, _plat in batch}
        assert len(runtimes) == 1, f"batch mixed runtimes: {runtimes}"
    # All four cases assigned; the two runtimes split 2/2.
    assert sorted(len(b) for b in submitted) == [2, 2]


def test_batch_submitter_groups_ordinary_and_prefetch_artifacts(tmp_path):
    """Prefetch uses the same device workspace throughout a batch."""
    from concurrent.futures import Future  # noqa: PLC0415

    compile_futures: dict[str, Future] = {}
    for name, enable_sdma in [("plain", False), ("prefetch", True)]:
        wd = tmp_path / f"{name}@a2a3"
        fut: Future = Future()
        fut.set_result(
            test_runner.CompileArtifact(
                work_dir=wd,
                resolved_platform="a2a3",
                error=None,
                runtime_name="tensormap_and_ringbuffer",
                chip_callable=object(),
                enable_sdma=enable_sdma,
            )
        )
        compile_futures[f"{name}@a2a3"] = fut

    submitted: list[list[tuple[Path, str]]] = []

    def _fake_submit(_fn, entries, *_args):
        submitted.append(list(entries))
        done: Future = Future()
        done.set_result({})
        return done

    test_runner._case_to_batch.clear()
    test_runner._batches_ready.clear()
    with (
        patch.object(test_runner, "_execute_pool", SimpleNamespace(submit=_fake_submit)),
        patch.dict(test_runner._compile_futures, compile_futures, clear=True),
    ):
        test_runner._batch_submitter(batch_size=10, cache_dir=tmp_path)

    assert test_runner._batches_ready.is_set()
    assert len(submitted) == 1
    assert {path.name for path, _ in submitted[0]} == {"plain@a2a3", "prefetch@a2a3"}


def test_native_batches_publish_distributed_handles_without_using_the_l2_executor(tmp_path):
    futures = {key: Future() for key in ("ranks", "handle", "codegen")}
    for key, future in futures.items():
        future.set_result(
            test_runner.CompileArtifact(
                tmp_path / key,
                "a2a3",
                is_distributed=key == "ranks",
                stage1_only=True,
                runtime_name="tmr" if key == "handle" else None,
                codegen_only=key == "codegen",
            )
        )
    items = {key: [f"test_{key}"] for key in futures}
    test_runner.ReadyBatches(tmp_path, 64, items).drain(futures, set())
    assert not list(tmp_path.glob("ready-*.json"))
    test_runner.ReadyBatches(tmp_path, 64, items, native=True).drain(futures, set())
    ready = [streaming.ReadyBatch.read(tmp_path, i, 64) for i in range(2)]
    assert {b.runtime: b.keys for b in ready} == {"distributed": ["ranks"], "tmr": ["handle"]}


@pytest.mark.parametrize("failure", ["duplicate", "isolated", "aborted", "test_failed", "missing_device"])
def test_native_allocation_rejects_invalid_work_before_dispatch(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("TASK_DEVICE", "" if failure == "missing_device" else "5,7")
    previous = ["k"] if failure == "duplicate" else []
    (tmp_path / "request-1.json").write_text(
        json.dumps(
            {
                "size": 1,
                "pending": ["case"],
                "previous_keys": previous,
                "limit": 4,
                "targets": 1,
            }
        )
    )
    (tmp_path / "native-items.json").write_text('["case"]' if failure == "isolated" else "[]")
    test_runner.ReadyBatches(tmp_path, 1, {"k": ["case"]}, native=True).publish(("a2a3", "tmr"), ["k"])
    (tmp_path / "ready-0.json").rename(tmp_path / "ready-1.json")
    if failure == "aborted":
        (tmp_path / "stream-aborted").touch()
    with patch.object(native_stream, "_run_pass", return_value=1) as run_pass:
        if failure == "test_failed":
            assert native_stream._execute(tmp_path, 1, []) == 1
            run_pass.assert_called_once()
        else:
            with pytest.raises((RuntimeError, ValueError)):
                native_stream._execute(tmp_path, 1, [])
            run_pass.assert_not_called()
    assert not (tmp_path / "allocation-1.json").exists()


def test_ready_batches_stream_before_last_compile_and_separate_runtimes(tmp_path):
    """A stalled first compile must not block other runtimes or expose its own unfinished directory."""
    ready = importlib.import_module("harness.ready_batches")
    keys = ("slow", "hbg1", "tmr", "hbg2", "compile_only")
    futures = {key: Future() for key in keys}
    items = {key: [f"test_{key}"] for key in keys}
    items["hbg2"].append("test_shared")
    publisher = ready.ReadyBatches(tmp_path, 2, items, max_wait=5)
    publisher.record_time("compile_worker_sec", 3.0)
    publisher.record_time("compile_worker_sec", 1.25)
    publisher.record_time("golden_worker_sec", 0.125)
    emitted = threading.Event()
    original = publisher.publish

    def record(*args):
        original(*args)
        emitted.set()

    publisher.publish = record
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(publisher.drain, futures, set())
        for key in keys[1:]:
            runtime = "tmr" if key == "tmr" else "hbg"
            futures[key].set_result(
                test_runner.CompileArtifact(
                    tmp_path / key, "a2a3", runtime_name=runtime, stage1_only=key == "compile_only"
                )
            )
        try:
            assert emitted.wait(3)
            assert not task.done()
            assert json.loads((tmp_path / "ready-0.json").read_text())["keys"] == ["hbg1", "hbg2"]
            assert not (tmp_path / "ready-1.json").exists()
        finally:
            futures["slow"].set_result(
                test_runner.CompileArtifact(tmp_path / "slow", "a2a3", runtime_name="hbg")
            )
        task.result(timeout=5)
    batches = [json.loads(path.read_text()) for path in sorted(tmp_path.glob("ready-*.json"))]
    assert [b["keys"] for b in batches] == [["hbg1", "hbg2"], ["tmr"], ["slow"]]
    assert batches[0]["nodeids"] == ["test_hbg1", "test_hbg2", "test_shared"]
    assert json.loads((tmp_path / "prepare-times.json").read_text()) == {
        "compile_worker_sec": 4.25,
        "golden_worker_sec": 0.125,
    }


def test_ready_batch_deadline_releases_short_group_before_final_manifest(tmp_path):
    ready = importlib.import_module("harness.ready_batches")
    publisher = ready.ReadyBatches(tmp_path, 32, {"first": ["case"]}, max_wait=0.02)
    futures = {key: Future() for key in ("first", "last")}
    futures["first"].set_result(test_runner.CompileArtifact(tmp_path, "a2a3", runtime_name="hbg"))
    emitted = threading.Event()
    publisher.publish = lambda *args: emitted.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(publisher.drain, futures, set())
        try:
            assert emitted.wait(3)
            assert not result.done()
        finally:
            futures["last"].set_result(test_runner.CompileArtifact(tmp_path, "a2a3", error="late failure"))
        with pytest.raises(pytest.UsageError, match="late failure"):
            result.result(timeout=5)


@pytest.mark.parametrize("defer", [False, True])
def test_dynamic_allocations_pick_up_ready_work_and_release_at_each_boundary(
    tmp_path, monkeypatch, capsys, defer
):
    """Publish during the first call, then hit the cap, a runtime change and an empty queue."""
    directory = tmp_path / "prepared cases"
    directory.mkdir()
    keys = [f"k{i}" for i in range(8)]
    items = {key: [f"test_{key}"] for key in keys}
    items["k0"].append("shared")
    ids = [nodeid for group in items.values() for nodeid in group]
    (directory / "stream-items.json").write_text(json.dumps(ids + (["deferred"] if defer else [])))
    publisher = test_runner.ReadyBatches(directory, 1, items)
    for key in keys:
        (directory / key).mkdir()
    publisher.publish(("a2a3", "tmr"), ["k0"])
    submitted = []
    executed = []

    def device_call(manifest, device, *, validate):
        assert not validate
        (entry,) = json.loads(manifest.read_text())
        work = Path(entry["work_dir"])
        executed.append((work.name, device))
        if work.name == "k0":
            # The next three batches were absent at submission. The fifth must
            # still wait for another allocation even though it is already ready.
            for key in keys[1:5]:
                publisher.publish(("a2a3", "tmr"), [key])
            publisher.publish(("a2a3", "hbg"), ["k5"])
        actual = work / "data/actual"
        actual.mkdir(parents=True)
        (actual / "out.pt").touch()
        return True

    def submit(argv, **kwargs):
        assert argv[:9] == [
            "task-submit",
            "--device",
            "6,7",
            "--device-num",
            "1",
            "--timeout",
            "3600",
            "--max-time",
            "1800",
        ]
        assert argv[9] == "--run" and "\n" not in argv[10]
        args = shlex.split(argv[10].split(" && exec ")[-1])
        assert args[:3] == [sys.executable, "-m", "tests.st.execute_ready"]
        target, index, size, limit, session = args[3:]
        assert target == str(directory) and size == "1" and limit == "4"
        submitted.append(int(index))
        with monkeypatch.context() as ctx:
            ctx.setenv("TASK_DEVICE", "6" if len(submitted) % 2 else "7")
            execute_ready.run(Path(target), int(index), int(size), int(limit), session)
        if index == "5":
            # These appear only after the child has given up the card.
            for key in keys[6:]:
                publisher.publish(("a2a3", "hbg"), [key])
            (directory / "prepared.json").write_text(json.dumps(keys))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(execute_ready, "execute_batch_manifest", device_call)
    monkeypatch.setattr(subprocess, "run", submit)
    stream = streaming.Stream(directory, SUITES["st-a2a3-shard-b"], "6,7", 1, 4)
    session, tail = stream.dispatch({}, streaming.StreamProgress(0.0))
    assert submitted == ([0, 4, 5] if defer else [0, 4, 5, 6])
    assert tail == (["test_k6", "test_k7", "deferred"] if defer else [])
    expected = list(zip(keys, [6, 6, 6, 6, 7, 6, 7, 7], strict=True))
    assert executed == (expected[:6] if defer else expected)
    results = json.loads((directory / "stream-results.json").read_text())
    metrics = results.pop("metrics")
    console = capsys.readouterr().out
    assert console.count("test session starts") == 1 and console.count("running...") == 1
    assert ("executed=5/10" if defer else "executed=5/9") in console
    assert "100%" not in console and "card=" not in console and "pass=" not in console
    assert metrics["keys_executed_before_manifest"] == 6
    assert metrics["streamed_keys"] == len(executed) and metrics["deferred_items"] == len(tail)
    assert metrics["batches_in_native_pass"] == (2 if defer else 0)
    assert metrics["batch_submit_sec"] >= metrics["batch_execute_sec"] >= 0
    assert results == {"session": session, "devices": dict(executed), "deferred": tail}


def test_final_batches_only_share_bounded_native_pass_after_preparation(tmp_path):
    publisher = test_runner.ReadyBatches(tmp_path, 1, {"first": ["a"], "last": ["b"]})
    for key in ("first", "last"):
        publisher.publish(("a2a3", "hbg"), [key])
    stream = streaming.Stream(tmp_path, SUITES["st-a2a3-shard-b"], "auto", 1, 2)
    args = (1, {"b", "native"}, {"first": 5})
    assert stream._native_tail(*args) == 0
    manifest = tmp_path / "prepared.json"
    manifest.write_text('["first", "last"]')
    assert stream._native_tail(*args) == 1
    assert stream._native_tail(1, {"b", "native", "extra"}, {"first": 5}) == 0
    assert dataclasses.replace(stream, size=2, max_batches=1)._native_tail(*args) == 0
    with pytest.raises(ValueError, match="Overlapping"):
        stream._native_tail(1, {"b", "native"}, {"last": 5})
    manifest.write_text('["first"]')
    with pytest.raises(ValueError, match="missing"):
        stream._native_tail(*args)


@pytest.mark.parametrize("condition", ["abort", "timeout", "nested", "queue_error", "no_receipt"])
def test_stream_dispatch_never_retries_a_failed_allocation(tmp_path, condition):
    (tmp_path / "stream-items.json").write_text('["test_one"]')
    suite = dataclasses.replace(SUITES["st-a2a3-shard-b"], max_time_sec=0)
    stream = streaming.Stream(tmp_path, suite, "auto", 1, 4)
    if condition == "abort":
        (tmp_path / "stream-aborted").touch()
    elif condition != "timeout":
        (tmp_path / "ready-0.json").write_text("{}")
    env = {"TASK_DEVICE": "7"} if condition == "nested" else {}
    code = 1 if condition == "queue_error" else 0
    with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], code)) as submit:
        with pytest.raises(RuntimeError, match="preparation failed|Timed out|outside|Batch 0 failed"):
            stream.dispatch(env, streaming.StreamProgress(0.0))
        assert submit.call_count == int(condition in ("queue_error", "no_receipt"))
    assert not (tmp_path / "stream-results.json").exists()


@pytest.mark.parametrize("failure", ["bad_device", "missing_output", "device_error", "duplicate", "aborted"])
def test_stream_device_fails_closed_without_receipt(tmp_path, monkeypatch, failure):
    publisher = test_runner.ReadyBatches(tmp_path, 1, {"key": ["node"]})
    publisher.publish(("a2a3", "hbg"), ["key"])
    (tmp_path / "key").mkdir()
    if failure == "duplicate":
        (tmp_path / "key/.executed.session").write_text("stale")
    if failure == "aborted":
        (tmp_path / "stream-aborted").touch()
    monkeypatch.setenv("TASK_DEVICE", "1,2" if failure == "bad_device" else "2")
    with patch.object(execute_ready, "execute_batch_manifest", return_value=failure != "device_error") as run:
        with pytest.raises((RuntimeError, ValueError, FileNotFoundError)):
            execute_ready.run(tmp_path, 0, 1, 4, "now")
        assert run.call_count == int(failure in ("missing_output", "device_error"))
    assert not (tmp_path / "allocation-0.json").exists()


def test_streamed_output_validation_never_replays_on_the_host(tmp_path):
    case = _planner_case()
    case.get_platform = lambda: "a2a3"
    case.bind_platform = lambda _platform: None
    key = test_runner._cache_key(case, "a2a3")
    work = tmp_path / key
    outputs = work / "data/actual"
    outputs.mkdir(parents=True)
    (outputs / "output.pt").touch()
    (tmp_path / "prepared.json").write_text(json.dumps([key]))
    (tmp_path / "stream-results.json").write_text(json.dumps({"session": "now", "devices": {key: 7}}))
    with pytest.raises(pytest.UsageError, match="Invalid device results"):
        test_runner.configure_prepared_cases(tmp_path, None, stream_validation="old")
    test_runner.configure_prepared_cases(tmp_path, None, stream_validation="now")
    runner = test_runner.TestRunner(RunConfig(platform="a2a3"))
    with (
        patch.object(worker_lease, "execute_artifact_with_lease") as execute,
        patch.object(test_runner, "validate_persisted_outputs") as validate,
    ):
        assert not runner.run(case).passed
        (work / ".executed.session").write_text("now")
        assert runner.run(case).passed
        assert test_runner._last_device["value"] == 7
        validate.assert_called_once_with(work, case.config.rtol, case.config.atol)
        (outputs / "output.pt").unlink()
        assert not runner.run(case).passed
        execute.assert_not_called()


def test_marker_value():
    line = "PYPTO_EXEC_RESULT=PASS work_dir=/x/y device=4"
    assert test_runner._marker_value(line, "work_dir=") == "/x/y"
    assert test_runner._marker_value(line, "device=") == "4"
    assert test_runner._marker_value(line, "missing=") is None


# ---------------------------------------------------------------------------
# _classify_task_submit_failure — marker / exit-code triage
# ---------------------------------------------------------------------------


def test_classify_infra_marker_is_not_a_test_failure():
    # An INFRA marker (reconstruction/setup miss) must read as infra, never as a
    # device test failure — even at rc=1.
    err = test_runner._classify_task_submit_failure(1, "boom\nPYPTO_EXEC_RESULT=INFRA\n", "")
    assert "infra" in err.lower()
    assert "Test failed on device" not in err


def test_classify_rc1_no_output_is_queue_timeout():
    # No child output at all → task-submit never got a card within --timeout.
    err = test_runner._classify_task_submit_failure(1, "", "")
    assert "queue wait timed out" in err


def test_classify_rc1_with_output_no_marker_is_marker_missing():
    # The child ran and printed (e.g. an import crash) but emitted no marker —
    # don't mislabel it as a queue timeout.
    err = test_runner._classify_task_submit_failure(1, "ImportError: boom", "traceback")
    assert "without a result marker" in err
    assert "queue wait timed out" not in err


class _BoxedCallable:
    """Weakref-capable stand-in for a native ``ChipCallable``."""


class TestSessionWorkerLease:
    """Verify ExitStack-based worker-session ``ChipWorker`` reuse, rotation, retention, and eviction."""

    @pytest.fixture
    def lease_mod(self):
        try:
            yield worker_lease
        finally:
            worker_lease.shutdown_worker_lease()

    @staticmethod
    def _compiled_case(platform: str) -> SimpleNamespace:
        return SimpleNamespace(
            platform=platform,
            runtime_name="tensormap_and_ringbuffer",
            runtime_config={},
            chip_callable=_BoxedCallable(),
            _build_orch_args=lambda *args, worker: (args, [], False),
            _build_call_config=Mock(),
            output_indices=(),
        )

    def test_registered_cases_share_worker_and_rotate_between_cases(self, fake_chip_interface, lease_mod):
        from pypto.backend import BackendType  # noqa: PLC0415
        from pypto.runtime import ExecutionMode  # noqa: PLC0415

        mgr = lease_mod.install_worker_lease(max_dispatches=2)
        config = RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)
        compiled = self._compiled_case(config.platform)
        with patch.object(fake_chip_interface, "Worker") as worker:
            with lease_mod.register_case_with_lease(compiled, config) as handle:
                handle(1)
            compiled.chip_callable = _BoxedCallable()
            with lease_mod.register_case_with_lease(compiled, config) as handle:
                handle(2)
                handle(3)
            assert worker.call_count == 1
            assert worker.return_value.register.call_count == 2
            assert worker.return_value.run.call_count == mgr.dispatch_count == 3
            lease_mod.prepare_item_worker_lease(suppress_lease=False)
            assert mgr.active_worker is None and mgr.rotation_count == 1

    def test_custom_ring_case_yields_default_worker_lease(
        self, fake_chip_interface, lease_mod, fake_runtime_env
    ):
        from pypto.runtime import ExecutionMode  # noqa: PLC0415

        mgr = lease_mod.install_worker_lease()
        config = RunConfig(execution_mode=ExecutionMode.ONBOARD)
        compiled = self._compiled_case(config.platform)
        with patch.object(fake_chip_interface, "Worker") as worker:
            with lease_mod.register_case_with_lease(compiled, config) as handle:
                handle(1)
            assert mgr.active_worker is not None
            custom = dataclasses.replace(config, ring_task_window=64)
            with lease_mod.register_case_with_lease(compiled, custom) as handle:
                handle(2, config=custom)
            runtime_env = worker.return_value.init.call_args.kwargs["runtime_env"]
            assert runtime_env.ring_task_window == 64
            assert mgr.active_worker is None
            assert worker.call_count == 2

    def test_exitstack_reuse_rotation_callable_retention_and_eviction(
        self, fake_chip_interface, lease_mod, tmp_path
    ):
        from pypto.runtime import ChipWorker  # noqa: PLC0415

        impls: list[SimpleNamespace] = []

        def make_impl(spec, **kwargs):
            assert spec.level == 2 and spec.device_id == 0
            state: dict[str, int] = {"inits": 0, "closes": 0, "runs": 0}
            impl = SimpleNamespace(
                kwargs=kwargs,
                state=state,
                init=lambda **_ikw: state.__setitem__("inits", state["inits"] + 1),
                register=lambda _cc: object(),
                run=lambda *_a: state.__setitem__("runs", state["runs"] + 1),
                unregister=lambda _cid: None,
                close=lambda: state.__setitem__("closes", state["closes"] + 1),
                check_exports_retired=lambda: None,
            )
            impls.append(impl)
            return impl

        next_runtime = "tensormap_and_ringbuffer"
        next_sdma = False
        should_fail = False
        seen_active: list[ChipWorker | None] = []

        def fake_reconstruct(_wd, _plat):
            return _BoxedCallable(), next_runtime, next_sdma

        def fake_run_on_device(_wd, plat, dev, cc, rt, sdma, *, dfx, validate):
            del _wd, validate
            if dfx.any():
                seen_active.append(None)
                return
            active = ChipWorker.current(
                level=2,
                platform=plat,
                device_id=dev,
                runtime=rt,
                require_sdma=sdma,
            )
            assert active is not None, "ExitStack lease must publish ChipWorker to ChipWorker.current()"
            seen_active.append(active)
            if should_fail:
                raise RuntimeError("device error 507901")
            active._run_chip(cc, MagicMock(), MagicMock())

        mgr = lease_mod.install_worker_lease(max_dispatches=2)
        with (
            patch.object(fake_chip_interface, "Worker", side_effect=make_impl),
            patch.object(
                execute_artifact, "_reconstruct_artifact", side_effect=fake_reconstruct
            ) as recon_mock,
            patch.object(execute_artifact, "_run_on_device", side_effect=fake_run_on_device) as run_mock,
            patch.object(
                execute_artifact,
                "_execute_golden_case",
                side_effect=lambda *_a, **_kw: None,
            ),
        ):
            # 1) Item 1 & Item 2 reuse the same ChipWorker and retain strong callable refs across GC.
            lease_mod.prepare_item_worker_lease(suppress_lease=False)
            lease_mod.execute_artifact_with_lease(tmp_path, "a2a3", 0, dfx=DfxOptions(), validate=False)
            ref1 = weakref.ref(mgr._live_callables[0])
            lease_mod.finish_item_worker_lease()
            recon_mock.reset_mock()
            run_mock.reset_mock()
            gc.collect()
            assert ref1() is not None
            assert len(impls) == 1 and impls[0].state == {"inits": 1, "closes": 0, "runs": 1}

            lease_mod.prepare_item_worker_lease(suppress_lease=False)
            lease_mod.execute_artifact_with_lease(tmp_path, "a2a3", 0, dfx=DfxOptions(), validate=False)
            lease_mod.finish_item_worker_lease()
            assert len(impls) == 1 and impls[0].state == {"inits": 1, "closes": 0, "runs": 2}
            assert seen_active[0] is seen_active[1]

            # 2) Item 3 hits max_dispatches=2 -> rotates at item boundary and releases old callables.
            lease_mod.prepare_item_worker_lease(suppress_lease=False)
            recon_mock.reset_mock()
            run_mock.reset_mock()
            gc.collect()
            assert impls[0].state["closes"] == 1 and mgr.rotation_count == 1
            assert ref1() is None, "rotation must release retained callables after worker close"
            lease_mod.execute_artifact_with_lease(tmp_path, "a2a3", 0, dfx=DfxOptions(), validate=False)
            lease_mod.finish_item_worker_lease()
            assert len(impls) == 2 and impls[1].state["inits"] == 1

            # 3) A prefetch artifact uses the existing device workspace.
            next_sdma = True
            lease_mod.execute_artifact_with_lease(tmp_path, "a2a3", 0, dfx=DfxOptions(), validate=False)
            assert len(impls) == 2 and impls[1].state == {"inits": 1, "closes": 0, "runs": 2}
            assert "enable_sdma" not in impls[1].kwargs

            # 4) Runtime switch rotates cleanly on the same card.
            next_runtime = "host_build_graph"
            next_sdma = False
            lease_mod.execute_artifact_with_lease(tmp_path, "a2a3", 0, dfx=DfxOptions(), validate=False)
            assert len(impls) == 3 and impls[1].state["closes"] == 1
            assert impls[2].kwargs["runtime"] == "host_build_graph"

            # 5) Execution failure immediately evicts the poisoned worker and pops _ACTIVE_WORKERS.
            should_fail = True
            with pytest.raises(RuntimeError, match="507901"):
                lease_mod.execute_artifact_with_lease(tmp_path, "a2a3", 0, dfx=DfxOptions(), validate=False)
            should_fail = False
            assert mgr.active_worker is None and impls[2].state["closes"] == 1
            assert (
                ChipWorker.current(
                    level=2,
                    platform="a2a3",
                    device_id=0,
                    runtime="host_build_graph",
                )
                is None
            )

            # 6) Suppressed items (non-runner / multi_card / DFX) evict before item setup.
            lease_mod.execute_artifact_with_lease(tmp_path, "a2a3", 0, dfx=DfxOptions(), validate=False)
            assert len(impls) == 4 and mgr.active_worker is not None
            lease_mod.prepare_item_worker_lease(suppress_lease=True)
            assert mgr.active_worker is None and impls[3].state["closes"] == 1
            assert (
                ChipWorker.current(
                    level=2,
                    platform="a2a3",
                    device_id=0,
                    runtime="host_build_graph",
                )
                is None
            )
            lease_mod.finish_item_worker_lease()

            # 7) Inline golden execution (execute_golden_case_with_lease) reuses the leased ChipWorker too.
            inline_active: list[ChipWorker | None] = []

            def fake_golden_case(_wd, _gp, cc, rt, plat, dev, *, dfx, enable_sdma, validate, actual_out_dir):
                del _wd, _gp, validate, actual_out_dir
                if dfx.any():
                    inline_active.append(None)
                    return
                active = ChipWorker.current(
                    level=2,
                    platform=plat,
                    device_id=dev,
                    runtime=rt,
                    require_sdma=enable_sdma,
                )
                assert active is not None
                inline_active.append(active)
                active._run_chip(cc, MagicMock(), MagicMock())

            with (
                patch.object(lease_mod, "_execute_golden_case", fake_golden_case),
                patch.object(lease_mod, "_ORIG_EXECUTE_GOLDEN_CASE", fake_golden_case),
            ):
                lease_mod.prepare_item_worker_lease(suppress_lease=False)
                lease_mod.execute_golden_case_with_lease(
                    fake_golden_case,
                    tmp_path,
                    tmp_path / "golden.py",
                    _BoxedCallable(),
                    "tensormap_and_ringbuffer",
                    "a5",
                    0,
                )
                lease_mod.finish_item_worker_lease()
                lease_mod.prepare_item_worker_lease(suppress_lease=False)
                lease_mod.execute_golden_case_with_lease(
                    fake_golden_case,
                    tmp_path,
                    tmp_path / "golden.py",
                    _BoxedCallable(),
                    "tensormap_and_ringbuffer",
                    "a5",
                    0,
                )
                lease_mod.finish_item_worker_lease()
                assert len(inline_active) == 2 and inline_active[0] is inline_active[1]
                assert len(impls) == 5 and impls[4].state == {"inits": 1, "closes": 0, "runs": 2}


def test_vpto_onboard_device_reconciliation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Standalone VPTO onboard runs reconcile ``--device``, ``TASK_DEVICE``, and ``PYPTO_VPTO_DEVICE_ID``."""
    import importlib.util  # noqa: PLC0415

    vpto_conftest_path = Path(__file__).resolve().parents[2] / "st" / "runtime" / "vpto" / "conftest.py"
    spec = importlib.util.spec_from_file_location("_vpto_conftest_test", vpto_conftest_path)
    assert spec is not None and spec.loader is not None
    vpto_conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vpto_conftest)

    def _make_config(*, cli_args: tuple[str, ...] = (), device: str = "0", device_workers: int | None = None):
        opt = SimpleNamespace(device=device, device_workers=device_workers)
        opts = {"--device": device, "--device-workers": device_workers}

        def _getoption(name: str, default=None):
            if name == "--device":
                return opt.device
            return opts.get(name, default)

        return SimpleNamespace(
            option=opt,
            invocation_params=SimpleNamespace(args=cli_args),
            getoption=_getoption,
        )

    # 1. PYPTO_VPTO_DEVICE_ID=3 without explicit --device updates config.option.device to "3".
    monkeypatch.setenv("PYPTO_VPTO_DEVICE_ID", "3")
    monkeypatch.delenv("TASK_DEVICE", raising=False)
    cfg = _make_config()
    assert vpto_conftest._reconcile_vpto_onboard_device(cfg) == 3
    assert cfg.option.device == "3"

    # 2. Explicit --device=5 without PYPTO_VPTO_DEVICE_ID selects card 5 without KeyError.
    monkeypatch.delenv("PYPTO_VPTO_DEVICE_ID", raising=False)
    cfg_cli = _make_config(cli_args=("--device=5",), device="5")
    assert vpto_conftest._reconcile_vpto_onboard_device(cfg_cli) == 5
    assert cfg_cli.option.device == "5"

    # 3. TASK_DEVICE=6 without --device or PYPTO_VPTO_DEVICE_ID syncs config.option.device to "6".
    monkeypatch.setenv("TASK_DEVICE", "6")
    cfg_task = _make_config()
    assert vpto_conftest._reconcile_vpto_onboard_device(cfg_task) == 6
    assert cfg_task.option.device == "6"

    # 4. Conflicting explicit --device=2 and PYPTO_VPTO_DEVICE_ID=3 fails fast with UsageError.
    monkeypatch.setenv("PYPTO_VPTO_DEVICE_ID", "3")
    cfg_conflict = _make_config(cli_args=("--device", "2"), device="2")
    with pytest.raises(pytest.UsageError, match="Conflicting VPTO device selection"):
        vpto_conftest._reconcile_vpto_onboard_device(cfg_conflict)

    # 5. --device-workers worker preserves its assigned slice even if PYPTO_VPTO_DEVICE_ID differs.
    cfg_worker = _make_config(device="7", device_workers=4)
    assert vpto_conftest._reconcile_vpto_onboard_device(cfg_worker) == 7


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
