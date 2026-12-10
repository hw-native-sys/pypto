# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit and end-to-end tests for the grouped CI progress pytest plugin."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.ut import _ci_progress as plugin_mod

ROOT = Path(__file__).resolve().parents[3]


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _RecordingReporter:
    def __init__(self, encoding: str = "utf-8") -> None:
        self.lines: list[str] = []
        self.seps: list[str] = []
        self._tw = SimpleNamespace(_file=SimpleNamespace(encoding=encoding))

    def ensure_newline(self) -> None:
        pass

    def write_line(self, line: str, **kwargs: Any) -> None:
        self.lines.append(line)

    def write_sep(self, sep: str, title: str | None = None, **kwargs: Any) -> None:
        self.seps.append(title or "")
        self.lines.append(f"=== {title} ===" if title else sep * 10)

    def flush(self) -> None:
        pass


def _make_report(
    nodeid: str,
    when: str,
    outcome: str,
    *,
    wasxfail: str | None = None,
) -> Any:
    rep = SimpleNamespace(
        nodeid=nodeid,
        when=when,
        passed=outcome == "passed",
        failed=outcome == "failed",
        skipped=outcome == "skipped",
    )
    if wasxfail is not None:
        rep.wasxfail = wasxfail
    return rep


def _make_plugin(
    *,
    heartbeat: float = 20.0,
    encoding: str = "utf-8",
) -> tuple[plugin_mod._CIGroupedProgressPlugin, _RecordingReporter, _FakeClock]:
    reporter = _RecordingReporter(encoding=encoding)
    clock = _FakeClock()
    config: Any = SimpleNamespace(
        getoption=lambda name, default=None: heartbeat if name == "--ci-progress-heartbeat" else default,
        pluginmanager=SimpleNamespace(
            getplugin=lambda name: reporter if name == "terminalreporter" else None,
        ),
    )
    plugin = plugin_mod._CIGroupedProgressPlugin(config, clock=clock, heartbeat_interval=heartbeat)
    return plugin, reporter, clock


@pytest.mark.parametrize(
    ("nodeid", "expected"),
    [
        ("tests/ut/core/test_error.py::test_a", "ut/core"),
        ("tests/ut/ir/transforms/test_fuse.py::TestA::test_b", "ut/ir"),
        ("tests/ut/test_top.py::test_root", "ut"),
        ("tests/lint/test_dev_container_scripts.py::test_x", "lint"),
        ("tests/st/runtime/ops/test_matmul.py::test_m", "st/runtime/ops"),
        ("tests/st/runtime/cross_core/deep/test_cc.py::test_c", "st/runtime/cross_core"),
        ("tests/st/distributed/test_dist.py::test_d", "st/distributed"),
        ("tests/st/test_smoke.py::test_s", "st"),
        ("tests/docs/test_examples.py::test_e", "docs"),
        ("pkg/sub/test_other.py::test_o", "pkg"),
        ("test_bare.py::test_b", "."),
        (r"tests\ut\jit\test_win.py::test_w", "ut/jit"),
    ],
)
def test_group_for_nodeid(nodeid: str, expected: str) -> None:
    assert plugin_mod.group_for_nodeid(nodeid) == expected


def test_format_progress_bar_and_ascii_fallback() -> None:
    assert plugin_mod.format_progress_bar(0, 10, width=10) == "[░░░░░░░░░░]"
    assert plugin_mod.format_progress_bar(5, 10, width=10) == "[█████░░░░░]"
    assert plugin_mod.format_progress_bar(10, 10, width=10) == "[██████████]"
    assert plugin_mod.format_progress_bar(12, 10, width=10) == "[██████████]"
    assert plugin_mod.format_progress_bar(5, 10, width=10, filled="#", empty="-") == "[#####-----]"

    assert plugin_mod._select_bar_chars(SimpleNamespace(encoding="utf-8")) == ("\u2588", "\u2591")
    assert plugin_mod._select_bar_chars(SimpleNamespace(encoding="ascii")) == ("#", "-")


def test_format_counts_and_heartbeat_truncation() -> None:
    assert plugin_mod.format_counts(10, 0, 0, 2) == "pass=10 fail=0 skip=2"
    assert (
        plugin_mod.format_counts(8, 1, 2, 1, xfailed=3, xpassed=1)
        == "pass=8 fail=1 err=2 skip=1 xfail=3 xpass=1"
    )
    line = plugin_mod.format_heartbeat_line(
        45,
        100,
        "pass=45 fail=0 skip=0",
        ["ut/f", "ut/a", "ut/b", "ut/c", "ut/d", "ut/e", "ut/g"],
        40.1,
    )
    assert "[progress] 45/100 ( 45%)" in line
    assert "active=ut/a,ut/b,ut/c,ut/d,ut/e,+2" in line
    assert "(40.1s)" in line


def test_plugin_file_has_zero_pypto_imports() -> None:
    tree = ast.parse((ROOT / "tests/ut/_ci_progress.py").read_text())
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(name == "pypto" or name.startswith("pypto.") for name in imported), imported


def test_xdist_collection_records_totals_once() -> None:
    plugin, _, _ = _make_plugin()
    ids = [
        "tests/ut/core/test_a.py::test_1",
        "tests/ut/core/test_a.py::test_2",
        "tests/lint/test_b.py::test_1",
    ]
    for worker_idx in range(4):
        plugin.pytest_xdist_node_collection_finished(SimpleNamespace(id=worker_idx), ids)
    assert plugin._total_items == 3
    assert plugin._groups["ut/core"].total == 2
    assert plugin._groups["lint"].total == 1


def test_deduplication_and_realtime_failure_emission() -> None:
    plugin, reporter, clock = _make_plugin(heartbeat=20.0)
    ids = [
        "tests/ut/jit/test_a.py::test_pass",
        "tests/ut/jit/test_a.py::test_fail_and_teardown_err",
        "tests/ut/jit/test_a.py::test_pass_and_teardown_err",
        "tests/ut/jit/test_a.py::test_setup_err",
        "tests/ut/jit/test_a.py::test_skip",
        "tests/ut/jit/test_a.py::test_xfail",
        "tests/ut/jit/test_a.py::test_xpass",
    ]
    plugin.pytest_xdist_node_collection_finished(SimpleNamespace(), ids)

    # 1. Normal pass
    plugin.pytest_runtest_logreport(_make_report(ids[0], "setup", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[0], "call", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[0], "teardown", "passed"))

    # 2. Fail in call + error in teardown -> both real-time lines, done counts once
    plugin.pytest_runtest_logreport(_make_report(ids[1], "setup", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[1], "call", "failed"))
    plugin.pytest_runtest_logreport(_make_report(ids[1], "teardown", "failed"))

    # 3. Pass in call + error in teardown -> upgraded from pass to error, done counts once
    plugin.pytest_runtest_logreport(_make_report(ids[2], "setup", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[2], "call", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[2], "teardown", "failed"))

    # 4. Setup error -> skips call, runs teardown
    plugin.pytest_runtest_logreport(_make_report(ids[3], "setup", "failed"))
    plugin.pytest_runtest_logreport(_make_report(ids[3], "teardown", "passed"))

    # 5. Setup skip -> skips call, runs teardown
    plugin.pytest_runtest_logreport(_make_report(ids[4], "setup", "skipped"))
    plugin.pytest_runtest_logreport(_make_report(ids[4], "teardown", "passed"))

    # 6. Xfail
    plugin.pytest_runtest_logreport(_make_report(ids[5], "setup", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[5], "call", "skipped", wasxfail="known"))
    plugin.pytest_runtest_logreport(_make_report(ids[5], "teardown", "passed"))

    # 7. Xpass
    clock.advance(2.5)
    plugin.pytest_runtest_logreport(_make_report(ids[6], "setup", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[6], "call", "passed", wasxfail="known"))
    plugin.pytest_runtest_logreport(_make_report(ids[6], "teardown", "passed"))

    group = plugin._groups["ut/jit"]
    assert group.done_count() == 7
    assert group.counts() == (1, 1, 2, 1, 1, 1)

    assert f"FAILED [ut/jit] {ids[1]}" in reporter.lines
    assert f"ERROR  [ut/jit] {ids[1]} (teardown)" in reporter.lines
    assert f"ERROR  [ut/jit] {ids[2]} (teardown)" in reporter.lines
    assert f"ERROR  [ut/jit] {ids[3]} (setup)" in reporter.lines

    group_lines = [line for line in reporter.lines if line.startswith("[group] ")]
    assert len(group_lines) == 1
    assert "ut/jit" in group_lines[0]
    assert "100%" in group_lines[0]
    assert "(   7/   7)" in group_lines[0]
    assert "pass=1 fail=1 err=2 skip=1 xfail=1 xpass=1" in group_lines[0]
    assert "(2.5s)" in group_lines[0]


def test_heartbeat_emitted_when_no_group_completes() -> None:
    plugin, reporter, clock = _make_plugin(heartbeat=20.0)
    ids = [
        "tests/ut/slow/test_s.py::test_1",
        "tests/ut/slow/test_s.py::test_2",
        "tests/ut/slow/test_s.py::test_3",
    ]
    plugin.pytest_xdist_node_collection_finished(SimpleNamespace(), ids)

    plugin.pytest_runtest_logreport(_make_report(ids[0], "setup", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[0], "call", "passed"))
    clock.advance(5.0)
    plugin.pytest_runtest_logreport(_make_report(ids[0], "teardown", "passed"))
    assert not any(line.startswith("[progress] ") for line in reporter.lines)

    plugin.pytest_runtest_logreport(_make_report(ids[1], "setup", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[1], "call", "passed"))
    clock.advance(20.0)
    plugin.pytest_runtest_logreport(_make_report(ids[1], "teardown", "passed"))
    heartbeats = [line for line in reporter.lines if line.startswith("[progress] ")]
    assert len(heartbeats) == 1
    assert "2/3 ( 66%)" in heartbeats[0]
    assert "active=ut/slow" in heartbeats[0]


def test_forked_or_xdist_crash_report_with_unknown_when() -> None:
    plugin, reporter, clock = _make_plugin(heartbeat=20.0)
    ids = [
        "tests/st/runtime/ops/test_sim.py::test_ok",
        "tests/st/runtime/ops/test_sim.py::test_segfault",
    ]
    plugin.pytest_xdist_node_collection_finished(SimpleNamespace(), ids)

    plugin.pytest_runtest_logreport(_make_report(ids[0], "setup", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[0], "call", "passed"))
    plugin.pytest_runtest_logreport(_make_report(ids[0], "teardown", "passed"))

    clock.advance(1.2)
    # pytest-forked and pytest-xdist emit a single TestReport with when="???" on child crash.
    plugin.pytest_runtest_logreport(_make_report(ids[1], "???", "failed"))

    group = plugin._groups["st/runtime/ops"]
    assert group.done_count() == 2
    assert group.counts() == (1, 1, 0, 0, 0, 0)
    assert f"FAILED [st/runtime/ops] {ids[1]} (???)" in reporter.lines
    assert any(
        line.startswith("[group] st/runtime/ops") and "(   2/   2)  pass=1 fail=1 skip=0" in line
        for line in reporter.lines
    )


def _write_synthetic_suite(base: Path) -> None:
    (base / "pyproject.toml").write_text("[tool.pytest.ini_options]\ntestpaths = ['tests']\n")
    alpha = base / "tests/ut/alpha/test_alpha.py"
    alpha.parent.mkdir(parents=True)
    alpha.write_text(
        "import pytest\n\n"
        "def test_ok_1():\n"
        "    assert 1 + 1 == 2\n\n"
        "def test_ok_2():\n"
        "    assert True\n\n"
        "@pytest.mark.skip(reason='intentional skip')\n"
        "def test_skipped():\n"
        "    assert False\n"
    )
    beta = base / "tests/ut/beta/test_beta.py"
    beta.parent.mkdir(parents=True)
    beta.write_text(
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def bad_setup():\n"
        "    raise RuntimeError('boom-setup')\n\n"
        "def test_failing():\n"
        "    assert 2 + 2 == 5\n\n"
        "def test_setup_error(bad_setup):\n"
        "    assert True\n"
    )
    lint = base / "tests/lint/test_lint_ok.py"
    lint.parent.mkdir(parents=True)
    lint.write_text("def test_lint_pass():\n    assert 'ok'.isalpha()\n")


def _run_pytest_subprocess(cwd: Path, extra_args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "pytest", *extra_args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_disabled_by_default_is_noop(tmp_path: Path) -> None:
    _write_synthetic_suite(tmp_path)
    result = _run_pytest_subprocess(
        tmp_path,
        ["tests/ut/alpha", "-p", "tests.ut._ci_progress"],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[group]" not in result.stdout
    assert "grouped test progress summary" not in result.stdout
    assert "2 passed, 1 skipped" in result.stdout


@pytest.mark.parametrize("xdist_args", [[], ["-n", "2"]])
def test_end_to_end_grouped_progress_single_and_xdist(tmp_path: Path, xdist_args: list[str]) -> None:
    _write_synthetic_suite(tmp_path)
    result = _run_pytest_subprocess(
        tmp_path,
        [
            "tests/ut",
            "tests/lint",
            *xdist_args,
            "-p",
            "tests.ut._ci_progress",
            "--ci-grouped-progress",
            "--tb=short",
            "-rfE",
        ],
    )
    stdout = result.stdout
    assert result.returncode == 1, stdout + result.stderr
    assert "\r" not in stdout

    # Real-time failure/error emission
    assert "FAILED [ut/beta] tests/ut/beta/test_beta.py::test_failing" in stdout
    assert "ERROR  [ut/beta] tests/ut/beta/test_beta.py::test_setup_error (setup)" in stdout

    # Group completion lines with accurate (not worker-multiplied) totals
    assert "[group] lint" in stdout
    assert "[group] ut/alpha" in stdout
    assert "[group] ut/beta" in stdout
    assert "(   3/   3)  pass=2 fail=0 skip=1" in stdout
    assert "(   2/   2)  pass=0 fail=1 err=1 skip=0" in stdout
    assert "(   1/   1)  pass=1 fail=0 skip=0" in stdout

    # Per-test PASSED/SKIPPED output suppressed
    assert "PASSED" not in stdout
    assert "SKIPPED" not in stdout

    # Summary table appears before ERRORS / FAILURES tracebacks and short test summary info
    summary_idx = stdout.index("grouped test progress summary")
    errors_idx = stdout.index("= ERRORS =")
    failures_idx = stdout.index("= FAILURES =")
    short_idx = stdout.index("= short test summary info =")
    assert summary_idx < errors_idx < failures_idx < short_idx

    # Failure tracebacks and short summary words remain intact
    assert "boom-setup" in stdout
    assert "assert (2 + 2) == 5" in stdout or "assert 2 + 2 == 5" in stdout
    assert "FAILED tests/ut/beta/test_beta.py::test_failing" in stdout[short_idx:]
    assert "ERROR tests/ut/beta/test_beta.py::test_setup_error" in stdout[short_idx:]
    assert "1 failed, 3 passed, 1 skipped, 1 error" in stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
