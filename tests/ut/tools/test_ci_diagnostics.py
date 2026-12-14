# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for CI root-cause error clustering, 5-category classification, and warning deduplication."""

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

ROOT = Path(__file__).resolve().parents[3]

if TYPE_CHECKING:
    from tests.ci.diagnostics import (
        DiagnosticCategory,
        DiagnosticsReport,
        classify_command_failure,
        classify_error_category,
        extract_source_location,
        format_github_annotations,
        format_job_digest,
    )
else:
    _SPEC = importlib.util.spec_from_file_location(
        "_test_ci_diagnostics_mod", ROOT / "tests/ci/diagnostics.py"
    )
    assert _SPEC is not None and _SPEC.loader is not None
    _MOD = importlib.util.module_from_spec(_SPEC)
    sys.modules[_SPEC.name] = _MOD
    _SPEC.loader.exec_module(_MOD)
    DiagnosticCategory = _MOD.DiagnosticCategory
    DiagnosticsReport = _MOD.DiagnosticsReport
    classify_command_failure = _MOD.classify_command_failure
    classify_error_category = _MOD.classify_error_category
    extract_source_location = _MOD.extract_source_location
    format_github_annotations = _MOD.format_github_annotations
    format_job_digest = _MOD.format_job_digest


def test_eighty_parametrized_failures_collapse_into_one_root_cause_cluster() -> None:
    report = DiagnosticsReport(suite="st-a2a3-shard-b")
    for idx in range(80):
        tb = (
            f"tests/st/runtime/ops/test_add.py:42: in test_add[case_{idx}]\n"
            f"    work=/tmp/pypto_test_run_{idx}/kernel_{idx}.cpp ptr=0x7f00{idx:04x} pid={1000 + idx}\n"
            f"E   AssertionError: Golden mismatch in test_add[case_{idx}] at /tmp/out_{idx}.bin"
        )
        report.record_failure(f"tests/st/runtime/ops/test_add.py::test_add[case_{idx}]", tb)
    report.record_failure(
        "tests/st/runtime/ops/test_mul.py::test_mul",
        "tests/st/runtime/ops/test_mul.py:19: in test_mul\nE   InternalError: PassManager invariant failed",
    )
    assert report.total_failures == 81 and len(report.clusters) == 2
    by_cat = {c.category: c for c in report.clusters}
    assert by_cat[DiagnosticCategory.ASSERTION].count == 80 and by_cat[DiagnosticCategory.COMPILE].count == 1
    assert by_cat[DiagnosticCategory.ASSERTION].source_location == "tests/st/runtime/ops/test_add.py:42"
    digest = format_job_digest(report)
    assert len(digest.splitlines()) < 50 and "(x80)" in digest
    assert "::error file=tests/st/runtime/ops/test_add.py,line=42," in format_github_annotations(report)


def test_five_category_classification_warnings_and_linear_normalization() -> None:
    assert classify_error_category("aclrtSynchronizeStream failed: 507018") is DiagnosticCategory.INFRA
    assert classify_error_category("Incore: compiler timed out after 900 seconds") == "infra"
    assert classify_error_category("PYPTO_EXEC_RESULT=INFRA") == "infra"
    assert classify_error_category("artifact reconstruction/setup failed (infra): missing bin") == "infra"
    assert classify_error_category("Borrowed-card queue wait timed out (task-submit --timeout)") == "infra"
    assert (
        classify_error_category("Execution killed by task-submit watchdog (--max-time exceeded)") == "infra"
    )
    assert classify_error_category("killed by watchdog", exit_code=137) == "infra"
    assert classify_error_category("RuntimeError: compilation failed with exit code -9:") == "infra"
    assert classify_error_category("RuntimeError: compilation failed with exit code -15:") == "infra"
    assert classify_error_category("ptoas exited with status 1: invalid operand") == "compile"
    assert classify_error_category("g++: error: unrecognized command-line option") == "compile"
    assert classify_error_category("clang++-18: fatal error: missing.h: No such file") == "compile"
    assert classify_error_category("<stdin>:1:21: error: 'unknown_symbol' was not declared") == "compile"
    stdin_rep = classify_command_failure(
        "build", ["g++", "-x", "c++", "-"], 1, "<stdin>:1:21: error: 'unknown_symbol' was not declared"
    )
    assert stdin_rep.clusters[0].category == "compile"
    assert classify_error_category("Child crashed with SIGSEGV", exit_code=139) == "runtime_crash"
    assert classify_error_category("AssertionError: Max abs diff 0.25 exceeds rtol=1e-3") == "assertion"
    source_excerpt_tb = (
        "def test_marker():\n    marker = 'aclrtSetDevice'\n>   assert False, 'different result'\n"
        "E   AssertionError: different result\ntests/ut/test_m.py:4: AssertionError"
    )
    assert classify_error_category(source_excerpt_tb) == "assertion"
    genuine_infra_tb = (
        "def test_dev():\n>   init_dev()\nE   RuntimeError: aclrtSetDevice(0) failed: 507033\n"
        "tests/st/test_d.py:4: RuntimeError"
    )
    assert classify_error_category(genuine_infra_tb) == "infra"
    timeout_rep = classify_command_failure("st-a2a3", ["pytest"], 124, "timed out", timed_out=True)
    assert timeout_rep.clusters[0].category == "infra"
    non_timeout_rep = classify_command_failure(
        "st-a2a3", ["task-submit", "--timeout", "3600", "--run", "pytest"], 1, "AssertionError: mismatch"
    )
    assert non_timeout_rep.clusters[0].category == "assertion"
    assert extract_source_location("\x1b[1;31mtests/ut/test_a.py:42:\x1b[0m error") == "tests/ut/test_a.py:42"
    assert extract_source_location("\x1b[01m\x1b[Ksrc/foo.cpp:17:5: error: bad") == "src/foo.cpp:17"

    compile_rep = DiagnosticsReport(suite="st-compile")
    wrapper_prefix = "python/pypto/runtime/kernel_compiler.py:142: in _run\nE   RuntimeError: " + (
        "g++ compilation failed with exit code 1 " + ("-" * 160) + ":"
    )
    compile_rep.record_failure(
        "tests/st/test_k.py::test_a",
        f"{wrapper_prefix}\nE   /tmp/pypto_test_1/k.cpp:17:5: error: 'foo' was not declared in this scope",
    )
    compile_rep.record_failure(
        "tests/st/test_k.py::test_b",
        f"{wrapper_prefix}\n"
        "E   /tmp/pypto_test_2/k.cpp:24:9: error: invalid conversion from 'int*' to 'float*'",
    )
    assert len(compile_rep.clusters) == 2 and all(c.category == "compile" for c in compile_rep.clusters)

    shared_compile = DiagnosticsReport(suite="st-shared-compile")
    for fn in ("test_a", "test_b"):
        shared_compile.record_failure(
            f"tests/st/test_k.py::{fn}",
            f"tests/st/test_k.py:10: in {fn}\npython/pypto/helper.py:55: in build\n"
            "E   RuntimeError: Compilation failed",
        )
    assert len(shared_compile.clusters) == 1 and shared_compile.clusters[0].count == 2

    case_rep = DiagnosticsReport(suite="st-cases")
    for idx in range(3):
        case_rep.record_failure(
            f"tests/st/test_op.py::test_op[case_{idx}]",
            f"tests/st/harness/st.py:276: in assert_passed\n"
            f"E   AssertionError: case_{idx} failed: aclrtSetDevice(0) failed: 507018",
        )
    assert len(case_rep.clusters) == 1 and case_rep.clusters[0].category == "infra"
    for idx in (0, 1, 5, 8):
        case_rep.record_failure(
            f"tests/st/test_op.py::test_num[{idx}]",
            "tests/st/test_op.py:20: in test_num\nE   RuntimeError: aclrtSetDevice(0) failed: 507018",
        )
    assert len(case_rep.clusters) == 2

    report = DiagnosticsReport(suite="ut-host")
    for idx in range(3):
        report.record_warning("DeprecationWarning", "python/pypto/runner.py", 148, f"old in /tmp/r_{idx}")
    report.record_warning("UserWarning", "/opt/torch_npu/utils/collect_env.py", 33, "owner mismatch")
    assert report.filtered_warning_count == 1 and len(report.warnings) == 1 and report.warnings[0].count == 3

    start = time.monotonic()
    report.record_failure("tests/ut/test_long.py::test_long", "RuntimeError: " + ("x" * 40000))
    report.record_failure("tests/ut/test_unclosed.py::test_u", "RuntimeError: " + ("test_x[" * 20000))
    report.record_failure("tests/ut/test_ws.py::test_ws", "RuntimeError: process" + (" " * 16000) + "failed")
    assert (time.monotonic() - start) < 5.0


def test_pytest_progress_plugin_exports_clustered_diagnostics_and_teardown_errors(tmp_path: Path) -> None:
    sample_test = tmp_path / "test_sample.py"
    sample_test.write_text(
        "import pytest, warnings\n\n"
        "@pytest.fixture\n"
        "def broken_teardown():\n"
        "    yield\n"
        "    raise RuntimeError('cleanup exploded')\n\n"
        "def test_fail_and_teardown_error(broken_teardown):\n"
        "    warnings.warn('deprecated path /tmp/run_1', DeprecationWarning)\n"
        "    assert 2 == 3, 'call mismatch'\n",
        encoding="utf-8",
    )
    diag_path = tmp_path / "diagnostics.json"
    shadow_pkg = tmp_path / "shadow_pkg"
    (shadow_pkg / "tests").mkdir(parents=True)
    (shadow_pkg / "tests" / "__init__.py").write_text("", encoding="utf-8")
    env = os.environ.copy()
    scripts_path = f"{shadow_pkg}:{ROOT / '.github' / 'scripts'}"
    env["PYTHONPATH"] = f"{scripts_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else scripts_path

    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(sample_test),
            f"--confcutdir={tmp_path}",
            "-o",
            "addopts=",
            "-p",
            "pytest_ci_progress",
            f"--ci-diagnostics-json={diag_path}",
            "--ci-suite-name=sample-suite",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 1
    assert "=== CI Job Diagnostic Digest [sample-suite] ===" in res.stdout
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag["total_failures"] == 2 and diag["root_cause_count"] == 2
    assert diag["unique_warning_count"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
