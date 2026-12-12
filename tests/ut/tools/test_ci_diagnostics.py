# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for CI error clustering, 5-category classification, and coverage aggregation."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.ci import aggregate_test_coverage  # noqa: E402
from tests.ci.diagnostics import (  # noqa: E402
    DiagnosticsReport,
    classify_error_category,
    format_github_annotations,
    format_job_digest,
)


def test_eighty_parametrized_failures_collapse_into_one_root_cause_cluster() -> None:
    report = DiagnosticsReport(suite="st-a2a3-shard-b")
    for idx in range(80):
        tb = (
            f"tests/st/runtime/ops/test_add.py:42: in test_add[case_{idx}]\n"
            f"    work=/tmp/pypto_test_run_{idx}/kernel_{idx}.cpp ptr=0x7f00{idx:04x} pid={1000 + idx}\n"
            f"E   AssertionError: Golden mismatch in test_add[case_{idx}] "
            f"at /tmp/out_{idx}.bin (0xdead{idx:04x})"
        )
        report.record_failure(f"tests/st/runtime/ops/test_add.py::test_add[case_{idx}]", tb)

    report.record_failure(
        "tests/st/runtime/ops/test_mul.py::test_mul",
        "tests/st/runtime/ops/test_mul.py:19: in test_mul\nE   InternalError: PassManager invariant failed",
    )

    assert report.total_failures == 81
    assert len(report.clusters) == 2
    by_cat = {c.category: c for c in report.clusters}
    assert by_cat["assertion"].count == 80
    assert by_cat["assertion"].source_location == "tests/st/runtime/ops/test_add.py:42"
    assert by_cat["compile"].count == 1

    digest = format_job_digest(report)
    assert len(digest.splitlines()) < 50
    assert "(x80)" in digest and "[assertion]" in digest and "[compile]" in digest

    annotations = format_github_annotations(report)
    assert "::error file=tests/st/runtime/ops/test_add.py,line=42," in annotations


def test_five_category_classification_and_warning_deduplication() -> None:
    assert classify_error_category("aclrtSynchronizeStream failed: 507018") == "infra"
    assert classify_error_category("halMemCtl failed with EACCES") == "infra"
    assert classify_error_category("killed by watchdog", exit_code=137) == "infra"
    assert classify_error_category("ptoas exited with status 1: invalid operand") == "compile"
    assert classify_error_category("ParserTypeError: incompatible tile shapes") == "compile"
    assert classify_error_category("Child crashed with SIGSEGV", exit_code=139) == "runtime_crash"
    assert classify_error_category("WorkerController node down: Not properly terminated") == "runtime_crash"
    assert (
        classify_error_category("AssertionError: Max abs diff 0.25 exceeds rtol=1e-3, atol=1e-4")
        == "assertion"
    )

    report = DiagnosticsReport(suite="ut-host")
    for idx in range(5):
        report.record_warning(
            "DeprecationWarning",
            "python/pypto/runtime/runner.py",
            148,
            f"--enable-l2-swimlane deprecated in /tmp/run_{idx} (0x123{idx})",
        )
    report.record_warning("UserWarning", "/opt/torch_npu/utils/collect_env.py", 33, "owner mismatch")
    report.record_warning("UserWarning", "/opt/torch_npu/utils/_path_manager.py", 80, "permission mismatch")
    report.record_warning("RuntimeWarning", "driver.py", 12, "Can't get ascend_hal device count")

    assert report.filtered_warning_count == 3
    assert len(report.warnings) == 1
    assert report.warnings[0].count == 5
    assert report.warnings[0].to_dict()["category"] == "warning"


def test_pytest_plugin_and_aggregator_reconcile_declared_vs_runtime_skips(tmp_path: Path) -> None:
    sample_test = tmp_path / "test_sample.py"
    sample_test.write_text(
        "import warnings\nimport pytest\n\n"
        "def test_pass():\n"
        "    warnings.warn('deprecated knob', DeprecationWarning)\n"
        "    assert 1 + 1 == 2\n\n"
        "@pytest.mark.skip(reason='declared hardware limitation')\n"
        "def test_declared_skip():\n    pass\n\n"
        "def test_undeclared_body_skip():\n"
        "    pytest.skip('imperative body skip without marker')\n\n"
        "def test_fail():\n"
        "    assert 2 == 3, 'expected mismatch'\n",
        encoding="utf-8",
    )
    suite_dir = tmp_path / "reports" / "sample-suite"
    env = os.environ.copy()
    scripts_path = f"{ROOT / '.github' / 'scripts'}:{ROOT}"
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
            f"--junitxml={suite_dir / 'junit.xml'}",
            f"--ci-collected-json={suite_dir / 'collected.json'}",
            f"--ci-diagnostics-json={suite_dir / 'diagnostics.json'}",
            "--ci-suite-name=sample-suite",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 1
    assert "=== CI Job Diagnostic Digest [sample-suite] ===" in res.stdout

    # Warn-first mode (strict_runtime_skips=False) succeeds and surfaces the undeclared skip.
    md, ledger, code_warn = aggregate_test_coverage.aggregate_reports(
        tmp_path / "reports",
        expected_suites=("sample-suite",),
        strict_runtime_skips=False,
    )
    assert code_warn == 0
    assert ledger["totals"] == {
        "suites": 1,
        "collected": 4,
        "executed_pass_xfail": 1,
        "declared_skip": 1,
        "undeclared_runtime_skip": 1,
        "failed": 1,
    }
    assert "### 1. Clustered Error Root-Cause Table" in md
    assert "### 2. Deduplicated Warning Top Table" in md
    assert "### 3. CI Test Coverage & Omission Matrix" in md
    assert "### 4. Undeclared Runtime Skip Warning List" in md
    assert "test_undeclared_body_skip" in md

    # Strict mode rejects undeclared runtime skips; missing expected suite always fails.
    _, _, code_strict = aggregate_test_coverage.aggregate_reports(
        tmp_path / "reports",
        expected_suites=("sample-suite",),
        strict_runtime_skips=True,
    )
    assert code_strict == 1

    md_missing, ledger_missing, code_missing = aggregate_test_coverage.aggregate_reports(
        tmp_path / "reports",
        expected_suites=("sample-suite", "missing-suite"),
        strict_runtime_skips=False,
    )
    assert code_missing == 1
    assert ledger_missing["missing_suites"] == ["missing-suite (report directory missing)"]
    assert "missing-suite" in md_missing
    assert json.loads((suite_dir / "diagnostics.json").read_text(encoding="utf-8"))["total_failures"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
