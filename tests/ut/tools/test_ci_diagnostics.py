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
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.ci import aggregate_test_coverage, run_pypto_lib_models, run_suite  # noqa: E402
from tests.ci.diagnostics import (  # noqa: E402
    DiagnosticsReport,
    classify_error_category,
    format_github_annotations,
    format_job_digest,
    normalize_text,
    sanitize_xml_text,
)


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
    assert by_cat["assertion"].count == 80 and by_cat["compile"].count == 1
    assert by_cat["assertion"].source_location == "tests/st/runtime/ops/test_add.py:42"
    digest = format_job_digest(report)
    assert len(digest.splitlines()) < 50 and "(x80)" in digest
    assert "::error file=tests/st/runtime/ops/test_add.py,line=42," in format_github_annotations(report)


def test_five_category_classification_warnings_and_linear_normalization(tmp_path: Path) -> None:
    assert classify_error_category("aclrtSynchronizeStream failed: 507018") == "infra"
    assert classify_error_category("killed by watchdog", exit_code=137) == "infra"
    assert classify_error_category("ptoas exited with status 1: invalid operand") == "compile"
    assert classify_error_category("Child crashed with SIGSEGV", exit_code=139) == "runtime_crash"
    assert (
        classify_error_category("AssertionError: Max abs diff 0.25 exceeds rtol=1e-3, atol=1e-4")
        == "assertion"
    )

    report = DiagnosticsReport(suite="ut-host")
    for idx in range(3):
        report.record_warning("DeprecationWarning", "python/pypto/runner.py", 148, f"old in /tmp/r_{idx}")
    report.record_warning("UserWarning", "/opt/torch_npu/utils/collect_env.py", 33, "owner mismatch")
    assert report.filtered_warning_count == 1 and len(report.warnings) == 1 and report.warnings[0].count == 3

    start = time.monotonic()
    assert normalize_text("x" * 30000) == "x" * 30000
    assert (time.monotonic() - start) < 0.2

    assert sanitize_xml_text("\x1b[31mboom\x00\x0c\x1b[0m") == "boom"
    junit_path = tmp_path / "junit.xml"
    run_suite._write_fallback_junit(junit_path, "ut-host", "prepare", "\x1b[31mfatal\x00\x1b[0m", 1.2)
    assert ET.parse(junit_path).getroot().tag == "testsuite"


def test_pytest_plugin_and_aggregator_reconcile_skips_and_teardown_failures(tmp_path: Path) -> None:
    sample_test = tmp_path / "test_sample.py"
    sample_test.write_text(
        "import pytest\n\n"
        "@pytest.mark.parametrize('tag', ['a::b'])\n"
        "@pytest.mark.skip(reason='declared limitation')\n"
        "def test_declared_skip(tag):\n    pass\n\n"
        "@pytest.mark.skipif(False, reason='inactive skipif')\n"
        "def test_inactive_skipif_with_body_skip():\n"
        "    pytest.skip('xfail pending backend support')\n\n"
        "@pytest.fixture\n"
        "def broken_teardown():\n"
        "    yield\n"
        "    raise RuntimeError('cleanup exploded')\n\n"
        "def test_fail_and_teardown_error(broken_teardown):\n"
        "    assert 2 == 3, 'call mismatch'\n",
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
    diag = json.loads((suite_dir / "diagnostics.json").read_text(encoding="utf-8"))
    assert diag["total_failures"] == 2

    _, ledger, code_warn = aggregate_test_coverage.aggregate_reports(
        tmp_path / "reports", expected_suites=("sample-suite",), strict_runtime_skips=False
    )
    assert code_warn == 0
    assert ledger["totals"]["declared_skip"] == 1
    assert ledger["totals"]["undeclared_runtime_skip"] == 1
    _, _, code_strict = aggregate_test_coverage.aggregate_reports(
        tmp_path / "reports", expected_suites=("sample-suite",), strict_runtime_skips=True
    )
    assert code_strict == 1

    # Verify run_pypto_lib_models invalidates prior passing bundles when rerun setup fails.
    model_out = tmp_path / "model-reports"
    model_out.mkdir()
    (model_out / "junit.xml").write_text('<testsuite tests="1" failures="0" errors="0"/>\n', encoding="utf-8")
    (model_out / "diagnostics.json").write_text(
        '{"suite": "pypto-lib-models", "clusters": []}\n', encoding="utf-8"
    )
    rc = run_pypto_lib_models.main(
        ["--pypto-lib-dir", str(tmp_path / "missing-lib"), "--output-dir", str(model_out)]
    )
    assert rc == 1
    _, model_ledger, model_rc = aggregate_test_coverage.aggregate_reports(model_out)
    assert model_rc == 1 and model_ledger["totals"]["failed"] == 1
    assert model_ledger["suites"][0]["coverage_pct"] == 0.0


def test_reconciler_rejects_empty_dirs_missing_items_and_duplicate_masking(tmp_path: Path) -> None:
    empty_md, _, empty_rc = aggregate_test_coverage.aggregate_reports(tmp_path / "empty")
    assert empty_rc == 1 and "0.0%" in empty_md

    sdir = tmp_path / "partial" / "s1"
    sdir.mkdir(parents=True)
    items = [
        {"nodeid": f"tests/ut/test_x.py::test_{i}", "declared_skip": False, "markers": []} for i in range(6)
    ]
    (sdir / "collected.json").write_text(
        json.dumps({"suite": "s1", "total_collected": 6, "items": items}), encoding="utf-8"
    )
    (sdir / "diagnostics.json").write_text('{"suite": "s1", "clusters": []}', encoding="utf-8")

    # 6 collected, 0 executed -> fails integrity gate with 0.0% coverage.
    (sdir / "junit.xml").write_text('<testsuite name="s1" tests="0"/>', encoding="utf-8")
    _, led0, rc0 = aggregate_test_coverage.aggregate_reports(tmp_path / "partial")
    assert rc0 == 1 and led0["totals"]["missing_results"] == 6 and led0["suites"][0]["coverage_pct"] == 0.0

    # 6 collected, 5 executed + 1 duplicate ("test_0" twice, "test_5" missing) -> 83.3% (not 100%) and fails.
    cases_xml = "".join(
        f'<testcase classname="tests.ut.test_x" name="test_{i}"/>' for i in (0, 0, 1, 2, 3, 4)
    )
    (sdir / "junit.xml").write_text(
        f'<testsuite name="s1" tests="6">{cases_xml}</testsuite>', encoding="utf-8"
    )
    _, led_dup, rc_dup = aggregate_test_coverage.aggregate_reports(tmp_path / "partial")
    assert rc_dup == 1
    assert led_dup["totals"]["executed_pass_xfail"] == 5
    assert led_dup["totals"]["duplicate_results"] == 1 and led_dup["totals"]["missing_results"] == 1
    assert led_dup["suites"][0]["coverage_pct"] == 83.3
