# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for declarative CI suites, suite drivers, static coverage gate, and closed-loop reconciler."""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.ci import aggregate_test_coverage, run_pypto_lib_models, run_suite  # noqa: E402
from tests.ci.bundle import sanitize_xml_text  # noqa: E402
from tests.ci.suites import SUITES, SuiteSpec  # noqa: E402
from tests.lint import check_ci_suite_coverage as coverage_gate  # noqa: E402


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _synthetic_suites() -> dict[str, SuiteSpec]:
    return {
        "ut-host": SuiteSpec(name="ut-host", tier="pr", platform="host", targets=("tests/ut",)),
        "ut-supp": SuiteSpec(
            name="ut-supp", tier="pr", platform="host", targets=("tests/ut",), is_supplementary=True
        ),
        "st-a2a3": SuiteSpec(name="st-a2a3", tier="pr", platform="a2a3", targets=("tests/st/runtime",)),
        "st-a5": SuiteSpec(
            name="st-a5", tier="pr", platform="a5", targets=("tests/st/runtime/test_scheduled_a5.py",)
        ),
    }


def test_real_repository_passes_ci_suite_coverage_gate() -> None:
    assert coverage_gate.check_suite_coverage(ROOT) == []


def test_coverage_gate_validates_orphans_platform_params_dimensions_and_row_exemptions(
    tmp_path: Path,
) -> None:
    suites = _synthetic_suites()
    _write(tmp_path / "tests/ut/test_ok.py", "def test_ok():\n    assert True\n")
    _write(
        tmp_path / "tests/st/runtime/test_scheduled_a5.py",
        "import pytest\n\n"
        "@pytest.mark.parametrize('mode', ['a', 'b'])\n"
        "@st.cases(pytest.param(1, marks=pytest.mark.platforms('a5')))\n"
        "def test_intersected_dims(mode):\n    pass\n",
    )
    st_a5_only_suites = {k: v for k, v in suites.items() if k != "st-a2a3"}
    assert coverage_gate.check_suite_coverage(tmp_path, suites=st_a5_only_suites, baseline=frozenset()) == []

    param_file = tmp_path / "tests/st/runtime/test_param_plats.py"
    _write(
        param_file,
        "import pytest\n"
        "_A5_PLATFORMS = [pytest.param('a5sim'), pytest.param('a5')]\n"
        "@pytest.mark.parametrize('platform', _A5_PLATFORMS)\n"
        "def test_named_a5(platform):\n    pass\n"
        "_NAMED_CASES = [pytest.param(1, marks=pytest.mark.platforms('a5'))]\n"
        "@pytest.mark.parametrize('case', _NAMED_CASES)\n"
        "def test_named_non_plat_cases(case):\n    pass\n"
        "@pytest.mark.parametrize(argnames='platform', argvalues=['a5'])\n"
        "def test_kw_plat(platform):\n    pass\n"
        "@st.cases(pytest.param(1, marks=pytest.mark.platforms('a5smi')))\n"
        "def test_typo():\n    pass\n"
        "@st.cases(\n"
        "    pytest.param(1, marks=[pytest.mark.platforms('a5'), "
        "pytest.mark.ci_unscheduled(tier='manual', reason='one row')]),\n"
        "    pytest.param(2, marks=pytest.mark.platforms('a5')),\n"
        ")\n"
        "def test_partial_row_exemption():\n    pass\n"
        "@pytest.mark.parametrize('platform', dynamic_platforms())\n"
        "def test_dynamic_plat(platform):\n    pass\n",
    )
    errs = coverage_gate.check_suite_coverage(tmp_path, suites=suites, baseline=frozenset())
    assert any("test_param_plats.py::test_named_a5@a5: unscheduled" in e for e in errs)
    assert any("test_param_plats.py::test_named_non_plat_cases@a5: unscheduled" in e for e in errs)
    assert any("test_param_plats.py::test_kw_plat@a5: unscheduled" in e for e in errs)
    assert any("unknown platform(s) ['a5smi']" in e for e in errs)
    assert any("test_param_plats.py::test_partial_row_exemption@a5: unscheduled" in e for e in errs)
    assert any("unresolvable platform expression 'dynamic_platforms()'" in e for e in errs)
    param_file.unlink()

    dup_suites = {
        **st_a5_only_suites,
        "st-a5-dup": SuiteSpec(name="st-a5-dup", tier="pr", platform="a5", targets=("tests/st",)),
    }
    errs = coverage_gate.check_suite_coverage(tmp_path, suites=dup_suites, baseline=frozenset())
    assert any("duplicate scheduling across 'pr' suites: st-a5, st-a5-dup" in e for e in errs)
    stale = frozenset({"tests/st/runtime/test_scheduled_a5.py::test_intersected_dims@a5"})
    errs = coverage_gate.check_suite_coverage(
        tmp_path, suites=st_a5_only_suites, baseline=stale, max_baseline_count=0
    )
    assert any("stale entry in LEGACY_UNSCHEDULED_BASELINE" in e for e in errs)
    assert any("LEGACY_UNSCHEDULED_BASELINE grew to 1 entries (max: 0)" in e for e in errs)


def test_suite_and_model_drivers_list_dry_run_xml_sanitization_and_setup_invalidation(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert sanitize_xml_text("\x1b[31mboom\x00\x0c\x1b[0m") == "boom"
    junit_path = tmp_path / "fallback.xml"
    run_suite._write_fallback_junit(junit_path, "ut-host", "prepare", "\x1b[31mfatal\x00\x1b[0m", 1.2)
    assert ET.parse(junit_path).getroot().tag == "testsuite"

    assert run_suite.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert "st-a2a3-isolated" in listed and "st-a2a3-torch-npu" in listed
    assert (
        SUITES["st-a2a3-isolated"].forked is True and SUITES["st-a2a3-isolated"].requires_torch_npu is False
    )
    assert (
        SUITES["st-a2a3-torch-npu"].forked is True and SUITES["st-a2a3-torch-npu"].requires_torch_npu is True
    )

    with pytest.raises(ValueError, match="--task-submit-device must not be empty"):
        run_suite.build_suite_plan(SUITES["st-a2a3-isolated"], tmp_path / "iso", task_submit_device="  ")

    assert (
        run_suite.main(["--suite", "st-a5-onboard", "--output-dir", str(tmp_path / "a5"), "--dry-run"]) == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert [step["stage"] for step in plan["commands"]] == ["prebuild", "prepare", "execute"]

    assert run_pypto_lib_models.main(["--output-dir", str(tmp_path / "models"), "--dry-run"]) == 0
    model_plan = json.loads(capsys.readouterr().out)
    assert len(model_plan["models"]) == 6
    fake_lib = tmp_path / "pypto-lib"
    _write(fake_lib / "models/qwen3_14b/decode_fwd.py", "# ci: devices=4\nprint('hi')\n")
    with pytest.raises(ValueError, match="declares '# ci: devices=4'"):
        run_pypto_lib_models.main(["--pypto-lib-dir", str(fake_lib), "--dry-run"])

    model_out = tmp_path / "model-reports"
    _write(model_out / "junit.xml", '<testsuite tests="1" failures="0" errors="0"/>\n')
    _write(model_out / "collected.json", '{"suite": "pypto-lib-models", "total_collected": 1, "items": []}\n')
    rc = run_pypto_lib_models.main(
        ["--pypto-lib-dir", str(tmp_path / "missing-lib"), "--output-dir", str(model_out)]
    )
    assert rc == 1
    _, model_ledger, model_rc = aggregate_test_coverage.aggregate_reports(model_out)
    assert model_rc == 1 and model_ledger["totals"]["failed"] == 1
    assert model_ledger["suites"][0]["coverage_pct"] == 0.0

    shorthand_spec = run_pypto_lib_models.ModelSpec(
        name="decode", script="qwen3_14b/decode_fwd.py", platform="a2a3", devices=1
    )
    shorthand_out = tmp_path / "shorthand-model"
    assert (
        run_pypto_lib_models._write_model_bundle(
            "pypto-lib-models",
            "a2a3",
            shorthand_out,
            [(shorthand_spec, "models/qwen3_14b/decode_fwd.py")],
            [
                dict(
                    name="decode",
                    script="models/qwen3_14b/decode_fwd.py",
                    passed=True,
                    exit_code=0,
                    time_sec=1.5,
                    output="ok",
                )
            ],
            1.5,
        )
        == 0
    )
    _, short_ledger, short_rc = aggregate_test_coverage.aggregate_reports(shorthand_out)
    assert short_rc == 0 and short_ledger["suites"][0]["coverage_pct"] == 100.0


def test_pytest_plugin_and_closed_loop_reconciler_handle_collection_skips_and_integrity(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "pkg/test_sample.py",
        "import pytest\n\n"
        "@pytest.mark.parametrize('tag', ['a::b'])\n"
        "@pytest.mark.skip(reason='declared limitation')\n"
        "def test_declared_skip(tag):\n    pass\n\n"
        "@pytest.mark.skipif(False, reason='inactive skipif')\n"
        "def test_inactive_skipif_with_body_skip():\n"
        "    pytest.skip('xfail pending backend support')\n\n"
        "def test_pass():\n    assert True\n",
    )
    _write(
        tmp_path / "pkg/test_mod_skip.py",
        "import pytest\npytest.importorskip('nonexistent_optional_dep_xyz')\ndef test_never():\n    pass\n",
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
            str(tmp_path / "pkg"),
            f"--confcutdir={tmp_path}",
            "-o",
            "addopts=",
            "-p",
            "pytest_ci_progress",
            f"--junitxml={suite_dir / 'junit.xml'}",
            f"--ci-collected-json={suite_dir / 'collected.json'}",
            "--ci-suite-name=sample-suite",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    _, ledger, code_warn = aggregate_test_coverage.aggregate_reports(
        tmp_path / "reports", expected_suites=("sample-suite",), strict_runtime_skips=False
    )
    assert code_warn == 0
    assert ledger["totals"]["executed_pass_xfail"] == 1
    assert ledger["totals"]["declared_skip"] == 1
    assert ledger["totals"]["undeclared_runtime_skip"] == 2
    _, _, code_strict = aggregate_test_coverage.aggregate_reports(
        tmp_path / "reports", expected_suites=("sample-suite",), strict_runtime_skips=True
    )
    assert code_strict == 1

    # Integrity checks: empty directory, missing execution results, and duplicate masking.
    empty_md, _, empty_rc = aggregate_test_coverage.aggregate_reports(tmp_path / "empty")
    assert empty_rc == 1 and "0.0%" in empty_md

    sdir = tmp_path / "partial" / "s1"
    items = [
        {"nodeid": f"tests/ut/test_x.py::test_{i}", "declared_skip": False, "markers": []} for i in range(6)
    ]
    _write(sdir / "collected.json", json.dumps({"suite": "s1", "total_collected": 6, "items": items}))
    _write(sdir / "junit.xml", '<testsuite name="s1" tests="0"/>')
    _, led0, rc0 = aggregate_test_coverage.aggregate_reports(tmp_path / "partial")
    assert rc0 == 1 and led0["totals"]["missing_results"] == 6 and led0["suites"][0]["coverage_pct"] == 0.0

    cases_xml = "".join(
        f'<testcase classname="tests.ut.test_x" name="test_{i}"/>' for i in (0, 0, 1, 2, 3, 4)
    )
    _write(sdir / "junit.xml", f'<testsuite name="s1" tests="6">{cases_xml}</testsuite>')
    _, led_dup, rc_dup = aggregate_test_coverage.aggregate_reports(tmp_path / "partial")
    assert rc_dup == 1 and led_dup["totals"]["executed_pass_xfail"] == 5
    assert led_dup["totals"]["duplicate_results"] == 1 and led_dup["totals"]["missing_results"] == 1
    assert led_dup["suites"][0]["coverage_pct"] == 83.3

    sdir2 = tmp_path / "partial" / "job2" / "s1"
    _write(sdir2 / "collected.json", json.dumps({"suite": "s1", "total_collected": 1, "items": items[:1]}))
    _write(
        sdir2 / "junit.xml",
        '<testsuite name="s1" tests="1"><testcase classname="tests.ut.test_x" name="test_0"/></testsuite>',
    )
    _, led_bundle_dup, rc_bundle_dup = aggregate_test_coverage.aggregate_reports(tmp_path / "partial")
    assert rc_bundle_dup == 1 and any(
        "duplicate report bundles" in e for e in led_bundle_dup["integrity_errors"]
    )

    skip_only_dir = tmp_path / "skip-only" / "s_skip"
    _write(
        skip_only_dir / "collected.json",
        json.dumps(
            {
                "suite": "s_skip",
                "total_collected": 1,
                "real_item_count": 0,
                "items": [
                    {"nodeid": "pkg/test_mod_skip.py", "declared_skip": False, "collection_skip": True}
                ],
            }
        ),
    )
    _write(
        skip_only_dir / "junit.xml",
        '<testsuite name="s_skip" tests="1"><testcase classname="" name="pkg.test_mod_skip">'
        '<skipped message="collection skipped">missing</skipped></testcase></testsuite>',
    )
    _, led_skip_only, rc_skip_only = aggregate_test_coverage.aggregate_reports(
        tmp_path / "skip-only", strict_runtime_skips=False
    )
    assert rc_skip_only == 1 and any(
        "0 real test items collected" in e for e in led_skip_only["integrity_errors"]
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
