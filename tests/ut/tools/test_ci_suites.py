# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for the declarative CI suite registry, report bundle IO, and unified suite/model runners."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.ci import run_pypto_lib_models, run_suite  # noqa: E402
from tests.ci.bundle import sanitize_xml_text, write_single_error_junit, write_timings_json  # noqa: E402
from tests.ci.suites import SUITES, SuiteSpec, get_suite  # noqa: E402


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def test_registered_suites_reference_existing_paths_and_preserve_isolation_boundaries() -> None:
    for spec in SUITES.values():
        assert get_suite(spec.name) == spec
        assert spec.active_platforms
        for selector in (*spec.targets, *spec.exclude_targets, *spec.deselect_targets):
            rel_path = selector.split("::", 1)[0]
            assert (ROOT / rel_path).exists(), f"Suite {spec.name!r} references missing path {rel_path!r}"
    assert (
        SUITES["st-a2a3-isolated"].forked is True and SUITES["st-a2a3-isolated"].requires_torch_npu is False
    )
    assert (
        SUITES["st-a2a3-torch-npu"].forked is True and SUITES["st-a2a3-torch-npu"].requires_torch_npu is True
    )
    with pytest.raises(KeyError, match="Unknown CI suite"):
        get_suite("nonexistent-suite")


def test_suite_runner_list_dry_run_end_to_end_bundle_and_xml_sanitization(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert sanitize_xml_text("\x1b[31mboom\x00\x0c\x1b[0m") == "boom"
    fallback_xml = tmp_path / "fallback.xml"
    write_single_error_junit(fallback_xml, "ut-host", "prepare", "\x1b[31mfatal\x00\x1b[0m", 1.2)
    assert ET.parse(fallback_xml).getroot().tag == "testsuite"
    timings_path = tmp_path / "setup_fail_timings.json"
    write_timings_json(timings_path, "ut-host", "host", "pr", 1, [], total_sec=2.5, failed_stage="prepare")
    assert json.loads(timings_path.read_text(encoding="utf-8"))["execute_sec"] == 0.0

    assert run_suite.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert "st-a2a3-isolated" in listed and "st-a5-onboard" in listed

    with pytest.raises(ValueError, match="--task-submit-device must not be empty"):
        run_suite.build_suite_plan(SUITES["st-a2a3-isolated"], tmp_path / "iso", task_submit_device="  ")

    assert (
        run_suite.main(["--suite", "st-a5-onboard", "--output-dir", str(tmp_path / "a5"), "--dry-run"]) == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert [step["stage"] for step in plan["commands"]] == ["prebuild", "prepare", "execute"]

    sample_test = tmp_path / "pkg" / "test_mini.py"
    _write(sample_test, "def test_one():\n    assert 1 + 1 == 2\n")
    mini_spec = SuiteSpec(
        name="mini-host",
        tier="pr",
        platform="host",
        targets=(str(sample_test),),
        extra_pytest_args=(f"--confcutdir={tmp_path}", "-o", "addopts="),
    )
    out_dir = tmp_path / "mini-out"
    assert run_suite.execute_suite(mini_spec, out_dir, cwd=tmp_path) == 0
    assert (out_dir / "junit.xml").is_file()
    timings = json.loads((out_dir / "timings.json").read_text(encoding="utf-8"))
    assert timings["suite"] == "mini-host" and timings["exit_code"] == 0 and timings["failed_stage"] is None

    bad_cwd_out = tmp_path / "bad-cwd-out"
    assert run_suite.execute_suite(mini_spec, bad_cwd_out, cwd=tmp_path / "missing-cwd") == 127
    assert (bad_cwd_out / "junit.xml").is_file()
    bad_timings = json.loads((bad_cwd_out / "timings.json").read_text(encoding="utf-8"))
    assert bad_timings["failed_stage"] == "execute" and bad_timings["exit_code"] == 127


def test_pypto_lib_model_runner_dry_run_shorthand_bundle_and_setup_failure(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert run_pypto_lib_models.main(["--output-dir", str(tmp_path / "models"), "--dry-run"]) == 0
    model_plan = json.loads(capsys.readouterr().out)
    assert len(model_plan["models"]) == 6

    fake_lib = tmp_path / "pypto-lib"
    _write(fake_lib / "models/qwen3_14b/decode_fwd.py", "# ci: devices=4\nprint('hi')\n")
    with pytest.raises(ValueError, match="declares '# ci: devices=4'"):
        run_pypto_lib_models.main(["--pypto-lib-dir", str(fake_lib), "--dry-run"])

    bad_manifest = tmp_path / "bad_models.json"
    _write(bad_manifest, '[{"name": "m1", "script": "a.py", "devices": null}]\n')
    with pytest.raises(ValueError, match="Invalid devices=None"):
        run_pypto_lib_models.load_model_manifest(bad_manifest)

    partial_out = tmp_path / "partial-model"
    assert (
        run_pypto_lib_models._write_model_bundle(
            "pypto-lib-models",
            "a2a3",
            partial_out,
            [
                dict(
                    name="m1",
                    script="models/qwen3_14b/decode_fwd.py",
                    passed=True,
                    exit_code=0,
                    time_sec=1.5,
                    output="ok",
                ),
                dict(
                    name="m2",
                    script="models/qwen3_14b/prefill_fwd.py",
                    passed=False,
                    kind="error",
                    message="launch failed",
                    exit_code=127,
                    time_sec=0.01,
                    output="FileNotFoundError",
                ),
            ],
            1.51,
            failed_stage="execute",
        )
        == 1
    )
    partial_root = ET.parse(partial_out / "junit.xml").getroot()
    assert partial_root.attrib["tests"] == "2" and partial_root.attrib["errors"] == "1"

    model_out = tmp_path / "model-reports"
    _write(model_out / "junit.xml", '<testsuite tests="1" failures="0" errors="0"/>\n')
    rc = run_pypto_lib_models.main(
        ["--pypto-lib-dir", str(tmp_path / "missing-lib"), "--output-dir", str(model_out)]
    )
    assert rc == 1
    fail_timings = json.loads((model_out / "timings.json").read_text(encoding="utf-8"))
    assert fail_timings["failed_stage"] == "setup"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
