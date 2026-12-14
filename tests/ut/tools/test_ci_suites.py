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
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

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
    assert SUITES["st-a2a3-shard-a"].forked is True and SUITES["st-a2a3-shard-b"].forked is False
    assert (
        SUITES["st-a2a3-isolated"].forked is True and SUITES["st-a2a3-isolated"].requires_torch_npu is False
    )
    assert (
        SUITES["st-a2a3-torch-npu"].forked is True and SUITES["st-a2a3-torch-npu"].requires_torch_npu is True
    )
    assert dict(SUITES["st-a2a3-torch-npu"].extra_env)["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert SUITES["ut-ptoas-sim"].prebuild_hooks == ("verify_sim_toolchain",)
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


def test_suite_env_isolation_clang_probe_and_composite_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_bin = tmp_path / "user-bin"
    toolchain_bin = tmp_path / "toolchain" / "bin"
    user_bin.mkdir()
    toolchain_bin.mkdir(parents=True)
    for directory in (user_bin, toolchain_bin):
        ptoas_exe = directory / "ptoas"
        ptoas_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        ptoas_exe.chmod(0o755)
    env = {
        "PATH": f"{user_bin}:{toolchain_bin}:/usr/bin:/bin",
        "PYPTO_TOOLCHAIN": str(tmp_path / "toolchain"),
        "PTOAS_ROOT": "/stale/ptoas",
    }
    empty_ptoas = tmp_path / "empty-ptoas"
    run_suite._isolate_no_ptoas_env(env, empty_ptoas)
    assert env["PTOAS_ROOT"] == str(empty_ptoas) and empty_ptoas.is_dir()
    assert env["PATH"].split(":") == [str(toolchain_bin), "/usr/bin", "/bin"]

    # Multiple legacy pre-opaque-pointer clang dirs on PATH are all masked when no modern clang exists.
    legacy_bin = tmp_path / "legacy-bin"
    legacy_bin_2 = tmp_path / "legacy-bin-2"
    for idx, d in enumerate((legacy_bin, legacy_bin_2), 1):
        d.mkdir()
        bad_clang = d / "clang"
        bad_clang.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        bad_clang.chmod(0o755)
        helper_tool = d / f"helper-tool-{idx}"
        helper_tool.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        helper_tool.chmod(0o755)
    monkeypatch.setattr(run_suite.glob, "glob", lambda _pat: [])
    probed_path, created = run_suite._probe_opaque_pointer_clang_path(
        {"PATH": f"{legacy_bin}:{legacy_bin_2}"}, temp_root=tmp_path
    )
    assert len(created) == 2
    probed_dirs = [Path(p) for p in probed_path.split(":")]
    assert all(not (d / "clang").exists() for d in probed_dirs)
    assert (probed_dirs[0] / "helper-tool-1").is_symlink()
    assert (probed_dirs[1] / "helper-tool-2").is_symlink()

    sim_plan = run_suite.build_suite_plan(SUITES["ut-ptoas-sim"], tmp_path / "sim-out")
    assert [step["stage"] for step in sim_plan["commands"]] == ["prebuild", "execute"]
    assert sim_plan["commands"][0]["name"] == "verify_sim_toolchain"

    # Prebuild vpto_reg_extended writes its full transcript to reg/build.log.
    reg_cwd = tmp_path / "reg-cwd"
    _write(
        reg_cwd / "tests/st/runtime/vpto/test_reg_extended_onboard.py",
        'print("extended-reg build line 1")\nprint("extended-reg build line 2")\n',
    )
    _write(reg_cwd / "test_dummy.py", "def test_ok(): pass\n")
    reg_spec = SuiteSpec(
        name="test-reg-log",
        tier="pr",
        platform="host",
        targets=("test_dummy.py",),
        prebuild_hooks=("vpto_reg_extended",),
    )
    reg_out = tmp_path / "reg-out"
    assert run_suite.execute_suite(reg_spec, reg_out, cwd=reg_cwd) == 0
    assert "extended-reg build line 2" in (reg_out / "reg" / "build.log").read_text(encoding="utf-8")

    dist_plan = run_suite.build_suite_plan(SUITES["st-a5-dist-optin"], tmp_path / "dist-out")
    assert dist_plan["env"]["ASCEND_PROCESS_LOG_PATH"] == str((tmp_path / "dist-out").resolve() / "ascend")

    # Verify run-ci-suite/action.yml rejects path traversal, enforces DEVICE_ID on 'runner',
    # and purges stale report files without marking report_ready when failing pre-execution.
    action = yaml.safe_load((ROOT / ".github/actions/run-ci-suite/action.yml").read_text())
    meta_script = next(s["run"] for s in action["runs"]["steps"] if s.get("id") == "meta")
    exec_script = next(s["run"] for s in action["runs"]["steps"] if s.get("id") == "execute")

    gh_out = tmp_path / "gh_output"
    gh_out.touch()
    bad_meta = subprocess.run(
        ["bash", "-c", meta_script],
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(gh_out),
            "SUITE_NAME": "ut-host",
            "OUTPUT_DIR_IN": "../escape",
            "ARTIFACT_NAME_IN": "",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_meta.returncode != 0 and "checkout-relative" in bad_meta.stdout

    (tmp_path / "activate.sh").touch()
    stale_out = tmp_path / "build/ci/st-a2a3-shard-a"
    _write(stale_out / "junit.xml", "<testsuite/>\n")
    _write(stale_out / "timings.json", "{}\n")
    exec_gh_out = tmp_path / "exec_gh_output"
    exec_gh_out.touch()
    missing_dev = subprocess.run(
        ["bash", "-c", exec_script],
        cwd=tmp_path,
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(exec_gh_out),
            "SUITE_NAME": "st-a2a3-shard-a",
            "OUTPUT_DIR": "build/ci/st-a2a3-shard-a",
            "TASK_SUBMIT_DEVICE_IN": "runner",
            "PLACEHOLDER_IF_MISSING": "",
            "DEVICE_ID": "",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_dev.returncode != 0 and "DEVICE_ID is empty" in missing_dev.stdout
    assert not (stale_out / "junit.xml").exists()
    assert not (stale_out / "timings.json").exists()
    assert "report_ready=true" not in exec_gh_out.read_text(encoding="utf-8")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
