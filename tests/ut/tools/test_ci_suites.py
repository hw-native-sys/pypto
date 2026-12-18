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
from unittest.mock import MagicMock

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
    assert SUITES["st-a2a3-shard-a"].forked is False and SUITES["st-a2a3-shard-b"].forked is False
    assert SUITES["st-a5-onboard"].forked is False and SUITES["st-a5-daily"].forked is False
    assert SUITES["st-sim"].forked is True and SUITES["st-a5sim"].forked is True
    assert (
        SUITES["st-a2a3-isolated"].forked is True and SUITES["st-a2a3-isolated"].requires_torch_npu is False
    )
    assert (
        SUITES["st-a2a3-torch-npu"].forked is True and SUITES["st-a2a3-torch-npu"].requires_torch_npu is True
    )
    assert dict(SUITES["st-a2a3-torch-npu"].extra_env)["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert SUITES["ut-ptoas-sim"].prebuild_hooks == ("verify_sim_toolchain",)
    assert SUITES["st-a5-onboard"].prebuild_hooks == ()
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
    assert [step["stage"] for step in plan["commands"]] == ["prepare", "execute"]
    assert plan["env"]["PYPTO_VPTO_RUNTIME_OUTPUT"] == str((tmp_path / "a5").resolve() / "vf")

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
    with pytest.raises(ValueError, match="Unknown prebuild hook"):
        run_suite._prebuild_hook_command("vpto_reg_extended", tmp_path, sys.executable)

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


def test_unforked_device_suite_splits_isolated_and_dfx_pass_only_when_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = SuiteSpec(
        name="mini-dev",
        tier="pr",
        platform="a2a3",
        targets=("tests/st/mini",),
        marker_expr="not multi_card",
        precompile_workers=4,
        device_workers=1,
    )

    # 1) When collection_meta.json reports 0 forked_pass_items, execute runs once unforked.
    out_none = tmp_path / "out-none"
    recorded_none: list[list[str]] = []

    def fake_run_none(
        cmd: list[str], *, env: dict[str, str], cwd: Path | None = None, transcript_path: Path | None = None
    ) -> tuple[int, str, float]:
        del env, cwd, transcript_path
        recorded_none.append(cmd)
        if "--collect-only" in cmd:
            prep = out_none / "prepared_cases"
            prep.mkdir(parents=True, exist_ok=True)
            (prep / "collection_meta.json").write_text(
                json.dumps({"total_items": 10, "forked_pass_items": 0, "unforked_pass_items": 10}),
                encoding="utf-8",
            )
        else:
            xml = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--junitxml=")))
            _write(
                xml,
                '<testsuites><testsuite name="pytest" tests="10" errors="0" '
                'failures="0" skipped="0" time="1.5">'
                '<testcase classname="st.mini" name="test_fast" time="1.5"/>'
                "</testsuite></testsuites>\n",
            )
        return 0, "ok\n", 0.5

    monkeypatch.setattr(run_suite, "run_streaming_command", fake_run_none)
    assert run_suite.execute_suite(spec, out_none, task_submit_device="0", cwd=tmp_path) == 0
    assert len(recorded_none) == 2
    assert "--forked" not in recorded_none[1]
    none_ts = ET.parse(out_none / "junit.xml").getroot().find("testsuite")
    assert none_ts is not None and none_ts.attrib["tests"] == "10"

    # 2) When collection_meta.json reports both unforked and forked/DFX items, run_suite executes
    # Pass 1 unforked and Pass 2 with --forked, then merges both JUnit XML files.
    out_split = tmp_path / "out-split"
    recorded_split: list[list[str]] = []

    def fake_run_split(
        cmd: list[str], *, env: dict[str, str], cwd: Path | None = None, transcript_path: Path | None = None
    ) -> tuple[int, str, float]:
        del env, cwd, transcript_path
        recorded_split.append(cmd)
        if "--collect-only" in cmd:
            prep = out_split / "prepared_cases"
            prep.mkdir(parents=True, exist_ok=True)
            (prep / "collection_meta.json").write_text(
                json.dumps({"total_items": 5, "forked_pass_items": 2, "unforked_pass_items": 3}),
                encoding="utf-8",
            )
            return 0, "prepared\n", 1.0
        xml = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--junitxml=")))
        if "--forked" not in cmd:
            _write(
                xml,
                '<testsuites><testsuite name="pytest" tests="3" errors="0" '
                'failures="0" skipped="1" time="2.0">'
                '<testcase classname="st.mini" name="test_main_1" time="1.2"/>'
                '<testcase classname="st.mini" name="test_main_2" time="0.8"/>'
                '<testcase classname="st.mini" name="test_main_skip" time="0.0">'
                '<skipped message="s"/></testcase>'
                "</testsuite></testsuites>\n",
            )
            return 0, "main ok\n", 2.0
        _write(
            xml,
            '<testsuites><testsuite name="pytest" tests="2" errors="0" failures="0" skipped="0" time="3.5">'
            '<testcase classname="st.mini" name="test_bench_iso" time="2.1"/>'
            '<testcase classname="st.mini" name="test_dfx_iso" time="1.4"/>'
            "</testsuite></testsuites>\n",
        )
        return 0, "iso ok\n", 3.5

    monkeypatch.setattr(run_suite, "run_streaming_command", fake_run_split)
    assert run_suite.execute_suite(spec, out_split, task_submit_device="0", cwd=tmp_path) == 0
    assert len(recorded_split) == 3
    main_cmd, iso_cmd = recorded_split[1], recorded_split[2]
    assert "--forked" not in main_cmd and "--forked" in iso_cmd
    assert main_cmd[main_cmd.index("-m", 3) + 1] == "(not multi_card) and (not (isolated_process or dfx))"
    assert iso_cmd[iso_cmd.index("-m", 3) + 1] == "(not multi_card) and (isolated_process or dfx)"
    assert not (out_split / "junit_main.xml").exists()
    assert not (out_split / "junit_isolated.xml").exists()
    merged_ts = ET.parse(out_split / "junit.xml").getroot().find("testsuite")
    assert merged_ts is not None
    assert merged_ts.attrib["tests"] == "5" and merged_ts.attrib["skipped"] == "1"
    assert float(merged_ts.attrib["time"]) == pytest.approx(5.5)
    split_timings = json.loads((out_split / "timings.json").read_text(encoding="utf-8"))
    assert split_timings["execute_sec"] == pytest.approx(5.5)
    assert split_timings["slowest_items"][0]["name"] == "test_bench_iso"

    # 3) When unforked_pass_items == 0 and forked_pass_items > 0, only the --forked pass runs.
    out_only_iso = tmp_path / "out-only-iso"
    recorded_only_iso: list[list[str]] = []

    def fake_run_only_iso(
        cmd: list[str], *, env: dict[str, str], cwd: Path | None = None, transcript_path: Path | None = None
    ) -> tuple[int, str, float]:
        del env, cwd, transcript_path
        recorded_only_iso.append(cmd)
        if "--collect-only" in cmd:
            prep = out_only_iso / "prepared_cases"
            prep.mkdir(parents=True, exist_ok=True)
            (prep / "collection_meta.json").write_text(
                json.dumps({"total_items": 2, "forked_pass_items": 2, "unforked_pass_items": 0}),
                encoding="utf-8",
            )
        else:
            xml = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--junitxml=")))
            _write(
                xml, '<testsuite name="pytest" tests="2" errors="0" failures="0" skipped="0" time="1.0"/>\n'
            )
        return 0, "ok\n", 1.0

    monkeypatch.setattr(run_suite, "run_streaming_command", fake_run_only_iso)
    assert run_suite.execute_suite(spec, out_only_iso, task_submit_device="0", cwd=tmp_path) == 0
    assert len(recorded_only_iso) == 2 and "--forked" in recorded_only_iso[1]


@pytest.mark.parametrize(
    "prepare_code,companion_code,device_code,expected",
    [(0, 0, 0, 0), (1, 0, None, 1), (0, 1, 0, 1), (0, 124, None, 124), (0, 0, 1, 1)],
)
def test_paired_suites_join_before_device_and_propagate_failure(
    tmp_path, monkeypatch, prepare_code, companion_code, device_code, expected
):
    main = SUITES["st-a2a3-dist"]
    other = SUITES["st-a2a3-multicard"]
    out = tmp_path / main.name
    sibling = tmp_path / other.name
    _write(sibling / "junit.xml", "stale")
    child = MagicMock()
    child.__enter__.return_value = child
    child.wait.return_value = companion_code
    launch = MagicMock(return_value=child)
    monkeypatch.setattr(subprocess, "Popen", launch)
    stages = []

    def record(cmd, *, env, cwd):
        launch.assert_called_once()
        assert env["PYPTO_CI_SUITE_NAME"] == main.name
        assert "--device-workers=2" in cmd and "--cards-per-worker=2" in cmd
        assert f"--prepared-cases={out / 'prepared_cases'}" in cmd
        assert "--strict-case-discovery" in cmd
        if "--collect-only" in cmd:
            stages.append("prepare")
            child.wait.assert_not_called()
            assert not (sibling / "junit.xml").exists()
            assert "--precompile-workers=15" in cmd
            return prepare_code, "prepare", 2.0
        stages.append("device")
        child.wait.assert_called_once()
        assert device_code is not None
        assert "--task-submit-device=4,5,6,7" in cmd
        assert not any(x.startswith("--precompile-workers") for x in cmd)
        _write(out / "junit.xml", "<testsuite/>")
        return device_code, "device", 3.0

    monkeypatch.setattr(run_suite, "run_streaming_command", record)
    assert run_suite.execute_suite(main, out, task_submit_device="4,5,6,7", during_prepare=other) == expected
    child.wait.assert_called_once()
    args = launch.call_args.args[0]
    assert args[args.index("--suite") + 1] == other.name
    assert args[args.index("--output-dir") + 1] == str(sibling)
    assert args[args.index("--task-submit-device") + 1] == "4,5,6,7"
    assert "30m" in args and "--during-prepare" not in args
    assert stages == (["prepare"] if device_code is None else ["prepare", "device"])
    assert (out / "junit.xml").is_file()
    assert (out / "timings.json").is_file()
    if companion_code:
        assert (sibling / "junit.xml").is_file()
        assert json.loads((sibling / "timings.json").read_text())["exit_code"] == companion_code


def test_during_prepare_preserves_the_two_device_passes_and_worker_budget(tmp_path, capsys):
    assert (
        run_suite.main(
            [
                "--suite",
                "st-a2a3-shard-a",
                "--during-prepare",
                "st-a2a3-isolated",
                "--task-submit-device",
                "3",
                "--output-dir",
                str(tmp_path / "shard-a"),
                "--dry-run",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    prepare, execute = plan["commands"]
    assert "--pipeline-golden" in prepare["cmd"] and "--pipeline-golden" not in execute["cmd"]
    assert "--precompile-workers=14" in prepare["cmd"]
    assert "--task-submit-device=3" not in prepare["cmd"]
    assert "--task-submit-device=3" in execute["cmd"]
    assert plan["during_prepare"][-2:] == ["--task-submit-device", "3"]
    assert SUITES["st-a2a3-isolated"].forked
    assert SUITES["st-a2a3-isolated"].device_workers == 1
    assert SUITES["st-a2a3-multicard"].device_workers == 1


def test_during_prepare_requires_the_configured_device_pair(tmp_path):
    with pytest.raises(ValueError, match="Cannot run"):
        run_suite.execute_suite(
            SUITES["st-a2a3-shard-a"], tmp_path, during_prepare=SUITES["st-a2a3-multicard"]
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
