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
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.ci import progress, run_pypto_lib_models, run_suite, streaming  # noqa: E402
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
    isolated = SUITES["st-a2a3-isolated"]
    kernels = SUITES["st-a2a3-torch-npu"]
    assert kernels.exclude_targets == ("tests/st/runtime/kernel/test_torch_interop.py",)
    assert kernels.exclude_targets[0] in isolated.targets
    for group in (isolated, kernels):
        assert group.forked and group.requires_torch_npu and group.device_workers == 1
    assert isolated.extra_env == kernels.extra_env and isolated.marker_expr == kernels.marker_expr
    assert dict(SUITES["st-a2a3-torch-npu"].extra_env)["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert SUITES["ut-ptoas-sim"].prebuild_hooks == ("verify_sim_toolchain",)
    assert SUITES["st-a5-onboard"].prebuild_hooks == ()
    assert SUITES["st-a2a3-multicard"].precompile_workers == 0
    for dist_suite in ("st-a2a3-dist", "st-a5-dist-optin"):
        assert SUITES[dist_suite].precompile_workers == 16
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

    for dist_name in ("st-a2a3-dist", "st-a5-dist-optin"):
        dist_out = (tmp_path / dist_name).resolve()
        dist_plan = run_suite.build_suite_plan(SUITES[dist_name], dist_out, task_submit_device="auto")
        assert [step["stage"] for step in dist_plan["commands"]] == ["prepare", "execute"]
        prep_cmd, exec_cmd = dist_plan["commands"][0]["cmd"], dist_plan["commands"][1]["cmd"]
        assert "--collect-only" in prep_cmd and "--precompile-workers=16" in prep_cmd
        assert f"--prepared-cases={dist_out / 'prepared_cases'}" in prep_cmd
        assert "--device-workers" not in " ".join(prep_cmd)
        assert f"--prepared-cases={dist_out / 'prepared_cases'}" in exec_cmd
        assert "--strict-case-discovery" in prep_cmd and "--strict-case-discovery" in exec_cmd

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
    _write(stale_out / "stream-logs" / "prepare.log", "old\n")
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
    assert not (stale_out / "stream-logs").exists()
    upload = action["runs"]["steps"][-1]["with"]["path"]
    assert any(path.endswith("/stream-logs/*.log") for path in upload.splitlines())
    assert "report_ready=true" not in exec_gh_out.read_text(encoding="utf-8")

    (tmp_path / "activate.sh").write_text(
        'echo setup\npython() { printf "%s\\n" "$@" > args; }\n', encoding="utf-8"
    )
    for size, wait in (("", ""), ("64", ""), ("64", "20")):
        result = subprocess.run(
            ["bash", "-c", exec_script],
            cwd=tmp_path,
            env={
                **os.environ,
                "GITHUB_OUTPUT": str(exec_gh_out),
                "SUITE_NAME": "st-a2a3-shard-b",
                "OUTPUT_DIR": "build/ci/st-a2a3-shard-b",
                "TASK_SUBMIT_DEVICE_IN": "runner",
                "PLACEHOLDER_IF_MISSING": "",
                "DEVICE_ID": "6",
                "STREAM_BATCH_SIZE": size,
                "STREAM_MAX_WAIT": wait,
            },
            check=True,
            capture_output=True,
        )
        assert result.stdout == result.stderr == b""
        assert (tmp_path / "build/ci/st-a2a3-shard-b/activate.log").read_text() == "setup\n"
        args = (tmp_path / "args").read_text(encoding="utf-8").splitlines()
        assert args[-2:] == ["--task-submit-device", "6"]
        expected = ["--stream-batch-size=64"] if size else []
        if wait:
            expected.append("--stream-max-wait=20")
        assert [arg for arg in args if arg.startswith("--stream")] == expected


@pytest.mark.parametrize("failure,status", [("false", 1), ("exit 17", 17), ("return 9", 9)])
def test_grouped_activation_failure_retains_the_transcript(tmp_path, failure, status):
    """An ERR trap in a sourced file can send its own diagnostic back into the hidden log."""
    steps = yaml.safe_load((ROOT / ".github/actions/run-ci-suite/action.yml").read_text())["runs"]["steps"]
    script = next(step["run"] for step in steps if step.get("id") == "execute")
    (tmp_path / "activate.sh").write_text(
        f"echo setup\nfor i in {{1..6}}; do echo error-$i >&2; done\n{failure}\necho unreachable\n"
    )
    output = tmp_path / "outputs"
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        cwd=tmp_path,
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(output),
            "SUITE_NAME": "st-a2a3-shard-b",
            "OUTPUT_DIR": "out",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == status and not result.stdout
    errors = [f"error-{i}" for i in range(1, 7)]
    assert result.stderr.splitlines() == errors[-5:]
    assert (tmp_path / "out/activate.log").read_text().splitlines() == ["setup", *errors]
    assert output.read_text().splitlines() == ["report_ready=true"]
    upload = steps[-1]
    assert upload["if"] == "always() && steps.execute.outputs.report_ready == 'true'"
    assert any(line.endswith("/activate.log") for line in upload["with"]["path"].splitlines())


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


def test_ready_batch_cli_is_opt_in_and_scoped_to_shard_b(tmp_path, capsys):
    def plan(*args):
        assert run_suite.main(["--dry-run", "--output-dir", str(tmp_path), *args]) == 0
        return json.loads(capsys.readouterr().out)["commands"]

    normal = plan("--suite", "st-a2a3-shard-b")
    streamed = plan("--suite", "st-a2a3-shard-b", "--stream-batch-size", "32")
    assert [c["stage"] for c in streamed] == ["prepare", "execute"]
    assert "stream" not in normal[1] and normal[1]["cmd"] == streamed[1]["cmd"]
    assert "--stream-batch-size=32" in streamed[0]["cmd"]
    assert "--stream-max-wait=10.0" in streamed[0]["cmd"]
    assert streamed[1]["stream"] == {"size": 32, "max_batches": 4, "device": "auto"}
    custom = plan(
        "--suite",
        "st-a2a3-shard-b",
        "--stream-batch-size",
        "--stream-max-wait=2.5",
        "--stream-max-batches=3",
        "--task-submit-device=6,7",
    )
    assert custom[1]["stream"] == {"size": 64, "max_batches": 3, "device": "6,7"}
    assert "--stream-max-wait=2.5" in custom[0]["cmd"]
    for invalid in (
        "--stream-batch-size=65",
        "--stream-max-wait=nan",
        "--stream-max-wait=0",
        "--stream-max-batches=0",
        "--stream-max-batches=5",
        "--extra-pytest-arg=--stream-validation=stale",
    ):
        with pytest.raises(SystemExit, match="2"):
            plan("--suite", "st-a2a3-shard-b", invalid)
    for arg in ("-n2", "--numprocesses=2", "--device-group-size=2", "--task-max-time=30"):
        with pytest.raises(SystemExit, match="2"):
            plan("--suite", "st-a2a3-shard-b", "--stream-batch-size=64", f"--extra-pytest-arg={arg}")
    for name in ("st-a2a3-shard-a", "st-a2a3-dist", "st-a5-onboard"):
        prep, device = plan("--suite", name, "--stream-batch-size", "32")
        spec = get_suite(name)
        assert device["stream"]["size"] == 32
        assert f"--device-workers={spec.device_workers}" in device["cmd"]
        assert f"--cards-per-worker={spec.cards_per_worker}" in device["cmd"]
        if spec.device_workers > 1:
            assert f"--stream-native={spec.cards_per_worker}" in prep["cmd"]
    for name, size in (("st-a5-dist-optin", "16"), ("st-a2a3-isolated", "32"), ("st-a2a3-shard-b", "-1")):
        with pytest.raises(SystemExit, match="2"):
            plan("--suite", name, "--stream-batch-size", size)
    with pytest.raises(SystemExit, match="2"):
        plan("--suite", "st-a5-onboard", "--extra-pytest-arg=--stream-batch-size=1")


@pytest.mark.parametrize("exit_code", [0, 1])
def test_stream_console_keeps_full_transcript_out_of_progress(tmp_path, capsys, exit_code):
    cmd = [
        sys.executable,
        "-c",
        f"print('collected case\\n' * 2000); print('last diagnostic'); raise SystemExit({exit_code})",
    ]
    code, output, _ = run_suite._run_logged_phase("prepare", cmd, tmp_path, dict(os.environ), tmp_path)
    assert code == exit_code
    assert "last diagnostic" in output
    transcript = (tmp_path / "stream-logs" / "prepare.log").read_text()
    assert transcript.count("collected case") == 2000 and "last diagnostic" in transcript
    console = capsys.readouterr()
    assert not console.out
    assert len(console.err.splitlines()) <= 6
    assert ("last diagnostic" in console.err) == bool(exit_code)
    assert ("prepare.log" in console.err) == bool(exit_code)


@pytest.mark.parametrize(
    "name",
    [
        "st-a2a3-shard-a",
        "st-a2a3-shard-b",
        "st-a2a3-torch-npu",
        "st-a2a3-isolated",
        "st-a5-onboard",
        "st-a2a3-dist",
        "st-a2a3-multicard",
    ],
)
def test_native_grouped_progress_includes_one_folded_test_list(tmp_path, monkeypatch, capsys, name):
    """Exercise the real plugin with class and parameter IDs and an xdist controller."""
    test = "tests/st/examples/02_intermediate/test_activation.py"
    _write(
        tmp_path / test,
        "import pytest\n"
        "class TestActivation:\n"
        "    @pytest.mark.parametrize('kind', ['swiglu', 'geglu'])\n"
        "    def test_activation(self, kind):\n"
        "        if kind == 'geglu': pytest.skip('unavailable')\n",
    )
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    out = tmp_path / "out"
    # Run a host-only selection without changing which suites opt into grouped output.
    suite = SuiteSpec(
        name=name,
        tier="pr",
        targets=(test,),
        platform="host",
        host_workers=1,
        supports_streaming=SUITES[name].supports_streaming,
    )
    assert run_suite.execute_suite(suite, out, cwd=tmp_path) == 0
    console = capsys.readouterr()
    assert not console.err
    visible, group = console.out.split("::group::")
    assert group.count("::endgroup::") == 1 and group.endswith("::endgroup::\n")
    assert "2 selected, 1 skipped, 0 missing" in group
    for kind in ("swiglu", "geglu"):
        nodeid = f"{test}::TestActivation::test_activation[{kind}]"
        assert group.count(nodeid) == 1 and nodeid not in visible
    assert visible.count("test session starts") == visible.count("grouped test progress summary") == 1
    assert "platform " in visible and "rootdir: " in visible and "1 worker [2 items]" in visible
    assert "[1/1]" in visible and "st/examples/02_intermediate" in visible
    assert "TOTAL" in visible and "pass=1 fail=0 skip=1" in visible
    assert "generated xml file:" in visible and "1 passed, 1 skipped" in visible


def test_collection_listing_preserves_unreported_cases_in_a_split_suite(tmp_path, monkeypatch, capsys):
    """The collection pass includes a case that the execution pass deselects."""
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    test = "tests/st/harness/test_sample.py"
    _write(tmp_path / test, "def test_first(): pass\ndef test_missing(): pass\n")
    suite = SUITES["st-a2a3-shard-a"]
    out = tmp_path / "out"
    steps = run_suite.build_suite_plan(suite, out)["commands"]
    env = run_suite._build_subprocess_env({})
    for step in steps:
        cmd = step["cmd"]
        args = [arg for arg in cmd if arg.startswith(("--ci-case-dir=", "--junitxml="))]
        # Use the same plugin and reporting paths as the real suite without requesting hardware.
        extra = ["--collect-only", "-q"] if step["stage"] == "prepare" else ["-k", "first"]
        code, output, _ = run_suite._run_logged_phase(
            step["stage"],
            [sys.executable, "-m", "pytest", test, "-p", "pytest_ci_progress", *args, *extra],
            out,
            env,
            tmp_path,
            native=step["stage"] == "execute",
        )
        assert code == 0, output
    progress.show_cases(progress.read_cases(out / "stream-logs"))
    visible, group = capsys.readouterr().out.split("::group::")
    assert "2 selected, 0 skipped, 1 missing" in group
    assert f"Missing results (1)\n{test}::test_missing" in group
    assert f"Reported (1)\n{test}::test_first" in group
    assert test not in visible


def test_progress_keeps_raw_noise_and_commands_out_of_the_console(monkeypatch, capsys):
    for line in (
        "[DEVICE] test_id -> 0",
        "[npu-lock] acquired",
        "[TIMING] trace",
        "warning: ...",
        "[./3] [####----------------]  24%  running...  pass=12 fail=0 skip=0  (27.6s)",
    ):
        progress.pytest_line(line)
    assert capsys.readouterr().out == (
        "[./3] [####----------------]  24%  running...  pass=12 fail=0 skip=0  (27.6s)\n"
    )
    cases = {"tests/a.py::test_param[a\n::warning::]": "pass", "tests/b.py::test_missing": None}
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    progress.show_cases(cases)
    assert not capsys.readouterr().out
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    progress.show_cases(cases)
    output = capsys.readouterr().out
    assert "1 missing" in output and "Missing results (1)\ntests/b.py::test_missing" in output
    assert "\n::warning::" not in output
    assert output.count("::group::") == output.count("::endgroup::") == 1


def test_stream_progress_merges_outcomes_and_keeps_all_case_ids(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    nodeids = [
        f"tests/st/runtime/{name}/test_x.py::test_value[{i}]"
        for name in ("ops", "cross_core")
        for i in range(2)
    ]
    _write(tmp_path / "collected.cases.json", json.dumps(dict.fromkeys(nodeids)))
    _write(tmp_path / "validation.cases.json", json.dumps({nodeids[0]: "pass", nodeids[2]: "pass"}))
    _write(tmp_path / "deferred.cases.json", json.dumps({nodeids[1]: "skip", nodeids[3]: "xfail"}))
    report = tmp_path / "junit.xml"
    report.touch()
    cases = progress.read_cases(tmp_path)
    assert list(cases) == nodeids
    start = time.monotonic() - 30
    stream = streaming.StreamProgress(start)
    stream.begin(nodeids, SUITES["st-a2a3-shard-b"])
    stream.record([nodeids[0], nodeids[2]])
    running = capsys.readouterr().out
    assert "[./2]" in running and "50%" in running and "executed=2/4" in running
    assert "pass=" not in running and "100%" not in running
    # Validation and the deferred pass overlap on ops and are disjoint on cross_core.
    validation = {"st/runtime/ops": [{"pass": 1}, 2.0, 2.8]}
    deferred = {"st/runtime/ops": [{"skip": 1}, 2.5, 3.0]}
    stream.update("PYPTO_PROGRESS=" + json.dumps(["validation", validation]))
    stream.update("PYPTO_PROGRESS=" + json.dumps(["deferred", deferred]))
    validation["st/runtime/cross_core"] = [{"pass": 1}, 4.0, 6.0]
    deferred["st/runtime/cross_core"] = [{"xfail": 1}, 9.0, 10.0]
    stream.update("PYPTO_PROGRESS=" + json.dumps(["validation", validation]))
    stream.update("PYPTO_PROGRESS=" + json.dumps(["deferred", deferred]))
    stream.finish(cases, report, 120)
    progress.show_cases(cases)
    output = capsys.readouterr().out
    visible, group = output.split("::group::")
    assert "[1/2]" in visible and "[2/2]" in visible and "100%  complete" in visible
    assert "(pytest=1.0s)" in visible and "(pytest=3.0s)" in visible
    assert visible.count("grouped test progress summary") == 1
    assert "TOTAL" in visible and "pass=2 fail=0 skip=1 xfail=1" in visible
    assert "2 passed, 1 skipped, 1 xfailed in 120.00s (0:02:00)" in visible
    assert all(group.count(nid) == 1 for nid in nodeids)


def test_native_progress_keeps_global_count_when_a_group_finishes(tmp_path, monkeypatch, capsys):
    # The A5 job used to print 99%, then replay the two harness cases as 1%.
    now = 418.3
    monkeypatch.setattr(progress.time, "monotonic", lambda: now)
    suite = streaming.StreamProgress(0)
    harness = [f"tests/st/harness/test_x.py::test_{i}" for i in range(2)]
    ops = [f"tests/st/runtime/ops/test_x.py::test_{i}" for i in range(1094)]
    suite.begin(harness + ops, SUITES["st-a5-onboard"])

    def report(stem, snapshot):
        suite.update("PYPTO_PROGRESS=" + json.dumps([stem, snapshot]))

    report("native-ready-0", {"st/runtime/ops": [{"pass": 1091}, 1.0, 18.2]})
    report("native-main", {"st/harness": [{"pass": 2}, 410.0, 410.2]})
    live = capsys.readouterr().out
    assert "99%  running..." in live and "99%  st/harness" in live and "100%" not in live

    now = 426.9
    last = {"st/harness": [{"pass": 2}, 410.0, 410.2], "st/runtime/ops": [{"skip": 3}, 420.0, 421.3]}
    report("native-main", last)
    report("native-main", last)
    assert not capsys.readouterr().out
    xml = tmp_path / "junit.xml"
    xml.touch()
    cases = dict.fromkeys(harness + ops[:-3], "pass") | dict.fromkeys(ops[-3:], "skip")
    suite.finish(cases, xml, now)
    end, summary = capsys.readouterr().out.split("grouped test progress summary")
    assert "[2/2]" in end and "100%  complete" in end and "pass=1093 fail=0 skip=3" in end
    assert "[1/2]" not in end and "st/harness" not in end
    assert "(pytest=0.2s)" in summary and "(pytest=18.5s)" in summary
    assert "1096/1096" in summary and "(426.9s)" in summary


@pytest.mark.parametrize("fail_prepare", [False, True])
def test_streaming_suite_starts_one_consumer_and_reports_late_compile_error(
    tmp_path, monkeypatch, fail_prepare, capsys
):
    consumer = threading.Event()
    prepared = tmp_path / "prepared_cases"
    calls = []

    def fake_stage(name, step, **kwargs):
        calls.append(step["stage"])
        if step["stage"] == "prepare":
            _write(prepared / "collection_meta.json", '{"unforked_pass_items": 3, "forked_pass_items": 0}')
            batch = {"keys": ["a"], "nodeids": ["test_a"], "published_at": time.monotonic()}
            _write(prepared / "ready-0.json", json.dumps(batch))
            assert consumer.wait(timeout=5), "runner waited for the full prepare barrier"
            if fail_prepare:
                return 2, "late compile failure", 1.0
            _write(prepared / "prepare-times.json", '{"compile_worker_sec": 4.0, "golden_worker_sec": 0.3}')
            _write(prepared / "prepared.json", '["a","b"]')
            return 0, "", 1.0
        assert not (prepared / "prepared.json").exists()
        step["progress"].begin(["test_a"], SUITES[name])
        _write(tmp_path / "stream-logs/junit.cases.json", '{"test_a": "pass"}')
        _write(prepared / "first-dispatch", str(time.monotonic()))
        _write(tmp_path / "junit.xml", '<testsuite><testcase name="test_a"/></testsuite>')
        consumer.set()
        return 0, "", 0.5

    monkeypatch.setattr(run_suite, "_run_stage_step", fake_stage)
    status = run_suite.execute_suite(SUITES["st-a2a3-shard-b"], tmp_path, stream_batch_size=32)
    assert calls == ["prepare", "execute"]
    assert status == (2 if fail_prepare else 0)
    console = capsys.readouterr().out
    assert console.count("test session starts") == 1
    assert ("grouped test progress summary" in console) == (not fail_prepare)
    assert ("100%" in console) == (not fail_prepare)
    timings = json.loads((tmp_path / "timings.json").read_text())
    assert timings["failed_stage"] == ("prepare" if fail_prepare else None)
    assert timings["prepare_sec"] == 1.0 and timings["execute_sec"] == 0.5
    stream = timings["streaming"]
    assert stream["batch_size"] == 32 and stream["batch_count"] == 1
    assert 0 <= stream["first_batch_sec"] <= stream["first_dispatch_sec"]
    assert stream["prepare_execute_overlap_sec"] > 0
    assert stream["compile_worker_sec"] == (None if fail_prepare else 4.0)
    assert stream["golden_worker_sec"] == (None if fail_prepare else 0.3)
    assert (prepared / "stream-aborted").exists() == fail_prepare
    assert (tmp_path / "junit.xml").read_text().count('name="test_a"') == 1
    if fail_prepare:
        assert "late compile failure" in (tmp_path / "junit.xml").read_text()


@pytest.mark.parametrize(
    "failure,code",
    [("allocation", 23), ("receipt", 127), ("pytest", 1), ("truncated", 23), ("empty", 1), ("utf8", 23)],
)
def test_native_stream_keeps_completed_windows_and_reports_late_failure(
    tmp_path, monkeypatch, capsys, failure, code
):
    prepared = tmp_path / "prepared_cases"
    logs = tmp_path / "stream-logs"

    def prepare(*args, **kwargs):
        _write(prepared / "native-items.json", "[]")
        _write(prepared / "prepared.json", '["a", "b"]')
        _write(logs / "prepare.cases.json", '{"test_a": null, "test_b": null}')
        return 0, "", 0.1

    def dispatch(stream, cmd, env, cwd, reporter):
        reporter.begin(["test_a", "test_b"], stream.suite)
        _write(prepared / "native-ready-0.xml", '<testsuite><testcase name="test_a"/></testsuite>')
        _write(logs / "native-ready-0.cases.json", '{"test_a": "pass"}')
        if failure == "receipt":
            raise RuntimeError("missing receipt")
        if failure in ("truncated", "empty", "utf8"):
            data = {"truncated": b"<testsuite><testcase", "empty": b"", "utf8": b"<testsuite>\xe2"}
            (prepared / "native-main.xml").write_bytes(data[failure])
            return (0 if failure == "empty" else code), "interrupted"
        if failure == "pytest":
            _write(
                prepared / "native-main.xml",
                '<testsuite><testcase name="test_b"><failure>assertion</failure></testcase></testsuite>',
            )
            _write(logs / "native-main.cases.json", '{"test_b": "fail"}')
        return code, "allocation failed"

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(run_suite, "_run_logged_phase", prepare)
    monkeypatch.setattr(run_suite.native_stream, "dispatch", dispatch)
    assert run_suite.execute_suite(SUITES["st-a2a3-shard-a"], tmp_path, stream_batch_size=64) == code
    report = ET.parse(tmp_path / "junit.xml").getroot().find("testsuite")
    assert report is not None and report.get("tests") == "2"
    timings = json.loads((tmp_path / "timings.json").read_text())
    assert timings["exit_code"] == code and timings["failed_stage"] == "execute"
    assert len(report.findall("testcase[@name='test_a']")) == 1
    console = capsys.readouterr().out
    if failure == "pytest":
        assert report.get("failures") == "1" and report.get("errors") == "0"
        assert "1 failed, 1 passed" in console and "0 missing" in console
    else:
        assert report.get("failures") == "0" and report.get("errors") == "1"
        error = report.find("testcase[@name='execute']/error")
        expected = "native-main.xml" if failure in ("truncated", "empty", "utf8") else failure
        assert error is not None and error.text and expected in error.text
        assert "1 missing" in console and "1 passed in" not in console
        assert f"Execution failed (exit {code})" in console


@pytest.mark.parametrize("failure", [False, True])
def test_streaming_suite_no_batch_waits_for_preparation(tmp_path, monkeypatch, failure):
    prepared = tmp_path / "prepared_cases"
    _write(prepared / "ready-0.json", "stale")
    calls = []

    def fake_stage(name, step, **kwargs):
        calls.append(step["stage"])
        assert not (prepared / "ready-0.json").exists()
        if step["stage"] == "prepare":
            if failure:
                return 1, "compile error", 0.1
            _write(prepared / "collection_meta.json", '{"unforked_pass_items": 0, "forked_pass_items": 1}')
            _write(prepared / "prepared.json", "[]")
        else:
            assert (prepared / "prepared.json").is_file()
            assert "--forked" in step["cmd"]
            assert "--stream-batch-size=32" not in step["cmd"]
        return 0, "", 0.1

    monkeypatch.setattr(run_suite, "_run_stage_step", fake_stage)
    status = run_suite.execute_suite(SUITES["st-a2a3-shard-b"], tmp_path, stream_batch_size=32)
    assert calls == (["prepare"] if failure else ["prepare", "execute"])
    assert status == int(failure)
    assert json.loads((tmp_path / "timings.json").read_text())["streaming"]["batch_count"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
