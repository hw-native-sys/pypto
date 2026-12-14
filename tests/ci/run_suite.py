# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unified two-phase CI pytest suite driver producing standardized report bundles."""

import argparse
import json
import os
import shlex
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.ci.diagnostics import (  # noqa: E402
    DiagnosticsReport,
    classify_command_failure,
    clear_report_bundle,
    emit_console_diagnostics,
    run_streaming_command,
    write_json_file,
    write_single_error_junit,
    write_timings_json,
)
from tests.ci.suites import SUITES, SuiteSpec, get_suite  # noqa: E402

_TIER_TO_ENV: dict[str, str] = {"pr": "pr", "daily": "daily", "opt_in": "manual"}
_write_fallback_junit = write_single_error_junit


def _suite_common_pytest_args(suite: SuiteSpec) -> list[str]:
    args = [
        *suite.targets,
        *(f"--ignore={x}" for x in suite.exclude_targets),
        *(f"--deselect={x}" for x in suite.deselect_targets),
    ]
    if suite.marker_expr:
        args += ["-m", suite.marker_expr]
    if suite.keyword_expr:
        args += ["-k", suite.keyword_expr]
    if suite.platform not in ("host", "codegen"):
        args.append(f"--platform={suite.platform}")
    if suite.codegen_only:
        args.append("--codegen-only")
    if suite.require_ptoas:
        args.append("--require-ptoas")
    return args


def _prebuild_hook_command(hook: str, out_dir: Path, python_exe: str) -> list[str]:
    if hook == "vpto_reg_extended":
        return [
            python_exe,
            "tests/st/runtime/vpto/test_reg_extended_onboard.py",
            "--build",
            str(out_dir / "reg"),
        ]
    raise ValueError(f"Unknown prebuild hook {hook!r}")


def build_suite_plan(
    suite: SuiteSpec,
    out_dir: Path,
    *,
    task_submit_device: str | None = None,
    extra_pytest_args: Sequence[str] = (),
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Construct the ordered execution stages and environment overrides for *suite*."""
    if task_submit_device is not None and not task_submit_device.strip():
        raise ValueError("--task-submit-device must not be empty when specified")
    exe, resolved_out = python_exe or sys.executable, out_dir.resolve()
    prepared_dir = resolved_out / "prepared_cases"
    has_two_phase = suite.precompile_workers > 0 and suite.device_workers > 0

    env_overrides = dict(suite.extra_env)
    env_overrides.setdefault("PYPTO_CI_TIER", _TIER_TO_ENV[suite.tier])
    if "vpto_reg_extended" in suite.prebuild_hooks:
        env_overrides["PYPTO_REG_EXTENDED_ARTIFACTS"] = str(resolved_out / "reg")
        env_overrides["PYPTO_VPTO_RUNTIME_OUTPUT"] = str(resolved_out / "vf")

    stages: list[dict[str, Any]] = []
    for hook in suite.prebuild_hooks:
        cmd = _prebuild_hook_command(hook, resolved_out, exe)
        stages.append(dict(stage="prebuild", name=hook, cmd=cmd, shell=shlex.join(cmd)))

    pytest_base = [exe, "-m", "pytest", *_suite_common_pytest_args(suite)]
    merged_extra = [*suite.extra_pytest_args, *extra_pytest_args]
    if has_two_phase:
        prep_flags = [f"--prepared-cases={prepared_dir}", f"--precompile-workers={suite.precompile_workers}"]
        prep_cmd = [
            *pytest_base,
            "--collect-only",
            "-q",
            *prep_flags,
            "--strict-case-discovery",
            *merged_extra,
        ]
        stages.append(dict(stage="prepare", name="prepare_cases", cmd=prep_cmd, shell=shlex.join(prep_cmd)))

    exec_cmd = [
        *pytest_base,
        *"-p pytest_ci_progress --tb=short -rfE".split(),
        f"--ci-suite-name={suite.name}",
    ]
    for flag, fname in (
        ("junitxml", "junit.xml"),
        ("ci-collected-json", "collected.json"),
        ("ci-diagnostics-json", "diagnostics.json"),
    ):
        exec_cmd.append(f"--{flag}={resolved_out / fname}")
    if has_two_phase:
        exec_cmd += [f"--prepared-cases={prepared_dir}", "--strict-case-discovery"]
    elif suite.precompile_workers > 0:
        exec_cmd += [f"--precompile-workers={suite.precompile_workers}", "--strict-case-discovery"]
    if suite.forked:
        exec_cmd.append("--forked")
    if suite.device_workers > 0:
        exec_cmd += [
            f"--device-workers={suite.device_workers}",
            f"--cards-per-worker={suite.cards_per_worker}",
        ]
        exec_cmd += [
            f"--task-queue-timeout={suite.queue_timeout_sec}",
            f"--task-max-time={suite.max_time_sec}",
        ]
        if task_submit_device is not None:
            exec_cmd.append(f"--task-submit-device={task_submit_device.strip()}")
    elif suite.host_workers > 0:
        exec_cmd += ["-n", str(suite.host_workers)]
    exec_cmd.extend(merged_extra)
    stages.append(dict(stage="execute", name=suite.name, cmd=exec_cmd, shell=shlex.join(exec_cmd)))

    plan: dict[str, Any] = dict(
        suite=suite.name, tier=suite.tier, platform=suite.platform, output_dir=str(resolved_out)
    )
    plan.update(requires_torch_npu=suite.requires_torch_npu, env=env_overrides, commands=stages)
    return plan


def _build_subprocess_env(plan_env: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    existing_py = env.get("PYTHONPATH", "")
    parts = [
        str(_REPO_ROOT / ".github" / "scripts"),
        str(_REPO_ROOT),
        *([existing_py] if existing_py else []),
    ]
    env["PYTHONPATH"] = ":".join(parts)
    for key, val in plan_env.items():
        if not (key == "PYPTO_CI_TIER" and env.get("PYPTO_CI_TIER")):
            env[key] = val
    return env


def parse_slowest_junit_items(junit_path: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    """Extract top slowest testcases from a JUnit XML file."""
    if not junit_path.is_file():
        return []
    try:
        root = ET.parse(junit_path).getroot()
    except ET.ParseError:
        return []
    items: list[dict[str, Any]] = []
    for elem in root.iter("testcase"):
        classname, name = elem.attrib.get("classname", ""), elem.attrib.get("name", "")
        try:
            duration = float(elem.attrib.get("time", "0") or 0.0)
        except ValueError:
            duration = 0.0
        nodeid = f"{classname}::{name}" if classname else name
        items.append(dict(nodeid=nodeid, classname=classname, name=name, time_sec=round(duration, 4)))
    items.sort(key=lambda item: (-item["time_sec"], item["nodeid"]))
    return items[:limit]


def _ensure_artifacts_after_run(
    suite: SuiteSpec,
    out_dir: Path,
    failed_stage: str | None,
    failed_cmd: Sequence[str] | None,
    exit_code: int,
    tail_output: str,
    stage_elapsed: float,
) -> tuple[DiagnosticsReport, bool]:
    """Guarantee ``collected.json``, ``junit.xml``, and ``diagnostics.json`` exist on disk."""
    collected_path, junit_path, diag_path = (
        out_dir / "collected.json",
        out_dir / "junit.xml",
        out_dir / "diagnostics.json",
    )
    if not collected_path.is_file():
        col_payload: dict[str, Any] = {"suite": suite.name, "total_collected": 0, "items": []}
        if exit_code != 0:
            col_payload["stage_error"] = failed_stage or "execute"
        write_json_file(collected_path, col_payload)

    report: DiagnosticsReport | None = None
    if diag_path.is_file():
        try:
            report = DiagnosticsReport.from_dict(json.loads(diag_path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            report = None

    wrote_fallback = report is None or (
        exit_code != 0 and report.total_failures == 0 and failed_cmd is not None
    )
    if wrote_fallback:
        if exit_code != 0 and failed_cmd is not None:
            nid = f"{suite.name}::{failed_stage or 'execute'}"
            fallback = classify_command_failure(
                suite.name, failed_cmd, exit_code, tail_output, nodeid=nid, repo_root=_REPO_ROOT
            )
            if report is None:
                report = fallback
            else:
                report.clusters.extend(fallback.clusters)
        else:
            report = DiagnosticsReport(suite=suite.name)
        write_json_file(diag_path, report.to_dict())

    if not junit_path.is_file() and exit_code != 0:
        _write_fallback_junit(junit_path, suite.name, failed_stage or "execute", tail_output, stage_elapsed)
    assert report is not None
    return report, wrote_fallback


def format_suites_table() -> str:
    """Format all registered suites as an aligned plain-text table."""
    rows: list[tuple[str, str, str, str, str]] = []
    for spec in SUITES.values():
        workers = (
            f"dev={spec.device_workers}x{spec.cards_per_worker}"
            if spec.device_workers > 0
            else (f"host={spec.host_workers}" if spec.host_workers > 0 else "serial")
        )
        tag = " (supp)" if spec.is_supplementary else ""
        rows.append((spec.name + tag, spec.tier, spec.platform, workers, ", ".join(spec.targets[:3])))
    headers = ("Suite", "Tier", "Platform", "Workers", "Primary Targets")
    w = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(4)]
    hdr = "  ".join(f"{headers[i]:<{w[i]}}" for i in range(4)) + f"  {headers[4]}"
    body = ["  ".join(f"{r[i]:<{w[i]}}" for i in range(4)) + f"  {r[4]}" for r in rows]
    return "\n".join([hdr, "-" * len(hdr), *body])


def execute_suite(
    suite: SuiteSpec,
    out_dir: Path,
    *,
    task_submit_device: str | None = None,
    extra_pytest_args: Sequence[str] = (),
) -> int:
    """Execute *suite* through prebuild, preparation, execution, and artifact finalization."""
    resolved_out = out_dir.resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    clear_report_bundle(resolved_out)
    shutil.rmtree(resolved_out / "prepared_cases", ignore_errors=True)
    if "vpto_reg_extended" in suite.prebuild_hooks:
        (resolved_out / "reg").mkdir(parents=True, exist_ok=True)
        (resolved_out / "vf").mkdir(parents=True, exist_ok=True)

    plan = build_suite_plan(
        suite, resolved_out, task_submit_device=task_submit_device, extra_pytest_args=extra_pytest_args
    )
    env, stage_sec = _build_subprocess_env(plan["env"]), {"prebuild": 0.0, "prepare": 0.0, "execute": 0.0}
    total_start = time.monotonic()
    exit_code, failed_stage, failed_cmd, last_out, last_elapsed = 0, None, None, "", 0.0

    for step in plan["commands"]:
        stage, cmd = str(step["stage"]), list(step["cmd"])
        print(f"[ci:{suite.name}] Stage '{stage}': {step['shell']}", flush=True)
        code, output, elapsed = run_streaming_command(cmd, env=env, cwd=_REPO_ROOT)
        bucket = stage if stage in stage_sec else "execute"
        stage_sec[bucket] = round(stage_sec[bucket] + elapsed, 3)
        if code != 0:
            exit_code, failed_stage, failed_cmd, last_out, last_elapsed = code, stage, cmd, output, elapsed
            break

    total_sec = round(max(0.0, time.monotonic() - total_start), 3)
    report, wrote_fallback = _ensure_artifacts_after_run(
        suite, resolved_out, failed_stage, failed_cmd, exit_code, last_out, last_elapsed
    )
    slowest = parse_slowest_junit_items(resolved_out / "junit.xml", limit=20)
    write_timings_json(
        resolved_out / "timings.json",
        suite.name,
        suite.platform,
        suite.tier,
        exit_code,
        slowest,
        stage_sec=stage_sec,
        total_sec=total_sec,
        failed_stage=failed_stage,
    )
    if wrote_fallback:
        emit_console_diagnostics(report)
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for listing, dry-running, or executing a declarative CI suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--task-submit-device", default=None)
    parser.add_argument("--extra-pytest-arg", action="append", default=[])
    args = parser.parse_args(argv)

    if args.list:
        print(format_suites_table())
        return 0
    if not args.suite:
        parser.error("--suite is required unless --list is specified")
    try:
        suite = get_suite(args.suite)
    except KeyError as exc:
        parser.error(str(exc))

    out_dir = args.output_dir or (_REPO_ROOT / "build" / "ci" / suite.name)
    if args.dry_run:
        plan = build_suite_plan(
            suite,
            out_dir,
            task_submit_device=args.task_submit_device,
            extra_pytest_args=args.extra_pytest_arg,
        )
        print(json.dumps(plan, indent=2))
        return 0
    return execute_suite(
        suite, out_dir, task_submit_device=args.task_submit_device, extra_pytest_args=args.extra_pytest_arg
    )


if __name__ == "__main__":
    raise SystemExit(main())
