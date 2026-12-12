# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unified two-phase CI pytest suite driver producing standardized report bundles.

Pure Python 3.10+ standard library CLI invoked as:
    python -m tests.ci.run_suite --suite <name> [--output-dir ...] [--dry-run] [--list]
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.ci.diagnostics import (  # noqa: E402
    DiagnosticsReport,
    classify_command_failure,
    format_github_annotations,
    format_job_digest,
)
from tests.ci.suites import SUITES, SuiteSpec, get_suite  # noqa: E402

_TIER_TO_ENV: dict[str, str] = {
    "pr": "pr",
    "daily": "daily",
    "opt_in": "manual",
}
_TAIL_LINE_LIMIT = 400


def _suite_common_pytest_args(suite: SuiteSpec) -> list[str]:
    args: list[str] = list(suite.targets)
    for excluded in suite.exclude_targets:
        args.append(f"--ignore={excluded}")
    if suite.marker_expr:
        args.extend(["-m", suite.marker_expr])
    if suite.keyword_expr:
        args.extend(["-k", suite.keyword_expr])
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
    exe = python_exe or sys.executable
    resolved_out = out_dir.resolve()
    prepared_dir = resolved_out / "prepared_cases"
    has_two_phase = suite.precompile_workers > 0 and suite.device_workers > 0

    env_overrides: dict[str, str] = dict(suite.extra_env)
    env_overrides.setdefault("PYPTO_CI_TIER", _TIER_TO_ENV[suite.tier])
    if "vpto_reg_extended" in suite.prebuild_hooks:
        env_overrides["PYPTO_REG_EXTENDED_ARTIFACTS"] = str(resolved_out / "reg")
        env_overrides["PYPTO_VPTO_RUNTIME_OUTPUT"] = str(resolved_out / "vf")

    stages: list[dict[str, Any]] = []
    for hook in suite.prebuild_hooks:
        cmd = _prebuild_hook_command(hook, resolved_out, exe)
        stages.append({"stage": "prebuild", "name": hook, "cmd": cmd, "shell": shlex.join(cmd)})

    common = _suite_common_pytest_args(suite)
    merged_extra = [*suite.extra_pytest_args, *extra_pytest_args]

    if has_two_phase:
        prep_cmd = [
            exe,
            "-m",
            "pytest",
            *common,
            "--collect-only",
            "-q",
            f"--prepared-cases={prepared_dir}",
            f"--precompile-workers={suite.precompile_workers}",
            "--strict-case-discovery",
            *merged_extra,
        ]
        stages.append(
            {"stage": "prepare", "name": "prepare_cases", "cmd": prep_cmd, "shell": shlex.join(prep_cmd)}
        )

    exec_cmd = [
        exe,
        "-m",
        "pytest",
        *common,
        "-p",
        "pytest_ci_progress",
        "--tb=short",
        "-rfE",
        f"--junitxml={resolved_out / 'junit.xml'}",
        f"--ci-collected-json={resolved_out / 'collected.json'}",
        f"--ci-diagnostics-json={resolved_out / 'diagnostics.json'}",
        f"--ci-suite-name={suite.name}",
    ]
    if has_two_phase:
        exec_cmd.extend([f"--prepared-cases={prepared_dir}", "--strict-case-discovery"])
    elif suite.precompile_workers > 0:
        exec_cmd.extend([f"--precompile-workers={suite.precompile_workers}", "--strict-case-discovery"])

    if suite.forked:
        exec_cmd.append("--forked")

    if suite.device_workers > 0:
        exec_cmd.extend(
            [
                f"--device-workers={suite.device_workers}",
                f"--cards-per-worker={suite.cards_per_worker}",
                f"--task-queue-timeout={suite.queue_timeout_sec}",
                f"--task-max-time={suite.max_time_sec}",
            ]
        )
        if task_submit_device:
            exec_cmd.append(f"--task-submit-device={task_submit_device}")
    elif suite.host_workers > 0:
        exec_cmd.extend(["-n", str(suite.host_workers)])

    exec_cmd.extend(merged_extra)
    stages.append({"stage": "execute", "name": suite.name, "cmd": exec_cmd, "shell": shlex.join(exec_cmd)})

    return {
        "suite": suite.name,
        "tier": suite.tier,
        "platform": suite.platform,
        "output_dir": str(resolved_out),
        "requires_torch_npu": suite.requires_torch_npu,
        "env": env_overrides,
        "commands": stages,
    }


def _build_subprocess_env(plan_env: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    scripts_dir = str(_REPO_ROOT / ".github" / "scripts")
    root_dir = str(_REPO_ROOT)
    existing_py = env.get("PYTHONPATH", "")
    parts = [scripts_dir, root_dir, *([existing_py] if existing_py else [])]
    env["PYTHONPATH"] = ":".join(parts)
    for key, val in plan_env.items():
        if key == "PYPTO_CI_TIER" and env.get("PYPTO_CI_TIER"):
            continue
        env[key] = val
    return env


def _run_streaming(cmd: Sequence[str], env: dict[str, str], cwd: Path) -> tuple[int, str, float]:
    start = time.monotonic()
    tail: deque[str] = deque(maxlen=_TAIL_LINE_LIMIT)
    with subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line)
        code = proc.wait()
    elapsed = round(max(0.0, time.monotonic() - start), 3)
    return code, "".join(tail), elapsed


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
        classname = elem.attrib.get("classname", "")
        name = elem.attrib.get("name", "")
        try:
            duration = float(elem.attrib.get("time", "0") or 0.0)
        except ValueError:
            duration = 0.0
        nodeid = f"{classname}::{name}" if classname else name
        items.append(
            {
                "nodeid": nodeid,
                "classname": classname,
                "name": name,
                "time_sec": round(duration, 4),
            }
        )
    items.sort(key=lambda item: (-item["time_sec"], item["nodeid"]))
    return items[:limit]


def _write_fallback_junit(
    junit_path: Path, suite_name: str, stage: str, message: str, elapsed: float
) -> None:
    testsuite = ET.Element(
        "testsuite",
        {
            "name": suite_name,
            "tests": "1",
            "failures": "0",
            "errors": "1",
            "skipped": "0",
            "time": f"{elapsed:.3f}",
        },
    )
    testcase = ET.SubElement(
        testsuite,
        "testcase",
        {"classname": f"ci.{suite_name}", "name": stage, "time": f"{elapsed:.3f}"},
    )
    err = ET.SubElement(testcase, "error", {"message": f"{stage} stage failed"})
    err.text = message[-4000:]
    junit_path.write_text(ET.tostring(testsuite, encoding="unicode") + "\n", encoding="utf-8")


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
    collected_path = out_dir / "collected.json"
    junit_path = out_dir / "junit.xml"
    diag_path = out_dir / "diagnostics.json"

    if not collected_path.is_file():
        collected_path.write_text(
            json.dumps({"suite": suite.name, "total_collected": 0, "items": []}, indent=2) + "\n",
            encoding="utf-8",
        )

    wrote_fallback_diag = False
    report: DiagnosticsReport | None = None
    if diag_path.is_file():
        try:
            report = DiagnosticsReport.from_dict(json.loads(diag_path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            report = None

    if report is None:
        wrote_fallback_diag = True
        if exit_code != 0 and failed_cmd is not None:
            report = classify_command_failure(
                suite.name,
                failed_cmd,
                exit_code,
                tail_output,
                nodeid=f"{suite.name}::{failed_stage or 'execute'}",
                repo_root=_REPO_ROOT,
            )
        else:
            report = DiagnosticsReport(suite=suite.name)
        diag_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    elif exit_code != 0 and report.total_failures == 0 and failed_cmd is not None:
        wrote_fallback_diag = True
        fallback = classify_command_failure(
            suite.name,
            failed_cmd,
            exit_code,
            tail_output,
            nodeid=f"{suite.name}::{failed_stage or 'execute'}",
            repo_root=_REPO_ROOT,
        )
        for cluster in fallback.clusters:
            report.clusters.append(cluster)
        diag_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    if not junit_path.is_file() and exit_code != 0:
        _write_fallback_junit(junit_path, suite.name, failed_stage or "execute", tail_output, stage_elapsed)

    return report, wrote_fallback_diag


def format_suites_table() -> str:
    """Format all registered suites as an aligned plain-text table."""
    rows: list[tuple[str, str, str, str, str]] = []
    for spec in SUITES.values():
        if spec.device_workers > 0:
            workers = f"dev={spec.device_workers}x{spec.cards_per_worker}"
        elif spec.host_workers > 0:
            workers = f"host={spec.host_workers}"
        else:
            workers = "serial"
        tag = " (supp)" if spec.is_supplementary else ""
        rows.append((spec.name + tag, spec.tier, spec.platform, workers, ", ".join(spec.targets[:3])))

    headers = ("Suite", "Tier", "Platform", "Workers", "Primary Targets")
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(4)]
    header_line = (
        f"{headers[0]:<{widths[0]}}  {headers[1]:<{widths[1]}}  "
        f"{headers[2]:<{widths[2]}}  {headers[3]:<{widths[3]}}  {headers[4]}"
    )
    sep_line = "-" * len(header_line)
    body = [
        f"{r[0]:<{widths[0]}}  {r[1]:<{widths[1]}}  {r[2]:<{widths[2]}}  {r[3]:<{widths[3]}}  {r[4]}"
        for r in rows
    ]
    return "\n".join([header_line, sep_line, *body])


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
    for stale_name in ("collected.json", "junit.xml", "timings.json", "diagnostics.json"):
        (resolved_out / stale_name).unlink(missing_ok=True)
    shutil.rmtree(resolved_out / "prepared_cases", ignore_errors=True)
    if "vpto_reg_extended" in suite.prebuild_hooks:
        (resolved_out / "reg").mkdir(parents=True, exist_ok=True)
        (resolved_out / "vf").mkdir(parents=True, exist_ok=True)

    plan = build_suite_plan(
        suite,
        resolved_out,
        task_submit_device=task_submit_device,
        extra_pytest_args=extra_pytest_args,
    )
    env = _build_subprocess_env(plan["env"])

    prebuild_sec = 0.0
    prepare_sec = 0.0
    execute_sec = 0.0
    total_start = time.monotonic()
    exit_code = 0
    failed_stage: str | None = None
    failed_cmd: list[str] | None = None
    last_output = ""
    last_elapsed = 0.0

    for step in plan["commands"]:
        stage = str(step["stage"])
        cmd = list(step["cmd"])
        print(f"[ci:{suite.name}] Stage '{stage}': {step['shell']}", flush=True)
        code, output, elapsed = _run_streaming(cmd, env, _REPO_ROOT)
        if stage == "prebuild":
            prebuild_sec = round(prebuild_sec + elapsed, 3)
        elif stage == "prepare":
            prepare_sec = round(prepare_sec + elapsed, 3)
        else:
            execute_sec = round(execute_sec + elapsed, 3)

        if code != 0:
            exit_code = code
            failed_stage = stage
            failed_cmd = cmd
            last_output = output
            last_elapsed = elapsed
            break

    total_sec = round(max(0.0, time.monotonic() - total_start), 3)
    report, wrote_fallback = _ensure_artifacts_after_run(
        suite,
        resolved_out,
        failed_stage,
        failed_cmd,
        exit_code,
        last_output,
        last_elapsed,
    )

    timings = {
        "suite": suite.name,
        "platform": suite.platform,
        "tier": suite.tier,
        "prebuild_sec": prebuild_sec,
        "prepare_sec": prepare_sec,
        "execute_sec": execute_sec,
        "total_sec": total_sec,
        "exit_code": exit_code,
        "slowest_items": parse_slowest_junit_items(resolved_out / "junit.xml", limit=20),
    }
    (resolved_out / "timings.json").write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")

    if wrote_fallback:
        print(format_job_digest(report), flush=True)
        if os.environ.get("GITHUB_ACTIONS") == "true" and report.total_failures > 0:
            annotations = format_github_annotations(report)
            if annotations:
                print(annotations, flush=True)

    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for listing, dry-running, or executing a declarative CI suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", help="Registered suite name from tests/ci/suites.py")
    parser.add_argument("--output-dir", type=Path, default=None, help="Report output directory")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands as JSON and exit 0")
    parser.add_argument("--list", action="store_true", help="Print registered suites table and exit 0")
    parser.add_argument(
        "--task-submit-device",
        default=None,
        help="Optional value forwarded to --task-submit-device for device suites",
    )
    parser.add_argument(
        "--extra-pytest-arg",
        action="append",
        default=[],
        help="Additional argument forwarded to pytest (repeatable)",
    )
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
        suite,
        out_dir,
        task_submit_device=args.task_submit_device,
        extra_pytest_args=args.extra_pytest_arg,
    )


if __name__ == "__main__":
    raise SystemExit(main())
