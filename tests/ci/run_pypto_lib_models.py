# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run configured pypto-lib end-to-end model checks and emit standardized CI report bundles."""

import argparse
import json
import os
import re
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.ci.diagnostics import (  # noqa: E402
    DiagnosticsReport,
    clear_report_bundle,
    emit_console_diagnostics,
    run_streaming_command,
    write_json_file,
    write_junit_testsuite,
    write_single_error_junit,
    write_timings_json,
)

DEFAULT_MANIFEST = Path(__file__).with_name("pypto_lib_models.json")
_CI_DEVICES_HEADER_RE = re.compile(r"^#\s*ci:\s*devices=(\d+)\b", re.MULTILINE)


@dataclass(frozen=True)
class ModelSpec:
    """Validated declarative specification for one pypto-lib model check."""

    name: str
    script: str
    platform: str
    devices: int
    queue_timeout_sec: int = 3600
    max_time_sec: int = 1800
    args: tuple[str, ...] = ()


def load_model_manifest(manifest_path: Path, *, platform: str | None = None) -> list[ModelSpec]:
    """Load and validate ``pypto_lib_models.json``."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected non-empty JSON list in {manifest_path}")
    seen, specs = set[str](), list[ModelSpec]()
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid model entry in {manifest_path}: {entry!r}")
        name, script = str(entry.get("name", "")).strip(), str(entry.get("script", "")).strip()
        plat, devices = str(entry.get("platform", "a2a3")).strip(), int(entry.get("devices", 1))
        if not name or name in seen or devices < 1:
            raise ValueError(f"Invalid model spec {name!r} (devices={devices}) in {manifest_path}")
        if not script.endswith(".py") or Path(script).is_absolute() or ".." in Path(script).parts:
            raise ValueError(f"Invalid model script path {script!r} for {name!r}")
        seen.add(name)
        if platform is None or plat == platform:
            q_to, m_to = int(entry.get("queue_timeout_sec", 3600)), int(entry.get("max_time_sec", 1800))
            specs.append(
                ModelSpec(name, script, plat, devices, q_to, m_to, tuple(map(str, entry.get("args", []))))
            )
    if not specs:
        raise ValueError(f"No models matched platform={platform!r} in {manifest_path}")
    return specs


def resolve_and_verify_script(lib_dir: Path, model: ModelSpec, *, require_exists: bool) -> str:
    """Resolve *model.script* inside *lib_dir* and validate any ``# ci: devices=N`` header."""
    cand, rel = lib_dir / model.script, model.script
    if not cand.is_file() and not rel.startswith("models/") and (lib_dir / "models" / rel).is_file():
        cand, rel = lib_dir / "models" / rel, f"models/{rel}"
    if cand.is_file():
        match = _CI_DEVICES_HEADER_RE.search(cand.read_text(encoding="utf-8", errors="replace"))
        if match is not None and int(match.group(1)) != model.devices:
            raise ValueError(
                f"Model {model.name} ({rel}) declares '# ci: devices={int(match.group(1))}', "
                f"manifest specifies devices={model.devices}"
            )
    elif require_exists:
        raise FileNotFoundError(f"Model script not found under {lib_dir}: {model.script}")
    return rel


def build_task_submit_command(
    model: ModelSpec,
    lib_dir: Path,
    rel_script: str,
    *,
    task_submit_device: str,
    activate_script: Path | None = None,
    python_exe: str | None = None,
) -> list[str]:
    """Construct the ``task-submit`` command wrapping one pypto-lib model run."""
    exe, q_lib = shlex.quote(python_exe or sys.executable), shlex.quote(str(lib_dir.resolve()))
    extra = (" " + shlex.join(model.args)) if model.args else ""
    has_act = activate_script is not None and activate_script.is_file()
    act = f"source {shlex.quote(str(activate_script.resolve()))} && " if has_act and activate_script else ""
    inner = (
        f"{act}cd {q_lib} && PYTHONPATH={q_lib}${{PYTHONPATH:+:$PYTHONPATH}} "
        f'{exe} {shlex.quote(rel_script)} -p {shlex.quote(model.platform)} -d "$TASK_DEVICE"{extra}'
    )
    cmd = ["task-submit", "--device", task_submit_device]
    if model.devices > 1:
        cmd += ["--device-num", str(model.devices)]
    return [
        *cmd,
        "--timeout",
        str(model.queue_timeout_sec),
        "--max-time",
        str(model.max_time_sec),
        "--run",
        inner,
    ]


def _write_model_bundle(
    suite_name: str,
    platform: str,
    out_dir: Path,
    models: Sequence[ModelSpec],
    results: Sequence[dict[str, Any]],
    report: DiagnosticsReport,
    total_sec: float,
) -> None:
    items = [
        dict(nodeid=f"{m.script}::{m.name}", declared_skip=False, declared_skip_reason=None, markers=[])
        for m in models
    ]
    write_json_file(
        out_dir / "collected.json", {"suite": suite_name, "total_collected": len(items), "items": items}
    )
    junit_cases: list[dict[str, Any]] = []
    slowest: list[dict[str, Any]] = []
    for r in results:
        cls_name = r["script"][:-3].replace("/", ".")
        case: dict[str, Any] = dict(classname=cls_name, name=r["name"], time_sec=r["time_sec"])
        if not r["passed"]:
            case.update(kind="failure", message=f"exit_code={r['exit_code']}", text=r["output"])
        junit_cases.append(case)
        slowest.append(
            dict(
                nodeid=f"{r['script']}::{r['name']}",
                classname=cls_name,
                name=r["name"],
                time_sec=float(r["time_sec"]),
            )
        )
    write_junit_testsuite(out_dir / "junit.xml", suite_name, junit_cases, total_sec)
    slowest.sort(key=lambda x: (-float(x["time_sec"]), str(x["nodeid"])))
    code = 1 if any(not r["passed"] for r in results) else 0
    write_timings_json(
        out_dir / "timings.json", suite_name, platform, "pr", code, slowest, total_sec=total_sec
    )
    write_json_file(out_dir / "diagnostics.json", report.to_dict())


def _finalize_setup_failure(
    suite_name: str, platform: str, out_dir: Path, exc: BaseException, elapsed: float
) -> int:
    msg, report = f"{type(exc).__name__}: {exc}", DiagnosticsReport(suite=suite_name)
    report.record_failure(f"{suite_name}::setup", msg, category="infra", repo_root=_REPO_ROOT)
    write_json_file(
        out_dir / "collected.json",
        {"suite": suite_name, "total_collected": 0, "items": [], "stage_error": "setup"},
    )
    write_single_error_junit(out_dir / "junit.xml", suite_name, "setup", msg, elapsed)
    write_timings_json(
        out_dir / "timings.json", suite_name, platform, "pr", 1, [], total_sec=elapsed, failed_stage="setup"
    )
    write_json_file(out_dir / "diagnostics.json", report.to_dict())
    emit_console_diagnostics(report)
    return 1


def _plan_models(args: argparse.Namespace) -> tuple[list[ModelSpec], list[tuple[ModelSpec, str, list[str]]]]:
    if args.task_submit_device is not None and not args.task_submit_device.strip():
        raise ValueError("--task-submit-device must not be empty when specified")
    models = load_model_manifest(args.manifest, platform=args.platform)
    env_dev = os.environ.get("DEVICE_ID", "").strip() or "auto"
    dev = args.task_submit_device.strip() if args.task_submit_device is not None else env_dev
    act = (_REPO_ROOT / "activate.sh") if (_REPO_ROOT / "activate.sh").is_file() else None
    planned = []
    for m in models:
        rel = resolve_and_verify_script(args.pypto_lib_dir, m, require_exists=not args.dry_run)
        planned.append(
            (
                m,
                rel,
                build_task_submit_command(
                    m, args.pypto_lib_dir, rel, task_submit_device=dev, activate_script=act
                ),
            )
        )
    return models, planned


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for pypto-lib model execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--pypto-lib-dir", type=Path, default=Path("build/pypto-lib"))
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "build" / "ci" / "pypto-lib-models")
    parser.add_argument("--platform", default="a2a3")
    parser.add_argument("--task-submit-device", default=None)
    parser.add_argument("--suite-name", default="pypto-lib-models")
    parser.add_argument("--dry-run", action="store_true")
    args, start_all = parser.parse_args(argv), time.monotonic()

    if not args.dry_run:
        clear_report_bundle(args.output_dir)
    try:
        models, planned = _plan_models(args)
    except (OSError, ValueError) as exc:
        if args.dry_run:
            raise
        return _finalize_setup_failure(
            args.suite_name,
            args.platform,
            args.output_dir,
            exc,
            round(max(0.0, time.monotonic() - start_all), 3),
        )

    if args.dry_run:
        entries = [
            dict(name=m.name, script=rel, devices=m.devices, cmd=cmd, shell=shlex.join(cmd))
            for m, rel, cmd in planned
        ]
        out_str = str(args.output_dir.resolve())
        print(
            json.dumps(
                {
                    "suite": args.suite_name,
                    "platform": args.platform,
                    "output_dir": out_str,
                    "models": entries,
                },
                indent=2,
            )
        )
        return 0

    report, results, env = DiagnosticsReport(suite=args.suite_name), list[dict[str, Any]](), os.environ.copy()
    lib_res = str(args.pypto_lib_dir.resolve())
    env["PYTHONPATH"] = f"{lib_res}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else lib_res
    try:
        for m, rel, cmd in planned:
            print(f"[ci:{args.suite_name}] Running {m.name} ({rel}, devices={m.devices})", flush=True)
            code, output, elapsed = run_streaming_command(cmd, env=env)
            if code != 0:
                report.record_failure(
                    f"{rel}::{m.name}", output or f"Exited with {code}", exit_code=code, repo_root=_REPO_ROOT
                )
            results.append(
                dict(
                    name=m.name, script=rel, passed=code == 0, exit_code=code, time_sec=elapsed, output=output
                )
            )
    except OSError as exc:
        return _finalize_setup_failure(
            args.suite_name,
            args.platform,
            args.output_dir,
            exc,
            round(max(0.0, time.monotonic() - start_all), 3),
        )

    _write_model_bundle(
        args.suite_name,
        args.platform,
        args.output_dir,
        models,
        results,
        report,
        round(max(0.0, time.monotonic() - start_all), 3),
    )
    emit_console_diagnostics(report)
    return 1 if report.total_failures > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
