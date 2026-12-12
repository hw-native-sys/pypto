# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run configured pypto-lib end-to-end model checks and emit CI report bundles.

Pure Python 3.10+ standard library driver producing ``collected.json``,
``junit.xml``, ``timings.json``, and ``diagnostics.json`` so ``full-result``
aggregates ``pypto-lib-model`` seamlessly alongside pytest suites.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.ci.diagnostics import (  # noqa: E402
    DiagnosticsReport,
    format_github_annotations,
    format_job_digest,
)

DEFAULT_MANIFEST = Path(__file__).with_name("pypto_lib_models.json")
_CI_DEVICES_HEADER_RE = re.compile(r"^#\s*ci:\s*devices=(\d+)\b", re.MULTILINE)
_TAIL_LINES = 400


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
    seen_names: set[str] = set()
    specs: list[ModelSpec] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid model entry in {manifest_path}: {entry!r}")
        name = str(entry.get("name", "")).strip()
        script = str(entry.get("script", "")).strip()
        plat = str(entry.get("platform", "a2a3")).strip()
        devices = int(entry.get("devices", 1))
        if not name or name in seen_names:
            raise ValueError(f"Invalid or duplicate model name {name!r} in {manifest_path}")
        if (
            not script
            or not script.endswith(".py")
            or Path(script).is_absolute()
            or ".." in Path(script).parts
        ):
            raise ValueError(f"Invalid model script path {script!r} for {name!r}")
        if devices < 1:
            raise ValueError(f"Model {name!r} requires devices >= 1, got {devices}")
        seen_names.add(name)
        extra_args = tuple(str(a) for a in entry.get("args", []))
        if platform is None or plat == platform:
            specs.append(
                ModelSpec(
                    name=name,
                    script=script,
                    platform=plat,
                    devices=devices,
                    queue_timeout_sec=int(entry.get("queue_timeout_sec", 3600)),
                    max_time_sec=int(entry.get("max_time_sec", 1800)),
                    args=extra_args,
                )
            )
    if not specs:
        raise ValueError(f"No models matched platform={platform!r} in {manifest_path}")
    return specs


def resolve_and_verify_script(lib_dir: Path, model: ModelSpec, *, require_exists: bool) -> str:
    """Resolve *model.script* inside *lib_dir* and validate any ``# ci: devices=N`` header."""
    candidate = lib_dir / model.script
    rel_script = model.script
    if not candidate.is_file() and not model.script.startswith("models/"):
        alt = lib_dir / "models" / model.script
        if alt.is_file():
            candidate = alt
            rel_script = f"models/{model.script}"

    if candidate.is_file():
        source = candidate.read_text(encoding="utf-8", errors="replace")
        match = _CI_DEVICES_HEADER_RE.search(source)
        if match is not None:
            declared = int(match.group(1))
            if declared != model.devices:
                raise ValueError(
                    f"Model {model.name} ({rel_script}) declares '# ci: devices={declared}' "
                    f"in script header, but manifest specifies devices={model.devices}"
                )
    elif require_exists:
        raise FileNotFoundError(f"Model script not found under {lib_dir}: {model.script}")
    return rel_script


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
    exe = shlex.quote(python_exe or sys.executable)
    quoted_lib = shlex.quote(str(lib_dir.resolve()))
    quoted_script = shlex.quote(rel_script)
    quoted_plat = shlex.quote(model.platform)
    extra = (" " + shlex.join(model.args)) if model.args else ""

    activate_prefix = ""
    if activate_script is not None and activate_script.is_file():
        activate_prefix = f"source {shlex.quote(str(activate_script.resolve()))} && "

    inner = (
        f"{activate_prefix}cd {quoted_lib} && "
        f"PYTHONPATH={quoted_lib}${{PYTHONPATH:+:$PYTHONPATH}} "
        f'{exe} {quoted_script} -p {quoted_plat} -d "$TASK_DEVICE"{extra}'
    )
    cmd = ["task-submit", "--device", task_submit_device]
    if model.devices > 1:
        cmd.extend(["--device-num", str(model.devices)])
    cmd.extend(
        [
            "--timeout",
            str(model.queue_timeout_sec),
            "--max-time",
            str(model.max_time_sec),
            "--run",
            inner,
        ]
    )
    return cmd


def _run_model_command(cmd: Sequence[str], env: dict[str, str]) -> tuple[int, str, float]:
    start = time.monotonic()
    tail: deque[str] = deque(maxlen=_TAIL_LINES)
    with subprocess.Popen(
        cmd,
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
    return code, "".join(tail), round(max(0.0, time.monotonic() - start), 3)


def _write_model_bundle(
    suite_name: str,
    platform: str,
    out_dir: Path,
    models: Sequence[ModelSpec],
    results: Sequence[dict[str, Any]],
    report: DiagnosticsReport,
    total_sec: float,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    collected_items = [
        {
            "nodeid": f"{m.script}::{m.name}",
            "declared_skip": False,
            "declared_skip_reason": None,
            "markers": [],
        }
        for m in models
    ]
    (out_dir / "collected.json").write_text(
        json.dumps(
            {"suite": suite_name, "total_collected": len(collected_items), "items": collected_items},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    failures = sum(1 for r in results if not r["passed"])
    testsuite = ET.Element(
        "testsuite",
        {
            "name": suite_name,
            "tests": str(len(results)),
            "failures": str(failures),
            "errors": "0",
            "skipped": "0",
            "time": f"{total_sec:.3f}",
        },
    )
    for res in results:
        classname = res["script"][:-3].replace("/", ".")
        tc = ET.SubElement(
            testsuite,
            "testcase",
            {"classname": classname, "name": res["name"], "time": f"{res['time_sec']:.3f}"},
        )
        if not res["passed"]:
            fail_el = ET.SubElement(tc, "failure", {"message": f"exit_code={res['exit_code']}"})
            fail_el.text = str(res["output"])[-4000:]
    (out_dir / "junit.xml").write_text(
        ET.tostring(testsuite, encoding="unicode") + "\n",
        encoding="utf-8",
    )

    slowest: list[dict[str, Any]] = [
        {
            "nodeid": f"{r['script']}::{r['name']}",
            "classname": r["script"][:-3].replace("/", "."),
            "name": r["name"],
            "time_sec": float(r["time_sec"]),
        }
        for r in results
    ]
    slowest.sort(key=lambda item: (-float(item["time_sec"]), str(item["nodeid"])))
    exit_code = 1 if failures else 0
    timings = {
        "suite": suite_name,
        "platform": platform,
        "tier": "pr",
        "prebuild_sec": 0.0,
        "prepare_sec": 0.0,
        "execute_sec": total_sec,
        "total_sec": total_sec,
        "exit_code": exit_code,
        "slowest_items": slowest[:20],
    }
    (out_dir / "timings.json").write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")
    (out_dir / "diagnostics.json").write_text(
        json.dumps(report.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for pypto-lib model execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Model manifest JSON path")
    parser.add_argument(
        "--pypto-lib-dir",
        type=Path,
        default=Path("build/pypto-lib"),
        help="Path to pypto-lib checkout",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "build" / "ci" / "pypto-lib-models",
        help="Standardized report bundle output directory",
    )
    parser.add_argument("--platform", default="a2a3", help="Target platform filter (default: a2a3)")
    parser.add_argument(
        "--task-submit-device",
        default=None,
        help="Device argument for task-submit (defaults to $DEVICE_ID if set, else 'auto')",
    )
    parser.add_argument("--suite-name", default="pypto-lib-models", help="Logical suite identifier")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands as JSON and exit 0")
    args = parser.parse_args(argv)

    models = load_model_manifest(args.manifest, platform=args.platform)
    submit_dev = args.task_submit_device or os.environ.get("DEVICE_ID", "").strip() or "auto"
    activate = _REPO_ROOT / "activate.sh"

    planned: list[tuple[ModelSpec, str, list[str]]] = []
    for model in models:
        rel_script = resolve_and_verify_script(
            args.pypto_lib_dir,
            model,
            require_exists=not args.dry_run,
        )
        cmd = build_task_submit_command(
            model,
            args.pypto_lib_dir,
            rel_script,
            task_submit_device=submit_dev,
            activate_script=activate if activate.is_file() else None,
        )
        planned.append((model, rel_script, cmd))

    if args.dry_run:
        payload = {
            "suite": args.suite_name,
            "platform": args.platform,
            "output_dir": str(args.output_dir.resolve()),
            "models": [
                {
                    "name": model.name,
                    "script": rel_script,
                    "devices": model.devices,
                    "cmd": cmd,
                    "shell": shlex.join(cmd),
                }
                for model, rel_script, cmd in planned
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    report = DiagnosticsReport(suite=args.suite_name)
    results: list[dict[str, Any]] = []
    env = os.environ.copy()
    lib_resolved = str(args.pypto_lib_dir.resolve())
    env["PYTHONPATH"] = f"{lib_resolved}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else lib_resolved

    start_all = time.monotonic()
    for model, rel_script, cmd in planned:
        print(
            f"[ci:{args.suite_name}] Running {model.name} ({rel_script}, devices={model.devices})", flush=True
        )
        code, output, elapsed = _run_model_command(cmd, env)
        passed = code == 0
        if not passed:
            report.record_failure(
                nodeid=f"{rel_script}::{model.name}",
                traceback_text=output or f"Model {model.name} exited with status {code}",
                exit_code=code,
                repo_root=_REPO_ROOT,
            )
        results.append(
            {
                "name": model.name,
                "script": rel_script,
                "passed": passed,
                "exit_code": code,
                "time_sec": elapsed,
                "output": output,
            }
        )

    total_sec = round(max(0.0, time.monotonic() - start_all), 3)
    _write_model_bundle(args.suite_name, args.platform, args.output_dir, models, results, report, total_sec)
    print(format_job_digest(report), flush=True)
    if os.environ.get("GITHUB_ACTIONS") == "true" and report.total_failures > 0:
        annotations = format_github_annotations(report)
        if annotations:
            print(annotations, flush=True)
    return 1 if report.total_failures > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
