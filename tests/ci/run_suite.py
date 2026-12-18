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
import ctypes
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.ci.bundle import (  # noqa: E402
    clear_report_bundle,
    run_streaming_command,
    sanitize_xml_text,
    write_single_error_junit,
    write_timings_json,
)
from tests.ci.suites import SUITES, SuiteSpec, get_suite  # noqa: E402

_TIER_TO_ENV: dict[str, str] = {"pr": "pr", "daily": "daily", "opt_in": "manual"}
_FORKED_PASS_MARKER_EXPR = "isolated_process or dfx"
_PYTEST_NO_TESTS_COLLECTED = 5
_DURING_PREPARE = {
    "st-a2a3-shard-a": "st-a2a3-isolated",
    "st-a2a3-dist": "st-a2a3-multicard",
}
_write_fallback_junit = write_single_error_junit


def _combine_marker_expr(base_expr: str | None, extra_expr: str) -> str:
    return f"({base_expr}) and ({extra_expr})" if base_expr else extra_expr


def _suite_common_pytest_args(suite: SuiteSpec, *, marker_override: str | None = None) -> list[str]:
    args = [
        *suite.targets,
        *(f"--ignore={x}" for x in suite.exclude_targets),
        *(f"--deselect={x}" for x in suite.deselect_targets),
    ]
    marker_expr = suite.marker_expr if marker_override is None else marker_override
    if marker_expr:
        args += ["-m", marker_expr]
    if suite.keyword_expr:
        args += ["-k", suite.keyword_expr]
    if suite.platform not in ("host", "codegen"):
        args.append(f"--platform={suite.platform}")
    if suite.codegen_only:
        args.append("--codegen-only")
    if suite.require_ptoas:
        args.append("--require-ptoas")
    return args


def _build_execute_cmd(  # noqa: PLR0913
    suite: SuiteSpec,
    resolved_out: Path,
    *,
    junit_path: Path,
    task_submit_device: str | None,
    merged_extra: Sequence[str],
    python_exe: str,
    marker_override: str | None = None,
    forked_override: bool | None = None,
) -> list[str]:
    prepared_dir = resolved_out / "prepared_cases"
    has_two_phase = suite.precompile_workers > 0 and suite.device_workers > 0
    use_forked = suite.forked if forked_override is None else forked_override
    exec_cmd = [
        python_exe,
        "-m",
        "pytest",
        *_suite_common_pytest_args(suite, marker_override=marker_override),
        *"-p pytest_ci_progress --tb=short -rfE".split(),
        f"--junitxml={junit_path}",
    ]
    if has_two_phase:
        exec_cmd += [f"--prepared-cases={prepared_dir}", "--strict-case-discovery"]
    elif suite.precompile_workers > 0:
        exec_cmd += [f"--precompile-workers={suite.precompile_workers}", "--strict-case-discovery"]
    if use_forked:
        exec_cmd.append("--forked")
    if suite.device_workers > 0:
        exec_cmd += [
            f"--device-workers={suite.device_workers}",
            f"--cards-per-worker={suite.cards_per_worker}",
            f"--task-queue-timeout={suite.queue_timeout_sec}",
            f"--task-max-time={suite.max_time_sec}",
        ]
        if task_submit_device is not None:
            exec_cmd.append(f"--task-submit-device={task_submit_device.strip()}")
    elif suite.host_workers > 0:
        exec_cmd += ["-n", str(suite.host_workers)]
    exec_cmd.extend(merged_extra)
    return exec_cmd


def _prebuild_hook_command(hook: str, out_dir: Path, python_exe: str) -> list[str]:
    del out_dir
    if hook == "verify_sim_toolchain":
        script = "; ".join(
            (
                "import shutil, simpler_setup, subprocess",
                "assert shutil.which('g++-15'), 'g++-15 not found on PATH'",
                "subprocess.run(['g++-15', '--version'], check=True)",
            )
        )
        return [python_exe, "-c", script]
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
    env_overrides["PYPTO_CI_SUITE_NAME"] = suite.name
    if suite.name == "st-a5-onboard":
        env_overrides.setdefault("PYPTO_VPTO_RUNTIME_OUTPUT", str(resolved_out / "vf"))
    if suite.name == "st-a5-dist-optin":
        env_overrides.setdefault("ASCEND_PROCESS_LOG_PATH", str(resolved_out / "ascend"))

    stages: list[dict[str, Any]] = []
    for hook in suite.prebuild_hooks:
        cmd = _prebuild_hook_command(hook, resolved_out, exe)
        stages.append(dict(stage="prebuild", name=hook, cmd=cmd, shell=shlex.join(cmd)))

    pytest_base = [exe, "-m", "pytest", *_suite_common_pytest_args(suite)]
    merged_extra = [*suite.extra_pytest_args, *extra_pytest_args]
    if has_two_phase:
        prep_flags = [f"--prepared-cases={prepared_dir}", f"--precompile-workers={suite.precompile_workers}"]
        if suite.name == "st-a2a3-shard-a":
            prep_flags.append("--pipeline-golden")
        # Collection does not reserve devices. Tell it how many ranks each
        # consumer can run so it doesn't build cases that worker must skip.
        if suite.cards_per_worker > 1:
            prep_flags += [
                f"--device-workers={suite.device_workers}",
                f"--cards-per-worker={suite.cards_per_worker}",
            ]
        prep_cmd = [
            *pytest_base,
            "--collect-only",
            "-q",
            *prep_flags,
            "--strict-case-discovery",
            *merged_extra,
        ]
        stages.append(dict(stage="prepare", name="prepare_cases", cmd=prep_cmd, shell=shlex.join(prep_cmd)))

    exec_cmd = _build_execute_cmd(
        suite,
        resolved_out,
        junit_path=resolved_out / "junit.xml",
        task_submit_device=task_submit_device,
        merged_extra=merged_extra,
        python_exe=exe,
    )
    stages.append(dict(stage="execute", name=suite.name, cmd=exec_cmd, shell=shlex.join(exec_cmd)))

    return dict(
        suite=suite.name,
        tier=suite.tier,
        platform=suite.platform,
        output_dir=str(resolved_out),
        requires_torch_npu=suite.requires_torch_npu,
        env=env_overrides,
        commands=stages,
    )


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
    exit_code: int,
    tail_output: str,
    stage_elapsed: float,
) -> None:
    """Guarantee ``junit.xml`` exists on disk even when an early stage fails before pytest finishes."""
    junit_path = out_dir / "junit.xml"
    pre_exec_fail = failed_stage in ("prebuild", "prepare")
    if (pre_exec_fail or not junit_path.is_file()) and exit_code != 0:
        _write_fallback_junit(junit_path, suite.name, failed_stage or "execute", tail_output, stage_elapsed)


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


_OPAQUE_PTR_PROBE_IR = (
    "define void @f(ptr %p) {\n  %v = load i32, ptr %p\n  store i32 %v, ptr %p\n  ret void\n}\n"
)


def _isolate_no_ptoas_env(env: dict[str, str], empty_ptoas_dir: Path) -> None:
    """Point ``PTOAS_ROOT`` at an empty dir and strip unpinned ``ptoas`` dirs from ``PATH``."""
    empty_ptoas_dir.mkdir(parents=True, exist_ok=True)
    env["PTOAS_ROOT"] = str(empty_ptoas_dir)
    toolchain_root = env.get("PYPTO_TOOLCHAIN") or env.get("_PYPTO_TOOLCHAIN") or ""
    kept: list[str] = []
    for entry in env.get("PATH", "").split(":"):
        if not entry:
            continue
        in_toolchain = bool(toolchain_root and entry.startswith(f"{toolchain_root}/"))
        if entry not in ("/bin", "/usr/bin", "/usr/local/bin") and not in_toolchain:
            cand = Path(entry) / "ptoas"
            if cand.is_file() and os.access(cand, os.X_OK):
                continue
        kept.append(entry)
    env["PATH"] = ":".join(kept)


def _clang_supports_opaque_ptr(exe: str, env: dict[str, str]) -> bool:
    with tempfile.TemporaryDirectory() as td:
        ll_path, so_path = Path(td) / "p.ll", Path(td) / "p.so"
        ll_path.write_text(_OPAQUE_PTR_PROBE_IR, encoding="utf-8")
        res = subprocess.run(
            [exe, "-shared", "-fPIC", "-O2", str(ll_path), "-o", str(so_path)],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if res.returncode != 0:
            return False
        try:
            fn = ctypes.CDLL(str(so_path)).f
            val = ctypes.c_int32(42)
            fn(ctypes.byref(val))
            return val.value == 42
        except OSError:
            return False


def _probe_opaque_pointer_clang_path(
    env: dict[str, str], *, temp_root: Path | None = None
) -> tuple[str, list[Path]]:
    """Ensure ``clang`` on ``PATH`` supports LLVM 15+ opaque pointers, or mask legacy ``clang``."""
    raw_path = env.get("PATH", "")
    cur = shutil.which("clang", path=raw_path)
    if cur and _clang_supports_opaque_ptr(cur, env):
        return raw_path, []

    base_tmp = str(temp_root) if temp_root is not None else (env.get("RUNNER_TEMP") or None)
    candidates: list[str | None] = [shutil.which(f"clang-{v}", path=raw_path) for v in range(21, 14, -1)]
    for tidy in ("clang-tidy-18", "clang-tidy"):
        found = shutil.which(tidy, path=raw_path)
        if found:
            candidates.append(str(Path(found).resolve().parent / "clang"))
    for pat in ("/usr/lib/llvm-*/bin/clang", "/usr/local/*llvm*/bin/clang", "/opt/*llvm*/bin/clang"):
        candidates.extend(sorted(glob.glob(pat), reverse=True))
    conda = env.get("CONDA_ROOT", "")
    if conda:
        candidates.extend([f"{conda}/bin/clang", *glob.glob(f"{conda}/envs/*/bin/clang")])

    for cand in dict.fromkeys(candidates):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            wrap_dir = Path(tempfile.mkdtemp(prefix="pypto-clang-wrap-", dir=base_tmp))
            wrap = wrap_dir / "clang"
            wrap.write_text(f'#!/usr/bin/env bash\nexec {shlex.quote(cand)} "$@"\n', encoding="utf-8")
            wrap.chmod(0o755)
            if _clang_supports_opaque_ptr(str(wrap), env):
                return f"{wrap_dir}:{raw_path}" if raw_path else str(wrap_dir), [wrap_dir]
            shutil.rmtree(wrap_dir, ignore_errors=True)

    working_path = raw_path
    shim_dirs: list[Path] = []
    seen_bad: set[str] = set()
    while True:
        found_clang = shutil.which("clang", path=working_path)
        if not found_clang:
            return working_path, shim_dirs
        probe_env = {**env, "PATH": working_path}
        if _clang_supports_opaque_ptr(found_clang, probe_env):
            return working_path, shim_dirs
        bad_real = os.path.realpath(os.path.dirname(found_clang))
        if bad_real in seen_bad:
            parts = [p for p in working_path.split(":") if p and os.path.realpath(p) != bad_real]
            working_path = ":".join(dict.fromkeys(parts))
            continue
        seen_bad.add(bad_real)
        shim_dir = Path(tempfile.mkdtemp(prefix="pypto-no-legacy-clang-", dir=base_tmp))
        shim_dirs.append(shim_dir)
        for entry in os.listdir(bad_real):
            if entry != "clang":
                os.symlink(os.path.join(bad_real, entry), shim_dir / entry)
        parts = [
            str(shim_dir) if p and os.path.realpath(p) == bad_real else p for p in working_path.split(":")
        ]
        working_path = ":".join(dict.fromkeys(p for p in parts if p))


def _merge_junit_xml_files(sources: Sequence[Path], dest: Path, suite_name: str) -> None:
    """Merge per-pass pytest JUnit XML files into *dest*."""
    suites: list[ET.Element] = []
    for src in sources:
        if not src.is_file():
            continue
        root = ET.fromstring(sanitize_xml_text(src.read_text(encoding="utf-8")))
        suites.extend([root] if root.tag == "testsuite" else root.findall("testsuite"))
    if not suites:
        return

    testcases: list[ET.Element] = []
    totals = {"tests": 0, "errors": 0, "failures": 0, "skipped": 0}
    total_time = 0.0
    for ts in suites:
        cases = ts.findall("testcase")
        testcases.extend(cases)
        totals["tests"] += int(ts.attrib.get("tests", len(cases)) or 0)
        totals["errors"] += int(
            ts.attrib.get("errors", sum(1 for c in cases if c.find("error") is not None)) or 0
        )
        totals["failures"] += int(
            ts.attrib.get("failures", sum(1 for c in cases if c.find("failure") is not None)) or 0
        )
        totals["skipped"] += int(
            ts.attrib.get("skipped", sum(1 for c in cases if c.find("skipped") is not None)) or 0
        )
        with suppress(ValueError):
            total_time += float(ts.attrib.get("time", "0") or 0.0)

    merged_attrs = {
        "name": sanitize_xml_text(suites[0].attrib.get("name") or suite_name),
        "errors": str(totals["errors"]),
        "failures": str(totals["failures"]),
        "skipped": str(totals["skipped"]),
        "tests": str(totals["tests"]),
        "time": f"{total_time:.3f}",
    }
    for opt_key in ("timestamp", "hostname"):
        if opt_key in suites[0].attrib:
            merged_attrs[opt_key] = sanitize_xml_text(suites[0].attrib[opt_key])
    wrapper = ET.Element("testsuites", {"name": "pytest tests"})
    merged_ts = ET.SubElement(wrapper, "testsuite", merged_attrs)
    merged_ts.extend(testcases)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        '<?xml version="1.0" encoding="utf-8"?>' + ET.tostring(wrapper, encoding="unicode") + "\n",
        encoding="utf-8",
    )


def _probe_execute_pass_counts(  # noqa: PLR0913
    suite: SuiteSpec,
    resolved_out: Path,
    *,
    merged_extra: Sequence[str],
    python_exe: str,
    env: dict[str, str],
    cwd: Path,
) -> tuple[int, int] | None:
    """Return ``(unforked_items, forked_items)`` or ``None`` if collection cannot be probed."""
    meta_path = resolved_out / "prepared_cases" / "collection_meta.json"
    if meta_path.is_file():
        with suppress(OSError, ValueError, KeyError, TypeError):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return int(meta["unforked_pass_items"]), int(meta["forked_pass_items"])

    forked_expr = _combine_marker_expr(suite.marker_expr, _FORKED_PASS_MARKER_EXPR)
    probe_forked = [
        python_exe,
        "-m",
        "pytest",
        *_suite_common_pytest_args(suite, marker_override=forked_expr),
        "--collect-only",
        "-q",
        *merged_extra,
    ]
    try:
        res_forked = subprocess.run(
            probe_forked, env=env, cwd=cwd, capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    if res_forked.returncode == _PYTEST_NO_TESTS_COLLECTED:
        return (1, 0)
    if res_forked.returncode != 0:
        return None

    unforked_expr = _combine_marker_expr(suite.marker_expr, f"not ({_FORKED_PASS_MARKER_EXPR})")
    probe_main = [
        python_exe,
        "-m",
        "pytest",
        *_suite_common_pytest_args(suite, marker_override=unforked_expr),
        "--collect-only",
        "-q",
        *merged_extra,
    ]
    try:
        res_main = subprocess.run(probe_main, env=env, cwd=cwd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if res_main.returncode == _PYTEST_NO_TESTS_COLLECTED:
        return (0, 1)
    return (1, 1) if res_main.returncode == 0 else None


def _resolve_execute_steps(  # noqa: PLR0913
    suite: SuiteSpec,
    resolved_out: Path,
    default_step: dict[str, Any],
    *,
    task_submit_device: str | None,
    extra_pytest_args: Sequence[str],
    python_exe: str,
    env: dict[str, str],
    cwd: Path,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Split unforked single-card device execution when ``isolated_process`` or ``dfx`` items exist."""
    merged_extra = [*suite.extra_pytest_args, *extra_pytest_args]
    has_custom_m = any(a == "-m" or (a.startswith("-m") and not a.startswith("--")) for a in merged_extra)
    if suite.forked or suite.device_workers <= 0 or suite.cards_per_worker != 1 or has_custom_m:
        return [default_step], []

    counts = _probe_execute_pass_counts(
        suite, resolved_out, merged_extra=merged_extra, python_exe=python_exe, env=env, cwd=cwd
    )
    if counts is None or counts[1] <= 0:
        return [default_step], []

    unforked_count, _ = counts
    forked_expr = _combine_marker_expr(suite.marker_expr, _FORKED_PASS_MARKER_EXPR)
    if unforked_count <= 0:
        only_cmd = _build_execute_cmd(
            suite,
            resolved_out,
            junit_path=resolved_out / "junit.xml",
            task_submit_device=task_submit_device,
            merged_extra=merged_extra,
            python_exe=python_exe,
            marker_override=forked_expr,
            forked_override=True,
        )
        return [
            dict(
                stage="execute",
                name=f"{suite.name}:isolated",
                cmd=only_cmd,
                shell=shlex.join(only_cmd),
                junit_path=resolved_out / "junit.xml",
            )
        ], []

    unforked_expr = _combine_marker_expr(suite.marker_expr, f"not ({_FORKED_PASS_MARKER_EXPR})")
    main_xml, iso_xml = resolved_out / "junit_main.xml", resolved_out / "junit_isolated.xml"
    main_cmd = _build_execute_cmd(
        suite,
        resolved_out,
        junit_path=main_xml,
        task_submit_device=task_submit_device,
        merged_extra=merged_extra,
        python_exe=python_exe,
        marker_override=unforked_expr,
        forked_override=False,
    )
    iso_cmd = _build_execute_cmd(
        suite,
        resolved_out,
        junit_path=iso_xml,
        task_submit_device=task_submit_device,
        merged_extra=merged_extra,
        python_exe=python_exe,
        marker_override=forked_expr,
        forked_override=True,
    )
    steps = [
        dict(
            stage="execute",
            name=suite.name,
            cmd=main_cmd,
            shell=shlex.join(main_cmd),
            junit_path=main_xml,
        ),
        dict(
            stage="execute_isolated",
            name=f"{suite.name}:isolated",
            cmd=iso_cmd,
            shell=shlex.join(iso_cmd),
            junit_path=iso_xml,
        ),
    ]
    return steps, [main_xml, iso_xml]


def _run_stage_step(
    suite_name: str,
    step: dict[str, Any],
    *,
    base_env: dict[str, str],
    resolved_out: Path,
    cwd: Path,
) -> tuple[int, str, float]:
    stage, cmd = str(step["stage"]), list(step["cmd"])
    stage_env = dict(base_env)
    if stage.startswith("execute"):
        stage_env["PYPTO_CI_DIAGNOSTICS_JSON"] = str(resolved_out / "diagnostics.json")
    print(f"[ci:{suite_name}] Stage '{stage}': {step['shell']}", flush=True)
    stage_t0 = time.monotonic()
    try:
        return run_streaming_command(cmd, env=stage_env, cwd=cwd)
    except OSError as exc:
        output = f"{type(exc).__name__}: {exc}"
        return 127, output, round(max(0.0, time.monotonic() - stage_t0), 3)


def _companion_command(suite: SuiteSpec, out_dir: Path, device: str | None) -> list[str]:
    """Run the other suite with its own reports, pytest cache and original 30-minute limit."""
    cmd = [
        "timeout",
        "--kill-after=30s",
        "30m",
        sys.executable,
        "-m",
        "tests.ci.run_suite",
        "--suite",
        suite.name,
        "--output-dir",
        str(out_dir),
        f"--extra-pytest-arg=--override-ini=cache_dir={out_dir / '.pytest_cache'}",
    ]
    if device is not None:
        cmd += ["--task-submit-device", device]
    return cmd


def _run_paired_prepare(
    suite: SuiteSpec,
    other: SuiteSpec,
    step: dict[str, Any],
    *,
    device: str | None,
    env: dict[str, str],
    out_dir: Path,
    cwd: Path,
) -> tuple[int, str, float, int]:
    """Let only the companion reserve cards until the two processes have joined."""
    other_dir = out_dir.parent / other.name
    if other_dir.resolve() == out_dir:
        raise ValueError("Companion and primary report directories must differ")
    clear_report_bundle(other_dir)
    command = _companion_command(other, other_dir, device)
    start = time.monotonic()
    try:
        proc = subprocess.Popen(command, cwd=cwd)
    except OSError as exc:
        code, output, elapsed, other_code = 127, str(exc), 0.0, 127
    else:
        with proc:
            code, output, elapsed = _run_stage_step(
                suite.name, step, base_env=env, resolved_out=out_dir, cwd=cwd
            )
            other_code = proc.wait()
    # A timeout can terminate the companion before it writes either report.
    if other_code and not (other_dir / "timings.json").is_file():
        duration = time.monotonic() - start
        detail = f"{other.name} exited with code {other_code}"
        _ensure_artifacts_after_run(other, other_dir, "execute", other_code, detail, duration)
        write_timings_json(
            other_dir / "timings.json",
            other.name,
            other.platform,
            other.tier,
            other_code,
            [],
            total_sec=duration,
            failed_stage="execute",
        )
    # A normal test failure still allows the primary tests to run. With an
    # interrupted allocation, leave the cards to the job's orphan cleanup.
    if not code and other_code not in (0, 1):
        code, output = other_code, f"{other.name} exited with code {other_code}"
    return code, output, elapsed, other_code


def _prepare_suite_output(suite: SuiteSpec, resolved_out: Path, during_prepare: SuiteSpec | None) -> None:
    if during_prepare is not None and (
        _DURING_PREPARE.get(suite.name) != during_prepare.name
        or not suite.precompile_workers
        or not suite.device_workers
    ):
        raise ValueError(f"Cannot run {during_prepare.name} during {suite.name} preparation")
    resolved_out.mkdir(parents=True, exist_ok=True)
    clear_report_bundle(resolved_out)
    shutil.rmtree(resolved_out / "prepared_cases", ignore_errors=True)
    if suite.name == "st-a5-onboard":
        (resolved_out / "vf").mkdir(parents=True, exist_ok=True)
    if suite.name == "st-a5-dist-optin":
        (resolved_out / "ascend").mkdir(parents=True, exist_ok=True)


def execute_suite(
    suite: SuiteSpec,
    out_dir: Path,
    *,
    task_submit_device: str | None = None,
    extra_pytest_args: Sequence[str] = (),
    cwd: Path | None = None,
    during_prepare: SuiteSpec | None = None,
) -> int:
    """Execute *suite* through prebuild, preparation, execution, and artifact finalization."""
    resolved_out = out_dir.resolve()
    work_cwd = cwd or _REPO_ROOT
    companion_code = 0
    _prepare_suite_output(suite, resolved_out, during_prepare)

    plan = build_suite_plan(
        suite, resolved_out, task_submit_device=task_submit_device, extra_pytest_args=extra_pytest_args
    )
    base_env = _build_subprocess_env(plan["env"])
    cleanup_dirs: list[Path] = []
    if suite.platform in ("host", "codegen") and not suite.require_ptoas:
        empty_ptoas = Path(tempfile.mkdtemp(prefix="pypto-empty-ptoas-"))
        _isolate_no_ptoas_env(base_env, empty_ptoas)
        cleanup_dirs.append(empty_ptoas)
    elif suite.name == "ut-ptoas":
        probed_path, clang_dirs = _probe_opaque_pointer_clang_path(base_env)
        base_env["PATH"] = probed_path
        cleanup_dirs.extend(clang_dirs)

    stage_sec = {"prebuild": 0.0, "prepare": 0.0, "execute": 0.0}
    total_start = time.monotonic()
    exit_code, failed_stage, last_out, last_elapsed = 0, None, "", 0.0
    part_xmls: list[Path] = []

    try:
        for step in plan["commands"]:
            if step["stage"] != "execute":
                if step["stage"] == "prepare" and during_prepare:
                    code, output, elapsed, companion_code = _run_paired_prepare(
                        suite,
                        during_prepare,
                        step,
                        device=task_submit_device,
                        env=base_env,
                        out_dir=resolved_out,
                        cwd=work_cwd,
                    )
                else:
                    code, output, elapsed = _run_stage_step(
                        suite.name, step, base_env=base_env, resolved_out=resolved_out, cwd=work_cwd
                    )
                bucket = str(step["stage"]) if step["stage"] in stage_sec else "execute"
                stage_sec[bucket] = round(stage_sec[bucket] + elapsed, 3)
                if code != 0:
                    exit_code, failed_stage, last_out, last_elapsed = (
                        code,
                        str(step["stage"]),
                        output,
                        elapsed,
                    )
                    break
                continue

            exec_steps, part_xmls = _resolve_execute_steps(
                suite,
                resolved_out,
                step,
                task_submit_device=task_submit_device,
                extra_pytest_args=extra_pytest_args,
                python_exe=sys.executable,
                env=base_env,
                cwd=work_cwd,
            )
            for idx, exec_step in enumerate(exec_steps):
                code, output, elapsed = _run_stage_step(
                    suite.name, exec_step, base_env=base_env, resolved_out=resolved_out, cwd=work_cwd
                )
                stage_sec["execute"] = round(stage_sec["execute"] + elapsed, 3)
                step_xml = exec_step.get("junit_path")
                if code != 0 and part_xmls and isinstance(step_xml, Path) and not step_xml.is_file():
                    _write_fallback_junit(step_xml, suite.name, str(exec_step["stage"]), output, elapsed)
                if code != 0 and exit_code == 0:
                    exit_code, failed_stage, last_out, last_elapsed = (
                        code,
                        "execute",
                        output,
                        elapsed,
                    )
                if code not in (0, 1) and idx < len(exec_steps) - 1:
                    break
        if part_xmls:
            _merge_junit_xml_files(part_xmls, resolved_out / "junit.xml", suite.name)
    finally:
        for xml_part in part_xmls:
            xml_part.unlink(missing_ok=True)
        for d in cleanup_dirs:
            shutil.rmtree(d, ignore_errors=True)

    total_sec = round(max(0.0, time.monotonic() - total_start), 3)
    _ensure_artifacts_after_run(suite, resolved_out, failed_stage, exit_code, last_out, last_elapsed)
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
    return exit_code or companion_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for listing, dry-running, or executing a declarative CI suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite")
    parser.add_argument("--during-prepare", choices=tuple(_DURING_PREPARE.values()))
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
    companion = get_suite(args.during_prepare) if args.during_prepare else None
    if companion and _DURING_PREPARE.get(suite.name) != companion.name:
        parser.error(f"Cannot run {companion.name} during {suite.name} preparation")
    if args.dry_run:
        plan = build_suite_plan(
            suite,
            out_dir,
            task_submit_device=args.task_submit_device,
            extra_pytest_args=args.extra_pytest_arg,
        )
        if companion:
            plan["during_prepare"] = _companion_command(
                companion, out_dir.resolve().parent / companion.name, args.task_submit_device
            )
        print(json.dumps(plan, indent=2))
        return 0
    return execute_suite(
        suite,
        out_dir,
        task_submit_device=args.task_submit_device,
        extra_pytest_args=args.extra_pytest_arg,
        during_prepare=companion,
    )


if __name__ == "__main__":
    raise SystemExit(main())
