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
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.ci import native_stream, progress, streaming  # noqa: E402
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
    if _grouped_output(suite):
        exec_cmd.append(f"--ci-case-dir={resolved_out / 'stream-logs'}")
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


def _check_streaming(suite: SuiteSpec, size: int, extra: Sequence[str], wait: float, limit: int) -> None:
    if any(arg.startswith("--stream-") for arg in extra):
        raise ValueError("Pass streaming options to the suite runner directly")
    if not 0 <= size <= streaming.MAX_BATCH_SIZE:
        raise ValueError("--stream-batch-size must be 1..64 or zero to disable streaming")
    if not math.isfinite(wait) or wait <= 0:
        raise ValueError("--stream-max-wait must be finite and positive")
    if not 1 <= limit <= streaming.MAX_BATCHES:
        raise ValueError("--stream-max-batches must be 1..4")
    if size and any(
        arg.startswith("-n")
        or arg.split("=")[0]
        in {
            "--numprocesses",
            "--dist",
            "--tx",
            "--device-group-size",
            "--task-max-time",
            "--task-queue-timeout",
            "--device-workers",
            "--cards-per-worker",
            "--task-submit-device",
            "--prepared-cases",
            "--precompile-workers",
            "--execute-via-task-submit",
            "--device",
        }
        for arg in extra
    ):
        raise ValueError("The streaming runner manages preparation and device allocation")
    if size and (
        not suite.supports_streaming
        or suite.device_workers < 1
        or suite.cards_per_worker < 1
        or suite.forked
        or suite.precompile_workers < 1
    ):
        raise ValueError(f"Suite {suite.name} does not support --stream-batch-size")


def build_suite_plan(
    suite: SuiteSpec,
    out_dir: Path,
    *,
    task_submit_device: str | None = None,
    extra_pytest_args: Sequence[str] = (),
    python_exe: str | None = None,
    stream_batch_size: int = 0,
    stream_max_wait: float = streaming.DEFAULT_WAIT,
    stream_max_batches: int = streaming.MAX_BATCHES,
) -> dict[str, Any]:
    """Construct the ordered execution stages and environment overrides for *suite*."""
    _check_streaming(suite, stream_batch_size, extra_pytest_args, stream_max_wait, stream_max_batches)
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
        if stream_batch_size:
            prep_flags += [f"--stream-batch-size={stream_batch_size}", f"--stream-max-wait={stream_max_wait}"]
            if suite.device_workers * suite.cards_per_worker > 1:
                prep_flags.append(f"--stream-native={suite.cards_per_worker}")
        prep_cmd = [
            *pytest_base,
            "--collect-only",
            "-q",
            *prep_flags,
            "--strict-case-discovery",
            *merged_extra,
        ]
        if _grouped_output(suite):
            prep_cmd += ["-p", "pytest_ci_progress", f"--ci-case-dir={resolved_out / 'stream-logs'}"]
        prep_step = dict(stage="prepare", name="prepare_cases", cmd=prep_cmd, shell=shlex.join(prep_cmd))
        if _grouped_output(suite):
            prep_step["log"] = "prepare"
        stages.append(prep_step)

    exec_cmd = _build_execute_cmd(
        suite,
        resolved_out,
        junit_path=resolved_out / "junit.xml",
        task_submit_device=task_submit_device,
        merged_extra=merged_extra,
        python_exe=exe,
    )
    execute_step: dict[str, Any] = dict(
        stage="execute", name=suite.name, cmd=exec_cmd, shell=shlex.join(exec_cmd)
    )
    if stream_batch_size:
        # The native command remains the fallback for selections without streamable items.
        execute_step["stream"] = dict(
            size=stream_batch_size,
            max_batches=stream_max_batches,
            device=(task_submit_device or "auto").strip(),
        )
    stages.append(execute_step)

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
    """Keep completed results and record any stage failure that pytest could not report."""
    if not exit_code:
        return
    junit_path = out_dir / "junit.xml"
    stage = failed_stage or "execute"
    if stage == "prebuild" or not junit_path.is_file():
        _write_fallback_junit(junit_path, suite.name, stage, tail_output, stage_elapsed)
        return
    if stage == "execute":
        # A later allocation can fail before writing XML. Earlier windows may
        # still have produced a valid, entirely passing merged report.
        try:
            report = ET.parse(junit_path).getroot()
        except ET.ParseError:
            _write_fallback_junit(junit_path, suite.name, stage, tail_output, stage_elapsed)
            return
        if report.find(".//failure") is not None or report.find(".//error") is not None:
            return
        # Completed windows already account for their own execution time.
        stage_elapsed = 0.0
    error_path = out_dir / f"junit_{stage}.xml"
    _write_fallback_junit(error_path, suite.name, stage, tail_output, stage_elapsed)
    _merge_junit_xml_files([junit_path, error_path], junit_path, suite.name)
    error_path.unlink()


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


def _read_junit_suites(path: Path, *, require_suite: bool) -> list[ET.Element]:
    root = ET.fromstring(sanitize_xml_text(path.read_text(encoding="utf-8")))
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    if require_suite and not suites:
        raise ValueError("no testsuite in report")
    return suites


def _merge_junit_xml_files(
    sources: Sequence[Path], dest: Path, suite_name: str, *, recover_invalid: bool = False
) -> bool:
    """Merge pytest reports and return whether every input was readable."""
    suites: list[ET.Element] = []
    intact = True
    for src in sources:
        if not recover_invalid and not src.is_file():
            continue
        try:
            suites.extend(_read_junit_suites(src, require_suite=recover_invalid))
        except (ET.ParseError, OSError, ValueError) as exc:
            if not recover_invalid:
                raise
            # A worker killed during XML output must not discard other windows.
            # Keep the damaged file intact for diagnosis and fail even on exit 0.
            intact = False
            message = f"Invalid JUnit report {src.name} ({exc})"
            print(message, file=sys.stderr, flush=True)
            failed = ET.Element("testsuite", name=suite_name)
            case = ET.SubElement(failed, "testcase", classname=f"ci.{suite_name}", name="execute", time="0")
            ET.SubElement(case, "error", message="Invalid JUnit report").text = sanitize_xml_text(message)
            suites.append(failed)
    if not suites:
        return False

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
    return intact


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
    if "stream" in default_step and (resolved_out / "prepared_cases" / "native-items.json").is_file():
        # The streaming runner handles both isolated and ordinary passes inside the allocation.
        return [default_step], []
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


def _run_logged_phase(
    phase: str,
    cmd: list[str],
    out: Path,
    env: dict[str, str],
    cwd: Path,
    *,
    native: bool = False,
    reporter: streaming.StreamProgress | None = None,
) -> tuple[int, str, float]:
    """Retain the full transcript and keep child processes off the progress display."""
    path = out / "stream-logs" / f"{phase}.log"
    code, output, elapsed = run_streaming_command(
        cmd,
        env=env,
        cwd=cwd,
        transcript_path=path,
        echo=False,
        on_line=reporter.update if reporter else progress.pytest_line if native else None,
    )
    if code:
        lines = output.splitlines()
        failures = [line for line in lines if line.startswith(("FAILED ", "ERROR ", "E   "))]
        detail = "\n".join((failures or lines)[-5:])[-800:]
        print(f"{phase} failed (exit {code})  log={path.name}\n{detail}", file=sys.stderr, flush=True)
    return code, output, elapsed


def _run_stream_checks(
    stream: streaming.Stream,
    cmd: list[str],
    session: str,
    deferred: list[str],
    env: dict[str, str],
    cwd: Path,
    reporter: streaming.StreamProgress | None = None,
) -> tuple[int, str]:
    """Validate once on the host while the native device pass handles only the remaining IDs."""
    out = stream.directory.parent
    device_flags = ("--device-workers=", "--cards-per-worker=", "--task-submit-device=")
    host = [arg for arg in cmd if not arg.startswith(device_flags)]
    host.append(f"--stream-validation={session}")
    if not deferred:
        code, output, _ = _run_logged_phase("validation", host, out, env, cwd, reporter=reporter)
        return code, output

    # Use explicit native selectors for the small deferred set. Collecting the full suite
    # twice would also duplicate module-level collection skips in the merged JUnit report.
    device = cmd.copy()
    device[3 : 3 + len(stream.suite.targets)] = deferred
    # Positional selectors in extra pytest arguments may collect additional items.
    # Enforce the exact assignment in the worker before any device fixtures run.
    device.append(f"--stream-deferred={session}")
    parts = [stream.directory / "validation.xml", stream.directory / "deferred.xml"]
    for args, path in zip((host, device), parts, strict=True):
        args[args.index(f"--junitxml={out / 'junit.xml'}")] = f"--junitxml={path}"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [
            pool.submit(_run_logged_phase, part.stem, args, out, env, cwd, reporter=reporter)
            for part, args in zip(parts, (host, device), strict=True)
        ]
    status, error = 0, ""
    for path, future in zip(parts, results, strict=True):
        code, output, elapsed = future.result()
        if not path.is_file():
            code = code or 1
            _write_fallback_junit(path, stream.suite.name, path.stem, output, elapsed)
        if code and not status:
            status, error = code, output
    _merge_junit_xml_files(parts, out / "junit.xml", stream.suite.name)
    return status, error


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
    stage_t0 = time.monotonic()
    try:
        if "log" in step:
            return _run_logged_phase(step["log"], cmd, resolved_out, stage_env, cwd)
        prepared = resolved_out / "prepared_cases"
        if "stream" in step and (prepared / "native-items.json").is_file():
            stream = streaming.Stream(prepared, step["suite_spec"], **step["stream"])
            try:
                code, output = native_stream.dispatch(stream, cmd, stage_env, cwd, step["progress"])
            finally:
                parts = sorted(prepared.glob("native-*.xml"))
                intact = _merge_junit_xml_files(
                    parts, resolved_out / "junit.xml", suite_name, recover_invalid=True
                )
            if not intact:
                code = code or 1
            return code, output, round(time.monotonic() - stage_t0, 3)
        if "stream" in step and (prepared / "ready-0.json").is_file():
            stream = streaming.Stream(prepared, step["suite_spec"], **step["stream"])
            session, tail = stream.dispatch(stage_env, step["progress"])
            code, output = _run_stream_checks(stream, cmd, session, tail, stage_env, cwd, step["progress"])
            return code, output, round(time.monotonic() - stage_t0, 3)
        if step.get("native"):
            return _run_logged_phase(stage, cmd, resolved_out, stage_env, cwd, native=True)
        print(f"[ci:{suite_name}] Stage '{stage}': {step['shell']}", flush=True)
        return run_streaming_command(cmd, env=stage_env, cwd=cwd)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        output = f"{type(exc).__name__}: {exc}"
        print(output, file=sys.stderr, flush=True)
        return 127, output, round(max(0.0, time.monotonic() - stage_t0), 3)


def _grouped_output(suite: SuiteSpec) -> bool:
    return suite.supports_streaming or suite.name in {
        "st-a2a3-isolated",
        "st-a2a3-torch-npu",
        "st-a2a3-multicard",
    }


def _setup_suite(
    suite: SuiteSpec, resolved_out: Path, overrides: dict[str, str], *, streaming: bool
) -> tuple[dict[str, str], list[Path]]:
    """Clear previous results before observing any ready files and prepare the subprocess environment."""
    resolved_out.mkdir(parents=True, exist_ok=True)
    clear_report_bundle(resolved_out)
    if _grouped_output(suite):
        with suppress(FileNotFoundError):
            shutil.rmtree(resolved_out / "stream-logs")
    prepared = resolved_out / "prepared_cases"
    with suppress(FileNotFoundError):
        shutil.rmtree(prepared, ignore_errors=not streaming)
    if suite.name == "st-a5-onboard":
        (resolved_out / "vf").mkdir(parents=True, exist_ok=True)
    if suite.name == "st-a5-dist-optin":
        (resolved_out / "ascend").mkdir(parents=True, exist_ok=True)

    base_env = _build_subprocess_env(overrides)
    cleanup_dirs: list[Path] = []
    if suite.platform in ("host", "codegen") and not suite.require_ptoas:
        empty_ptoas = Path(tempfile.mkdtemp(prefix="pypto-empty-ptoas-"))
        _isolate_no_ptoas_env(base_env, empty_ptoas)
        cleanup_dirs.append(empty_ptoas)
    elif suite.name == "ut-ptoas":
        probed_path, clang_dirs = _probe_opaque_pointer_clang_path(base_env)
        base_env["PATH"] = probed_path
        cleanup_dirs.extend(clang_dirs)

    return base_env, cleanup_dirs


def _run_execute_steps(
    suite_name: str,
    steps: list[dict[str, Any]],
    part_xmls: list[Path],
    *,
    base_env: dict[str, str],
    resolved_out: Path,
    cwd: Path,
    reporter: streaming.StreamProgress | None,
    grouped: bool,
) -> tuple[int, str, float, float]:
    """Run device passes in order, retaining the first failure and the total time."""
    exit_code, last_out, last_elapsed, total = 0, "", 0.0, 0.0
    try:
        for step in steps:
            code, output, elapsed = _run_stage_step(
                suite_name,
                {**step, "native": grouped, "progress": reporter},
                base_env=base_env,
                resolved_out=resolved_out,
                cwd=cwd,
            )
            total = round(total + elapsed, 3)
            step_xml = step.get("junit_path")
            if code != 0 and part_xmls and isinstance(step_xml, Path) and not step_xml.is_file():
                _write_fallback_junit(step_xml, suite_name, str(step["stage"]), output, elapsed)
            if code != 0 and exit_code == 0:
                exit_code, last_out, last_elapsed = code, output, elapsed
            if code not in (0, 1):
                break
        if part_xmls:
            _merge_junit_xml_files(part_xmls, resolved_out / "junit.xml", suite_name)
    finally:
        for xml_part in part_xmls:
            xml_part.unlink(missing_ok=True)
    return exit_code, last_out, last_elapsed, total


def _prepare_stream(
    suite_name: str, step: dict[str, Any], *, resolved_out: Path, **kwargs
) -> tuple[int, str, float]:
    """Wake a waiting device pass even when preparation fails outside the compile pool."""
    directory = resolved_out / "prepared_cases"
    success = False
    try:
        code, output, elapsed = _run_stage_step(suite_name, step, resolved_out=resolved_out, **kwargs)
        if code == 0 and not (directory / "prepared.json").is_file():
            return 1, "Preparation did not publish prepared.json", elapsed
        success = code == 0
        return code, output, elapsed
    finally:
        if not success:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "stream-aborted").touch()


def _stream_timings(directory: Path, size: int, start: float, stages: dict[str, float], total: float) -> dict:
    first = directory / "ready-0.json"
    dispatch = directory / "first-dispatch"
    result = directory / "stream-results.json"
    metrics = json.loads(result.read_text(encoding="utf-8"))["metrics"] if result.is_file() else {}
    costs = directory / "prepare-times.json"
    times = json.loads(costs.read_text(encoding="utf-8")) if costs.is_file() else {}
    published = json.loads(first.read_text(encoding="utf-8")).get("published_at") if first.is_file() else None
    return {
        **metrics,
        "batch_size": size,
        "batch_count": sum(1 for _ in directory.glob("ready-*.json")),
        "batch_allocations": sum(1 for _ in directory.glob("allocation-*.json")),
        "first_batch_sec": round(published - start, 3) if published is not None else None,
        "first_dispatch_sec": round(float(dispatch.read_text(encoding="utf-8")) - start, 3)
        if dispatch.is_file()
        else None,
        "prepare_execute_overlap_sec": round(
            max(0.0, min(stages["prepare"], stages["execute"], sum(stages.values()) - total)), 3
        )
        if first.is_file()
        else 0.0,
        "compile_worker_sec": times.get("compile_worker_sec"),
        "golden_worker_sec": times.get("golden_worker_sec"),
    }


def execute_suite(
    suite: SuiteSpec,
    out_dir: Path,
    *,
    task_submit_device: str | None = None,
    extra_pytest_args: Sequence[str] = (),
    cwd: Path | None = None,
    stream_batch_size: int = 0,
    stream_max_wait: float = streaming.DEFAULT_WAIT,
    stream_max_batches: int = streaming.MAX_BATCHES,
) -> int:
    """Execute *suite* through prebuild, preparation, execution, and artifact finalization."""
    resolved_out = out_dir.resolve()
    work_cwd = cwd or _REPO_ROOT
    plan = build_suite_plan(
        suite,
        resolved_out,
        task_submit_device=task_submit_device,
        extra_pytest_args=extra_pytest_args,
        stream_batch_size=stream_batch_size,
        stream_max_wait=stream_max_wait,
        stream_max_batches=stream_max_batches,
    )
    prepared = resolved_out / "prepared_cases"
    base_env, cleanup_dirs = _setup_suite(suite, resolved_out, plan["env"], streaming=bool(stream_batch_size))

    stage_sec = {"prebuild": 0.0, "prepare": 0.0, "execute": 0.0}
    total_start = time.monotonic()
    exit_code, failed_stage, last_out, last_elapsed = 0, None, "", 0.0
    pool = ThreadPoolExecutor(max_workers=1) if stream_batch_size else None
    producer = None
    reporter = streaming.StreamProgress(total_start) if stream_batch_size else None

    try:
        for step in plan["commands"]:
            if step["stage"] != "execute":
                if pool is not None and step["stage"] == "prepare":
                    producer = pool.submit(
                        _prepare_stream,
                        suite.name,
                        step,
                        base_env=base_env,
                        resolved_out=resolved_out,
                        cwd=work_cwd,
                    )
                    while not producer.done() and not (prepared / "ready-0.json").is_file():
                        time.sleep(0.05)
                    if not producer.done():
                        continue
                    code, output, elapsed = producer.result()
                    producer = None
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

            step["suite_spec"] = suite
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
            exit_code, last_out, last_elapsed, stage_sec["execute"] = _run_execute_steps(
                suite.name,
                exec_steps,
                part_xmls,
                reporter=reporter,
                grouped=_grouped_output(suite),
                base_env=base_env,
                resolved_out=resolved_out,
                cwd=work_cwd,
            )
            if exit_code:
                failed_stage = "execute"
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        for d in cleanup_dirs:
            shutil.rmtree(d, ignore_errors=True)

    if producer is not None:
        code, output, elapsed = producer.result()
        stage_sec["prepare"] = elapsed
        if code != 0:
            exit_code, failed_stage, last_out, last_elapsed = code, "prepare", output, elapsed
    total_sec = round(max(0.0, time.monotonic() - total_start), 3)
    _ensure_artifacts_after_run(suite, resolved_out, failed_stage, exit_code, last_out, last_elapsed)
    slowest = parse_slowest_junit_items(resolved_out / "junit.xml", limit=20)
    metrics = (
        _stream_timings(prepared, stream_batch_size, total_start, stage_sec, total_sec)
        if stream_batch_size
        else None
    )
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
        streaming=metrics,
    )
    if _grouped_output(suite):
        cases = progress.read_cases(resolved_out / "stream-logs")
        if reporter is not None and failed_stage != "prepare":
            reporter.finish(cases, resolved_out / "junit.xml", total_sec, exit_code=exit_code)
        progress.show_cases(cases)
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for listing, dry-running, or executing a declarative CI suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--task-submit-device", default=None)
    parser.add_argument(
        "--stream-batch-size",
        type=int,
        nargs="?",
        const=streaming.MAX_BATCH_SIZE,
        default=0,
        help="Stream 1..64 ready keys per batch (default 64 when supplied, 0 disables)",
    )
    parser.add_argument(
        "--stream-max-wait",
        type=float,
        default=streaming.DEFAULT_WAIT,
        help="Seconds from first ready key to publication of a partial batch (default 10)",
    )
    parser.add_argument(
        "--stream-max-batches",
        type=int,
        default=streaming.MAX_BATCHES,
        help="Maximum consecutive compatible batches per device allocation (1..4)",
    )
    parser.add_argument("--extra-pytest-arg", action="append", default=[])
    args = parser.parse_args(argv)

    if args.list:
        print(format_suites_table())
        return 0
    if not args.suite:
        parser.error("--suite is required unless --list is specified")
    try:
        suite = get_suite(args.suite)
        _check_streaming(
            suite,
            args.stream_batch_size,
            args.extra_pytest_arg,
            args.stream_max_wait,
            args.stream_max_batches,
        )
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))

    out_dir = args.output_dir or (_REPO_ROOT / "build" / "ci" / suite.name)
    if args.dry_run:
        plan = build_suite_plan(
            suite,
            out_dir,
            task_submit_device=args.task_submit_device,
            extra_pytest_args=args.extra_pytest_arg,
            stream_batch_size=args.stream_batch_size,
            stream_max_wait=args.stream_max_wait,
            stream_max_batches=args.stream_max_batches,
        )
        print(json.dumps(plan, indent=2))
        return 0
    return execute_suite(
        suite,
        out_dir,
        task_submit_device=args.task_submit_device,
        extra_pytest_args=args.extra_pytest_arg,
        stream_batch_size=args.stream_batch_size,
        stream_max_wait=args.stream_max_wait,
        stream_max_batches=args.stream_max_batches,
    )


if __name__ == "__main__":
    raise SystemExit(main())
