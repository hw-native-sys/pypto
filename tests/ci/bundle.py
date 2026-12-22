# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared XML-sanitized report bundle IO and streaming subprocess runner for CI suite drivers."""

import json
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

BUNDLE_FILENAMES: tuple[str, ...] = ("diagnostics.json", "junit.xml", "timings.json")

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")


def sanitize_xml_text(text: str) -> str:
    """Strip ANSI escape codes and XML 1.0 illegal control characters prior to XML serialization."""
    return _ILLEGAL_XML_CHARS_RE.sub("", _ANSI_RE.sub("", text))


def write_json_file(path: Path, payload: Any) -> None:
    """Write formatted UTF-8 JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def clear_report_bundle(out_dir: Path) -> None:
    """Delete stale standard report files in *out_dir* before starting a run."""
    if out_dir.is_dir():
        for name in BUNDLE_FILENAMES:
            (out_dir / name).unlink(missing_ok=True)


def run_streaming_command(
    cmd: Sequence[str],
    *,
    env: dict[str, str],
    cwd: Path | None = None,
    tail_lines: int = 400,
    transcript_path: Path | None = None,
    echo: bool = True,
    on_line: Callable[[str], None] | None = None,
) -> tuple[int, str, float]:
    """Optionally echo subprocess stdout/stderr to ``sys.stdout`` and return ``(code, tail, elapsed_sec)``."""
    start, tail = time.monotonic(), deque[str](maxlen=tail_lines)
    if transcript_path is not None:
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = transcript_path.open("w", encoding="utf-8") if transcript_path is not None else None
    try:
        with subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as proc:
            if proc.stdout is not None:
                for line in proc.stdout:
                    if on_line is not None:
                        on_line(line)
                    if echo:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                    if log_fh is not None:
                        log_fh.write(line)
                    tail.append(line)
            code = proc.wait()
    finally:
        if log_fh is not None:
            log_fh.close()
    return code, "".join(tail), round(max(0.0, time.monotonic() - start), 3)


def write_junit_testsuite(
    junit_path: Path, suite_name: str, cases: Sequence[Mapping[str, Any]], total_sec: float
) -> None:
    """Write a sanitized JUnit XML ``<testsuite>`` file from structured *cases*."""
    n_fail = sum(1 for c in cases if c.get("kind") == "failure")
    n_err = sum(1 for c in cases if c.get("kind") == "error")
    n_skip = sum(1 for c in cases if c.get("kind") == "skipped")
    attrs = dict(name=sanitize_xml_text(suite_name), tests=str(len(cases)), failures=str(n_fail))
    attrs.update(errors=str(n_err), skipped=str(n_skip), time=f"{total_sec:.3f}")
    ts = ET.Element("testsuite", attrs)
    for c in cases:
        tc_attrs = dict(
            classname=sanitize_xml_text(str(c["classname"])),
            name=sanitize_xml_text(str(c["name"])),
            time=f"{float(c.get('time_sec', 0.0)):.3f}",
        )
        tc = ET.SubElement(ts, "testcase", tc_attrs)
        if kind := c.get("kind"):
            el = ET.SubElement(tc, str(kind), {"message": sanitize_xml_text(str(c.get("message", kind)))})
            el.text = sanitize_xml_text(str(c.get("text", ""))[-4000:])
    junit_path.parent.mkdir(parents=True, exist_ok=True)
    junit_path.write_text(ET.tostring(ts, encoding="unicode") + "\n", encoding="utf-8")


def write_single_error_junit(
    junit_path: Path, suite_name: str, case_name: str, message: str, elapsed: float
) -> None:
    """Write a fallback single-testcase error JUnit XML file with XML-safe text."""
    case = dict(classname=f"ci.{suite_name}", name=case_name, time_sec=elapsed, kind="error")
    case.update(message=f"{case_name} stage failed", text=message)
    write_junit_testsuite(junit_path, suite_name, [case], elapsed)


def write_timings_json(
    path: Path,
    suite: str,
    platform: str,
    tier: str,
    exit_code: int,
    slowest: Sequence[Mapping[str, Any]],
    *,
    stage_sec: Mapping[str, float] | None = None,
    total_sec: float = 0.0,
    failed_stage: str | None = None,
    streaming: Mapping[str, float | int | None] | None = None,
) -> None:
    """Write standardized ``timings.json`` for one suite execution."""
    sec = stage_sec or {}
    default_exec = 0.0 if failed_stage in ("setup", "prebuild", "prepare") else total_sec
    payload: dict[str, Any] = dict(
        suite=suite,
        platform=platform,
        tier=tier,
        prebuild_sec=float(sec.get("prebuild", 0.0)),
        prepare_sec=float(sec.get("prepare", 0.0)),
        execute_sec=float(sec.get("execute", default_exec)),
        total_sec=total_sec,
        exit_code=exit_code,
        failed_stage=failed_stage,
        slowest_items=list(slowest[:20]),
    )
    if streaming is not None:
        payload["streaming"] = dict(streaming)
    write_json_file(path, payload)
