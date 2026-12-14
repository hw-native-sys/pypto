# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Root-cause error clustering, 5-category classification, warning deduplication, and bundle IO."""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DIAGNOSTIC_CATEGORIES: tuple[str, ...] = ("infra", "compile", "runtime_crash", "assertion", "warning")
BUNDLE_FILENAMES: tuple[str, ...] = ("collected.json", "junit.xml", "timings.json", "diagnostics.json")

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_TMP_PATH_RE = re.compile(r"/tmp/[^\s:'\"),\]]+")
_PYTEST_TMP_RE = re.compile(r"(?:^|(?<=[\s:'\"(\[]))[^\s:'\"(\[]*pytest-of-[^\s:'\"),\]]+")
_PYPTO_EPHEMERAL_RE = re.compile(
    r"(?:^|(?<=[\s:'\"(\[]))[^\s:'\"(\[]*pypto_(?:test|precompile)_[^\s/'\":),\]]+(?:/[^\s:'\"),\]]*)?"
)
_BUILD_OUTPUT_RE = re.compile(r"(?:^|(?<=[\s:'\"(\[]))[^\s:'\"(\[]*build_output/[^\s:'\"),\]]+")
_PID_TID_RE = re.compile(r"\b(?P<key>pid|tid|PID|TID|process)\s*(?P<sep>[=:]|\s)\s*\d+\b")
_TEST_PARAM_RE = re.compile(r"\b(test_[A-Za-z0-9_]+)\[[^\]]*\]")
_FILE_COLON_LINE_RE = re.compile(r"(?P<file>[A-Za-z0-9_./-]+\.(?:py|cpp|cc|h|hpp)):(?P<line>\d+)\b")
_PY_TRACE_FILE_RE = re.compile(r'File "(?P<file>[^"]+)", line (?P<line>\d+)')
_HEADLINE_RE = re.compile(
    r"Error:|Exception:|FAILED|error:|SIG(?:SEGV|ABRT|KILL|TERM)|Timed out|507018|halMemCtl"
)
_INFRA_RE = re.compile(
    r"\btask-submit\b.*(?:timeout|timed out|failed|cannot start)"
    r"|timed out waiting for device|timed out after \d+s|\bqueue timeout\b"
    r"|\bSIG(?:KILL|TERM)\b|\bexit (?:code|status) (?:137|143)\b"
    r"|\b(?:507018|507033|halMemCtl|EACCES)\b|\b(?:ACL|DRV)_ERROR\w*"
    r"|DEVICE_ID is empty|simpler_init failed|force_reset_device|aclrtSetDevice|Cannot probe VF device",
    re.IGNORECASE,
)
_RUNTIME_CRASH_RE = re.compile(
    r"\bSIG(?:SEGV|ABRT|BUS|FPE|ILL)\b|segmentation fault|aborted \(core dumped\)"
    r"|\bexit (?:code|status) (?:134|136|139|-\d+)\b"
    r"|WorkerController|node down: Not properly terminated|(?:crashed|process exited) with signal"
    r"|isolated_process.*(?:crash|killed|signal)|chip run lane is poisoned|AICore exception"
    r"|Device execution failed",
    re.IGNORECASE,
)
_COMPILE_RE = re.compile(
    r"\b(?:ParserSyntax|ParserType|InvalidOperation|Syntax|Indentation|Specialization)Error\b"
    r"|\b(?:PassManager|InternalError|VerificationError|INTERNAL_CHECK|KernelCompiler)\b"
    r"|\bptoas\b(?!_)|\b(?:g\+\+|clang\+\+|bisheng|ccec)\b.*error"
    r"|\bCompilation failed\b|undefined reference to|CMake Error|ninja: build stopped",
    re.IGNORECASE,
)
_NOISY_WARNING_FILES = ("torch_npu/utils/collect_env.py", "torch_npu/utils/_path_manager.py")
_NOISY_WARNING_MSGS = ("Can't get ascend_hal device count", "check_directory_path_readable", "owner mismatch")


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
    cmd: Sequence[str], *, env: dict[str, str], cwd: Path | None = None, tail_lines: int = 400
) -> tuple[int, str, float]:
    """Stream subprocess stdout/stderr to ``sys.stdout`` and return ``(code, tail, elapsed_sec)``."""
    start, tail = time.monotonic(), deque[str](maxlen=tail_lines)
    with subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line)
        code = proc.wait()
    return code, "".join(tail), round(max(0.0, time.monotonic() - start), 3)


def normalize_text(text: str) -> str:
    """Replace ephemeral paths, hex addresses, PIDs/TIDs, and param brackets."""
    cleaned = _PYPTO_EPHEMERAL_RE.sub("<EPHEMERAL_DIR>", _ANSI_RE.sub("", text))
    cleaned = _TMP_PATH_RE.sub("<TMP>", _PYTEST_TMP_RE.sub("<TMP_PYTEST>", cleaned))
    cleaned = _HEX_RE.sub("<HEX>", _BUILD_OUTPUT_RE.sub("build_output/<RUN>", cleaned))
    cleaned = _PID_TID_RE.sub(lambda m: f"{m.group('key').lower()}=<ID>", cleaned)
    return _TEST_PARAM_RE.sub(r"\1", cleaned)


def is_noisy_host_warning(warning_type: str, file: str, message: str) -> bool:
    """Return True if a warning matches known non-actionable host environment noise."""
    del warning_type
    norm_file = file.replace("\\", "/")
    return any(s in norm_file for s in _NOISY_WARNING_FILES) or any(s in message for s in _NOISY_WARNING_MSGS)


def _strip_repo_prefix(raw_path: str, repo_root: Path | None) -> str:
    norm = raw_path.replace("\\", "/")
    if repo_root is not None:
        prefix = repo_root.resolve().as_posix().rstrip("/") + "/"
        norm = norm[len(prefix) :] if norm.startswith(prefix) else norm
    return normalize_text(norm)


def extract_source_location(traceback_text: str, repo_root: Path | None = None) -> str:
    """Extract the most relevant ``file:line`` location from a traceback."""
    cands = [(m.group("file"), int(m.group("line"))) for m in _PY_TRACE_FILE_RE.finditer(traceback_text)]
    cands += [(m.group("file"), int(m.group("line"))) for m in _FILE_COLON_LINE_RE.finditer(traceback_text)]
    if not cands:
        return ""
    skip = ("/tmp/", "pytest-of-", "pypto_test_", "pypto_precompile_", "/site-packages/")
    kept = [(_strip_repo_prefix(p, repo_root), ln) for p, ln in cands if not any(t in p for t in skip)]
    path, line = kept[-1] if kept else (_strip_repo_prefix(cands[-1][0], repo_root), cands[-1][1])
    return f"{path}:{line}"


def extract_headline(traceback_text: str) -> str:
    """Extract a normalized one-line root-cause headline from error output."""
    lines = [ln.strip() for ln in _ANSI_RE.sub("", traceback_text).splitlines() if ln.strip()]
    if not lines:
        return "Unknown failure"
    for line in lines:
        if line.startswith("E   ") and len(line) > 4:
            return normalize_text(line[4:].strip())[:180]
    hit = next((ln for ln in reversed(lines) if _HEADLINE_RE.search(ln)), lines[-1])
    return normalize_text(hit)[:180]


def classify_error_category(text: str, *, exit_code: int | None = None) -> str:
    """Classify failure output into ``infra``, ``compile``, ``runtime_crash``, or ``assertion``."""
    if exit_code in (137, 143, -9, -15) or _INFRA_RE.search(text):
        return "infra"
    is_crash_code = exit_code in (134, 136, 139) or (exit_code is not None and exit_code < 0)
    if is_crash_code or _RUNTIME_CRASH_RE.search(text):
        return "runtime_crash"
    return "compile" if _COMPILE_RE.search(text) else "assertion"


def normalize_error_signature(
    traceback_text: str, *, category: str | None = None, repo_root: Path | None = None
) -> str:
    """Compute a stable root-cause fingerprint across parametrized runs and temp dirs."""
    cat = category or classify_error_category(traceback_text)
    raw = f"{cat}|{extract_source_location(traceback_text, repo_root)}|{extract_headline(traceback_text)}"
    return f"{cat}:{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:12]}"


def _trim_traceback(text: str) -> str:
    lines = _ANSI_RE.sub("", text).strip().splitlines()
    if len(lines) > 25:
        lines = [*lines[:8], "  ... [truncated] ...", *lines[-16:]]
    joined = "\n".join(lines)
    return (joined[:2984] + "\n... [truncated]") if len(joined) > 3000 else joined


@dataclass
class ErrorCluster:
    """Aggregated root-cause failure cluster."""

    category: str
    signature: str
    headline: str
    source_location: str = ""
    count: int = 1
    representative_nodeid: str = ""
    sample_traceback: str = ""
    affected_nodeids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ErrorCluster":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class WarningCluster:
    """Deduplicated warning record keyed by ``(warning_type, file, line)``."""

    warning_type: str
    file: str
    line: int = 0
    count: int = 1
    sample_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"category": "warning", **asdict(self)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "WarningCluster":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class DiagnosticsReport:
    """Structured diagnostic report for one CI suite or command execution."""

    suite: str
    clusters: list[ErrorCluster] = field(default_factory=list)
    warnings: list[WarningCluster] = field(default_factory=list)
    filtered_warning_count: int = 0
    _cluster_index: dict[str, ErrorCluster] = field(default_factory=dict, init=False, repr=False)
    _warning_index: dict[tuple[str, str, int], WarningCluster] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self._cluster_index = {c.signature: c for c in self.clusters}
        self._warning_index = {(w.warning_type, w.file, w.line): w for w in self.warnings}

    @property
    def total_failures(self) -> int:
        return sum(c.count for c in self.clusters)

    @property
    def total_warnings(self) -> int:
        return sum(w.count for w in self.warnings)

    def record_failure(
        self,
        nodeid: str,
        traceback_text: str,
        *,
        exit_code: int | None = None,
        category: str | None = None,
        repo_root: Path | None = None,
    ) -> ErrorCluster:
        cat = category or classify_error_category(traceback_text, exit_code=exit_code)
        if cat not in DIAGNOSTIC_CATEGORIES or cat == "warning":
            raise ValueError(f"Invalid failure diagnostic category: {cat!r}")
        sig = normalize_error_signature(traceback_text, category=cat, repo_root=repo_root)
        if (existing := self._cluster_index.get(sig)) is not None:
            existing.count += 1
            if len(existing.affected_nodeids) < 50 and nodeid not in existing.affected_nodeids:
                existing.affected_nodeids.append(nodeid)
            return existing
        head, loc = extract_headline(traceback_text), extract_source_location(traceback_text, repo_root)
        cluster = ErrorCluster(cat, sig, head, loc, 1, nodeid, _trim_traceback(traceback_text), [nodeid])
        self.clusters.append(cluster)
        self._cluster_index[sig] = cluster
        return cluster

    def record_warning(
        self, warning_type: str, file: str, line: int, message: str, *, repo_root: Path | None = None
    ) -> WarningCluster | None:
        if is_noisy_host_warning(warning_type, file, message):
            self.filtered_warning_count += 1
            return None
        clean_file = _strip_repo_prefix(file, repo_root)
        key = (warning_type, clean_file, int(line))
        if (existing := self._warning_index.get(key)) is not None:
            existing.count += 1
            return existing
        first = message.strip().splitlines()[0] if message.strip() else warning_type
        entry = WarningCluster(warning_type, clean_file, int(line), 1, normalize_text(first)[:180])
        self.warnings.append(entry)
        self._warning_index[key] = entry
        return entry

    def to_dict(self) -> dict[str, Any]:
        sc = sorted(self.clusters, key=lambda c: (-c.count, c.category, c.signature))
        sw = sorted(self.warnings, key=lambda w: (-w.count, w.warning_type, w.file, w.line))
        res: dict[str, Any] = {
            "suite": self.suite,
            "total_failures": self.total_failures,
            "root_cause_count": len(sc),
        }
        res.update(
            total_warnings=self.total_warnings,
            unique_warning_count=len(sw),
            filtered_warning_count=self.filtered_warning_count,
        )
        res.update(clusters=[c.to_dict() for c in sc], warnings=[w.to_dict() for w in sw])
        return res

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DiagnosticsReport":
        clusters = [ErrorCluster.from_dict(x) for x in d.get("clusters", [])]
        warnings = [WarningCluster.from_dict(x) for x in d.get("warnings", [])]
        return cls(
            str(d.get("suite", "unknown")), clusters, warnings, int(d.get("filtered_warning_count", 0))
        )


def classify_command_failure(
    suite: str,
    command: Sequence[str] | str,
    exit_code: int,
    output: str,
    *,
    nodeid: str | None = None,
    timed_out: bool = False,
    repo_root: Path | None = None,
) -> DiagnosticsReport:
    """Build a :class:`DiagnosticsReport` for a failed non-pytest subprocess or aborted command."""
    cmd_str = command if isinstance(command, str) else shlex.join(command)
    report = DiagnosticsReport(suite=suite)
    tb = f"Command {'timed out' if timed_out else 'failed'} (exit={exit_code}): {cmd_str}\n{output}".strip()
    cat = "infra" if timed_out else None
    report.record_failure(
        nodeid or f"{suite}::<command>", tb, exit_code=exit_code, category=cat, repo_root=repo_root
    )
    return report


def format_job_digest(report: DiagnosticsReport, *, max_lines: int = 45) -> str:
    """Format a bounded ``<50``-line console diagnostic digest for CI job logs."""
    cap = min(max(10, max_lines), 48)
    hdr = f"=== CI Job Diagnostic Digest [{report.suite}] ==="
    summary = (
        f"Summary: failures={report.total_failures} across {len(report.clusters)} root cause(s) | "
        f"warnings={report.total_warnings} ({len(report.warnings)} unique, "
        f"{report.filtered_warning_count} noisy host warnings filtered)"
    )
    lines = [hdr, summary]
    sc = sorted(report.clusters, key=lambda c: (-c.count, c.category, c.signature))
    sw = sorted(report.warnings, key=lambda w: (-w.count, w.warning_type, w.file, w.line))
    if sc:
        lines.append("Top Root-Cause Error Clusters:")
        shown = min(len(sc), max(1, (cap - len(lines) - 8) // 2))
        for idx, c in enumerate(sc[:shown], start=1):
            loc = f" @ {c.source_location}" if c.source_location else ""
            lines += [
                f"  {idx}. [{c.category}] (x{c.count}){loc} {c.headline}",
                f"     rep: {c.representative_nodeid}",
            ]
        if len(sc) > shown:
            lines.append(f"  ... and {len(sc) - shown} more error cluster(s) in diagnostics.json")
    if sw and len(lines) + 2 < cap:
        lines.append("Top Deduplicated Warnings:")
        shown_w = sw[: max(1, min(len(sw), cap - len(lines) - 2))]
        lines += [
            f"  - [warning] (x{w.count}) {w.warning_type} @ {w.file}:{w.line}: {w.sample_message}"
            for w in shown_w
        ]
        if len(sw) > len(shown_w) and len(lines) + 1 < cap:
            lines.append(f"  ... and {len(sw) - len(shown_w)} more warning cluster(s) in diagnostics.json")
    lines.append("=" * len(hdr))
    return "\n".join(lines[:49])


def _escape_gha(value: str, *, prop: bool) -> str:
    out = value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return out.replace(":", "%3A").replace(",", "%2C") if prop else out


def format_github_annotations(report: DiagnosticsReport, *, max_annotations: int = 10) -> str:
    """Format GitHub Actions ``::error`` workflow commands for top root-cause clusters."""
    sc = sorted(report.clusters, key=lambda c: (-c.count, c.category, c.signature))
    commands: list[str] = []
    for c in sc[:max_annotations]:
        props = [f"title={_escape_gha(f'[{report.suite}] {c.category} (x{c.count})', prop=True)}"]
        raw_file, sep, raw_line = c.source_location.rpartition(":")
        if sep and raw_file and raw_line.isdigit() and not raw_file.startswith("<"):
            props = [f"file={_escape_gha(raw_file, prop=True)}", f"line={raw_line}", *props]
        msg = _escape_gha(f"{c.headline} (rep: {c.representative_nodeid})", prop=False)
        commands.append(f"::error {','.join(props)}::{msg}")
    return "\n".join(commands)


def emit_console_diagnostics(report: DiagnosticsReport) -> None:
    """Print the bounded job digest and (when under GitHub Actions) ``::error`` annotations."""
    print(format_job_digest(report), flush=True)
    if os.environ.get("GITHUB_ACTIONS") == "true" and report.total_failures > 0:
        if annotations := format_github_annotations(report):
            print(annotations, flush=True)


def write_junit_testsuite(
    junit_path: Path, suite_name: str, cases: Sequence[Mapping[str, Any]], total_sec: float
) -> None:
    """Write a sanitized JUnit XML ``<testsuite>`` file from structured *cases*."""
    n_fail = sum(1 for c in cases if c.get("kind") == "failure")
    n_err = sum(1 for c in cases if c.get("kind") == "error")
    attrs = dict(name=sanitize_xml_text(suite_name), tests=str(len(cases)), failures=str(n_fail))
    attrs.update(errors=str(n_err), skipped="0", time=f"{total_sec:.3f}")
    ts = ET.Element("testsuite", attrs)
    for c in cases:
        tc_attrs = dict(
            classname=sanitize_xml_text(str(c["classname"])), name=sanitize_xml_text(str(c["name"]))
        )
        tc_attrs["time"] = f"{float(c.get('time_sec', 0.0)):.3f}"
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
) -> None:
    """Write standardized ``timings.json`` for one suite execution."""
    sec = stage_sec or {}
    payload: dict[str, Any] = dict(suite=suite, platform=platform, tier=tier)
    payload.update(
        prebuild_sec=float(sec.get("prebuild", 0.0)),
        prepare_sec=float(sec.get("prepare", 0.0)),
        execute_sec=float(sec.get("execute", total_sec)),
        total_sec=total_sec,
        exit_code=exit_code,
        failed_stage=failed_stage,
        slowest_items=list(slowest[:20]),
    )
    write_json_file(path, payload)
