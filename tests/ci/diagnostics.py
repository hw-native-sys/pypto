# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Root-cause error clustering, 5-category classification, and warning deduplication (pure stdlib)."""

import hashlib
import json
import os
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class DiagnosticCategory(str, Enum):
    """Canonical five-category CI failure and warning taxonomy."""

    INFRA = "infra"
    COMPILE = "compile"
    RUNTIME_CRASH = "runtime_crash"
    ASSERTION = "assertion"
    WARNING = "warning"


DIAGNOSTIC_CATEGORIES: tuple[DiagnosticCategory, ...] = tuple(DiagnosticCategory)

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_TMP_PATH_RE = re.compile(r"/tmp/[^\s:'\"),\]]+")
_PYTEST_TMP_RE = re.compile(r"(?:^|(?<=[\s:'\"(\[]))[^\s:'\"(\[]*pytest-of-[^\s:'\"),\]]+")
_PYPTO_EPHEMERAL_RE = re.compile(
    r"(?:^|(?<=[\s:'\"(\[]))[^\s:'\"(\[]*pypto_(?:test|precompile)_[^\s/'\":),\]]+(?:/[^\s:'\"),\]]*)?"
)
_BUILD_OUTPUT_RE = re.compile(r"(?:^|(?<=[\s:'\"(\[]))[^\s:'\"(\[]*build_output/[^\s:'\"),\]]+")
_PID_TID_RE = re.compile(r"\b(?P<key>pid|tid|PID|TID|process)(?:\s*[=:]\s*|\s+)\d+\b")
_TEST_PARAM_TOKEN_RE = re.compile(r"\b(?P<fn>test_[A-Za-z0-9_]+)\[|(?P<ch>[\[\]\n])")
# Left token boundary prevents O(N^2) backtracking across long unmatched alphanumeric tokens.
_FILE_COLON_LINE_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?P<file>[A-Za-z0-9_./-]+\.(?:py|cpp|cc|c|h|hpp|pto)):(?P<line>\d+)\b"
)
_PY_TRACE_FILE_RE = re.compile(r'File "(?P<file>[^"]+)", line (?P<line>\d+)')
_HEADLINE_RE = re.compile(
    r"Error:|Exception:|FAILED|error:|SIG(?:SEGV|ABRT|KILL|TERM)|Timed out|507018|halMemCtl"
)
_DIAG_DETAIL_RE = re.compile(
    r"(?:\bfatal error|\berror|CMake Error)\s*[:\[]|undefined reference to\s", re.IGNORECASE
)
_GENERIC_WRAPPER_RE = re.compile(
    r"(?:compilation|command|build|process)\s+failed\b"
    r"|exited with (?:status|code)\b|^Command (?:failed|timed out)",
    re.IGNORECASE,
)
_SNIPPET_LINE_RE = re.compile(r"^\d*\s*\|")
_EPHEMERAL_LOC_RE = re.compile(r"(?:<TMP(?:_PYTEST)?>|<EPHEMERAL_DIR>|build_output/<RUN>|<stdin>)(?::\d+)+")
_CASE_PREFIX_RE = re.compile(r"^(AssertionError:\s+)\S+(\s+failed:\s+)")
_INFRA_RE = re.compile(
    r"\btask-submit\b[^\n]*(?:timed out|(?<![-\w])timeout\b|failed|cannot start)"
    r"|timed out waiting for device|timed out after \d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds)\b"
    r"|\bqueue (?:wait timed out|timeout)\b|killed by task-submit watchdog"
    r"|PYPTO_EXEC_RESULT=INFRA|artifact reconstruction/setup failed"
    r"|\bSIG(?:KILL|TERM)\b|\bexit (?:code|status) (?:137|143|-9|-15)(?!\d)"
    r"|\b(?:507018|507033|halMemCtl|EACCES)\b|\b(?:ACL|DRV)_ERROR\w*"
    r"|DEVICE_ID is empty|simpler_init failed|force_reset_device|aclrtSetDevice|Cannot probe VF device",
    re.IGNORECASE,
)
_RUNTIME_CRASH_RE = re.compile(
    r"\bSIG(?:SEGV|ABRT|BUS|FPE|ILL)\b|segmentation fault|aborted \(core dumped\)"
    r"|\bexit (?:code|status) (?:134|136|139|-\d+)\b"
    r"|WorkerController|node down: Not properly terminated|(?:crashed|process exited) with signal"
    r"|isolated_process[^\n]*(?:crash|killed|signal)|chip run lane is poisoned|AICore exception"
    r"|Device execution failed",
    re.IGNORECASE,
)
_COMPILE_RE = re.compile(
    r"\b(?:ParserSyntax|ParserType|InvalidOperation|Syntax|Indentation|Specialization)Error\b"
    r"|\b(?:PassManager|InternalError|VerificationError|INTERNAL_CHECK|KernelCompiler)\b"
    r"|\bptoas\b(?!_)|(?:^|[\s/'\x22(\[])(?:g\+\+|clang\+\+|bisheng|ccec)(?:-[0-9.]+)?(?!\w)[^\n]*error"
    r"|(?<![A-Za-z0-9_./-])(?:<stdin>|[A-Za-z0-9_./-]+\.(?:c|cc|cpp|cxx|cu|h|hpp|pto))"
    r":\d+(?::\d+)?:\s*(?:fatal\s+)?error:"
    r"|\bCompilation failed\b|undefined reference to|CMake Error|ninja: build stopped",
    re.IGNORECASE,
)
_COMPILER_CMD_RE = re.compile(
    r"^(?:g\+\+|clang\+\+|gcc|clang|cc|c\+\+|bisheng|ccec|ptoas|nvcc|cmake|ninja|make)(?:-[0-9.]+)?$",
    re.IGNORECASE,
)
_NOISY_WARNING_FILES = ("torch_npu/utils/collect_env.py", "torch_npu/utils/_path_manager.py")
_NOISY_WARNING_MSGS = ("Can't get ascend_hal device count", "check_directory_path_readable", "owner mismatch")


def write_json_file(path: Path, payload: Any) -> None:
    """Write formatted UTF-8 JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _strip_test_params(text: str) -> str:
    """Strip ``[param]`` suffixes from ``test_name[...]`` tokens in single-pass O(N) time.

    Invariants:
    - ``stack`` stores ``(bracket_start, is_test_open)`` for open ``[`` tokens on the current
      line (``True`` for ``test_name[``, ``False`` for nested ``[`` inside a parameter ID).
    - ``spans`` maintains strictly sorted, disjoint closed ``(start, end)`` intervals to remove;
      when an outer ``test_outer[...]`` closes, any already-recorded inner ``test_inner[...]``
      spans with ``prev_start >= b_start`` are popped so slices never overlap.
    - Newlines clear ``stack`` because pytest parameter IDs never span lines, preventing an
      unclosed ``[`` on one line from swallowing tokens on later lines.
    """
    if "[" not in text:
        return text
    stack: list[tuple[int, bool]] = []
    spans: list[tuple[int, int]] = []
    for m in _TEST_PARAM_TOKEN_RE.finditer(text):
        if m.group("fn") is not None:
            stack.append((m.end() - 1, True))
        elif (ch := m.group("ch")) == "[":
            if stack:
                stack.append((m.start(), False))
        elif ch == "]":
            if stack:
                b_start, is_test_open = stack.pop()
                if is_test_open:
                    while spans and spans[-1][0] >= b_start:
                        spans.pop()
                    spans.append((b_start, m.end()))
        else:
            stack.clear()
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for b_start, b_end in spans:
        parts.append(text[cursor:b_start])
        cursor = b_end
    parts.append(text[cursor:])
    return "".join(parts)


def normalize_text(text: str) -> str:
    """Replace ephemeral paths, hex addresses, PIDs/TIDs, and param brackets in linear time."""
    cleaned = _PYPTO_EPHEMERAL_RE.sub("<EPHEMERAL_DIR>", _ANSI_RE.sub("", text))
    cleaned = _TMP_PATH_RE.sub("<TMP>", _PYTEST_TMP_RE.sub("<TMP_PYTEST>", cleaned))
    cleaned = _HEX_RE.sub("<HEX>", _BUILD_OUTPUT_RE.sub("build_output/<RUN>", cleaned))
    cleaned = _PID_TID_RE.sub(lambda m: f"{m.group('key').lower()}=<ID>", cleaned)
    return _strip_test_params(cleaned)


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
    clean_tb = _ANSI_RE.sub("", traceback_text)
    cands = [(m.group("file"), int(m.group("line"))) for m in _PY_TRACE_FILE_RE.finditer(clean_tb)]
    cands += [(m.group("file"), int(m.group("line"))) for m in _FILE_COLON_LINE_RE.finditer(clean_tb)]
    if not cands:
        return ""
    skip = ("/tmp/", "pytest-of-", "pypto_test_", "pypto_precompile_", "/site-packages/")
    kept = [(_strip_repo_prefix(p, repo_root), ln) for p, ln in cands if not any(t in p for t in skip)]
    path, line = kept[-1] if kept else (_strip_repo_prefix(cands[-1][0], repo_root), cands[-1][1])
    return f"{path}:{line}"


def _normalize_diag_line(line: str) -> str:
    return _EPHEMERAL_LOC_RE.sub("<GEN_LOC>", normalize_text(line)).strip()


def _extract_diagnostic_detail(traceback_text: str, *, category: str | None = None) -> str:
    """Extract normalized compiler/stderr detail lines beyond generic wrapper headlines."""
    raw_lines = [ln.strip() for ln in _ANSI_RE.sub("", traceback_text).splitlines() if ln.strip()]
    if not raw_lines:
        return ""
    e_lines = [ln[4:].strip() for ln in raw_lines if ln.startswith("E   ") and len(ln) > 4]
    pool = e_lines[1:] if e_lines else [ln for ln in raw_lines if not _GENERIC_WRAPPER_RE.search(ln)]
    candidates = [ln for ln in pool if not _SNIPPET_LINE_RE.match(ln) and not _GENERIC_WRAPPER_RE.search(ln)]
    diag_hits = [_normalize_diag_line(ln)[:240] for ln in candidates if _DIAG_DETAIL_RE.search(ln)]
    if diag_hits:
        return " | ".join(diag_hits[:3])
    if category == "compile" and e_lines and _GENERIC_WRAPPER_RE.search(e_lines[0]) and candidates:
        return " | ".join(_normalize_diag_line(ln)[:240] for ln in candidates[:3])
    return ""


def extract_headline(traceback_text: str) -> str:
    """Extract a normalized one-line root-cause headline from error output."""
    lines = [ln.strip() for ln in _ANSI_RE.sub("", traceback_text).splitlines() if ln.strip()]
    if not lines:
        return "Unknown failure"
    for line in lines:
        if line.startswith("E   ") and len(line) > 4:
            first = normalize_text(line[4:].strip())
            if _GENERIC_WRAPPER_RE.search(first):
                if detail := _extract_diagnostic_detail(traceback_text, category="compile"):
                    return f"{first} [{detail.split(' | ', 1)[0]}]"[:180]
            return first[:180]
    hit = next((ln for ln in reversed(lines) if _HEADLINE_RE.search(ln)), lines[-1])
    return normalize_text(hit)[:180]


def _extract_exception_evidence(text: str) -> str:
    """Return pytest ``E   `` exception lines when present so source excerpts cannot skew classification."""
    clean = _ANSI_RE.sub("", text)
    e_lines = [ln[4:] for ln in clean.splitlines() if ln.startswith("E   ")]
    return "\n".join(e_lines) if e_lines else clean


def _coerce_failure_category(raw: DiagnosticCategory | str) -> DiagnosticCategory:
    try:
        cat = raw if isinstance(raw, DiagnosticCategory) else DiagnosticCategory(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid failure diagnostic category: {raw!r}") from exc
    if cat is DiagnosticCategory.WARNING:
        raise ValueError(f"Invalid failure diagnostic category: {raw!r}")
    return cat


def classify_error_category(text: str, *, exit_code: int | None = None) -> DiagnosticCategory:
    """Classify failure output into ``infra``, ``compile``, ``runtime_crash``, or ``assertion``."""
    evidence = _extract_exception_evidence(text)
    if exit_code in (137, 143, -9, -15) or _INFRA_RE.search(evidence):
        return DiagnosticCategory.INFRA
    is_crash_code = exit_code in (134, 136, 139) or (exit_code is not None and exit_code < 0)
    if is_crash_code or _RUNTIME_CRASH_RE.search(evidence):
        return DiagnosticCategory.RUNTIME_CRASH
    return DiagnosticCategory.COMPILE if _COMPILE_RE.search(evidence) else DiagnosticCategory.ASSERTION


def _scrub_case_identity(text: str) -> str:
    return _CASE_PREFIX_RE.sub(r"\1<CASE>\2", text)


def normalize_error_signature(
    traceback_text: str,
    *,
    category: DiagnosticCategory | str | None = None,
    repo_root: Path | None = None,
    source_location: str | None = None,
    headline: str | None = None,
) -> str:
    """Compute a stable root-cause fingerprint across parametrized runs and temp dirs."""
    cat = classify_error_category(traceback_text) if category is None else _coerce_failure_category(category)
    loc = extract_source_location(traceback_text, repo_root) if source_location is None else source_location
    head = _scrub_case_identity(extract_headline(traceback_text) if headline is None else headline)
    detail = _scrub_case_identity(_extract_diagnostic_detail(traceback_text, category=cat.value))
    raw = f"{cat.value}|{loc}|{head}|{detail}" if detail else f"{cat.value}|{loc}|{head}"
    return f"{cat.value}:{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:12]}"


def _trim_traceback(text: str) -> str:
    lines = _ANSI_RE.sub("", text).strip().splitlines()
    if len(lines) > 25:
        lines = [*lines[:8], "  ... [truncated] ...", *lines[-16:]]
    joined = "\n".join(lines)
    return (joined[:2984] + "\n... [truncated]") if len(joined) > 3000 else joined


@dataclass
class ErrorCluster:
    """Aggregated root-cause failure cluster."""

    category: DiagnosticCategory
    signature: str
    headline: str
    source_location: str = ""
    count: int = 1
    representative_nodeid: str = ""
    sample_traceback: str = ""
    affected_nodeids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.category = _coerce_failure_category(self.category)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "category": self.category.value}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ErrorCluster":
        kwargs = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        if "category" in kwargs:
            kwargs["category"] = _coerce_failure_category(kwargs["category"])
        return cls(**kwargs)


@dataclass
class WarningCluster:
    """Deduplicated warning record keyed by ``(warning_type, file, line)``."""

    warning_type: str
    file: str
    line: int = 0
    count: int = 1
    sample_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"category": DiagnosticCategory.WARNING.value, **asdict(self)}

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
        category: DiagnosticCategory | str | None = None,
        repo_root: Path | None = None,
    ) -> ErrorCluster:
        cat = (
            classify_error_category(traceback_text, exit_code=exit_code)
            if category is None
            else _coerce_failure_category(category)
        )
        loc = extract_source_location(traceback_text, repo_root)
        head = extract_headline(traceback_text)
        sig = normalize_error_signature(
            traceback_text,
            category=cat,
            repo_root=repo_root,
            source_location=loc,
            headline=head,
        )
        if (existing := self._cluster_index.get(sig)) is not None:
            existing.count += 1
            if len(existing.affected_nodeids) < 50 and nodeid not in existing.affected_nodeids:
                existing.affected_nodeids.append(nodeid)
            return existing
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
        sc = sorted(self.clusters, key=lambda c: (-c.count, c.category.value, c.signature))
        sw = sorted(self.warnings, key=lambda w: (-w.count, w.warning_type, w.file, w.line))
        return {
            "suite": self.suite,
            "total_failures": self.total_failures,
            "root_cause_count": len(sc),
            "total_warnings": self.total_warnings,
            "unique_warning_count": len(sw),
            "filtered_warning_count": self.filtered_warning_count,
            "clusters": [c.to_dict() for c in sc],
            "warnings": [w.to_dict() for w in sw],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DiagnosticsReport":
        clusters = [ErrorCluster.from_dict(x) for x in d.get("clusters", [])]
        warnings = [WarningCluster.from_dict(x) for x in d.get("warnings", [])]
        return cls(
            str(d.get("suite", "unknown")), clusters, warnings, int(d.get("filtered_warning_count", 0))
        )


def _is_compiler_command(command: Sequence[str] | str) -> bool:
    if isinstance(command, str):
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = command.split()
    else:
        tokens = list(command)
    return bool(tokens) and bool(_COMPILER_CMD_RE.match(Path(tokens[0]).name))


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
    cat = DiagnosticCategory.INFRA if timed_out else classify_error_category(output, exit_code=exit_code)
    if not timed_out and cat is DiagnosticCategory.ASSERTION and _is_compiler_command(command):
        cat = DiagnosticCategory.COMPILE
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
    sc = sorted(report.clusters, key=lambda c: (-c.count, c.category.value, c.signature))
    sw = sorted(report.warnings, key=lambda w: (-w.count, w.warning_type, w.file, w.line))
    if sc:
        lines.append("Top Root-Cause Error Clusters:")
        shown = min(len(sc), max(1, (cap - len(lines) - 8) // 2))
        for idx, c in enumerate(sc[:shown], start=1):
            loc = f" @ {c.source_location}" if c.source_location else ""
            lines += [
                f"  {idx}. [{c.category.value}] (x{c.count}){loc} {c.headline}",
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
    sc = sorted(report.clusters, key=lambda c: (-c.count, c.category.value, c.signature))
    commands: list[str] = []
    for c in sc[:max_annotations]:
        title_str = f"[{report.suite}] {c.category.value} (x{c.count})"
        props = [f"title={_escape_gha(title_str, prop=True)}"]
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
