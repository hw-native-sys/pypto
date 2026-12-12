# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Root-cause error clustering, 5-category classification, and warning deduplication.

Pure Python 3.10+ standard library module shared by pytest hooks, suite drivers,
non-pytest command wrappers, and the post-run CI summary aggregator.
"""

import hashlib
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DIAGNOSTIC_CATEGORIES: tuple[str, ...] = (
    "infra",
    "compile",
    "runtime_crash",
    "assertion",
    "warning",
)

_MAX_SAMPLE_TRACEBACK_LINES = 25
_MAX_SAMPLE_TRACEBACK_CHARS = 3000
_MAX_AFFECTED_NODEIDS = 50
_MAX_HEADLINE_CHARS = 180

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_TMP_PATH_RE = re.compile(r"/tmp/[^\s:'\"),\]]+")
_PYTEST_TMP_RE = re.compile(r"[^\s:'\"(\[]*pytest-of-[^\s:'\"),\]]+")
_PYPTO_EPHEMERAL_RE = re.compile(
    r"[^\s:'\"(\[]*pypto_(?:test|precompile)_[^\s/'\":),\]]+(?:/[^\s:'\"),\]]*)?"
)
_BUILD_OUTPUT_RE = re.compile(r"[^\s:'\"(\[]*build_output/[^\s:'\"),\]]+")
_PID_TID_RE = re.compile(r"\b(?P<key>pid|tid|PID|TID|process)\s*(?P<sep>[=:]|\s)\s*\d+\b")
_TEST_PARAM_RE = re.compile(r"\b(test_[A-Za-z0-9_]+)\[[^\]]*\]")

_FILE_COLON_LINE_RE = re.compile(r"(?P<file>[A-Za-z0-9_./-]+\.(?:py|cpp|cc|h|hpp)):(?P<line>\d+)\b")
_PY_TRACE_FILE_RE = re.compile(r'File "(?P<file>[^"]+)", line (?P<line>\d+)')

_INFRA_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\btask-submit\b.*(?:timeout|timed out|failed|cannot start)",
        r"timed out waiting for device",
        r"timed out after \d+s",
        r"\bqueue timeout\b",
        r"\bSIGKILL\b",
        r"\bSIGTERM\b",
        r"\bexit (?:code|status) (?:137|143)\b",
        r"\b507018\b",
        r"\b507033\b",
        r"\bhalMemCtl\b",
        r"\bEACCES\b",
        r"\bACL_ERROR\w*",
        r"\bDRV_ERROR\w*",
        r"DEVICE_ID is empty",
        r"simpler_init failed",
        r"force_reset_device",
        r"aclrtSetDevice",
        r"Cannot probe VF device",
    )
)

_RUNTIME_CRASH_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bSIGSEGV\b",
        r"\bSIGABRT\b",
        r"\bSIGBUS\b",
        r"\bSIGFPE\b",
        r"\bSIGILL\b",
        r"segmentation fault",
        r"aborted \(core dumped\)",
        r"\bexit (?:code|status) (?:134|136|139|-\d+)\b",
        r"WorkerController",
        r"node down: Not properly terminated",
        r"crashed with signal",
        r"process exited with signal",
        r"isolated_process.*(?:crash|killed|signal)",
        r"chip run lane is poisoned",
        r"AICore exception",
        r"Device execution failed",
    )
)

_ASSERTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bAssertionError\b",
        r"\bMax abs diff\b",
        r"\bmax_abs_diff\b",
        r"\brtol\b.*\batol\b",
        r"\ballclose\b",
        r"Not equal to tolerance",
        r"Mismatched elements",
        r"Golden mismatch",
    )
)

_COMPILE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bParserSyntaxError\b",
        r"\bParserTypeError\b",
        r"\bInvalidOperationError\b",
        r"\bSyntaxError\b",
        r"\bIndentationError\b",
        r"\bSpecializationError\b",
        r"\bPassManager\b",
        r"\bInternalError\b",
        r"\bVerificationError\b",
        r"\bINTERNAL_CHECK\b",
        r"\bptoas\b(?!_)",
        r"\b(?:g\+\+|clang\+\+|bisheng|ccec)\b.*error",
        r"\bKernelCompiler\b",
        r"\bCompilation failed\b",
        r"undefined reference to",
        r"CMake Error",
        r"ninja: build stopped",
    )
)

_NOISY_WARNING_FILE_SUBSTRINGS: tuple[str, ...] = (
    "torch_npu/utils/collect_env.py",
    "torch_npu/utils/_path_manager.py",
)

_NOISY_WARNING_MESSAGE_SUBSTRINGS: tuple[str, ...] = (
    "Can't get ascend_hal device count",
    "check_directory_path_readable",
    "owner mismatch",
)


def normalize_nodeid(nodeid: str) -> str:
    """Strip ``[...]`` parametrize suffixes from a pytest nodeid."""
    parts = nodeid.split("::")
    if not parts:
        return nodeid
    tail = parts[-1]
    bracket = tail.find("[")
    if bracket != -1 and tail.endswith("]"):
        parts[-1] = tail[:bracket]
    return "::".join(parts)


def normalize_text(text: str) -> str:
    """Replace ephemeral paths, hex addresses, PIDs/TIDs, and param brackets."""
    cleaned = _ANSI_RE.sub("", text)
    cleaned = _PYPTO_EPHEMERAL_RE.sub("<EPHEMERAL_DIR>", cleaned)
    cleaned = _PYTEST_TMP_RE.sub("<TMP_PYTEST>", cleaned)
    cleaned = _TMP_PATH_RE.sub("<TMP>", cleaned)
    cleaned = _BUILD_OUTPUT_RE.sub("build_output/<RUN>", cleaned)
    cleaned = _HEX_RE.sub("<HEX>", cleaned)
    cleaned = _PID_TID_RE.sub(lambda m: f"{m.group('key').lower()}=<ID>", cleaned)
    cleaned = _TEST_PARAM_RE.sub(r"\1", cleaned)
    return cleaned


def is_noisy_host_warning(warning_type: str, file: str, message: str) -> bool:
    """Return True if a warning matches known non-actionable host environment noise."""
    del warning_type
    norm_file = file.replace("\\", "/")
    if any(sub in norm_file for sub in _NOISY_WARNING_FILE_SUBSTRINGS):
        return True
    return any(sub in message for sub in _NOISY_WARNING_MESSAGE_SUBSTRINGS)


def extract_source_location(traceback_text: str, repo_root: Path | None = None) -> str:
    """Extract the most relevant ``file:line`` location from a traceback."""
    candidates: list[tuple[str, int]] = []
    for match in _PY_TRACE_FILE_RE.finditer(traceback_text):
        candidates.append((match.group("file"), int(match.group("line"))))
    for match in _FILE_COLON_LINE_RE.finditer(traceback_text):
        candidates.append((match.group("file"), int(match.group("line"))))
    if not candidates:
        return ""

    def clean_path(raw_path: str) -> str:
        norm = raw_path.replace("\\", "/")
        if repo_root is not None:
            root_str = repo_root.resolve().as_posix().rstrip("/") + "/"
            if norm.startswith(root_str):
                norm = norm[len(root_str) :]
        return normalize_text(norm)

    non_ephemeral = [
        (clean_path(path), line)
        for path, line in candidates
        if not any(
            tok in path
            for tok in ("/tmp/", "pytest-of-", "pypto_test_", "pypto_precompile_", "/site-packages/")
        )
    ]
    chosen_path, chosen_line = (
        non_ephemeral[-1] if non_ephemeral else (clean_path(candidates[-1][0]), candidates[-1][1])
    )
    return f"{chosen_path}:{chosen_line}"


def extract_headline(traceback_text: str) -> str:
    """Extract a normalized one-line root-cause headline from error output."""
    lines = [line.strip() for line in _ANSI_RE.sub("", traceback_text).splitlines() if line.strip()]
    if not lines:
        return "Unknown failure"

    for line in lines:
        if line.startswith("E   ") and len(line) > 4:
            headline = normalize_text(line[4:].strip())
            return headline[:_MAX_HEADLINE_CHARS]

    for line in reversed(lines):
        if any(
            token in line
            for token in (
                "Error:",
                "Exception:",
                "FAILED",
                "error:",
                "SIGSEGV",
                "SIGABRT",
                "SIGKILL",
                "SIGTERM",
                "Timed out",
                "507018",
                "halMemCtl",
            )
        ):
            return normalize_text(line)[:_MAX_HEADLINE_CHARS]

    return normalize_text(lines[-1])[:_MAX_HEADLINE_CHARS]


def classify_error_category(text: str, *, exit_code: int | None = None) -> str:
    """Classify failure output into one of ``infra``, ``compile``, ``runtime_crash``, or ``assertion``."""
    if exit_code in (137, 143, -9, -15) or any(p.search(text) for p in _INFRA_PATTERNS):
        return "infra"
    if (
        exit_code in (134, 136, 139)
        or (exit_code is not None and exit_code < 0)
        or any(p.search(text) for p in _RUNTIME_CRASH_PATTERNS)
    ):
        return "runtime_crash"
    if any(p.search(text) for p in _COMPILE_PATTERNS):
        return "compile"
    if any(p.search(text) for p in _ASSERTION_PATTERNS):
        return "assertion"
    return "assertion"


def normalize_error_signature(
    traceback_text: str,
    *,
    category: str | None = None,
    repo_root: Path | None = None,
) -> str:
    """Compute a stable root-cause fingerprint across parametrized runs and temp dirs."""
    resolved_cat = category or classify_error_category(traceback_text)
    loc = extract_source_location(traceback_text, repo_root=repo_root)
    headline = extract_headline(traceback_text)
    raw_key = f"{resolved_cat}|{loc}|{headline}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:12]
    return f"{resolved_cat}:{digest}"


def _trim_traceback(text: str) -> str:
    lines = _ANSI_RE.sub("", text).strip().splitlines()
    if len(lines) > _MAX_SAMPLE_TRACEBACK_LINES:
        head = lines[:8]
        tail = lines[-(_MAX_SAMPLE_TRACEBACK_LINES - 9) :]
        lines = [*head, "  ... [truncated] ...", *tail]
    joined = "\n".join(lines)
    if len(joined) > _MAX_SAMPLE_TRACEBACK_CHARS:
        return joined[: _MAX_SAMPLE_TRACEBACK_CHARS - 16] + "\n... [truncated]"
    return joined


@dataclass
class ErrorCluster:
    """Aggregated root-cause failure cluster."""

    category: str
    signature: str
    headline: str
    source_location: str
    count: int
    representative_nodeid: str
    sample_traceback: str
    affected_nodeids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize cluster to a JSON-compatible dictionary."""
        return {
            "category": self.category,
            "signature": self.signature,
            "headline": self.headline,
            "source_location": self.source_location,
            "count": self.count,
            "representative_nodeid": self.representative_nodeid,
            "sample_traceback": self.sample_traceback,
            "affected_nodeids": list(self.affected_nodeids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ErrorCluster":
        """Deserialize cluster from a dictionary."""
        return cls(
            category=str(data["category"]),
            signature=str(data["signature"]),
            headline=str(data["headline"]),
            source_location=str(data.get("source_location", "")),
            count=int(data["count"]),
            representative_nodeid=str(data["representative_nodeid"]),
            sample_traceback=str(data.get("sample_traceback", "")),
            affected_nodeids=[str(item) for item in data.get("affected_nodeids", [])],
        )


@dataclass
class WarningCluster:
    """Deduplicated warning record keyed by ``(warning_type, file, line)``."""

    warning_type: str
    file: str
    line: int
    count: int
    sample_message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize warning cluster to a JSON-compatible dictionary."""
        return {
            "category": "warning",
            "warning_type": self.warning_type,
            "file": self.file,
            "line": self.line,
            "count": self.count,
            "sample_message": self.sample_message,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WarningCluster":
        """Deserialize warning cluster from a dictionary."""
        return cls(
            warning_type=str(data["warning_type"]),
            file=str(data["file"]),
            line=int(data.get("line", 0)),
            count=int(data["count"]),
            sample_message=str(data.get("sample_message", "")),
        )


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
        self._cluster_index = {cluster.signature: cluster for cluster in self.clusters}
        self._warning_index = {(w.warning_type, w.file, w.line): w for w in self.warnings}

    @property
    def total_failures(self) -> int:
        """Total failed items across all root-cause clusters."""
        return sum(cluster.count for cluster in self.clusters)

    @property
    def total_warnings(self) -> int:
        """Total non-filtered warning occurrences across deduplicated warning clusters."""
        return sum(warning.count for warning in self.warnings)

    def record_failure(
        self,
        nodeid: str,
        traceback_text: str,
        *,
        exit_code: int | None = None,
        category: str | None = None,
        repo_root: Path | None = None,
    ) -> ErrorCluster:
        """Classify and merge one failure report into its root-cause cluster."""
        resolved_cat = category or classify_error_category(traceback_text, exit_code=exit_code)
        if resolved_cat not in DIAGNOSTIC_CATEGORIES or resolved_cat == "warning":
            raise ValueError(f"Invalid failure diagnostic category: {resolved_cat!r}")
        signature = normalize_error_signature(
            traceback_text,
            category=resolved_cat,
            repo_root=repo_root,
        )
        existing = self._cluster_index.get(signature)
        if existing is not None:
            existing.count += 1
            if (
                len(existing.affected_nodeids) < _MAX_AFFECTED_NODEIDS
                and nodeid not in existing.affected_nodeids
            ):
                existing.affected_nodeids.append(nodeid)
            return existing

        cluster = ErrorCluster(
            category=resolved_cat,
            signature=signature,
            headline=extract_headline(traceback_text),
            source_location=extract_source_location(traceback_text, repo_root=repo_root),
            count=1,
            representative_nodeid=nodeid,
            sample_traceback=_trim_traceback(traceback_text),
            affected_nodeids=[nodeid],
        )
        self.clusters.append(cluster)
        self._cluster_index[signature] = cluster
        return cluster

    def record_warning(
        self,
        warning_type: str,
        file: str,
        line: int,
        message: str,
        *,
        repo_root: Path | None = None,
    ) -> WarningCluster | None:
        """Filter noisy host warnings and deduplicate remaining warnings by ``(type, file, line)``."""
        if is_noisy_host_warning(warning_type, file, message):
            self.filtered_warning_count += 1
            return None

        clean_file = file.replace("\\", "/")
        if repo_root is not None:
            root_prefix = repo_root.resolve().as_posix().rstrip("/") + "/"
            if clean_file.startswith(root_prefix):
                clean_file = clean_file[len(root_prefix) :]
        clean_file = normalize_text(clean_file)
        key = (warning_type, clean_file, int(line))
        existing = self._warning_index.get(key)
        if existing is not None:
            existing.count += 1
            return existing

        first_line = message.strip().splitlines()[0] if message.strip() else warning_type
        entry = WarningCluster(
            warning_type=warning_type,
            file=clean_file,
            line=int(line),
            count=1,
            sample_message=normalize_text(first_line)[:_MAX_HEADLINE_CHARS],
        )
        self.warnings.append(entry)
        self._warning_index[key] = entry
        return entry

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary sorted by impact."""
        sorted_clusters = sorted(self.clusters, key=lambda c: (-c.count, c.category, c.signature))
        sorted_warnings = sorted(self.warnings, key=lambda w: (-w.count, w.warning_type, w.file, w.line))
        return {
            "suite": self.suite,
            "total_failures": self.total_failures,
            "root_cause_count": len(sorted_clusters),
            "total_warnings": self.total_warnings,
            "unique_warning_count": len(sorted_warnings),
            "filtered_warning_count": self.filtered_warning_count,
            "clusters": [cluster.to_dict() for cluster in sorted_clusters],
            "warnings": [warning.to_dict() for warning in sorted_warnings],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DiagnosticsReport":
        """Deserialize report from a dictionary."""
        return cls(
            suite=str(data.get("suite", "unknown")),
            clusters=[ErrorCluster.from_dict(item) for item in data.get("clusters", [])],
            warnings=[WarningCluster.from_dict(item) for item in data.get("warnings", [])],
            filtered_warning_count=int(data.get("filtered_warning_count", 0)),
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
    prefix = (
        f"Command timed out (exit={exit_code}): {cmd_str}\n"
        if timed_out
        else f"Command failed (exit={exit_code}): {cmd_str}\n"
    )
    full_text = f"{prefix}{output}".strip()
    forced_category = "infra" if timed_out else None
    report = DiagnosticsReport(suite=suite)
    report.record_failure(
        nodeid=nodeid or f"{suite}::<command>",
        traceback_text=full_text,
        exit_code=exit_code,
        category=forced_category,
        repo_root=repo_root,
    )
    return report


def format_job_digest(report: DiagnosticsReport, *, max_lines: int = 45) -> str:
    """Format a bounded ``<50``-line console diagnostic digest for CI job logs."""
    cap = min(max(10, max_lines), 48)
    lines: list[str] = [
        f"=== CI Job Diagnostic Digest [{report.suite}] ===",
        (
            f"Summary: failures={report.total_failures} across {len(report.clusters)} root cause(s) | "
            f"warnings={report.total_warnings} ({len(report.warnings)} unique, "
            f"{report.filtered_warning_count} noisy host warnings filtered)"
        ),
    ]
    sorted_clusters = sorted(report.clusters, key=lambda c: (-c.count, c.category, c.signature))
    sorted_warnings = sorted(report.warnings, key=lambda w: (-w.count, w.warning_type, w.file, w.line))

    if sorted_clusters:
        lines.append("Top Root-Cause Error Clusters:")
        max_clusters = min(len(sorted_clusters), max(1, (cap - len(lines) - 8) // 2))
        for idx, cluster in enumerate(sorted_clusters[:max_clusters], start=1):
            loc = f" @ {cluster.source_location}" if cluster.source_location else ""
            lines.append(f"  {idx}. [{cluster.category}] (x{cluster.count}){loc} {cluster.headline}")
            lines.append(f"     rep: {cluster.representative_nodeid}")
        omitted_clusters = len(sorted_clusters) - max_clusters
        if omitted_clusters > 0:
            lines.append(f"  ... and {omitted_clusters} more error cluster(s) in diagnostics.json")

    if sorted_warnings and len(lines) + 2 < cap:
        lines.append("Top Deduplicated Warnings:")
        avail = cap - len(lines) - 2
        shown_warnings = sorted_warnings[: max(1, min(len(sorted_warnings), avail))]
        for warning in shown_warnings:
            lines.append(
                f"  - [warning] (x{warning.count}) {warning.warning_type} "
                f"@ {warning.file}:{warning.line}: {warning.sample_message}"
            )
        omitted_warnings = len(sorted_warnings) - len(shown_warnings)
        if omitted_warnings > 0 and len(lines) + 1 < cap:
            lines.append(f"  ... and {omitted_warnings} more warning cluster(s) in diagnostics.json")

    lines.append("=" * len(lines[0]))
    return "\n".join(lines[:49])


def _escape_gha_property(value: str) -> str:
    return (
        value.replace("%", "%25")
        .replace("\r", "%0D")
        .replace("\n", "%0A")
        .replace(":", "%3A")
        .replace(",", "%2C")
    )


def _escape_gha_message(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def format_github_annotations(report: DiagnosticsReport, *, max_annotations: int = 10) -> str:
    """Format GitHub Actions ``::error`` workflow commands for top root-cause clusters."""
    sorted_clusters = sorted(report.clusters, key=lambda c: (-c.count, c.category, c.signature))
    commands: list[str] = []
    for cluster in sorted_clusters[:max_annotations]:
        title = _escape_gha_property(f"[{report.suite}] {cluster.category} (x{cluster.count})")
        msg = _escape_gha_message(f"{cluster.headline} (rep: {cluster.representative_nodeid})")
        props = [f"title={title}"]
        if ":" in cluster.source_location:
            raw_file, _, raw_line = cluster.source_location.rpartition(":")
            if raw_file and raw_line.isdigit() and not raw_file.startswith("<"):
                props.insert(0, f"line={raw_line}")
                props.insert(0, f"file={_escape_gha_property(raw_file)}")
        commands.append(f"::error {','.join(props)}::{msg}")
    return "\n".join(commands)
