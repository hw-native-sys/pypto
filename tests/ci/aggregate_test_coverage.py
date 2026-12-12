# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reconcile suite report bundles and render the CI Markdown coverage & root-cause dashboard.

Pure Python 3.10+ standard library CLI designed to run on lightweight
``ubuntu-latest`` runners inside ``full-result`` with zero native dependencies.
"""

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.ci.diagnostics import DiagnosticsReport, ErrorCluster, WarningCluster  # noqa: E402
from tests.ci.suites import SUITES  # noqa: E402


@dataclass
class UndeclaredSkipRecord:
    """One test item that skipped at runtime without a declared skip marker."""

    suite: str
    nodeid: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"suite": self.suite, "nodeid": self.nodeid, "message": self.message}


@dataclass
class SuiteLedger:
    """Reconciled execution and diagnostic metrics for a single suite."""

    suite: str
    platform: str
    collected: int = 0
    executed_pass_xfail: int = 0
    declared_skip: int = 0
    undeclared_runtime_skip: int = 0
    failed: int = 0
    clusters: list[ErrorCluster] = field(default_factory=list)
    warnings: list[WarningCluster] = field(default_factory=list)
    undeclared_skips: list[UndeclaredSkipRecord] = field(default_factory=list)

    @property
    def coverage_pct(self) -> float:
        """Percentage of collected items executed (pass or xfail)."""
        if self.collected <= 0:
            return 0.0 if self.failed > 0 else 100.0
        return round((self.executed_pass_xfail * 100.0) / self.collected, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "platform": self.platform,
            "collected": self.collected,
            "executed_pass_xfail": self.executed_pass_xfail,
            "declared_skip": self.declared_skip,
            "undeclared_runtime_skip": self.undeclared_runtime_skip,
            "failed": self.failed,
            "coverage_pct": self.coverage_pct,
            "clusters": [c.to_dict() for c in self.clusters],
            "warnings": [w.to_dict() for w in self.warnings],
            "undeclared_skips": [u.to_dict() for u in self.undeclared_skips],
        }


def _nodeid_to_junit_key(nodeid: str) -> tuple[str, str]:
    """Map a pytest ``nodeid`` to its JUnit ``(classname, name)`` pair."""
    parts = nodeid.split("::")
    file_part = parts[0]
    mod = file_part[:-3] if file_part.endswith(".py") else file_part
    mod_dotted = mod.replace("\\", "/").strip("/").replace("/", ".")
    if len(parts) == 1:
        return ("", mod_dotted)
    classname = ".".join([mod_dotted, *parts[1:-1]])
    return (classname, parts[-1])


def discover_suite_dirs(reports_dir: Path) -> dict[str, Path]:
    """Locate suite report directories under *reports_dir* (flat or nested artifact trees)."""
    found: dict[str, Path] = {}
    if not reports_dir.is_dir():
        return found

    candidates: list[Path] = []
    if (reports_dir / "junit.xml").is_file() or (reports_dir / "diagnostics.json").is_file():
        candidates.append(reports_dir)
    for child in sorted(reports_dir.rglob("*")):
        if child.is_dir() and ((child / "junit.xml").is_file() or (child / "diagnostics.json").is_file()):
            candidates.append(child)

    for directory in candidates:
        suite_name = directory.name
        for meta_file in ("diagnostics.json", "timings.json", "collected.json"):
            meta_path = directory / meta_file
            if meta_path.is_file():
                try:
                    data = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("suite"):
                        suite_name = str(data["suite"])
                        break
                except (OSError, ValueError):
                    continue
        found.setdefault(suite_name, directory)
    return found


def _resolve_platform(suite_name: str, suite_dir: Path) -> str:
    timings_path = suite_dir / "timings.json"
    if timings_path.is_file():
        try:
            data = json.loads(timings_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("platform"):
                return str(data["platform"])
        except (OSError, ValueError):
            pass
    if suite_name in SUITES:
        return SUITES[suite_name].platform
    return "a2a3" if "lib-model" in suite_name else "unknown"


def _load_collected_index(
    collected_path: Path,
) -> tuple[int, dict[str, bool], dict[tuple[str, str], str]]:
    """Return ``(count, declared_by_nodeid, junit_key_to_nodeid)`` from ``collected.json``."""
    if not collected_path.is_file():
        return 0, {}, {}
    data = json.loads(collected_path.read_text(encoding="utf-8"))
    items = data.get("items", []) if isinstance(data, dict) else []
    declared_map: dict[str, bool] = {}
    junit_map: dict[tuple[str, str], str] = {}
    for entry in items:
        if not isinstance(entry, dict) or not entry.get("nodeid"):
            continue
        nid = str(entry["nodeid"])
        is_declared = bool(entry.get("declared_skip", False))
        declared_map[nid] = is_declared
        junit_map[_nodeid_to_junit_key(nid)] = nid
    total = int(data.get("total_collected", len(declared_map)))
    return total, declared_map, junit_map


def _reconcile_one_suite(suite_name: str, suite_dir: Path) -> SuiteLedger:
    junit_path = suite_dir / "junit.xml"
    diag_path = suite_dir / "diagnostics.json"
    collected_total, declared_by_nid, junit_to_nid = _load_collected_index(suite_dir / "collected.json")
    diag_report = DiagnosticsReport.from_dict(json.loads(diag_path.read_text(encoding="utf-8")))
    root = ET.parse(junit_path).getroot()

    testcases = list(root.iter("testcase"))
    ledger = SuiteLedger(
        suite=suite_name,
        platform=_resolve_platform(suite_name, suite_dir),
        collected=max(collected_total, len(testcases)),
        clusters=list(diag_report.clusters),
        warnings=list(diag_report.warnings),
    )

    for tc in testcases:
        classname = tc.attrib.get("classname", "")
        name = tc.attrib.get("name", "")
        nid = junit_to_nid.get((classname, name)) or (f"{classname}::{name}" if classname else name)

        prop_declared = any(
            prop.attrib.get("name") == "ci_declared_skip" for prop in tc.findall("./properties/property")
        )
        is_declared = declared_by_nid.get(nid, False) or prop_declared

        fail_el = tc.find("failure")
        err_el = tc.find("error")
        skip_el = tc.find("skipped")
        if fail_el is not None or err_el is not None:
            ledger.failed += 1
            continue
        if skip_el is not None:
            skip_type = skip_el.attrib.get("type", "")
            skip_msg = (skip_el.attrib.get("message") or (skip_el.text or "")).strip()
            if skip_type == "pytest.xfail" or skip_msg.lower().startswith("xfail"):
                ledger.executed_pass_xfail += 1
            elif is_declared:
                ledger.declared_skip += 1
            else:
                ledger.undeclared_runtime_skip += 1
                ledger.undeclared_skips.append(
                    UndeclaredSkipRecord(
                        suite=suite_name,
                        nodeid=nid,
                        message=skip_msg.splitlines()[0][:160] if skip_msg else "runtime pytest.skip()",
                    )
                )
            continue
        ledger.executed_pass_xfail += 1

    return ledger


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _render_error_section(ledgers: Sequence[SuiteLedger]) -> list[str]:
    lines = ["### 1. Clustered Error Root-Cause Table", ""]
    all_clusters: list[tuple[str, ErrorCluster]] = [
        (ledger.suite, cluster) for ledger in ledgers for cluster in ledger.clusters
    ]
    all_clusters.sort(key=lambda pair: (-pair[1].count, pair[0], pair[1].category))
    if not all_clusters:
        lines.extend(["No error clusters recorded across reported suites.", ""])
        return lines

    lines.extend(
        [
            "| Suite | Category | Root Cause Headline | Affected | Representative Item & Location |",
            "| :--- | :--- | :--- | ---: | :--- |",
        ]
    )
    for suite_name, cluster in all_clusters[:30]:
        loc = f" (`{cluster.source_location}`)" if cluster.source_location else ""
        rep = f"`{_md_cell(cluster.representative_nodeid)}`{loc}"
        lines.append(
            f"| `{_md_cell(suite_name)}` | `{cluster.category}` | "
            f"{_md_cell(cluster.headline)} | {cluster.count} | {rep} |"
        )
    lines.append("")
    for suite_name, cluster in all_clusters[:10]:
        if cluster.sample_traceback:
            summary = f"[{suite_name}] {cluster.category} (x{cluster.count}): {_md_cell(cluster.headline)}"
            lines.extend(
                [
                    "<details>",
                    f"<summary>{summary}</summary>",
                    "",
                    "```text",
                    cluster.sample_traceback,
                    "```",
                    "</details>",
                    "",
                ]
            )
    return lines


def _render_warning_section(ledgers: Sequence[SuiteLedger]) -> list[str]:
    lines = ["### 2. Deduplicated Warning Top Table", ""]
    merged: dict[tuple[str, str, int], WarningCluster] = {}
    for ledger in ledgers:
        for warn in ledger.warnings:
            key = (warn.warning_type, warn.file, warn.line)
            if key in merged:
                merged[key].count += warn.count
            else:
                merged[key] = WarningCluster(
                    warning_type=warn.warning_type,
                    file=warn.file,
                    line=warn.line,
                    count=warn.count,
                    sample_message=warn.sample_message,
                )
    ordered = sorted(merged.values(), key=lambda w: (-w.count, w.warning_type, w.file, w.line))
    if not ordered:
        lines.extend(["No actionable warnings recorded.", ""])
        return lines

    lines.extend(
        [
            "| Warning Type | Location | Total Hits | Sample Message |",
            "| :--- | :--- | ---: | :--- |",
        ]
    )
    for warn in ordered[:20]:
        lines.append(
            f"| `{_md_cell(warn.warning_type)}` | `{_md_cell(warn.file)}:{warn.line}` | "
            f"{warn.count} | {_md_cell(warn.sample_message)} |"
        )
    lines.append("")
    return lines


def _render_coverage_matrix(ledgers: Sequence[SuiteLedger]) -> list[str]:
    lines = [
        "### 3. CI Test Coverage & Omission Matrix",
        "",
        (
            "| Suite | Platform | Collected | Executed Pass/XFail | "
            "Declared Skip | Undeclared Runtime Skip | Failed | Coverage % |"
        ),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tot_col = tot_exec = tot_decl = tot_undecl = tot_fail = 0
    for ledger in ledgers:
        tot_col += ledger.collected
        tot_exec += ledger.executed_pass_xfail
        tot_decl += ledger.declared_skip
        tot_undecl += ledger.undeclared_runtime_skip
        tot_fail += ledger.failed
        lines.append(
            f"| `{_md_cell(ledger.suite)}` | `{_md_cell(ledger.platform)}` | {ledger.collected} | "
            f"{ledger.executed_pass_xfail} | {ledger.declared_skip} | "
            f"{ledger.undeclared_runtime_skip} | {ledger.failed} | {ledger.coverage_pct:.1f}% |"
        )
    tot_pct = round((tot_exec * 100.0) / tot_col, 1) if tot_col > 0 else (0.0 if tot_fail > 0 else 100.0)
    lines.append(
        f"| **TOTAL** | **all** | **{tot_col}** | **{tot_exec}** | **{tot_decl}** | "
        f"**{tot_undecl}** | **{tot_fail}** | **{tot_pct:.1f}%** |"
    )
    lines.append("")
    return lines


def _render_undeclared_skips(
    undeclared: Sequence[UndeclaredSkipRecord],
    *,
    strict_mode: bool,
) -> list[str]:
    if not undeclared:
        return []
    mode_note = (
        "Strict enforcement is active (`--strict-runtime-skips`); undeclared runtime skips fail the gate."
        if strict_mode
        else "Warn-first mode: replace body-level `pytest.skip()` with declarative `@pytest.mark.platforms`, "
        "`@pytest.mark.skipif`, or `@pytest.mark.ci_unscheduled` markers."
    )
    lines = [
        "### 4. Undeclared Runtime Skip Warning List",
        "",
        (
            f"> [!WARNING]\n> **{len(undeclared)} test item(s) skipped at runtime "
            f"without a declared skip marker.** {mode_note}"
        ),
        "",
    ]
    for rec in undeclared[:50]:
        lines.append(f"- `{rec.suite}`: `{rec.nodeid}` — {_md_cell(rec.message)}")
    if len(undeclared) > 50:
        lines.append(f"- ... and {len(undeclared) - 50} more undeclared runtime skips in the JSON ledger.")
    lines.append("")
    return lines


def aggregate_reports(
    reports_dir: Path,
    *,
    expected_suites: Sequence[str] = (),
    strict_runtime_skips: bool = False,
) -> tuple[str, dict[str, Any], int]:
    """Reconcile all suite reports under *reports_dir* and return ``(markdown, ledger, exit_code)``."""
    discovered = discover_suite_dirs(reports_dir)
    expected = [s.strip() for s in expected_suites if s.strip()]

    missing_suites: list[str] = []
    suite_names = sorted(set(discovered) | set(expected))
    ledgers: list[SuiteLedger] = []

    for name in suite_names:
        suite_dir = discovered.get(name)
        if suite_dir is None:
            missing_suites.append(f"{name} (report directory missing)")
            continue
        junit_ok = (suite_dir / "junit.xml").is_file()
        diag_ok = (suite_dir / "diagnostics.json").is_file()
        if not junit_ok or not diag_ok:
            missing_parts = [
                p for p, ok in (("junit.xml", junit_ok), ("diagnostics.json", diag_ok)) if not ok
            ]
            missing_suites.append(f"{name} (missing {', '.join(missing_parts)})")
            continue
        try:
            ledgers.append(_reconcile_one_suite(name, suite_dir))
        except (OSError, ValueError, KeyError, ET.ParseError) as exc:
            missing_suites.append(f"{name} (corrupt report: {exc})")

    undeclared = [rec for ledger in ledgers for rec in ledger.undeclared_skips]
    md_lines: list[str] = ["## PyPTO CI Diagnostics & Test Coverage Summary", ""]
    if missing_suites:
        joined_missing = ", ".join(f"`{m}`" for m in missing_suites)
        md_lines.extend(
            [
                f"> [!CAUTION]\n> **Missing or unreadable suite report(s):** {joined_missing}",
                "",
            ]
        )

    md_lines.extend(_render_error_section(ledgers))
    md_lines.extend(_render_warning_section(ledgers))
    md_lines.extend(_render_coverage_matrix(ledgers))
    md_lines.extend(_render_undeclared_skips(undeclared, strict_mode=strict_runtime_skips))

    markdown = "\n".join(md_lines).rstrip() + "\n"
    exit_code = 1 if (missing_suites or (strict_runtime_skips and undeclared)) else 0
    ledger_payload: dict[str, Any] = {
        "missing_suites": missing_suites,
        "strict_runtime_skips": strict_runtime_skips,
        "exit_code": exit_code,
        "totals": {
            "suites": len(ledgers),
            "collected": sum(item.collected for item in ledgers),
            "executed_pass_xfail": sum(item.executed_pass_xfail for item in ledgers),
            "declared_skip": sum(item.declared_skip for item in ledgers),
            "undeclared_runtime_skip": len(undeclared),
            "failed": sum(item.failed for item in ledgers),
        },
        "suites": [item.to_dict() for item in ledgers],
        "undeclared_runtime_skips": [u.to_dict() for u in undeclared],
    }
    return markdown, ledger_payload, exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for post-run CI report reconciliation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports-dir", type=Path, required=True, help="Root directory containing suite reports"
    )
    parser.add_argument(
        "--expected-suites",
        default="",
        help="Comma-separated list of suite names that must have valid junit.xml and diagnostics.json",
    )
    parser.add_argument(
        "--summary-out", type=Path, default=None, help="Optional output path for Markdown summary"
    )
    parser.add_argument("--ledger-out", type=Path, default=None, help="Optional output path for JSON ledger")
    parser.add_argument(
        "--strict-runtime-skips",
        action="store_true",
        default=False,
        help="Fail with non-zero exit code when any undeclared runtime pytest.skip() is detected",
    )
    args = parser.parse_args(argv)

    expected = [tok.strip() for tok in args.expected_suites.split(",") if tok.strip()]
    markdown, ledger_payload, exit_code = aggregate_reports(
        args.reports_dir,
        expected_suites=expected,
        strict_runtime_skips=args.strict_runtime_skips,
    )

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(markdown, encoding="utf-8")

    step_summary = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if step_summary:
        summary_path = Path(step_summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("a", encoding="utf-8") as handle:
            handle.write(markdown)

    if args.ledger_out is not None:
        args.ledger_out.parent.mkdir(parents=True, exist_ok=True)
        args.ledger_out.write_text(json.dumps(ledger_payload, indent=2) + "\n", encoding="utf-8")

    if args.summary_out is None and not step_summary:
        sys.stdout.write(markdown)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
