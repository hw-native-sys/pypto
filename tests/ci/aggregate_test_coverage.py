# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Closed-loop CI suite coverage reconciler and Markdown dashboard renderer."""

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.ci.bundle import write_json_file  # noqa: E402
from tests.ci.suites import SUITES  # noqa: E402


@dataclass
class UndeclaredSkipRecord:
    """One test item or module that skipped at runtime/collection without a declared skip marker."""

    suite: str
    nodeid: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class SuiteLedger:
    """Reconciled execution and integrity metrics for a single suite."""

    suite: str
    platform: str
    collected: int = 0
    executed_pass_xfail: int = 0
    declared_skip: int = 0
    undeclared_runtime_skip: int = 0
    failed: int = 0
    missing_results: int = 0
    duplicate_results: int = 0
    unknown_results: int = 0
    integrity_errors: list[str] = field(default_factory=list)
    undeclared_skips: list[UndeclaredSkipRecord] = field(default_factory=list)

    @property
    def coverage_pct(self) -> float:
        return round((self.executed_pass_xfail * 100.0) / self.collected, 1) if self.collected > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "coverage_pct": self.coverage_pct}


def _nodeid_to_junit_key(nodeid: str) -> tuple[str, str]:
    """Map a pytest ``nodeid`` to its JUnit ``(classname, name)`` pair, preserving ``::`` in param IDs."""
    b = nodeid.find("[")
    hierarchy, suffix = (nodeid[:b], nodeid[b:]) if (b != -1 and nodeid.endswith("]")) else (nodeid, "")
    parts = hierarchy.split("::")
    raw_mod = parts[0][:-3] if parts[0].endswith(".py") else parts[0]
    mod = raw_mod.replace("\\", "/").strip("/").replace("/", ".")
    return ("", mod + suffix) if len(parts) == 1 else (".".join([mod, *parts[1:-1]]), parts[-1] + suffix)


def _has_report_files(directory: Path) -> bool:
    return directory.is_dir() and any(
        (directory / f).is_file() for f in ("collected.json", "junit.xml", "timings.json")
    )


def _discover_suite_bundles(reports_dir: Path) -> tuple[dict[str, Path], list[str]]:
    if not reports_dir.is_dir():
        return {}, []
    cands = ([reports_dir] if _has_report_files(reports_dir) else []) + [
        c for c in sorted(reports_dir.rglob("*")) if _has_report_files(c)
    ]
    found: dict[str, Path] = {}
    dup_errors: list[str] = []
    for directory in cands:
        suite_name = directory.name
        for meta_file in ("timings.json", "collected.json"):
            meta_path = directory / meta_file
            if meta_path.is_file():
                try:
                    data = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("suite"):
                        suite_name = str(data["suite"])
                        break
                except (OSError, ValueError):
                    continue
        if (first := found.get(suite_name)) is not None and first != directory:
            r1 = first.relative_to(reports_dir).as_posix()
            r2 = directory.relative_to(reports_dir).as_posix()
            dup_errors.append(f"{suite_name}: duplicate report bundles ({r1} vs {r2})")
        else:
            found[suite_name] = directory
    return found, dup_errors


def discover_suite_dirs(reports_dir: Path) -> dict[str, Path]:
    """Locate suite report directories under *reports_dir* (flat or nested artifact trees)."""
    found, _ = _discover_suite_bundles(reports_dir)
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
    suite_name: str, collected_path: Path
) -> tuple[dict[str, bool], dict[tuple[str, str], str], str, list[str]]:
    data = json.loads(collected_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items", []), list):
        raise ValueError("collected.json must contain an object with an 'items' list")
    stage_error = str(data.get("stage_error") or "").strip()
    declared_map, junit_map, errs = dict[str, bool](), dict[tuple[str, str], str](), list[str]()
    real_items = 0
    for entry in data.get("items", []):
        if not isinstance(entry, dict) or not entry.get("nodeid"):
            errs.append(f"{suite_name}: malformed item in collected.json")
            continue
        nid = str(entry["nodeid"])
        if nid in declared_map:
            errs.append(f"{suite_name}: duplicate collected nodeid {nid!r}")
            continue
        declared_map[nid] = bool(entry.get("declared_skip", False))
        junit_map[_nodeid_to_junit_key(nid)] = nid
        if not bool(entry.get("collection_skip", False)):
            real_items += 1
    raw_total = int(data.get("total_collected", len(declared_map)))
    if raw_total != len(declared_map):
        errs.append(f"{suite_name}: collected.json total_collected={raw_total} != {len(declared_map)} items")
    if "real_item_count" in data and int(data["real_item_count"]) != real_items:
        errs.append(f"{suite_name}: collected.json real_item_count={data['real_item_count']} != {real_items}")
    if stage_error:
        errs.append(f"{suite_name}: stage {stage_error!r} failed before test execution")
    elif not declared_map:
        errs.append(f"{suite_name}: 0 tests collected")
    elif real_items == 0:
        errs.append(f"{suite_name}: 0 real test items collected (all modules skipped during collection)")
    return declared_map, junit_map, stage_error, errs


def _classify_junit_case(tc: ET.Element) -> tuple[str, str, bool]:
    prop_decl = any(p.attrib.get("name") == "ci_declared_skip" for p in tc.findall("./properties/property"))
    if tc.find("error") is not None:
        return "error", "", prop_decl
    if tc.find("failure") is not None:
        return "failure", "", prop_decl
    if (skip_el := tc.find("skipped")) is not None:
        attr_msg = (skip_el.attrib.get("message") or "").strip()
        body_msg = (skip_el.text or "").strip()
        msg = body_msg if (attr_msg == "collection skipped" and body_msg) else (attr_msg or body_msg)
        return ("xfail" if skip_el.attrib.get("type", "") == "pytest.xfail" else "skip"), msg, prop_decl
    return "pass", "", prop_decl


def _reconcile_collected_items(
    suite_name: str,
    ledger: SuiteLedger,
    declared_by_nid: dict[str, bool],
    per_nid: dict[str, list[tuple[str, str, bool]]],
) -> None:
    for nid, is_decl_col in declared_by_nid.items():
        events = per_nid.get(nid)
        if not events:
            ledger.missing_results += 1
            continue
        is_teardown_pair = (
            len(events) == 2
            and events[1][0] == "error"
            and events[0][0] in ("pass", "failure", "skip", "xfail")
        )
        if len(events) > 1 and not is_teardown_pair:
            ledger.duplicate_results += len(events) - 1
            ledger.integrity_errors.append(
                f"{suite_name}: duplicate JUnit result for {nid!r} (x{len(events)})"
            )
        if any(ev[0] in ("failure", "error") for ev in events):
            ledger.failed += 1
        elif events[0][0] in ("pass", "xfail"):
            ledger.executed_pass_xfail += 1
        elif is_decl_col or events[0][2]:
            ledger.declared_skip += 1
        else:
            ledger.undeclared_runtime_skip += 1
            msg = events[0][1].splitlines()[0][:160] if events[0][1] else "runtime pytest.skip()"
            ledger.undeclared_skips.append(UndeclaredSkipRecord(suite_name, nid, msg))
    if ledger.missing_results > 0:
        ledger.integrity_errors.append(
            f"{suite_name}: {ledger.missing_results} collected item(s) missing from JUnit results"
        )


def _reconcile_one_suite(suite_name: str, suite_dir: Path) -> SuiteLedger:
    declared_by_nid, junit_to_nid, stage_err, col_errs = _load_collected_index(
        suite_name, suite_dir / "collected.json"
    )
    testcases = list(ET.parse(suite_dir / "junit.xml").getroot().iter("testcase"))
    ledger = SuiteLedger(
        suite_name,
        _resolve_platform(suite_name, suite_dir),
        collected=len(declared_by_nid),
        integrity_errors=list(col_errs),
    )
    per_nid: dict[str, list[tuple[str, str, bool]]] = {}
    for tc in testcases:
        cls_name, name = tc.attrib.get("classname", ""), tc.attrib.get("name", "")
        kind, skip_msg, prop_decl = _classify_junit_case(tc)
        if (nid := junit_to_nid.get((cls_name, name))) is not None:
            per_nid.setdefault(nid, []).append((kind, skip_msg, prop_decl))
            continue
        is_stage_err = cls_name == f"ci.{suite_name}" or (
            (not cls_name or not name or bool(stage_err)) and kind in ("error", "failure")
        )
        if is_stage_err:
            ledger.failed += 1
            if not stage_err:
                ledger.integrity_errors.append(f"{suite_name}: collection/stage error {cls_name or name}")
        else:
            ledger.unknown_results += 1
            if kind in ("error", "failure"):
                ledger.failed += 1
            raw_id = f"{cls_name}::{name}" if cls_name else name
            ledger.integrity_errors.append(f"{suite_name}: uncollected testcase in JUnit {raw_id!r}")

    _reconcile_collected_items(suite_name, ledger, declared_by_nid, per_nid)
    timings_path = suite_dir / "timings.json"
    if timings_path.is_file():
        try:
            tdata = json.loads(timings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tdata = None
        if isinstance(tdata, dict):
            failed_stage = str(tdata.get("failed_stage") or "").strip()
            t_exit = int(tdata.get("exit_code", 0) or 0)
            if (failed_stage or t_exit != 0) and not stage_err and ledger.failed == 0:
                stg = failed_stage or "execute"
                ledger.integrity_errors.append(
                    f"{suite_name}: suite runner failed (stage={stg}, exit_code={t_exit})"
                )
    return ledger


def _md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _render_coverage_and_skips(
    ledgers: Sequence[SuiteLedger], undeclared: Sequence[UndeclaredSkipRecord], *, strict_mode: bool
) -> list[str]:
    hdr = (
        "| Suite | Platform | Collected | Executed Pass/XFail | "
        "Declared Skip | Undeclared Runtime Skip | Failed | Missing | Coverage % |"
    )
    sep = "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = ["### 1. CI Test Coverage & Omission Matrix", "", hdr, sep]
    for lg in ledgers:
        lines.append(
            f"| `{_md(lg.suite)}` | `{_md(lg.platform)}` | {lg.collected} | {lg.executed_pass_xfail} | "
            f"{lg.declared_skip} | {lg.undeclared_runtime_skip} | {lg.failed} | {lg.missing_results} | "
            f"{lg.coverage_pct:.1f}% |"
        )
    tc, te = sum(x.collected for x in ledgers), sum(x.executed_pass_xfail for x in ledgers)
    td, tu = sum(x.declared_skip for x in ledgers), len(undeclared)
    tf, tm = sum(x.failed for x in ledgers), sum(x.missing_results for x in ledgers)
    tp = round((te * 100.0) / tc, 1) if tc > 0 else 0.0
    tot_row = (
        f"| **TOTAL** | **all** | **{tc}** | **{te}** | **{td}** | "
        f"**{tu}** | **{tf}** | **{tm}** | **{tp:.1f}%** |"
    )
    lines += [tot_row, ""]
    if not undeclared:
        return lines
    note = (
        "Strict enforcement is active (`--strict-runtime-skips`); undeclared runtime skips fail the gate."
        if strict_mode
        else (
            "Warn-first mode: replace body-level `pytest.skip()` with declarative `@pytest.mark.platforms`, "
            "`@pytest.mark.skipif`, or `@pytest.mark.ci_unscheduled` markers."
        )
    )
    alert = (
        f"> [!WARNING]\n> **{len(undeclared)} test item(s) skipped at runtime "
        f"without a declared skip marker.** {note}"
    )
    lines += ["### 2. Undeclared Runtime Skip Warning List", "", alert, ""]
    lines += [f"- `{rec.suite}`: `{rec.nodeid}` — {_md(rec.message)}" for rec in undeclared[:50]]
    if len(undeclared) > 50:
        lines.append(f"- ... and {len(undeclared) - 50} more undeclared runtime skips in the JSON ledger.")
    lines.append("")
    return lines


def _collect_suite_ledgers(
    reports_dir: Path, expected_suites: Sequence[str]
) -> tuple[list[SuiteLedger], list[str], list[str]]:
    discovered, dup_errors = _discover_suite_bundles(reports_dir)
    expected = [s.strip() for s in expected_suites if s.strip()]
    missing_suites, ledgers = list[str](), list[SuiteLedger]()
    req_files = ("collected.json", "junit.xml")
    for name in sorted(set(discovered) | set(expected)):
        if (suite_dir := discovered.get(name)) is None:
            missing_suites.append(f"{name} (report directory missing)")
        elif missing_parts := [p for p in req_files if not (suite_dir / p).is_file()]:
            missing_suites.append(f"{name} (missing {', '.join(missing_parts)})")
        else:
            try:
                ledgers.append(_reconcile_one_suite(name, suite_dir))
            except (OSError, ValueError, KeyError, ET.ParseError) as exc:
                missing_suites.append(f"{name} (corrupt report: {exc})")
    if not ledgers and not missing_suites:
        missing_suites.append(f"{reports_dir.name or str(reports_dir)} (no suite reports discovered)")
    return ledgers, missing_suites, dup_errors


def aggregate_reports(
    reports_dir: Path,
    *,
    expected_suites: Sequence[str] = (),
    strict_runtime_skips: bool = False,
) -> tuple[str, dict[str, Any], int]:
    """Reconcile all suite reports under *reports_dir* and return ``(markdown, ledger, exit_code)``."""
    ledgers, missing_suites, dup_errors = _collect_suite_ledgers(reports_dir, expected_suites)
    undeclared = [rec for lg in ledgers for rec in lg.undeclared_skips]
    integrity_errors = [*dup_errors, *(err for lg in ledgers for err in lg.integrity_errors)]
    md_lines = ["## PyPTO CI Test Coverage & Integrity Summary", ""]
    if missing_suites or integrity_errors:
        problems = ", ".join(f"`{_md(m)}`" for m in [*missing_suites, *integrity_errors][:25])
        md_lines += [f"> [!CAUTION]\n> **Suite report integrity violation(s):** {problems}", ""]
    md_lines += _render_coverage_and_skips(ledgers, undeclared, strict_mode=strict_runtime_skips)
    markdown = "\n".join(md_lines).rstrip() + "\n"
    exit_code = 1 if (missing_suites or integrity_errors or (strict_runtime_skips and undeclared)) else 0
    totals = dict(
        suites=len(ledgers),
        collected=sum(lg.collected for lg in ledgers),
        executed_pass_xfail=sum(lg.executed_pass_xfail for lg in ledgers),
        declared_skip=sum(lg.declared_skip for lg in ledgers),
        undeclared_runtime_skip=len(undeclared),
        failed=sum(lg.failed for lg in ledgers),
        missing_results=sum(lg.missing_results for lg in ledgers),
        duplicate_results=sum(lg.duplicate_results for lg in ledgers),
        unknown_results=sum(lg.unknown_results for lg in ledgers),
    )
    payload: dict[str, Any] = dict(
        missing_suites=missing_suites,
        integrity_errors=integrity_errors,
        strict_runtime_skips=strict_runtime_skips,
        exit_code=exit_code,
        totals=totals,
        suites=[lg.to_dict() for lg in ledgers],
        undeclared_runtime_skips=[u.to_dict() for u in undeclared],
    )
    return markdown, payload, exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for post-run CI report reconciliation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--expected-suites", default="")
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--ledger-out", type=Path, default=None)
    parser.add_argument("--strict-runtime-skips", action="store_true", default=False)
    args = parser.parse_args(argv)

    expected = [tok.strip() for tok in args.expected_suites.split(",") if tok.strip()]
    markdown, payload, exit_code = aggregate_reports(
        args.reports_dir, expected_suites=expected, strict_runtime_skips=args.strict_runtime_skips
    )
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(markdown, encoding="utf-8")
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY", "").strip():
        summary_path = Path(step_summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("a", encoding="utf-8") as handle:
            handle.write(markdown)
    if args.ledger_out is not None:
        write_json_file(args.ledger_out, payload)
    if args.summary_out is None and not step_summary:
        sys.stdout.write(markdown)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
