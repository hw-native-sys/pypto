# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CI-only pytest plugin emitting grouped progress and clustered root-cause diagnostics."""

from __future__ import annotations

import os
import sys
import types
import warnings
from collections import Counter
from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from time import monotonic as _monotonic
from typing import TYPE_CHECKING, Any, cast

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

if TYPE_CHECKING:
    from tests.ci.diagnostics import (
        DiagnosticsReport,
        format_github_annotations,
        format_job_digest,
        write_json_file,
    )
else:
    # Load by file path to avoid PEP 420 shadowing by installed `tests` packages;
    # register in `sys.modules` before `exec` so `@dataclass` resolves `__module__`;
    # compile with `annotations.compiler_flag` so `.github/scripts/` stays importable
    # on Python 3.8/3.9 CI hosts without `from __future__` inside `tests/ci/`.
    _DIAG_PATH = _REPO_ROOT / "tests" / "ci" / "diagnostics.py"
    _DIAG_MOD = types.ModuleType("_pypto_ci_diagnostics")
    _DIAG_MOD.__file__ = str(_DIAG_PATH)
    sys.modules[_DIAG_MOD.__name__] = _DIAG_MOD
    _DIAG_CODE = compile(
        _DIAG_PATH.read_text(encoding="utf-8"),
        str(_DIAG_PATH),
        "exec",
        flags=annotations.compiler_flag,
        dont_inherit=True,
    )
    exec(_DIAG_CODE, _DIAG_MOD.__dict__)  # noqa: S102
    DiagnosticsReport = _DIAG_MOD.DiagnosticsReport
    format_github_annotations = _DIAG_MOD.format_github_annotations
    format_job_digest = _DIAG_MOD.format_job_digest
    write_json_file = _DIAG_MOD.write_json_file

_BAR_WIDTH, _HEARTBEAT_SEC = 20, 15.0


def _group_name(nodeid: str) -> str:
    raw = nodeid.split("::", 1)[0].replace("\\", "/")
    parts = [p for p in PurePosixPath(raw).parts if p not in ("", ".")]
    if len(parts) >= 2 and parts[0] == "tests":
        sec, subs = parts[1], parts[2:-1]
        if sec == "ut":
            return f"ut/{subs[0]}" if subs else "ut"
        return ("/".join(("st", *subs[:2])) if subs else "st") if sec == "st" else sec
    return parts[0] if len(parts) >= 2 else "."


def _counts_str(cnt: Counter[str]) -> str:
    parts = [f"pass={cnt['pass']}", f"fail={cnt['fail']}"] + ([f"err={cnt['err']}"] if cnt["err"] else [])
    return " ".join(parts + [f"skip={cnt['skip']}"] + [f"{k}={cnt[k]}" for k in ("xfail", "xpass") if cnt[k]])


def _bar_pct(done: int, total: int) -> tuple[str, int]:
    eff = max(total, done)
    if eff <= 0 or done >= eff:
        pct, fill = 100, _BAR_WIDTH
    elif done <= 0:
        pct, fill = 0, 0
    else:
        pct, fill = min(99, max(1, (done * 100) // eff)), (done * _BAR_WIDTH) // eff
    f_ch, e_ch = ("\u2588", "\u2591") if "utf" in (sys.stdout.encoding or "utf-8").lower() else ("#", "-")
    return f"[{f_ch * fill}{e_ch * (_BAR_WIDTH - fill)}]", pct


def _resolve_opt_path(config: pytest.Config, opt_name: str, env_name: str) -> Path | None:
    raw = cast(Any, config).getoption(opt_name, default=None) or os.environ.get(env_name)
    text = str(raw).strip() if raw else ""
    return Path(text) if text else None


def _report_traceback_text(report: pytest.TestReport | pytest.CollectReport) -> str:
    longrepr_text = getattr(report, "longreprtext", "")
    if isinstance(longrepr_text, str) and longrepr_text.strip():
        return longrepr_text
    raw = getattr(report, "longrepr", None)
    return str(raw) if raw is not None else "Test failed without traceback"


@dataclass
class _Group:
    name: str
    total: int = 0
    reported: bool = False
    outcomes: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    finished: set[str] = field(default_factory=lambda: set[str]())
    start: float | None = None
    end: float | None = None

    def counts(self) -> Counter[str]:
        return Counter(self.outcomes.values())

    def elapsed(self, now: float) -> float:
        return 0.0 if self.start is None else max(0.0, (self.end or now) - self.start)


class _CIProgressPlugin:
    def __init__(self, config: pytest.Config, *, collect_only: bool, diagnostics_path: Path | None) -> None:
        raw_suite = cast(Any, config).getoption("ci_suite_name", default=None) or os.environ.get(
            "PYPTO_CI_SUITE_NAME"
        )
        self._config, self._groups, self._collect_only = config, dict[str, _Group](), collect_only
        self._diagnostics_path = diagnostics_path
        self._suite_name = (str(raw_suite).strip() if raw_suite else "") or "pytest"
        self._diagnostics = DiagnosticsReport(suite=self._suite_name)
        self._failed_recorded = set[str]()
        self._recorded = self._in_summary = False
        self._total = self._done_groups = 0
        self._start = self._last_emit = _monotonic()

    def _emit(self, line: str, *, red: bool = False) -> None:
        tr: Any = self._config.pluginmanager.getplugin("terminalreporter")
        if tr is not None:
            tr.ensure_newline()
            tr.write_line(line, **({"red": True, "bold": True} if red else {}))
            tr.flush()
        else:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    def _summary_line(self, name: str, done: int, total: int, cnt: Counter[str], elapsed: float) -> str:
        eff = max(total, done)
        bar, pct = _bar_pct(done, eff)
        nw, cw = max(14, *(len(n) for n in self._groups)), max(4, len(str(max(self._total, eff))))
        return (
            f"  {name:<{nw}} {bar} {pct:3d}% ({done:>{cw}}/{eff:>{cw}})  {_counts_str(cnt)}  ({elapsed:.1f}s)"
        )

    def _record_ids(self, nodeids: Sequence[str]) -> None:
        if self._recorded or self._collect_only:
            return
        self._recorded = True
        for nid in nodeids:
            gname = _group_name(nid)
            self._groups.setdefault(gname, _Group(gname)).total += 1
            self._total += 1
        self._last_emit = _monotonic()

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]) -> None:
        del config
        self._record_ids([it.nodeid for it in items])

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node: Any, ids: Sequence[str]) -> None:
        del node
        self._record_ids(ids)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.failed:
            nid = report.nodeid or "<collection>"
            if nid not in self._failed_recorded:
                self._failed_recorded.add(nid)
                self._diagnostics.record_failure(nid, _report_traceback_text(report), repo_root=_REPO_ROOT)

    @pytest.hookimpl(tryfirst=True, wrapper=True)
    def pytest_report_teststatus(
        self, report: pytest.TestReport | pytest.CollectReport, config: pytest.Config
    ) -> Generator[None, Any, Any]:
        del config
        res: Any = yield
        suppress = (
            not self._collect_only and not self._in_summary and not isinstance(report, pytest.CollectReport)
        )
        if suppress and isinstance(res, tuple):
            seq = cast(tuple[Any, ...], res)
            return (seq[0], "", "") if len(seq) == 3 and getattr(report, "when", None) else seq
        return res

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.failed:
            key = report.nodeid if report.when in ("setup", "call") else f"{report.nodeid}::teardown"
            if key not in self._failed_recorded:
                self._failed_recorded.add(key)
                self._diagnostics.record_failure(
                    report.nodeid, _report_traceback_text(report), repo_root=_REPO_ROOT
                )
        if self._collect_only:
            return
        now, nid, gname = _monotonic(), report.nodeid, _group_name(report.nodeid)
        grp = self._groups.setdefault(gname, _Group(gname))
        grp.start = now if grp.start is None else grp.start
        if report.when in ("setup", "call"):
            if report.failed:
                is_setup = report.when == "setup"
                grp.outcomes[nid] = "err" if is_setup else "fail"
                label, suffix = ("ERROR ", " (setup)") if is_setup else ("FAILED", "")
                self._emit(f"{label} [{gname}] {nid}{suffix}", red=True)
            elif report.skipped:
                grp.outcomes[nid] = "xfail" if hasattr(report, "wasxfail") else "skip"
            elif report.when == "call" and report.passed:
                grp.outcomes[nid] = "xpass" if hasattr(report, "wasxfail") else "pass"
            return
        if report.failed:
            is_td = report.when == "teardown"
            self._emit(f"{'ERROR ' if is_td else 'FAILED'} [{gname}] {nid} ({report.when})", red=True)
            if grp.outcomes.get(nid) != "fail":
                grp.outcomes[nid] = "err" if is_td else "fail"
        elif nid not in grp.outcomes:
            grp.outcomes[nid] = (
                ("xfail" if hasattr(report, "wasxfail") else "skip") if report.skipped else "pass"
            )
        grp.finished.add(nid)
        grp.end = now
        self._maybe_emit_progress(grp, gname, len(grp.finished), now)

    def _maybe_emit_progress(self, grp: _Group, gname: str, done: int, now: float) -> None:
        num_g = max(1, len(self._groups))
        gw, nw = len(str(num_g)), max(14, *(len(n) for n in self._groups))
        tot_done = sum(len(g.finished) for g in self._groups.values())
        if not grp.reported and grp.total > 0 and done >= grp.total:
            grp.reported, self._done_groups, self._last_emit = True, self._done_groups + 1, now
            bar, pct = _bar_pct(tot_done, self._total)
            prefix = f"[{self._done_groups:>{gw}}/{num_g:>{gw}}] {bar} {pct:3d}%"
            self._emit(f"{prefix}  {gname:<{nw}}  {_counts_str(grp.counts())}  ({grp.elapsed(now):.1f}s)")
        elif (now - self._last_emit) >= _HEARTBEAT_SEC and tot_done < self._total:
            self._last_emit = now
            bar, pct = _bar_pct(tot_done, self._total)
            agg = sum((g.counts() for g in self._groups.values()), Counter[str]())
            prefix = f"[{'.' * gw}/{num_g:>{gw}}] {bar} {pct:3d}%  {'running...':<{nw}}"
            self._emit(f"{prefix}  {_counts_str(agg)}  ({now - self._start:.1f}s)")

    def pytest_warning_recorded(
        self,
        warning_message: warnings.WarningMessage,
        when: str,
        nodeid: str,
        location: tuple[str, int, str] | None,
    ) -> None:
        del when, nodeid
        cat = getattr(warning_message, "category", None)
        w_type = cat.__name__ if isinstance(cat, type) else "Warning"
        w_file = str(warning_message.filename or (location[0] if location else "<unknown>"))
        w_line = int(warning_message.lineno or (location[1] if location else 0))
        self._diagnostics.record_warning(
            w_type, w_file, w_line, str(warning_message.message), repo_root=_REPO_ROOT
        )

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        del session, exitstatus
        if self._diagnostics_path is not None:
            write_json_file(self._diagnostics_path, self._diagnostics.to_dict())
        if self._diagnostics.total_failures > 0 or (
            self._diagnostics_path is not None and not self._collect_only
        ):
            for line in format_job_digest(self._diagnostics).splitlines():
                self._emit(line)
            if os.environ.get("GITHUB_ACTIONS") == "true" and self._diagnostics.total_failures > 0:
                if annotations := format_github_annotations(self._diagnostics):
                    sys.stdout.write(annotations + "\n")
                    sys.stdout.flush()

    @pytest.hookimpl(tryfirst=True, wrapper=True)
    def pytest_terminal_summary(
        self, terminalreporter: Any, exitstatus: int, config: pytest.Config
    ) -> Generator[None, Any, Any]:
        del exitstatus, config
        self._in_summary = True
        if not self._collect_only and self._groups:
            now, agg, tot_done, tot_items = _monotonic(), Counter[str](), 0, 0
            terminalreporter.write_sep("=", "grouped test progress summary")
            for g in sorted(self._groups.values(), key=lambda x: x.name):
                done, cnt = max(len(g.finished), len(g.outcomes)), g.counts()
                tot_done, tot_items, agg = tot_done + done, tot_items + max(g.total, done), agg + cnt
                terminalreporter.write_line(self._summary_line(g.name, done, g.total, cnt, g.elapsed(now)))
            terminalreporter.write_line(
                self._summary_line("TOTAL", tot_done, tot_items, agg, max(0.0, now - self._start))
            )
        return (yield)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("ci-progress", "CI progress and structured diagnostics")
    group.addoption("--ci-diagnostics-json", action="store", default=None, dest="ci_diagnostics_json")
    group.addoption("--ci-suite-name", action="store", default=None, dest="ci_suite_name")


def pytest_configure(config: pytest.Config) -> None:
    collect_only = bool(cast(Any, config).getoption("collectonly", default=False))
    diagnostics_path = _resolve_opt_path(config, "ci_diagnostics_json", "PYPTO_CI_DIAGNOSTICS_JSON")
    if not hasattr(config, "workerinput") and (not collect_only or diagnostics_path is not None):
        plugin = _CIProgressPlugin(config, collect_only=collect_only, diagnostics_path=diagnostics_path)
        config.pluginmanager.register(plugin, "_ci_progress")
