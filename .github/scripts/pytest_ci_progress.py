# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CI-only pytest plugin for incremental grouped progress bars and immediate failure output."""

from __future__ import annotations

import sys
import time
from collections import Counter
from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, cast

import pytest

_BAR_WIDTH, _HEARTBEAT_SEC, _STEP_PCT, _MIN_STEP_ITEMS = 20, 15.0, 25, 20


def _group_name(nodeid: str) -> str:
    raw = nodeid.split("::", 1)[0].replace("\\", "/")
    parts = [p for p in PurePosixPath(raw).parts if p not in ("", ".")]
    if len(parts) >= 2 and parts[0] == "tests":
        sec, subs = parts[1], parts[2:-1]
        if sec == "ut":
            return f"ut/{subs[0]}" if subs else "ut"
        return ("/".join(("st", *subs[:2])) if subs else "st") if sec == "st" else sec
    return parts[0] if len(parts) >= 2 else "."


@dataclass
class _Group:
    name: str
    total: int = 0
    next_pct: int = 100
    outcomes: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    finished: set[str] = field(default_factory=lambda: set[str]())
    start: float | None = None
    end: float | None = None

    def counts(self) -> Counter[str]:
        return Counter(self.outcomes.values())

    def elapsed(self, now: float) -> float:
        return 0.0 if self.start is None else max(0.0, (self.end or now) - self.start)


class _CIProgressPlugin:
    def __init__(self, config: pytest.Config) -> None:
        self._config, self._groups = config, dict[str, _Group]()
        self._recorded = self._in_summary = False
        self._total = 0
        self._start = self._last_emit = time.monotonic()

    def _emit(self, line: str, *, red: bool = False) -> None:
        tr: Any = self._config.pluginmanager.getplugin("terminalreporter")
        if tr is not None:
            tr.ensure_newline()
            tr.write_line(line, **({"red": True, "bold": True} if red else {}))
            tr.flush()
        else:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    def _line(self, name: str, done: int, total: int, cnt: Counter[str], elapsed: float, pfx: str) -> str:
        eff = max(total, done)
        pct = 100 if eff <= 0 else min(100, (done * 100) // eff)
        fill = _BAR_WIDTH if eff <= 0 else (min(max(done, 0), eff) * _BAR_WIDTH) // eff
        f_ch, e_ch = ("\u2588", "\u2591") if "utf" in (sys.stdout.encoding or "utf-8").lower() else ("#", "-")
        nw, cw = max(14, *(len(n) for n in self._groups)), max(4, len(str(max(self._total, eff))))
        parts = [f"pass={cnt['pass']}", f"fail={cnt['fail']}"] + ([f"err={cnt['err']}"] if cnt["err"] else [])
        parts += [f"skip={cnt['skip']}"] + [f"{k}={cnt[k]}" for k in ("xfail", "xpass") if cnt[k]]
        return (
            f"{pfx}{name:<{nw}} [{f_ch * fill}{e_ch * (_BAR_WIDTH - fill)}] {pct:3d}% "
            f"({done:>{cw}}/{eff:>{cw}})  {' '.join(parts)}  ({elapsed:.1f}s)"
        )

    def _record_ids(self, nodeids: Sequence[str]) -> None:
        if self._recorded:
            return
        self._recorded = True
        for nid in nodeids:
            gname = _group_name(nid)
            self._groups.setdefault(gname, _Group(gname)).total += 1
            self._total += 1
        for grp in self._groups.values():
            grp.next_pct = _STEP_PCT if grp.total >= _MIN_STEP_ITEMS else 100
        self._last_emit = time.monotonic()

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]) -> None:
        self._record_ids([it.nodeid for it in items])

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node: Any, ids: Sequence[str]) -> None:
        self._record_ids(ids)

    @pytest.hookimpl(tryfirst=True, wrapper=True)
    def pytest_report_teststatus(
        self, report: pytest.TestReport | pytest.CollectReport, config: pytest.Config
    ) -> Generator[None, Any, Any]:
        res: Any = yield
        if not self._in_summary and not isinstance(report, pytest.CollectReport) and isinstance(res, tuple):
            seq = cast(tuple[Any, ...], res)
            return (seq[0], "", "") if len(seq) == 3 and getattr(report, "when", None) else seq
        return res

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        now, nid, gname = time.monotonic(), report.nodeid, _group_name(report.nodeid)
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
            state = ("xfail" if hasattr(report, "wasxfail") else "skip") if report.skipped else "pass"
            grp.outcomes[nid] = state
        grp.finished.add(nid)
        grp.end, done = now, len(grp.finished)
        if grp.total > 0 and (pct := min(100, (done * 100) // grp.total)) >= grp.next_pct:
            while grp.next_pct <= pct:
                grp.next_pct += _STEP_PCT
            self._emit(self._line(gname, done, grp.total, grp.counts(), grp.elapsed(now), "[group] "))
            self._last_emit = now
        elif (now - self._last_emit) >= _HEARTBEAT_SEC:
            tot = sum(len(g.finished) for g in self._groups.values())
            if tot < self._total:
                agg = sum((g.counts() for g in self._groups.values()), Counter[str]())
                self._emit(self._line("TOTAL", tot, self._total, agg, now - self._start, "[total] "))
                self._last_emit = now

    @pytest.hookimpl(tryfirst=True, wrapper=True)
    def pytest_terminal_summary(
        self, terminalreporter: Any, exitstatus: int, config: pytest.Config
    ) -> Generator[None, Any, Any]:
        self._in_summary = True
        if self._groups:
            now, agg, tot_done, tot_items = time.monotonic(), Counter[str](), 0, 0
            terminalreporter.write_sep("=", "grouped test progress summary")
            for g in sorted(self._groups.values(), key=lambda x: x.name):
                done, cnt = max(len(g.finished), len(g.outcomes)), g.counts()
                tot_done, tot_items, agg = tot_done + done, tot_items + max(g.total, done), agg + cnt
                terminalreporter.write_line(self._line(g.name, done, g.total, cnt, g.elapsed(now), "  "))
            elapsed = max(0.0, now - self._start)
            terminalreporter.write_line(self._line("TOTAL", tot_done, tot_items, agg, elapsed, "  "))
        return (yield)


def pytest_configure(config: pytest.Config) -> None:
    if not cast(Any, config).getoption("collectonly", default=False) and not hasattr(config, "workerinput"):
        config.pluginmanager.register(_CIProgressPlugin(config), "_ci_progress")
