# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CI-only pytest plugin emitting a single-entry monotonically advancing group progress bar."""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic as _monotonic
from typing import Any, cast

import pytest

from tests.ci.progress import HEARTBEAT_SEC, ProgressLayout, counts_str, group_name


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
    def __init__(self, config: pytest.Config) -> None:
        self._config, self._groups = config, dict[str, _Group]()
        self._ids: Sequence[str] = ()
        self._recorded = self._in_summary = False
        self._total = self._done_groups = 0
        self._start = self._last_emit = _monotonic()
        self._streaming = config.getoption("xmlpath", default=None) and any(
            config.getoption(option, default=None)
            for option in ("stream_window", "stream_validation", "stream_deferred")
        )

    def _emit(self, line: str, *, red: bool = False) -> None:
        tr: Any = self._config.pluginmanager.getplugin("terminalreporter")
        if tr is not None:
            tr.ensure_newline()
            tr.write_line(line, **({"red": True, "bold": True} if red else {}))
            tr.flush()
        else:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    def _record_ids(self, nodeids: Sequence[str]) -> None:
        if self._recorded:
            return
        self._recorded = True
        self._ids = nodeids
        for nid in nodeids:
            gname = group_name(nid)
            self._groups.setdefault(gname, _Group(gname)).total += 1
            self._total += 1
        self._last_emit = _monotonic()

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
        now, nid, gname = _monotonic(), report.nodeid, group_name(report.nodeid)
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
        if self._streaming and (done == grp.total or now - self._last_emit >= HEARTBEAT_SEC):
            # A pass can cover just part of a suite group. Count a test only
            # after teardown, when its final outcome is known.
            snapshot = {
                g.name: (Counter(g.outcomes[nid] for nid in g.finished), g.start, g.end)
                for g in self._groups.values()
                if g.finished
            }
            stem = Path(self._config.getoption("xmlpath")).stem
            self._emit(f"PYPTO_PROGRESS={json.dumps((stem, snapshot))}")
        layout = ProgressLayout(self._groups.keys(), self._total)
        tot_done = sum(len(g.finished) for g in self._groups.values())
        if not grp.reported and grp.total > 0 and done >= grp.total:
            grp.reported = True
            self._done_groups += 1
            self._emit(
                layout.line(self._done_groups, tot_done, gname, counts_str(grp.counts()), grp.elapsed(now))
            )
            self._last_emit = now
        elif (now - self._last_emit) >= HEARTBEAT_SEC and tot_done < self._total:
            agg = sum((g.counts() for g in self._groups.values()), Counter[str]())
            self._emit(layout.line(None, tot_done, "running...", counts_str(agg), now - self._start))
            self._last_emit = now

    def pytest_sessionfinish(self) -> None:
        """Save exact IDs on the controller, once per pass, including setup skips and interrupted tests."""
        directory = self._config.getoption("ci_case_dir")
        if directory is None:
            return
        xml = self._config.getoption("xmlpath")
        stem = Path(xml).stem if xml else "collected"
        cases: dict[str, str | None] = dict.fromkeys(self._ids)
        for group in self._groups.values():
            for nid in group.finished:
                cases[nid] = group.outcomes[nid]
        path = Path(directory) / f"{stem}.cases.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")

    @pytest.hookimpl(tryfirst=True, wrapper=True)
    def pytest_terminal_summary(
        self, terminalreporter: Any, exitstatus: int, config: pytest.Config
    ) -> Generator[None, Any, Any]:
        self._in_summary = True
        if self._groups and not self._config.option.collectonly:
            now, agg, tot_done, tot_items = _monotonic(), Counter[str](), 0, 0
            layout = ProgressLayout(self._groups.keys(), self._total)
            terminalreporter.write_sep("=", "grouped test progress summary")
            for g in sorted(self._groups.values(), key=lambda x: x.name):
                done, cnt = max(len(g.finished), len(g.outcomes)), g.counts()
                tot_done, tot_items, agg = tot_done + done, tot_items + max(g.total, done), agg + cnt
                terminalreporter.write_line(layout.summary(g.name, done, g.total, cnt, g.elapsed(now)))
            elapsed = max(0.0, now - self._start)
            terminalreporter.write_line(layout.summary("TOTAL", tot_done, tot_items, agg, elapsed))
        return (yield)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--ci-case-dir", help="Directory for per-pass pytest node IDs and outcomes")


def pytest_configure(config: pytest.Config) -> None:
    if not hasattr(config, "workerinput") and (
        not config.option.collectonly or config.getoption("ci_case_dir")
    ):
        config.pluginmanager.register(_CIProgressPlugin(config), "_ci_progress")
