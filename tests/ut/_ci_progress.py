# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pytest plugin emitting compact grouped ASCII progress bars and real-time CI failures.

Pure standard library + pytest (zero ``pypto`` imports) so it can be loaded in any test
environment via ``-p tests.ut._ci_progress --ci-grouped-progress``.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, cast

import pytest

_UNICODE_FILLED = "\u2588"
_UNICODE_EMPTY = "\u2591"
_ASCII_FILLED = "#"
_ASCII_EMPTY = "-"
_DEFAULT_BAR_WIDTH = 20
_DEFAULT_HEARTBEAT_SECONDS = 20.0
_MAX_ACTIVE_GROUPS_DISPLAY = 5


def group_for_nodeid(nodeid: str) -> str:
    """Map a pytest nodeid to a logical directory group name."""
    file_part = nodeid.split("::", 1)[0].replace("\\", "/")
    parts = [part for part in PurePosixPath(file_part).parts if part not in ("", ".")]
    if not parts:
        return "."
    if parts[0] == "tests" and len(parts) >= 2:
        section = parts[1]
        subdirs = parts[2:-1]
        if section == "ut":
            return f"ut/{subdirs[0]}" if subdirs else "ut"
        if section == "lint":
            return "lint"
        if section == "st":
            if len(subdirs) >= 2:
                return f"st/{subdirs[0]}/{subdirs[1]}"
            if len(subdirs) == 1:
                return f"st/{subdirs[0]}"
            return "st"
        return section
    if len(parts) >= 2:
        return parts[0]
    return "."


def format_progress_bar(
    done: int,
    total: int,
    width: int = _DEFAULT_BAR_WIDTH,
    *,
    filled: str = _UNICODE_FILLED,
    empty: str = _UNICODE_EMPTY,
) -> str:
    """Render a fixed-width progress bar like ``[██████████░░░░░░░░░░]``."""
    if width <= 0:
        return "[]"
    if total <= 0:
        fill_count = width
    else:
        clamped = min(max(done, 0), total)
        fill_count = (clamped * width) // total
    return "[" + (filled * fill_count) + (empty * (width - fill_count)) + "]"


def format_counts(
    passed: int,
    failed: int,
    errors: int,
    skipped: int,
    xfailed: int = 0,
    xpassed: int = 0,
) -> str:
    """Format compact outcome counters for a group or overall progress line."""
    parts = [f"pass={passed}", f"fail={failed}"]
    if errors > 0:
        parts.append(f"err={errors}")
    parts.append(f"skip={skipped}")
    if xfailed > 0:
        parts.append(f"xfail={xfailed}")
    if xpassed > 0:
        parts.append(f"xpass={xpassed}")
    return " ".join(parts)


def format_group_line(
    name: str,
    done: int,
    total: int,
    counts: str,
    elapsed: float,
    *,
    name_width: int = 14,
    count_width: int = 4,
    prefix: str = "[group] ",
    bar_width: int = _DEFAULT_BAR_WIDTH,
    bar_chars: tuple[str, str] = (_UNICODE_FILLED, _UNICODE_EMPTY),
) -> str:
    """Format a single group completion or summary table line."""
    effective_total = max(total, done)
    pct = 100 if effective_total <= 0 else min(100, (done * 100) // effective_total)
    filled, empty = bar_chars
    bar = format_progress_bar(done, effective_total, width=bar_width, filled=filled, empty=empty)
    return (
        f"{prefix}{name:<{name_width}} {bar} {pct:3d}% "
        f"({done:>{count_width}}/{effective_total:>{count_width}})  {counts}  ({elapsed:.1f}s)"
    )


def format_heartbeat_line(
    done: int,
    total: int,
    counts: str,
    active_groups: Sequence[str],
    elapsed: float,
) -> str:
    """Format an overall periodic progress heartbeat line."""
    effective_total = max(total, done)
    pct = 100 if effective_total <= 0 else min(100, (done * 100) // effective_total)
    active_list = sorted(active_groups)
    if len(active_list) > _MAX_ACTIVE_GROUPS_DISPLAY:
        shown = active_list[:_MAX_ACTIVE_GROUPS_DISPLAY]
        shown.append(f"+{len(active_list) - _MAX_ACTIVE_GROUPS_DISPLAY}")
        active_str = ",".join(shown)
    elif active_list:
        active_str = ",".join(active_list)
    else:
        active_str = "-"
    return f"[progress] {done}/{effective_total} ({pct:3d}%)  {counts}  active={active_str}  ({elapsed:.1f}s)"


@dataclass
class _GroupStats:
    """Per-group test collection and execution accounting."""

    name: str
    total: int = 0
    outcomes: dict[str, str] = field(default_factory=dict)
    finished: set[str] = field(default_factory=set)
    start_time: float | None = None
    end_time: float | None = None
    completed_reported: bool = False

    def counts(self) -> tuple[int, int, int, int, int, int]:
        """Return ``(passed, failed, errors, skipped, xfailed, xpassed)``."""
        passed = failed = errors = skipped = xfailed = xpassed = 0
        for state in self.outcomes.values():
            if state == "pass":
                passed += 1
            elif state == "fail":
                failed += 1
            elif state == "error":
                errors += 1
            elif state == "skip":
                skipped += 1
            elif state == "xfail":
                xfailed += 1
            elif state == "xpass":
                xpassed += 1
        return passed, failed, errors, skipped, xfailed, xpassed

    def done_count(self) -> int:
        """Return deduplicated completed test count for this group."""
        return len(self.finished)

    def duration(self, now: float | None = None) -> float:
        """Return elapsed wall time in seconds for this group."""
        if self.start_time is None:
            return 0.0
        end = self.end_time if self.end_time is not None else (now if now is not None else self.start_time)
        return max(0.0, end - self.start_time)


def _select_bar_chars(stream: Any = None) -> tuple[str, str]:
    """Use Unicode block glyphs on UTF-8 streams and fall back to ASCII otherwise."""
    encoding = getattr(stream, "encoding", None) or "utf-8"
    try:
        (_UNICODE_FILLED + _UNICODE_EMPTY).encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return _ASCII_FILLED, _ASCII_EMPTY
    return _UNICODE_FILLED, _UNICODE_EMPTY


def _get_config_option(config: pytest.Config, name: str, default: Any = None) -> Any:
    """Read a pytest option safely across pytest 7.0 (``Notset`` stub) and pytest 8/9."""
    return cast(Any, config).getoption(name, default=default)


class _CIGroupedProgressPlugin:
    """Controller-side pytest plugin for compact grouped progress and real-time failures."""

    def __init__(
        self,
        config: pytest.Config,
        *,
        clock: Callable[[], float] = time.monotonic,
        heartbeat_interval: float | None = None,
    ) -> None:
        self._config = config
        self._clock = clock
        self._heartbeat_interval = (
            float(_get_config_option(config, "--ci-progress-heartbeat", _DEFAULT_HEARTBEAT_SECONDS))
            if heartbeat_interval is None
            else heartbeat_interval
        )
        self._groups: dict[str, _GroupStats] = {}
        self._totals_recorded = False
        self._total_items = 0
        now = clock()
        self._session_start = now
        self._last_progress_emit = now
        self._in_summary = False

    def _get_group(self, name: str) -> _GroupStats:
        group = self._groups.get(name)
        if group is None:
            group = _GroupStats(name=name)
            self._groups[name] = group
        return group

    def _terminal_reporter(self) -> Any:
        return self._config.pluginmanager.getplugin("terminalreporter")

    def _bar_chars(self, reporter: Any = None) -> tuple[str, str]:
        tr = reporter if reporter is not None else self._terminal_reporter()
        stream = getattr(getattr(tr, "_tw", None), "_file", None) if tr is not None else sys.stdout
        return _select_bar_chars(stream)

    def _emit(self, line: str, *, red: bool = False, bold: bool = False) -> None:
        tr = self._terminal_reporter()
        if tr is not None:
            tr.ensure_newline()
            markup: dict[str, bool] = {}
            if red:
                markup["red"] = True
            if bold:
                markup["bold"] = True
            tr.write_line(line, **markup)
            tr.flush()
            return
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def _record_collected_nodeids(self, nodeids: Sequence[str]) -> None:
        if self._totals_recorded:
            return
        self._totals_recorded = True
        for nodeid in nodeids:
            group = self._get_group(group_for_nodeid(nodeid))
            group.total += 1
            self._total_items += 1

    def _overall_counts(self) -> tuple[int, int, int, int, int, int, int]:
        done = passed = failed = errors = skipped = xfailed = xpassed = 0
        for group in self._groups.values():
            done += group.done_count()
            p, f, e, s, xf, xp = group.counts()
            passed += p
            failed += f
            errors += e
            skipped += s
            xfailed += xf
            xpassed += xp
        return done, passed, failed, errors, skipped, xfailed, xpassed

    def _maybe_emit_group_or_heartbeat(self, group: _GroupStats, now: float) -> None:
        bar_chars = self._bar_chars()
        if not group.completed_reported and group.total > 0 and group.done_count() >= group.total:
            group.completed_reported = True
            name_width = max(14, *(len(name) for name in self._groups))
            count_width = max(4, len(str(group.total)))
            counts = format_counts(*group.counts())
            self._emit(
                format_group_line(
                    group.name,
                    group.done_count(),
                    group.total,
                    counts,
                    group.duration(now),
                    name_width=name_width,
                    count_width=count_width,
                    bar_chars=bar_chars,
                )
            )
            self._last_progress_emit = now
            return

        if self._heartbeat_interval <= 0 or (now - self._last_progress_emit) < self._heartbeat_interval:
            return
        done, passed, failed, errors, skipped, xfailed, xpassed = self._overall_counts()
        if self._total_items > 0 and done >= self._total_items:
            return
        active = [
            g.name for g in self._groups.values() if g.start_time is not None and not g.completed_reported
        ]
        counts = format_counts(passed, failed, errors, skipped, xfailed, xpassed)
        self._emit(
            format_heartbeat_line(
                done,
                self._total_items,
                counts,
                active,
                max(0.0, now - self._session_start),
            )
        )
        self._last_progress_emit = now

    def pytest_sessionstart(self, session: pytest.Session) -> None:
        now = self._clock()
        self._session_start = now
        self._last_progress_emit = now

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]) -> None:
        self._record_collected_nodeids([item.nodeid for item in items])

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node: Any, ids: Sequence[str]) -> None:
        # Every xdist worker reports the full collected id list; record totals once.
        self._record_collected_nodeids(ids)

    @pytest.hookimpl(tryfirst=True, wrapper=True)
    def pytest_report_teststatus(
        self, report: pytest.TestReport | pytest.CollectReport, config: pytest.Config
    ) -> Generator[None, Any, Any]:
        result = yield
        if (
            not self._in_summary
            and not isinstance(report, pytest.CollectReport)
            and getattr(report, "when", None) is not None
            and isinstance(result, tuple)
            and len(result) == 3
        ):
            # Preserve stats accounting (category) while suppressing per-test dots/lines,
            # including pytest-forked / pytest-xdist crash reports (when == "???").
            return (result[0], "", "")
        return result

    def _record_setup_report(self, group: _GroupStats, report: pytest.TestReport) -> None:
        if report.failed:
            group.outcomes[report.nodeid] = "error"
            self._emit(f"ERROR  [{group.name}] {report.nodeid} (setup)", red=True, bold=True)
        elif report.skipped:
            group.outcomes[report.nodeid] = "xfail" if hasattr(report, "wasxfail") else "skip"

    def _record_call_report(self, group: _GroupStats, report: pytest.TestReport) -> None:
        if report.failed:
            group.outcomes[report.nodeid] = "fail"
            self._emit(f"FAILED [{group.name}] {report.nodeid}", red=True, bold=True)
        elif report.skipped:
            group.outcomes[report.nodeid] = "xfail" if hasattr(report, "wasxfail") else "skip"
        elif report.passed:
            group.outcomes[report.nodeid] = "xpass" if hasattr(report, "wasxfail") else "pass"

    def _record_teardown_report(self, group: _GroupStats, report: pytest.TestReport, now: float) -> None:
        if report.failed:
            self._emit(f"ERROR  [{group.name}] {report.nodeid} (teardown)", red=True, bold=True)
            if group.outcomes.get(report.nodeid) != "fail":
                group.outcomes[report.nodeid] = "error"
        elif report.nodeid not in group.outcomes:
            group.outcomes[report.nodeid] = "pass"
        group.finished.add(report.nodeid)
        group.end_time = now
        self._maybe_emit_group_or_heartbeat(group, now)

    def _record_crash_report(self, group: _GroupStats, report: pytest.TestReport, now: float) -> None:
        # Handle synthetic crash reports from pytest-forked / pytest-xdist (when == "???"),
        # which bypass normal teardown reporting when a child or worker process crashes.
        if report.failed:
            group.outcomes[report.nodeid] = "fail"
            self._emit(f"FAILED [{group.name}] {report.nodeid} ({report.when})", red=True, bold=True)
        elif report.skipped:
            group.outcomes[report.nodeid] = "xfail" if hasattr(report, "wasxfail") else "skip"
        elif report.passed and report.nodeid not in group.outcomes:
            group.outcomes[report.nodeid] = "pass"
        group.finished.add(report.nodeid)
        group.end_time = now
        self._maybe_emit_group_or_heartbeat(group, now)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        now = self._clock()
        group = self._get_group(group_for_nodeid(report.nodeid))
        if group.start_time is None:
            group.start_time = now

        if report.when == "setup":
            self._record_setup_report(group, report)
        elif report.when == "call":
            self._record_call_report(group, report)
        elif report.when == "teardown":
            self._record_teardown_report(group, report, now)
        else:
            self._record_crash_report(group, report, now)

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        self._in_summary = True

    def _write_summary_table(self, terminalreporter: Any) -> None:
        now = self._clock()
        bar_chars = self._bar_chars(terminalreporter)
        ordered = sorted(self._groups.values(), key=lambda g: g.name)
        name_width = max(14, len("TOTAL"), *(len(g.name) for g in ordered))
        total_done = total_items = 0
        total_p = total_f = total_e = total_s = total_xf = total_xp = 0
        for group in ordered:
            done = max(group.done_count(), len(group.outcomes))
            total_done += done
            total_items += max(group.total, done)
            p, f, e, s, xf, xp = group.counts()
            total_p += p
            total_f += f
            total_e += e
            total_s += s
            total_xf += xf
            total_xp += xp
        count_width = max(4, len(str(max(total_items, total_done, 1))))

        terminalreporter.write_sep("=", "grouped test progress summary")
        for group in ordered:
            done = max(group.done_count(), len(group.outcomes))
            counts = format_counts(*group.counts())
            terminalreporter.write_line(
                format_group_line(
                    group.name,
                    done,
                    group.total,
                    counts,
                    group.duration(now),
                    name_width=name_width,
                    count_width=count_width,
                    prefix="  ",
                    bar_chars=bar_chars,
                )
            )
        total_counts = format_counts(total_p, total_f, total_e, total_s, total_xf, total_xp)
        terminalreporter.write_line(
            format_group_line(
                "TOTAL",
                total_done,
                total_items,
                total_counts,
                max(0.0, now - self._session_start),
                name_width=name_width,
                count_width=count_width,
                prefix="  ",
                bar_chars=bar_chars,
            )
        )

    @pytest.hookimpl(tryfirst=True, wrapper=True)
    def pytest_terminal_summary(
        self,
        terminalreporter: Any,
        exitstatus: int,
        config: pytest.Config,
    ) -> Generator[None, Any, Any]:
        self._in_summary = True
        if self._groups:
            self._write_summary_table(terminalreporter)
        return (yield)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register CLI flags for grouped CI progress reporting."""
    group = parser.getgroup("ci-grouped-progress")
    group.addoption(
        "--ci-grouped-progress",
        action="store_true",
        default=False,
        help=(
            "Emit compact group-level ASCII progress bars and real-time failures instead of per-test output."
        ),
    )
    group.addoption(
        "--ci-progress-heartbeat",
        type=float,
        default=_DEFAULT_HEARTBEAT_SECONDS,
        help="Seconds between overall progress heartbeats when no group completes (<= 0 disables).",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Enable the grouped progress reporter on the controller when requested."""
    if not _get_config_option(config, "--ci-grouped-progress", False):
        return
    if _get_config_option(config, "collectonly", False):
        return
    if hasattr(config, "workerinput"):
        # xdist workers send reports to the controller; only the controller renders output.
        return
    plugin = _CIGroupedProgressPlugin(config)
    config.pluginmanager.register(plugin, "_ci_grouped_progress")
    reporter: Any = config.pluginmanager.getplugin("terminalreporter")
    if reporter is not None:
        reporter.showfspath = False
