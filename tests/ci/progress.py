# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared pytest-style progress for ordinary sessions and jobs with several independent reports."""

import json
import os
import platform
import re
import sys
import time
from collections import Counter
from collections.abc import Collection, Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath

_BAR_WIDTH, HEARTBEAT_SEC = 20, 15.0


def group_name(nodeid: str) -> str:
    raw = nodeid.split("::", 1)[0].replace("\\", "/")
    parts = [p for p in PurePosixPath(raw).parts if p not in ("", ".")]
    if len(parts) >= 2 and parts[0] == "tests":
        sec, subs = parts[1], parts[2:-1]
        if sec == "ut":
            return f"ut/{subs[0]}" if subs else "ut"
        return ("/".join(("st", *subs[:2])) if subs else "st") if sec == "st" else sec
    return parts[0] if len(parts) >= 2 else "."


def counts_str(cnt: Counter[str]) -> str:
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


class ProgressLayout:
    """Keep group numbers, bar widths and outcome columns identical across CI runners."""

    def __init__(self, names: Collection[str], total: int) -> None:
        self.total = total
        self.groups = len(names)
        self.name_width = max(14, max(map(len, names), default=0))

    def line(self, index: int | None, done: int, name: str, stats: str, elapsed: float) -> str:
        width = len(str(self.groups))
        label = f"{index:>{width}}" if index is not None else "." * width
        bar, pct = _bar_pct(done, self.total)
        return (
            f"[{label}/{self.groups}] {bar} {pct:3d}%  {name:<{self.name_width}}  {stats}  ({elapsed:.1f}s)"
        )

    def summary(
        self,
        name: str,
        done: int,
        total: int,
        cnt: Counter[str],
        elapsed: float | None,
        *,
        pytest_time: bool = False,
    ) -> str:
        eff = max(total, done)
        bar, pct = _bar_pct(done, eff)
        cw = max(4, len(str(max(self.total, eff))))
        timing = "" if elapsed is None else f"  ({'pytest=' if pytest_time else ''}{elapsed:.1f}s)"
        return (
            f"  {name:<{self.name_width}} {bar} {pct:3d}% ({done:>{cw}}/{eff:>{cw}})  "
            f"{counts_str(cnt)}{timing}"
        )


# A native pytest session already has the desired presentation. Exclude queue messages,
# device assignments, warning bodies and per-case output, retaining them in the transcript.
_PYTEST_LINE = re.compile(
    r"^(?:=+ test session starts =+|platform \S+ -- Python |rootdir: |configfile: |plugins: |"
    r"created: \d+/\d+ workers?|(?:\d+ workers? \[|collected \d+ items?)|"
    r"\[\s*[.\d]+/\d+\] \[[█░#-]{20}\]\s+\d+%|=+ grouped test progress summary =+|"
    r"  \S+\s+\[[█░#-]{20}\]\s+\d+%|^-+ generated xml file: |"
    r"=+ .* in \d+\.\d+s(?: \(\d+:\d+:\d+\))? =+$)"
)


def pytest_line(line: str) -> None:
    text = line.rstrip()
    if _PYTEST_LINE.match(text):
        if "grouped test progress summary" in text:
            print()
        print(text, flush=True)
        if re.match(r"^(?:\d+ workers? \[|collected \d+ items?)", text):
            print()


def _header(workers: str, total: int) -> None:
    """Report the actual suite environment once for all of its child pytest processes."""
    print(" test session starts ".center(80, "="))
    print(
        f"platform {sys.platform} -- Python {platform.python_version()}, "
        f"pytest-{version('pytest')}, pluggy-{version('pluggy')}"
    )
    print(f"rootdir: {Path.cwd()}")
    if Path("pyproject.toml").is_file():
        print("configfile: pyproject.toml")
    plugins = []
    for plugin in ("xdist", "forked"):
        try:
            plugins.append(f"{plugin}-{version(f'pytest-{plugin}')}")
        except PackageNotFoundError:
            continue
    if plugins:
        print(f"plugins: {', '.join(plugins)}")
    print(f"{workers} [{total} items]\n", flush=True)


def read_cases(directory: Path) -> dict[str, str | None]:
    """Keep collection order across disjoint xdist, validation and deferred passes."""
    cases: dict[str, str | None] = {}
    # The collect-only pass seeds every selected ID with None. Each execution
    # controller supplies an outcome only after teardown has been reported.
    for path in sorted(directory.glob("*.cases.json")):
        for nid, status in json.loads(path.read_text(encoding="utf-8")).items():
            if status is not None or nid not in cases:
                cases[nid] = status
    return cases


def show_cases(cases: Mapping[str, str | None]) -> None:
    """Emit one closed Actions group outside the live progress and all child processes."""
    if not cases or os.environ.get("GITHUB_ACTIONS") != "true":
        return
    missing = [nid for nid, status in cases.items() if status is None]
    skipped = [nid for nid, status in cases.items() if status == "skip"]
    reported = [nid for nid, status in cases.items() if status not in (None, "skip")]
    print(f"::group::Test cases ({len(cases)} selected, {len(skipped)} skipped, {len(missing)} missing)")
    try:
        for label, ids in (("Missing results", missing), ("Skipped", skipped), ("Reported", reported)):
            if not ids:
                continue
            print(f"{label} ({len(ids)})")
            for nid in ids:
                # Parameter IDs can include newlines or Actions control sequences.
                safe = nid.replace("\r", r"\r").replace("\n", r"\n").replace("##[", r"##\[")
                print(f"./{safe}" if safe.lstrip().startswith("::") else safe)
    finally:
        print("::endgroup::", flush=True)


class GroupedSession:
    """Report groups from verified results and one overall wall time for concurrent pytest passes."""

    def __init__(self, totals: Counter[str], workers: str, start: float) -> None:
        self.totals = totals
        self.start = self.last_emit = start
        self.layout = ProgressLayout(totals.keys(), totals.total())
        self.results: dict[str, Counter[str]] = {}
        self.elapsed: dict[str, float] = {}
        self.last_done = 0
        _header(workers, self.layout.total)

    def running(self, done: int, stats: str) -> None:
        now = time.monotonic()
        if now - self.last_emit >= HEARTBEAT_SEC and self.last_done <= done < self.layout.total:
            print(self.layout.line(None, done, "running...", stats, now - self.start), flush=True)
            self.last_emit, self.last_done = now, done

    def complete(self, name: str, counts: Counter[str], elapsed: float, *, done: int | None = None) -> None:
        self.results[name] = counts
        self.elapsed[name] = elapsed
        if done is None:
            done = sum(c.total() for c in self.results.values())
        self.last_done = max(self.last_done, done)
        self.last_emit = time.monotonic()
        print(
            self.layout.line(
                len(self.results), self.last_done, name, counts_str(counts), self.last_emit - self.start
            ),
            flush=True,
        )

    def summary(self, report: Path, elapsed: float, *, streaming: bool = False) -> None:
        total = sum(self.results.values(), Counter[str]())
        print()
        print(" grouped test progress summary ".center(80, "="))
        for name, counts in sorted(self.results.items()):
            print(
                self.layout.summary(
                    name,
                    counts.total(),
                    self.totals[name],
                    counts,
                    self.elapsed.get(name),
                    pytest_time=streaming,
                )
            )
        print(self.layout.summary("TOTAL", total.total(), self.layout.total, total, elapsed))
        label = "generated xml file" if report.is_file() else "generated xml files"
        print(f"- {label}: {report} -")
        labels = {
            "fail": "failed",
            "pass": "passed",
            "skip": "skipped",
            "xfail": "xfailed",
            "xpass": "xpassed",
            "err": "error" if total["err"] == 1 else "errors",
        }
        outcomes = ", ".join(f"{total[k]} {v}" for k, v in labels.items() if total[k])
        minutes, seconds = divmod(int(elapsed), 60)
        hours, minutes = divmod(minutes, 60)
        duration = f" ({hours}:{minutes:02d}:{seconds:02d})" if elapsed >= 60 else ""
        print(f" {outcomes} in {elapsed:.2f}s{duration} ".center(80, "="), flush=True)
