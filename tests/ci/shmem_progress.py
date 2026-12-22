# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Display a single grouped session for the two SHMEM runtimes and preserve both ranks' output."""

import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from .bundle import run_streaming_command
from .progress import GroupedSession, counts_str, show_cases

# run_gloo_shmem_st.sh runs eager once and capture in both queue modes on two ranks.
_RANKS = range(2)
_MODES = ("eager-q1", "capture-q0", "capture-q1")
_TOTALS = Counter(
    {name: len(_MODES) * len(_RANKS) for name in ("tensormap_and_ringbuffer", "host_build_graph")}
)


def _reports(directory: Path) -> dict[str, dict[str, str]]:
    """Keep each mode and rank distinct even when they run the same pytest node."""
    reports: dict[str, dict[str, str]] = {name: {} for name in _TOTALS}
    for name, cases in reports.items():
        for path in sorted(directory.glob(f"{name}-*-rank-*.xml")):
            try:
                root = ET.parse(path)
            except (OSError, ET.ParseError):
                continue  # One rank can still be writing when another starts logging.
            for case in root.iter("testcase"):
                module = case.get("classname", "").replace(".", "/")
                nodeid = f"{module}.py::{case.get('name')} ({path.stem})"
                if case.find("skipped") is not None:
                    cases[nodeid] = "skip"
                elif case.find("failure") is not None or case.find("error") is not None:
                    cases[nodeid] = "fail"
                else:
                    cases[nodeid] = "pass"
    return reports


def run(log: Path, command: list[str]) -> int:
    start = time.monotonic()
    progress = GroupedSession(_TOTALS, "2 ranks", start)
    started = start

    def update(final: bool) -> dict[str, str]:
        nonlocal started
        reports = _reports(log.parent)
        cases = {key: value for group in reports.values() for key, value in group.items()}
        for name, group in reports.items():
            # The next launch follows the previous mode's rank checks. Wait for the
            # queue process to exit before claiming completion of the final group.
            if name in progress.results or len(group) != _TOTALS[name]:
                continue
            if not final and len(progress.results) + 1 == len(_TOTALS):
                continue
            progress.complete(name, Counter(group.values()), time.monotonic() - started)
            started = time.monotonic()
        if cases and not final:
            progress.running(len(cases), counts_str(Counter(cases.values())))
        return cases

    def on_line(line: str) -> None:
        if line.startswith("Running two-rank SHMEM ST ("):
            update(final=False)

    code, _, _ = run_streaming_command(
        command, env=dict(os.environ), transcript_path=log, echo=False, on_line=on_line
    )
    if code == 0:
        cases = update(final=True)
        progress.summary(log.parent, time.monotonic() - start)
    else:
        cases = {k: v for group in _reports(log.parent).values() for k, v in group.items()}
    # In an interrupted run, account for the modes that have no rank report yet.
    listing: dict[str, str | None] = dict(cases)
    for name in _TOTALS:
        for mode in _MODES:
            for rank in _RANKS:
                tag = f"{name}-{mode}-rank-{rank}"
                if not any(nid.endswith(f"({tag})") for nid in cases):
                    listing[tag] = None
    show_cases(listing)
    return code


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), sys.argv[2:]))
