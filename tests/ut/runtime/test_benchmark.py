# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for the register-once benchmark helper (issue #1858).

After simpler PR #1177, ``benchmark`` reads per-launch timing from the
runtime's ``[STRACE]`` stderr markers rather than a ``run_timed`` return value.
The parse + aggregate path (:func:`_parse_stats_from_strace`) delegates the
marker grammar to simpler's ``strace_timing``, so those tests feed synthetic
marker lines through it and **skip when the optional ``simpler`` runtime is not
installed** (e.g. the unit-test CI host) via the ``span_root`` fixture.
The ``benchmark`` driver (register-once, warmup, log-level + stderr capture) and
the pure-``BenchmarkStats`` aggregate helpers patch the parse seam out, so they
run everywhere without ``simpler``.
"""

import os
import struct
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pypto.ir import distributed_compiled_program as dcp_mod
from pypto.runtime import RunConfig
from pypto.runtime.bench import (
    _L3_SWIMLANE_GRAPH_BEGIN,
    _L3_SWIMLANE_GRAPH_END,
    _L3_SWIMLANE_TIMING_BEGIN,
    _L3_SWIMLANE_TIMING_END,
    _LEGACY_SPAN_NAMES,
    BenchmarkStats,
    TraceInvocation,
    TraceSpan,
    _parse_stats_from_strace,
    _span_names,
    benchmark,
)
from pypto.runtime.elf_parser import elf_build_id_64, fnv1a_64


@pytest.fixture
def span_root() -> str:
    """Skip unless the optional ``simpler`` runtime is importable; return the
    ``[STRACE]`` span root :func:`_parse_stats_from_strace` will look for.

    That function lazily imports ``simpler_setup.tools.strace_timing`` (the
    single source of truth for the ``[STRACE]`` grammar *and* span names), so
    the synthetic markers below build their names off the same
    :func:`_span_names` resolution the parser uses rather than hardcoding a
    root. The root has been renamed twice (``run_prepared`` -> ``simpler_run``
    in simpler #1210, then ``simpler_run`` -> ``chip.run`` in #1877/#1893), and
    these tests exercise the parse *logic*, not the spelling — the spelling is
    what :func:`test_span_names_resolve_from_installed_runtime` guards.

    ``strace_timing`` is absent on the unit-test CI host, where these parse
    tests skip.
    """
    pytest.importorskip("simpler_setup.tools.strace_timing")
    return _span_names()["host"]


def test_span_names_resolve_from_installed_runtime():
    """A silent legacy fallback would make the synthetic fixtures pass with the wrong root."""
    strace_timing = pytest.importorskip("simpler_setup.tools.strace_timing")
    if not hasattr(strace_timing, "_ROUNDS_TABLE_NAMES") and not hasattr(strace_timing, "device_phases"):
        pytest.skip("pre-#1210 simpler uses legacy names")
    names = _span_names()
    assert names != _LEGACY_SPAN_NAMES
    # The three subdivisions all nest under the run root, so the resolved set
    # must describe one tree — a half-migrated table would not.
    root = names["host"]
    for key in ("device", "orch", "sched"):
        assert names[key].startswith(f"{root}."), f"{key}={names[key]!r} is not nested under {root!r}"


def _strace_line(
    inv: int,
    name: str,
    dur_ns: int,
    *,
    hid: str = "abc",
    depth: int = 0,
    dev: bool = False,
    pid: int = 100,
    ts: int | None = None,
) -> str:
    """One synthetic ``[STRACE]`` marker line (matches strace_timing's grammar).

    Only the ``name=`` field is parsed for the span tree; the leading log tag is
    ignored by ``strace_timing``'s regex.
    """
    attrs = " clk=dev" if dev else ""
    ts_ns = ts if ts is not None else inv * 1000
    return (
        f"[2026-01-01][T0x1][TIMING] {name}: [STRACE] v=1 pid={pid} tid=1 "
        f"inv={inv} hid={hid} depth={depth} name={name} ts={ts_ns} dur={dur_ns}{attrs}"
    )


def _launch_lines(
    inv: int, root: str, *, host_us: float, device_us: float, pid: int = 100, hid: str = "abc"
) -> list[str]:
    """The two markers one launch emits: the host span (*root*) + device wall."""
    return [
        _strace_line(inv, root, int(host_us * 1000), depth=0, pid=pid, hid=hid),
        _strace_line(
            inv,
            f"{root}.runner_run.device_wall",
            int(device_us * 1000),
            depth=2,
            dev=True,
            pid=pid,
            hid=hid,
        ),
    ]


def _row_present(tree: str, expected: str) -> bool:
    """True if some tree line contains *expected* ignoring column-alignment
    whitespace runs (tree output right-aligns value columns with padding)."""
    want = " ".join(expected.split())
    return any(want in " ".join(line.split()) for line in tree.splitlines())


# ---------------------------------------------------------------------------
# _parse_stats_from_strace — span extraction, warmup discard, aggregation
# ---------------------------------------------------------------------------


def test_parse_discards_warmup_and_collects_rounds(span_root):
    """Warmup invocations are dropped; only the trailing ``rounds`` are measured."""
    lines: list[str] = []
    # 2 warmup launches (inv 0,1) then 3 measured (inv 2,3,4).
    lines += _launch_lines(0, span_root, host_us=99, device_us=99)
    lines += _launch_lines(1, span_root, host_us=99, device_us=99)
    lines += _launch_lines(2, span_root, host_us=100, device_us=10)
    lines += _launch_lines(3, span_root, host_us=200, device_us=20)
    lines += _launch_lines(4, span_root, host_us=300, device_us=30)

    stats = _parse_stats_from_strace("\n".join(lines), rounds=3, warmup=2)

    assert stats.device_wall_us == [10.0, 20.0, 30.0]
    assert stats.host_wall_us == [100.0, 200.0, 300.0]
    assert stats.rounds == 3
    assert stats.warmup == 2


def test_parse_no_warmup_keeps_all(span_root):
    lines = _launch_lines(0, span_root, host_us=50, device_us=5) + _launch_lines(
        1, span_root, host_us=60, device_us=15
    )
    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0)
    assert stats.device_wall_us == [5.0, 15.0]
    assert stats.host_wall_us == [50.0, 60.0]


def test_parse_no_device_span_reads_zero(span_root):
    """On sim / non-profiling builds only the host span is emitted -> device 0."""
    lines = [_strace_line(0, span_root, 50_000, depth=0)]
    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0)
    assert stats.host_wall_us == [50.0]
    assert stats.device_wall_us == [0.0]
    assert stats.all_zero_device is True


def test_parse_no_markers_returns_empty(span_root):
    stats = _parse_stats_from_strace("no strace markers here\n", rounds=5, warmup=1)
    assert stats.device_wall_us == []
    assert stats.host_wall_us == []
    assert stats.invocations == []


@pytest.mark.parametrize(
    "scheduler_span", ["l3.dispatch", "node.dispatch", "network1.dispatch", "worker.dispatch"]
)
def test_parse_ignores_host_scheduling_spans(span_root, monkeypatch, scheduler_span):
    """Per-task host-scheduler markers must not form a bogus benchmark lane.

    These carry no invocation id, so admitting one groups every such span into a
    single forged invocation. simpler #1893 re-spelled the family after the
    emitting level's topology position (``l3.`` -> ``node.``, plus ``network1..3``
    for the hops above it), and newer workers can share the dispatch invocation id.
    """
    lines = [_strace_line(0, scheduler_span, 900_000, pid=99, hid="0")]
    lines += _launch_lines(0, span_root, host_us=50, device_us=5, pid=100)

    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0)

    assert stats.host_wall_us == [50.0]
    assert stats.device_wall_us == [5.0]
    assert len(stats.invocations) == 1

    # Older compatible runtimes predate simpler's own filter, and #1877 renamed
    # it ``legacy_spans`` -> ``invocation_spans``. With neither present PyPTO
    # still filters the namespaces locally instead of failing import or
    # selecting the bogus lane.
    strace_timing = sys.modules["simpler_setup.tools.strace_timing"]
    monkeypatch.delattr(strace_timing, "invocation_spans", raising=False)
    monkeypatch.delattr(strace_timing, "legacy_spans", raising=False)
    fallback_stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0)
    assert fallback_stats.host_wall_us == [50.0]
    assert fallback_stats.device_wall_us == [5.0]


@pytest.mark.parametrize("sched_parent,expected_us", [("exec", 5.0), (None, 0.0), ("missing", 0.0)])
def test_declared_device_phases_under_nested_dispatch(span_root, sched_parent, expected_us):
    """TMR needs both phases. A missing phase or broken parent chain yields no Effective sample."""
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "device_phases"):
        pytest.skip("runtime predates declared device phases")
    assert span_root == "chip.run"
    wall = f"{span_root}.runner_run.device_wall"
    lines = [
        _strace_line(1, "worker.dispatch", 30_000),
        _strace_line(1, span_root, 20_000, depth=1),
        _strace_line(1, wall, 10_000, depth=3, dev=True, ts=0) + " di=wall dt=Stream dl=RunWall",
        _strace_line(1, wall + ".execute", 10_000, depth=4, dev=True, ts=0)
        + " di=exec dp=wall dt=Stream dl=Execute",
        _strace_line(1, wall + ".orch", 3_000, depth=4, dev=True, ts=1_000) + " di=o dp=exec dt=Orch dl=Orch",
    ]
    if sched_parent:
        lines.append(
            _strace_line(1, wall + ".sched", 4_000, depth=4, dev=True, ts=2_000)
            + f" di=s dp={sched_parent} dt=Sched dl=Sched"
        )
    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0)
    assert stats.host_wall_us == [20.0]
    assert stats.device_wall_us == [10.0]
    (inv,) = stats.invocations
    assert inv.root() is inv.by_name()[span_root]
    assert "worker.dispatch" not in inv.by_name()
    assert inv.effective_us == expected_us
    if sched_parent == "missing":
        assert f"{wall}.sched" in inv.by_name()
    for tree in (inv.format_tree(), stats.format_mean_tree()):
        assert "`- runner_run.device_wall [dev]" in tree
        assert "   `- execute [dev]" in tree
        if expected_us:
            assert "      |- orch [dev]" in tree
            assert "      `- sched [dev]" in tree
        else:
            assert "      `- orch [dev]" in tree
            assert "sched [dev]" not in tree


@pytest.mark.parametrize("valid_run", [0, 1])
def test_mean_tree_excludes_orphaned_device_samples(span_root, valid_run):
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "device_phases"):
        pytest.skip("runtime predates declared device phases")
    wall = f"{span_root}.runner_run.device_wall"
    lines = []
    for i in range(2):
        lines.append(_strace_line(i, span_root, 20_000))
        # The shorter launch makes the mean RunWall end before the only valid Execute ends.
        wall_ns = 10_000 if i == valid_run else 6_000
        lines.append(_strace_line(i, wall, wall_ns, dev=True, ts=0) + " di=wall dt=Stream dl=RunWall")
        if i == valid_run:
            lines.append(
                _strace_line(i, wall + ".execute", 8_000, dev=True, ts=1_000)
                + " di=exec dp=wall dt=Stream dl=Execute"
            )
        lines.append(
            _strace_line(i, wall + ".sched", 4_000 if i == valid_run else 3_000, dev=True, ts=2_000)
            + " di=s dp=exec dt=Sched dl=Sched"
        )
    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0)
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.by_name()[f"{wall}.sched"].dur == 4_000
    assert mean.device_wall_us == 8.0
    assert "      `- sched [dev]" in mean.format_tree()
    row = next(line for line in stats.format_mean_tree(spread="both").splitlines() if "sched [dev]" in line)
    assert row.split()[-3:] == ["4.0us", "±0.0", "[4.0..4.0]"]


@pytest.mark.parametrize(
    "windows,per_launch,expected_mean",
    [
        pytest.param([(1, None), (None, 2)], [0.0, 0.0], 0.0, id="no-complete-pair"),
        pytest.param([(1, 2), (5, None)], [5.0, 0.0], 5.0, id="ignore-incomplete-launch"),
        pytest.param([(1, 2), (5, 1)], [5.0, 7.0], 6.0, id="different-phase-order"),
    ],
)
def test_mean_effective_pairs_phases_within_each_launch(span_root, windows, per_launch, expected_mean):
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "device_phases"):
        pytest.skip("runtime predates declared device phases")
    wall = f"{span_root}.runner_run.device_wall"
    lines = []
    for i, (orch_us, sched_us) in enumerate(windows):
        lines.append(_strace_line(i, span_root, 20_000))
        lines.append(_strace_line(i, wall, 10_000, dev=True, ts=0) + " di=wall dt=Stream dl=RunWall")
        for name, start_us, dur_ns in (("orch", orch_us, 3_000), ("sched", sched_us, 4_000)):
            if start_us is not None:
                lines.append(
                    _strace_line(i, f"{wall}.{name}", dur_ns, dev=True, ts=start_us * 1_000)
                    + f" di={name} dp=wall dt={name} dl={name}"
                )
    stats = _parse_stats_from_strace("\n".join(lines), rounds=len(windows), warmup=0)
    assert stats.per_round("effective") == per_launch
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.effective_us == expected_mean
    # Individual phase samples still contribute to the tree without a matching partner.
    assert mean.by_name()[f"{wall}.orch"].dur_us == 3.0
    assert mean.by_name()[f"{wall}.sched"].dur_us == 4.0


@pytest.mark.parametrize(
    "declarations, per_launch, expected_mean",
    [([True], [0.0], 0.0), ([False], [4.0], 4.0), ([True, False], [0.0, 4.0], 4.0)],
)
def test_mean_effective_distinguishes_rejected_phases_from_legacy(
    span_root, declarations, per_launch, expected_mean
):
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "device_phases"):
        pytest.skip("runtime predates declared device phases")
    wall = f"{span_root}.runner_run.device_wall"
    lines = []
    for i, declared in enumerate(declarations):
        lines.extend(
            [
                _strace_line(i, span_root, 20_000),
                _strace_line(i, wall, 10_000, dev=True, ts=0) + (" di=wall" if declared else ""),
                _strace_line(i, wall + ".sched", 4_000, dev=True, ts=1_000),
            ]
        )
    stats = _parse_stats_from_strace("\n".join(lines), rounds=len(declarations), warmup=0)
    assert stats.per_round("effective") == per_launch
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.effective_us == expected_mean


def test_mean_effective_averages_legacy_windows_before_phases(span_root):
    wall = f"{span_root}.runner_run.device_wall"
    lines = []
    for i, (orch, sched) in enumerate(((0, 9_000), (9_000, 0))):
        lines.extend(
            [
                _strace_line(i, span_root, 20_000),
                _strace_line(i, wall, 10_000, dev=True, ts=0),
                _strace_line(i, wall + ".orch", 1_000, dev=True, ts=orch),
                _strace_line(i, wall + ".sched", 1_000, dev=True, ts=sched),
            ]
        )
    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0)
    assert stats.per_round("effective") == [10.0, 10.0]
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.effective_us == 10.0


def test_mean_device_duration_is_independent_of_timestamp_rounding(span_root):
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "device_phases"):
        pytest.skip("runtime predates declared device phases")
    wall = f"{span_root}.runner_run.device_wall"
    lines = []
    for i in range(2):
        lines.extend(
            [
                _strace_line(i, span_root, 20_000),
                _strace_line(i, wall, 10_000, dev=True, ts=0) + " di=wall dt=Stream dl=RunWall",
                _strace_line(i, wall + ".sched", 1_001, dev=True, ts=1_000 + i)
                + " di=s dp=wall dt=Sched dl=Sched",
            ]
        )
    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0)
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.by_name()[wall + ".sched"].dur == 1_001
    assert _row_present(stats.format_mean_tree(us=False, spread="minmax"), "1001.0ns [1001.0..1001.0]")


def test_mean_invocation_preserves_touching_device_phases(span_root):
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "device_phases"):
        pytest.skip("runtime predates declared device phases")
    wall = f"{span_root}.runner_run.device_wall"
    lines = []
    for i, (start, dur) in enumerate(((1000, 10000), (2000, 11000), (2000, 11000))):
        lines.extend(
            [
                _strace_line(i, span_root, 20_000),
                _strace_line(i, wall, 15_000, dev=True, ts=0) + " di=wall dt=Stream dl=RunWall",
                _strace_line(i, wall + ".execute", dur, dev=True, ts=start)
                + " di=exec dp=wall dt=Stream dl=Execute",
                _strace_line(i, wall + ".exit", 15_000 - start - dur, dev=True, ts=start + dur)
                + " di=exit dp=wall dt=Stream dl=Exit",
                _strace_line(i, wall + ".orch", 3000, dev=True, ts=start) + " di=o dp=exec dt=Orch dl=Orch",
                _strace_line(i, wall + ".sched", 4000, dev=True, ts=start + 1000)
                + " di=s dp=exec dt=Sched dl=Sched",
            ]
        )
    stats = _parse_stats_from_strace("\n".join(lines), rounds=3, warmup=0)
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.effective_us == 5.0
    assert "|  |- orch [dev]" in stats.format_mean_tree()


@pytest.mark.parametrize("distributed", [False, True])
def test_retried_host_orchestration_is_one_launch(span_root, distributed):
    """A retry contributes prepare work only to the matching final dispatch."""
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "_run_invocations"):
        pytest.skip("runtime predates retryable prepares")
    lease = " run_id=9 dispatch_id=3 slot_id=0 generation=2 ctx=0x42"
    orch = f"{span_root}.bind.orch"
    wall = f"{span_root}.runner_run.device_wall"
    lines = [
        *_launch_lines(0, span_root, host_us=20, device_us=10),
        _strace_line(1, span_root, 200_000) + lease + " retry=1",
        _strace_line(1, orch, 100_000) + " part=graph",
        _strace_line(2, span_root, 30_000) + lease + " retry=1",
        _strace_line(2, orch, 10_000) + " part=image",
        _strace_line(1, span_root, 80_000, pid=101) + lease + " retry=1",
        _strace_line(1, orch, 60_000, pid=101) + " part=graph",
        _strace_line(3, span_root, 400_000) + lease,
        _strace_line(3, orch, 25_000) + " part=image",
        _strace_line(3, wall, 10_000, dev=True, ts=0) + " di=wall dt=Stream dl=RunWall",
        _strace_line(3, wall + ".sched", 5_000, dev=True, ts=1_000) + " di=s dp=wall dt=Sched dl=Sched",
    ]
    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=1, distributed=distributed)
    assert stats.host_wall_us == [400.0]
    assert stats.device_wall_us == [10.0]
    (dispatch,) = stats.invocations
    assert [s.dur_us for s in dispatch.spans if s.name == orch] == [100.0, 10.0, 25.0]
    assert dispatch.effective_us == 0.0
    assert _row_present(dispatch.format_tree(), "bind.orch 135.0us")
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.by_name()[orch].dur_us == 135.0


@pytest.mark.parametrize("missing", ["graph", "image"])
def test_host_orchestration_mean_omits_incomplete_work(span_root, missing):
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "_run_invocations"):
        pytest.skip("runtime predates split Host Orch")
    orch = f"{span_root}.bind.orch"
    lines = []
    for inv in range(2):
        lines += _launch_lines(inv, span_root, host_us=400, device_us=30)
        for part, dur in [("graph", 100_000), ("image", 25_000)]:
            if inv or part != missing:
                lines.append(_strace_line(inv, orch, dur) + f" part={part}")
    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0)
    assert orch in stats.invocations[0].by_name()
    assert "bind.orch" not in stats.invocations[0].format_tree()
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.by_name()[orch].dur_us == 125.0


def test_overlapping_logs_without_bind_count_each_launch_once(span_root):
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "_run_invocations"):
        pytest.skip("runtime predates retryable prepares")
    first = _launch_lines(1, span_root, host_us=100, device_us=10)
    lines = [*first, *first, *_launch_lines(2, span_root, host_us=200, device_us=20)]
    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0)
    assert len(stats.invocations[0].spans) == 4
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.host_wall_us == 150.0
    assert mean.device_wall_us == 15.0


def test_host_tree_sums_repeated_graph_seeds_once_per_launch(span_root):
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "_run_invocations"):
        pytest.skip("runtime predates split Host Orch")
    seed = f"{span_root}.bind.calendar.graph_seed"
    first = _strace_line(1, seed, 10_000, ts=1_000)
    lines = [
        *_launch_lines(1, span_root, host_us=100, device_us=40),
        first,
        first,  # An overlapping log repeats the exact same record.
        _strace_line(1, seed, 20_000, ts=15_000),
        *_launch_lines(2, span_root, host_us=90, device_us=40),
        _strace_line(2, seed, 40_000, ts=2_000),
    ]
    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0)
    assert _row_present(stats.invocations[0].format_tree(), "graph_seed 30.0us")
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.by_name()[seed].dur_us == 35.0


@pytest.mark.parametrize("complete", [False, True])
def test_retry_bind_needs_a_final_interval(span_root, complete):
    if not hasattr(sys.modules["simpler_setup.tools.strace_timing"], "_run_invocations"):
        pytest.skip("runtime predates retryable prepares")
    bind = f"{span_root}.bind"
    lease = " run_id=2 dispatch_id=4 slot_id=0 generation=1 ctx=0x31"
    lines = [
        _strace_line(1, span_root, 20_000) + lease + " retry=1",
        _strace_line(1, bind, 10_000),
        _strace_line(2, span_root, 100_000) + lease,
        _strace_line(3, span_root, 100_000),
        _strace_line(3, bind, 50_000),
    ]
    if complete:
        lines.append(_strace_line(2, bind, 20_000, ts=40_000))
    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0)
    first = stats.invocations[0]
    assert bind in first.by_name()
    assert ("bind" in first.format_tree()) is complete
    mean = stats.mean_invocation()
    assert mean is not None
    assert mean.by_name()[bind].dur_us == (40.0 if complete else 50.0)


def test_run_keyed_chip_work_does_not_mix_with_native_invocations(span_root):
    lines = [
        _strace_line(1, name, 55_000, hid="0") + " run_id=1 dispatch_id=42"
        for name in ("chip.read_request", "chip.prepare_arguments", "chip.deliver_result")
    ]
    lines += _launch_lines(1, span_root, host_us=12, device_us=7)
    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0, distributed=True)
    (dispatch,) = stats.invocations
    assert dispatch.task == "abc"
    assert set(dispatch.by_name()) == {span_root, f"{span_root}.runner_run.device_wall"}
    assert stats.device_wall_us == [7.0]


def test_parse_populates_full_span_tree_and_format(span_root):
    """Each measured launch keeps its full span tree; format_tree draws the
    hierarchy with ``|-`` / `` `- `` connectors and tags device spans."""
    # A branching tree (siblings tie on ts -> kept in line order):
    #   <root>
    #   |- bind
    #   |  |- args
    #   |  `- prebuilt
    #   `- runner_run
    #      `- device_wall [dev]
    lines = [
        _strace_line(0, span_root, 10_000, depth=0),
        _strace_line(0, f"{span_root}.bind", 6_000, depth=1),
        _strace_line(0, f"{span_root}.bind.args", 4_000, depth=2),
        _strace_line(0, f"{span_root}.bind.prebuilt", 2_000, depth=2),
        _strace_line(0, f"{span_root}.runner_run", 3_000, depth=1),
        _strace_line(0, f"{span_root}.runner_run.device_wall", 2_000, depth=2, dev=True),
    ]
    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0)

    assert stats.device_wall_us == [2.0]
    assert stats.host_wall_us == [10.0]
    assert len(stats.invocations) == 1
    inv = stats.invocations[0]
    root = inv.root()
    assert root is not None
    assert root.name == span_root
    assert inv.by_name()[f"{span_root}.runner_run.device_wall"].is_device

    tree = stats.format_tree(launch=0)
    # Branch connectors mark hierarchy (not indentation alone).
    assert "|- bind" in tree
    assert "|  |- args" in tree
    assert "|  `- prebuilt" in tree
    assert "`- runner_run" in tree
    assert "   `- device_wall [dev]" in tree


@pytest.mark.parametrize(
    "name,attrs,is_device",
    [
        ("chip.run.runner_run.device_wall", "clk=dev", True),
        ("chip.run.runner_run.device_wall", "clk=device", False),
        ("chip.run.runner_run.device_boundaries", "clk=dev", False),
        ("chip.run.runner_run.device_boundaries", "", False),
        ("chip.run", "", False),
    ],
)
@pytest.mark.parametrize("root", ["run_prepared", "simpler_run", "chip.run"])
def test_trace_span_clock_domain(name, attrs, is_device, root):
    # Boundary records describe device clocks but are positioned on the host
    # timeline. They must not acquire the device tag in benchmark trees.
    name = name.replace("chip.run", root, 1)
    span = TraceSpan(pid=1, tid=1, inv=1, hid="abc", depth=0, name=name, ts=1000, dur=0, attrs=attrs)
    assert span.is_device is is_device


@pytest.mark.parametrize("root", ["run_prepared", "simpler_run", "chip.run"])
def test_invocation_recognizes_captured_root_without_matching_sdk(root):
    outer = TraceSpan(
        pid=1, tid=1, inv=1, hid="abc", depth=0, name="worker.dispatch", ts=0, dur=20_000, attrs=""
    )
    run = TraceSpan(pid=1, tid=1, inv=1, hid="abc", depth=1, name=root, ts=1000, dur=12_000, attrs="")
    invocation = TraceInvocation(pid=1, inv=1, hid="abc", spans=[outer, run])
    assert invocation.root() is run
    assert invocation.host_wall_us == 12.0


@pytest.mark.parametrize("root", ["run_prepared", "simpler_run", "chip.run"])
def test_parse_preserves_boundary_clock_domain(span_root, monkeypatch, root):
    # Exercise the historical roots even when the installed SDK is current.
    # Only naming is substituted; parsing and tree mirroring use the real SDK.
    names = {key: value.replace(span_root, root, 1) for key, value in _span_names().items()}
    monkeypatch.setattr("pypto.runtime.bench._span_names", lambda: names)
    lines = [
        *_launch_lines(0, root, host_us=10, device_us=2),
        _strace_line(0, f"{root}.runner_run.device_boundaries", 0, depth=2, dev=True),
    ]
    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0)
    boundary = stats.invocations[0].by_name()[f"{root}.runner_run.device_boundaries"]
    assert not boundary.is_device
    assert "device_boundaries [dev]" not in stats.format_tree(launch=0)
    assert "device_boundaries [dev]" not in stats.format_mean_tree()
    assert stats.host_wall_us == [10.0]
    assert stats.device_wall_us == [2.0]


def test_format_tree_no_capture_message():
    stats = BenchmarkStats(rounds=2, warmup=0)
    assert "no span tree captured" in stats.format_tree()
    assert "no span tree captured" in stats.format_mean_tree()


def test_mean_tree_averages_durations_across_launches(span_root):
    """The mean tree averages each span's duration across measured launches."""
    # Two launches; <root> -> runner_run.device_wall. Device wall is 10
    # then 20 us -> mean 15; host <root> 100 then 300 -> mean 200.
    lines = []
    for inv, host_us, dev_us in [(0, 100.0, 10.0), (1, 300.0, 20.0)]:
        lines.append(_strace_line(inv, span_root, int(host_us * 1000), depth=0))
        lines.append(
            _strace_line(inv, f"{span_root}.runner_run.device_wall", int(dev_us * 1000), depth=2, dev=True)
        )
    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0)

    mean = stats.mean_invocation()
    assert mean is not None
    by = mean.by_name()
    assert by[span_root].dur == 200_000  # mean of 100k, 300k ns
    assert by[f"{span_root}.runner_run.device_wall"].dur == 15_000  # mean of 10k, 20k
    assert by[f"{span_root}.runner_run.device_wall"].is_device

    tree = stats.format_mean_tree()
    assert "mean of 2 launches" in tree
    assert _row_present(tree, f"{span_root} 200.0us")
    assert _row_present(tree, "device_wall [dev] 15.0us")


def test_mean_tree_spread_annotations(span_root):
    """Mean-tree nodes carry ±stdev and [min..max] across launches."""
    lines = []
    for inv, host_us, dev_us in [(0, 100.0, 10.0), (1, 300.0, 20.0)]:
        lines.append(_strace_line(inv, span_root, int(host_us * 1000), depth=0))
        lines.append(
            _strace_line(inv, f"{span_root}.runner_run.device_wall", int(dev_us * 1000), depth=2, dev=True)
        )
    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0)

    # stdev([10,20]) = 7.07; min/max = 10/20.
    stdev_tree = stats.format_mean_tree(spread="stdev")
    assert _row_present(stdev_tree, "device_wall [dev] 15.0us ±7.1")
    assert "[10.0..20.0]" not in stdev_tree

    minmax_tree = stats.format_mean_tree(spread="minmax")
    assert _row_present(minmax_tree, "device_wall [dev] 15.0us [10.0..20.0]")
    assert "±" not in minmax_tree

    both_tree = stats.format_mean_tree(spread="both")
    assert _row_present(both_tree, "device_wall [dev] 15.0us ±7.1 [10.0..20.0]")

    none_tree = stats.format_mean_tree(spread="none")
    assert _row_present(none_tree, "device_wall [dev] 15.0us")
    # No spread markers (the "[" in "[dev]" is the device tag, not a range).
    assert "±" not in none_tree and ".." not in none_tree


# ---------------------------------------------------------------------------
# _parse_stats_from_strace — L3 (distributed=True) per-rank aggregation
# ---------------------------------------------------------------------------


def test_parse_l3_two_ranks_per_round_max(span_root):
    """Two ranks (pids), one dispatch/round each: headline = per-round max across ranks."""
    lines: list[str] = []
    # rank0 (pid 100): warmup inv0, measured inv1=10us, inv2=30us device.
    lines += _launch_lines(0, span_root, host_us=99, device_us=99, pid=100)
    lines += _launch_lines(1, span_root, host_us=100, device_us=10, pid=100)
    lines += _launch_lines(2, span_root, host_us=300, device_us=30, pid=100)
    # rank1 (pid 101): warmup inv0, measured inv1=20us, inv2=5us device.
    lines += _launch_lines(0, span_root, host_us=99, device_us=99, pid=101)
    lines += _launch_lines(1, span_root, host_us=200, device_us=20, pid=101)
    lines += _launch_lines(2, span_root, host_us=50, device_us=5, pid=101)

    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=1, distributed=True)

    assert stats.fallback_flattened is False
    assert stats.per_rank("device") == {100: [10.0, 30.0], 101: [20.0, 5.0]}
    assert stats.per_rank("host") == {100: [100.0, 300.0], 101: [200.0, 50.0]}
    # Per-round max across ranks: round0 = max(10,20)=20; round1 = max(30,5)=30.
    assert stats.device_wall_us == [20.0, 30.0]
    assert stats.host_wall_us == [200.0, 300.0]


def test_parse_l3_two_pass_swimlane_keeps_clean_timing_half(span_root):
    """Prepared swimlane benchmark excludes every dep-gen graph pass."""
    lines: list[str] = []
    timings = {100: [99.0, 10.0, 30.0], 101: [99.0, 20.0, 5.0]}
    invs = {100: 0, 101: 0}
    for launch in range(3):  # one warmup + two measured launches
        lines.append(_L3_SWIMLANE_GRAPH_BEGIN)
        for pid in timings:
            # Deliberately give the graph pass two dispatches and timing one.
            # Boundary sentinels, rather than an unsafe "keep the latter half"
            # count heuristic, must decide what survives.
            lines += _launch_lines(invs[pid], span_root, host_us=900, device_us=900, pid=pid)
            invs[pid] += 1
            lines += _launch_lines(invs[pid], span_root, host_us=901, device_us=901, pid=pid)
            invs[pid] += 1
        lines.append(_L3_SWIMLANE_GRAPH_END)
        timing_lines: list[str] = []
        for pid, timing_us in timings.items():
            clean_us = timing_us[launch]
            timing_lines += _launch_lines(
                invs[pid],
                span_root,
                host_us=clean_us * 10,
                device_us=clean_us,
                pid=pid,
            )
            invs[pid] += 1
        # Model shared-fd writes that concatenate a pass sentinel and STRACE
        # record onto one physical line; substring boundary extraction must
        # still retain every clean record.
        lines.append(_L3_SWIMLANE_TIMING_BEGIN + timing_lines[0])
        lines.extend(timing_lines[1:-1])
        lines.append(timing_lines[-1] + _L3_SWIMLANE_TIMING_END)

    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=1, distributed=True)

    assert stats.fallback_flattened is False
    assert stats.per_rank("device") == {100: [10.0, 30.0], 101: [20.0, 5.0]}
    assert stats.device_wall_us == [20.0, 30.0]
    assert all(inv.device_wall_us < 900 for inv in stats.invocations)


def test_parse_l3_incomplete_timing_region_returns_no_contaminated_samples(span_root):
    """An incomplete capture must not silently mix graph and timing passes."""
    lines = [_L3_SWIMLANE_TIMING_BEGIN]
    lines += _launch_lines(0, span_root, host_us=900, device_us=900, pid=100)

    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0, distributed=True)

    assert stats.fallback_flattened is True
    assert stats.device_wall_us == []
    assert stats.host_wall_us == []


@pytest.mark.parametrize("warmup", [0, 1, 2])
def test_parse_l2_ignores_setup_groups_sharing_dispatch_hash(span_root, warmup):
    # The resident logger emits prewarm and chip.run records with hid=0.
    # Setup must not consume a warmup slot or enter the measured span trees.
    lines = [_strace_line(0, "chip.prewarm.build", 800_000, hid="0")]
    for inv in range(1, warmup + 1):
        lines += _launch_lines(inv, span_root, host_us=999, device_us=99, hid="0")
    for inv, (host_us, device_us) in enumerate([(100, 10), (300, 30)], start=warmup + 1):
        lines += _launch_lines(inv, span_root, host_us=host_us, device_us=device_us, hid="0")
    lines.append(_strace_line(warmup + 3, "chip.prewarm.build", 900_000, hid="0"))

    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=warmup)

    assert stats.host_wall_us == [100.0, 300.0]
    assert stats.device_wall_us == [10.0, 30.0]
    assert len(stats.invocations) == 2
    assert all("chip.prewarm.build" not in inv.by_name() for inv in stats.invocations)


@pytest.mark.parametrize("warmup,missing_inv", [(0, 0), (1, 0), (1, 1), (1, 2)])
@pytest.mark.parametrize("drop_launch", [False, True])
def test_parse_l2_rejects_incomplete_dispatches(span_root, warmup, missing_inv, drop_launch):
    # Dropped warmup or measured records must not shift the warmup boundary or
    # return fewer samples while still reporting the requested round count.
    lines = [_strace_line(99, "chip.prewarm.build", 800_000, hid="0")]
    for inv in range(warmup + 2):
        launch = _launch_lines(inv, span_root, host_us=100, device_us=10, hid="0")
        if inv == missing_inv:
            launch = [] if drop_launch else launch[1:]
        lines.extend(launch)

    with pytest.raises(
        RuntimeError,
        match=rf"incomplete or ambiguous L2.*expected {warmup + 2} dispatch invocations.*found {warmup + 1}",
    ):
        _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=warmup)


def test_parse_l2_rejects_extra_dispatches(span_root):
    lines = []
    for inv in range(4):
        lines += _launch_lines(inv, span_root, host_us=100, device_us=10)
    with pytest.raises(RuntimeError, match="expected 3 dispatch invocations.*found 4"):
        _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=1)


def test_parse_l2_setup_only_has_no_samples(span_root):
    lines = [_strace_line(0, "chip.prewarm.build", 800_000, hid="0")]
    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0)
    assert stats.host_wall_us == []
    assert stats.device_wall_us == []
    assert stats.invocations == []


def test_parse_l3_ignores_prepare_time_prewarm_groups(span_root):
    """Setup-only prewarm groups do not break per-rank round segmentation."""
    lines: list[str] = []
    for pid, measured_us in ((100, [10.0, 30.0]), (101, [20.0, 5.0])):
        # ``prepare()`` runs before benchmark dispatches while stderr is already
        # captured. Simpler's arena prewarm emits this non-dispatch STRACE group
        # with no canonical run root or device-wall span.
        lines.append(_strace_line(0, "chip.prewarm.build", 800_000, pid=pid, hid="0"))
        lines += _launch_lines(1, span_root, host_us=99, device_us=99, pid=pid)  # warmup
        lines += _launch_lines(2, span_root, host_us=100, device_us=measured_us[0], pid=pid)
        lines += _launch_lines(3, span_root, host_us=300, device_us=measured_us[1], pid=pid)

    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=1, distributed=True)

    assert stats.fallback_flattened is False
    assert stats.per_rank("device") == {100: [10.0, 30.0], 101: [20.0, 5.0]}
    assert len(stats.invocations) == 4
    roots = [inv.root() for inv in stats.invocations]
    assert all(root is not None for root in roots)
    assert {root.name for root in roots if root is not None} == {span_root}


def test_parse_l3_keeps_dispatch_missing_one_device_marker(span_root):
    """A real dispatch with no device span remains aligned and reports zero."""
    lines = [_strace_line(0, span_root, 100_000, depth=0, pid=100)]
    lines += _launch_lines(1, span_root, host_us=300, device_us=30, pid=100)
    lines += _launch_lines(0, span_root, host_us=200, device_us=20, pid=101)
    lines += _launch_lines(1, span_root, host_us=50, device_us=5, pid=101)

    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0, distributed=True)

    assert stats.fallback_flattened is False
    assert stats.per_rank("device") == {100: [0.0, 30.0], 101: [20.0, 5.0]}
    assert len(stats.rounds_dispatches[0][100]) == 1


def test_parse_l3_recovers_interleaved_records_on_one_line(span_root, monkeypatch):
    """Two ``[STRACE]`` records mashed onto one physical line are both recovered.

    L3 forks one chip worker per rank sharing the capture fd; concurrent writes
    can interleave two complete records onto a single physical line. The parser
    must recover both records — dropping the second would zero that (round,
    rank). PyPTO normalizes the records before calling the runtime parser so
    this also works with older compatible parser implementations.
    """
    lines = _launch_lines(0, span_root, host_us=100, device_us=10, pid=100)
    lines += _launch_lines(1, span_root, host_us=300, device_us=30, pid=100)
    # Simulate the wire collision: inv0's device-wall record and inv1's host
    # record land on the same physical line (no newline between them). Every
    # other record keeps its own line.
    mashed = "\n".join([lines[0], f"{lines[1]} {lines[2]}", lines[3]])

    # Model the parser before Simpler c9ccaf65 (#1691), which yielded only the
    # first record from each physical line. The production normalization must
    # split the mashed line before this parser sees it.
    strace_timing = sys.modules["simpler_setup.tools.strace_timing"]
    parse_all = strace_timing.parse_spans

    def parse_first_per_line(raw_lines):
        for raw_line in raw_lines:
            for span in parse_all([raw_line]):
                yield span
                break

    monkeypatch.setattr(strace_timing, "parse_spans", parse_first_per_line)

    stats = _parse_stats_from_strace(mashed, rounds=2, warmup=0, distributed=True)

    # Both invocations survive after marker normalization.
    assert stats.fallback_flattened is False
    assert stats.per_rank("device") == {100: [10.0, 30.0]}
    assert stats.per_rank("host") == {100: [100.0, 300.0]}


def test_parse_l3_multi_dispatch_sums_within_round(span_root):
    """A rank dispatched multiple times per round (heterogeneous hids) sums within the round."""
    lines: list[str] = []
    # rank0 (pid 100): 2 dispatches/round, different hids. No warmup.
    # round0 = inv0(hidA,4us) + inv1(hidB,6us) = 10us; round1 = inv2(3us)+inv3(7us) = 10us.
    lines += _launch_lines(0, span_root, host_us=1, device_us=4, pid=100, hid="A")
    lines += _launch_lines(1, span_root, host_us=1, device_us=6, pid=100, hid="B")
    lines += _launch_lines(2, span_root, host_us=1, device_us=3, pid=100, hid="A")
    lines += _launch_lines(3, span_root, host_us=1, device_us=7, pid=100, hid="B")
    # rank1 (pid 101): 1 dispatch/round -> different per-rank d.
    lines += _launch_lines(0, span_root, host_us=1, device_us=5, pid=101, hid="C")
    lines += _launch_lines(1, span_root, host_us=1, device_us=8, pid=101, hid="C")

    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0, distributed=True)

    assert stats.fallback_flattened is False
    assert stats.per_rank("device") == {100: [10.0, 10.0], 101: [5.0, 8.0]}
    # Per-round max: round0 = max(10,5)=10; round1 = max(10,8)=10.
    assert stats.device_wall_us == [10.0, 10.0]


def _l3_multi_dispatch_lines(span_root: str) -> list[str]:
    """Markers for 2 rounds where rank 100 dispatches twice (hids a, b) per round.

    rank 100: round0 = a(4us) + b(6us), round1 = a(3us) + b(7us).
    rank 101: one dispatch/round (hid c): 5us then 8us.
    """
    lines: list[str] = []
    lines += _launch_lines(0, span_root, host_us=1, device_us=4, pid=100, hid="a")
    lines += _launch_lines(1, span_root, host_us=1, device_us=6, pid=100, hid="b")
    lines += _launch_lines(2, span_root, host_us=1, device_us=3, pid=100, hid="a")
    lines += _launch_lines(3, span_root, host_us=1, device_us=7, pid=100, hid="b")
    lines += _launch_lines(0, span_root, host_us=1, device_us=5, pid=101, hid="c")
    lines += _launch_lines(1, span_root, host_us=1, device_us=8, pid=101, hid="c")
    return lines


def test_parse_l3_per_dispatch_keeps_a_ranks_dispatches_separate(span_root):
    """``per_dispatch`` does not fuse a rank's several dispatches per round.

    ``per_rank`` sums rank 100's two dispatches into one per-round busy figure;
    ``per_dispatch`` keys on ``(pid, slot)`` so each dispatch keeps its own series.
    """
    stats = _parse_stats_from_strace(
        "\n".join(_l3_multi_dispatch_lines(span_root)), rounds=2, warmup=0, distributed=True
    )

    assert stats.fallback_flattened is False
    # Un-fused: one series per (pid, slot), ordered by (pid, slot).
    assert stats.per_dispatch("device") == {
        (100, 0): [4.0, 3.0],
        (100, 1): [6.0, 7.0],
        (101, 0): [5.0, 8.0],
    }
    # Slots are identified by their task (callable hash).
    assert stats.dispatch_tasks() == {(100, 0): "a", (100, 1): "b", (101, 0): "c"}
    # The summed per-rank view is unchanged (4+6, 3+7).
    assert stats.per_rank("device")[100] == [10.0, 10.0]
    # Each (pid, slot) group holds one TraceInvocation per measured round.
    groups = stats.dispatch_groups()
    assert [d.device_wall_us for d in groups[100, 1]] == [6.0, 7.0]


def test_parse_l3_reordered_dispatches_disable_the_per_dispatch_views(span_root):
    """A rank that swaps its dispatch order between rounds must not be grouped.

    The dispatch *count* is constant (so the round boundaries hold), but rank 100
    issues ``a, b`` in round 0 and ``b, a`` in round 1. Keying on the ordinal slot
    would average two different callables together under round 0's label — the
    fusing these views exist to remove — so the per-dispatch views report empty
    while the order-independent per-rank sums stay valid.
    """
    lines: list[str] = []
    # round 0: a(4us) then b(6us);  round 1: b(7us) then a(3us).
    lines += _launch_lines(0, span_root, host_us=1, device_us=4, pid=100, hid="a")
    lines += _launch_lines(1, span_root, host_us=1, device_us=6, pid=100, hid="b")
    lines += _launch_lines(2, span_root, host_us=1, device_us=7, pid=100, hid="b")
    lines += _launch_lines(3, span_root, host_us=1, device_us=3, pid=100, hid="a")

    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0, distributed=True)

    assert stats.fallback_flattened is False  # round segmentation is still sound
    assert stats.unstable_dispatch_slots is True
    assert stats.per_dispatch("device") == {}
    assert stats.dispatch_groups() == {}
    assert stats.dispatch_tasks() == {}
    # Per-rank sums are order-independent, so they remain correct and populated.
    assert stats.per_rank("device") == {100: [10.0, 10.0]}
    assert stats.device_wall_us == [10.0, 10.0]
    # The mean tree says why rather than blending the two callables into one tree.
    tree = stats.format_mean_tree()
    assert "per-dispatch view unavailable" in tree
    assert "dispatch pid=" not in tree
    assert stats.mean_invocation() is None
    # __str__ drops its per-dispatch line rather than mislabelling the slots.
    assert "per-dispatch" not in str(stats)


def test_parse_l3_stable_slots_are_not_flagged(span_root):
    """The same callables in the same order every round group as before."""
    stats = _parse_stats_from_strace(
        "\n".join(_l3_multi_dispatch_lines(span_root)), rounds=2, warmup=0, distributed=True
    )
    assert stats.unstable_dispatch_slots is False
    assert set(stats.per_dispatch("device")) == {(100, 0), (100, 1), (101, 0)}


def test_per_dispatch_host_metric_and_bad_metric(span_root):
    stats = _parse_stats_from_strace(
        "\n".join(_l3_multi_dispatch_lines(span_root)), rounds=2, warmup=0, distributed=True
    )
    assert stats.per_dispatch("host") == {
        (100, 0): [1.0, 1.0],
        (100, 1): [1.0, 1.0],
        (101, 0): [1.0, 1.0],
    }
    with pytest.raises(ValueError, match="per_dispatch\\(\\): metric must be one of"):
        stats.per_dispatch("nope")


def test_per_dispatch_empty_without_dispatch_grid():
    """No L3 grid (L2 / flatten fallback) -> the per-dispatch views are empty."""
    stats = BenchmarkStats(device_wall_us=[1.0], host_wall_us=[2.0], rounds=1, warmup=0)
    assert stats.per_dispatch("device") == {}
    assert stats.dispatch_groups() == {}
    assert stats.dispatch_tasks() == {}


def test_mean_tree_renders_one_tree_per_dispatch(span_root):
    """The mean tree groups per ``(pid, slot)`` instead of averaging dispatches.

    Rank 100's two dispatches (4/3us and 6/7us device) must show as 3.5us and
    6.5us trees — a single fused tree would report their 5.0us average.
    """
    stats = _parse_stats_from_strace(
        "\n".join(_l3_multi_dispatch_lines(span_root)), rounds=2, warmup=0, distributed=True
    )

    tree = stats.format_mean_tree(spread="none")
    assert "dispatch pid=100 slot=0 task=a — mean of 2 launches" in tree
    assert "dispatch pid=100 slot=1 task=b — mean of 2 launches" in tree
    assert "dispatch pid=101 slot=0 task=c — mean of 2 launches" in tree
    assert _row_present(tree, "device_wall [dev] 3.5us")  # (4+3)/2, not fused with slot 1
    assert _row_present(tree, "device_wall [dev] 6.5us")  # (6+7)/2
    assert not _row_present(tree, "device_wall [dev] 5.0us")  # the old fused average

    # Selectors narrow the rendering to one dispatch.
    one = stats.format_mean_tree(spread="none", pid=100, slot=1)
    assert "slot=1" in one and "slot=0" not in one
    assert _row_present(one, "device_wall [dev] 6.5us")
    assert "no dispatch matches" in stats.format_mean_tree(pid=999)


def test_mean_invocation_requires_a_single_dispatch(span_root):
    """``mean_invocation`` refuses to average distinct dispatches together."""
    stats = _parse_stats_from_strace(
        "\n".join(_l3_multi_dispatch_lines(span_root)), rounds=2, warmup=0, distributed=True
    )

    with pytest.raises(ValueError, match="dispatches match pid=None slot=None"):
        stats.mean_invocation()
    # Narrowed to one dispatch -> the mean of just that dispatch's launches.
    mean = stats.mean_invocation(pid=100, slot=1)
    assert mean is not None
    assert mean.device_wall_us == 6.5
    assert stats.mean_invocation(pid=999) is None


def test_format_tree_labels_round_and_slot(span_root):
    """L3 launch headers carry the (round, slot) so repeats are distinguishable."""
    stats = _parse_stats_from_strace(
        "\n".join(_l3_multi_dispatch_lines(span_root)), rounds=2, warmup=0, distributed=True
    )
    header_lines = [line for line in stats.format_tree().splitlines() if line.startswith("launch[")]
    assert any("round=0 slot=0" in line for line in header_lines)
    assert any("round=0 slot=1" in line for line in header_lines)
    assert any("round=1 slot=1" in line for line in header_lines)


def test_str_breaks_down_fused_dispatches(span_root):
    """``__str__`` adds a per-dispatch line when a rank dispatches more than once."""
    stats = _parse_stats_from_strace(
        "\n".join(_l3_multi_dispatch_lines(span_root)), rounds=2, warmup=0, distributed=True
    )
    text = str(stats)
    assert "per-dispatch device mean us:" in text
    assert "(pid=100,slot=0,task=a)=3.5" in text
    assert "(pid=100,slot=1,task=b)=6.5" in text

    # One dispatch per rank: nothing is fused, so no extra line.
    single = _parse_stats_from_strace(
        "\n".join(_launch_lines(0, span_root, host_us=1, device_us=5, pid=100)),
        rounds=1,
        warmup=0,
        distributed=True,
    )
    assert "per-dispatch" not in str(single)


def test_parse_l3_non_divisible_falls_back_to_flattened(span_root):
    """A non-deterministic dispatch shape (count not divisible by launches) flattens."""
    lines: list[str] = []
    # 3 invocations, rounds=2 warmup=0 -> 3 % 2 != 0 -> fallback.
    lines += _launch_lines(0, span_root, host_us=1, device_us=5, pid=100)
    lines += _launch_lines(1, span_root, host_us=1, device_us=6, pid=100)
    lines += _launch_lines(2, span_root, host_us=1, device_us=7, pid=100)

    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0, distributed=True)

    assert stats.fallback_flattened is True
    assert stats.per_rank("device") == {}
    # Flattened pool of all per-dispatch device walls (warmup=0 -> none dropped).
    assert sorted(stats.device_wall_us) == [5.0, 6.0, 7.0]
    # No round alignment -> no cross-rank union window.
    assert stats.per_round("union") == []


def test_parse_l3_union_window_captures_cross_rank_skew(span_root):
    """``per_round("union")`` = cross-rank host-timeline window (max end - min start).

    ``_strace_line`` sets each span's host ``ts`` to ``inv * 1000`` ns, so giving
    the two ranks different ``inv`` values models a cross-rank start skew.
    """
    lines: list[str] = []
    # rank0 (pid100): inv=0 -> host span window [0, 5000] ns.
    lines += _launch_lines(0, span_root, host_us=5, device_us=10, pid=100)
    # rank1 (pid101): inv=3 -> starts later, window [3000, 8000] ns.
    lines += _launch_lines(3, span_root, host_us=5, device_us=20, pid=101)

    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0, distributed=True)

    assert stats.fallback_flattened is False
    assert stats.device_wall_us == [20.0]  # per-round max across ranks
    # Union: max(end)=8000 - min(start)=0 = 8000 ns = 8.0 us.
    assert stats.per_round("union") == [8.0]


def test_parse_l3_rounds_dispatches_round_rank_dispatch_view(span_root):
    """``rounds_dispatches[k][pid]`` gives the per-round, per-rank dispatch list,
    each carrying its task (hid) and precise per-dispatch timing."""
    lines: list[str] = []
    # rank0 (pid100): 2 dispatches/round (hids A, B); rank1 (pid101): 1/round (hid C).
    # round0                          round1
    lines += _launch_lines(0, span_root, host_us=1, device_us=4, pid=100, hid="a")
    lines += _launch_lines(1, span_root, host_us=1, device_us=6, pid=100, hid="b")
    lines += _launch_lines(2, span_root, host_us=1, device_us=3, pid=100, hid="a")
    lines += _launch_lines(3, span_root, host_us=1, device_us=7, pid=100, hid="b")
    lines += _launch_lines(0, span_root, host_us=1, device_us=5, pid=101, hid="c")
    lines += _launch_lines(1, span_root, host_us=1, device_us=8, pid=101, hid="c")

    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=0, distributed=True)

    # Shape: rounds -> {rank: [dispatch, ...]}.
    assert len(stats.rounds_dispatches) == 2
    assert set(stats.rounds_dispatches[0]) == {100, 101}
    # Round 0, rank 100: two dispatches (tasks a, b) with precise per-dispatch device walls.
    r0_rank0 = stats.rounds_dispatches[0][100]
    assert [d.task for d in r0_rank0] == ["a", "b"]
    assert [d.device_wall_us for d in r0_rank0] == [4.0, 6.0]
    # Round 1, rank 101: single dispatch (task c), device wall 8.
    r1_rank1 = stats.rounds_dispatches[1][101]
    assert [d.task for d in r1_rank1] == ["c"]
    assert r1_rank1[0].device_wall_us == 8.0
    # The nested view sums to the per-rank per-round busy figures.
    assert stats.per_rank("device")[100] == [10.0, 10.0]  # 4+6, 3+7


def test_parse_l3_per_rank_effective_time(span_root):
    """Per-card L2 Effective = orch union sched window; exposed per dispatch and per rank."""
    DEV = f"{span_root}.runner_run.device_wall"

    def dispatch(inv, pid, *, orch, sched):
        # orch / sched are (start_ns, dur_ns) device-domain spans.
        return [
            _strace_line(inv, span_root, 5000, depth=0, pid=pid),
            _strace_line(inv, DEV, 9000, depth=2, dev=True, pid=pid),
            _strace_line(inv, DEV + ".orch", orch[1], depth=3, dev=True, pid=pid, ts=orch[0]),
            _strace_line(inv, DEV + ".sched", sched[1], depth=3, dev=True, pid=pid, ts=sched[0]),
        ]

    lines: list[str] = []
    # rank0: orch [1000,4000], sched [2000,6000] -> effective = 6000-1000 = 5.0us.
    lines += dispatch(0, 100, orch=(1000, 3000), sched=(2000, 4000))
    # rank1: orch [0,2000], sched [5000,3000]->[5000,8000] -> effective = 8000-0 = 8.0us.
    lines += dispatch(0, 101, orch=(0, 2000), sched=(5000, 3000))

    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0, distributed=True)

    # Per-dispatch effective (via the navigable view).
    assert stats.rounds_dispatches[0][100][0].effective_us == 5.0
    assert stats.rounds_dispatches[0][101][0].effective_us == 8.0
    # Per-card per-round effective (summed within the round; 1 dispatch here).
    assert stats.per_rank("effective") == {100: [5.0], 101: [8.0]}


def test_parse_l3_degenerates_to_l2_for_single_rank(span_root):
    """One rank, one dispatch/round: L3 aggregation matches the L2 per-launch values."""
    lines: list[str] = []
    lines += _launch_lines(0, span_root, host_us=99, device_us=99, pid=100)  # warmup
    lines += _launch_lines(1, span_root, host_us=100, device_us=10, pid=100)
    lines += _launch_lines(2, span_root, host_us=200, device_us=20, pid=100)

    stats = _parse_stats_from_strace("\n".join(lines), rounds=2, warmup=1, distributed=True)

    assert stats.fallback_flattened is False
    assert stats.device_wall_us == [10.0, 20.0]
    assert stats.per_rank("device") == {100: [10.0, 20.0]}


# ---------------------------------------------------------------------------
# Callable identity — resolving a marker ``hid`` to an orchestration name
# ---------------------------------------------------------------------------

# A real aarch64 .so's Build-ID and the 64-bit id the runtime derives from it
# (the first 8 descriptor bytes read little-endian).
_REAL_BUILD_ID = bytes.fromhex("ac6a376891802e4aa47c89a076b5e4b48a461a47")
_REAL_BUILD_ID_64 = 0x4A2E809168376AAC


def _elf64_with_build_id(build_id: bytes | None) -> bytes:
    """A minimal ELF64 carrying one ``PT_NOTE`` segment (Build-ID when given).

    Just enough header for ``elf_build_id_64`` to walk: an ELF64 header pointing
    at a single program header, which points at the note payload.
    """
    if build_id is None:
        note = b""
    else:
        note = struct.pack("<III", 4, len(build_id), 3) + b"GNU\x00" + build_id
        note += b"\x00" * (-len(note) % 4)
    phoff, note_off = 64, 120

    ehdr = bytearray(64)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4:7] = bytes((2, 1, 1))  # ELFCLASS64, little endian, version 1
    struct.pack_into("<Q", ehdr, 0x20, phoff)  # e_phoff
    struct.pack_into("<HH", ehdr, 0x36, 56, 1)  # e_phentsize, e_phnum

    phdr = bytearray(56)
    struct.pack_into("<I", phdr, 0, 4)  # p_type = PT_NOTE
    struct.pack_into("<Q", phdr, 8, note_off)  # p_offset
    struct.pack_into("<Q", phdr, 32, len(note))  # p_filesz

    body = bytes(ehdr) + bytes(phdr)
    return body.ljust(note_off, b"\x00") + note


def test_elf_build_id_64_reads_the_gnu_build_id():
    """``hid`` is the Build-ID's first 8 descriptor bytes, little-endian.

    Pinned against a real ``.so``: ``readelf -n`` reports Build-ID
    ``ac6a3768 91802e4a ...``, which the runtime turns into
    ``0x4a2e809168376aac`` — the value that reaches the ``[STRACE]`` markers.
    """
    assert elf_build_id_64(_elf64_with_build_id(_REAL_BUILD_ID)) == _REAL_BUILD_ID_64


def test_elf_build_id_64_falls_back_to_fnv1a():
    """No Build-ID / not an ELF -> FNV-1a over the whole buffer, as the runtime does."""
    not_elf = b"definitely not an ELF file"
    assert elf_build_id_64(not_elf) == fnv1a_64(not_elf)
    # Truncated input is degenerate, not an error.
    assert elf_build_id_64(b"") == fnv1a_64(b"")
    # Well-formed ELF whose note segment carries no Build-ID.
    no_build_id = _elf64_with_build_id(None)
    assert elf_build_id_64(no_build_id) == fnv1a_64(no_build_id)


def test_callable_display_name_prefers_the_source_stem():
    """The manifest's ``function_name`` cannot tell two callables apart.

    Every generated ``ORCHESTRATION`` declares the same fixed AICPU entry symbol
    (verified on a real v4-flash L3 build: both ``prefill_fwd`` and
    ``lm_head_test`` carry ``function_name="aicpu_orchestration_entry"``), so the
    per-program name has to come from the generated source file's stem.
    """
    dr = pytest.importorskip("pypto.runtime.device_runner")

    entry = "aicpu_orchestration_entry"
    assert (
        dr.callable_display_name(
            {
                "source": "/b/_jit_l3/next_levels/prefill_fwd/orchestration/prefill_fwd.cpp",
                "function_name": entry,
            }
        )
        == "prefill_fwd"
    )
    assert (
        dr.callable_display_name(
            {
                "source": "/b/_jit_l3/next_levels/lm_head_test/orchestration/lm_head_test.cpp",
                "function_name": entry,
            }
        )
        == "lm_head_test"
    )
    # No source in the manifest: fall back rather than losing the label entirely.
    assert dr.callable_display_name({"function_name": entry}) == entry


def test_register_callable_identity_maps_hid_to_name():
    """``device_runner`` records hid -> orchestration name at assemble time."""
    dr = pytest.importorskip("pypto.runtime.device_runner")

    so = _elf64_with_build_id(_REAL_BUILD_ID)
    hid = dr.register_callable_identity(so, "decode_orch")

    assert hid == f"{_REAL_BUILD_ID_64:x}"  # marker wire format: lowercase hex
    assert dr.callable_name(hid) == "decode_orch"
    assert dr.callable_name(hid.upper()) == "decode_orch"  # lookup is case-insensitive
    assert dr.callable_name("dead" * 4) is None  # never assembled here


def test_dispatch_tasks_show_orchestration_names(span_root):
    """A measured dispatch is labelled with its orchestration name, not the hash."""
    dr = pytest.importorskip("pypto.runtime.device_runner")

    hid = dr.register_callable_identity(_elf64_with_build_id(_REAL_BUILD_ID), "decode_orch")
    lines = _launch_lines(0, span_root, host_us=1, device_us=4, pid=100, hid=hid)
    lines += _launch_lines(1, span_root, host_us=1, device_us=6, pid=100, hid="feedface")

    stats = _parse_stats_from_strace("\n".join(lines), rounds=1, warmup=0, distributed=True)

    # Slot 0's hash resolves; slot 1 was never assembled here, so it stays raw.
    assert stats.dispatch_tasks() == {(100, 0): "decode_orch", (100, 1): "feedface"}
    dispatches = stats.rounds_dispatches[0][100]
    assert dispatches[0].task == hid  # .task is still the wire identity
    assert dispatches[0].task_name == "decode_orch"
    assert dispatches[1].task_name == "feedface"

    # Both the mean-tree group headers and the launch headers carry the name.
    assert "dispatch pid=100 slot=0 task=decode_orch" in stats.format_mean_tree()
    assert f"hid={hid} round=0 slot=0 task=decode_orch" in stats.format_tree()
    # An unresolved hid is not annotated twice.
    assert "task=feedface" not in stats.format_tree()


# ---------------------------------------------------------------------------
# BenchmarkStats — aggregate helpers
# ---------------------------------------------------------------------------


def test_stats_aggregates():
    stats = BenchmarkStats(
        device_wall_us=[10.0, 20.0, 30.0], host_wall_us=[1.0, 2.0, 3.0], rounds=3, warmup=0
    )
    assert stats.device_us_min == 10.0
    assert stats.device_us_max == 30.0
    assert stats.device_us_median == 20.0
    assert stats.device_us_mean == 20.0
    # Aliases mirror the device_us_* accessors.
    assert stats.device_wall_us_median == stats.device_us_median
    assert stats.samples is stats.device_wall_us
    assert stats.all_zero_device is False


def test_stats_all_zero_device():
    stats = BenchmarkStats(device_wall_us=[0.0, 0.0], host_wall_us=[1.0, 2.0], rounds=2)
    assert stats.all_zero_device is True
    assert "all 0" in str(stats)


# ---------------------------------------------------------------------------
# benchmark() — register-once driver, log-level + capture seams
# ---------------------------------------------------------------------------


class _FakeWorker:
    """A ``ChipWorker`` stand-in: context manager handing out one counting handle."""

    def __init__(self) -> None:
        self.register_calls = 0
        self.handle = MagicMock(name="RegistrationHandle")

    def __enter__(self) -> "_FakeWorker":
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def register(self, _compiled: object) -> MagicMock:
        self.register_calls += 1
        return self.handle


def _compiled_mock(*, enable_sdma: bool = False) -> MagicMock:
    cp = MagicMock(name="CompiledProgram")
    cp.platform = "a2a3sim"
    cp.runtime_name = "tensormap_and_ringbuffer"
    cp.runtime_config = {"enable_sdma": True} if enable_sdma else {}
    return cp


def _run_benchmark(
    *,
    rounds: int,
    warmup: int,
    artifact_enable_sdma: bool = False,
    **kwargs: Any,
):
    """Run ``benchmark`` with the worker, log-level, and parse seams patched."""
    worker = _FakeWorker()
    sentinel = BenchmarkStats(device_wall_us=[1.0], host_wall_us=[2.0], rounds=rounds, warmup=warmup)
    with (
        patch("pypto.runtime.bench.ChipWorker", return_value=worker) as ctor,
        patch("pypto.runtime.bench.configure_log") as cfg,
        patch("pypto.runtime.bench.current_level", return_value=20),
        patch("pypto.runtime.bench._parse_stats_from_strace", return_value=sentinel) as parse,
    ):
        stats = benchmark(
            _compiled_mock(enable_sdma=artifact_enable_sdma),
            [MagicMock(name="arg")],
            rounds=rounds,
            warmup=warmup,
            **kwargs,
        )
    return stats, worker, ctor, cfg, parse


def test_benchmark_registers_once_and_loops_warmup_plus_rounds():
    stats, worker, _ctor, _cfg, parse = _run_benchmark(rounds=3, warmup=2)
    assert worker.register_calls == 1  # registered exactly once
    assert worker.handle.call_count == 5  # warmup + rounds launches
    # The captured log text is forwarded to the parser with rounds/warmup + the
    # L2/L3 selector (a plain CompiledProgram mock -> distributed=False).
    assert parse.call_args.kwargs == {"rounds": 3, "warmup": 2, "distributed": False}
    assert stats.rounds == 3


def test_benchmark_captures_markers_drained_during_worker_teardown(monkeypatch):
    """Queued timing records must drain before the capture restores fd 2."""
    pending = bytearray()
    monkeypatch.delenv("SIMPLER_DEVICE_STRACE_ENABLE", raising=False)

    class DeferredLogWorker(_FakeWorker):
        def __exit__(self, *_exc: object) -> bool:
            assert os.environ["SIMPLER_DEVICE_STRACE_ENABLE"] == "1"
            os.write(2, pending)
            return False

    worker = DeferredLogWorker()
    worker.handle.side_effect = lambda *args, **kwargs: pending.extend(b"delayed timing record\n")
    sentinel = BenchmarkStats(device_wall_us=[1.0] * 5, host_wall_us=[2.0] * 5, rounds=5, warmup=2)
    with (
        patch("pypto.runtime.bench.ChipWorker", return_value=worker),
        patch("pypto.runtime.bench.configure_log"),
        patch("pypto.runtime.bench.current_level", return_value=20),
        patch("pypto.runtime.bench._parse_stats_from_strace", return_value=sentinel) as parse,
    ):
        benchmark(_compiled_mock(), [MagicMock()], rounds=5, warmup=2)
    assert "SIMPLER_DEVICE_STRACE_ENABLE" not in os.environ
    assert parse.call_args.args[0] == "delayed timing record\n" * 7


def test_benchmark_replays_captured_worker_setup_failure(capfd, monkeypatch):
    """Extending capture to setup must not hide the failure's diagnostics."""

    monkeypatch.setenv("SIMPLER_DEVICE_STRACE_ENABLE", "0")

    class FailingWorker(_FakeWorker):
        def __enter__(self):
            assert os.environ["SIMPLER_DEVICE_STRACE_ENABLE"] == "1"
            os.write(2, b"worker setup failed\n")
            raise RuntimeError("worker setup failed")

    with (
        patch("pypto.runtime.bench.ChipWorker", return_value=FailingWorker()),
        patch("pypto.runtime.bench.configure_log"),
        patch("pypto.runtime.bench.current_level", return_value=20),
        pytest.raises(RuntimeError, match="worker setup failed"),
    ):
        benchmark(_compiled_mock(), [MagicMock()], rounds=1, warmup=0)
    assert os.environ["SIMPLER_DEVICE_STRACE_ENABLE"] == "0"
    assert "worker setup failed" in capfd.readouterr().err


def test_benchmark_sets_log_level_to_timing_and_restores():
    _stats, _worker, _ctor, cfg, _parse = _run_benchmark(rounds=1, warmup=0)
    # First call enables TIMING markers; the final call restores the saved level (20).
    assert cfg.call_args_list[0].args == ("timing",)
    assert cfg.call_args_list[-1].args == (20,)


def test_benchmark_binds_worker_to_compiled_runtime():
    _stats, _worker, ctor, _cfg, _parse = _run_benchmark(rounds=1, warmup=0)
    assert ctor.call_args.kwargs["runtime"] == "tensormap_and_ringbuffer"


@pytest.mark.parametrize("artifact_enable_sdma", [False, True])
def test_benchmark_omits_worker_sdma_option(artifact_enable_sdma):
    _stats, _worker, ctor, _cfg, _parse = _run_benchmark(
        rounds=1,
        warmup=0,
        artifact_enable_sdma=artifact_enable_sdma,
    )

    assert "enable_sdma" not in ctor.call_args.kwargs


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("platform", [None, "a2a3", "a2a3sim", "a5", "a5sim"])
def test_benchmark_platform_device_id_build_runconfig(platform):
    _stats, _worker, ctor, _cfg, _parse = _run_benchmark(rounds=1, warmup=0, platform=platform, device_id=2)
    rc = ctor.call_args.args[0]  # ChipWorker(rc, runtime=...)
    assert rc.platform == (platform or "a2a3sim")
    assert rc.device_id == 2


def test_benchmark_rejects_bad_rounds_warmup():
    with pytest.raises(ValueError, match="rounds must be positive"):
        benchmark(_compiled_mock(), [MagicMock()], rounds=0)
    with pytest.raises(ValueError, match="warmup must be non-negative"):
        benchmark(_compiled_mock(), [MagicMock()], warmup=-1)


def test_benchmark_rejects_config_with_platform():
    with pytest.raises(ValueError, match="not both"):
        benchmark(_compiled_mock(), [MagicMock()], config=RunConfig(platform="a2a3"), platform="a2a3")


class _FakeDistributedWorker:
    """A ``DistributedWorker`` stand-in: context manager handing out one handle."""

    def __init__(self) -> None:
        self.register_calls = 0
        self.handle = MagicMock(name="RegistrationHandle")

    def __enter__(self) -> "_FakeDistributedWorker":
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def register(self, _compiled: object) -> MagicMock:
        self.register_calls += 1
        return self.handle


class _FakeDistributedCompiled:
    """A ``DistributedCompiledProgram`` stand-in whose ``prepare()`` hands out *rt*."""

    def __init__(self, rt: _FakeDistributedWorker) -> None:
        self._rt = rt
        self.platform = "a2a3sim"
        self.prepare_config: Any = "unset"
        self.prepare_kwargs: dict[str, Any] = {}

    def prepare(self, config: Any = None, **kwargs: Any) -> _FakeDistributedWorker:
        self.prepare_config = config
        self.prepare_kwargs = kwargs
        return self._rt


@pytest.mark.parametrize("config", [None, RunConfig(ring_heap=4096)])
def test_benchmark_l3_dispatches_via_distributed_worker(config):
    """An L3 program routes through ``prepare()`` / ``DistributedWorker``, not ``ChipWorker``."""
    rt = _FakeDistributedWorker()
    sentinel = BenchmarkStats(device_wall_us=[1.0], host_wall_us=[2.0], rounds=2, warmup=1)
    with (
        patch.object(dcp_mod, "DistributedCompiledProgram", _FakeDistributedCompiled),
        patch("pypto.runtime.bench.ChipWorker") as chip_ctor,
        patch("pypto.runtime.bench.configure_log"),
        patch("pypto.runtime.bench.current_level", return_value=20),
        patch("pypto.runtime.bench._parse_stats_from_strace", return_value=sentinel) as parse,
    ):
        compiled = _FakeDistributedCompiled(rt)
        stats = benchmark(
            compiled,
            [MagicMock(name="arg")],
            rounds=2,
            warmup=1,
            config=config,
        )

    assert rt.register_calls == 1  # registered exactly once
    assert rt.handle.call_count == 3  # warmup + rounds launches
    assert chip_ctor.call_count == 0  # L3 must NOT touch ChipWorker
    # Ring capacities must reach prepare() before the first warmup dispatch.
    assert compiled.prepare_config is config
    assert compiled.prepare_kwargs == {
        "persistent": False,
    }
    # The parser is told this is a distributed run.
    assert parse.call_args.kwargs == {"rounds": 2, "warmup": 1, "distributed": True}
    assert stats.rounds == 2


def test_benchmark_l3_forwards_persistent_options():
    """Persistent L3 benchmark controls are forwarded to ``prepare()``."""
    rt = _FakeDistributedWorker()
    sentinel = BenchmarkStats(device_wall_us=[1.0], host_wall_us=[2.0], rounds=1, warmup=0)
    with (
        patch.object(dcp_mod, "DistributedCompiledProgram", _FakeDistributedCompiled),
        patch("pypto.runtime.bench.ChipWorker") as chip_ctor,
        patch("pypto.runtime.bench.configure_log"),
        patch("pypto.runtime.bench.current_level", return_value=20),
        patch("pypto.runtime.bench._parse_stats_from_strace", return_value=sentinel),
    ):
        compiled = _FakeDistributedCompiled(rt)
        benchmark(
            compiled,
            [MagicMock(name="arg")],
            rounds=1,
            warmup=0,
            persistent=True,
        )

    assert rt.register_calls == 1
    assert rt.handle.call_count == 1
    assert chip_ctor.call_count == 0
    assert compiled.prepare_kwargs == {
        "persistent": True,
    }


def test_benchmark_l3_rejects_platform_device_id():
    """platform=/device_id= do not apply to L3 (device set is compile-fixed)."""
    rt = _FakeDistributedWorker()
    with (
        patch.object(dcp_mod, "DistributedCompiledProgram", _FakeDistributedCompiled),
        patch("pypto.runtime.bench.configure_log"),
        patch("pypto.runtime.bench.current_level", return_value=20),
    ):
        with pytest.raises(ValueError, match="do not apply to an L3"):
            benchmark(_FakeDistributedCompiled(rt), [MagicMock()], rounds=1, warmup=0, platform="a2a3")
        with pytest.raises(ValueError, match="do not apply to an L3"):
            benchmark(_FakeDistributedCompiled(rt), [MagicMock()], rounds=1, warmup=0, device_id=2)


def test_benchmark_l2_rejects_persistent():
    with pytest.raises(ValueError, match="applies only to an L3"):
        benchmark(_compiled_mock(), [MagicMock()], rounds=1, warmup=0, persistent=True)


def test_benchmark_l3_capture_wraps_prepare(span_root, monkeypatch):
    """Markers emitted during ``prepare()`` are captured — the stderr redirect
    must wrap ``prepare()`` (where chip workers fork), not just the loop.

    A real L3 chip child writes its ``[STRACE]`` markers from a process forked
    inside ``prepare()``. Here a fake ``prepare()`` writes rank markers straight
    to fd 2; if the capture only wrapped the loop they would escape to the real
    stderr and the parse would find nothing. Using the real parser, we assert the
    prepare-time markers were captured and aggregated.
    """

    monkeypatch.delenv("SIMPLER_DEVICE_STRACE_ENABLE", raising=False)

    class _CompiledEmittingAtPrepare(_FakeDistributedCompiled):
        def prepare(self, config: Any = None, **kwargs: Any) -> _FakeDistributedWorker:
            del config, kwargs
            assert os.environ["SIMPLER_DEVICE_STRACE_ENABLE"] == "1"
            # Two ranks each emit one dispatch's markers at fork/prepare time,
            # before the measured loop runs.
            for pid, dev_us in ((100, 10.0), (101, 20.0)):
                for line in _launch_lines(0, span_root, host_us=5.0, device_us=dev_us, pid=pid):
                    os.write(2, (line + "\n").encode())
            return self._rt

    rt = _FakeDistributedWorker()
    with (
        patch.object(dcp_mod, "DistributedCompiledProgram", _FakeDistributedCompiled),
        patch("pypto.runtime.bench.configure_log"),
        patch("pypto.runtime.bench.current_level", return_value=20),
    ):
        # handle() is a mock (emits nothing), so all markers come from prepare().
        stats = benchmark(_CompiledEmittingAtPrepare(rt), [MagicMock(name="arg")], rounds=1, warmup=0)

    assert "SIMPLER_DEVICE_STRACE_ENABLE" not in os.environ
    # Prepare-time markers were captured and aggregated (per-round max across ranks).
    assert stats.device_wall_us == [20.0]
    assert set(stats.per_rank("device")) == {100, 101}


def test_benchmark_l3_ignores_prepare_setup_groups(span_root):
    """Setup-only groups captured around ``prepare()`` are not dispatches."""

    class _CompiledEmittingPrewarmAtPrepare(_FakeDistributedCompiled):
        def prepare(self, config: Any = None, **kwargs: Any) -> _FakeDistributedWorker:
            del config, kwargs
            for pid in (100, 101):
                line = _strace_line(0, "chip.prewarm.build", 800_000, pid=pid, hid="0")
                os.write(2, (line + "\n").encode())
            return self._rt

    rt = _FakeDistributedWorker()

    def emit_dispatch(*_args: Any, **_kwargs: Any) -> None:
        for pid, dev_us in ((100, 10.0), (101, 20.0)):
            for line in _launch_lines(1, span_root, host_us=5.0, device_us=dev_us, pid=pid):
                os.write(2, (line + "\n").encode())

    rt.handle.side_effect = emit_dispatch
    with (
        patch.object(dcp_mod, "DistributedCompiledProgram", _FakeDistributedCompiled),
        patch("pypto.runtime.bench.configure_log"),
        patch("pypto.runtime.bench.current_level", return_value=20),
    ):
        stats = benchmark(
            _CompiledEmittingPrewarmAtPrepare(rt),
            [MagicMock(name="arg")],
            rounds=1,
            warmup=0,
        )

    assert stats.device_wall_us == [20.0]
    assert set(stats.per_rank("device")) == {100, 101}
    assert all(len(dispatches) == 1 for dispatches in stats.rounds_dispatches[0].values())


def test_benchmark_raises_when_no_markers_captured():
    """A runtime built without SIMPLER_HOST_STRACE emits no markers; the parser
    returns empty stats and ``benchmark`` surfaces a clear error rather than a
    silently-empty result (which callers could misread as 0 device timing)."""
    worker = _FakeWorker()
    empty = BenchmarkStats(rounds=1, warmup=0)  # no markers -> empty host/device
    with (
        patch("pypto.runtime.bench.ChipWorker", return_value=worker),
        patch("pypto.runtime.bench.configure_log"),
        patch("pypto.runtime.bench.current_level", return_value=20),
        patch("pypto.runtime.bench._parse_stats_from_strace", return_value=empty),
        pytest.raises(RuntimeError, match="no \\[STRACE\\] markers captured"),
    ):
        benchmark(_compiled_mock(), [MagicMock(name="arg")], rounds=1, warmup=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
