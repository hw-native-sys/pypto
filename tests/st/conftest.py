# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
pytest configuration and fixtures for PyPTO integration tests.

This configuration sets up the testing environment using the internal
harness package (migrated from pto-testing-framework).
"""

import argparse
import ast
import dataclasses
import inspect
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import textwrap
import threading
import traceback
import uuid
import warnings
from collections import Counter
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

# Add harness to path (internal package in tests/st/)
_ST_DIR = Path(__file__).parent
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

# Add project root to path (for examples package)
_PROJECT_ROOT = _ST_DIR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pytest  # noqa: E402
from _pytest.skipping import evaluate_skip_marks, evaluate_xfail_marks  # noqa: E402
from harness import device_workers, worker_lease  # noqa: E402
from harness.core.case import Case  # noqa: E402
from harness.core.environment import (  # noqa: E402
    get_simpler_python_path,
    get_simpler_scripts_path,
)
from harness.core.harness import ALL_PLATFORM_IDS, PTOTestCase  # noqa: E402
from harness.core.test_runner import (  # noqa: E402
    CompileOverrides,
    TestRunner,
    _cache_key,
    _resolve_case_dfx,
    bind_compile_overrides,
    bind_multi_card,
    cleanup_inline_exec_dirs,
    configure_inline_task_submit,
    configure_prepared_cases,
    configure_session_defaults,
    execution_summary_lines,
    quiesce_pipeline_before_fork,
    set_current_item_compile,
    set_current_item_dfx,
    set_current_item_multi_card,
    set_current_item_platform,
    set_current_item_precompile_cases,
    set_current_item_stages,
    shutdown_pipeline,
    start_pipeline,
)
from harness.ready_batches import ReadyBatches  # noqa: E402

# Re-export the case fixtures so pytest discovers them session-wide.
from harness.st import case_handle, case_run  # noqa: E402,F401
from pypto import LogLevel  # noqa: E402
from pypto._target import _parse_platform  # noqa: E402
from pypto.ir.pass_manager import OptimizationStrategy  # noqa: E402
from pypto.pypto_core import _clear_thread_log_level, _set_thread_log_level  # noqa: E402
from pypto.pypto_core import passes as _passes  # noqa: E402
from pypto.pypto_core.passes import MemoryPlanner  # noqa: E402
from pypto.runtime.runner import (  # noqa: E402
    _DUMP_ARGS_CLI_HELP,
    _SWIMLANE_CLI_HELP,
    _SWIMLANE_FULL_LEVEL,
    _SWIMLANE_MAX_LEVEL,
    DfxOptions,
    RunConfig,
    _parse_dump_args_cli,
)
from torch.overrides import TorchFunctionMode  # noqa: E402

# Temp directories created for pre-compilation (when --save-kernels is not set).
# Cleaned up in pytest_sessionfinish.
_temp_precompile_dirs: list[Path] = []

# Per-device test counter populated by ``_report_device`` and dumped at
# session end via ``pytest_terminal_summary``.
_device_counter: Counter[int] = Counter()

# Node ids that use ``test_runner`` but that collection could not turn into a
# case, so each compiles inline instead of in the pool. Reported at session end
# by ``pytest_terminal_summary``; a ``@st.cases`` declaration is never in here,
# because it is read rather than guessed.
_undiscovered_items: list[str] = []


@pytest.fixture(scope="session", autouse=True)
def setup_simpler_dependency(request):
    """Add Simpler submodule Python paths to sys.path.

    Skipped when --codegen-only is specified (Simpler not needed).
    """
    if request.config.getoption("--codegen-only"):
        return

    # CPU preparation imports the installed Simpler when available. Keep that
    # package first here too: its installation path is part of the JIT key.
    python_path = get_simpler_python_path()
    if python_path.is_dir() and str(python_path) not in sys.path:
        sys.path.append(str(python_path))
    scripts_path = get_simpler_scripts_path()
    if scripts_path.is_dir() and str(scripts_path) not in sys.path:
        sys.path.insert(0, str(scripts_path))


def _get_opt(config: Any, name: str, default: Any = None) -> Any:
    """Read *name* from *config*, returning *default* when unregistered on stub configs."""
    if config is None:
        return default
    try:
        return config.getoption(name)
    except (KeyError, ValueError, AttributeError):
        return default


def _resolve_swimlane_option(config: pytest.Config) -> int:
    """Return the requested chip-swimlane collection level.

    Precedence: an explicit ``--chip-swimlane-level N`` wins, then the bare
    ``--enable-chip-swimlane`` (full level), then the deprecated bare
    ``--enable-l2-swimlane`` (same level, with a warning). Absent means off.
    """
    level: int | None = _get_opt(config, "--chip-swimlane-level", None)
    if level is not None:
        return level
    if _get_opt(config, "--enable-chip-swimlane", 0):
        return _SWIMLANE_FULL_LEVEL
    if _get_opt(config, "enable_l2_swimlane_deprecated", False):
        warnings.warn(
            "--enable-l2-swimlane is deprecated; use --enable-chip-swimlane (or --chip-swimlane-level N).",
            DeprecationWarning,
            stacklevel=2,
        )
        return _SWIMLANE_FULL_LEVEL
    return 0


def _session_dfx_options(config: Any) -> DfxOptions:
    """Return session-level :class:`DfxOptions` derived from CLI flags."""
    return DfxOptions(
        enable_chip_swimlane=_resolve_swimlane_option(config),
        enable_dump_args=_get_opt(config, "--dump-args", 0) or 0,
        enable_pmu=_get_opt(config, "--enable-pmu", 0) or 0,
        enable_dep_gen=bool(_get_opt(config, "--enable-dep-gen", False)),
        enable_scope_stats=bool(_get_opt(config, "--enable-scope-stats", False)),
    )


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--platform",
        action="store",
        default="a2a3",
        help=(
            "Comma-separated allowlist of target platforms out of a2a3, a5, "
            "a2a3sim, a5sim (default: a2a3, matching legacy CI behaviour). "
            "Every test using the test_runner fixture is expanded over this "
            "list, intersected with its @pytest.mark.platforms marker; tests "
            "that parametrize `platform` themselves keep their own list and "
            "only the variants named here run. A single active platform is not "
            "parametrized, so node ids stay unsuffixed."
        ),
    )
    parser.addoption(
        "--device",
        action="store",
        default="0",
        type=str,
        help=(
            "Device id(s) for hardware tests. Accepts a single id ('0'), an "
            "inclusive range ('0-7'), or a comma-separated list ('0,1,12'). "
            "Ranges and lists may be mixed ('0-3,8,12-15'). All ids are "
            "placed into a session-wide pool that bounds execute-task "
            "parallelism; per-test device selection happens inside the "
            "pipeline execute task (default: 0)."
        ),
    )
    parser.addoption(
        "--device-workers",
        type=int,
        metavar="N",
        help="Reserve N cards together via task-submit and run one pytest-xdist worker per card. "
        "An existing TASK_DEVICE allocation of exactly N cards can also be used.",
    )
    parser.addoption(
        "--cards-per-worker",
        type=int,
        default=1,
        metavar="K",
        help=(
            "Cards assigned to each pytest-xdist worker when --device-workers W is used. "
            "Reserves W * K cards via task-submit and hands each worker a disjoint slice "
            "of K cards in TASK_DEVICE and --device (default: 1)."
        ),
    )
    parser.addoption(
        "--device-group-size",
        action="store",
        default=0,
        type=int,
        help=(
            "Split --device into groups of this many cards and give each xdist "
            "worker one group, so several groups run at once. Only useful with "
            "-n: the group is the unit the distributed device lock serializes, "
            "so N groups give N independent lanes. 0 (default) hands every "
            "worker the whole --device list, which is what a single-group run "
            "and the multi-card tests outside tests/st/distributed expect."
        ),
    )
    parser.addoption(
        "--strategy",
        action="store",
        default="Default",
        choices=["Default"],
        help="Optimization strategy for PyPTO pass pipeline (default: Default)",
    )
    parser.addoption(
        "--memory-planner",
        action="store",
        default="default",
        choices=["default", "pypto", "dsa-rp", "ptoas"],
        help=(
            "Session-wide memory planner for test cases that do not select one explicitly: "
            "default (defer to PyPTO), pypto, dsa-rp, or ptoas. An explicit planner on a "
            "PTOTestCase takes precedence (default: default)."
        ),
    )
    parser.addoption("--lanes", nargs="+", type=int, help="Explicit VPTO interleave lane counts")
    parser.addoption(
        "--kernels-dir",
        action="store",
        default=None,
        help="Output directory for generated kernels (default: build/outputs/output_{timestamp}/)",
    )
    parser.addoption(
        "--save-kernels",
        action="store_true",
        default=False,
        help="Save generated kernels to --kernels-dir (default: False)",
    )
    parser.addoption(
        "--dump-passes",
        action="store_true",
        default=False,
        help="Dump intermediate IR after each pass (default: False)",
    )
    parser.addoption(
        "--codegen-only",
        action="store_true",
        default=False,
        help="Only generate code, skip runtime execution (default: False)",
    )
    parser.addoption(
        "--precompile-workers",
        action="store",
        default=None,
        type=int,
        help="Number of parallel threads for pre-compilation phase (default: min(32, cpu_count+4))",
    )
    parser.addoption(
        "--prepared-cases",
        type=Path,
        metavar="DIR",
        help="With --collect-only and --precompile-workers, build cases and golden data into a fresh DIR "
        "without opening a device. During execution, consume those artifacts from the same checkout.",
    )
    parser.addoption(
        "--stream-batch-size",
        type=int,
        default=0,
        help="Publish prepared cases to the suite runner during collection (0 disables).",
    )
    parser.addoption(
        "--stream-max-wait", type=float, default=10.0, help="Batch publication deadline in seconds"
    )
    parser.addoption("--stream-validation", default=None, help=argparse.SUPPRESS)
    parser.addoption("--stream-deferred", default=None, help=argparse.SUPPRESS)
    parser.addoption("--stream-native", type=int, default=0, help=argparse.SUPPRESS)
    parser.addoption("--stream-window", type=Path, default=None, help=argparse.SUPPRESS)
    parser.addoption(
        "--execute-via-task-submit",
        action="store_true",
        default=False,
        help="Borrow an NPU per case from the host-level 'task-submit --device auto' queue for "
        "the execute step (compile + golden stay card-free). Orthogonal to --precompile-workers; "
        "machines without task-submit must NOT pass this (default: False).",
    )
    parser.addoption(
        "--task-max-time",
        action="store",
        default=600,
        type=int,
        help="Execution cap in seconds per case in batch mode, or per allocation with --device-workers "
        "(default: 600).",
    )
    parser.addoption(
        "--task-queue-timeout",
        action="store",
        default=1800,
        type=int,
        help="Card-queue wait cap passed to 'task-submit --timeout' (seconds). Must be >= the "
        "longest task; deep queues need a large value (default: 1800).",
    )
    parser.addoption(
        "--task-submit-device",
        action="store",
        default="auto",
        help="Value for 'task-submit --device' in task-submit mode: 'auto' (borrow any free "
        'card) or a specific id/range to pin to (e.g. "$DEVICE_RANGE") for validating the '
        "flow before trusting auto-allocation (default: auto).",
    )
    parser.addoption(
        "--execute-batch-size",
        action="store",
        default=64,
        type=int,
        help="Artifacts per task-submit task in task-submit mode. Each batch runs in ONE hot "
        "process (one torch/NPU init for the whole batch), amortizing cold-start cost. Smaller "
        "= more parallel tasks (more cards) but more init; larger = fewer inits but less "
        "parallelism (default: 64).",
    )
    parser.addoption(
        "--pypto-log-level",
        action="store",
        default="ERROR",
        choices=["DEBUG", "INFO", "WARN", "ERROR", "FATAL", "EVENT", "NONE"],
        help="PyPTO C++ log level threshold (default: ERROR)",
    )
    parser.addoption(
        "--runtime-log-level",
        action="store",
        default=None,
        help="PyPTO runtime log level (debug, info, timing, warn, error, null). "
        "Default: leave the runtime logger at its TIMING default.",
    )
    parser.addoption(
        "--analyze-auto-scopes-for-deps",
        action="store_true",
        default=False,
        help=(
            "Enable compile-time AUTO-scope task dependency derivation for both inline and precompiled runs."
        ),
    )
    # ── DFX (Design For X) toggles ────────────────────────────────────────
    # Each maps to the same-named field on ``RunConfig`` and to the corresponding
    # runtime ``CallConfig`` member.
    #
    # The bare enable flag and the level-valued form are deliberately two
    # options. An ``nargs="?"`` option greedily eats the next non-dash token, so
    # a single option would turn the conventional
    # ``pytest --enable-chip-swimlane tests/st/runtime/`` into
    # "invalid int value: 'tests/st/runtime/'" — the flag used to be
    # ``store_true`` and that ordering has always worked. Keeping the bare flag
    # valueless makes it order-independent again.
    parser.addoption(
        "--enable-chip-swimlane",
        action="store_const",
        const=_SWIMLANE_FULL_LEVEL,
        default=0,
        help=f"Enable chip swimlane capture at the full level ({_SWIMLANE_FULL_LEVEL}), matching the "
        "runtime harness's bare --enable-chip-swimlane. Use --chip-swimlane-level N for a lower "
        "level. Records are written into <work_dir>/dfx_outputs/chip_swimlane_records.json. "
        "On onboard platforms, also render merged_swimlane_*.json and run the kernel twice: a dep_gen "
        "pass to capture deps.json (the converter's task graph) then a clean swimlane pass, since "
        "dep_gen collection perturbs the timing. Simulator platforms emit only the records (the merged "
        "swimlane is skipped).",
    )
    parser.addoption(
        "--chip-swimlane-level",
        default=None,
        type=int,
        choices=range(_SWIMLANE_MAX_LEVEL + 1),
        metavar="PERF_LEVEL",
        help=_SWIMLANE_CLI_HELP + " Takes precedence over --enable-chip-swimlane.",
    )
    # Deprecated spelling, kept because CI and existing scripts still pass it.
    # Valueless like the original ``store_true`` form it replaces.
    parser.addoption(
        "--enable-l2-swimlane",
        dest="enable_l2_swimlane_deprecated",
        action="store_true",
        default=False,
        help="Deprecated alias for --enable-chip-swimlane.",
    )
    parser.addoption(
        "--execute-workers",
        type=int,
        default=0,
        help="Cap on concurrent device runs in the local device-pool path. 0 (the default) "
        "means one per card in --device. Lower it for a host that cannot sustain that; the "
        "device-context race that used to force a cap is fixed in "
        "pypto.runtime.worker._device_init_lock.",
    )
    parser.addoption(
        "--strict-case-discovery",
        action="store_true",
        default=False,
        help="Fail collection when a test reaches test_runner without a case collection "
        "could read. Every system test declares its case today, so an undeclared one is "
        "a regression: the pool cannot see it and it compiles one at a time. Off by "
        "default because discovery legitimately gives up on some bodies -- a "
        "`pytest.importorskip` for an absent module raises out of the walk and is "
        "recovered as 'unresolvable' -- and a developer's run must not abort over that. "
        "CI turns it on for the steps where an undeclared case costs real time.",
    )
    parser.addoption(
        "--dump-args",
        nargs="?",
        type=_parse_dump_args_cli,
        const=1,
        default=0,
        metavar="LEVEL",
        help=_DUMP_ARGS_CLI_HELP,
    )
    parser.addoption(
        "--enable-dep-gen",
        action="store_true",
        default=False,
        help="Capture simpler dependency edges into <work_dir>/dfx_outputs/deps.json "
        "and render deps_graph.html.",
    )
    parser.addoption(
        "--enable-pmu",
        nargs="?",
        const=2,
        default=0,
        type=int,
        metavar="EVENT_TYPE",
        help="Enable AICore PMU CSV collection. Bare flag = PIPE_UTILIZATION(2). "
        "Pass an event type (e.g. 4 = MEMORY) to override.",
    )
    parser.addoption(
        "--enable-scope-stats",
        action="store_true",
        default=False,
        help="Capture per-scope ring-fill peaks into <work_dir>/dfx_outputs/scope_stats/scope_stats.jsonl.",
    )


def _parse_device_option(raw: str | int) -> list[int]:
    """Parse the ``--device`` option into a list of device ids.

    Accepts a single integer (``"0"`` or ``0``), an inclusive range
    (``"0-7"``), a comma-separated list (``"0,1,12"``), or any combination
    (``"0-3,8,12-15"``). Device ids may be non-contiguous.
    """
    text = str(raw).strip()
    if not text:
        raise pytest.UsageError("--device must not be empty")

    devices: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            if "-" in token:
                start_str, end_str = token.split("-", 1)
                start, end = int(start_str), int(end_str)
                if end < start:
                    raise pytest.UsageError(f"--device range must be non-decreasing, got {token!r}")
                devices.extend(range(start, end + 1))
            else:
                devices.append(int(token))
        except ValueError:
            raise pytest.UsageError(f"Invalid device ID or range in --device: {token!r}") from None

    if not devices:
        raise pytest.UsageError(f"--device yielded no device ids: {raw!r}")
    # Preserve order while deduplicating (user ordering dictates worker mapping).
    return list(dict.fromkeys(devices))


def _parse_platform_filter(raw: str) -> tuple[str, ...]:
    """Parse the comma-separated ``--platform`` value into an ordered tuple.

    The returned tuple preserves the order in which the user wrote the ids on
    the command line (and de-duplicates them) so that downstream consumers
    that need a single representative platform – e.g. the precompile fallback
    – pick a deterministic value instead of an arbitrary set element.

    An empty string (the user passed nothing) yields an empty tuple, which
    callers expand to "every known platform". A non-empty input that contains
    *only* unknown ids raises ``pytest.UsageError`` so a typo such as
    ``--platform=a2a3typo`` fails loudly instead of silently expanding to the
    full platform set.
    """
    tokens = [tok.strip() for tok in str(raw).split(",") if tok.strip()]
    canonical = set(ALL_PLATFORM_IDS)
    valid = tuple(dict.fromkeys(tok for tok in tokens if tok in canonical))
    if tokens and not valid:
        raise pytest.UsageError(
            f"--platform must include at least one of: {', '.join(ALL_PLATFORM_IDS)}; got {raw!r}"
        )
    return valid


def _parse_memory_planner(raw: str) -> MemoryPlanner | None:
    """Translate the system-test CLI spelling into the public planner enum."""
    return {
        "default": None,
        "pypto": MemoryPlanner.PYPTO,
        "dsa-rp": MemoryPlanner.DSA_RP,
        "ptoas": MemoryPlanner.PTOAS,
    }[raw]


@pytest.fixture(autouse=True)
def _report_device(request) -> None:
    """Report which device executed each test at the end of the test body.

    ``TestRunner.run`` writes the resolved device id into a single-slot
    stash (``_last_device``) right before returning to the test body.  We
    read it after ``yield`` so the line shows the device the test actually
    ran on.  Tests that don't go through ``TestRunner.run`` see ``None``
    and are skipped from the per-device counter.

    The write runs in the fixture's teardown phase, which pytest captures
    per-test and discards for passing tests.  We suspend capture so the line
    reaches the real terminal regardless of test outcome (otherwise it only
    surfaced on failures or under ``-s``).
    """
    yield
    from harness.core.test_runner import _last_device  # noqa: PLC0415

    device_id = _last_device["value"]
    _last_device["value"] = None
    if device_id is None:
        return
    line = f"[DEVICE] {request.node.nodeid} -> device {device_id}"
    capmanager = request.config.pluginmanager.getplugin("capturemanager")
    # Suspend capture (when a capturemanager is present) so the line reaches the
    # real terminal regardless of test outcome; otherwise write it directly.
    disabled = capmanager.global_and_fixture_disabled() if capmanager is not None else nullcontext()
    with disabled:
        sys.stdout.write(f"\n{line}\n")
        sys.stdout.flush()
    _device_counter[device_id] += 1


def _undiscovered_report(config: pytest.Config) -> str:
    """Explain the inline-compiled items, listing at most 20 and filing the rest.

    Shared by the collection-time guard and the end-of-session summary so the
    two never drift. The full list goes to a file rather than only a truncated
    tail: reading "... and 56 more" as the whole inventory is exactly the
    mistake this report exists to prevent.
    """
    lines = [
        "These reach test_runner but collection could not read a case from them, so each",
        "compiles on its own thread of control while the pre-compile pool idles. Declare",
        "them with @st.cases(st.case(...)) or @st.cases(st.from_legacy(...)) to batch them.",
    ]
    shown = _undiscovered_items[:20]
    lines += [f"  {node_id}" for node_id in shown]
    if len(_undiscovered_items) > len(shown):
        report = Path(config.rootpath) / "undiscovered_cases.txt"
        report.write_text("\n".join(_undiscovered_items) + "\n")
        lines.append(f"  ... and {len(_undiscovered_items) - len(shown)} more; full list in {report}")
    return "\n".join(lines)


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:  # noqa: ARG001
    """Emit a per-device test count + task-submit batch summary at session end.

    In task-submit mode the per-artifact device markers are suppressed for a
    clean log, so this is the one place the borrowed-card batched execution is
    made visible: how many batches ran and how the runs spread across cards.
    """
    if _undiscovered_items:
        terminalreporter.write_sep(
            "=", f"{len(_undiscovered_items)} case(s) compiled inline, not in the pool"
        )
        for line in _undiscovered_report(terminalreporter.config).splitlines():
            terminalreporter.write_line(line)

    batch_lines = execution_summary_lines()
    if not _device_counter and not batch_lines:
        return
    if _device_counter:
        total = sum(_device_counter.values())
        terminalreporter.write_sep("=", f"per-device test count ({total} total)")
        for dev in sorted(_device_counter):
            terminalreporter.write_line(f"  device {dev:>3}: {_device_counter[dev]} tests")
    for line in batch_lines:
        terminalreporter.write_line(f"  task-submit: {line}")


@pytest.fixture(autouse=True)
def _redirect_prog_build_dir(request, tmp_path, monkeypatch):
    """Redirect default ir.compile() output into pytest's per-test tmp dir.

    Direct ``ir.compile()`` calls and the inline-compile fallback in
    ``TestRunner`` otherwise write to ``build_output/<name>_<unique>``
    relative to the working directory, leaving stale dirs behind. The
    precompile pipeline already passes an explicit ``output_dir`` and so is
    unaffected by ``PYPTO_PROG_BUILD_DIR``.

    When ``--save-kernels`` is set the user wants artifacts preserved under
    ``build_output/``, so redirection is skipped — and any ``PYPTO_PROG_BUILD_DIR``
    inherited from the outer environment is cleared so the default base
    genuinely stays ``build_output``.
    """
    if request.config.getoption("--save-kernels"):
        monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
        return
    monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", str(tmp_path / "build_output"))


@pytest.fixture(scope="session")
def _session_test_config(request, device_ids) -> RunConfig:
    """Private session-scoped baseline configuration built from CLI options."""
    save_kernels = request.config.getoption("--save-kernels")
    save_kernels_dir = request.config.getoption("--kernels-dir") if save_kernels else None

    platform_filter = _parse_platform_filter(request.config.getoption("--platform"))
    fallback_platform = platform_filter[0] if platform_filter else "a2a3"
    arch, execution_mode = _parse_platform(fallback_platform)

    return RunConfig(
        arch=arch,
        execution_mode=execution_mode,
        device_id=device_ids[0],
        save_kernels=save_kernels,
        save_kernels_dir=save_kernels_dir,
        dump_passes=request.config.getoption("--dump-passes"),
        codegen_only=request.config.getoption("--codegen-only"),
        enable_chip_swimlane=_resolve_swimlane_option(request.config),
        enable_dump_args=request.config.getoption("--dump-args"),
        enable_pmu=request.config.getoption("--enable-pmu"),
        enable_dep_gen=request.config.getoption("--enable-dep-gen"),
        enable_scope_stats=request.config.getoption("--enable-scope-stats"),
        analyze_auto_scopes_for_deps=request.config.getoption("--analyze-auto-scopes-for-deps"),
        memory_planner=_parse_memory_planner(request.config.getoption("--memory-planner")),
    )


def _worker_device_ids(config: Any) -> list[int]:
    """Return the device IDs assigned to this worker, honoring ``--device-group-size``."""
    from harness.cards import group_for_worker  # noqa: PLC0415

    raw_device = _get_opt(config, "--device", None)
    if raw_device is None:
        raw_device = os.environ.get("TASK_DEVICE") or "0"
    devices = _parse_device_option(raw_device)
    group_size = _get_opt(config, "--device-group-size", 0) or 0
    return group_for_worker(devices, group_size)


def _build_item_pass_context(
    item_compile: CompileOverrides,
    memory_planner: MemoryPlanner | None,
) -> _passes.PassContext:
    """Build a :class:`PassContext` carrying explicit ``@pytest.mark.compile`` pass flags.

    Preserves every setting from any active ambient ``PassContext.current()``
    while matching the compiler pipeline's own defaults when no context is
    active (so ``resolve_compile_request`` keeps normal JIT cache hits intact).
    """
    outer = _passes.PassContext.current()
    if outer is not None:
        instruments = list(outer.get_instruments())
        verification_level = outer.get_verification_level()
        diagnostic_phase = outer.get_diagnostic_phase()
        disabled_diagnostics = outer.get_disabled_diagnostics()
        ctx_planner = memory_planner if memory_planner is not None else outer.get_memory_planner()
        base_l0c_db = outer.get_enable_pypto_l0c_double_buffer()
        base_runtime = outer.get_runtime()
        base_buffer_ir = outer.get_enable_buffer_ir()
        base_sw_pipe = outer.get_enable_software_pipeline()
        report_hardware_loops = outer.get_report_hardware_loops()
        base_sync = outer.get_sync_strategy()
    else:
        instruments = []
        verification_level = _passes.get_default_verification_level()
        diagnostic_phase = _passes.get_default_diagnostic_phase()
        disabled_diagnostics = _passes.DiagnosticCheckSet()
        disabled_diagnostics.insert(_passes.DiagnosticCheck.UnusedControlFlowResult)
        ctx_planner = memory_planner if memory_planner is not None else MemoryPlanner.PYPTO
        base_l0c_db = False
        base_runtime = _passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
        base_buffer_ir = True
        base_sw_pipe = False
        report_hardware_loops = False
        base_sync = _passes.AutoSyncStrategy.EVENT

    if (
        "enable_pypto_l0c_double_buffer" in item_compile.explicit_keys
        and item_compile.enable_pypto_l0c_double_buffer is not None
    ):
        ctx_l0c_db = item_compile.enable_pypto_l0c_double_buffer
    else:
        ctx_l0c_db = base_l0c_db

    ctx_runtime = (
        item_compile.runtime
        if ("runtime" in item_compile.explicit_keys and item_compile.runtime is not None)
        else base_runtime
    )
    ctx_sw_pipe = (
        item_compile.enable_software_pipeline
        if (
            "enable_software_pipeline" in item_compile.explicit_keys
            and item_compile.enable_software_pipeline is not None
        )
        else base_sw_pipe
    )
    ctx_sync = (
        item_compile.sync_strategy
        if ("sync_strategy" in item_compile.explicit_keys and item_compile.sync_strategy is not None)
        else base_sync
    )
    if "enable_buffer_ir" in item_compile.explicit_keys:
        ctx_buffer_ir = item_compile.enable_buffer_ir
    elif ctx_sw_pipe:
        ctx_buffer_ir = False
    else:
        ctx_buffer_ir = base_buffer_ir

    return _passes.PassContext(
        instruments,
        verification_level=verification_level,
        diagnostic_phase=diagnostic_phase,
        disabled_diagnostics=disabled_diagnostics,
        memory_planner=ctx_planner,
        enable_pypto_l0c_double_buffer=ctx_l0c_db,
        runtime=ctx_runtime,
        enable_buffer_ir=ctx_buffer_ir,
        enable_software_pipeline=ctx_sw_pipe,
        report_hardware_loops=report_hardware_loops,
        sync_strategy=ctx_sync,
        urma_debug_checks=(
            item_compile.urma_debug_checks
            if item_compile.urma_debug_checks is not None
            else _passes.PassContext.current_urma_debug_checks()
        ),
    )


@pytest.fixture
def test_config(request, _session_test_config) -> Iterator[RunConfig]:
    """Per-item configuration resolving platform, compile, DFX, and declared case tolerances."""
    item_platform = _resolve_item_platform(request.node, request.config)
    item_compile = _resolve_item_compile(request.node, request.config)
    item_dfx = _resolve_item_dfx(request.node, request.config)
    arch, execution_mode = _parse_platform(item_platform)
    callspec = getattr(request.node, "callspec", None)
    declared = callspec.params.get("_st_case") if callspec is not None else None

    if "strategy" in item_compile.explicit_keys:
        strategy = item_compile.strategy
    elif isinstance(declared, Case) and getattr(declared, "_is_legacy", False):
        strategy = declared.get_strategy()
    elif _get_opt(request.config, "--strategy", None) is not None:
        strategy = item_compile.strategy
    else:
        strategy = _session_test_config.strategy

    if "memory_planner" in item_compile.explicit_keys:
        memory_planner = item_compile.memory_planner
    elif isinstance(declared, Case) and declared.get_memory_planner() is not None:
        memory_planner = declared.get_memory_planner()
    elif _get_opt(request.config, "--memory-planner", None) is not None:
        memory_planner = item_compile.memory_planner
    else:
        memory_planner = _session_test_config.memory_planner

    sync_strategy = (
        item_compile.sync_strategy
        if "sync_strategy" in item_compile.explicit_keys
        else _session_test_config.sync_strategy
    )
    enable_software_pipeline = (
        item_compile.enable_software_pipeline
        if "enable_software_pipeline" in item_compile.explicit_keys
        else _session_test_config.enable_software_pipeline
    )
    aicpu_thread_num = (
        (item_compile.aicpu_thread_num or None)
        if "aicpu_thread_num" in item_compile.explicit_keys
        else _session_test_config.aicpu_thread_num
    )
    codegen_only = bool(_session_test_config.codegen_only or item_compile.codegen_only)

    needs_pass_context = bool(
        {
            "enable_buffer_ir",
            "enable_pypto_l0c_double_buffer",
            "runtime",
            "enable_software_pipeline",
            "urma_debug_checks",
        }
        & item_compile.explicit_keys
    )
    fixture_names = set(getattr(request, "fixturenames", ()) or ())
    has_precompile = _first_marker(request.node, "_st_precompile") is not None
    uses_harness_runner = (
        isinstance(declared, Case) or has_precompile or bool({"case_run", "test_runner"} & fixture_names)
    )
    item_stages = _resolve_item_stages(request.node, request.config)
    # Direct @pl.jit(..., config=test_config) calls reject explicit RunConfig pass
    # fields while a PassContext is active; deferring to the active PassContext
    # preserves the resolved settings without conflict.
    defer_to_active_ctx = needs_pass_context and not uses_harness_runner and bool(fixture_names)

    overrides: dict[str, Any] = {
        "arch": arch,
        "execution_mode": execution_mode,
        "strategy": strategy,
        "memory_planner": None if defer_to_active_ctx else memory_planner,
        "sync_strategy": None if defer_to_active_ctx else sync_strategy,
        "enable_software_pipeline": None if defer_to_active_ctx else enable_software_pipeline,
        "aicpu_thread_num": aicpu_thread_num,
        "codegen_only": codegen_only,
        "dump_passes": bool(_session_test_config.dump_passes or item_compile.dump_passes),
        "save_kernels": _session_test_config.save_kernels or item_dfx.any() or item_compile.codegen_only,
        "enable_chip_swimlane": item_dfx.enable_chip_swimlane,
        "enable_dump_args": item_dfx.enable_dump_args,
        "enable_pmu": item_dfx.enable_pmu,
        "enable_dep_gen": item_dfx.enable_dep_gen,
        "enable_scope_stats": item_dfx.enable_scope_stats,
    }
    if isinstance(declared, Case):
        overrides["rtol"] = declared.rtol
        overrides["atol"] = declared.atol
    resolved = dataclasses.replace(_session_test_config, **overrides)
    object.__setattr__(resolved, "_compile_overrides", item_compile)
    object.__setattr__(resolved, "_stages", item_stages)
    object.__setattr__(resolved, "_cli_save_kernels", bool(_session_test_config.save_kernels))
    object.__setattr__(resolved, "_available_device_ids", _worker_device_ids(request.config))
    if not needs_pass_context:
        yield resolved
        return
    with _build_item_pass_context(item_compile, memory_planner):
        yield resolved


@pytest.fixture(scope="session")
def device_ids(request) -> list[int]:
    """Session-scoped fixture returning the cards this worker may use.

    Distributed tests need access to all allocated device ids (not just the
    first one stored in ``RunConfig.device_id``) so they can pick a slice
    that matches the CI runner's dynamic allocation rather than hardcoding.

    With ``--device-group-size`` that is this xdist worker's group rather than
    the whole ``--device`` list, so several groups drive their own cards at once
    (see ``harness.cards``). Without it -- the default, and every non-xdist run
    -- it is the whole list, exactly as before.
    """
    return _worker_device_ids(request.config)


def _resolve_item_platform(node: pytest.Item | pytest.FixtureRequest, config: pytest.Config) -> str:
    """Return the platform *node* runs on.

    Resolution order:
        1. An explicit ``platform`` parametrize on the test itself.
        2. The value injected by :func:`pytest_generate_tests` (the platform
           matrix), for tests that never mention ``platform``.
        3. The first ``--platform`` id its ``@pytest.mark.platforms`` marker
           allows, matching the legacy single-platform behaviour.

    Args:
        node: The item (or a request pointing at one) whose platform is wanted.
        config: The session config, read for the ``--platform`` fallback.

    Returns:
        One of :data:`ALL_PLATFORM_IDS`.
    """
    callspec = getattr(node, "callspec", None)
    params = callspec.params if callspec else {}
    resolved = params.get("platform") or params.get("_st_platform")
    if resolved:
        return resolved
    cli = list(_parse_platform_filter(config.getoption("--platform")) or ALL_PLATFORM_IDS)
    platform_marks = _item_markers(node, "platforms")
    if platform_marks:
        item_filter = set(ALL_PLATFORM_IDS)
        for marker in platform_marks:
            item_filter &= _marker_platforms(marker, "platforms", getattr(node, "name", "<item>"))
        # An item the marker excludes from every active platform is deselected by
        # pytest_collection_modifyitems; keep the raw first id so this resolver
        # never has to invent one.
        cli = [p for p in cli if p in item_filter] or cli
    return cli[0]


def _marker_platforms(marker: pytest.Mark, marker_name: str, test_name: str) -> set[str]:
    """Return the platform ids a ``platforms`` / ``platform_xfail`` marker names.

    A typo used to narrow the marker's id set silently: the unknown id matched
    no platform, so the test was deselected everywhere and looked like it had
    simply never been written. Fail collection instead.

    Args:
        marker: The marker to read.
        marker_name: Its name, for the error message.
        test_name: The test carrying it, for the error message.

    Returns:
        The validated platform ids.

    Raises:
        pytest.UsageError: The marker names no platform, or an unknown one.
    """
    unknown = [arg for arg in marker.args if arg not in ALL_PLATFORM_IDS]
    if not marker.args or unknown:
        detail = f"unknown platform id(s) {unknown}" if unknown else "no platform ids"
        raise pytest.UsageError(
            f"@pytest.mark.{marker_name} on {test_name} has {detail}; "
            f"expected one or more of: {', '.join(ALL_PLATFORM_IDS)}"
        )
    return set(marker.args)


def _direct_argnames(func: Any) -> set[str]:
    """Return the fixture names *func* requests in its own signature.

    ``Metafunc.fixturenames`` is the whole closure, so it cannot tell a test
    that takes ``test_runner`` from one that merely depends on a fixture which
    does. Only the former can be expanded per platform.

    Args:
        func: The test function.

    Returns:
        The parameter names of the function signature.
    """
    try:
        return set(inspect.signature(func).parameters)
    except (TypeError, ValueError):  # builtins / unsupported callables
        return set()


@pytest.fixture(autouse=True)
def _st_platform(request) -> str:
    """Return the platform this item runs on (see :func:`_resolve_item_platform`).

    Autouse so that :func:`pytest_generate_tests` always has this fixture in the
    closure to parametrize; the platform matrix expands *this* name rather than
    the test signature, which is what keeps test bodies unchanged.
    """
    return _resolve_item_platform(request.node, request.config)


@pytest.fixture
def test_runner(request, test_config: RunConfig) -> TestRunner:
    """Function-scoped test runner directly wrapping this item's effective ``test_config``."""
    if not _get_opt(request.config, "--save-kernels", False):
        request.addfinalizer(cleanup_inline_exec_dirs)
    return TestRunner(test_config)


@pytest.fixture
def optimization_strategy(request) -> str:
    """Fixture providing the optimization strategy from CLI options."""
    return request.config.getoption("--strategy")


# Standard test shapes for parameterized tests
STANDARD_SHAPES = [
    (64, 64),
    (128, 128),
    (256, 256),
]


@pytest.fixture(params=STANDARD_SHAPES)
def tensor_shape(request):
    """Parameterized fixture for tensor shapes."""
    return list(request.param)


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config: pytest.Config) -> int | None:
    """Dispatch a grouped hardware run before pytest opens a local test session."""
    size = config.getoption("--stream-batch-size")
    if size:
        wait = config.getoption("--stream-max-wait")
        if not 1 <= size <= 64 or not math.isfinite(wait) or wait <= 0:
            raise pytest.UsageError("Streaming requires 1..64 keys per batch and a positive finite wait")
        if not config.option.collectonly or not config.getoption("--prepared-cases"):
            raise pytest.UsageError("--stream-batch-size requires --collect-only and --prepared-cases")
    if config.getoption("--stream-window") is not None and (
        config.option.collectonly
        or not config.getoption("--prepared-cases")
        or not config.getoption("--device-workers")
        or config.getoption("--stream-validation") is not None
        or config.getoption("--stream-deferred") is not None
    ):
        raise pytest.UsageError("A streaming window requires a prepared device worker pass")
    if config.getoption("--stream-deferred") is not None and (
        config.option.collectonly
        or not config.getoption("--prepared-cases")
        or config.getoption("--device-workers") != 1
    ):
        raise pytest.UsageError("Deferred streaming requires prepared cases and one device worker")
    if config.getoption("--stream-validation") is not None and (
        config.option.collectonly
        or not config.getoption("--prepared-cases")
        or config.getoption("--device-workers") is not None
        or config.getoption("--execute-via-task-submit")
        or config.getoption("--precompile-workers") is not None
        or os.environ.get("TASK_DEVICE")
    ):
        raise pytest.UsageError("Streaming validation requires prepared cases on a card-free host")
    if config.getoption("--device-workers") is not None:
        return device_workers.run(config, _PROJECT_ROOT)
    return None


@pytest.hookimpl(specname="pytest_collection_modifyitems", trylast=True)
def pytest_select_stream_items(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Enforce disjoint host and device collections, including extra positional selectors."""
    validation = config.getoption("--stream-validation")
    native = config.getoption("--stream-deferred")
    window = config.getoption("--stream-window")
    if window is not None:
        assigned = set(json.loads(window.read_text(encoding="utf-8"))["nodeids"])
    elif validation is None and native is None:
        return
    else:
        directory = config.getoption("--prepared-cases")
        results = json.loads((directory / "stream-results.json").read_text(encoding="utf-8"))
        if results["session"] != (validation or native):
            raise pytest.UsageError("Streaming session does not match the device results")
        assigned = set(results["deferred"])
        if validation is not None:
            expected = json.loads((directory / "stream-items.json").read_text(encoding="utf-8"))
            if [item.nodeid for item in items] != expected:
                raise pytest.UsageError("Streaming preparation and validation collections differ")
            assigned = set(expected) - assigned

    selected, skipped = [], []
    for item in items:
        if item.nodeid in assigned:
            selected.append(item)
            assigned.remove(item.nodeid)
        else:
            skipped.append(item)
    if assigned:
        raise pytest.UsageError(f"Missing assigned streaming items: {sorted(assigned)}")
    if skipped:
        config.hook.pytest_deselected(items=skipped)
        items[:] = selected


# Skip markers
def pytest_configure(config):
    """Register custom markers and apply early runtime settings."""
    if not hasattr(config, "workerinput"):
        os.environ["PYPTO_PREPARED_SESSION_ID"] = uuid.uuid4().hex
    config.addinivalue_line(
        "markers",
        "platforms(*ids, reason=...): restrict the test to the given platform ids "
        "(intersected with the --platform CLI filter). State why in reason= — it "
        "is the only record of whether the case is limited by the platform or "
        "waiting on a fix.",
    )
    config.addinivalue_line(
        "markers",
        "platform_xfail(*ids, reason=..., strict=True): expect failure on the "
        "given platforms. The case still runs, so an XPASS reports the fix "
        "instead of freezing the verdict; prefer this over excluding the case "
        "from a guard job with -k.",
    )
    config.addinivalue_line(
        "markers",
        "multi_card(n): the test needs n devices. Declared rather than checked in the "
        "body, so the requirement is visible to selection: `-m multi_card` routes these "
        "to the job that borrows enough cards, and the single-card steps deselect them "
        "instead of running them only to skip. A body check cannot do either — it is "
        "how test_benchmark_l3_surfaces_per_rank_timing sat skipped in every CI run.",
    )
    config.addinivalue_line(
        "markers",
        "compile(memory_planner=..., enable_buffer_ir=..., strategy=..., "
        "enable_pypto_l0c_double_buffer=..., codegen_only=..., dump_passes=..., sync_strategy=..., "
        "enable_software_pipeline=..., urma_debug_checks=..., runtime=..., num_sub_workers=..., "
        "aicpu_thread_num=...): override Stage 1 compilation knobs "
        "for this test item or class. Precedence: inner @pytest.mark.compile > "
        "outer @pytest.mark.compile > CLI (--memory-planner / --strategy).",
    )
    config.addinivalue_line(
        "markers",
        "dfx(swimlane=..., dump_args=..., pmu=..., dep_gen=..., scope_stats=...): "
        "enable one or more runtime DFX diagnostic toggles for this test item. "
        "Stage 1 compilation stays shared with non-DFX runs while Stage 2 execution "
        "runs in an isolated <work_dir>/runs/<dfx_tag>/ directory.",
    )
    config.addinivalue_line(
        "markers",
        "isolated_process(reason=...): run this test item in an isolated forked "
        "subprocess via pytest-forked (requires a non-empty reason).",
    )
    config.addinivalue_line(
        "markers",
        "ci_unscheduled(tier, platforms=..., reason=..., issue=...): classify a test "
        "outside default PR scheduling (tier in {'daily', 'manual', 'quarantine'}; "
        "requires non-empty reason, and issue when tier == 'quarantine').",
    )
    config.addinivalue_line(
        "markers",
        "stages(*names): select the TestRunner pipeline stages for this item out of "
        "('compile',), ('compile', 'execute'), or ('compile', 'execute', 'validate'). "
        "Closest mark wins; defaults to ('compile',) under codegen_only=True else all three.",
    )
    config.addinivalue_line(
        "markers",
        "stage_compile: atomic Stage 1 (compilation) marker stamped onto TestRunner items at collection.",
    )
    config.addinivalue_line(
        "markers",
        "stage_execute: atomic Stage 2 (execution) marker stamped onto TestRunner items at collection.",
    )
    config.addinivalue_line(
        "markers",
        "stage_validate: atomic Stage 3 (validation) marker stamped onto TestRunner items at collection.",
    )
    config.addinivalue_line(
        "markers",
        "_st_precompile(*cases): internal marker written by @st.precompile(...) to "
        "register one or more Case objects for card-free Stage 1 precompilation.",
    )

    if not config.pluginmanager.hasplugin("pypto_st_isolated_process"):
        config.pluginmanager.register(_IsolatedProcessPlugin(), name="pypto_st_isolated_process")

    # Set the PyPTO runtime log level independently of the per-ST-item C++ logger.
    try:
        runtime_level = config.getoption("--runtime-log-level")
    except KeyError:
        pass  # option not yet registered (e.g. during --co --help)
    else:
        if runtime_level is not None:
            from pypto.runtime import configure_log  # noqa: PLC0415

            configure_log(runtime_level)  # ValueError propagates: invalid CLI value must fail fast


_COMPILE_MARKER_KEYS: frozenset[str] = frozenset(
    {
        "memory_planner",
        "enable_buffer_ir",
        "strategy",
        "enable_pypto_l0c_double_buffer",
        "codegen_only",
        "dump_passes",
        "sync_strategy",
        "enable_software_pipeline",
        "urma_debug_checks",
        "runtime",
        "num_sub_workers",
        "aicpu_thread_num",
    }
)
_MEMORY_PLANNER_NAMES: frozenset[str] = frozenset({"default", "pypto", "dsa-rp", "ptoas"})
_SYNC_STRATEGY_NAMES: frozenset[str] = frozenset({"EVENT", "BUFID"})
_RUNTIME_KIND_NAMES: frozenset[str] = frozenset({"tensormap_and_ringbuffer", "host_build_graph"})
_DFX_MARKER_KEYS: frozenset[str] = frozenset({"swimlane", "dump_args", "pmu", "dep_gen", "scope_stats"})
_CI_UNSCHEDULED_TIERS: frozenset[str] = frozenset({"daily", "manual", "quarantine"})
_CI_UNSCHEDULED_PLATFORMS: frozenset[str] = frozenset({*ALL_PLATFORM_IDS, "codegen"})
_VALID_STAGE_NAMES: frozenset[str] = frozenset({"compile", "execute", "validate"})
_VALID_STAGE_TUPLES: tuple[tuple[str, ...], ...] = (
    ("compile",),
    ("compile", "execute"),
    ("compile", "execute", "validate"),
)


def _item_label(item: Any) -> str:
    return getattr(item, "nodeid", None) or getattr(item, "name", "<item>")


def _item_markers(item: Any, name: str) -> list[Any]:
    iter_fn = getattr(item, "iter_markers", None)
    if callable(iter_fn):
        return list(iter_fn(name=name))
    getter = getattr(item, "get_closest_marker", None)
    if callable(getter):
        mark = getter(name)
        return [mark] if mark is not None else []
    return []


def _item_markers_outer_to_inner(item: Any, name: str) -> list[Any]:
    """Return markers named *name* ordered from outermost (module/class) to innermost (``pytest.param``)."""
    all_marks = _item_markers(item, name)
    callspec = getattr(item, "callspec", None)
    cs_raw = getattr(callspec, "marks", None) if callspec is not None else None
    if not cs_raw:
        return list(reversed(all_marks))
    cs_marks = [m for m in cs_raw if getattr(m, "name", None) == name]
    cs_ids = {id(m) for m in cs_marks}
    non_cs = [m for m in all_marks if id(m) not in cs_ids]
    return list(reversed(non_cs)) + cs_marks


def _first_marker(item: Any, name: str) -> Any:
    getter = getattr(item, "get_closest_marker", None)
    if callable(getter):
        return getter(name)
    marks = _item_markers(item, name)
    return marks[0] if marks else None


def _normalize_dfx_kwarg(key: str, val: Any, label: str) -> int | bool:
    """Validate and normalize one keyword value from ``@pytest.mark.dfx(...)``."""
    if key == "swimlane":
        if isinstance(val, bool):
            return _SWIMLANE_FULL_LEVEL if val else 0
        if type(val) is int and 0 <= val <= _SWIMLANE_MAX_LEVEL:
            return val
        raise pytest.UsageError(
            f"{label}: @pytest.mark.dfx(swimlane=...) expects bool or int in "
            f"1..{_SWIMLANE_MAX_LEVEL}, got {val!r}"
        )
    if key == "dump_args":
        if isinstance(val, bool):
            return 1 if val else 0
        if type(val) is int or isinstance(val, str):
            try:
                return _parse_dump_args_cli(str(val) if type(val) is int else val)
            except (argparse.ArgumentTypeError, TypeError, ValueError) as exc:
                raise pytest.UsageError(
                    f"{label}: @pytest.mark.dfx(dump_args=...) invalid value {val!r}: {exc}"
                ) from exc
        raise pytest.UsageError(
            f"{label}: @pytest.mark.dfx(dump_args=...) expects bool, int, or str, got {val!r}"
        )
    if key == "pmu":
        if isinstance(val, bool):
            return 2 if val else 0
        if type(val) is int and val >= 0:
            return val
        raise pytest.UsageError(f"{label}: @pytest.mark.dfx(pmu=...) expects bool or int >= 1, got {val!r}")
    if not isinstance(val, bool):
        raise pytest.UsageError(f"{label}: @pytest.mark.dfx({key}=...) expects bool, got {val!r}")
    return val


def _validate_dfx_marker(marker: Any, label: str) -> dict[str, int | bool]:
    """Validate one ``@pytest.mark.dfx(...)`` marker and normalize its keyword values."""
    if marker.args:
        raise pytest.UsageError(
            f"{label}: @pytest.mark.dfx accepts keyword arguments only, got positional {marker.args!r}"
        )
    unknown = set(marker.kwargs) - _DFX_MARKER_KEYS
    if unknown:
        raise pytest.UsageError(
            f"{label}: @pytest.mark.dfx got unknown keyword(s) {sorted(unknown)}; "
            f"expected subset of {sorted(_DFX_MARKER_KEYS)}"
        )
    norm = {key: _normalize_dfx_kwarg(key, val, label) for key, val in marker.kwargs.items()}
    if not norm or not any(bool(v) for v in norm.values()):
        raise pytest.UsageError(
            f"{label}: @pytest.mark.dfx requires at least one enabled (non-zero/True) DFX option"
        )
    return norm


def _normalize_compile_kwarg(key: str, val: Any, label: str) -> Any:  # noqa: PLR0911,PLR0912
    """Validate and normalize one keyword value from ``@pytest.mark.compile(...)``."""
    if key == "memory_planner":
        if val is None or isinstance(val, MemoryPlanner):
            return val
        if isinstance(val, str) and val in _MEMORY_PLANNER_NAMES:
            return _parse_memory_planner(val)
        raise pytest.UsageError(
            f"{label}: @pytest.mark.compile(memory_planner=...) expects MemoryPlanner, None, "
            f"or one of {sorted(_MEMORY_PLANNER_NAMES)}, got {val!r}"
        )
    if key in {"enable_buffer_ir", "urma_debug_checks"}:
        if type(val) is bool:
            return val
        raise pytest.UsageError(f"{label}: @pytest.mark.compile({key}=...) expects bool, got {val!r}")
    if key == "codegen_only":
        if type(val) is bool:
            return val
        raise pytest.UsageError(f"{label}: @pytest.mark.compile(codegen_only=...) expects bool, got {val!r}")
    if key == "dump_passes":
        if type(val) is bool:
            return val
        raise pytest.UsageError(f"{label}: @pytest.mark.compile(dump_passes=...) expects bool, got {val!r}")
    if key == "strategy":
        if isinstance(val, OptimizationStrategy):
            return val
        if isinstance(val, str):
            try:
                return OptimizationStrategy[val]
            except KeyError as exc:
                raise pytest.UsageError(
                    f"{label}: @pytest.mark.compile(strategy=...) unknown strategy {val!r}; "
                    f"expected one of {[s.name for s in OptimizationStrategy]}"
                ) from exc
        raise pytest.UsageError(
            f"{label}: @pytest.mark.compile(strategy=...) expects OptimizationStrategy or str, got {val!r}"
        )
    if key == "sync_strategy":
        if val is None or isinstance(val, _passes.AutoSyncStrategy):
            return val
        if isinstance(val, str) and val.strip().upper() in _SYNC_STRATEGY_NAMES:
            return _passes.AutoSyncStrategy[val.strip().upper()]
        raise pytest.UsageError(
            f"{label}: @pytest.mark.compile(sync_strategy=...) expects AutoSyncStrategy, None, "
            f"or one of {sorted(s.lower() for s in _SYNC_STRATEGY_NAMES)}, got {val!r}"
        )
    if key == "enable_software_pipeline":
        if val is None or type(val) is bool:
            return val
        raise pytest.UsageError(
            f"{label}: @pytest.mark.compile(enable_software_pipeline=...) expects bool or None, got {val!r}"
        )
    if key == "runtime":
        if val is None or isinstance(val, _passes.RuntimeKind):
            return val
        if isinstance(val, str) and val.strip().lower() in _RUNTIME_KIND_NAMES:
            return _passes.runtime_kind_from_name(val.strip().lower())
        raise pytest.UsageError(
            f"{label}: @pytest.mark.compile(runtime=...) expects RuntimeKind, None, "
            f"or one of {sorted(_RUNTIME_KIND_NAMES)}, got {val!r}"
        )
    if key == "num_sub_workers":
        if type(val) is int and val >= 0:
            return val
        raise pytest.UsageError(
            f"{label}: @pytest.mark.compile(num_sub_workers=...) expects int >= 0, got {val!r}"
        )
    if key == "aicpu_thread_num":
        if type(val) is int and (val == 0 or val >= 2):
            return val
        raise pytest.UsageError(
            f"{label}: @pytest.mark.compile(aicpu_thread_num=...) expects int 0 or >= 2, got {val!r}"
        )
    if val is None or type(val) is bool:
        return val
    raise pytest.UsageError(
        f"{label}: @pytest.mark.compile(enable_pypto_l0c_double_buffer=...) expects bool or None, got {val!r}"
    )


def _validate_compile_marker(marker: Any, label: str) -> dict[str, Any]:
    """Validate one ``@pytest.mark.compile(...)`` marker and normalize its keyword values."""
    if marker.args:
        raise pytest.UsageError(
            f"{label}: @pytest.mark.compile accepts keyword arguments only, got positional {marker.args!r}"
        )
    if not marker.kwargs:
        raise pytest.UsageError(
            f"{label}: @pytest.mark.compile requires at least one keyword out of "
            f"{sorted(_COMPILE_MARKER_KEYS)}"
        )
    unknown = set(marker.kwargs) - _COMPILE_MARKER_KEYS
    if unknown:
        raise pytest.UsageError(
            f"{label}: @pytest.mark.compile got unknown keyword(s) {sorted(unknown)}; "
            f"expected subset of {sorted(_COMPILE_MARKER_KEYS)}"
        )
    return {key: _normalize_compile_kwarg(key, val, label) for key, val in marker.kwargs.items()}


def _resolve_item_compile(item: Any, config: Any = None) -> CompileOverrides:
    """Resolve effective compile settings for *item*: ``@pytest.mark.compile > CLI``."""
    cfg = config if config is not None else getattr(item, "config", None)
    raw_strategy = _get_opt(cfg, "--strategy", "Default")
    if isinstance(raw_strategy, OptimizationStrategy):
        strategy = raw_strategy
    elif isinstance(raw_strategy, str) and raw_strategy in OptimizationStrategy.__members__:
        strategy = OptimizationStrategy[raw_strategy]
    else:
        strategy = OptimizationStrategy.Default
    raw_planner = _get_opt(cfg, "--memory-planner", "default")
    if isinstance(raw_planner, MemoryPlanner):
        memory_planner: MemoryPlanner | None = raw_planner
    elif isinstance(raw_planner, str) and raw_planner in _MEMORY_PLANNER_NAMES:
        memory_planner = _parse_memory_planner(raw_planner)
    else:
        memory_planner = None
    fields: dict[str, Any] = {
        "strategy": strategy,
        "memory_planner": memory_planner,
        "enable_pypto_l0c_double_buffer": None,
        "enable_buffer_ir": True,
        "codegen_only": False,
        "dump_passes": False,
        "sync_strategy": None,
        "enable_software_pipeline": None,
        "runtime": None,
        "num_sub_workers": 0,
        "aicpu_thread_num": 0,
    }
    explicit: set[str] = set()
    label = _item_label(item)

    for marker in _item_markers_outer_to_inner(item, "compile"):
        norm = _validate_compile_marker(marker, label)
        explicit.update(norm.keys())
        fields.update(norm)

    if fields["enable_software_pipeline"] is True and "enable_buffer_ir" not in explicit:
        fields["enable_buffer_ir"] = False

    return CompileOverrides(
        **fields,
        explicit_keys=frozenset(explicit),
    )


def _resolve_item_dfx(item: Any, config: Any = None) -> DfxOptions:
    """Resolve effective :class:`DfxOptions` for *item*: ``@pytest.mark.dfx > CLI``."""
    cfg = config if config is not None else getattr(item, "config", None)
    base = _session_dfx_options(cfg)
    sw = base.enable_chip_swimlane
    da = base.enable_dump_args
    pmu = base.enable_pmu
    dep = base.enable_dep_gen
    sc = base.enable_scope_stats
    label = _item_label(item)

    for marker in _item_markers_outer_to_inner(item, "dfx"):
        norm = _validate_dfx_marker(marker, label)
        if "swimlane" in marker.kwargs:
            raw = marker.kwargs["swimlane"]
            sw = (base.enable_chip_swimlane or _SWIMLANE_FULL_LEVEL) if raw is True else int(norm["swimlane"])
        if "dump_args" in marker.kwargs:
            raw = marker.kwargs["dump_args"]
            da = (base.enable_dump_args or 1) if raw is True else int(norm["dump_args"])
        if "pmu" in marker.kwargs:
            raw = marker.kwargs["pmu"]
            pmu = (base.enable_pmu or 2) if raw is True else int(norm["pmu"])
        if "dep_gen" in norm:
            dep = bool(norm["dep_gen"])
        if "scope_stats" in norm:
            sc = bool(norm["scope_stats"])

    return DfxOptions(
        enable_chip_swimlane=sw,
        enable_dump_args=da,
        enable_pmu=pmu,
        enable_dep_gen=dep,
        enable_scope_stats=sc,
    )


def _validate_isolated_process_marker(marker: Any, label: str) -> str:
    """Validate ``@pytest.mark.isolated_process(reason=...)`` and return its reason."""
    unknown = set(marker.kwargs) - {"reason"}
    if unknown or len(marker.args) > 1 or ("reason" in marker.kwargs and marker.args):
        raise pytest.UsageError(
            f"{label}: @pytest.mark.isolated_process accepts only reason=..., "
            f"got args={marker.args!r}, kwargs={marker.kwargs!r}"
        )
    reason = marker.kwargs.get("reason", marker.args[0] if marker.args else None)
    if not isinstance(reason, str) or not reason.strip():
        raise pytest.UsageError(
            f"{label}: @pytest.mark.isolated_process requires a non-empty reason=... string"
        )
    return reason.strip()


def _parse_ci_unscheduled_marker(marker: Any, label: str) -> tuple[str, set[str] | None, str]:
    """Validate ``@pytest.mark.ci_unscheduled(...)`` and return ``(tier, platforms, reason)``."""
    unknown = set(marker.kwargs) - {"tier", "platforms", "reason", "issue"}
    if unknown or len(marker.args) > 1 or ("tier" in marker.kwargs and marker.args):
        raise pytest.UsageError(
            f"{label}: @pytest.mark.ci_unscheduled invalid arguments args={marker.args!r}, "
            f"kwargs={marker.kwargs!r}"
        )
    tier = marker.kwargs["tier"] if "tier" in marker.kwargs else (marker.args[0] if marker.args else None)
    if not isinstance(tier, str) or tier not in _CI_UNSCHEDULED_TIERS:
        raise pytest.UsageError(
            f"{label}: @pytest.mark.ci_unscheduled requires tier in {sorted(_CI_UNSCHEDULED_TIERS)}, "
            f"got {tier!r}"
        )
    reason = marker.kwargs.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise pytest.UsageError(
            f"{label}: @pytest.mark.ci_unscheduled requires a non-empty reason=... string"
        )
    issue = marker.kwargs.get("issue")
    if tier == "quarantine" and (not isinstance(issue, str) or not issue.strip()):
        raise pytest.UsageError(
            f"{label}: @pytest.mark.ci_unscheduled(tier='quarantine') requires a non-empty issue=..."
        )
    if issue is not None and (not isinstance(issue, str) or not issue.strip()):
        raise pytest.UsageError(
            f"{label}: @pytest.mark.ci_unscheduled issue=... must be a non-empty string, got {issue!r}"
        )

    platforms: set[str] | None = None
    if "platforms" in marker.kwargs:
        raw_plat = marker.kwargs["platforms"]
        if isinstance(raw_plat, str):
            plat_list: list[Any] = [raw_plat]
        elif isinstance(raw_plat, (tuple, list, set, frozenset)):
            plat_list = list(raw_plat)
        else:
            raise pytest.UsageError(
                f"{label}: @pytest.mark.ci_unscheduled platforms=... must be a sequence of platform ids, "
                f"got {raw_plat!r}"
            )
        if not plat_list:
            raise pytest.UsageError(f"{label}: @pytest.mark.ci_unscheduled platforms=... must not be empty")
        bad = [p for p in plat_list if not isinstance(p, str) or p not in _CI_UNSCHEDULED_PLATFORMS]
        if bad:
            raise pytest.UsageError(
                f"{label}: @pytest.mark.ci_unscheduled has unknown platform id(s) {bad}; "
                f"expected subset of {sorted(_CI_UNSCHEDULED_PLATFORMS)}"
            )
        platforms = set(plat_list)
    return tier, platforms, reason.strip()


def _parse_multi_card_marker(item: Any) -> int | None:
    """Validate ``@pytest.mark.multi_card(n)`` on *item* and return ``n`` (or ``None``)."""
    cards = _first_marker(item, "multi_card")
    if cards is None:
        return None
    wanted = cards.kwargs["n"] if "n" in cards.kwargs else (cards.args[0] if cards.args else None)
    if not isinstance(wanted, int) or isinstance(wanted, bool) or wanted < 2:
        raise pytest.UsageError(
            f"{_item_label(item)}: @pytest.mark.multi_card needs an integer device count >= 2, "
            f"got {wanted!r}."
        )
    return wanted


def _validate_precompile_marker(marker: Any, label: str) -> tuple[Case, ...]:
    """Validate one ``@st.precompile(...)`` marker and return its :class:`Case` entries."""
    if marker.kwargs:
        raise pytest.UsageError(
            f"{label}: @st.precompile accepts positional Case arguments only, got kwargs={marker.kwargs!r}"
        )
    if not marker.args:
        raise pytest.UsageError(f"{label}: @st.precompile requires at least one Case")
    for entry in marker.args:
        if not isinstance(entry, Case):
            raise pytest.UsageError(
                f"{label}: @st.precompile expects Case instances, got {type(entry).__name__}"
            )
    names = [entry.name for entry in marker.args]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise pytest.UsageError(
            f"{label}: @st.precompile got duplicate case name(s) {duplicates}; names must be unique"
        )
    return tuple(marker.args)


def _validate_stages_marker(marker: Any, label: str) -> tuple[str, ...]:
    """Validate one ``@pytest.mark.stages(...)`` marker and return its canonical stage prefix tuple."""
    if marker.kwargs:
        raise pytest.UsageError(
            f"{label}: @pytest.mark.stages accepts positional stage names only, got kwargs={marker.kwargs!r}"
        )
    if not marker.args:
        raise pytest.UsageError(
            f"{label}: @pytest.mark.stages requires one of {[list(t) for t in _VALID_STAGE_TUPLES]}, got ()"
        )
    bad = [a for a in marker.args if not isinstance(a, str) or a not in _VALID_STAGE_NAMES]
    if bad:
        raise pytest.UsageError(
            f"{label}: @pytest.mark.stages got unknown stage name(s) {bad!r}; "
            f"expected subset of {sorted(_VALID_STAGE_NAMES)}"
        )
    if len(set(marker.args)) != len(marker.args):
        raise pytest.UsageError(
            f"{label}: @pytest.mark.stages got duplicate stage name(s) in {marker.args!r}"
        )
    stages = tuple(marker.args)
    if stages not in _VALID_STAGE_TUPLES:
        raise pytest.UsageError(
            f"{label}: @pytest.mark.stages{stages!r} is not a valid pipeline prefix; "
            f"expected one of {_VALID_STAGE_TUPLES}"
        )
    return stages


def _resolve_item_stages(item: Any, config: Any = None) -> tuple[str, ...]:
    """Resolve effective pipeline stages for *item* (closest ``@pytest.mark.stages`` wins)."""
    label = _item_label(item)
    marks = _item_markers_outer_to_inner(item, "stages")
    if marks:
        validated = [_validate_stages_marker(m, label) for m in marks]
        return validated[-1]
    if _resolve_item_compile(item, config).codegen_only:
        return ("compile",)
    return ("compile", "execute", "validate")


def _validate_st_item_markers(item: Any) -> None:
    """Validate collection-time marker contracts on *item*."""
    label = _item_label(item)
    for mark in _item_markers(item, "compile"):
        _validate_compile_marker(mark, label)
    for mark in _item_markers(item, "stages"):
        _validate_stages_marker(mark, label)
    for mark in _item_markers(item, "dfx"):
        _validate_dfx_marker(mark, label)
    for mark in _item_markers(item, "isolated_process"):
        _validate_isolated_process_marker(mark, label)
    for mark in _item_markers(item, "ci_unscheduled"):
        _parse_ci_unscheduled_marker(mark, label)
    for mark in _item_markers(item, "_st_precompile"):
        _validate_precompile_marker(mark, label)
    _parse_multi_card_marker(item)


def _ci_unscheduled_skip_reason(item: Any) -> str | None:
    """Validate ``ci_unscheduled`` markers and return a skip reason under ``PYPTO_CI_TIER``."""
    marks = _item_markers(item, "ci_unscheduled")
    if not marks:
        return None
    label = _item_label(item)
    parsed = [_parse_ci_unscheduled_marker(m, label) for m in marks]
    ci_tier = os.environ.get("PYPTO_CI_TIER", "").strip()
    if ci_tier and ci_tier not in {"pr", "daily", "manual"}:
        raise pytest.UsageError(
            f"Invalid PYPTO_CI_TIER={ci_tier!r}; expected one of 'pr', 'daily', 'manual', or unset"
        )
    cfg = getattr(item, "config", None)
    callspec = getattr(item, "callspec", None)
    params = callspec.params if callspec else {}
    item_plat = (
        params.get("platform")
        or params.get("_st_platform")
        or (_resolve_item_platform(item, cfg) if _get_opt(cfg, "--platform", None) is not None else "a2a3")
    )
    active_platforms = {str(item_plat)}
    if _get_opt(cfg, "--codegen-only", False):
        active_platforms.add("codegen")

    skipped_tiers = (
        {"manual"}
        if not ci_tier
        else (
            {"daily", "manual", "quarantine"}
            if ci_tier == "pr"
            else ({"manual", "quarantine"} if ci_tier == "daily" else {"quarantine"})
        )
    )
    for tier, platforms, reason in parsed:
        if platforms is not None and not (active_platforms & platforms):
            continue
        if tier in skipped_tiers:
            if tier == "manual":
                return f"ci_unscheduled (manual): {reason} (set PYPTO_CI_TIER=manual to run)"
            return f"ci_unscheduled ({tier}): {reason}"
    return None


class _IsolatedProcessPlugin:
    """Run ``@pytest.mark.isolated_process(reason=...)`` ST items in a forked child."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item: pytest.Item, nextitem: pytest.Item | None) -> bool | None:
        if not _is_st_item(item):
            return None
        marker = item.get_closest_marker("isolated_process")
        if marker is not None:
            _validate_isolated_process_marker(marker, item.nodeid)
        if (
            _get_opt(item.config, "--codegen-only", False)
            or getattr(getattr(item.config, "option", None), "collectonly", False)
            or _will_not_run(item)
        ):
            return None
        if _get_opt(item.config, "--forked", False) or item.get_closest_marker("forked") is not None:
            worker_lease.evict_worker_lease()
            quiesce_pipeline_before_fork()
            return None
        if marker is None:
            return None
        try:
            import pytest_forked  # noqa: PLC0415
        except ImportError as exc:
            raise pytest.UsageError(
                f"{item.nodeid}: @pytest.mark.isolated_process requires pytest-forked"
            ) from exc

        worker_lease.evict_worker_lease()
        quiesce_pipeline_before_fork()
        ihook = item.ihook
        ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
        for rep in pytest_forked.forked_run_report(item):
            ihook.pytest_runtest_logreport(report=rep)
        item.session._setupstate.teardown_exact(nextitem)
        ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
        return True


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Apply the requested C++ log level only while an ST item is running.

    ``tests/st/conftest.py`` can be loaded in a mixed ST/UT session.  Changing
    the process-global C++ logger in ``pytest_configure`` therefore suppressed
    diagnostics expected by later unit tests.  Surround the complete pytest
    protocol (fixture setup, test call, and teardown) so forked runtime workers
    still inherit the requested level, then clear the thread-local override.
    """
    del nextitem
    if not item.path.is_relative_to(_ST_DIR):
        yield
        return

    try:
        level_name: str = item.config.getoption("--pypto-log-level")
        _set_thread_log_level(LogLevel[level_name])
        yield
    finally:
        _clear_thread_log_level()


class _CollectionTorchGuard(TorchFunctionMode):
    """Forbid eager ``torch.*`` tensor creation/computation during ``tests/st`` collection."""

    def __init__(self, module_path: Path) -> None:
        super().__init__()
        self._module_path = module_path

    def __torch_function__(self, func, types, args=(), kwargs=None):  # noqa: ANN001,ARG002
        st_root = _ST_DIR.resolve()
        proj_root = _PROJECT_ROOT.resolve()
        conftest_resolved = Path(__file__).resolve()
        chosen_file: Path = self._module_path
        chosen_line: int = 1
        for frame in reversed(traceback.extract_stack()):
            fpath = Path(frame.filename)
            try:
                resolved = fpath.resolve()
            except OSError:
                continue
            if resolved == conftest_resolved:
                continue
            if resolved.is_relative_to(st_root) or resolved.is_relative_to(proj_root):
                chosen_file = resolved
                chosen_line = frame.lineno
                if resolved.is_relative_to(st_root):
                    break
        try:
            display_path = str(chosen_file.resolve().relative_to(proj_root))
        except (OSError, ValueError):
            display_path = str(chosen_file)
        raw_name = getattr(func, "__name__", None) or getattr(func, "__qualname__", str(func))
        func_label = raw_name if raw_name.startswith("torch.") else f"torch.{raw_name}"
        raise pytest.UsageError(
            f"{display_path}:{chosen_line}: collection-time PyTorch call '{func_label}' is forbidden "
            "in tests/st/ (eager tensor allocation/computation initializes CPU thread pools before fork). "
            "Replace eager tensors with zero-allocation descriptors such as st.randn(shape, dtype) / "
            "st.zeros(shape, dtype) or defer construction with inputs=lambda: {'a': ...} ."
        )


_collection_guard_state = threading.local()


def _is_st_module_path(path: Any) -> bool:
    if path is None:
        return False
    try:
        return Path(str(path)).resolve().is_relative_to(_ST_DIR.resolve())
    except (OSError, ValueError):
        return False


def _run_under_collection_guard(target_path: Path) -> Iterator[None]:
    depth = getattr(_collection_guard_state, "depth", 0)
    _collection_guard_state.depth = depth + 1
    try:
        if depth == 0:
            with _CollectionTorchGuard(target_path):
                yield
        else:
            yield
    finally:
        _collection_guard_state.depth = depth


@pytest.hookimpl(hookwrapper=True)
def pytest_pycollect_makemodule(module_path: Path):
    """Guard ST module collector creation against collection-time PyTorch tensor work."""
    if not _is_st_module_path(module_path):
        yield
        return
    yield from _run_under_collection_guard(Path(str(module_path)))


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector: pytest.Collector):
    """Guard all ST collectors (modules, classes, packages) against PyTorch tensor work."""
    collector_path = getattr(collector, "path", None)
    if not _is_st_module_path(collector_path):
        yield
        return
    yield from _run_under_collection_guard(Path(str(collector_path)))


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Expand ``test_runner``-based tests over the active platform allowlist.

    A test that declares ``platform`` itself keeps its own parametrize.
    Everything else is expanded over the ``--platform`` allowlist intersected
    with its ``@pytest.mark.platforms``, so a case joins a new platform's guard
    job without touching its test body.

    The test must take ``test_runner`` itself. A test that reaches the runner
    through a module- or session-scoped fixture cannot vary per item — that
    fixture is built once and shared — so expanding it would hand every variant
    the first platform's artefact. Those items run on the single platform
    :func:`_resolve_item_platform` picks for them.

    Expansion only happens when the CLI names more than one platform: a plain
    ``--platform=a2a3`` run keeps today's node ids, and only a multi-platform
    invocation grows the ``[a2a3]`` / ``[a5]`` suffixes. Within such a run a
    marker that narrows the test to one platform is still parametrized, so the
    item carries that platform instead of falling back to the first CLI id.
    """
    direct = _direct_argnames(metafunc.function)
    # Both case fixtures reach the function-scoped runner.
    if not direct & {"test_runner", "case_run", "case_handle"}:
        return
    if "platform" in metafunc.fixturenames:
        return
    cli = list(_parse_platform_filter(metafunc.config.getoption("--platform")) or ALL_PLATFORM_IDS)
    def_markers = _item_markers(metafunc.definition, "platforms")
    item_filter: set[str] | None = None
    if def_markers:
        item_filter = set(ALL_PLATFORM_IDS)
        for marker in def_markers:
            item_filter &= _marker_platforms(marker, "platforms", metafunc.definition.name)
    # A marker that excludes every active platform leaves the variants to
    # pytest_collection_modifyitems, which deselects them; parametrizing an
    # empty list would instead leave one item behind marked "empty parameter set".
    allowed = [p for p in cli if item_filter is None or p in item_filter] or cli
    if len(cli) > 1:
        metafunc.parametrize("_st_platform", allowed, ids=list(allowed), indirect=True)


def marker_skip_reason(item: pytest.Item) -> str | None:
    """Why *item*'s markers say it cannot run here, or None if it can.

    Read at two moments that must agree. ``pytest_runtest_setup`` applies it, so
    the skip lands before fixtures build and no case reaches a card for a test
    that was never going to assert on it. Collection reads it too: a case whose
    every test is skipped is not registered, so the pool neither compiles it nor
    (once the device-pool path submits ahead) runs it.

    Raises:
        pytest.UsageError: ``multi_card`` carries no usable device count.
    """
    for mark in _item_markers(item, "isolated_process"):
        _validate_isolated_process_marker(mark, _item_label(item))

    ci_skip = _ci_unscheduled_skip_reason(item)
    if ci_skip is not None:
        return ci_skip

    cfg = getattr(item, "config", None)
    item_compile = _resolve_item_compile(item, cfg)
    item_stages = _resolve_item_stages(item, cfg)
    cli_codegen_only = bool(_get_opt(cfg, "--codegen-only", False))
    effective_codegen_only = cli_codegen_only or item_compile.codegen_only

    if _item_markers(item, "dfx"):
        _resolve_item_dfx(item, cfg)
        if cli_codegen_only:
            return "--codegen-only skips device execution, so no DFX record is written"
        if item_compile.codegen_only:
            return "codegen_only=True skips device execution, so no DFX record is written"
        if "execute" not in item_stages:
            return "@pytest.mark.stages('compile') skips device execution, so no DFX record is written"

    wanted = _parse_multi_card_marker(item)
    if wanted is not None and "execute" in item_stages:
        is_prepare_only = bool(
            getattr(getattr(cfg, "option", None), "collectonly", False)
            and _get_opt(cfg, "--prepared-cases", None) is not None
        )
        callspec = getattr(item, "callspec", None)
        params = callspec.params if callspec else {}
        has_cli_plat = _get_opt(cfg, "--platform", None) is not None
        item_plat = (
            params.get("platform")
            or params.get("_st_platform")
            or (_resolve_item_platform(item, cfg) if has_cli_plat else "a2a3")
        )
        if not effective_codegen_only and not is_prepare_only and not str(item_plat).endswith("sim"):
            available = _worker_device_ids(cfg)
            if len(available) < wanted:
                return f"needs {wanted} devices, this run has {available or 'none'}"

    return None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Publish this item's platform, then apply ``@pytest.mark.platform_xfail``.

    ``tryfirst`` so the platform is published before pytest's own
    ``pytest_runtest_setup`` builds this item's fixtures: a module-scoped
    fixture that calls ``test_runner.run()`` during that setup must compile for
    the platform of the item that triggered it, not for the session default.

    The xfail half is a platform-conditional expectation, which a plain
    ``xfail`` cannot spell.

    A platform-conditional expectation cannot be spelled with a plain
    ``xfail``, and raising ``pytest.xfail()`` inside the body aborts before the
    test runs, so a later fix can never surface as an XPASS. Attaching the
    marker here keeps the case running on every platform and reports the fix
    the moment it lands.

    Args:
        item: The item about to run.

    Raises:
        pytest.UsageError: The marker names no/unknown platforms, or no reason.
    """
    item_platform = _resolve_item_platform(item, item.config)
    item_dfx = _resolve_item_dfx(item, item.config)
    item_stages = _resolve_item_stages(item, item.config)
    set_current_item_platform(item_platform)
    set_current_item_dfx(item_dfx)
    set_current_item_compile(_resolve_item_compile(item, item.config))
    set_current_item_multi_card(_parse_multi_card_marker(item))
    set_current_item_stages(item_stages)
    precompile_cases: list[Case] = []
    for pre_mark in _item_markers_outer_to_inner(item, "_st_precompile"):
        precompile_cases.extend(_validate_precompile_marker(pre_mark, _item_label(item)))
    set_current_item_precompile_cases(tuple(precompile_cases))
    callspec = getattr(item, "callspec", None)
    has_declared = bool(callspec and "_st_case" in callspec.params)
    has_precompile = item.get_closest_marker("_st_precompile") is not None
    fixture_names = getattr(item, "fixturenames", None)
    fixture_set = set(fixture_names) if fixture_names is not None else set()
    uses_harness_runner = has_declared or has_precompile or bool({"test_runner", "case_run"} & fixture_set)
    worker_lease.prepare_item_worker_lease(
        suppress_lease=(
            not uses_harness_runner
            or item_dfx.any()
            or item_platform.endswith("sim")
            or has_precompile
            or ("execute" not in item_stages and "case_handle" not in fixture_set)
            or item.get_closest_marker("multi_card") is not None
            or item.get_closest_marker("isolated_process") is not None
            or item.get_closest_marker("forked") is not None
        )
    )

    # A DFX marker has always meant "needs its collection flag and skips without
    # it", but each DFX fixture implemented that skip itself. A test that
    # declares its case instead has no such fixture, so enforce the marker's own
    # contract here -- otherwise it runs with no artifact to read and fails where
    # it used to skip. `--codegen-only` is the same condition by another route:
    # nothing executes, so nothing is written.
    reason = marker_skip_reason(item)
    if reason is not None:
        pytest.skip(reason)

    marker = item.get_closest_marker("platform_xfail")
    if marker is None:
        return
    platforms = _marker_platforms(marker, "platform_xfail", item.name)
    reason = marker.kwargs.get("reason")
    if not reason:
        raise pytest.UsageError(
            f"@pytest.mark.platform_xfail on {item.name} needs reason=... — an "
            "unexplained expected failure cannot be told apart from a stale one."
        )
    if _resolve_item_platform(item, item.config) in platforms:
        item.add_marker(pytest.mark.xfail(reason=reason, strict=marker.kwargs.get("strict", True)))


def pytest_runtest_teardown(item: pytest.Item) -> None:  # noqa: ARG001
    """Drop the published platform, compile, DFX, and per-item inline temp directories."""
    worker_lease.finish_item_worker_lease()
    set_current_item_platform(None)
    set_current_item_dfx(None)
    set_current_item_compile(None)
    set_current_item_multi_card(None)
    set_current_item_precompile_cases(())
    set_current_item_stages(None)
    cleanup_inline_exec_dirs()


def _stamp_item_stage_markers(item: Any, config: Any) -> None:
    """Stamp atomic ``stage_compile`` / ``stage_execute`` / ``stage_validate`` markers onto *item*."""
    callspec = getattr(item, "callspec", None)
    params = callspec.params if callspec else {}
    fixture_names = set(getattr(item, "fixturenames", ()) or ())
    has_stages_mark = bool(_item_markers(item, "stages"))
    uses_st_stages = has_stages_mark or (
        "_st_case" in params
        or _first_marker(item, "_st_precompile") is not None
        or (_is_st_item(item) and bool({"test_runner", "case_run"} & fixture_names))
    )
    if not uses_st_stages:
        return
    effective_stages = _resolve_item_stages(item, config)
    add_fn = getattr(item, "add_marker", None)
    if callable(add_fn):
        for stage_name in effective_stages:
            mark_name = f"stage_{stage_name}"
            if _first_marker(item, mark_name) is None:
                mark = pytest.Mark(mark_name, (), {}, _ispytest=True)
                add_fn(pytest.MarkDecorator(mark, _ispytest=True))


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Deselect items that fall outside the active platform allowlist.

    Two layers of filtering are applied:

    1. The ``--platform`` CLI option is parsed into a set of platform ids
       and intersected with the canonical ``ALL_PLATFORM_IDS``.
    2. Each item may carry one or more ``@pytest.mark.platforms(...)``
       whitelists (from class, function, or ``pytest.param``); the effective
       allowed set for that item is ``cli_filter`` intersected with all of them.

    For parametrized variants (named after the platform id, e.g. ``[a5sim]``),
    the variant's own platform must lie inside the effective allowed set.
    Items without a platform parameter pass as long as the effective set is
    non-empty.
    """
    cli_platforms = _parse_platform_filter(config.getoption("--platform"))
    cli_filter = set(cli_platforms or ALL_PLATFORM_IDS)
    canonical = set(ALL_PLATFORM_IDS)

    selected: list[pytest.Item] = []
    deselected: list[pytest.Item] = []

    for item in items:
        _validate_st_item_markers(item)
        _stamp_item_stage_markers(item, config)
        item_filter = set(canonical)
        for item_marker in item.iter_markers(name="platforms"):
            item_filter &= _marker_platforms(item_marker, "platforms", item.name)
        allowed = cli_filter & item_filter

        callspec = getattr(item, "callspec", None)
        params = callspec.params if callspec else {}
        platform_param = params.get("platform") or params.get("_st_platform")

        if platform_param is not None:
            if platform_param in allowed:
                selected.append(item)
            else:
                deselected.append(item)
        elif allowed:
            selected.append(item)
        else:
            deselected.append(item)

    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


class _Unresolvable(Exception):
    """A constructor-argument AST node that cannot be resolved statically."""


def _eval_arg_node(
    node: ast.AST, params: dict[str, Any], localns: dict[str, Any], globalns: dict[str, Any]
) -> Any:
    """Resolve a constructor-argument AST node to a Python value.

    Handles the shapes test bodies actually use to build a ``PTOTestCase``:
    literals, parametrize names, local variables assigned earlier in the body,
    module globals, attribute/enum access (``DataType.FP16``), tuples/lists,
    negated numbers, and *calls* (``RunConfig(...)``, ``_cfg()``) — the call is
    re-evaluated exactly as the body would.  Name lookup order is
    params → locals → globals, mirroring how the body would evaluate it.
    Anything else (arithmetic on non-constants, ``**kwargs``) raises
    :class:`_Unresolvable` so the case falls back to the inline path rather than
    being mis-reconstructed.
    """
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in params:
            return params[node.id]
        if node.id in localns:
            return localns[node.id]
        if node.id in globalns:
            return globalns[node.id]
        raise _Unresolvable(node.id)
    if isinstance(node, ast.Attribute):
        return getattr(_eval_arg_node(node.value, params, localns, globalns), node.attr)
    if isinstance(node, (ast.Tuple, ast.List)):
        elts = [_eval_arg_node(e, params, localns, globalns) for e in node.elts]
        return tuple(elts) if isinstance(node, ast.Tuple) else elts
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_arg_node(node.operand, params, localns, globalns)
    if isinstance(node, ast.Call):
        fn = _eval_arg_node(node.func, params, localns, globalns)
        a = [_eval_arg_node(x, params, localns, globalns) for x in node.args]
        kw = {k.arg: _eval_arg_node(k.value, params, localns, globalns) for k in node.keywords if k.arg}
        if any(k.arg is None for k in node.keywords):
            raise _Unresolvable("**kwargs")
        # This is the one place discovery *runs* code out of a test body, so it
        # is the one place that can raise anything the body could — including
        # pytest's own control-flow exceptions (``pytest.importorskip`` raises
        # ``Skipped``), which derive from ``BaseException`` and would sail
        # straight past the ``except Exception`` guards at both call sites. A
        # ``Skipped`` escaping ``pytest_collection_finish`` is not a skip: under
        # xdist it becomes a session-wide INTERNALERROR that reports zero tests.
        # A call we cannot evaluate is just an unresolvable node.
        try:
            return fn(*a, **kw)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 — best-effort evaluation, never abort collection
            raise _Unresolvable(f"{ast.unparse(node)}: {exc!r}") from exc
    raise _Unresolvable(ast.dump(node))


def _is_st_item(item: pytest.Item) -> bool:
    """Is *item* an ST test — i.e. was it collected from under ``tests/st/``?

    ``pytest_collection_finish`` is a *session* hook, so once this conftest is
    loaded it fires for every collected item, not just the ones underneath it.
    In a combined ``pytest tests/ut tests/st`` run that means handing unit-test
    bodies to a walk that parses and partially *evaluates* them, hunting for
    ``PTOTestCase`` constructors they cannot contain. Scope the walk instead.
    """
    path = getattr(item, "path", None) or getattr(item, "fspath", None)
    if path is None:
        return False
    try:
        return Path(str(path)).resolve().is_relative_to(_ST_DIR.resolve())
    except (OSError, ValueError):
        return False


def _bind_declared_case_for_item(
    declared: Case,
    item: Any,
    platform: str,
    config: Any = None,
) -> Case:
    """Return a clone of *declared* bound to *platform* and *item*'s ``@pytest.mark.compile`` overrides."""
    resolved = _resolve_item_compile(item, config)
    multi_card = _parse_multi_card_marker(item)
    bind_kwargs: dict[str, Any] = {}
    if "strategy" in resolved.explicit_keys or not getattr(declared, "_is_legacy", False):
        bind_kwargs["strategy"] = resolved.strategy
    for key in (
        "memory_planner",
        "enable_pypto_l0c_double_buffer",
        "enable_buffer_ir",
        "codegen_only",
        "dump_passes",
        "sync_strategy",
        "enable_software_pipeline",
        "urma_debug_checks",
        "runtime",
        "num_sub_workers",
        "aicpu_thread_num",
    ):
        if key in resolved.explicit_keys:
            bind_kwargs[key] = getattr(resolved, key)
    if multi_card is not None:
        bind_kwargs["multi_card"] = multi_card
    return declared.bind_item(platform, **bind_kwargs)


def _register_discovered_case(
    bound: Case,
    platform: str,
    seen: dict[str, PTOTestCase],
    session_memory_planner: MemoryPlanner | None,
    collected: list[PTOTestCase] | None,
) -> None:
    key = _cache_key(bound, bound.get_platform() or platform, session_memory_planner)
    existing = seen.get(key)
    if existing is None:
        seen[key] = bound
    else:
        if getattr(existing, "_stage1_only", False) and not bound._stage1_only:
            object.__setattr__(existing, "_stage1_only", False)
        if not getattr(existing, "_needs_golden", True) and getattr(bound, "_needs_golden", True):
            bound._stage1_only = bool(getattr(existing, "_stage1_only", False) and bound._stage1_only)
            seen[key] = bound
    if collected is not None:
        collected.append(bound)


def _collect_declared_case(
    item: Any,
    callspec: Any,
    params: dict[str, Any],
    seen: dict[str, PTOTestCase],
    session_memory_planner: MemoryPlanner | None,
    session_platform: str,
    collected: list[PTOTestCase] | None = None,
) -> bool:
    """Read ``@st.cases(...)`` and ``@st.precompile(...)`` declarations from *item*."""
    cfg = getattr(item, "config", None)
    platform = (
        params.get("platform")
        or params.get("_st_platform")
        or (
            _resolve_item_platform(item, cfg)
            if cfg is not None and _get_opt(cfg, "--platform", None) is not None
            else session_platform
        )
    )
    item_stages = _resolve_item_stages(item, cfg)

    found = False
    declared = params.get("_st_case")
    if isinstance(declared, Case):
        bound = _bind_declared_case_for_item(declared, item, platform, cfg)
        if item_stages == ("compile",):
            bound._stage1_only = True
            bound._needs_golden = False
        elif "validate" not in item_stages:
            bound._needs_golden = False
        if bound is not declared and callspec is not None:
            callspec.params["_st_case"] = bound
        _register_discovered_case(bound, platform, seen, session_memory_planner, collected)
        found = True

    label = _item_label(item)
    for pre_mark in _item_markers_outer_to_inner(item, "_st_precompile"):
        for pre_case in _validate_precompile_marker(pre_mark, label):
            bound_pre = _bind_declared_case_for_item(pre_case, item, platform, cfg)
            bound_pre._stage1_only = True
            bound_pre._needs_golden = False
            _register_discovered_case(bound_pre, platform, seen, session_memory_planner, collected)
            found = True

    return found


def _collect_test_case_from_item(
    item: pytest.Item,
    seen: dict[str, PTOTestCase],
    session_memory_planner: MemoryPlanner | None,
    session_platform: str,
    collected: list[PTOTestCase] | None = None,
) -> bool:
    """Inspect *item* and add any discovered PTOTestCase instances to *seen*.

    Parses the test body and resolves every ``SomeCase(...)`` constructor call
    (callee + all positional/keyword args) against this item's parametrize
    params, locals assigned earlier in the body, and the test module globals,
    then instantiates it exactly as the body would.  This reconstructs the case
    regardless of parametrize→__init__ name renames (``valid`` →
    ``valid_shape``), hard-coded literal args (``dtype=DataType.FP16``),
    positional args, the class-as-parameter pattern (``op_cls(...)``), or a
    locally-built config (``cfg = RunConfig(...); run(Case(config=cfg))``) — so
    the case is pre-compiled and batched instead of falling to the per-case
    inline path.  Cases whose args genuinely can't be resolved (built in a loop,
    arithmetic on params) are left for the inline path.

    Returns:
        ``True`` when this item contributed a case. ``False`` means it will
        compile inline, one case at a time, instead of in the pool — which is a
        silent slowdown, so ``pytest_collection_finish`` counts the misses and
        names them. A ``@st.cases`` declaration always returns ``True``: it is
        read, never guessed.
    """
    if any(m.name == "skip" for m in item.iter_markers()):
        return False

    callspec = getattr(item, "callspec", None)
    params: dict[str, Any] = callspec.params if callspec else {}

    if _collect_declared_case(
        item, callspec, params, seen, session_memory_planner, session_platform, collected
    ):
        return True
    module = item.module
    if module is None:
        return False
    globalns = vars(module)

    try:
        source = textwrap.dedent(inspect.getsource(item.function))
        tree = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        return False

    # Build a local namespace from simple ``name = <expr>`` assignments, in
    # source order, so a constructor arg referencing a local (``config=cfg``)
    # resolves. Unresolvable assignments (e.g. ``result = test_runner.run(...)``)
    # are skipped — the fixture call can't and shouldn't be evaluated here.
    localns: dict[str, Any] = {}
    assigns = sorted(
        (n for n in ast.walk(tree) if isinstance(n, ast.Assign)),
        key=lambda n: (n.lineno, n.col_offset),
    )
    for stmt in assigns:
        if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            try:
                localns[stmt.targets[0].id] = _eval_arg_node(stmt.value, params, localns, globalns)
            except Exception:  # noqa: BLE001 — best-effort; unresolved locals just stay unknown
                continue

    # Every constructor in the body is filed, not just the first: a test that
    # runs two distinct cases needs a compile future for both, and returning
    # early would hand the second to the serial inline path while reporting
    # ``True`` -- so the miss would not even reach the undiscovered inventory.
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # The callee must resolve to a concrete PTOTestCase subclass. Any
        # evaluation failure (unresolvable name, an attribute/call on a fixture
        # or other non-constructor callee, a side-effecting helper that raises)
        # just means "not a discoverable case here" — skip, don't crash
        # collection.
        try:
            func = _eval_arg_node(node.func, params, localns, globalns)
        except Exception:  # noqa: BLE001 — best-effort discovery; never abort collection
            continue
        if not (isinstance(func, type) and issubclass(func, PTOTestCase) and func is not PTOTestCase):
            continue
        # Resolve every arg exactly as the body passes them (positional + kw).
        try:
            if any(kw.arg is None for kw in node.keywords):
                raise _Unresolvable("**kwargs")
            args = [_eval_arg_node(a, params, localns, globalns) for a in node.args]
            kwargs = {kw.arg: _eval_arg_node(kw.value, params, localns, globalns) for kw in node.keywords}
            instance = func(*args, **kwargs)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # noqa: BLE001
            # _Unresolvable arg, or a constructor mismatch — leave for inline.
            # BaseException for the same reason as the invoke in
            # ``_eval_arg_node``: this runs a constructor out of a test body, and
            # a ``pytest.skip`` guard inside one must fall through to the inline
            # path, not abort the whole collection.
            continue
        # Bind the item's platform so each matrix variant compiles its own
        # artefact; without this the variants share one cache key and only the
        # first platform is ever built. An item the matrix did not expand runs
        # on the platform _resolve_item_platform picks for it.
        cfg = getattr(item, "config", None)
        platform = (
            params.get("platform")
            or params.get("_st_platform")
            or (
                _resolve_item_platform(item, cfg)
                if cfg is not None and _get_opt(cfg, "--platform", None) is not None
                else session_platform
            )
        )
        instance.bind_platform(platform)
        bind_compile_overrides(instance, _resolve_item_compile(item, cfg))
        bind_multi_card(instance, _parse_multi_card_marker(item))
        # Effective platform, for the same reason as the declared branch above:
        # a case constructed with platform=... keeps its own, and bind_platform
        # leaves it alone.
        seen.setdefault(
            _cache_key(instance, instance.get_platform() or platform, session_memory_planner),
            instance,
        )
        if collected is not None:
            collected.append(instance)
        found = True
    return found


def _will_not_run(item: pytest.Item) -> bool:
    """Use the same pytest and harness skip conditions during discovery as at setup."""
    return evaluate_skip_marks(item) is not None or marker_skip_reason(item) is not None


def _item_expects_failure(item: pytest.Item) -> bool:
    """Return True when *item* carries an active ``xfail`` or ``platform_xfail`` mark."""
    cfg = getattr(item, "config", None)
    if hasattr(cfg, "getini"):
        if evaluate_xfail_marks(item) is not None:
            return True
    elif item.get_closest_marker("xfail") is not None:
        return True
    marker = item.get_closest_marker("platform_xfail")
    if marker is not None:
        platforms = _marker_platforms(marker, "platform_xfail", item.name)
        if _resolve_item_platform(item, cfg) in platforms:
            return True
    return False


def _discover_cases(  # noqa: PLR0913
    session: pytest.Session,
    seen: dict[str, PTOTestCase],
    session_memory_planner: MemoryPlanner | None,
    session_platform: str,
    exec_runs: list[tuple[PTOTestCase, DfxOptions]] | None = None,
    xfail_only_keys: set[str] | None = None,
    ready_items: dict[str, list[str]] | None = None,
    native_cards: int = 0,
) -> None:
    """Fill *seen* from every collected item, and record the ones that miss.

    An item that reaches ``test_runner`` but contributes no case compiles
    inline, one at a time, while the pre-compile pool sits idle. Nothing
    reported that, so a test whose constructor arguments the source-parsing
    route cannot resolve only ever showed up as a slower run. The misses are
    named in the terminal summary instead.

    A case is registered only from items that will actually run. A test its
    markers already exclude — no ``--enable-chip-swimlane``, a profiling
    witness, not enough cards — must not put its case in the pool: the pool
    would compile it, and the device-pool submitter would run it, for a test
    that skips before asserting anything. A case several tests share survives as
    long as one of them runs, which is the right rule and falls out of only
    registering from the ones that do.

    Detection is deliberately *not* narrowed the same way. Whether a test
    declared its case is a property of the test, not of this run's flags, so the
    guard still sees an undeclared swimlane test in a run with no
    ``--enable-chip-swimlane``. Skipped items therefore collect into a throwaway
    dict: the answer is computed, the case is not kept.
    """
    discarded: dict[str, PTOTestCase] = {}
    required_keys: set[str] = set()
    xfail_keys: set[str] = set()
    deferred_keys: set[str] = set()
    need_item_cases = exec_runs is not None or xfail_only_keys is not None or ready_items is not None
    session_forked = bool(_get_opt(session.config, "--forked", False))
    for item in session.items:
        # Session hook: without this it walks tests/ut bodies too. See _is_st_item.
        if not _is_st_item(item):
            continue
        callspec = getattr(item, "callspec", None)
        has_declared = bool(callspec and "_st_case" in callspec.params) or (
            _first_marker(item, "_st_precompile") is not None
        )
        fixture_names = getattr(item, "fixturenames", None)
        if not has_declared and fixture_names is not None and "test_runner" not in fixture_names:
            continue
        runs = not _will_not_run(item)
        item_cases: list[PTOTestCase] = []
        found = _collect_test_case_from_item(
            item,
            seen if runs else discarded,
            session_memory_planner,
            session_platform,
            item_cases if (runs and need_item_cases) else None,
        )
        keys = [
            _cache_key(tc, tc.get_platform() or session_platform, session_memory_planner) for tc in item_cases
        ]
        if runs and xfail_only_keys is not None and keys:
            target_keys = xfail_keys if _item_expects_failure(item) else required_keys
            target_keys.update(keys)
        is_isolated = not getattr(getattr(session.config, "option", None), "collectonly", False) and (
            session_forked
            or item.get_closest_marker("isolated_process") is not None
            or item.get_closest_marker("forked") is not None
        )
        publish = False
        if runs and exec_runs is not None and item_cases and not is_isolated:
            item_stages = _resolve_item_stages(item, session.config)
            if "validate" in item_stages:
                item_dfx = _resolve_item_dfx(item, session.config)
                exec_runs.extend(
                    (tc, item_dfx) for tc in item_cases if getattr(tc, "_stage1_only", False) is not True
                )
                publish = (
                    ready_items is not None
                    and len(item_cases) == 1
                    and "case_handle" not in (fixture_names or ())
                    and _first_marker(item, "_st_precompile") is None
                    and not _item_expects_failure(item)
                    and not _resolve_case_dfx(item_cases[0], item_dfx).any()
                )
        if ready_items is not None:
            # Native pytest runs compile handles and distributed setup. Multi-program
            # items and any other users of their keys wait for the final manifest.
            publish = _native_candidate(item, keys, native_cards) if native_cards else publish
            if publish:
                ready_items.setdefault(keys[0], []).append(item.nodeid)
            else:
                deferred_keys.update(keys)
        if found or "test_runner" not in getattr(item, "fixturenames", ()):
            continue
        if not runs:
            continue
        _undiscovered_items.append(item.nodeid)

    # Keep all users of a shared key in one pass. Otherwise the deferred pass could
    # overwrite the output while the host is validating it.
    if ready_items is not None:
        for key in deferred_keys:
            ready_items.pop(key, None)
    if xfail_only_keys is not None:
        xfail_only_keys.clear()
        xfail_only_keys.update(xfail_keys - required_keys)

    # Fail here rather than only reporting at the end. tests/st is at zero
    # inline-compiled cases, and that is a property worth keeping: an undeclared
    # case is invisible to the pool, so it costs a serial compile that no
    # summary line reliably gets anyone to fix -- the previous, advisory-only
    # version of this report sat unread while the count grew to 76. Collection
    # is also the right moment: nothing has run yet, so the failure is about the
    # declaration and not about a device.
    #
    # Opt-in, though. Discovery gives up on some bodies for reasons that are not
    # the author's fault -- `pytest.importorskip` for an absent module raises
    # out of the walk and lands here as an undiscovered item -- and aborting a
    # developer's session over that is exactly what #2676 fixed. CI passes the
    # flag on the steps that pay for a serial compile; the end-of-run summary
    # reports the same list everywhere else.
    if _undiscovered_items and session.config.getoption("--strict-case-discovery"):
        raise pytest.UsageError(
            f"{len(_undiscovered_items)} test(s) reach test_runner with no case collection "
            f"could read.\n{_undiscovered_report(session.config)}\n"
            "Declare them with @st.cases(st.case(...)) or @st.cases(st.from_legacy(...))."
        )


def _precompile_directory(config: pytest.Config, prepared: Path | None, via_task_submit: bool) -> Path:
    if prepared is not None:
        return prepared.resolve()
    if config.getoption("--save-kernels"):
        directory = config.getoption("--kernels-dir")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path(directory) if directory else _PROJECT_ROOT / "build_output" / f"precompile_{timestamp}"
        path.mkdir(parents=True, exist_ok=True)
        return path
    # Queue children may have a private /tmp. Put ephemeral artifacts under
    # the host checkout for those runs and clean them at session finish.
    base = _PROJECT_ROOT / "build_output" if via_task_submit else None
    if base is not None:
        base.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="pypto_precompile_", dir=base))
    _temp_precompile_dirs.append(path)
    return path


def _maybe_install_worker_lease(config: pytest.Config) -> None:
    """Enable worker-session L2 ``ChipWorker`` reuse on single-card non-forked ST workers."""
    opt = getattr(config, "option", None)
    if getattr(opt, "collectonly", False) or _get_opt(config, "--codegen-only", False):
        return
    if _get_opt(config, "--stream-validation", None) is not None:
        return
    if _get_opt(config, "--forked", False) or _get_opt(config, "--execute-via-task-submit", False):
        return
    if _get_opt(config, "--precompile-workers", None) is not None:
        return
    if (_get_opt(config, "--cards-per-worker", 1) or 1) != 1:
        return
    if (_get_opt(config, "--device-group-size", 0) or 0) != 0:
        return
    if not hasattr(config, "workerinput") and getattr(opt, "dist", "no") not in (None, "no"):
        return
    platforms = _parse_platform_filter(_get_opt(config, "--platform", "a2a3")) or ALL_PLATFORM_IDS
    if all(p.endswith("sim") for p in platforms):
        return
    if len(_parse_device_option(_get_opt(config, "--device", "0"))) != 1:
        return
    worker_lease.install_worker_lease()


def _write_prepared_collection_meta(cache_dir: Path, items: list[pytest.Item]) -> None:
    """Persist Stage 1 item counts so ``run_suite.py`` splits ``--forked`` passes only when needed."""
    forked_items = sum(
        1
        for item in items
        if item.get_closest_marker("isolated_process") is not None
        or item.get_closest_marker("dfx") is not None
    )
    meta = {
        "total_items": len(items),
        "forked_pass_items": forked_items,
        "unforked_pass_items": len(items) - forked_items,
    }
    (cache_dir / "collection_meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")


def _requires_separate_pass(item: pytest.Item) -> bool:
    return any(item.get_closest_marker(m) is not None for m in ("isolated_process", "forked", "dfx"))


def _native_candidate(item: pytest.Item, keys: list[str], cards: int) -> bool:
    return (
        len(keys) == 1
        and not _requires_separate_pass(item)
        and not _item_expects_failure(item)
        and (_parse_multi_card_marker(item) or 1) <= cards
    )


def _stream_items(session: pytest.Session) -> dict[str, list[str]] | None:
    """Only stream selections that can be partitioned by unique pytest IDs."""
    if not _get_opt(session.config, "--stream-batch-size", 0) or not session.config.option.collectonly:
        return None
    if session.testsfailed:
        return None
    if _get_opt(session.config, "--forked", False) or len({i.nodeid for i in session.items}) != len(
        session.items
    ):
        return None
    return {}


def _configure_prepared_run(config: pytest.Config, directory: Path, seen: dict[str, PTOTestCase]) -> bool:
    """Return True for consumers, which never start compiler or device pools at collection."""
    if config.getoption("--execute-via-task-submit") or config.getoption("--codegen-only"):
        raise pytest.UsageError("--prepared-cases requires separate preparation and device execution")
    workers = config.getoption("--precompile-workers")
    if config.option.collectonly:
        if not workers or workers < 1 or not seen:
            raise pytest.UsageError("Preparing cases requires discovered cases and --precompile-workers >= 1")
        if directory.exists():
            raise pytest.UsageError(f"Preparation needs a fresh artifact directory, got {directory}")
        directory.mkdir(parents=True)
        return False
    if workers is not None:
        raise pytest.UsageError("Pass --precompile-workers only when preparing cases")
    window = _get_opt(config, "--stream-window", None)
    configure_prepared_cases(
        directory,
        _parse_memory_planner(config.getoption("--memory-planner")),
        session_id=os.environ.get("PYPTO_PREPARED_SESSION_ID"),
        device_ids=_worker_device_ids(config),
        stream_validation=_get_opt(config, "--stream-validation", None),
        ready_keys=json.loads(window.read_text(encoding="utf-8"))["keys"] if window is not None else None,
    )
    return True


def pytest_collection_finish(session: pytest.Session) -> None:
    """Phase 1: discover and pre-compile all test cases in parallel after collection.

    After pytest finishes collecting tests, this hook inspects each test item to
    find which PTOTestCase subclass it uses, instantiates those cases, and
    compiles them all concurrently via a thread pool.

    Discovery strategy (best-effort, no test file changes required):
    - Find PTOTestCase subclasses in each collected item's module.
    - Scan the test function source for ``ClassName(`` to identify which class
      is used in that test.
    - For parametrised tests, match ``callspec.params`` to ``__init__`` kwargs.
    - Cases that cannot be discovered fall back to the original
      compile-on-demand path inside ``TestRunner.run()``.
    """
    if not session.items:
        return

    # ── discover PTOTestCase instances ───────────────────────────────────────
    session_memory_planner = _parse_memory_planner(session.config.getoption("--memory-planner"))
    platform_filter = _parse_platform_filter(session.config.getoption("--platform"))
    session_platform: str = platform_filter[0] if platform_filter else "a2a3"
    configure_session_defaults(
        session_platform,
        session_memory_planner,
        device_ids=_worker_device_ids(session.config),
    )
    seen: dict[str, PTOTestCase] = {}  # effective cache_key → instance (deduped)
    exec_runs: list[tuple[PTOTestCase, DfxOptions]] = []
    xfail_only_keys: set[str] = set()

    ready_items = _stream_items(session)
    native_cards = 0
    isolated = []
    if ready_items is not None:
        isolated = [item.nodeid for item in session.items if _requires_separate_pass(item)]
        native_cards = session.config.getoption("--stream-native")
        if isolated or any(item.get_closest_marker("multi_card") is not None for item in session.items):
            native_cards = native_cards or 1
    _discover_cases(
        session,
        seen,
        session_memory_planner,
        session_platform,
        exec_runs,
        xfail_only_keys,
        ready_items,
        native_cards,
    )

    # Read the task-submit / pipeline options *before* the empty-discovery guard:
    # a suite that only creates PTOTestCases dynamically leaves ``seen`` empty yet
    # still runs each case through ``TestRunner._run_inline()``, which must be
    # routed through task-submit too. Bailing on ``not seen`` before this would
    # silently ignore ``--execute-via-task-submit`` for that inline path.
    execute_via_task_submit: bool = session.config.getoption("--execute-via-task-submit")
    task_max_time: int = session.config.getoption("--task-max-time")
    task_queue_timeout: int = session.config.getoption("--task-queue-timeout")
    task_submit_device: str = (session.config.getoption("--task-submit-device") or "").strip()
    execute_batch_size: int = session.config.getoption("--execute-batch-size")
    execute_workers: int = session.config.getoption("--execute-workers")

    # Guard against a silently-wrong card. ``--task-submit-device="$DEVICE_RANGE"``
    # with an *unset* DEVICE_RANGE (e.g. the var didn't propagate to a de-dockered
    # runner) collapses to an empty string, which would make ``task-submit
    # --device ""`` fall back to auto-allocation — borrowing a host-free card the
    # runner may not own (→ halMemCtl EACCES). Fail loudly instead.
    if execute_via_task_submit and not task_submit_device:
        raise pytest.UsageError(
            "--task-submit-device is empty (an unset $DEVICE_RANGE on a de-dockered runner?). "
            "Pass 'auto' to borrow any free card, or a specific id/range (e.g. \"$DEVICE_RANGE\") "
            "to pin. Refusing to fall back to task-submit's default card silently."
        )

    max_workers: int | None = session.config.getoption("--precompile-workers")
    prepared_dir: Path | None = session.config.getoption("--prepared-cases")
    _maybe_install_worker_lease(session.config)
    if prepared_dir is not None and _configure_prepared_run(session.config, prepared_dir, seen):
        return
    # An undiscovered inline case still needs to go through the device queue
    # when task-submit was requested, even if no compile pool will run.
    if max_workers is None or not seen:
        if execute_via_task_submit:
            configure_inline_task_submit(
                task_max_time=task_max_time,
                task_queue_timeout=task_queue_timeout,
                task_submit_device=task_submit_device,
            )
        return

    dump_passes: bool = session.config.getoption("--dump-passes")
    codegen_only: bool = session.config.getoption("--codegen-only")
    enable_chip_swimlane: int = _resolve_swimlane_option(session.config)
    enable_dump_args: int = session.config.getoption("--dump-args")
    enable_pmu: int = session.config.getoption("--enable-pmu")
    enable_dep_gen: bool = session.config.getoption("--enable-dep-gen")
    enable_scope_stats: bool = session.config.getoption("--enable-scope-stats")
    analyze_auto_scopes_for_deps: bool = session.config.getoption("--analyze-auto-scopes-for-deps")

    cache_dir = _precompile_directory(session.config, prepared_dir, execute_via_task_submit)
    ready_batches = None
    if ready_items is not None and prepared_dir is not None:
        _write_prepared_collection_meta(cache_dir, session.items)
        if native_cards:
            (cache_dir / "native-items.json").write_text(json.dumps(isolated), encoding="utf-8")
        (cache_dir / "stream-items.json").write_text(
            json.dumps([item.nodeid for item in session.items]), encoding="utf-8"
        )
        ready_batches = ReadyBatches(
            cache_dir,
            session.config.getoption("--stream-batch-size"),
            ready_items,
            max_wait=session.config.getoption("--stream-max-wait"),
            native=bool(native_cards),
        )

    # Build the device pool from --device.  N parallel executes max.
    devices = _parse_device_option(session.config.getoption("--device"))
    device_pool: queue.Queue[int] = queue.Queue()
    for d in devices:
        device_pool.put(d)

    test_cases = list(seen.values())
    if prepared_dir is not None:
        execute_mode, device_info = "prepare-only", f"artifacts={cache_dir}"
    elif execute_via_task_submit:
        execute_mode, device_info = "task-submit", f"task_submit_device={task_submit_device}"
    else:
        execute_mode, device_info = "device-pool", f"devices={devices}"
    print(
        f"\n[PyPTO] Pipeline: {len(test_cases)} test case(s); "
        f"compile_workers={max_workers}, execute_mode={execute_mode}, {device_info}"
    )
    pypto_log_level = LogLevel[session.config.getoption("--pypto-log-level")]
    _set_thread_log_level(pypto_log_level)
    try:
        start_pipeline(
            test_cases=test_cases,
            cache_dir=cache_dir,
            session_platform=session_platform,
            dump_passes=dump_passes,
            codegen_only=codegen_only,
            pypto_log_level=pypto_log_level,
            compile_workers=max_workers,
            device_pool=device_pool,
            enable_chip_swimlane=enable_chip_swimlane,
            enable_dump_args=enable_dump_args,
            enable_pmu=enable_pmu,
            enable_dep_gen=enable_dep_gen,
            enable_scope_stats=enable_scope_stats,
            analyze_auto_scopes_for_deps=analyze_auto_scopes_for_deps,
            execute_mode=execute_mode,
            task_max_time=task_max_time,
            task_queue_timeout=task_queue_timeout,
            task_submit_device=task_submit_device,
            execute_batch_size=execute_batch_size,
            execute_workers=execute_workers,
            memory_planner=session_memory_planner,
            exec_runs=exec_runs,
            fork_mode=bool(_get_opt(session.config, "--forked", False)),
            xfail_only_keys=xfail_only_keys,
            ready_batches=ready_batches,
        )
        if execute_mode == "prepare-only" and ready_batches is None:
            _write_prepared_collection_meta(cache_dir, session.items)
    finally:
        _clear_thread_log_level()
    print("[PyPTO] Pipeline scheduled — pytest item loop starting\n")


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:  # noqa: ARG001
    """Tear down the pipeline and clean up temporary precompile directories."""
    worker_lease.shutdown_worker_lease()
    shutdown_pipeline()
    for d in _temp_precompile_dirs:
        shutil.rmtree(d, ignore_errors=True)
