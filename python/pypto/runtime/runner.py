# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
PyPTO runtime runner.

Provides :class:`RunConfig` — the settings that drive a run — and the
dispatch implementation that puts an already-compiled artifact directory
onto an Ascend NPU (or simulator). The supported way in is
:meth:`pypto.ir.CompiledProgram.from_dir`; the module-level
:func:`execute_compiled` is a deprecated wrapper over the same code.

Compilation is :func:`pypto.ir.compile`'s job; nothing here compiles for you.
:meth:`RunConfig.compile_kwargs` carries the compile-side settings across::

    import torch
    from pypto import ir
    from pypto.runtime import RunConfig

    config = RunConfig()
    compiled = ir.compile(MyProgram, **config.compile_kwargs())

    a = torch.full((128, 128), 2.0)
    b = torch.full((128, 128), 3.0)
    c = torch.zeros(128, 128)
    compiled(a, b, c, config=config)
"""

import argparse
import functools
import importlib.util
import inspect
import json
import operator
import shlex
import subprocess
import sys
import uuid
import warnings
import weakref
from collections.abc import Callable
from ctypes import _SimpleCData
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from pypto._cache_config import CacheConfig
from pypto._target import (
    ExecutionMode,
    _normalize_device_id,
    _parse_platform,
    _platform_string,
    _resolve_target,
    _warn_deprecated_platform,
)
from pypto.backend import BackendType
from pypto.ir.pass_manager import OptimizationStrategy, PassDumpLevel
from pypto.ir.utils import caller_warning_stacklevel
from pypto.pypto_core.passes import AutoSyncStrategy, DiagnosticCheckSet, DiagnosticPhase, MemoryPlanner

from . import _ring_config
from .device_tensor import DeviceTensor

if TYPE_CHECKING:
    # Imported under TYPE_CHECKING only: ``distributed_compiled_program`` already
    # imports from ``pypto.runtime`` (``device_tensor``), so importing it eagerly
    # here would risk a partially-initialised ``pypto.runtime`` package at import
    # time. The field is plumbed through to ``ir.compile()`` lazily anyway.
    from pypto.ir.distributed_compiled_program import DistributedConfig


def _load_golden_from_data_dir(out_dir: Path, output_names: set[str]) -> dict[str, torch.Tensor] | None:
    """Load pre-computed golden outputs from ``data/out/{name}.pt`` files.

    Returns ``None`` if the directory does not exist or any required file is
    missing, allowing the caller to fall back to live computation.
    """
    if not out_dir.is_dir():
        return None
    result: dict[str, torch.Tensor] = {}
    for name in output_names:
        pt_file = out_dir / f"{name}.pt"
        if not pt_file.exists():
            return None
        result[name] = torch.load(pt_file, weights_only=True)
    return result


# Artifact name from Simpler's Worker/Chip/Core naming migration (formerly
# ``l2_swimlane_records.json``).
_CHIP_SWIMLANE_RECORDS_NAME = "chip_swimlane_records.json"

# Chip-swimlane collection is *levelled*, not a toggle: each level is a real
# guard in the runtime collectors, so a lower level never records the data a
# higher one does (no post-processing recovers it).  Mirrors
# ``ChipSwimlaneLevel`` and the runtime harness's ``--enable-chip-swimlane``.
#
#   0 DISABLED      off
#   1 AICORE_TIMING AICore per-task start/end + task record buffer
#   2 AICPU_TIMING  + AICPU-stamped dispatch/finish (the [dispatch, start] gap)
#   3 SCHED_PHASES  + scheduler main-loop phases (``sched_overhead_analysis``)
#   4 ORCH_PHASES   + orchestrator phases
_SWIMLANE_MAX_LEVEL = 4
# What a bare ``True`` (or a bare CLI flag) requests.  Level 4 matches both the
# runtime harness's bare ``--enable-chip-swimlane`` and the ``CallConfig``
# nanobind setter, which already maps a Python ``True`` to 4.
_SWIMLANE_FULL_LEVEL = 4
# Shared by every ``--enable-l2-swimlane`` / ``--swimlane`` CLI so the ladder is
# described once. Callers that need extra prose concatenate onto this.
_SWIMLANE_CLI_HELP = (
    f"Chip swimlane collection level. Bare flag = {_SWIMLANE_FULL_LEVEL} (full); "
    "1=AICore timing, 2=+AICPU dispatch/finish, 3=+scheduler phases, "
    "4=+orchestrator phases; absent = 0 (off)."
)


_BACKEND_TYPE_DEPRECATION = (
    "RunConfig(backend_type=...) is deprecated when it contradicts platform: the legacy "
    "platform wins. Use backend_type with execution_mode and omit platform to select "
    "the architecture explicitly."
)


_SWIMLANE_ALIAS_DEPRECATION = (
    "RunConfig.enable_l2_swimlane is deprecated; use enable_chip_swimlane instead. "
    "Same values and semantics — Simpler renamed the L2 layer to 'chip', and the "
    "runtime artifact is chip_swimlane_records.json. The alias will be removed in "
    "a future release."
)


_DUMP_ARGS_MODES = {"off": 0, "partial": 1, "hybrid": 2, "full": 3}
_DUMP_ARGS_MAX_LEVEL = 3
_DUMP_ARGS_CLI_HELP = (
    "Per-task argument dump level. 0/off disables dumping (default), "
    "1/partial dumps tagged arguments (bare flag), 2/hybrid adds metadata for every task argument, "
    "and 3/full dumps all task inputs and outputs."
)


def _normalize_calendar_pgo_mode(value: object) -> int:
    """Match Simpler's CallConfig without importing the optional runtime at construction."""
    modes = {"default": 0, "graph_only": 1, "disabled": 2}
    if isinstance(value, str):
        if value in modes:
            return modes[value]
    elif isinstance(value, int) and not isinstance(value, bool):
        if value in modes.values():
            return int(value)
    else:
        raise TypeError(f"calendar_pgo_mode must be a mode name or integer, got {value!r}")
    raise ValueError(f"calendar_pgo_mode must be default/0, graph_only/1 or disabled/2, got {value!r}")


def _normalize_dump_args_level(value: int | bool | str, *, source: str = "enable_dump_args") -> int:
    """Return the Simpler dump level for a Python configuration value."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        if 0 <= value <= _DUMP_ARGS_MAX_LEVEL:
            return int(value)
    elif isinstance(value, str):  # pyright: ignore[reportUnnecessaryIsInstance]  # Validate untyped callers.
        level = _DUMP_ARGS_MODES.get(value.strip().lower())
        if level is not None:
            return level
    else:
        raise TypeError(f"{source} must be an int, bool, or str, got {type(value).__name__}")
    raise ValueError(f"{source} must be 0/1/2/3 or off/partial/hybrid/full, got {value!r}")


def _parse_dump_args_cli(value: str) -> int:  # pyright: ignore[reportUnusedFunction]
    """Accept numeric levels as strings at CLI entry points."""
    token = value.strip()
    try:
        return _normalize_dump_args_level(int(token) if token in ("0", "1", "2", "3") else token)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _normalize_swimlane_level(value: int | bool, source: str) -> int:
    """Normalize a chip-swimlane request to an explicit collection level.

    ``bool`` is accepted for source compatibility: ``True`` requests full
    collection (level :data:`_SWIMLANE_FULL_LEVEL`), matching the runtime's
    bare ``--enable-chip-swimlane`` and its ``CallConfig`` setter; ``False`` is
    off.  Normalizing here (rather than deferring to the ``CallConfig`` setter)
    keeps the level readable from Python and lets the harness round-trip it
    through the ``--enable-l2-swimlane`` CLI without flattening it.

    Args:
        value: Requested level (``0``-``4``) or ``bool``.
        source: Name of the option being normalized, used in error messages.

    Returns:
        The collection level as an ``int`` in ``[0, _SWIMLANE_MAX_LEVEL]``.

    Raises:
        TypeError: If *value* is neither ``bool`` nor ``int``.
        ValueError: If *value* is an out-of-range level.
    """
    if isinstance(value, bool):
        return _SWIMLANE_FULL_LEVEL if value else 0
    if type(value) is not int:
        raise TypeError(
            f"{source} must be an int collection level (0-{_SWIMLANE_MAX_LEVEL}) or a bool, "
            f"got {type(value).__name__}"
        )
    if not 0 <= value <= _SWIMLANE_MAX_LEVEL:
        raise ValueError(
            f"{source} must be a collection level in [0, {_SWIMLANE_MAX_LEVEL}] "
            f"(0=off, 1=AICore timing, 2=+dispatch/finish, 3=+sched phases, "
            f"4=+orch phases), got {value}"
        )
    return value


@dataclass(kw_only=True)
class RunConfig:
    """Configuration for compiling and dispatching a program.

    Carries both halves: :meth:`compile_kwargs` extracts the compile-side
    fields for :func:`pypto.ir.compile`, and the rest is read at dispatch by
    :meth:`~pypto.ir.CompiledProgram.__call__` / :meth:`Worker.run`.

    When passed to :meth:`pypto.jit.decorator.JITFunction.lower`, only
    ``platform``, ``strategy``, diagnostics, dependency analysis, and
    ``memory_planner`` affect pass execution. The compilation target also constrains
    ``sync_strategy`` during lowering. Runtime and artifact fields such
    as ``device_id``, ``dump_passes``, ``dump_ptoas_passes``,
    ``save_kernels_dir``, and ``compile_profiling`` are ignored; ``lower()``
    does not execute or write compilation artifacts.

    Attributes:
        cache_config: Complete per-call persistent-cache policy. None uses process or environment defaults.
        arch: Target architecture, as the codegen backend that names it —
            ``BackendType.Ascend910`` (a2a3) or ``BackendType.Ascend950`` (a5).
        execution_mode: :class:`ExecutionMode.SIM` or ``ONBOARD``.
        platform: **Not a field** — the wire spelling of the two axes above
            (``"a2a3sim"`` / ``"a2a3"`` / ``"a5sim"`` / ``"a5"``), derived on
            read. Deprecated as a constructor keyword; use backend_type and execution_mode.
        device_id: Hardware device index (ignored for simulator).
        backend_type: Preferred constructor keyword for the architecture.
            Stored in the compatibility ``arch`` field and readable as a property.
            A legacy ``platform`` still wins if both are supplied; a conflicting
            backend emits the existing deprecation warning.
        rtol: Relative tolerance for result comparison.
        atol: Absolute tolerance for result comparison.
        strategy: PyPTO optimisation strategy applied during compilation.
        dump_passes: Per-pass IR dump control. A :class:`~pypto.ir.PassDumpLevel`
            (``NONE`` / ``CONCISE`` / ``EXPLICIT``) or a ``bool``
            (``True`` -> ``CONCISE``, ``False`` -> ``NONE``). ``EXPLICIT`` resolves
            implicit tile layouts and distributed window buffers in the dump.
        allow_reg_spill: Allow A5 RegScope VF helpers to use spill storage. Defaults to False.
        dump_ptoas_passes: If ``True``, dump full-module intermediate IR after
            every ptoas pass under
            ``<output_dir>/ptoas_passes/<codegen-unit>/``. Has no effect when
            ptoas is unavailable and compilation stops at raw ``.pto`` output.
        save_kernels: If ``True``, retain generated artefacts after execution.
            When ``False`` (default), a temporary directory is used and cleaned up.
        save_kernels_dir: Directory to save generated artefacts when *save_kernels*
            is ``True``.  If ``None``, a fresh directory
            ``<base>/<program_name>_<YYYYmmdd_HHMMSS>_<random>`` is created per
            call, where ``<base>`` is ``PYPTO_PROG_BUILD_DIR`` if set (and
            non-empty), else ``build_output``.
        codegen_only: If ``True``, stop after code generation without executing
            on device.  Useful for validating compilation output.
        enable_chip_swimlane: Chip swimlane collection **level** — per-task
            timing records written into
            ``<work_dir>/dfx_outputs/chip_swimlane_records.json``. Mirrors the
            runtime harness's ``--enable-chip-swimlane PERF_LEVEL``; each level
            is a real guard in the runtime collectors, so a lower level never
            stamps the data a higher one does and no post-processing recovers
            it:

            * ``0`` / ``False`` — off.
            * ``1`` — AICore per-task start / end plus the task record buffer.
            * ``2`` — ``1`` plus AICPU-stamped dispatch / finish, which is what
              makes the ``[dispatch, start]`` pickup gap readable.
            * ``3`` — ``2`` plus scheduler main-loop phase records, required by
              ``python -m simpler_setup.tools.sched_overhead_analysis`` and by
              the PyPTO Toolkit plugin's Scheduler View.
            * ``4`` / ``True`` — ``3`` plus orchestrator phase records (the
              Toolkit plugin's AICPU Orchestrator view). ``True`` requests this
              full level, matching the runtime harness's bare
              ``--enable-chip-swimlane``.

            The former spelling ``enable_l2_swimlane`` still works (constructor
            keyword and attribute) but emits a ``DeprecationWarning``.

            On onboard platforms, ``swimlane_converter`` then produces
            ``merged_swimlane_*.json`` alongside the records. Because the converter joins
            the timing against a task graph that only ``deps.json`` carries,
            enabling this on an onboard platform runs the workload **twice**: a
            first dep_gen pass captures ``deps.json``, then a clean swimlane pass
            runs with dep_gen off because collection perturbs timing. L2 runs
            the graph pass in a subprocess so its device/SVM state is fully
            reclaimed before the timing pass (a failed capture is logged, not
            fatal). L3 one-shot uses separate Worker lifecycles; a prepared L3
            worker uses two ``Worker.run()`` fences and keeps resident handles
            alive. Both L3 passes execute the program without restoring mutable
            arguments between them. Simulator platforms (``*sim``) stay single-pass
            and only emit ``chip_swimlane_records.json`` — the merged swimlane file
            is intentionally skipped because the simulator does not yet ship the
            task metadata the converter needs. Mirrors runtime's
            ``CallConfig.enable_chip_swimlane`` field.
        enable_dump_args: Per-task argument dump **level** written into
            ``<work_dir>/dfx_outputs/args_dump/``. Inspect with
            ``python -m simpler_setup.tools.dump_viewer``. Mirrors
            ``--dump-args``:

            * ``0`` / ``"off"`` / ``False`` disables dumping.
            * ``1`` / ``"partial"`` / ``True`` dumps only the tensors marked via the
              DSL marker ``pl.dump_tag(t)`` (or ``pl.submit(..., dumps=[...])``).
            * ``2`` / ``"hybrid"`` records metadata for every task argument and dumps tagged tensor payloads.
            * ``3`` / ``"full"`` dumps every task's tensor inputs and outputs.

            Full dump on a large workload can saturate the host-side dump
            collector (~42 MB/s drain rate) and get the AICPU killed by a STARS
            op-execute timeout — prefer partial (level ``1``) plus
            ``pl.dump_tag(t)`` to limit dump to specific tensors
            (simpler#844 selective tensor dump).
        enable_pmu: AICore PMU event type. ``0`` disables collection;
            ``>0`` enables and selects the event (``2`` = PIPE_UTILIZATION,
            ``4`` = MEMORY — see ``runtime/docs/dfx/pmu-profiling.md``).
            Output: ``<work_dir>/dfx_outputs/pmu.csv``. Mirrors
            ``--enable-pmu N``.
        enable_dep_gen: Capture simpler dependency edges into
            ``<work_dir>/dfx_outputs/deps.json``. Render to HTML on demand via
            ``python -m simpler_setup.tools.deps_viewer <deps.json> --format
            html`` (the CLI defaults to text output). Mirrors
            ``--enable-dep-gen``.
        enable_scope_stats: Capture per-scope heap / task_window / tensormap
            ring-fill peaks into
            ``<work_dir>/dfx_outputs/scope_stats/scope_stats.jsonl``. Render to
            HTML on demand via ``runtime/tools/scope_stats_plot.py``. Mirrors
            ``--enable-scope-stats``.
        compile_profiling: If ``True``, enable compile profiling that records
            per-stage wall-clock timings (parse, passes, codegen).
            Results are written to ``report/pipeline_profile.{txt,json}`` in
            the output directory.
        diagnostic_phase: Override the diagnostic phase gate for compilation.
            ``None`` uses the default (``PrePipeline``, or ``PYPTO_WARNING_LEVEL``
            env var). Setting to ``None`` silences warnings AND performance hints;
            finer-grained control uses ``disabled_diagnostics``.
        disabled_diagnostics: Set of diagnostic checks to disable during
            compilation (covers warnings and perf hints). ``None`` uses the
            default (``UnusedControlFlowResult`` disabled, perf hints enabled).
        golden_data_dir: Target directory for ``.pt`` data files.  When set,
            the generated ``golden.py`` always loads tensors from this path.
            If the directory already contains all required ``.pt`` files they
            are reused; otherwise the directory is created and data is generated
            there.  Use a path from a previous run
            (e.g. ``build_output/<name>_<ts>_<random>/data``) to reuse existing golden
            data, or specify a new path to persist data to a fixed location.
        aicpu_thread_num: Deprecated. Simpler selects the AICPU thread count
            automatically. Nonzero values are ignored with a deprecation warning.
        calendar_pgo_mode: A5 HBG Calendar training on a cache miss.
            ``"default"`` (0) trains both outer and Graph plans, ``"graph_only"``
            (1) trains Graph plans only, and ``"disabled"`` (2) trains neither.
            All modes reuse cached plans and cache static plans for untrained
            scopes. Other runtimes ignore the mode.
        ring_task_window: Worker capacity in in-flight task slots. A scalar
            broadcasts to all four scope-depth rings. A list or tuple sets each
            ring separately. Each size must be a power of two in ``[4, INT32_MAX]``.
            A zero entry selects the runtime default for that ring.
        ring_heap: Worker output heap in bytes per ring. Each size must be
            a multiple of 1024 in ``[1024, UINT64_MAX]``. Accepts the same
            scalar or four-entry form as ``ring_task_window``.
        ring_dep_pool: Worker dependency-edge capacity per ring in
            ``[4, INT32_MAX]``. Accepts the same forms as ``ring_task_window``.
            Set ring sizes when creating a worker or on a one-shot call.
            Later calls can omit them or repeat the same sizes.
        distributed_config: Optional L3 distributed-execution config, consumed
            only on the ``@pl.jit`` path. When set, it is forwarded to
            ``ir.compile()`` (via :meth:`RunConfig.compile_kwargs`)
            so a HOST-level ``@pl.jit.host`` kernel compiles to a
            :class:`~pypto.ir.distributed_compiled_program.DistributedCompiledProgram`
            and dispatches per-rank. ``None`` (default) compiles a regular
            single-chip :class:`~pypto.ir.compiled_program.CompiledProgram`.
            :meth:`compile_kwargs` forwards it too, so a ``@pl.program``
            compiled via ``ir.compile(prog, **config.compile_kwargs())`` picks
            up the same distributed target.
        analyze_auto_scopes_for_deps: If ``True``, enable compiler-derived task
            dependency analysis for AUTO runtime scopes during compilation.
            Defaults to ``False`` so existing runs keep using TensorMap fallback
            unless this behavior is explicitly requested.
        sync_strategy: PTOAS auto synchronization policy. None inherits PassContext
            or defaults to EVENT. BUFID requires Ascend950 (A5).
        memory_planner: Who plans on-chip buffer memory —
            :attr:`~pypto.pypto_core.passes.MemoryPlanner.PYPTO` (PyPTO runs
            ``MemoryReuse`` + ``AllocateMemoryAddr`` and bakes physical
            addresses), ``DSA_RP`` (PyPTO runs its in-tree
            capacity-constrained DSA-RP planner), or ``PTOAS`` (the PyPTO
            allocation passes are skipped and ptoas ``PlanMemory`` owns reuse
            and addressing). ``None`` (default) defers to the active
            ``PassContext``, or to ``PYPTO`` when none is active.
            Forwarded to ``ir.compile()``, which rejects it when a
            ``PassContext`` is already active — set it on that context instead.
        enable_software_pipeline: Use explicit prefetch and rotating slots for
            eligible pipeline loops. ``None`` inherits the active ``PassContext``
            or defaults to ``False``. Requires ``PYPTO`` memory planning. Set it
            on the context when a ``PassContext`` is already active.
    """

    __test__ = False  # Not a pytest test class

    arch: BackendType = field(default_factory=lambda: BackendType.Ascend910)
    execution_mode: ExecutionMode = ExecutionMode.SIM
    device_id: int = 0
    rtol: float = 1e-5
    atol: float = 1e-5
    strategy: OptimizationStrategy = field(default_factory=lambda: OptimizationStrategy.Default)
    dump_passes: bool | PassDumpLevel = False
    save_kernels: bool = False
    save_kernels_dir: str | None = None
    codegen_only: bool = False
    # 0=off, 1=AICore timing, 2=+dispatch/finish, 3=+sched phases, 4=+orch
    # phases. ``True`` normalizes to 4 (full), ``False`` to 0. The former
    # spelling ``enable_l2_swimlane`` is still accepted; see the deprecation
    # shim installed just below the class.
    enable_chip_swimlane: int | bool = 0
    enable_dump_args: int | bool | str = 0  # 0/off, 1/partial, 2/hybrid, 3/full
    enable_pmu: int = 0
    enable_dep_gen: bool = False
    enable_scope_stats: bool = False
    compile_profiling: bool = False
    diagnostic_phase: DiagnosticPhase | None = None
    disabled_diagnostics: DiagnosticCheckSet | None = None
    golden_data_dir: str | None = None
    aicpu_thread_num: int | None = None
    calendar_pgo_mode: int | str = 0
    # Each accepts a scalar (broadcast to all scope-depth rings) or a list/tuple
    # of exactly ``_ring_config.RING_DEPTH`` ints sizing rings 0..3 independently; a 0 entry
    # leaves that ring at its runtime default. A tuple is normalized to
    # a list during validation.
    ring_task_window: int | list[int] | tuple[int, ...] | None = None
    ring_heap: int | list[int] | tuple[int, ...] | None = None
    ring_dep_pool: int | list[int] | tuple[int, ...] | None = None
    cache_config: CacheConfig | None = None
    distributed_config: "DistributedConfig | None" = None
    analyze_auto_scopes_for_deps: bool = False
    memory_planner: MemoryPlanner | None = None
    sync_strategy: AutoSyncStrategy | None = None
    dump_ptoas_passes: bool = False
    enable_software_pipeline: bool | None = None
    allow_reg_spill: bool = False

    if TYPE_CHECKING:
        # The runtime ``__init__`` wrapper installed at the bottom of this
        # module also accepts ``platform=`` — the wire spelling that sets
        # both axes — and the deprecated keywords. Pyright synthesizes the
        # constructor from the dataclass fields, which lists neither, so
        # every ``RunConfig(platform="a2a3sim")`` call (the spelling the
        # docstring and ``__signature__`` advertise) reads as a static error.
        # Declare the extended surface here. The field list mirrors the
        # dataclass body above and must stay in sync: a field added there
        # without a line here fails every static call site of it, so drift
        # fails loud instead of silent. The backend_type constructor alias is
        # supported alongside arch. The deprecated enable_l2_swimlane keyword
        # is deliberately absent — accepted for compatibility, not offered.
        def __init__(  # noqa: PLR0913 — mirrors the dataclass surface
            self,
            *,
            arch: BackendType = ...,
            backend_type: BackendType = ...,
            execution_mode: ExecutionMode = ...,
            platform: str | None = ...,
            device_id: int = ...,
            rtol: float = ...,
            atol: float = ...,
            strategy: OptimizationStrategy = ...,
            dump_passes: bool | PassDumpLevel = ...,
            save_kernels: bool = ...,
            save_kernels_dir: str | None = ...,
            codegen_only: bool = ...,
            enable_chip_swimlane: int | bool = ...,
            enable_dump_args: int | bool | str = ...,
            enable_pmu: int = ...,
            enable_dep_gen: bool = ...,
            enable_scope_stats: bool = ...,
            compile_profiling: bool = ...,
            diagnostic_phase: DiagnosticPhase | None = ...,
            disabled_diagnostics: DiagnosticCheckSet | None = ...,
            golden_data_dir: str | None = ...,
            aicpu_thread_num: int | None = ...,
            calendar_pgo_mode: int | str = ...,
            ring_task_window: int | list[int] | tuple[int, ...] | None = ...,
            ring_heap: int | list[int] | tuple[int, ...] | None = ...,
            ring_dep_pool: int | list[int] | tuple[int, ...] | None = ...,
            cache_config: CacheConfig | None = ...,
            distributed_config: "DistributedConfig | None" = ...,
            analyze_auto_scopes_for_deps: bool = ...,
            memory_planner: MemoryPlanner | None = ...,
            sync_strategy: AutoSyncStrategy | None = ...,
            dump_ptoas_passes: bool = ...,
            enable_software_pipeline: bool | None = ...,
            allow_reg_spill: bool = ...,
        ) -> None: ...

    def __post_init__(self) -> None:
        if type(self.allow_reg_spill) is not bool:
            raise TypeError("RunConfig.allow_reg_spill must be a bool")
        # The two axes replace what used to be a membership test on the packed
        # platform string. They make a *disagreeing* platform unrepresentable,
        # but not a nonsensical one: ``execution_mode="sim"`` is not
        # ``ExecutionMode.SIM``, and silently reading it as ONBOARD would turn a
        # simulator request into a hardware run. Reject it here, where the value
        # is still attached to the name the caller typed.
        if type(self.arch) is not BackendType:
            raise TypeError(
                f"RunConfig.arch must be a BackendType, got {type(self.arch).__name__} "
                f"({self.arch!r}). Pass BackendType.Ascend910 / Ascend950, or use "
                f"platform='a2a3sim' to set both axes from the wire spelling."
            )
        if type(self.execution_mode) is not ExecutionMode:
            raise TypeError(
                f"RunConfig.execution_mode must be an ExecutionMode, got "
                f"{type(self.execution_mode).__name__} ({self.execution_mode!r}). Pass "
                f"ExecutionMode.SIM / ONBOARD, or use platform='a2a3sim' to set both axes."
            )

        # Chip swimlane is levelled; normalize ``bool``/int to an explicit
        # level before ``any_dfx_enabled()`` and the CLI round-trip read it.
        self.enable_chip_swimlane = _normalize_swimlane_level(
            self.enable_chip_swimlane, "enable_chip_swimlane"
        )

        self.device_id = _normalize_device_id(self.device_id)
        self.enable_dump_args = _normalize_dump_args_level(self.enable_dump_args)
        self.calendar_pgo_mode = _normalize_calendar_pgo_mode(self.calendar_pgo_mode)

        # Any DFX flag requires kernel artefacts to be retained so the
        # ``<work_dir>/dfx_outputs/`` directory survives the run.
        if self.any_dfx_enabled() and not self.save_kernels:
            self.save_kernels = True

        # Validate ring-sizing overrides early so callers get a clear error here
        # rather than a deep failure inside the runtime's RuntimeEnv::validate().
        self._validate_ring_overrides()

    def _validate_ring_overrides(self) -> None:
        """Validate worker ring capacities (scalar or per-ring list).

        Mirrors the constraints enforced by the runtime's
        ``RuntimeEnv::validate()``. ``None`` means "unset" and is always allowed
        (the runtime falls back to its own default).

        A scalar is broadcast to every ring. A list sizes each scope-depth ring
        independently and must have exactly ``_ring_config.RING_DEPTH`` entries; a ``0``
        list-entry leaves that ring at its runtime default — the same
        fall-through the runtime allows. Scalars do not accept ``0`` (use
        ``None`` to leave the whole field unset).
        """

        def _is_int(v: object) -> bool:
            # bool is an int subtype; reject it so True/False can't masquerade
            # as a ring size. Guards the pow2 bitwise ops below from TypeError
            # on floats and keeps the failure a clear ValueError.
            return isinstance(v, int) and not isinstance(v, bool)

        def _is_pow2(v: int) -> bool:
            return v > 0 and (v & (v - 1)) == 0

        # (field, human-readable constraint, scalar predicate). A scalar is
        # validated directly; a list/tuple must have exactly ``_ring_config.RING_DEPTH``
        # entries and every entry obeys the predicate (a ``0`` entry is the
        # runtime's "leave this ring at its default" sentinel).
        specs: tuple[tuple[str, str, Callable[[Any], bool]], ...] = (
            (
                "ring_task_window",
                "be a power of 2 >= 4 and <= INT32_MAX",
                lambda v: _is_int(v) and _is_pow2(v) and 4 <= v <= 2**31 - 1,
            ),
            (
                "ring_heap",
                "be a multiple of 1024 in [1024, UINT64_MAX] (bytes per ring)",
                lambda v: _is_int(v) and 1024 <= v <= 2**64 - 1 and v % 1024 == 0,
            ),
            ("ring_dep_pool", "be in [4, INT32_MAX]", lambda v: _is_int(v) and 4 <= v <= 2**31 - 1),
        )
        for name, phrase, ok in specs:
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                value = cast("list[Any]", list(value))  # normalize tuple -> list for downstream use
                if len(value) != _ring_config.RING_DEPTH:
                    raise ValueError(
                        f"{name} must have exactly {_ring_config.RING_DEPTH} entries "
                        f"(one per scope-depth ring), got {len(value)}"
                    )
                for v in value:
                    # Reject non-ints (incl. bool) before the 0 sentinel check so
                    # ``False`` can't masquerade as "leave at default".
                    if not _is_int(v) or (v != 0 and not ok(v)):
                        raise ValueError(f"{name} entries must {phrase} (or 0 to keep default), got {v!r}")
                setattr(self, name, value)
            elif not ok(value):
                raise ValueError(f"{name} must {phrase}, got {value!r}")

    def any_dfx_enabled(self) -> bool:
        """Return ``True`` when at least one DFX flag is enabled.

        DFX (Design For X) covers the five runtime diagnostic sub-features
        carried on :class:`~simpler.task_interface.CallConfig`:
        chip swimlane, argument dump, PMU, dep_gen and scope_stats. They are
        independent toggles that share an output directory.
        """
        return self.dfx_options().any()

    def compile_kwargs(self) -> dict[str, Any]:
        """Return the compile-side fields as ``ir.compile()`` keyword arguments.

        A :class:`RunConfig` carries both compile-time and dispatch-time
        settings. This method extracts the compile-time half so a caller can
        drive the two phases separately without restating the mapping::

            compiled = ir.compile(program, **config.compile_kwargs())
            compiled(*tensors, config=config)

        It is the only mapping onto ``ir.compile``'s parameters: the ``@pl.jit``
        path calls it too, so a knob added here reaches both. (``lower()`` keeps
        its own narrower mapping — it stops before codegen and targets the pass
        pipeline rather than ``ir.compile``.)

        Dispatch-only fields (``device_id``, the DFX toggles, the ring-sizing
        overrides) are not compile inputs and are consumed by
        :meth:`~pypto.ir.CompiledProgram.__call__` instead. ``rtol`` / ``atol``
        and ``golden_data_dir`` reach neither phase: only the system-test
        harness reads them, to compare a dispatch against its golden.

        ``output_dir``, ``distributed_config``, ``memory_planner``, ``sync_strategy``,
        and ``enable_software_pipeline`` are
        forwarded only when set, so an unset value defers to ``ir.compile()``'s
        own default. That matters for ``memory_planner`` in particular:
        ``ir.compile()`` rejects an explicit planner while a ``PassContext`` is
        active, and an unset value must defer to that context.

        Returns:
            Keyword arguments accepted by :func:`pypto.ir.compile`.
        """
        return self.compile_options().as_compile_kwargs()

    def compile_options(self) -> "CompileOptions":
        """Return the compile-side half as a :class:`CompileOptions`.

        The field renames are the compiler's own vocabulary:
        ``save_kernels_dir`` is ``ir.compile``'s ``output_dir`` and
        ``compile_profiling`` is its ``profiling``.
        """
        return CompileOptions(
            backend_type=self.backend_type,
            execution_mode=self.execution_mode,
            strategy=self.strategy,
            dump_passes=self.dump_passes,
            dump_ptoas_passes=self.dump_ptoas_passes,
            profiling=self.compile_profiling,
            diagnostic_phase=self.diagnostic_phase,
            disabled_diagnostics=self.disabled_diagnostics,
            analyze_auto_scopes_for_deps=self.analyze_auto_scopes_for_deps,
            output_dir=self.save_kernels_dir,
            memory_planner=self.memory_planner,
            enable_software_pipeline=self.enable_software_pipeline,
            allow_reg_spill=self.allow_reg_spill,
            sync_strategy=self.sync_strategy,
            distributed_config=self.distributed_config,
        )

    def run_options(self) -> "RunOptions":
        """Return the dispatch-side half as a :class:`RunOptions`."""
        return RunOptions(
            platform=self.platform,
            device_id=self.device_id,
            aicpu_thread_num=self.aicpu_thread_num,
            calendar_pgo_mode=self.calendar_pgo_mode,
            ring_task_window=self.ring_task_window,
            ring_heap=self.ring_heap,
            ring_dep_pool=self.ring_dep_pool,
            dfx=self.dfx_options(),
        )

    def dfx_options(self) -> "DfxOptions":
        """Return the diagnostic toggles as a :class:`DfxOptions`.

        Shorthand for ``run_options().dfx`` — the runtime asks for the
        diagnostics alone far more often than for the whole dispatch half.
        """
        return DfxOptions(
            enable_chip_swimlane=self.enable_chip_swimlane,
            enable_dump_args=self.enable_dump_args,
            enable_pmu=self.enable_pmu,
            enable_dep_gen=self.enable_dep_gen,
            enable_scope_stats=self.enable_scope_stats,
        )

    @property
    def platform(self) -> str:
        """The wire spelling of :attr:`arch` + :attr:`execution_mode`.

        Derived, never stored. It is what the simpler ``Worker``, the artifact
        sidecars and ``--platform`` all take, so it stays a plain ``str`` — but
        it is a serialization of the two axes rather than a field anything can
        set out of step with them.
        """
        return _platform_string(self.arch, self.execution_mode)

    @property
    def backend_type(self) -> BackendType:
        """The codegen backend, which is :attr:`arch` under the compiler's name.

        Use backend_type at construction. The arch storage field and alias
        remain during the downstream migration.
        """
        return self.arch

    @property
    def enable_l2_swimlane(self) -> int:
        """Deprecated alias for :attr:`enable_chip_swimlane`.

        Reading is intentionally silent: ``dataclasses.replace()`` and existing
        callers go through here, and warning on every read would make
        ``replace(cfg, ...)`` noisy without pointing at a name the caller chose.
        Assigning, and the constructor keyword, do warn.
        """
        return self.enable_chip_swimlane

    @enable_l2_swimlane.setter
    def enable_l2_swimlane(self, value: int | bool) -> None:
        warnings.warn(_SWIMLANE_ALIAS_DEPRECATION, DeprecationWarning, stacklevel=2)
        self.enable_chip_swimlane = _normalize_swimlane_level(value, "enable_l2_swimlane")


# ---------------------------------------------------------------------------
# Deprecated constructor keywords: ``enable_l2_swimlane`` and ``backend_type``
# ---------------------------------------------------------------------------
# Simpler's Worker/Chip/Core naming migration renamed the L2 layer to "chip"
# (``L2Swimlane*`` -> ``ChipSwimlane*``, ``l2_swimlane_records.json`` ->
# ``chip_swimlane_records.json``). ``RunConfig`` follows that contract, but the
# old spelling stays usable for one release.
#
# The alias is deliberately **not** a dataclass field. ``dataclasses.replace()``
# re-supplies every field from the existing instance, so an alias field (or an
# ``InitVar``) would arrive alongside the canonical one on every ``replace``
# call and there is no way to tell "the caller typed the old name" from "replace
# echoed the old value back". That ambiguity resolves either into spurious
# warnings or — worse — into ``replace(cfg, enable_chip_swimlane=N)`` being
# silently overridden by the stale alias. Keeping the alias off the field list
# leaves ``replace``, ``fields()``, ``asdict()`` and ``repr()`` clean, and routes
# the old name through an ``__init__`` wrapper plus a property instead.
#
# ``backend_type`` remains a constructor alias over arch during migration.
# This retains dataclass field/reflection compatibility and lets platform-based
# replace() keep overriding both axes without replaying a conflicting alias.

_RUN_CONFIG_INIT = RunConfig.__init__


@functools.wraps(_RUN_CONFIG_INIT)
def _run_config_init(self: RunConfig, *args: Any, **kwargs: Any) -> None:
    """``RunConfig.__init__`` that also accepts ``platform=`` and the deprecated keywords."""
    has_platform = "platform" in kwargs
    if has_platform:
        _warn_deprecated_platform("RunConfig")
        # ``platform=`` is the wire spelling of the two axes, and setting it
        # sets both. It deliberately wins over an ``arch=`` / ``execution_mode=``
        # in the same call rather than reporting a conflict -- the class is
        # ``kw_only`` so an axis can only arrive as a keyword, and this rewrite
        # therefore reaches every spelling of it: ``replace(cfg,
        # platform=...)`` re-supplies both axes from the existing instance, and
        # nothing can tell that echo from a caller who typed a contradicting
        # value -- the same ambiguity documented for the deprecated keywords
        # below. Rejecting the pair would break every ``replace`` by platform.
        kwargs["arch"], kwargs["execution_mode"] = _parse_platform(kwargs.pop("platform"))

    if "backend_type" in kwargs:
        supplied = kwargs.pop("backend_type")
        if supplied is not None:
            if has_platform:
                if supplied != kwargs["arch"]:
                    warnings.warn(_BACKEND_TYPE_DEPRECATION, DeprecationWarning, stacklevel=2)
            else:
                # Also handles replace(cfg, backend_type=...): the old arch
                # field is echoed by dataclasses, so the explicit alias wins.
                kwargs["arch"] = supplied

    alias = kwargs.pop("enable_l2_swimlane", None)
    if alias is not None:
        warnings.warn(_SWIMLANE_ALIAS_DEPRECATION, DeprecationWarning, stacklevel=2)
        if "enable_chip_swimlane" in kwargs:
            raise ValueError(
                "RunConfig received both enable_chip_swimlane and the deprecated "
                "enable_l2_swimlane; pass only enable_chip_swimlane."
            )
        kwargs["enable_chip_swimlane"] = alias
    _RUN_CONFIG_INIT(self, *args, **kwargs)


RunConfig.__init__ = _run_config_init

# ``functools.wraps`` copies the dataclass-generated signature, which lists the
# two axes but not the ``platform=`` spelling the wrapper accepts -- so
# ``inspect.signature(RunConfig)``, and every doc tool and IDE reading it, would
# report accepted keywords as unsupported. Advertise the preferred backend_type
# spelling and the legacy platform spelling; the DFX alias stays hidden.
_RUN_CONFIG_SIGNATURE = inspect.signature(_RUN_CONFIG_INIT)
RunConfig.__signature__ = _RUN_CONFIG_SIGNATURE.replace(  # type: ignore[attr-defined]
    parameters=[
        *(p for name, p in _RUN_CONFIG_SIGNATURE.parameters.items() if name != "self"),
        inspect.Parameter(
            "backend_type",
            inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation="BackendType | None",
        ),
        inspect.Parameter(
            "platform",
            inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation="str | None",
        ),
    ]
)


@dataclass
class RunResult:
    """Result of a program run or harness test execution.

    Attributes:
        passed: ``True`` if the program executed and results matched the golden
            reference within the configured tolerances.
        test_name: Optional test case name.  Set by the harness when running
            a named test case; ``None`` outside the harness.
        error: Human-readable error message when ``passed`` is ``False``.
        execution_time: Python wall-clock time in seconds for the full run
            (compile + execute + validate). This mixes host-side compile/golden
            overhead with the actual dispatch, so it cannot isolate device time
            — read per-run device/host timing from the runtime's ``[STRACE]``
            log markers (simpler PR #1177) instead.
    """

    __test__ = False  # Not a pytest test class

    passed: bool
    test_name: str | None = None
    error: str | None = None
    execution_time: float | None = None
    profile: dict[str, Any] | None = None

    def __str__(self) -> str:
        time_str = f" ({self.execution_time:.2f}s)" if self.execution_time else ""
        if self.passed:
            prefix = f"PASS: {self.test_name}" if self.test_name else "PASS"
            return prefix + time_str
        if self.test_name:
            msg = f"FAIL: {self.test_name}"
            if self.error:
                msg += f" - {self.error}"
        else:
            msg = "FAIL"
            if self.error:
                msg += f": {self.error}"
        return msg + time_str


# ---------------------------------------------------------------------------
# Option objects
#
# The three concerns :class:`RunConfig` aggregates, each as a value of its own:
# what compilation reads, what a dispatch reads, and which diagnostics a
# dispatch collects. ``RunConfig`` keeps every field and every caller — these
# are the vocabulary underneath it, and what code that only needs one half
# should take. See ``docs/en/dev/08-entry-points.md``.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DfxOptions:
    """Bundle of runtime DFX toggles passed through the execute pipeline.

    Each field maps to a ``CallConfig`` member on the runtime side. The public
    ``enable_chip_swimlane`` field carries a collection level (see
    :func:`_normalize_swimlane_level`). ``any()`` answers whether the runtime
    needs an ``output_prefix``.
    """

    # Collection level (0=off .. 4=full); ``__post_init__`` normalizes a bool.
    enable_chip_swimlane: int | bool = 0
    enable_dump_args: int | bool | str = 0  # 0/off, 1/partial, 2/hybrid, 3/full
    enable_pmu: int = 0
    enable_dep_gen: bool = False
    enable_scope_stats: bool = False

    def __post_init__(self) -> None:
        # Frozen dataclass: normalize in place so a ``bool`` handed to the
        # constructor (or to ``dataclasses.replace``) becomes the same explicit
        # level ``RunConfig`` produces. ``_dfx_to_cli`` stringifies this field.
        object.__setattr__(
            self,
            "enable_chip_swimlane",
            _normalize_swimlane_level(self.enable_chip_swimlane, "enable_chip_swimlane"),
        )

        object.__setattr__(self, "enable_dump_args", _normalize_dump_args_level(self.enable_dump_args))

    def any(self) -> bool:
        return (
            self.enable_chip_swimlane > 0
            or bool(self.enable_dump_args)
            or self.enable_pmu > 0
            or self.enable_dep_gen
            or self.enable_scope_stats
        )


@dataclass(frozen=True)
class RunOptions:
    """What a dispatch reads: where it runs, how big its rings are, what it collects.

    Ring sizes are fixed at worker initialization. Diagnostics and Calendar
    PGO mode apply per launch. None of these options reach compilation.

    ``platform`` appears in both halves because it is genuinely two decisions
    that must agree: the target codegen builds for, and the device the worker
    opens. A worker rejects an artifact whose platform differs from its own.

    **Not exported from** ``pypto.runtime``, and deliberately so: no dispatch
    entry point accepts one yet. ``CompiledProgram.__call__``,
    ``ChipWorker.run`` and their distributed counterparts all take a
    :class:`RunConfig`, and reach it through ``run_options()``. Until those
    signatures widen, this is the internal shape the dispatch plumbing reads,
    not a configuration a caller can hand in — exporting it would advertise an
    entry point that does not exist.
    """

    platform: str = "a2a3sim"
    device_id: int = 0
    aicpu_thread_num: int | None = None
    # Scalar (broadcast to every scope-depth ring) or a list of ``_ring_config.RING_DEPTH``
    # ints sizing rings 0..3; a 0 entry leaves that ring at its default.
    ring_task_window: int | list[int] | tuple[int, ...] | None = None
    ring_heap: int | list[int] | tuple[int, ...] | None = None
    ring_dep_pool: int | list[int] | tuple[int, ...] | None = None
    dfx: DfxOptions = DfxOptions()
    calendar_pgo_mode: int | str = 0


@dataclass(frozen=True)
class CompileOptions:
    """What compilation reads, in ``ir.compile``'s own vocabulary.

    The typed form of :meth:`RunConfig.compile_kwargs`. A caller that only
    compiles needs this and not a :class:`RunConfig`::

        from pypto import ir
        from pypto.runtime import CompileOptions, ExecutionMode

        options = CompileOptions(execution_mode=ExecutionMode.ONBOARD)
        compiled = ir.compile(program, **options.as_compile_kwargs())

    Field names are ``ir.compile``'s, not ``RunConfig``'s: what ``RunConfig``
    spells ``save_kernels_dir`` and ``compile_profiling`` are ``output_dir`` and
    ``profiling`` here, because this object exists to name the compile side as
    the compiler names it.

    ``backend_type`` and ``execution_mode`` select the target. The legacy
    ``platform`` constructor keyword is deprecated; it still sets both and wins over echoed
    fields from ``dataclasses.replace``. The compiler mapping forwards the
    explicit target axes; caches and artifact metadata retain canonical platform strings.
    """

    backend_type: BackendType = field(default_factory=lambda: BackendType.Ascend910, kw_only=True)
    execution_mode: ExecutionMode = field(default=ExecutionMode.SIM, kw_only=True)
    strategy: OptimizationStrategy = field(default_factory=lambda: OptimizationStrategy.Default)
    dump_passes: bool | PassDumpLevel = False
    dump_ptoas_passes: bool = False
    profiling: bool = False
    diagnostic_phase: DiagnosticPhase | None = None
    disabled_diagnostics: DiagnosticCheckSet | None = None
    analyze_auto_scopes_for_deps: bool = False
    # Absent rather than ``None`` in ``as_compile_kwargs`` when unset, so
    # ``ir.compile``'s own default applies. That is load-bearing for
    # ``memory_planner`` and ``enable_software_pipeline``: explicit values are
    # rejected while a ``PassContext`` is active, so unset values defer to it.
    output_dir: str | None = None
    memory_planner: MemoryPlanner | None = None
    # Preserve the legacy positional slots for distributed and pipeline options.
    sync_strategy: AutoSyncStrategy | None = field(default=None, kw_only=True)
    distributed_config: "DistributedConfig | None" = None
    enable_software_pipeline: bool | None = None
    allow_reg_spill: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_reg_spill) is not bool:
            raise TypeError("CompileOptions.allow_reg_spill must be a bool")
        if type(self.execution_mode) is not ExecutionMode:
            raise TypeError(
                f"CompileOptions.execution_mode must be an ExecutionMode, got {self.execution_mode!r}"
            )
        _resolve_target(self.backend_type, self.execution_mode)

    @property
    def platform(self) -> str:
        """Compatibility encoding derived from the two target fields."""
        return _platform_string(self.backend_type, self.execution_mode)

    def as_compile_kwargs(self) -> dict[str, Any]:
        """Return these options as :func:`pypto.ir.compile` keyword arguments."""
        kwargs: dict[str, Any] = {
            "backend_type": self.backend_type,
            "execution_mode": self.execution_mode,
            "strategy": self.strategy,
            "dump_passes": self.dump_passes,
            "dump_ptoas_passes": self.dump_ptoas_passes,
            "profiling": self.profiling,
            "diagnostic_phase": self.diagnostic_phase,
            "disabled_diagnostics": self.disabled_diagnostics,
            "analyze_auto_scopes_for_deps": self.analyze_auto_scopes_for_deps,
        }
        for name in (
            "output_dir",
            "memory_planner",
            "sync_strategy",
            "distributed_config",
            "enable_software_pipeline",
        ):
            value = getattr(self, name)
            if value is not None:
                kwargs[name] = value
        kwargs["allow_reg_spill"] = self.allow_reg_spill
        return kwargs


_COMPILE_OPTIONS_INIT = CompileOptions.__init__


@functools.wraps(_COMPILE_OPTIONS_INIT)
def _compile_options_init(self: CompileOptions, *args: Any, **kwargs: Any) -> None:
    """Retain legacy platform construction while storing only target axes."""
    if args:
        if "platform" in kwargs:
            raise TypeError("CompileOptions received platform both positionally and by keyword")
        kwargs["platform"], args = args[0], args[1:]
    if "platform" in kwargs:
        _warn_deprecated_platform("CompileOptions")
        kwargs["backend_type"], kwargs["execution_mode"] = _parse_platform(kwargs.pop("platform"))
    _COMPILE_OPTIONS_INIT(self, *args, **kwargs)


CompileOptions.__init__ = _compile_options_init
setattr(
    CompileOptions,
    "__signature__",
    inspect.signature(_COMPILE_OPTIONS_INIT).replace(
        parameters=[
            inspect.Parameter(
                "platform", inspect.Parameter.POSITIONAL_OR_KEYWORD, default="a2a3sim", annotation="str"
            ),
            *(p for name, p in inspect.signature(_COMPILE_OPTIONS_INIT).parameters.items() if name != "self"),
        ]
    ),
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _execute_dfx_passes(
    run_pass: Callable[["DfxOptions"], None],
    capture_deps: Callable[[], None],
    dfx: "DfxOptions",
    platform: str,
) -> None:
    """Drive device execution, splitting into two passes when swimlane is on.

    The runtime swimlane converter joins per-task timing against a task graph
    that only ``deps.json`` (a dep_gen capture) carries — the device hot path no
    longer records per-task fanout. Because dep_gen collection perturbs timing,
    the graph and the clean timing must come from separate runs (the converter's
    documented "capture the graph once, time many times" workflow). So when
    swimlane is requested on an onboard platform we run:

      * Graph pass — dep_gen only, producing ``deps.json``. Run in a **separate
        subprocess** (*capture_deps*): the runtime's per-run finalize does not
        reliably reclaim the SVM host-register mappings the DFX collectors
        allocate, so a second DFX run in the same process hits the registration
        cap (``halHostRegister`` rc 8). A child process fully reclaims that
        state on exit. Best-effort — a failed capture is logged, not fatal.
      * Timing pass — swimlane (plus any other timing DFX), dep_gen off,
        producing the clean ``chip_swimlane_records.json``. Runs in-process.

    Both passes share an output prefix but may write separate recordings.
    Collection passes the matching dependency graph to the converter explicitly.

    Simulator platforms (``*sim``) stay single-pass: swimlane conversion is
    skipped there anyway (the simulator does not ship the task metadata the
    converter needs), so a second run buys nothing.

    Args:
        run_pass: Executes one in-process device run with the given DFX flags.
            Call-site closure over the static kwargs.
        capture_deps: Captures ``deps.json`` in a subprocess (dep_gen only).
            Call-site closure; invoked once before the timing pass.
        dfx: The DFX toggles the caller requested.
        platform: Target execution platform (used only to detect ``*sim``).
    """
    from ._execution_mode import claim_program_mode  # noqa: PLC0415

    # The graph-capture child has independent mode state. Claim in the parent
    # before either pass can execute, so kernel ownership cannot be bypassed
    # by capture or acquired concurrently while the child is running.
    claim_program_mode()
    if not dfx.enable_chip_swimlane or platform.endswith("sim"):
        run_pass(dfx)
        return

    # The two passes look like a double run, so announce what each is for.
    print(
        "[swimlane] chip swimlane enabled -> running the kernel twice "
        "(dep_gen perturbs timing, so the graph and the timing are captured separately):"
    )

    # Graph pass: capture deps.json in a subprocess so its SVM registrations are
    # fully reclaimed before the in-process timing pass registers its own.
    print(
        "[swimlane] run 1/2: capturing the task dependency graph (deps.json) in a subprocess; "
        "its timing is discarded."
    )
    capture_deps()

    # Timing pass: clean per-task timing for the lanes (dep_gen forced off so it
    # does not perturb the measurement). This is the timing we surface.
    print("[swimlane] run 2/2: measuring clean per-task timing (this run's numbers are the ones reported).")
    return run_pass(replace(dfx, enable_dep_gen=False))


def _load_golden_module(golden_path: "Path", module_name: str = "_golden") -> Any:
    """Import a generated ``golden.py`` from *golden_path* as a fresh module.

    Shared by :func:`_execute_golden_case` and the dep_gen subprocess so the load
    semantics (and the error message) stay in one place.
    """
    spec = importlib.util.spec_from_file_location(module_name, str(golden_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load golden.py from {golden_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_args_spec(
    args: "list[torch.Tensor | DeviceTensor | _SimpleCData[Any]]",
    save_dir: Path,
    run_id: str = "",
) -> list[dict[str, Any]]:
    """Describe orch arguments for the dep_gen subprocess (see below).

    The captured task graph can be routed by tensor *values*, not just scalars
    (e.g. paged-attention ``block_tables`` / ``seq_lens``), so we preserve real
    data wherever it can cross the process boundary:

    * Host ``torch.Tensor`` — saved verbatim to *save_dir* and reloaded in the
      child, so data-as-control inputs route the same graph.
    * :class:`DeviceTensor` — device-resident, unreachable from a fresh child
      process, so recorded as shape + dtype and rebuilt as a zero tensor. If a
      device-resident tensor routes the graph the capture is approximate.
    * ctypes scalar — value preserved exactly.

    *run_id* (when given) is woven into the saved tensor filenames so concurrent
    captures sharing one *save_dir* do not overwrite each other's args. Mirrors
    the type dispatch in :func:`_coerced_to_orch_args`.
    """
    prefix = f"_dep_gen_arg_{run_id}_" if run_id else "_dep_gen_arg_"
    spec: list[dict[str, Any]] = []
    for i, arg in enumerate(args):
        if isinstance(arg, torch.Tensor):
            path = save_dir / f"{prefix}{i}.pt"
            torch.save(arg.detach().contiguous().cpu(), path)
            spec.append({"kind": "tensor_file", "path": str(path)})
        elif isinstance(arg, DeviceTensor):
            dtype_name = str(arg.dtype).replace("torch.", "")
            spec.append({"kind": "tensor_zeros", "shape": list(arg.shape), "dtype": dtype_name})
        # Provably true under the declared union, but a deliberate dispatch guard:
        # out-of-contract types must reach the TypeError below, not this branch.
        elif isinstance(arg, _SimpleCData):  # pyright: ignore[reportUnnecessaryIsInstance]
            spec.append({"kind": "scalar", "ctype": type(arg).__name__, "value": arg.value})
        else:
            raise TypeError(
                f"Cannot describe argument {i} of type {type(arg).__name__} for dep_gen capture; "
                f"expected torch.Tensor, DeviceTensor, or ctypes scalar."
            )
    return spec


# Upper bound for the best-effort dep_gen graph-capture subprocess: it compiles
# (cached) and runs the kernel once, so generous, but bounded so a stalled run
# never hangs the swimlane timing pass.
_DEP_GEN_CAPTURE_TIMEOUT_S = 900


def _capture_deps_subprocess(spec: dict[str, Any], dfx_dir: Path, run_id: str = "") -> None:
    """Capture ``deps.json`` for swimlane in a child process (best-effort).

    A child process is used so the SVM host-register mappings the dep_gen
    collector allocates are fully reclaimed on exit, before the in-process
    swimlane pass registers its own (see :func:`_execute_dfx_passes`). The spec
    tells :mod:`pypto.runtime._dep_gen_capture` how to rebuild the orch args.
    *run_id* (when given) uniquifies the spec filename so concurrent captures
    sharing one *dfx_dir* do not collide.

    Failure (non-zero exit or timeout) is logged, not raised: the swimlane pass
    still runs, just without a captured graph (lanes degrade to anonymous
    ``task(rXtY)`` with no arrows).
    """
    dfx_dir.mkdir(parents=True, exist_ok=True)
    spec_path = dfx_dir / (f"_dep_gen_spec_{run_id}.json" if run_id else "_dep_gen_spec.json")
    spec_path.write_text(json.dumps(spec, default=operator.index), encoding="utf-8")
    cmd = [sys.executable, "-m", "pypto.runtime._dep_gen_capture", str(spec_path)]
    try:
        # Bounded so a stalled dep_gen run can never hang the timing pass.
        subprocess.run(cmd, check=True, timeout=_DEP_GEN_CAPTURE_TIMEOUT_S)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        detail = (
            f"timed out after {_DEP_GEN_CAPTURE_TIMEOUT_S}s"
            if isinstance(e, subprocess.TimeoutExpired)
            else f"exit {e.returncode}"
        )
        # Keep the spec + staged arg tensors so a failed capture can be re-run
        # and debugged by hand.
        print(
            f"dep_gen graph capture subprocess failed ({detail}); the swimlane will "
            f"render without dependency arrows / resolved kernel names (expected "
            f"{dfx_dir / 'deps.json'}). Inputs kept at {spec_path} for re-run."
        )
        return
    # Success: drop the transient staged inputs (argspec mode saves the full
    # host tensors, which can run to gigabytes).
    for entry in cast("list[dict[str, Any]]", spec.get("args", [])):
        if entry.get("kind") == "tensor_file":
            Path(entry["path"]).unlink(missing_ok=True)
    spec_path.unlink(missing_ok=True)


def _l2_host_views(args: "list[torch.Tensor | DeviceTensor | _SimpleCData[Any]]") -> dict[int, torch.Tensor]:
    """Bind nested CPU storage wrappers through the same Simpler buffer.

    Separate frombuffer calls can expose different regions of one allocation.
    Keep each byte offset and let the runtime check read/write overlap using
    the chip signature. Never extend a storage or replace the caller's results.
    """
    spans: list[tuple[int, int, int, torch.Tensor]] = []
    for i, arg in enumerate(args):
        if (
            isinstance(arg, torch.Tensor)
            and arg.device.type == "cpu"
            and not arg.is_nested
            and arg.is_contiguous()
        ):
            storage = arg.untyped_storage()
            start = storage.data_ptr()
            spans.append((start, start + storage.nbytes(), i, arg))
    if len(spans) < 2:
        return {}

    # A containing interval sorts before every strictly nested interval.
    spans.sort(key=lambda item: (item[0], -item[1]))
    views: dict[int, torch.Tensor] = {}
    first = 0
    while first < len(spans):
        base, limit, _, owner = spans[first]
        stop = first + 1
        while stop < len(spans) and spans[stop][1] <= limit:
            stop += 1
        group = spans[first:stop]
        first = stop
        if all(start == base and end == limit for start, end, _, _ in group):
            continue

        # Byte offsets are measured in elements by Torch. A wider dtype
        # can require dropping unused prefix bytes from the common storage.
        widest = max(group, key=lambda entry: entry[3].element_size())[3]
        shift = (widest.data_ptr() - base) % widest.element_size()
        origin = owner.untyped_storage()
        if shift:
            if any(arg.data_ptr() < base + shift for _, _, _, arg in group):
                continue
            origin = cast(torch.UntypedStorage, origin[shift:])
        for _, _, i, arg in group:
            offset, remainder = divmod(arg.data_ptr() - base - shift, arg.element_size())
            if not remainder:
                views[i] = torch.empty(0, dtype=arg.dtype, device="cpu").set_(
                    origin, offset, arg.shape, arg.stride()
                )
    return views


# Reached only through function-scope lazy imports (pyright's unused analysis
# discounts cross-module references to private symbols).
def _coerced_to_orch_args(  # pyright: ignore[reportUnusedFunction]
    coerced: "list[torch.Tensor | DeviceTensor | _SimpleCData[Any]]",
    worker: Any,
    host_tensor_indices: tuple[int, ...] | list[int] = (),
) -> Any:
    """Pack coerced values into address-free simpler ``TaskArgs``.

    Simpler's public ``Worker.run`` accepts ``TaskArgs`` containing wire
    ``Tensor`` descriptors. The owning Worker is required to assign stable
    buffer identities and materializes those descriptors into chip PODs at the
    L2 boundary. Tensors and scalars are added in separate passes because
    codegen addresses them from independent pools.

    Used by both :func:`_execute_compiled` and the extraction path on
    :class:`pypto.ir.CompiledProgram` (``_build_orch_args``).
    """
    from .task_interface import TaskArgs  # noqa: PLC0415
    from .worker import _retire_l2_host_imports  # noqa: PLC0415

    orch_args = TaskArgs()
    try:
        _pack_l2_args(orch_args, worker, coerced, set(host_tensor_indices))
    except BaseException:
        # Simpler can publish a storage before descriptor construction fails.
        _retire_l2_host_imports(worker, orch_args)
        raise
    return orch_args


def _retain_l2_host_storage(worker: Any, args: Any, tensor: torch.Tensor) -> None:
    """Cover the gap between binding the first tensor and Simpler reserving a run."""
    state: dict[str, Any] = getattr(worker, "__dict__", {})
    if "_fork_tensor_handles" not in state:
        return
    storage = tensor.untyped_storage()
    with worker._registry_lock:
        # TaskArgs owns descriptors only. Keep the actual storage (including
        # an aligned suffix) live even when there is no user-owned wrapper.
        pending: weakref.WeakKeyDictionary[Any, dict[int, torch.UntypedStorage]] | None = state.get(
            "_pypto_l2_storages"
        )
        if pending is None:
            pending = weakref.WeakKeyDictionary()
            state["_pypto_l2_storages"] = pending
        pending.setdefault(args, {}).setdefault(storage.data_ptr(), storage)


def _pack_l2_args(
    orch_args: Any,
    worker: Any,
    coerced: "list[torch.Tensor | DeviceTensor | _SimpleCData[Any]]",
    host_slots: set[int],
) -> None:
    from .task_interface import scalar_to_uint64  # noqa: PLC0415
    from .tensor_arg import make_tensor_arg  # noqa: PLC0415

    views = _l2_host_views(coerced) if len(coerced) > 1 else {}
    tensor_slot = 0
    for i, arg in enumerate(coerced):
        if isinstance(arg, torch.Tensor):
            if not arg.is_contiguous():
                raise ValueError(
                    f"Tensor at position {i} is not contiguous. "
                    f"Call .contiguous() before packing into orch_args."
                )
            if arg.device.type != "cpu":
                raise ValueError(
                    f"Tensor at position {i} is on {arg.device}, expected CPU. "
                    f"Call .cpu() before packing into orch_args."
                )
            # Empty slices can have live storage but a null view address.
            # Simpler would publish the storage before rejecting the descriptor.
            if arg.data_ptr() == 0:
                raise ValueError(f"Tensor at position {i} has a null host address")
            view = views.get(i, arg)
            _retain_l2_host_storage(worker, orch_args, view)
            tensor = make_tensor_arg(worker, view)
            if tensor_slot in host_slots:
                from simpler.buffer import TensorTransfer  # noqa: PLC0415

                orch_args.add_tensor(tensor, transfer=TensorTransfer.NONE)
            else:
                orch_args.add_tensor(tensor)
            tensor_slot += 1
        elif isinstance(arg, DeviceTensor):
            if tensor_slot in host_slots:
                raise ValueError(
                    f"Tensor at position {i} is used by HBG host control flow; pass a CPU tensor"
                )
            tensor_slot += 1
            try:
                orch_args.add_tensor(make_tensor_arg(worker, arg))
            except (TypeError, ValueError) as e:
                raise ValueError(f"At position {i}: {e}") from e
        # Provably true under the declared union, but a deliberate dispatch guard:
        # out-of-contract types must reach the TypeError below, not silently skip.
        elif isinstance(arg, _SimpleCData):  # pyright: ignore[reportUnnecessaryIsInstance]
            continue  # handled below
        else:
            raise TypeError(
                f"Argument at position {i} must be torch.Tensor, DeviceTensor or "
                f"ctypes scalar, got {type(arg).__name__}"
            )
    if any(type(slot) is not int or slot < 0 or slot >= tensor_slot for slot in host_slots):
        raise ValueError("Invalid host_tensor_indices in runtime configuration")
    for arg in coerced:
        if isinstance(arg, _SimpleCData):
            orch_args.add_scalar(scalar_to_uint64(arg))


def _apply_dispatch_overrides(call_config: Any, run_config: "RunConfig | RunOptions | None") -> None:
    """Apply the per-launch Calendar training mode to L2 and L3 calls."""
    options = run_config.run_options() if isinstance(run_config, RunConfig) else run_config
    if options is not None:
        call_config.calendar_pgo_mode = options.calendar_pgo_mode


def _warn_ignored_aicpu_thread_num(value: int | None) -> None:
    """Keep older configurations readable without writing the removed native field."""
    if value not in (None, 0):
        warnings.warn(
            "aicpu_thread_num is deprecated and ignored. Simpler chooses the AICPU thread count.",
            DeprecationWarning,
            stacklevel=caller_warning_stacklevel(),
        )


# Reached only through function-scope lazy imports (pyright's unused analysis
# discounts cross-module references to private symbols).
def _build_call_config(  # pyright: ignore[reportUnusedFunction]
    run_config: "RunConfig",
    *,
    runtime_config: dict[str, Any],
    aicpu_thread_num_override: int | None = None,
    dfx_dir: Path | None = None,
) -> Any:
    """Translate a pypto :class:`RunConfig` into a simpler ``CallConfig``.

    Legacy AICPU thread counts may still appear in callers and saved artifacts.
    Simpler selects its own thread count for each run.

    DFX flags are copied straight from *run_config*; *dfx_dir* — when given —
    becomes ``output_prefix``. Callers that enable DFX flags are responsible
    for creating *dfx_dir* before the run (simpler's ``validate()`` rejects
    DFX-enabled calls without a valid prefix).
    """
    from .task_interface import (  # noqa: PLC0415
        CallConfig,
    )

    cfg = CallConfig()
    options = run_config.run_options()

    legacy_threads = aicpu_thread_num_override
    if legacy_threads is None:
        legacy_threads = options.aicpu_thread_num
    if legacy_threads is None:
        legacy_threads = runtime_config.get("aicpu_thread_num")
    _warn_ignored_aicpu_thread_num(legacy_threads)

    # Already a normalized collection level (0-4), so it lands on the runtime's
    # ``int32_t`` field verbatim rather than through the setter's bool shortcut.
    dfx = options.dfx
    cfg.enable_chip_swimlane = dfx.enable_chip_swimlane
    cfg.enable_dump_args = dfx.enable_dump_args
    cfg.enable_pmu = dfx.enable_pmu
    cfg.enable_dep_gen = dfx.enable_dep_gen
    cfg.enable_scope_stats = dfx.enable_scope_stats

    _apply_dispatch_overrides(cfg, options)

    if dfx_dir is not None:
        cfg.output_prefix = str(dfx_dir)
    return cfg


# Reached only through function-scope lazy imports (pyright's unused analysis
# discounts cross-module references to private symbols).
def _execute_golden_case(  # pyright: ignore[reportUnusedFunction]
    work_dir: Path,
    golden_path: Path,
    chip_callable: Any,
    runtime_name: str,
    platform: str,
    device_id: int,
    dfx: DfxOptions = DfxOptions(),
    validate: bool = True,
    actual_out_dir: "Path | None" = None,
    enable_sdma: bool = False,
) -> None:
    """Load inputs, execute on device, and validate against golden.

    Shared execution logic used by both :func:`_execute_compiled` and the test harness
    (``test_runner.py``).  The caller is responsible for compiling binaries
    via ``_compile_and_assemble`` and passing the result here.

    Tolerances (``RTOL``, ``ATOL``) are read from the generated ``golden.py``.

    Args:
        work_dir: Root output directory containing ``data/``, ``golden.py``, etc.
        golden_path: Path to the generated ``golden.py`` file.
        chip_callable: Pre-compiled ``ChipCallable`` from ``_compile_and_assemble``.
        runtime_name: Runtime name from ``_compile_and_assemble``.
        platform: Target execution platform.
        device_id: Hardware device index.
        enable_sdma: Whether the artifact uses the device SDMA workspace.
            Defaults to ``False`` for legacy and hand-built callables.
        dfx: Runtime DFX toggles. When any flag is enabled the artefacts
            land under ``<work_dir>/dfx_outputs/`` and the matching
            post-run converter is invoked.
    """
    from .device_runner import (  # noqa: PLC0415
        _execute_on_device,
        build_orch_args_from_inputs,
        validate_golden,
    )

    host_tensor_indices: list[int] = []
    if runtime_name in ("host_build_graph", "percounter"):
        from ._artifact_sources import read_kernel_config  # noqa: PLC0415

        kernel_config = read_kernel_config(work_dir / "kernel_config.py")
        host_tensor_indices = kernel_config.RUNTIME_CONFIG.get("host_tensor_indices", ())

    # Load golden.py to get generate_inputs and compute_golden
    golden_module = _load_golden_module(golden_path)

    # Generate inputs (loads from data/in/ when use_data_files golden.py)
    params: dict[str, str] = {"name": "Default"}
    result = golden_module.generate_inputs(params)

    output_names = set(getattr(golden_module, "__outputs__", []))
    orch_args, _all_tensors, inputs, outputs = build_orch_args_from_inputs(result, output_names)

    # Load pre-computed golden from data/out/ if available
    out_dir = golden_path.parent / "data" / "out"
    golden_out = _load_golden_from_data_dir(out_dir, output_names)
    if golden_out is None:
        golden_out = {k: v.clone() for k, v in outputs.items()}
        golden_with_inputs = {**inputs, **golden_out}
        golden_module.compute_golden(golden_with_inputs, params)

    # Execute
    dfx_dir: Path | None = None
    if dfx.any():
        dfx_dir = work_dir / "dfx_outputs"
        dfx_dir.mkdir(parents=True, exist_ok=True)

    def _run_pass(pass_dfx: "DfxOptions") -> None:
        _execute_on_device(
            chip_callable,
            orch_args,
            platform,
            runtime_name,
            device_id,
            enable_sdma=enable_sdma,
            host_tensor_indices=host_tensor_indices,
            output_prefix=str(dfx_dir) if dfx_dir is not None else None,
            enable_chip_swimlane=pass_dfx.enable_chip_swimlane,
            enable_dump_args=pass_dfx.enable_dump_args,
            enable_pmu=pass_dfx.enable_pmu,
            enable_dep_gen=pass_dfx.enable_dep_gen,
            enable_scope_stats=pass_dfx.enable_scope_stats,
        )

    def _capture_deps() -> None:
        # Harness path: the child regenerates inputs deterministically from
        # golden.py, so the captured graph is faithful (no zero-tensor proxy).
        assert dfx_dir is not None  # swimlane-on implies dfx.any() -> dfx_dir set
        run_id = uuid.uuid4().hex
        _capture_deps_subprocess(
            {
                "mode": "golden",
                "golden_path": str(golden_path),
                "work_dir": str(work_dir),
                "platform": platform,
                "device_id": device_id,
                "dfx_dir": str(dfx_dir),
                "ring_overrides": _ring_config.capture_overrides(
                    platform=platform, device_id=device_id, runtime=runtime_name, require_sdma=enable_sdma
                ),
                "level": 2,
            },
            dfx_dir,
            run_id,
        )

    # When swimlane is on (onboard), capture deps.json in a subprocess first,
    # then run the clean-timing swimlane pass in-process. Collection uses the
    # original ``dfx`` so the converter joins the captured ``deps.json`` and the
    # deps-render hint fires only when the user explicitly asked for dep_gen.
    previous = _dfx_executions(dfx_dir)
    _execute_dfx_passes(_run_pass, _capture_deps, dfx, platform)

    if dfx_dir is not None:
        _collect_dfx_artifacts(dfx_dir, platform, dfx, previous)

    # Persist actual device outputs (tolerance-independent) for callers that
    # validate separately with the test's real tolerance — the "split
    # execute/validate" path used by the task-submit harness, where the device
    # run is eager/parallel and ``TestRunner.run`` does the allclose later.
    if actual_out_dir is not None:
        from .golden_writer import _save_data_files  # noqa: PLC0415

        _save_data_files(outputs, actual_out_dir)

    # Validate in-process unless the caller defers it.
    if validate:
        validate_golden(
            outputs,
            golden_out,
            rtol=getattr(golden_module, "RTOL", 1e-5),
            atol=getattr(golden_module, "ATOL", 1e-5),
        )


def validate_persisted_outputs(work_dir: Path, rtol: float, atol: float) -> None:
    """Validate persisted device outputs against the golden with a given tolerance.

    The counterpart to ``_execute_golden_case(..., validate=False,
    actual_out_dir=...)``: the device run (tolerance-independent) persisted the
    actual outputs under ``data/actual/``; this compares them against the
    pre-computed golden under ``data/out/`` using *rtol*/*atol* — letting the
    harness apply each test's real tolerance after an eager, validation-free
    device run. Raises ``AssertionError`` on mismatch.
    """
    from .device_runner import validate_golden  # noqa: PLC0415

    golden_module = _load_golden_module(work_dir / "golden.py")
    output_names = set(getattr(golden_module, "__outputs__", []))
    actual = _load_golden_from_data_dir(work_dir / "data" / "actual", output_names)
    expected = _load_golden_from_data_dir(work_dir / "data" / "out", output_names)
    if actual is None or expected is None:
        raise AssertionError(
            f"validate_persisted_outputs: missing actual/expected outputs under {work_dir}/data "
            f"(actual={'ok' if actual else 'missing'}, expected={'ok' if expected else 'missing'})"
        )
    validate_golden(actual, expected, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# DFX artefact collection
# ---------------------------------------------------------------------------


def _dfx_executions(prefix: Path | None) -> frozenset[Path]:
    if prefix is None or not any(prefix.glob("recording_*")):
        return frozenset()
    # Simpler is optional for compiler-only users and legacy flat captures.
    from simpler_setup.tools.dfx_output import execution_directories  # noqa: PLC0415

    return frozenset(execution_directories(prefix))


def _dfx_file(prefix: Path, name: str, previous: frozenset[Path] = frozenset()) -> Path | None:
    """Resolve a unique artifact within one Program call or rank dispatch."""
    executions = _dfx_executions(prefix)
    matches = [path / name for path in executions - previous if (path / name).is_file()]
    # HBG writes a Host graph at the prefix, TMR writes a Device graph.
    flat = prefix / name
    if not matches and (not executions or name == "deps.json") and flat.is_file():
        return flat
    if len(matches) > 1:
        print(f"Ambiguous DFX artifact {name} under {prefix}; not selecting between executions")
    return matches[0] if len(matches) == 1 else None


def _collect_dfx_artifacts(
    dfx_dir: Path,
    platform: str,
    dfx: "DfxOptions",
    previous: frozenset[Path] = frozenset(),
    *,
    prebuilt_directory: Path | None = None,
) -> None:
    """Dispatch post-run DFX converters per enabled flag.

    Device files live under recording_N/execution_M; Host metadata remains
    at the call prefix. Each branch below is
    independent and skips silently when its artefact is missing — a
    partial DFX run (e.g. only ``enable_dump_args``) must not crash on
    the swimlane converter looking for ``chip_swimlane_records.json``.
    """
    # Synthesise the func_id→name map the profiling tools need for readable
    # labels. simpler's SceneTest harness writes this itself; pypto does not
    # use SceneTest, so we derive it from ``kernel_config.py`` at the call
    # prefix. ``swimlane_converter`` is pointed at it below via
    # ``--func-names``. Written whenever swimlane or dep_gen is enabled (the two
    # consumers); harmless no-op when no kernel names are available.
    name_map_path: Path | None = None
    if dfx.enable_chip_swimlane or dfx.enable_dep_gen:
        if prebuilt_directory is None:
            name_map_path = _write_name_map(dfx_dir.parent, dfx_dir)
        else:
            name_map_path = _write_name_map(prebuilt_directory, dfx_dir, prebuilt=True)

    chip_swimlane_records = _dfx_file(dfx_dir, _CHIP_SWIMLANE_RECORDS_NAME, previous)
    deps = _dfx_file(dfx_dir, "deps.json", previous)
    if dfx.enable_chip_swimlane and chip_swimlane_records is not None:
        # Swimlane conversion is onboard-only — the simulator produces
        # ``chip_swimlane_records.json`` but does not yet ship the matching
        # task metadata the converter expects.
        if not platform.endswith("sim"):
            _generate_swimlane(
                dfx_dir.parent,
                dfx_dir,
                chip_swimlane_records,
                func_names=name_map_path,
                deps_json=deps,
            )
        else:
            print(
                "Skipping swimlane conversion on simulator: "
                "merged_swimlane_*.json is only generated for onboard runs."
            )

    if dfx.enable_dep_gen and deps is not None:
        # ``deps_viewer`` is an offline post-processing tool; leave the
        # artefact in place and point the user at the rendering command.
        # Doing it inline on hot path risks hanging the run on large graphs
        # (Graphviz ``dot`` is O(N²~N³) and has SIGKILL'd taskqueue jobs).
        # ``shlex.quote`` keeps the printed command copy-pasteable even when
        # the path contains spaces or other shell metacharacters.
        deps_path = shlex.quote(str(deps))
        print(
            f"deps.json written to {deps_path} — render with:\n"
            f"  python -m simpler_setup.tools.deps_viewer {deps_path}\n"
            f"  # for large graphs, render HTML with a scalable layout engine:\n"
            f"  python -m simpler_setup.tools.deps_viewer {deps_path} --format html --engine sfdp\n"
            f"  # --engine choices: dot | sfdp | fdp | neato | circo | twopi"
        )

    manifest = _dfx_file(dfx_dir, "args_dump/args_dump.json", previous)
    if dfx.enable_dump_args and manifest is not None:
        # ``dump_viewer`` is interactive; leave the artefact in place and
        # point the user at the inspection command.
        print(
            f"args_dump written to {manifest.parent} — inspect with: "
            f"python -m simpler_setup.tools.dump_viewer "
            f"{manifest.parent}"
        )

    pmu = _dfx_file(dfx_dir, "pmu.csv", previous)
    if dfx.enable_pmu > 0 and pmu is not None:
        print(f"PMU CSV written to: {pmu}")

    # scope_stats writes a ``scope_stats/`` subdir (sibling of the flat
    # artefacts above), not a top-level file — the collector groups the
    # JSONL alongside any future per-scope companions. ``scope_stats_plot``
    # is an offline renderer; leave the JSONL in place and point the user
    # at the HTML-report command rather than running Graphviz-style layout
    # on the hot path.
    scope_stats_jsonl = _dfx_file(dfx_dir, "scope_stats/scope_stats.jsonl", previous)
    if dfx.enable_scope_stats and scope_stats_jsonl is not None:
        jsonl_path = shlex.quote(str(scope_stats_jsonl))
        print(
            f"scope_stats written to {jsonl_path} — render an HTML report with:\n"
            f"  python runtime/tools/scope_stats_plot.py {jsonl_path}"
        )


def _write_name_map(work_dir: Path, dfx_dir: Path, *, prebuilt: bool = False) -> Path | None:
    """Synthesise a ``name_map_*.json`` in *dfx_dir* from ``kernel_config.py``.

    The profiling tools render human-readable kernel names (``QK(rXtY)``
    instead of the anonymous ``task(rXtY)``) only when a name map sits next to
    the records: ``swimlane_converter`` consumes it via ``--func-names`` and
    ``deps_viewer`` auto-discovers any sibling ``name_map_*.json``. simpler's
    SceneTest harness writes this file itself, but pypto does not use SceneTest,
    so we build the same ``callable_id_to_name`` mapping from the
    ``func_id``/``name`` fields already emitted into ``kernel_config.py``.

    Args:
        work_dir: Directory containing ``kernel_config.py``.
        dfx_dir: ``dfx_outputs`` directory where the name map is written
            (alongside ``chip_swimlane_records.json`` / ``deps.json``).

    Returns:
        The written path, or ``None`` when ``kernel_config.py`` is absent or
        carries no named kernels (the tools then fall back to default labels).
    """
    kernel_config_path = work_dir / "kernel_config.py"
    if not kernel_config_path.exists():
        return None
    try:
        if prebuilt:
            from ._prebuilt import kernel_name_map  # noqa: PLC0415

            func_id_to_name = kernel_name_map(work_dir)
        else:
            from simpler_setup.tools.swimlane_converter import (  # noqa: PLC0415
                load_kernel_config,
            )

            func_id_to_name = load_kernel_config(str(kernel_config_path))
    except Exception as e:  # noqa: BLE001 - best-effort diagnostics, never fatal
        print(f"Skipping name_map generation ({type(e).__name__}: {e})")
        return None
    if not func_id_to_name:
        return None

    # level 2 = orchestration entry + incore kernels: the only level pypto's
    # user-API compiles to (device_runner rejects level != 2). orchestrator_name
    # stays None — the C++ orch entry has no SceneTest-style display name.
    name_map = {
        "level": 2,
        "orchestrator_name": None,
        "callable_id_to_name": func_id_to_name,
    }
    out_path = dfx_dir / f"name_map_{work_dir.name}.json"
    out_path.write_text(json.dumps(name_map, indent=2), encoding="utf-8")
    return out_path


def _generate_swimlane(
    work_dir: Path,
    swimlane_dir: Path,
    perf_file: Path | None,
    func_names: Path | None = None,
    deps_json: Path | None = None,
) -> None:
    """Run ``python -m simpler_setup.tools.swimlane_converter`` to generate ``merged_swimlane_*.json``.

    Output is written to *swimlane_dir* alongside the input ``chip_swimlane_records.json``.

    Args:
        work_dir: Directory containing ``kernel_config.py``. Passed to the
            converter as ``-k`` when the file exists, and omitted when it does
            not (the converter rejects a missing path).
        swimlane_dir: Directory where swimlane JSON files are written.
        perf_file: Path to the ``chip_swimlane_records.json`` file produced by
            CodeRunner and already moved into *swimlane_dir*.  When ``None``,
            swimlane conversion is skipped.
        func_names: Optional ``name_map_*.json`` (see :func:`_write_name_map`)
            passed to the converter via ``--func-names``. Takes precedence over
            the ``-k kernel_config.py`` fallback for label resolution.
        deps_json: Optional ``deps.json`` passed to the converter via
            ``--deps-json``. Only needed when the task graph does not sit beside
            the records — the converter's own default is the sibling file — which
            is the L3 two-pass case, where the graph and timing passes are
            separate captures in separate directories (see
            :func:`~pypto.runtime.distributed_runner._collect_l3_swimlane`).
            Without it the swimlane renders with no dependency edges.
    """
    converter_module = "simpler_setup.tools.swimlane_converter"
    try:
        spec = importlib.util.find_spec(converter_module)
    except ImportError:
        spec = None
    if spec is None:
        print(f"Module {converter_module} not found, skipping swimlane conversion")
        return

    if perf_file is None:
        print("No chip_swimlane_records.json found, skipping swimlane conversion")
        return

    kernel_config_path = work_dir / "kernel_config.py"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = swimlane_dir / f"merged_swimlane_{timestamp}.json"

    cmd = [
        sys.executable,
        "-m",
        converter_module,
        str(perf_file),
        "-o",
        str(output_path),
    ]
    # The converter *errors out* on a ``-k`` path that does not exist, so only
    # pass it when there is a config to read: a caller with no single owning
    # program (see ``_collect_l3_swimlane``) still gets a swimlane, just with
    # anonymous task labels.
    if kernel_config_path.exists():
        cmd += ["-k", str(kernel_config_path)]
    # ``--func-names`` (the synthesised name_map) takes precedence over ``-k``
    # for label resolution; ``-k`` stays as the fallback when no map was written.
    if func_names is not None:
        cmd += ["--func-names", str(func_names)]
    # The converter defaults to the records' sibling ``deps.json``; pass the
    # path only when the caller located the graph elsewhere.
    if deps_json is not None:
        cmd += ["--deps-json", str(deps_json)]

    try:
        subprocess.run(cmd, check=True)
        print(f"Swimlane JSON written to: {output_path}")
    except subprocess.CalledProcessError as e:
        print(
            f"Swimlane converter module {converter_module!r} failed (exit {e.returncode}), "
            "no swimlane generated"
        )


# ---------------------------------------------------------------------------
# Compiled program execution (callable API)
# ---------------------------------------------------------------------------


def _execute_compiled(  # noqa: PLR0913
    work_dir: str | Path,
    args: "list[torch.Tensor | DeviceTensor | _SimpleCData[Any]]",
    *,
    platform: str,
    device_id: int,
    dfx: DfxOptions = DfxOptions(),
    level: int = 2,
    aicpu_thread_num: int | None = None,
    analyze_auto_scopes_for_deps: bool = False,
    config: RunConfig | None = None,
    artifact_runtime: Any = None,
) -> None:
    """Execute a pre-compiled program with user-provided tensors and scalars.

    Reuses :func:`device_runner._compile_and_assemble` for binary compilation
    (with caching and parallel kernel compilation) and
    :func:`device_runner._execute_on_device` for device dispatch.  Host
    ``torch.Tensor`` outputs in *args* are modified in-place with device
    results; :class:`DeviceTensor` arguments retain their owning simpler
    ``Buffer`` and are packed into address-free ``TaskArgs`` (no H2D upload,
    no D2H readback).

    Args:
        work_dir: Root output directory from :func:`ir.compile`, containing
            ``kernels/``, ``orchestration/``, and ``kernel_config.py``.
        args: Ordered list of ``torch.Tensor`` (host),
            :class:`pypto.runtime.DeviceTensor` (worker-resident), or
            ``ctypes._SimpleCData`` scalar arguments matching the
            orchestration function's parameter order.
        platform: Target execution platform.
        device_id: Hardware device index.
        dfx: Runtime DFX toggles. When any flag is enabled the artefacts
            land under ``<work_dir>/dfx_outputs/`` and the matching
            post-run converter is invoked.
        level: Hierarchy level. Forwarded to :func:`_execute_on_device`,
            which currently only supports ``2``.
        aicpu_thread_num: Deprecated and ignored. Simpler selects the thread count.
        analyze_auto_scopes_for_deps: Compile-side compatibility option.
            Accepted here so callers that reuse one config dictionary for
            compile and execute can pass it through safely. It has no effect
            after the program has already been compiled.
        config: Optional :class:`RunConfig`. Ring sizes apply at worker initialization
            and Calendar PGO applies at dispatch. Explicit ``platform``,
            ``device_id`` and ``dfx`` arguments take precedence.

    Device results are written back into the host tensors in *args* in
    place; per-run timing is no longer returned — read it from the runtime's
    ``[STRACE]`` log markers (simpler PR #1177) or the chip swimlane records.
    """
    del analyze_auto_scopes_for_deps

    work_dir = Path(work_dir)

    # ``ir.compile`` stamps these when it writes the artifact. Re-apply here
    # (idempotent) so a directory produced before that change, or one whose
    # orchestration cpp was hand-edited for a replay, still builds.
    from pypto.ir.compile import _ensure_orchestration_headers  # noqa: PLC0415

    if artifact_runtime is None:
        _ensure_orchestration_headers(str(work_dir))

    from .device_runner import (  # noqa: PLC0415
        _compile_and_assemble,
        _execute_on_device,
    )

    if artifact_runtime is None:
        chip_callable, runtime_name, runtime_config = _compile_and_assemble(work_dir, platform)
    else:
        if platform != artifact_runtime.platform:
            raise ValueError("Cannot override the platform of an immutable runtime artifact")
        chip_callable, runtime_name, runtime_config = artifact_runtime.load()["."]
        # ``artifact_runtime`` is untyped here; uphold the local invariant that
        # ``work_dir`` is a ``Path`` from the coercion at the top of this function.
        work_dir = Path(artifact_runtime.run_directory)
    enable_sdma = bool(runtime_config.get("enable_sdma", False))

    if aicpu_thread_num is None and config is not None:
        aicpu_thread_num = config.aicpu_thread_num
    _warn_ignored_aicpu_thread_num(
        aicpu_thread_num if aicpu_thread_num is not None else runtime_config.get("aicpu_thread_num")
    )

    # Snapshot DFX state before execution
    dfx_dir: Path | None = None
    if dfx.any():
        dfx_dir = work_dir / "dfx_outputs"
        dfx_dir.mkdir(parents=True, exist_ok=True)

    def _run_pass(pass_dfx: "DfxOptions") -> None:
        _execute_on_device(
            chip_callable,
            args,
            platform,
            runtime_name,
            device_id,
            level=level,
            enable_sdma=enable_sdma,
            host_tensor_indices=runtime_config.get("host_tensor_indices", ()),
            output_prefix=str(dfx_dir) if dfx_dir is not None else None,
            enable_chip_swimlane=pass_dfx.enable_chip_swimlane,
            enable_dump_args=pass_dfx.enable_dump_args,
            enable_pmu=pass_dfx.enable_pmu,
            enable_dep_gen=pass_dfx.enable_dep_gen,
            enable_scope_stats=pass_dfx.enable_scope_stats,
            config=config,
        )

    def _capture_deps() -> None:
        # Compiled-program path: live args may be device-resident and cannot
        # cross the process boundary, so the child rebuilds zero tensors of the
        # recorded shapes plus the exact scalars (graph is structural).
        assert dfx_dir is not None  # swimlane-on implies dfx.any() -> dfx_dir set
        # Reject worker conflicts before _build_args_spec writes any host tensors.
        ring_overrides = _ring_config.capture_overrides(
            level=level,
            platform=platform,
            device_id=device_id,
            runtime=runtime_name,
            require_sdma=enable_sdma,
            config=config,
        )
        run_id = uuid.uuid4().hex
        _capture_deps_subprocess(
            {
                "mode": "argspec",
                **({"prebuilt": str(artifact_runtime.directory)} if artifact_runtime is not None else {}),
                "args": _build_args_spec(args, dfx_dir, run_id),
                "work_dir": str(work_dir),
                "platform": platform,
                "device_id": device_id,
                "dfx_dir": str(dfx_dir),
                "level": level,
                "calendar_pgo_mode": config.calendar_pgo_mode if config is not None else 0,
                "ring_overrides": ring_overrides,
            },
            dfx_dir,
            run_id,
        )

    # When swimlane is on (onboard), capture deps.json in a subprocess first,
    # then run the clean-timing swimlane pass in-process (see _execute_dfx_passes).
    previous = _dfx_executions(dfx_dir)
    _execute_dfx_passes(_run_pass, _capture_deps, dfx, platform)

    # Collect DFX artefacts after execution (no-op when dfx_dir is None).
    # Original ``dfx`` drives collection so swimlane conversion auto-joins
    # ``deps.json`` and the deps-render hint fires only on explicit dep_gen.
    if dfx_dir is not None:
        if artifact_runtime is None:
            _collect_dfx_artifacts(dfx_dir, platform, dfx, previous)
        else:
            _collect_dfx_artifacts(
                dfx_dir, platform, dfx, previous, prebuilt_directory=artifact_runtime.directory
            )


_EXECUTE_COMPILED_DEPRECATION = (
    "pypto.runtime.execute_compiled is deprecated; reconstruct the artifact and "
    "call it: ir.CompiledProgram.from_dir(work_dir)(*args, config=cfg). Fold this "
    "call's explicit platform / device_id / dfx into cfg first. "
    "The directory-driven function will be removed in a future release."
)


def execute_compiled(  # noqa: PLR0913
    work_dir: str | Path,
    args: "list[torch.Tensor | DeviceTensor | _SimpleCData[Any]]",
    *,
    platform: str,
    device_id: int,
    dfx: DfxOptions = DfxOptions(),
    level: int = 2,
    aicpu_thread_num: int | None = None,
    analyze_auto_scopes_for_deps: bool = False,
    config: RunConfig | None = None,
) -> None:
    """Deprecated. Dispatch a build directory without recompiling.

    :meth:`pypto.ir.CompiledProgram.from_dir` rebuilds the same handle from the
    same directory and dispatches it through the same code path. **The two
    disagree on precedence, so the migration is not a plain rename.** Here, an
    explicit ``platform`` / ``device_id`` / ``dfx`` wins and ``config`` supplies
    ring sizes and Calendar PGO. On the artifact path a supplied ``config`` is
    the sole source of all three, including ``platform``,
    which then shadows ``from_dir(platform=...)``. Since ``RunConfig.platform``
    defaults to ``"a2a3sim"``, dropping the explicit arguments would silently
    move the run to the simulator. Fold them into the config instead::

        # before -- explicit args win; ``cfg`` supplies ring sizes and Calendar PGO
        execute_compiled(work_dir, args, platform="a2a3", device_id=0, config=cfg)

        # after -- ``cfg`` carries every execution setting
        from pypto.backend import BackendType
        from pypto.runtime import ExecutionMode

        cfg = dataclasses.replace(
            cfg, backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD, device_id=0,
        )
        ir.CompiledProgram.from_dir(work_dir)(*args, config=cfg)

    The runtime reads the DFX toggles from ``RunConfig`` on every dispatch.
    Omit the deprecated ``aicpu_thread_num`` argument. Simpler selects the
    thread count automatically. The target passed to
    ``from_dir(backend_type=..., execution_mode=...)`` applies to a call made
    *without* a config.

    Emits a :class:`DeprecationWarning` and forwards to the same implementation
    the artifact path uses. Behaviour of this function is unchanged; only the
    name is going away.
    """
    warnings.warn(_EXECUTE_COMPILED_DEPRECATION, DeprecationWarning, stacklevel=2)
    _execute_compiled(
        work_dir,
        args,
        platform=platform,
        device_id=device_id,
        dfx=dfx,
        level=level,
        aicpu_thread_num=aicpu_thread_num,
        analyze_auto_scopes_for_deps=analyze_auto_scopes_for_deps,
        config=config,
    )
