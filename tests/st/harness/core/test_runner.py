# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
Test runner for executing PTO test cases.

Orchestrates the full test execution pipeline:
1. Get program from test case (@pl.program or IRBuilder)
2. Generate kernel and orchestration code via PyPTO ir.compile()
3. Generate golden.py
4. Execute via simpler's CodeRunner
5. Validate results
"""

import fcntl
import json
import logging
import math
import os
import queue
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from pypto import ir, passes
from pypto._target import _parse_platform
from pypto.backend import (
    BackendType,
    get_backend_type,
    is_backend_configured,
    reset_for_testing,
    set_backend_type,
)
from pypto.ir.pass_manager import OptimizationStrategy
from pypto.pypto_core import LogLevel, _set_thread_log_level
from pypto.pypto_core.passes import MemoryPlanner
from pypto.runtime.golden_writer import (
    _data_dir_has_files,
    _materialize_tensors,
    generate_golden_source,
)
from pypto.runtime.runner import (
    DfxOptions,
    RunConfig,
    RunResult,
    _execute_golden_case,
    validate_persisted_outputs,
)
from pypto.runtime.tensor_spec import TensorSpec as RuntimeTensorSpec

from harness.core.case import top_distributed_orchestrator
from harness.core.environment import activated_shell_command
from harness.core.harness import PTOTestCase, platform_to_backend
from harness.core.kernel_source import TensorDescriptor
from harness.core.kernel_source import program_build_lock as _get_program_lock
from harness.ready_batches import ReadyBatches

# tests/st/harness/core/test_runner.py -> tests/st/ -> project root
_ST_DIR = Path(__file__).parent.parent.parent
_PROJECT_ROOT = _ST_DIR.parent.parent
_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pipeline state (compile pool → device pool)
# ---------------------------------------------------------------------------
#
# Replaces the old "compile-everything then run-everything" two-phase model.
# A compile pool of ``--precompile-workers`` threads fuses IR compile + golden
# generation + .so build into one task per test case.  As each compile future
# completes, an execute pool (sized to the number of devices in --device)
# picks the case up and dispatches it onto the next free device from the
# DevicePool.  Pytest's per-item loop then calls ``TestRunner.run`` which
# blocks on the matching execute future and returns the cached RunResult.

# cache_key → Future[CompileArtifact] populated in start_pipeline().
# TestRunner.run blocks on the compile future, rewrites golden.py with the
# real RunConfig, then submits the execute task itself.  This keeps execute
# work synchronised with pytest's per-item lifecycle so (a) RunConfig
# tolerances reach golden.py and (b) C++ stdout from execute lands in the
# right test's capture window.
_compile_futures: dict[str, Future] = {}

# cache_key → (batch Future, work_dir) for the task-submit BATCH device run.
# In task-submit mode the device runs are NOT submitted one task-submit task per
# artifact (that pays the torch/pypto import + NPU init per artifact — a huge
# cold-start cost).  Instead a background submitter groups every compiled
# artifact into batches of ``--execute-batch-size`` and submits ONE task-submit
# task per batch; that task runs the whole batch in a single hot process,
# reusing one ChipWorker device session (execute_artifact --batch-manifest).
# The batch Future resolves to ``{str(work_dir): (ok, error, device)}``;
# TestRunner.run awaits it, picks out this case, and validates the persisted
# outputs with the test's real tolerance.  ``_batches_ready`` is set once the
# submitter has assigned every case to a batch.
_case_to_batch: dict[str, "tuple[Future, Path]"] = {}
_batches_ready = threading.Event()

# Per-batch device-run stats for the end-of-session summary: one entry per
# submitted batch, ``(batch_name, n_ok, n_total, device)``. Appended from the
# execute-pool thread in _run_batch_via_task_submit (list.append is GIL-atomic).
# Surfaced by execution_summary_lines() in pytest_terminal_summary so the user
# can see batching happened and how the runs spread across the borrowed cards
# (otherwise invisible — the per-artifact markers are suppressed for a clean log).
_batch_stats: "list[tuple[str, int, int, int | None]]" = []

# cache_key → device id actually used by the execute task.  Read by
# TestRunner.run after exec_fut.result() and forwarded to the _report_device
# fixture via _last_device.
_executed_device: dict[str, int] = {}

# Device runs already scheduled, keyed the same way as the compile cache, each
# with the tolerance its golden.py was written for.
#
# Several test functions may declare one case -- a swimlane group asserts a
# dozen different things about a single profiled run. Without this they would
# each schedule their own execution of an artifact that is already shared, so
# the group costs a device run per assertion. The task-submit path has never had
# that problem: `_case_to_batch` hands every test sharing a case the same batch
# future. This gives the device-pool path the same property.
_execute_futures: "dict[str, tuple[Future, tuple[float, float]]]" = {}
_execute_futures_lock = threading.Lock()
_exec_dfx_by_key: dict[str, DfxOptions] = {}
_prepared_executed: set[str] = set()
_inline_exec_dirs: dict[str, Path] = {}
_temp_inline_dirs: list[Path] = []
_exec_dir_lock = threading.Lock()
_golden_write_lock = threading.Lock()
_EXEC_DIR_SKIP_NAMES = frozenset(
    {"runs", "data", "dfx_outputs", "golden.py", "execute.log", ".runs.lock", ".golden.lock"}
)

# Single-slot stash of the device id the most-recently-resolved test ran on.
# pytest's item loop is single-threaded, so one slot is enough: TestRunner.run
# writes, _report_device fixture reads.
_last_device: dict[str, int | None] = {"value": None}

# Session-scoped pipeline resources, set up by start_pipeline() and torn down
# by shutdown_pipeline() from pytest_sessionfinish.
_device_pool: "queue.Queue[int] | None" = None
_execute_pool: ThreadPoolExecutor | None = None
_compile_pools: list[ThreadPoolExecutor] = []
_pipeline_ctx: dict = {}
_pipeline_pid: int | None = None
_submitter_thread: threading.Thread | None = None

# Upper bound on the task-submit execute pool size.  In task-submit mode every
# case's device run is submitted at once (task-submit schedules them), so the
# pool tracks the case count; this caps the thread / task-submit-client count on
# very large suites (the excess simply queues in the pool, then task-submit).
_MAX_TASK_SUBMIT_INFLIGHT = 512

# Concurrent device runs allowed on the local device-pool path. 0 means "as many
# as ``--device`` names"; a positive value caps it below that.
_DEFAULT_EXECUTE_WORKERS = 0

# set_backend_type is called once per backend-type group before the thread pool
# starts.  Only the program build needs serialisation, under the shared
# ``program_build_lock`` imported above (which owns the rationale); ir.compile()
# writes to isolated dirs and runs concurrently.


@dataclass(frozen=True)
class CompileOverrides:
    """Resolved ``@pytest.mark.compile(...)`` knobs and explicit override keys for a test item."""

    strategy: OptimizationStrategy = OptimizationStrategy.Default
    memory_planner: MemoryPlanner | None = None
    enable_pypto_l0c_double_buffer: bool | None = None
    enable_buffer_ir: bool = True
    codegen_only: bool = False
    dump_passes: bool = False
    sync_strategy: passes.AutoSyncStrategy | None = None
    enable_software_pipeline: bool | None = None
    runtime: passes.RuntimeKind | None = None
    num_sub_workers: int = 0
    aicpu_thread_num: int = 0
    urma_debug_checks: bool | None = None
    explicit_keys: frozenset[str] = frozenset()


def bind_compile_overrides(test_case: Any, overrides: CompileOverrides | None) -> None:
    """Attach per-item explicit ``@pytest.mark.compile(...)`` overrides onto *test_case*."""
    if overrides is not None and overrides.explicit_keys:
        test_case._compile_overrides = overrides


def bind_multi_card(test_case: Any, multi_card: int | None) -> None:
    """Attach per-item ``@pytest.mark.multi_card(n)`` device count onto *test_case*."""
    if multi_card is not None:
        test_case._bound_multi_card = multi_card


def _with_work_dir(result: RunResult, work_dir: Path | None) -> RunResult:
    """Attach *work_dir* onto *result* so ``CaseRun.work_dir`` always resolves to a ``Path``."""
    if work_dir is not None:
        object.__setattr__(result, "_work_dir", work_dir)
    return result


def _effective_compile_overrides(
    test_case: Any, explicit: CompileOverrides | None = None
) -> CompileOverrides | None:
    if explicit is not None and explicit.explicit_keys:
        return explicit
    attached = getattr(test_case, "_compile_overrides", None)
    if isinstance(attached, CompileOverrides) and attached.explicit_keys:
        return attached
    return None


def _cache_key(
    tc: PTOTestCase,
    resolved_platform: str | None = None,
    session_memory_planner: MemoryPlanner | None = None,
    compile_overrides: CompileOverrides | None = None,
    *,
    session_software_pipeline: bool = False,
) -> str:
    """Key the test name, platform, planner and optional Buffer representation.

    The cache key is anchored to the *resolved* platform so that the
    pre-compilation cache, the binary cache and the executor all agree on
    which toolchain a given artifact was produced for. Resolution order:

    1. ``resolved_platform`` (the value returned by :func:`_resolve_platform`
       for the current session). Callers should pass it whenever they have it.
    2. ``tc.get_platform()``, for a case that pinned a platform itself or was
       bound to its item's platform by :func:`_bind_item_platform`.

    Raises:
        ValueError: Neither is available. Keying an artifact without a platform
            would let two architectures share one compile.
    """
    if not resolved_platform:
        try:
            resolved_platform = tc.get_platform()
        except AttributeError:
            resolved_platform = None
    if not resolved_platform:
        raise ValueError(f"cannot key an artifact for {tc.get_name()}: no platform resolved or bound")
    planner = _resolve_case_memory_planner(tc, session_memory_planner, compile_overrides)
    planner_tag = planner.name.lower() if planner is not None else "default"
    sw_pipe = _resolve_case_software_pipeline(tc, compile_overrides)
    eff_sw = sw_pipe if sw_pipe is not None else (True if session_software_pipeline else None)
    representation = (
        "@buffer_ir" if _case_uses_buffer_ir(tc, compile_overrides, enable_software_pipeline=eff_sw) else ""
    )
    strategy = _resolve_case_strategy(tc, compile_overrides)
    strategy_tag = (
        f"@{strategy.name.lower()}"
        if strategy is not None and strategy != OptimizationStrategy.Default
        else ""
    )
    l0c_db = _resolve_case_l0c_double_buffer(tc, compile_overrides)
    l0c_tag = f"@l0cdb{int(l0c_db)}" if l0c_db is not None else ""
    cg_tag = "@cgonly" if _case_is_codegen_only(tc, compile_overrides) else ""
    dp_tag = "@dumppasses" if _case_dumps_passes(tc, compile_overrides) else ""
    checks = _resolve_urma_checks(tc, compile_overrides)
    urma_tag = f"@urma_checks{int(checks)}" if checks is not None else ""
    sync = _resolve_case_sync_strategy(tc, compile_overrides)
    sync_tag = f"@sync_{sync.name.lower()}" if sync is not None else ""
    sw_tag = f"@swpipe{int(eff_sw)}" if eff_sw is not None else ""
    rt = _resolve_case_runtime(tc, compile_overrides)
    rt_tag = f"@rt_{passes.runtime_kind_to_name(rt)}" if rt is not None else ""
    subw = _resolve_case_num_sub_workers(tc, compile_overrides)
    subw_tag = f"@subw{subw}" if subw else ""
    aicpu = _resolve_case_aicpu_thread_num(tc, compile_overrides)
    aicpu_tag = f"@aicpu{aicpu}" if aicpu else ""
    mc = _resolve_case_multi_card(tc)
    mc_tag = f"@mc{mc}" if mc is not None else ""
    return (
        f"{tc.get_name()}@{resolved_platform}@{planner_tag}{representation}"
        f"{strategy_tag}{l0c_tag}{cg_tag}{dp_tag}{sync_tag}{sw_tag}{rt_tag}{subw_tag}{aicpu_tag}{mc_tag}{urma_tag}"
    )


def _extract_case_dfx(tc: Any) -> DfxOptions | None:
    """Return any explicit per-case :class:`DfxOptions` carried by a legacy ``PTOTestCase``."""
    getter = getattr(tc, "get_dfx_options", None)
    if callable(getter):
        dfx = getter()
        if isinstance(dfx, DfxOptions):
            return dfx
    cfg_dfx_fn = getattr(getattr(tc, "config", None), "dfx_options", None)
    if callable(cfg_dfx_fn):
        cfg_dfx = cfg_dfx_fn()
        if isinstance(cfg_dfx, DfxOptions) and cfg_dfx.any():
            return cfg_dfx
    return None


def _resolve_case_dfx(tc: Any, base_dfx: DfxOptions | None = None) -> DfxOptions:
    """Resolve effective :class:`DfxOptions` for *tc* over *base_dfx*.

    ``Case`` carries no DFX settings (DFX is configured via
    ``@pytest.mark.dfx(...)`` or CLI flags). Legacy ``PTOTestCase`` subclasses
    that pass ``RunConfig(enable_...)`` still merge non-zero / ``True`` fields
    over *base_dfx*.
    """
    base = base_dfx if isinstance(base_dfx, DfxOptions) else DfxOptions()
    case_dfx = _extract_case_dfx(tc)
    if case_dfx is None:
        return base
    return DfxOptions(
        enable_chip_swimlane=case_dfx.enable_chip_swimlane or base.enable_chip_swimlane,
        enable_dump_args=case_dfx.enable_dump_args or base.enable_dump_args,
        enable_pmu=case_dfx.enable_pmu or base.enable_pmu,
        enable_dep_gen=case_dfx.enable_dep_gen or base.enable_dep_gen,
        enable_scope_stats=case_dfx.enable_scope_stats or base.enable_scope_stats,
    )


def _dfx_run_tag(dfx: DfxOptions | None) -> str:
    """Return a deterministic Stage 2 execution directory tag, or ``""`` when off."""
    if dfx is None or not dfx.any():
        return ""
    return (
        f"dfx_sw{dfx.enable_chip_swimlane}"
        f"_da{dfx.enable_dump_args}"
        f"_pmu{dfx.enable_pmu}"
        f"_dep{int(dfx.enable_dep_gen)}"
        f"_sc{int(dfx.enable_scope_stats)}"
    )


def _exec_cache_key(cache_k: str, dfx: DfxOptions | None) -> str:
    """Combine Stage 1 *cache_k* with Stage 2 *dfx* tag for execution isolation."""
    tag = _dfx_run_tag(dfx)
    return f"{cache_k}@{tag}" if tag else cache_k


def _symlink_if_missing(link_path: Path, target: Path) -> None:
    if link_path.exists() or link_path.is_symlink():
        return
    try:
        link_path.symlink_to(target)
    except FileExistsError:
        pass


def _execution_work_dir(compiled_work_dir: Path, dfx: DfxOptions | None) -> Path:
    """Materialize and return the Stage 2 execution view for *(compiled_work_dir, dfx)*."""
    tag = _dfx_run_tag(dfx)
    if not tag:
        return compiled_work_dir
    exec_dir = compiled_work_dir / "runs" / tag
    with _exec_dir_lock, (compiled_work_dir / ".runs.lock").open("a") as flock_fh:
        fcntl.flock(flock_fh, fcntl.LOCK_EX)
        exec_dir.mkdir(parents=True, exist_ok=True)
        if (compiled_work_dir / "kernel_config.py").exists():
            (compiled_work_dir / "cache").mkdir(exist_ok=True)
        for entry in compiled_work_dir.iterdir():
            if entry.name in _EXEC_DIR_SKIP_NAMES or entry.name.startswith(".execute"):
                continue
            _symlink_if_missing(exec_dir / entry.name, Path("..") / ".." / entry.name)
        src_golden = compiled_work_dir / "golden.py"
        dst_golden = exec_dir / "golden.py"
        if src_golden.is_file() and not dst_golden.exists():
            tmp_golden = exec_dir / f".golden.py.{os.getpid()}.{threading.get_ident()}.tmp"
            shutil.copy2(src_golden, tmp_golden)
            tmp_golden.replace(dst_golden)
        src_data = compiled_work_dir / "data"
        if src_data.is_dir():
            dst_data = exec_dir / "data"
            dst_data.mkdir(exist_ok=True)
            for sub in ("in", "out"):
                if (src_data / sub).exists():
                    _symlink_if_missing(dst_data / sub, Path("..") / ".." / ".." / "data" / sub)
    return exec_dir


def _case_uses_buffer_ir(
    test_case: PTOTestCase,
    compile_overrides: CompileOverrides | None = None,
    *,
    enable_software_pipeline: bool | None = None,
) -> bool:
    """Keep older duck-typed cases on their existing compile path unless overridden by marker."""
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "enable_buffer_ir" in ovr.explicit_keys:
        return ovr.enable_buffer_ir
    eff_sw = (
        enable_software_pipeline
        if enable_software_pipeline is not None
        else _resolve_case_software_pipeline(test_case, compile_overrides)
    )
    if eff_sw is True and not getattr(test_case, "_bound_enable_buffer_ir_explicit", False):
        return False
    getter = getattr(test_case, "get_enable_buffer_ir", None)
    return getter is not None and getter() is True


def _case_is_codegen_only(test_case: Any, compile_overrides: CompileOverrides | None = None) -> bool:
    """Return True when per-item ``@pytest.mark.compile(codegen_only=True)`` is active."""
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "codegen_only" in ovr.explicit_keys:
        return ovr.codegen_only
    getter = getattr(test_case, "get_codegen_only", None)
    return (getter() is True) if callable(getter) else False


def _case_dumps_passes(test_case: Any, compile_overrides: CompileOverrides | None = None) -> bool:
    """Return True when per-item ``@pytest.mark.compile(dump_passes=True)`` is active."""
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "dump_passes" in ovr.explicit_keys:
        return ovr.dump_passes
    getter = getattr(test_case, "get_dump_passes", None)
    return (getter() is True) if callable(getter) else False


def _case_is_stage1_only(test_case: Any) -> bool:
    """Return True only when *test_case* explicitly carries ``_stage1_only is True``."""
    return getattr(test_case, "_stage1_only", False) is True


def _resolve_case_strategy(
    test_case: PTOTestCase, compile_overrides: CompileOverrides | None = None
) -> OptimizationStrategy:
    """Resolve ``OptimizationStrategy`` with ``@pytest.mark.compile`` beating legacy getters."""
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "strategy" in ovr.explicit_keys:
        return ovr.strategy
    getter = getattr(test_case, "get_strategy", None)
    strategy = getter() if callable(getter) else None
    return strategy if strategy is not None else OptimizationStrategy.Default


def _resolve_case_l0c_double_buffer(
    test_case: PTOTestCase, compile_overrides: CompileOverrides | None = None
) -> bool | None:
    """Resolve ``enable_pypto_l0c_double_buffer`` with ``@pytest.mark.compile`` beating legacy getters."""
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "enable_pypto_l0c_double_buffer" in ovr.explicit_keys:
        return ovr.enable_pypto_l0c_double_buffer
    getter = getattr(test_case, "get_enable_pypto_l0c_double_buffer", None)
    return getter() if callable(getter) else None


def _resolve_urma_checks(test_case: Any, compile_overrides: CompileOverrides | None) -> bool | None:
    # The precompile worker sees the bound case, not the parent thread's context.
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "urma_debug_checks" in ovr.explicit_keys:
        return ovr.urma_debug_checks
    getter = getattr(test_case, "get_urma_debug_checks", None)
    return getter() if callable(getter) else None


def _resolve_case_sync_strategy(
    test_case: Any, compile_overrides: CompileOverrides | None = None
) -> passes.AutoSyncStrategy | None:
    """Resolve ``sync_strategy`` from ``@pytest.mark.compile`` or case config."""
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "sync_strategy" in ovr.explicit_keys:
        return ovr.sync_strategy
    getter = getattr(test_case, "get_sync_strategy", None)
    if callable(getter):
        val = getter()
        if isinstance(val, passes.AutoSyncStrategy):
            return val
    cfg_val = getattr(getattr(test_case, "config", None), "sync_strategy", None)
    return cfg_val if isinstance(cfg_val, passes.AutoSyncStrategy) else None


def _resolve_case_software_pipeline(
    test_case: Any, compile_overrides: CompileOverrides | None = None
) -> bool | None:
    """Resolve ``enable_software_pipeline`` from ``@pytest.mark.compile`` or case config."""
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "enable_software_pipeline" in ovr.explicit_keys:
        return ovr.enable_software_pipeline
    getter = getattr(test_case, "get_enable_software_pipeline", None)
    if callable(getter):
        val = getter()
        if type(val) is bool:
            return val
    cfg_val = getattr(getattr(test_case, "config", None), "enable_software_pipeline", None)
    return cfg_val if type(cfg_val) is bool else None


def _resolve_case_runtime(
    test_case: Any, compile_overrides: CompileOverrides | None = None
) -> passes.RuntimeKind | None:
    """Resolve ``runtime`` (:class:`RuntimeKind`) from ``@pytest.mark.compile`` or case bindings."""
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "runtime" in ovr.explicit_keys:
        return ovr.runtime
    getter = getattr(test_case, "get_runtime", None)
    if callable(getter):
        val = getter()
        if isinstance(val, passes.RuntimeKind):
            return val
    return None


def _resolve_case_num_sub_workers(test_case: Any, compile_overrides: CompileOverrides | None = None) -> int:
    """Resolve ``num_sub_workers`` for L3+ distributed compilation and execution."""
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "num_sub_workers" in ovr.explicit_keys:
        return ovr.num_sub_workers
    getter = getattr(test_case, "get_num_sub_workers", None)
    if callable(getter):
        val = getter()
        if type(val) is int:
            return val
    return 0


def _resolve_case_aicpu_thread_num(test_case: Any, compile_overrides: CompileOverrides | None = None) -> int:
    """Resolve ``aicpu_thread_num`` for L3+ distributed compilation and execution."""
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "aicpu_thread_num" in ovr.explicit_keys:
        return ovr.aicpu_thread_num
    getter = getattr(test_case, "get_aicpu_thread_num", None)
    if callable(getter):
        bound_val = getter()
        if type(bound_val) is int and bound_val:
            return bound_val
    cfg_val = getattr(getattr(test_case, "config", None), "aicpu_thread_num", None)
    return cfg_val if type(cfg_val) is int else 0


def _resolve_case_multi_card(test_case: Any) -> int | None:
    """Return the bound ``@pytest.mark.multi_card(n)`` rank count, or ``None``."""
    getter = getattr(test_case, "get_multi_card", None)
    if callable(getter):
        bound = getter()
        if type(bound) is int:
            return bound
    direct = getattr(test_case, "_bound_multi_card", None)
    if type(direct) is int:
        return direct
    return _current_item_multi_card["value"]


def _is_distributed_program(program: Any) -> bool:
    """Return True when *program* contains an L3+ hierarchy function."""
    if not isinstance(program, ir.Program):
        return False
    return top_distributed_orchestrator(program) is not None or any(
        f.level is not None and ir.level_to_linqu_level(f.level) >= 3 for f in program.functions.values()
    )


def _is_distributed_artifact_dir(work_dir: Path) -> bool:
    """Return True when *work_dir* holds an L3+ ``distributed_meta.json`` artifact."""
    return (work_dir / "distributed_meta.json").is_file()


def _static_dynamic_leading_rank_count(test_case: Any, program: ir.Program) -> int | None:
    """Derive a dynamic leading rank count from static ``inputs`` descriptors without Torch allocation."""
    import torch  # noqa: PLC0415
    from pypto.ir.param_info import _extract_func_param_infos  # noqa: PLC0415

    top_orch = top_distributed_orchestrator(program)
    if top_orch is None:
        return None
    raw_inputs = getattr(test_case, "inputs", None)
    if not isinstance(raw_inputs, dict):
        return None
    param_infos, _, _ = _extract_func_param_infos(top_orch, host_entry=True)
    for info in param_infos:
        if info.shape is None or not info.shape or info.shape[0] != -1:
            continue
        val = raw_inputs.get(info.name)
        if isinstance(val, TensorDescriptor) and len(val.shape) == len(info.shape) and val.shape[0] >= 1:
            return int(val.shape[0])
        if isinstance(val, torch.Tensor) and len(val.shape) == len(info.shape) and int(val.shape[0]) >= 1:
            return int(val.shape[0])
    return None


def _resolve_compile_rank_count(test_case: Any, program: ir.Program) -> int:
    """Resolve Stage 1 placeholder rank count for an L3+ program."""
    mc = _resolve_case_multi_card(test_case)
    if mc is not None:
        return mc
    dyn_ranks = _static_dynamic_leading_rank_count(test_case, program)
    if dyn_ranks is not None:
        return dyn_ranks
    return 1


def _discover_leaf_chip_dirs(work_dir: Path) -> list[Path]:
    """Recursively discover chip directories containing ``kernel_config.py`` under ``next_levels/``."""
    next_levels = work_dir / "next_levels"
    if not next_levels.is_dir():
        return []
    return [kc.parent for kc in sorted(next_levels.rglob("kernel_config.py"))]


def _prebuild_distributed_chips(work_dir: Path, resolved_platform: str) -> None:
    """Prebuild all leaf chip C++ binaries under ``next_levels/`` card-free on CPU."""
    chip_dirs = _discover_leaf_chip_dirs(work_dir)
    if not chip_dirs:
        return
    from pypto.runtime.device_runner import _compile_and_assemble  # noqa: PLC0415

    for chip_dir in chip_dirs:
        _compile_and_assemble(chip_dir, resolved_platform)


def _verify_compiled_artifacts(
    work_dir: Path,
    test_name: str,
    *,
    is_distributed: bool,
    codegen_only: bool,
) -> None:
    """Verify expected codegen outputs exist in *work_dir* for L2 or L3+ builds."""
    if is_distributed or _is_distributed_artifact_dir(work_dir):
        if not (work_dir / "distributed_meta.json").is_file():
            raise ValueError(f"No distributed_meta.json generated for {test_name}")
        if not (work_dir / "orchestration" / "host_orch.py").is_file():
            raise ValueError(f"No distributed host_orch.py generated for {test_name}")
        return

    # External kernels are referenced in the manifest at their original path
    # (not copied into the artifact), so accept them even when no kernel .cpp is
    # generated under kernels/.
    config_path = work_dir / "kernel_config.py"
    kernels_in_manifest = config_path.exists() and '"func_id"' in config_path.read_text()
    has_kernel_sources = bool(list((work_dir / "kernels").rglob("*.cpp"))) or (
        codegen_only and bool(list((work_dir / "kernels").rglob("*.pto")))
    )
    if not has_kernel_sources and not kernels_in_manifest:
        raise ValueError(f"No kernels generated for {test_name}")
    if not list((work_dir / "orchestration").glob("*.cpp")):
        raise ValueError(
            f"No orchestration generated for {test_name}. "
            "Ensure your @pl.program includes an orchestration function "
            "(decorated with @pl.function(type=pl.FunctionType.Orchestration))."
        )


def _coalesce(*values: Any) -> Any:
    """Return the first non-``None`` value in *values*, or ``None``."""
    return next((v for v in values if v is not None), None)


def _compile_case_program(test_case: PTOTestCase, program: ir.Program, **kwargs: Any) -> Any:
    """Apply the case's representation and compile knobs in the thread that compiles it.

    A parent-thread PassContext cannot configure the precompile pool. Capture
    the actual final pass output so numerical success cannot hide a legacy run.
    """
    compile_overrides: CompileOverrides | None = kwargs.pop("compile_overrides", None)
    codegen_only = bool(kwargs.pop("codegen_only", False)) or _case_is_codegen_only(
        test_case, compile_overrides
    )

    final_program: ir.Program | None = None

    def capture_final(_pass: passes.Pass, transformed: ir.Program) -> None:
        nonlocal final_program
        final_program = transformed

    outer = passes.PassContext.current()
    instruments = list(outer.get_instruments()) if outer is not None else []
    instruments.append(passes.CallbackInstrument(after_pass=capture_final, name="BufferAcceptance"))

    planner = _coalesce(
        kwargs.pop("memory_planner", None),
        outer.get_memory_planner() if outer is not None else None,
        MemoryPlanner.PYPTO,
    )
    l0c_db = _coalesce(
        kwargs.pop("enable_pypto_l0c_double_buffer", None),
        _resolve_case_l0c_double_buffer(test_case, compile_overrides),
        outer.get_enable_pypto_l0c_double_buffer() if outer is not None else None,
        False,
    )
    sw_pipe = _coalesce(
        kwargs.pop("enable_software_pipeline", None),
        _resolve_case_software_pipeline(test_case, compile_overrides),
        outer.get_enable_software_pipeline() if outer is not None else None,
        False,
    )
    enabled = _case_uses_buffer_ir(test_case, compile_overrides, enable_software_pipeline=sw_pipe)
    rt_kind = _coalesce(
        kwargs.pop("runtime", None),
        _resolve_case_runtime(test_case, compile_overrides),
        outer.get_runtime() if outer is not None else None,
        passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER,
    )
    sync_strat = _coalesce(
        kwargs.pop("sync_strategy", None),
        _resolve_case_sync_strategy(test_case, compile_overrides),
        outer.get_sync_strategy() if outer is not None else None,
        passes.AutoSyncStrategy.EVENT,
    )

    if codegen_only and "skip_ptoas" not in kwargs:
        from pypto.jit.decorator import _ptoas_available  # noqa: PLC0415

        if not _ptoas_available():
            kwargs["skip_ptoas"] = True

    if _is_distributed_program(program) and "distributed_config" not in kwargs:
        from pypto.ir.distributed_compiled_program import DistributedConfig  # noqa: PLC0415

        n_ranks = _resolve_compile_rank_count(test_case, program)
        kwargs["distributed_config"] = DistributedConfig(
            device_ids=list(range(n_ranks)),
            num_sub_workers=_resolve_case_num_sub_workers(test_case, compile_overrides),
            runtime=passes.runtime_kind_to_name(rt_kind),
            aicpu_thread_num=_resolve_case_aicpu_thread_num(test_case, compile_overrides),
        )

    if outer is not None:
        vlevel = outer.get_verification_level()
        dphase = outer.get_diagnostic_phase()
        disabled_diag = outer.get_disabled_diagnostics()
        report_hw_loops = outer.get_report_hardware_loops()
    else:
        vlevel = passes.get_default_verification_level()
        dphase = passes.get_default_diagnostic_phase()
        disabled_diag = passes.DiagnosticCheckSet()
        disabled_diag.insert(passes.DiagnosticCheck.UnusedControlFlowResult)
        report_hw_loops = False

    with passes.PassContext(
        instruments,
        verification_level=vlevel,
        diagnostic_phase=dphase,
        disabled_diagnostics=disabled_diag,
        memory_planner=planner,
        enable_pypto_l0c_double_buffer=l0c_db,
        runtime=rt_kind,
        enable_buffer_ir=enabled,
        enable_software_pipeline=sw_pipe,
        report_hardware_loops=report_hw_loops,
        sync_strategy=sync_strat,
        urma_debug_checks=_coalesce(
            _resolve_urma_checks(test_case, compile_overrides),
            passes.PassContext.current_urma_debug_checks(),
        ),
    ):
        compiled = ir.compile(program, **kwargs)

    if not enabled:
        return compiled

    if final_program is None:
        raise ValueError(f"Buffer case {test_case.get_name()} produced no final pass output")
    devices = [f for f in final_program.functions.values() if ir.is_incore_type(f.func_type)]
    if (not devices and not _is_distributed_program(final_program)) or any(
        f.ir_stage != ir.FunctionIRStage.Buffer
        and ("buffer_ir_selected" not in f.attrs or f.attrs["buffer_ir_selected"])
        for f in devices
    ):
        raise ValueError(f"Buffer case {test_case.get_name()} did not select/convert every device function")
    if devices:
        receipt = Path(kwargs["output_dir"]) / "buffer_ir.msgpack"
        receipt.write_bytes(ir.serialize(final_program))
    return compiled


# The platform and effective DFX of the item pytest is currently setting up or
# running, published by ``pytest_runtest_setup`` so module-level helpers like
# ``artifact_work_dir`` and standalone ``TestRunner()`` instances agree with the
# active item's function-scoped ``test_config`` and ``test_runner`` fixtures.
_current_item_platform: dict[str, str | None] = {"value": None}
_current_item_dfx: dict[str, DfxOptions | None] = {"value": None}
_current_item_compile: dict[str, CompileOverrides | None] = {"value": None}
_current_item_multi_card: dict[str, int | None] = {"value": None}
_current_item_precompile_cases: dict[str, tuple[Any, ...]] = {"value": ()}
_current_item_stages: dict[str, tuple[str, ...] | None] = {"value": None}


def set_current_item_platform(platform: str | None) -> None:
    """Publish (or, with ``None``, retract) the platform of the running item.

    Args:
        platform: The item's platform, or ``None`` between items.
    """
    _current_item_platform["value"] = platform


def set_current_item_dfx(dfx: DfxOptions | None) -> None:
    """Publish (or, with ``None``, retract) the effective DFX of the running item."""
    _current_item_dfx["value"] = dfx


def set_current_item_compile(overrides: CompileOverrides | None) -> None:
    """Publish (or, with ``None``, retract) the ``@pytest.mark.compile`` state of the running item."""
    _current_item_compile["value"] = overrides


def set_current_item_multi_card(multi_card: int | None) -> None:
    """Publish (or, with ``None``, retract) the ``@pytest.mark.multi_card(n)`` count of the running item."""
    _current_item_multi_card["value"] = multi_card


def set_current_item_precompile_cases(cases: tuple[Any, ...]) -> None:
    """Publish (or, with ``()``, retract) the ``@st.precompile(...)`` cases of the running item."""
    _current_item_precompile_cases["value"] = cases


def set_current_item_stages(stages: tuple[str, ...] | None) -> None:
    """Publish (or, with ``None``, retract) the effective ``@pytest.mark.stages(...)`` tuple of the item."""
    _current_item_stages["value"] = stages


def get_current_item_stages() -> tuple[str, ...] | None:
    """Return the effective ``@pytest.mark.stages(...)`` tuple published for the running item."""
    return _current_item_stages["value"]


def _install_backend(backend_type: BackendType) -> None:
    """Install *backend_type* globally for the inline compile that follows.

    ``set_backend_type`` is a process-global one-time setter — idempotent for
    the same value, an error for a different one — so a session that walks the
    platform matrix inside one process (no ``--forked``) has to clear the
    previous backend before installing the next. The inline path is serial on
    the calling thread, so nothing is compiling across the switch.

    The exception is an inline case running *while the pre-compile pipeline is
    alive*: its worker threads compile against the installed backend, so
    clearing it underneath them would race. There the original single-shot
    error is kept, which is what the pipeline's own per-group draining
    (see :func:`start_pipeline`) is designed around.

    Args:
        backend_type: The backend the caller is about to compile for.
    """
    if _compile_pools:
        set_backend_type(backend_type)
        return
    if is_backend_configured() and get_backend_type() != backend_type:
        reset_for_testing()
    set_backend_type(backend_type)


def _bind_item_platform(test_case: PTOTestCase, resolved_platform: str) -> None:
    """Bind *resolved_platform* onto *test_case* before it is compiled.

    The platform is a case's only architecture knob: every compile site derives
    codegen's backend from it through :func:`platform_to_backend`, so an
    artifact can no longer be built for one architecture and executed on
    another. Binding is also what lets the cache key and the compile-pool
    grouping tell one matrix variant from the next.

    Args:
        test_case: The case about to be compiled (mutated: platform bound).
        resolved_platform: The platform resolved for it.

    Raises:
        pytest.UsageError: The case redefines ``get_backend_type``, a knob the
            harness no longer reads.
    """
    if getattr(type(test_case), "get_backend_type", None) is not None:
        raise pytest.UsageError(
            f"{type(test_case).__name__} defines get_backend_type(), which the harness no "
            "longer reads: the backend follows the platform. Delete the override, and if the "
            "case really cannot run on the other architecture say so with "
            '@pytest.mark.platforms("a2a3", "a2a3sim", reason=...) on its tests.'
        )
    test_case.bind_platform(resolved_platform)


def _resolve_platform(config_platform: str, test_case: PTOTestCase | None = None) -> str:
    """Return the platform string used to compile/execute *test_case*.

    The test-case-level platform (set via the ``platform`` constructor arg or
    overridden in :py:meth:`PTOTestCase.get_platform`) takes precedence over
    the platform of the running item, which in turn takes precedence over the
    session-wide ``--platform`` value.  When *test_case* is ``None`` the
    function preserves the historical behaviour of returning ``config_platform``
    so legacy code paths still work.
    """
    if test_case is not None:
        try:
            tc_platform = test_case.get_platform()
        except AttributeError:
            tc_platform = None
        if tc_platform:
            return tc_platform
    item_platform = _current_item_platform["value"]
    if item_platform:
        return item_platform
    return config_platform


def _resolve_case_memory_planner(
    test_case: PTOTestCase,
    session_memory_planner: MemoryPlanner | None,
    compile_overrides: CompileOverrides | None = None,
) -> MemoryPlanner | None:
    """Resolve planner precedence for a system-test compilation.

    An explicit ``@pytest.mark.compile(memory_planner=...)`` override on the
    active test item (including ``None`` / ``"default"``) always wins. Next, a
    test case that deliberately selects a planner (including an explicit
    ``Case.bind_item(memory_planner=None)`` reset) remains authoritative over
    its ``RunConfig``, followed by the session-wide ``--memory-planner``
    override. Returning ``None`` keeps the normal compiler default.
    """
    ovr = _effective_compile_overrides(test_case, compile_overrides)
    if ovr is not None and "memory_planner" in ovr.explicit_keys:
        return ovr.memory_planner
    planner = test_case.get_memory_planner()
    if planner is not None or getattr(test_case, "_bound_memory_planner_explicit", False):
        return planner
    case_config = getattr(test_case, "config", None)
    planner = getattr(case_config, "memory_planner", None)
    if planner is not None:
        return planner
    return session_memory_planner


def _default_work_dir(test_name: str) -> Path:
    """Return the default output path for a saved test: build_output/{testName}_{timestamp}."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return _PROJECT_ROOT / "build_output" / f"{test_name}_{timestamp}"


def _inline_work_dir(config: RunConfig, test_name: str, resolved_platform: str) -> "tuple[Path, bool]":
    """Pick the ``_run_inline`` build directory. Returns ``(work_dir, is_temp)``.

    - ``--save-kernels`` (or explicit ``save_kernels_dir``): a persistent, named directory.
    - otherwise a temp dir retained for the pytest item and cleaned up via fixture finalizer.
      When the case will borrow a card via task-submit, place it under repo-local
      ``build_output`` so cross-user child processes can read it.
    """
    persist_kernels = bool(config.save_kernels_dir) or bool(
        getattr(config, "_cli_save_kernels", config.save_kernels)
    )
    if persist_kernels:
        if config.save_kernels_dir:
            work_dir = Path(config.save_kernels_dir) / test_name
        else:
            work_dir = _default_work_dir(test_name)
        work_dir.mkdir(parents=True, exist_ok=True)
        return work_dir, False
    base_dir: str | None = None
    if _pipeline_ctx.get("inline_via_task_submit") and not resolved_platform.endswith("sim"):
        base = _PROJECT_ROOT / "build_output"
        base.mkdir(parents=True, exist_ok=True)
        base_dir = str(base)
    return Path(tempfile.mkdtemp(prefix=f"pypto_test_{test_name}_", dir=base_dir)), True


_DATA_FILE_COMPUTE_GOLDEN_SRC = (
    "def compute_golden(tensors, params):\n"
    '    """Load pre-computed expected outputs from data/out/."""\n'
    "    for name in __outputs__:\n"
    '        tensors[name][:] = torch.load(_DATA_DIR / "out" / f"{name}.pt", weights_only=True)'
)


def _atomic_save_data_files(tensors: dict[str, Any], directory: Path) -> None:
    """Persist ``{name}.pt`` files atomically so concurrent readers never observe partial files."""
    if not tensors:
        return
    import torch  # noqa: PLC0415

    directory.mkdir(parents=True, exist_ok=True)
    suffix = f"{os.getpid()}.{threading.get_ident()}"
    for name, tensor in tensors.items():
        tmp_pt = directory / f".{name}.pt.{suffix}.tmp"
        torch.save(tensor, tmp_pt)
        tmp_pt.replace(directory / f"{name}.pt")


def _record_prepare_time(name: str, start: float) -> None:
    batches = _pipeline_ctx.get("ready_batches")
    if batches is not None:
        batches.record_time(name, time.monotonic() - start)


def _write_golden_for_test_case(
    test_case: PTOTestCase,
    output_path: Path,
    *,
    compute_expected: bool = True,
) -> None:
    """Materialize input/expected ``.pt`` files and write data-backed ``golden.py`` for *test_case*."""
    import torch  # noqa: PLC0415

    from harness.core.case import Case  # noqa: PLC0415 — avoids a module-level cycle

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output_path.parent / ".golden.lock"
    with _golden_write_lock, lock_path.open("a") as flock_fh:
        fcntl.flock(flock_fh, fcntl.LOCK_EX)
        runtime_specs = [
            RuntimeTensorSpec(
                name=spec.name,
                shape=spec.shape,
                dtype=spec.dtype.torch_dtype,
                init_value=spec.init_value,
                is_output=spec.is_output,
            )
            for spec in test_case.tensor_specs
        ]

        data_dir = output_path.parent / "data"
        out_dir = data_dir / "out"
        canonical_data_dir = out_dir.resolve().parent if out_dir.is_symlink() else data_dir
        has_golden = not isinstance(test_case, Case) or test_case.golden is not None
        should_compute = compute_expected and has_golden
        no_golden_marker = canonical_data_dir / ".no_golden"
        in_specs = [s for s in runtime_specs if not s.is_output or s.init_value is not None]
        has_saved_inputs = all((canonical_data_dir / "in" / f"{s.name}.pt").is_file() for s in in_specs)

        if not _data_dir_has_files(canonical_data_dir, runtime_specs) or (
            should_compute and no_golden_marker.is_file()
        ):
            if has_saved_inputs and should_compute and no_golden_marker.is_file():
                data = {
                    s.name: torch.load(canonical_data_dir / "in" / f"{s.name}.pt", weights_only=True).clone()
                    for s in in_specs
                }
                missing_specs = [s for s in runtime_specs if s.name not in data]
                if missing_specs:
                    data.update(_materialize_tensors(missing_specs))
            else:
                data = _materialize_tensors(runtime_specs)
                in_data = {s.name: data[s.name] for s in in_specs}
                _atomic_save_data_files(in_data, canonical_data_dir / "in")

            if should_compute:
                # Compute golden outputs in memory and save to data/out/
                started = time.monotonic()
                test_case.compute_expected(data)
                _record_prepare_time("golden_worker_sec", started)
                no_golden_marker.unlink(missing_ok=True)
            else:
                canonical_data_dir.mkdir(parents=True, exist_ok=True)
                no_golden_marker.touch()
            out_data = {s.name: data[s.name] for s in runtime_specs if s.is_output}
            _atomic_save_data_files(out_data, canonical_data_dir / "out")

        write_golden_src = generate_golden_source(
            runtime_specs,
            None,
            test_case.config.rtol,
            test_case.config.atol,
            compute_golden_src=_DATA_FILE_COMPUTE_GOLDEN_SRC,
            scalar_specs=test_case.scalar_specs or None,
            use_data_files=True,
        )
        tmp_golden = output_path.parent / f".{output_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_golden.write_text(write_golden_src, encoding="utf-8")
        tmp_golden.replace(output_path)


def _ensure_base_golden(
    test_case: PTOTestCase,
    base_work_dir: Path,
    *,
    compute_expected: bool = True,
) -> None:
    """Materialize Stage 1 ``golden.py`` and ``data/`` on demand (e.g. post-fork)."""
    from harness.core.case import Case  # noqa: PLC0415 — avoids a module-level cycle

    if not isinstance(test_case, (PTOTestCase, Case)):
        return
    has_golden = not isinstance(test_case, Case) or test_case.golden is not None
    out_dir = base_work_dir / "data" / "out"
    canonical_base = out_dir.resolve().parent.parent if out_dir.is_symlink() else base_work_dir
    if compute_expected and has_golden and (canonical_base / "data" / ".no_golden").is_file():
        _write_golden_for_test_case(test_case, canonical_base / "golden.py")
    if not (base_work_dir / "golden.py").is_file():
        if compute_expected:
            _write_golden_for_test_case(test_case, base_work_dir / "golden.py")
        else:
            _write_golden_for_test_case(
                test_case,
                base_work_dir / "golden.py",
                compute_expected=False,
            )
        if canonical_base != base_work_dir and (base_work_dir / "data" / ".no_golden").is_file():
            (base_work_dir / "data" / ".no_golden").unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Pre-compilation helpers
# ---------------------------------------------------------------------------


def _compile_for_cache(  # noqa: PLR0913
    test_case: "PTOTestCase",
    work_dir: Path,
    resolved_platform: str,
    dump_passes: bool,
    analyze_auto_scopes_for_deps: bool,
    session_memory_planner: MemoryPlanner | None = None,
    *,
    codegen_only: bool = False,
    skip_golden: bool = False,
) -> None:
    """Compile one test case into *work_dir* for *resolved_platform*.

    The backend type MUST already be set by the caller before entering the pool.
    Only ``get_program`` is serialised (via ``_get_program_lock``) because the
    ``@pl.program`` decorator is not thread-safe; ``ir.compile`` writes to
    an isolated directory and runs concurrently.
    """
    backend_type = platform_to_backend(resolved_platform)
    with _get_program_lock:
        program = test_case.get_program()
    if program is None:
        raise ValueError(
            f"Test case {test_case.get_name()} must implement get_program() "
            "to return a @pl.program class or ir.Program"
        )
    effective_codegen_only = bool(codegen_only or _case_is_codegen_only(test_case))
    effective_dump_passes = bool(dump_passes or _case_dumps_passes(test_case))
    started = time.monotonic()
    _compile_case_program(
        test_case,
        program,
        output_dir=str(work_dir),
        strategy=_resolve_case_strategy(test_case),
        backend_type=backend_type,
        execution_mode=_parse_platform(resolved_platform)[1],
        dump_passes=effective_dump_passes,
        analyze_auto_scopes_for_deps=analyze_auto_scopes_for_deps,
        memory_planner=_resolve_case_memory_planner(test_case, session_memory_planner),
        enable_pypto_l0c_double_buffer=_resolve_case_l0c_double_buffer(test_case),
        codegen_only=effective_codegen_only,
    )
    _record_prepare_time("compile_worker_sec", started)
    is_dist = _is_distributed_artifact_dir(work_dir) or _is_distributed_program(program)
    _verify_compiled_artifacts(
        work_dir,
        test_case.get_name(),
        is_distributed=is_dist,
        codegen_only=effective_codegen_only,
    )
    stage1_only = _case_is_stage1_only(test_case)
    if not effective_codegen_only and not skip_golden and not stage1_only and not is_dist:
        if getattr(test_case, "_needs_golden", True):
            _write_golden_for_test_case(test_case, work_dir / "golden.py")
        else:
            _write_golden_for_test_case(test_case, work_dir / "golden.py", compute_expected=False)


@dataclass
class CompileArtifact:
    """Outcome of a fused compile task (IR → C++ → golden.py → .so).

    Stored as the result of a compile-pool future and consumed by the matching
    execute-pool task via ``_fused_execute_task``.
    """

    work_dir: Path
    resolved_platform: str
    error: str | None = None
    runtime_name: str | None = None
    chip_callable: Any | None = None
    enable_sdma: bool = False
    is_distributed: bool = False
    codegen_only: bool = False
    stage1_only: bool = False


def _fused_compile_task(  # noqa: PLR0913
    tc: "PTOTestCase",
    cache_dir: Path,
    session_platform: str,
    dump_passes: bool,
    analyze_auto_scopes_for_deps: bool,
    session_memory_planner: MemoryPlanner | None = None,
    skip_golden: bool = False,
) -> CompileArtifact:
    """Compile IR → kernels/orch C++ → golden.py → .so for one test case.

    Runs on a compile-pool worker thread.  ``get_program`` is serialised via
    ``_get_program_lock`` inside ``_compile_for_cache``; everything else runs
    concurrently with other compile-pool workers.  The backend type must
    already be set on the main thread before this task is submitted.
    """
    resolved = _resolve_platform(session_platform, tc)
    _bind_item_platform(tc, resolved)
    work_dir = cache_dir / _cache_key(tc, resolved, session_memory_planner)
    work_dir.mkdir(parents=True, exist_ok=True)
    effective_codegen_only = bool(_pipeline_ctx.get("codegen_only", False) or _case_is_codegen_only(tc))
    is_stage1_only = _case_is_stage1_only(tc)
    try:
        _compile_for_cache(
            tc,
            work_dir,
            resolved,
            dump_passes,
            analyze_auto_scopes_for_deps,
            session_memory_planner,
            codegen_only=effective_codegen_only,
            skip_golden=skip_golden or effective_codegen_only or is_stage1_only,
        )
        is_dist = _is_distributed_artifact_dir(work_dir)
        # Codegen-only runs skip assembly: the .so is never loaded by the
        # execute task (see _fused_execute_task) and assembling here would
        # both waste work and force a pto-isa checkout the run never needs
        # (start_pipeline skips the pre-resolve under codegen_only).
        if effective_codegen_only:
            return CompileArtifact(
                work_dir=work_dir,
                resolved_platform=resolved,
                error=None,
                is_distributed=is_dist,
                codegen_only=True,
                stage1_only=is_stage1_only,
            )
        if is_dist:
            _prebuild_distributed_chips(work_dir, resolved_platform=resolved)
            return CompileArtifact(
                work_dir=work_dir,
                resolved_platform=resolved,
                error=None,
                is_distributed=True,
                stage1_only=is_stage1_only,
            )
        from pypto.runtime.device_runner import _compile_and_assemble  # noqa: PLC0415

        started = time.monotonic()
        chip_callable, runtime_name, runtime_config = _compile_and_assemble(work_dir, resolved)
        _record_prepare_time("compile_worker_sec", started)
        enable_sdma = bool(runtime_config.get("enable_sdma", False))
        return CompileArtifact(
            work_dir=work_dir,
            resolved_platform=resolved,
            error=None,
            runtime_name=runtime_name,
            chip_callable=chip_callable,
            enable_sdma=enable_sdma,
            stage1_only=is_stage1_only,
        )
    except Exception as exc:
        return CompileArtifact(
            work_dir=work_dir,
            resolved_platform=resolved,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


# ---------------------------------------------------------------------------
# task-submit execute path (opt-in via --execute-via-task-submit)
# ---------------------------------------------------------------------------
#
# In this mode the execute half borrows an NPU per case from the host-level
# ``task-submit --device auto`` queue instead of a local DevicePool, so the CI
# job itself holds no card during compile + golden.  The compiled .o/.so already
# live in ``work_dir`` (a host-visible path); the child re-binds them with no
# recompile.  Everything below is reached ONLY when execute_mode == "task-submit"
# — the default device-pool path never imports or calls task-submit, so machines
# without the binary are unaffected.

# Sentinel emitted by pypto.runtime.execute_artifact; lets us tell a genuine
# case failure apart from an infra kill (queue timeout / watchdog / missing
# binary).  Keep in sync with execute_artifact._RESULT_PREFIX.
_RESULT_MARKER_PREFIX = "PYPTO_EXEC_RESULT"
_PREPARED_COMPILE_ERROR_FILE = ".compile_error"


def _dfx_to_cli(dfx: "DfxOptions") -> list[str]:
    """Inverse of ``execute_artifact`` DFX arg parsing.

    Emits only the flags whose value differs from the off-default, so a plain
    run yields an empty list.  Keep in sync with
    ``pypto.runtime.execute_artifact._build_parser``.
    """
    argv: list[str] = []
    if dfx.enable_chip_swimlane:
        # Levelled, not a toggle — pass the level explicitly so a level 1-3
        # capture is not silently promoted to the bare flag's level 4.
        argv += ["--enable-chip-swimlane", str(dfx.enable_chip_swimlane)]
    if dfx.enable_dump_args:
        argv += ["--dump-args", str(dfx.enable_dump_args)]
    if dfx.enable_pmu:
        argv += ["--enable-pmu", str(dfx.enable_pmu)]
    if dfx.enable_dep_gen:
        argv.append("--enable-dep-gen")
    if dfx.enable_scope_stats:
        argv.append("--enable-scope-stats")
    return argv


def _marker_value(line: str, key: str) -> str | None:
    """Return the value of a ``key=value`` token in a PYPTO_EXEC_RESULT line.

    e.g. ``_marker_value("...=PASS work_dir=/x device=3", "device=") == "3"``.
    Values never contain spaces (paths in CI, integer ids), so a token split is
    sufficient.
    """
    for tok in line.split():
        if tok.startswith(key):
            return tok[len(key) :]
    return None


def _parse_executed_device(stdout: str) -> int | None:
    """Pull the real device id out of execute_artifact's PASS marker."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(f"{_RESULT_MARKER_PREFIX}=PASS"):
            for tok in line.split():
                if tok.startswith("device="):
                    try:
                        return int(tok.split("=", 1)[1])
                    except ValueError:
                        return None
    return None


def _classify_task_submit_failure(returncode: int, stdout: str, stderr: str) -> str:
    """Build a ``RunResult.error`` distinguishing a real failure from infra.

    ``task-submit --run`` propagates the inner exit code verbatim, so the code +
    the presence/absence of the PASS/FAIL marker pins down what went wrong.
    """
    has_fail = f"{_RESULT_MARKER_PREFIX}=FAIL" in stdout
    has_pass = f"{_RESULT_MARKER_PREFIX}=PASS" in stdout
    has_infra = f"{_RESULT_MARKER_PREFIX}=INFRA" in stdout
    streams = f"---- stdout ----\n{stdout}\n---- stderr ----\n{stderr}"
    if has_infra:
        # Pre-run reconstruction/setup failure (stale/missing cached .o/.so, bad
        # --work-dir, corrupt artifact) — an infra problem, not a device test
        # failure. Kept distinct from FAIL so a cache/setup miss isn't misread
        # as a real numerical regression.
        return f"Artifact reconstruction/setup failed before the device run (infra, not a test).\n{streams}"
    if returncode == 0 and not has_pass:
        return f"task-submit returned 0 without a PASS marker — suspected scheduler anomaly.\n{streams}"
    if returncode == 1 and has_fail:
        return f"Test failed on device.\n{streams}"
    if returncode == 1 and not stdout.strip() and not stderr.strip():
        # No child output at all: task-submit never got a card within --timeout.
        return (
            "Borrowed-card queue wait timed out (task-submit --timeout); the task may still "
            f"be running. Raise --task-queue-timeout.\n{streams}"
        )
    if returncode == 1:
        # The child ran and printed something but emitted no PASS/FAIL/INFRA
        # marker — e.g. a bootstrap/import crash before execute_artifact's own
        # try/except. Don't mislabel it as a queue timeout.
        return f"execute_artifact exited 1 without a result marker (child bootstrap failure?).\n{streams}"
    if returncode in (137, 143):
        return (
            "Execution killed by task-submit watchdog (--max-time exceeded); investigate a "
            f"hang or raise --task-max-time.\n{streams}"
        )
    return f"task-submit rc={returncode}.\n{streams}"


def _shell_quote_run(project_root: Path, inner: "list[str]") -> str:
    """Build the ``task-submit --run`` shell payload, quoting every token.

    ``subprocess.run`` invokes ``task-submit`` with an argv list, but the
    ``--run`` value is a *shell* command line, so spaces / metacharacters in the
    work_dir, platform, or commit tokens would otherwise alter it. Quote the
    project root and each ``inner`` token with ``shlex.quote`` — except the
    literal ``$TASK_DEVICE`` placeholder, which must stay unquoted so the shell
    ``task-submit`` runs the command in expands it.

    The payload re-derives the Ascend/CANN environment on the device host via
    ``source activate.sh`` (which itself sources ``set_env.sh``) instead of
    relying on ``task-submit`` snapshotting the caller's exported environment.
    The snapshot path (``env -0`` -> ``pending/<task_id>.env`` -> daemon read)
    can truncate under the 32-worker precompile submit concurrency, dropping
    e.g. ``ASCEND_HOME_PATH`` for a single batch and failing every artifact in
    it with an ``(infra)`` ArtifactSetupError. Sourcing ``activate.sh`` here
    makes the child self-sufficient — the same pattern the mechanism-B
    ``--run`` payloads already use — so a partial snapshot can no longer strand
    a batch. ``activate.sh`` lives at *project_root*, so the ``cd`` precedes it.

    Sourcing is guarded on the file's existence (``[ ! -f activate.sh ] ||
    source activate.sh``): in CI ``activate.sh`` is always present so the env is
    re-derived, but a developer invoking ``--execute-via-task-submit`` from a
    shell without the CI bootstrap falls back to their already-configured
    environment (the pre-existing behavior) instead of failing on a missing
    file. A present-but-broken ``activate.sh`` still surfaces its error.
    """
    quoted = " ".join("$TASK_DEVICE" if tok == "$TASK_DEVICE" else shlex.quote(tok) for tok in inner)
    return activated_shell_command(project_root, quoted)


def _build_execute_artifact_cmd(mode_args: "list[str]", dfx: "DfxOptions") -> list[str]:
    """Assemble the ``python -m pypto.runtime.execute_artifact`` child argv.

    *mode_args* selects single (``--work-dir`` / ``--platform``) vs batch
    (``--batch-manifest``); everything else — the interpreter, ``--device-id
    $TASK_DEVICE``, ``--no-validate``, and the DFX flags — is shared by both
    task-submit paths.

    Uses the exact interpreter running the harness (the per-job venv python), not
    bare ``"python"``: task-submit runs the child via ``runuser`` and bare
    ``"python"`` would resolve off PATH to the conda base python, which need not
    have pypto.
    """
    inner = [
        sys.executable,
        "-m",
        "pypto.runtime.execute_artifact",
        *mode_args,
        "--device-id",
        "$TASK_DEVICE",  # expanded by the shell task-submit runs the command in
        # Device run only — persist actual outputs, no allclose. The harness
        # validates with the per-test tolerance after this returns, so the run is
        # tolerance-independent and can be submitted eagerly.
        "--no-validate",
        *_dfx_to_cli(dfx),
    ]
    return inner


def _exec_task_submit(
    inner: "list[str]", device: str, max_time: int, queue_timeout: int, log_path: Path
) -> "tuple[subprocess.CompletedProcess | None, str | None]":
    """Run one ``task-submit --run <inner>`` and persist the child output.

    Returns ``(proc, None)`` on a successful exec, or ``(None, error)`` when
    ``task-submit`` itself could not be launched (``OSError`` — missing binary /
    not executable). Never raises. On success the full stdout+stderr is written to
    *log_path* for post-mortem (a write failure is swallowed — best-effort only).

    No ``--env`` / ``--ptoas`` flags are passed: the ``--run`` payload sources
    ``activate.sh`` to re-derive the Ascend/CANN environment on the device host
    (see ``_shell_quote_run``), so the minimal CI ``task-submit`` (which lacks
    those options) works — matching the mechanism-B ``--run`` payloads and the
    ``daily_ci`` a5 job. ``task-submit`` still preserves the caller's exported
    environment via ``runuser`` (PTO_ISA_ROOT / PTOAS_ROOT / PYTHONPATH reach the
    child that way), but the CANN vars no longer depend on
    that snapshot surviving the high-concurrency submit path.
    """
    argv = [
        "task-submit",
        "--device",
        device,
        "--timeout",
        str(queue_timeout),
        "--max-time",
        str(max_time),
        "--run",
        _shell_quote_run(_PROJECT_ROOT, inner),
    ]
    try:
        proc = subprocess.run(argv, check=False, capture_output=True, text=True)  # noqa: S603
    except OSError as exc:
        return None, f"Failed to exec task-submit ({exc}) — do not pass --execute-via-task-submit here."
    # Persist the full child output for post-mortem. Do NOT reprint it: the device
    # chatter / markers would drown pytest's own per-test output. Failures surface
    # their detail via the returned error instead.
    combined = f"---- stdout ----\n{proc.stdout}\n---- stderr ----\n{proc.stderr}\n"
    try:
        log_path.write_text(combined, encoding="utf-8")
    except OSError:
        pass
    return proc, None


def _run_artifact_via_task_submit(
    work_dir: Path,
    platform: str,
    dfx: "DfxOptions",
    max_time: int,
    queue_timeout: int,
    device: str = "auto",
) -> tuple[bool, str | None, int | None]:
    """Execute one compiled artifact through ``task-submit``.

    Returns ``(passed, error, device_id)``.  The child re-binds the cached
    .o/.so in *work_dir* (no recompile, no card) and runs on the NPU task-submit
    lends it via ``$TASK_DEVICE``.  Blocks until the child exits.

    *device* is the ``task-submit --device`` value: ``"auto"`` (borrow any free
    card) or a specific id / range (pin to it — used to validate the flow before
    trusting auto-allocation).
    """
    inner = _build_execute_artifact_cmd(["--work-dir", str(work_dir), "--platform", platform], dfx)
    proc, exec_err = _exec_task_submit(inner, device, max_time, queue_timeout, work_dir / "execute.log")
    if proc is None:
        return (False, exec_err, None)
    if proc.returncode == 0 and f"{_RESULT_MARKER_PREFIX}=PASS" in proc.stdout:
        return (True, None, _parse_executed_device(proc.stdout))
    return (False, _classify_task_submit_failure(proc.returncode, proc.stdout, proc.stderr), None)


def _run_batch_via_task_submit(
    entries: "list[tuple[Path, str]]",
    manifest_path: Path,
    device: str,
    dfx: "DfxOptions",
    max_time: int,
    queue_timeout: int,
) -> "dict[str, tuple[bool, str | None, int | None]]":
    """Run a batch of compiled artifacts in ONE task-submit task.

    *entries* is ``[(work_dir, platform), ...]``.  Writes a manifest and submits
    a single ``execute_artifact --batch-manifest`` task — one hot process, one
    ChipWorker device session for the whole batch — then parses the per-artifact
    markers into ``{str(work_dir): (ok, error, device)}``.  Artifacts with no
    marker (the batch process crashed before reaching them, or an infra kill)
    are reported as failures.  Blocks until the batch task exits.
    """
    manifest_path.write_text(
        json.dumps([{"work_dir": str(wd), "platform": plat} for wd, plat in entries]),
        encoding="utf-8",
    )
    inner = _build_execute_artifact_cmd(["--batch-manifest", str(manifest_path)], dfx)
    proc, exec_err = _exec_task_submit(
        inner, device, max_time, queue_timeout, manifest_path.with_suffix(".log")
    )
    if proc is None:
        return {str(wd): (False, exec_err, None) for wd, _ in entries}
    # Walk the markers, attributing the lines printed before each one to that
    # artifact — so a FAIL carries its own traceback inline (the batch log is
    # ephemeral). "PYPTO_EXEC_RESULT=PASS work_dir=<wd> device=<N>".
    results: dict[str, tuple[bool, str | None, int | None]] = {}
    buf: list[str] = []
    for line in proc.stdout.splitlines():
        if line.startswith(_RESULT_MARKER_PREFIX) and "work_dir=" in line:
            wd = _marker_value(line, "work_dir=")
            if wd is not None:
                if line.startswith(f"{_RESULT_MARKER_PREFIX}=PASS"):
                    dev = _marker_value(line, "device=")
                    results[wd] = (True, None, int(dev) if dev and dev.isdigit() else None)
                elif line.startswith(f"{_RESULT_MARKER_PREFIX}=INFRA"):
                    # Reconstruction/setup failure for this artifact (stale cache,
                    # missing .o/.so) — infra, not a device test failure. Attributed
                    # to the entry so one bad artifact doesn't sink the whole batch.
                    results[wd] = (
                        False,
                        "artifact reconstruction/setup failed (infra):\n" + "\n".join(buf).strip(),
                        None,
                    )
                else:
                    results[wd] = (False, "device run failed:\n" + "\n".join(buf).strip(), None)
            buf = []
        else:
            buf.append(line)
    # Artifacts without a marker: the batch process died early, or an infra kill
    # (queue timeout / watchdog) that produced no per-artifact markers at all.
    # ``buf`` holds whatever the process printed after the last marker (the crash).
    # rc != 0 is a batch-level failure. Classify it (queue timeout / watchdog /
    # bootstrap crash / batch-level INFRA) only when it looks batch-wide — no
    # per-artifact markers parsed, an INFRA marker present, or no child output at
    # all. Otherwise (rc == 1 with some FAIL/PASS markers) each artifact already
    # carries its own verdict and the unmarked tail is a genuine died-before-this
    # case, so keep the per-artifact "no result marker" message.
    infra_err = None
    if proc.returncode != 0 and (
        not results
        or f"{_RESULT_MARKER_PREFIX}=INFRA" in proc.stdout
        or (not proc.stdout.strip() and not proc.stderr.strip())
    ):
        infra_err = _classify_task_submit_failure(proc.returncode, proc.stdout, proc.stderr)
    tail = "\n".join(buf[-40:]).strip()
    for wd, _ in entries:
        results.setdefault(
            str(wd),
            (
                False,
                infra_err or f"no result marker — batch process likely died before this case:\n{tail}",
                None,
            ),
        )
    # Record one stat line per batch for the end-of-session summary (the live
    # per-artifact markers are suppressed to keep pytest's log readable). The
    # actual card is whatever task-submit handed this batch — read it back from a
    # successful marker rather than the requested --device string ("auto"/range).
    n_ok = sum(1 for ok, _, _ in results.values() if ok)
    actual_device = next((d for ok, _, d in results.values() if ok and d is not None), None)
    _batch_stats.append((manifest_path.stem, n_ok, len(entries), actual_device))
    return results


def _case_comparator(tc: Any) -> "Any | None":
    """Return the case's own output comparator, or ``None`` for the default check.

    Matched by type, not by attribute: a comparator is a ``Case`` concept and
    nothing else defines one, while ``getattr(tc, "compare", None)`` answers
    truthily for any object that auto-creates attributes — a ``Mock`` in a unit
    test being the case that found this — and would send it down the
    persist-then-compare path with no artifacts to read.
    """
    from harness.core.case import Case  # noqa: PLC0415 — avoids a module-level cycle

    return tc.compare if isinstance(tc, Case) else None


def _compare_persisted_outputs(work_dir: Path, comparator: Any) -> None:
    """Read back the persisted outputs and hand them to *comparator*.

    The device run leaves its actual outputs under ``data/actual`` and the
    parent-computed golden under ``data/out``, both keyed by the output names
    ``golden.py`` declares. This loads both and calls
    ``comparator(actual, expected)``, which raises to fail the case.

    Raises:
        AssertionError: Either directory is missing its outputs, or the
            comparator rejected them.
    """
    from pypto.runtime.runner import (  # noqa: PLC0415
        _load_golden_from_data_dir,
        _load_golden_module,
    )

    golden_module = _load_golden_module(work_dir / "golden.py")
    output_names = set(getattr(golden_module, "__outputs__", []))
    actual = _load_golden_from_data_dir(work_dir / "data" / "actual", output_names)
    expected = _load_golden_from_data_dir(work_dir / "data" / "out", output_names)
    if actual is None or expected is None:
        raise AssertionError(
            f"custom compare: missing persisted outputs under {work_dir}/data "
            f"(actual={'ok' if actual else 'missing'}, expected={'ok' if expected else 'missing'})"
        )
    comparator(actual, expected)


def _require_golden_or_compare(tc: Any) -> None:
    """Ensure a Stage 3 validated :class:`Case` defines at least ``golden=`` or ``compare=``."""
    from harness.core.case import Case  # noqa: PLC0415 — avoids a module-level cycle

    if isinstance(tc, Case) and tc.golden is None and tc.compare is None:
        tc.compute_expected({})


def _validate_after_device_run(
    tc: "PTOTestCase",
    work_dir: Path,
    execution_time: float,
    *,
    validate: bool = True,
) -> RunResult:
    """Validate persisted device outputs with *tc*'s real check (split path).

    The task-submit device run is validation-free (``--no-validate``); it leaves
    the actual outputs under ``work_dir/data/actual``.  This compares them
    against the golden here, in pytest's per-item lifecycle rather than in the
    eager run — with the case's own comparator when it has one, otherwise
    elementwise at its ``RunConfig`` rtol/atol.
    """
    if not validate:
        return RunResult(passed=True, test_name=tc.get_name(), execution_time=execution_time)
    comparator = _case_comparator(tc)
    try:
        _require_golden_or_compare(tc)
        _ensure_base_golden(tc, work_dir)
        if comparator is not None:
            _compare_persisted_outputs(work_dir, comparator)
        else:
            validate_persisted_outputs(work_dir, tc.config.rtol, tc.config.atol)
    except Exception as exc:  # noqa: BLE001 — surfaced as a test failure
        how = "custom compare" if comparator is not None else f"rtol={tc.config.rtol}, atol={tc.config.atol}"
        return RunResult(
            passed=False,
            test_name=tc.get_name(),
            error=f"golden validation failed ({how}):\n{exc}\n{traceback.format_exc()}",
            execution_time=execution_time,
        )
    return RunResult(passed=True, test_name=tc.get_name(), execution_time=execution_time)


def _fused_execute_task(
    tc: "PTOTestCase",
    cache_key: str,
    artifact: "CompileArtifact",
    *,
    validate: bool = True,
) -> RunResult:
    """Acquire a device slot, execute on device.

    Submitted by ``TestRunner.run`` after the compile future resolves and
    after golden.py has been rewritten with the real ``RunConfig``.  Runs
    on an execute-pool worker thread; multiple exec tasks can be in flight
    when several pytest items resolve their compile futures concurrently
    (e.g. under xdist), but the device pool bounds parallelism to the
    number of devices in ``--device``.
    """
    start = time.time()
    name = tc.get_name()
    if artifact.error is not None:
        return RunResult(
            passed=False,
            test_name=name,
            error=f"Pre-compilation failed: {artifact.error}",
            execution_time=time.time() - start,
        )
    if _pipeline_ctx.get("codegen_only") or artifact.codegen_only:
        return _with_work_dir(
            RunResult(
                passed=True,
                test_name=name,
                execution_time=time.time() - start,
            ),
            artifact.work_dir,
        )

    # Local device-pool path (the legacy lazy mode + sim under task-submit).
    # task-submit's onboard device runs go through the batch submitter, not here.
    assert _device_pool is not None, "device pool not initialised"
    device_id = _device_pool.get()
    comparator = _case_comparator(tc)
    eff_dfx = _exec_dfx_by_key.get(cache_key)
    if eff_dfx is None:
        base_dfx = (
            _current_item_dfx["value"]
            if _current_item_dfx["value"] is not None
            else _pipeline_ctx.get("dfx", DfxOptions())
        )
        eff_dfx = _resolve_case_dfx(tc, base_dfx)
        exec_dir = _execution_work_dir(artifact.work_dir, eff_dfx)
    else:
        exec_dir = artifact.work_dir
    try:
        _executed_device[cache_key] = device_id
        if validate:
            _require_golden_or_compare(tc)
        # A case with its own comparator runs validation-free and persists the
        # actual outputs, so the comparator sees the same (actual, expected)
        # pair here as it does on the batched path.
        _execute_golden_case(
            exec_dir,
            exec_dir / "golden.py",
            artifact.chip_callable,
            artifact.runtime_name,
            artifact.resolved_platform,
            device_id,
            dfx=eff_dfx,
            enable_sdma=artifact.enable_sdma,
            validate=validate and comparator is None,
            actual_out_dir=(exec_dir / "data" / "actual") if (validate and comparator is not None) else None,
        )
        if validate and comparator is not None:
            _compare_persisted_outputs(exec_dir, comparator)
        return _with_work_dir(
            RunResult(
                passed=True,
                test_name=name,
                execution_time=time.time() - start,
            ),
            exec_dir,
        )
    except Exception as exc:
        return _with_work_dir(
            RunResult(
                passed=False,
                test_name=name,
                error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                execution_time=time.time() - start,
            ),
            exec_dir,
        )
    finally:
        _device_pool.put(device_id)


def _schedule_exec_after_golden(
    tc: "PTOTestCase",
    cache_key: str,
    artifact: "CompileArtifact",
    dfx: DfxOptions | None = None,
    *,
    validate: bool = True,
) -> Future:
    """Rewrite ``golden.py`` for *tc* and submit the execute task.

    Called from ``TestRunner.run`` once the compile future has resolved.
    The compile-time golden was written from a default-constructed
    ``PTOTestCase`` (no ``RunConfig``) and therefore uses default 1e-5
    tolerances; rewriting here picks up the real ``RunConfig`` passed by
    the test body.

    Memoised on ``(cache_key, dfx_tag)``, so several test functions declaring one
    case with the same effective DFX share a single device run and a single
    isolated ``dfx_outputs/`` -- while non-DFX and DFX runs stay isolated.
    """
    base_dfx = (
        dfx
        if dfx is not None
        else (
            _current_item_dfx["value"]
            if _current_item_dfx["value"] is not None
            else _pipeline_ctx.get("dfx", DfxOptions())
        )
    )
    eff_dfx = _resolve_case_dfx(tc, base_dfx)
    exec_key = _exec_cache_key(cache_key, eff_dfx)
    memo_key = exec_key if validate else f"{exec_key}@noval"
    tolerance = (tc.config.rtol, tc.config.atol)
    with _execute_futures_lock:
        memo = _execute_futures.get(memo_key)
        if memo is not None:
            fut, ran_with = memo
            assert ran_with == tolerance, (
                f"two cases named {tc.get_name()!r} on the same platform disagree on tolerance: "
                f"rtol/atol {ran_with} already ran, {tolerance} requested. Give them distinct names."
            )
            return fut
        if (
            artifact.error is None
            and not _pipeline_ctx.get("codegen_only")
            and not artifact.codegen_only
            and not artifact.is_distributed
        ):
            _ensure_base_golden(tc, artifact.work_dir, compute_expected=validate)
            exec_dir = _execution_work_dir(artifact.work_dir, eff_dfx)
            if validate:
                _write_golden_for_test_case(tc, exec_dir / "golden.py")
            else:
                _write_golden_for_test_case(tc, exec_dir / "golden.py", compute_expected=False)
            exec_artifact = replace(artifact, work_dir=exec_dir)
        else:
            exec_artifact = artifact
        assert _execute_pool is not None, "execute pool not initialised"
        _exec_dfx_by_key[exec_key] = eff_dfx
        if validate:
            fut = _execute_pool.submit(_fused_execute_task, tc, exec_key, exec_artifact)
        else:
            fut = _execute_pool.submit(_fused_execute_task, tc, exec_key, exec_artifact, validate=False)
        _execute_futures[memo_key] = (fut, tolerance)
        return fut


def _await_all_batches() -> None:
    """Block until every submitted batch task has finished (drained).

    Used by the undiscovered-case inline path so its per-case task-submit child
    never cold-inits the card while a batch process is still doing the same.
    """
    _batches_ready.wait()
    for batch_fut in {fut for fut, _ in _case_to_batch.values()}:
        try:
            batch_fut.result()
        except Exception:  # noqa: BLE001 — batch errors surface on their own cases' run()
            pass


def _batch_submitter(batch_size: int, cache_dir: Path) -> None:
    """Stream compiled artifacts into batches and submit one task per batch.

    Runs on a background thread (so it doesn't block pytest's collection from
    returning).  Instead of waiting for the WHOLE compile pool to drain before
    submitting anything, it consumes compile futures in *completion* order and,
    as soon as *batch_size* have compiled, submits that batch to the execute
    pool via :func:`_run_batch_via_task_submit` — so the device run of the early
    batches OVERLAPS the still-running compiles of the later ones (the card
    starts working during the compile phase instead of sitting idle until the
    end).  Each case is mapped to its batch Future in ``_case_to_batch`` so
    ``TestRunner.run`` can await it; ``_batches_ready`` is set once every batch
    has been submitted.

    Compile failures / sim / codegen-only are skipped here and handled by
    ``run``'s lazy per-item path.

    The whole body runs under ``try/finally`` so ``_batches_ready`` is ALWAYS
    set: if this daemon thread raised before setting it, every task-submit case
    would block forever on ``_batches_ready.wait()`` in ``run``. On failure the
    cases simply find no ``_case_to_batch`` entry and report "not assigned to a
    batch" instead of hanging the session.
    """
    try:
        assert _execute_pool is not None, "execute pool not initialised"
        device = _pipeline_ctx.get("task_submit_device", "auto")
        default_dfx = _pipeline_ctx.get("dfx", DfxOptions())
        has_explicit_runs = "runs_by_key" in _pipeline_ctx
        runs_by_key: dict[str, list[tuple[Any, DfxOptions]]] = _pipeline_ctx.get("runs_by_key", {})
        max_time = _pipeline_ctx.get("task_max_time", 600)
        queue_timeout = _pipeline_ctx.get("task_queue_timeout", 1800)
        # A 0 / negative batch size would never fill a batch (``len(pending) >= 0``
        # is always true, submitting empty chunks while pending never drains),
        # hanging every task-submit test on ``_batches_ready``. Clamp to a minimum.
        batch_size = max(1, batch_size)

        def _submit(chunk: "list[tuple[str, Path, str]]", batch_dfx: DfxOptions, idx: int) -> None:
            entries = [(wd, plat) for _, wd, plat in chunk]
            manifest_path = cache_dir / f"batch_{idx}.json"
            # ``--task-max-time`` is a PER-CASE budget, but a batch runs all its
            # entries in one task-submit task, so scale the watchdog by the batch
            # length — otherwise a valid batch of many slow-but-passing artifacts is
            # killed at the single-case limit and the harness reports the survivors
            # as infra failures.
            batch_max_time = max_time * len(entries)
            fut = _execute_pool.submit(
                _run_batch_via_task_submit,
                entries,
                manifest_path,
                device,
                batch_dfx,
                batch_max_time,
                queue_timeout,
            )
            for key, wd, _ in chunk:
                _case_to_batch[key] = (fut, wd)

        key_by_fut = {cfut: key for key, cfut in _compile_futures.items()}
        batch_idx = 0
        # One ChipWorker can serve ordinary and prefetch artifacts on the same binding.
        pending: dict[tuple[str, str | None, DfxOptions], list[tuple[str, Path, str]]] = {}

        # Consume in completion order: fill a batch as cases finish compiling and
        # submit it immediately, so execution and compilation overlap.
        for cfut in as_completed(key_by_fut):
            try:
                artifact = cfut.result()
            except Exception:  # noqa: BLE001 — run() re-raises the compile crash with context
                continue
            if (
                artifact.error is not None
                or _pipeline_ctx.get("codegen_only")
                or artifact.codegen_only
                or artifact.is_distributed
                or artifact.stage1_only
            ):
                continue
            if artifact.resolved_platform.endswith("sim"):
                continue
            compile_key = key_by_fut[cfut]
            case_runs = runs_by_key.get(compile_key, [] if has_explicit_runs else [(None, default_dfx)])
            for tc, req_dfx in case_runs:
                eff_dfx = _resolve_case_dfx(tc, req_dfx) if tc is not None else req_dfx
                exec_key = _exec_cache_key(compile_key, eff_dfx)
                exec_dir = _execution_work_dir(artifact.work_dir, eff_dfx)
                bucket_key = (
                    artifact.resolved_platform,
                    artifact.runtime_name,
                    eff_dfx,
                )
                bucket = pending.setdefault(bucket_key, [])
                bucket.append((exec_key, exec_dir, artifact.resolved_platform))
                if len(bucket) >= batch_size:
                    _submit(bucket[:batch_size], eff_dfx, batch_idx)
                    batch_idx += 1
                    pending[bucket_key] = bucket[batch_size:]

        for (_, _, batch_dfx), leftover in pending.items():  # final short batch per binding
            if leftover:
                _submit(leftover, batch_dfx, batch_idx)
                batch_idx += 1
    finally:
        _batches_ready.set()


def _build_runs_by_key(
    pool_cases: "dict[str, PTOTestCase]",
    exec_runs: "list[tuple[PTOTestCase, DfxOptions]] | None",
    session_platform: str,
    memory_planner: MemoryPlanner | None,
    default_dfx: DfxOptions,
) -> "dict[str, list[tuple[PTOTestCase, DfxOptions]]]":
    """Group deduplicated ``(case, effective_dfx)`` Stage 2 runs by Stage 1 compile key."""
    if exec_runs is None:
        return {key: [(tc, _resolve_case_dfx(tc, default_dfx))] for key, tc in pool_cases.items()}
    runs_by_key: dict[str, list[tuple[PTOTestCase, DfxOptions]]] = {}
    seen_exec: set[str] = set()
    for tc, req_dfx in exec_runs:
        resolved = _resolve_platform(session_platform, tc)
        _bind_item_platform(tc, resolved)
        key = _cache_key(tc, resolved, memory_planner)
        eff = _resolve_case_dfx(tc, req_dfx)
        ek = _exec_cache_key(key, eff)
        if ek not in seen_exec:
            seen_exec.add(ek)
            runs_by_key.setdefault(key, []).append((tc, eff))
    return runs_by_key


def _publish_prepared_manifest(
    cache_dir: Path,
    pool_cases: "dict[str, PTOTestCase]",
    xfail_only_keys: "set[str] | frozenset[str] | None" = None,
    ready_batches: ReadyBatches | None = None,
) -> None:
    """Drain Stage 1 compiles and publish ``prepared.json`` for ``prepare-only`` mode."""
    allowed_error_keys = xfail_only_keys or frozenset()
    if ready_batches is not None:
        ready_batches.drain({key: _compile_futures[key] for key in pool_cases}, allowed_error_keys)
    for key in pool_cases:
        artifact = _compile_futures[key].result()
        err_file = artifact.work_dir / _PREPARED_COMPILE_ERROR_FILE
        if artifact.error is not None:
            if key not in allowed_error_keys:
                raise pytest.UsageError(f"Failed to prepare {key}: {artifact.error}")
            artifact.work_dir.mkdir(parents=True, exist_ok=True)
            err_file.write_text(artifact.error, encoding="utf-8")
        elif err_file.exists():
            err_file.unlink()
    manifest = cache_dir / "prepared.json.tmp"
    manifest.write_text(json.dumps(list(pool_cases)), encoding="utf-8")
    manifest.replace(cache_dir / "prepared.json")


def start_pipeline(  # noqa: PLR0913
    *,
    test_cases: "list[PTOTestCase]",
    cache_dir: Path,
    session_platform: str,
    dump_passes: bool,
    codegen_only: bool,
    pypto_log_level: LogLevel,
    compile_workers: int,
    device_pool: "queue.Queue[int]",
    analyze_auto_scopes_for_deps: bool = False,
    enable_chip_swimlane: int = 0,
    enable_dump_args: int = 0,
    enable_pmu: int = 0,
    enable_dep_gen: bool = False,
    enable_scope_stats: bool = False,
    execute_mode: str = "device-pool",
    task_max_time: int = 600,
    task_queue_timeout: int = 1800,
    task_submit_device: str = "auto",
    execute_batch_size: int = 64,
    execute_workers: int = _DEFAULT_EXECUTE_WORKERS,
    memory_planner: MemoryPlanner | None = None,
    exec_runs: "list[tuple[PTOTestCase, DfxOptions]] | None" = None,
    fork_mode: bool = False,
    xfail_only_keys: "set[str] | frozenset[str] | None" = None,
    ready_batches: ReadyBatches | None = None,
) -> None:
    """Spin up the compile pipeline and populate :data:`_compile_futures`.

    Called from ``pytest_collection_finish``.  Test cases are grouped by
    backend type (``set_backend_type`` is a global one-time setter); within
    each group a compile pool of ``compile_workers`` threads feeds the shared
    session-wide execute pool sized to the number of devices in ``device_pool``.

    Only the *non-final* groups block on a barrier before the next
    ``set_backend_type`` call; the last group returns immediately so pytest's
    per-item loop can start consuming execute futures while compile+execute
    are still running in the background.  This preserves the
    ``set_backend_type`` single-shot invariant without stalling pytest's
    progress reporting during collection.
    """
    global _device_pool, _execute_pool, _pipeline_ctx, _pipeline_pid, _submitter_thread  # noqa: PLW0603

    _batch_stats.clear()  # fresh per session; read by pytest_terminal_summary
    _pipeline_pid = os.getpid()
    _submitter_thread = None

    # Resolve the pinned pto-isa checkout once on the main thread, before any
    # compile worker starts.  Correctness no longer depends on this — the
    # resolver serializes concurrent callers with a file lock — but doing it
    # here keeps the one-time clone off the critical path and surfaces a
    # missing/unobtainable pin as a clean session error rather than as N
    # identical per-test compile failures.
    all_codegen_only = codegen_only or (
        bool(test_cases) and all(_case_is_codegen_only(tc) for tc in test_cases)
    )
    if not all_codegen_only:
        from pypto.runtime import ensure_pto_isa_root  # noqa: PLC0415

        ensure_pto_isa_root()

    _device_pool = device_pool
    _pipeline_ctx = {
        "cache_dir": cache_dir,
        "session_platform": session_platform,
        "dump_passes": dump_passes,
        "codegen_only": codegen_only,
        "analyze_auto_scopes_for_deps": analyze_auto_scopes_for_deps,
        "memory_planner": memory_planner,
        "dfx": DfxOptions(
            enable_chip_swimlane=enable_chip_swimlane,
            enable_dump_args=enable_dump_args,
            enable_pmu=enable_pmu,
            enable_dep_gen=enable_dep_gen,
            enable_scope_stats=enable_scope_stats,
        ),
        "execute_mode": execute_mode,
        "ready_batches": ready_batches,
        "task_max_time": task_max_time,
        "task_queue_timeout": task_queue_timeout,
        "task_submit_device": task_submit_device,
        "fork_mode": fork_mode,
        # In task-submit mode route the undiscovered-case tail through task-submit
        # too, so EVERY device run goes through task-submit's per-card lock. An
        # in-process device run would bypass that lock and collide with the
        # batch processes on the same card (halMemCtl EACCES). One mechanism, one
        # lock, no contention. Sim still runs in-process (it needs no card).
        "inline_via_task_submit": execute_mode == "task-submit",
    }
    # task-submit mode: every compiled artifact goes into a batch of
    # execute_batch_size, and each batch is one task-submit task (one hot
    # process).  Size the pool to the batch count so all batches are submitted at
    # once and task-submit owns the cross-card scheduling.  Device-pool mode keeps
    # tracking the local card count.
    if execute_mode == "task-submit":
        total_exec = len(exec_runs) if exec_runs is not None else len(test_cases)
        n_batches = max(1, math.ceil(total_exec / max(1, execute_batch_size)))
        n_exec = min(n_batches, _MAX_TASK_SUBMIT_INFLIGHT)
    else:
        # One worker per card by default. Concurrency here was unreachable before
        # the pre-submitter -- pytest's item loop submitted one execution at a
        # time and awaited it -- so extra cards sat idle however many --device
        # named.
        #
        # Reaching it first surfaced `simpler_init failed with code 507018` /
        # `107000` on a different case each run. That is a device-context race
        # in one process, not a host limit: four separate processes opening the
        # same four contexts are clean. `pypto.runtime.worker._device_init_lock`
        # serialises the open and carries the evidence; with it, four-way is
        # clean over five runs and 19 profiled cases go 122s -> 35s.
        #
        # --execute-workers still caps it, for a host that wants less.
        n_exec = device_pool.qsize() or 1
        if execute_workers > 0:
            n_exec = max(1, min(n_exec, execute_workers))
    _execute_pool = ThreadPoolExecutor(
        max_workers=n_exec,
        thread_name_prefix="pypto-exec",
        initializer=_set_thread_log_level,
        initargs=(pypto_log_level,),
    )

    # Keyed exactly as the compile cache is, so the device-pool submitter can
    # pair a resolved compile future back to the case that golden.py needs.
    pool_cases: dict[str, PTOTestCase] = {}
    groups: dict[BackendType, list[tuple[str, PTOTestCase]]] = {}
    for tc in test_cases:
        # Bind before grouping so each case carries the platform whose backend
        # the compile pool will install globally for its group.
        resolved = _resolve_platform(session_platform, tc)
        _bind_item_platform(tc, resolved)
        key = _cache_key(tc, resolved, memory_planner)
        pool_cases[key] = tc
        groups.setdefault(platform_to_backend(resolved), []).append((key, tc))

    runs_by_key: dict[str, list[tuple[PTOTestCase, DfxOptions]]] = {}
    if execute_mode != "prepare-only":
        runs_by_key = _build_runs_by_key(
            pool_cases, exec_runs, session_platform, memory_planner, _pipeline_ctx["dfx"]
        )
        _pipeline_ctx["runs_by_key"] = runs_by_key

    group_items = list(groups.items())
    for i, (backend_type, group) in enumerate(group_items):
        is_last = i == len(group_items) - 1
        set_backend_type(backend_type)
        compile_pool = ThreadPoolExecutor(
            max_workers=compile_workers,
            thread_name_prefix="pypto-compile",
            initializer=_set_thread_log_level,
            initargs=(pypto_log_level,),
        )
        _compile_pools.append(compile_pool)
        group_futs: list[Future] = []
        for key, tc in group:
            skip_golden = codegen_only or (
                execute_mode != "prepare-only"
                and (fork_mode or (exec_runs is not None and key not in runs_by_key))
            )
            cfut = compile_pool.submit(
                _fused_compile_task,
                tc,
                cache_dir,
                session_platform,
                dump_passes,
                analyze_auto_scopes_for_deps,
                memory_planner,
                skip_golden,
            )
            _compile_futures[key] = cfut
            group_futs.append(cfut)
        if is_last:
            # Don't block: let pytest's per-item loop start running while
            # compiles continue in the background.  The compile pool stays
            # alive; shutdown_pipeline() tears it down at session end.
            continue
        # Non-final group: drain before the next set_backend_type so the
        # global backend state transitions cleanly.
        wait(group_futs)
        compile_pool.shutdown(wait=True)
        _compile_pools.remove(compile_pool)
        reset_for_testing()

    if execute_mode == "prepare-only":
        try:
            _publish_prepared_manifest(cache_dir, pool_cases, xfail_only_keys, ready_batches)
        except BaseException:
            # Wake the scheduler before pytest starts draining the remaining compile threads.
            if ready_batches is not None:
                (cache_dir / "stream-aborted").touch()
            raise
        return

    if fork_mode:
        # Under --forked every item executes in a forked child via _run_compiled_direct;
        # keep the parent free of tensor materialization and eager device runs before fork.
        _batches_ready.set()
        return

    # task-submit mode: a background thread waits for all compiles, groups the
    # artifacts into batches and submits one task-submit task per batch.  Runs in
    # the background so pytest's per-item loop starts immediately; TestRunner.run
    # waits on _batches_ready before reading _case_to_batch.
    if execute_mode == "task-submit":
        _submitter_thread = threading.Thread(
            target=_batch_submitter,
            args=(execute_batch_size, cache_dir),
            name="pypto-batch-submitter",
            daemon=True,
        )
        _submitter_thread.start()
    elif not codegen_only:
        # device-pool mode: without this, submission is driven by pytest's
        # sequential item loop -- ``run`` submits one execution and immediately
        # awaits it, so the pool never holds more than one task and every card
        # past the first sits idle. Measured over 19 swimlane cases: 123.9s on
        # one card, 122.2s on four.
        _submitter_thread = threading.Thread(
            target=_pool_submitter,
            args=(runs_by_key,),
            name="pypto-pool-submitter",
            daemon=True,
        )
        _submitter_thread.start()


def _pool_submitter(runs_by_key: "dict[str, list[tuple[PTOTestCase, DfxOptions]]]") -> None:
    """Submit every compiled case's device run(s), in compile-completion order."""
    pending = {cfut: key for key, cfut in _compile_futures.items() if key in runs_by_key}
    for cfut in as_completed(list(pending)):
        key = pending[cfut]
        try:
            artifact = cfut.result()
        except Exception:  # noqa: BLE001 — surfaces on the case's own run()
            continue
        if (
            artifact.error is not None
            or artifact.codegen_only
            or artifact.is_distributed
            or artifact.stage1_only
        ):
            continue
        for tc, eff_dfx in runs_by_key[key]:
            try:
                _schedule_exec_after_golden(tc, key, artifact, dfx=eff_dfx)
            except Exception:  # noqa: BLE001 — likewise; run() re-raises in context
                continue


def artifact_work_dir(test_case: Any, dfx: DfxOptions | None = None) -> "Path | None":
    """Return the effective execution directory for *test_case*, if it has one.

    Resolves to ``<compiled_work_dir>`` when DFX is off and
    ``<compiled_work_dir>/runs/<dfx_tag>`` when DFX is active for the current
    item (or legacy ``PTOTestCase``).
    """
    resolved = _resolve_platform(_pipeline_ctx.get("session_platform", ""), test_case) or None
    try:
        cache_k = _cache_key(
            test_case,
            resolved,
            _pipeline_ctx.get("memory_planner"),
            _current_item_compile["value"],
        )
    except ValueError:
        return None  # no platform bound yet — nothing was compiled for it
    base_dfx = (
        dfx
        if dfx is not None
        else (
            _current_item_dfx["value"]
            if _current_item_dfx["value"] is not None
            else _pipeline_ctx.get("dfx", DfxOptions())
        )
    )
    eff_dfx = _resolve_case_dfx(test_case, base_dfx)
    compiled_dir: Path | None = None
    inline_dir = _inline_exec_dirs.get(_exec_cache_key(cache_k, eff_dfx))
    if inline_dir is not None:
        return inline_dir
    stage1_inline_dir = _inline_exec_dirs.get(cache_k)
    if stage1_inline_dir is not None:
        compiled_dir = stage1_inline_dir
    elif "prepared_cases" in _pipeline_ctx:
        candidate = _pipeline_ctx["prepared_cases"].get(cache_k)
        if candidate is not None and not (candidate / _PREPARED_COMPILE_ERROR_FILE).is_file():
            compiled_dir = candidate
    elif "cache_dir" in _pipeline_ctx or _compile_futures:
        fut = _compile_futures.get(cache_k)
        if fut is not None and fut.done():
            try:
                artifact = fut.result()
            except Exception:  # noqa: BLE001 — a crashed compile has no artifact to point at
                compiled_dir = None
            else:
                compiled_dir = artifact.work_dir if artifact.error is None else None
    else:
        return None
    if compiled_dir is None:
        return None
    effective_codegen_only = bool(
        _pipeline_ctx.get("codegen_only") or _case_is_codegen_only(test_case, _current_item_compile["value"])
    )
    stage1_only = _current_item_stages["value"] == ("compile",)
    if effective_codegen_only or stage1_only or not eff_dfx.any():
        return compiled_dir
    run_dir = compiled_dir / "runs" / _dfx_run_tag(eff_dfx)
    return run_dir if run_dir.exists() else _execution_work_dir(compiled_dir, eff_dfx)


def configure_session_defaults(
    session_platform: str,
    memory_planner: MemoryPlanner | None,
    *,
    device_ids: list[int] | None = None,
) -> None:
    """Record session platform, memory planner, and allocated device IDs."""
    _pipeline_ctx["session_platform"] = session_platform
    _pipeline_ctx["memory_planner"] = memory_planner
    if device_ids is not None:
        _pipeline_ctx["device_ids"] = list(device_ids)


def quiesce_pipeline_before_fork() -> None:
    """Drain background compile and execute tasks in the owning parent before ``os.fork()``."""
    from harness.worker_lease import evict_worker_lease  # noqa: PLC0415

    evict_worker_lease()
    if _pipeline_pid != os.getpid():
        return
    if _compile_futures:
        wait(list(_compile_futures.values()))
    if _submitter_thread is not None and _submitter_thread.is_alive():
        _submitter_thread.join()
    with _execute_futures_lock:
        exec_futs = [fut for fut, _ in _execute_futures.values()]
    if exec_futs:
        wait(exec_futs)
    if _case_to_batch:
        wait([fut for fut, _ in _case_to_batch.values()])


def configure_prepared_cases(
    directory: Path,
    memory_planner: MemoryPlanner | None,
    *,
    session_id: str | None = None,
    device_ids: list[int] | None = None,
    stream_validation: str | None = None,
    ready_keys: list[str] | None = None,
) -> None:
    """Load the final manifest or an immutable subset published before preparation finishes."""
    directory = directory.resolve()
    manifest = directory / "prepared.json"
    if ready_keys is not None:
        if (
            stream_validation is not None
            or not ready_keys
            or any(Path(k).name != k or (directory / k).resolve().parent != directory for k in ready_keys)
        ):
            raise pytest.UsageError(f"Invalid prepared key selection for {directory}")
        keys = ready_keys
    elif not manifest.is_file():
        raise pytest.UsageError(f"Missing {manifest}. Prepare the cases successfully before running them")
    else:
        keys = json.loads(manifest.read_text(encoding="utf-8"))
    _pipeline_ctx.pop("validation_devices", None)
    if stream_validation is not None:
        results = json.loads((directory / "stream-results.json").read_text(encoding="utf-8"))
        devices = results["devices"]
        if not stream_validation or results["session"] != stream_validation or not set(devices) <= set(keys):
            raise pytest.UsageError("Invalid device results for streaming validation")
        keys = devices.keys()
        _pipeline_ctx["validation_devices"] = devices
        session_id = stream_validation
    _pipeline_ctx["prepared_cases"] = {key: directory / key for key in keys}
    _pipeline_ctx["memory_planner"] = memory_planner
    _pipeline_ctx["prepared_session_id"] = session_id or uuid.uuid4().hex
    if device_ids is not None:
        _pipeline_ctx["device_ids"] = list(device_ids)
    _prepared_executed.clear()


def configure_inline_task_submit(
    *,
    task_max_time: int = 600,
    task_queue_timeout: int = 1800,
    task_submit_device: str = "auto",
) -> None:
    """Route the inline (no-pipeline) execute path through task-submit.

    Used when ``--execute-via-task-submit`` is passed *without*
    ``--precompile-workers``: no compile pipeline runs, but ``_run_inline``
    consults ``_pipeline_ctx`` to decide how to execute. DFX still comes from
    the test's ``RunConfig`` on that path, so only the execute-mode toggle and
    task-submit knobs are stashed here.
    """
    _pipeline_ctx["execute_mode"] = "task-submit"
    _pipeline_ctx["task_max_time"] = task_max_time
    _pipeline_ctx["task_queue_timeout"] = task_queue_timeout
    _pipeline_ctx["task_submit_device"] = task_submit_device
    # No compile pipeline here, so there is no batch path: every case is inline
    # and must borrow a card per case via task-submit (the harness host may have
    # no local device). With a pipeline, undiscovered cases stay in-process —
    # see _run_inline.
    _pipeline_ctx["inline_via_task_submit"] = True
    # No _batch_submitter runs on this path, so nothing would ever set
    # _batches_ready. _run_inline still calls _await_all_batches() before its
    # per-case task-submit child (to serialize card init); mark the (empty) batch
    # set ready here so that wait returns immediately instead of hanging forever.
    _case_to_batch.clear()
    _batches_ready.set()


def cleanup_inline_exec_dirs() -> None:
    """Remove per-item inline temporary execution directories (safe in forked children)."""
    _inline_exec_dirs.clear()
    for tmp_dir in _temp_inline_dirs:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    _temp_inline_dirs.clear()


def shutdown_pipeline() -> None:
    """Tear down compile/execute pools; called from ``pytest_sessionfinish``."""
    global _execute_pool, _compile_pools, _pipeline_pid, _submitter_thread  # noqa: PLW0603
    from harness.worker_lease import evict_worker_lease  # noqa: PLC0415

    evict_worker_lease()
    if _pipeline_pid is None or os.getpid() == _pipeline_pid:
        for pool in _compile_pools:
            pool.shutdown(wait=False, cancel_futures=True)
        if _execute_pool is not None:
            _execute_pool.shutdown(wait=False, cancel_futures=True)
    _compile_pools = []
    _execute_pool = None
    _pipeline_pid = None
    _submitter_thread = None
    _case_to_batch.clear()
    _pipeline_ctx.pop("prepared_cases", None)
    _pipeline_ctx.pop("ready_batches", None)
    _pipeline_ctx.pop("validation_devices", None)
    _pipeline_ctx.pop("prepared_session_id", None)
    _pipeline_ctx.pop("runs_by_key", None)
    _prepared_executed.clear()
    cleanup_inline_exec_dirs()
    if _pipeline_ctx.get("execute_mode") == "prepare-only":
        _compile_futures.clear()
    # The memoised futures belong to the pool just shut down; a later session in
    # this process must schedule its own runs rather than await dead ones.
    with _execute_futures_lock:
        _execute_futures.clear()
        _exec_dfx_by_key.clear()
    _batches_ready.clear()
    # NOTE: _batch_stats is intentionally NOT cleared here — pytest_terminal_summary
    # runs *after* sessionfinish (which calls this) and reads it. It is reset at
    # the start of the next pipeline (start_pipeline) instead.


def execution_summary_lines() -> list[str]:
    """End-of-session summary of the task-submit device runs (for the terminal).

    The per-artifact device markers are suppressed to keep pytest's log clean, so
    without this the batched, card-borrowing execution is invisible. Returns one
    line showing how many batches ran, the pass count, and how the runs spread
    across the borrowed cards — or ``[]`` when no batch ran (non-task-submit mode).
    """
    if not _batch_stats:
        return []
    total = sum(n for _, _, n, _ in _batch_stats)
    ok = sum(n for _, n, _, _ in _batch_stats)
    by_device: dict[int | None, int] = {}
    for _, _, n, dev in _batch_stats:
        by_device[dev] = by_device.get(dev, 0) + n
    dist = ", ".join(
        f"device {d}: {c}" if d is not None else f"device ?: {c}"
        for d, c in sorted(by_device.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))
    )
    return [f"{len(_batch_stats)} batch(es), {ok}/{total} device runs ok | cards used: {dist}"]


class TestRunner:
    """Executes PTO test cases via simpler's CodeRunner.

    This runner integrates with simpler's CodeRunner to execute tests:
    1. Generate kernel and orchestration C++ from PyPTO program via ir.compile()
    2. Generate golden.py for reference computation
    3. Use CodeRunner to compile, execute, and validate

    Example:
        runner = TestRunner(RunConfig(platform="a2a3sim"))
        result = runner.run(my_test_case)
        assert result.passed
    """

    __test__ = False  # Not a pytest test class

    def __init__(
        self,
        config: RunConfig | None = None,
        compile_overrides: CompileOverrides | None = None,
    ):
        """Initialize test runner.

        Args:
            config: Test configuration. If None, uses default config.
            compile_overrides: Explicit ``@pytest.mark.compile(...)`` overrides for the active item.
        """
        self.config = config or RunConfig()
        self._compile_overrides: CompileOverrides | None = (
            compile_overrides
            if compile_overrides is not None
            else getattr(config, "_compile_overrides", None)
        )

    def _item_compile_overrides(self) -> CompileOverrides | None:
        return (
            self._compile_overrides if self._compile_overrides is not None else _current_item_compile["value"]
        )

    def _effective_dfx(self, test_case: PTOTestCase) -> DfxOptions:
        base_dfx = (
            _current_item_dfx["value"]
            if _current_item_dfx["value"] is not None
            else self.config.dfx_options()
        )
        return _resolve_case_dfx(test_case, base_dfx)

    def _available_device_ids(self) -> list[int]:
        """Return the device IDs available to this worker (matching ``conftest.device_ids``)."""
        cfg_ids = getattr(self.config, "_available_device_ids", None)
        if isinstance(cfg_ids, list) and cfg_ids:
            return [int(d) for d in cfg_ids]
        ctx_ids = _pipeline_ctx.get("device_ids")
        if isinstance(ctx_ids, list) and ctx_ids:
            return [int(d) for d in ctx_ids]
        env_raw = os.environ.get("TASK_DEVICE", "").strip()
        if env_raw:
            parsed = [int(tok.strip()) for tok in env_raw.split(",") if tok.strip().isdigit()]
            if parsed:
                return parsed
        return [int(self.config.device_id)]

    def _resolve_runtime_rank_count(
        self,
        test_case: PTOTestCase,
        compiled_dir: Path,
    ) -> int:
        """Resolve Stage 2 rank count for an L3+ artifact."""
        from pypto.ir.distributed_compiled_program import DistributedCompiledProgram  # noqa: PLC0415

        mc = _resolve_case_multi_card(test_case)
        if mc is not None:
            return mc
        reloaded = DistributedCompiledProgram.from_dir(compiled_dir)
        param_infos, _, _ = reloaded._get_metadata()
        tensor_params = [p for p in param_infos if p.shape is not None]
        if any(p.shape and p.shape[0] == -1 for p in tensor_params):
            specs = test_case.tensor_specs
            for info, spec in zip(tensor_params, specs, strict=False):
                if info.shape and info.shape[0] == -1 and spec.shape and spec.shape[0] >= 1:
                    return int(spec.shape[0])
        return 1

    def _validate_distributed_outputs(
        self,
        test_case: PTOTestCase,
        actual_outputs: dict[str, Any],
        expected_outputs: dict[str, Any],
        elapsed: float,
        work_dir: Path,
    ) -> RunResult:
        """Run Stage 3 validation on L3+ output tensors using L2's exact comparison rules."""
        from pypto.runtime.device_runner import validate_golden  # noqa: PLC0415

        comparator = _case_comparator(test_case)
        try:
            if comparator is not None:
                comparator(actual_outputs, expected_outputs)
            else:
                validate_golden(
                    actual_outputs,
                    expected_outputs,
                    rtol=test_case.config.rtol,
                    atol=test_case.config.atol,
                )
        except Exception as exc:  # noqa: BLE001 — surfaced as a test failure
            how = (
                "custom compare"
                if comparator is not None
                else f"rtol={test_case.config.rtol}, atol={test_case.config.atol}"
            )
            return _with_work_dir(
                RunResult(
                    passed=False,
                    test_name=test_case.get_name(),
                    error=f"golden validation failed ({how}):\n{exc}\n{traceback.format_exc()}",
                    execution_time=elapsed,
                ),
                work_dir,
            )
        return _with_work_dir(
            RunResult(passed=True, test_name=test_case.get_name(), execution_time=elapsed),
            work_dir,
        )

    @staticmethod
    def _recompute_distributed_expected_from_snapshot(
        test_case: PTOTestCase,
        exec_dir: Path,
        runtime_specs: list[RuntimeTensorSpec],
        output_names: list[str],
    ) -> dict[str, Any]:
        """Compute expected distributed outputs from persisted ``data/in/*.pt`` inputs."""
        import torch  # noqa: PLC0415

        in_specs = [s for s in runtime_specs if not s.is_output or s.init_value is not None]
        has_saved_in = all((exec_dir / "data" / "in" / f"{s.name}.pt").is_file() for s in in_specs)
        if has_saved_in:
            recomputed = {
                s.name: torch.load(exec_dir / "data" / "in" / f"{s.name}.pt", weights_only=True)
                .cpu()
                .contiguous()
                .clone()
                for s in in_specs
            }
            missing = [s for s in runtime_specs if s.name not in recomputed]
            if missing:
                recomputed.update({k: v.cpu().contiguous() for k, v in _materialize_tensors(missing).items()})
        else:
            recomputed = {
                name: tensor.cpu().contiguous()
                for name, tensor in _materialize_tensors(runtime_specs).items()
            }
        test_case.compute_expected(recomputed)
        expected_outputs = {name: recomputed[name] for name in output_names}
        _atomic_save_data_files(expected_outputs, exec_dir / "data" / "out")
        (exec_dir / "data" / ".no_golden").unlink(missing_ok=True)
        return expected_outputs

    def _execute_and_validate_distributed(  # noqa: PLR0912, PLR0913
        self,
        test_case: PTOTestCase,
        compiled_dir: Path,
        exec_dir: Path,
        resolved_platform: str,
        eff_dfx: DfxOptions,
        ovr: CompileOverrides | None,
        *,
        persist_outputs: bool = False,
        already_ran: bool = False,
        validate: bool = True,
    ) -> RunResult:
        """Stage 2 execution + Stage 3 validation for L3+ ``DistributedCompiledProgram`` artifacts."""
        import torch  # noqa: PLC0415
        from pypto.ir.distributed_compiled_program import (  # noqa: PLC0415
            DistributedCompiledProgram,
            DistributedConfig,
        )

        from harness.core.case import Case  # noqa: PLC0415

        start = time.monotonic()
        n_ranks = self._resolve_runtime_rank_count(test_case, compiled_dir)
        if resolved_platform.endswith("sim"):
            target_device_ids = list(range(n_ranks))
        else:
            available = self._available_device_ids()
            if len(available) < n_ranks:
                _last_device["value"] = None
                pytest.skip(f"{test_case.get_name()} requires {n_ranks} devices, got {available}")
            target_device_ids = available[:n_ranks]

        _last_device["value"] = target_device_ids[0] if target_device_ids else None
        output_names = [s.name for s in test_case.tensor_specs if s.is_output]
        comparator = _case_comparator(test_case)
        has_golden = not isinstance(test_case, Case) or test_case.golden is not None
        no_golden_marker = exec_dir / "data" / ".no_golden"
        runtime_specs = [
            RuntimeTensorSpec(
                name=spec.name,
                shape=spec.shape,
                dtype=spec.dtype.torch_dtype,
                init_value=spec.init_value,
                is_output=spec.is_output,
            )
            for spec in test_case.tensor_specs
        ]

        if already_ran and persist_outputs:
            if not validate:
                return _with_work_dir(
                    RunResult(
                        passed=True,
                        test_name=test_case.get_name(),
                        execution_time=time.monotonic() - start,
                    ),
                    exec_dir,
                )
            try:
                _require_golden_or_compare(test_case)
            except Exception as exc:  # noqa: BLE001 — surfaced as a test failure
                return _with_work_dir(
                    RunResult(
                        passed=False,
                        test_name=test_case.get_name(),
                        error=f"golden validation failed:\n{exc}\n{traceback.format_exc()}",
                        execution_time=time.monotonic() - start,
                    ),
                    exec_dir,
                )
            actual_outputs = {
                name: torch.load(exec_dir / "data" / "actual" / f"{name}.pt", weights_only=True)
                for name in output_names
            }
            if has_golden and no_golden_marker.is_file():
                expected_outputs = self._recompute_distributed_expected_from_snapshot(
                    test_case, exec_dir, runtime_specs, output_names
                )
            else:
                expected_outputs = {
                    name: torch.load(exec_dir / "data" / "out" / f"{name}.pt", weights_only=True)
                    for name in output_names
                }
            return self._validate_distributed_outputs(
                test_case, actual_outputs, expected_outputs, time.monotonic() - start, exec_dir
            )

        arch, exec_mode = _parse_platform(resolved_platform)
        rt_kind = _resolve_case_runtime(test_case, ovr)
        if rt_kind is not None:
            runtime_str = passes.runtime_kind_to_name(rt_kind)
        else:
            runtime_str = DistributedCompiledProgram.from_dir(compiled_dir)._distributed_config.runtime

        dc = DistributedConfig(
            device_ids=list(target_device_ids),
            num_sub_workers=_resolve_case_num_sub_workers(test_case, ovr),
            runtime=runtime_str,
            aicpu_thread_num=_resolve_case_aicpu_thread_num(test_case, ovr),
        )
        compiled = DistributedCompiledProgram.from_dir(
            exec_dir,
            backend_type=arch,
            execution_mode=exec_mode,
            distributed_config=dc,
        )

        actual_tensors = {
            name: tensor.cpu().contiguous() for name, tensor in _materialize_tensors(runtime_specs).items()
        }
        expected_tensors = {name: tensor.clone() for name, tensor in actual_tensors.items()}
        ordered_args = [actual_tensors[spec.name] for spec in test_case.tensor_specs]

        exec_run_config = replace(
            self.config,
            arch=arch,
            execution_mode=exec_mode,
            enable_chip_swimlane=eff_dfx.enable_chip_swimlane,
            enable_dump_args=eff_dfx.enable_dump_args,
            enable_pmu=eff_dfx.enable_pmu,
            enable_dep_gen=eff_dfx.enable_dep_gen,
            enable_scope_stats=eff_dfx.enable_scope_stats,
        )
        from harness.worker_lease import evict_worker_lease  # noqa: PLC0415

        evict_worker_lease()
        compiled(*ordered_args, config=exec_run_config)

        in_snapshot = {
            s.name: expected_tensors[s.name]
            for s in runtime_specs
            if not s.is_output or s.init_value is not None
        }
        actual_outputs = {name: actual_tensors[name] for name in output_names}
        if not validate:
            if persist_outputs:
                _atomic_save_data_files(in_snapshot, exec_dir / "data" / "in")
                _atomic_save_data_files(actual_outputs, exec_dir / "data" / "actual")
                _atomic_save_data_files(
                    {name: expected_tensors[name] for name in output_names},
                    exec_dir / "data" / "out",
                )
                no_golden_marker.parent.mkdir(parents=True, exist_ok=True)
                no_golden_marker.touch()
            return _with_work_dir(
                RunResult(
                    passed=True,
                    test_name=test_case.get_name(),
                    execution_time=time.monotonic() - start,
                ),
                exec_dir,
            )

        if has_golden or comparator is None:
            test_case.compute_expected(expected_tensors)
        expected_outputs = {name: expected_tensors[name] for name in output_names}
        if persist_outputs:
            _atomic_save_data_files(in_snapshot, exec_dir / "data" / "in")
            _atomic_save_data_files(actual_outputs, exec_dir / "data" / "actual")
            _atomic_save_data_files(expected_outputs, exec_dir / "data" / "out")
            if has_golden:
                no_golden_marker.unlink(missing_ok=True)

        return self._validate_distributed_outputs(
            test_case, actual_outputs, expected_outputs, time.monotonic() - start, exec_dir
        )

    def _run_compiled_distributed(  # noqa: PLR0913
        self,
        test_case: PTOTestCase,
        cache_k: str,
        compiled_dir: Path,
        resolved_platform: str,
        eff_dfx: DfxOptions,
        ovr: CompileOverrides | None,
        *,
        validate: bool = True,
    ) -> RunResult:
        """Execute a precompiled Stage 1 L3+ artifact (pipeline / forked mode)."""
        start = time.monotonic()
        exec_k = _exec_cache_key(cache_k, eff_dfx)
        exec_dir = _execution_work_dir(compiled_dir, eff_dfx)
        try:
            if eff_dfx.any():
                _inline_exec_dirs[exec_k] = exec_dir
            return self._execute_and_validate_distributed(
                test_case,
                compiled_dir,
                exec_dir,
                resolved_platform,
                eff_dfx,
                ovr,
                validate=validate,
            )
        except Exception as exc:
            return _with_work_dir(
                RunResult(
                    passed=False,
                    test_name=test_case.get_name(),
                    error=f"Distributed execution of {exec_k} failed: {exc}\n{traceback.format_exc()}",
                    execution_time=time.monotonic() - start,
                ),
                exec_dir,
            )

    def _run_prepared_distributed(  # noqa: PLR0913
        self,
        case: PTOTestCase,
        key: str,
        compiled_dir: Path,
        platform: str,
        eff_dfx: DfxOptions,
        ovr: CompileOverrides | None,
        *,
        validate: bool = True,
    ) -> RunResult:
        """Execute a prepared Stage 1 L3+ artifact with cross-item session deduplication."""
        n_ranks = self._resolve_runtime_rank_count(case, compiled_dir)
        if not platform.endswith("sim"):
            available = self._available_device_ids()
            if len(available) < n_ranks:
                _last_device["value"] = None
                pytest.skip(f"{case.get_name()} requires {n_ranks} devices, got {available}")

        exec_k = _exec_cache_key(key, eff_dfx)
        session_id = _pipeline_ctx.get("prepared_session_id") or ""
        exec_dir = _execution_work_dir(compiled_dir, eff_dfx)
        with (exec_dir / ".execute.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            done_marker = exec_dir / ".executed.session"
            recorded_id = done_marker.read_text(encoding="utf-8").strip() if done_marker.is_file() else ""
            already_ran = exec_k in _prepared_executed or (bool(session_id) and recorded_id == session_id)
            if already_ran and not (exec_dir / "data" / "actual").is_dir():
                already_ran = False
            if not already_ran:
                outputs = exec_dir / "dfx_outputs"
                if _dfx_run_tag(eff_dfx) and outputs.is_dir():
                    archive = Path(tempfile.mkdtemp(prefix="previous-", dir=exec_dir))
                    outputs.rename(archive / outputs.name)
            result = self._execute_and_validate_distributed(
                case,
                compiled_dir,
                exec_dir,
                platform,
                eff_dfx,
                ovr,
                persist_outputs=True,
                already_ran=already_ran,
                validate=validate,
            )
            if not already_ran and result.passed:
                if session_id:
                    done_marker.write_text(f"{session_id}\n", encoding="utf-8")
            if result.passed:
                _prepared_executed.add(exec_k)
            return result

    def _compile_inline_stage1(
        self,
        working_case: PTOTestCase,
        resolved_platform: str,
        cache_k: str,
        ovr: CompileOverrides | None,
        *,
        effective_codegen_only: bool,
    ) -> Path:
        """Compile *working_case* inline (Stage 1 only: codegen + C++ binaries, no golden)."""
        cached_dir = _inline_exec_dirs.get(cache_k)
        if cached_dir is not None and cached_dir.is_dir():
            return cached_dir

        work_dir, use_temp = _inline_work_dir(self.config, working_case.get_name(), resolved_platform)
        _pipeline_ctx.setdefault("session_platform", resolved_platform)
        if "cache_dir" not in _pipeline_ctx and "prepared_cases" not in _pipeline_ctx:
            _pipeline_ctx.setdefault("memory_planner", self.config.memory_planner)
        if use_temp and work_dir not in _temp_inline_dirs:
            _temp_inline_dirs.append(work_dir)

        backend_type = platform_to_backend(resolved_platform)
        _install_backend(backend_type)
        program = working_case.get_program()
        if program is None:
            raise ValueError(
                f"Test case {working_case.get_name()} must implement get_program() "
                "to return a @pl.program class or ir.Program"
            )
        _compile_case_program(
            working_case,
            program,
            output_dir=str(work_dir),
            strategy=_resolve_case_strategy(working_case, ovr),
            backend_type=backend_type,
            execution_mode=_parse_platform(resolved_platform)[1],
            dump_passes=bool(self.config.dump_passes or _case_dumps_passes(working_case, ovr)),
            analyze_auto_scopes_for_deps=self.config.analyze_auto_scopes_for_deps,
            memory_planner=_resolve_case_memory_planner(working_case, self.config.memory_planner, ovr),
            enable_pypto_l0c_double_buffer=_resolve_case_l0c_double_buffer(working_case, ovr),
            sync_strategy=_resolve_case_sync_strategy(working_case, ovr) or self.config.sync_strategy,
            enable_software_pipeline=(
                _resolve_case_software_pipeline(working_case, ovr)
                if _resolve_case_software_pipeline(working_case, ovr) is not None
                else self.config.enable_software_pipeline
            ),
            compile_overrides=ovr,
            codegen_only=effective_codegen_only,
        )
        is_dist = _is_distributed_artifact_dir(work_dir) or _is_distributed_program(program)
        _verify_compiled_artifacts(
            work_dir,
            working_case.get_name(),
            is_distributed=is_dist,
            codegen_only=effective_codegen_only,
        )
        if not effective_codegen_only:
            if is_dist:
                _prebuild_distributed_chips(work_dir, resolved_platform)
            else:
                from pypto.runtime.device_runner import _compile_and_assemble  # noqa: PLC0415

                _compile_and_assemble(work_dir, resolved_platform)
        _inline_exec_dirs[cache_k] = work_dir
        return work_dir

    def _resolve_stage1_work_dir(
        self,
        test_case: PTOTestCase,
        ovr: CompileOverrides | None,
    ) -> tuple[PTOTestCase, str, Path, bool]:
        """Resolve or compile the Stage 1 artifact directory for *test_case*."""
        from harness.core.case import Case  # noqa: PLC0415

        resolved_platform = _resolve_platform(self.config.platform, test_case)
        if isinstance(test_case, Case):
            working_case: PTOTestCase = (
                test_case
                if test_case.get_platform() is not None
                else test_case.for_platform(resolved_platform)
            )
        else:
            _bind_item_platform(test_case, resolved_platform)
            working_case = test_case

        cache_k = _cache_key(
            working_case,
            resolved_platform,
            self.config.memory_planner,
            ovr,
            session_software_pipeline=bool(self.config.enable_software_pipeline),
        )
        per_item_codegen_only = _case_is_codegen_only(working_case, ovr)
        effective_codegen_only = bool(
            self.config.codegen_only or _pipeline_ctx.get("codegen_only") or per_item_codegen_only
        )
        in_forked_child = _pipeline_pid is not None and os.getpid() != _pipeline_pid
        use_prepared = (
            "prepared_cases" in _pipeline_ctx
            and not _pipeline_ctx.get("codegen_only")
            and (
                not self.config.codegen_only
                or (per_item_codegen_only and cache_k in _pipeline_ctx["prepared_cases"])
            )
        )

        if use_prepared:
            compiled_dir = _pipeline_ctx["prepared_cases"].get(cache_k)
            if compiled_dir is None:
                raise ValueError(f"No prepared artifact for {cache_k}")
            err_file = compiled_dir / _PREPARED_COMPILE_ERROR_FILE
            if err_file.is_file():
                _last_device["value"] = None
                err = err_file.read_text(encoding="utf-8")
                raise AssertionError(f"Pre-compilation of {cache_k} failed:\n{err}")
            work_dir = compiled_dir
        elif (cfut := _compile_futures.get(cache_k)) is not None and (not in_forked_child or cfut.done()):
            artifact = cfut.result()
            if artifact.error is not None:
                _last_device["value"] = None
                raise AssertionError(f"Pre-compilation of {cache_k} failed:\n{artifact.error}")
            work_dir = artifact.work_dir
        else:
            work_dir = self._compile_inline_stage1(
                working_case,
                resolved_platform,
                cache_k,
                ovr,
                effective_codegen_only=effective_codegen_only,
            )
        return working_case, resolved_platform, work_dir, effective_codegen_only

    def compile_stage1(self, test_case: PTOTestCase) -> RunResult:
        """Run Stage 1 compilation only and return a :class:`RunResult` carrying ``work_dir``."""
        start = time.monotonic()
        _last_device["value"] = None
        ovr = self._item_compile_overrides()
        try:
            working_case, _plat, work_dir, _cg = self._resolve_stage1_work_dir(test_case, ovr)
        except Exception as exc:  # noqa: BLE001 — surfaced via CaseRun.assert_passed() / .compiled
            return _with_work_dir(
                RunResult(
                    passed=False,
                    test_name=test_case.get_name(),
                    error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                    execution_time=time.monotonic() - start,
                ),
                artifact_work_dir(test_case),
            )
        return _with_work_dir(
            RunResult(
                passed=True,
                test_name=working_case.get_name(),
                execution_time=time.monotonic() - start,
            ),
            work_dir,
        )

    def compile(self, test_case: PTOTestCase) -> Any:
        """Run Stage 1 only and return a ready-to-dispatch compiled program."""
        ovr = self._item_compile_overrides()
        working_case, resolved_platform, work_dir, effective_codegen_only = self._resolve_stage1_work_dir(
            test_case, ovr
        )

        if effective_codegen_only:
            for sibling in _current_item_precompile_cases["value"]:
                if sibling.get_name() != working_case.get_name():
                    self._resolve_stage1_work_dir(sibling, ovr)
            _last_device["value"] = None
            pytest.skip(
                f"{working_case.get_name()}: Stage 1 codegen succeeded; "
                "skipping runtime execution under codegen_only"
            )

        arch, exec_mode = _parse_platform(resolved_platform)
        if _is_distributed_artifact_dir(work_dir):
            from pypto.ir.distributed_compiled_program import (  # noqa: PLC0415
                DistributedCompiledProgram,
                DistributedConfig,
            )

            n_ranks = self._resolve_runtime_rank_count(working_case, work_dir)
            if resolved_platform.endswith("sim"):
                target_device_ids = list(range(n_ranks))
            else:
                available = self._available_device_ids()
                if len(available) < n_ranks:
                    _last_device["value"] = None
                    pytest.skip(f"{working_case.get_name()} requires {n_ranks} devices, got {available}")
                target_device_ids = available[:n_ranks]
            _last_device["value"] = target_device_ids[0] if target_device_ids else None

            rt_kind = _resolve_case_runtime(working_case, ovr)
            if rt_kind is not None:
                runtime_str = passes.runtime_kind_to_name(rt_kind)
            else:
                runtime_str = DistributedCompiledProgram.from_dir(work_dir)._distributed_config.runtime
            dc = DistributedConfig(
                device_ids=list(target_device_ids),
                num_sub_workers=_resolve_case_num_sub_workers(working_case, ovr),
                runtime=runtime_str,
                aicpu_thread_num=_resolve_case_aicpu_thread_num(working_case, ovr),
            )
            from harness.worker_lease import evict_worker_lease  # noqa: PLC0415

            evict_worker_lease()
            return DistributedCompiledProgram.from_dir(
                work_dir,
                backend_type=arch,
                execution_mode=exec_mode,
                distributed_config=dc,
            )

        from pypto.ir.compiled_program import CompiledProgram  # noqa: PLC0415

        _last_device["value"] = self.config.device_id
        return CompiledProgram.from_dir(work_dir, backend_type=arch, execution_mode=exec_mode)

    def run(self, test_case: PTOTestCase, *, validate: bool = True) -> RunResult:
        """Run a test case and return results.

        When the test case was discovered at collection time, this method
        waits for its compile future, rewrites ``golden.py`` with the
        test's real ``RunConfig`` (compile-time golden used default 1e-5
        tolerances because test classes are instantiated without args at
        collection), then submits and awaits the execute task.  Otherwise
        the legacy inline path runs on the calling thread.

        Args:
            test_case: The test case to run.

        Returns:
            RunResult with pass/fail status and details.
        """
        resolved_platform = _resolve_platform(self.config.platform, test_case)
        _bind_item_platform(test_case, resolved_platform)
        ovr = self._item_compile_overrides()
        cache_k = _cache_key(
            test_case,
            resolved_platform,
            self.config.memory_planner,
            ovr,
            session_software_pipeline=bool(self.config.enable_software_pipeline),
        )
        eff_dfx = self._effective_dfx(test_case)
        exec_k = _exec_cache_key(cache_k, eff_dfx)
        per_item_codegen_only = _case_is_codegen_only(test_case, ovr)
        effective_codegen_only = bool(
            self.config.codegen_only or _pipeline_ctx.get("codegen_only") or per_item_codegen_only
        )
        use_prepared = (
            "prepared_cases" in _pipeline_ctx
            and not _pipeline_ctx.get("codegen_only")
            and (
                not self.config.codegen_only
                or (per_item_codegen_only and cache_k in _pipeline_ctx["prepared_cases"])
            )
        )
        if use_prepared:
            return self._run_prepared(test_case, cache_k, resolved_platform, eff_dfx, validate=validate)
        in_forked_child = _pipeline_pid is not None and os.getpid() != _pipeline_pid
        cfut = _compile_futures.get(cache_k)
        if cfut is not None and (not in_forked_child or cfut.done()):
            try:
                artifact = cfut.result()
            except Exception as exc:
                _last_device["value"] = None
                return RunResult(
                    passed=False,
                    test_name=test_case.get_name(),
                    error=f"compile task crashed: {exc}\n{traceback.format_exc()}",
                    execution_time=0.0,
                )
            # Pre-compilation failure / codegen-only must be handled BEFORE the
            # task-submit batch path: the batch submitter skips errored and
            # codegen-only artifacts (they never enter ``_case_to_batch``), so
            # otherwise a compile failure would surface as the misleading "compiled
            # but was not assigned to any batch" instead of its real traceback.
            if artifact.error is not None:
                _last_device["value"] = None
                return _with_work_dir(
                    RunResult(
                        passed=False,
                        test_name=test_case.get_name(),
                        error=f"Pre-compilation failed: {artifact.error}",
                        execution_time=0.0,
                    ),
                    artifact.work_dir,
                )
            if effective_codegen_only or artifact.codegen_only:
                _last_device["value"] = None
                return _with_work_dir(
                    RunResult(
                        passed=True,
                        test_name=test_case.get_name(),
                        execution_time=0.0,
                    ),
                    artifact.work_dir,
                )
            if artifact.is_distributed or _is_distributed_artifact_dir(artifact.work_dir):
                return self._run_compiled_distributed(
                    test_case,
                    cache_k,
                    artifact.work_dir,
                    artifact.resolved_platform,
                    eff_dfx,
                    ovr,
                    validate=validate,
                )
            if in_forked_child:
                return self._run_compiled_direct(
                    test_case, cache_k, artifact, eff_dfx, await_batches=False, validate=validate
                )
            if _pipeline_ctx.get("execute_mode") == "task-submit" and not artifact.resolved_platform.endswith(
                "sim"
            ):
                # task-submit: this case's device run was batched and submitted by
                # the background _batch_submitter.  Wait for the batches to be
                # assigned, await this case's batch, pick out its per-artifact
                # result, then validate the persisted outputs with THIS test's
                # real tolerance.  The device run itself was tolerance-independent
                # and ran (with its whole batch) in one hot process.
                _batches_ready.wait()
                entry = _case_to_batch.get(exec_k)
                if entry is not None:
                    batch_fut, work_dir = entry
                    try:
                        batch_results = batch_fut.result()
                    except Exception as exc:
                        _last_device["value"] = None
                        return _with_work_dir(
                            RunResult(
                                passed=False,
                                test_name=test_case.get_name(),
                                error=f"batch execute crashed: {exc}\n{traceback.format_exc()}",
                                execution_time=0.0,
                            ),
                            work_dir,
                        )
                    ok, error, device = batch_results.get(
                        str(work_dir), (False, "no batch result for case", None)
                    )
                    _last_device["value"] = device
                    if not ok:
                        return _with_work_dir(
                            RunResult(
                                passed=False,
                                test_name=test_case.get_name(),
                                error=error,
                                execution_time=0.0,
                            ),
                            work_dir,
                        )
                    return _with_work_dir(
                        _validate_after_device_run(test_case, work_dir, 0.0)
                        if validate
                        else RunResult(passed=True, test_name=test_case.get_name(), execution_time=0.0),
                        work_dir,
                    )
                return self._run_compiled_direct(
                    test_case, cache_k, artifact, eff_dfx, await_batches=True, validate=validate
                )
            # device-pool / sim / codegen-only: legacy lazy per-item path
            # (run() rewrites golden + submits + validates in-process).
            exec_fut = _schedule_exec_after_golden(
                test_case, cache_k, artifact, dfx=eff_dfx, validate=validate
            )
            try:
                result = exec_fut.result()
            except Exception as exc:
                _last_device["value"] = None
                return _with_work_dir(
                    RunResult(
                        passed=False,
                        test_name=test_case.get_name(),
                        error=f"execute task crashed: {exc}\n{traceback.format_exc()}",
                        execution_time=0.0,
                    ),
                    _execution_work_dir(artifact.work_dir, eff_dfx),
                )
            _last_device["value"] = _executed_device.get(exec_k)
            return _with_work_dir(result, _execution_work_dir(artifact.work_dir, eff_dfx))
        _last_device["value"] = self.config.device_id
        return self._run_inline(test_case, resolved_platform, eff_dfx, validate=validate)

    def _run_compiled_direct(  # noqa: PLR0913
        self,
        test_case: PTOTestCase,
        cache_k: str,
        artifact: CompileArtifact,
        eff_dfx: DfxOptions,
        *,
        await_batches: bool,
        validate: bool = True,
    ) -> RunResult:
        """Execute an already-compiled Stage 1 artifact directly without parent pools."""
        from harness.worker_lease import execute_artifact_with_lease  # noqa: PLC0415

        start = time.monotonic()
        _last_device["value"] = self.config.device_id
        exec_k = _exec_cache_key(cache_k, eff_dfx)
        exec_dir = artifact.work_dir
        try:
            _ensure_base_golden(test_case, artifact.work_dir, compute_expected=validate)
            exec_dir = _execution_work_dir(artifact.work_dir, eff_dfx)
            if validate:
                _write_golden_for_test_case(test_case, exec_dir / "golden.py")
            else:
                _write_golden_for_test_case(test_case, exec_dir / "golden.py", compute_expected=False)
            if _pipeline_ctx.get("execute_mode") == "task-submit" and not artifact.resolved_platform.endswith(
                "sim"
            ):
                if await_batches:
                    _await_all_batches()
                passed, error, device = _run_artifact_via_task_submit(
                    exec_dir,
                    artifact.resolved_platform,
                    eff_dfx,
                    _pipeline_ctx.get("task_max_time", 600),
                    _pipeline_ctx.get("task_queue_timeout", 1800),
                    _pipeline_ctx.get("task_submit_device", "auto"),
                )
                _last_device["value"] = device
                if not passed:
                    return _with_work_dir(
                        RunResult(
                            passed=False,
                            test_name=test_case.get_name(),
                            error=error,
                            execution_time=time.monotonic() - start,
                        ),
                        exec_dir,
                    )
            else:
                execute_artifact_with_lease(
                    exec_dir,
                    artifact.resolved_platform,
                    self.config.device_id,
                    dfx=eff_dfx,
                    validate=False,
                )
            if eff_dfx.any():
                _inline_exec_dirs[exec_k] = exec_dir
            elapsed = time.monotonic() - start
            return _with_work_dir(
                _validate_after_device_run(test_case, exec_dir, elapsed)
                if validate
                else RunResult(passed=True, test_name=test_case.get_name(), execution_time=elapsed),
                exec_dir,
            )
        except Exception as exc:
            return _with_work_dir(
                RunResult(
                    passed=False,
                    test_name=test_case.get_name(),
                    error=f"Direct compiled execution of {exec_k} failed: {exc}\n{traceback.format_exc()}",
                    execution_time=time.monotonic() - start,
                ),
                exec_dir,
            )

    def _run_prepared(
        self,
        case: PTOTestCase,
        key: str,
        platform: str,
        dfx: DfxOptions | None = None,
        *,
        validate: bool = True,
    ) -> RunResult:
        from harness.worker_lease import execute_artifact_with_lease  # noqa: PLC0415

        start = time.monotonic()
        _last_device["value"] = self.config.device_id
        eff_dfx = dfx if dfx is not None else self._effective_dfx(case)
        ovr = self._item_compile_overrides()
        effective_codegen_only = bool(
            self.config.codegen_only or _pipeline_ctx.get("codegen_only") or _case_is_codegen_only(case, ovr)
        )
        exec_k = _exec_cache_key(key, eff_dfx)
        session_id = _pipeline_ctx.get("prepared_session_id") or ""
        exec_dir: Path | None = None
        try:
            compiled_dir = _pipeline_ctx["prepared_cases"].get(key)
            if compiled_dir is None:
                raise ValueError(f"No prepared artifact for {key}")
            err_file = compiled_dir / _PREPARED_COMPILE_ERROR_FILE
            if err_file.is_file():
                _last_device["value"] = None
                return _with_work_dir(
                    RunResult(
                        passed=False,
                        test_name=case.get_name(),
                        error=f"Pre-compilation failed: {err_file.read_text(encoding='utf-8')}",
                        execution_time=0.0,
                    ),
                    compiled_dir,
                )
            if effective_codegen_only:
                _last_device["value"] = None
                return _with_work_dir(
                    RunResult(
                        passed=True,
                        test_name=case.get_name(),
                        execution_time=0.0,
                    ),
                    compiled_dir,
                )
            validation_devices = _pipeline_ctx.get("validation_devices")
            if validation_devices is not None:
                _last_device["value"] = validation_devices[key]
                if eff_dfx.any() or _is_distributed_artifact_dir(compiled_dir):
                    raise ValueError(f"Unexpected device-only case in streaming validation: {key}")
            if _is_distributed_artifact_dir(compiled_dir):
                return self._run_prepared_distributed(
                    case, key, compiled_dir, platform, eff_dfx, ovr, validate=validate
                )

            # Materialize or upgrade golden.py in compiled_dir before building DFX run views.
            _ensure_base_golden(case, compiled_dir, compute_expected=validate)
            exec_dir = _execution_work_dir(compiled_dir, eff_dfx)
            if exec_dir != compiled_dir:
                _ensure_base_golden(case, exec_dir, compute_expected=validate)
            # Distinct pytest items (and sibling xdist workers in this consumer
            # invocation) can share a (case, dfx), while a subsequent consumer
            # invocation carries a fresh session_id and re-executes on hardware.
            with (exec_dir / ".execute.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                done_marker = exec_dir / ".executed.session"
                recorded_id = done_marker.read_text(encoding="utf-8").strip() if done_marker.is_file() else ""
                already_ran = exec_k in _prepared_executed or (bool(session_id) and recorded_id == session_id)
                if validation_devices is not None and (
                    recorded_id != session_id or not any((exec_dir / "data/actual").iterdir())
                ):
                    # This pytest process has no card. A missing result must never fall through
                    # to the local executor, even for a second item sharing this compile key.
                    raise ValueError(f"Missing current streaming output for {key}")
                if not already_ran:
                    # Keep previous recordings out of CaseRun's lookup, but preserve
                    # their sidecars together for offline analysis across sessions.
                    outputs = exec_dir / "dfx_outputs"
                    if _dfx_run_tag(eff_dfx) and outputs.is_dir():
                        archive = Path(tempfile.mkdtemp(prefix="previous-", dir=exec_dir))
                        outputs.rename(archive / outputs.name)
                    execute_artifact_with_lease(
                        exec_dir, platform, self.config.device_id, dfx=eff_dfx, validate=False
                    )
                    if session_id:
                        done_marker.write_text(f"{session_id}\n", encoding="utf-8")
                _prepared_executed.add(exec_k)
                elapsed = time.monotonic() - start
                return _with_work_dir(
                    _validate_after_device_run(case, exec_dir, elapsed)
                    if validate
                    else RunResult(passed=True, test_name=case.get_name(), execution_time=elapsed),
                    exec_dir,
                )
        except Exception as exc:
            return _with_work_dir(
                RunResult(
                    passed=False,
                    test_name=case.get_name(),
                    error=f"Prepared execution of {key} failed: {exc}\n{traceback.format_exc()}",
                    execution_time=time.monotonic() - start,
                ),
                exec_dir,
            )

    def _register_inline_work_dir(
        self,
        test_case: PTOTestCase,
        resolved_platform: str,
        eff_dfx: DfxOptions,
        work_dir: Path,
        use_temp: bool,
    ) -> None:
        """Register *work_dir* in ``_inline_exec_dirs`` for the duration of the active test item."""
        _pipeline_ctx.setdefault("session_platform", resolved_platform)
        if "cache_dir" not in _pipeline_ctx and "prepared_cases" not in _pipeline_ctx:
            _pipeline_ctx.setdefault("memory_planner", self.config.memory_planner)
        cache_k = _cache_key(
            test_case,
            resolved_platform,
            self.config.memory_planner,
            self._item_compile_overrides(),
            session_software_pipeline=bool(self.config.enable_software_pipeline),
        )
        _inline_exec_dirs[_exec_cache_key(cache_k, eff_dfx)] = work_dir
        if use_temp and work_dir not in _temp_inline_dirs:
            _temp_inline_dirs.append(work_dir)

    def _run_inline(
        self,
        test_case: PTOTestCase,
        resolved_platform: str,
        dfx: DfxOptions | None = None,
        *,
        validate: bool = True,
    ) -> RunResult:
        """Compile + execute on the calling thread.

        Used when ``--precompile-workers`` was not passed (pipeline disabled)
        or for test cases that were not discoverable at collection time
        (e.g. constructed dynamically inside a test body).
        """
        start_time = time.time()
        test_name = test_case.get_name()
        eff_dfx = dfx if dfx is not None else self._effective_dfx(test_case)
        ovr = self._item_compile_overrides()
        effective_codegen_only = bool(self.config.codegen_only or _case_is_codegen_only(test_case, ovr))

        work_dir, use_temp = _inline_work_dir(self.config, test_name, resolved_platform)
        self._register_inline_work_dir(test_case, resolved_platform, eff_dfx, work_dir, use_temp)

        try:
            backend_type = platform_to_backend(resolved_platform)
            _install_backend(backend_type)

            program = test_case.get_program()
            if program is None:
                raise ValueError(
                    f"Test case {test_name} must implement get_program() "
                    "to return a @pl.program class or ir.Program"
                )

            strategy = _resolve_case_strategy(test_case, ovr)
            _compile_case_program(
                test_case,
                program,
                output_dir=str(work_dir),
                strategy=strategy,
                backend_type=backend_type,
                execution_mode=_parse_platform(resolved_platform)[1],
                dump_passes=bool(self.config.dump_passes or _case_dumps_passes(test_case, ovr)),
                analyze_auto_scopes_for_deps=self.config.analyze_auto_scopes_for_deps,
                memory_planner=_resolve_case_memory_planner(test_case, self.config.memory_planner, ovr),
                enable_pypto_l0c_double_buffer=_resolve_case_l0c_double_buffer(test_case, ovr),
                sync_strategy=_resolve_case_sync_strategy(test_case, ovr) or self.config.sync_strategy,
                enable_software_pipeline=(
                    _resolve_case_software_pipeline(test_case, ovr)
                    if _resolve_case_software_pipeline(test_case, ovr) is not None
                    else self.config.enable_software_pipeline
                ),
                compile_overrides=ovr,
                codegen_only=effective_codegen_only,
            )

            is_dist = _is_distributed_artifact_dir(work_dir) or _is_distributed_program(program)
            _verify_compiled_artifacts(
                work_dir,
                test_name,
                is_distributed=is_dist,
                codegen_only=effective_codegen_only,
            )

            if effective_codegen_only:
                _last_device["value"] = None
                return _with_work_dir(
                    RunResult(
                        passed=True,
                        test_name=test_name,
                        execution_time=time.time() - start_time,
                    ),
                    work_dir,
                )

            if is_dist:
                _prebuild_distributed_chips(work_dir, resolved_platform)
                return self._execute_and_validate_distributed(
                    test_case,
                    work_dir,
                    work_dir,
                    resolved_platform,
                    eff_dfx,
                    ovr,
                    validate=validate,
                )

            if validate:
                _require_golden_or_compare(test_case)
                golden_path = work_dir / "golden.py"
                _write_golden_for_test_case(test_case, golden_path)
            else:
                golden_path = work_dir / "golden.py"
                _write_golden_for_test_case(test_case, golden_path, compute_expected=False)

            from pypto.runtime.device_runner import _compile_and_assemble  # noqa: PLC0415

            chip_callable, runtime_name, runtime_config = _compile_and_assemble(
                work_dir,
                resolved_platform,
            )
            enable_sdma = bool(runtime_config.get("enable_sdma", False))
            if _pipeline_ctx.get("inline_via_task_submit") and not resolved_platform.endswith("sim"):
                _await_all_batches()
                passed, error, device = _run_artifact_via_task_submit(
                    work_dir,
                    resolved_platform,
                    eff_dfx,
                    _pipeline_ctx.get("task_max_time", 600),
                    _pipeline_ctx.get("task_queue_timeout", 1800),
                    _pipeline_ctx.get("task_submit_device", "auto"),
                )
                if device is not None:
                    _last_device["value"] = device
                if not passed:
                    return _with_work_dir(
                        RunResult(
                            passed=False,
                            test_name=test_name,
                            error=error,
                            execution_time=time.time() - start_time,
                        ),
                        work_dir,
                    )
                elapsed = time.time() - start_time
                return _with_work_dir(
                    _validate_after_device_run(test_case, work_dir, elapsed)
                    if validate
                    else RunResult(passed=True, test_name=test_name, execution_time=elapsed),
                    work_dir,
                )
            from harness.worker_lease import execute_golden_case_with_lease  # noqa: PLC0415

            comparator = _case_comparator(test_case)
            execute_golden_case_with_lease(
                _execute_golden_case,
                work_dir,
                golden_path,
                chip_callable,
                runtime_name,
                resolved_platform,
                self.config.device_id,
                dfx=eff_dfx,
                enable_sdma=enable_sdma,
                validate=validate and comparator is None,
                actual_out_dir=(work_dir / "data" / "actual")
                if (validate and comparator is not None)
                else None,
            )
            if validate and comparator is not None:
                _compare_persisted_outputs(work_dir, comparator)

            return _with_work_dir(
                RunResult(
                    passed=True,
                    test_name=test_name,
                    execution_time=time.time() - start_time,
                ),
                work_dir,
            )

        except Exception as e:
            return _with_work_dir(
                RunResult(
                    passed=False,
                    test_name=test_name,
                    error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
                    execution_time=time.time() - start_time,
                ),
                work_dir,
            )


class TestSuite:
    """Collection of test cases that can be run together."""

    __test__ = False  # Not a pytest test class

    def __init__(self, name: str, config: RunConfig | None = None):
        """Initialize test suite.

        Args:
            name: Suite name.
            config: Configuration for all tests in suite.
        """
        self.name = name
        self.config = config or RunConfig()
        self._test_cases: list = []

    def add_test(self, test_case: PTOTestCase) -> "TestSuite":
        """Add a test case to the suite."""
        self._test_cases.append(test_case)
        return self

    def run_all(self, runner: TestRunner | None = None) -> dict[str, RunResult]:
        """Run all test cases in the suite."""
        if runner is None:
            runner = TestRunner(self.config)

        results = {}
        for test_case in self._test_cases:
            result = runner.run(test_case)
            results[test_case.get_name()] = result
            print(result)

        return results

    def summary(self, results: dict[str, RunResult]) -> str:
        """Generate summary of test results."""
        passed = sum(1 for r in results.values() if r.passed)
        total = len(results)
        failed = total - passed

        lines = [
            f"\n{'=' * 50}",
            f"Test Suite: {self.name}",
            f"{'=' * 50}",
            f"Passed: {passed}/{total}",
            f"Failed: {failed}/{total}",
        ]

        if failed > 0:
            lines.append("\nFailed tests:")
            for name, result in results.items():
                if not result.passed:
                    lines.append(f"  - {name}: {result.error}")

        return "\n".join(lines)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
