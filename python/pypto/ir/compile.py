# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""High-level API functions for PyPTO IR compilation."""

import logging
import os
import shutil
import tempfile
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

from pypto._artifact_contract import ArtifactExecutionMode, ExecutionCapabilities
from pypto._environment import default_output_root
from pypto._target import (
    ExecutionMode,
    _platform_string,
    _resolve_target,
    _warn_deprecated_platform,
    runtime_implementation_name,
)
from pypto.backend import BackendType
from pypto.backend._ptoas_fp4 import uses_mx_cube
from pypto.backend._sync_strategy import validate_sync_strategy
from pypto.backend.driver import PartialCodegenError, get_compile_driver
from pypto.compile_profiling import CompileProfiler, get_active_profiler
from pypto.pypto_core import backend as _backend_core
from pypto.pypto_core import ir as _ir_core
from pypto.pypto_core import log_debug as _log_debug
from pypto.pypto_core import passes as _passes

from .pass_manager import InputLayoutPolicy, OptimizationStrategy, PassDumpLevel, PassManager

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ._distributed_input_layout import DistributedInputLayout
    from .compiled_artifact import CompiledArtifact
    from .compiled_program import CompiledProgram
    from .distributed_compiled_program import DistributedCompiledProgram, DistributedConfig
    from .param_info import ParamInfo


def _write_files(files: dict[str, str], output_dir: str) -> None:
    """Write a dict of {relative_path: content} to output_dir."""
    for filepath, content in files.items():
        full_path = os.path.join(output_dir, filepath)
        file_dir = os.path.dirname(full_path)
        if file_dir:
            os.makedirs(file_dir, exist_ok=True)
        with open(full_path, "w") as f:
            f.write(content)


def _invalidate_distributed_build(directory: Path) -> None:
    """Retire the previous build before codegen starts replacing its sources."""
    from pypto.runtime._binary_cache import binary_context_path  # noqa: PLC0415
    from pypto.runtime._prebuilt import BINARY_MANIFEST  # noqa: PLC0415

    from ._artifact_metadata import _DISTRIBUTED_META_FILENAME  # noqa: PLC0415

    (directory / _DISTRIBUTED_META_FILENAME).unlink(missing_ok=True)
    (directory / BINARY_MANIFEST).unlink(missing_ok=True)
    for config in (directory / "next_levels").glob("*/kernel_config.py"):
        # Ordinary assembly will rebuild binaries without a context stamp. Only
        # executable children of the new build should regain a kernel_config.py.
        binary_context_path(config.parent).unlink(missing_ok=True)
        # A same-size rewrite within one second can otherwise import the old config.
        for bytecode in (config.parent / "__pycache__").glob("kernel_config.*.pyc"):
            bytecode.unlink(missing_ok=True)
        config.unlink(missing_ok=True)


def _ensure_orchestration_headers(output_dir: str) -> None:
    """Add the ``runtime.h`` / ``<iostream>`` includes the runtime requires.

    The generated orchestration translation unit is compiled by the runtime's
    CodeRunner, which requires both headers. Emitting them from the code
    generator would make the compiler back-end aware of a runtime-specific
    requirement, so they are stamped here instead — once, as part of writing the
    artifact, so that *every* compile produces a directory the runtime can build.

    Args:
        output_dir: Root output directory the artifact was written to.
    """
    orch_dir = os.path.join(output_dir, "orchestration")
    if not os.path.isdir(orch_dir):
        return
    for name in os.listdir(orch_dir):
        if name.endswith(".cpp"):
            _add_headers_to_file(os.path.join(orch_dir, name))


def _add_headers_to_file(cpp_file: str) -> None:
    """Insert the missing ``runtime.h`` / ``<iostream>`` headers into *cpp_file*.

    Idempotent: a file that already carries both headers is left untouched, so
    re-running this over an existing artifact directory is safe.

    Args:
        cpp_file: Path to a C++ source file that may be missing the headers.
    """
    with open(cpp_file, encoding="utf-8") as f:
        content = f.read()

    has_runtime_h = '#include "runtime.h"' in content
    has_iostream = "#include <iostream>" in content
    if has_runtime_h and has_iostream:
        return

    headers: list[str] = []
    if not has_runtime_h:
        headers.append('#include "runtime.h"')
    if not has_iostream:
        headers.append("#include <iostream>")

    # Insert before the first non-comment, non-blank line.
    lines = content.splitlines(keepends=True)
    insert_pos = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith(("//", "/*", "*")):
            insert_pos = i
            break

    header_block = "\n".join(headers) + "\n"
    if insert_pos > 0:
        header_block += "\n"

    lines.insert(insert_pos, header_block)
    with open(cpp_file, "w", encoding="utf-8") as f:
        f.write("".join(lines))


def _backend_type_for_platform(platform: str | None, fallback: BackendType) -> BackendType:
    """Return the codegen backend selected by a runtime platform string."""
    return _resolve_target(fallback, platform=platform)[0]


class _DriverOverrides(TypedDict, total=False):
    kernel_entry_scalar_count: int
    sync_strategy: _passes.AutoSyncStrategy


class _PassPipelineResult(NamedTuple):
    transformed_program: _ir_core.Program
    memory_planner: _passes.MemoryPlanner
    backend_type: BackendType
    runtime: _passes.RuntimeKind
    sync_strategy: _passes.AutoSyncStrategy


class _CompilationResult(NamedTuple):
    """Transient compiler output, before choosing a consumer wrapper."""

    lowered_program: _ir_core.Program
    output_dir: str
    platform: str
    backend_type: BackendType
    logical_parameters: "list[ParamInfo] | None"
    return_aliases: tuple[int, ...] | None
    runtime_name: str
    distributed_input_layouts: "dict[int, DistributedInputLayout]"
    comm_context_bindings: tuple[tuple[int, int], ...] | None = None


def _is_distributed(program: _ir_core.Program) -> bool:
    return any(
        f.level is not None and _ir_core.level_to_linqu_level(f.level) >= 3
        for f in program.functions.values()
    )


def _host_input_layout_config(
    program: _ir_core.Program,
    policy: InputLayoutPolicy | None,
    config: "DistributedConfig | None",
) -> "DistributedConfig | None":
    """Snapshot the topology used to select named HOST input layouts."""
    if policy is None or not policy.nz_inputs or not _is_distributed(program):
        return None
    if config is None:
        from .distributed_compiled_program import DistributedConfig  # noqa: PLC0415

        return DistributedConfig()
    return replace(config, device_ids=list(config.device_ids))


def _select_backend(*, backend_type: BackendType, platform: str | None) -> BackendType:
    """Select and configure the backend before compilation creates artifacts."""
    effective_backend_type = _backend_type_for_platform(platform, backend_type)
    _backend_core.set_backend_type(effective_backend_type)
    return effective_backend_type


def _validate_pass_context_conflicts(
    *,
    operation: str,
    verification_level: _passes.VerificationLevel | None,
    diagnostic_phase: _passes.DiagnosticPhase | None,
    memory_planner: _passes.MemoryPlanner | None,
    runtime: _passes.RuntimeKind | None = None,
    enable_software_pipeline: bool | None = None,
    sync_strategy: _passes.AutoSyncStrategy | None = None,
) -> _passes.PassContext | None:
    """Reject explicit pass settings that conflict with an active context."""
    outer = _passes.PassContext.current()
    if verification_level is not None and outer is not None:
        raise RuntimeError(
            f"{operation}() was called with verification_level while a PassContext is already active. "
            "Set the verification level on the existing PassContext instead."
        )
    if diagnostic_phase is not None and outer is not None:
        raise RuntimeError(
            f"{operation}() was called with diagnostic_phase while a PassContext is already active. "
            "Set the diagnostic phase on the existing PassContext instead."
        )
    if memory_planner is not None and outer is not None:
        raise RuntimeError(
            f"{operation}() was called with memory_planner while a PassContext is already active. "
            "Set the memory planner on the existing PassContext instead."
        )
    if runtime is not None and outer is not None:
        raise RuntimeError(
            f"{operation}() was called with runtime while a PassContext is already active. "
            "Set the runtime on the existing PassContext instead."
        )
    if enable_software_pipeline is not None and outer is not None:
        raise RuntimeError(
            f"{operation}() was called with enable_software_pipeline while a PassContext is already active. "
            "Set enable_software_pipeline on the existing PassContext instead."
        )
    if sync_strategy is not None and outer is not None:
        raise RuntimeError(
            f"{operation}() was called with sync_strategy while a PassContext is already active. "
            "Set sync_strategy on the existing PassContext instead."
        )
    return outer


def _run_pass_pipeline(  # noqa: PLR0913
    program: _ir_core.Program,
    *,
    operation: str,
    strategy: OptimizationStrategy = OptimizationStrategy.Default,
    backend_type: BackendType = BackendType.Ascend910,
    platform: str | None = None,
    verification_level: _passes.VerificationLevel | None = None,
    diagnostic_phase: _passes.DiagnosticPhase | None = None,
    disabled_diagnostics: _passes.DiagnosticCheckSet | None = None,
    memory_planner: _passes.MemoryPlanner | None = None,
    enable_pypto_l0c_double_buffer: bool | None = None,
    enable_software_pipeline: bool | None = None,
    runtime: _passes.RuntimeKind | None = None,
    sync_strategy: _passes.AutoSyncStrategy | None = None,
    analyze_auto_scopes_for_deps: bool = False,
    input_layout_policy: InputLayoutPolicy | None = None,
    host_world_size: int | None = None,
    extra_instruments: tuple[_passes.PassInstrument, ...] = (),
    inherit_outer_report_instruments: bool = True,
    dump_passes: bool | PassDumpLevel = False,
    passes_dump_dir: str | None = None,
) -> _PassPipelineResult:
    """Resolve pass settings and run the configured pass pipeline."""
    effective_backend_type = _select_backend(backend_type=backend_type, platform=platform)
    outer = _validate_pass_context_conflicts(
        operation=operation,
        verification_level=verification_level,
        diagnostic_phase=diagnostic_phase,
        memory_planner=memory_planner,
        runtime=runtime,
        enable_software_pipeline=enable_software_pipeline,
        sync_strategy=sync_strategy,
    )

    default_disabled = _passes.DiagnosticCheckSet()
    default_disabled.insert(_passes.DiagnosticCheck.UnusedControlFlowResult)
    if outer is not None:
        outer_instruments = list(outer.get_instruments())
        if not inherit_outer_report_instruments:
            outer_instruments = [
                instrument
                for instrument in outer_instruments
                if not isinstance(instrument, _passes.ReportInstrument)
            ]
        instruments = outer_instruments + list(extra_instruments)
        vlevel = verification_level if verification_level is not None else outer.get_verification_level()
        dphase = diagnostic_phase if diagnostic_phase is not None else outer.get_diagnostic_phase()
        disabled = (
            disabled_diagnostics if disabled_diagnostics is not None else outer.get_disabled_diagnostics()
        )
        mplan = memory_planner if memory_planner is not None else outer.get_memory_planner()
        dbc_flag = (
            enable_pypto_l0c_double_buffer
            if enable_pypto_l0c_double_buffer is not None
            else outer.get_enable_pypto_l0c_double_buffer()
        )
        rt = runtime if runtime is not None else outer.get_runtime()
        buffer_ir = outer.get_enable_buffer_ir()
        software_pipeline = outer.get_enable_software_pipeline()
        sync = outer.get_sync_strategy()
    else:
        instruments = list(extra_instruments)
        vlevel = (
            verification_level if verification_level is not None else _passes.get_default_verification_level()
        )
        dphase = diagnostic_phase if diagnostic_phase is not None else _passes.get_default_diagnostic_phase()
        disabled = disabled_diagnostics if disabled_diagnostics is not None else default_disabled
        mplan = memory_planner if memory_planner is not None else _passes.MemoryPlanner.PYPTO
        dbc_flag = enable_pypto_l0c_double_buffer if enable_pypto_l0c_double_buffer is not None else False
        rt = runtime if runtime is not None else _passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
        software_pipeline = enable_software_pipeline if enable_software_pipeline is not None else False
        # Software pipelining currently lowers Tile IR; leave the default Buffer
        # IR selection enabled for compilations that do not request this opt-in.
        buffer_ir = not software_pipeline
        sync = sync_strategy if sync_strategy is not None else _passes.AutoSyncStrategy.EVENT
    validate_sync_strategy(sync, effective_backend_type)
    if mplan == _passes.MemoryPlanner.PTOAS and uses_mx_cube(program):
        raise ValueError(
            "MemoryPlanner.PTOAS does not support MX Cube operators: "
            "their scale addresses require explicit placement. "
            "Select MemoryPlanner.PYPTO or MemoryPlanner.DSA_RP."
        )
    ctx = _passes.PassContext(
        instruments,
        vlevel,
        dphase,
        disabled,
        mplan,
        dbc_flag,
        rt,
        buffer_ir,
        software_pipeline,
        sync_strategy=sync,
    )

    if mplan == _passes.MemoryPlanner.PTOAS:
        logger.warning(
            "memory_planner=PTOAS: skipping PyPTO MemoryReuse + AllocateMemoryAddr; ptoas "
            "PlanMemory (--pto-level=level2) owns lifetime reuse and address assignment. "
            "MaterializeSemanticAliases still runs so semantics-required aliasing (loop-carried "
            "accumulators, in-place ops) is preserved as a shared tile_buf handle. The "
            "Ascend910 load + tpop_from_aic in-place hazard guard and reserve-buffer base "
            "resolution are deferred to ptoas — verify on-device."
        )

    prof = get_active_profiler()
    passes_stage = prof.stage("passes") if prof is not None else nullcontext()
    with ctx:
        pm = PassManager.get_strategy(
            strategy,
            backend=_backend_core.get_backend_instance(effective_backend_type),
            analyze_auto_scopes_for_deps=analyze_auto_scopes_for_deps,
            input_layout_policy=input_layout_policy,
            host_world_size=host_world_size,
        )
        with passes_stage:
            transformed_program = pm.run_passes(
                program,
                dump_ir=dump_passes,
                output_dir=passes_dump_dir,
            )

    return _PassPipelineResult(transformed_program, mplan, effective_backend_type, rt, sync)


def make_default_output_dir(name: str) -> str:
    """Create a fresh ``<base>/<name>_<YYYYmmdd_HHMMSS>_<random>`` directory.

    ``<base>`` is ``PYPTO_PROG_BUILD_DIR`` when set and non-empty, else
    ``build_output``.

    Args:
        name: Program name used as the directory prefix

    Returns:
        Path of the newly created, empty directory
    """
    # ``or`` (not get's default arg) so an empty-but-set env var
    # (``export PYPTO_PROG_BUILD_DIR=``) still falls back to build_output
    # rather than writing artifacts into the current working directory.
    base = default_output_root()
    os.makedirs(base, exist_ok=True)
    # The timestamp is for humans (readable, sorts chronologically); mkdtemp's
    # random suffix is what guarantees uniqueness. A bare one-second timestamp
    # created with ``exist_ok=True`` let two same-named compiles within one
    # second share a directory, the second silently overwriting the first's
    # kernels -- a batch compiled up front then dispatched the wrong kernel.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return tempfile.mkdtemp(prefix=f"{name}_{timestamp}_", dir=base)


def compile(  # noqa: PLR0913
    program: _ir_core.Program,
    *,
    output_dir: str | None = None,
    strategy: OptimizationStrategy = OptimizationStrategy.Default,
    dump_passes: bool | PassDumpLevel = True,
    backend_type: BackendType = BackendType.Ascend910,
    skip_ptoas: bool = False,
    verification_level: _passes.VerificationLevel | None = None,
    diagnostic_phase: _passes.DiagnosticPhase | None = None,
    disabled_diagnostics: _passes.DiagnosticCheckSet | None = None,
    memory_planner: _passes.MemoryPlanner | None = None,
    enable_pypto_l0c_double_buffer: bool | None = None,
    enable_software_pipeline: bool | None = None,
    profiling: bool = False,
    platform: str | None = None,
    execution_mode: ExecutionMode | None = None,
    distributed_config: Any = None,
    analyze_auto_scopes_for_deps: bool = False,
    input_layout_policy: InputLayoutPolicy | None = None,
    emit_source_loc: bool | None = None,
    dump_ptoas_passes: bool = False,
    runtime: _passes.RuntimeKind | None = None,
    allow_reg_spill: bool = True,
    sync_strategy: _passes.AutoSyncStrategy | None = None,
) -> "CompiledProgram | DistributedCompiledProgram":
    """Compile a Program through passes and codegen.

    This function provides a complete compilation pipeline that:
    1. Runs optimization passes via PassManager
    2. Optionally dumps IR before and after each pass (if dump_passes=True)
    3. Generates code via selected backend
    4. Saves all artifacts to a unified output directory

    Every option is keyword-only. The list has grown to eighteen and reads as a
    flat bag rather than an ordered signature, so binding one by position was
    never how a call site stayed readable — and it made the order load-bearing:
    a new option could only be appended, never slotted in beside the one it
    belongs with, or it would silently rebind an existing positional caller.

    Args:
        program: Input Program to compile
        output_dir: Output directory. When None, a fresh directory
            ``<base>/<program_name>_<YYYYmmdd_HHMMSS>_<random>`` is created per call, where
            ``<base>`` is the ``PYPTO_PROG_BUILD_DIR`` environment variable if
            set (and non-empty), else ``build_output``. The suffix is opaque --
            do not derive one; read ``compiled.output_dir`` instead.
        strategy: Optimization strategy to use (default: Default)
        dump_passes: Per-pass IR dump control. A ``PassDumpLevel``
            (``NONE`` / ``CONCISE`` / ``EXPLICIT``) or a ``bool``
            (``True`` -> ``CONCISE``, ``False`` -> ``NONE``). ``EXPLICIT`` makes
            each dump self-describing for tile layouts and distributed window
            buffers (issue #2088). Default: ``True`` (``CONCISE``).
        dump_ptoas_passes: When True, dump full-module intermediate IR after
            every ptoas pass under
            ``<output_dir>/ptoas_passes/<codegen-unit>/``. Default: False.
            Has no effect when ``skip_ptoas=True``.
        backend_type: Backend type for passes and codegen (default: Ascend910)
        allow_reg_spill: Allow A5 RegScope VF helpers to spill registers to VF stack.
            Defaults to True. The guard applies only to A5 RegScope VF helpers.
        skip_ptoas: Skip the ptoas compilation step and emit raw MLIR (.pto) files
            instead of compiled C++ kernel wrappers.
        emit_source_loc: When True, each generated ``.pto`` operation carries an
            MLIR ``loc("file":line:col)`` derived from the IR ``Span``, so a ptoas
            diagnostic names the user's source line rather than a line in the
            generated artifact. ``None`` (default) reads the
            ``PYPTO_EMIT_PTO_LOC`` environment variable, which defaults to on.
        verification_level: Override verification level for this compilation via
            PassContext. None uses the default (Basic, or PYPTO_VERIFY_LEVEL env var).
        diagnostic_phase: Override the diagnostic phase gate for this compilation
            via PassContext. None uses the default (PrePipeline, or
            PYPTO_WARNING_LEVEL env var). Setting to None silences warnings AND
            performance hints; finer-grained control uses ``disabled_diagnostics``.
        disabled_diagnostics: Set of diagnostic checks to disable (covers both
            warnings and performance hints). None uses the default
            (UnusedControlFlowResult disabled, perf hints enabled).
        sync_strategy: PTOAS auto synchronization policy. None inherits PassContext,
            otherwise defaults to AutoSyncStrategy.EVENT. BUFID requires Ascend950 (A5).
            An explicit value conflicts with an active PassContext.
        memory_planner: Who plans on-chip buffer memory. ``None`` uses the
            default (``MemoryPlanner.PYPTO`` — PyPTO's AllocateMemoryAddr bakes
            physical addresses and ptoas runs at ``--pto-level=level3``).
            ``MemoryPlanner.DSA_RP`` keeps memory planning in PyPTO but replaces
            opportunistic coalescing with capacity-constrained DSA and
            automatically recognized reuse penalties.
            ``MemoryPlanner.PTOAS`` skips the opportunistic lifetime reuse
            (MemoryReuse) and address assignment (AllocateMemoryAddr), emits no
            ``pto.alloc_tile addr``, and lets the ptoas PlanMemory pass do both at
            ``--pto-level=level2``. MaterializeSemanticAliases still runs, so
            semantics-required aliasing (loop-carried accumulators, in-place ops)
            is preserved as a shared ``tile_buf`` handle that ptoas keeps as one
            buffer. MX Cube operators require PYPTO or DSA_RP.
        enable_pypto_l0c_double_buffer: Legacy compatibility flag. ``None``
            inherits the stored setting from an outer ``PassContext`` (else
            ``False``). Automatic dbC is disabled for PYPTO and DSA_RP;
            PTOAS retains its existing selection independently of this flag.
            Explicit buffering is preserved.
        enable_software_pipeline: Lower eligible pipeline loops with explicit
            prefetch and rotating slots instead of unrolling. ``None`` inherits
            the active ``PassContext`` setting, or defaults to ``False``. Requires
            ``MemoryPlanner.PYPTO`` and cannot be combined with Buffer IR. Set
            this on the context when a ``PassContext`` is already active.
        profiling: If True, enable compile profiling that records per-stage
            wall-clock timings.  Results are written to ``output_dir/report/``.
        platform: Deprecated; use backend_type and execution_mode.
            Target execution platform. One of ``"a2a3sim"``,
            ``"a2a3"``, ``"a5sim"``, or ``"a5"``.  Defaults to the
            simulator for the given *backend_type*.  When set, it also
            selects the matching codegen backend.
        execution_mode: Simulator or onboard execution. Defaults to SIM when
            platform is absent, otherwise inherits the legacy platform. An
            explicit mode must agree with an explicit platform.
        input_layout_policy: Per-input ND/NZ permissions for AutoLayout. A
            distributed policy requires static read-only HOST weight banks or
            complete matrices on a single device, and a native decision for
            every offered slot.
        distributed_config: Optional :class:`DistributedConfig` for L3+
            distributed programs.  When ``None`` (default), auto-detected
            from the program: if L3+ functions are found, a default
            ``DistributedConfig()`` is used.
        analyze_auto_scopes_for_deps: If True, let
            ``AutoDeriveTaskDependencies`` analyze AUTO runtime scopes. The
            default is False to preserve the existing TensorMap-fallback
            behavior unless explicitly enabled. User-written manual scopes are
            skipped: they do not get compiler deps or automatic
            NoDep/OutputExisting direction rewrites.
        runtime: Simpler runtime ABI to target.
            ``RuntimeKind.TENSORMAP_AND_RINGBUFFER`` (default) builds the task
            graph on the AICPU, derives dependencies through the TensorMap, and
            lowers Graph regions to ordinary task orchestration.
            ``RuntimeKind.HOST_BUILD_GRAPH`` builds the whole graph on the host
            up front and preserves Graph regions for recording and replay.
            ``None`` inherits the setting from an active outer
            ``PassContext``. Its wire name is written to
            ``RUNTIME_CONFIG["runtime"]`` in the generated ``kernel_config.py``
            and is what a ``ChipWorker`` must match to bind the program.

    Returns:
        A :class:`CompiledProgram` that wraps the output directory and can
        be called with torch tensors.  For backward compatibility it also
        behaves like a path string (``str(result)`` returns the output dir).

    Example:
        >>> from pypto import ir
        >>> compiled = ir.compile(program)
        >>> str(compiled)               # backward-compat: returns output dir path
        >>> compiled(a, b, c)           # in-place style
        >>> c = compiled(a, b)          # return style
        >>> compiled(a, b, c, config=RunConfig(device_id=1))  # specify device
    """
    from ._artifact_metadata import ArtifactMetadata  # noqa: PLC0415
    from ._compile_contract import entry_function, external_parameter_names, return_aliases  # noqa: PLC0415
    from .compiled_artifact import CompiledArtifact  # noqa: PLC0415
    from .compiled_program import CompiledProgram  # noqa: PLC0415
    from .param_info import _extract_func_param_infos  # noqa: PLC0415

    if platform is not None:
        _warn_deprecated_platform("ir.compile")
    layout_config = _host_input_layout_config(program, input_layout_policy, distributed_config)
    host_world_size = len(layout_config.device_ids) if layout_config is not None else None
    if layout_config is not None:
        distributed_config = layout_config
    result = _compile_to_files(
        program,
        contract=ArtifactExecutionMode.PROGRAM,
        output_dir=output_dir,
        strategy=strategy,
        dump_passes=dump_passes,
        backend_type=backend_type,
        skip_ptoas=skip_ptoas,
        verification_level=verification_level,
        diagnostic_phase=diagnostic_phase,
        disabled_diagnostics=disabled_diagnostics,
        memory_planner=memory_planner,
        enable_pypto_l0c_double_buffer=enable_pypto_l0c_double_buffer,
        enable_software_pipeline=enable_software_pipeline,
        profiling=profiling,
        platform=platform,
        execution_mode=execution_mode,
        analyze_auto_scopes_for_deps=analyze_auto_scopes_for_deps,
        input_layout_policy=input_layout_policy,
        host_world_size=host_world_size,
        emit_source_loc=emit_source_loc,
        dump_ptoas_passes=dump_ptoas_passes,
        runtime=runtime,
        allow_reg_spill=allow_reg_spill,
        sync_strategy=sync_strategy,
    )
    lowered_program = result.lowered_program
    # Entry selection and execution wrappers belong to the public program API.
    # Inspect lowered IR because outlining can introduce HOST functions.
    if _is_distributed(lowered_program):
        from .distributed_compiled_program import (  # noqa: PLC0415
            DistributedCompiledProgram,
            DistributedConfig,
        )

        return DistributedCompiledProgram(
            lowered_program,
            result.output_dir,
            backend_type=result.backend_type,
            platform=result.platform,
            distributed_config=replace(
                distributed_config if distributed_config is not None else DistributedConfig(),
                runtime=result.runtime_name,
            ),
            _input_layouts=result.distributed_input_layouts,
            _input_layout_world_size=host_world_size if result.distributed_input_layouts else None,
        )

    driver = get_compile_driver(_backend_core.get_backend_instance(result.backend_type))
    names = sorted(driver.multi_chip_orch_names(lowered_program))
    if names:
        children: dict[str, CompiledArtifact] = {}
        for name in names:
            original = program.get_function(name)
            lowered_entry = lowered_program.get_function(name)
            assert original is not None and lowered_entry is not None
            child_logical, _, _ = _extract_func_param_infos(original)
            child_lowered, _, returns = _extract_func_param_infos(lowered_entry)
            child_lowered = external_parameter_names(child_logical, child_lowered)
            metadata = ArtifactMetadata(
                tuple(child_logical),
                tuple(child_lowered),
                len(returns),
                result.platform,
                result.backend_type,
                return_aliases(program, original),
            )
            child_dir = Path(result.output_dir) / "next_levels" / name
            metadata.write(child_dir)
            children[name] = CompiledArtifact(child_dir, result.platform, metadata)
        return CompiledProgram(
            program,
            result.output_dir,
            backend_type=result.backend_type,
            platform=result.platform,
            _sub_chip_names=names,
            _sub_artifacts=children,
        )

    try:
        lowered, _, returns = _extract_func_param_infos(entry_function(lowered_program))
    except (ValueError, TypeError):
        # Standalone mixed kernels may lower to several core functions without
        # a canonical entry. Only the public program API retains this legacy
        # best-effort wrapper; single-chip artifact compilation fails explicitly.
        artifact = None
    else:
        artifact = _make_single_chip_artifact(result, lowered, len(returns), ArtifactExecutionMode.PROGRAM)
    return CompiledProgram(
        program,
        result.output_dir,
        backend_type=result.backend_type,
        platform=result.platform,
        _sub_chip_names=[],
        _artifact=artifact,
    )


def _compile_artifact(  # pyright: ignore[reportUnusedFunction]
    program: _ir_core.Program,
    *,
    contract: ArtifactExecutionMode = ArtifactExecutionMode.PROGRAM,
    **compile_kwargs: Any,
) -> "CompiledArtifact":
    """Compile one single-chip entry; always return the shared artifact.

    Program container selection and legacy signature fallbacks belong to
    :func:`compile`. Options are forwarded to the common passes/codegen path.
    """
    from ._compile_contract import entry_function  # noqa: PLC0415
    from .param_info import _extract_func_param_infos  # noqa: PLC0415

    if _is_distributed(program):
        raise ValueError("Artifact compilation requires a single chip")
    entry_function(program)
    result = _compile_to_files(program, contract=contract, **compile_kwargs)
    if _is_distributed(result.lowered_program):
        raise ValueError("Artifact compilation requires a single chip after lowering")
    lowered, _, returns = _extract_func_param_infos(entry_function(result.lowered_program))
    return _make_single_chip_artifact(result, lowered, len(returns), contract)


def _compile_to_files(  # noqa: PLR0913
    program: _ir_core.Program,
    *,
    contract: ArtifactExecutionMode = ArtifactExecutionMode.PROGRAM,
    _explicit_comm_contexts: bool = False,
    output_dir: str | None = None,
    strategy: OptimizationStrategy = OptimizationStrategy.Default,
    dump_passes: bool | PassDumpLevel = True,
    backend_type: BackendType = BackendType.Ascend910,
    skip_ptoas: bool = False,
    verification_level: _passes.VerificationLevel | None = None,
    diagnostic_phase: _passes.DiagnosticPhase | None = None,
    disabled_diagnostics: _passes.DiagnosticCheckSet | None = None,
    memory_planner: _passes.MemoryPlanner | None = None,
    enable_pypto_l0c_double_buffer: bool | None = None,
    enable_software_pipeline: bool | None = None,
    profiling: bool = False,
    platform: str | None = None,
    execution_mode: ExecutionMode | None = None,
    analyze_auto_scopes_for_deps: bool = False,
    input_layout_policy: InputLayoutPolicy | None = None,
    host_world_size: int | None = None,
    emit_source_loc: bool | None = None,
    dump_ptoas_passes: bool = False,
    runtime: _passes.RuntimeKind | None = None,
    allow_reg_spill: bool = True,
    sync_strategy: _passes.AutoSyncStrategy | None = None,
) -> _CompilationResult:
    """Run shared contract analysis, passes and codegen without execution wrappers."""
    from ._artifact_metadata import _DISTRIBUTED_META_FILENAME, _remove_meta  # noqa: PLC0415
    from ._compile_contract import (  # noqa: PLC0415
        analyze_contract,
        distributed_parameter_indices,
        entry_function,
        external_parameter_names,
        validate_kernel_host_access,
        validate_lowered_signature,
    )
    from ._distributed_input_layout import (  # noqa: PLC0415
        _HOST_PATH,
        _bind_layout_entry,
        _invalidate_layout_entry,
        _validate_input_layouts,
    )
    from .param_info import _extract_func_param_infos  # noqa: PLC0415

    if type(allow_reg_spill) is not bool:
        raise TypeError("allow_reg_spill must be a bool")
    if _explicit_comm_contexts and contract is not ArtifactExecutionMode.KERNEL:
        raise ValueError("Explicit communication contexts require the kernel contract")
    logical, aliases = analyze_contract(program, contract, explicit_comm_contexts=_explicit_comm_contexts)
    comm_context_bindings = None
    backend_type, mode = _resolve_target(backend_type, execution_mode, platform)
    platform = _platform_string(backend_type, mode)
    _select_backend(backend_type=backend_type, platform=platform)

    if output_dir is None:
        output_dir = make_default_output_dir(program.name)
    else:
        os.makedirs(output_dir, exist_ok=True)

    _validate_pass_context_conflicts(
        operation="compile",
        verification_level=verification_level,
        diagnostic_phase=diagnostic_phase,
        memory_planner=memory_planner,
        runtime=runtime,
        enable_software_pipeline=enable_software_pipeline,
        sync_strategy=sync_strategy,
    )

    # --- Compile profiling ---------------------------------------------------
    prof = get_active_profiler()
    owns_profiler = False
    if prof is None and profiling:
        prof = CompileProfiler()
        prof.__enter__()
        owns_profiler = True

    offered = () if input_layout_policy is None else input_layout_policy.nz_inputs
    # Keep pass diagnostics beside the destination until a requested layout is
    # proven. A failed policy validation can then leave an existing build intact.
    staging = (
        tempfile.TemporaryDirectory(prefix=".input-layout-", dir=Path(output_dir).resolve().parent)
        if offered and _is_distributed(program)
        else None
    )
    pass_output = staging.name if staging is not None else output_dir
    report_dir = os.path.join(pass_output, "report")
    os.makedirs(report_dir, exist_ok=True)
    report_instrument = _passes.ReportInstrument(report_dir)

    def _stage(name: str) -> AbstractContextManager[Any]:
        if prof is not None:
            return prof.stage(name)
        return nullcontext()

    try:
        pipeline = _run_pass_pipeline(
            program,
            operation="compile",
            strategy=strategy,
            backend_type=backend_type,
            platform=platform,
            verification_level=verification_level,
            diagnostic_phase=diagnostic_phase,
            disabled_diagnostics=disabled_diagnostics,
            memory_planner=memory_planner,
            enable_pypto_l0c_double_buffer=enable_pypto_l0c_double_buffer,
            enable_software_pipeline=enable_software_pipeline,
            runtime=runtime,
            sync_strategy=sync_strategy,
            analyze_auto_scopes_for_deps=analyze_auto_scopes_for_deps,
            input_layout_policy=input_layout_policy,
            host_world_size=host_world_size,
            extra_instruments=(report_instrument,),
            dump_passes=dump_passes,
            passes_dump_dir=os.path.join(pass_output, "passes_dump"),
        )
        transformed_program = pipeline.transformed_program
        distributed_layouts = (
            _validate_input_layouts(program, transformed_program, offered, host_world_size)
            if _is_distributed(transformed_program)
            else {}
        )
        if staging is not None:
            shutil.copytree(pass_output, output_dir, dirs_exist_ok=True)
            report_dir = os.path.join(output_dir, "report")
        mplan = pipeline.memory_planner
        effective_backend_type = pipeline.backend_type
        effective_runtime = pipeline.runtime

        kernel_scalar_count = 0
        if contract is ArtifactExecutionMode.KERNEL:
            lowered, _, _ = _extract_func_param_infos(entry_function(transformed_program))
            kernel_scalar_count = sum(param.shape is None for param in lowered)
            assert logical is not None
            lowered = external_parameter_names(logical, lowered)
            if _explicit_comm_contexts:
                # The in-process SHMEM adapter supplies these contexts explicitly.
                # Admit only the suffix generated for the original distributed
                # tensor parameters, never arbitrary compiler-added arguments.
                tensor_indices = distributed_parameter_indices(entry_function(program))
                lowered_entry = entry_function(transformed_program)
                suffix = lowered_entry.params[len(logical) :]
                if len(suffix) != len(tensor_indices) or any(
                    not isinstance(param.type, _ir_core.CommCtxType) for param in suffix
                ):
                    raise ValueError("Lowering changed the explicit communication-context signature")
                # MaterializeDistTensorCtx appends contexts in the order of
                # the original distributed tensor parameters.
                comm_context_bindings = tuple(
                    (ctx_index, tensor_index)
                    for ctx_index, tensor_index in enumerate(tensor_indices, start=len(logical))
                )
                logical = [*logical, *lowered[len(logical) :]]
            validate_lowered_signature(logical, lowered)
            if _passes.is_host_build_graph(effective_runtime):
                validate_kernel_host_access(transformed_program)

        if _is_distributed(transformed_program):
            _invalidate_distributed_build(Path(output_dir))

        driver = get_compile_driver(_backend_core.get_backend_instance(effective_backend_type))
        # Send opt-in keywords only when needed so existing drivers can use their default policy.
        overrides: _DriverOverrides = {}
        if kernel_scalar_count:
            overrides["kernel_entry_scalar_count"] = kernel_scalar_count
        if pipeline.sync_strategy != _passes.AutoSyncStrategy.EVENT:
            overrides["sync_strategy"] = pipeline.sync_strategy
        output_path = Path(output_dir)
        invalidated_layout_entry = _invalidate_layout_entry(output_path, selected=bool(distributed_layouts))
        if invalidated_layout_entry:
            _remove_meta(output_path, _DISTRIBUTED_META_FILENAME)
        try:
            with _stage("codegen"):
                files = driver.generate(
                    transformed_program,
                    output_dir,
                    skip_ptoas=skip_ptoas,
                    memory_planner=mplan,
                    emit_source_loc=emit_source_loc,
                    dump_ptoas_passes=dump_ptoas_passes,
                    runtime=effective_runtime,
                    allow_reg_spill=allow_reg_spill,
                    **overrides,
                )
        except PartialCodegenError as exc:
            # Leave the invalidation marker in place if codegen emitted a
            # partial HOST entry along with potentially incompatible kernels.
            partial = dict(exc.files)
            if invalidated_layout_entry:
                partial.pop(_HOST_PATH, None)
            _write_files(partial, output_dir)
            raise
        _bind_layout_entry(
            files,
            output_path,
            transformed_program,
            distributed_layouts,
            world_size=host_world_size,
            invalidated=invalidated_layout_entry,
        )
        _write_files(files, output_dir)
        _ensure_orchestration_headers(output_dir)
    finally:
        if owns_profiler and prof is not None:
            prof.__exit__(None, None, None)
            prof.write_report(report_dir)
        if staging is not None:
            staging.cleanup()

    # Name the artifact root in resolved absolute form so a user at DEBUG can
    # open the generated .pto / kernels directly. realpath matches
    # CompiledArtifact's Path.resolve() when the output path contains symlinks.
    # DEBUG keeps the release default (INFO) unchanged and does not alter the
    # returned output_dir.
    _log_debug(f"PyPTO artifacts written to {os.path.realpath(output_dir)}")

    return _CompilationResult(
        transformed_program,
        output_dir,
        platform,
        effective_backend_type,
        logical,
        aliases,
        runtime_implementation_name(effective_runtime, platform),
        distributed_layouts,
        comm_context_bindings,
    )


def _make_single_chip_artifact(
    result: _CompilationResult,
    lowered: "list[ParamInfo]",
    num_return_types: int,
    contract: ArtifactExecutionMode,
) -> "CompiledArtifact":
    """Persist one signature and create its artifact without program adaptation."""
    from ._artifact_metadata import (  # noqa: PLC0415
        _COMPILED_META_FILENAME,
        ArtifactMetadata,
        _drop_foreign_build_markers,
    )
    from ._compile_contract import external_parameter_names  # noqa: PLC0415
    from .compiled_artifact import CompiledArtifact  # noqa: PLC0415

    logical = lowered if result.logical_parameters is None else result.logical_parameters
    lowered = external_parameter_names(logical, lowered)
    metadata = ArtifactMetadata(
        tuple(logical),
        tuple(lowered),
        num_return_types,
        result.platform,
        result.backend_type,
        result.return_aliases,
        ExecutionCapabilities((contract,)),
        result.comm_context_bindings,
    )
    directory = Path(result.output_dir)
    _drop_foreign_build_markers(directory, keep=(_COMPILED_META_FILENAME, "kernel_config.py"))
    metadata.write(directory)
    return CompiledArtifact(directory, result.platform, metadata)
