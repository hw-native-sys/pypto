# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared compilation request and artifact identity for JIT frontends.

Keep source/global provenance and cache stores in their owning frontend. This
module resolves the compiler request and diagnostic bypass before cache lookup,
and names artifact-affecting options identically for AST and tracing consumers.
"""

import dataclasses
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from pypto._environment import explicit_env_request
from pypto._target import _platform_string, runtime_implementation_name
from pypto.backend._sync_strategy import validate_sync_strategy
from pypto.backend.pto_backend import emit_source_loc_default
from pypto.compile_profiling import get_active_profiler
from pypto.ir.compile import _validate_pass_context_conflicts
from pypto.ir.pass_manager import PassDumpLevel, coerce_dump_level
from pypto.pypto_core import DataType
from pypto.pypto_core import passes as _passes

if TYPE_CHECKING:
    from pypto.pypto_core.ir import TensorLayout
    from pypto.runtime.runner import CompileOptions, RunConfig


@dataclass(frozen=True)
class TensorCacheInfo:
    """Per-tensor component of a cache key.

    Attributes:
        name: Parameter name.
        shape: Shape tuple with None for dynamic dimensions.
        dtype: DataType of the tensor.
        layout: Annotated tensor layout, or None when the annotation omits it.
            Included because a layout may reach the annotation through a
            closure variable (``L = pl.NZ; ... pl.Tensor[[...], pl.FP32, L]``),
            leaving the source text — and thus ``source_hash`` — unchanged
            while the compiled artifact differs.
    """

    name: str
    shape: tuple[int | None, ...]
    dtype: DataType
    layout: "TensorLayout | None" = None


# Retain the dataclass name: persistent key records serialize its qualname.
# The original tracing API uses TensorKeyInfo; both names denote one contract.
TensorKeyInfo = TensorCacheInfo


def freeze_config_value(value: Any) -> Any:
    """Recursively convert a value into a hashable, deterministic form.

    Dataclasses become a tuple of ``(field_name, frozen_value)`` pairs and
    lists/tuples become tuples, so a ``DistributedConfig`` (which has a mutable
    ``device_ids`` list and is therefore unhashable) can participate in the
    cache key. Field-name pairing keeps the key stable and self-describing if
    new fields are added.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return tuple((f.name, freeze_config_value(getattr(value, f.name))) for f in dataclasses.fields(value))
    if isinstance(value, (list, tuple)):
        return tuple(freeze_config_value(v) for v in cast("Sequence[Any]", value))
    return value


def resolve_memory_planner(run_config: "RunConfig | CompileOptions | None") -> _passes.MemoryPlanner:
    """Resolve the planner a compile would actually use, for the cache key.

    Mirrors ``ir.compile()``'s own precedence — explicit argument, then the
    active ``PassContext``, then ``PYPTO``. Reading the context matters: the
    planner is most often selected by wrapping a call in
    ``with PassContext([], memory_planner=...)``, which never reaches
    ``RunConfig`` at all. Keying only on the ``RunConfig`` field would let a
    PTOAS-wrapped call reuse a PYPTO-compiled artifact.
    """
    if run_config is not None and run_config.memory_planner is not None:
        return run_config.memory_planner
    ctx = _passes.PassContext.current()
    if ctx is not None:
        return ctx.get_memory_planner()
    return _passes.MemoryPlanner.PYPTO


def resolve_sync_strategy() -> _passes.AutoSyncStrategy:
    """Resolve the context-inherited synchronization policy for cache identity."""
    ctx = _passes.PassContext.current()
    return ctx.get_sync_strategy() if ctx is not None else _passes.AutoSyncStrategy.EVENT


def resolve_enable_buffer_ir(software_pipeline: bool | None = None) -> bool:
    """Mirror compile's Tile IR selection for an explicit software pipeline."""
    ctx = _passes.PassContext.current()
    return (
        ctx.get_enable_buffer_ir()
        if ctx is not None
        else not resolve_enable_software_pipeline(software_pipeline)
    )


def resolve_enable_software_pipeline(explicit: bool | None = None) -> bool:
    """Resolve the explicit option, active context, then the default for caching."""
    if explicit is not None:
        return explicit
    ctx = _passes.PassContext.current()
    return ctx.get_enable_software_pipeline() if ctx is not None else False


def resolve_enable_fixpipe_store_cast() -> bool:
    """Mirror the active pass context when identifying compiled artifacts."""
    ctx = _passes.PassContext.current()
    return ctx.get_enable_fixpipe_store_cast() if ctx is not None else False


def resolve_enable_pypto_l0c_double_buffer() -> bool:
    """Resolve the stored legacy dbC flag for the compatibility cache key.

    Like ``resolve_memory_planner``, this flag is most often set by wrapping a
    call in ``with PassContext([], enable_pypto_l0c_double_buffer=True)``, which
    ``ir.compile()`` inherits. ``RunConfig`` does not carry this PassContext-only
    flag, so the active context is the only source. Automatic dbC is disabled
    for PYPTO and DSA_RP; PTOAS retains it independently of this value.
    Existing cache-key handling is retained for compatibility.
    """
    ctx = _passes.PassContext.current()
    return ctx.get_enable_pypto_l0c_double_buffer() if ctx is not None else False


def resolve_runtime_kind() -> _passes.RuntimeKind:
    """Resolve the target Simpler runtime ABI for the cache key.

    Like ``resolve_enable_pypto_l0c_double_buffer``, the runtime is selected by
    wrapping a call in ``with PassContext([], runtime=...)``, which
    ``ir.compile()`` inherits. ``RunConfig`` does not carry it, so the active
    context is the only source. Keying on it stops a ``host_build_graph`` call
    from reusing an artifact compiled for ``tensormap_and_ringbuffer``, whose
    ``kernel_config.py`` names a runtime no matching worker would bind.
    """
    ctx = _passes.PassContext.current()
    return ctx.get_runtime() if ctx is not None else _passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER


def resolve_compile_request(run_config: "RunConfig | CompileOptions | None") -> tuple[dict[str, Any], bool]:
    """Resolve compiler arguments and whether this call requires fresh compilation.

    RunConfig's compile mapping is the source for both codegen and cache keys.
    Diagnostics are requests to run the compiler, so decide bypass before any
    cache lookup (including source-key construction). With persistence disabled,
    tool discovery remains on the compile path; persistent hits additionally
    require a verified installation identity.
    """
    if run_config is None:
        from pypto.runtime import CompileOptions  # noqa: PLC0415

        kwargs = CompileOptions().as_compile_kwargs()
    else:
        from pypto.runtime import CompileOptions  # noqa: PLC0415

        kwargs = (
            run_config.as_compile_kwargs()
            if isinstance(run_config, CompileOptions)
            else run_config.compile_kwargs()
        )
    kwargs["dump_passes"] = coerce_dump_level(kwargs["dump_passes"])
    kwargs["emit_source_loc"] = emit_source_loc_default()
    outer = _validate_pass_context_conflicts(
        operation="compile",
        verification_level=kwargs.get("verification_level"),
        diagnostic_phase=kwargs.get("diagnostic_phase"),
        memory_planner=kwargs.get("memory_planner"),
        runtime=kwargs.get("runtime"),
        enable_software_pipeline=kwargs.get("enable_software_pipeline"),
        sync_strategy=kwargs.get("sync_strategy"),
    )
    bypass = (
        kwargs["dump_passes"] is not PassDumpLevel.NONE
        or kwargs["dump_ptoas_passes"]
        or kwargs["profiling"]
        or get_active_profiler() is not None
        or kwargs.get("output_dir") is not None
        or explicit_env_request(os.environ.get("PYPTO_EMIT_DEBUG_RUNNER"))
        or explicit_env_request(os.environ.get("PYPTO_REBUILD_FROM_PTO"))
        or kwargs.get("verification_level") is not None
        or kwargs["diagnostic_phase"] is not None
        or kwargs["disabled_diagnostics"] is not None
    )
    if not bypass and outer is not None:
        # Match the pipeline defaults: ordinary planner/runtime contexts can
        # reuse artifacts, but instruments and custom checks must actually run.
        default_disabled = _passes.DiagnosticCheckSet()
        default_disabled.insert(_passes.DiagnosticCheck.UnusedControlFlowResult)
        bypass = (
            bool(outer.get_instruments())
            or outer.get_verification_level() != _passes.get_default_verification_level()
            or outer.get_diagnostic_phase() != _passes.get_default_diagnostic_phase()
            or outer.get_disabled_diagnostics() != default_disabled
        )
    return kwargs, bypass


def compile_option_identity(  # noqa: PLR0913 — one field per compilation option
    *,
    analyze_auto_scopes_for_deps: bool,
    memory_planner: _passes.MemoryPlanner | None,
    enable_pypto_l0c_double_buffer: bool,
    runtime: _passes.RuntimeKind,
    enable_buffer_ir: bool,
    emit_source_loc: bool,
    enable_software_pipeline: bool,
    platform: str | None = None,
    allow_reg_spill: bool = False,
    sync_strategy: _passes.AutoSyncStrategy = _passes.AutoSyncStrategy.EVENT,
    enable_fixpipe_store_cast: bool = False,
) -> tuple[Any, ...]:
    """Name the resolved options that change a compiled artifact.

    Preserve the established ordering and ABI stamps used by persistent AST
    keys. The frontend adds source provenance and scalar/dependency contracts.
    The legacy dbC flag retains its compatibility representation even though
    current PYPTO/DSA_RP lowering disables automatic double buffering.
    """
    effective_pypto_dbc = enable_pypto_l0c_double_buffer and memory_planner in (
        None,
        _passes.MemoryPlanner.PYPTO,
    )
    return (
        ("analyze_auto_scopes_for_deps", analyze_auto_scopes_for_deps),
        ("emit_source_loc", emit_source_loc),
        ("memory_planner", None if memory_planner is None else str(memory_planner)),
        ("enable_pypto_l0c_double_buffer", effective_pypto_dbc),
        ("runtime", runtime_implementation_name(runtime, platform)),
        ("sync_strategy", sync_strategy.name.lower()),
        ("enable_buffer_ir", enable_buffer_ir),
        ("buffer_ir_version", 18 if enable_buffer_ir else 0),
        # Tile fallback also needs the full native compare-gather scratch backing.
        ("gather_compare_scratch_version", 2),
        ("enable_software_pipeline", enable_software_pipeline),
        ("allow_reg_spill", allow_reg_spill),
        # Preserve existing keys for the default pipeline.
        *((("enable_fixpipe_store_cast", True),) if enable_fixpipe_store_cast else ()),
    )


def run_config_compile_identity(run_config: "RunConfig | CompileOptions | None") -> tuple[Any, ...]:
    """Resolve a config to the common artifact identity, excluding diagnostics.

    Callers must also honor :func:`resolve_compile_request`'s bypass result:
    a matching identity never grants permission to skip requested diagnostics.
    Target fields normalize to the same platform string as the AST compiler.
    Runtime-only dispatch fields are absent; distributed configuration remains
    part of in-process identity, with disk-store normalization owned separately.
    """
    kwargs, _ = resolve_compile_request(run_config)
    platform = _platform_string(kwargs["backend_type"], kwargs["execution_mode"])
    sync_strategy = kwargs.get("sync_strategy", resolve_sync_strategy())
    validate_sync_strategy(sync_strategy, kwargs["backend_type"])
    pipeline = kwargs.get("enable_software_pipeline")
    return (
        platform,
        kwargs["strategy"],
        freeze_config_value(kwargs.get("distributed_config")),
        *compile_option_identity(
            analyze_auto_scopes_for_deps=kwargs["analyze_auto_scopes_for_deps"],
            memory_planner=kwargs.get("memory_planner", resolve_memory_planner(None)),
            enable_pypto_l0c_double_buffer=resolve_enable_pypto_l0c_double_buffer(),
            runtime=resolve_runtime_kind(),
            enable_buffer_ir=resolve_enable_buffer_ir(pipeline),
            emit_source_loc=kwargs["emit_source_loc"],
            enable_software_pipeline=resolve_enable_software_pipeline(pipeline),
            platform=platform,
            allow_reg_spill=kwargs["allow_reg_spill"],
            sync_strategy=sync_strategy,
            enable_fixpipe_store_cast=resolve_enable_fixpipe_store_cast(),
        ),
    )


__all__ = [
    "TensorCacheInfo",
    "TensorKeyInfo",
    "compile_option_identity",
    "freeze_config_value",
    "resolve_compile_request",
    "resolve_enable_buffer_ir",
    "resolve_enable_fixpipe_store_cast",
    "resolve_enable_pypto_l0c_double_buffer",
    "resolve_enable_software_pipeline",
    "resolve_memory_planner",
    "resolve_runtime_kind",
    "resolve_sync_strategy",
    "run_config_compile_identity",
]
