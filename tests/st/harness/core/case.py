# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A test case as a value, with deferred fork-safe input and slot resolution.

A ``Case`` composes a :class:`~harness.core.kernel_source.KernelSource` with a
unified ``inputs`` specification and a ``golden`` callable. Neither tensor
allocation nor IR specialization runs during ``pytest`` collection: tensor and
scalar slots are derived lazily from the entry ``ir.Function`` signature and
``inputs`` when materialization actually needs them (never during
``--collect-only`` or ``--codegen-only``).
"""

import inspect
import threading
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from pypto.ir.param_info import _extract_func_param_infos
from pypto.ir.pass_manager import OptimizationStrategy
from pypto.pypto_core.ir import (
    Function,
    FunctionType,
    ParamDirection,
    Program,
    Role,
    ShapedType,
    level_to_linqu_level,
)
from pypto.pypto_core.passes import AutoSyncStrategy, MemoryPlanner, RuntimeKind
from pypto.runtime.runner import DfxOptions, RunConfig
from pypto.runtime.tensor_spec import ScalarSpec

from harness.core.harness import ALL_PLATFORM_IDS, PTOTestCase, TensorSpec
from harness.core.kernel_source import (
    _BYTE_REINTERPRET_TORCH_DTYPES,
    IRKernel,
    JitKernel,
    KernelSource,
    ProgramKernel,
    TensorDescriptor,
    _unpack_tuple_callable,
    coerce_carrier_tensor,
    datatype_from_torch,
    harness_datatype_for_ir,
    is_carrier_compatible,
    make_full_descriptor,
    make_zeros_descriptor,
)

# Sentinel distinguishing an omitted bind_item() keyword (preserve existing binding)
# from an explicit None override (e.g. @pytest.mark.compile(memory_planner=None),
# which authoritatively resets the planner and disables session-planner fallback).
_UNSET: Any = object()

_IR_SCALAR_TO_CTYPE: dict[str, str] = {
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "index": "int64",
    "uint64": "uint64",
    "task_id": "uint64",
    "fp32": "float",
    "fp16": "float",
    "bfloat16": "float",
    "fp64": "double",
    "int8": "int32",
    "int16": "int32",
    "uint8": "uint32",
    "uint16": "uint32",
    "bool": "int32",
}


class _SlotCache:
    """Thread-safe lazy cache of ``(tensor_specs, scalar_specs)`` shared across platform clones."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.resolved: tuple[list[TensorSpec], list[ScalarSpec]] | None = None


def top_distributed_orchestrator(program: Program) -> Function | None:
    """Return the highest-level L3+ ``Role.Orchestrator`` function in *program*, or ``None``."""
    candidates = [
        func
        for func in program.functions.values()
        if func.level is not None
        and level_to_linqu_level(func.level) >= 3
        and func.role is not None
        and func.role == Role.Orchestrator
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda func: level_to_linqu_level(func.level))


def _entry_ir_function(program: Program, case_name: str) -> tuple[Function, bool]:
    top_dist = top_distributed_orchestrator(program)
    if top_dist is not None:
        return top_dist, True
    orch_func = next(
        (f for f in program.functions.values() if f.func_type == FunctionType.Orchestration),
        None,
    )
    if orch_func is not None:
        return orch_func, False
    funcs = list(program.functions.values())
    if len(funcs) == 1:
        return funcs[0], False
    raise ValueError(
        f"Case '{case_name}': program has no Orchestration function and {len(funcs)} functions. "
        "Add an explicit Orchestration function to define the entry signature."
    )


def _validate_collection_inputs_shape(kernel: KernelSource, inputs: Any, case_name: str) -> None:
    """Validate structural ``inputs=`` shape at collection time with zero Torch or IR work."""
    if inputs is None or callable(inputs):
        return
    if isinstance(inputs, (list, tuple)):
        raise TypeError(
            f"Case '{case_name}': positional sequence inputs=[...] / inputs=(...) are not supported; "
            "pass a dict keyed by parameter names (inputs={'a': ...}) or inputs=lambda: {'a': ...}"
        )
    if not isinstance(inputs, dict):
        raise TypeError(
            f"Case '{case_name}': inputs must be None, dict, or a zero-arg callable returning a dict; "
            f"got {type(inputs).__name__}"
        )
    if isinstance(kernel, JitKernel):
        # Validates key names / tuple keys / static constexpr constraints against inspect.signature only.
        kernel._static_param_map(inputs)
    else:
        for key, val in inputs.items():
            if isinstance(key, str):
                continue
            if isinstance(key, tuple) and key and all(isinstance(k, str) for k in key):
                if not callable(val):
                    raise TypeError(
                        f"Case '{case_name}': value for tuple key {key!r} must be a zero-arg callable, "
                        f"got {type(val).__name__}"
                    )
                continue
            raise TypeError(
                f"Case '{case_name}': dict input keys must be str or non-empty tuple[str, ...], got {key!r}"
            )


def _bind_dynamic_and_check_shape(
    case_name: str,
    param_name: str,
    actual_shape: tuple[int, ...],
    ir_shape: tuple[int, ...],
    raw_dim_exprs: list[Any],
    dyn_bindings: dict[str, int],
) -> None:
    if len(actual_shape) != len(ir_shape):
        raise ValueError(
            f"Case '{case_name}': parameter {param_name!r} expected rank {len(ir_shape)} "
            f"(IR shape {list(ir_shape)}), got shape {list(actual_shape)}"
        )
    for axis, (actual_dim, ir_dim, expr) in enumerate(
        zip(actual_shape, ir_shape, raw_dim_exprs, strict=True)
    ):
        if ir_dim >= 0:
            if actual_dim != ir_dim:
                raise ValueError(
                    f"Case '{case_name}': parameter {param_name!r} axis {axis} expected extent "
                    f"{ir_dim}, got {actual_dim}"
                )
        else:
            sym = getattr(expr, "name_hint", None) or str(expr)
            prev = dyn_bindings.get(sym)
            if prev is not None and prev != actual_dim:
                raise ValueError(
                    f"Case '{case_name}': dynamic dimension {sym!r} bound to conflicting extents "
                    f"{prev} and {actual_dim} on parameter {param_name!r}"
                )
            dyn_bindings[sym] = actual_dim


def _resolve_concrete_ir_shape(
    case_name: str,
    param_name: str,
    ir_shape: tuple[int, ...],
    raw_dim_exprs: list[Any],
    dyn_bindings: dict[str, int],
) -> list[int]:
    resolved: list[int] = []
    for axis, (ir_dim, expr) in enumerate(zip(ir_shape, raw_dim_exprs, strict=True)):
        if ir_dim >= 0:
            resolved.append(ir_dim)
            continue
        sym = getattr(expr, "name_hint", None) or str(expr)
        if sym not in dyn_bindings:
            raise ValueError(
                f"Case '{case_name}': parameter {param_name!r} axis {axis} has unbound dynamic "
                f"dimension {sym!r}; supply a concrete TensorDescriptor or tensor in inputs="
            )
        resolved.append(dyn_bindings[sym])
    return resolved


def _collect_per_param_inputs(
    resolved_inputs: Any,
    case_name: str,
    constexpr_set: set[str],
    allowed_names: set[str],
    *,
    from_lazy_callable: bool,
) -> tuple[dict[str, Any], dict[str, TensorDescriptor]]:
    per_param: dict[str, Any] = {}
    descriptor_hints: dict[str, TensorDescriptor] = {}
    if resolved_inputs is None:
        return per_param, descriptor_hints
    if isinstance(resolved_inputs, (list, tuple)):
        where = "inputs() return value" if from_lazy_callable else "inputs"
        raise TypeError(
            f"Case '{case_name}': {where} cannot be a positional {type(resolved_inputs).__name__}; "
            "pass a dict keyed by parameter names (e.g. {'a': ...})"
        )
    if not isinstance(resolved_inputs, dict):
        raise TypeError(
            f"Case '{case_name}': inputs (or inputs() return value) must be None or a dict keyed by "
            f"parameter names; got {type(resolved_inputs).__name__}"
        )

    for key, val in resolved_inputs.items():
        if isinstance(key, str):
            if key not in allowed_names:
                raise ValueError(
                    f"Case '{case_name}': unknown input parameter {key!r}; "
                    f"expected subset of {sorted(allowed_names)}"
                )
            if key in constexpr_set:
                if from_lazy_callable:
                    raise ValueError(
                        f"Case '{case_name}': pl.constexpr parameter {key!r} governs compile-time "
                        "specialization and cannot be returned from a lazy inputs=callable; "
                        f"pass inputs={{'{key}': value, ...}} statically"
                    )
                if callable(val) and not isinstance(val, type):
                    raise ValueError(
                        f"Case '{case_name}': pl.constexpr parameter {key!r} must be a static value, "
                        "not a lazy callable"
                    )
            per_param[key] = val
    for key, val in resolved_inputs.items():
        if isinstance(key, str):
            continue
        _merge_tuple_dict_entry(
            case_name, key, val, allowed_names, constexpr_set, per_param, descriptor_hints
        )
    return per_param, descriptor_hints


def _merge_tuple_dict_entry(
    case_name: str,
    key: Any,
    val: Any,
    allowed_names: set[str],
    constexpr_set: set[str],
    per_param: dict[str, Any],
    descriptor_hints: dict[str, TensorDescriptor],
) -> None:
    if not (isinstance(key, tuple) and key and all(isinstance(k, str) for k in key)):
        raise TypeError(
            f"Case '{case_name}': dict input keys must be str or non-empty tuple[str, ...], got {key!r}"
        )
    unknown = [k for k in key if k not in allowed_names]
    if unknown:
        raise ValueError(
            f"Case '{case_name}': unknown parameter(s) {unknown} in tuple key {key!r}; "
            f"expected subset of {sorted(allowed_names)}"
        )
    constexpr_in_tuple = [k for k in key if k in constexpr_set]
    if constexpr_in_tuple:
        raise ValueError(
            f"Case '{case_name}': pl.constexpr parameter(s) {constexpr_in_tuple} cannot be deferred "
            f"inside tuple key {key!r}; pass pl.constexpr values as static dict keys"
        )
    if not callable(val):
        raise TypeError(
            f"Case '{case_name}': value for tuple key {key!r} must be a zero-arg callable, "
            f"got {type(val).__name__}"
        )
    for k in key:
        if k not in per_param:
            continue
        prev = per_param[k]
        if isinstance(prev, TensorDescriptor) and prev.init is None:
            descriptor_hints[k] = prev
        else:
            raise ValueError(
                f"Case '{case_name}': parameter {k!r} specified both individually and in tuple key {key!r}"
            )
    per_param.update(_unpack_tuple_callable(key, val()))


def _prebind_dynamic_shapes(
    case_name: str,
    param_infos: list[Any],
    per_param: dict[str, Any],
    descriptor_hints: dict[str, TensorDescriptor],
    raw_dim_map: dict[str, list[Any]],
) -> dict[str, int]:
    dyn_bindings: dict[str, int] = {}
    for info in param_infos:
        if info.shape is None or info.name not in per_param:
            continue
        raw = per_param[info.name]
        if callable(raw) and not isinstance(raw, TensorDescriptor):
            raw = raw()
            per_param[info.name] = raw
        ir_shape = tuple(info.shape)
        if isinstance(raw, TensorDescriptor):
            _bind_dynamic_and_check_shape(
                case_name, info.name, raw.shape, ir_shape, raw_dim_map[info.name], dyn_bindings
            )
        elif isinstance(raw, torch.Tensor):
            if info.name in descriptor_hints:
                hint = descriptor_hints[info.name]
                if tuple(raw.shape) != hint.shape:
                    raise ValueError(
                        f"Case '{case_name}': parameter {info.name!r} hint declared shape "
                        f"{list(hint.shape)}, callable returned {list(raw.shape)}"
                    )
                if not is_carrier_compatible(hint.ir_dtype, raw.dtype):
                    raise ValueError(
                        f"Case '{case_name}': parameter {info.name!r} hint declared dtype "
                        f"{hint.ir_dtype}, callable returned incompatible {raw.dtype}"
                    )
            _bind_dynamic_and_check_shape(
                case_name, info.name, tuple(raw.shape), ir_shape, raw_dim_map[info.name], dyn_bindings
            )
    return dyn_bindings


def _derive_tensor_slot(
    case_name: str,
    info: Any,
    per_param: dict[str, Any],
    resolved_inputs: Any,
    raw_dim_map: dict[str, list[Any]],
    dyn_bindings: dict[str, int],
) -> TensorSpec:
    ir_shape = tuple(info.shape)
    is_output = info.direction in (ParamDirection.Out, ParamDirection.InOut)
    is_pure_out = info.direction == ParamDirection.Out

    if info.name not in per_param:
        if not is_pure_out and resolved_inputs is not None:
            raise ValueError(f"Case '{case_name}': missing required input tensor {info.name!r} in inputs=")
        concrete_shape = _resolve_concrete_ir_shape(
            case_name, info.name, ir_shape, raw_dim_map[info.name], dyn_bindings
        )
        hd, _ = harness_datatype_for_ir(info.dtype)
        init_val = (
            None
            if (is_pure_out and hd.torch_dtype not in _BYTE_REINTERPRET_TORCH_DTYPES)
            else make_zeros_descriptor(concrete_shape, info.dtype).materialize
        )
        return TensorSpec(
            name=info.name, shape=concrete_shape, dtype=hd, init_value=init_val, is_output=is_output
        )

    raw = per_param[info.name]
    if isinstance(raw, TensorDescriptor):
        if not is_carrier_compatible(info.dtype, raw.torch_dtype):
            raise ValueError(
                f"Case '{case_name}': parameter {info.name!r} expects IR dtype {info.dtype}, "
                f"got incompatible descriptor dtype {raw.dtype}"
            )
        return TensorSpec(
            name=info.name,
            shape=list(raw.shape),
            dtype=raw.dtype,
            init_value=raw.materialize,
            is_output=is_output,
        )
    if isinstance(raw, torch.Tensor):
        if not is_carrier_compatible(info.dtype, raw.dtype):
            raise ValueError(
                f"Case '{case_name}': parameter {info.name!r} expects IR dtype {info.dtype}, "
                f"got incompatible tensor dtype {raw.dtype}"
            )
        hd = datatype_from_torch(raw.dtype)
        coerced = coerce_carrier_tensor(raw, hd.torch_dtype).clone()
        return TensorSpec(
            name=info.name,
            shape=list(coerced.shape),
            dtype=hd,
            init_value=lambda t=coerced: t.clone(),
            is_output=is_output,
        )
    if raw is None or isinstance(raw, (int, float, bool)):
        concrete_shape = _resolve_concrete_ir_shape(
            case_name, info.name, ir_shape, raw_dim_map[info.name], dyn_bindings
        )
        hd, _ = harness_datatype_for_ir(info.dtype)
        if raw is None:
            init_val = (
                None
                if (is_pure_out and hd.torch_dtype not in _BYTE_REINTERPRET_TORCH_DTYPES)
                else make_zeros_descriptor(concrete_shape, info.dtype).materialize
            )
        else:
            init_val = make_full_descriptor(concrete_shape, raw, info.dtype).materialize
        return TensorSpec(
            name=info.name, shape=concrete_shape, dtype=hd, init_value=init_val, is_output=is_output
        )
    raise TypeError(
        f"Case '{case_name}': unsupported input for tensor parameter {info.name!r}: {type(raw).__name__}"
    )


def _derive_scalar_slot(
    case_name: str,
    info: Any,
    per_param: dict[str, Any],
    sig: inspect.Signature | None,
    runtime_sentinel: Any,
) -> ScalarSpec:
    ctype = _IR_SCALAR_TO_CTYPE.get(str(info.dtype))
    if ctype is None:
        raise ValueError(
            f"Case '{case_name}': unsupported IR scalar dtype {info.dtype!r} for parameter {info.name!r}"
        )
    if info.name in per_param:
        raw_scalar = per_param[info.name]
    elif sig is not None and sig.parameters[info.name].default is not inspect.Parameter.empty:
        raw_scalar = sig.parameters[info.name].default
    else:
        raise ValueError(f"Case '{case_name}': missing runtime scalar parameter {info.name!r} in inputs=")
    if callable(raw_scalar):
        raw_scalar = raw_scalar()
    if raw_scalar is runtime_sentinel or not isinstance(raw_scalar, (int, float, bool)):
        raise TypeError(
            f"Case '{case_name}': runtime scalar parameter {info.name!r} requires a numeric value, "
            f"got {raw_scalar!r}"
        )
    scalar_val: int | float = float(raw_scalar) if ctype in ("float", "double") else int(raw_scalar)
    return ScalarSpec(name=info.name, value=scalar_val, ctype=ctype)


def _resolve_top_level_inputs(case_inputs: Any) -> tuple[Any, bool]:
    if callable(case_inputs):
        return case_inputs(), True
    return case_inputs, False


def _derive_slots_from_ir(
    kernel: KernelSource,
    case_inputs: Any,
    case_name: str,
) -> tuple[list[TensorSpec], list[ScalarSpec]]:
    """Derive ``(tensor_specs, scalar_specs)`` from the entry ``ir.Function`` and ``inputs``."""
    from pypto.jit._arguments import constexpr_params  # noqa: PLC0415
    from pypto.language.typing.scalar import RUNTIME  # noqa: PLC0415

    program = kernel.build_program()
    if not isinstance(program, Program):
        raise TypeError(
            f"Case '{case_name}': kernel.build_program() must return an ir.Program, "
            f"got {type(program).__name__}"
        )
    orch_func, is_host_entry = _entry_ir_function(program, case_name)
    param_infos, _, _ = _extract_func_param_infos(orch_func, host_entry=is_host_entry)
    raw_dim_map = {
        param.name_hint: list(param.type.shape) if isinstance(param.type, ShapedType) else []
        for param in orch_func.params
    }

    ir_param_names = [p.name for p in param_infos]
    jit_source = (
        kernel
        if isinstance(kernel, JitKernel)
        else (kernel.resolved_jit if isinstance(kernel, ProgramKernel) else None)
    )
    if jit_source is not None:
        constexpr_set = set(constexpr_params(jit_source.entry._func))
        sig: inspect.Signature | None = inspect.signature(jit_source.entry._func)
    else:
        constexpr_set = set()
        sig = None

    resolved_inputs, from_lazy_callable = _resolve_top_level_inputs(case_inputs)
    per_param, descriptor_hints = _collect_per_param_inputs(
        resolved_inputs,
        case_name,
        constexpr_set,
        set(ir_param_names) | constexpr_set,
        from_lazy_callable=from_lazy_callable,
    )
    dyn_bindings = _prebind_dynamic_shapes(case_name, param_infos, per_param, descriptor_hints, raw_dim_map)

    tensor_specs: list[TensorSpec] = []
    scalar_specs: list[ScalarSpec] = []
    for info in param_infos:
        if info.shape is not None:
            tensor_specs.append(
                _derive_tensor_slot(case_name, info, per_param, resolved_inputs, raw_dim_map, dyn_bindings)
            )
        else:
            scalar_specs.append(_derive_scalar_slot(case_name, info, per_param, sig, RUNTIME))

    if not any(t.is_output for t in tensor_specs):
        raise ValueError(
            f"Case '{case_name}': no output tensor. Annotate the output parameter pl.Out[...] "
            "or pl.InOut[...] so it is derived from the IR signature."
        )
    return tensor_specs, scalar_specs


def _require_opt_type(
    case_name: str,
    field: str,
    val: Any,
    expected_type: type,
    *,
    allow_none: bool,
) -> None:
    if allow_none and val is None:
        return
    ok = (type(val) is int) if expected_type is int else isinstance(val, expected_type)
    if not ok:
        suffix = " or None" if allow_none else ""
        article = "an" if expected_type.__name__[0].lower() in "aeiou" else "a"
        raise TypeError(
            f"Case '{case_name}': {field} must be {article} {expected_type.__name__}{suffix}, "
            f"got {type(val).__name__}"
        )


def _apply_extended_bind_knobs(  # noqa: PLR0913
    bound: "Case",
    case_name: str,
    *,
    codegen_only: Any,
    dump_passes: Any,
    sync_strategy: Any,
    enable_software_pipeline: Any,
    runtime: Any,
    num_sub_workers: Any,
    aicpu_thread_num: Any,
    multi_card: Any,
) -> None:
    if codegen_only is not _UNSET:
        _require_opt_type(case_name, "codegen_only", codegen_only, bool, allow_none=False)
        bound._bound_codegen_only = codegen_only
    if dump_passes is not _UNSET:
        _require_opt_type(case_name, "dump_passes", dump_passes, bool, allow_none=False)
        bound._bound_dump_passes = dump_passes
    if sync_strategy is not _UNSET:
        _require_opt_type(case_name, "sync_strategy", sync_strategy, AutoSyncStrategy, allow_none=True)
        bound._bound_sync_strategy = sync_strategy
    if enable_software_pipeline is not _UNSET:
        _require_opt_type(
            case_name, "enable_software_pipeline", enable_software_pipeline, bool, allow_none=True
        )
        bound._bound_enable_software_pipeline = enable_software_pipeline
    if runtime is not _UNSET:
        _require_opt_type(case_name, "runtime", runtime, RuntimeKind, allow_none=True)
        bound._bound_runtime = runtime
    if num_sub_workers is not _UNSET:
        _require_opt_type(case_name, "num_sub_workers", num_sub_workers, int, allow_none=False)
        if num_sub_workers < 0:
            raise ValueError(f"Case '{case_name}': num_sub_workers must be >= 0, got {num_sub_workers}")
        bound._bound_num_sub_workers = num_sub_workers
    if aicpu_thread_num is not _UNSET:
        _require_opt_type(case_name, "aicpu_thread_num", aicpu_thread_num, int, allow_none=False)
        if aicpu_thread_num < 0 or aicpu_thread_num == 1:
            raise ValueError(
                f"Case '{case_name}': aicpu_thread_num must be 0 or >= 2, got {aicpu_thread_num}"
            )
        bound._bound_aicpu_thread_num = aicpu_thread_num
    if multi_card is not _UNSET:
        _require_opt_type(case_name, "multi_card", multi_card, int, allow_none=True)
        if multi_card is not None and multi_card < 2:
            raise ValueError(f"Case '{case_name}': multi_card must be >= 2, got {multi_card}")
        bound._bound_multi_card = multi_card


@dataclass(eq=False)
class Case:
    """One executable system-test case (pure workload and numerical truth).

    Attributes:
        kernel: Where the IR comes from -- a :class:`JitKernel`,
            :class:`ProgramKernel`, or :class:`IRKernel`.
        name: Identity of the case. Used for the artifact cache key and the
            pytest parametrize id, so it must be unique within a run.
        inputs: Named lazy input specification (``dict``, dict-returning zero-arg
            ``callable``, or ``None``).
        golden: Called once in the parent process with a dict of all tensors by
            name. Returns the single output tensor, a dict of output name to
            tensor, or ``None`` after mutating *tensors* in place.
        rtol / atol: Comparison tolerance for the default elementwise check.
        compare: Custom ``compare(actual, expected)`` replacing elementwise tolerances.
    """

    kernel: KernelSource
    name: str
    inputs: Any = None
    golden: Any | None = None
    rtol: float = 1e-5
    atol: float = 1e-5
    compare: Any | None = None
    _bound_platform: str | None = field(default=None, init=False, repr=False)
    _bound_strategy: OptimizationStrategy = field(
        default=OptimizationStrategy.Default, init=False, repr=False
    )
    _bound_memory_planner: MemoryPlanner | None = field(default=None, init=False, repr=False)
    _bound_memory_planner_explicit: bool = field(default=False, init=False, repr=False)
    _bound_l0c_double_buffer: bool | None = field(default=None, init=False, repr=False)
    _bound_enable_buffer_ir: bool = field(default=True, init=False, repr=False)
    _bound_enable_buffer_ir_explicit: bool = field(default=False, init=False, repr=False)
    _bound_codegen_only: bool = field(default=False, init=False, repr=False)
    _bound_dump_passes: bool = field(default=False, init=False, repr=False)
    _bound_urma_debug_checks: bool | None = field(default=None, init=False, repr=False)
    _bound_sync_strategy: AutoSyncStrategy | None = field(default=None, init=False, repr=False)
    _bound_enable_software_pipeline: bool | None = field(default=None, init=False, repr=False)
    _bound_runtime: RuntimeKind | None = field(default=None, init=False, repr=False)
    _bound_num_sub_workers: int = field(default=0, init=False, repr=False)
    _bound_aicpu_thread_num: int = field(default=0, init=False, repr=False)
    _bound_multi_card: int | None = field(default=None, init=False, repr=False)
    _stage1_only: bool = field(default=False, init=False, repr=False)
    _needs_golden: bool = field(default=True, init=False, repr=False)
    _is_legacy: bool = field(default=False, init=False, repr=False)
    _legacy_slots_fn: Any = field(default=None, init=False, repr=False)
    _slot_cache: _SlotCache = field(default_factory=_SlotCache, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, (JitKernel, ProgramKernel, IRKernel)):
            raise TypeError(
                f"Case '{self.name}': kernel must be a JitKernel / ProgramKernel / IRKernel, "
                f"got {type(self.kernel).__name__}"
            )
        if self.golden is not None and not callable(self.golden):
            raise TypeError(f"Case '{self.name}': golden must be callable, got {type(self.golden).__name__}")
        if self.compare is not None and not callable(self.compare):
            raise TypeError(
                f"Case '{self.name}': compare must be callable as compare(actual, expected), "
                f"got {type(self.compare).__name__}"
            )
        kernel_inputs = self.kernel.inputs if isinstance(self.kernel, (JitKernel, ProgramKernel)) else None
        effective_inputs = self.inputs if self.inputs is not None else kernel_inputs
        self.inputs = effective_inputs
        if isinstance(self.kernel, JitKernel) and self.kernel.inputs is not effective_inputs:
            self.kernel = JitKernel(self.kernel.entry, inputs=effective_inputs)
        elif isinstance(self.kernel, ProgramKernel) and self.kernel.inputs is not effective_inputs:
            self.kernel = ProgramKernel(
                self.kernel.program, name=self.kernel._explicit_name, inputs=effective_inputs
            )
        _validate_collection_inputs_shape(self.kernel, self.inputs, self.name)
        self.config = RunConfig(rtol=self.rtol, atol=self.atol)

    # -- KernelSource / lazy IR-derived slots -------------------------------

    def _resolve_slots(self) -> tuple[list[TensorSpec], list[ScalarSpec]]:
        cache = self._slot_cache
        if cache.resolved is not None:
            return cache.resolved
        with cache.lock:
            if cache.resolved is None:
                if self._legacy_slots_fn is not None:
                    tensors, scalars = self._legacy_slots_fn()
                else:
                    tensors, scalars = _derive_slots_from_ir(self.kernel, self.inputs, self.name)
                cache.resolved = (tensors, scalars)
            return cache.resolved

    @property
    def tensor_specs(self) -> list[TensorSpec]:
        """The case's tensor slots, derived lazily at materialization time."""
        return self._resolve_slots()[0]

    @property
    def scalar_specs(self) -> list[ScalarSpec]:
        """The case's runtime scalar TaskArg slots, derived lazily at materialization time."""
        return self._resolve_slots()[1]

    @property
    def platform(self) -> str | None:
        """The runtime-bound platform for this matrix variant, or ``None`` if unbound."""
        return self._bound_platform

    def get_name(self) -> str:
        return self.name

    def get_program(self) -> Any:
        return self.kernel.build_program()

    def get_strategy(self) -> OptimizationStrategy:
        return self._bound_strategy

    def get_memory_planner(self) -> MemoryPlanner | None:
        return self._bound_memory_planner

    def get_enable_pypto_l0c_double_buffer(self) -> bool | None:
        return self._bound_l0c_double_buffer

    def get_enable_buffer_ir(self) -> bool:
        if self._bound_enable_software_pipeline is True and not self._bound_enable_buffer_ir_explicit:
            return False
        return self._bound_enable_buffer_ir

    def get_codegen_only(self) -> bool:
        return self._bound_codegen_only

    def get_dump_passes(self) -> bool:
        return self._bound_dump_passes

    def get_urma_debug_checks(self) -> bool | None:
        return self._bound_urma_debug_checks

    def get_sync_strategy(self) -> AutoSyncStrategy | None:
        return self._bound_sync_strategy

    def get_enable_software_pipeline(self) -> bool | None:
        return self._bound_enable_software_pipeline

    def get_runtime(self) -> RuntimeKind | None:
        return self._bound_runtime

    def get_num_sub_workers(self) -> int:
        return self._bound_num_sub_workers

    def get_aicpu_thread_num(self) -> int:
        return self._bound_aicpu_thread_num

    def get_multi_card(self) -> int | None:
        return self._bound_multi_card

    def get_platform(self) -> str | None:
        return self._bound_platform

    def bind_platform(self, platform: str) -> None:
        """Bind *platform* unless a platform was already bound."""
        if platform not in ALL_PLATFORM_IDS:
            raise ValueError(f"Unknown platform '{platform}'. Expected one of {ALL_PLATFORM_IDS}.")
        if self._bound_platform is None:
            self._bound_platform = platform

    def _clone(self) -> "Case":
        bound = replace(self)
        bound._bound_platform = self._bound_platform
        bound._bound_strategy = self._bound_strategy
        bound._bound_memory_planner = self._bound_memory_planner
        bound._bound_memory_planner_explicit = self._bound_memory_planner_explicit
        bound._bound_l0c_double_buffer = self._bound_l0c_double_buffer
        bound._bound_enable_buffer_ir = self._bound_enable_buffer_ir
        bound._bound_enable_buffer_ir_explicit = self._bound_enable_buffer_ir_explicit
        bound._bound_codegen_only = self._bound_codegen_only
        bound._bound_dump_passes = self._bound_dump_passes
        bound._bound_urma_debug_checks = self._bound_urma_debug_checks
        bound._bound_sync_strategy = self._bound_sync_strategy
        bound._bound_enable_software_pipeline = self._bound_enable_software_pipeline
        bound._bound_runtime = self._bound_runtime
        bound._bound_num_sub_workers = self._bound_num_sub_workers
        bound._bound_aicpu_thread_num = self._bound_aicpu_thread_num
        bound._bound_multi_card = self._bound_multi_card
        bound._stage1_only = self._stage1_only
        bound._is_legacy = self._is_legacy
        bound._legacy_slots_fn = self._legacy_slots_fn
        bound._slot_cache = self._slot_cache
        return bound

    def for_platform(self, platform: str) -> "Case":
        """Return a clone of this case bound to *platform*, preserving existing compile bindings."""
        if platform not in ALL_PLATFORM_IDS:
            raise ValueError(f"Unknown platform '{platform}'. Expected one of {ALL_PLATFORM_IDS}.")
        bound = self._clone()
        bound._bound_platform = platform
        return bound

    def bind_item(  # noqa: PLR0913
        self,
        platform: str,
        *,
        strategy: OptimizationStrategy | None | Any = _UNSET,
        memory_planner: MemoryPlanner | None | Any = _UNSET,
        enable_pypto_l0c_double_buffer: bool | None | Any = _UNSET,
        enable_buffer_ir: bool | Any = _UNSET,
        codegen_only: bool | Any = _UNSET,
        dump_passes: bool | Any = _UNSET,
        urma_debug_checks: bool | Any = _UNSET,
        sync_strategy: AutoSyncStrategy | None | Any = _UNSET,
        enable_software_pipeline: bool | None | Any = _UNSET,
        runtime: RuntimeKind | None | Any = _UNSET,
        num_sub_workers: int | Any = _UNSET,
        aicpu_thread_num: int | Any = _UNSET,
        multi_card: int | None | Any = _UNSET,
    ) -> "Case":
        """Return a clone bound to an item's resolved platform and ``@pytest.mark.compile`` knobs."""
        if platform not in ALL_PLATFORM_IDS:
            raise ValueError(f"Unknown platform '{platform}'. Expected one of {ALL_PLATFORM_IDS}.")
        bound = self._clone()
        bound._bound_platform = platform
        if strategy is not _UNSET:
            if strategy is None:
                bound._bound_strategy = OptimizationStrategy.Default
            elif isinstance(strategy, OptimizationStrategy):
                bound._bound_strategy = strategy
            else:
                raise TypeError(
                    f"Case '{self.name}': strategy must be an OptimizationStrategy or None, "
                    f"got {type(strategy).__name__}"
                )
        if memory_planner is not _UNSET:
            _require_opt_type(self.name, "memory_planner", memory_planner, MemoryPlanner, allow_none=True)
            bound._bound_memory_planner = memory_planner
            bound._bound_memory_planner_explicit = True
        if enable_pypto_l0c_double_buffer is not _UNSET:
            _require_opt_type(
                self.name,
                "enable_pypto_l0c_double_buffer",
                enable_pypto_l0c_double_buffer,
                bool,
                allow_none=True,
            )
            bound._bound_l0c_double_buffer = enable_pypto_l0c_double_buffer
        if enable_buffer_ir is not _UNSET:
            _require_opt_type(self.name, "enable_buffer_ir", enable_buffer_ir, bool, allow_none=False)
            bound._bound_enable_buffer_ir = enable_buffer_ir
            bound._bound_enable_buffer_ir_explicit = True
        if urma_debug_checks is not _UNSET:
            _require_opt_type(self.name, "urma_debug_checks", urma_debug_checks, bool, allow_none=False)
            bound._bound_urma_debug_checks = urma_debug_checks
        _apply_extended_bind_knobs(
            bound,
            self.name,
            codegen_only=codegen_only,
            dump_passes=dump_passes,
            sync_strategy=sync_strategy,
            enable_software_pipeline=enable_software_pipeline,
            runtime=runtime,
            num_sub_workers=num_sub_workers,
            aicpu_thread_num=aicpu_thread_num,
            multi_card=multi_card,
        )
        return bound

    # -- golden -------------------------------------------------------------

    def compute_expected(
        self, tensors: dict[str, torch.Tensor], params: dict[str, Any] | None = None
    ) -> None:
        """Write the expected outputs into *tensors*, in place."""
        del params
        if self.golden is None:
            raise ValueError(
                f"Case '{self.name}' has no golden, so its outputs cannot be validated. "
                "Pass golden=... , or route the case through a compile-only check."
            )
        produced = self.golden(tensors)
        if produced is None:
            return
        output_names = [t.name for t in self.tensor_specs if t.is_output]
        if isinstance(produced, torch.Tensor):
            if len(output_names) != 1:
                raise ValueError(
                    f"Case '{self.name}': golden returned one tensor but the kernel has "
                    f"{len(output_names)} outputs {output_names}. Return a dict keyed by output name."
                )
            tensors[output_names[0]][:] = coerce_carrier_tensor(produced, tensors[output_names[0]].dtype)
            return
        if isinstance(produced, (tuple, list)):
            if not all(isinstance(item, torch.Tensor) for item in produced):
                raise TypeError(
                    f"Case '{self.name}': golden returned a {type(produced).__name__} containing non-tensor "
                    "elements; expected torch.Tensor elements."
                )
            if len(produced) != len(output_names):
                raise ValueError(
                    f"Case '{self.name}': golden returned {len(produced)} tensor(s) but the kernel has "
                    f"{len(output_names)} outputs {output_names}."
                )
            for out_name, value in zip(output_names, produced, strict=True):
                tensors[out_name][:] = coerce_carrier_tensor(value, tensors[out_name].dtype)
            return
        if isinstance(produced, dict):
            unknown = sorted(set(produced) - set(output_names))
            if unknown:
                raise ValueError(
                    f"Case '{self.name}': golden returned unknown output(s) {unknown}. "
                    f"Kernel outputs are {output_names}."
                )
            missing = sorted(set(output_names) - set(produced))
            if missing:
                raise ValueError(
                    f"Case '{self.name}': golden did not produce output(s) {missing}. "
                    f"Kernel outputs are {output_names}."
                )
            for out_name, value in produced.items():
                tensors[out_name][:] = coerce_carrier_tensor(value, tensors[out_name].dtype)
            return
        raise TypeError(
            f"Case '{self.name}': golden returned {type(produced).__name__}; expected a torch.Tensor, "
            "a dict of output name -> tensor, or None after mutating the tensors in place."
        )

    def __repr__(self) -> str:
        return f"Case({self.name!r}, {self.kernel!r})"


def _legacy_memory_planner(test_case: PTOTestCase) -> MemoryPlanner | None:
    planner = test_case.get_memory_planner()
    if planner is not None:
        return planner
    return getattr(getattr(test_case, "config", None), "memory_planner", None)


def _legacy_dfx_options(test_case: PTOTestCase) -> DfxOptions | None:
    getter = getattr(test_case, "get_dfx_options", None)
    if callable(getter):
        dfx = getter()
        if isinstance(dfx, DfxOptions) and dfx.any():
            return dfx
    cfg_dfx_fn = getattr(getattr(test_case, "config", None), "dfx_options", None)
    if callable(cfg_dfx_fn):
        cfg_dfx = cfg_dfx_fn()
        if isinstance(cfg_dfx, DfxOptions) and cfg_dfx.any():
            return cfg_dfx
    return None


def from_legacy(test_case: PTOTestCase) -> Case:
    """Wrap an existing ``PTOTestCase`` instance as a :class:`Case` without eager Torch allocation."""
    legacy_dfx = _legacy_dfx_options(test_case)
    if legacy_dfx is not None:
        raise ValueError(
            f"PTOTestCase '{test_case.get_name()}' carries DFX options {legacy_dfx}; "
            "declare @pytest.mark.dfx(...) on the test instead."
        )
    wrapped = Case(
        kernel=ProgramKernel(test_case.get_program, name=test_case.get_name()),
        name=test_case.get_name(),
        golden=lambda tensors: test_case.compute_expected(tensors),
        rtol=test_case.config.rtol,
        atol=test_case.config.atol,
    )
    wrapped._legacy_slots_fn = lambda: (list(test_case.tensor_specs), list(test_case.scalar_specs))
    wrapped._bound_strategy = test_case.get_strategy()
    wrapped._bound_memory_planner = _legacy_memory_planner(test_case)
    wrapped._bound_l0c_double_buffer = test_case.get_enable_pypto_l0c_double_buffer()
    wrapped._bound_enable_buffer_ir = test_case.get_enable_buffer_ir()
    wrapped._is_legacy = True
    return wrapped


__all__ = ["Case", "from_legacy", "top_distributed_orchestrator"]
