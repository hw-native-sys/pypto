# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""System operations for PyPTO IR.

System operations handle hardware synchronization and cross-core communication:
- sync_src / sync_dst: Set/Wait flag-based synchronization between pipes
- set_ffts / sync_set / sync_wait: Explicit Cube/Vector cross-core event synchronization
- barrier: Barrier synchronization for any one hardware pipeline, or all of them, on one core
- tpush_to_aiv / tpush_to_aic: Push tile data across cores
- tpop_from_aic / tpop_from_aiv: Pop tile data from cross-core pipe
- aic_initialize_pipe / aiv_initialize_pipe: Initialize cross-core pipes
- reserve_buffer / import_peer_buffer: Cross-core buffer management (i32 SSA results)
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Protocol, TypeVar, overload, runtime_checkable

from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir_core
from pypto.pypto_core.ir import Call, ConstInt, Expr, PipeType, ScalarType, Span, TensorType

from ..utils import _get_span_or_capture, _to_make_tuple, resolve_fixpipe_epilogue

# Redundant aliases: the PEP 484 re-export form pyright accepts (plain
# names would be reportUnusedImport in the IR contract tier).
from .tile_ops import (
    tpop_from_aic as tpop_from_aic,  # noqa: PLC0414
)
from .tile_ops import (
    tpop_from_aiv as tpop_from_aiv,  # noqa: PLC0414
)
from .tile_ops import (
    tpush_to_aic as tpush_to_aic,  # noqa: PLC0414
)
from .tile_ops import (
    tpush_to_aiv as tpush_to_aiv,  # noqa: PLC0414
)


@runtime_checkable
class _UnwrapsToExpr(Protocol):
    """Language wrappers (e.g. ``pl.Scalar[dtype]``) that expose ``unwrap() -> Expr``."""

    def unwrap(self) -> Expr: ...


class KernelType(Enum):
    """Which generated kernel an op belongs to.

    A mixed InCore function is expanded into an AIC kernel and an AIV kernel.
    This says which of the two a cross-core sync op lands in; ``MIX`` means both
    take part, which only a barrier can ask for.

    Two neighbouring enums mean different things:

    - ``FunctionType.AIC`` / ``.AIV`` classify *a function*, and this classifies
      *an op inside one*. A function already declared ``FunctionType.AIV`` needs
      no ``KernelType`` on its ops -- there is only one kernel to land in.
    - ``ir.CoreType`` labels one physical core in the SoC inventory, which is
      what ``Backend::GetCoreCount`` counts. That is hardware; this is not, and
      ``MIX`` has no ``CoreType`` counterpart at all.

    Members carry no wire value: each op spells the same kernel differently in
    its IR attr (``system.syncall`` writes ``"aic_only"`` where
    ``system.sync_set`` writes ``"aic"``), so the lowering tables are explicit.
    """

    AIC = auto()
    AIV = auto()
    MIX = auto()


class SyncAllMode(Enum):
    """Barrier implementation selected by ``system.syncall``.

    - ``HARD``: FFTS barrier with no operands; requires full-core occupancy.
    - ``SOFT``: GM-polling barrier; works at partial occupancy.
    """

    HARD = "hard"
    SOFT = "soft"


# Kernel -> IR attr spelling, per op. ``system.syncall`` names a participant set
# and can rendezvous both kernels; the event ops pin one op to one kernel, so
# they have no MIX spelling (omitting the kwarg is what leaves an event in both).
_SYNCALL_CORE_TYPE: dict[KernelType, str] = {
    KernelType.AIC: "aic_only",
    KernelType.AIV: "aiv_only",
    KernelType.MIX: "mix",
}
_SYNC_EVENT_CORE_TYPE: dict[KernelType, str] = {
    KernelType.AIC: "aic",
    KernelType.AIV: "aiv",
}
# Each table's keys are also the op's domain: what it accepts as ``core_type``.
_SYNCALL_KERNELS: tuple[KernelType, ...] = tuple(_SYNCALL_CORE_TYPE)
_SYNC_EVENT_KERNELS: tuple[KernelType, ...] = tuple(_SYNC_EVENT_CORE_TYPE)

_SYNC_EVENT_MIX_HINT = ". Omit core_type to leave the event in both kernels"
_INTRA_BLOCK_MIX_HINT = ". Omit core_type only in an explicitly typed AIC/AIV kernel"

_EnumT = TypeVar("_EnumT", bound=Enum)


def _check_enum(
    value: Any,
    enum_cls: type[_EnumT],
    param: str,
    op_name: str,
    *,
    allowed: tuple[_EnumT, ...] | None = None,
    hint: str = "",
) -> _EnumT:
    """Validate that an op keyword is an enum member this op accepts.

    ``allowed`` is the per-op domain: an op that takes only part of the enum
    passes just those members, and one outside them is rejected. Omit it to
    accept every member.

    Args:
        value: Value passed by the caller
        enum_cls: Enum the keyword is typed as
        param: Keyword name, for the messages
        op_name: Operation name, for the messages
        allowed: Members this op accepts; defaults to every member
        hint: Appended to the rejection message, to point at the alternative

    Returns:
        ``value``, once confirmed to be a member this op accepts

    Raises:
        ValueError: If ``value`` is a member outside this op's domain
        TypeError: If ``value`` is not an ``enum_cls`` member at all
    """
    accepted = allowed if allowed is not None else tuple(enum_cls)
    valid = ", ".join(f"{enum_cls.__name__}.{member.name}" for member in accepted)
    if not isinstance(value, enum_cls):
        raise TypeError(
            f"{op_name} {param} must be a {enum_cls.__name__} member, got {value!r}. Valid values: {valid}"
        )
    if value not in accepted:
        raise ValueError(
            f"{op_name} {param} must be one of {valid}, got {enum_cls.__name__}.{value.name}{hint}"
        )
    return value


def _create_sync_op(
    op_name: str,
    *,
    set_pipe: PipeType,
    wait_pipe: PipeType,
    event_id: int,
    span: Span | None,
) -> Call:
    """Create a flag-based synchronization operation.

    Args:
        op_name: Operation name (e.g., "system.sync_src")
        set_pipe: Pipe that sets the flag
        wait_pipe: Pipe that waits on the flag
        event_id: Event identifier
        span: Optional source span for debugging
    """
    actual_span = _get_span_or_capture(span, frame_offset=2)
    kwargs = {"set_pipe": set_pipe, "wait_pipe": wait_pipe, "event_id": event_id}
    return _ir_core.create_op_call(op_name, [], kwargs, actual_span)


def _create_barrier_op(op_name: str, *, core_type_attr: str | None = None, span: Span | None) -> Call:
    """Create a barrier synchronization operation.

    Args:
        op_name: Operation name (e.g., "system.bar_v")
        core_type_attr: Already-validated IR spelling of the kernel to pin the
            barrier to (``"aic"`` / ``"aiv"``); ``None`` leaves it in both.
            Validated by the caller, which knows the public API name to blame
            -- these ops are reached as ``system.barrier``, not by op name.
        span: Optional source span for debugging
    """
    actual_span = _get_span_or_capture(span, frame_offset=2)
    kwargs: dict[str, Any] = {} if core_type_attr is None else {"core_type": core_type_attr}
    return _ir_core.create_op_call(op_name, [], kwargs, actual_span)


def sync_src(
    *,
    set_pipe: PipeType,
    wait_pipe: PipeType,
    event_id: int,
    span: Span | None = None,
) -> Call:
    """Send a synchronization signal (Set Flag).

    Args:
        set_pipe: Pipe that sets the flag
        wait_pipe: Pipe that will wait on the flag
        event_id: Event identifier
        span: Optional source span for debugging (auto-captured if not provided)

    Returns:
        Call expression for system.sync_src
    """
    return _create_sync_op(
        "system.sync_src", set_pipe=set_pipe, wait_pipe=wait_pipe, event_id=event_id, span=span
    )


def sync_dst(
    *,
    set_pipe: PipeType,
    wait_pipe: PipeType,
    event_id: int,
    span: Span | None = None,
) -> Call:
    """Wait for a synchronization signal (Wait Flag).

    Args:
        set_pipe: Pipe that sets the flag
        wait_pipe: Pipe that waits on the flag
        event_id: Event identifier
        span: Optional source span for debugging (auto-captured if not provided)

    Returns:
        Call expression for system.sync_dst
    """
    return _create_sync_op(
        "system.sync_dst", set_pipe=set_pipe, wait_pipe=wait_pipe, event_id=event_id, span=span
    )


def _pipeline_flag(
    name: str,
    src_pipe: object,
    dst_pipe: object,
    event_id: int | Expr,
    *,
    core_type: KernelType | None,
    span: Span | None,
) -> Call:
    """Build the explicit intra-core flag IR call."""
    if not isinstance(src_pipe, PipeType) or not isinstance(dst_pipe, PipeType):
        raise TypeError(f"{name} src_pipe and dst_pipe must be PipeType values")
    if PipeType.ALL in (src_pipe, dst_pipe) or src_pipe == dst_pipe:
        raise ValueError(f"{name} requires two different concrete pipes")
    args: list[Expr] = []
    kwargs: dict[str, Any] = {"src_pipe": src_pipe, "dst_pipe": dst_pipe}
    if isinstance(event_id, ConstInt):
        event_id = event_id.value
    if isinstance(event_id, int) and not isinstance(event_id, bool):
        if not 0 <= event_id <= 7:
            raise ValueError(f"{name} event_id must be in [0, 7], got {event_id}")
        kwargs["event_id"] = event_id
    elif isinstance(event_id, Expr):
        args.append(event_id)
    else:
        raise TypeError(f"{name} event_id must be int or INDEX Expr, got {type(event_id).__name__}")
    if core_type is not None:
        _check_enum(core_type, KernelType, "core_type", name, allowed=_SYNC_EVENT_KERNELS)
        kwargs["core_type"] = _SYNC_EVENT_CORE_TYPE[core_type]
    return _ir_core.create_op_call(name, args, kwargs, _get_span_or_capture(span, frame_offset=2))


def set_flag(
    src_pipe: PipeType,
    dst_pipe: PipeType,
    event_id: int | Expr = 0,
    *,
    core_type: KernelType | None = None,
    span: Span | None = None,
) -> Call:
    """Signal an intra-core pipeline event after work on ``src_pipe``."""
    return _pipeline_flag("system.set_flag", src_pipe, dst_pipe, event_id, core_type=core_type, span=span)


def wait_flag(
    src_pipe: PipeType,
    dst_pipe: PipeType,
    event_id: int | Expr = 0,
    *,
    core_type: KernelType | None = None,
    span: Span | None = None,
) -> Call:
    """Wait on ``dst_pipe`` for the matching source-pipe signal."""
    return _pipeline_flag("system.wait_flag", src_pipe, dst_pipe, event_id, core_type=core_type, span=span)


def _buffer_lock(name: str, buf_id: int | Expr, pipe: object, span: Span | None) -> Call:
    if not isinstance(pipe, PipeType):
        raise TypeError(f"{name} pipe must be a PipeType")
    if pipe in (PipeType.S, PipeType.ALL):
        raise ValueError(
            f"{name}: unsupported buffer token pipe {pipe.name}; use MTE1, MTE2, MTE3, M, V or FIX"
        )
    actual_span = _get_span_or_capture(span, frame_offset=2)
    if isinstance(buf_id, ConstInt):
        buf_id = buf_id.value
    if isinstance(buf_id, int) and not isinstance(buf_id, bool):
        if not 0 <= buf_id <= 31:
            raise ValueError(f"{name} buffer ID must be in [0, 31]")
        buf_id = ConstInt(buf_id, DataType.INDEX, actual_span)
    if not isinstance(buf_id, Expr):
        raise TypeError(f"{name} buffer ID must be an int or INDEX expression")
    return _ir_core.create_op_call(name, [buf_id], {"pipe": pipe}, actual_span)


def get_buf(buf_id: int | Expr, *, pipe: PipeType, span: Span | None = None) -> Call:
    """Acquire an A5 same-core hardware buffer token in mode 0."""
    return _buffer_lock("system.get_buf", buf_id, pipe, span)


def rls_buf(buf_id: int | Expr, *, pipe: PipeType, span: Span | None = None) -> Call:
    """Release an A5 same-core hardware buffer token in mode 0."""
    return _buffer_lock("system.rls_buf", buf_id, pipe, span)


_MIN_FFTS_WORKSPACE_ELEMENTS = 256


def set_ffts(workspace: Expr, *, span: Span | None = None) -> Call:
    """Declare the A3 FFTS setup operand for explicit cross-core synchronization."""
    workspace_type = workspace.type
    if not isinstance(workspace_type, TensorType):
        raise TypeError(f"system.set_ffts workspace must be a Tensor, got {workspace_type}")
    if workspace_type.dtype != DataType.INT64:
        raise TypeError(f"system.set_ffts workspace must have INT64 dtype, got {workspace_type.dtype}")
    if len(workspace_type.shape) != 1:
        raise ValueError(f"system.set_ffts workspace must be 1-D, got rank {len(workspace_type.shape)}")
    workspace_size = workspace_type.shape[0]
    if not isinstance(workspace_size, ConstInt) or workspace_size.value < _MIN_FFTS_WORKSPACE_ELEMENTS:
        raise ValueError(
            "system.set_ffts workspace must have a static length of at least "
            f"{_MIN_FFTS_WORKSPACE_ELEMENTS} INT64 elements"
        )

    actual_span = _get_span_or_capture(span, frame_offset=2)
    return _ir_core.create_op_call("system.set_ffts", [workspace], {}, actual_span)


def _create_cross_core_sync_op(
    op_name: str,
    event_id: int | Expr,
    *,
    pipe: PipeType,
    ffts_mode: int | None,
    core_type: KernelType | None,
    span: Span | None,
    core_type_hint: str = _SYNC_EVENT_MIX_HINT,
) -> Call:
    """Create a PTO cross-core sync set/wait operation."""
    args: list[Expr] = []
    kwargs: dict[str, Any] = {"pipe": pipe}
    if isinstance(event_id, int) and not isinstance(event_id, bool):
        kwargs["event_id"] = event_id
    elif isinstance(event_id, Expr):
        args.append(event_id)
    else:
        raise TypeError(f"{op_name} event_id must be int or Expr, got {type(event_id).__name__}")

    if ffts_mode is not None:
        kwargs["ffts_mode"] = ffts_mode
    if core_type is not None:
        _check_enum(
            core_type,
            KernelType,
            "core_type",
            op_name,
            allowed=_SYNC_EVENT_KERNELS,
            hint=core_type_hint,
        )
        kwargs["core_type"] = _SYNC_EVENT_CORE_TYPE[core_type]

    actual_span = _get_span_or_capture(span, frame_offset=2)
    return _ir_core.create_op_call(op_name, args, kwargs, actual_span)


def sync_set(
    event_id: int | Expr,
    *,
    pipe: PipeType,
    ffts_mode: int | None = None,
    core_type: KernelType | None = None,
    span: Span | None = None,
) -> Call:
    """Set an explicit Cube/Vector cross-core synchronization event.

    ``core_type`` (``KernelType.AIC`` / ``KernelType.AIV``) targets the operation
    to one kernel when expanding a mixed InCore function. Omit it to leave the
    event in both, which is what an explicitly typed AIC/AIV function wants.
    """
    return _create_cross_core_sync_op(
        "system.sync_set", event_id, pipe=pipe, ffts_mode=ffts_mode, core_type=core_type, span=span
    )


def sync_wait(
    event_id: int | Expr,
    *,
    pipe: PipeType,
    core_type: KernelType | None = None,
    span: Span | None = None,
) -> Call:
    """Wait for an explicit Cube/Vector cross-core synchronization event.

    ``core_type`` (``KernelType.AIC`` / ``KernelType.AIV``) targets the operation
    to one kernel when expanding a mixed InCore function. Omit it to leave the
    wait in both, which is what an explicitly typed AIC/AIV function wants.
    """
    return _create_cross_core_sync_op(
        "system.sync_wait", event_id, pipe=pipe, ffts_mode=None, core_type=core_type, span=span
    )


def _intra_block_event_id(event_id: int | Expr) -> int | Expr:
    """Keep bare DSL integer literals static without casting dynamic INDEX values."""
    if isinstance(event_id, ConstInt) and event_id.dtype == DataType.INDEX:
        return event_id.value
    return event_id


def set_intra_block(
    event_id: int | Expr,
    *,
    pipe: PipeType,
    core_type: KernelType | None = None,
    span: Span | None = None,
) -> Call:
    """Signal an event to synchronize AIC and AIV within one execution block.

    Args:
        event_id: Static ID in 0-31 on A5, or an INT32/INT64 scalar expression.
            Dynamic INDEX is rejected; cast explicitly before calling. The author must
            keep dynamic values in range and avoid TPipe's event allocation.
        pipe: FIX, MTE1, MTE2, MTE3, V, or S on A5. The peer wait may use a
            different legal pipe to order its own consumer pipeline.
        core_type: AIC or AIV kernel placement, required for unambiguous mixed
            kernels. This selects a core type, not AIV0 versus AIV1. Omit in
            explicitly typed kernels. No lane operand or broadcast is added.
        span: Optional source span.
    """
    return _create_cross_core_sync_op(
        "system.set_intra_block",
        _intra_block_event_id(event_id),
        pipe=pipe,
        ffts_mode=None,
        core_type=core_type,
        span=span,
        core_type_hint=_INTRA_BLOCK_MIX_HINT,
    )


def wait_intra_block(
    event_id: int | Expr,
    *,
    pipe: PipeType,
    core_type: KernelType | None = None,
    span: Span | None = None,
) -> Call:
    """Wait for an event from the peer core within the same execution block.

    Args:
        event_id: Static ID in 0-31 on A5, or an INT32/INT64 scalar expression.
            Dynamic INDEX is rejected; cast explicitly before calling. The author must
            keep dynamic values in range and avoid TPipe's event allocation.
        pipe: FIX, MTE1, MTE2, MTE3, V, or S on A5. The peer set may use a
            different legal pipe to order its own producer pipeline.
        core_type: AIC or AIV kernel placement, required for unambiguous mixed
            kernels. This selects a core type, not AIV0 versus AIV1. Omit in
            explicitly typed kernels. No lane operand or broadcast is added.
        span: Optional source span.
    """
    return _create_cross_core_sync_op(
        "system.wait_intra_block",
        _intra_block_event_id(event_id),
        pipe=pipe,
        ffts_mode=None,
        core_type=core_type,
        span=span,
        core_type_hint=_INTRA_BLOCK_MIX_HINT,
    )


def barrier(*, pipe: PipeType, core_type: KernelType | None = None, span: Span | None = None) -> Call:
    """Order work on one pipeline, or across all of them, on one core.

    Every ``PipeType`` member is accepted. A barrier is pipe-scoped rather than
    operation-scoped: it drains whatever was issued on that pipe, so the pipe a
    transfer rides decides which barrier orders it. On A5 that mapping is
    ``Backend::InferTransferPipe`` -- GM <-> UB and GM -> L1 ride MTE2/MTE3,
    UB -> L1 also rides MTE3, L1 -> L0A/L0B rides MTE1, and the L0C writeback
    rides FIX.

    Args:
        pipe: The pipeline to drain, or ``PipeType.ALL`` for every pipeline on
            the current core. A single-pipe barrier orders that pipeline's
            preceding and following work and spends no event slot. It is NOT a
            drop-in replacement for a ``set_flag`` / ``wait_flag`` pair: a
            barrier drains one pipe, where a flag pair orders one producer ->
            consumer dependency BETWEEN two pipes. Use a flag pair (or ``ALL``)
            for a cross-pipeline handoff, which matters most in a function
            carrying static flags, where PTOAS skips automatic synchronization.
        core_type: Which kernel the barrier lands in when a mixed InCore
            function is expanded into an AIC and an AIV kernel. The two lanes
            own different pipelines -- FIX and MTE1 are cube-side, V is
            vector-side -- so a mixed kernel should pin a single-pipe barrier to
            the lane that owns the pipe. Omit it to leave the barrier in both,
            which is what an explicitly typed AIC/AIV function wants.
        span: Optional source span for debugging (auto-captured if not provided).

    Returns:
        Barrier call expression with no result value.

    ``PipeType.S`` is accepted for completeness but orders nothing in practice:
    both of PTOAS's synchronization allocators treat a scalar-to-scalar pair as
    already ordered on every architecture.

    A barrier is rejected inside ``pl.pipeline``, as explicit flags are: it has
    no operand, so pipeline scheduling has no dependency edge to hold it in
    place and could order it before the transfer it was written to follow.

    Raises:
        TypeError: If pipe is not a PipeType member, or core_type is not a
            KernelType member.
        ValueError: If core_type is KernelType.MIX, which names a participant
            set rather than one kernel; omit it to reach both lanes.
    """
    # Preserve the established IR and native PTO barrier lowering. Barriers
    # have no event ID and must not allocate or consume pipeline event slots.
    # Keep this table exhaustive over PipeType: a member without an entry would
    # raise KeyError below rather than the TypeError the signature promises.
    op_names = {
        PipeType.MTE1: "system.bar_mte1",
        PipeType.MTE2: "system.bar_mte2",
        PipeType.MTE3: "system.bar_mte3",
        PipeType.M: "system.bar_m",
        PipeType.V: "system.bar_v",
        PipeType.S: "system.bar_s",
        PipeType.FIX: "system.bar_fix",
        PipeType.ALL: "system.bar_all",
    }
    _check_enum(pipe, PipeType, "pipe", "system.barrier", allowed=tuple(op_names))
    core_type_attr = None
    if core_type is not None:
        _check_enum(
            core_type,
            KernelType,
            "core_type",
            "system.barrier",
            allowed=_SYNC_EVENT_KERNELS,
            hint=_SYNC_EVENT_MIX_HINT,
        )
        core_type_attr = _SYNC_EVENT_CORE_TYPE[core_type]
    return _create_barrier_op(op_names[pipe], core_type_attr=core_type_attr, span=span)


def fence(*, span: Span | None = None) -> Call:
    """Memory barrier over global memory.

    Lowers to ``pto.fence.barrier_all #pto.fence_scope<gm>``.
    """
    return _create_barrier_op("system.fence", span=span)


@overload
def cacheinvalid(*, comm_acquire: bool = False, span: Span | None = None) -> Call: ...
@overload
def cacheinvalid(
    tensor: Expr,
    shapes: Sequence[int | Expr],
    offsets: Sequence[int | Expr],
    *,
    span: Span | None = None,
) -> Call: ...
def cacheinvalid(
    tensor: Expr | None = None,
    shapes: Sequence[int | Expr] | None = None,
    offsets: Sequence[int | Expr] | None = None,
    *,
    comm_acquire: bool = False,
    span: Span | None = None,
) -> Call:
    """Invalidate one addressed cache line, or the whole GM address space.

    Two forms selected by arity:

    - No arguments: invalidate the entire GM address space; lowers to
      ``pto.cmo.cacheinvalid all #pto.address_space<gm>``.
    - ``(tensor, shapes, offsets)``: locate a tensor sub-region and invalidate
      only the cache line containing that view's base address. Both ``shapes``
      and ``offsets`` are N-D and match the tensor rank. Every region size — a
      single element included — lowers to ``pto.partition_view`` +
      ``pto.cmo.cacheinvalid %payload_view single_cache_line : !pto.partition_tensor_view<...>``.
      ``shapes`` does not make the operation walk every cache line in the region.

    Args:
        tensor: Target tensor whose view base addresses the cache line; omit for whole-GM
        shapes: Per-dimension region sizes; length must equal the tensor rank
        offsets: Per-dimension start offsets; length must equal the tensor rank
        comm_acquire: Whole-GM form only. Marks a wait's payload acquire for
            omission when the assembler proves no scalar GM cache maintenance is needed.
        span: Optional source span for debugging (auto-captured if not provided)

    Returns:
        Call expression for system.cacheinvalid
    """
    actual_span = _get_span_or_capture(span)

    if tensor is None:
        if shapes is not None or offsets is not None:
            raise ValueError(
                "system.cacheinvalid whole-GM form takes no shapes/offsets; "
                "pass (tensor, shapes, offsets) for the region form"
            )
        kwargs = {"comm_acquire": True} if comm_acquire else {}
        return _ir_core.create_op_call("system.cacheinvalid", [], kwargs, actual_span)
    if comm_acquire:
        raise ValueError("system.cacheinvalid comm_acquire requires the whole-GM form")
    if shapes is None or offsets is None:
        raise ValueError(
            "system.cacheinvalid region form requires both shapes and offsets "
            "(or pass no arguments for the whole-GM form)"
        )

    tensor_type = tensor.type
    if not isinstance(tensor_type, TensorType):
        raise TypeError(f"system.cacheinvalid tensor must have TensorType, got {tensor_type}")
    rank = len(tensor_type.shape)

    shapes = list(shapes)
    if len(shapes) != rank:
        raise ValueError(f"system.cacheinvalid shapes must match tensor rank {rank}, got {len(shapes)}")
    offsets = list(offsets)
    if len(offsets) != rank:
        raise ValueError(f"system.cacheinvalid offsets must match tensor rank {rank}, got {len(offsets)}")

    shapes_tuple = _to_make_tuple(shapes, actual_span)
    offsets_tuple = _to_make_tuple(offsets, actual_span)
    for name, elems in (("shapes", shapes_tuple.elements), ("offsets", offsets_tuple.elements)):
        for elem in elems:
            elem_type = elem.type
            if isinstance(elem_type, ScalarType) and elem_type.dtype.is_float():
                raise TypeError(f"system.cacheinvalid {name} must be integers, got dtype {elem_type.dtype}")
    return _ir_core.create_op_call(
        "system.cacheinvalid", [tensor, shapes_tuple, offsets_tuple], {}, actual_span
    )


def syncall(*, core_type: KernelType = KernelType.MIX, span: Span | None = None) -> Call:
    """Cross-core all-participant barrier (``pto::SYNCALL``, hard/FFTS form).

    Every core in the participant set selected by ``core_type`` must execute
    past this point before any participant may proceed. Lowers to
    ``pto.syncall() mode = #pto.sync_all_mode<hard>``.

    This is an arrival barrier only: it neither waits for preceding data
    instructions nor publishes or invalidates business-data cache lines.
    Cross-core GM handoff requires explicit cache maintenance and a GM fence.

    .. warning::
        The hard/FFTS form waits for **all** physical cores of the participant
        set to arrive. The kernel must therefore be launched at full occupancy
        (one block per physical core of that type). A partial-occupancy launch
        leaves some cores unreached, so the barrier never completes and the
        AICore times out (error 507018). The compiler enforces this at compile
        time (``HardSyncallOccupancy`` verifier, issue #1935): a hard-mode
        ``syncall`` whose enclosing ``pl.spmd`` does not fill all physical cores
        of ``core_type`` is rejected. Use a full-core SPMD dispatch, or the soft
        form (``mode=SyncAllMode.SOFT``) for partial occupancy.

    Args:
        core_type: Participant set, a :class:`KernelType` member —
            ``MIX`` rendezvouses both kernels.
        span: Optional source span for debugging (auto-captured if not provided)

    Returns:
        Call expression for system.syncall
    """
    _check_enum(core_type, KernelType, "core_type", "syncall", allowed=_SYNCALL_KERNELS)
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call(
        "system.syncall", [], {"core_type": _SYNCALL_CORE_TYPE[core_type]}, actual_span
    )


def syncall_soft(
    core_type: KernelType,
    gm_workspace: Expr,
    used_cores: Expr | None = None,
    *,
    span: Span | None = None,
) -> Call:
    """Soft (GM-polling) form of ``system.syncall``.

    Unlike the hard/FFTS form, the soft form polls a shared GM workspace and so
    works at partial occupancy. All participant sets use the same operand ABI:
    ``[gm_workspace]`` when the launch determines the participant count, or
    ``[gm_workspace, used_cores]`` when it is explicit.

    This is an arrival barrier only: it neither waits for preceding data
    instructions nor publishes or invalidates business-data cache lines.
    Cross-core GM handoff requires explicit cache maintenance and a GM fence.

    Args:
        core_type: Participant set, a :class:`KernelType` member —
            ``MIX`` rendezvouses both kernels.
        gm_workspace: Shared, zero-initialized GM INT32 workspace with at least
            16 elements (64 bytes).
        used_cores: Optional INT32 participant count. Omit to derive it from the
            device launch configuration. Runtimes with a synthetic logical grid
            should pass it explicitly.
        span: Optional source span for debugging (auto-captured if not provided).

    Returns:
        Call expression for the soft-mode system.syncall.
    """
    _check_enum(core_type, KernelType, "core_type", "soft syncall", allowed=_SYNCALL_KERNELS)
    if used_cores is not None:
        used_type = used_cores.type
        if not isinstance(used_type, ScalarType) or used_type.dtype != DataType.INT32:
            raise TypeError(f"soft syncall used_cores must be an INT32 scalar, got {used_type}")
        if isinstance(used_cores, ConstInt):
            if not 0 <= used_cores.value <= (1 << 31) - 1:
                raise ValueError(
                    "soft syncall used_cores must be in the INT32 range "
                    f"[0, {(1 << 31) - 1}], got {used_cores.value}"
                )
            if used_cores.value == 0:
                used_cores = None
    actual_span = _get_span_or_capture(span, frame_offset=1)
    args = [gm_workspace]
    if used_cores is not None:
        args.append(used_cores)
    return _ir_core.create_op_call(
        "system.syncall",
        args,
        {"core_type": _SYNCALL_CORE_TYPE[core_type], "mode": SyncAllMode.SOFT.value},
        actual_span,
    )


# Sentinel value: compiler auto-assigns the buffer base address
AUTO: int = -1

PipeBufOperand = Expr | int | float | _UnwrapsToExpr


def _consumer_buf_operand(buf: PipeBufOperand, span: Span) -> Expr:
    """Build positional operand for pipe init: Expr passthrough; int (incl. 0 / ``AUTO``) -> ConstInt."""
    if isinstance(buf, _UnwrapsToExpr):
        buf = buf.unwrap()
    if isinstance(buf, Expr):
        if isinstance(buf.type, _ir_core.PtrType):
            raise TypeError("FIFO initialization requires a Scalar handle, got pl.Ptr")
        return buf
    if isinstance(buf, float):
        return ConstInt(int(buf), DataType.INT32, span)
    return ConstInt(buf, DataType.INT32, span)


def _build_pipe_init_args(
    c2v_consumer_buf: PipeBufOperand,
    v2c_consumer_buf: PipeBufOperand,
    span: Span,
    gm_slot_tensor: Expr | _UnwrapsToExpr | None = None,
) -> list[Expr]:
    """A global-entry initializer binds a single GM descriptor instead of SRAM handles."""
    if gm_slot_tensor is not None:
        if not all(isinstance(buf, int) and buf == 0 for buf in (c2v_consumer_buf, v2c_consumer_buf)):
            raise ValueError("gm_slot_tensor is mutually exclusive with consumer buffers")
        return [gm_slot_tensor if isinstance(gm_slot_tensor, Expr) else gm_slot_tensor.unwrap()]
    return [
        _consumer_buf_operand(c2v_consumer_buf, span),
        _consumer_buf_operand(v2c_consumer_buf, span),
    ]


def _build_pipe_init_kwargs(
    dir_mask: int,
    slot_size: int,
    slot_num: int | None,
    local_slot_num: int | None,
    id: int | None,
    c2v_dtype: object,
    pre_relu: bool,
    ptoas_plan_memory: bool,
    ptoas_buffer_id_sync: bool,
    fixpipe_options: tuple[bool | None, dict[str, str] | None],
) -> dict[str, Any]:
    """Build the attribute kwargs shared by aic/aiv_initialize_pipe.

    Value constraints (slot_num > 0, local_slot_num > 0, local_slot_num <=
    slot_num) are enforced downstream by the IR verifier and PTOAS, matching how
    dir_mask / slot_size are handled, so they are not re-checked here.
    """
    kwargs: dict[str, Any] = {"dir_mask": dir_mask, "slot_size": slot_size}
    nosplit, acc_push_epilogue = fixpipe_options
    if acc_push_epilogue is not None:
        kwargs["acc_push_epilogue"] = acc_push_epilogue
        kwargs["nosplit"] = True if nosplit is None else nosplit
    elif nosplit is not None:
        kwargs["nosplit"] = nosplit
    if slot_num is not None:
        kwargs["slot_num"] = slot_num
    if local_slot_num is not None:
        kwargs["local_slot_num"] = local_slot_num
    if id is not None:
        kwargs["id"] = id
    # Match store's compile-time ReLU semantics, without introducing a scale:
    # the pipe's payload dtype selects an unscaled FP32 conversion instead.
    _, relu = resolve_fixpipe_epilogue("initialize_pipe", None, pre_relu)
    if acc_push_epilogue is not None and (c2v_dtype is not None or relu):
        raise ValueError("initialize_pipe: acc_push_epilogue cannot be combined with c2v_dtype/pre_relu")
    if c2v_dtype is not None and nosplit is False:
        raise ValueError("initialize_pipe: c2v_dtype requires nosplit=true")
    if relu and c2v_dtype is None:
        raise ValueError("initialize_pipe: pre_relu=True requires an explicit c2v_dtype")
    if c2v_dtype is not None:
        if not isinstance(c2v_dtype, DataType):
            raise TypeError(f"initialize_pipe: c2v_dtype must be a DataType, got {type(c2v_dtype).__name__}")
        kwargs["c2v_dtype"] = c2v_dtype
    if relu:
        kwargs["pre_relu"] = True
    for key, enabled in (
        ("ptoas_plan_memory", ptoas_plan_memory),
        ("ptoas_buffer_id_sync", ptoas_buffer_id_sync),
    ):
        if type(enabled) is not bool:
            raise TypeError(f"initialize_pipe: {key} must be a bool")
        if enabled:
            kwargs[key] = True
    return kwargs


class CtrlAivs(Enum):
    """AIV participants in an A5 control channel."""

    AIV0 = "aiv0"
    AIV1 = "aiv1"
    BOTH = "both"


class CtrlMerge(Enum):
    """Logical reduction of nonzero AIV words to 0 or 1. NONE preserves a single word."""

    NONE = "none"
    OR = "or"
    AND = "and"


@dataclass(frozen=True, kw_only=True)
class CtrlPipe:
    """Static A5 SSBUF policy shared by the two endpoints of a UINT32 FIFO."""

    aivs: CtrlAivs
    merge: CtrlMerge = CtrlMerge.NONE
    enable_forward: bool = True
    enable_backward: bool = True

    def __post_init__(self) -> None:
        _check_enum(self.aivs, CtrlAivs, "aivs", "CtrlPipe")
        _check_enum(self.merge, CtrlMerge, "merge", "CtrlPipe")
        if not isinstance(self.enable_forward, bool) or not isinstance(self.enable_backward, bool):
            raise TypeError("CtrlPipe sync options must be bool")


def _initialize_pipe(  # noqa: PLR0913
    side: str,
    c2v_consumer_buf: PipeBufOperand,
    v2c_consumer_buf: PipeBufOperand,
    gm_slot_tensor: Expr | _UnwrapsToExpr | None,
    dir_mask: int,
    slot_size: int | None,
    slot_num: int | None,
    local_slot_num: int | None,
    id: int | None,
    c2v_dtype: DataType | None,
    pre_relu: bool,
    ptoas_plan_memory: bool,
    ptoas_buffer_id_sync: bool,
    nosplit: bool | None,
    acc_push_epilogue: dict[str, str] | None,
    ctrl: CtrlPipe | None,
    channel: str | None,
    peer_func: str | None,
    span: Span,
) -> Call:
    if ctrl is not None:
        if not isinstance(ctrl, CtrlPipe):
            raise TypeError("ctrl must be a CtrlPipe")
        if not channel or not peer_func or slot_num is None:
            raise ValueError("Control pipes require channel, peer_func and slot_num")
        if (
            not all(isinstance(buf, int) and buf == 0 for buf in (c2v_consumer_buf, v2c_consumer_buf))
            or any(
                option is not None
                for option in (
                    gm_slot_tensor,
                    slot_size,
                    local_slot_num,
                    c2v_dtype,
                    nosplit,
                    acc_push_epilogue,
                )
            )
            or pre_relu
            or ptoas_plan_memory
            or ptoas_buffer_id_sync
        ):
            raise ValueError("Control pipes cannot use Tile or GM FIFO options")
        return _ir_core.create_op_call(
            f"system.{side}_initialize_ctrl_pipe",
            [],
            {
                "dir_mask": dir_mask,
                "slot_num": slot_num,
                "id": 0 if id is None else id,
                "channel": channel,
                "peer_func": peer_func,
                "aivs": ctrl.aivs.value,
                "merge": ctrl.merge.value,
                "enable_forward": ctrl.enable_forward,
                "enable_backward": ctrl.enable_backward,
            },
            span,
        )
    if channel is not None or peer_func is not None:
        raise ValueError("channel and peer_func require ctrl")
    if slot_size is None:
        raise TypeError("initialize_pipe requires slot_size for Tile and GM pipes")
    kwargs = _build_pipe_init_kwargs(
        dir_mask,
        slot_size,
        slot_num,
        local_slot_num,
        id,
        c2v_dtype,
        pre_relu,
        ptoas_plan_memory,
        ptoas_buffer_id_sync,
        (nosplit, acc_push_epilogue),
    )
    args = _build_pipe_init_args(c2v_consumer_buf, v2c_consumer_buf, span, gm_slot_tensor)
    return _ir_core.create_op_call(f"system.{side}_initialize_pipe", args, kwargs, span)


def aic_initialize_pipe(  # noqa: PLR0913
    c2v_consumer_buf: PipeBufOperand = 0,
    v2c_consumer_buf: PipeBufOperand = 0,
    *,
    gm_slot_tensor: Expr | _UnwrapsToExpr | None = None,
    dir_mask: int,
    slot_size: int | None = None,
    ctrl: CtrlPipe | None = None,
    channel: str | None = None,
    peer_func: str | None = None,
    slot_num: int | None = None,
    local_slot_num: int | None = None,
    id: int | None = None,
    c2v_dtype: DataType | None = None,
    pre_relu: bool = False,
    ptoas_plan_memory: bool = False,
    ptoas_buffer_id_sync: bool = False,
    nosplit: bool | None = None,
    acc_push_epilogue: dict[str, str] | None = None,
    span: Span | None = None,
) -> Call:
    """Initialize cross-core pipe on AIC side.

    Args:
        c2v_consumer_buf: C2V consumer buffer base (Expr, int, or DSL ``Scalar``; default 0)
        v2c_consumer_buf: V2C consumer buffer base (Expr, int, or DSL ``Scalar``; default 0)
        gm_slot_tensor: Contiguous caller-owned 2D GM tensor in ND layout.
            Its dtype must match the entries and its storage must cover every slot.
        dir_mask: Direction mask for pipe
        ctrl: A5 scalar control policy. Requires a positive slot_num.
        channel: Shared name of the control FIFO.
        peer_func: Opposite kernel symbol in the same module.
        slot_size: Size of each pipe slot. Omit for control pipes.
        slot_num: Optional ring-buffer slot count. Omit to let PTOAS pick its
            default (8 unidirectional, 4 per direction bidirectional).
        local_slot_num: Optional local slot count (a2/a3 only, must be
            ``<= slot_num``). On a3 the reserved/imported buffer is sized
            ``slot_size * local_slot_num``; on a5 it is ``slot_size * slot_num``.
        id: Optional frontend pipe id. Omit to use PTOAS default id 0.
        c2v_dtype: Explicit A5 non-split C2V payload type: FP32, FP16, or BF16.
            The producer must push FP32 Acc tiles. Both peer initializers must
            agree, and the consumer must pop this dtype. Narrowing uses RNE.
            Slot bytes describe the payload, not the FP32 accumulator.
        pre_relu: Apply ReLU before conversion on every push in this pipe.
            Requires c2v_dtype. Like store's pre_relu, this is a compile-time
            setting. No scalar pre_quant scale is applied.
        ptoas_plan_memory: Delegate on-chip memory planning for the outlined
            mixed kernel to PTOAS. Both initializers must agree.
        ptoas_buffer_id_sync: Use PTOAS buffer ID synchronization for the
            outlined A5 mixed kernel. Both initializers must agree.
        nosplit: Defaults to true with an epilogue and is omitted otherwise.
        acc_push_epilogue: C2V Fixpipe ``layout``, ``quant`` and ``relu`` record, with split=0.
            Mutually exclusive with c2v_dtype/pre_relu.
        span: Optional source span
    """
    return _initialize_pipe(
        "aic",
        c2v_consumer_buf,
        v2c_consumer_buf,
        gm_slot_tensor,
        dir_mask,
        slot_size,
        slot_num,
        local_slot_num,
        id,
        c2v_dtype,
        pre_relu,
        ptoas_plan_memory,
        ptoas_buffer_id_sync,
        nosplit,
        acc_push_epilogue,
        ctrl,
        channel,
        peer_func,
        _get_span_or_capture(span, frame_offset=1),
    )


def aiv_initialize_pipe(  # noqa: PLR0913
    c2v_consumer_buf: PipeBufOperand = 0,
    v2c_consumer_buf: PipeBufOperand = 0,
    *,
    gm_slot_tensor: Expr | _UnwrapsToExpr | None = None,
    dir_mask: int,
    slot_size: int | None = None,
    ctrl: CtrlPipe | None = None,
    channel: str | None = None,
    peer_func: str | None = None,
    slot_num: int | None = None,
    local_slot_num: int | None = None,
    id: int | None = None,
    c2v_dtype: DataType | None = None,
    pre_relu: bool = False,
    ptoas_plan_memory: bool = False,
    ptoas_buffer_id_sync: bool = False,
    nosplit: bool | None = None,
    acc_push_epilogue: dict[str, str] | None = None,
    span: Span | None = None,
) -> Call:
    """Initialize cross-core pipe on AIV side.

    Args:
        c2v_consumer_buf: C2V consumer buffer base (Expr, int, or DSL ``Scalar``; default 0)
        v2c_consumer_buf: V2C consumer buffer base (Expr, int, or DSL ``Scalar``; default 0)
        gm_slot_tensor: Contiguous caller-owned 2D GM tensor in ND layout.
            Its dtype must match the entries and its storage must cover every slot.
        dir_mask: Direction mask for pipe
        ctrl: A5 scalar control policy. Requires a positive slot_num.
        channel: Shared name of the control FIFO.
        peer_func: Opposite kernel symbol in the same module.
        slot_size: Size of each pipe slot. Omit for control pipes.
        slot_num: Optional ring-buffer slot count. Omit to let PTOAS pick its
            default (8 unidirectional, 4 per direction bidirectional).
        local_slot_num: Optional local slot count (a2/a3 only, must be
            ``<= slot_num``). On a3 the reserved/imported buffer is sized
            ``slot_size * local_slot_num``; on a5 it is ``slot_size * slot_num``.
        id: Optional frontend pipe id. Omit to use PTOAS default id 0.
        c2v_dtype: Explicit A5 non-split C2V payload type: FP32, FP16, or BF16.
            Must match the producer's initializer and every consumer pop.
            Narrowing uses RNE; slot bytes describe the payload dtype.
        pre_relu: Apply ReLU before conversion on every push in this pipe.
            Must match the producer's initializer and requires c2v_dtype.
        ptoas_plan_memory: Delegate on-chip memory planning for the outlined
            mixed kernel to PTOAS. Both initializers must agree.
        ptoas_buffer_id_sync: Use PTOAS buffer ID synchronization for the
            outlined A5 mixed kernel. Both initializers must agree.
        nosplit: Defaults to true with an epilogue and is omitted otherwise.
        acc_push_epilogue: C2V Fixpipe ``layout``, ``quant`` and ``relu`` record, with split=0.
            Mutually exclusive with c2v_dtype/pre_relu.
        span: Optional source span
    """
    return _initialize_pipe(
        "aiv",
        c2v_consumer_buf,
        v2c_consumer_buf,
        gm_slot_tensor,
        dir_mask,
        slot_size,
        slot_num,
        local_slot_num,
        id,
        c2v_dtype,
        pre_relu,
        ptoas_plan_memory,
        ptoas_buffer_id_sync,
        nosplit,
        acc_push_epilogue,
        ctrl,
        channel,
        peer_func,
        _get_span_or_capture(span, frame_offset=1),
    )


def tpush_ctrl_to_aic(value: Expr, *, id: int = 0, span: Span | None = None) -> Call:
    """Send a UINT32 control word to AIC."""
    return _ir_core.create_op_call(
        "system.tpush_ctrl_to_aic", [value], {"id": id}, _get_span_or_capture(span, frame_offset=1)
    )


def tpop_ctrl_from_aic(*, id: int = 0, span: Span | None = None) -> Call:
    """Receive a UINT32 control word from AIC."""
    return _ir_core.create_op_call(
        "system.tpop_ctrl_from_aic", [], {"id": id}, _get_span_or_capture(span, frame_offset=1)
    )


def tfree_ctrl_to_aic(*, id: int = 0, span: Span | None = None) -> Call:
    """Return the oldest outstanding credit to AIC."""
    return _ir_core.create_op_call(
        "system.tfree_ctrl_to_aic", [], {"id": id}, _get_span_or_capture(span, frame_offset=1)
    )


def tpush_ctrl_to_aiv(value: Expr, *, id: int = 0, span: Span | None = None) -> Call:
    """Send a UINT32 control word to AIV."""
    return _ir_core.create_op_call(
        "system.tpush_ctrl_to_aiv", [value], {"id": id}, _get_span_or_capture(span, frame_offset=1)
    )


def tpop_ctrl_from_aiv(*, id: int = 0, span: Span | None = None) -> Call:
    """Receive a UINT32 control word from AIV."""
    return _ir_core.create_op_call(
        "system.tpop_ctrl_from_aiv", [], {"id": id}, _get_span_or_capture(span, frame_offset=1)
    )


def tfree_ctrl_to_aiv(*, id: int = 0, span: Span | None = None) -> Call:
    """Return the oldest outstanding credit to AIV."""
    return _ir_core.create_op_call(
        "system.tfree_ctrl_to_aiv", [], {"id": id}, _get_span_or_capture(span, frame_offset=1)
    )


def _global_entry(
    op: str, shape: Sequence[int], dtype: DataType, split: int, pipe_id: int | None, span: Span | None
) -> Call:
    # PTO-ISA computes each lane's byte offset from the static GlobalTensor extents.
    if len(shape) != 2 or any(type(dim) is not int or dim <= 0 for dim in shape):
        raise ValueError("GM FIFO entry shape must contain two positive static dimensions")
    if split not in (0, 1):
        raise ValueError("GM FIFO entry supports split=0 or row split=1")
    attrs = {"split": split}
    if pipe_id is not None:
        if pipe_id < 0:
            raise ValueError("GM FIFO pipe id must be non-negative")
        attrs["id"] = pipe_id
    return _ir_core.Call(
        _ir_core.get_op(op),
        [],
        attrs,
        _ir_core.TensorType(shape, dtype),
        _get_span_or_capture(span, frame_offset=2),
    )


def talloc_to_aic(
    *, shape: Sequence[int], dtype: DataType, split: int = 0, id: int | None = None, span: Span | None = None
) -> Call:
    """Acquire a writable GM slot in the AIC peer FIFO."""
    return _global_entry("system.talloc_to_aic", shape, dtype, split, id, span)


def talloc_to_aiv(
    *, shape: Sequence[int], dtype: DataType, split: int = 0, id: int | None = None, span: Span | None = None
) -> Call:
    """Acquire a writable GM slot in the AIV peer FIFO."""
    return _global_entry("system.talloc_to_aiv", shape, dtype, split, id, span)


def tpop_entry_from_aic(
    *, shape: Sequence[int], dtype: DataType, split: int = 0, id: int | None = None, span: Span | None = None
) -> Call:
    """Wait for a readable GM slot in the AIC peer FIFO."""
    return _global_entry("tile.tpop_from_aic", shape, dtype, split, id, span)


def tpop_entry_from_aiv(
    *, shape: Sequence[int], dtype: DataType, split: int = 0, id: int | None = None, span: Span | None = None
) -> Call:
    """Wait for a readable GM slot in the AIV peer FIFO."""
    return _global_entry("tile.tpop_from_aiv", shape, dtype, split, id, span)


def set_quant_scalar(scale: Expr, *, id: int = 0, span: Span | None = None) -> Call:
    """Set the FP32 scale for the specified scalar-mode Fixpipe pipe."""
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("system.set_quant_scalar", [scale], {"id": id}, actual_span)


def set_quant_vector(controls: Expr, *, id: int = 0, span: Span | None = None) -> Call:
    """Set packed INT64/UINT64 Scaling controls for the specified per-column FIXPIPE pipe."""
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("system.set_quant_vector", [controls], {"id": id}, actual_span)


def reserve_buffer(*, name: str, size: int, base: int = AUTO, span: Span | None = None) -> Call:
    """Reserve a named buffer for cross-core communication.

    Result type is ``ScalarType(INT32)`` (PTO ``pto.reserve_buffer ... -> i32``).

    Args:
        name: Buffer name
        size: Buffer size in bytes
        base: Base address in local SRAM. Use AUTO (-1) to let the compiler
              pick a non-conflicting address, or an explicit integer for
              manual kernels.
        span: Optional source span
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call(
        "system.reserve_buffer", [], {"name": name, "size": size, "base": base}, actual_span
    )


def import_peer_buffer(*, name: str, peer_func: str = "", span: Span | None = None) -> Call:
    """Import a buffer from a peer function in the same group.

    Result type is ``ScalarType(INT32)`` (PTO ``pto.import_reserved_buffer ... -> i32``).

    Args:
        name: Buffer name to import
        peer_func: Name of the peer function that owns the buffer. Omit it in
            an automatically outlined mixed kernel to select the other member.
        span: Optional source span
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call(
        "system.import_peer_buffer", [], {"name": name, "peer_func": peer_func}, actual_span
    )


# ============================================================================
# Slot release operations (split consumer protocol)
# ============================================================================


def tfree_to_aic(
    tile: Expr, span: Span | None = None, *, split: int | None = None, id: int | None = None
) -> Call:
    """Release ring buffer slot back to AIC producer.

    Called by AIV consumer after finishing with data from tpop_from_aic.

    Args:
        tile: Tile or GM entry obtained from the matching AIC pop.
        split: Split mode, copied from the originating tpop by StampTfreeSplit.
        id: Pipe ID, inherited from the originating pop when omitted.
        span: Optional source span
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    kwargs: dict[str, int] = {}
    if split is not None:
        kwargs["split"] = split
    if id is not None:
        kwargs["id"] = id
    return _ir_core.create_op_call("system.tfree_to_aic", [tile], kwargs, actual_span)


def tfree_to_aiv(
    tile: Expr, span: Span | None = None, *, split: int | None = None, id: int | None = None
) -> Call:
    """Release ring buffer slot back to AIV producer.

    Called by AIC consumer after finishing with data from tpop_from_aiv.

    Args:
        tile: Tile or GM entry obtained from the matching AIV pop.
        split: Split mode, copied from the originating tpop by StampTfreeSplit.
        id: Pipe ID, inherited from the originating pop when omitted.
        span: Optional source span
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    kwargs: dict[str, int] = {}
    if split is not None:
        kwargs["split"] = split
    if id is not None:
        kwargs["id"] = id
    return _ir_core.create_op_call("system.tfree_to_aiv", [tile], kwargs, actual_span)


# ============================================================================
# Manual-scope TaskId primitives
# ============================================================================


def task_invalid(*, span: Span | None = None) -> Call:
    """Construct an invalid ``TaskId`` sentinel.

    Returns a ``Call`` of result type ``Scalar[TASK_ID]`` that codegen lowers
    to ``TaskId::invalid()`` — the "no producer" sentinel that downstream
    ``set_dependencies`` calls skip via an ``is_valid()`` guard. Surfaced in
    the DSL as the Python literal ``None`` in TaskId-typed positions.

    Args:
        span: Optional source span (auto-captured if not provided).
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("system.task_invalid", [], {}, actual_span)


# ============================================================================
# SPMD launch-shape queries
# ============================================================================


def _outer_calendar_bucket(bucket: object, span: Span) -> Expr:
    if type(bucket) is int:
        if not 0 <= bucket < 1 << 64:
            raise ValueError("Calendar bucket must fit uint64")
        # ConstInt stores a signed int64. Keep all bits for high unsigned keys.
        if bucket >= 1 << 63:
            return ConstInt(bucket - (1 << 64), DataType.UINT64, span)
        return ConstInt(bucket, DataType.INDEX, span)
    if not isinstance(bucket, Expr):
        raise TypeError("Calendar bucket must be an integer scalar expression")
    if isinstance(bucket, ConstInt) and bucket.dtype != DataType.UINT64 and bucket.value < 0:
        raise ValueError("Calendar bucket must fit uint64")
    return bucket


def set_outer_calendar_hash(bucket: int | Expr, *, span: Span | None = None) -> Call:
    """Select the current CHIP orchestration's outer Calendar bucket.

    The call has ``VoidType`` and belongs in an ``EvalStmt``. A bucket identifies
    compatible task schedules within a registration. Simpler checks the
    declaration at bind time. Graph buckets are independent.
    """
    actual_span = _get_span_or_capture(span)
    key = _outer_calendar_bucket(bucket, actual_span)
    return _ir_core.create_op_call("system.set_outer_calendar_hash", [key], {}, actual_span)


def available_cluster_count(*, span: Span | None = None) -> Call:
    """Query this run's MIX cluster (= AIC) count.

    Returns a ``Call`` of result type ``Scalar[INT32]`` that orchestration
    codegen lowers to ``rt_available_cluster_count()``. The count belongs to
    the device the run lands on, so it is the only launch width that keeps a
    mixed (AIC+AIV) or cube-only SPMD launch at full occupancy — which a hard
    ``system.syncall`` requires.

    Args:
        span: Optional source span (auto-captured if not provided).
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("system.available_cluster_count", [], {}, actual_span)


def available_aiv_count(*, span: Span | None = None) -> Call:
    """Query this run's standalone AIV core count.

    The AIV counterpart of :func:`available_cluster_count`; orchestration
    codegen lowers it to ``rt_available_aiv_count()``. Sizes a vector-only
    SPMD launch — a mixed launch uses :func:`available_cluster_count`.

    Args:
        span: Optional source span (auto-captured if not provided).
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("system.available_aiv_count", [], {}, actual_span)
