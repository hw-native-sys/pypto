# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""System operations for PyPTO Language DSL.

Sync/barrier ops are straight pass-through (no Tensor/Tile args).
Tile transfers and explicit GM FIFO entries have separate DSL names. Both
lower to the same IR transfer ops, distinguished by their operand/result types.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, overload

from pypto.ir.op import system_ops as _ir_ops
from pypto.ir.op.system_ops import (
    _SYNC_EVENT_KERNELS,
    _SYNC_EVENT_MIX_HINT,
    _SYNCALL_KERNELS,
    AUTO,
    CtrlAivs,
    CtrlMerge,
    CtrlPipe,
    KernelType,
    SyncAllMode,
    _check_enum,
    aic_initialize_pipe,
    aiv_initialize_pipe,
    barrier,
    fence,
    sync_dst,
    sync_src,
)
from pypto.ir.utils import _get_span_or_capture
from pypto.pypto_core import DataType
from pypto.pypto_core.ir import Call, ConstFloat, ConstInt, Expr, PipeType, Span, STPhase

from ..typing import Array, IntLike, Scalar, Tensor, Tile, to_expr

__all__ = [
    "AUTO",
    "KernelType",
    "SyncAllMode",
    "sync_src",
    "sync_dst",
    "set_flag",
    "wait_flag",
    "get_buf",
    "rls_buf",
    "sync_set",
    "sync_wait",
    "set_intra_block",
    "wait_intra_block",
    "set_ffts",
    "barrier",
    "set_quant_scalar",
    "set_quant_vector",
    "fence",
    "cacheinvalid",
    "syncall",
    "tpush_to_aiv",
    "tpush_to_aic",
    "talloc_gm_entry_to_aic",
    "talloc_gm_entry_to_aiv",
    "tpush_gm_entry_to_aic",
    "tpush_gm_entry_to_aiv",
    "tpop_gm_entry_from_aic",
    "tpop_gm_entry_from_aiv",
    "tfree_gm_entry_to_aic",
    "tfree_gm_entry_to_aiv",
    "tpop_from_aic",
    "tpop_from_aiv",
    "CtrlPipe",
    "CtrlAivs",
    "CtrlMerge",
    "tpush_ctrl_to_aic",
    "tpop_ctrl_from_aic",
    "tfree_ctrl_to_aic",
    "tpush_ctrl_to_aiv",
    "tpop_ctrl_from_aiv",
    "tfree_ctrl_to_aiv",
    "aic_initialize_pipe",
    "aiv_initialize_pipe",
    "reserve_buffer",
    "import_peer_buffer",
    "tfree_to_aic",
    "tfree_to_aiv",
    "task_invalid",
    "task_dummy",
    "set_outer_calendar_hash",
    "available_cluster_count",
    "available_aiv_count",
]


def _kernel_or_none(core_type: KernelType | None, op_name: str) -> KernelType | None:
    """Validate an optional cross-core kernel keyword, letting ``None`` through."""
    if core_type is None:
        return None
    return _check_enum(
        core_type,
        KernelType,
        "core_type",
        op_name,
        allowed=_SYNC_EVENT_KERNELS,
        hint=_SYNC_EVENT_MIX_HINT,
    )


def set_flag(
    src_pipe: PipeType,
    dst_pipe: PipeType,
    event_id: IntLike = 0,
    *,
    core_type: KernelType | None = None,
    span: Span | None = None,
) -> Call:
    """Signal an intra-core event after ``src_pipe`` work completes.

    Pair with :func:`wait_flag` using the same source, destination and event ID.
    ``core_type`` selects AIC or AIV when a mixed InCore function is split.
    A dynamic event ID must be an INDEX scalar and evaluate to 0 through 7.
    """
    event = event_id.unwrap() if isinstance(event_id, Scalar) else event_id
    return _ir_ops.set_flag(src_pipe, dst_pipe, event, core_type=core_type, span=span)


def wait_flag(
    src_pipe: PipeType,
    dst_pipe: PipeType,
    event_id: IntLike = 0,
    *,
    core_type: KernelType | None = None,
    span: Span | None = None,
) -> Call:
    """Block ``dst_pipe`` until the matching source event is signalled."""
    event = event_id.unwrap() if isinstance(event_id, Scalar) else event_id
    return _ir_ops.wait_flag(src_pipe, dst_pipe, event, core_type=core_type, span=span)


def get_buf(buf_id: IntLike, *, pipe: PipeType, span: Span | None = None) -> Call:
    """Acquire an A5 same-core hardware buffer token in blocking mode 0.

    Requires ``ascend.manual_buffer_token``. AIC supports M, FIX, MTE1 and MTE2.
    AIV supports V, MTE2 and MTE3.
    Pair with :func:`rls_buf` on the same pipe and ID. A static ID or dynamic
    INDEX must be in [0, 31]. The author owns the token lifetime.
    """
    operand = buf_id.unwrap() if isinstance(buf_id, Scalar) else buf_id
    return _ir_ops.get_buf(operand, pipe=pipe, span=span)


def rls_buf(buf_id: IntLike, *, pipe: PipeType, span: Span | None = None) -> Call:
    """Release a mode-0 token on its acquiring pipe. Requires ``ascend.manual_buffer_token``."""
    operand = buf_id.unwrap() if isinstance(buf_id, Scalar) else buf_id
    return _ir_ops.rls_buf(operand, pipe=pipe, span=span)


def set_quant_scalar(scale: Scalar | Expr | float, *, id: int = 0, span: Span | None = None) -> Call:
    """Set the FP32 multiplier for a scalar FIXPIPE epilogue in the same block before TPUSH."""
    if isinstance(scale, float):
        scale = ConstFloat(scale, DataType.FP32, _get_span_or_capture(span, frame_offset=1))
    elif isinstance(scale, int):
        raise TypeError("set_quant_scalar requires an FP32 scalar or floating-point literal")
    return _ir_ops.set_quant_scalar(scale.unwrap() if isinstance(scale, Scalar) else scale, id=id, span=span)


def set_quant_vector(controls: Tile | Expr, *, id: int = 0, span: Span | None = None) -> Call:
    """Set packed INT64/UINT64 Scaling controls for a per-column FIXPIPE epilogue before TPUSH."""
    return _ir_ops.set_quant_vector(
        controls.unwrap() if isinstance(controls, Tile) else controls, id=id, span=span
    )


def sync_set(
    event_id: IntLike,
    *,
    pipe: PipeType,
    ffts_mode: int | None = None,
    core_type: KernelType | None = None,
    span: Span | None = None,
) -> Call:
    """Set a Cube/Vector cross-core event using a static or dynamic event id.

    Args:
        event_id: Event to signal. An int in the user-available range 0-13, or a
            dynamic ``pl.Scalar[pl.INDEX]``. IDs 14 and 15 are reserved.
        pipe: Pipe the event is raised on. The matching [`sync_wait`][pypto.language.system.sync_wait] must
            name the same pipe -- pairing event ids and pipes is the author's responsibility.
        ffts_mode: Optional FFTS mode, 0, 1 or 2. Accepted by ``sync_set`` only.
        core_type: ``pl.KernelType.AIC`` or ``pl.KernelType.AIV``, to keep the event
            in the intended kernel when a mixed InCore function is expanded. Omit it
            to leave the event in both, which is what an explicitly typed kernel
            wants.
        span: Optional source span
    """
    event_expr = to_expr(event_id)
    kernel = _kernel_or_none(core_type, "sync_set")
    return _ir_ops.sync_set(event_expr, pipe=pipe, ffts_mode=ffts_mode, core_type=kernel, span=span)


def sync_wait(
    event_id: IntLike,
    *,
    pipe: PipeType,
    core_type: KernelType | None = None,
    span: Span | None = None,
) -> Call:
    """Wait for a Cube/Vector cross-core event using a static or dynamic event id.

    Args:
        event_id: Event to wait on -- the one a matching [`sync_set`][pypto.language.system.sync_set] raises.
        pipe: Pipe the event is awaited on; must match the ``sync_set``.
        core_type: ``pl.KernelType.AIC`` or ``pl.KernelType.AIV``, to keep the wait
            in the intended kernel when a mixed InCore function is expanded. Omit it
            to leave the wait in both, which is what an explicitly typed kernel
            wants.
        span: Optional source span
    """
    event_expr = to_expr(event_id)
    kernel = _kernel_or_none(core_type, "sync_wait")
    return _ir_ops.sync_wait(event_expr, pipe=pipe, core_type=kernel, span=span)


def set_intra_block(
    event_id: IntLike,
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
    event_expr = event_id.unwrap() if isinstance(event_id, Scalar) else event_id
    return _ir_ops.set_intra_block(event_expr, pipe=pipe, core_type=core_type, span=span)


def wait_intra_block(
    event_id: IntLike,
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
    event_expr = event_id.unwrap() if isinstance(event_id, Scalar) else event_id
    return _ir_ops.wait_intra_block(event_expr, pipe=pipe, core_type=core_type, span=span)


def set_ffts(workspace: object, *, span: Span | None = None) -> Call:
    """Declare the A3 FFTS setup operand for explicit cross-core synchronization."""
    if not isinstance(workspace, Tensor):
        raise TypeError(f"set_ffts workspace must be a Tensor, got {type(workspace).__name__}")
    return _ir_ops.set_ffts(workspace.unwrap(), span=span)


_SYNCALL_MAX_USED_CORES = (1 << 31) - 1


def syncall(
    *,
    core_type: KernelType = KernelType.MIX,
    mode: SyncAllMode = SyncAllMode.HARD,
    gm_workspace: object = None,
    used_cores: object = None,
    span: Span | None = None,
) -> Call:
    """Cross-core all-participant barrier (``pto::SYNCALL``).

    Two modes:

    - ``mode=pl.SyncAllMode.HARD`` (default): FFTS barrier with no operands.
      Requires the enclosing ``pl.spmd`` launch to fill **all** physical cores
      of ``core_type`` (a partial launch deadlocks on device — error 507018).
      The compiler rejects a partial-occupancy hard launch at compile time
      (``HardSyncallOccupancy`` verifier, issue #1935). See
      ``pypto.ir.op.system_ops.syncall``.
    - ``mode=pl.SyncAllMode.SOFT``: GM-polling barrier that works at partial
      occupancy. Each participant updates a shared counter in an exclusive
      64-byte GM cache line and polls until all participants arrive. Supported
      for every participant set.

    Both modes synchronize arrival only. They do not wait for preceding data
    instructions or publish/invalidate business-data cache lines. For a
    cross-core GM handoff that may span multiple cache lines, conservatively
    call whole-GM ``pl.system.cacheinvalid()`` and ``pl.system.fence()`` before
    the barrier, then call ``pl.system.cacheinvalid()`` again on the consumer
    before it reads. The tensor-region overload covers only the cache line
    containing the view's base address.

    Soft-mode arguments:

    Args:
        core_type: Participant set, a [`KernelType`][pypto.language.system.KernelType]
            member — ``MIX`` rendezvouses both kernels, and then ``used_cores`` is the
            *total* AIC + AIV participant count.
        mode: A [`SyncAllMode`][pypto.language.system.SyncAllMode] member.
        gm_workspace: Soft mode only. A shared, zero-initialized GM ``INT32``
            tensor with at least 16 elements (64 bytes), visible to every
            participating block. Pass it as a kernel parameter so all SPMD
            blocks share one buffer. The buffer must occupy an exclusive cache
            line and be zero-initialized before its first use.
        used_cores: Soft mode only. Required participant count as a Python int
            in the INT32 range or an ``INT32`` scalar. Pass 0 explicitly to ask
            PTO-ISA to derive the count from the device launch configuration.
            That opt-in is unsafe when the runtime's logical grid differs from
            the device launch registers, including the currently pinned Simpler
            runtime.
        span: Optional source span for debugging (auto-captured if not provided).

    Returns:
        Call expression for system.syncall.
    """
    _check_enum(mode, SyncAllMode, "mode", "syncall")
    _check_enum(core_type, KernelType, "core_type", "syncall", allowed=_SYNCALL_KERNELS)
    if mode is SyncAllMode.HARD:
        # Reject soft-only kwargs so a typo like syncall(gm_workspace=ws) does not
        # silently fall back to the full-occupancy hard barrier (the deadlock path
        # the soft form exists to avoid).
        if gm_workspace is not None or used_cores is not None:
            raise ValueError(
                "syncall(mode=SyncAllMode.HARD) takes no gm_workspace/used_cores; "
                "pass mode=SyncAllMode.SOFT to use the GM-polling barrier"
            )
        return _ir_ops.syncall(core_type=core_type, span=span)
    if gm_workspace is None:
        raise ValueError("soft syncall requires gm_workspace (a shared, zero-initialized GM INT32 tensor)")
    if not isinstance(gm_workspace, Tensor):
        raise TypeError(f"soft syncall gm_workspace must be a Tensor, got {type(gm_workspace).__name__}")
    if used_cores is None:
        raise ValueError(
            "soft syncall requires explicit used_cores; pass 0 only when the device launch "
            "configuration matches the runtime's logical grid"
        )
    actual_span = _get_span_or_capture(span, frame_offset=1)
    used_expr: Expr | None
    if isinstance(used_cores, int):
        if not 0 <= used_cores <= _SYNCALL_MAX_USED_CORES:
            raise ValueError(
                "soft syncall used_cores must be in the INT32 range "
                f"[0, {_SYNCALL_MAX_USED_CORES}], got {used_cores!r}"
            )
        used_expr = ConstInt(used_cores, DataType.INT32, actual_span) if used_cores else None
    elif isinstance(used_cores, Scalar):
        used_expr = used_cores.unwrap()
    elif isinstance(used_cores, Expr):
        used_expr = used_cores
    else:
        raise TypeError(
            "soft syncall used_cores must be a non-negative Python int or an INT32 scalar, "
            f"got {type(used_cores).__name__}"
        )
    return _ir_ops.syncall_soft(core_type, gm_workspace.unwrap(), used_expr, span=actual_span)


@overload
def cacheinvalid(*, comm_acquire: bool = False, span: Span | None = None) -> Call: ...
@overload
def cacheinvalid(
    tensor: Tensor,
    shapes: Sequence[int | Scalar],
    offsets: Sequence[int | Scalar],
    *,
    span: Span | None = None,
) -> Call: ...
def cacheinvalid(
    tensor: Tensor | None = None,
    shapes: Sequence[int | Scalar] | None = None,
    offsets: Sequence[int | Scalar] | None = None,
    *,
    comm_acquire: bool = False,
    span: Span | None = None,
) -> Call:
    """Invalidate one addressed cache line, or the whole GM address space.

    Two forms selected by arity:

    - No arguments: invalidate the entire GM address space; lowers to
      ``pto.cmo.cacheinvalid all #pto.address_space<gm>``.
    - ``(tensor, shapes, offsets)``: locate a tensor sub-region and invalidate
      only the cache line containing that view's base address; lowers to
      ``pto.partition_view`` +
      ``pto.cmo.cacheinvalid %payload_view single_cache_line : !pto.partition_tensor_view<...>``
      for every region size, a single element included. ``shapes`` does not
      make the operation walk every cache line in the region.

    Args:
        tensor: Target tensor whose view base addresses the cache line; omit for whole-GM.
        shapes: Per-dimension region sizes; length must equal the tensor rank.
        offsets: Per-dimension start offsets; length must equal the tensor rank.
        comm_acquire: Whole-GM form only. Marks a wait's payload acquire for
            omission when the assembler proves no scalar GM cache maintenance is needed.
        span: Optional source span for debugging (auto-captured if not provided).
    """
    if tensor is None:
        if shapes is not None or offsets is not None:
            raise ValueError(
                "system.cacheinvalid whole-GM form takes no shapes/offsets; "
                "pass (tensor, shapes, offsets) for the region form"
            )
        return _ir_ops.cacheinvalid(comm_acquire=comm_acquire, span=span)
    if comm_acquire:
        raise ValueError("system.cacheinvalid comm_acquire requires the whole-GM form")
    if shapes is None or offsets is None:
        raise ValueError(
            "system.cacheinvalid region form requires both shapes and offsets "
            "(or pass no arguments for the whole-GM form)"
        )
    shp = [to_expr(s) for s in shapes]
    off = [to_expr(o) for o in offsets]
    return _ir_ops.cacheinvalid(tensor.unwrap(), shp, off, span=span)


def _fifo_tile(tile: object, gm_op: str) -> Expr:
    if not isinstance(tile, Tile):
        raise TypeError(f"Expected a Tile, got {type(tile).__name__}. Use pl.{gm_op} for a GM FIFO entry")
    return tile.unwrap()


def _gm_fifo_entry(entry: object, tile_op: str) -> Expr:
    if not isinstance(entry, Tensor):
        raise TypeError(f"Expected a GM FIFO entry, got {type(entry).__name__}. Use pl.{tile_op} for a Tile")
    return entry.unwrap()


def tpush_to_aiv(  # noqa: PLR0913
    tile: Tile,
    *,
    split: int,
    lane_stride: int | None = None,
    id: int | None = None,
    dst: Tile | None = None,
    offset: Sequence[IntLike] | None = None,
    aiv_subblockid: int | None = None,
    src_offset: Sequence[IntLike] | None = None,
    pre_quant: float | Scalar | Tile | None = None,
    pre_relu: bool = False,
    st_phase: STPhase = STPhase.Unspecified,
    span: Span | None = None,
) -> Call:
    """Send a Tile from AIC to AIV.

    Without ``dst``, this pushes a FIFO slot. For A5 FIXPIPE conversion, set
    matching ``acc_push_epilogue`` dictionaries on the AIC and AIV pipe
    initializers. Supply scalar or per-column controls on the producer with
    ``pl.set_quant_scalar`` or ``pl.set_quant_vector`` before this push.
    The Vector side receives the payload with [`tpop_from_aic`][pypto.language.system.tpop_from_aic]
    and releases the slot with [`tfree_to_aic`][pypto.language.system.tfree_to_aic].
    ``split`` and ``id`` must match across all three.

    For a hand-written A5 C2V pipe without dtype conversion, ``split=1`` divides
    a compact FP32 Acc row tail with full columns at half its positive even
    valid row count. Each AIV reads half the rows from its physical half-slot.

    With ``dst``, A5 writes to a caller-addressed peer Vec mailbox. Declare the
    same shape, dtype, physical layout and UB address on the AIC and AIV.
    A whole-tile TMOV accepts ND, DN and NZ. A destination-window TINSERT
    accepts ND or NZ; a source-window TEXTRACT requires ND. A5 converts FP32
    to FP32, FP16 or BF16 without a scale, and supports INT32 to INT32 on TMOV
    and TINSERT. Split 1 or 2 partitions equal unconverted rows or columns
    across both peers in ND or 1024-byte NZ with ReLU disabled. Split 0 selects one lane for conversion
    and optional scaling. NZ transfers use all physical Acc rows and complete
    column blocks; INT32 NZ requires 1024-byte panels. ND and DN accept static
    valid source rectangles.

    Direct mode uses caller-managed peer addresses and synchronization. After
    waiting for the write, the consumer calls ``tile.mark_remote_written`` on
    the received view before register reads. Offsets must be in bounds at runtime
    and fit in uint16. For a dynamic offset, the tile geometry or expression must
    establish an upper bound of 65,535.

    Args:
        tile: Tile to send.
        split: pto-isa split code (0=none, 1/2=up-down/left-right, 3/4=the same
            axes over an odd extent). Direct writeback supports 0, 1 and 2.
        lane_stride: FIFO partition stride for a ragged boundary or existing box partition.
        id: Optional frontend FIFO pipe id. Omit to use PTOAS default id 0.
        dst: Explicit direct peer Vec mailbox; incompatible with id/lane_stride.
        offset: Local destination [row, col] in direct mode, default [0, 0].
            A single-lane destination window must start on a 32-byte boundary.
        aiv_subblockid: Compile-time Python integer (0 or 1) selecting the
            destination AIV for a direct write with split=0.
        src_offset: Source [row, col] of a single-lane FIXPIPE extraction.
            The entire mailbox is filled. The column must be a multiple of 16,
            including for a runtime origin.
        pre_quant: A Python or FP32 scalar coefficient, a packed INT64/UINT64
            scalar control word, or a packed [1, N] INT64/UINT64 tile in
            Mem.Scaling (one word per source column). The mailbox selects
            the output dtype. INT32 and FP32 support INT8, UINT8, FP16 and BF16.
            FP32 also supports FP8E4M3FN and, for whole or destination-window
            transfers, HF8.
        pre_relu: Apply ReLU before the optional scale and dtype conversion.
        st_phase: On whole-tile TMOV, ``STPhase.Partial`` checks the same live
            Final accumulator before its final write. With ``STPhase.Final``, the exact
            Final accumulator is drained to a complete destination at offset
            [0, 0], checking and clearing its hardware unit flag.
        span: Optional source span.
    """
    return _ir_ops.tpush_to_aiv(
        _fifo_tile(tile, "tpush_gm_entry_to_aiv"),
        split=split,
        lane_stride=lane_stride,
        id=id,
        dst=dst.unwrap() if dst is not None else None,
        offset=None if offset is None else [x.unwrap() if isinstance(x, Scalar) else x for x in offset],
        aiv_subblockid=aiv_subblockid,
        src_offset=None
        if src_offset is None
        else [x.unwrap() if isinstance(x, Scalar) else x for x in src_offset],
        pre_quant=pre_quant.unwrap() if isinstance(pre_quant, (Scalar, Tile)) else pre_quant,
        pre_relu=pre_relu,
        st_phase=st_phase,
        span=span,
    )


def tpush_to_aic(
    tile: Tile,
    *,
    split: int,
    id: int | None = None,
    aiv_subblockid: IntLike | None = None,
    span: Span | None = None,
) -> Call:
    """Send a Tile from AIV to AIC.

    The Cube peer receives the Tile with ``tpop_from_aiv`` and releases the slot with ``tfree_to_aiv``.
    Both peers must use the same ``split`` and ``id``.

    Args:
        tile: Tile to send.
        split: Split mode (0=none, 1=up-down, 2=left-right). Selects the axis along
            which the two AIV lanes divide the tile; 0 sends it whole.
        id: Optional frontend pipe id. Omit to use PTOAS default id 0.
        aiv_subblockid: Optional Python int (0 or 1) or INT64 scalar selecting
            the logical AIV lane. Requires split=1/2 and a Vec Tile entry.
            Dynamic values must be 0 or 1 at runtime; the author must pair both
            lanes consistently. Omit to use the backend's physical lane id.
        span: Optional source span
    """
    lane = aiv_subblockid.unwrap() if isinstance(aiv_subblockid, Scalar) else aiv_subblockid
    return _ir_ops.tpush_to_aic(
        _fifo_tile(tile, "tpush_gm_entry_to_aic"), split=split, id=id, aiv_subblockid=lane, span=span
    )


def tfree_to_aic(
    tile: Tile, span: Span | None = None, *, split: int | None = None, id: int | None = None
) -> Call:
    """Release ring buffer slot back to AIC producer.

    Call this after the final access to a Tile received from the AIC.
    Until it runs, the slot stays occupied and the producer blocks once the ring fills.

    Args:
        tile: The Tile returned by ``tpop_from_aic``.
        span: Optional source span
        split: Leave ``None``. The ``StampTfreeSplit`` pass always takes this from
            the originating ``tpop``, so a value passed here cannot override it.
        id: Optional frontend pipe id, inherited from the originating ``tpop`` when
            omitted. Supplying one that disagrees with the ``tpop`` is rejected.
    """
    return _ir_ops.tfree_to_aic(_fifo_tile(tile, "tfree_gm_entry_to_aic"), split=split, id=id, span=span)


def tfree_to_aiv(
    tile: Tile, span: Span | None = None, *, split: int | None = None, id: int | None = None
) -> Call:
    """Release ring buffer slot back to AIV producer.

    Call this after the final access to a Tile received from the AIV.
    Until it runs, the slot stays occupied and the producer blocks once the ring fills.

    Args:
        tile: The Tile returned by ``tpop_from_aiv``.
        span: Optional source span
        split: Leave ``None``. The ``StampTfreeSplit`` pass always takes this from
            the originating ``tpop``, so a value passed here cannot override it.
        id: Optional frontend pipe id, inherited from the originating ``tpop`` when
            omitted. Supplying one that disagrees with the ``tpop`` is rejected.
    """
    return _ir_ops.tfree_to_aiv(_fifo_tile(tile, "tfree_gm_entry_to_aiv"), split=split, id=id, span=span)


def talloc_gm_entry_to_aic(
    *, shape: Sequence[int], dtype: DataType, split: int = 0, id: int | None = None, span: Span | None = None
) -> Tensor:
    """Acquire a GM slot for the AIC. Store this lane's data before calling ``tpush_gm_entry_to_aic``."""
    return Tensor(expr=_ir_ops.talloc_to_aic(shape=shape, dtype=dtype, split=split, id=id, span=span))


def talloc_gm_entry_to_aiv(
    *, shape: Sequence[int], dtype: DataType, split: int = 0, id: int | None = None, span: Span | None = None
) -> Tensor:
    """Acquire a writable GM slot for the AIV. Store the data before calling ``tpush_gm_entry_to_aiv``."""
    return Tensor(expr=_ir_ops.talloc_to_aiv(shape=shape, dtype=dtype, split=split, id=id, span=span))


def tpush_gm_entry_to_aic(
    entry: Tensor, *, split: int, id: int | None = None, span: Span | None = None
) -> Call:
    """Publish a GM slot to the AIC after the producer has stored the data. This only signals readiness."""
    return _ir_ops.tpush_to_aic(_gm_fifo_entry(entry, "tpush_to_aic"), split=split, id=id, span=span)


def tpush_gm_entry_to_aiv(
    entry: Tensor, *, split: int, id: int | None = None, span: Span | None = None
) -> Call:
    """Publish a GM slot to the AIV after the producer has stored the data. This only signals readiness."""
    return _ir_ops.tpush_to_aiv(_gm_fifo_entry(entry, "tpush_to_aiv"), split=split, id=id, span=span)


def tpop_gm_entry_from_aic(
    *, shape: Sequence[int], dtype: DataType, split: int = 0, id: int | None = None, span: Span | None = None
) -> Tensor:
    """Wait for the AIC and return a GM view with this lane's shape. Load it before releasing the slot."""
    return Tensor(expr=_ir_ops.tpop_entry_from_aic(shape=shape, dtype=dtype, split=split, id=id, span=span))


def tpop_gm_entry_from_aiv(
    *, shape: Sequence[int], dtype: DataType, split: int = 0, id: int | None = None, span: Span | None = None
) -> Tensor:
    """Wait for the AIV and return a GM view. Load it into the desired L1 region before releasing the slot."""
    return Tensor(expr=_ir_ops.tpop_entry_from_aiv(shape=shape, dtype=dtype, split=split, id=id, span=span))


def tfree_gm_entry_to_aic(
    entry: Tensor, span: Span | None = None, *, split: int | None = None, id: int | None = None
) -> Call:
    """Return the GM slot to the AIC after the last read. The matching pop supplies the split and pipe ID."""
    return _ir_ops.tfree_to_aic(_gm_fifo_entry(entry, "tfree_to_aic"), split=split, id=id, span=span)


def tfree_gm_entry_to_aiv(
    entry: Tensor, span: Span | None = None, *, split: int | None = None, id: int | None = None
) -> Call:
    """Return the GM slot to the AIV after the last read. The matching pop supplies the split and pipe ID."""
    return _ir_ops.tfree_to_aiv(_gm_fifo_entry(entry, "tfree_to_aiv"), split=split, id=id, span=span)


def tpop_from_aic(
    *,
    shape: list[int] | None = None,
    dtype: DataType | None = None,
    split: int = 0,
    lane_stride: int | None = None,
    id: int | None = None,
    aiv_subblockid: IntLike | None = None,
    span: Span | None = None,
) -> Tile:
    """Pop tile data from AIC cross-core pipe into AIV.

    Args:
        shape: Shape of the tile to receive
        dtype: Data type of the tile to receive
        split: pto-isa split code (0=none, 1/2=up-down/left-right, 3/4=the same
            axes over an odd extent)
        lane_stride: Partition stride carried when a ragged boundary was
            balanced across the two AIV lanes; omit for the box partition
        id: Optional frontend pipe id. Omit to use PTOAS default id 0.
        aiv_subblockid: Optional Python int (0 or 1) or INT64 scalar selecting
            the logical AIV lane. Requires split=1/2/3/4 and a Vec Tile entry.
            Dynamic values must be 0 or 1 at runtime; the author must pair both
            lanes consistently. Omit to use the backend's physical lane id.
        span: Optional source span
    """
    lane = aiv_subblockid.unwrap() if isinstance(aiv_subblockid, Scalar) else aiv_subblockid
    call = _ir_ops.tpop_from_aic(
        shape=shape, dtype=dtype, split=split, lane_stride=lane_stride, id=id, aiv_subblockid=lane, span=span
    )
    return Tile(expr=call)


def tpop_from_aiv(
    *,
    shape: list[int] | None = None,
    dtype: DataType | None = None,
    split: int = 0,
    id: int | None = None,
    span: Span | None = None,
) -> Tile:
    """Pop tile data from AIV cross-core pipe into AIC.

    Args:
        shape: Shape of the tile to receive
        dtype: Data type of the tile to receive
        split: Split mode (0=none, 1=up-down, 2=left-right)
        id: Optional frontend pipe id. Omit to use PTOAS default id 0.
        span: Optional source span
    """
    call = _ir_ops.tpop_from_aiv(shape=shape, dtype=dtype, split=split, id=id, span=span)
    return Tile(expr=call)


if TYPE_CHECKING:
    from typing_extensions import TypeVar

    from ..typing import Ptr

    _Result = TypeVar("_Result", Scalar, Ptr, default=Scalar)

    def reserve_buffer(*, name: str, size: int, base: int = AUTO, span: Span | None = None) -> _Result: ...
    def import_peer_buffer(*, name: str, peer_func: str = "", span: Span | None = None) -> _Result: ...
else:

    def reserve_buffer(*, name: str, size: int, base: int = AUTO, span: Span | None = None) -> Scalar:
        """Reserve a named buffer for cross-core communication.

        In DSL functions a direct assignment annotated with ``pl.Ptr`` selects
        storage for ``pl.tile.from_buffer``. FIFO calls default to INT32.

        Args:
            name: Buffer name for cross-core reference.
            size: Buffer size in bytes.
            base: Base address in local SRAM. Use AUTO (-1) to let the compiler
                  pick a non-conflicting address, or an explicit integer for
                  manual kernels.
            span: Optional source span.

        Returns:
            ``pl.Scalar[pl.INT32]`` wrapping the ``system.reserve_buffer`` IR call (PTO ``... -> i32``).
        """
        call = _ir_ops.reserve_buffer(name=name, size=size, base=base, span=span)
        return Scalar(DataType.INT32, call)

    def import_peer_buffer(*, name: str, peer_func: str = "", span: Span | None = None) -> Scalar:
        """Import a buffer from a peer function in the same group.

        In DSL functions a direct assignment annotated with ``pl.Ptr`` selects
        storage for ``pl.tile.from_buffer``. FIFO calls default to INT32.

        Args:
            name: Buffer name to import (must match peer's reserve_buffer name).
            peer_func: Name of the peer function that owns the buffer. Omit it in
                an automatically outlined mixed kernel to select the other member.
            span: Optional source span.

        Returns:
            ``pl.Scalar[pl.INT32]`` wrapping the ``system.import_peer_buffer`` IR call (PTO ``... -> i32``).
        """
        call = _ir_ops.import_peer_buffer(name=name, peer_func=peer_func, span=span)
        return Scalar(DataType.INT32, call)


def task_invalid(*, span: Span | None = None) -> Scalar:
    """Sentinel ``pl.Scalar[pl.TASK_ID]`` for the "no producer" TaskId.

    DSL surface of the IR-level ``system.task_invalid`` op. The printer emits
    ``pl.system.task_invalid()`` for auto-scope TaskId placeholders so dumps
    are valid Python; user code in ``pl.manual_scope`` normally writes ``None``
    and the parser lowers it to this op.

    Args:
        span: Optional source span.

    Returns:
        ``pl.Scalar[pl.TASK_ID]`` wrapping the ``system.task_invalid`` IR call.
    """
    call = _ir_ops.task_invalid(span=span)
    return Scalar(DataType.TASK_ID, call)


def task_dummy(*, deps: Sequence[Scalar | Array | None]) -> Scalar:
    """Dependency-only dummy TaskId barrier.

    This is a parser construct: ``pl.system.task_dummy(deps=[...])`` is
    intercepted syntactically and lowered to ``system.task_dummy`` with manual
    dep edges. The body exists so the public DSL name resolves for static
    checkers and imports.

    Args:
        deps: TaskIds the barrier waits on -- each a ``pl.Scalar[pl.TASK_ID]``
            returned by ``pl.submit``, or a ``pl.array`` of them for fan-in.
            ``None`` entries are skipped, so a conditionally-produced TaskId needs
            no branch at the call site.

    Returns:
        A ``pl.Scalar[pl.TASK_ID]`` that becomes ready once every dep has. Depend on
        it instead of listing all of `deps` again at each consumer.
    """
    raise RuntimeError(
        "pl.system.task_dummy is a DSL parser construct and cannot be called directly; "
        "use it as `barrier = pl.system.task_dummy(deps=[task_id])` inside a @pl.function body."
    )


def set_outer_calendar_hash(bucket: IntLike, *, span: Span | None = None) -> Call:
    """Select the current CHIP orchestration's outer Calendar bucket.

    Use this as a standalone statement once per execution of the top-level CHIP
    orchestration when A5 HBG caching is enabled. It produces no value.
    Simpler checks the declaration at bind time. Use the same key only for
    compatible schedules, including task counts, launch widths and dependencies.
    Graph buckets (``calendar_hash=``) are independent.

    Args:
        bucket: Integer scalar expression for this chip. Use ``0`` explicitly for
            a fixed schedule. All uint64 values are valid.
        span: Optional source span.
    """
    return _ir_ops.set_outer_calendar_hash(
        bucket.unwrap() if isinstance(bucket, Scalar) else bucket, span=span
    )


def available_cluster_count(*, span: Span | None = None) -> Scalar:
    """This run's MIX cluster (= AIC) count, as reported by the runtime.

    Use it as the ``core_num`` of a mixed (AIC+AIV) or cube-only
    ``pl.spmd`` launch instead of a literal: the count belongs to the device
    the run lands on, so a baked-in literal under- or over-fills the launch on
    any device with a different usable cluster count. A hard
    ``pl.system.syncall`` needs full occupancy to complete, so this is the only
    launch width that keeps it deadlock-free across devices.

    Codegen lowers it to the orchestration helper ``rt_available_cluster_count()``.

    Args:
        span: Optional source span.

    Returns:
        ``pl.Scalar[pl.INT32]`` wrapping the ``system.available_cluster_count`` IR call.

    Example:
        >>> with pl.spmd(pl.system.available_cluster_count(), sync_start=True):
        ...     out = self.mixed_kernel(a, b, out)

    Pass the call directly as ``core_num`` as shown. Binding it to a name first
    (``n = pl.system.available_cluster_count()``) also compiles, but the launch
    width then reaches the outlined Spmd wrapper as a reference to a variable in
    the caller, which the IR printer cannot re-parse.
    """
    call = _ir_ops.available_cluster_count(span=span)
    return Scalar(DataType.INT32, call)


def available_aiv_count(*, span: Span | None = None) -> Scalar:
    """This run's standalone AIV core count, as reported by the runtime.

    The AIV counterpart of [`available_cluster_count`][pypto.language.system.available_cluster_count] — the
    ``core_num`` of a vector-only ``pl.spmd`` launch. A mixed launch sizes itself on
    [`available_cluster_count`][pypto.language.system.available_cluster_count] (one block per cluster), not on
    this.

    Codegen lowers it to the orchestration helper ``rt_available_aiv_count()``.

    Args:
        span: Optional source span.

    Returns:
        ``pl.Scalar[pl.INT32]`` wrapping the ``system.available_aiv_count`` IR call.

    Example:
        >>> with pl.spmd(pl.system.available_aiv_count(), sync_start=True):
        ...     out = self.aiv_kernel(a, b, out)
    """
    call = _ir_ops.available_aiv_count(span=span)
    return Scalar(DataType.INT32, call)


def tpush_ctrl_to_aic(value: Scalar | Expr, *, id: int = 0, span: Span | None = None) -> Call:
    """Send a UINT32 control word to AIC."""
    return _ir_ops.tpush_ctrl_to_aic(value.unwrap() if isinstance(value, Scalar) else value, id=id, span=span)


def tpop_ctrl_from_aic(*, id: int = 0, span: Span | None = None) -> Scalar:
    """Receive a UINT32 control word from AIC."""
    return Scalar(DataType.UINT32, _ir_ops.tpop_ctrl_from_aic(id=id, span=span))


def tfree_ctrl_to_aic(*, id: int = 0, span: Span | None = None) -> Call:
    """Return the oldest outstanding credit to AIC."""
    return _ir_ops.tfree_ctrl_to_aic(id=id, span=span)


def tpush_ctrl_to_aiv(value: Scalar | Expr, *, id: int = 0, span: Span | None = None) -> Call:
    """Send a UINT32 control word to AIV."""
    return _ir_ops.tpush_ctrl_to_aiv(value.unwrap() if isinstance(value, Scalar) else value, id=id, span=span)


def tpop_ctrl_from_aiv(*, id: int = 0, span: Span | None = None) -> Scalar:
    """Receive a UINT32 control word from AIV."""
    return Scalar(DataType.UINT32, _ir_ops.tpop_ctrl_from_aiv(id=id, span=span))


def tfree_ctrl_to_aiv(*, id: int = 0, span: Span | None = None) -> Call:
    """Return the oldest outstanding credit to AIV."""
    return _ir_ops.tfree_ctrl_to_aiv(id=id, span=span)


# The op-call error boundary: classify user-facing (TypeError, ValueError)
# as InvalidOperationError at the module surface (see _validation.py).
from ._validation import wrap_module_ops  # noqa: E402

wrap_module_ops(__name__)
