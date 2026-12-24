# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""IR builders for ``pld.tensor.alloc_window_buffer`` / ``pld.tensor.window`` /
``pld.tensor.get`` / ``pld.tensor.put`` / ``pld.tensor.remote_store``.

These are the raw IR-layer equivalents of :func:`pypto.ir.op.tile_ops.load`
and friends: they take ``ir.Expr`` arguments, normalize them to the shapes
the C++ deducer expects, and emit the ``Call`` via
:func:`ir.create_op_call`. The DSL layer in
:mod:`pypto.language.distributed.op.tensor_ops` wraps these to accept
DSL types and unwrap the result back to a :class:`DistributedTensor`.
"""

from collections.abc import Sequence
from typing import overload

from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir_core
from pypto.pypto_core.ir import (
    AsyncSubmitMode,
    AtomicType,
    Call,
    CommEngine,
    Expr,
    ReduceOp,
    Span,
    UrmaCqePolicy,
)

from ...utils import _get_span_or_capture, _normalize_expr, _to_make_tuple
from ..system_ops import _check_enum

_ALLREDUCE_SIGNAL_MISSING = object()


def alloc_window_buffer(
    size: int | Expr,
    *,
    name: str,
    memory_source: str = "device",
    init: str | None = None,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.alloc_window_buffer(size)`` Call.

    The op's result type is the singleton :class:`ir.PtrType` (allocation
    identity token). The ``name`` kwarg is injected by the parser from the
    assignment LHS — users never write it explicitly.

    Args:
        size: Per-rank allocation size in bytes (``int`` or scalar
            :class:`ir.Expr`).
        name: Unique buffer identifier, kwarg-only.
        memory_source: Physical backing, "device" or "host". The compiler infers
            workspace requirements from the target and the window's uses.
        init: Non-empty runtime source key for a Host window. Bind rank-ordered binary files or
            contiguous CPU tensors through DistributedWorker(window_sources=...) after compilation.
        span: Optional source span (auto-captured if absent).
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    if isinstance(size, int):
        size_expr: Expr = _ir_core.ConstInt(size, DataType.INT64, actual_span)
    else:
        size_expr = size
    if memory_source not in ("device", "host"):
        raise ValueError(
            f"alloc_window_buffer memory_source must be 'device' or 'host', got {memory_source!r}"
        )
    if init is not None and (type(init) is not str or not init):
        raise ValueError("alloc_window_buffer init must be a non-empty string or None")
    if init is not None and memory_source != "host":
        raise ValueError("alloc_window_buffer init requires memory_source='host'")
    kwargs = {"name": name}
    if init is not None:
        kwargs["init"] = init
    if memory_source != "device":
        kwargs["memory_source"] = memory_source
    return _ir_core.create_op_call("pld.tensor.alloc_window_buffer", [size_expr], kwargs, actual_span)


def window(
    buf: Expr,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple,
    *,
    dtype: DataType,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.window(buf, shape, dtype=...)`` Call.

    Args:
        buf: A :class:`ir.Expr` of type :class:`ir.PtrType` (typically the
            LHS Var bound by :func:`alloc_window_buffer`).
        shape: Per-rank shape — list / tuple of ints / Exprs, or an existing
            :class:`ir.MakeTuple`.
        dtype: Element data type (kwarg-only).
        span: Optional source span (auto-captured if absent).
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    shape_tuple = _to_make_tuple(shape, actual_span)
    return _ir_core.create_op_call("pld.tensor.window", [buf, shape_tuple], {"dtype": dtype}, actual_span)


def remote_store(
    src: Expr,
    target: Expr,
    peer: int | Expr,
    offsets: Sequence[int | Expr] | _ir_core.MakeTuple,
    *,
    atomic: int = 0,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.remote_store(src, target, peer, offsets)`` Call.

    Tensor-level twin of :func:`pypto.ir.op.distributed.tile_ops.remote_store`:
    same four arguments, same semantics, one IR level up.
    ``ConvertTensorToTileOps`` lowers it 1:1 to ``pld.tile.remote_store`` (and
    auto-bridges a still-GM ``src`` with a ``tile.load``), so a tensor-level
    ``@pl.jit`` kernel can push a computed value cross-rank without first
    round-tripping it through global memory.

    Args:
        src: Local :class:`ir.Expr` with 2-D :class:`ir.TensorType` (dtype must
            match ``target.dtype``). The verifier rejects a
            :class:`ir.DistributedTensorType` — a window-to-window transfer is
            :func:`put`'s GM-to-GM job.
        target: A :class:`ir.Expr` with type :class:`ir.DistributedTensorType`
            (the verifier rejects plain :class:`ir.TensorType`).
        peer: Scalar peer rank index (:class:`ir.Expr` of :class:`ir.ScalarType`).
        offsets: Per-dimension offsets into ``target``'s coordinate space —
            sequence of ints/:class:`ir.Expr`, or an existing :class:`ir.MakeTuple`.
        atomic: ``AtomicType`` underlying int — 0 (``kNone``, plain overwrite)
            or 1 (``kAdd``, atomic-add into the peer's region). Omitted from the
            kwargs entirely when 0.
        span: Optional source span (auto-captured if absent).

    Returns:
        :class:`ir.Call` with :class:`ir.UnknownType` (side-effect only).
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    offsets_tuple = _to_make_tuple(offsets, actual_span)
    return _ir_core.create_op_call(
        "pld.tensor.remote_store",
        [src, target, peer_expr, offsets_tuple],
        {"atomic": int(atomic)} if atomic else {},
        actual_span,
    )


def put(  # noqa: PLR0913
    dst: Expr,
    peer: int | Expr,
    src: Expr,
    atomic: AtomicType = AtomicType.None_,
    *,
    dst_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    src_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    chunk_rows: int = 0,
    chunk_cols: int = 0,
    pipeline: bool = False,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.put(dst, peer, src)`` Call.

    Cross-rank put: synchronously write the local window-bound DistributedTensor
    ``src`` into ``peer``'s slice of the window-bound DistributedTensor ``dst``.
    ``atomic`` (:class:`ir.AtomicType`) selects plain-store vs atomic-add and is
    packed as an ``int`` attr; ``Add`` requires an fp32/bf16/fp16/int32/int16/int8
    destination (the hardware atomic-add dtypes), and a bf16 destination is
    Ascend910-only (checked by the ``AtomicAddDtypeValid`` verifier).
    Side-effect only — the result is an
    ``UnknownType`` Call. The verifier requires ``dst`` to be a
    :class:`ir.DistributedTensorType`; ``src`` may be either that or a plain
    :class:`ir.TensorType` (TPUT only needs a readable local GM region). With
    no offsets/shape this writes the full source slice
    into the full destination slice. When offsets and shape are provided it
    writes ``src[src_offsets:src_offsets+shape]`` into the peer rank's
    ``dst[dst_offsets:dst_offsets+shape]``.

    ``chunk_rows`` / ``chunk_cols`` (``0`` = full) size the VEC staging tile that
    ``ConvertTensorToTileOps`` allocates to a sub-tile of the flattened transfer
    ``[rows, cols]`` extent (``rows`` = product of leading dims, ``cols`` =
    innermost dim); pto-isa TPUT then auto-chunks the full transfer through it.
    Packed as ``int`` attrs only when non-zero.

    ``pipeline`` requests ping-pong double-buffering: ``ConvertTensorToTileOps``
    then allocates *two* staging tiles and threads both into ``pld.tile.put``.
    Packed as the ``pipeline`` bool attr (``True``) only when True. The C++ deducer
    requires both ``chunk_rows`` and ``chunk_cols`` to be set when ``pipeline``.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    args: list[Expr] = [dst, peer_expr, src]
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tensor.put dst_offsets, src_offsets, and shape must be provided together")
    if has_region:
        assert dst_offsets is not None
        assert src_offsets is not None
        assert shape is not None
        args.extend(
            [
                _to_make_tuple(dst_offsets, actual_span),
                _to_make_tuple(src_offsets, actual_span),
                _to_make_tuple(shape, actual_span),
            ]
        )
    attrs: dict[str, int | bool] = {"atomic": int(atomic)}
    if chunk_rows:
        attrs["chunk_rows"] = int(chunk_rows)
    if chunk_cols:
        attrs["chunk_cols"] = int(chunk_cols)
    if pipeline:
        attrs["pipeline"] = True
    return _ir_core.create_op_call("pld.tensor.put", args, attrs, actual_span)


def get(
    dst: Expr,
    peer: int | Expr,
    src: Expr,
    *,
    dst_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    src_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    chunk_rows: int = 0,
    chunk_cols: int = 0,
    pipeline: bool = False,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.get(dst, peer, src)`` Call.

    Cross-rank get: synchronously read ``peer``'s slice of the window-bound
    DistributedTensor ``src`` into the local window-bound DistributedTensor
    ``dst``. Side-effect only - the result is an ``UnknownType`` Call. PTO
    emission consumes the explicit VEC staging tile produced by
    ``ConvertTensorToTileOps`` as ``tile.create`` + ``pld.tile.get``, matching
    ``pld.tensor.put``. With no offsets/shape this reads the full peer source
    slice into the full local destination slice. When offsets and shape are
    provided it reads
    ``src[src_offsets:src_offsets+shape]`` from the peer rank into local
    ``dst[dst_offsets:dst_offsets+shape]``.

    ``chunk_rows`` / ``chunk_cols`` (``0`` = full) size the VEC staging tile to a
    sub-tile of the flattened transfer ``[rows, cols]`` extent so pto-isa TGET
    auto-chunks the full transfer through it. Packed as ``int`` attrs only when
    non-zero.

    ``pipeline`` requests ping-pong double-buffering: ``ConvertTensorToTileOps``
    then allocates *two* staging tiles and threads both into ``pld.tile.get``.
    Packed as the ``pipeline`` bool attr (``True``) only when True. The C++ deducer
    requires both ``chunk_rows`` and ``chunk_cols`` to be set when ``pipeline``.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    args: list[Expr] = [dst, peer_expr, src]
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tensor.get dst_offsets, src_offsets, and shape must be provided together")
    if has_region:
        assert dst_offsets is not None
        assert src_offsets is not None
        assert shape is not None
        args.extend(
            [
                _to_make_tuple(dst_offsets, actual_span),
                _to_make_tuple(src_offsets, actual_span),
                _to_make_tuple(shape, actual_span),
            ]
        )
    attrs: dict[str, int | bool] = {}
    if chunk_rows:
        attrs["chunk_rows"] = int(chunk_rows)
    if chunk_cols:
        attrs["chunk_cols"] = int(chunk_cols)
    if pipeline:
        attrs["pipeline"] = True
    return _ir_core.create_op_call("pld.tensor.get", args, attrs, actual_span)


def _normalize_async_engine(engine: object, op_name: str) -> int:
    """Validate the enum before conversion can erase an invalid input's type."""
    if not isinstance(engine, CommEngine):
        raise TypeError(f"{op_name} engine must be CommEngine.URMA, got {engine!r} ({type(engine).__name__})")
    return int(engine)


def put_async(
    dst: Expr,
    peer: int | Expr,
    src: Expr,
    dst_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    src_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    *,
    engine: CommEngine = CommEngine.URMA,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.put_async(dst, peer, src)`` Call.

    Asynchronous cross-rank write: issue a URMA transfer of the local ``src``
    into the ``peer`` rank's slice of ``dst``. The call returns ``dst`` (the
    result aliases argument 0); returning does **not** mean the transfer has
    completed. Completion is owned by the enclosing task and carried by the
    producer ``InOut`` -> consumer ``In`` dependency.

    ``dst`` is a window-bound DistributedTensor; local ``src`` may be a
    plain Tensor or a DistributedTensor from another communication domain.

    ``engine`` is a compile-time kwarg; V1 accepts :attr:`CommEngine.URMA` only
    and rejects any other engine. With no offsets/shape this transfers the full
    local ``src`` into the full peer ``dst`` slice. Supplying ``dst_offsets``,
    ``src_offsets`` and ``shape`` narrows the transfer to matching subregions;
    all three must be provided together. After any leading singleton transfer
    dimensions, every dimension after the first non-singleton must be full,
    so the region is one contiguous flattened GM range. A constant ``peer``
    must be non-negative; ``engine`` must be a :class:`CommEngine` member.
    """
    engine_value = _normalize_async_engine(engine, "pld.tensor.put_async")
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    args: list[Expr] = [dst, peer_expr, src]
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tensor.put_async dst_offsets, src_offsets, and shape must be provided together")
    if has_region:
        assert dst_offsets is not None
        assert src_offsets is not None
        assert shape is not None
        args.extend(
            [
                _to_make_tuple(dst_offsets, actual_span),
                _to_make_tuple(src_offsets, actual_span),
                _to_make_tuple(shape, actual_span),
            ]
        )
    return _ir_core.create_op_call("pld.tensor.put_async", args, {"engine": engine_value}, actual_span)


def _async_submission_controls(
    op_name: str,
    cqe_policy: UrmaCqePolicy | None,
    submit_mode: AsyncSubmitMode | None,
    batch_size: int | None,
) -> dict[str, int]:
    """Validate and encode the per-submission URMA CQE/submission controls."""
    controls: dict[str, int] = {}
    if cqe_policy is not None:
        controls["cqe_policy"] = int(_check_enum(cqe_policy, UrmaCqePolicy, "cqe_policy", op_name))
    if submit_mode is not None:
        controls["submit_mode"] = int(_check_enum(submit_mode, AsyncSubmitMode, "submit_mode", op_name))
    if batch_size is not None:
        if type(batch_size) is not int or not 0 <= batch_size < (1 << 31):
            raise ValueError("batch_size must be an integer in [0, INT32_MAX]")
        controls["batch_size"] = batch_size
    return controls


def put_async_event(
    dst: Expr,
    peer: int | Expr,
    src: Expr,
    session: Expr,
    *,
    cqe_policy: UrmaCqePolicy | None = None,
    submit_mode: AsyncSubmitMode | None = None,
    batch_size: int | None = None,
    span: Span | None = None,
) -> Call:
    """Submit a single-peer PUT from a dense local GM view to a remote window.

    With URMA, src may be ordinary GM or a readable window in any domain. RDMA
    requires both endpoints to be registered DistributedTensor windows in the
    same RDMA-only DEVICE domain. Build the session from the destination context.

    Args:
        dst: Window-bound destination on the remote rank.
        peer: Rank receiving the transfer.
        src: Local GM source with the same shape and dtype as dst.
        session: AIV-local URMA (A5) or RDMA (A3) session created by pld.system.make_session.
        cqe_policy: URMA-only native CQE policy. A NoCqe event must be left unconsumed.
        submit_mode: URMA-only queue publication policy. Wait does not publish deferred work.
        batch_size: URMA-only threshold in [0, 2**31 - 1]. Deferred submission requires a positive value.
        span: Source location for the call. Captured from the caller when omitted.

    Returns:
        A tuple-valued call returning the destination alias and completion event.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    args = [dst, peer_expr, src, session]
    controls = _async_submission_controls("pld.tensor.put_async_event", cqe_policy, submit_mode, batch_size)
    return _ir_core.create_op_call("pld.tensor.put_async_event", args, controls, actual_span)


def get_async_event(
    dst: Expr,
    peer: int | Expr,
    src: Expr,
    session: Expr,
    *,
    cqe_policy: UrmaCqePolicy | None = None,
    submit_mode: AsyncSubmitMode | None = None,
    batch_size: int | None = None,
    span: Span | None = None,
) -> Call:
    """Submit a single-peer GET from a remote window into a dense local GM view.

    With URMA, dst may be ordinary device memory or a window in any communication
    domain. RDMA requires both endpoints to be registered DistributedTensor windows
    in the same RDMA-only DEVICE domain.
    The full src range must lie in the peer's registered memory region for this session.

    Args:
        dst: Local GM destination with the same shape and dtype as src.
        peer: Rank supplying the data.
        src: Window-bound source on the remote rank.
        session: AIV-local URMA (A5) or RDMA (A3) session created by pld.system.make_session.
        cqe_policy: URMA-only native CQE policy. A NoCqe event must be left unconsumed.
        submit_mode: URMA-only queue publication policy. Wait does not publish deferred work.
        batch_size: URMA-only threshold in [0, 2**31 - 1]. Deferred submission requires a positive value.
        span: Source location for the call. Captured from the caller when omitted.

    Returns:
        A tuple-valued call returning the destination alias and completion event.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    args = [dst, peer_expr, src, session]
    controls = _async_submission_controls("pld.tensor.get_async_event", cqe_policy, submit_mode, batch_size)
    return _ir_core.create_op_call("pld.tensor.get_async_event", args, controls, actual_span)


def get_async(
    dst: Expr,
    peer: int | Expr,
    src: Expr,
    dst_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    src_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    *,
    engine: CommEngine = CommEngine.URMA,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.get_async(dst, peer, src)`` Call.

    Asynchronous cross-rank read: issue a URMA transfer of the ``peer`` rank's
    slice of ``src`` into the local ``dst``. The call returns ``dst`` (the
    result aliases argument 0); returning does **not** mean the data has
    arrived. Completion is owned by the enclosing task and carried by the
    producer ``InOut`` -> consumer ``In`` dependency.

    ``src`` is a window-bound DistributedTensor; local ``dst`` may be a
    plain Tensor or a DistributedTensor from another communication domain.

    ``engine`` is a compile-time kwarg; V1 accepts :attr:`CommEngine.URMA` only
    and rejects any other engine. With no offsets/shape this reads the full
    peer ``src`` slice into the full local ``dst``. Supplying ``dst_offsets``,
    ``src_offsets`` and ``shape`` narrows the transfer to matching subregions;
    all three must be provided together. After any leading singleton transfer
    dimensions, every dimension after the first non-singleton must be full,
    so the region is one contiguous flattened GM range. A constant ``peer``
    must be non-negative; ``engine`` must be a :class:`CommEngine` member.
    """
    engine_value = _normalize_async_engine(engine, "pld.tensor.get_async")
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    args: list[Expr] = [dst, peer_expr, src]
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tensor.get_async dst_offsets, src_offsets, and shape must be provided together")
    if has_region:
        assert dst_offsets is not None
        assert src_offsets is not None
        assert shape is not None
        args.extend(
            [
                _to_make_tuple(dst_offsets, actual_span),
                _to_make_tuple(src_offsets, actual_span),
                _to_make_tuple(shape, actual_span),
            ]
        )
    return _ir_core.create_op_call("pld.tensor.get_async", args, {"engine": engine_value}, actual_span)


@overload
def allreduce(
    target: Expr,
    *,
    op: ReduceOp = ReduceOp.Sum,
    mode: str = "mesh",
    core_num: int = 1,
    span: Span | None = None,
) -> Call: ...


@overload
def allreduce(
    target: Expr,
    signal: Expr,
    op: ReduceOp = ReduceOp.Sum,
    *,
    mode: str = "mesh",
    core_num: int | Expr = 1,
    span: Span | None = None,
) -> Call: ...


def allreduce(
    target: Expr,
    signal: Expr | object = _ALLREDUCE_SIGNAL_MISSING,
    op: ReduceOp = ReduceOp.Sum,
    *,
    mode: str = "mesh",
    core_num: object = 1,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.allreduce(target[, signal])`` Call.

    Each rank's ``target`` window receives the reduced value in place.
    CHIP and InCore require an explicit INT32 signal window. HOST mesh may
    omit it, including in loops, because SynthesizeAllReduceSignals hoists
    a shared signal outside the loop. The kernel clears its signal credits
    after each call so ordered calls can reuse the same window. ``op``
    (:class:`ir.ReduceOp`) selects the reduction operator, defaults to
    ``ReduceOp.Sum``, and is packed as an ``int`` attr. ``mode`` selects the
    lowering algorithm: ``"mesh"`` (direct exchange, O(P) windows) or
    ``"ring"`` (chunked reduce-scatter + allgather, O(1) windows). The result
    type is ``target``'s :class:`ir.DistributedTensorType` (the rebind target —
    same semantics as :func:`pl.store`).

    Explicit-signal InCore allreduce is expanded by LowerCompositeOps into a
    ready barrier followed by UB-sized remote-load/accumulate chunks, each with
    a monotonic AtomicAdd/wait before store (mesh), or the 2(P−1)-step
    reduce-scatter + allgather ring schedule (ring). LowerL2TensorCollectives
    turns CHIP mesh and ring calls into one AIV task per call with
    ``core_num`` blocks per rank. HOST and CHIP ring require FP32 Sum and an INT32
    ``[2*(P-1)+1, P*S]`` signal for ``2 <= P <= 16`` ranks and ``S >= core_num``.
    CHIP requires a static ring signal shape and accepts an INT16 scalar for
    ``core_num``. This is a third SSA operand so passes can track its uses.
    Python integers retain the static ``core_num`` keyword representation.
    Host-level allreduce is lowered by LowerHostTensorCollectives after signal
    synthesis and comm-domain materialization. Any symbolic target or
    partial-valid extent that survives lowering must be runtime-bound by a
    kernel scalar, loop variable, or physical tensor-shape parameter; a
    type-metadata-only symbol is rejected during PTO codegen. A fully dynamic
    physical target dimension is bound from that tensor parameter.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    if signal is _ALLREDUCE_SIGNAL_MISSING:
        args = [target]
    elif signal is None:
        raise TypeError(
            "pld.tensor.allreduce signal cannot be None; omit the signal argument for host synthesis"
        )
    elif isinstance(signal, Expr):
        args = [target, signal]
    else:
        raise TypeError(f"pld.tensor.allreduce signal must be an Expr, got {type(signal).__name__}")
    if isinstance(core_num, Expr):
        if len(args) != 2:
            raise ValueError("pld.tensor.allreduce with a runtime core_num requires an explicit CHIP signal")
        return _ir_core.create_op_call(
            "pld.tensor.allreduce", [*args, core_num], {"op": int(op), "mode": mode}, actual_span
        )
    if not isinstance(core_num, int) or isinstance(core_num, bool):
        raise TypeError(
            "pld.tensor.allreduce core_num must be a positive compile-time int or a CHIP INT16 scalar, "
            f"got {type(core_num).__name__}"
        )
    if core_num <= 0:
        raise ValueError(f"pld.tensor.allreduce core_num must be positive, got {core_num}")
    return _ir_core.create_op_call(
        "pld.tensor.allreduce",
        args,
        {"op": int(op), "mode": mode, "core_num": core_num},
        actual_span,
    )


def barrier(
    signal: Expr,
    *,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.barrier(signal)`` Call.

    Cross-rank barrier: blocks until all ranks in the comm group have
    reached the barrier. ``signal`` is a window-bound INT32 matrix used
    as the cross-rank synchronisation. The result type is ``signal``'s
    :class:`ir.DistributedTensorType` (the rebind target — same semantics
    as :func:`allreduce`).

    LowerCompositeOps expands this into a notify-all / wait-all sequence;
    this Call never survives past that pass.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("pld.tensor.barrier", [signal], {}, actual_span)


def broadcast(
    target: Expr,
    signal: Expr,
    root: int,
    *,
    core_num: int = 1,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.broadcast(target, signal, root=..., core_num=...)`` Call.

    Broadcast: replicate root rank's data to every rank in the comm group.
    ``root`` is a static int selecting the source rank.  ``core_num`` is the
    number of AIV blocks used by a HOST builtin broadcast (the HOST multi-core
    path, mirroring allreduce); InCore calls must keep this at 1. The result
    type is ``target``'s :class:`ir.DistributedTensorType`
    (in-place rebind).

    LowerCompositeOps expands this into notify-all / wait-all + tile.create +
    pld.tile.get; this Call never survives past that pass.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call(
        "pld.tensor.broadcast", [target, signal], {"root": root, "core_num": core_num}, actual_span
    )


def _allgather_engine_kwargs(engine: object) -> dict[str, int]:
    if not isinstance(engine, CommEngine):
        raise TypeError(f"pld.tensor.allgather engine must be a CommEngine, got {engine!r}")
    # Keep the original no-kwarg IR for the default lowering.
    return {"engine": int(engine)} if engine != CommEngine.Default else {}


def allgather(
    local_data: Expr,
    target: Expr,
    signal: Expr,
    *,
    engine: CommEngine = CommEngine.Default,
    core_num: int = 1,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.allgather(input, target, signal)`` Call.

    All engines require three operands:
      arg[0] = local_data — this rank's single chunk, Tensor [1, SIZE]
                            (InCore) or [1, SIZE] staging window (HOST)
      arg[1] = target     — DistributedTensor [NR, SIZE] result window
      arg[2] = signal     — required INT32 DistributedTensor window

    **InCore composite:** each rank pushes its chunk into every peer's
    ``target`` row ``my_rank`` via ``pld.tile.put``, then notify/wait barrier;
    ``target`` becomes the gathered [NR, SIZE] result (window-as-result).
    Lowered by LowerCompositeOps into a push decomposition.

    **HOST builtin:** distinct input/target windows; lowered to
    ``builtin.tensor.allgather`` per chip (in-kernel TPUT push + barrier).
    ``core_num`` is the number of AIV blocks used by a HOST builtin
    allgather (the HOST multi-core path, mirroring broadcast / reduce_scatter but
    with per-destination-slice partition); InCore calls must keep this
    at 1.

    Ascend950 CHIP BF16 allgather supports ``CCU_SCHED`` for direct peer HBM writes
    and ``CCU_MS`` for CCU MS staging, for 2..64 ranks.

    Args:
        engine: ``CommEngine.Default``, ``CommEngine.CCU_SCHED`` or ``CommEngine.CCU_MS``.
        core_num: HOST builtin AIV block count (default 1).
        local_data: This rank's single chunk — Tensor [1, SIZE] (InCore) or
            [1, SIZE] DistributedTensor staging window (HOST).
        target: DistributedTensor [NR, SIZE] result window (window-as-result).
        signal: INT32 barrier window for the default engine. CCU requires a
            [NR, 1] window in its domain for task ordering.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    kwargs = _allgather_engine_kwargs(engine)
    if int(core_num) != 1:
        kwargs["core_num"] = int(core_num)
    return _ir_core.create_op_call("pld.tensor.allgather", [local_data, target, signal], kwargs, actual_span)


def reduce_scatter(
    target: Expr,
    signal: Expr,
    op: ReduceOp,
    *,
    core_num: int = 1,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.reduce_scatter(target, signal, op=..., core_num=...)`` Call.

    Reduce-scatter: element-wise reduce chunks across all ranks, scatter
    one reduced chunk per rank.  ``op`` (:class:`ir.ReduceOp`) selects the
    reduction operator — Sum, Max, Min, or Prod on the InCore rail; the
    HOST builtin rail lowers Sum only.  ``core_num`` is the number of AIV
    blocks used by a HOST builtin reduce_scatter (the HOST multi-core path,
    mirroring allreduce); InCore calls must keep this at 1. Result type is
    ``target``'s :class:`ir.DistributedTensorType` (in-place
    rebind).

    LowerCompositeOps expands this into a 5-phase decomposition matching
    allreduce; this Call never survives past that pass.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call(
        "pld.tensor.reduce_scatter",
        [target, signal],
        {"op": int(op), "core_num": core_num},
        actual_span,
    )


def all_to_all(
    input: Expr,
    target: Expr,
    signal: Expr,
    *,
    core_num: int = 1,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.all_to_all(...)`` Call.

    3-arg push-based InCore composite: Tensor [NR, SIZE] input, DistributedTensor
    [NR, SIZE] target (window-as-result), INT32 barrier signal.  Lowered by
    LowerCompositeOps into a 2-phase push decomposition (push via
    ``pld.tensor.put`` / TPUT → barrier → return target).

    ``core_num`` is the number of AIV blocks used by a HOST builtin all_to_all
    (mirroring broadcast / reduce_scatter with
    per-destination-slice partition); InCore calls must keep this at 1.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    _args: list[Expr] = [input, target, signal]
    kwargs: dict[str, int] = {"core_num": int(core_num)} if int(core_num) != 1 else {}
    return _ir_core.create_op_call("pld.tensor.all_to_all", _args, kwargs, actual_span)


def all_to_all_v(
    input: Expr,
    target: Expr,
    signal: Expr,
    send_counts: Expr,
    recv_counts: Expr,
    core_num: int | Expr = 1,
    *,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tensor.all_to_all_v(...)`` Call.

    5-arg window-as-result intrinsic: 2D Tensor or DistributedTensor
    [NR*MAX_RECV, SIZE] input, DistributedTensor [NR*MAX_RECV, SIZE] target
    (staging window / result), INT32 barrier signal [NR, S] with one row per rank in the
    target communication domain and at least one column per launched block, INT32
    ``send_counts`` [NR] / [NR, 1] holding the number of rows to send to each
    destination, and window-bound INT32 ``recv_counts`` [NR, 1] that receives
    per-source valid-row counts after the barrier. The hand-written builtin
    kernel pulls ONE scalar word per peer from that peer's own ``send_counts``
    window (non-cacheable read; no bulk transfer, so the ``[NR]`` INT32 vector
    is all the buffer needs) and clamps the value reader-side; the builtin
    exchange is gated by a two-round credit barrier (Barrier A before the pull,
    Barrier B before return). The InCore composite rail atomically resets local
    counts and announces readiness to all peers, then waits for each non-self
    destination before publishing a positive clamped count with AtomicAdd and
    pushing payload. Zero-row counts remain zero from the receiver reset,
    without a publication or transfer. A completion barrier precedes return.
    Each push transfers exactly ``clamp(send_counts[dest], 0, MAX_RECV)`` rows —
    the transfer extent is the runtime ``[rows, SIZE]``, so padding never crosses the
    wire; the caller reads back from the window with ``pl.load``, using
    ``recv_counts[src, 0]`` to know how many rows arrived.

    ``send_counts`` is read at runtime, so the counts may be data-dependent.
    The clamp is two-sided against the per-peer capacity ``MAX_RECV =
    target.shape[0] // NR``: a count above it is capped, and a **negative**
    count is floored at ``0`` — so a negative ``send_counts[dest]`` leaves
    ``recv_counts = 0`` rather than the negative value. The barrier signal is
    credit-based (zero-initialise once and do not reset it) and reusable across
    sequential calls. InCore calls support rank-uniform ``for``/``while`` loops;
    HOST orchestrators reject such loops because loop-carried comm-domain window
    lifetime management is not modeled.

    .. warning::

       Rows past the transfer extent are never written, and window memory is not
       guaranteed zeroed — those bytes are *uninitialised* and may decode as
       **NaN or Inf**. Trim to ``recv_counts`` **before** computing over the
       dense ``[NR*MAX_RECV, SIZE]`` block, or NaN propagates into valid rows.

    ``core_num`` is the requested AIV block *limit* ``L`` for the managed
    CHIP/L2 or HOST rail (``LowerL2TensorCollectives`` /
    ``LowerHostTensorCollectives``) — a maximum, not a promise: the admitted
    block count ``B`` is computed at the entry (``CalAllToAllVBlocks``) and may
    be less than ``L``. For each exchange, all participating ranks must pass the
    same positive value of ``L``. Accepts a compile-time positive ``int`` or a genuine
    ``Scalar[INDEX]`` ``Expr`` — a dynamic value is type-checked here but not
    evaluated at compile time; its validity — including positivity — is the
    caller's responsibility, and only compile-time values are diagnosed here.
    A recorded Graph keys its launch on the width derived from the boundary inputs.
    Ordinary CHIP orchestration skips a non-positive dynamic width; the HOST entry
    validates it at runtime. The InCore composite rail requires a
    compile-time ``core_num == 1`` and is rejected otherwise by
    ``LowerCompositeOps``.
    """
    if isinstance(core_num, bool):
        raise TypeError("pld.tensor.all_to_all_v core_num must be a positive int, got bool")
    if isinstance(core_num, int) and core_num <= 0:
        raise ValueError(f"pld.tensor.all_to_all_v core_num must be positive, got {core_num}")

    actual_span = _get_span_or_capture(span, frame_offset=1)
    core_num_expr = _normalize_expr(core_num, actual_span)
    _args: list[Expr] = [input, target, signal, send_counts, recv_counts, core_num_expr]
    return _ir_core.create_op_call("pld.tensor.all_to_all_v", _args, {}, actual_span)


def indexed_all_to_all_v(
    input: Expr,
    target: Expr,
    signal: Expr,
    send_counts: Expr,
    recv_counts: Expr,
    index: Expr,
    core_num: int | Expr = 1,
    *,
    span: Span | None = None,
) -> Call:
    """Build an A5 URMA indexed row exchange for L2 orchestration."""
    if isinstance(core_num, bool):
        raise TypeError("indexed_all_to_all_v core_num must be a positive int, got bool")
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call(
        "pld.tensor.indexed_all_to_all_v",
        [input, target, signal, send_counts, recv_counts, index, _normalize_expr(core_num, actual_span)],
        {},
        actual_span,
    )


__all__ = [
    "all_to_all",
    "all_to_all_v",
    "indexed_all_to_all_v",
    "alloc_window_buffer",
    "allgather",
    "allreduce",
    "barrier",
    "broadcast",
    "get",
    "get_async",
    "get_async_event",
    "put",
    "put_async",
    "put_async_event",
    "remote_store",
    "reduce_scatter",
    "window",
]
