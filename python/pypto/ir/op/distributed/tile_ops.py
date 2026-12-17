# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""IR builders for ``pld.tile.*`` distributed tile ops.

The IR op signature is positional (matching ``tile.load``); the DSL wrapper
accepts the same positional-or-keyword form so printed IR round-trips.
"""

from collections.abc import Sequence

from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir_core
from pypto.pypto_core.ir import AsyncSubmitMode, AtomicType, CachePolicy, Call, Expr, Span, UrmaCqePolicy

from ...utils import _get_span_or_capture, _normalize_expr, _to_make_tuple
from ..system_ops import _check_enum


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


def put_async(
    dst: Expr,
    peer: int | Expr,
    src: Expr,
    session: Expr,
    _scratch: Expr | None = None,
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
    if _scratch is not None:
        args.append(_scratch)
    controls = _async_submission_controls("pld.tile.put_async", cqe_policy, submit_mode, batch_size)
    return _ir_core.create_op_call("pld.tile.put_async", args, controls, actual_span)


def get_async(
    dst: Expr,
    peer: int | Expr,
    src: Expr,
    session: Expr,
    _scratch: Expr | None = None,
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
    if _scratch is not None:
        args.append(_scratch)
    controls = _async_submission_controls("pld.tile.get_async", cqe_policy, submit_mode, batch_size)
    return _ir_core.create_op_call("pld.tile.get_async", args, controls, actual_span)


def remote_load(
    target: Expr,
    peer: Expr,
    offsets: Sequence[int | Expr] | _ir_core.MakeTuple,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple,
    valid_shape: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    *,
    cache: CachePolicy | int | None = None,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tile.remote_load(target, peer, offsets, shape[, valid_shape])`` Call.

    Args:
        target: A :class:`ir.Expr` with type :class:`ir.DistributedTensorType`
            (the verifier rejects plain :class:`ir.TensorType`).
        peer: Scalar peer rank index (:class:`ir.Expr` of :class:`ir.ScalarType`).
        offsets: Per-dimension offsets into ``target``'s coordinate space —
            sequence of ints/:class:`ir.Expr`, or an existing :class:`ir.MakeTuple`.
        shape: Per-dimension tile shape — same shape conventions as ``offsets``.
        valid_shape: Optional valid extent inside the physical ``shape``. Use a
            smaller final dimension for a fixed-width ragged tail. Every
            symbolic source or requested valid extent that survives inference
            must be runtime-bound by a kernel scalar, loop variable, or physical
            tensor-shape parameter; a type-metadata-only symbol is rejected
            during PTO codegen.
        cache: Optional GM load cache policy. A5 supports `CachePolicy.NOT_ALLOC_KEEP`
            for streaming a peer window without allocating L2 cache lines.
        span: Optional source span (auto-captured if absent).

    Returns:
        :class:`ir.Call` with result type :class:`ir.TileType` (shape =
        ``shape``, dtype = ``target.dtype``).
    """
    return _build_remote_load(target, peer, offsets, shape, valid_shape, cache=cache, span=span)


def _remote_load_with_physical_tail_padding(
    target: Expr,
    peer: Expr,
    offsets: Sequence[int | Expr] | _ir_core.MakeTuple,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple,
    valid_shape: Sequence[int | Expr] | _ir_core.MakeTuple,
    *,
    span: Span | None = None,
) -> Call:
    """Build the lowering-only FP16 remote-load tail variant."""
    return _build_remote_load(
        target,
        peer,
        offsets,
        shape,
        valid_shape,
        allow_physical_tail_padding=True,
        span=span,
    )


def _build_remote_load(
    target: Expr,
    peer: Expr,
    offsets: Sequence[int | Expr] | _ir_core.MakeTuple,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple,
    valid_shape: Sequence[int | Expr] | _ir_core.MakeTuple | None,
    *,
    allow_physical_tail_padding: bool = False,
    cache: CachePolicy | int | None = None,
    span: Span | None = None,
) -> Call:
    """Build a public or lowering-only remote-load call."""
    actual_span = _get_span_or_capture(span, frame_offset=2)
    offsets_tuple = _to_make_tuple(offsets, actual_span)
    shape_tuple = _to_make_tuple(shape, actual_span)
    args: list[Expr] = [target, peer, offsets_tuple, shape_tuple]
    if valid_shape is not None:
        args.append(_to_make_tuple(valid_shape, actual_span))
    kwargs: dict[str, bool | int] = {}
    if cache is not None:
        kwargs["cache"] = int(cache)
    if allow_physical_tail_padding:
        kwargs["allow_physical_tail_padding"] = True
    return _ir_core.create_op_call(
        "pld.tile.remote_load",
        args,
        kwargs,
        actual_span,
    )


def remote_store(
    src_tile: Expr,
    target: Expr,
    peer: int | Expr,
    offsets: Sequence[int | Expr] | _ir_core.MakeTuple,
    *,
    atomic: int = 0,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tile.remote_store(src_tile, target, peer, offsets)`` Call.

    Args:
        src_tile: Local :class:`ir.Expr` with 2-D :class:`ir.TileType` (dtype
            must match ``target.dtype``).
        target: A :class:`ir.Expr` with type :class:`ir.DistributedTensorType`
            (the verifier rejects plain :class:`ir.TensorType`).
        peer: Scalar peer rank index (:class:`ir.Expr` of :class:`ir.ScalarType`).
        offsets: Per-dimension offsets into ``target``'s coordinate space —
            sequence of ints/:class:`ir.Expr`, or an existing :class:`ir.MakeTuple`.
        atomic: ``AtomicType`` underlying int — 0 (``kNone``, plain overwrite)
            or 1 (``kAdd``, atomic-add into the peer's region). The kwarg is
            omitted entirely when 0 so non-atomic stores print unchanged,
            mirroring :func:`pypto.ir.op.tile_ops.store`.
        span: Optional source span (auto-captured if absent).

    Returns:
        :class:`ir.Call` with :class:`ir.UnknownType` (side-effect only).
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    offsets_tuple = _to_make_tuple(offsets, actual_span)
    return _ir_core.create_op_call(
        "pld.tile.remote_store",
        [src_tile, target, peer_expr, offsets_tuple],
        {"atomic": int(atomic)} if atomic else {},
        actual_span,
    )


def put(
    dst: Expr,
    peer: int | Expr,
    src: Expr,
    stage: Expr,
    atomic: AtomicType = AtomicType.None_,
    *,
    stage2: Expr | None = None,
    dst_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    src_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tile.put(dst, peer, src, stage[, stage2])`` Call (post-conversion form).

    ``stage2`` is the optional second VEC staging tile; when supplied, codegen
    emits the ping-pong (double-buffered) TPUT form. It must have the same shape
    and dtype as ``stage``.

    ``atomic=Add`` requires an fp32/bf16/fp16/int32/int16/int8 destination (the
    hardware atomic-add dtypes); a bf16 destination is Ascend910-only, checked
    by the ``AtomicAddDtypeValid`` verifier.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tile.put dst_offsets, src_offsets, and shape must be provided together")
    args = [dst, peer_expr, src, stage]
    if stage2 is not None:
        args.append(stage2)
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
    return _ir_core.create_op_call("pld.tile.put", args, {"atomic": int(atomic)}, actual_span)


def get(
    dst: Expr,
    peer: int | Expr,
    src: Expr,
    stage: Expr,
    *,
    stage2: Expr | None = None,
    dst_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    src_offsets: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    shape: Sequence[int | Expr] | _ir_core.MakeTuple | None = None,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.tile.get(dst, peer, src, stage[, stage2])`` Call (post-conversion form).

    ``stage2`` is the optional second VEC staging tile; when supplied, codegen
    emits the ping-pong (double-buffered) TGET form. It must have the same shape
    and dtype as ``stage``.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tile.get dst_offsets, src_offsets, and shape must be provided together")
    args = [dst, peer_expr, src, stage]
    if stage2 is not None:
        args.append(stage2)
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
    return _ir_core.create_op_call("pld.tile.get", args, {}, actual_span)


__all__ = [
    "get",
    "get_async",
    "put_async",
    "remote_load",
    "remote_store",
    "put",
    "_remote_load_with_physical_tail_padding",
]
