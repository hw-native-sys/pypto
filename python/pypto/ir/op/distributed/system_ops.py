# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""IR builders for distributed system-level ops (``pld.system.world_size``,
``pld.system.get_comm_ctx``, ``pld.system.rank`` / ``pld.system.nranks``,
``pld.system.notify`` / ``pld.system.wait`` / ``pld.system.defer_wait``).

Mirror of :mod:`pypto.ir.op.system_ops` for the distributed namespace —
exposes the registered C++ ops as Python builders. The DSL layer in
:mod:`pypto.language.distributed.op.system_ops` wraps these for the
``pld.system.*`` surface and re-exports the short form via
``pld.<op>`` unified dispatch.
"""

from collections.abc import Sequence

from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir_core
from pypto.pypto_core.ir import (
    AsyncSubmitMode,
    Call,
    CommEngine,
    Expr,
    NotifyOp,
    Span,
    UrmaCqePolicy,
    WaitCmp,
)

from ...utils import _get_span_or_capture, _normalize_expr, _to_make_tuple
from ..system_ops import _check_enum


def make_session(
    comm_ctx: Expr,
    scratch: Expr | None = None,
    *,
    engine: CommEngine = CommEngine.URMA,
    span: Span | None = None,
) -> Call:
    """Create an AIV-local communication session that PUT and GET can reuse across peers.

    Args:
        comm_ctx: Communication context identifying the workspace.
        engine: URMA on A5, or RDMA on A3.
        scratch: Optional UINT8 Vec tile of shape [1, 512] for RDMA. Pass the direct result of
            ``tile.create`` or omit it to let the compiler allocate one per session. Omit for URMA.
        span: Source location for the call. Captured from the caller when omitted.

    Returns:
        A call returning an AsyncSessionType handle.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    engine_value = _check_enum(
        engine, CommEngine, "engine", "pld.system.make_session", allowed=(CommEngine.URMA, CommEngine.RDMA)
    )
    return _ir_core.create_op_call(
        "pld.system.make_session",
        [comm_ctx] if scratch is None else [comm_ctx, scratch],
        {"engine": int(engine_value)},
        actual_span,
    )


def _async_submission_controls(
    op_name: str,
    cqe_policy: UrmaCqePolicy | None,
    submit_mode: AsyncSubmitMode | None,
    batch_size: int | None,
) -> dict[str, int]:
    """Validate and encode the URMA CQE/submission controls."""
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


def set_session_config(
    session: Expr,
    *,
    cqe_policy: UrmaCqePolicy | None = None,
    submit_mode: AsyncSubmitMode | None = None,
    batch_size: int | None = None,
    span: Span | None = None,
) -> Call:
    """Replace the URMA session policy in place without posting or flushing requests.

    Omitted fields take their construction defaults. All aliases see the new policy.
    A wait preserves the policy. Events keep the policy in effect at submission.

    Args:
        session: AIV-local URMA session.
        cqe_policy: Completion policy. Defaults to OneCqe.
        submit_mode: Publication policy. Defaults to Immediate.
        batch_size: Threshold in [0, INT32_MAX], positive for deferred modes. Defaults to UINT32_MAX.
        span: Source location. Captured from the caller when omitted.

    Returns:
        A statement call that updates the existing session.
    """
    name = "pld.system.set_session_config"
    controls = _async_submission_controls(name, cqe_policy, submit_mode, batch_size)
    return _ir_core.create_op_call(name, [session], controls, _get_span_or_capture(span, frame_offset=1))


def wait_event(event: Expr, session: Expr | None = None, *, span: Span | None = None) -> Call:
    """Wait in the issuing kernel for a distributed PUT or GET to complete.

    RDMA currently supports defer_wait_event only; native waiting is not exposed.

    Args:
        event: Completion event returned by the transfer.
        session: Optional originating session. If omitted, infer it from the event producer.
        span: Source location for the call. Captured from the caller when omitted.

    Returns:
        A call returning a BOOL scalar. After success the kernel can read the GET destination or
        reuse the PUT source.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    args = [event] if session is None else [event, session]
    return _ir_core.create_op_call("pld.system.wait_event", args, {}, actual_span)


def defer_wait_event(event: Expr, session: Expr | None = None, *, span: Span | None = None) -> Call:
    """Hand completion of a distributed transfer to the issuing task.

    Args:
        event: Completion event returned by the transfer.
        session: Optional originating session. If omitted, infer it from the event producer.
        span: Source location for the call. Captured from the caller when omitted.

    Returns:
        A statement call with UnknownType that registers the event for task completion.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    args = [event] if session is None else [event, session]
    return _ir_core.create_op_call("pld.system.defer_wait_event", args, {}, actual_span)


def rank_idx(*, span: Span | None = None) -> Call:
    """Build the logical INDEX of the current HOST SPMD member."""
    return _ir_core.create_op_call("dist.rank_idx", [], {}, _get_span_or_capture(span, frame_offset=1))


def num_workers(*, span: Span | None = None) -> Call:
    """Build the orchestration immediate-child count query, returning INT64.

    Context legality is checked by the parser and the IR verifier. HOST counts
    local devices; CLUSTER_0 counts nodes, independently of communication ranks.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("pld.system.num_workers", [], {}, actual_span)


def world_size(*, span: Span | None = None) -> Call:
    """Build a ``pld.system.world_size()`` Call returning ``ScalarType(INT64)``.

    The DSL parser checks the HOST or CLUSTER_0 call site.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("pld.system.world_size", [], {}, actual_span)


def get_comm_ctx(dist_tensor: _ir_core.Expr, *, span: Span | None = None) -> Call:
    """Build a ``pld.system.get_comm_ctx(dist_tensor)`` Call returning ``CommCtxType``.

    Type verifier enforces that ``dist_tensor`` has
    :class:`ir.DistributedTensorType` (precise ObjectKind match — plain
    :class:`ir.TensorType` is refused).
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("pld.system.get_comm_ctx", [dist_tensor], {}, actual_span)


def rank(ctx: _ir_core.Expr, *, span: Span | None = None) -> Call:
    """Build a ``pld.system.rank(ctx)`` Call returning ``ScalarType(INT32)``.

    Type verifier enforces that ``ctx`` has :class:`ir.CommCtxType`.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("pld.system.rank", [ctx], {}, actual_span)


def nranks(ctx: _ir_core.Expr, *, span: Span | None = None) -> Call:
    """Build a ``pld.system.nranks(ctx)`` Call returning ``ScalarType(INT32)``.

    Type verifier enforces that ``ctx`` has :class:`ir.CommCtxType`.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    return _ir_core.create_op_call("pld.system.nranks", [ctx], {}, actual_span)


def notify(
    target: _ir_core.Expr,
    peer: int | _ir_core.Expr,
    offsets: Sequence[int | _ir_core.Expr] | _ir_core.MakeTuple,
    value: int | _ir_core.Expr,
    op: NotifyOp,
    *,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.system.notify(target, peer, offsets, value)`` Call.

    Cross-rank notify: deposit ``value`` at ``peer``'s slot of the
    window-bound signal matrix ``target``. ``op`` (:class:`ir.NotifyOp`)
    selects atomic-add vs set semantics and is packed as an ``int`` attr.
    Side-effect only — the result is an ``UnknownType`` Call. The verifier
    rejects a non-:class:`ir.DistributedTensorType` ``target``.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    peer_expr = _normalize_expr(peer, actual_span, int_dtype=DataType.INT32)
    offsets_tuple = _to_make_tuple(offsets, actual_span)
    value_expr = _normalize_expr(value, actual_span, int_dtype=DataType.INT32)
    return _ir_core.create_op_call(
        "pld.system.notify", [target, peer_expr, offsets_tuple, value_expr], {"op": int(op)}, actual_span
    )


def wait(
    signal: _ir_core.Expr,
    offsets: Sequence[int | _ir_core.Expr] | _ir_core.MakeTuple,
    expected: int | _ir_core.Expr,
    cmp: WaitCmp,
    *,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.system.wait(signal, offsets, expected)`` Call.

    Cross-rank wait: block until the local slot of ``signal`` satisfies
    ``cmp`` against ``expected``. ``cmp`` (:class:`ir.WaitCmp`) selects
    eq vs ge and is packed as an ``int`` attr. Side-effect only — the
    result is an ``UnknownType`` Call. The verifier rejects a
    non-:class:`ir.DistributedTensorType` ``signal``.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    offsets_tuple = _to_make_tuple(offsets, actual_span)
    expected_expr = _normalize_expr(expected, actual_span, int_dtype=DataType.INT32)
    return _ir_core.create_op_call(
        "pld.system.wait", [signal, offsets_tuple, expected_expr], {"cmp": int(cmp)}, actual_span
    )


def defer_wait(
    signal: _ir_core.Expr,
    offsets: Sequence[int | _ir_core.Expr] | _ir_core.MakeTuple,
    expected: int | _ir_core.Expr,
    cmp: WaitCmp,
    *,
    span: Span | None = None,
) -> Call:
    """Build a ``pld.system.defer_wait(signal, offsets, expected)`` Call.

    Register a ``signal >= expected`` condition on the enclosing task without
    blocking its device core. The task may finish executing, but its TaskId
    remains incomplete until the condition is satisfied. The kernel is not
    resumed afterward, so continuation work must live in a dependent task.

    ``signal`` must be an INT32 window-bound DistributedTensor and ``cmp`` must
    be :class:`ir.WaitCmp.Ge`. The result is an ``UnknownType`` Call.
    """
    actual_span = _get_span_or_capture(span, frame_offset=1)
    offsets_tuple = _to_make_tuple(offsets, actual_span)
    expected_expr = _normalize_expr(expected, actual_span, int_dtype=DataType.INT32)
    return _ir_core.create_op_call(
        "pld.system.defer_wait", [signal, offsets_tuple, expected_expr], {"cmp": int(cmp)}, actual_span
    )


__all__ = [
    "defer_wait",
    "defer_wait_event",
    "get_comm_ctx",
    "make_session",
    "notify",
    "nranks",
    "num_workers",
    "rank",
    "rank_idx",
    "set_session_config",
    "wait",
    "wait_event",
    "world_size",
]
