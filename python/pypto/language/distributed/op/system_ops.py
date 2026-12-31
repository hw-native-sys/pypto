# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""``pld.system.*`` — distributed system-level op DSL wrappers.

System-level ops cover topology queries, CommContext scalar accessors, and
cross-rank synchronisation primitives:

* :func:`world_size` — scalar returning the number of devices in the
  current distributed execution. Returns a :class:`Scalar` wrapping an
  :class:`ir.Expr` of type ``ScalarType(INT64)``. Codegen lowers each call
  site to the ``world_size`` kwarg bound in the host_orch signature.
* :func:`get_comm_ctx` — lift a :class:`pld.DistributedTensor` to its
  :class:`pld.CommCtx` handle. The op verifier (C++) refuses any argument
  that is not :class:`ir.DistributedTensorType`.
* :func:`notify` / :func:`wait` / :func:`defer_wait` — cross-rank notification,
  blocking wait, and deferred task-completion registration on a window-bound
  signal matrix. Side-effect-only; a plain :class:`pl.Tensor` target is
  rejected statically by the annotation and again by the C++ verifier.
* :func:`rank` / :func:`nranks` — CommContext scalar reads (``INT32``). The
  op verifier rejects any argument whose type is not :class:`ir.CommCtxType`.

Typical use sites for ``world_size``:

* loop bounds: ``for r in pl.range(pld.world_size()): ...``
* allocation sizes (in bytes): ``pld.tensor.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())``
* per-rank tensor shapes:
  ``pld.tensor.window(buf, [pld.world_size()], dtype=pl.INT32)``
"""

from collections.abc import Sequence
from typing import Any

from pypto.ir.op.distributed import system_ops as _ir_system
from pypto.language.ambient import active_frame
from pypto.language.typing import AsyncEvent, AsyncSession, IntLike, Scalar, Tile
from pypto.pypto_core import ir
from pypto.pypto_core.ir import AsyncSubmitMode, Call, CommEngine, NotifyOp, UrmaCqePolicy, WaitCmp

from ..typing.comm_ctx import CommCtx
from ..typing.distributed_tensor import DistributedTensor
from ._utils import _normalize_intlike, _unwrap


def make_session(
    comm_ctx: CommCtx, scratch: Tile | None = None, *, engine: CommEngine = CommEngine.URMA
) -> AsyncSession:
    """Create an AIV-local communication session that PUT and GET can reuse across peers.

    Args:
        comm_ctx: Communication context identifying the workspace.
        engine: URMA on A5, or RDMA on A3.
        scratch: Optional UINT8 Vec tile of shape [1, 512] for RDMA. Pass the direct result of
            ``pl.tile.create`` or omit it to let the compiler allocate one per session. Omit for URMA.

    Returns:
        An async session shared by submissions from this AIV.
    """
    return AsyncSession(expr=_ir_system.make_session(_unwrap(comm_ctx), _unwrap(scratch), engine=engine))


def set_session_config(
    session: AsyncSession,
    *,
    cqe_policy: UrmaCqePolicy | None = None,
    submit_mode: AsyncSubmitMode | None = None,
    batch_size: int | None = None,
) -> Call:
    """Replace the URMA session policy in place without posting or flushing requests.

    Omitted fields take their construction defaults. All aliases see the new policy.
    A wait preserves the policy. Events keep the policy in effect at submission.

    Args:
        session: AIV-local URMA session.
        cqe_policy: Completion policy. Defaults to OneCqe.
        submit_mode: Publication policy. Defaults to Immediate.
        batch_size: Threshold in [0, INT32_MAX], positive for deferred modes. Defaults to UINT32_MAX.

    Returns:
        A statement call that updates the existing session.
    """
    return _ir_system.set_session_config(
        _unwrap(session), cqe_policy=cqe_policy, submit_mode=submit_mode, batch_size=batch_size
    )


def wait_event(event: AsyncEvent, session: AsyncSession | None = None) -> Scalar:
    """Wait in the issuing kernel for a distributed PUT or GET to complete.

    RDMA currently supports defer_wait_event only; native waiting is not exposed.
    This IR operation requires a synchronous event-wait lowering. Query
    ``pl.capabilities.is_supported("pld.system.wait_event", backend)`` before use.

    Args:
        event: Completion event returned by the transfer.
        session: Optional originating session. If omitted, infer it from the event producer.

    Returns:
        A BOOL scalar indicating success. After success the kernel can read the GET destination or
        reuse the PUT source.
    """
    return Scalar(expr=_ir_system.wait_event(_unwrap(event), _unwrap(session)))


def defer_wait_event(event: AsyncEvent, session: AsyncSession | None = None) -> Call:
    """Hand completion of a distributed transfer to the issuing task.

    Args:
        event: Completion event returned by the transfer.
        session: Optional originating session. If omitted, infer it from the event producer.

    Returns:
        A statement call that registers the event. Dependent tasks can use the data after task
        completion.
    """
    return _ir_system.defer_wait_event(_unwrap(event), _unwrap(session))


def rank_idx() -> Scalar:
    """Return the logical INDEX of this member in the current ``pld.spmd`` worker list."""
    return Scalar(expr=_ir_system.rank_idx())


def _check_orchestration_scope(op_name: str) -> None:
    frame = active_frame()
    if frame is not None and frame.is_inside_device_scope():
        raise TypeError(
            f"{op_name} can only be called in HOST or CLUSTER_0 orchestration context "
            "(not inside InCore / SPMD scopes); the call is not lowerable in device code"
        )


def num_workers() -> Scalar:
    """Return the immediate-child count as an INT64 Scalar.

    HOST orchestrators count local devices; CLUSTER_0 orchestrators count
    nodes. This is independent of a global communication domain's rank count.
    Callable only in an orchestration context, including HOST group templates.
    CLUSTER_0 parsing is supported; executable cluster lowering is not yet
    available. In HOST codegen the value uses the existing world_size binding.
    """
    _check_orchestration_scope("pld.num_workers()")
    return Scalar(expr=_ir_system.num_workers())


def world_size() -> Scalar:
    """Return the distributed world size as an ``INT64`` :class:`Scalar`.

    The DSL-side return wrapping lets call sites compose naturally with Python operators
    (``pld.world_size() * 4``, ``pl.range(pld.world_size())``), which the
    parser's ``invoke_dsl`` unwraps back to the underlying Call.

    .. warning::

       The parser accepts this call in HOST and CLUSTER_0 orchestration,
       including HOST group templates, outside nested device scopes.
       Executed calls check the active frame's lexical scope.

    .. seealso::

       :func:`rank` and :func:`nranks` — the per-rank equivalents for InCore
       kernels, called on a :class:`CommCtx` obtained via
       :func:`get_comm_ctx`.
    """
    _check_orchestration_scope("pld.world_size()")
    return Scalar(expr=_ir_system.world_size())


def get_comm_ctx(dist_tensor: DistributedTensor) -> CommCtx:
    """Return the :class:`pld.CommCtx` handle of a window-bound DistributedTensor.

    The op verifier (C++) enforces that ``dist_tensor`` carries
    :class:`ir.DistributedTensorType` — passing a plain :class:`pl.Tensor`
    is rejected by precise-ObjectKind match.

    Args:
        dist_tensor: A :class:`pld.DistributedTensor` (annotation form or
            value wrapper). Raw :class:`ir.Expr` is also accepted for
            parser-side invocations that have already unwrapped.

    Returns:
        A :class:`pld.CommCtx` wrapping an :class:`ir.Call` of type
        :class:`ir.CommCtxType`. Pass to :func:`rank` / :func:`nranks` to
        read scalar fields.
    """
    return CommCtx(expr=_ir_system.get_comm_ctx(_unwrap(dist_tensor)))


def rank(ctx: CommCtx) -> Scalar:
    """Return the local rank as an ``INT32`` :class:`Scalar`.

    Codegen lowers each call site to an ``i32`` load of the runtime
    ``CommContext::rankId`` field.

    Args:
        ctx: A :class:`pld.CommCtx` handle from :func:`get_comm_ctx`.

    Returns:
        :class:`Scalar` wrapping an :class:`ir.Expr` of type
        ``ScalarType(INT32)``.
    """
    return Scalar(expr=_ir_system.rank(_unwrap(ctx)))


def nranks(ctx: CommCtx) -> Scalar:
    """Return the rank count of the comm group as an ``INT32`` :class:`Scalar`.

    Codegen lowers each call site to an ``i32`` load of the runtime
    ``CommContext::rankNum`` field.

    Args:
        ctx: A :class:`pld.CommCtx` handle from :func:`get_comm_ctx`.

    Returns:
        :class:`Scalar` wrapping an :class:`ir.Expr` of type
        ``ScalarType(INT32)``.
    """
    return Scalar(expr=_ir_system.nranks(_unwrap(ctx)))


def notify(
    target: DistributedTensor,
    peer: IntLike,
    offsets: Sequence[IntLike],
    value: IntLike,
    *,
    op: NotifyOp,
    attrs: dict[str, object] | None = None,
) -> Call:
    """Cross-rank notify: deposit ``value`` at the peer rank's slot of ``target``.

    Side-effect-only (the returned Call carries ``UnknownType``). Lowers to
    inline peer-offset arithmetic + ``addptr`` + ``make_tensor_view`` + ``TNOTIFY`` at
    codegen.

    ``target`` / ``peer`` / ``offsets`` / ``value`` are positional-or-keyword
    so the printed IR (which emits them positionally) round-trips through the
    parser; ``op`` stays keyword-only because it lowers to an IR attr (printed
    as ``op=<int>``), mirroring ``pld.tensor.window``'s ``dtype``.

    .. note::

       ``notify`` names this operand ``target``; the companion ``wait`` names
       the same logical operand ``signal``. Both refer to the same
       window-bound signal tensor.

    Args:
        target: Window-bound :class:`pld.DistributedTensor` signal matrix.
        peer: Peer rank index.
        offsets: Offsets into the remote slice, one per ``target`` dimension.
        value: Scalar payload to deposit at the peer slot.
        op: :class:`pld.NotifyOp` selecting atomic-add vs set semantics
            (keyword-only).
        attrs: Call-site attributes emitted by the printer, such as core placement.
    """
    call = _ir_system.notify(_unwrap(target), _unwrap(peer), _normalize_intlike(offsets), _unwrap(value), op)
    return ir.set_call_attrs(call, attrs) if attrs else call


def wait(
    signal: DistributedTensor,
    offsets: Sequence[IntLike],
    expected: IntLike,
    *,
    cmp: WaitCmp,
) -> Call:
    """Cross-rank wait: block until the local slot of ``signal`` matches ``cmp(expected)``.

    Side-effect-only (the returned Call carries ``UnknownType``). Lowers to
    TWAIT at codegen.

    ``signal`` / ``offsets`` / ``expected`` are positional-or-keyword so the
    printed IR round-trips through the parser; ``cmp`` stays keyword-only
    because it lowers to an IR attr (printed as ``cmp=<int>``).

    Args:
        signal: Window-bound :class:`pld.DistributedTensor` signal matrix.
        offsets: Offsets into the local slice, one per ``signal`` dimension.
        expected: Scalar threshold value to compare against.
        cmp: :class:`pld.WaitCmp` selecting equality vs greater-or-equal
            (keyword-only).
    """
    return _ir_system.wait(_unwrap(signal), _normalize_intlike(offsets), _unwrap(expected), cmp)


def defer_wait(
    signal: DistributedTensor,
    offsets: Sequence[IntLike],
    expected: IntLike,
    *,
    cmp: WaitCmp,
) -> Call:
    """Register a deferred completion condition on a local signal slot.

    Unlike :func:`wait`, this operation does not block the device core and does
    not resume the kernel when the condition becomes true. The enclosing task
    may finish executing, while its TaskId remains incomplete until
    ``signal[offsets] >= expected``. Continuation work must therefore be placed
    in a dependent task.

    Args:
        signal: Window-bound INT32 :class:`pld.DistributedTensor` signal matrix.
        offsets: Offsets into the local slice, one per ``signal`` dimension.
        expected: Integer scalar threshold value to compare against.
        cmp: Must be :class:`pld.WaitCmp.Ge` (keyword-only).
    """
    return _ir_system.defer_wait(_unwrap(signal), _normalize_intlike(offsets), _unwrap(expected), cmp)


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


def __getattr__(name: str) -> Any:
    """Identify the distributed namespace when an operation is unknown."""
    raise AttributeError(f"pld.system.{name} is not a known distributed operation")


# Share the operation boundary with the single-device DSL.
from pypto.language.op._validation import wrap_module_ops  # noqa: E402

wrap_module_ops(__name__)
