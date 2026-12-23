# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""``pld.tile.*`` — cross-rank tile DSL wrappers.

Each wrapper accepts DSL types, unwraps to ``ir.Expr``, and delegates to the
matching IR builder in :mod:`pypto.ir.op.distributed.tile_ops`.
"""

from collections.abc import Sequence
from typing import TypeGuard

from pypto.ir.op.distributed import tile_ops as _ir_tile
from pypto.language.op._utils import _tile_read_cache_policy
from pypto.language.typing import AsyncEvent, AsyncSession, IntLike, Tile
from pypto.language.typing.tensor import Tensor, TensorT
from pypto.pypto_core import ir as _ir
from pypto.pypto_core.ir import AsyncSubmitMode, AtomicType, CachePolicy, Call, Expr, UrmaCqePolicy

from ..typing.distributed_tensor import DistributedTensor
from ._utils import _normalize_intlike, _unwrap, _unwrap_distributed_tensors, _wrap_async_transfer_result


def _is_region_arg(x: object) -> TypeGuard[Sequence[IntLike]]:
    """True if a positional arg in the ``stage2`` slot is actually a region tuple.

    The printer emits ``pld.tile.put`` / ``pld.tile.get`` region args
    (``dst_offsets``, ``src_offsets``, ``shape``) positionally right after the
    stage tile(s). A single-stage *subregion* call therefore lands a region tuple
    in the optional ``stage2`` slot on reparse, while a real second staging tile
    is a :class:`pl.Tile` / :class:`ir.Expr`. The parser's ``_dsl_invoker``
    unwraps a printed region tuple to a plain ``list`` (of ``IntLike`` elements)
    before it reaches this layer, so a region arg is always a ``list`` / ``tuple``
    here; staging tiles never are.
    """
    return isinstance(x, (list, tuple))


def put_async(
    dst: DistributedTensor,
    peer: IntLike,
    src: Tensor,
    session: AsyncSession,
    _scratch: Tile | None = None,
    *,
    cqe_policy: UrmaCqePolicy | None = None,
    submit_mode: AsyncSubmitMode | None = None,
    batch_size: int | None = None,
) -> tuple[DistributedTensor, AsyncEvent]:
    """Build a single-peer PUT from a dense local GM view to a remote window.

    On A5, use ``pld.system.wait_event(event)`` to wait in the issuing kernel. A successful
    wait allows reuse of ``src``. With ``pld.system.defer_wait_event(event)``, keep ``src``
    unchanged until the task retires. Both operations accept the submitting session
    as an optional second argument.

    With URMA, src may be ordinary device GM or a locally readable window in any
    communication domain. With RDMA, both endpoints must be registered
    DistributedTensor windows in the same RDMA-only DEVICE domain.
    Create the session from the destination window's communication context.

    Args:
        dst: Window-bound destination on the remote rank.
        peer: Rank receiving the transfer.
        src: Local GM source with the same shape and dtype as dst.
        session: AIV-local URMA (A5) or RDMA (A3) session created by pld.system.make_session.
        cqe_policy: URMA-only native CQE policy. A NoCqe event must be left unconsumed.
        submit_mode: URMA-only queue publication policy. Wait does not publish deferred work.
        batch_size: URMA-only threshold in [0, 2**31 - 1]. Deferred submission requires a positive value.

    Returns:
        The destination alias and its completion event. Complete the event exactly once.
    """
    (dst_expr,) = _unwrap_distributed_tensors("pld.tile.put_async", dst=dst)
    call = _ir_tile.put_async(
        dst_expr,
        _unwrap(peer),
        _unwrap(src),
        _unwrap(session),
        _unwrap(_scratch),
        cqe_policy=cqe_policy,
        submit_mode=submit_mode,
        batch_size=batch_size,
    )
    return _wrap_async_transfer_result(dst, call)


def get_async(
    dst: TensorT,
    peer: IntLike,
    src: DistributedTensor,
    session: AsyncSession,
    _scratch: Tile | None = None,
    *,
    cqe_policy: UrmaCqePolicy | None = None,
    submit_mode: AsyncSubmitMode | None = None,
    batch_size: int | None = None,
) -> tuple[TensorT, AsyncEvent]:
    """Submit a single-peer GET from a remote window into a dense local GM view.

    With URMA, dst may be ordinary device memory or a window in any communication
    domain. With RDMA, both endpoints must be registered DistributedTensor windows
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

    Returns:
        The destination alias and event. RDMA requires defer_wait_event; for URMA,
        wait on a covering Final before using NoCqe results.
    """
    (src_expr,) = _unwrap_distributed_tensors("pld.tile.get_async", src=src)
    call = _ir_tile.get_async(
        _unwrap(dst),
        _unwrap(peer),
        src_expr,
        _unwrap(session),
        _unwrap(_scratch),
        cqe_policy=cqe_policy,
        submit_mode=submit_mode,
        batch_size=batch_size,
    )
    return _wrap_async_transfer_result(dst, call)


def remote_load(
    target: DistributedTensor,
    peer: IntLike,
    offsets: Sequence[IntLike],
    shape: Sequence[IntLike],
    valid_shape: Sequence[IntLike] | None = None,
    *,
    cache: CachePolicy | None = None,
) -> Tile:
    """Load a region of ``peer`` rank's slice of a DistributedTensor into a local tile.

    Mirrors :func:`pl.tile.load` at the user-visible surface, but the source
    is a *remote* slice of a window-bound :class:`pld.DistributedTensor`.
    Address translation happens at codegen via inline peer-offset arithmetic + addptr
    + make_tensor_view.

    .. code-block:: python

       # Barrier example — after notify/wait, all windows are visible.
       peer_tile = pld.tile.remote_load(
           data, peer=peer, offsets=[0, 0], shape=[1, SIZE]
       )

    The first five arguments accept positional or keyword syntax. The printed
    IR keeps them positional and preserves the keyword-only ``cache`` attribute.

    Args:
        target: A window-bound :class:`pld.DistributedTensor` (any rank, any
            dtype). The C++ verifier refuses plain :class:`pl.Tensor` here
            (precise ObjectKind match on :class:`ir.DistributedTensorType`).
        peer: Peer rank index. Accepts an ``int`` literal, a DSL
            ``Scalar``, or a raw ``ir.Expr`` (e.g. ``pld.rank(ctx) + 1``).
        offsets: Offsets into the remote slice, one per ``target`` dimension.
        shape: Per-dimension shape of the tile to load. Determines the output
            :class:`pl.Tile` shape.
        valid_shape: Optional valid extent inside ``shape``. This keeps the
            physical tile fixed-size while a ragged tail reads only real data.
            Every symbolic source or requested valid extent that survives
            inference must be runtime-bound by a kernel scalar, loop variable,
            or physical tensor-shape parameter; a type-metadata-only symbol is
            rejected during PTO codegen.
        cache: On A2/A3, omit this argument or use ``CachePolicy.DEFAULT``.
            On A5, ``CachePolicy.NOT_ALLOC_KEEP`` streams peer data without
            allocating L2 lines. ``CachePolicy.BYPASS`` selects the same A5 mode.

    Returns:
        A local :class:`pl.Tile` of the requested shape, dtype equal to
        ``target.dtype``.
    """
    target_expr = _unwrap(target)
    if not isinstance(target_expr, Expr) or not isinstance(target_expr.type, _ir.DistributedTensorType):
        got = (
            _ir.python_print_type(target_expr.type)
            if isinstance(target_expr, Expr)
            else type(target_expr).__name__
        )
        raise TypeError(f"pld.tile.remote_load expects a DistributedTensor target (window-bound); got {got}")

    normalized_valid_shape = None if valid_shape is None else _normalize_intlike(valid_shape)
    call = _ir_tile.remote_load(
        target_expr,
        _unwrap(peer),
        _normalize_intlike(offsets),
        _normalize_intlike(shape),
        normalized_valid_shape,
        cache=_tile_read_cache_policy(cache, "pld.tile.remote_load"),
    )
    return Tile(expr=call)


# Reparse target for the printer's ``pld.tile._remote_load_with_physical_tail_padding``
# spelling (python_printer.cpp emits it when a remote_load carries physical tail
# padding); the parser resolves printed ``pld.tile.*`` names by attribute lookup,
# which pyright's unused analysis cannot see.
def _remote_load_with_physical_tail_padding(  # pyright: ignore[reportUnusedFunction]
    target: DistributedTensor,
    peer: IntLike,
    offsets: Sequence[IntLike],
    shape: Sequence[IntLike],
    valid_shape: Sequence[IntLike],
) -> Tile:
    """Reparse a compiler-generated aligned FP16 remote-load tail."""
    target_expr = _unwrap(target)
    if not isinstance(target_expr, Expr) or not isinstance(target_expr.type, _ir.DistributedTensorType):
        got = (
            _ir.python_print_type(target_expr.type)
            if isinstance(target_expr, Expr)
            else type(target_expr).__name__
        )
        raise TypeError(f"pld.tile.remote_load expects a DistributedTensor target (window-bound); got {got}")

    call = _ir_tile._remote_load_with_physical_tail_padding(
        target_expr,
        _unwrap(peer),
        _normalize_intlike(offsets),
        _normalize_intlike(shape),
        _normalize_intlike(valid_shape),
    )
    return Tile(expr=call)


def remote_store(
    src_tile: Tile | Expr,
    target: DistributedTensor,
    peer: IntLike,
    offsets: Sequence[IntLike],
    *,
    atomic: AtomicType = AtomicType.None_,
) -> Call:
    """Write a local tile into a region of ``peer`` rank's slice of a DistributedTensor.

    Mirrors :func:`pl.tile.store` at the user-visible surface, but the
    destination is a *remote* slice of a window-bound
    :class:`pld.DistributedTensor`. Address translation happens at codegen
    via inline peer-offset arithmetic + addptr + make_tensor_view.

    .. code-block:: python

       # Write a computed tile into peer rank 1's data window.
       pld.tile.remote_store(tile, data, peer=1, offsets=[0, 0])
       # remote_store is a raw write with no synchronization of its own —
       # pair it with pld.system.notify()/wait() to signal completion.

       # Combine instead of overwrite: sum every rank's contribution in place.
       pld.tile.remote_store(tile, data, peer=1, offsets=[0, 0], atomic=pld.AtomicType.Add)

    In a tensor-level ``@pl.jit`` kernel the operand is a :class:`pl.Tensor`
    rather than a :class:`pl.Tile`; call :func:`pld.tensor.remote_store` there,
    or use the ``pld.remote_store`` short form, which dispatches on the operand.

    All positional arguments are positional-or-keyword (mirroring
    :func:`pl.tile.store`), so the printed IR — which emits them positionally —
    round-trips through the parser. Callers may still pass them by keyword for
    readability.

    Args:
        src_tile: Local 2-D :class:`pl.Tile` (dtype must match ``target.dtype``).
        target: A window-bound :class:`pld.DistributedTensor` (rank >= 2, any
            dtype). The C++ verifier refuses plain :class:`pl.Tensor` here
            (precise ObjectKind match on :class:`ir.DistributedTensorType`).
        peer: Peer rank index. Accepts an ``int`` literal, a DSL ``Scalar``,
            or a raw ``ir.Expr`` (e.g. ``pld.rank(ctx) + 1``).
        offsets: Offsets into the remote slice, one per ``target`` dimension.
            The pushed region must fit inside ``target`` at these offsets.
        atomic: :class:`pld.AtomicType` selecting plain-store
            (``AtomicType.None_``, the default) vs atomic-add combine semantics
            on the peer's region (keyword-only). ``AtomicType.Add`` into a bf16
            window requires the Ascend910 (A2/A3) profile, the same restriction
            :func:`pl.tile.store` carries.

    Returns:
        A side-effect-only :class:`ir.Call` (no SSA result for downstream use).
    """
    tile_expr = _unwrap(src_tile)
    target_expr = _unwrap(target)
    if not isinstance(target_expr, Expr) or not isinstance(target_expr.type, _ir.DistributedTensorType):
        got = (
            _ir.python_print_type(target_expr.type)
            if isinstance(target_expr, Expr)
            else type(target_expr).__name__
        )
        raise TypeError(f"pld.tile.remote_store expects a DistributedTensor target (window-bound); got {got}")

    return _ir_tile.remote_store(
        tile_expr, target_expr, _unwrap(peer), _normalize_intlike(offsets), atomic=int(atomic)
    )


def put(
    dst: DistributedTensor,
    peer: IntLike,
    src: DistributedTensor | Tensor,
    stage: Tile,
    stage2: Tile | Sequence[IntLike] | None = None,
    dst_offsets: Sequence[IntLike] | None = None,
    src_offsets: Sequence[IntLike] | None = None,
    shape: Sequence[IntLike] | None = None,
    *,
    atomic: AtomicType = AtomicType.None_,
) -> Call:
    """Tile-level form of :func:`pld.tensor.put` with an explicit VEC staging tile.

    Emitted by ``ConvertTensorToTileOps``; defined here only so the printer's
    output roundtrips through the parser. User code calls :func:`pld.tensor.put`.

    ``src`` accepts either a :class:`pld.DistributedTensor` or a plain
    :class:`pl.Tensor`; see :func:`pld.tensor.put` for the rationale. ``stage2``
    is the optional second staging tile for ping-pong double-buffering.
    """
    # The printer prints region tuples positionally after the stage(s); a
    # single-stage subregion call therefore lands a region tuple in the stage2
    # slot on reparse. Shift it back into the region args.
    if _is_region_arg(stage2):
        stage2, dst_offsets, src_offsets, shape = None, stage2, dst_offsets, src_offsets
    dst_expr = _unwrap(dst)
    src_expr = _unwrap(src)
    stage_expr = _unwrap(stage)
    stage2_expr = _unwrap(stage2) if stage2 is not None else None
    if not isinstance(dst_expr, Expr) or not isinstance(dst_expr.type, _ir.DistributedTensorType):
        got = _ir.python_print_type(dst_expr.type) if isinstance(dst_expr, Expr) else type(dst_expr).__name__
        raise TypeError(f"pld.tile.put expects a DistributedTensor dst (window-bound); got {got}")
    if not isinstance(src_expr, Expr) or not isinstance(
        src_expr.type, (_ir.TensorType, _ir.DistributedTensorType)
    ):
        got = _ir.python_print_type(src_expr.type) if isinstance(src_expr, Expr) else type(src_expr).__name__
        raise TypeError(f"pld.tile.put expects a Tensor or DistributedTensor src; got {got}")
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tile.put dst_offsets, src_offsets, and shape must be provided together")
    if has_region:
        assert dst_offsets is not None
        assert src_offsets is not None
        assert shape is not None
        return _ir_tile.put(
            dst_expr,
            _unwrap(peer),
            src_expr,
            stage_expr,
            atomic=atomic,
            stage2=stage2_expr,
            dst_offsets=_normalize_intlike(dst_offsets),
            src_offsets=_normalize_intlike(src_offsets),
            shape=_normalize_intlike(shape),
        )
    return _ir_tile.put(dst_expr, _unwrap(peer), src_expr, stage_expr, atomic=atomic, stage2=stage2_expr)


def get(
    dst: DistributedTensor | Tensor,
    peer: IntLike,
    src: DistributedTensor,
    stage: Tile,
    stage2: Tile | Sequence[IntLike] | None = None,
    dst_offsets: Sequence[IntLike] | None = None,
    src_offsets: Sequence[IntLike] | None = None,
    shape: Sequence[IntLike] | None = None,
) -> Call:
    """Tile-level form of :func:`pld.tensor.get` with an explicit VEC staging tile.

    Emitted by ``ConvertTensorToTileOps``; defined here only so the printer's
    output roundtrips through the parser. User code calls :func:`pld.tensor.get`.
    ``stage2`` is the optional second staging tile for ping-pong double-buffering.
    """
    # Mirror put(): a single-stage subregion call lands a region tuple in the
    # stage2 slot on reparse; shift it back into the region args.
    if _is_region_arg(stage2):
        stage2, dst_offsets, src_offsets, shape = None, stage2, dst_offsets, src_offsets
    dst_expr = _unwrap(dst)
    src_expr = _unwrap(src)
    stage_expr = _unwrap(stage)
    stage2_expr = _unwrap(stage2) if stage2 is not None else None
    if not isinstance(dst_expr, Expr) or not isinstance(
        dst_expr.type, (_ir.TensorType, _ir.DistributedTensorType)
    ):
        got = _ir.python_print_type(dst_expr.type) if isinstance(dst_expr, Expr) else type(dst_expr).__name__
        raise TypeError(f"pld.tile.get expects a Tensor or DistributedTensor dst; got {got}")
    if not isinstance(src_expr, Expr) or not isinstance(src_expr.type, _ir.DistributedTensorType):
        got = _ir.python_print_type(src_expr.type) if isinstance(src_expr, Expr) else type(src_expr).__name__
        raise TypeError(f"pld.tile.get expects a DistributedTensor src (window-bound); got {got}")
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tile.get dst_offsets, src_offsets, and shape must be provided together")
    if has_region:
        assert dst_offsets is not None
        assert src_offsets is not None
        assert shape is not None
        return _ir_tile.get(
            dst_expr,
            _unwrap(peer),
            src_expr,
            stage_expr,
            stage2=stage2_expr,
            dst_offsets=_normalize_intlike(dst_offsets),
            src_offsets=_normalize_intlike(src_offsets),
            shape=_normalize_intlike(shape),
        )
    return _ir_tile.get(dst_expr, _unwrap(peer), src_expr, stage_expr, stage2=stage2_expr)


__all__ = ["get", "get_async", "put_async", "remote_load", "remote_store", "put"]
