# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""``pld.tensor.alloc_window_buffer`` / ``pld.tensor.window`` /
``pld.tensor.get`` / ``pld.tensor.put`` — DSL wrappers.

Layout mirrors the ``tile.alloc`` / ``MemRef`` / ``TileType`` triple:

* ``alloc_window_buffer`` is **pure address-space allocation** — it takes a
  per-rank ``size`` in **bytes** and returns the singleton :class:`ir.PtrType`
  (allocation-identity token). The comm-collection pass later wraps the Ptr
  in an :class:`ir.WindowBuffer` Var subclass.
* ``window`` lifts that Ptr handle into a :class:`ir.DistributedTensorType`
  view by specifying the per-rank ``shape`` and ``dtype``.
* ``put`` is a synchronous cross-rank bulk write (HCCL TPUT): ``dst`` must be
  a window-bound :class:`pld.DistributedTensor` (the peer needs a window slot
  to receive into), while ``src`` may be either a window-bound
  :class:`pld.DistributedTensor` or a plain :class:`pl.Tensor` — TPUT only
  needs a readable local GM region on the source side. ``ConvertTensorToTileOps``
  rewrites it to a ``tile.create`` VEC staging tile plus a ``pld.tile.put``
  call so the stage participates in memory allocation/lowering before backend
  codegen.
* ``get`` is a synchronous cross-rank bulk read: ``dst`` may be a window-bound
  :class:`pld.DistributedTensor` or a plain :class:`pl.Tensor` — TGET only
  needs a writable local GM region on the destination side; ``src`` must be a
  window-bound :class:`pld.DistributedTensor` (the peer needs a window slot to
  read from). ``ConvertTensorToTileOps`` rewrites it to a ``tile.create`` VEC
  staging tile plus a ``pld.tile.get`` call so the stage participates in memory
  allocation/lowering before backend codegen.

``alloc_window_buffer`` is intercepted at the AssignStmt level by the parser
so the buffer's ``name`` kwarg can be derived from the LHS — the body of that
interception still funnels through this wrapper to keep the IR-construction
site singular.
"""

from collections.abc import Callable, Sequence
from functools import wraps
from typing import ParamSpec, TypeVar, overload

from pypto.ir.op.distributed import tensor_ops as _ir_tensor
from pypto.language.typing import AsyncEvent, AsyncSession, IntLike, Ptr
from pypto.language.typing.tensor import Tensor, TensorT
from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir
from pypto.pypto_core.ir import AsyncSubmitMode, AtomicType, Call, CommEngine, Expr, ReduceOp, UrmaCqePolicy

from ..typing.distributed_tensor import DistributedTensor
from ._utils import _normalize_intlike, _unwrap, _unwrap_distributed_tensors, _wrap_async_transfer_result

_ALLREDUCE_SIGNAL_MISSING = object()


def _validate_chunk(chunk_rows: int, chunk_cols: int, op_name: str) -> None:
    """Validate the put/get staging-tile chunk dims (``0`` = full, else positive int).

    ``chunk_rows`` / ``chunk_cols`` size the VEC staging tile to a sub-tile of the
    flattened transfer ``[rows, cols]`` extent so pto-isa auto-chunks the full
    transfer through it. The staging-tile shape is a compile-time constant, so the
    dims must be non-negative Python ints (``0`` meaning "full extent").
    """
    for name, value in (("chunk_rows", chunk_rows), ("chunk_cols", chunk_cols)):
        # bool is an int subclass, so True/False must not pose as a static dim;
        # the isinstance pair is a mistyped-input guard (the annotation is the contract).
        if not isinstance(value, int) or isinstance(value, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"{op_name} {name} must be an int (static), got {type(value).__name__}")
        if value < 0:
            raise ValueError(f"{op_name} {name} must be non-negative (0 = full), got {value}")


def _validate_pipeline(pipeline: bool, chunk_rows: int, chunk_cols: int, op_name: str) -> None:
    """Validate the put/get ``pipeline`` (ping-pong double-buffering) kwarg.

    Double-buffering only helps a chunked transfer (pto-isa slides it through two
    staging tiles with overlapped TLOAD/TSTORE), so ``pipeline=True`` requires
    both ``chunk_rows`` and ``chunk_cols`` to be set. The C++ deducer enforces the
    same rule; this front check yields a clearer DSL-level error.
    """
    if not pipeline:
        return
    if not (chunk_rows > 0 and chunk_cols > 0):
        raise ValueError(
            f"{op_name} pipeline=True requires both chunk_rows>0 and chunk_cols>0 "
            f"(got chunk_rows={chunk_rows}, chunk_cols={chunk_cols})"
        )


def _validate_core_num(core_num: object, op_name: str) -> int:
    """Validate a HOST collective ``core_num`` (positive static int, not bool)."""
    if isinstance(core_num, bool) or not isinstance(core_num, int):
        raise TypeError(
            f"{op_name} core_num must be a positive compile-time int, got {type(core_num).__name__}"
        )
    if core_num <= 0:
        raise ValueError(f"{op_name} core_num must be positive, got {core_num}")
    return core_num


def _validate_window_buffer_shape(shape: list[int | Expr]) -> None:
    """Validate that a window-buffer shape is non-empty and static dims are positive.

    Args:
        shape: Normalized shape — elements are ``int`` or :class:`ir.Expr`.

    Raises:
        ValueError: If ``shape`` is empty or any statically-known dimension
            is non-positive.
    """
    if not shape:
        raise ValueError("pld.tensor.alloc_window_buffer shape must be non-empty")
    for i, d in enumerate(shape):
        if isinstance(d, int):
            if d <= 0:
                raise ValueError(
                    f"pld.tensor.alloc_window_buffer shape dimension[{i}] is {d}; "
                    "all dimensions must be positive"
                )
        elif isinstance(d, _ir.ConstInt):
            if d.value <= 0:
                raise ValueError(
                    f"pld.tensor.alloc_window_buffer shape dimension[{i}] is {d.value}; "
                    "all dimensions must be positive"
                )


def _compute_window_buffer_bytes(shape: list[int | Expr], dtype: DataType) -> int | Expr:
    """Compute byte size for a shape+dtype ``alloc_window_buffer`` call.

    When all shape dimensions are statically known (Python ``int`` or
    :class:`ir.ConstInt`) the product is computed eagerly as a Python
    ``int`` (no IR nodes emitted).  Otherwise (any dimension is a dynamic
    :class:`ir.Expr`) a chain of :class:`ir.Mul` nodes is emitted.

    Args:
        shape: Normalized shape — elements are ``int`` or :class:`ir.Expr`.
        dtype: Element data type (byte size via ``dtype.get_byte()``).

    Returns:
        Byte size as ``int`` (static) or ``ir.Expr`` (dynamic).
    """
    _validate_window_buffer_shape(shape)

    # Fold pure-static: Python ints AND ir.ConstInt — both are compile-time
    # constants.  Per the parser, integer literals arrive as ConstInt(INDEX),
    # not raw Python int, so we must check both.
    static_total = 1
    for d in shape:
        if isinstance(d, int):
            static_total *= d
        elif isinstance(d, _ir.ConstInt):
            static_total *= d.value
        else:
            break
    else:
        # All dims folded — return an eager Python int.
        return static_total * dtype.get_byte()

    # Dynamic path: at least one genuinely dynamic dim.
    span = _ir.Span.unknown()
    # Seed from the first dim instead of ConstInt(1) to avoid a redundant
    # Mul(1, dim0) identity in the emitted IR.
    first = shape[0]
    if isinstance(first, int):
        result: Expr = _ir.ConstInt(first, DataType.INT64, span)
    elif isinstance(first, _ir.ConstInt):
        result = _ir.ConstInt(first.value, DataType.INT64, span)
    else:
        result = first
    for dim in shape[1:]:
        if isinstance(dim, int):
            dim_expr = _ir.ConstInt(dim, DataType.INT64, span)
        elif isinstance(dim, _ir.ConstInt):
            dim_expr = _ir.ConstInt(dim.value, DataType.INT64, span)
        else:
            dim_expr = dim
        result = _ir.Mul(result, dim_expr, DataType.INT64, span)
    byte_expr: Expr = _ir.ConstInt(dtype.get_byte(), DataType.INT64, span)
    return _ir.Mul(result, byte_expr, DataType.INT64, span)


@overload
def alloc_window_buffer(
    size: IntLike, *, name: str = "", memory_source: str = "device", init: str | None = None
) -> Ptr: ...


@overload
def alloc_window_buffer(
    shape: Sequence[IntLike],
    *,
    dtype: DataType,
    name: str = "",
    memory_source: str = "device",
    init: str | None = None,
) -> Ptr: ...


def alloc_window_buffer(  # type: ignore[no-redef]
    size: IntLike | Sequence[IntLike],
    *,
    dtype: DataType | None = None,
    name: str = "",
    memory_source: str = "device",
    init: str | None = None,
) -> Ptr:
    """Declare a per-rank HCCL window-buffer in a comm-domain scope slot.

    Two forms:

    * **Canonical byte form:**
      ``alloc_window_buffer(size, *, name=...)`` — ``size`` is the per-rank
      allocation size in **bytes**.  Accepts an ``int`` literal, a DSL
      ``Scalar``, or a raw :class:`ir.Expr`.

    * **Shape+dtype convenience overload:**
      ``alloc_window_buffer(shape, *, dtype=..., name=...)`` — ``shape`` is a
      list / tuple of per-rank dimensions.  The byte size is computed
      automatically as ``product(shape) x dtype.get_byte()`` and the call
      normalizes to the canonical byte form.  ``dtype`` is required when
      ``shape`` is a sequence and rejected otherwise.

    Both forms return the singleton :class:`ir.PtrType` allocation-identity
    token that ``pld.tensor.window`` consumes.  The two-phase
    ``alloc → window`` design is preserved — a single buffer can back multiple
    ``window()`` views across loop iterations.

    Args:
        size: Per-rank allocation. In the **canonical byte form**, the
            allocation size in bytes — an ``int`` literal, a DSL ``Scalar``,
            or a raw :class:`ir.Expr`. In the **shape+dtype convenience
            form**, a ``list`` or ``tuple`` of per-dimension sizes (other
            sequence types, such as ``range``, are not recognized and fall
            through to the canonical-form branch); the byte size is then
            computed automatically as ``product(size) x dtype.get_byte()``
            and the call normalizes to the canonical byte form.
        dtype: (Convenience form, required) Element data type. Must be
            ``None`` (default) in the canonical byte form.
        memory_source: Physical backing, "device" (default) or "host". On A2/A3,
            peer reads from Host windows automatically request SDMA for the domain
            and worker. Local reads require no SDMA.
        init: Non-empty runtime source key for a Host window. Bind rank-ordered binary files or
            contiguous CPU tensors through DistributedWorker(window_sources=...) after compilation.
            Sources are copied only when the domain is created, not on reuse.
        name: Unique buffer identifier. The parser injects this from the LHS
            of the surrounding assignment
            (``buf = pld.tensor.alloc_window_buffer(...)``); users **must not**
            pass it explicitly.

    Returns:
        A :class:`pl.Ptr` wrapping the underlying ``ir.Call`` of result type
        :class:`ir.PtrType`. The parser unwraps it back to ``ir.Expr`` and
        binds it to the LHS as a plain :class:`ir.Var`; passing that Var
        through :func:`window` materialises a :class:`DistributedTensor`
        view.

    .. note::

       The parser accepts this call in HOST and CLUSTER_0 orchestration,
       outside nested InCore and SPMD scopes.

    .. seealso::

       :func:`window` for creating typed DistributedTensor views over an
       allocated buffer.

    Raises:
        ValueError: If ``name`` is empty (the parser must have injected it).
        ValueError: If ``size`` is a sequence but ``dtype`` is not provided.
        ValueError: If ``size`` is scalar but ``dtype`` is provided.
    """
    if not name:
        raise ValueError(
            "pld.tensor.alloc_window_buffer must appear as the RHS of a simple assignment "
            "(its result must be bound to a named variable)"
        )

    if isinstance(size, (list, tuple)):
        if dtype is None:
            raise ValueError(
                "pld.tensor.alloc_window_buffer requires dtype= when the first argument is a shape "
                "(list / tuple of per-rank dimensions)"
            )
        shape_normalized: list[int | Expr] = _normalize_intlike(size)
        byte_size: int | Expr = _compute_window_buffer_bytes(shape_normalized, dtype)
        call = _ir_tensor.alloc_window_buffer(
            _unwrap(byte_size), name=name, memory_source=memory_source, init=init
        )
        return Ptr(expr=call)

    if dtype is not None:
        raise ValueError(
            "pld.tensor.alloc_window_buffer dtype= is only valid when the first argument is a shape "
            "(list / tuple), not a scalar byte size"
        )

    call = _ir_tensor.alloc_window_buffer(_unwrap(size), name=name, memory_source=memory_source, init=init)
    return Ptr(expr=call)


def window(
    buf: Ptr,
    shape: Sequence[IntLike],
    *,
    dtype: DataType,
) -> DistributedTensor:
    """Materialise a window-buffer Ptr handle as a DistributedTensor view.

    Shape and dtype enter the type system here; the result type
    (:class:`ir.DistributedTensorType`) carries an optional back-reference to
    the source :class:`ir.WindowBuffer` that the comm-collection pass fills
    in later.

    Args:
        buf: A :class:`pl.Ptr` produced by :func:`alloc_window_buffer` (or a
            raw :class:`ir.Expr` of type :class:`ir.PtrType`).
        shape: Per-rank shape (list / tuple of ints, DSL ``Scalar``s, or raw
            ``ir.Expr``s — anything :data:`IntLike` accepts).
        dtype: Element data type. Kwarg-only.

    Returns:
        A :class:`DistributedTensor` view of the given shape and dtype.

    .. seealso::

       :func:`alloc_window_buffer` for the two-phase ``alloc → window`` pattern.

    """
    buf_expr = _unwrap(buf)
    if not isinstance(buf_expr, Expr):
        raise TypeError("pld.tensor.window first argument must be an IR expression")
    if not isinstance(buf_expr.type, _ir.PtrType):
        raise TypeError(
            "pld.tensor.window expects a Ptr handle (output of pld.tensor.alloc_window_buffer); "
            f"got {_ir.python_print_type(buf_expr.type)}"
        )
    shape_list = _normalize_intlike(shape)
    call = _ir_tensor.window(buf_expr, shape_list, dtype=dtype)
    return DistributedTensor(expr=call)


def remote_store(
    src: Tensor | Expr,
    target: DistributedTensor,
    peer: IntLike,
    offsets: Sequence[IntLike],
    *,
    atomic: AtomicType = AtomicType.None_,
) -> Call:
    """Push a tensor-level value into a region of ``peer`` rank's slice of ``target``.

    Tensor-level twin of :func:`pld.tile.remote_store` — same four arguments,
    same single ``pto.tstore``, one IR level up. This is the entry point a
    tensor-level ``@pl.jit`` kernel uses to push a **computed** value cross-rank:
    ``ConvertTensorToTileOps`` lowers it 1:1 to ``pld.tile.remote_store``, so the
    value goes straight from on-core memory to the peer's window with no global-
    memory round-trip in between.

    .. code-block:: python

       @pl.jit
       def push(x: pl.Tensor[[16, 256], pl.FP32], win: pld.DistributedTensor[[16, 256], pl.FP32], peer):
           with pl.at(level=pl.Level.CORE_GROUP):
               scaled = pl.mul(x[0:16, 0:256], 2.0)
               pld.tensor.remote_store(scaled, win, peer, [0, 0])
               # ...then pld.system.notify() to release it to the peer.

    A ``src`` that is still resident in global memory at lowering time (e.g. a
    kernel parameter pushed unchanged) is auto-bridged with a ``tile.load``, so
    the op is total on its argument surface. Prefer :func:`pld.tensor.put` for a
    **bulk** global-memory transfer: TPUT streams through a staging tile and owns
    the ``chunk_rows`` / ``chunk_cols`` / ``pipeline`` knobs, so it is not bounded
    by what fits on-core.

    Args:
        src: Local 2-D :class:`pl.Tensor` value (dtype must match
            ``target.dtype``). A :class:`pld.DistributedTensor` is refused — a
            window-to-window transfer is :func:`put`'s job.
        target: Window-bound :class:`pld.DistributedTensor` destination
            (rank >= 2). The C++ verifier refuses a plain :class:`pl.Tensor`.
        peer: Peer rank index.
        offsets: Offsets into the remote slice, one per ``target`` dimension.
            The pushed region must fit inside ``target`` at these offsets.
        atomic: :class:`pld.AtomicType` selecting plain-store
            (``AtomicType.None_``, the default) vs atomic-add combine semantics
            on the peer's region (keyword-only).

    Returns:
        A side-effect-only :class:`ir.Call` (no SSA result for downstream use).
    """
    src_expr = _unwrap(src)
    target_expr = _unwrap(target)
    if not isinstance(target_expr, Expr) or not isinstance(target_expr.type, _ir.DistributedTensorType):
        got = (
            _ir.python_print_type(target_expr.type)
            if isinstance(target_expr, Expr)
            else type(target_expr).__name__
        )
        raise TypeError(
            f"pld.tensor.remote_store expects a DistributedTensor target (window-bound); got {got}"
        )
    if not isinstance(src_expr, Expr) or not isinstance(src_expr.type, _ir.TensorType):
        got = _ir.python_print_type(src_expr.type) if isinstance(src_expr, Expr) else type(src_expr).__name__
        raise TypeError(
            f"pld.tensor.remote_store expects a Tensor src (a tensor-level value); got {got}. "
            "In a tile-level kernel use pld.tile.remote_store; to push one window buffer into "
            "another use pld.tensor.put."
        )
    return _ir_tensor.remote_store(
        src_expr, target_expr, _unwrap(peer), _normalize_intlike(offsets), atomic=int(atomic)
    )


def put(
    dst: DistributedTensor,
    peer: IntLike,
    src: DistributedTensor | Tensor,
    dst_offsets: Sequence[IntLike] | None = None,
    src_offsets: Sequence[IntLike] | None = None,
    shape: Sequence[IntLike] | None = None,
    *,
    atomic: AtomicType = AtomicType.None_,
    chunk_rows: int = 0,
    chunk_cols: int = 0,
    pipeline: bool = False,
) -> Call:
    """Cross-rank put: write the local slice ``src`` into the peer rank's slice of ``dst``.

    Side-effect-only (the returned Call carries ``UnknownType``). Rewritten by
    ``ConvertTensorToTileOps`` to a ``tile.create``-allocated VEC staging tile plus
    a ``pld.tile.put`` call so the staging tile flows through PyPTO's memory
    allocator (required at ``--pto-level=level3``); backend codegen then emits
    inline peer-offset arithmetic + ``addptr`` + ``make_tensor_view`` +
    ``partition_view`` + ``TPUT`` against that pre-allocated tile. Both operands are GM/tensor-level
    window views (the staging tile is internal), so this is a ``pld.tensor`` op,
    paired with the GM-to-GM TGET rather than the tile-producing
    ``pld.tile.remote_load``.

    ``dst`` / ``peer`` / ``src`` are positional-or-keyword so the printed IR
    (which emits them positionally) round-trips through the parser; ``atomic``
    stays keyword-only because it lowers to an IR attr (printed as
    ``atomic=<int>``), mirroring ``pld.system.notify``'s ``op``.

    With no offsets/shape this writes the full local ``src`` slice to the full
    peer ``dst`` slice. Supplying ``dst_offsets``, ``src_offsets``, and
    ``shape`` narrows the transfer to matching subregions; all three must be
    provided together.

    Args:
        dst: Window-bound :class:`pld.DistributedTensor` destination (the peer
            rank's slice). The C++ verifier refuses a plain :class:`pl.Tensor`.
        peer: Peer rank index.
        src: Local source — either a :class:`pld.DistributedTensor` (window-
            bound) or a plain :class:`pl.Tensor`. Must share element type with
            ``dst``. Window membership is not required on the source side;
            TPUT only needs a readable local GM region.
        dst_offsets: Optional offsets into the peer ``dst`` slice.
        src_offsets: Optional offsets into the local ``src`` slice.
        shape: Optional static transfer shape. Required when either offset
            argument is provided.
        atomic: :class:`pld.AtomicType` selecting plain-store
            (``AtomicType.None_``, the default) vs atomic-add
            (``AtomicType.Add``) combine semantics (keyword-only).
            ``Add`` requires an fp32/bf16/fp16/int32/int16/int8 destination —
            TPUT lands its chunks through the same store pipe as ``pl.store``,
            so the hardware atomic-add dtypes apply. A bf16 destination is
            further Ascend910 (A2/A3) only; on Ascend950 use an fp32 window
            and cast after the reduction.
        chunk_rows: Optional VEC staging-tile row extent (keyword-only,
            ``0`` = full). Sizes the staging tile to a sub-tile of the flattened
            transfer (``rows`` = product of leading dims), so pto-isa TPUT
            auto-chunks the full transfer through it — transfers larger than UB
            no longer need to fit in one staging tile. Oversized values are
            clamped to the transfer extent.
        chunk_cols: Optional VEC staging-tile column extent (keyword-only,
            ``0`` = full innermost dim). Pairs with ``chunk_rows``.
        pipeline: Enable ping-pong double-buffering (keyword-only). When True,
            ``ConvertTensorToTileOps`` allocates two staging tiles and pto-isa
            TPUT overlaps TLOAD/TSTORE across chunks through them. Requires both
            ``chunk_rows`` and ``chunk_cols`` to be set (> 0).
    """
    _validate_chunk(chunk_rows, chunk_cols, "pld.tensor.put")
    _validate_pipeline(pipeline, chunk_rows, chunk_cols, "pld.tensor.put")
    dst_expr = _unwrap(dst)
    src_expr = _unwrap(src)
    if not isinstance(dst_expr, Expr) or not isinstance(dst_expr.type, _ir.DistributedTensorType):
        got = _ir.python_print_type(dst_expr.type) if isinstance(dst_expr, Expr) else type(dst_expr).__name__
        raise TypeError(f"pld.tensor.put expects a DistributedTensor dst (window-bound); got {got}")
    if not isinstance(src_expr, Expr) or not isinstance(
        src_expr.type, (_ir.TensorType, _ir.DistributedTensorType)
    ):
        got = _ir.python_print_type(src_expr.type) if isinstance(src_expr, Expr) else type(src_expr).__name__
        raise TypeError(f"pld.tensor.put expects a Tensor or DistributedTensor src; got {got}")
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tensor.put dst_offsets, src_offsets, and shape must be provided together")

    if not has_region:
        return _ir_tensor.put(
            dst_expr,
            _unwrap(peer),
            src_expr,
            atomic=atomic,
            chunk_rows=chunk_rows,
            chunk_cols=chunk_cols,
            pipeline=pipeline,
        )
    assert dst_offsets is not None
    assert src_offsets is not None
    assert shape is not None
    return _ir_tensor.put(
        dst_expr,
        _unwrap(peer),
        src_expr,
        dst_offsets=_normalize_intlike(dst_offsets),
        src_offsets=_normalize_intlike(src_offsets),
        shape=_normalize_intlike(shape),
        atomic=atomic,
        chunk_rows=chunk_rows,
        chunk_cols=chunk_cols,
        pipeline=pipeline,
    )


def get(
    dst: DistributedTensor | Tensor,
    peer: IntLike,
    src: DistributedTensor,
    dst_offsets: Sequence[IntLike] | None = None,
    src_offsets: Sequence[IntLike] | None = None,
    shape: Sequence[IntLike] | None = None,
    *,
    chunk_rows: int = 0,
    chunk_cols: int = 0,
    pipeline: bool = False,
) -> Call:
    """Cross-rank get: read the peer rank's slice of ``src`` into local ``dst``.

    Side-effect-only (the returned Call carries ``UnknownType``). Semantically
    equivalent to ``remote_load + store`` but represented as one tensor-level
    bulk communication op. Lowers to inline peer-offset arithmetic + ``addptr`` +
    ``make_tensor_view`` + ``partition_view`` + a synthesised VEC staging tile +
    ``TGET`` at codegen.

    With no offsets/shape this reads the full peer ``src`` slice into the full
    local ``dst`` slice. Supplying ``dst_offsets``, ``src_offsets``, and
    ``shape`` narrows the transfer to matching subregions; all three must be
    provided together.

    Args:
        dst: Local destination — either a window-bound
            :class:`pld.DistributedTensor` or a plain :class:`pl.Tensor`.
            TGET only needs a writable local GM region to receive into;
            window membership is not required on the destination side.
        peer: Peer rank index.
        src: Peer rank's window-bound :class:`pld.DistributedTensor` source.
        dst_offsets: Optional offsets into the local ``dst`` slice.
        src_offsets: Optional offsets into the peer ``src`` slice.
        shape: Optional static transfer shape. Required when either offset
            argument is provided.
        chunk_rows: Optional VEC staging-tile row extent (keyword-only,
            ``0`` = full) sizing the staging tile to a sub-tile of the flattened
            transfer so pto-isa TGET auto-chunks the full transfer through it.
            Oversized values are clamped to the transfer extent.
        chunk_cols: Optional VEC staging-tile column extent (keyword-only,
            ``0`` = full innermost dim). Pairs with ``chunk_rows``.
        pipeline: Enable ping-pong double-buffering (keyword-only). When True,
            ``ConvertTensorToTileOps`` allocates two staging tiles and pto-isa
            TGET overlaps TLOAD/TSTORE across chunks through them. Requires both
            ``chunk_rows`` and ``chunk_cols`` to be set (> 0).

    Returns:
        The underlying IR Call.
    """
    _validate_chunk(chunk_rows, chunk_cols, "pld.tensor.get")
    _validate_pipeline(pipeline, chunk_rows, chunk_cols, "pld.tensor.get")
    dst_expr = _unwrap(dst)
    src_expr = _unwrap(src)
    if not isinstance(dst_expr, Expr) or not isinstance(
        dst_expr.type, (_ir.TensorType, _ir.DistributedTensorType)
    ):
        got = _ir.python_print_type(dst_expr.type) if isinstance(dst_expr, Expr) else type(dst_expr).__name__
        raise TypeError(f"pld.tensor.get expects a Tensor or DistributedTensor dst; got {got}")
    if not isinstance(src_expr, Expr) or not isinstance(src_expr.type, _ir.DistributedTensorType):
        got = _ir.python_print_type(src_expr.type) if isinstance(src_expr, Expr) else type(src_expr).__name__
        raise TypeError(f"pld.tensor.get expects a DistributedTensor src (window-bound); got {got}")
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tensor.get dst_offsets, src_offsets, and shape must be provided together")

    if not has_region:
        return _ir_tensor.get(
            dst_expr,
            _unwrap(peer),
            src_expr,
            chunk_rows=chunk_rows,
            chunk_cols=chunk_cols,
            pipeline=pipeline,
        )
    assert dst_offsets is not None
    assert src_offsets is not None
    assert shape is not None
    return _ir_tensor.get(
        dst_expr,
        _unwrap(peer),
        src_expr,
        dst_offsets=_normalize_intlike(dst_offsets),
        src_offsets=_normalize_intlike(src_offsets),
        shape=_normalize_intlike(shape),
        chunk_rows=chunk_rows,
        chunk_cols=chunk_cols,
        pipeline=pipeline,
    )


def put_async(
    dst: DistributedTensor,
    peer: IntLike,
    src: Tensor | DistributedTensor,
    dst_offsets: Sequence[IntLike] | None = None,
    src_offsets: Sequence[IntLike] | None = None,
    shape: Sequence[IntLike] | None = None,
    *,
    engine: CommEngine = CommEngine.URMA,
) -> DistributedTensor:
    """Asynchronously write the local ``src`` into the peer rank's ``dst`` slice.

    ``dst`` must be a window-bound :class:`DistributedTensor`; ``src`` may be
    a plain :class:`Tensor` or a distributed tensor from another domain.
    The caller supplies memory accessible to URMA; no registration or staging is added.

    Returns ``dst`` (the result aliases the destination). Returning does **not**
    mean the transfer completed: completion is owned by the enclosing task and
    rides the producer ``InOut`` -> consumer ``In`` dependency. The user must
    pass ``dst`` as an ``InOut`` producer parameter and let a later task consume
    it as ``In``.

    ``engine`` is a compile-time kwarg; V1 accepts
    :attr:`pld.CommEngine.URMA` only; other types are rejected before integer
    conversion. A constant ``peer`` must be non-negative. Offsets and shape,
    when supplied, must be provided together and describe a contiguous GM
    range: skip leading singleton transfer dimensions, then require every
    dimension after the first non-singleton to span its full extent.

    .. warning::

       This dependency gate does not yet enforce completion: task-completion
       integration (the enclosing task releasing the consumer) is still
       pending (see ``docs/en/dev/distributed_ops.md``). A consumer scheduled
       this way may run before the transfer lands. Do not rely on this
       pattern for correctness until that integration ships.
    """
    (dst_expr,) = _unwrap_distributed_tensors("pld.tensor.put_async", dst=dst)
    src_expr = _unwrap(src)
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tensor.put_async dst_offsets, src_offsets, and shape must be provided together")
    if not has_region:
        call = _ir_tensor.put_async(dst_expr, _unwrap(peer), src_expr, engine=engine)
    else:
        assert dst_offsets is not None
        assert src_offsets is not None
        assert shape is not None
        call = _ir_tensor.put_async(
            dst_expr,
            _unwrap(peer),
            src_expr,
            _normalize_intlike(dst_offsets),
            _normalize_intlike(src_offsets),
            _normalize_intlike(shape),
            engine=engine,
        )
    return DistributedTensor(expr=call)


def put_async_event(
    dst: DistributedTensor,
    peer: IntLike,
    src: Tensor,
    session: AsyncSession,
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
        The destination alias and its completion event. Complete each waitable event exactly
        once. RDMA requires defer_wait_event. Synchronize ranks before reading the peer window.
    """
    (dst_expr,) = _unwrap_distributed_tensors("pld.tensor.put_async_event", dst=dst)
    call = _ir_tensor.put_async_event(
        dst_expr,
        _unwrap(peer),
        _unwrap(src),
        _unwrap(session),
        cqe_policy=cqe_policy,
        submit_mode=submit_mode,
        batch_size=batch_size,
    )
    return _wrap_async_transfer_result(dst, call)


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _migrate_get_session(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    # Explain the old implicit form without making session optional in the typed API.
    @wraps(fn)
    def checked(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if (len(args) < 4 and "session" not in kwargs) or "engine" in kwargs:
            raise TypeError(
                "pld.tensor.get_async_event requires session=s. Create "
                "s = pld.system.make_session(pld.get_comm_ctx(src), engine=pld.CommEngine.URMA) "
                "and call pld.tensor.get_async_event(dst, peer, src, session=s)."
            )
        return fn(*args, **kwargs)

    return checked


@_migrate_get_session
def get_async_event(
    dst: TensorT,
    peer: IntLike,
    src: DistributedTensor,
    session: AsyncSession,
    *,
    cqe_policy: UrmaCqePolicy | None = None,
    submit_mode: AsyncSubmitMode | None = None,
    batch_size: int | None = None,
) -> tuple[TensorT, AsyncEvent]:
    """Submit a single-peer GET from a remote window into a dense local GM view.

    With URMA, dst may be ordinary device memory or a window in any communication
    domain. With RDMA, both endpoints must be registered DistributedTensor windows
    in the same RDMA-only DEVICE domain.
    Create the session from the remote source window. Check wait_event before reading
    dst in this kernel, or defer completion and let a dependent task read it.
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
    (src_expr,) = _unwrap_distributed_tensors("pld.tensor.get_async_event", src=src)
    call = _ir_tensor.get_async_event(
        _unwrap(dst),
        _unwrap(peer),
        src_expr,
        _unwrap(session),
        cqe_policy=cqe_policy,
        submit_mode=submit_mode,
        batch_size=batch_size,
    )
    return _wrap_async_transfer_result(dst, call)


def get_async(
    dst: TensorT,
    peer: IntLike,
    src: DistributedTensor,
    dst_offsets: Sequence[IntLike] | None = None,
    src_offsets: Sequence[IntLike] | None = None,
    shape: Sequence[IntLike] | None = None,
    *,
    engine: CommEngine = CommEngine.URMA,
) -> TensorT:
    """Asynchronously read the peer rank's ``src`` slice into local ``dst``.

    ``src`` must be a window-bound :class:`DistributedTensor`; ``dst`` may be
    a plain :class:`Tensor` or a distributed tensor from another domain.
    The caller supplies memory accessible to URMA; no registration or staging is added.

    Returns ``dst`` (the result aliases the destination). Returning does **not**
    mean the data has arrived: completion is owned by the enclosing task and
    rides the producer ``InOut`` -> consumer ``In`` dependency. A local consumer
    may read the fetched data only after that dependency is released.

    ``engine`` is a compile-time kwarg; V1 accepts
    :attr:`pld.CommEngine.URMA` only; other types are rejected before integer
    conversion. A constant ``peer`` must be non-negative. Offsets and shape,
    when supplied, must be provided together and describe a contiguous GM
    range: skip leading singleton transfer dimensions, then require every
    dimension after the first non-singleton to span its full extent.

    .. warning::

       This dependency gate does not yet enforce completion: task-completion
       integration (the enclosing task releasing the consumer) is still
       pending (see ``docs/en/dev/distributed_ops.md``). A consumer scheduled
       this way may run before the transfer lands. Do not rely on this
       pattern for correctness until that integration ships.
    """
    (src_expr,) = _unwrap_distributed_tensors("pld.tensor.get_async", src=src)
    dst_expr = _unwrap(dst)
    has_region = dst_offsets is not None or src_offsets is not None or shape is not None
    if has_region and (dst_offsets is None or src_offsets is None or shape is None):
        raise ValueError("pld.tensor.get_async dst_offsets, src_offsets, and shape must be provided together")
    if not has_region:
        call = _ir_tensor.get_async(dst_expr, _unwrap(peer), src_expr, engine=engine)
    else:
        assert dst_offsets is not None
        assert src_offsets is not None
        assert shape is not None
        call = _ir_tensor.get_async(
            dst_expr,
            _unwrap(peer),
            src_expr,
            _normalize_intlike(dst_offsets),
            _normalize_intlike(src_offsets),
            _normalize_intlike(shape),
            engine=engine,
        )
    return dst.__class__(expr=call)


@overload
def allreduce(
    target: DistributedTensor,
    *,
    op: ReduceOp = ReduceOp.Sum,
    mode: str = "mesh",
    core_num: int = 1,
) -> DistributedTensor: ...


@overload
def allreduce(
    target: DistributedTensor,
    signal: DistributedTensor,
    *,
    op: ReduceOp = ReduceOp.Sum,
    mode: str = "mesh",
    core_num: IntLike = 1,
) -> DistributedTensor: ...


def allreduce(
    target: DistributedTensor,
    signal: DistributedTensor | object = _ALLREDUCE_SIGNAL_MISSING,
    *,
    op: ReduceOp = ReduceOp.Sum,
    mode: str = "mesh",
    core_num: IntLike = 1,
) -> DistributedTensor:
    """In-place cross-rank allreduce of a window-bound DistributedTensor.

    After this call returns, every rank's slice of ``target`` holds the
    reduced value. Mirrors :func:`pl.store`'s rebind idiom — users assign the
    result back to the same name:

    .. code-block:: python

        # CHIP orchestration, four AIV blocks per rank.
        pub = pld.tensor.allreduce(pub, sig, op=pld.ReduceOp.Sum, core_num=4)

        # InCore ring with a dedicated ring signal.
        pub = pld.tensor.allreduce(pub, ring_sig, op=pld.ReduceOp.Sum, mode="ring")

        # HOST mesh can omit the signal.
        pub = pld.tensor.allreduce(pub, op=pld.ReduceOp.Sum)

    **Mesh signals.** HOST and CHIP use an INT32 window of shape
    ``[NR, S]`` with a constant ``S >= core_num``. A rank-1 ``[NR]`` signal is
    also valid for one block. InCore uses ``[NR, 1]``. Allocate data and signal
    in separate buffers. Zero-initialize the signal once and reuse it across
    ordered calls, including loop iterations. All ranks must agree on the call
    sequence, shapes, reduction and block count.

    **CHIP orchestration.** Use full, contiguous data and signal windows.
    Mesh supports up to 16 ranks. Ring supports FP32 Sum for 2 to 16 ranks.
    For ``P`` ranks, CHIP ring requires a static INT32 signal of shape
    ``[2*(P-1)+1, P*S]`` with ``S >= core_num``. Each block owns a separate
    group of ``P`` columns in every row. Each call launches one AIV task
    that distributes 256-element tiles cyclically across its blocks,
    restarting the distribution within each rank chunk for ring.

    .. seealso::

        :func:`alloc_window_buffer` and :func:`window` for buffer allocation
        and view creation.

    .. rubric:: Implementation Notes

    LowerCompositeOps expands the explicit-signal InCore form into either:
    (a) a notify/wait ready barrier followed by UB-sized
    remote_load+accumulate/store chunks for ``mode="mesh"`` (default); or
    (b) the NCCL-style 2(P-1)-step
    chunked reduce-scatter + allgather ring schedule for ``mode="ring"``.
    In both modes the kernel sees only the lowered primitives.
    For HOST mesh calls that omit ``signal``, the compiler hoists a shared
    INT32 window outside loops and sizes it for the widest launch on that
    data buffer.

    InCore ring uses ``[2 * (NR - 1), NR]`` with a static rank count. HOST
    ring uses the same ``[2 * NR - 1, NR * S]`` layout as CHIP. Give each
    layout its own signal. The shared kernel checks the bound domain size
    before the first barrier and reports invalid signal layouts as errors.

    InCore processes fully valid packed mesh targets as a linear stream in
    chunks of at most 16 KiB. For statically known smaller targets,
    the physical chunk width shrinks to the smallest 32-byte-aligned width that
    covers the target. The final chunk uses ``valid_shape`` so arbitrary element
    counts do not read or store past the end.

    See ``docs/en/dev/distributed_ops.md`` and
    ``docs/en/dev/passes/15-lower_composite_ops.md`` for InCore mesh
    partial-valid and symbolic-extent target constraints.

    **Signal reuse.** Each call starts at generation 1. Each barrier adds
    one credit per peer and waits for the current generation with ``WaitGe``.
    The epilogue subtracts this call's credits with ``AtomicAdd``, preserving
    any credits already sent by a faster peer for the next call.

    InCore mesh uses one ready barrier followed by one barrier per reduced
    chunk before storing it. Each InCore ring subchunk uses a pair of
    barriers for readiness and read completion in each round. The epilogue
    subtracts ``2 * chunk_count`` credits per peer in each round's signal row.

    InCore ring first views a packed ND target as one linear stream, then
    traverses each segment in physical subchunks of at most 16 KiB. FP32 uses
    balanced logical segment boundaries. FP16 aligns every non-empty segment
    start and remote tail span to 32 bytes while restoring the logical
    ``valid_shape`` before reduction and store. This also covers ``SIZE < NR``
    without changing the packed public layout or dropping elements.

    A call aborted by an error or timeout may leave credits on the signal.
    Release the affected domain and reinitialize it before the next dispatch.

    Args:
        target: Window-bound :class:`pld.DistributedTensor` holding per-rank
            FP16 or FP32 data. The C++ verifier refuses a plain
            :class:`pl.Tensor` and unsupported dtypes.
        signal: Window-bound INT32 :class:`pld.DistributedTensor`. Required
            for CHIP, InCore and HOST ring. Only HOST mesh may omit it.
        op: :class:`pld.ReduceOp` selecting element-wise ``Sum``, ``Max``,
            ``Min``, or ``Prod`` (keyword-only). Defaults to
            :attr:`pld.ReduceOp.Sum`.
        mode: Algorithm selector (keyword-only). ``"mesh"`` (default) uses
            direct exchange. ``"ring"`` runs reduce-scatter followed by
            allgather. HOST and CHIP ring support only FP32 Sum.
        core_num: AIV blocks per rank for HOST and CHIP mesh or ring.
            A static count must be a positive Python integer (default 1).
            CHIP also accepts a runtime ``pl.Scalar[pl.INT16]``. Ensure any
            explicit conversion fits INT16. All ranks must use the same count.
            A width that folds to a nonpositive constant is rejected. A
            nonpositive value at runtime skips the task and preserves the input.
            Reserve enough signal lanes for the widest planned launch and stay
            within the AIV capacity. InCore requires 1. InCore collectives in a multi-block
            :func:`pl.spmd` launch are rejected at compile time.

    Returns:
        The rebound :class:`pld.DistributedTensor` view of ``target`` —
        identical shape / dtype / window-buffer binding, post-reduce content.
    """
    if signal is _ALLREDUCE_SIGNAL_MISSING:
        if not isinstance(core_num, int):
            raise TypeError("pld.tensor.allreduce with a runtime core_num requires an explicit CHIP signal")
        # Host signal synthesis produces a mesh-shaped [world_size, core_num]
        # signal. Ring mode needs a different layout, so it must be
        # passed explicitly — reject the synthesized-signal path for it.
        if mode != "mesh":
            raise ValueError(
                f'pld.tensor.allreduce mode="{mode}" requires an explicit signal; '
                "host signal synthesis only supports mesh mode. Pass a window-bound "
                'signal, e.g. pld.tensor.allreduce(target, signal, mode="ring").'
            )
        (target_expr,) = _unwrap_distributed_tensors("pld.tensor.allreduce", target=target)
        call = _ir_tensor.allreduce(target_expr, op=op, core_num=core_num)
        return DistributedTensor(expr=call)
    if signal is None:
        raise TypeError(
            "pld.tensor.allreduce signal cannot be None; omit the signal argument for host synthesis"
        )

    target_expr, signal_expr = _unwrap_distributed_tensors(
        "pld.tensor.allreduce", target=target, signal=signal
    )
    call = _ir_tensor.allreduce(target_expr, signal_expr, op, mode=mode, core_num=_unwrap(core_num))
    return DistributedTensor(expr=call)


def barrier(
    signal: DistributedTensor,
) -> DistributedTensor:
    """Cross-rank barrier synchronisation.

    Blocks until all ranks in the comm group have reached the barrier.
    Uses a window-bound INT32 ``signal`` tensor for cross-rank
    synchronisation.  LowerCompositeOps expands this
    into a notify-all / wait-all sequence.

    .. code-block:: python

        sig = pld.tensor.barrier(sig)

    **Reusable across calls** — see :func:`allreduce` for the shared
    self-clearing credit-barrier protocol. Each call is a stateless cycle
    that restarts at generation 1, so ``sig`` may be reused for back-to-back
    barriers, including inside ``for`` / ``while`` / ``if``.

    Args:
        signal: Window-bound INT32 :class:`pld.DistributedTensor` whose
            shape provides one cell per rank — rank-1 ``[world_size]`` or
            rank-2 ``[world_size, 1]``.

    Returns:
        The rebound :class:`pld.DistributedTensor` view of ``signal``.
    """
    signal_expr: Expr
    (signal_expr,) = _unwrap_distributed_tensors("pld.tensor.barrier", signal=signal)
    call = _ir_tensor.barrier(signal_expr)
    return DistributedTensor(expr=call)


def broadcast(
    target: DistributedTensor,
    signal: DistributedTensor,
    *,
    root: int,
    core_num: int = 1,
) -> DistributedTensor:
    """Broadcast root rank's data to all ranks.

    After this call returns, every rank's slice of ``target`` holds
    root's data.  Uses a window-bound INT32 ``signal`` tensor for the
    cross-rank barrier.

    **Signal shape:** host builtins require rank-1 ``[world_size]`` (only
    when ``core_num=1``) or rank-2 ``[world_size, signal_stride]`` with
    ``signal_stride >= core_num`` (one lane per AIV block). InCore composites
    take rank-2 ``[nranks, 1]`` -- the rank count may be dynamic.

    .. code-block:: python

        # Root stages data; non-root skip.
        if my_rank == ROOT_RANK:
            data = pl.store(local, [0, 0], data)
        data = pld.tensor.broadcast(data, sig, root=ROOT_RANK)
        # Every rank now has root's data in data[0, 0:SIZE].

    Args:
        target: Window-bound :class:`pld.DistributedTensor` holding per-rank
            data.  Root must stage its data before the call; non-root slots
            are ignored on input.
        signal: Window-bound INT32 :class:`pld.DistributedTensor` for the
            cross-rank barrier — rank-1 ``[world_size]`` or rank-2
            ``[world_size, signal_stride]``.  Reusable across calls — see
            :func:`allreduce` for the shared barrier protocol.
        root: Root rank index (int, keyword-only).  Must be non-negative.
            On the HOST path with an explicit static device subset, ``root``
            must also be a valid rank of that subset (``root <``
            participating device count) — checked once the subset size is
            known during ``LowerHostTensorCollectives``.  Not checked at
            compile time for the fully-dynamic "all device" domain, since no
            device count is known there.
        core_num: Number of AIV blocks used by a HOST broadcast builtin
            (keyword-only). Must be a positive compile-time Python integer and
            may not exceed the configured backend's AIV core count. Defaults
            to 1 (the HOST multi-core path, mirroring allreduce). InCore
            calls must keep this value at 1; an InCore collective inside a
            multi-block :func:`pl.spmd` launch is rejected at compile time.

    Returns:
        The rebound :class:`pld.DistributedTensor` view of ``target``.
    """
    core_num = _validate_core_num(core_num, "pld.tensor.broadcast")

    target_expr, signal_expr = _unwrap_distributed_tensors(
        "pld.tensor.broadcast", target=target, signal=signal
    )
    call = _ir_tensor.broadcast(target_expr, signal_expr, root, core_num=core_num)
    return DistributedTensor(expr=call)


def allgather(
    local_data: Tensor | DistributedTensor,
    target: DistributedTensor,
    signal: DistributedTensor,
    *,
    engine: CommEngine = CommEngine.Default,
    core_num: int = 1,
) -> DistributedTensor:
    """All-gather: gather data from all ranks (push-based).

    Unified 3-arg form: ``pld.tensor.allgather(local_data, target, signal)``.
    ``local_data`` is this rank's single ``[1, SIZE]`` chunk; every rank pushes it
    into every peer's ``target`` row ``my_rank`` via TPUT, then synchronises
    with a notify/wait barrier.  Returns ``target`` in-place (window-as-result
    — same idiom as ``all_to_all`` / ``reduce_scatter`` / ``broadcast``).

    ``local_data`` must be a DIFFERENT buffer from ``target`` — never pass the same
    window for both.  On the HOST path ``local_data`` is a ``[1, SIZE]`` staging
    window populated by an earlier publish step; on the InCore path it is a
    plain :class:`pl.Tensor` ``[1, SIZE]`` — both are accepted.  HOST vs InCore
    is a function-context property resolved by the lowering passes.

    **Signal shape:** host builtins require rank-1 ``[world_size]`` (only
    when ``core_num=1``) or rank-2 ``[world_size, signal_stride]`` with
    ``signal_stride >= core_num`` (one lane per AIV block). InCore composites
    take rank-2 ``[nranks, 1]`` -- the rank count may be dynamic.

    Ascend950 CHIP BF16 allgather supports ``CCU_SCHED`` for direct peer HBM writes
    and ``CCU_MS`` for CCU MS staging, for 2..64 ranks.
    All operands must be full contiguous windows in one domain; input is
    ``[1, SIZE]``, target ``[NR, SIZE]``, and signal INT32 ``[NR, 1]``.

    Args:
        engine: ``CommEngine.Default``, ``CommEngine.CCU_SCHED`` or ``CommEngine.CCU_MS``.
            The CCU engines require CHIP orchestration.
        local_data: This rank's single chunk — ``[1, SIZE]`` :class:`pl.Tensor`
            (InCore) or ``[1, SIZE]`` :class:`pld.DistributedTensor` staging
            window (HOST).  Must differ from ``target``.
        target: :class:`pld.DistributedTensor` ``[NR, SIZE]`` result window.
            After the call, ``target[src, :]`` holds the chunk from rank
            ``src``.
        signal: Window-bound INT32 :class:`pld.DistributedTensor` barrier
            tensor. For the default engine, rank-1 ``[world_size]`` or rank-2
            ``[world_size, signal_stride]`` with ``signal_stride >= core_num``;
            reusable across calls — see :func:`allreduce` for the shared
            barrier protocol. CCU engines (``CCU_SCHED`` / ``CCU_MS``) require
            ``[NR, 1]`` in the selected mode's domain for task ordering; CCU
            channels provide the cross-rank handshake.
        core_num: Number of AIV blocks used by a HOST allgather builtin
            (keyword-only). Must be a positive compile-time Python integer and
            may not exceed the configured backend's AIV core count. Defaults
            to 1. The HOST multi-core path partitions the destination peer
            range across AIV blocks and uses a per-block end barrier.
            InCore calls must keep this at 1; an InCore collective inside a
            multi-block :func:`pl.spmd` launch is rejected at compile time.

    Returns:
        The ``target`` :class:`pld.DistributedTensor` (window-as-result).
    """
    core_num = _validate_core_num(core_num, "pld.tensor.allgather")

    target_expr, signal_expr = _unwrap_distributed_tensors(
        "pld.tensor.allgather", target=target, signal=signal
    )
    input_expr = _unwrap(local_data)
    call = _ir_tensor.allgather(input_expr, target_expr, signal_expr, engine=engine, core_num=core_num)
    return DistributedTensor(expr=call)


def reduce_scatter(
    target: DistributedTensor,
    signal: DistributedTensor,
    *,
    op: ReduceOp = ReduceOp.Sum,
    core_num: int = 1,
) -> DistributedTensor:
    """Reduce-scatter: reduce chunks across ranks, one reduced chunk per rank.

    ``target`` has shape [NR, SIZE] — one row per chunk.  Each rank must
    stage all NR chunks before calling::

        for j in range(nranks):
            data = pl.store(chunk_j, [j, 0], data)
        data = pld.tensor.reduce_scatter(data, sig, op=pld.ReduceOp.Sum)
        # data[my_rank, 0:SIZE] now holds this rank's reduced chunk.

    **Signal shape:** host builtins require rank-1 ``[world_size]`` (only
    when ``core_num=1``) or rank-2 ``[world_size, signal_stride]`` with
    ``signal_stride >= core_num`` (one lane per AIV block). InCore composites
    take rank-2 ``[nranks, 1]`` -- the rank count may be dynamic.

    Args:
        target: Window-bound :class:`pld.DistributedTensor` of shape
            [NR, SIZE].  Each rank stages all NR chunks, one per row.
        signal: Window-bound INT32 :class:`pld.DistributedTensor` for
            the cross-rank barrier — rank-1 ``[world_size]`` or rank-2
            ``[world_size, signal_stride]``.  Reusable across calls (2
            credits per call per lane — ready + post-reduce) — see
            :func:`allreduce` for the shared barrier protocol.
        op: :class:`pld.ReduceOp` (keyword-only).  ``Sum``, ``Max``, ``Min``,
            or ``Prod`` on the InCore rail; the HOST builtin rail lowers
            ``Sum`` only.
        core_num: Number of AIV blocks used by a HOST reduce_scatter builtin
            (keyword-only). Must be a positive compile-time Python integer and
            may not exceed the configured backend's AIV core count. Defaults
            to 1 (the HOST multi-core path, mirroring allreduce). InCore
            calls must keep this value at 1; an InCore collective inside a
            multi-block :func:`pl.spmd` launch is rejected at compile time.

    Returns:
        The rebound :class:`pld.DistributedTensor` — rank r's row
        [r, 0:SIZE] holds the reduced chunk r.
    """
    core_num = _validate_core_num(core_num, "pld.tensor.reduce_scatter")

    target_expr, signal_expr = _unwrap_distributed_tensors(
        "pld.tensor.reduce_scatter", target=target, signal=signal
    )
    call = _ir_tensor.reduce_scatter(target_expr, signal_expr, op, core_num=core_num)
    return DistributedTensor(expr=call)


def all_to_all(
    input: Tensor | DistributedTensor,
    target: DistributedTensor,
    signal: DistributedTensor,
    *,
    core_num: int = 1,
) -> DistributedTensor:
    """All-to-all: symmetric personalized exchange (push-based).

    3-arg form: ``pld.tensor.all_to_all(input, target, signal)``.
    Every rank pushes its per-destination chunks directly to every peer's
    ``target`` window via TPUT, then synchronises with a notify/wait
    barrier.  Returns ``target`` in-place (window-as-result — same idiom as
    ``reduce_scatter`` / ``broadcast``).

    ``input`` must be a DIFFERENT buffer from ``target`` — never pass the same
    window for both.  For the HOST-level builtin dispatch, ``input`` is
    typically a second window (e.g. a :class:`pld.DistributedTensor` staged
    by an earlier InCore step) rather than the InCore composite's plain
    :class:`pl.Tensor` — both are accepted.

    **Signal shape:** host builtins require rank-1 ``[world_size]`` (only
    when ``core_num=1``) or rank-2 ``[world_size, signal_stride]`` with
    ``signal_stride >= core_num`` (one lane per AIV block). InCore composites
    take rank-2 ``[nranks, 1]`` -- the rank count may be dynamic.

    Args:
        input: [NR, SIZE] Tensor or DistributedTensor with per-destination
            chunks, distinct from ``target``.  ``input[dest, :]`` is the
            chunk destined for rank ``dest``.
        target: :class:`pld.DistributedTensor` [NR, SIZE] window that receives
            the result in-place.  After the call,
            ``target[src, :]`` holds the chunk received from rank ``src``.
        signal: :class:`pld.DistributedTensor` [NR, 1] INT32 barrier —
            rank-1 ``[world_size]`` or rank-2
            ``[world_size, signal_stride]`` with
            ``signal_stride >= core_num``.  Reusable
            across calls — see :func:`allreduce` for the shared barrier
            protocol.
        core_num: Number of AIV blocks used by a HOST all_to_all builtin
            (keyword-only). Must be a positive compile-time Python integer and
            may not exceed the configured backend's AIV core count. Defaults
            to 1. The HOST multi-core path partitions the destination peer
            range across AIV blocks and uses a per-block end barrier.
            InCore calls must keep this at 1; an InCore collective inside a
            multi-block :func:`pl.spmd` launch is rejected at compile time.

    Returns:
        The ``target`` :class:`pld.DistributedTensor` (window-as-result).
    """
    core_num = _validate_core_num(core_num, "pld.tensor.all_to_all")

    target_expr, signal_expr = _unwrap_distributed_tensors(
        "pld.tensor.all_to_all", target=target, signal=signal
    )
    input_expr = _unwrap(input)
    call = _ir_tensor.all_to_all(input_expr, target_expr, signal_expr, core_num=core_num)
    return DistributedTensor(expr=call)


def all_to_all_v(
    input: Tensor | DistributedTensor,
    target: DistributedTensor,
    signal: DistributedTensor,
    send_counts: Tensor | DistributedTensor,
    recv_counts: DistributedTensor,
    *,
    core_num: IntLike = 1,
) -> DistributedTensor:
    """All-to-all: variable-size personalized exchange (push-based, window-as-result).

    5-arg form: ``pld.tensor.all_to_all_v(input, target, signal, send_counts,
    recv_counts)``.

    Each rank pushes ``clamp(send_counts[dest], 0, MAX_RECV)`` rows to peer
    ``dest`` — the counts are read at runtime, so they may be data-dependent
    (e.g. MoE tokens per expert), and they **do** set the transfer size, so
    padding up to the capacity never crosses the wire.  Mirrors the symmetric
    ``pld.tensor.all_to_all`` otherwise: rows are pushed into a flat 2D staging
    window via ``pld.tile.put``, and the window is returned so the caller can
    read back via ``pl.load``.  There is no built-in read-back phase — the user
    writes the read-back loop in the InCore function.

    ``input`` is a flat 2D [NR*MAX_RECV, SIZE] Tensor or DistributedTensor whose
    rows ``dest*MAX_RECV .. dest*MAX_RECV + send_counts[dest] - 1`` hold the
    chunk for peer ``dest``.  ``target`` is a flat 2D DistributedTensor
    [NR*MAX_RECV, SIZE] — the staging window that doubles as the result;
    rank ``src``'s rows land at ``src*MAX_RECV ...``.

    ``MAX_RECV = target.shape[0] // NR`` is the compile-time per-peer
    *capacity*: it fixes the row-index arithmetic so a receiver can locate each
    sender's block without knowing that sender's count.  It is **not** the
    transfer size — the transfer extent is the runtime ``[rows, SIZE]``, where
    ``rows = clamp(send_counts[dest], 0, MAX_RECV)``.

    The clamp is two-sided.  A count above ``MAX_RECV`` is capped so it cannot
    push into the next destination's slice; a **negative** count is floored at
    ``0``, and since the published value is that same clamped count, a negative
    ``send_counts[dest]`` publishes ``recv_counts = 0`` rather than the negative
    number.

    Rows beyond a sender's count are **not written at all** — they no longer
    cross the wire.  As with ``MPI_Alltoallv``, the receiver must not read past
    its published ``recv_counts`` entry.

    .. warning::

       Trim to ``recv_counts`` **before** doing arithmetic over the capacity
       block.  The untouched tail is *uninitialised* and may decode as **NaN or
       Inf** — not merely as a wrong-but-finite value.  Code that reduces or
       otherwise computes across the dense ``[NR*MAX_RECV, SIZE]`` block and
       masks by ``recv_counts`` afterwards will propagate NaN into
       otherwise-valid rows.  Mask first, then compute.

    The recvcounts side is a peer-to-peer pull on the builtin rails: each rank
    stages its own ``send_counts`` vector into its window, and after Barrier A
    the kernel reads the ONE word it needs from every peer's window —
    ``recv_counts[src, 0] = clamp(send_counts_of[src][my_rank], 0, MAX_RECV)``
    — with a single non-cacheable scalar read (no bulk transfer, so the
    ``[NR]`` INT32 vector is all the buffer needs). The exchange is gated by a
    TWO-ROUND credit barrier: Barrier A certifies every rank staged its counts
    AND finished consuming the previous invocation's receive window; Barrier B
    certifies every peer read this rank's counts and pushed its payload, so
    returning — and restaging counts for the next call — is safe. The InCore
    composite rail atomically resets its own receive counts and announces
    readiness to all peers. It then waits for each non-self destination before
    publishing a positive ``clamp(send_counts[dest], 0, MAX_RECV)`` into that
    destination's ``recv_counts[my_rank, 0]`` via ``pld.system.notify``
    (AtomicAdd) and pushing payload; it need not wait for every destination
    before starting a send. Zero-row destinations retain the receiver's reset
    count without a publication or payload transfer. A final completion barrier
    follows. Atomic updates prevent adjacent count cells from
    clobbering each other through whole-cache-line write-back. Either way,
    after the call ``recv_counts[src, 0]`` tells this rank
    how many rows ``src`` sent — which is also exactly how many were
    transferred — so use that count to know where to stop reading. This is the
    MPI_Alltoallv recvcounts side. A second call on the same windows must be
    ordered after the first call's local consumer: the receive window is
    overwritten in place.

    The barrier ``signal`` uses self-clearing credits: each call adds
    +1 per round to every peer's slot (wait thresholds 1, then 2) and subtracts
    2 per local slot at the end — never a reset, and never "wait for 1 twice" —
    so back-to-back calls on the same buffer stay ordered. Zero-initialise it
    once and do not reset it. InCore calls inside ``for``/``while`` loops are
    supported when every rank executes the same collective sequence. HOST
    orchestrators reject such loops because loop-carried comm-domain window
    lifetime management is not modeled.

    Args:
        input: Flat 2D Tensor or DistributedTensor [NR*MAX_RECV, SIZE] with
            per-destination chunks (e.g. a window published by a preceding
            exchange).
        target: :class:`pld.DistributedTensor` [NR*MAX_RECV, SIZE] —
            flat 2D staging window (InOut); returned as the result.
        signal: INT32 barrier view [P, S] (InOut). P must equal the number of ranks in
            the target communication domain. Provide at least one column per launched block.
        send_counts: INT32 [NR] or [NR, 1] rows-per-destination counts (Input).
            A plain :class:`pl.Tensor` or a window-bound
            :class:`pld.DistributedTensor` (e.g. counts published by a
            preceding exchange). On the builtin rails it must be window-bound:
            peers read this rank's ``[my_rank]`` word with one scalar
            (non-cacheable) read, so the ``[NR]`` INT32 vector is all the
            buffer needs.
        recv_counts: :class:`pld.DistributedTensor` INT32 [NR, 1] — after the
            call, ``recv_counts[src, 0]`` holds how many rows ``src`` actually
            sent here, and how many were transferred — the count is clamped
            to ``[0, MAX_RECV]``, so a negative input publishes ``0`` (InOut).
        core_num: Requested AIV block *limit* ``L`` for the managed CHIP/L2 or
            HOST rail — a maximum, not a promise: the admitted block count
            ``B`` is computed at the entry (``CalAllToAllVBlocks``) and may be
            less than ``L``. For each exchange, all participating ranks must pass
            the same positive value of ``L``. Accepts a compile-time :class:`int` or a runtime
            :class:`pld.Scalar`/:class:`ir.Expr` (``Scalar[INDEX]``) — a
            dynamic value is type-checked but not evaluated at compile time.
            In a recorded Graph, a runtime limit must be available at the Graph boundary.
            The derived block count is part of the Graph configuration.
            Called from an InCore function, the composite rail expands the
            exchange into point-to-point primitives and requires
            ``core_num=1`` (compile-time only).  On the HOST and managed CHIP
            builtin rails, payload dtype is ``FP32`` or ``INT8`` (INT8 is the
            RFC #2521 A1 canonical benchmark dtype); other dtypes are rejected
            there.  The InCore composite rail accepts matching input/target
            payload dtypes and does not apply that FP32/INT8 allowlist.

    Returns:
        The ``target`` :class:`pld.DistributedTensor` with received chunks.
    """
    target_expr, signal_expr, recv_expr = _unwrap_distributed_tensors(
        "pld.tensor.all_to_all_v",
        target=target,
        signal=signal,
        recv_counts=recv_counts,
    )
    input_expr = _unwrap(input)
    counts_expr = _unwrap(send_counts)
    core_num_expr = _unwrap(core_num)
    call = _ir_tensor.all_to_all_v(
        input_expr, target_expr, signal_expr, counts_expr, recv_expr, core_num_expr
    )
    return DistributedTensor(expr=call)


def indexed_all_to_all_v(
    input: Tensor | DistributedTensor,
    target: DistributedTensor,
    signal: DistributedTensor,
    send_counts: DistributedTensor,
    recv_counts: Tensor | DistributedTensor,
    index: Tensor | DistributedTensor,
    *,
    core_num: IntLike = 1,
) -> DistributedTensor:
    """Exchange indexed rows on A5 URMA using one AIV writer per destination.

    Input is [Nmax,H], index is INT32 [P,C], target is [P*C,H]. Each
    destination receives the selected input rows in index order, in its
    source-rank partition. Counts must be in [0,C]; valid indices must be
    in [0,Nmax). Duplicate indices are allowed; unused tails are untouched.
    Only L2 orchestration is supported. L2 accepts local input
    and index tensors, and a local recv_counts output. Payload is FP32 or
    INT8; HOST and InCore are unsupported. Self uses MTE, remote peers use URMA.
    Signal is INT32 [P,S], S >= core_num, zero-initialized once.
    Signal, send_counts and recv_counts must use pairwise distinct buffers.
    All ranks use the same positive core_num and collective order. All AIVs share local
    copies between remote submission and completion waits; AIVs beyond P
    do not submit URMA work. Reuse must follow
    the previous receive-window consumer. Completion is a task dependency,
    not a CPU synchronization or asynchronous issue-only handle.
    Callers must order exchanges sharing URMA queues: reuse the same InOut
    signal or establish an explicit task dependency when signals differ.
    """
    target_expr, signal_expr, counts_expr = _unwrap_distributed_tensors(
        "pld.tensor.indexed_all_to_all_v",
        target=target,
        signal=signal,
        send_counts=send_counts,
    )
    call = _ir_tensor.indexed_all_to_all_v(
        _unwrap(input),
        target_expr,
        signal_expr,
        counts_expr,
        _unwrap(recv_counts),
        _unwrap(index),
        _unwrap(core_num),
    )
    return DistributedTensor(expr=call)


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
