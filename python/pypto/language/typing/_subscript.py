# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numpy-style subscript reads for the ``Tensor`` / ``Tile`` facades
(the residual in-scope stdlib gap).

Ports the AST parser's ``_parse_tensor_subscript`` / ``_parse_tile_subscript``
numpy-indexing surface (rank-reducing scalar reads via ``*_read``, slice
views via ``*_slice`` with ``drop_dims``, the tile valid-shape intersection
and the tile 2D clamp) onto the existing ``tensor.slice`` / ``tensor.read`` /
``tile.slice`` / ``tile.read`` DSL ops. The facade ``__getitem__`` receives
*evaluated* Python indices (``int`` / ``Scalar`` facade / ``slice``), which
is simpler than the AST's node walking; symbolic extents are canonicalized
by the arithmetic analyzer before type checking.

Loud gates mirror the AST's: slice ``step`` is rejected, and tile slice
*lower* bounds must be compile-time constants ("Dynamic lower bounds are
not supported in tile subscript"). These are the AST's own rejections, so
the corpus never exercises them.
"""

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast, overload

if TYPE_CHECKING:
    from pypto.language.typing.tensor import Tensor
    from pypto.language.typing.tile import Tile

from pypto.language.typing.scalar import Scalar
from pypto.pypto_core import DataType
from pypto.pypto_core import arith as _arith
from pypto.pypto_core import ir as _ir

_SPAN = _ir.Span.unknown()
_INDEX_ZERO = _ir.ConstInt(0, DataType.INDEX, _SPAN)


def _const_int_value(value: object) -> int | None:
    """Extract the integer value of a compile-time constant, else None."""
    if isinstance(value, int):
        return value
    if isinstance(value, _ir.ConstInt):
        return value.value
    if isinstance(value, _ir.Neg) and isinstance(value.operand, _ir.ConstInt):
        return -value.operand.value
    return None


def _to_index_expr(v: int | Scalar | _ir.Expr) -> _ir.Expr:
    """Lift a subscript bound/index to an INDEX-typed ``ir.Expr`` (the
    operand boundary — the one automatic host-literal lift)."""
    if isinstance(v, Scalar):
        return v.unwrap()
    if isinstance(v, _ir.Expr):
        return v
    # narrowed to int (the declared union minus the two branches above)
    return _ir.ConstInt(v, DataType.INDEX, _SPAN)


def _extent(upper: int | _ir.Expr, lower: int | _ir.Expr) -> int | _ir.Expr:
    """A slice extent, folding compile-time constants to an int.

    A symbolic extent (``x[pos : pos + 1]`` → ``sub(add(pos, 1), pos)``) is
    simplified through the same arithmetic analyzer the AST parser uses
    for its slice extents — the two frontends must converge on the same
    canonical shape (the parser folds this to ``1``; an unsimplified
    tracing-side extent diverges structurally and trips type checks the
    folded form passes)."""
    up, lo = _const_int_value(upper), _const_int_value(lower)
    if up is not None and lo is not None:
        return up - lo
    simplified = _extent_analyzer().simplify(_ir.sub(_to_index_expr(upper), _to_index_expr(lower)))
    const = _const_int_value(simplified)
    if const is not None:
        return const
    return simplified


_EXTENT_ANALYZER: list[_arith.Analyzer] = []


def _extent_analyzer() -> _arith.Analyzer:
    """The cached arithmetic analyzer (the parser caches one per parse for
    the same amortization; here one per interpreter)."""
    if not _EXTENT_ANALYZER:
        _EXTENT_ANALYZER.append(_arith.Analyzer())
    return _EXTENT_ANALYZER[0]


def _clamped_extent(upper: int | _ir.Expr, lower: int | _ir.Expr) -> int | _ir.Expr:
    """A non-negative slice extent (the AST's ``_build_clamped_slice_shape_expr``)."""
    upper_const, lower_const = _const_int_value(upper), _const_int_value(lower)
    if upper_const is not None and lower_const is not None:
        return max(upper_const - lower_const, 0)
    # Clamp before subtraction so unsigned dynamic bounds cannot wrap when the
    # requested stop is below the lower bound.
    # Preserve INDEX operands so the analyzer can recognize identities such as
    # ``(i + 8) - i``.  Casting an already-INDEX expression creates an opaque
    # Cast node and prevents symbolic write-shape validation from folding it.
    upper_expr = _as_index_expr(upper)
    lower_expr = _as_index_expr(lower)
    clamped_upper = _ir.max_(upper_expr, lower_expr, _SPAN)
    folded = _extent(clamped_upper, lower_expr)
    const = _const_int_value(folded)
    if const is not None:
        return max(const, 0)
    return _ir.max_(_to_index_expr(folded), _INDEX_ZERO, _SPAN)


def _as_index_expr(value: int | _ir.Expr) -> _ir.Expr:
    """Convert a bound to INDEX while eliding identity casts."""
    expr = _to_index_expr(value)
    if isinstance(expr.type, _ir.ScalarType) and expr.type.dtype == DataType.INDEX:
        return expr
    return _ir.cast(expr, DataType.INDEX, _SPAN)


def _intersect_upper(requested: int | _ir.Expr, source: int | _ir.Expr) -> int | _ir.Expr:
    """Intersect an explicit slice upper bound with the source logical extent."""
    rq, src = _const_int_value(requested), _const_int_value(source)
    if rq is not None and src is not None:
        return min(rq, src)
    return _ir.min_(_to_index_expr(requested), _to_index_expr(source), _SPAN)


def _alloc_extent(
    static_extent: int | _ir.Expr,
    lower: int | _ir.Expr,
    upper: int | _ir.Expr | None,
) -> int | _ir.Expr:
    """The AST's ``_build_tile_alloc_extent`` port: the largest static extent
    that can safely back the slice while ``valid_shape`` carries any runtime
    narrowing. Tile slices must keep a compile-time allocation shape."""
    lower_const = _const_int_value(lower)
    static_const = _const_int_value(static_extent)
    upper_const = None if upper is None else _const_int_value(upper)

    max_extent = None
    if lower_const is not None and static_const is not None:
        max_extent = max(static_const - lower_const, 0)

    if upper_const is not None:
        extent = max(upper_const - lower_const, 0) if lower_const is not None else upper_const
        if max_extent is not None:
            extent = min(extent, max_extent)
        if extent <= 0:
            raise TypeError("tile subscript must produce a positive static extent")
        return extent

    if max_extent is not None:
        if max_extent <= 0:
            raise TypeError("tile subscript must produce a positive static extent")
        return max_extent

    return static_extent


def _extents_match(lhs: int | _ir.Expr, rhs: int | _ir.Expr) -> bool:
    """True when two slice extents are obviously equivalent."""
    lc, rc = _const_int_value(lhs), _const_int_value(rhs)
    if lc is not None and rc is not None:
        return lc == rc
    return lhs is rhs


if TYPE_CHECKING:
    # A subscript axis: a scalar-like index (int / Scalar / Expr) or a slice
    # with any bound kind. Bare ``slice`` is slice[Unknown, ...] to pyright
    # (and slice is not runtime-subscriptable), so the alias is check-only;
    # every use site is a lazy annotation.
    _SubscriptAxis = int | Scalar | _ir.Expr | slice[Any, Any, Any]


def _normalize_seq(indices: "_SubscriptAxis | tuple[_SubscriptAxis, ...]") -> "tuple[_SubscriptAxis, ...]":
    """A bare index is a 1-tuple; a tuple passes through."""
    if isinstance(indices, tuple):
        return indices
    return (indices,)


def _tensor_slice_args(
    seq: "tuple[_SubscriptAxis, ...]", full_shape: list[int | _ir.Expr]
) -> tuple[list[int | _ir.Expr], list[int | _ir.Expr], list[int]]:
    """Convert mixed/partial tensor indices into slice shape/offset/drop_dims
    (the AST's ``_build_subscript_slice_args`` port). shape/offset are always
    full-rank: a scalar index contributes ``shape=1, offset=i`` and joins
    ``drop_dims``; a slice keeps its dim; trailing dims are implicit ``:``."""
    shape: list[int | _ir.Expr] = []
    offset: list[int | _ir.Expr] = []
    drop_dims: list[int] = []

    for dim, idx in enumerate(seq):
        if not isinstance(idx, slice):
            offset.append(_to_index_expr(idx))
            shape.append(1)
            drop_dims.append(dim)
            continue

        if idx.step is not None:
            raise TypeError("slice step is not supported in tensor subscript")
        if idx.start is None:
            offset.append(0)
            shape.append(full_shape[dim] if idx.stop is None else _to_index_expr(idx.stop))
            continue

        lower = _to_index_expr(idx.start)
        offset.append(lower)
        upper = full_shape[dim] if idx.stop is None else _to_index_expr(idx.stop)
        shape.append(_extent(upper, lower))

    for dim in range(len(seq), len(full_shape)):
        offset.append(0)
        shape.append(full_shape[dim])

    return shape, offset, drop_dims


def _tile_slice_args(
    seq: "tuple[_SubscriptAxis, ...]", tile_type: _ir.TileType
) -> tuple[list[int | _ir.Expr], list[int | _ir.Expr], list[int | _ir.Expr] | None, list[int]]:
    """The AST's ``_build_tile_subscript_slice_args`` port: same rank-reducing
    rules as the tensor, plus the valid-shape intersection against the
    source's logical (view) extent and the compile-time alloc extent."""
    static_shape = list(tile_type.shape)
    tile_view = tile_type.tile_view
    logical_shape = (
        list(tile_view.valid_shape)
        if tile_view is not None and len(tile_view.valid_shape) == len(static_shape)
        else list(static_shape)
    )

    shape: list[int | _ir.Expr] = []
    offset: list[int | _ir.Expr] = []
    valid: list[int | _ir.Expr] = []
    drop_dims: list[int] = []
    needs_valid_shape = False

    for dim, idx in enumerate(seq):
        if not isinstance(idx, slice):
            offset.append(_to_index_expr(idx))
            shape.append(1)
            valid.append(1)
            drop_dims.append(dim)
            continue

        if idx.step is not None:
            raise TypeError("slice step is not supported in tile subscript")
        lower = 0 if idx.start is None else _to_index_expr(idx.start)
        if idx.start is not None and _const_int_value(lower) is None:
            raise TypeError("dynamic lower bounds are not supported in tile subscript")
        offset.append(lower)

        parsed_upper = None if idx.stop is None else _to_index_expr(idx.stop)
        valid_upper = (
            logical_shape[dim] if parsed_upper is None else _intersect_upper(parsed_upper, logical_shape[dim])
        )
        valid_extent = valid_upper if idx.start is None else _clamped_extent(valid_upper, lower)
        alloc_extent = _alloc_extent(static_shape[dim], lower, parsed_upper)

        shape.append(alloc_extent)
        valid.append(valid_extent)
        needs_valid_shape = needs_valid_shape or not _extents_match(alloc_extent, valid_extent)

    for dim in range(len(seq), len(static_shape)):
        offset.append(0)
        shape.append(static_shape[dim])
        valid.append(logical_shape[dim])
        needs_valid_shape = needs_valid_shape or not _extents_match(static_shape[dim], logical_shape[dim])

    return shape, offset, valid if needs_valid_shape else None, drop_dims


def _render_dim(dim: int | _ir.Expr) -> str:
    """Render a shape dim for the tile 2D-promotion warning."""
    value = _const_int_value(dim)
    return str(value) if value is not None else "?"


def _warn_tile_promotion(shape: Sequence[int | _ir.Expr], drop_dims: list[int], rank: int) -> None:
    """The AST's non-fatal 2D-promotion warning for a rank-reduced tile view."""
    natural_rank = rank - len(drop_dims)
    if drop_dims and natural_rank < 2:
        kept = [shape[i] for i in range(rank) if i not in set(drop_dims)]
        promoted = [1] * (2 - len(kept)) + list(kept)
        promoted_repr = "[" + ", ".join(_render_dim(d) for d in promoted) + "]"
        warnings.warn(
            f"tile subscript reduces to {natural_rank}D; auto-promoting to 2D shape {promoted_repr} "
            f"— use an explicit tile.reshape if you want a different layout",
            UserWarning,
            stacklevel=3,
        )


def subscript_write_offsets(
    expr: _ir.Expr,
    indices: "_SubscriptAxis | tuple[_SubscriptAxis, ...]",
    *,
    kind: str,
    source: _ir.Expr,
) -> list[int | Scalar | _ir.Expr]:
    """The subscript-write offsets (the AST's ``_parse_subscript_assignment``
    numpy rule): a bare key is axis 0, and dims past the written indices are
    implicit full slices — the offsets are always full-rank, so a bare ``t[:]``
    covers every axis of the target.

    The rank is read from the resolved IR expr's type at trace time (the
    facade itself may be unranked ``pl.Tensor``); a target whose type carries
    no shape is loud, as is a key with more indices than the rank.

    The key's stop bounds spell the written window (``out[0:2, :] = src``
    writes two rows), so the source is checked against that window — the
    emitted ``assemble`` writes the source's extent at the offsets, and a
    source larger than the window would silently overwrite past it while a
    smaller one silently under-fills it (the AST's own shape check).
    """
    seq = _normalize_seq(indices)
    typ = expr.type
    if not isinstance(typ, _ir.ShapedType):
        raise TypeError(
            f"{kind} item-assignment target has a non-shaped type "
            f"({type(typ).__name__}) — the write's axis count cannot be derived"
        )
    rank = len(typ.shape)
    if len(seq) > rank:
        raise TypeError(f"{kind} item assignment has {len(seq)} indices but the target is {rank}D")
    padded = list(seq) + [slice(None)] * (rank - len(seq))
    offsets: list[int | Scalar | _ir.Expr] = []
    extents: list[int | _ir.Expr] = []
    for axis, idx in enumerate(padded):
        if not isinstance(idx, slice):
            raise TypeError(
                f"{kind} item assignment on axis {axis}: scalar indices "
                "(rank-reducing writes) are not supported by the traced "
                "frontend; use slice indices on every axis or pl.store"
            )
        if idx.step is not None:
            # Reads refuse a step for the same reason (no strided view in the
            # vocabulary). A write is worse than refused: the offsets below
            # describe one contiguous window, so ``out[::2, :] = src`` would
            # silently write consecutive rows instead of alternating ones.
            raise TypeError(
                f"{kind} item assignment on axis {axis}: slice step is not "
                "supported (a traced write lowers to one contiguous window) "
                "— write contiguous slices, or assemble each row/column"
            )
        lower: int | Scalar | _ir.Expr = idx.start if idx.start is not None else 0
        upper: int | Scalar | _ir.Expr = idx.stop if idx.stop is not None else typ.shape[axis]
        offsets.append(lower)
        extents.append(_clamped_extent(_to_index_expr(upper), _to_index_expr(lower)))
    _check_subscript_write_source(source, typ, extents, kind=kind)
    return offsets


def _check_subscript_write_source(
    source: _ir.Expr,
    target_type: _ir.ShapedType,
    extents: Sequence[int | _ir.Expr],
    *,
    kind: str,
) -> None:
    """Check a subscript write's source against the window the key spelled
    (the AST's ``_parse_subscript_assignment`` shape check).

    Constant extents are compared axis-wise; a dynamic extent cannot be
    disproved and is trusted, mirroring the parser. A narrowed source whose
    ``valid_shape`` matches the window is accepted — the same allowance
    ``pl.store`` makes. A non-shaped source is left to the assemble
    boundary's own rejection (nothing to compare here)."""
    source_type = source.type
    if not isinstance(source_type, _ir.ShapedType):
        return
    rank = len(extents)
    src_rank = len(source_type.shape)
    if src_rank != rank:
        # Scalar keys are refused above, so the written window keeps the
        # target's full rank — a rank-mismatched rhs has no rank-lifted
        # spelling on the traced frontend (the AST's drop-dims lifting is
        # not ported).
        raise TypeError(
            f"{kind} item-assignment source is {src_rank}D but the written "
            f"window is {rank}D — the rhs rank must match the target; use "
            "slice indices on every axis, reshape the source, or pl.store"
        )
    from pypto.language.parser.type_semantics import (  # noqa: PLC0415
        get_source_valid_shape,
    )

    source_valid_shape = get_source_valid_shape(source_type)
    for axis, want in enumerate(extents):
        requested = _const_int_value(want)
        available = _const_int_value(source_type.shape[axis])
        if requested is None or available is None:
            continue
        if requested == available:
            continue
        if source_valid_shape is not None:
            valid = _const_int_value(source_valid_shape[axis])
            # A dynamic valid_shape cannot disprove the match — trust it,
            # symmetric to the dynamic extent above.
            if valid is None or valid == requested:
                continue
        raise TypeError(
            f"{kind} item-assignment shape mismatch on source axis {axis}: "
            f"window expects {requested} elements, source has {available} — "
            "make the source's shape or valid_shape match the written slice "
            "window, or adjust the slice bounds"
        )


@overload
def subscript_read(
    facade: "Tensor", indices: "_SubscriptAxis | tuple[_SubscriptAxis, ...]", *, tile: Literal[False]
) -> "Tensor | Scalar": ...


@overload
def subscript_read(
    facade: "Tile", indices: "_SubscriptAxis | tuple[_SubscriptAxis, ...]", *, tile: Literal[True]
) -> "Tile | Scalar": ...


def subscript_read(
    facade: "Tensor | Tile", indices: "_SubscriptAxis | tuple[_SubscriptAxis, ...]", *, tile: bool
) -> "Tensor | Tile | Scalar":
    """The numpy-style subscript read: all-scalar full-rank
    → a scalar ``*_read``; anything else (partial, sliced, rank-reducing) →
    a ``*_slice`` view carrying ``drop_dims`` for the scalar-indexed axes.

    The ``tile`` flag and the facade's class agree by contract (the two
    facade ``__getitem__`` hooks are the only callers); the casts narrow
    the union for the op-module boundary rather than assert anything new.
    """
    from pypto.language.op import tensor_ops, tile_ops  # noqa: PLC0415 - local: avoid the op-module cycle

    seq = _normalize_seq(indices)
    expr = facade.unwrap()
    # Subscript targets are shaped values: the cast narrows the nanobind
    # ``Expr.type`` property (typed as the base ``Type``) to the two shaped
    # flavors whose ``.shape`` is read below.
    typ = cast("_ir.TensorType | _ir.TileType", expr.type)
    rank = len(typ.shape)
    if len(seq) > rank:
        raise TypeError(f"subscript has {len(seq)} indices but the operand is {rank}D")

    has_slice = any(isinstance(i, slice) for i in seq)
    if not has_slice and len(seq) == rank:
        # seq is slice-free here (the has_slice guard); the filter narrows the
        # axis union to the scalar-like read form.
        idx_exprs = [_to_index_expr(i) for i in seq if not isinstance(i, slice)]
        if tile:
            return tile_ops.read(cast("Tile", facade), idx_exprs)
        return tensor_ops.read(cast("Tensor", facade), idx_exprs)

    if tile:
        shape, offset, valid, drop_dims = _tile_slice_args(seq, cast("_ir.TileType", typ))
        _warn_tile_promotion(shape, drop_dims, rank)
        return tile_ops.slice(cast("Tile", facade), shape, offset, valid_shape=valid, drop_dims=drop_dims)

    shape, offset, drop_dims = _tensor_slice_args(seq, list(typ.shape))
    return tensor_ops.slice(cast("Tensor", facade), shape, offset, drop_dims=drop_dims)


__all__ = ["subscript_read"]
